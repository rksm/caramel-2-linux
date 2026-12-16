"""Caramel-2: text to speech on Linux (PyTorch: CUDA / ROCm / CPU) and macOS.

PyTorch port of https://github.com/naklecha/caramel-2 preserving the exact
architecture, safetensors weights, voices, tones, take scoring, mastering,
CLI flags, and CaramelEngine Python API (including streaming).
"""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from scipy import ndimage, signal
from tokenizers import Tokenizer

try:
    import pyloudnorm as _pyln
except ImportError:
    _pyln = None

ROOT = Path(__file__).resolve().parent
IN_NIX_STORE = str(ROOT).startswith("/nix/store/")

HF_REPO_ID = "naklecha/caramel-2"
WEIGHT_FILES = (
    "config.json",
    "tokenizer.json",
    "model.safetensors",
    "vocoder.safetensors",
    "voices.safetensors",
)


def default_weights_dir() -> Path:
    env = os.environ.get("CARAMEL_WEIGHTS_DIR")
    if env:
        return Path(env).expanduser()
    if (ROOT / "model.safetensors").exists():
        return ROOT
    if (ROOT / "weights" / "model.safetensors").exists():
        return ROOT / "weights"
    cwd_weights = Path.cwd() / "weights"
    if (cwd_weights / "model.safetensors").exists():
        return cwd_weights
    xdg_data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    xdg_weights = xdg_data / "caramel-2" / "weights"
    if (xdg_weights / "model.safetensors").exists() or IN_NIX_STORE:
        return xdg_weights
    return ROOT / "weights"


def default_out_dir() -> Path:
    env = os.environ.get("CARAMEL_OUT_DIR")
    if env:
        return Path(env).expanduser()
    if not IN_NIX_STORE:
        return ROOT / "generations"
    return Path.cwd() / "generations"


WEIGHTS = default_weights_dir()
OUT_DIR = default_out_dir()

VOICES = ("caramel-2-female", "caramel-2-male")
STYLES = {
    "normal": "",
    "thinking": "thoughtful and warm, speaking clearly with little pauses",
    "happy": "warm, smiling, cheerful tone",
    "excited": "joyful, warm and animated, speaking clearly at an easy pace",
    "serious": "serious, lower pitched, slow and restrained",
    "shout": "shouting loudly, projecting the voice over a long distance",
}
SCHEDULES = {
    "cosine125_180": ("cosine", 1.25, 1.80),
    "cosine130_185": ("cosine", 1.30, 1.85),
    "linear120_185": ("linear", 1.20, 1.85),
    "flat125": ("flat", 1.25, 1.25),
}
SAMPLE_RATE = 48000

BOS_ID = 1
AUDIO_START_ID = 101
PAUSE_TOKENS = {"<p:200>": 73442, "<p:500>": 73443, "<p:900>": 73444}
PAUSE_RE = re.compile("(" + "|".join(map(re.escape, PAUSE_TOKENS)) + ")")


# ---------------------------------------------------------------------------
# Device / Dtype Detection & Weight Downloader
# ---------------------------------------------------------------------------

def _cpu_has_native_bf16() -> bool:
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(errors="ignore")
        return ("avx512_bf16" in cpuinfo) or ("amx_bf16" in cpuinfo)
    except OSError:
        return False


def resolve_device_and_dtype(
    device: str = "auto",
    dtype: str = "auto",
) -> Tuple[torch.device, torch.dtype, str]:
    """Select the best available accelerator and compute dtype."""
    req = (device or "auto").lower()
    if req == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    elif req in ("cuda", "rocm"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested device '{req}' but torch.cuda.is_available() is False. "
                "Use the CUDA/ROCm build (e.g. `nix run .#caramel-cuda` or `nix run .#caramel-rocm`) "
                "or pass `--device cpu`."
            )
        dev = torch.device("cuda")
    else:
        dev = torch.device(req)

    dreq = (dtype or "auto").lower()
    if dreq == "auto":
        if dev.type == "cuda":
            if torch.cuda.is_bf16_supported():
                dt = torch.bfloat16
            else:
                dt = torch.float16
        elif dev.type == "mps":
            dt = torch.bfloat16
        else:
            # On AVX2-only CPUs (without AVX-512 BF16 / AMX), fp32 is much faster than emulated bf16.
            dt = torch.bfloat16 if _cpu_has_native_bf16() else torch.float32
    elif dreq in ("bf16", "bfloat16"):
        dt = torch.bfloat16
    elif dreq in ("fp16", "float16"):
        dt = torch.float16
    elif dreq in ("fp32", "float32"):
        dt = torch.float32
    else:
        raise ValueError(f"Unknown dtype {dtype!r}. Choose from: auto, bf16, fp16, fp32")

    if dev.type == "cuda":
        backend = "ROCm" if getattr(torch.version, "hip", None) else "CUDA"
        name = torch.cuda.get_device_name(dev)
        label = f"{backend} ({name}, {str(dt).replace('torch.', '')})"
    elif dev.type == "mps":
        label = f"MPS ({str(dt).replace('torch.', '')})"
    else:
        label = f"CPU ({torch.get_num_threads()} threads, {str(dt).replace('torch.', '')})"
    return dev, dt, label


def download_weights(weights_dir: Optional[Path] = None, force: bool = False) -> Path:
    """Download Caramel-2 model weights (~2.4 GB) from Hugging Face."""
    target = Path(weights_dir) if weights_dir is not None else default_weights_dir()
    target.mkdir(parents=True, exist_ok=True)
    missing = [f for f in WEIGHT_FILES if force or not (target / f).exists()]
    if not missing:
        print(f"Weights already present in {target}", flush=True)
        return target

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        hf_hub_download = None

    print(f"Downloading Caramel-2 weights to {target} ...", flush=True)
    for filename in missing:
        print(f"  -> {filename}", flush=True)
        if hf_hub_download is not None:
            hf_hub_download(
                repo_id=HF_REPO_ID,
                filename=filename,
                local_dir=str(target),
            )
        else:
            url = f"https://huggingface.co/{HF_REPO_ID}/resolve/main/{filename}"
            part = target / f"{filename}.part"
            subprocess.check_call(["curl", "-fSL", "-C", "-", url, "-o", str(part)])
            part.rename(target / filename)
    print(f"Done. Weights saved in {target}", flush=True)
    return target


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

class CaramelTokenizer:
    def __init__(self, path: Path):
        self._tok = Tokenizer.from_file(str(path))

    def encode(self, text: str) -> List[int]:
        text = re.sub(r"\s+", " ", text.strip())
        if not text:
            raise ValueError("Input text cannot be empty.")
        ids = [BOS_ID]
        for chunk in PAUSE_RE.split(text):
            if chunk in PAUSE_TOKENS:
                ids.append(PAUSE_TOKENS[chunk])
            elif chunk.strip():
                ids.extend(self._tok.encode(chunk.strip(), add_special_tokens=False).ids)
        return ids


# ---------------------------------------------------------------------------
# Caramel-2 Transformer Backbone (PyTorch)
# ---------------------------------------------------------------------------

def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def _apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    dtype = q.dtype
    qf, kf = q.float(), k.float()
    q_out = (qf * cos + _rotate_half(qf) * sin).to(dtype)
    k_out = (kf * cos + _rotate_half(kf) * sin).to(dtype)
    return q_out, k_out


class RotaryTable(nn.Module):
    def __init__(
        self,
        head_dim: int,
        theta: float,
        max_pos: int,
        orig_max_pos: int,
        short_factor: List[float],
        long_factor: List[float],
        cache_len: int,
    ):
        super().__init__()
        scale = max_pos / orig_max_pos
        factor = math.sqrt(1.0 + math.log(scale) / math.log(orig_max_pos))
        inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
        ext = np.array(long_factor if max_pos > orig_max_pos else short_factor, dtype=np.float32)
        freqs = np.outer(np.arange(cache_len, dtype=np.float32), 1.0 / ext) * inv_freq
        angles = np.concatenate([freqs, freqs], axis=-1)
        self.register_buffer("cos", torch.from_numpy((np.cos(angles) * factor).astype(np.float32)), persistent=False)
        self.register_buffer("sin", torch.from_numpy((np.sin(angles) * factor).astype(np.float32)), persistent=False)

    def slice(self, length: int, offset: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.cos[offset : offset + length], self.sin[offset : offset + length]

    def at(self, pos: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.cos[pos].view(1, 1, 1, -1), self.sin[pos].view(1, 1, 1, -1)


class RMSNorm(nn.Module):
    def __init__(self, hidden: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


class Attention(nn.Module):
    def __init__(self, hidden: int, heads: int, kv_heads: int, head_dim: int):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.q_dim = heads * head_dim
        self.kv_dim = kv_heads * head_dim
        self.scale = head_dim ** -0.5
        self.enable_gqa = heads != kv_heads
        self.qkv_proj = nn.Linear(hidden, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, hidden, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]],
        causal: bool,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, L, _ = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = torch.split(qkv, [self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(B, L, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.kv_heads, self.head_dim).transpose(1, 2)
        if rope is not None:
            q, k = _apply_rope(q, k, rope[0], rope[1])
        past_len = 0
        if past_kv is not None:
            past_len = past_kv[0].shape[2]
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)

        if causal and past_len > 0:
            # Align causal diagonal to bottom-right so query i attends to all past_len + [0..i]
            total_len = past_len + L
            qi = torch.arange(L, device=x.device)[:, None] + past_len
            kj = torch.arange(total_len, device=x.device)[None, :]
            attn_mask = kj <= qi
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=False, scale=self.scale, enable_gqa=self.enable_gqa
            )
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=(causal and L > 1), scale=self.scale, enable_gqa=self.enable_gqa
            )
        out = out.transpose(1, 2).contiguous().view(B, L, self.q_dim)
        return self.o_proj(out), (k, v)

    def step(
        self,
        x: torch.Tensor,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]],
        kc: torch.Tensor,
        vc: torch.Tensor,
        pos: int,
    ) -> torch.Tensor:
        B = x.shape[0]
        qkv = self.qkv_proj(x)
        q, k, v = torch.split(qkv, [self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(B, 1, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(B, 1, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, 1, self.kv_heads, self.head_dim).transpose(1, 2)
        if rope is not None:
            q, k = _apply_rope(q, k, rope[0], rope[1])
        kc[:, :, pos : pos + 1, :] = k
        vc[:, :, pos : pos + 1, :] = v
        k_view = kc[:, :, : pos + 1, :]
        v_view = vc[:, :, : pos + 1, :]
        out = F.scaled_dot_product_attention(
            q, k_view, v_view, is_causal=False, scale=self.scale, enable_gqa=self.enable_gqa
        )
        out = out.transpose(1, 2).contiguous().view(B, 1, self.q_dim)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.intermediate = intermediate
        self.gate_up_proj = nn.Linear(hidden, 2 * intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = torch.split(self.gate_up_proj(x), [self.intermediate, self.intermediate], dim=-1)
        return self.down_proj(F.silu(g) * u)


class TransformerBlock(nn.Module):
    def __init__(self, hidden: int, intermediate: int, heads: int, kv_heads: int, head_dim: int, eps: float):
        super().__init__()
        self.self_attn = Attention(hidden, heads, kv_heads, head_dim)
        self.mlp = SwiGLU(hidden, intermediate)
        self.input_layernorm = RMSNorm(hidden, eps=eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps=eps)

    def forward(
        self,
        x: torch.Tensor,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]],
        causal: bool,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        h, kv = self.self_attn(self.input_layernorm(x), rope, causal, past_kv)
        x = x + h
        return x + self.mlp(self.post_attention_layernorm(x)), kv

    def step(
        self,
        x: torch.Tensor,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]],
        kc: torch.Tensor,
        vc: torch.Tensor,
        pos: int,
    ) -> torch.Tensor:
        h = self.self_attn.step(self.input_layernorm(x), rope, kc, vc, pos)
        x = x + h
        return x + self.mlp(self.post_attention_layernorm(x))


class TransformerStack(nn.Module):
    def __init__(
        self,
        hidden: int,
        intermediate: int,
        layers: int,
        heads: int,
        kv_heads: int,
        head_dim: int,
        eps: float,
        vocab_size: int = 0,
        rope: Optional[RotaryTable] = None,
    ):
        super().__init__()
        if vocab_size > 0:
            self.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.layers = nn.ModuleList(
            [TransformerBlock(hidden, intermediate, heads, kv_heads, head_dim, eps) for _ in range(layers)]
        )
        self.norm = RMSNorm(hidden, eps=eps)
        self._rope = rope

    def forward(
        self,
        x: torch.Tensor,
        causal: bool = True,
        past_kvs: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        pos_offset: int = 0,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        rope = self._rope.slice(x.shape[1], pos_offset) if self._rope is not None else None
        kvs = []
        for i, layer in enumerate(self.layers):
            past = (past_kvs[0][i], past_kvs[1][i]) if past_kvs is not None else None
            x, kv = layer(x, rope, causal, past)
            kvs.append(kv)
        return self.norm(x), kvs

    def step(
        self,
        x: torch.Tensor,
        kcs: List[torch.Tensor],
        vcs: List[torch.Tensor],
        pos: int,
    ) -> torch.Tensor:
        rope = self._rope.at(pos) if self._rope is not None else None
        for i, layer in enumerate(self.layers):
            x = layer.step(x, rope, kcs[i], vcs[i], pos)
        return self.norm(x)


class BottleneckQuantizer(nn.Module):
    def __init__(self, dim: int, latent_dim: int, scale: int):
        super().__init__()
        self.scale = float(scale)
        self.in_proj = nn.Linear(dim, latent_dim, bias=True)
        self.out_proj = nn.Linear(latent_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.in_proj(x))
        return self.out_proj(torch.round(h * self.scale) / self.scale)


class PatchEncoder(nn.Module):
    def __init__(self, cfg: dict, kv_heads: int, eps: float, rope: RotaryTable, feat_dim: int):
        super().__init__()
        h = cfg["hidden_size"]
        self.special_token = nn.Parameter(torch.zeros((1, 1, 1, h)))
        self.in_proj = nn.Linear(feat_dim, h, bias=True)
        self.encoder = TransformerStack(
            h,
            cfg["intermediate_size"],
            cfg["num_layers"],
            cfg["num_heads"],
            kv_heads,
            cfg["head_dim"],
            eps,
            rope=rope,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, P, _ = x.shape
        h = self.in_proj(x)
        cls = self.special_token.to(dtype=h.dtype).expand(B, T, 1, h.shape[-1])
        seq = torch.cat([cls, h], dim=2).reshape(B * T, P + 1, h.shape[-1])
        out, _ = self.encoder(seq, causal=False)
        return out[:, 0, :].reshape(B, T, -1)


class TimeMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(dim, dim, bias=True)
        self.linear_2 = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.silu(self.linear_1(x)))


class FlowEstimator(nn.Module):
    def __init__(self, cfg: dict, kv_heads: int, eps: float, rope: RotaryTable, feat_dim: int):
        super().__init__()
        h = cfg["hidden_size"]
        self.hidden = h
        self.in_proj = nn.Linear(feat_dim, h, bias=True)
        self.cond_proj = nn.Linear(feat_dim, h, bias=True)
        self.out_proj = nn.Linear(h, feat_dim, bias=True)
        self.time_mlp = TimeMLP(h)
        self.delta_time_mlp = TimeMLP(h)
        self.decoder = TransformerStack(
            h,
            cfg["intermediate_size"],
            cfg["num_layers"],
            cfg["num_heads"],
            kv_heads,
            cfg["head_dim"],
            eps,
            rope=rope,
        )

    def _sin_emb(self, val: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        half = self.hidden // 2
        freq = np.exp(np.arange(half, dtype=np.float32) * -(math.log(10000.0) / (half - 1)))
        ang = 1000.0 * float(val) * freq
        emb = np.concatenate([np.sin(ang), np.cos(ang)])[None, :].astype(np.float32)
        return torch.from_numpy(emb).to(device=device, dtype=dtype)

    def time_table(self, t_span: np.ndarray, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        dt0 = self.delta_time_mlp(self._sin_emb(0.0, device, dtype))
        rows = [self.time_mlp(self._sin_emb(float(t), device, dtype)) + dt0 for t in t_span[:-1]]
        return torch.stack(rows, dim=0)[:, :, None, :]

    def velocity(
        self,
        x: torch.Tensor,
        both_mu: torch.Tensor,
        t_emb: torch.Tensor,
        both_cond: torch.Tensor,
    ) -> torch.Tensor:
        xp = self.in_proj(x)
        seq = torch.cat(
            [
                both_mu,
                t_emb.expand(both_mu.shape[0], 1, self.hidden),
                both_cond,
                torch.cat([xp, xp], dim=0),
            ],
            dim=1,
        )
        hidden, _ = self.decoder(seq, causal=False)
        return self.out_proj(hidden[:, both_cond.shape[1] + both_mu.shape[1] + 1 :, :])


class CaramelAcousticModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        b = cfg["backbone"]
        lm_rope = RotaryTable(
            b["head_dim"],
            b["rope_theta"],
            b["max_pos"],
            b["rope_orig_max_pos"],
            b["rope_short_factor"],
            b["rope_long_factor"],
            cfg["max_length"],
        )
        local_rope = RotaryTable(
            cfg["flow"]["head_dim"],
            b["rope_theta"],
            b["max_pos"],
            b["rope_orig_max_pos"],
            b["rope_short_factor"],
            b["rope_long_factor"],
            64,
        )
        self.base_lm = TransformerStack(
            b["hidden_size"],
            b["intermediate_size"],
            b["num_layers"],
            b["num_heads"],
            b["num_kv_heads"],
            b["head_dim"],
            b["rms_eps"],
            vocab_size=b["vocab_size"],
            rope=lm_rope,
        )
        self.residual_lm = TransformerStack(
            b["hidden_size"],
            b["intermediate_size"],
            b["residual_layers"],
            b["num_heads"],
            b["num_kv_heads"],
            b["head_dim"],
            b["rms_eps"],
            rope=None if b["residual_no_rope"] else lm_rope,
        )
        self.feat_encoder = PatchEncoder(cfg["encoder"], b["num_kv_heads"], b["rms_eps"], local_rope, cfg["feat_dim"])
        self.estimator = FlowEstimator(cfg["flow"], b["num_kv_heads"], b["rms_eps"], local_rope, cfg["feat_dim"])
        self.fsq_layer = BottleneckQuantizer(b["hidden_size"], cfg["fsq_dim"], cfg["fsq_scale"])
        self.enc_to_lm_proj = nn.Linear(cfg["encoder"]["hidden_size"], b["hidden_size"], bias=True)
        self.lm_to_dit_proj = nn.Linear(b["hidden_size"], cfg["flow"]["hidden_size"], bias=True)
        self.res_to_dit_proj = nn.Linear(b["hidden_size"], cfg["flow"]["hidden_size"], bias=True)
        self.fusion_concat_proj = nn.Linear(b["hidden_size"] * 2, b["hidden_size"], bias=True)
        self.stop_proj = nn.Linear(b["hidden_size"], b["hidden_size"], bias=True)
        self.stop_head = nn.Linear(b["hidden_size"], 2, bias=False)

    def load_checkpoint(self, path: Path, device: torch.device, dtype: torch.dtype) -> None:
        raw = safetensors_load_file(str(path), device="cpu")
        renamed = {
            (k[len("feat_decoder.") :] if k.startswith("feat_decoder.estimator.") else k): v.to(dtype)
            for k, v in raw.items()
        }
        fused: Dict[str, torch.Tensor] = {}
        consumed = set()
        for k in list(renamed.keys()):
            if k in consumed:
                continue
            if k.endswith(".self_attn.q_proj.weight"):
                pre = k[: -len("q_proj.weight")]
                qk, kk, vk = pre + "q_proj.weight", pre + "k_proj.weight", pre + "v_proj.weight"
                fused[pre + "qkv_proj.weight"] = torch.cat([renamed[qk], renamed[kk], renamed[vk]], dim=0)
                consumed.update((qk, kk, vk))
            elif k.endswith(".mlp.gate_proj.weight"):
                pre = k[: -len("gate_proj.weight")]
                gk, uk = pre + "gate_proj.weight", pre + "up_proj.weight"
                fused[pre + "gate_up_proj.weight"] = torch.cat([renamed[gk], renamed[uk]], dim=0)
                consumed.update((gk, uk))
            elif not k.endswith((".self_attn.k_proj.weight", ".self_attn.v_proj.weight", ".mlp.up_proj.weight")):
                fused[k] = renamed[k]
        self.load_state_dict(fused, strict=True, assign=True)
        self.to(device=device, dtype=dtype)
        # Keep rotary tables in fp32 for precision
        for mod in self.modules():
            if isinstance(mod, RotaryTable):
                mod.cos = mod.cos.to(device=device, dtype=torch.float32)
                mod.sin = mod.sin.to(device=device, dtype=torch.float32)
        self.eval()


# ---------------------------------------------------------------------------
# Caramel-2 Audio Vocoder (PyTorch, float32)
# ---------------------------------------------------------------------------

def _snake(x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    s = torch.sin(a * x)
    return x + (1.0 / (a + 1e-9)) * (s * s)


def _cconv(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    pad: int,
    dil: int = 1,
    groups: int = 1,
) -> torch.Tensor:
    if pad > 0:
        x = F.pad(x, (pad, 0))
    return F.conv1d(x, w, b, stride=1, padding=0, dilation=dil, groups=groups)


class CaramelVocoder:
    def __init__(self, path: Path, rates: List[int], device: torch.device):
        self.device = device
        raw = safetensors_load_file(str(path), device="cpu")
        sd = {k: v.to(device=device, dtype=torch.float32) for k, v in raw.items()}

        def conv_w(t: torch.Tensor) -> torch.Tensor:
            # MLX conv1d weight: (C_out, K, C_in/groups) -> PyTorch: (C_out, C_in/groups, K)
            return t.permute(0, 2, 1).contiguous()

        def conv_t_w(t: torch.Tensor) -> torch.Tensor:
            # MLX conv_transpose1d weight: (C_out, K, C_in) -> PyTorch: (C_in, C_out, K)
            return t.permute(2, 0, 1).contiguous()

        def ch_param(t: torch.Tensor) -> torch.Tensor:
            # MLX channels-last (1, 1, C) -> PyTorch channels-first (1, C, 1)
            return t.permute(0, 2, 1).contiguous()

        self.rates = rates
        self.in0_w = conv_w(sd["in0.w"])
        self.in0_b = sd["in0.b"]
        self.in0_g = int(self.in0_w.shape[0])
        self.in1_w = conv_w(sd["in1.w"])
        self.in1_b = sd["in1.b"]

        self.blocks = []
        for bi, stride in enumerate(rates):
            bp = f"b{bi}"
            pad = math.ceil(stride / 2)
            rus = []
            for ri, dil in enumerate((1, 3, 9)):
                rp = f"{bp}.r{ri}"
                w1 = conv_w(sd[f"{rp}.w1"])
                rus.append(
                    (
                        ch_param(sd[f"{rp}.a0"]),
                        w1,
                        sd[f"{rp}.b1"],
                        int(w1.shape[0]),
                        dil,
                        6 * dil,
                        ch_param(sd[f"{rp}.a2"]),
                        conv_w(sd[f"{rp}.w3"]),
                        sd[f"{rp}.b3"],
                    )
                )
            self.blocks.append(
                (
                    ch_param(sd[f"{bp}.sr_scale"]),
                    ch_param(sd[f"{bp}.sr_bias"]),
                    ch_param(sd[f"{bp}.up_a"]),
                    conv_t_w(sd[f"{bp}.up_w"]),
                    sd[f"{bp}.up_b"].view(1, -1, 1),
                    stride,
                    pad * 2 - (stride % 2),
                    rus,
                )
            )
        self.out_a = ch_param(sd["out.a"])
        self.out_w = conv_w(sd["out.w"])
        self.out_b = sd["out.b"]

    @torch.inference_mode()
    def decode(self, latents: torch.Tensor, state: Optional[dict] = None) -> np.ndarray:
        """Decode a full utterance or carry convolution history between live chunks."""
        def causal(key, x, w, b, pad, groups=1, dil=1):
            if state is not None:
                if key in state:
                    x = torch.cat([state[key], x], dim=2)
                else:
                    x = F.pad(x, (pad, 0))
                state[key] = x[:, :, -pad:]
                pad = 0
            return _cconv(x, w, b, pad=pad, dil=dil, groups=groups)

        # latents: (B, T, C) -> (B, C, T) float32
        x = latents.to(device=self.device, dtype=torch.float32).transpose(1, 2).contiguous()
        x = causal("in", x, self.in0_w, self.in0_b, 6, self.in0_g)
        x = _cconv(x, self.in1_w, self.in1_b, pad=0)
        for i, (sr_s, sr_b, up_a, up_w, up_b, stride, trim, rus) in enumerate(self.blocks):
            x = _snake(x * sr_s + sr_b, up_a)
            x = F.conv_transpose1d(x, up_w, stride=stride, padding=0)
            if state is not None and trim:
                tail = x[:, :, -trim:]
                x = x[:, :, :-trim]
                if i in state:
                    x = torch.cat([x[:, :, :trim] + state[i], x[:, :, trim:]], dim=2)
                state[i] = tail
            elif trim:
                x = x[:, :, :-trim]
            x = x + up_b
            for j, (a0, w1, b1, g1, dil, pad, a2, w3, b3) in enumerate(rus):
                y = causal((i, j), _snake(x, a0), w1, b1, pad, g1, dil)
                x = x + _cconv(_snake(y, a2), w3, b3, pad=0)
        x = torch.tanh(causal("out", _snake(x, self.out_a), self.out_w, self.out_b, 6))
        return x[0, 0, :].detach().cpu().numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# Output Voice Conditioning & Loudness Mastering
# ---------------------------------------------------------------------------

def _integrated_loudness_bs1770(audio: np.ndarray, rate: int) -> float:
    """ITU-R BS.1770-4 integrated loudness (LUFS). Uses pyloudnorm if available."""
    if _pyln is not None:
        return float(_pyln.Meter(rate).integrated_loudness(audio))

    # Exact K-weighting biquad filters (matches pyloudnorm / ITU-R BS.1770-4)
    # Stage 1: high-shelf filter
    G, Q1, fc1 = 3.999843853973347, 0.7071752369554196, 1681.974450955533
    K = math.tan(math.pi * fc1 / rate)
    Vh = 10.0 ** (G / 20.0)
    Vb = Vh ** 0.4996667741545416
    a0 = 1.0 + K / Q1 + K * K
    b1 = [(Vh + Vb * K / Q1 + K * K) / a0, 2.0 * (K * K - Vh) / a0, (Vh - Vb * K / Q1 + K * K) / a0]
    a1 = [1.0, 2.0 * (K * K - 1.0) / a0, (1.0 - K / Q1 + K * K) / a0]

    # Stage 2: RLB high-pass filter
    Q2, fc2 = 0.5003270373238773, 38.13547087602444
    K2 = math.tan(math.pi * fc2 / rate)
    a2_0 = 1.0 + K2 / Q2 + K2 * K2
    b2 = [1.0, -2.0, 1.0]
    a2 = [1.0, 2.0 * (K2 * K2 - 1.0) / a2_0, (1.0 - K2 / Q2 + K2 * K2) / a2_0]

    y = signal.lfilter(b1, a1, np.asarray(audio, dtype=np.float64))
    y = signal.lfilter(b2, a2, y)

    block_size = int(round(0.4 * rate))
    step = int(round(0.1 * rate))
    if len(y) < block_size:
        return float("-inf")
    n_blocks = (len(y) - block_size) // step + 1
    if n_blocks <= 0:
        return float("-inf")

    strides = (y.strides[0] * step, y.strides[0])
    blocks = np.lib.stride_tricks.as_strided(y, shape=(n_blocks, block_size), strides=strides)
    z = np.mean(blocks * blocks, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        l_blocks = -0.691 + 10.0 * np.log10(z)

    abs_mask = l_blocks > -70.0
    if not np.any(abs_mask):
        return float("-inf")
    gamma_r = -0.691 + 10.0 * math.log10(float(np.mean(z[abs_mask]))) - 10.0
    rel_mask = abs_mask & (l_blocks > gamma_r)
    if not np.any(rel_mask):
        return float("-inf")
    return -0.691 + 10.0 * math.log10(float(np.mean(z[rel_mask])))


def _master_audio(audio: np.ndarray, rate: int = SAMPLE_RATE, target_lufs: float = -16.0) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float64)
    if np.max(np.abs(x)) < 0.001:
        return x.astype(np.float32)

    # Clean voice high-pass at 72 Hz + subtle +1 dB presence at 2.7 kHz (Q = 0.8)
    sos = signal.butter(2, 72, btype="highpass", fs=rate, output="sos")
    y = signal.sosfilt(sos, x)
    w = 2.0 * math.pi * 2700.0 / rate
    a = 10.0 ** (1.0 / 40.0)
    alpha = math.sin(w) / 1.6
    mid = -2.0 * math.cos(w)
    y = signal.lfilter(
        [1.0 + alpha * a, mid, 1.0 - alpha * a],
        [1.0 + alpha / a, mid, 1.0 - alpha / a],
        y,
    )

    # Output voice conditioning via ffmpeg libopus (if available)
    ffmpeg = shutil.which("ffmpeg") or (
        "/opt/homebrew/bin/ffmpeg" if Path("/opt/homebrew/bin/ffmpeg").exists() else None
    )
    if ffmpeg:
        scale = min(1.0, 0.80 / max(float(np.max(np.abs(y))), 1e-9))
        fmt = ["-f", "f32le", "-ar", str(rate), "-ac", "1"]
        ff = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"]
        enc = subprocess.check_output(
            ff
            + fmt
            + [
                "-i", "-",
                "-c:a", "libopus",
                "-application", "voip",
                "-b:a", "48k",
                "-frame_duration", "20",
                "-vbr", "on",
                "-f", "ogg", "-",
            ],
            input=(y * scale).astype("<f4").tobytes(),
        )
        dec = subprocess.check_output(ff + ["-f", "ogg", "-c:a", "libopus", "-i", "-"] + fmt + ["-"], input=enc)
        y = np.frombuffer(dec, "<f4").astype(np.float64)[: len(y)] / scale

    # Single-gain -16 LUFS normalization with smooth transient true-peak limiter
    padded = np.pad(y, (0, max(0, round(rate * 0.4) - len(y))))
    with np.errstate(divide="ignore", invalid="ignore"):
        before = _integrated_loudness_bs1770(padded, rate)
    gain = min(24.0, target_lufs - before) if (np.isfinite(before) and before > -55.0) else 0.0
    size = rate // 1000
    peaks = np.maximum.reduceat(np.abs(y), np.arange(0, len(y), size))
    ceiling = 10.0 ** (-1.35 / 20.0)
    out = y
    for _ in range(3):
        factor = 10.0 ** (gain / 20.0)
        trim = np.minimum(0.0, 20.0 * np.log10(ceiling / np.maximum(peaks * factor, 1e-9)))
        if trim.min() < 0.0:
            held = ndimage.minimum_filter1d(trim, 45, origin=10, mode="nearest")
            smooth = ndimage.gaussian_filter1d(held, 4, truncate=2.5, mode="nearest")
            env = np.interp(np.arange(len(y)) / size, np.arange(len(smooth)), smooth)
            out = y * (10.0 ** ((gain + env) / 20.0))
        else:
            out = y * factor
        out_pad = np.pad(out, (0, max(0, round(rate * 0.4) - len(out))))
        with np.errstate(divide="ignore", invalid="ignore"):
            after = _integrated_loudness_bs1770(out_pad, rate)
        if (
            not np.isfinite(after)
            or not np.isfinite(before)
            or before <= -55.0
            or gain >= 24.0
            or (target_lufs - after) < 0.06
        ):
            break
        gain = min(24.0, gain + target_lufs - after)
    peak = float(np.max(np.abs(out)))
    if peak > ceiling:
        out = out * (ceiling / peak)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# High-Level Caramel-2 Engine
# ---------------------------------------------------------------------------

def _guidance_schedule(n_steps: int, name: str = "cosine125_180") -> Tuple[np.ndarray, np.ndarray, int]:
    kind, lo, hi = SCHEDULES[name]
    t = np.linspace(1.0, 0.0, n_steps + 1, dtype=np.float32)
    t = t + (np.cos(math.pi / 2.0 * t) - 1.0 + t)
    zero = max(1, int((n_steps + 1) * 0.04))
    w = [0.0] * zero
    for i in range(n_steps - zero):
        u = i / max(1, n_steps - zero - 1)
        if kind == "cosine":
            u = (1.0 - math.cos(math.pi * u)) / 2.0
        elif kind == "flat":
            u = 0.0
        w.append(lo + (hi - lo) * u)
    return t, np.array(w, dtype=np.float32), zero


def _score_candidates(candidates: list, ref_feat: np.ndarray, sr: int = SAMPLE_RATE) -> int:
    """Rank batched candidates by single-voice clarity, clean pauses, speaker match, and pace consensus."""
    if len(candidates) == 1:
        return 0

    if ref_feat.ndim == 1:
        ref_vec = ref_feat.astype(np.float32)
    else:
        ref_flat = ref_feat.reshape(-1, ref_feat.shape[-1]).astype(np.float32)
        ref_norms = np.linalg.norm(ref_flat, axis=1)
        ref_vec = ref_flat[ref_norms >= np.percentile(ref_norms, 25)].mean(axis=0)
    ref_vec = ref_vec / (np.linalg.norm(ref_vec) + 1e-8)

    sos_voice = signal.butter(3, [80.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    sos_mid = signal.butter(3, [150.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    win, hop, nfft = int(0.030 * sr), int(0.010 * sr), 4096
    lag_lo, lag_hi, fry_lag = int(sr / 400), int(sr / 65), int(sr / 79)

    clean_durs = [len(w) / sr for _, w, stopped in candidates if stopped]
    all_durs = [len(w) / sr for _, w, _ in candidates]
    med_dur = float(np.median(clean_durs if clean_durs else all_durs))

    best_idx, best_score = 0, -1e9
    for idx, (patches_np, wav, stopped) in enumerate(candidates):
        dur = len(wav) / sr
        if len(wav) < win * 4:
            continue

        # 1. Single-voice harmonic clarity (HNR) & creaky vocal fry penalty
        band = signal.sosfilt(sos_voice, wav).astype(np.float32)
        n_f = (len(band) - win) // hop + 1
        strides = (band.strides[0] * hop, band.strides[0])
        frames = np.lib.stride_tricks.as_strided(band, shape=(n_f, win), strides=strides)
        frms = np.sqrt(np.mean(frames * frames, axis=1))
        p90 = float(np.percentile(frms, 90)) + 1e-8
        voiced = frames[frms > max(0.012, 0.25 * p90)]
        if len(voiced) >= 4:
            v = voiced - voiced.mean(axis=1, keepdims=True)
            spec = np.fft.rfft(v, n=nfft, axis=1)
            ac = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=nfft, axis=1)
            e0 = ac[:, 0:1] + 1e-8
            r_win = ac[:, lag_lo:lag_hi] / e0
            peaks = r_win.max(axis=1)
            peak_lags = r_win.argmax(axis=1) + lag_lo
            hnr = float(np.median(peaks))
            fry_frac = float(np.mean(peak_lags > fry_lag))
        else:
            hnr, fry_frac = 0.0, 1.0

        # 2. Pause-gap crosstalk / background murmur penalty
        mid = signal.sosfilt(sos_mid, wav).astype(np.float32)
        m_frames = np.lib.stride_tricks.as_strided(
            mid, shape=(n_f, win), strides=(mid.strides[0] * hop, mid.strides[0])
        )
        mrms = np.sqrt(np.mean(m_frames * m_frames, axis=1))
        inner = mrms[15:-15] if len(mrms) > 40 else mrms
        mp90 = float(np.percentile(inner, 90)) + 1e-8
        quiet = inner[inner <= np.percentile(inner, 35)]
        bleed = float(np.percentile(quiet, 75)) / mp90 if len(quiet) else 0.0
        bleed_pen = max(0.0, bleed - 0.03)

        # 3. Speaker timbre fidelity in latent patch space
        flat = patches_np.reshape(-1, patches_np.shape[-1]).astype(np.float32)
        norms = np.linalg.norm(flat, axis=1)
        active = flat[norms >= np.percentile(norms, 25)] if len(flat) > 4 else flat
        cand_vec = active.mean(axis=0)
        sim = float(np.dot(cand_vec, ref_vec) / (np.linalg.norm(cand_vec) + 1e-8))

        # 4. Batch duration consensus & clean stop
        dur_dev = abs(dur - med_dur) / max(med_dur, 1.0)
        stop_pen = 0.0 if stopped else 3.5

        score = 2.6 * hnr - 2.2 * fry_frac - 3.5 * bleed_pen + 1.6 * sim - 2.2 * dur_dev - stop_pen
        if score > best_score:
            best_score, best_idx = score, idx

    return best_idx


class CaramelEngine:
    def __init__(
        self,
        weights_dir: Optional[Path] = None,
        device: str = "auto",
        dtype: str = "auto",
        compile_model: bool = False,
        out_dir: Optional[Path] = None,
    ):
        self.weights_dir = Path(weights_dir) if weights_dir is not None else default_weights_dir()
        self.out_dir = Path(out_dir) if out_dir is not None else default_out_dir()
        self.device, self.dtype, self.device_label = resolve_device_and_dtype(device, dtype)

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.cfg = json.loads((self.weights_dir / "config.json").read_text())
        self.patch_size = int(self.cfg["patch_size"])
        self.feat_dim = int(self.cfg["feat_dim"])
        self.max_length = int(self.cfg["max_length"])

        self.tokenizer = CaramelTokenizer(self.weights_dir / "tokenizer.json")
        raw_voices = safetensors_load_file(str(self.weights_dir / "voices.safetensors"), device="cpu")
        self.voices: Dict[str, Dict[str, object]] = {
            v: {
                "bk": raw_voices[f"{v}.bk"].to(device=self.device, dtype=self.dtype),
                "bv": raw_voices[f"{v}.bv"].to(device=self.device, dtype=self.dtype),
                "rk": raw_voices[f"{v}.rk"].to(device=self.device, dtype=self.dtype),
                "rv": raw_voices[f"{v}.rv"].to(device=self.device, dtype=self.dtype),
                "vec": raw_voices[f"{v}.vec"].float().numpy().astype(np.float32),
            }
            for v in VOICES
            if f"{v}.bk" in raw_voices
        }

        self.model = CaramelAcousticModel(self.cfg)
        self.model.load_checkpoint(self.weights_dir / "model.safetensors", self.device, self.dtype)
        self.vocoder = CaramelVocoder(self.weights_dir / "vocoder.safetensors", self.cfg["vocoder_rates"], self.device)

        self._compile = bool(compile_model)
        self._flow_fn = self._make_flow_step()
        if self._compile:
            self._flow_fn = torch.compile(self._flow_fn, mode="reduce-overhead")
        self._sched_cache: Dict[Tuple[int, str], Tuple[List[float], List[float], torch.Tensor, int]] = {}

    def _make_flow_step(self):
        est = self.model.estimator

        def step(
            x: torch.Tensor,
            both_mu: torch.Tensor,
            t_emb: torch.Tensor,
            both_cond: torch.Tensor,
            w_s: float,
            dt_s: float,
        ) -> torch.Tensor:
            b = x.shape[0]
            vel = est.velocity(x, both_mu, t_emb, both_cond)
            pos_v, neg_v = vel[:b], vel[b:]
            pf, nf = pos_v.float().reshape(b, -1), neg_v.float().reshape(b, -1)
            st = torch.sum(pf * nf, dim=1, keepdim=True) / (torch.sum(nf * nf, dim=1, keepdim=True) + 1e-8)
            base = neg_v * st.reshape(b, 1, 1).to(pos_v.dtype)
            guided = base + (w_s * (pos_v - base).float()).to(pos_v.dtype)
            return x - (dt_s * guided.float()).to(x.dtype)

        return step

    def _get_schedule(self, n_steps: int, schedule: str = "cosine125_180"):
        key = (n_steps, schedule)
        if key not in self._sched_cache:
            t_span, w_np, zero = _guidance_schedule(n_steps, schedule)
            dts = [float(v) for v in (t_span[:-1] - t_span[1:])]
            ws = [float(v) for v in w_np]
            with torch.inference_mode():
                t_embs = self.model.estimator.time_table(t_span, self.device, self.dtype)
            self._sched_cache[key] = (dts, ws, t_embs, zero)
        return self._sched_cache[key]

    def _ar_step(
        self,
        lm_h: torch.Tensor,
        pred_feat: torch.Tensor,
        pos: int,
        bk: List[torch.Tensor],
        bv: List[torch.Tensor],
        rk: List[torch.Tensor],
        rv: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m = self.model
        stop = torch.argmax(m.stop_head(F.silu(m.stop_proj(lm_h))), dim=-1)
        emb = m.enc_to_lm_proj(m.feat_encoder(pred_feat[:, None, :, :]))
        nlm = m.base_lm.step(emb, bk, bv, pos)
        nlm_q = m.fsq_layer(nlm)
        rin = m.fusion_concat_proj(torch.cat([nlm_q, emb], dim=-1))
        nres = m.residual_lm.step(rin, rk, rv, pos)
        return stop, nlm_q[:, 0, :], nres[:, 0, :]

    def _prepare_prefix(self, text: str, voice: str, style: str, schedule: str, batch_size: int = 1):
        if voice not in self.voices:
            raise ValueError(f"Unknown voice {voice!r}. Choose from: {', '.join(VOICES)}")
        if style not in STYLES:
            raise ValueError(f"Unknown tone {style!r}. Choose from: {', '.join(STYLES)}")
        if schedule not in SCHEDULES:
            raise ValueError(f"Unknown schedule {schedule!r}. Choose from: {', '.join(SCHEDULES)}")

        prompt_text = f"({STYLES[style]}){text}" if STYLES[style] else text
        text_ids = self.tokenizer.encode(prompt_text) + [AUDIO_START_ID]
        v = self.voices[voice]
        ref_prefix_len = int(v["bk"].shape[3])

        prefix_len = ref_prefix_len + len(text_ids)
        cap = min(4096, 6 * (len(text_ids) - 1) + 10)
        cache_len = 512
        while cache_len < prefix_len + cap + 4:
            cache_len *= 2
        cache_len = min(cache_len, self.max_length)
        cap = min(cap, max(1, cache_len - prefix_len - 1))

        m = self.model
        tok_t = torch.tensor([text_ids], dtype=torch.long, device=self.device)
        text_emb = m.base_lm.embed_tokens(tok_t)
        enc_out, base_kvs = m.base_lm(
            text_emb, causal=True, past_kvs=(v["bk"], v["bv"]), pos_offset=ref_prefix_len
        )
        lm_h = enc_out[:, -1, :]

        res_in = m.fusion_concat_proj(torch.cat([enc_out, torch.zeros_like(enc_out)], dim=-1))
        res_out, res_kvs = m.residual_lm(
            res_in, causal=True, past_kvs=(v["rk"], v["rv"]), pos_offset=ref_prefix_len
        )
        res_h = res_out[:, -1, :]

        b = int(batch_size)
        if b > 1:
            lm_h = lm_h.repeat(b, 1)
            res_h = res_h.repeat(b, 1)

        def alloc_caches(kvs):
            ks, vs = [], []
            for k_pre, v_pre in kvs:
                _, n_kv, pre_len, h_dim = k_pre.shape
                kc = torch.empty((b, n_kv, cache_len, h_dim), device=self.device, dtype=self.dtype)
                vc = torch.empty((b, n_kv, cache_len, h_dim), device=self.device, dtype=self.dtype)
                kc[:, :, :pre_len, :] = k_pre
                vc[:, :, :pre_len, :] = v_pre
                ks.append(kc)
                vs.append(vc)
            return ks, vs

        bk, bv = alloc_caches(base_kvs)
        rk, rv = alloc_caches(res_kvs)
        prefix_cond = torch.zeros((b, self.patch_size, self.feat_dim), device=self.device, dtype=self.dtype)
        return lm_h, res_h, prefix_cond, bk, bv, rk, rv, prefix_len, cap

    def _make_noise(self, seed: int, cap: int, batch_size: int) -> torch.Tensor:
        noises = []
        for k in range(batch_size):
            gen = torch.Generator(device="cpu").manual_seed(int(seed) + k)
            noises.append(torch.randn((cap, 1, self.patch_size, self.feat_dim), generator=gen, dtype=torch.float32))
        return torch.cat(noises, dim=1).to(device=self.device, dtype=self.dtype)

    @torch.inference_mode()
    def _patches(
        self, text: str, voice: str, seed: int, steps: int, style: str, schedule: str
    ) -> Iterator[torch.Tensor]:
        lm_h, res_h, prefix_cond, bk, bv, rk, rv, prefix_len, cap = self._prepare_prefix(
            text, voice, style, schedule, batch_size=1
        )
        m = self.model
        dts, ws, t_embs, zero = self._get_schedule(steps, schedule)
        noise = self._make_noise(seed, cap, 1)

        for i in range(cap):
            mu = torch.cat([m.lm_to_dit_proj(lm_h), m.res_to_dit_proj(res_h)], dim=-1).reshape(1, 2, -1)
            both_mu = torch.cat([mu, torch.zeros_like(mu)], dim=0)
            cp = m.estimator.cond_proj(prefix_cond)
            both_cond = torch.cat([cp, cp], dim=0)

            x = noise[i]
            for j in range(zero, steps):
                x = self._flow_fn(x, both_mu, t_embs[j], both_cond, ws[j], dts[j])
            pred = x

            stop, lm_h, res_h = self._ar_step(lm_h, pred, prefix_len + i, bk, bv, rk, rv)
            prefix_cond = pred
            yield pred
            if i > 2 and int(stop[0].item()) == 1:
                break

    @torch.inference_mode()
    def _patches_batch(
        self,
        text: str,
        voice: str,
        seed: int,
        steps: int,
        style: str,
        schedule: str,
        batch_size: int,
    ) -> list:
        """Generate `batch_size` seeds in parallel using one shared prefix prefill."""
        b = max(1, min(4, int(batch_size)))
        if b == 1:
            seq = list(self._patches(text, voice, seed, steps, style, schedule))
            return [(torch.cat(seq, dim=1), True)]

        lm_h, res_h, prefix_cond, bk, bv, rk, rv, prefix_len, cap = self._prepare_prefix(
            text, voice, style, schedule, batch_size=b
        )
        m = self.model
        dts, ws, t_embs, zero = self._get_schedule(steps, schedule)
        noise = self._make_noise(seed, cap, b)

        seqs: List[List[torch.Tensor]] = [[] for _ in range(b)]
        done = [False] * b
        finish_lens: List[int] = []
        runaway_cap = cap

        for i in range(cap):
            mu = torch.cat([m.lm_to_dit_proj(lm_h), m.res_to_dit_proj(res_h)], dim=-1).reshape(b, 2, -1)
            both_mu = torch.cat([mu, torch.zeros_like(mu)], dim=0)
            cp = m.estimator.cond_proj(prefix_cond)
            both_cond = torch.cat([cp, cp], dim=0)

            x = noise[i]
            for j in range(zero, steps):
                x = self._flow_fn(x, both_mu, t_embs[j], both_cond, ws[j], dts[j])
            pred = x

            stop, lm_h, res_h = self._ar_step(lm_h, pred, prefix_len + i, bk, bv, rk, rv)
            prefix_cond = pred

            stops = stop.tolist()
            for k in range(b):
                if not done[k]:
                    seqs[k].append(pred[k : k + 1])
                    if i > 2 and int(stops[k]) == 1:
                        done[k] = True
                        finish_lens.append(i + 1)

            if all(done):
                break
            if len(finish_lens) >= (b + 1) // 2:
                runaway_cap = min(cap, int(np.median(finish_lens) * 1.35) + 4)
            if i + 1 >= runaway_cap:
                break

        return [(torch.cat(seqs[k], dim=1), done[k]) for k in range(b)]

    def stream(
        self,
        text: str,
        voice: str = VOICES[0],
        *,
        seed: int = 697,
        steps: int = 7,
        style: str = "normal",
        schedule: str = "cosine125_180",
    ) -> Iterator[np.ndarray]:
        """Yield contiguous mono samples as the model speaks, without writing a file."""
        state: dict = {}
        pending: List[torch.Tensor] = []
        for patch in self._patches(text, voice, seed, steps, style, schedule):
            pending.append(patch)
            if len(pending) == 2:  # 320 ms of audio
                yield self.vocoder.decode(torch.cat(pending, dim=1), state)
                pending.clear()
        if pending:
            yield self.vocoder.decode(pending[0], state)

    def generate(
        self,
        text: str,
        voice: str = "caramel-2-female",
        seed: int = 697,
        steps: int = 16,
        style: str = "normal",
        schedule: str = "cosine125_180",
        output: Optional[Path] = None,
        best_of: int = 4,
    ) -> Tuple[Path, float, float]:
        if steps < 2:
            raise ValueError("steps must be at least 2.")
        t0 = time.perf_counter()
        raw_cands = self._patches_batch(text, voice, seed, steps, style, schedule, best_of)
        decoded = []
        for patches_t, stopped in raw_cands:
            wav = self.vocoder.decode(patches_t)
            decoded.append((patches_t.detach().float().cpu().numpy().astype(np.float32), wav, stopped))
        best_idx = _score_candidates(decoded, self.voices[voice]["vec"], SAMPLE_RATE)
        wav = _master_audio(decoded[best_idx][1], SAMPLE_RATE)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        out_dir = self.out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        if output is None:
            name = f"{voice}_{time.strftime('%Y%m%d_%H%M%S')}"
            out_path, take = out_dir / f"{name}.wav", 2
            while out_path.exists():
                out_path, take = out_dir / f"{name}_{take}.wav", take + 1
        else:
            output = Path(output)
            if output.suffix.lower() != ".wav":
                output = output.with_name(output.name + ".wav")
            out_path = output if output.is_absolute() else out_dir / output.name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), wav, SAMPLE_RATE, subtype="PCM_24")

        elapsed = time.perf_counter() - t0
        duration = len(wav) / SAMPLE_RATE
        return out_path, duration, elapsed


def main():
    parser = argparse.ArgumentParser(description="Caramel-2 speech synthesis on Linux (PyTorch: CUDA / ROCm / CPU).")
    parser.add_argument(
        "text",
        nargs="?",
        help="Text to speak (supports natural punctuation, um/uh, and <p:200>/<p:500>/<p:900>).",
    )
    parser.add_argument("-v", "--voice", choices=VOICES, default="caramel-2-female", help="Voice (default: caramel-2-female).")
    parser.add_argument("--tone", choices=tuple(STYLES), default="normal", help="Delivery tone (default: normal).")
    parser.add_argument("--schedule", choices=tuple(SCHEDULES), default="cosine125_180", help="Guidance schedule.")
    parser.add_argument("-o", "--output", type=Path, help="Output file name, saved inside generations/ (or a full path).")
    parser.add_argument("--seed", type=int, default=697, help="Random seed (default: 697).")
    parser.add_argument("--steps", type=int, default=16, help="Flow steps (default: 16; 10 is faster).")
    parser.add_argument(
        "--best-of",
        type=int,
        default=4,
        choices=(1, 2, 3, 4),
        help="Parallel candidates to generate and auto-select from (default: 4).",
    )
    parser.add_argument("--device", default="auto", help="Device: auto, cuda, rocm, cpu, or mps (default: auto).")
    parser.add_argument("--dtype", default="auto", choices=("auto", "bf16", "fp16", "fp32"), help="Model compute dtype.")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile for flow steps (faster on GPU after warmup).")
    parser.add_argument("--weights-dir", type=Path, default=None, help="Directory holding Caramel-2 weights.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory for generated WAV files.")
    parser.add_argument("--download", action="store_true", help="Download model weights from Hugging Face if missing.")
    args = parser.parse_args()

    weights_dir = args.weights_dir or default_weights_dir()
    if args.download:
        download_weights(weights_dir)
        if not args.text:
            return

    if not args.text or not args.text.strip():
        parser.error("there is no text to speak (pass text, or --download to fetch weights)")
    if args.steps < 2:
        parser.error("--steps must be at least 2")
    if not (weights_dir / "model.safetensors").exists():
        parser.error(
            f"the model isn't in {weights_dir}. Run with --download (or `caramel-download`) to fetch it (~2.4 GB)."
        )

    engine = CaramelEngine(
        weights_dir=weights_dir,
        device=args.device,
        dtype=args.dtype,
        compile_model=args.compile,
        out_dir=args.out_dir,
    )
    print(f"Using {engine.device_label}", file=sys.stderr, flush=True)
    path, duration, elapsed = engine.generate(
        args.text,
        voice=args.voice,
        seed=args.seed,
        steps=args.steps,
        style=args.tone,
        schedule=args.schedule,
        output=args.output,
        best_of=args.best_of,
    )
    print(f"Saved {path} ({duration:.2f}s audio in {elapsed:.2f}s)")


if __name__ == "__main__":
    main()
