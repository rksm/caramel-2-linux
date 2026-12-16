# Caramel-2 for Linux

A PyTorch Linux port and NixOS harness for [Caramel-2](https://cloudy.so/caramel) ([upstream repo](https://github.com/naklecha/caramel-2), [Hugging Face weights](https://huggingface.co/naklecha/caramel-2)).

It preserves the upstream macOS experience:
- Same `safetensors` weights (`model.safetensors`, `vocoder.safetensors`, `voices.safetensors`)
- Same two voices (`caramel-2-female`, `caramel-2-male`) and six tones (`normal`, `thinking`, `happy`, `excited`, `serious`, `shout`)
- Same pause tags (`<p:200>`, `<p:500>`, `<p:900>`), natural hesitations/stutters, best-of-4 take selection, and `-16 LUFS` voice mastering
- Same CLI (`caramel.py`), Python API (`CaramelEngine.generate` and `CaramelEngine.stream`), and local web UI (`web.py` on port 7860)
- Runs on **NVIDIA CUDA**, **AMD ROCm**, and **Linux CPU** via PyTorch (with a Nix flake for zero-setup NixOS use, plus `setup.sh` for `uv`)

## Quick start on NixOS (e.g. `storm`)

### 1. Download weights (~2.4 GB, once)

```bash
nix run .#download
```

By default, running inside a checkout stores weights in `./weights` and WAV files in `./generations`. Running from outside the checkout uses `~/.local/share/caramel-2/weights` and `./generations` (override with `--weights-dir` / `CARAMEL_WEIGHTS_DIR` and `--out-dir` / `CARAMEL_OUT_DIR`).

### 2. Generate speech (CLI)

Pick the flake app matching your hardware:

```bash
# NVIDIA GPU (CUDA, recommended if Storm has an NVIDIA GPU)
nix run .#caramel-cuda -- "Hey, um... I'm Caramel, running on Linux."

# AMD GPU (ROCm)
nix run .#caramel-rocm -- "Hey, um... I'm Caramel, running on Linux."

# CPU-only
nix run .#caramel -- "Hey, um... I'm Caramel, running on Linux."
```

Useful flags (matching upstream + Linux options):

| Option | Example |
| --- | --- |
| Voice | `-v caramel-2-male` or `-v caramel-2-female` (default) |
| Tone | `--tone normal\|thinking\|happy\|excited\|serious\|shout` |
| Faster single take | `--best-of 1` (and optionally `--steps 10`) |
| Seed | `--seed 42` |
| Output file | `-o hello.wav` |
| GPU compile speedup | `--compile` (uses `torch.compile` for flow steps) |
| Explicit device/dtype | `--device cuda\|rocm\|cpu`, `--dtype auto\|bf16\|fp16\|fp32` |

### 3. Local web UI (just like upstream `web.py`)

```bash
# NVIDIA GPU
nix run .#web-cuda

# AMD GPU
nix run .#web-rocm

# CPU-only
nix run .#web
```

Open `http://127.0.0.1:7860`. To expose it on a Tailscale address (e.g. on `storm`), pass `--host <tailscale-ip> --port 7860`.

## Quick start on non-Nix Linux (`uv`)

```bash
chmod +x setup.sh
./setup.sh          # auto-detects CUDA / ROCm / CPU (or pass cuda|rocm|cpu)
.venv/bin/python caramel.py "Honestly, you can make me say anything."
.venv/bin/python web.py
```

## Python API

```python
from caramel import CaramelEngine

engine = CaramelEngine()
path, seconds, took = engine.generate(
    "Honestly, you can make me say anything.",
    voice="caramel-2-female",
    style="happy",
)

# Streaming 48 kHz mono float32 chunks
for chunk in engine.stream("Hey, um... this is streaming from Linux!", voice="caramel-2-male"):
    ...
```

## Notes on PyTorch vs MLX on Linux

- **PyTorch (this harness)** works cleanly on NixOS with zero `nix-ld` / FHS hacks across NVIDIA CUDA (`torchWithCuda`), AMD ROCm (`torchWithRocm`), and CPU (`torch`). On AVX2-only CPUs (without AVX-512 BF16 / AMX), it automatically uses `float32`; on CUDA/ROCm GPUs it uses `bfloat16` (or `float16` on older GPUs).
- **Upstream MLX on Linux**: `mlx` in `nixpkgs` is CPU-only and substantially slower on CPU than PyTorch (over 15x slower in our test on `agent-4`). PyPI offers `mlx[cuda]` (`mlx-cuda-12` / `mlx-cuda-13`) for NVIDIA GPUs, which requires a FHS/`nix-ld` environment on NixOS and does not support AMD GPUs.

## License

Apache 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). Model weights and original architecture by [Cloudy](https://cloudy.so).
