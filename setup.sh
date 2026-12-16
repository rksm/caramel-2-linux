#!/usr/bin/env bash
set -euo pipefail

# Non-Nix Linux setup helper using uv (mirrors upstream macOS setup).
# Usage:
#   ./setup.sh            # auto-detect NVIDIA GPU (CUDA) or fall back to CPU
#   ./setup.sh cuda       # force PyTorch CUDA wheel
#   ./setup.sh rocm       # force PyTorch ROCm wheel
#   ./setup.sh cpu        # force PyTorch CPU wheel

MODE="${1:-auto}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if ! command -v uv >/dev/null 2>&1; then
  echo "error: uv is required (or on NixOS, use 'nix run .#caramel' / 'nix run .#caramel-cuda')." >&2
  exit 1
fi

if [ "$MODE" = "auto" ]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    MODE="cuda"
  elif command -v rocminfo >/dev/null 2>&1 && rocminfo >/dev/null 2>&1; then
    MODE="rocm"
  else
    MODE="cpu"
  fi
fi

echo "Setting up Caramel-2 Linux venv (backend: $MODE)..."
uv venv --python 3.12 .venv

case "$MODE" in
  cuda)
    uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu126
    ;;
  rocm)
    uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/rocm6.2.4
    ;;
  cpu)
    uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
    ;;
  *)
    echo "Unknown mode: $MODE (use auto, cuda, rocm, or cpu)" >&2
    exit 1
    ;;
esac

uv pip install --python .venv/bin/python \
  "safetensors>=0.4.5" \
  "tokenizers==0.22.2" \
  "numpy>=2.0" \
  "scipy>=1.15" \
  "soundfile>=0.13.1" \
  "pyloudnorm>=0.1.1" \
  "huggingface-hub>=0.28"

echo "Downloading Caramel-2 weights (~2.4 GB)..."
.venv/bin/python caramel.py --download

echo
echo "Done! Try:"
echo "  .venv/bin/python caramel.py \"Hey, um... I'm Caramel, running on Linux.\""
echo "  .venv/bin/python web.py"
