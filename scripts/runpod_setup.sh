#!/usr/bin/env bash
# One-shot setup for a fresh RunPod / Lambda / any Ubuntu CUDA box.
#   curl -LsSf https://raw.githubusercontent.com/krishs0404/nanoserve/main/scripts/runpod_setup.sh | bash
# or, after cloning:  bash scripts/runpod_setup.sh
set -euo pipefail

cd "${WORKDIR:-/workspace}"
if [ ! -d nanoserve ]; then
  git clone https://github.com/krishs0404/nanoserve.git
fi
cd nanoserve

# uv
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# keep caches on the persistent volume so pod restarts don't re-download
export UV_CACHE_DIR=/workspace/.cache/uv
export HF_HOME=/workspace/.cache/huggingface
grep -q HF_HOME ~/.bashrc 2>/dev/null || cat >> ~/.bashrc <<'RC'
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR=/workspace/.cache/uv
export HF_HOME=/workspace/.cache/huggingface
RC

uv sync --extra cu128 --extra hf --extra train

uv run python - <<'PY'
import torch
print("torch", torch.__version__, "| cuda", torch.version.cuda, "| gpus:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(" ", i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
try:
    import triton
    print("triton", triton.__version__)
except ImportError:
    print("triton NOT installed")
PY

# optional: vLLM baseline in its own venv (it pins its own torch)
if [ "${WITH_VLLM:-0}" = "1" ]; then
  uv venv .venv-vllm --python 3.12
  VIRTUAL_ENV=.venv-vllm uv pip install vllm
  VIRTUAL_ENV=.venv-vllm uv pip install -e . --no-deps
fi

echo
echo "next:"
echo "  huggingface-cli login            # only needed for gated meta-llama/* models"
echo "  uv run pytest -m 'm1 or m5' -v   # GPU tests now run"
