#!/usr/bin/env bash
# One-time setup: Python environment + model weights. Usage: ./setup.sh        (NVIDIA GPU with 8 GB or more, Linux)
# WEIGHTS=/path/to/weights ./setup.sh   uses weights you already have.
set -euo pipefail; cd "$(dirname "$0")"
REPO=risheendra/fynmen-qwen3.5-2b-puzzles; REV=v2.0; SHA=c1a5c3ae408fb25123e3ed98a2da14922600009b392a63a9e83457d9c0971521; SHA_A=30d513c39ab885bdeb48fddda565b16fc4793c58cb595a7b77e3b0f64a5d3a50
command -v uv >/dev/null || { echo "Installing uv"; python3 -m pip install --user -q uv; export PATH="$HOME/.local/bin:$PATH"; }
[ -d .venv ] || uv venv -q --python "${PYTHON:-3.14}" .venv
uv pip install -q --python .venv/bin/python -r requirements.txt
if [ -n "${WEIGHTS:-}" ]; then [ -e weights ] || ln -s "$(realpath "$WEIGHTS")" weights
elif [ ! -s weights/base/model.safetensors ]; then .venv/bin/python -c "from huggingface_hub import snapshot_download as d; d('$REPO', revision='$REV', local_dir='weights')"; fi
printf "%s  %s\n" "$SHA" weights/base/model.safetensors "$SHA_A" weights/adapter/adapter_model.safetensors | sha256sum -c -
echo "Ready. Try: ./run_demo.sh"
