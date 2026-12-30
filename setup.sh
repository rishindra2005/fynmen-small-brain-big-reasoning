#!/usr/bin/env bash
# One-time setup: Python environment + model weights. Usage: ./setup.sh        (NVIDIA GPU with 8 GB or more, Linux)
# WEIGHTS=/path/to/weights ./setup.sh   uses weights you already have.
set -euo pipefail; cd "$(dirname "$0")"
REPO=risheendra/fynmen-qwen3.5-2b-puzzles; REV=v3.0; SHA=c1a5c3ae408fb25123e3ed98a2da14922600009b392a63a9e83457d9c0971521; SHA_A=8b375de1f287b7a2d42961cca291afa3c932b3419583af1fa8b787197da94b95
command -v uv >/dev/null || { echo "Installing uv"; python3 -m pip install --user -q uv; export PATH="$HOME/.local/bin:$PATH"; }
[ -d .venv ] || uv venv -q --python "${PYTHON:-3.14}" .venv
uv pip install -q --python .venv/bin/python -r requirements.txt
if [ -n "${WEIGHTS:-}" ]; then [ -e weights ] || ln -s "$(realpath "$WEIGHTS")" weights
elif [ ! -s weights/base/model.safetensors ]; then .venv/bin/python -c "from huggingface_hub import snapshot_download as d; d('$REPO', revision='$REV', local_dir='weights')"; fi
printf "%s  %s\n" "$SHA" weights/base/model.safetensors "$SHA_A" weights/adapter/adapter_model.safetensors | sha256sum -c -
echo "Ready. Try: ./run_demo.sh"
