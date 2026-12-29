#!/usr/bin/env bash
# One-time setup: Python environment + model weights. Usage: ./setup.sh        (NVIDIA GPU with 8 GB or more, Linux)
# WEIGHTS=/path/to/weights ./setup.sh   uses weights you already have.
set -euo pipefail; cd "$(dirname "$0")"
REPO=risheendra/fynmen-qwen3.5-2b-puzzles; REV=v1.0; SHA=5e6885da519d3bf6b6b706b5fb70811f0ff8f831fb24ae7146ee0c3f20ad3cee
command -v uv >/dev/null || { echo "Installing uv"; python3 -m pip install --user -q uv; export PATH="$HOME/.local/bin:$PATH"; }
[ -d .venv ] || uv venv -q --python "${PYTHON:-3.14}" .venv
uv pip install -q --python .venv/bin/python -r requirements.txt
if [ -n "${WEIGHTS:-}" ]; then [ -e weights ] || ln -s "$(realpath "$WEIGHTS")" weights
elif [ ! -s weights/base/model.safetensors ]; then .venv/bin/python -c "from huggingface_hub import snapshot_download as d; d('$REPO', revision='$REV', local_dir='weights')"; fi
echo "$SHA  weights/base/model.safetensors" | sha256sum -c -
echo "Ready. Try: ./run_demo.sh"
