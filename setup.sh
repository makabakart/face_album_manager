#!/usr/bin/env sh
# One-time Linux / macOS setup: creates .venv and installs the CPU runtime.
set -eu
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
if [ ! -x ".venv/bin/python" ]; then
    echo "Creating virtual environment in .venv"
    "$PY" -m venv .venv
fi

PY=".venv/bin/python"
"$PY" -m pip install --upgrade pip
"$PY" -m pip install -r requirements.txt
"$PY" -m pip install -r requirements-face.txt

echo
echo "Setup complete."
echo "  1. Put the buffalo_l ONNX files in models/buffalo_l (see models/README.md)."
echo "  2. ./run.sh"
