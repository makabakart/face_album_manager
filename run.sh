#!/usr/bin/env sh
# FaceAlbumManager launcher for Linux / macOS.
set -eu
cd "$(dirname "$0")"

PY=".venv/bin/python"
[ -x "$PY" ] || PY="${PYTHON:-python3}"

PYTHONPATH="$(pwd):${PYTHONPATH:-}" \
PYTHONUTF8=1 \
PYTHONIOENCODING=utf-8 \
exec "$PY" -m app.serve
