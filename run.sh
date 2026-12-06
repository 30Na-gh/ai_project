#!/usr/bin/env bash
# One-line offline launch (Linux / macOS / Git Bash):
#   bash run.sh   ->   http://127.0.0.1:8000
set -euo pipefail
cd "$(dirname "$0")"

if [ -x ".venv/Scripts/python.exe" ]; then
  PY=".venv/Scripts/python.exe"        # Windows venv via Git Bash
elif [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"                # Linux / macOS venv
else
  PY="$(command -v python3 || command -v python)"
fi

exec "$PY" -m uvicorn api.app:app --host 127.0.0.1 --port 8000