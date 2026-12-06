#!/usr/bin/env bash
# Quick Phase Verification Script (Linux / macOS)
# Usage: bash verify_phase.sh
set -euo pipefail

echo "=== 1. Checking for Forbidden Libraries ==="
if grep -rnEi "(networkx|rank_bm25|langchain|llama_index|sklearn|scikit-learn|deap)" \
    --include="*.py" --include="requirements.txt" \
    --exclude-dir=".venv" --exclude-dir="venv" --exclude-dir=".git" --exclude-dir="__pycache__" .; then
    echo "[FAIL] Forbidden libraries found!"
    exit 1
else
    echo "[PASS] Zero forbidden libraries found."
fi

echo ""
echo "=== 2. Checking UI for External CDN / HTTP Asset Links ==="
if [ -d "ui" ]; then
    if grep -rnEi "(src|href|url)[[:space:]]*[=(][[:space:]]*['\"]?https?://" ui/; then
        echo "[FAIL] External CDN/HTTP links found in ui/!"
        exit 1
    else
        echo "[PASS] Zero CDN links in ui/."
    fi
else
    echo "[SKIP] ui/ not created yet (expected before Phase 4)."
fi

echo ""
echo "=== 3. Running pytest ==="
if [ -x ".venv/Scripts/python.exe" ]; then
  PY=".venv/Scripts/python.exe"        # Windows venv via Git Bash
elif [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"                # Linux / macOS venv
else
  PY="$(command -v python3 || command -v python)"
fi
"$PY" -m pytest -v
echo "[PASS] All tests passed!"
