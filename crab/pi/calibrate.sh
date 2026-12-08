#!/usr/bin/env bash
# 24-DOF STS3215 Crab Robot — Foolproof Launcher for calibrate.py
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PYTHON_BIN=""
for cand in \
    "$SCRIPT_DIR/.venv/bin/python" \
    "$SCRIPT_DIR/../.venv/bin/python" \
    "$SCRIPT_DIR/../pi/.venv/bin/python"; do
    if [[ -x "$cand" ]]; then
        PYTHON_BIN="$cand"
        break
    fi
done
if [[ -z "$PYTHON_BIN" ]]; then
    echo "Error: Python virtualenv not found at $SCRIPT_DIR/.venv" >&2
    echo "Run: bash $SCRIPT_DIR/setup_pi.sh first!" >&2
    exit 1
fi

exec "$PYTHON_BIN" "$SCRIPT_DIR/calibrate.py" "$@"
