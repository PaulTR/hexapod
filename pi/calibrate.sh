#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Error: Python virtualenv not found at $PYTHON_BIN"
    echo "Run: bash ~/Documents/pi/setup_pi.sh first!"
    exit 1
fi

exec "$PYTHON_BIN" "$SCRIPT_DIR/calibrate.py" "$@"
