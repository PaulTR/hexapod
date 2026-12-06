#!/usr/bin/env bash
# Hexapod — Foolproof Launcher for stand.py (smooth read-then-stand utility)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ ! -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
    echo "Python virtual environment not found at $SCRIPT_DIR/.venv" >&2
    echo "Run: bash ~/Documents/pi/setup_pi.sh first!" >&2
    exit 1
fi

exec "$SCRIPT_DIR/.venv/bin/python" "$SCRIPT_DIR/stand.py" "$@"
