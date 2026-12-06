#!/usr/bin/env bash
# Hexapod — Foolproof Launcher for walk.py (analytical IK or --policy <model.onnx>)
#
# Usage:
#   ./run.sh                         # Manual launch (always runs)
#   ./run.sh --autostart             # Boot launch: reads autostart.conf; exits 0 early if AUTOSTART=false
#   ./run.sh --autostart --config F  # Boot launch using an alternate config file
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AUTOSTART_MODE=0
CONF_FILE="$SCRIPT_DIR/autostart.conf"
PASS_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --autostart)
            AUTOSTART_MODE=1
            shift
            ;;
        --config)
            if [[ $# -lt 2 ]]; then
                echo "Error: --config requires a file path" >&2
                exit 2
            fi
            CONF_FILE="$2"
            shift 2
            ;;
        *)
            PASS_ARGS+=("$1")
            shift
            ;;
    esac
done

EXTRA_ARGS_ARR=()
if [[ "$AUTOSTART_MODE" -eq 1 ]]; then
    AUTOSTART_VAL="true"
    EXTRA_ARGS_RAW=""
    if [[ -f "$CONF_FILE" ]]; then
        while IFS= read -r raw_line || [[ -n "$raw_line" ]]; do
            # Strip comments and surrounding whitespace
            line="${raw_line%%#*}"
            line="${line#"${line%%[![:space:]]*}"}"
            line="${line%"${line##*[![:space:]]}"}"
            [[ -z "$line" ]] && continue
            case "$line" in
                AUTOSTART=*)
                    val="${line#AUTOSTART=}"
                    val="${val%\"}"
                    val="${val#\"}"
                    val="${val%\'}"
                    val="${val#\'}"
                    AUTOSTART_VAL="$(printf '%s' "$val" | tr '[:upper:]' '[:lower:]')"
                    ;;
                EXTRA_ARGS=*)
                    val="${line#EXTRA_ARGS=}"
                    val="${val%\"}"
                    val="${val#\"}"
                    val="${val%\'}"
                    val="${val#\'}"
                    EXTRA_ARGS_RAW="$val"
                    ;;
            esac
        done < "$CONF_FILE"
    fi

    case "$AUTOSTART_VAL" in
        false|0|no|off)
            echo "[hexapod] AUTOSTART=$AUTOSTART_VAL in $CONF_FILE — exiting early."
            exit 0
            ;;
        true|1|yes|on)
            echo "[hexapod] AUTOSTART=true in $CONF_FILE — starting walking runtime..."
            ;;
        *)
            echo "[hexapod] Unknown AUTOSTART='$AUTOSTART_VAL' in $CONF_FILE (expected true/false) — exiting early for safety." >&2
            exit 0
            ;;
    esac

    if [[ -n "$EXTRA_ARGS_RAW" ]]; then
        # Split whitespace-separated flags safely without eval
        read -r -a EXTRA_ARGS_ARR <<< "$EXTRA_ARGS_RAW"
    fi

    # On real Pi boot, wait briefly (up to 15 s) for USB servo adapter to enumerate unless --dry-run
    IS_DRY_RUN=0
    for a in "${EXTRA_ARGS_ARR[@]+"${EXTRA_ARGS_ARR[@]}"}" "${PASS_ARGS[@]+"${PASS_ARGS[@]}"}"; do
        [[ "$a" == "--dry-run" ]] && IS_DRY_RUN=1
    done
    if [[ "$IS_DRY_RUN" -eq 0 ]]; then
        for _ in $(seq 1 15); do
            if [[ -e /dev/hexapod_servos || -e /dev/ttyACM0 || -e /dev/ttyUSB0 ]]; then
                break
            fi
            sleep 1
        done
    fi
fi

if [[ ! -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
    echo "Python virtual environment not found at $SCRIPT_DIR/.venv" >&2
    echo "Run: bash $SCRIPT_DIR/setup_pi.sh first!" >&2
    exit 1
fi

exec "$SCRIPT_DIR/.venv/bin/python" -u "$SCRIPT_DIR/walk.py" \
    ${EXTRA_ARGS_ARR[@]+"${EXTRA_ARGS_ARR[@]}"} \
    ${PASS_ARGS[@]+"${PASS_ARGS[@]}"}
