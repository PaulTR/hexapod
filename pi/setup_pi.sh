#!/usr/bin/env bash
# 18-DOF STS3215 Hexapod — One-Command Raspberry Pi 5 Setup Script
# Safe to run more than once (idempotent). Works on Raspberry Pi OS Bookworm & Trixie 64-bit.
#
# Usage:
#   bash ~/Documents/pi/setup_pi.sh
#   bash ~/Documents/pi/setup_pi.sh --skip-xpadneo
#   bash ~/Documents/pi/setup_pi.sh --skip-onnx

set -euo pipefail

SKIP_XPADNEO=0
SKIP_ONNX=0
SKIP_AUTOSTART=0
for arg in "$@"; do
    case "$arg" in
        --skip-xpadneo)
            SKIP_XPADNEO=1
            ;;
        --skip-onnx)
            SKIP_ONNX=1
            ;;
        --skip-autostart)
            SKIP_AUTOSTART=1
            ;;
        -h|--help)
            echo "Usage: bash setup_pi.sh [--skip-xpadneo] [--skip-onnx] [--skip-autostart]"
            echo ""
            echo "Configures a Raspberry Pi 5 for the 18-DOF STS3215 Hexapod:"
            echo "  [1/7] Full USB power on non-PD 5V buck (usb_max_current_enable=1)"
            echo "  [2/7] Stable /dev/hexapod_servos & /dev/hexapod_cam udev rules + user groups"
            echo "  [3/7] Minimal apt packages (python3-venv, bluez, git, evtest, python3-lgpio/gpiod)"
            echo "  [4/7] Xbox Series X Bluetooth Low Energy fixes (+ optional xpadneo)"
            echo "  [5/7] Local Python virtualenv (.venv) with pyserial + evdev (+ optional onnxruntime)"
            echo "  [6/7] Boot autostart systemd service (controlled by autostart.conf AUTOSTART=true/false)"
            echo "  [7/7] Next-step summary (reboot + optional EEPROM battery saver)"
            exit 0
            ;;
        *)
            echo "Error: Unknown option '$arg'" >&2
            echo "Usage: bash setup_pi.sh [--skip-xpadneo] [--skip-onnx] [--skip-autostart]" >&2
            exit 1
            ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_USER="${SUDO_USER:-$USER}"

echo "============================================================"
echo "  18-DOF STS3215 Hexapod — Raspberry Pi 5 Setup"
echo "  Install folder: $SCRIPT_DIR"
echo "  Target user:    $TARGET_USER"
echo "============================================================"
echo ""

# Helper: idempotently set key=value (or key = value) inside an INI section.
ensure_ini_setting() {
    local file_path="$1"
    local section="$2"
    local key="$3"
    local value="$4"
    local sep="${5:-=}"

    sudo python3 - "$file_path" "$section" "$key" "$value" "$sep" <<'PYEOF'
import os
import re
import sys

file_path, section, key, value, sep = sys.argv[1:6]
desired_line = f"{key}{sep}{value}\n"
section_header = f"[{section}]"

if os.path.exists(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
else:
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    lines = []

sec_re = re.compile(r"^\s*\[([^\]]+)\]\s*$")
key_re = re.compile(rf"^\s*#?\s*{re.escape(key)}\s*=")

in_target = False
sec_found = False
key_updated = False
insert_idx = None

for i, line in enumerate(lines):
    m = sec_re.match(line)
    if m:
        if in_target and not key_updated:
            insert_idx = i
            break
        in_target = (m.group(1).strip() == section)
        if in_target:
            sec_found = True
        continue

    if in_target and key_re.match(line):
        lines[i] = desired_line
        key_updated = True
        break

if not sec_found:
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    if lines and lines[-1].strip() != "":
        lines.append("\n")
    lines.append(f"{section_header}\n")
    lines.append(desired_line)
elif not key_updated:
    if insert_idx is None:
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        lines.append(desired_line)
    else:
        lines.insert(insert_idx, desired_line)

with open(file_path, "w", encoding="utf-8") as f:
    f.writelines(lines)
PYEOF
}

# ---------------------------------------------------------------------------
# [1/6] Unlock full Pi 5 USB power on non-USB-PD 5V buck converter
# ---------------------------------------------------------------------------
echo "[1/6] Enabling full Pi 5 USB power (usb_max_current_enable=1)..."

CONFIG_TXT=""
if [[ -f /boot/firmware/config.txt ]]; then
    CONFIG_TXT="/boot/firmware/config.txt"
elif [[ -f /boot/config.txt ]]; then
    CONFIG_TXT="/boot/config.txt"
fi

if [[ -n "$CONFIG_TXT" ]]; then
    if grep -qE '^[[:space:]]*usb_max_current_enable=1([[:space:]]|#|$)' "$CONFIG_TXT"; then
        echo "  Already enabled in $CONFIG_TXT."
    elif grep -qE '^[[:space:]]*#?[[:space:]]*usb_max_current_enable=' "$CONFIG_TXT"; then
        sudo sed -i -E 's/^[[:space:]]*#?[[:space:]]*usb_max_current_enable=.*/usb_max_current_enable=1/' "$CONFIG_TXT"
        echo "  Updated usb_max_current_enable=1 in $CONFIG_TXT."
    else
        printf '\n# Hexapod: unlock full 1.6A USB power on non-PD 5V buck converter\nusb_max_current_enable=1\n' | sudo tee -a "$CONFIG_TXT" >/dev/null
        echo "  Added usb_max_current_enable=1 to $CONFIG_TXT."
    fi
else
    echo "  Warning: Neither /boot/firmware/config.txt nor /boot/config.txt was found (skipping)."
fi
echo ""

# ---------------------------------------------------------------------------
# [2/6] Install udev rules (/dev/hexapod_servos & /dev/hexapod_cam) + user groups
# ---------------------------------------------------------------------------
echo "[2/6] Installing udev rules (/dev/hexapod_servos, /dev/hexapod_cam) & permissions..."

sudo tee /etc/udev/rules.d/99-hexapod.rules >/dev/null <<'EOF'
# Hexapod persistent device symlinks (Waveshare Bus Servo Adapter + UVC Camera)
# Waveshare Bus Servo Adapter USB-serial bridges:
#   CH340 (1a86:7523), CH343 (1a86:55d3), CP210x (10c4:ea60), FTDI (0403:6001)
SUBSYSTEM=="tty", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="7523", SYMLINK+="hexapod_servos", GROUP="dialout", MODE="0666"
SUBSYSTEM=="tty", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="55d3", SYMLINK+="hexapod_servos", GROUP="dialout", MODE="0666"
SUBSYSTEM=="tty", ATTRS{idVendor}=="10c4", ATTRS{idProduct}=="ea60", SYMLINK+="hexapod_servos", GROUP="dialout", MODE="0666"
SUBSYSTEM=="tty", ATTRS{idVendor}=="0403", ATTRS{idProduct}=="6001", SYMLINK+="hexapod_servos", GROUP="dialout", MODE="0666"

# 720P USB UVC Camera (index 0 = main video capture node)
SUBSYSTEM=="video4linux", ATTR{index}=="0", DRIVERS=="uvcvideo", SYMLINK+="hexapod_cam", MODE="0666"
EOF

sudo udevadm control --reload-rules
sudo udevadm trigger
sudo usermod -aG dialout,input "$TARGET_USER"
if getent group gpio >/dev/null 2>&1; then
    sudo usermod -aG gpio "$TARGET_USER"
    echo "  Installed /etc/udev/rules.d/99-hexapod.rules and added '$TARGET_USER' to dialout + input + gpio."
else
    echo "  Installed /etc/udev/rules.d/99-hexapod.rules and added '$TARGET_USER' to dialout + input."
fi
echo ""

# ---------------------------------------------------------------------------
# [3/6] Install minimal system packages
# ---------------------------------------------------------------------------
echo "[3/6] Installing minimal system packages (Python venv, Bluetooth, evtest, Pi 5 GPIO for Blinkt!)..."
sudo apt-get update -y
sudo apt-get install -y python3-venv python3-dev bluetooth bluez git evtest
sudo apt-get install -y fswebcam v4l-utils >/dev/null 2>&1 || true
sudo apt-get install -y python3-lgpio python3-gpiod >/dev/null 2>&1 || true
echo ""

# ---------------------------------------------------------------------------
# [4/6] Raspberry Pi 5 Xbox Series X Bluetooth Low Energy fixes (+ xpadneo)
# ---------------------------------------------------------------------------
echo "[4/6] Applying Raspberry Pi 5 Xbox Series X Bluetooth fixes..."

# Prevent Xbox Series X blinking-logo reconnect loop on BlueZ
ensure_ini_setting "/etc/bluetooth/input.conf" "General" "UserspaceHID" "true" "="

# Improve BLE pairing stability and reduce input latency
ensure_ini_setting "/etc/bluetooth/main.conf" "General" "Privacy" "device" " = "
ensure_ini_setting "/etc/bluetooth/main.conf" "General" "JustWorksRepairing" "always" " = "
ensure_ini_setting "/etc/bluetooth/main.conf" "General" "FastConnectable" "true" " = "
ensure_ini_setting "/etc/bluetooth/main.conf" "LE" "MinConnectionInterval" "7" "="
ensure_ini_setting "/etc/bluetooth/main.conf" "LE" "MaxConnectionInterval" "9" "="
ensure_ini_setting "/etc/bluetooth/main.conf" "LE" "ConnectionLatency" "0" "="

# Disable Bluetooth ERTM (classic fix for Xbox controllers on Linux)
MODPROBE_BT="/etc/modprobe.d/bluetooth.conf"
if [[ -f "$MODPROBE_BT" ]] && grep -qF "options bluetooth disable_ertm=Y" "$MODPROBE_BT"; then
    echo "  $MODPROBE_BT already has disable_ertm=Y."
else
    echo "options bluetooth disable_ertm=Y" | sudo tee -a "$MODPROBE_BT" >/dev/null
    echo "  Wrote disable_ertm=Y to $MODPROBE_BT."
fi

install_xpadneo() {
    if command -v dkms >/dev/null 2>&1 && dkms status 2>/dev/null | grep -qi "hid-xpadneo"; then
        echo "  xpadneo DKMS driver is already installed."
        return 0
    fi
    echo "  Installing optional xpadneo Xbox driver (best-effort)..."
    if ! sudo apt-get install -y dkms linux-headers-rpi-2712; then
        sudo apt-get install -y dkms raspberrypi-kernel-headers || return 1
    fi
    rm -rf /tmp/xpadneo
    git clone --depth 1 https://github.com/atar-axis/xpadneo.git /tmp/xpadneo || return 1
    (cd /tmp/xpadneo && sudo ./install.sh) || return 1
    rm -rf /tmp/xpadneo || true
}

if [[ "$SKIP_XPADNEO" -eq 1 ]]; then
    echo "  Note: xpadneo skipped (--skip-xpadneo); native Bluetooth BLE + USB-C still work!"
else
    if install_xpadneo; then
        echo "  xpadneo installed successfully."
    else
        rm -rf /tmp/xpadneo || true
        echo "  Note: xpadneo skipped; native Bluetooth BLE + USB-C still work!"
    fi
fi

sudo systemctl enable bluetooth >/dev/null 2>&1 || true
sudo systemctl restart bluetooth || true
echo "  Bluetooth service restarted."
echo ""

# ---------------------------------------------------------------------------
# [5/6] Create Python virtual environment and install pyserial + evdev
# ---------------------------------------------------------------------------
echo "[5/6] Creating Python virtual environment at $SCRIPT_DIR/.venv..."

run_as_target_user() {
    if [[ "$(id -u)" -eq 0 && "$TARGET_USER" != "root" ]]; then
        sudo -u "$TARGET_USER" "$@"
    else
        "$@"
    fi
}

if [[ ! -d "$SCRIPT_DIR/.venv" ]]; then
    run_as_target_user python3 -m venv --system-site-packages "$SCRIPT_DIR/.venv"
elif [[ -f "$SCRIPT_DIR/.venv/pyvenv.cfg" ]]; then
    # Ensure existing venvs can see system python3-lgpio / python3-gpiod for Pimoroni Blinkt!
    sed -i -E 's/^include-system-site-packages[[:space:]]*=[[:space:]]*false/include-system-site-packages = true/' "$SCRIPT_DIR/.venv/pyvenv.cfg" || true
fi

run_as_target_user "$SCRIPT_DIR/.venv/bin/pip" install --upgrade pip >/dev/null 2>&1 || true
run_as_target_user "$SCRIPT_DIR/.venv/bin/pip" install -r "$SCRIPT_DIR/requirements.txt"
echo "  Installed core Python dependencies (pyserial, evdev) into $SCRIPT_DIR/.venv."

if [[ "$SKIP_ONNX" -eq 1 ]]; then
    echo "  Note: ONNX Runtime skipped (--skip-onnx); analytical IK and pure-Python policy fallback still work."
elif [[ -f "$SCRIPT_DIR/requirements-policy.txt" ]]; then
    echo "  Installing optional ONNX policy runtime (requirements-policy.txt)..."
    if run_as_target_user "$SCRIPT_DIR/.venv/bin/pip" install -r "$SCRIPT_DIR/requirements-policy.txt"; then
        echo "  Installed ONNX policy runtime (onnxruntime, numpy) into $SCRIPT_DIR/.venv."
    else
        echo "  Warning: Could not install onnxruntime on this architecture (non-fatal; pure-Python policy fallback & analytical IK still work!)."
    fi
fi
echo ""

# ---------------------------------------------------------------------------
# [6/7] Install systemd boot autostart service (controlled by autostart.conf)
# ---------------------------------------------------------------------------
echo "[6/7] Configuring boot autostart service (hexapod-walk.service)..."

if [[ "$SKIP_AUTOSTART" -eq 1 ]]; then
    echo "  Skipped boot autostart service (--skip-autostart)."
elif command -v systemctl >/dev/null 2>&1; then
    if [[ ! -f "$SCRIPT_DIR/autostart.conf" ]]; then
        run_as_target_user tee "$SCRIPT_DIR/autostart.conf" >/dev/null <<'EOF'
# 18-DOF STS3215 Hexapod — Boot Autostart Configuration
# Set AUTOSTART=false to exit early on boot without launching walk.py.
AUTOSTART=true
EXTRA_ARGS=""
EOF
    fi
    sudo tee /etc/systemd/system/hexapod-walk.service >/dev/null <<EOF
[Unit]
Description=18-DOF STS3215 Hexapod Walking Runtime
After=multi-user.target bluetooth.target
Wants=bluetooth.target

[Service]
Type=simple
User=$TARGET_USER
WorkingDirectory=$SCRIPT_DIR
ExecStart=/bin/bash $SCRIPT_DIR/run.sh --autostart
Restart=on-failure
RestartSec=5
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
EOF
    sudo systemctl daemon-reload
    sudo systemctl enable hexapod-walk.service >/dev/null 2>&1 || true
    echo "  Installed & enabled hexapod-walk.service (edit $SCRIPT_DIR/autostart.conf AUTOSTART=true|false)."
else
    echo "  Note: systemctl not available — skipping systemd service install."
fi
echo ""

# ---------------------------------------------------------------------------
# [7/7] Friendly completion summary
# ---------------------------------------------------------------------------
echo "[7/7] All done! Hexapod Pi 5 setup finished cleanly."
echo ""
echo "============================================================"
echo "  NEXT STEPS"
echo "============================================================"
echo "  1. (Optional battery saver — recommended!)"
echo "     Run:  sudo rpi-eeprom-config --edit"
echo "     Set:  POWER_OFF_ON_HALT=1"
echo "     This keeps your KBT 12V battery from trickling down after shutdown."
echo ""
echo "  2. Reboot ONCE so the USB power setting, permissions, Bluetooth fixes, and boot autostart activate:"
echo "     sudo reboot"
echo "     (Toggle boot autostart anytime by editing $SCRIPT_DIR/autostart.conf -> AUTOSTART=true|false)"
echo "     (Watch boot logs: journalctl -u hexapod-walk -f  |  Stop service: sudo systemctl stop hexapod-walk)"
echo ""
echo "  3. After reconnecting over SSH, test your hardware:"
echo "     ~/Documents/pi/.venv/bin/python ~/Documents/pi/blinkt_status.py --demo"
echo "     ~/Documents/pi/.venv/bin/python ~/Documents/pi/test_controller.py"
echo "     ~/Documents/pi/run.sh --scan"
echo "     ~/Documents/pi/stand.sh"
echo "     ~/Documents/pi/run.sh"
echo "     ~/Documents/pi/run.sh --policy ~/Documents/pi/policies/stand_policy.onnx"
echo "============================================================"
