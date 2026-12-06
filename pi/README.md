# Hexapod Pi 5 — Quick Reference Card

This self-contained folder lives on your Raspberry Pi 5 at `~/Documents/pi/` (copied from your laptop via `scp -r pi <user>@hexapod.local:~/Documents/`).

---

## First-Time Setup (Run Once on the Pi 5)

```bash
bash ~/Documents/pi/setup_pi.sh
sudo reboot
```

`setup_pi.sh` enables `usb_max_current_enable=1`, installs the `/dev/hexapod_servos` and `/dev/hexapod_cam` udev symlinks, installs native Pi 5 GPIO (`python3-lgpio` / `python3-gpiod` for Pimoroni Blinkt!), applies Raspberry Pi 5 Xbox Series X Bluetooth BLE fixes, creates `.venv` with `pyserial` + `evdev`, and installs the `hexapod-walk.service` boot autostart service.

### Boot Autostart Toggle (`autostart.conf`)
By default, the Pi starts `./run.sh --autostart` automatically on boot (in **DISARMED / Torque OFF** mode until you press **Menu (`≡`)** on the Xbox controller).

To disable boot autostart without removing the service (so it exits early on boot while manual `./run.sh` still works over SSH), edit `~/Documents/pi/autostart.conf`:

```ini
AUTOSTART=false
EXTRA_ARGS=""
```

Useful service commands:
```bash
journalctl -u hexapod-walk -f      # Watch live boot service logs
sudo systemctl stop hexapod-walk   # Stop the background service before running ./run.sh manually
sudo systemctl start hexapod-walk  # Start it back up
```

Make sure your laptop-generated `calibration.json` is inside `~/Documents/pi/calibration.json` (see `calibration.example.json` for the expected format).

---

## Everyday Commands

```bash
cd ~/Documents/pi

# 1. Check that all 18 motors respond on /dev/hexapod_servos
./run.sh --scan

# 2. Zero-calibrate motors one-by-one (position each motor by hand & hit Enter -> calibration.json)
./calibrate.sh                  # All 18 motors (or: ./calibrate.sh --leg FL  |  ./calibrate.sh --id 7)

# 3. Test your Xbox Series X controller (Bluetooth or USB-C)
.venv/bin/python test_controller.py

# 4. Smoothly stand up anytime (reads all 18 encoders first, eases over 3.0 s, zero snap!)
./stand.sh                      # Neutral stand (0°, +20°, -105°); add --pose cal for flat-bench pose

# 5. Start walking! (Starts DISARMED / torque OFF — completely safe)
./run.sh

# 6. Run a trained ONNX RL policy (see RL_TRAINING_GUIDE.md on your training machine)
./run.sh --policy policies/stand_policy.onnx
```

**Handy extra modes:**
- Enable 95A TPU slip-on foot shoes (`+10 mm` tibia reach → `104 mm`, `H=84 mm`): `./run.sh --tpu-shoes` *(off by default in `config.py`: `ENABLE_TPU_SHOES = False`, or set `HEXAPOD_TPU_SHOES=1` / `EXTRA_ARGS="--tpu-shoes"` in `autostart.conf`; pass `--no-tpu-shoes` to override)*
- Test your USB camera & check lens focus: `.venv/bin/python test_camera.py` (saves `camera_test.jpg` & prints the exact `scp` command for your Mac)
- Test your Pimoroni Blinkt! LED bar: `.venv/bin/python blinkt_status.py --demo` (or `--off` to clear)
- Walk from your laptop keyboard over SSH (no gamepad needed): `./run.sh --keyboard`
- Practice controls safely without moving any servos: `./run.sh --dry-run`
- Disable Blinkt! status LEDs on any run: add `--no-leds` to `./run.sh` or `./stand.sh`
- Stand smoothly and auto-release torque when done: `./stand.sh --release`

---

## Optional Pimoroni Blinkt! Status LEDs (40-Pin GPIO, BCM23/24)

Blinkt! support is **enabled by default** (`ENABLE_BLINKT_LEDS = True` in `config.py`). Plug the Blinkt! onto the Pi 5's 40-pin GPIO header (rounded corners facing up/outward; faces the front of the hexapod) and `walk.py` / `stand.py` drive it automatically via native Pi 5 `lgpio`/`gpiod`, turning all LEDs off cleanly on exit.

**Don't have a Blinkt!?** You can disable it anytime so `BCM23`/`BCM24` are never claimed:
- **Single run:** `./run.sh --no-leds` or `./stand.sh --no-leds`
- **Environment variable:** `export HEXAPOD_NO_LEDS=1`
- **Permanently:** set `ENABLE_BLINKT_LEDS = False` in `config.py`

| LED Pattern | Robot Status |
|---|---|
| **Blue sweeping scanner** | `DISARMED` — waiting for Xbox controller to connect |
| **Soft breathing Blue** | `DISARMED` — controller ready (press **Menu / Space** to arm) |
| **Amber filling bar (`0→8`)** | `ARMING` / `stand.py` smooth stand ramp in progress |
| **Solid Green / Teal / Lime / Cyan** | `ARMED` — analytical IK (`Tripod` / `Wave` / `Ripple` / `Pose`; animated wave while walking) |
| **Solid Mint-Green** | `stand.py` target pose reached & holding |
| **Cool-White / Ice-Cyan** | **Camera Look Mode** (holding `RT` to aim front camera with feet planted) |
| **Rolling Rainbow** | Performing a choreographed **Trick** (`Hold LT + A/X/Y/View`) |
| **Purple / Magenta glow** | `ARMED` — ONNX RL policy active |
| **Alternating Amber / Blue** | `ARMED` — controller disconnected (velocity zeroed, holding calm stand) |
| **Outer LEDs flashing Amber (`0 & 7`)** | Non-fatal warning: low battery (`< 10.6 V`) or warm servo (`> 60 °C`) |
| **Flashing Bright Red** | **E-Stop / Safety Cutoff** (low voltage `< 10.0 V`, over-temp `> 70 °C`, or missing servos) |

---

## Xbox Series X Controls

| Button / Stick | Action |
|---|---|
| **Menu (`≡`)** | **Arm & Stand Up** (smooth 1-second soft ramp) |
| **B** | **EMERGENCY STOP** (instant torque OFF / limp motors) |
| **Left Stick** | Walk Forward / Back & Strafe Left / Right |
| **Right Stick (Left / Right)** | Turn Left / Right |
| **LB / RB** | Speed Down / Up (40% / **60% Beginner default** / 80% / 100%) |
| **D-Pad Up / Down** | Raise / Lower body height |
| **A** | **Tripod** gait (default smooth walk) |
| **X** | **Wave** gait (extra stable, 5 legs on ground, lowest battery draw) |
| **Y** | **Ripple** gait |
| **View (`⧉`)** | Toggle Pose wiggle showcase / Stand |
| **Hold `RT` + Either Stick** | **Camera Look / Aim Mode** (feet stay planted — smoothly pitches nose up/down & pans left/right; release `RT` to level) |
| **Hold `LT` + `A`** | **Trick: Wave Hello** (shifts weight onto 5 legs, lifts Front-Right leg & waves 3×) |
| **Hold `LT` + `X`** | **Trick: Play Bow** (deep nose-down respectful bow, holds, rises smoothly) |
| **Hold `LT` + `Y`** | **Trick: Groove Dance** (circular hip sway + bounce + yaw shimmy) |
| **Hold `LT` + `View`** | **Trick: Crouch & Stretch** (low crouch → tall proud stretch → settle) |

---

## Safe Shutdown (Every Time!)

1. Press **B** on the controller so all 18 motors relax.
2. Press **`Ctrl+C`** in the terminal to stop `walk.py`.
3. Run `sudo shutdown -h now` and wait ~10 seconds for the Pi 5 green LED to stop blinking.
4. **Then** open the WAGO 221-413 levers to disconnect the 12V battery.
