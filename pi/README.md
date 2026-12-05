# Hexapod Pi 5 — Quick Reference Card

This self-contained folder lives on your Raspberry Pi 5 at `~/Documents/pi/` (copied from your laptop via `scp -r pi <user>@hexapod.local:~/Documents/`).

---

## First-Time Setup (Run Once on the Pi 5)

```bash
bash ~/Documents/pi/setup_pi.sh
sudo reboot
```

`setup_pi.sh` enables `usb_max_current_enable=1`, installs the `/dev/hexapod_servos` and `/dev/hexapod_cam` udev symlinks, applies Raspberry Pi 5 Xbox Series X Bluetooth BLE fixes, and creates `.venv` with `pyserial` + `evdev`.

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
- Walk from your laptop keyboard over SSH (no gamepad needed): `./run.sh --keyboard`
- Practice controls safely without moving any servos: `./run.sh --dry-run`
- Stand smoothly and auto-release torque when done: `./stand.sh --release`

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

---

## Safe Shutdown (Every Time!)

1. Press **B** on the controller so all 18 motors relax.
2. Press **`Ctrl+C`** in the terminal to stop `walk.py`.
3. Run `sudo shutdown -h now` and wait ~10 seconds for the Pi 5 green LED to stop blinking.
4. **Then** open the WAGO 221-413 levers to disconnect the 12V battery.
