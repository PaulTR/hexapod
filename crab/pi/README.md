# 24-DOF Crab Robot — Raspberry Pi 5 Quick Reference

Self-contained pure-Python Raspberry Pi 5 runtime for the **24-DOF STS3215 Crab Robot**: **6 walking legs (`FL, ML, RL, FR, MR, RR`, IDs `1..18`) + 2 independent 3-DOF front pincer claws (`CL, CR`, IDs `19..24`)** — zero NumPy, SciPy, MuJoCo, or ML dependencies.

---

## Setup on Raspberry Pi 5

Run once after copying `pi/` onto your Pi 5:

```bash
bash ./setup_pi.sh
sudo reboot
```

`setup_pi.sh` enables `usb_max_current_enable=1`, installs `/dev/crab_servos` and `/dev/crab_cam` udev symlinks, installs native Pi 5 GPIO (`python3-lgpio` / `python3-gpiod` for Pimoroni Blinkt!), applies Xbox Series X Bluetooth BLE fixes, creates `.venv` (`pyserial` + `evdev`), and installs `crab-walk.service`.

### Boot Autostart Toggle (`autostart.conf`)

Edit `autostart.conf` to toggle boot autostart (`AUTOSTART=true|false`) or pass `EXTRA_ARGS`:

```bash
journalctl -u crab-walk -f      # Watch live boot service logs
sudo systemctl stop crab-walk   # Stop the background service before running ./run.sh manually
sudo systemctl start crab-walk  # Start it back up
```

---

## Everyday Commands

```bash
# 1. Verify all 24 servos respond on /dev/crab_servos (or /dev/hexapod_servos)
./run.sh --scan

# 2. Zero-calibrate motors one-by-one -> calibration.json
./calibrate.sh                  # All 24 motors (IDs 1..24)
# Upgrading from an 18-servo hexapod? Import IDs 1..18 and zero ONLY the 6 new claw servos!
./calibrate.sh --import-hexapod ~/Documents/hexapod_pi/calibration.json --claws-only

# 3. Test your Xbox Series X controller (Bluetooth or USB-C)
./.venv/bin/python test_controller.py

# 4. Test the nose-mounted 32x32 USB UVC camera between both claws
./.venv/bin/python test_camera.py

# 5. Smoothly stand up anytime (reads all 24 encoders first, eases over 3.0 s, zero snap!)
./stand.sh                      # 6-leg neutral + raised claws; add --pose cal for flat-bench pose

# 6. Start walking & dual-claw control! (Starts DISARMED / torque OFF — completely safe)
./run.sh
```

**Handy extra modes:**
- **95A TPU foot boots** (`+10 mm` tibia reach → `104 mm`, `H=84 mm`): **enabled by default** (`ENABLE_TPU_SHOES = True` in `config.py`; pass `--no-tpu-shoes` or set `CRAB_TPU_SHOES=0` for bare PETG tibias `94 mm`, `H=78 mm`)
- Walk from your laptop keyboard over SSH (no gamepad needed): `./run.sh --keyboard`
- Practice controls safely without moving any servos: `./run.sh --dry-run`
- Disable Blinkt! status LEDs on any run: add `--no-leds` to `./run.sh` or `./stand.sh`
- Stand smoothly and auto-release torque when done: `./stand.sh --release`

---

## 24-Servo Bus Wiring (Linear 2-Branch Daisy Chain)

| Waveshare Port | Side | Linear Daisy-Chain Order (12 Servos / Branch) |
|---|---|---|
| **Port 1** | Left (`IDs 1–9, 19–21`) | `RL (7–9) → ML (4–6) → FL (1–3) → CL (19–21)` |
| **Port 2** | Right (`IDs 10–18, 22–24`) | `RR (16–18) → MR (13–15) → FR (10–12) → CR (22–24)` |

---

## Optional Pimoroni Blinkt! Status LEDs (40-Pin GPIO, BCM23/24)

| LED Pattern | Robot Status |
|---|---|
| **Blue sweeping scanner** | `DISARMED` — waiting for Xbox controller to connect |
| **Soft breathing Blue** | `DISARMED` — controller ready (press **Menu / Space** to arm) |
| **Amber filling bar (`0→8`)** | `ARMING` / `stand.py` smooth stand ramp in progress |
| **Solid Green / Lime / Teal / Cyan** | `ARMED` — 6-leg analytical IK (`Tripod` / `Ripple` / `Wave` / `Pose`; animated wave while walking) |
| **Solid Mint-Green** | `stand.py` target pose reached & holding |
| **Bright Orange / Coral** | **Crab Claw Aim Mode** (holding `LB` + sticks to aim front `CL`/`CR` claws) |
| **Rolling Rainbow** | Performing a choreographed **Crab Trick** (`Hold RB + A/X/Y/View`) |
| **Alternating Amber / Blue** | `ARMED` — controller disconnected (velocity zeroed, holding calm stand) |
| **Outer LEDs flashing Amber (`0 & 7`)** | Non-fatal warning: low battery (`< 10.5 V`) or warm servo (`> 60 °C`) |
| **Flashing Bright Red** | **E-Stop / Safety Cutoff** (low voltage `< 9.8 V`, over-temp `> 70 °C`, or missing servos) |

---

## Xbox Series X Controls (6-Leg Walk + Dual Front Claws)

| Button / Stick | Action |
|---|---|
| **Menu (`≡`)** | **Arm & Stand Up** into 24-DOF crab stance (`FL..RR` grounded, `CL/CR` claws ready; 1.0 s ramp) |
| **B** | **EMERGENCY STOP** (instant torque OFF on all 24 servos — overrides all modifiers!) |
| **Left Stick** *(when `LB` not held)* | Walk Forward / Back & Sideways Crab Strafe |
| **Right Stick (Left / Right)** *(when `LB` not held)* | Turn Left / Right |
| **D-Pad Left / Right** | Speed Down / Up (`40%` / **`60%` default** / `80%` / `100%`) |
| **D-Pad Up / Down** | Raise / Lower body height (`62–104 mm` with TPU shoes) |
| **A** *(when `RB` not held)* | **Tripod** gait (default fast alternating 3+3 gait) |
| **X** *(when `RB` not held)* | **Ripple** gait (balanced 4+2 gait) |
| **Y** *(when `RB` not held)* | **Wave** gait (ultra-stable 5+1 wave gait) |
| **View (`⧉`)** *(when `RB` not held)* | Toggle 6-leg expressive **Pose** showcase / **Stand** |
| **`LT` (Left Trigger, analog)** | Proportionally pinch **Left Crab Claw (`CL`, ID 21)** (`0%` open `-85°` → `100%` closed `-12°`) |
| **`RT` (Right Trigger, analog)** | Proportionally pinch **Right Crab Claw (`CR`, ID 24)** (`0%` open `-85°` → `100%` closed `-12°`) |
| **Hold `LB` + Left / Right Stick** | **Claw Aim Mode** (walking smoothly zeroes; Left Stick aims `CL`, Right Stick aims `CR`; claws **hold** their aimed pose on `LB` release so you can carry objects while walking!) |
| **Double-tap `LB` or `LB + View`** | Smoothly recenter both claws back to ready pose |
| **Hold `RB` + `A`** | **Trick: Claw Clack** (proud 6-leg crab stance + rhythmic alternating L/R claw snapping 3×) |
| **Hold `RB` + `X`** | **Trick: Threat Display** (rears back, spreads both claws wide & high, menacing double snap) |
| **Hold `RB` + `Y`** | **Trick: Crab Dance** (6-leg circular hip groove + bounce + yaw shimmy + claw pumping) |
| **Hold `RB` + `View`** | **Trick: Scoop & Lift** (crouches low, sweeps claws down, pinches shut, lifts proudly up) |

---

## SSH Keyboard Fallback (`./run.sh --keyboard`)

| Key | Action |
|---|---|
| **`Space`** | Arm & smoothly stand into 24-DOF crab stance (1.0 s ramp) |
| **`b` / `Esc`** | **EMERGENCY STOP** (instant torque OFF) |
| **`w` / `s` / `a` / `d`** | Walk Forward / Back & Sideways Crab Strafe Left / Right |
| **`q` / `e`** | Turn Left / Right |
| **`x`** | Stop walking immediately (keeps armed & current claw pinch) |
| **`1` / `2` / `3` / `4`** | **Tripod** / **Ripple** / **Wave** / Toggle **Pose** |
| **`u` / `i`** | Step **Left (`CL`)** / **Right (`CR`)** claw pinch (`0% → 50% → 100% → 0%`) |
| **`o`** | Open & recenter both claws back to ready pose |
| **`5` / `6` / `7` / `8`** | Crab Tricks (**Claw Clack** / **Threat Display** / **Crab Dance** / **Scoop & Lift**) |
| **`[` / `]`** | Speed Down / Up (`40% / 60% / 80% / 100%`) |
| **`r` / `f`** | Raise / Lower body height |
| **`Ctrl+C`** | Disarm (torque OFF) & quit |

---

## Safe Shutdown (Every Time!)

1. Press **B** on the controller so all 24 motors relax.
2. Press **`Ctrl+C`** in the terminal to stop `walk.py`.
3. Run `sudo shutdown -h now` and wait ~10 seconds for the Pi 5 green LED to stop blinking.
4. **Then** open the WAGO 221-413 levers to disconnect the 12V battery.
