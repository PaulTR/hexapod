# 24-DOF STS3215 Crab Robot (6 Walking Legs + 2 Front Pincer Claws)

A complete, real-world-buildable **24-DOF elongated Crab Robot** powered by **Raspberry Pi 5**, **24× Feetech STS3215 (1:345)** serial bus servos, a **Waveshare Bus Servo Adapter (A)**, a nose-mounted **32×32 mm 120° DFOV USB camera**, and a single **KBT 12V 5200mAh Li-ion battery** (`5 A` continuous / `10 A` peak BMS) shifted rearward to `X = -24.0 mm` to counter-balance the dual front pincer claws.

Designed as a **drop-in upgrade from an 18-DOF STS3215 hexapod**: all 6 walking legs (`FL, ML, RL, FR, MR, RR`, IDs `1..18`), both printed crab claws, the battery cradle hatch, the 32×32 mm camera mount, the 6 existing standoff columns, and all core electronics are **reused with zero drift** — you only print the elongated twin carapace decks (`234 × 152 mm <= 240 mm`), 2 extra coxa clevis brackets, and 2 extra standoff columns!

---

## Architecture Overview

```text
crab/
├── pyproject.toml                   # uv project & CLI entry points (crab-build, crab-sim)
├── README.md                        # Architecture, BOM, print manifest, wiring & quickstart
├── crab_bot/                        # Host CAD, kinematics, gait & MuJoCo simulation package
│   ├── spec.py                      # Single-source-of-truth 24-DOF dimensions, limits, electrical & mass spec
│   ├── cad_generator.py             # Parametric manifold3d/trimesh CAD exporter + zero-drift & CSG collision audit
│   ├── cli.py                       # `crab-build` CLI (exports dist/stl/, dist/hardware_stl/, manifest & MJCF)
│   ├── ik.py                        # Exact closed-form 3-DOF walking IK/FK + CL/CR claw pinch/clamp helpers
│   ├── gait.py                      # 6-leg cycloidal tripod/ripple/wave/stand/pose gait + independent CL/CR claws
│   ├── mjcf_builder.py              # Builds physics-accurate models/crab.xml from STLs & parts_manifest.json
│   └── sim_app.py                   # `crab-sim` interactive MuJoCo viewer & headless MP4/PNG renderer
├── dist/
│   ├── parts_manifest.json          # Exact STL volumes, inertias, print specs & CSG audit summary
│   ├── stl/                         # 11 watertight printable STLs (all <= 240 mm XY) + PRINT_LIST.txt
│   └── hardware_stl/                # Visual reference hardware STLs (Pi 5, Waveshare, Buck, WAGO, KBT, STS3215, cam)
├── models/
│   └── crab.xml                     # Generated 24-DOF MuJoCo MJCF model
├── pi/                              # 100% self-contained pure-Python Raspberry Pi 5 runtime (pyserial + evdev only)
│   ├── config.py                    # Synced 1:1 with crab_bot/spec.py (24 ServoSlots, TPU/bare foot profiles, BMS limits)
│   ├── kinematics.py                # Pure-Python closed-form IK/FK (< 1e-9 rad parity with crab_bot/ik.py)
│   ├── gait.py                      # Pure-Python 6-leg gait + CL/CR claw controller (< 1e-9 rad parity with crab_bot/gait.py)
│   ├── tricks.py                    # 4 choreographed 24-DOF Crab Tricks (all 6 walking legs firmly planted)
│   ├── servo_bus.py                 # 24-servo STS3215Bus, VirtualServoBus & CalibrationMap (supports 18->24 import!)
│   ├── xbox_controller.py           # Xbox Series X BLE/USB evdev driver + SSH keyboard fallback
│   ├── blinkt_status.py             # Optional Pimoroni Blinkt! 8-LED GPIO status bar (Pi 5 lgpio/gpiod)
│   ├── walk.py / run.sh             # 50 Hz walking + claw runtime, SingleInstanceLock, round-robin 1..24 BMS safety
│   ├── stand.py / stand.sh          # Read-current-first smooth cubic-ease 24-servo stand utility (zero snap)
│   ├── calibrate.py / calibrate.sh  # Interactive per-motor zeroing (supports --import-hexapod & --claws-only)
│   ├── test_controller.py           # Interactive Xbox Series X stick/trigger/modifier diagnostic
│   ├── test_camera.py               # 720p USB UVC camera focus & framing snapshot tool
│   ├── setup_pi.sh                  # One-command idempotent Pi 5 setup (USB power, udev, BLE, venv, systemd)
│   ├── autostart.conf               # Boot autostart toggle (AUTOSTART=true|false + EXTRA_ARGS)
│   ├── requirements.txt             # Minimal Pi dependencies (pyserial, evdev)
│   ├── calibration.example.json     # Canonical 24-joint calibration template
│   └── README.md                    # On-Pi quick reference card
└── tests/                           # Automated pytest verification suite (CAD/CSG, MuJoCo physics/BMS, Pi runtime)
```

---

## Coordinate Frame & Kinematics Summary

- **Trunk origin `(0, 0, 0)`**: Chassis midplane (`Z = 0`), coplanar with all 8 coxa servo centers and femur pitch axes. `+X` = Forward (toward front claws `CL`/`CR` and nose camera), `+Y` = Left, `+Z` = Up.
- **6 Walking Legs (`FL, ML, RL, FR, MR, RR`, IDs `1..18`)**: Identical link geometry to the proven hexapod (`L_coxa = 46 mm`, `L_femur = 78 mm`, `L_tibia = 104 mm` with `10 mm` 95A TPU foot boots or `94 mm` bare PETG). Hip X positions are shifted rearward by `-24 mm` (`FL/FR` at `X = +42 mm`, `ML/MR` at `X = -24 mm`, `RL/RR` at `X = -90 mm`) with the KBT battery centered at `X = -24 mm` directly between the walking legs.
- **2 Front 3-DOF Pincer Claws (`CL, CR`, IDs `19..24`)**: Mounted at `X = +104 mm, Y = ±38 mm`, yawed `±18°` outward so at `ready_coxa = ∓6°` both claws point proudly forward (`12°` off centerline), raised `+32°` femur, jaw range `-90°..-10°` (`-85°` open, `-45°` ready, `-12°` closed, `64 mm` jaw reach).

---

## Print Manifest Summary (`dist/stl/`)

All **11 watertight printable STLs** (`42` total pieces, `~639.9 g` total filament; total assembled robot mass **`2.717 kg`**, CoM **`[+11.65, -0.35, +6.62] mm`**, verified `0.000000 mm³` CSG collision) fit standard **256×256 mm beds** (`<= 240.0 mm` X/Y — Bambu P1S/X1C/A1, Prusa MK4S). See [`dist/stl/PRINT_LIST.txt`](dist/stl/PRINT_LIST.txt) and [`dist/parts_manifest.json`](dist/parts_manifest.json) for exact per-part volumes, bounding boxes, and slicer settings.

### New Prints Needed (Upgrading from Hexapod + Printed Claws — Only 6 Pieces / `219.3 g`!)

| STL File | New Qty | Material | Dimensions (mm) | Weight (ea / new) | Notes |
|---|---:|---|---|---:|---|
| `chassis_top_deck_x1.stl` | **1** | PETG | `234.0 × 152.0 × 18.9` | `101.8 g / 101.8 g` | Elongated top carapace deck (8 coxa saddles, 8 standoffs, Pi 5 `4× M2.5` heat-sets, Waveshare `4× Ø5.00 mm` teardrops, Buck `+2 mm` bed + `2× M3` heat-sets, `2×` WAGO 221-413 snap cradles, front nose camera seat at `X = +96 mm`) |
| `chassis_bottom_deck_x1.stl` | **1** | PETG | `234.0 × 152.0 × 10.4` | `80.1 g / 80.1 g` | Elongated bottom carapace deck (8 coxa saddles, 8 symmetric standoffs, rear-balanced KBT battery bay at `X = -24 mm` with symmetric rear corner wire reliefs) |
| `coxa_clevis_bracket_x8.stl` | **2** *(8 total)* | PETG | `73.2 × 35.9 × 56.7` | `15.9 g / 31.9 g` | Print 2 additional brackets for `CL`/`CR` (zero-drift identical to hexapod's 6 existing brackets) |
| `chassis_standoff_column_x8.stl` | **2** *(8 total)* | PETG | `14.4 × 14.4 × 40.0` | `2.8 g / 5.5 g` | Print 2 additional 40 mm columns (zero-drift identical to hexapod's 6 existing columns) |

### Already Printed / Reused with Zero Drift (`36` Pieces / `420.7 g` from Hexapod + Claws)

| STL File | Reused Qty | Material | Dimensions (mm) | Weight (reused) | Source |
|---|---:|---|---|---:|---|
| `coxa_clevis_bracket_x8.stl` | **6** | PETG | `73.2 × 35.9 × 56.7` | `95.6 g` | Hexapod walking legs `FL..RR` |
| `femur_link_x6.stl` | **6** | PETG | `88.0 × 47.2 × 30.8` | `59.4 g` | Hexapod walking legs `FL..RR` |
| `tibia_link_x6.stl` | **6** | PETG | `105.8 × 44.1 × 23.6` | `119.8 g` | Hexapod walking legs `FL..RR` |
| `foot_boot_tpu_x6.stl` | **6** | 95A TPU | `24.8 × 24.8 × 24.0` | `36.9 g` | Hexapod slip-on foot boots (`+10 mm` reach, enabled by default) |
| `chassis_standoff_column_x8.stl` | **6** | PETG | `14.4 × 14.4 × 40.0` | `16.6 g` | Hexapod 40 mm twin-deck columns |
| `battery_cradle_hatch_x1.stl` | **1** | PETG | `92.0 × 62.6 × 20.5` | `18.8 g` | Hexapod KBT 12V battery retention hatch |
| `camera_mount_32x32_x1.stl` | **1** | PETG | `23.5 × 41.0 × 44.1` | `6.2 g` | Hexapod `-10°` 32×32 mm UVC camera mount (front nose between `CL` & `CR`) |
| `claw_femur_fixed_jaw_x2.stl` | **2** | PETG | `154.0 × 47.2 × 44.4` | `43.1 g` | Dual front crab claw fixed jaw + femur arms (`CL` & `CR`) |
| `claw_moving_jaw_x2.stl` | **2** | PETG | `75.8 × 44.1 × 27.3` | `24.3 g` | Dual front crab claw moving pincer jaws (`CL` & `CR`) |

---

## Bill of Materials (Hardware & Electronics)

| Qty | Component | Notes |
|---:|---|---|
| **24** | **Feetech STS3215 (1:345, 30 kg·cm @ 12V)** serial bus servos | 18 reused from hexapod (`IDs 1..18`) + **6 new** for front claws (`CL: 19..21`, `CR: 22..24`), with 25T aluminum front horns, rear idler horns & 3-pin bus cables |
| **1** | **Raspberry Pi 5** (bare board, 4 GB or 8 GB) | Top-deck mid-front `(24, -4, 41) mm`, yaw `-90°`, `4× M2.5` blind heat-set inserts |
| **1** | **Waveshare Bus Servo Adapter (A)** | Top-deck rear-left `(-52, +30, 38) mm` on `4× Ø5.00 mm` teardrop sockets (included brass standoffs), Jumper **B** for 12V bus power |
| **1** | **KBT 12V 5200mAh Li-ion Battery** (bare leads, `70×55×38 mm`) | Lower bay centered at `(-24, 0, -24) mm` (`5 A` cont / `10 A` peak BMS) |
| **1** | **KLUNOXJ 12V→5V 5A Potted DC-DC Buck Converter** (`46×32×18 mm`, USB-C) | Top-deck rear-right `(-48, -15, 37) mm` on `+2 mm` bed (`2× M3` heat-sets @ `56 mm` pitch); straight USB-C cable into Pi 5 |
| **2** | **WAGO 221-413 3-Port Lever Connectors** | Rear snap-in cradles `(-94, ±21) mm` splitting KBT 12V+ / GND to Waveshare + Buck |
| **1** | **720P USB 2.0 UVC Camera Module** (`32×32 mm`, 120° DFOV) | Front nose `(106, 0, 51) mm`, pitched `-10°` downward with unobstructed view between `CL` & `CR` |
| **1** | **Xbox Series X Controller** (Bluetooth BLE or USB-C) | Live walking, proportional `LT`/`RT` claw pinch, `LB` claw aim + hold, `RB` tricks |
| **1** *(opt.)* | **Pimoroni Blinkt!** 8-LED RGB GPIO bar | Plugs directly onto Pi 5 40-pin header (`BCM23`/`BCM24`, enabled by default; harmlessly no-ops if absent) |
| Fasteners | `M2` (`PA2.0`) servo body screws, `M3×6` horn screws (`192×`), `M3` deck/standoff bolts + heat-set inserts (`M2.5` × 4 for Pi 5, `M3` × 2 for Buck, `M3` × 6 for TPU boots) | Reuses all hexapod leg fasteners + extra `M2` & `M3×6` for the 6 claw servos and 2 extra standoffs |

---

## 24-Servo Linear Daisy-Chain Wiring

Connect all 24 STS3215 servos in **two balanced 12-servo linear chains** from the Waveshare Bus Servo Adapter (A) — zero Y-splitters needed! Walking leg IDs `1..18` remain **100% identical** to the hexapod so existing cables and calibrations transfer cleanly:

```text
Waveshare Port 1 (Left  — 12 servos):  RL (7 → 8 → 9) ──▶ ML (4 → 5 → 6) ──▶ FL (1 → 2 → 3) ──▶ CL (19 → 20 → 21)
Waveshare Port 2 (Right — 12 servos):  RR (16→17→18) ──▶ MR (13→14→15) ──▶ FR (10→11→12) ──▶ CR (22 → 23 → 24)
```

| Limb | Role | Port | Coxa ID | Femur ID | Tibia / Jaw ID | Tripod Group |
|---|---|---:|---:|---:|---:|---|
| **FL** (Front-Left) | Walk | Port 1 (Left) | 1 | 2 | 3 | Group 0 (`FL, MR, RL`) |
| **ML** (Mid-Left) | Walk | Port 1 (Left) | 4 | 5 | 6 | Group 1 (`FR, ML, RR`) |
| **RL** (Rear-Left) | Walk | Port 1 (Left) | 7 | 8 | 9 | Group 0 (`FL, MR, RL`) |
| **FR** (Front-Right) | Walk | Port 2 (Right) | 10 | 11 | 12 | Group 1 (`FR, ML, RR`) |
| **MR** (Mid-Right) | Walk | Port 2 (Right) | 13 | 14 | 15 | Group 0 (`FL, MR, RL`) |
| **RR** (Rear-Right) | Walk | Port 2 (Right) | 16 | 17 | 18 | Group 1 (`FR, ML, RR`) |
| **CL** (Left Claw) | Claw | Port 1 (Left) | 19 | 20 | 21 *(Jaw)* | Independent 3-DOF |
| **CR** (Right Claw) | Claw | Port 2 (Right) | 22 | 23 | 24 *(Jaw)* | Independent 3-DOF |

---

## Host CAD & MuJoCo Simulation Quickstart

Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install dependencies & CLI entry points
uv sync

# 2. Build all 11 printable STLs, hardware reference STLs, parts_manifest.json, CSG audit & models/crab.xml
uv run crab-build

# 3. Launch the interactive 3D MuJoCo simulator (auto-uses mjpython on macOS)
uv run crab-sim

# 4. Run headless simulation with MP4/PNG capture (tripod forward, reverse, strafe, turn, or claw pinch)
uv run crab-sim --headless --gait tripod --speed 0.095 --duration 6 \
  --save-video /tmp/crab_demo.mp4 --save-frames /tmp/crab_frames/

# Test reverse walking with pinched claws:
uv run crab-sim --headless --gait tripod --speed -0.095 --left-pinch 0.9 --right-pinch 0.4 --duration 6

# 5. Run the complete verification suite (CAD/CSG collision & zero-drift, MuJoCo physics/BMS, Pi runtime parity)
uv run pytest -v
```

---

## Raspberry Pi 5 Deployment Quickstart

The [`pi/`](pi/) directory is **100% self-contained pure Python** (`pyserial` + `evdev` only — zero NumPy, SciPy, MuJoCo, or CAD libraries). Copy it straight onto your Pi 5:

```bash
# From your laptop:
scp -r pi <user>@crab.local:~/Documents/
```

Then SSH into your Raspberry Pi 5:

```bash
cd ~/Documents/pi

# 1. One-command idempotent Pi 5 setup (usb_max_current_enable=1, udev, lgpio/gpiod, Xbox BLE, .venv, systemd)
bash ./setup_pi.sh
sudo reboot

# 2. Verify all 24 STS3215 servos respond on the bus (IDs 1..24)
./run.sh --scan

# 3. Zero-calibrate motors -> calibration.json
#    Fresh build (all 24 motors):
./calibrate.sh
#    Upgrading from 18-servo hexapod (preserves IDs 1..18, calibrates ONLY CL 19..21 & CR 22..24!):
./calibrate.sh --import-hexapod ~/Documents/hexapod_pi/calibration.json --claws-only

# 4. Smooth read-current-first stand test (zero snap, 3.0 s cubic ease)
./stand.sh

# 5. Launch live 50 Hz walking & dual-claw runtime (starts DISARMED / torque OFF)
./run.sh
#    Or walk from SSH keyboard without a gamepad:
./run.sh --keyboard
```

### Xbox Series X Controls Summary

| Input | Action |
|---|---|
| **Menu (`≡`)** / **B** | **Arm & Stand** (1.0 s smooth ramp) / **EMERGENCY STOP** (instant Torque OFF) |
| **Left Stick** / **Right Stick X** | Omnidirectional 6-leg walk + crab strafe / Turn Left & Right |
| **A** / **X** / **Y** / **View** | **Tripod** *(default)* / **Ripple** / **Wave** / Toggle **Pose** & **Stand** |
| **D-Pad Left-Right** / **Up-Down** | Speed (`40% / 60% / 80% / 100%`) / Body height (`62–104 mm`) |
| **`LT`** / **`RT`** | Independent proportional pinch for **Left Claw (`CL`)** / **Right Claw (`CR`)** |
| **Hold `LB` + Sticks** | **Claw Aim Mode** (aims `CL`/`CR` yaw & pitch; **holds pose on release** so you can carry while walking; double-tap `LB` or `LB + View` to recenter) |
| **Hold `RB` + `A` / `X` / `Y` / `View`** | **Crab Tricks**: Claw Clack / Threat Display / Crab Dance / Scoop & Lift |

See [`pi/README.md`](pi/README.md) for the complete on-Pi quick reference card, Blinkt! LED legend, keyboard fallback controls, and safe shutdown checklist.
