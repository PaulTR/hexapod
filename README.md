# STS3215 18-DOF Hexapod Robot

<p align="center">
  <img src="assets/hexapod_walk.gif" alt="18-DOF STS3215 Hexapod walking in MuJoCo simulation" width="600" />
</p>

A complete, real-world-buildable **18-DOF hexapod robot** designed around 18× Feetech STS3215 (1:345) serial bus servos, **Raspberry Pi 5**, Waveshare Bus Servo Adapter (A), a front 32×32 mm 120° DFOV USB camera, and a **12V→5V straight USB-C power harness** powered by a KBT 12V 5200mAh Li-ion battery. Released under the **Apache-2.0 License** ([LICENSE](LICENSE)).

## Build Your Own Hexapod in 5 Steps

1. **Print 9 STLs in `dist/stl/`** — All 9 watertight printable parts (`34` pieces, `494.0 g` incl. 6× support-free 95A TPU slip-on foot boots, all `<= 175 mm` XY so they fit even a Bambu A1 Mini or Prusa Mini) + full fastener/electronics BOM in **[BOM_AND_PRINT_GUIDE.md](BOM_AND_PRINT_GUIDE.md)**.
2. **Open the 3D Interactive Assembly Guide** — Double-click **[assembly_guide/index.html](assembly_guide/index.html)** directly in your browser — **zero Python server needed!** *(Optional local server: `uv run hexapod-guide`.)*
3. **Flash Servo IDs & Calibrate** — Assign IDs `1..18` + 60% BMS torque cap via `uv run hexapod-setup-servos` and zero each motor interactively into `pi/calibration.json` with `uv run python pi/calibrate.py`.
4. **Deploy `pi/` to Raspberry Pi 5 & Walk** — Copy `pi/` (`scp -r pi <user>@hexapod.local:~/Documents/`), run `bash ~/Documents/pi/setup_pi.sh`, pair an Xbox Series X controller, and walk with analytical inverse kinematics (plus optional **Pimoroni Blinkt!** status LED bar + 4 **`LT` choreographed tricks** and `RT` Camera Look mode) — full beginner walkthrough in **[PI_SETUP_AND_WALK_GUIDE.md](PI_SETUP_AND_WALK_GUIDE.md)**.
5. **Simulate in MuJoCo** — Explore the physics-accurate MuJoCo simulator (`uv run hexapod-sim`) with tripod, wave, ripple, and pose gaits, live torque/BMS telemetry, and headless MP4/PNG rendering.

---

The repository delivers one single source of truth (`hexapod/spec.py`) driving:
1. **Parametric 3D-Printable CAD (`dist/stl/*_x#.stl`)** — 9 watertight binary STLs (`34` pieces, `494.0 g`, all `<= 175 mm` XY footprint, **SO-ARM101 style asymmetric `ST3215.dxf` slide-in `120 × M2` screw-mounted brackets** (`8 × M2` coxa + `6 × M2` femur/tibia), `4+4 × M3×6` dual-horn double-shear joints, full-depth Ø21.2 mm top-deck coxa horn cutouts, **serviceable top-down electronics deck** with `4× M2.5` + `2× M3` blind heat-set inserts, `4×` SO-ARM101 `Ø5.00 mm` teardrop press-in sockets for Waveshare's included brass standoffs, twin rear WAGO 221-413 snap-in cradles with open top levers, zero zip ties on electronics, `10` open-airspace cable pass-through bays + `6` flush harness zip-tie anchors, top-mounted `-10°` 32×32 mm USB nose camera, and **6× support-free 95A TPU slip-on foot boots** (`foot_boot_tpu_x6.stl`) bolted into blind M3 tibia ankle heat-set inserts).
2. **Physics-Accurate MuJoCo Simulation (`models/hexapod.xml`)** — Built directly from the CAD STLs, exact computed mesh inertias (incl. bare Raspberry Pi 5), and STS3215 actuator/current dynamics respecting the KBT 5A continuous / 10A peak BMS envelope with Pi 5's `8.0 W` logic/camera load.
3. **Interactive MuJoCo Console App (`hexapod-sim`)** — Live 3D MuJoCo viewer (auto-delegates to `mjpython` on macOS), analytical 3-DOF IK, tripod/wave/ripple/pose gaits, live torque & battery-current telemetry, and headless MP4/PNG capture.
4. **Standalone Interactive 3D Step-by-Step Assembly Guide ([assembly_guide/index.html](assembly_guide/index.html) / `hexapod-guide`)** — Modern dark-mode Three.js 3D viewer walking through all 12 assembly steps with animated fly-in, 0–100% explode slider, 6 camera presets, part hover/click inspector, Pi 5 OS/power commands, servo ID table, and direct STL downloads. Opens directly via `file://` double-click with zero server (or via `uv run hexapod-guide`).
5. **Self-Contained Raspberry Pi 5 Runtime (`pi/`) & Beginner Walk Guide ([PI_SETUP_AND_WALK_GUIDE.md](PI_SETUP_AND_WALK_GUIDE.md))** — Drop-in pure-Python Pi 5 runtime (`pyserial` + `evdev` only, zero heavy dependencies) with closed-form 3-DOF inverse kinematics, smooth cycloidal tripod/wave/ripple/pose gaits, measure-first standing (`pi/stand.py` / `./stand.sh`), Xbox Series X Bluetooth/USB-C control, `RT` Camera Look mode, 4 choreographed `LT` tricks (`pi/tricks.py`), optional Pimoroni Blinkt! 8-LED status bar (`pi/blinkt_status.py`), and one-command `setup_pi.sh`.

> **New to building & walking the hexapod?** Follow **[PI_SETUP_AND_WALK_GUIDE.md](PI_SETUP_AND_WALK_GUIDE.md)** — it walks you step-by-step from flashing servos & calibrating `pi/calibration.json` on your laptop to copying `pi/` onto your Raspberry Pi 5 (`scp -r pi <user>@hexapod.local:~/Documents/`) and driving with an Xbox Series X controller.

---

## Quickstart

Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install dependencies & CLI entry points
uv sync

# 2. Build all 8 printable STLs, 8 hardware reference STLs (incl. rpi5.stl), parts_manifest.json, and models/hexapod.xml
uv run hexapod-build

# 3. Open the interactive 3D assembly guide directly in your browser (double-click assembly_guide/index.html — zero server needed!)
#    Or serve locally over HTTP (http://127.0.0.1:8765/assembly_guide/):
uv run hexapod-guide
# (Optional flags: --port 8765 --no-open)

# 3b. Flash STS3215 servo IDs 1..18 & 60% BMS torque cap (one motor at a time)
uv run hexapod-setup-servos --port /dev/tty.usbmodemXXXX
# Zero-calibrate each motor independently (bolt horns at any angle, position by hand & hit Enter -> pi/calibration.json):
uv run python pi/calibrate.py   # Works on Mac OR Raspberry Pi 5 (supports --leg FL, --id 7, --software-only)

# 3c. Copy the self-contained Pi 5 walking runtime (incl. pi/calibration.json) to your Raspberry Pi 5
# Full beginner walkthrough: PI_SETUP_AND_WALK_GUIDE.md
scp -r pi <user>@hexapod.local:~/Documents/
# Then on the Pi 5:
#   bash ~/Documents/pi/setup_pi.sh && sudo reboot
#   ~/Documents/pi/stand.sh                                       # Smooth read-then-stand utility
#   ~/Documents/pi/run.sh                                         # Analytical IK walk (Xbox controller)

# 4. Launch the interactive MuJoCo simulator (auto-uses mjpython on macOS)
uv run hexapod-sim

# Or run headless walking demo with video & multi-angle PNG capture:
uv run hexapod-sim --headless --gait tripod --duration 6 \
  --save-video /tmp/hexapod_demo.mp4 --save-frames /tmp/hexapod_renders/

# 5. Run the automated verification suite (STL freeze, clearances, IK, physics/BMS, Pi runtime, stand, guide server)
uv run pytest -v
```

---

## Key Hardware & Mechanical Highlights

| Parameter | Specification |
|---|---|
| **Compute** | **Raspberry Pi 5** (`46 g` bare board, `16 mm` open-deck profile, `usb_max_current_enable=1` & `POWER_OFF_ON_HALT=1`) |
| **Actuators** | 18× Feetech STS3215 (1:345, `2.94 N·m` stall @ 12V), capped at **60% (`1.76 N·m`)** |
| **Leg Kinematics** | `L_coxa = 46 mm`, `L_femur = 78 mm`, `L_tibia = 104 mm` (`94 mm` tibia + `10 mm` 95A TPU slip-on foot boot) |
| **Joint & Motor Mounting** | Positive asymmetric **`ST3215.dxf` slide-in `120 × M2` (`PA2.0`) factory body screw mounts** (`8 × M2` on 6 deck-mounted coxa servos + `6 × M2` open-wire-side slide-in on 12 femur/tibia servos, exact SO-ARM101 style) + exact **`36.50 mm` SO-ARM101 flat double-shear clevises** bolted directly to front 25T & rear idler M3-threaded aluminum horns (`4+4 × M3×6` = `144 × M3×6`, zero nuts on horns) |
| **Total Mass / CoM** | **~2.16 kg** (`2,162 g`: `494 g` printed incl. 6× TPU feet + `990 g` servos + `295 g` KBT battery + `136 g` electronics + `247 g` horns/fasteners/wiring), CoM `[+0.93, -0.67, +3.90] mm` |
| **Top-Deck Layout** | **100% top-down serviceable**: Pi 5 front-center `(+41, -10)` on `4× M2.5` blind heat-sets (`USB-C` at `(+13.0, +21.3)` facing `-X` across `26.5 mm` corridor, `~39 mm` buck run), Waveshare rear-left `(-30, +31)` on `4×` SO-ARM101 `Ø5.00 mm` teardrop press-in sockets (for included brass standoffs), KLUNOXJ buck rear-mid `(-24, -15)` on coplanar `+2 mm` bed (`2× M3` blind heat-sets @ `56 mm` pitch), 2× WAGO 221-413 rear snap-in cradles `(-70, ±21)` (open top levers, zero zip ties on electronics) |
| **Power & Safety** | KBT 12V 5200mAh (`5A` cont / `10A` peak BMS) → 2× WAGO 221-413 snap-in cradles → Waveshare 12V (Jumper B) + KLUNOXJ 12V→5V 5A buck → **short `~39 mm` straight USB-C into Pi 5 native USB-C port** (`~8.0 W` Pi 5 + camera draw modeled) |
| **Bus Topology** | Split 2-branch TTL serial: **Port 1 (Left)** `FL (1–3) → ML (4–6) → RL (7–9)`, **Port 2 (Right)** `FR (10–12) → MR (13–15) → RR (16–18)` |
| **Status LEDs (Optional)** | **Pimoroni Blinkt!** (`BCM23`/`BCM24`, **enabled by default**; no hardware required — disable anytime via `--no-leds`, `HEXAPOD_NO_LEDS=1`, or `ENABLE_BLINKT_LEDS = False` in `pi/config.py`) |
| **Vision** | 720P 120° DFOV `32×32 mm` USB UVC camera top-mounted above front nose deck (`(80, ±14)` M3 holes, `Z = +51 mm`), pitched `-10°` downward with unobstructed rear USB cable routing |

See **[BOM_AND_PRINT_GUIDE.md](BOM_AND_PRINT_GUIDE.md)** for the full slicer profile, clickable STL table, audited screw/nut BOM, Pi 5 USB-C power & OS setup (`usb_max_current_enable=1`, `POWER_OFF_ON_HALT=1`, `udev` rules), wiring diagrams, KBT BMS current budget, and real-world troubleshooting contingencies.

---

## Repository Architecture

```text
.
├── LICENSE                         # Apache License 2.0
├── pyproject.toml                  # uv project & CLI scripts (hexapod-build, hexapod-sim, hexapod-guide, hexapod-setup-servos)
├── assets/                         # README graphics (hexapod_walk.gif MuJoCo tripod-walk preview)
├── assembly_guide/                 # Self-contained Three.js 3D interactive assembly guide (works directly over file://)
│   ├── index.html                  # Double-click to open the interactive 12-step 3D viewer (zero server!)
│   ├── app.js                      # Step-by-step animation, explode slider, servo IDs & STL download logic
│   ├── styles.css                  # Dark-mode viewer styling
│   └── bundle_data.js              # Embedded manifest + 16 STL meshes for instant offline/file:// loading
├── BOM_AND_PRINT_GUIDE.md          # Exhaustive print guide, audited fastener BOM, Pi 5 USB-C wiring, BMS budget & troubleshooting
├── PI_SETUP_AND_WALK_GUIDE.md      # Beginner laptop-first guide: servo setup, calibration, SSH copy of pi/, Xbox controller, Blinkt! & tricks
├── pi/                             # Self-contained pure-Python Pi 5 runtime (scp -r pi <user>@hexapod.local:~/Documents/)
│   ├── setup_pi.sh                 # One-command Pi 5 setup (usb_max_current_enable=1, udev, lgpio/gpiod, Xbox BLE, systemd autostart, .venv)
│   ├── autostart.conf              # Simple AUTOSTART=true/false boot toggle + optional EXTRA_ARGS for systemd service
│   ├── calibrate.sh / calibrate.py # Interactive per-motor zero calibration -> pi/calibration.json (EEPROM midpoint or --software-only)
│   ├── stand.sh / stand.py         # Measure-first smooth 3.0 s cubic-ease stand utility (zero snap, stand & cal poses)
│   ├── run.sh                      # Foolproof launcher for walk.py (forwards --scan, --keyboard, --dry-run, --no-leds, --tpu-shoes)
│   ├── walk.py                     # 50 Hz analytical IK walking loop, soft-start arming, BMS safety & Xbox/keyboard control
│   ├── kinematics.py               # Pure-Python closed-form 3-DOF leg inverse kinematics
│   ├── gait.py                     # Smooth cycloidal tripod, wave, ripple, stand & pose gait planner
│   ├── tricks.py                   # 4 BMS-safe choreographed tricks (Hold LT + A/X/Y/View: Wave Hello, Play Bow, Groove Dance, Stretch)
│   ├── blinkt_status.py            # Optional Pimoroni Blinkt! 8-LED status bar driver (native Pi 5 lgpio/gpiod, BCM23/24)
│   ├── requirements.txt            # Minimal Pi deps (pyserial, evdev)
│   ├── README.md                   # Quick-reference card that travels onto the Pi
│   ├── test_controller.py          # Interactive Xbox Series X stick & button diagnostic
│   └── calibration.example.json    # Example 18-joint zero calibration schema
├── hexapod/
│   ├── spec.py                     # Single-source-of-truth dimensions, masses, Pi 5 power spec, kinematics & electrical model
│   ├── cad_generator.py            # Parametric manifold3d/trimesh CAD exporter (9 printable STLs + 8 hardware STLs) & guide bundle writer
│   ├── cli.py                      # `hexapod-build` CLI entry point
│   ├── setup_servos.py             # `hexapod-setup-servos` ID flasher, 60% torque cap, --scan & --calibrate tool
│   ├── mjcf_builder.py             # Builds physics-accurate models/hexapod.xml from STLs & manifest
│   ├── ik.py                       # Closed-form analytical 3-DOF leg inverse & forward kinematics
│   ├── gait.py                     # Smooth cycloidal tripod, wave, ripple, stand & pose gait planner (Pi 5 BMS-safe defaults)
│   ├── sim_app.py                  # `hexapod-sim` interactive MuJoCo viewer & headless recorder
│   └── guide_server.py             # `hexapod-guide` optional local HTTP server for the 3D assembly guide
├── models/
│   └── hexapod.xml                 # Generated MuJoCo MJCF model (sts3215_hexapod_18dof)
├── dist/
│   ├── parts_manifest.json         # Exact STL volumes, inertias, print specs & 107 assembly transforms
│   ├── stl/                        # 9 watertight printable STLs (<= 175 mm XY) + PRINT_LIST.txt
│   └── hardware_stl/               # 8 visual hardware reference STLs (incl. bare rpi5.stl)
└── tests/                          # Automated pytest suite (STL freeze, clearances, IK, physics/BMS, Pi runtime, stand, guide)
```

---

## On-Device Raspberry Pi 5 Hexapod Runtime

The hexapod's hardware, calibration, and simulation stack run completely standalone on the Raspberry Pi 5 using pure Python (`pyserial` + `evdev` — zero heavy ML or simulation dependencies required):
- **Canonical Spec (`hexapod/spec.py`)**: Single source of truth for leg frame conventions, 18 servo IDs (`1–18`), joint limits, 60% torque caps, and Pi 5 (`8.0 W`) + KBT 5A BMS electrical constraints.
- **Standalone Servo ID & Zeroing (`hexapod-setup-servos` & `pi/calibrate.py`)**: Find your USB port (`--find-port`), assign IDs `1..18` and zero/center each motor (`--id <N>`, or `--zero` for raw tick `0`), scan all 18 motors (`--scan`), and calibrate into `calibration.json` (`pi/calibrate.py` or `--calibrate`).
- **On-Device Kinematic Walking (`pi/walk.py`)**: Runs closed-form 3-DOF inverse kinematics (`pi/kinematics.py`) and smooth cycloidal tripod/wave/ripple/pose gaits (`pi/gait.py`) at 50 Hz directly on the Raspberry Pi 5 with soft-start arming, BMS voltage/thermal protection, `RT` Camera Look mode, and 4 choreographed `LT` tricks (`pi/tricks.py`).

---

## License

This project is open-source under the **Apache License 2.0** — see [LICENSE](LICENSE) for details.
