# STS3215 18-DOF Hexapod — Bill of Materials, Print Guide & Wiring Reference

Complete real-world build guide for the **18-DOF compact hexapod robot** (`~2.16 kg` / `2,162 g` total mass, CoM `[+0.93, -0.67, +3.90] mm`, `~385 mm` standing diameter, **bare Raspberry Pi 5**, **12V→5V straight USB-C power harness**, **SO-ARM101 style asymmetric `ST3215.dxf` `120 × M2` (`PA2.0`) screw-mounted slide-in motor brackets** (`8 × M2` on 6 deck-mounted coxa servos + `6 × M2` on 12 femur/tibia servos), **`4+4 × M3×6` dual-horn double-shear joints (`36.50 mm` exact SO-ARM101 flat clevis span)**, **serviceable top-down electronics deck (`4× M2.5` + `2× M3` blind heat-set brass inserts, `4×` SO-ARM101 teardrop push-in sockets for Waveshare's included brass standoffs, and twin WAGO 221-413 snap-in cradles with zero zip ties on electronics)**, **top-mounted `-10°` 32×32 mm USB nose camera**, **6× support-free 95A TPU slip-on foot boots** (`foot_boot_tpu_x6.stl` bolted into `6× M3` tibia ankle heat-set inserts), `9` printable STLs, `34` printed pieces).

> **Interactive 3D Guide:** Double-click **[assembly_guide/index.html](assembly_guide/index.html)** directly in your browser — **zero Python server needed!** *(Or run `uv run hexapod-guide` and open `http://127.0.0.1:8765/assembly_guide/`.)* Step through all 12 assembly stages in 3D, explode/collapse every part, inspect fasteners, and download each STL directly.

---

## 1. Printable STL Parts & Slicer Guide

All 8 printable STLs are watertight 2-manifold binary STL files exported in millimeters directly from `hexapod/cad_generator.py` (`uv run hexapod-build`). Every part satisfies `max(X, Y) <= 175 mm` so the entire robot prints cleanly on small beds (**Bambu A1 Mini**, **Prusa Mini**) as well as standard 220×220 mm printers.

### Serviceable Top-Down Top Deck & Frozen STLs: Which STLs Changed vs. Stayed Unchanged
- **Latest Update (Reslice Only `chassis_top_deck_x1.stl` — All 7 Other STLs `0.0000` Drift!):** `chassis_top_deck_x1.stl` (`79.6 g`, `170.0 × 148.0 × 16.6 mm`) has been re-laid out for **100% serviceable top-down assembly** (zero zip ties on electronics, zero underside M2.5 nuts):
  - **Front-center Raspberry Pi 5** (`(+41, -10)`, `yaw = -90°`) on `4×` blind **`M2.5` heat-set brass insert bosses** (`Z = 26..33`, `7.5 mm` solid floor, USB-C power port at `(+13.0, +21.3 mm)` facing `-X` into a `26.5 mm` open corridor for a short `~39 mm` buck run);
  - **Rear-left Waveshare Bus Servo Adapter (A)** (`(-30, +31)`, `yaw = +90°`) on `4×` exact **SO-ARM101 `Ø5.00 mm` blind teardrop press-in sockets** (`6.5 mm` solid floor) accepting **Waveshare's included M2.5 brass hex standoffs**;
  - **Rear-mid KLUNOXJ 12V→5V Buck Converter** (`(-24, -15)`, `yaw = 0°`) on a coplanar `+2.0 mm` raised bed (`Z = +28 mm`) with **`2× M3` blind heat-set brass inserts** at `56.0 mm` ear pitch (`(-52, -15)` & `(+4, -15)`) and `4×` corner alignment L-bumpers (`22 mm` wide-open `±X` ear/wire ends);
  - **Rear twin WAGO 221-413 snap-in side-retention cradles** (`(-70, ±21)`) with `14.65 mm` open `+X` wire entry and **100% open top orange levers**;
  - **`10` clean open-airspace cable pass-through bays** + **`6` flush harness zip-tie anchors** (cable bundles only), while preserving full-depth **Ø21.2 mm coxa horn cutouts**, `15.0 mm` `+Z` sticker pockets, and **`24/24` unobstructed vertical top coxa `M2` screwdriver bores**!
- **95A TPU Slip-On Foot Boots & M3 Ankle Heat-Set Inserts:** `tibia_link_x6.stl` uses a clean support-free blind axial `Ø4.20 mm` **M3 heat-set insert pocket** (zero side nut slot), and `foot_boot_tpu_x6.stl` (printed upright in **95A TPU**, 100% support-free, `6×` needed) slips onto every tibia tip (`+10 mm` reach → `104 mm` total tibia) and retains with an axial `M3×10/12` screw inside a recessed floor counterbore.

### Recommended Global Slicer Settings
- **Nozzle:** 0.4 mm brass or hardened steel
- **Layer Height:** 0.20 mm
- **Wall Loops / Perimeters:** 4 walls (`~1.6 mm` solid shell around every heat-set boss, captive hex-nut pocket, and screw bore)
- **Top / Bottom Layers:** 5 top / 5 bottom
- **Structural Material:** PETG (preferred for thermal stability near servos/buck converter and crisp heat-set insert retention) or PLA+
- **Infill:** 40% Gyroid (effective printed density `~0.68 g/cm³`)
- **Supports:** **Organic / Tree supports** recommended for all 8 structural parts (`top Z distance: 0.20–0.24 mm`, `XY separation: 0.35 mm`, `build plate only` where possible so supports break cleanly out of horn recesses and captive nut pockets).
- **Top-Deck Blind Inserts & Captive Nuts:** Only **`6` blind top-entry heat-set brass inserts** are used (`4× M2.5` for Pi 5 + `2× M3` for KLUNOXJ Buck — pressed straight down from above into unbroken blind bosses on `chassis_top_deck_x1.stl`), plus **Waveshare's `4×` included M2.5 brass hex standoffs** pressed into the SO-ARM101 `Ø5.00 mm` teardrop sockets. All chassis/battery/camera nut joints still use printed captive hex-nut pockets (`+0.25 mm` FDM clearance built in), all 18 STS3215 motors bolt directly via **`120 × M2` (`PA2.0`)** factory body screws (`8 × M2` per deck-mounted coxa servo, `6 × M2` per open-wire-side slide-in femur/tibia servo), and all 18 joints bolt directly into the front & rear M3-threaded aluminum horns (`4+4 × M3×6` = `144 × M3×6`, zero nuts on horns!).

### Complete Printable Parts Table (9 Unique STLs, 34 Total Pieces, 494.0 g)

| # | Part Name | STL File | Status | Qty | Dimensions (mm) | Unit / Total Weight | Material | Infill / Walls | Print Orientation | Supports |
|---:|---|---|---|---:|---|---:|---|---|---|---|
| 1 | Chassis Bottom Deck | [chassis_bottom_deck_x1.stl](dist/stl/chassis_bottom_deck_x1.stl) | Standard | 1 | `170.0 × 148.0 × 10.4` | 61.1 g / **61.1 g** | PETG / PLA+ | 40% Gyroid, 4 walls | Flat bottom-down on build plate | **Organic / Tree** (nut pockets & bores) |
| 2 | Chassis Top Deck | [chassis_top_deck_x1.stl](dist/stl/chassis_top_deck_x1.stl) | Standard | 1 | `170.0 × 148.0 × 16.6` | 79.6 g / **79.6 g** | PETG / PLA+ | 40% Gyroid, 4 walls | Flat top-up on build plate | **Organic / Tree** (underside seats) |
| 3 | Chassis Standoff Column | [chassis_standoff_column_x6.stl](dist/stl/chassis_standoff_column_x6.stl) | Standard | 6 | `14.4 × 14.4 × 40.0` | 2.8 g / **16.6 g** | PETG / PLA+ | 40% Gyroid, 4 walls | Upright on flange end | **Organic / Tree** (top flange lip) |
| 4 | Battery Cradle Hatch | [battery_cradle_hatch_x1.stl](dist/stl/battery_cradle_hatch_x1.stl) | Standard | 1 | `92.0 × 62.6 × 20.5` | 18.8 g / **18.8 g** | PETG / PLA+ | 40% Gyroid, 4 walls | Flat base down on build plate | **Organic / Tree** (mounting ears & slots) |
| 5 | Front 32×32mm USB Camera Mount (SO-ARM101 Faceplate) | [camera_mount_32x32_x1.stl](dist/stl/camera_mount_32x32_x1.stl) | Standard | 1 | `23.5 × 41.0 × 44.1` | 6.2 g / **6.2 g** | PETG / PLA+ | 40% Gyroid, 4 walls | Mounting flange down on build plate | **Organic / Tree** (tilted bezel & brace) |
| 6 | Coxa Dual-Axis Clevis Bracket | [coxa_clevis_bracket_x6.stl](dist/stl/coxa_clevis_bracket_x6.stl) | Standard | 6 | `73.2 × 35.9 × 56.7` | 15.9 g / **95.6 g** | PETG / PLA+ | 40% Gyroid, 4 walls | Flat spine or side down | **Organic / Tree** (dual clevis & side plates) |
| 7 | Femur Link (78 mm) | [femur_link_x6.stl](dist/stl/femur_link_x6.stl) | Standard | 6 | `88.0 × 47.2 × 30.8` | 9.9 g / **59.4 g** | PETG / PLA+ | 40% Gyroid, 4 walls | Side arm flat on build plate | **Organic / Tree** (upper clevis & side plates) |
| 8 | Tibia Link (94 mm + M3 heat-set tip) | [tibia_link_x6.stl](dist/stl/tibia_link_x6.stl) | **Updated** | 6 | `105.8 × 44.1 × 23.6` | 20.0 g / **119.8 g** | PETG / PLA+ | 40% Gyroid, 4 walls | Flat side down on build plate | **Organic / Tree** (upper clevis & taper) |
| 9 | 95A TPU Slip-On Foot Boot (+10 mm) | [foot_boot_tpu_x6.stl](dist/stl/foot_boot_tpu_x6.stl) | **Standard** | 6 | `24.8 × 24.8 × 24.0` | 6.1 g / **36.9 g** | **95A TPU** | 20% Gyroid, 3–4 walls | Flat traction pad down (`Z = 0`) | **None (100% support-free)** |
| | **Total Printed Parts** | **9 Unique STLs** | — | **34 pcs** | **Max 170 × 148 mm** | **494.0 g** | ~0.5 kg PETG + ~40 g TPU | — | — | Organic/Tree on 8 PETG parts; None on TPU feet |

> **Tip for Blind Heat-Set Inserts, Teardrop Sockets, WAGO Cradles & Captive Hex Nuts:** Press the `4× M2.5` (Pi 5) and `2× M3` (Buck) brass inserts straight down from above with a soldering iron (`~230–250 °C` for PETG, `~200–220 °C` for PLA+) until flush with each boss top (`0.4 mm` lead-in chamfer built in). Press Waveshare's `4×` included M2.5 brass hex standoffs straight into the `Ø5.00 mm` SO-ARM101 teardrop sockets (firm press-fit; zero soldering iron needed). **WAGO 221-413 cradle fit tip:** if your printer's dimensional tolerance leaves a WAGO 221-413 slightly loose inside its rear snap-in cradle, place a tiny square of double-sided / VHB tape on the cradle floor under the connector body for a snug, rattle-free seat while keeping the top orange levers 100% accessible. For captive M3 (`5.65 mm` AF) and M2 (`4.15 mm` AF) nut pockets on the bottom deck and camera mount, use the "screw-pull technique" if your printer slightly over-extrudes.

---

## 2. Complete Hardware & Electronics Bill of Materials (BOM)

### A. Core Electronics & Actuators (Hexapod + Native USB-C Power Architecture)

| Item | Qty | Key Specification | Mass | Notes |
|---|---:|---|---:|---|
| **Feetech STS3215 (1:345) Bus Servos** | 18 | 30 kg·cm (`2.94 N·m`) @ 12V, `45.22×24.72×35.0 mm` | 990 g | Includes 18× Ø20 mm 25T M3-threaded aluminum horns, 18× M3-threaded rear idler horns, `M2` (`PA2.0`) body screws, `M3×6` center shaft & `PA3.0×5` idler screws, and 18× 3-pin TTL bus cables |
| **KBT 12V 5200mAh Li-ion Pack** | 1 | Bare leads, `70×55×38 mm`, **5A cont / 10A peak BMS** | 295 g | Mounts in lower central `battery_cradle_hatch` at lowest CG (`Z = -24 mm`) |
| **Raspberry Pi 5 (+ microSD)** | 1 | `85×56×16 mm` (bare board), `58×49 mm` M2.5 pattern | 46 g | Mounted front-center `(+41, -10)`, rotated `-90°` on `4× M2.5` blind heat-set bosses (`Z = +33 mm` PCB): 40-pin GPIO faces `+X`, Ethernet/USB-A face `-Y`, microSD + power button face `+Y`, USB-C power at `(+13.0, +21.3 mm)` facing `-X` into a `26.5 mm` open corridor toward the buck (`~39 mm` run) |
| **Waveshare Bus Servo Adapter (A)** | 1 | `42×33×14 mm`, `37×28 mm` M2.5 pattern, dual TTL ports | 15 g | Mounted rear-left `(-30, +31)` (`yaw = +90°`) on its **4× included M2.5 brass hex standoffs** pressed into SO-ARM101 `Ø5.00 mm` blind teardrop sockets; set mode jumper to **Position B (USB-to-Serial)**; USB-C faces `+Y` open air, 12V terminal faces `-Y`, Port 1 = Left legs (IDs 1–9), Port 2 = Right legs (IDs 10–18) |
| **KLUNOXJ 12V→5V 5A Potted Buck Converter (Straight USB-C)** | 1 | `46×32×18 mm` body + `56.0 mm` short-side mounting ears, `5.0–5.15V` regulated | 45 g | Mounted rear-mid `(-24, -15)` (`yaw = 0°`) on a coplanar `+2.0 mm` raised bed (`Z = +28 mm`) with 4 low corner alignment L-bumpers (`22 mm` wide-open `±X` ear/wire ends) and bolted directly from above into **`2× M3` blind heat-set brass inserts** at `(-52, -15)` & `(+4, -15)` (zero zip ties!) |
| **WAGO 221-413 3-Port Lever Connectors** | 2 | `19×19×8.5 mm` each, 32A rated | 10 g | Snap directly into rear symmetric side-retention cradles at `(-70, +21)` (`+12V` left) and `(-70, -21)` (`GND` right) with **100% open top orange levers** and **zero zip ties** *(add a tiny square of double-sided / VHB tape underneath if slightly loose on your printer)* |
| **Passive 3-to-1 Molex 5264-3P Bus Splitters** | 2 | 3-pin 2.54 mm Molex 5264-3P (Feetech/Waveshare TTL bus compatible, 1-in → 3-out) | ~12 g | **1 on Waveshare Port 1** (splits to left legs `FL`, `ML`, `RL`) + **1 on Port 2** (splits to right legs `FR`, `MR`, `RR`) — required because STS3215 servos only have 2 parallel ports. **Do NOT buy JST-SM LED strip splitters** (wrong housing/pinout!) |
| **5.5×2.1 mm DC Barrel Pigtail** | 1 | 18–20 AWG bare-to-barrel (or direct screw terminals) | ~15 g | Feeds 12V from WAGO blocks to Waveshare Bus Servo Adapter |
| **720P 120° DFOV USB 2.0 UVC Camera** | 1 | `32×32×22 mm` board (SO-ARM101 `27×27 mm` pitch, `16×16` turret + `27×6.5` ear cutout) | 20 g | Top-mounted above front top deck in `camera_mount_32x32` at `-10°` downward tilt (`Z = +51 mm`, clearing front standoff & rear USB cord) |
| **Short USB-A → USB-C Data Cable** | 1 | 15 cm shielded | ~15 g | Connects Raspberry Pi 5 USB-A to Waveshare Bus Servo Adapter USB-C |
| **Pimoroni Blinkt!** *(Optional)* | 1 | 8× APA102 RGB LED bar, plugs onto Pi 5 40-pin GPIO (`BCM23` DAT / `BCM24` CLK) | ~5 g | Zero soldering — shows live arming, gait/RL policy, trick rainbow, low-battery & E-Stop status automatically via `pi/blinkt_status.py` (native Pi 5 `lgpio`/`gpiod`) |

### B. Fasteners, Nuts & Bench Consumables (Audited ST3215.dxf Stackups)

> **Zero Servo-Pinch Screws, Zero Zip Ties on Electronics, 100% Top-Down Serviceability:** All 18 STS3215 servos mount positively into exact asymmetric `ST3215.dxf` seats using **`120 × M2` (`PA2.0`)** factory body screws (`48×` for the 6 deck-mounted coxa servos at `8 × M2` each + `36×` for 6 femur servos at `6 × M2` each + `36×` for 6 tibia servos at `6 × M2` each — `4×` on `+Y` sticker side + `2×` on the closed end of the `-Y` wire side, matching SO-ARM101's open wire-side slide-in), and all 18 double-shear joints bolt directly into the front 25T & rear idler M3-threaded aluminum horns (`4+4 × M3×6` = **`144 × M3×6`**, zero nuts on horns). On the top deck, every electronics board fastens strictly from above using **`4× M2.5` + `2× M3` blind heat-set brass inserts** (Pi 5 & KLUNOXJ Buck), **Waveshare's `4×` included M2.5 brass hex standoffs** pressed into SO-ARM101 teardrop sockets, and twin **WAGO 221-413 snap-in cradles** — **zero underside M2.5 nuts and zero zip ties on electronics!**

| Category | Exact Item | Exact Qty Needed | Recommended Pack (+spares) | Where Used & Audited Notes |
|---|---|---:|---:|---|
| **M2 (`PA2.0`) Body Screws** | `M2 × 6 mm` (`PA2.0`) Pan / Socket Head Screw | 72 | 100 pcs *(incl. with STS3215)* | **12 leg servos × 6**: `36×` femur servos in `coxa_clevis_bracket` (`4×` on `+Y` sticker side + `2×` lower-front on open `-Y` wire side) + `36×` tibia servos in `femur_link` (`4×` on `+Y` sticker side + `2×` rear on open `-Y` wire side) — exact SO-ARM101 open wire-side slide-in |
| **M2 (`PA2.0`) Body Screws** | `M2 × 8 mm` (`PA2.0`) Pan / Socket Head Screw *(or `M2×6`)* | 48 | 48+ pcs *(incl. with STS3215)* | **6 coxa servos × 8**: `24×` from underneath `chassis_bottom_deck` (`24.45×20.50 mm` pitch) + `24×` from above `chassis_top_deck` (`20.70×20.50 mm` pitch, `24/24` unobstructed vertical bores recessed flush below `Z=+26 mm` in Step 4 before electronics!) — **`120 pcs` M2 (`PA2.0`) body screws total** |
| **M2 Camera Screws** | `PA2.0 / M2 × 6 mm` Self-Tapping Servo Screws *(same small screws as STS3215 motors!)* | 4 | *(included w/ servos)* | `32×32 mm` USB camera PCB directly into SO-ARM101 `Ø1.95 mm` pilot holes on `camera_mount_32x32` (zero M2 nuts needed) |
| **M2.5 Heat-Set Inserts** | `M2.5 × 4 mm` (`OD 3.5–3.6 mm`) Heat-Set Brass Insert | 4 | 10 pcs | Pressed top-down into the `4×` blind Pi 5 bosses (`Ø3.60 × 5.5 mm`, `7.5 mm` solid floor beneath) on `chassis_top_deck_x1.stl` |
| **M2.5 Screws (Pi 5)** | `M2.5 × 6 mm` (or `M2.5 × 8 mm`) Socket / Pan Head Screw | 4 | 10 pcs | Bolts Raspberry Pi 5 (`1.6 mm` PCB) top-down directly into the `4× M2.5` blind heat-set brass inserts |
| **Waveshare Brass Standoffs & M2.5 Screws** | `4× M2.5` Brass Hex Standoffs + `4× M2.5` Screws | 4 sets | *(included with Waveshare)* | Waveshare's included brass hex standoffs press straight into the `4×` SO-ARM101 `Ø5.00 mm` blind teardrop sockets (`4.5 mm` deep, `6.5 mm` solid floor); Waveshare PCB bolts top-down with its included M2.5 screws |
| **M3 Heat-Set Inserts** | `M3 × 5 mm` (`OD 4.2–4.5 mm`, Voron standard) Heat-Set Brass Insert | 8 | 10+ pcs | `2×` blind KLUNOXJ Buck bosses on `chassis_top_deck_x1.stl` + `6×` blind axial ankle pockets on `tibia_link_x6.stl` (retains `foot_boot_tpu_x6.stl`) |
| **M3 Buck Screws** | `M3 × 8 mm` Socket / Pan Head Cap Screw | 2 | 10 pcs | Bolts KLUNOXJ 12V→5V Buck ears (`(-52, -15)` & `(+4, -15)`) top-down into the `2× M3` blind heat-set inserts (zero zip ties!) |
| **M3 Horn Bolts** | `M3 × 6 mm` Socket / Button Head Cap Screw | 144 | 160 pcs | **18 joints × 8** (`4×` front 25T aluminum horn + `4×` rear idler aluminum horn on every `coxa_clevis_bracket`, `femur_link`, and `tibia_link` — threads directly into the aluminum horns' M3 threads, **no nuts needed on horns!**) |
| **M3 / PA3.0 Center Screws** | `18× M3 × 6 mm` Center Shaft + `18× PA3.0 × 5 mm` Rear Idler | 36 | *(included with STS3215)* | `18× M3×6` front 25T spline center shaft screws + `18× PA3.0×5` coaxial rear idler hub screws |
| **M3 Screws** | `M3 × 10 mm` (or `M3 × 12 mm`) Socket Head Cap Screw | 8 | 15 pcs | `2× camera_mount_32x32` top-deck nose bolts at `(80, ±14)` + `6× foot_boot_tpu` axial foot-retention screws into the tibia M3 heat-set inserts |
| **M3 Screws** | `M3 × 12 mm` Socket Head Cap Screw | 4 | 15 pcs | `4× battery_cradle_hatch` bolts beneath bottom deck |
| **M3 Screws** | `M3 × 50 mm` Socket Head Cap Screw | 6 | 10 pcs | `6× chassis_standoff_column` **single long through-bolts** (top pocket floor `Z=+23.35` → `40 mm` hollow standoff → bottom captive M3 hex nut at `Z=-23.35`: `46.7 mm` grip + `2.4 mm` nut = `49.1 mm` stackup; `M3×50` + `1 mm` washer sits flush, or no washer protrudes `0.65 mm` cleanly; `M3×45` is too short!) |
| **M3 Washers** | `M3` Flat Washer (`1.0 mm` thick) | 6 | 20 pcs | Placed under the heads of the `6× M3×50` standoff through-bolts so bolt tips sit cleanly recessed inside bottom captive nuts |
| **M3 Nuts** | `M3` Hex Nut (`5.5 mm` AF) | 12 | 25 pcs | Bottom deck (`10`: `6` standoffs + `4` battery bay), top deck camera nose (`2`) |
| **Small Zip Ties** | `2.5 mm × 100 mm` Nylon Cable Ties | 12–18 | 25+ pcs | Secures 3-pin servo bus cables neatly along femur/tibia links and the top deck's `6` flush harness anchors (**cable bundles only — zero zip ties on electronics!**) |
| **Battery Strap** | `20 mm × 250 mm` Velcro Hook-and-Loop Strap | 1 | 2 pcs | Secures KBT 12V battery inside `battery_cradle_hatch` |
| **Optional Spike Buffer** | **2200 µF 16V Low-ESR Electrolytic Capacitor** (`Ø12.5×20 mm`) | 1 (optional) | 2 pcs | Wires directly across Waveshare 12V screw terminals (zip-tied flat to harness) to damp servo inrush spikes |

---

## 3. Complete Power & Bus Wiring Diagrams

### A. 12V Power Distribution & Raspberry Pi 5 Straight USB-C Wiring

```mermaid
flowchart LR
    BAT["KBT 12V 5200mAh Li-ion\n(Bare Leads: Red +12V, Black GND)\nBMS: 5A Cont / 10A Peak"]
    WPOS["WAGO 221-413 #1\n(+12V Bus - Rear-Left Snap Cradle)"]
    WGND["WAGO 221-413 #2\n(GND Bus - Rear-Right Snap Cradle)"]
    CAP["Optional 2200 uF 16V\nLow-ESR Capacitor\n(Across 12V Terminals)"]
    WS["Waveshare Bus Servo Adapter (A)\nJumper: Position B (USB-to-Serial)\n5.5x2.1mm DC Barrel / 12V Screw In"]
    BUCK["KLUNOXJ 12V -> 5V 5A\nPotted Buck Converter\n(Straight USB-C Output Lead)"]
    PI["Raspberry Pi 5\nNative USB-C 5V/5A Power Port\nFront-Center (+13.0, +21.3 mm) | PMIC Protected"]
    CAM["720P 120° USB Camera\n(32x32mm, Top-Mounted Front Nose)"]

    BAT -- "+12V Red" --> WPOS
    BAT -- "GND Black" --> WGND
    WPOS -- "+12V (DC Barrel Pigtail)" --> WS
    WGND -- "GND" --> WS
    WS --- CAP
    WPOS -- "+12V" --> BUCK
    WGND -- "GND" --> BUCK
    BUCK -- "5.05V 5A Straight USB-C\n(Short ~39 mm Run Across Corridor)" --> PI
    PI <-- "USB-A to USB-C\n(1 Mbps Serial Data)" --> WS
    CAM -- "USB-A Data" --> PI
```

### B. Raspberry Pi 5 Power, Mandatory OS Setup & Persistent `udev` Ports

Powering the Raspberry Pi 5 through its **native USB-C power port** preserves the full onboard PMIC, over-voltage, and reverse-polarity protections — zero bare GPIO power wiring is required. The bare Pi 5 (`16 mm` tall) mounts front-center at `(+41.0, -10.0)` (`yaw = -90°`) on `7.0 mm` blind `M2.5` heat-set bosses (`PCB Z = +33.0 mm`) with unobstructed open-air passive airflow across the top deck:
- **Direct straight USB-C power port**: sits at deck coordinates `(+13.0, +21.3 mm)` facing `-X` into a **`26.5 mm` wide open central corridor** directly facing the KLUNOXJ 12V→5V buck converter (`(-24, -15)`) — giving a clean, short **`~39 mm` straight USB-C run** with zero sharp bends.
- **Port accessibility**: 40-pin GPIO faces `+X` (front), Ethernet + 4× USB-A face `-Y` (right open air), and microSD + Pi 5 tactile power button face `+Y` (left open air).

#### Mandatory Pi 5 OS & EEPROM Configuration (Step 12)
Because the KLUNOXJ 12V→5V 5A buck converter is a fixed-5V **non-PD** supply, Raspberry Pi OS defaults to throttling total USB peripheral current to `600 mA` (which can cause 720P camera or Waveshare dropouts) and leaves the Pi 5 PMIC drawing `~1.4 W` after `sudo shutdown now`. Apply both settings right after first boot:

```bash
# 1. Unlock full 1.6 A USB peripheral power budget on a non-PD 5V buck:
echo "usb_max_current_enable=1" | sudo tee -a /boot/firmware/config.txt

# 2. Drop Pi 5 shutdown draw from ~1.4 W to ~0.01 W (protects KBT pack if WAGO lever stays closed):
sudo rpi-eeprom-config --edit
# Inside the editor, set:
#   POWER_OFF_ON_HALT=1
# Save, exit, and reboot:
sudo reboot
```

#### Persistent Device Paths (`udev` Rules for `/dev/hexapod_servos` & `/dev/hexapod_cam`)
Avoid port-number flips (`/dev/ttyACM0` vs `/dev/ttyUSB0`, `/dev/video0` vs `/dev/video2`) across reboots by either using `/dev/serial/by-id/...` & `/dev/v4l/by-id/...` directly or creating `/etc/udev/rules.d/99-hexapod.rules`:

```bash
# Inspect your exact USB Vendor/Product IDs first:
ls -l /dev/serial/by-id/ /dev/v4l/by-id/
udevadm info -a -n /dev/ttyACM0 | grep -E 'idVendor|idProduct' | head -n 4

# Create persistent symlinks (example for Waveshare CH340/CP2102/ACM & 720P UVC camera):
sudo tee /etc/udev/rules.d/99-hexapod.rules <<'EOF'
# Waveshare Bus Servo Adapter (A) — adjust idVendor/idProduct to match your board (1a86:7523 CH340, 1a86:55d3 CH343, or 10c4:ea60 CP210x)
SUBSYSTEM=="tty", ATTRS{idVendor}=="1a86", SYMLINK+="hexapod_servos", MODE="0666"
SUBSYSTEM=="tty", ATTRS{idVendor}=="10c4", SYMLINK+="hexapod_servos", MODE="0666"

# 720P UVC Camera (index 0 = main video capture node)
SUBSYSTEM=="video4linux", ATTR{index}=="0", DRIVERS=="uvcvideo", SYMLINK+="hexapod_cam", MODE="0666"
EOF
sudo udevadm control --reload-rules && sudo udevadm trigger
ls -l /dev/hexapod_servos /dev/hexapod_cam
```

> **STAGED BENCH POWER-UP CHECKLIST (STEP 12):**
> 1. Confirm Waveshare mode jumper is on **Position B (USB-to-Serial)** and Pi 5 USB-C power plug is **UNPLUGGED**.
> 2. Close the KBT `+12V` WAGO lever first → verify the Waveshare 12V LED lights cleanly with zero shorts or heat (optionally verify `5.00–5.15 V` on the buck output).
> 3. Open the KBT `+12V` WAGO lever (power OFF), plug the KLUNOXJ buck's straight USB-C cable into the Pi 5 USB-C port at `(+13.0, +21.3 mm)` (short `~39 mm` run across the central corridor), then close the `+12V` WAGO lever to boot.
> 4. After rebooting with `usb_max_current_enable=1`, run `vcgencmd get_throttled` and confirm output is `throttled=0x0`.

### C. Split 2-Branch STS3215 Serial Bus Wiring (2× Passive 3-to-1 Molex 5264-3P Splitters, IDs 1–18)

Each Feetech STS3215 servo has only **2 parallel 3-pin TTL ports** (in/out), so within each leg the 3 servos daisy-chain linearly (`Coxa → Femur → Tibia`), and **two passive 3-to-1 Molex 5264-3P splitters** fan out the two Waveshare Bus Servo Adapter ports to the 3 left legs and 3 right legs cleanly. Splitting the 18 servos across both Waveshare ports keeps per-header current under ~2.5 A during walking and eliminates awkward leg-to-leg return runs:

> **Connector Warning — Use Molex 5264-3P, NOT JST-SM LED Splitters!**
> Feetech STS3215 servos and the Waveshare Bus Servo Adapter use **2.54 mm Molex 5264-3P** (3-pin parallel TTL bus) sockets. Common 3-pin **JST-SM LED strip splitters** look superficially similar in online listings, but their housings and latch keys are physically incompatible (and reversed power pins will destroy servos). Always use genuine **Molex 5264-3P** passive splitters/hubs and verify pin-1-to-pin-1 straight-through continuity (`GND / +12V / SIG`) before applying 12V.

```mermaid
flowchart TB
    WS["Waveshare Bus Servo Adapter (A)\n1 Mbps Half-Duplex TTL Serial (Jumper B)"]

    subgraph P1["Port 1 — Left Side Legs (IDs 1–9)"]
        SP1["Passive 3-to-1 Splitter #1\n(Molex 5264-3P)"]
        FL["FL Leg (+45°)\nCoxa ID 1 → Femur ID 2 → Tibia ID 3"]
        ML["ML Leg (+90°)\nCoxa ID 4 → Femur ID 5 → Tibia ID 6"]
        RL["RL Leg (+135°)\nCoxa ID 7 → Femur ID 8 → Tibia ID 9"]
        SP1 --> FL
        SP1 --> ML
        SP1 --> RL
    end

    subgraph P2["Port 2 — Right Side Legs (IDs 10–18)"]
        SP2["Passive 3-to-1 Splitter #2\n(Molex 5264-3P)"]
        FR["FR Leg (-45°)\nCoxa ID 10 → Femur ID 11 → Tibia ID 12"]
        MR["MR Leg (-90°)\nCoxa ID 13 → Femur ID 14 → Tibia ID 15"]
        RR["RR Leg (-135°)\nCoxa ID 16 → Femur ID 17 → Tibia ID 18"]
        SP2 --> FR
        SP2 --> MR
        SP2 --> RR
    end

    WS -- "Port 1 (3-Pin TTL)" --> SP1
    WS -- "Port 2 (3-Pin TTL)" --> SP2
```

| Leg | Bus Port | Hip XY (mm) | Mount Yaw | Coxa ID | Femur ID | Tibia ID | Tripod Group |
|---|---|---|---:|---:|---:|---:|---|
| **FL** | Port 1 (Left) | `(+66, +52)` | `+45°` | **1** | **2** | **3** | Group A |
| **ML** | Port 1 (Left) | `(0, +66)` | `+90°` | **4** | **5** | **6** | Group B |
| **RL** | Port 1 (Left) | `(-66, +52)` | `+135°` | **7** | **8** | **9** | Group A |
| **FR** | Port 2 (Right) | `(+66, -52)` | `-45°` | **10** | **11** | **12** | Group B |
| **MR** | Port 2 (Right) | `(0, -66)` | `-90°` | **13** | **14** | **15** | Group A |
| **RR** | Port 2 (Right) | `(-66, -52)` | `-135°` | **16** | **17** | **18** | Group B |

### D. Programming Servo IDs (1–18), 60% Torque Cap & Zeroing (No LeRobot Required)

Brand-new Feetech STS3215 servos ship with factory **ID `1`** at **1,000,000 bps**. Always plug in **ONLY ONE** servo at a time (with 12V connected to the Waveshare Bus Servo Adapter and jumper set to **Position B: USB-to-Serial**) before assigning its ID. Everything runs directly from the built-in Python script (`hexapod/setup_servos.py`, pure `pyserial` — zero LeRobot or external SDK needed).

> **Tip:** Open the interactive 3D Assembly Guide (`uv run hexapod-guide` → Step 1), paste your USB port once into the **USB Serial Port** box (e.g. `/dev/ttyACM0` or `/dev/cu.usbmodemXXXX`), and copy-paste every command ready to run!

```bash
# 1. Find your Waveshare USB serial port (macOS /dev/cu.usbmodem*, Linux/Pi /dev/ttyACM*, Windows COM*):
uv run hexapod-setup-servos --find-port

# 2. Option A — Set a single motor's ID (1..18), 60% BMS torque cap & zero position (0° center = 2048 ticks):
uv run hexapod-setup-servos --port /dev/ttyACM0 --id 1

#    (Optional: move to literal raw encoder tick 0 instead of 0° center 2048:)
uv run hexapod-setup-servos --port /dev/ttyACM0 --id 1 --zero

# 3. Option B — Guided 18-servo wizard (steps through IDs 1..18, ONE servo plugged in at a time):
uv run hexapod-setup-servos --port /dev/ttyACM0

# 4. Step 12 bench check — scan all 18 daisy-chained servos and verify position & 60% torque cap:
uv run hexapod-setup-servos --port /dev/ttyACM0 --scan
```

*(Safety: `hexapod-setup-servos` refuses to flash if more than 1 servo is detected on the bus, so you can never overwrite an assembled daisy chain.)*

### E. Physical Motor Positioning, Zeroing & Sim-to-Real Policy Calibration

1. **Fixed Chassis Angles vs. Servo Zeroing**: The `+45°/+90°/+135°` (left) and `-45°/-90°/-135°` (right) leg yaw angles are **built directly into the 3D-printed pockets of `chassis_bottom_deck_x1.stl`**. Every coxa servo is centered to `2048` and its bracket points straight radially outward along its pocket centerline (`q_coxa = 0°`).
2. **Stage 1 — Coarse Mechanical Indexing at `2048` Ticks (within `±7.2°` of one 25T spline tooth)**:
   All 6 legs share the **exact same local joint orientation and MuJoCo sign** (`+Z_servo` on STS3215 rotates CW when ticks increase):

   | Joint | Servo IDs | 25T Spline Faces | Horn Alignment at `2048` Ticks (`q_cal`) | MuJoCo `+q` | `dir_sign` | Neutral Stand Target |
   |---|---|---|---|---|---:|---|
   | **Coxa** | `1, 4, 7, 10, 13, 16` | **+Z (UP)**, recessed `-Z` 3-pin bus ports over deck window | Straight radially outward along deck seat (`0°`) | CCW from top (`+Z`) | **`-1`** | `0°` → `~2048` ticks |
   | **Femur** | `2, 5, 8, 11, 14, 17` | **+Y_leg (LEFT** looking outward) | Straight horizontal, level with chassis decks (`0°`) | Pitch leg UP (`-Y_leg`) | **`+1`** | `+20°` → `~2276` ticks |
   | **Tibia** | `3, 6, 9, 12, 15, 18` | **+Y_leg (LEFT**, same side as femur) | **90° straight vertical DOWN** (`L`-shape, `-90°`) | Extend UP (`-Y_leg`) | **`+1`** | `-105°` → `~1877` ticks |

   *Why mount the tibia at `-90°` (`L`-shape) at `2048`?* Because its MuJoCo working range is `[-135°, -25°]`; mounting at `-90°` centers the entire walking range inside `[1536 .. 2788]` ticks (zero `0/4095` wraparound risk) and makes bench alignment trivial with a flat table or square.

3. **Stage 2 — Precision Sim-to-Real Zero Calibration (`0.09°` accuracy for RL policies)**:
   Because a 25T spline tooth is `14.4°` wide, physical assembly alone leaves up to `±7.2°` of offset per joint. Once assembled (Step 12), run:
   ```bash
   # Disables torque on all 18 servos; place the hexapod in flat-bench Calibration Pose
   # (coxa 0° straight out, femur 0° horizontal, tibia -90° straight vertical down),
   # then press Enter to save exact per-joint zero_tick offsets to calibration.json:
   uv run hexapod-setup-servos --port /dev/ttyACM0 --calibrate
   ```
   Your walking policy / runtime then maps MuJoCo joint radians (`q_sim_rad`) ↔ real STS3215 ticks cleanly via `hexapod.setup_servos.sim_rad_to_ticks()` and `ticks_to_sim_rad()`:
   ```text
   ticks     = round(zero_tick + dir_sign * (q_sim_rad - radians(q_cal_deg)) * 4096 / (2 * pi))
   q_sim_rad = radians(q_cal_deg) + dir_sign * (ticks - zero_tick) * (2 * pi) / 4096
   ```
   *(If you prefer storing zeroing inside the servo EEPROM instead of `calibration.json`, STS3215 register `40 = 128` or `Homing_Offset` register `31` shifts the encoder zero directly — `pi/calibrate.py` does both automatically while saving `calibration.json` as a version-controllable backup.)*

---

## 4. KBT 12V 5200mAh BMS Current Budget & Charging Safety

### Real-World Current Budget (`2.12 kg` Total Mass, Raspberry Pi 5 + Camera)

The KBT 12V 5200mAh Li-ion pack (`3S` internal Li-ion with BMS) is rated for **5.0 A continuous discharge / ~10.0 A peak overcurrent cutoff**. With **Raspberry Pi 5 + 720P USB Camera** drawing **`~8.0 W` nominal (`~0.76 A @ 12V` through the 88%-efficient 12V→5V buck)**, our compact leg geometry (`L_coxa = 46 mm`, `L_femur = 78 mm`, `L_tibia = 108 mm`), tuned tripod stance radius, and **60% firmware torque cap (`1.76 N·m`)** keep the hexapod inside the BMS envelope:

| Operating Regime | 18× STS3215 Servo Draw | Pi 5 + Cam (`8.0 W @ 88%`) | Total 12V Battery Draw | KBT 5A BMS Status |
|---|---:|---:|---:|---|
| Idle (torque off, Pi 5 + cam active) | ~0.90 A | ~0.76 A | **~1.66 A** | Safe (33% cont) |
| Static Neutral Stance (6 feet grounded) | ~1.80 A | ~0.76 A | **~2.56 A** | Safe (51% cont) |
| **Wave Gait Walking** (5 feet grounded) | ~2.30 A | ~0.76 A | **~3.06 A** | **Safe (61% cont)** |
| **Tripod Gait Walking** (3 feet grounded, tuned stance) | ~3.2–4.0 A | ~0.76 A | **~4.0–4.8 A** | **Safe (80–96% cont)** |
| Brief Foot-Strike / Startup Peak | ~5.5–7.2 A | ~0.76 A | **~6.3–8.0 A** | Safe (< 10A peak cutoff) |

- **Estimated Runtime:** `5.2 Ah / 4.2 A ≈ 60–75 minutes` of active walking per charge (stop walking when pack drops below `10.5 V` to maximize cell longevity).
- **Mandatory Safeguards:**
  1. Never disable the **60% STS3215 torque cap** (`1.76 N·m`) unless bench-testing on a high-current lab PSU or after upgrading to a high-C 3S LiPo pack (Section 5).
  2. Always use soft-start acceleration curves when transitioning from limp to standing so all 18 servos do not draw simultaneous inrush current.
  3. Install the optional **2200 µF 16V low-ESR capacitor** across the Waveshare 12V terminals if you observe Pi 5 undervoltage flags (`vcgencmd get_throttled`) during aggressive gait transitions.

### Charging & Storage Safety
- **Always disconnect the KBT battery at the WAGO 221-413 lever connectors** (open BOTH `+12V` and `GND` levers) or remove the pack from `battery_cradle_hatch` before charging.
- Charge exclusively with the **KBT 12.6V CC/CV Li-ion charger** on a non-flammable surface; never leave Li-ion batteries charging unattended.
- For storage longer than 2 weeks, store the battery around ~11.4 V (~50% SoC) in a cool, dry location.

---

## 5. Real-World Contingencies, Troubleshooting & Pi 5 Runtime

### 1. KBT 5A BMS Trip Recovery
If the hexapod suddenly powers completely off (Waveshare LED and Pi 5 both dark) during a heavy stall or rapid squat, the KBT internal BMS overcurrent latch has tripped:
1. Open the `+12V` WAGO lever immediately and inspect all 6 legs for mechanical binding or jammed joints.
2. Leave the `+12V` lever open for **10 seconds** (some KBT BMS revisions require a brief 1–2 second tap on the KBT 12.6V charger to unlatch protection).
3. Re-close the WAGO lever with the robot propped on a stand and run `uv run hexapod-setup-servos --port /dev/ttyACM0 --scan` to confirm every servo still has the **60% (`600/1000`) torque cap** active.

### 2. Drop-In High-C 3S LiPo Battery Upgrade Path (Zero STL Changes!)
If future on-device vision inference + fast RL gaits outgrow the KBT pack's 5A continuous BMS limit, the existing `battery_cradle_hatch_x1.stl` cavity (`71 × 56 × 38 mm` internal clearance) accepts a standard **3S (11.1V nominal / 12.6V max) 2200–3300 mAh 25C+ LiPo pack** (typically `~70×35×25 mm` or `~68×50×28 mm`) with **zero reprinting**:
- Land an XT60-to-bare-leads pigtail into the existing WAGO 221-413 `+12V` / `GND` blocks.
- Because hobby 3S LiPo packs have no internal BMS, plug a **`3S` audible low-voltage buzzer/alarm set to `3.5 V/cell` (`10.5 V` total)** onto the LiPo balance lead and add a `15 A` inline blade fuse on the `+12V` lead.

### 3. Pi 5 Brownout & Thermal Throttling Diagnostics
Check power and thermal health on the Raspberry Pi 5 during walking tests:
```bash
vcgencmd get_throttled   # 0x0 = zero undervoltage or thermal throttling!
vcgencmd measure_temp    # Watch SoC temp under sustained inference (passive open-deck airflow; throttles at 80 °C)
```
If `get_throttled` reports bit `0x1` or `0x10000` (undervoltage detected):
1. Confirm `usb_max_current_enable=1` is present in `/boot/firmware/config.txt`.
2. Verify all WAGO 221-413 levers clamp stripped copper cleanly (no pinched insulation).
3. Install the **2200 µF 16V low-ESR capacitor** across the Waveshare 12V terminals to absorb servo switching transients.

### 4. Asymmetric `ST3215.dxf` Motor Orientation, Slide-In Assembly & `120 × M2` Screw Order
Real Feetech STS3215 housings are **asymmetric** (`14.0 mm` raised sticker boss on the spline/top side vs. `18.48 mm` raised rear block + recessed twin 3-pin TTL sockets on the wire/bottom side). Every hexapod bracket matches `ST3215.dxf` & SO-ARM101 directly for zero-force straight slide-in (`120 × M2` / `PA2.0` body screws total + `144 × M3×6` dual-horn bolts into the `36.50 mm` flat clevises):
- **Coxa servos (`chassis_bottom_deck` & `chassis_top_deck`, `8 × M2` each = `48×`):** Wire side (`-Z`) faces **DOWN** onto `chassis_bottom_deck` (`19.3 mm` rear-block pocket + `20.4 mm` twin 3-pin plug window); sticker side (`+Z`) faces **UP** into `chassis_top_deck` (`15.0 mm` full-length sticker pocket).
- **Femur servos (`coxa_clevis_bracket`, `6 × M2` each = `36×`):** Slide straight **DOWN from the `+Z` open top** with the sticker side facing `+Y` (`4× M2` along the `15.0 mm` open-top sticker slot) and the wire side facing open `-Y` (`2×` lower-front M2 + completely unobstructed twin 3-pin sockets).
- **Tibia servos (`femur_link`, `6 × M2` each = `36×`):** Slide straight **IN from the `+X` open front** (exact SO-ARM101 style) with the sticker side facing `+Y` (`4× M2` along the `15.0 mm` open-front sticker slot) and the wire side facing open `-Y` (`2×` rear M2 + completely unobstructed twin 3-pin sockets).
- **Install all 24 top coxa `M2×6/8` screws in Step 4 BEFORE Step 5 electronics (100% Top-Down Serviceability):** Bolt the bare top deck (`6× M3×50` + `24× M2` screws through `24/24` unobstructed vertical bores) first; then press in the `4× M2.5` + `2× M3` blind heat-set inserts and Waveshare's `4×` brass standoffs, snap in both WAGOs (100% open top levers), and bolt Buck, Waveshare, and Pi 5 strictly from above — zero underside M2.5 nuts and zero zip ties on electronics!
- **Torque `PA2.0` body screws snug, never over-torqued:** The `M2` (`PA2.0`) case screws thread into the servo's factory plastic bosses (`20.70×20.50 mm` sticker side / `24.45×20.50 mm` wire side) — tighten firmly until seated without stripping.

### 5. Waveshare Mode Jumper B Verification
If `uv run hexapod-setup-servos --scan` detects `0` servos even though the Waveshare 12V LED is lit and `/dev/ttyACM0` (or `/dev/hexapod_servos`) appears:
- Check the 2-pin/3-pin mode jumper on the Waveshare Bus Servo Adapter (A) and ensure it sits on **Position B (USB-to-Serial)**, not Position A (UART/MCU passthrough).
- Confirm your Linux user is in the `dialout` group (`sudo usermod -aG dialout $USER`, then log out and back in).

### 6. On-Device Raspberry Pi 5 Runtime & Policy Integration
Everything in this repository runs standalone on the Raspberry Pi 5 using pure Python (`pyserial` + `pi/` runtime — zero LeRobot dependency required):
- **`hexapod/spec.py`** defines the canonical 18-DOF leg order (`FL, ML, RL, FR, MR, RR`), servo IDs (`1–18`), joint limits, 60% torque cap, and Pi 5 + KBT 5A BMS current model.
- **`calibration.json`** (produced by `pi/calibrate.py` or `uv run hexapod-setup-servos --calibrate` in Step 12) stores exact per-joint `zero_tick` and `dir_sign` offsets (`0.09°` resolution) used directly by `pi/walk.py` at 50 Hz.
- **`HexapodEnv` (`hexapod/env.py`)** trains policies with hardware-matched 50 Hz observations (`73`-dim), `front_cam` (`120°` DFOV) vision rendering, domain randomization, and Pi 5 BMS-aware current penalties ready for ONNX / PyTorch inference directly on the Pi 5.
