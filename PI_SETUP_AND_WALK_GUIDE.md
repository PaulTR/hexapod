# Hexapod — Beginner's Pi 5 Setup & First Walk Guide

Welcome! This guide walks you from a box of parts and your Mac laptop all the way to driving your **hexapod** around the floor with an **Xbox Series X controller** — in plain English, with zero robotics background assumed.

The golden rule of this guide: **do as much as possible on your laptop first** (flashing all 18 motors, checking wiring, calibrating zero positions, and pre-configuring the microSD card) so the Raspberry Pi 5 works almost immediately on first boot — **no monitor, keyboard, or mouse needed for the Pi!**

---

## Quick Checklist ("Where Am I?")

- [ ] **Phase 1 (On Your Laptop):** Flash & tape-label all 18 STS3215 servo IDs (`1–18`), finish assembly, bench-check all 18 motors, run zero calibration directly into `pi/calibration.json`, and flash Raspberry Pi OS onto your microSD card.
- [ ] **Phase 2 (Connect Pi 5 & Copy `pi/`):** Power up the hexapod safely, copy the `pi/` folder over Wi-Fi (`scp -r pi ...`), run the one-command setup script (`setup_pi.sh`), and reboot once.
- [ ] **Phase 3 (Connect Xbox Series X Controller):** Plug in via USB-C for instant zero-setup control OR pair wirelessly over Bluetooth, then run the 5-second stick/button check.
- [ ] **Phase 4 (First Air Test & First Floor Walk):** Lift the hexapod onto a mug/box for a safe air test, verify `18/18 ONLINE`, stand up smoothly with **Menu (`≡`)**, and take your first gentle floor walk.
- [ ] **Phase 5 (Troubleshooting):** Quick plain-English fixes for Xbox pairing, permissions, battery BMS trips, crooked legs, or SSH lookup.

---

## Phase 1 — On Your Laptop (Before Touching the Pi)

Doing Steps 1–5 on your Mac laptop is much easier than doing them on the Pi, and every setting (servo IDs, 60% battery-safe torque limit, and your exact `pi/calibration.json`) travels right onto the robot.

### What You Need on the Bench
- **Hexapod electronics:** Waveshare Bus Servo Adapter (A), KBT 12V 5200mAh Li-ion battery (`KBT12-52A-01`), 2× WAGO 221-413 lever connectors, 18× Feetech STS3215 (1:345) servos, and a USB-C data cable to your laptop.
- **Masking tape + pen** (for labeling motors `1` through `18`).
- **microSD card (32 GB+)** + microSD card reader for your laptop.
- **Terminal open** inside this repository (`test-real-robot`), with `uv sync` already run once.

---

### Step 1.1 — Flash & Label All 18 Servo IDs (`1`–`18`), One Motor at a Time

Every brand-new STS3215 servo ships from the factory with **ID `1`**. If you plug two un-flashed motors in at the same time, they talk over each other — so you MUST plug in **ONLY ONE** motor at a time.

1. **Check the Waveshare board jumper:** Look at the tiny black jumper cap on the Waveshare Bus Servo Adapter (A). Make sure it is set to **Position B (USB-to-Serial)**.
2. **Connect 12V power** to the Waveshare adapter (from your KBT 12V battery via the WAGO 221-413 connectors — red `+12V` on left WAGO, black `GND` on right WAGO). The red/green power LED on the Waveshare board should light up.
3. **Plug the Waveshare adapter into your Mac** with a USB cable, then find its port name (zero extra tools needed):
   ```bash
   uv run hexapod-setup-servos --find-port
   # (Or on macOS: ls /dev/cu.usbmodem*)
   ```
   You will see something like `/dev/cu.usbmodem58370531011` (copy your exact port name).
   > **Copy-Paste Shortcut:** You can also open the interactive guide (`uv run hexapod-guide`), paste your USB port once into Step 1's **USB Serial Port** box, and copy-paste every command pre-filled with your port!
4. **Run the guided 18-motor wizard** (replace `/dev/cu.usbmodemXXXX` with your port):
   ```bash
   uv run hexapod-setup-servos --port /dev/cu.usbmodemXXXX
   ```
5. **Follow the prompts for IDs `1` through `18`:**
   - Plug **ONE** servo into the Waveshare adapter and press **`Enter`**.
   - The tool automatically sets its unique ID (`1..18`), locks the **60% battery-safe torque limit (`1.76 N·m`)** so the KBT 5A BMS stays happy, and moves the motor shaft to its zero angle **`0°` (`2048` ticks, midpoint of `0..4095`)**.
   - Unplug the motor and **immediately stick a numbered piece of tape (`1`, `2`, ..., `18`) on its body!**

> **Tip:** To flash and zero just **one** servo directly (say ID `7`), plug in ONLY that one servo and run:
> `uv run hexapod-setup-servos --port /dev/cu.usbmodemXXXX --id 7`
> *(Add `--zero` if you specifically want literal raw encoder tick `0` instead of the `0°` center `2048`.)*

---

### Step 1.2 — Finish Mechanical Build & Split-Bus Wiring

Open the interactive 3D step-by-step assembly guide directly in your browser by double-clicking **[assembly_guide/index.html](assembly_guide/index.html)** — **zero server needed!** *(Or run `uv run hexapod-guide` and open `http://127.0.0.1:8765/assembly_guide/`.)* Check [BOM_AND_PRINT_GUIDE.md](BOM_AND_PRINT_GUIDE.md) for screw sizes, print details, and wiring diagrams.

Because each STS3215 servo only has 2 parallel 3-pin ports (`Coxa → Femur → Tibia` within each leg), plug **two passive 3-to-1 Molex 5264-3P splitters** into the two TTL ports on the Waveshare Bus Servo Adapter (do **not** use incompatible JST-SM LED strip splitters) so current stays balanced across left and right sides:

| Waveshare Port | Side | Passive 3-to-1 Splitter Branches (`Coxa → Femur → Tibia`) | Servo IDs |
|---|---|---|---|
| **Port 1** | **Left** | Front-Left (`FL`), Mid-Left (`ML`), Rear-Left (`RL`) | **1–3**, **4–6**, **7–9** |
| **Port 2** | **Right** | Front-Right (`FR`), Mid-Right (`MR`), Rear-Right (`RR`) | **10–12**, **13–15**, **16–18** |

*(Leave the Raspberry Pi 5's USB-C power cable unplugged for now while you finish laptop testing.)*

---

### Step 1.3 — Bench-Check All 18 Motors From Your Laptop

With all 18 servos daisy-chained into the Waveshare adapter (12V ON, jumper on **Position B**, Waveshare USB plugged into your Mac):

```bash
uv run hexapod-setup-servos --port /dev/tty.usbmodemXXXX --scan
```

You should see a clean table with **`18/18 servos online`**, every motor showing **`60%`** max torque. If any motor says `MISSING`, double-check its 3-pin cable plug (they can feel snug!) and re-run `--scan`.

---

### Step 1.4 — Zero-Calibrate Each Motor One-by-One Into `pi/calibration.json`

**No need to stress about horn angles during assembly!** You can bolt every aluminum horn on at whatever angle fits cleanly, then run the interactive **per-motor zero-calibration script** (`pi/calibrate.py`). It releases torque on all 18 motors, steps through them **one motor at a time**, lets you position that motor by hand and hit **`Enter`**, centers each motor's internal STS3215 EEPROM midpoint to `2048` (so it can never wrap around no matter how the horn was installed), and saves `pi/calibration.json` for `pi/walk.py`:

1. Run the per-motor zero tool on your laptop (auto-detects your Mac's `/dev/tty.usbmodem*` port, or pass `--port /dev/tty.usbmodemXXXX`):
   ```bash
   uv run python pi/calibrate.py
   ```
2. For each motor (`1` through `18`), hold just that one joint in its **flat-bench Calibration Pose** and press **`Enter`**:
   - **Coxa (hip, `0°`):** Pointed **straight radially outward** along its chassis deck pocket (`+45°/+90°/+135°` left, `-45°/-90°/-135°` right).
   - **Femur (upper leg, `0°`):** Straight **flat / horizontal**, level with the chassis top and bottom decks.
   - **Tibia (lower leg, `-90°`):** Pointed **straight vertical down**, forming a crisp **90° L-shape** with the horizontal femur.

   ```text
   SIDE VIEW (One Leg — Flat-Bench Calibration Pose)       TOP-DOWN VIEW (All 6 Coxas at 0° Straight Out)

                    Femur = 0° (flat, horizontal)                      FL (1-3)           FR (10-12)
       ┌─────────┐   [Coxa]───────────●                                   \   +45°   -45°   /
       │ Chassis │───(0°)             │                                    \    FRONT      /
       └─────────┘                    │ Tibia = -90°                        ┌─────────────┐
                                      │ (straight vertical          ML (4-6)│  HEXAPOD    │MR (13-15)
                                      │  down: crisp 90° L)        ─── +90° │   CHASSIS   │-90° ───
                                      ▼                                     └─────────────┘
                                  (foot tip)                               /   +135° -135° \
                                                                          /      REAR       \
                                                                      RL (7-9)           RR (16-18)
   ```
   *Flat-bench Calibration Pose reference: every coxa extends straight out along its printed pocket (`0°`), every femur sits dead horizontal (`0°`), and every tibia drops straight vertical down (`-90°`).*

3. Progress saves automatically after **every single motor** into **`pi/calibration.json`** (which gets copied straight to the Pi in Phase 2!).
   - Need to tweak just **one leg** or **one motor** later? Pass `--leg FL` or `--id 7` — all your other motors stay saved!
   - Prefer to calibrate directly on the Pi 5 later? Run **`~/Documents/pi/calibrate.sh`** (`--leg FL` / `--id 7` work identically on the Pi!).
   - Want to leave servo EEPROM untouched and store raw encoder ticks only? Pass `--software-only`.

---

### Step 1.5 — Flash the Raspberry Pi 5 microSD Card (Headless Wi-Fi + SSH)

You do **not** need a monitor, micro-HDMI cable, or USB keyboard for your Pi 5!

1. Download and open **[Raspberry Pi Imager](https://www.raspberrypi.com/software/)** on your Mac.
2. Insert your microSD card into your Mac's card reader.
3. Choose:
   - **Raspberry Pi Device:** `Raspberry Pi 5`
   - **Operating System:** `Raspberry Pi OS (64-bit)` (either **Lite** or **Desktop** — **Lite 64-bit** is smallest, fastest, and saves battery since we control the hexapod over SSH!)
   - **Storage:** Your microSD card.
4. Click **Next** → click **Edit Settings** (this is the magic step that skips needing a monitor!):
   - **General tab:**
     - Set hostname: `hexapod` *(so you can reach it at `hexapod.local`)*
     - Set username & password: e.g. username `paul` and a password you'll remember
     - Configure wireless LAN: enter your home Wi-Fi name (SSID), password, and Wireless LAN country (e.g. `US`)
     - Set locale / time zone
   - **Services tab:**
     - Check **Enable SSH** → select **Use password authentication**
5. Click **Save** → **Yes** to apply custom OS settings → wait for writing & verification to finish → eject the microSD card safely.

---

## Phase 2 — Connect the Pi 5 & Copy `pi/` Over SSH

Now we switch the Waveshare USB cable from your laptop onto the Raspberry Pi 5!

### Step 2.1 — Wire Up & Power On Safely (Staged Power-Up)

1. Make sure the KBT 12V battery is **disconnected** (both `+12V` and `GND` WAGO 221-413 top orange levers flipped open in their rear snap-in cradles).
2. Slide the flashed **microSD card** into the Raspberry Pi 5's card slot (on the left/+Y open edge of the front-center Pi 5).
3. Plug the short **USB-A → USB-C data cable** from a Pi 5 USB-A port (right/-Y edge) to the rear-left **Waveshare Bus Servo Adapter (A)** (double-check jumper is still on **Position B**).
4. **Staged safety check:** Leave the KLUNOXJ 12V→5V buck converter's **straight USB-C power plug UNPLUGGED** from the Pi 5 for 5 seconds. Close the rear WAGO 221-413 levers (`+12V` red on left `(-70, +21)`, `GND` black on right `(-70, -21)`) and confirm the Waveshare 12V LED lights up cleanly with no warmth or smell.
5. Open the `+12V` WAGO lever, plug the buck's **straight USB-C cable** across the short `~39 mm` central corridor into the Raspberry Pi 5's native USB-C power port at `(+13.0, +21.3 mm)` (facing `-X` toward the rear-mid buck), then **close the `+12V` WAGO lever** to boot the Pi 5!
6. **Wait ~45–60 seconds** on first boot (the Pi 5 expands the microSD card and joins your Wi-Fi). The green activity LED next to the USB-C port will flicker rapidly and then settle down.

---

### Step 2.2 — Copy the `pi/` Folder From Your Mac to the Pi

From your Mac terminal (inside the `test-real-robot` folder — remember `pi/calibration.json` is already inside `pi/`!):

```bash
ssh paul@hexapod.local "mkdir -p ~/Documents" && scp -r pi paul@hexapod.local:~/Documents/
```

*(Replace `paul` with the exact username you chose in Raspberry Pi Imager! The `mkdir -p ~/Documents` part ensures `~/Documents/pi/` lands in the right place even on Raspberry Pi OS Lite, which doesn't create a `Documents` folder automatically.)*

- **First time connecting?** Type `yes` and press `Enter` when SSH asks *"Are you sure you want to continue connecting?"*.
- **Password looks blank when typing?** That's normal in Terminal — just type your Pi password and press `Enter`.
- **If `hexapod.local` says "Could not resolve hostname":** Open your home Wi-Fi router's admin page (or router app), look for a device named `hexapod` to find its IP address (like `192.168.1.42`), and run `scp -r pi paul@192.168.1.42:~/Documents/` instead.

---

### Step 2.3 — SSH Into the Pi & Run the One-Command Setup

Log into your Raspberry Pi 5 from your Mac terminal:

```bash
ssh paul@hexapod.local
```

Once you see the `paul@hexapod:~ $` prompt, run the one-command setup script with **`bash`** (never `sh`!):

```bash
bash ~/Documents/pi/setup_pi.sh
```

> **Important (`bash`, NOT `sh`):** Raspberry Pi OS maps `/bin/sh` to `dash`, which does not support Bash syntax used in these scripts. Always launch Pi scripts with **`bash setup_pi.sh`** or directly via their executable wrapper (**`./run.sh`**, **`./stand.sh`**, **`./calibrate.sh`**) — **never `sh setup_pi.sh` or `sh run.sh`**.

Grab a sip of water (~1–3 minutes). The script prints clear `[1/7]`..`[7/7]` progress steps and automatically handles everything tricky about Pi 5:
1. Adds `usb_max_current_enable=1` to `/boot/firmware/config.txt` so the Pi 5 delivers full USB power on the non-PD 5V buck converter.
2. Installs `/etc/udev/rules.d/99-hexapod.rules` so your servo board is **always** `/dev/hexapod_servos` (and your nose camera is `/dev/hexapod_cam`), and adds your user to `dialout` + `input` + `gpio` so no `sudo` is needed.
3. Installs minimal apt tools (`python3-venv`, `bluez`, `git`, `evtest`) plus native Pi 5 GPIO packages (`python3-lgpio` / `python3-gpiod`) for an optional Pimoroni Blinkt! LED bar.
4. Applies the critical **Raspberry Pi 5 Xbox Series X Bluetooth Low Energy fixes** (`UserspaceHID=true`, BLE connection intervals, `disable_ertm=Y`, plus best-effort `xpadneo` install).
5. Creates `~/Documents/pi/.venv` with `pyserial` and `evdev`.
6. Installs & enables `hexapod-walk.service` so `./run.sh --autostart` launches automatically on boot (always starting **DISARMED / Torque OFF** until you press **Menu (`≡`)**). To disable boot autostart anytime so it exits cleanly on boot, edit `~/Documents/pi/autostart.conf` and change `AUTOSTART=true` to `AUTOSTART=false` *(or pass `--skip-autostart` to `setup_pi.sh`; stop the live service before a manual run with `sudo systemctl stop hexapod-walk` and view boot logs with `journalctl -u hexapod-walk -f`)*.

---

### Step 2.4 — Optional Battery Saver (`POWER_OFF_ON_HALT=1`)

By default, a shut-down Pi 5 still sips ~1.4 W if left connected to the battery. This optional 10-second tweak drops shutdown draw to ~0.01 W:

```bash
sudo rpi-eeprom-config --edit
```

In the editor, add or change this line so it reads:

```text
POWER_OFF_ON_HALT=1
```

Save and exit (`Ctrl+O`, `Enter`, `Ctrl+X` in `nano`).

---

### Step 2.5 — Reboot Once

Reboot so the new USB power setting, `dialout`/`input` permissions, and Bluetooth settings take effect:

```bash
sudo reboot
```

Your SSH session will disconnect (normal!). Wait **~30 seconds**, then log back in from your Mac:

```bash
ssh paul@hexapod.local
```

---

## Phase 3 — Connect Your Xbox Series X Controller

> **Pro Tip (Saves 90% of Bluetooth headaches):** If you have an Xbox console or Windows PC nearby, update your Xbox Series X controller's firmware first via the **Xbox Accessories** app. Very old factory firmware is the #1 cause of Linux Bluetooth disconnects.

Choose **Option A** (fastest, zero setup!) or **Option B** (wireless Bluetooth):

### Option A — Instant USB-C Cable (Fastest First Test!)

Plug a standard **USB-C data cable** from the top of your Xbox Series X controller straight into any open **USB-A port** on the Raspberry Pi 5. That's it — it works immediately with zero pairing! (Great for your very first air test.)

---

### Option B — Wireless Bluetooth Pairing (`bluetoothctl`)

In your Pi 5 SSH terminal, open the Bluetooth tool:

```bash
bluetoothctl
```

Type these commands one line at a time inside `bluetoothctl`:

```text
power on
agent on
default-agent
scan on
```

Now pick up your Xbox Series X controller:
1. Press the **Xbox logo button** to turn it on.
2. Hold the tiny **Pair button `(((`** on the top edge (next to the USB-C port) for 3 seconds until the **Xbox logo flashes rapidly**.
3. Watch your SSH terminal — within a few seconds you'll see a line like:
   `[NEW] Device AA:BB:CC:DD:EE:FF Xbox Wireless Controller`
4. Copy that `AA:BB:CC:DD:EE:FF` address and run these 5 lines (using YOUR controller's address):

```text
scan off
pair AA:BB:CC:DD:EE:FF
trust AA:BB:CC:DD:EE:FF
connect AA:BB:CC:DD:EE:FF
quit
```

The Xbox logo should turn **solid white**! From now on, whenever you turn on the controller, it will reconnect to the hexapod automatically.

---

### Step 3.1 — 5-Second Controller Check

Verify the Pi sees your controller sticks and buttons cleanly:

```bash
~/Documents/pi/.venv/bin/python ~/Documents/pi/test_controller.py
```

Wiggle the left and right sticks and tap a few buttons — you should see live numbers move on screen! Press **`Ctrl+C`** when done.

---

## Phase 4 — First Air Test & First Floor Walk

### Step 4.1 — Prop the Hexapod Up Safely (Air Test!)

**Safety first:** Place the hexapod's belly on a **sturdy coffee mug, roll of tape, or small cardboard box** so all **6 feet hang freely in the air** with nothing in their way.

---

### Step 4.2 — Verify All 18 Servos From the Pi 5

```bash
~/Documents/pi/run.sh --scan
```

You should see **`18/18 ONLINE`** on `/dev/hexapod_servos` with battery voltage around `11.0–12.6 V`.

---

### Step 4.3 — Smooth Stand Utility & Walking Controller

Want to smoothly bring the robot from any arbitrary limp/crooked position straight into its default neutral standing pose (`0°, +20°, -105°`) without starting the full walking loop?

```bash
~/Documents/pi/stand.sh                    # Reads all 18 encoders first, smoothly eases to stand over 3.0 s (Enter/Ctrl+C to relax)
~/Documents/pi/stand.sh --pose cal         # Smoothly move to flat-bench calibration pose (0°, 0°, -90°)
```

To start the interactive **Xbox Series X walking controller** (analytical IK gait by default):

```bash
~/Documents/pi/run.sh
```

Or run a trained **ONNX RL standing/walking policy** (see **[RL_TRAINING_GUIDE.md](RL_TRAINING_GUIDE.md)** for Linux training, MuJoCo evaluation, and `scp` deployment):

```bash
~/Documents/pi/run.sh --policy ~/Documents/pi/policies/stand_policy.onnx
```

- The hexapod starts **DISARMED (Torque OFF)** — motors are completely limp and safe until YOU press **Menu (`≡`)**.
- Want to practice first without moving any motors at all? Run `~/Documents/pi/run.sh --dry-run`.
- No Xbox controller handy? Drive from your laptop keyboard over SSH with `~/Documents/pi/run.sh --keyboard` (`Space` = arm, `B`/`Esc` = emergency stop, `W/S/A/D` = walk/strafe, `Q/E` = turn, `1/2/3/4` = tripod/wave/ripple/pose, `5/6/7/8` = Wave Hello / Play Bow / Groove Dance / Crouch & Stretch tricks, `[/]` = speed, `R/F` = height).

### Xbox Series X Control Map (Walking + Choreographed Tricks)

| Control | What the Hexapod Does |
|---|---|
| **Menu (`≡`)** | **Arm & smoothly stand up** (gentle 1-second soft ramp — no sudden jump!) |
| **B** | **EMERGENCY STOP / Torque OFF** (instant limp motors — works even while holding `LT`/`RT`!) |
| **Left Stick** | Walk Forward / Backward & Strafe Left / Right *(also smoothly cancels an active trick)* |
| **Right Stick (Left / Right)** | Turn Left / Right in place or while walking |
| **LB / RB** | Speed Down / Up (starts at **60% Beginner speed**; steps: 40% / 60% / 80% / 100%) |
| **D-Pad Up / Down** | Raise / Lower body height |
| **A** | **Tripod** gait (default smooth walk — 3 feet move at a time) |
| **X** | **Wave** gait (extra stable — 5 feet stay on ground, **lowest battery draw**) |
| **Y** | **Ripple** gait (fluid medium-speed walk) |
| **View (`⧉`)** | Toggle **Pose** wiggle showcase / Stand |
| **Hold `RT` + Either Stick** | **Camera Look / Aim Mode** *(all 6 feet stay planted — smoothly pitches the front nose up/down `±14°` and pans left/right `±15°` so you can aim the camera without walking; release `RT` to level)* |
| **Hold `LT` + `A`** | **Trick — Wave Hello** *(shifts weight onto 5 grounded legs, lifts Front-Right leg & waves 3×)* |
| **Hold `LT` + `X`** | **Trick — Play Bow** *(deep nose-down respectful bow, holds, rises smoothly)* |
| **Hold `LT` + `Y`** | **Trick — Groove Dance** *(circular hip sway + bounce + yaw shimmy)* |
| **Hold `LT` + `View`** | **Trick — Crouch & Stretch** *(low crouch → tall proud stretch → calm settle)* |

*(Bonus safety: All 4 choreographed tricks use smoothstep transitions inside the 60% BMS envelope, moving a stick smoothly returns to walking, **B** always cuts torque immediately, and if your Xbox controller ever loses Bluetooth or runs out of batteries while walking, the hexapod automatically stops moving and holds a calm stance until the controller reconnects!)*

### Optional Pimoroni Blinkt! Status LED Bar (40-Pin GPIO, `BCM23` / `BCM24`)

Support for an optional **Pimoroni Blinkt!** (8× APA102 RGB LED bar) is **enabled by default** (`ENABLE_BLINKT_LEDS = True` in `pi/config.py`). If you plug one onto the Raspberry Pi 5's 40-pin GPIO header (rounded corners facing up/outward toward the front nose), `walk.py` and `stand.py` drive it automatically via native Pi 5 `lgpio`/`gpiod` and clear all LEDs cleanly on exit.

**Don't have a Blinkt! LED strip?** Everything works without it — you can leave it alone (it harmlessly no-ops if no GPIO driver is active) or explicitly turn it off so `BCM23`/`BCM24` are never touched:
- **Per run:** add `--no-leds` (`~/Documents/pi/run.sh --no-leds` or `~/Documents/pi/stand.sh --no-leds`)
- **Per shell session:** `export HEXAPOD_NO_LEDS=1`
- **Permanently:** change `ENABLE_BLINKT_LEDS = False` in `~/Documents/pi/config.py`

Test all animations on the bench anytime:

```bash
~/Documents/pi/.venv/bin/python ~/Documents/pi/blinkt_status.py --demo
# (Or turn all 8 LEDs off manually: ~/Documents/pi/.venv/bin/python ~/Documents/pi/blinkt_status.py --off)
```

| Blinkt! LED Pattern | Robot Status |
|---|---|
| **Blue sweeping scanner** | `DISARMED` — waiting for Xbox controller to connect |
| **Soft breathing Blue** | `DISARMED` — controller ready (press **Menu (`≡`)** / `Space` to arm) |
| **Amber filling bar (`0→8`)** | `ARMING` / `stand.py` smooth stand ramp in progress |
| **Solid Green / Teal / Lime / Cyan** | `ARMED` — analytical IK (`Tripod` / `Wave` / `Ripple` / `Pose`; animated wave while walking) |
| **Solid Mint-Green** | `stand.py` target pose reached & holding |
| **Cool-White / Ice-Cyan** | **Camera Look Mode** (`Hold RT + Stick` to aim front camera with feet planted) |
| **Rolling Rainbow** | Performing a choreographed **Trick** (`Hold LT + A/X/Y/View`) |
| **Purple / Magenta glow** | `ARMED` — ONNX RL policy active |
| **Alternating Amber / Blue** | `ARMED` — controller disconnected (velocity zeroed, holding calm stand) |
| **Outer LEDs flashing Amber (`0 & 7`)** | Non-fatal warning: low battery (`< 10.6 V`) or warm servo (`>= 60 °C`) |
| **Flashing Bright Red** | **E-Stop / Safety Cutoff** (low voltage `< 9.8 V`, over-temp `> 70 °C`, or missing servos) |

---

### Step 4.4 — Air Test Checklist → First Floor Walk!

1. **While propped in the air:** Press **Menu (`≡`)**. All 6 legs should glide smoothly over 1 second into a balanced standing stance.
2. Push the **Left Stick** gently forward — watch the legs cycle cleanly in alternating sets of 3 (Tripod) without bumping each other or pulling any cable tight.
3. Try **Right Stick** left/right to verify turning, then tap **B** to confirm emergency stop makes all 18 legs go limp instantly.
4. **Time for the floor!** Set the hexapod down on a flat surface (a low-pile rug, foam mat, or wood floor works much better than super-slick tile).
5. Press **Menu (`≡`)** — the hexapod smoothly lifts its belly off the ground!
6. Leave speed at the default **60% Beginner speed** (or tap **X** for ultra-gentle **Wave** gait) and push the **Left Stick** gently forward. **You're walking a real 18-motor robot!**

---

### Step 4.5 — Proper Shutdown (Do This Every Time!)

Pulling the battery while the Pi is running can corrupt the microSD card. Always shut down in this 4-step order:

1. Press **B** on your Xbox controller so all 18 servos turn torque OFF and the hexapod settles gently onto its belly.
2. Press **`Ctrl+C`** in your SSH terminal to stop `walk.py`.
3. Shut down the Raspberry Pi 5 cleanly:
   ```bash
   sudo shutdown -h now
   ```
4. **Wait ~10 seconds** until the Pi 5's green activity LED stops blinking (and turns off/steady red), **THEN** open the **WAGO 221-413 levers** to disconnect the KBT 12V battery!

*(Always disconnect the KBT 12V battery at the WAGO levers before charging it with its 12.6V charger.)*

---

## Phase 5 — Plain-English Troubleshooting

### 1. Xbox logo keeps blinking / controller won't stay connected
- **Did you reboot after `setup_pi.sh`?** The `UserspaceHID=true` and `disable_ertm=Y` fixes only activate after `sudo reboot`.
- **Clear old pairing and try fresh:** Run `bluetoothctl`, type `remove AA:BB:CC:DD:EE:FF`, then re-do `scan on` → `pair` → `trust` → `connect`.
- **Update Xbox firmware:** Connect the controller to an Xbox or Windows PC (Xbox Accessories app) to update its Bluetooth BLE firmware.
- **Zero-stress fallback:** Plug a USB-C cable from the Xbox controller straight into a Pi 5 USB-A port — works 100% of the time!

### 2. `Permission denied` on `/dev/hexapod_servos` or controller input
- Almost always means you haven't rebooted yet since running `setup_pi.sh` (Linux only applies new `dialout` and `input` group memberships after a reboot/re-login).
- Run `sudo reboot`, log back in, and check:
  ```bash
  groups                     # should include 'dialout' and 'input'
  ls -l /dev/hexapod_servos    # should point to ttyACM0 or ttyUSB0
  ```
- If `/dev/hexapod_servos` doesn't appear, unplug and re-plug the Waveshare USB cable, and verify the jumper is on **Position B**.

### 3. Robot suddenly shuts off completely mid-walk (Pi & Waveshare both go dark)
- Your **KBT 12V 5200mAh** pack's built-in **5A continuous / 10A peak BMS** tripped to protect the battery (usually from a jammed leg or aggressive full-speed turn).
- **How to recover:**
  1. Open the `+12V` WAGO 221-413 lever immediately and make sure no leg is caught or binding.
  2. Wait **10 seconds** (some KBT packs need a quick 1–2 second touch on their 12.6V charger to unlatch protection).
  3. Close the WAGO lever, boot back up, and verify every servo still shows **`60%`** max torque (`~/Documents/pi/run.sh --scan`).
  4. Use **LB** to lower speed (40%–60%) or press **X** for **Wave** gait (keeps 5 feet on the ground for the lowest battery draw!).

### 4. One leg bends the wrong way or stands crooked
- First check that the motor's **tape label ID** matches its slot (`Port 1 Left: FL 1–3, ML 4–6, RL 7–9`; `Port 2 Right: FR 10–12, MR 13–15, RR 16–18`).
- Re-run zero calibration on your laptop and copy the updated file over to the Pi:
  ```bash
  # On your Mac laptop (with Waveshare USB plugged into your Mac):
  uv run hexapod-setup-servos --port /dev/tty.usbmodemXXXX --calibrate --calibration-file pi/calibration.json
  scp pi/calibration.json paul@hexapod.local:~/Documents/pi/
  ```
- If `walk.py` warns that `calibration.json` was not found, make sure the file is saved at `~/Documents/pi/calibration.json` on the Pi.

### 5. Can't connect to `hexapod.local` over SSH
- **First boot takes ~60 seconds:** Give the Pi a full minute before trying `ssh paul@hexapod.local`.
- **Check Wi-Fi band & credentials:** Double-check that your Wi-Fi name, password, and country code in Raspberry Pi Imager had no typos, and that your laptop is on the **same Wi-Fi network** (not a guest network).
- **Use the IP address directly:** Open your router's connected-devices page, find `hexapod` (e.g. `192.168.1.42`), and connect with `ssh paul@192.168.1.42`.
- **Reflashed the SD card and SSH complains about "REMOTE HOST IDENTIFICATION HAS CHANGED"?** Run this on your Mac and try again:
  ```bash
  ssh-keygen -R hexapod.local
  ```
