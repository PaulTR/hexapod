# Hexapod RL Training & Raspberry Pi 5 Deployment Guide

Train reinforcement learning (RL) policies in **MuJoCo** on a Linux workstation (CPU or NVIDIA CUDA GPU), export them to **ONNX** (`<model>.onnx` + `<model>.policy.json`), evaluate them in simulation with MP4 video rendering, and deploy them at **50 Hz** on your **Raspberry Pi 5** with an **Xbox Series X** controller.

---

## 1. Clone & Install on Linux

Install [`uv`](https://docs.astral.sh/uv/) if you do not already have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone the repository and install all simulation + RL dependencies (`torch`, `onnx`, `onnxruntime`, `onnxscript`):

```bash
git clone <your-repo-url> test-real-robot
cd test-real-robot
uv sync --extra rl
```

### CPU vs. NVIDIA CUDA GPU Notes

- **CPU-only Linux (multi-core desktop/server)**: Works immediately out of the box with `uv sync --extra rl`. Parallel MuJoCo physics (`--num-envs 8` or higher) scales across CPU cores and trains a solid `stand` policy (500k steps) in a few minutes.
- **NVIDIA CUDA GPU**: PyTorch wheels on Linux x86_64 ship with CUDA support by default, and `hexapod-train --device auto` automatically selects `cuda` when an NVIDIA GPU is detected (use `--device cpu` to force CPU). MuJoCo rollouts run in parallel on CPU cores while PPO network updates run on GPU.

Verify your install:

```bash
uv run hexapod-train --help
uv run hexapod-eval --help
```

---

## 2. Supported RL Tasks (Hardware-Verified for 12V STS3215)

All 5 tasks share the exact same **57 × 3 proprioceptive observation contract** (no IMU required) and stay inside the **KBT 12V 5A continuous / 10A peak BMS** and **60% RAM torque cap (`1.764 N·m`)** envelope:

| Task | Behavior | Neutral Stance Exported in `.policy.json` | Recommended Steps |
| :--- | :--- | :--- | :---: |
| `stand` | Active standing balance & `4.0 N` horizontal push recovery | Standard 6-leg (`0°, +20°, -105°`, `z ≈ 84 mm`) | `500,000` |
| `rough_walk` | Climb over books, rugs, and `10–32 mm` uneven obstacles (auto terrain curriculum `0.0 → 1.0`) | Standard 6-leg (`0°, +20°, -105°`, `z ≈ 84 mm`) | `2,500,000` |
| `crab_walk` | Walk on the back 4 legs (`ML, MR, RL, RR`) with both front legs (`FL, FR`) raised forward like crab claws | 4-leg crab stance (`FL/FR: ∓18°, +52°, -55°`; `>50 mm` CoM margin) | `2,000,000` |
| `crawl` | Low-profile omnidirectional crouch ducking under `132 mm` clearances (auto ceiling curriculum `158 → 132 mm`) | Wide crouch (`0°, +32°, -105°`, `z ≈ 58 mm`, `+11 mm` hatch clearance) | `2,000,000` |
| `walk` | Omnidirectional flat-floor walking baseline | Standard 6-leg (`0°, +20°, -105°`, `z ≈ 84 mm`) | `2,000,000` |

> **Why no jumping task?**
> Jumping is not physically viable on this robot's 12V **Feetech STS3215 (1:345)** serial bus servos. At **2.12 kg** total mass (`~20.8 N`), the `1:345` gear train tops out at `4.70 rad/s` (`~45 RPM`) no-load — too slow at the foot tips to generate liftoff velocity — and is non-backdrivable, so landing shock risks stripping spur gears. Moreover, commanding all 18 servos at peak launch torque simultaneously would pull `> 18 A`, immediately tripping the KBT 12V pack's **10 A peak BMS cutoff**. The 4 showcase tasks above (`stand`, `rough_walk`, `crab_walk`, `crawl`) plus flat `walk` are tuned specifically to what real 12V STS3215 hardware executes reliably.

---

## 3. Train Policies (Parallel PPO)

Domain randomization (mass, foot friction, motor strength, encoder noise, 0–1 step latency, velocity command resampling, and horizontal trunk push impulses) is **enabled by default** with task-specific presets. For `rough_walk` and `crawl`, omitting `--terrain-level` enables a **smooth curriculum from `0.0 → 1.0`** over the first **60%** of `--total-steps`.

### 1. Standing & Push Recovery (`stand`)

```bash
uv run hexapod-train \
  --task stand \
  --total-steps 500000 \
  --export models/policies/stand_policy.onnx
```

### 2. Rough-Terrain Book Climbing (`rough_walk`)

```bash
uv run hexapod-train \
  --task rough_walk \
  --total-steps 2500000 \
  --export models/policies/rough_walk_policy.onnx
```

### 3. 4-Leg Crab Walk with Front Claws (`crab_walk`)

```bash
uv run hexapod-train \
  --task crab_walk \
  --total-steps 2000000 \
  --export models/policies/crab_walk_policy.onnx
```

### 4. Low-Profile Crawl Under Clearances (`crawl`)

```bash
uv run hexapod-train \
  --task crawl \
  --total-steps 2000000 \
  --export models/policies/crawl_policy.onnx
```

### 5. Flat-Floor Omnidirectional Walking (`walk`)

```bash
uv run hexapod-train \
  --task walk \
  --total-steps 2000000 \
  --export models/policies/walk_policy.onnx
```

### Useful Training Options

| Flag | Default | Purpose |
| :--- | :--- | :--- |
| `--task` | `stand` | Task: `stand`, `walk`, `rough_walk`, `crab_walk`, or `crawl` |
| `--num-envs` | `min(8, cpu_count)` | Number of parallel MuJoCo environments (`SubprocVecEnv`) |
| `--terrain-level` | `None` (curriculum) | Fixed difficulty `[0.0, 1.0]` for `rough_walk`/`crawl`; omit for auto `0.0 → 1.0` curriculum over first 60% of steps |
| `--device` | `auto` | Compute device: `auto`, `cpu`, or `cuda` |
| `--run-dir` | `runs/<task>` | Directory for `checkpoint_best.pt` and `checkpoint_latest.pt` |
| `--resume` | `None` | Resume training from a saved `.pt` checkpoint |
| `--history-len` | `3` | Proprioceptive observation history frames (`57 * H` dims) |
| `--no-dr` | off | Disable domain randomization (for quick debugging only) |

> **Safe Ctrl+C & Re-exporting**: Pressing `Ctrl+C` cleanly saves `checkpoint_latest.pt` and exports both `<export>.onnx` and `<export>.policy.json`. You can also re-export any saved checkpoint later:
>
> ```bash
> uv run hexapod-export-onnx \
>   --checkpoint runs/rough_walk/checkpoint_best.pt \
>   --output models/policies/rough_walk_policy.onnx
> ```

Both files are generated side-by-side:
- `models/policies/<task>_policy.onnx` — opset-17 ONNX actor with observation normalization and `tanh` action bounds baked into the graph.
- `models/policies/<task>_policy.policy.json` — schema metadata (`task`, `obs_mode`, `frame_dim`, `history_len`, task-specific `neutral_q_rad`, `joint_order`, `action_scale`) **plus** compact `fallback_mlp` weights so the Pi 5 can run the policy even if `onnxruntime` is not installed.

---

## 4. Evaluate in MuJoCo Before Deploying

Run deterministic MuJoCo evaluation episodes and render MP4 videos to inspect stance stability, obstacle climbing, crab-claw clearance, ceiling clearance, tilt, torque, and KBT 12V BMS current before touching real hardware:

```bash
# 1. Stand + stress-test under 4.0 N horizontal trunk pushes
uv run hexapod-eval \
  --policy models/policies/stand_policy.onnx \
  --task stand \
  --push --push-force 4.0 \
  --video runs/stand_policy_eval.mp4

# 2. Rough walk climbing full-height (10–32 mm) randomized books
uv run hexapod-eval \
  --policy models/policies/rough_walk_policy.onnx \
  --task rough_walk \
  --terrain-level 1.0 \
  --vel-cmd 0.14 0.0 0.0 \
  --video runs/rough_walk_eval.mp4

# 3. Crab walk on back 4 legs (verifies 0 claw ground contacts)
uv run hexapod-eval \
  --policy models/policies/crab_walk_policy.onnx \
  --task crab_walk \
  --vel-cmd 0.09 0.0 0.0 \
  --video runs/crab_walk_eval.mp4

# 4. Low-profile crawl ducking under 132 mm clearance beams (verifies 0 ceiling contacts)
uv run hexapod-eval \
  --policy models/policies/crawl_policy.onnx \
  --task crawl \
  --terrain-level 1.0 \
  --vel-cmd 0.09 0.0 0.0 \
  --video runs/crawl_eval.mp4

# 5. Flat-floor walk with forward + yaw velocity command
uv run hexapod-eval \
  --policy models/policies/walk_policy.onnx \
  --task walk \
  --vel-cmd 0.16 0.0 0.20 \
  --video runs/walk_policy_eval.mp4
```

`hexapod-eval` uses `onnxruntime` automatically when installed, and seamlessly falls back to pure-NumPy `.policy.json` inference otherwise.

---

## 5. Deploy & Run on Raspberry Pi 5

### Copy the Exported Policy Pair to Your Pi 5

Always copy **both** the `.onnx` file and its companion `.policy.json` file (replace `<user>` with your Pi username, e.g. `pi` or `paul`):

```bash
ssh <user>@hexapod.local "mkdir -p ~/Documents/pi/policies"
scp models/policies/*_policy.* <user>@hexapod.local:~/Documents/pi/policies/
```

*(If you ran `bash ~/Documents/pi/setup_pi.sh`, `onnxruntime` is installed automatically into `~/Documents/pi/.venv`. Even without `onnxruntime`, `pi/policy_runner.py` runs the embedded pure-Python MLP fallback cleanly at 50 Hz.)*

### Run Any Trained Policy with Your Xbox Series X Controller

SSH into the Pi 5 (or open a terminal on it) and launch `run.sh` with `--policy`:

```bash
cd ~/Documents/pi

# Stand & push recovery
./run.sh --policy policies/stand_policy.onnx

# Rough-terrain walking (books / uneven carpet)
./run.sh --policy policies/rough_walk_policy.onnx

# 4-leg crab walk (automatically arms smoothly into raised-claw neutral stance!)
./run.sh --policy policies/crab_walk_policy.onnx

# Low-profile crawl (automatically arms smoothly into ~58 mm crouch neutral stance!)
./run.sh --policy policies/crawl_policy.onnx

# Flat-floor walking
./run.sh --policy policies/walk_policy.onnx
```

Every built-in hardware safety feature stays **100% active** in policy mode:
- Starts **`DISARMED`** (torque OFF).
- Press **Menu (`≡`)** to arm: reads all 18 encoders first, writes measured positions before enabling torque (zero snap), smoothly ramps over `1.0 s` into the policy's exported `neutral_q_rad` (standard 6-leg stand for `stand`/`walk`/`rough_walk`, raised-claw 4-leg stance for `crab_walk`, or low-profile crouch for `crawl`), then resets the proprioceptive history buffer and activates 50 Hz policy inference.
- **Left Stick / Right Stick**: Sends live `(vx, vy, wz)` velocity commands to `walk`, `rough_walk`, `crab_walk`, and `crawl` policies (automatically forced to `[0, 0, 0]` only for `stand` policies).
- **Press `B` at any time**: Instant **Emergency Stop** — cuts torque on all 18 servos immediately.
- **Controller disconnect**: Zeros velocity commands cleanly and holds calm stance.
- **BMS & thermal protection**: 60% RAM torque cap + round-robin low-voltage (`< 9.8 V`) and over-temperature (`> 70 °C`) auto-cutoff.

### Smoothly Stand Up Anytime with `./stand.sh`

Whenever your hexapod is powered off/limp in an arbitrary crooked pose on the bench or floor and you simply want to bring it smoothly into its default standing posture (`0°, +20°, -105°`) without starting the full walking controller:

```bash
cd ~/Documents/pi
./stand.sh                      # Reads all 18 encoders first, smoothly eases to stand over 3.0 s, holds until Enter/Ctrl+C
./stand.sh --duration 5.0       # Extra-gentle 5.0 s stand
./stand.sh --pose cal           # Smoothly move to flat-bench calibration pose (0°, 0°, -90°)
./stand.sh --release            # Automatically disable torque once the target pose is reached
```

`stand.py` always measures all 18 STS3215 magnetic encoders first, prints a per-motor `Current / Target / Delta` table, writes measured start ticks to `Goal_Position` **before** enabling torque (zero initial jerk), cubic-eases (`3t² - 2t³`) at 50 Hz with extra-gentle `acceleration = 30`, and disables torque cleanly on exit (`finally`).

---

## 6. How 57 × 3 Proprioceptive History Works (No IMU Required)

The stock hexapod hardware has **18 STS3215 magnetic encoders** (12-bit, 0–4095 ticks) and **no IMU**, so both `HexapodEnv(obs_mode="proprio")` and `pi/policy_runner.py` share an exact, hardware-matched **57-dimensional proprioceptive frame** stacked over `history_len = 3` timesteps (**171 dimensions total**, ordered **newest frame first**: `[frame_t, frame_{t-1}, frame_{t-2}]`):

| Slice | Dim | Quantity | Formula (Identical in Sim & on Pi 5) |
| :--- | :---: | :--- | :--- |
| `[0:18]` | 18 | Relative joint angles (`q_rel`) | `q_measured_rad - neutral_q_rad` (task-specific neutral from `.policy.json`, order: `FL, ML, RL, FR, MR, RR` × `coxa, femur, tibia`) |
| `[18:36]` | 18 | Finite-difference velocity (`dq_norm`) | `clamp((q_t - q_{t-1}) / dt / 4.70, -2.0, 2.0)` (`0.0` on reset) |
| `[36:54]` | 18 | Previous policy action (`prev_action`) | Last clamped action in `[-1, 1]` (`0.0` on reset) |
| `[54:57]` | 3 | Velocity command (`vel_cmd`) | `[vx_m_s, vy_m_s, wz_rad_s]` (forced to `[0, 0, 0]` only when `task == "stand"`) |

Stacking 3 consecutive 50 Hz frames lets the MLP infer joint accelerations, load deflection under gravity, foot contact resistance against books/obstacles, and external push disturbances purely from encoder history.

### Future-Proofing for an Optional I2C IMU

Every exported `.policy.json` records `"schema_version": 1`, `"obs_mode": "proprio"`, and `"frame_dim": 57`, and `pi/policy_runner.py` validates these fields strictly on load. If you later wire an I2C IMU (e.g., BNO085 or MPU6050) to the Raspberry Pi 5 GPIO header, you can add a new mode (such as `"obs_mode": "proprio_imu"`) cleanly without breaking existing proprioceptive policies.
