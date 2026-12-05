# Hexapod RL Training & Raspberry Pi 5 Deployment Guide

Train a reinforcement learning (RL) standing or walking policy in **MuJoCo** on a Linux workstation (CPU or NVIDIA CUDA GPU), export it to **ONNX** (`<model>.onnx` + `<model>.policy.json`), evaluate it in simulation, and run it at **50 Hz** on your **Raspberry Pi 5** with an **Xbox Series X** controller.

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

## 2. Train Standing & Walking Policies (Parallel PPO)

Domain randomization (mass, foot friction, motor strength, encoder noise, 0–1 step latency, and horizontal trunk push impulses) is **enabled by default** so trained policies transfer cleanly to real STS3215 hardware inside the **KBT 12V 5A continuous / 10A peak BMS** current envelope.

### Train a Standing & Push-Recovery Policy (`stand`)

```bash
uv run hexapod-train \
  --task stand \
  --total-steps 500000 \
  --export models/policies/stand_policy.onnx
```

### Train an Omnidirectional Walking Policy (`walk`)

```bash
uv run hexapod-train \
  --task walk \
  --total-steps 2000000 \
  --export models/policies/walk_policy.onnx
```

### Useful Training Options

| Flag | Default | Purpose |
| :--- | :--- | :--- |
| `--num-envs` | `min(8, cpu_count)` | Number of parallel MuJoCo environments (`SubprocVecEnv`) |
| `--device` | `auto` | Compute device: `auto`, `cpu`, or `cuda` |
| `--run-dir` | `runs/<task>` | Directory for `checkpoint_best.pt` and `checkpoint_latest.pt` |
| `--resume` | `None` | Resume training from a saved `.pt` checkpoint |
| `--history-len` | `3` | Proprioceptive observation history frames (`57 * H` dims) |
| `--no-dr` | off | Disable domain randomization (for quick debugging only) |

> **Safe Ctrl+C & Re-exporting**: Pressing `Ctrl+C` cleanly saves `checkpoint_latest.pt` and exports both `<export>.onnx` and `<export>.policy.json`. You can also re-export any saved checkpoint later:
>
> ```bash
> uv run hexapod-export-onnx \
>   --checkpoint runs/stand/checkpoint_best.pt \
>   --output models/policies/stand_policy.onnx
> ```

Both files are generated side-by-side:
- `models/policies/stand_policy.onnx` — opset-17 ONNX actor with observation normalization and `tanh` action bounds baked into the graph.
- `models/policies/stand_policy.policy.json` — schema metadata (`obs_mode`, `frame_dim`, `history_len`, `neutral_q_rad`, `joint_order`, `action_scale`) **plus** compact `fallback_mlp` weights so the Pi 5 can run the policy even if `onnxruntime` is not installed.

---

## 3. Evaluate in MuJoCo Before Deploying

Run deterministic MuJoCo evaluation episodes and render an MP4 video to inspect stance stability, tilt, torque, and KBT 12V BMS current before touching real hardware:

```bash
# Evaluate standing policy + save MP4 video
uv run hexapod-eval \
  --policy models/policies/stand_policy.onnx \
  --task stand \
  --video dist/sim_renders/stand_policy_eval.mp4

# Stress-test standing policy under 4.0 N horizontal trunk pushes
uv run hexapod-eval \
  --policy models/policies/stand_policy.onnx \
  --task stand \
  --push --push-force 4.0 \
  --episodes 5

# Evaluate walking policy with a forward + yaw velocity command
uv run hexapod-eval \
  --policy models/policies/walk_policy.onnx \
  --task walk \
  --vel-cmd 0.16 0.0 0.20 \
  --video dist/sim_renders/walk_policy_eval.mp4
```

`hexapod-eval` uses `onnxruntime` automatically when installed, and seamlessly falls back to pure-NumPy `.policy.json` inference otherwise.

---

## 4. Deploy & Run on Raspberry Pi 5

### Copy the Exported Policy Pair to Your Pi 5

Always copy **both** the `.onnx` file and its companion `.policy.json` file (replace `<user>` with your Pi username, e.g. `pi` or `paul`):

```bash
ssh <user>@hexapod.local "mkdir -p ~/Documents/pi/policies"
scp models/policies/stand_policy.* <user>@hexapod.local:~/Documents/pi/policies/
```

*(If you ran `bash ~/Documents/pi/setup_pi.sh`, `onnxruntime` is installed automatically into `~/Documents/pi/.venv`. Even without `onnxruntime`, `pi/policy_runner.py` runs the embedded pure-Python MLP fallback cleanly at 50 Hz.)*

### Run the RL Policy with Your Xbox Series X Controller

SSH into the Pi 5 (or open a terminal on it) and launch `run.sh` with `--policy`:

```bash
cd ~/Documents/pi
./run.sh --policy policies/stand_policy.onnx
```

Every built-in hardware safety feature stays **100% active** in policy mode:
- Starts **`DISARMED`** (torque OFF).
- Press **Menu (`≡`)** to arm: reads all 18 encoders first, writes measured positions before enabling torque (zero snap), smoothly ramps to the policy's neutral stance over `1.0 s`, then resets the proprioceptive history buffer and activates 50 Hz policy inference.
- **Left Stick / Right Stick**: Sends `(vx, vy, wz)` velocity commands to `walk` policies (automatically forced to `[0, 0, 0]` for `stand` policies).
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

## 5. How 57 × 3 Proprioceptive History Works (No IMU Required)

The stock hexapod hardware has **18 STS3215 magnetic encoders** (12-bit, 0–4095 ticks) and **no IMU**, so both `HexapodEnv(obs_mode="proprio")` and `pi/policy_runner.py` share an exact, hardware-matched **57-dimensional proprioceptive frame** stacked over `history_len = 3` timesteps (**171 dimensions total**, ordered **newest frame first**: `[frame_t, frame_{t-1}, frame_{t-2}]`):

| Slice | Dim | Quantity | Formula (Identical in Sim & on Pi 5) |
| :--- | :---: | :--- | :--- |
| `[0:18]` | 18 | Relative joint angles (`q_rel`) | `q_measured_rad - neutral_q_rad` (order: `FL, ML, RL, FR, MR, RR` × `coxa, femur, tibia`) |
| `[18:36]` | 18 | Finite-difference velocity (`dq_norm`) | `clamp((q_t - q_{t-1}) / dt / 4.70, -2.0, 2.0)` (`0.0` on reset) |
| `[36:54]` | 18 | Previous policy action (`prev_action`) | Last clamped action in `[-1, 1]` (`0.0` on reset) |
| `[54:57]` | 3 | Velocity command (`vel_cmd`) | `[vx_m_s, vy_m_s, wz_rad_s]` (forced to `[0, 0, 0]` when `task == "stand"`) |

Stacking 3 consecutive 50 Hz frames lets the MLP infer joint accelerations, load deflection under gravity, and external push disturbances purely from encoder history.

### Future-Proofing for an Optional I2C IMU

Every exported `.policy.json` records `"schema_version": 1`, `"obs_mode": "proprio"`, and `"frame_dim": 57`, and `pi/policy_runner.py` validates these fields strictly on load. If you later wire an I2C IMU (e.g., BNO085 or MPU6050) to the Raspberry Pi 5 GPIO header, you can add a new mode (such as `"obs_mode": "proprio_imu"`) cleanly without breaking existing proprioceptive policies.
