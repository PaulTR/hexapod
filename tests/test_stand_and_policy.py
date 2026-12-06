"""Verification suite for smooth stand (`pi/stand.py`), proprioceptive RL policy runner
(`pi/policy_runner.py`, `pi/walk.py --policy`), and MuJoCo RL training/export (`hexapod/env.py`, `rl/`).

All core tests run unconditionally without PyTorch or ONNX Runtime installed; the full
PyTorch -> ONNX -> onnxruntime -> OnnxPolicyRunner parity test runs automatically when
`torch` and `onnxruntime` are available (`uv sync --extra rl`) and skips cleanly otherwise.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import pytest
import trimesh

from hexapod.env import DomainRandomizationConfig, HexapodEnv
from hexapod.spec import KINEMATICS, SERVO
from pi import policy_runner as pi_pr
from pi import servo_bus as pi_bus
from pi import stand as pi_stand
from pi import walk as pi_walk
from pi import xbox_controller as pi_xbox
from rl import eval_policy as rl_eval
from rl import export_onnx as rl_export
from rl.vec_env import DummyVecEnv, make_hexapod_env_fn
from tests.test_cad import FROZEN_PRINTABLE_STL_BASELINES, STL_DIR

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
class RecordingVirtualServoBus(pi_bus.VirtualServoBus):
    """VirtualServoBus subclass recording strict call ordering of SYNC_WRITE vs torque."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.event_log: List[Tuple[str, Any]] = []

    def sync_write_positions(self, id_to_ticks: Mapping[int, int]) -> bytes:
        pkt = super().sync_write_positions(id_to_ticks)
        self.event_log.append(("sync_write", dict(self.sync_write_history[-1])))
        return pkt

    def set_torque_all(self, enabled: bool, servo_ids=range(1, 19)) -> None:
        super().set_torque_all(enabled, servo_ids=servo_ids)
        self.event_log.append(("torque", bool(enabled)))


class ScriptedController:
    """Minimal deterministic Xbox controller stub for WalkRuntime policy tests."""

    def __init__(self, connected: bool = True, device_name: str = "Xbox Wireless Controller") -> None:
        self.state = pi_xbox.ControllerState(
            connected=connected,
            device_name=device_name,
            profile="xpad",
        )
        self.quit_requested = False

    def push_event(self, event: str) -> None:
        self.state.events.append(event)

    def set_axes(self, lx: float = 0.0, ly: float = 0.0, rx: float = 0.0, ry: float = 0.0) -> None:
        self.state.lx = lx
        self.state.ly = ly
        self.state.rx = rx
        self.state.ry = ry

    def set_connected(self, connected: bool) -> None:
        self.state.connected = connected
        if not connected:
            self.state.zero_axes()

    def poll(self) -> pi_xbox.ControllerState:
        snap = pi_xbox.ControllerState(
            connected=self.state.connected,
            device_name=self.state.device_name,
            profile=self.state.profile,
            lx=self.state.lx,
            ly=self.state.ly,
            rx=self.state.rx,
            ry=self.state.ry,
            lt=self.state.lt,
            rt=self.state.rt,
            hat_x=self.state.hat_x,
            hat_y=self.state.hat_y,
            events=list(self.state.events),
        )
        self.state.events.clear()
        return snap


def _create_deterministic_policy_json(
    out_path: Path,
    *,
    task: str = "walk",
    history_len: int = 3,
    action_scale: float = 0.45,
    seed: int = 7,
) -> Path:
    """Create a valid non-trivial `.policy.json` with reproducible non-zero MLP weights."""
    rng = np.random.default_rng(seed)
    obs_dim = 57 * history_len
    h1, h2, act_dim = 32, 16, 18

    layers = [
        {
            "weight": rng.normal(0.0, 0.25, size=(h1, obs_dim)).astype(np.float32),
            "bias": rng.normal(0.0, 0.05, size=(h1,)).astype(np.float32),
        },
        {
            "weight": rng.normal(0.0, 0.25, size=(h2, h1)).astype(np.float32),
            "bias": rng.normal(0.0, 0.05, size=(h2,)).astype(np.float32),
        },
        {
            "weight": rng.normal(0.0, 0.30, size=(act_dim, h2)).astype(np.float32),
            "bias": rng.normal(0.0, 0.05, size=(act_dim,)).astype(np.float32),
        },
    ]
    obs_mean = rng.normal(0.0, 0.10, size=(obs_dim,)).astype(np.float32)
    obs_std = rng.uniform(0.5, 1.5, size=(obs_dim,)).astype(np.float32)

    metadata = rl_export.build_policy_metadata(
        task=task,
        obs_mode="proprio",
        history_len=history_len,
        action_scale=action_scale,
        control_dt=0.02,
    )
    fallback_mlp = rl_export.make_fallback_mlp_dict(
        layers=layers,
        obs_mean=obs_mean,
        obs_std=obs_std,
        activation="tanh",
        output_activation="tanh",
        obs_clip=10.0,
    )
    return rl_export.write_policy_json(out_path, metadata, fallback_mlp=fallback_mlp)


# ---------------------------------------------------------------------------
# 1. Smooth Stand Script (Measure-First, Pre-Hold, Monotonic Cubic Ease, CLI)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("pose_name", "expected_deg_triplet"),
    [
        ("stand", (0.0, 20.0, -105.0)),
        ("cal", (0.0, 0.0, -90.0)),
    ],
)
def test_stand_script_measures_first_and_ramps_smoothly(
    pose_name: str,
    expected_deg_triplet: Tuple[float, float, float],
) -> None:
    cal = pi_bus.CalibrationMap.default()
    target_q18 = pi_stand.pose_angles_rad(pose_name)
    expected_q18 = [math.radians(d) for d in expected_deg_triplet] * 6
    assert np.allclose(target_q18, expected_q18, atol=1e-12)

    # Start VirtualServoBus at arbitrary crooked motor positions far from target
    crooked_start = {
        sid: 1400 + ((sid * 137) % 1200)
        for sid in range(1, 19)
    }
    bus = RecordingVirtualServoBus()
    bus.positions = dict(crooked_start)

    logs: List[str] = []
    sleeps: List[float] = []

    with bus:
        res = pi_stand.move_smoothly_to_pose(
            bus=bus,
            calibration=cal,
            target_q18=target_q18,
            duration_s=0.4,
            rate_hz=50.0,
            torque_pct=60,
            acceleration=30,
            sleep_fn=sleeps.append,
            output_fn=logs.append,
        )

    assert res["missing_ids"] == []
    assert res["start_ticks"] == crooked_start
    expected_target_ticks = cal.angles_rad_to_ticks(target_q18)
    assert res["target_ticks"] == expected_target_ticks
    assert res["steps"] == 20
    assert len(sleeps) == 20
    assert bus.torque_pct == 60
    assert bus.acceleration == 30

    # Critical zero-snap invariant: first SYNC_WRITE must equal measured start_ticks
    # and MUST occur strictly BEFORE set_torque_all(True).
    first_sw_idx = next(i for i, (ev, _) in enumerate(bus.event_log) if ev == "sync_write")
    first_tq_on_idx = next(i for i, (ev, val) in enumerate(bus.event_log) if ev == "torque" and val is True)
    assert first_sw_idx < first_tq_on_idx, "SYNC_WRITE of measured positions must precede torque-on!"
    assert bus.event_log[first_sw_idx][1] == crooked_start

    # Verify smooth monotonic interpolation from start_ticks -> target_ticks for every servo
    assert len(bus.sync_write_history) == 1 + res["steps"]
    assert bus.sync_write_history[0] == crooked_start
    assert bus.sync_write_history[-1] == expected_target_ticks
    assert bus.positions == expected_target_ticks

    for sid in range(1, 19):
        traj = [frame[sid] for frame in bus.sync_write_history]
        s0, s1 = crooked_start[sid], expected_target_ticks[sid]
        if s1 >= s0:
            assert all(traj[i] <= traj[i + 1] for i in range(len(traj) - 1)), f"Non-monotonic up on ID {sid}"
        else:
            assert all(traj[i] >= traj[i + 1] for i in range(len(traj) - 1)), f"Non-monotonic down on ID {sid}"

    # Verify CLI --dry-run --release exits 0 cleanly and cuts torque on exit
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "pi" / "stand.py"),
            "--dry-run",
            "--pose",
            pose_name,
            "--duration",
            "0.04",
            "--release",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, f"stand.py CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "Target pose reached." in proc.stdout
    assert "Torque OFF on all 18 servos" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Exact 171-Dim Sim-to-Real Proprioceptive Observation Parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("task", ["walk", "stand"])
def test_proprio_obs_exact_sim_to_real_parity(task: str) -> None:
    history_len = 3
    init_vel_cmd = (0.14, -0.05, 0.25)

    env = HexapodEnv(
        task=task,
        obs_mode="proprio",
        history_len=history_len,
        vel_cmd=init_vel_cmd,
        domain_randomization=False,
    )
    builder = pi_pr.ProprioObsBuilder(
        neutral_q_rad=env.neutral_q.tolist(),
        history_len=history_len,
        control_dt=env.control_dt,
        no_load_speed_rad_s=SERVO.no_load_speed_rad_s,
        task=task,
    )

    try:
        obs_env, info = env.reset(seed=101, options={"vel_cmd": init_vel_cmd})
        obs_pi = np.asarray(builder.reset(info["q_measured"].tolist(), vel_cmd=init_vel_cmd), dtype=np.float32)

        assert obs_env.shape == (171,)
        assert obs_pi.shape == (171,)
        assert np.allclose(obs_env, obs_pi, atol=1e-6), (
            f"Reset obs mismatch ({task}): max_abs_err={np.max(np.abs(obs_env - obs_pi)):.2e}"
        )

        # Feed an identical 5-step 18-joint action trajectory + Xbox velocity commands
        rng = np.random.default_rng(2025)
        vel_schedule = [
            (0.18, 0.00, 0.00),
            (0.12, 0.06, -0.30),
            (-0.10, -0.04, 0.45),
            (0.00, 0.08, 0.15),
            (0.05, -0.02, -0.20),
        ]
        prev_frames: List[np.ndarray] = [obs_env[:57].copy()]

        for step_idx, vcmd in enumerate(vel_schedule):
            action = rng.uniform(-0.8, 0.8, size=18).astype(np.float64)
            env.set_velocity_command(*vcmd)
            obs_env, _, _, _, info = env.step(action)

            obs_pi = np.asarray(
                builder.update(
                    info["q_measured"].tolist(),
                    vel_cmd=vcmd,
                    prev_action=action.tolist(),
                    dt=env.control_dt,
                ),
                dtype=np.float32,
            )

            assert obs_env.shape == (171,)
            assert obs_pi.shape == (171,)
            assert np.allclose(obs_env, obs_pi, atol=1e-6), (
                f"Step {step_idx + 1} ({task}) mismatch: max_abs_err={np.max(np.abs(obs_env - obs_pi)):.2e}"
            )

            # Verify newest-frame-first history stacking order
            assert np.allclose(obs_env[57:114], prev_frames[-1], atol=1e-6)
            if len(prev_frames) >= 2:
                assert np.allclose(obs_env[114:171], prev_frames[-2], atol=1e-6)
            prev_frames.append(obs_env[:57].copy())

            # Verify vel_cmd zeroing on task == "stand"
            if task == "stand":
                assert np.allclose(obs_env[54:57], 0.0, atol=1e-12)
                assert np.allclose(obs_pi[54:57], 0.0, atol=1e-12)
            else:
                assert np.allclose(obs_env[54:57], vcmd, atol=1e-6)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 3. Policy Runner Pure-Python Fallback MLP & Schema Validation
# ---------------------------------------------------------------------------
def test_policy_runner_fallback_and_schema_validation(tmp_path: Path) -> None:
    walk_json = _create_deterministic_policy_json(tmp_path / "walk_test.policy.json", task="walk", seed=11)
    runner = pi_pr.OnnxPolicyRunner(walk_json)
    assert runner.backend == "pure_python_fallback"
    assert runner.backend_short == "py"
    assert runner.obs_dim == 171
    assert runner.frame_dim == 57
    assert runner.action_dim == 18

    # Cross-check pure-Python fallback MLP against NumPy FallbackMLPPolicy
    raw_meta = rl_export.load_policy_json(walk_json)
    np_mlp = rl_export.FallbackMLPPolicy(raw_meta["fallback_mlp"])

    q_init = pi_pr.default_neutral_q_rad()
    obs0 = runner.reset(q_init, vel_cmd=(0.1, -0.02, 0.15))
    act_py = runner.infer_action(obs0)
    act_np = np.clip(np_mlp(np.asarray(obs0, dtype=np.float32)), -1.0, 1.0)
    assert np.allclose(act_py, act_np, atol=1e-5)

    # Verify deterministic clamped 18-DOF joint targets within physical joint limits
    q_low, q_high = pi_pr.default_joint_limits_rad()
    q_meas = [q + 0.04 * math.sin(i + 1) for i, q in enumerate(q_init)]
    q_out_1 = runner.step(q_meas, vel_cmd=(0.15, -0.05, 0.20), dt=0.02)
    assert len(q_out_1) == 18
    for idx in range(18):
        assert q_low[idx] - 1e-12 <= q_out_1[idx] <= q_high[idx] + 1e-12

    # Determinism check: identical reset + step produces identical targets
    runner2 = pi_pr.OnnxPolicyRunner(walk_json)
    runner2.reset(q_init, vel_cmd=(0.1, -0.02, 0.15))
    q_out_2 = runner2.step(q_meas, vel_cmd=(0.15, -0.05, 0.20), dt=0.02)
    assert np.allclose(q_out_1, q_out_2, atol=1e-12)

    # Verify task="stand" forces vel_cmd = [0, 0, 0] regardless of stick input
    stand_json = _create_deterministic_policy_json(tmp_path / "stand_test.policy.json", task="stand", seed=13)
    stand_runner_a = pi_pr.OnnxPolicyRunner(stand_json)
    stand_runner_b = pi_pr.OnnxPolicyRunner(stand_json)
    stand_runner_a.reset(q_init, vel_cmd=(0.0, 0.0, 0.0))
    stand_runner_b.reset(q_init, vel_cmd=(0.25, -0.15, 0.80))
    qa = stand_runner_a.step(q_meas, vel_cmd=(0.0, 0.0, 0.0), dt=0.02)
    qb = stand_runner_b.step(q_meas, vel_cmd=(0.25, -0.15, 0.80), dt=0.02)
    assert np.allclose(qa, qb, atol=1e-12)
    assert stand_runner_b.last_obs is not None
    assert stand_runner_b.last_obs[54:57] == [0.0, 0.0, 0.0]

    # Schema validation guards: invalid obs_mode, frame_dim, joint_order, schema_version, action_dim
    base_meta = json.loads(walk_json.read_text(encoding="utf-8"))
    invalid_cases = [
        ("obs_mode", "full"),
        ("frame_dim", 73),
        ("action_dim", 12),
        ("schema_version", 99),
        ("joint_order", list(reversed(base_meta["joint_order"]))),
    ]
    for field, bad_val in invalid_cases:
        bad_meta = dict(base_meta)
        bad_meta[field] = bad_val
        bad_path = tmp_path / f"bad_{field}.policy.json"
        bad_path.write_text(json.dumps(bad_meta), encoding="utf-8")
        with pytest.raises(ValueError, match=field):
            pi_pr.OnnxPolicyRunner(bad_path)


# ---------------------------------------------------------------------------
# 4. WalkRuntime Policy Mode & Full Safety State Machine
# ---------------------------------------------------------------------------
def test_walk_runtime_policy_mode_and_safety(tmp_path: Path) -> None:
    policy_json = _create_deterministic_policy_json(tmp_path / "walk_rt.policy.json", task="walk", seed=21)
    runner = pi_pr.OnnxPolicyRunner(policy_json)

    bus = RecordingVirtualServoBus(voltage_v=12.2, temp_c=35.0)
    # Start servos slightly crooked to verify zero-snap arming ramp
    crooked = {sid: 1850 + (sid * 23) % 400 for sid in range(1, 19)}
    bus.positions = dict(crooked)
    ctrl = ScriptedController(connected=True)
    cal = pi_bus.CalibrationMap.default()

    logs: List[str] = []
    rt = pi_walk.WalkRuntime(
        bus=bus,
        controller=ctrl,
        calibration=cal,
        torque_pct=60,
        rate_hz=50.0,
        arm_ramp_s=0.20,
        telemetry_poll_interval=1,
        output_fn=logs.append,
        policy=runner,
    )

    dt = 0.02
    rt.initialize_safe_state()
    assert rt.state == pi_walk.STATE_DISARMED
    assert bus.torque_enabled is False

    # Menu -> ARMING smooth ramp to policy.neutral_q_rad
    ctrl.push_event("arm")
    assert rt.step(dt) == pi_walk.STATE_ARMING
    assert bus.torque_enabled is True
    # Pre-hold SYNC_WRITE must happen before torque-on
    first_sw_idx = next(i for i, (ev, _) in enumerate(bus.event_log) if ev == "sync_write")
    first_tq_on_idx = next(i for i, (ev, val) in enumerate(bus.event_log) if ev == "torque" and val is True)
    assert first_sw_idx < first_tq_on_idx
    assert bus.event_log[first_sw_idx][1] == crooked

    # Finish arming ramp -> transitions cleanly to ARMED and resets policy
    for _ in range(12):
        rt.step(dt)
    assert rt.state == pi_walk.STATE_ARMED
    assert "Policy:walk/py" in rt.format_status_line()

    # Drive policy with Xbox sticks at 50 Hz
    ctrl.set_axes(lx=-0.4, ly=-0.8, rx=-0.3)
    sw_before = bus.sync_write_count
    for _ in range(10):
        assert rt.step(dt) == pi_walk.STATE_ARMED
    assert bus.sync_write_count == sw_before + 10
    assert rt.vx_cmd > 0.0
    assert runner.last_obs is not None and len(runner.last_obs) == 171

    # B button instant E-stop cuts torque immediately
    ctrl.push_event("estop")
    assert rt.step(dt) == pi_walk.STATE_DISARMED
    assert bus.torque_enabled is False
    assert rt.vx_cmd == 0.0 and rt.vy_cmd == 0.0 and rt.wz_cmd == 0.0

    # Re-arm and verify controller disconnect zeros velocity cleanly
    ctrl.set_axes(lx=0.0, ly=-0.9, rx=0.5)
    ctrl.push_event("arm")
    for _ in range(15):
        rt.step(dt)
    assert rt.state == pi_walk.STATE_ARMED
    assert rt.vx_cmd > 0.0

    ctrl.set_connected(False)
    assert rt.step(dt) == pi_walk.STATE_ARMED
    assert rt.vx_cmd == 0.0 and rt.vy_cmd == 0.0 and rt.wz_cmd == 0.0
    assert any("Controller disconnected" in msg for msg in logs)

    # Low-voltage auto-cutoff disarms after FAULT_CONSECUTIVE_LIMIT (3) polls
    ctrl.set_connected(True)
    bus.voltage_v = 9.2
    for _ in range(4):
        rt.step(dt)
        if rt.state == pi_walk.STATE_DISARMED:
            break
    assert rt.state == pi_walk.STATE_DISARMED
    assert bus.torque_enabled is False
    assert "LOW BATTERY AUTO-CUTOFF" in rt.last_disarm_reason


# ---------------------------------------------------------------------------
# 5. HexapodEnv Stand Task, Push DR, DummyVecEnv & rl/eval_policy.py Fallback
# ---------------------------------------------------------------------------
def test_hexapod_env_stand_task_and_push_dr(tmp_path: Path) -> None:
    dr_cfg = DomainRandomizationConfig(
        enabled=True,
        push_interval_steps=30,
        push_force_xy_n=4.0,
    )
    env = HexapodEnv(
        task="stand",
        obs_mode="proprio",
        history_len=3,
        domain_randomization=dr_cfg,
    )
    try:
        obs, info = env.reset(seed=42)
        assert obs.shape == (171,)
        assert np.allclose(env.vel_cmd, 0.0)
        assert info["task"] == "stand"
        assert info["obs_mode"] == "proprio"

        # Attempt to set non-zero velocity command -> must stay forced [0, 0, 0]
        env.set_velocity_command(0.20, 0.10, 0.50)
        assert np.allclose(env.vel_cmd, 0.0)

        saw_push_active = False
        max_push_count = 0
        for _ in range(100):
            obs, reward, terminated, truncated, info = env.step(np.zeros(18, dtype=np.float64))
            assert obs.shape == (171,)
            assert np.all(np.isfinite(obs))
            assert math.isfinite(reward)
            assert np.allclose(obs[54:57], 0.0)
            assert "battery_current_a" in info and math.isfinite(info["battery_current_a"])
            assert "bms_continuous_ok" in info
            assert "bms_ok" in info
            assert "peak_torque_nm" in info
            if info["push_active"]:
                saw_push_active = True
                assert np.linalg.norm(info["push_force_xy"]) > 0.0
            max_push_count = max(max_push_count, int(info["push_count"]))
            if terminated or truncated:
                obs, info = env.reset()

        assert saw_push_active, "Expected at least one push disturbance within 100 steps"
        assert max_push_count >= 1
    finally:
        env.close()

    # Verify DummyVecEnv auto-reset & final_info plumbing
    env_fns = [
        make_hexapod_env_fn(
            task="stand",
            obs_mode="proprio",
            history_len=3,
            max_steps=5,
            domain_randomization=False,
        )
        for _ in range(2)
    ]
    with DummyVecEnv(env_fns) as vec_env:
        obs_v, _ = vec_env.reset(seed=7)
        assert obs_v.shape == (2, 171)
        saw_trunc = False
        for _ in range(6):
            obs_v, rews, terms, truncs, infos = vec_env.step(np.zeros((2, 18), dtype=np.float64))
            assert obs_v.shape == (2, 171)
            assert rews.shape == (2,)
            if np.any(truncs):
                saw_trunc = True
                assert "final_observation" in infos[0]
                assert "final_info" in infos[0]
        assert saw_trunc

    # Verify rl/eval_policy.py works end-to-end with a .policy.json fallback policy
    stand_json = _create_deterministic_policy_json(tmp_path / "eval_stand.policy.json", task="stand", seed=99)
    eval_res = rl_eval.evaluate_policy(
        stand_json,
        task="stand",
        episodes=1,
        max_steps=40,
        push=True,
        push_force_xy_n=3.0,
        seed=5,
    )
    assert eval_res["backend"] == "numpy_fallback"
    assert eval_res["task"] == "stand"
    assert eval_res["episodes"] == 1
    assert math.isfinite(eval_res["mean_return"])
    assert eval_res["mean_height_mm"] > 30.0
    assert eval_res["mean_current_a"] > 0.0


# ---------------------------------------------------------------------------
# 6. Zero CAD Drift Guard Across All 8 Printable STLs
# ---------------------------------------------------------------------------
def test_stand_policy_zero_cad_drift() -> None:
    assert len(FROZEN_PRINTABLE_STL_BASELINES) == 8
    for filename, (exp_vol_cm3, exp_extents) in FROZEN_PRINTABLE_STL_BASELINES.items():
        path = STL_DIR / filename
        assert path.exists(), f"Missing frozen printable STL: {path}"
        mesh = trimesh.load(path, force="mesh")
        assert mesh.is_watertight, f"STL not watertight: {filename}"
        vol_cm3 = float(mesh.volume) * 1e-3
        extents = tuple(float(x) for x in mesh.extents)
        assert abs(vol_cm3 - exp_vol_cm3) < 1e-4, (
            f"CAD volume drift in {filename}: got {vol_cm3:.6f} cm³, expected {exp_vol_cm3:.6f} cm³"
        )
        assert np.allclose(extents, exp_extents, atol=1e-4), (
            f"CAD extent drift in {filename}: got {extents}, expected {exp_extents}"
        )


# ---------------------------------------------------------------------------
# 7. Optional Full PyTorch -> ONNX -> onnxruntime -> OnnxPolicyRunner Parity
# ---------------------------------------------------------------------------
def test_pytorch_onnx_export_and_ort_pi_parity(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    from rl.ppo import ActorCritic, ActorExportWrapper, RunningMeanStd

    torch.manual_seed(0)
    obs_dim = 171
    actor_critic = ActorCritic(obs_dim=obs_dim, action_dim=18, hidden_sizes=(64, 32))
    obs_rms = RunningMeanStd(shape=(obs_dim,))
    rng = np.random.default_rng(123)
    obs_rms.update(rng.normal(0.0, 0.5, size=(64, obs_dim)))

    metadata = rl_export.build_policy_metadata(task="stand", history_len=3)
    onnx_out = tmp_path / "stand_ort.onnx"
    summary = rl_export.export_policy(
        actor_critic=actor_critic,
        obs_rms=obs_rms,
        metadata=metadata,
        onnx_path=onnx_out,
        verify=True,
    )
    assert summary["verified_ort"] is True
    assert summary["max_abs_err_ort"] is not None and summary["max_abs_err_ort"] < 1e-5

    ort_runner = pi_pr.OnnxPolicyRunner(onnx_out, force_fallback=False)
    py_runner = pi_pr.OnnxPolicyRunner(onnx_out, force_fallback=True)
    assert ort_runner.backend == "onnxruntime"
    assert py_runner.backend == "pure_python_fallback"

    test_obs = rng.normal(0.0, 1.0, size=(obs_dim,)).astype(np.float32)
    wrapper = ActorExportWrapper(actor_critic, obs_rms.mean, obs_rms.std).eval()
    with torch.no_grad():
        pt_act = wrapper(torch.from_numpy(test_obs[np.newaxis, :])).numpy()[0]
    ort_act = np.asarray(ort_runner.infer_action(test_obs.tolist()), dtype=np.float32)
    py_act = np.asarray(py_runner.infer_action(test_obs.tolist()), dtype=np.float32)

    assert np.allclose(pt_act, ort_act, atol=1e-5)
    assert np.allclose(pt_act, py_act, atol=1e-4)
