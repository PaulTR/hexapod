"""Automated verification suite for MuJoCo physics, analytical IK, gaits, RL env, CLI, and render outputs."""

from __future__ import annotations

import math
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List

import mujoco
import numpy as np
import pytest
from PIL import Image

from hexapod.env import DomainRandomizationConfig, HexapodEnv, quat_wxyz_to_rpy
from hexapod.gait import GaitController, GaitParams
from hexapod.ik import forward_kinematics_body, inverse_kinematics_body, leg_to_body_frame
from hexapod.spec import BATTERY, BUCK, KINEMATICS, LEG_CONFIGS, RPI5, SERVO, estimate_battery_current_a

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "hexapod.xml"
RENDERS_DIR = ROOT / "dist" / "sim_renders"
DEMO_VIDEO_PATH = ROOT / "dist" / "sim_demo.mp4"


@pytest.fixture(scope="module")
def mj_model() -> mujoco.MjModel:
    assert MODEL_PATH.exists(), f"Missing MuJoCo model: {MODEL_PATH}"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    assert len(caught) == 0, f"Unexpected warnings loading {MODEL_PATH}: {[str(w.message) for w in caught]}"
    return model


def _build_sensor_slices(model: mujoco.MjModel) -> Dict[str, slice]:
    out: Dict[str, slice] = {}
    for sid in range(model.nsensor):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, sid)
        adr = int(model.sensor_adr[sid])
        dim = int(model.sensor_dim[sid])
        out[name] = slice(adr, adr + dim)
    return out


def _read_actuator_torques(data: mujoco.MjData, smap: Dict[str, slice]) -> np.ndarray:
    return np.array(
        [
            float(data.sensordata[smap[f"frc_act_{leg.name}_{suf}"]][0])
            for leg in LEG_CONFIGS
            for suf in ("coxa", "femur", "tibia")
        ],
        dtype=np.float64,
    )


def _simulate_gait(
    model: mujoco.MjModel,
    mode: str,
    duration_s: float,
    vx: float | None = None,
    body_height: float | None = None,
    control_dt: float = 0.01,
) -> Dict[str, float]:
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    smap = _build_sensor_slices(model)

    defaults = GaitParams(mode=mode)
    eff_vx = defaults.vx if vx is None else vx
    eff_height = defaults.body_height if body_height is None else body_height

    ctrl = GaitController(GaitParams(mode=mode, vx=eff_vx, body_height=eff_height))
    ctrl.set_mode(mode)  # Ensure mode-specific default frequency is applied
    if mode != "stand":
        ctrl.set_command(vx=eff_vx, body_height=eff_height)

    n_steps = int(round(duration_s / control_dt))
    n_sub = max(1, int(round(control_dt / model.opt.timestep)))

    x0 = float(data.qpos[0])
    y0 = float(data.qpos[1])

    max_roll_deg = 0.0
    max_pitch_deg = 0.0
    peak_torque_nm = 0.0
    steady_peak_torque_nm = 0.0
    currents_a: List[float] = []
    heights_m: List[float] = []

    for step_idx in range(n_steps):
        q_des = ctrl.step(control_dt)
        q_start = data.ctrl.copy()
        for sub in range(1, n_sub + 1):
            alpha = sub / n_sub
            data.ctrl[:] = q_start + alpha * (q_des - q_start)
            mujoco.mj_step(model, data)

        roll, pitch, _ = quat_wxyz_to_rpy(data.qpos[3:7])
        max_roll_deg = max(max_roll_deg, abs(math.degrees(roll)))
        max_pitch_deg = max(max_pitch_deg, abs(math.degrees(pitch)))

        torques = _read_actuator_torques(data, smap)
        step_peak_tau = float(np.max(np.abs(torques)))
        peak_torque_nm = max(peak_torque_nm, step_peak_tau)
        # Steady-state window after initial 0.5 s settling
        if data.time >= 0.5:
            steady_peak_torque_nm = max(steady_peak_torque_nm, step_peak_tau)
            heights_m.append(float(data.qpos[2]))
        currents_a.append(float(estimate_battery_current_a(torques)))

    return {
        "dx_m": float(data.qpos[0]) - x0,
        "dy_m": float(data.qpos[1]) - y0,
        "final_z_m": float(data.qpos[2]),
        "mean_z_m": float(np.mean(heights_m)) if heights_m else float(data.qpos[2]),
        "max_height_err_m": float(np.max(np.abs(np.asarray(heights_m) - eff_height))) if heights_m else 0.0,
        "max_roll_deg": max_roll_deg,
        "max_pitch_deg": max_pitch_deg,
        "peak_torque_nm": peak_torque_nm,
        "steady_peak_torque_nm": steady_peak_torque_nm,
        "mean_current_a": float(np.mean(currents_a)),
        "peak_current_a": float(np.max(currents_a)),
    }


# ---------------------------------------------------------------------------
# 1. Model loading, mass budget & CoM centering
# ---------------------------------------------------------------------------


def test_model_mass_and_centered_com(mj_model: mujoco.MjModel) -> None:
    assert mj_model.nu == 18, f"Expected 18 actuators, found {mj_model.nu}"
    assert mj_model.njnt == 19, f"Expected 1 freejoint + 18 hinge joints, found {mj_model.njnt}"

    # Verify Pi 5 mesh is mounted and stale Pi 3B mesh is absent
    assert mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_MESH, "rpi5") >= 0
    assert mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_MESH, "rpi3b") < 0

    total_mass_kg = float(np.sum(mj_model.body_mass))
    assert 1.9 <= total_mass_kg <= 2.4, f"Unrealistic total model mass: {total_mass_kg:.4f} kg"
    assert 2.10 <= total_mass_kg <= 2.25, f"Expected Pi 5 mass ~2.14-2.25 kg, got {total_mass_kg:.4f} kg"

    # Confirm default current model includes Pi 5 + camera 8.0 W draw via 88% buck
    assert RPI5.total_logic_power_w == pytest.approx(8.0)
    expected_zero_torque_a = 18 * SERVO.idle_current_a + 8.0 / (BATTERY.nominal_voltage_v * BUCK.efficiency)
    assert estimate_battery_current_a(np.zeros(18)) == pytest.approx(expected_zero_torque_a, abs=1e-4)

    data = mujoco.MjData(mj_model)
    mujoco.mj_resetDataKeyframe(mj_model, data, 0)
    mujoco.mj_forward(mj_model, data)

    trunk_pos = data.xpos[1]
    assembled_com = data.subtree_com[1]
    rel_com = assembled_com - trunk_pos

    assert abs(rel_com[0]) < 0.015, f"Assembled CoM X off-center: {rel_com[0] * 1e3:.2f} mm"
    assert abs(rel_com[1]) < 0.010, f"Assembled CoM Y off-center: {rel_com[1] * 1e3:.2f} mm"


# ---------------------------------------------------------------------------
# 2. Analytical IK vs MuJoCo Forward Kinematics (< 0.5 mm across all 6 legs)
# ---------------------------------------------------------------------------


def test_analytical_ik_matches_mujoco_fk(mj_model: mujoco.MjModel) -> None:
    assert KINEMATICS.l_femur_mm == pytest.approx(78.0)
    data = mujoco.MjData(mj_model)
    mujoco.mj_resetDataKeyframe(mj_model, data, 0)
    # Place trunk cleanly at world origin with identity orientation
    data.qpos[0:3] = [0.0, 0.0, 0.25]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]

    # Grid of reachable targets in leg hip frame (m)
    r_grid = (0.105, 0.125, 0.145)
    y_grid = (-0.035, 0.0, 0.035)
    z_grid = (-0.105, -0.085, -0.065)

    max_err_mm = 0.0
    for leg_idx, leg in enumerate(LEG_CONFIGS):
        site_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, f"foot_{leg.name}")
        assert site_id >= 0, f"Missing foot site: foot_{leg.name}"

        for r in r_grid:
            for ly in y_grid:
                for lz in z_grid:
                    target_body = leg_to_body_frame(leg, (r, ly, lz))
                    qc, qf, qt = inverse_kinematics_body(leg, target_body, clamp=False)

                    # Verify analytical FK matches target
                    fk_body = forward_kinematics_body(leg, (qc, qf, qt))
                    assert np.linalg.norm(fk_body - target_body) * 1e3 < 1e-4

                    # Verify MuJoCo FK (site_xpos - trunk_pos) matches analytical IK
                    data.qpos[7 + 3 * leg_idx : 7 + 3 * leg_idx + 3] = [qc, qf, qt]
                    mujoco.mj_kinematics(mj_model, data)
                    mj_foot_body = data.site_xpos[site_id] - data.xpos[1]
                    err_mm = float(np.linalg.norm(mj_foot_body - target_body) * 1e3)
                    max_err_mm = max(max_err_mm, err_mm)

    assert max_err_mm < 0.5, f"IK vs MuJoCo FK max error {max_err_mm:.4f} mm exceeds 0.5 mm"


# ---------------------------------------------------------------------------
# 3. Standing stability test (3 seconds)
# ---------------------------------------------------------------------------


def test_standing_stability_3s(mj_model: mujoco.MjModel) -> None:
    stats = _simulate_gait(mj_model, mode="stand", duration_s=3.0, vx=0.0)

    assert stats["max_roll_deg"] < 5.0, f"Standing roll too large: {stats['max_roll_deg']:.2f} deg"
    assert stats["max_pitch_deg"] < 5.0, f"Standing pitch too large: {stats['max_pitch_deg']:.2f} deg"
    assert stats["max_height_err_m"] < 0.010, (
        f"Standing height deviated by {stats['max_height_err_m'] * 1e3:.2f} mm (> 10 mm)"
    )

    max_allowed_static_torque = 0.35 * SERVO.stall_torque_nm
    assert stats["steady_peak_torque_nm"] < max_allowed_static_torque, (
        f"Static holding torque {stats['steady_peak_torque_nm']:.3f} N*m exceeds 35% stall "
        f"({max_allowed_static_torque:.3f} N*m)"
    )


# ---------------------------------------------------------------------------
# 4. Tripod walking test (5 seconds) & KBT BMS current envelope (with Pi 5 8.0 W)
# ---------------------------------------------------------------------------


def test_tripod_walking_5s_and_bms_envelope(mj_model: mujoco.MjModel) -> None:
    # Uses tuned GaitParams() defaults from hexapod/gait.py (with Pi 5 8.0 W draw included)
    stats = _simulate_gait(mj_model, mode="tripod", duration_s=5.0)

    assert stats["dx_m"] > 0.35, f"Tripod forward displacement too low: {stats['dx_m']:.3f} m (need > 0.35 m)"
    assert stats["max_roll_deg"] < 12.0, f"Tripod max roll too high: {stats['max_roll_deg']:.2f} deg"
    assert stats["max_pitch_deg"] < 12.0, f"Tripod max pitch too high: {stats['max_pitch_deg']:.2f} deg"

    configured_limit = float(np.max(np.abs(mj_model.actuator_forcerange)))
    assert stats["peak_torque_nm"] <= configured_limit + 1e-3, (
        f"Tripod peak torque {stats['peak_torque_nm']:.3f} N*m exceeded limit {configured_limit:.3f} N*m"
    )
    assert stats["mean_current_a"] <= 5.0, (
        f"Tripod mean 12V current {stats['mean_current_a']:.2f} A exceeds KBT 5.0 A continuous BMS limit (Pi 5 8.0W)"
    )
    assert stats["peak_current_a"] < 9.5, (
        f"Tripod peak 12V current {stats['peak_current_a']:.2f} A approaches KBT 10.0 A peak BMS cutoff (Pi 5 8.0W)"
    )


# ---------------------------------------------------------------------------
# 5. Wave walking test (5 seconds)
# ---------------------------------------------------------------------------


def test_wave_walking_5s(mj_model: mujoco.MjModel) -> None:
    stats = _simulate_gait(mj_model, mode="wave", duration_s=5.0, vx=0.08)

    assert stats["dx_m"] > 0.15, f"Wave forward displacement too low: {stats['dx_m']:.3f} m (need > 0.15 m)"
    assert stats["max_roll_deg"] < 10.0, f"Wave max roll too high: {stats['max_roll_deg']:.2f} deg"
    assert stats["max_pitch_deg"] < 10.0, f"Wave max pitch too high: {stats['max_pitch_deg']:.2f} deg"
    assert stats["mean_current_a"] <= 5.0, (
        f"Wave mean 12V current {stats['mean_current_a']:.2f} A exceeds KBT 5.0 A continuous BMS limit (Pi 5 8.0W)"
    )


# ---------------------------------------------------------------------------
# 6. RL Environment (HexapodEnv): finiteness, throughput & front_cam render
# ---------------------------------------------------------------------------


def test_rl_env_steps_throughput_and_front_camera() -> None:
    env = HexapodEnv(
        model_path=MODEL_PATH,
        domain_randomization=DomainRandomizationConfig(enabled=True),
    )
    try:
        obs, info = env.reset(seed=42)
        assert obs.shape == (env.obs_dim,)
        assert np.all(np.isfinite(obs)), "Non-finite initial observation"

        rng = np.random.default_rng(123)
        t0 = time.perf_counter()
        n_steps = 200
        for _ in range(n_steps):
            action = rng.uniform(-0.25, 0.25, size=env.action_dim)
            obs, reward, terminated, truncated, info = env.step(action)
            assert obs.shape == (env.obs_dim,)
            assert np.all(np.isfinite(obs)), "NaN/Inf in observation during step"
            assert math.isfinite(reward), f"Non-finite reward: {reward}"
            if terminated or truncated:
                obs, info = env.reset(seed=99)
        elapsed = time.perf_counter() - t0
        steps_per_sec = n_steps / max(elapsed, 1e-9)
        assert steps_per_sec > 400.0, f"HexapodEnv throughput too slow: {steps_per_sec:.1f} steps/s"

        # Render front 120 deg DFOV nose camera and confirm valid non-blank RGB image
        rgb = env.render_front_camera(width=320, height=180)
        assert rgb.shape == (180, 320, 3)
        assert rgb.dtype == np.uint8
        assert float(rgb.std()) > 5.0, f"front_cam render appears blank/uniform (std={rgb.std():.2f})"
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 7. CLI smoke test (`hexapod-sim --headless`) & rendered media assets
# ---------------------------------------------------------------------------


def test_cli_hexapod_sim_headless_smoke() -> None:
    result = subprocess.run(
        ["uv", "run", "hexapod-sim", "--headless", "--gait", "tripod", "--duration", "2"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, f"hexapod-sim CLI failed:\nstdout={result.stdout}\nstderr={result.stderr}"
    combined = result.stdout + result.stderr
    assert "tripod" in combined.lower() or "current" in combined.lower() or "torque" in combined.lower()


def test_rendered_sim_assets_exist() -> None:
    expected_pngs = (
        "standing_iso.png",
        "standing_side.png",
        "tripod_stride_iso.png",
        "tripod_stride_top.png",
        "front_cam_pov.png",
    )
    for name in expected_pngs:
        p = RENDERS_DIR / name
        assert p.exists(), f"Missing simulation render: {p}"
        img = np.asarray(Image.open(p))
        assert img.ndim == 3 and img.shape[0] >= 360 and img.shape[1] >= 640
        assert float(img.std()) > 5.0, f"Rendered PNG appears blank: {p}"

    assert DEMO_VIDEO_PATH.exists(), f"Missing demo video: {DEMO_VIDEO_PATH}"
    assert DEMO_VIDEO_PATH.stat().st_size > 50_000, f"Demo video looks too small: {DEMO_VIDEO_PATH.stat().st_size} bytes"
