"""Automated MuJoCo physics, analytical IK, 24-DOF gait, friction, and BMS verification suite.

Verifies:
1. `models/crab.xml` loads with 0 warnings, 24 hinge joints + 1 freejoint, 24 actuators,
   valid positive masses/inertias, and assembled CoM strictly inside the 6-leg support polygon.
2. Exact analytical IK vs MuJoCo FK (< 0.5 mm) across all 6 walking legs (`foot_FL..foot_RR`).
3. Standing stability on hardwood (`mu=0.35`) and carpet (`mu=1.0`).
4. `tripod` walking — **forward**, **REVERSE** (`dx < -0.20 m` in 6 s, zero stumbling),
   **sideways strafe**, and **Left/Right turning** — on BOTH hardwood (`mu=0.35`) and
   carpet (`mu=1.0`) while front claws (`CL/CR`) are held out front and actively pinching/opening.
5. Total 12V BMS current stays `< 5.0 A` continuous mean and `< 10.0 A` peak across all gaits.
6. `ripple` / `wave` locomotion and `crab-sim --headless` CLI smoke test.
"""

from __future__ import annotations

import math
import subprocess
import warnings
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import mujoco
import numpy as np
import pytest

from crab_bot.gait import GaitController, GaitParams
from crab_bot.ik import (
    forward_kinematics_body,
    inverse_kinematics_body,
    leg_to_body_frame,
    quat_wxyz_to_rpy,
)
from crab_bot.spec import (
    BATTERY,
    BUCK,
    CLAW_NAMES,
    KINEMATICS,
    LIMB_CONFIGS,
    NUM_SERVOS,
    RPI5,
    SERVO,
    WALK_LEG_CONFIGS,
    estimate_battery_current_a,
)

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "crab.xml"


def _load_model(floor_mu: float | None = None) -> mujoco.MjModel:
    assert MODEL_PATH.exists(), f"Missing MuJoCo model: {MODEL_PATH}"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    assert len(caught) == 0, f"Unexpected warnings loading {MODEL_PATH}: {[str(w.message) for w in caught]}"

    if floor_mu is not None:
        floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        assert floor_id >= 0, "Missing 'floor' geom in models/crab.xml"
        # Give floor priority=1 so contact friction is governed deterministically by the floor surface mu
        model.geom_priority[floor_id] = 1
        model.geom_friction[floor_id, 0] = float(floor_mu)
    return model


@pytest.fixture(scope="module")
def mj_model() -> mujoco.MjModel:
    return _load_model()


def _build_sensor_slices(model: mujoco.MjModel) -> Dict[str, slice]:
    out: Dict[str, slice] = {}
    for sid in range(model.nsensor):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, sid)
        adr = int(model.sensor_adr[sid])
        dim = int(model.sensor_dim[sid])
        out[name] = slice(adr, adr + dim)
    return out


def _read_actuator_torques(model: mujoco.MjModel, data: mujoco.MjData, smap: Dict[str, slice]) -> np.ndarray:
    torques: List[float] = []
    for limb in LIMB_CONFIGS:
        for suf in ("coxa", "femur", "tibia"):
            key = f"frc_act_{limb.name}_{suf}"
            if key in smap:
                torques.append(float(data.sensordata[smap[key]][0]))
            else:
                act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{limb.name}_{suf}")
                assert act_id >= 0, f"Missing actuator for {limb.name}_{suf}"
                torques.append(float(data.actuator_force[act_id]))
    return np.array(torques, dtype=np.float64)


def _point_in_convex_polygon_margin(pt_xy: Tuple[float, float], poly_xy: Sequence[Tuple[float, float]]) -> float:
    """Return signed minimum distance from pt_xy to CCW convex hull boundary (>0 means strictly inside)."""
    pts = np.asarray(poly_xy, dtype=np.float64)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)]
    px, py = float(pt_xy[0]), float(pt_xy[1])
    min_signed_dist = float("inf")
    n = len(ordered)
    for i in range(n):
        ax, ay = ordered[i]
        bx, by = ordered[(i + 1) % n]
        ex, ey = bx - ax, by - ay
        elen = math.hypot(ex, ey)
        assert elen > 1e-9
        # Leftward inward normal for CCW polygon
        signed_d = (ex * (py - ay) - ey * (px - ax)) / elen
        min_signed_dist = min(min_signed_dist, signed_d)
    return min_signed_dist


def _unwrap_yaw(prev_yaw: float, curr_yaw: float) -> float:
    diff = curr_yaw - prev_yaw
    while diff > math.pi:
        diff -= 2.0 * math.pi
    while diff < -math.pi:
        diff += 2.0 * math.pi
    return prev_yaw + diff


def _simulate_crab(
    floor_mu: float,
    mode: str,
    duration_s: float,
    vx: float = 0.0,
    vy: float = 0.0,
    wz: float = 0.0,
    body_height: float | None = None,
    pinch_claws: bool = False,
    control_dt: float = 0.01,
) -> Dict[str, float]:
    model = _load_model(floor_mu=floor_mu)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    smap = _build_sensor_slices(model)

    # Identify claw body IDs to verify claws stay cleanly above the floor during walking
    claw_body_ids = [
        bid
        for bid in range(1, model.nbody)
        if any(
            (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or "").endswith(f"_{cn}")
            for cn in CLAW_NAMES
        )
    ]

    defaults = GaitParams(mode=mode)
    eff_height = defaults.body_height if body_height is None else body_height
    ctrl = GaitController(
        GaitParams(mode=mode, vx=vx, vy=vy, wz=wz, body_height=eff_height)
    )
    ctrl.set_mode(mode)
    if mode != "stand":
        ctrl.set_command(vx=vx, vy=vy, wz=wz, body_height=eff_height)

    n_steps = int(round(duration_s / control_dt))
    n_sub = max(1, int(round(control_dt / model.opt.timestep)))

    x0 = float(data.qpos[0])
    y0 = float(data.qpos[1])
    _, _, yaw0 = quat_wxyz_to_rpy(data.qpos[3:7])
    yaw_unwrapped = yaw0

    max_roll_deg = 0.0
    max_pitch_deg = 0.0
    min_body_z_m = float("inf")
    min_claw_z_m = float("inf")
    peak_torque_nm = 0.0
    steady_peak_torque_nm = 0.0
    currents_a: List[float] = []
    heights_m: List[float] = []
    claw_jaw_min_rad = float("inf")
    claw_jaw_max_rad = float("-inf")

    for step_idx in range(n_steps):
        if pinch_claws:
            t = step_idx * control_dt
            # Smoothly oscillate left & right claws between open (0.05) and closed (0.95) out of phase
            p_l = 0.5 + 0.45 * math.sin(2.0 * math.pi * 0.5 * t)
            p_r = 0.5 - 0.45 * math.sin(2.0 * math.pi * 0.5 * t)
            ctrl.set_claws(left_pinch=p_l, right_pinch=p_r)

        q_des = ctrl.step(control_dt)
        q_start = data.ctrl.copy()
        for sub in range(1, n_sub + 1):
            alpha = sub / n_sub
            data.ctrl[:] = q_start + alpha * (q_des - q_start)
            mujoco.mj_step(model, data)

        roll, pitch, yaw = quat_wxyz_to_rpy(data.qpos[3:7])
        yaw_unwrapped = _unwrap_yaw(yaw_unwrapped, yaw)
        max_roll_deg = max(max_roll_deg, abs(math.degrees(roll)))
        max_pitch_deg = max(max_pitch_deg, abs(math.degrees(pitch)))
        min_body_z_m = min(min_body_z_m, float(data.qpos[2]))

        for bid in claw_body_ids:
            min_claw_z_m = min(min_claw_z_m, float(data.xpos[bid][2]))

        # Track jaw motion (indices 20 and 23 in 24-DOF joint vector -> qpos indices 7+20, 7+23)
        claw_jaw_min_rad = min(claw_jaw_min_rad, float(data.qpos[7 + 20]), float(data.qpos[7 + 23]))
        claw_jaw_max_rad = max(claw_jaw_max_rad, float(data.qpos[7 + 20]), float(data.qpos[7 + 23]))

        torques = _read_actuator_torques(model, data, smap)
        step_peak_tau = float(np.max(np.abs(torques)))
        peak_torque_nm = max(peak_torque_nm, step_peak_tau)
        if data.time >= 0.5:
            steady_peak_torque_nm = max(steady_peak_torque_nm, step_peak_tau)
            heights_m.append(float(data.qpos[2]))
        currents_a.append(float(estimate_battery_current_a(torques)))

    return {
        "dx_m": float(data.qpos[0]) - x0,
        "dy_m": float(data.qpos[1]) - y0,
        "dyaw_rad": yaw_unwrapped - yaw0,
        "final_z_m": float(data.qpos[2]),
        "min_z_m": min_body_z_m,
        "min_claw_z_m": min_claw_z_m,
        "mean_z_m": float(np.mean(heights_m)) if heights_m else float(data.qpos[2]),
        "max_height_err_m": float(np.max(np.abs(np.asarray(heights_m) - eff_height))) if heights_m else 0.0,
        "max_roll_deg": max_roll_deg,
        "max_pitch_deg": max_pitch_deg,
        "peak_torque_nm": peak_torque_nm,
        "steady_peak_torque_nm": steady_peak_torque_nm,
        "mean_current_a": float(np.mean(currents_a)),
        "peak_current_a": float(np.max(currents_a)),
        "claw_jaw_span_deg": math.degrees(claw_jaw_max_rad - claw_jaw_min_rad),
    }


# ---------------------------------------------------------------------------
# 1. Model loading, 24-DOF topology, masses/inertias & CoM inside support polygon
# ---------------------------------------------------------------------------


def test_model_structure_masses_inertias_and_com_in_support_polygon(mj_model: mujoco.MjModel) -> None:
    assert mj_model.nu == NUM_SERVOS == 24, f"Expected 24 actuators, found {mj_model.nu}"
    assert mj_model.njnt == NUM_SERVOS + 1 == 25, (
        f"Expected 1 freejoint + 24 hinge joints, found {mj_model.njnt}"
    )

    # Every non-world body must have valid positive mass and positive principal inertias
    for bid in range(1, mj_model.nbody):
        bname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, bid)
        assert mj_model.body_mass[bid] > 0.0, f"Body '{bname}' has non-positive mass"
        assert np.all(mj_model.body_inertia[bid] > 0.0), (
            f"Body '{bname}' has non-positive inertia: {mj_model.body_inertia[bid]}"
        )
        assert np.all(np.isfinite(mj_model.body_inertia[bid])), f"Body '{bname}' has non-finite inertia"

    total_mass_kg = float(np.sum(mj_model.body_mass))
    assert 2.2 <= total_mass_kg <= 3.6, f"Unrealistic 24-DOF crab total mass: {total_mass_kg:.4f} kg"

    # Hardware meshes present
    assert mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_MESH, "rpi5") >= 0

    # Confirm 24-servo + Pi 5 8.0 W zero-torque current model
    assert RPI5.total_logic_power_w == pytest.approx(8.0)
    expected_zero_a = 24 * SERVO.idle_current_a + 8.0 / (BATTERY.nominal_voltage_v * BUCK.efficiency)
    assert estimate_battery_current_a(np.zeros(24)) == pytest.approx(expected_zero_a, abs=1e-4)

    # Check CoM sits cleanly inside the 6-leg support polygon
    data = mujoco.MjData(mj_model)
    mujoco.mj_resetDataKeyframe(mj_model, data, 0)
    mujoco.mj_forward(mj_model, data)

    assembled_com = data.subtree_com[1]
    foot_pts_xy: List[Tuple[float, float]] = []
    for leg in WALK_LEG_CONFIGS:
        sid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, f"foot_{leg.name}")
        assert sid >= 0, f"Missing walking-leg foot site: foot_{leg.name}"
        foot_pts_xy.append((float(data.site_xpos[sid][0]), float(data.site_xpos[sid][1])))

    margin_m = _point_in_convex_polygon_margin((float(assembled_com[0]), float(assembled_com[1])), foot_pts_xy)
    assert margin_m > 0.05, (
        f"Assembled CoM ({assembled_com[0]*1e3:.1f}, {assembled_com[1]*1e3:.1f}) mm is too close to / "
        f"outside 6-leg support polygon: margin = {margin_m*1e3:.1f} mm (need > 50 mm)"
    )

    # Also check both tripods individually contain the CoM with positive static stability margin!
    tripod0_pts = [foot_pts_xy[i] for i, leg in enumerate(WALK_LEG_CONFIGS) if leg.tripod_group == 0]
    tripod1_pts = [foot_pts_xy[i] for i, leg in enumerate(WALK_LEG_CONFIGS) if leg.tripod_group == 1]
    m0 = _point_in_convex_polygon_margin((float(assembled_com[0]), float(assembled_com[1])), tripod0_pts)
    m1 = _point_in_convex_polygon_margin((float(assembled_com[0]), float(assembled_com[1])), tripod1_pts)
    assert m0 > 0.015, f"CoM tripod-0 static margin too small: {m0*1e3:.1f} mm"
    assert m1 > 0.015, f"CoM tripod-1 static margin too small: {m1*1e3:.1f} mm"


# ---------------------------------------------------------------------------
# 2. Analytical IK vs MuJoCo Forward Kinematics (< 0.5 mm across all 6 legs)
# ---------------------------------------------------------------------------


def test_analytical_ik_matches_mujoco_fk(mj_model: mujoco.MjModel) -> None:
    data = mujoco.MjData(mj_model)
    mujoco.mj_resetDataKeyframe(mj_model, data, 0)
    data.qpos[0:3] = [0.0, 0.0, 0.25]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]

    r_grid = (0.105, 0.125, 0.145)
    y_grid = (-0.035, 0.0, 0.035)
    z_grid = (-0.105, -0.085, -0.065)

    max_err_mm = 0.0
    for leg_idx, leg in enumerate(WALK_LEG_CONFIGS):
        site_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, f"foot_{leg.name}")
        assert site_id >= 0, f"Missing foot site: foot_{leg.name}"

        for r in r_grid:
            for ly in y_grid:
                for lz in z_grid:
                    target_body = leg_to_body_frame(leg, (r, ly, lz))
                    qc, qf, qt = inverse_kinematics_body(leg, target_body, clamp=False)

                    fk_body = forward_kinematics_body(leg, (qc, qf, qt))
                    assert np.linalg.norm(fk_body - target_body) * 1e3 < 1e-4

                    data.qpos[7 + 3 * leg_idx : 7 + 3 * leg_idx + 3] = [qc, qf, qt]
                    mujoco.mj_kinematics(mj_model, data)
                    mj_foot_body = data.site_xpos[site_id] - data.xpos[1]
                    err_mm = float(np.linalg.norm(mj_foot_body - target_body) * 1e3)
                    max_err_mm = max(max_err_mm, err_mm)

    assert max_err_mm < 0.5, f"IK vs MuJoCo FK max error {max_err_mm:.4f} mm exceeds 0.5 mm"


# ---------------------------------------------------------------------------
# 3. Standing stability on hardwood (mu=0.35) & carpet (mu=1.0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("floor_mu", [0.35, 1.0])
def test_standing_stability_3s(floor_mu: float) -> None:
    stats = _simulate_crab(floor_mu=floor_mu, mode="stand", duration_s=3.0, pinch_claws=True)

    assert stats["max_roll_deg"] < 5.0, f"mu={floor_mu}: standing roll {stats['max_roll_deg']:.2f} deg"
    assert stats["max_pitch_deg"] < 6.0, f"mu={floor_mu}: standing pitch {stats['max_pitch_deg']:.2f} deg"
    assert stats["max_height_err_m"] < 0.012, (
        f"mu={floor_mu}: standing height err {stats['max_height_err_m']*1e3:.2f} mm"
    )
    assert stats["min_claw_z_m"] > 0.025, f"mu={floor_mu}: claws dropped near floor ({stats['min_claw_z_m']:.3f} m)"
    assert stats["claw_jaw_span_deg"] > 40.0, f"Claws failed to pinch/open: span={stats['claw_jaw_span_deg']:.1f} deg"
    assert stats["mean_current_a"] < 5.0, f"mu={floor_mu}: standing mean current {stats['mean_current_a']:.2f} A"
    assert stats["peak_current_a"] < 10.0, f"mu={floor_mu}: standing peak current {stats['peak_current_a']:.2f} A"


# ---------------------------------------------------------------------------
# 4. Tripod locomotion (Forward, REVERSE, Sideways Strafe, L/R Turn) on BOTH
#    hardwood (mu=0.35) and carpet (mu=1.0) with active claw pinch/open
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("floor_mu", [0.35, 1.0])
def test_tripod_forward_with_claws_and_bms(floor_mu: float) -> None:
    stats = _simulate_crab(
        floor_mu=floor_mu, mode="tripod", duration_s=6.0, vx=0.095, pinch_claws=True
    )
    assert stats["dx_m"] > 0.25, f"mu={floor_mu}: forward dx too small: {stats['dx_m']:.3f} m"
    assert abs(stats["dy_m"]) < 0.15, f"mu={floor_mu}: excessive lateral drift: dy={stats['dy_m']:.3f} m"
    assert stats["max_roll_deg"] < 12.0, f"mu={floor_mu}: forward roll {stats['max_roll_deg']:.2f} deg"
    assert stats["max_pitch_deg"] < 12.0, f"mu={floor_mu}: forward pitch {stats['max_pitch_deg']:.2f} deg"
    assert stats["min_z_m"] > 0.055, f"mu={floor_mu}: robot sagged/stumbled (min_z={stats['min_z_m']:.3f} m)"
    assert stats["min_claw_z_m"] > 0.020, f"mu={floor_mu}: claw hit floor ({stats['min_claw_z_m']:.3f} m)"
    assert stats["claw_jaw_span_deg"] > 40.0, "Claws did not visibly pinch/open while walking forward"
    assert stats["mean_current_a"] < 5.0, f"mu={floor_mu}: mean BMS current {stats['mean_current_a']:.2f} A >= 5.0 A"
    assert stats["peak_current_a"] < 10.0, f"mu={floor_mu}: peak BMS current {stats['peak_current_a']:.2f} A >= 10.0 A"


@pytest.mark.parametrize("floor_mu", [0.35, 1.0])
def test_tripod_reverse_zero_stumble_and_bms(floor_mu: float) -> None:
    """Critical crab regression test: REVERSE must exceed dx < -0.20 m in 6 s with zero stumbling!"""
    stats = _simulate_crab(
        floor_mu=floor_mu, mode="tripod", duration_s=6.0, vx=-0.095, pinch_claws=True
    )
    assert stats["dx_m"] < -0.20, (
        f"mu={floor_mu}: REVERSE displacement insufficient: dx={stats['dx_m']:.3f} m (need < -0.20 m)"
    )
    assert stats["max_roll_deg"] < 12.0, f"mu={floor_mu}: reverse stumbled (roll={stats['max_roll_deg']:.2f} deg)"
    assert stats["max_pitch_deg"] < 12.0, f"mu={floor_mu}: reverse stumbled (pitch={stats['max_pitch_deg']:.2f} deg)"
    assert stats["min_z_m"] > 0.055, f"mu={floor_mu}: reverse stumbled/sagged (min_z={stats['min_z_m']:.3f} m)"
    assert stats["min_claw_z_m"] > 0.020, f"mu={floor_mu}: claw touched floor in reverse ({stats['min_claw_z_m']:.3f} m)"
    assert stats["mean_current_a"] < 5.0, f"mu={floor_mu}: reverse mean BMS current {stats['mean_current_a']:.2f} A"
    assert stats["peak_current_a"] < 10.0, f"mu={floor_mu}: reverse peak BMS current {stats['peak_current_a']:.2f} A"


@pytest.mark.parametrize("floor_mu", [0.35, 1.0])
def test_tripod_sideways_strafe_and_bms(floor_mu: float) -> None:
    stats = _simulate_crab(
        floor_mu=floor_mu, mode="tripod", duration_s=6.0, vy=0.065, pinch_claws=True
    )
    assert stats["dy_m"] > 0.14, f"mu={floor_mu}: sideways strafe dy too small: {stats['dy_m']:.3f} m"
    assert stats["max_roll_deg"] < 12.0, f"mu={floor_mu}: strafe roll {stats['max_roll_deg']:.2f} deg"
    assert stats["max_pitch_deg"] < 12.0, f"mu={floor_mu}: strafe pitch {stats['max_pitch_deg']:.2f} deg"
    assert stats["min_z_m"] > 0.055, f"mu={floor_mu}: strafe stumbled (min_z={stats['min_z_m']:.3f} m)"
    assert stats["mean_current_a"] < 5.0, f"mu={floor_mu}: strafe mean BMS current {stats['mean_current_a']:.2f} A"
    assert stats["peak_current_a"] < 10.0, f"mu={floor_mu}: strafe peak BMS current {stats['peak_current_a']:.2f} A"


@pytest.mark.parametrize("floor_mu", [0.35, 1.0])
@pytest.mark.parametrize("wz", [0.65, -0.65])
def test_tripod_turn_left_and_right_and_bms(floor_mu: float, wz: float) -> None:
    stats = _simulate_crab(
        floor_mu=floor_mu, mode="tripod", duration_s=6.0, wz=wz, pinch_claws=True
    )
    if wz > 0:
        assert stats["dyaw_rad"] > 0.75, (
            f"mu={floor_mu}: left turn dyaw too small: {stats['dyaw_rad']:.3f} rad (need > 0.75 rad)"
        )
    else:
        assert stats["dyaw_rad"] < -0.75, (
            f"mu={floor_mu}: right turn dyaw too small: {stats['dyaw_rad']:.3f} rad (need < -0.75 rad)"
        )
    assert stats["max_roll_deg"] < 12.0, f"mu={floor_mu}, wz={wz}: turn roll {stats['max_roll_deg']:.2f} deg"
    assert stats["max_pitch_deg"] < 12.0, f"mu={floor_mu}, wz={wz}: turn pitch {stats['max_pitch_deg']:.2f} deg"
    assert stats["min_z_m"] > 0.055, f"mu={floor_mu}, wz={wz}: turn stumbled (min_z={stats['min_z_m']:.3f} m)"
    assert stats["mean_current_a"] < 5.0, f"mu={floor_mu}, wz={wz}: mean current {stats['mean_current_a']:.2f} A"
    assert stats["peak_current_a"] < 10.0, f"mu={floor_mu}, wz={wz}: peak current {stats['peak_current_a']:.2f} A"


# ---------------------------------------------------------------------------
# 5. Ripple & Wave gaits + headless CLI smoke test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode,min_dx", [("ripple", 0.18), ("wave", 0.12)])
def test_ripple_and_wave_walking_and_bms(mode: str, min_dx: float) -> None:
    stats = _simulate_crab(floor_mu=0.8, mode=mode, duration_s=5.0, vx=0.085, pinch_claws=False)
    assert stats["dx_m"] > min_dx, f"{mode} forward dx too small: {stats['dx_m']:.3f} m"
    assert stats["max_roll_deg"] < 11.0, f"{mode} roll {stats['max_roll_deg']:.2f} deg"
    assert stats["max_pitch_deg"] < 11.0, f"{mode} pitch {stats['max_pitch_deg']:.2f} deg"
    assert stats["mean_current_a"] < 5.0, f"{mode} mean BMS current {stats['mean_current_a']:.2f} A"
    assert stats["peak_current_a"] < 10.0, f"{mode} peak BMS current {stats['peak_current_a']:.2f} A"


def test_cli_crab_sim_headless_smoke() -> None:
    result = subprocess.run(
        ["uv", "run", "crab-sim", "--headless", "--gait", "tripod", "--duration", "2"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, f"crab-sim CLI failed:\nstdout={result.stdout}\nstderr={result.stderr}"
