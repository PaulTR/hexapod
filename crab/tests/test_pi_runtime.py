"""Comprehensive verification suite for the self-contained 24-DOF Raspberry Pi 5 runtime (`pi/`).

Verifies:
1. Pure-Python self-containment (`ast` scan ensuring zero forbidden imports in `pi/*.py`
   and zero `LeBug`/`LeKiwi` leftovers).
2. Shell script executable bits & `bash -n` syntax check (`run.sh`, `stand.sh`, `calibrate.sh`, `setup_pi.sh`).
3. Exact 1:1 config parity (`pi/config.py` vs `crab_bot/spec.py`) for all 24 servos.
4. Exact `< 1e-9 rad` numerical parity between `crab_bot/{ik,gait}.py` and `pi/{kinematics,gait}.py`
   across `stand`, `tripod`, `ripple`, `wave`, `pose`, and claw overrides.
5. 18->24 calibration import (preserving hexapod IDs 1..18, filling defaults for claws IDs 19..24).
6. Full 24-servo `WalkRuntime` test: arming, tripod fwd/rev/turn, `LT`/`RT` claw pinch,
   `LB` claw aim + hold on release + double-tap recenter, `RB` tricks, `B` E-Stop,
   low-voltage & over-temp auto-cutoff.
7. CLI dry-run smoke tests (`pi/walk.py --dry-run --scan`, `pi/stand.py --dry-run`).
"""

from __future__ import annotations

import ast
import json
import math
import os
import random
import stat
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import pytest

from crab_bot import gait as bot_gait
from crab_bot import ik as bot_ik
from crab_bot import spec as bot_spec

ROOT = Path(__file__).resolve().parent.parent
PI_DIR = ROOT / "pi"

FORBIDDEN_PI_IMPORTS = {
    "crab_bot",
    "hexapod",
    "numpy",
    "scipy",
    "mujoco",
    "torch",
    "onnx",
    "onnxruntime",
    "trimesh",
    "manifold3d",
    "rich",
}


class ScriptedXboxController:
    """Deterministic scriptable Xbox controller stub for 24-DOF WalkRuntime tests."""

    def __init__(self, connected: bool = True, device_name: str = "Xbox Wireless Controller") -> None:
        from pi import xbox_controller as pi_xbox

        self.state = pi_xbox.ControllerState(
            connected=connected,
            device_name=device_name,
            profile="xpad",
        )
        self.quit_requested = False

    def push_event(self, event: str) -> None:
        self.state.events.append(event)

    def poll(self):
        from pi import xbox_controller as pi_xbox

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
            lb=self.state.lb,
            rb=self.state.rb,
            hat_x=self.state.hat_x,
            hat_y=self.state.hat_y,
            events=list(self.state.events),
        )
        self.state.events.clear()
        return snap


# ---------------------------------------------------------------------------
# 1. Pure-Python self-containment & clean naming
# ---------------------------------------------------------------------------


def test_pi_self_containment_zero_forbidden_imports() -> None:
    """AST-scan every `pi/*.py` file and assert zero forbidden host/ML/CAD imports."""
    py_files = sorted(PI_DIR.glob("*.py"))
    assert len(py_files) >= 10, f"Expected >= 10 Python files in pi/, found {len(py_files)}"

    violations: List[str] = []
    for path in py_files:
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN_PI_IMPORTS:
                        violations.append(f"{path.name}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in FORBIDDEN_PI_IMPORTS:
                    violations.append(f"{path.name}:{node.lineno}: from {node.module} import ...")

        low = text.lower()
        assert "lebug" not in low, f"Forbidden legacy name 'LeBug' found in {path.name}"
        assert "lekiwi" not in low, f"Forbidden legacy name 'LeKiwi' found in {path.name}"

    assert not violations, "Forbidden imports found in pi/:\n" + "\n".join(violations)


def test_readme_no_legacy_names() -> None:
    for doc in (ROOT / "README.md", PI_DIR / "README.md"):
        assert doc.exists(), f"Missing documentation file: {doc}"
        low = doc.read_text(encoding="utf-8").lower()
        assert "lebug" not in low, f"Forbidden legacy name 'LeBug' found in {doc}"
        assert "lekiwi" not in low, f"Forbidden legacy name 'LeKiwi' found in {doc}"


# ---------------------------------------------------------------------------
# 2. Shell launcher executable bits & bash -n syntax check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("script_name", ["run.sh", "stand.sh", "calibrate.sh", "setup_pi.sh"])
def test_shell_scripts_executable_and_bash_syntax_clean(script_name: str) -> None:
    script = PI_DIR / script_name
    assert script.exists(), f"Missing shell script: {script}"
    mode = os.stat(script).st_mode
    assert bool(mode & stat.S_IXUSR), f"{script_name} must have user executable bit (+x)"
    res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"bash -n failed for {script_name}:\n{res.stderr}"


# ---------------------------------------------------------------------------
# 3. Config parity (`pi/config.py` vs `crab_bot/spec.py`)
# ---------------------------------------------------------------------------


def test_pi_config_parity_with_crab_bot_spec() -> None:
    from pi import config as pi_cfg

    assert len(pi_cfg.SERVO_SLOTS) == 24 == bot_spec.NUM_SERVOS
    assert sorted(s.servo_id for s in pi_cfg.SERVO_SLOTS) == list(range(1, 25))
    assert tuple(pi_cfg.WALK_LEG_NAMES) == bot_spec.WALK_LEG_NAMES
    assert tuple(pi_cfg.CLAW_NAMES) == bot_spec.CLAW_NAMES

    assert pi_cfg.KINEMATICS.l_coxa_mm == pytest.approx(bot_spec.KINEMATICS.l_coxa_mm)
    assert pi_cfg.KINEMATICS.l_femur_mm == pytest.approx(bot_spec.KINEMATICS.l_femur_mm)
    assert pi_cfg.KINEMATICS.l_tibia_mm == pytest.approx(bot_spec.KINEMATICS.l_tibia_mm)
    assert pi_cfg.KINEMATICS.coxa_limits_deg == bot_spec.KINEMATICS.coxa_limits_deg
    assert pi_cfg.KINEMATICS.femur_limits_deg == bot_spec.KINEMATICS.femur_limits_deg
    assert pi_cfg.KINEMATICS.tibia_limits_deg == bot_spec.KINEMATICS.tibia_limits_deg

    assert pi_cfg.CLAW.open_angle_deg == pytest.approx(bot_spec.CLAW.open_angle_deg)
    assert pi_cfg.CLAW.closed_angle_deg == pytest.approx(bot_spec.CLAW.closed_angle_deg)
    assert pi_cfg.CLAW.ready_angle_deg == pytest.approx(bot_spec.CLAW.ready_angle_deg)
    assert pi_cfg.CLAW.ready_coxa_deg == pytest.approx(bot_spec.CLAW.ready_coxa_deg)
    assert pi_cfg.CLAW.ready_femur_deg == pytest.approx(bot_spec.CLAW.ready_femur_deg)
    assert pi_cfg.CLAW.jaw_limits_deg == bot_spec.CLAW.jaw_limits_deg

    assert pi_cfg.DEFAULT_TORQUE_PCT == 75
    assert pi_cfg.DEFAULT_ACCELERATION == 80


# ---------------------------------------------------------------------------
# 4. Exact < 1e-9 rad numerical parity (`crab_bot/{ik,gait}` vs `pi/{kinematics,gait}`)
# ---------------------------------------------------------------------------


def test_kinematics_exact_parity_sub_nanoradian() -> None:
    from pi import config as pi_cfg
    from pi import kinematics as pi_kin

    rng = random.Random(20261208)

    # Neutral foot targets across heights & stance scales
    for h in (None, 0.068, 0.084, 0.096):
        for scale in (0.85, 0.88, 1.00):
            p_t = pi_kin.neutral_foot_targets_body(h, scale)
            b_t = bot_ik.neutral_foot_targets_body(h, scale)
            assert set(p_t.keys()) == set(b_t.keys()) == set(bot_spec.WALK_LEG_NAMES)
            for ln in bot_spec.WALK_LEG_NAMES:
                for i in range(3):
                    assert abs(p_t[ln][i] - float(b_t[ln][i])) < 1e-12

    # Claw helpers parity
    for p in (-0.2, 0.0, 0.25, 0.5, 0.75, 1.0, 1.3):
        a_pi = pi_kin.claw_pinch_to_angle_rad(p)
        a_bot = bot_ik.claw_pinch_to_angle_rad(p)
        assert abs(a_pi - a_bot) < 1e-12
        assert abs(pi_kin.claw_angle_rad_to_pinch(a_pi) - bot_ik.claw_angle_rad_to_pinch(a_bot)) < 1e-12

    rc_pi = pi_kin.crab_ready_claw_angles()
    rc_bot = bot_ik.crab_ready_claw_angles()
    for cn in bot_spec.CLAW_NAMES:
        for i in range(3):
            assert abs(rc_pi[cn][i] - rc_bot[cn][i]) < 1e-12

    # Random + boundary FK/IK parity across all 6 walking legs + solve_all_limbs
    c_lo, c_hi = bot_spec.KINEMATICS.coxa_limits_rad
    f_lo, f_hi = bot_spec.KINEMATICS.femur_limits_rad
    t_lo, t_hi = bot_spec.KINEMATICS.tibia_limits_rad

    for _ in range(100):
        qc = rng.uniform(c_lo, c_hi)
        qf = rng.uniform(f_lo, f_hi)
        qt = rng.uniform(t_lo, t_hi)
        p_leg = pi_kin.forward_kinematics_leg(qc, qf, qt)
        b_leg = bot_ik.forward_kinematics_leg(qc, qf, qt)
        for i in range(3):
            assert abs(p_leg[i] - float(b_leg[i])) < 1e-12

        p_ik = pi_kin.inverse_kinematics_leg(p_leg, clamp=True)
        b_ik = bot_ik.inverse_kinematics_leg(b_leg, clamp=True)
        for i in range(3):
            assert abs(p_ik[i] - b_ik[i]) < 1e-9

    # solve_all_limbs 24-DOF parity with custom claw overrides
    targets_pi = pi_kin.neutral_foot_targets_body(0.084, 0.88)
    targets_bot = bot_ik.neutral_foot_targets_body(0.084, 0.88)
    claws = {
        "CL": (math.radians(-12.0), math.radians(40.0), math.radians(-20.0)),
        "CR": (math.radians(15.0), math.radians(25.0), math.radians(-70.0)),
    }
    q_pi = pi_kin.solve_all_limbs(targets_pi, clamp=True, claw_angles=claws)
    q_bot = bot_ik.solve_all_limbs(targets_bot, clamp=True, claw_angles=claws)
    assert len(q_pi) == 24 == len(q_bot)
    for i in range(24):
        assert abs(float(q_pi[i]) - float(q_bot[i])) < 1e-9, f"Joint {i} mismatch: {q_pi[i]} vs {q_bot[i]}"


@pytest.mark.parametrize(
    "mode,vx,vy,wz,use_claw_override",
    [
        ("stand", 0.0, 0.0, 0.0, False),
        ("tripod", 0.095, 0.0, 0.0, False),
        ("tripod", -0.095, 0.0, 0.0, True),
        ("tripod", 0.0, 0.065, 0.45, True),
        ("ripple", 0.080, 0.0, 0.0, False),
        ("wave", 0.065, 0.0, 0.0, True),
        ("pose", 0.0, 0.0, 0.0, False),
        ("pose", 0.0, 0.0, 0.0, True),
    ],
)
def test_gait_exact_parity_sub_nanoradian(
    mode: str,
    vx: float,
    vy: float,
    wz: float,
    use_claw_override: bool,
) -> None:
    """Verify `pi/gait.py` matches `crab_bot/gait.py` within < 1e-9 rad over 3 seconds (150 ticks)."""
    from pi import gait as pi_gait

    b_ctrl = bot_gait.GaitController(bot_gait.GaitParams(mode=mode, vx=vx, vy=vy, wz=wz))
    p_ctrl = pi_gait.GaitController(pi_gait.GaitParams(mode=mode, vx=vx, vy=vy, wz=wz))

    dt = 0.02
    max_err = 0.0
    for tick in range(150):
        if use_claw_override:
            if tick == 20:
                b_ctrl.set_claws(left_yaw=-0.25, left_pitch=0.65, left_pinch=0.85, right_pinch=0.15)
                p_ctrl.set_claws(left_yaw=-0.25, left_pitch=0.65, left_pinch=0.85, right_pinch=0.15)
            elif tick == 90:
                b_ctrl.reset_claws()
                p_ctrl.reset_claws()

        q_b = b_ctrl.step(dt)
        q_p = p_ctrl.step(dt)
        assert len(q_b) == 24 == len(q_p)
        for j in range(24):
            err = abs(float(q_p[j]) - float(q_b[j]))
            max_err = max(max_err, err)

    assert max_err < 1e-9, (
        f"Gait parity drift in mode={mode} (override={use_claw_override}): max_err={max_err:.3e} rad (>= 1e-9)"
    )


# ---------------------------------------------------------------------------
# 5. 18-servo hexapod -> 24-servo crab CalibrationMap import
# ---------------------------------------------------------------------------


def test_calibration_map_imports_legacy_18_servo_hexapod_json(tmp_path: Path) -> None:
    """Verify loading an 18-servo hexapod calibration.json preserves IDs 1..18 and fills defaults for 19..24."""
    from pi import servo_bus as pi_bus

    legacy_path = tmp_path / "hexapod_calibration.json"
    legacy_payload: Dict[str, object] = {
        "servos": {
            str(sid): {"zero_tick": 2000 + sid * 3, "dir_sign": 1 if sid % 2 else -1}
            for sid in range(1, 19)
        }
    }
    legacy_path.write_text(json.dumps(legacy_payload, indent=2), encoding="utf-8")

    cal = pi_bus.CalibrationMap.load(legacy_path)
    defaults = pi_bus.CalibrationMap.default()

    # Every servo 1..24 must be present
    for sid in range(1, 25):
        entry = cal.get(sid) if hasattr(cal, "get") else cal.servos[sid]
        assert entry is not None, f"Missing servo ID {sid} after 18->24 calibration import"

    # IDs 1..18 preserved from legacy file; IDs 19..24 populated with valid defaults
    for sid in range(1, 19):
        entry = cal.get(sid) if hasattr(cal, "get") else cal.servos[sid]
        tick_val = getattr(entry, "zero_tick", getattr(entry, "center_tick", None))
        assert tick_val == 2000 + sid * 3, f"ID {sid} calibration tick not preserved: got {tick_val}"

    for sid in range(19, 25):
        entry = cal.get(sid) if hasattr(cal, "get") else cal.servos[sid]
        def_entry = defaults.get(sid) if hasattr(defaults, "get") else defaults.servos[sid]
        assert entry == def_entry, f"Claw ID {sid} did not receive default calibration: {entry} vs {def_entry}"


# ---------------------------------------------------------------------------
# 6. Full 24-servo WalkRuntime test (arm, tripod, LT/RT, LB aim+hold, RB tricks,
#    E-Stop, low-voltage & over-temp cutoffs)
# ---------------------------------------------------------------------------


def test_walk_runtime_24dof_full_lifecycle() -> None:
    from pi import config as pi_cfg
    from pi import kinematics as pi_kin
    from pi import servo_bus as pi_bus
    from pi import walk as pi_walk

    cal = pi_bus.CalibrationMap.default()
    bus = pi_bus.VirtualServoBus(voltage_v=12.2, temp_c=34.0)
    ctrl = ScriptedXboxController(connected=True)
    logs: List[str] = []

    rt = pi_walk.WalkRuntime(
        bus=bus,
        controller=ctrl,
        calibration=cal,
        torque_pct=75,
        rate_hz=50.0,
        arm_ramp_s=0.10,
        telemetry_poll_interval=1,
        output_fn=logs.append,
    )
    dt = 0.02
    rt.initialize_safe_state()
    assert rt.state == pi_walk.STATE_DISARMED

    # 1. Arm smoothly into tripod stance
    ctrl.push_event("arm")
    for _ in range(12):
        rt.step(dt)
    assert rt.state == pi_walk.STATE_ARMED
    assert rt.gait.params.mode == "tripod"
    assert bus.torque_enabled is True

    # 2. Tripod forward, reverse, and turn while pinching LT/RT proportionally
    ctrl.state.ly = -0.85  # Forward
    ctrl.state.lt = 1.0
    ctrl.state.rt = 0.5
    for _ in range(30):
        assert rt.step(dt) == pi_walk.STATE_ARMED
    assert rt.vx_cmd > 0.0
    assert pi_kin.claw_angle_rad_to_pinch(rt.gait.claw_angles["CL"][2]) > 0.65
    assert pi_kin.claw_angle_rad_to_pinch(rt.gait.claw_angles["CR"][2]) > 0.30

    # Reverse
    ctrl.state.ly = 0.85
    for _ in range(15):
        assert rt.step(dt) == pi_walk.STATE_ARMED
    assert rt.vx_cmd < 0.0

    # Turn
    ctrl.state.ly = 0.0
    ctrl.state.rx = -0.8
    for _ in range(15):
        assert rt.step(dt) == pi_walk.STATE_ARMED
    assert abs(rt.wz_cmd) > 0.1

    # 3. Hold LB + sticks -> Claw Aim zeroes walk velocity & holds aimed yaw/pitch on release
    ctrl.state.rx = 0.0
    ctrl.state.lb = True
    ctrl.state.lx = -0.8
    ctrl.state.ry = -0.8
    for _ in range(15):
        rt.step(dt)
    assert rt.claw_aim_active is True
    aimed_cl_yaw = rt.left_claw_yaw_rad
    aimed_cr_pitch = rt.right_claw_pitch_rad
    assert aimed_cl_yaw > -pi_cfg.CLAW.ready_coxa_rad
    assert aimed_cr_pitch > pi_cfg.CLAW.ready_femur_rad

    ctrl.state.lb = False
    ctrl.state.lx = 0.0
    ctrl.state.ry = 0.0
    rt.step(dt)
    assert rt.claw_aim_active is False
    assert rt.left_claw_yaw_rad == pytest.approx(aimed_cl_yaw, abs=1e-6)
    assert rt.right_claw_pitch_rad == pytest.approx(aimed_cr_pitch, abs=1e-6)

    # Double-tap LB / claws_reset recenters claws
    ctrl.push_event("claws_reset")
    rt.step(dt)
    assert rt.left_claw_yaw_rad == pytest.approx(-pi_cfg.CLAW.ready_coxa_rad, abs=1e-6)
    assert rt.right_claw_pitch_rad == pytest.approx(pi_cfg.CLAW.ready_femur_rad, abs=1e-6)

    # 4. RB Crab Tricks (claw_clack, threat_display, dance, scoop_lift)
    for ev, expected_name in (
        ("trick_claw_clack", "claw_clack"),
        ("trick_threat_display", "threat_display"),
        ("trick_dance", "dance"),
        ("trick_scoop_lift", "scoop_lift"),
    ):
        ctrl.push_event(ev)
        rt.step(dt)
        assert rt.tricks.active and rt.tricks.name == expected_name
        for _ in range(10):
            assert rt.step(dt) == pi_walk.STATE_ARMED

    # 5. E-Stop immediately cuts torque on all 24 servos
    ctrl.push_event("estop")
    assert rt.step(dt) == pi_walk.STATE_DISARMED
    assert bus.torque_enabled is False

    # 6. Re-arm and trigger low-voltage auto-cutoff
    ctrl.push_event("arm")
    for _ in range(12):
        rt.step(dt)
    assert rt.state == pi_walk.STATE_ARMED

    bus.voltage_v = 9.0
    # Step enough ticks for telemetry poll + debounce cutoff
    for _ in range(60):
        rt.step(dt)
        if rt.state == pi_walk.STATE_DISARMED:
            break
    assert rt.state == pi_walk.STATE_DISARMED, "Low-voltage battery failed to trigger auto-cutoff!"
    assert bus.torque_enabled is False

    # 7. Restore voltage, re-arm, and trigger over-temperature auto-cutoff
    bus.voltage_v = 12.2
    ctrl.push_event("arm")
    for _ in range(12):
        rt.step(dt)
    assert rt.state == pi_walk.STATE_ARMED

    bus.temp_c = 78.0
    for _ in range(60):
        rt.step(dt)
        if rt.state == pi_walk.STATE_DISARMED:
            break
    assert rt.state == pi_walk.STATE_DISARMED, "Over-temperature servo failed to trigger auto-cutoff!"
    assert bus.torque_enabled is False


@pytest.mark.parametrize("trick_name", ["claw_clack", "threat_display", "dance", "scoop_lift"])
def test_crab_tricks_smooth_24dof_and_within_limits(trick_name: str) -> None:
    """Verify every 24-DOF crab trick runs smoothly to completion within joint limits."""
    from pi import config as pi_cfg
    from pi import kinematics as pi_kin
    from pi import tricks as pi_tricks

    runner = pi_tricks.TrickRunner()
    start_targets = pi_kin.neutral_foot_targets_body(0.084, 0.88)
    start_q24 = pi_kin.solve_all_limbs(start_targets, clamp=True)
    runner.start(trick_name, start_targets, start_q24)
    assert runner.active and runner.name == trick_name

    c_lo, c_hi = pi_cfg.KINEMATICS.coxa_limits_rad
    f_lo, f_hi = pi_cfg.KINEMATICS.femur_limits_rad
    t_lo, t_hi = pi_cfg.KINEMATICS.tibia_limits_rad
    j_lo, j_hi = pi_cfg.CLAW.jaw_limits_rad

    prev_q = list(start_q24)
    dt = 0.02
    ticks = 0
    finished = False
    while runner.active and ticks < 400:
        q, finished = runner.step(dt)
        assert len(q) == 24
        assert all(math.isfinite(v) for v in q)
        for idx, limb in enumerate(pi_cfg.LIMB_CONFIGS):
            qc, qf, qt = q[3 * idx : 3 * idx + 3]
            assert c_lo - 1e-6 <= qc <= c_hi + 1e-6
            assert f_lo - 1e-6 <= qf <= f_hi + 1e-6
            if limb.name in pi_cfg.CLAW_NAMES:
                assert j_lo - 1e-6 <= qt <= j_hi + 1e-6
            else:
                assert t_lo - 1e-6 <= qt <= t_hi + 1e-6
        max_step_deg = max(abs(math.degrees(q[i] - prev_q[i])) for i in range(24))
        assert max_step_deg <= 4.5, f"Trick {trick_name} tick {ticks} jumped {max_step_deg:.2f} deg"
        prev_q = list(q)
        ticks += 1

    assert finished and not runner.active, f"Trick {trick_name} did not complete within 400 ticks"


# ---------------------------------------------------------------------------
# 7. CLI dry-run smoke tests (`walk.py --dry-run --scan`, `stand.py --dry-run`)
# ---------------------------------------------------------------------------


def test_pi_cli_dry_run_scan_and_stand_smoke() -> None:
    scan = subprocess.run(
        [sys.executable, str(PI_DIR / "walk.py"), "--dry-run", "--scan"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert scan.returncode == 0, f"pi/walk.py --dry-run --scan failed:\n{scan.stdout}\n{scan.stderr}"
    assert "24/24" in scan.stdout, f"Expected 24/24 servos online in scan output:\n{scan.stdout}"

    stand = subprocess.run(
        [
            sys.executable,
            str(PI_DIR / "stand.py"),
            "--dry-run",
            "--pose",
            "stand",
            "--duration",
            "0.04",
            "--release",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert stand.returncode == 0, f"pi/stand.py --dry-run failed:\n{stand.stdout}\n{stand.stderr}"
    assert "24" in stand.stdout
