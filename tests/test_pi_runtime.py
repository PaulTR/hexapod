"""Comprehensive verification suite for the self-contained Raspberry Pi 5 runtime (`pi/`)
and beginner setup/walking documentation (`PI_SETUP_AND_WALK_GUIDE.md`, `pi/README.md`).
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
from typing import Dict, List, Optional, Sequence

import numpy as np
import pytest

from hexapod import gait as hex_gait
from hexapod import ik as hex_ik
from hexapod import setup_servos as hex_setup_servos
from hexapod import spec as hex_spec
from pi import config as pi_config
from pi import gait as pi_gait
from pi import kinematics as pi_kin
from pi import servo_bus as pi_bus
from pi import walk as pi_walk
from pi import xbox_controller as pi_xbox

ROOT = Path(__file__).resolve().parent.parent
PI_DIR = ROOT / "pi"
GUIDE_PATH = ROOT / "PI_SETUP_AND_WALK_GUIDE.md"
PI_README_PATH = PI_DIR / "README.md"
ROOT_README_PATH = ROOT / "README.md"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
class MockController:
    """Deterministic scriptable controller for WalkRuntime state-machine tests."""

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


class MockHalfDuplexSerial:
    """Minimal mock serial port simulating half-duplex echo + STS3215 status replies."""

    def __init__(self, telemetry_by_id: Dict[int, tuple[int, int]]) -> None:
        self.telemetry_by_id = dict(telemetry_by_id)
        self.written: List[bytes] = []
        self._rx_buf = bytearray()

    def reset_input_buffer(self) -> None:
        self._rx_buf.clear()

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass

    def write(self, data: bytes) -> int:
        self.written.append(bytes(data))
        # Simulate half-duplex TX echo followed by servo status reply for READ / PING
        if len(data) >= 6 and data[0] == 0xFF and data[1] == 0xFF:
            sid = data[2]
            inst = data[4]
            if sid != pi_bus.BROADCAST_ID:
                self._rx_buf.extend(data)
                if inst == pi_bus.INST_READ and len(data) >= 8:
                    addr = data[5]
                    count = data[6]
                    if addr == pi_bus.REG_PRESENT_VOLTAGE and count == 2 and sid in self.telemetry_by_id:
                        v_byte, t_byte = self.telemetry_by_id[sid]
                        body = [sid, 4, 0, v_byte, t_byte]
                        chk = pi_bus.sts_checksum(body)
                        self._rx_buf.extend(bytes([0xFF, 0xFF, *body, chk]))
                elif inst == pi_bus.INST_PING and sid in self.telemetry_by_id:
                    body = [sid, 2, 0]
                    chk = pi_bus.sts_checksum(body)
                    self._rx_buf.extend(bytes([0xFF, 0xFF, *body, chk]))
        return len(data)

    def read(self, size: int) -> bytes:
        out = bytes(self._rx_buf[:size])
        del self._rx_buf[:size]
        return out


# ---------------------------------------------------------------------------
# 1. Self-Containment (AST import audit across all pi/*.py files)
# ---------------------------------------------------------------------------
def test_pi_self_containment_zero_forbidden_imports() -> None:
    """AST-parse every pi/*.py file and assert zero forbidden host/ML/CAD imports."""
    forbidden_roots = {
        "hexapod",
        "numpy",
        "scipy",
        "mujoco",
        "trimesh",
        "manifold3d",
        "rich",
    }

    py_files = sorted(PI_DIR.glob("*.py"))
    assert len(py_files) >= 7, f"Expected >= 7 Python files in pi/, found {len(py_files)}"

    violations: List[str] = []
    for py_path in py_files:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in forbidden_roots:
                        violations.append(f"{py_path.name}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root = node.module.split(".")[0]
                    if root in forbidden_roots:
                        violations.append(f"{py_path.name}:{node.lineno}: from {node.module} import ...")

    assert not violations, "Forbidden imports found in pi/:\n" + "\n".join(violations)


# ---------------------------------------------------------------------------
# 2. Exact Config & Kinematic Parity (pi/config.py & pi/kinematics.py vs hexapod/)
# ---------------------------------------------------------------------------
def test_config_exact_parity_with_hexapod_spec_and_setup_servos() -> None:
    """Verify link dimensions, joint limits, 6 leg hip poses, yaw angles, IDs 1..18, dir_sign & cal_pose_deg."""
    assert pi_config.L_COXA_MM == 46.0 == hex_spec.KINEMATICS.l_coxa_mm
    assert pi_config.L_FEMUR_MM == 78.0 == hex_spec.KINEMATICS.l_femur_mm
    assert pi_config.L_TIBIA_MM == 104.0 == hex_spec.KINEMATICS.l_tibia_mm
    assert pi_config.FOOT_RADIUS_MM == hex_spec.KINEMATICS.foot_radius_mm
    assert pi_config.L_TIBIA_SPHERE_CENTER_MM == hex_spec.KINEMATICS.l_tibia_sphere_center_mm

    assert pi_config.KINEMATICS.coxa_limits_deg == hex_spec.KINEMATICS.coxa_limits_deg
    assert pi_config.KINEMATICS.femur_limits_deg == hex_spec.KINEMATICS.femur_limits_deg
    assert pi_config.KINEMATICS.tibia_limits_deg == hex_spec.KINEMATICS.tibia_limits_deg
    assert pi_config.KINEMATICS.neutral_coxa_deg == hex_spec.KINEMATICS.neutral_coxa_deg
    assert pi_config.KINEMATICS.neutral_femur_deg == hex_spec.KINEMATICS.neutral_femur_deg
    assert pi_config.KINEMATICS.neutral_tibia_deg == hex_spec.KINEMATICS.neutral_tibia_deg
    assert pi_config.KINEMATICS.standing_body_height_mm == hex_spec.KINEMATICS.standing_body_height_mm

    # All 6 legs: name, side, hip coords, yaw, bus_port, servo IDs 1..18, tripod group
    assert len(pi_config.LEG_CONFIGS) == 6 == len(hex_spec.LEG_CONFIGS)
    seen_ids: List[int] = []
    for p_leg, h_leg in zip(pi_config.LEG_CONFIGS, hex_spec.LEG_CONFIGS):
        assert p_leg.name == h_leg.name
        assert p_leg.side == h_leg.side
        assert p_leg.hip_pos_mm == h_leg.hip_pos_mm
        assert p_leg.mount_yaw_deg == h_leg.mount_yaw_deg
        assert p_leg.bus_port == h_leg.bus_port
        assert p_leg.servo_ids == h_leg.servo_ids
        assert p_leg.tripod_group == h_leg.tripod_group
        seen_ids.extend(p_leg.servo_ids)
    assert sorted(seen_ids) == list(range(1, 19))

    # dir_sign & cal_pose_deg parity with hexapod/setup_servos.py
    for joint in ("coxa", "femur", "tibia"):
        p_spec = pi_config.JOINT_SIM_TO_REAL[joint]
        h_spec = hex_setup_servos.JOINT_SIM_TO_REAL[joint]
        assert p_spec.dir_sign == h_spec.dir_sign
        assert p_spec.cal_pose_deg == h_spec.cal_pose_deg
        for deg in (-90.0, -45.0, 0.0, 20.0, 45.0):
            rad = math.radians(deg)
            assert pi_config.sim_rad_to_ticks(joint, rad, 2033) == hex_setup_servos.sim_rad_to_ticks(
                joint, rad, 2033
            )


def test_kinematics_fk_and_ik_exact_parity_random_and_boundary() -> None:
    """Verify pi/kinematics.py FK & IK match hexapod/ik.py within 1e-9 rad across random + boundary points."""
    rng = random.Random(20261124)

    # 1. Neutral targets parity across heights & stance scales
    for h in (None, 0.060, 0.088, 0.091, 0.112):
        for scale in (0.85, 0.90, 1.00):
            p_targets = pi_kin.neutral_foot_targets_body(h, scale)
            h_targets = hex_ik.neutral_foot_targets_body(h, scale)
            for leg_name in pi_config.LEG_NAMES:
                for i in range(3):
                    assert abs(p_targets[leg_name][i] - float(h_targets[leg_name][i])) < 1e-12

    # 2. Boundary & extreme joint angles for FK -> IK round-trip and direct comparison
    c_lo, c_hi = pi_config.KINEMATICS.coxa_limits_rad
    f_lo, f_hi = pi_config.KINEMATICS.femur_limits_rad
    t_lo, t_hi = pi_config.KINEMATICS.tibia_limits_rad

    boundary_angles = [
        (0.0, 0.0, math.radians(-90.0)),
        pi_config.KINEMATICS.neutral_angles_rad,
        (c_lo, f_lo, t_lo),
        (c_hi, f_hi, t_hi),
        (c_lo, f_hi, t_lo),
        (c_hi, f_lo, t_hi),
        (0.0, math.radians(20.0), math.radians(-105.0)),
    ]
    random_angles = [
        (
            rng.uniform(c_lo, c_hi),
            rng.uniform(f_lo, f_hi),
            rng.uniform(t_lo, t_hi),
        )
        for _ in range(150)
    ]

    for angles in boundary_angles + random_angles:
        p_leg = pi_kin.forward_kinematics_leg(*angles)
        h_leg = hex_ik.forward_kinematics_leg(*angles)
        for i in range(3):
            assert abs(p_leg[i] - float(h_leg[i])) < 1e-12

        for leg_name in pi_config.LEG_NAMES:
            p_body = pi_kin.forward_kinematics_body(leg_name, angles)
            h_body = hex_ik.forward_kinematics_body(leg_name, angles)
            for i in range(3):
                assert abs(p_body[i] - float(h_body[i])) < 1e-12

            for clamp in (True, False):
                p_ik = pi_kin.inverse_kinematics_body(leg_name, p_body, clamp=clamp)
                h_ik = hex_ik.inverse_kinematics_body(leg_name, h_body, clamp=clamp)
                for j in range(3):
                    assert abs(p_ik[j] - h_ik[j]) < 1e-9

    # 3. Unreachable / clamped boundary foot targets (too close, too far, extreme yaw)
    extreme_leg_pts = [
        (0.01, 0.0, 0.0),       # inside d_min annulus
        (0.046, 0.0, 0.0),      # right on femur pivot (d == 0)
        (0.40, 0.0, 0.0),       # beyond d_max reach
        (0.30, 0.30, -0.25),    # beyond both coxa yaw & radial reach
        (0.10, -0.25, 0.15),    # extreme negative yaw & high Z
        (-0.05, 0.02, -0.09),   # behind hip
    ]
    for pt in extreme_leg_pts:
        for clamp in (True, False):
            p_ik = pi_kin.inverse_kinematics_leg(pt, clamp=clamp)
            h_ik = hex_ik.inverse_kinematics_leg(pt, clamp=clamp)
            for j in range(3):
                assert abs(p_ik[j] - h_ik[j]) < 1e-9


# ---------------------------------------------------------------------------
# 3. Exact Gait Parity Across All 5 Modes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ("stand", "tripod", "wave", "ripple", "pose"))
def test_gait_exact_parity_all_five_modes(mode: str) -> None:
    """Verify pi/gait.py matches hexapod/gait.py within 1e-9 rad over multi-step trajectories
    including combined (vx, vy, wz) turning & dynamic body height changes.
    """
    p_ctrl = pi_gait.GaitController(pi_gait.GaitParams(mode=mode))
    h_ctrl = hex_gait.GaitController(hex_gait.GaitParams(mode=mode))

    dt = 0.02
    max_err = 0.0
    for step_idx in range(180):  # 3.6 seconds at 50 Hz
        if step_idx == 25:
            p_ctrl.set_command(vx=0.085, vy=-0.035, wz=0.45, body_height=0.084, step_height=0.018)
            h_ctrl.set_command(vx=0.085, vy=-0.035, wz=0.45, body_height=0.084, step_height=0.018)
        elif step_idx == 95:
            p_ctrl.set_command(vx=-0.060, vy=0.045, wz=-0.55, body_height=0.098, step_height=0.022)
            h_ctrl.set_command(vx=-0.060, vy=0.045, wz=-0.55, body_height=0.098, step_height=0.022)
        elif step_idx == 145:
            # Test zero-command clean stop transition
            p_ctrl.set_command(vx=0.0, vy=0.0, wz=0.0, body_height=0.072)
            h_ctrl.set_command(vx=0.0, vy=0.0, wz=0.0, body_height=0.072)

        q_pi = p_ctrl.step(dt)
        q_hex = h_ctrl.step(dt)
        assert len(q_pi) == 18 == len(q_hex)
        step_err = max(abs(a - float(b)) for a, b in zip(q_pi, q_hex))
        max_err = max(max_err, step_err)
        assert step_err < 1e-9, f"Mode '{mode}' diverged at step {step_idx}: err={step_err}"

    assert max_err < 1e-9


def test_gait_mode_switching_parity() -> None:
    """Verify dynamic set_mode transitions across all 5 modes maintain exact < 1e-9 rad parity."""
    p_ctrl = pi_gait.GaitController(pi_gait.GaitParams(mode="tripod"))
    h_ctrl = hex_gait.GaitController(hex_gait.GaitParams(mode="tripod"))

    schedule = [
        ("tripod", 0.09, 0.02, 0.30, 0.091),
        ("wave", 0.07, -0.02, -0.40, 0.085),
        ("ripple", 0.08, 0.03, 0.50, 0.096),
        ("pose", 0.0, 0.0, 0.0, 0.090),
        ("stand", 0.0, 0.0, 0.0, 0.080),
    ]
    for mode, vx, vy, wz, h in schedule:
        p_ctrl.set_mode(mode)
        h_ctrl.set_mode(mode)
        p_ctrl.set_command(vx=vx, vy=vy, wz=wz, body_height=h)
        h_ctrl.set_command(vx=vx, vy=vy, wz=wz, body_height=h)
        for _ in range(30):
            q_pi = p_ctrl.step(0.02)
            q_hex = h_ctrl.step(0.02)
            assert max(abs(a - float(b)) for a, b in zip(q_pi, q_hex)) < 1e-9


# ---------------------------------------------------------------------------
# 4. STS3215 Protocol, SYNC_WRITE (0x83), CalibrationMap & Telemetry Parsing
# ---------------------------------------------------------------------------
def test_sts3215_sync_write_packet_exact_bytes() -> None:
    """Verify exact SYNC_WRITE (0x83) packet header, length, start addr 42, data len 2, 18x (id,lo,hi), checksum."""
    targets = {sid: 1500 + sid * 50 for sid in range(1, 19)}
    payload = {sid: pi_bus.u16_to_le(ticks) for sid, ticks in targets.items()}
    pkt = pi_bus.build_sync_write_packet(pi_bus.REG_GOAL_POSITION, payload)

    # Header: FF FF FE
    assert pkt[0:3] == b"\xff\xff\xfe"
    # Length: (2 bytes header params [addr, data_len] + 18 * 3 bytes) + 2 = 58
    expected_len = 2 + 18 * 3 + 2
    assert pkt[3] == expected_len
    assert len(pkt) == 4 + expected_len  # 62 bytes total
    # Instruction: 0x83 (SYNC_WRITE)
    assert pkt[4] == 0x83
    # Start address: 42 (REG_GOAL_POSITION = 0x2A), Data length per servo: 2
    assert pkt[5] == 42
    assert pkt[6] == 2

    # Verify all 18 (id, lo, hi) triples in ascending ID order
    offset = 7
    for sid in range(1, 19):
        expected_ticks = targets[sid]
        expected_lo = expected_ticks & 0xFF
        expected_hi = (expected_ticks >> 8) & 0xFF
        assert pkt[offset] == sid
        assert pkt[offset + 1] == expected_lo
        assert pkt[offset + 2] == expected_hi
        offset += 3

    assert offset == len(pkt) - 1
    expected_chk = (~(sum(pkt[2:-1]) & 0xFF)) & 0xFF
    assert pkt[-1] == expected_chk


def test_sts3215_bus_telemetry_round_robin_and_calibration_math(tmp_path: Path) -> None:
    """Verify 2-byte contiguous voltage/temp parsing over half-duplex echo + CalibrationMap tick math."""
    # Telemetry: ID 1 -> 12.1V (121), 37C; ID 2 -> 9.6V (96), 72C
    mock_ser = MockHalfDuplexSerial(telemetry_by_id={1: (121, 37), 2: (96, 72)})
    bus = pi_bus.STS3215Bus(port="mock://serial", serial_obj=mock_ser)

    assert bus.ping(1) is True
    assert bus.ping(18) is False

    v1, t1 = bus.read_telemetry_one(1)
    assert v1 == pytest.approx(12.1)
    assert t1 == pytest.approx(37.0)

    v2, t2 = bus.read_telemetry_one(2)
    assert v2 == pytest.approx(9.6)
    assert t2 == pytest.approx(72.0)

    # Missing servo returns (None, None) cleanly
    assert bus.read_telemetry_one(15) == (None, None)

    # Verify sync_write_positions writes exact 62-byte SYNC_WRITE packet
    ticks_18 = {sid: 2048 for sid in range(1, 19)}
    pkt = bus.sync_write_positions(ticks_18)
    assert pkt == mock_ser.written[-1]
    assert pkt[:7] == bytes([0xFF, 0xFF, 0xFE, 58, 0x83, 42, 2])

    # Verify CalibrationMap tick math round-trip with custom non-2048 offsets
    custom_cal = json.loads((PI_DIR / "calibration.example.json").read_text(encoding="utf-8"))
    custom_cal["joints"]["joint_FL_coxa"]["zero_tick"] = 2070
    custom_cal["joints"]["joint_FL_femur"]["zero_tick"] = 2015
    custom_cal["joints"]["joint_FL_tibia"]["zero_tick"] = 2090
    cal_file = tmp_path / "custom_cal.json"
    cal_file.write_text(json.dumps(custom_cal), encoding="utf-8")

    cmap = pi_bus.CalibrationMap.from_file(cal_file)
    assert cmap.loaded_from_file is True
    assert not cmap.warnings

    # Calibration pose (0, 0, -90 deg) must map directly to zero_tick for every joint
    q_cal = [0.0, 0.0, math.radians(-90.0)] * 6
    cal_ticks = cmap.angles_rad_to_ticks(q_cal)
    assert cal_ticks[1] == 2070
    assert cal_ticks[2] == 2015
    assert cal_ticks[3] == 2090

    # Direction signs: +coxa decreases tick (dir_sign=-1), +femur/+tibia increase tick (+1)
    delta_rad = math.radians(30.0)
    q_test = list(q_cal)
    q_test[0] += delta_rad  # FL coxa +30 deg -> tick decreases
    q_test[1] += delta_rad  # FL femur +30 deg -> tick increases
    q_test[2] += delta_rad  # FL tibia -60 deg -> tick increases
    t_out = cmap.angles_rad_to_ticks(q_test)
    expected_delta_ticks = round(delta_rad * pi_config.TICKS_PER_RAD)
    assert t_out[1] == 2070 - expected_delta_ticks
    assert t_out[2] == 2015 + expected_delta_ticks
    assert t_out[3] == 2090 + expected_delta_ticks

    # Round-trip ticks -> angles matches within half an encoder tick (< 0.001 rad)
    q_back = cmap.ticks_to_angles_rad(t_out)
    for a, b in zip(q_test, q_back):
        assert abs(a - b) < (1.0 / pi_config.TICKS_PER_RAD)

    # Missing file falls back safely to 2048 with loaded_from_file=False and a warning
    fallback = pi_bus.CalibrationMap.from_file(tmp_path / "nonexistent.json")
    assert fallback.loaded_from_file is False
    assert len(fallback.warnings) == 1
    assert all(j.zero_tick == 2048 for j in fallback.joints)


# ---------------------------------------------------------------------------
# 5. Xbox Series X AxisMapper Across All 3 Linux Driver Profiles
# ---------------------------------------------------------------------------
def test_xbox_axis_mapper_xpadneo_profile() -> None:
    """Profile 1: xpadneo Bluetooth (signed -32768..32767, ABS_RX/RY, triggers ABS_Z/RZ 0..1023)."""
    caps = {
        pi_xbox.ABS_X: (-32768, 32767),
        pi_xbox.ABS_Y: (-32768, 32767),
        pi_xbox.ABS_RX: (-32768, 32767),
        pi_xbox.ABS_RY: (-32768, 32767),
        pi_xbox.ABS_Z: (0, 1023),
        pi_xbox.ABS_RZ: (0, 1023),
        pi_xbox.ABS_HAT0X: (-1, 1),
        pi_xbox.ABS_HAT0Y: (-1, 1),
    }
    mapper = pi_xbox.AxisMapper(caps, deadzone=0.14)
    assert mapper.profile == "xpad"
    st = pi_xbox.ControllerState(connected=True)

    # Inside deadzone -> 0.0
    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_X, 3000, st)
    assert st.lx == 0.0

    # Full extremes -> -1.0 / +1.0
    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_Y, -32768, st)
    assert st.ly == pytest.approx(-1.0)
    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_RX, 32767, st)
    assert st.rx == pytest.approx(1.0)
    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_RY, -32768, st)
    assert st.ry == pytest.approx(-1.0)

    # Mid-range outside deadzone smoothly rescaled
    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_X, 18677, st)  # ~0.57 norm -> (0.57 - 0.14)/0.86 = 0.50
    assert st.lx == pytest.approx(0.50, abs=0.01)

    # Triggers 0..1 (release before testing non-chorded gait buttons)
    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_Z, 512, st)
    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_RZ, 1023, st)
    assert st.lt == pytest.approx(512 / 1023, abs=1e-3)
    assert st.rt == pytest.approx(1.0)
    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_Z, 0, st)
    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_RZ, 0, st)

    # Buttons & D-pad edge triggers (press = 1 fires, release = 0 does not)
    expected_buttons = [
        (pi_xbox.BTN_START, "arm"),
        (pi_xbox.BTN_B, "estop"),
        (pi_xbox.BTN_A, "gait_tripod"),
        (pi_xbox.BTN_X, "gait_wave"),
        (pi_xbox.BTN_Y, "gait_ripple"),
        (pi_xbox.BTN_SELECT, "toggle_pose"),
        (pi_xbox.BTN_TL, "speed_down"),
        (pi_xbox.BTN_TR, "speed_up"),
    ]
    for code, action in expected_buttons:
        assert mapper.process_event(pi_xbox.EV_KEY, code, 1, st) == action
        assert mapper.process_event(pi_xbox.EV_KEY, code, 0, st) is None
    assert st.pop_events() == [a for _, a in expected_buttons]

    # D-pad up/down edge trigger (repeated hold does not duplicate)
    assert mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_HAT0Y, -1, st) == "height_up"
    assert mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_HAT0Y, -1, st) is None
    assert mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_HAT0Y, 0, st) is None
    assert mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_HAT0Y, 1, st) == "height_down"
    assert st.pop_events() == ["height_up", "height_down"]


def test_xbox_axis_mapper_wired_xpad_profile() -> None:
    """Profile 2: Wired USB-C xpad driver (signed -32768..32767 sticks, 0..255 or 0..1023 triggers)."""

    class FakeAbsInfo:
        def __init__(self, lo: int, hi: int) -> None:
            self.min = lo
            self.max = hi

    caps = {
        pi_xbox.ABS_X: FakeAbsInfo(-32768, 32767),
        pi_xbox.ABS_Y: FakeAbsInfo(-32768, 32767),
        pi_xbox.ABS_RX: FakeAbsInfo(-32768, 32767),
        pi_xbox.ABS_RY: FakeAbsInfo(-32768, 32767),
        pi_xbox.ABS_Z: FakeAbsInfo(0, 255),
        pi_xbox.ABS_RZ: FakeAbsInfo(0, 255),
        pi_xbox.ABS_HAT0X: FakeAbsInfo(-1, 1),
        pi_xbox.ABS_HAT0Y: FakeAbsInfo(-1, 1),
    }
    mapper = pi_xbox.AxisMapper(caps)
    assert mapper.profile == "xpad"
    st = pi_xbox.ControllerState(connected=True)

    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_X, -32768, st)
    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_Y, 0, st)
    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_RX, -32768, st)
    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_Z, 255, st)
    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_RZ, 0, st)
    assert st.lx == pytest.approx(-1.0)
    assert st.ly == 0.0
    assert st.rx == pytest.approx(-1.0)
    assert st.lt == pytest.approx(1.0)
    assert st.rt == pytest.approx(0.0)


def test_xbox_axis_mapper_hid_generic_ble_profile() -> None:
    """Profile 3: Native hid-generic BLE (unsigned 0..65535, right stick ABS_Z/RZ, triggers ABS_BRAKE/GAS)."""
    caps = {
        pi_xbox.ABS_X: (0, 65535),
        pi_xbox.ABS_Y: (0, 65535),
        pi_xbox.ABS_Z: (0, 65535),       # Right stick X on hid-generic BLE!
        pi_xbox.ABS_RZ: (0, 65535),      # Right stick Y on hid-generic BLE!
        pi_xbox.ABS_BRAKE: (0, 1023),    # Left trigger
        pi_xbox.ABS_GAS: (0, 1023),      # Right trigger
        pi_xbox.ABS_HAT0X: (-1, 1),
        pi_xbox.ABS_HAT0Y: (-1, 1),
    }
    mapper = pi_xbox.AxisMapper(caps, deadzone=0.14)
    assert mapper.profile == "hid-generic"
    st = pi_xbox.ControllerState(connected=True)

    # Center (~32768) is inside deadzone -> 0.0
    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_X, 32768, st)
    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_Z, 34000, st)
    assert st.lx == 0.0
    assert st.rx == 0.0

    # Extremes on unsigned 0..65535
    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_Y, 0, st)
    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_Z, 65535, st)
    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_RZ, 0, st)
    assert st.ly == pytest.approx(-1.0)
    assert st.rx == pytest.approx(1.0)
    assert st.ry == pytest.approx(-1.0)

    # Triggers on ABS_BRAKE / ABS_GAS (release before testing non-chorded View button)
    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_BRAKE, 1023, st)
    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_GAS, 511, st)
    assert st.lt == pytest.approx(1.0)
    assert st.rt == pytest.approx(511 / 1023, abs=1e-3)
    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_BRAKE, 0, st)
    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_GAS, 0, st)

    # BLE-specific View (KEY_BACK=0x9E) and Menu (KEY_MENU=0x8B)
    assert mapper.process_event(pi_xbox.EV_KEY, pi_xbox.KEY_MENU, 1, st) == "arm"
    assert mapper.process_event(pi_xbox.EV_KEY, pi_xbox.KEY_BACK, 1, st) == "toggle_pose"
    assert st.pop_events() == ["arm", "toggle_pose"]


# ---------------------------------------------------------------------------
# 6. End-to-End WalkRuntime Safety State Machine
# ---------------------------------------------------------------------------
def test_walk_runtime_safety_state_machine_end_to_end() -> None:
    """Verify full WalkRuntime safety lifecycle with VirtualServoBus + MockController:
    - starts DISARMED with torque OFF
    - arm smoothly ramps over 1.0 s into ARMED stance (no instantaneous jump)
    - walking generates valid 18-servo SYNC_WRITE bursts
    - controller disconnect cleanly zeroes velocity
    - low voltage (< 9.8 V x3 consecutive readings) auto-disarms & cuts torque
    - estop (B) immediately cuts torque & disarms
    """
    logs: List[str] = []
    bus = pi_bus.VirtualServoBus(voltage_v=12.1, temp_c=35.0)
    bus.open()
    # Set measured initial resting positions well away from neutral stance so ramp is obvious
    for sid in range(1, 19):
        bus.positions[sid] = 1750

    ctrl = MockController(connected=True)
    cal = pi_bus.CalibrationMap.from_file(PI_DIR / "calibration.example.json")
    rt = pi_walk.WalkRuntime(
        bus=bus,
        controller=ctrl,
        calibration=cal,
        torque_pct=60,
        rate_hz=50.0,
        arm_ramp_s=1.0,
        telemetry_poll_interval=1,
        output_fn=logs.append,
    )
    dt = 0.02

    # 1. Starts DISARMED with torque OFF
    rt.initialize_safe_state()
    assert rt.state == pi_walk.STATE_DISARMED
    assert bus.torque_enabled is False
    assert bus.sync_write_count == 0

    # Stepping while DISARMED keeps torque OFF and writes nothing
    ctrl.set_axes(ly=-1.0)
    assert rt.step(dt) == pi_walk.STATE_DISARMED
    assert bus.torque_enabled is False
    assert bus.sync_write_count == 0
    ctrl.set_axes(ly=0.0)

    # 2. Arm event smoothly ramps over 1.0 s into ARMED stance (no instantaneous jump!)
    ctrl.push_event("arm")
    st_after_1 = rt.step(dt)
    assert st_after_1 == pi_walk.STATE_ARMING
    assert bus.torque_enabled is True
    assert bus.torque_pct == 60

    # First SYNC_WRITE inside _begin_arming holds start ticks (1750); second is tick 1 smoothstep
    assert bus.sync_write_history[0][1] == 1750
    first_ramp_ticks = bus.sync_write_history[-1]
    target_ticks = rt._arm_target_ticks
    max_total_delta = max(abs(target_ticks[sid] - 1750) for sid in range(1, 19))
    max_first_step_delta = max(abs(first_ramp_ticks[sid] - 1750) for sid in range(1, 19))
    assert max_total_delta > 150, "Expected significant travel from resting 1750 to standing pose"
    assert max_first_step_delta <= 5, f"Arming jumped too fast on tick 1: {max_first_step_delta} ticks"

    # Halfway (25 ticks total = 0.50 s) still ARMING and near midpoint
    for _ in range(24):
        assert rt.step(dt) == pi_walk.STATE_ARMING
    mid_ticks = bus.sync_write_history[-1]
    for sid in range(1, 19):
        expected_mid = round(0.5 * (1750 + target_ticks[sid]))
        assert abs(mid_ticks[sid] - expected_mid) <= 2

    # Remaining 25 ticks complete 1.0 s ramp -> ARMED
    for _ in range(24):
        assert rt.step(dt) == pi_walk.STATE_ARMING
    assert rt.step(dt) == pi_walk.STATE_ARMED
    assert bus.sync_write_history[-1] == target_ticks

    # 3. Walking generates valid 18-servo SYNC_WRITE targets
    pre_walk_count = bus.sync_write_count
    ctrl.set_axes(ly=-1.0, rx=0.5)  # Forward + turn right
    for _ in range(40):
        assert rt.step(dt) == pi_walk.STATE_ARMED
    assert bus.sync_write_count == pre_walk_count + 40
    assert rt.vx_cmd > 0.04
    assert rt.wz_cmd < -0.15

    last_pkt = bus.last_sync_write_packet
    assert last_pkt is not None
    assert last_pkt[:7] == bytes([0xFF, 0xFF, 0xFE, 58, 0x83, 42, 2])
    assert len(last_pkt) == 62
    assert last_pkt[-1] == pi_bus.sts_checksum(last_pkt[2:-1])

    # Confirm servo targets actually moved during walking
    walk_start_ticks = bus.sync_write_history[pre_walk_count]
    walk_end_ticks = bus.sync_write_history[-1]
    assert walk_start_ticks != walk_end_ticks
    assert all(0 <= t <= 4095 for t in walk_end_ticks.values())
    assert set(walk_end_ticks.keys()) == set(range(1, 19))

    # 4. Controller disconnect cleanly zeroes velocity while holding stance
    ctrl.set_connected(False)
    assert rt.step(dt) == pi_walk.STATE_ARMED
    assert rt.vx_cmd == 0.0
    assert rt.vy_cmd == 0.0
    assert rt.wz_cmd == 0.0
    assert bus.torque_enabled is True
    ctrl.set_connected(True)

    # 5. Low voltage (< 9.8 V x3 consecutive readings) auto-disarms & cuts torque
    # First test a transient 2-reading dip that recovers (must NOT disarm)
    bus.voltage_v = 9.5
    assert rt.step(dt) == pi_walk.STATE_ARMED
    assert rt.step(dt) == pi_walk.STATE_ARMED
    bus.voltage_v = 11.4
    assert rt.step(dt) == pi_walk.STATE_ARMED
    assert bus.torque_enabled is True

    # Now 3 consecutive readings < 9.8 V -> auto-disarm & torque OFF
    bus.voltage_v = 9.6
    assert rt.step(dt) == pi_walk.STATE_ARMED
    assert rt.step(dt) == pi_walk.STATE_ARMED
    assert rt.step(dt) == pi_walk.STATE_DISARMED
    assert bus.torque_enabled is False
    assert "LOW BATTERY" in rt.last_disarm_reason

    # 6. Re-arm with healthy battery, then E-stop (B) immediately cuts torque & disarms
    bus.voltage_v = 12.0
    ctrl.push_event("arm")
    for _ in range(50):
        rt.step(dt)
    assert rt.state == pi_walk.STATE_ARMED
    assert bus.torque_enabled is True

    # Even if 'arm' and 'estop' arrive in the same tick, 'estop' wins immediately
    ctrl.push_event("arm")
    ctrl.push_event("estop")
    assert rt.step(dt) == pi_walk.STATE_DISARMED
    assert bus.torque_enabled is False
    assert "Emergency Stop" in rt.last_disarm_reason
    assert rt.vx_cmd == 0.0 and rt.vy_cmd == 0.0 and rt.wz_cmd == 0.0


def test_walk_runtime_over_temperature_auto_cutoff() -> None:
    """Verify over-temperature (> 70 C x3 consecutive readings) also auto-disarms & cuts torque."""
    bus = pi_bus.VirtualServoBus(voltage_v=12.0, temp_c=40.0)
    bus.open()
    ctrl = MockController(connected=True)
    rt = pi_walk.WalkRuntime(
        bus=bus,
        controller=ctrl,
        arm_ramp_s=0.1,
        telemetry_poll_interval=1,
        output_fn=lambda _: None,
    )
    rt.initialize_safe_state()
    ctrl.push_event("arm")
    for _ in range(6):
        rt.step(0.02)
    assert rt.state == pi_walk.STATE_ARMED

    bus.temp_c = 73.0
    assert rt.step(0.02) == pi_walk.STATE_ARMED
    assert rt.step(0.02) == pi_walk.STATE_ARMED
    assert rt.step(0.02) == pi_walk.STATE_DISARMED
    assert bus.torque_enabled is False
    assert "OVER-TEMPERATURE" in rt.last_disarm_reason


def test_setup_servos_run_calibrate_creates_parent_directory(tmp_path: Path) -> None:
    """Verify hexapod/setup_servos.py run_calibrate auto-creates parent dirs (e.g. pi/calibration.json)."""
    from rich.console import Console

    class DummyBus:
        def write_u8(self, servo_id: int, address: int, value: int) -> bool:
            return True

        def read_u16(self, servo_id: int, address: int) -> int:
            return 2048

    out_path = tmp_path / "nested_pi_dir" / "calibration.json"
    assert not out_path.parent.exists()
    rc = hex_setup_servos.run_calibrate(
        bus=DummyBus(),  # type: ignore[arg-type]
        console=Console(quiet=True),
        output_path=out_path,
        non_interactive=True,
    )
    assert rc == 0
    assert out_path.exists()
    # And pi's CalibrationMap loads it cleanly with all 18 joints
    cmap = pi_bus.CalibrationMap.from_file(out_path)
    assert cmap.loaded_from_file is True
    assert len(cmap.joints) == 18
    assert not cmap.warnings


# ---------------------------------------------------------------------------
# 7. Shell Scripts, Example Calibration, CLI Dry-Run & Documentation Checks
# ---------------------------------------------------------------------------
def test_shell_scripts_syntax_and_executable_bits() -> None:
    """Verify bash -n passes and executable bit is set for pi/setup_pi.sh, pi/run.sh, and pi/calibrate.sh."""
    for script_name in ("setup_pi.sh", "run.sh", "calibrate.sh"):
        script_path = PI_DIR / script_name
        assert script_path.exists(), f"Missing {script_path}"

        mode = os.stat(script_path).st_mode
        assert mode & stat.S_IXUSR, f"{script_name} is missing owner executable bit (+x)"

        res = subprocess.run(
            ["bash", "-n", str(script_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"bash -n {script_name} failed:\n{res.stderr}"


def test_per_motor_calibrate_eeprom_and_software_only_and_partial_resume(tmp_path: Path) -> None:
    """Verify pi/calibrate.py: per-motor Enter recording, EEPROM midpoint 128, software-only, partial --id/--leg resume, and CalibrationMap load."""
    from pi import calibrate as pi_cal

    out_path = tmp_path / "calibration.json"
    bus = pi_bus.VirtualServoBus()
    # Pretend user bolted horns at arbitrary non-2048 encoder ticks!
    for sid in range(1, 19):
        bus.positions[sid] = (300 + sid * 197) % 4096

    # 1. Full 18-motor run in default EEPROM-midpoint mode (press Enter 18 times)
    logs: List[str] = []
    answers = iter([""] * 18)
    rc = pi_cal.run_interactive_calibration(
        bus=bus,
        output_path=out_path,
        slots=pi_cal.select_slots(),
        eeprom_zero=True,
        input_fn=lambda _: next(answers),
        output_fn=logs.append,
    )
    assert rc == 0
    assert sorted(bus.midpoint_zeroed_ids) == list(range(1, 19))
    assert bus.torque_enabled is False
    cmap = pi_bus.CalibrationMap.from_file(out_path)
    assert cmap.loaded_from_file is True
    assert not cmap.warnings
    assert all(j.zero_tick == 2048 for j in cmap.joints)

    # 2. Partial single-motor re-calibration in --software-only mode (preserves the other 17 motors!)
    bus.positions[7] = 1850
    answers2 = iter(["r", ""])  # test 'r' re-read then Enter
    rc2 = pi_cal.run_interactive_calibration(
        bus=bus,
        output_path=out_path,
        slots=pi_cal.select_slots(servo_id=7),
        eeprom_zero=False,
        input_fn=lambda _: next(answers2),
        output_fn=lambda _: None,
    )
    assert rc2 == 0
    cmap2 = pi_bus.CalibrationMap.from_file(out_path)
    assert cmap2.by_servo_id[7].zero_tick == 1850
    assert cmap2.by_servo_id[1].zero_tick == 2048  # preserved!
    assert len(cmap2.joints) == 18

    # 3. Software-only wrap-boundary warning check when a motor is near tick 100
    bus.positions[2] = 100  # FL femur [-65,+75] deg needs [-740,+853] ticks -> wraps below 0!
    warn_logs: List[str] = []
    rc3 = pi_cal.run_interactive_calibration(
        bus=bus,
        output_path=out_path,
        slots=pi_cal.select_slots(servo_id=2),
        eeprom_zero=False,
        input_fn=lambda _: "",
        output_fn=warn_logs.append,
    )
    assert rc3 == 0
    assert any("WRAP WARNING" in line for line in warn_logs)


def test_sts3215_zero_midpoint_eeprom_packet_sequence() -> None:
    """Verify STS3215Bus.zero_midpoint_eeprom sends Torque=0, Lock=0, Torque=128(0x80), Lock=1, then reads Present_Position."""

    class _RecordingSerial:
        def __init__(self) -> None:
            self.tx: List[bytes] = []
            self._rx_buf = b""

        def reset_input_buffer(self) -> None:
            pass

        def flush(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            self.tx.append(bytes(data))
            sid = data[2]
            inst = data[4]
            if inst == pi_bus.INST_READ:
                # Reply with Present_Position = 2048 (0x00, 0x08 LE)
                body = [sid, 4, 0, 0x00, 0x08]
                self._rx_buf = bytes([0xFF, 0xFF, *body, pi_bus.sts_checksum(body)])
            else:
                body = [sid, 2, 0]
                self._rx_buf = bytes([0xFF, 0xFF, *body, pi_bus.sts_checksum(body)])
            return len(data)

        def read(self, n: int) -> bytes:
            out, self._rx_buf = self._rx_buf[:n], self._rx_buf[n:]
            return out

    ser = _RecordingSerial()
    bus = pi_bus.STS3215Bus(port="mock://test", serial_obj=ser)
    pos = bus.zero_midpoint_eeprom(5, sleep_fn=lambda _: None)
    assert pos == 2048
    assert ser.tx == [
        pi_bus.build_write_packet(5, pi_bus.REG_TORQUE_ENABLE, [0]),
        pi_bus.build_write_packet(5, pi_bus.REG_LOCK, [0]),
        pi_bus.build_write_packet(5, pi_bus.REG_TORQUE_ENABLE, [128]),
        pi_bus.build_write_packet(5, pi_bus.REG_LOCK, [1]),
        pi_bus.build_read_packet(5, pi_bus.REG_PRESENT_POSITION, 2),
    ]


def test_calibration_example_json_valid_and_loads_all_18_joints() -> None:
    """Verify pi/calibration.example.json parses cleanly and loads via CalibrationMap with all 18 joints."""
    ex_path = PI_DIR / "calibration.example.json"
    assert ex_path.exists()

    raw = json.loads(ex_path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == 1
    assert raw["ticks_per_rev"] == 4096
    assert len(raw["joints"]) == 18

    cmap = pi_bus.CalibrationMap.from_file(ex_path)
    assert cmap.loaded_from_file is True
    assert not cmap.warnings
    assert len(cmap.joints) == 18
    assert sorted(j.servo_id for j in cmap.joints) == list(range(1, 19))


def test_walk_cli_dry_run_scan_smoke() -> None:
    """Verify `pi/walk.py --dry-run --scan` runs cleanly and reports 18/18 servos online."""
    res = subprocess.run(
        [sys.executable, str(PI_DIR / "walk.py"), "--dry-run", "--scan"],
        capture_output=True,
        text=True,
        check=False,
        cwd=str(ROOT),
    )
    assert res.returncode == 0, f"walk.py --dry-run --scan failed:\n{res.stdout}\n{res.stderr}"
    assert "18/18 servos online" in res.stdout


def test_pi_docs_required_commands_and_zero_stale_references() -> None:
    """Verify PI_SETUP_AND_WALK_GUIDE.md, pi/README.md, and README.md contain required Pi 5
    workflow references and ZERO stale Pi 3B / GPIO 5V / Micro-USB references.
    """
    assert GUIDE_PATH.exists()
    assert PI_README_PATH.exists()
    assert ROOT_README_PATH.exists()

    guide_text = GUIDE_PATH.read_text(encoding="utf-8")
    pi_readme_text = PI_README_PATH.read_text(encoding="utf-8")
    root_readme_text = ROOT_README_PATH.read_text(encoding="utf-8")

    # Required strings in both PI_SETUP_AND_WALK_GUIDE.md and pi/README.md
    required_terms = (
        "scp -r pi",
        "/dev/hexapod_servos",
        "usb_max_current_enable=1",
        "calibration.json",
        "Xbox Series X",
        "Menu",
        "Tripod",
        "Wave",
        "Ripple",
        "View",
        "LB",
        "RB",
        "D-Pad",
    )
    for text, label in ((guide_text, "PI_SETUP_AND_WALK_GUIDE.md"), (pi_readme_text, "pi/README.md")):
        for term in required_terms:
            assert term in text, f"{label} is missing required reference: '{term}'"

    # Root README links prominently to PI_SETUP_AND_WALK_GUIDE.md and pi/
    assert "PI_SETUP_AND_WALK_GUIDE.md" in root_readme_text
    assert "scp -r pi" in root_readme_text

    # Zero stale Pi 3B / GPIO 5V / Micro-USB / DuPont references across all Pi docs & scripts
    stale_terms = (
        "pi 3b",
        "pi3b",
        "rpi3b",
        "gpio 5v",
        "5v gpio",
        "micro-usb",
        "microusb",
        "polyfuse",
        "dupont",
    )
    audit_files = [
        GUIDE_PATH,
        PI_README_PATH,
        PI_DIR / "setup_pi.sh",
        PI_DIR / "run.sh",
    ]
    hits: List[str] = []
    for path in audit_files:
        lower = path.read_text(encoding="utf-8").lower()
        for term in stale_terms:
            if term in lower:
                hits.append(f"{path.relative_to(ROOT)}: found stale term '{term}'")

    assert not hits, "Stale Pi 3B / GPIO 5V / Micro-USB references found:\n" + "\n".join(hits)


# ---------------------------------------------------------------------------
# 9. Pimoroni Blinkt! APA102 Driver & Status Display Integration
# ---------------------------------------------------------------------------
def test_blinkt_apa102_frame_encoding_and_patterns() -> None:
    """Verify exact APA102 byte framing and all BlinktStatusDisplay state patterns."""
    from pi import blinkt_status as pi_blinkt

    # 1. Exact APA102 frame structure: 4 SOF zeros + 8x4 LED bytes + 5 EOF zeros = 41 bytes
    pixels = [(255, 128, 64, 0.5)] + [(0, 0, 0, 0.0)] * 7
    frame = pi_blinkt.encode_apa102_frame(pixels)
    assert len(frame) == 41
    assert frame[:4] == b"\x00\x00\x00\x00"
    assert frame[-5:] == b"\x00\x00\x00\x00\x00"
    # LED 0: [0xE0 | brightness_5bit, B, G, R]
    assert (frame[4] & 0xE0) == 0xE0
    assert (frame[4] & 0x1F) == int(round(0.5 * 31))
    assert (frame[5], frame[6], frame[7]) == (64, 128, 255)
    # LED 1 (off): header 0xE0, B=G=R=0
    assert frame[8:12] == bytes([0xE0, 0, 0, 0])

    # 2. High-level status renderer patterns
    backend = pi_blinkt.NullBlinktBackend()
    with pi_blinkt.BlinktStatusDisplay(backend=backend, brightness=0.2, min_refresh_s=0.0) as disp:
        # Disarmed waiting for controller -> blue scanner (at least 1 blue LED, zero red)
        px = disp.update_walk_state("DISARMED", controller_connected=False, now=0.5)
        assert any(b > 0 and r == 0 for r, g, b, _ in px)

        # Disarmed controller ready -> breathing blue across all 8 LEDs
        px = disp.update_walk_state("DISARMED", controller_connected=True, now=0.5)
        assert all(b > 0 and r == 0 for r, g, b, _ in px)

        # Arming 50% -> first 4 LEDs Amber, last 4 LEDs dark
        px = disp.update_walk_state("ARMING", arm_progress=0.5, now=1.0)
        assert all(r > 0 and g > 0 and b == 0 for r, g, b, _ in px[:4])
        assert all((r, g, b) == (0, 0, 0) for r, g, b, _ in px[4:])

        # Armed analytical IK Tripod -> green
        px = disp.update_walk_state("ARMED", controller_connected=True, gait_mode="tripod", now=1.5)
        assert all(g > r and g > b for r, g, b, _ in px)

        # Armed RL Policy -> purple (both R and B high, G low)
        px = disp.update_walk_state(
            "ARMED", controller_connected=True, policy_active=True, now=2.0
        )
        assert all(r > g and b > g for r, g, b, _ in px)

        # Warning overlay -> outer LEDs (0 and 7) turn Amber on flash phase while middle stays Green
        px = disp.update_walk_state(
            "ARMED", controller_connected=True, gait_mode="tripod", warn_battery=True, now=0.0
        )
        assert px[0][0] == 255 and px[7][0] == 255
        assert px[3][1] > px[3][0]

        # Fault override -> bright flashing red on flash-on phase
        px = disp.update_walk_state("DISARMED", fault_active=True, now=0.0)
        assert all(r == 255 and g == 0 and b == 0 for r, g, b, _ in px)

        # Scan 18/18 -> all green; Scan 9/18 -> half amber + half red
        px_ok = disp.update_scan(18, 18, finished=True)
        assert all(g > 150 and r == 0 for r, g, b, _ in px_ok)
        px_bad = disp.update_scan(9, 18, finished=True)
        assert px_bad[0][0] == 255 and px_bad[0][1] > 0  # amber
        assert px_bad[-1][0] == 255 and px_bad[-1][1] == 0  # red

        # Closing context manager must clear all 8 LEDs cleanly
    assert backend.show_count >= 10
    assert all((r, g, b) == (0, 0, 0) for r, g, b, _ in backend.last_pixels)

    # 3. Default-ON config + disable overrides (--no-leds, HEXAPOD_NO_LEDS=1, dry_run, config flag)
    assert pi_config.ENABLE_BLINKT_LEDS is True
    assert pi_blinkt.resolve_leds_enabled(default_enabled=True, env={}) is True
    assert pi_blinkt.resolve_leds_enabled(default_enabled=False, env={}) is False
    assert pi_blinkt.resolve_leds_enabled(default_enabled=True, no_leds_flag=True, env={}) is False
    assert pi_blinkt.resolve_leds_enabled(default_enabled=True, dry_run=True, env={}) is False
    assert pi_blinkt.resolve_leds_enabled(default_enabled=True, env={"HEXAPOD_NO_LEDS": "1"}) is False
    assert pi_blinkt.resolve_leds_enabled(default_enabled=True, env={"HEXAPOD_NO_LEDS": "true"}) is False
    assert pi_blinkt.resolve_leds_enabled(default_enabled=True, env={"HEXAPOD_NO_LEDS": "0"}) is True


def test_blinkt_walk_runtime_and_stand_integration() -> None:
    """Verify WalkRuntime and stand.py push live status updates to BlinktStatusDisplay."""
    from pi import blinkt_status as pi_blinkt
    from pi import stand as pi_stand

    # 1. WalkRuntime integration
    backend = pi_blinkt.NullBlinktBackend()
    disp = pi_blinkt.BlinktStatusDisplay(backend=backend, brightness=0.15, min_refresh_s=0.0)
    bus = pi_bus.VirtualServoBus(voltage_v=12.1, temp_c=35.0)
    bus.open()
    ctrl = MockController(connected=True)
    cal = pi_bus.CalibrationMap.from_file(PI_DIR / "calibration.example.json")
    rt = pi_walk.WalkRuntime(
        bus=bus,
        controller=ctrl,
        calibration=cal,
        arm_ramp_s=0.1,
        telemetry_poll_interval=100,
        output_fn=lambda _: None,
        status_leds=disp,
    )
    rt.initialize_safe_state()
    assert backend.show_count >= 1

    # Arm -> should transition through ARMING (Amber) to ARMED (Green)
    ctrl.push_event("arm")
    for _ in range(8):
        rt.step(0.02)
    assert rt.state == pi_walk.STATE_ARMED
    assert all(g > r for r, g, b, _ in backend.last_pixels)

    # E-Stop -> should immediately latch fault and push red flash
    ctrl.push_event("estop")
    rt.step(0.02)
    assert rt.state == pi_walk.STATE_DISARMED
    assert rt._fault_active is True

    # 2. stand.py integration
    stand_backend = pi_blinkt.NullBlinktBackend()
    stand_disp = pi_blinkt.BlinktStatusDisplay(
        backend=stand_backend, brightness=0.15, min_refresh_s=0.0
    )
    pi_stand.move_smoothly_to_pose(
        bus=bus,
        calibration=cal,
        target_q18=pi_stand.pose_angles_rad("stand"),
        duration_s=0.1,
        rate_hz=50.0,
        sleep_fn=lambda _: None,
        output_fn=lambda _: None,
        status_leds=stand_disp,
    )
    assert stand_backend.show_count >= 2
    # Final holding state should be calm Mint-Green
    assert all(g > r and g > b for r, g, b, _ in stand_backend.last_pixels)
    bus.close()


# ---------------------------------------------------------------------------
# 10. Choreographed Tricks & LT/RT Trigger Button Combos
# ---------------------------------------------------------------------------
def test_trick_button_combos_and_estop_priority() -> None:
    """Verify Hold LT/RT + A/X/Y/View emits trick events while B always stays E-Stop."""
    caps = {
        pi_xbox.ABS_X: (-32768, 32767),
        pi_xbox.ABS_Y: (-32768, 32767),
        pi_xbox.ABS_RX: (-32768, 32767),
        pi_xbox.ABS_RY: (-32768, 32767),
        pi_xbox.ABS_Z: (0, 255),
        pi_xbox.ABS_RZ: (0, 255),
    }
    mapper = pi_xbox.AxisMapper(caps)
    st = pi_xbox.ControllerState(connected=True)

    # Without trigger -> normal gait events
    assert mapper.process_event(pi_xbox.EV_KEY, pi_xbox.BTN_A, 1, st) == "gait_tripod"
    assert mapper.process_event(pi_xbox.EV_KEY, pi_xbox.BTN_X, 1, st) == "gait_wave"
    assert mapper.process_event(pi_xbox.EV_KEY, pi_xbox.BTN_Y, 1, st) == "gait_ripple"
    assert mapper.process_event(pi_xbox.EV_KEY, pi_xbox.BTN_SELECT, 1, st) == "toggle_pose"
    st.pop_events()

    # Hold LT -> trick combos, EXCEPT B must STILL trigger estop!
    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_Z, 255, st)
    assert st.lt == pytest.approx(1.0)
    assert mapper.process_event(pi_xbox.EV_KEY, pi_xbox.BTN_A, 1, st) == "trick_wave_hello"
    assert mapper.process_event(pi_xbox.EV_KEY, pi_xbox.BTN_X, 1, st) == "trick_bow"
    assert mapper.process_event(pi_xbox.EV_KEY, pi_xbox.BTN_Y, 1, st) == "trick_dance"
    assert mapper.process_event(pi_xbox.EV_KEY, pi_xbox.BTN_SELECT, 1, st) == "trick_stretch"
    assert mapper.process_event(pi_xbox.EV_KEY, pi_xbox.BTN_B, 1, st) == "estop"

    # Release LT, hold RT -> RT is dedicated to Camera Look/Aim mode (does NOT steal face buttons from normal gaits)
    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_Z, 0, st)
    mapper.process_event(pi_xbox.EV_ABS, pi_xbox.ABS_RZ, 255, st)
    assert st.rt == pytest.approx(1.0)
    assert mapper.process_event(pi_xbox.EV_KEY, pi_xbox.BTN_A, 1, st) == "gait_tripod"
    assert mapper.process_event(pi_xbox.EV_KEY, pi_xbox.BTN_B, 1, st) == "estop"

    # Keyboard 5/6/7/8 also emit all 4 trick events
    kb = pi_xbox.KeyboardControllerReader()
    for ch in ("5", "6", "7", "8"):
        kb.feed_key(ch)
    assert kb.poll().events == ["trick_wave_hello", "trick_bow", "trick_dance", "trick_stretch"]


def test_all_tricks_smooth_bounds_and_walk_runtime_integration() -> None:
    """Verify all 4 tricks stay within physical joint limits, have smooth velocity, and integrate cleanly."""
    from pi import blinkt_status as pi_blinkt
    from pi import tricks as pi_tricks

    base_targets = pi_kin.neutral_foot_targets_body(body_height_m=0.084, stance_radius_scale=0.90)
    stand_q = pi_kin.solve_all_legs(base_targets, clamp=True)
    c_lo, c_hi = pi_config.KINEMATICS.coxa_limits_rad
    f_lo, f_hi = pi_config.KINEMATICS.femur_limits_rad
    t_lo, t_hi = pi_config.KINEMATICS.tibia_limits_rad

    runner = pi_tricks.TrickRunner()
    dt = 0.02
    for trick_name in pi_tricks.VALID_TRICKS:
        runner.start(trick_name, base_targets, current_q18=stand_q)
        prev_q = list(stand_q)
        max_delta = 0.0
        max_dev = 0.0
        steps = 0
        while runner.active and steps < 500:
            q, done = runner.step(dt)
            assert len(q) == 18
            for leg_i in range(6):
                assert c_lo - 1e-6 <= q[3 * leg_i + 0] <= c_hi + 1e-6
                assert f_lo - 1e-6 <= q[3 * leg_i + 1] <= f_hi + 1e-6
                assert t_lo - 1e-6 <= q[3 * leg_i + 2] <= t_hi + 1e-6
            step_delta = max(abs(a - b) for a, b in zip(q, prev_q))
            max_delta = max(max_delta, step_delta)
            max_dev = max(max_dev, max(abs(a - b) for a, b in zip(q, stand_q)))
            prev_q = q
            steps += 1
        assert not runner.active, f"Trick '{trick_name}' did not finish within 10 s"
        assert max_dev > 0.12, f"Trick '{trick_name}' barely moved (max_dev={max_dev:.3f} rad)"
        assert max_delta < 0.09, f"Trick '{trick_name}' had abrupt jump: {max_delta:.3f} rad/tick"
        # Final frame returns smoothly to standing pose
        assert max(abs(a - b) for a, b in zip(prev_q, stand_q)) < 1e-3

    # End-to-end WalkRuntime integration: trigger wave_hello -> rainbow Blinkt! -> stick smoothly cancels
    backend = pi_blinkt.NullBlinktBackend()
    disp = pi_blinkt.BlinktStatusDisplay(backend=backend, brightness=0.15, min_refresh_s=0.0)
    bus = pi_bus.VirtualServoBus(voltage_v=12.1, temp_c=35.0)
    bus.open()
    ctrl = MockController(connected=True)
    cal = pi_bus.CalibrationMap.from_file(PI_DIR / "calibration.example.json")
    rt = pi_walk.WalkRuntime(
        bus=bus,
        controller=ctrl,
        calibration=cal,
        arm_ramp_s=0.1,
        telemetry_poll_interval=100,
        output_fn=lambda _: None,
        status_leds=disp,
    )
    rt.initialize_safe_state()
    ctrl.push_event("arm")
    for _ in range(8):
        rt.step(dt)
    assert rt.state == pi_walk.STATE_ARMED

    ctrl.push_event("trick_wave_hello")
    rt.step(dt)
    assert rt.tricks.active and rt.tricks.name == "wave_hello"
    assert "Trick:wave_hello" in rt.format_status_line()
    # Rainbow LEDs have multiple distinct hues across the 8 pixels
    assert len({(r, g, b) for r, g, b, _ in backend.last_pixels}) >= 4

    # Moving stick cancels cleanly over ~0.55 s back to walking
    ctrl.state.ly = -0.8
    for _ in range(35):
        rt.step(dt)
    assert not rt.tricks.active
    assert rt.state == pi_walk.STATE_ARMED
    bus.close()


# ---------------------------------------------------------------------------
# 11. Boot Autostart Config Gate (pi/autostart.conf + pi/run.sh --autostart)
# ---------------------------------------------------------------------------
def test_boot_autostart_config_and_early_exit(tmp_path: Path) -> None:
    """Verify pi/autostart.conf defaults to AUTOSTART=true and run.sh --autostart exits 0 early when false."""
    conf_path = PI_DIR / "autostart.conf"
    run_sh = PI_DIR / "run.sh"
    setup_sh = PI_DIR / "setup_pi.sh"
    assert conf_path.exists(), "Missing pi/autostart.conf"
    assert "AUTOSTART=true" in conf_path.read_text(encoding="utf-8")
    assert "hexapod-walk.service" in setup_sh.read_text(encoding="utf-8")
    assert "run.sh --autostart" in setup_sh.read_text(encoding="utf-8")

    # 1. AUTOSTART=false -> exits 0 immediately without touching .venv or serial hardware
    conf_false = tmp_path / "autostart_false.conf"
    conf_false.write_text("# comment\nAUTOSTART=false\nEXTRA_ARGS=\"--dry-run\"\n", encoding="utf-8")
    res = subprocess.run(
        ["bash", str(run_sh), "--autostart", "--config", str(conf_false)],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert res.returncode == 0, f"run.sh --autostart should exit 0 when AUTOSTART=false:\n{res.stderr}"
    assert "exiting early" in res.stdout.lower()

    # 2. Case-insensitive AUTOSTART=False also exits 0 early
    conf_upper = tmp_path / "autostart_upper.conf"
    conf_upper.write_text("  AUTOSTART=False  # disabled for bench work\n", encoding="utf-8")
    res2 = subprocess.run(
        ["bash", str(run_sh), "--autostart", "--config", str(conf_upper)],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert res2.returncode == 0
    assert "exiting early" in res2.stdout.lower()

    # 3. AUTOSTART=true proceeds past the config gate (reaches .venv check when .venv isn't created on laptop)
    conf_true = tmp_path / "autostart_true.conf"
    conf_true.write_text("AUTOSTART=true\nEXTRA_ARGS=\"--dry-run --scan\"\n", encoding="utf-8")
    res3 = subprocess.run(
        ["bash", str(run_sh), "--autostart", "--config", str(conf_true)],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert "AUTOSTART=true" in res3.stdout
    assert "exiting early" not in res3.stdout.lower()


# ---------------------------------------------------------------------------
# 12. USB Camera Snapshot & Focus-Check Utility (pi/test_camera.py)
# ---------------------------------------------------------------------------
def test_camera_utility_commands_and_scp_output(tmp_path: Path) -> None:
    """Verify pi/test_camera.py command builders, scp printout, and dry-run CLI."""
    from pi import test_camera as pi_cam

    out = tmp_path / "focus.jpg"
    fs_cmd = pi_cam.build_capture_command("fswebcam", "/dev/hexapod_cam", out, width=1280, height=720, warmup_frames=10)
    assert fs_cmd[0] == "fswebcam" and "/dev/hexapod_cam" in fs_cmd and "1280x720" in fs_cmd and str(out) in fs_cmd

    ff_cmd = pi_cam.build_capture_command("ffmpeg", "/dev/video0", out, width=640, height=480, warmup_frames=5)
    assert ff_cmd[0] == "ffmpeg" and "video4linux2" in ff_cmd and "640x480" in ff_cmd and str(out) in ff_cmd

    v4l_cmd = pi_cam.build_capture_command("v4l2-ctl", "/dev/hexapod_cam", out)
    assert v4l_cmd[0] == "v4l2-ctl" and f"--stream-to={out}" in v4l_cmd

    scp_line = pi_cam.format_scp_command(Path("/home/paul/Documents/hexapod/pi/camera_test.jpg"), user="paul", host="hexapod")
    assert scp_line == "scp paul@hexapod.local:/home/paul/Documents/hexapod/pi/camera_test.jpg ~/Desktop/ && open ~/Desktop/camera_test.jpg"

    rc = pi_cam.main(["--dry-run", "--device", "/dev/hexapod_cam", "--out", str(out)])
    assert rc == 0


def test_rt_camera_look_mode_smooth_aim_and_recenter() -> None:
    """Verify Hold RT + stick smoothly aims front nose without walking and recenters on release."""
    from pi import blinkt_status as pi_blinkt

    backend = pi_blinkt.NullBlinktBackend()
    disp = pi_blinkt.BlinktStatusDisplay(backend=backend, brightness=0.15, min_refresh_s=0.0)
    bus = pi_bus.VirtualServoBus(voltage_v=12.1, temp_c=35.0)
    bus.open()
    ctrl = MockController(connected=True)
    cal = pi_bus.CalibrationMap.from_file(PI_DIR / "calibration.example.json")
    rt = pi_walk.WalkRuntime(
        bus=bus,
        controller=ctrl,
        calibration=cal,
        arm_ramp_s=0.1,
        telemetry_poll_interval=100,
        output_fn=lambda _: None,
        status_leds=disp,
    )
    rt.initialize_safe_state()
    ctrl.push_event("arm")
    dt = 0.02
    for _ in range(8):
        rt.step(dt)
    assert rt.state == pi_walk.STATE_ARMED
    assert not rt.look_active

    # Hold RT + push Left Stick UP & LEFT -> nose pitches UP (negative pitch_rad) and pans LEFT (positive yaw_rad), zero walk velocity!
    ctrl.state.rt = 1.0
    ctrl.state.ly = -1.0
    ctrl.state.lx = -1.0
    for _ in range(30):
        rt.step(dt)
    assert rt.look_active
    assert rt.vx_cmd == 0.0 and rt.vy_cmd == 0.0 and rt.wz_cmd == 0.0
    assert rt.look_pitch_rad == pytest.approx(-pi_walk.LOOK_MAX_PITCH_RAD, abs=1e-3)
    assert rt.look_yaw_rad == pytest.approx(+pi_walk.LOOK_MAX_YAW_RAD, abs=1e-3)
    assert "Look:" in rt.format_status_line()
    # Blinkt! shows cool-white headlight center LEDs
    assert backend.last_pixels[3][0] >= 150 and backend.last_pixels[3][2] >= 240

    # Release RT -> smoothly slews back to level (0, 0) and exits look_active
    ctrl.state.rt = 0.0
    ctrl.state.ly = 0.0
    ctrl.state.lx = 0.0
    for _ in range(35):
        rt.step(dt)
    assert not rt.look_active
    assert abs(rt.look_pitch_rad) < 1e-6 and abs(rt.look_yaw_rad) < 1e-6
    bus.close()


# ---------------------------------------------------------------------------
# 13. Bulletproof Shutdown Torque-Off, Single-Instance Lock & Faster Ripple
# ---------------------------------------------------------------------------
def test_sts3215_torque_off_redundant_packets_and_hardware_drain() -> None:
    """Verify set_torque_all(False) sends redundant broadcast + SYNC_WRITE torque-off & zero RAM limit."""
    mock_ser = MockHalfDuplexSerial(telemetry_by_id={})
    bus = pi_bus.STS3215Bus(port="mock://serial", serial_obj=mock_ser)
    sleeps: List[float] = []

    bus.set_torque_all(False, sleep_fn=sleeps.append)

    # Expect 5 packets: bcast(TQ=0), sync(TQ=0), sync(TQ_LIMIT=0), bcast(TQ=0), sync(TQ=0)
    assert len(mock_ser.written) == 5
    bcast_off = pi_bus.build_write_packet(pi_bus.BROADCAST_ID, pi_bus.REG_TORQUE_ENABLE, [0])
    sync_off = pi_bus.build_sync_write_packet(pi_bus.REG_TORQUE_ENABLE, {sid: [0] for sid in range(1, 19)})
    sync_zero_lim = pi_bus.build_sync_write_packet(
        pi_bus.REG_TORQUE_LIMIT_RAM, {sid: [0, 0] for sid in range(1, 19)}
    )
    assert mock_ser.written == [bcast_off, sync_off, sync_zero_lim, bcast_off, sync_off]
    # Injected mock serial (_owns_serial=False) skips real-time sleeps
    assert sleeps == []

    # When owning a real hardware serial port (_owns_serial=True), inter-burst & TX-drain sleeps run
    mock_ser.written.clear()
    bus._owns_serial = True
    bus.set_torque_all(False, sleep_fn=sleeps.append)
    assert len(mock_ser.written) == 5
    assert sleeps == [pytest.approx(0.010), pytest.approx(0.020)]


def test_single_instance_lock_prevents_duplicate_walk_processes(tmp_path: Path) -> None:
    """Verify SingleInstanceLock blocks a second hardware walk.py and reports holder PID."""
    lock_file = tmp_path / "hexapod-walk.lock"
    lock1 = pi_walk.SingleInstanceLock(lock_file)
    lock2 = pi_walk.SingleInstanceLock(lock_file)

    assert lock1.acquire() is True
    assert lock1.holder_pid == os.getpid()

    # Second concurrent acquisition must fail immediately and report holder PID
    assert lock2.acquire() is False
    assert lock2.holder_pid == os.getpid()

    # Once released, another instance can cleanly acquire it
    lock1.release()
    assert lock2.acquire() is True
    lock2.release()


def test_faster_ripple_gait_cadence_and_mid_ripple_shutdown_disarm() -> None:
    """Verify ripple/tripod speed profiles, stance preload, and immediate shutdown disarm."""
    assert pi_gait._GAIT_PROFILES["tripod"][2] == pytest.approx(0.72)
    assert pi_gait._GAIT_PROFILES["tripod"][3] == pytest.approx(1.40)
    assert pi_gait._GAIT_PROFILES["tripod"][4] == pytest.approx(0.095)
    assert pi_gait._GAIT_PROFILES["ripple"][2] == pytest.approx(0.72)
    assert hex_gait._GAIT_PROFILES["ripple"][2] == pytest.approx(0.72)
    assert pi_gait._GAIT_PROFILES["ripple"][3] == pytest.approx(0.80)
    assert pi_gait._GAIT_PROFILES["ripple"][4] == pytest.approx(0.054)
    assert hex_gait._GAIT_PROFILES["ripple"][4] == pytest.approx(0.054)
    assert pi_config.MAX_VX_M_S == pytest.approx(0.240)
    assert pi_config.MAX_VY_M_S == pytest.approx(0.140)
    assert pi_config.MAX_WZ_RAD_S == pytest.approx(1.25)
    assert pi_config.DEFAULT_TORQUE_PCT == 75
    assert pi_config.DEFAULT_ACCELERATION == 120
    assert pi_config.DEFAULT_STANCE_PRELOAD_M == pytest.approx(0.004)
    assert pi_config.DEFAULT_STEP_HEIGHT_M == pytest.approx(0.015)

    bus = pi_bus.VirtualServoBus(voltage_v=12.1, temp_c=35.0)
    bus.open()
    ctrl = MockController(connected=True)
    cal = pi_bus.CalibrationMap.from_file(PI_DIR / "calibration.example.json")
    rt = pi_walk.WalkRuntime(
        bus=bus,
        controller=ctrl,
        calibration=cal,
        arm_ramp_s=0.1,
        telemetry_poll_interval=100,
        output_fn=lambda _: None,
    )
    rt.initialize_safe_state()
    ctrl.push_event("arm")
    for _ in range(8):
        rt.step(0.02)
    assert rt.state == pi_walk.STATE_ARMED
    assert bus.torque_enabled is True
    assert bus.torque_pct == 75
    assert bus.acceleration == 120

    # Enter ripple gait and walk actively
    ctrl.push_event("gait_ripple")
    ctrl.set_axes(ly=-1.0)
    for _ in range(25):
        rt.step(0.02)
    assert rt.gait.params.mode == "ripple"
    assert rt.gait.params.cycle_freq_hz == pytest.approx(0.72)
    assert rt.vx_cmd > 0.0
    assert min(rt.gait._foot_z_lift.values()) < -0.002

    # Simulate shutdown mid-ripple -> torque must cut OFF and velocities zero immediately
    rt.disarm(reason="Shutdown")
    assert rt.state == pi_walk.STATE_DISARMED
    assert bus.torque_enabled is False
    assert bus.torque_events[-1] is False
    assert rt.vx_cmd == 0.0 and rt.vy_cmd == 0.0 and rt.wz_cmd == 0.0
    bus.close()


# ---------------------------------------------------------------------------
# 14. Optional 95A TPU Shoes Flag (Default OFF in config.py)
# ---------------------------------------------------------------------------
def test_tpu_shoes_optional_flag_defaults_off_and_updates_kinematics(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ENABLE_TPU_SHOES config/CLI/env resolution works and bare vs TPU IK/heights switch cleanly."""
    assert isinstance(pi_config.ENABLE_TPU_SHOES, bool)

    # Precedence: CLI flag > HEXAPOD_TPU_SHOES env > config default
    monkeypatch.delenv("HEXAPOD_TPU_SHOES", raising=False)
    assert pi_config.resolve_tpu_shoes_enabled(default_enabled=False) is False
    assert pi_config.resolve_tpu_shoes_enabled(default_enabled=False, tpu_shoes_flag=True) is True
    assert pi_config.resolve_tpu_shoes_enabled(default_enabled=True, tpu_shoes_flag=False) is False

    monkeypatch.setenv("HEXAPOD_TPU_SHOES", "1")
    assert pi_config.resolve_tpu_shoes_enabled(default_enabled=False) is True
    assert pi_config.resolve_tpu_shoes_enabled(default_enabled=False, tpu_shoes_flag=False) is False

    monkeypatch.setenv("HEXAPOD_TPU_SHOES", "false")
    assert pi_config.resolve_tpu_shoes_enabled(default_enabled=True) is False
    assert pi_config.resolve_tpu_shoes_enabled(default_enabled=False, tpu_shoes_flag=True) is True

    # CLI parser flags: omitted -> None, --tpu-shoes -> True, --no-tpu-shoes -> False
    parser = pi_walk.build_arg_parser()
    assert parser.parse_args([]).tpu_shoes is None
    assert parser.parse_args(["--tpu-shoes"]).tpu_shoes is True
    assert parser.parse_args(["--no-tpu-shoes"]).tpu_shoes is False

    # Bare vs TPU-shoed WalkRuntime profiles, IK & D-pad height clamps
    cal = pi_bus.CalibrationMap.from_file(PI_DIR / "calibration.example.json")

    bus_bare = pi_bus.VirtualServoBus(voltage_v=12.1, temp_c=35.0)
    bus_bare.open()
    ctrl_bare = MockController(connected=True)
    rt_bare = pi_walk.WalkRuntime(
        bus=bus_bare, controller=ctrl_bare, calibration=cal, arm_ramp_s=0.1, output_fn=lambda _: None, tpu_shoes=False
    )
    assert rt_bare.tpu_shoes is False
    assert rt_bare.foot_profile.l_tibia_mm == pytest.approx(94.0)
    assert rt_bare.gait.params.body_height == pytest.approx(0.078)
    assert rt_bare.gait.params.l_tibia_m == pytest.approx(0.094)

    bus_tpu = pi_bus.VirtualServoBus(voltage_v=12.1, temp_c=35.0)
    bus_tpu.open()
    ctrl_tpu = MockController(connected=True)
    rt_tpu = pi_walk.WalkRuntime(
        bus=bus_tpu, controller=ctrl_tpu, calibration=cal, arm_ramp_s=0.1, output_fn=lambda _: None, tpu_shoes=True
    )
    assert rt_tpu.tpu_shoes is True
    assert rt_tpu.foot_profile.l_tibia_mm == pytest.approx(104.0)
    assert rt_tpu.gait.params.body_height == pytest.approx(0.084)
    assert rt_tpu.gait.params.l_tibia_m == pytest.approx(0.104)

    # Bare tibia FK/IK round-trip at 94 mm matches within 1e-9 rad
    q_test = (math.radians(10.0), math.radians(18.0), math.radians(-102.0))
    p_bare = pi_kin.forward_kinematics_leg(*q_test, l_tibia_m=0.094)
    q_back = pi_kin.inverse_kinematics_leg(p_bare, clamp=False, l_tibia_m=0.094)
    assert max(abs(a - b) for a, b in zip(q_test, q_back)) < 1e-9

    # D-pad height clamps respect active profile (bare max 96 mm vs TPU max 104 mm)
    for _ in range(12):
        ctrl_bare.push_event("height_up")
        ctrl_tpu.push_event("height_up")
        rt_bare.step(0.02)
        rt_tpu.step(0.02)
    assert rt_bare.gait.params.body_height == pytest.approx(0.096)
    assert rt_tpu.gait.params.body_height == pytest.approx(0.104)

    for _ in range(20):
        ctrl_bare.push_event("height_down")
        ctrl_tpu.push_event("height_down")
        rt_bare.step(0.02)
        rt_tpu.step(0.02)
    assert rt_bare.gait.params.body_height == pytest.approx(0.056)
    assert rt_tpu.gait.params.body_height == pytest.approx(0.062)

    bus_bare.close()
    bus_tpu.close()


def test_gait_and_mode_transitions_have_no_twitch_or_stale_pose_snaps() -> None:
    """Verify stopping mid-stride, switching gaits, exiting pose, and RT look stay smooth (< 5.0 deg/tick)."""
    bus = pi_bus.VirtualServoBus(voltage_v=12.1, temp_c=35.0)
    bus.open()
    ctrl = MockController(connected=True)
    cal = pi_bus.CalibrationMap.from_file(PI_DIR / "calibration.example.json")
    rt = pi_walk.WalkRuntime(
        bus=bus,
        controller=ctrl,
        calibration=cal,
        arm_ramp_s=0.1,
        telemetry_poll_interval=100,
        output_fn=lambda _: None,
    )
    rt.initialize_safe_state()
    ctrl.push_event("arm")
    for _ in range(8):
        rt.step(0.02)
    assert rt.state == pi_walk.STATE_ARMED
    prev = list(rt._last_cmd_q18)

    def _run_and_assert_smooth(label: str, steps: int, max_deg: float = 5.0) -> None:
        nonlocal prev
        worst = 0.0
        for _ in range(steps):
            rt.step(0.02)
            q = list(rt._last_cmd_q18)
            worst = max(worst, max(abs(a - b) for a, b in zip(q, prev)) * 57.29577951308232)
            prev = q
        assert worst < max_deg, f"Transition '{label}' snapped {worst:.2f} deg in one tick (limit {max_deg})"

    # Walk -> stop mid-swing -> wait (phase must stay frozen!) -> resume
    ctrl.set_axes(ly=-1.0)
    _run_and_assert_smooth("walk tripod", 35)
    ctrl.set_axes(ly=0.0)
    _run_and_assert_smooth("stop mid-stride", 30)
    phase_at_rest = rt.gait.phase
    _run_and_assert_smooth("idle rest", 40)
    assert rt.gait.phase == pytest.approx(phase_at_rest), "Gait phase must freeze while stopped"
    ctrl.set_axes(ly=-1.0)
    _run_and_assert_smooth("resume walk", 35)

    # Switch to ripple mid-walk, then toggle pose ON & OFF, then walk -> RT Look -> release
    ctrl.push_event("gait_ripple")
    _run_and_assert_smooth("tripod -> ripple", 40)
    ctrl.set_axes(ly=0.0)
    ctrl.push_event("toggle_pose")
    _run_and_assert_smooth("ripple -> pose", 50)
    ctrl.push_event("toggle_pose")
    _run_and_assert_smooth("pose -> stand", 30)
    ctrl.push_event("gait_tripod")
    ctrl.set_axes(ly=-1.0)
    _run_and_assert_smooth("stand -> walk", 30)
    ctrl.state.rt = 1.0
    ctrl.set_axes(ly=-1.0, lx=-1.0)
    _run_and_assert_smooth("walk -> RT look", 30)
    ctrl.state.rt = 0.0
    ctrl.set_axes(ly=0.0, lx=0.0)
    _run_and_assert_smooth("RT look -> release", 35)
    bus.close()
