#!/usr/bin/env python3
"""Main 50 Hz Raspberry Pi 5 walking & dual-claw runtime for the 24-DOF Crab Robot.

Self-contained pure-Python runtime (zero NumPy/SciPy/MuJoCo/Rich).

Usage:
    python3 walk.py                              # Normal Xbox controller 6-leg walk + dual claws
    python3 walk.py --scan                       # Scan all 24 STS3215 servos & exit
    python3 walk.py --keyboard                   # Walk over SSH using keyboard fallback
    python3 walk.py --dry-run --scan             # Bench-test without hardware serial port
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

if not __package__:
    _HERE = str(Path(__file__).resolve().parent)
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    from config import (
        ARM_RAMP_DURATION_S,
        CLAW,
        CUTOFF_TEMP_C,
        CUTOFF_VOLTAGE_V,
        DEFAULT_ACCELERATION,
        DEFAULT_BAUDRATE,
        DEFAULT_RATE_HZ,
        DEFAULT_SPEED_INDEX,
        DEFAULT_STANCE_PRELOAD_M,
        DEFAULT_STANCE_SCALE,
        DEFAULT_STEP_HEIGHT_M,
        DEFAULT_TORQUE_PCT,
        ENABLE_BLINKT_LEDS,
        ENABLE_TPU_SHOES,
        FAULT_CONSECUTIVE_LIMIT,
        FootProfile,
        HEIGHT_STEP_M,
        KINEMATICS,
        LINEAR_SLEW_M_S2,
        MAX_VX_M_S,
        MAX_VY_M_S,
        MAX_WZ_RAD_S,
        NUM_SERVOS,
        SERVO_SLOTS,
        SPEED_PRESETS,
        TELEMETRY_POLL_INTERVAL_TICKS,
        WALK_LEG_NAMES,
        WARN_TEMP_C,
        WARN_VOLTAGE_V,
        YAW_SLEW_RAD_S2,
        get_foot_profile,
        resolve_tpu_shoes_enabled,
    )
    from blinkt_status import BlinktStatusDisplay, resolve_leds_enabled
    from gait import GaitController, GaitParams
    from kinematics import claw_angle_rad_to_pinch, crab_ready_claw_angles, solve_all_limbs
    from servo_bus import CalibrationMap, STS3215Bus, VirtualServoBus
    from tricks import TRICK_LABELS, TrickRunner
    from xbox_controller import ControllerState, KeyboardControllerReader, XboxControllerReader
else:
    from .config import (
        ARM_RAMP_DURATION_S,
        CLAW,
        CUTOFF_TEMP_C,
        CUTOFF_VOLTAGE_V,
        DEFAULT_ACCELERATION,
        DEFAULT_BAUDRATE,
        DEFAULT_RATE_HZ,
        DEFAULT_SPEED_INDEX,
        DEFAULT_STANCE_PRELOAD_M,
        DEFAULT_STANCE_SCALE,
        DEFAULT_STEP_HEIGHT_M,
        DEFAULT_TORQUE_PCT,
        ENABLE_BLINKT_LEDS,
        ENABLE_TPU_SHOES,
        FAULT_CONSECUTIVE_LIMIT,
        FootProfile,
        HEIGHT_STEP_M,
        KINEMATICS,
        LINEAR_SLEW_M_S2,
        MAX_VX_M_S,
        MAX_VY_M_S,
        MAX_WZ_RAD_S,
        NUM_SERVOS,
        SERVO_SLOTS,
        SPEED_PRESETS,
        TELEMETRY_POLL_INTERVAL_TICKS,
        WALK_LEG_NAMES,
        WARN_TEMP_C,
        WARN_VOLTAGE_V,
        YAW_SLEW_RAD_S2,
        get_foot_profile,
        resolve_tpu_shoes_enabled,
    )
    from .blinkt_status import BlinktStatusDisplay, resolve_leds_enabled
    from .gait import GaitController, GaitParams
    from .kinematics import claw_angle_rad_to_pinch, crab_ready_claw_angles, solve_all_limbs
    from .servo_bus import CalibrationMap, STS3215Bus, VirtualServoBus
    from .tricks import TRICK_LABELS, TrickRunner
    from .xbox_controller import ControllerState, KeyboardControllerReader, XboxControllerReader

STATE_DISARMED = "DISARMED"
STATE_ARMING = "ARMING"
STATE_ARMED = "ARMED"

# Crab Claw Aim mode (Hold LB while armed: walking velocity smoothly zeroes;
# Left Stick aims Left Claw CL yaw/pitch, Right Stick aims Right Claw CR yaw/pitch;
# claws smoothly HOLD their aimed pose on LB release so you can carry objects while walking!)
CLAW_AIM_RATE_RAD_S: float = 1.25          # ~71.6 deg/s smooth claw aim rate
CLAW_AIM_MIN_PITCH_RAD: float = -0.383972  # -22 deg (reaches down toward floor objects)
CLAW_AIM_MAX_PITCH_RAD: float = 1.308997   # +75 deg (full femur upper limit)
CLAW_DOUBLE_TAP_WINDOW_S: float = 0.45     # Double-tap LB within 0.45 s to recenter claws

TRICK_EVENT_MAP: Dict[str, str] = {
    "trick_claw_clack": "claw_clack",
    "trick_threat_display": "threat_display",
    "trick_dance": "dance",
    "trick_scoop_lift": "scoop_lift",
}


def default_serial_port() -> str:
    """Return ``/dev/crab_servos`` or ``/dev/hexapod_servos`` if present, else ``/dev/ttyACM0``."""
    for cand in ("/dev/crab_servos", "/dev/hexapod_servos"):
        if Path(cand).exists():
            return cand
    return "/dev/ttyACM0"


DEFAULT_LOCK_PATH: Path = Path(tempfile.gettempdir()) / "crab-walk.lock"


def find_other_walk_pids(my_pid: Optional[int] = None) -> list[int]:
    """Scan Linux ``/proc`` for any other live hardware ``walk.py`` instance."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return []
    me = os.getpid() if my_pid is None else int(my_pid)
    others: list[int] = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == me:
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        parts = [p for p in raw.decode("utf-8", errors="ignore").split("\x00") if p]
        if not parts:
            continue
        if any(Path(arg).name == "walk.py" for arg in parts) and "--dry-run" not in parts:
            others.append(pid)
    return sorted(others)


class SingleInstanceLock:
    """Non-blocking POSIX file lock preventing two ``walk.py`` processes from sharing the bus."""

    def __init__(self, path: Path | str = DEFAULT_LOCK_PATH, *, check_proc: bool = True) -> None:
        self.path = Path(path)
        self._check_proc = bool(check_proc)
        self._fd: Optional[int] = None
        self.holder_pid: Optional[int] = None

    def acquire(self) -> bool:
        if self._check_proc:
            other_pids = find_other_walk_pids()
            if other_pids:
                self.holder_pid = other_pids[0]
                return False
        if fcntl is None:
            return True
        if self._fd is not None:
            return True

        flags = os.O_CREAT | os.O_RDWR
        try:
            fd = os.open(str(self.path), flags, 0o666)
        except OSError:
            fallback = Path(tempfile.gettempdir()) / f"crab-walk-{os.getuid()}.lock"
            self.path = fallback
            fd = os.open(str(self.path), flags, 0o666)

        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            try:
                raw = os.pread(fd, 64, 0).decode("ascii", errors="ignore").strip()
                self.holder_pid = int(raw) if raw.isdigit() else None
            except OSError:
                self.holder_pid = None
            os.close(fd)
            return False

        self._fd = fd
        self.holder_pid = os.getpid()
        try:
            os.ftruncate(fd, 0)
            os.pwrite(fd, f"{os.getpid()}\n".encode("ascii"), 0)
        except OSError:
            pass
        return True

    def release(self) -> None:
        if self._fd is not None:
            fd = self._fd
            self._fd = None
            try:
                if fcntl is not None:
                    fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self) -> "SingleInstanceLock":
        if not self.acquire():
            raise RuntimeError(f"Lock already held by PID {self.holder_pid}")
        return self

    def __exit__(self, *args) -> None:
        self.release()


def _slew_limit(current: float, target: float, max_delta: float) -> float:
    delta = target - current
    if delta > max_delta:
        return current + max_delta
    if delta < -max_delta:
        return current - max_delta
    return target


class WalkRuntime:
    """50 Hz 24-DOF Crab Robot walking + dual-claw controller and BMS/safety state machine.

    States:
      - ``DISARMED``: Torque OFF on all 24 servos (safe idle / post E-stop).
      - ``ARMING``  : Torque ON with RAM torque cap + smooth 1.0 s interpolation
                      from current measured positions to neutral standing pose.
      - ``ARMED``   : Live stick-driven 6-leg walking + independent 2x3-DOF front claws
                      (``LT``/``RT`` pinch, ``Hold LB`` aim & hold, ``Hold RB`` tricks),
                      50 Hz single-burst ``SYNC_WRITE``, disconnect safety stop, and
                      round-robin voltage/temperature telemetry protection across IDs 1..24.
    """

    # Front claw indices in the 24-DOF vector: CL = 18..20, CR = 21..23
    _CLAW_Q_INDICES = frozenset((18, 19, 20, 21, 22, 23))

    def __init__(
        self,
        bus,
        controller,
        calibration: Optional[CalibrationMap] = None,
        torque_pct: int = DEFAULT_TORQUE_PCT,
        rate_hz: float = DEFAULT_RATE_HZ,
        acceleration: int = DEFAULT_ACCELERATION,
        arm_ramp_s: float = ARM_RAMP_DURATION_S,
        telemetry_poll_interval: int = TELEMETRY_POLL_INTERVAL_TICKS,
        output_fn: Callable[[str], None] = print,
        status_leds: Optional[BlinktStatusDisplay] = None,
        tpu_shoes: bool = ENABLE_TPU_SHOES,
    ) -> None:
        self.bus = bus
        self.controller = controller
        self.calibration: CalibrationMap = (
            calibration if calibration is not None else CalibrationMap.default()
        )
        self.torque_pct: int = int(torque_pct)
        self.rate_hz: float = float(rate_hz)
        self.acceleration: int = int(acceleration)
        self.arm_ramp_s: float = max(0.05, float(arm_ramp_s))
        self.telemetry_poll_interval: int = max(1, int(telemetry_poll_interval))
        self._output = output_fn
        self.status_leds: Optional[BlinktStatusDisplay] = status_leds
        self.tpu_shoes: bool = bool(tpu_shoes)
        self.foot_profile: FootProfile = get_foot_profile(self.tpu_shoes)

        self.state: str = STATE_DISARMED
        self.speed_presets = SPEED_PRESETS
        self.speed_index: int = DEFAULT_SPEED_INDEX

        self.gait = GaitController(
            GaitParams(
                mode="tripod",
                vx=0.0,
                vy=0.0,
                wz=0.0,
                body_height=self.foot_profile.default_body_height_m,
                step_height=DEFAULT_STEP_HEIGHT_M,
                stance_preload=DEFAULT_STANCE_PRELOAD_M,
                stance_scale=DEFAULT_STANCE_SCALE,
                l_tibia_m=self.foot_profile.l_tibia_m,
                min_body_height=self.foot_profile.min_body_height_m,
                max_body_height=self.foot_profile.max_body_height_m,
            )
        )

        # Slew-limited active velocity commands
        self.vx_cmd: float = 0.0
        self.vy_cmd: float = 0.0
        self.wz_cmd: float = 0.0

        # Front crab claw (CL & CR) aim & proportional pinch state
        self.left_claw_yaw_rad: float = -CLAW.ready_coxa_rad
        self.left_claw_pitch_rad: float = CLAW.ready_femur_rad
        self.right_claw_yaw_rad: float = CLAW.ready_coxa_rad
        self.right_claw_pitch_rad: float = CLAW.ready_femur_rad
        self.left_claw_pinch: float = claw_angle_rad_to_pinch(CLAW.ready_angle_rad)
        self.right_claw_pinch: float = claw_angle_rad_to_pinch(CLAW.ready_angle_rad)
        self._claw_aim_held: bool = False
        self._claw_aim_customized: bool = False
        self._prev_lb: bool = False
        self._lb_tap_timer: float = 1e9
        self._lb_moved_sticks: bool = False

        # Arming ramp, smooth mode-transition blend & encoder tracking state
        self._arm_elapsed: float = 0.0
        self._arm_start_ticks: Dict[int, int] = {}
        self._arm_target_ticks: Dict[int, int] = {}
        self._last_measured_ticks: Dict[int, int] = {}
        self._last_cmd_q24: Optional[list[float]] = None
        self._blend_from_q24: Optional[list[float]] = None
        self._blend_elapsed: float = 0.0
        self._blend_duration: float = 0.0
        self.tricks = TrickRunner(l_tibia_m=self.foot_profile.l_tibia_m)

        # Telemetry & safety tracking across all 24 servos
        self._tick_count: int = 0
        self._telemetry_cursor: int = 0
        self.last_voltage_v: Optional[float] = None
        self.servo_temps: Dict[int, float] = {}
        self.max_temp_c: Optional[float] = None
        self._low_v_fault_count: int = 0
        self._high_temp_fault_count: int = 0
        self.last_warning: str = ""
        self.last_disarm_reason: str = ""
        self._fault_active: bool = False
        self._was_disconnected_while_armed: bool = False
        self._last_ctrl_state: ControllerState = ControllerState()

    @property
    def speed_scale(self) -> float:
        return self.speed_presets[self.speed_index]

    @property
    def claw_aim_active(self) -> bool:
        """True while ``LB`` is held to aim the front crab claws with both sticks."""
        return self._claw_aim_held

    def reset_claws(self) -> None:
        """Smoothly recenter both front crab claws (CL & CR) back to their ready pose."""
        self.left_claw_yaw_rad = -CLAW.ready_coxa_rad
        self.left_claw_pitch_rad = CLAW.ready_femur_rad
        self.right_claw_yaw_rad = CLAW.ready_coxa_rad
        self.right_claw_pitch_rad = CLAW.ready_femur_rad
        self._claw_aim_customized = False
        self.gait.reset_claws()

    def _sync_gait_feet_to_stand(self) -> None:
        """Align 6-leg GaitController foot & claw trackers cleanly back to standing (zero jump)."""
        self.gait._ramp = 0.0
        self.gait._posture_blend = 1.0
        for leg_name in WALK_LEG_NAMES:
            base = self.gait._base_targets[leg_name]
            self.gait._foot_xy[leg_name] = (base[0], base[1])
            self.gait._swing_start_xy[leg_name] = (base[0], base[1])
            self.gait._in_swing[leg_name] = False
            self.gait._swing_entry_s[leg_name] = 0.0
            self.gait._foot_z_lift[leg_name] = 0.0
        if self._last_cmd_q24 is not None and len(self._last_cmd_q24) == NUM_SERVOS:
            self.gait._claw_angles["CL"] = (
                self._last_cmd_q24[18],
                self._last_cmd_q24[19],
                self._last_cmd_q24[20],
            )
            self.gait._claw_angles["CR"] = (
                self._last_cmd_q24[21],
                self._last_cmd_q24[22],
                self._last_cmd_q24[23],
            )

    def _start_transition_blend(self, duration_s: float = 0.35) -> None:
        """Smoothstep-blend walking-leg commands from ``_last_cmd_q24`` over ``duration_s``."""
        if self._last_cmd_q24 is not None and len(self._last_cmd_q24) == NUM_SERVOS:
            self._blend_from_q24 = list(self._last_cmd_q24)
            self._blend_elapsed = 0.0
            self._blend_duration = max(0.05, float(duration_s))
            self.gait._claw_angles["CL"] = (
                self._last_cmd_q24[18],
                self._last_cmd_q24[19],
                self._last_cmd_q24[20],
            )
            self.gait._claw_angles["CR"] = (
                self._last_cmd_q24[21],
                self._last_cmd_q24[22],
                self._last_cmd_q24[23],
            )

    def _apply_transition_blend(self, q_target: Sequence[float], dt: float) -> list[float]:
        if self._blend_from_q24 is None or self._blend_duration <= 0.0:
            return list(q_target)
        self._blend_elapsed += dt
        if self._blend_elapsed >= self._blend_duration:
            self._blend_from_q24 = None
            self._blend_duration = 0.0
            return list(q_target)
        u = self._blend_elapsed / self._blend_duration
        w = u * u * (3.0 - 2.0 * u)
        return [
            b if idx in self._CLAW_Q_INDICES else ((1.0 - w) * a + w * b)
            for idx, (a, b) in enumerate(zip(self._blend_from_q24, q_target))
        ]

    def _update_status_leds(self, *, force_fault: bool = False) -> None:
        if self.status_leds is None:
            return
        if force_fault or self._fault_active:
            self.status_leds.show_fault(force=force_fault)
            return
        warn_batt = (
            self.last_voltage_v is not None
            and self.last_voltage_v > 0.0
            and self.last_voltage_v < WARN_VOLTAGE_V
        )
        warn_temp = self.max_temp_c is not None and self.max_temp_c > WARN_TEMP_C
        moving = (abs(self.vx_cmd) > 1e-3) or (abs(self.vy_cmd) > 1e-3) or (abs(self.wz_cmd) > 1e-3)
        arm_prog = min(1.0, self._arm_elapsed / self.arm_ramp_s) if self.state == STATE_ARMING else 0.0
        self.status_leds.update_walk_state(
            self.state,
            controller_connected=self._last_ctrl_state.connected,
            gait_mode=self.gait.params.mode,
            arm_progress=arm_prog,
            speed_scale=self.speed_scale,
            moving=moving,
            warn_battery=warn_batt,
            warn_temp=warn_temp,
            fault_active=False,
            trick_name=self.tricks.name if self.tricks.active else "",
            claw_aim_active=(self.state == STATE_ARMED and self.claw_aim_active),
        )

    def initialize_safe_state(self) -> None:
        """Ensure robot starts DISARMED with torque explicitly OFF on all 24 servos."""
        self.state = STATE_DISARMED
        self._fault_active = False
        self.tricks.abort_immediate()
        self.vx_cmd = 0.0
        self.vy_cmd = 0.0
        self.wz_cmd = 0.0
        self._claw_aim_held = False
        self._prev_lb = False
        self._lb_tap_timer = 1e9
        self._lb_moved_sticks = False
        self.reset_claws()
        self._blend_from_q24 = None
        self._blend_duration = 0.0
        self.bus.set_torque_all(False)
        self._update_status_leds()

    def disarm(self, reason: str = "Disarmed", *, fault: bool = False) -> None:
        """Immediately cut torque on all 24 servos and enter DISARMED state."""
        self.state = STATE_DISARMED
        self.tricks.abort_immediate()
        self.vx_cmd = 0.0
        self.vy_cmd = 0.0
        self.wz_cmd = 0.0
        self._claw_aim_held = False
        self._prev_lb = False
        self._lb_tap_timer = 1e9
        self._lb_moved_sticks = False
        self.reset_claws()
        self._blend_from_q24 = None
        self._blend_duration = 0.0
        self.last_disarm_reason = reason
        self._fault_active = bool(fault)
        self._was_disconnected_while_armed = False
        self.bus.set_torque_all(False)
        self._output(f"\n[SAFETY] {reason} -> DISARMED (Torque OFF)")
        self._update_status_leds(force_fault=bool(fault))

    def _begin_arming(self) -> None:
        """Read all 24 current positions, enable safe RAM limits, and start 1.0 s stand ramp."""
        cal_ticks = self.calibration.calibration_pose_ticks()
        measured = self.bus.read_present_positions()
        self._arm_start_ticks = {
            slot.servo_id: (
                int(measured[slot.servo_id])
                if measured.get(slot.servo_id) is not None
                else cal_ticks[slot.servo_id]
            )
            for slot in SERVO_SLOTS
        }
        self._last_measured_ticks = dict(self._arm_start_ticks)

        # Prepare 6-leg GaitController cleanly at configured standing height + ready claws
        self.gait.reset()
        self.gait._posture_blend = 1.0
        self.reset_claws()
        for leg_name in WALK_LEG_NAMES:
            base = self.gait._base_targets[leg_name]
            self.gait._foot_xy[leg_name] = (base[0], base[1])
            self.gait._swing_start_xy[leg_name] = (base[0], base[1])
            self.gait._in_swing[leg_name] = False

        stand_targets = {
            leg_name: self.gait._base_targets[leg_name] for leg_name in WALK_LEG_NAMES
        }
        q_stand = solve_all_limbs(
            stand_targets,
            clamp=True,
            l_tibia_m=self.foot_profile.l_tibia_m,
            claw_angles=crab_ready_claw_angles(),
        )
        self._last_cmd_q24 = list(q_stand)
        self._arm_target_ticks = self.calibration.angles_rad_to_ticks(q_stand)

        # Hold measured positions BEFORE enabling torque so servos never snap on engage
        self.bus.sync_write_positions(self._arm_start_ticks)
        self.bus.configure_runtime_limits(
            torque_pct=self.torque_pct,
            acceleration=self.acceleration,
        )
        self.bus.set_torque_all(True)

        self.vx_cmd = 0.0
        self.vy_cmd = 0.0
        self.wz_cmd = 0.0
        self._claw_aim_held = False
        self._prev_lb = False
        self._lb_tap_timer = 1e9
        self._lb_moved_sticks = False
        self._arm_elapsed = 0.0
        self._low_v_fault_count = 0
        self._high_temp_fault_count = 0
        self._fault_active = False
        self.state = STATE_ARMING
        self._output(
            f"\n[ARMING] Torque ON ({self.torque_pct}% cap, accel {self.acceleration}) "
            f"— smoothly standing into 24-DOF crab stance over {self.arm_ramp_s:.1f}s..."
        )

    def _poll_controller(self) -> tuple[ControllerState, list[str]]:
        if hasattr(self.controller, "poll"):
            st = self.controller.poll()
            return st, list(st.events)
        st, events = self.controller.snapshot()
        return st, list(events)

    def poll_telemetry_once(self) -> bool:
        """Poll one servo in round-robin order (IDs 1..24). Returns False if safety cutoff disarmed."""
        sid = (self._telemetry_cursor % NUM_SERVOS) + 1
        self._telemetry_cursor = (self._telemetry_cursor + 1) % NUM_SERVOS

        voltage_v, temp_c = self.bus.read_telemetry_one(sid)

        if voltage_v is not None and voltage_v > 0.0:
            self.last_voltage_v = voltage_v
            if voltage_v < CUTOFF_VOLTAGE_V:
                self._low_v_fault_count += 1
            else:
                self._low_v_fault_count = 0
            if voltage_v < WARN_VOLTAGE_V:
                self.last_warning = f"LOW BATTERY {voltage_v:.1f}V (ID {sid})"

        if temp_c is not None:
            self.servo_temps[sid] = temp_c
            self.max_temp_c = max(self.servo_temps.values())
            if temp_c > CUTOFF_TEMP_C:
                self._high_temp_fault_count += 1
            else:
                self._high_temp_fault_count = 0
            if temp_c > WARN_TEMP_C:
                self.last_warning = f"HIGH TEMP {temp_c:.0f}C (ID {sid})"

        if self._low_v_fault_count >= FAULT_CONSECUTIVE_LIMIT:
            if self.state != STATE_DISARMED:
                self.disarm(
                    reason=(
                        f"LOW BATTERY AUTO-CUTOFF ({self.last_voltage_v:.1f}V < "
                        f"{CUTOFF_VOLTAGE_V:.1f}V x{FAULT_CONSECUTIVE_LIMIT})"
                    ),
                    fault=True,
                )
            else:
                self._fault_active = True
                self._update_status_leds(force_fault=True)
            return False

        if self._high_temp_fault_count >= FAULT_CONSECUTIVE_LIMIT:
            if self.state != STATE_DISARMED:
                self.disarm(
                    reason=(
                        f"OVER-TEMPERATURE AUTO-CUTOFF ({self.max_temp_c:.0f}C > "
                        f"{CUTOFF_TEMP_C:.0f}C x{FAULT_CONSECUTIVE_LIMIT})"
                    ),
                    fault=True,
                )
            else:
                self._fault_active = True
                self._update_status_leds(force_fault=True)
            return False

        return True

    def step(self, dt: float) -> str:
        """Execute a single deterministic control tick of duration ``dt`` seconds."""
        ctrl_state, events = self._poll_controller()
        self._last_ctrl_state = ctrl_state

        # 1. Highest priority: Emergency Stop (B / Esc)
        if "estop" in events:
            self.disarm(reason="Emergency Stop (B)", fault=True)
            self._tick_count += 1
            return self.state

        # 2. Mode / speed / height / trick adjustments
        for ev in events:
            if ev in TRICK_EVENT_MAP:
                trick_key = TRICK_EVENT_MAP[ev]
                if self.state == STATE_ARMED:
                    self.vx_cmd = 0.0
                    self.vy_cmd = 0.0
                    self.wz_cmd = 0.0
                    self.tricks.start(
                        trick_key,
                        self.gait._base_targets,
                        current_q24=self._last_cmd_q24,
                    )
                    self._output(
                        f"\n[TRICK] Starting {TRICK_LABELS.get(trick_key, trick_key)} "
                        "(move stick to blend out, B = E-Stop)"
                    )
                else:
                    self._output("\n[INFO] Arm the robot first (Menu / Space) before running tricks.")
                continue

            if ev == "gait_tripod":
                self.tricks.request_cancel()
                if self.gait.params.mode != "tripod":
                    self._start_transition_blend(0.35)
                self.gait.set_mode("tripod")
            elif ev == "gait_ripple":
                self.tricks.request_cancel()
                if self.gait.params.mode != "ripple":
                    self._start_transition_blend(0.35)
                self.gait.set_mode("ripple")
            elif ev == "gait_wave":
                self.tricks.request_cancel()
                if self.gait.params.mode != "wave":
                    self._start_transition_blend(0.35)
                self.gait.set_mode("wave")
            elif ev == "toggle_pose":
                self.tricks.request_cancel()
                self._start_transition_blend(0.35)
                if self.gait.params.mode == "pose":
                    self.gait.set_mode("stand")
                else:
                    if not self._claw_aim_customized:
                        self.gait.reset_claws()
                    self.gait.set_mode("pose")
            elif ev == "claws_reset":
                self.reset_claws()
                self._output("\n[CLAWS] Recentered both claws to ready pose.")
            elif ev == "speed_down":
                self.speed_index = max(0, self.speed_index - 1)
            elif ev == "speed_up":
                self.speed_index = min(len(self.speed_presets) - 1, self.speed_index + 1)
            elif ev == "height_up":
                new_h = min(self.foot_profile.max_body_height_m, self.gait.params.body_height + HEIGHT_STEP_M)
                self.gait.set_command(body_height=new_h)
            elif ev == "height_down":
                new_h = max(self.foot_profile.min_body_height_m, self.gait.params.body_height - HEIGHT_STEP_M)
                self.gait.set_command(body_height=new_h)

        # 3. Arm request (Menu / Space)
        if "arm" in events and self.state == STATE_DISARMED:
            self._begin_arming()

        # 4. Round-robin telemetry safety check (1 servo every 25 ticks = 2 Hz @ 50 Hz)
        if self._tick_count % self.telemetry_poll_interval == 0:
            ok = self.poll_telemetry_once()
            if not ok:
                self._tick_count += 1
                return self.state

        # 5. State machine execution
        if self.state == STATE_ARMING:
            self._arm_elapsed += dt
            alpha = min(1.0, self._arm_elapsed / self.arm_ramp_s)
            smooth = alpha * alpha * (3.0 - 2.0 * alpha)
            interp: Dict[int, int] = {}
            for slot in SERVO_SLOTS:
                sid = slot.servo_id
                start_t = self._arm_start_ticks[sid]
                end_t = self._arm_target_ticks[sid]
                interp[sid] = int(round((1.0 - smooth) * start_t + smooth * end_t))
            self.bus.sync_write_positions(interp)
            self._last_measured_ticks = dict(interp)

            if alpha >= 1.0:
                self.state = STATE_ARMED
                self._output("\n[ARMED] Standing ready — move sticks gently to walk (B = E-Stop)")

        elif self.state == STATE_ARMED:
            lb_held = bool(ctrl_state.connected and getattr(ctrl_state, "lb", False))
            self._lb_tap_timer += dt

            if lb_held and not self._prev_lb:
                if (
                    self._lb_tap_timer <= CLAW_DOUBLE_TAP_WINDOW_S
                    and not self._lb_moved_sticks
                    and not self.tricks.active
                ):
                    self.reset_claws()
                    self._lb_tap_timer = 1e9
                    self._output("\n[CLAWS] Double-tap LB -> recentered claws to ready pose.")
                else:
                    self._lb_tap_timer = 0.0
                    self._lb_moved_sticks = False
            self._prev_lb = lb_held

            if not ctrl_state.connected:
                self._claw_aim_held = False
                self.vx_cmd = 0.0
                self.vy_cmd = 0.0
                self.wz_cmd = 0.0
                if not self._was_disconnected_while_armed:
                    self._was_disconnected_while_armed = True
                    self._output(
                        "\n[WARN] Controller disconnected — velocity zeroed, holding calm stand..."
                    )
            else:
                if self._was_disconnected_while_armed:
                    self._was_disconnected_while_armed = False
                    self._output("\n[INFO] Controller reconnected — ready to walk.")

                if not self.tricks.active and lb_held:
                    # Claw Aim Mode: smoothly zero walking velocity while aiming CL & CR claws
                    self._claw_aim_held = True
                    self.vx_cmd = _slew_limit(self.vx_cmd, 0.0, LINEAR_SLEW_M_S2 * dt)
                    self.vy_cmd = _slew_limit(self.vy_cmd, 0.0, LINEAR_SLEW_M_S2 * dt)
                    self.wz_cmd = _slew_limit(self.wz_cmd, 0.0, YAW_SLEW_RAD_S2 * dt)

                    if (
                        abs(ctrl_state.lx) > 1e-4
                        or abs(ctrl_state.ly) > 1e-4
                        or abs(ctrl_state.rx) > 1e-4
                        or abs(ctrl_state.ry) > 1e-4
                    ):
                        self._lb_moved_sticks = True
                        self._claw_aim_customized = True

                    c_lo, c_hi = KINEMATICS.coxa_limits_rad
                    step_rad = CLAW_AIM_RATE_RAD_S * dt
                    self.left_claw_yaw_rad = max(
                        c_lo, min(c_hi, self.left_claw_yaw_rad + (-ctrl_state.lx) * step_rad)
                    )
                    self.left_claw_pitch_rad = max(
                        CLAW_AIM_MIN_PITCH_RAD,
                        min(CLAW_AIM_MAX_PITCH_RAD, self.left_claw_pitch_rad + (-ctrl_state.ly) * step_rad),
                    )
                    self.right_claw_yaw_rad = max(
                        c_lo, min(c_hi, self.right_claw_yaw_rad + (-ctrl_state.rx) * step_rad)
                    )
                    self.right_claw_pitch_rad = max(
                        CLAW_AIM_MIN_PITCH_RAD,
                        min(CLAW_AIM_MAX_PITCH_RAD, self.right_claw_pitch_rad + (-ctrl_state.ry) * step_rad),
                    )
                else:
                    self._claw_aim_held = False
                    scale = self.speed_scale
                    vx_des = -ctrl_state.ly * MAX_VX_M_S * scale
                    vy_des = -ctrl_state.lx * MAX_VY_M_S * scale
                    wz_des = -ctrl_state.rx * MAX_WZ_RAD_S * scale
                    self.vx_cmd = _slew_limit(self.vx_cmd, vx_des, LINEAR_SLEW_M_S2 * dt)
                    self.vy_cmd = _slew_limit(self.vy_cmd, vy_des, LINEAR_SLEW_M_S2 * dt)
                    self.wz_cmd = _slew_limit(self.wz_cmd, wz_des, YAW_SLEW_RAD_S2 * dt)

            if self.tricks.active:
                self._claw_aim_held = False
                if (
                    not ctrl_state.connected
                    or max(abs(ctrl_state.lx), abs(ctrl_state.ly), abs(ctrl_state.rx)) > 0.25
                ):
                    self.tricks.request_cancel()
                self.vx_cmd = 0.0
                self.vy_cmd = 0.0
                self.wz_cmd = 0.0
                q24, finished = self.tricks.step(dt)
                self._last_cmd_q24 = list(q24)
                ticks = self.calibration.angles_rad_to_ticks(q24)
                self.bus.sync_write_positions(ticks)
                if finished:
                    self._sync_gait_feet_to_stand()
            else:
                if ctrl_state.connected:
                    self.left_claw_pinch = max(0.0, min(1.0, float(ctrl_state.lt)))
                    self.right_claw_pinch = max(0.0, min(1.0, float(ctrl_state.rt)))
                    pose_auto_claws = (
                        self.gait.params.mode == "pose"
                        and not self._claw_aim_held
                        and not self._claw_aim_customized
                        and self.left_claw_pinch < 0.05
                        and self.right_claw_pinch < 0.05
                    )
                    if not pose_auto_claws:
                        self.gait.set_claws(
                            left_yaw=self.left_claw_yaw_rad,
                            left_pitch=self.left_claw_pitch_rad,
                            left_pinch=self.left_claw_pinch,
                            right_yaw=self.right_claw_yaw_rad,
                            right_pitch=self.right_claw_pitch_rad,
                            right_pinch=self.right_claw_pinch,
                        )
                self.gait.set_command(vx=self.vx_cmd, vy=self.vy_cmd, wz=self.wz_cmd)
                q24 = self._apply_transition_blend(self.gait.step(dt), dt)
                self._last_cmd_q24 = list(q24)
                ticks = self.calibration.angles_rad_to_ticks(q24)
                self.bus.sync_write_positions(ticks)

        self._tick_count += 1
        self._update_status_leds()
        return self.state

    def format_status_line(self) -> str:
        """Compact single-line telemetry HUD updated at ~4 Hz."""
        v_str = f"{self.last_voltage_v:.1f}V" if self.last_voltage_v is not None else "--.-V"
        t_str = f"{self.max_temp_c:.0f}C" if self.max_temp_c is not None else "--C"
        ctrl_str = (
            self._last_ctrl_state.device_name[:18]
            if self._last_ctrl_state.connected
            else "NO CTRL"
        )
        l_pct = int(round(claw_angle_rad_to_pinch(self.gait.claw_angles["CL"][2]) * 100))
        r_pct = int(round(claw_angle_rad_to_pinch(self.gait.claw_angles["CR"][2]) * 100))
        claws_str = f"Claws:L{l_pct}% R{r_pct}%"
        if self.tricks.active:
            return (
                f"[{self.state:<8}] "
                f"Trick:{self.tricks.name:<14} "
                f"({int(round(self.tricks.progress * 100)):>3}%) "
                f"H:{int(round(self.gait.params.body_height * 1000)):>3}mm "
                f"Batt:{v_str} MaxT:{t_str} "
                f"Ctrl:{ctrl_str}"
            )
        if self.claw_aim_active:
            return (
                f"[{self.state:<8}] "
                f"CLAW AIM  "
                f"{claws_str} "
                f"H:{int(round(self.gait.params.body_height * 1000)):>3}mm "
                f"Batt:{v_str} MaxT:{t_str} "
                f"Ctrl:{ctrl_str}"
            )
        return (
            f"[{self.state:<8}] "
            f"Gait:{self.gait.params.mode:<6} "
            f"Spd:{int(round(self.speed_scale * 100)):>3}% "
            f"H:{int(round(self.gait.params.body_height * 1000)):>3}mm "
            f"{claws_str} "
            f"v=({self.vx_cmd:+.2f},{self.vy_cmd:+.2f},{self.wz_cmd:+.2f}) "
            f"Batt:{v_str} MaxT:{t_str} "
            f"Ctrl:{ctrl_str}"
        )


def print_banner(
    port: str,
    calibration: CalibrationMap,
    torque_pct: int,
    keyboard_mode: bool,
    dry_run: bool,
    status_leds: Optional[BlinktStatusDisplay] = None,
    tpu_shoes: bool = ENABLE_TPU_SHOES,
) -> None:
    mode_tag = "DRY-RUN (Virtual Bus)" if dry_run else f"HARDWARE ({port})"
    foot_profile = get_foot_profile(tpu_shoes)
    cal_tag = (
        f"Loaded {calibration.source_path}"
        if calibration.loaded_from_file
        else "DEFAULT 2048 (calibration.json not found!)"
    )
    print("=========================================================================")
    print("  24-DOF STS3215 Crab Robot — Raspberry Pi 5 Walking & Claw Runtime")
    print("=========================================================================")
    print(f"  Bus         : {mode_tag}")
    print(f"  Torque Cap  : {torque_pct}% (KBT 12V 5A/10A BMS-safe, accel {DEFAULT_ACCELERATION})")
    print(
        f"  Foot Mode   : {foot_profile.label} "
        f"(H={int(round(foot_profile.default_body_height_m * 1000))}mm, 6-leg FL..RR + CL/CR claws)"
    )
    print(f"  Calibration : {cal_tag}")
    if status_leds is not None and status_leds.active:
        print(f"  Status LEDs : Pimoroni Blinkt! ({status_leds.backend_name}, BCM23/24)")
    for w in calibration.warnings:
        print(f"  WARNING     : {w}")
    print("-------------------------------------------------------------------------")
    if keyboard_mode:
        print("  KEYBOARD CONTROLS (Starts DISARMED / Torque OFF):")
        print("    Space       : Arm & smoothly stand into 24-DOF crab stance (1.0 s)")
        print("    b / Esc     : EMERGENCY STOP (Torque OFF immediately)")
        print("    w/s/a/d     : Walk Forward/Back & Crab Strafe Left/Right   q/e : Turn")
        print("    1/2/3/4     : Tripod / Ripple / Wave / Toggle Pose         x   : Stop")
        print("    u / i / o   : Pinch Left(CL)/Right(CR) claw (0/50/100%) | o : Center")
        print("    5/6/7/8     : Crab Tricks (Clack / Threat / Dance / Scoop & Lift)")
        print("    [ / ]       : Speed down/up (starts 60%)   r/f : Height  Ctrl+C: Quit")
    else:
        print("  XBOX SERIES X CONTROLS (Starts DISARMED / Torque OFF):")
        print("    Menu        : Arm & smoothly stand into 24-DOF crab stance (1.0 s)")
        print("    B           : EMERGENCY STOP (Torque OFF immediately)")
        print("    Left Stick  : Walk Forward/Back & Sideways Crab Strafe")
        print("    Right Stick : Turn Left / Right (X axis)")
        print("    D-Pad L / R : Speed down / up (40% / 60% default / 80% / 100%)")
        print("    D-Pad U / D : Raise / Lower body height")
        print("    A / X / Y   : Tripod (default) / Ripple / Wave  |  View : Pose/Stand")
        print("    LT / RT     : Proportionally pinch Left (CL) / Right (CR) Crab Claw")
        print("    Hold LB + Sticks : Aim CL/CR Claws (held on release to carry!)")
        print("                       Double-tap LB or LB + View to recenter claws")
        print("    Hold RB + A/X/Y/View : Crab Tricks (Clack / Threat / Dance / Scoop)")
    print("=========================================================================")


def run_scan(bus, status_leds: Optional[BlinktStatusDisplay] = None) -> int:
    """Scan IDs 1..24 and print a plain-text status table."""
    print(f"Scanning 24-DOF STS3215 bus on {bus.port} @ {bus.baudrate} bps...")
    print(f"{'ID':>3}  {'Limb / Joint':<12}  {'Port':<13}  {'Status':<8}  {'Pos':>5}  {'Volt':>6}  {'Temp':>5}")
    print("-" * 64)
    online = 0
    for slot in SERVO_SLOTS:
        ok = bus.ping(slot.servo_id)
        if ok:
            online += 1
            pos_map = bus.read_present_positions([slot.servo_id])
            pos = pos_map.get(slot.servo_id)
            v, t = bus.read_telemetry_one(slot.servo_id)
            status = "ONLINE"
            pos_str = str(pos) if pos is not None else "?"
            v_str = f"{v:.1f}V" if v is not None else "?"
            t_str = f"{t:.0f}C" if t is not None else "?"
        else:
            status = "MISSING"
            pos_str = "-"
            v_str = "-"
            t_str = "-"
        if status_leds is not None:
            status_leds.update_scan(online, len(SERVO_SLOTS), finished=False)
        print(
            f"{slot.servo_id:>3}  {slot.label:<12}  Port {slot.bus_port} ({slot.side:<5})  "
            f"{status:<8}  {pos_str:>5}  {v_str:>6}  {t_str:>5}"
        )
    print("-" * 64)
    print(f"Summary: {online}/{NUM_SERVOS} servos online.")
    if status_leds is not None:
        status_leds.update_scan(online, len(SERVO_SLOTS), finished=True)
        if status_leds.active:
            time.sleep(1.5)
    return 0 if online == NUM_SERVOS else 1


def _default_calibration_path(script_dir: Path) -> Path:
    for cand in (
        script_dir / "calibration.json",
        script_dir.parent / "pi" / "calibration.json",
    ):
        if cand.exists():
            return cand
    return script_dir / "calibration.json"


def build_arg_parser() -> argparse.ArgumentParser:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        prog="walk.py",
        description="24-DOF STS3215 Crab Robot (6-leg walk + 2 front claws) Raspberry Pi 5 runtime.",
    )
    parser.add_argument(
        "--port",
        default=None,
        help="Serial port (default: /dev/crab_servos or /dev/hexapod_servos if present, else /dev/ttyACM0)",
    )
    parser.add_argument(
        "--baudrate",
        type=int,
        default=DEFAULT_BAUDRATE,
        help="Serial baud rate (default: 1000000)",
    )
    parser.add_argument(
        "--calibration",
        default=str(_default_calibration_path(script_dir)),
        help="Path to calibration.json (supports 24-servo crab OR 18-servo hexapod import)",
    )
    parser.add_argument(
        "--torque-pct",
        type=int,
        default=DEFAULT_TORQUE_PCT,
        help="RAM torque limit percentage (default: 75 for KBT 5A/10A BMS safety)",
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=DEFAULT_RATE_HZ,
        help="Control loop rate in Hz (default: 50.0)",
    )
    parser.add_argument(
        "--scan",
        action="store_true",
        help="Scan bus for servos 1..24, print status table, and exit",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use VirtualServoBus (no serial hardware required)",
    )
    parser.add_argument(
        "--keyboard",
        action="store_true",
        help="Use non-blocking SSH keyboard controls instead of Xbox gamepad",
    )
    parser.add_argument(
        "--no-leds",
        action="store_true",
        help="Disable Pimoroni Blinkt! GPIO status LEDs",
    )
    shoes_group = parser.add_mutually_exclusive_group()
    shoes_group.add_argument(
        "--tpu-shoes",
        dest="tpu_shoes",
        action="store_true",
        default=None,
        help="Enable 95A TPU slip-on foot shoes (+10 mm tibia reach -> 104 mm, H=84 mm; default)",
    )
    shoes_group.add_argument(
        "--no-tpu-shoes",
        dest="tpu_shoes",
        action="store_false",
        default=None,
        help="Disable TPU shoes (bare PETG tibia 94 mm, H=78 mm)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # Prevent a manual ./run.sh from colliding with an already-running crab-walk.service
    instance_lock: Optional[SingleInstanceLock] = None
    if not args.dry_run:
        instance_lock = SingleInstanceLock()
        if not instance_lock.acquire():
            pid_hint = f" (PID {instance_lock.holder_pid})" if instance_lock.holder_pid else ""
            print(
                f"[ERROR] Another crab walk.py instance is already running{pid_hint}!\n"
                "        Two instances cannot share the STS3215 servo bus at the same time.\n"
                "        If the boot service is active, stop it first:\n"
                "            sudo systemctl stop crab-walk\n"
                "        Then re-run ./run.sh (or set AUTOSTART=false in autostart.conf).",
                file=sys.stderr,
            )
            return 2

    port = args.port if args.port is not None else default_serial_port()
    bus = (
        VirtualServoBus(port="virtual://dry-run", baudrate=args.baudrate)
        if args.dry_run
        else STS3215Bus(port=port, baudrate=args.baudrate)
    )
    leds_enabled = resolve_leds_enabled(
        default_enabled=ENABLE_BLINKT_LEDS,
        no_leds_flag=args.no_leds,
        dry_run=args.dry_run,
    )
    tpu_shoes_enabled = resolve_tpu_shoes_enabled(
        default_enabled=ENABLE_TPU_SHOES,
        tpu_shoes_flag=args.tpu_shoes,
    )

    try:
        with BlinktStatusDisplay(enabled=leds_enabled) as status_leds, bus:
            if args.scan:
                return run_scan(bus, status_leds=status_leds)

            calibration = CalibrationMap.from_file(args.calibration)
            print_banner(
                port=bus.port,
                calibration=calibration,
                torque_pct=args.torque_pct,
                keyboard_mode=args.keyboard,
                dry_run=args.dry_run,
                status_leds=status_leds,
                tpu_shoes=tpu_shoes_enabled,
            )

            controller = KeyboardControllerReader() if args.keyboard else XboxControllerReader()
            runtime = WalkRuntime(
                bus=bus,
                controller=controller,
                calibration=calibration,
                torque_pct=args.torque_pct,
                rate_hz=args.rate,
                status_leds=status_leds,
                tpu_shoes=tpu_shoes_enabled,
            )
            runtime.initialize_safe_state()

            stop_flag = False

            def _handle_signal(signum, frame) -> None:
                nonlocal stop_flag
                stop_flag = True

            prev_sigint = signal.signal(signal.SIGINT, _handle_signal)
            prev_sigterm = signal.signal(signal.SIGTERM, _handle_signal)
            prev_sighup = (
                signal.signal(signal.SIGHUP, _handle_signal)
                if hasattr(signal, "SIGHUP")
                else None
            )

            dt_target = 1.0 / max(1.0, float(args.rate))
            is_tty = sys.stdout.isatty()
            status_interval = 0.25 if is_tty else 15.0
            last_status_t = 0.0
            last_logged_state = ""

            controller.start()
            try:
                next_t = time.monotonic()
                while not stop_flag and not getattr(controller, "quit_requested", False):
                    now = time.monotonic()
                    runtime.step(dt_target)

                    if is_tty:
                        if (now - last_status_t) >= status_interval:
                            sys.stdout.write("\r" + runtime.format_status_line().ljust(126))
                            sys.stdout.flush()
                            last_status_t = now
                    else:
                        if runtime.state != last_logged_state or (now - last_status_t) >= status_interval:
                            print(runtime.format_status_line(), flush=True)
                            last_logged_state = runtime.state
                            last_status_t = now

                    next_t += dt_target
                    sleep_s = next_t - time.monotonic()
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)
                    else:
                        next_t = time.monotonic()
            finally:
                signal.signal(signal.SIGINT, signal.SIG_IGN)
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                if hasattr(signal, "SIGHUP"):
                    signal.signal(signal.SIGHUP, signal.SIG_IGN)
                try:
                    runtime.disarm(reason="Shutdown")
                finally:
                    try:
                        controller.stop()
                    finally:
                        signal.signal(signal.SIGINT, prev_sigint)
                        signal.signal(signal.SIGTERM, prev_sigterm)
                        if prev_sighup is not None and hasattr(signal, "SIGHUP"):
                            signal.signal(signal.SIGHUP, prev_sighup)
                print("")
    finally:
        if instance_lock is not None:
            instance_lock.release()

    return 0


if __name__ == "__main__":
    sys.exit(main())
