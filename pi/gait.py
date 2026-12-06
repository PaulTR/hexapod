"""Pure-Python smooth cycloidal trajectory gait controller for the Hexapod (Raspberry Pi 5).

Zero third-party dependencies (``math`` only). Exact numerical parity (< 1e-9 rad)
with ``hexapod/gait.py`` across all five modes:
- ``stand``  : Static neutral stance at target body height (zero horizontal floor scrubbing)
- ``tripod`` : Fast alternating 3+3 tripod gait (FL/MR/RL vs FR/ML/RR)
- ``wave``   : Ultra-stable 5+1 wave gait (1 leg in swing at a time)
- ``ripple`` : Balanced 4+2 ripple gait (2 diagonally paired legs in swing)
- ``pose``   : Expressive body heave / pitch / roll / yaw showcase with planted feet
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

if __package__:
    from .config import LEG_CONFIGS, MAX_BODY_HEIGHT_M, MIN_BODY_HEIGHT_M
    from .kinematics import Vec3, neutral_foot_targets_body, solve_all_legs
else:
    from config import LEG_CONFIGS, MAX_BODY_HEIGHT_M, MIN_BODY_HEIGHT_M
    from kinematics import Vec3, neutral_foot_targets_body, solve_all_legs

GaitMode = Literal["stand", "tripod", "wave", "ripple", "pose"]
VALID_GAITS: Tuple[str, ...] = ("stand", "tripod", "wave", "ripple", "pose")


@dataclass
class GaitParams:
    """Configurable locomotion command and gait shaping parameters."""

    mode: str = "tripod"
    vx: float = 0.095             # Forward velocity command (m/s)
    vy: float = 0.0               # Lateral strafe velocity command (m/s)
    wz: float = 0.0               # Yaw turn rate command (rad/s)
    body_height: float = 0.084    # Trunk midplane height above ground (m)
    step_height: float = 0.015    # Peak foot clearance above neutral during swing (m)
    stance_preload: float = 0.004 # Downward stance foot press (m) to counter droop & TPU flex
    cycle_freq_hz: float = 0.72   # Step cycles per second (tripod default)
    stance_scale: float = 0.90    # Radial stance width multiplier (Pi 5 BMS-safe lever arm)
    l_tibia_m: Optional[float] = None  # Active tibia reach (m); None = KINEMATICS.l_tibia_m
    min_body_height: float = MIN_BODY_HEIGHT_M
    max_body_height: float = MAX_BODY_HEIGHT_M


# Normalized phase offsets in [0, 1), duty factors, base/max cycle frequencies, and max stride (m)
_GAIT_PROFILES: Dict[str, Tuple[float, Dict[str, float], float, float, float]] = {
    # (duty_factor, {leg: phase_offset}, base_freq_hz, max_freq_hz, max_stride_m)
    "tripod": (
        0.50,
        {"FL": 0.0, "MR": 0.0, "RL": 0.0, "FR": 0.5, "ML": 0.5, "RR": 0.5},
        0.72,
        1.40,
        0.095,
    ),
    "ripple": (
        2.0 / 3.0,
        {"FL": 0.0, "RR": 0.0, "MR": 1.0 / 3.0, "ML": 1.0 / 3.0, "RL": 2.0 / 3.0, "FR": 2.0 / 3.0},
        0.72,
        0.80,
        0.054,
    ),
    "wave": (
        5.0 / 6.0,
        {
            "RL": 0.0 / 6.0,
            "ML": 1.0 / 6.0,
            "FL": 2.0 / 6.0,
            "RR": 3.0 / 6.0,
            "MR": 4.0 / 6.0,
            "FR": 5.0 / 6.0,
        },
        0.38,
        0.44,
        0.082,
    ),
}


def euler_xyz_rotation_matrix(
    roll: float,
    pitch: float,
    yaw: float,
) -> Tuple[Vec3, Vec3, Vec3]:
    """Return 3x3 extrinsic XYZ Euler rotation matrix ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``.

    Matches ``scipy.spatial.transform.Rotation.from_euler("xyz", [roll, pitch, yaw]).as_matrix()``.
    """
    cx, sx = math.cos(roll), math.sin(roll)
    cy, sy = math.cos(pitch), math.sin(pitch)
    cz, sz = math.cos(yaw), math.sin(yaw)

    r00 = cz * cy
    r01 = cz * sy * sx - sz * cx
    r02 = cz * sy * cx + sz * sx

    r10 = sz * cy
    r11 = sz * sy * sx + cz * cx
    r12 = sz * sy * cx - cz * sx

    r20 = -sy
    r21 = cy * sx
    r22 = cy * cx

    return (
        (r00, r01, r02),
        (r10, r11, r12),
        (r20, r21, r22),
    )


def apply_euler_xyz_inv(
    roll: float,
    pitch: float,
    yaw: float,
    vec: Sequence[float],
) -> Vec3:
    """Apply ``Rotation.from_euler("xyz", [roll, pitch, yaw]).inv()`` (i.e. ``R^T @ vec``)."""
    m = euler_xyz_rotation_matrix(roll, pitch, yaw)
    x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
    return (
        m[0][0] * x + m[1][0] * y + m[2][0] * z,
        m[0][1] * x + m[1][1] * y + m[2][1] * z,
        m[0][2] * x + m[1][2] * y + m[2][2] * z,
    )


class GaitController:
    """Stateful velocity-matched stance + cycloidal swing IK gait generator."""

    def __init__(self, params: GaitParams | None = None) -> None:
        self.params = params if params is not None else GaitParams()
        mode_l = self.params.mode.lower().strip()
        if mode_l in _GAIT_PROFILES and abs(self.params.cycle_freq_hz - GaitParams.cycle_freq_hz) < 1e-9:
            self.params.cycle_freq_hz = _GAIT_PROFILES[mode_l][2]
        self.phase: float = 0.0
        self.time: float = 0.0
        # Soft-start ramps prevent BMS startup current spikes (KBT 10A peak cutoff)
        self._ramp: float = 0.0
        self._posture_blend: float = 0.0
        self._neutral_targets: Dict[str, Vec3] = neutral_foot_targets_body(
            body_height_m=None,
            stance_radius_scale=1.0,
            l_tibia_m=self.params.l_tibia_m,
        )
        self._base_targets: Dict[str, Vec3] = {}
        self._foot_xy: Dict[str, Tuple[float, float]] = {}
        self._swing_start_xy: Dict[str, Tuple[float, float]] = {}
        self._in_swing: Dict[str, bool] = {}
        self._swing_entry_s: Dict[str, float] = {}
        self._foot_z_lift: Dict[str, float] = {}
        self._refresh_base_targets()
        self._reset_foot_state()

    def _reset_foot_state(self) -> None:
        for leg in LEG_CONFIGS:
            p = self._neutral_targets[leg.name]
            xy = (p[0], p[1])
            self._foot_xy[leg.name] = xy
            self._swing_start_xy[leg.name] = xy
            self._in_swing[leg.name] = False
            self._swing_entry_s[leg.name] = 0.0
            self._foot_z_lift[leg.name] = 0.0

    def _refresh_base_targets(self) -> None:
        h = max(self.params.min_body_height, min(self.params.max_body_height, float(self.params.body_height)))
        self._base_targets = neutral_foot_targets_body(
            body_height_m=h,
            stance_radius_scale=self.params.stance_scale,
            l_tibia_m=self.params.l_tibia_m,
        )

    def reset(self) -> None:
        self.phase = 0.0
        self.time = 0.0
        self._ramp = 0.0
        self._posture_blend = 0.0
        self._refresh_base_targets()
        self._reset_foot_state()

    def _blended_z(self, leg_name: str) -> float:
        """Smoothstep-blended vertical foot Z from keyframe neutral to configured body_height."""
        b = self._posture_blend
        s = b * b * (3.0 - 2.0 * b)
        return float((1.0 - s) * self._neutral_targets[leg_name][2] + s * self._base_targets[leg_name][2])

    def set_mode(self, mode: str) -> None:
        mode_l = mode.lower().strip()
        if mode_l not in VALID_GAITS:
            raise ValueError(f"Unknown gait '{mode}'. Choose from {VALID_GAITS}.")
        changed = mode_l != self.params.mode
        self.params.mode = mode_l
        if mode_l in _GAIT_PROFILES:
            self.params.cycle_freq_hz = _GAIT_PROFILES[mode_l][2]
        if changed:
            self._ramp = 0.0
            for leg in LEG_CONFIGS:
                self._in_swing[leg.name] = False
                self._swing_entry_s[leg.name] = 0.0
                self._swing_start_xy[leg.name] = self._foot_xy[leg.name]

    def set_command(
        self,
        vx: float | None = None,
        vy: float | None = None,
        wz: float | None = None,
        body_height: float | None = None,
        step_height: float | None = None,
    ) -> None:
        if vx is not None:
            self.params.vx = float(max(-0.28, min(0.28, vx)))
        if vy is not None:
            self.params.vy = float(max(-0.20, min(0.20, vy)))
        if wz is not None:
            self.params.wz = float(max(-1.6, min(1.6, wz)))
        if body_height is not None:
            self.params.body_height = float(
                max(self.params.min_body_height, min(self.params.max_body_height, body_height))
            )
            self._refresh_base_targets()
        if step_height is not None:
            self.params.step_height = float(max(0.008, min(0.045, step_height)))

    def _cycloid_swing(self, s: float) -> Tuple[float, float]:
        """Smooth cycloidal swing curve for s in [0, 1].

        Returns:
            (w_xy in [0, 1], u_z in [0, 1]) with zero start/end velocity.
        """
        theta = 2.0 * math.pi * s
        w_xy = s - math.sin(theta) / (2.0 * math.pi)
        u_z = 0.5 * (1.0 - math.cos(theta))
        return w_xy, u_z

    @staticmethod
    def _approach(current: float, target: float, max_delta: float) -> float:
        delta = target - current
        if delta > max_delta:
            return current + max_delta
        if delta < -max_delta:
            return current - max_delta
        return target

    def step(self, dt: float) -> List[float]:
        """Advance gait phase by ``dt`` seconds and return 18-DOF target joint angles (rad)."""
        self.time += dt
        # Smooth 0.45 s soft-start ramps for both posture & velocity (respects KBT 10A peak BMS)
        self._ramp = min(1.0, self._ramp + dt / 0.45)
        self._posture_blend = min(1.0, self._posture_blend + dt / 0.45)
        self._refresh_base_targets()

        mode = self.params.mode
        targets: Dict[str, Vec3] = {}
        z_settle_step = 0.10 * dt

        if mode == "stand":
            for leg in LEG_CONFIGS:
                self._in_swing[leg.name] = False
                self._swing_entry_s[leg.name] = 0.0
                self._swing_start_xy[leg.name] = self._foot_xy[leg.name]
                self._foot_z_lift[leg.name] = self._approach(self._foot_z_lift[leg.name], 0.0, z_settle_step)
                xy = self._foot_xy[leg.name]
                targets[leg.name] = (xy[0], xy[1], self._blended_z(leg.name) + self._foot_z_lift[leg.name])
            return solve_all_legs(targets, clamp=True, l_tibia_m=self.params.l_tibia_m)

        if mode == "pose":
            # Lively dance-paced expressive body motion (heave, pitch, roll, yaw) with all 6 feet planted
            t = self.time
            heave = 0.011 * math.sin(5.2 * t) * self._ramp
            roll = math.radians(6.5) * math.sin(4.8 * t) * self._ramp
            pitch = math.radians(6.0) * math.cos(4.8 * t) * self._ramp
            yaw = math.radians(7.5) * math.sin(3.2 * t) * self._ramp
            for leg in LEG_CONFIGS:
                self._in_swing[leg.name] = False
                self._swing_entry_s[leg.name] = 0.0
                self._swing_start_xy[leg.name] = self._foot_xy[leg.name]
                self._foot_z_lift[leg.name] = self._approach(self._foot_z_lift[leg.name], 0.0, z_settle_step)
                xy = self._foot_xy[leg.name]
                p_planted = (xy[0], xy[1], self._blended_z(leg.name) + self._foot_z_lift[leg.name])
                rx, ry, rz = apply_euler_xyz_inv(roll, pitch, yaw, p_planted)
                targets[leg.name] = (rx, ry, rz - heave)
            return solve_all_legs(targets, clamp=True, l_tibia_m=self.params.l_tibia_m)

        # Walking gaits: tripod, ripple, wave
        duty, phase_offsets, default_freq, max_freq, max_stride_m = _GAIT_PROFILES[mode]
        base_freq = self.params.cycle_freq_hz if self.params.cycle_freq_hz > 0 else default_freq

        # Check if command is essentially zero BEFORE advancing phase so feet settle gently
        # and stale swing targets can never snap back when walking resumes.
        cmd_mag = math.hypot(self.params.vx, self.params.vy) + 0.18 * abs(self.params.wz)
        if cmd_mag < 1e-4:
            self._ramp = 0.0
            for leg in LEG_CONFIGS:
                self._in_swing[leg.name] = False
                self._swing_entry_s[leg.name] = 0.0
                self._swing_start_xy[leg.name] = self._foot_xy[leg.name]
                self._foot_z_lift[leg.name] = self._approach(self._foot_z_lift[leg.name], 0.0, z_settle_step)
                xy = self._foot_xy[leg.name]
                targets[leg.name] = (xy[0], xy[1], self._blended_z(leg.name) + self._foot_z_lift[leg.name])
            return solve_all_legs(targets, clamp=True, l_tibia_m=self.params.l_tibia_m)

        # Speed-adaptive cadence: stay at BMS-safe base_freq for slow/cruise walking, and
        # smoothly ramp up toward max_freq when commanding high sprint speeds so every leg
        # stays within max_stride_m and STS3215 velocity limits.
        max_leg_vel = 0.0
        for leg in LEG_CONFIGS:
            bxy = self._base_targets[leg.name]
            v_fx = self.params.vx - self.params.wz * bxy[1]
            v_fy = self.params.vy + self.params.wz * bxy[0]
            max_leg_vel = max(max_leg_vel, math.hypot(v_fx, v_fy))

        freq_needed = (max_leg_vel * duty) / max_stride_m if max_stride_m > 1e-6 else base_freq
        freq = max(base_freq, min(max(base_freq, max_freq), freq_needed))
        period = 1.0 / freq
        self.phase = (self.phase + dt * freq) % 1.0

        # Compute a single uniform velocity scale across all 6 legs so every stance foot
        # translates as one rigid ground plane (zero inter-leg friction scrubbing).
        t_stance = period * duty
        max_leg_stride = max_leg_vel * t_stance

        vel_scale = min(1.0, max_stride_m / max_leg_stride) if max_leg_stride > max_stride_m else 1.0
        vx_eff = self.params.vx * vel_scale * self._ramp
        vy_eff = self.params.vy * vel_scale * self._ramp
        wz_eff = self.params.wz * vel_scale * self._ramp
        step_h = self.params.step_height * self._ramp
        preload = max(0.0, float(self.params.stance_preload)) * self._ramp

        for leg in LEG_CONFIGS:
            phi = (self.phase + phase_offsets[leg.name]) % 1.0
            in_swing = phi >= duty
            z_base = self._blended_z(leg.name)

            if not in_swing:
                self._in_swing[leg.name] = False
                self._swing_entry_s[leg.name] = 0.0
                self._foot_z_lift[leg.name] = self._approach(self._foot_z_lift[leg.name], -preload, z_settle_step)
                fx, fy = self._foot_xy[leg.name]
                v_fx = vx_eff - wz_eff * fy
                v_fy = vy_eff + wz_eff * fx
                self._foot_xy[leg.name] = (fx - v_fx * dt, fy - v_fy * dt)
            else:
                s = (phi - duty) / (1.0 - duty)
                if not self._in_swing[leg.name]:
                    self._swing_start_xy[leg.name] = self._foot_xy[leg.name]
                    self._in_swing[leg.name] = True
                    self._swing_entry_s[leg.name] = s
                s0 = self._swing_entry_s[leg.name]
                s_eff = 1.0 if s0 >= 0.999 else max(0.0, min(1.0, (s - s0) / (1.0 - s0)))
                w_xy, u_z = self._cycloid_swing(s_eff)
                self._foot_z_lift[leg.name] = -preload + u_z * (step_h + preload)
                bxy = self._base_targets[leg.name]
                v_bx = vx_eff - wz_eff * bxy[1]
                v_by = vy_eff + wz_eff * bxy[0]
                td_x = bxy[0] + 0.5 * v_bx * t_stance
                td_y = bxy[1] + 0.5 * v_by * t_stance
                sx, sy = self._swing_start_xy[leg.name]
                self._foot_xy[leg.name] = (
                    (1.0 - w_xy) * sx + w_xy * td_x,
                    (1.0 - w_xy) * sy + w_xy * td_y,
                )

            xy = self._foot_xy[leg.name]
            targets[leg.name] = (xy[0], xy[1], z_base + self._foot_z_lift[leg.name])

        return solve_all_legs(targets, clamp=True, l_tibia_m=self.params.l_tibia_m)
