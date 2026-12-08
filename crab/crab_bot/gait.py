"""Smooth 6-leg cycloidal gait + independent 2x3-DOF front claw controller for the 24-DOF Crab Robot.

Supports five locomotion modes on the 6 walking legs (``FL, ML, RL, FR, MR, RR``):
- ``stand``  : Static neutral 6-leg stance at target body height (zero horizontal floor scrubbing)
- ``tripod`` : Default alternating 3+3 tripod gait (FL/MR/RL vs FR/ML/RR, 0.72 Hz, duty 0.50)
- ``ripple`` : Balanced 4+2 ripple gait (0.58 Hz, duty 2/3)
- ``wave``   : Ultra-stable 5+1 wave gait (0.38 Hz, duty 5/6)
- ``pose``   : Expressive body heave / pitch / roll / yaw showcase with planted feet + lively claws

Simultaneously drives the two front 3-DOF pincer claws (``CL, CR``) independently with
slew-rate limiting via ``set_claws(...)`` and ``reset_claws()`` at any time while standing or walking.
Uses exact closed-form pure-math rotations for bit-for-bit numerical parity (< 1e-9 rad) with ``pi/gait.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Literal, Optional, Sequence, Tuple

import numpy as np

from crab_bot.ik import (
    clamp_claw_angles,
    claw_pinch_to_angle_rad,
    crab_ready_claw_angles,
    neutral_foot_targets_body,
    solve_all_limbs,
)
from crab_bot.spec import CLAW, CLAW_NAMES, WALK_LEG_CONFIGS

GaitMode = Literal["stand", "tripod", "wave", "ripple", "pose"]
VALID_GAITS: Tuple[str, ...] = ("stand", "tripod", "wave", "ripple", "pose")

# Smooth claw slew limits (keeps 50 Hz servo step <= 3.5 deg/tick and BMS spike-free)
CLAW_ARM_SLEW_RAD_S: float = 2.2
CLAW_JAW_SLEW_RAD_S: float = 3.0

MIN_BODY_HEIGHT_M: float = 0.062
MAX_BODY_HEIGHT_M: float = 0.104


@dataclass
class GaitParams:
    """Configurable locomotion command and 6-leg gait shaping parameters."""

    mode: str = "tripod"
    vx: float = 0.095                  # Forward velocity command (m/s)
    vy: float = 0.0                    # Lateral strafe velocity command (m/s)
    wz: float = 0.0                    # Yaw turn rate command (rad/s)
    body_height: float = 0.084         # Trunk midplane height above ground (m)
    step_height: float = 0.018         # Peak foot clearance above neutral during swing (m)
    stance_preload: float = 0.004      # Downward stance foot press (m) to counter droop & TPU flex
    cycle_freq_hz: float = 0.72        # Step cycles per second (tripod default)
    stance_scale: float = 0.88         # Radial stance width multiplier (24-servo + Pi 5 BMS-safe lever arm)
    l_tibia_m: Optional[float] = None  # Active tibia reach (m); None = KINEMATICS.l_tibia_m
    min_body_height: float = MIN_BODY_HEIGHT_M
    max_body_height: float = MAX_BODY_HEIGHT_M


# Normalized phase offsets in [0, 1), duty factors, default cycle frequencies, and max stride (m)
_GAIT_PROFILES: Dict[str, Tuple[float, Dict[str, float], float, float]] = {
    # (duty_factor, {leg: phase_offset}, default_freq_hz, max_stride_m)
    "tripod": (
        0.50,
        {"FL": 0.0, "MR": 0.0, "RL": 0.0, "FR": 0.5, "ML": 0.5, "RR": 0.5},
        0.72,
        0.068,
    ),
    "ripple": (
        2.0 / 3.0,
        {"FL": 0.0, "RR": 0.0, "MR": 1.0 / 3.0, "ML": 1.0 / 3.0, "RL": 2.0 / 3.0, "FR": 2.0 / 3.0},
        0.58,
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
        0.082,
    ),
}


def euler_xyz_rotation_matrix(
    roll: float,
    pitch: float,
    yaw: float,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
    """Return 3x3 extrinsic XYZ Euler rotation matrix ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
    cx, sx = math.cos(roll), math.sin(roll)
    cy, sy = math.cos(pitch), math.sin(pitch)
    cz, sz = math.cos(yaw), math.sin(yaw)

    return (
        (cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx),
        (sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx),
        (-sy, cy * sx, cy * cx),
    )


def apply_euler_xyz_inv(
    roll: float,
    pitch: float,
    yaw: float,
    vec: Sequence[float],
) -> Tuple[float, float, float]:
    """Apply inverse extrinsic XYZ Euler rotation (``R^T @ vec``)."""
    m = euler_xyz_rotation_matrix(roll, pitch, yaw)
    x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
    return (
        m[0][0] * x + m[1][0] * y + m[2][0] * z,
        m[0][1] * x + m[1][1] * y + m[2][1] * z,
        m[0][2] * x + m[1][2] * y + m[2][2] * z,
    )


class GaitController:
    """Stateful 6-leg velocity-matched stance + C1 cycloidal swing + dual front-claw controller."""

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
        self._neutral_targets: Dict[str, np.ndarray] = neutral_foot_targets_body(
            body_height_m=None,
            stance_radius_scale=1.0,
            l_tibia_m=self.params.l_tibia_m,
        )
        self._base_targets: Dict[str, np.ndarray] = {}
        self._foot_xy: Dict[str, np.ndarray] = {}
        self._swing_start_xy: Dict[str, np.ndarray] = {}
        self._in_swing: Dict[str, bool] = {}
        self._swing_entry_s: Dict[str, float] = {}
        self._foot_z_lift: Dict[str, float] = {}

        # Front crab claws (CL, CR) targets & slewed current angles (coxa, femur, jaw)
        ready = crab_ready_claw_angles()
        self._claw_targets: Dict[str, Tuple[float, float, float]] = {
            "CL": ready["CL"],
            "CR": ready["CR"],
        }
        self._claw_angles: Dict[str, Tuple[float, float, float]] = {
            "CL": ready["CL"],
            "CR": ready["CR"],
        }
        self._claw_override: bool = False

        self._refresh_base_targets()
        self._reset_foot_state()

    @property
    def claw_angles(self) -> Dict[str, Tuple[float, float, float]]:
        """Current slewed ``(coxa, femur, jaw)`` angles (rad) for ``CL`` and ``CR``."""
        return {"CL": self._claw_angles["CL"], "CR": self._claw_angles["CR"]}

    @property
    def claw_targets(self) -> Dict[str, Tuple[float, float, float]]:
        """Current commanded ``(coxa, femur, jaw)`` target angles (rad) for ``CL`` and ``CR``."""
        return {"CL": self._claw_targets["CL"], "CR": self._claw_targets["CR"]}

    def _reset_foot_state(self) -> None:
        for leg in WALK_LEG_CONFIGS:
            xy = self._neutral_targets[leg.name][:2].copy()
            self._foot_xy[leg.name] = xy
            self._swing_start_xy[leg.name] = xy.copy()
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
        ready = crab_ready_claw_angles()
        self._claw_targets = {"CL": ready["CL"], "CR": ready["CR"]}
        self._claw_angles = {"CL": ready["CL"], "CR": ready["CR"]}
        self._claw_override = False
        self._refresh_base_targets()
        self._reset_foot_state()

    def reset_claws(self) -> None:
        """Return both front crab claws smoothly toward ready pose and clear pose override."""
        ready = crab_ready_claw_angles()
        self._claw_targets = {"CL": ready["CL"], "CR": ready["CR"]}
        self._claw_override = False

    def set_claws(
        self,
        left_yaw: float | None = None,
        left_pitch: float | None = None,
        left_pinch: float | None = None,
        right_yaw: float | None = None,
        right_pitch: float | None = None,
        right_pinch: float | None = None,
    ) -> None:
        """Command front crab claws (``CL`` & ``CR``) independently while walking or standing."""
        any_set = any(
            v is not None
            for v in (left_yaw, left_pitch, left_pinch, right_yaw, right_pitch, right_pinch)
        )
        if not any_set:
            return

        cl_c, cl_f, cl_j = self._claw_targets["CL"]
        if left_yaw is not None:
            cl_c = float(left_yaw)
        if left_pitch is not None:
            cl_f = float(left_pitch)
        if left_pinch is not None:
            cl_j = claw_pinch_to_angle_rad(left_pinch)
        self._claw_targets["CL"] = clamp_claw_angles(cl_c, cl_f, cl_j)

        cr_c, cr_f, cr_j = self._claw_targets["CR"]
        if right_yaw is not None:
            cr_c = float(right_yaw)
        if right_pitch is not None:
            cr_f = float(right_pitch)
        if right_pinch is not None:
            cr_j = claw_pinch_to_angle_rad(right_pinch)
        self._claw_targets["CR"] = clamp_claw_angles(cr_c, cr_f, cr_j)
        self._claw_override = True

    def _step_claws(self, dt: float, animate_pose: bool = False) -> Dict[str, Tuple[float, float, float]]:
        """Smoothly slew ``CL`` & ``CR`` claw angles toward active targets."""
        arm_step = CLAW_ARM_SLEW_RAD_S * max(0.0, float(dt))
        jaw_step = CLAW_JAW_SLEW_RAD_S * max(0.0, float(dt))

        if animate_pose and not self._claw_override:
            t = self.time
            r = self._ramp
            cl_tgt = clamp_claw_angles(
                -CLAW.ready_coxa_rad + math.radians(8.0) * math.sin(3.2 * t) * r,
                CLAW.ready_femur_rad + math.radians(10.0) * math.sin(5.2 * t) * r,
                CLAW.ready_angle_rad + math.radians(16.0) * math.sin(4.8 * t) * r,
            )
            cr_tgt = clamp_claw_angles(
                CLAW.ready_coxa_rad + math.radians(8.0) * math.sin(3.2 * t) * r,
                CLAW.ready_femur_rad - math.radians(10.0) * math.sin(5.2 * t) * r,
                CLAW.ready_angle_rad - math.radians(16.0) * math.sin(4.8 * t) * r,
            )
            desired = {"CL": cl_tgt, "CR": cr_tgt}
        else:
            desired = self._claw_targets

        for name in CLAW_NAMES:
            cc, cf, cj = self._claw_angles[name]
            tc, tf, tj = desired[name]
            self._claw_angles[name] = clamp_claw_angles(
                self._approach(cc, tc, arm_step),
                self._approach(cf, tf, arm_step),
                self._approach(cj, tj, jaw_step),
            )
        return self._claw_angles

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
            for leg in WALK_LEG_CONFIGS:
                self._in_swing[leg.name] = False
                self._swing_entry_s[leg.name] = 0.0
                self._swing_start_xy[leg.name] = self._foot_xy[leg.name].copy()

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
        """C1 smooth cycloidal swing curve for s in [0, 1] with zero start/end velocity."""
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

    def step(self, dt: float) -> np.ndarray:
        """Advance gait phase and claw slew by ``dt`` seconds and return 24-DOF target angles (rad)."""
        self.time += dt
        # Smooth 0.45 s soft-start ramps for both posture & velocity (respects KBT 10A peak BMS)
        self._ramp = min(1.0, self._ramp + dt / 0.45)
        self._posture_blend = min(1.0, self._posture_blend + dt / 0.45)
        self._refresh_base_targets()

        mode = self.params.mode
        targets: Dict[str, np.ndarray] = {}
        z_settle_step = 0.10 * dt

        if mode == "stand":
            claws = self._step_claws(dt, animate_pose=False)
            for leg in WALK_LEG_CONFIGS:
                self._in_swing[leg.name] = False
                self._swing_entry_s[leg.name] = 0.0
                self._swing_start_xy[leg.name] = self._foot_xy[leg.name].copy()
                self._foot_z_lift[leg.name] = self._approach(self._foot_z_lift[leg.name], 0.0, z_settle_step)
                xy = self._foot_xy[leg.name]
                targets[leg.name] = np.array(
                    [xy[0], xy[1], self._blended_z(leg.name) + self._foot_z_lift[leg.name]],
                    dtype=np.float64,
                )
            return solve_all_limbs(targets, clamp=True, l_tibia_m=self.params.l_tibia_m, claw_angles=claws)

        if mode == "pose":
            # Lively dance-paced expressive 6-leg body motion (heave, pitch, roll, yaw) + animated claws
            claws = self._step_claws(dt, animate_pose=True)
            t = self.time
            heave = 0.011 * math.sin(5.2 * t) * self._ramp
            roll = math.radians(6.5) * math.sin(4.8 * t) * self._ramp
            pitch = math.radians(6.0) * math.cos(4.8 * t) * self._ramp
            yaw = math.radians(7.5) * math.sin(3.2 * t) * self._ramp
            for leg in WALK_LEG_CONFIGS:
                self._in_swing[leg.name] = False
                self._swing_entry_s[leg.name] = 0.0
                self._swing_start_xy[leg.name] = self._foot_xy[leg.name].copy()
                self._foot_z_lift[leg.name] = self._approach(self._foot_z_lift[leg.name], 0.0, z_settle_step)
                xy = self._foot_xy[leg.name]
                p_planted = (
                    float(xy[0]),
                    float(xy[1]),
                    self._blended_z(leg.name) + self._foot_z_lift[leg.name],
                )
                rx, ry, rz = apply_euler_xyz_inv(roll, pitch, yaw, p_planted)
                targets[leg.name] = np.array([rx, ry, rz - heave], dtype=np.float64)
            return solve_all_limbs(targets, clamp=True, l_tibia_m=self.params.l_tibia_m, claw_angles=claws)

        # Walking gaits: tripod, ripple, wave
        claws = self._step_claws(dt, animate_pose=False)
        duty, phase_offsets, default_freq, max_stride_m = _GAIT_PROFILES[mode]
        freq = self.params.cycle_freq_hz if self.params.cycle_freq_hz > 0 else default_freq
        period = 1.0 / freq

        # Check if command is essentially zero BEFORE advancing phase so feet settle gently
        # and stale swing targets can never snap back when walking resumes.
        cmd_mag = math.hypot(self.params.vx, self.params.vy) + 0.18 * abs(self.params.wz)
        if cmd_mag < 1e-4:
            self._ramp = 0.0
            for leg in WALK_LEG_CONFIGS:
                self._in_swing[leg.name] = False
                self._swing_entry_s[leg.name] = 0.0
                self._swing_start_xy[leg.name] = self._foot_xy[leg.name].copy()
                self._foot_z_lift[leg.name] = self._approach(self._foot_z_lift[leg.name], 0.0, z_settle_step)
                xy = self._foot_xy[leg.name]
                targets[leg.name] = np.array(
                    [xy[0], xy[1], self._blended_z(leg.name) + self._foot_z_lift[leg.name]],
                    dtype=np.float64,
                )
            return solve_all_limbs(targets, clamp=True, l_tibia_m=self.params.l_tibia_m, claw_angles=claws)

        self.phase = (self.phase + dt * freq) % 1.0

        # Compute a single uniform velocity scale across all 6 walking legs so every stance foot
        # translates as one rigid ground plane (zero inter-leg friction scrubbing).
        t_stance = period * duty
        max_leg_stride = 0.0
        for leg in WALK_LEG_CONFIGS:
            bxy = self._base_targets[leg.name][:2]
            v_fx = self.params.vx - self.params.wz * float(bxy[1])
            v_fy = self.params.vy + self.params.wz * float(bxy[0])
            max_leg_stride = max(max_leg_stride, math.hypot(v_fx, v_fy) * t_stance)

        vel_scale = min(1.0, max_stride_m / max_leg_stride) if max_leg_stride > max_stride_m else 1.0
        vx_eff = self.params.vx * vel_scale * self._ramp
        vy_eff = self.params.vy * vel_scale * self._ramp
        wz_eff = self.params.wz * vel_scale * self._ramp
        step_h = self.params.step_height * self._ramp
        preload = max(0.0, float(self.params.stance_preload)) * self._ramp

        for leg in WALK_LEG_CONFIGS:
            phi = (self.phase + phase_offsets[leg.name]) % 1.0
            in_swing = phi >= duty
            z_base = self._blended_z(leg.name)

            if not in_swing:
                self._in_swing[leg.name] = False
                self._swing_entry_s[leg.name] = 0.0
                self._foot_z_lift[leg.name] = self._approach(self._foot_z_lift[leg.name], -preload, z_settle_step)
                fx, fy = float(self._foot_xy[leg.name][0]), float(self._foot_xy[leg.name][1])
                v_fx = vx_eff - wz_eff * fy
                v_fy = vy_eff + wz_eff * fx
                self._foot_xy[leg.name] = np.array([fx - v_fx * dt, fy - v_fy * dt], dtype=np.float64)
            else:
                s = (phi - duty) / (1.0 - duty)
                if not self._in_swing[leg.name]:
                    self._swing_start_xy[leg.name] = self._foot_xy[leg.name].copy()
                    self._in_swing[leg.name] = True
                    self._swing_entry_s[leg.name] = s
                s0 = self._swing_entry_s[leg.name]
                s_eff = 1.0 if s0 >= 0.999 else max(0.0, min(1.0, (s - s0) / (1.0 - s0)))
                w_xy, u_z = self._cycloid_swing(s_eff)
                self._foot_z_lift[leg.name] = -preload + u_z * (step_h + preload)
                bxy = self._base_targets[leg.name][:2]
                v_bx = vx_eff - wz_eff * float(bxy[1])
                v_by = vy_eff + wz_eff * float(bxy[0])
                td_xy = np.array(
                    [float(bxy[0]) + 0.5 * v_bx * t_stance, float(bxy[1]) + 0.5 * v_by * t_stance],
                    dtype=np.float64,
                )
                self._foot_xy[leg.name] = (1.0 - w_xy) * self._swing_start_xy[leg.name] + w_xy * td_xy

            xy = self._foot_xy[leg.name]
            targets[leg.name] = np.array([xy[0], xy[1], z_base + self._foot_z_lift[leg.name]], dtype=np.float64)

        return solve_all_limbs(targets, clamp=True, l_tibia_m=self.params.l_tibia_m, claw_angles=claws)
