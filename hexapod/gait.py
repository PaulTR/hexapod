"""Smooth cycloidal trajectory gait controller for the 18-DOF STS3215 Hexapod (Raspberry Pi 5).

Supports five modes:
- ``stand``  : Static neutral stance at target body height (zero horizontal floor scrubbing)
- ``tripod`` : Fast alternating 3+3 tripod gait (FL/MR/RL vs FR/ML/RR)
- ``wave``   : Ultra-stable 5+1 wave gait (1 leg in swing at a time)
- ``ripple`` : Balanced 4+2 ripple gait (2 diagonally paired legs in swing)
- ``pose``   : Expressive body heave / pitch / roll / yaw showcase with planted feet

Uses velocity-matched rigid-plane stance motion with cycloidal mid-air swing
transitions so stance feet never fight each other on high-friction floors.
Tuned for the hexapod's Raspberry Pi 5 + 720P camera (8.0 W = 0.76 A @ 12V)
to keep steady tripod walking <= 4.80 A mean and < 6.0 A peak inside the KBT 12V
5200 mAh 5.0 A continuous / 10.0 A peak BMS envelope.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Literal, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from hexapod.ik import neutral_foot_targets_body, solve_all_legs
from hexapod.spec import LEG_CONFIGS

GaitMode = Literal["stand", "tripod", "wave", "ripple", "pose"]
VALID_GAITS: Tuple[str, ...] = ("stand", "tripod", "wave", "ripple", "pose")


@dataclass
class GaitParams:
    """Configurable locomotion command and gait shaping parameters."""

    mode: str = "tripod"
    vx: float = 0.095             # Forward velocity command (m/s)
    vy: float = 0.0               # Lateral strafe velocity command (m/s)
    wz: float = 0.0               # Yaw turn rate command (rad/s)
    body_height: float = 0.084    # Trunk midplane height above ground (m; +37.5 mm battery clearance with TPU feet)
    step_height: float = 0.015    # Peak foot clearance above neutral during swing (m)
    stance_preload: float = 0.004 # Downward stance foot press (m) to counter droop & TPU flex
    cycle_freq_hz: float = 0.72   # Step cycles per second (tripod default)
    stance_scale: float = 0.90    # Radial stance width multiplier (Pi 5 BMS-safe lever arm)


# Normalized phase offsets in [0, 1), duty factors, base/max cycle frequencies, and max stride (m)
_GAIT_PROFILES: Dict[str, Tuple[float, Dict[str, float], float, float, float]] = {
    # (duty_factor, {leg: phase_offset}, base_freq_hz, max_freq_hz, max_stride_m)
    "tripod": (
        0.50,
        {"FL": 0.0, "MR": 0.0, "RL": 0.0, "FR": 0.5, "ML": 0.5, "RR": 0.5},
        0.72,
        1.25,
        0.082,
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
        self._neutral_targets: Dict[str, np.ndarray] = neutral_foot_targets_body(
            body_height_m=None,
            stance_radius_scale=1.0,
        )
        self._base_targets: Dict[str, np.ndarray] = {}
        self._foot_xy: Dict[str, np.ndarray] = {}
        self._swing_start_xy: Dict[str, np.ndarray] = {}
        self._in_swing: Dict[str, bool] = {}
        self._swing_entry_s: Dict[str, float] = {}
        self._foot_z_lift: Dict[str, float] = {}
        self._refresh_base_targets()
        self._reset_foot_state()

    def _reset_foot_state(self) -> None:
        for leg in LEG_CONFIGS:
            xy = self._neutral_targets[leg.name][:2].copy()
            self._foot_xy[leg.name] = xy
            self._swing_start_xy[leg.name] = xy.copy()
            self._in_swing[leg.name] = False
            self._swing_entry_s[leg.name] = 0.0
            self._foot_z_lift[leg.name] = 0.0

    def _refresh_base_targets(self) -> None:
        h = max(0.062, min(0.104, float(self.params.body_height)))
        self._base_targets = neutral_foot_targets_body(
            body_height_m=h,
            stance_radius_scale=self.params.stance_scale,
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
            self.params.body_height = float(max(0.062, min(0.104, body_height)))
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

    def step(self, dt: float) -> np.ndarray:
        """Advance gait phase by ``dt`` seconds and return 18-DOF target joint angles (rad)."""
        self.time += dt
        # Smooth 0.45 s soft-start ramps for both posture & velocity (respects KBT 10A peak BMS)
        self._ramp = min(1.0, self._ramp + dt / 0.45)
        self._posture_blend = min(1.0, self._posture_blend + dt / 0.45)
        self._refresh_base_targets()

        mode = self.params.mode
        targets: Dict[str, np.ndarray] = {}
        z_settle_step = 0.10 * dt

        if mode == "stand":
            for leg in LEG_CONFIGS:
                self._in_swing[leg.name] = False
                self._swing_entry_s[leg.name] = 0.0
                self._swing_start_xy[leg.name] = self._foot_xy[leg.name].copy()
                self._foot_z_lift[leg.name] = self._approach(self._foot_z_lift[leg.name], 0.0, z_settle_step)
                xy = self._foot_xy[leg.name]
                targets[leg.name] = np.array(
                    [xy[0], xy[1], self._blended_z(leg.name) + self._foot_z_lift[leg.name]],
                    dtype=np.float64,
                )
            return solve_all_legs(targets, clamp=True)

        if mode == "pose":
            # Lively dance-paced expressive body motion (heave, pitch, roll, yaw) with all 6 feet planted
            t = self.time
            heave = 0.011 * math.sin(5.2 * t) * self._ramp
            roll = math.radians(6.5) * math.sin(4.8 * t) * self._ramp
            pitch = math.radians(6.0) * math.cos(4.8 * t) * self._ramp
            yaw = math.radians(7.5) * math.sin(3.2 * t) * self._ramp
            rot_inv = Rotation.from_euler("xyz", [roll, pitch, yaw]).inv()
            shift = np.array([0.0, 0.0, -heave], dtype=np.float64)
            for leg in LEG_CONFIGS:
                self._in_swing[leg.name] = False
                self._swing_entry_s[leg.name] = 0.0
                self._swing_start_xy[leg.name] = self._foot_xy[leg.name].copy()
                self._foot_z_lift[leg.name] = self._approach(self._foot_z_lift[leg.name], 0.0, z_settle_step)
                xy = self._foot_xy[leg.name]
                p_planted = np.array(
                    [xy[0], xy[1], self._blended_z(leg.name) + self._foot_z_lift[leg.name]],
                    dtype=np.float64,
                )
                targets[leg.name] = rot_inv.apply(p_planted) + shift
            return solve_all_legs(targets, clamp=True)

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
                self._swing_start_xy[leg.name] = self._foot_xy[leg.name].copy()
                self._foot_z_lift[leg.name] = self._approach(self._foot_z_lift[leg.name], 0.0, z_settle_step)
                xy = self._foot_xy[leg.name]
                targets[leg.name] = np.array(
                    [xy[0], xy[1], self._blended_z(leg.name) + self._foot_z_lift[leg.name]],
                    dtype=np.float64,
                )
            return solve_all_legs(targets, clamp=True)

        # Speed-adaptive cadence: stay at BMS-safe base_freq for slow/cruise walking, and
        # smoothly ramp up toward max_freq when commanding high sprint speeds so every leg
        # stays within max_stride_m and STS3215 velocity limits.
        max_leg_vel = 0.0
        for leg in LEG_CONFIGS:
            bxy = self._base_targets[leg.name][:2]
            v_fx = self.params.vx - self.params.wz * float(bxy[1])
            v_fy = self.params.vy + self.params.wz * float(bxy[0])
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

        return solve_all_legs(targets, clamp=True)
