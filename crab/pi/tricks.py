"""Choreographed real-robot crab tricks for the 24-DOF 6-Leg + Dual-Claw Crab (pure Python).

All 4 tricks keep ALL 6 walking legs (``FL, ML, RL, FR, MR, RR``) firmly planted on the floor
while animating the trunk and both front 3-DOF pincer claws (``CL, CR``) within strict joint
limits and KBT 12V 5A continuous / 10A peak BMS safety margins:
- Smoothstep (``3t^2 - 2t^3``) transitions from the exact starting pose (zero sudden snap)
- Strict clamping: ``CLAW.jaw_limits_rad`` on ``CL/CR`` claws, ``KINEMATICS.tibia_limits_rad`` on walking legs
- Safe smooth cancel/settle if interrupted by stick input (while ``B`` remains instant E-Stop)

Tricks (triggered via Hold ``RB`` + face button on Xbox, or keys ``5/6/7/8`` on keyboard):
  - ``claw_clack``     (RB + A    / 5): Proud crab stance + rhythmic alternating L/R claw snapping 3x
  - ``threat_display`` (RB + X    / 6): Rear back (-pitch), spread both claws wide & high, double snap
  - ``dance``          (RB + Y    / 7): 6-leg circular hip groove + bounce + yaw shimmy with claw pumping
  - ``scoop_lift``     (RB + View / 8): Crouch low, sweep claws to floor, pinch shut, lift proudly up
"""

from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

if __package__:
    from .config import CLAW, CLAW_NAMES, KINEMATICS, LIMB_CONFIGS, NUM_SERVOS, WALK_LEG_NAMES
    from .gait import apply_euler_xyz_inv
    from .kinematics import Vec3, clamp_claw_angles, crab_ready_claw_angles, solve_all_limbs
else:
    from config import CLAW, CLAW_NAMES, KINEMATICS, LIMB_CONFIGS, NUM_SERVOS, WALK_LEG_NAMES
    from gait import apply_euler_xyz_inv
    from kinematics import Vec3, clamp_claw_angles, crab_ready_claw_angles, solve_all_limbs

VALID_TRICKS: Tuple[str, ...] = ("claw_clack", "threat_display", "dance", "scoop_lift")

TRICK_LABELS: Dict[str, str] = {
    "claw_clack": "Claw Clack",
    "threat_display": "Threat Display",
    "dance": "Crab Dance",
    "scoop_lift": "Scoop & Lift",
}

TRICK_DURATIONS_S: Dict[str, float] = {
    "claw_clack": 4.8,
    "threat_display": 4.6,
    "dance": 5.4,
    "scoop_lift": 5.0,
}


def _smoothstep(x: float) -> float:
    t = max(0.0, min(1.0, float(x)))
    return t * t * (3.0 - 2.0 * t)


def _lerp(a: float, b: float, w: float) -> float:
    return (1.0 - w) * a + w * b


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _clamp_q24(q24: Sequence[float]) -> List[float]:
    """Clamp 24-DOF vector respecting ``CLAW.jaw_limits_rad`` on ``CL/CR`` and tibia limits on walk legs."""
    c_lo, c_hi = KINEMATICS.coxa_limits_rad
    f_lo, f_hi = KINEMATICS.femur_limits_rad
    t_lo, t_hi = KINEMATICS.tibia_limits_rad
    j_lo, j_hi = CLAW.jaw_limits_rad
    out: List[float] = []
    for idx, limb in enumerate(LIMB_CONFIGS):
        out.append(_clamp(q24[3 * idx + 0], c_lo, c_hi))
        out.append(_clamp(q24[3 * idx + 1], f_lo, f_hi))
        if limb.name in CLAW_NAMES:
            out.append(_clamp(q24[3 * idx + 2], j_lo, j_hi))
        else:
            out.append(_clamp(q24[3 * idx + 2], t_lo, t_hi))
    return out


def _pose_body_ik(
    base_targets: Mapping[str, Vec3],
    *,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
    heave_z: float = 0.0,
    roll_rad: float = 0.0,
    pitch_rad: float = 0.0,
    yaw_rad: float = 0.0,
    claw_angles: Optional[Mapping[str, Tuple[float, float, float]]] = None,
    l_tibia_m: Optional[float] = None,
) -> List[float]:
    """Solve 6-leg planted walking IK (``FL..RR``) + front crab claws (``CL, CR``).

    Positive ``shift_x`` moves trunk forward (+X), positive ``heave_z`` lifts trunk UP (+Z),
    positive ``pitch_rad`` pitches the nose DOWN (+Y right-hand rule), positive ``roll_rad``
    rolls right-side DOWN (+X right-hand rule).
    """
    targets: Dict[str, Vec3] = {}
    for leg_name in WALK_LEG_NAMES:
        bx, by, bz = base_targets[leg_name]
        # Ground-fixed foot expressed relative to shifted & rotated trunk frame
        rel = (bx - shift_x, by - shift_y, bz - heave_z)
        targets[leg_name] = apply_euler_xyz_inv(roll_rad, pitch_rad, yaw_rad, rel)

    claws = crab_ready_claw_angles() if claw_angles is None else {
        name: clamp_claw_angles(*claw_angles[name]) for name in CLAW_NAMES
    }
    return _clamp_q24(
        solve_all_limbs(targets, clamp=True, l_tibia_m=l_tibia_m, claw_angles=claws)
    )


class TrickRunner:
    """Stateful, smoothstep-blended 24-DOF 6-leg + dual-claw trick choreographer for ``WalkRuntime``."""

    def __init__(self, l_tibia_m: Optional[float] = None) -> None:
        self._l_tibia_m: Optional[float] = l_tibia_m
        self._active: bool = False
        self._name: str = ""
        self._elapsed: float = 0.0
        self._duration: float = 1.0
        self._base_targets: Dict[str, Vec3] = {}
        self._stand_q24: List[float] = []
        self._start_q24: List[float] = []
        self._last_q24: List[float] = []
        self._cancelling: bool = False
        self._cancel_elapsed: float = 0.0
        self._cancel_duration: float = 0.45
        self._cancel_from_q24: List[float] = []

    @property
    def active(self) -> bool:
        return self._active

    @property
    def name(self) -> str:
        return self._name

    @property
    def label(self) -> str:
        return TRICK_LABELS.get(self._name, self._name)

    @property
    def progress(self) -> float:
        if not self._active or self._duration <= 0.0:
            return 0.0
        return max(0.0, min(1.0, self._elapsed / self._duration))

    def start(
        self,
        trick_name: str,
        base_targets: Mapping[str, Vec3],
        current_q24: Optional[Sequence[float]] = None,
    ) -> None:
        """Start a named crab trick smoothly from ``current_q24`` (or standing crab IK)."""
        key = str(trick_name).strip().lower()
        if key not in VALID_TRICKS:
            raise ValueError(f"Unknown trick '{trick_name}'; expected one of {VALID_TRICKS}")

        self._base_targets = {
            leg_name: (
                float(base_targets[leg_name][0]),
                float(base_targets[leg_name][1]),
                float(base_targets[leg_name][2]),
            )
            for leg_name in WALK_LEG_NAMES
        }
        self._stand_q24 = _clamp_q24(
            solve_all_limbs(
                self._base_targets,
                clamp=True,
                l_tibia_m=self._l_tibia_m,
                claw_angles=crab_ready_claw_angles(),
            )
        )
        if current_q24 is not None and len(current_q24) == NUM_SERVOS:
            self._start_q24 = _clamp_q24(current_q24)
        else:
            self._start_q24 = list(self._stand_q24)
        self._last_q24 = list(self._start_q24)

        self._name = key
        self._duration = TRICK_DURATIONS_S[key]
        self._elapsed = 0.0
        self._cancelling = False
        self._cancel_elapsed = 0.0
        self._active = True

    def abort_immediate(self) -> None:
        """Hard-stop internal state (called on E-Stop / disarm)."""
        self._active = False
        self._cancelling = False
        self._name = ""
        self._elapsed = 0.0

    def request_cancel(self) -> None:
        """Smoothly blend back to neutral 6-leg crab stance over >= 0.50 s (< 3.5 deg/tick)."""
        if not self._active or self._cancelling:
            return
        self._cancelling = True
        self._cancel_elapsed = 0.0
        self._cancel_from_q24 = list(self._last_q24) if self._last_q24 else list(self._stand_q24)
        max_delta = max(
            (abs(a - b) for a, b in zip(self._cancel_from_q24, self._stand_q24)),
            default=0.0,
        )
        # Smoothstep peak slope is 1.5 / duration; cap peak angular rate <= 2.4 rad/s (< 2.8 deg/tick)
        self._cancel_duration = max(0.50, (1.5 * max_delta) / 2.4)

    def _eval_claw_clack(self, t: float) -> List[float]:
        """Proud 6-leg crab stance + rhythmic alternating left/right claw snapping 3x."""
        c0 = CLAW.ready_coxa_rad
        f0 = CLAW.ready_femur_rad
        j0 = CLAW.ready_angle_rad
        j_open = math.radians(-82.0)
        j_shut = math.radians(-14.0)
        j_mid = 0.5 * (j_open + j_shut)
        j_amp = 0.5 * (j_shut - j_open)

        if t < 0.60:
            w = _smoothstep(t / 0.60)
            stance_w = w
            cl_c = _lerp(-c0, math.radians(-4.0), w)
            cr_c = _lerp(c0, math.radians(4.0), w)
            cl_f = _lerp(f0, math.radians(42.0), w)
            cr_f = _lerp(f0, math.radians(42.0), w)
            cl_j = _lerp(j0, j_mid, w)
            cr_j = _lerp(j0, j_mid, w)
            sway_roll = 0.0
            sway_yaw = 0.0
        elif t < 4.20:
            stance_w = 1.0
            u = (t - 0.60) / 3.60  # 3 full cycles -> 0.833 Hz (< 3.5 deg/tick jaw rate)
            ang = 2.0 * math.pi * 3.0 * u
            env = math.sin(math.pi * max(0.0, min(1.0, u)))
            env_w = _smoothstep(min(u / 0.12, (1.0 - u) / 0.12))
            cl_snap = math.sin(ang) * env_w
            cr_snap = -math.sin(ang) * env_w
            cl_c = math.radians(-4.0) + math.radians(8.0) * math.sin(ang) * env_w
            cr_c = math.radians(4.0) + math.radians(8.0) * math.sin(ang) * env_w
            cl_f = math.radians(42.0) + math.radians(7.0) * cl_snap
            cr_f = math.radians(42.0) + math.radians(7.0) * cr_snap
            cl_j = j_mid + j_amp * cl_snap
            cr_j = j_mid + j_amp * cr_snap
            sway_roll = math.radians(3.0) * math.sin(ang) * env
            sway_yaw = math.radians(3.8) * math.sin(ang) * env
        else:
            w = 1.0 - _smoothstep((t - 4.20) / 0.60)
            stance_w = w
            cl_c = _lerp(-c0, math.radians(-4.0), w)
            cr_c = _lerp(c0, math.radians(4.0), w)
            cl_f = _lerp(f0, math.radians(42.0), w)
            cr_f = _lerp(f0, math.radians(42.0), w)
            cl_j = _lerp(j0, j_mid, w)
            cr_j = _lerp(j0, j_mid, w)
            sway_roll = 0.0
            sway_yaw = 0.0

        return _pose_body_ik(
            self._base_targets,
            shift_x=-0.004 * stance_w,
            shift_y=0.0,
            heave_z=0.006 * stance_w,
            roll_rad=sway_roll,
            pitch_rad=math.radians(-5.0) * stance_w,
            yaw_rad=sway_yaw,
            claw_angles={
                "CL": (cl_c, cl_f, cl_j),
                "CR": (cr_c, cr_f, cr_j),
            },
            l_tibia_m=self._l_tibia_m,
        )

    def _eval_threat_display(self, t: float) -> List[float]:
        """Classic defensive crab threat display: rear back, spread claws wide & high, double snap."""
        c0 = CLAW.ready_coxa_rad
        f0 = CLAW.ready_femur_rad
        j0 = CLAW.ready_angle_rad
        c_wide = math.radians(20.0)   # CL +20 deg outward, CR -20 deg outward (clear of FL/FR)
        f_high = math.radians(56.0)
        j_open = CLAW.open_angle_rad
        j_shut = math.radians(-14.0)

        if t < 0.95:
            w = _smoothstep(t / 0.95)
            snap = 0.0
            nod = 0.0
        elif t < 3.65:
            w = 1.0
            u = (t - 0.95) / 2.70  # 2 menacing snaps over 2.70 s
            snap = 0.5 * (1.0 - math.cos(2.0 * math.pi * 2.0 * u))
            nod = math.sin(2.0 * math.pi * 2.0 * u)
        else:
            w = 1.0 - _smoothstep((t - 3.65) / 0.95)
            snap = 0.0
            nod = 0.0

        cl_c = _lerp(-c0, c_wide, w) - math.radians(8.0) * snap * w
        cr_c = _lerp(c0, -c_wide, w) + math.radians(8.0) * snap * w
        cl_f = _lerp(f0, f_high, w) + math.radians(5.0) * nod * w
        cr_f = _lerp(f0, f_high, w) + math.radians(5.0) * nod * w
        j_base = _lerp(j0, j_open, w)
        j_cmd = _lerp(j_base, j_shut, snap * w)

        return _pose_body_ik(
            self._base_targets,
            shift_x=-0.009 * w,
            shift_y=0.0,
            heave_z=0.008 * w,
            roll_rad=0.0,
            pitch_rad=math.radians(-8.5) * w + math.radians(-2.0) * nod * w,
            yaw_rad=0.0,
            claw_angles={
                "CL": (cl_c, cl_f, j_cmd),
                "CR": (cr_c, cr_f, j_cmd),
            },
            l_tibia_m=self._l_tibia_m,
        )

    def _eval_dance(self, t: float) -> List[float]:
        """6-leg circular hip groove + bounce + yaw shimmy with rhythmic crab claw pumping."""
        c0 = CLAW.ready_coxa_rad
        f0 = CLAW.ready_femur_rad
        j0 = CLAW.ready_angle_rad

        if t < 2.4:
            # Phase 1: 2 smooth circular hip grooves + alternating claw pumping
            u = t / 2.4
            env = math.sin(math.pi * u)
            env = env * env
            ang = 2.0 * math.pi * 2.0 * u
            shift_x = 0.010 * math.sin(ang) * env
            shift_y = 0.012 * math.cos(ang) * env
            heave_z = 0.006 * math.sin(2.0 * ang) * env
            roll = math.radians(6.0) * math.cos(ang) * env
            pitch = math.radians(5.0) * math.sin(ang) * env
            yaw = 0.0
            cl_c = -c0 + math.radians(12.0) * math.cos(ang) * env
            cr_c = c0 + math.radians(12.0) * math.cos(ang) * env
            cl_f = f0 + math.radians(16.0) * math.sin(ang) * env
            cr_f = f0 - math.radians(16.0) * math.sin(ang) * env
            cl_j = j0 + math.radians(26.0) * math.sin(ang) * env
            cr_j = j0 - math.radians(26.0) * math.sin(ang) * env
        elif t < 3.8:
            # Phase 2: Playful smooth bounce + side-to-side sway + synchronized claw pump
            u = (t - 2.4) / 1.4
            b_env = math.sin(math.pi * u)
            b_env = b_env * b_env
            bounce = 0.5 * (1.0 - math.cos(2.0 * math.pi * u))
            shift_x = 0.0
            shift_y = 0.011 * math.sin(2.0 * math.pi * u) * b_env
            heave_z = -0.011 * bounce * b_env
            roll = math.radians(5.5) * math.sin(2.0 * math.pi * u) * b_env
            pitch = math.radians(4.0) * math.sin(2.0 * math.pi * u) * b_env
            yaw = 0.0
            cl_c = -c0 - math.radians(10.0) * math.sin(2.0 * math.pi * u) * b_env
            cr_c = c0 - math.radians(10.0) * math.sin(2.0 * math.pi * u) * b_env
            cl_f = f0 + math.radians(15.0) * bounce * b_env
            cr_f = f0 + math.radians(15.0) * bounce * b_env
            cl_j = j0 - math.radians(22.0) * bounce * b_env
            cr_j = j0 - math.radians(22.0) * bounce * b_env
        else:
            # Phase 3: Smooth yaw shimmy twist + celebratory claw clack + settle
            u = (t - 3.8) / max(0.1, self._duration - 3.8)
            s_env = math.sin(math.pi * max(0.0, min(1.0, u)))
            s_env = s_env * s_env
            ang = 2.0 * math.pi * u
            shift_x = 0.0
            shift_y = 0.0
            heave_z = 0.005 * math.sin(ang) * s_env
            roll = math.radians(3.5) * math.sin(ang) * s_env
            pitch = 0.0
            yaw = math.radians(7.5) * math.sin(ang) * s_env
            cl_c = -c0 + math.radians(10.0) * math.sin(ang) * s_env
            cr_c = c0 - math.radians(10.0) * math.sin(ang) * s_env
            cl_f = f0 + math.radians(14.0) * s_env
            cr_f = f0 + math.radians(14.0) * s_env
            cl_j = j0 + math.radians(19.0) * math.sin(2.0 * ang) * s_env
            cr_j = j0 + math.radians(19.0) * math.sin(2.0 * ang) * s_env

        return _pose_body_ik(
            self._base_targets,
            shift_x=shift_x,
            shift_y=shift_y,
            heave_z=heave_z,
            roll_rad=roll,
            pitch_rad=pitch,
            yaw_rad=yaw,
            claw_angles={
                "CL": (cl_c, cl_f, cl_j),
                "CR": (cr_c, cr_f, cr_j),
            },
            l_tibia_m=self._l_tibia_m,
        )

    def _eval_scoop_lift(self, t: float) -> List[float]:
        """Crouch low, sweep both claws forward-down to floor, pinch shut, and lift proudly up."""
        c0 = CLAW.ready_coxa_rad
        f0 = CLAW.ready_femur_rad
        j0 = CLAW.ready_angle_rad
        c_scoop = math.radians(8.0)
        c_lift = math.radians(14.0)
        f_low = math.radians(-14.0)
        f_high = math.radians(48.0)
        j_open = CLAW.open_angle_rad
        j_shut = CLAW.closed_angle_rad
        j_drop = math.radians(-76.0)

        if t < 1.05:
            w = _smoothstep(t / 1.05)
            shift_x = _lerp(0.0, 0.006, w)
            heave = _lerp(0.0, -0.015, w)
            pitch = _lerp(0.0, math.radians(5.5), w)
            cl_c = _lerp(-c0, -c_scoop, w)
            cr_c = _lerp(c0, c_scoop, w)
            cl_f = _lerp(f0, f_low, w)
            cr_f = _lerp(f0, f_low, w)
            jaw = _lerp(j0, j_open, w)
        elif t < 1.85:
            w = _smoothstep((t - 1.05) / 0.80)
            shift_x = 0.006
            heave = -0.015
            pitch = math.radians(5.5)
            cl_c = -c_scoop
            cr_c = c_scoop
            cl_f = f_low
            cr_f = f_low
            jaw = _lerp(j_open, j_shut, w)
        elif t < 2.95:
            w = _smoothstep((t - 1.85) / 1.10)
            shift_x = _lerp(0.006, -0.006, w)
            heave = _lerp(-0.015, 0.008, w)
            pitch = _lerp(math.radians(5.5), math.radians(-6.0), w)
            cl_c = _lerp(-c_scoop, -c_lift, w)
            cr_c = _lerp(c_scoop, c_lift, w)
            cl_f = _lerp(f_low, f_high, w)
            cr_f = _lerp(f_low, f_high, w)
            jaw = j_shut
        elif t < 3.55:
            shift_x = -0.006
            heave = 0.008
            pitch = math.radians(-6.0)
            cl_c = -c_lift
            cr_c = c_lift
            cl_f = f_high
            cr_f = f_high
            jaw = j_shut
        elif t < 4.25:
            w = _smoothstep((t - 3.55) / 0.70)
            shift_x = -0.006
            heave = 0.008
            pitch = math.radians(-6.0)
            cl_c = -c_lift
            cr_c = c_lift
            cl_f = f_high
            cr_f = f_high
            jaw = _lerp(j_shut, j_drop, w)
        else:
            w = _smoothstep((t - 4.25) / 0.75)
            shift_x = _lerp(-0.006, 0.0, w)
            heave = _lerp(0.008, 0.0, w)
            pitch = _lerp(math.radians(-6.0), 0.0, w)
            cl_c = _lerp(-c_lift, -c0, w)
            cr_c = _lerp(c_lift, c0, w)
            cl_f = _lerp(f_high, f0, w)
            cr_f = _lerp(f_high, f0, w)
            jaw = _lerp(j_drop, j0, w)

        return _pose_body_ik(
            self._base_targets,
            shift_x=shift_x,
            shift_y=0.0,
            heave_z=heave,
            roll_rad=0.0,
            pitch_rad=pitch,
            yaw_rad=0.0,
            claw_angles={
                "CL": (cl_c, cl_f, jaw),
                "CR": (cr_c, cr_f, jaw),
            },
            l_tibia_m=self._l_tibia_m,
        )

    def step(self, dt: float) -> Tuple[List[float], bool]:
        """Advance active trick by ``dt`` seconds. Returns ``(q24_rad, finished)``."""
        if not self._active:
            return (list(self._stand_q24), True)

        if self._cancelling:
            self._cancel_elapsed += dt
            w = _smoothstep(self._cancel_elapsed / self._cancel_duration)
            q24 = [
                (1.0 - w) * a + w * b
                for a, b in zip(self._cancel_from_q24, self._stand_q24)
            ]
            self._last_q24 = _clamp_q24(q24)
            if self._cancel_elapsed >= self._cancel_duration:
                self._active = False
                self._cancelling = False
                return (list(self._stand_q24), True)
            return (list(self._last_q24), False)

        self._elapsed += dt
        t = min(self._elapsed, self._duration)

        if self._name == "claw_clack":
            q_trick = self._eval_claw_clack(t)
        elif self._name == "threat_display":
            q_trick = self._eval_threat_display(t)
        elif self._name == "dance":
            q_trick = self._eval_dance(t)
        elif self._name == "scoop_lift":
            q_trick = self._eval_scoop_lift(t)
        else:
            q_trick = list(self._stand_q24)

        # Blend smoothly from actual starting joint pose over the first 0.50 s
        if t < 0.50:
            b = _smoothstep(t / 0.50)
            q_out = [(1.0 - b) * a + b * c for a, c in zip(self._start_q24, q_trick)]
        else:
            q_out = q_trick

        self._last_q24 = _clamp_q24(q_out)
        if self._elapsed >= self._duration:
            self._active = False
            return (list(self._stand_q24), True)
        return (list(self._last_q24), False)
