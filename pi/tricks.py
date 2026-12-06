"""Choreographed real-robot tricks for the 18-DOF STS3215 Hexapod (pure Python).

All tricks are designed for real physical stability and KBT 5A BMS safety:
- Smoothstep (``3t^2 - 2t^3``) transitions from the exact starting pose (zero sudden snap)
- Strict clamping to ``KINEMATICS`` joint limits
- Safe CoM weight-shift onto 5 grounded legs before lifting Front-Right leg in ``wave_hello``
- Safe smooth cancel/settle if interrupted by stick input (while ``B`` remains instant E-Stop)

Tricks (triggered via Hold LT/RT + face button on Xbox, or keys 5/6/7/8 on keyboard):
  - ``wave_hello`` (LT + A    / 5): Shift back-left, lift Front-Right leg & wave hello 3x
  - ``bow``        (LT + X    / 6): Deep respectful nose-down play-bow with all 6 feet planted
  - ``dance``      (LT + Y    / 7): Circular hip groove + double bounce + yaw shimmy dance
  - ``stretch``    (LT + View / 8): Low crouch -> tall proud stretch -> smooth return
"""

from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

if __package__:
    from .config import KINEMATICS, LEG_CONFIGS
    from .gait import apply_euler_xyz_inv
    from .kinematics import Vec3, solve_all_legs
else:
    from config import KINEMATICS, LEG_CONFIGS
    from gait import apply_euler_xyz_inv
    from kinematics import Vec3, solve_all_legs

VALID_TRICKS: Tuple[str, ...] = ("wave_hello", "bow", "dance", "stretch")

TRICK_LABELS: Dict[str, str] = {
    "wave_hello": "Wave Hello",
    "bow": "Play Bow",
    "dance": "Groove Dance",
    "stretch": "Crouch & Stretch",
}

TRICK_DURATIONS_S: Dict[str, float] = {
    "wave_hello": 4.6,
    "bow": 3.8,
    "dance": 5.4,
    "stretch": 4.2,
}

# Index of Front-Right leg ("FR") in LEG_CONFIGS (q_index = 3*idx .. 3*idx+2)
_FR_LEG_INDEX: int = next(i for i, leg in enumerate(LEG_CONFIGS) if leg.name == "FR")


def _smoothstep(x: float) -> float:
    t = max(0.0, min(1.0, float(x)))
    return t * t * (3.0 - 2.0 * t)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _clamp_q18(q18: Sequence[float]) -> List[float]:
    c_lo, c_hi = KINEMATICS.coxa_limits_rad
    f_lo, f_hi = KINEMATICS.femur_limits_rad
    t_lo, t_hi = KINEMATICS.tibia_limits_rad
    out: List[float] = []
    for i in range(6):
        out.append(_clamp(q18[3 * i + 0], c_lo, c_hi))
        out.append(_clamp(q18[3 * i + 1], f_lo, f_hi))
        out.append(_clamp(q18[3 * i + 2], t_lo, t_hi))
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
    l_tibia_m: Optional[float] = None,
) -> List[float]:
    """Solve 6-leg IK for a trunk translation/rotation with all 6 feet planted on the ground.

    Positive ``shift_x`` moves trunk forward (+X), positive ``heave_z`` lifts trunk UP (+Z),
    positive ``pitch_rad`` pitches the nose DOWN (+Y right-hand rule), positive ``roll_rad``
    rolls right-side DOWN (+X right-hand rule).
    """
    targets: Dict[str, Vec3] = {}
    for leg in LEG_CONFIGS:
        bx, by, bz = base_targets[leg.name]
        # Ground-fixed foot expressed relative to shifted & rotated trunk frame
        rel = (bx - shift_x, by - shift_y, bz - heave_z)
        targets[leg.name] = apply_euler_xyz_inv(roll_rad, pitch_rad, yaw_rad, rel)
    return _clamp_q18(solve_all_legs(targets, clamp=True, l_tibia_m=l_tibia_m))


class TrickRunner:
    """Stateful, smoothstep-blended trick choreographer for ``WalkRuntime``."""

    def __init__(self, l_tibia_m: Optional[float] = None) -> None:
        self._l_tibia_m: Optional[float] = l_tibia_m
        self._active: bool = False
        self._name: str = ""
        self._elapsed: float = 0.0
        self._duration: float = 1.0
        self._base_targets: Dict[str, Vec3] = {}
        self._stand_q18: List[float] = []
        self._start_q18: List[float] = []
        self._last_q18: List[float] = []
        self._cancelling: bool = False
        self._cancel_elapsed: float = 0.0
        self._cancel_duration: float = 0.45
        self._cancel_from_q18: List[float] = []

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
        current_q18: Optional[Sequence[float]] = None,
    ) -> None:
        """Start a named trick smoothly from ``current_q18`` (or standing IK)."""
        key = str(trick_name).strip().lower()
        if key not in VALID_TRICKS:
            raise ValueError(f"Unknown trick '{trick_name}'; expected one of {VALID_TRICKS}")

        self._base_targets = {k: (float(v[0]), float(v[1]), float(v[2])) for k, v in base_targets.items()}
        self._stand_q18 = _clamp_q18(solve_all_legs(self._base_targets, clamp=True, l_tibia_m=self._l_tibia_m))
        if current_q18 is not None and len(current_q18) == 18:
            self._start_q18 = _clamp_q18(current_q18)
        else:
            self._start_q18 = list(self._stand_q18)
        self._last_q18 = list(self._start_q18)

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
        """Smoothly blend back to standing pose over ~0.45 s without dropping a lifted leg."""
        if not self._active or self._cancelling:
            return
        self._cancelling = True
        self._cancel_elapsed = 0.0
        self._cancel_duration = 0.55 if self._name == "wave_hello" else 0.40
        self._cancel_from_q18 = list(self._last_q18) if self._last_q18 else list(self._stand_q18)

    def _eval_wave_hello(self, t: float) -> List[float]:
        """Shift CoM back-left onto 5 legs, lift Front-Right (FR) leg & wave 3 times, lower safely."""
        # Phase timeline (total 4.6 s):
        #   0.00..0.65 s : Shift body back-left & pitch nose slightly up (5-leg stability margin)
        #   0.65..1.20 s : Raise FR leg smoothly to proud wave pose
        #   1.20..3.30 s : Wave FR coxa + tibia smoothly back & forth 3 full cycles
        #   3.30..3.95 s : Lower FR leg smoothly back onto the floor
        #   3.95..4.60 s : Recenter body smoothly back to neutral stand
        if t < 0.65:
            shift_w = _smoothstep(t / 0.65)
            lift_w = 0.0
            wave_w = 0.0
        elif t < 1.20:
            shift_w = 1.0
            lift_w = _smoothstep((t - 0.65) / 0.55)
            wave_w = 0.0
        elif t < 3.30:
            shift_w = 1.0
            lift_w = 1.0
            # Fade wave amplitude in/out smoothly at endpoints so velocity is continuous
            u = (t - 1.20) / 2.10
            env = math.sin(math.pi * max(0.0, min(1.0, u)))
            wave_w = math.sin(2.0 * math.pi * 3.0 * u) * (0.35 + 0.65 * env)
        elif t < 3.95:
            shift_w = 1.0
            lift_w = 1.0 - _smoothstep((t - 3.30) / 0.65)
            wave_w = 0.0
        else:
            shift_w = 1.0 - _smoothstep((t - 3.95) / 0.65)
            lift_w = 0.0
            wave_w = 0.0

        # Grounded 5-leg body shift: lean slightly back (-X) & left (+Y), nose slightly up (-pitch)
        q18 = _pose_body_ik(
            self._base_targets,
            shift_x=-0.015 * shift_w,
            shift_y=+0.015 * shift_w,
            heave_z=+0.004 * shift_w,
            roll_rad=math.radians(-4.0) * shift_w,
            pitch_rad=math.radians(-6.5) * shift_w,
            yaw_rad=0.0,
            l_tibia_m=self._l_tibia_m,
        )

        # Override Front-Right (FR) joint angles smoothly between grounded IK and lifted wave pose
        if lift_w > 0.0:
            i0 = 3 * _FR_LEG_INDEX
            c_gnd, f_gnd, t_gnd = q18[i0], q18[i0 + 1], q18[i0 + 2]
            c_wave = math.radians(12.0 + 22.0 * wave_w)
            f_wave = math.radians(60.0 + 4.0 * math.cos(math.pi * wave_w))
            t_wave = math.radians(-42.0 + 12.0 * wave_w)
            q18[i0 + 0] = (1.0 - lift_w) * c_gnd + lift_w * c_wave
            q18[i0 + 1] = (1.0 - lift_w) * f_gnd + lift_w * f_wave
            q18[i0 + 2] = (1.0 - lift_w) * t_gnd + lift_w * t_wave

        return _clamp_q18(q18)

    def _eval_bow(self, t: float) -> List[float]:
        """Deep, polite play-bow (all 6 feet planted): nose down + front crouch -> hold -> rise."""
        # 0.0..1.1 s down, 1.1..2.5 s hold with gentle breathing nod, 2.5..3.8 s rise smoothly
        if t < 1.1:
            w = _smoothstep(t / 1.1)
            nod = 0.0
        elif t < 2.5:
            w = 1.0
            nod = math.sin(2.0 * math.pi * (t - 1.1) / 1.4) * 0.08
        else:
            w = 1.0 - _smoothstep((t - 2.5) / 1.3)
            nod = 0.0

        return _pose_body_ik(
            self._base_targets,
            shift_x=-0.010 * w,
            shift_y=0.0,
            heave_z=-0.014 * w,
            roll_rad=0.0,
            pitch_rad=math.radians(13.0) * (w + nod),
            yaw_rad=0.0,
            l_tibia_m=self._l_tibia_m,
        )

    def _eval_dance(self, t: float) -> List[float]:
        """Choreographed 6-foot groove: circular hip sway + playful double bounce + yaw shimmy."""
        if t < 2.4:
            # Phase 1: 2 smooth circular hip grooves with C1-smooth fade-in/fade-out at 0.0 & 2.4 s
            u = t / 2.4
            env = math.sin(math.pi * u)
            env = env * env
            ang = 2.0 * math.pi * 2.0 * u
            shift_x = 0.012 * math.sin(ang) * env
            shift_y = 0.014 * math.cos(ang) * env
            heave_z = 0.006 * math.sin(2.0 * ang) * env
            roll = math.radians(6.5) * math.cos(ang) * env
            pitch = math.radians(5.5) * math.sin(ang) * env
            yaw = 0.0
        elif t < 3.8:
            # Phase 2: Playful smooth bounce + side-to-side sway (C1-smooth, BMS-safe)
            u = (t - 2.4) / 1.4
            b_env = math.sin(math.pi * u)
            b_env = b_env * b_env
            bounce = 0.5 * (1.0 - math.cos(2.0 * math.pi * u))
            shift_x = 0.0
            shift_y = 0.012 * math.sin(2.0 * math.pi * u) * b_env
            heave_z = -0.011 * bounce * b_env
            roll = math.radians(6.0) * math.sin(2.0 * math.pi * u) * b_env
            pitch = math.radians(4.0) * math.sin(2.0 * math.pi * u) * b_env
            yaw = 0.0
        else:
            # Phase 3: Smooth yaw shimmy twist + settle (1.0 cycle over 1.6 s, BMS-safe)
            u = (t - 3.8) / max(0.1, self._duration - 3.8)
            s_env = math.sin(math.pi * max(0.0, min(1.0, u)))
            s_env = s_env * s_env
            shift_x = 0.0
            shift_y = 0.0
            heave_z = 0.004 * math.sin(2.0 * math.pi * u) * s_env
            roll = math.radians(3.5) * math.sin(2.0 * math.pi * u) * s_env
            pitch = 0.0
            yaw = math.radians(7.5) * math.sin(2.0 * math.pi * u) * s_env

        return _pose_body_ik(
            self._base_targets,
            shift_x=shift_x,
            shift_y=shift_y,
            heave_z=heave_z,
            roll_rad=roll,
            pitch_rad=pitch,
            yaw_rad=yaw,
            l_tibia_m=self._l_tibia_m,
        )

    def _eval_stretch(self, t: float) -> List[float]:
        """Low defensive crouch -> proud tall stretch -> calm settle (all 6 feet planted)."""
        # 0.0..1.0 s crouch low (-18 mm), 1.0..1.5 s hold low,
        # 1.5..2.6 s rise tall (+15 mm, nose up -6 deg), 2.6..3.3 s hold tall,
        # 3.3..4.2 s glide back to neutral
        if t < 1.0:
            w = _smoothstep(t / 1.0)
            heave = -0.017 * w
            pitch = math.radians(4.0) * w
        elif t < 1.5:
            heave = -0.017
            pitch = math.radians(4.0)
        elif t < 2.6:
            w = _smoothstep((t - 1.5) / 1.1)
            heave = -0.017 * (1.0 - w) + 0.015 * w
            pitch = math.radians(4.0) * (1.0 - w) + math.radians(-6.5) * w
        elif t < 3.3:
            heave = 0.015
            pitch = math.radians(-6.5)
        else:
            w = 1.0 - _smoothstep((t - 3.3) / 0.9)
            heave = 0.015 * w
            pitch = math.radians(-6.5) * w

        return _pose_body_ik(
            self._base_targets,
            shift_x=0.0,
            shift_y=0.0,
            heave_z=heave,
            roll_rad=0.0,
            pitch_rad=pitch,
            yaw_rad=0.0,
            l_tibia_m=self._l_tibia_m,
        )

    def step(self, dt: float) -> Tuple[List[float], bool]:
        """Advance active trick by ``dt`` seconds. Returns ``(q18_rad, finished)``."""
        if not self._active:
            return (list(self._stand_q18), True)

        if self._cancelling:
            self._cancel_elapsed += dt
            w = _smoothstep(self._cancel_elapsed / self._cancel_duration)
            q18 = [
                (1.0 - w) * a + w * b
                for a, b in zip(self._cancel_from_q18, self._stand_q18)
            ]
            self._last_q18 = _clamp_q18(q18)
            if self._cancel_elapsed >= self._cancel_duration:
                self._active = False
                self._cancelling = False
                return (list(self._stand_q18), True)
            return (list(self._last_q18), False)

        self._elapsed += dt
        t = min(self._elapsed, self._duration)

        if self._name == "wave_hello":
            q_trick = self._eval_wave_hello(t)
        elif self._name == "bow":
            q_trick = self._eval_bow(t)
        elif self._name == "dance":
            q_trick = self._eval_dance(t)
        elif self._name == "stretch":
            q_trick = self._eval_stretch(t)
        else:
            q_trick = list(self._stand_q18)

        # Blend smoothly from actual starting joint pose over the first 0.25 s (zero snap)
        if t < 0.25:
            b = _smoothstep(t / 0.25)
            q_out = [(1.0 - b) * a + b * c for a, c in zip(self._start_q18, q_trick)]
        else:
            q_out = q_trick

        self._last_q18 = _clamp_q18(q_out)
        if self._elapsed >= self._duration:
            self._active = False
            return (list(self._stand_q18), True)
        return (list(self._last_q18), False)
