"""Pure-Python closed-form analytical 3-DOF leg inverse & forward kinematics + claw helpers.

Zero third-party dependencies (``math`` only). Exact numerical parity (< 1e-9 rad)
with ``crab_bot/ik.py``:
- Body (``trunk``) frame: +X forward, +Y left, +Z up, origin at chassis midplane.
- Limb local hip frame: origin at ``(hip_x, hip_y, 0)``, rotated about +Z by ``mount_yaw``.
- Joint axes:
  * ``q_coxa``  about local ``+Z`` (yaw)
  * ``q_femur`` about local ``-Y`` (+q pitches UP)
  * ``q_tibia`` about local ``-Y`` (-q folds DOWN; jaw pinch on CL/CR claws)
- 24-DOF joint vector ordering matches ``LIMB_CONFIGS``:
  ``FL, ML, RL, FR, MR, RR`` (6 walking legs, indices 0..17) + ``CL, CR`` (2 front claws, indices 18..23).
"""

from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

if __package__:
    from .config import (
        CLAW,
        CLAW_NAMES,
        KINEMATICS,
        LIMB_BY_NAME,
        LIMB_CONFIGS,
        NUM_SERVOS,
        WALK_LEG_CONFIGS,
        LimbConfig,
    )
else:
    from config import (
        CLAW,
        CLAW_NAMES,
        KINEMATICS,
        LIMB_BY_NAME,
        LIMB_CONFIGS,
        NUM_SERVOS,
        WALK_LEG_CONFIGS,
        LimbConfig,
    )

Vec3 = Tuple[float, float, float]


def _resolve_limb(limb: str | LimbConfig) -> LimbConfig:
    if isinstance(limb, LimbConfig):
        return limb
    return LIMB_BY_NAME[limb]


def body_to_leg_frame(leg: str | LimbConfig, foot_body_m: Sequence[float]) -> Vec3:
    """Transform a 3D point from trunk/body frame (m) into the limb's unrotated hip frame (m)."""
    cfg = _resolve_limb(leg)
    dx = float(foot_body_m[0]) - cfg.hip_x_mm * 1e-3
    dy = float(foot_body_m[1]) - cfg.hip_y_mm * 1e-3
    dz = float(foot_body_m[2]) - cfg.hip_z_mm * 1e-3
    c = math.cos(-cfg.mount_yaw_rad)
    s = math.sin(-cfg.mount_yaw_rad)
    return (c * dx - s * dy, s * dx + c * dy, dz)


def leg_to_body_frame(leg: str | LimbConfig, foot_leg_m: Sequence[float]) -> Vec3:
    """Transform a 3D point from limb hip frame (m) into trunk/body frame (m)."""
    cfg = _resolve_limb(leg)
    c = math.cos(cfg.mount_yaw_rad)
    s = math.sin(cfg.mount_yaw_rad)
    lx, ly, lz = float(foot_leg_m[0]), float(foot_leg_m[1]), float(foot_leg_m[2])
    return (
        cfg.hip_x_mm * 1e-3 + c * lx - s * ly,
        cfg.hip_y_mm * 1e-3 + s * lx + c * ly,
        cfg.hip_z_mm * 1e-3 + lz,
    )


def forward_kinematics_leg(
    q_coxa: float,
    q_femur: float,
    q_tibia: float,
    l_tibia_m: Optional[float] = None,
) -> Vec3:
    """Compute foot-tip position (m) in the leg's unrotated hip frame."""
    l_t = KINEMATICS.l_tibia_m if l_tibia_m is None else float(l_tibia_m)
    r = (
        KINEMATICS.l_coxa_m
        + KINEMATICS.l_femur_m * math.cos(q_femur)
        + l_t * math.cos(q_femur + q_tibia)
    )
    z = (
        KINEMATICS.l_femur_m * math.sin(q_femur)
        + l_t * math.sin(q_femur + q_tibia)
    )
    return (r * math.cos(q_coxa), r * math.sin(q_coxa), z)


def forward_kinematics_body(
    leg: str | LimbConfig,
    angles_rad: Sequence[float],
    l_tibia_m: Optional[float] = None,
) -> Vec3:
    """Compute foot-tip position (m) in trunk/body frame for one leg."""
    p_leg = forward_kinematics_leg(
        float(angles_rad[0]),
        float(angles_rad[1]),
        float(angles_rad[2]),
        l_tibia_m=l_tibia_m,
    )
    return leg_to_body_frame(leg, p_leg)


def inverse_kinematics_leg(
    foot_leg_m: Sequence[float],
    clamp: bool = True,
    l_tibia_m: Optional[float] = None,
    is_claw: bool = False,
) -> Tuple[float, float, float]:
    """Closed-form analytical 3-DOF IK from leg hip frame target (m) -> (q_coxa, q_femur, q_tibia)."""
    lx, ly, lz = float(foot_leg_m[0]), float(foot_leg_m[1]), float(foot_leg_m[2])

    l_c = KINEMATICS.l_coxa_m
    l_f = KINEMATICS.l_femur_m
    l_t = KINEMATICS.l_tibia_m if l_tibia_m is None else float(l_tibia_m)

    q_coxa = math.atan2(ly, lx)
    r_total = math.hypot(lx, ly)
    r_ft = r_total - l_c

    # Clamp radial-vertical distance inside reachable annulus of femur + tibia
    d = math.hypot(r_ft, lz)
    d_min = abs(l_f - l_t) + 1e-6
    d_max = (l_f + l_t) - 1e-6
    if d < d_min and d > 1e-9:
        scale = d_min / d
        r_ft *= scale
        lz *= scale
        d = d_min
    elif d > d_max:
        scale = d_max / d
        r_ft *= scale
        lz *= scale
        d = d_max

    cos_tibia = (d * d - l_f * l_f - l_t * l_t) / (2.0 * l_f * l_t)
    cos_tibia = max(-1.0, min(1.0, cos_tibia))
    # Knee-up configuration: tibia folds downward (negative q_tibia)
    q_tibia = -math.acos(cos_tibia)

    k1 = l_f + l_t * math.cos(q_tibia)
    k2 = l_t * math.sin(q_tibia)
    q_femur = math.atan2(lz, r_ft) - math.atan2(k2, k1)

    if clamp:
        c_lo, c_hi = KINEMATICS.coxa_limits_rad
        f_lo, f_hi = KINEMATICS.femur_limits_rad
        t_lo, t_hi = CLAW.jaw_limits_rad if is_claw else KINEMATICS.tibia_limits_rad
        q_coxa = max(c_lo, min(c_hi, q_coxa))
        q_femur = max(f_lo, min(f_hi, q_femur))
        q_tibia = max(t_lo, min(t_hi, q_tibia))

    return (q_coxa, q_femur, q_tibia)


def inverse_kinematics_body(
    leg: str | LimbConfig,
    foot_body_m: Sequence[float],
    clamp: bool = True,
    l_tibia_m: Optional[float] = None,
    is_claw: Optional[bool] = None,
) -> Tuple[float, float, float]:
    """Closed-form analytical 3-DOF IK from trunk/body frame foot target (m) -> (qc, qf, qt)."""
    cfg = _resolve_limb(leg)
    eff_is_claw = (cfg.role == "claw") if is_claw is None else bool(is_claw)
    p_leg = body_to_leg_frame(cfg, foot_body_m)
    return inverse_kinematics_leg(p_leg, clamp=clamp, l_tibia_m=l_tibia_m, is_claw=eff_is_claw)


def claw_pinch_to_angle_rad(pinch: float) -> float:
    """Map normalized pinch ``[0.0 open .. 1.0 closed]`` to claw jaw angle (rad)."""
    p = max(0.0, min(1.0, float(pinch)))
    angle = CLAW.open_angle_rad + p * (CLAW.closed_angle_rad - CLAW.open_angle_rad)
    lo, hi = CLAW.jaw_limits_rad
    return max(lo, min(hi, angle))


def claw_angle_rad_to_pinch(angle_rad: float) -> float:
    """Map claw jaw angle (rad) back to normalized pinch ``[0.0 open .. 1.0 closed]``."""
    span = CLAW.closed_angle_rad - CLAW.open_angle_rad
    if abs(span) < 1e-9:
        return 0.0
    return max(0.0, min(1.0, (float(angle_rad) - CLAW.open_angle_rad) / span))


def clamp_claw_angles(q_coxa: float, q_femur: float, q_jaw: float) -> Tuple[float, float, float]:
    """Clamp a claw arm's ``(coxa, femur, jaw)`` angles (rad) to physical joint limits."""
    c_lo, c_hi = KINEMATICS.coxa_limits_rad
    f_lo, f_hi = KINEMATICS.femur_limits_rad
    j_lo, j_hi = CLAW.jaw_limits_rad
    return (
        max(c_lo, min(c_hi, float(q_coxa))),
        max(f_lo, min(f_hi, float(q_femur))),
        max(j_lo, min(j_hi, float(q_jaw))),
    )


def crab_ready_claw_angles() -> Dict[str, Tuple[float, float, float]]:
    """Return default raised crab-ready ``(coxa, femur, jaw)`` angles (rad) for ``CL`` & ``CR``."""
    return {
        "CL": (-CLAW.ready_coxa_rad, CLAW.ready_femur_rad, CLAW.ready_angle_rad),
        "CR": (CLAW.ready_coxa_rad, CLAW.ready_femur_rad, CLAW.ready_angle_rad),
    }


def neutral_foot_targets_body(
    body_height_m: Optional[float] = None,
    stance_radius_scale: float = 1.0,
    l_tibia_m: Optional[float] = None,
) -> Dict[str, Vec3]:
    """Compute neutral body-frame foot targets (m) for all 6 walking legs (FL, ML, RL, FR, MR, RR)."""
    p_leg_neutral = forward_kinematics_leg(*KINEMATICS.neutral_angles_rad, l_tibia_m=l_tibia_m)
    z_target = -float(body_height_m) if body_height_m is not None else float(p_leg_neutral[2])
    r_target = float(p_leg_neutral[0]) * float(stance_radius_scale)
    targets: Dict[str, Vec3] = {}
    for leg in WALK_LEG_CONFIGS:
        targets[leg.name] = leg_to_body_frame(leg, (r_target, 0.0, z_target))
    return targets


def solve_all_limbs(
    foot_targets_body: Mapping[str, Sequence[float]],
    clamp: bool = True,
    l_tibia_m: Optional[float] = None,
    claw_angles: Optional[Mapping[str, Sequence[float]]] = None,
) -> List[float]:
    """Solve full 24-DOF joint vector ordered by ``LIMB_CONFIGS`` (FL..RR + CL, CR).

    Walking legs (``FL, ML, RL, FR, MR, RR``) are solved from ``foot_targets_body``.
    Front claws (``CL, CR``) use ``claw_angles`` if provided, else ``foot_targets_body`` if
    present, else ``crab_ready_claw_angles()``.
    """
    q: List[float] = [0.0] * NUM_SERVOS
    ready_claws = crab_ready_claw_angles()
    for idx, limb in enumerate(LIMB_CONFIGS):
        if limb.name in CLAW_NAMES:
            if claw_angles is not None and limb.name in claw_angles:
                ca = claw_angles[limb.name]
                qc, qf, qt = float(ca[0]), float(ca[1]), float(ca[2])
                if clamp:
                    qc, qf, qt = clamp_claw_angles(qc, qf, qt)
            elif limb.name in foot_targets_body:
                qc, qf, qt = inverse_kinematics_body(
                    limb,
                    foot_targets_body[limb.name],
                    clamp=clamp,
                    l_tibia_m=l_tibia_m,
                    is_claw=True,
                )
            else:
                qc, qf, qt = ready_claws[limb.name]
                if clamp:
                    qc, qf, qt = clamp_claw_angles(qc, qf, qt)
        else:
            if limb.name not in foot_targets_body:
                raise KeyError(f"Missing foot target for walking leg '{limb.name}'")
            qc, qf, qt = inverse_kinematics_body(
                limb,
                foot_targets_body[limb.name],
                clamp=clamp,
                l_tibia_m=l_tibia_m,
                is_claw=False,
            )
        base = 3 * idx
        q[base] = qc
        q[base + 1] = qf
        q[base + 2] = qt
    return q
