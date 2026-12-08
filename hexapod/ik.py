"""Exact closed-form analytical 3-DOF leg inverse & forward kinematics.

Conventions match ``hexapod/spec.py`` and ``models/hexapod.xml``:
- Body (`trunk`) frame: +X forward, +Y left, +Z up, origin at chassis midplane.
- Leg local hip frame: origin at ``(hip_x, hip_y, 0)``, rotated about +Z by ``mount_yaw``.
- Joint axes:
  * ``q_coxa``  about local ``+Z`` (yaw)
  * ``q_femur`` about local ``-Y`` (+q pitches UP)
  * ``q_tibia`` about local ``-Y`` (-q folds DOWN)
- Foot tip site is at ``(+L_tibia, 0, 0)`` in ``tibia_<leg>`` local frame.
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np

from hexapod.spec import KINEMATICS, LEG_BY_NAME, LEG_CONFIGS, LegConfig


def _resolve_leg(leg: str | LegConfig) -> LegConfig:
    if isinstance(leg, LegConfig):
        return leg
    return LEG_BY_NAME[leg]


def body_to_leg_frame(leg: str | LegConfig, foot_body_m: Sequence[float]) -> np.ndarray:
    """Transform a 3D point from trunk/body frame (m) into the leg's unrotated hip frame (m)."""
    cfg = _resolve_leg(leg)
    dx = float(foot_body_m[0]) - cfg.hip_x_mm * 1e-3
    dy = float(foot_body_m[1]) - cfg.hip_y_mm * 1e-3
    dz = float(foot_body_m[2]) - cfg.hip_z_mm * 1e-3
    c = math.cos(-cfg.mount_yaw_rad)
    s = math.sin(-cfg.mount_yaw_rad)
    return np.array([c * dx - s * dy, s * dx + c * dy, dz], dtype=np.float64)


def leg_to_body_frame(leg: str | LegConfig, foot_leg_m: Sequence[float]) -> np.ndarray:
    """Transform a 3D point from leg hip frame (m) into trunk/body frame (m)."""
    cfg = _resolve_leg(leg)
    c = math.cos(cfg.mount_yaw_rad)
    s = math.sin(cfg.mount_yaw_rad)
    lx, ly, lz = float(foot_leg_m[0]), float(foot_leg_m[1]), float(foot_leg_m[2])
    return np.array(
        [
            cfg.hip_x_mm * 1e-3 + c * lx - s * ly,
            cfg.hip_y_mm * 1e-3 + s * lx + c * ly,
            cfg.hip_z_mm * 1e-3 + lz,
        ],
        dtype=np.float64,
    )


def forward_kinematics_leg(
    q_coxa: float,
    q_femur: float,
    q_tibia: float,
) -> np.ndarray:
    """Compute foot-tip position (m) in the leg's unrotated hip frame."""
    r = (
        KINEMATICS.l_coxa_m
        + KINEMATICS.l_femur_m * math.cos(q_femur)
        + KINEMATICS.l_tibia_m * math.cos(q_femur + q_tibia)
    )
    z = (
        KINEMATICS.l_femur_m * math.sin(q_femur)
        + KINEMATICS.l_tibia_m * math.sin(q_femur + q_tibia)
    )
    return np.array([r * math.cos(q_coxa), r * math.sin(q_coxa), z], dtype=np.float64)


def forward_kinematics_body(
    leg: str | LegConfig,
    angles_rad: Sequence[float],
) -> np.ndarray:
    """Compute foot-tip position (m) in trunk/body frame for one leg."""
    p_leg = forward_kinematics_leg(float(angles_rad[0]), float(angles_rad[1]), float(angles_rad[2]))
    return leg_to_body_frame(leg, p_leg)


def inverse_kinematics_leg(
    foot_leg_m: Sequence[float],
    clamp: bool = True,
) -> Tuple[float, float, float]:
    """Closed-form analytical 3-DOF IK from leg hip frame target (m) -> (q_coxa, q_femur, q_tibia)."""
    lx, ly, lz = float(foot_leg_m[0]), float(foot_leg_m[1]), float(foot_leg_m[2])

    l_c = KINEMATICS.l_coxa_m
    l_f = KINEMATICS.l_femur_m
    l_t = KINEMATICS.l_tibia_m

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
        t_lo, t_hi = KINEMATICS.tibia_limits_rad
        q_coxa = max(c_lo, min(c_hi, q_coxa))
        q_femur = max(f_lo, min(f_hi, q_femur))
        q_tibia = max(t_lo, min(t_hi, q_tibia))

    return (q_coxa, q_femur, q_tibia)


def inverse_kinematics_body(
    leg: str | LegConfig,
    foot_body_m: Sequence[float],
    clamp: bool = True,
) -> Tuple[float, float, float]:
    """Closed-form analytical 3-DOF IK from trunk/body frame foot target (m) -> (qc, qf, qt)."""
    p_leg = body_to_leg_frame(leg, foot_body_m)
    return inverse_kinematics_leg(p_leg, clamp=clamp)


def neutral_foot_targets_body(
    body_height_m: float | None = None,
    stance_radius_scale: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Compute neutral body-frame foot target (m) for all 6 legs.

    Args:
        body_height_m: Desired trunk midplane Z above ground (m). Defaults to
            the exact neutral standing height (~0.083 m).
        stance_radius_scale: Multiplier on horizontal radial reach from hip.
    """
    p_leg_neutral = forward_kinematics_leg(*KINEMATICS.neutral_angles_rad)
    z_target = -float(body_height_m) if body_height_m is not None else float(p_leg_neutral[2])
    r_target = float(p_leg_neutral[0]) * stance_radius_scale
    targets: Dict[str, np.ndarray] = {}
    for leg in LEG_CONFIGS:
        targets[leg.name] = leg_to_body_frame(leg, (r_target, 0.0, z_target))
    return targets


def solve_all_legs(
    foot_targets_body: Mapping[str, Sequence[float]],
    clamp: bool = True,
) -> np.ndarray:
    """Solve 18-DOF joint vector ordered by ``LEG_CONFIGS`` (FL, ML, RL, FR, MR, RR)."""
    q = np.zeros(18, dtype=np.float64)
    for idx, leg in enumerate(LEG_CONFIGS):
        qc, qf, qt = inverse_kinematics_body(leg, foot_targets_body[leg.name], clamp=clamp)
        q[3 * idx : 3 * idx + 3] = (qc, qf, qt)
    return q


def quat_wxyz_to_rpy(quat_wxyz: Sequence[float]) -> Tuple[float, float, float]:
    """Convert MuJoCo quaternion (w, x, y, z) to intrinsic roll, pitch, yaw (radians)."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw
