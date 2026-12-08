"""Pure-Python engineering configuration for the 24-DOF STS3215 Crab Robot on Raspberry Pi 5.

Synced 1:1 with ``crab_bot/spec.py`` so the ``pi/`` folder can be copied standalone
to a Raspberry Pi 5 with zero NumPy/SciPy/MuJoCo/CAD dependencies.

Architecture:
- 6 proven hexapod walking legs (``FL, ML, RL, FR, MR, RR`` — IDs 1..18)
- 2 front 3-DOF pincer claws (``CL, CR`` — IDs 19..24)
- Linear dual-branch TTL serial daisy chain:
  * Port 1 (Left)  : ``RL (7-9) -> ML (4-6) -> FL (1-3) -> CL (19-21)``
  * Port 2 (Right) : ``RR (16-18) -> MR (13-15) -> FR (10-12) -> CR (22-24)``

Coordinate Frame Conventions (Right-Handed, Z-Up):
- Body (trunk) origin (0, 0, 0): chassis midplane (Z = 0), coplanar with all 8 coxa centers.
  +X = Forward (toward front claws & 32x32 UVC camera), +Y = Left, +Z = Up.
- Each limb hip frame starts at ``(hip_x_mm, hip_y_mm, 0)``, rotated about +Z by
  ``mount_yaw_deg`` so at ``q_coxa = 0`` local +X points radially outward.
- Joint axes:
  * coxa  : +Z (yaw),   dir_sign = -1, cal_pose_deg =   0.0
  * femur : -Y (pitch), dir_sign = +1, cal_pose_deg =   0.0
  * tibia : -Y (pitch), dir_sign = +1, cal_pose_deg = -90.0 (jaw pinch on CL/CR)
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

PROJECT_NAME: str = "Crab"

# Link dimensions (mm) — includes 10.0 mm wrap-around 95A TPU foot boots (foot_boot_tpu_x6.stl)
L_COXA_MM: float = 46.0
L_FEMUR_MM: float = 78.0
L_TIBIA_MM: float = 104.0
FOOT_RADIUS_MM: float = 10.0
L_TIBIA_SPHERE_CENTER_MM: float = 94.0

# STS3215 encoder & serial bus constants
STS_CENTER_TICKS: int = 2048
TICKS_PER_REV: int = 4096
TICKS_PER_RAD: float = TICKS_PER_REV / (2.0 * math.pi)
TICKS_PER_DEG: float = TICKS_PER_REV / 360.0

# BMS-safe runtime defaults (KBT 12V 5200mAh 5A continuous / 10A peak + Raspberry Pi 5)
DEFAULT_BAUDRATE: int = 1_000_000
DEFAULT_TORQUE_PCT: int = 75
DEFAULT_ACCELERATION: int = 80
DEFAULT_RATE_HZ: float = 50.0
DEFAULT_BODY_HEIGHT_M: float = 0.084
MIN_BODY_HEIGHT_M: float = 0.062
MAX_BODY_HEIGHT_M: float = 0.104
DEFAULT_STEP_HEIGHT_M: float = 0.018
DEFAULT_STANCE_PRELOAD_M: float = 0.004
DEFAULT_STANCE_SCALE: float = 0.88
MAX_VX_M_S: float = 0.095
MAX_VY_M_S: float = 0.065
MAX_WZ_RAD_S: float = 0.65

SPEED_PRESETS: Tuple[float, ...] = (0.40, 0.60, 0.80, 1.00)
DEFAULT_SPEED_INDEX: int = 1  # 60% default speed (D-Pad Left/Right adjusts 40/60/80/100%)
LINEAR_SLEW_M_S2: float = 0.45
YAW_SLEW_RAD_S2: float = 2.5
ARM_RAMP_DURATION_S: float = 1.0
HEIGHT_STEP_M: float = 0.005

# Optional Pimoroni Blinkt! 8-LED GPIO status bar (BCM23/24).
# Enabled by default (harmlessly no-ops if no Pi GPIO backend is present).
# Set to False (or pass --no-leds / set CRAB_NO_LEDS=1) if you don't use a Blinkt!.
ENABLE_BLINKT_LEDS: bool = True

# 95A TPU slip-on foot boots (foot_boot_tpu_x6.stl; adds +10 mm tibia reach -> 104 mm).
# Enabled by default; pass --no-tpu-shoes (or CRAB_TPU_SHOES=0) for bare PETG tibias (94 mm).
ENABLE_TPU_SHOES: bool = True

# Telemetry safety thresholds
WARN_VOLTAGE_V: float = 10.5
CUTOFF_VOLTAGE_V: float = 9.8
WARN_TEMP_C: float = 60.0
CUTOFF_TEMP_C: float = 70.0
FAULT_CONSECUTIVE_LIMIT: int = 3
TELEMETRY_POLL_INTERVAL_TICKS: int = 25  # 1 servo every 25 ticks = 2 Hz @ 50 Hz loop


@dataclass(frozen=True)
class LegKinematicsSpec:
    """3-DOF walking leg link lengths, joint limits, and neutral stance (matches crab_bot/spec.py)."""

    l_coxa_mm: float = L_COXA_MM
    l_femur_mm: float = L_FEMUR_MM
    l_tibia_mm: float = L_TIBIA_MM
    foot_radius_mm: float = FOOT_RADIUS_MM
    l_tibia_sphere_center_mm: float = L_TIBIA_SPHERE_CENTER_MM

    coxa_limits_deg: Tuple[float, float] = (-45.0, 45.0)
    femur_limits_deg: Tuple[float, float] = (-65.0, 75.0)
    tibia_limits_deg: Tuple[float, float] = (-135.0, -25.0)

    neutral_coxa_deg: float = 0.0
    neutral_femur_deg: float = 20.0
    neutral_tibia_deg: float = -105.0

    standing_body_height_mm: float = 84.0

    @property
    def l_coxa_m(self) -> float:
        return self.l_coxa_mm * 1e-3

    @property
    def l_femur_m(self) -> float:
        return self.l_femur_mm * 1e-3

    @property
    def l_tibia_m(self) -> float:
        return self.l_tibia_mm * 1e-3

    @property
    def foot_radius_m(self) -> float:
        return self.foot_radius_mm * 1e-3

    @property
    def coxa_limits_rad(self) -> Tuple[float, float]:
        return (math.radians(self.coxa_limits_deg[0]), math.radians(self.coxa_limits_deg[1]))

    @property
    def femur_limits_rad(self) -> Tuple[float, float]:
        return (math.radians(self.femur_limits_deg[0]), math.radians(self.femur_limits_deg[1]))

    @property
    def tibia_limits_rad(self) -> Tuple[float, float]:
        return (math.radians(self.tibia_limits_deg[0]), math.radians(self.tibia_limits_deg[1]))

    @property
    def neutral_angles_rad(self) -> Tuple[float, float, float]:
        return (
            math.radians(self.neutral_coxa_deg),
            math.radians(self.neutral_femur_deg),
            math.radians(self.neutral_tibia_deg),
        )


@dataclass(frozen=True)
class ClawSpec:
    """Dual front 3-DOF SO-ARM101-inspired pincer claws mounted on CL & CR."""

    jaw_length_mm: float = 64.0
    open_angle_deg: float = -85.0
    closed_angle_deg: float = -12.0
    ready_angle_deg: float = -45.0
    jaw_limits_deg: Tuple[float, float] = (-90.0, -10.0)
    # Held proudly out front (CL = -6 deg, CR = +6 deg -> pointing 12 deg off forward centerline!)
    # Raised comfortably (+32 deg femur) clear of the floor and completely clear of FL/FR walking legs.
    ready_coxa_deg: float = 6.0
    ready_femur_deg: float = 32.0

    @property
    def jaw_length_m(self) -> float:
        return self.jaw_length_mm * 1e-3

    @property
    def open_angle_rad(self) -> float:
        return math.radians(self.open_angle_deg)

    @property
    def closed_angle_rad(self) -> float:
        return math.radians(self.closed_angle_deg)

    @property
    def ready_angle_rad(self) -> float:
        return math.radians(self.ready_angle_deg)

    @property
    def jaw_limits_rad(self) -> Tuple[float, float]:
        return (math.radians(self.jaw_limits_deg[0]), math.radians(self.jaw_limits_deg[1]))

    @property
    def ready_coxa_rad(self) -> float:
        return math.radians(self.ready_coxa_deg)

    @property
    def ready_femur_rad(self) -> float:
        return math.radians(self.ready_femur_deg)


@dataclass(frozen=True)
class LimbConfig:
    """Per-limb mounting pose, role ('walk' or 'claw'), bus port, and STS3215 servo ID assignment."""

    name: str
    side: str          # "left" or "right"
    role: str          # "walk" or "claw"
    hip_x_mm: float
    hip_y_mm: float
    hip_z_mm: float
    mount_yaw_deg: float
    bus_port: int      # 1 = Left (IDs 1-9 + 19-21), 2 = Right (IDs 10-18 + 22-24)
    coxa_id: int
    femur_id: int
    tibia_id: int      # Jaw servo ID on claws (CL/CR)
    tripod_group: int  # 0 = (FL, MR, RL), 1 = (FR, ML, RR), -1 = claw

    @property
    def hip_pos_mm(self) -> Tuple[float, float, float]:
        return (self.hip_x_mm, self.hip_y_mm, self.hip_z_mm)

    @property
    def hip_pos_m(self) -> Tuple[float, float, float]:
        return (self.hip_x_mm * 1e-3, self.hip_y_mm * 1e-3, self.hip_z_mm * 1e-3)

    @property
    def mount_yaw_rad(self) -> float:
        return math.radians(self.mount_yaw_deg)

    @property
    def servo_ids(self) -> Tuple[int, int, int]:
        return (self.coxa_id, self.femur_id, self.tibia_id)


@dataclass(frozen=True)
class JointSimToRealSpec:
    """Exact mapping between sim joint angle (rad) and STS3215 encoder ticks."""

    joint: str
    cal_pose_deg: float
    dir_sign: int

    @property
    def cal_pose_rad(self) -> float:
        return math.radians(self.cal_pose_deg)


@dataclass(frozen=True)
class ServoSlot:
    """Flattened 1..24 servo slot descriptor."""

    servo_id: int
    leg: str
    joint: str
    role: str      # "walk" or "claw"
    bus_port: int
    side: str
    q_index: int   # Index 0..23 in the 24-DOF joint vector

    @property
    def label(self) -> str:
        joint_name = "Jaw" if (self.role == "claw" and self.joint == "tibia") else self.joint.capitalize()
        return f"{self.leg} {joint_name}"

    @property
    def joint_key(self) -> str:
        return f"joint_{self.leg}_{self.joint}"


@dataclass(frozen=True)
class RuntimeConfig:
    """Default BMS-safe runtime walking limits."""

    baudrate: int = DEFAULT_BAUDRATE
    torque_pct: int = DEFAULT_TORQUE_PCT
    acceleration: int = DEFAULT_ACCELERATION
    rate_hz: float = DEFAULT_RATE_HZ
    body_height: float = DEFAULT_BODY_HEIGHT_M
    step_height: float = DEFAULT_STEP_HEIGHT_M
    stance_preload: float = DEFAULT_STANCE_PRELOAD_M
    stance_scale: float = DEFAULT_STANCE_SCALE
    max_vx: float = MAX_VX_M_S
    max_vy: float = MAX_VY_M_S
    max_wz: float = MAX_WZ_RAD_S


@dataclass(frozen=True)
class FootProfile:
    """Tibia length and safe walking body-height envelope for bare vs. TPU-shoed feet."""

    tpu_shoes: bool
    label: str
    l_tibia_mm: float
    foot_radius_mm: float
    l_tibia_sphere_center_mm: float
    default_body_height_m: float
    min_body_height_m: float
    max_body_height_m: float

    @property
    def l_tibia_m(self) -> float:
        return self.l_tibia_mm * 1e-3


BARE_FOOT_PROFILE = FootProfile(
    tpu_shoes=False,
    label="Bare PETG tibia (94 mm)",
    l_tibia_mm=94.0,
    foot_radius_mm=7.4,
    l_tibia_sphere_center_mm=86.6,
    default_body_height_m=0.078,
    min_body_height_m=0.056,
    max_body_height_m=0.096,
)

TPU_SHOES_FOOT_PROFILE = FootProfile(
    tpu_shoes=True,
    label="95A TPU shoes (+10 mm -> 104 mm)",
    l_tibia_mm=104.0,
    foot_radius_mm=10.0,
    l_tibia_sphere_center_mm=94.0,
    default_body_height_m=0.084,
    min_body_height_m=0.062,
    max_body_height_m=0.104,
)


def get_foot_profile(tpu_shoes: bool = ENABLE_TPU_SHOES) -> FootProfile:
    """Return the active ``FootProfile`` for bare tibia or 95A TPU slip-on shoes."""
    return TPU_SHOES_FOOT_PROFILE if bool(tpu_shoes) else BARE_FOOT_PROFILE


def resolve_tpu_shoes_enabled(
    *,
    default_enabled: bool = ENABLE_TPU_SHOES,
    tpu_shoes_flag: Optional[bool] = None,
) -> bool:
    """Resolve effective TPU-shoes setting: CLI flag > CRAB_TPU_SHOES/HEXAPOD_TPU_SHOES env > default."""
    if tpu_shoes_flag is not None:
        return bool(tpu_shoes_flag)
    for var_name in ("CRAB_TPU_SHOES", "HEXAPOD_TPU_SHOES"):
        env_val = os.environ.get(var_name, "").strip().lower()
        if env_val in ("1", "true", "yes", "on"):
            return True
        if env_val in ("0", "false", "no", "off"):
            return False
    return bool(default_enabled)


KINEMATICS = LegKinematicsSpec()
CLAW = ClawSpec()
RUNTIME = RuntimeConfig()

# 8 limbs (24 DOF) ordered identically to crab_bot/spec.py:
#   6 walking legs (IDs 1..18, identical to hexapod!) + 2 front claws (IDs 19..24)
LIMB_CONFIGS: Tuple[LimbConfig, ...] = (
    LimbConfig("FL", "left",  "walk",  42.0,  56.0, 0.0,   52.0, bus_port=1, coxa_id=1,  femur_id=2,  tibia_id=3,  tripod_group=0),
    LimbConfig("ML", "left",  "walk", -24.0,  66.0, 0.0,   90.0, bus_port=1, coxa_id=4,  femur_id=5,  tibia_id=6,  tripod_group=1),
    LimbConfig("RL", "left",  "walk", -90.0,  52.0, 0.0,  135.0, bus_port=1, coxa_id=7,  femur_id=8,  tibia_id=9,  tripod_group=0),
    LimbConfig("FR", "right", "walk",  42.0, -56.0, 0.0,  -52.0, bus_port=2, coxa_id=10, femur_id=11, tibia_id=12, tripod_group=1),
    LimbConfig("MR", "right", "walk", -24.0, -66.0, 0.0,  -90.0, bus_port=2, coxa_id=13, femur_id=14, tibia_id=15, tripod_group=0),
    LimbConfig("RR", "right", "walk", -90.0, -52.0, 0.0, -135.0, bus_port=2, coxa_id=16, femur_id=17, tibia_id=18, tripod_group=1),
    LimbConfig("CL", "left",  "claw", 104.0,  38.0, 0.0,   18.0, bus_port=1, coxa_id=19, femur_id=20, tibia_id=21, tripod_group=-1),
    LimbConfig("CR", "right", "claw", 104.0, -38.0, 0.0,  -18.0, bus_port=2, coxa_id=22, femur_id=23, tibia_id=24, tripod_group=-1),
)

LIMB_BY_NAME: Dict[str, LimbConfig] = {limb.name: limb for limb in LIMB_CONFIGS}
LIMB_NAMES: Tuple[str, ...] = tuple(limb.name for limb in LIMB_CONFIGS)
WALK_LEG_CONFIGS: Tuple[LimbConfig, ...] = tuple(limb for limb in LIMB_CONFIGS if limb.role == "walk")
CLAW_LIMB_CONFIGS: Tuple[LimbConfig, ...] = tuple(limb for limb in LIMB_CONFIGS if limb.role == "claw")
WALK_LEG_NAMES: Tuple[str, ...] = tuple(limb.name for limb in WALK_LEG_CONFIGS)
CLAW_NAMES: Tuple[str, ...] = tuple(limb.name for limb in CLAW_LIMB_CONFIGS)
JOINT_SUFFIXES: Tuple[str, ...] = ("coxa", "femur", "tibia")
NUM_SERVOS: int = len(LIMB_CONFIGS) * 3  # 24

JOINT_SIM_TO_REAL: Dict[str, JointSimToRealSpec] = {
    "coxa": JointSimToRealSpec(joint="coxa", cal_pose_deg=0.0, dir_sign=-1),
    "femur": JointSimToRealSpec(joint="femur", cal_pose_deg=0.0, dir_sign=+1),
    "tibia": JointSimToRealSpec(joint="tibia", cal_pose_deg=-90.0, dir_sign=+1),
}


def sim_rad_to_ticks(joint: str, q_sim_rad: float, zero_tick: int = STS_CENTER_TICKS) -> int:
    """Convert a sim joint angle (radians) to a clamped STS3215 target tick (0..4095)."""
    spec = JOINT_SIM_TO_REAL[joint]
    ticks = round(zero_tick + spec.dir_sign * (q_sim_rad - spec.cal_pose_rad) * TICKS_PER_RAD)
    return max(0, min(4095, int(ticks)))


def ticks_to_sim_rad(joint: str, ticks: int, zero_tick: int = STS_CENTER_TICKS) -> float:
    """Convert a measured STS3215 encoder tick (0..4095) back to sim joint radians."""
    spec = JOINT_SIM_TO_REAL[joint]
    return spec.cal_pose_rad + spec.dir_sign * (float(ticks) - float(zero_tick)) / TICKS_PER_RAD


def crab_servo_slots() -> List[ServoSlot]:
    """Return all 24 crab robot servo slots ordered by ID 1..24."""
    slots: List[ServoSlot] = []
    for limb_idx, limb in enumerate(LIMB_CONFIGS):
        side = "Left" if limb.bus_port == 1 else "Right"
        for j_idx, (joint, sid) in enumerate(
            (
                ("coxa", limb.coxa_id),
                ("femur", limb.femur_id),
                ("tibia", limb.tibia_id),
            )
        ):
            slots.append(
                ServoSlot(
                    servo_id=sid,
                    leg=limb.name,
                    joint=joint,
                    role=limb.role,
                    bus_port=limb.bus_port,
                    side=side,
                    q_index=3 * limb_idx + j_idx,
                )
            )
    slots.sort(key=lambda s: s.servo_id)
    return slots


SERVO_SLOTS: Tuple[ServoSlot, ...] = tuple(crab_servo_slots())
SERVO_SLOT_BY_ID: Dict[int, ServoSlot] = {slot.servo_id: slot for slot in SERVO_SLOTS}


def crab_neutral_angles_rad() -> Tuple[float, ...]:
    """Return canonical 24-DOF neutral joint vector ordered by ``LIMB_CONFIGS``."""
    angles: List[float] = []
    for limb in LIMB_CONFIGS:
        if limb.role == "walk":
            angles.extend(KINEMATICS.neutral_angles_rad)
        elif limb.name == "CL":
            angles.extend((-CLAW.ready_coxa_rad, CLAW.ready_femur_rad, CLAW.ready_angle_rad))
        else:
            angles.extend((CLAW.ready_coxa_rad, CLAW.ready_femur_rad, CLAW.ready_angle_rad))
    return tuple(angles)
