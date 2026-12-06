"""Pure-Python engineering configuration for the 18-DOF STS3215 Hexapod on Raspberry Pi 5.

Synced 1:1 with ``hexapod/spec.py`` and ``hexapod/setup_servos.py`` so the ``pi/``
folder can be copied standalone to a Raspberry Pi 5 with zero NumPy/SciPy/MuJoCo
dependencies.

Coordinate Frame Conventions (Right-Handed, Z-Up):
- Body (trunk) origin (0, 0, 0): geometric center of chassis midplane (Z = 0).
  +X = Forward, +Y = Left, +Z = Up.
- Each leg hip frame starts at ``(hip_x_mm, hip_y_mm, 0)``, rotated about +Z by
  ``mount_yaw_deg`` so at ``q_coxa = 0`` local +X points radially outward.
- Joint axes:
  * coxa  : +Z (yaw),   dir_sign = -1, cal_pose_deg =   0.0
  * femur : -Y (pitch), dir_sign = +1, cal_pose_deg =   0.0
  * tibia : -Y (pitch), dir_sign = +1, cal_pose_deg = -90.0
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

PROJECT_NAME: str = "Hexapod"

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
DEFAULT_ACCELERATION: int = 120
DEFAULT_RATE_HZ: float = 50.0
DEFAULT_BODY_HEIGHT_M: float = 0.084
MIN_BODY_HEIGHT_M: float = 0.062
MAX_BODY_HEIGHT_M: float = 0.104
DEFAULT_STEP_HEIGHT_M: float = 0.015
DEFAULT_STANCE_PRELOAD_M: float = 0.004
DEFAULT_STANCE_SCALE: float = 0.90
MAX_VX_M_S: float = 0.240
MAX_VY_M_S: float = 0.140
MAX_WZ_RAD_S: float = 1.25

SPEED_PRESETS: Tuple[float, ...] = (0.40, 0.60, 0.80, 1.00)
DEFAULT_SPEED_INDEX: int = 1  # 60% brisk cruise (~0.144 m/s; RB up to 100% = 0.240 m/s turbo)
LINEAR_SLEW_M_S2: float = 0.75
YAW_SLEW_RAD_S2: float = 3.5
ARM_RAMP_DURATION_S: float = 1.0
HEIGHT_STEP_M: float = 0.005

# Optional Pimoroni Blinkt! 8-LED GPIO status bar (BCM23/24).
# Enabled by default (harmlessly no-ops if no Pi GPIO backend is present).
# Set to False (or pass --no-leds / set HEXAPOD_NO_LEDS=1) if you don't use a Blinkt!.
ENABLE_BLINKT_LEDS: bool = True

# Optional 95A TPU slip-on foot shoes (foot_boot_tpu_x6.stl; adds +10 mm tibia reach).
# Disabled by default (bare PETG tibia ankle, 94 mm reach, 78 mm default body height).
# Set to True (or pass --tpu-shoes / set HEXAPOD_TPU_SHOES=1) when TPU shoes are installed.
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
    """3-DOF leg link lengths, joint limits, and neutral stance (matches hexapod/spec.py)."""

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
class LegConfig:
    """Per-leg mounting pose, bus port, and STS3215 servo ID assignment."""

    name: str
    side: str  # "left" or "right"
    hip_x_mm: float
    hip_y_mm: float
    hip_z_mm: float
    mount_yaw_deg: float
    bus_port: int  # 1 = Left (IDs 1-9), 2 = Right (IDs 10-18)
    coxa_id: int
    femur_id: int
    tibia_id: int
    tripod_group: int  # 0 = (FL, MR, RL), 1 = (FR, ML, RR)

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
    """Flattened 1..18 servo slot descriptor."""

    servo_id: int
    leg: str
    joint: str
    bus_port: int
    side: str
    q_index: int  # Index 0..17 in the 18-DOF joint vector

    @property
    def label(self) -> str:
        return f"{self.leg} {self.joint.capitalize()}"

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
    """Resolve effective TPU-shoes setting: CLI flag > HEXAPOD_TPU_SHOES env > config default."""
    if tpu_shoes_flag is not None:
        return bool(tpu_shoes_flag)
    env_val = os.environ.get("HEXAPOD_TPU_SHOES", "").strip().lower()
    if env_val in ("1", "true", "yes", "on"):
        return True
    if env_val in ("0", "false", "no", "off"):
        return False
    return bool(default_enabled)


KINEMATICS = LegKinematicsSpec()
RUNTIME = RuntimeConfig()

LEG_CONFIGS: Tuple[LegConfig, ...] = (
    LegConfig("FL", "left",   66.0,  52.0, 0.0,   45.0, bus_port=1, coxa_id=1,  femur_id=2,  tibia_id=3,  tripod_group=0),
    LegConfig("ML", "left",    0.0,  66.0, 0.0,   90.0, bus_port=1, coxa_id=4,  femur_id=5,  tibia_id=6,  tripod_group=1),
    LegConfig("RL", "left",  -66.0,  52.0, 0.0,  135.0, bus_port=1, coxa_id=7,  femur_id=8,  tibia_id=9,  tripod_group=0),
    LegConfig("FR", "right",  66.0, -52.0, 0.0,  -45.0, bus_port=2, coxa_id=10, femur_id=11, tibia_id=12, tripod_group=1),
    LegConfig("MR", "right",   0.0, -66.0, 0.0,  -90.0, bus_port=2, coxa_id=13, femur_id=14, tibia_id=15, tripod_group=0),
    LegConfig("RR", "right", -66.0, -52.0, 0.0, -135.0, bus_port=2, coxa_id=16, femur_id=17, tibia_id=18, tripod_group=1),
)

LEG_BY_NAME: Dict[str, LegConfig] = {leg.name: leg for leg in LEG_CONFIGS}
LEG_NAMES: Tuple[str, ...] = tuple(leg.name for leg in LEG_CONFIGS)
JOINT_SUFFIXES: Tuple[str, ...] = ("coxa", "femur", "tibia")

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


def hexapod_servo_slots() -> List[ServoSlot]:
    """Return all 18 hexapod servo slots ordered by ID 1..18."""
    slots: List[ServoSlot] = []
    for leg_idx, leg in enumerate(LEG_CONFIGS):
        side = "Left" if leg.bus_port == 1 else "Right"
        for j_idx, (joint, sid) in enumerate(
            (
                ("coxa", leg.coxa_id),
                ("femur", leg.femur_id),
                ("tibia", leg.tibia_id),
            )
        ):
            slots.append(
                ServoSlot(
                    servo_id=sid,
                    leg=leg.name,
                    joint=joint,
                    bus_port=leg.bus_port,
                    side=side,
                    q_index=3 * leg_idx + j_idx,
                )
            )
    slots.sort(key=lambda s: s.servo_id)
    return slots


SERVO_SLOTS: Tuple[ServoSlot, ...] = tuple(hexapod_servo_slots())
SERVO_SLOT_BY_ID: Dict[int, ServoSlot] = {slot.servo_id: slot for slot in SERVO_SLOTS}
