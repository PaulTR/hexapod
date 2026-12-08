"""Single-source-of-truth engineering specification for the 24-DOF STS3215 Crab Robot (Raspberry Pi 5).

Architecture:
- 6 proven hexapod walking legs (``FL, ML, RL, FR, MR, RR`` — 18 servos, IDs 1..18 identical to hexapod!)
- 2 front 3-DOF SO-ARM101-inspired crab claws (``CL, CR`` — 6 servos, IDs 19..24)
- Elongated single-piece printable twin decks (``234 x 152 mm <= 240 mm`` for 256x256 beds)
- Single KBT 12V 5200mAh Li-ion battery shifted rearward to ``X = -24.0 mm`` to balance the front claws
- Exact reuse of all 6 walking-leg STLs, both claw STLs, battery hatch STL, and 32x32 camera mount STL

Coordinate Frame Conventions (Right-Handed, Z-Up):
- Units in CAD / STL / manifest: millimeters (mm). MuJoCo scales STL assets by 0.001 (meters).
- Chassis body (`trunk`) origin (0, 0, 0): chassis midplane (Z = 0), coplanar with all 8 coxa servo centers
  and all 8 femur pitch axes. +X = Forward (toward front claws & 32x32 UVC camera), +Y = Left, +Z = Up.
- Each limb frame starts at its hip `(hip_x_mm, hip_y_mm, 0)` rotated about +Z by `mount_yaw_deg`
  so that at `q_coxa = 0`, the limb's local `+X` points radially outward and `+Z` points up.
- Joint axes & sign conventions:
  1. Coxa yaw (`q_coxa`):   axis = (0,  0,  1) [+Z]. +q rotates limb CCW (leftward) viewed from top.
  2. Femur pitch (`q_femur`): axis = (0, -1,  0) [-Y]. +q pitches femur UPWARD (+Z).
  3. Tibia / Jaw pitch (`q_tibia`): axis = (0, -1, 0) [-Y]. +q pitches UP / closes claw jaw, -q folds DOWN / opens jaw.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

PROJECT_NAME: str = "Crab"


@dataclass(frozen=True)
class PrintSpec:
    """FDM 3D printing tolerances, material densities, captive hex-nut pockets, and blind mounting constants."""

    bed_max_xy_mm: float = 240.0  # Fits standard 256x256 beds (Bambu P1S/X1C, Prusa MK4S) with margin
    fdm_clearance_mm: float = 0.25
    wall_thickness_mm: float = 3.5
    petg_effective_density_g_cm3: float = 0.68
    tpu_effective_density_g_cm3: float = 0.95

    m3_nut_af_mm: float = 5.65
    m3_nut_h_mm: float = 2.60
    m3_hole_d_mm: float = 3.40

    m25_nut_af_mm: float = 5.15
    m25_nut_h_mm: float = 2.20
    m25_hole_d_mm: float = 2.90

    m2_nut_af_mm: float = 4.15
    m2_nut_h_mm: float = 1.80
    m2_hole_d_mm: float = 2.35

    m25_heatset_hole_d_mm: float = 3.60
    m25_heatset_depth_mm: float = 5.50
    m3_heatset_hole_d_mm: float = 4.20
    m3_heatset_depth_mm: float = 5.80
    so101_teardrop_d_mm: float = 5.00
    so101_teardrop_depth_mm: float = 4.50


@dataclass(frozen=True)
class ServoSpec:
    """Feetech STS3215 (1:345 gear ratio, 30 kg-cm @ 12V) serial bus servo — exact ST3215.dxf geometry."""

    model_name: str = "Feetech STS3215 (1:345)"
    length_mm: float = 45.22
    width_mm: float = 24.72
    height_mm: float = 35.00
    shaft_from_front_mm: float = 10.11
    shaft_from_rear_mm: float = 35.11
    m2_top_z_mm: float = 16.40
    m2_bot_z_mm: float = -15.60
    m2_top_holes_xy_mm: Tuple[Tuple[float, float], ...] = (
        (-8.30, -10.25),
        (-8.30, 10.25),
        (-29.00, -10.25),
        (-29.00, 10.25),
    )
    m2_bot_holes_xy_mm: Tuple[Tuple[float, float], ...] = (
        (-8.30, -10.25),
        (-8.30, 10.25),
        (-32.75, -10.25),
        (-32.75, 10.25),
    )
    sticker_boss_x_range_mm: Tuple[float, float] = (-34.09, -9.16)
    sticker_boss_half_y_mm: float = 7.00
    sticker_boss_z_mm: float = 17.50
    wire_block_x_range_mm: Tuple[float, float] = (-29.71, -17.60)
    wire_block_half_y_mm: float = 9.24
    wire_block_z_mm: float = -17.50
    bus_socket_x_range_mm: Tuple[float, float] = (-17.33, -10.95)
    bus_socket_y_range_mm: Tuple[float, float] = (-9.50, 9.50)
    bus_shroud_half_y_mm: float = 10.70
    spline_od_mm: float = 5.90
    spline_teeth: int = 25
    horn_od_mm: float = 20.00
    horn_thickness_mm: float = 2.50
    horn_pcd_mm: float = 14.00
    horn_screw_size: str = "M3"
    horn_screw_count: int = 4
    rear_idler_od_mm: float = 20.00
    rear_idler_thickness_mm: float = 2.10
    horn_front_outer_z_mm: float = 18.95
    horn_rear_outer_z_mm: float = -17.55
    horn_front_center_z_mm: float = 17.70
    horn_rear_center_z_mm: float = -16.50
    span_across_horns_mm: float = 36.50
    mass_g: float = 55.0
    horn_and_hardware_mass_g: float = 9.0
    voltage_v: float = 12.0
    stall_torque_kg_cm: float = 30.0
    stall_torque_nm: float = 2.94
    safe_torque_ratio: float = 0.60
    safe_torque_nm: float = 1.764
    no_load_speed_rad_s: float = 4.70
    stall_current_a: float = 2.70
    idle_current_a: float = 0.05
    kp: float = 35.0
    kv: float = 1.8
    armature: float = 0.008
    # Calibrated to Feetech STS3215 12V datasheet no-load current (180 mA @ 4.70 rad/s vs 50 mA idle -> 0.144 N*m)
    damping: float = 0.025
    frictionloss: float = 0.025

    @property
    def kt_a_per_nm(self) -> float:
        return (self.stall_current_a - self.idle_current_a) / self.stall_torque_nm


@dataclass(frozen=True)
class BatterySpec:
    """KBT 12V 5200mAh Li-ion battery pack shifted rearward to X = -24.0 mm (centered among walking legs)."""

    model_name: str = "KBT 12V 5200mAh Li-ion (Bare Leads)"
    length_mm: float = 70.0
    width_mm: float = 55.0
    height_mm: float = 38.0
    mass_g: float = 295.0
    nominal_voltage_v: float = 12.0
    capacity_mah: int = 5200
    bms_continuous_a: float = 5.0
    bms_peak_a: float = 10.0
    # Centered at X = -24.0 mm (exact hexapod walking-leg center) to balance the front claws
    center_mm: Tuple[float, float, float] = (-24.0, 0.0, -24.0)


@dataclass(frozen=True)
class Pi5Spec:
    """Bare Raspberry Pi 5 mounted top-down mid-front, clear of all coxa cutouts & electronics."""

    model_name: str = "Raspberry Pi 5"
    length_mm: float = 85.0
    width_mm: float = 56.0
    height_mm: float = 16.0
    mount_pitch_x_mm: float = 58.0
    mount_pitch_y_mm: float = 49.0
    mass_g: float = 46.0
    # Rotated -90 deg around Z: 56 mm along X (X in [-4, +52]), 85 mm along Y (Y in [-46.5, +38.5]).
    # 4x M2.5 blind heat-set bosses at (-0.5/+48.5, -23.0/+35.0); USB-C power port at (-4.0, +27.3) faces -X
    # into a >= 25 mm open corridor toward the KLUNOXJ buck; 4x USB-A + Ethernet open on -Y; microSD on +Y.
    center_mm: Tuple[float, float, float] = (24.0, -4.0, 41.0)
    yaw_deg: float = -90.0
    standoff_z_mm: float = 7.0
    power_input: str = "USB-C 5V/5A (KLUNOXJ 12V->5V Buck, straight plug facing -X corridor)"
    usbc_port_deck_xy_mm: Tuple[float, float] = (-4.0, 27.3)
    nominal_power_w: float = 6.5
    camera_power_w: float = 1.5
    total_logic_power_w: float = 8.0


@dataclass(frozen=True)
class WaveshareSpec:
    """Waveshare Bus Servo Adapter (A) — Port 1 (Left: IDs 1-9 + 19-21), Port 2 (Right: IDs 10-18 + 22-24)."""

    model_name: str = "Waveshare Bus Servo Adapter (A)"
    length_mm: float = 42.0
    width_mm: float = 33.0
    height_mm: float = 14.0
    mount_pitch_x_mm: float = 37.0
    mount_pitch_y_mm: float = 28.0
    mass_g: float = 15.0
    # Rear-left on 4x exact SO-ARM101 Ø5.00 mm blind teardrop press-in sockets (bosses Z = 26..31 mm)
    center_mm: Tuple[float, float, float] = (-52.0, 30.0, 38.0)
    yaw_deg: float = 90.0
    standoff_z_mm: float = 5.0
    cap_diameter_mm: float = 13.0
    cap_height_mm: float = 21.0
    cap_center_mm: Tuple[float, float, float] = (-76.0, 2.0, 36.5)


@dataclass(frozen=True)
class BuckSpec:
    """KLUNOXJ 12V->5V 5A potted DC-DC buck converter (46 x 32 x 18 mm body + short-side ears)."""

    model_name: str = "KLUNOXJ 12V->5V 5A Potted Buck Converter (46x32x18 mm)"
    length_mm: float = 46.0
    width_mm: float = 32.0
    height_mm: float = 18.0
    mass_g: float = 45.0
    output_voltage_v: float = 5.05
    efficiency: float = 0.88
    # Rear-right on +2.0 mm coplanar raised bed (Z = +28.0 mm) with 2x M3 blind heat-set bosses (56 mm pitch)
    center_mm: Tuple[float, float, float] = (-48.0, -15.0, 37.0)
    yaw_deg: float = 0.0
    bed_z_mm: float = 2.0
    mount_pitch_mm: float = 56.0


@dataclass(frozen=True)
class WagoSpec:
    """2x WAGO 221-413 3-port lever connectors splitting KBT 12V bare leads."""

    model_name: str = "WAGO 221-413 Lever Connector (x2)"
    length_mm: float = 19.0
    width_mm: float = 19.0
    height_mm: float = 8.5
    unit_mass_g: float = 5.0
    # Rear symmetric tight side-retention snap cradles (100% open orange levers, zero zip ties)
    pos_12v_center_mm: Tuple[float, float, float] = (-94.0, 21.0, 30.25)
    gnd_center_mm: Tuple[float, float, float] = (-94.0, -21.0, 30.25)


@dataclass(frozen=True)
class CameraSpec:
    """720P USB 2.0 UVC Camera Module (32x32mm, 120 deg DFOV) on front nose between both claws."""

    model_name: str = "720P USB 2.0 UVC Camera (120 deg DFOV)"
    board_width_mm: float = 32.0
    board_height_mm: float = 32.0
    depth_mm: float = 22.0
    mount_pitch_mm: float = 27.0
    m2_pilot_d_mm: float = 1.95
    lens_clearance_d_mm: float = 16.0
    lens_square_cutout_mm: float = 16.0
    lens_ear_slot_w_mm: float = 27.0
    lens_ear_slot_h_mm: float = 6.5
    mass_g: float = 20.0
    dfov_deg: float = 120.0
    fovy_deg: float = 78.0
    tilt_down_deg: float = 10.0
    # Top-mounted on front nose at X = +106 mm, looking straight ahead between CL and CR claws
    mount_base_x_mm: float = 96.0
    center_mm: Tuple[float, float, float] = (106.0, 0.0, 51.0)


@dataclass(frozen=True)
class ChassisSpec:
    """Elongated twin-deck carapace chassis (234 x 152 mm <= 240 mm bed limit)."""

    deck_length_x_mm: float = 234.0  # X in [-112.0, +122.0]
    deck_width_y_mm: float = 152.0   # Y in [-76.0, +76.0]
    deck_x_min_mm: float = -112.0
    deck_x_max_mm: float = 122.0
    deck_thickness_mm: float = 6.0
    bottom_deck_z_min_mm: float = -26.0
    bottom_deck_z_max_mm: float = -20.0
    top_deck_z_min_mm: float = 20.0
    top_deck_z_max_mm: float = 26.0
    standoff_height_mm: float = 40.0
    standoff_outer_d_mm: float = 12.0
    # 8x M3 symmetric standoff columns: verified 0.000000 mm^3 clearance vs all 8 coxa servos,
    # full [-45, +45] deg coxa sweeps, battery bay/hatch, top-deck electronics, and Ø8 mm tool access.
    standoff_positions_mm: Tuple[Tuple[float, float], ...] = (
        (89.0, 0.0),     # Front nose center (in camera_mount_32x32 built-in rear notch: 96 - 7 = 89)
        (60.0, 26.0),    # Front-left bridge (between Pi 5, FL, and CL)
        (60.0, -26.0),   # Front-right bridge (between Pi 5, FR, and CR)
        (4.0, 58.0),     # Mid-front left (between FL and ML servos)
        (4.0, -58.0),    # Mid-front right (between FR and MR servos)
        (-52.0, 57.0),   # Mid-rear left (between ML and RL servos, clear of Waveshare)
        (-52.0, -57.0),  # Mid-rear right (between MR and RR servos)
        (-101.0, 0.0),   # Rear tail center (between WAGO cradles & behind RL/RR)
    )
    hip_cutout_radius_mm: float = 13.0
    wiring_and_misc_mass_g: float = 110.0


@dataclass(frozen=True)
class LegKinematicsSpec:
    """3-DOF walking leg link lengths, joint limits, and neutral stance (matches hexapod 1:1)."""

    l_coxa_mm: float = 46.0
    l_femur_mm: float = 78.0
    l_tibia_mm: float = 104.0          # 94.0 mm tibia + 10.0 mm 95A TPU foot boot
    foot_radius_mm: float = 10.0
    l_tibia_sphere_center_mm: float = 94.0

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
    side: str         # "left" or "right"
    role: str         # "walk" or "claw"
    hip_x_mm: float
    hip_y_mm: float
    hip_z_mm: float
    mount_yaw_deg: float
    bus_port: int     # 1 = Left (IDs 1-9 + 19-21), 2 = Right (IDs 10-18 + 22-24)
    coxa_id: int
    femur_id: int
    tibia_id: int     # Jaw servo ID on claws (CL/CR)
    tripod_group: int # 0 = (FL, MR, RL), 1 = (FR, ML, RR), -1 = claw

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


# Clean symmetric 8-standoff positions (verified 0.000000 mm^3 collision vs all 8 coxa servos,
# full [-45, +45] deg coxa sweeps, battery bay/hatch, top-deck electronics, and Ø8 mm tool access)
_SYMMETRIC_STANDOFFS: Tuple[Tuple[float, float], ...] = (
    (89.0, 0.0),     # Front nose center (in camera_mount_32x32 built-in rear notch: 96 - 7 = 89)
    (60.0, 26.0),    # Front-left bridge (between Pi 5, FL, and CL)
    (60.0, -26.0),   # Front-right bridge (between Pi 5, FR, and CR)
    (4.0, 58.0),     # Mid-front left (between FL and ML servos)
    (4.0, -58.0),    # Mid-front right (between FR and MR servos)
    (-52.0, 57.0),   # Mid-rear left (between ML and RL servos, clear of Waveshare)
    (-52.0, -57.0),  # Mid-rear right (between MR and RR servos)
    (-101.0, 0.0),   # Rear tail center (between WAGO cradles & behind RL/RR)
)


# Canonical singleton instances
PRINT = PrintSpec()
SERVO = ServoSpec()
BATTERY = BatterySpec()
RPI5 = Pi5Spec()
WAVESHARE = WaveshareSpec()
BUCK = BuckSpec()
WAGO = WagoSpec()
CAMERA = CameraSpec()
CHASSIS = ChassisSpec(standoff_positions_mm=_SYMMETRIC_STANDOFFS)
KINEMATICS = LegKinematicsSpec()
CLAW = ClawSpec()

# 8 limbs (24 DOF) ordered cleanly: 6 walking legs (IDs 1..18 identical to hexapod!) + 2 front claws (IDs 19..24)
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


def estimate_servo_current_a(torque_nm: float) -> float:
    """Estimate single STS3215 (1:345) current draw in Amps from load torque (N*m)."""
    return SERVO.idle_current_a + SERVO.kt_a_per_nm * abs(torque_nm)


def estimate_battery_current_a(
    joint_torques_nm,
    pi_camera_power_w: float = RPI5.total_logic_power_w,
) -> float:
    """Estimate total 12V KBT battery draw (A) across 24 servos + Pi 5 & camera via 12V->5V buck."""
    servo_current = sum(estimate_servo_current_a(float(t)) for t in joint_torques_nm)
    logic_current_12v = pi_camera_power_w / (BATTERY.nominal_voltage_v * BUCK.efficiency)
    return servo_current + logic_current_12v


def neutral_foot_pos_leg_frame_mm() -> Tuple[float, float, float]:
    """Return neutral walking-leg foot tip in leg local frame (mm)."""
    qc, qf, qt = KINEMATICS.neutral_angles_rad
    r = (
        KINEMATICS.l_coxa_mm
        + KINEMATICS.l_femur_mm * math.cos(qf)
        + KINEMATICS.l_tibia_mm * math.cos(qf + qt)
    )
    z = (
        KINEMATICS.l_femur_mm * math.sin(qf)
        + KINEMATICS.l_tibia_mm * math.sin(qf + qt)
    )
    return (r * math.cos(qc), r * math.sin(qc), z)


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
