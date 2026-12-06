"""Single-source-of-truth engineering specification for the 18-DOF STS3215 Hexapod (Raspberry Pi 5).

Coordinate Frame Conventions (Right-Handed, Z-Up):
- Units in CAD / STL / manifest: millimeters (mm). MuJoCo scales STL assets by 0.001 (meters).
- Chassis body (`trunk`) origin (0, 0, 0): geometric center of the chassis midplane (Z = 0),
  which is coplanar with all 6 coxa servo centers and all 6 femur pitch axes.
  +X = Forward (toward 32x32mm USB camera), +Y = Left, +Z = Up.
- Each leg frame starts at its hip `(hip_x_mm, hip_y_mm, 0)` rotated about +Z by `mount_yaw_deg`
  so that at `q_coxa = 0`, the leg's local `+X` points radially outward and `+Z` points up.
- Joint axes & sign conventions:
  1. Coxa yaw (`q_coxa`):   axis = (0,  0,  1) [+Z]. +q rotates leg CCW (leftward) viewed from top.
     Body `coxa_<leg>` origin = coxa yaw axis center (0, 0, 0) in leg frame.
     `coxa_clevis_bracket.stl` is exported in this exact frame (coxa shaft at (0,0,0), femur shaft at (+L_COXA, 0, 0)).
  2. Femur pitch (`q_femur`): axis = (0, -1,  0) [-Y]. +q pitches femur UPWARD (+Z).
     Body `femur_<leg>` origin = femur pitch axis center (+L_COXA, 0, 0) in `coxa_<leg>` frame.
     `femur_link.stl` is exported in this exact frame (femur shaft at (0,0,0), tibia shaft at (+L_FEMUR, 0, 0)).
  3. Tibia pitch (`q_tibia`): axis = (0, -1,  0) [-Y]. +q pitches tibia UPWARD, -q folds tibia DOWNWARD (-Z).
     Body `tibia_<leg>` origin = tibia pitch axis center (+L_FEMUR, 0, 0) in `femur_<leg>` frame.
     `tibia_link.stl` is exported in this exact frame (tibia shaft at (0,0,0), foot sphere center at
     (+L_TIBIA_SPHERE_CENTER, 0, 0), foot tip contact at (+L_TIBIA, 0, 0)).
     `foot_tip_tpu.stl` is exported centered on its mounting/sphere origin (sphere center at (0,0,0),
     tip at (+FOOT_RADIUS, 0, 0)) so it mounts at (+L_TIBIA_SPHERE_CENTER, 0, 0) in `tibia_<leg>`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

PROJECT_NAME: str = "Hexapod"


@dataclass(frozen=True)
class PrintSpec:
    """FDM 3D printing tolerances, material densities, captive hex-nut pockets, and top-deck blind mounting constants."""

    bed_max_xy_mm: float = 175.0
    fdm_clearance_mm: float = 0.25
    wall_thickness_mm: float = 3.5
    # Effective printed densities: 40% gyroid + 4 perimeters (PETG/PLA) and high-infill 95A TPU
    petg_effective_density_g_cm3: float = 0.68
    tpu_effective_density_g_cm3: float = 0.95

    # Captive hex-nut dimensions (across flats + FDM clearance) and screw clearance holes
    m3_nut_af_mm: float = 5.65
    m3_nut_h_mm: float = 2.60
    m3_hole_d_mm: float = 3.40

    m25_nut_af_mm: float = 5.15
    m25_nut_h_mm: float = 2.20
    m25_hole_d_mm: float = 2.90

    m2_nut_af_mm: float = 4.15
    m2_nut_h_mm: float = 1.80
    m2_hole_d_mm: float = 2.35

    # Blind top-entry mounting constants (serviceable top-down top deck layout)
    m25_heatset_hole_d_mm: float = 3.60
    m25_heatset_depth_mm: float = 5.50
    m3_heatset_hole_d_mm: float = 4.20
    m3_heatset_depth_mm: float = 5.80
    so101_teardrop_d_mm: float = 5.00
    so101_teardrop_depth_mm: float = 4.50


@dataclass(frozen=True)
class ServoSpec:
    """Feetech STS3215 (1:345 gear ratio, 30 kg-cm @ 12V) serial bus servo.

    Dimensions extracted directly from official Waveshare / Feetech ST3215.dxf
    and 2D_Dimension.pdf blueprints.
    Local servo frame: (0,0,0) = shaft axis center, +X = front/spline end,
    -X = rear end, +/-Y = across 24.72 mm width, +Z = front 25T spline face,
    -Z = rear idler face.
    """

    model_name: str = "Feetech STS3215 (1:345)"
    # Body envelope (mm): output shaft runs along height_mm (35.0 mm) axis
    length_mm: float = 45.22
    width_mm: float = 24.72
    height_mm: float = 35.00
    # Exact ST3215.dxf shaft axis offset from front (spline) end and rear end along length_mm
    shaft_from_front_mm: float = 10.11
    shaft_from_rear_mm: float = 35.11
    # Exact ST3215.dxf 8x M2 (PA2.0) body mounting boss planes (32.00 mm across flat faces)
    m2_top_z_mm: float = 16.40
    m2_bot_z_mm: float = -15.60
    # Top (+Z) 4x M2 holes: 20.70 x 20.50 mm pitch
    m2_top_holes_xy_mm: Tuple[Tuple[float, float], ...] = (
        (-8.30, -10.25),
        (-8.30, 10.25),
        (-29.00, -10.25),
        (-29.00, 10.25),
    )
    # Bottom (-Z) 4x M2 holes: 24.45 x 20.50 mm pitch
    m2_bot_holes_xy_mm: Tuple[Tuple[float, float], ...] = (
        (-8.30, -10.25),
        (-8.30, 10.25),
        (-32.75, -10.25),
        (-32.75, 10.25),
    )
    # Exact asymmetric ST3215.dxf raised bosses (+Z sticker boss vs -Z wire-side rear block)
    sticker_boss_x_range_mm: Tuple[float, float] = (-34.09, -9.16)
    sticker_boss_half_y_mm: float = 7.00
    sticker_boss_z_mm: float = 17.50
    wire_block_x_range_mm: Tuple[float, float] = (-29.71, -17.60)
    wire_block_half_y_mm: float = 9.24
    wire_block_z_mm: float = -17.50
    # Recessed twin 3-pin TTL bus sockets (5264/2.54) on -Z (rear idler) face
    bus_socket_x_range_mm: Tuple[float, float] = (-17.33, -10.95)
    bus_socket_y_range_mm: Tuple[float, float] = (-9.50, 9.50)
    bus_shroud_half_y_mm: float = 10.70
    # 25T spline + aluminum disc horn + coaxial rear idler horn (exact ST3215.dxf span)
    spline_od_mm: float = 5.90
    spline_teeth: int = 25
    horn_od_mm: float = 20.00  # Ø19.95 real aluminum disc horn
    horn_thickness_mm: float = 2.50
    horn_pcd_mm: float = 14.00
    horn_screw_size: str = "M3"
    horn_screw_count: int = 4  # 4x M3 threaded holes on BOTH front 25T & rear idler horns
    horn_m2_count: int = 4  # Legacy alias preserved for compatibility
    rear_idler_od_mm: float = 20.00
    rear_idler_thickness_mm: float = 2.10
    horn_front_outer_z_mm: float = 18.95   # Exact ST3215 2D_Dimension.pdf (36.50 mm flat-to-flat) / SO-ARM101 snug fit
    horn_rear_outer_z_mm: float = -17.55   # Clears -17.50 mm wire-side rear block across full +75 deg femur swing
    horn_front_center_z_mm: float = 17.70  # 18.95 - 2.50/2
    horn_rear_center_z_mm: float = -16.50  # -17.55 + 2.10/2
    span_across_horns_mm: float = 36.50    # 18.95 - (-17.55) — exact ST3215 2D_Dimension.pdf 36.5 mm flat clevis span
    # Mass
    mass_g: float = 55.0
    horn_and_hardware_mass_g: float = 9.0
    # Electrical & mechanical performance @ 12V
    voltage_v: float = 12.0
    stall_torque_kg_cm: float = 30.0
    stall_torque_nm: float = 2.94
    safe_torque_ratio: float = 0.60
    safe_torque_nm: float = 1.764
    no_load_speed_rad_s: float = 4.70
    stall_current_a: float = 2.70
    idle_current_a: float = 0.05
    # MuJoCo actuator & joint dynamics parameters
    kp: float = 35.0
    kv: float = 1.8
    armature: float = 0.008
    damping: float = 0.15
    frictionloss: float = 0.06

    @property
    def kt_a_per_nm(self) -> float:
        """Linear current-per-torque slope (A / N*m) from idle to stall."""
        return (self.stall_current_a - self.idle_current_a) / self.stall_torque_nm


@dataclass(frozen=True)
class BatterySpec:
    """KBT 12V 5200mAh Li-ion battery pack (bare leads, 5A continuous / 10A peak BMS)."""

    model_name: str = "KBT 12V 5200mAh Li-ion (Bare Leads)"
    length_mm: float = 70.0
    width_mm: float = 55.0
    height_mm: float = 38.0
    mass_g: float = 295.0
    nominal_voltage_v: float = 12.0
    capacity_mah: int = 5200
    bms_continuous_a: float = 5.0
    bms_peak_a: float = 10.0
    # Centered in lower battery bay (rises partially into central chassis cavity between coxa servos)
    center_mm: Tuple[float, float, float] = (0.0, 0.0, -24.0)


@dataclass(frozen=True)
class Pi5Spec:
    """Bare Raspberry Pi 5 (no active cooler) powered via native USB-C 5V/5A port."""

    model_name: str = "Raspberry Pi 5"
    length_mm: float = 85.0
    width_mm: float = 56.0
    height_mm: float = 16.0  # 1.6 mm PCB + 14.4 mm stacked USB-A / Ethernet ports (bare board, no cooler)
    mount_pitch_x_mm: float = 58.0
    mount_pitch_y_mm: float = 49.0
    mass_g: float = 46.0  # Bare Raspberry Pi 5 board (no active cooler)
    # Mounted front-center, rotated -90 deg around Z on top deck: 56 mm along X, 85 mm along Y.
    # 4x M2.5 blind heat-set bosses symmetric at (+16.5/+65.5, +/-29.0); PCB bottom Z = +33.0 mm -> center Z = +41.0 mm.
    # USB-C 5V power port at (+13.0, +21.3 mm) faces -X into a 26.5 mm open corridor toward KLUNOXJ buck;
    # 4x USB-A + Ethernet face -Y open air; microSD + power button face +Y open air; 40-pin GPIO faces +X.
    center_mm: Tuple[float, float, float] = (41.0, -10.0, 41.0)
    yaw_deg: float = -90.0
    standoff_z_mm: float = 7.0
    power_input: str = "USB-C 5V/5A (KLUNOXJ 12V->5V Buck, straight plug at deck (+13.0, +21.3 mm) facing -X corridor)"
    usbc_port_deck_xy_mm: Tuple[float, float] = (13.0, 21.3)
    nominal_power_w: float = 6.5
    camera_power_w: float = 1.5
    total_logic_power_w: float = 8.0


@dataclass(frozen=True)
class WaveshareSpec:
    """Waveshare Bus Servo Adapter (A) splitting left (Port 1) and right (Port 2) servo buses."""

    model_name: str = "Waveshare Bus Servo Adapter (A)"
    length_mm: float = 42.0
    width_mm: float = 33.0
    height_mm: float = 14.0
    mount_pitch_x_mm: float = 37.0
    mount_pitch_y_mm: float = 28.0
    mass_g: float = 15.0
    # Mounted rear-left, rotated +90 deg around Z on 4x exact SO-ARM101 Ø5.00 mm blind teardrop press-in sockets
    # for Waveshare's included M2.5 brass hex standoffs (bosses Z = 26..31 mm -> PCB bottom Z = +31.0, center Z = +38.0).
    # USB-C data port faces +Y open air; 12V screw terminal faces -Y toward WAGO/Buck; Port 1 & 2 headers sit over bus bay.
    center_mm: Tuple[float, float, float] = (-30.0, 31.0, 38.0)
    yaw_deg: float = 90.0
    standoff_z_mm: float = 5.0
    # Optional 2200uF 16V low-ESR capacitor location adjacent to 12V screw terminal & +12V WAGO
    cap_diameter_mm: float = 13.0
    cap_height_mm: float = 21.0
    cap_center_mm: Tuple[float, float, float] = (-54.0, 2.0, 36.5)


@dataclass(frozen=True)
class BuckSpec:
    """KLUNOXJ 12V->5V 5A potted DC-DC buck converter (46 x 32 x 18 mm body + short-side mounting ears)."""

    model_name: str = "KLUNOXJ 12V->5V 5A Potted Buck Converter (46x32x18 mm)"
    length_mm: float = 46.0
    width_mm: float = 32.0
    height_mm: float = 18.0
    mass_g: float = 45.0
    output_voltage_v: float = 5.05
    efficiency: float = 0.88
    # Mounted rear-mid on coplanar +2.0 mm raised bed at Z = +28.0 mm (center Z = +37.0 mm) with 2x M3 blind heat-set
    # bosses at (-52.0, -15.0) & (+4.0, -15.0) (56.0 mm mount pitch) and 4 low corner alignment L-bumpers.
    center_mm: Tuple[float, float, float] = (-24.0, -15.0, 37.0)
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
    # Rear symmetric snap-in side-retention cradles at (-70.0, +/-21.0), 100% open top orange levers, zero zip ties.
    pos_12v_center_mm: Tuple[float, float, float] = (-70.0, 21.0, 30.25)
    gnd_center_mm: Tuple[float, float, float] = (-70.0, -21.0, 30.25)


@dataclass(frozen=True)
class CameraSpec:
    """720P USB 2.0 UVC Camera Module (32x32mm, 120 deg DFOV) on SO-ARM101-style front nose bracket."""

    model_name: str = "720P USB 2.0 UVC Camera (120 deg DFOV)"
    board_width_mm: float = 32.0
    board_height_mm: float = 32.0
    depth_mm: float = 22.0
    # Exact SO-ARM101 wrist-camera faceplate pattern (measured from official SO-ARM101 STLs):
    # 27.0 x 27.0 mm 4x self-tapping M2 (PA2.0) pilot holes (Ø1.95 mm, zero nuts) + '+' lens/ear cutout
    mount_pitch_mm: float = 27.0
    m2_pilot_d_mm: float = 1.95
    lens_clearance_d_mm: float = 16.0
    lens_square_cutout_mm: float = 16.0
    lens_ear_slot_w_mm: float = 27.0
    lens_ear_slot_h_mm: float = 6.5
    mass_g: float = 20.0
    dfov_deg: float = 120.0
    fovy_deg: float = 78.0  # Vertical FOV for 16:9 720p sensor with 120 deg diagonal FOV
    tilt_down_deg: float = 10.0  # -10 deg downward pitch for floor/obstacle visibility
    # Center of camera PCB / lens mount in chassis coordinates (top-mounted at local (+10, 0, +25) above (80, 0, 26))
    center_mm: Tuple[float, float, float] = (90.0, 0.0, 51.0)


@dataclass(frozen=True)
class ChassisSpec:
    """Hexagonal twin-deck chassis structure."""

    deck_length_x_mm: float = 170.0  # <= 175 mm (fits A1 Mini / Prusa Mini)
    deck_width_y_mm: float = 148.0   # <= 175 mm
    deck_thickness_mm: float = 6.0
    # Bottom deck spans Z in [-26.0, -20.0], top deck spans Z in [+20.0, +26.0]
    # Clear spacing between decks = 40.0 mm (center-to-center = 46.0 mm)
    bottom_deck_z_min_mm: float = -26.0
    bottom_deck_z_max_mm: float = -20.0
    top_deck_z_min_mm: float = 20.0
    top_deck_z_max_mm: float = 26.0
    standoff_height_mm: float = 40.0
    standoff_outer_d_mm: float = 12.0
    # 6 standoff column XY positions (all clear of servos, battery, and upper-deck electronics)
    standoff_positions_mm: Tuple[Tuple[float, float], ...] = (
        (73.0, 0.0),
        (-77.0, 0.0),
        (28.0, 56.0),
        (28.0, -56.0),
        (-28.0, 56.0),
        (-28.0, -56.0),
    )
    # Semicircular clearance cutout radius around each hip shaft for coxa clevis swing
    hip_cutout_radius_mm: float = 13.0
    # Wiring harness + DC barrel pigtail + 18 TTL bus cables allowance
    wiring_and_misc_mass_g: float = 85.0


@dataclass(frozen=True)
class LegKinematicsSpec:
    """3-DOF leg link lengths, joint limits, and neutral stance."""

    l_coxa_mm: float = 46.0
    l_femur_mm: float = 78.0           # +6 mm bump gives +5.67 mm clearance around 35.11 mm femur servo tail at +75 deg
    l_tibia_mm: float = 104.0          # Tibia pitch axis to distal 95A TPU foot boot traction pad (94.0 mm tibia + 10.0 mm boot)
    foot_radius_mm: float = 10.0       # 95A TPU slip-on foot boot effective contact dome radius
    l_tibia_sphere_center_mm: float = 94.0  # 104.0 - 10.0 (centered right at distal tibia ankle tip)

    # Joint limits (degrees)
    coxa_limits_deg: Tuple[float, float] = (-45.0, 45.0)
    femur_limits_deg: Tuple[float, float] = (-65.0, 75.0)
    tibia_limits_deg: Tuple[float, float] = (-135.0, -25.0)

    # Neutral standing angles (degrees): +femur pitches UP, -tibia folds DOWN
    neutral_coxa_deg: float = 0.0
    neutral_femur_deg: float = 20.0
    neutral_tibia_deg: float = -105.0

    # Default walking body height above ground (chassis midplane Z in mm; +37.5 mm under battery cradle)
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


# Canonical singleton instances
PRINT = PrintSpec()
SERVO = ServoSpec()
BATTERY = BatterySpec()
RPI5 = Pi5Spec()
WAVESHARE = WaveshareSpec()
BUCK = BuckSpec()
WAGO = WagoSpec()
CAMERA = CameraSpec()
CHASSIS = ChassisSpec()
KINEMATICS = LegKinematicsSpec()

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


def estimate_servo_current_a(torque_nm: float) -> float:
    """Estimate single STS3215 (1:345) current draw in Amps from load torque (N*m)."""
    return SERVO.idle_current_a + SERVO.kt_a_per_nm * abs(torque_nm)


def estimate_battery_current_a(
    joint_torques_nm,
    pi_camera_power_w: float = RPI5.total_logic_power_w,
) -> float:
    """Estimate total 12V KBT battery draw (A) across 18 servos + Pi 5 & camera via 12V->5V buck."""
    servo_current = sum(estimate_servo_current_a(float(t)) for t in joint_torques_nm)
    logic_current_12v = pi_camera_power_w / (BATTERY.nominal_voltage_v * BUCK.efficiency)
    return servo_current + logic_current_12v


def neutral_foot_pos_leg_frame_mm() -> Tuple[float, float, float]:
    """Return neutral stance foot tip (bottom of Ø18mm sphere) in leg local frame (mm)."""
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
