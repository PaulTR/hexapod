"""Parametric 3D CAD generator for the 18-DOF STS3215 Compact Hexapod Robot (Raspberry Pi 5).

Uses `manifold3d` exact CSG booleans + `trimesh` to export:
- 10 watertight printable binary STLs in `dist/stl/` (all <= 175 mm in X/Y, captive hex nuts)
- 8 realistic hardware visual reference STLs in `dist/hardware_stl/`
- Complete `dist/parts_manifest.json` with exact volumes, masses, CoMs, 3x3 inertia tensors,
  print settings, and exact assembled 3D transforms for all 12 assembly steps.
"""

from __future__ import annotations

import base64
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import manifold3d as m3d
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from hexapod.spec import (
    BATTERY,
    BUCK,
    CAMERA,
    CHASSIS,
    KINEMATICS,
    LEG_CONFIGS,
    PRINT,
    PROJECT_NAME,
    RPI5,
    SERVO,
    WAGO,
    WAVESHARE,
    neutral_foot_pos_leg_frame_mm,
)

# ---------------------------------------------------------------------------
# Low-level manifold3d CSG helpers (all units in millimeters)
# ---------------------------------------------------------------------------


def box(sx: float, sy: float, sz: float, center: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> m3d.Manifold:
    """Create a box of size (sx, sy, sz) centered at `center`."""
    obj = m3d.Manifold.cube([float(sx), float(sy), float(sz)], center=True)
    if center != (0.0, 0.0, 0.0):
        obj = obj.translate(list(center))
    return obj


def box_bounds(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> m3d.Manifold:
    """Create an axis-aligned box spanning [x0, x1] x [y0, y1] x [z0, z1]."""
    return box(x1 - x0, y1 - y0, z1 - z0, ((x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5))


def cyl(
    radius: float,
    height: float,
    center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    segments: int = 36,
    axis: str = "z",
) -> m3d.Manifold:
    """Create a cylinder centered at `center` along 'x', 'y', or 'z'."""
    obj = m3d.Manifold.cylinder(float(height), float(radius), float(radius), segments, center=True)
    if axis == "x":
        obj = obj.rotate([0.0, 90.0, 0.0])
    elif axis == "y":
        obj = obj.rotate([90.0, 0.0, 0.0])
    if center != (0.0, 0.0, 0.0):
        obj = obj.translate(list(center))
    return obj


def hex_prism(
    across_flats: float,
    height: float,
    center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    axis: str = "z",
) -> m3d.Manifold:
    """Create a hexagonal prism (for captive hex-nut traps) with given across-flats width."""
    circumradius = across_flats / math.sqrt(3.0)
    return cyl(circumradius, height, center=center, segments=6, axis=axis)


def rounded_rect_extrude(
    sx: float,
    sy: float,
    radius: float,
    z0: float,
    z1: float,
    segments: int = 24,
) -> m3d.Manifold:
    """Extrude a rounded rectangle centered at XY=(0,0) from z0 to z1."""
    r = min(radius, sx * 0.45, sy * 0.45)
    hx = sx * 0.5 - r
    hy = sy * 0.5 - r
    corners = [
        m3d.CrossSection.circle(r, segments).translate([cx, cy])
        for cx in (-hx, hx)
        for cy in (-hy, hy)
    ]
    cs = m3d.CrossSection.batch_boolean(corners, m3d.OpType.Add).hull()
    return cs.extrude(z1 - z0).translate([0.0, 0.0, z0])


def polygon_extrude(points_2d: Sequence[Tuple[float, float]], z0: float, z1: float) -> m3d.Manifold:
    """Extrude a 2D CCW polygon from z0 to z1."""
    cs = m3d.CrossSection([list(points_2d)])
    return cs.extrude(z1 - z0).translate([0.0, 0.0, z0])


def _so101_teardrop_pocket(
    r: float,
    depth: float,
    z_top: float,
    center_xy: Tuple[float, float],
    segments: int = 48,
) -> m3d.Manifold:
    """Classic 45-deg tangent teardrop blind socket matching official SO-ARM101 waveshare_mounting_plate_so101_v2.stl.

    Circle of radius `r` (default 2.50 mm -> Ø5.00 mm) hull-unioned with its 45-deg tangent apex at
    (0, +r*sqrt(2)), yielding a 5.000 x 6.036 mm profile for press-in M2.5 brass hex standoffs.
    Extruded from (z_top - depth) through (z_top + 0.5) so the blind pocket opens cleanly at `z_top`.
    """
    c = m3d.CrossSection.circle(r, segments)
    t = r / math.sqrt(2.0)
    apex_y = r * math.sqrt(2.0)
    tri = m3d.CrossSection([[(-t, t), (t, t), (0.0, apex_y)]])
    profile = m3d.CrossSection.batch_boolean([c, tri], m3d.OpType.Add).hull()
    return profile.extrude(depth + 0.5).translate([center_xy[0], center_xy[1], z_top - depth])


def union_all(parts: Sequence[m3d.Manifold]) -> m3d.Manifold:
    """Fast balanced union of manifold primitives."""
    valid = [p for p in parts if not p.is_empty()]
    if not valid:
        raise ValueError("union_all called with empty parts list")
    if len(valid) == 1:
        return valid[0]
    return m3d.Manifold.batch_boolean(valid, m3d.OpType.Add)


def subtract_all(base: m3d.Manifold, cutters: Sequence[m3d.Manifold]) -> m3d.Manifold:
    """Subtract a list of cutters from base."""
    valid = [c for c in cutters if not c.is_empty()]
    if not valid:
        return base
    return base - union_all(valid)


def manifold_to_trimesh(solid: m3d.Manifold) -> trimesh.Trimesh:
    """Convert a manifold3d.Manifold to a verified watertight trimesh.Trimesh."""
    mesh_data = solid.to_mesh()
    verts = np.asarray(mesh_data.vert_properties[:, :3], dtype=np.float64)
    faces = np.asarray(mesh_data.tri_verts, dtype=np.int64)
    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    trimesh.repair.fix_normals(tm)
    return tm


def horn_cutouts(
    center: Tuple[float, float, float],
    axis: str,
    recess_side: float,
    arm_thickness: float,
    is_front_horn: bool = True,
) -> m3d.Manifold:
    """Create 4x M3 bolt holes + center shaft bore for BOTH front 25T & rear idler Ø20mm aluminum horns.

    Uses flat horn-seating inner clevis faces (exact SO-ARM101 36.40 mm span, zero circular recess)
    so the aluminum horns clamp dead-flush without pulling the clevis arms inward.
    """
    _ = (recess_side, is_front_horn)
    cutters: List[m3d.Manifold] = []
    # Center M3x6 shaft-screw access bore (Ø6.4 mm clearance for socket head / spline)
    cutters.append(cyl(3.2, arm_thickness + 4.0, center=center, segments=24, axis=axis))

    # 4x M3 (Ø3.40 mm) clearance holes on Ø14.0 mm PCD (at 45, 135, 225, 315 deg) on BOTH front & rear horns
    pcd_r = SERVO.horn_pcd_mm * 0.5
    hole_r = PRINT.m3_hole_d_mm * 0.5
    for k in range(4):
        ang = math.radians(45.0 + 90.0 * k)
        dx = pcd_r * math.cos(ang)
        dy = pcd_r * math.sin(ang)
        hc = list(center)
        if axis == "z":
            hc[0] += dx
            hc[1] += dy
        elif axis == "y":
            hc[0] += dx
            hc[2] += dy
        cutters.append(cyl(hole_r, arm_thickness + 4.0, center=tuple(hc), segments=20, axis=axis))
    return union_all(cutters)


def _deck_outline_2d() -> m3d.CrossSection:
    """Clean chamfered hexagonal deck profile (170 x 148 mm, <= 175 mm in X and Y)."""
    # Symmetrical 12-gon that smoothly encloses all 6 hip mounts + 6 standoffs + electronics
    # Max X = +/-85.0 (170 mm), Max Y = +/-74.0 (148 mm)
    pts = [
        (85.0, -24.0),
        (85.0, 24.0),
        (74.0, 56.0),
        (42.0, 74.0),
        (-42.0, 74.0),
        (-74.0, 56.0),
        (-85.0, 24.0),
        (-85.0, -24.0),
        (-74.0, -56.0),
        (-42.0, -74.0),
        (42.0, -74.0),
        (74.0, -56.0),
    ]
    return m3d.CrossSection([pts])


def _hip_swing_cutout(z0: float, z1: float) -> m3d.Manifold:
    """Fanned +/-45 deg cutouts at all 6 hip shafts clearing coxa clevis arms (r=11.8 mm) without cutting M2 bosses."""
    cutters: List[m3d.Manifold] = []
    h = z1 - z0
    r = CHASSIS.hip_cutout_radius_mm  # 13.0 mm (clears r_boss=11.8 mm while staying inside r_m2=13.19 mm)
    arm_hw = 12.8  # +1.0 mm clearance on each side of the 11.8 mm half-width coxa clevis arm
    # Smooth 2D swept fan across [-45, +45] deg: hull of shaft circle + extreme +/-45 deg arm & outer spine rectangles
    c_2d = m3d.CrossSection.circle(r, 36)
    arm_rect = m3d.CrossSection([[(0.0, -arm_hw), (38.0, -arm_hw), (38.0, arm_hw), (0.0, arm_hw)]])
    spine_tip = m3d.CrossSection([[(27.5, -19.6), (42.0, -19.6), (42.0, 19.6), (27.5, 19.6)]])
    fan_2d = m3d.CrossSection.batch_boolean(
        [
            c_2d,
            arm_rect.rotate(-45.0),
            arm_rect.rotate(0.0),
            arm_rect.rotate(45.0),
        ],
        m3d.OpType.Add,
    ).hull()
    fan_2d = m3d.CrossSection.batch_boolean(
        [fan_2d, spine_tip.rotate(-45.0), spine_tip.rotate(45.0)],
        m3d.OpType.Add,
    )
    local_cut = fan_2d.extrude(h).translate([0.0, 0.0, z0])
    for leg in LEG_CONFIGS:
        cutters.append(local_cut.rotate([0.0, 0.0, leg.mount_yaw_deg]).translate([leg.hip_x_mm, leg.hip_y_mm, 0.0]))
    return union_all(cutters)


def _coxa_servo_saddle(is_top: bool) -> Tuple[m3d.Manifold, m3d.Manifold]:
    """Generate exact ST3215.dxf screw-mounted coxa servo seats (4x M2 top + 4x M2 bottom) for all 6 hips.

    Local hip frame: shaft at (0,0,0), servo body X in [-35.11, +10.11], Y in [-12.36, +12.36],
    flat M2 boss faces at Z = +16.40 mm (top) and Z = -15.60 mm (bottom).
    Returns (additions, subtractions).
    """
    adds: List[m3d.Manifold] = []
    subs: List[m3d.Manifold] = []

    m2_r = PRINT.m2_hole_d_mm * 0.5  # 1.175 mm (Ø2.35 mm clearance)
    csink_r = 2.30                   # Ø4.60 mm countersink / screwdriver access bore

    if not is_top:
        # Bottom deck (-Z face): flat pad rising from Z = -20.0 to Z = -15.60 mm (exact bottom M2 boss plane).
        # _hip_swing_cutout cuts Z <= -17.45 inside the fanned swing opening, naturally leaving a continuous
        # 1.85 mm stepped front M2 flange (Z in [-17.45, -15.60]) strictly above the -17.65 mm bottom clevis arm!
        z_plate = CHASSIS.bottom_deck_z_max_mm  # -20.0
        z_seat = SERVO.m2_bot_z_mm              # -15.60
        # Rear limit X = -35.8 keeps 0.00 mm^3 overlap with rear-corner KBT battery reliefs & battery bay
        pad = box_bounds(-35.8, -5.5, -13.2, 13.2, z_plate - 0.5, z_seat)
        local_add = pad

        sub_parts: List[m3d.Manifold] = [
            # Front circular idler relief clearing coaxial rear idler boss
            cyl(10.6, 5.0, center=(0.0, 0.0, -15.35), segments=32),
            # Widened -Z wire-side raised rear-block recess (19.30 mm wide, +0.41 mm/side XY & +0.40 mm Z clearance)
            box_bounds(-30.3, -17.0, -9.65, 9.65, -17.90, -13.0),
            # Through-deck twin 3-pin TTL bus socket window (20.40 mm wide, exact DXF socket X in [-17.33, -10.95])
            box_bounds(-17.8, -10.75, -10.20, 10.20, CHASSIS.bottom_deck_z_min_mm - 2.0, -13.0),
        ]
        # 4x exact ST3215.dxf bottom M2 through-holes + underside countersinks
        for mx, my in SERVO.m2_bot_holes_xy_mm:
            sub_parts.append(cyl(m2_r, 16.0, center=(mx, my, -20.0), segments=18))
            if mx > -20.0:
                # Front pair (-8.30, +/-10.25): straight underside access up to Z = -17.45 (1.85 mm clamping web)
                sub_parts.append(cyl(csink_r, 12.0, center=(mx, my, -23.45), segments=20))
            else:
                # Rear pair (-32.75, +/-10.25): deep underside countersink up to Z = -18.60 (3.00 mm clamping web)
                sub_parts.append(cyl(csink_r, 12.0, center=(mx, my, -24.60), segments=20))
        local_sub = union_all(sub_parts)
    else:
        # Top deck (+Z face): flat pad dropping from Z = +20.0 to Z = +16.40 mm (exact top M2 boss plane).
        # _hip_swing_cutout cuts Z >= +18.90 inside the fanned swing opening, naturally leaving a continuous
        # 2.50 mm stepped front M2 flange (Z in [+16.40, +18.90]) strictly below the +19.60 mm top clevis arm!
        z_plate = CHASSIS.top_deck_z_min_mm  # +20.0
        z_seat = SERVO.m2_top_z_mm           # +16.40
        pad = box_bounds(-32.5, -5.5, -13.2, 13.2, z_seat, z_plate + 0.5)
        local_add = pad

        sub_parts = [
            # Full-height Ø21.2 mm circular horn cutout (Z in [13.5, 26.5], joining seamlessly into _hip_swing_cutout)
            # + full-length +Z raised sticker-boss recess (15.00 mm wide, +0.40 mm Z clearance)
            cyl(10.6, 13.0, center=(0.0, 0.0, 20.0), segments=48),
            box_bounds(-35.5, 11.0, -7.50, 7.50, 13.0, 17.90),
        ]
        # 4x exact ST3215.dxf top M2 through-holes + topside countersinks (flush below Z = +26.0 mm!)
        for mx, my in SERVO.m2_top_holes_xy_mm:
            sub_parts.append(cyl(m2_r, 16.0, center=(mx, my, 20.0), segments=18))
            if mx > -20.0:
                # Front pair (-8.30, +/-10.25): top access bore down to Z = +18.20 (1.80 mm web, head < +19.60!)
                sub_parts.append(cyl(csink_r, 14.0, center=(mx, my, 25.20), segments=20))
            else:
                # Rear pair (-29.00, +/-10.25): deep countersink down to Z = +19.60 (3.20 mm web, flush under electronics!)
                sub_parts.append(cyl(csink_r, 14.0, center=(mx, my, 26.60), segments=20))
        local_sub = union_all(sub_parts)

    for leg in LEG_CONFIGS:
        adds.append(local_add.rotate([0.0, 0.0, leg.mount_yaw_deg]).translate([leg.hip_x_mm, leg.hip_y_mm, 0.0]))
        subs.append(local_sub.rotate([0.0, 0.0, leg.mount_yaw_deg]).translate([leg.hip_x_mm, leg.hip_y_mm, 0.0]))

    return union_all(adds), union_all(subs)


# ---------------------------------------------------------------------------
# 10 Printable STL Builders
# ---------------------------------------------------------------------------


def build_chassis_bottom_deck() -> m3d.Manifold:
    """1. chassis_bottom_deck.stl (qty 1): Hexagonal baseplate, battery aperture, 6 coxa saddles."""
    z0, z1 = CHASSIS.bottom_deck_z_min_mm, CHASSIS.bottom_deck_z_max_mm  # [-26.0, -20.0]
    plate = _deck_outline_2d().extrude(z1 - z0).translate([0.0, 0.0, z0])

    saddles_add, saddles_sub = _coxa_servo_saddle(is_top=False)
    solid = plate + saddles_add

    cutters: List[m3d.Manifold] = [
        _hip_swing_cutout(z0 - 2.0, -17.45),
        saddles_sub,
    ]

    # Central battery bay aperture (71.5 x 56.5 mm) so KBT 12V pack sits centered at Z = -24mm
    bat_w_x = BATTERY.length_mm + 1.5
    bat_w_y = BATTERY.width_mm + 1.5
    cutters.append(box(bat_w_x, bat_w_y, 20.0, center=(0.0, 0.0, (z0 + z1) * 0.5)))

    # Rear-corner wire-exit reliefs on BOTH (-X, +Y) and (-X, -Y) corners for KBT12-52A-01 corner leads
    # (CCW winding required by manifold3d CrossSection; works label-up or label-down, 0.00 mm^3 saddle overlap)
    corner_relief_pts_pos_y = [
        (-41.0, 18.0),
        (-34.0, 18.0),
        (-17.5, 26.0),
        (-17.5, 34.5),
        (-31.5, 34.5),
        (-41.0, 25.0),
    ]
    corner_relief_pts_neg_y = [(x, -y) for (x, y) in reversed(corner_relief_pts_pos_y)]
    cutters.append(polygon_extrude(corner_relief_pts_pos_y, z0 - 2.0, z1 + 2.0))
    cutters.append(polygon_extrude(corner_relief_pts_neg_y, z0 - 2.0, z1 + 2.0))

    # 4x M3 bolt holes + top-side captive hex-nut pockets for battery_cradle_hatch at (+/-40.5, +/-12.0)
    # Placed inward from the corners so both rear corners stay 100% unobstructed for the KBT corner wire exit
    for bx in (-40.5, 40.5):
        for by in (-12.0, 12.0):
            cutters.append(cyl(PRINT.m3_hole_d_mm * 0.5, 16.0, center=(bx, by, (z0 + z1) * 0.5), segments=20))
            cutters.append(
                hex_prism(PRINT.m3_nut_af_mm + PRINT.fdm_clearance_mm, PRINT.m3_nut_h_mm + 0.3, center=(bx, by, z1 - 1.2))
            )

    # 6x Standoff M3 holes + underside countersunk hex-nut traps
    for sx, sy in CHASSIS.standoff_positions_mm:
        cutters.append(cyl(PRINT.m3_hole_d_mm * 0.5, 16.0, center=(sx, sy, (z0 + z1) * 0.5), segments=20))
        cutters.append(
            hex_prism(PRINT.m3_nut_af_mm + PRINT.fdm_clearance_mm, PRINT.m3_nut_h_mm + 0.3, center=(sx, sy, z0 + 1.2))
        )

    # Weight-saving ventilation slots front/rear of battery bay (clear of M3 nut pockets at +/-40.5 & standoffs)
    for vx in (-53.5, 53.5):
        cutters.append(rounded_rect_extrude(11.0, 22.0, 3.0, z0 - 2.0, z1 + 2.0).translate([vx, 0.0, 0.0]))

    return subtract_all(solid, cutters)


def build_chassis_top_deck() -> m3d.Manifold:
    """2. chassis_top_deck.stl (qty 1): Serviceable top-down electronics deck (Pi 5, Waveshare, Buck, 2x WAGO, Camera)."""
    z0, z1 = CHASSIS.top_deck_z_min_mm, CHASSIS.top_deck_z_max_mm  # [+20.0, +26.0]
    plate = _deck_outline_2d().extrude(z1 - z0).translate([0.0, 0.0, z0])
    saddles_add, saddles_sub = _coxa_servo_saddle(is_top=True)

    adds: List[m3d.Manifold] = [plate, saddles_add]
    cutters: List[m3d.Manifold] = [
        _hip_swing_cutout(18.90, z1 + 0.25),
        saddles_sub,
    ]

    # 6x Standoff M3 through-holes + topside hex-nut traps
    for sx, sy in CHASSIS.standoff_positions_mm:
        cutters.append(cyl(PRINT.m3_hole_d_mm * 0.5, 18.0, center=(sx, sy, (z0 + z1) * 0.5), segments=20))
        cutters.append(
            hex_prism(PRINT.m3_nut_af_mm + PRINT.fdm_clearance_mm, PRINT.m3_nut_h_mm + 0.3, center=(sx, sy, z1 - 1.2))
        )

    # --- Raspberry Pi 5 (front-center at (+41, -10), rotated -90 deg around Z) ---
    # 4x Ø7.6 mm (r=3.8) x 7.0 mm tall blind M2.5 heat-set bosses (Z = 26..33) symmetric at (+16.5/+65.5, +/-29.0)
    # Blind Ø3.60 mm x 5.5 mm pockets (Z = 27.5..33.0, 7.5 mm unbroken solid floor beneath) + 0.4 mm lead-in chamfer.
    px, py = RPI5.center_mm[0], RPI5.center_mm[1]
    pi_rad = math.radians(RPI5.yaw_deg)
    ca, sa = math.cos(pi_rad), math.sin(pi_rad)
    pi_boss_top = z1 + RPI5.standoff_z_mm  # +33.0 mm
    for hx_p in (-39.0, 19.0):
        for hy_p in (-24.5, 24.5):
            hx = px + ca * hx_p - sa * hy_p
            hy = py + sa * hx_p + ca * hy_p
            adds.append(
                cyl(3.8, RPI5.standoff_z_mm + 0.5, center=(hx, hy, z1 + RPI5.standoff_z_mm * 0.5 - 0.25), segments=28)
            )
            h_pocket = PRINT.m25_heatset_depth_mm + 0.5
            z_pocket_bot = pi_boss_top - PRINT.m25_heatset_depth_mm
            cutters.append(
                cyl(PRINT.m25_heatset_hole_d_mm * 0.5, h_pocket, center=(hx, hy, z_pocket_bot + h_pocket * 0.5), segments=24)
            )
            # 0.4 mm iron lead-in chamfer (Ø4.1 mm x 0.8 mm at Z = 33.1)
            cutters.append(cyl(2.05, 0.8, center=(hx, hy, pi_boss_top + 0.1), segments=24))

    # --- Waveshare Bus Servo Adapter (A) at (-30, +31), rotated +90 deg around Z ---
    # 4x Ø9.2 mm (r=4.6) x 5.0 mm tall bosses (Z = 26..31) at (-44/-16, +12.5/+49.5) with blind SO-ARM101 Ø5.00 mm
    # teardrop press-in sockets (depth 4.5 mm -> Z = 26.5..31.0, 6.5 mm solid floor beneath) for included brass standoffs.
    wx, wy = WAVESHARE.center_mm[0], WAVESHARE.center_mm[1]
    ws_rad = math.radians(WAVESHARE.yaw_deg)
    wca, wsa = math.cos(ws_rad), math.sin(ws_rad)
    ws_boss_top = z1 + WAVESHARE.standoff_z_mm  # +31.0 mm
    for dx in (-WAVESHARE.mount_pitch_x_mm * 0.5, WAVESHARE.mount_pitch_x_mm * 0.5):
        for dy in (-WAVESHARE.mount_pitch_y_mm * 0.5, WAVESHARE.mount_pitch_y_mm * 0.5):
            hx = wx + wca * dx - wsa * dy
            hy = wy + wsa * dx + wca * dy
            adds.append(
                cyl(4.6, WAVESHARE.standoff_z_mm + 0.5, center=(hx, hy, z1 + WAVESHARE.standoff_z_mm * 0.5 - 0.25), segments=32)
            )
            cutters.append(
                _so101_teardrop_pocket(
                    PRINT.so101_teardrop_d_mm * 0.5,
                    PRINT.so101_teardrop_depth_mm,
                    ws_boss_top,
                    (hx, hy),
                )
            )

    # --- KLUNOXJ 12V->5V Potted Buck Converter at (-24, -15), yaw 0 deg ---
    # Coplanar +2.0 mm flat raised bed (Z = 28.0 mm) + bridge + 2x Ø9.0 mm M3 blind heat-set bosses at (-52, -15) & (+4, -15)
    # with blind Ø4.20 mm x 5.8 mm pockets (Z = 22.2..28.0, 2.2 mm solid floor above Z = 20.0) + 4 low corner L-bumpers.
    bx, by = BUCK.center_mm[0], BUCK.center_mm[1]
    z_bed = z1 + BUCK.bed_z_mm  # +28.0 mm
    bed_h = z_bed - (z1 - 0.5)  # 2.5 mm
    bed_zc = 0.5 * (z1 - 0.5 + z_bed)
    buck_bed = rounded_rect_extrude(48.8, 34.8, 2.5, z1 - 0.5, z_bed).translate([bx, by, 0.0])
    buck_bridge = box(BUCK.mount_pitch_mm, 13.0, bed_h, center=(bx, by, bed_zc))
    buck_adds: List[m3d.Manifold] = [buck_bed, buck_bridge]
    for mx in (bx - BUCK.mount_pitch_mm * 0.5, bx + BUCK.mount_pitch_mm * 0.5):
        buck_adds.append(cyl(4.5, bed_h, center=(mx, by, bed_zc), segments=28))
        h_m3 = PRINT.m3_heatset_depth_mm + 0.5
        z_m3_bot = z_bed - PRINT.m3_heatset_depth_mm
        cutters.append(
            cyl(PRINT.m3_heatset_hole_d_mm * 0.5, h_m3, center=(mx, by, z_m3_bot + h_m3 * 0.5), segments=24)
        )
        # 0.4 mm lead-in chamfer (Ø4.7 mm x 0.8 mm at Z = 28.1)
        cutters.append(cyl(PRINT.m3_heatset_hole_d_mm * 0.5 + 0.25, 0.8, center=(mx, by, z_bed + 0.1), segments=24))

    # 4 low 3.5 mm corner alignment L-bumpers (Z = 28.0..31.5), rooted into deck at Z = 25.5,
    # leaving 22 mm wide open +/-X ends (ears & wires) and 28 mm wide open +/-Y middle sides.
    bumper_in_x = BUCK.length_mm + 0.8  # 46.8 mm (+0.4 mm/side clearance)
    bumper_in_y = BUCK.width_mm + 0.8   # 32.8 mm (+0.4 mm/side clearance)
    bumper_t = 1.6
    bumper_h = 3.5
    bumper_outer = box(
        bumper_in_x + 2.0 * bumper_t,
        bumper_in_y + 2.0 * bumper_t,
        bumper_h + 2.5,
        center=(bx, by, z_bed + bumper_h * 0.5 - 1.25),
    )
    bumper_cutters = [
        box(bumper_in_x, bumper_in_y, bumper_h + 6.0, center=(bx, by, z_bed + bumper_h * 0.5)),
        box(bumper_in_x + 12.0, 22.0, bumper_h + 6.0, center=(bx, by, z_bed + bumper_h * 0.5)),
        box(28.0, bumper_in_y + 12.0, bumper_h + 6.0, center=(bx, by, z_bed + bumper_h * 0.5)),
    ]
    buck_adds.append(subtract_all(bumper_outer, bumper_cutters))
    adds.append(union_all(buck_adds))

    # --- 2x WAGO 221-413 Snap-In Side-Retention Cradles at (-70.0, +/-21.0) ---
    # Flush base Z = 26.0, inner 19.45 x 19.45 mm, -X backstop, tiny +X outer corner stops (14.65 mm open +X wire entry),
    # and twin flexing cantilever side-clips on +/-Y walls (1.8 mm thick x 9.5 mm long, Z = 25.6..32.8) with 0.42 mm
    # inward 45-deg beveled snap lip at Z = 32.10..32.80 (0.10 mm above Z=32.0 housing, 1.605 mm clear of orange levers).
    w_in = 19.45
    w_h_in = w_in * 0.5  # 9.725 mm
    clip_t = 1.8
    clip_len_x = 9.5
    lip_in = 0.42
    y_in = w_h_in              # 9.725 mm
    y_out = w_h_in + clip_t    # 11.525 mm
    y_lip = y_in - lip_in      # 9.305 mm
    clip_pts_pos_yz = [
        (y_in, z1 - 0.4),
        (y_out, z1 - 0.4),
        (y_out, 32.80),
        (y_in, 32.80),
        (y_lip, 32.38),
        (y_lip, 32.10),
        (y_in, 32.10),
    ]
    clip_pts_neg_yz = [(-u, v) for (u, v) in reversed(clip_pts_pos_yz)]
    for w_center in (WAGO.pos_12v_center_mm, WAGO.gnd_center_mm):
        wx0, wy0 = w_center[0], w_center[1]
        backstop = box_bounds(
            wx0 - w_h_in - 2.0,
            wx0 - w_h_in,
            wy0 - 10.925,
            wy0 + 10.925,
            z1 - 0.4,
            z1 + 4.2,
        )
        stop_pos_y = box_bounds(
            wx0 + w_h_in,
            wx0 + w_h_in + 1.8,
            wy0 + w_h_in - 2.4,
            wy0 + w_h_in,
            z1 - 0.4,
            z1 + 3.8,
        )
        stop_neg_y = box_bounds(
            wx0 + w_h_in,
            wx0 + w_h_in + 1.8,
            wy0 - w_h_in,
            wy0 - w_h_in + 2.4,
            z1 - 0.4,
            z1 + 3.8,
        )
        yz_to_xyz = [
            [0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, wy0],
            [0.0, 1.0, 0.0, 0.0],
        ]
        clip_pos = polygon_extrude(clip_pts_pos_yz, wx0 - clip_len_x * 0.5, wx0 + clip_len_x * 0.5).transform(yz_to_xyz)
        clip_neg = polygon_extrude(clip_pts_neg_yz, wx0 - clip_len_x * 0.5, wx0 + clip_len_x * 0.5).transform(yz_to_xyz)
        adds.append(union_all([backstop, stop_pos_y, stop_neg_y, clip_pos, clip_neg]))

    # --- Front Camera Mount Bolt Holes + Captive M3 Hex-Nut Traps at (+80, +/-14) ---
    for cy_bolt in (-14.0, 14.0):
        cutters.append(cyl(PRINT.m3_hole_d_mm * 0.5, 16.0, center=(80.0, cy_bolt, (z0 + z1) * 0.5), segments=20))
        cutters.append(
            hex_prism(PRINT.m3_nut_af_mm + PRINT.fdm_clearance_mm, PRINT.m3_nut_h_mm + 0.3, center=(80.0, cy_bolt, z0 + 1.2))
        )

    # --- 10 Clean Cable Pass-Through Bays (0.0000 mm^3 servo-saddle overlap & 0.0000 mm^3 boss clipping) ---
    cable_openings = (
        # 1. Rear Battery 12V Bay directly between both WAGO 221-413 snap-in cradles
        (-64.0, 0.0, 9.5, 15.0, 3.0),
        # 2. Central Power & USB Corridor between Buck, Waveshare & Pi 5 (-X USB-C)
        (0.0, 14.0, 12.0, 20.0, 3.5),
        # 3. Pi 5 Cooling & Central Trunk Bay (clear of all 4 symmetric Pi M2.5 blind bosses)
        (41.0, 0.0, 28.0, 34.0, 5.0),
        # 4. Waveshare Under-Board Bus Trunk Bay (directly beneath vertical Port 1 & Port 2 3-pin headers)
        (-28.0, 27.0, 11.0, 18.0, 3.0),
        # 5. Waveshare-Buck 12V Wire Trough (between Waveshare -Y 12V terminal & Buck +Y side)
        (-30.0, 5.5, 14.0, 5.6, 2.2),
        # 6. Perimeter Motor Bus Bays (FL/ML, FR/MR, RR/Buck)
        (22.0, 44.0, 12.0, 8.0, 2.8),
        (22.0, -44.0, 12.0, 8.0, 2.8),
        (-24.0, -42.5, 13.0, 8.0, 2.8),
        # 7. Front Camera USB Bays flanking front standoff & camera mount
        (75.0, -28.0, 7.5, 9.0, 2.5),
        (75.0, 28.0, 7.5, 9.0, 2.5),
    )
    for cx, cy, sx, sy, rad in cable_openings:
        cutters.append(rounded_rect_extrude(sx, sy, rad, z0 - 2.0, z1 + 2.0).translate([cx, cy, 0.0]))

    # --- 6 Flush Harness Zip-Tie Anchors (cable bundles ONLY, zero zip ties on electronics) ---
    zip_tie_slots = (
        (17.0, 53.0, 2.8, 6.0, 12.0),
        (17.0, -53.0, 2.8, 6.0, 12.0),
        (-17.0, -53.0, 2.8, 6.0, 12.0),
        (-55.0, 0.0, 2.6, 6.0, 12.0),
        (9.0, 14.0, 2.6, 6.0, 12.0),
        (9.0, -2.0, 2.6, 6.0, 12.0),
    )
    for zx, zy, zsx, zsy, zsz in zip_tie_slots:
        cutters.append(box(zsx, zsy, zsz, center=(zx, zy, (z0 + z1) * 0.5)))

    return subtract_all(union_all(adds), cutters)


def build_chassis_standoff_column() -> m3d.Manifold:
    """3. chassis_standoff_column.stl (qty 6): Octagonal load-bearing column (40 mm tall, M3 through-bore)."""
    h = CHASSIS.standoff_height_mm  # 40.0 mm, spans Z in [-20.0, +20.0]
    r_mid = CHASSIS.standoff_outer_d_mm * 0.5  # 6.0 mm
    r_end = r_mid + 1.2  # 7.2 mm wide load-bearing flanges (14.4 mm OD)

    shaft = cyl(r_mid, h, center=(0.0, 0.0, 0.0), segments=8)
    flange_top = cyl(r_end, 4.0, center=(0.0, 0.0, h * 0.5 - 2.0), segments=8)
    flange_bot = cyl(r_end, 4.0, center=(0.0, 0.0, -h * 0.5 + 2.0), segments=8)
    body = union_all([shaft, flange_top, flange_bot])
    bore = cyl(PRINT.m3_hole_d_mm * 0.5, h + 4.0, center=(0.0, 0.0, 0.0), segments=24)
    return body - bore


def build_battery_cradle_hatch() -> m3d.Manifold:
    """4. battery_cradle_hatch.stl (qty 1): Underside cradle for KBT 12V 5200mAh Li-ion battery."""
    # Battery centered at (0, 0, -24.0), height 38.0 -> Z in [-43.0, -5.0].
    # Bottom deck underside is at Z = -26.0.
    clr = 0.6
    inner_x = BATTERY.length_mm + 2.0 * clr  # 71.2
    inner_y = BATTERY.width_mm + 2.0 * clr   # 56.2
    wall = 3.2
    floor_t = 3.5

    z_bot = BATTERY.center_mm[2] - BATTERY.height_mm * 0.5 - floor_t  # -46.5
    z_top = CHASSIS.bottom_deck_z_min_mm                              # -26.0

    outer = rounded_rect_extrude(inner_x + 2 * wall, inner_y + 2 * wall, 4.0, z_bot, z_top)
    cavity = box_bounds(
        -inner_x * 0.5,
        inner_x * 0.5,
        -inner_y * 0.5,
        inner_y * 0.5,
        z_bot + floor_t,
        z_top + 4.0,
    )

    # 4x mounting flange ears matching bottom deck captive M3 nuts at (+/-40.5, +/-12.0)
    # Inward Y placement keeps BOTH rear corners (-X, +/-Y) 100% unobstructed for the KBT corner wire exit
    ears: List[m3d.Manifold] = []
    bolt_holes: List[m3d.Manifold] = []
    for bx in (-40.5, 40.5):
        for by in (-12.0, 12.0):
            x_min = min(bx - 5.5, 0.0) if bx < 0 else inner_x * 0.5
            x_max = -inner_x * 0.5 if bx < 0 else bx + 5.5
            ears.append(box_bounds(x_min, x_max, by - 5.5, by + 5.5, z_top - 4.5, z_top))
            bolt_holes.append(cyl(PRINT.m3_hole_d_mm * 0.5, 12.0, center=(bx, by, z_top - 2.2), segments=20))

    # Flush top rim at Z = -26.0 mm mates cleanly against underside of chassis_bottom_deck (located by 4x M3 bolts)
    body = union_all([outer, *ears])

    # Velcro strap slots in cradle floor + wide wrap-around open-top CORNER cutouts on BOTH rear corners (-X, +/-Y)
    # so the KBT12-52A-01 corner wire bundle exits freely whether placed label-up or label-down!
    # Continuous 7.5 mm lower structural skirt (Z in [-46.5, -39.0]) & front/side walls retain the pack securely.
    wire_cutouts = [
        # Floor Velcro strap slots
        box(4.0, 24.0, 10.0, center=(-18.0, 0.0, z_bot + 1.5)),
        box(4.0, 24.0, 10.0, center=(18.0, 0.0, z_bot + 1.5)),
        # Rear-left (-X, +Y) open-top wrap-around corner cutout (X < -18, Y > +18.5, Z > -39.0)
        box_bounds(-48.0, -18.0, 18.5, 40.0, -39.0, z_top + 6.0),
        # Rear-right (-X, -Y) open-top wrap-around corner cutout (X < -18, Y < -18.5, Z > -39.0)
        box_bounds(-48.0, -18.0, -40.0, -18.5, -39.0, z_top + 6.0),
        # Side wall weight-relief vent windows (centered in X, staying well forward of rear corner cutouts)
        box_bounds(-12.0, 18.0, -50.0, 50.0, (z_bot + z_top) * 0.5 - 4.5, (z_bot + z_top) * 0.5 + 4.5),
    ]

    return subtract_all(body, [cavity, *bolt_holes, *wire_cutouts])


def build_camera_mount_32x32() -> m3d.Manifold:
    """5. camera_mount_32x32.stl (qty 1): Top-mounted front nose bracket for 32x32mm 120 deg DFOV UVC camera (-10 deg tilt).

    Local frame origin (0, 0, 0) corresponds to chassis assembly point (80.0, 0.0, 26.0)
    (front top-deck M3 bolt centerline). Camera PCB center sits at local (+10.0, 0.0, +25.0)
    -> chassis (90.0, 0.0, 51.0), tilted +10 deg around +Y (looking 10 deg downward),
    keeping the rear JST/USB cable path 24 mm above the front standoff column at (73, 0).
    """
    # Base mounting flange sitting flat on chassis_top_deck (Z in [0.0, 4.5], X in [-8.0, +6.0], Y in [-20.5, +20.5])
    flange = rounded_rect_extrude(14.0, 41.0, 3.0, 0.0, 4.5).translate([-1.0, 0.0, 0.0])

    # Twin gusseted side arms at Y in [+17.0, +20.5] and Y in [-20.5, -17.0] (3.5 mm thick),
    # clearing Ø6.0 mm vertical M3 socket head / hex key at (0, +/-14.0) and camera PCB (|Y| <= 16.0)
    # with 0.0000 mm^3 interference while rising upward into the tilted faceplate.
    arm_profile_xz = [
        (-4.0, 0.0),
        (6.0, 0.0),
        (11.5, 4.0),
        (11.5, 8.5),
        (12.85, 28.55),
        (8.76, 29.28),
        (7.70, 23.37),
        (-4.0, 4.5),
    ]
    arm_solid = polygon_extrude(arm_profile_xz, 0.0, 3.5).rotate([90.0, 0.0, 0.0])
    arm_l = arm_solid.translate([0.0, 20.5, 0.0])
    arm_r = arm_solid.translate([0.0, -17.0, 0.0])

    # Lower front cross-brace strictly forward of X = +3.0 so (0, +/-14.0) M3 bolts stay 100% open
    cross_brace = box_bounds(3.5, 11.5, -20.5, 20.5, 4.0, 8.5)

    # Exact SO-ARM101 wrist-camera faceplate (41.0 mm wide along Y to flush-mate both arms, 38.0 mm tall,
    # 4.2 mm thick matching official SO-ARM101_camera_wrist_mount.stl: x_cam in [-1.98, +2.22],
    # 0.000000 mm^3 overlap with PCB at [-4.0, -2.0], dead-flat rear PCB seating face, zero M2 hex nuts!)
    face_plate = box(4.2, 41.0, 38.0, center=(0.12, 0.0, 0.0))

    # Exact SO-ARM101 '+' central lens-turret + horizontal mounting-ear cutout & 4x M2 (PA2.0) pilot holes
    head_cutters: List[m3d.Manifold] = [
        # Central 16.0 x 16.0 mm square cutout clearing the square lens holder turret
        box(14.0, CAMERA.lens_square_cutout_mm, CAMERA.lens_square_cutout_mm, center=(0.12, 0.0, 0.0)),
        # Horizontal 27.0 x 6.5 mm wing slot clearing the lens holder's side screw ears
        box(14.0, CAMERA.lens_ear_slot_w_mm, CAMERA.lens_ear_slot_h_mm, center=(0.12, 0.0, 0.0)),
    ]
    # 27.0 x 27.0 mm 4x self-tapping M2 (PA2.0 motor screw) pilot holes (Ø1.95 mm, zero rear nut traps)
    hp = CAMERA.mount_pitch_mm * 0.5
    pilot_r = CAMERA.m2_pilot_d_mm * 0.5
    for dy in (-hp, hp):
        for dz in (-hp, hp):
            head_cutters.append(cyl(pilot_r, 14.0, center=(0.12, dy, dz), segments=20, axis="x"))

    cam_head = subtract_all(face_plate, head_cutters)
    cam_head = cam_head.rotate([0.0, CAMERA.tilt_down_deg, 0.0]).translate([10.0, 0.0, 25.0])

    # Clear rear cable channel on support structure before mating faceplate so lower M2 nut traps retain full depth
    support_frame = subtract_all(
        union_all([flange, arm_l, arm_r, cross_brace]),
        [box_bounds(-10.0, 6.0, -16.5, 16.5, 8.5, 48.0)],
    )
    body = union_all([support_frame, cam_head])

    # Flange M3 bolt holes at (0, +/-14.0), rear-center Ø9.6 mm standoff-bolt notch at (-7.0, 0.0),
    # and wide-open rear cable corridor strictly behind the tilted faceplate
    mount_cutters = [
        cyl(PRINT.m3_hole_d_mm * 0.5, 14.0, center=(0.0, -14.0, 2.0), segments=20),
        cyl(PRINT.m3_hole_d_mm * 0.5, 14.0, center=(0.0, 14.0, 2.0), segments=20),
        # Rear-center Ø9.6 mm semicircular standoff-bolt notch clearing front standoff at chassis (73.0, 0.0)
        cyl(4.8, 20.0, center=(-7.0, 0.0, 5.0), segments=32),
        # Wide-open rear USB cable channel behind faceplate
        box_bounds(-10.0, 4.5, -16.5, 16.5, 8.5, 48.0),
    ]
    return subtract_all(body, mount_cutters)


def build_coxa_clevis_bracket() -> m3d.Manifold:
    """6. coxa_clevis_bracket.stl (qty 6): Dual-axis coxa clevis with open-top asymmetric 6x M2 femur servo cradle.

    Exact `coxa_<leg>` joint frame:
    - Coxa yaw axis (+Z) at (0, 0, 0); front 25T arm Z in [+19.60, +23.40], rear idler arm Z in [-21.45, -17.65].
    - Femur pitch axis (-Y) at (+L_COXA=46.0, 0, 0).
    - Femur servo (`r_femur_servo_local`: x_coxa = 46 - y_s, y_coxa = +z_s, z_coxa = -x_s):
      X in [33.64, 58.36], Z in [-10.11, +35.11], M2 faces at Y = +16.40 mm (+Y sticker plate, 4x M2)
      & Y = -15.60 mm (-Y wire plate, 2x lower-front M2 with unobstructed 3-pin connector bay & straight +Z drop-in).
    """
    arm_t = 3.8
    z_top_in = SERVO.horn_front_outer_z_mm            # +19.60
    z_top_out = z_top_in + arm_t                      # +23.40
    z_bot_in = SERVO.horn_rear_outer_z_mm             # -17.65
    z_bot_out = z_bot_in - arm_t                      # -21.45
    r_boss = 11.8

    # Vertical femur servo envelope in coxa frame
    clr = PRINT.fdm_clearance_mm
    fx = KINEMATICS.l_coxa_mm  # 46.0
    s_x0 = fx - SERVO.width_mm * 0.5 - clr       # 33.39
    s_x1 = fx + SERVO.width_mm * 0.5 + clr       # 58.61
    s_z0 = -SERVO.shaft_from_front_mm - clr      # -10.36
    s_z1 = SERVO.shaft_from_rear_mm + clr        # +35.36

    # Top and bottom clevis arms spanning from coxa shaft (0,0) into femur servo spine (strictly <= s_x0)
    top_arm = (
        cyl(r_boss, arm_t, center=(0.0, 0.0, (z_top_in + z_top_out) * 0.5), segments=32)
        + box_bounds(0.0, s_x0 - 0.4, -r_boss, r_boss, z_top_in, z_top_out)
    )
    bot_arm = (
        cyl(r_boss, arm_t, center=(0.0, 0.0, (z_bot_in + z_bot_out) * 0.5), segments=32)
        + box_bounds(0.0, s_x0 - 0.4, -r_boss, r_boss, z_bot_out, z_bot_in)
    )

    # Asymmetric SO-ARM101 style side mounting plates flush against exact +16.40 / -15.60 mm M2 boss faces
    # Strictly inside femur_link clevis inner faces (+18.95 / -17.45 mm = exact SO-ARM101 36.40 mm span)!
    y_pos_in = SERVO.m2_top_z_mm                 # +16.40
    y_pos_out = y_pos_in + 2.25                  # +18.65 (+0.30 mm clear inside +18.95 mm femur front arm)
    y_neg_in = SERVO.m2_bot_z_mm                 # -15.60
    y_neg_out = y_neg_in - 1.65                  # -17.25 (+0.20 mm clear inside -17.45 mm femur rear arm)

    wall = 3.8
    front_wall = 2.8
    # Structural back spine on -X side of femur servo tying coxa arms and both side plates together
    # X_min = 29.59 > 17.5 -> >12 mm clearance around coxa servo front corners across +/-45 deg yaw!
    # Open +Z top (no rear_top_tie) for zero-force straight drop-in insertion from +Z!
    spine = box_bounds(s_x0 - wall, s_x0, y_neg_out, y_pos_out, z_bot_out, s_z1)
    # Full-height front +X wall tying floor, +Y sticker plate, and -Y wire plate into a rigid U-channel
    # Max radius from femur shaft (46,0) to (61.41, 32.5) is 35.97 mm < 40.2 mm femur yoke across [-65,+75] deg!
    front_rib = box_bounds(s_x1, s_x1 + front_wall, y_neg_out, y_pos_out, s_z0 - 3.0, 32.5)
    # Bottom structural floor under femur servo connecting spine, front_rib, and both side plates
    floor = box_bounds(s_x0 - wall, s_x1 + front_wall, y_neg_out, y_pos_out, s_z0 - 3.0, s_z0)
    # Diagonal stiffening gussets tying coxa top/bottom arms to spine (strictly X >= 22.5 mm)
    gusset_top = box_bounds(22.5, s_x0 - 0.4, -11.8, 11.8, z_top_in - 3.5, z_top_in + 0.5)
    gusset_bot = box_bounds(22.5, s_x0 - 0.4, -11.8, 11.8, z_bot_in - 0.5, z_bot_in + 3.5)

    # +Y sticker side plate (holds all 4x +Y M2 holes, reinforced by front_rib) & shortened -Y wire plate (2x lower-front M2, ends at z = +10.75)
    plate_pos = box_bounds(s_x0 - wall, s_x1 + front_wall, y_pos_in, y_pos_out, s_z0 - 3.0, 32.5)
    plate_neg = box_bounds(s_x0 - wall, s_x1 + front_wall, y_neg_out, y_neg_in, s_z0 - 3.0, 10.75)

    body = union_all([top_arm, bot_arm, spine, front_rib, floor, gusset_top, gusset_bot, plate_pos, plate_neg])

    m2_r = PRINT.m2_hole_d_mm * 0.5  # 1.175 mm (Ø2.35 mm clearance)
    cutters: List[m3d.Manifold] = [
        # Coxa front 25T horn (+Z arm) & rear idler (-Z arm) — BOTH 4x M3 on Ø14.0 mm PCD
        horn_cutouts((0.0, 0.0, (z_top_in + z_top_out) * 0.5), "z", recess_side=-1.0, arm_thickness=arm_t, is_front_horn=True),
        horn_cutouts((0.0, 0.0, (z_bot_in + z_bot_out) * 0.5), "z", recess_side=+1.0, arm_thickness=arm_t, is_front_horn=False),
        # Circular spline (+Y) & rear idler (-Y) clearance cutouts (R = 10.6 mm around femur shaft (fx, 0))
        cyl(10.6, 44.0, center=(fx, 0.0, 0.0), segments=36, axis="y"),
        # +Y full-height open-top 15.00 mm sticker-boss slot (x_coxa in [38.50, 53.50], z in [-10.0, 38.0])
        box_bounds(fx - 7.50, fx + 7.50, y_pos_in - 1.0, y_pos_out + 2.0, -10.0, 38.0),
        # -Y open-top 15.00 mm rear-idler pass-through slot above shaft (clears idler boss during +Z drop-in, avoids thin bridge at z=10.75)
        box_bounds(fx - 7.50, fx + 7.50, y_neg_out - 2.0, y_neg_in + 1.0, 0.0, 14.0),
        # Weight-saving slot in lower spine below floor
        box_bounds(s_x0 - wall - 2.0, s_x0 + 2.0, -7.0, 7.0, -17.5, -14.2),
        # Subtle 45 deg top-front corner chamfer keeping R_max <= 37.3 mm clear of femur yoke at +75 deg
        box(6.0, 44.0, 6.0).rotate([0.0, 45.0, 0.0]).translate([s_x1 + 1.2, 0.0, s_z1 + 1.2]),
    ]

    # Drill 6 exact ST3215.dxf M2 holes: 4x on +Y sticker plate, 2x lower-front on -Y wire plate
    for xs, ys in SERVO.m2_top_holes_xy_mm:
        hx = fx - ys
        hz = -xs
        cutters.append(cyl(m2_r, 8.0, center=(hx, (y_pos_in + y_pos_out) * 0.5, hz), segments=18, axis="y"))
        # Shallow 0.8 mm countersink on +Y outer face so M2x5/6 pan heads stay strictly inside Y = +19.60 mm
        cutters.append(cyl(2.15, 2.0, center=(hx, y_pos_out + 0.2, hz), segments=18, axis="y"))
    for xs, ys in SERVO.m2_bot_holes_xy_mm:
        if xs > -20.0:  # 2x lower-front holes at z = +8.30 on shortened -Y wire plate
            hx = fx - ys
            hz = -xs
            cutters.append(cyl(m2_r, 8.0, center=(hx, (y_neg_in + y_neg_out) * 0.5, hz), segments=18, axis="y"))

    return subtract_all(body, cutters)


def build_femur_link() -> m3d.Manifold:
    """7. femur_link.stl (qty 6): Open-U femur link (L=78 mm) with open-front asymmetric 6x M2 tibia servo mount.

    Exact `femur_<leg>` joint frame:
    - Femur pitch axis (-Y) at (0, 0, 0): raised Ø21.0 mm flat horn-seating pads at Y = +19.25 / -17.85 mm
      (37.10 mm smooth FDM slip-fit — +0.30 mm/side over nominal 36.50 mm horns so arms slide straight onto
      the pivoting aluminum horns with zero bending even after upper-arm support droop), while the outer
      clevis arms (R > 10.5 mm) step outward to Y = +20.15 / -19.45 mm (39.60 mm clear span) so ALL 6x M2
      pan-head screws & side walls of coxa_clevis_bracket clear with >= 0.70 mm across [-65, +75] deg!
    - Open interior for X in [0, 40.2] clearing vertical femur servo (R_max=37.22 mm) & coxa clevis across [-65,+75] deg!
    - Tibia pitch axis (-Y) at (+L_FEMUR=78.0, 0, 0).
    - Tibia servo (`r_tibia_servo_local` Rx(-90): x_fem = 78 + x_s, y_fem = +z_s, z_fem = -y_s):
      X in [42.89, 88.11], Z in [-12.36, +12.36], M2 faces at Y = +16.40 mm (+Y sticker plate, 4x M2)
      & Y = -15.60 mm (-Y rear wire plate, 2x rear M2 with unobstructed 3-pin bay & straight +X slide-in).
    """
    arm_t = 3.8
    # Horn-seating pads (Ø21.0 mm, R=10.5 mm — +0.30 mm/side FDM slip-fit over 36.50 mm horns = 37.10 mm span)
    y_pos_pad_in = SERVO.horn_front_outer_z_mm + 0.30  # +19.25 (+0.30 mm slip-fit over +18.95 mm 25T horn)
    y_neg_pad_in = SERVO.horn_rear_outer_z_mm - 0.30   # -17.85 (-0.30 mm slip-fit over -17.55 mm idler horn)
    # Stepped-out inner clevis arm faces (R > 10.5 mm) clearing coxa_clevis_bracket side walls (+18.65/-17.25)
    # AND all 6x M2 pan-head screws (+19.35 / -18.75) with >= 0.70 mm air gap across full [-65, +75] deg swing!
    y_pos_clevis_in = y_pos_pad_in + 0.90              # +20.15
    y_pos_clevis_out = y_pos_clevis_in + arm_t         # +23.95
    y_neg_clevis_in = y_neg_pad_in - 1.60              # -19.45
    y_neg_clevis_out = y_neg_clevis_in - arm_t         # -23.25
    r_boss = 12.0
    r_horn_pad = 10.5  # Fully backs Ø20 mm horn (R=10.0), clears M2 pan heads (r_inner = 13.19 - 2.0 = 11.19 mm)
    arm_h = 22.0       # Z in [-11.0, +11.0]

    # Twin side clevis arms (stepped out to +20.05 / -19.35) + raised circular Ø21.0 mm horn pads (+19.05 / -17.65)
    # Outer horn-bolt counter-faces keep EXACT 3.80 mm bolt grip on BOTH pads so M3x6 horn bolts engage full 2.2 mm!
    pos_pad_out = y_pos_pad_in + arm_t                 # +22.85 (1.00 mm recessed from +23.85 outer arm face)
    neg_pad_out = y_neg_pad_in - arm_t                 # -21.45 (1.70 mm recessed from -23.15 outer arm face)
    pos_arm = (
        cyl(r_boss, arm_t, center=(0.0, (y_pos_clevis_in + y_pos_clevis_out) * 0.5, 0.0), segments=32, axis="y")
        + cyl(r_horn_pad, arm_t, center=(0.0, (y_pos_pad_in + pos_pad_out) * 0.5, 0.0), segments=32, axis="y")
        + box_bounds(0.0, 43.2, y_pos_clevis_in, y_pos_clevis_out, -arm_h * 0.5, arm_h * 0.5)
    )
    neg_arm = (
        cyl(r_boss, arm_t, center=(0.0, (y_neg_clevis_in + y_neg_clevis_out) * 0.5, 0.0), segments=32, axis="y")
        + cyl(r_horn_pad, arm_t, center=(0.0, (neg_pad_out + y_neg_pad_in) * 0.5, 0.0), segments=32, axis="y")
        + box_bounds(0.0, 43.2, y_neg_clevis_out, y_neg_clevis_in, -arm_h * 0.5, arm_h * 0.5)
    )

    # Horizontal tibia servo envelope in femur frame
    clr = PRINT.fdm_clearance_mm
    tx = KINEMATICS.l_femur_mm                    # 78.0
    ts_x0 = tx - SERVO.shaft_from_rear_mm - clr   # 42.64
    ts_x1 = tx + SERVO.shaft_from_front_mm + clr  # 88.36
    ts_z0 = -SERVO.width_mm * 0.5 - clr           # -12.61
    ts_z1 = SERVO.width_mm * 0.5 + clr            # +12.61

    # Asymmetric SO-ARM101 (Upper_arm_SO101) side mounting plates flush against +16.40 / -15.60 mm M2 boss faces
    # Strictly inside tibia_link clevis inner faces (+18.95 / -17.45 mm = exact SO-ARM101 36.40 mm span)!
    y_pos_in = SERVO.m2_top_z_mm                  # +16.40
    y_pos_out = y_pos_in + 2.25                   # +18.65 (+0.30 mm clear inside +18.95 mm tibia front arm)
    y_neg_in = SERVO.m2_bot_z_mm                  # -15.60
    y_neg_out = y_neg_in - 1.65                   # -17.25 (+0.20 mm clear inside -17.45 mm tibia rear arm)

    # Step-in yoke strictly at X >= 40.2 (+3.0 mm clear of vertical femur servo R_max=37.22 mm!)
    yoke_x0 = 40.2
    yoke_pos = box_bounds(yoke_x0, ts_x0, y_pos_in, y_pos_clevis_out, ts_z0 - 2.6, ts_z1 + 2.6)
    yoke_neg = box_bounds(yoke_x0, ts_x0, y_neg_clevis_out, y_neg_in, ts_z0 - 2.6, ts_z1 + 2.6)
    # Cross-bridge behind tibia servo tail tying +Y and -Y sides rigidly together
    rear_bridge = box_bounds(yoke_x0, ts_x0, y_neg_out, y_pos_out, ts_z0 - 2.6, ts_z1 + 2.6)
    # Top tie-rail over tibia servo (ends at X = 76.0, completely clear of tibia link across [-135, -25] deg)
    top_rail = box_bounds(yoke_x0, 76.0, y_neg_out, y_pos_out, ts_z1, ts_z1 + 2.8)
    # Short bottom tie-rail (ends at X = 47.0 -> +1.45 mm clear of tibia link bridge even at -135 deg!)
    bot_rail = box_bounds(yoke_x0, 47.0, y_neg_out, y_pos_out, ts_z0 - 2.8, ts_z0)

    # +Y sticker side plate (4x M2, reinforced upper rail + lower front lip clearing tibia at -135 deg) & shortened -Y rear wire plate (2x rear M2, ends at X = 47.80)
    plate_pos = box_bounds(yoke_x0 + 0.2, 75.5, y_pos_in, y_pos_out, ts_z0 - 0.6, ts_z1 + 1.8)
    # Lower front stiffening lip strictly inside tibia_link U-channel (R_max = 27.35 mm < 29.5 mm at -135 deg)
    plate_pos_low_lip = box_bounds(55.0, 75.5, y_pos_in, y_pos_out, ts_z0 - 2.0, ts_z0 - 0.4)
    plate_neg = box_bounds(yoke_x0 + 0.2, 47.80, y_neg_out, y_neg_in, ts_z0 - 0.6, ts_z1 + 0.6)

    body = union_all([pos_arm, neg_arm, yoke_pos, yoke_neg, rear_bridge, top_rail, bot_rail, plate_pos, plate_pos_low_lip, plate_neg])

    m2_r = PRINT.m2_hole_d_mm * 0.5  # 1.175 mm (Ø2.35 mm clearance)
    cutters: List[m3d.Manifold] = [
        # Outer flat reliefs keeping exact 3.80 mm bolt grip on BOTH raised horn pads (clears M3x6 socket heads!)
        cyl(r_horn_pad - 0.1, 4.0, center=(0.0, pos_pad_out + 2.0, 0.0), segments=32, axis="y"),
        cyl(r_horn_pad - 0.1, 4.0, center=(0.0, neg_pad_out - 2.0, 0.0), segments=32, axis="y"),
        # Femur front 25T horn (+Y pad) & rear idler (-Y pad) — BOTH 4x M3 on Ø14.0 mm PCD
        horn_cutouts((0.0, (y_pos_pad_in + pos_pad_out) * 0.5, 0.0), "y", recess_side=-1.0, arm_thickness=arm_t, is_front_horn=True),
        horn_cutouts((0.0, (neg_pad_out + y_neg_pad_in) * 0.5, 0.0), "y", recess_side=+1.0, arm_thickness=arm_t, is_front_horn=False),
        # Circular spline (+Y) & rear idler (-Y) clearance cutouts (R = 10.6 mm around tibia shaft (tx, 0))
        cyl(10.6, 44.0, center=(tx, 0.0, 0.0), segments=36, axis="y"),
        # +Y full-length open-front 15.00 mm sticker-boss slot (x_fem in [42.5, 89.0], z in [-7.50, +7.50])
        box_bounds(tx - 35.5, tx + 11.0, y_pos_in - 1.0, y_pos_out + 2.0, -7.50, 7.50),
        # Wire routing pass-through slot in rear bridge behind tibia servo tail
        box_bounds(yoke_x0 - 2.0, ts_x0 + 2.0, -8.5, 8.5, -6.5, 6.5),
        # Weight-saving truss pockets in both side arms (X in [14.5, 31.5], clear of boss & step-in yoke)
        rounded_rect_extrude(17.0, 10.0, 3.0, -28.0, 28.0).rotate([90.0, 0.0, 0.0]).translate([23.0, 0.0, 0.0]),
    ]

    # Drill 6 exact ST3215.dxf M2 holes: 4x on +Y sticker plate, 2x rear on -Y wire plate
    for xs, ys in SERVO.m2_top_holes_xy_mm:
        hx = tx + xs
        hz = -ys
        cutters.append(cyl(m2_r, 8.0, center=(hx, (y_pos_in + y_pos_out) * 0.5, hz), segments=18, axis="y"))
        # 1.0 mm countersink on +Y outer face so PA2.0/M2x6 heads sit flush inside Y = +18.95 mm tibia arm!
        cutters.append(cyl(2.15, 2.0, center=(hx, y_pos_out, hz), segments=18, axis="y"))
    for xs, ys in SERVO.m2_bot_holes_xy_mm:
        if xs < -20.0:  # 2x rear holes at x = 45.25 on shortened -Y wire plate
            hx = tx + xs
            hz = -ys
            cutters.append(cyl(m2_r, 8.0, center=(hx, (y_neg_in + y_neg_out) * 0.5, hz), segments=18, axis="y"))

    return subtract_all(body, cutters)


def build_tibia_link() -> m3d.Manifold:
    """8. tibia_link.stl (qty 6): Dual-axis tapered truss tibia link with exact 37.25 mm span & 4+4x M3 horns.

    Exact `tibia_<leg>` joint frame:
    - Tibia pitch axis (-Y) at (0, 0, 0); front 25T arm Y in [+19.60, +23.40], rear idler arm Y in [-21.45, -17.65].
    - Open interior for X in [0, 29.5] clearing tibia servo & femur bottom rail even at -135 deg!
    - Ankle mounting face at X = +94.0 mm; `foot_tip_tpu.stl` mounts at (+99.0, 0, 0) so foot tip reaches +108.0 mm.
    """
    arm_t = 3.8
    y_pos_in = SERVO.horn_front_outer_z_mm   # +19.60
    y_pos_out = y_pos_in + arm_t             # +23.40
    y_neg_in = SERVO.horn_rear_outer_z_mm    # -17.65
    y_neg_out = y_neg_in - arm_t             # -21.45
    r_boss = 11.8

    # Twin clevis arms from X = 0 to X = 32.0
    pos_arm = (
        cyl(r_boss, arm_t, center=(0.0, (y_pos_in + y_pos_out) * 0.5, 0.0), segments=32, axis="y")
        + box_bounds(0.0, 32.0, y_pos_in, y_pos_out, -10.0, 10.0)
    )
    neg_arm = (
        cyl(r_boss, arm_t, center=(0.0, (y_neg_in + y_neg_out) * 0.5, 0.0), segments=32, axis="y")
        + box_bounds(0.0, 32.0, y_neg_out, y_neg_in, -10.0, 10.0)
    )

    # Tapered outer hull from X = 29.5 (matching asymmetric Y in [-21.45, +23.40], height 20) down to ankle at X = 94.0
    sec_root = box_bounds(29.55, 32.05, y_neg_out, y_pos_out, -10.0, 10.0)
    sec_mid = box(2.5, 22.0, 16.0, center=(60.0, 0.0, 0.0))
    sec_ankle = cyl(7.4, 8.0, center=(90.0, 0.0, 0.0), segments=28, axis="x")
    strut_upper = m3d.Manifold.hull(sec_root + sec_mid)
    strut_lower = m3d.Manifold.hull(sec_mid + sec_ankle)

    body = union_all([pos_arm, neg_arm, strut_upper, strut_lower, sec_ankle])

    cutters: List[m3d.Manifold] = [
        # Tibia front 25T horn (+Y arm) & rear idler (-Y arm) — BOTH 4x M3 on Ø14.0 mm PCD
        horn_cutouts((0.0, (y_pos_in + y_pos_out) * 0.5, 0.0), "y", recess_side=-1.0, arm_thickness=arm_t, is_front_horn=True),
        horn_cutouts((0.0, (y_neg_in + y_neg_out) * 0.5, 0.0), "y", recess_side=+1.0, arm_thickness=arm_t, is_front_horn=False),
        # Open U-channel cutout ensuring clean clearance up to X = 29.5 mm
        box_bounds(-15.0, 29.5, y_neg_in, y_pos_in, -25.0, 25.0),
        # Weight-saving truss cutouts along Z through the tapered beam
        rounded_rect_extrude(16.0, 12.0, 3.0, -25.0, 25.0).translate([45.0, 0.0, 0.0]),
        rounded_rect_extrude(14.0, 7.0, 2.5, -25.0, 25.0).translate([68.0, 0.0, 0.0]),
        # Blind axial M3 heat-set brass insert pocket at ankle face (X = +94.0 mm, zero side nut slot / zero support trap):
        #   - Ø4.20 mm heat-set pocket: X = 87.5..94.0 mm (6.5 mm deep, fits M3x4/M3x5 inserts cleanly)
        #   - Ø4.70 mm x 0.4 mm entry lead-in chamfer at X = 93.6..94.0 mm for straight iron alignment
        #   - Ø3.40 mm blind bolt-tip clearance bore: X = 82.0..88.0 mm (12.0 mm total depth, 7.0 mm solid wall before X=75 truss)
        cyl(PRINT.m3_heatset_hole_d_mm * 0.5, 7.0, center=(91.0, 0.0, 0.0), segments=24, axis="x"),
        cyl(PRINT.m3_heatset_hole_d_mm * 0.5 + 0.25, 0.8, center=(94.0, 0.0, 0.0), segments=24, axis="x"),
        cyl(PRINT.m3_hole_d_mm * 0.5, 6.5, center=(85.0, 0.0, 0.0), segments=20, axis="x"),
    ]
    return subtract_all(body, cutters)


def _ray_sample_convex_poly(poly: np.ndarray, n: int = 180) -> np.ndarray:
    """Sample a closed 2D convex polygon containing the origin at ``n`` uniform angles."""
    poly = np.asarray(poly, dtype=np.float64)
    p0 = poly
    p1 = np.roll(poly, -1, axis=0)
    edge = p1 - p0

    thetas = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    dirs = np.stack([np.cos(thetas), np.sin(thetas)], axis=1)

    pts = np.empty((n, 2), dtype=np.float64)
    for i, d in enumerate(dirs):
        denom = d[0] * edge[:, 1] - d[1] * edge[:, 0]
        valid = np.abs(denom) > 1e-12
        t = (p0[valid, 0] * edge[valid, 1] - p0[valid, 1] * edge[valid, 0]) / denom[valid]
        u = (p0[valid, 0] * d[1] - p0[valid, 1] * d[0]) / denom[valid]
        hit = (t > 0.0) & (u >= -1e-9) & (u <= 1.0 + 1e-9)
        if not np.any(hit):
            raise RuntimeError(f"Ray at angle {thetas[i]:.3f} rad missed convex polygon")
        t_hit = float(np.min(t[hit]))
        pts[i] = t_hit * d
    return pts


def _build_ring_loft(stations: Sequence[Tuple[float, np.ndarray]]) -> m3d.Manifold:
    """Build a watertight closed manifold lofted through ordered ``(z, ring_xy)`` stations."""
    m = len(stations)
    n = stations[0][1].shape[0]
    verts = np.zeros((m * n + 2, 3), dtype=np.float64)
    for j, (z, ring) in enumerate(stations):
        verts[j * n : (j + 1) * n, 0:2] = ring
        verts[j * n : (j + 1) * n, 2] = z

    bot_center_idx = m * n
    top_center_idx = m * n + 1
    verts[bot_center_idx] = [0.0, 0.0, stations[0][0]]
    verts[top_center_idx] = [0.0, 0.0, stations[-1][0]]

    faces: List[List[int]] = []
    for j in range(m - 1):
        b0 = j * n
        b1 = (j + 1) * n
        for k in range(n):
            kn = (k + 1) % n
            v00, v01 = b0 + k, b0 + kn
            v10, v11 = b1 + k, b1 + kn
            faces.append([v00, v01, v11])
            faces.append([v00, v11, v10])

    for k in range(n):
        kn = (k + 1) % n
        faces.append([bot_center_idx, kn, k])

    top_base = (m - 1) * n
    for k in range(n):
        kn = (k + 1) % n
        faces.append([top_center_idx, top_base + k, top_base + kn])

    return m3d.Manifold(
        m3d.Mesh(
            vert_properties=np.asarray(verts, dtype=np.float32),
            tri_verts=np.asarray(faces, dtype=np.uint32),
        )
    )


def build_foot_boot_tpu() -> m3d.Manifold:
    """9. foot_boot_tpu_x6.stl (qty 6): Support-free conformal 95A TPU slip-on foot boot.

    Conforms to the distal tibia tip (X = 80..94 mm, +0.35 mm radial clearance, 45 deg lead-in)
    and extends reach by +10.0 mm to X = 104.0 mm with a recessed axial M3 counterbore.
    Exported upright in print orientation (flat traction pad on Z = 0, open cuff at Z = +24 mm).
    """
    n_seg = 180
    x_cuff_mouth = 80.0
    x_leadin_end = 81.1
    x_tibia_tip = 94.0
    x_socket_floor = 94.05
    x_bevel_lower = 99.5
    x_floor_pad = 104.0
    radial_clr = 0.35
    leadin_bevel = 1.10
    cuff_wall = 2.80
    r_equator = 12.4
    r_lower_bevel = 10.6
    r_floor_pad = 6.8
    r_m3_thru = 1.7
    r_m3_cbore = 3.4
    x_cbore_start = 97.5
    x_cone_top = x_cbore_start - (r_m3_cbore - r_m3_thru)

    def _offset_cs(cs: m3d.CrossSection, delta: float) -> m3d.CrossSection:
        return cs.offset(delta, m3d.JoinType.Round, circular_segments=96)

    def _sample_cs(cs: m3d.CrossSection) -> np.ndarray:
        polys = cs.to_polygons()
        poly = max(
            polys,
            key=lambda p: abs(float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)))),
        )
        return _ray_sample_convex_poly(poly, n_seg)

    def _circle_ring(radius: float) -> np.ndarray:
        thetas = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
        return np.column_stack([radius * np.cos(thetas), radius * np.sin(thetas)])

    tibia_m = build_tibia_link()
    rot_m = tibia_m.rotate([0.0, -90.0, 0.0])

    cs_80 = rot_m.slice(x_cuff_mouth).hull()
    cs_81_1 = rot_m.slice(x_leadin_end).hull()
    cs_86 = rot_m.slice(86.0).hull()
    cs_90 = rot_m.slice(90.0).hull()
    cs_93_8 = rot_m.slice(93.8).hull()

    ring_outer_80 = _sample_cs(_offset_cs(cs_80, radial_clr + cuff_wall))
    ring_outer_94 = _circle_ring(r_equator)
    outer_stations = [
        (x_cuff_mouth + frac * (x_tibia_tip - x_cuff_mouth), (1.0 - frac) * ring_outer_80 + frac * ring_outer_94)
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0)
    ] + [
        (x_bevel_lower, _circle_ring(r_lower_bevel)),
        (x_floor_pad, _circle_ring(r_floor_pad)),
    ]
    outer_rot = _build_ring_loft(outer_stations)

    inner_stations = [
        (79.3, _sample_cs(_offset_cs(cs_80, radial_clr + leadin_bevel + 0.70))),
        (x_cuff_mouth, _sample_cs(_offset_cs(cs_80, radial_clr + leadin_bevel))),
        (x_leadin_end, _sample_cs(_offset_cs(cs_81_1, radial_clr))),
        (86.0, _sample_cs(_offset_cs(cs_86, radial_clr))),
        (90.0, _sample_cs(_offset_cs(cs_90, radial_clr))),
        (93.8, _sample_cs(_offset_cs(cs_93_8, radial_clr))),
        (x_socket_floor, _sample_cs(_offset_cs(cs_93_8, radial_clr))),
    ]
    inner_rot = _build_ring_loft(inner_stations)

    bore_thru = m3d.Manifold.cylinder(
        height=6.0, radius_low=r_m3_thru, radius_high=r_m3_thru, circular_segments=96
    ).translate([0.0, 0.0, 92.0])
    bore_cone = m3d.Manifold.cylinder(
        height=x_cbore_start - x_cone_top,
        radius_low=r_m3_thru,
        radius_high=r_m3_cbore,
        circular_segments=96,
    ).translate([0.0, 0.0, x_cone_top])
    bore_cbore = m3d.Manifold.cylinder(
        height=7.5, radius_low=r_m3_cbore, radius_high=r_m3_cbore, circular_segments=96
    ).translate([0.0, 0.0, x_cbore_start])

    boot_rot = outer_rot - inner_rot - bore_thru - bore_cone - bore_cbore
    boot_tibia = boot_rot.rotate([0.0, 90.0, 0.0])
    # Export upright for support-free printing: flat traction pad on Z = 0, cuff mouth at Z = +24.0 mm
    return boot_tibia.rotate([0.0, 90.0, 0.0]).translate([0.0, 0.0, x_floor_pad])


# ---------------------------------------------------------------------------
# 8 Hardware Visual Reference STL Builders (dist/hardware_stl/)
# ---------------------------------------------------------------------------


def build_hw_sts3215_servo() -> m3d.Manifold:
    """Visual Feetech STS3215 (1:345) servo body matching true asymmetric 29/32/35 mm ST3215.dxf geometry."""
    x0 = -SERVO.shaft_from_rear_mm   # -35.11
    x1 = SERVO.shaft_from_front_mm   # +10.11
    hy = SERVO.width_mm * 0.5        # 12.36

    # Mid-body (29.00 mm): X in [-35.11, +10.11], Y in [-12.36, +12.36], Z in [-14.10, +14.90]
    mid_body = box_bounds(x0, x1, -hy, hy, -14.10, 14.90)
    # Top (+Z) M2 boss step: X in [-35.11, -5.69], Y in [-12.36, +12.36], Z in [+14.90, +16.40]
    top_m2_step = box_bounds(x0, -5.69, -hy, hy, 14.80, SERVO.m2_top_z_mm)
    # Top (+Z) raised sticker boss (14.00 mm wide): X in [-34.09, -9.16], Y in [-7.00, +7.00], Z in [+16.40, +17.50]
    sticker_boss = box_bounds(
        SERVO.sticker_boss_x_range_mm[0],
        SERVO.sticker_boss_x_range_mm[1],
        -SERVO.sticker_boss_half_y_mm,
        SERVO.sticker_boss_half_y_mm,
        SERVO.m2_top_z_mm - 0.10,
        SERVO.sticker_boss_z_mm,
    )
    # Bottom (-Z) M2 boss step: X in [-35.11, -5.69], Y in [-12.36, +12.36], Z in [-15.60, -14.10]
    bot_m2_step = box_bounds(x0, -5.69, -hy, hy, SERVO.m2_bot_z_mm, -14.00)
    # Bottom (-Z) raised wire-side rear block (18.48 mm wide): X in [-29.71, -17.60], Y in [-9.24, +9.24], Z in [-17.50, -15.60]
    wire_block = box_bounds(
        SERVO.wire_block_x_range_mm[0],
        SERVO.wire_block_x_range_mm[1],
        -SERVO.wire_block_half_y_mm,
        SERVO.wire_block_half_y_mm,
        SERVO.wire_block_z_mm,
        SERVO.m2_bot_z_mm + 0.10,
    )
    # Front 25T spline + bearing collar (+Z) and coaxial Ø6.05 mm rear idler boss (-Z) matching 2D_Dimension.pdf
    front_collar = cyl(4.5, 2.2, center=(0.0, 0.0, 15.80), segments=28)
    spline = cyl(SERVO.spline_od_mm * 0.5, 4.4, center=(0.0, 0.0, 16.90), segments=25)
    idler_boss = cyl(3.025, 1.6, center=(0.0, 0.0, -14.70), segments=24)
    solid = union_all([mid_body, top_m2_step, sticker_boss, bot_m2_step, wire_block, front_collar, spline, idler_boss])

    # Recessed twin 3-pin TTL bus socket cavity (5264/2.54) on -Z wire side: X in [-17.33, -10.95], Y in [-9.50, +9.50], Z in [-16.0, -12.0]
    cutters: List[m3d.Manifold] = [
        box_bounds(
            SERVO.bus_socket_x_range_mm[0],
            SERVO.bus_socket_x_range_mm[1],
            SERVO.bus_socket_y_range_mm[0],
            SERVO.bus_socket_y_range_mm[1],
            -16.0,
            -12.0,
        ),
    ]
    # Subtle M2 pilot holes on +16.40 and -15.60 mounting boss faces
    for mx, my in SERVO.m2_top_holes_xy_mm:
        cutters.append(cyl(0.95, 3.0, center=(mx, my, SERVO.m2_top_z_mm - 1.0), segments=14))
    for mx, my in SERVO.m2_bot_holes_xy_mm:
        cutters.append(cyl(0.95, 3.0, center=(mx, my, SERVO.m2_bot_z_mm + 1.0), segments=14))
    return subtract_all(solid, cutters)


def build_hw_sts3215_horn() -> m3d.Manifold:
    """Visual Ø19.95 x 2.5 mm aluminum disc horn with 4x M3 threaded holes on Ø14.0 mm PCD (axis along +Z)."""
    disc = cyl(19.95 * 0.5, SERVO.horn_thickness_mm, center=(0.0, 0.0, 0.0), segments=32)
    # Spline hub sits toward servo (-Z side) so outer clevis seating face is cleanly flat at +1.25 mm
    hub = cyl(4.5, SERVO.horn_thickness_mm + 0.6, center=(0.0, 0.0, -0.3), segments=24)
    cutters = [cyl(1.6, 8.0, center=(0.0, 0.0, 0.0), segments=16)]
    for k in range(4):
        ang = math.radians(45.0 + 90.0 * k)
        cutters.append(
            cyl(1.5, 8.0, center=(SERVO.horn_pcd_mm * 0.5 * math.cos(ang), SERVO.horn_pcd_mm * 0.5 * math.sin(ang), 0.0), segments=16)
        )
    return subtract_all(disc + hub, cutters)


def build_hw_rpi5() -> m3d.Manifold:
    """Visual bare Raspberry Pi 5 (85 x 56 x 16 mm, no active cooler), centered at origin.

    Local frame: +X = Ethernet/USB end, -X = microSD/PCIe/power button end, +Y = 40-pin GPIO header edge.
    PCB sits at Z = -8.0..-6.4 mm (1.6 mm thick); stacked USB-A ports rise to Z = +8.0 mm.
    """
    pcb = rounded_rect_extrude(RPI5.length_mm, RPI5.width_mm, 3.0, -8.0, -6.4)
    # +X I/O edge: Pi 5 layout has RJ45 Ethernet on -Y, dual-stacked USB 3.0 center, dual-stacked USB 2.0 on +Y
    eth = box_bounds(23.0, 44.0, -25.5, -10.0, -6.8, 7.1)
    usb3 = box_bounds(26.0, 44.0, -6.5, 6.5, -6.8, 8.0)
    usb2 = box_bounds(26.0, 44.0, 11.5, 24.5, -6.8, 8.0)
    # 40-pin GPIO header along +Y edge
    gpio = box_bounds(-35.5, 15.5, 21.9, 27.1, -6.8, 2.1)
    # -Y edge: USB-C 5V/5A power port at x=-31.3, y=-28.0 + dual micro-HDMI + MIPI DSI/CSI connectors
    usb_c = box_bounds(-35.8, -26.8, -28.0, -21.0, -6.8, -3.0)
    hdmi0 = box_bounds(-20.0, -13.4, -28.0, -21.5, -6.8, -3.3)
    hdmi1 = box_bounds(-6.5, 0.1, -28.0, -21.5, -6.8, -3.3)
    mipi = box_bounds(5.5, 13.5, -23.0, -8.0, -6.8, -1.0)
    # -X edge: tactile power button at x=-42.0, y=-21.0, PCIe FFC connector, and microSD card slot
    pwr_btn = box_bounds(-42.5, -39.5, -22.8, -19.2, -6.8, -3.7)
    pcie_ffc = box_bounds(-41.0, -35.0, -12.5, 3.5, -6.8, -2.1)
    sd_slot = box_bounds(-43.0, -33.0, -6.0, 6.0, -8.0, -6.6)
    # Bare surface-mount silicon packages (BCM2712 SoC, RP1 southbridge, LPDDR4X RAM, Wi-Fi/BT shield)
    soc_ic = box_bounds(-20.0, -4.0, -9.0, 7.0, -6.8, -4.6)
    rp1_ic = box_bounds(3.0, 15.0, -10.0, 2.0, -6.8, -5.0)
    ram_ic = box_bounds(-17.0, -5.0, 9.0, 17.5, -6.8, -5.1)
    wifi_shield = box_bounds(-37.0, -24.5, 4.0, 16.5, -6.8, -4.3)

    return union_all([
        pcb,
        eth,
        usb3,
        usb2,
        gpio,
        usb_c,
        hdmi0,
        hdmi1,
        mipi,
        pwr_btn,
        pcie_ffc,
        sd_slot,
        soc_ic,
        rp1_ic,
        ram_ic,
        wifi_shield,
    ])


def build_hw_waveshare_adapter() -> m3d.Manifold:
    """Visual Waveshare Bus Servo Adapter (A) (42 x 33 x 14 mm), centered at origin."""
    pcb = box(WAVESHARE.length_mm, WAVESHARE.width_mm, 1.8, center=(0.0, 0.0, -6.1))
    dc_jack = box(14.0, 9.0, 11.0, center=(-13.0, -10.5, 0.3))
    screw_term = box(8.5, 10.5, 10.0, center=(-15.0, 8.0, -0.2))
    usb_c = box(7.5, 9.0, 3.4, center=(17.5, 0.0, -3.5))
    port1 = box(8.5, 6.0, 8.0, center=(10.0, 11.5, -1.2))
    port2 = box(8.5, 6.0, 8.0, center=(10.0, -11.5, -1.2))
    ic = box(7.0, 7.0, 2.0, center=(0.0, 0.0, -4.2))
    return union_all([pcb, dc_jack, screw_term, usb_c, port1, port2, ic])


def build_hw_kbt_battery() -> m3d.Manifold:
    """Visual KBT 12V 5200mAh Li-ion battery pack (70 x 55 x 38 mm), centered at origin."""
    pack = rounded_rect_extrude(BATTERY.length_mm, BATTERY.width_mm, 5.0, -BATTERY.height_mm * 0.5, BATTERY.height_mm * 0.5)
    grommet = cyl(4.0, 4.0, center=(-25.0, 0.0, BATTERY.height_mm * 0.5 + 1.5), segments=18)
    return pack + grommet


def build_hw_buck_converter() -> m3d.Manifold:
    """Visual KLUNOXJ 12V->5V potted buck converter (46 x 32 x 18 mm + 56.0 mm pitch mounting ears), centered at origin."""
    body = rounded_rect_extrude(BUCK.length_mm, BUCK.width_mm, 2.5, -BUCK.height_mm * 0.5, BUCK.height_mm * 0.5)
    # Short-side (+/-X) mounting flange ears: exact 56.0 mm (+/-28.0 mm) hole pitch, ear span +/-31.0 mm, flush at Z = -H/2
    ear_h = 3.2
    ear_z0 = -BUCK.height_mm * 0.5
    ear_z = ear_z0 + ear_h * 0.5
    hole_x = BUCK.mount_pitch_mm * 0.5  # 28.0 mm
    ear_l = box_bounds(-31.0, -BUCK.length_mm * 0.5 + 1.0, -7.0, 7.0, ear_z0, ear_z0 + ear_h) - cyl(
        1.8, ear_h + 2.0, center=(-hole_x, 0.0, ear_z), segments=18
    )
    ear_r = box_bounds(BUCK.length_mm * 0.5 - 1.0, 31.0, -7.0, 7.0, ear_z0, ear_z0 + ear_h) - cyl(
        1.8, ear_h + 2.0, center=(hole_x, 0.0, ear_z), segments=18
    )
    boot_in = cyl(3.0, 4.0, center=(-BUCK.length_mm * 0.5 - 1.5, 5.5, 0.0), segments=16, axis="x")
    boot_out = cyl(3.0, 4.0, center=(BUCK.length_mm * 0.5 + 1.5, -5.5, 0.0), segments=16, axis="x")
    return union_all([body, ear_l, ear_r, boot_in, boot_out])


def build_hw_wago_221() -> m3d.Manifold:
    """Visual WAGO 221-413 3-port lever connector (19 x 19 x 8.5 mm), centered at origin."""
    housing = box(WAGO.length_mm, WAGO.width_mm, 6.0, center=(0.0, 0.0, -1.25))
    levers = [box(10.0, 4.2, 2.5, center=(-1.5, ly, 3.0)) for ly in (-5.6, 0.0, 5.6)]
    return union_all([housing, *levers])


def build_hw_uvc_camera() -> m3d.Manifold:
    """Visual 720P 120 deg DFOV 32x32mm USB UVC camera module (SO-ARM101 style turret + side ears), lens along +X."""
    pcb = box(2.0, CAMERA.board_width_mm, CAMERA.board_height_mm, center=(-3.0, 0.0, 0.0))
    holder = box(7.0, 15.0, 15.0, center=(1.5, 0.0, 0.0))
    ears = box(4.0, 24.0, 5.2, center=(0.0, 0.0, 0.0))
    barrel = cyl(7.0, 12.0, center=(10.0, 0.0, 0.0), segments=28, axis="x")
    lens_rim = cyl(7.6, 3.0, center=(16.5, 0.0, 0.0), segments=28, axis="x")
    jst_port = box(4.5, 9.0, 5.0, center=(-6.2, 0.0, -9.0))
    return union_all([pcb, holder, ears, barrel, lens_rim, jst_port])


# ---------------------------------------------------------------------------
# Metadata & Exact Assembled 3D Transforms
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrintablePartDef:
    part_id: str
    name: str
    qty: int
    builder: Any
    density_g_cm3: float
    material: str
    infill_pct: int
    print_orientation: str
    supports: str
    color_hex: str
    notes: str


PRINTABLE_PART_DEFS: Tuple[PrintablePartDef, ...] = (
    PrintablePartDef(
        "chassis_bottom_deck",
        "Chassis Bottom Deck",
        1,
        build_chassis_bottom_deck,
        PRINT.petg_effective_density_g_cm3,
        "PETG (or PLA+)",
        40,
        "Flat bottom-down on build plate",
        "Organic / Tree (nut pockets & bores)",
        "#2d3748",
        "Hexagonal lower deck with 6 exact asymmetric ST3215.dxf wire-side (-Z) M2-bolted coxa seats, 19.3 mm rear-block pockets, 20.4 mm twin 3-pin bus windows, central KBT battery aperture, and captive M3 nut traps.",
    ),
    PrintablePartDef(
        "chassis_top_deck",
        "Chassis Top Deck",
        1,
        build_chassis_top_deck,
        PRINT.petg_effective_density_g_cm3,
        "PETG (or PLA+)",
        40,
        "Flat top-up on build plate",
        "Organic / Tree (underside seats)",
        "#334155",
        "Upper serviceable top-down electronics deck with 24x unobstructed recessed M2 coxa screw holes, 15.0 mm sticker-boss pockets (+Z), front Pi 5 4x M2.5 blind heat-set bosses, rear-left Waveshare 4x SO-ARM101 Ø5.00 mm blind teardrop press-in sockets, rear-mid KLUNOXJ buck coplanar +2 mm bed with 2x M3 blind heat-set bosses, and twin rear WAGO 221-413 snap-in side-retention cradles (100% open top levers, zero zip ties on electronics).",
    ),
    PrintablePartDef(
        "chassis_standoff_column",
        "Chassis Standoff Column",
        6,
        build_chassis_standoff_column,
        PRINT.petg_effective_density_g_cm3,
        "PETG (or PLA+)",
        40,
        "Upright on flange end",
        "Organic / Tree (top flange lip)",
        "#64748b",
        "40 mm octagonal load-bearing column spacing bottom and top decks with M3 through-bolt.",
    ),
    PrintablePartDef(
        "battery_cradle_hatch",
        "Battery Cradle Hatch",
        1,
        build_battery_cradle_hatch,
        PRINT.petg_effective_density_g_cm3,
        "PETG (or PLA+)",
        40,
        "Flat base down on build plate",
        "Organic / Tree (mounting ears & slots)",
        "#1e293b",
        "Underside cradle securing KBT 12V 5200mAh Li-ion pack at lowest CG with 4x M3 bolts and Velcro slots.",
    ),
    PrintablePartDef(
        "camera_mount_32x32",
        "Front 32x32mm USB Camera Mount",
        1,
        build_camera_mount_32x32,
        PRINT.petg_effective_density_g_cm3,
        "PETG (or PLA+)",
        40,
        "Mounting flange down on build plate",
        "Organic / Tree (tilted bezel & brace)",
        "#0f766e",
        "Top-mounted front nose bracket on (80, +/-14) M3 holes with exact SO-ARM101 wrist-camera faceplate (16x16 mm lens turret + 27x6.5 mm ear wing cutout, 4x Ø1.95 mm self-tapping PA2.0/M2 motor-screw pilot holes at 27x27 mm pitch, zero M2 nuts) tilted -10 deg at Z=+51 mm with wide-open rear USB path clearing front standoff.",
    ),
    PrintablePartDef(
        "coxa_clevis_bracket",
        "Coxa Dual-Axis Clevis Bracket",
        6,
        build_coxa_clevis_bracket,
        PRINT.petg_effective_density_g_cm3,
        "PETG (or PLA+)",
        40,
        "Flat spine or side down (strong grain)",
        "Organic / Tree (dual clevis & side plates)",
        "#0284c7",
        "Double-shear 37.25 mm clevis (4+4x M3 horn bolts) with open-top drop-in asymmetric SO-101 6x M2 cradle (4x +Y sticker slot + 2x -Y lower-front wire side) for vertical femur STS3215 servo.",
    ),
    PrintablePartDef(
        "femur_link",
        "Femur Link (78 mm)",
        6,
        build_femur_link,
        PRINT.petg_effective_density_g_cm3,
        "PETG (or PLA+)",
        40,
        "Side arm flat on build plate",
        "Organic / Tree (upper clevis & side plates)",
        "#38bdf8",
        "Open-U dual-axis femur link (L=78mm, 4+4x M3 horns) clearing 35.11 mm femur servo tail with open-front slide-in asymmetric SO-101 6x M2 tibia servo mount (4x +Y sticker slot + 2x -Y rear wire side).",
    ),
    PrintablePartDef(
        "tibia_link",
        "Tibia Link (94 mm reach)",
        6,
        build_tibia_link,
        PRINT.petg_effective_density_g_cm3,
        "PETG (or PLA+)",
        40,
        "Flat side down on build plate",
        "Organic / Tree (upper clevis & taper)",
        "#0ea5e9",
        "Tapered truss dual-axis 37.25 mm tibia link (4+4x M3 horn bolts) terminating in a Ø14.8 mm ankle tip with a blind axial M3 heat-set insert pocket (zero side nut slot / zero support traps).",
    ),
    PrintablePartDef(
        "foot_boot_tpu",
        "95A TPU Slip-On Foot Boot (+10 mm)",
        6,
        build_foot_boot_tpu,
        0.95,
        "95A TPU",
        20,
        "Flat traction pad down on build plate (Z = 0)",
        "None (100% support-free, all overhangs <= 45 deg)",
        "#1e293b",
        "Conformal wrap-around 95A TPU slip-on foot boot (+0.35 mm slip-fit, +10.0 mm reach to 104 mm total tibia) with recessed M3 counterbore retaining into the tibia ankle M3 heat-set insert.",
    ),
)

HARDWARE_PART_DEFS: Tuple[Tuple[str, str, Any, float, str], ...] = (
    ("sts3215_servo", "Feetech STS3215 (1:345) Servo", build_hw_sts3215_servo, SERVO.mass_g, "#18181b"),
    ("sts3215_horn", "STS3215 Ø20mm Aluminum Disc Horn", build_hw_sts3215_horn, 4.5, "#cbd5e1"),
    ("rpi5", "Raspberry Pi 5", build_hw_rpi5, RPI5.mass_g, "#15803d"),
    ("waveshare_adapter", "Waveshare Bus Servo Adapter (A)", build_hw_waveshare_adapter, WAVESHARE.mass_g, "#1d4ed8"),
    ("kbt_battery", "KBT 12V 5200mAh Li-ion Battery", build_hw_kbt_battery, BATTERY.mass_g, "#2563eb"),
    ("buck_converter", "12V->5V Potted Buck Converter", build_hw_buck_converter, BUCK.mass_g, "#111827"),
    ("wago_221", "WAGO 221-413 Lever Connector", build_hw_wago_221, WAGO.unit_mass_g, "#ea580c"),
    ("uvc_camera_32x32", "720P 120 deg DFOV 32x32mm USB Camera", build_hw_uvc_camera, CAMERA.mass_g, "#0f172a"),
)


def _rot_to_fields(rot: Rotation) -> Dict[str, Any]:
    """Return consistent Euler XYZ extrinsic (RPY deg), wxyz quat, and xyzw quat."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        rpy_deg = [round(float(x), 4) for x in rot.as_euler("xyz", degrees=True)]
    qx, qy, qz, qw = [float(x) for x in rot.as_quat()]  # scipy returns xyzw
    return {
        "rotation_rpy_deg": rpy_deg,
        "quaternion_wxyz": [round(qw, 6), round(qx, 6), round(qy, 6), round(qz, 6)],
        "quaternion_xyzw": [round(qx, 6), round(qy, 6), round(qz, 6), round(qw, 6)],
    }


def _compute_mesh_properties(tm: trimesh.Trimesh, density_g_cm3: float) -> Dict[str, Any]:
    """Compute exact bounding box, volume (cm^3), mass (g), CoM (mm), and 3x3 inertia (kg*m^2)."""
    vol_mm3 = float(tm.volume)
    vol_cm3 = vol_mm3 * 1e-3
    mass_g = vol_cm3 * density_g_cm3
    # trimesh.moment_inertia uses density=1.0 in mesh units (mm^5).
    # Scale to kg*m^2: density_kg_m3 = density_g_cm3 * 1000; mm^5 -> m^5 is 1e-15.
    # So I_kg_m2 = I_mm5 * (density_g_cm3 * 1000) * 1e-15 = I_mm5 * density_g_cm3 * 1e-12
    tm_copy = tm.copy()
    tm_copy.density = 1.0
    inertia_mm5 = np.asarray(tm_copy.moment_inertia, dtype=np.float64)
    inertia_kg_m2 = inertia_mm5 * density_g_cm3 * 1e-12
    com_mm = np.asarray(tm_copy.center_mass, dtype=np.float64)
    bbox_min = np.asarray(tm.bounds[0], dtype=np.float64)
    bbox_max = np.asarray(tm.bounds[1], dtype=np.float64)
    extents = bbox_max - bbox_min
    return {
        "bbox_min_mm": [round(float(v), 3) for v in bbox_min],
        "bbox_max_mm": [round(float(v), 3) for v in bbox_max],
        "extents_mm": [round(float(v), 3) for v in extents],
        "volume_cm3": round(vol_cm3, 4),
        "mass_g": round(mass_g, 3),
        "com_mm": [round(float(v), 3) for v in com_mm],
        "inertia_kg_m2": [[float(f"{val:.6e}") for val in row] for row in inertia_kg_m2],
        "watertight": bool(tm.is_watertight),
        "num_triangles": int(len(tm.faces)),
    }


def _build_assembly_steps() -> List[Dict[str, Any]]:
    """Canonical 12-step real-world assembly sequence shared with the Three.js viewer."""
    return [
        {
            "step": 1,
            "title": "Pre-Assembly Prep & Servo Centering",
            "subtitle": "Flash STS3215 IDs 1-18 via Waveshare adapter, center to 2048 (0 deg), set 60% torque cap before attaching horns.",
            "camera_preset": "iso",
        },
        {
            "step": 2,
            "title": "Battery Bay & 12V Power Harness",
            "subtitle": "Bolt battery_cradle_hatch beneath chassis_bottom_deck with captive M3 nuts and secure KBT 12V 5200mAh Li-ion pack.",
            "camera_preset": "underside",
        },
        {
            "step": 3,
            "title": "Coxa Servos in Bottom Deck",
            "subtitle": "Bolt all 6 coxa STS3215 servos (IDs 1, 4, 7, 10, 13, 16) wire-side (-Z) down onto bottom deck seats (19.3 mm rear-block pocket + 20.4 mm twin 3-pin window) with 4x M2x6/8 factory body screws each (24 total, recessed below underside).",
            "camera_preset": "top",
        },
        {
            "step": 4,
            "title": "Chassis Standoffs & Bare Top Deck",
            "subtitle": "Feed KBT 12V leads up through rear battery bay (-64, 0), install 6x chassis_standoff_column pillars, bolt bare chassis_top_deck with 6x M3x50 + washers, and drive all 24x top M2x6/8 coxa screws straight down before mounting electronics.",
            "camera_preset": "iso",
        },
        {
            "step": 5,
            "title": "Top-Down Electronics: Pi 5, Waveshare, Buck & WAGOs",
            "subtitle": "From the TOP only: heat-set 4x M2.5 (Pi 5) + 2x M3 (Buck) blind inserts, press 4x Waveshare brass standoffs into SO-ARM101 teardrops, click 2x WAGO 221-413 into rear snap-clips, bolt Buck/Waveshare/Pi 5, and route short ~39 mm USB-C power cable (unplugged until Step 12!).",
            "camera_preset": "electronics",
        },
        {
            "step": 6,
            "title": "Front 32x32mm 120 deg USB Camera Mount",
            "subtitle": "Mount 720P UVC camera into top-mounted camera_mount_32x32 (4x M2x8 + captive nuts) at -10 deg tilt, bolt onto front top deck (80, +/-14), and route rear USB cable freely above front standoff.",
            "camera_preset": "front",
        },
        {
            "step": 7,
            "title": "Coxa Clevis Sub-Assemblies (x6)",
            "subtitle": "Drop 6x femur STS3215 servos (IDs 2, 5, 8, 11, 14, 17) straight down from the open +Z top into coxa_clevis_bracket (sticker side +Y, wire side open -Y) and bolt with 6x M2x6 factory body screws each (4x +Y sticker + 2x -Y lower-front; 36 total).",
            "camera_preset": "leg",
        },
        {
            "step": 8,
            "title": "Couple Coxas to Chassis",
            "subtitle": "Bolt each coxa clevis onto its coxa servo front 25T aluminum horn (4x M3x6) and coaxial rear idler horn (4x M3x6) — zero nuts needed on threaded aluminum horns.",
            "camera_preset": "leg",
        },
        {
            "step": 9,
            "title": "Femur Link Sub-Assemblies (x6)",
            "subtitle": "Slide tibia STS3215 servos (IDs 3, 6, 9, 12, 15, 18) straight in from the open +X front into femur_link (L=78 mm, sticker side +Y, wire side open -Y), bolt with 6x M2x6 each (4x +Y + 2x -Y rear; 36 total), and couple to femur front + rear horns (4+4x M3x6).",
            "camera_preset": "leg",
        },
        {
            "step": 10,
            "title": "Tibia Links & 95A TPU Foot Boots (x6)",
            "subtitle": "Press 6x M3x5 heat-set inserts into tibia ankle tips, slip on the 6x support-free 95A TPU foot boots (M3x10/12 SHCS), and couple each tibia_link to its tibia front + rear aluminum horns (4+4x M3x6).",
            "camera_preset": "iso",
        },
        {
            "step": 11,
            "title": "Daisy-Chain Bus Wiring & Zip Ties",
            "subtitle": "Route Port 1 (FL 1-3 -> ML 4-6 -> RL 7-9) and Port 2 (FR 10-12 -> MR 13-15 -> RR 16-18) neatly along the leg struts using small zip ties with gentle joint service loops.",
            "camera_preset": "iso",
        },
        {
            "step": 12,
            "title": "Bench Power-Up & Safety Smoke Test",
            "subtitle": "Verify 5.0-5.15V on the 12V->5V buck USB-C output with a multimeter BEFORE plugging into Pi 5; set usb_max_current_enable=1 & POWER_OFF_ON_HALT=1, ping IDs 1-18, and run stand test.",
            "camera_preset": "iso",
        },
    ]


def _build_assembly_instances(
    printable_meta: Dict[str, Dict[str, Any]],
    hardware_meta: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Build exact 3D assembled instances across Steps 1..12 in neutral standing pose."""
    instances: List[Dict[str, Any]] = []

    def add_inst(
        instance_id: str,
        part_id: str,
        label: str,
        category: str,
        step: int,
        pos_mm: Sequence[float],
        rot: Rotation,
        explode_dir_mm: Sequence[float],
        fasteners: str,
        color_hex: Optional[str] = None,
        leg: Optional[str] = None,
        servo_id: Optional[int] = None,
    ) -> None:
        meta = printable_meta[part_id] if category == "printed" else hardware_meta[part_id]
        entry: Dict[str, Any] = {
            "instance_id": instance_id,
            "part_id": part_id,
            "label": label,
            "mesh_path": meta["mesh_path"],
            "category": category,
            "color_hex": color_hex or meta["color_hex"],
            "assembly_step": step,
            "position_mm": [round(float(v), 3) for v in pos_mm],
            **_rot_to_fields(rot),
            "explode_dir_mm": [round(float(v), 3) for v in explode_dir_mm],
            "fasteners": fasteners,
            "material": meta.get("material", "Hardware"),
            "mass_g": meta["mass_g"],
            "leg": leg,
            "servo_id": servo_id,
        }
        instances.append(entry)

    I_rot = Rotation.identity()

    # Step 2: Bottom Deck + Battery Cradle Hatch + KBT 12V Battery
    add_inst(
        "chassis_bottom_deck_0",
        "chassis_bottom_deck",
        "Chassis Bottom Deck",
        "printed",
        2,
        (0.0, 0.0, 0.0),
        I_rot,
        (0.0, 0.0, -35.0),
        "10x M3 captive hex nuts (6 standoffs + 4 battery bay)",
    )
    add_inst(
        "battery_cradle_hatch_0",
        "battery_cradle_hatch",
        "Battery Cradle Hatch",
        "printed",
        2,
        (0.0, 0.0, 0.0),
        I_rot,
        (0.0, 0.0, -95.0),
        "4x M3x12 screws + Velcro battery strap",
    )
    add_inst(
        "kbt_battery_0",
        "kbt_battery",
        "KBT 12V 5200mAh Li-ion Pack",
        "hardware",
        2,
        BATTERY.center_mm,
        I_rot,
        (0.0, 0.0, -70.0),
        "Secured by Velcro strap; bare leads routed up to WAGO bay",
    )

    # Step 3: 6x Coxa STS3215 Servos + Front/Rear Horns in Bottom Deck
    for leg in LEG_CONFIGS:
        r_hip = Rotation.from_euler("z", leg.mount_yaw_deg, degrees=True)
        rad_dir = r_hip.apply([1.0, 0.0, 0.0])
        add_inst(
            f"servo_coxa_{leg.name}",
            "sts3215_servo",
            f"{leg.name} Coxa Servo (ID {leg.coxa_id})",
            "hardware",
            3,
            leg.hip_pos_mm,
            r_hip,
            (rad_dir[0] * 28.0, rad_dir[1] * 28.0, -10.0),
            "8x M2x6/8 factory body screws (4x bottom deck + 4x top deck, recessed flush)",
            leg=leg.name,
            servo_id=leg.coxa_id,
        )
        # Front 25T horn (+Z center +18.35 mm, outer +19.60 mm) & rear idler (-Z center -16.60 mm, outer -17.65 mm)
        add_inst(
            f"horn_coxa_top_{leg.name}",
            "sts3215_horn",
            f"{leg.name} Coxa 25T Aluminum Horn (ID {leg.coxa_id})",
            "hardware",
            8,
            (leg.hip_x_mm, leg.hip_y_mm, SERVO.horn_front_center_z_mm),
            r_hip,
            (rad_dir[0] * 48.0, rad_dir[1] * 48.0, 18.0),
            "1x M3x6 center shaft screw + 4x M3x6 horn bolts into threaded aluminum horn",
            leg=leg.name,
            servo_id=leg.coxa_id,
        )
        add_inst(
            f"horn_coxa_bot_{leg.name}",
            "sts3215_horn",
            f"{leg.name} Coxa Rear Idler Horn (ID {leg.coxa_id})",
            "hardware",
            8,
            (leg.hip_x_mm, leg.hip_y_mm, SERVO.horn_rear_center_z_mm),
            r_hip * Rotation.from_euler("x", 180.0, degrees=True),
            (rad_dir[0] * 48.0, rad_dir[1] * 48.0, -18.0),
            "1x M3x6 center idler screw + 4x M3x6 horn bolts into threaded aluminum horn",
            leg=leg.name,
            servo_id=leg.coxa_id,
        )

    # Step 4: 6x Standoff Columns + Top Deck
    for idx, (sx, sy) in enumerate(CHASSIS.standoff_positions_mm):
        add_inst(
            f"chassis_standoff_{idx}",
            "chassis_standoff_column",
            f"Chassis Standoff Column #{idx + 1}",
            "printed",
            4,
            (sx, sy, 0.0),
            I_rot,
            (sx * 0.25, sy * 0.25, 18.0),
            "1x M3x50 through-bolt + 1 mm M3 flat washer (head in top pocket) + 1x M3 captive hex nut (bottom deck)",
        )
    add_inst(
        "chassis_top_deck_0",
        "chassis_top_deck",
        "Chassis Top Deck",
        "printed",
        4,
        (0.0, 0.0, 0.0),
        I_rot,
        (0.0, 0.0, 48.0),
        "6x M3x50 standoff bolts + 24x top coxa M2x6/8 screws (bolt bare deck first, then top-down electronics)",
    )

    # Step 5: Raspberry Pi 5, Waveshare Bus Servo Adapter, KLUNOXJ 12V->5V Buck, 2x WAGO 221-413
    add_inst(
        "rpi5_0",
        "rpi5",
        "Raspberry Pi 5",
        "hardware",
        5,
        RPI5.center_mm,
        Rotation.from_euler("z", RPI5.yaw_deg, degrees=True),
        (25.0, -5.0, 95.0),
        "4x M2.5x6 top screws into blind M2.5 heat-set inserts at (+16.5/+65.5, +/-29.0); USB-C 5V port at (+13.0, +21.3) facing -X corridor",
    )
    add_inst(
        "waveshare_adapter_0",
        "waveshare_adapter",
        "Waveshare Bus Servo Adapter (A)",
        "hardware",
        5,
        WAVESHARE.center_mm,
        Rotation.from_euler("z", WAVESHARE.yaw_deg, degrees=True),
        (-20.0, 22.0, 90.0),
        "4x M2.5 top screws into Waveshare brass standoffs pressed into SO-ARM101 Ø5.00 mm blind teardrops; USB-C faces +Y, 12V faces -Y",
    )
    add_inst(
        "buck_converter_0",
        "buck_converter",
        "KLUNOXJ 12V->5V Potted Buck Converter",
        "hardware",
        5,
        BUCK.center_mm,
        Rotation.from_euler("z", BUCK.yaw_deg, degrees=True),
        (-15.0, -15.0, 90.0),
        "2x M3x6/8 top screws into blind M3 heat-set inserts at (-52.0/-15.0) & (+4.0/-15.0) on +2 mm raised bed; ~39 mm USB-C run to Pi 5",
    )
    add_inst(
        "wago_221_pos",
        "wago_221",
        "WAGO 221-413 (+12V Distribution)",
        "hardware",
        5,
        WAGO.pos_12v_center_mm,
        I_rot,
        (-40.0, 18.0, 82.0),
        "Snap-in flexing side-retention cradle (zero zip ties, 100% open top orange levers); splits KBT +12V to Waveshare & Buck",
    )
    add_inst(
        "wago_221_gnd",
        "wago_221",
        "WAGO 221-413 (GND Distribution)",
        "hardware",
        5,
        WAGO.gnd_center_mm,
        I_rot,
        (-40.0, -18.0, 82.0),
        "Snap-in flexing side-retention cradle (zero zip ties, 100% open top orange levers); common GND for KBT, Waveshare & Buck",
    )

    # Step 6: Front 32x32mm USB Camera Mount + UVC Camera (-10 deg tilt)
    add_inst(
        "camera_mount_32x32_0",
        "camera_mount_32x32",
        "Front 32x32mm Camera Mount",
        "printed",
        6,
        (80.0, 0.0, CHASSIS.top_deck_z_max_mm),
        I_rot,
        (65.0, 0.0, 22.0),
        "2x M3x10 screws + captive M3 nuts into front top deck",
    )
    add_inst(
        "uvc_camera_32x32_0",
        "uvc_camera_32x32",
        "720P 120 deg DFOV USB Camera",
        "hardware",
        6,
        CAMERA.center_mm,
        Rotation.from_euler("y", CAMERA.tilt_down_deg, degrees=True),
        (95.0, 0.0, 12.0),
        "4x M2 (PA2.0) motor screws into SO-ARM101 Ø1.95 mm pilot holes (27x27 mm, zero M2 nuts; -10 deg tilt)",
    )

    # Steps 7-11: All 6 Articulated Legs in Neutral Standing Pose (q_c=0, q_f=+20, q_t=-105 deg)
    qc_deg = KINEMATICS.neutral_coxa_deg
    qf_deg = KINEMATICS.neutral_femur_deg
    qt_deg = KINEMATICS.neutral_tibia_deg

    # Local servo rotations inside coxa (vertical femur servo) and femur (horizontal tibia servo)
    # Vertical femur servo: servo +X -> -Z, +Y -> -X, +Z -> +Y (shaft along +Y, tail along +Z UP)
    r_femur_servo_local = Rotation.from_matrix(
        np.array(
            [
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
                [-1.0, 0.0, 0.0],
            ]
        )
    )
    # Horizontal tibia servo: servo +X -> +X, +Y -> -Z, +Z -> +Y (shaft along +Y, tail along -X)
    r_tibia_servo_local = Rotation.from_euler("x", -90.0, degrees=True)
    # Horn lying in XZ plane facing +Y (front horn) or -Y (rear idler)
    r_horn_pos_y = Rotation.from_euler("x", -90.0, degrees=True)
    r_horn_neg_y = Rotation.from_euler("x", 90.0, degrees=True)

    horn_front_offset = SERVO.horn_front_center_z_mm  # +18.35 mm (outer face +19.60 mm)
    horn_rear_offset = SERVO.horn_rear_center_z_mm    # -16.60 mm (outer face -17.65 mm)

    for leg in LEG_CONFIGS:
        # 1. Coxa frame
        p_coxa = np.array(leg.hip_pos_mm, dtype=np.float64)
        r_coxa = Rotation.from_euler("z", leg.mount_yaw_deg + qc_deg, degrees=True)
        rad_dir = r_coxa.apply([1.0, 0.0, 0.0])

        # Step 8 (bracket couples to chassis) & Step 7 (femur servo installed inside bracket)
        add_inst(
            f"coxa_clevis_{leg.name}",
            "coxa_clevis_bracket",
            f"{leg.name} Coxa Clevis Bracket",
            "printed",
            8,
            p_coxa,
            r_coxa,
            rad_dir * 65.0,
            "4+4x M3x6 horn bolts (front 25T horn + rear idler horn)",
            leg=leg.name,
        )

        # 2. Femur joint origin in world/chassis frame
        p_femur = p_coxa + r_coxa.apply([KINEMATICS.l_coxa_mm, 0.0, 0.0])
        # Pitch around local -Y by +q_f == rotation around +Y by -q_f
        r_femur = r_coxa * Rotation.from_euler("y", -qf_deg, degrees=True)

        # Step 7: Femur STS3215 servo inside coxa clevis
        add_inst(
            f"servo_femur_{leg.name}",
            "sts3215_servo",
            f"{leg.name} Femur Servo (ID {leg.femur_id})",
            "hardware",
            7,
            p_femur,
            r_coxa * r_femur_servo_local,
            rad_dir * 68.0 + np.array([0.0, 0.0, 22.0]),
            "6x M2x6/8 body screws (asymmetric SO-101 open-top drop-in: 4x +Y sticker + 2x -Y lower-front wire side)",
            leg=leg.name,
            servo_id=leg.femur_id,
        )
        # Femur horns (front +Y at +18.35 mm, rear -Y at -16.60 mm)
        add_inst(
            f"horn_femur_front_{leg.name}",
            "sts3215_horn",
            f"{leg.name} Femur 25T Horn (ID {leg.femur_id})",
            "hardware",
            9,
            p_femur + r_coxa.apply([0.0, horn_front_offset, 0.0]),
            r_coxa * r_horn_pos_y,
            rad_dir * 92.0,
            "1x M3x6 center shaft screw + 4x M3x6 horn bolts into femur link",
            leg=leg.name,
            servo_id=leg.femur_id,
        )
        add_inst(
            f"horn_femur_rear_{leg.name}",
            "sts3215_horn",
            f"{leg.name} Femur Rear Idler (ID {leg.femur_id})",
            "hardware",
            9,
            p_femur + r_coxa.apply([0.0, horn_rear_offset, 0.0]),
            r_coxa * r_horn_neg_y,
            rad_dir * 92.0,
            "1x M3x6 center idler screw + 4x M3x6 horn bolts into femur link",
            leg=leg.name,
            servo_id=leg.femur_id,
        )

        # Step 9: Femur link + Tibia STS3215 servo
        add_inst(
            f"femur_link_{leg.name}",
            "femur_link",
            f"{leg.name} Femur Link",
            "printed",
            9,
            p_femur,
            r_femur,
            rad_dir * 105.0 + np.array([0.0, 0.0, 12.0]),
            "4+4x M3x6 horn bolts (front 25T horn + rear idler horn)",
            leg=leg.name,
        )

        # 3. Tibia joint origin in world/chassis frame
        p_tibia = p_femur + r_femur.apply([KINEMATICS.l_femur_mm, 0.0, 0.0])
        r_tibia = r_femur * Rotation.from_euler("y", -qt_deg, degrees=True)

        add_inst(
            f"servo_tibia_{leg.name}",
            "sts3215_servo",
            f"{leg.name} Tibia Servo (ID {leg.tibia_id})",
            "hardware",
            9,
            p_tibia,
            r_femur * r_tibia_servo_local,
            rad_dir * 115.0 + np.array([0.0, 0.0, 18.0]),
            "6x M2x6/8 body screws (asymmetric SO-101 open-front slide-in: 4x +Y sticker + 2x -Y rear wire side)",
            leg=leg.name,
            servo_id=leg.tibia_id,
        )
        add_inst(
            f"horn_tibia_front_{leg.name}",
            "sts3215_horn",
            f"{leg.name} Tibia 25T Horn (ID {leg.tibia_id})",
            "hardware",
            10,
            p_tibia + r_femur.apply([0.0, horn_front_offset, 0.0]),
            r_femur * r_horn_pos_y,
            rad_dir * 135.0,
            "1x M3x6 center shaft screw + 4x M3x6 horn bolts into tibia link",
            leg=leg.name,
            servo_id=leg.tibia_id,
        )
        add_inst(
            f"horn_tibia_rear_{leg.name}",
            "sts3215_horn",
            f"{leg.name} Tibia Rear Idler (ID {leg.tibia_id})",
            "hardware",
            10,
            p_tibia + r_femur.apply([0.0, horn_rear_offset, 0.0]),
            r_femur * r_horn_neg_y,
            rad_dir * 135.0,
            "1x M3x6 center idler screw + 4x M3x6 horn bolts into tibia link",
            leg=leg.name,
            servo_id=leg.tibia_id,
        )

        # Step 10: Tibia link + slip-on 95A TPU foot boot
        add_inst(
            f"tibia_link_{leg.name}",
            "tibia_link",
            f"{leg.name} Tibia Link",
            "printed",
            10,
            p_tibia,
            r_tibia,
            rad_dir * 145.0 + np.array([0.0, 0.0, -18.0]),
            "4+4x M3x6 horn bolts (front 25T horn + rear idler horn)",
            leg=leg.name,
        )
        r_foot_boot_local = Rotation.from_euler("y", -90.0, degrees=True)
        p_foot_boot = p_tibia + r_tibia.apply([KINEMATICS.l_tibia_mm, 0.0, 0.0])
        add_inst(
            f"foot_boot_tpu_{leg.name}",
            "foot_boot_tpu",
            f"{leg.name} 95A TPU Foot Boot",
            "printed",
            10,
            p_foot_boot,
            r_tibia * r_foot_boot_local,
            rad_dir * 165.0 + np.array([0.0, 0.0, -34.0]),
            "Slip-on 95A TPU foot boot + 1x M3x10/12 SHCS into tibia ankle M3 heat-set insert",
            leg=leg.name,
        )

    return instances


def verify_clearances() -> Dict[str, float]:
    """Programmatically verify ZERO 3D geometric interference between key hardware envelopes."""
    results: Dict[str, float] = {}

    # 1. Check pairwise 2D XY separation of all 6 coxa servo boxes + KBT battery box
    def oriented_rect_corners(cx: float, cy: float, x0: float, x1: float, y0: float, y1: float, yaw_deg: float) -> np.ndarray:
        rad = math.radians(yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
        rot = np.array([[c, -s], [s, c]])
        return (pts @ rot.T) + np.array([cx, cy])

    def polygons_min_distance(poly_a: np.ndarray, poly_b: np.ndarray) -> float:
        """Exact SAT signed separation (>0 means separated, <0 means overlapping)."""
        axes = []
        for poly in (poly_a, poly_b):
            for i in range(len(poly)):
                edge = poly[(i + 1) % len(poly)] - poly[i]
                normal = np.array([-edge[1], edge[0]])
                norm = np.linalg.norm(normal)
                if norm > 1e-9:
                    axes.append(normal / norm)
        max_sep = -1e9
        for ax in axes:
            pa = poly_a @ ax
            pb = poly_b @ ax
            sep = max(pb.min() - pa.max(), pa.min() - pb.max())
            if sep > max_sep:
                max_sep = sep
        return float(max_sep)

    servo_polys: Dict[str, np.ndarray] = {}
    for leg in LEG_CONFIGS:
        servo_polys[leg.name] = oriented_rect_corners(
            leg.hip_x_mm,
            leg.hip_y_mm,
            -SERVO.shaft_from_rear_mm,
            SERVO.shaft_from_front_mm,
            -SERVO.width_mm * 0.5,
            SERVO.width_mm * 0.5,
            leg.mount_yaw_deg,
        )

    min_servo_gap = 1e9
    names = list(servo_polys.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            d = polygons_min_distance(servo_polys[names[i]], servo_polys[names[j]])
            min_servo_gap = min(min_servo_gap, d)
    results["min_coxa_servo_gap_mm"] = round(min_servo_gap, 3)

    bat_poly = oriented_rect_corners(
        BATTERY.center_mm[0],
        BATTERY.center_mm[1],
        -BATTERY.length_mm * 0.5,
        BATTERY.length_mm * 0.5,
        -BATTERY.width_mm * 0.5,
        BATTERY.width_mm * 0.5,
        0.0,
    )
    min_bat_gap = min(polygons_min_distance(bat_poly, p) for p in servo_polys.values())
    results["min_battery_to_coxa_gap_mm"] = round(min_bat_gap, 3)

    # 2. Check upper-deck electronics footprints (Pi 5, Waveshare, 12V->5V Buck, 2x WAGO)
    elec_polys = {
        "rpi5": oriented_rect_corners(
            RPI5.center_mm[0], RPI5.center_mm[1],
            -RPI5.length_mm * 0.5, RPI5.length_mm * 0.5,
            -RPI5.width_mm * 0.5, RPI5.width_mm * 0.5,
            RPI5.yaw_deg,
        ),
        "waveshare": oriented_rect_corners(
            WAVESHARE.center_mm[0], WAVESHARE.center_mm[1],
            -WAVESHARE.length_mm * 0.5, WAVESHARE.length_mm * 0.5,
            -WAVESHARE.width_mm * 0.5, WAVESHARE.width_mm * 0.5,
            WAVESHARE.yaw_deg,
        ),
        "buck": oriented_rect_corners(
            BUCK.center_mm[0], BUCK.center_mm[1],
            -BUCK.length_mm * 0.5, BUCK.length_mm * 0.5,
            -BUCK.width_mm * 0.5, BUCK.width_mm * 0.5,
            BUCK.yaw_deg,
        ),
        "wago_pos": oriented_rect_corners(
            WAGO.pos_12v_center_mm[0], WAGO.pos_12v_center_mm[1],
            -WAGO.length_mm * 0.5, WAGO.length_mm * 0.5,
            -WAGO.width_mm * 0.5, WAGO.width_mm * 0.5,
            0.0,
        ),
        "wago_gnd": oriented_rect_corners(
            WAGO.gnd_center_mm[0], WAGO.gnd_center_mm[1],
            -WAGO.length_mm * 0.5, WAGO.length_mm * 0.5,
            -WAGO.width_mm * 0.5, WAGO.width_mm * 0.5,
            0.0,
        ),
    }
    min_elec_gap = 1e9
    e_names = list(elec_polys.keys())
    for i in range(len(e_names)):
        for j in range(i + 1, len(e_names)):
            d = polygons_min_distance(elec_polys[e_names[i]], elec_polys[e_names[j]])
            min_elec_gap = min(min_elec_gap, d)
    results["min_top_deck_electronics_gap_mm"] = round(min_elec_gap, 3)

    # 3. Check all 6 standoffs against coxa servos & battery
    min_standoff_gap = 1e9
    sr = CHASSIS.standoff_outer_d_mm * 0.5
    for sx, sy in CHASSIS.standoff_positions_mm:
        sp = oriented_rect_corners(sx, sy, -sr, sr, -sr, sr, 0.0)
        for p in [*servo_polys.values(), bat_poly]:
            min_standoff_gap = min(min_standoff_gap, polygons_min_distance(sp, p))
    results["min_standoff_gap_mm"] = round(min_standoff_gap, 3)

    for k, v in results.items():
        if v <= 0.0:
            raise RuntimeError(f"Geometric collision detected: {k} = {v} mm")
    return results


def generate_all_cad(project_root: Path) -> Dict[str, Any]:
    """Build and export all 10 printable STLs, 8 hardware STLs, and dist/parts_manifest.json."""
    dist_dir = project_root / "dist"
    stl_dir = dist_dir / "stl"
    hw_dir = dist_dir / "hardware_stl"
    stl_dir.mkdir(parents=True, exist_ok=True)
    hw_dir.mkdir(parents=True, exist_ok=True)

    # Remove stale STL files from dist/stl/ and dist/hardware_stl/ before exporting fresh meshes
    for old_stl in stl_dir.glob("*.stl"):
        old_stl.unlink()
    for old_hw_stl in hw_dir.glob("*.stl"):
        old_hw_stl.unlink()

    clearances = verify_clearances()

    printable_meta: Dict[str, Dict[str, Any]] = {}
    printed_total_mass_g = 0.0

    for pdef in PRINTABLE_PART_DEFS:
        solid = pdef.builder()
        tm = manifold_to_trimesh(solid)
        if not tm.is_watertight:
            raise RuntimeError(f"Printable STL {pdef.part_id} is NOT watertight!")
        if tm.volume <= 0.0:
            raise RuntimeError(f"Printable STL {pdef.part_id} has non-positive volume: {tm.volume}")
        extents = tm.bounds[1] - tm.bounds[0]
        if max(float(extents[0]), float(extents[1])) > PRINT.bed_max_xy_mm:
            raise RuntimeError(
                f"Printable STL {pdef.part_id} exceeds {PRINT.bed_max_xy_mm} mm XY bed limit: {extents}"
            )

        filename = f"{pdef.part_id}_x{pdef.qty}.stl"
        out_path = stl_dir / filename
        tm.export(str(out_path), file_type="stl")

        props = _compute_mesh_properties(tm, pdef.density_g_cm3)
        total_mass = round(props["mass_g"] * pdef.qty, 3)
        printed_total_mass_g += total_mass

        printable_meta[pdef.part_id] = {
            "part_id": pdef.part_id,
            "name": pdef.name,
            "filename": filename,
            "mesh_path": f"stl/{filename}",
            "qty": pdef.qty,
            **props,
            "total_mass_g": total_mass,
            "material": pdef.material,
            "infill_pct": pdef.infill_pct,
            "infill_pattern": "Gyroid",
            "walls": 4,
            "layer_height_mm": 0.2,
            "print_orientation": pdef.print_orientation,
            "supports": pdef.supports,
            "color_hex": pdef.color_hex,
            "notes": pdef.notes,
        }

    hardware_meta: Dict[str, Dict[str, Any]] = {}
    for hw_id, hw_name, builder, unit_mass_g, color_hex in HARDWARE_PART_DEFS:
        solid = builder()
        tm = manifold_to_trimesh(solid)
        filename = f"{hw_id}.stl"
        out_path = hw_dir / filename
        tm.export(str(out_path), file_type="stl")

        vol_cm3 = max(float(tm.volume) * 1e-3, 1e-6)
        eff_density = unit_mass_g / vol_cm3
        props = _compute_mesh_properties(tm, eff_density)
        props["mass_g"] = round(float(unit_mass_g), 3)
        hardware_meta[hw_id] = {
            "part_id": hw_id,
            "name": hw_name,
            "filename": filename,
            "mesh_path": f"hardware_stl/{filename}",
            "color_hex": color_hex,
            "material": "Hardware",
            **props,
        }

    instances = _build_assembly_instances(printable_meta, hardware_meta)

    # Compute exact assembled mass budget & center of mass across all components
    servos_18x_g = 18.0 * SERVO.mass_g
    horns_and_fasteners_g = 18.0 * SERVO.horn_and_hardware_mass_g
    electronics_g = RPI5.mass_g + WAVESHARE.mass_g + BUCK.mass_g + 2.0 * WAGO.unit_mass_g + CAMERA.mass_g
    total_robot_mass_g = (
        printed_total_mass_g
        + servos_18x_g
        + horns_and_fasteners_g
        + BATTERY.mass_g
        + electronics_g
        + CHASSIS.wiring_and_misc_mass_g
    )

    # Approximate assembled CoM from every assembly instance (exact mesh CoMs transformed into chassis frame)
    weighted_com = np.zeros(3, dtype=np.float64)
    total_inst_mass = 0.0
    for inst in instances:
        meta = printable_meta[inst["part_id"]] if inst["category"] == "printed" else hardware_meta[inst["part_id"]]
        local_com = np.array(meta["com_mm"], dtype=np.float64)
        rot = Rotation.from_quat(inst["quaternion_xyzw"])
        world_com = np.array(inst["position_mm"], dtype=np.float64) + rot.apply(local_com)
        m = float(inst["mass_g"])
        weighted_com += m * world_com
        total_inst_mass += m
    assembled_com_mm = weighted_com / max(total_inst_mass, 1e-6)

    foot_neutral = neutral_foot_pos_leg_frame_mm()

    manifest: Dict[str, Any] = {
        "schema_version": "1.0",
        "units": {
            "length": "mm",
            "volume": "cm3",
            "mass": "g",
            "inertia": "kg*m^2",
            "angles": "deg",
        },
        "coordinate_convention": {
            "handedness": "right-handed",
            "up_axis": "+Z",
            "forward_axis": "+X",
            "left_axis": "+Y",
            "euler_order": "xyz_extrinsic_rpy",
            "quaternion_order": "wxyz",
            "joint_axes": {
                "coxa": [0, 0, 1],
                "femur": [0, -1, 0],
                "tibia": [0, -1, 0],
            },
            "standing_neutral_angles_deg": {
                "coxa": KINEMATICS.neutral_coxa_deg,
                "femur": KINEMATICS.neutral_femur_deg,
                "tibia": KINEMATICS.neutral_tibia_deg,
            },
            "neutral_foot_ground_z_mm": round(foot_neutral[2], 3),
        },
        "clearances_mm": clearances,
        "mass_budget": {
            "printed_parts_g": round(printed_total_mass_g, 2),
            "printed_pieces_count": sum(p.qty for p in PRINTABLE_PART_DEFS),
            "servos_18x_g": round(servos_18x_g, 2),
            "horns_and_fasteners_g": round(horns_and_fasteners_g, 2),
            "battery_g": round(BATTERY.mass_g, 2),
            "electronics_g": round(electronics_g, 2),
            "wiring_and_misc_g": round(CHASSIS.wiring_and_misc_mass_g, 2),
            "total_robot_mass_g": round(total_robot_mass_g, 2),
            "total_robot_mass_kg": round(total_robot_mass_g * 1e-3, 4),
            "assembled_com_mm": [round(float(v), 2) for v in assembled_com_mm],
        },
        "printable_parts": printable_meta,
        "hardware_parts": hardware_meta,
        "assembly_steps": _build_assembly_steps(),
        "assembly_instances": instances,
    }

    manifest_path = dist_dir / "parts_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Keep dist/stl/PRINT_LIST.txt synchronized with the exported _x# STL filenames
    _write_print_list_txt(stl_dir / "PRINT_LIST.txt", printable_meta, printed_total_mass_g)
    # Bundle manifest + all 16 binary STLs into assembly_guide/bundle_data.js for zero-server file:// viewing
    write_guide_bundle_js(project_root, manifest)
    return manifest


def write_guide_bundle_js(root_dir: Path, manifest: Dict[str, Any]) -> Path:
    """Write ``assembly_guide/bundle_data.js`` with inline manifest JSON and base64 binary STLs.

    Allows opening ``assembly_guide/index.html`` directly via ``file://`` in any modern browser
    with zero Python server and zero CORS/fetch restrictions.
    """
    dist_dir = root_dir / "dist"
    guide_dir = root_dir / "assembly_guide"
    guide_dir.mkdir(parents=True, exist_ok=True)

    mesh_paths: set[str] = set()
    for part in manifest.get("printable_parts", {}).values():
        if "mesh_path" in part:
            mesh_paths.add(str(part["mesh_path"]))
    for part in manifest.get("hardware_parts", {}).values():
        if "mesh_path" in part:
            mesh_paths.add(str(part["mesh_path"]))
    for inst in manifest.get("assembly_instances", []):
        if "mesh_path" in inst:
            mesh_paths.add(str(inst["mesh_path"]))

    stls_b64: Dict[str, str] = {}
    for rel_path in sorted(mesh_paths):
        stl_path = dist_dir / rel_path
        if not stl_path.exists():
            raise FileNotFoundError(f"Manifest STL missing on disk while bundling guide: {stl_path}")
        stls_b64[rel_path] = base64.b64encode(stl_path.read_bytes()).decode("ascii")

    bundle_path = guide_dir / "bundle_data.js"
    manifest_json = json.dumps(manifest, separators=(",", ":"), ensure_ascii=True)
    stls_json = json.dumps(stls_b64, separators=(",", ":"), ensure_ascii=True)
    content = (
        "/* Auto-generated by `uv run hexapod-build` — do not edit by hand.\n"
        "   Inlines parts_manifest.json and all binary STLs for standalone file:// 3D viewing. */\n"
        f"window.HEXAPOD_MANIFEST = {manifest_json};\n"
        f"window.HEXAPOD_STLS = {stls_json};\n"
    )
    bundle_path.write_text(content, encoding="utf-8")
    return bundle_path


def _write_print_list_txt(
    path: Path,
    printable_meta: Dict[str, Dict[str, Any]],
    total_mass_g: float,
) -> None:
    total_pcs = sum(int(p["qty"]) for p in printable_meta.values())
    lines = [
        f"{PROJECT_NAME.upper()} (18-DOF STS3215) — 3D PRINT QUANTITIES & SLICER CHECKLIST",
        "========================================================================",
        "",
        f"Summary: {len(printable_meta)} unique STL files | {total_pcs} total printed pieces | ~{total_mass_g:.1f} g filament",
        "Max footprint: 170.0 x 148.0 mm (fits Bambu A1 Mini / Prusa Mini <= 175 mm)",
        "Fasteners: Captive M2/M3 hex nuts (chassis/legs) + 4x M2.5 & 2x M3 blind heat-set inserts + 4x Waveshare brass standoffs (top deck)",
        "",
        "Global Slicer Profile:",
        "  - Nozzle: 0.4 mm",
        "  - Layer Height: 0.20 mm",
        "  - Walls / Perimeters: 4 walls (~1.6 mm solid around captive nut pockets)",
        "  - Top / Bottom Layers: 5 top / 5 bottom",
        "  - Supports: Organic / Tree supports (auto, on build plate only where possible;",
        "    top Z distance 0.20-0.24 mm, XY separation 0.35 mm for clean removal inside clevises)",
        "",
        "QTY | STL FILENAME                     | MATERIAL       | INFILL         | SUPPORTS                              | DIMENSIONS (mm)       | WEIGHT (ea / total)",
        "----+----------------------------------+----------------+----------------+---------------------------------------+-----------------------+--------------------",
    ]
    for p in printable_meta.values():
        ext = p["extents_mm"]
        dims = f"{ext[0]:5.1f} x {ext[1]:5.1f} x {ext[2]:4.1f}"
        sup_short = p["supports"]
        if len(sup_short) > 37:
            sup_short = sup_short[:37]
        mat_short = "95A TPU*" if "tpu" in p["material"].lower() else p["material"]
        infill_str = f"{p['infill_pct']}% {p['infill_pattern']}" if p["infill_pct"] < 100 else "100%"
        lines.append(
            f"{p['qty']:2d}x | {p['filename']:<32} | {mat_short:<14} | {infill_str:<14} | {sup_short:<37} | {dims} | {p['mass_g']:4.1f} g / {p['total_mass_g']:5.1f} g"
        )
    lines.extend([
        "----+----------------------------------+----------------+----------------+---------------------------------------+-----------------------+--------------------",
        f"{total_pcs:2d}  | TOTAL                            | ~0.55 kg spool |                | Organic/Tree on all 8 parts           |                       |         {total_mass_g:5.1f} g",
        "",
        "Recommended Print Orientations:",
    ])
    for p in printable_meta.values():
        lines.append(
            f"  [ ] {p['qty']:2d}x {p['filename']:<32} - {p['print_orientation']} ({p['supports']})"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
