"""Parametric 3D CAD generator for the 24-DOF STS3215 Elongated Crab Robot (Raspberry Pi 5).

Uses `manifold3d` exact CSG booleans + `trimesh` to export:
- 11 watertight printable binary STLs in `dist/stl/` (all <= 240 mm in X/Y):
  * 2 brand-new elongated carapace twin decks (`chassis_bottom_deck_x1.stl`, `chassis_top_deck_x1.stl`)
  * 9 zero-drift reused STLs matching the proven hexapod + crab claw prints 1:1
- 8 realistic hardware visual reference STLs in `dist/hardware_stl/`
- Complete `dist/parts_manifest.json` with exact volumes, masses, CoMs, 3x3 inertia tensors,
  print settings, reuse metadata, and exact assembled 3D transforms for all 24-DOF assembly steps
- Upgrade-friendly `dist/stl/PRINT_LIST.txt` separating NEW PRINTS NEEDED vs ALREADY PRINTED / REUSED
- Strict callable manifold3d CSG verification audit (`run_full_csg_audit` & `verify_reused_stl_zero_drift`)
"""

from __future__ import annotations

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

from crab_bot.spec import (
    BATTERY,
    BUCK,
    CAMERA,
    CHASSIS,
    CLAW,
    KINEMATICS,
    LIMB_BY_NAME,
    LIMB_CONFIGS,
    NUM_SERVOS,
    PRINT,
    PROJECT_NAME,
    RPI5,
    SERVO,
    WAGO,
    WAVESHARE,
    crab_neutral_angles_rad,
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

    Circle of radius `r` (2.50 mm -> Ø5.00 mm) hull-unioned with its 45-deg tangent apex at
    (0, +r*sqrt(2)), yielding a 5.000 x 6.036 mm profile for press-in M2.5 brass hex standoffs.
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


def stl_to_manifold(path: Path) -> m3d.Manifold:
    """Load a binary STL from disk directly into an exact manifold3d.Manifold solid."""
    tm = trimesh.load(path, force="mesh")
    if not isinstance(tm, trimesh.Trimesh) or not tm.is_watertight:
        raise RuntimeError(f"STL is not a watertight Trimesh: {path}")
    mesh = m3d.Mesh(
        vert_properties=np.asarray(tm.vertices, dtype=np.float32),
        tri_verts=np.asarray(tm.faces, dtype=np.uint32),
    )
    solid = m3d.Manifold(mesh)
    if solid.is_empty() or solid.volume() <= 0.0:
        raise RuntimeError(f"STL converted to empty manifold: {path}")
    return solid


def horn_cutouts(
    center: Tuple[float, float, float],
    axis: str,
    recess_side: float,
    arm_thickness: float,
    is_front_horn: bool = True,
) -> m3d.Manifold:
    """Create 4x M3 bolt holes + center shaft bore for BOTH front 25T & rear idler Ø20mm aluminum horns."""
    _ = (recess_side, is_front_horn)
    cutters: List[m3d.Manifold] = []
    cutters.append(cyl(3.2, arm_thickness + 4.0, center=center, segments=24, axis=axis))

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


# ---------------------------------------------------------------------------
# Elongated 24-DOF Crab Deck Outline, Hip Cutouts & 8-Limb Coxa Saddles
# ---------------------------------------------------------------------------


def _deck_outline_2d() -> m3d.CrossSection:
    """Symmetrical elongated crab carapace profile (234.0 x 152.0 mm, <= 240.0 mm bed limit).

    X spans [-112.0, +122.0] mm (234.0 mm); Y spans [-76.0, +76.0] mm (152.0 mm).
    Cleanly encloses all 8 coxa saddles (FL/ML/RL/FR/MR/RR + front CL/CR), all 8 symmetric
    standoff flanges, rear WAGO cradles, and the front nose 32x32 camera mount.
    """
    pts = [
        (122.0, -24.0),
        (122.0, 24.0),
        (112.0, 48.0),
        (80.0, 49.0),
        (52.0, 68.0),
        (18.0, 76.0),
        (-66.0, 76.0),
        (-98.0, 58.0),
        (-112.0, 28.0),
        (-112.0, -28.0),
        (-98.0, -58.0),
        (-66.0, -76.0),
        (18.0, -76.0),
        (52.0, -68.0),
        (80.0, -49.0),
        (112.0, -48.0),
    ]
    return m3d.CrossSection([pts])


def _hip_spine_relief(z0: float, z1: float, x_max: float = 42.0) -> m3d.Manifold:
    """Smooth full-height outer spine swing relief (X_local in [29.1, x_max]) clearing coxa_clevis_bracket across [-45, +45] deg."""
    cutters: List[m3d.Manifold] = []
    h = z1 - z0
    # Smooth convex swept fan minus inner circle (R = 28.9 mm) eliminates jagged sawtooth micro-facets
    spine_rect = m3d.CrossSection([[(29.1, -17.75), (x_max, -17.75), (x_max, 19.15), (29.1, 19.15)]])
    outer_hull = m3d.CrossSection.batch_boolean(
        [spine_rect.rotate(ang) for ang in (-45.0, -22.5, 0.0, 22.5, 45.0)],
        m3d.OpType.Add,
    ).hull()
    fan_2d = outer_hull - m3d.CrossSection.circle(28.9, 48)
    local_cut = fan_2d.extrude(h).translate([0.0, 0.0, z0])
    for limb in LIMB_CONFIGS:
        cutters.append(
            local_cut.rotate([0.0, 0.0, limb.mount_yaw_deg]).translate([limb.hip_x_mm, limb.hip_y_mm, 0.0])
        )
    return union_all(cutters)


def _hip_swing_cutout(z0: float, z1: float) -> m3d.Manifold:
    """Fanned +/-45 deg cutouts at all 8 hip shafts clearing coxa clevis arms (r=11.8 mm) without cutting M2 bosses."""
    cutters: List[m3d.Manifold] = []
    h = z1 - z0
    r = CHASSIS.hip_cutout_radius_mm  # 13.0 mm
    arm_hw = 12.8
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
    for limb in LIMB_CONFIGS:
        cutters.append(
            local_cut.rotate([0.0, 0.0, limb.mount_yaw_deg]).translate([limb.hip_x_mm, limb.hip_y_mm, 0.0])
        )
    return union_all(cutters)


def _coxa_servo_saddle(is_top: bool) -> Tuple[m3d.Manifold, m3d.Manifold]:
    """Generate exact ST3215.dxf screw-mounted coxa servo seats (4x M2 top + 4x M2 bottom) for all 8 hips.

    Local hip frame: shaft at (0,0,0), servo body X in [-35.11, +10.11], Y in [-12.36, +12.36],
    flat M2 boss faces at Z = +16.40 mm (top) and Z = -15.60 mm (bottom).
    Returns (additions, subtractions).
    """
    adds: List[m3d.Manifold] = []
    subs: List[m3d.Manifold] = []

    m2_r = PRINT.m2_hole_d_mm * 0.5  # 1.175 mm (Ø2.35 mm clearance)
    csink_r = 2.30                   # Ø4.60 mm countersink / screwdriver access bore

    if not is_top:
        z_plate = CHASSIS.bottom_deck_z_max_mm  # -20.0
        z_seat = SERVO.m2_bot_z_mm              # -15.60
        pad = box_bounds(-35.8, -5.5, -13.2, 13.2, z_plate - 0.5, z_seat)
        local_add = pad

        sub_parts: List[m3d.Manifold] = [
            # Front circular idler relief clearing coaxial rear idler horn (Ø21.2 mm)
            cyl(10.6, 5.0, center=(0.0, 0.0, -15.35), segments=32),
            # Widened -Z wire-side raised rear-block recess (19.30 mm wide, +0.41 mm/side XY & +0.40 mm Z clearance)
            box_bounds(-30.3, -17.0, -9.65, 9.65, -17.90, -13.0),
            # Through-deck twin 3-pin TTL bus socket window (20.40 mm wide, exact DXF socket X in [-17.33, -10.95])
            box_bounds(-17.8, -10.75, -10.20, 10.20, CHASSIS.bottom_deck_z_min_mm - 2.0, -13.0),
        ]
        for mx, my in SERVO.m2_bot_holes_xy_mm:
            sub_parts.append(cyl(m2_r, 16.0, center=(mx, my, -20.0), segments=18))
            if mx > -20.0:
                sub_parts.append(cyl(csink_r, 12.0, center=(mx, my, -23.45), segments=20))
            else:
                sub_parts.append(cyl(csink_r, 12.0, center=(mx, my, -24.60), segments=20))
        local_sub = union_all(sub_parts)
    else:
        z_plate = CHASSIS.top_deck_z_min_mm  # +20.0
        z_seat = SERVO.m2_top_z_mm           # +16.40
        pad = box_bounds(-32.5, -5.5, -13.2, 13.2, z_seat, z_plate + 0.5)
        local_add = pad

        sub_parts = [
            # Full-height Ø21.2 mm circular horn cutout joining seamlessly into _hip_swing_cutout
            cyl(10.6, 13.0, center=(0.0, 0.0, 20.0), segments=48),
            # Full-length +Z raised sticker-boss recess (15.00 mm wide, +0.40 mm Z clearance)
            box_bounds(-35.5, 11.0, -7.50, 7.50, 13.0, 17.90),
        ]
        for mx, my in SERVO.m2_top_holes_xy_mm:
            sub_parts.append(cyl(m2_r, 16.0, center=(mx, my, 20.0), segments=18))
            if mx > -20.0:
                sub_parts.append(cyl(csink_r, 14.0, center=(mx, my, 25.20), segments=20))
            else:
                sub_parts.append(cyl(csink_r, 14.0, center=(mx, my, 26.60), segments=20))
        local_sub = union_all(sub_parts)

    for limb in LIMB_CONFIGS:
        adds.append(local_add.rotate([0.0, 0.0, limb.mount_yaw_deg]).translate([limb.hip_x_mm, limb.hip_y_mm, 0.0]))
        subs.append(local_sub.rotate([0.0, 0.0, limb.mount_yaw_deg]).translate([limb.hip_x_mm, limb.hip_y_mm, 0.0]))

    return union_all(adds), union_all(subs)


# ---------------------------------------------------------------------------
# Cable Management Openings & Tight WAGO Snap Cradle Constants
# ---------------------------------------------------------------------------

# Tight WAGO 221-413 snap-in side-retention cradle dimensions (per references/hardware_dimensions.md):
# Official WAGO 221-413 body: 18.7-18.8 mm wide (Y) x 18.6 mm deep (X) x 8.3-8.4 mm tall (Z).
WAGO_POCKET_WIDTH_Y_MM: float = 19.00   # +0.20..0.30 mm slip clearance over 18.7 mm body
WAGO_POCKET_DEPTH_X_MM: float = 18.90   # +0.30 mm slip clearance over 18.6 mm body
WAGO_CLIP_THICKNESS_MM: float = 1.60    # 4 perimeters on 0.4 mm nozzle (no thin slivers)
WAGO_CLIP_LENGTH_X_MM: float = 9.00
WAGO_CLIP_LIP_IN_MM: float = 0.65       # Lip-to-lip gap = 19.00 - 1.30 = 17.70 mm -> 0.50 mm/side catch!
WAGO_CLIP_LIP_Z_REL_MM: float = 8.50    # Flat underside at Z_deck + 8.50 = 34.50 mm (+0.10 mm above 8.4 mm body)
WAGO_CLIP_TOP_Z_REL_MM: float = 9.30    # 45-deg top lead-in bevel to Z_deck + 9.30 = 35.30 mm

TOP_DECK_CABLE_OPENINGS: Tuple[Tuple[str, float, float, float, float, float], ...] = (
    # (label, cx, cy, sx, sy, radius)
    ("rear battery 12V bay (between WAGOs)", -84.0, 0.0, 9.5, 15.0, 3.0),
    ("central power & USB corridor", -22.0, 14.0, 12.0, 18.0, 3.5),
    ("Pi 5 cooling & central trunk bay", 16.0, 0.0, 22.0, 26.0, 4.5),
    ("Waveshare under-board bus trunk bay", -52.0, 27.0, 11.0, 18.0, 3.0),
    ("Waveshare-Buck 12V wire trough", -54.0, 5.8, 14.0, 5.2, 2.0),
    ("FL/ML perimeter motor bus bay", -2.0, 44.0, 12.0, 8.0, 2.8),
    ("FR/MR perimeter motor bus bay", -2.0, -44.0, 12.0, 8.0, 2.8),
    ("RR/Buck perimeter motor bus bay", -48.0, -42.5, 13.0, 8.0, 2.8),
    ("front bridge claw & camera USB bay", 72.0, 0.0, 12.0, 22.0, 3.5),
)

TOP_DECK_ZIP_TIE_SLOTS: Tuple[Tuple[str, float, float, float, float], ...] = (
    # (label, zx, zy, zsx, zsy) — harness cable bundles ONLY, zero zip ties on electronics
    ("zip FL/ML", -7.0, 53.0, 2.8, 6.0),
    ("zip FR/MR", -7.0, -53.0, 2.8, 6.0),
    ("zip RR/MR", -41.0, -53.0, 2.8, 6.0),
    ("zip rear battery trunk", -75.0, 0.0, 2.6, 6.0),
    ("zip central corridor +Y", -13.0, 14.0, 2.6, 6.0),
    ("zip front bridge +Y", 60.0, 13.0, 2.6, 6.0),
    ("zip front bridge -Y", 60.0, -13.0, 2.6, 6.0),
)


# ---------------------------------------------------------------------------
# 2 New Elongated Crab Deck Builders
# ---------------------------------------------------------------------------


def build_chassis_bottom_deck() -> m3d.Manifold:
    """1. chassis_bottom_deck_x1.stl (qty 1): Elongated 234x152 mm lower carapace deck.

    Features 8 exact asymmetric ST3215.dxf wire-side (-Z) coxa saddles (FL/ML/RL/FR/MR/RR + CL/CR),
    8 symmetric M3 standoff seats with underside captive hex-nut traps, KBT 12V battery aperture
    centered at X = -24.0 mm with symmetric rear-corner wire reliefs & 4x M3 captive nut traps,
    and balanced ventilation slots.
    """
    z0, z1 = CHASSIS.bottom_deck_z_min_mm, CHASSIS.bottom_deck_z_max_mm  # [-26.0, -20.0]
    plate = _deck_outline_2d().extrude(z1 - z0).translate([0.0, 0.0, z0])

    saddles_add, saddles_sub = _coxa_servo_saddle(is_top=False)
    solid = plate + saddles_add

    cutters: List[m3d.Manifold] = [
        _hip_swing_cutout(z0 - 2.0, -17.45),
        _hip_spine_relief(z0 - 2.0, SERVO.m2_bot_z_mm + 1.0, x_max=34.5),
        saddles_sub,
    ]

    # Battery bay aperture shifted rearward to BATTERY.center_mm[0] = -24.0 mm
    bat_cx = BATTERY.center_mm[0]  # -24.0
    bat_cy = BATTERY.center_mm[1]  # 0.0
    bat_w_x = BATTERY.length_mm + 1.5  # 71.5
    bat_w_y = BATTERY.width_mm + 1.5   # 56.5
    cutters.append(box(bat_w_x, bat_w_y, 20.0, center=(bat_cx, bat_cy, (z0 + z1) * 0.5)))

    # Symmetric rear-corner wire-exit reliefs on BOTH (-X, +Y) and (-X, -Y) corners of battery bay
    # (CCW winding; works label-up or label-down, 0.00 mm^3 overlap with RL/RR/ML/MR saddles)
    corner_relief_pts_pos_y = [
        (bat_cx - 41.0, bat_cy + 18.0),
        (bat_cx - 34.0, bat_cy + 18.0),
        (bat_cx - 17.5, bat_cy + 26.0),
        (bat_cx - 17.5, bat_cy + 34.5),
        (bat_cx - 31.5, bat_cy + 34.5),
        (bat_cx - 41.0, bat_cy + 25.0),
    ]
    corner_relief_pts_neg_y = [(x, -y) for (x, y) in reversed(corner_relief_pts_pos_y)]
    cutters.append(polygon_extrude(corner_relief_pts_pos_y, z0 - 2.0, z1 + 2.0))
    cutters.append(polygon_extrude(corner_relief_pts_neg_y, z0 - 2.0, z1 + 2.0))

    # 4x M3 bolt holes + top-side captive hex-nut traps for reused battery_cradle_hatch at (bat_cx +/- 40.5, +/- 12.0)
    for dx in (-40.5, 40.5):
        bx = bat_cx + dx
        for by in (-12.0, 12.0):
            cutters.append(cyl(PRINT.m3_hole_d_mm * 0.5, 16.0, center=(bx, by, (z0 + z1) * 0.5), segments=20))
            cutters.append(
                hex_prism(PRINT.m3_nut_af_mm + PRINT.fdm_clearance_mm, PRINT.m3_nut_h_mm + 0.3, center=(bx, by, z1 - 1.2))
            )

    # 8x Symmetric standoff M3 holes + underside countersunk hex-nut traps
    for sx, sy in CHASSIS.standoff_positions_mm:
        cutters.append(cyl(PRINT.m3_hole_d_mm * 0.5, 16.0, center=(sx, sy, (z0 + z1) * 0.5), segments=20))
        cutters.append(
            hex_prism(PRINT.m3_nut_af_mm + PRINT.fdm_clearance_mm, PRINT.m3_nut_h_mm + 0.3, center=(sx, sy, z0 + 1.2))
        )

    # Weight-saving ventilation slots (clear of battery M3 traps at -64.5/+16.5, saddles, & standoffs)
    for vx, sx_v, sy_v in ((-77.5, 11.0, 22.0), (30.0, 14.0, 26.0), (72.0, 11.0, 20.0)):
        cutters.append(rounded_rect_extrude(sx_v, sy_v, 3.0, z0 - 2.0, z1 + 2.0).translate([vx, 0.0, 0.0]))

    return subtract_all(solid, cutters)


def build_chassis_top_deck() -> m3d.Manifold:
    """2. chassis_top_deck_x1.stl (qty 1): Elongated 234x152 mm serviceable top-down electronics deck.

    Features 8 exact ST3215.dxf top (+Z) coxa saddles (32x M2 recessed top bores), 8 symmetric M3
    standoff seats, Pi 5 4x M2.5 blind heat-set bosses, Waveshare 4x SO-ARM101 Ø5.00 mm blind teardrop
    press-in sockets, KLUNOXJ Buck +2.0 mm coplanar raised bed + 2x M3 blind heat-set bosses,
    2x WAGO 221-413 tight side-retention snap cradles (0.50 mm/side positive catch lip, 100% open levers),
    front nose 32x32 camera mount seat at X = +96.0 mm, and 9 clean cable pass-through bays.
    """
    z0, z1 = CHASSIS.top_deck_z_min_mm, CHASSIS.top_deck_z_max_mm  # [+20.0, +26.0]
    plate = _deck_outline_2d().extrude(z1 - z0).translate([0.0, 0.0, z0])
    saddles_add, saddles_sub = _coxa_servo_saddle(is_top=True)

    adds: List[m3d.Manifold] = [plate, saddles_add]
    cutters: List[m3d.Manifold] = [
        _hip_swing_cutout(18.90, z1 + 0.25),
        _hip_spine_relief(SERVO.m2_top_z_mm - 1.0, z1 + 2.0, x_max=42.0),
        saddles_sub,
    ]

    # 8x Symmetric standoff M3 through-holes + topside hex-nut traps
    for sx, sy in CHASSIS.standoff_positions_mm:
        cutters.append(cyl(PRINT.m3_hole_d_mm * 0.5, 18.0, center=(sx, sy, (z0 + z1) * 0.5), segments=20))
        cutters.append(
            hex_prism(PRINT.m3_nut_af_mm + PRINT.fdm_clearance_mm, PRINT.m3_nut_h_mm + 0.3, center=(sx, sy, z1 - 1.2))
        )

    # --- Raspberry Pi 5 (mid-front at (+24, -4), rotated -90 deg around Z) ---
    # 4x Ø7.6 mm (r=3.8) x 7.0 mm tall blind M2.5 heat-set bosses (Z = 26..33)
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
            cutters.append(cyl(2.05, 0.8, center=(hx, hy, pi_boss_top + 0.1), segments=24))

    # --- Waveshare Bus Servo Adapter (A) at (-52, +30), rotated +90 deg around Z ---
    # 4x Ø9.2 mm (r=4.6) x 5.0 mm tall bosses (Z = 26..31) with blind SO-ARM101 Ø5.00 mm teardrop press-in sockets.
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

    # --- KLUNOXJ 12V->5V Potted Buck Converter at (-48, -15), yaw 0 deg ---
    # Coplanar +2.0 mm raised bed (Z = 28.0 mm) + bridge + 2x Ø9.0 mm M3 blind heat-set bosses (56.0 mm pitch)
    # with blind Ø4.20 x 5.8 mm pockets (2.2 mm solid floor above Z = 20.0) + 4 low corner alignment L-bumpers.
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
        cutters.append(cyl(PRINT.m3_heatset_hole_d_mm * 0.5 + 0.25, 0.8, center=(mx, by, z_bed + 0.1), segments=24))

    bumper_in_x = BUCK.length_mm + 0.8  # 46.8 mm
    bumper_in_y = BUCK.width_mm + 0.8   # 32.8 mm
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

    # --- 2x WAGO 221-413 Tight Side-Retention Snap Cradles at (-94.0, +/-21.0) ---
    # Verified against official WAGO 221-413 datasheet (18.7 mm wide x 18.6 mm deep x 8.4 mm tall):
    # Inner pocket 19.00 mm (Y) x 18.90 mm (X); twin flexing cantilever side clips (1.60 mm thick x 9.0 mm long)
    # rising to Z = 26.0 + 9.30 = 35.30 mm with 0.65 mm inward catch lips (flat underside at Z = 34.50 mm,
    # 45-deg top lead-in bevel 34.65..35.30 mm): lip-to-lip gap = 17.70 mm -> 0.50 mm/side positive mechanical
    # catch over the 8.4 mm clear outer polycarbonate wall while leaving all 3 orange levers 100% open!
    w_hy = WAGO_POCKET_WIDTH_Y_MM * 0.5   # 9.50 mm
    w_hx = WAGO_POCKET_DEPTH_X_MM * 0.5   # 9.45 mm
    clip_t = WAGO_CLIP_THICKNESS_MM       # 1.60 mm
    clip_len_x = WAGO_CLIP_LENGTH_X_MM    # 9.00 mm
    lip_in = WAGO_CLIP_LIP_IN_MM          # 0.65 mm
    y_in = w_hy                           # 9.50 mm
    y_out = w_hy + clip_t                 # 11.10 mm
    y_lip = y_in - lip_in                 # 8.85 mm
    z_lip_bot = z1 + WAGO_CLIP_LIP_Z_REL_MM  # 34.50 mm (+8.50 mm above deck floor)
    z_lip_top = z1 + WAGO_CLIP_TOP_Z_REL_MM  # 35.30 mm (+9.30 mm above deck floor)
    z_bevel_start = z_lip_top - lip_in       # 34.65 mm (45-deg top lead-in chamfer)
    clip_pts_pos_yz = [
        (y_in, z1 - 0.4),
        (y_out, z1 - 0.4),
        (y_out, z_lip_top),
        (y_in, z_lip_top),
        (y_lip, z_bevel_start),
        (y_lip, z_lip_bot),
        (y_in, z_lip_bot),
    ]
    clip_pts_neg_yz = [(-u, v) for (u, v) in reversed(clip_pts_pos_yz)]
    for w_center in (WAGO.pos_12v_center_mm, WAGO.gnd_center_mm):
        wx0, wy0 = w_center[0], w_center[1]
        backstop = box_bounds(
            wx0 - w_hx - 2.0,
            wx0 - w_hx,
            wy0 - y_out,
            wy0 + y_out,
            z1 - 0.4,
            z1 + 5.0,
        )
        stop_pos_y = box_bounds(
            wx0 + w_hx,
            wx0 + w_hx + 1.8,
            wy0 + w_hy - 2.4,
            wy0 + w_hy,
            z1 - 0.4,
            z1 + 4.0,
        )
        stop_neg_y = box_bounds(
            wx0 + w_hx,
            wx0 + w_hx + 1.8,
            wy0 - w_hy,
            wy0 - w_hy + 2.4,
            z1 - 0.4,
            z1 + 4.0,
        )
        yz_to_xyz = [
            [0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, wy0],
            [0.0, 1.0, 0.0, 0.0],
        ]
        clip_pos = polygon_extrude(clip_pts_pos_yz, wx0 - clip_len_x * 0.5, wx0 + clip_len_x * 0.5).transform(yz_to_xyz)
        clip_neg = polygon_extrude(clip_pts_neg_yz, wx0 - clip_len_x * 0.5, wx0 + clip_len_x * 0.5).transform(yz_to_xyz)
        adds.append(union_all([backstop, stop_pos_y, stop_neg_y, clip_pos, clip_neg]))

    # --- Front Nose Camera Mount Bolt Holes + Captive M3 Hex-Nut Traps at (CAMERA.mount_base_x_mm, +/-14) ---
    cam_x = CAMERA.mount_base_x_mm  # +96.0 mm
    for cy_bolt in (-14.0, 14.0):
        cutters.append(cyl(PRINT.m3_hole_d_mm * 0.5, 16.0, center=(cam_x, cy_bolt, (z0 + z1) * 0.5), segments=20))
        cutters.append(
            hex_prism(PRINT.m3_nut_af_mm + PRINT.fdm_clearance_mm, PRINT.m3_nut_h_mm + 0.3, center=(cam_x, cy_bolt, z0 + 1.2))
        )

    # --- 9 Clean Cable Pass-Through Bays (0.000000 mm^3 saddle/boss/standoff overlap) ---
    for _, cx, cy, sx, sy, rad in TOP_DECK_CABLE_OPENINGS:
        cutters.append(rounded_rect_extrude(sx, sy, rad, z0 - 2.0, z1 + 2.0).translate([cx, cy, 0.0]))

    # --- 7 Flush Harness Zip-Tie Anchors (cable bundles ONLY, zero zip ties on electronics) ---
    for _, zx, zy, zsx, zsy in TOP_DECK_ZIP_TIE_SLOTS:
        cutters.append(box(zsx, zsy, 12.0, center=(zx, zy, (z0 + z1) * 0.5)))

    return subtract_all(union_all(adds), cutters)


# ---------------------------------------------------------------------------
# 9 ZERO-DRIFT Reused Part Builders (Exact 1:1 Hexapod + Crab Claw Geometry)
# ---------------------------------------------------------------------------


def build_chassis_standoff_column() -> m3d.Manifold:
    """3. chassis_standoff_column_x8.stl (qty 8: 6 reused + 2 new): 40 mm octagonal load-bearing column."""
    h = CHASSIS.standoff_height_mm  # 40.0 mm
    r_mid = CHASSIS.standoff_outer_d_mm * 0.5  # 6.0 mm
    r_end = r_mid + 1.2  # 7.2 mm (14.4 mm OD flanges)

    shaft = cyl(r_mid, h, center=(0.0, 0.0, 0.0), segments=8)
    flange_top = cyl(r_end, 4.0, center=(0.0, 0.0, h * 0.5 - 2.0), segments=8)
    flange_bot = cyl(r_end, 4.0, center=(0.0, 0.0, -h * 0.5 + 2.0), segments=8)
    body = union_all([shaft, flange_top, flange_bot])
    bore = cyl(PRINT.m3_hole_d_mm * 0.5, h + 4.0, center=(0.0, 0.0, 0.0), segments=24)
    return body - bore


def build_battery_cradle_hatch() -> m3d.Manifold:
    """4. battery_cradle_hatch_x1.stl (qty 1, 100% REUSED): Underside cradle for KBT 12V 5200mAh pack.

    Exported in its exact local frame (centered at XY=(0, 0)) for zero drift against the printed hexapod hatch;
    assembled onto chassis_bottom_deck at (BATTERY.center_mm[0], BATTERY.center_mm[1], 0.0) = (-24.0, 0.0, 0.0).
    """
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

    ears: List[m3d.Manifold] = []
    bolt_holes: List[m3d.Manifold] = []
    for bx in (-40.5, 40.5):
        for by in (-12.0, 12.0):
            x_min = min(bx - 5.5, 0.0) if bx < 0 else inner_x * 0.5
            x_max = -inner_x * 0.5 if bx < 0 else bx + 5.5
            ears.append(box_bounds(x_min, x_max, by - 5.5, by + 5.5, z_top - 4.5, z_top))
            bolt_holes.append(cyl(PRINT.m3_hole_d_mm * 0.5, 12.0, center=(bx, by, z_top - 2.2), segments=20))

    body = union_all([outer, *ears])

    wire_cutouts = [
        box(4.0, 24.0, 10.0, center=(-18.0, 0.0, z_bot + 1.5)),
        box(4.0, 24.0, 10.0, center=(18.0, 0.0, z_bot + 1.5)),
        box_bounds(-48.0, -18.0, 18.5, 40.0, -39.0, z_top + 6.0),
        box_bounds(-48.0, -18.0, -40.0, -18.5, -39.0, z_top + 6.0),
        box_bounds(-12.0, 18.0, -50.0, 50.0, (z_bot + z_top) * 0.5 - 4.5, (z_bot + z_top) * 0.5 + 4.5),
    ]

    return subtract_all(body, [cavity, *bolt_holes, *wire_cutouts])


def build_camera_mount_32x32() -> m3d.Manifold:
    """5. camera_mount_32x32_x1.stl (qty 1, 100% REUSED): Top-mounted front nose bracket (-10 deg tilt).

    Local origin (0, 0, 0) mounts at (CAMERA.mount_base_x_mm, 0.0, 26.0) = (96.0, 0.0, 26.0), placing
    its built-in Ø9.6 mm rear semicircular notch at (-7.0, 0.0) directly around front standoff (89.0, 0.0).
    """
    flange = rounded_rect_extrude(14.0, 41.0, 3.0, 0.0, 4.5).translate([-1.0, 0.0, 0.0])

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

    cross_brace = box_bounds(3.5, 11.5, -20.5, 20.5, 4.0, 8.5)
    face_plate = box(4.2, 41.0, 38.0, center=(0.12, 0.0, 0.0))

    head_cutters: List[m3d.Manifold] = [
        box(14.0, CAMERA.lens_square_cutout_mm, CAMERA.lens_square_cutout_mm, center=(0.12, 0.0, 0.0)),
        box(14.0, CAMERA.lens_ear_slot_w_mm, CAMERA.lens_ear_slot_h_mm, center=(0.12, 0.0, 0.0)),
    ]
    hp = CAMERA.mount_pitch_mm * 0.5
    pilot_r = CAMERA.m2_pilot_d_mm * 0.5
    for dy in (-hp, hp):
        for dz in (-hp, hp):
            head_cutters.append(cyl(pilot_r, 14.0, center=(0.12, dy, dz), segments=20, axis="x"))

    cam_head = subtract_all(face_plate, head_cutters)
    cam_head = cam_head.rotate([0.0, CAMERA.tilt_down_deg, 0.0]).translate([10.0, 0.0, 25.0])

    support_frame = subtract_all(
        union_all([flange, arm_l, arm_r, cross_brace]),
        [box_bounds(-10.0, 6.0, -16.5, 16.5, 8.5, 48.0)],
    )
    body = union_all([support_frame, cam_head])

    mount_cutters = [
        cyl(PRINT.m3_hole_d_mm * 0.5, 14.0, center=(0.0, -14.0, 2.0), segments=20),
        cyl(PRINT.m3_hole_d_mm * 0.5, 14.0, center=(0.0, 14.0, 2.0), segments=20),
        cyl(4.8, 20.0, center=(-7.0, 0.0, 5.0), segments=32),
        box_bounds(-10.0, 4.5, -16.5, 16.5, 8.5, 48.0),
    ]
    return subtract_all(body, mount_cutters)


def build_coxa_clevis_bracket() -> m3d.Manifold:
    """6. coxa_clevis_bracket_x8.stl (qty 8: 6 reused + 2 new): Exact zero-drift dual-axis coxa clevis."""
    arm_t = 3.8
    z_top_in = SERVO.horn_front_outer_z_mm            # +18.95
    z_top_out = z_top_in + arm_t                      # +22.75
    z_bot_in = SERVO.horn_rear_outer_z_mm             # -17.55
    z_bot_out = z_bot_in - arm_t                      # -21.35
    r_boss = 11.8

    clr = PRINT.fdm_clearance_mm
    fx = KINEMATICS.l_coxa_mm  # 46.0
    s_x0 = fx - SERVO.width_mm * 0.5 - clr       # 33.39
    s_x1 = fx + SERVO.width_mm * 0.5 + clr       # 58.61
    s_z0 = -SERVO.shaft_from_front_mm - clr      # -10.36
    s_z1 = SERVO.shaft_from_rear_mm + clr        # +35.36

    top_arm = (
        cyl(r_boss, arm_t, center=(0.0, 0.0, (z_top_in + z_top_out) * 0.5), segments=32)
        + box_bounds(0.0, s_x0 - 0.4, -r_boss, r_boss, z_top_in, z_top_out)
    )
    bot_arm = (
        cyl(r_boss, arm_t, center=(0.0, 0.0, (z_bot_in + z_bot_out) * 0.5), segments=32)
        + box_bounds(0.0, s_x0 - 0.4, -r_boss, r_boss, z_bot_out, z_bot_in)
    )

    y_pos_in = SERVO.m2_top_z_mm                 # +16.40
    y_pos_out = y_pos_in + 2.25                  # +18.65
    y_neg_in = SERVO.m2_bot_z_mm                 # -15.60
    y_neg_out = y_neg_in - 1.65                  # -17.25

    wall = 3.8
    front_wall = 2.8
    spine = box_bounds(s_x0 - wall, s_x0, y_neg_out, y_pos_out, z_bot_out, s_z1)
    front_rib = box_bounds(s_x1, s_x1 + front_wall, y_neg_out, y_pos_out, s_z0 - 3.0, 32.5)
    floor = box_bounds(s_x0 - wall, s_x1 + front_wall, y_neg_out, y_pos_out, s_z0 - 3.0, s_z0)
    gusset_top = box_bounds(22.5, s_x0 - 0.4, -11.8, 11.8, z_top_in - 3.5, z_top_in + 0.5)
    gusset_bot = box_bounds(22.5, s_x0 - 0.4, -11.8, 11.8, z_bot_in - 0.5, z_bot_in + 3.5)

    plate_pos = box_bounds(s_x0 - wall, s_x1 + front_wall, y_pos_in, y_pos_out, s_z0 - 3.0, 32.5)
    plate_neg = box_bounds(s_x0 - wall, s_x1 + front_wall, y_neg_out, y_neg_in, s_z0 - 3.0, 10.75)

    body = union_all([top_arm, bot_arm, spine, front_rib, floor, gusset_top, gusset_bot, plate_pos, plate_neg])

    m2_r = PRINT.m2_hole_d_mm * 0.5
    cutters: List[m3d.Manifold] = [
        horn_cutouts((0.0, 0.0, (z_top_in + z_top_out) * 0.5), "z", recess_side=-1.0, arm_thickness=arm_t, is_front_horn=True),
        horn_cutouts((0.0, 0.0, (z_bot_in + z_bot_out) * 0.5), "z", recess_side=+1.0, arm_thickness=arm_t, is_front_horn=False),
        cyl(10.6, 44.0, center=(fx, 0.0, 0.0), segments=36, axis="y"),
        box_bounds(fx - 7.50, fx + 7.50, y_pos_in - 1.0, y_pos_out + 2.0, -10.0, 38.0),
        box_bounds(fx - 7.50, fx + 7.50, y_neg_out - 2.0, y_neg_in + 1.0, 0.0, 14.0),
        box_bounds(s_x0 - wall - 2.0, s_x0 + 2.0, -7.0, 7.0, -17.5, -14.2),
        box(6.0, 44.0, 6.0).rotate([0.0, 45.0, 0.0]).translate([s_x1 + 1.2, 0.0, s_z1 + 1.2]),
    ]

    for xs, ys in SERVO.m2_top_holes_xy_mm:
        hx = fx - ys
        hz = -xs
        cutters.append(cyl(m2_r, 8.0, center=(hx, (y_pos_in + y_pos_out) * 0.5, hz), segments=18, axis="y"))
        cutters.append(cyl(2.15, 2.0, center=(hx, y_pos_out + 0.2, hz), segments=18, axis="y"))
    for xs, ys in SERVO.m2_bot_holes_xy_mm:
        if xs > -20.0:
            hx = fx - ys
            hz = -xs
            cutters.append(cyl(m2_r, 8.0, center=(hx, (y_neg_in + y_neg_out) * 0.5, hz), segments=18, axis="y"))

    return subtract_all(body, cutters)


def build_femur_link() -> m3d.Manifold:
    """7. femur_link_x6.stl (qty 6, 100% REUSED): Exact zero-drift open-U femur link (L=78 mm)."""
    arm_t = 3.8
    y_pos_pad_in = SERVO.horn_front_outer_z_mm + 0.30
    y_neg_pad_in = SERVO.horn_rear_outer_z_mm - 0.30
    y_pos_clevis_in = y_pos_pad_in + 0.90
    y_pos_clevis_out = y_pos_clevis_in + arm_t
    y_neg_clevis_in = y_neg_pad_in - 1.60
    y_neg_clevis_out = y_neg_clevis_in - arm_t
    r_boss = 12.0
    r_horn_pad = 10.5
    arm_h = 22.0

    pos_pad_out = y_pos_pad_in + arm_t
    neg_pad_out = y_neg_pad_in - arm_t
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

    clr = PRINT.fdm_clearance_mm
    tx = KINEMATICS.l_femur_mm  # 78.0
    ts_x0 = tx - SERVO.shaft_from_rear_mm - clr
    ts_z0 = -SERVO.width_mm * 0.5 - clr
    ts_z1 = SERVO.width_mm * 0.5 + clr

    y_pos_in = SERVO.m2_top_z_mm
    y_pos_out = y_pos_in + 2.25
    y_neg_in = SERVO.m2_bot_z_mm
    y_neg_out = y_neg_in - 1.65

    yoke_x0 = 40.2
    yoke_pos = box_bounds(yoke_x0, ts_x0, y_pos_in, y_pos_clevis_out, ts_z0 - 2.6, ts_z1 + 2.6)
    yoke_neg = box_bounds(yoke_x0, ts_x0, y_neg_clevis_out, y_neg_in, ts_z0 - 2.6, ts_z1 + 2.6)
    rear_bridge = box_bounds(yoke_x0, ts_x0, y_neg_out, y_pos_out, ts_z0 - 2.6, ts_z1 + 2.6)
    top_rail = box_bounds(yoke_x0, 76.0, y_neg_out, y_pos_out, ts_z1, ts_z1 + 2.8)
    bot_rail = box_bounds(yoke_x0, 47.0, y_neg_out, y_pos_out, ts_z0 - 2.8, ts_z0)

    plate_pos = box_bounds(yoke_x0 + 0.2, 75.5, y_pos_in, y_pos_out, ts_z0 - 0.6, ts_z1 + 1.8)
    plate_pos_low_lip = box_bounds(55.0, 75.5, y_pos_in, y_pos_out, ts_z0 - 2.0, ts_z0 - 0.4)
    plate_neg = box_bounds(yoke_x0 + 0.2, 47.80, y_neg_out, y_neg_in, ts_z0 - 0.6, ts_z1 + 0.6)

    body = union_all([pos_arm, neg_arm, yoke_pos, yoke_neg, rear_bridge, top_rail, bot_rail, plate_pos, plate_pos_low_lip, plate_neg])

    m2_r = PRINT.m2_hole_d_mm * 0.5
    cutters: List[m3d.Manifold] = [
        cyl(r_horn_pad - 0.1, 4.0, center=(0.0, pos_pad_out + 2.0, 0.0), segments=32, axis="y"),
        cyl(r_horn_pad - 0.1, 4.0, center=(0.0, neg_pad_out - 2.0, 0.0), segments=32, axis="y"),
        horn_cutouts((0.0, (y_pos_pad_in + pos_pad_out) * 0.5, 0.0), "y", recess_side=-1.0, arm_thickness=arm_t, is_front_horn=True),
        horn_cutouts((0.0, (neg_pad_out + y_neg_pad_in) * 0.5, 0.0), "y", recess_side=+1.0, arm_thickness=arm_t, is_front_horn=False),
        cyl(10.6, 44.0, center=(tx, 0.0, 0.0), segments=36, axis="y"),
        box_bounds(tx - 35.5, tx + 11.0, y_pos_in - 1.0, y_pos_out + 2.0, -7.50, 7.50),
        box_bounds(yoke_x0 - 2.0, ts_x0 + 2.0, -8.5, 8.5, -6.5, 6.5),
        rounded_rect_extrude(17.0, 10.0, 3.0, -28.0, 28.0).rotate([90.0, 0.0, 0.0]).translate([23.0, 0.0, 0.0]),
    ]

    for xs, ys in SERVO.m2_top_holes_xy_mm:
        hx = tx + xs
        hz = -ys
        cutters.append(cyl(m2_r, 8.0, center=(hx, (y_pos_in + y_pos_out) * 0.5, hz), segments=18, axis="y"))
        cutters.append(cyl(2.15, 2.0, center=(hx, y_pos_out, hz), segments=18, axis="y"))
    for xs, ys in SERVO.m2_bot_holes_xy_mm:
        if xs < -20.0:
            hx = tx + xs
            hz = -ys
            cutters.append(cyl(m2_r, 8.0, center=(hx, (y_neg_in + y_neg_out) * 0.5, hz), segments=18, axis="y"))

    return subtract_all(body, cutters)


def build_tibia_link() -> m3d.Manifold:
    """8. tibia_link_x6.stl (qty 6, 100% REUSED): Exact zero-drift tapered truss tibia link."""
    arm_t = 3.8
    y_pos_in = SERVO.horn_front_outer_z_mm
    y_pos_out = y_pos_in + arm_t
    y_neg_in = SERVO.horn_rear_outer_z_mm
    y_neg_out = y_neg_in - arm_t
    r_boss = 11.8

    pos_arm = (
        cyl(r_boss, arm_t, center=(0.0, (y_pos_in + y_pos_out) * 0.5, 0.0), segments=32, axis="y")
        + box_bounds(0.0, 32.0, y_pos_in, y_pos_out, -10.0, 10.0)
    )
    neg_arm = (
        cyl(r_boss, arm_t, center=(0.0, (y_neg_in + y_neg_out) * 0.5, 0.0), segments=32, axis="y")
        + box_bounds(0.0, 32.0, y_neg_out, y_neg_in, -10.0, 10.0)
    )

    sec_root = box_bounds(29.55, 32.05, y_neg_out, y_pos_out, -10.0, 10.0)
    sec_mid = box(2.5, 22.0, 16.0, center=(60.0, 0.0, 0.0))
    sec_ankle = cyl(7.4, 8.0, center=(90.0, 0.0, 0.0), segments=28, axis="x")
    strut_upper = m3d.Manifold.hull(sec_root + sec_mid)
    strut_lower = m3d.Manifold.hull(sec_mid + sec_ankle)

    body = union_all([pos_arm, neg_arm, strut_upper, strut_lower, sec_ankle])

    cutters: List[m3d.Manifold] = [
        horn_cutouts((0.0, (y_pos_in + y_pos_out) * 0.5, 0.0), "y", recess_side=-1.0, arm_thickness=arm_t, is_front_horn=True),
        horn_cutouts((0.0, (y_neg_in + y_neg_out) * 0.5, 0.0), "y", recess_side=+1.0, arm_thickness=arm_t, is_front_horn=False),
        box_bounds(-15.0, 29.5, y_neg_in, y_pos_in, -25.0, 25.0),
        rounded_rect_extrude(16.0, 12.0, 3.0, -25.0, 25.0).translate([45.0, 0.0, 0.0]),
        rounded_rect_extrude(14.0, 7.0, 2.5, -25.0, 25.0).translate([68.0, 0.0, 0.0]),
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
    """9. foot_boot_tpu_x6.stl (qty 6, 100% REUSED): Support-free conformal 95A TPU slip-on foot boot."""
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
    return boot_tibia.rotate([0.0, 90.0, 0.0]).translate([0.0, 0.0, x_floor_pad])


def _serrated_jaw_edge_pts(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    n_teeth: int,
    depth: float,
    inward_sign: float = 1.0,
) -> List[Tuple[float, float]]:
    """Build crisp trapezoidal anti-slip serrated tooth vertices along segment p0 -> p1."""
    x0, z0 = p0
    x1, z1 = p1
    dx, dz = x1 - x0, z1 - z0
    seg_len = math.hypot(dx, dz)
    tx, tz = dx / seg_len, dz / seg_len
    nx, nz = -tz * inward_sign, tx * inward_sign
    pts: List[Tuple[float, float]] = [(x0, z0)]
    pitch = seg_len / float(n_teeth)
    for i in range(n_teeth):
        s_base = i * pitch
        for frac, h_mul in ((0.14, 0.0), (0.32, 1.0), (0.64, 1.0), (0.82, 0.0)):
            s = s_base + frac * pitch
            pts.append((x0 + tx * s + nx * (depth * h_mul), z0 + tz * s + nz * (depth * h_mul)))
    pts.append((x1, z1))
    return pts


def build_claw_femur_fixed_jaw() -> m3d.Manifold:
    """10. claw_femur_fixed_jaw_x2.stl (qty 2, 100% REUSED): Exact zero-drift CL/CR crab femur + upper fixed jaw."""
    arm_t = 3.8
    y_pos_pad_in = SERVO.horn_front_outer_z_mm + 0.30
    y_neg_pad_in = SERVO.horn_rear_outer_z_mm - 0.30
    y_pos_clevis_in = y_pos_pad_in + 0.90
    y_pos_clevis_out = y_pos_clevis_in + arm_t
    y_neg_clevis_in = y_neg_pad_in - 1.60
    y_neg_clevis_out = y_neg_clevis_in - arm_t
    r_boss = 12.0
    r_horn_pad = 10.5
    arm_h = 22.0
    pos_pad_out = y_pos_pad_in + arm_t
    neg_pad_out = y_neg_pad_in - arm_t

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

    clr = PRINT.fdm_clearance_mm
    tx = KINEMATICS.l_femur_mm  # 78.0
    ts_x0 = tx - SERVO.shaft_from_rear_mm - clr
    ts_z0 = -SERVO.width_mm * 0.5 - clr
    ts_z1 = SERVO.width_mm * 0.5 + clr

    y_pos_in = SERVO.m2_top_z_mm
    y_pos_out = y_pos_in + 2.25
    y_neg_in = SERVO.m2_bot_z_mm
    y_neg_out = y_neg_in - 1.65

    yoke_x0 = 40.2
    yoke_pos = box_bounds(yoke_x0, ts_x0, y_pos_in, y_pos_clevis_out, ts_z0 - 2.6, ts_z1 + 2.6)
    yoke_neg = box_bounds(yoke_x0, ts_x0, y_neg_clevis_out, y_neg_in, ts_z0 - 2.6, ts_z1 + 2.6)
    rear_bridge = box_bounds(yoke_x0, ts_x0, y_neg_out, y_pos_out, ts_z0 - 2.6, ts_z1 + 2.6)
    top_rail = box_bounds(yoke_x0, 76.0, y_neg_out, y_pos_out, ts_z1, ts_z1 + 2.8)
    bot_rail = box_bounds(yoke_x0, 47.0, y_neg_out, y_pos_out, ts_z0 - 2.8, ts_z0)
    plate_pos = box_bounds(yoke_x0 + 0.2, 75.5, y_pos_in, y_pos_out, ts_z0 - 0.6, ts_z1 + 1.8)
    plate_pos_low_lip = box_bounds(55.0, 75.5, y_pos_in, y_pos_out, ts_z0 - 2.0, ts_z0 - 0.4)
    plate_neg = box_bounds(yoke_x0 + 0.2, 47.80, y_neg_out, y_neg_in, ts_z0 - 0.6, ts_z1 + 0.6)

    jaw_root_taper = m3d.Manifold.hull(
        box_bounds(62.0, 75.5, y_neg_out + 0.2, y_pos_out - 0.2, ts_z1 + 0.4, ts_z1 + 4.8)
        + box_bounds(82.0, 88.5, -10.0, 10.0, ts_z1 + 0.4, ts_z1 + 8.5)
    )

    teeth_pts = _serrated_jaw_edge_pts((100.0, 16.5), (136.5, 6.2), n_teeth=5, depth=2.1, inward_sign=-1.0)
    tip_beak = [
        (138.6, 3.0),
        (140.7, 3.4),
        (142.0, 5.0),
        (142.0, 7.2),
        (140.5, 10.0),
    ]
    dorsal_pts = [
        (135.5, 16.2),
        (126.5, 22.8),
        (114.5, 27.6),
        (99.5, 29.0),
        (85.5, 26.8),
        (73.5, 21.6),
        (64.0, 17.6),
        (64.0, ts_z1 + 0.2),
        (89.0, ts_z1 + 0.2),
        (94.5, 14.8),
    ]
    jaw_blade = polygon_extrude(teeth_pts + tip_beak + dorsal_pts, -10.0, 10.0).rotate([90.0, 0.0, 0.0])

    win_xz = [
        (93.5, 20.0),
        (118.5, 15.0),
        (121.5, 17.0),
        (116.5, 21.8),
        (102.0, 24.4),
        (91.5, 23.0),
    ]
    jaw_window = polygon_extrude(win_xz, -14.0, 14.0).rotate([90.0, 0.0, 0.0])

    body = union_all([
        pos_arm,
        neg_arm,
        yoke_pos,
        yoke_neg,
        rear_bridge,
        top_rail,
        bot_rail,
        plate_pos,
        plate_pos_low_lip,
        plate_neg,
        jaw_root_taper,
        jaw_blade,
    ])

    m2_r = PRINT.m2_hole_d_mm * 0.5
    cutters: List[m3d.Manifold] = [
        cyl(r_horn_pad - 0.1, 4.0, center=(0.0, pos_pad_out + 2.0, 0.0), segments=32, axis="y"),
        cyl(r_horn_pad - 0.1, 4.0, center=(0.0, neg_pad_out - 2.0, 0.0), segments=32, axis="y"),
        horn_cutouts((0.0, (y_pos_pad_in + pos_pad_out) * 0.5, 0.0), "y", recess_side=-1.0, arm_thickness=arm_t, is_front_horn=True),
        horn_cutouts((0.0, (neg_pad_out + y_neg_pad_in) * 0.5, 0.0), "y", recess_side=+1.0, arm_thickness=arm_t, is_front_horn=False),
        cyl(10.6, 44.0, center=(tx, 0.0, 0.0), segments=36, axis="y"),
        box_bounds(tx - 35.5, tx + 11.0, y_pos_in - 1.0, y_pos_out + 2.0, -7.50, 7.50),
        box_bounds(yoke_x0 - 2.0, ts_x0 + 2.0, -8.5, 8.5, -6.5, 6.5),
        rounded_rect_extrude(17.0, 10.0, 3.0, -28.0, 28.0).rotate([90.0, 0.0, 0.0]).translate([23.0, 0.0, 0.0]),
        jaw_window,
    ]
    for xs, ys in SERVO.m2_top_holes_xy_mm:
        hx = tx + xs
        hz = -ys
        cutters.append(cyl(m2_r, 8.0, center=(hx, (y_pos_in + y_pos_out) * 0.5, hz), segments=18, axis="y"))
        cutters.append(cyl(2.15, 2.0, center=(hx, y_pos_out, hz), segments=18, axis="y"))
    for xs, ys in SERVO.m2_bot_holes_xy_mm:
        if xs < -20.0:
            hx = tx + xs
            hz = -ys
            cutters.append(cyl(m2_r, 8.0, center=(hx, (y_neg_in + y_neg_out) * 0.5, hz), segments=18, axis="y"))

    return subtract_all(body, cutters)


def build_claw_moving_jaw() -> m3d.Manifold:
    """11. claw_moving_jaw_x2.stl (qty 2, 100% REUSED): Exact zero-drift opposing serrated lower crab jaw."""
    arm_t = 3.8
    y_pos_in = SERVO.horn_front_outer_z_mm
    y_pos_out = y_pos_in + arm_t
    y_neg_in = SERVO.horn_rear_outer_z_mm
    y_neg_out = y_neg_in - arm_t
    r_boss = 11.8

    pos_arm = (
        cyl(r_boss, arm_t, center=(0.0, (y_pos_in + y_pos_out) * 0.5, 0.0), segments=32, axis="y")
        + box_bounds(0.0, 32.5, y_pos_in, y_pos_out, -10.0, 10.0)
    )
    neg_arm = (
        cyl(r_boss, arm_t, center=(0.0, (y_neg_in + y_neg_out) * 0.5, 0.0), segments=32, axis="y")
        + box_bounds(0.0, 32.5, y_neg_out, y_neg_in, -10.0, 10.0)
    )

    sec_root = box_bounds(29.55, 32.5, y_neg_out, y_pos_out, -10.0, 10.0)
    sec_neck = box_bounds(35.0, 37.5, -10.0, 10.0, -9.0, 12.2)
    bridge = m3d.Manifold.hull(sec_root + sec_neck)

    teeth_upper = _serrated_jaw_edge_pts((58.5, 11.4), (31.5, 13.7), n_teeth=5, depth=2.0, inward_sign=-1.0)
    ventral_pts = [
        (30.5, -10.0),
        (40.0, -8.8),
        (50.0, -4.6),
        (58.0, 1.4),
        (62.8, 7.6),
        (64.0, 10.8),
        (63.2, 13.3),
        (61.0, 13.9),
        (59.4, 12.8),
    ]
    jaw_blade = polygon_extrude(ventral_pts + teeth_upper + [(30.5, 10.0)], -10.0, 10.0).rotate([90.0, 0.0, 0.0])

    win_xz = [
        (37.5, -4.2),
        (48.5, -0.4),
        (53.2, 4.6),
        (50.5, 7.8),
        (37.5, 8.2),
    ]
    jaw_window = polygon_extrude(win_xz, -14.0, 14.0).rotate([90.0, 0.0, 0.0])

    body = union_all([pos_arm, neg_arm, bridge, jaw_blade])

    cutters: List[m3d.Manifold] = [
        horn_cutouts((0.0, (y_pos_in + y_pos_out) * 0.5, 0.0), "y", recess_side=-1.0, arm_thickness=arm_t, is_front_horn=True),
        horn_cutouts((0.0, (y_neg_in + y_neg_out) * 0.5, 0.0), "y", recess_side=+1.0, arm_thickness=arm_t, is_front_horn=False),
        box_bounds(-15.0, 29.5, y_neg_in, y_pos_in, -25.0, 25.0),
        jaw_window,
    ]
    return subtract_all(body, cutters)


# ---------------------------------------------------------------------------
# 8 Hardware Visual Reference STL Builders (dist/hardware_stl/)
# ---------------------------------------------------------------------------


def build_hw_sts3215_servo() -> m3d.Manifold:
    """Visual Feetech STS3215 (1:345) servo body matching true asymmetric 29/32/35 mm ST3215.dxf geometry."""
    x0 = -SERVO.shaft_from_rear_mm   # -35.11
    x1 = SERVO.shaft_from_front_mm   # +10.11
    hy = SERVO.width_mm * 0.5        # 12.36

    mid_body = box_bounds(x0, x1, -hy, hy, -14.10, 14.90)
    top_m2_step = box_bounds(x0, -5.69, -hy, hy, 14.80, SERVO.m2_top_z_mm)
    sticker_boss = box_bounds(
        SERVO.sticker_boss_x_range_mm[0],
        SERVO.sticker_boss_x_range_mm[1],
        -SERVO.sticker_boss_half_y_mm,
        SERVO.sticker_boss_half_y_mm,
        SERVO.m2_top_z_mm - 0.10,
        SERVO.sticker_boss_z_mm,
    )
    bot_m2_step = box_bounds(x0, -5.69, -hy, hy, SERVO.m2_bot_z_mm, -14.00)
    wire_block = box_bounds(
        SERVO.wire_block_x_range_mm[0],
        SERVO.wire_block_x_range_mm[1],
        -SERVO.wire_block_half_y_mm,
        SERVO.wire_block_half_y_mm,
        SERVO.wire_block_z_mm,
        SERVO.m2_bot_z_mm + 0.10,
    )
    front_collar = cyl(4.5, 2.2, center=(0.0, 0.0, 15.80), segments=28)
    spline = cyl(SERVO.spline_od_mm * 0.5, 4.4, center=(0.0, 0.0, 16.90), segments=25)
    idler_boss = cyl(3.025, 1.6, center=(0.0, 0.0, -14.70), segments=24)
    solid = union_all([mid_body, top_m2_step, sticker_boss, bot_m2_step, wire_block, front_collar, spline, idler_boss])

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
    for mx, my in SERVO.m2_top_holes_xy_mm:
        cutters.append(cyl(0.95, 3.0, center=(mx, my, SERVO.m2_top_z_mm - 1.0), segments=14))
    for mx, my in SERVO.m2_bot_holes_xy_mm:
        cutters.append(cyl(0.95, 3.0, center=(mx, my, SERVO.m2_bot_z_mm + 1.0), segments=14))
    return subtract_all(solid, cutters)


def build_hw_sts3215_horn() -> m3d.Manifold:
    """Visual Ø19.95 x 2.5 mm aluminum disc horn with 4x M3 threaded holes on Ø14.0 mm PCD (axis along +Z)."""
    disc = cyl(19.95 * 0.5, SERVO.horn_thickness_mm, center=(0.0, 0.0, 0.0), segments=32)
    hub = cyl(4.5, SERVO.horn_thickness_mm + 0.6, center=(0.0, 0.0, -0.3), segments=24)
    cutters = [cyl(1.6, 8.0, center=(0.0, 0.0, 0.0), segments=16)]
    for k in range(4):
        ang = math.radians(45.0 + 90.0 * k)
        cutters.append(
            cyl(1.5, 8.0, center=(SERVO.horn_pcd_mm * 0.5 * math.cos(ang), SERVO.horn_pcd_mm * 0.5 * math.sin(ang), 0.0), segments=16)
        )
    return subtract_all(disc + hub, cutters)


def build_hw_rpi5() -> m3d.Manifold:
    """Visual bare Raspberry Pi 5 (85 x 56 x 16 mm, no active cooler), centered at origin."""
    pcb = rounded_rect_extrude(RPI5.length_mm, RPI5.width_mm, 3.0, -8.0, -6.4)
    eth = box_bounds(23.0, 44.0, -25.5, -10.0, -6.8, 7.1)
    usb3 = box_bounds(26.0, 44.0, -6.5, 6.5, -6.8, 8.0)
    usb2 = box_bounds(26.0, 44.0, 11.5, 24.5, -6.8, 8.0)
    gpio = box_bounds(-35.5, 15.5, 21.9, 27.1, -6.8, 2.1)
    usb_c = box_bounds(-35.8, -26.8, -28.0, -21.0, -6.8, -3.0)
    hdmi0 = box_bounds(-20.0, -13.4, -28.0, -21.5, -6.8, -3.3)
    hdmi1 = box_bounds(-6.5, 0.1, -28.0, -21.5, -6.8, -3.3)
    mipi = box_bounds(5.5, 13.5, -23.0, -8.0, -6.8, -1.0)
    pwr_btn = box_bounds(-42.5, -39.5, -22.8, -19.2, -6.8, -3.7)
    pcie_ffc = box_bounds(-41.0, -35.0, -12.5, 3.5, -6.8, -2.1)
    sd_slot = box_bounds(-43.0, -33.0, -6.0, 6.0, -8.0, -6.6)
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
    """Visual KLUNOXJ 12V->5V potted buck converter (46 x 32 x 18 mm + 56.0 mm pitch ears), centered at origin."""
    body = rounded_rect_extrude(BUCK.length_mm, BUCK.width_mm, 2.5, -BUCK.height_mm * 0.5, BUCK.height_mm * 0.5)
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
    """Visual WAGO 221-413 3-port lever connector matching official datasheet (18.6 x 18.7 x 8.4 mm).

    Centered at origin: X in [-9.30, +9.30], Y in [-9.35, +9.35], Z in [-4.20, +4.20].
    Outer transparent polycarbonate walls rise to Z = +4.20 (flush with closed recessed orange levers).
    """
    # Base floor + outer clear polycarbonate perimeter walls rising to +4.20 mm (8.40 mm total height)
    base = box(18.6, 18.7, 5.8, center=(0.0, 0.0, -1.30))
    wall_l = box_bounds(-9.30, 9.30, 8.20, 9.35, -4.20, 4.20)
    wall_r = box_bounds(-9.30, 9.30, -9.35, -8.20, -4.20, 4.20)
    levers = [box(10.0, 4.2, 2.5, center=(-1.5, ly, 2.95)) for ly in (-5.4, 0.0, 5.4)]
    return union_all([base, wall_l, wall_r, *levers])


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
# Metadata, Reuse Mapping & Exact Assembled 3D Transforms
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrintablePartDef:
    part_id: str
    name: str
    qty: int
    reused_qty: int   # Pieces already printed from hexapod + crab claws
    new_qty: int      # New pieces to print for 24-DOF crab upgrade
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
        "Chassis Bottom Deck (24-DOF Carapace)",
        qty=1,
        reused_qty=0,
        new_qty=1,
        builder=build_chassis_bottom_deck,
        density_g_cm3=PRINT.petg_effective_density_g_cm3,
        material="PETG (or PLA+)",
        infill_pct=40,
        print_orientation="Flat bottom-down on build plate",
        supports="Organic / Tree (nut pockets & bores)",
        color_hex="#2d3748",
        notes="Elongated 234x152 mm lower carapace deck with 8 exact asymmetric ST3215.dxf wire-side (-Z) M2-bolted coxa seats, 8 symmetric standoff nut traps, KBT battery bay at X=-24 mm with symmetric rear corner wire reliefs, and balanced vent slots.",
    ),
    PrintablePartDef(
        "chassis_top_deck",
        "Chassis Top Deck (24-DOF Carapace)",
        qty=1,
        reused_qty=0,
        new_qty=1,
        builder=build_chassis_top_deck,
        density_g_cm3=PRINT.petg_effective_density_g_cm3,
        material="PETG (or PLA+)",
        infill_pct=40,
        print_orientation="Flat top-up on build plate",
        supports="Organic / Tree (underside seats)",
        color_hex="#334155",
        notes="Elongated 234x152 mm serviceable top-down electronics deck with 32x recessed top M2 coxa screw bores, 8 symmetric standoffs, Pi 5 4x M2.5 blind heat-set bosses, Waveshare 4x SO-ARM101 Ø5.00 mm blind teardrops, KLUNOXJ Buck +2 mm bed + 2x M3 blind bosses, 2x WAGO 221-413 tight side-retention snap cradles (0.50 mm/side catch lip, 100% open levers), and front nose 32x32 camera seat at X=+96 mm.",
    ),
    PrintablePartDef(
        "chassis_standoff_column",
        "Chassis Standoff Column",
        qty=8,
        reused_qty=6,
        new_qty=2,
        builder=build_chassis_standoff_column,
        density_g_cm3=PRINT.petg_effective_density_g_cm3,
        material="PETG (or PLA+)",
        infill_pct=40,
        print_orientation="Upright on flange end",
        supports="Organic / Tree (top flange lip)",
        color_hex="#64748b",
        notes="40 mm octagonal load-bearing column (exact zero-drift hexapod part: reuse 6 from hexapod + print 2 new).",
    ),
    PrintablePartDef(
        "coxa_clevis_bracket",
        "Coxa Dual-Axis Clevis Bracket",
        qty=8,
        reused_qty=6,
        new_qty=2,
        builder=build_coxa_clevis_bracket,
        density_g_cm3=PRINT.petg_effective_density_g_cm3,
        material="PETG (or PLA+)",
        infill_pct=40,
        print_orientation="Flat spine or side down (strong grain)",
        supports="Organic / Tree (dual clevis & side plates)",
        color_hex="#0284c7",
        notes="Double-shear coxa clevis with open-top 6x M2 femur servo cradle (exact zero-drift hexapod part: reuse 6 for walking legs + print 2 new for CL/CR claws).",
    ),
    PrintablePartDef(
        "femur_link",
        "Walking Leg Femur Link (78 mm)",
        qty=6,
        reused_qty=6,
        new_qty=0,
        builder=build_femur_link,
        density_g_cm3=PRINT.petg_effective_density_g_cm3,
        material="PETG (or PLA+)",
        infill_pct=40,
        print_orientation="Side arm flat on build plate",
        supports="Organic / Tree (upper clevis & side plates)",
        color_hex="#38bdf8",
        notes="Exact zero-drift hexapod femur link (reuse all 6 for FL/ML/RL/FR/MR/RR walking legs).",
    ),
    PrintablePartDef(
        "tibia_link",
        "Walking Leg Tibia Link (94 mm reach)",
        qty=6,
        reused_qty=6,
        new_qty=0,
        builder=build_tibia_link,
        density_g_cm3=PRINT.petg_effective_density_g_cm3,
        material="PETG (or PLA+)",
        infill_pct=40,
        print_orientation="Flat side down on build plate",
        supports="Organic / Tree (upper clevis & taper)",
        color_hex="#0ea5e9",
        notes="Exact zero-drift hexapod tibia link with blind axial M3 ankle insert pocket (reuse all 6).",
    ),
    PrintablePartDef(
        "foot_boot_tpu",
        "95A TPU Slip-On Foot Boot (+10 mm)",
        qty=6,
        reused_qty=6,
        new_qty=0,
        builder=build_foot_boot_tpu,
        density_g_cm3=PRINT.tpu_effective_density_g_cm3,
        material="95A TPU",
        infill_pct=20,
        print_orientation="Flat traction pad down on build plate (Z = 0)",
        supports="None (100% support-free, all overhangs <= 45 deg)",
        color_hex="#1e293b",
        notes="Exact zero-drift hexapod conformal 95A TPU foot boot (reuse all 6).",
    ),
    PrintablePartDef(
        "battery_cradle_hatch",
        "Battery Cradle Hatch",
        qty=1,
        reused_qty=1,
        new_qty=0,
        builder=build_battery_cradle_hatch,
        density_g_cm3=PRINT.petg_effective_density_g_cm3,
        material="PETG (or PLA+)",
        infill_pct=40,
        print_orientation="Flat base down on build plate",
        supports="Organic / Tree (mounting ears & slots)",
        color_hex="#1e293b",
        notes="Exact zero-drift hexapod underside battery cradle (reuse directly, bolts onto bottom deck at X=-24 mm).",
    ),
    PrintablePartDef(
        "camera_mount_32x32",
        "Front 32x32mm USB Camera Mount",
        qty=1,
        reused_qty=1,
        new_qty=0,
        builder=build_camera_mount_32x32,
        density_g_cm3=PRINT.petg_effective_density_g_cm3,
        material="PETG (or PLA+)",
        infill_pct=40,
        print_orientation="Mounting flange down on build plate",
        supports="Organic / Tree (tilted bezel & brace)",
        color_hex="#0f766e",
        notes="Exact zero-drift hexapod SO-ARM101 camera mount (reuse directly, bolts onto front nose at X=+96 mm between CL & CR).",
    ),
    PrintablePartDef(
        "claw_femur_fixed_jaw",
        "Crab Claw Femur + Upper Fixed Jaw",
        qty=2,
        reused_qty=2,
        new_qty=0,
        builder=build_claw_femur_fixed_jaw,
        density_g_cm3=PRINT.petg_effective_density_g_cm3,
        material="PETG (or PLA+)",
        infill_pct=40,
        print_orientation="Side arm flat on build plate",
        supports="Organic / Tree (clevis & jaw window)",
        color_hex="#dc2626",
        notes="Exact zero-drift serrated upper crab pincer jaw + femur link (reuse both printed crab claws on CL & CR).",
    ),
    PrintablePartDef(
        "claw_moving_jaw",
        "Crab Claw Lower Moving Jaw",
        qty=2,
        reused_qty=2,
        new_qty=0,
        builder=build_claw_moving_jaw,
        density_g_cm3=PRINT.petg_effective_density_g_cm3,
        material="PETG (or PLA+)",
        infill_pct=40,
        print_orientation="Flat side down on build plate",
        supports="Organic / Tree (clevis arms)",
        color_hex="#ef4444",
        notes="Exact zero-drift opposing serrated lower moving crab jaw (reuse both printed crab claws on CL & CR).",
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
    qx, qy, qz, qw = [float(x) for x in rot.as_quat()]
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
    """Canonical 12-step real-world assembly sequence for the 24-DOF Crab Robot."""
    return [
        {
            "step": 1,
            "title": "Pre-Assembly Prep & 24-Servo Centering",
            "subtitle": "Keep hexapod IDs 1-18 intact; flash 6 new claw STS3215 servos to IDs 19-21 (CL) and 22-24 (CR), center all 24 to 2048 (0 deg), and verify torque caps.",
            "camera_preset": "iso",
        },
        {
            "step": 2,
            "title": "Rear-Balanced Battery Bay (X = -24 mm)",
            "subtitle": "Bolt reused battery_cradle_hatch beneath elongated chassis_bottom_deck at X=-24 mm with 4x M3 captive nuts and strap in the KBT 12V 5200mAh Li-ion pack.",
            "camera_preset": "underside",
        },
        {
            "step": 3,
            "title": "8x Coxa Servos in Bottom Deck",
            "subtitle": "Bolt all 8 coxa STS3215 servos (walk IDs 1,4,7,10,13,16 + claw IDs 19,22) wire-side (-Z) down onto bottom deck seats with 32x M2x6/8 factory body screws.",
            "camera_preset": "top",
        },
        {
            "step": 4,
            "title": "8x Symmetric Standoffs & Bare Top Deck",
            "subtitle": "Install 8x chassis_standoff_column pillars, bolt bare chassis_top_deck with 8x M3x50 + washers, and drive all 32x top coxa M2x6/8 screws straight down before mounting electronics.",
            "camera_preset": "iso",
        },
        {
            "step": 5,
            "title": "Top-Down Electronics: Pi 5, Waveshare, Buck & WAGOs",
            "subtitle": "Heat-set 4x M2.5 (Pi 5) + 2x M3 (Buck) blind inserts, press 4x Waveshare brass standoffs into SO-ARM101 teardrops, snap 2x WAGO 221-413 into tight rear side-retention cradles, and bolt electronics.",
            "camera_preset": "electronics",
        },
        {
            "step": 6,
            "title": "Front Nose 32x32mm UVC Camera (X = +96 mm)",
            "subtitle": "Transfer reused camera_mount_32x32 onto front nose (96, +/-14) clearing front standoff (89, 0) in its built-in rear notch, looking straight ahead between CL and CR.",
            "camera_preset": "front",
        },
        {
            "step": 7,
            "title": "8x Coxa Clevis Sub-Assemblies (6 Walk + 2 Claw)",
            "subtitle": "Reuse 6 assembled hexapod coxa clevises and build 2 new coxa clevises for CL (ID 20) & CR (ID 23) with 6x M2x6 body screws each.",
            "camera_preset": "leg",
        },
        {
            "step": 8,
            "title": "Couple All 8 Coxas to Carapace",
            "subtitle": "Bolt all 8 coxa clevis brackets onto coxa front 25T & rear idler aluminum horns (4+4x M3x6 each).",
            "camera_preset": "leg",
        },
        {
            "step": 9,
            "title": "6x Walking Leg Femurs & Tibias + TPU Boots",
            "subtitle": "Reattach all 6 complete walking-leg femur + tibia + 95A TPU foot boot assemblies onto FL, ML, RL, FR, MR, and RR (IDs 1-18).",
            "camera_preset": "leg",
        },
        {
            "step": 10,
            "title": "Dual Front 3-DOF Crab Claws (CL & CR)",
            "subtitle": "Bolt reused claw_femur_fixed_jaw (IDs 21/24 jaw servos) and claw_moving_jaw onto CL & CR with 4+4x M3x6 dual-horn bolts.",
            "camera_preset": "front",
        },
        {
            "step": 11,
            "title": "24-Servo Linear Daisy-Chain Wiring",
            "subtitle": "Connect two unbroken linear bus chains: Port 1 (RL 7-9 -> ML 4-6 -> FL 1-3 -> CL 19-21) and Port 2 (RR 16-18 -> MR 13-15 -> FR 10-12 -> CR 22-24).",
            "camera_preset": "iso",
        },
        {
            "step": 12,
            "title": "Bench Power-Up, 24-Servo Scan & Stand Test",
            "subtitle": "Verify 5.05V on Buck USB-C before plugging Pi 5; run `walk.py --scan` (24/24 servos online), import hexapod IDs 1-18 calibration + center IDs 19-24, and run stand test.",
            "camera_preset": "iso",
        },
    ]


def _build_assembly_instances(
    printable_meta: Dict[str, Dict[str, Any]],
    hardware_meta: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Build exact 3D assembled instances for the full 24-DOF Crab Robot in canonical neutral pose."""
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

    # Step 2: Bottom Deck + Reused Battery Cradle Hatch (at X=-24) + KBT 12V Battery (at X=-24)
    add_inst(
        "chassis_bottom_deck_0",
        "chassis_bottom_deck",
        "Chassis Bottom Deck (24-DOF Carapace)",
        "printed",
        2,
        (0.0, 0.0, 0.0),
        I_rot,
        (0.0, 0.0, -35.0),
        "12x M3 captive hex nuts (8 standoffs + 4 battery bay)",
    )
    add_inst(
        "battery_cradle_hatch_0",
        "battery_cradle_hatch",
        "Battery Cradle Hatch (Reused, X=-24 mm)",
        "printed",
        2,
        (BATTERY.center_mm[0], BATTERY.center_mm[1], 0.0),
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
        "Secured by Velcro strap; bare leads routed up through rear battery bay (-84, 0)",
    )

    # Step 3: 8x Coxa STS3215 Servos + Front/Rear Horns in Bottom Deck
    for limb in LIMB_CONFIGS:
        r_hip = Rotation.from_euler("z", limb.mount_yaw_deg, degrees=True)
        rad_dir = r_hip.apply([1.0, 0.0, 0.0])
        add_inst(
            f"servo_coxa_{limb.name}",
            "sts3215_servo",
            f"{limb.name} Coxa Servo (ID {limb.coxa_id})",
            "hardware",
            3,
            limb.hip_pos_mm,
            r_hip,
            (rad_dir[0] * 28.0, rad_dir[1] * 28.0, -10.0),
            "8x M2x6/8 factory body screws (4x bottom deck + 4x top deck, recessed flush)",
            leg=limb.name,
            servo_id=limb.coxa_id,
        )
        add_inst(
            f"horn_coxa_top_{limb.name}",
            "sts3215_horn",
            f"{limb.name} Coxa 25T Aluminum Horn (ID {limb.coxa_id})",
            "hardware",
            8,
            (limb.hip_x_mm, limb.hip_y_mm, SERVO.horn_front_center_z_mm),
            r_hip,
            (rad_dir[0] * 48.0, rad_dir[1] * 48.0, 18.0),
            "1x M3x6 center shaft screw + 4x M3x6 horn bolts",
            leg=limb.name,
            servo_id=limb.coxa_id,
        )
        add_inst(
            f"horn_coxa_bot_{limb.name}",
            "sts3215_horn",
            f"{limb.name} Coxa Rear Idler Horn (ID {limb.coxa_id})",
            "hardware",
            8,
            (limb.hip_x_mm, limb.hip_y_mm, SERVO.horn_rear_center_z_mm),
            r_hip * Rotation.from_euler("x", 180.0, degrees=True),
            (rad_dir[0] * 48.0, rad_dir[1] * 48.0, -18.0),
            "1x M3x6 center idler screw + 4x M3x6 horn bolts",
            leg=limb.name,
            servo_id=limb.coxa_id,
        )

    # Step 4: 8x Symmetric Standoff Columns + Top Deck
    for idx, (sx, sy) in enumerate(CHASSIS.standoff_positions_mm):
        add_inst(
            f"chassis_standoff_{idx}",
            "chassis_standoff_column",
            f"Chassis Standoff Column #{idx + 1}",
            "printed",
            4,
            (sx, sy, 0.0),
            I_rot,
            (sx * 0.20, sy * 0.20, 18.0),
            "1x M3x50 through-bolt + M3 flat washer + M3 captive hex nut",
        )
    add_inst(
        "chassis_top_deck_0",
        "chassis_top_deck",
        "Chassis Top Deck (24-DOF Carapace)",
        "printed",
        4,
        (0.0, 0.0, 0.0),
        I_rot,
        (0.0, 0.0, 48.0),
        "8x M3x50 standoff bolts + 32x top coxa M2x6/8 screws",
    )

    # Step 5: Raspberry Pi 5, Waveshare Bus Servo Adapter, KLUNOXJ Buck, 2x WAGO 221-413
    add_inst(
        "rpi5_0",
        "rpi5",
        "Raspberry Pi 5",
        "hardware",
        5,
        RPI5.center_mm,
        Rotation.from_euler("z", RPI5.yaw_deg, degrees=True),
        (25.0, -5.0, 95.0),
        "4x M2.5x6 top screws into blind M2.5 heat-set inserts",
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
        "4x M2.5 top screws into brass standoffs pressed into SO-ARM101 Ø5.00 mm blind teardrops",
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
        "2x M3x6/8 top screws into blind M3 heat-set inserts on +2 mm raised bed",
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
        "Tight snap-in side-retention cradle (0.50 mm/side catch lip, 100% open top levers)",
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
        "Tight snap-in side-retention cradle (0.50 mm/side catch lip, 100% open top levers)",
    )

    # Step 6: Reused Front Nose 32x32mm Camera Mount + UVC Camera at X=+96 mm
    add_inst(
        "camera_mount_32x32_0",
        "camera_mount_32x32",
        "Front 32x32mm Camera Mount (Reused)",
        "printed",
        6,
        (CAMERA.mount_base_x_mm, 0.0, CHASSIS.top_deck_z_max_mm),
        I_rot,
        (65.0, 0.0, 22.0),
        "2x M3x10 screws + captive M3 nuts at (96, +/-14); clears front standoff (89, 0)",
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
        "4x PA2.0/M2 self-tapping motor screws into SO-ARM101 Ø1.95 mm pilot holes (-10 deg tilt)",
    )

    # Steps 7-10: All 8 Articulated Limbs (6 Walking Legs + 2 Front Claws) in Canonical Neutral Pose
    q_neutral_rad = crab_neutral_angles_rad()
    r_femur_servo_local = Rotation.from_matrix(
        np.array(
            [
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
                [-1.0, 0.0, 0.0],
            ]
        )
    )
    r_tibia_servo_local = Rotation.from_euler("x", -90.0, degrees=True)
    r_horn_pos_y = Rotation.from_euler("x", -90.0, degrees=True)
    r_horn_neg_y = Rotation.from_euler("x", 90.0, degrees=True)
    horn_front_offset = SERVO.horn_front_center_z_mm
    horn_rear_offset = SERVO.horn_rear_center_z_mm

    for idx, limb in enumerate(LIMB_CONFIGS):
        qc_deg = math.degrees(q_neutral_rad[3 * idx])
        qf_deg = math.degrees(q_neutral_rad[3 * idx + 1])
        qt_deg = math.degrees(q_neutral_rad[3 * idx + 2])
        is_claw = limb.role == "claw"

        p_coxa = np.array(limb.hip_pos_mm, dtype=np.float64)
        r_coxa = Rotation.from_euler("z", limb.mount_yaw_deg + qc_deg, degrees=True)
        rad_dir = r_coxa.apply([1.0, 0.0, 0.0])

        add_inst(
            f"coxa_clevis_{limb.name}",
            "coxa_clevis_bracket",
            f"{limb.name} Coxa Clevis Bracket",
            "printed",
            8,
            p_coxa,
            r_coxa,
            rad_dir * 65.0,
            "4+4x M3x6 horn bolts (front 25T horn + rear idler horn)",
            leg=limb.name,
        )

        p_femur = p_coxa + r_coxa.apply([KINEMATICS.l_coxa_mm, 0.0, 0.0])
        r_femur = r_coxa * Rotation.from_euler("y", -qf_deg, degrees=True)

        add_inst(
            f"servo_femur_{limb.name}",
            "sts3215_servo",
            f"{limb.name} Femur Servo (ID {limb.femur_id})",
            "hardware",
            7,
            p_femur,
            r_coxa * r_femur_servo_local,
            rad_dir * 68.0 + np.array([0.0, 0.0, 22.0]),
            "6x M2x6/8 body screws (4x +Y sticker + 2x -Y lower-front)",
            leg=limb.name,
            servo_id=limb.femur_id,
        )
        add_inst(
            f"horn_femur_front_{limb.name}",
            "sts3215_horn",
            f"{limb.name} Femur 25T Horn (ID {limb.femur_id})",
            "hardware",
            10 if is_claw else 9,
            p_femur + r_coxa.apply([0.0, horn_front_offset, 0.0]),
            r_coxa * r_horn_pos_y,
            rad_dir * 92.0,
            "1x M3x6 center shaft screw + 4x M3x6 horn bolts",
            leg=limb.name,
            servo_id=limb.femur_id,
        )
        add_inst(
            f"horn_femur_rear_{limb.name}",
            "sts3215_horn",
            f"{limb.name} Femur Rear Idler (ID {limb.femur_id})",
            "hardware",
            10 if is_claw else 9,
            p_femur + r_coxa.apply([0.0, horn_rear_offset, 0.0]),
            r_coxa * r_horn_neg_y,
            rad_dir * 92.0,
            "1x M3x6 center idler screw + 4x M3x6 horn bolts",
            leg=limb.name,
            servo_id=limb.femur_id,
        )

        femur_part_id = "claw_femur_fixed_jaw" if is_claw else "femur_link"
        femur_label = f"{limb.name} Claw Femur + Upper Jaw" if is_claw else f"{limb.name} Femur Link"
        add_inst(
            f"{femur_part_id}_{limb.name}",
            femur_part_id,
            femur_label,
            "printed",
            10 if is_claw else 9,
            p_femur,
            r_femur,
            rad_dir * 105.0 + np.array([0.0, 0.0, 12.0]),
            "4+4x M3x6 horn bolts",
            leg=limb.name,
        )

        p_tibia = p_femur + r_femur.apply([KINEMATICS.l_femur_mm, 0.0, 0.0])
        r_tibia = r_femur * Rotation.from_euler("y", -qt_deg, degrees=True)

        distal_servo_role = "Jaw" if is_claw else "Tibia"
        add_inst(
            f"servo_tibia_{limb.name}",
            "sts3215_servo",
            f"{limb.name} {distal_servo_role} Servo (ID {limb.tibia_id})",
            "hardware",
            10 if is_claw else 9,
            p_tibia,
            r_femur * r_tibia_servo_local,
            rad_dir * 115.0 + np.array([0.0, 0.0, 18.0]),
            "6x M2x6/8 body screws (4x +Y sticker + 2x -Y rear wire side)",
            leg=limb.name,
            servo_id=limb.tibia_id,
        )
        add_inst(
            f"horn_tibia_front_{limb.name}",
            "sts3215_horn",
            f"{limb.name} {distal_servo_role} 25T Horn (ID {limb.tibia_id})",
            "hardware",
            10 if is_claw else 9,
            p_tibia + r_femur.apply([0.0, horn_front_offset, 0.0]),
            r_femur * r_horn_pos_y,
            rad_dir * 135.0,
            "1x M3x6 center shaft screw + 4x M3x6 horn bolts",
            leg=limb.name,
            servo_id=limb.tibia_id,
        )
        add_inst(
            f"horn_tibia_rear_{limb.name}",
            "sts3215_horn",
            f"{limb.name} {distal_servo_role} Rear Idler (ID {limb.tibia_id})",
            "hardware",
            10 if is_claw else 9,
            p_tibia + r_femur.apply([0.0, horn_rear_offset, 0.0]),
            r_femur * r_horn_neg_y,
            rad_dir * 135.0,
            "1x M3x6 center idler screw + 4x M3x6 horn bolts",
            leg=limb.name,
            servo_id=limb.tibia_id,
        )

        if is_claw:
            add_inst(
                f"claw_moving_jaw_{limb.name}",
                "claw_moving_jaw",
                f"{limb.name} Moving Lower Jaw",
                "printed",
                10,
                p_tibia,
                r_tibia,
                rad_dir * 145.0 + np.array([0.0, 0.0, -12.0]),
                "4+4x M3x6 horn bolts",
                leg=limb.name,
            )
        else:
            add_inst(
                f"tibia_link_{limb.name}",
                "tibia_link",
                f"{limb.name} Tibia Link",
                "printed",
                9,
                p_tibia,
                r_tibia,
                rad_dir * 145.0 + np.array([0.0, 0.0, -18.0]),
                "4+4x M3x6 horn bolts",
                leg=limb.name,
            )
            r_foot_boot_local = Rotation.from_euler("y", -90.0, degrees=True)
            p_foot_boot = p_tibia + r_tibia.apply([KINEMATICS.l_tibia_mm, 0.0, 0.0])
            add_inst(
                f"foot_boot_tpu_{limb.name}",
                "foot_boot_tpu",
                f"{limb.name} 95A TPU Foot Boot",
                "printed",
                9,
                p_foot_boot,
                r_tibia * r_foot_boot_local,
                rad_dir * 165.0 + np.array([0.0, 0.0, -34.0]),
                "Slip-on 95A TPU foot boot + 1x M3x10/12 SHCS into tibia ankle M3 heat-set insert",
                leg=limb.name,
            )

    return instances


# ---------------------------------------------------------------------------
# Programmatic Clearances, Zero-Drift Verification & Strict CSG Audit
# ---------------------------------------------------------------------------


def verify_clearances() -> Dict[str, float]:
    """Programmatically verify positive 2D SAT separation between key hardware envelopes."""
    results: Dict[str, float] = {}

    def oriented_rect_corners(cx: float, cy: float, x0: float, x1: float, y0: float, y1: float, yaw_deg: float) -> np.ndarray:
        rad = math.radians(yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
        rot = np.array([[c, -s], [s, c]])
        return (pts @ rot.T) + np.array([cx, cy])

    def polygons_min_distance(poly_a: np.ndarray, poly_b: np.ndarray) -> float:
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
    for limb in LIMB_CONFIGS:
        servo_polys[limb.name] = oriented_rect_corners(
            limb.hip_x_mm,
            limb.hip_y_mm,
            -SERVO.shaft_from_rear_mm,
            SERVO.shaft_from_front_mm,
            -SERVO.width_mm * 0.5,
            SERVO.width_mm * 0.5,
            limb.mount_yaw_deg,
        )

    min_servo_gap = 1e9
    names = list(servo_polys.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            min_servo_gap = min(min_servo_gap, polygons_min_distance(servo_polys[names[i]], servo_polys[names[j]]))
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
            -9.30, 9.30, -9.35, 9.35, 0.0,
        ),
        "wago_gnd": oriented_rect_corners(
            WAGO.gnd_center_mm[0], WAGO.gnd_center_mm[1],
            -9.30, 9.30, -9.35, 9.35, 0.0,
        ),
        "camera_mount": oriented_rect_corners(
            CAMERA.mount_base_x_mm, 0.0, -8.0, 15.5, -20.5, 20.5, 0.0,
        ),
    }
    min_elec_gap = 1e9
    e_names = list(elec_polys.keys())
    for i in range(len(e_names)):
        for j in range(i + 1, len(e_names)):
            min_elec_gap = min(min_elec_gap, polygons_min_distance(elec_polys[e_names[i]], elec_polys[e_names[j]]))
    results["min_top_deck_electronics_gap_mm"] = round(min_elec_gap, 3)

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


# Exact zero-drift baselines for all 9 reused parts (from reference hexapod + claw prints)
REUSED_STL_BASELINES: Dict[str, Tuple[str, float, Tuple[float, float, float]]] = {
    # crab_filename: (ref_relative_hint, volume_cm3, (ext_x, ext_y, ext_z))
    "coxa_clevis_bracket_x8.stl": ("hexapod:coxa_clevis_bracket_x6.stl", 23.426845, (73.21, 35.9, 56.71)),
    "femur_link_x6.stl": ("hexapod:femur_link_x6.stl", 14.561697, (88.0, 47.2, 30.82)),
    "tibia_link_x6.stl": ("hexapod:tibia_link_x6.stl", 29.357927, (105.8, 44.1, 23.6)),
    "foot_boot_tpu_x6.stl": ("hexapod:foot_boot_tpu_x6.stl", 6.465645, (24.8, 24.8, 24.0)),
    "chassis_standoff_column_x8.stl": ("hexapod:chassis_standoff_column_x6.stl", 4.072319, (14.4, 14.4, 40.0)),
    "battery_cradle_hatch_x1.stl": ("hexapod:battery_cradle_hatch_x1.stl", 27.694874, (92.0, 62.6, 20.5)),
    "camera_mount_32x32_x1.stl": ("hexapod:camera_mount_32x32_x1.stl", 9.178165, (23.485589, 41.0, 44.055172)),
    "claw_femur_fixed_jaw_x2.stl": ("claw:claw_femur_fixed_jaw_x2.stl", 31.657575, (154.0, 47.2, 44.41)),
    "claw_moving_jaw_x2.stl": ("claw:claw_moving_jaw_x2.stl", 17.863203, (75.8, 44.1, 27.327183)),
}


def verify_reused_stl_zero_drift(
    project_root: Path,
    ref_hexapod_stl_dir: Optional[Path] = None,
    ref_claw_stl_dir: Optional[Path] = None,
    tol: float = 1e-4,
) -> Dict[str, Dict[str, float]]:
    """Verify exact zero drift (volume & extents within `tol`) on all 9 reused printable STLs."""
    stl_dir = project_root / "dist" / "stl"
    report: Dict[str, Dict[str, float]] = {}

    for filename, (hint, exp_vol, exp_ext) in REUSED_STL_BASELINES.items():
        path = stl_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing reused printable STL: {path}")
        tm = trimesh.load(path, force="mesh")
        if not isinstance(tm, trimesh.Trimesh) or not tm.is_watertight:
            raise RuntimeError(f"Reused STL is not watertight: {filename}")

        actual_vol = float(tm.volume) * 1e-3
        actual_ext = np.asarray(tm.extents, dtype=np.float64)

        # If reference directories exist on disk, compare directly against reference STL files too
        src_kind, ref_name = hint.split(":", 1)
        ref_dir = ref_hexapod_stl_dir if src_kind == "hexapod" else ref_claw_stl_dir
        if ref_dir is not None and (ref_dir / ref_name).exists():
            ref_tm = trimesh.load(ref_dir / ref_name, force="mesh")
            exp_vol = float(ref_tm.volume) * 1e-3
            exp_ext = tuple(float(v) for v in ref_tm.extents)

        vol_diff = abs(actual_vol - exp_vol)
        ext_diff = float(np.max(np.abs(actual_ext - np.asarray(exp_ext, dtype=np.float64))))
        if vol_diff > tol or ext_diff > tol:
            raise RuntimeError(
                f"Zero-drift violated for {filename}: vol_diff={vol_diff:.6f} cm3, ext_diff={ext_diff:.6f} mm "
                f"(actual_vol={actual_vol:.6f}, exp_vol={exp_vol:.6f}, actual_ext={actual_ext.tolist()}, exp_ext={list(exp_ext)})"
            )
        report[filename] = {
            "volume_cm3": round(actual_vol, 6),
            "vol_diff_cm3": round(vol_diff, 8),
            "ext_diff_mm": round(ext_diff, 8),
        }
    return report


def _check_hole_open_and_backed(
    solid: m3d.Manifold,
    center: Tuple[float, float, float],
    axis: str,
    inner_r: float,
    ring_r_in: float,
    ring_r_out: float,
    height: float,
    label: str,
    min_backing_ratio: float = 0.95,
    rot_z_deg: float = 0.0,
    translate_xy: Tuple[float, float] = (0.0, 0.0),
) -> float:
    """Assert a structural screw hole is open at center AND >= `min_backing_ratio` backed by solid flange."""
    inner_probe = cyl(inner_r, height, center=center, segments=16, axis=axis)
    ring_probe = cyl(ring_r_out, height, center=center, segments=32, axis=axis) - cyl(
        ring_r_in, height + 1.0, center=center, segments=32, axis=axis
    )
    if rot_z_deg != 0.0:
        inner_probe = inner_probe.rotate([0.0, 0.0, rot_z_deg])
        ring_probe = ring_probe.rotate([0.0, 0.0, rot_z_deg])
    if translate_xy != (0.0, 0.0):
        inner_probe = inner_probe.translate([translate_xy[0], translate_xy[1], 0.0])
        ring_probe = ring_probe.translate([translate_xy[0], translate_xy[1], 0.0])

    if not (solid ^ inner_probe).is_empty():
        raise RuntimeError(f"CSG audit failed — {label}: hole center is blocked!")
    ring_vol = ring_probe.volume()
    backed_vol = (solid ^ ring_probe).volume()
    ratio = backed_vol / max(ring_vol, 1e-9)
    if ratio < min_backing_ratio:
        raise RuntimeError(
            f"CSG audit failed — {label}: flange backing {100.0 * ratio:.2f}% < {100.0 * min_backing_ratio:.1f}% "
            f"({backed_vol:.3f}/{ring_vol:.3f} mm^3)"
        )
    return ratio


def _check_no_thin_slivers(solid: m3d.Manifold, z_slices: Sequence[float], min_width_mm: float, label: str) -> None:
    """Verify 2D cross-sections at `z_slices` contain no unprintable thin sliver islands < `min_width_mm`.

    Uses exact morphological erosion by `min_width_mm * 0.5`: any disconnected polygon island whose
    eroded area vanishes completely (while having non-trivial original area) indicates a razor sliver
    thinner than `min_width_mm` everywhere across its width.
    """
    half_w = min_width_mm * 0.5
    for z in z_slices:
        cs = solid.slice(float(z))
        if cs.is_empty():
            continue
        for idx, comp in enumerate(cs.decompose()):
            orig_area = comp.area()
            if orig_area < 0.05:
                continue
            eroded = comp.offset(-half_w, m3d.JoinType.Miter)
            if eroded.area() <= 1e-4:
                bounds = comp.bounds()
                raise RuntimeError(
                    f"CSG audit failed — {label} at Z={z:.2f} mm has thin sliver island #{idx} "
                    f"(< {min_width_mm} mm wide, area={orig_area:.3f} mm^2, bounds={bounds})"
                )


def run_full_csg_audit(project_root: Optional[Path] = None) -> Dict[str, Any]:
    """Run strict manifold3d CSG verification across all 11 exported STLs, fasteners, electronics, and full-ROM sweeps.

    Callable directly by automated tests (`@qa24`) and the CLI build pipeline. Raises `RuntimeError`
    on any violation; returns a structured summary dictionary with verified metrics when 100% clean.
    """
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parent.parent
    stl_dir = root / "dist" / "stl"

    # 1. Mesh integrity: watertight, 1 connected component, <= 240 mm XY
    mesh_checks: Dict[str, Dict[str, Any]] = {}
    for pdef in PRINTABLE_PART_DEFS:
        filename = f"{pdef.part_id}_x{pdef.qty}.stl"
        path = stl_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing printable STL: {path}")
        tm = trimesh.load(path, force="mesh")
        if not isinstance(tm, trimesh.Trimesh):
            raise RuntimeError(f"Expected single Trimesh for {filename}")
        if not tm.is_watertight:
            raise RuntimeError(f"STL is NOT watertight: {filename}")
        if tm.volume <= 0.0:
            raise RuntimeError(f"STL has non-positive volume: {filename}")
        comps = tm.split(only_watertight=False)
        if len(comps) != 1:
            raise RuntimeError(f"STL {filename} has {len(comps)} connected components (expected 1)!")
        ext = np.asarray(tm.extents, dtype=np.float64)
        if max(float(ext[0]), float(ext[1])) > PRINT.bed_max_xy_mm + 1e-6:
            raise RuntimeError(f"STL {filename} exceeds {PRINT.bed_max_xy_mm} mm XY bed limit: {ext.tolist()}")
        mesh_checks[filename] = {
            "watertight": True,
            "components": 1,
            "extents_mm": [round(float(v), 4) for v in ext],
            "volume_cm3": round(float(tm.volume) * 1e-3, 6),
        }

    # Load shipped binary STLs directly from disk into manifold3d
    bot_deck = stl_to_manifold(stl_dir / "chassis_bottom_deck_x1.stl")
    top_deck = stl_to_manifold(stl_dir / "chassis_top_deck_x1.stl")
    standoff = stl_to_manifold(stl_dir / "chassis_standoff_column_x8.stl")
    hatch_world = stl_to_manifold(stl_dir / "battery_cradle_hatch_x1.stl").translate(
        [BATTERY.center_mm[0], BATTERY.center_mm[1], 0.0]
    )
    cam_mount_world = stl_to_manifold(stl_dir / "camera_mount_32x32_x1.stl").translate(
        [CAMERA.mount_base_x_mm, 0.0, CHASSIS.top_deck_z_max_mm]
    )
    coxa = stl_to_manifold(stl_dir / "coxa_clevis_bracket_x8.stl")
    femur = stl_to_manifold(stl_dir / "femur_link_x6.stl")
    tibia = stl_to_manifold(stl_dir / "tibia_link_x6.stl")
    claw_femur = stl_to_manifold(stl_dir / "claw_femur_fixed_jaw_x2.stl")
    claw_jaw = stl_to_manifold(stl_dir / "claw_moving_jaw_x2.stl")

    # 2. Thin-sliver check (< 1.2 mm) on both newly generated elongated decks
    _check_no_thin_slivers(bot_deck, [-24.0, -22.0, -18.5, -16.5], min_width_mm=1.2, label="chassis_bottom_deck")
    _check_no_thin_slivers(top_deck, [17.2, 21.5, 24.5, 29.0, 33.5], min_width_mm=1.2, label="chassis_top_deck")

    # 3. Build exact independent ST3215.dxf servo solid + 3-pin plug keepout
    dxf_servo = union_all([
        box_bounds(-35.11, 10.11, -12.36, 12.36, -14.10, 14.90),
        box_bounds(-35.11, -5.69, -12.36, 12.36, 14.80, 16.40),
        box_bounds(-34.09, -9.16, -7.00, 7.00, 16.30, 17.50),
        box_bounds(-35.11, -5.69, -12.36, 12.36, -15.60, -14.00),
        box_bounds(-29.71, -17.60, -9.24, 9.24, -17.50, -15.50),
        cyl(4.5, 2.2, center=(0.0, 0.0, 15.80), segments=28),
        cyl(2.95, 4.8, center=(0.0, 0.0, 17.20), segments=25),
        cyl(3.8, 3.6, center=(0.0, 0.0, -15.70), segments=24),
    ])
    plug_keepout = box_bounds(-17.33, -10.95, -9.80, 9.80, -24.0, -15.60)
    battery_world = build_hw_kbt_battery().translate(list(BATTERY.center_mm))

    max_overlap_mm3 = 0.0

    def _assert_zero(a: m3d.Manifold, b: m3d.Manifold, desc: str, tol: float = 1e-4) -> None:
        nonlocal max_overlap_mm3
        ov = (a ^ b).volume()
        if ov >= tol:
            raise RuntimeError(f"CSG collision ({ov:.6f} mm^3 >= {tol:.1e}): {desc}")
        if ov > max_overlap_mm3:
            max_overlap_mm3 = ov

    # 4. Battery & hatch vs bottom deck, plus symmetric rear-corner wire reliefs
    _assert_zero(hatch_world, bot_deck, "battery_cradle_hatch vs chassis_bottom_deck")
    _assert_zero(battery_world, bot_deck, "kbt_battery vs chassis_bottom_deck")
    bat_cx = BATTERY.center_mm[0]
    for label, pt in (
        ("rear-left corner relief", (bat_cx - 28.0, 31.0, -23.0)),
        ("rear-right corner relief", (bat_cx - 28.0, -31.0, -23.0)),
        ("rear-left back relief", (bat_cx - 38.0, 22.0, -23.0)),
        ("rear-right back relief", (bat_cx - 38.0, -22.0, -23.0)),
    ):
        _assert_zero(bot_deck, box(2.0, 2.0, 4.0, center=pt), f"bottom deck battery {label}")

    # 5. All 8 coxa servos: static + slide-in + 3-pin plugs + horns + >=95% M2 flange backing + vertical tool access
    coxa_servos_world: Dict[str, m3d.Manifold] = {}
    min_flange_backing = 1.0
    for limb in LIMB_CONFIGS:
        hx, hy, yaw = limb.hip_x_mm, limb.hip_y_mm, limb.mount_yaw_deg
        sw = dxf_servo.rotate([0.0, 0.0, yaw]).translate([hx, hy, 0.0])
        pw = plug_keepout.rotate([0.0, 0.0, yaw]).translate([hx, hy, 0.0])
        coxa_servos_world[limb.name] = sw

        _assert_zero(bot_deck, sw, f"{limb.name} coxa servo vs bottom_deck")
        _assert_zero(bot_deck, pw, f"{limb.name} coxa 3-pin plug vs bottom_deck")
        _assert_zero(top_deck, sw, f"{limb.name} coxa servo vs top_deck")
        _assert_zero(top_deck, pw, f"{limb.name} coxa 3-pin plug vs top_deck")
        _assert_zero(sw, battery_world, f"{limb.name} coxa servo vs battery")
        _assert_zero(sw, hatch_world, f"{limb.name} coxa servo vs battery_cradle_hatch")

        for t_slide in (4.0, 14.0, 28.0):
            _assert_zero(bot_deck, sw.translate([0.0, 0.0, t_slide]), f"{limb.name} coxa drop-in t={t_slide}")
            _assert_zero(top_deck, sw.translate([0.0, 0.0, -t_slide]), f"{limb.name} top deck lower t={t_slide}")

        # Ø21.0 mm front & rear aluminum horns
        _assert_zero(top_deck, cyl(10.5, 2.60, center=(hx, hy, 17.70), segments=64), f"{limb.name} Ø21mm front horn vs top_deck")
        _assert_zero(bot_deck, cyl(10.5, 2.20, center=(hx, hy, -16.50), segments=64), f"{limb.name} Ø21mm rear horn vs bottom_deck")

        # All 4 top + 4 bottom M2 holes >= 95% solid flange backing + vertical Ø4.5 mm screwdriver bore
        for mx, my in SERVO.m2_bot_holes_xy_mm:
            r_b = _check_hole_open_and_backed(
                bot_deck, (mx, my, -16.5), "z", 0.85, 1.55, 1.95, 1.2,
                f"bottom_deck {limb.name} M2 ({mx},{my})", 0.95, yaw, (hx, hy),
            )
            min_flange_backing = min(min_flange_backing, r_b)
        for mx, my in SERVO.m2_top_holes_xy_mm:
            r_t = _check_hole_open_and_backed(
                top_deck, (mx, my, 17.3), "z", 0.85, 1.55, 1.95, 1.2,
                f"top_deck {limb.name} M2 ({mx},{my})", 0.95, yaw, (hx, hy),
            )
            min_flange_backing = min(min_flange_backing, r_t)
            z_start = 18.3 if mx > -20.0 else 19.7
            bore_cyl = (
                cyl(2.25, 80.0 - z_start, center=(mx, my, 0.5 * (z_start + 80.0)), segments=32)
                .rotate([0.0, 0.0, yaw])
                .translate([hx, hy, 0.0])
            )
            _assert_zero(top_deck, bore_cyl, f"{limb.name} top M2 screwdriver bore ({mx},{my})")

    # Pairwise coxa servo collision check (all 8)
    l_names = list(coxa_servos_world.keys())
    for i in range(len(l_names)):
        for j in range(i + 1, len(l_names)):
            _assert_zero(coxa_servos_world[l_names[i]], coxa_servos_world[l_names[j]], f"coxa servo {l_names[i]} vs {l_names[j]}")

    # 6. Top-deck mounted electronics & camera vs top deck & each other
    mounted_top = {
        "rpi5": build_hw_rpi5().rotate([0.0, 0.0, RPI5.yaw_deg]).translate(list(RPI5.center_mm)),
        "waveshare_adapter": build_hw_waveshare_adapter().rotate([0.0, 0.0, WAVESHARE.yaw_deg]).translate(list(WAVESHARE.center_mm)),
        "buck_converter": build_hw_buck_converter().rotate([0.0, 0.0, BUCK.yaw_deg]).translate(list(BUCK.center_mm)),
        "wago_pos_12v": build_hw_wago_221().translate(list(WAGO.pos_12v_center_mm)),
        "wago_gnd": build_hw_wago_221().translate(list(WAGO.gnd_center_mm)),
        "camera_mount_32x32": cam_mount_world,
        "uvc_camera_32x32": build_hw_uvc_camera().rotate([0.0, CAMERA.tilt_down_deg, 0.0]).translate(list(CAMERA.center_mm)),
    }
    for name, solid in mounted_top.items():
        _assert_zero(top_deck, solid, f"top_deck vs mounted {name}")
    m_names = list(mounted_top.keys())
    for i in range(len(m_names)):
        for j in range(i + 1, len(m_names)):
            _assert_zero(mounted_top[m_names[i]], mounted_top[m_names[j]], f"top electronics {m_names[i]} vs {m_names[j]}")

    # 7. All 8 symmetric standoffs: clear of servos, battery, hatch, top electronics, and Ø5.0+ mm hex-key tool access
    standoffs_world: List[m3d.Manifold] = []
    for idx, (sx, sy) in enumerate(CHASSIS.standoff_positions_mm):
        st = standoff.translate([sx, sy, 0.0])
        standoffs_world.append(st)
        _assert_zero(st, battery_world, f"standoff #{idx} ({sx},{sy}) vs battery")
        _assert_zero(st, hatch_world, f"standoff #{idx} ({sx},{sy}) vs battery_cradle_hatch")
        for lname, sw in coxa_servos_world.items():
            _assert_zero(st, sw, f"standoff #{idx} ({sx},{sy}) vs coxa servo {lname}")
        # Vertical Ø6.0 mm hex-key access above top deck (exceeds Ø5.0 mm spec!)
        tool_cyl = cyl(3.0, 54.0, center=(sx, sy, 53.0), segments=32)
        for ename, esolid in mounted_top.items():
            _assert_zero(tool_cyl, esolid, f"standoff #{idx} ({sx},{sy}) Ø6mm tool access vs {ename}")
        # Solid >= 95% M3 clamping-web flange backing on both decks (strictly outside hex-nut traps)
        r_sb = _check_hole_open_and_backed(bot_deck, (sx, sy, -21.6), "z", 1.45, 2.0, 3.2, 2.0, f"bottom_deck standoff #{idx}", 0.95)
        r_st = _check_hole_open_and_backed(top_deck, (sx, sy, 21.6), "z", 1.45, 2.0, 3.2, 2.0, f"top_deck standoff #{idx}", 0.95)
        min_flange_backing = min(min_flange_backing, r_sb, r_st)

    # Vertical Ø6.0 mm hex-key access above camera mount M3 bolts at (96, +/-14)
    for cy_bolt in (-14.0, 14.0):
        cam_tool = cyl(3.0, 49.5, center=(CAMERA.mount_base_x_mm, cy_bolt, 55.25), segments=32)
        _assert_zero(cam_mount_world, cam_tool, f"camera mount Ø6mm hex-key access at ({CAMERA.mount_base_x_mm}, {cy_bolt})")

    # 8. Blind top-entry pockets (Pi 5 M2.5, Waveshare teardrops, Buck M3) & WAGO 221-413 tight snap cradles
    z0_t, z1_t = CHASSIS.top_deck_z_min_mm, CHASSIS.top_deck_z_max_mm
    px, py = RPI5.center_mm[0], RPI5.center_mm[1]
    ca, sa = math.cos(math.radians(RPI5.yaw_deg)), math.sin(math.radians(RPI5.yaw_deg))
    for hx_p in (-39.0, 19.0):
        for hy_p in (-24.5, 24.5):
            hx, hy = px + ca * hx_p - sa * hy_p, py + sa * hx_p + ca * hy_p
            floor_p = cyl(1.65, 7.0, center=(hx, hy, 23.7), segments=24)
            if (top_deck ^ floor_p).volume() < 0.99 * floor_p.volume():
                raise RuntimeError(f"Pi 5 blind M2.5 floor breached at ({hx},{hy})")

    wx, wy = WAVESHARE.center_mm[0], WAVESHARE.center_mm[1]
    wca, wsa = math.cos(math.radians(WAVESHARE.yaw_deg)), math.sin(math.radians(WAVESHARE.yaw_deg))
    for dx in (-WAVESHARE.mount_pitch_x_mm * 0.5, WAVESHARE.mount_pitch_x_mm * 0.5):
        for dy in (-WAVESHARE.mount_pitch_y_mm * 0.5, WAVESHARE.mount_pitch_y_mm * 0.5):
            hx, hy = wx + wca * dx - wsa * dy, wy + wsa * dx + wca * dy
            floor_p = cyl(2.30, 6.0, center=(hx, hy, 23.2), segments=24)
            if (top_deck ^ floor_p).volume() < 0.99 * floor_p.volume():
                raise RuntimeError(f"Waveshare blind teardrop floor breached at ({hx},{hy})")

    bx, by = BUCK.center_mm[0], BUCK.center_mm[1]
    for mx in (bx - BUCK.mount_pitch_mm * 0.5, bx + BUCK.mount_pitch_mm * 0.5):
        floor_p = cyl(1.90, 1.9, center=(mx, by, 21.1), segments=24)
        if (top_deck ^ floor_p).volume() < 0.99 * floor_p.volume():
            raise RuntimeError(f"Buck blind M3 floor breached at ({mx},{by})")

    # WAGO 221-413 tight snap-clip catch verification (>= 0.45 mm/side, exact 0.50 mm/side)
    wago_lip_to_lip_mm = WAGO_POCKET_WIDTH_Y_MM - 2.0 * WAGO_CLIP_LIP_IN_MM
    wago_catch_per_side_mm = (18.70 - wago_lip_to_lip_mm) * 0.5
    if wago_catch_per_side_mm < 0.45:
        raise RuntimeError(f"WAGO catch lip too loose: {wago_catch_per_side_mm:.3f} mm/side < 0.45 mm/side")
    for w_lbl, wc in (("+12V WAGO", WAGO.pos_12v_center_mm), ("GND WAGO", WAGO.gnd_center_mm)):
        wx0, wy0, _ = wc
        # Catch lip solid at Z = 34.55 mm and open orange lever flip envelope above Z = 34.5..50.0 mm
        for sgn in (-1.0, 1.0):
            lip_p = box(6.0, 0.3, 0.12, center=(wx0, wy0 + sgn * 9.15, z1_t + WAGO_CLIP_LIP_Z_REL_MM + 0.08))
            if (top_deck ^ lip_p).volume() < 0.90 * lip_p.volume():
                raise RuntimeError(f"{w_lbl} catch lip missing at sign={sgn}")
        lever_env = box(18.6, 15.8, 15.0, center=(wx0, wy0, z1_t + WAGO_CLIP_LIP_Z_REL_MM + 7.6))
        _assert_zero(top_deck, lever_env, f"{w_lbl} top lever flip envelope")

    # Cable bays zero overlap with top coxa saddles
    saddles_top_add, _ = _coxa_servo_saddle(is_top=True)
    for lbl, cx, cy, sx, sy, rad in TOP_DECK_CABLE_OPENINGS:
        _assert_zero(saddles_top_add, rounded_rect_extrude(sx, sy, rad, 16.0, 26.0).translate([cx, cy, 0.0]), f"cable bay '{lbl}' vs top coxa saddle")

    # 9. Full-ROM joint sweeps (all 8 limbs + M2 pan-head screws + claw jaws + CL/CR vs FL/FR)
    # 9a. All 8 coxa_clevis_brackets across [-45, +45] deg vs decks, coxa servos, and all 8 standoffs
    standoffs_all = union_all(standoffs_world)
    for limb in LIMB_CONFIGS:
        hx, hy, yaw = limb.hip_x_mm, limb.hip_y_mm, limb.mount_yaw_deg
        sw = coxa_servos_world[limb.name]
        for qc_deg in range(-45, 46, 15):
            cp = coxa.rotate([0.0, 0.0, yaw + float(qc_deg)]).translate([hx, hy, 0.0])
            _assert_zero(cp, bot_deck, f"{limb.name} coxa@{qc_deg} vs bottom_deck")
            _assert_zero(cp, top_deck, f"{limb.name} coxa@{qc_deg} vs top_deck")
            _assert_zero(cp, sw, f"{limb.name} coxa@{qc_deg} vs coxa servo")
            _assert_zero(cp, standoffs_all, f"{limb.name} coxa@{qc_deg} vs standoffs")

    # 9b. Femur & claw-femur full [-65, +75] deg sweep vs coxa clevis, vertical femur servo, & 6x M2 pan-head screws
    fx = KINEMATICS.l_coxa_mm
    femur_servo_in_coxa = dxf_servo.transform([[0.0, -1.0, 0.0, fx], [0.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 0.0]])
    y_pos_out = SERVO.m2_top_z_mm + 2.25
    y_neg_out = SERVO.m2_bot_z_mm - 1.65
    screws = []
    for xs, ys in SERVO.m2_top_holes_xy_mm:
        screws.append(cyl(2.0, 1.5, center=(fx - ys, y_pos_out - 0.8 + 0.75, -xs), segments=18, axis="y"))
    for xs, ys in SERVO.m2_bot_holes_xy_mm:
        if xs > -20.0:
            screws.append(cyl(2.0, 1.5, center=(fx - ys, y_neg_out - 0.75, -xs), segments=18, axis="y"))
    coxa_m2_screws = union_all(screws)

    for fem_name, fem_solid in (("femur_link", femur), ("claw_femur_fixed_jaw", claw_femur)):
        for qf in (-65.0, -30.0, 0.0, 20.0, 45.0, 75.0):
            fp = fem_solid.rotate([0.0, -qf, 0.0]).translate([fx, 0.0, 0.0])
            _assert_zero(fp, coxa, f"{fem_name}@{qf} vs coxa_clevis")
            _assert_zero(fp, femur_servo_in_coxa, f"{fem_name}@{qf} vs femur servo")
            _assert_zero(fp, coxa_m2_screws, f"{fem_name}@{qf} vs coxa M2 pan-head screws")

    # 9c. Tibia [-135, -25] deg sweep vs femur_link & horizontal tibia servo
    tx = KINEMATICS.l_femur_mm
    tibia_servo_in_femur = dxf_servo.rotate([-90.0, 0.0, 0.0]).translate([tx, 0.0, 0.0])
    for qt in (-135.0, -105.0, -60.0, -25.0):
        tp = tibia.rotate([0.0, -qt, 0.0]).translate([tx, 0.0, 0.0])
        _assert_zero(tp, femur, f"tibia_link@{qt} vs femur_link")
        _assert_zero(tp, tibia_servo_in_femur, f"tibia_link@{qt} vs tibia servo")

    # 9d. Claw moving jaw [-90, -10] deg sweep vs claw_femur_fixed_jaw & jaw servo
    for qj in (-90.0, -85.0, -45.0, -12.0, -10.0):
        jp = claw_jaw.rotate([0.0, -qj, 0.0]).translate([tx, 0.0, 0.0])
        _assert_zero(jp, claw_femur, f"claw_moving_jaw@{qj} vs claw_femur_fixed_jaw")
        _assert_zero(jp, tibia_servo_in_femur, f"claw_moving_jaw@{qj} vs jaw servo")

    # 9e. Multi-limb clearance: neutral 8-limb all-pairs + CL/CR vs FL/FR gait sweep + CL/CR vs camera mount
    def _pose_limb_world(limb_cfg, qc: float, qf: float, qt: float) -> m3d.Manifold:
        c = coxa.rotate([0.0, 0.0, limb_cfg.mount_yaw_deg + qc]).translate([limb_cfg.hip_x_mm, limb_cfg.hip_y_mm, 0.0])
        rad = math.radians(limb_cfg.mount_yaw_deg + qc)
        pf = [limb_cfg.hip_x_mm + fx * math.cos(rad), limb_cfg.hip_y_mm + fx * math.sin(rad), 0.0]
        f_mesh = claw_femur if limb_cfg.role == "claw" else femur
        t_mesh = claw_jaw if limb_cfg.role == "claw" else tibia
        f = f_mesh.rotate([0.0, -qf, 0.0]).rotate([0.0, 0.0, limb_cfg.mount_yaw_deg + qc]).translate(pf)
        rf = math.radians(qf)
        pt = [pf[0] + tx * math.cos(rf) * math.cos(rad), pf[1] + tx * math.cos(rf) * math.sin(rad), pf[2] + tx * math.sin(rf)]
        t = t_mesh.rotate([0.0, -(qf + qt), 0.0]).rotate([0.0, 0.0, limb_cfg.mount_yaw_deg + qc]).translate(pt)
        return union_all([c, f, t])

    q_neut = crab_neutral_angles_rad()
    neut_limbs = {
        limb.name: _pose_limb_world(
            limb,
            math.degrees(q_neut[3 * idx]),
            math.degrees(q_neut[3 * idx + 1]),
            math.degrees(q_neut[3 * idx + 2]),
        )
        for idx, limb in enumerate(LIMB_CONFIGS)
    }
    n_keys = list(neut_limbs.keys())
    for i in range(len(n_keys)):
        for j in range(i + 1, len(n_keys)):
            _assert_zero(neut_limbs[n_keys[i]], neut_limbs[n_keys[j]], f"neutral pose limb {n_keys[i]} vs {n_keys[j]}")

    # CL/CR ready & open/closed vs FL/FR walking gait sweep (qc in [-25, +25] deg) and front camera mount
    for claw_name, walk_name, sgn in (("CL", "FL", 1.0), ("CR", "FR", -1.0)):
        c_cfg = LIMB_BY_NAME[claw_name]
        w_cfg = LIMB_BY_NAME[walk_name]
        for qj in (CLAW.open_angle_deg, CLAW.ready_angle_deg, CLAW.closed_angle_deg):
            cm = _pose_limb_world(c_cfg, -sgn * CLAW.ready_coxa_deg, CLAW.ready_femur_deg, qj)
            _assert_zero(cm, cam_mount_world, f"{claw_name}(qj={qj}) vs camera_mount_32x32")
            for qc_w in (-25.0, -15.0, 0.0, 15.0, 25.0):
                wm = _pose_limb_world(w_cfg, qc_w, KINEMATICS.neutral_femur_deg, KINEMATICS.neutral_tibia_deg)
                _assert_zero(cm, wm, f"{claw_name}(ready, qj={qj}) vs {walk_name}(qc={qc_w})")

    # CL vs CR symmetric inward aim up to +/-24 deg
    for q_in in (0.0, 6.0, 12.0, 18.0, 24.0):
        cl_m = _pose_limb_world(LIMB_BY_NAME["CL"], -q_in, CLAW.ready_femur_deg, CLAW.open_angle_deg)
        cr_m = _pose_limb_world(LIMB_BY_NAME["CR"], q_in, CLAW.ready_femur_deg, CLAW.open_angle_deg)
        _assert_zero(cl_m, cr_m, f"CL(-{q_in}) vs CR(+{q_in}) open-jaw inward sweep")

    return {
        "passed": True,
        "printable_stl_count": len(mesh_checks),
        "all_watertight": True,
        "all_single_component": True,
        "min_structural_flange_backing_pct": round(100.0 * min_flange_backing, 2),
        "wago_catch_per_side_mm": round(wago_catch_per_side_mm, 3),
        "wago_lip_to_lip_mm": round(wago_lip_to_lip_mm, 3),
        "max_collision_mm3": round(max_overlap_mm3, 6),
        "meshes": mesh_checks,
    }


# ---------------------------------------------------------------------------
# Export Pipeline & Upgrade-Friendly PRINT_LIST.txt
# ---------------------------------------------------------------------------


def _write_print_list_txt(
    path: Path,
    printable_meta: Dict[str, Dict[str, Any]],
    total_mass_g: float,
) -> None:
    total_pcs = sum(int(p["qty"]) for p in printable_meta.values())
    new_pcs = sum(int(p["new_qty"]) for p in printable_meta.values())
    reused_pcs = sum(int(p["reused_qty"]) for p in printable_meta.values())
    new_mass_g = sum(float(p["mass_g"]) * int(p["new_qty"]) for p in printable_meta.values())
    reused_mass_g = sum(float(p["mass_g"]) * int(p["reused_qty"]) for p in printable_meta.values())

    lines = [
        f"{PROJECT_NAME.upper()} (24-DOF STS3215) — 3D PRINT QUANTITIES & UPGRADE CHECKLIST",
        "==============================================================================",
        "",
        f"Total Robot Printed Parts: {len(printable_meta)} unique STL files | {total_pcs} total pieces | ~{total_mass_g:.1f} g filament",
        f"  -> NEW PRINTS NEEDED (upgrading from hexapod + claws): {new_pcs} pieces | ~{new_mass_g:.1f} g filament",
        f"  -> ALREADY PRINTED / REUSED FROM HEXAPOD + CLAWS:      {reused_pcs} pieces | ~{reused_mass_g:.1f} g filament",
        "Max footprint: 234.0 x 152.0 mm (fits 256x256 beds: Bambu P1S/X1C/A1, Prusa MK4S <= 240 mm)",
        "Fasteners: Captive M3 hex nuts (chassis), 64x M2 coxa screws, 4x M2.5 (Pi 5) & 2x M3 (Buck) blind heat-set inserts,",
        "           4x Waveshare brass standoffs (SO-ARM101 Ø5.00 mm teardrops), 2x tight WAGO 221-413 snap cradles (0.50 mm/side catch).",
        "",
        "Global Slicer Profile:",
        "  - Nozzle: 0.4 mm",
        "  - Layer Height: 0.20 mm",
        "  - Walls / Perimeters: 4 walls (~1.6 mm solid around captive nut pockets & WAGO snap-clips)",
        "  - Top / Bottom Layers: 5 top / 5 bottom",
        "  - Supports: Organic / Tree supports (auto, build plate only where possible;",
        "    top Z distance 0.20-0.24 mm, XY separation 0.35 mm for clean removal inside clevises)",
        "",
        "==============================================================================",
        "SECTION 1: NEW PRINTS NEEDED (upgrading from hexapod + printed claws)",
        "==============================================================================",
        "PRINT | STL FILENAME                     | MATERIAL       | INFILL         | DIMENSIONS (mm)       | WEIGHT (ea / new total) | NOTES",
        "------+----------------------------------+----------------+----------------+-----------------------+-------------------------+------",
    ]
    for p in printable_meta.values():
        nq = int(p["new_qty"])
        if nq <= 0:
            continue
        ext = p["extents_mm"]
        dims = f"{ext[0]:5.1f} x {ext[1]:5.1f} x {ext[2]:4.1f}"
        mat_short = "95A TPU*" if "tpu" in p["material"].lower() else p["material"]
        infill_str = f"{p['infill_pct']}% {p['infill_pattern']}"
        note_short = "Brand-new 24-DOF deck" if int(p["reused_qty"]) == 0 else f"Print {nq} extra ({p['reused_qty']} reused)"
        lines.append(
            f"  {nq:2d}x | {p['filename']:<32} | {mat_short:<14} | {infill_str:<14} | {dims} | {p['mass_g']:5.1f} g / {p['mass_g'] * nq:6.1f} g      | {note_short}"
        )
    lines.extend([
        "------+----------------------------------+----------------+----------------+-----------------------+-------------------------+------",
        f"  {new_pcs:2d}  | SUBTOTAL NEW PRINTS              | PETG / PLA+    | 40% Gyroid     |                       |            {new_mass_g:6.1f} g      | Only {new_pcs} parts to print!",
        "",
        "==============================================================================",
        "SECTION 2: ALREADY PRINTED / REUSED FROM HEXAPOD + CLAWS (ZERO DRIFT)",
        "==============================================================================",
        "REUSE | STL FILENAME                     | MATERIAL       | INFILL         | DIMENSIONS (mm)       | WEIGHT (ea / reused)    | SOURCE",
        "------+----------------------------------+----------------+----------------+-----------------------+-------------------------+------",
    ])
    for p in printable_meta.values():
        rq = int(p["reused_qty"])
        if rq <= 0:
            continue
        ext = p["extents_mm"]
        dims = f"{ext[0]:5.1f} x {ext[1]:5.1f} x {ext[2]:4.1f}"
        mat_short = "95A TPU*" if "tpu" in p["material"].lower() else p["material"]
        infill_str = f"{p['infill_pct']}% {p['infill_pattern']}"
        src_note = "Crab claws (exact match)" if "claw" in p["part_id"] else f"Hexapod ({rq} of {p['qty']} total)"
        lines.append(
            f"  {rq:2d}x | {p['filename']:<32} | {mat_short:<14} | {infill_str:<14} | {dims} | {p['mass_g']:5.1f} g / {p['mass_g'] * rq:6.1f} g      | {src_note}"
        )
    lines.extend([
        "------+----------------------------------+----------------+----------------+-----------------------+-------------------------+------",
        f"  {reused_pcs:2d}  | SUBTOTAL REUSED PARTS            | PETG + 95A TPU |                |                       |            {reused_mass_g:6.1f} g      | 100% zero-drift verified",
        "",
        "==============================================================================",
        "COMPLETE FULL-BUILD ORIENTATION CHECKLIST (ALL 11 UNIQUE STLs)",
        "==============================================================================",
    ])
    for p in printable_meta.values():
        tag = f"NEW {p['new_qty']}x" if int(p["reused_qty"]) == 0 else (
            f"REUSE {p['reused_qty']}x + NEW {p['new_qty']}x" if int(p["new_qty"]) > 0 else f"REUSE {p['reused_qty']}x"
        )
        lines.append(
            f"  [ ] {p['qty']:2d}x {p['filename']:<32} [{tag:<18}] - {p['print_orientation']} ({p['supports']})"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_all_cad(project_root: Path, run_audit: bool = True) -> Dict[str, Any]:
    """Build and export all 11 printable STLs, 8 hardware STLs, dist/parts_manifest.json, and PRINT_LIST.txt."""
    dist_dir = project_root / "dist"
    stl_dir = dist_dir / "stl"
    hw_dir = dist_dir / "hardware_stl"
    stl_dir.mkdir(parents=True, exist_ok=True)
    hw_dir.mkdir(parents=True, exist_ok=True)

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
        comps = tm.split(only_watertight=False)
        if len(comps) != 1:
            raise RuntimeError(f"Printable STL {pdef.part_id} has {len(comps)} connected components (expected 1)!")
        extents = tm.bounds[1] - tm.bounds[0]
        if max(float(extents[0]), float(extents[1])) > PRINT.bed_max_xy_mm + 1e-6:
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
            "reused_qty": pdef.reused_qty,
            "new_qty": pdef.new_qty,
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

    servos_24x_g = float(NUM_SERVOS) * SERVO.mass_g
    horns_and_fasteners_g = float(NUM_SERVOS) * SERVO.horn_and_hardware_mass_g
    electronics_g = RPI5.mass_g + WAVESHARE.mass_g + BUCK.mass_g + 2.0 * WAGO.unit_mass_g + CAMERA.mass_g
    total_robot_mass_g = (
        printed_total_mass_g
        + servos_24x_g
        + horns_and_fasteners_g
        + BATTERY.mass_g
        + electronics_g
        + CHASSIS.wiring_and_misc_mass_g
    )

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

    audit_summary: Optional[Dict[str, Any]] = None
    if run_audit:
        verify_reused_stl_zero_drift(project_root)
        audit_summary = run_full_csg_audit(project_root)

    manifest: Dict[str, Any] = {
        "schema_version": "1.0",
        "project": PROJECT_NAME,
        "dof": NUM_SERVOS,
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
            "claw_ready_angles_deg": {
                "coxa": CLAW.ready_coxa_deg,
                "femur": CLAW.ready_femur_deg,
                "jaw": CLAW.ready_angle_deg,
            },
            "neutral_foot_ground_z_mm": round(foot_neutral[2], 3),
        },
        "clearances_mm": clearances,
        "csg_audit": {
            "passed": bool(audit_summary["passed"]) if audit_summary else False,
            "min_structural_flange_backing_pct": audit_summary["min_structural_flange_backing_pct"] if audit_summary else None,
            "wago_catch_per_side_mm": audit_summary["wago_catch_per_side_mm"] if audit_summary else None,
            "max_collision_mm3": audit_summary["max_collision_mm3"] if audit_summary else None,
        },
        "mass_budget": {
            "printed_parts_g": round(printed_total_mass_g, 2),
            "printed_pieces_count": sum(p.qty for p in PRINTABLE_PART_DEFS),
            "new_print_pieces_count": sum(p.new_qty for p in PRINTABLE_PART_DEFS),
            "reused_pieces_count": sum(p.reused_qty for p in PRINTABLE_PART_DEFS),
            "servos_24x_g": round(servos_24x_g, 2),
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
    _write_print_list_txt(stl_dir / "PRINT_LIST.txt", printable_meta, printed_total_mass_g)
    return manifest
