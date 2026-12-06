"""Automated verification suite for 3D printable CAD STLs, hardware meshes, manifest, and 3D clearances."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pytest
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
)

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "dist"
STL_DIR = DIST_DIR / "stl"
HW_STL_DIR = DIST_DIR / "hardware_stl"
MANIFEST_PATH = DIST_DIR / "parts_manifest.json"
PRINT_LIST_PATH = STL_DIR / "PRINT_LIST.txt"

EXPECTED_PRINTABLE_STLS: Tuple[str, ...] = (
    "chassis_bottom_deck_x1.stl",
    "chassis_top_deck_x1.stl",
    "chassis_standoff_column_x6.stl",
    "battery_cradle_hatch_x1.stl",
    "camera_mount_32x32_x1.stl",
    "coxa_clevis_bracket_x6.stl",
    "femur_link_x6.stl",
    "tibia_link_x6.stl",
    "foot_boot_tpu_x6.stl",
)

# All 7 untouched printable STLs guaranteed 0.0000 drift (only camera_mount_32x32_x1.stl changed for SO-ARM101 faceplate!)
UNTOUCHED_FROZEN_STLS: Tuple[str, ...] = (
    "chassis_bottom_deck_x1.stl",
    "chassis_top_deck_x1.stl",
    "chassis_standoff_column_x6.stl",
    "battery_cradle_hatch_x1.stl",
    "coxa_clevis_bracket_x6.stl",
    "femur_link_x6.stl",
    "tibia_link_x6.stl",
    "foot_boot_tpu_x6.stl",
)

# Exact printable STL geometry baselines: (volume_cm3, (extent_x_mm, extent_y_mm, extent_z_mm))
FROZEN_PRINTABLE_STL_BASELINES: Dict[str, Tuple[float, Tuple[float, float, float]]] = {
    "chassis_bottom_deck_x1.stl": (89.903727, (170.0, 148.0, 10.4)),
    "chassis_top_deck_x1.stl": (117.040681, (170.000000, 148.000000, 16.600000)),
    "chassis_standoff_column_x6.stl": (4.072319, (14.4, 14.4, 40.0)),
    "battery_cradle_hatch_x1.stl": (27.694874, (92.0, 62.6, 20.5)),
    "camera_mount_32x32_x1.stl": (9.178165, (23.485589, 41.0, 44.055172)),
    "coxa_clevis_bracket_x6.stl": (23.426845, (73.21, 35.9, 56.71)),
    "femur_link_x6.stl": (14.561697, (88.0, 47.2, 30.82)),
    "tibia_link_x6.stl": (29.357927, (105.8, 44.1, 23.6)),
    "foot_boot_tpu_x6.stl": (6.465645, (24.8, 24.8, 24.0)),
}

EXPECTED_HARDWARE_STLS: Tuple[str, ...] = (
    "sts3215_servo.stl",
    "sts3215_horn.stl",
    "rpi5.stl",
    "waveshare_adapter.stl",
    "kbt_battery.stl",
    "buck_converter.stl",
    "wago_221.stl",
    "uvc_camera_32x32.stl",
)


@pytest.fixture(scope="module")
def manifest() -> dict:
    assert MANIFEST_PATH.exists(), f"Missing manifest: {MANIFEST_PATH}"
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Printable STL integrity & print-bed constraints
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("filename", EXPECTED_PRINTABLE_STLS)
def test_printable_stl_integrity_and_bed_fit(filename: str) -> None:
    path = STL_DIR / filename
    assert path.exists(), f"Missing printable STL: {path}"
    assert path.stat().st_size > 84, f"STL appears empty or header-only: {path}"

    mesh = trimesh.load(path, force="mesh")
    assert isinstance(mesh, trimesh.Trimesh), f"Expected single Trimesh for {filename}"
    assert len(mesh.vertices) > 0 and len(mesh.faces) > 0, f"Empty geometry in {filename}"
    assert np.all(np.isfinite(mesh.vertices)), f"NaN/Inf vertices found in {filename}"
    assert np.all(np.isfinite(mesh.face_normals)), f"NaN/Inf face normals found in {filename}"
    assert mesh.is_watertight, f"Printable STL is NOT watertight: {filename}"
    assert mesh.volume > 0.0, f"Printable STL must have positive volume: {filename} (vol={mesh.volume})"

    extents = np.asarray(mesh.extents, dtype=np.float64)
    assert np.all(extents > 0.0), f"Zero extent in {filename}: {extents}"

    # Verify fits small printer bed (<= 175 mm in XY, or at least 2 axes <= 175 mm in print orientation)
    sorted_extents = np.sort(extents)
    assert sorted_extents[1] <= PRINT.bed_max_xy_mm + 1e-6, (
        f"{filename} exceeds 175 mm printer bed footprint: extents={extents.tolist()}"
    )
    assert max(extents[0], extents[1]) <= PRINT.bed_max_xy_mm + 1e-6, (
        f"{filename} XY footprint exceeds {PRINT.bed_max_xy_mm} mm: extents={extents.tolist()}"
    )


@pytest.mark.parametrize("filename", EXPECTED_PRINTABLE_STLS)
def test_printable_stl_geometry_freeze(filename: str) -> None:
    """Guarantee all 8 printable STLs match exact volume and extents baselines."""
    path = STL_DIR / filename
    assert path.exists(), f"Missing printable STL: {path}"
    mesh = trimesh.load(path, force="mesh")
    assert isinstance(mesh, trimesh.Trimesh)
    assert mesh.is_watertight, f"STL lost watertightness: {filename}"

    expected_vol_cm3, expected_extents_mm = FROZEN_PRINTABLE_STL_BASELINES[filename]
    actual_vol_cm3 = float(mesh.volume) / 1000.0
    actual_extents_mm = np.asarray(mesh.extents, dtype=np.float64)

    tol = 1e-4 if filename in UNTOUCHED_FROZEN_STLS else 1e-3
    assert abs(actual_vol_cm3 - expected_vol_cm3) <= tol, (
        f"Printable STL volume drifted for {filename}: actual={actual_vol_cm3:.6f} cm3, "
        f"expected={expected_vol_cm3:.6f} +/- {tol} cm3"
    )
    assert np.allclose(actual_extents_mm, expected_extents_mm, atol=tol), (
        f"Printable STL extents drifted for {filename}: actual={actual_extents_mm.tolist()}, "
        f"expected={list(expected_extents_mm)} +/- {tol} mm"
    )


@pytest.mark.parametrize("filename", UNTOUCHED_FROZEN_STLS)
def test_untouched_7_stls_zero_drift(filename: str) -> None:
    """Strict 7-STL geometry freeze check confirming 0.0000 drift on all untouched printable parts."""
    path = STL_DIR / filename
    assert path.exists(), f"Missing frozen printable STL: {path}"
    mesh = trimesh.load(path, force="mesh")
    assert isinstance(mesh, trimesh.Trimesh)
    assert mesh.is_watertight, f"Frozen STL lost watertightness: {filename}"

    expected_vol_cm3, expected_extents_mm = FROZEN_PRINTABLE_STL_BASELINES[filename]
    actual_vol_cm3 = float(mesh.volume) / 1000.0
    actual_extents_mm = np.asarray(mesh.extents, dtype=np.float64)

    assert abs(actual_vol_cm3 - expected_vol_cm3) <= 1e-4, (
        f"7-STL freeze violated (volume) for {filename}: actual={actual_vol_cm3:.6f}, expected={expected_vol_cm3:.6f}"
    )
    assert np.allclose(actual_extents_mm, expected_extents_mm, atol=1e-4), (
        f"7-STL freeze violated (extents) for {filename}: actual={actual_extents_mm.tolist()}, "
        f"expected={list(expected_extents_mm)}"
    )


def test_print_list_exists_and_complete() -> None:
    assert PRINT_LIST_PATH.exists(), f"Missing print checklist: {PRINT_LIST_PATH}"
    text = PRINT_LIST_PATH.read_text(encoding="utf-8")
    for stl_name in EXPECTED_PRINTABLE_STLS:
        assert stl_name in text, f"{stl_name} missing from {PRINT_LIST_PATH}"
    for removed in ("foot_tip_tpu_x6.stl", "cable_clip_snap_x12.stl"):
        assert not (STL_DIR / removed).exists(), f"Removed STL still exists on disk: {removed}"
        assert removed not in text, f"Removed STL still listed in {PRINT_LIST_PATH}: {removed}"
    assert "organic" in text.lower() and "tree" in text.lower(), (
        f"Expected Organic/Tree supports guidance in {PRINT_LIST_PATH}"
    )


def test_battery_wire_exit_cutouts_clear() -> None:
    """Verify open-top wrap-around rear CORNER cutouts in battery cradle & matching reliefs in bottom deck."""
    from hexapod.cad_generator import box, build_battery_cradle_hatch, build_chassis_bottom_deck

    cradle = build_battery_cradle_hatch()
    deck = build_chassis_bottom_deck()

    # Cradle mates flush against bottom deck with zero interference
    assert (cradle ^ deck).volume() < 1e-4, "Battery cradle intersects chassis_bottom_deck!"

    # Exact CSG probe cubes right inside BOTH rear-corner open wrap-around cutouts at Z = -28 mm (0 overlap)
    for label, pt in (
        ("rear-left (-X,+Y) corner end", (-37.2, 24.0, -28.0)),
        ("rear-left (-X,+Y) corner side", (-28.0, 29.7, -28.0)),
        ("rear-right (-X,-Y) corner end", (-37.2, -24.0, -28.0)),
        ("rear-right (-X,-Y) corner side", (-28.0, -29.7, -28.0)),
    ):
        probe = box(1.0, 1.0, 1.0, center=pt)
        assert (cradle ^ probe).is_empty(), f"Battery cradle {label} is blocked by solid plastic!"

    # Lower structural skirt (Z = -42 mm), rear center mounting wall & front bumper (+X) must remain solid
    for label, pt in (
        ("rear-left lower skirt", (-37.2, 24.0, -42.0)),
        ("rear-right lower skirt", (-37.2, -24.0, -42.0)),
        ("rear center ear wall", (-37.2, 0.0, -28.0)),
        ("front +X wall", (37.2, 0.0, -28.0)),
    ):
        probe = box(1.0, 1.0, 1.0, center=pt)
        assert not (cradle ^ probe).is_empty(), f"Battery cradle {label} lost solidity!"

    # Bottom deck matching rear-corner wire reliefs at BOTH (-X,+Y) and (-X,-Y) must be open at Z = -23 mm
    for label, pt in (
        ("bottom deck rear-left corner relief", (-28.0, 31.0, -23.0)),
        ("bottom deck rear-right corner relief", (-28.0, -31.0, -23.0)),
        ("bottom deck rear-left back relief", (-38.0, 22.0, -23.0)),
        ("bottom deck rear-right back relief", (-38.0, -22.0, -23.0)),
    ):
        probe = box(2.0, 2.0, 4.0, center=pt)
        assert (deck ^ probe).is_empty(), f"{label} is blocked by solid plastic!"


def _assert_hole_open_and_backed(
    solid,
    center: Tuple[float, float, float],
    axis: str,
    inner_r: float,
    ring_r_in: float,
    ring_r_out: float,
    height: float,
    label: str,
    rot_z_deg: float = 0.0,
    translate_xy: Tuple[float, float] = (0.0, 0.0),
) -> None:
    """CSG probe proving a screw hole is open at center AND 360-deg surrounded by solid flange material."""
    from hexapod.cad_generator import cyl

    inner_probe = cyl(inner_r, height, center=center, segments=16, axis=axis)
    ring_probe = cyl(ring_r_out, height, center=center, segments=24, axis=axis) - cyl(
        ring_r_in, height + 1.0, center=center, segments=24, axis=axis
    )
    if rot_z_deg != 0.0:
        inner_probe = inner_probe.rotate([0.0, 0.0, rot_z_deg])
        ring_probe = ring_probe.rotate([0.0, 0.0, rot_z_deg])
    if translate_xy != (0.0, 0.0):
        inner_probe = inner_probe.translate([translate_xy[0], translate_xy[1], 0.0])
        ring_probe = ring_probe.translate([translate_xy[0], translate_xy[1], 0.0])

    assert (solid ^ inner_probe).is_empty(), f"{label}: screw hole center is blocked by solid plastic!"
    ring_vol = ring_probe.volume()
    backed_vol = (solid ^ ring_probe).volume()
    assert backed_vol >= 0.90 * ring_vol, (
        f"{label}: screw hole lacks solid surrounding flange ({backed_vol:.3f}/{ring_vol:.3f} mm^3)"
    )


def test_st3215_factory_dxf_m2_holes_and_m3_horns() -> None:
    """Verify exact asymmetric ST3215.dxf spec constants, all 60 unique M2 holes (120 installed), and 4+4x M3 horns."""
    from hexapod.cad_generator import (
        box,
        build_chassis_bottom_deck,
        build_chassis_top_deck,
        build_coxa_clevis_bracket,
        build_femur_link,
        build_tibia_link,
    )

    # 1. Exact official ST3215.dxf & L_femur constants (including asymmetric sticker boss & wire-side block)
    assert SERVO.shaft_from_front_mm == pytest.approx(10.11)
    assert SERVO.shaft_from_rear_mm == pytest.approx(35.11)
    assert SERVO.span_across_horns_mm == pytest.approx(36.50)
    assert SERVO.horn_front_outer_z_mm == pytest.approx(18.95)
    assert SERVO.horn_rear_outer_z_mm == pytest.approx(-17.55)
    assert SERVO.m2_top_z_mm == pytest.approx(16.40)
    assert SERVO.m2_bot_z_mm == pytest.approx(-15.60)
    assert SERVO.sticker_boss_x_range_mm == pytest.approx((-34.09, -9.16))
    assert SERVO.sticker_boss_half_y_mm == pytest.approx(7.00)
    assert SERVO.sticker_boss_z_mm == pytest.approx(17.50)
    assert SERVO.wire_block_x_range_mm == pytest.approx((-29.71, -17.60))
    assert SERVO.wire_block_half_y_mm == pytest.approx(9.24)
    assert SERVO.wire_block_z_mm == pytest.approx(-17.50)
    assert SERVO.bus_socket_x_range_mm == pytest.approx((-17.33, -10.95))
    assert SERVO.bus_socket_y_range_mm == pytest.approx((-9.50, 9.50))
    assert SERVO.bus_shroud_half_y_mm == pytest.approx(10.70)
    assert SERVO.horn_screw_size == "M3"
    assert KINEMATICS.l_femur_mm == pytest.approx(78.0)

    bot_deck = build_chassis_bottom_deck()
    top_deck = build_chassis_top_deck()
    coxa = build_coxa_clevis_bracket()
    femur = build_femur_link()
    tibia = build_tibia_link()

    bot_m2_count = 0
    top_m2_count = 0
    coxa_m2_count = 0
    femur_m2_count = 0

    # 2. CSG probe ALL 24 bottom + 24 top factory M2 holes for the 6 coxa servos
    for leg in LEG_CONFIGS:
        for mx, my in SERVO.m2_bot_holes_xy_mm:
            _assert_hole_open_and_backed(
                bot_deck,
                center=(mx, my, -16.5),
                axis="z",
                inner_r=0.85,
                ring_r_in=1.55,
                ring_r_out=1.95,
                height=1.2,
                label=f"bottom_deck {leg.name} M2 ({mx}, {my})",
                rot_z_deg=leg.mount_yaw_deg,
                translate_xy=(leg.hip_x_mm, leg.hip_y_mm),
            )
            bot_m2_count += 1
        for mx, my in SERVO.m2_top_holes_xy_mm:
            _assert_hole_open_and_backed(
                top_deck,
                center=(mx, my, 17.3),
                axis="z",
                inner_r=0.85,
                ring_r_in=1.55,
                ring_r_out=1.95,
                height=1.2,
                label=f"top_deck {leg.name} M2 ({mx}, {my})",
                rot_z_deg=leg.mount_yaw_deg,
                translate_xy=(leg.hip_x_mm, leg.hip_y_mm),
            )
            top_m2_count += 1

    # 3. CSG probe ALL 6 asymmetric M2 holes on coxa_clevis_bracket (4x +Y sticker side + 2x lower-front -Y wire side)
    fx = KINEMATICS.l_coxa_mm
    for xs, ys in SERVO.m2_top_holes_xy_mm:
        _assert_hole_open_and_backed(
            coxa,
            center=(fx - ys, 17.2, -xs),
            axis="y",
            inner_r=0.85,
            ring_r_in=1.55,
            ring_r_out=1.95,
            height=1.0,
            label=f"coxa_clevis +Y femur M2 ({xs}, {ys})",
        )
        coxa_m2_count += 1
    for xs, ys in SERVO.m2_bot_holes_xy_mm:
        if xs > -20.0:
            _assert_hole_open_and_backed(
                coxa,
                center=(fx - ys, -16.5, -xs),
                axis="y",
                inner_r=0.85,
                ring_r_in=1.55,
                ring_r_out=1.95,
                height=1.0,
                label=f"coxa_clevis -Y lower-front femur M2 ({xs}, {ys})",
            )
            coxa_m2_count += 1
        else:
            # Upper -Y wire bay must be completely open (no upper wire-side wall obstructing plugs/drop-in)
            assert (coxa ^ box(2.0, 2.0, 2.0, center=(fx - ys, -16.5, -xs))).is_empty(), (
                f"coxa_clevis -Y upper wire bay unexpectedly blocked at ({xs}, {ys})!"
            )

    # 4. CSG probe ALL 6 asymmetric M2 holes on femur_link (4x +Y sticker side + 2x rear -Y wire side)
    tx = KINEMATICS.l_femur_mm
    for xs, ys in SERVO.m2_top_holes_xy_mm:
        _assert_hole_open_and_backed(
            femur,
            center=(tx + xs, 17.2, -ys),
            axis="y",
            inner_r=0.85,
            ring_r_in=1.55,
            ring_r_out=1.95,
            height=1.0,
            label=f"femur_link +Y tibia M2 ({xs}, {ys})",
        )
        femur_m2_count += 1
    for xs, ys in SERVO.m2_bot_holes_xy_mm:
        if xs < -20.0:
            _assert_hole_open_and_backed(
                femur,
                center=(tx + xs, -16.5, -ys),
                axis="y",
                inner_r=0.85,
                ring_r_in=1.55,
                ring_r_out=1.95,
                height=1.0,
                label=f"femur_link -Y rear tibia M2 ({xs}, {ys})",
            )
            femur_m2_count += 1
        else:
            # Front -Y wire bay must be completely open (no front wire-side wall obstructing plugs/+X slide-in)
            assert (femur ^ box(2.0, 2.0, 2.0, center=(tx + xs, -16.5, -ys))).is_empty(), (
                f"femur_link -Y front wire bay unexpectedly blocked at ({xs}, {ys})!"
            )

    assert bot_m2_count == 24
    assert top_m2_count == 24
    assert coxa_m2_count == 6
    assert femur_m2_count == 6
    assert bot_m2_count + top_m2_count + coxa_m2_count + femur_m2_count == 60
    assert bot_m2_count + top_m2_count + 6 * coxa_m2_count + 6 * femur_m2_count == 120

    # 5. CSG probe ALL 4+4 = 8 M3 horn bolt holes (Ø14.0 mm PCD) + exact +19.60 / -17.65 mm flush seating
    pcd_r = SERVO.horn_pcd_mm * 0.5
    for part_name, solid, axis in (
        ("coxa_clevis_bracket", coxa, "z"),
        ("femur_link", femur, "y"),
        ("tibia_link", tibia, "y"),
    ):
        for k in range(4):
            ang = math.radians(45.0 + 90.0 * k)
            dx = pcd_r * math.cos(ang)
            dy = pcd_r * math.sin(ang)
            for side_label, coord_val in (("front +18.95 arm", 20.8), ("rear -17.45 arm", -19.3)):
                pt = (dx, dy, coord_val) if axis == "z" else (dx, coord_val, dy)
                _assert_hole_open_and_backed(
                    solid,
                    center=pt,
                    axis=axis,
                    inner_r=1.35,  # Ø2.70 probe strictly inside Ø3.40 M3 clearance hole (fails old Ø2.35 M2!)
                    ring_r_in=2.05,
                    ring_r_out=2.55,
                    height=2.0,
                    label=f"{part_name} {side_label} M3 horn #{k}",
                )

        # Verify exact horn-seating planes (36.50 mm on coxa/tibia; 37.10 mm raised Ø21 mm slip-fit pads + 39.60 mm arms on femur)
        if part_name == "femur_link":
            for r_probe in (6.0, 9.0):
                def _pad_probe(val: float, r_val: float = r_probe):
                    return box(0.4, 0.16, 0.4, center=(-r_val, val, 0.0))

                assert (solid ^ _pad_probe(19.13)).is_empty(), f"{part_name} front pad encroaches inside +19.25 mm!"
                assert not (solid ^ _pad_probe(19.37)).is_empty(), f"{part_name} front pad missing solid at +19.25 mm!"
                assert (solid ^ _pad_probe(-17.73)).is_empty(), f"{part_name} rear pad encroaches inside -17.85 mm!"
                assert not (solid ^ _pad_probe(-17.97)).is_empty(), f"{part_name} rear pad missing solid at -17.85 mm!"
            # Outside R=10.5 mm horn pad (e.g. R=11.5 mm where M2 pan heads sit), inner arm walls step out to +20.15 / -19.45 mm!
            assert (solid ^ box(0.4, 0.16, 0.4, center=(-11.5, 20.00, 0.0))).is_empty(), "femur +Y arm lacks M2 head relief!"
            assert (solid ^ box(0.4, 0.16, 0.4, center=(-11.5, -19.30, 0.0))).is_empty(), "femur -Y arm lacks M2 head relief!"
        else:
            for r_probe in (6.0, 11.0):
                def _rim_probe(val: float, r_val: float = r_probe):
                    c = (-r_val, 0.0, val) if axis == "z" else (-r_val, val, 0.0)
                    s = (0.4, 0.4, 0.16) if axis == "z" else (0.4, 0.16, 0.4)
                    return box(*s, center=c)

                assert (solid ^ _rim_probe(18.83)).is_empty(), f"{part_name} front arm encroaches inside +18.95 mm (R={r_probe})!"
                assert not (solid ^ _rim_probe(19.07)).is_empty(), f"{part_name} front arm missing solid at +18.95 mm (R={r_probe})!"
                assert (solid ^ _rim_probe(-17.43)).is_empty(), f"{part_name} rear arm encroaches inside -17.55 mm (R={r_probe})!"
                assert not (solid ^ _rim_probe(-17.67)).is_empty(), f"{part_name} rear arm missing solid at -17.55 mm (R={r_probe})!"


def _stl_to_manifold(path: Path):
    """Load a binary STL from disk directly into an exact manifold3d.Manifold solid."""
    import manifold3d as m3d

    tm = trimesh.load(path, force="mesh")
    assert isinstance(tm, trimesh.Trimesh) and tm.is_watertight
    mesh = m3d.Mesh(
        vert_properties=np.asarray(tm.vertices, dtype=np.float32),
        tri_verts=np.asarray(tm.faces, dtype=np.uint32),
    )
    solid = m3d.Manifold(mesh)
    assert not solid.is_empty() and solid.volume() > 0.0
    return solid


def test_true_st3215_dxf_static_and_slide_in_clearance() -> None:
    """Verify 0.00 mm^3 static, 3-pin plug keepout, and slide-in sweep clearance against the exact asymmetric ST3215.dxf solid."""
    from hexapod.cad_generator import box_bounds, cyl, union_all

    # Build the exact asymmetric ST3215.dxf servo solid independently from blueprint coordinates:
    # - Mid-body (29.00 mm): X in [-35.11, +10.11], Y in [-12.36, +12.36], Z in [-14.10, +14.90]
    # - Top (+Z) M2 step: X in [-35.11, -5.69], Y in [-12.36, +12.36], Z in [+14.90, +16.40]
    # - Top (+Z) 14.00 mm sticker boss: X in [-34.09, -9.16], Y in [-7.00, +7.00], Z in [+16.40, +17.50]
    # - Bottom (-Z) M2 step: X in [-35.11, -5.69], Y in [-12.36, +12.36], Z in [-15.60, -14.10]
    # - Bottom (-Z) 18.48 mm wire-side raised rear block: X in [-29.71, -17.60], Y in [-9.24, +9.24], Z in [-17.50, -15.60]
    # - Front 25T spline + bearing collar (+Z) & coaxial rear idler boss (-Z)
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
    # Twin 3-pin TTL bus cable plug keepout volume (5264/2.54 plugs seated into -Z sockets)
    plug_keepout = box_bounds(-17.33, -10.95, -9.80, 9.80, -24.0, -15.60)

    # Load all 4 updated exported STLs directly from disk so we verify shipped binary geometry
    bot_deck = _stl_to_manifold(STL_DIR / "chassis_bottom_deck_x1.stl")
    top_deck = _stl_to_manifold(STL_DIR / "chassis_top_deck_x1.stl")
    coxa = _stl_to_manifold(STL_DIR / "coxa_clevis_bracket_x6.stl")
    femur = _stl_to_manifold(STL_DIR / "femur_link_x6.stl")

    slide_steps_mm = (2.0, 6.0, 12.0, 20.0, 30.0, 42.0)

    # 1 & 2. Coxa servos on chassis_bottom_deck (all 6 hips) & chassis_top_deck (all 6 hips)
    for leg in LEG_CONFIGS:
        coxa_servo_world = dxf_servo.rotate([0.0, 0.0, leg.mount_yaw_deg]).translate([leg.hip_x_mm, leg.hip_y_mm, 0.0])
        coxa_plug_world = plug_keepout.rotate([0.0, 0.0, leg.mount_yaw_deg]).translate([leg.hip_x_mm, leg.hip_y_mm, 0.0])

        # Static seated intersection (0.00 mm^3)
        assert (bot_deck ^ coxa_servo_world).volume() < 1e-4, f"{leg.name} DXF servo collides with bottom_deck!"
        assert (bot_deck ^ coxa_plug_world).volume() < 1e-4, f"{leg.name} 3-pin plug keepout collides with bottom_deck!"
        assert (top_deck ^ coxa_servo_world).volume() < 1e-4, f"{leg.name} DXF servo collides with top_deck!"
        assert (top_deck ^ coxa_plug_world).volume() < 1e-4, f"{leg.name} 3-pin plug keepout collides with top_deck!"

        # Slide-in sweeps: coxa servo dropping straight down (+Z) onto bottom_deck; top_deck lowering straight down (+Z)
        for t in slide_steps_mm:
            dropped_servo = coxa_servo_world.translate([0.0, 0.0, t])
            dropped_plug = coxa_plug_world.translate([0.0, 0.0, t])
            assert (bot_deck ^ dropped_servo).volume() < 1e-4, (
                f"{leg.name} coxa servo collides with bottom_deck during +Z drop-in at t={t} mm!"
            )
            assert (bot_deck ^ dropped_plug).volume() < 1e-4, (
                f"{leg.name} 3-pin plug collides with bottom_deck during +Z drop-in at t={t} mm!"
            )

            lowered_servo_rel = coxa_servo_world.translate([0.0, 0.0, -t])
            lowered_plug_rel = coxa_plug_world.translate([0.0, 0.0, -t])
            assert (top_deck ^ lowered_servo_rel).volume() < 1e-4, (
                f"{leg.name} top_deck collides with coxa servo during +Z lowering at t={t} mm!"
            )
            assert (top_deck ^ lowered_plug_rel).volume() < 1e-4, (
                f"{leg.name} top_deck collides with 3-pin plug during +Z lowering at t={t} mm!"
            )

    # 3. Femur servo sliding straight down from +Z open top into coxa_clevis_bracket
    femur_xform = [
        [0.0, -1.0, 0.0, KINEMATICS.l_coxa_mm],
        [0.0, 0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
    ]
    femur_servo = dxf_servo.transform(femur_xform)
    femur_plug = plug_keepout.transform(femur_xform)

    assert (coxa ^ femur_servo).volume() < 1e-4, "DXF femur servo collides statically with coxa_clevis_bracket!"
    assert (coxa ^ femur_plug).volume() < 1e-4, "Femur 3-pin plug keepout collides statically with coxa_clevis_bracket!"
    for t in slide_steps_mm:
        assert (coxa ^ femur_servo.translate([0.0, 0.0, t])).volume() < 1e-4, (
            f"Femur servo collides with coxa_clevis_bracket during +Z open-top drop-in at t={t} mm!"
        )
        assert (coxa ^ femur_plug.translate([0.0, 0.0, t])).volume() < 1e-4, (
            f"Femur 3-pin plug collides with coxa_clevis_bracket during +Z open-top drop-in at t={t} mm!"
        )

    # 4. Tibia servo sliding straight in from +X open front into femur_link
    tibia_servo = dxf_servo.rotate([-90.0, 0.0, 0.0]).translate([KINEMATICS.l_femur_mm, 0.0, 0.0])
    tibia_plug = plug_keepout.rotate([-90.0, 0.0, 0.0]).translate([KINEMATICS.l_femur_mm, 0.0, 0.0])

    assert (femur ^ tibia_servo).volume() < 1e-4, "DXF tibia servo collides statically with femur_link!"
    assert (femur ^ tibia_plug).volume() < 1e-4, "Tibia 3-pin plug keepout collides statically with femur_link!"
    for t in slide_steps_mm:
        assert (femur ^ tibia_servo.translate([t, 0.0, 0.0])).volume() < 1e-4, (
            f"Tibia servo collides with femur_link during +X open-front slide-in at t={t} mm!"
        )
        assert (femur ^ tibia_plug.translate([t, 0.0, 0.0])).volume() < 1e-4, (
            f"Tibia 3-pin plug collides with femur_link during +X open-front slide-in at t={t} mm!"
        )


def test_full_range_joint_swing_clearances() -> None:
    """Programmatically sweep coxa, femur, and tibia across full joint limits and assert 0.00 mm^3 interference."""
    from hexapod.cad_generator import (
        build_chassis_bottom_deck,
        build_chassis_top_deck,
        build_coxa_clevis_bracket,
        build_femur_link,
        build_hw_sts3215_servo,
        build_tibia_link,
    )

    bot_deck = build_chassis_bottom_deck()
    top_deck = build_chassis_top_deck()
    coxa = build_coxa_clevis_bracket()
    femur = build_femur_link()
    tibia = build_tibia_link()
    servo = build_hw_sts3215_servo()

    # 1. Coxa yaw sweep [-45, 0, +45] deg across ALL 6 hips vs bottom deck, top deck, and mounted coxa servo
    for leg in LEG_CONFIGS:
        coxa_servo_world = servo.rotate([0.0, 0.0, leg.mount_yaw_deg]).translate([leg.hip_x_mm, leg.hip_y_mm, 0.0])
        assert (bot_deck ^ coxa_servo_world).volume() < 1e-4, f"{leg.name} coxa servo intersects bottom deck!"
        assert (top_deck ^ coxa_servo_world).volume() < 1e-4, f"{leg.name} coxa servo intersects top deck!"
        for qc_deg in (-45.0, 0.0, 45.0):
            coxa_posed = coxa.rotate([0.0, 0.0, leg.mount_yaw_deg + qc_deg]).translate(
                [leg.hip_x_mm, leg.hip_y_mm, 0.0]
            )
            assert (coxa_posed ^ bot_deck).volume() < 1e-4, (
                f"{leg.name} coxa_clevis interferes with bottom deck at {qc_deg} deg"
            )
            assert (coxa_posed ^ top_deck).volume() < 1e-4, (
                f"{leg.name} coxa_clevis interferes with top deck at {qc_deg} deg"
            )
            assert (coxa_posed ^ coxa_servo_world).volume() < 1e-4, (
                f"{leg.name} coxa_clevis interferes with coxa servo at {qc_deg} deg"
            )

    # 2. Femur pitch sweep [-65, 0, +20, +75] deg vs coxa_clevis_bracket and vertical femur servo
    # r_femur_servo_local: x_coxa = 46 - y_s, y_coxa = +z_s, z_coxa = -x_s
    femur_servo_in_coxa = servo.transform(
        [
            [0.0, -1.0, 0.0, KINEMATICS.l_coxa_mm],
            [0.0, 0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
        ]
    )
    assert (coxa ^ femur_servo_in_coxa).volume() < 1e-4, "Femur servo intersects coxa_clevis_bracket!"
    for qf_deg in (-65.0, 0.0, 20.0, 75.0):
        femur_posed = femur.rotate([0.0, -qf_deg, 0.0]).translate([KINEMATICS.l_coxa_mm, 0.0, 0.0])
        assert (femur_posed ^ coxa).volume() < 1e-4, f"femur_link interferes with coxa_clevis at {qf_deg} deg"
        assert (femur_posed ^ femur_servo_in_coxa).volume() < 1e-4, (
            f"femur_link interferes with femur servo at {qf_deg} deg"
        )

    # 3. Tibia pitch sweep [-135, -105, -25] deg vs femur_link and horizontal tibia servo
    # r_tibia_servo_local = Rx(-90): x_fem = 78 + x_s, y_fem = +z_s, z_fem = -y_s
    tibia_servo_in_femur = servo.rotate([-90.0, 0.0, 0.0]).translate([KINEMATICS.l_femur_mm, 0.0, 0.0])
    assert (femur ^ tibia_servo_in_femur).volume() < 1e-4, "Tibia servo intersects femur_link!"
    for qt_deg in (-135.0, -105.0, -25.0):
        tibia_posed = tibia.rotate([0.0, -qt_deg, 0.0]).translate([KINEMATICS.l_femur_mm, 0.0, 0.0])
        assert (tibia_posed ^ femur).volume() < 1e-4, f"tibia_link interferes with femur_link at {qt_deg} deg"
        assert (tibia_posed ^ tibia_servo_in_femur).volume() < 1e-4, (
            f"tibia_link interferes with tibia servo at {qt_deg} deg"
        )


# ---------------------------------------------------------------------------
# 2. Hardware visual reference STLs
# ---------------------------------------------------------------------------


def test_stale_rpi3b_hardware_stl_removed() -> None:
    stale = HW_STL_DIR / "rpi3b.stl"
    assert not stale.exists(), f"Stale Pi 3B hardware STL must not exist: {stale}"
    assert PROJECT_NAME == "Hexapod"
    assert RPI5.height_mm == pytest.approx(16.0)
    assert RPI5.mass_g == pytest.approx(46.0)
    assert RPI5.total_logic_power_w == pytest.approx(8.0)


@pytest.mark.parametrize("filename", EXPECTED_HARDWARE_STLS)
def test_hardware_reference_stl_loads_cleanly(filename: str) -> None:
    path = HW_STL_DIR / filename
    assert path.exists(), f"Missing hardware STL: {path}"
    assert path.stat().st_size > 84, f"Hardware STL too small: {path}"

    mesh = trimesh.load(path, force="mesh")
    assert isinstance(mesh, trimesh.Trimesh)
    assert len(mesh.vertices) > 0 and len(mesh.faces) > 0
    assert np.all(np.isfinite(mesh.vertices))
    assert mesh.volume > 0.0, f"Hardware STL has non-positive volume: {filename}"


# ---------------------------------------------------------------------------
# 3. Manifest completeness & disk consistency
# ---------------------------------------------------------------------------


def test_manifest_printable_parts_complete(manifest: dict) -> None:
    printable = manifest.get("printable_parts", {})
    assert len(printable) == len(EXPECTED_PRINTABLE_STLS), (
        f"Expected {len(EXPECTED_PRINTABLE_STLS)} printable parts, found {len(printable)}"
    )

    filenames_in_manifest = {p["filename"] for p in printable.values()}
    assert filenames_in_manifest == set(EXPECTED_PRINTABLE_STLS)

    required_fields = (
        "part_id",
        "name",
        "filename",
        "mesh_path",
        "qty",
        "bbox_min_mm",
        "bbox_max_mm",
        "extents_mm",
        "volume_cm3",
        "mass_g",
        "total_mass_g",
        "com_mm",
        "inertia_kg_m2",
        "watertight",
        "material",
        "infill_pct",
        "print_orientation",
        "supports",
    )
    for part_id, meta in printable.items():
        for field in required_fields:
            assert field in meta, f"Printable part '{part_id}' missing field '{field}'"
        assert meta["watertight"] is True
        assert meta["volume_cm3"] > 0
        assert meta["mass_g"] > 0
        assert meta["qty"] >= 1
        assert len(meta["inertia_kg_m2"]) == 3 and all(len(row) == 3 for row in meta["inertia_kg_m2"])
        assert np.all(np.isfinite(np.asarray(meta["inertia_kg_m2"], dtype=float)))
        mesh_file = DIST_DIR / meta["mesh_path"]
        assert mesh_file.exists(), f"Manifest mesh_path missing on disk: {mesh_file}"


def test_manifest_assembly_instances_valid(manifest: dict) -> None:
    instances = manifest.get("assembly_instances", [])
    assert len(instances) >= 85, f"Expected full robot assembly instances, got {len(instances)}"

    steps_seen = set()
    servo_ids_seen = set()
    for inst in instances:
        for key in (
            "instance_id",
            "part_id",
            "label",
            "mesh_path",
            "assembly_step",
            "position_mm",
            "quaternion_wxyz",
            "quaternion_xyzw",
            "explode_dir_mm",
        ):
            assert key in inst, f"Assembly instance {inst.get('instance_id')} missing '{key}'"
        mesh_file = DIST_DIR / inst["mesh_path"]
        assert mesh_file.exists(), f"Assembly instance mesh missing on disk: {mesh_file}"
        assert 1 <= int(inst["assembly_step"]) <= 12
        steps_seen.add(int(inst["assembly_step"]))
        if inst.get("servo_id") is not None and inst["part_id"] == "sts3215_servo":
            servo_ids_seen.add(int(inst["servo_id"]))
        # Verify quaternions are unit length
        q_wxyz = np.asarray(inst["quaternion_wxyz"], dtype=float)
        q_xyzw = np.asarray(inst["quaternion_xyzw"], dtype=float)
        assert abs(np.linalg.norm(q_wxyz) - 1.0) < 1e-4
        assert abs(np.linalg.norm(q_xyzw) - 1.0) < 1e-4

    assert servo_ids_seen == set(range(1, 19)), f"Missing servo IDs in assembly_instances: {servo_ids_seen}"
    assert len(manifest.get("assembly_steps", [])) == 12

    mb = manifest["mass_budget"]
    assert 1.8 <= mb["total_robot_mass_kg"] <= 2.4
    com = mb["assembled_com_mm"]
    assert abs(com[0]) < 15.0 and abs(com[1]) < 10.0


# ---------------------------------------------------------------------------
# 4. Programmatic 3D interference check (independent SAT on oriented boxes)
# ---------------------------------------------------------------------------


def _obb_signed_distance_mm(
    c1: np.ndarray,
    r1: np.ndarray,
    h1: np.ndarray,
    c2: np.ndarray,
    r2: np.ndarray,
    h2: np.ndarray,
) -> float:
    """Compute separating-axis minimum gap (mm) between two 3D OBBs.

    Returns > 0 if separated (a lower bound on true Euclidean separation along the best SAT axis),
    or <= 0 if overlapping along every separating axis.
    """
    t = c2 - c1
    axes: List[np.ndarray] = [r1[:, i] for i in range(3)] + [r2[:, i] for i in range(3)]
    for i in range(3):
        for j in range(3):
            cross = np.cross(r1[:, i], r2[:, j])
            norm = float(np.linalg.norm(cross))
            if norm > 1e-8:
                axes.append(cross / norm)

    max_sep = -float("inf")
    for axis in axes:
        dist = abs(float(np.dot(t, axis)))
        p1 = sum(h1[k] * abs(float(np.dot(r1[:, k], axis))) for k in range(3))
        p2 = sum(h2[k] * abs(float(np.dot(r2[:, k], axis))) for k in range(3))
        sep = dist - (p1 + p2)
        if sep > max_sep:
            max_sep = sep
    return max_sep


def _coxa_servo_obb(hip_x: float, hip_y: float, mount_yaw_deg: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact STS3215 body OBB in chassis mm coordinates for a coxa servo."""
    # In leg local frame, output shaft is at X=0, body spans X in [-35.11, +10.11], Y in [-12.36, +12.36], Z in [-17.5, +17.5]
    local_center_x = (SERVO.shaft_from_front_mm - SERVO.shaft_from_rear_mm) * 0.5
    rot = Rotation.from_euler("z", mount_yaw_deg, degrees=True).as_matrix()
    center = np.array([hip_x, hip_y, 0.0]) + rot @ np.array([local_center_x, 0.0, 0.0])
    half_extents = np.array([SERVO.length_mm * 0.5, SERVO.width_mm * 0.5, SERVO.height_mm * 0.5])
    return center, rot, half_extents


def test_3d_interference_coxa_servos_and_battery() -> None:
    coxa_obbs: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        leg.name: _coxa_servo_obb(leg.hip_x_mm, leg.hip_y_mm, leg.mount_yaw_deg)
        for leg in LEG_CONFIGS
    }

    # 1. Adjacent coxa servo bodies must not overlap
    names = list(coxa_obbs.keys())
    min_coxa_gap = float("inf")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            gap = _obb_signed_distance_mm(*coxa_obbs[names[i]], *coxa_obbs[names[j]])
            min_coxa_gap = min(min_coxa_gap, gap)
            assert gap > 2.0, (
                f"Coxa servos {names[i]} and {names[j]} overlap or are too close: gap={gap:.2f} mm"
            )

    # 2. KBT 12V battery bay must not intersect any coxa servo
    bat_center = np.array(BATTERY.center_mm, dtype=float)
    bat_rot = np.eye(3)
    bat_half = np.array([BATTERY.length_mm * 0.5, BATTERY.width_mm * 0.5, BATTERY.height_mm * 0.5])

    min_bat_gap = float("inf")
    for leg_name, obb in coxa_obbs.items():
        gap = _obb_signed_distance_mm(bat_center, bat_rot, bat_half, *obb)
        min_bat_gap = min(min_bat_gap, gap)
        assert gap > 1.0, (
            f"Battery intersects or crowds coxa servo {leg_name}: gap={gap:.2f} mm"
        )

    assert min_coxa_gap > 10.0
    assert min_bat_gap > 2.0


def test_3d_interference_top_deck_electronics_and_camera() -> None:
    # Exact envelopes on top deck from spec.py (including bare 16 mm tall Raspberry Pi 5)
    electronics: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        "rpi5": (
            np.array(RPI5.center_mm, dtype=float),
            Rotation.from_euler("z", RPI5.yaw_deg, degrees=True).as_matrix(),
            np.array([RPI5.length_mm * 0.5, RPI5.width_mm * 0.5, RPI5.height_mm * 0.5]),
        ),
        "waveshare": (
            np.array(WAVESHARE.center_mm, dtype=float),
            Rotation.from_euler("z", WAVESHARE.yaw_deg, degrees=True).as_matrix(),
            np.array([WAVESHARE.length_mm * 0.5, WAVESHARE.width_mm * 0.5, WAVESHARE.height_mm * 0.5]),
        ),
        "buck_converter": (
            np.array(BUCK.center_mm, dtype=float),
            Rotation.from_euler("z", BUCK.yaw_deg, degrees=True).as_matrix(),
            np.array([BUCK.length_mm * 0.5, BUCK.width_mm * 0.5, BUCK.height_mm * 0.5]),
        ),
        "wago_pos": (
            np.array(WAGO.pos_12v_center_mm, dtype=float),
            np.eye(3),
            np.array([WAGO.length_mm * 0.5, WAGO.width_mm * 0.5, WAGO.height_mm * 0.5]),
        ),
        "wago_gnd": (
            np.array(WAGO.gnd_center_mm, dtype=float),
            np.eye(3),
            np.array([WAGO.length_mm * 0.5, WAGO.width_mm * 0.5, WAGO.height_mm * 0.5]),
        ),
        "camera": (
            np.array(CAMERA.center_mm, dtype=float),
            Rotation.from_euler("y", CAMERA.tilt_down_deg, degrees=True).as_matrix(),
            np.array([CAMERA.depth_mm * 0.5, CAMERA.board_width_mm * 0.5, CAMERA.board_height_mm * 0.5]),
        ),
    }

    names = list(electronics.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            gap = _obb_signed_distance_mm(*electronics[names[i]], *electronics[names[j]])
            assert gap > 1.0, (
                f"Top-deck components '{names[i]}' and '{names[j]}' overlap or lack clearance: gap={gap:.2f} mm"
            )

    # Verify bare 16 mm tall Pi 5 also clears all 6 coxa servos below the top deck
    for leg in LEG_CONFIGS:
        coxa_obb = _coxa_servo_obb(leg.hip_x_mm, leg.hip_y_mm, leg.mount_yaw_deg)
        gap = _obb_signed_distance_mm(*electronics["rpi5"], *coxa_obb)
        assert gap > 1.0, f"Pi 5 interferes with coxa servo {leg.name}: gap={gap:.2f} mm"

    # Also verify assembled hardware STLs at their manifest transforms match zero-overlap via OBB SAT
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    top_hw_ids = {
        "rpi5_0",
        "waveshare_adapter_0",
        "buck_converter_0",
        "wago_221_pos",
        "wago_221_gnd",
        "uvc_camera_32x32_0",
    }
    hw_obbs: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for inst in manifest["assembly_instances"]:
        if inst["instance_id"] in top_hw_ids:
            mesh = trimesh.load(DIST_DIR / inst["mesh_path"], force="mesh")
            q_xyzw = inst["quaternion_xyzw"]
            rot = Rotation.from_quat(q_xyzw).as_matrix()
            pos = np.array(inst["position_mm"], dtype=float)
            local_center = 0.5 * (mesh.bounds[0] + mesh.bounds[1])
            half_ext = 0.5 * (mesh.bounds[1] - mesh.bounds[0])
            world_center = pos + rot @ local_center
            hw_obbs[inst["instance_id"]] = (world_center, rot, half_ext)

    assert len(hw_obbs) == len(top_hw_ids), f"Missing top-deck hardware instances: {set(hw_obbs) ^ top_hw_ids}"
    hw_names = list(hw_obbs.keys())
    for i in range(len(hw_names)):
        for j in range(i + 1, len(hw_names)):
            gap = _obb_signed_distance_mm(*hw_obbs[hw_names[i]], *hw_obbs[hw_names[j]])
            assert gap > 1.0, (
                f"Manifest hardware STLs '{hw_names[i]}' and '{hw_names[j]}' interfere: gap={gap:.2f} mm"
            )

    # Confirm actual rpi5.stl OBB clears all 6 coxa servo STLs too
    for leg in LEG_CONFIGS:
        coxa_obb = _coxa_servo_obb(leg.hip_x_mm, leg.hip_y_mm, leg.mount_yaw_deg)
        gap = _obb_signed_distance_mm(*hw_obbs["rpi5_0"], *coxa_obb)
        assert gap > 1.0, f"Manifest rpi5.stl interferes with coxa servo {leg.name}: gap={gap:.2f} mm"


def test_top_deck_zero_electronics_interference() -> None:
    """Verify shipped chassis_top_deck_x1.stl has 0.0000 mm^3 CSG overlap with all mounted top-deck electronics & camera mount."""
    from hexapod.cad_generator import (
        build_hw_buck_converter,
        build_hw_rpi5,
        build_hw_wago_221,
        build_hw_waveshare_adapter,
    )

    top_deck = _stl_to_manifold(STL_DIR / "chassis_top_deck_x1.stl")
    cam_mount = _stl_to_manifold(STL_DIR / "camera_mount_32x32_x1.stl").translate([80.0, 0.0, 26.0])
    mounted = {
        "waveshare_adapter": build_hw_waveshare_adapter()
        .rotate([0.0, 0.0, WAVESHARE.yaw_deg])
        .translate(list(WAVESHARE.center_mm)),
        "rpi5": build_hw_rpi5().rotate([0.0, 0.0, RPI5.yaw_deg]).translate(list(RPI5.center_mm)),
        "buck_converter": build_hw_buck_converter()
        .rotate([0.0, 0.0, BUCK.yaw_deg])
        .translate(list(BUCK.center_mm)),
        "wago_pos_12v": build_hw_wago_221().translate(list(WAGO.pos_12v_center_mm)),
        "wago_gnd": build_hw_wago_221().translate(list(WAGO.gnd_center_mm)),
        "camera_mount_32x32": cam_mount,
    }
    for name, solid in mounted.items():
        vol = (top_deck ^ solid).volume()
        assert vol < 1e-6, f"chassis_top_deck_x1.stl collides with mounted {name}: {vol:.6f} mm^3"


def test_top_deck_cable_management_openings() -> None:
    """Verify all 10 top-deck cable pass-through bays, 6 harness zip-tie slots, +/-X buck gaps, and 0.0000 mm^3 saddle overlap."""
    from hexapod.cad_generator import _coxa_servo_saddle, box, rounded_rect_extrude

    deck = _stl_to_manifold(STL_DIR / "chassis_top_deck_x1.stl")
    saddles_add, _ = _coxa_servo_saddle(is_top=True)

    # 1. All 10 open-airspace cable pass-through bays (matches build_chassis_top_deck)
    cable_bays = (
        ("rear battery 12V bay (between WAGOs)", -64.0, 0.0, 9.5, 15.0, 3.0),
        ("central power & USB corridor", 0.0, 14.0, 12.0, 20.0, 3.5),
        ("Pi 5 cooling & central trunk bay", 41.0, 0.0, 28.0, 34.0, 5.0),
        ("Waveshare under-board bus trunk bay", -28.0, 27.0, 11.0, 18.0, 3.0),
        ("Waveshare-Buck 12V wire trough", -30.0, 5.5, 14.0, 5.6, 2.2),
        ("FL/ML perimeter motor bus bay", 22.0, 44.0, 12.0, 8.0, 2.8),
        ("FR/MR perimeter motor bus bay", 22.0, -44.0, 12.0, 8.0, 2.8),
        ("RR/Buck perimeter motor bus bay", -24.0, -42.5, 13.0, 8.0, 2.8),
        ("front cam USB bay (-Y)", 75.0, -28.0, 7.5, 9.0, 2.5),
        ("front cam / FL bay (+Y)", 75.0, 28.0, 7.5, 9.0, 2.5),
    )
    assert len(cable_bays) == 10
    for label, cx, cy, sx, sy, rad in cable_bays:
        probe = rounded_rect_extrude(sx - 1.0, sy - 1.0, max(rad - 0.5, 0.5), 19.0, 27.0).translate([cx, cy, 0.0])
        assert (deck ^ probe).is_empty(), f"Top-deck cable bay '{label}' is blocked at ({cx}, {cy})!"
        bay_cut = rounded_rect_extrude(sx, sy, rad, 16.0, 26.0).translate([cx, cy, 0.0])
        saddle_overlap = (saddles_add ^ bay_cut).volume()
        assert saddle_overlap < 1e-6, (
            f"Top-deck cable bay '{label}' overlaps top coxa servo saddle: {saddle_overlap:.6f} mm^3"
        )

    # 2. Wide-open 22 mm end gaps in BOTH shorter (+/-X) bumper ends of the KLUNOXJ buck bed at (-24, -15)
    bx, by = BUCK.center_mm[0], BUCK.center_mm[1]
    for end_lbl, ex in (("buck -X ear/wire gap", bx - 24.2), ("buck +X ear/wire gap", bx + 24.2)):
        ear_probe = box(4.0, 20.0, 3.2, center=(ex, by, 29.8))
        assert (deck ^ ear_probe).is_empty(), f"KLUNOXJ buck short-side '{end_lbl}' is blocked at X={ex}!"

    # 3. All 6 flush harness zip-tie anchor slots (cable bundles only, zero zip ties on electronics)
    zip_slots = (
        ("zip FL/ML", 17.0, 53.0, 2.8, 6.0),
        ("zip FR/MR", 17.0, -53.0, 2.8, 6.0),
        ("zip RR/MR", -17.0, -53.0, 2.8, 6.0),
        ("zip rear battery trunk", -55.0, 0.0, 2.6, 6.0),
        ("zip central corridor +Y", 9.0, 14.0, 2.6, 6.0),
        ("zip central corridor -Y", 9.0, -2.0, 2.6, 6.0),
    )
    assert len(zip_slots) == 6
    for label, zx, zy, zsx, zsy in zip_slots:
        probe = box(zsx - 0.8, zsy - 1.2, 8.0, center=(zx, zy, 23.0))
        assert (deck ^ probe).is_empty(), f"Top-deck harness zip-tie slot '{label}' blocked at ({zx}, {zy})!"
        slot_cut = box(zsx, zsy, 10.0, center=(zx, zy, 21.0))
        saddle_overlap = (saddles_add ^ slot_cut).volume()
        assert saddle_overlap < 1e-6, (
            f"Top-deck zip-tie slot '{label}' overlaps top coxa servo saddle: {saddle_overlap:.6f} mm^3"
        )


def test_top_deck_blind_inserts_and_wago_snap_clips() -> None:
    """Verify all 10 blind top-entry pockets (Pi M2.5, Waveshare SO-101 teardrops, Buck M3), 24x M2 bores, and WAGO snap-clips."""
    from hexapod.cad_generator import box, box_bounds, build_hw_wago_221, cyl

    top_deck = _stl_to_manifold(STL_DIR / "chassis_top_deck_x1.stl")
    z0, z1 = CHASSIS.top_deck_z_min_mm, CHASSIS.top_deck_z_max_mm  # 20.0, 26.0

    # --- 1. Pi 5: 4x M2.5 blind heat-set pockets (Ø3.60 x 5.5 mm in Z=26..33 bosses -> 7.5 mm solid floor) ---
    px, py = RPI5.center_mm[0], RPI5.center_mm[1]
    ca, sa = math.cos(math.radians(RPI5.yaw_deg)), math.sin(math.radians(RPI5.yaw_deg))
    pi_boss_top = z1 + RPI5.standoff_z_mm  # 33.0
    pi_pocket_bot = pi_boss_top - PRINT.m25_heatset_depth_mm  # 27.5
    pi_pockets = 0
    for hx_p in (-39.0, 19.0):
        for hy_p in (-24.5, 24.5):
            hx = px + ca * hx_p - sa * hy_p
            hy = py + sa * hx_p + ca * hy_p
            # Open top entry down into blind pocket
            entry_probe = cyl(
                PRINT.m25_heatset_hole_d_mm * 0.5 - 0.25,
                PRINT.m25_heatset_depth_mm - 0.3,
                center=(hx, hy, 0.5 * (pi_pocket_bot + 0.4 + pi_boss_top + 0.1)),
                segments=24,
            )
            assert (top_deck ^ entry_probe).volume() < 1e-6, f"Pi 5 M2.5 blind pocket blocked at ({hx}, {hy})!"
            # Surrounding Ø7.6 mm boss wall intact
            rim_probe = cyl(3.5, 4.4, center=(hx, hy, pi_boss_top - 2.6), segments=28) - cyl(
                2.3, 5.4, center=(hx, hy, pi_boss_top - 2.6), segments=28
            )
            assert (top_deck ^ rim_probe).volume() >= 0.95 * rim_probe.volume(), (
                f"Pi 5 M2.5 boss rim compromised at ({hx}, {hy})!"
            )
            # 100% blind unbroken solid floor beneath pocket (Z = 20.1..27.3, never piercing Z = 20.0)
            floor_probe = cyl(1.65, pi_pocket_bot - z0 - 0.3, center=(hx, hy, 0.5 * (z0 + 0.15 + pi_pocket_bot - 0.15)), segments=24)
            assert (top_deck ^ floor_probe).volume() >= 0.99 * floor_probe.volume(), (
                f"Pi 5 M2.5 pocket floor pierced or voided at ({hx}, {hy})!"
            )
            pi_pockets += 1
    assert pi_pockets == 4

    # --- 2. Waveshare: 4x SO-ARM101 Ø5.00 mm blind teardrop press-in sockets (depth 4.5 mm -> 6.5 mm solid floor) ---
    wx, wy = WAVESHARE.center_mm[0], WAVESHARE.center_mm[1]
    wca, wsa = math.cos(math.radians(WAVESHARE.yaw_deg)), math.sin(math.radians(WAVESHARE.yaw_deg))
    ws_boss_top = z1 + WAVESHARE.standoff_z_mm  # 31.0
    ws_pocket_bot = ws_boss_top - PRINT.so101_teardrop_depth_mm  # 26.5
    ws_pockets = 0
    for dx in (-WAVESHARE.mount_pitch_x_mm * 0.5, WAVESHARE.mount_pitch_x_mm * 0.5):
        for dy in (-WAVESHARE.mount_pitch_y_mm * 0.5, WAVESHARE.mount_pitch_y_mm * 0.5):
            hx = wx + wca * dx - wsa * dy
            hy = wy + wsa * dx + wca * dy
            # Circular main bore open at top entry
            entry_probe = cyl(
                PRINT.so101_teardrop_d_mm * 0.5 - 0.25,
                PRINT.so101_teardrop_depth_mm - 0.3,
                center=(hx, hy, 0.5 * (ws_pocket_bot + 0.4 + ws_boss_top + 0.1)),
                segments=32,
            )
            assert (top_deck ^ entry_probe).volume() < 1e-6, f"Waveshare teardrop bore blocked at ({hx}, {hy})!"
            # 45-deg teardrop +Y apex open (apex tip sits at +r*sqrt(2) = +3.536 mm)
            apex_probe = box(0.6, 0.6, 4.0, center=(hx, hy + 2.85, 29.0))
            assert (top_deck ^ apex_probe).volume() < 1e-6, f"Waveshare teardrop apex blocked at ({hx}, {hy})!"
            # Outer Ø9.2 mm boss rim 100% unbroken
            rim_probe = cyl(4.45, 3.8, center=(hx, hy, ws_boss_top - 2.3), segments=32) - cyl(
                3.75, 4.8, center=(hx, hy, ws_boss_top - 2.3), segments=32
            )
            assert (top_deck ^ rim_probe).volume() >= 0.99 * rim_probe.volume(), (
                f"Waveshare teardrop outer rim breached at ({hx}, {hy})!"
            )
            # 100% blind unbroken solid floor beneath socket (Z = 20.1..26.3, never piercing Z = 20.0)
            floor_probe = cyl(2.30, ws_pocket_bot - z0 - 0.3, center=(hx, hy, 0.5 * (z0 + 0.15 + ws_pocket_bot - 0.15)), segments=28)
            assert (top_deck ^ floor_probe).volume() >= 0.99 * floor_probe.volume(), (
                f"Waveshare teardrop floor pierced or voided at ({hx}, {hy})!"
            )
            ws_pockets += 1
    assert ws_pockets == 4

    # --- 3. KLUNOXJ Buck: 2x M3 blind heat-set pockets at 56.0 mm pitch (Ø4.20 x 5.8 mm -> 2.2 mm solid floor) ---
    assert BUCK.mount_pitch_mm == pytest.approx(56.0)
    bx, by = BUCK.center_mm[0], BUCK.center_mm[1]
    z_bed = z1 + BUCK.bed_z_mm  # 28.0
    buck_pocket_bot = z_bed - PRINT.m3_heatset_depth_mm  # 22.2
    buck_xs = (bx - BUCK.mount_pitch_mm * 0.5, bx + BUCK.mount_pitch_mm * 0.5)
    assert abs(buck_xs[1] - buck_xs[0]) == pytest.approx(56.0)
    for mx in buck_xs:
        entry_probe = cyl(
            PRINT.m3_heatset_hole_d_mm * 0.5 - 0.25,
            PRINT.m3_heatset_depth_mm - 0.3,
            center=(mx, by, 0.5 * (buck_pocket_bot + 0.4 + z_bed + 0.1)),
            segments=24,
        )
        assert (top_deck ^ entry_probe).volume() < 1e-6, f"Buck M3 blind pocket blocked at ({mx}, {by})!"
        rim_probe = cyl(4.2, 4.6, center=(mx, by, z_bed - 2.8), segments=28) - cyl(
            2.6, 5.6, center=(mx, by, z_bed - 2.8), segments=28
        )
        assert (top_deck ^ rim_probe).volume() >= 0.95 * rim_probe.volume(), (
            f"Buck M3 boss rim compromised at ({mx}, {by})!"
        )
        floor_probe = cyl(1.90, buck_pocket_bot - z0 - 0.3, center=(mx, by, 0.5 * (z0 + 0.15 + buck_pocket_bot - 0.15)), segments=24)
        assert (top_deck ^ floor_probe).volume() >= 0.99 * floor_probe.volume(), (
            f"Buck M3 pocket floor pierced Z=20.0 at ({mx}, {by})!"
        )
    assert pi_pockets + ws_pockets + len(buck_xs) == 10

    # --- 4. All 24 top coxa M2 vertical screwdriver bores (Ø4.5 mm, Z = 18.3/19.7..80.0) 100% clear on bare top deck ---
    m2_bore_count = 0
    for leg in LEG_CONFIGS:
        for mx, my in SERVO.m2_top_holes_xy_mm:
            z_start = 18.3 if mx > -20.0 else 19.7
            bore_cyl = (
                cyl(2.25, 80.0 - z_start, center=(mx, my, 0.5 * (z_start + 80.0)), segments=36)
                .rotate([0.0, 0.0, leg.mount_yaw_deg])
                .translate([leg.hip_x_mm, leg.hip_y_mm, 0.0])
            )
            overlap = (top_deck ^ bore_cyl).volume()
            assert overlap < 1e-6, (
                f"Top coxa M2 vertical screwdriver bore blocked on {leg.name} ({mx}, {my}): {overlap:.6f} mm^3"
            )
            m2_bore_count += 1
    assert m2_bore_count == 24

    # --- 5. Both WAGO 221-413 snap-in cradles: solid side-clip retention + 100% open top lever flip envelope ---
    for label, w_center in (("+12V WAGO", WAGO.pos_12v_center_mm), ("GND WAGO", WAGO.gnd_center_mm)):
        wx0, wy0, wz0 = w_center
        # Side retention walls + beveled inward snap lips present on both +Y and -Y sides, plus -X backstop
        for side_sign in (-1.0, 1.0):
            wall_probe = box(6.0, 1.0, 3.0, center=(wx0, wy0 + side_sign * 10.6, 29.0))
            assert (top_deck ^ wall_probe).volume() >= 0.95 * wall_probe.volume(), (
                f"{label} snap-clip side wall missing at sign={side_sign}!"
            )
            lip_probe = box(6.0, 0.3, 0.25, center=(wx0, wy0 + side_sign * 9.55, 32.25))
            assert (top_deck ^ lip_probe).volume() >= 0.90 * lip_probe.volume(), (
                f"{label} beveled snap lip missing at sign={side_sign}!"
            )
        backstop_probe = box(1.2, 16.0, 3.0, center=(wx0 - 10.7, wy0, 28.0))
        assert (top_deck ^ backstop_probe).volume() >= 0.95 * backstop_probe.volume(), (
            f"{label} -X backstop missing!"
        )
        # Wide-open +X wire entry (14.65 mm wide)
        wire_entry = box_bounds(wx0 + 9.6, wx0 + 13.0, wy0 - 7.0, wy0 + 7.0, 26.2, 34.0)
        assert (top_deck ^ wire_entry).volume() < 1e-6, f"{label} +X wire entry is obstructed!"
        # Entire top orange lever flip envelope (19.0 x 15.6 mm above Z = 32.0..48.0 mm) 0.0000 mm^3 unobstructed
        lever_envelope = box(19.0, 15.6, 16.0, center=(wx0, wy0, 40.0))
        lever_overlap = (top_deck ^ lever_envelope).volume()
        assert lever_overlap < 1e-6, f"{label} top lever flip envelope obstructed: {lever_overlap:.6f} mm^3"
        # Seated WAGO housing clears cradle with 0.0000 mm^3 overlap
        wago_solid = build_hw_wago_221().translate([wx0, wy0, wz0])
        assert (top_deck ^ wago_solid).volume() < 1e-6, f"{label} housing interferes with snap-in cradle!"


def test_femur_clevis_clears_coxa_m2_screw_heads() -> None:
    """Verify stepped-relief femur_link_x6.stl has 0.00 mm^3 collision with all 6x M2 pan-head screws on coxa_clevis across [-65, +75] deg."""
    from hexapod.cad_generator import build_coxa_clevis_bracket, build_femur_link, cyl, union_all

    coxa = build_coxa_clevis_bracket()
    femur = build_femur_link()
    fx = KINEMATICS.l_coxa_mm
    y_pos_out = SERVO.m2_top_z_mm + 2.25
    y_neg_out = SERVO.m2_bot_z_mm - 1.65
    head_r, head_h = 2.0, 1.5  # Realistic Ø4.0 x 1.5 mm DIN 7985 / PA2.0 pan-head screws

    screws = []
    for xs, ys in SERVO.m2_top_holes_xy_mm:
        screws.append(cyl(head_r, head_h, center=(fx - ys, y_pos_out - 0.8 + head_h * 0.5, -xs), segments=20, axis="y"))
    for xs, ys in SERVO.m2_bot_holes_xy_mm:
        if xs > -20.0:
            screws.append(cyl(head_r, head_h, center=(fx - ys, y_neg_out - head_h * 0.5, -xs), segments=20, axis="y"))
    coxa_screws = union_all(screws)

    for q in range(-65, 76, 10):
        fem_in_coxa = femur.rotate([0.0, -float(q), 0.0]).translate([fx, 0.0, 0.0])
        assert (fem_in_coxa ^ coxa).volume() < 1e-4, f"femur_link collides with coxa_clevis at q={q} deg!"
        assert (fem_in_coxa ^ coxa_screws).volume() < 1e-4, f"femur_link collides with coxa M2 screw heads at q={q} deg!"


def test_decks_clear_20mm_coxa_horns_and_preserve_m2_bosses() -> None:
    """Verify shipped decks clear Ø20.0 & Ø21.0 mm coxa horns (0.0000 mm^3), keep >=95% M2 flange backing, and clear coxa_clevis across [-45, +45] deg."""
    from hexapod.cad_generator import cyl

    top_deck = _stl_to_manifold(STL_DIR / "chassis_top_deck_x1.stl")
    bot_deck = _stl_to_manifold(STL_DIR / "chassis_bottom_deck_x1.stl")
    coxa = _stl_to_manifold(STL_DIR / "coxa_clevis_bracket_x6.stl")

    front_m2_count = 0
    for leg in LEG_CONFIGS:
        hx, hy = leg.hip_x_mm, leg.hip_y_mm

        # 1. Top deck clears BOTH Ø20.0 mm (R=10.0, Z in [16.45, 18.95]) and Ø21.0 mm (R=10.5, Z in [16.40, 19.00]) front aluminum horns
        for label, radius, z_min, z_max in (
            ("Ø20.0 mm front horn", 10.0, 16.45, 18.95),
            ("Ø21.0 mm front horn", 10.5, 16.40, 19.00),
        ):
            horn = cyl(radius, z_max - z_min, center=(hx, hy, 0.5 * (z_min + z_max)), segments=64)
            overlap = (top_deck ^ horn).volume()
            assert overlap < 1e-6, (
                f"chassis_top_deck_x1.stl collides with {leg.name} {label}: {overlap:.6f} mm^3"
            )

        # 2. Bottom deck clears BOTH Ø20.0 mm (R=10.0, Z in [-17.55, -15.45]) and Ø21.0 mm (R=10.5, Z in [-17.60, -15.40]) rear idler horns
        for label, radius, z_min, z_max in (
            ("Ø20.0 mm rear idler horn", 10.0, -17.55, -15.45),
            ("Ø21.0 mm rear idler horn", 10.5, -17.60, -15.40),
        ):
            horn = cyl(radius, z_max - z_min, center=(hx, hy, 0.5 * (z_min + z_max)), segments=64)
            overlap = (bot_deck ^ horn).volume()
            assert overlap < 1e-6, (
                f"chassis_bottom_deck_x1.stl collides with {leg.name} {label}: {overlap:.6f} mm^3"
            )

        # 3. All 12 top-deck front M2 screw bosses ((-8.30, +/-10.25)) stay open and retain >= 95% 360-deg solid flange backing at Z = 17.3 mm
        for my in (-10.25, 10.25):
            center = (-8.30, my, 17.3)
            inner_probe = (
                cyl(0.85, 1.2, center=center, segments=16, axis="z")
                .rotate([0.0, 0.0, leg.mount_yaw_deg])
                .translate([hx, hy, 0.0])
            )
            ring_probe = (
                (
                    cyl(1.95, 1.2, center=center, segments=32, axis="z")
                    - cyl(1.55, 2.2, center=center, segments=32, axis="z")
                )
                .rotate([0.0, 0.0, leg.mount_yaw_deg])
                .translate([hx, hy, 0.0])
            )
            assert (top_deck ^ inner_probe).is_empty(), (
                f"chassis_top_deck_x1.stl {leg.name} front M2 (-8.30, {my}) bore is blocked!"
            )
            ring_vol = ring_probe.volume()
            backed_vol = (top_deck ^ ring_probe).volume()
            assert backed_vol >= 0.95 * ring_vol, (
                f"chassis_top_deck_x1.stl {leg.name} front M2 (-8.30, {my}) flange backing < 95%: "
                f"{100.0 * backed_vol / ring_vol:.2f}% ({backed_vol:.3f}/{ring_vol:.3f} mm^3)"
            )
            front_m2_count += 1

        # 4. Shipped coxa_clevis_bracket_x6.stl clears both shipped decks across full [-45, +45] deg yaw sweep
        for qc_deg in range(-45, 46, 5):
            coxa_posed = coxa.rotate([0.0, 0.0, leg.mount_yaw_deg + float(qc_deg)]).translate([hx, hy, 0.0])
            top_overlap = (coxa_posed ^ top_deck).volume()
            bot_overlap = (coxa_posed ^ bot_deck).volume()
            assert top_overlap < 1e-6, (
                f"{leg.name} coxa_clevis_bracket collides with top_deck at {qc_deg} deg: {top_overlap:.6f} mm^3"
            )
            assert bot_overlap < 1e-6, (
                f"{leg.name} coxa_clevis_bracket collides with bottom_deck at {qc_deg} deg: {bot_overlap:.6f} mm^3"
            )

    assert front_m2_count == 12


def test_top_mounted_camera_clearances_and_bolt_access() -> None:
    """Verify shipped top-mounted camera_mount_32x32_x1.stl clearances, bolt/hex-key access, rear USB corridor & M3 flange holes."""
    from hexapod.cad_generator import (
        box,
        box_bounds,
        build_hw_buck_converter,
        build_hw_rpi5,
        build_hw_waveshare_adapter,
        cyl,
    )

    assert CAMERA.center_mm == pytest.approx((90.0, 0.0, 51.0))
    assert CAMERA.tilt_down_deg == pytest.approx(10.0)

    cam_mount_local = _stl_to_manifold(STL_DIR / "camera_mount_32x32_x1.stl")
    cam_mount_world = cam_mount_local.translate([80.0, 0.0, 26.0])

    top_deck = _stl_to_manifold(STL_DIR / "chassis_top_deck_x1.stl")
    front_standoff = _stl_to_manifold(STL_DIR / "chassis_standoff_column_x6.stl").translate([73.0, 0.0, 0.0])
    rpi5 = build_hw_rpi5().rotate([0.0, 0.0, RPI5.yaw_deg]).translate(list(RPI5.center_mm))
    waveshare = (
        build_hw_waveshare_adapter()
        .rotate([0.0, 0.0, WAVESHARE.yaw_deg])
        .translate(list(WAVESHARE.center_mm))
    )
    buck_converter = (
        build_hw_buck_converter()
        .rotate([0.0, 0.0, BUCK.yaw_deg])
        .translate(list(BUCK.center_mm))
    )
    cam_pcb = (
        box(2.0, CAMERA.board_width_mm, CAMERA.board_height_mm, center=(-3.0, 0.0, 0.0))
        .rotate([0.0, CAMERA.tilt_down_deg, 0.0])
        .translate(list(CAMERA.center_mm))
    )
    cam_jst = (
        box(4.5, 9.0, 5.0, center=(-6.2, 0.0, -9.0))
        .rotate([0.0, CAMERA.tilt_down_deg, 0.0])
        .translate(list(CAMERA.center_mm))
    )

    # 1. Exact 0.0000 mm^3 overlap against top deck, front standoff, front Pi 5, electronics, camera PCB & rear JST port
    for label, obstacle in (
        ("chassis_top_deck_x1.stl", top_deck),
        ("front chassis_standoff_column at (73, 0)", front_standoff),
        ("Raspberry Pi 5 at front", rpi5),
        ("Waveshare Bus Servo Adapter", waveshare),
        ("KLUNOXJ buck converter", buck_converter),
        ("32x32x2 mm camera PCB (+10 deg)", cam_pcb),
        ("camera rear JST connector", cam_jst),
    ):
        overlap = (cam_mount_world ^ obstacle).volume()
        assert overlap < 1e-6, f"camera_mount_32x32_x1.stl collides with {label}: {overlap:.6f} mm^3"

    # 2. Exact 0.0000 mm^3 overlap with vertical Ø6.0 mm hex-key access at (80, +/-14) and Ø8.4 mm standoff bolt access at (73, 0)
    for y_bolt in (-14.0, 14.0):
        hex_key_cyl = cyl(3.0, 80.0 - 30.5, center=(80.0, y_bolt, 0.5 * (30.5 + 80.0)), segments=48)
        overlap = (cam_mount_world ^ hex_key_cyl).volume()
        assert overlap < 1e-6, (
            f"camera_mount_32x32_x1.stl blocks Ø6.0 mm hex-key access at (80, {y_bolt}): {overlap:.6f} mm^3"
        )

    standoff_bolt_cyl = cyl(4.2, 80.0 - 26.0, center=(73.0, 0.0, 0.5 * (26.0 + 80.0)), segments=48)
    standoff_overlap = (cam_mount_world ^ standoff_bolt_cyl).volume()
    assert standoff_overlap < 1e-6, (
        f"camera_mount_32x32_x1.stl blocks Ø8.4 mm front standoff bolt access at (73, 0): {standoff_overlap:.6f} mm^3"
    )

    # 3. Exact 0.0000 mm^3 overlap with wide-open rear USB cable corridor (X in [70, 82], Y in [-10, +10], Z in [38, 52])
    usb_corridor = box_bounds(70.0, 82.0, -10.0, 10.0, 38.0, 52.0)
    usb_overlap = (cam_mount_world ^ usb_corridor).volume()
    assert usb_overlap < 1e-6, (
        f"camera_mount_32x32_x1.stl encroaches on rear USB cable corridor: {usb_overlap:.6f} mm^3"
    )

    # 4. Both (0, +/-14) M3 flange mounting holes are completely open and 360-deg backed by solid flange plastic
    for y_bolt in (-14.0, 14.0):
        _assert_hole_open_and_backed(
            cam_mount_local,
            center=(0.0, y_bolt, 2.25),
            axis="z",
            inner_r=1.55,
            ring_r_in=2.0,
            ring_r_out=2.9,
            height=4.0,
            label=f"camera_mount_32x32 M3 flange hole (0, {y_bolt})",
        )

    # 5. Exact SO-ARM101 faceplate: '+' central lens-turret (16x16) + horizontal ear slot (27x6.5) clears 15.5x15.5 turret + 25x5.5 ears,
    #    and all 4x self-tapping PA2.0/M2 pilot holes (Ø1.95 mm @ 27x27 mm pitch) are open & 100% backed (zero M2 nut traps!)
    assert CAMERA.mount_pitch_mm == pytest.approx(27.0)
    assert CAMERA.m2_pilot_d_mm == pytest.approx(1.95)
    lens_and_ears = (
        box(10.0, 15.5, 15.5, center=(1.0, 0.0, 0.0)) + box(8.0, 25.0, 5.5, center=(0.0, 0.0, 0.0))
    ).rotate([0.0, CAMERA.tilt_down_deg, 0.0]).translate(list(CAMERA.center_mm))
    assert (cam_mount_world ^ lens_and_ears).volume() < 1e-6, (
        "camera_mount_32x32_x1.stl SO-ARM101 '+' cutout interferes with 15.5x15.5 lens turret or 25x5.5 side ears!"
    )

    cam_unrot = cam_mount_local.translate([-10.0, 0.0, -25.0]).rotate([0.0, -CAMERA.tilt_down_deg, 0.0])
    hp = CAMERA.mount_pitch_mm * 0.5  # 13.5 mm
    for dy in (-hp, hp):
        for dz in (-hp, hp):
            _assert_hole_open_and_backed(
                cam_unrot,
                center=(0.12, dy, dz),
                axis="x",
                inner_r=0.80,
                ring_r_in=1.20,
                ring_r_out=1.80,
                height=3.8,
                label=f"camera_mount_32x32 SO-ARM101 M2 pilot ({dy:+.1f}, {dz:+.1f})",
            )


def test_tibia_ankle_m3_heatset_pocket_no_side_slot() -> None:
    """Verify tibia_link_x6.stl replaces the old side nut slot with a clean blind axial M3 heat-set pocket."""
    from hexapod.cad_generator import box_bounds, build_tibia_link, cyl

    tibia = build_tibia_link()

    # 1. Old side-inserted M3 hex-nut slot region (X=84.5..86.5, Y=-2..+2, Z=+4.5..+6.5) is now 100% solid plastic!
    former_slot_probe = box_bounds(84.5, 86.5, -2.0, 2.0, 4.5, 6.5)
    assert (tibia ^ former_slot_probe).volume() >= 0.99 * former_slot_probe.volume(), (
        "tibia_link_x6.stl still has an unwanted side nut-slot cutout in the ankle!"
    )

    # 2. Axial M3 heat-set pocket (Ø4.20 mm, X=87.5..94.0) is completely open & backed by unbroken 360-deg wall
    _assert_hole_open_and_backed(
        tibia,
        center=(90.75, 0.0, 0.0),
        axis="x",
        inner_r=1.95,
        ring_r_in=2.35,
        ring_r_out=6.80,
        height=5.8,
        label="tibia_link axial M3 heat-set insert pocket",
    )

    # 3. Deeper Ø3.40 mm bolt-tip clearance bore (X=82.2..87.2) is open, and X=76.0..81.5 is unbroken solid backing
    bolt_tip_probe = cyl(1.50, 5.0, center=(84.7, 0.0, 0.0), segments=20, axis="x")
    assert (tibia ^ bolt_tip_probe).volume() < 1e-6, "tibia_link M3 bolt-tip clearance bore is obstructed!"

    backing_probe = cyl(3.0, 5.0, center=(78.5, 0.0, 0.0), segments=20, axis="x")
    assert (tibia ^ backing_probe).volume() >= 0.99 * backing_probe.volume(), (
        "tibia_link blind M3 pocket lacks solid backing before the X=75 truss window!"
    )





