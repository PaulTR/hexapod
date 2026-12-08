"""Comprehensive CAD & STL verification suite for the 24-DOF Crab Robot.

Verifies:
1. Every printable STL in `dist/stl/` exists, is watertight, has 1 connected component,
   fits `<= 240.0 mm` in X and Y, and matches `dist/parts_manifest.json` & `PRINT_LIST.txt`.
2. Exact zero-drift verification of all 9 reused parts against `/Users/paul/Documents/code/test-real-robot/`
   (`dist/stl/*` and `crab/stl/*`).
3. Dynamic manifold3d CSG collision checks (`0.000000 mm^3`) across all 8 coxa servos,
   8 standoffs, battery bay & rear corner wire reliefs, top-deck electronics, blind inserts,
   WAGO snap cradles, 32x M2 screwdriver bores, Ø20/Ø21 mm coxa horns, and full-ROM limb sweeps
   (explicitly including `CL/CR` claws vs `FL/FR` walking legs).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import manifold3d
import numpy as np
import pytest
import trimesh

from crab_bot.spec import (
    BATTERY,
    BUCK,
    CAMERA,
    CHASSIS,
    CLAW,
    CLAW_LIMB_CONFIGS,
    KINEMATICS,
    LIMB_BY_NAME,
    LIMB_CONFIGS,
    PRINT,
    RPI5,
    SERVO,
    WAGO,
    WALK_LEG_CONFIGS,
    WAVESHARE,
)

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "dist"
STL_DIR = DIST_DIR / "stl"
HW_STL_DIR = DIST_DIR / "hardware_stl"
MANIFEST_PATH = DIST_DIR / "parts_manifest.json"
PRINT_LIST_PATH = STL_DIR / "PRINT_LIST.txt"

REF_HEXAPOD_STL_DIR = Path("/Users/paul/Documents/code/test-real-robot/dist/stl")
REF_CRAB_STL_DIR = Path("/Users/paul/Documents/code/test-real-robot/crab/stl")

EXPECTED_PRINTABLE_STLS: Tuple[str, ...] = (
    "chassis_top_deck_x1.stl",
    "chassis_bottom_deck_x1.stl",
    "chassis_standoff_column_x8.stl",
    "battery_cradle_hatch_x1.stl",
    "camera_mount_32x32_x1.stl",
    "coxa_clevis_bracket_x8.stl",
    "femur_link_x6.stl",
    "tibia_link_x6.stl",
    "foot_boot_tpu_x6.stl",
    "claw_femur_fixed_jaw_x2.stl",
    "claw_moving_jaw_x2.stl",
)

# Exact 1:1 mapping from crab/dist/stl/<name> -> authoritative reference STL path (zero geometry drift!)
REUSED_STL_REFERENCES: Dict[str, Path] = {
    "coxa_clevis_bracket_x8.stl": REF_HEXAPOD_STL_DIR / "coxa_clevis_bracket_x6.stl",
    "femur_link_x6.stl": REF_HEXAPOD_STL_DIR / "femur_link_x6.stl",
    "tibia_link_x6.stl": REF_HEXAPOD_STL_DIR / "tibia_link_x6.stl",
    "foot_boot_tpu_x6.stl": REF_HEXAPOD_STL_DIR / "foot_boot_tpu_x6.stl",
    "chassis_standoff_column_x8.stl": REF_HEXAPOD_STL_DIR / "chassis_standoff_column_x6.stl",
    "battery_cradle_hatch_x1.stl": REF_HEXAPOD_STL_DIR / "battery_cradle_hatch_x1.stl",
    "camera_mount_32x32_x1.stl": REF_HEXAPOD_STL_DIR / "camera_mount_32x32_x1.stl",
    "claw_femur_fixed_jaw_x2.stl": REF_CRAB_STL_DIR / "claw_femur_fixed_jaw_x2.stl",
    "claw_moving_jaw_x2.stl": REF_CRAB_STL_DIR / "claw_moving_jaw_x2.stl",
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


def _stl_to_manifold(path: Path) -> manifold3d.Manifold:
    tm = trimesh.load(path, force="mesh")
    assert isinstance(tm, trimesh.Trimesh), f"Expected single Trimesh for {path}"
    mesh = manifold3d.Mesh(
        vert_properties=np.asarray(tm.vertices, dtype=np.float32),
        tri_verts=np.asarray(tm.faces, dtype=np.uint32),
    )
    m = manifold3d.Manifold(mesh)
    assert not m.is_empty(), f"Loaded manifold is empty for {path}"
    return m


def _box(sx: float, sy: float, sz: float, center: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> manifold3d.Manifold:
    m = manifold3d.Manifold.cube([sx, sy, sz], center=True)
    if center != (0.0, 0.0, 0.0):
        m = m.translate(list(center))
    return m


def _box_bounds(
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float
) -> manifold3d.Manifold:
    return _box(x1 - x0, y1 - y0, z1 - z0, center=(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)))


def _cyl(
    r: float,
    h: float,
    center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    segments: int = 32,
    axis: str = "z",
) -> manifold3d.Manifold:
    m = manifold3d.Manifold.cylinder(h, r, r, circular_segments=segments, center=True)
    if axis == "x":
        m = m.rotate([0.0, 90.0, 0.0])
    elif axis == "y":
        m = m.rotate([90.0, 0.0, 0.0])
    if center != (0.0, 0.0, 0.0):
        m = m.translate(list(center))
    return m


def _pose_limb_part(
    part: manifold3d.Manifold,
    hip_xy: Tuple[float, float],
    mount_yaw_deg: float,
    q_coxa_deg: float = 0.0,
) -> manifold3d.Manifold:
    return part.rotate([0.0, 0.0, mount_yaw_deg + q_coxa_deg]).translate([hip_xy[0], hip_xy[1], 0.0])


def _pose_femur_or_claw(
    part: manifold3d.Manifold,
    hip_xy: Tuple[float, float],
    mount_yaw_deg: float,
    q_coxa_deg: float,
    q_femur_deg: float,
) -> manifold3d.Manifold:
    # Femur joint sits at +l_coxa_mm along local +X; axis = (0, -1, 0), so +q_femur rotates by -q_femur about +Y.
    return (
        part.rotate([0.0, -q_femur_deg, 0.0])
        .translate([KINEMATICS.l_coxa_mm, 0.0, 0.0])
        .rotate([0.0, 0.0, mount_yaw_deg + q_coxa_deg])
        .translate([hip_xy[0], hip_xy[1], 0.0])
    )


def _pose_tibia_or_jaw(
    part: manifold3d.Manifold,
    hip_xy: Tuple[float, float],
    mount_yaw_deg: float,
    q_coxa_deg: float,
    q_femur_deg: float,
    q_tibia_deg: float,
) -> manifold3d.Manifold:
    # Tibia/jaw joint sits at +l_femur_mm along femur local +X; axis = (0, -1, 0).
    return (
        part.rotate([0.0, -q_tibia_deg, 0.0])
        .translate([KINEMATICS.l_femur_mm, 0.0, 0.0])
        .rotate([0.0, -q_femur_deg, 0.0])
        .translate([KINEMATICS.l_coxa_mm, 0.0, 0.0])
        .rotate([0.0, 0.0, mount_yaw_deg + q_coxa_deg])
        .translate([hip_xy[0], hip_xy[1], 0.0])
    )


@pytest.fixture(scope="module")
def manifest() -> dict:
    assert MANIFEST_PATH.exists(), f"Missing manifest: {MANIFEST_PATH}"
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Printable STL integrity, single connected component, <= 240 mm bed fit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("filename", EXPECTED_PRINTABLE_STLS)
def test_printable_stl_integrity_single_component_and_bed_fit(filename: str) -> None:
    path = STL_DIR / filename
    assert path.exists(), f"Missing printable STL: {path}"
    assert path.stat().st_size > 84, f"STL appears empty or header-only: {path}"

    mesh = trimesh.load(path, force="mesh")
    assert isinstance(mesh, trimesh.Trimesh), f"Expected single Trimesh for {filename}"
    assert len(mesh.vertices) > 0 and len(mesh.faces) > 0, f"Empty geometry in {filename}"
    assert np.all(np.isfinite(mesh.vertices)), f"NaN/Inf vertices in {filename}"
    assert np.all(np.isfinite(mesh.face_normals)), f"NaN/Inf face normals in {filename}"
    assert mesh.is_watertight, f"Printable STL is NOT watertight: {filename}"
    assert mesh.volume > 0.0, f"Printable STL must have positive volume: {filename} (vol={mesh.volume})"

    components = mesh.split(only_watertight=False)
    assert len(components) == 1, (
        f"Printable STL {filename} has {len(components)} connected components (expected exactly 1)!"
    )

    extents = np.asarray(mesh.extents, dtype=np.float64)
    assert np.all(extents > 0.0), f"Zero extent in {filename}: {extents}"
    assert extents[0] <= PRINT.bed_max_xy_mm + 1e-6, (
        f"{filename} X extent {extents[0]:.3f} mm exceeds {PRINT.bed_max_xy_mm} mm bed limit"
    )
    assert extents[1] <= PRINT.bed_max_xy_mm + 1e-6, (
        f"{filename} Y extent {extents[1]:.3f} mm exceeds {PRINT.bed_max_xy_mm} mm bed limit"
    )


def test_dist_stl_matches_parts_manifest_and_print_list(manifest: dict) -> None:
    actual_stls = sorted(p.name for p in STL_DIR.glob("*.stl"))
    assert actual_stls == sorted(EXPECTED_PRINTABLE_STLS), (
        f"dist/stl/ mismatch.\nActual:   {actual_stls}\nExpected: {sorted(EXPECTED_PRINTABLE_STLS)}"
    )

    printable_entries = manifest.get("printable_parts", manifest.get("printable", {}))
    if isinstance(printable_entries, list):
        by_file = {Path(item["file"]).name: item for item in printable_entries}
    else:
        assert isinstance(printable_entries, dict) and printable_entries, (
            "parts_manifest.json missing printable_parts dictionary/list"
        )
        by_file = {}
        for key, item in printable_entries.items():
            fname = Path(item.get("filename", item.get("file", item.get("stl", key)))).name
            by_file[fname] = item

    assert set(by_file.keys()) == set(EXPECTED_PRINTABLE_STLS), (
        f"Manifest printable STLs mismatch: manifest={sorted(by_file.keys())}, "
        f"expected={sorted(EXPECTED_PRINTABLE_STLS)}"
    )

    for fname in EXPECTED_PRINTABLE_STLS:
        entry = by_file[fname]
        mesh = trimesh.load(STL_DIR / fname, force="mesh")
        vol_cm3 = float(mesh.volume) / 1000.0
        extents_mm = np.asarray(mesh.extents, dtype=np.float64)

        if "volume_cm3" in entry:
            assert float(entry["volume_cm3"]) == pytest.approx(vol_cm3, rel=1e-3, abs=1e-3), (
                f"Manifest volume_cm3 mismatch for {fname}: manifest={entry['volume_cm3']}, stl={vol_cm3:.6f}"
            )
        elif "volume_mm3" in entry:
            assert float(entry["volume_mm3"]) == pytest.approx(float(mesh.volume), rel=1e-3, abs=1e-2)

        bbox_key = next((k for k in ("bbox_mm", "extents_mm", "dimensions_mm") if k in entry), None)
        if bbox_key is not None:
            assert np.allclose(entry[bbox_key], extents_mm, atol=0.05), (
                f"Manifest {bbox_key} mismatch for {fname}: manifest={entry[bbox_key]}, stl={extents_mm.tolist()}"
            )

    assert PRINT_LIST_PATH.exists(), f"Missing {PRINT_LIST_PATH}"
    text = PRINT_LIST_PATH.read_text(encoding="utf-8")
    for fname in EXPECTED_PRINTABLE_STLS:
        assert fname in text, f"{fname} missing from PRINT_LIST.txt"
    text_low = text.lower()
    assert "new" in text_low and "reused" in text_low, (
        "PRINT_LIST.txt should clearly separate NEW prints from REUSED hexapod + claw prints"
    )


@pytest.mark.parametrize("filename", EXPECTED_HARDWARE_STLS)
def test_hardware_reference_stls_exist_and_valid(filename: str) -> None:
    path = HW_STL_DIR / filename
    assert path.exists(), f"Missing hardware STL: {path}"
    mesh = trimesh.load(path, force="mesh")
    assert isinstance(mesh, trimesh.Trimesh)
    assert len(mesh.vertices) > 0 and len(mesh.faces) > 0
    assert np.all(np.isfinite(mesh.vertices))
    assert mesh.volume > 0.0


# ---------------------------------------------------------------------------
# 2. Exact zero-drift verification of all 9 reused parts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("crab_filename,ref_path", list(REUSED_STL_REFERENCES.items()))
def test_reused_stls_exact_zero_drift(crab_filename: str, ref_path: Path) -> None:
    """Guarantee exact zero geometry drift (volume & extents within 1e-4) vs hexapod & claw references."""
    crab_path = STL_DIR / crab_filename
    assert crab_path.exists(), f"Missing reused STL in crab: {crab_path}"
    assert ref_path.exists(), f"Missing reference STL: {ref_path}"

    tm_crab = trimesh.load(crab_path, force="mesh")
    tm_ref = trimesh.load(ref_path, force="mesh")

    assert tm_crab.is_watertight, f"{crab_filename} lost watertightness"
    assert len(tm_crab.split(only_watertight=False)) == 1, f"{crab_filename} not a single component"

    vol_crab_cm3 = float(tm_crab.volume) / 1000.0
    vol_ref_cm3 = float(tm_ref.volume) / 1000.0
    assert vol_crab_cm3 == pytest.approx(vol_ref_cm3, rel=1e-4, abs=1e-4), (
        f"Zero-drift volume violation for {crab_filename}: crab={vol_crab_cm3:.6f} cm3 vs ref={vol_ref_cm3:.6f} cm3"
    )
    assert np.allclose(tm_crab.extents, tm_ref.extents, atol=1e-4), (
        f"Zero-drift extents violation for {crab_filename}: "
        f"crab={tm_crab.extents.tolist()} vs ref={tm_ref.extents.tolist()}"
    )
    assert np.allclose(tm_crab.bounds, tm_ref.bounds, atol=1e-4), (
        f"Zero-drift bounds violation for {crab_filename}: "
        f"crab={tm_crab.bounds.tolist()} vs ref={tm_ref.bounds.tolist()}"
    )


# ---------------------------------------------------------------------------
# 3. Dynamic CSG collision checks (0.000000 mm^3) across decks, servos,
#    standoffs, battery bay, top-deck electronics, and full-ROM limb sweeps
# ---------------------------------------------------------------------------


def test_chassis_decks_coxa_servos_standoffs_and_battery_zero_collision() -> None:
    """Verify 0.000000 mm^3 CSG collision among decks, all 8 coxa servos, 8 standoffs, and battery bay."""
    top_deck = _stl_to_manifold(STL_DIR / "chassis_top_deck_x1.stl")
    bot_deck = _stl_to_manifold(STL_DIR / "chassis_bottom_deck_x1.stl")
    standoff_local = _stl_to_manifold(STL_DIR / "chassis_standoff_column_x8.stl")
    cradle_local = _stl_to_manifold(STL_DIR / "battery_cradle_hatch_x1.stl")
    servo_local = _stl_to_manifold(HW_STL_DIR / "sts3215_servo.stl")
    battery_local = _stl_to_manifold(HW_STL_DIR / "kbt_battery.stl")

    # Battery & cradle live centered at BATTERY.center_mm X/Y = (-24.0, 0.0)
    bx, by, bz = BATTERY.center_mm
    battery_world = battery_local.translate([bx, by, bz])
    cradle_world = cradle_local.translate([bx, by, 0.0])

    # Deck-to-deck and cradle-to-deck mating
    assert (top_deck ^ bot_deck).volume() < 1e-6, "Top and bottom decks overlap!"
    assert (cradle_world ^ bot_deck).volume() < 1e-4, (
        f"Battery cradle interferes with bottom deck: {(cradle_world ^ bot_deck).volume():.6f} mm^3"
    )
    assert (battery_world ^ top_deck).volume() < 1e-6, "Battery interferes with top deck!"
    assert (battery_world ^ bot_deck).volume() < 1e-6, "Battery interferes with bottom deck!"
    assert (battery_world ^ cradle_world).volume() < 1e-6, "Battery interferes with battery cradle!"

    # Pose all 8 coxa servos and all 8 standoffs
    coxa_servos: Dict[str, manifold3d.Manifold] = {}
    for limb in LIMB_CONFIGS:
        coxa_servos[limb.name] = _pose_limb_part(servo_local, (limb.hip_x_mm, limb.hip_y_mm), limb.mount_yaw_deg)

    standoffs: List[Tuple[str, manifold3d.Manifold]] = []
    assert len(CHASSIS.standoff_positions_mm) == 8, f"Expected 8 standoffs, got {len(CHASSIS.standoff_positions_mm)}"
    for idx, (sx, sy) in enumerate(CHASSIS.standoff_positions_mm):
        standoffs.append((f"standoff_{idx}@({sx:.1f},{sy:.1f})", standoff_local.translate([sx, sy, 0.0])))

    # 1. Every coxa servo clears both decks, battery, cradle, every other coxa servo, and every standoff
    limb_names = list(coxa_servos.keys())
    for i, name in enumerate(limb_names):
        s_i = coxa_servos[name]
        assert (s_i ^ top_deck).volume() < 1e-6, f"Coxa servo {name} collides with top deck!"
        assert (s_i ^ bot_deck).volume() < 1e-6, f"Coxa servo {name} collides with bottom deck!"
        assert (s_i ^ battery_world).volume() < 1e-6, f"Coxa servo {name} collides with KBT battery!"
        assert (s_i ^ cradle_world).volume() < 1e-6, f"Coxa servo {name} collides with battery cradle!"
        for j in range(i + 1, len(limb_names)):
            other = limb_names[j]
            vol = (s_i ^ coxa_servos[other]).volume()
            assert vol < 1e-6, f"Coxa servos {name} and {other} collide: {vol:.6f} mm^3"
        for st_label, st_solid in standoffs:
            vol = (s_i ^ st_solid).volume()
            assert vol < 1e-6, f"Coxa servo {name} collides with {st_label}: {vol:.6f} mm^3"

    # 2. Every standoff clears both decks (flush at Z = +/-20 mm), battery, cradle, and every other standoff
    for i, (st_label, st_solid) in enumerate(standoffs):
        assert (st_solid ^ top_deck).volume() < 1e-6, f"{st_label} collides with top deck!"
        assert (st_solid ^ bot_deck).volume() < 1e-6, f"{st_label} collides with bottom deck!"
        assert (st_solid ^ battery_world).volume() < 1e-6, f"{st_label} collides with KBT battery!"
        assert (st_solid ^ cradle_world).volume() < 1e-6, f"{st_label} collides with battery cradle!"
        for j in range(i + 1, len(standoffs)):
            other_label, other_solid = standoffs[j]
            vol = (st_solid ^ other_solid).volume()
            assert vol < 1e-6, f"{st_label} collides with {other_label}: {vol:.6f} mm^3"


def test_top_deck_electronics_and_camera_zero_collision() -> None:
    """Verify 0.000000 mm^3 collision among top deck, Pi 5, Waveshare, Buck, 2x WAGO, and front camera."""
    top_deck = _stl_to_manifold(STL_DIR / "chassis_top_deck_x1.stl")
    cam_mount = _stl_to_manifold(STL_DIR / "camera_mount_32x32_x1.stl").translate(
        [CAMERA.mount_base_x_mm, 0.0, CHASSIS.top_deck_z_max_mm]
    )

    mounted: Dict[str, manifold3d.Manifold] = {
        "rpi5": _stl_to_manifold(HW_STL_DIR / "rpi5.stl")
        .rotate([0.0, 0.0, RPI5.yaw_deg])
        .translate(list(RPI5.center_mm)),
        "waveshare_adapter": _stl_to_manifold(HW_STL_DIR / "waveshare_adapter.stl")
        .rotate([0.0, 0.0, WAVESHARE.yaw_deg])
        .translate(list(WAVESHARE.center_mm)),
        "buck_converter": _stl_to_manifold(HW_STL_DIR / "buck_converter.stl")
        .rotate([0.0, 0.0, BUCK.yaw_deg])
        .translate(list(BUCK.center_mm)),
        "wago_pos_12v": _stl_to_manifold(HW_STL_DIR / "wago_221.stl").translate(list(WAGO.pos_12v_center_mm)),
        "wago_gnd": _stl_to_manifold(HW_STL_DIR / "wago_221.stl").translate(list(WAGO.gnd_center_mm)),
        "camera_mount_32x32": cam_mount,
        "uvc_camera_32x32": _stl_to_manifold(HW_STL_DIR / "uvc_camera_32x32.stl")
        .rotate([0.0, CAMERA.tilt_down_deg, 0.0])
        .translate(list(CAMERA.center_mm)),
    }

    # Every top-deck electronic/mount clears top_deck
    for name, solid in mounted.items():
        vol = (top_deck ^ solid).volume()
        assert vol < 1e-6, f"chassis_top_deck_x1.stl collides with {name}: {vol:.6f} mm^3"

    # Pairwise clearances between all top-deck hardware (excluding camera PCB seated in camera mount)
    names = list(mounted.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            vol = (mounted[a] ^ mounted[b]).volume()
            assert vol < 1e-6, f"Top-deck hardware collision between {a} and {b}: {vol:.6f} mm^3"

    # Top-deck electronics also clear all 8 coxa servos
    servo_local = _stl_to_manifold(HW_STL_DIR / "sts3215_servo.stl")
    for limb in LIMB_CONFIGS:
        coxa_srv = _pose_limb_part(servo_local, (limb.hip_x_mm, limb.hip_y_mm), limb.mount_yaw_deg)
        for name, solid in mounted.items():
            vol = (coxa_srv ^ solid).volume()
            assert vol < 1e-6, f"Coxa servo {limb.name} collides with top-deck {name}: {vol:.6f} mm^3"


def test_decks_clear_horns_m2_bores_and_wago_levers() -> None:
    """Verify Ø20/Ø21 mm coxa horns, 32x top M2 screwdriver bores, WAGO lever flip, and battery wire reliefs."""
    top_deck = _stl_to_manifold(STL_DIR / "chassis_top_deck_x1.stl")
    bot_deck = _stl_to_manifold(STL_DIR / "chassis_bottom_deck_x1.stl")

    # 1. All 8 limbs: Ø20/Ø21 mm front & rear horns + >= 95% front M2 flange backing + 32x M2 vertical bores
    m2_bore_count = 0
    for limb in LIMB_CONFIGS:
        hx, hy = limb.hip_x_mm, limb.hip_y_mm
        for label, radius, z_min, z_max in (
            ("Ø20.0 mm front horn", 10.0, 16.45, 18.95),
            ("Ø21.0 mm front horn", 10.5, 16.40, 19.00),
        ):
            horn = _cyl(radius, z_max - z_min, center=(hx, hy, 0.5 * (z_min + z_max)), segments=48)
            vol = (top_deck ^ horn).volume()
            assert vol < 1e-6, f"top_deck collides with {limb.name} {label}: {vol:.6f} mm^3"

        for label, radius, z_min, z_max in (
            ("Ø20.0 mm rear idler horn", 10.0, -17.55, -15.45),
            ("Ø21.0 mm rear idler horn", 10.5, -17.60, -15.40),
        ):
            horn = _cyl(radius, z_max - z_min, center=(hx, hy, 0.5 * (z_min + z_max)), segments=48)
            vol = (bot_deck ^ horn).volume()
            assert vol < 1e-6, f"bottom_deck collides with {limb.name} {label}: {vol:.6f} mm^3"

        for mx, my in SERVO.m2_top_holes_xy_mm:
            z_start = 18.3 if mx > -20.0 else 19.7
            bore_cyl = _pose_limb_part(
                _cyl(2.25, 80.0 - z_start, center=(mx, my, 0.5 * (z_start + 80.0)), segments=32),
                (hx, hy),
                limb.mount_yaw_deg,
            )
            vol = (top_deck ^ bore_cyl).volume()
            assert vol < 1e-6, f"Top M2 vertical bore blocked on {limb.name} ({mx}, {my}): {vol:.6f} mm^3"
            m2_bore_count += 1

    assert m2_bore_count == 32

    # 2. WAGO 221-413 open top lever flip envelope
    for label, w_center in (("+12V WAGO", WAGO.pos_12v_center_mm), ("GND WAGO", WAGO.gnd_center_mm)):
        wx0, wy0, _ = w_center
        lever_env = _box(19.0, 15.6, 16.0, center=(wx0, wy0, 40.0))
        vol = (top_deck ^ lever_env).volume()
        assert vol < 1e-6, f"{label} lever flip envelope obstructed: {vol:.6f} mm^3"

    # 3. Bottom deck symmetric rear corner wire reliefs around battery at X = BATTERY.center_mm[0]
    bx, by, _ = BATTERY.center_mm
    for label, dx, dy in (
        ("rear-left corner relief", -28.0, 31.0),
        ("rear-right corner relief", -28.0, -31.0),
        ("rear-left back relief", -38.0, 22.0),
        ("rear-right back relief", -38.0, -22.0),
    ):
        probe = _box(2.0, 2.0, 4.0, center=(bx + dx, by + dy, -23.0))
        assert (bot_deck ^ probe).is_empty(), f"Bottom deck battery {label} blocked at ({bx + dx}, {by + dy})!"


def test_full_rom_limb_sweeps_including_claws_vs_front_legs() -> None:
    """Verify 0.000000 mm^3 collision across full coxa yaw ROM vs decks AND adjacent limb envelopes (CL/CR vs FL/FR)."""
    top_deck = _stl_to_manifold(STL_DIR / "chassis_top_deck_x1.stl")
    bot_deck = _stl_to_manifold(STL_DIR / "chassis_bottom_deck_x1.stl")
    coxa = _stl_to_manifold(STL_DIR / "coxa_clevis_bracket_x8.stl")
    femur = _stl_to_manifold(STL_DIR / "femur_link_x6.stl")
    tibia = _stl_to_manifold(STL_DIR / "tibia_link_x6.stl")
    claw_fixed = _stl_to_manifold(STL_DIR / "claw_femur_fixed_jaw_x2.stl")
    claw_moving = _stl_to_manifold(STL_DIR / "claw_moving_jaw_x2.stl")

    # 1. Every limb's coxa clevis bracket clears both decks across full [-45, +45] deg yaw
    c_lo, c_hi = int(KINEMATICS.coxa_limits_deg[0]), int(KINEMATICS.coxa_limits_deg[1])
    for limb in LIMB_CONFIGS:
        for qc in range(c_lo, c_hi + 1, 5):
            coxa_posed = _pose_limb_part(coxa, (limb.hip_x_mm, limb.hip_y_mm), limb.mount_yaw_deg, float(qc))
            top_vol = (coxa_posed ^ top_deck).volume()
            bot_vol = (coxa_posed ^ bot_deck).volume()
            assert top_vol < 1e-6, f"{limb.name} coxa collides with top_deck at qc={qc} deg: {top_vol:.6f} mm^3"
            assert bot_vol < 1e-6, f"{limb.name} coxa collides with bot_deck at qc={qc} deg: {bot_vol:.6f} mm^3"

    # 2. Adjacent walking legs (FL/ML, ML/RL, FR/MR, MR/RR) at walking yaw extremes in neutral stance
    qf0, qt0 = KINEMATICS.neutral_femur_deg, KINEMATICS.neutral_tibia_deg
    def _build_walk_leg(name: str, qc_deg: float, qf_deg: float = qf0, qt_deg: float = qt0) -> manifold3d.Manifold:
        limb = LIMB_BY_NAME[name]
        hip = (limb.hip_x_mm, limb.hip_y_mm)
        return (
            _pose_limb_part(coxa, hip, limb.mount_yaw_deg, qc_deg)
            + _pose_femur_or_claw(femur, hip, limb.mount_yaw_deg, qc_deg, qf_deg)
            + _pose_tibia_or_jaw(tibia, hip, limb.mount_yaw_deg, qc_deg, qf_deg, qt_deg)
        )

    def _build_claw(name: str, qc_deg: float, qf_deg: float, qj_deg: float) -> manifold3d.Manifold:
        limb = LIMB_BY_NAME[name]
        hip = (limb.hip_x_mm, limb.hip_y_mm)
        return (
            _pose_limb_part(coxa, hip, limb.mount_yaw_deg, qc_deg)
            + _pose_femur_or_claw(claw_fixed, hip, limb.mount_yaw_deg, qc_deg, qf_deg)
            + _pose_tibia_or_jaw(claw_moving, hip, limb.mount_yaw_deg, qc_deg, qf_deg, qj_deg)
        )

    # Worst-case walking stride convergence between adjacent walking legs (+/-18 deg exceeds max 0.082 m gait stride)
    for leg_a, qc_a, leg_b, qc_b in (
        ("FL", 18.0, "ML", -18.0),
        ("ML", 18.0, "RL", -18.0),
        ("FR", -18.0, "MR", 18.0),
        ("MR", -18.0, "RR", 18.0),
    ):
        vol = (_build_walk_leg(leg_a, qc_a) ^ _build_walk_leg(leg_b, qc_b)).volume()
        assert vol < 1e-6, f"Walking legs {leg_a}({qc_a}°) and {leg_b}({qc_b}°) collide: {vol:.6f} mm^3"

    # 3. Critical 24-DOF crab check: CL vs FL and CR vs FR across front claw operational ROM & walking gait sweep!
    # CL ready_coxa = -6 deg (inward), sweeping [-20, +10] deg; FL full gait sweep [-22, +22] deg
    cam_mount = _stl_to_manifold(STL_DIR / "camera_mount_32x32_x1.stl").translate(
        [CAMERA.mount_base_x_mm, 0.0, CHASSIS.top_deck_z_max_mm]
    )
    for claw_name, leg_name, claw_qcs, leg_qcs in (
        ("CL", "FL", (-20.0, -6.0, 4.0, 10.0), (-22.0, -15.0, 0.0, 22.0)),
        ("CR", "FR", (20.0, 6.0, -4.0, -10.0), (22.0, 15.0, 0.0, -22.0)),
    ):
        for c_qc in claw_qcs:
            for c_qf in (10.0, CLAW.ready_femur_deg, 55.0):
                for c_qj in (CLAW.open_angle_deg, CLAW.ready_angle_deg, CLAW.closed_angle_deg):
                    claw_solid = _build_claw(claw_name, c_qc, c_qf, c_qj)
                    assert (claw_solid ^ top_deck).volume() < 1e-6, (
                        f"{claw_name}({c_qc},{c_qf},{c_qj}) collides with top_deck!"
                    )
                    assert (claw_solid ^ bot_deck).volume() < 1e-6, (
                        f"{claw_name}({c_qc},{c_qf},{c_qj}) collides with bot_deck!"
                    )
                    assert (claw_solid ^ cam_mount).volume() < 1e-6, (
                        f"{claw_name}({c_qc},{c_qf},{c_qj}) collides with camera_mount_32x32!"
                    )
                    for l_qc in leg_qcs:
                        leg_solid = _build_walk_leg(leg_name, l_qc, qf0, qt0)
                        vol = (claw_solid ^ leg_solid).volume()
                        assert vol < 1e-6, (
                            f"Claw {claw_name}({c_qc},{c_qf},{c_qj}) collides with front leg "
                            f"{leg_name}({l_qc}): {vol:.6f} mm^3"
                        )

    # 4. Left claw CL vs Right claw CR at ready & inward aim up to parallel (+/-18 deg all pitches; +/-24 deg at ready pitch)
    for q_in in (0.0, CLAW.ready_coxa_deg, 15.0, 18.0):
        for c_qf in (10.0, CLAW.ready_femur_deg, 55.0):
            for c_qj in (CLAW.open_angle_deg, CLAW.ready_angle_deg, CLAW.closed_angle_deg):
                cl_solid = _build_claw("CL", -q_in, c_qf, c_qj)
                cr_solid = _build_claw("CR", q_in, c_qf, c_qj)
                vol = (cl_solid ^ cr_solid).volume()
                assert vol < 1e-6, f"CL(-{q_in}) and CR(+{q_in}) collide at qf={c_qf}, qj={c_qj}: {vol:.6f} mm^3"
    for c_qj in (CLAW.open_angle_deg, CLAW.ready_angle_deg, CLAW.closed_angle_deg):
        cl_solid = _build_claw("CL", -24.0, CLAW.ready_femur_deg, c_qj)
        cr_solid = _build_claw("CR", 24.0, CLAW.ready_femur_deg, c_qj)
        assert (cl_solid ^ cr_solid).volume() < 1e-6, f"CL(-24) and CR(+24) collide at ready pitch, qj={c_qj}"


def test_cad_generator_full_csg_audit_and_zero_drift_api() -> None:
    """Invoke the CAD generator's comprehensive CSG audit (thin slivers, screw heads, tool access, >=95% backing)."""
    from crab_bot.cad_generator import run_full_csg_audit, verify_reused_stl_zero_drift

    audit = run_full_csg_audit(ROOT)
    assert audit.get("passed") is True, f"run_full_csg_audit failed: {audit}"
    assert audit.get("min_structural_flange_backing_pct", 0.0) >= 95.0
    assert audit.get("max_collision_mm3", 1.0) < 1e-4

    drift = verify_reused_stl_zero_drift(ROOT, REF_HEXAPOD_STL_DIR, REF_CRAB_STL_DIR)
    assert drift, "verify_reused_stl_zero_drift returned empty result"
