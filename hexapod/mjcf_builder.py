"""Physics-accurate MuJoCo MJCF generator for the 18-DOF STS3215 Hexapod (Raspberry Pi 5).

Builds ``models/hexapod.xml`` directly from ``hexapod/spec.py`` and
``dist/parts_manifest.json`` using:
- Millimeter-to-meter STL scaling (``scale="0.001 0.001 0.001"``)
- Exact 3D parallel-axis theorem composite inertia per rigid body (trunk, 6x coxa,
  6x femur, 6x tibia) matching the CAD + hardware BOM mass and CoM
- Separated visual STL geoms (contype=0, conaffinity=0) and fast primitive
  collision geoms (chassis boxes, leg capsules, Ø18mm high-grip TPU spheres)
- Realistic Feetech STS3215 (1:345) actuator & gear-train dynamics
- Hardware-matched sensors: trunk IMU (accel, gyro, framequat), 18x joint pos/vel/
  actuatorfrc, 6x spherical-enclosing foot touch sensors, and 120 deg DFOV front_cam
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from hexapod.spec import (
    BATTERY,
    BUCK,
    CAMERA,
    CHASSIS,
    KINEMATICS,
    LEG_CONFIGS,
    RPI5,
    SERVO,
    WAGO,
    WAVESHARE,
)


def _fmt(vals: Sequence[float], digits: int = 6) -> str:
    return " ".join(f"{float(v):.{digits}f}" for v in vals)


def _hex_to_rgba(color_hex: str, alpha: float = 1.0) -> str:
    h = color_hex.lstrip("#")
    r = int(h[0:2], 16) / 255.0
    g = int(h[2:4], 16) / 255.0
    b = int(h[4:6], 16) / 255.0
    return f"{r:.4f} {g:.4f} {b:.4f} {alpha:.3f}"


def _rot_to_mj_quat(rot: Rotation) -> Tuple[float, float, float, float]:
    """Convert scipy Rotation to MuJoCo quaternion (w, x, y, z)."""
    qx, qy, qz, qw = rot.as_quat()
    if qw < 0.0:
        qw, qx, qy, qz = -qw, -qx, -qy, -qz
    return (float(qw), float(qx), float(qy), float(qz))


def _box_inertia_kg_m2(mass_kg: float, size_xyz_m: Tuple[float, float, float]) -> np.ndarray:
    lx, ly, lz = size_xyz_m
    ixx = (1.0 / 12.0) * mass_kg * (ly * ly + lz * lz)
    iyy = (1.0 / 12.0) * mass_kg * (lx * lx + lz * lz)
    izz = (1.0 / 12.0) * mass_kg * (lx * lx + ly * ly)
    return np.diag([ixx, iyy, izz])


class CompositeInertial:
    """Exact 3D parallel-axis theorem accumulator for a MuJoCo rigid body."""

    def __init__(self) -> None:
        self._items: List[Tuple[float, np.ndarray, np.ndarray]] = []

    def add_component(
        self,
        mass_kg: float,
        pos_m: Sequence[float],
        rot: Rotation,
        local_com_m: Sequence[float],
        local_inertia_kg_m2: np.ndarray,
    ) -> None:
        if mass_kg <= 0.0:
            return
        R = rot.as_matrix()
        c_body = np.asarray(pos_m, dtype=np.float64) + R @ np.asarray(local_com_m, dtype=np.float64)
        I_body = R @ np.asarray(local_inertia_kg_m2, dtype=np.float64) @ R.T
        self._items.append((float(mass_kg), c_body, I_body))

    def add_manifest_part(
        self,
        part_meta: Dict[str, Any],
        pos_mm: Sequence[float],
        rot: Rotation,
    ) -> None:
        mass_kg = float(part_meta["mass_g"]) * 1e-3
        pos_m = np.asarray(pos_mm, dtype=np.float64) * 1e-3
        local_com_m = np.asarray(part_meta["com_mm"], dtype=np.float64) * 1e-3
        local_I = np.asarray(part_meta["inertia_kg_m2"], dtype=np.float64)
        self.add_component(mass_kg, pos_m, rot, local_com_m, local_I)

    def finalize(self) -> Tuple[float, np.ndarray, Tuple[float, float, float, float], np.ndarray]:
        """Return (mass_kg, com_m, quat_wxyz, diaginertia_kg_m2)."""
        total_mass = sum(m for m, _, _ in self._items)
        if total_mass <= 0.0:
            raise ValueError("CompositeInertial has zero total mass.")
        com = sum(m * c for m, c, _ in self._items) / total_mass
        I_total = np.zeros((3, 3), dtype=np.float64)
        eye3 = np.eye(3, dtype=np.float64)
        for m, c, I_c in self._items:
            d = c - com
            I_total += I_c + m * (float(np.dot(d, d)) * eye3 - np.outer(d, d))
        I_total = 0.5 * (I_total + I_total.T)

        eigvals, eigvecs = np.linalg.eigh(I_total)
        # Ensure positive principal moments & right-handed orthonormal eigenbasis
        eigvals = np.maximum(eigvals, 1e-7)
        if np.linalg.det(eigvecs) < 0.0:
            eigvecs[:, -1] = -eigvecs[:, -1]
        # MuJoCo triangle inequality check: Ia + Ib >= Ic
        idx = np.argsort(eigvals)
        if eigvals[idx[0]] + eigvals[idx[1]] <= eigvals[idx[2]]:
            eigvals[idx[2]] = (eigvals[idx[0]] + eigvals[idx[1]]) * 0.999
        quat_wxyz = _rot_to_mj_quat(Rotation.from_matrix(eigvecs))
        return total_mass, com, quat_wxyz, eigvals


def _add_inertial_el(body_el: ET.Element, comp: CompositeInertial) -> None:
    mass, com, quat_wxyz, diag_i = comp.finalize()
    ET.SubElement(
        body_el,
        "inertial",
        {
            "pos": _fmt(com),
            "quat": _fmt(quat_wxyz),
            "mass": f"{mass:.6f}",
            "diaginertia": _fmt(diag_i, 8),
        },
    )


def _add_visual_mesh(
    body_el: ET.Element,
    mesh_name: str,
    material_name: str,
    pos_mm: Sequence[float] = (0.0, 0.0, 0.0),
    rot: Optional[Rotation] = None,
    name: Optional[str] = None,
) -> None:
    attrs: Dict[str, str] = {
        "type": "mesh",
        "mesh": mesh_name,
        "material": material_name,
        "class": "visual",
    }
    if name:
        attrs["name"] = name
    if any(abs(v) > 1e-9 for v in pos_mm):
        attrs["pos"] = _fmt([v * 1e-3 for v in pos_mm])
    if rot is not None:
        quat = _rot_to_mj_quat(rot)
        if abs(quat[0] - 1.0) > 1e-6 or any(abs(v) > 1e-6 for v in quat[1:]):
            attrs["quat"] = _fmt(quat)
    ET.SubElement(body_el, "geom", attrs)


def _indent_xml(elem: ET.Element, level: int = 0) -> None:
    i = "\n" + level * "  "
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = i + "  "
        for child in elem:
            _indent_xml(child, level + 1)
            if not child.tail or not child.tail.strip():
                child.tail = i + "  "
        if not elem[-1].tail or not elem[-1].tail.strip():
            elem[-1].tail = i
    else:
        if level and (not elem.tail or not elem.tail.strip()):
            elem.tail = i


def build_mjcf(
    project_root: Path | str,
    torque_limit_ratio: float = SERVO.safe_torque_ratio,
    output_path: Optional[Path | str] = None,
    timestep: float = 0.002,
    include_terrain_boxes: bool = False,
) -> Path:
    """Generate physics-accurate ``models/hexapod.xml`` from spec and parts manifest.

    Args:
        project_root: Repository root containing ``dist/parts_manifest.json``.
        torque_limit_ratio: Fraction of STS3215 stall torque (default 0.60 = 1.764 N*m
            to stay safely within KBT 12V 5A continuous / 10A peak BMS envelope).
        output_path: Optional custom XML path; defaults to ``<root>/models/hexapod.xml``.
        timestep: MuJoCo physics integrator timestep in seconds (default 0.002 s = 500 Hz).
        include_terrain_boxes: When True, add 28 static book/step obstacle boxes
            (``terrain_box_00``..``terrain_box_27``) and 4 overhead low-clearance
            ceiling beams (``terrain_ceiling_00``..``terrain_ceiling_03``) directly
            inside ``<worldbody>``, parked underground at ``z = -2.0`` until placed.

    Returns:
        Path to the generated MJCF XML file.
    """
    root_dir = Path(project_root).resolve()
    manifest_path = root_dir / "dist" / "parts_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Parts manifest not found at {manifest_path}. Run `uv run hexapod-build` first."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    printable: Dict[str, Dict[str, Any]] = manifest["printable_parts"]
    hardware: Dict[str, Dict[str, Any]] = manifest["hardware_parts"]
    all_parts: Dict[str, Dict[str, Any]] = {**printable, **hardware}

    xml_out = Path(output_path).resolve() if output_path else (root_dir / "models" / "hexapod.xml")
    xml_out.parent.mkdir(parents=True, exist_ok=True)

    # Compute relative meshdir from xml_out.parent to dist/
    try:
        meshdir = str(Path("..") / "dist") if xml_out.parent == root_dir / "models" else str((root_dir / "dist").resolve())
    except Exception:
        meshdir = str((root_dir / "dist").resolve())

    torque_limit_nm = float(SERVO.stall_torque_nm * max(0.1, min(1.0, torque_limit_ratio)))

    mj = ET.Element("mujoco", {"model": "sts3215_hexapod_18dof"})

    ET.SubElement(
        mj,
        "compiler",
        {
            "angle": "radian",
            "coordinate": "local",
            "meshdir": meshdir,
            "autolimits": "true",
        },
    )

    ET.SubElement(
        mj,
        "option",
        {
            "timestep": f"{timestep:.6f}",
            "gravity": "0 0 -9.81",
            "integrator": "implicitfast",
            "cone": "elliptic",
            "iterations": "40",
            "tolerance": "1e-8",
        },
    )

    visual_el = ET.SubElement(mj, "visual")
    ET.SubElement(
        visual_el,
        "global",
        {"offwidth": "1280", "offheight": "720", "azimuth": "140", "elevation": "-22"},
    )
    ET.SubElement(
        visual_el,
        "headlight",
        {"diffuse": "0.65 0.65 0.68", "ambient": "0.32 0.32 0.35", "specular": "0.25 0.25 0.25"},
    )
    ET.SubElement(visual_el, "rgba", {"haze": "0.10 0.12 0.16 1"})
    ET.SubElement(visual_el, "quality", {"shadowsize": "4096"})
    ET.SubElement(visual_el, "map", {"znear": "0.01", "zfar": "30"})

    # Defaults
    default_el = ET.SubElement(mj, "default")
    ET.SubElement(
        default_el,
        "joint",
        {
            "armature": f"{SERVO.armature:.4f}",
            "damping": f"{SERVO.damping:.4f}",
            "frictionloss": f"{SERVO.frictionloss:.4f}",
            "limited": "true",
        },
    )
    ET.SubElement(
        default_el,
        "position",
        {
            "kp": f"{SERVO.kp:.2f}",
            "kv": f"{SERVO.kv:.2f}",
            "ctrllimited": "true",
            "forcelimited": "true",
            "forcerange": f"{-torque_limit_nm:.4f} {torque_limit_nm:.4f}",
        },
    )
    vis_cls = ET.SubElement(default_el, "default", {"class": "visual"})
    ET.SubElement(vis_cls, "geom", {"contype": "0", "conaffinity": "0", "group": "2", "mass": "0"})
    col_cls = ET.SubElement(default_el, "default", {"class": "collision"})
    ET.SubElement(
        col_cls,
        "geom",
        {
            "contype": "2",
            "conaffinity": "1",
            "group": "3",
            "rgba": "0.2 0.7 0.9 0.25",
            "friction": "0.7 0.005 0.0001",
            "condim": "3",
        },
    )
    foot_cls = ET.SubElement(default_el, "default", {"class": "foot_collision"})
    ET.SubElement(
        foot_cls,
        "geom",
        {
            "contype": "2",
            "conaffinity": "1",
            "group": "3",
            "rgba": "0.98 0.45 0.09 0.35",
            "friction": "0.95 0.008 0.0002",
            "condim": "3",
            "solref": "0.008 1",
            "solimp": "0.95 0.99 0.001",
        },
    )

    # Assets: skybox, studio checkerboard floor, STL meshes (mm -> m), materials
    asset_el = ET.SubElement(mj, "asset")
    ET.SubElement(
        asset_el,
        "texture",
        {
            "type": "skybox",
            "builtin": "gradient",
            "rgb1": "0.16 0.20 0.28",
            "rgb2": "0.06 0.08 0.12",
            "width": "512",
            "height": "512",
        },
    )
    ET.SubElement(
        asset_el,
        "texture",
        {
            "name": "tex_floor",
            "type": "2d",
            "builtin": "checker",
            "rgb1": "0.20 0.23 0.28",
            "rgb2": "0.15 0.18 0.22",
            "mark": "edge",
            "markrgb": "0.35 0.42 0.52",
            "width": "512",
            "height": "512",
        },
    )
    ET.SubElement(
        asset_el,
        "material",
        {
            "name": "mat_floor",
            "texture": "tex_floor",
            "texuniform": "true",
            "texrepeat": "4 4",
            "reflectance": "0.12",
            "roughness": "0.65",
        },
    )

    # Register every printable and hardware STL mesh with scale 0.001 (mm -> m)
    material_overrides = {
        "chassis_bottom_deck": ("#273244", 0.15, 0.45),
        "chassis_top_deck": ("#334155", 0.15, 0.45),
        "chassis_standoff_column": ("#64748b", 0.25, 0.35),
        "battery_cradle_hatch": ("#1e293b", 0.15, 0.50),
        "camera_mount_32x32": ("#0d9488", 0.20, 0.40),
        "coxa_clevis_bracket": ("#0284c7", 0.22, 0.38),
        "femur_link": ("#38bdf8", 0.22, 0.38),
        "tibia_link": ("#0ea5e9", 0.22, 0.38),
        "foot_boot_tpu": ("#1e293b", 0.08, 0.85),
        "sts3215_servo": ("#18181b", 0.30, 0.35),
        "sts3215_horn": ("#cbd5e1", 0.65, 0.20),
        "rpi5": ("#15803d", 0.28, 0.35),
        "waveshare_adapter": ("#1d4ed8", 0.20, 0.45),
        "kbt_battery": ("#2563eb", 0.15, 0.50),
        "buck_converter": ("#111827", 0.15, 0.50),
        "wago_221": ("#ea580c", 0.20, 0.40),
        "uvc_camera_32x32": ("#0f172a", 0.35, 0.30),
    }

    for part_id, meta in all_parts.items():
        ET.SubElement(
            asset_el,
            "mesh",
            {
                "name": part_id,
                "file": meta["mesh_path"],
                "scale": "0.001 0.001 0.001",
            },
        )
        col_hex, spec, rough = material_overrides.get(part_id, (meta.get("color_hex", "#94a3b8"), 0.2, 0.5))
        ET.SubElement(
            asset_el,
            "material",
            {
                "name": f"mat_{part_id}",
                "rgba": _hex_to_rgba(col_hex, 1.0),
                "specular": f"{spec:.2f}",
                "shininess": f"{max(0.05, 1.0 - rough):.2f}",
            },
        )

    # Worldbody
    world = ET.SubElement(mj, "worldbody")
    ET.SubElement(
        world,
        "light",
        {
            "name": "key_light",
            "pos": "1.2 -1.0 2.4",
            "dir": "-0.45 0.38 -0.80",
            "diffuse": "0.85 0.85 0.88",
            "specular": "0.35 0.35 0.35",
            "castshadow": "true",
        },
    )
    ET.SubElement(
        world,
        "light",
        {
            "name": "fill_light",
            "pos": "-1.4 1.2 1.8",
            "dir": "0.55 -0.45 -0.70",
            "diffuse": "0.42 0.45 0.52",
            "specular": "0.10 0.10 0.10",
            "castshadow": "false",
        },
    )
    ET.SubElement(
        world,
        "geom",
        {
            "name": "floor",
            "type": "plane",
            "size": "15 15 0.05",
            "material": "mat_floor",
            "contype": "1",
            "conaffinity": "3",
            "condim": "3",
            "friction": "0.95 0.008 0.0002",
        },
    )

    if include_terrain_boxes:
        book_wood_palette = (
            "0.46 0.34 0.24 1.0",  # warm oak
            "0.22 0.29 0.39 1.0",  # muted navy book
            "0.48 0.23 0.24 1.0",  # burgundy hardcover
            "0.26 0.37 0.30 1.0",  # forest green cloth
            "0.56 0.44 0.31 1.0",  # light beech wood
            "0.36 0.27 0.21 1.0",  # walnut
            "0.58 0.48 0.35 1.0",  # linen tan
            "0.34 0.38 0.44 1.0",  # slate cloth
        )
        for idx in range(28):
            ET.SubElement(
                world,
                "geom",
                {
                    "name": f"terrain_box_{idx:02d}",
                    "type": "box",
                    "pos": "0 0 -2.0",
                    "size": "0.10 0.08 0.01",
                    "contype": "1",
                    "conaffinity": "1",
                    "condim": "3",
                    "friction": "0.95 0.008 0.0002",
                    "rgba": book_wood_palette[idx % len(book_wood_palette)],
                },
            )
        for idx in range(4):
            ET.SubElement(
                world,
                "geom",
                {
                    "name": f"terrain_ceiling_{idx:02d}",
                    "type": "box",
                    "pos": "0 0 -2.0",
                    "size": "0.12 0.80 0.015",
                    "contype": "1",
                    "conaffinity": "1",
                    "condim": "3",
                    "rgba": "0.25 0.35 0.48 0.55",
                },
            )

    # Neutral standing height (trunk midplane Z above ground)
    qc0, qf0, qt0 = KINEMATICS.neutral_angles_rad
    foot_sphere_z0 = (
        KINEMATICS.l_femur_m * math.sin(qf0)
        + KINEMATICS.l_tibia_sphere_center_mm * 1e-3 * math.sin(qf0 + qt0)
        - KINEMATICS.foot_radius_m
    )
    init_trunk_z = -foot_sphere_z0 + 0.001  # 1 mm clearance for gentle touchdown

    # Trunk body
    trunk = ET.SubElement(world, "body", {"name": "trunk", "pos": f"0 0 {init_trunk_z:.6f}"})
    ET.SubElement(trunk, "freejoint", {"name": "root"})

    # Studio tracking cameras attached to trunk
    ET.SubElement(
        trunk,
        "camera",
        {
            "name": "track_iso",
            "mode": "trackcom",
            "pos": "0.46 -0.42 0.30",
            "xyaxes": "0.68 0.73 0.0 -0.32 0.30 0.90",
            "fovy": "42",
        },
    )
    ET.SubElement(
        trunk,
        "camera",
        {
            "name": "track_side",
            "mode": "trackcom",
            "pos": "0.02 -0.58 0.16",
            "xyaxes": "1 0 0 0 0.25 0.97",
            "fovy": "40",
        },
    )
    ET.SubElement(
        trunk,
        "camera",
        {
            "name": "track_top",
            "mode": "trackcom",
            "pos": "0.0 0.0 0.72",
            "xyaxes": "0 -1 0 1 0 0",
            "fovy": "45",
        },
    )

    # Front 32x32mm 120 deg DFOV UVC camera (-10 deg downward pitch)
    # In MuJoCo: camera looks along -Z, +X is image right, +Y is image up.
    tilt_rad = math.radians(CAMERA.tilt_down_deg)
    cam_pos_m = (
        (CAMERA.center_mm[0] + 17.5 * math.cos(tilt_rad)) * 1e-3,
        CAMERA.center_mm[1] * 1e-3,
        (CAMERA.center_mm[2] - 17.5 * math.sin(tilt_rad)) * 1e-3,
    )
    ET.SubElement(
        trunk,
        "camera",
        {
            "name": "front_cam",
            "pos": _fmt(cam_pos_m),
            "xyaxes": f"0 -1 0 {math.sin(tilt_rad):.6f} 0 {math.cos(tilt_rad):.6f}",
            "fovy": f"{CAMERA.fovy_deg:.1f}",
        },
    )

    # IMU site at trunk origin
    ET.SubElement(trunk, "site", {"name": "imu", "pos": "0 0 0", "size": "0.008", "rgba": "1 0.2 0.2 0.0"})

    # Trunk composite inertia & visual meshes
    I_rot = Rotation.identity()
    trunk_inertia = CompositeInertial()

    # Printed trunk components
    trunk_printed: List[Tuple[str, Tuple[float, float, float], Rotation]] = [
        ("chassis_bottom_deck", (0.0, 0.0, 0.0), I_rot),
        ("chassis_top_deck", (0.0, 0.0, 0.0), I_rot),
        ("battery_cradle_hatch", (0.0, 0.0, 0.0), I_rot),
        ("camera_mount_32x32", (80.0, 0.0, CHASSIS.top_deck_z_max_mm), I_rot),
    ]
    for sx, sy in CHASSIS.standoff_positions_mm:
        trunk_printed.append(("chassis_standoff_column", (sx, sy, 0.0), I_rot))

    for idx, (pid, pos_mm, rot) in enumerate(trunk_printed):
        _add_visual_mesh(trunk, pid, f"mat_{pid}", pos_mm, rot, name=f"vis_{pid}_{idx}")
        trunk_inertia.add_manifest_part(printable[pid], pos_mm, rot)

    # Hardware trunk components
    trunk_hw: List[Tuple[str, Tuple[float, float, float], Rotation]] = [
        ("kbt_battery", BATTERY.center_mm, I_rot),
        ("rpi5", RPI5.center_mm, Rotation.from_euler("z", RPI5.yaw_deg, degrees=True)),
        ("waveshare_adapter", WAVESHARE.center_mm, Rotation.from_euler("z", WAVESHARE.yaw_deg, degrees=True)),
        ("buck_converter", BUCK.center_mm, Rotation.from_euler("z", BUCK.yaw_deg, degrees=True)),
        ("wago_221", WAGO.pos_12v_center_mm, I_rot),
        ("wago_221", WAGO.gnd_center_mm, I_rot),
        ("uvc_camera_32x32", CAMERA.center_mm, Rotation.from_euler("y", CAMERA.tilt_down_deg, degrees=True)),
    ]
    for idx, (hid, pos_mm, rot) in enumerate(trunk_hw):
        _add_visual_mesh(trunk, hid, f"mat_{hid}", pos_mm, rot, name=f"vis_{hid}_{idx}")
        trunk_inertia.add_manifest_part(hardware[hid], pos_mm, rot)

    # 6x coxa STS3215 servos mounted in chassis bottom/top saddles
    for leg in LEG_CONFIGS:
        r_hip = Rotation.from_euler("z", leg.mount_yaw_deg, degrees=True)
        _add_visual_mesh(trunk, "sts3215_servo", "mat_sts3215_servo", leg.hip_pos_mm, r_hip, name=f"vis_servo_coxa_{leg.name}")
        trunk_inertia.add_manifest_part(hardware["sts3215_servo"], leg.hip_pos_mm, r_hip)

    # Distributed wiring harness + DC barrel pigtail + 18 TTL bus cables mass allowance (85 g)
    wiring_mass_kg = CHASSIS.wiring_and_misc_mass_g * 1e-3
    trunk_inertia.add_component(
        wiring_mass_kg,
        pos_m=(0.0, 0.0, 0.008),
        rot=I_rot,
        local_com_m=(0.0, 0.0, 0.0),
        local_inertia_kg_m2=_box_inertia_kg_m2(wiring_mass_kg, (0.120, 0.100, 0.030)),
    )
    _add_inertial_el(trunk, trunk_inertia)

    # Trunk fast primitive collision geoms (chassis decks + battery bay + upper electronics envelope)
    ET.SubElement(
        trunk,
        "geom",
        {"name": "col_trunk_main", "type": "box", "size": "0.080 0.068 0.026", "pos": "0 0 0", "class": "collision"},
    )
    ET.SubElement(
        trunk,
        "geom",
        {"name": "col_trunk_battery", "type": "box", "size": "0.044 0.030 0.012", "pos": "0 0 -0.0345", "class": "collision"},
    )
    ET.SubElement(
        trunk,
        "geom",
        {"name": "col_trunk_elec", "type": "box", "size": "0.064 0.044 0.0115", "pos": "-0.005 0 0.0375", "class": "collision"},
    )

    # Local servo & horn rotations (exact parity with cad_generator.py)
    r_femur_servo_local = Rotation.from_matrix(
        np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
    )
    r_tibia_servo_local = Rotation.from_euler("x", -90.0, degrees=True)
    r_horn_bot_z = Rotation.from_euler("x", 180.0, degrees=True)
    r_horn_pos_y = Rotation.from_euler("x", -90.0, degrees=True)
    r_horn_neg_y = Rotation.from_euler("x", 90.0, degrees=True)
    r_foot_boot_local = Rotation.from_euler("y", -90.0, degrees=True)
    horn_front_offset_mm = SERVO.horn_front_center_z_mm  # +18.35 mm (outer face +19.60 mm)
    horn_rear_offset_mm = SERVO.horn_rear_center_z_mm    # -16.60 mm (outer face -17.65 mm)

    actuator_el = ET.SubElement(mj, "actuator")
    sensor_el = ET.SubElement(mj, "sensor")

    # IMU sensors
    ET.SubElement(sensor_el, "accelerometer", {"name": "imu_accel", "site": "imu"})
    ET.SubElement(sensor_el, "gyro", {"name": "imu_gyro", "site": "imu"})
    ET.SubElement(sensor_el, "framequat", {"name": "imu_quat", "objtype": "site", "objname": "imu"})

    coxa_lo, coxa_hi = KINEMATICS.coxa_limits_rad
    femur_lo, femur_hi = KINEMATICS.femur_limits_rad
    tibia_lo, tibia_hi = KINEMATICS.tibia_limits_rad

    joint_names: List[str] = []
    neutral_qpos: List[float] = []

    for leg in LEG_CONFIGS:
        r_hip = Rotation.from_euler("z", leg.mount_yaw_deg, degrees=True)
        q_hip = _rot_to_mj_quat(r_hip)

        # ---- 1. COXA BODY ----
        coxa_body = ET.SubElement(
            trunk,
            "body",
            {"name": f"coxa_{leg.name}", "pos": _fmt(leg.hip_pos_m), "quat": _fmt(q_hip)},
        )
        j_coxa = f"joint_{leg.name}_coxa"
        ET.SubElement(
            coxa_body,
            "joint",
            {
                "name": j_coxa,
                "type": "hinge",
                "axis": "0 0 1",
                "range": f"{coxa_lo:.6f} {coxa_hi:.6f}",
            },
        )
        coxa_inertia = CompositeInertial()
        _add_visual_mesh(coxa_body, "coxa_clevis_bracket", "mat_coxa_clevis_bracket", (0, 0, 0), I_rot, name=f"vis_coxa_{leg.name}")
        coxa_inertia.add_manifest_part(printable["coxa_clevis_bracket"], (0, 0, 0), I_rot)

        _add_visual_mesh(coxa_body, "sts3215_horn", "mat_sts3215_horn", (0, 0, horn_front_offset_mm), I_rot, name=f"vis_horn_coxa_top_{leg.name}")
        coxa_inertia.add_manifest_part(hardware["sts3215_horn"], (0, 0, horn_front_offset_mm), I_rot)
        _add_visual_mesh(coxa_body, "sts3215_horn", "mat_sts3215_horn", (0, 0, horn_rear_offset_mm), r_horn_bot_z, name=f"vis_horn_coxa_bot_{leg.name}")
        coxa_inertia.add_manifest_part(hardware["sts3215_horn"], (0, 0, horn_rear_offset_mm), r_horn_bot_z)

        _add_visual_mesh(
            coxa_body,
            "sts3215_servo",
            "mat_sts3215_servo",
            (KINEMATICS.l_coxa_mm, 0, 0),
            r_femur_servo_local,
            name=f"vis_servo_femur_{leg.name}",
        )
        coxa_inertia.add_manifest_part(hardware["sts3215_servo"], (KINEMATICS.l_coxa_mm, 0, 0), r_femur_servo_local)
        _add_inertial_el(coxa_body, coxa_inertia)

        ET.SubElement(
            coxa_body,
            "geom",
            {
                "name": f"col_coxa_{leg.name}",
                "type": "capsule",
                "fromto": f"0.015 0 0 {KINEMATICS.l_coxa_m:.4f} 0 0",
                "size": "0.016",
                "class": "collision",
            },
        )

        # ---- 2. FEMUR BODY ----
        femur_body = ET.SubElement(
            coxa_body,
            "body",
            {"name": f"femur_{leg.name}", "pos": f"{KINEMATICS.l_coxa_m:.6f} 0 0"},
        )
        j_femur = f"joint_{leg.name}_femur"
        ET.SubElement(
            femur_body,
            "joint",
            {
                "name": j_femur,
                "type": "hinge",
                "axis": "0 -1 0",
                "range": f"{femur_lo:.6f} {femur_hi:.6f}",
            },
        )
        femur_inertia = CompositeInertial()
        _add_visual_mesh(femur_body, "femur_link", "mat_femur_link", (0, 0, 0), I_rot, name=f"vis_femur_{leg.name}")
        femur_inertia.add_manifest_part(printable["femur_link"], (0, 0, 0), I_rot)

        _add_visual_mesh(femur_body, "sts3215_horn", "mat_sts3215_horn", (0, horn_front_offset_mm, 0), r_horn_pos_y, name=f"vis_horn_femur_f_{leg.name}")
        femur_inertia.add_manifest_part(hardware["sts3215_horn"], (0, horn_front_offset_mm, 0), r_horn_pos_y)
        _add_visual_mesh(femur_body, "sts3215_horn", "mat_sts3215_horn", (0, horn_rear_offset_mm, 0), r_horn_neg_y, name=f"vis_horn_femur_r_{leg.name}")
        femur_inertia.add_manifest_part(hardware["sts3215_horn"], (0, horn_rear_offset_mm, 0), r_horn_neg_y)

        _add_visual_mesh(
            femur_body,
            "sts3215_servo",
            "mat_sts3215_servo",
            (KINEMATICS.l_femur_mm, 0, 0),
            r_tibia_servo_local,
            name=f"vis_servo_tibia_{leg.name}",
        )
        femur_inertia.add_manifest_part(hardware["sts3215_servo"], (KINEMATICS.l_femur_mm, 0, 0), r_tibia_servo_local)
        _add_inertial_el(femur_body, femur_inertia)

        ET.SubElement(
            femur_body,
            "geom",
            {
                "name": f"col_femur_{leg.name}",
                "type": "capsule",
                "fromto": f"0.010 0 0 {KINEMATICS.l_femur_m:.4f} 0 0",
                "size": "0.014",
                "class": "collision",
            },
        )

        # ---- 3. TIBIA BODY ----
        tibia_body = ET.SubElement(
            femur_body,
            "body",
            {"name": f"tibia_{leg.name}", "pos": f"{KINEMATICS.l_femur_m:.6f} 0 0"},
        )
        j_tibia = f"joint_{leg.name}_tibia"
        ET.SubElement(
            tibia_body,
            "joint",
            {
                "name": j_tibia,
                "type": "hinge",
                "axis": "0 -1 0",
                "range": f"{tibia_lo:.6f} {tibia_hi:.6f}",
            },
        )
        tibia_inertia = CompositeInertial()
        _add_visual_mesh(tibia_body, "tibia_link", "mat_tibia_link", (0, 0, 0), I_rot, name=f"vis_tibia_{leg.name}")
        tibia_inertia.add_manifest_part(printable["tibia_link"], (0, 0, 0), I_rot)
        _add_visual_mesh(
            tibia_body,
            "foot_boot_tpu",
            "mat_foot_boot_tpu",
            (KINEMATICS.l_tibia_mm, 0.0, 0.0),
            r_foot_boot_local,
            name=f"vis_foot_boot_{leg.name}",
        )
        tibia_inertia.add_manifest_part(
            printable["foot_boot_tpu"],
            (KINEMATICS.l_tibia_mm, 0.0, 0.0),
            r_foot_boot_local,
        )

        _add_visual_mesh(tibia_body, "sts3215_horn", "mat_sts3215_horn", (0, horn_front_offset_mm, 0), r_horn_pos_y, name=f"vis_horn_tibia_f_{leg.name}")
        tibia_inertia.add_manifest_part(hardware["sts3215_horn"], (0, horn_front_offset_mm, 0), r_horn_pos_y)
        _add_visual_mesh(tibia_body, "sts3215_horn", "mat_sts3215_horn", (0, horn_rear_offset_mm, 0), r_horn_neg_y, name=f"vis_horn_tibia_r_{leg.name}")
        tibia_inertia.add_manifest_part(hardware["sts3215_horn"], (0, horn_rear_offset_mm, 0), r_horn_neg_y)

        foot_center_mm = KINEMATICS.l_tibia_sphere_center_mm
        foot_center_m = foot_center_mm * 1e-3
        _add_inertial_el(tibia_body, tibia_inertia)

        ET.SubElement(
            tibia_body,
            "geom",
            {
                "name": f"col_tibia_{leg.name}",
                "type": "capsule",
                "fromto": "0.015 0 0 0.080 0 0",
                "size": "0.010",
                "class": "collision",
            },
        )
        ET.SubElement(
            tibia_body,
            "geom",
            {
                "name": f"col_foot_{leg.name}",
                "type": "sphere",
                "pos": f"{foot_center_m:.6f} 0 0",
                "size": f"{KINEMATICS.foot_radius_m:.6f}",
                "class": "foot_collision",
            },
        )
        # Exact kinematic foot-tip site at (+L_tibia, 0, 0) for analytical IK verification
        ET.SubElement(
            tibia_body,
            "site",
            {
                "name": f"foot_{leg.name}",
                "pos": f"{KINEMATICS.l_tibia_m:.6f} 0 0",
                "size": "0.004",
                "rgba": "1 0.5 0.1 0.0",
            },
        )
        # Touch sensor enclosing sphere covering the entire Ø18mm spherical foot regardless of pitch
        ET.SubElement(
            tibia_body,
            "site",
            {
                "name": f"touch_{leg.name}",
                "type": "sphere",
                "pos": f"{foot_center_m:.6f} 0 0",
                "size": "0.015",
                "rgba": "1 0.5 0.1 0.0",
            },
        )

        # Actuators & joint sensors for this leg
        for jname, lo, hi, q0 in (
            (j_coxa, coxa_lo, coxa_hi, qc0),
            (j_femur, femur_lo, femur_hi, qf0),
            (j_tibia, tibia_lo, tibia_hi, qt0),
        ):
            aname = jname.replace("joint_", "act_")
            ET.SubElement(
                actuator_el,
                "position",
                {
                    "name": aname,
                    "joint": jname,
                    "ctrlrange": f"{lo:.6f} {hi:.6f}",
                },
            )
            joint_names.append(jname)
            neutral_qpos.append(q0)

    # Sensors ordered cleanly: jointpos (18), jointvel (18), actuatorfrc (18), foot touch (6)
    for jname in joint_names:
        ET.SubElement(sensor_el, "jointpos", {"name": f"pos_{jname}", "joint": jname})
    for jname in joint_names:
        ET.SubElement(sensor_el, "jointvel", {"name": f"vel_{jname}", "joint": jname})
    for jname in joint_names:
        aname = jname.replace("joint_", "act_")
        ET.SubElement(sensor_el, "actuatorfrc", {"name": f"frc_{aname}", "actuator": aname})
    for leg in LEG_CONFIGS:
        ET.SubElement(sensor_el, "touch", {"name": f"touch_foot_{leg.name}", "site": f"touch_{leg.name}"})

    # Standing neutral keyframe
    key_el = ET.SubElement(mj, "keyframe")
    qpos_home = [0.0, 0.0, init_trunk_z, 1.0, 0.0, 0.0, 0.0, *neutral_qpos]
    ET.SubElement(
        key_el,
        "key",
        {
            "name": "home",
            "qpos": _fmt(qpos_home),
            "ctrl": _fmt(neutral_qpos),
        },
    )

    _indent_xml(mj)
    xml_str = '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(mj, encoding="unicode")
    xml_out.write_text(xml_str, encoding="utf-8")
    return xml_out


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out = build_mjcf(root)
    print(f"Generated {out}")
