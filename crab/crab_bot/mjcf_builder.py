"""Physics-accurate MuJoCo MJCF generator for the 24-DOF STS3215 Crab Robot (Raspberry Pi 5).

Builds ``models/crab.xml`` directly from ``crab_bot/spec.py`` and ``dist/parts_manifest.json``:
- 6 proven hexapod walking legs (``FL, ML, RL, FR, MR, RR`` — 18 DOF) with TPU foot boots
  and exact kinematic ``foot_<LEG>`` / ``touch_<LEG>`` sites
- 2 articulated front 3-DOF SO-ARM101-inspired crab claws (``CL, CR`` — 6 DOF) using
  ``claw_femur_fixed_jaw`` + ``claw_moving_jaw`` meshes and ``claw_tip_<CLAW>`` sites
- Exact 3D parallel-axis theorem composite inertia per rigid body matching CAD + BOM hardware
  (Pi 5, Waveshare Bus Servo Adapter, KLUNOXJ Buck, 2x WAGO 221-413, KBT 12V 5200 mAh battery
  at ``X = -24 mm``, 24x Feetech STS3215 servos, 32x32 UVC camera on front nose)
- Millimeter-to-meter STL scaling (``scale="0.001 0.001 0.001"``)
- Hardware-matched sensors: trunk IMU (accel, gyro, framequat), 24x joint pos/vel/actuatorfrc,
  6x walking-leg foot touch sensors, and 120 deg DFOV ``front_cam``
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from crab_bot.spec import (
    BATTERY,
    BUCK,
    CAMERA,
    CHASSIS,
    CLAW,
    JOINT_SUFFIXES,
    KINEMATICS,
    LIMB_CONFIGS,
    RPI5,
    SERVO,
    WAGO,
    WALK_LEG_CONFIGS,
    WAVESHARE,
    crab_neutral_angles_rad,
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


def _resolve_part_key(parts: Dict[str, Any], *candidates: str) -> str:
    for key in candidates:
        if key in parts:
            return key
    raise KeyError(f"None of {candidates} found in manifest parts: {sorted(parts.keys())}")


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
) -> Path:
    """Generate physics-accurate ``models/crab.xml`` from spec and parts manifest.

    Args:
        project_root: Repository root containing ``dist/parts_manifest.json``.
        torque_limit_ratio: Fraction of STS3215 stall torque (default 0.60 = 1.764 N*m
            to stay safely within KBT 12V 5A continuous / 10A peak BMS envelope).
        output_path: Optional custom XML path; defaults to ``<root>/models/crab.xml``.
        timestep: MuJoCo physics integrator timestep in seconds (default 0.002 s = 500 Hz).

    Returns:
        Path to the generated MJCF XML file.
    """
    root_dir = Path(project_root).resolve()
    manifest_path = root_dir / "dist" / "parts_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Parts manifest not found at {manifest_path}. Run `uv run crab-build` first."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    printable: Dict[str, Dict[str, Any]] = manifest["printable_parts"]
    hardware: Dict[str, Dict[str, Any]] = manifest["hardware_parts"]
    all_parts: Dict[str, Dict[str, Any]] = {**printable, **hardware}

    claw_fixed_key = _resolve_part_key(printable, "claw_femur_fixed_jaw", "claw_femur_fixed_jaw_x2")
    claw_moving_key = _resolve_part_key(printable, "claw_moving_jaw", "claw_moving_jaw_x2")

    xml_out = Path(output_path).resolve() if output_path else (root_dir / "models" / "crab.xml")
    xml_out.parent.mkdir(parents=True, exist_ok=True)

    try:
        meshdir = str(Path("..") / "dist") if xml_out.parent == root_dir / "models" else str((root_dir / "dist").resolve())
    except Exception:
        meshdir = str((root_dir / "dist").resolve())

    torque_limit_nm = float(SERVO.stall_torque_nm * max(0.1, min(1.0, torque_limit_ratio)))

    mj = ET.Element("mujoco", {"model": "sts3215_crab_24dof"})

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
        claw_fixed_key: ("#dc2626", 0.24, 0.36),
        claw_moving_key: ("#ef4444", 0.24, 0.36),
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

    # Neutral standing height (trunk midplane Z above ground)
    _, qf0, qt0 = KINEMATICS.neutral_angles_rad
    foot_sphere_z0 = (
        KINEMATICS.l_femur_m * math.sin(qf0)
        + KINEMATICS.l_tibia_sphere_center_mm * 1e-3 * math.sin(qf0 + qt0)
        - KINEMATICS.foot_radius_m
    )
    init_trunk_z = -foot_sphere_z0 + 0.001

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
            "pos": "0.54 -0.48 0.34",
            "xyaxes": "0.68 0.73 0.0 -0.32 0.30 0.90",
            "fovy": "42",
        },
    )
    ET.SubElement(
        trunk,
        "camera",
        {
            "name": "track_front_iso",
            "mode": "trackcom",
            "pos": "0.52 -0.34 0.24",
            "xyaxes": "0.55 0.83 0.0 -0.28 0.19 0.94",
            "fovy": "42",
        },
    )
    ET.SubElement(
        trunk,
        "camera",
        {
            "name": "track_side",
            "mode": "trackcom",
            "pos": "0.02 -0.66 0.18",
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
            "pos": "0.02 0.0 0.80",
            "xyaxes": "0 -1 0 1 0 0",
            "fovy": "45",
        },
    )

    # Front 32x32mm 120 deg DFOV UVC camera (-10 deg downward pitch) between CL and CR claws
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

    # Reused battery_cradle_hatch STL is centered at X=0 in its local STL frame, so shift to BATTERY.center_mm[:2]
    hatch_com_x = float(printable["battery_cradle_hatch"]["com_mm"][0])
    hatch_pos_mm = (
        (BATTERY.center_mm[0], BATTERY.center_mm[1], 0.0)
        if abs(hatch_com_x) < 5.0
        else (0.0, 0.0, 0.0)
    )

    trunk_printed: List[Tuple[str, Tuple[float, float, float], Rotation]] = [
        ("chassis_bottom_deck", (0.0, 0.0, 0.0), I_rot),
        ("chassis_top_deck", (0.0, 0.0, 0.0), I_rot),
        ("battery_cradle_hatch", hatch_pos_mm, I_rot),
        ("camera_mount_32x32", (CAMERA.mount_base_x_mm, 0.0, CHASSIS.top_deck_z_max_mm), I_rot),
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

    # 8x coxa STS3215 servos mounted in chassis bottom/top saddles (6 walking legs + 2 front claws)
    for limb in LIMB_CONFIGS:
        r_hip = Rotation.from_euler("z", limb.mount_yaw_deg, degrees=True)
        _add_visual_mesh(trunk, "sts3215_servo", "mat_sts3215_servo", limb.hip_pos_mm, r_hip, name=f"vis_servo_coxa_{limb.name}")
        trunk_inertia.add_manifest_part(hardware["sts3215_servo"], limb.hip_pos_mm, r_hip)

    # Distributed wiring harness + 24 TTL bus cables mass allowance
    wiring_mass_kg = CHASSIS.wiring_and_misc_mass_g * 1e-3
    trunk_inertia.add_component(
        wiring_mass_kg,
        pos_m=(-0.010, 0.0, 0.008),
        rot=I_rot,
        local_com_m=(0.0, 0.0, 0.0),
        local_inertia_kg_m2=_box_inertia_kg_m2(wiring_mass_kg, (0.180, 0.110, 0.030)),
    )
    _add_inertial_el(trunk, trunk_inertia)

    # Trunk fast primitive collision geoms (elongated twin decks + rear-shifted battery bay + upper electronics)
    deck_cx_m = 0.5 * (CHASSIS.deck_x_min_mm + CHASSIS.deck_x_max_mm) * 1e-3
    ET.SubElement(
        trunk,
        "geom",
        {
            "name": "col_trunk_main",
            "type": "box",
            "size": f"{0.5 * CHASSIS.deck_length_x_mm * 1e-3 - 0.005:.4f} {0.5 * CHASSIS.deck_width_y_mm * 1e-3 - 0.006:.4f} 0.026",
            "pos": f"{deck_cx_m:.4f} 0 0",
            "class": "collision",
        },
    )
    ET.SubElement(
        trunk,
        "geom",
        {
            "name": "col_trunk_battery",
            "type": "box",
            "size": "0.044 0.030 0.012",
            "pos": f"{BATTERY.center_mm[0] * 1e-3:.4f} {BATTERY.center_mm[1] * 1e-3:.4f} -0.0345",
            "class": "collision",
        },
    )
    ET.SubElement(
        trunk,
        "geom",
        {
            "name": "col_trunk_elec",
            "type": "box",
            "size": "0.080 0.048 0.012",
            "pos": "-0.015 0 0.038",
            "class": "collision",
        },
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
    horn_front_offset_mm = SERVO.horn_front_center_z_mm
    horn_rear_offset_mm = SERVO.horn_rear_center_z_mm

    actuator_el = ET.SubElement(mj, "actuator")
    sensor_el = ET.SubElement(mj, "sensor")

    # IMU sensors
    ET.SubElement(sensor_el, "accelerometer", {"name": "imu_accel", "site": "imu"})
    ET.SubElement(sensor_el, "gyro", {"name": "imu_gyro", "site": "imu"})
    ET.SubElement(sensor_el, "framequat", {"name": "imu_quat", "objtype": "site", "objname": "imu"})

    coxa_lo, coxa_hi = KINEMATICS.coxa_limits_rad
    femur_lo, femur_hi = KINEMATICS.femur_limits_rad
    tibia_lo, tibia_hi = KINEMATICS.tibia_limits_rad
    jaw_lo, jaw_hi = CLAW.jaw_limits_rad

    joint_names: List[str] = []
    neutral_all = list(crab_neutral_angles_rad())

    for limb_idx, limb in enumerate(LIMB_CONFIGS):
        is_claw = limb.role == "claw"
        r_hip = Rotation.from_euler("z", limb.mount_yaw_deg, degrees=True)
        q_hip = _rot_to_mj_quat(r_hip)

        # ---- 1. COXA BODY ----
        coxa_body = ET.SubElement(
            trunk,
            "body",
            {"name": f"coxa_{limb.name}", "pos": _fmt(limb.hip_pos_m), "quat": _fmt(q_hip)},
        )
        j_coxa = f"joint_{limb.name}_coxa"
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
        _add_visual_mesh(coxa_body, "coxa_clevis_bracket", "mat_coxa_clevis_bracket", (0, 0, 0), I_rot, name=f"vis_coxa_{limb.name}")
        coxa_inertia.add_manifest_part(printable["coxa_clevis_bracket"], (0, 0, 0), I_rot)

        _add_visual_mesh(coxa_body, "sts3215_horn", "mat_sts3215_horn", (0, 0, horn_front_offset_mm), I_rot, name=f"vis_horn_coxa_top_{limb.name}")
        coxa_inertia.add_manifest_part(hardware["sts3215_horn"], (0, 0, horn_front_offset_mm), I_rot)
        _add_visual_mesh(coxa_body, "sts3215_horn", "mat_sts3215_horn", (0, 0, horn_rear_offset_mm), r_horn_bot_z, name=f"vis_horn_coxa_bot_{limb.name}")
        coxa_inertia.add_manifest_part(hardware["sts3215_horn"], (0, 0, horn_rear_offset_mm), r_horn_bot_z)

        _add_visual_mesh(
            coxa_body,
            "sts3215_servo",
            "mat_sts3215_servo",
            (KINEMATICS.l_coxa_mm, 0, 0),
            r_femur_servo_local,
            name=f"vis_servo_femur_{limb.name}",
        )
        coxa_inertia.add_manifest_part(hardware["sts3215_servo"], (KINEMATICS.l_coxa_mm, 0, 0), r_femur_servo_local)
        _add_inertial_el(coxa_body, coxa_inertia)

        ET.SubElement(
            coxa_body,
            "geom",
            {
                "name": f"col_coxa_{limb.name}",
                "type": "capsule",
                "fromto": f"0.015 0 0 {KINEMATICS.l_coxa_m:.4f} 0 0",
                "size": "0.016",
                "class": "collision",
            },
        )

        # ---- 2. FEMUR BODY (walking femur OR claw fixed jaw) ----
        femur_body = ET.SubElement(
            coxa_body,
            "body",
            {"name": f"femur_{limb.name}", "pos": f"{KINEMATICS.l_coxa_m:.6f} 0 0"},
        )
        j_femur = f"joint_{limb.name}_femur"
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
        femur_part_key = claw_fixed_key if is_claw else "femur_link"
        _add_visual_mesh(femur_body, femur_part_key, f"mat_{femur_part_key}", (0, 0, 0), I_rot, name=f"vis_femur_{limb.name}")
        femur_inertia.add_manifest_part(printable[femur_part_key], (0, 0, 0), I_rot)

        _add_visual_mesh(femur_body, "sts3215_horn", "mat_sts3215_horn", (0, horn_front_offset_mm, 0), r_horn_pos_y, name=f"vis_horn_femur_f_{limb.name}")
        femur_inertia.add_manifest_part(hardware["sts3215_horn"], (0, horn_front_offset_mm, 0), r_horn_pos_y)
        _add_visual_mesh(femur_body, "sts3215_horn", "mat_sts3215_horn", (0, horn_rear_offset_mm, 0), r_horn_neg_y, name=f"vis_horn_femur_r_{limb.name}")
        femur_inertia.add_manifest_part(hardware["sts3215_horn"], (0, horn_rear_offset_mm, 0), r_horn_neg_y)

        _add_visual_mesh(
            femur_body,
            "sts3215_servo",
            "mat_sts3215_servo",
            (KINEMATICS.l_femur_mm, 0, 0),
            r_tibia_servo_local,
            name=f"vis_servo_tibia_{limb.name}",
        )
        femur_inertia.add_manifest_part(hardware["sts3215_servo"], (KINEMATICS.l_femur_mm, 0, 0), r_tibia_servo_local)
        _add_inertial_el(femur_body, femur_inertia)

        ET.SubElement(
            femur_body,
            "geom",
            {
                "name": f"col_femur_{limb.name}",
                "type": "capsule",
                "fromto": f"0.010 0 0 {KINEMATICS.l_femur_m:.4f} 0 0",
                "size": "0.014",
                "class": "collision",
            },
        )
        if is_claw:
            ET.SubElement(
                femur_body,
                "geom",
                {
                    "name": f"col_claw_fixed_{limb.name}",
                    "type": "capsule",
                    "fromto": "0.078 0 0.018 0.138 0 0.008",
                    "size": "0.009",
                    "class": "collision",
                },
            )
            ET.SubElement(
                femur_body,
                "site",
                {
                    "name": f"claw_fixed_tip_{limb.name}",
                    "pos": "0.142 0 0.006",
                    "size": "0.004",
                    "rgba": "1 0.2 0.2 0.0",
                },
            )

        # ---- 3. TIBIA / MOVING JAW BODY ----
        tibia_body = ET.SubElement(
            femur_body,
            "body",
            {"name": f"tibia_{limb.name}", "pos": f"{KINEMATICS.l_femur_m:.6f} 0 0"},
        )
        j_tibia = f"joint_{limb.name}_tibia"
        distal_lo, distal_hi = (jaw_lo, jaw_hi) if is_claw else (tibia_lo, tibia_hi)
        ET.SubElement(
            tibia_body,
            "joint",
            {
                "name": j_tibia,
                "type": "hinge",
                "axis": "0 -1 0",
                "range": f"{distal_lo:.6f} {distal_hi:.6f}",
            },
        )
        tibia_inertia = CompositeInertial()

        if is_claw:
            _add_visual_mesh(tibia_body, claw_moving_key, f"mat_{claw_moving_key}", (0, 0, 0), I_rot, name=f"vis_tibia_{limb.name}")
            tibia_inertia.add_manifest_part(printable[claw_moving_key], (0, 0, 0), I_rot)
        else:
            _add_visual_mesh(tibia_body, "tibia_link", "mat_tibia_link", (0, 0, 0), I_rot, name=f"vis_tibia_{limb.name}")
            tibia_inertia.add_manifest_part(printable["tibia_link"], (0, 0, 0), I_rot)
            _add_visual_mesh(
                tibia_body,
                "foot_boot_tpu",
                "mat_foot_boot_tpu",
                (KINEMATICS.l_tibia_mm, 0.0, 0.0),
                r_foot_boot_local,
                name=f"vis_foot_boot_{limb.name}",
            )
            tibia_inertia.add_manifest_part(
                printable["foot_boot_tpu"],
                (KINEMATICS.l_tibia_mm, 0.0, 0.0),
                r_foot_boot_local,
            )

        _add_visual_mesh(tibia_body, "sts3215_horn", "mat_sts3215_horn", (0, horn_front_offset_mm, 0), r_horn_pos_y, name=f"vis_horn_tibia_f_{limb.name}")
        tibia_inertia.add_manifest_part(hardware["sts3215_horn"], (0, horn_front_offset_mm, 0), r_horn_pos_y)
        _add_visual_mesh(tibia_body, "sts3215_horn", "mat_sts3215_horn", (0, horn_rear_offset_mm, 0), r_horn_neg_y, name=f"vis_horn_tibia_r_{limb.name}")
        tibia_inertia.add_manifest_part(hardware["sts3215_horn"], (0, horn_rear_offset_mm, 0), r_horn_neg_y)

        _add_inertial_el(tibia_body, tibia_inertia)

        if is_claw:
            ET.SubElement(
                tibia_body,
                "geom",
                {
                    "name": f"col_claw_moving_{limb.name}",
                    "type": "capsule",
                    "fromto": "0.015 0 0 0.060 0 0.008",
                    "size": "0.009",
                    "class": "collision",
                },
            )
            ET.SubElement(
                tibia_body,
                "site",
                {
                    "name": f"claw_tip_{limb.name}",
                    "pos": f"{CLAW.jaw_length_m:.6f} 0 0.011",
                    "size": "0.004",
                    "rgba": "1 0.3 0.1 0.0",
                },
            )
        else:
            foot_center_m = KINEMATICS.l_tibia_sphere_center_mm * 1e-3
            ET.SubElement(
                tibia_body,
                "geom",
                {
                    "name": f"col_tibia_{limb.name}",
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
                    "name": f"col_foot_{limb.name}",
                    "type": "sphere",
                    "pos": f"{foot_center_m:.6f} 0 0",
                    "size": f"{KINEMATICS.foot_radius_m:.6f}",
                    "class": "foot_collision",
                },
            )
            ET.SubElement(
                tibia_body,
                "site",
                {
                    "name": f"foot_{limb.name}",
                    "pos": f"{KINEMATICS.l_tibia_m:.6f} 0 0",
                    "size": "0.004",
                    "rgba": "1 0.5 0.1 0.0",
                },
            )
            ET.SubElement(
                tibia_body,
                "site",
                {
                    "name": f"touch_{limb.name}",
                    "type": "sphere",
                    "pos": f"{foot_center_m:.6f} 0 0",
                    "size": "0.015",
                    "rgba": "1 0.5 0.1 0.0",
                },
            )

        # Actuators for this limb (ordered cleanly by LIMB_CONFIGS x JOINT_SUFFIXES)
        for suf_idx, (jname, lo, hi) in enumerate(
            (
                (j_coxa, coxa_lo, coxa_hi),
                (j_femur, femur_lo, femur_hi),
                (j_tibia, distal_lo, distal_hi),
            )
        ):
            _ = JOINT_SUFFIXES[suf_idx]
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

    # Sensors ordered cleanly: jointpos (24), jointvel (24), actuatorfrc (24), walking-leg foot touch (6)
    for jname in joint_names:
        ET.SubElement(sensor_el, "jointpos", {"name": f"pos_{jname}", "joint": jname})
    for jname in joint_names:
        ET.SubElement(sensor_el, "jointvel", {"name": f"vel_{jname}", "joint": jname})
    for jname in joint_names:
        aname = jname.replace("joint_", "act_")
        ET.SubElement(sensor_el, "actuatorfrc", {"name": f"frc_{aname}", "actuator": aname})
    for leg in WALK_LEG_CONFIGS:
        ET.SubElement(sensor_el, "touch", {"name": f"touch_foot_{leg.name}", "site": f"touch_{leg.name}"})

    # Standing neutral keyframe (6 walking legs neutral + CL/CR held proudly out front)
    key_el = ET.SubElement(mj, "keyframe")
    qpos_home = [0.0, 0.0, init_trunk_z, 1.0, 0.0, 0.0, 0.0, *neutral_all]
    ET.SubElement(
        key_el,
        "key",
        {
            "name": "home",
            "qpos": _fmt(qpos_home),
            "ctrl": _fmt(neutral_all),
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
