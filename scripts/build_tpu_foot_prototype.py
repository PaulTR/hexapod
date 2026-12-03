#!/usr/bin/env python3
"""Standalone generator for the wrap-around 95A TPU foot boot prototype.

Reads the existing ``dist/stl/tibia_link_x6.stl`` directly (read-only) and
builds a conformal, 100% support-free, watertight wrap-around 95A TPU foot boot
exported in upright print orientation (flat traction pad on Z = 0, open cuff
facing UP at Z = +24.0 mm).

ZERO existing project files are modified by this script.

Outputs:
  - dist/prototypes/tpu_foot_boot_test_x1.stl
  - dist/prototypes/tpu_foot_boot_preview.png
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Sequence

import manifold3d as m3d
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

REPO_ROOT = Path(__file__).resolve().parent.parent
TIBIA_STL = REPO_ROOT / "dist" / "stl" / "tibia_link_x6.stl"
OUT_DIR = REPO_ROOT / "dist" / "prototypes"
OUT_STL = OUT_DIR / "tpu_foot_boot_test_x1.stl"
OUT_PNG = OUT_DIR / "tpu_foot_boot_preview.png"

# --- Geometric specification (all dimensions in mm, tibia_link frame) ---
X_CUFF_MOUTH = 80.0          # Open cuff lip (5.0 mm below X=75 truss window)
X_LEADIN_END = 81.1          # End of 1.1 mm 45° flared lead-in bevel
X_TIBIA_TIP = 94.0           # Distal flat end of tibia_link_x6.stl
X_SOCKET_FLOOR = 94.05       # +0.05 mm axial tip clearance (zero coplanar kissing at t=0)
X_BEVEL_LOWER = 99.5         # Lower dome bevel knee
X_FLOOR_PAD = 104.0          # Flat grippy floor contact pad (+10.0 mm over tibia)

RADIAL_CLEARANCE = 0.35      # Uniform radial slip-fit clearance (+0.70 mm diametral)
LEADIN_BEVEL = 1.10          # 45° flared lead-in at cuff mouth
CUFF_WALL = 2.80             # Uniform TPU cuff wall around entire X=80 profile

R_EQUATOR = 12.4             # Ø24.8 mm foot dome equator at X=94.0
R_LOWER_BEVEL = 10.6         # Ø21.2 mm lower dome bevel at X=99.5
R_FLOOR_PAD = 6.8            # Ø13.6 mm flat contact pad at X=104.0 (~40.2° overhang)

R_M3_THRU = 1.7              # Ø3.4 mm axial M3 through-bore
R_M3_CBORE = 3.4             # Ø6.8 mm recessed M3 counterbore
X_CBORE_START = 97.5         # 6.5 mm deep counterbore (X = 97.5..104.0)
X_CONE_TOP = X_CBORE_START - (R_M3_CBORE - R_M3_THRU)  # 95.8 mm -> exact 45° cone

LOFT_SEGMENTS = 180          # Angular samples around each closed convex ring
DENSITY_TPU_95A_INFILL = 0.95  # Effective printed density (g/cm³ @ ~20% gyroid, 3-4 walls)


def trimesh_to_manifold(tm: trimesh.Trimesh) -> m3d.Manifold:
    return m3d.Manifold(
        m3d.Mesh(
            vert_properties=np.asarray(tm.vertices, dtype=np.float32),
            tri_verts=np.asarray(tm.faces, dtype=np.uint32),
        )
    )


def manifold_to_trimesh(mf: m3d.Manifold) -> trimesh.Trimesh:
    mesh = mf.to_mesh()
    verts = np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3]
    faces = np.asarray(mesh.tri_verts, dtype=np.int64)
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def offset_cs(cs: m3d.CrossSection, delta: float) -> m3d.CrossSection:
    return cs.offset(delta, m3d.JoinType.Round, circular_segments=96)


def ray_sample_convex_poly(poly: np.ndarray, n: int = LOFT_SEGMENTS) -> np.ndarray:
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
            raise RuntimeError(f"Ray miss at angle index {i}")
        pts[i] = np.min(t[hit]) * d
    return pts


def ray_sample_convex_cs(cs: m3d.CrossSection, n: int = LOFT_SEGMENTS) -> np.ndarray:
    """Sample a convex 2D CrossSection containing the origin at ``n`` uniform angles."""
    polys = cs.to_polygons()
    if not polys:
        raise ValueError("Empty cross-section")
    poly = max(polys, key=lambda p: len(p))
    return ray_sample_convex_poly(poly, n=n)


def build_ring_loft(
    stations: Sequence[tuple[float, np.ndarray]],
) -> m3d.Manifold:
    """Build a watertight Manifold by lofting strictly ordered (z, ring_xy) stations."""
    m = len(stations)
    n = stations[0][1].shape[0]
    verts_list = []
    for z, ring in stations:
        ring3 = np.column_stack([ring[:, 0], ring[:, 1], np.full(n, z, dtype=np.float64)])
        verts_list.append(ring3)

    # Bottom and top center vertices for watertight end caps
    z_bot = stations[0][0]
    z_top = stations[-1][0]
    bot_center_idx = m * n
    top_center_idx = m * n + 1
    verts = np.vstack(verts_list + [np.array([[0.0, 0.0, z_bot], [0.0, 0.0, z_top]])])

    faces = []
    # Side quads (CCW viewed from outside -> outward normals)
    for s in range(m - 1):
        b0 = s * n
        b1 = (s + 1) * n
        for k in range(n):
            kn = (k + 1) % n
            v00 = b0 + k
            v01 = b0 + kn
            v10 = b1 + k
            v11 = b1 + kn
            faces.append([v00, v01, v11])
            faces.append([v00, v11, v10])

    # Bottom cap (normal pointing -Z)
    for k in range(n):
        kn = (k + 1) % n
        faces.append([bot_center_idx, kn, k])

    # Top cap (normal pointing +Z)
    top_base = (m - 1) * n
    for k in range(n):
        kn = (k + 1) % n
        faces.append([top_center_idx, top_base + k, top_base + kn])

    mf = m3d.Manifold(
        m3d.Mesh(
            vert_properties=np.asarray(verts, dtype=np.float32),
            tri_verts=np.asarray(faces, dtype=np.uint32),
        )
    )
    if mf.status() != m3d.Error.NoError:
        raise RuntimeError(f"Ring loft manifold error: {mf.status()}")
    return mf


def circle_ring(radius: float, n: int = LOFT_SEGMENTS) -> np.ndarray:
    thetas = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([radius * np.cos(thetas), radius * np.sin(thetas)])


def tibia_to_print_transform(mf: m3d.Manifold) -> m3d.Manifold:
    """Transform from tibia frame (X in [80, 104]) to upright print frame (Z in [0, 24]).

    Exact rigid transform:
      p_print = Ry(+90 deg) @ p_tibia + [0, 0, 104.0]
      (x_p, y_p, z_p) = (z_t, y_t, 104.0 - x_t)
    Exact inverse:
      p_tibia = Ry(-90 deg) @ (p_print - [0, 0, 104.0])
      (x_t, y_t, z_t) = (104.0 - z_p, y_p, x_p)
    """
    return mf.rotate([0.0, 90.0, 0.0]).translate([0.0, 0.0, X_FLOOR_PAD])


def print_to_tibia_transform(mf: m3d.Manifold) -> m3d.Manifold:
    """Exact inverse of ``tibia_to_print_transform``."""
    return mf.translate([0.0, 0.0, -X_FLOOR_PAD]).rotate([0.0, -90.0, 0.0])


def build_boot() -> tuple[m3d.Manifold, m3d.Manifold, m3d.Manifold, dict]:
    """Generate the boot in both tibia coordinates and upright print coordinates."""
    if not TIBIA_STL.exists():
        raise FileNotFoundError(f"Missing tibia STL: {TIBIA_STL}")

    tibia_tm = trimesh.load(TIBIA_STL, force="mesh")
    tibia_m = trimesh_to_manifold(tibia_tm)

    # Rotate tibia so +X_tibia aligns with +Z_rot: Ry(-90 deg) -> (x', y', z') = (-z_t, y_t, x_t)
    rot_m = tibia_m.rotate([0.0, -90.0, 0.0])

    # Extract exact 2D convex cross-sections at X = 80.0, 81.1, 86.0, 90.0, 93.8 mm
    cs_80 = rot_m.slice(X_CUFF_MOUTH).hull()
    cs_81_1 = rot_m.slice(X_LEADIN_END).hull()
    cs_86 = rot_m.slice(86.0).hull()
    cs_90 = rot_m.slice(90.0).hull()
    cs_93_8 = rot_m.slice(93.8).hull()

    # 1. Outer 95A TPU shell (smooth conformal cuff -> circular foot dome -> flat pad)
    #    Subdivide the X=80..94 transition into 4 uniform linear rings for crisp shading & mesh quality.
    ring_outer_80 = ray_sample_convex_cs(offset_cs(cs_80, RADIAL_CLEARANCE + CUFF_WALL))
    ring_outer_94 = circle_ring(R_EQUATOR)
    outer_stations = [
        (X_CUFF_MOUTH + frac * (X_TIBIA_TIP - X_CUFF_MOUTH), (1.0 - frac) * ring_outer_80 + frac * ring_outer_94)
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0)
    ] + [
        (X_BEVEL_LOWER, circle_ring(R_LOWER_BEVEL)),
        (X_FLOOR_PAD, circle_ring(R_FLOOR_PAD)),
    ]
    outer_rot = build_ring_loft(outer_stations)

    # 2. Inner conformal tapered socket (X in [80.0, 94.0]) + 1.1 mm 45° flared lead-in bevel
    #    Overshoots past X=80.0 to X=79.3 at the same 45° slope for a crisp boolean mouth cut.
    inner_stations = [
        (79.3, ray_sample_convex_cs(offset_cs(cs_80, RADIAL_CLEARANCE + LEADIN_BEVEL + 0.70))),
        (X_CUFF_MOUTH, ray_sample_convex_cs(offset_cs(cs_80, RADIAL_CLEARANCE + LEADIN_BEVEL))),
        (X_LEADIN_END, ray_sample_convex_cs(offset_cs(cs_81_1, RADIAL_CLEARANCE))),
        (86.0, ray_sample_convex_cs(offset_cs(cs_86, RADIAL_CLEARANCE))),
        (90.0, ray_sample_convex_cs(offset_cs(cs_90, RADIAL_CLEARANCE))),
        (93.8, ray_sample_convex_cs(offset_cs(cs_93_8, RADIAL_CLEARANCE))),
        (X_SOCKET_FLOOR, ray_sample_convex_cs(offset_cs(cs_93_8, RADIAL_CLEARANCE))),
    ]
    inner_rot = build_ring_loft(inner_stations)

    # 3. Recessed axial M3 mounting bore (aligns with tibia Ø3.4 bore & X=84..87 captive M3 nut)
    #    - Ø3.4 mm through-hole (X = 92.0..98.0)
    #    - Exact 45° support-free ceiling cone (Ø3.4 @ X=95.8 -> Ø6.8 @ X=97.5)
    #    - Ø6.8 mm recessed counterbore (X = 97.5..105.0, 6.5 mm deep from floor X=104.0)
    bore_thru = m3d.Manifold.cylinder(
        height=6.0, radius_low=R_M3_THRU, radius_high=R_M3_THRU, circular_segments=96
    ).translate([0.0, 0.0, 92.0])
    bore_cone = m3d.Manifold.cylinder(
        height=X_CBORE_START - X_CONE_TOP,
        radius_low=R_M3_THRU,
        radius_high=R_M3_CBORE,
        circular_segments=96,
    ).translate([0.0, 0.0, X_CONE_TOP])
    bore_cbore = m3d.Manifold.cylinder(
        height=7.5, radius_low=R_M3_CBORE, radius_high=R_M3_CBORE, circular_segments=96
    ).translate([0.0, 0.0, X_CBORE_START])

    boot_rot = outer_rot - inner_rot - bore_thru - bore_cone - bore_cbore
    boot_tibia = boot_rot.rotate([0.0, 90.0, 0.0])
    boot_print = tibia_to_print_transform(boot_tibia)

    # --- Verification metrics ---
    # Slide-on sweep t = 0..20 mm (41 steps) in tibia frame
    sweep_steps = np.linspace(0.0, 20.0, 41)
    max_interference = 0.0
    for t in sweep_steps:
        vol = (boot_tibia.translate([float(t), 0.0, 0.0]) ^ tibia_m).volume()
        if vol > max_interference:
            max_interference = vol

    # Overhang angle audit on upright print mesh (faces with Z > 0.05 mm)
    print_tm = manifold_to_trimesh(boot_print)
    fn = print_tm.face_normals
    fc = print_tm.triangles_center
    down_mask = (fn[:, 2] < -1e-4) & (fc[:, 2] > 0.05)
    if np.any(down_mask):
        overhang_angles = np.degrees(np.arcsin(np.clip(-fn[down_mask, 2], 0.0, 1.0)))
        max_overhang_deg = float(overhang_angles.max())
        faces_gt_45 = int(np.sum(overhang_angles > 45.5))
    else:
        max_overhang_deg = 0.0
        faces_gt_45 = 0

    # Cuff wall thickness check at X = 82.0 mm (just below the 1.1 mm mouth lead-in)
    cs_cuff_boot = boot_rot.slice(82.0)
    polys_82 = cs_cuff_boot.to_polygons()
    ring_outer = ray_sample_convex_poly(polys_82[0])
    ring_inner = ray_sample_convex_poly(polys_82[1])
    r_out = np.linalg.norm(ring_outer, axis=1)
    r_in = np.linalg.norm(ring_inner, axis=1)
    if r_out.mean() < r_in.mean():
        r_out, r_in = r_in, r_out
    min_cuff_wall_82 = float(np.min(r_out - r_in))

    # Minimum radial clearance check across X = 81.5, 86.0, 90.0, 93.5 mm
    min_radial_gap = float("inf")
    for x_chk in (81.5, 86.0, 90.0, 93.5):
        r_tib = np.linalg.norm(ray_sample_convex_cs(rot_m.slice(x_chk).hull()), axis=1)
        p_boot = boot_rot.slice(x_chk).to_polygons()
        r_b = [np.linalg.norm(ray_sample_convex_poly(p), axis=1) for p in p_boot]
        r_socket = min(r_b, key=lambda arr: arr.mean())
        gap = float(np.min(r_socket - r_tib))
        min_radial_gap = min(min_radial_gap, gap)

    vol_mm3 = float(boot_print.volume())
    bbox_print = boot_print.bounding_box()
    bbox_tibia = boot_tibia.bounding_box()

    metrics = {
        "volume_mm3": vol_mm3,
        "volume_cm3": vol_mm3 / 1000.0,
        "mass_g_095": vol_mm3 * DENSITY_TPU_95A_INFILL / 1000.0,
        "bbox_print": bbox_print,
        "bbox_tibia": bbox_tibia,
        "watertight": bool(print_tm.is_watertight),
        "euler_number": int(print_tm.euler_number),
        "num_vertices": int(len(print_tm.vertices)),
        "num_faces": int(len(print_tm.faces)),
        "max_slide_interference_mm3": float(max_interference),
        "max_overhang_deg": max_overhang_deg,
        "faces_overhang_gt_45_5": faces_gt_45,
        "min_cuff_wall_x82_mm": min_cuff_wall_82,
        "min_radial_gap_mm": min_radial_gap,
    }
    return tibia_m, boot_tibia, boot_print, metrics


def _shade_mesh_triangles(
    tm: trimesh.Trimesh,
    base_rgb: tuple[float, float, float],
    light_dir: np.ndarray,
    alpha: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    tris = tm.triangles
    normals = tm.face_normals
    ld = light_dir / np.linalg.norm(light_dir)
    # Two-light soft studio shading (key + subtle rim/ambient)
    ndotl = np.clip(normals @ ld, 0.0, 1.0)
    fill = np.clip(normals @ np.array([-0.4, -0.6, 0.7]), 0.0, 1.0)
    intensity = 0.28 + 0.58 * ndotl + 0.14 * fill
    rgb = np.clip(np.outer(intensity, np.array(base_rgb)), 0.0, 1.0)
    rgba = np.column_stack([rgb, np.full(len(rgb), alpha)])
    return tris, rgba


def _slice_polygons_plane_z0(mf: m3d.Manifold) -> list[np.ndarray]:
    """Slice a Manifold in tibia coordinates along Z = 0 -> list of (M, 2) (X, Y) closed loops."""
    cs = mf.slice(0.0)
    loops = []
    for poly in cs.to_polygons():
        p = np.asarray(poly, dtype=np.float64)
        loops.append(np.vstack([p, p[0]]))
    return loops


def _slice_polygons_plane_x(mf: m3d.Manifold, x_val: float) -> list[np.ndarray]:
    """Slice a Manifold in tibia coordinates along X = x_val -> list of (M, 2) (Y, Z) loops."""
    rot = mf.rotate([0.0, -90.0, 0.0])  # (x', y', z') = (-z_t, y_t, x_t)
    cs = rot.slice(x_val)
    loops = []
    for poly in cs.to_polygons():
        p = np.asarray(poly, dtype=np.float64)
        # Convert (x', y') = (-z_t, y_t) -> (y_t, z_t)
        yz = np.column_stack([p[:, 1], -p[:, 0]])
        loops.append(np.vstack([yz, yz[0]]))
    return loops


def render_preview(
    tibia_m: m3d.Manifold,
    boot_tibia: m3d.Manifold,
    boot_print: m3d.Manifold,
    metrics: dict,
    output_paths: Sequence[Path],
) -> None:
    """Render a crisp 3-panel verification figure."""
    bg = "#0f172a"
    panel_bg = "#141e33"
    fg = "#f1f5f9"
    muted = "#94a3b8"
    tpu_hex = "#f97316"
    tpu_rgb = (0.98, 0.45, 0.09)
    tibia_hex = "#38bdf8"
    tibia_rgb = (0.22, 0.74, 0.97)
    green_hex = "#4ade80"
    gold_hex = "#facc15"

    fig = plt.figure(figsize=(20.0, 7.6), dpi=160, facecolor=bg)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.02, 1.12, 1.38], wspace=0.22, left=0.025, right=0.985, top=0.84, bottom=0.14)

    fig.suptitle(
        "Standalone Wrap-Around 95A TPU Foot Boot Prototype (Zero Existing Files Modified)",
        color=fg,
        fontsize=15.5,
        fontweight="bold",
        y=0.955,
    )
    subtitle = (
        f"STL: tpu_foot_boot_test_x1.stl   |   "
        f"Print BBox: 24.8 × 24.8 × 24.0 mm (Z = 0..24.0)   |   "
        f"Vol: {metrics['volume_cm3']:.2f} cm³ ({metrics['mass_g_095']:.2f} g @ 0.95 g/cm³)   |   "
        f"Slide-On Sweep: {metrics['max_slide_interference_mm3']:.6f} mm³   |   "
        f"Max Overhang: {metrics['max_overhang_deg']:.1f}° (Support-Free)"
    )
    fig.text(0.5, 0.905, subtitle, ha="center", va="center", color=muted, fontsize=10.2)

    light = np.array([0.45, -0.55, 0.70])

    # =========================================================================
    # PANEL 1: 3D Shaded Upright Print-Oriented Boot (Z = 0 on build plate)
    # =========================================================================
    ax1 = fig.add_subplot(gs[0, 0], projection="3d", facecolor=panel_bg)
    boot_print_tm = manifold_to_trimesh(boot_print)
    tris1, rgba1 = _shade_mesh_triangles(boot_print_tm, tpu_rgb, light)
    col1 = Poly3DCollection(tris1, facecolors=rgba1, edgecolors="none", antialiased=False)
    ax1.add_collection3d(col1)

    # Subtle build plate grid at Z = 0
    g_vals = np.linspace(-15, 15, 7)
    for g in g_vals:
        ax1.plot([g, g], [-15, 15], [0, 0], color="#334155", lw=0.6, alpha=0.6)
        ax1.plot([-15, 15], [g, g], [0, 0], color="#334155", lw=0.6, alpha=0.6)

    ax1.set_xlim(-15, 15)
    ax1.set_ylim(-15, 15)
    ax1.set_zlim(0, 27)
    ax1.set_box_aspect((30, 30, 27))
    ax1.view_init(elev=25, azim=-40)
    ax1.set_title("1. Upright Print Orientation (Support-Free)", color=tpu_hex, fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("X (mm)", color=muted, fontsize=8.5, labelpad=4)
    ax1.set_ylabel("Y (mm)", color=muted, fontsize=8.5, labelpad=4)
    ax1.set_zlabel("Z Print (mm)", color=muted, fontsize=8.5, labelpad=4)
    ax1.tick_params(colors=muted, labelsize=7.5)
    for pane in (ax1.xaxis.pane, ax1.yaxis.pane, ax1.zaxis.pane):
        pane.set_facecolor((0.08, 0.12, 0.20, 0.9))
        pane.set_edgecolor("#1e293b")
    ax1.text2D(
        0.5,
        -0.025,
        "Z = 0.0 mm: Ø13.6 mm flat floor pad on build plate\nZ = 24.0 mm: Open conformal cuff UP (1.1 mm 45° lead-in)",
        transform=ax1.transAxes,
        ha="center",
        va="top",
        color=fg,
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0b1220", edgecolor="#334155", alpha=0.92),
    )

    # =========================================================================
    # PANEL 2: 3D Boot Slipped onto Distal tibia_link_x6.stl
    # =========================================================================
    ax2 = fig.add_subplot(gs[0, 1], projection="3d", facecolor=panel_bg)
    # Clip tibia to distal half X >= 55 mm so the boot & truss & nut slot fill the frame cleanly
    clip_box = m3d.Manifold.cube([60.0, 60.0, 40.0], center=False).translate([55.0, -30.0, -20.0])
    tibia_distal_tm = manifold_to_trimesh(tibia_m ^ clip_box)
    boot_tibia_tm = manifold_to_trimesh(boot_tibia)

    # Cut away the +Z half of the boot? Better: show full opaque tibia + translucent cutaway-free boot OR full boot + tibia!
    # Show full solid tibia + semi-transparent boot on top so you see the conformal wrap & nut capture!
    tris_t, rgba_t = _shade_mesh_triangles(tibia_distal_tm, tibia_rgb, np.array([0.3, -0.6, 0.7]), alpha=1.0)
    tris_b, rgba_b = _shade_mesh_triangles(boot_tibia_tm, tpu_rgb, np.array([0.3, -0.6, 0.7]), alpha=0.72)

    ax2.add_collection3d(Poly3DCollection(tris_t, facecolors=rgba_t, edgecolors="none", antialiased=False))
    ax2.add_collection3d(Poly3DCollection(tris_b, facecolors=rgba_b, edgecolors="none", antialiased=False))

    ax2.set_xlim(55, 108)
    ax2.set_ylim(-20, 20)
    ax2.set_zlim(-18, 18)
    ax2.set_box_aspect((53, 40, 36))
    ax2.view_init(elev=22, azim=-55)
    ax2.set_title("2. Slipped onto Existing tibia_link_x6.stl", color=tibia_hex, fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel("X Tibia (mm)", color=muted, fontsize=8.5, labelpad=4)
    ax2.set_ylabel("Y (mm)", color=muted, fontsize=8.5, labelpad=4)
    ax2.set_zlabel("Z (mm)", color=muted, fontsize=8.5, labelpad=4)
    ax2.tick_params(colors=muted, labelsize=7.5)
    for pane in (ax2.xaxis.pane, ax2.yaxis.pane, ax2.zaxis.pane):
        pane.set_facecolor((0.08, 0.12, 0.20, 0.9))
        pane.set_edgecolor("#1e293b")
    ax2.text2D(
        0.5,
        -0.025,
        "14.0 mm conformal encapsulation (X = 80..94 mm)\nTraps X=84..87 M3 nut; clears X≤75 truss window by 5 mm",
        transform=ax2.transAxes,
        ha="center",
        va="top",
        color=fg,
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0b1220", edgecolor="#334155", alpha=0.92),
    )

    # =========================================================================
    # PANEL 3: Longitudinal Z=0 Cutaway + Inset X=82.0 Cuff Cross-Section
    # =========================================================================
    ax3 = fig.add_subplot(gs[0, 2], facecolor=panel_bg)

    tibia_loops = _slice_polygons_plane_z0(tibia_m)
    boot_loops = _slice_polygons_plane_z0(boot_tibia)

    for i, loop in enumerate(tibia_loops):
        ax3.plot(loop[:, 0], loop[:, 1], color=tibia_hex, lw=2.2, label="Existing tibia_link_x6.stl (UNTOUCHED)" if i == 0 else None)
    for i, loop in enumerate(boot_loops):
        ax3.fill(loop[:, 0], loop[:, 1], color=tpu_hex, alpha=0.18)
        ax3.plot(loop[:, 0], loop[:, 1], color=tpu_hex, lw=2.4, label="95A TPU Foot Boot (2.8 mm cuff wall)" if i == 0 else None)

    # Overlay M3x14 SHCS bolt + captive M3 hex nut schematic in gold/green dashed lines
    # M3 SHCS head: Ø5.5 mm (R=2.75), seated against 45° cone at X=96.85, head extends to X=99.85 (4.15 mm above floor X=104)
    x_head_seat = X_CBORE_START - (R_M3_CBORE - 2.75)  # 96.85
    x_head_end = x_head_seat + 3.0  # 99.85
    x_shank_end = x_head_seat - 14.0  # 82.85 (passes cleanly through 84..87 captive nut)
    bolt_poly = np.array([
        [x_shank_end, -1.5], [x_head_seat, -1.5], [x_head_seat, -2.75],
        [x_head_end, -2.75], [x_head_end, 2.75], [x_head_seat, 2.75],
        [x_head_seat, 1.5], [x_shank_end, 1.5], [x_shank_end, -1.5],
    ])
    ax3.fill(bolt_poly[:, 0], bolt_poly[:, 1], color=gold_hex, alpha=0.22)
    ax3.plot(bolt_poly[:, 0], bolt_poly[:, 1], color=gold_hex, lw=1.4, ls="--", label="M3×14 SHCS (4.15 mm floor clearance)")

    # Captive M3 nut in X=84.3..86.7, Y=-2.75..2.75
    nut_poly = np.array([[84.3, -2.75], [86.7, -2.75], [86.7, 2.75], [84.3, 2.75], [84.3, -2.75]])
    ax3.fill(nut_poly[:, 0], nut_poly[:, 1], color=green_hex, alpha=0.28)
    ax3.plot(nut_poly[:, 0], nut_poly[:, 1], color=green_hex, lw=1.3, label="Captive M3 nut (X=84..87)")

    # Reference vertical guide lines
    ax3.axvline(X_CUFF_MOUTH, color=muted, ls=":", lw=1.0, alpha=0.7)
    ax3.axvline(X_TIBIA_TIP, color=muted, ls=":", lw=1.0, alpha=0.7)
    ax3.axvline(X_FLOOR_PAD, color=green_hex, ls="--", lw=1.3, alpha=0.85)

    # Clear, non-overlapping callouts
    ax3.annotate(
        "1.1 mm 45° lead-in\n+0.35 mm/side slip fit",
        xy=(80.4, 9.8), xytext=(63.5, 13.6),
        color=gold_hex, fontsize=8.4, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=gold_hex, lw=1.1),
    )
    ax3.annotate(
        "45° support-free\nceiling cone\n(X=95.8..97.5)",
        xy=(96.6, 2.6), xytext=(95.5, 13.3),
        color=tpu_hex, fontsize=8.1, fontweight="bold", ha="center",
        arrowprops=dict(arrowstyle="->", color=tpu_hex, lw=1.1),
    )
    ax3.annotate(
        "6.5 mm deep Ø6.8 counterbore\n(bolt head never touches floor)",
        xy=(100.5, -3.4), xytext=(87.0, -15.3),
        color=green_hex, fontsize=8.2, fontweight="bold", ha="center",
        arrowprops=dict(arrowstyle="->", color=green_hex, lw=1.1),
    )
    ax3.text(
        68.5, 0.0, "Truss\n(X ≤ 75)",
        color=tibia_hex, fontsize=8.3, fontweight="bold", ha="center", va="center",
    )

    ax3.set_xlim(62, 108.5)
    ax3.set_ylim(-18.2, 18.2)
    ax3.set_aspect("equal", adjustable="box")
    ax3.grid(True, color="#1e293b", lw=0.6)
    ax3.set_title("3. Longitudinal Cutaway (Z = 0) & Cuff Section", color=green_hex, fontsize=12, fontweight="bold", pad=10)
    ax3.set_xlabel("Tibia Axis X (mm)   [Cuff = 80, Tip = 94, Floor = 104]", color=muted, fontsize=9)
    ax3.set_ylabel("Width Y (mm)", color=muted, fontsize=9, labelpad=4)
    ax3.tick_params(colors=muted, labelsize=8)
    for spine in ax3.spines.values():
        spine.set_edgecolor("#334155")

    ax_in = ax3.inset_axes([0.02, 0.02, 0.27, 0.30], facecolor="#0b1220")
    tib_82 = _slice_polygons_plane_x(tibia_m, 82.0)
    boot_82 = _slice_polygons_plane_x(boot_tibia, 82.0)
    for lp in tib_82:
        ax_in.plot(lp[:, 0], lp[:, 1], color=tibia_hex, lw=1.4)
    for lp in boot_82:
        ax_in.plot(lp[:, 0], lp[:, 1], color=tpu_hex, lw=1.6)
    ax_in.set_xlim(-14.2, 14.2)
    ax_in.set_ylim(-14.2, 14.2)
    ax_in.set_aspect("equal", adjustable="box")
    ax_in.set_xticks([])
    ax_in.set_yticks([])
    ax_in.text(
        0.0, 12.6, "Cuff X=82 (+0.35 gap)",
        color=fg, fontsize=6.9, fontweight="bold", ha="center", va="top",
    )
    for sp in ax_in.spines.values():
        sp.set_edgecolor("#475569")
        sp.set_linewidth(1.0)

    handles, labels = ax3.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center", ncol=2, fontsize=8.4,
        facecolor="#0b1220", edgecolor="#334155", labelcolor=fg,
        bbox_to_anchor=(0.80, 0.008),
    )

    for p in output_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=160, facecolor=bg)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build standalone wrap-around 95A TPU foot boot prototype.")
    parser.add_argument(
        "--extra-preview",
        action="append",
        default=[],
        help="Additional path(s) to copy the preview PNG to.",
    )
    args = parser.parse_args()

    tibia_m, boot_tibia, boot_print, metrics = build_boot()

    # Strict self-checks before writing STL
    assert metrics["watertight"], "Exported TPU boot mesh is NOT watertight!"
    assert metrics["volume_mm3"] > 0.0, "Volume must be positive!"
    assert metrics["max_slide_interference_mm3"] == 0.0, (
        f"Slide-on interference detected: {metrics['max_slide_interference_mm3']} mm^3"
    )
    z_min = metrics["bbox_print"][2]
    z_max = metrics["bbox_print"][5]
    assert abs(z_min - 0.0) < 1e-4, f"Expected Z_min == 0.0, got {z_min}"
    assert abs(z_max - 24.0) < 1e-4, f"Expected Z_max == 24.0, got {z_max}"
    assert metrics["faces_overhang_gt_45_5"] == 0, (
        f"Found {metrics['faces_overhang_gt_45_5']} faces with overhang > 45.5 deg "
        f"(max={metrics['max_overhang_deg']:.2f} deg)"
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    boot_print_tm = manifold_to_trimesh(boot_print)
    boot_print_tm.export(OUT_STL, file_type="stl")  # binary STL

    preview_paths = [OUT_PNG] + [Path(p) for p in args.extra_preview]
    render_preview(tibia_m, boot_tibia, boot_print, metrics, preview_paths)

    bp = metrics["bbox_print"]
    bt = metrics["bbox_tibia"]
    print("=== Standalone 95A TPU Foot Boot Prototype Built Successfully ===")
    print(f"STL Output:             {OUT_STL} ({OUT_STL.stat().st_size:,} bytes, binary STL)")
    print(f"Preview Outputs:        {', '.join(str(p) for p in preview_paths)}")
    print(f"Watertight / Euler:     {metrics['watertight']} / {metrics['euler_number']} "
          f"({metrics['num_vertices']:,} verts, {metrics['num_faces']:,} tris)")
    print(f"Volume:                 {metrics['volume_mm3']:.2f} mm^3 ({metrics['volume_cm3']:.4f} cm^3)")
    print(f"Est. Mass (@0.95g/cm3): {metrics['mass_g_095']:.3f} g")
    print(f"Upright Print BBox:     X=[{bp[0]:.3f}, {bp[3]:.3f}], Y=[{bp[1]:.3f}, {bp[4]:.3f}], Z=[{bp[2]:.3f}, {bp[5]:.3f}] mm")
    print(f"Tibia Frame BBox:       X=[{bt[0]:.3f}, {bt[3]:.3f}], Y=[{bt[1]:.3f}, {bt[4]:.3f}], Z=[{bt[2]:.3f}, {bt[5]:.3f}] mm")
    print(f"Transform Tibia->Print: Ry(+90 deg) then T(0, 0, +104.0)  [(x_p,y_p,z_p) = (z_t, y_t, 104 - x_t)]")
    print(f"Transform Print->Tibia: T(0, 0, -104.0) then Ry(-90 deg)  [(x_t,y_t,z_t) = (104 - z_p, y_p, x_p)]")
    print(f"Slide-On Sweep (0..20): {metrics['max_slide_interference_mm3']:.6f} mm^3 (41 steps)")
    print(f"Max Overhang (Z>0.05):  {metrics['max_overhang_deg']:.2f} deg (faces >45.5 deg: {metrics['faces_overhang_gt_45_5']})")
    print(f"Min Cuff Wall (X=82):   {metrics['min_cuff_wall_x82_mm']:.3f} mm")
    print(f"Min Radial Gap:         {metrics['min_radial_gap_mm']:.3f} mm")


if __name__ == "__main__":
    main()
