# Optional Extras

## 95A TPU Slip-On Foot Boot (`tpu_foot_boot_test_x1.stl`)

An optional wrap-around **95A TPU** foot boot that slips over the distal tip of the standard `dist/stl/tibia_link_x6.stl` (6x needed for a full hexapod, ~4.7 g each) to improve traction and damp impact on smooth indoor floors.

- **Files:**
  - `tpu_foot_boot_test_x1.stl` — watertight binary STL ready to slice (print 1x to test fit, or 6x for a full set)
  - `tpu_foot_boot_preview.png` — 3-panel geometry, fit, and longitudinal cutaway verification render
- **Print orientation:** Place the **flat traction pad down on the build plate** (`Z = 0.0 mm`, open cuff facing up at `Z = 24.0 mm`). The mesh is already exported in this upright orientation and is **100% support-free** (all overhangs <= 45 deg, including the recessed M3 counterbore ceiling cone).
- **Recommended settings:** 95A TPU, 0.2 mm layers, 3–4 perimeters, ~20% gyroid infill, no supports.
- **Mounting:** Slides onto the existing tibia tip (+0.35 mm radial slip-fit clearance with a 45 deg lead-in bevel) and retains with an optional axial **M3x14 SHCS** into the tibia's captive M3 hex nut (recessed counterbore keeps the screw head well clear of the floor).

### Regenerating

Regenerate both the STL and preview image from `dist/stl/tibia_link_x6.stl` with:

```bash
uv run python extras/build_tpu_foot_prototype.py
```
