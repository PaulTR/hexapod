"""CLI entry point for `crab-build`: regenerates 24-DOF Crab STLs, parts manifest, CSG audit, and MJCF."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.table import Table

from crab_bot.cad_generator import generate_all_cad
from crab_bot.spec import NUM_SERVOS, PRINT, PROJECT_NAME


def find_project_root() -> Path:
    """Resolve repository root containing pyproject.toml."""
    here = Path(__file__).resolve().parent.parent
    if (here / "pyproject.toml").exists():
        return here
    return Path.cwd()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="crab-build",
        description="Generate 24-DOF Crab watertight printable STLs, hardware meshes, parts manifest, CSG audit, and MuJoCo MJCF.",
    )
    parser.add_argument(
        "--skip-mjcf",
        action="store_true",
        help="Only generate CAD STLs and parts_manifest.json without rebuilding models/crab.xml.",
    )
    parser.add_argument(
        "--skip-audit",
        action="store_true",
        help="Skip the full manifold3d CSG collision & zero-drift audit after export.",
    )
    args = parser.parse_args(argv)

    console = Console()
    root = find_project_root()
    console.print(f"[bold cyan]Building {PROJECT_NAME} ({NUM_SERVOS}-DOF STS3215) CAD[/bold cyan] in {root}")

    manifest = generate_all_cad(root, run_audit=not args.skip_audit)

    table = Table(title=f"Printable STL Parts (All <= {PRINT.bed_max_xy_mm:.0f} mm XY, Watertight)")
    table.add_column("STL File", style="cyan")
    table.add_column("Total", justify="right")
    table.add_column("New", justify="right", style="yellow")
    table.add_column("Reuse", justify="right", style="green")
    table.add_column("BBox (mm)", justify="right")
    table.add_column("Vol (cm³)", justify="right")
    table.add_column("Unit (g)", justify="right")
    table.add_column("Watertight", justify="center")

    for meta in manifest["printable_parts"].values():
        ex = meta["extents_mm"]
        table.add_row(
            meta["filename"],
            str(meta["qty"]),
            str(meta["new_qty"]),
            str(meta["reused_qty"]),
            f"{ex[0]:.1f}×{ex[1]:.1f}×{ex[2]:.1f}",
            f"{meta['volume_cm3']:.2f}",
            f"{meta['mass_g']:.1f}",
            "[green]YES[/green]" if meta["watertight"] else "[red]NO[/red]",
        )
    console.print(table)

    mb = manifest["mass_budget"]
    clr = manifest["clearances_mm"]
    audit = manifest.get("csg_audit", {})
    console.print(
        f"[bold green]CAD Complete![/bold green] "
        f"Printed: [bold]{mb['printed_parts_g']:.1f} g[/bold] "
        f"({mb['printed_pieces_count']} total: {mb['new_print_pieces_count']} new + {mb['reused_pieces_count']} reused) | "
        f"Total Robot: [bold]{mb['total_robot_mass_kg']:.3f} kg[/bold] | "
        f"CoM: [bold]{mb['assembled_com_mm']} mm[/bold]"
    )
    console.print(
        f"Clearances: coxa-coxa={clr['min_coxa_servo_gap_mm']}mm, "
        f"battery-coxa={clr['min_battery_to_coxa_gap_mm']}mm, "
        f"top-electronics={clr['min_top_deck_electronics_gap_mm']}mm, "
        f"standoffs={clr['min_standoff_gap_mm']}mm"
    )
    if audit.get("passed"):
        console.print(
            f"[bold green]CSG Audit PASSED:[/bold green] "
            f"max_collision={audit['max_collision_mm3']:.6f} mm³, "
            f"min_flange_backing={audit['min_structural_flange_backing_pct']:.1f}%, "
            f"WAGO_catch={audit['wago_catch_per_side_mm']:.2f} mm/side"
        )

    if not args.skip_mjcf:
        try:
            from crab_bot.mjcf_builder import build_mjcf  # type: ignore[import-not-found]
        except ImportError:
            console.print("[dim]mjcf_builder not yet installed; skipping models/crab.xml generation.[/dim]")
        else:
            xml_path = build_mjcf(root)
            console.print(f"[bold green]MJCF Built:[/bold green] {xml_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
