"""CLI entry point for `hexapod-build`: regenerates STLs, parts manifest, and MJCF model."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.table import Table

from hexapod.cad_generator import generate_all_cad
from hexapod.spec import PROJECT_NAME


def find_project_root() -> Path:
    """Resolve repository root containing pyproject.toml."""
    here = Path(__file__).resolve().parent.parent
    if (here / "pyproject.toml").exists():
        return here
    return Path.cwd()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hexapod-build",
        description="Generate watertight printable STLs, hardware reference meshes, parts manifest, and MuJoCo MJCF.",
    )
    parser.add_argument(
        "--skip-mjcf",
        action="store_true",
        help="Only generate CAD STLs and parts_manifest.json without rebuilding models/hexapod.xml.",
    )
    args = parser.parse_args(argv)

    console = Console()
    root = find_project_root()
    console.print(f"[bold cyan]Building {PROJECT_NAME} (18-DOF STS3215) CAD[/bold cyan] in {root}")

    manifest = generate_all_cad(root)

    table = Table(title="Printable STL Parts (All <= 175 mm XY, Watertight)")
    table.add_column("STL File", style="cyan")
    table.add_column("Qty", justify="right")
    table.add_column("BBox (mm)", justify="right")
    table.add_column("Vol (cm³)", justify="right")
    table.add_column("Unit (g)", justify="right")
    table.add_column("Total (g)", justify="right")
    table.add_column("Watertight", justify="center")

    for meta in manifest["printable_parts"].values():
        ex = meta["extents_mm"]
        table.add_row(
            meta["filename"],
            str(meta["qty"]),
            f"{ex[0]:.1f}×{ex[1]:.1f}×{ex[2]:.1f}",
            f"{meta['volume_cm3']:.2f}",
            f"{meta['mass_g']:.1f}",
            f"{meta['total_mass_g']:.1f}",
            "[green]YES[/green]" if meta["watertight"] else "[red]NO[/red]",
        )
    console.print(table)

    mb = manifest["mass_budget"]
    clr = manifest["clearances_mm"]
    console.print(
        f"[bold green]CAD Complete![/bold green] "
        f"Printed: [bold]{mb['printed_parts_g']:.1f} g[/bold] ({mb['printed_pieces_count']} pcs) | "
        f"Total Robot: [bold]{mb['total_robot_mass_kg']:.3f} kg[/bold] | "
        f"CoM: [bold]{mb['assembled_com_mm']} mm[/bold]"
    )
    console.print(
        f"Clearances: coxa-coxa={clr['min_coxa_servo_gap_mm']}mm, "
        f"battery-coxa={clr['min_battery_to_coxa_gap_mm']}mm, "
        f"top-electronics={clr['min_top_deck_electronics_gap_mm']}mm, "
        f"standoffs={clr['min_standoff_gap_mm']}mm"
    )

    if not args.skip_mjcf:
        try:
            from hexapod.mjcf_builder import build_mjcf  # type: ignore[import-not-found]
        except ImportError:
            console.print("[dim]mjcf_builder not yet installed; skipping models/hexapod.xml generation.[/dim]")
        else:
            xml_path = build_mjcf(root)
            console.print(f"[bold green]MJCF Built:[/bold green] {xml_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
