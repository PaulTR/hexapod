"""Automated verification suite for the Interactive 3D Assembly Guide, HTTP server, and documentation."""

from __future__ import annotations

import json
import re
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from hexapod.guide_server import create_server

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "dist"
GUIDE_DIR = ROOT / "assembly_guide"
MANIFEST_PATH = DIST_DIR / "parts_manifest.json"
BOM_PATH = ROOT / "BOM_AND_PRINT_GUIDE.md"
README_PATH = ROOT / "README.md"

EXPECTED_PRINTABLE_STLS = (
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


@pytest.fixture(scope="module")
def guide_server_url() -> str:
    server = create_server(host="127.0.0.1", port=0, quiet=True)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


def _http_get(url: str) -> tuple[int, bytes, dict]:
    with urllib.request.urlopen(url, timeout=5.0) as resp:
        return resp.status, resp.read(), dict(resp.headers.items())


def test_guide_server_core_assets(guide_server_url: str) -> None:
    # Root and convenience redirects should land cleanly on /assembly_guide/
    for redirect_path in ("/", "/index.html", "/assembly_guide"):
        status, body, _ = _http_get(f"{guide_server_url}{redirect_path}")
        assert status == 200, f"GET {redirect_path} returned HTTP {status}"
        assert b"STS3215 18-DOF Hexapod" in body

    for path in (
        "/assembly_guide/",
        "/assembly_guide/app.js",
        "/assembly_guide/bundle_data.js",
        "/assembly_guide/styles.css",
        "/dist/parts_manifest.json",
        "/dist/hardware_stl/rpi5.stl",
    ):
        status, payload, _ = _http_get(f"{guide_server_url}{path}")
        assert status == 200, f"GET {path} returned HTTP {status}"
        assert len(payload) > 100, f"GET {path} returned unexpectedly tiny payload ({len(payload)} bytes)"

    # Ensure stale rpi3b.stl is not served
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _http_get(f"{guide_server_url}/dist/hardware_stl/rpi3b.stl")
    assert exc_info.value.code == 404

    # Backwards compatibility: passing dist_dir=DIST_DIR still serves /assembly_guide/ and /dist/
    compat_server = create_server(dist_dir=DIST_DIR, host="127.0.0.1", port=0, quiet=True)
    compat_port = compat_server.server_address[1]
    compat_thread = threading.Thread(target=compat_server.serve_forever, daemon=True)
    compat_thread.start()
    try:
        status, body, _ = _http_get(f"http://127.0.0.1:{compat_port}/")
        assert status == 200
        assert b"STS3215 18-DOF Hexapod" in body
        status, payload, _ = _http_get(f"http://127.0.0.1:{compat_port}/dist/parts_manifest.json")
        assert status == 200 and len(payload) > 100
    finally:
        compat_server.shutdown()
        compat_server.server_close()
        compat_thread.join(timeout=3.0)


def test_guide_server_serves_every_manifest_stl(guide_server_url: str) -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    mesh_paths = set()
    for part in manifest["printable_parts"].values():
        mesh_paths.add(part["mesh_path"])
    for part in manifest["hardware_parts"].values():
        mesh_paths.add(part["mesh_path"])
    for inst in manifest["assembly_instances"]:
        mesh_paths.add(inst["mesh_path"])

    assert len(mesh_paths) >= 16, f"Expected >= 16 unique STL assets, found {len(mesh_paths)}"
    assert "hardware_stl/rpi5.stl" in mesh_paths, "Manifest missing hardware_stl/rpi5.stl"

    for rel_path in sorted(mesh_paths):
        url = f"{guide_server_url}/dist/{rel_path.lstrip('/')}"
        status, payload, _ = _http_get(url)
        assert status == 200, f"STL URL failed: {url} (HTTP {status})"
        assert len(payload) > 84, f"STL payload empty/truncated: {url} ({len(payload)} bytes)"


def test_guide_app_js_syntax() -> None:
    app_js = GUIDE_DIR / "app.js"
    assert app_js.exists()
    result = subprocess.run(
        ["node", "--check", str(app_js)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"node --check failed:\nstdout={result.stdout}\nstderr={result.stderr}"


def test_guide_standalone_file_protocol_bundle() -> None:
    """Verify zero-server file:// assembly guide bundle, classic scripts, and exact STL decoding."""
    assert not (DIST_DIR / "assembly_guide").exists(), "Legacy dist/assembly_guide/ should be removed"
    assert not (ROOT / "assembly_guide.html").exists(), "Redundant root assembly_guide.html should be removed"

    index_html = (GUIDE_DIR / "index.html").read_text(encoding="utf-8")
    assert '<script src="bundle_data.js"></script>' in index_html
    assert '<script src="app.js"></script>' in index_html
    assert '<script type="module" src="app.js">' not in index_html
    assert '<strong id="stat-mass">2.16 kg</strong>' in index_html

    app_js = GUIDE_DIR / "app.js"
    bundle_js = GUIDE_DIR / "bundle_data.js"
    assert app_js.exists() and bundle_js.exists()

    js_text = app_js.read_text(encoding="utf-8")
    assert "../dist/parts_manifest.json" in js_text
    assert "window.HEXAPOD_MANIFEST" in js_text
    assert "window.HEXAPOD_STLS" in js_text
    assert "base64ToArrayBuffer" in js_text
    assert "https://esm.sh/three@0.169.0" in js_text
    assert "5264-3P" in js_text and "JST-SM" in js_text
    assert "Blinkt!" in js_text and "LT" in js_text and "RT" in js_text

    # Syntax-check both app.js and bundle_data.js via Node
    for script_path in (app_js, bundle_js):
        res = subprocess.run(
            ["node", "--check", str(script_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"node --check failed for {script_path.name}:\n{res.stderr}"

    # Execute bundle_data.js in Node and verify every single STL decodes to its exact disk byte size
    node_probe = (
        "const fs = require('fs');\n"
        "const vm = require('vm');\n"
        "const code = fs.readFileSync(process.argv[1], 'utf8');\n"
        "const ctx = { window: {} };\n"
        "vm.runInNewContext(code, ctx);\n"
        "const manifest = ctx.window.HEXAPOD_MANIFEST;\n"
        "const stls = ctx.window.HEXAPOD_STLS;\n"
        "const sizes = {};\n"
        "for (const [k, b64] of Object.entries(stls)) {\n"
        "  sizes[k] = Buffer.from(b64, 'base64').length;\n"
        "}\n"
        "console.log(JSON.stringify({\n"
        "  steps: manifest.assembly_steps.length,\n"
        "  printable: Object.keys(manifest.printable_parts).length,\n"
        "  hardware: Object.keys(manifest.hardware_parts).length,\n"
        "  instances: manifest.assembly_instances.length,\n"
        "  sizes\n"
        "}));\n"
    )
    run_res = subprocess.run(
        ["node", "-e", node_probe, str(bundle_js)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_res.returncode == 0, f"Node execution of bundle_data.js failed:\n{run_res.stderr}"

    probe = json.loads(run_res.stdout)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert probe["steps"] == 12
    assert probe["printable"] == len(manifest["printable_parts"]) == 9
    assert probe["hardware"] == len(manifest["hardware_parts"]) == 8
    assert probe["instances"] == len(manifest["assembly_instances"])

    expected_paths = sorted(
        {p["mesh_path"] for p in manifest["printable_parts"].values()}
        | {p["mesh_path"] for p in manifest["hardware_parts"].values()}
        | {i["mesh_path"] for i in manifest["assembly_instances"]}
    )
    assert len(expected_paths) == 17
    assert sorted(probe["sizes"].keys()) == expected_paths

    for rel_path in expected_paths:
        disk_bytes = (DIST_DIR / rel_path).stat().st_size
        assert probe["sizes"][rel_path] == disk_bytes, (
            f"Decoded STL size mismatch for {rel_path}: bundle={probe['sizes'][rel_path]} vs disk={disk_bytes}"
        )


def test_guide_steps_pi5_usbc_safety_servo_ids_and_stls() -> None:
    html = (GUIDE_DIR / "index.html").read_text(encoding="utf-8")
    js = (GUIDE_DIR / "app.js").read_text(encoding="utf-8")
    bom = BOM_PATH.read_text(encoding="utf-8")
    readme = README_PATH.read_text(encoding="utf-8")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    # 1. All 12 assembly steps exist in manifest and STEP_DETAILS in app.js
    assert len(manifest["assembly_steps"]) == 12
    for step_num in range(1, 13):
        assert re.search(rf"\b{step_num}:\s*\{{", js), f"Step {step_num} missing from STEP_DETAILS in app.js"

    # 2. Hexapod branding + Raspberry Pi 5 straight USB-C power & mandatory OS config across HTML, JS, and BOM
    for text, label in ((html, "index.html"), (js, "app.js"), (bom, "BOM_AND_PRINT_GUIDE.md")):
        lower = text.lower()
        assert "hexapod" in lower, f"Missing Hexapod branding in {label}"
        assert "raspberry pi 5" in lower, f"Missing Raspberry Pi 5 reference in {label}"
        assert "usb-c" in lower and "straight" in lower, f"Missing straight USB-C power routing in {label}"
        assert "usb_max_current_enable=1" in text, f"Missing usb_max_current_enable=1 in {label}"
        assert "POWER_OFF_ON_HALT=1" in text, f"Missing POWER_OFF_ON_HALT=1 in {label}"

    assert "Hexapod" in readme and "Raspberry Pi 5" in readme

    # 3. All 18 servo IDs (1..18) represented in guide LEG_TABLE and BOM table
    for sid in range(1, 19):
        assert re.search(rf"\b{sid}\b", js), f"Servo ID {sid} missing from app.js"
        assert re.search(rf"\b{sid}\b", bom), f"Servo ID {sid} missing from BOM_AND_PRINT_GUIDE.md"
    assert "Port 1" in js and "Port 2" in js
    assert "Port 1" in bom and "Port 2" in bom

    # 4. All 10 printable STL filenames appear in BOM (with existing paths) and manifest; app.js builds download links
    assert 'download="${escapeHtml(p.filename)}"' in js
    for stl_name in EXPECTED_PRINTABLE_STLS:
        assert stl_name in bom, f"Printable STL {stl_name} missing from BOM_AND_PRINT_GUIDE.md"
        assert (DIST_DIR / "stl" / stl_name).exists(), f"Linked STL missing on disk: {stl_name}"

    # 5. README contains quickstart commands and RL HexapodEnv snippet
    for cmd in ("uv sync", "hexapod-build", "hexapod-sim", "hexapod-guide", "pytest", "HexapodEnv"):
        assert cmd in readme, f"README.md missing '{cmd}'"

    # 6. Asymmetric ST3215.dxf slide-in consistency: L_femur = 78 mm, 120 x M2 body screws (8x coxa + 6x femur/tibia), 144 x M3 horns
    assert "120&times; M2" in html and "144&times; M3" in html, "index.html missing 120x M2 / 144x M3 header badge"
    for text, label in ((js, "app.js"), (bom, "BOM_AND_PRINT_GUIDE.md"), (readme, "README.md")):
        assert "L_femur = 78 mm" in text, f"Missing 'L_femur = 78 mm' in {label}"
        assert "8 × M2" in text and "6 × M2" in text, f"Missing asymmetric '8 × M2' / '6 × M2' mount spec in {label}"
        assert re.search(r"120\s*[×x]\s*M2", text), f"Missing '120 × M2' total body screw reference in {label}"
        assert not re.search(r"144\s*[×x]\s*M2", text, re.IGNORECASE), (
            f"Stale '144 × M2' body screw reference found in {label}"
        )
        assert "M3×6" in text and "36.50 mm" in text, f"Missing M3×6 / 36.50 mm dual-horn reference in {label}"
        assert "144" in text and "M3" in text, f"Missing 144x M3 horn bolt reference in {label}"
        assert "L_femur = 72" not in text, f"Stale 'L_femur = 72' reference found in {label}"
        assert "eva foam" not in text.lower(), f"Stale EVA foam shim reference found in {label}"


def test_zero_stale_pi3b_or_gpio_5v_references() -> None:
    """Audit all active code, assembly guide, docs, manifest, and MJCF for zero stale Pi 3B / DuPont references."""
    forbidden_terms = (
        "pi 3b",
        "pi3b",
        "rpi3b",
        "model b",
        "micro-usb",
        "polyfuse",
        "dupont",
        "lebug",
        "lekiwi",
    )

    files_to_scan = sorted(
        list((ROOT / "hexapod").glob("*.py"))
        + list(GUIDE_DIR.glob("*.html"))
        + [p for p in GUIDE_DIR.glob("*.js") if p.name != "bundle_data.js"]
        + list(GUIDE_DIR.glob("*.css"))
        + [
            BOM_PATH,
            README_PATH,
            ROOT / "pyproject.toml",
            MANIFEST_PATH,
            ROOT / "models" / "hexapod.xml",
            DIST_DIR / "stl" / "PRINT_LIST.txt",
        ]
    )
    assert len(files_to_scan) >= 15, f"Unexpectedly few active files found to scan: {len(files_to_scan)}"

    hits: list[str] = []
    for path in files_to_scan:
        assert path.exists(), f"Expected active file missing: {path}"
        content_lower = path.read_text(encoding="utf-8").lower()
        for term in forbidden_terms:
            if term in content_lower:
                rel = path.relative_to(ROOT)
                hits.append(f"{rel}: found forbidden term '{term}'")

    assert not hits, "Stale Pi 3B / GPIO 5V references remain:\n" + "\n".join(hits)
