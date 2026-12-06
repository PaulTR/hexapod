"""Local HTTP server for the STS3215 18-DOF Hexapod Interactive 3D Assembly Guide.

Serves the repository root cleanly (including ``assembly_guide/``,
``dist/stl/``, ``dist/hardware_stl/``, and ``dist/parts_manifest.json``) with
accurate MIME types and automatic redirection from ``/``, ``/index.html``,
and ``/assembly_guide`` to ``/assembly_guide/``.

Note: The guide also works 100% natively without any server by double-clicking
``assembly_guide/index.html`` on ``file://``.

Usage:
    uv run hexapod-guide
    uv run hexapod-guide --port 8765 --no-open
"""

from __future__ import annotations

import argparse
import functools
import mimetypes
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765


def default_root_dir() -> Path:
    """Return the repository root directory containing ``assembly_guide/`` and ``dist/``."""
    return Path(__file__).resolve().parent.parent


def default_dist_dir() -> Path:
    """Return the workspace ``dist/`` directory (kept for backwards compatibility)."""
    return default_root_dir() / "dist"


class HexapodGuideHandler(SimpleHTTPRequestHandler):
    """HTTP request handler serving the repository root with clean STL/JS MIME types."""

    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".html": "text/html; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".stl": "application/octet-stream",
        ".svg": "image/svg+xml",
        ".png": "image/png",
        ".mp4": "video/mp4",
    }

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-cache, must-revalidate")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def _maybe_redirect(self) -> bool:
        path = self.path.split("?", 1)[0]
        if path in ("/", "", "/index.html"):
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/assembly_guide/")
            self.end_headers()
            return True
        if path == "/assembly_guide":
            self.send_response(HTTPStatus.MOVED_PERMANENTLY)
            self.send_header("Location", "/assembly_guide/")
            self.end_headers()
            return True
        return False

    def do_GET(self) -> None:  # noqa: N802
        if self._maybe_redirect():
            return
        super().do_GET()

    def do_HEAD(self) -> None:  # noqa: N802
        if self._maybe_redirect():
            return
        super().do_HEAD()

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        if getattr(self.server, "quiet", False):
            return
        super().log_message(format, *args)


def create_server(
    dist_dir: Optional[Path] = None,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    quiet: bool = False,
    root_dir: Optional[Path] = None,
) -> ThreadingHTTPServer:
    """Create a configured ``ThreadingHTTPServer`` serving the repo root (or override dir).

    Backwards-compatible with legacy ``create_server(dist_dir=...)`` callers: if ``dist_dir``
    is passed and ``assembly_guide/`` resides in ``dist_dir.parent`` rather than inside
    ``dist_dir``, the server serves ``dist_dir.parent`` so ``/assembly_guide/`` and
    ``/dist/...`` both resolve cleanly.
    """
    if root_dir is not None:
        root = root_dir.resolve()
    elif dist_dir is not None:
        candidate = dist_dir.resolve()
        if not candidate.exists():
            raise FileNotFoundError(
                f"Distribution directory not found: {candidate}. Run `uv run hexapod-build` first."
            )
        if not (candidate / "assembly_guide").is_dir() and (candidate.parent / "assembly_guide").is_dir():
            root = candidate.parent
        else:
            root = candidate
    else:
        root = default_root_dir().resolve()

    if not root.exists():
        raise FileNotFoundError(
            f"Guide root directory not found: {root}. Run `uv run hexapod-build` first."
        )

    mimetypes.add_type("application/javascript", ".js")
    mimetypes.add_type("application/octet-stream", ".stl")

    handler_cls = functools.partial(HexapodGuideHandler, directory=str(root))
    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer((host, port), handler_cls)
    server.quiet = quiet  # type: ignore[attr-defined]
    server.root_dir = root  # type: ignore[attr-defined]
    return server


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="hexapod-guide",
        description="Serve the interactive 3D step-by-step assembly guide for the 18-DOF STS3215 hexapod.",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"Bind address (default: {DEFAULT_HOST})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"TCP port to listen on (default: {DEFAULT_PORT}, use 0 for ephemeral)",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Do not automatically open the guide in a web browser",
    )
    parser.add_argument(
        "--root-dir",
        type=Path,
        default=None,
        help="Override path to repository root directory containing assembly_guide/ and dist/",
    )
    parser.add_argument(
        "--dist-dir",
        type=Path,
        default=None,
        help="Legacy override path to dist/ directory (backwards-compatible)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-request HTTP access logs",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    try:
        server = create_server(
            dist_dir=args.dist_dir,
            root_dir=args.root_dir,
            host=args.host,
            port=args.port,
            quiet=args.quiet,
        )
    except (FileNotFoundError, OSError) as exc:
        print(f"[hexapod-guide] Error: {exc}", file=sys.stderr)
        return 1

    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}/assembly_guide/"
    served_dir = getattr(server, "root_dir", default_root_dir())
    print(f"[hexapod-guide] Serving {served_dir}")
    print(f"[hexapod-guide] Open in browser: {url}")
    print("[hexapod-guide] Press Ctrl+C to stop.")

    if not args.no_open:
        threading.Timer(0.35, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[hexapod-guide] Shutting down.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
