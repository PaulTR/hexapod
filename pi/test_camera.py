#!/usr/bin/env python3
"""Quick USB UVC camera snapshot & focus-check utility for the Raspberry Pi 5.

Captures a single 720p JPEG frame from ``/dev/hexapod_cam`` (or ``/dev/video0``),
saves it locally, and prints a ready-to-copy ``scp`` command to pull and view it
on your laptop to verify lens focus and framing.

Zero heavy Python dependencies required — automatically uses whichever lightweight
capture backend is installed on the Pi:
  1. ``fswebcam``  (fastest & cleanest for UVC webcams)
  2. ``ffmpeg``    (widely pre-installed on Raspberry Pi OS)
  3. ``v4l2-ctl``  (direct V4L2 MJPEG frame grab via ``v4l-utils``)
  4. ``cv2``       (OpenCV fallback if present)

Usage:
    python3 test_camera.py                       # Capture 1280x720 -> camera_test.jpg
    python3 test_camera.py --out focus_check.jpg # Custom output path
    python3 test_camera.py --device /dev/video0  # Explicit V4L2 device
    python3 test_camera.py --list                # List detected V4L2 camera devices
"""

from __future__ import annotations

import argparse
import getpass
import glob
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple


def auto_detect_camera() -> str:
    """Return ``/dev/hexapod_cam`` if udev symlink exists, else first ``/dev/video*`` node."""
    if Path("/dev/hexapod_cam").exists():
        return "/dev/hexapod_cam"
    by_id = sorted(glob.glob("/dev/v4l/by-id/*video-index0*"))
    if by_id:
        return by_id[0]
    videos = sorted(
        glob.glob("/dev/video*"),
        key=lambda p: int(Path(p).name.replace("video", ""))
        if Path(p).name.replace("video", "").isdigit()
        else 999,
    )
    if videos:
        return videos[0]
    return "/dev/video0"


def list_camera_devices() -> List[str]:
    """List detected V4L2 camera symlinks and device nodes."""
    found: List[str] = []
    for pattern in ("/dev/hexapod_cam", "/dev/v4l/by-id/*", "/dev/video*"):
        for p in sorted(glob.glob(pattern)):
            if p not in found:
                found.append(p)
    return found


def build_capture_command(
    backend: str,
    device: str,
    output_path: Path,
    *,
    width: int = 1280,
    height: int = 720,
    warmup_frames: int = 10,
) -> List[str]:
    """Build the subprocess command for a given capture backend."""
    out_str = str(output_path)
    w, h = int(width), int(height)
    skip = max(0, int(warmup_frames))

    if backend == "fswebcam":
        return [
            "fswebcam",
            "-d",
            device,
            "-r",
            f"{w}x{h}",
            "--jpeg",
            "92",
            "--no-banner",
            "-S",
            str(skip),
            out_str,
        ]
    if backend == "ffmpeg":
        # Grab after warmup_frames so auto-exposure & white-balance settle
        return [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "video4linux2",
            "-input_format",
            "mjpeg",
            "-video_size",
            f"{w}x{h}",
            "-i",
            device,
            "-vf",
            f"select=gte(n\\,{skip})",
            "-frames:v",
            "1",
            "-q:v",
            "2",
            out_str,
        ]
    if backend == "v4l2-ctl":
        return [
            "v4l2-ctl",
            "-d",
            device,
            f"--set-fmt-video=width={w},height={h},pixelformat=MJPG",
            "--stream-mmap",
            f"--stream-skip={skip}",
            "--stream-count=1",
            f"--stream-to={out_str}",
        ]
    raise ValueError(f"Unknown CLI capture backend: {backend}")


def capture_snapshot(
    device: str,
    output_path: Path,
    *,
    width: int = 1280,
    height: int = 720,
    warmup_frames: int = 10,
    preferred_backend: Optional[str] = None,
) -> Tuple[str, Path]:
    """Capture a single JPEG snapshot using the first available backend.

    Returns ``(backend_name, resolved_output_path)``.
    """
    out = output_path.expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    cli_order = ["fswebcam", "ffmpeg", "v4l2-ctl"]
    if preferred_backend:
        if preferred_backend in cli_order:
            cli_order = [preferred_backend]
        elif preferred_backend == "cv2":
            cli_order = []
        else:
            raise ValueError(f"Unsupported backend '{preferred_backend}'")

    errors: List[str] = []
    for name in cli_order:
        if shutil.which(name) is None:
            continue
        cmd = build_capture_command(
            name,
            device,
            out,
            width=width,
            height=height,
            warmup_frames=warmup_frames,
        )
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=False)
        if res.returncode == 0 and out.exists() and out.stat().st_size > 1000:
            return name, out
        # For ffmpeg, retry once without forcing mjpeg (in case camera only outputs yuyv422)
        if name == "ffmpeg":
            cmd_yuyv = [c for i, c in enumerate(cmd) if c != "-input_format" and (i == 0 or cmd[i - 1] != "-input_format")]
            res2 = subprocess.run(cmd_yuyv, capture_output=True, text=True, timeout=20, check=False)
            if res2.returncode == 0 and out.exists() and out.stat().st_size > 1000:
                return "ffmpeg", out
            errors.append(f"ffmpeg: {(res2.stderr or res.stderr).strip()}")
        else:
            errors.append(f"{name}: {(res.stderr or res.stdout).strip()}")

    # Fallback: OpenCV (cv2) if installed
    if preferred_backend in (None, "cv2"):
        try:
            import cv2  # type: ignore

            cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
            if not cap.isOpened():
                cap = cv2.VideoCapture(device)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
                frame = None
                for _ in range(max(1, int(warmup_frames) + 1)):
                    ok, img = cap.read()
                    if ok and img is not None:
                        frame = img
                cap.release()
                if frame is not None and cv2.imwrite(str(out), frame):
                    return "cv2", out
                errors.append("cv2: failed to read/write frame")
            else:
                errors.append(f"cv2: could not open {device}")
        except ImportError:
            pass

    hint = (
        "No working camera capture tool found. Install fswebcam on your Pi with:\n"
        "  sudo apt-get update && sudo apt-get install -y fswebcam v4l-utils"
    )
    if errors:
        raise RuntimeError(f"Camera capture failed on {device}:\n  " + "\n  ".join(errors) + "\n\n" + hint)
    raise RuntimeError(hint)


def format_scp_command(
    remote_path: Path,
    *,
    user: Optional[str] = None,
    host: Optional[str] = None,
    local_dest: str = "~/Desktop/",
) -> str:
    """Format a ready-to-paste macOS/Linux scp + preview command for the saved image."""
    u = user or getpass.getuser()
    h = host or socket.gethostname()
    if "." not in h:
        h = f"{h}.local"
    dest_file = f"{local_dest.rstrip('/')}/{remote_path.name}"
    return f"scp {u}@{h}:{remote_path} {local_dest} && open {dest_file}"


def build_arg_parser() -> argparse.ArgumentParser:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        prog="test_camera.py",
        description="Capture a 720p focus-check snapshot from the Hexapod USB UVC camera.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="V4L2 camera device (default: /dev/hexapod_cam if present, else first /dev/video*)",
    )
    parser.add_argument(
        "--out",
        default=str(script_dir / "camera_test.jpg"),
        help="Output JPEG path (default: <script_dir>/camera_test.jpg)",
    )
    parser.add_argument("--width", type=int, default=1280, help="Capture width in pixels (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Capture height in pixels (default: 720)")
    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="Frames to skip before saving so auto-exposure settles (default: 10)",
    )
    parser.add_argument(
        "--backend",
        choices=("fswebcam", "ffmpeg", "v4l2-ctl", "cv2"),
        default=None,
        help="Force a specific capture backend (default: auto-detect)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List detected /dev/video* and /dev/v4l/by-id/* camera devices and exit",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved device, output path, and scp command without touching hardware",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.list:
        devs = list_camera_devices()
        if not devs:
            print("No V4L2 camera devices found under /dev/video* or /dev/v4l/by-id/.")
            return 1
        print("Detected V4L2 camera devices:")
        for d in devs:
            target = f" -> {os.path.realpath(d)}" if os.path.islink(d) else ""
            print(f"  {d}{target}")
        return 0

    device = args.device if args.device is not None else auto_detect_camera()
    out_path = Path(args.out).expanduser().resolve()

    if args.dry_run:
        print(f"[DRY-RUN] Device : {device} ({args.width}x{args.height}, warmup={args.warmup})")
        print(f"[DRY-RUN] Output : {out_path}")
        print("\nRun this on your Mac/laptop to copy and open the snapshot:")
        print(f"  {format_scp_command(out_path)}")
        return 0

    try:
        backend, saved = capture_snapshot(
            device=device,
            output_path=out_path,
            width=args.width,
            height=args.height,
            warmup_frames=args.warmup,
            preferred_backend=args.backend,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    size_kb = saved.stat().st_size / 1024.0
    print(f"Captured {args.width}x{args.height} snapshot via {backend} from {device}")
    print(f"Saved : {saved} ({size_kb:.1f} KB)")
    print("")
    print("Run this on your Mac to pull & inspect focus:")
    print(f"  {format_scp_command(saved)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
