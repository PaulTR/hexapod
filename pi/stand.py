#!/usr/bin/env python3
"""Smooth read-current-then-stand utility for the 18-DOF STS3215 Hexapod.

Reads all 18 current magnetic encoder positions FIRST, prints a per-motor table
of current vs. target angles, writes the measured positions to ``Goal_Position``
BEFORE enabling torque (zero initial snap/jerk), then smoothly cubic-eases
(``3t^2 - 2t^3``) all 18 servos at 50 Hz to either:
  - ``--pose stand`` (default): neutral standing pose (coxa=0, femur=+20, tibia=-105 deg)
  - ``--pose cal``            : flat-bench calibration pose (coxa=0, femur=0, tibia=-90 deg)

Self-contained pure Python (only ``pyserial`` when talking to hardware) — runs
identically on Raspberry Pi 5 (``./stand.sh``) and macOS/Linux laptops.

Usage:
    python3 pi/stand.py                     # Smooth 3.0 s stand, hold until Enter/Ctrl+C
    python3 pi/stand.py --duration 5.0      # Extra-slow 5.0 s stand
    python3 pi/stand.py --pose cal          # Move smoothly to flat calibration pose
    python3 pi/stand.py --release           # Auto-disable torque after reaching target
    python3 pi/stand.py --dry-run --release # Bench-test without serial hardware
"""

from __future__ import annotations

import argparse
import glob
import math
import signal
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

if not __package__:
    _HERE = str(Path(__file__).resolve().parent)
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    from config import (
        DEFAULT_BAUDRATE,
        DEFAULT_RATE_HZ,
        DEFAULT_TORQUE_PCT,
        ENABLE_BLINKT_LEDS,
        JOINT_SIM_TO_REAL,
        KINEMATICS,
        SERVO_SLOTS,
    )
    from blinkt_status import BlinktStatusDisplay, resolve_leds_enabled
    from servo_bus import CalibrationMap, STS3215Bus, VirtualServoBus
else:
    from .config import (
        DEFAULT_BAUDRATE,
        DEFAULT_RATE_HZ,
        DEFAULT_TORQUE_PCT,
        ENABLE_BLINKT_LEDS,
        JOINT_SIM_TO_REAL,
        KINEMATICS,
        SERVO_SLOTS,
    )
    from .blinkt_status import BlinktStatusDisplay, resolve_leds_enabled
    from .servo_bus import CalibrationMap, STS3215Bus, VirtualServoBus

POSE_STAND = "stand"
POSE_CAL = "cal"
DEFAULT_STAND_DURATION_S = 3.0
DEFAULT_STAND_ACCELERATION = 30


def auto_detect_port() -> str:
    """Auto-detect the Waveshare Bus Servo Adapter port on Raspberry Pi 5 or macOS."""
    if Path("/dev/hexapod_servos").exists():
        return "/dev/hexapod_servos"
    for pattern in ("/dev/cu.usbmodem*", "/dev/tty.usbmodem*", "/dev/ttyACM*", "/dev/ttyUSB*"):
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[0]
    return "/dev/ttyACM0"


def pose_angles_rad(pose_name: str) -> List[float]:
    """Return the 18-DOF target joint angles (rad, LEG_CONFIGS order) for a named pose."""
    key = str(pose_name).strip().lower()
    if key == POSE_STAND:
        c, f, t = KINEMATICS.neutral_angles_rad
        return [c, f, t] * 6
    if key == POSE_CAL:
        return [JOINT_SIM_TO_REAL[slot.joint].cal_pose_rad for slot in SERVO_SLOTS]
    raise ValueError(f"Unknown pose '{pose_name}'; expected '{POSE_STAND}' or '{POSE_CAL}'")


def format_pose_table(
    calibration: CalibrationMap,
    start_ticks: Dict[int, int],
    target_ticks: Dict[int, int],
    target_q18: Sequence[float],
    missing_ids: Sequence[int],
) -> List[str]:
    """Format a clean per-motor table of measured vs. target angles and ticks."""
    missing_set = set(int(i) for i in missing_ids)
    start_q18 = calibration.ticks_to_angles_rad(start_ticks)
    lines: List[str] = [
        f"{'ID':>3}  {'Leg/Joint':<12}  {'Current deg (tick)':>20}  {'Target deg (tick)':>20}  {'Delta deg':>10}",
        "-" * 73,
    ]
    for slot in SERVO_SLOTS:
        sid = slot.servo_id
        tgt_deg = math.degrees(float(target_q18[slot.q_index]))
        tgt_tick = int(target_ticks[sid])
        tgt_col = f"{tgt_deg:+6.1f} deg ({tgt_tick:>4})"
        if sid in missing_set:
            cur_col = "MISSING     (----)"
            delta_col = "       ---"
        else:
            cur_deg = math.degrees(float(start_q18[slot.q_index]))
            cur_tick = int(start_ticks[sid])
            delta_deg = tgt_deg - cur_deg
            cur_col = f"{cur_deg:+6.1f} deg ({cur_tick:>4})"
            delta_col = f"{delta_deg:+7.1f} deg"
        lines.append(f"{sid:>3}  {slot.label:<12}  {cur_col:>20}  {tgt_col:>20}  {delta_col:>10}")
    lines.append("-" * 73)
    return lines


def move_smoothly_to_pose(
    bus,
    calibration: CalibrationMap,
    target_q18: Sequence[float],
    duration_s: float = DEFAULT_STAND_DURATION_S,
    rate_hz: float = DEFAULT_RATE_HZ,
    torque_pct: int = DEFAULT_TORQUE_PCT,
    acceleration: int = DEFAULT_STAND_ACCELERATION,
    sleep_fn: Callable[[float], None] = time.sleep,
    output_fn: Callable[[str], None] = print,
    status_leds: Optional[BlinktStatusDisplay] = None,
) -> Dict[str, object]:
    """Measure all 18 encoders first, pre-hold to avoid snap, and cubic-ease to ``target_q18``.

    Safety sequence:
      1. Read current magnetic encoder ticks for IDs 1..18 (with torque still OFF).
      2. Print per-motor current/target/delta table.
      3. Write measured ``start_ticks`` to ``Goal_Position`` BEFORE enabling torque.
      4. Apply RAM torque cap & gentle acceleration, then enable torque.
      5. Smoothly cubic-ease (``3t^2 - 2t^3``) at ``rate_hz`` over ``duration_s`` seconds.

    Returns:
        Dict with keys ``start_ticks``, ``target_ticks``, ``steps``, ``missing_ids``.
    """
    if len(target_q18) != 18:
        raise ValueError(f"Expected 18 target joint angles, got {len(target_q18)}")

    cal_ticks = calibration.calibration_pose_ticks()
    target_ticks = calibration.angles_rad_to_ticks(target_q18)

    # 1. Measure all 18 current encoder positions BEFORE engaging torque
    measured = bus.read_present_positions()
    start_ticks: Dict[int, int] = {}
    missing_ids: List[int] = []
    for slot in SERVO_SLOTS:
        sid = slot.servo_id
        raw_tick = measured.get(sid)
        if raw_tick is None:
            missing_ids.append(sid)
            start_ticks[sid] = int(cal_ticks[sid])
        else:
            start_ticks[sid] = max(0, min(4095, int(raw_tick)))

    # 2. Print clean per-motor summary table
    for line in format_pose_table(calibration, start_ticks, target_ticks, target_q18, missing_ids):
        output_fn(line)
    if missing_ids:
        output_fn(f"[WARN] {len(missing_ids)} servo(s) did not respond: {missing_ids}")

    # 3. CRITICAL SAFETY: Write measured starting positions BEFORE enabling torque!
    bus.sync_write_positions(start_ticks)
    bus.configure_runtime_limits(torque_pct=int(torque_pct), acceleration=int(acceleration))
    bus.set_torque_all(True)

    # 4. Smooth cubic ease (3t^2 - 2t^3) from start_ticks -> target_ticks
    duration = max(0.0, float(duration_s))
    hz = max(1.0, float(rate_hz))
    dt = 1.0 / hz
    steps = max(1, int(round(duration * hz))) if duration > 0.0 else 1

    output_fn(
        f"Moving smoothly to target pose over {duration:.2f} s "
        f"({steps} steps @ {hz:.0f} Hz, torque {int(torque_pct)}%, accel {int(acceleration)})..."
    )

    use_realtime_pacing = sleep_fn is time.sleep
    next_t = time.monotonic() if use_realtime_pacing else 0.0

    for step_idx in range(1, steps + 1):
        alpha = float(step_idx) / float(steps)
        smooth = alpha * alpha * (3.0 - 2.0 * alpha)
        interp: Dict[int, int] = {}
        for slot in SERVO_SLOTS:
            sid = slot.servo_id
            s0 = start_ticks[sid]
            s1 = target_ticks[sid]
            interp[sid] = max(0, min(4095, int(round((1.0 - smooth) * s0 + smooth * s1))))
        bus.sync_write_positions(interp)
        if status_leds is not None:
            status_leds.update_stand_progress(alpha, holding=False, fault=bool(missing_ids))

        if duration > 0.0:
            if use_realtime_pacing:
                next_t += dt
                sleep_s = next_t - time.monotonic()
                if sleep_s > 0.0:
                    sleep_fn(sleep_s)
                else:
                    next_t = time.monotonic()
            else:
                sleep_fn(dt)

    output_fn("Target pose reached.")
    if status_leds is not None:
        status_leds.update_stand_progress(1.0, holding=True, fault=bool(missing_ids))
    return {
        "start_ticks": start_ticks,
        "target_ticks": target_ticks,
        "steps": steps,
        "missing_ids": missing_ids,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        prog="stand.py",
        description="Read all 18 STS3215 encoders first, then smoothly stand up with zero initial snap.",
    )
    parser.add_argument(
        "--pose",
        choices=(POSE_STAND, POSE_CAL),
        default=POSE_STAND,
        help="Target pose: 'stand' (0, +20, -105 deg; default) or 'cal' (0, 0, -90 deg)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=DEFAULT_STAND_DURATION_S,
        help="Smooth interpolation duration in seconds (default: 3.0)",
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=DEFAULT_RATE_HZ,
        help="Interpolation control rate in Hz (default: 50.0)",
    )
    parser.add_argument(
        "--torque-pct",
        type=int,
        default=DEFAULT_TORQUE_PCT,
        help="RAM torque limit percentage (default: 60 for KBT 5A BMS safety)",
    )
    parser.add_argument(
        "--acceleration",
        type=int,
        default=DEFAULT_STAND_ACCELERATION,
        help="STS3215 servo acceleration register 0..254 (default: 30, extra gentle)",
    )
    parser.add_argument(
        "--port",
        default=None,
        help="Serial port (auto-detects /dev/hexapod_servos, /dev/cu.usbmodem*, /dev/tty.usbmodem*, else /dev/ttyACM0)",
    )
    parser.add_argument(
        "--baudrate",
        type=int,
        default=DEFAULT_BAUDRATE,
        help="Serial baud rate (default: 1000000)",
    )
    parser.add_argument(
        "--calibration",
        default=str(script_dir / "calibration.json"),
        help="Path to calibration.json (default: <script_dir>/calibration.json)",
    )
    parser.add_argument(
        "--release",
        action="store_true",
        help="Automatically disable torque after reaching target (default: hold until Enter or Ctrl+C)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use VirtualServoBus (no hardware serial port required)",
    )
    parser.add_argument(
        "--no-leds",
        action="store_true",
        help="Disable Pimoroni Blinkt! GPIO status LEDs",
    )
    return parser


def main(
    argv: Optional[Sequence[str]] = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    port = args.port if args.port is not None else auto_detect_port()
    calibration = CalibrationMap.from_file(args.calibration)
    target_q18 = pose_angles_rad(args.pose)

    bus = (
        VirtualServoBus(port="virtual://dry-run", baudrate=args.baudrate)
        if args.dry_run
        else STS3215Bus(port=port, baudrate=args.baudrate)
    )

    mode_tag = "DRY-RUN (Virtual Bus)" if args.dry_run else f"HARDWARE ({port})"
    cal_tag = (
        f"Loaded {calibration.source_path}"
        if calibration.loaded_from_file
        else "DEFAULT 2048 (calibration.json not found)"
    )
    output_fn("=========================================================================")
    output_fn("  18-DOF STS3215 Hexapod — Smooth Stand Utility")
    output_fn("=========================================================================")
    output_fn(f"  Bus         : {mode_tag}")
    output_fn(f"  Pose        : {args.pose}")
    output_fn(f"  Calibration : {cal_tag}")
    for w in calibration.warnings:
        output_fn(f"  WARNING     : {w}")
    output_fn("=========================================================================")

    def _raise_keyboard_interrupt(signum, frame) -> None:
        raise KeyboardInterrupt()

    prev_sigterm = signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    prev_sighup = (
        signal.signal(signal.SIGHUP, _raise_keyboard_interrupt)
        if hasattr(signal, "SIGHUP")
        else None
    )

    leds_enabled = resolve_leds_enabled(
        default_enabled=ENABLE_BLINKT_LEDS,
        no_leds_flag=args.no_leds,
        dry_run=args.dry_run,
    )

    with BlinktStatusDisplay(enabled=leds_enabled) as status_leds, bus:
        if status_leds.active:
            output_fn(f"  Status LEDs : Pimoroni Blinkt! ({status_leds.backend_name}, BCM23/24)")
        try:
            move_smoothly_to_pose(
                bus=bus,
                calibration=calibration,
                target_q18=target_q18,
                duration_s=args.duration,
                rate_hz=args.rate,
                torque_pct=args.torque_pct,
                acceleration=args.acceleration,
                output_fn=output_fn,
                status_leds=status_leds,
            )
            if not args.release:
                try:
                    input_fn("\nHolding pose — press Enter (or Ctrl+C) to disable torque and exit... ")
                except (KeyboardInterrupt, EOFError):
                    pass
        except KeyboardInterrupt:
            output_fn("\nInterrupted — releasing torque safely...")
        finally:
            prev_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            if hasattr(signal, "SIGHUP"):
                signal.signal(signal.SIGHUP, signal.SIG_IGN)
            try:
                bus.set_torque_all(False)
            finally:
                signal.signal(signal.SIGINT, prev_sigint)
                signal.signal(signal.SIGTERM, prev_sigterm)
                if prev_sighup is not None and hasattr(signal, "SIGHUP"):
                    signal.signal(signal.SIGHUP, prev_sighup)
            output_fn("Torque OFF on all 18 servos. Safe to handle.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
