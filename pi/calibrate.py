#!/usr/bin/env python3
"""Interactive one-motor-at-a-time zero-calibration script for the Hexapod.

Lets you bolt servo horns on at ANY convenient angle during assembly, then
position each motor independently by hand, press Enter, and record that
position as zero in ``pi/calibration.json`` for ``pi/walk.py``.

By default, each motor is also hardware-centered via the Feetech STS3215
midpoint command (``REG_TORQUE_ENABLE = 128`` with EEPROM unlocked), which
sets the current physical shaft angle to tick ``2048`` inside the servo's
non-volatile ``Homing_Offset``. That guarantees a full +/-180 deg wrap-free
range no matter how the aluminum horn was bolted on, while still saving the
exact read-back ``zero_tick`` in ``calibration.json``.

Pass ``--software-only`` to leave servo EEPROM untouched and record the raw
magnetic encoder tick directly into ``calibration.json`` (with automatic
travel-limit wrap-around checking).

Self-contained pure Python (only ``pyserial`` when talking to hardware) —
runs identically on macOS (laptop) and Raspberry Pi 5!

Usage:
    # Calibrate all 18 motors one by one (auto-detects serial port):
    python3 pi/calibrate.py

    # Re-zero just ONE leg or ONE motor (keeps all other motors in calibration.json):
    python3 pi/calibrate.py --leg FL
    python3 pi/calibrate.py --id 7

    # Software-only mode (do not write STS3215 EEPROM Homing_Offset):
    python3 pi/calibrate.py --software-only

    # Practice / test without hardware connected:
    python3 pi/calibrate.py --dry-run
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

if not __package__:
    _HERE = str(Path(__file__).resolve().parent)
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    from config import (
        DEFAULT_BAUDRATE,
        JOINT_SIM_TO_REAL,
        KINEMATICS,
        LEG_NAMES,
        SERVO_SLOTS,
        STS_CENTER_TICKS,
        TICKS_PER_DEG,
        TICKS_PER_RAD,
        ServoSlot,
        sim_rad_to_ticks,
    )
    from servo_bus import REG_PRESENT_POSITION, STS3215Bus, VirtualServoBus
else:
    from .config import (
        DEFAULT_BAUDRATE,
        JOINT_SIM_TO_REAL,
        KINEMATICS,
        LEG_NAMES,
        SERVO_SLOTS,
        STS_CENTER_TICKS,
        TICKS_PER_DEG,
        TICKS_PER_RAD,
        ServoSlot,
        sim_rad_to_ticks,
    )
    from .servo_bus import REG_PRESENT_POSITION, STS3215Bus, VirtualServoBus


JOINT_INSTRUCTIONS: Dict[str, str] = {
    "coxa": "Point this leg STRAIGHT OUTWARD along its chassis pocket (0 deg).",
    "femur": "Hold this upper leg STRAIGHT HORIZONTAL, level with the chassis decks (0 deg).",
    "tibia": "Hold this lower leg STRAIGHT DOWN at a crisp 90 deg L-shape with the upper leg (-90 deg).",
}

JOINT_LIMITS_DEG: Dict[str, Tuple[float, float]] = {
    "coxa": KINEMATICS.coxa_limits_deg,
    "femur": KINEMATICS.femur_limits_deg,
    "tibia": KINEMATICS.tibia_limits_deg,
}

NEUTRAL_POSE_RAD: Dict[str, float] = {
    "coxa": math.radians(KINEMATICS.neutral_coxa_deg),
    "femur": math.radians(KINEMATICS.neutral_femur_deg),
    "tibia": math.radians(KINEMATICS.neutral_tibia_deg),
}


def auto_detect_port() -> str:
    """Auto-detect the Waveshare Bus Servo Adapter port on Raspberry Pi 5 or macOS."""
    if Path("/dev/hexapod_servos").exists():
        return "/dev/hexapod_servos"
    for pattern in ("/dev/tty.usbmodem*", "/dev/ttyACM*", "/dev/ttyUSB*"):
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[0]
    return "/dev/ttyACM0"


def check_travel_bounds(joint: str, zero_tick: int) -> Tuple[int, int, bool]:
    """Return ``(min_tick, max_tick, fits_without_wrap)`` across the joint's full physical limits."""
    spec = JOINT_SIM_TO_REAL[joint]
    lo_deg, hi_deg = JOINT_LIMITS_DEG[joint]
    t1 = round(zero_tick + spec.dir_sign * math.radians(lo_deg - spec.cal_pose_deg) * TICKS_PER_RAD)
    t2 = round(zero_tick + spec.dir_sign * math.radians(hi_deg - spec.cal_pose_deg) * TICKS_PER_RAD)
    lo_t, hi_t = (min(t1, t2), max(t1, t2))
    fits = (0 <= lo_t) and (hi_t <= 4095)
    return (lo_t, hi_t, fits)


def build_joint_entry(slot: ServoSlot, zero_tick: int, eeprom_centered: bool) -> Dict:
    """Create one ``calibration.json`` joint record matching ``CalibrationMap.from_file``."""
    spec = JOINT_SIM_TO_REAL[slot.joint]
    delta_ticks = int(zero_tick) - STS_CENTER_TICKS
    delta_deg = round(delta_ticks / TICKS_PER_DEG, 2)
    neutral_tick = sim_rad_to_ticks(slot.joint, NEUTRAL_POSE_RAD[slot.joint], zero_tick=int(zero_tick))
    return {
        "servo_id": slot.servo_id,
        "leg": slot.leg,
        "joint": slot.joint,
        "bus_port": slot.bus_port,
        "cal_pose_deg": spec.cal_pose_deg,
        "dir_sign": spec.dir_sign,
        "zero_tick": int(zero_tick),
        "offset_from_2048_ticks": delta_ticks,
        "offset_from_2048_deg": delta_deg,
        "neutral_stand_tick": neutral_tick,
        "eeprom_centered": bool(eeprom_centered),
    }


def load_existing_joints(path: Path) -> Dict[str, Dict]:
    """Load existing ``joints`` dict from ``calibration.json`` if present (for partial re-calibration)."""
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        joints = raw.get("joints", {})
        if isinstance(joints, dict):
            return dict(joints)
    except Exception:
        pass
    return {}


def save_calibration_file(path: Path, joints_data: Dict[str, Dict]) -> None:
    """Write ``calibration.json`` cleanly, ordered by servo ID 1..18."""
    ordered: Dict[str, Dict] = {}
    for slot in SERVO_SLOTS:
        if slot.joint_key in joints_data:
            ordered[slot.joint_key] = joints_data[slot.joint_key]
    for key, val in joints_data.items():
        if key not in ordered:
            ordered[key] = val

    payload = {
        "schema_version": 1,
        "robot": "sts3215_hexapod_18dof",
        "ticks_per_rev": 4096,
        "formula": "ticks = round(zero_tick + dir_sign * (q_sim_rad - radians(cal_pose_deg)) * 4096 / (2*pi))",
        "calibration_pose_deg": {"coxa": 0.0, "femur": 0.0, "tibia": -90.0},
        "neutral_stand_pose_deg": {
            "coxa": KINEMATICS.neutral_coxa_deg,
            "femur": KINEMATICS.neutral_femur_deg,
            "tibia": KINEMATICS.neutral_tibia_deg,
        },
        "joints": ordered,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def select_slots(
    servo_id: Optional[int] = None,
    leg: Optional[str] = None,
    start_id: int = 1,
    end_id: int = 18,
) -> List[ServoSlot]:
    """Filter the 18 servo slots by ``--id``, ``--leg``, or ``--start-id..--end-id``."""
    slots = list(SERVO_SLOTS)
    if servo_id is not None:
        slots = [s for s in slots if s.servo_id == int(servo_id)]
        if not slots:
            raise ValueError(f"Servo ID must be 1..18, got {servo_id}")
        return slots
    if leg is not None:
        leg_u = leg.strip().upper()
        if leg_u not in LEG_NAMES:
            raise ValueError(f"Unknown leg '{leg}'. Choose from {', '.join(LEG_NAMES)}.")
        return [s for s in slots if s.leg == leg_u]
    return [s for s in slots if start_id <= s.servo_id <= end_id]


def run_interactive_calibration(
    bus: STS3215Bus | VirtualServoBus,
    output_path: Path,
    slots: Sequence[ServoSlot],
    eeprom_zero: bool = True,
    hold_after_zero: bool = False,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    """Step through each selected motor independently, record zero on Enter, and save."""
    joints_data = load_existing_joints(output_path)

    # Start completely safe: all 18 motors torque OFF so every joint moves freely by hand.
    bus.set_torque_all(False)

    mode_desc = (
        "HARDWARE + CONFIG (centers servo EEPROM to 2048 & saves calibration.json)"
        if eeprom_zero
        else "SOFTWARE-ONLY (saves raw encoder ticks to calibration.json; EEPROM untouched)"
    )
    output_fn("=" * 74)
    output_fn("  Hexapod — Per-Motor Independent Zero Calibration")
    output_fn("=" * 74)
    output_fn(f"  Port   : {bus.port}")
    output_fn(f"  Output : {output_path}")
    output_fn(f"  Mode   : {mode_desc}")
    output_fn(f"  Motors : {len(slots)} selected (all 18 motors are TORQUE OFF — move freely by hand)")
    output_fn("-" * 74)
    output_fn("  Controls at each prompt:")
    output_fn("    [Enter] = Record current position as ZERO and save immediately")
    output_fn("    r       = Re-read live encoder position")
    output_fn("    s       = Skip this motor (keep existing calibration)")
    output_fn("    q       = Save and quit cleanly")
    output_fn("=" * 74)

    recorded_count = 0
    warnings: List[str] = []

    try:
        for idx, slot in enumerate(slots, start=1):
            instr = JOINT_INSTRUCTIONS[slot.joint]
            output_fn(
                f"\n[{idx}/{len(slots)}] ID {slot.servo_id:02d} — {slot.leg} {slot.joint.upper()} "
                f"(Waveshare Port {slot.bus_port} {slot.side})"
            )
            output_fn(f"  -> {instr}")

            while True:
                raw_pos = bus.read_u16(slot.servo_id, REG_PRESENT_POSITION)
                if raw_pos is None:
                    output_fn(
                        f"  [!] Servo ID {slot.servo_id} did not respond! "
                        "Check 12V power and its 3-pin cable."
                    )
                    ans = input_fn("  Press [Enter] to retry, 's' to skip, or 'q' to quit: ").strip().lower()
                    if ans == "q":
                        return _finish(bus, output_path, joints_data, recorded_count, warnings, output_fn)
                    if ans == "s":
                        output_fn(f"  Skipped ID {slot.servo_id}.")
                        break
                    continue

                output_fn(f"  Live encoder reading: {raw_pos:4d} ticks")
                ans = input_fn(
                    f"  Hold {slot.leg} {slot.joint} at ZERO and press [Enter] "
                    "(r=re-read, s=skip, q=quit): "
                ).strip().lower()

                if ans == "r":
                    continue
                if ans == "q":
                    return _finish(bus, output_path, joints_data, recorded_count, warnings, output_fn)
                if ans == "s":
                    output_fn(f"  Skipped ID {slot.servo_id}.")
                    break

                # Record zero!
                if eeprom_zero:
                    zero_tick = bus.zero_midpoint_eeprom(slot.servo_id)
                    if zero_tick is None:
                        output_fn(f"  [!] Failed reading back ID {slot.servo_id} after EEPROM zero; retrying...")
                        continue
                else:
                    # Re-read fresh tick right as Enter was pressed
                    zero_tick = bus.read_u16(slot.servo_id, REG_PRESENT_POSITION)
                    if zero_tick is None:
                        output_fn(f"  [!] Lost communication with ID {slot.servo_id}; retrying...")
                        continue

                lo_t, hi_t, fits = check_travel_bounds(slot.joint, zero_tick)
                entry = build_joint_entry(slot, zero_tick=zero_tick, eeprom_centered=eeprom_zero)
                joints_data[slot.joint_key] = entry
                save_calibration_file(output_path, joints_data)
                recorded_count += 1

                status = "OK" if fits else "WRAP WARNING!"
                output_fn(
                    f"  [SAVED] ID {slot.servo_id:02d} ({slot.leg} {slot.joint}): "
                    f"zero_tick = {zero_tick} | full travel = [{lo_t}..{hi_t}] ({status})"
                )
                if not fits:
                    msg = (
                        f"ID {slot.servo_id} ({slot.leg} {slot.joint}) zero_tick={zero_tick} "
                        f"reaches [{lo_t}..{hi_t}] outside [0..4095]! "
                        "Re-run WITHOUT --software-only so the STS3215 centers itself to 2048."
                    )
                    warnings.append(msg)
                    output_fn(f"  [WARNING] {msg}")

                if hold_after_zero:
                    bus.configure_runtime_limits(torque_pct=30, acceleration=40, servo_ids=[slot.servo_id])
                    bus.set_torque(slot.servo_id, True)
                    bus.sync_write_positions({slot.servo_id: zero_tick})
                break
    except KeyboardInterrupt:
        output_fn("\nInterrupted by user — saving progress and disabling torque...")

    return _finish(bus, output_path, joints_data, recorded_count, warnings, output_fn)


def _finish(
    bus: STS3215Bus | VirtualServoBus,
    output_path: Path,
    joints_data: Dict[str, Dict],
    recorded_count: int,
    warnings: Sequence[str],
    output_fn: Callable[[str], None],
) -> int:
    bus.set_torque_all(False)
    if joints_data:
        save_calibration_file(output_path, joints_data)

    output_fn("\n" + "=" * 74)
    output_fn(f"  Calibration Summary ({len(joints_data)}/18 joints saved -> {output_path})")
    output_fn("=" * 74)
    output_fn(f"  {'ID':>2}  {'Joint':<12} {'Zero Tick':>9}  {'Travel Range':<16}  {'Stand Tick':>10}  Status")
    output_fn("-" * 74)
    for slot in SERVO_SLOTS:
        entry = joints_data.get(slot.joint_key)
        if entry is None:
            output_fn(f"  {slot.servo_id:02d}  {slot.leg + ' ' + slot.joint:<12} {'--':>9}  {'--':<16}  {'--':>10}  NOT SET")
            continue
        zt = int(entry["zero_tick"])
        lo_t, hi_t, fits = check_travel_bounds(slot.joint, zt)
        stand_t = int(entry.get("neutral_stand_tick", sim_rad_to_ticks(slot.joint, NEUTRAL_POSE_RAD[slot.joint], zt)))
        flag = "OK" if fits else "WRAP RISK (!)"
        output_fn(
            f"  {slot.servo_id:02d}  {slot.leg + ' ' + slot.joint:<12} {zt:9d}  [{lo_t:4d} .. {hi_t:4d}]    {stand_t:10d}  {flag}"
        )
    output_fn("=" * 74)
    output_fn(f"  Recorded {recorded_count} motor(s) this session. Torque OFF on all 18 servos.")
    for w in warnings:
        output_fn(f"  WARNING: {w}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    default_cal = str(Path(__file__).resolve().parent / "calibration.json")
    parser = argparse.ArgumentParser(
        prog="calibrate.py",
        description="Set each Hexapod STS3215 motor independently to zero (position by hand, hit Enter) -> calibration.json.",
    )
    parser.add_argument(
        "--port",
        default=None,
        help="Serial port (auto-detects /dev/hexapod_servos on Pi 5 or /dev/cu.usbmodem* on macOS)",
    )
    parser.add_argument("--baudrate", type=int, default=DEFAULT_BAUDRATE, help="Bus baud rate (default: 1000000)")
    parser.add_argument(
        "--output",
        default=default_cal,
        help=f"Path to calibration JSON file (default: {default_cal})",
    )
    parser.add_argument("--id", type=int, dest="servo_id", default=None, help="Calibrate only one motor ID (1..18)")
    parser.add_argument(
        "--leg",
        type=str,
        default=None,
        help="Calibrate only one leg (FL, ML, RL, FR, MR, or RR)",
    )
    parser.add_argument("--start-id", type=int, default=1, help="Start motor ID (default: 1)")
    parser.add_argument("--end-id", type=int, default=18, help="End motor ID (default: 18)")
    parser.add_argument(
        "--software-only",
        action="store_true",
        help="Do NOT write STS3215 EEPROM midpoint (128); record raw encoder ticks only",
    )
    parser.add_argument(
        "--hold",
        action="store_true",
        help="Gently hold each motor at 30%% torque after recording so you can verify its pose",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run with a simulated virtual bus (no hardware serial port required)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    slots = select_slots(
        servo_id=args.servo_id,
        leg=args.leg,
        start_id=args.start_id,
        end_id=args.end_id,
    )
    port = args.port if args.port else auto_detect_port()
    output_path = Path(args.output)

    bus: STS3215Bus | VirtualServoBus
    if args.dry_run:
        bus = VirtualServoBus()
    else:
        bus = STS3215Bus(port=port, baudrate=args.baudrate)

    with bus:
        return run_interactive_calibration(
            bus=bus,
            output_path=output_path,
            slots=slots,
            eeprom_zero=not args.software_only,
            hold_after_zero=args.hold,
        )


if __name__ == "__main__":
    sys.exit(main())
