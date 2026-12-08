#!/usr/bin/env python3
"""Interactive one-motor-at-a-time zero-calibration script for the 24-DOF Crab Robot.

Lets you bolt servo horns on at ANY convenient angle during assembly, then
position each motor independently by hand, press Enter, and record that
position as zero in ``pi/calibration.json`` for ``pi/walk.py``.

Upgrading from an 18-servo Hexapod? Pass ``--import-hexapod <path> --claws-only``
to preserve your calibrated leg zeros (IDs 1..18) and interactively zero ONLY the
6 new front claw servos (CL: 19..21, CR: 22..24)!

Usage:
    # Calibrate all 24 motors one by one (auto-detects serial port):
    python3 pi/calibrate.py

    # Import existing 18-servo hexapod calibration and zero ONLY the 6 new claw servos:
    python3 pi/calibrate.py --import-hexapod ~/Documents/pi/calibration.json --claws-only

    # Re-zero just ONE limb or ONE motor (keeps all other motors in calibration.json):
    python3 pi/calibrate.py --leg CL
    python3 pi/calibrate.py --id 21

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
        CLAW,
        DEFAULT_BAUDRATE,
        JOINT_SIM_TO_REAL,
        KINEMATICS,
        LIMB_NAMES,
        NUM_SERVOS,
        SERVO_SLOTS,
        STS_CENTER_TICKS,
        TICKS_PER_DEG,
        TICKS_PER_RAD,
        ServoSlot,
        sim_rad_to_ticks,
    )
    from servo_bus import REG_PRESENT_POSITION, CalibrationMap, STS3215Bus, VirtualServoBus
else:
    from .config import (
        CLAW,
        DEFAULT_BAUDRATE,
        JOINT_SIM_TO_REAL,
        KINEMATICS,
        LIMB_NAMES,
        NUM_SERVOS,
        SERVO_SLOTS,
        STS_CENTER_TICKS,
        TICKS_PER_DEG,
        TICKS_PER_RAD,
        ServoSlot,
        sim_rad_to_ticks,
    )
    from .servo_bus import REG_PRESENT_POSITION, CalibrationMap, STS3215Bus, VirtualServoBus


WALK_JOINT_INSTRUCTIONS: Dict[str, str] = {
    "coxa": "Point this walking leg STRAIGHT OUTWARD along its chassis pocket (0 deg).",
    "femur": "Hold this upper leg STRAIGHT HORIZONTAL, level with the chassis decks (0 deg).",
    "tibia": "Hold this lower leg STRAIGHT DOWN at a crisp 90 deg L-shape with the upper leg (-90 deg).",
}

CLAW_JOINT_INSTRUCTIONS: Dict[str, str] = {
    "coxa": "Point this front claw STRAIGHT OUTWARD along its chassis mount yaw (0 deg).",
    "femur": "Hold the claw fixed-jaw arm STRAIGHT HORIZONTAL, level with the chassis decks (0 deg).",
    "tibia": "Hold the moving claw jaw WIDE OPEN at a crisp 90 deg angle below the fixed jaw (-90 deg).",
}


def instruction_for_slot(slot: ServoSlot) -> str:
    if slot.role == "claw":
        return CLAW_JOINT_INSTRUCTIONS[slot.joint]
    return WALK_JOINT_INSTRUCTIONS[slot.joint]


def neutral_pose_rad_for_slot(slot: ServoSlot) -> float:
    if slot.role == "claw":
        if slot.joint == "coxa":
            return -CLAW.ready_coxa_rad if slot.leg == "CL" else CLAW.ready_coxa_rad
        if slot.joint == "femur":
            return CLAW.ready_femur_rad
        return CLAW.ready_angle_rad
    if slot.joint == "coxa":
        return math.radians(KINEMATICS.neutral_coxa_deg)
    if slot.joint == "femur":
        return math.radians(KINEMATICS.neutral_femur_deg)
    return math.radians(KINEMATICS.neutral_tibia_deg)


def limits_deg_for_slot(slot: ServoSlot) -> Tuple[float, float]:
    if slot.joint == "coxa":
        return KINEMATICS.coxa_limits_deg
    if slot.joint == "femur":
        return KINEMATICS.femur_limits_deg
    return CLAW.jaw_limits_deg if slot.role == "claw" else KINEMATICS.tibia_limits_deg


def auto_detect_port() -> str:
    """Auto-detect the Waveshare Bus Servo Adapter port on Raspberry Pi 5 or macOS."""
    for cand in ("/dev/crab_servos", "/dev/hexapod_servos"):
        if Path(cand).exists():
            return cand
    for pattern in ("/dev/cu.usbmodem*", "/dev/tty.usbmodem*", "/dev/ttyACM*", "/dev/ttyUSB*"):
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[0]
    return "/dev/ttyACM0"


def check_travel_bounds(slot: ServoSlot, zero_tick: int) -> Tuple[int, int, bool]:
    """Return ``(min_tick, max_tick, fits_without_wrap)`` across the joint's full physical limits."""
    spec = JOINT_SIM_TO_REAL[slot.joint]
    lo_deg, hi_deg = limits_deg_for_slot(slot)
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
    neutral_tick = sim_rad_to_ticks(slot.joint, neutral_pose_rad_for_slot(slot), zero_tick=int(zero_tick))
    return {
        "servo_id": slot.servo_id,
        "leg": slot.leg,
        "joint": slot.joint,
        "role": slot.role,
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
    """Load existing joints from a 24-servo crab OR 18-servo hexapod ``calibration.json``."""
    if not path.exists():
        return {}
    try:
        cal = CalibrationMap.from_file(path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        joints_obj = raw.get("joints", {}) if isinstance(raw, dict) else {}
        servos_obj = raw.get("servos", {}) if isinstance(raw, dict) else {}
        present_ids = set()
        if isinstance(joints_obj, dict):
            for k, v in joints_obj.items():
                if isinstance(v, dict) and "servo_id" in v:
                    present_ids.add(int(v["servo_id"]))
        if isinstance(servos_obj, dict):
            for k in servos_obj.keys():
                if str(k).isdigit():
                    present_ids.add(int(k))
        out: Dict[str, Dict] = {}
        for slot in SERVO_SLOTS:
            if isinstance(joints_obj, dict) and slot.joint_key in joints_obj:
                out[slot.joint_key] = dict(joints_obj[slot.joint_key])
            elif slot.servo_id in present_ids:
                jc = cal.by_servo_id[slot.servo_id]
                out[slot.joint_key] = build_joint_entry(slot, jc.zero_tick, eeprom_centered=False)
        return out
    except Exception:
        return {}


def save_calibration_file(path: Path, joints_data: Dict[str, Dict]) -> None:
    """Write ``calibration.json`` cleanly, ordered by servo ID 1..24."""
    ordered: Dict[str, Dict] = {}
    for slot in SERVO_SLOTS:
        if slot.joint_key in joints_data:
            ordered[slot.joint_key] = joints_data[slot.joint_key]
    for key, val in joints_data.items():
        if key not in ordered:
            ordered[key] = val

    payload = {
        "schema_version": 1,
        "robot": "sts3215_crab_24dof",
        "ticks_per_rev": 4096,
        "formula": "ticks = round(zero_tick + dir_sign * (q_sim_rad - radians(cal_pose_deg)) * 4096 / (2*pi))",
        "calibration_pose_deg": {"coxa": 0.0, "femur": 0.0, "tibia": -90.0},
        "neutral_stand_pose_deg": {
            "walk": {
                "coxa": KINEMATICS.neutral_coxa_deg,
                "femur": KINEMATICS.neutral_femur_deg,
                "tibia": KINEMATICS.neutral_tibia_deg,
            },
            "claw": {
                "coxa_abs": CLAW.ready_coxa_deg,
                "femur": CLAW.ready_femur_deg,
                "jaw": CLAW.ready_angle_deg,
            },
        },
        "joints": ordered,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def select_slots(
    servo_id: Optional[int] = None,
    leg: Optional[str] = None,
    claws_only: bool = False,
    start_id: int = 1,
    end_id: int = NUM_SERVOS,
) -> List[ServoSlot]:
    """Filter the 24 servo slots by ``--id``, ``--leg``, ``--claws-only``, or ``--start-id..--end-id``."""
    slots = list(SERVO_SLOTS)
    if servo_id is not None:
        slots = [s for s in slots if s.servo_id == int(servo_id)]
        if not slots:
            raise ValueError(f"Servo ID must be 1..{NUM_SERVOS}, got {servo_id}")
        return slots
    if leg is not None:
        leg_u = leg.strip().upper()
        if leg_u not in LIMB_NAMES:
            raise ValueError(f"Unknown limb '{leg}'. Choose from {', '.join(LIMB_NAMES)}.")
        return [s for s in slots if s.leg == leg_u]
    if claws_only:
        return [s for s in slots if s.role == "claw"]
    return [s for s in slots if start_id <= s.servo_id <= end_id]


def run_interactive_calibration(
    bus: STS3215Bus | VirtualServoBus,
    output_path: Path,
    slots: Sequence[ServoSlot],
    eeprom_zero: bool = True,
    hold_after_zero: bool = False,
    seed_joints: Optional[Dict[str, Dict]] = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    """Step through each selected motor independently, record zero on Enter, and save."""
    joints_data = load_existing_joints(output_path)
    if seed_joints:
        for k, v in seed_joints.items():
            joints_data.setdefault(k, v)

    # Start completely safe: all 24 motors torque OFF so every joint moves freely by hand.
    bus.set_torque_all(False)

    mode_desc = (
        "HARDWARE + CONFIG (centers servo EEPROM to 2048 & saves calibration.json)"
        if eeprom_zero
        else "SOFTWARE-ONLY (saves raw encoder ticks to calibration.json; EEPROM untouched)"
    )
    output_fn("=" * 74)
    output_fn("  24-DOF Crab Robot — Per-Motor Independent Zero Calibration")
    output_fn("=" * 74)
    output_fn(f"  Port   : {bus.port}")
    output_fn(f"  Output : {output_path}")
    output_fn(f"  Mode   : {mode_desc}")
    output_fn(f"  Motors : {len(slots)} selected (all {NUM_SERVOS} motors are TORQUE OFF — move freely by hand)")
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
            instr = instruction_for_slot(slot)
            output_fn(
                f"\n[{idx}/{len(slots)}] ID {slot.servo_id:02d} — {slot.label} "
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
                    f"  Hold {slot.label} at ZERO and press [Enter] "
                    "(r=re-read, s=skip, q=quit): "
                ).strip().lower()

                if ans == "r":
                    continue
                if ans == "q":
                    return _finish(bus, output_path, joints_data, recorded_count, warnings, output_fn)
                if ans == "s":
                    output_fn(f"  Skipped ID {slot.servo_id}.")
                    break

                if eeprom_zero:
                    zero_tick = bus.zero_midpoint_eeprom(slot.servo_id)
                    if zero_tick is None:
                        output_fn(f"  [!] Failed reading back ID {slot.servo_id} after EEPROM zero; retrying...")
                        continue
                else:
                    zero_tick = bus.read_u16(slot.servo_id, REG_PRESENT_POSITION)
                    if zero_tick is None:
                        output_fn(f"  [!] Lost communication with ID {slot.servo_id}; retrying...")
                        continue

                lo_t, hi_t, fits = check_travel_bounds(slot, zero_tick)
                entry = build_joint_entry(slot, zero_tick=zero_tick, eeprom_centered=eeprom_zero)
                joints_data[slot.joint_key] = entry
                save_calibration_file(output_path, joints_data)
                recorded_count += 1

                status = "OK" if fits else "WRAP WARNING!"
                output_fn(
                    f"  [SAVED] ID {slot.servo_id:02d} ({slot.label}): "
                    f"zero_tick = {zero_tick} | full travel = [{lo_t}..{hi_t}] ({status})"
                )
                if not fits:
                    msg = (
                        f"ID {slot.servo_id} ({slot.label}) zero_tick={zero_tick} "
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
    output_fn(f"  Calibration Summary ({len(joints_data)}/{NUM_SERVOS} joints saved -> {output_path})")
    output_fn("=" * 74)
    output_fn(f"  {'ID':>2}  {'Limb/Joint':<12} {'Zero Tick':>9}  {'Travel Range':<16}  {'Stand Tick':>10}  Status")
    output_fn("-" * 74)
    for slot in SERVO_SLOTS:
        entry = joints_data.get(slot.joint_key)
        if entry is None:
            output_fn(f"  {slot.servo_id:02d}  {slot.label:<12} {'--':>9}  {'--':<16}  {'--':>10}  NOT SET")
            continue
        zt = int(entry["zero_tick"])
        lo_t, hi_t, fits = check_travel_bounds(slot, zt)
        stand_t = int(entry.get("neutral_stand_tick", sim_rad_to_ticks(slot.joint, neutral_pose_rad_for_slot(slot), zt)))
        flag = "OK" if fits else "WRAP RISK (!)"
        output_fn(
            f"  {slot.servo_id:02d}  {slot.label:<12} {zt:9d}  [{lo_t:4d} .. {hi_t:4d}]    {stand_t:10d}  {flag}"
        )
    output_fn("=" * 74)
    output_fn(f"  Recorded {recorded_count} motor(s) this session. Torque OFF on all {NUM_SERVOS} servos.")
    for w in warnings:
        output_fn(f"  WARNING: {w}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    default_cal = str(Path(__file__).resolve().parent / "calibration.json")
    parser = argparse.ArgumentParser(
        prog="calibrate.py",
        description="Set each 24-DOF Crab Robot STS3215 motor independently to zero -> calibration.json.",
    )
    parser.add_argument(
        "--port",
        default=None,
        help="Serial port (auto-detects /dev/crab_servos, /dev/hexapod_servos, or /dev/cu.usbmodem*)",
    )
    parser.add_argument("--baudrate", type=int, default=DEFAULT_BAUDRATE, help="Bus baud rate (default: 1000000)")
    parser.add_argument(
        "--output",
        default=default_cal,
        help=f"Path to calibration JSON file (default: {default_cal})",
    )
    parser.add_argument(
        "--import-hexapod",
        default=None,
        help="Import existing 18-servo hexapod calibration.json for IDs 1..18 before calibrating",
    )
    parser.add_argument("--id", type=int, dest="servo_id", default=None, help="Calibrate only one motor ID (1..24)")
    parser.add_argument(
        "--leg",
        type=str,
        default=None,
        help="Calibrate only one limb (FL, ML, RL, FR, MR, RR, CL, or CR)",
    )
    parser.add_argument(
        "--claws-only",
        action="store_true",
        help="Calibrate only the 6 front crab claw servos (CL: 19..21, CR: 22..24)",
    )
    parser.add_argument("--start-id", type=int, default=1, help="Start motor ID (default: 1)")
    parser.add_argument("--end-id", type=int, default=NUM_SERVOS, help=f"End motor ID (default: {NUM_SERVOS})")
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
        claws_only=args.claws_only,
        start_id=args.start_id,
        end_id=args.end_id,
    )
    port = args.port if args.port else auto_detect_port()
    output_path = Path(args.output)
    seed_joints = load_existing_joints(Path(args.import_hexapod)) if args.import_hexapod else None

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
            seed_joints=seed_joints,
        )


if __name__ == "__main__":
    sys.exit(main())
