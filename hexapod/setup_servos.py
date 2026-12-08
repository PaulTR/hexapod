"""Standalone interactive & CLI setup tool for Hexapod Feetech STS3215 (1:345) servos (IDs 1-18).

Zero LeRobot or external C SDK required — uses only pyserial.

Assigns unique IDs (1..18), sets 1 Mbps baud rate, sets Position Servo mode, programs
the KBT 12V 5200mAh BMS-safe 60% max torque limit (600 / 1000 = 1.76 N*m) to EEPROM,
and moves every motor to its zero position (default 0 deg center = 2048 ticks, or raw
tick 0 with `--zero` / `--position 0`) BEFORE attaching aluminum horns.

Works on Raspberry Pi 5 (/dev/hexapod_servos, /dev/ttyACM0, or /dev/ttyUSB0), macOS
(/dev/cu.usbmodem* or /dev/tty.usbmodem*), and Windows (COM*) through the Waveshare
Bus Servo Adapter (A).

Usage:
    # List connected USB serial ports (macOS, Linux/Pi, Windows):
    uv run hexapod-setup-servos --find-port

    # Guided 18-motor wizard (plug ONE motor in at a time):
    uv run hexapod-setup-servos --port /dev/ttyACM0

    # Flash a single motor to a specific ID (1..18) and move to 0 deg center (2048 ticks):
    uv run hexapod-setup-servos --port /dev/ttyACM0 --id 7

    # Flash a single motor to ID 7 and move to literal raw encoder tick 0:
    uv run hexapod-setup-servos --port /dev/ttyACM0 --id 7 --zero

    # Bench-verify all 18 wired motors (Step 12):
    uv run hexapod-setup-servos --port /dev/ttyACM0 --scan
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from hexapod.spec import KINEMATICS, LEG_CONFIGS

# ---------------------------------------------------------------------------
# Feetech STS3215 / SMS-STS Serial Protocol Constants (1 Mbps, Little-Endian)
# ---------------------------------------------------------------------------
BROADCAST_ID = 0xFE
INST_PING = 0x01
INST_READ = 0x02
INST_WRITE = 0x03

# EEPROM registers (require REG_LOCK = 0 before writing, REG_LOCK = 1 after)
REG_ID = 5                 # 0x05 (1 byte): Servo ID (0..253, factory default = 1)
REG_BAUD_RATE = 6          # 0x06 (1 byte): 0 = 1,000,000 bps
REG_RETURN_DELAY = 7       # 0x07 (1 byte): 0 = 0 us fastest response
REG_MAX_TORQUE_LIMIT = 16  # 0x10 (2 bytes LE): 0..1000 (600 = 60% = 1.76 N*m)
REG_HOMING_OFFSET = 31     # 0x1F (2 bytes sign-mag bit 11): persistent zero offset
REG_OPERATING_MODE = 33    # 0x21 (1 byte): 0 = Position Servo Mode

# RAM registers
REG_TORQUE_ENABLE = 40     # 0x28 (1 byte): 0 = off, 1 = on (128 = set current pos as 2048)
REG_ACCELERATION = 41      # 0x29 (1 byte): 0..254 (50 = smooth soft-start)
REG_GOAL_POSITION = 42     # 0x2A (2 bytes LE): 0..4095 (2048 = exact 0 deg center)
REG_TORQUE_LIMIT_RAM = 48  # 0x30 (2 bytes LE): 0..1000 active RAM torque cap
REG_LOCK = 55              # 0x37 (1 byte): 0 = EEPROM unlocked, 1 = EEPROM locked
REG_PRESENT_POSITION = 56  # 0x38 (2 bytes LE): 0..4095 current magnetic encoder ticks

STS_CENTER_TICKS = 2048
TICKS_PER_REV = 4096
TICKS_PER_RAD = TICKS_PER_REV / (2.0 * math.pi)
TICKS_PER_DEG = TICKS_PER_REV / 360.0
DEFAULT_BAUDRATE = 1_000_000
DEFAULT_TORQUE_PCT = 60
DEFAULT_ACCELERATION = 50


@dataclass(frozen=True)
class JointSimToRealSpec:
    """Exact mapping between MuJoCo joint angle q_sim (rad) and STS3215 encoder ticks.

    On a Feetech STS3215, increasing ticks (+delta) rotates the 25T spline CLOCKWISE
    when looking straight into the spline (+Z_servo), i.e. negative right-hand rotation
    about +Z_servo:
    - coxa:  +Z_servo = +Z_leg (UP),   MuJoCo axis = +Z_leg  -> dir_sign = -1, cal pose = 0 deg
    - femur: +Z_servo = +Y_leg (LEFT), MuJoCo axis = -Y_leg  -> dir_sign = +1, cal pose = 0 deg
    - tibia: +Z_servo = +Y_leg (LEFT), MuJoCo axis = -Y_leg  -> dir_sign = +1, cal pose = -90 deg
    """

    joint: str
    cal_pose_deg: float
    dir_sign: int
    spline_faces: str
    assembly_alignment: str

    @property
    def cal_pose_rad(self) -> float:
        return math.radians(self.cal_pose_deg)


JOINT_SIM_TO_REAL: dict[str, JointSimToRealSpec] = {
    "coxa": JointSimToRealSpec(
        joint="coxa",
        cal_pose_deg=0.0,
        dir_sign=-1,
        spline_faces="+Z (UP, through top deck hip cutout)",
        assembly_alignment="Point coxa clevis straight radially outward along chassis pocket centerline (0 deg)",
    ),
    "femur": JointSimToRealSpec(
        joint="femur",
        cal_pose_deg=0.0,
        dir_sign=+1,
        spline_faces="+Y_leg (LEFT when looking radially outward from chassis)",
        assembly_alignment="Hold femur link straight horizontal, parallel to chassis decks (0 deg)",
    ),
    "tibia": JointSimToRealSpec(
        joint="tibia",
        cal_pose_deg=-90.0,
        dir_sign=+1,
        spline_faces="+Y_leg (LEFT when looking radially outward — same side as femur spline)",
        assembly_alignment="Hold tibia link at a crisp 90 deg right angle straight DOWN (L-shape, q = -90 deg)",
    ),
}


def sim_rad_to_ticks(joint: str, q_sim_rad: float, zero_tick: int = STS_CENTER_TICKS) -> int:
    """Convert a MuJoCo joint angle (radians) to a clamped STS3215 target tick (0..4095)."""
    spec = JOINT_SIM_TO_REAL[joint]
    ticks = round(zero_tick + spec.dir_sign * (q_sim_rad - spec.cal_pose_rad) * TICKS_PER_RAD)
    return max(0, min(4095, int(ticks)))


def ticks_to_sim_rad(joint: str, ticks: int, zero_tick: int = STS_CENTER_TICKS) -> float:
    """Convert a measured STS3215 encoder tick (0..4095) back to MuJoCo joint radians."""
    spec = JOINT_SIM_TO_REAL[joint]
    return spec.cal_pose_rad + spec.dir_sign * (float(ticks) - float(zero_tick)) / TICKS_PER_RAD


@dataclass(frozen=True)
class ServoSlot:
    servo_id: int
    leg: str
    joint: str
    bus_port: int
    side: str

    @property
    def label(self) -> str:
        return f"{self.leg} {self.joint.capitalize()}"


def hexapod_servo_slots() -> list[ServoSlot]:
    """Return all 18 hexapod servo slots ordered by ID 1..18 from hexapod.spec."""
    slots: list[ServoSlot] = []
    for leg in LEG_CONFIGS:
        side = "Left" if leg.bus_port == 1 else "Right"
        for joint, sid in (
            ("coxa", leg.servo_ids[0]),
            ("femur", leg.servo_ids[1]),
            ("tibia", leg.servo_ids[2]),
        ):
            slots.append(
                ServoSlot(
                    servo_id=sid,
                    leg=leg.name,
                    joint=joint,
                    bus_port=leg.bus_port,
                    side=side,
                )
            )
    slots.sort(key=lambda s: s.servo_id)
    return slots


# ---------------------------------------------------------------------------
# Pure-Python STS/SMS Packet Codec
# ---------------------------------------------------------------------------
def sts_checksum(body: Sequence[int]) -> int:
    """Compute Feetech STS/SMS checksum: bitwise NOT of low 8 bits of sum(body)."""
    return (~(sum(body) & 0xFF)) & 0xFF


def build_packet(servo_id: int, instruction: int, params: Sequence[int] = ()) -> bytes:
    """Encode an STS3215 instruction packet: FF FF ID LEN INST PARAMS... CHK."""
    if not (0 <= servo_id <= 0xFE):
        raise ValueError(f"Invalid servo_id: {servo_id}")
    length = len(params) + 2
    body = [servo_id, length, instruction, *params]
    return bytes([0xFF, 0xFF, *body, sts_checksum(body)])


def build_ping_packet(servo_id: int) -> bytes:
    return build_packet(servo_id, INST_PING)


def build_read_packet(servo_id: int, address: int, num_bytes: int) -> bytes:
    return build_packet(servo_id, INST_READ, (address & 0xFF, num_bytes & 0xFF))


def build_write_packet(servo_id: int, address: int, data: Sequence[int]) -> bytes:
    return build_packet(servo_id, INST_WRITE, (address & 0xFF, *(b & 0xFF for b in data)))


def u16_to_le(value: int) -> tuple[int, int]:
    """Encode unsigned 16-bit integer as STS3215 little-endian (low, high) bytes."""
    v = int(value) & 0xFFFF
    return (v & 0xFF, (v >> 8) & 0xFF)


def le_to_u16(low: int, high: int) -> int:
    return (low & 0xFF) | ((high & 0xFF) << 8)


def parse_status_packet(raw: bytes) -> Optional[tuple[int, int, bytes]]:
    """Parse first valid STS3215 status packet from raw bytes -> (id, error, params)."""
    idx = raw.find(b"\xff\xff")
    while idx != -1 and idx + 6 <= len(raw):
        sid = raw[idx + 2]
        length = raw[idx + 3]
        total = idx + 4 + length
        if length >= 2 and total <= len(raw):
            err = raw[idx + 4]
            params = raw[idx + 5 : total - 1]
            chk = raw[total - 1]
            expected = sts_checksum(raw[idx + 2 : total - 1])
            if chk == expected:
                return (sid, err, params)
        idx = raw.find(b"\xff\xff", idx + 1)
    return None


# ---------------------------------------------------------------------------
# Serial Bus Driver (works with pyserial or any mock serial object)
# ---------------------------------------------------------------------------
class STS3215Bus:
    """Minimal, reliable half-duplex TTL serial driver for Feetech STS3215 servos."""

    def __init__(
        self,
        port: str,
        baudrate: int = DEFAULT_BAUDRATE,
        timeout: float = 0.04,
        serial_obj=None,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self._ser = serial_obj
        self._owns_serial = serial_obj is None

    def open(self) -> None:
        if self._ser is not None:
            return
        try:
            import serial  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "pyserial is required for hardware access. Run `uv sync` first."
            ) from exc
        self._ser = serial.Serial(
            port=self.port,
            baudrate=self.baudrate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=self.timeout,
        )

    def close(self) -> None:
        if self._ser is not None and self._owns_serial:
            self._ser.close()
            self._ser = None

    def __enter__(self) -> "STS3215Bus":
        self.open()
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _transact(self, packet: bytes, expected_params: int = 0) -> Optional[tuple[int, int, bytes]]:
        assert self._ser is not None, "Serial bus is not open"
        if hasattr(self._ser, "reset_input_buffer"):
            self._ser.reset_input_buffer()
        self._ser.write(packet)
        if hasattr(self._ser, "flush"):
            self._ser.flush()
        # Half-duplex bus may echo TX bytes on some adapters; read generously
        resp = self._ser.read(6 + expected_params + len(packet))
        # Strip TX echo if present at start
        if resp.startswith(packet):
            resp = resp[len(packet) :]
        return parse_status_packet(resp)

    def ping(self, servo_id: int) -> bool:
        parsed = self._transact(build_ping_packet(servo_id), expected_params=0)
        return parsed is not None and parsed[0] == servo_id and parsed[1] == 0

    def scan(self, id_range: Sequence[int] = range(1, 21)) -> list[int]:
        found: list[int] = []
        for sid in id_range:
            if self.ping(sid):
                found.append(sid)
        return found

    def write_u8(self, servo_id: int, address: int, value: int) -> bool:
        parsed = self._transact(build_write_packet(servo_id, address, [value & 0xFF]))
        return parsed is not None and parsed[1] == 0

    def write_u16(self, servo_id: int, address: int, value: int) -> bool:
        parsed = self._transact(build_write_packet(servo_id, address, u16_to_le(value)))
        return parsed is not None and parsed[1] == 0

    def read_u16(self, servo_id: int, address: int) -> Optional[int]:
        parsed = self._transact(build_read_packet(servo_id, address, 2), expected_params=2)
        if parsed is None or len(parsed[2]) < 2:
            return None
        return le_to_u16(parsed[2][0], parsed[2][1])

    def configure_motor(
        self,
        current_id: int,
        target_id: int,
        torque_pct: int = DEFAULT_TORQUE_PCT,
        center: bool = True,
        target_position: int = STS_CENTER_TICKS,
        acceleration: int = DEFAULT_ACCELERATION,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> dict:
        """Flash ID, 1 Mbps baud, position mode, BMS-safe torque cap, and move to target_position (default 2048 = 0 deg)."""
        if not (1 <= target_id <= 253):
            raise ValueError(f"target_id must be 1..253, got {target_id}")
        if not (0 <= target_position <= 4095):
            raise ValueError(f"target_position must be 0..4095, got {target_position}")
        torque_raw = max(100, min(1000, int(round(torque_pct * 10))))

        # 1. Disable torque & unlock EEPROM
        self.write_u8(current_id, REG_TORQUE_ENABLE, 0)
        self.write_u8(current_id, REG_LOCK, 0)
        sleep_fn(0.02)

        # 2. Write new ID (effective immediately)
        if target_id != current_id:
            self.write_u8(current_id, REG_ID, target_id)
            sleep_fn(0.05)

        # 3. Configure EEPROM parameters on target_id
        self.write_u8(target_id, REG_BAUD_RATE, 0)          # 1 Mbps
        self.write_u8(target_id, REG_RETURN_DELAY, 0)       # 0 us delay
        self.write_u8(target_id, REG_OPERATING_MODE, 0)     # Position Servo Mode
        self.write_u16(target_id, REG_MAX_TORQUE_LIMIT, torque_raw)
        sleep_fn(0.02)

        # 4. Re-lock EEPROM so settings survive power cycle
        self.write_u8(target_id, REG_LOCK, 1)
        sleep_fn(0.03)

        # 5. Verify ping on target_id
        if not self.ping(target_id):
            raise RuntimeError(
                f"Servo did not respond to PING on new ID {target_id}. Check 12V power and cable."
            )

        # 6. Apply RAM torque cap + smooth acceleration and move to target_position (default 2048 = 0 deg center)
        self.write_u16(target_id, REG_TORQUE_LIMIT_RAM, torque_raw)
        self.write_u8(target_id, REG_ACCELERATION, acceleration)
        present_pos: Optional[int] = None
        if center:
            self.write_u8(target_id, REG_TORQUE_ENABLE, 1)
            self.write_u16(target_id, REG_GOAL_POSITION, target_position)
            sleep_fn(0.45)
            present_pos = self.read_u16(target_id, REG_PRESENT_POSITION)
        else:
            present_pos = self.read_u16(target_id, REG_PRESENT_POSITION)

        return {
            "previous_id": current_id,
            "target_id": target_id,
            "torque_limit_raw": torque_raw,
            "torque_limit_pct": torque_pct,
            "centered": center,
            "target_position": target_position,
            "present_position": present_pos,
        }


def list_serial_ports() -> list[dict[str, str]]:
    """Return available USB/serial ports using pyserial (zero external tools required)."""
    try:
        from serial.tools import list_ports  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "pyserial is required to list serial ports. Run `uv sync` first."
        ) from exc

    ports: list[dict[str, str]] = []
    for p in sorted(list_ports.comports(), key=lambda item: item.device):
        ports.append(
            {
                "device": str(p.device),
                "description": str(getattr(p, "description", "") or ""),
                "hwid": str(getattr(p, "hwid", "") or ""),
            }
        )
    return ports


def run_find_port(
    console: Console,
    ports_fn: Callable[[], list[dict[str, str]]] = list_serial_ports,
) -> int:
    """Print all detected USB serial ports so the user can copy-paste into the guide or CLI."""
    ports = ports_fn()
    if not ports:
        console.print(
            "[bold yellow]No USB serial ports detected.[/]\n"
            "Plug in your Waveshare Bus Servo Adapter (A) via USB (jumper on Position B) and re-run:\n"
            "  [cyan]uv run hexapod-setup-servos --find-port[/]"
        )
        return 1

    table = Table(title="Detected USB Serial Ports (Copy Your Waveshare Port Below)")
    table.add_column("Port (paste into Guide / --port)", style="bold cyan")
    table.add_column("Description")
    table.add_column("Hardware ID", style="dim")

    likely: list[str] = []
    for item in ports:
        dev = item["device"]
        desc = item["description"]
        hwid = item["hwid"]
        dev_l = dev.lower()
        desc_l = desc.lower()
        is_likely = any(
            tok in dev_l or tok in desc_l
            for tok in ("usbmodem", "ttyacm", "ttyusb", "ch340", "ch341", "cp210", "ftdi", "serial", "hexapod")
        )
        if is_likely:
            likely.append(dev)
        table.add_row(dev, desc, hwid)

    console.print(table)
    example_port = likely[0] if likely else ports[0]["device"]
    console.print(
        f"\n[bold green]Next step:[/] Paste [bold cyan]{example_port}[/] into the Assembly Guide USB Port box, "
        "or run directly:\n"
        f"  [cyan]uv run hexapod-setup-servos --port {example_port} --id 1[/]   "
        "[dim]# single motor -> ID 1 + 0 deg center (2048)[/]\n"
        f"  [cyan]uv run hexapod-setup-servos --port {example_port}[/]          "
        "[dim]# guided wizard for all 18 motors[/]"
    )
    return 0


def run_scan(bus: STS3215Bus, console: Console) -> int:
    """Scan IDs 1..18 and print a rich status table for Step 12 bench verification."""
    slots = hexapod_servo_slots()
    table = Table(title=f"STS3215 Bus Scan ({bus.port} @ {bus.baudrate} bps)")
    table.add_column("ID", justify="right", style="bold cyan")
    table.add_column("Leg / Joint")
    table.add_column("Waveshare Port")
    table.add_column("Status")
    table.add_column("Pos (ticks)", justify="right")
    table.add_column("Max Torque", justify="right")

    online = 0
    for slot in slots:
        ok = bus.ping(slot.servo_id)
        if ok:
            online += 1
            pos = bus.read_u16(slot.servo_id, REG_PRESENT_POSITION)
            tq = bus.read_u16(slot.servo_id, REG_MAX_TORQUE_LIMIT)
            pos_str = f"{pos}" if pos is not None else "?"
            tq_str = f"{tq / 10:.0f}%" if tq is not None else "?"
            status = "[bold green]ONLINE[/]"
        else:
            pos_str = "-"
            tq_str = "-"
            status = "[bold red]MISSING[/]"
        table.add_row(
            str(slot.servo_id),
            slot.label,
            f"Port {slot.bus_port} ({slot.side})",
            status,
            pos_str,
            tq_str,
        )

    console.print(table)
    console.print(f"[bold]Summary:[/] {online}/18 servos online.")
    return 0 if online == 18 else 1


def run_calibrate(
    bus: STS3215Bus,
    console: Console,
    output_path: Path = Path("calibration.json"),
    non_interactive: bool = False,
    max_tooth_err_deg: float = 15.0,
) -> int:
    """Capture exact per-joint zero_tick offsets for kinematic walking on hardware.

    Disables torque on all 18 servos so you can place the robot into the exact flat-bench
    Calibration Pose:
      - Coxa  (q_cal =   0 deg): straight radially outward along each chassis pocket centerline
      - Femur (q_cal =   0 deg): perfectly horizontal (parallel to chassis decks)
      - Tibia (q_cal = -90 deg): perfectly vertical straight DOWN (90 deg L-shape with femur)

    Reads all 18 Present_Position ticks, flags any horn off by > max_tooth_err_deg from 2048
    (a 25T spline tooth is 14.4 deg), and writes calibration.json for the Pi 5 walking runtime.
    """
    slots = hexapod_servo_slots()
    for slot in slots:
        bus.write_u8(slot.servo_id, REG_TORQUE_ENABLE, 0)

    if not non_interactive:
        console.print(
            Panel.fit(
                "[bold cyan]Sim-to-Real Zeroing & Calibration (Torque OFF on all 18 servos)[/]\n"
                "Place the hexapod in the exact [bold]Calibration Pose[/] on a flat bench:\n"
                "  1. [bold]Coxa  (0 deg)[/]: Straight radially outward along each chassis pocket centerline\n"
                "  2. [bold]Femur (0 deg)[/]: Perfectly horizontal, level with the chassis decks\n"
                "  3. [bold]Tibia (-90 deg)[/]: Straight vertical DOWN (90 deg square L-shape with femur)\n\n"
                "This eliminates the +/-7.2 deg coarse 25T spline indexing tolerance so inverse-kinematics\n"
                "joint angles map to physical servos within 0.09 deg.",
                border_style="cyan",
            )
        )
        input("Hold/rest the robot in the Calibration Pose and press [Enter] to sample all 18 encoders... ")

    neutral_by_joint = {
        "coxa": math.radians(KINEMATICS.neutral_coxa_deg),
        "femur": math.radians(KINEMATICS.neutral_femur_deg),
        "tibia": math.radians(KINEMATICS.neutral_tibia_deg),
    }

    joints_data: dict[str, dict] = {}
    warnings: list[str] = []
    missing: list[int] = []

    table = Table(title="Sim-to-Real Joint Zero Calibration")
    table.add_column("ID", justify="right", style="cyan")
    table.add_column("Joint")
    table.add_column("Cal Pose", justify="right")
    table.add_column("Sign", justify="center")
    table.add_column("Measured zero_tick", justify="right")
    table.add_column("Offset vs 2048", justify="right")
    table.add_column("Neutral Stand Tick", justify="right", style="green")

    for slot in slots:
        pos = bus.read_u16(slot.servo_id, REG_PRESENT_POSITION)
        spec = JOINT_SIM_TO_REAL[slot.joint]
        if pos is None:
            missing.append(slot.servo_id)
            table.add_row(str(slot.servo_id), slot.label, f"{spec.cal_pose_deg:+.0f}°", f"{spec.dir_sign:+d}", "[red]MISSING[/]", "-", "-")
            continue

        delta_ticks = pos - STS_CENTER_TICKS
        delta_deg = delta_ticks / TICKS_PER_DEG
        neutral_tick = sim_rad_to_ticks(slot.joint, neutral_by_joint[slot.joint], zero_tick=pos)
        key = f"joint_{slot.leg}_{slot.joint}"
        joints_data[key] = {
            "servo_id": slot.servo_id,
            "leg": slot.leg,
            "joint": slot.joint,
            "bus_port": slot.bus_port,
            "cal_pose_deg": spec.cal_pose_deg,
            "dir_sign": spec.dir_sign,
            "zero_tick": pos,
            "offset_from_2048_ticks": delta_ticks,
            "offset_from_2048_deg": round(delta_deg, 2),
            "neutral_stand_tick": neutral_tick,
        }

        off_str = f"{delta_deg:+.1f}°"
        if abs(delta_deg) > max_tooth_err_deg:
            warnings.append(
                f"ID {slot.servo_id} ({slot.label}) is {delta_deg:+.1f}° from 2048 (> +/-{max_tooth_err_deg:.0f}°); "
                "re-index the 25T aluminum horn by 1+ teeth so the joint stays centered in its encoder range."
            )
            off_str = f"[bold yellow]{off_str} (!)[/]"

        table.add_row(
            str(slot.servo_id),
            slot.label,
            f"{spec.cal_pose_deg:+.0f}°",
            f"{spec.dir_sign:+d}",
            str(pos),
            off_str,
            str(neutral_tick),
        )

    console.print(table)

    if missing:
        console.print(f"[bold red]Calibration incomplete — missing servo IDs: {missing}[/]")
        return 1

    payload = {
        "schema_version": 1,
        "robot": "sts3215_hexapod_18dof",
        "ticks_per_rev": TICKS_PER_REV,
        "formula": "ticks = round(zero_tick + dir_sign * (q_sim_rad - radians(cal_pose_deg)) * 4096 / (2*pi))",
        "calibration_pose_deg": {"coxa": 0.0, "femur": 0.0, "tibia": -90.0},
        "neutral_stand_pose_deg": {
            "coxa": KINEMATICS.neutral_coxa_deg,
            "femur": KINEMATICS.neutral_femur_deg,
            "tibia": KINEMATICS.neutral_tibia_deg,
        },
        "joints": joints_data,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    console.print(f"[bold green]Saved calibration to {output_path}[/]")

    for warn in warnings:
        console.print(f"[bold yellow]WARNING:[/] {warn}")
    return 0


def run_single_flash(
    bus: STS3215Bus,
    target_id: int,
    torque_pct: int,
    center: bool,
    console: Console,
    target_position: int = STS_CENTER_TICKS,
    scan_max_id: int = 32,
) -> int:
    """Detect the single connected servo, flash target_id + 60% torque cap, and move to target_position."""
    found = bus.scan(range(1, scan_max_id + 1))
    if len(found) == 0:
        console.print(
            "[bold red]No STS3215 servo detected![/] Check 12V power to the Waveshare adapter, "
            "USB cable, and board jumper position (B = USB-to-Serial)."
        )
        return 1
    if len(found) > 1:
        console.print(
            f"[bold red]Multiple servos detected on bus: {found}![/] "
            "Disconnect all other servos and plug in ONLY ONE servo before assigning an ID."
        )
        return 1

    current_id = found[0]
    res = bus.configure_motor(
        current_id=current_id,
        target_id=target_id,
        torque_pct=torque_pct,
        center=center,
        target_position=target_position,
    )
    pos_label = (
        f"target {target_position} (0 deg center)"
        if target_position == STS_CENTER_TICKS
        else f"target {target_position}"
    )
    console.print(
        f"[bold green]OK[/] Flashed ID [cyan]{res['previous_id']}[/] -> [bold cyan]{res['target_id']}[/] | "
        f"Max Torque: [yellow]{res['torque_limit_pct']}%[/] ({res['torque_limit_raw']}/1000) | "
        f"Present Pos: [green]{res['present_position']}[/] ({pos_label})"
    )
    return 0


def run_interactive_wizard(
    bus: STS3215Bus,
    torque_pct: int,
    center: bool,
    console: Console,
    target_position: int = STS_CENTER_TICKS,
    start_id: int = 1,
    end_id: int = 18,
) -> int:
    """Step interactively through hexapod servos 1..18 one motor at a time."""
    slots = [s for s in hexapod_servo_slots() if start_id <= s.servo_id <= end_id]
    pos_desc = (
        f"{target_position} ticks (0 deg center)"
        if target_position == STS_CENTER_TICKS
        else f"{target_position} ticks"
    )
    console.print(
        Panel.fit(
            "[bold cyan]18-DOF STS3215 Hexapod — Guided Motor ID & Zeroing Wizard[/]\n"
            f"Port: [bold]{bus.port}[/] @ {bus.baudrate} bps | Torque Cap: [yellow]{torque_pct}%[/] (KBT 5A BMS safe) | "
            f"Zero Target: [green]{pos_desc}[/]\n\n"
            "[bold yellow]IMPORTANT:[/] Connect [bold]ONLY ONE[/] servo at a time to the Waveshare adapter (12V on).\n"
            "Stick a numbered tape label on each servo immediately after flashing!",
            border_style="cyan",
        )
    )

    for slot in slots:
        console.print(
            f"\n[bold]Next Servo -> ID {slot.servo_id:02d}[/] : "
            f"[cyan]{slot.label}[/] (Waveshare Port {slot.bus_port} — {slot.side} side)"
        )
        ans = input(
            f"  Plug in ONLY the servo for ID {slot.servo_id} ({slot.label}) and press [Enter] "
            "(or type 's' to skip, 'q' to quit): "
        ).strip().lower()
        if ans == "q":
            console.print("[yellow]Stopped by user.[/]")
            return 0
        if ans == "s":
            console.print(f"[dim]Skipped ID {slot.servo_id}.[/]")
            continue

        rc = run_single_flash(
            bus,
            slot.servo_id,
            torque_pct=torque_pct,
            center=center,
            console=console,
            target_position=target_position,
        )
        if rc != 0:
            retry = input("  Retry this servo? [Y/n]: ").strip().lower()
            if retry != "n":
                run_single_flash(
                    bus,
                    slot.servo_id,
                    torque_pct=torque_pct,
                    center=center,
                    console=console,
                    target_position=target_position,
                )

    console.print(
        "\n[bold green]Done![/] Once all 18 servos are daisy-chained in Step 11, run:\n"
        f"  [cyan]uv run hexapod-setup-servos --port {bus.port} --scan[/]"
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hexapod-setup-servos",
        description="Standalone Feetech STS3215 tool: assign IDs (1..18), 60% BMS torque cap, and move to zero/center (no LeRobot required).",
    )
    parser.add_argument(
        "--port",
        default="/dev/ttyACM0",
        help="Serial port for Waveshare Bus Servo Adapter (e.g. /dev/ttyACM0 or /dev/cu.usbmodem*)",
    )
    parser.add_argument(
        "--find-port",
        action="store_true",
        help="List connected USB serial ports (macOS, Linux/Pi, Windows) and exit",
    )
    parser.add_argument("--baudrate", type=int, default=DEFAULT_BAUDRATE, help="Bus baud rate (default: 1000000)")
    parser.add_argument("--id", type=int, dest="target_id", help="Flash a single connected motor to this ID (1..18)")
    parser.add_argument("--start-id", type=int, default=1, help="Start ID for guided wizard (default: 1)")
    parser.add_argument("--end-id", type=int, default=18, help="End ID for guided wizard (default: 18)")
    parser.add_argument(
        "--torque-pct",
        type=int,
        default=DEFAULT_TORQUE_PCT,
        help="EEPROM/RAM max torque percentage (default: 60 = 1.76 N*m for KBT 5A BMS)",
    )
    parser.add_argument(
        "--position",
        type=int,
        default=STS_CENTER_TICKS,
        help=f"Target encoder tick (0..4095) after flashing (default: {STS_CENTER_TICKS} = 0 deg center)",
    )
    parser.add_argument(
        "--zero",
        action="store_true",
        help="Move motor to literal raw encoder tick 0 instead of 0 deg center (2048)",
    )
    parser.add_argument("--no-center", action="store_true", help="Skip moving servo after flashing its ID")
    parser.add_argument("--scan", action="store_true", help="Scan bus for IDs 1..18 and show status table (Step 12)")
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Capture exact 18-joint sim-to-real zero offsets in Calibration Pose -> calibration.json",
    )
    parser.add_argument(
        "--calibration-file",
        default="calibration.json",
        help="Output JSON path for --calibrate (default: calibration.json)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the exact STS3215 hex packets for all 18 servos without opening a serial port",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    console = Console()

    if args.find_port:
        return run_find_port(console)

    target_position = 0 if args.zero else args.position
    if not (0 <= target_position <= 4095):
        parser.error(f"--position must be in 0..4095, got {target_position}")

    if args.dry_run:
        torque_raw = max(100, min(1000, int(round(args.torque_pct * 10))))
        table = Table(title=f"STS3215 Setup Dry-Run (Target Pos: {target_position} ticks)")
        table.add_column("Target ID", justify="right", style="cyan")
        table.add_column("Leg / Joint")
        table.add_column("Port")
        table.add_column("Write ID Pkt (from ID 1)")
        table.add_column(f"Torque {args.torque_pct}% Pkt")
        table.add_column(f"Pos {target_position} Pkt")
        for slot in hexapod_servo_slots():
            if args.target_id is not None and slot.servo_id != args.target_id:
                continue
            p_id = build_write_packet(1, REG_ID, [slot.servo_id]).hex(" ").upper()
            p_tq = build_write_packet(slot.servo_id, REG_MAX_TORQUE_LIMIT, u16_to_le(torque_raw)).hex(" ").upper()
            p_ctr = build_write_packet(slot.servo_id, REG_GOAL_POSITION, u16_to_le(target_position)).hex(" ").upper()
            table.add_row(str(slot.servo_id), slot.label, f"Port {slot.bus_port}", p_id, p_tq, p_ctr)
        console.print(table)
        return 0

    with STS3215Bus(port=args.port, baudrate=args.baudrate) as bus:
        if args.scan:
            return run_scan(bus, console)
        if args.calibrate:
            return run_calibrate(bus, console, output_path=Path(args.calibration_file))
        if args.target_id is not None:
            return run_single_flash(
                bus,
                target_id=args.target_id,
                torque_pct=args.torque_pct,
                center=not args.no_center,
                console=console,
                target_position=target_position,
            )
        return run_interactive_wizard(
            bus,
            torque_pct=args.torque_pct,
            center=not args.no_center,
            console=console,
            target_position=target_position,
            start_id=args.start_id,
            end_id=args.end_id,
        )


if __name__ == "__main__":
    sys.exit(main())
