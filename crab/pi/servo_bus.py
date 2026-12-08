"""Pure-Python Feetech STS3215 half-duplex TTL serial driver & 24-DOF CalibrationMap.

Supports high-rate 24-servo ``SYNC_WRITE (0x83)`` position bursts over USB-TTL
(Waveshare Bus Servo Adapter) using only ``pyserial`` (imported lazily so dry-run
and unit tests run cleanly without hardware or ``pyserial`` installed).

Supports importing a legacy 18-servo hexapod ``calibration.json`` (IDs 1..18) and
automatically filling defaults for the 6 front crab-claw servos (IDs 19..24).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

if __package__:
    from .config import (
        DEFAULT_ACCELERATION,
        DEFAULT_BAUDRATE,
        DEFAULT_TORQUE_PCT,
        JOINT_SIM_TO_REAL,
        NUM_SERVOS,
        SERVO_SLOTS,
        STS_CENTER_TICKS,
        TICKS_PER_RAD,
    )
else:
    from config import (
        DEFAULT_ACCELERATION,
        DEFAULT_BAUDRATE,
        DEFAULT_TORQUE_PCT,
        JOINT_SIM_TO_REAL,
        NUM_SERVOS,
        SERVO_SLOTS,
        STS_CENTER_TICKS,
        TICKS_PER_RAD,
    )

# ---------------------------------------------------------------------------
# Feetech STS3215 / SMS-STS Serial Protocol Constants (1 Mbps, Little-Endian)
# ---------------------------------------------------------------------------
BROADCAST_ID = 0xFE
INST_PING = 0x01
INST_READ = 0x02
INST_WRITE = 0x03
INST_SYNC_WRITE = 0x83

# EEPROM & RAM Registers
REG_ID = 5
REG_BAUD_RATE = 6
REG_RETURN_DELAY = 7
REG_MAX_TORQUE_LIMIT = 16       # 0x10 (2 bytes LE): 0..1000
REG_HOMING_OFFSET = 31          # 0x1F (2 bytes sign-mag)
REG_OPERATING_MODE = 33         # 0x21 (1 byte): 0 = position mode
REG_TORQUE_ENABLE = 40          # 0x28 (1 byte): 0 = off, 1 = on
REG_ACCELERATION = 41           # 0x29 (1 byte): 0..254
REG_GOAL_POSITION = 42          # 0x2A (2 bytes LE): 0..4095
REG_TORQUE_LIMIT_RAM = 48       # 0x30 (2 bytes LE): 0..1000
REG_LOCK = 55                   # 0x37 (1 byte): 0 = unlocked, 1 = locked
REG_PRESENT_POSITION = 56       # 0x38 (2 bytes LE): 0..4095
REG_PRESENT_VOLTAGE = 62        # 0x3E (1 byte): 0.1 V / unit
REG_PRESENT_TEMPERATURE = 63    # 0x3F (1 byte): 1 C / unit
REG_PRESENT_CURRENT = 69        # 0x45 (2 bytes LE): 6.5 mA / unit

VOLTAGE_SCALE_V = 0.1
CURRENT_SCALE_MA = 6.5

ALL_SERVO_IDS: Tuple[int, ...] = tuple(range(1, NUM_SERVOS + 1))


# ---------------------------------------------------------------------------
# Pure-Python STS/SMS Packet Codec
# ---------------------------------------------------------------------------
def sts_checksum(body: Sequence[int]) -> int:
    """Compute Feetech STS/SMS checksum: bitwise NOT of low 8 bits of sum(body)."""
    return (~(sum(body) & 0xFF)) & 0xFF


def u16_to_le(value: int) -> Tuple[int, int]:
    """Encode unsigned 16-bit integer as STS3215 little-endian (low, high) bytes."""
    v = int(value) & 0xFFFF
    return (v & 0xFF, (v >> 8) & 0xFF)


def le_to_u16(low: int, high: int) -> int:
    """Decode STS3215 little-endian (low, high) bytes to unsigned 16-bit integer."""
    return (low & 0xFF) | ((high & 0xFF) << 8)


def build_packet(servo_id: int, instruction: int, params: Sequence[int] = ()) -> bytes:
    """Encode an STS3215 instruction packet: FF FF ID LEN INST PARAMS... CHK."""
    if not (0 <= servo_id <= 0xFE):
        raise ValueError(f"Invalid servo_id: {servo_id}")
    length = len(params) + 2
    body = [servo_id, length, instruction & 0xFF, *(b & 0xFF for b in params)]
    return bytes([0xFF, 0xFF, *body, sts_checksum(body)])


def build_ping_packet(servo_id: int) -> bytes:
    return build_packet(servo_id, INST_PING)


def build_read_packet(servo_id: int, address: int, num_bytes: int) -> bytes:
    return build_packet(servo_id, INST_READ, (address & 0xFF, num_bytes & 0xFF))


def build_write_packet(servo_id: int, address: int, data: Sequence[int]) -> bytes:
    return build_packet(servo_id, INST_WRITE, (address & 0xFF, *(b & 0xFF for b in data)))


def build_sync_write_packet(
    start_addr: int,
    data_per_servo: Mapping[int, Sequence[int]] | Sequence[Tuple[int, Sequence[int]]],
) -> bytes:
    """Build a single STS3215 ``SYNC_WRITE (0x83)`` broadcast packet.

    Format:
        ``FF FF FE LEN 83 START_ADDR DATA_LEN [ID1 D1...] [ID2 D2...] ... CHK``
    """
    if isinstance(data_per_servo, Mapping):
        items = [(int(sid), list(data_per_servo[sid])) for sid in sorted(data_per_servo.keys())]
    else:
        items = [(int(sid), list(payload)) for sid, payload in data_per_servo]

    if not items:
        raise ValueError("data_per_servo must contain at least one servo entry")

    data_len = len(items[0][1])
    if data_len <= 0:
        raise ValueError("Each servo payload in SYNC_WRITE must be non-empty")

    params: List[int] = [start_addr & 0xFF, data_len & 0xFF]
    for sid, payload in items:
        if not (0 <= sid <= 0xFD):
            raise ValueError(f"Invalid servo_id for SYNC_WRITE: {sid}")
        if len(payload) != data_len:
            raise ValueError(
                f"Mismatched SYNC_WRITE payload length for ID {sid}: "
                f"expected {data_len}, got {len(payload)}"
            )
        params.append(sid & 0xFF)
        params.extend(b & 0xFF for b in payload)

    return build_packet(BROADCAST_ID, INST_SYNC_WRITE, params)


def parse_status_packet(raw: bytes) -> Optional[Tuple[int, int, bytes]]:
    """Parse first valid STS3215 status packet from raw bytes -> ``(id, error, params)``."""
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
# Hardware Serial Bus Driver
# ---------------------------------------------------------------------------
class STS3215Bus:
    """Half-duplex TTL serial driver for 24x Feetech STS3215 bus servos."""

    def __init__(
        self,
        port: str,
        baudrate: int = DEFAULT_BAUDRATE,
        timeout: float = 0.025,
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
                "pyserial is required for hardware servo access. Install with: pip install pyserial"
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
            try:
                self._ser.close()
            finally:
                self._ser = None

    def __enter__(self) -> "STS3215Bus":
        self.open()
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _send_only(self, packet: bytes) -> None:
        assert self._ser is not None, "Serial bus is not open"
        self._ser.write(packet)
        if hasattr(self._ser, "flush"):
            self._ser.flush()

    def _transact(self, packet: bytes, expected_params: int = 0) -> Optional[Tuple[int, int, bytes]]:
        assert self._ser is not None, "Serial bus is not open"
        if hasattr(self._ser, "reset_input_buffer"):
            self._ser.reset_input_buffer()
        self._ser.write(packet)
        if hasattr(self._ser, "flush"):
            self._ser.flush()
        resp = self._ser.read(6 + expected_params + len(packet))
        if resp.startswith(packet):
            resp = resp[len(packet) :]
        return parse_status_packet(resp)

    def ping(self, servo_id: int) -> bool:
        try:
            parsed = self._transact(build_ping_packet(servo_id), expected_params=0)
            return parsed is not None and parsed[0] == servo_id and parsed[1] == 0
        except Exception:
            return False

    def scan(self, id_range: Sequence[int] = ALL_SERVO_IDS) -> List[int]:
        return [sid for sid in id_range if self.ping(sid)]

    def write_u8(self, servo_id: int, address: int, value: int) -> bool:
        if servo_id == BROADCAST_ID:
            self._send_only(build_write_packet(BROADCAST_ID, address, [value & 0xFF]))
            return True
        parsed = self._transact(build_write_packet(servo_id, address, [value & 0xFF]))
        return parsed is not None and parsed[1] == 0

    def write_u16(self, servo_id: int, address: int, value: int) -> bool:
        if servo_id == BROADCAST_ID:
            self._send_only(build_write_packet(BROADCAST_ID, address, u16_to_le(value)))
            return True
        parsed = self._transact(build_write_packet(servo_id, address, u16_to_le(value)))
        return parsed is not None and parsed[1] == 0

    def read_bytes(self, servo_id: int, address: int, count: int) -> Optional[bytes]:
        try:
            parsed = self._transact(build_read_packet(servo_id, address, count), expected_params=count)
        except Exception:
            return None
        if parsed is None or len(parsed[2]) < count:
            return None
        return parsed[2][:count]

    def read_u8(self, servo_id: int, address: int) -> Optional[int]:
        data = self.read_bytes(servo_id, address, 1)
        return int(data[0]) if data is not None else None

    def read_u16(self, servo_id: int, address: int) -> Optional[int]:
        data = self.read_bytes(servo_id, address, 2)
        if data is None:
            return None
        return le_to_u16(data[0], data[1])

    def set_torque(self, servo_id: int, enabled: bool) -> bool:
        """Enable or disable torque on a single servo."""
        return self.write_u8(int(servo_id), REG_TORQUE_ENABLE, 1 if enabled else 0)

    def zero_midpoint_eeprom(
        self,
        servo_id: int,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> Optional[int]:
        """Set the servo's current physical shaft position as 2048 in EEPROM.

        Writes ``REG_TORQUE_ENABLE = 128`` (0x80) with EEPROM unlocked so the
        STS3215 updates its internal ``Homing_Offset`` register, guaranteeing
        full +/-180 deg wrap-free travel regardless of horn installation angle.
        Returns the read-back ``Present_Position`` tick (~2048), or None on error.
        """
        sid = int(servo_id)
        self.write_u8(sid, REG_TORQUE_ENABLE, 0)
        self.write_u8(sid, REG_LOCK, 0)
        sleep_fn(0.02)
        self.write_u8(sid, REG_TORQUE_ENABLE, 128)
        sleep_fn(0.05)
        self.write_u8(sid, REG_LOCK, 1)
        sleep_fn(0.02)
        return self.read_u16(sid, REG_PRESENT_POSITION)

    def set_torque_all(
        self,
        enabled: bool,
        servo_ids: Sequence[int] = ALL_SERVO_IDS,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        """Enable or disable torque across all 24 servos using broadcast + SYNC_WRITE.

        When disabling torque (``enabled=False``), sends redundant spaced
        ``REG_TORQUE_ENABLE = 0`` bursts plus ``REG_TORQUE_LIMIT_RAM = 0`` and
        briefly drains the USB-serial TX buffer on real hardware ports so an
        immediate ``close()`` during shutdown can never drop the stop command.
        """
        val = 1 if enabled else 0
        ids = [int(sid) for sid in servo_ids]
        bcast_pkt = build_write_packet(BROADCAST_ID, REG_TORQUE_ENABLE, [val])
        sync_pkt = (
            build_sync_write_packet(REG_TORQUE_ENABLE, {sid: [val] for sid in ids})
            if ids
            else None
        )

        self._send_only(bcast_pkt)
        if sync_pkt is not None:
            self._send_only(sync_pkt)

        if not enabled:
            if ids:
                zero_limit_pkt = build_sync_write_packet(
                    REG_TORQUE_LIMIT_RAM,
                    {sid: [0, 0] for sid in ids},
                )
                self._send_only(zero_limit_pkt)

            if self._owns_serial:
                sleep_fn(0.010)
            self._send_only(bcast_pkt)
            if sync_pkt is not None:
                self._send_only(sync_pkt)
            if self._owns_serial:
                sleep_fn(0.020)

    def configure_runtime_limits(
        self,
        torque_pct: int = DEFAULT_TORQUE_PCT,
        acceleration: int = DEFAULT_ACCELERATION,
        servo_ids: Sequence[int] = ALL_SERVO_IDS,
    ) -> None:
        """Apply RAM torque cap (0..1000) and smooth acceleration (0..254) on all 24 servos."""
        torque_raw = max(100, min(1000, int(round(torque_pct * 10))))
        accel_val = max(0, min(254, int(acceleration)))
        tq_bytes = u16_to_le(torque_raw)
        if not servo_ids:
            return
        self._send_only(
            build_sync_write_packet(
                REG_TORQUE_LIMIT_RAM,
                {int(sid): tq_bytes for sid in servo_ids},
            )
        )
        self._send_only(
            build_sync_write_packet(
                REG_ACCELERATION,
                {int(sid): [accel_val] for sid in servo_ids},
            )
        )

    def sync_write_positions(self, id_to_ticks: Mapping[int, int]) -> bytes:
        """Send a single ``SYNC_WRITE (0x83)`` goal-position burst for all 24 servos."""
        payload = {
            int(sid): u16_to_le(max(0, min(4095, int(ticks))))
            for sid, ticks in id_to_ticks.items()
        }
        pkt = build_sync_write_packet(REG_GOAL_POSITION, payload)
        self._send_only(pkt)
        return pkt

    def read_present_positions(
        self,
        servo_ids: Sequence[int] = ALL_SERVO_IDS,
    ) -> Dict[int, Optional[int]]:
        """Read current magnetic encoder ticks (0..4095) from each servo."""
        return {int(sid): self.read_u16(int(sid), REG_PRESENT_POSITION) for sid in servo_ids}

    def read_present_positions_fast(
        self,
        servo_ids: Sequence[int] = ALL_SERVO_IDS,
        fallback_ticks: Optional[Mapping[int, int]] = None,
        per_servo_timeout: float = 0.006,
    ) -> Dict[int, int]:
        """Fast 50 Hz encoder read with tight per-servo timeout and fallback substitution."""
        prev_timeout = None
        has_timeout = self._ser is not None and hasattr(self._ser, "timeout")
        if has_timeout:
            prev_timeout = self._ser.timeout
            self._ser.timeout = max(0.001, float(per_servo_timeout))

        out: Dict[int, int] = {}
        try:
            for sid_raw in servo_ids:
                sid = int(sid_raw)
                val = self.read_u16(sid, REG_PRESENT_POSITION)
                if val is not None:
                    out[sid] = int(val)
                elif fallback_ticks is not None and fallback_ticks.get(sid) is not None:
                    out[sid] = int(fallback_ticks[sid])
                else:
                    out[sid] = STS_CENTER_TICKS
        finally:
            if has_timeout:
                self._ser.timeout = prev_timeout
        return out

    def read_telemetry_one(self, servo_id: int) -> Tuple[Optional[float], Optional[float]]:
        """Read ``(voltage_v, temp_c)`` for one servo in a single 2-byte read (regs 62..63)."""
        data = self.read_bytes(servo_id, REG_PRESENT_VOLTAGE, 2)
        if data is None or len(data) < 2:
            return (None, None)
        voltage_v = round(data[0] * VOLTAGE_SCALE_V, 2)
        temp_c = float(data[1])
        return (voltage_v, temp_c)


# ---------------------------------------------------------------------------
# Virtual Mock Bus for --dry-run & Unit Tests
# ---------------------------------------------------------------------------
class VirtualServoBus:
    """In-memory drop-in replacement for ``STS3215Bus`` used in ``--dry-run`` and tests."""

    def __init__(
        self,
        port: str = "virtual://dry-run",
        baudrate: int = DEFAULT_BAUDRATE,
        voltage_v: float = 12.1,
        temp_c: float = 34.0,
        online_ids: Iterable[int] = ALL_SERVO_IDS,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.voltage_v = float(voltage_v)
        self.temp_c = float(temp_c)
        self.online_ids = set(int(i) for i in online_ids)
        self.is_open: bool = False
        self.torque_enabled: bool = False
        self.torque_pct: int = DEFAULT_TORQUE_PCT
        self.acceleration: int = DEFAULT_ACCELERATION
        self.positions: Dict[int, int] = {sid: STS_CENTER_TICKS for sid in self.online_ids}
        self.last_sync_write_packet: Optional[bytes] = None
        self.sync_write_count: int = 0
        self.sync_write_history: List[Dict[int, int]] = []
        self.torque_events: List[bool] = []
        self.midpoint_zeroed_ids: List[int] = []
        self.per_servo_torque: Dict[int, bool] = {sid: False for sid in self.online_ids}

    def open(self) -> None:
        self.is_open = True

    def close(self) -> None:
        self.is_open = False

    def __enter__(self) -> "VirtualServoBus":
        self.open()
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def ping(self, servo_id: int) -> bool:
        return int(servo_id) in self.online_ids

    def scan(self, id_range: Sequence[int] = ALL_SERVO_IDS) -> List[int]:
        return [int(sid) for sid in id_range if int(sid) in self.online_ids]

    def set_torque(self, servo_id: int, enabled: bool) -> bool:
        sid = int(servo_id)
        if sid not in self.online_ids:
            return False
        self.per_servo_torque[sid] = bool(enabled)
        return True

    def zero_midpoint_eeprom(
        self,
        servo_id: int,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> Optional[int]:
        del sleep_fn
        sid = int(servo_id)
        if sid not in self.online_ids:
            return None
        self.per_servo_torque[sid] = False
        self.positions[sid] = STS_CENTER_TICKS
        self.midpoint_zeroed_ids.append(sid)
        return STS_CENTER_TICKS

    def read_u16(self, servo_id: int, address: int) -> Optional[int]:
        sid = int(servo_id)
        if sid not in self.online_ids:
            return None
        if address == REG_PRESENT_POSITION:
            return self.positions.get(sid)
        return None

    def set_torque_all(
        self,
        enabled: bool,
        servo_ids: Sequence[int] = ALL_SERVO_IDS,
    ) -> None:
        del servo_ids
        self.torque_enabled = bool(enabled)
        self.torque_events.append(self.torque_enabled)

    def configure_runtime_limits(
        self,
        torque_pct: int = DEFAULT_TORQUE_PCT,
        acceleration: int = DEFAULT_ACCELERATION,
        servo_ids: Sequence[int] = ALL_SERVO_IDS,
    ) -> None:
        del servo_ids
        self.torque_pct = int(torque_pct)
        self.acceleration = int(acceleration)

    def sync_write_positions(self, id_to_ticks: Mapping[int, int]) -> bytes:
        clamped = {int(sid): max(0, min(4095, int(t))) for sid, t in id_to_ticks.items()}
        pkt = build_sync_write_packet(
            REG_GOAL_POSITION,
            {sid: u16_to_le(ticks) for sid, ticks in clamped.items()},
        )
        self.last_sync_write_packet = pkt
        self.sync_write_count += 1
        self.sync_write_history.append(clamped)
        for sid, ticks in clamped.items():
            if sid in self.online_ids:
                self.positions[sid] = ticks
        return pkt

    def read_present_positions(
        self,
        servo_ids: Sequence[int] = ALL_SERVO_IDS,
    ) -> Dict[int, Optional[int]]:
        return {
            int(sid): self.positions.get(int(sid)) if int(sid) in self.online_ids else None
            for sid in servo_ids
        }

    def read_present_positions_fast(
        self,
        servo_ids: Sequence[int] = ALL_SERVO_IDS,
        fallback_ticks: Optional[Mapping[int, int]] = None,
        per_servo_timeout: float = 0.006,
    ) -> Dict[int, int]:
        """Drop-in fast encoder read matching ``STS3215Bus.read_present_positions_fast``."""
        del per_servo_timeout
        out: Dict[int, int] = {}
        for sid_raw in servo_ids:
            sid = int(sid_raw)
            if sid in self.online_ids and self.positions.get(sid) is not None:
                out[sid] = int(self.positions[sid])
            elif fallback_ticks is not None and fallback_ticks.get(sid) is not None:
                out[sid] = int(fallback_ticks[sid])
            else:
                out[sid] = STS_CENTER_TICKS
        return out

    def read_telemetry_one(self, servo_id: int) -> Tuple[Optional[float], Optional[float]]:
        if int(servo_id) not in self.online_ids:
            return (None, None)
        return (self.voltage_v, self.temp_c)


# ---------------------------------------------------------------------------
# Sim-to-Real Calibration Map (24-DOF with seamless 18->24 Hexapod import)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class JointCalibration:
    servo_id: int
    leg: str
    joint: str
    q_index: int
    zero_tick: int
    dir_sign: int
    cal_pose_deg: float

    @property
    def cal_pose_rad(self) -> float:
        return math.radians(self.cal_pose_deg)


class CalibrationMap:
    """Maps 24-DOF sim joint radians <-> STS3215 encoder ticks using ``calibration.json``.

    Seamlessly imports existing 18-servo hexapod ``calibration.json`` files (preserving
    IDs 1..18 in either ``joints`` or ``servos`` schema) and populates default center
    calibrations for the 6 front crab-claw servos (IDs 19..24).
    """

    def __init__(
        self,
        joints: Sequence[JointCalibration],
        loaded_from_file: bool = False,
        source_path: Optional[Path] = None,
        warnings: Optional[Sequence[str]] = None,
    ) -> None:
        self.joints: Tuple[JointCalibration, ...] = tuple(sorted(joints, key=lambda j: j.q_index))
        self.by_servo_id: Dict[int, JointCalibration] = {j.servo_id: j for j in self.joints}
        self.servos: Dict[int, JointCalibration] = self.by_servo_id
        self.by_joint_key: Dict[str, JointCalibration] = {
            f"joint_{j.leg}_{j.joint}": j for j in self.joints
        }
        self.loaded_from_file: bool = loaded_from_file
        self.source_path: Optional[Path] = source_path
        self.warnings: List[str] = list(warnings) if warnings else []

    def get(self, servo_id: int) -> Optional[JointCalibration]:
        """Return ``JointCalibration`` for ``servo_id`` (1..24), or None if absent."""
        return self.by_servo_id.get(int(servo_id))

    @classmethod
    def default(cls, warning: Optional[str] = None) -> "CalibrationMap":
        """Create a fallback CalibrationMap centered at 2048 ticks for all 24 joints."""
        joints: List[JointCalibration] = []
        for slot in SERVO_SLOTS:
            spec = JOINT_SIM_TO_REAL[slot.joint]
            joints.append(
                JointCalibration(
                    servo_id=slot.servo_id,
                    leg=slot.leg,
                    joint=slot.joint,
                    q_index=slot.q_index,
                    zero_tick=STS_CENTER_TICKS,
                    dir_sign=spec.dir_sign,
                    cal_pose_deg=spec.cal_pose_deg,
                )
            )
        warns = [warning] if warning else []
        return cls(joints=joints, loaded_from_file=False, source_path=None, warnings=warns)

    @classmethod
    def from_file(cls, path: str | Path) -> "CalibrationMap":
        """Load 24-servo ``calibration.json`` OR import a legacy 18-servo hexapod file.

        Supports both:
          - ``{"joints": {"joint_FL_coxa": {"servo_id": 1, "zero_tick": ...}, ...}}``
          - ``{"servos": {"1": {"zero_tick": ..., "dir_sign": ...}, ...}}``

        Missing servo entries (such as claw IDs 19..24 when importing an 18-servo
        hexapod calibration file) are filled with canonical defaults and logged in
        ``warnings``. Falls back safely to ``zero_tick=2048`` if the file is missing.
        """
        p = Path(path)
        if not p.exists():
            return cls.default(
                warning=(
                    f"Calibration file not found at {p}; falling back to default zero_tick=2048 "
                    "for all 24 servos. Run `./calibrate.sh` for exact zeroing."
                )
            )

        raw = json.loads(p.read_text(encoding="utf-8"))
        joints_obj = raw.get("joints") if isinstance(raw, dict) else None
        servos_obj = raw.get("servos") if isinstance(raw, dict) else None

        if not isinstance(joints_obj, dict) and not isinstance(servos_obj, dict):
            raise ValueError(
                f"Invalid calibration.json format in {p}: missing 'joints' or 'servos' mapping"
            )

        by_id_lookup: Dict[int, Mapping] = {}
        if isinstance(servos_obj, dict):
            for k, v in servos_obj.items():
                if isinstance(v, Mapping):
                    try:
                        by_id_lookup[int(k)] = v
                    except (TypeError, ValueError):
                        pass
        if isinstance(joints_obj, dict):
            for v in joints_obj.values():
                if isinstance(v, Mapping) and "servo_id" in v:
                    try:
                        by_id_lookup.setdefault(int(v["servo_id"]), v)
                    except (TypeError, ValueError):
                        pass

        joints: List[JointCalibration] = []
        warnings: List[str] = []
        for slot in SERVO_SLOTS:
            spec = JOINT_SIM_TO_REAL[slot.joint]
            entry: Optional[Mapping] = None
            if isinstance(joints_obj, dict):
                entry = joints_obj.get(slot.joint_key)
            if entry is None:
                entry = by_id_lookup.get(slot.servo_id)

            if entry is None:
                warnings.append(
                    f"Missing '{slot.joint_key}' (ID {slot.servo_id}) in {p}; using default zero_tick=2048."
                )
                joints.append(
                    JointCalibration(
                        servo_id=slot.servo_id,
                        leg=slot.leg,
                        joint=slot.joint,
                        q_index=slot.q_index,
                        zero_tick=STS_CENTER_TICKS,
                        dir_sign=spec.dir_sign,
                        cal_pose_deg=spec.cal_pose_deg,
                    )
                )
            else:
                zt = entry.get("zero_tick", entry.get("center_tick", STS_CENTER_TICKS))
                joints.append(
                    JointCalibration(
                        servo_id=int(entry.get("servo_id", slot.servo_id)),
                        leg=str(entry.get("leg", slot.leg)),
                        joint=str(entry.get("joint", slot.joint)),
                        q_index=slot.q_index,
                        zero_tick=int(zt),
                        dir_sign=int(entry.get("dir_sign", spec.dir_sign)),
                        cal_pose_deg=float(entry.get("cal_pose_deg", spec.cal_pose_deg)),
                    )
                )

        return cls(joints=joints, loaded_from_file=True, source_path=p, warnings=warnings)

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationMap":
        """Alias for ``from_file(path)``."""
        return cls.from_file(path)

    def angles_rad_to_ticks(self, q24: Sequence[float]) -> Dict[int, int]:
        """Convert 24-DOF sim angles (LIMB_CONFIGS order) to ``{servo_id: tick}``."""
        if len(q24) != NUM_SERVOS:
            raise ValueError(f"Expected {NUM_SERVOS} joint angles, got {len(q24)}")
        out: Dict[int, int] = {}
        for j in self.joints:
            q_rad = float(q24[j.q_index])
            ticks = round(j.zero_tick + j.dir_sign * (q_rad - j.cal_pose_rad) * TICKS_PER_RAD)
            out[j.servo_id] = max(0, min(4095, int(ticks)))
        return out

    def ticks_to_angles_rad(self, id_to_ticks: Mapping[int, int]) -> List[float]:
        """Convert ``{servo_id: tick}`` back to 24-DOF sim joint angles (rad)."""
        q = [0.0] * NUM_SERVOS
        for j in self.joints:
            tick = id_to_ticks.get(j.servo_id, j.zero_tick)
            q[j.q_index] = j.cal_pose_rad + j.dir_sign * (float(tick) - float(j.zero_tick)) / TICKS_PER_RAD
        return q

    def calibration_pose_ticks(self) -> Dict[int, int]:
        """Return ``{servo_id: zero_tick}`` corresponding to the flat-bench Calibration Pose."""
        return {j.servo_id: j.zero_tick for j in self.joints}
