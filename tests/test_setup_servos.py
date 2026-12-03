"""Tests for the Feetech STS3215 motor ID setup script and Step 1 guide integration."""

from __future__ import annotations

import json
import math
from pathlib import Path

from rich.console import Console

from hexapod.setup_servos import (
    INST_PING,
    INST_READ,
    INST_WRITE,
    JOINT_SIM_TO_REAL,
    REG_GOAL_POSITION,
    REG_ID,
    REG_LOCK,
    REG_MAX_TORQUE_LIMIT,
    REG_PRESENT_POSITION,
    STS3215Bus,
    STS_CENTER_TICKS,
    build_ping_packet,
    build_write_packet,
    hexapod_servo_slots,
    le_to_u16,
    main,
    parse_status_packet,
    run_calibrate,
    run_find_port,
    sim_rad_to_ticks,
    sts_checksum,
    ticks_to_sim_rad,
    u16_to_le,
)

ROOT = Path(__file__).resolve().parent.parent


class FakeSTS3215Serial:
    """In-memory mock half-duplex STS3215 bus simulating one or more servos."""

    def __init__(self, initial_ids: list[int] | None = None, echo: bool = True) -> None:
        self.echo = echo
        self.servos: dict[int, dict[int, int]] = {}
        for sid in initial_ids or [1]:
            self.servos[sid] = {
                REG_ID: sid,
                REG_LOCK: 1,
                REG_MAX_TORQUE_LIMIT: 1000 & 0xFF,
                REG_MAX_TORQUE_LIMIT + 1: (1000 >> 8) & 0xFF,
                REG_PRESENT_POSITION: 1500 & 0xFF,
                REG_PRESENT_POSITION + 1: (1500 >> 8) & 0xFF,
            }
        self._rx_buf = bytearray()

    def reset_input_buffer(self) -> None:
        self._rx_buf.clear()

    def flush(self) -> None:
        pass

    def _status(self, sid: int, err: int = 0, params: bytes = b"") -> bytes:
        length = len(params) + 2
        body = bytes([sid, length, err]) + params
        return b"\xff\xff" + body + bytes([sts_checksum(body)])

    def write(self, data: bytes) -> int:
        if self.echo:
            self._rx_buf.extend(data)
        if len(data) < 6 or data[:2] != b"\xff\xff":
            return len(data)
        sid = data[2]
        inst = data[4]
        params = data[5:-1]

        if sid not in self.servos:
            return len(data)
        regs = self.servos[sid]

        if inst == INST_PING:
            self._rx_buf.extend(self._status(sid))
        elif inst == INST_READ:
            addr, count = params[0], params[1]
            out = bytes(regs.get(addr + i, 0) for i in range(count))
            self._rx_buf.extend(self._status(sid, 0, out))
        elif inst == INST_WRITE:
            addr = params[0]
            payload = params[1:]
            # Enforce EEPROM lock for registers < 40 (except when writing lock itself)
            if addr < 40 and regs.get(REG_LOCK, 1) != 0:
                self._rx_buf.extend(self._status(sid, 0))
                return len(data)
            for i, b in enumerate(payload):
                regs[addr + i] = b
            # If ID changed, move servo entry to new ID
            if addr == REG_ID and len(payload) == 1:
                new_id = payload[0]
                if new_id != sid:
                    self.servos[new_id] = self.servos.pop(sid)
                    self._rx_buf.extend(self._status(sid, 0))
                    return len(data)
            # If Goal_Position written, update Present_Position immediately
            if addr == REG_GOAL_POSITION and len(payload) == 2:
                regs[REG_PRESENT_POSITION] = payload[0]
                regs[REG_PRESENT_POSITION + 1] = payload[1]
            self._rx_buf.extend(self._status(sid, 0))
        return len(data)

    def read(self, n: int) -> bytes:
        out = bytes(self._rx_buf[:n])
        del self._rx_buf[:n]
        return out

    def close(self) -> None:
        pass


def test_sts3215_packet_encoding_matches_datasheet_examples() -> None:
    # Datasheet Example A: Unlock EEPROM (Lock=0 at 0x37) on ID 5 -> FF FF 05 04 03 37 00 BC
    pkt_unlock = build_write_packet(5, REG_LOCK, [0])
    assert pkt_unlock == bytes.fromhex("FF FF 05 04 03 37 00 BC")

    # Max_Torque=1000 (0x03E8 LE -> E8 03) at 0x10 on ID 5: sum = 0x05+0x05+0x03+0x10+0xE8+0x03 = 0x108 -> ~0x08 = 0xF7
    pkt_torque = build_write_packet(5, REG_MAX_TORQUE_LIMIT, u16_to_le(1000))
    assert pkt_torque == bytes.fromhex("FF FF 05 05 03 10 E8 03 F7")

    # Datasheet Example C: Goal_Position=2048 (0x0800 LE -> 00 08) at 0x2A on ID 5 -> FF FF 05 05 03 2A 00 08 C0
    pkt_center = build_write_packet(5, REG_GOAL_POSITION, u16_to_le(STS_CENTER_TICKS))
    assert pkt_center == bytes.fromhex("FF FF 05 05 03 2A 00 08 C0")

    # Ping packet on ID 1
    assert build_ping_packet(1) == bytes.fromhex("FF FF 01 02 01 FB")
    assert le_to_u16(*u16_to_le(2048)) == 2048

    # Status parser skips leading garbage and verifies checksum
    status = bytes.fromhex("AA BB FF FF 07 04 00 00 08 EC")
    parsed = parse_status_packet(status)
    assert parsed == (7, 0, b"\x00\x08")


def test_hexapod_servo_slots_complete() -> None:
    slots = hexapod_servo_slots()
    assert [s.servo_id for s in slots] == list(range(1, 19))
    assert sum(1 for s in slots if s.bus_port == 1) == 9
    assert sum(1 for s in slots if s.bus_port == 2) == 9


def test_configure_motor_flashes_id_torque_and_centers() -> None:
    mock = FakeSTS3215Serial(initial_ids=[1], echo=True)
    with STS3215Bus(port="mock", serial_obj=mock) as bus:
        assert bus.scan(range(1, 19)) == [1]
        res = bus.configure_motor(
            current_id=1,
            target_id=14,
            torque_pct=60,
            center=True,
            sleep_fn=lambda _: None,
        )
        assert res["previous_id"] == 1
        assert res["target_id"] == 14
        assert res["torque_limit_raw"] == 600
        assert res["present_position"] == 2048
        assert bus.ping(14) is True
        assert bus.ping(1) is False
        assert bus.read_u16(14, REG_MAX_TORQUE_LIMIT) == 600
        assert mock.servos[14][REG_LOCK] == 1


def test_configure_motor_zero_raw_tick_option() -> None:
    mock = FakeSTS3215Serial(initial_ids=[1], echo=True)
    with STS3215Bus(port="mock", serial_obj=mock) as bus:
        res = bus.configure_motor(
            current_id=1,
            target_id=7,
            torque_pct=60,
            center=True,
            target_position=0,
            sleep_fn=lambda _: None,
        )
        assert res["target_id"] == 7
        assert res["target_position"] == 0
        assert res["present_position"] == 0
        assert bus.ping(7) is True
        assert bus.read_u16(7, REG_PRESENT_POSITION) == 0


def test_cli_dry_run_zero_and_find_port() -> None:
    assert main(["--dry-run"]) == 0
    assert main(["--dry-run", "--id", "7"]) == 0
    assert main(["--dry-run", "--id", "7", "--zero"]) == 0
    assert main(["--dry-run", "--id", "7", "--position", "0"]) == 0

    fake_ports = [
        {"device": "/dev/cu.usbmodem58370531011", "description": "USB Single Serial", "hwid": "USB VID:PID=1A86:55D3"},
    ]
    assert run_find_port(Console(quiet=True), ports_fn=lambda: fake_ports) == 0
    assert run_find_port(Console(quiet=True), ports_fn=lambda: []) == 1


def test_sim_to_real_tick_conversion_and_signs() -> None:
    # Calibration pose maps to exact zero_tick (2048)
    assert sim_rad_to_ticks("coxa", math.radians(0.0), 2048) == 2048
    assert sim_rad_to_ticks("femur", math.radians(0.0), 2048) == 2048
    assert sim_rad_to_ticks("tibia", math.radians(-90.0), 2048) == 2048

    # Sign checks: coxa=-1 (+q CCW -> decreasing ticks), femur=+1 (+q UP -> increasing ticks), tibia=+1 (-q DOWN -> decreasing ticks)
    assert JOINT_SIM_TO_REAL["coxa"].dir_sign == -1
    assert JOINT_SIM_TO_REAL["femur"].dir_sign == +1
    assert JOINT_SIM_TO_REAL["tibia"].dir_sign == +1
    assert sim_rad_to_ticks("coxa", math.radians(30.0), 2048) < 2048
    assert sim_rad_to_ticks("femur", math.radians(20.0), 2048) == 2276
    assert sim_rad_to_ticks("tibia", math.radians(-105.0), 2048) == 1877

    # Round-trip accuracy within 0.05 deg (half a tick)
    for joint, deg in (("coxa", -35.0), ("femur", 42.5), ("tibia", -122.0)):
        q_in = math.radians(deg)
        ticks = sim_rad_to_ticks(joint, q_in, zero_tick=2063)
        q_out = ticks_to_sim_rad(joint, ticks, zero_tick=2063)
        assert abs(math.degrees(q_out - q_in)) < 0.06


def test_run_calibrate_saves_valid_json(tmp_path: Path) -> None:
    mock = FakeSTS3215Serial(initial_ids=list(range(1, 19)), echo=True)
    # Place every servo slightly off 2048 (realistic +/- 3 deg spline offset)
    for sid in range(1, 19):
        pos = 2048 + ((sid % 5) - 2) * 15
        mock.servos[sid][REG_PRESENT_POSITION] = pos & 0xFF
        mock.servos[sid][REG_PRESENT_POSITION + 1] = (pos >> 8) & 0xFF

    cal_path = tmp_path / "calibration.json"
    with STS3215Bus(port="mock", serial_obj=mock) as bus:
        rc = run_calibrate(bus, Console(quiet=True), output_path=cal_path, non_interactive=True)
    assert rc == 0
    assert cal_path.exists()
    data = json.loads(cal_path.read_text(encoding="utf-8"))
    assert len(data["joints"]) == 18
    assert data["calibration_pose_deg"] == {"coxa": 0.0, "femur": 0.0, "tibia": -90.0}
    assert data["joints"]["joint_FL_coxa"]["dir_sign"] == -1
    assert data["joints"]["joint_FL_femur"]["dir_sign"] == 1
    assert data["joints"]["joint_FL_tibia"]["cal_pose_deg"] == -90.0


def test_assembly_guide_step1_standalone_script_and_live_usb_port_input() -> None:
    html = (ROOT / "dist" / "assembly_guide" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "dist" / "assembly_guide" / "app.js").read_text(encoding="utf-8")
    css = (ROOT / "dist" / "assembly_guide" / "styles.css").read_text(encoding="utf-8")
    bom = (ROOT / "BOM_AND_PRINT_GUIDE.md").read_text(encoding="utf-8")
    setup_py = (ROOT / "hexapod" / "setup_servos.py").read_text(encoding="utf-8")

    # Standalone zero-LeRobot script + port discovery + live USB port input widget
    assert "hexapod-setup-servos" in js
    assert "--find-port" in js and "--zero" in js and "--calibrate" in js
    assert "usb-port-input" in js and "usb-motor-id" in js
    assert "{{PORT}}" in js and "formatCommandCode" in js
    assert ".usb-port-bar" in css and ".usb-port-input" in css
    assert "dir_sign" in html and "calibration.json" in html
    assert "hexapod-setup-servos" in bom and "--find-port" in bom and "--calibrate" in bom

    # Zero LeRobot dependencies / instructions remaining in setup script, guide JS, or BOM
    for text, label in ((setup_py, "setup_servos.py"), (js, "app.js"), (bom, "BOM_AND_PRINT_GUIDE.md")):
        assert "configure_motor.py" not in text, f"Stale configure_motor.py reference in {label}"
        assert "FeetechMotorsBus" not in text, f"Stale FeetechMotorsBus reference in {label}"
        assert "lerobot-find-port" not in text, f"Stale lerobot-find-port reference in {label}"
        assert "lerobot-setup-motors" not in text, f"Stale lerobot-setup-motors reference in {label}"
