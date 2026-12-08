"""Verification suite for smooth measure-first stand utility (`pi/stand.py`)."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from typing import Any, List, Mapping, Tuple

import numpy as np
import pytest

from pi import servo_bus as pi_bus
from pi import stand as pi_stand

ROOT = Path(__file__).resolve().parent.parent


class RecordingVirtualServoBus(pi_bus.VirtualServoBus):
    """VirtualServoBus subclass recording strict call ordering of SYNC_WRITE vs torque."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.event_log: List[Tuple[str, Any]] = []

    def sync_write_positions(self, id_to_ticks: Mapping[int, int]) -> bytes:
        pkt = super().sync_write_positions(id_to_ticks)
        self.event_log.append(("sync_write", dict(self.sync_write_history[-1])))
        return pkt

    def set_torque_all(self, enabled: bool, servo_ids=range(1, 19)) -> None:
        super().set_torque_all(enabled, servo_ids=servo_ids)
        self.event_log.append(("torque", bool(enabled)))


@pytest.mark.parametrize(
    ("pose_name", "expected_deg_triplet"),
    [
        ("stand", (0.0, 20.0, -105.0)),
        ("cal", (0.0, 0.0, -90.0)),
    ],
)
def test_stand_script_measures_first_and_ramps_smoothly(
    pose_name: str,
    expected_deg_triplet: Tuple[float, float, float],
) -> None:
    cal = pi_bus.CalibrationMap.default()
    target_q18 = pi_stand.pose_angles_rad(pose_name)
    expected_q18 = [math.radians(d) for d in expected_deg_triplet] * 6
    assert np.allclose(target_q18, expected_q18, atol=1e-12)

    # Start VirtualServoBus at arbitrary crooked motor positions far from target
    crooked_start = {
        sid: 1400 + ((sid * 137) % 1200)
        for sid in range(1, 19)
    }
    bus = RecordingVirtualServoBus()
    bus.positions = dict(crooked_start)

    logs: List[str] = []
    sleeps: List[float] = []

    with bus:
        res = pi_stand.move_smoothly_to_pose(
            bus=bus,
            calibration=cal,
            target_q18=target_q18,
            duration_s=0.4,
            rate_hz=50.0,
            torque_pct=60,
            acceleration=30,
            sleep_fn=sleeps.append,
            output_fn=logs.append,
        )

    assert res["missing_ids"] == []
    assert res["start_ticks"] == crooked_start
    expected_target_ticks = cal.angles_rad_to_ticks(target_q18)
    assert res["target_ticks"] == expected_target_ticks
    assert res["steps"] == 20
    assert len(sleeps) == 20
    assert bus.torque_pct == 60
    assert bus.acceleration == 30

    # Critical zero-snap invariant: first SYNC_WRITE must equal measured start_ticks
    # and MUST occur strictly BEFORE set_torque_all(True).
    first_sw_idx = next(i for i, (ev, _) in enumerate(bus.event_log) if ev == "sync_write")
    first_tq_on_idx = next(i for i, (ev, val) in enumerate(bus.event_log) if ev == "torque" and val is True)
    assert first_sw_idx < first_tq_on_idx, "SYNC_WRITE of measured positions must precede torque-on!"
    assert bus.event_log[first_sw_idx][1] == crooked_start

    # Verify smooth monotonic interpolation from start_ticks -> target_ticks for every servo
    assert len(bus.sync_write_history) == 1 + res["steps"]
    assert bus.sync_write_history[0] == crooked_start
    assert bus.sync_write_history[-1] == expected_target_ticks
    assert bus.positions == expected_target_ticks

    for sid in range(1, 19):
        traj = [frame[sid] for frame in bus.sync_write_history]
        s0, s1 = crooked_start[sid], expected_target_ticks[sid]
        if s1 >= s0:
            assert all(traj[i] <= traj[i + 1] for i in range(len(traj) - 1)), f"Non-monotonic up on ID {sid}"
        else:
            assert all(traj[i] >= traj[i + 1] for i in range(len(traj) - 1)), f"Non-monotonic down on ID {sid}"

    # Verify CLI --dry-run --release exits 0 cleanly and cuts torque on exit
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "pi" / "stand.py"),
            "--dry-run",
            "--pose",
            pose_name,
            "--duration",
            "0.04",
            "--release",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, f"stand.py CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "Target pose reached." in proc.stdout
    assert "Torque OFF on all 18 servos" in proc.stdout
