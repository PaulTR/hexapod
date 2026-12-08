#!/usr/bin/env python3
"""Friendly interactive Xbox Series X controller diagnostic for the 24-DOF Crab Robot (Pi 5).

Shows detected controller name, active Linux driver profile (xpad / hid-generic),
connection status, live analog stick bars, trigger values (LT/RT claw pinch),
LB/RB modifier states, D-pad, and the last button pressed. Press Ctrl+C to exit.

Usage:
    python3 test_controller.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

if not __package__:
    _HERE = str(Path(__file__).resolve().parent)
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    from xbox_controller import XboxControllerReader
else:
    from .xbox_controller import XboxControllerReader

_ACTION_LABELS = {
    "arm": "Menu (ARM / Stand)",
    "estop": "B (EMERGENCY STOP)",
    "gait_tripod": "A (Tripod Gait)",
    "gait_ripple": "X (Ripple Gait)",
    "gait_wave": "Y (Wave Gait)",
    "toggle_pose": "View (Toggle Pose / Stand)",
    "claws_reset": "LB + View (Recenter Claws)",
    "speed_down": "D-Pad Left (Speed Down)",
    "speed_up": "D-Pad Right (Speed Up)",
    "height_up": "D-Pad Up (Height +)",
    "height_down": "D-Pad Down (Height -)",
    "trick_claw_clack": "RB + A (Trick: Claw Clack)",
    "trick_threat_display": "RB + X (Trick: Threat Display)",
    "trick_dance": "RB + Y (Trick: Crab Dance)",
    "trick_scoop_lift": "RB + View (Trick: Scoop & Lift)",
}


def _stick_bar(val: float, width: int = 11) -> str:
    """Render a compact ASCII bar for a value in [-1.0, +1.0]."""
    half = width // 2
    pos = int(round((max(-1.0, min(1.0, val)) + 1.0) * 0.5 * (width - 1)))
    chars = ["-"] * width
    chars[half] = "|"
    chars[pos] = "#"
    return "[" + "".join(chars) + "]"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Interactive Xbox Series X controller diagnostic for the 24-DOF Crab Robot."
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Optional auto-exit duration in seconds (default: 0 = run until Ctrl+C).",
    )
    args = parser.parse_args(argv)

    print("===================================================================")
    print("  24-DOF Crab Robot — Xbox Series X Controller Test (Ctrl+C exit)")
    print("===================================================================")
    print("Wiggle L/R sticks, squeeze LT/RT, hold LB/RB, press A/B/X/Y/D-Pad.")
    print("")

    last_action = "(none yet)"
    start_t = time.monotonic()

    with XboxControllerReader() as ctrl:
        try:
            while True:
                if args.duration > 0.0 and (time.monotonic() - start_t) >= args.duration:
                    break
                st = ctrl.poll()
                if st.events:
                    ev = st.events[-1]
                    last_action = _ACTION_LABELS.get(ev, ev)

                if st.connected:
                    status = f"CONNECTED: {st.device_name} [{st.profile}]"
                else:
                    status = "WAITING FOR XBOX CONTROLLER (Bluetooth or USB-C)..."

                mods = ("LB" if st.lb else "--") + "/" + ("RB" if st.rb else "--")
                line = (
                    f"\r{status[:40]:<40} | "
                    f"L:{_stick_bar(st.lx)}({st.lx:+.2f},{st.ly:+.2f}) "
                    f"R:{_stick_bar(st.rx)}({st.rx:+.2f},{st.ry:+.2f}) "
                    f"T:({st.lt:.1f},{st.rt:.1f}) {mods} "
                    f"Last: {last_action:<26}"
                )
                sys.stdout.write(line)
                sys.stdout.flush()
                time.sleep(0.05)
        except KeyboardInterrupt:
            pass

    print("\nController test finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
