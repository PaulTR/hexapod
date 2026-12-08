"""Headless Linux ``evdev`` Xbox Series X gamepad driver + SSH keyboard fallback.

Imports ``evdev`` lazily inside ``XboxControllerReader`` so the module, ``AxisMapper``,
``ControllerState``, and ``KeyboardControllerReader`` work cleanly on macOS and in
unit tests without Linux ``evdev`` installed.

Controls (24-DOF 6-Leg + Dual-Claw Crab Robot):
- ``Menu``     : Arm & smoothly stand into 6-leg tripod stance + front claws ready
- ``B``        : Emergency Stop (Torque OFF immediately — overrides all modifiers!)
- ``A/X/Y``    : Tripod (default) / Ripple / Wave walking gaits
- ``View``     : Toggle Pose showcase / Stand
- ``D-Pad``    : Left/Right = Speed Down/Up, Up/Down = Body Height Up/Down
- ``LT / RT``  : Proportional Left (``CL``) / Right (``CR``) claw pinch
- ``Hold LB``  : Claw Aim Mode (sticks aim CL/CR yaw & pitch; held on release!
                 Double-tap ``LB`` or ``LB + View`` to recenter claws)
- ``Hold RB``  : Crab Tricks (``RB + A/X/Y/View`` -> Claw Clack / Threat Display / Dance / Scoop & Lift)

Stick Sign Convention (Consistent Across All Axes):
- Raw axis minimum maps to ``-1.0``, center to ``0.0``, maximum to ``+1.0``:
  * ``lx``: ``-1.0`` = Left,  ``+1.0`` = Right
  * ``ly``: ``-1.0`` = Up,    ``+1.0`` = Down
  * ``rx``: ``-1.0`` = Left,  ``+1.0`` = Right
  * ``ry``: ``-1.0`` = Up,    ``+1.0`` = Down
- Triggers ``lt``, ``rt`` map to ``[0.0, 1.0]``.
- D-pad ``hat_x``, ``hat_y`` are in ``{-1, 0, +1}``.
"""

from __future__ import annotations

import copy
import select
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

# ---------------------------------------------------------------------------
# Linux input-event-codes.h Numeric Constants (Zero evdev Import Required)
# ---------------------------------------------------------------------------
EV_KEY = 0x01
EV_ABS = 0x03

# Absolute axes
ABS_X = 0x00
ABS_Y = 0x01
ABS_Z = 0x02
ABS_RX = 0x03
ABS_RY = 0x04
ABS_RZ = 0x05
ABS_GAS = 0x09
ABS_BRAKE = 0x0A
ABS_HAT0X = 0x10
ABS_HAT0Y = 0x11

# Buttons (Linux kernel input-event-codes.h)
BTN_A = 0x130
BTN_SOUTH = BTN_A
BTN_B = 0x131
BTN_EAST = BTN_B
BTN_X = 0x133
BTN_NORTH = BTN_X
BTN_Y = 0x134
BTN_WEST = BTN_Y
BTN_TL = 0x136       # Left bumper (LB — held modifier for Claw Aim Mode)
BTN_TR = 0x137       # Right bumper (RB — held modifier for Crab Tricks)
BTN_SELECT = 0x13A   # View button (xpad / xpadneo)
BTN_START = 0x13B    # Menu button
KEY_MENU = 0x8B      # Menu fallback on some BLE firmwares
KEY_BACK = 0x9E      # View button on native hid-generic BLE

DEFAULT_DEADZONE: float = 0.14

# Standard (unmodified) face/system buttons:
# A = Tripod (default), X = Ripple, Y = Wave, View = Pose/Stand, Menu = Arm, B = E-Stop.
# D-Pad Left/Right = Speed Down/Up, D-Pad Up/Down = Body Height Up/Down.
BUTTON_ACTION_MAP: Dict[int, str] = {
    BTN_START: "arm",
    KEY_MENU: "arm",
    BTN_B: "estop",
    BTN_A: "gait_tripod",
    BTN_X: "gait_ripple",
    BTN_Y: "gait_wave",
    BTN_SELECT: "toggle_pose",
    KEY_BACK: "toggle_pose",
}

# Right-bumper crab trick combos (hold RB + press face button; B always stays E-Stop!)
TRICK_COMBO_ACTION_MAP: Dict[int, str] = {
    BTN_A: "trick_claw_clack",
    BTN_X: "trick_threat_display",
    BTN_Y: "trick_dance",
    BTN_SELECT: "trick_scoop_lift",
    KEY_BACK: "trick_scoop_lift",
}

# Left-bumper claw-aim helper combos (hold LB + View to recenter both claws to ready pose)
CLAW_RESET_BUTTONS = (BTN_SELECT, KEY_BACK)


@dataclass
class ControllerState:
    """Thread-safe snapshot of controller axes, bumpers, D-pad, connection status, and events."""

    connected: bool = False
    device_name: str = ""
    profile: str = ""
    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    lt: float = 0.0
    rt: float = 0.0
    lb: bool = False
    rb: bool = False
    hat_x: int = 0
    hat_y: int = 0
    events: List[str] = field(default_factory=list)

    def zero_axes(self) -> None:
        self.lx = 0.0
        self.ly = 0.0
        self.rx = 0.0
        self.ry = 0.0
        self.lt = 0.0
        self.rt = 0.0
        self.lb = False
        self.rb = False
        self.hat_x = 0
        self.hat_y = 0

    def pop_events(self) -> List[str]:
        out = list(self.events)
        self.events.clear()
        return out


def _extract_minmax(info: Any) -> Tuple[int, int]:
    """Extract ``(min_val, max_val)`` from either a tuple or an ``evdev.AbsInfo`` object."""
    if hasattr(info, "min") and hasattr(info, "max"):
        return (int(info.min), int(info.max))
    return (int(info[0]), int(info[1]))


class AxisMapper:
    """Pure, unit-testable axis & button mapper across Linux Xbox controller profiles.

    Automatically detects:
    - ``xpad`` / ``xpadneo`` (wired USB-C or xpadneo Bluetooth):
      Left stick ``ABS_X``/``ABS_Y``, Right stick ``ABS_RX``/``ABS_RY``,
      Triggers ``ABS_Z``/``ABS_RZ``, D-pad ``ABS_HAT0X``/``ABS_HAT0Y``.
    - ``hid-generic`` (native BLE Xbox Series X without xpadneo):
      Left stick ``ABS_X``/``ABS_Y``, Right stick ``ABS_Z``/``ABS_RZ``,
      Triggers ``ABS_BRAKE``/``ABS_GAS``, D-pad ``ABS_HAT0X``/``ABS_HAT0Y``.
    """

    def __init__(
        self,
        abs_caps: Mapping[int, Any],
        deadzone: float = DEFAULT_DEADZONE,
    ) -> None:
        self.deadzone: float = float(deadzone)
        self.ranges: Dict[int, Tuple[int, int]] = {
            int(code): _extract_minmax(info) for code, info in abs_caps.items()
        }

        has_rx_ry = (ABS_RX in self.ranges) and (ABS_RY in self.ranges)
        has_brake_gas = (ABS_BRAKE in self.ranges) or (ABS_GAS in self.ranges)

        if has_rx_ry:
            self.profile: str = "xpad"
            self.lx_code: Optional[int] = ABS_X if ABS_X in self.ranges else None
            self.ly_code: Optional[int] = ABS_Y if ABS_Y in self.ranges else None
            self.rx_code: Optional[int] = ABS_RX
            self.ry_code: Optional[int] = ABS_RY
            self.lt_code: Optional[int] = (
                ABS_Z if ABS_Z in self.ranges else (ABS_BRAKE if ABS_BRAKE in self.ranges else None)
            )
            self.rt_code: Optional[int] = (
                ABS_RZ if ABS_RZ in self.ranges else (ABS_GAS if ABS_GAS in self.ranges else None)
            )
        elif has_brake_gas:
            self.profile = "hid-generic"
            self.lx_code = ABS_X if ABS_X in self.ranges else None
            self.ly_code = ABS_Y if ABS_Y in self.ranges else None
            self.rx_code = ABS_Z if ABS_Z in self.ranges else None
            self.ry_code = ABS_RZ if ABS_RZ in self.ranges else None
            self.lt_code = ABS_BRAKE if ABS_BRAKE in self.ranges else None
            self.rt_code = ABS_GAS if ABS_GAS in self.ranges else None
        else:
            self.profile = "standard"
            self.lx_code = ABS_X if ABS_X in self.ranges else None
            self.ly_code = ABS_Y if ABS_Y in self.ranges else None
            self.rx_code = ABS_RX if ABS_RX in self.ranges else None
            self.ry_code = ABS_RY if ABS_RY in self.ranges else None
            self.lt_code = ABS_Z if ABS_Z in self.ranges else None
            self.rt_code = ABS_RZ if ABS_RZ in self.ranges else None

        self._prev_hat_x: int = 0
        self._prev_hat_y: int = 0

    def normalize_stick(
        self,
        raw: int,
        min_val: int,
        max_val: int,
        deadzone: Optional[float] = None,
    ) -> float:
        """Normalize raw stick axis to ``[-1.0, +1.0]`` with smooth deadzone rescaling."""
        dz = self.deadzone if deadzone is None else float(deadzone)
        span = float(max_val - min_val)
        if span <= 0.0:
            return 0.0
        center = 0.5 * (min_val + max_val)
        half = 0.5 * span
        norm = (float(raw) - center) / half
        norm = max(-1.0, min(1.0, norm))
        mag = abs(norm)
        if mag <= dz:
            return 0.0
        if dz >= 1.0:
            return 0.0
        scaled = (mag - dz) / (1.0 - dz)
        return scaled if norm > 0.0 else -scaled

    @staticmethod
    def normalize_trigger(raw: int, min_val: int, max_val: int) -> float:
        """Normalize raw trigger axis to ``[0.0, 1.0]``."""
        span = float(max_val - min_val)
        if span <= 0.0:
            return 0.0
        norm = (float(raw) - float(min_val)) / span
        return max(0.0, min(1.0, norm))

    def process_event(
        self,
        ev_type: int,
        code: int,
        value: int,
        state: ControllerState,
    ) -> Optional[str]:
        """Apply one raw ``evdev`` event to ``state``; returns edge-triggered action if any."""
        if ev_type == EV_ABS:
            if code == self.lx_code and code in self.ranges:
                lo, hi = self.ranges[code]
                state.lx = self.normalize_stick(value, lo, hi)
                return None
            if code == self.ly_code and code in self.ranges:
                lo, hi = self.ranges[code]
                state.ly = self.normalize_stick(value, lo, hi)
                return None
            if code == self.rx_code and code in self.ranges:
                lo, hi = self.ranges[code]
                state.rx = self.normalize_stick(value, lo, hi)
                return None
            if code == self.ry_code and code in self.ranges:
                lo, hi = self.ranges[code]
                state.ry = self.normalize_stick(value, lo, hi)
                return None
            if code == self.lt_code and code in self.ranges:
                lo, hi = self.ranges[code]
                state.lt = self.normalize_trigger(value, lo, hi)
                return None
            if code == self.rt_code and code in self.ranges:
                lo, hi = self.ranges[code]
                state.rt = self.normalize_trigger(value, lo, hi)
                return None
            if code == ABS_HAT0X:
                hat_x = -1 if value < 0 else (1 if value > 0 else 0)
                state.hat_x = hat_x
                action: Optional[str] = None
                if hat_x == -1 and self._prev_hat_x != -1:
                    action = "speed_down"
                elif hat_x == 1 and self._prev_hat_x != 1:
                    action = "speed_up"
                self._prev_hat_x = hat_x
                if action is not None:
                    state.events.append(action)
                return action
            if code == ABS_HAT0Y:
                hat_y = -1 if value < 0 else (1 if value > 0 else 0)
                state.hat_y = hat_y
                action = None
                if hat_y == -1 and self._prev_hat_y != -1:
                    action = "height_up"
                elif hat_y == 1 and self._prev_hat_y != 1:
                    action = "height_down"
                self._prev_hat_y = hat_y
                if action is not None:
                    state.events.append(action)
                return action
            return None

        if ev_type == EV_KEY:
            # LB / RB are held modifier buttons (Claw Aim Mode / Crab Tricks)
            if code == BTN_TL:
                if value in (0, 1):
                    state.lb = bool(value)
                return None
            if code == BTN_TR:
                if value in (0, 1):
                    state.rb = bool(value)
                return None
            if value == 1:
                if code == BTN_B:
                    action = "estop"
                elif state.rb and code in TRICK_COMBO_ACTION_MAP:
                    action = TRICK_COMBO_ACTION_MAP[code]
                elif state.lb and code in CLAW_RESET_BUTTONS:
                    action = "claws_reset"
                else:
                    action = BUTTON_ACTION_MAP.get(code)
                if action is not None:
                    state.events.append(action)
                    return action
        return None


# ---------------------------------------------------------------------------
# Background Linux evdev Xbox Series X Reader (Auto-Discovery & Reconnect)
# ---------------------------------------------------------------------------
class XboxControllerReader:
    """Background daemon thread reading an Xbox Series X controller via Linux ``evdev``."""

    _PREFERRED_KEYWORDS = ("xbox", "x-box", "microsoft", "gamepad", "controller")

    def __init__(
        self,
        deadzone: float = DEFAULT_DEADZONE,
        reconnect_interval_s: float = 1.0,
    ) -> None:
        self.deadzone = float(deadzone)
        self.reconnect_interval_s = float(reconnect_interval_s)
        self._lock = threading.Lock()
        self._state = ControllerState()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.quit_requested: bool = False

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="xbox-evdev-reader",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def __enter__(self) -> "XboxControllerReader":
        self.start()
        return self

    def __exit__(self, *args) -> None:
        self.stop()

    def poll(self) -> ControllerState:
        """Return a snapshot copy of ``ControllerState`` and drain pending button events."""
        with self._lock:
            snap = copy.copy(self._state)
            snap.events = list(self._state.events)
            self._state.events.clear()
            return snap

    def snapshot(self) -> Tuple[ControllerState, List[str]]:
        """Return ``(state_copy, drained_events)`` atomically."""
        snap = self.poll()
        return snap, list(snap.events)

    def _find_gamepad_device(self, evdev_mod: Any) -> Optional[Any]:
        best_dev = None
        best_score = -1
        try:
            paths = evdev_mod.list_devices()
        except Exception:
            return None

        for path in paths:
            try:
                dev = evdev_mod.InputDevice(path)
                caps = dev.capabilities(verbose=False)
            except Exception:
                continue

            abs_entries = caps.get(EV_ABS, [])
            key_codes = set(caps.get(EV_KEY, []))
            abs_codes = {
                (item[0] if isinstance(item, tuple) else int(item)) for item in abs_entries
            }

            if ABS_X not in abs_codes or ABS_Y not in abs_codes:
                dev.close()
                continue
            if BTN_A not in key_codes and BTN_START not in key_codes:
                dev.close()
                continue

            name_l = (dev.name or "").lower()
            score = 1
            for kw in self._PREFERRED_KEYWORDS:
                if kw in name_l:
                    score += 10
                    break
            if "xbox" in name_l:
                score += 20

            if score > best_score:
                if best_dev is not None:
                    try:
                        best_dev.close()
                    except Exception:
                        pass
                best_dev = dev
                best_score = score
            else:
                dev.close()

        return best_dev

    def _run(self) -> None:
        try:
            import evdev  # type: ignore
        except ImportError:
            with self._lock:
                self._state.connected = False
                self._state.device_name = "evdev not installed (use --keyboard)"
            return

        while not self._stop_event.is_set():
            dev = self._find_gamepad_device(evdev)
            if dev is None:
                with self._lock:
                    self._state.connected = False
                    self._state.device_name = ""
                    self._state.profile = ""
                    self._state.zero_axes()
                self._stop_event.wait(self.reconnect_interval_s)
                continue

            try:
                raw_caps = dev.capabilities(absinfo=True).get(EV_ABS, [])
                abs_map = {code: info for code, info in raw_caps}
                mapper = AxisMapper(abs_map, deadzone=self.deadzone)

                with self._lock:
                    self._state.connected = True
                    self._state.device_name = dev.name or dev.path
                    self._state.profile = mapper.profile
                    self._state.zero_axes()

                while not self._stop_event.is_set():
                    rlist, _, _ = select.select([dev.fd], [], [], 0.25)
                    if not rlist:
                        continue
                    for event in dev.read():
                        if event.type in (EV_ABS, EV_KEY):
                            with self._lock:
                                mapper.process_event(event.type, event.code, event.value, self._state)
            except OSError:
                pass
            finally:
                try:
                    dev.close()
                except Exception:
                    pass
                with self._lock:
                    self._state.connected = False
                    self._state.zero_axes()

            if not self._stop_event.is_set():
                self._stop_event.wait(self.reconnect_interval_s)


# ---------------------------------------------------------------------------
# Non-Blocking Terminal Keyboard Fallback (SSH / macOS / Bench Testing)
# ---------------------------------------------------------------------------
class KeyboardControllerReader:
    """Non-blocking terminal keyboard fallback over SSH (24-DOF 6-Leg + Dual-Claw Crab).

    Controls:
      - ``Space``     : Arm / Stand up into 6-leg tripod stance + ready claws
      - ``b`` / ``Esc``: Emergency Stop (Torque OFF)
      - ``w`` / ``s`` : Walk Forward / Backward
      - ``a`` / ``d`` : Crab Strafe Left / Right
      - ``q`` / ``e`` : Turn Left / Right
      - ``x``         : Stop walking immediately (keep armed & claw pinch)
      - ``1/2/3/4``   : Tripod / Ripple / Wave / Toggle Pose
      - ``5/6/7/8``   : Crab Tricks (Claw Clack / Threat Display / Dance / Scoop & Lift)
      - ``u`` / ``i`` : Step Left (CL) / Right (CR) claw pinch (0% -> 50% -> 100% -> 0%)
      - ``o``         : Center / open both claws back to ready pose
      - ``[`` / ``]`` : Speed down / up
      - ``r`` / ``f`` : Raise / Lower body height
      - ``Ctrl+C``    : Quit
    """

    def __init__(self, hold_timeout_s: float = 0.45) -> None:
        self.hold_timeout_s = float(hold_timeout_s)
        self._lock = threading.Lock()
        self._state = ControllerState(
            connected=True,
            device_name="Keyboard (SSH)",
            profile="keyboard",
        )
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._orig_termios: Any = None
        self._fd: Optional[int] = None
        self._axis_expiry: Dict[str, float] = {"lx": 0.0, "ly": 0.0, "rx": 0.0}
        self.quit_requested: bool = False

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        if sys.stdin.isatty():
            try:
                import termios
                import tty

                self._fd = sys.stdin.fileno()
                self._orig_termios = termios.tcgetattr(self._fd)
                tty.setcbreak(self._fd)
            except Exception:
                self._fd = None
                self._orig_termios = None

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="keyboard-reader",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._fd is not None and self._orig_termios is not None:
            try:
                import termios

                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._orig_termios)
            except Exception:
                pass
            self._orig_termios = None

    def __enter__(self) -> "KeyboardControllerReader":
        self.start()
        return self

    def __exit__(self, *args) -> None:
        self.stop()

    def feed_key(self, ch: str, now: Optional[float] = None) -> None:
        """Process a single character (public for unit tests as well as TTY reads)."""
        t = time.monotonic() if now is None else now
        with self._lock:
            if ch == "\x03":  # Ctrl+C
                self.quit_requested = True
                return
            if ch == " ":
                self._state.events.append("arm")
            elif ch in ("b", "B", "\x1b"):
                self._state.zero_axes()
                self._state.events.append("estop")
            elif ch in ("w", "W"):
                self._state.ly = -1.0
                self._axis_expiry["ly"] = t + self.hold_timeout_s
            elif ch in ("s", "S"):
                self._state.ly = 1.0
                self._axis_expiry["ly"] = t + self.hold_timeout_s
            elif ch in ("a", "A"):
                self._state.lx = -1.0
                self._axis_expiry["lx"] = t + self.hold_timeout_s
            elif ch in ("d", "D"):
                self._state.lx = 1.0
                self._axis_expiry["lx"] = t + self.hold_timeout_s
            elif ch in ("q", "Q"):
                self._state.rx = -1.0
                self._axis_expiry["rx"] = t + self.hold_timeout_s
            elif ch in ("e", "E"):
                self._state.rx = 1.0
                self._axis_expiry["rx"] = t + self.hold_timeout_s
            elif ch in ("x", "X"):
                self._state.lx = 0.0
                self._state.ly = 0.0
                self._state.rx = 0.0
                self._state.ry = 0.0
                self._axis_expiry["lx"] = 0.0
                self._axis_expiry["ly"] = 0.0
                self._axis_expiry["rx"] = 0.0
            elif ch == "1":
                self._state.events.append("gait_tripod")
            elif ch == "2":
                self._state.events.append("gait_ripple")
            elif ch == "3":
                self._state.events.append("gait_wave")
            elif ch == "4":
                self._state.events.append("toggle_pose")
            elif ch == "5":
                self._state.events.append("trick_claw_clack")
            elif ch == "6":
                self._state.events.append("trick_threat_display")
            elif ch == "7":
                self._state.events.append("trick_dance")
            elif ch == "8":
                self._state.events.append("trick_scoop_lift")
            elif ch in ("u", "U"):
                if self._state.lt < 0.25:
                    self._state.lt = 0.5
                elif self._state.lt < 0.75:
                    self._state.lt = 1.0
                else:
                    self._state.lt = 0.0
            elif ch in ("i", "I"):
                if self._state.rt < 0.25:
                    self._state.rt = 0.5
                elif self._state.rt < 0.75:
                    self._state.rt = 1.0
                else:
                    self._state.rt = 0.0
            elif ch in ("o", "O"):
                self._state.lt = 0.0
                self._state.rt = 0.0
                self._state.events.append("claws_reset")
            elif ch == "[":
                self._state.events.append("speed_down")
            elif ch == "]":
                self._state.events.append("speed_up")
            elif ch in ("r", "R"):
                self._state.events.append("height_up")
            elif ch in ("f", "F"):
                self._state.events.append("height_down")

    def poll(self) -> ControllerState:
        now = time.monotonic()
        with self._lock:
            if self._axis_expiry["lx"] and now > self._axis_expiry["lx"]:
                self._state.lx = 0.0
                self._axis_expiry["lx"] = 0.0
            if self._axis_expiry["ly"] and now > self._axis_expiry["ly"]:
                self._state.ly = 0.0
                self._axis_expiry["ly"] = 0.0
            if self._axis_expiry["rx"] and now > self._axis_expiry["rx"]:
                self._state.rx = 0.0
                self._axis_expiry["rx"] = 0.0

            snap = copy.copy(self._state)
            snap.events = list(self._state.events)
            self._state.events.clear()
            return snap

    def snapshot(self) -> Tuple[ControllerState, List[str]]:
        snap = self.poll()
        return snap, list(snap.events)

    def _run(self) -> None:
        if self._fd is None:
            return
        while not self._stop_event.is_set():
            try:
                rlist, _, _ = select.select([self._fd], [], [], 0.1)
                if not rlist:
                    continue
                ch = sys.stdin.read(1)
                if not ch:
                    continue
                self.feed_key(ch)
            except Exception:
                time.sleep(0.1)
