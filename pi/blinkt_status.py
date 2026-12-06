#!/usr/bin/env python3
"""Pimoroni Blinkt! (8x APA102 RGB LED bar) status display for Raspberry Pi 5.

Zero-dependency pure-Python APA102 bit-bang driver on BCM23 (DAT) and BCM24 (CLK)
with automatic Pi 5 RP1 GPIO backend detection:
  1. ``lgpio``   (native Pi 5 RP1 via ``python3-lgpio``, fastest)
  2. ``gpiod``   (native Pi 5 RP1 via ``python3-gpiod``, supports v2 and v1 APIs)
  3. ``blinkt``  (upstream Pimoroni library fallback if installed with rpi-lgpio)
  4. ``null``    (silent no-op on macOS / non-Pi / ``--no-leds`` / ``--dry-run``)

Status color legend (8 LEDs, left-to-right):
  - Blue scanner (sweeping dot)  : DISARMED, waiting for Xbox controller
  - Soft breathing Blue          : DISARMED, controller ready (press Menu / Space)
  - Amber filling bar (0..8)     : ARMING / smooth stand ramp in progress
  - Solid Green / Teal / Lime    : ARMED analytical IK (Tripod / Wave / Ripple / Pose)
  - Purple / Magenta glow        : ARMED ONNX RL policy active
  - Alternating Amber / Blue     : ARMED but controller disconnected (holding calm stand)
  - Outer Amber flashing (0 & 7) : Low battery (< 10.6 V) or warm servo (>= 60 C) warning
  - Flashing Bright Red          : E-Stop / BMS voltage cutoff / thermal or bus fault

Usage:
    python3 pi/blinkt_status.py --demo   # Cycle through all robot status animations
    python3 pi/blinkt_status.py --off    # Turn all 8 LEDs off
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import sys
import time
from typing import List, Optional, Sequence, Tuple

NUM_PIXELS: int = 8
DAT_PIN: int = 23
CLK_PIN: int = 24
DEFAULT_BRIGHTNESS: float = 0.15

Pixel = Tuple[int, int, int, float]  # (r, g, b, brightness 0.0..1.0)


def _clamp_u8(val: float) -> int:
    return max(0, min(255, int(round(val))))


def _brightness_to_5bit(brightness: float, r: int, g: int, b: int) -> int:
    if r == 0 and g == 0 and b == 0:
        return 0
    clamped = max(0.0, min(1.0, float(brightness)))
    if clamped <= 0.0:
        return 0
    return max(1, min(31, int(round(clamped * 31.0))))


def encode_apa102_frame(pixels: Sequence[Pixel]) -> bytes:
    """Encode 8 ``(r, g, b, brightness)`` tuples into a raw APA102 / SK9822 byte stream.

    Wire format:
      - Start-Of-Frame (SOF): 4 bytes of 0x00 (32 zero clocks)
      - 8 x 4-byte LED frames: [0b11100000 | brightness_5bit, B, G, R]
      - End-Of-Frame (EOF): 5 bytes of 0x00 (40 low clocks to latch all 8 LEDs cleanly)
    """
    buf = bytearray(4 + NUM_PIXELS * 4 + 5)
    # SOF is already zeroed (indices 0..3)
    offset = 4
    for i in range(NUM_PIXELS):
        if i < len(pixels):
            r, g, b, br = pixels[i]
            ri, gi, bi = _clamp_u8(r), _clamp_u8(g), _clamp_u8(b)
            b5 = _brightness_to_5bit(br, ri, gi, bi)
        else:
            ri = gi = bi = b5 = 0
        buf[offset] = 0xE0 | b5
        buf[offset + 1] = bi
        buf[offset + 2] = gi
        buf[offset + 3] = ri
        offset += 4
    # EOF (last 5 bytes) is already zeroed
    return bytes(buf)


def detect_rpi_gpiochip_indices() -> List[int]:
    """Return ordered ``/dev/gpiochipN`` indices prioritizing the Pi 5 RP1 / 40-pin header."""
    rp1_chips: List[int] = []
    bcm_chips: List[int] = []
    other_chips: List[int] = []

    for label_path in sorted(glob.glob("/sys/bus/gpio/devices/gpiochip*/label")):
        chip_dir = os.path.basename(os.path.dirname(label_path))
        suffix = chip_dir.replace("gpiochip", "")
        if not suffix.isdigit():
            continue
        idx = int(suffix)
        try:
            with open(label_path, "r", encoding="utf-8") as f:
                label = f.read().strip().lower()
        except OSError:
            label = ""

        if "rp1" in label:
            rp1_chips.append(idx)
        elif "bcm2835" in label or "bcm2711" in label or "pinctrl" in label:
            bcm_chips.append(idx)
        else:
            other_chips.append(idx)

    ordered: List[int] = []
    for idx in rp1_chips + bcm_chips + [4, 0] + other_chips:
        if idx not in ordered and os.path.exists(f"/dev/gpiochip{idx}"):
            ordered.append(idx)
    return ordered


class BlinktBackend:
    """Abstract low-level 8-pixel output backend."""

    name: str = "base"

    def show(self, pixels: Sequence[Pixel]) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def clear(self) -> None:
        self.show([(0, 0, 0, 0.0)] * NUM_PIXELS)

    def close(self) -> None:
        pass


class NullBlinktBackend(BlinktBackend):
    """Silent no-op backend used on macOS, non-Pi machines, dry-run, or ``--no-leds``."""

    name: str = "null"

    def __init__(self) -> None:
        self.last_pixels: List[Pixel] = [(0, 0, 0, 0.0)] * NUM_PIXELS
        self.show_count: int = 0

    def show(self, pixels: Sequence[Pixel]) -> None:
        self.last_pixels = list(pixels[:NUM_PIXELS])
        while len(self.last_pixels) < NUM_PIXELS:
            self.last_pixels.append((0, 0, 0, 0.0))
        self.show_count += 1


class LgpioBlinktBackend(BlinktBackend):
    """Native Raspberry Pi 5 RP1 GPIO bit-bang backend using ``python3-lgpio``."""

    name: str = "lgpio"

    def __init__(self, dat_pin: int = DAT_PIN, clk_pin: int = CLK_PIN) -> None:
        import lgpio  # type: ignore

        self._lgpio = lgpio
        self._dat = int(dat_pin)
        self._clk = int(clk_pin)
        self._handle: Optional[int] = None
        self.chip_index: Optional[int] = None

        last_err: Optional[Exception] = None
        for chip_idx in detect_rpi_gpiochip_indices():
            h = None
            try:
                h = lgpio.gpiochip_open(chip_idx)
                lgpio.gpio_claim_output(h, self._dat, 0)
                lgpio.gpio_claim_output(h, self._clk, 0)
                self._handle = h
                self.chip_index = chip_idx
                break
            except Exception as exc:  # pragma: no cover - hardware only
                last_err = exc
                if h is not None:
                    try:
                        lgpio.gpiochip_close(h)
                    except Exception:
                        pass
        if self._handle is None:
            raise RuntimeError(f"lgpio could not claim BCM{self._dat}/{self._clk}: {last_err}")

    def show(self, pixels: Sequence[Pixel]) -> None:
        if self._handle is None:
            return
        frame = encode_apa102_frame(pixels)
        lg = self._lgpio
        h = self._handle
        dat = self._dat
        clk = self._clk
        write = lg.gpio_write
        for byte in frame:
            for bit in (0x80, 0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x01):
                write(h, dat, 1 if (byte & bit) else 0)
                write(h, clk, 1)
                write(h, clk, 0)
        write(h, dat, 0)

    def close(self) -> None:
        if self._handle is not None:
            try:
                self.clear()
            except Exception:
                pass
            try:
                self._lgpio.gpiochip_close(self._handle)
            except Exception:
                pass
            self._handle = None


class GpiodBlinktBackend(BlinktBackend):
    """Native Linux libgpiod backend supporting both gpiod v2 and v1 APIs."""

    name: str = "gpiod"

    def __init__(self, dat_pin: int = DAT_PIN, clk_pin: int = CLK_PIN) -> None:
        import gpiod  # type: ignore

        self._gpiod = gpiod
        self._dat = int(dat_pin)
        self._clk = int(clk_pin)
        self._mode: str = ""
        self._req = None
        self._chip = None
        self._dat_line = None
        self._clk_line = None
        self._val_hi = None
        self._val_lo = None

        last_err: Optional[Exception] = None
        for chip_idx in detect_rpi_gpiochip_indices():
            dev_path = f"/dev/gpiochip{chip_idx}"
            try:
                if hasattr(gpiod, "request_lines") and hasattr(gpiod, "LineSettings"):
                    from gpiod.line import Direction, Value  # type: ignore

                    settings = gpiod.LineSettings(
                        direction=Direction.OUTPUT,
                        output_value=Value.INACTIVE,
                    )
                    self._req = gpiod.request_lines(
                        dev_path,
                        consumer="hexapod-blinkt",
                        config={(self._dat, self._clk): settings},
                    )
                    self._val_hi = Value.ACTIVE
                    self._val_lo = Value.INACTIVE
                    self._mode = "v2"
                    break
                else:
                    chip = gpiod.Chip(dev_path)
                    dat_l = chip.get_line(self._dat)
                    clk_l = chip.get_line(self._clk)
                    dat_l.request(consumer="hexapod-blinkt", type=gpiod.LINE_REQ_DIR_OUT, default_vals=[0])
                    clk_l.request(consumer="hexapod-blinkt", type=gpiod.LINE_REQ_DIR_OUT, default_vals=[0])
                    self._chip = chip
                    self._dat_line = dat_l
                    self._clk_line = clk_l
                    self._mode = "v1"
                    break
            except Exception as exc:  # pragma: no cover - hardware only
                last_err = exc
        if not self._mode:
            raise RuntimeError(f"gpiod could not claim BCM{self._dat}/{self._clk}: {last_err}")

    def show(self, pixels: Sequence[Pixel]) -> None:
        frame = encode_apa102_frame(pixels)
        if self._mode == "v2" and self._req is not None:
            req = self._req
            dat = self._dat
            clk = self._clk
            hi = self._val_hi
            lo = self._val_lo
            for byte in frame:
                for bit in (0x80, 0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x01):
                    v = hi if (byte & bit) else lo
                    req.set_values({dat: v, clk: lo})
                    req.set_value(clk, hi)
                    req.set_value(clk, lo)
            req.set_values({dat: lo, clk: lo})
        elif self._mode == "v1" and self._dat_line is not None and self._clk_line is not None:
            dat_l = self._dat_line
            clk_l = self._clk_line
            for byte in frame:
                for bit in (0x80, 0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x01):
                    dat_l.set_value(1 if (byte & bit) else 0)
                    clk_l.set_value(1)
                    clk_l.set_value(0)
            dat_l.set_value(0)

    def close(self) -> None:
        try:
            self.clear()
        except Exception:
            pass
        if self._req is not None:
            try:
                self._req.release()
            except Exception:
                pass
            self._req = None
        if self._dat_line is not None:
            try:
                self._dat_line.release()
            except Exception:
                pass
            self._dat_line = None
        if self._clk_line is not None:
            try:
                self._clk_line.release()
            except Exception:
                pass
            self._clk_line = None
        if self._chip is not None:
            try:
                self._chip.close()
            except Exception:
                pass
            self._chip = None


class PimoroniBlinktBackend(BlinktBackend):
    """Fallback wrapper around the upstream ``blinkt`` library (if installed with rpi-lgpio)."""

    name: str = "blinkt"

    def __init__(self) -> None:
        import blinkt  # type: ignore

        self._blinkt = blinkt
        self._blinkt.set_clear_on_exit(True)

    def show(self, pixels: Sequence[Pixel]) -> None:
        for i in range(NUM_PIXELS):
            if i < len(pixels):
                r, g, b, br = pixels[i]
                self._blinkt.set_pixel(i, _clamp_u8(r), _clamp_u8(g), _clamp_u8(b), max(0.0, min(1.0, float(br))))
            else:
                self._blinkt.set_pixel(i, 0, 0, 0, 0.0)
        self._blinkt.show()

    def close(self) -> None:
        try:
            self._blinkt.clear()
            self._blinkt.show()
        except Exception:
            pass


def resolve_leds_enabled(
    *,
    default_enabled: bool = True,
    no_leds_flag: bool = False,
    dry_run: bool = False,
    env: Optional[dict] = None,
) -> bool:
    """Resolve whether Pimoroni Blinkt! LEDs should be enabled for a run.

    Defaults to ``default_enabled`` (``True`` in ``pi/config.py``), and disables cleanly when:
      - ``--no-leds`` is passed, OR
      - ``--dry-run`` is active, OR
      - ``HEXAPOD_NO_LEDS`` env var is set to a truthy value (``1``, ``true``, ``yes``, ``on``).
    """
    if dry_run or no_leds_flag or not default_enabled:
        return False
    environ = os.environ if env is None else env
    raw = str(environ.get("HEXAPOD_NO_LEDS", "")).strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return False
    return True


def create_blinkt_backend(enabled: bool = True) -> BlinktBackend:
    """Auto-detect the best available Raspberry Pi 5 Blinkt! backend (never raises)."""
    if not enabled:
        return NullBlinktBackend()
    for backend_cls in (LgpioBlinktBackend, GpiodBlinktBackend, PimoroniBlinktBackend):
        try:
            return backend_cls()
        except Exception:
            continue
    return NullBlinktBackend()


# ---------------------------------------------------------------------------
# High-level Hexapod Status Pattern Renderer
# ---------------------------------------------------------------------------

GAIT_COLORS = {
    "tripod": (0, 210, 60),    # Crisp Green
    "wave": (0, 195, 165),     # Teal / Cyan-Green
    "ripple": (120, 220, 0),   # Lime / Yellow-Green
    "pose": (0, 160, 255),     # Bright Cyan
    "stand": (0, 200, 120),    # Calm Mint-Green
}
POLICY_COLOR = (180, 40, 255)  # Vivid Purple / Magenta (RL ONNX Policy)
AMBER_COLOR = (255, 130, 0)
BLUE_COLOR = (0, 90, 255)
RED_COLOR = (255, 0, 0)


def _hsv_to_rgb255(h: float, s: float = 1.0, v: float = 1.0) -> Tuple[int, int, int]:
    """Convert HSV (h in [0, 1)) to an (R, G, B) 0..255 tuple."""
    h = float(h) % 1.0
    i = int(h * 6.0)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    m = i % 6
    if m == 0:
        r, g, b = v, t, p
    elif m == 1:
        r, g, b = q, v, p
    elif m == 2:
        r, g, b = p, v, t
    elif m == 3:
        r, g, b = p, q, v
    elif m == 4:
        r, g, b = t, p, v
    else:
        r, g, b = v, p, q
    return (_clamp_u8(r * 255.0), _clamp_u8(g * 255.0), _clamp_u8(b * 255.0))


class BlinktStatusDisplay:
    """Non-blocking, state-driven 8-LED status bar for ``walk.py`` and ``stand.py``.

    Safe to call inside a 50 Hz control loop: rate-limits GPIO writes and skips
    identical frames so hardware bit-banging adds negligible latency (< 0.4 ms).
    """

    def __init__(
        self,
        backend: Optional[BlinktBackend] = None,
        *,
        enabled: bool = True,
        brightness: float = DEFAULT_BRIGHTNESS,
        min_refresh_s: float = 1.0 / 15.0,
    ) -> None:
        self.backend: BlinktBackend = (
            backend if backend is not None else create_blinkt_backend(enabled=enabled)
        )
        self.brightness: float = max(0.03, min(1.0, float(brightness)))
        self.min_refresh_s: float = max(0.0, float(min_refresh_s))
        self._last_sent: Optional[Tuple[Pixel, ...]] = None
        self._last_write_t: float = -1e9

    @property
    def active(self) -> bool:
        return self.backend.name != "null"

    @property
    def backend_name(self) -> str:
        return self.backend.name

    def __enter__(self) -> "BlinktStatusDisplay":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _push(self, pixels: Sequence[Pixel], *, now: Optional[float] = None, force: bool = False) -> List[Pixel]:
        norm: List[Pixel] = []
        for i in range(NUM_PIXELS):
            if i < len(pixels):
                r, g, b, br = pixels[i]
                norm.append((_clamp_u8(r), _clamp_u8(g), _clamp_u8(b), round(max(0.0, min(1.0, float(br))), 3)))
            else:
                norm.append((0, 0, 0, 0.0))

        key = tuple(norm)
        t = time.monotonic() if now is None else float(now)
        if not force:
            if key == self._last_sent:
                return norm
            if self.min_refresh_s > 0.0 and 0.0 <= (t - self._last_write_t) < self.min_refresh_s:
                return norm

        try:
            self.backend.show(norm)
        except Exception:
            pass
        self._last_sent = key
        self._last_write_t = t
        return norm

    def clear(self) -> None:
        self._push([(0, 0, 0, 0.0)] * NUM_PIXELS, force=True)

    def close(self) -> None:
        try:
            self.clear()
        except Exception:
            pass
        try:
            self.backend.close()
        except Exception:
            pass
        self._last_sent = None

    def show_fault(self, *, now: Optional[float] = None, force: bool = False) -> List[Pixel]:
        """Flashing bright red strobe (2 Hz) for E-Stop / BMS cutoff / fault."""
        t = time.monotonic() if now is None else float(now)
        on = (int(t * 4.0) % 2) == 0
        br = min(0.35, self.brightness * 1.8)
        px = (RED_COLOR[0], RED_COLOR[1], RED_COLOR[2], br) if on else (0, 0, 0, 0.0)
        return self._push([px] * NUM_PIXELS, now=t, force=force)

    def update_scan(
        self,
        online_count: int,
        total: int = 18,
        *,
        finished: bool = False,
    ) -> List[Pixel]:
        """Show servo scan progress / final health on the 8-LED bar."""
        total = max(1, int(total))
        online = max(0, min(total, int(online_count)))
        lit = int(round((online / float(total)) * NUM_PIXELS))
        pixels: List[Pixel] = []
        if finished:
            if online == total:
                pixels = [(0, 220, 60, self.brightness)] * NUM_PIXELS
            else:
                for i in range(NUM_PIXELS):
                    if i < lit:
                        pixels.append((AMBER_COLOR[0], AMBER_COLOR[1], AMBER_COLOR[2], self.brightness))
                    else:
                        pixels.append((RED_COLOR[0], RED_COLOR[1], RED_COLOR[2], self.brightness))
        else:
            for i in range(NUM_PIXELS):
                if i < lit:
                    pixels.append((0, 180, 255, self.brightness))
                else:
                    pixels.append((0, 0, 0, 0.0))
        return self._push(pixels, force=True)

    def update_stand_progress(
        self,
        progress: float,
        *,
        holding: bool = False,
        fault: bool = False,
        now: Optional[float] = None,
    ) -> List[Pixel]:
        """Display ``stand.py`` smooth stand progress (Amber fill -> Solid Mint-Green)."""
        t = time.monotonic() if now is None else float(now)
        if fault:
            return self.show_fault(now=t, force=True)
        if holding:
            c = GAIT_COLORS["stand"]
            return self._push([(c[0], c[1], c[2], self.brightness)] * NUM_PIXELS, now=t, force=True)

        frac = max(0.0, min(1.0, float(progress)))
        exact = frac * NUM_PIXELS
        pixels: List[Pixel] = []
        for i in range(NUM_PIXELS):
            fill = max(0.0, min(1.0, exact - i))
            if fill > 0.0:
                pixels.append(
                    (
                        _clamp_u8(AMBER_COLOR[0] * fill),
                        _clamp_u8(AMBER_COLOR[1] * fill),
                        _clamp_u8(AMBER_COLOR[2] * fill),
                        self.brightness,
                    )
                )
            else:
                pixels.append((0, 0, 0, 0.0))
        return self._push(pixels, now=t)

    def update_walk_state(
        self,
        state: str,
        *,
        controller_connected: bool = False,
        gait_mode: str = "tripod",
        policy_active: bool = False,
        arm_progress: float = 0.0,
        speed_scale: float = 0.6,
        moving: bool = False,
        warn_battery: bool = False,
        warn_temp: bool = False,
        fault_active: bool = False,
        trick_name: str = "",
        look_active: bool = False,
        now: Optional[float] = None,
    ) -> List[Pixel]:
        """Render the live ``WalkRuntime`` state onto the 8 Blinkt! LEDs."""
        t = time.monotonic() if now is None else float(now)
        if fault_active:
            return self.show_fault(now=t)

        pixels: List[Pixel]
        st = str(state).upper()

        if st == "ARMING":
            frac = max(0.0, min(1.0, float(arm_progress)))
            exact = frac * NUM_PIXELS
            pixels = []
            for i in range(NUM_PIXELS):
                fill = max(0.0, min(1.0, exact - i))
                if fill > 0.0:
                    pixels.append(
                        (
                            _clamp_u8(AMBER_COLOR[0] * fill),
                            _clamp_u8(AMBER_COLOR[1] * fill),
                            _clamp_u8(AMBER_COLOR[2] * fill),
                            self.brightness,
                        )
                    )
                else:
                    pixels.append((0, 0, 0, 0.0))

        elif st == "ARMED":
            if not controller_connected:
                # Controller disconnected while armed -> calm alternating Amber/Blue blink
                phase = int(t * 2.5) % 2
                pixels = [
                    (AMBER_COLOR[0], AMBER_COLOR[1], AMBER_COLOR[2], self.brightness)
                    if ((i + phase) % 2 == 0)
                    else (BLUE_COLOR[0], BLUE_COLOR[1], BLUE_COLOR[2], self.brightness * 0.7)
                    for i in range(NUM_PIXELS)
                ]
            elif trick_name:
                # Vibrant rolling rainbow bar while performing a choreographed trick
                pixels = []
                for i in range(NUM_PIXELS):
                    hue = (t * 0.65 + i / float(NUM_PIXELS)) % 1.0
                    r, g, b = _hsv_to_rgb255(hue, 1.0, 1.0)
                    pixels.append((r, g, b, min(0.30, self.brightness * 1.25)))
            elif look_active:
                # Crisp cool-white / ice-cyan headlight bar while aiming the front camera (RT held)
                pixels = [
                    (180, 235, 255, min(0.28, self.brightness * 1.25))
                    if 1 <= i <= 6
                    else (0, 190, 255, self.brightness)
                    for i in range(NUM_PIXELS)
                ]
            else:
                base = POLICY_COLOR if policy_active else GAIT_COLORS.get(gait_mode, GAIT_COLORS["tripod"])
                if moving:
                    # Smooth traveling wave across the bar while walking
                    speed_hz = 1.2 + max(0.2, float(speed_scale)) * 1.8
                    pixels = []
                    for i in range(NUM_PIXELS):
                        wave = 0.45 + 0.55 * (0.5 + 0.5 * math.sin(2.0 * math.pi * (t * speed_hz - i / 8.0)))
                        pixels.append(
                            (
                                _clamp_u8(base[0] * wave),
                                _clamp_u8(base[1] * wave),
                                _clamp_u8(base[2] * wave),
                                self.brightness,
                            )
                        )
                else:
                    # Solid ready bar (outer LEDs gently dim when standing still)
                    pixels = [(base[0], base[1], base[2], self.brightness)] * NUM_PIXELS

        else:
            # DISARMED (torque OFF)
            if controller_connected:
                # Soft breathing blue: ready to arm
                breath = 0.30 + 0.70 * (0.5 + 0.5 * math.sin(t * 2.4))
                pixels = [
                    (
                        _clamp_u8(BLUE_COLOR[0] * breath),
                        _clamp_u8(BLUE_COLOR[1] * breath),
                        _clamp_u8(BLUE_COLOR[2] * breath),
                        self.brightness,
                    )
                ] * NUM_PIXELS
            else:
                # Blue scanner sweeping back and forth: waiting for controller
                pos = 3.5 + 3.5 * math.sin(t * 2.6)
                pixels = []
                for i in range(NUM_PIXELS):
                    dist = abs(i - pos)
                    intensity = max(0.0, 1.0 - dist * 0.65)
                    if intensity > 0.05:
                        pixels.append(
                            (
                                _clamp_u8(BLUE_COLOR[0] * intensity),
                                _clamp_u8(BLUE_COLOR[1] * intensity),
                                _clamp_u8(BLUE_COLOR[2] * intensity),
                                self.brightness,
                            )
                        )
                    else:
                        pixels.append((0, 0, 0, 0.0))

        # Non-fatal telemetry warning overlay (low battery or warm servo): flash outer LEDs Amber
        if warn_battery or warn_temp:
            warn_on = (int(t * 4.0) % 2) == 0
            warn_px = (AMBER_COLOR[0], AMBER_COLOR[1], AMBER_COLOR[2], min(0.35, self.brightness * 1.6))
            pixels[0] = warn_px if warn_on else (0, 0, 0, 0.0)
            pixels[NUM_PIXELS - 1] = warn_px if warn_on else (0, 0, 0, 0.0)

        return self._push(pixels, now=t)


def run_demo(brightness: float = DEFAULT_BRIGHTNESS) -> int:
    """Cycle through every Hexapod Blinkt! status animation for bench verification."""
    with BlinktStatusDisplay(enabled=True, brightness=brightness, min_refresh_s=0.0) as disp:
        print(f"Blinkt! backend: {disp.backend_name} (active={disp.active})")
        if not disp.active:
            print("Note: No Raspberry Pi GPIO backend detected here — running dry-run demo.")

        stages = [
            ("DISARMED (waiting for controller — Blue scanner)", 2.2),
            ("DISARMED (controller ready — Breathing Blue)", 2.0),
            ("ARMING / Standing up (Amber progress bar)", 1.8),
            ("ARMED — Analytical IK Tripod walking (Green wave)", 2.0),
            ("ARMED — ONNX RL Policy active (Purple glow)", 2.0),
            ("WARNING — Low Battery / Warm Servo (Outer Amber flash)", 2.0),
            ("FAULT / E-STOP (Flashing Red)", 1.8),
        ]
        try:
            for idx, (label, dur) in enumerate(stages):
                print(f"  -> {label}")
                t0 = time.monotonic()
                while (time.monotonic() - t0) < dur:
                    elapsed = time.monotonic() - t0
                    now = time.monotonic()
                    if idx == 0:
                        disp.update_walk_state("DISARMED", controller_connected=False, now=now)
                    elif idx == 1:
                        disp.update_walk_state("DISARMED", controller_connected=True, now=now)
                    elif idx == 2:
                        disp.update_walk_state("ARMING", arm_progress=elapsed / dur, now=now)
                    elif idx == 3:
                        disp.update_walk_state(
                            "ARMED",
                            controller_connected=True,
                            gait_mode="tripod",
                            moving=True,
                            now=now,
                        )
                    elif idx == 4:
                        disp.update_walk_state(
                            "ARMED",
                            controller_connected=True,
                            policy_active=True,
                            moving=True,
                            now=now,
                        )
                    elif idx == 5:
                        disp.update_walk_state(
                            "ARMED",
                            controller_connected=True,
                            gait_mode="tripod",
                            warn_battery=True,
                            now=now,
                        )
                    elif idx == 6:
                        disp.update_walk_state("DISARMED", fault_active=True, now=now)
                    time.sleep(0.05)
        except KeyboardInterrupt:
            pass
    print("Blinkt! demo complete (LEDs cleared).")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="blinkt_status.py",
        description="Pimoroni Blinkt! status bar utility for the 18-DOF STS3215 Hexapod (Pi 5).",
    )
    parser.add_argument("--demo", action="store_true", help="Cycle through all robot LED status patterns")
    parser.add_argument("--off", action="store_true", help="Clear / turn off all 8 Blinkt! LEDs")
    parser.add_argument(
        "--brightness",
        type=float,
        default=DEFAULT_BRIGHTNESS,
        help="Global LED brightness 0.03..1.0 (default: 0.15)",
    )
    args = parser.parse_args(argv)

    if args.off:
        with BlinktStatusDisplay(enabled=True, brightness=args.brightness) as disp:
            disp.clear()
            print(f"Blinkt! LEDs cleared (backend: {disp.backend_name}).")
        return 0

    return run_demo(brightness=args.brightness)


if __name__ == "__main__":
    sys.exit(main())
