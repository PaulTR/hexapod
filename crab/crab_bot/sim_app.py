"""Interactive MuJoCo simulator & headless video/telemetry CLI (`crab-sim`) for the 24-DOF Crab Robot.

Features:
- On macOS, automatically re-execs under the venv's ``mjpython`` when launching the
  interactive 3D MuJoCo viewer (or runs cleanly under plain Python in ``--headless`` mode).
- Interactive background console commands: ``gait``, ``speed``, ``strafe``, ``turn``,
  ``height``, ``step-height``, ``claw``, ``claw-aim``, ``claw-reset``, ``torque-limit``,
  ``reset``, ``help``, ``quit``.
- Live ``rich`` telemetry (velocity, CoM height, roll/pitch, peak STS3215 torque N*m & %,
  estimated 12V battery current breaking out Raspberry Pi 5 8.0 W + 24-servo draw vs KBT
  5.0 A continuous / 10.0 A peak BMS limits, 6-foot contacts, and CL/CR claw pinch %).
- Headless capture mode exporting multi-angle studio PNG renders and optional H.264 MP4 demos.
"""

from __future__ import annotations

import argparse
import math
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image
from rich.console import Console
from rich.table import Table

from crab_bot.gait import VALID_GAITS, GaitController, GaitParams
from crab_bot.ik import claw_angle_rad_to_pinch, quat_wxyz_to_rpy
from crab_bot.mjcf_builder import build_mjcf
from crab_bot.spec import (
    BATTERY,
    BUCK,
    JOINT_SUFFIXES,
    LIMB_CONFIGS,
    NUM_SERVOS,
    PROJECT_NAME,
    RPI5,
    SERVO,
    WALK_LEG_CONFIGS,
    estimate_battery_current_a,
    estimate_servo_current_a,
)


def _find_project_root() -> Path:
    here = Path(__file__).resolve().parent.parent
    if (here / "pyproject.toml").exists():
        return here
    return Path.cwd()


def _maybe_reexec_mjpython(argv: List[str]) -> None:
    """On macOS, seamlessly delegate interactive viewer runs to the venv's mjpython."""
    if sys.platform != "darwin":
        return
    if os.environ.get("CRAB_MJPYTHON_REEXEC") == "1":
        return
    if "mjpython" in Path(sys.executable).name.lower():
        return

    mjpython = Path(sys.executable).resolve().parent / "mjpython"
    if not mjpython.exists():
        return

    env = os.environ.copy()
    env["CRAB_MJPYTHON_REEXEC"] = "1"
    os.execve(str(mjpython), [str(mjpython), "-m", "crab_bot.sim_app", *argv], env)


@dataclass
class SimTelemetry:
    sim_time: float
    pos_x: float
    pos_y: float
    com_z: float
    speed_xy: float
    vx_body: float
    roll_deg: float
    pitch_deg: float
    peak_torque_nm: float
    peak_torque_pct: float
    servo_current_a: float
    logic_current_a: float
    battery_current_a: float
    foot_contacts: Tuple[bool, ...]
    left_pinch_pct: float
    right_pinch_pct: float


def _build_sensor_map(model: mujoco.MjModel) -> Dict[str, slice]:
    out: Dict[str, slice] = {}
    for sid in range(model.nsensor):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, sid)
        adr = int(model.sensor_adr[sid])
        dim = int(model.sensor_dim[sid])
        out[name] = slice(adr, adr + dim)
    return out


def _read_telemetry(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    smap: Dict[str, slice],
) -> SimTelemetry:
    roll, pitch, yaw = quat_wxyz_to_rpy(data.qpos[3:7])
    vx_w, vy_w = float(data.qvel[0]), float(data.qvel[1])
    vx_b = math.cos(yaw) * vx_w + math.sin(yaw) * vy_w
    speed_xy = math.hypot(vx_w, vy_w)

    torques = [
        float(data.sensordata[smap[f"frc_act_{limb.name}_{suf}"]][0])
        for limb in LIMB_CONFIGS
        for suf in JOINT_SUFFIXES
    ]
    peak_nm = max(abs(t) for t in torques)
    peak_pct = 100.0 * peak_nm / SERVO.stall_torque_nm
    servo_current_a = sum(estimate_servo_current_a(t) for t in torques)
    logic_current_a = RPI5.total_logic_power_w / (BATTERY.nominal_voltage_v * BUCK.efficiency)
    current_a = estimate_battery_current_a(torques)

    contacts = tuple(
        bool(float(data.sensordata[smap[f"touch_foot_{leg.name}"]][0]) > 0.25)
        for leg in WALK_LEG_CONFIGS
    )
    cl_jaw = float(data.sensordata[smap["pos_joint_CL_tibia"]][0])
    cr_jaw = float(data.sensordata[smap["pos_joint_CR_tibia"]][0])
    left_pinch_pct = 100.0 * claw_angle_rad_to_pinch(cl_jaw)
    right_pinch_pct = 100.0 * claw_angle_rad_to_pinch(cr_jaw)

    com_z = float(data.subtree_com[1, 2]) if model.nbody > 1 else float(data.qpos[2])

    return SimTelemetry(
        sim_time=float(data.time),
        pos_x=float(data.qpos[0]),
        pos_y=float(data.qpos[1]),
        com_z=com_z,
        speed_xy=speed_xy,
        vx_body=vx_b,
        roll_deg=math.degrees(roll),
        pitch_deg=math.degrees(pitch),
        peak_torque_nm=peak_nm,
        peak_torque_pct=peak_pct,
        servo_current_a=servo_current_a,
        logic_current_a=logic_current_a,
        battery_current_a=current_a,
        foot_contacts=contacts,
        left_pinch_pct=left_pinch_pct,
        right_pinch_pct=right_pinch_pct,
    )


def _bms_status_markup(current_a: float) -> str:
    if current_a <= BATTERY.bms_continuous_a:
        return f"[bold green]{current_a:.2f} A (OK <=5A)[/bold green]"
    if current_a <= BATTERY.bms_peak_a * 0.85:
        return f"[bold yellow]{current_a:.2f} A (PEAK <10A)[/bold yellow]"
    return f"[bold red]{current_a:.2f} A (BMS LIMIT!)[/bold red]"


def _format_contacts(contacts: Tuple[bool, ...]) -> str:
    parts = []
    for leg, on in zip(WALK_LEG_CONFIGS, contacts):
        parts.append(f"[green]{leg.name}[/green]" if on else f"[dim]{leg.name}[/dim]")
    return " ".join(parts)


def _apply_torque_limit(model: mujoco.MjModel, pct: float) -> float:
    pct_c = max(10.0, min(100.0, float(pct)))
    lim_nm = SERVO.stall_torque_nm * (pct_c / 100.0)
    model.actuator_forcerange[:, 0] = -lim_nm
    model.actuator_forcerange[:, 1] = lim_nm
    return lim_nm


def _process_command(
    cmd_line: str,
    gait: GaitController,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    console: Console,
) -> bool:
    """Process one interactive console command. Returns False if user requested quit."""
    tokens = cmd_line.strip().split()
    if not tokens:
        return True
    verb = tokens[0].lower()

    try:
        if verb in ("quit", "exit", "q"):
            return False
        if verb == "help":
            console.print(
                "[cyan]Commands:[/cyan] "
                "gait <stand|tripod|wave|ripple|pose> | speed <m/s> | strafe <m/s> | "
                "turn <rad/s> | height <m> | step-height <m> | "
                "claw <left|right|both> <pinch 0..1> | claw-aim <left|right|both> <yaw_deg> <pitch_deg> | "
                "claw-reset | torque-limit <pct> | reset | quit"
            )
        elif verb == "gait" and len(tokens) >= 2:
            gait.set_mode(tokens[1])
            console.print(f"[green]Gait -> {gait.params.mode}[/green]")
        elif verb == "speed" and len(tokens) >= 2:
            gait.set_command(vx=float(tokens[1]))
            console.print(f"[green]Forward speed -> {gait.params.vx:.3f} m/s[/green]")
        elif verb == "strafe" and len(tokens) >= 2:
            gait.set_command(vy=float(tokens[1]))
            console.print(f"[green]Strafe speed -> {gait.params.vy:.3f} m/s[/green]")
        elif verb == "turn" and len(tokens) >= 2:
            gait.set_command(wz=float(tokens[1]))
            console.print(f"[green]Yaw turn rate -> {gait.params.wz:.3f} rad/s[/green]")
        elif verb == "height" and len(tokens) >= 2:
            gait.set_command(body_height=float(tokens[1]))
            console.print(f"[green]Body height -> {gait.params.body_height:.3f} m[/green]")
        elif verb in ("step-height", "step_height") and len(tokens) >= 2:
            gait.set_command(step_height=float(tokens[1]))
            console.print(f"[green]Step height -> {gait.params.step_height:.3f} m[/green]")
        elif verb == "claw" and len(tokens) >= 3:
            side = tokens[1].lower()
            pinch = float(tokens[2])
            if side in ("left", "cl", "l"):
                gait.set_claws(left_pinch=pinch)
            elif side in ("right", "cr", "r"):
                gait.set_claws(right_pinch=pinch)
            elif side in ("both", "all"):
                gait.set_claws(left_pinch=pinch, right_pinch=pinch)
            else:
                raise ValueError("side must be left, right, or both")
            console.print(f"[green]Claw ({side}) pinch -> {pinch:.2f}[/green]")
        elif verb in ("claw-aim", "claw_aim") and len(tokens) >= 4:
            side = tokens[1].lower()
            yaw_rad = math.radians(float(tokens[2]))
            pitch_rad = math.radians(float(tokens[3]))
            if side in ("left", "cl", "l"):
                gait.set_claws(left_yaw=yaw_rad, left_pitch=pitch_rad)
            elif side in ("right", "cr", "r"):
                gait.set_claws(right_yaw=yaw_rad, right_pitch=pitch_rad)
            elif side in ("both", "all"):
                gait.set_claws(left_yaw=yaw_rad, left_pitch=pitch_rad, right_yaw=-yaw_rad, right_pitch=pitch_rad)
            else:
                raise ValueError("side must be left, right, or both")
            console.print(f"[green]Claw aim ({side}) -> yaw={float(tokens[2]):+.1f}°, pitch={float(tokens[3]):+.1f}°[/green]")
        elif verb in ("claw-reset", "claw_reset"):
            gait.reset_claws()
            console.print("[green]Claws returning smoothly to ready pose.[/green]")
        elif verb in ("torque-limit", "torque_limit") and len(tokens) >= 2:
            lim_nm = _apply_torque_limit(model, float(tokens[1]))
            console.print(f"[green]Torque limit -> {float(tokens[1]):.0f}% ({lim_nm:.2f} N·m)[/green]")
        elif verb == "reset":
            mujoco.mj_resetDataKeyframe(model, data, 0)
            gait.reset()
            console.print("[yellow]Simulation reset to neutral stance.[/yellow]")
        else:
            console.print(f"[red]Unknown command:[/red] {cmd_line!r} (type 'help')")
    except Exception as exc:
        console.print(f"[red]Command error:[/red] {exc}")
    return True


def run_headless(
    model: mujoco.MjModel,
    gait: GaitController,
    duration: float,
    save_video: Optional[Path],
    save_frames: Optional[Path],
    width: int,
    height: int,
    fps: int,
    console: Console,
) -> int:
    """Run headless physics simulation with optional MP4 video & multi-angle PNG capture."""
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    smap = _build_sensor_map(model)

    renderer: Optional[mujoco.Renderer] = None
    video_writer = None

    need_render = save_video is not None or save_frames is not None
    if need_render:
        renderer = mujoco.Renderer(model, height=height, width=width)
        if save_frames is not None:
            save_frames.mkdir(parents=True, exist_ok=True)
        if save_video is not None:
            save_video.parent.mkdir(parents=True, exist_ok=True)
            video_writer = imageio.get_writer(
                str(save_video),
                fps=fps,
                codec="libx264",
                quality=8,
                macro_block_size=16,
            )

    def _save_png(cam_name: str, filename: str) -> None:
        if renderer is None or save_frames is None:
            return
        renderer.update_scene(data, camera=cam_name)
        rgb = renderer.render()
        Image.fromarray(rgb).save(save_frames / filename)

    # Soft-ramp posture over 0.40 s from keyframe neutral stance to configured base stance
    saved_claw_targets = dict(gait._claw_targets)
    saved_claw_override = gait._claw_override
    q_start = data.qpos[7 : 7 + NUM_SERVOS].copy()
    gait.reset()
    gait._posture_blend = 1.0
    saved_mode = gait.params.mode
    gait.params.mode = "stand"
    q_stance = gait.step(0.0)
    gait.params.mode = saved_mode
    gait.reset()
    gait._claw_targets = saved_claw_targets
    gait._claw_override = saved_claw_override

    dt = float(model.opt.timestep)
    settle_steps = int(round(0.40 / dt))
    for k in range(1, settle_steps + 1):
        u = k / settle_steps
        s = u * u * (3.0 - 2.0 * u)
        data.ctrl[:] = (1.0 - s) * q_start + s * q_stance
        mujoco.mj_step(model, data)
    gait._posture_blend = 1.0

    if save_frames is not None:
        _save_png("track_iso", "standing_iso.png")
        _save_png("track_side", "standing_side.png")

    start_x = float(data.qpos[0])
    start_y = float(data.qpos[1])
    total_steps = int(round(duration / dt))
    sample_every = max(1, int(round(0.01 / dt)))
    render_every = max(1, int(round((1.0 / fps) / dt)))
    log_every = max(1, int(round(1.0 / dt)))

    stride_capture_step = int(round(min(duration * 0.45, 2.25) / dt))
    captured_stride = False

    rolls: List[float] = []
    pitches: List[float] = []
    currents: List[float] = []
    servo_currents: List[float] = []
    torques_peak: List[float] = []
    com_zs: List[float] = []

    logic_12v_a = RPI5.total_logic_power_w / (BATTERY.nominal_voltage_v * BUCK.efficiency)
    console.print(
        f"[bold cyan]{PROJECT_NAME} — 24-DOF STS3215 Simulator (Headless)[/bold cyan] | "
        f"gait=[bold]{gait.params.mode}[/bold] | vx={gait.params.vx:.3f} m/s | "
        f"duration={duration:.1f}s | torque_cap={model.actuator_forcerange[0, 1]:.2f} N·m | "
        f"Pi 5 ({RPI5.total_logic_power_w:.1f} W = {logic_12v_a:.2f} A @ 12V)"
    )

    try:
        for step_idx in range(total_steps):
            data.ctrl[:] = gait.step(dt)
            mujoco.mj_step(model, data)

            if step_idx % sample_every == 0:
                tel = _read_telemetry(model, data, smap)
                rolls.append(abs(tel.roll_deg))
                pitches.append(abs(tel.pitch_deg))
                currents.append(tel.battery_current_a)
                servo_currents.append(tel.servo_current_a)
                torques_peak.append(tel.peak_torque_nm)
                com_zs.append(tel.com_z)

            if not captured_stride and step_idx >= stride_capture_step:
                at_apex = abs((gait.phase % 0.5) - 0.25) < 0.03
                if (gait.params.mode in ("stand", "pose")) or at_apex or (step_idx >= stride_capture_step + int(0.8 / dt)):
                    if save_frames is not None:
                        _save_png("track_iso", "tripod_stride_iso.png")
                        _save_png("track_top", "tripod_stride_top.png")
                        _save_png("front_cam", "front_cam_pov.png")
                    captured_stride = True

            if video_writer is not None and renderer is not None and (step_idx % render_every == 0):
                renderer.update_scene(data, camera="track_iso")
                video_writer.append_data(renderer.render())

            if (step_idx + 1) % log_every == 0 or step_idx == total_steps - 1:
                tel = _read_telemetry(model, data, smap)
                console.print(
                    f"t={tel.sim_time:5.2f}s | x={tel.pos_x - start_x:+6.3f}m | "
                    f"vx={tel.vx_body:+5.2f}m/s | z={tel.com_z*1e3:5.1f}mm | "
                    f"R/P={tel.roll_deg:+5.1f}°/{tel.pitch_deg:+5.1f}° | "
                    f"τmax={tel.peak_torque_nm:.2f}N·m ({tel.peak_torque_pct:4.1f}%) | "
                    f"I={_bms_status_markup(tel.battery_current_a)} | "
                    f"Claws:L{tel.left_pinch_pct:3.0f}% R{tel.right_pinch_pct:3.0f}% | "
                    f"{_format_contacts(tel.foot_contacts)}"
                )
    finally:
        if video_writer is not None:
            video_writer.close()
        if renderer is not None:
            renderer.close()

    net_dx = float(data.qpos[0]) - start_x
    net_dy = float(data.qpos[1]) - start_y
    mean_speed = net_dx / max(1e-6, duration)
    mean_curr = float(np.mean(currents)) if currents else 0.0
    peak_curr = float(np.max(currents)) if currents else 0.0
    mean_servo_curr = float(np.mean(servo_currents)) if servo_currents else 0.0
    max_roll = float(np.max(rolls)) if rolls else 0.0
    max_pitch = float(np.max(pitches)) if pitches else 0.0
    peak_trq = float(np.max(torques_peak)) if torques_peak else 0.0
    mean_z_mm = float(np.mean(com_zs)) * 1e3 if com_zs else 0.0

    table = Table(title=f"{PROJECT_NAME} — 24-DOF STS3215 Simulation Telemetry")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="bold")
    table.add_row("Total Model Mass", f"{float(np.sum(model.body_mass)):.3f} kg")
    table.add_row("Gait Mode", gait.params.mode)
    table.add_row("Net Forward Displacement (ΔX)", f"{net_dx:+.3f} m (ΔY {net_dy:+.3f} m)")
    table.add_row("Mean Forward Speed", f"{mean_speed:.3f} m/s")
    table.add_row("Mean CoM Height", f"{mean_z_mm:.1f} mm")
    table.add_row("Max |Roll| / |Pitch|", f"{max_roll:.2f}° / {max_pitch:.2f}°")
    table.add_row("Peak Joint Torque", f"{peak_trq:.2f} N·m ({100.0 * peak_trq / SERVO.stall_torque_nm:.1f}% stall)")
    table.add_row(
        "Power Breakdown (12V Mean)",
        f"Pi 5 + Cam ({RPI5.total_logic_power_w:.1f} W): {logic_12v_a:.2f} A + 24x Servos: {mean_servo_curr:.2f} A",
    )
    table.add_row("Total 12V Battery Current (Mean / Peak)", f"{mean_curr:.2f} A / {peak_curr:.2f} A (KBT 5A/10A BMS)")
    if save_video is not None:
        table.add_row("Saved Video", str(save_video))
    if save_frames is not None:
        table.add_row("Saved Frames Dir", str(save_frames))
    console.print(table)
    return 0


def run_interactive(
    model: mujoco.MjModel,
    gait: GaitController,
    console: Console,
) -> int:
    """Launch live interactive 3D MuJoCo viewer with background stdin commands & telemetry."""
    import mujoco.viewer

    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    smap = _build_sensor_map(model)

    cmd_queue: "queue.Queue[str]" = queue.Queue()
    stop_event = threading.Event()

    def _stdin_reader() -> None:
        while not stop_event.is_set():
            try:
                line = sys.stdin.readline()
            except Exception:
                break
            if not line:
                break
            cmd_queue.put(line)

    if sys.stdin is not None and not sys.stdin.closed:
        t = threading.Thread(target=_stdin_reader, daemon=True)
        t.start()

    logic_12v_a = RPI5.total_logic_power_w / (BATTERY.nominal_voltage_v * BUCK.efficiency)
    console.print(f"[bold cyan]{PROJECT_NAME} — 24-DOF STS3215 Simulator[/bold cyan]")
    console.print(
        f"[dim]KBT 12V 5A/10A BMS Telemetry includes Raspberry Pi 5 + 720P Cam "
        f"({RPI5.total_logic_power_w:.1f} W = {logic_12v_a:.2f} A @ 12V) + 24x STS3215 servos[/dim]"
    )
    console.print(
        "[dim]Type commands anytime: gait tripod|wave|ripple|stand|pose | speed <m/s> | "
        "turn <rad/s> | claw left|right|both <0..1> | claw-reset | reset | quit[/dim]"
    )

    dt = float(model.opt.timestep)
    control_every = max(1, int(round(0.01 / dt)))
    last_print = time.monotonic()

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk")
            viewer.cam.distance = 0.72
            viewer.cam.azimuth = 140
            viewer.cam.elevation = -24

            step_idx = 0
            while viewer.is_running():
                t0 = time.monotonic()

                while not cmd_queue.empty():
                    if not _process_command(cmd_queue.get_nowait(), gait, model, data, console):
                        stop_event.set()
                        return 0

                data.ctrl[:] = gait.step(dt)
                mujoco.mj_step(model, data)
                step_idx += 1

                if step_idx % control_every == 0:
                    viewer.sync()

                now = time.monotonic()
                if now - last_print >= 1.0:
                    tel = _read_telemetry(model, data, smap)
                    console.print(
                        f"[{gait.params.mode:6s}] v={tel.vx_body:+5.2f}m/s | z={tel.com_z*1e3:5.1f}mm | "
                        f"R/P={tel.roll_deg:+4.1f}°/{tel.pitch_deg:+4.1f}° | "
                        f"τmax={tel.peak_torque_nm:.2f}N·m ({tel.peak_torque_pct:4.1f}%) | "
                        f"I={_bms_status_markup(tel.battery_current_a)} "
                        f"(Pi5:{tel.logic_current_a:.2f}A+Srv:{tel.servo_current_a:.2f}A) | "
                        f"Claws:L{tel.left_pinch_pct:3.0f}% R{tel.right_pinch_pct:3.0f}% | "
                        f"{_format_contacts(tel.foot_contacts)}"
                    )
                    last_print = now

                elapsed = time.monotonic() - t0
                if elapsed < dt:
                    time.sleep(dt - elapsed)
    except Exception as exc:
        console.print(
            f"[bold red]Interactive viewer error:[/bold red] {exc}\n"
            "[yellow]Tip:[/yellow] On macOS, launch via `uv run mjpython -m crab_bot.sim_app` "
            "or run headless with `--headless --save-video /tmp/crab_demo.mp4`."
        )
        return 1
    finally:
        stop_event.set()

    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    defaults = GaitParams()
    parser = argparse.ArgumentParser(
        prog="crab-sim",
        description=f"{PROJECT_NAME} — 24-DOF STS3215 Simulator (Raspberry Pi 5, interactive & headless MuJoCo).",
    )
    parser.add_argument("--headless", action="store_true", help="Run without GUI window (offscreen rendering).")
    parser.add_argument("--gait", choices=VALID_GAITS, default=defaults.mode, help="Initial gait mode.")
    parser.add_argument("--speed", type=float, default=defaults.vx, help="Forward speed command in m/s.")
    parser.add_argument("--strafe", type=float, default=defaults.vy, help="Lateral strafe speed command in m/s.")
    parser.add_argument("--turn", type=float, default=defaults.wz, help="Yaw turn rate command in rad/s.")
    parser.add_argument("--height", type=float, default=defaults.body_height, help="Body height above ground in meters.")
    parser.add_argument("--step-height", type=float, default=defaults.step_height, help="Swing foot clearance height in meters.")
    parser.add_argument("--left-pinch", type=float, default=None, help="Initial left claw pinch [0.0 open .. 1.0 closed].")
    parser.add_argument("--right-pinch", type=float, default=None, help="Initial right claw pinch [0.0 open .. 1.0 closed].")
    parser.add_argument(
        "--torque-limit",
        type=float,
        default=60.0,
        help="STS3215 torque cap as %% of 2.94 N·m stall torque (default 60%% = 1.76 N·m for KBT BMS).",
    )
    parser.add_argument("--duration", type=float, default=6.0, help="Simulation duration in seconds (headless).")
    parser.add_argument("--save-video", type=Path, default=None, help="Output MP4 path in headless mode.")
    parser.add_argument("--save-frames", type=Path, default=None, help="Output directory for studio PNG frames.")
    parser.add_argument("--width", type=int, default=1280, help="Offscreen render width in pixels.")
    parser.add_argument("--height-px", type=int, default=720, help="Offscreen render height in pixels.")
    parser.add_argument("--fps", type=int, default=30, help="Output MP4 frame rate.")
    parser.add_argument("--model", type=Path, default=None, help="Path to crab MJCF XML.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_arg_parser()
    args = parser.parse_args(raw_argv)

    if not args.headless:
        _maybe_reexec_mjpython(raw_argv)

    console = Console()
    root = _find_project_root()
    xml_path = args.model.resolve() if args.model is not None else (root / "models" / "crab.xml")
    if not xml_path.exists():
        console.print(f"[yellow]MJCF not found at {xml_path}; building now...[/yellow]")
        build_mjcf(root, torque_limit_ratio=args.torque_limit / 100.0, output_path=xml_path)

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    _apply_torque_limit(model, args.torque_limit)

    gait_params = GaitParams(
        mode=args.gait,
        vx=args.speed,
        vy=args.strafe,
        wz=args.turn,
        body_height=args.height,
        step_height=args.step_height,
    )
    gait = GaitController(gait_params)
    gait.set_mode(args.gait)
    if args.left_pinch is not None or args.right_pinch is not None:
        gait.set_claws(left_pinch=args.left_pinch, right_pinch=args.right_pinch)

    if args.headless:
        return run_headless(
            model=model,
            gait=gait,
            duration=args.duration,
            save_video=args.save_video,
            save_frames=args.save_frames,
            width=args.width,
            height=args.height_px,
            fps=args.fps,
            console=console,
        )

    return run_interactive(model=model, gait=gait, console=console)


if __name__ == "__main__":
    raise SystemExit(main())
