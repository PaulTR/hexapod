"""Deterministic MuJoCo evaluator CLI (`hexapod-eval`) for exported ONNX / JSON policies.

Loads ``<model>.onnx`` via ``onnxruntime`` when available, or automatically falls
back to ``<model>.policy.json`` using pure-NumPy ``FallbackMLPPolicy`` so evaluation
works identically on Linux training boxes, macOS laptops, and CI runners without
requiring PyTorch or ONNX Runtime.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rich.console import Console
from rich.table import Table

from hexapod.env import DomainRandomizationConfig, HexapodEnv, VALID_RL_TASKS
from rl.export_onnx import FallbackMLPPolicy, load_policy_json, policy_json_path_for


def load_policy_callable(
    policy_path: Path | str,
) -> Tuple[Callable[[np.ndarray], np.ndarray], Dict[str, Any], str]:
    """Load an ONNX policy (with automatic pure-NumPy `.policy.json` fallback).

    Returns ``(predict_fn, metadata, backend_name)`` where ``predict_fn(obs)`` maps
    a 1D float32 observation vector to an 18-D action in ``[-1, 1]``.
    """
    p = Path(policy_path)
    json_path = policy_json_path_for(p)
    meta = load_policy_json(json_path)

    onnx_path = p if p.suffix.lower() == ".onnx" else p.with_suffix(".onnx")
    if p.suffix.lower() == ".onnx" and onnx_path.exists():
        try:
            import onnxruntime as ort
        except ImportError:
            ort = None

        if ort is not None:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            session = ort.InferenceSession(
                str(onnx_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            in_name = str(meta.get("onnx_input_name", "obs"))
            out_name = str(meta.get("onnx_output_name", "action"))

            def _predict_ort(obs: np.ndarray) -> np.ndarray:
                x = np.asarray(obs, dtype=np.float32)
                if x.ndim == 1:
                    x = x[np.newaxis, :]
                out = session.run([out_name], {in_name: x})[0]
                return np.asarray(out[0], dtype=np.float64)

            return _predict_ort, meta, "onnxruntime"

    if "fallback_mlp" not in meta:
        raise RuntimeError(
            f"Cannot run {policy_path}: onnxruntime is unavailable (or .onnx missing) "
            f"and {json_path} does not contain 'fallback_mlp' weights."
        )

    fb = FallbackMLPPolicy(meta["fallback_mlp"])

    def _predict_fallback(obs: np.ndarray) -> np.ndarray:
        return np.asarray(fb(obs), dtype=np.float64)

    return _predict_fallback, meta, "numpy_fallback"


def evaluate_policy(
    policy_path: Path | str,
    *,
    task: Optional[str] = None,
    episodes: int = 3,
    max_steps: int = 500,
    vel_cmd: Optional[Tuple[float, float, float]] = None,
    push: bool = False,
    push_force_xy_n: float = 4.0,
    terrain_level: float = 1.0,
    video_path: Path | str | None = None,
    seed: int = 0,
    model_path: Path | str | None = None,
) -> Dict[str, Any]:
    """Run deterministic MuJoCo evaluation episodes and return aggregated telemetry."""
    predict_fn, meta, backend = load_policy_callable(policy_path)
    eff_task = str(task or meta.get("task", "stand"))
    if eff_task not in VALID_RL_TASKS:
        raise ValueError(f"Unsupported task {eff_task!r}; expected one of {VALID_RL_TASKS}.")
    history_len = int(meta["history_len"])
    action_scale = float(meta["action_scale"])
    control_dt = float(meta["control_dt"])
    eff_terrain_level = float(np.clip(float(terrain_level), 0.0, 1.0))

    if eff_task == "stand":
        eff_vel_cmd = (0.0, 0.0, 0.0)
    elif vel_cmd is not None:
        eff_vel_cmd = tuple(float(v) for v in vel_cmd)
    elif eff_task in ("crab_walk", "crawl"):
        eff_vel_cmd = (0.09, 0.0, 0.0)
    else:
        eff_vel_cmd = (0.14, 0.0, 0.0)

    if push:
        dr_cfg = DomainRandomizationConfig(
            enabled=True,
            mass_scale_range=(1.0, 1.0),
            friction_scale_range=(1.0, 1.0),
            motor_strength_range=(1.0, 1.0),
            init_pos_noise_rad=0.0,
            obs_noise_rad=0.0,
            action_delay_steps=0,
            push_interval_steps=75,
            push_force_xy_n=float(push_force_xy_n),
            randomize_vel_cmd=False,
        )
    else:
        dr_cfg = DomainRandomizationConfig(enabled=False)

    env = HexapodEnv(
        model_path=model_path,
        control_dt=control_dt,
        max_steps=int(max_steps),
        action_scale=action_scale,
        vel_cmd=eff_vel_cmd,
        domain_randomization=dr_cfg,
        task=eff_task,
        obs_mode="proprio",
        history_len=history_len,
        terrain_level=eff_terrain_level,
    )

    ep_returns: List[float] = []
    ep_steps: List[int] = []
    heights_m: List[float] = []
    currents_a: List[float] = []
    max_tilt_deg = 0.0
    peak_torque_nm = 0.0
    total_pushes = 0
    claw_ground_contacts = 0
    ceiling_contacts = 0
    max_local_ground_z = 0.0
    frames: List[np.ndarray] = []

    try:
        for ep in range(max(1, int(episodes))):
            obs, info = env.reset(seed=int(seed) + ep)
            if eff_task != "stand":
                env.set_velocity_command(*eff_vel_cmd)
            ep_ret = 0.0
            steps = 0
            record_this_ep = video_path is not None and ep == 0
            if record_this_ep:
                frames.append(env.render(camera="track_iso", width=640, height=480))

            for _ in range(int(max_steps)):
                action = np.clip(predict_fn(obs), -1.0, 1.0)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_ret += float(reward)
                steps += 1

                heights_m.append(float(info["trunk_pos"][2]))
                currents_a.append(float(info["battery_current_a"]))
                roll, pitch, _ = info["trunk_rpy_rad"]
                max_tilt_deg = max(
                    max_tilt_deg,
                    abs(math.degrees(float(roll))),
                    abs(math.degrees(float(pitch))),
                )
                peak_torque_nm = max(peak_torque_nm, float(info["peak_torque_nm"]))
                claw_ground_contacts += int(info.get("claw_contacts", 0))
                if bool(info.get("ceiling_contact", False)):
                    ceiling_contacts += 1
                max_local_ground_z = max(max_local_ground_z, float(info.get("local_ground_z", 0.0)))

                if record_this_ep and (steps % 2 == 0):
                    frames.append(env.render(camera="track_iso", width=640, height=480))

                if terminated or truncated:
                    break

            total_pushes += int(info.get("push_count", 0))
            ep_returns.append(ep_ret)
            ep_steps.append(steps)
    finally:
        env.close()

    saved_video: Optional[str] = None
    if video_path is not None and frames:
        import imageio.v2 as imageio

        vid_out = Path(video_path)
        vid_out.parent.mkdir(parents=True, exist_ok=True)
        fps = max(1, int(round(1.0 / (2.0 * control_dt))))
        imageio.mimsave(str(vid_out), frames, fps=fps)
        saved_video = str(vid_out)

    return {
        "policy_path": str(policy_path),
        "backend": backend,
        "task": eff_task,
        "terrain_level": eff_terrain_level,
        "episodes": len(ep_returns),
        "max_steps": int(max_steps),
        "mean_return": float(np.mean(ep_returns)),
        "mean_survival_steps": float(np.mean(ep_steps)),
        "mean_height_mm": float(np.mean(heights_m) * 1e3) if heights_m else 0.0,
        "max_tilt_deg": float(max_tilt_deg),
        "peak_torque_nm": float(peak_torque_nm),
        "mean_current_a": float(np.mean(currents_a)) if currents_a else 0.0,
        "peak_current_a": float(np.max(currents_a)) if currents_a else 0.0,
        "total_pushes": int(total_pushes),
        "claw_ground_contacts": int(claw_ground_contacts),
        "ceiling_contacts": int(ceiling_contacts),
        "max_local_ground_mm": float(max_local_ground_z * 1e3),
        "video_path": saved_video,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate an exported Hexapod ONNX / .policy.json policy in MuJoCo."
    )
    parser.add_argument(
        "--policy",
        type=str,
        required=True,
        help="Path to exported .onnx or .policy.json file",
    )
    parser.add_argument(
        "--task",
        choices=VALID_RL_TASKS,
        default=None,
        help="Override task from metadata (stand, walk, rough_walk, crab_walk, crawl)",
    )
    parser.add_argument("--episodes", type=int, default=3, help="Number of evaluation episodes")
    parser.add_argument("--max-steps", type=int, default=500, help="Steps per episode (500 = 10s @ 50Hz)")
    parser.add_argument(
        "--vel-cmd",
        type=float,
        nargs=3,
        default=None,
        metavar=("VX", "VY", "WZ"),
        help="Velocity command for locomotion tasks (m/s, m/s, rad/s)",
    )
    parser.add_argument(
        "--terrain-level",
        type=float,
        default=1.0,
        help="Terrain/clearance difficulty in [0.0, 1.0] for rough_walk & crawl (default: 1.0)",
    )
    parser.add_argument(
        "--push",
        action="store_true",
        help="Apply periodic horizontal trunk push impulses during evaluation",
    )
    parser.add_argument("--push-force", type=float, default=4.0, help="Push force magnitude (N)")
    parser.add_argument("--video", type=str, default=None, help="Optional output MP4 video path")
    parser.add_argument("--seed", type=int, default=0, help="Evaluation random seed")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    vel_cmd = tuple(args.vel_cmd) if args.vel_cmd is not None else None
    results = evaluate_policy(
        policy_path=args.policy,
        task=args.task,
        episodes=args.episodes,
        max_steps=args.max_steps,
        vel_cmd=vel_cmd,
        push=args.push,
        push_force_xy_n=args.push_force,
        terrain_level=args.terrain_level,
        video_path=args.video,
        seed=args.seed,
    )

    console = Console()
    table = Table(title=f"Hexapod Policy Evaluation ({results['task']})", show_header=True)
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value", justify="right")
    table.add_row("Policy", results["policy_path"])
    table.add_row("Backend", results["backend"])
    if results["task"] in ("rough_walk", "crawl"):
        table.add_row("Terrain Level", f"{results['terrain_level']:.2f}")
    table.add_row("Episodes", str(results["episodes"]))
    table.add_row("Mean Return", f"{results['mean_return']:.2f}")
    table.add_row(
        "Survival Steps",
        f"{results['mean_survival_steps']:.1f} / {results['max_steps']}",
    )
    table.add_row("Mean Height", f"{results['mean_height_mm']:.1f} mm")
    if results["task"] == "rough_walk":
        table.add_row("Max Local Obstacle Height", f"{results['max_local_ground_mm']:.1f} mm")
    if results["task"] == "crab_walk":
        table.add_row("Claw Ground Contacts", str(results["claw_ground_contacts"]))
    if results["task"] == "crawl":
        table.add_row("Ceiling Contacts", str(results["ceiling_contacts"]))
    table.add_row("Max Tilt (Roll/Pitch)", f"{results['max_tilt_deg']:.2f} deg")
    table.add_row("Peak Torque", f"{results['peak_torque_nm']:.3f} N*m")
    table.add_row(
        "KBT 12V BMS Current (Mean / Peak)",
        f"{results['mean_current_a']:.2f} A / {results['peak_current_a']:.2f} A",
    )
    if args.push:
        table.add_row("External Pushes Applied", str(results["total_pushes"]))
    if results["video_path"]:
        table.add_row("Saved Video", results["video_path"])
    console.print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
