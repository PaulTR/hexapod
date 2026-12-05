"""Parallel MuJoCo PPO training CLI (`hexapod-train`) for Hexapod stand & walk policies.

Example usage on Linux (CPU or NVIDIA CUDA GPU):
    uv sync --extra rl
    uv run hexapod-train --task stand --total-steps 500000 --export models/policies/stand_policy.onnx
    uv run hexapod-train --task walk  --total-steps 2000000 --export models/policies/walk_policy.onnx
"""

from __future__ import annotations

import argparse
import collections
import os
import time
from pathlib import Path
from typing import Any, Deque, Dict, Optional, Sequence

import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from hexapod.env import DomainRandomizationConfig
from rl.export_onnx import build_policy_metadata, export_policy
from rl.ppo import PPOConfig, PPOTrainer, _require_torch
from rl.vec_env import DummyVecEnv, SubprocVecEnv, make_hexapod_env_fn


def _build_dr_config(task: str, enabled: bool) -> DomainRandomizationConfig:
    if not enabled:
        return DomainRandomizationConfig(enabled=False)
    if task == "stand":
        return DomainRandomizationConfig(
            enabled=True,
            mass_scale_range=(0.90, 1.10),
            friction_scale_range=(0.75, 1.25),
            motor_strength_range=(0.90, 1.10),
            init_pos_noise_rad=0.20,
            obs_noise_rad=0.015,
            action_delay_steps=1,
            push_interval_steps=75,
            push_force_xy_n=4.0,
            randomize_vel_cmd=False,
        )
    return DomainRandomizationConfig(
        enabled=True,
        mass_scale_range=(0.90, 1.10),
        friction_scale_range=(0.75, 1.25),
        motor_strength_range=(0.90, 1.10),
        init_pos_noise_rad=0.05,
        obs_noise_rad=0.015,
        action_delay_steps=1,
        push_interval_steps=100,
        push_force_xy_n=3.0,
        randomize_vel_cmd=True,
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    default_envs = min(8, os.cpu_count() or 1)
    parser = argparse.ArgumentParser(
        description="Train an 18-DOF Hexapod stand or walk policy with parallel MuJoCo PPO."
    )
    parser.add_argument("--task", choices=("stand", "walk"), default="stand", help="Training task")
    parser.add_argument("--total-steps", type=int, default=500_000, help="Total environment steps")
    parser.add_argument("--num-envs", type=int, default=default_envs, help="Parallel MuJoCo envs")
    parser.add_argument("--rollout-steps", type=int, default=256, help="Steps per env per PPO update")
    parser.add_argument("--epochs", type=int, default=6, help="PPO epochs per update")
    parser.add_argument("--minibatch-size", type=int, default=256, help="PPO minibatch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="Initial Adam learning rate")
    parser.add_argument("--history-len", type=int, default=3, help="Proprioceptive frame history length")
    parser.add_argument("--action-scale", type=float, default=0.45, help="Action delta scale (rad)")
    parser.add_argument("--max-steps", type=int, default=1000, help="Max episode length (steps @ 50 Hz)")
    parser.add_argument(
        "--no-dr",
        action="store_true",
        help="Disable domain randomization (enabled by default for sim-to-real transfer)",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="Compute device")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--run-dir",
        type=str,
        default=None,
        help="Checkpoint directory (default: runs/<task>)",
    )
    parser.add_argument("--resume", type=str, default=None, help="Resume from saved checkpoint (.pt)")
    parser.add_argument(
        "--export",
        type=str,
        default=None,
        help="Export ONNX path (default: models/policies/<task>_policy.onnx)",
    )
    return parser.parse_args(argv)


def train(args: argparse.Namespace) -> Dict[str, Any]:
    """Run parallel PPO training, checkpointing, and ONNX + .policy.json export."""
    _require_torch()
    import torch

    console = Console()

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    run_dir = Path(args.run_dir) if args.run_dir else Path("runs") / args.task
    run_dir.mkdir(parents=True, exist_ok=True)
    export_path = (
        Path(args.export) if args.export else Path("models") / "policies" / f"{args.task}_policy.onnx"
    )

    dr_cfg = _build_dr_config(args.task, enabled=not args.no_dr)
    num_envs = max(1, int(args.num_envs))
    env_fns = [
        make_hexapod_env_fn(
            control_dt=0.02,
            max_steps=int(args.max_steps),
            action_scale=float(args.action_scale),
            domain_randomization=dr_cfg,
            task=args.task,
            obs_mode="proprio",
            history_len=int(args.history_len),
        )
        for _ in range(num_envs)
    ]

    vec_env = DummyVecEnv(env_fns) if num_envs == 1 else SubprocVecEnv(env_fns)
    ppo_cfg = PPOConfig(
        lr=float(args.lr),
        epochs=int(args.epochs),
        minibatch_size=int(args.minibatch_size),
        rollout_steps=int(args.rollout_steps),
    )

    trainer = PPOTrainer(
        obs_dim=vec_env.obs_dim,
        action_dim=vec_env.action_dim,
        num_envs=num_envs,
        config=ppo_cfg,
        device=args.device,
        total_steps=int(args.total_steps),
    )

    metadata = build_policy_metadata(
        task=args.task,
        obs_mode="proprio",
        history_len=int(args.history_len),
        action_scale=float(args.action_scale),
        control_dt=0.02,
    )

    global_step = 0
    best_return = -float("inf")
    if args.resume:
        ckpt = trainer.load_checkpoint(args.resume)
        global_step = int(ckpt.get("step", 0))
        best_return = float(ckpt.get("best_return", -float("inf")))
        console.print(
            f"[cyan]Resumed from {args.resume} at step {global_step:,} (best_return={best_return:.2f})[/cyan]"
        )

    console.print(
        Panel.fit(
            f"[bold cyan]Hexapod Parallel PPO Training[/bold cyan]\n"
            f"Task: [bold]{args.task}[/bold] | Obs: proprio ({vec_env.obs_dim}-dim, H={args.history_len}) | "
            f"Envs: {num_envs} | Device: {trainer.device}\n"
            f"DR: {'ON' if dr_cfg.enabled else 'OFF'} | Target Steps: {args.total_steps:,} | "
            f"Export: {export_path}",
            border_style="cyan",
        )
    )

    recent_returns: Deque[float] = collections.deque(maxlen=40)
    recent_lengths: Deque[int] = collections.deque(maxlen=40)
    ep_returns = np.zeros(num_envs, dtype=np.float64)
    ep_lengths = np.zeros(num_envs, dtype=np.int64)

    latest_ckpt_path = run_dir / "checkpoint_latest.pt"
    best_ckpt_path = run_dir / "checkpoint_best.pt"
    steps_per_update = ppo_cfg.rollout_steps * num_envs

    t_start = time.perf_counter()
    interrupted = False
    try:
        obs, _ = vec_env.reset(seed=int(args.seed))
        update_idx = 0
        while global_step < int(args.total_steps):
            t_upd = time.perf_counter()
            obs, batch, rollout_stats = trainer.collect_rollout(vec_env, obs, ep_returns, ep_lengths)
            opt_stats = trainer.update(batch)

            global_step += steps_per_update
            update_idx += 1

            recent_returns.extend(rollout_stats["completed_returns"])
            recent_lengths.extend(rollout_stats["completed_lengths"])

            mean_ret = float(np.mean(recent_returns)) if recent_returns else float(np.mean(ep_returns))
            mean_len = float(np.mean(recent_lengths)) if recent_lengths else float(np.mean(ep_lengths))
            upd_dt = max(time.perf_counter() - t_upd, 1e-6)
            sps = steps_per_update / upd_dt

            # Save best & periodic checkpoints
            if recent_returns and mean_ret > best_return:
                best_return = mean_ret
                trainer.save_checkpoint(
                    best_ckpt_path,
                    step=global_step,
                    best_return=best_return,
                    metadata=metadata,
                )
            if update_idx % 10 == 0 or global_step >= int(args.total_steps):
                trainer.save_checkpoint(
                    latest_ckpt_path,
                    step=global_step,
                    best_return=best_return,
                    metadata=metadata,
                )

            console.print(
                f"[bold]Step {global_step:>8,}/{args.total_steps:,}[/bold] | "
                f"SPS {sps:>6.0f} | "
                f"Ret {mean_ret:>7.1f} | "
                f"Len {mean_len:>5.0f} | "
                f"H {rollout_stats['mean_height_m'] * 1e3:>5.1f}mm | "
                f"BMS {rollout_stats['mean_current_a']:>4.2f}A | "
                f"LR {opt_stats['lr']:.1e}"
            )
    except KeyboardInterrupt:
        interrupted = True
        console.print("\n[yellow]Interrupted by Ctrl+C — saving latest checkpoint & exporting ONNX...[/yellow]")
    finally:
        vec_env.close()

    # Always save latest checkpoint on exit
    trainer.save_checkpoint(
        latest_ckpt_path,
        step=global_step,
        best_return=best_return,
        metadata=metadata,
    )

    # Prefer best checkpoint for export if it exists and training ran cleanly
    export_src = best_ckpt_path if (best_ckpt_path.exists() and not interrupted) else latest_ckpt_path
    if export_src == best_ckpt_path:
        trainer.load_checkpoint(best_ckpt_path)

    export_summary = export_policy(
        actor_critic=trainer.model,
        obs_rms=trainer.obs_rms,
        metadata=metadata,
        onnx_path=export_path,
        verify=True,
        obs_clip=ppo_cfg.obs_clip,
    )

    elapsed_s = time.perf_counter() - t_start
    table = Table(title="Training & Export Summary", show_header=False)
    table.add_row("Total Steps", f"{global_step:,} ({elapsed_s:.1f}s)")
    table.add_row("Best Mean Return", f"{best_return:.2f}" if best_return > -float("inf") else "N/A")
    table.add_row("Latest Checkpoint", str(latest_ckpt_path))
    table.add_row("Exported ONNX", str(export_summary["onnx_path"]))
    table.add_row("Exported Metadata", str(export_summary["json_path"]))
    if export_summary["verified_ort"]:
        table.add_row("ORT Parity", f"PASS (max err {export_summary['max_abs_err_ort']:.2e})")
    console.print(table)

    return {
        "global_step": global_step,
        "best_return": best_return,
        "latest_checkpoint": str(latest_ckpt_path),
        "export": export_summary,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
