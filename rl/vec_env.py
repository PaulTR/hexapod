"""Vectorized MuJoCo environment wrappers (`DummyVecEnv` and `SubprocVecEnv`).

Designed for high-throughput parallel rollouts on Linux & macOS with zero
external RL framework dependencies. Automatically resets terminated/truncated
sub-environments and attaches ``final_observation`` and ``final_info`` to each
completed episode's info dictionary.
"""

from __future__ import annotations

import multiprocessing as mp
import sys
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from hexapod.env import DomainRandomizationConfig, HexapodEnv


class _HexapodEnvFactory:
    """Picklable top-level factory for constructing HexapodEnv inside subprocesses."""

    def __init__(
        self,
        *,
        model_path: Optional[str] = None,
        control_dt: float = 0.02,
        max_steps: int = 1000,
        action_scale: float = 0.45,
        vel_cmd: Tuple[float, float, float] = (0.16, 0.0, 0.0),
        domain_randomization: DomainRandomizationConfig | bool = False,
        task: str = "stand",
        obs_mode: str = "proprio",
        history_len: int = 3,
        terrain_level: float = 1.0,
    ) -> None:
        self.model_path = str(model_path) if model_path is not None else None
        self.control_dt = float(control_dt)
        self.max_steps = int(max_steps)
        self.action_scale = float(action_scale)
        self.vel_cmd = tuple(float(v) for v in vel_cmd)
        self.domain_randomization = domain_randomization
        self.task = str(task)
        self.obs_mode = str(obs_mode)
        self.history_len = int(history_len)
        self.terrain_level = float(terrain_level)

    def __call__(self) -> HexapodEnv:
        return HexapodEnv(
            model_path=Path(self.model_path) if self.model_path is not None else None,
            control_dt=self.control_dt,
            max_steps=self.max_steps,
            action_scale=self.action_scale,
            vel_cmd=self.vel_cmd,
            domain_randomization=self.domain_randomization,
            task=self.task,
            obs_mode=self.obs_mode,
            history_len=self.history_len,
            terrain_level=self.terrain_level,
        )


def make_hexapod_env_fn(
    *,
    model_path: Path | str | None = None,
    control_dt: float = 0.02,
    max_steps: int = 1000,
    action_scale: float = 0.45,
    vel_cmd: Tuple[float, float, float] = (0.16, 0.0, 0.0),
    domain_randomization: DomainRandomizationConfig | bool = False,
    task: str = "stand",
    obs_mode: str = "proprio",
    history_len: int = 3,
    terrain_level: float = 1.0,
) -> Callable[[], HexapodEnv]:
    """Return a picklable factory callable creating a configured ``HexapodEnv``."""
    return _HexapodEnvFactory(
        model_path=str(model_path) if model_path is not None else None,
        control_dt=control_dt,
        max_steps=max_steps,
        action_scale=action_scale,
        vel_cmd=vel_cmd,
        domain_randomization=domain_randomization,
        task=task,
        obs_mode=obs_mode,
        history_len=history_len,
        terrain_level=terrain_level,
    )


class DummyVecEnv:
    """Sequential vectorized wrapper executing environments in the current process."""

    def __init__(self, env_fns: Sequence[Callable[[], Any]]) -> None:
        if not env_fns:
            raise ValueError("DummyVecEnv requires at least one env factory.")
        self.envs = [fn() for fn in env_fns]
        self.num_envs = len(self.envs)
        self.obs_dim = int(self.envs[0].obs_dim)
        self.action_dim = int(self.envs[0].action_dim)
        self._closed = False

    def reset(
        self,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        obs_list: List[np.ndarray] = []
        infos: List[Dict[str, Any]] = []
        for idx, env in enumerate(self.envs):
            env_seed = None if seed is None else int(seed) + idx
            obs, info = env.reset(seed=env_seed)
            obs_list.append(np.asarray(obs, dtype=np.float32))
            infos.append(info)
        return np.stack(obs_list, axis=0), infos

    def step(
        self,
        actions: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        act_arr = np.asarray(actions, dtype=np.float64)
        if act_arr.shape != (self.num_envs, self.action_dim):
            raise ValueError(
                f"Expected actions shape {(self.num_envs, self.action_dim)}, got {act_arr.shape}."
            )

        obs_list: List[np.ndarray] = []
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        terminateds = np.zeros(self.num_envs, dtype=bool)
        truncateds = np.zeros(self.num_envs, dtype=bool)
        infos: List[Dict[str, Any]] = []

        for idx, env in enumerate(self.envs):
            obs, rew, term, trunc, info = env.step(act_arr[idx])
            rewards[idx] = float(rew)
            terminateds[idx] = bool(term)
            truncateds[idx] = bool(trunc)
            if term or trunc:
                final_obs = np.asarray(obs, dtype=np.float32)
                final_info = dict(info)
                obs_reset, reset_info = env.reset()
                reset_info = dict(reset_info)
                reset_info["final_observation"] = final_obs
                reset_info["final_info"] = final_info
                obs_list.append(np.asarray(obs_reset, dtype=np.float32))
                infos.append(reset_info)
            else:
                obs_list.append(np.asarray(obs, dtype=np.float32))
                infos.append(info)

        return np.stack(obs_list, axis=0), rewards, terminateds, truncateds, infos

    def set_terrain_level(self, level: float) -> None:
        """Update procedural terrain difficulty level in [0.0, 1.0] across all sub-envs."""
        lvl = float(level)
        for env in self.envs:
            if hasattr(env, "set_terrain_level"):
                env.set_terrain_level(lvl)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for env in self.envs:
            try:
                env.close()
            except Exception:
                pass

    def __enter__(self) -> "DummyVecEnv":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def _subproc_worker(
    remote: Connection,
    parent_remote: Connection,
    env_fn: Callable[[], Any],
) -> None:
    parent_remote.close()
    env = env_fn()
    try:
        while True:
            cmd, payload = remote.recv()
            if cmd == "step":
                obs, rew, term, trunc, info = env.step(payload)
                if term or trunc:
                    final_obs = np.asarray(obs, dtype=np.float32)
                    final_info = {
                        k: v for k, v in info.items() if k != "obs_dict"
                    }
                    obs_reset, reset_info = env.reset()
                    out_info = {k: v for k, v in reset_info.items() if k != "obs_dict"}
                    out_info["final_observation"] = final_obs
                    out_info["final_info"] = final_info
                    remote.send((np.asarray(obs_reset, dtype=np.float32), float(rew), bool(term), bool(trunc), out_info))
                else:
                    out_info = {k: v for k, v in info.items() if k != "obs_dict"}
                    remote.send((np.asarray(obs, dtype=np.float32), float(rew), bool(term), bool(trunc), out_info))
            elif cmd == "reset":
                obs, info = env.reset(seed=payload)
                out_info = {k: v for k, v in info.items() if k != "obs_dict"}
                remote.send((np.asarray(obs, dtype=np.float32), out_info))
            elif cmd == "get_spaces":
                remote.send((int(env.obs_dim), int(env.action_dim)))
            elif cmd == "set_terrain_level":
                if hasattr(env, "set_terrain_level"):
                    env.set_terrain_level(float(payload))
                remote.send(True)
            elif cmd == "close":
                remote.close()
                break
            else:
                raise NotImplementedError(f"Unknown worker command: {cmd!r}")
    except EOFError:
        pass
    finally:
        try:
            env.close()
        except Exception:
            pass


class SubprocVecEnv:
    """Multi-process vectorized environment wrapper for parallel MuJoCo rollouts."""

    def __init__(
        self,
        env_fns: Sequence[Callable[[], Any]],
        start_method: Optional[str] = None,
    ) -> None:
        if not env_fns:
            raise ValueError("SubprocVecEnv requires at least one env factory.")

        if start_method is None:
            available = mp.get_all_start_methods()
            if sys.platform.startswith("linux") and "forkserver" in available:
                start_method = "forkserver"
            else:
                start_method = "spawn"

        ctx = mp.get_context(start_method)
        self.num_envs = len(env_fns)
        self._closed = False
        self._remotes: List[Connection] = []
        self._work_remotes: List[Connection] = []
        self._processes: List[mp.Process] = []

        for fn in env_fns:
            parent_remote, work_remote = ctx.Pipe()
            proc = ctx.Process(
                target=_subproc_worker,
                args=(work_remote, parent_remote, fn),
                daemon=True,
            )
            proc.start()
            work_remote.close()
            self._remotes.append(parent_remote)
            self._work_remotes.append(work_remote)
            self._processes.append(proc)

        self._remotes[0].send(("get_spaces", None))
        self.obs_dim, self.action_dim = self._remotes[0].recv()

    def reset(
        self,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        for idx, remote in enumerate(self._remotes):
            env_seed = None if seed is None else int(seed) + idx
            remote.send(("reset", env_seed))
        results = [remote.recv() for remote in self._remotes]
        obs_list, infos = zip(*results)
        return np.stack(obs_list, axis=0), list(infos)

    def step(
        self,
        actions: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        act_arr = np.asarray(actions, dtype=np.float64)
        if act_arr.shape != (self.num_envs, self.action_dim):
            raise ValueError(
                f"Expected actions shape {(self.num_envs, self.action_dim)}, got {act_arr.shape}."
            )
        for remote, act in zip(self._remotes, act_arr):
            remote.send(("step", act))
        results = [remote.recv() for remote in self._remotes]
        obs_list, rews, terms, truncs, infos = zip(*results)
        return (
            np.stack(obs_list, axis=0),
            np.asarray(rews, dtype=np.float32),
            np.asarray(terms, dtype=bool),
            np.asarray(truncs, dtype=bool),
            list(infos),
        )

    def set_terrain_level(self, level: float) -> None:
        """Update procedural terrain difficulty level in [0.0, 1.0] across all worker processes."""
        lvl = float(level)
        for remote in self._remotes:
            remote.send(("set_terrain_level", lvl))
        for remote in self._remotes:
            remote.recv()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for remote in self._remotes:
            try:
                remote.send(("close", None))
            except Exception:
                pass
            try:
                remote.close()
            except Exception:
                pass
        for proc in self._processes:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()

    def __enter__(self) -> "SubprocVecEnv":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
