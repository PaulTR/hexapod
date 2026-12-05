"""Pure-PyTorch Proximal Policy Optimization (PPO) for the 18-DOF Hexapod.

Includes:
- ``RunningMeanStd`` (pure NumPy Welford online observation normalizer)
- ``ActorCritic`` (`[256, 128]` Tanh MLP with orthogonal init & learnable ``log_std``)
- ``ActorExportWrapper`` (bakes ``clamp((obs - mean) / std, -10, 10)`` and ``tanh``
  directly into the exported ONNX graph so runtime output is already in ``[-1, 1]``)
- ``PPOTrainer`` (GAE, clipped surrogate, value clipping, entropy bonus, Adam + cosine
  LR decay, gradient norm clipping, and checkpoint save/load)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.distributions import Normal

    HAS_TORCH = True
except ImportError:  # pragma: no cover - optional dependency on dev machines
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    Normal = None  # type: ignore[assignment]
    HAS_TORCH = False


def _require_torch() -> None:
    if not HAS_TORCH:
        raise ImportError(
            "PyTorch is required for PPO training and checkpointing. "
            "Install RL extras with: uv sync --extra rl"
        )


class RunningMeanStd:
    """Parallel Welford online tracker for observation mean and variance."""

    def __init__(self, shape: Tuple[int, ...], epsilon: float = 1e-4) -> None:
        self.shape = tuple(int(s) for s in shape)
        self.mean = np.zeros(self.shape, dtype=np.float64)
        self.var = np.ones(self.shape, dtype=np.float64)
        self.count = float(epsilon)

    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == len(self.shape):
            arr = arr[np.newaxis, ...]
        batch_count = int(arr.shape[0])
        if batch_count == 0:
            return
        batch_mean = np.mean(arr, axis=0)
        batch_var = np.var(arr, axis=0)
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(
        self,
        batch_mean: np.ndarray,
        batch_var: np.ndarray,
        batch_count: int,
    ) -> None:
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * (self.count * batch_count / tot_count)
        self.mean = new_mean
        self.var = np.maximum(m2 / tot_count, 1e-8)
        self.count = float(tot_count)

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(np.maximum(self.var, 1e-8))

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        norm = (arr - self.mean) / np.maximum(self.std, 1e-4)
        if clip is not None and clip > 0.0:
            norm = np.clip(norm, -clip, clip)
        return norm.astype(np.float32)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "shape": list(self.shape),
            "mean": self.mean.astype(np.float64).tolist(),
            "var": self.var.astype(np.float64).tolist(),
            "count": float(self.count),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.mean = np.asarray(state["mean"], dtype=np.float64).reshape(self.shape)
        self.var = np.maximum(np.asarray(state["var"], dtype=np.float64).reshape(self.shape), 1e-8)
        self.count = float(state["count"])


@dataclass
class PPOConfig:
    """Hyperparameters for parallel MuJoCo PPO training."""

    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_clip_eps: float = 0.2
    ent_coef: float = 0.005
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    lr: float = 3e-4
    min_lr: float = 1e-5
    epochs: int = 6
    minibatch_size: int = 256
    rollout_steps: int = 256
    hidden_sizes: Tuple[int, ...] = (256, 128)
    obs_clip: float = 10.0
    init_log_std: float = -0.5


def resolve_device(device: str = "auto") -> str:
    """Resolve ``auto|cpu|cuda`` into a concrete PyTorch device string."""
    _require_torch()
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return str(device)


if HAS_TORCH:

    def _build_mlp(
        in_dim: int,
        out_dim: int,
        hidden_sizes: Sequence[int],
        out_gain: float,
    ) -> nn.Sequential:
        layers: List[nn.Module] = []
        prev_dim = int(in_dim)
        for h in hidden_sizes:
            lin = nn.Linear(prev_dim, int(h))
            nn.init.orthogonal_(lin.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(lin.bias)
            layers.append(lin)
            layers.append(nn.Tanh())
            prev_dim = int(h)
        out_lin = nn.Linear(prev_dim, int(out_dim))
        nn.init.orthogonal_(out_lin.weight, gain=float(out_gain))
        nn.init.zeros_(out_lin.bias)
        layers.append(out_lin)
        return nn.Sequential(*layers)

    class ActorCritic(nn.Module):
        """Separate Tanh MLP Actor-Critic with orthogonal init and learnable log_std."""

        def __init__(
            self,
            obs_dim: int,
            action_dim: int,
            hidden_sizes: Sequence[int] = (256, 128),
            init_log_std: float = -0.5,
        ) -> None:
            super().__init__()
            self.obs_dim = int(obs_dim)
            self.action_dim = int(action_dim)
            self.hidden_sizes = tuple(int(h) for h in hidden_sizes)

            # Small output gain (0.01) starts policy near neutral stand (action ~ 0)
            self.actor_net = _build_mlp(self.obs_dim, self.action_dim, self.hidden_sizes, out_gain=0.01)
            self.critic_net = _build_mlp(self.obs_dim, 1, self.hidden_sizes, out_gain=1.0)
            self.log_std = nn.Parameter(torch.full((self.action_dim,), float(init_log_std)))

        def actor_mean(self, obs_norm: torch.Tensor) -> torch.Tensor:
            """Return bounded deterministic action mean in [-1, 1]."""
            return torch.tanh(self.actor_net(obs_norm))

        def value(self, obs_norm: torch.Tensor) -> torch.Tensor:
            return self.critic_net(obs_norm).squeeze(-1)

        def act(
            self,
            obs_norm: torch.Tensor,
            deterministic: bool = False,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            mean = self.actor_mean(obs_norm)
            std = torch.exp(self.log_std.clamp(-5.0, 1.0)).expand_as(mean)
            dist = Normal(mean, std)
            action = mean if deterministic else dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)
            value = self.value(obs_norm)
            return action, log_prob, value

        def evaluate_actions(
            self,
            obs_norm: torch.Tensor,
            actions: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            mean = self.actor_mean(obs_norm)
            std = torch.exp(self.log_std.clamp(-5.0, 1.0)).expand_as(mean)
            dist = Normal(mean, std)
            log_prob = dist.log_prob(actions).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)
            value = self.value(obs_norm)
            return log_prob, entropy, value

        def extract_actor_layers(self) -> List[Dict[str, Any]]:
            """Extract actor Linear layers as JSON-serializable weights & biases."""
            out: List[Dict[str, Any]] = []
            for module in self.actor_net.modules():
                if isinstance(module, nn.Linear):
                    out.append(
                        {
                            "weight": module.weight.detach().cpu().numpy().astype(np.float32).tolist(),
                            "bias": module.bias.detach().cpu().numpy().astype(np.float32).tolist(),
                        }
                    )
            return out

    class ActorExportWrapper(nn.Module):
        """Self-contained inference graph baking obs normalization + tanh output for ONNX."""

        def __init__(
            self,
            actor_critic: ActorCritic,
            obs_mean: np.ndarray,
            obs_std: np.ndarray,
            obs_clip: float = 10.0,
        ) -> None:
            super().__init__()
            self.actor_net = actor_critic.actor_net
            mean_t = torch.as_tensor(np.asarray(obs_mean, dtype=np.float32))
            std_t = torch.as_tensor(np.maximum(np.asarray(obs_std, dtype=np.float32), 1e-4))
            clip_t = torch.tensor(float(obs_clip), dtype=torch.float32)
            self.register_buffer("obs_mean", mean_t)
            self.register_buffer("obs_std", std_t)
            self.register_buffer("obs_clip", clip_t)

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            obs_norm = torch.clamp((obs - self.obs_mean) / self.obs_std, -self.obs_clip, self.obs_clip)
            return torch.tanh(self.actor_net(obs_norm))

else:

    class ActorCritic:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()

    class ActorExportWrapper:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()


class PPOTrainer:
    """On-policy PPO trainer with GAE, value clipping, cosine LR decay, and checkpointing."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        num_envs: int,
        config: Optional[PPOConfig] = None,
        device: str = "auto",
        total_steps: int = 500_000,
    ) -> None:
        _require_torch()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.num_envs = int(num_envs)
        self.config = config or PPOConfig()
        self.device = torch.device(resolve_device(device))

        self.model = ActorCritic(
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            hidden_sizes=self.config.hidden_sizes,
            init_log_std=self.config.init_log_std,
        ).to(self.device)
        self.obs_rms = RunningMeanStd(shape=(self.obs_dim,))
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.lr, eps=1e-5)

        steps_per_update = max(1, self.config.rollout_steps * self.num_envs)
        self.total_updates = max(1, math.ceil(int(total_steps) / steps_per_update))
        self.update_count = 0

    def _set_cosine_lr(self) -> float:
        progress = min(1.0, self.update_count / max(1, self.total_updates))
        lr = self.config.min_lr + 0.5 * (self.config.lr - self.config.min_lr) * (
            1.0 + math.cos(math.pi * progress)
        )
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return float(lr)

    def collect_rollout(
        self,
        vec_env: Any,
        obs: np.ndarray,
        ep_returns: np.ndarray,
        ep_lengths: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, Any]]:
        """Collect ``rollout_steps`` parallel transitions and compute GAE advantages."""
        T = self.config.rollout_steps
        N = self.num_envs

        buf_obs = np.zeros((T, N, self.obs_dim), dtype=np.float32)
        buf_actions = np.zeros((T, N, self.action_dim), dtype=np.float32)
        buf_log_probs = np.zeros((T, N), dtype=np.float32)
        buf_rewards = np.zeros((T, N), dtype=np.float32)
        buf_dones = np.zeros((T, N), dtype=np.float32)
        buf_values = np.zeros((T, N), dtype=np.float32)
        buf_bootstrap = np.zeros((T, N), dtype=np.float32)

        completed_returns: List[float] = []
        completed_lengths: List[int] = []
        heights_m: List[float] = []
        currents_a: List[float] = []

        self.model.eval()
        for t in range(T):
            self.obs_rms.update(obs)
            obs_norm = self.obs_rms.normalize(obs, clip=self.config.obs_clip)
            buf_obs[t] = obs_norm

            with torch.no_grad():
                obs_t = torch.as_tensor(obs_norm, dtype=torch.float32, device=self.device)
                act_t, logp_t, val_t = self.model.act(obs_t, deterministic=False)

            raw_actions = act_t.cpu().numpy()
            env_actions = np.clip(raw_actions, -1.0, 1.0)
            next_obs, rewards, terminateds, truncateds, infos = vec_env.step(env_actions)

            dones = np.logical_or(terminateds, truncateds)
            buf_actions[t] = raw_actions
            buf_log_probs[t] = logp_t.cpu().numpy()
            buf_rewards[t] = rewards
            buf_dones[t] = dones.astype(np.float32)
            buf_values[t] = val_t.cpu().numpy()

            ep_returns += rewards
            ep_lengths += 1

            for idx in range(N):
                info = infos[idx]
                src_info = info.get("final_info", info)
                if "trunk_pos" in src_info:
                    heights_m.append(float(src_info["trunk_pos"][2]))
                if "battery_current_a" in src_info:
                    currents_a.append(float(src_info["battery_current_a"]))

                # Time-limit truncation bootstrapping (do not zero out value on max_steps)
                if truncateds[idx] and not terminateds[idx] and "final_observation" in info:
                    fin_norm = self.obs_rms.normalize(info["final_observation"], clip=self.config.obs_clip)
                    with torch.no_grad():
                        fin_v = self.model.value(
                            torch.as_tensor(fin_norm[np.newaxis, :], dtype=torch.float32, device=self.device)
                        ).item()
                    buf_bootstrap[t, idx] = self.config.gamma * float(fin_v)

                if dones[idx]:
                    completed_returns.append(float(ep_returns[idx]))
                    completed_lengths.append(int(ep_lengths[idx]))
                    ep_returns[idx] = 0.0
                    ep_lengths[idx] = 0

            obs = next_obs

        # Bootstrap value at end of rollout
        next_obs_norm = self.obs_rms.normalize(obs, clip=self.config.obs_clip)
        with torch.no_grad():
            next_val = self.model.value(
                torch.as_tensor(next_obs_norm, dtype=torch.float32, device=self.device)
            ).cpu().numpy()

        # Generalized Advantage Estimation (GAE)
        advantages = np.zeros((T, N), dtype=np.float32)
        last_gae = np.zeros(N, dtype=np.float32)
        for t in reversed(range(T)):
            next_non_terminal = 1.0 - buf_dones[t]
            next_v = next_val if t == T - 1 else buf_values[t + 1]
            delta = (
                buf_rewards[t]
                + buf_bootstrap[t]
                + self.config.gamma * next_v * next_non_terminal
                - buf_values[t]
            )
            last_gae = delta + self.config.gamma * self.config.gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae
        returns = advantages + buf_values

        batch = {
            "obs": buf_obs.reshape(-1, self.obs_dim),
            "actions": buf_actions.reshape(-1, self.action_dim),
            "log_probs": buf_log_probs.reshape(-1),
            "values": buf_values.reshape(-1),
            "advantages": advantages.reshape(-1),
            "returns": returns.reshape(-1),
        }
        stats = {
            "completed_returns": completed_returns,
            "completed_lengths": completed_lengths,
            "mean_height_m": float(np.mean(heights_m)) if heights_m else 0.0,
            "mean_current_a": float(np.mean(currents_a)) if currents_a else 0.0,
        }
        return obs, batch, stats

    def update(self, batch: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Run PPO clipped surrogate + value + entropy optimization epochs."""
        self.model.train()
        lr = self._set_cosine_lr()

        obs_t = torch.as_tensor(batch["obs"], dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(batch["actions"], dtype=torch.float32, device=self.device)
        old_logp_t = torch.as_tensor(batch["log_probs"], dtype=torch.float32, device=self.device)
        old_val_t = torch.as_tensor(batch["values"], dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(batch["returns"], dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(batch["advantages"], dtype=torch.float32, device=self.device)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)

        batch_size = int(obs_t.shape[0])
        mb_size = min(batch_size, int(self.config.minibatch_size))

        pg_losses: List[float] = []
        vf_losses: List[float] = []
        entropies: List[float] = []
        approx_kls: List[float] = []

        for _ in range(self.config.epochs):
            perm = torch.randperm(batch_size, device=self.device)
            for start in range(0, batch_size, mb_size):
                idx = perm[start : start + mb_size]
                new_logp, entropy, new_val = self.model.evaluate_actions(obs_t[idx], act_t[idx])

                log_ratio = new_logp - old_logp_t[idx]
                ratio = torch.exp(log_ratio)
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    approx_kls.append(float(approx_kl))

                mb_adv = adv_t[idx]
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Clipped value loss
                mb_ret = ret_t[idx]
                mb_old_v = old_val_t[idx]
                v_clipped = mb_old_v + torch.clamp(
                    new_val - mb_old_v, -self.config.vf_clip_eps, self.config.vf_clip_eps
                )
                vf_loss_unclipped = (new_val - mb_ret) ** 2
                vf_loss_clipped = (v_clipped - mb_ret) ** 2
                vf_loss = 0.5 * torch.max(vf_loss_unclipped, vf_loss_clipped).mean()

                ent_mean = entropy.mean()
                loss = pg_loss + self.config.vf_coef * vf_loss - self.config.ent_coef * ent_mean

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                vf_losses.append(float(vf_loss.item()))
                entropies.append(float(ent_mean.item()))

        self.update_count += 1
        return {
            "lr": lr,
            "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
            "vf_loss": float(np.mean(vf_losses)) if vf_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
        }

    def save_checkpoint(
        self,
        path: Path | str,
        *,
        step: int,
        best_return: float,
        metadata: Dict[str, Any],
    ) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "hidden_sizes": list(self.config.hidden_sizes),
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "obs_rms": self.obs_rms.state_dict(),
            "config": asdict(self.config),
            "step": int(step),
            "update_count": int(self.update_count),
            "best_return": float(best_return),
            "metadata": dict(metadata),
        }
        torch.save(payload, out_path)
        return out_path

    def load_checkpoint(self, path: Path | str) -> Dict[str, Any]:
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "obs_rms" in ckpt:
            self.obs_rms.load_state_dict(ckpt["obs_rms"])
        self.update_count = int(ckpt.get("update_count", 0))
        return ckpt
