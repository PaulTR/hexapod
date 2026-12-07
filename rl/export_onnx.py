"""ONNX + companion `.policy.json` exporter and pure-NumPy fallback evaluator.

Exports trained PyTorch ``ActorCritic`` policies to opset-17 ``<stem>.onnx``
with observation normalization (``RunningMeanStd``) and ``tanh`` output baked
directly into the ONNX graph, alongside a companion ``<stem>.policy.json``
containing exact sim-to-real schema metadata AND compact ``fallback_mlp``
weights for zero-dependency execution on Raspberry Pi 5 or test machines.

All JSON metadata and pure-NumPy fallback utilities work with ZERO PyTorch or
ONNX Runtime installed.
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from hexapod.env import VALID_RL_TASKS, default_neutral_q_for_task
from hexapod.spec import KINEMATICS, LEG_CONFIGS, SERVO

POLICY_SCHEMA_VERSION: int = 1

DEFAULT_JOINT_ORDER: Tuple[str, ...] = tuple(
    f"joint_{leg.name}_{suf}"
    for leg in LEG_CONFIGS
    for suf in ("coxa", "femur", "tibia")
)

DEFAULT_NEUTRAL_Q_RAD: Tuple[float, ...] = tuple(
    float(v) for v in np.tile(np.asarray(KINEMATICS.neutral_angles_rad, dtype=np.float64), 6)
)


def policy_json_path_for(model_path: Path | str) -> Path:
    """Resolve the companion ``<stem>.policy.json`` path for an ONNX or JSON policy path."""
    p = Path(model_path)
    if p.name.endswith(".policy.json"):
        return p
    if p.suffix.lower() == ".onnx":
        return p.with_suffix(".policy.json")
    return p.with_suffix(".policy.json")


def build_policy_metadata(
    *,
    task: str = "stand",
    obs_mode: str = "proprio",
    history_len: int = 3,
    action_scale: float = 0.45,
    control_dt: float = 0.02,
    no_load_speed_rad_s: float = SERVO.no_load_speed_rad_s,
    neutral_q_rad: Optional[Sequence[float]] = None,
    joint_order: Sequence[str] = DEFAULT_JOINT_ORDER,
    onnx_input_name: str = "obs",
    onnx_output_name: str = "action",
    obs_norm_baked_in_onnx: bool = True,
) -> Dict[str, Any]:
    """Construct canonical schema_version=1 metadata matching ``pi/policy_runner.py``."""
    if task not in VALID_RL_TASKS:
        raise ValueError(f"Unsupported task {task!r}; expected one of {VALID_RL_TASKS}.")
    if obs_mode != "proprio":
        raise ValueError(f"Exported Pi policy requires obs_mode='proprio', got {obs_mode!r}.")
    h = max(1, int(history_len))
    frame_dim = 57
    resolved_neutral = default_neutral_q_for_task(task) if neutral_q_rad is None else neutral_q_rad
    neutral_list = [float(v) for v in resolved_neutral]
    joint_list = [str(j) for j in joint_order]
    if len(neutral_list) != 18:
        raise ValueError(f"Expected 18 neutral_q_rad entries, got {len(neutral_list)}.")
    if len(joint_list) != 18:
        raise ValueError(f"Expected 18 joint_order entries, got {len(joint_list)}.")

    return {
        "schema_version": POLICY_SCHEMA_VERSION,
        "task": str(task),
        "obs_mode": "proprio",
        "frame_dim": frame_dim,
        "history_len": h,
        "obs_dim": frame_dim * h,
        "action_dim": 18,
        "action_scale": float(action_scale),
        "control_dt": float(control_dt),
        "no_load_speed_rad_s": float(no_load_speed_rad_s),
        "neutral_q_rad": neutral_list,
        "joint_order": joint_list,
        "onnx_input_name": str(onnx_input_name),
        "onnx_output_name": str(onnx_output_name),
        "obs_norm_baked_in_onnx": bool(obs_norm_baked_in_onnx),
    }


def make_fallback_mlp_dict(
    *,
    layers: Sequence[Dict[str, Any]],
    obs_mean: Sequence[float] | np.ndarray,
    obs_std: Sequence[float] | np.ndarray,
    activation: str = "tanh",
    output_activation: str = "tanh",
    obs_clip: float = 10.0,
) -> Dict[str, Any]:
    """Build a JSON-serializable ``fallback_mlp`` payload (pure NumPy, zero PyTorch)."""
    mean_arr = np.asarray(obs_mean, dtype=np.float64)
    std_arr = np.maximum(np.asarray(obs_std, dtype=np.float64), 1e-4)
    ser_layers: List[Dict[str, Any]] = []
    for layer in layers:
        w = np.asarray(layer["weight"], dtype=np.float64)
        b = np.asarray(layer["bias"], dtype=np.float64)
        if w.ndim != 2 or b.ndim != 1 or w.shape[0] != b.shape[0]:
            raise ValueError(
                f"Invalid dense layer shapes: weight={w.shape}, bias={b.shape} "
                "(expected [out_dim, in_dim] and [out_dim])."
            )
        ser_layers.append(
            {
                "weight": w.astype(np.float32).tolist(),
                "bias": b.astype(np.float32).tolist(),
            }
        )
    if not ser_layers:
        raise ValueError("fallback_mlp must contain at least one dense layer.")

    return {
        "activation": str(activation),
        "output_activation": str(output_activation),
        "obs_mean": mean_arr.astype(np.float32).tolist(),
        "obs_std": std_arr.astype(np.float32).tolist(),
        "obs_clip": float(obs_clip),
        "layers": ser_layers,
    }


def write_policy_json(
    json_path: Path | str,
    metadata: Dict[str, Any],
    fallback_mlp: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write a validated ``<stem>.policy.json`` file (pure NumPy, zero PyTorch required)."""
    out_path = Path(json_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = dict(metadata)
    payload.setdefault("schema_version", POLICY_SCHEMA_VERSION)
    payload.setdefault("obs_mode", "proprio")
    payload.setdefault("frame_dim", 57)
    payload.setdefault("action_dim", 18)
    payload.setdefault("no_load_speed_rad_s", float(SERVO.no_load_speed_rad_s))
    task_name = payload.get("task")
    default_neutral = (
        [float(v) for v in default_neutral_q_for_task(task_name)]
        if isinstance(task_name, str) and task_name in VALID_RL_TASKS
        else list(DEFAULT_NEUTRAL_Q_RAD)
    )
    payload.setdefault("neutral_q_rad", default_neutral)
    payload.setdefault("joint_order", list(DEFAULT_JOINT_ORDER))
    payload.setdefault("onnx_input_name", "obs")
    payload.setdefault("onnx_output_name", "action")
    payload.setdefault("obs_norm_baked_in_onnx", True)

    if "obs_dim" not in payload and "history_len" in payload:
        payload["obs_dim"] = int(payload["frame_dim"]) * int(payload["history_len"])

    if fallback_mlp is not None:
        payload["fallback_mlp"] = make_fallback_mlp_dict(
            layers=fallback_mlp["layers"],
            obs_mean=fallback_mlp["obs_mean"],
            obs_std=fallback_mlp["obs_std"],
            activation=fallback_mlp.get("activation", "tanh"),
            output_activation=fallback_mlp.get("output_activation", "tanh"),
            obs_clip=float(fallback_mlp.get("obs_clip", 10.0)),
        )

    validate_policy_metadata(payload)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path


def validate_policy_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Validate companion ``.policy.json`` metadata schema."""
    if int(meta.get("schema_version", -1)) != POLICY_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported policy schema_version={meta.get('schema_version')!r}; "
            f"expected {POLICY_SCHEMA_VERSION}."
        )
    if meta.get("obs_mode") != "proprio":
        raise ValueError(f"Unsupported obs_mode={meta.get('obs_mode')!r}; expected 'proprio'.")
    if int(meta.get("frame_dim", -1)) != 57:
        raise ValueError(f"Expected frame_dim=57, got {meta.get('frame_dim')!r}.")
    if int(meta.get("action_dim", -1)) != 18:
        raise ValueError(f"Expected action_dim=18, got {meta.get('action_dim')!r}.")
    history_len = int(meta.get("history_len", 0))
    if history_len < 1:
        raise ValueError(f"Invalid history_len={history_len}; must be >= 1.")
    obs_dim = int(meta.get("obs_dim", 0))
    if obs_dim != 57 * history_len:
        raise ValueError(f"Expected obs_dim={57 * history_len}, got {obs_dim}.")
    joint_order = list(meta.get("joint_order", ()))
    if joint_order != list(DEFAULT_JOINT_ORDER):
        raise ValueError(
            f"joint_order mismatch: expected {list(DEFAULT_JOINT_ORDER)}, got {joint_order}."
        )
    neutral_q = meta.get("neutral_q_rad", ())
    if len(neutral_q) != 18:
        raise ValueError(f"Expected 18 neutral_q_rad entries, got {len(neutral_q)}.")
    return meta


def load_policy_json(path: Path | str) -> Dict[str, Any]:
    """Load and validate a companion ``.policy.json`` file."""
    json_path = policy_json_path_for(path)
    if not json_path.exists():
        raise FileNotFoundError(f"Companion policy metadata not found: {json_path}")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    return validate_policy_metadata(data)


def _apply_activation_np(x: np.ndarray, name: Optional[str]) -> np.ndarray:
    if name is None or name in ("linear", "identity", "none", ""):
        return x
    low = str(name).lower()
    if low == "tanh":
        return np.tanh(x)
    if low == "relu":
        return np.maximum(x, 0.0)
    if low == "silu":
        return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
    raise ValueError(f"Unsupported activation {name!r}.")


class FallbackMLPPolicy:
    """Pure-NumPy evaluator for ``fallback_mlp`` weights stored in ``.policy.json``."""

    def __init__(self, fallback_mlp: Dict[str, Any]) -> None:
        self.activation = str(fallback_mlp.get("activation", "tanh"))
        self.output_activation = str(fallback_mlp.get("output_activation", "tanh"))
        self.obs_mean = np.asarray(fallback_mlp["obs_mean"], dtype=np.float32)
        self.obs_std = np.maximum(np.asarray(fallback_mlp["obs_std"], dtype=np.float32), 1e-4)
        self.obs_clip = float(fallback_mlp.get("obs_clip", 10.0))
        self.layers = [
            (
                np.asarray(layer["weight"], dtype=np.float32),
                np.asarray(layer["bias"], dtype=np.float32),
            )
            for layer in fallback_mlp["layers"]
        ]
        if not self.layers:
            raise ValueError("fallback_mlp has no layers.")

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float32)
        squeeze = arr.ndim == 1
        if squeeze:
            arr = arr[np.newaxis, :]
        x = (arr - self.obs_mean) / self.obs_std
        if self.obs_clip > 0.0:
            x = np.clip(x, -self.obs_clip, self.obs_clip)
        last_idx = len(self.layers) - 1
        for idx, (weight, bias) in enumerate(self.layers):
            x = x @ weight.T + bias
            act = self.output_activation if idx == last_idx else self.activation
            x = _apply_activation_np(x, act)
        return x[0] if squeeze else x


def export_policy(
    actor_critic: Any,
    obs_rms: Any,
    metadata: Dict[str, Any],
    onnx_path: Path | str,
    verify: bool = True,
    obs_clip: float = 10.0,
) -> Dict[str, Any]:
    """Export trained ``ActorCritic`` + ``RunningMeanStd`` to opset-17 ONNX + ``.policy.json``."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required to export ONNX policies. Install with: uv sync --extra rl"
        ) from exc

    from rl.ppo import ActorExportWrapper

    onnx_out = Path(onnx_path)
    if onnx_out.suffix.lower() != ".onnx":
        onnx_out = onnx_out.with_suffix(".onnx")
    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    json_out = policy_json_path_for(onnx_out)

    obs_mean = np.asarray(obs_rms.mean, dtype=np.float32)
    obs_std = np.maximum(np.asarray(obs_rms.std, dtype=np.float32), 1e-4)

    actor_cpu = actor_critic.to("cpu").eval()
    wrapper = ActorExportWrapper(actor_cpu, obs_mean=obs_mean, obs_std=obs_std, obs_clip=obs_clip).eval()

    obs_dim = int(actor_cpu.obs_dim)
    dummy_obs = torch.zeros((1, obs_dim), dtype=torch.float32)

    input_name = str(metadata.get("onnx_input_name", "obs"))
    output_name = str(metadata.get("onnx_output_name", "action"))

    export_kwargs: Dict[str, Any] = {
        "input_names": [input_name],
        "output_names": [output_name],
        "dynamic_axes": {input_name: {0: "batch"}, output_name: {0: "batch"}},
        "opset_version": 17,
        "do_constant_folding": True,
    }
    # Prefer stable legacy TorchScript exporter across PyTorch 2.3..2.9 when dynamo param exists
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(wrapper, dummy_obs, str(onnx_out), **export_kwargs)

    fallback_mlp = make_fallback_mlp_dict(
        layers=actor_cpu.extract_actor_layers(),
        obs_mean=obs_mean,
        obs_std=obs_std,
        activation="tanh",
        output_activation="tanh",
        obs_clip=obs_clip,
    )
    meta_full = dict(metadata)
    meta_full["obs_dim"] = obs_dim
    meta_full["onnx_input_name"] = input_name
    meta_full["onnx_output_name"] = output_name
    meta_full["obs_norm_baked_in_onnx"] = True
    write_policy_json(json_out, meta_full, fallback_mlp=fallback_mlp)

    verified_ort = False
    max_abs_err_ort: Optional[float] = None
    max_abs_err_fallback: Optional[float] = None

    if verify:
        rng = np.random.default_rng(12345)
        test_obs = rng.normal(0.0, 1.5, size=(4, obs_dim)).astype(np.float32)
        with torch.no_grad():
            pt_out = wrapper(torch.from_numpy(test_obs)).numpy()

        fb = FallbackMLPPolicy(fallback_mlp)
        fb_out = fb(test_obs)
        max_abs_err_fallback = float(np.max(np.abs(pt_out - fb_out)))
        if max_abs_err_fallback >= 1e-4:
            raise RuntimeError(
                f"Fallback MLP parity failed: max_abs_err={max_abs_err_fallback:.2e} (>= 1e-4)"
            )

        try:
            import onnxruntime as ort
        except ImportError:
            ort = None

        if ort is not None:
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 1
            sess_opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(onnx_out), sess_options=sess_opts, providers=["CPUExecutionProvider"])
            ort_out = sess.run([output_name], {input_name: test_obs})[0]
            max_abs_err_ort = float(np.max(np.abs(pt_out - ort_out)))
            verified_ort = True
            if max_abs_err_ort >= 1e-5:
                raise RuntimeError(
                    f"ONNX Runtime parity check failed: max_abs_err={max_abs_err_ort:.2e} (>= 1e-5)"
                )

    return {
        "onnx_path": str(onnx_out),
        "json_path": str(json_out),
        "verified_ort": verified_ort,
        "max_abs_err_ort": max_abs_err_ort,
        "max_abs_err_fallback": max_abs_err_fallback,
    }


def export_checkpoint_to_onnx(
    checkpoint_path: Path | str,
    onnx_path: Path | str,
    verify: bool = True,
) -> Dict[str, Any]:
    """Load a saved ``checkpoint.pt`` and export ``<stem>.onnx`` + ``<stem>.policy.json``."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required to load checkpoints and export ONNX policies. "
            "Install with: uv sync --extra rl"
        ) from exc

    from rl.ppo import ActorCritic, RunningMeanStd

    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    obs_dim = int(ckpt["obs_dim"])
    action_dim = int(ckpt["action_dim"])
    hidden_sizes = tuple(int(h) for h in ckpt.get("hidden_sizes", (256, 128)))

    actor_critic = ActorCritic(obs_dim=obs_dim, action_dim=action_dim, hidden_sizes=hidden_sizes)
    actor_critic.load_state_dict(ckpt["model_state_dict"])

    obs_rms = RunningMeanStd(shape=(obs_dim,))
    obs_rms.load_state_dict(ckpt["obs_rms"])

    cfg = ckpt.get("config", {})
    obs_clip = float(cfg.get("obs_clip", 10.0))
    metadata = dict(ckpt.get("metadata", {}))
    if not metadata:
        metadata = build_policy_metadata(history_len=max(1, obs_dim // 57))

    return export_policy(
        actor_critic=actor_critic,
        obs_rms=obs_rms,
        metadata=metadata,
        onnx_path=onnx_path,
        verify=verify,
        obs_clip=obs_clip,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export a trained Hexapod PPO checkpoint (.pt) to ONNX + companion .policy.json"
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to PPO checkpoint (.pt)")
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output ONNX path (e.g. models/policies/stand_policy.onnx)",
    )
    parser.add_argument("--no-verify", action="store_true", help="Skip PyTorch vs onnxruntime parity check")
    args = parser.parse_args(argv)

    summary = export_checkpoint_to_onnx(
        checkpoint_path=args.checkpoint,
        onnx_path=args.output,
        verify=not args.no_verify,
    )
    print(f"Exported ONNX: {summary['onnx_path']}")
    print(f"Exported JSON: {summary['json_path']}")
    if summary["max_abs_err_fallback"] is not None:
        print(f"Fallback MLP parity max_abs_err: {summary['max_abs_err_fallback']:.2e}")
    if summary["verified_ort"]:
        print(f"ONNX Runtime parity max_abs_err: {summary['max_abs_err_ort']:.2e} (PASS)")
    else:
        print("ONNX Runtime not installed; skipped ORT parity check.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
