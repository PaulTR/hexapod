"""On-device ONNX + pure-Python fallback RL policy runner for the 18-DOF Hexapod.

Self-contained inside ``pi/`` with ZERO ``hexapod`` imports and ZERO required
third-party ML packages (falls back cleanly to pure-Python MLP execution when
``onnxruntime`` is not installed or when a ``.policy.json`` file is passed
directly).

Hardware-Matched Proprioceptive Observation Contract (``obs_mode == "proprio"``):
  - Supported tasks: ``"stand"``, ``"walk"``, ``"rough_walk"``, ``"crab_walk"``,
    ``"crawl"``. Only ``"stand"`` forces ``vel_cmd = [0.0, 0.0, 0.0]``; all
    walking tasks pass live Xbox ``(vx, vy, wz)`` stick commands and smoothly
    arm into the task-specific ``neutral_q_rad`` exported in ``.policy.json``.
  - ``frame_dim == 57`` (in ``LEG_CONFIGS`` order: FL/ML/RL/FR/MR/RR x coxa/femur/tibia):
      * ``[0:18]``  : ``q_rel = q_measured_rad - neutral_q_rad``
      * ``[18:36]`` : ``dq_norm = clamp((q_t - q_{t-1}) / dt / 4.70, -2.0, 2.0)``
                      (0.0 at ``reset()``)
      * ``[36:54]`` : ``prev_action`` in ``[-1.0, 1.0]`` (0.0 at ``reset()``)
      * ``[54:57]`` : ``vel_cmd = [vx_m_s, vy_m_s, wz_rad_s]``
                      (forced to ``[0.0, 0.0, 0.0]`` only when ``task == "stand"``)
  - Stacked over ``history_len`` frames (default ``3``, ``obs_dim == 171``),
    ordered **newest frame FIRST**: ``[frame_t, frame_{t-1}, ..., frame_{t-H+1}]``.
"""

from __future__ import annotations

import importlib
import json
import math
import operator
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

if __package__:
    from .config import KINEMATICS, SERVO_SLOTS
else:
    from config import KINEMATICS, SERVO_SLOTS

SCHEMA_VERSION: int = 1
OBS_MODE_PROPRIO: str = "proprio"
FRAME_DIM: int = 57
ACTION_DIM: int = 18
DEFAULT_HISTORY_LEN: int = 3
DEFAULT_ACTION_SCALE: float = 0.45
DEFAULT_CONTROL_DT: float = 0.02
NO_LOAD_SPEED_RAD_S: float = 4.70

EXPECTED_JOINT_ORDER: Tuple[str, ...] = tuple(slot.joint_key for slot in SERVO_SLOTS)


def _clamp(value: float, lo: float, hi: float) -> float:
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def default_neutral_q_rad() -> List[float]:
    """Return 18-DOF neutral standing joint angles (rad) in LEG_CONFIGS order."""
    c, f, t = KINEMATICS.neutral_angles_rad
    return [c, f, t] * 6


def default_joint_limits_rad() -> Tuple[List[float], List[float]]:
    """Return ``(low_18, high_18)`` physical joint angle limits (rad) in LEG_CONFIGS order."""
    c_lo, c_hi = KINEMATICS.coxa_limits_rad
    f_lo, f_hi = KINEMATICS.femur_limits_rad
    t_lo, t_hi = KINEMATICS.tibia_limits_rad
    return ([c_lo, f_lo, t_lo] * 6, [c_hi, f_hi, t_hi] * 6)


def _apply_activation(values: List[float], name: Optional[str]) -> List[float]:
    if name is None:
        return values
    act = str(name).strip().lower()
    if act in ("", "none", "linear", "identity"):
        return values
    if act == "tanh":
        return [math.tanh(v) for v in values]
    if act == "relu":
        return [v if v > 0.0 else 0.0 for v in values]
    if act in ("silu", "swish"):
        out: List[float] = []
        for v in values:
            clipped = _clamp(v, -60.0, 60.0)
            out.append(v / (1.0 + math.exp(-clipped)))
        return out
    raise ValueError(f"Unsupported fallback_mlp activation: '{name}'")


class ProprioObsBuilder:
    """Builds 57 x H hardware-matched proprioceptive observations (newest frame first)."""

    def __init__(
        self,
        neutral_q_rad: Optional[Sequence[float]] = None,
        history_len: int = DEFAULT_HISTORY_LEN,
        control_dt: float = DEFAULT_CONTROL_DT,
        no_load_speed_rad_s: float = NO_LOAD_SPEED_RAD_S,
        task: str = "walk",
    ) -> None:
        if neutral_q_rad is None:
            self.neutral_q_rad: List[float] = default_neutral_q_rad()
        else:
            if len(neutral_q_rad) != ACTION_DIM:
                raise ValueError(f"Expected 18 neutral_q_rad values, got {len(neutral_q_rad)}")
            self.neutral_q_rad = [float(v) for v in neutral_q_rad]

        self.frame_dim: int = FRAME_DIM
        self.history_len: int = max(1, int(history_len))
        self.obs_dim: int = self.frame_dim * self.history_len
        self.control_dt: float = float(control_dt)
        if self.control_dt <= 0.0:
            raise ValueError(f"control_dt must be positive, got {control_dt}")
        self.no_load_speed_rad_s: float = float(no_load_speed_rad_s)
        if self.no_load_speed_rad_s <= 0.0:
            raise ValueError(f"no_load_speed_rad_s must be positive, got {no_load_speed_rad_s}")
        self.task: str = str(task).strip().lower()

        self._prev_q: Optional[List[float]] = None
        self.prev_action: List[float] = [0.0] * ACTION_DIM
        self._frames: List[List[float]] = [[0.0] * FRAME_DIM for _ in range(self.history_len)]

    def _sanitize_vel_cmd(self, vel_cmd: Sequence[float]) -> List[float]:
        if self.task == "stand":
            return [0.0, 0.0, 0.0]
        if len(vel_cmd) != 3:
            raise ValueError(f"Expected 3-element vel_cmd, got {len(vel_cmd)}")
        return [float(vel_cmd[0]), float(vel_cmd[1]), float(vel_cmd[2])]

    def set_prev_action(self, action: Sequence[float]) -> None:
        """Record the latest clamped policy action ``[-1, 1]`` for the next observation frame."""
        if len(action) != ACTION_DIM:
            raise ValueError(f"Expected 18-element action, got {len(action)}")
        self.prev_action = [_clamp(float(a), -1.0, 1.0) for a in action]

    def get_obs(self) -> List[float]:
        """Return flattened stacked observation ``[frame_t, frame_{t-1}, ..., frame_{t-H+1}]``."""
        obs: List[float] = []
        for frame in self._frames:
            obs.extend(frame)
        return obs

    def reset(
        self,
        q_init_rad: Sequence[float],
        vel_cmd: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> List[float]:
        """Initialize all ``H`` history slots with ``frame_0`` (``dq_norm=0``, ``prev_action=0``)."""
        if len(q_init_rad) != ACTION_DIM:
            raise ValueError(f"Expected 18 joint angles in q_init_rad, got {len(q_init_rad)}")
        q0 = [float(v) for v in q_init_rad]
        self._prev_q = list(q0)
        self.prev_action = [0.0] * ACTION_DIM

        q_rel = [q_i - n_i for q_i, n_i in zip(q0, self.neutral_q_rad)]
        dq_norm = [0.0] * ACTION_DIM
        prev_act = [0.0] * ACTION_DIM
        cmd = self._sanitize_vel_cmd(vel_cmd)

        frame0 = q_rel + dq_norm + prev_act + cmd
        self._frames = [list(frame0) for _ in range(self.history_len)]
        return self.get_obs()

    def update(
        self,
        q_measured_rad: Sequence[float],
        vel_cmd: Sequence[float] = (0.0, 0.0, 0.0),
        prev_action: Optional[Sequence[float]] = None,
        dt: Optional[float] = None,
    ) -> List[float]:
        """Push a new 57-dim proprioceptive frame to the front of the history buffer."""
        if len(q_measured_rad) != ACTION_DIM:
            raise ValueError(f"Expected 18 joint angles in q_measured_rad, got {len(q_measured_rad)}")

        if prev_action is not None:
            self.set_prev_action(prev_action)

        q = [float(v) for v in q_measured_rad]
        if self._prev_q is None:
            return self.reset(q, vel_cmd=vel_cmd)

        dt_eff = float(dt) if (dt is not None and float(dt) > 0.0) else self.control_dt
        q_rel = [q_i - n_i for q_i, n_i in zip(q, self.neutral_q_rad)]
        dq_norm = [
            _clamp((q_i - pq_i) / dt_eff / self.no_load_speed_rad_s, -2.0, 2.0)
            for q_i, pq_i in zip(q, self._prev_q)
        ]
        prev_act = list(self.prev_action)
        cmd = self._sanitize_vel_cmd(vel_cmd)

        frame = q_rel + dq_norm + prev_act + cmd
        self._prev_q = list(q)
        self._frames = [frame, *self._frames[:-1]]
        return self.get_obs()

    # Alias for callers expecting .step(...)
    step = update


class _PurePythonMLP:
    """Zero-dependency pure-Python MLP evaluator for ``fallback_mlp`` payloads."""

    def __init__(self, spec: Mapping[str, Any], expected_in_dim: int, expected_out_dim: int) -> None:
        if not isinstance(spec, Mapping):
            raise ValueError("fallback_mlp must be a JSON object")

        # Support both flat fields (obs_mean/obs_std/obs_clip) and nested obs_norm dict
        obs_norm = spec.get("obs_norm") if isinstance(spec.get("obs_norm"), Mapping) else spec
        raw_mean = obs_norm.get("obs_mean", obs_norm.get("mean"))
        raw_std = obs_norm.get("obs_std", obs_norm.get("std"))
        raw_clip = obs_norm.get("obs_clip", obs_norm.get("clip", 10.0))

        self.obs_mean: Optional[List[float]] = None
        self.obs_std: Optional[List[float]] = None
        self.obs_clip: float = float(raw_clip) if raw_clip is not None else 10.0

        if raw_mean is not None or raw_std is not None:
            if raw_mean is None or raw_std is None:
                raise ValueError("fallback_mlp must provide both obs_mean and obs_std together")
            if len(raw_mean) != expected_in_dim or len(raw_std) != expected_in_dim:
                raise ValueError(
                    f"fallback_mlp obs_mean/obs_std length mismatch: expected {expected_in_dim}, "
                    f"got {len(raw_mean)} and {len(raw_std)}"
                )
            self.obs_mean = [float(v) for v in raw_mean]
            self.obs_std = [float(v) if abs(float(v)) >= 1e-8 else 1e-8 for v in raw_std]

        raw_layers = spec.get("layers")
        if not isinstance(raw_layers, Sequence) or len(raw_layers) == 0:
            raise ValueError("fallback_mlp must contain a non-empty 'layers' list")

        hidden_act = spec.get("activation", "tanh")
        output_act = spec.get("output_activation", "tanh")

        self.layers: List[Tuple[List[List[float]], List[float], Optional[str]]] = []
        cur_dim = expected_in_dim
        num_layers = len(raw_layers)
        for idx, layer in enumerate(raw_layers):
            if not isinstance(layer, Mapping):
                raise ValueError(f"fallback_mlp.layers[{idx}] must be a JSON object")
            weight = layer.get("weight")
            bias = layer.get("bias")
            if not isinstance(weight, Sequence) or not isinstance(bias, Sequence):
                raise ValueError(f"fallback_mlp.layers[{idx}] missing 'weight' or 'bias'")
            if len(weight) != len(bias) or len(weight) == 0:
                raise ValueError(f"fallback_mlp.layers[{idx}] weight/bias output dimension mismatch")
            w_rows: List[List[float]] = []
            for row_idx, row in enumerate(weight):
                if len(row) != cur_dim:
                    raise ValueError(
                        f"fallback_mlp.layers[{idx}].weight[{row_idx}] expected width {cur_dim}, "
                        f"got {len(row)}"
                    )
                w_rows.append([float(v) for v in row])
            b_vec = [float(v) for v in bias]
            default_act = output_act if idx == (num_layers - 1) else hidden_act
            layer_act = layer.get("activation", default_act)
            # Validate activation name up-front
            _apply_activation([0.0], layer_act)
            self.layers.append((w_rows, b_vec, layer_act))
            cur_dim = len(b_vec)

        if cur_dim != expected_out_dim:
            raise ValueError(
                f"fallback_mlp final output dimension mismatch: expected {expected_out_dim}, got {cur_dim}"
            )

    def normalize_obs(self, obs: Sequence[float]) -> List[float]:
        if self.obs_mean is None or self.obs_std is None:
            return [float(v) for v in obs]
        clip_v = self.obs_clip
        return [
            _clamp((float(v) - m) / s, -clip_v, clip_v)
            for v, m, s in zip(obs, self.obs_mean, self.obs_std)
        ]

    def __call__(self, obs: Sequence[float]) -> List[float]:
        x = self.normalize_obs(obs)
        mul = operator.mul
        for w_rows, b_vec, act in self.layers:
            x = [sum(map(mul, row, x)) + b for row, b in zip(w_rows, b_vec)]
            x = _apply_activation(x, act)
        return x


def resolve_policy_paths(policy_path: str | Path) -> Tuple[Optional[Path], Path]:
    """Resolve ``(onnx_path_or_none, metadata_json_path)`` from an ``.onnx`` or ``.policy.json`` path."""
    p = Path(policy_path)
    if p.suffix.lower() == ".json":
        return (None, p)
    if p.suffix.lower() == ".onnx":
        meta = p.parent / f"{p.stem}.policy.json"
        return (p, meta)
    # Allow passing stem without suffix
    meta = Path(f"{p}.policy.json")
    onnx = Path(f"{p}.onnx")
    if onnx.exists():
        return (onnx, meta)
    if meta.exists():
        return (None, meta)
    raise FileNotFoundError(
        f"Policy path '{p}' not found (expected a .onnx file with companion .policy.json, "
        "or a .policy.json file directly)"
    )


def validate_policy_metadata(meta: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate companion ``.policy.json`` schema against the Pi 5 proprioceptive contract."""
    if not isinstance(meta, Mapping):
        raise ValueError("Policy metadata must be a JSON object")

    schema_version = meta.get("schema_version")
    if schema_version != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported policy schema_version: expected {SCHEMA_VERSION}, got {schema_version!r}"
        )

    obs_mode = meta.get("obs_mode")
    if obs_mode != OBS_MODE_PROPRIO:
        raise ValueError(
            f"Unsupported policy obs_mode: expected '{OBS_MODE_PROPRIO}', got {obs_mode!r}"
        )

    frame_dim = meta.get("frame_dim")
    if frame_dim != FRAME_DIM:
        raise ValueError(f"Unsupported policy frame_dim: expected {FRAME_DIM}, got {frame_dim!r}")

    action_dim = meta.get("action_dim")
    if action_dim != ACTION_DIM:
        raise ValueError(f"Unsupported policy action_dim: expected {ACTION_DIM}, got {action_dim!r}")

    history_len = meta.get("history_len", DEFAULT_HISTORY_LEN)
    if not isinstance(history_len, int) or history_len < 1:
        raise ValueError(f"Invalid policy history_len: expected positive int, got {history_len!r}")

    expected_obs_dim = FRAME_DIM * history_len
    obs_dim = meta.get("obs_dim", expected_obs_dim)
    if obs_dim != expected_obs_dim:
        raise ValueError(
            f"Policy obs_dim mismatch: expected {expected_obs_dim} (57 * {history_len}), got {obs_dim!r}"
        )

    joint_order = meta.get("joint_order")
    if not isinstance(joint_order, Sequence) or tuple(joint_order) != EXPECTED_JOINT_ORDER:
        raise ValueError(
            f"Policy joint_order mismatch: expected {list(EXPECTED_JOINT_ORDER)}, got {joint_order!r}"
        )

    neutral_q = meta.get("neutral_q_rad")
    if neutral_q is None:
        neutral_q_list = default_neutral_q_rad()
    else:
        if not isinstance(neutral_q, Sequence) or len(neutral_q) != ACTION_DIM:
            raise ValueError(f"Policy neutral_q_rad must have 18 elements, got {neutral_q!r}")
        neutral_q_list = [float(v) for v in neutral_q]

    action_scale = float(meta.get("action_scale", DEFAULT_ACTION_SCALE))
    if action_scale <= 0.0:
        raise ValueError(f"Policy action_scale must be positive, got {action_scale}")

    control_dt = float(meta.get("control_dt", DEFAULT_CONTROL_DT))
    if control_dt <= 0.0:
        raise ValueError(f"Policy control_dt must be positive, got {control_dt}")

    no_load_speed = float(meta.get("no_load_speed_rad_s", NO_LOAD_SPEED_RAD_S))
    if no_load_speed <= 0.0:
        raise ValueError(f"Policy no_load_speed_rad_s must be positive, got {no_load_speed}")

    task = str(meta.get("task", "walk")).strip().lower()

    validated = dict(meta)
    validated["history_len"] = history_len
    validated["obs_dim"] = expected_obs_dim
    validated["neutral_q_rad"] = neutral_q_list
    validated["action_scale"] = action_scale
    validated["control_dt"] = control_dt
    validated["no_load_speed_rad_s"] = no_load_speed
    validated["task"] = task
    return validated


class OnnxPolicyRunner:
    """Runs an exported Hexapod RL policy via ONNX Runtime or pure-Python MLP fallback."""

    def __init__(
        self,
        policy_path: str | Path,
        force_fallback: bool = False,
    ) -> None:
        onnx_path, meta_path = resolve_policy_paths(policy_path)
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Companion policy metadata file not found: {meta_path} "
                f"(required alongside {policy_path})"
            )

        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta = validate_policy_metadata(raw_meta)

        self.policy_path: Path = Path(policy_path)
        self.onnx_path: Optional[Path] = onnx_path
        self.metadata_path: Path = meta_path
        self.metadata: Dict[str, Any] = meta

        self.task: str = meta["task"]
        self.obs_mode: str = meta["obs_mode"]
        self.frame_dim: int = meta["frame_dim"]
        self.history_len: int = meta["history_len"]
        self.obs_dim: int = meta["obs_dim"]
        self.action_dim: int = meta["action_dim"]
        self.action_scale: float = meta["action_scale"]
        self.control_dt: float = meta["control_dt"]
        self.no_load_speed_rad_s: float = meta["no_load_speed_rad_s"]
        self.neutral_q_rad: List[float] = list(meta["neutral_q_rad"])
        self.joint_low_rad, self.joint_high_rad = default_joint_limits_rad()
        self.obs_norm_baked_in_onnx: bool = bool(meta.get("obs_norm_baked_in_onnx", True))

        self.obs_builder = ProprioObsBuilder(
            neutral_q_rad=self.neutral_q_rad,
            history_len=self.history_len,
            control_dt=self.control_dt,
            no_load_speed_rad_s=self.no_load_speed_rad_s,
            task=self.task,
        )

        self._ort_session: Any = None
        self._np_mod: Any = None
        self._onnx_input_name: str = str(meta.get("onnx_input_name", "obs"))
        self._onnx_output_name: str = str(meta.get("onnx_output_name", "action"))
        self._fallback_mlp: Optional[_PurePythonMLP] = None

        if "fallback_mlp" in meta and meta["fallback_mlp"] is not None:
            self._fallback_mlp = _PurePythonMLP(
                meta["fallback_mlp"],
                expected_in_dim=self.obs_dim,
                expected_out_dim=self.action_dim,
            )

        self.backend: str = ""
        if not force_fallback and onnx_path is not None and onnx_path.exists():
            if self._try_init_onnxruntime(onnx_path):
                self.backend = "onnxruntime"

        if not self.backend:
            if self._fallback_mlp is not None:
                self.backend = "pure_python_fallback"
            else:
                raise RuntimeError(
                    f"Cannot load ONNX policy '{self.policy_path}': onnxruntime is not installed "
                    "(install via `pip install -r pi/requirements-policy.txt`) and no "
                    "`fallback_mlp` weights were embedded in "
                    f"'{self.metadata_path}'."
                )

        self._initialized: bool = False
        self.last_action: List[float] = [0.0] * ACTION_DIM
        self.last_obs: Optional[List[float]] = None

    def _try_init_onnxruntime(self, onnx_path: Path) -> bool:
        try:
            ort = importlib.import_module("onnxruntime")
            np_mod = importlib.import_module("numpy")
        except ImportError:
            return False

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        if inputs and all(inp.name != self._onnx_input_name for inp in inputs):
            self._onnx_input_name = inputs[0].name
        if outputs and all(out.name != self._onnx_output_name for out in outputs):
            self._onnx_output_name = outputs[0].name

        self._ort_session = session
        self._np_mod = np_mod
        return True

    @property
    def backend_short(self) -> str:
        return "onnx" if self.backend == "onnxruntime" else "py"

    def reset(
        self,
        q_init_rad: Sequence[float],
        vel_cmd: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> List[float]:
        """Reset observation history to ``q_init_rad`` (``dq_norm=0``, ``prev_action=0``)."""
        obs = self.obs_builder.reset(q_init_rad, vel_cmd=vel_cmd)
        self._initialized = True
        self.last_action = [0.0] * ACTION_DIM
        self.last_obs = list(obs)
        return obs

    def infer_action(self, obs: Sequence[float]) -> List[float]:
        """Run forward pass on a ``57 * history_len`` observation -> 18 clamped actions ``[-1, 1]``."""
        if len(obs) != self.obs_dim:
            raise ValueError(f"Expected obs length {self.obs_dim}, got {len(obs)}")

        if self.backend == "onnxruntime":
            obs_in = obs
            if not self.obs_norm_baked_in_onnx and self._fallback_mlp is not None:
                obs_in = self._fallback_mlp.normalize_obs(obs)
            arr = self._np_mod.asarray([obs_in], dtype=self._np_mod.float32)
            raw_out = self._ort_session.run(
                [self._onnx_output_name],
                {self._onnx_input_name: arr},
            )[0]
            flat = raw_out.reshape(-1).tolist()
            if len(flat) != ACTION_DIM:
                raise ValueError(f"ONNX model returned {len(flat)} outputs, expected {ACTION_DIM}")
            return [_clamp(float(v), -1.0, 1.0) for v in flat]

        assert self._fallback_mlp is not None
        raw = self._fallback_mlp(obs)
        return [_clamp(float(v), -1.0, 1.0) for v in raw]

    def action_to_target_q(self, action: Sequence[float]) -> List[float]:
        """Convert 18 actions ``[-1, 1]`` to clamped 18-DOF target joint angles (rad)."""
        if len(action) != ACTION_DIM:
            raise ValueError(f"Expected 18 actions, got {len(action)}")
        out: List[float] = []
        for idx in range(ACTION_DIM):
            act_c = _clamp(float(action[idx]), -1.0, 1.0)
            q_des = self.neutral_q_rad[idx] + act_c * self.action_scale
            out.append(_clamp(q_des, self.joint_low_rad[idx], self.joint_high_rad[idx]))
        return out

    def step(
        self,
        q_measured_rad: Sequence[float],
        vel_cmd: Sequence[float] = (0.0, 0.0, 0.0),
        dt: Optional[float] = None,
    ) -> List[float]:
        """Build proprioceptive obs, run policy inference, update history, return 18 target angles (rad)."""
        if not self._initialized:
            obs = self.obs_builder.reset(q_measured_rad, vel_cmd=vel_cmd)
            self._initialized = True
        else:
            obs = self.obs_builder.update(q_measured_rad, vel_cmd=vel_cmd, dt=dt)

        self.last_obs = list(obs)
        act = self.infer_action(obs)
        self.last_action = list(act)
        self.obs_builder.set_prev_action(act)
        return self.action_to_target_q(act)
