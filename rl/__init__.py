"""Pure-PyTorch parallel PPO training, ONNX export, and MuJoCo evaluation for Hexapod.

Heavy RL dependencies (`torch`, `onnx`, `onnxruntime`) are imported lazily inside
training/export paths so lightweight metadata helpers, vectorized env wrappers,
and pure-NumPy policy fallback evaluation work cleanly on any Python 3.12 machine.
"""

from rl.export_onnx import (
    DEFAULT_JOINT_ORDER,
    DEFAULT_NEUTRAL_Q_RAD,
    POLICY_SCHEMA_VERSION,
    FallbackMLPPolicy,
    build_policy_metadata,
    load_policy_json,
    make_fallback_mlp_dict,
    policy_json_path_for,
    write_policy_json,
)
from rl.vec_env import DummyVecEnv, SubprocVecEnv, make_hexapod_env_fn

__all__ = [
    "DEFAULT_JOINT_ORDER",
    "DEFAULT_NEUTRAL_Q_RAD",
    "POLICY_SCHEMA_VERSION",
    "DummyVecEnv",
    "FallbackMLPPolicy",
    "SubprocVecEnv",
    "build_policy_metadata",
    "load_policy_json",
    "make_fallback_mlp_dict",
    "make_hexapod_env_fn",
    "policy_json_path_for",
    "write_policy_json",
]
