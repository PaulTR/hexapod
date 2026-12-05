"""RL-ready MuJoCo environment for the 18-DOF STS3215 Hexapod (Raspberry Pi 5).

Designed for fast headless training (>500 steps/sec) with observations matching
real hardware telemetry (IMU quat/gyro/accel, 18 joint pos/vel, 6 foot contacts,
velocity command, previous action) and domain randomization hooks for sim-to-real
transfer within the hexapod's Raspberry Pi 5 (8.0 W) + KBT 12V 5.0 A continuous /
10.0 A peak BMS envelope.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import mujoco
import numpy as np

from hexapod.mjcf_builder import build_mjcf
from hexapod.spec import BATTERY, KINEMATICS, LEG_CONFIGS, SERVO, estimate_battery_current_a


def quat_wxyz_to_rpy(quat_wxyz: Sequence[float]) -> Tuple[float, float, float]:
    """Convert MuJoCo quaternion (w, x, y, z) to intrinsic roll, pitch, yaw (radians)."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


@dataclass
class DomainRandomizationConfig:
    """Bounds for per-episode dynamics randomization (sim-to-real transfer)."""

    enabled: bool = False
    mass_scale_range: Tuple[float, float] = (0.90, 1.10)
    friction_scale_range: Tuple[float, float] = (0.75, 1.25)
    motor_strength_range: Tuple[float, float] = (0.90, 1.10)
    init_pos_noise_rad: float = 0.03
    obs_noise_rad: float = 0.015
    action_delay_steps: int = 1
    push_interval_steps: int = 75
    push_force_xy_n: float = 4.0
    randomize_vel_cmd: bool = False


class HexapodEnv:
    """Zero-boilerplate Gymnasium-compatible RL environment for the 18-DOF STS3215 Hexapod (Pi 5)."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        control_dt: float = 0.02,
        max_steps: int = 1000,
        action_scale: float = 0.45,
        vel_cmd: Tuple[float, float, float] = (0.16, 0.0, 0.0),
        domain_randomization: DomainRandomizationConfig | bool = False,
        torque_limit_ratio: float = SERVO.safe_torque_ratio,
        task: str = "walk",
        obs_mode: str = "full",
        history_len: int = 3,
    ) -> None:
        if task not in ("walk", "stand"):
            raise ValueError(f"Unsupported task {task!r}; expected 'walk' or 'stand'.")
        if obs_mode not in ("full", "proprio"):
            raise ValueError(f"Unsupported obs_mode {obs_mode!r}; expected 'full' or 'proprio'.")

        root = Path(__file__).resolve().parent.parent
        xml_path = Path(model_path).resolve() if model_path is not None else (root / "models" / "hexapod.xml")
        if not xml_path.exists():
            build_mjcf(root, torque_limit_ratio=torque_limit_ratio, output_path=xml_path)

        self.model_path = xml_path
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)

        self.task = str(task)
        self.obs_mode = str(obs_mode)
        self.history_len = max(1, int(history_len))
        self.control_dt = float(control_dt)
        self.n_substeps = max(1, int(round(self.control_dt / self.model.opt.timestep)))
        self.max_steps = int(max_steps)
        self.action_scale = float(action_scale)
        self._default_vel_cmd = (
            np.zeros(3, dtype=np.float64)
            if self.task == "stand"
            else np.asarray(vel_cmd, dtype=np.float64)
        )
        self.vel_cmd = self._default_vel_cmd.copy()

        if isinstance(domain_randomization, bool):
            self.dr = DomainRandomizationConfig(enabled=domain_randomization)
        else:
            self.dr = domain_randomization

        self._rng = np.random.default_rng()
        self._step_count = 0
        self._prev_action = np.zeros(18, dtype=np.float64)
        self._prev_q_meas = np.zeros(18, dtype=np.float64)
        self._obs_history: list[np.ndarray] = []
        self._ep_action_delay = 0
        self._action_queue: list[np.ndarray] = []
        self._push_steps_remaining = 0
        self._push_force_xy = np.zeros(2, dtype=np.float64)
        self._next_push_step = 0
        self._push_count = 0
        self._renderer: Optional[mujoco.Renderer] = None
        self._renderer_size: Tuple[int, int] = (0, 0)

        trunk_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "trunk")
        self._trunk_body_id = int(trunk_id) if trunk_id >= 0 else 1

        # Cache nominal dynamics for clean domain randomization resets
        self._nominal_body_mass = self.model.body_mass.copy()
        self._nominal_body_inertia = self.model.body_inertia.copy()
        self._nominal_geom_friction = self.model.geom_friction.copy()
        self._nominal_actuator_gain = self.model.actuator_gainprm.copy()
        self._nominal_actuator_bias = self.model.actuator_biasprm.copy()
        self._nominal_actuator_forcerange = self.model.actuator_forcerange.copy()

        # Apply requested torque limit ratio
        self.set_torque_limit_ratio(torque_limit_ratio)

        # Neutral stance & joint limits
        self.neutral_q = np.tile(np.asarray(KINEMATICS.neutral_angles_rad, dtype=np.float64), 6)
        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()
        self.target_height = float(self.model.key_qpos[0, 2]) if self.model.nkey > 0 else 0.082

        # Cache sensor slices for fast O(1) observation reads
        self._sensor_slices: Dict[str, slice] = {}
        for sid in range(self.model.nsensor):
            sname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SENSOR, sid)
            adr = int(self.model.sensor_adr[sid])
            dim = int(self.model.sensor_dim[sid])
            self._sensor_slices[sname] = slice(adr, adr + dim)

        self.joint_order = tuple(
            f"joint_{leg.name}_{suf}"
            for leg in LEG_CONFIGS
            for suf in ("coxa", "femur", "tibia")
        )
        self._foot_touch_names = tuple(f"touch_foot_{leg.name}" for leg in LEG_CONFIGS)
        self._joint_pos_names = tuple(
            f"pos_joint_{leg.name}_{suf}"
            for leg in LEG_CONFIGS
            for suf in ("coxa", "femur", "tibia")
        )
        self._joint_vel_names = tuple(
            f"vel_joint_{leg.name}_{suf}"
            for leg in LEG_CONFIGS
            for suf in ("coxa", "femur", "tibia")
        )
        self._act_frc_names = tuple(
            f"frc_act_{leg.name}_{suf}"
            for leg in LEG_CONFIGS
            for suf in ("coxa", "femur", "tibia")
        )

        if self.obs_mode == "proprio":
            self.frame_dim = 57  # 18 q_rel + 18 dq_norm + 18 prev_action + 3 vel_cmd
            self.obs_dim = self.frame_dim * self.history_len
        else:
            self.frame_dim = 73
            self.obs_dim = 4 + 3 + 3 + 18 + 18 + 6 + 3 + 18  # 73
        self.action_dim = 18

    def set_torque_limit_ratio(self, ratio: float) -> None:
        """Update all 18 STS3215 actuator torque caps as fraction of stall torque (2.94 N*m)."""
        ratio_c = max(0.10, min(1.00, float(ratio)))
        lim = SERVO.stall_torque_nm * ratio_c
        self.model.actuator_forcerange[:, 0] = -lim
        self.model.actuator_forcerange[:, 1] = lim
        self._nominal_actuator_forcerange = self.model.actuator_forcerange.copy()

    def set_velocity_command(self, vx: float, vy: float = 0.0, wz: float = 0.0) -> None:
        if self.task == "stand":
            self.vel_cmd = np.zeros(3, dtype=np.float64)
        else:
            self.vel_cmd = np.array([float(vx), float(vy), float(wz)], dtype=np.float64)

    def _sample_random_vel_cmd(self) -> np.ndarray:
        """Sample randomized walk velocity command with 20% probability of calm stand."""
        if self._rng.random() < 0.20:
            return np.zeros(3, dtype=np.float64)
        return np.array(
            [
                float(self._rng.uniform(-0.18, 0.22)),
                float(self._rng.uniform(-0.12, 0.12)),
                float(self._rng.uniform(-0.60, 0.60)),
            ],
            dtype=np.float64,
        )

    def _apply_domain_randomization(self) -> None:
        self.model.body_mass[:] = self._nominal_body_mass
        self.model.body_inertia[:] = self._nominal_body_inertia
        self.model.geom_friction[:] = self._nominal_geom_friction
        self.model.actuator_gainprm[:] = self._nominal_actuator_gain
        self.model.actuator_biasprm[:] = self._nominal_actuator_bias
        self.model.actuator_forcerange[:] = self._nominal_actuator_forcerange

        if not self.dr.enabled:
            return

        mass_scale = float(self._rng.uniform(*self.dr.mass_scale_range))
        self.model.body_mass[1:] *= mass_scale
        self.model.body_inertia[1:] *= mass_scale

        fric_scale = float(self._rng.uniform(*self.dr.friction_scale_range))
        self.model.geom_friction[:, 0] *= fric_scale

        motor_scale = float(self._rng.uniform(*self.dr.motor_strength_range))
        self.model.actuator_gainprm[:, 0] *= motor_scale
        self.model.actuator_biasprm[:, 1] *= motor_scale
        self.model.actuator_forcerange[:] *= motor_scale

    def _measure_joint_pos(self, joint_pos: np.ndarray) -> np.ndarray:
        """Simulate encoder measurement with optional Gaussian noise when DR is enabled."""
        if self.dr.enabled and self.dr.obs_noise_rad > 0.0:
            return joint_pos + self._rng.normal(0.0, self.dr.obs_noise_rad, size=18)
        return joint_pos.copy()

    def _build_proprio_frame(
        self,
        q_meas: np.ndarray,
        dq_norm: np.ndarray,
        prev_action: np.ndarray,
        vel_cmd: np.ndarray,
    ) -> np.ndarray:
        """Build 57-dim hardware-matched proprioceptive frame matching pi/policy_runner.py."""
        q_rel = q_meas - self.neutral_q
        cmd = np.zeros(3, dtype=np.float64) if self.task == "stand" else vel_cmd
        return np.concatenate([q_rel, dq_norm, prev_action, cmd]).astype(np.float32)

    def get_obs_dict(self) -> Dict[str, np.ndarray]:
        """Return structured hardware-aligned telemetry dictionary."""
        sd = self.data.sensordata
        imu_quat = sd[self._sensor_slices["imu_quat"]].copy()
        imu_gyro = sd[self._sensor_slices["imu_gyro"]].copy()
        imu_accel = sd[self._sensor_slices["imu_accel"]].copy()

        joint_pos = np.array([sd[self._sensor_slices[n]][0] for n in self._joint_pos_names], dtype=np.float64)
        joint_vel = np.array([sd[self._sensor_slices[n]][0] for n in self._joint_vel_names], dtype=np.float64)
        actuator_torque = np.array([sd[self._sensor_slices[n]][0] for n in self._act_frc_names], dtype=np.float64)
        foot_forces = np.array([sd[self._sensor_slices[n]][0] for n in self._foot_touch_names], dtype=np.float64)
        foot_contacts = (foot_forces > 0.25).astype(np.float64)

        return {
            "imu_quat": imu_quat,
            "imu_gyro": imu_gyro,
            "imu_accel": imu_accel,
            "joint_pos": joint_pos,
            "joint_vel": joint_vel,
            "actuator_torque": actuator_torque,
            "foot_forces": foot_forces,
            "foot_contacts": foot_contacts,
            "vel_cmd": self.vel_cmd.copy(),
            "prev_action": self._prev_action.copy(),
        }

    def _get_obs(self, is_reset: bool = False) -> Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray]:
        od = self.get_obs_dict()
        q_meas = self._measure_joint_pos(od["joint_pos"])

        if self.obs_mode == "proprio":
            if is_reset:
                self._prev_q_meas = q_meas.copy()
                dq_norm = np.zeros(18, dtype=np.float64)
                frame = self._build_proprio_frame(q_meas, dq_norm, self._prev_action, self.vel_cmd)
                self._obs_history = [frame.copy() for _ in range(self.history_len)]
            else:
                dq_norm = np.clip(
                    (q_meas - self._prev_q_meas) / self.control_dt / SERVO.no_load_speed_rad_s,
                    -2.0,
                    2.0,
                )
                self._prev_q_meas = q_meas.copy()
                frame = self._build_proprio_frame(q_meas, dq_norm, self._prev_action, self.vel_cmd)
                # Newest frame FIRST: [frame_t, frame_{t-1}, ..., frame_{t-H+1}]
                self._obs_history = [frame] + self._obs_history[:-1]
            obs = np.concatenate(self._obs_history).astype(np.float32)
            return obs, od, q_meas

        self._prev_q_meas = q_meas.copy()
        obs = np.concatenate(
            [
                od["imu_quat"],
                od["imu_gyro"],
                od["imu_accel"] / 9.81,
                od["joint_pos"],
                od["joint_vel"] / SERVO.no_load_speed_rad_s,
                od["foot_contacts"],
                od["vel_cmd"],
                od["prev_action"],
            ]
        ).astype(np.float32)
        return obs, od, q_meas

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._apply_domain_randomization()
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.data.xfrc_applied[:] = 0.0

        if self.dr.enabled:
            init_noise = (
                max(float(self.dr.init_pos_noise_rad), 0.15)
                if self.task == "stand"
                else float(self.dr.init_pos_noise_rad)
            )
            if init_noise > 0.0:
                noise = self._rng.uniform(-init_noise, init_noise, size=18)
                self.data.qpos[7:25] = np.clip(self.neutral_q + noise, self.ctrl_low, self.ctrl_high)
                self.data.ctrl[:] = self.data.qpos[7:25]

        if self.task == "stand":
            self.vel_cmd = np.zeros(3, dtype=np.float64)
        elif options and "vel_cmd" in options:
            self.vel_cmd = np.asarray(options["vel_cmd"], dtype=np.float64)
        elif self.dr.enabled and self.dr.randomize_vel_cmd:
            self.vel_cmd = self._sample_random_vel_cmd()

        mujoco.mj_forward(self.model, self.data)
        self._step_count = 0
        self._prev_action = np.zeros(18, dtype=np.float64)

        # Configure per-episode action delay buffer
        if self.dr.enabled and self.dr.action_delay_steps > 0:
            self._ep_action_delay = int(self._rng.integers(0, self.dr.action_delay_steps + 1))
            self._action_queue = [self.data.ctrl.copy() for _ in range(self._ep_action_delay)]
        else:
            self._ep_action_delay = 0
            self._action_queue = []

        # Configure per-episode trunk push disturbance schedule
        self._push_steps_remaining = 0
        self._push_force_xy = np.zeros(2, dtype=np.float64)
        self._push_count = 0
        if self.dr.enabled and self.dr.push_interval_steps > 0 and self.dr.push_force_xy_n > 0.0:
            low_step = max(1, self.dr.push_interval_steps // 2)
            high_step = max(low_step + 1, self.dr.push_interval_steps + 1)
            self._next_push_step = int(self._rng.integers(low_step, high_step))
        else:
            self._next_push_step = 0

        obs, od, q_meas = self._get_obs(is_reset=True)
        info = self._build_info(od, q_meas=q_meas, push_active=False)
        return obs, info

    def _build_info(
        self,
        od: Dict[str, np.ndarray],
        q_meas: Optional[np.ndarray] = None,
        push_active: bool = False,
    ) -> Dict[str, Any]:
        roll, pitch, yaw = quat_wxyz_to_rpy(self.data.qpos[3:7])
        torques = od["actuator_torque"]
        current_a = estimate_battery_current_a(torques)
        active_push = self._push_force_xy.copy() if push_active else np.zeros(2, dtype=np.float64)
        return {
            "trunk_pos": self.data.qpos[:3].copy(),
            "trunk_vel": self.data.qvel[:3].copy(),
            "trunk_rpy_rad": np.array([roll, pitch, yaw], dtype=np.float64),
            "peak_torque_nm": float(np.max(np.abs(torques))),
            "battery_current_a": float(current_a),
            "foot_contacts": od["foot_contacts"].copy(),
            "bms_continuous_ok": bool(current_a <= BATTERY.bms_continuous_a),
            "bms_ok": bool(current_a < BATTERY.bms_peak_a),
            "q_measured": q_meas.copy() if q_meas is not None else od["joint_pos"].copy(),
            "push_active": bool(push_active),
            "push_force_xy": active_push,
            "push_count": int(self._push_count),
            "task": self.task,
            "obs_mode": self.obs_mode,
            "obs_dict": od,
        }

    def step(
        self,
        action: Sequence[float],
        direct_joint_targets: bool = False,
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Advance simulation by one control interval (``control_dt``)."""
        act = np.asarray(action, dtype=np.float64)
        if act.shape != (18,):
            raise ValueError(f"Expected 18-D action, got shape {act.shape}.")

        if direct_joint_targets:
            q_target = np.clip(act, self.ctrl_low, self.ctrl_high)
            norm_act = np.clip((q_target - self.neutral_q) / self.action_scale, -1.0, 1.0)
        else:
            norm_act = np.clip(act, -1.0, 1.0)
            q_target = np.clip(self.neutral_q + norm_act * self.action_scale, self.ctrl_low, self.ctrl_high)

        if self._ep_action_delay > 0:
            self._action_queue.append(q_target.copy())
            q_exec = self._action_queue.pop(0)
        else:
            q_exec = q_target

        # Trigger or sustain external trunk push disturbance (5 control steps) when DR is enabled
        push_active = False
        if (
            self.dr.enabled
            and self.dr.push_interval_steps > 0
            and self.dr.push_force_xy_n > 0.0
            and self._push_steps_remaining == 0
            and self._next_push_step > 0
            and (self._step_count + 1) >= self._next_push_step
        ):
            angle = float(self._rng.uniform(0.0, 2.0 * math.pi))
            mag = float(self._rng.uniform(0.5 * self.dr.push_force_xy_n, self.dr.push_force_xy_n))
            self._push_force_xy = np.array([mag * math.cos(angle), mag * math.sin(angle)], dtype=np.float64)
            self._push_steps_remaining = 5
            self._push_count += 1
            self._next_push_step = self._step_count + 1 + self.dr.push_interval_steps

        if self._push_steps_remaining > 0:
            self.data.xfrc_applied[self._trunk_body_id, 0:2] = self._push_force_xy
            push_active = True
            self._push_steps_remaining -= 1
        else:
            self.data.xfrc_applied[self._trunk_body_id, 0:2] = 0.0

        q_start = self.data.ctrl.copy()
        for sub in range(1, self.n_substeps + 1):
            alpha = sub / self.n_substeps
            self.data.ctrl[:] = q_start + alpha * (q_exec - q_start)
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1

        # Optional mid-episode velocity command resampling during randomized walk training
        if (
            self.task == "walk"
            and self.dr.enabled
            and self.dr.randomize_vel_cmd
            and self._step_count % 250 == 0
        ):
            self.vel_cmd = self._sample_random_vel_cmd()

        old_prev_action = self._prev_action.copy()
        self._prev_action = norm_act.copy()

        obs, od, q_meas = self._get_obs(is_reset=False)
        info = self._build_info(od, q_meas=q_meas, push_active=push_active)

        # Compute body-frame horizontal velocity
        roll, pitch, yaw = info["trunk_rpy_rad"]
        cy, sy = math.cos(yaw), math.sin(yaw)
        vx_w, vy_w = float(self.data.qvel[0]), float(self.data.qvel[1])
        vx_b = cy * vx_w + sy * vy_w
        vy_b = -sy * vx_w + cy * vy_w
        wz_b = float(self.data.qvel[5])

        height = float(self.data.qpos[2])
        action_delta = norm_act - old_prev_action
        r_smooth = -0.05 * float(np.dot(action_delta, action_delta))

        current_a = info["battery_current_a"]
        # Penalize total 12V draw (including Raspberry Pi 5 + 720P camera = 8.0 W)
        # above KBT 5.0 A continuous rating and sharply above 9.0 A peak safety ceiling.
        bms_cont_excess = max(0.0, current_a - BATTERY.bms_continuous_a)
        bms_peak_excess = max(0.0, current_a - (BATTERY.bms_peak_a - 1.0))
        r_energy = (
            -0.04 * current_a
            - 0.5 * (bms_cont_excess * bms_cont_excess)
            - 2.0 * (bms_peak_excess * bms_peak_excess)
        )

        if self.task == "stand":
            r_height = math.exp(-(((height - self.target_height) / 0.015) ** 2))
            tilt_sq = roll * roll + pitch * pitch
            r_upright = math.exp(-tilt_sq / 0.04) - 2.0 * tilt_sq
            r_drift = math.exp(-(vx_b * vx_b + vy_b * vy_b) / 0.02) + 0.5 * math.exp(-(wz_b * wz_b) / 0.1)
            q_err = od["joint_pos"] - self.neutral_q
            r_pose = -0.08 * float(np.dot(q_err, q_err))
            reward = float(r_height + r_upright + r_drift + r_pose + r_smooth + r_energy + 0.5)
        else:
            # Dense walking reward
            lin_err_sq = (vx_b - self.vel_cmd[0]) ** 2 + (vy_b - self.vel_cmd[1]) ** 2
            yaw_err_sq = (wz_b - self.vel_cmd[2]) ** 2
            r_vel = 2.0 * math.exp(-lin_err_sq / 0.04) + 0.5 * math.exp(-yaw_err_sq / 0.25)
            r_upright = -2.0 * (roll * roll + pitch * pitch) + 0.3 * math.exp(
                -((height - self.target_height) ** 2) / 0.0004
            )
            reward = float(r_vel + r_upright + r_smooth + r_energy + 0.20)

        terminated = bool(
            abs(roll) > math.radians(60.0)
            or abs(pitch) > math.radians(60.0)
            or height < 0.035
        )
        truncated = bool(self._step_count >= self.max_steps)

        info["body_vel"] = np.array([vx_b, vy_b, wz_b], dtype=np.float64)
        return obs, reward, terminated, truncated, info

    def render(
        self,
        camera: str = "track_iso",
        width: int = 640,
        height: int = 480,
    ) -> np.ndarray:
        """Render an RGB uint8 frame from any named MuJoCo camera."""
        if self._renderer is None or self._renderer_size != (width, height):
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
            self._renderer_size = (width, height)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render().copy()

    def render_front_camera(self, width: int = 640, height: int = 360) -> np.ndarray:
        """Render an RGB uint8 frame from the robot's 120 deg DFOV front USB camera."""
        return self.render(camera="front_cam", width=width, height=height)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
            self._renderer_size = (0, 0)
