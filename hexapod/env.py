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
    ) -> None:
        root = Path(__file__).resolve().parent.parent
        xml_path = Path(model_path).resolve() if model_path is not None else (root / "models" / "hexapod.xml")
        if not xml_path.exists():
            build_mjcf(root, torque_limit_ratio=torque_limit_ratio, output_path=xml_path)

        self.model_path = xml_path
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)

        self.control_dt = float(control_dt)
        self.n_substeps = max(1, int(round(self.control_dt / self.model.opt.timestep)))
        self.max_steps = int(max_steps)
        self.action_scale = float(action_scale)
        self.vel_cmd = np.asarray(vel_cmd, dtype=np.float64)

        if isinstance(domain_randomization, bool):
            self.dr = DomainRandomizationConfig(enabled=domain_randomization)
        else:
            self.dr = domain_randomization

        self._rng = np.random.default_rng()
        self._step_count = 0
        self._prev_action = np.zeros(18, dtype=np.float64)
        self._renderer: Optional[mujoco.Renderer] = None
        self._renderer_size: Tuple[int, int] = (0, 0)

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
        self.vel_cmd = np.array([float(vx), float(vy), float(wz)], dtype=np.float64)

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

    def _get_obs(self) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        od = self.get_obs_dict()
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
        return obs, od

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._apply_domain_randomization()
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)

        if self.dr.enabled and self.dr.init_pos_noise_rad > 0.0:
            noise = self._rng.uniform(-self.dr.init_pos_noise_rad, self.dr.init_pos_noise_rad, size=18)
            self.data.qpos[7:25] = np.clip(self.neutral_q + noise, self.ctrl_low, self.ctrl_high)
            self.data.ctrl[:] = self.data.qpos[7:25]

        if options and "vel_cmd" in options:
            self.vel_cmd = np.asarray(options["vel_cmd"], dtype=np.float64)

        mujoco.mj_forward(self.model, self.data)
        self._step_count = 0
        self._prev_action = np.zeros(18, dtype=np.float64)

        obs, od = self._get_obs()
        info = self._build_info(od)
        return obs, info

    def _build_info(self, od: Dict[str, np.ndarray]) -> Dict[str, Any]:
        roll, pitch, yaw = quat_wxyz_to_rpy(self.data.qpos[3:7])
        torques = od["actuator_torque"]
        current_a = estimate_battery_current_a(torques)
        return {
            "trunk_pos": self.data.qpos[:3].copy(),
            "trunk_vel": self.data.qvel[:3].copy(),
            "trunk_rpy_rad": np.array([roll, pitch, yaw], dtype=np.float64),
            "peak_torque_nm": float(np.max(np.abs(torques))),
            "battery_current_a": float(current_a),
            "foot_contacts": od["foot_contacts"].copy(),
            "bms_continuous_ok": bool(current_a <= BATTERY.bms_continuous_a),
            "bms_ok": bool(current_a < BATTERY.bms_peak_a),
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

        q_start = self.data.ctrl.copy()
        for sub in range(1, self.n_substeps + 1):
            alpha = sub / self.n_substeps
            self.data.ctrl[:] = q_start + alpha * (q_target - q_start)
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        obs, od = self._get_obs()
        info = self._build_info(od)

        # Compute body-frame horizontal velocity
        roll, pitch, yaw = info["trunk_rpy_rad"]
        cy, sy = math.cos(yaw), math.sin(yaw)
        vx_w, vy_w = float(self.data.qvel[0]), float(self.data.qvel[1])
        vx_b = cy * vx_w + sy * vy_w
        vy_b = -sy * vx_w + cy * vy_w
        wz_b = float(self.data.qvel[5])

        # Dense walking reward
        lin_err_sq = (vx_b - self.vel_cmd[0]) ** 2 + (vy_b - self.vel_cmd[1]) ** 2
        yaw_err_sq = (wz_b - self.vel_cmd[2]) ** 2
        r_vel = 2.0 * math.exp(-lin_err_sq / 0.04) + 0.5 * math.exp(-yaw_err_sq / 0.25)

        height = float(self.data.qpos[2])
        r_upright = -2.0 * (roll * roll + pitch * pitch) + 0.3 * math.exp(
            -((height - self.target_height) ** 2) / 0.0004
        )
        action_delta = norm_act - self._prev_action
        r_smooth = -0.05 * float(np.dot(action_delta, action_delta))

        current_a = info["battery_current_a"]
        # Penalize total 12V draw (including Pi 5 + Active Cooler + 720P camera = 8.0 W)
        # above KBT 5.0 A continuous rating and sharply above 9.0 A peak safety ceiling.
        bms_cont_excess = max(0.0, current_a - BATTERY.bms_continuous_a)
        bms_peak_excess = max(0.0, current_a - (BATTERY.bms_peak_a - 1.0))
        r_energy = (
            -0.04 * current_a
            - 0.5 * (bms_cont_excess * bms_cont_excess)
            - 2.0 * (bms_peak_excess * bms_peak_excess)
        )

        reward = float(r_vel + r_upright + r_smooth + r_energy + 0.20)
        self._prev_action = norm_act.copy()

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
