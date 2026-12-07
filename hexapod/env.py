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

from hexapod.ik import forward_kinematics_body
from hexapod.mjcf_builder import build_mjcf
from hexapod.spec import BATTERY, CAMERA, KINEMATICS, LEG_CONFIGS, SERVO, estimate_battery_current_a

VALID_RL_TASKS: Tuple[str, ...] = ("stand", "walk", "rough_walk", "crab_walk", "crawl")

# Task-specific 18-D neutral joint poses (LEG_CONFIGS order: FL, ML, RL, FR, MR, RR x coxa, femur, tibia)
STANDARD_NEUTRAL_Q_RAD: np.ndarray = np.tile(
    np.asarray(KINEMATICS.neutral_angles_rad, dtype=np.float64), 6
)
STANDARD_NEUTRAL_Q_RAD.setflags(write=False)

# Crab-walk stance: FL/FR lifted forward & inward like crab claws; ML/MR swept forward
# (ML yaw=+90 deg -> -coxa moves +X forward; MR yaw=-90 deg -> +coxa moves +X forward)
# with >50 mm forward CoM stability margin; RL/RR planted slightly wider/lower for proud nose-up posture.
CRAB_NEUTRAL_Q_RAD: np.ndarray = np.array(
    [
        math.radians(-18.0), math.radians(52.0), math.radians(-55.0),   # FL (raised crab claw)
        math.radians(-34.0), math.radians(14.0), math.radians(-105.0),  # ML (swept forward)
        math.radians(-8.0),  math.radians(26.0), math.radians(-105.0),  # RL (rear wide/lower)
        math.radians(18.0),  math.radians(52.0), math.radians(-55.0),   # FR (raised crab claw)
        math.radians(34.0),  math.radians(14.0), math.radians(-105.0),  # MR (swept forward)
        math.radians(8.0),   math.radians(26.0), math.radians(-105.0),  # RR (rear wide/lower)
    ],
    dtype=np.float64,
)
CRAB_NEUTRAL_Q_RAD.setflags(write=False)

# Low-profile crawl stance: wide flat crouch settling at ~57.6 mm trunk height
# (~11 mm safe clearance under the -46.5 mm battery hatch, camera top ~124.6 mm < 132 mm ceiling).
CRAWL_NEUTRAL_Q_RAD: np.ndarray = np.tile(
    np.array([0.0, math.radians(32.0), math.radians(-105.0)], dtype=np.float64), 6
)
CRAWL_NEUTRAL_Q_RAD.setflags(write=False)


def default_neutral_q_for_task(task: str) -> np.ndarray:
    """Return a fresh 18-D float64 neutral joint pose (rad) for ``task``."""
    if task not in VALID_RL_TASKS:
        raise ValueError(f"Unsupported task {task!r}; expected one of {VALID_RL_TASKS}.")
    if task == "crab_walk":
        return CRAB_NEUTRAL_Q_RAD.copy()
    if task == "crawl":
        return CRAWL_NEUTRAL_Q_RAD.copy()
    return STANDARD_NEUTRAL_Q_RAD.copy()


def _compute_initial_trunk_pose(task: str, neutral_q: np.ndarray, default_z: float) -> Tuple[float, np.ndarray]:
    """Compute initial trunk height (m) and quaternion (w, x, y, z) for gentle touchdown."""
    if task == "crawl":
        qf = float(neutral_q[1])
        qt = float(neutral_q[2])
        foot_z_bot = (
            KINEMATICS.l_femur_m * math.sin(qf)
            + KINEMATICS.l_tibia_sphere_center_mm * 1e-3 * math.sin(qf + qt)
            - KINEMATICS.foot_radius_m
        )
        return float(-foot_z_bot + 0.001), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    if task == "crab_walk":
        p_ml = forward_kinematics_body("ML", neutral_q[3:6])
        p_rl = forward_kinematics_body("RL", neutral_q[6:9])
        pitch0 = math.atan2(float(p_ml[2] - p_rl[2]), float(p_ml[0] - p_rl[0]))
        z_ml_bot = (
            KINEMATICS.l_femur_m * math.sin(float(neutral_q[4]))
            + KINEMATICS.l_tibia_sphere_center_mm * 1e-3 * math.sin(float(neutral_q[4] + neutral_q[5]))
            - KINEMATICS.foot_radius_m
        )
        foot_z_world = -float(p_ml[0]) * math.sin(pitch0) + z_ml_bot * math.cos(pitch0)
        init_z = float(-foot_z_world + 0.001)
        quat = np.array([math.cos(0.5 * pitch0), 0.0, math.sin(0.5 * pitch0), 0.0], dtype=np.float64)
        return init_z, quat

    return float(default_z), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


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
        terrain_level: float = 1.0,
    ) -> None:
        if task not in VALID_RL_TASKS:
            raise ValueError(f"Unsupported task {task!r}; expected one of {VALID_RL_TASKS}.")
        if obs_mode not in ("full", "proprio"):
            raise ValueError(f"Unsupported obs_mode {obs_mode!r}; expected 'full' or 'proprio'.")

        self.task = str(task)
        uses_terrain = self.task in ("rough_walk", "crawl")

        root = Path(__file__).resolve().parent.parent
        if model_path is not None:
            xml_path = Path(model_path).resolve()
        elif uses_terrain:
            xml_path = root / "models" / "hexapod_terrain.xml"
        else:
            xml_path = root / "models" / "hexapod.xml"

        if not xml_path.exists():
            build_mjcf(
                root,
                torque_limit_ratio=torque_limit_ratio,
                output_path=xml_path,
                include_terrain_boxes=uses_terrain,
            )

        self.model_path = xml_path
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)

        self.obs_mode = str(obs_mode)
        self.history_len = max(1, int(history_len))
        self.terrain_level = float(np.clip(float(terrain_level), 0.0, 1.0))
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

        # Cache terrain obstacle & overhead ceiling geom IDs (present in hexapod_terrain.xml)
        self._terrain_box_ids: list[int] = []
        self._terrain_ceiling_ids: list[int] = []
        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid)
            if not gname:
                continue
            if gname.startswith("terrain_box_"):
                self._terrain_box_ids.append(gid)
            elif gname.startswith("terrain_ceiling_"):
                self._terrain_ceiling_ids.append(gid)
        self._terrain_ceiling_id_set = set(self._terrain_ceiling_ids)
        self._active_boxes: list[Tuple[float, float, float, float, float, float, float]] = []
        self._active_ceilings: list[Tuple[float, float, float, float, float]] = []

        # Cache foot site IDs for swing-clearance calculations
        self._foot_site_ids: list[int] = [
            int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"foot_{leg.name}"))
            for leg in LEG_CONFIGS
        ]

        # Cache nominal dynamics & geometry for clean domain randomization and terrain resets
        self._nominal_body_mass = self.model.body_mass.copy()
        self._nominal_body_inertia = self.model.body_inertia.copy()
        self._nominal_geom_friction = self.model.geom_friction.copy()
        self._nominal_geom_pos = self.model.geom_pos.copy()
        self._nominal_geom_quat = self.model.geom_quat.copy()
        self._nominal_geom_size = self.model.geom_size.copy()
        self._nominal_geom_rbound = self.model.geom_rbound.copy()
        self._nominal_geom_aabb = self.model.geom_aabb.copy()
        self._nominal_actuator_gain = self.model.actuator_gainprm.copy()
        self._nominal_actuator_bias = self.model.actuator_biasprm.copy()
        self._nominal_actuator_forcerange = self.model.actuator_forcerange.copy()

        # Apply requested torque limit ratio
        self.set_torque_limit_ratio(torque_limit_ratio)

        # Task-specific neutral stance, joint limits, and target trunk height
        self.neutral_q = default_neutral_q_for_task(self.task)
        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()
        home_z = float(self.model.key_qpos[0, 2]) if self.model.nkey > 0 else 0.082
        self._init_trunk_z, self._init_trunk_quat = _compute_initial_trunk_pose(
            self.task, self.neutral_q, home_z
        )
        if self.task == "crawl":
            self.target_height = 0.058
        elif self.task == "crab_walk":
            self.target_height = 0.078
        else:
            self.target_height = home_z
        self._crab_target_pitch_rad = math.radians(-7.0)
        self._camera_top_offset_m = (CAMERA.center_mm[2] + 0.5 * CAMERA.board_height_mm) * 1e-3
        self._camera_x_offset_m = CAMERA.center_mm[0] * 1e-3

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

    def set_terrain_level(self, level: float) -> None:
        """Set procedural terrain/ceiling difficulty level clamped to [0.0, 1.0]."""
        self.terrain_level = float(np.clip(float(level), 0.0, 1.0))

    def set_velocity_command(self, vx: float, vy: float = 0.0, wz: float = 0.0) -> None:
        if self.task == "stand":
            self.vel_cmd = np.zeros(3, dtype=np.float64)
        else:
            self.vel_cmd = np.array([float(vx), float(vy), float(wz)], dtype=np.float64)

    def _sample_random_vel_cmd(self) -> np.ndarray:
        """Sample randomized task-appropriate velocity command."""
        if self.task == "stand":
            return np.zeros(3, dtype=np.float64)
        if self.task in ("crab_walk", "crawl"):
            if self._rng.random() < 0.15:
                return np.zeros(3, dtype=np.float64)
            return np.array(
                [
                    float(self._rng.uniform(-0.10, 0.12)),
                    float(self._rng.uniform(-0.08, 0.08)),
                    float(self._rng.uniform(-0.60, 0.60)),
                ],
                dtype=np.float64,
            )
        if self.task == "rough_walk":
            if self._rng.random() < 0.15:
                return np.zeros(3, dtype=np.float64)
            return np.array(
                [
                    float(self._rng.uniform(-0.14, 0.18)),
                    float(self._rng.uniform(-0.10, 0.10)),
                    float(self._rng.uniform(-0.60, 0.60)),
                ],
                dtype=np.float64,
            )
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

    def _set_static_box_geom(
        self,
        gid: int,
        pos: Tuple[float, float, float],
        quat: Tuple[float, float, float, float],
        half_size: Tuple[float, float, float],
    ) -> None:
        hx, hy, hz = float(half_size[0]), float(half_size[1]), float(half_size[2])
        self.model.geom_pos[gid] = (float(pos[0]), float(pos[1]), float(pos[2]))
        self.model.geom_quat[gid] = (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
        self.model.geom_size[gid] = (hx, hy, hz)
        self.model.geom_rbound[gid] = math.sqrt(hx * hx + hy * hy + hz * hz)
        self.model.geom_aabb[gid] = (0.0, 0.0, 0.0, hx, hy, hz)

    def _reset_terrain(self) -> None:
        """Park all unused terrain/ceiling geoms underground and place task obstacles."""
        self._active_boxes = []
        self._active_ceilings = []
        if not self._terrain_box_ids and not self._terrain_ceiling_ids:
            return

        # Park every terrain box & ceiling beam cleanly underground at z = -2.0
        for gid in self._terrain_box_ids:
            self._set_static_box_geom(gid, (0.0, 0.0, -2.0), (1.0, 0.0, 0.0, 0.0), (0.10, 0.08, 0.01))
        for gid in self._terrain_ceiling_ids:
            self._set_static_box_geom(gid, (0.0, 0.0, -2.0), (1.0, 0.0, 0.0, 0.0), (0.12, 0.80, 0.015))

        if self.task == "rough_walk" and self._terrain_box_ids:
            lvl = self.terrain_level
            h_min = 0.0005 + 0.0095 * lvl  # 0.5 mm -> 10.0 mm
            h_max = 0.0060 + 0.0260 * lvl  # 6.0 mm -> 32.0 mm
            spawn_clear_r = 0.35
            placed_xy: list[Tuple[float, float]] = []

            for idx, gid in enumerate(self._terrain_box_ids):
                length = float(self._rng.uniform(0.14, 0.34))
                width = float(self._rng.uniform(0.12, 0.24))
                box_h = float(self._rng.uniform(h_min, h_max))
                hx = 0.5 * length
                hy = 0.5 * width
                hz = 0.5 * box_h
                box_r = math.hypot(hx, hy)
                min_center_r = spawn_clear_r + box_r

                # Concentrate half the books in the forward corridor, half all around the arena
                cx, cy = min_center_r + 0.15, 0.0
                for _ in range(16):
                    if idx < len(self._terrain_box_ids) // 2:
                        rad = float(self._rng.uniform(min_center_r, 1.85))
                        ang = float(self._rng.uniform(-0.48 * math.pi, 0.48 * math.pi))
                    else:
                        rad = float(self._rng.uniform(min_center_r, 2.25))
                        ang = float(self._rng.uniform(-math.pi, math.pi))
                    cand_x = rad * math.cos(ang)
                    cand_y = rad * math.sin(ang)
                    if all(math.hypot(cand_x - px, cand_y - py) >= 0.20 for px, py in placed_xy):
                        cx, cy = cand_x, cand_y
                        break
                    cx, cy = cand_x, cand_y

                placed_xy.append((cx, cy))
                yaw = float(self._rng.uniform(-math.pi, math.pi))
                quat = (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))
                self._set_static_box_geom(gid, (cx, cy, hz), quat, (hx, hy, hz))
                if self.dr.enabled:
                    self.model.geom_friction[gid, 0] = float(self._rng.uniform(0.70, 1.30))
                self._active_boxes.append((cx, cy, math.cos(yaw), math.sin(yaw), hx, hy, box_h))

        elif self.task == "crawl" and self._terrain_ceiling_ids:
            # Overhead low-clearance beams across forward/backward paths:
            # bottom clearance goes from 158 mm (level=0.0) down to 132 mm (level=1.0).
            x_positions = (-0.85, -0.35, 0.35, 0.85)
            base_clearance = 0.158 - 0.026 * self.terrain_level
            hx, hy, hz = 0.12, 0.80, 0.015
            for idx, gid in enumerate(self._terrain_ceiling_ids):
                cx = x_positions[idx % len(x_positions)]
                jitter = float(self._rng.uniform(-0.004, 0.004)) if self.dr.enabled else 0.0
                clearance_z = max(0.115, base_clearance + jitter)
                cz = clearance_z + hz
                self._set_static_box_geom(gid, (cx, 0.0, cz), (1.0, 0.0, 0.0, 0.0), (hx, hy, hz))
                self._active_ceilings.append((cx, 0.0, hx, hy, clearance_z))

        # Rebuild MuJoCo's static worldbody BVH so moved/resized geoms collide accurately
        mujoco.mj_setConst(self.model, self.data)

    def _local_terrain_height(self, x: float, y: float) -> float:
        """Return top surface height (m) of any active terrain box directly under world (x, y)."""
        if not self._active_boxes:
            return 0.0
        ground_z = 0.0
        for cx, cy, cos_y, sin_y, hx, hy, top_z in self._active_boxes:
            dx = x - cx
            dy = y - cy
            lx = cos_y * dx + sin_y * dy
            if abs(lx) > hx:
                continue
            ly = -sin_y * dx + cos_y * dy
            if abs(ly) <= hy and top_z > ground_z:
                ground_z = top_z
        return ground_z

    def _check_ceiling_contact(self, trunk_x: float, trunk_y: float, trunk_z: float, yaw: float) -> Tuple[bool, float]:
        """Return (physical_ceiling_contact, camera_top_intrusion_m) for active ceiling beams."""
        if not self._active_ceilings:
            return False, 0.0
        contact = False
        ncon = int(self.data.ncon)
        if ncon > 0:
            c_g1 = self.data.contact.geom1
            c_g2 = self.data.contact.geom2
            ceil_set = self._terrain_ceiling_id_set
            for i in range(ncon):
                if int(c_g1[i]) in ceil_set or int(c_g2[i]) in ceil_set:
                    contact = True
                    break

        cam_x = trunk_x + self._camera_x_offset_m * math.cos(yaw)
        cam_y = trunk_y + self._camera_x_offset_m * math.sin(yaw)
        cam_top_z = trunk_z + self._camera_top_offset_m
        intrusion = 0.0
        for cx, cy, hx, hy, clearance_z in self._active_ceilings:
            if abs(cam_x - cx) <= (hx + 0.02) and abs(cam_y - cy) <= hy:
                over = cam_top_z - clearance_z
                if over > intrusion:
                    intrusion = over
        return contact, intrusion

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
        self._reset_terrain()
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.data.xfrc_applied[:] = 0.0

        # Apply task-specific initial trunk pose and neutral joint configuration
        self.data.qpos[2] = self._init_trunk_z
        self.data.qpos[3:7] = self._init_trunk_quat
        self.data.qpos[7:25] = self.neutral_q
        self.data.ctrl[:] = self.neutral_q

        if self.dr.enabled:
            if self.task == "stand":
                init_noise = max(float(self.dr.init_pos_noise_rad), 0.15)
            elif self.task == "crawl":
                init_noise = min(float(self.dr.init_pos_noise_rad), 0.025)
            elif self.task == "crab_walk":
                init_noise = min(float(self.dr.init_pos_noise_rad), 0.03)
            else:
                init_noise = float(self.dr.init_pos_noise_rad)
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
        ceiling_contact: Optional[bool] = None,
        local_ground_z: Optional[float] = None,
    ) -> Dict[str, Any]:
        roll, pitch, yaw = quat_wxyz_to_rpy(self.data.qpos[3:7])
        trunk_x = float(self.data.qpos[0])
        trunk_y = float(self.data.qpos[1])
        trunk_z = float(self.data.qpos[2])
        if local_ground_z is None:
            local_ground_z = self._local_terrain_height(trunk_x, trunk_y)
        if ceiling_contact is None:
            ceiling_contact, _ = self._check_ceiling_contact(trunk_x, trunk_y, trunk_z, yaw)
        claw_contacts = int((od["foot_contacts"][0] > 0.5) + (od["foot_contacts"][3] > 0.5))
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
            "terrain_level": float(self.terrain_level),
            "ceiling_contact": bool(ceiling_contact),
            "claw_contacts": int(claw_contacts),
            "local_ground_z": float(local_ground_z),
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

        # Optional mid-episode velocity command resampling during randomized locomotion training
        if (
            self.task != "stand"
            and self.dr.enabled
            and self.dr.randomize_vel_cmd
            and self._step_count % 250 == 0
        ):
            self.vel_cmd = self._sample_random_vel_cmd()

        old_prev_action = self._prev_action.copy()
        self._prev_action = norm_act.copy()

        obs, od, q_meas = self._get_obs(is_reset=False)
        roll, pitch, yaw = quat_wxyz_to_rpy(self.data.qpos[3:7])
        trunk_x = float(self.data.qpos[0])
        trunk_y = float(self.data.qpos[1])
        height = float(self.data.qpos[2])
        local_ground_z = self._local_terrain_height(trunk_x, trunk_y)
        ceiling_contact, cam_intrusion = self._check_ceiling_contact(trunk_x, trunk_y, height, yaw)

        info = self._build_info(
            od,
            q_meas=q_meas,
            push_active=push_active,
            ceiling_contact=ceiling_contact,
            local_ground_z=local_ground_z,
        )

        # Compute body-frame horizontal velocity
        cy, sy = math.cos(yaw), math.sin(yaw)
        vx_w, vy_w = float(self.data.qvel[0]), float(self.data.qvel[1])
        vx_b = cy * vx_w + sy * vy_w
        vy_b = -sy * vx_w + cy * vy_w
        wz_b = float(self.data.qvel[5])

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
            terminated = bool(
                abs(roll) > math.radians(60.0)
                or abs(pitch) > math.radians(60.0)
                or height < 0.035
            )
        elif self.task == "rough_walk":
            target_z = local_ground_z + self.target_height
            lin_err_sq = (vx_b - self.vel_cmd[0]) ** 2 + (vy_b - self.vel_cmd[1]) ** 2
            yaw_err_sq = (wz_b - self.vel_cmd[2]) ** 2
            r_vel = 2.0 * math.exp(-lin_err_sq / 0.04) + 0.5 * math.exp(-yaw_err_sq / 0.25)
            r_upright = -1.6 * (roll * roll + pitch * pitch) + 0.45 * math.exp(
                -((height - target_z) ** 2) / 0.0005
            )
            # Foot-clearance swing bonus when commanded to move, encouraging clean steps over books
            r_clearance = 0.0
            cmd_mag = math.hypot(float(self.vel_cmd[0]), float(self.vel_cmd[1])) + 0.15 * abs(float(self.vel_cmd[2]))
            if cmd_mag > 0.02:
                swing_sum = 0.0
                swing_count = 0
                contacts = od["foot_contacts"]
                for i, sid in enumerate(self._foot_site_ids):
                    if contacts[i] < 0.5 and sid >= 0:
                        fpos = self.data.site_xpos[sid]
                        fg = self._local_terrain_height(float(fpos[0]), float(fpos[1]))
                        clr = max(0.0, float(fpos[2]) - fg)
                        swing_sum += min(clr, 0.035) / 0.035
                        swing_count += 1
                if swing_count > 0:
                    r_clearance = 0.08 * (swing_sum / swing_count)
            reward = float(r_vel + r_upright + r_clearance + r_smooth + r_energy + 0.25)
            terminated = bool(
                abs(roll) > math.radians(60.0)
                or abs(pitch) > math.radians(60.0)
                or (height - local_ground_z) < 0.035
            )
        elif self.task == "crab_walk":
            lin_err_sq = (vx_b - self.vel_cmd[0]) ** 2 + (vy_b - self.vel_cmd[1]) ** 2
            yaw_err_sq = (wz_b - self.vel_cmd[2]) ** 2
            r_vel = 2.0 * math.exp(-lin_err_sq / 0.03) + 0.5 * math.exp(-yaw_err_sq / 0.25)
            r_claw_ground = -2.5 * float(info["claw_contacts"])
            q_pos = od["joint_pos"]
            claw_err_fl = q_pos[0:3] - self.neutral_q[0:3]
            claw_err_fr = q_pos[9:12] - self.neutral_q[9:12]
            claw_err_sq = float(np.dot(claw_err_fl, claw_err_fl) + np.dot(claw_err_fr, claw_err_fr))
            r_claw_pose = 0.45 * math.exp(-claw_err_sq / 0.25)
            pitch_err = pitch - self._crab_target_pitch_rad
            r_upright = -2.0 * (roll * roll + pitch_err * pitch_err) + 0.35 * math.exp(
                -((height - self.target_height) ** 2) / 0.0005
            )
            reward = float(r_vel + r_claw_ground + r_claw_pose + r_upright + r_smooth + r_energy + 0.25)
            terminated = bool(
                abs(roll) > math.radians(60.0)
                or abs(pitch) > math.radians(60.0)
                or height < 0.038
            )
        elif self.task == "crawl":
            lin_err_sq = (vx_b - self.vel_cmd[0]) ** 2 + (vy_b - self.vel_cmd[1]) ** 2
            yaw_err_sq = (wz_b - self.vel_cmd[2]) ** 2
            r_vel = 2.0 * math.exp(-lin_err_sq / 0.03) + 0.5 * math.exp(-yaw_err_sq / 0.25)
            r_upright = -2.2 * (roll * roll + pitch * pitch) + 0.75 * math.exp(
                -((height - self.target_height) ** 2) / 0.00015
            )
            r_ceiling = (-4.0 if ceiling_contact else 0.0) - 30.0 * cam_intrusion
            reward = float(r_vel + r_upright + r_ceiling + r_smooth + r_energy + 0.25)
            terminated = bool(
                abs(roll) > math.radians(60.0)
                or abs(pitch) > math.radians(60.0)
                or height < 0.047
            )
        else:
            # Dense flat walking reward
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
