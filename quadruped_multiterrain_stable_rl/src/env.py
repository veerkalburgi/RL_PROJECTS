from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import math
import numpy as np
import pybullet as p
import pybullet_data


@dataclass
class EnvConfig:
    render: bool = False
    seed: int = 0
    num_agents: int = 4
    time_step: float = 1.0 / 240.0
    action_repeat: int = 4
    episode_steps: int = 1000 

    # Control
    action_scale: float = 0.35
    max_force: float = 25.0

    # Terrain
    terrain_types: Tuple[str, ...] = ("flat", "rough", "slope", "steps")
    terrain_randomize: bool = True
    terrain_tile_size: float = 3.0
    terrain_cells_per_tile: int = 18
    terrain_height_scale: float = 0.10

    # Reset randomization
    random_start: bool = True
    start_xy_range: float = 0.6
    start_yaw_range: float = math.pi
    start_height: float = 0.45

    # Friction randomization
    friction_randomize: bool = True
    friction_range: Tuple[float, float] = (0.4, 1.2)

    # Stability rewards
    forward_weight: float = 0.6
    lateral_weight: float = 0.5
    yaw_rate_weight: float = 0.3
    tilt_weight: float = 0.4
    height_weight: float = 0.8
    action_weight: float = 0.02
    survival_bonus: float = 0.5
    reward_offset: float = 0.8
    target_vx: float = 0.4
    max_penalty: float = 1.5
    height_target: float = 0.45
    reward_scale: float = 1.0

    # Termination thresholds
    min_height: float = 0.22
    max_roll: float = 0.7
    max_pitch: float = 0.7


class MultiTerrainQuadrupedEnv:
    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.client_id = p.connect(p.GUI if cfg.render else p.DIRECT)
        p.setTimeStep(cfg.time_step, physicsClientId=self.client_id)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client_id)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client_id)

        self.robot_ids: List[int] = []
        self.joint_indices: List[int] = []
        self.default_joint_positions: np.ndarray = np.zeros(1, dtype=np.float32)
        self.base_positions: List[Tuple[float, float, float]] = []
        self.step_counts = np.zeros(self.cfg.num_agents, dtype=np.int32)
        self.push_counters = np.zeros(self.cfg.num_agents, dtype=np.int32)

        self.terrain_types: List[str] = list(self.cfg.terrain_types)
        self.agent_terrain_index: List[int] = []
        self.tile_terrain_index = None
        self.heightfield = None
        self.heightfield_rows = 0
        self.heightfield_cols = 0
        self.heightfield_cell_size = 0.0
        self.heightfield_origin = (0.0, 0.0)

        self._load_world()

    def close(self):
        if self.client_id is not None:
            p.disconnect(physicsClientId=self.client_id)
            self.client_id = None

    @property
    def action_dim(self) -> int:
        return len(self.joint_indices)

    @property
    def obs_dim(self) -> int:
        return 1 + 3 + 3 + 3 + 2 * self.action_dim

    def reset(self) -> np.ndarray:
        p.resetSimulation(physicsClientId=self.client_id)
        p.setTimeStep(self.cfg.time_step, physicsClientId=self.client_id)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client_id)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client_id)

        self.robot_ids = []
        self.joint_indices = []
        self.default_joint_positions = np.zeros(1, dtype=np.float32)
        self.base_positions = []
        self.step_counts = np.zeros(self.cfg.num_agents, dtype=np.int32)
        self.push_counters = np.zeros(self.cfg.num_agents, dtype=np.int32)

        self.agent_terrain_index = []
        self.tile_terrain_index = None
        self.heightfield = None
        self.heightfield_rows = 0
        self.heightfield_cols = 0
        self.heightfield_cell_size = 0.0
        self.heightfield_origin = (0.0, 0.0)

        self._load_world()
        return self._get_obs_all()

    def step(self, actions: np.ndarray):
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != (self.cfg.num_agents, self.action_dim):
            raise ValueError(f"Expected actions shape {(self.cfg.num_agents, self.action_dim)}, got {actions.shape}")

        actions = np.clip(actions, -1.0, 1.0)
        target_positions = self.default_joint_positions + actions * self.cfg.action_scale

        for i, robot_id in enumerate(self.robot_ids):
            p.setJointMotorControlArray(
                robot_id,
                self.joint_indices,
                controlMode=p.POSITION_CONTROL,
                targetPositions=target_positions[i].tolist(),
                forces=[self.cfg.max_force] * self.action_dim,
                physicsClientId=self.client_id,
            )

        for _ in range(self.cfg.action_repeat):
            p.stepSimulation(physicsClientId=self.client_id)

        

        obs = self._get_obs_all()
        rewards, dones, components = self._compute_rewards_dones(obs, actions)

        for i, done in enumerate(dones):
            self.step_counts[i] += 1
            if done:
                self._reset_robot(i)

        infos = []
        for i in range(self.cfg.num_agents):
            infos.append(
                {
                    "terrain": self.terrain_types[self.agent_terrain_index[i]],
                    "reward_components": {k: float(v[i]) for k, v in components.items()},
                }
            )
        return obs, rewards, dones, infos

    def _load_world(self):
        grid_size = int(math.ceil(math.sqrt(self.cfg.num_agents)))
        self._create_heightfield(grid_size)
        spacing = self.cfg.terrain_tile_size

        center_offset = 0.5 * (grid_size - 1) * spacing
        for idx in range(self.cfg.num_agents):
            row = idx // grid_size
            col = idx % grid_size
            base_x = row * spacing - center_offset
            base_y = col * spacing - center_offset
            terrain_index = self._assign_terrain(row, col, grid_size)
            base_z = self.cfg.start_height + self._terrain_height_at(base_x, base_y)
            base_pos = (base_x, base_y, base_z)
            self.base_positions.append(base_pos)

            robot_id = p.loadURDF(
                "laikago/laikago.urdf",
                basePosition=base_pos,
                baseOrientation=p.getQuaternionFromEuler([0.0, 0.0, 0.0]),
                flags=p.URDF_USE_SELF_COLLISION,
                physicsClientId=self.client_id,
            )
            self.robot_ids.append(robot_id)
            self.agent_terrain_index.append(terrain_index)

        self.joint_indices = self._get_actuated_joint_indices(self.robot_ids[0])
        defaults = self._get_default_joint_positions(self.robot_ids[0], self.joint_indices)
        self.default_joint_positions = np.tile(np.array(defaults, dtype=np.float32), (self.cfg.num_agents, 1))

        for i in range(self.cfg.num_agents):
            self._reset_robot(i)

    def _get_actuated_joint_indices(self, robot_id: int) -> List[int]:
        joint_indices = []
        for j in range(p.getNumJoints(robot_id, physicsClientId=self.client_id)):
            info = p.getJointInfo(robot_id, j, physicsClientId=self.client_id)
            if info[2] == p.JOINT_REVOLUTE:
                joint_indices.append(j)
        return joint_indices

    def _get_default_joint_positions(self, robot_id: int, joint_indices: List[int]) -> List[float]:
        defaults = []
        for j in joint_indices:
            name = p.getJointInfo(robot_id, j, physicsClientId=self.client_id)[1].decode("utf-8")
            if "hip" in name:
                defaults.append(0.0)
            elif "upper" in name:
                defaults.append(0.8)
            elif "lower" in name:
                defaults.append(-1.5)
            else:
                defaults.append(0.0)
        return defaults

    def _reset_robot(self, index: int):
        robot_id = self.robot_ids[index]
        base_x, base_y, _ = self.base_positions[index]
        base_z = self.cfg.start_height + self._terrain_height_at(base_x, base_y)
        if self.cfg.random_start:
            base_x += float(self.rng.uniform(-self.cfg.start_xy_range, self.cfg.start_xy_range))
            base_y += float(self.rng.uniform(-self.cfg.start_xy_range, self.cfg.start_xy_range))
        yaw = float(self.rng.uniform(-self.cfg.start_yaw_range, self.cfg.start_yaw_range)) if self.cfg.random_start else 0.0
        base_pos = (base_x, base_y, base_z)
        base_orn = p.getQuaternionFromEuler([math.pi / 2.0, 0.0, yaw]) #changes made
        p.resetBasePositionAndOrientation(
            robot_id,
            base_pos,
            base_orn,
            physicsClientId=self.client_id,
        )
        p.resetBaseVelocity(robot_id, [0, 0, 0], [0, 0, 0], physicsClientId=self.client_id)
        for j, q in zip(self.joint_indices, self.default_joint_positions[index]):
            p.resetJointState(robot_id, j, q, targetVelocity=0.0, physicsClientId=self.client_id)

    def _get_obs_all(self) -> np.ndarray:
        obs = np.zeros((self.cfg.num_agents, self.obs_dim), dtype=np.float32)
        for i, robot_id in enumerate(self.robot_ids):
            obs[i] = self._get_obs(robot_id)
        return obs

    def _get_obs(self, robot_id: int) -> np.ndarray:
        base_pos, base_orn = p.getBasePositionAndOrientation(robot_id, physicsClientId=self.client_id)
        lin_vel, ang_vel = p.getBaseVelocity(robot_id, physicsClientId=self.client_id)
        roll, pitch, yaw = p.getEulerFromQuaternion(base_orn)

        joint_states = p.getJointStates(robot_id, self.joint_indices, physicsClientId=self.client_id)
        joint_pos = np.array([s[0] for s in joint_states], dtype=np.float32)
        joint_vel = np.array([s[1] for s in joint_states], dtype=np.float32)

        obs = np.concatenate(
            [
                np.array([base_pos[2]], dtype=np.float32),
                np.array(lin_vel, dtype=np.float32),
                np.array(ang_vel, dtype=np.float32),
                np.array([roll, pitch, yaw], dtype=np.float32),
                joint_pos,
                joint_vel,
            ],
            axis=0,
        )
        return obs

    def _compute_rewards_dones(self, obs: np.ndarray, actions: np.ndarray):
        base_heights = obs[:, 0]
        lin_vel = obs[:, 1:4]
        ang_vel = obs[:, 4:7]
        rpy = obs[:, 7:10]

        yaw = rpy[:, 2]
        cos_yaw = np.cos(yaw)
        sin_yaw = np.sin(yaw)
        forward_vel = cos_yaw * lin_vel[:, 0] + sin_yaw * lin_vel[:, 1]
        lateral_vel = np.abs(-sin_yaw * lin_vel[:, 0] + cos_yaw * lin_vel[:, 1])
        yaw_rate = np.abs(ang_vel[:, 2])
        tilt_penalty = np.abs(rpy[:, 0]) + np.abs(rpy[:, 1])
        height_error = np.abs(base_heights - self.cfg.height_target)
        action_penalty = np.mean(np.square(actions), axis=1)

        forward_reward = np.maximum(forward_vel, 0.0)
        speed_track = 1.0 - np.abs(forward_vel - self.cfg.target_vx)
        speed_track = np.clip(speed_track, -1.0, 1.0)

        penalty = (
            self.cfg.lateral_weight * lateral_vel
            + self.cfg.yaw_rate_weight * yaw_rate
            + self.cfg.tilt_weight * tilt_penalty
            + self.cfg.height_weight * height_error
            + self.cfg.action_weight * action_penalty
        )
        penalty = np.clip(penalty, 0.0, self.cfg.max_penalty)

        reward = (
            self.cfg.reward_offset
            + self.cfg.survival_bonus
            + self.cfg.forward_weight * forward_reward
            + 0.3 * speed_track
            - penalty
        )
        reward = reward * self.cfg.reward_scale

        too_low = base_heights < self.cfg.min_height
        too_tilted = (np.abs(rpy[:, 0]) > self.cfg.max_roll) | (np.abs(rpy[:, 1]) > self.cfg.max_pitch)
        time_up = self.step_counts >= self.cfg.episode_steps
        done = too_low | too_tilted | time_up
        components = {
            "forward_reward": forward_reward,
            "speed_track": speed_track,
            "lateral_penalty": self.cfg.lateral_weight * lateral_vel,
            "yaw_penalty": self.cfg.yaw_rate_weight * yaw_rate,
            "tilt_penalty": self.cfg.tilt_weight * tilt_penalty,
            "height_penalty": self.cfg.height_weight * height_error,
            "action_penalty": self.cfg.action_weight * action_penalty,
            "total_penalty": penalty,
            "reward_offset": np.full_like(reward, self.cfg.reward_offset),
            "survival_bonus": np.full_like(reward, self.cfg.survival_bonus),
        }
        return reward.astype(np.float32), done.astype(np.bool_), components

    def _assign_terrain(self, row: int, col: int, grid_size: int) -> int:
        if self.tile_terrain_index is None:
            tile_index = row * grid_size + col
            return tile_index % len(self.terrain_types)
        return int(self.tile_terrain_index[row, col])

    def _create_heightfield(self, grid_size: int):
        cells_per_tile = self.cfg.terrain_cells_per_tile
        rows = grid_size * cells_per_tile
        cols = grid_size * cells_per_tile
        self.heightfield_rows = rows
        self.heightfield_cols = cols
        self.heightfield_cell_size = self.cfg.terrain_tile_size / cells_per_tile
        origin_offset = 0.5 * (rows - 1) * self.heightfield_cell_size
        self.heightfield_origin = (-origin_offset, -origin_offset)

        heightfield = np.zeros((rows, cols), dtype=np.float32)
        rng = self.rng
        self.tile_terrain_index = np.zeros((grid_size, grid_size), dtype=np.int32)

        for tile_r in range(grid_size):
            for tile_c in range(grid_size):
                if self.cfg.terrain_randomize:
                    terrain_index = int(rng.integers(0, len(self.terrain_types)))
                else:
                    terrain_index = (tile_r * grid_size + tile_c) % len(self.terrain_types)
                self.tile_terrain_index[tile_r, tile_c] = terrain_index
                terrain_type = self.terrain_types[terrain_index]
                tile = self._generate_tile(terrain_type, cells_per_tile, rng)
                r0 = tile_r * cells_per_tile
                c0 = tile_c * cells_per_tile
                heightfield[r0 : r0 + cells_per_tile, c0 : c0 + cells_per_tile] = tile

        self.heightfield = heightfield
        heightfield_data = heightfield.flatten(order="C").tolist()

        shape_id = p.createCollisionShape(
            shapeType=p.GEOM_HEIGHTFIELD,
            meshScale=[self.heightfield_cell_size, self.heightfield_cell_size, self.cfg.terrain_height_scale],
            heightfieldTextureScaling=rows / 2,
            heightfieldData=heightfield_data,
            numHeightfieldRows=rows,
            numHeightfieldColumns=cols,
            physicsClientId=self.client_id,
        )
        terrain_id = p.createMultiBody(0, shape_id, physicsClientId=self.client_id)
        if self.cfg.friction_randomize:
            mu = float(self.rng.uniform(self.cfg.friction_range[0], self.cfg.friction_range[1]))
            p.changeDynamics(terrain_id, -1, lateralFriction=mu, physicsClientId=self.client_id)

    def _generate_tile(self, terrain_type: str, size: int, rng: np.random.Generator) -> np.ndarray:
        if terrain_type == "flat":
            return np.zeros((size, size), dtype=np.float32)
        if terrain_type == "rough":
            noise = rng.uniform(-1.0, 1.0, size=(size, size)).astype(np.float32)
            for _ in range(2):
                noise = (
                    noise
                    + np.roll(noise, 1, axis=0)
                    + np.roll(noise, -1, axis=0)
                    + np.roll(noise, 1, axis=1)
                    + np.roll(noise, -1, axis=1)
                ) / 5.0
            return np.clip(noise, -1.0, 1.0)
        if terrain_type == "slope":
            direction = rng.choice(["x", "y"])
            slope = np.linspace(-1.0, 1.0, size, dtype=np.float32)
            if direction == "x":
                return np.tile(slope, (size, 1))
            return np.tile(slope, (size, 1)).T
        if terrain_type == "steps":
            slope = np.linspace(-1.0, 1.0, size, dtype=np.float32)
            slope = np.tile(slope, (size, 1))
            steps = 6
            return np.round(slope * steps) / steps
        raise ValueError(f"Unknown terrain type: {terrain_type}")

    def _terrain_height_at(self, x: float, y: float) -> float:
        fx = (x - self.heightfield_origin[0]) / self.heightfield_cell_size
        fy = (y - self.heightfield_origin[1]) / self.heightfield_cell_size
        ix = int(np.clip(round(fx), 0, self.heightfield_rows - 1))
        iy = int(np.clip(round(fy), 0, self.heightfield_cols - 1))
        return float(self.heightfield[ix, iy]) * self.cfg.terrain_height_scale

    