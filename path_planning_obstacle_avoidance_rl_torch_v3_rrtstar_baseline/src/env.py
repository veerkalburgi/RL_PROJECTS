from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Tuple

import numpy as np


@dataclass
class EnvConfig:
    world_size: float = 10.0
    n_obstacles: int = 8
    obstacle_radius_min: float = 0.35
    obstacle_radius_max: float = 0.9
    dynamic_obstacles: bool = True
    obstacle_speed_min: float = 0.04
    obstacle_speed_max: float = 0.18
    robot_radius: float = 0.20
    max_linear_speed: float = 0.6
    max_angular_speed: float = 1.6
    dt: float = 0.10
    lidar_rays: int = 16
    lidar_max_range: float = 3.0
    lidar_step: float = 0.08
    moving_goal: bool = True
    goal_speed: float = 0.10
    goal_motion: str = "circle"
    goal_orbit_radius: float = 1.4
    goal_margin: float = 0.8
    goal_tolerance: float = 0.35
    max_steps: int = 300


class PathPlanningEnv:
    """2D continuous navigation environment with circular obstacles.

    State: [x, y, cos(theta), sin(theta), goal_dx, goal_dy, linear_v, angular_v, lidar...]
    Action: [linear_command, angular_command] in [-1, 1]
    """

    def __init__(self, config: EnvConfig | None = None, seed: int = 0):
        self.cfg = config or EnvConfig()
        self.rng = np.random.default_rng(seed)

        self.obstacles: list[tuple[float, float, float]] = []
        self.obstacle_velocities = np.zeros((0, 2), dtype=np.float32)
        self.robot_pos = np.zeros(2, dtype=np.float32)
        self.robot_theta = 0.0
        self.last_linear_v = 0.0
        self.last_angular_v = 0.0
        self.goal = np.zeros(2, dtype=np.float32)
        self.goal_velocity = np.zeros(2, dtype=np.float32)
        self.goal_center = np.zeros(2, dtype=np.float32)
        self.goal_phase = 0.0
        self.steps = 0

        obs_dim = 8 + self.cfg.lidar_rays
        self.observation_dim = obs_dim
        self.action_dim = 2

    def seed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.seed(seed)

        self.steps = 0
        self.last_linear_v = 0.0
        self.last_angular_v = 0.0

        self.obstacles = self._sample_obstacles(self.cfg.n_obstacles)
        self.obstacle_velocities = self._sample_obstacle_velocities(len(self.obstacles))
        self.robot_pos, self.goal = self._sample_start_goal()
        self._init_goal_motion()
        self.robot_theta = float(self.rng.uniform(-math.pi, math.pi))

        return self._get_obs()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        self.steps += 1

        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)

        linear_v = float(action[0] * self.cfg.max_linear_speed)
        angular_v = float(action[1] * self.cfg.max_angular_speed)

        prev_pos = self.robot_pos.copy()
        goal_before_step = self.goal.copy()
        prev_dist = float(np.linalg.norm(prev_pos - goal_before_step))

        new_theta = self.robot_theta + angular_v * self.cfg.dt
        direction = np.array([math.cos(new_theta), math.sin(new_theta)], dtype=np.float32)
        new_pos = self.robot_pos + direction * (linear_v * self.cfg.dt)

        collision = self._is_collision(new_pos)
        out_of_bounds = self._is_out_of_bounds(new_pos)

        if not collision and not out_of_bounds:
            self.robot_pos = new_pos
            self.robot_theta = new_theta

        self.last_linear_v = linear_v
        self.last_angular_v = angular_v

        # Success check is robust to crossing-through between two steps.
        dist_to_old_goal = float(np.linalg.norm(self.robot_pos - goal_before_step))
        success_on_segment = (
            self._point_to_segment_distance(goal_before_step, prev_pos, self.robot_pos) <= self.cfg.goal_tolerance
        )
        success = success_on_segment or (dist_to_old_goal <= self.cfg.goal_tolerance)

        # Update dynamic world only if episode is still alive.
        if not success and not collision and not out_of_bounds:
            if self.cfg.dynamic_obstacles:
                self._update_obstacles()
            if self.cfg.moving_goal:
                self._update_goal()

        dist = self._goal_distance(self.robot_pos)
        success = success or (dist <= self.cfg.goal_tolerance)
        timeout = self.steps >= self.cfg.max_steps
        done = success or collision or out_of_bounds or timeout

        # Progress is computed w.r.t. goal state at decision time (stable learning signal).
        progress_reward = (prev_dist - dist_to_old_goal) * 3.0
        time_penalty = -0.01
        turn_penalty = -0.002 * abs(angular_v)
        near_obstacle_penalty = -0.02 * self._near_obstacle_ratio()
        goal_tracking_penalty = -0.003 if self.cfg.moving_goal else 0.0

        # Encourage motion toward the goal direction.
        move_vec = self.robot_pos - prev_pos
        goal_vec = goal_before_step - prev_pos
        move_norm = float(np.linalg.norm(move_vec))
        goal_norm = float(np.linalg.norm(goal_vec))
        alignment_reward = 0.0
        if move_norm > 1e-6 and goal_norm > 1e-6:
            alignment = float(np.dot(move_vec, goal_vec) / (move_norm * goal_norm))
            alignment_reward = 0.08 * alignment

        reward = (
            progress_reward
            + alignment_reward
            + time_penalty
            + turn_penalty
            + near_obstacle_penalty
            + goal_tracking_penalty
        )

        if success:
            # Guarantee visible success reward (at least +10 net).
            reward = max(reward, 0.0) + 10.0
        if collision or out_of_bounds:
            reward -= 10.0

        info = {
            "success": success,
            "collision": collision or out_of_bounds,
            "timeout": timeout,
            "distance_to_goal": dist,
            "goal_velocity_norm": float(np.linalg.norm(self.goal_velocity)),
            "steps": self.steps,
        }
        return self._get_obs(), float(reward), done, info

    @staticmethod
    def _point_to_segment_distance(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom < 1e-12:
            return float(np.linalg.norm(point - a))
        t = float(np.dot(point - a, ab) / denom)
        t = float(np.clip(t, 0.0, 1.0))
        proj = a + t * ab
        return float(np.linalg.norm(point - proj))

    def _sample_obstacles(self, n: int) -> list[tuple[float, float, float]]:
        obstacles: list[tuple[float, float, float]] = []
        for _ in range(n):
            for _try in range(200):
                r = float(self.rng.uniform(self.cfg.obstacle_radius_min, self.cfg.obstacle_radius_max))
                x = float(self.rng.uniform(r + 0.6, self.cfg.world_size - r - 0.6))
                y = float(self.rng.uniform(r + 0.6, self.cfg.world_size - r - 0.6))

                valid = True
                for ox, oy, orad in obstacles:
                    if math.hypot(x - ox, y - oy) < (r + orad + 0.25):
                        valid = False
                        break
                if valid:
                    obstacles.append((x, y, r))
                    break
        return obstacles

    def _sample_obstacle_velocities(self, n: int) -> np.ndarray:
        velocities = np.zeros((n, 2), dtype=np.float32)
        for i in range(n):
            speed = float(self.rng.uniform(self.cfg.obstacle_speed_min, self.cfg.obstacle_speed_max))
            angle = float(self.rng.uniform(-math.pi, math.pi))
            velocities[i, 0] = speed * math.cos(angle)
            velocities[i, 1] = speed * math.sin(angle)
        return velocities

    def _sample_start_goal(self) -> Tuple[np.ndarray, np.ndarray]:
        for _ in range(500):
            start = np.array(
                [
                    self.rng.uniform(0.6, self.cfg.world_size - 0.6),
                    self.rng.uniform(0.6, self.cfg.world_size - 0.6),
                ],
                dtype=np.float32,
            )
            goal = np.array(
                [
                    self.rng.uniform(0.6, self.cfg.world_size - 0.6),
                    self.rng.uniform(0.6, self.cfg.world_size - 0.6),
                ],
                dtype=np.float32,
            )
            if self._is_collision(start) or self._is_collision(goal):
                continue
            if np.linalg.norm(start - goal) < self.cfg.world_size * 0.45:
                continue
            return start, goal
        raise RuntimeError("Could not sample valid start/goal configuration")

    def _init_goal_motion(self) -> None:
        self.goal_phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
        self.goal_center = np.array([self.goal[0], self.goal[1]], dtype=np.float32)
        if self.cfg.goal_motion == "line":
            ang = float(self.rng.uniform(-math.pi, math.pi))
            self.goal_velocity = np.array(
                [self.cfg.goal_speed * math.cos(ang), self.cfg.goal_speed * math.sin(ang)],
                dtype=np.float32,
            )
        else:
            # For circular goal motion, resample center/phase and set a random initial point on the orbit.
            min_start_goal_dist = self.cfg.world_size * 0.25
            margin = self.cfg.goal_margin
            for _ in range(200):
                center = np.array(
                    [
                        float(self.rng.uniform(margin, self.cfg.world_size - margin)),
                        float(self.rng.uniform(margin, self.cfg.world_size - margin)),
                    ],
                    dtype=np.float32,
                )
                phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
                gx = float(center[0] + self.cfg.goal_orbit_radius * math.cos(phase))
                gy = float(center[1] + self.cfg.goal_orbit_radius * math.sin(phase))
                gx = float(np.clip(gx, margin, self.cfg.world_size - margin))
                gy = float(np.clip(gy, margin, self.cfg.world_size - margin))
                candidate_goal = np.array([gx, gy], dtype=np.float32)
                if np.linalg.norm(candidate_goal - self.robot_pos) >= min_start_goal_dist:
                    self.goal_center = center
                    self.goal_phase = phase
                    self.goal = candidate_goal
                    break
            self.goal_velocity = np.zeros(2, dtype=np.float32)

    def _update_goal(self) -> None:
        if self.cfg.goal_motion == "line":
            candidate = self.goal + self.goal_velocity * self.cfg.dt
            margin = self.cfg.goal_margin
            if candidate[0] < margin or candidate[0] > self.cfg.world_size - margin:
                self.goal_velocity[0] *= -1.0
            if candidate[1] < margin or candidate[1] > self.cfg.world_size - margin:
                self.goal_velocity[1] *= -1.0
            self.goal = np.clip(
                self.goal + self.goal_velocity * self.cfg.dt,
                margin,
                self.cfg.world_size - margin,
            ).astype(np.float32)
        else:
            # Circular moving goal around a sampled center.
            omega = self.cfg.goal_speed / max(self.cfg.goal_orbit_radius, 1e-6)
            self.goal_phase += omega * self.cfg.dt
            x = self.goal_center[0] + self.cfg.goal_orbit_radius * math.cos(self.goal_phase)
            y = self.goal_center[1] + self.cfg.goal_orbit_radius * math.sin(self.goal_phase)
            margin = self.cfg.goal_margin
            x = float(np.clip(x, margin, self.cfg.world_size - margin))
            y = float(np.clip(y, margin, self.cfg.world_size - margin))
            prev = self.goal.copy()
            self.goal = np.array([x, y], dtype=np.float32)
            self.goal_velocity = (self.goal - prev) / max(self.cfg.dt, 1e-6)

    def _update_obstacles(self) -> None:
        updated: list[tuple[float, float, float]] = []
        vel = self.obstacle_velocities.copy()
        margin = 0.25

        for i, (ox, oy, r) in enumerate(self.obstacles):
            v = vel[i]
            nx = ox + float(v[0] * self.cfg.dt)
            ny = oy + float(v[1] * self.cfg.dt)

            if nx < (r + margin) or nx > (self.cfg.world_size - r - margin):
                v[0] *= -1.0
                nx = ox + float(v[0] * self.cfg.dt)
            if ny < (r + margin) or ny > (self.cfg.world_size - r - margin):
                v[1] *= -1.0
                ny = oy + float(v[1] * self.cfg.dt)

            vel[i] = v
            updated.append((nx, ny, r))

        # Keep obstacles separated with a simple pairwise push-apart.
        for _ in range(2):
            for i in range(len(updated)):
                xi, yi, ri = updated[i]
                for j in range(i + 1, len(updated)):
                    xj, yj, rj = updated[j]
                    dx = xj - xi
                    dy = yj - yi
                    dist = math.hypot(dx, dy)
                    min_dist = ri + rj + 0.12
                    if dist < min_dist and dist > 1e-6:
                        overlap = min_dist - dist
                        ux = dx / dist
                        uy = dy / dist
                        xi -= 0.5 * overlap * ux
                        yi -= 0.5 * overlap * uy
                        xj += 0.5 * overlap * ux
                        yj += 0.5 * overlap * uy
                        vel[i] *= -1.0
                        vel[j] *= -1.0
                        updated[i] = (xi, yi, ri)
                        updated[j] = (xj, yj, rj)

        # Clip after interaction.
        clipped: list[tuple[float, float, float]] = []
        for i, (x, y, r) in enumerate(updated):
            x = float(np.clip(x, r + margin, self.cfg.world_size - r - margin))
            y = float(np.clip(y, r + margin, self.cfg.world_size - r - margin))
            clipped.append((x, y, r))
            # Avoid obstacle chasing the robot center forever.
            if math.hypot(x - float(self.robot_pos[0]), y - float(self.robot_pos[1])) < (r + self.cfg.robot_radius + 0.18):
                vel[i] *= -1.0

        self.obstacles = clipped
        self.obstacle_velocities = vel

    def _is_collision(self, pos: np.ndarray) -> bool:
        for ox, oy, r in self.obstacles:
            if math.hypot(float(pos[0] - ox), float(pos[1] - oy)) <= (r + self.cfg.robot_radius):
                return True
        return False

    def _is_out_of_bounds(self, pos: np.ndarray) -> bool:
        margin = self.cfg.robot_radius
        return bool(
            pos[0] < margin
            or pos[1] < margin
            or pos[0] > self.cfg.world_size - margin
            or pos[1] > self.cfg.world_size - margin
        )

    def _goal_distance(self, pos: np.ndarray) -> float:
        return float(np.linalg.norm(pos - self.goal))

    def _cast_single_ray(self, angle: float) -> float:
        direction = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32)
        dist = 0.0
        while dist < self.cfg.lidar_max_range:
            point = self.robot_pos + direction * dist
            if self._is_out_of_bounds(point) or self._is_collision(point):
                return dist
            dist += self.cfg.lidar_step
        return self.cfg.lidar_max_range

    def _lidar(self) -> np.ndarray:
        ranges = np.zeros(self.cfg.lidar_rays, dtype=np.float32)
        for i in range(self.cfg.lidar_rays):
            rel = (2.0 * math.pi * i / self.cfg.lidar_rays) - math.pi
            ray_angle = self.robot_theta + rel
            ranges[i] = self._cast_single_ray(ray_angle) / self.cfg.lidar_max_range
        return ranges

    def _near_obstacle_ratio(self) -> float:
        lidar = self._lidar()
        close = (lidar < 0.22).astype(np.float32)
        return float(close.mean())

    def _get_obs(self) -> np.ndarray:
        goal_vec = (self.goal - self.robot_pos) / max(self.cfg.world_size, 1e-6)
        obs = np.concatenate(
            [
                self.robot_pos / self.cfg.world_size,
                np.array([math.cos(self.robot_theta), math.sin(self.robot_theta)], dtype=np.float32),
                goal_vec.astype(np.float32),
                np.array(
                    [
                        self.last_linear_v / self.cfg.max_linear_speed,
                        self.last_angular_v / self.cfg.max_angular_speed,
                    ],
                    dtype=np.float32,
                ),
                self._lidar(),
            ],
            axis=0,
        )
        return obs.astype(np.float32)

    def render(self) -> dict:
        return {
            "world_size": self.cfg.world_size,
            "obstacles": self.obstacles,
            "obstacle_velocities": self.obstacle_velocities.copy(),
            "robot_pos": self.robot_pos.copy(),
            "robot_theta": self.robot_theta,
            "goal": self.goal.copy(),
            "goal_velocity": self.goal_velocity.copy(),
            "robot_radius": self.cfg.robot_radius,
            "lidar_max_range": self.cfg.lidar_max_range,
        }

    def lidar_for_visualization(self) -> tuple[np.ndarray, np.ndarray]:
        """Return lidar distances and absolute angles for plotting."""
        ranges = np.zeros(self.cfg.lidar_rays, dtype=np.float32)
        angles = np.zeros(self.cfg.lidar_rays, dtype=np.float32)
        for i in range(self.cfg.lidar_rays):
            rel = (2.0 * math.pi * i / self.cfg.lidar_rays) - math.pi
            ray_angle = self.robot_theta + rel
            angles[i] = ray_angle
            ranges[i] = self._cast_single_ray(ray_angle)
        return ranges, angles
