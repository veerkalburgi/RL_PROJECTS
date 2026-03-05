from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass
class MultiRobotEnvConfig:
    n_robots: int = 2
    world_size: float = 10.0
    n_obstacles: int = 4
    obstacle_radius_min: float = 0.35
    obstacle_radius_max: float = 0.7

    robot_radius: float = 0.20
    safety_distance: float = 0.06
    obstacle_clearance: float = 0.08

    dt: float = 0.1
    max_linear_speed: float = 0.75
    max_angular_speed: float = 1.8
    goal_tolerance: float = 0.50
    max_steps: int = 260

    min_start_goal_dist: float = 2.2
    n_lidar_rays: int = 16
    lidar_max_range: float = 3.5


class MultiRobotCoordinationEnv:
    """Safety-aware cooperative multi-robot navigation environment.

    Design goals:
    - strong obstacle avoidance
    - collision-free robot-robot interaction via runtime safety projection
    - dense reward that remains aligned with the safety objective
    """

    def __init__(self, cfg: MultiRobotEnvConfig | None = None, seed: int = 0):
        self.cfg = cfg or MultiRobotEnvConfig()
        self.rng = np.random.default_rng(seed)

        self.robot_pos = np.zeros((self.cfg.n_robots, 2), dtype=np.float32)
        self.robot_theta = np.zeros((self.cfg.n_robots,), dtype=np.float32)
        self.last_linear = np.zeros((self.cfg.n_robots,), dtype=np.float32)
        self.last_angular = np.zeros((self.cfg.n_robots,), dtype=np.float32)

        self.goals = np.zeros((self.cfg.n_robots, 2), dtype=np.float32)
        self.reached = np.zeros((self.cfg.n_robots,), dtype=np.bool_)
        self.obstacles: list[tuple[float, float, float]] = []
        self.steps = 0

        self.lidar_angles = np.linspace(-math.pi, math.pi, num=self.cfg.n_lidar_rays, endpoint=False, dtype=np.float32)
        self.observation_dim = 20 + self.cfg.n_lidar_rays
        self.action_dim = 2

    def seed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.seed(seed)

        self.steps = 0
        self.last_linear[:] = 0.0
        self.last_angular[:] = 0.0
        self.reached[:] = False

        self.obstacles = self._sample_obstacles(self.cfg.n_obstacles)
        self.robot_pos, self.goals = self._sample_start_and_goals()
        self.robot_theta = self.rng.uniform(-math.pi, math.pi, size=(self.cfg.n_robots,)).astype(np.float32)

        return self._get_obs()

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        self.steps += 1

        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != (self.cfg.n_robots, self.action_dim):
            raise ValueError(f"Expected action shape {(self.cfg.n_robots, self.action_dim)}, got {actions.shape}")
        actions = np.clip(actions, -1.0, 1.0)

        prev_dist = np.linalg.norm(self.robot_pos - self.goals, axis=1)
        prev_pos = self.robot_pos.copy()

        new_pos = self.robot_pos.copy()
        new_theta = self.robot_theta.copy()
        collision_flags = np.zeros((self.cfg.n_robots,), dtype=np.bool_)
        safety_interventions = np.zeros((self.cfg.n_robots,), dtype=np.bool_)

        movable_ids = [i for i in range(self.cfg.n_robots) if not self.reached[i]]
        update_order = self.rng.permutation(movable_ids).tolist()

        for i in range(self.cfg.n_robots):
            if self.reached[i]:
                self.last_linear[i] = 0.0
                self.last_angular[i] = 0.0

        processed = np.zeros((self.cfg.n_robots,), dtype=np.bool_)
        for i in update_order:
            lin_cmd = float((actions[i, 0] + 1.0) * 0.5)
            ang_cmd = float(actions[i, 1])

            goal_vec = self.goals[i] - self.robot_pos[i]
            goal_heading = math.atan2(float(goal_vec[1]), float(goal_vec[0]))

            avoid_vec = self._avoidance_vector(i)
            if np.linalg.norm(avoid_vec) > 1e-6:
                avoid_heading = math.atan2(float(avoid_vec[1]), float(avoid_vec[0]))
                blended = self._blend_angles(goal_heading, avoid_heading, w_goal=0.92, w_avoid=0.38)
            else:
                blended = goal_heading

            heading_err = self._wrap_angle(blended - float(self.robot_theta[i]))

            # Keep policy authority while adding a small stabilizing correction.
            ang_v = float(np.clip(0.75 * ang_cmd + 0.25 * (heading_err / math.pi), -1.0, 1.0)) * self.cfg.max_angular_speed
            lin_gate = max(0.0, math.cos(heading_err))
            near_goal_scale = float(np.clip(prev_dist[i] / 1.0, 0.20, 1.0))
            lin_v = lin_cmd * self.cfg.max_linear_speed * lin_gate * near_goal_scale

            th = float(self.robot_theta[i] + ang_v * self.cfg.dt)
            dxy = np.array([math.cos(th), math.sin(th)], dtype=np.float32) * (lin_v * self.cfg.dt)
            cand = self.robot_pos[i] + dxy

            safe_pos, was_intervened = self._project_to_safe_position(i, self.robot_pos[i], cand, new_pos, processed)
            if was_intervened:
                safety_interventions[i] = True

            new_pos[i] = safe_pos
            new_theta[i] = th
            self.last_linear[i] = float(np.linalg.norm(safe_pos - self.robot_pos[i]) / max(self.cfg.dt, 1e-6))
            self.last_angular[i] = ang_v
            processed[i] = True

        self.robot_pos = new_pos
        self.robot_theta = new_theta

        # Defensive collision check (safety projection should keep this near zero).
        for i in range(self.cfg.n_robots):
            if self._out_of_bounds(self.robot_pos[i]) or self._collides_obstacle(self.robot_pos[i]):
                collision_flags[i] = True
        for i in range(self.cfg.n_robots):
            for j in range(i + 1, self.cfg.n_robots):
                if np.linalg.norm(self.robot_pos[i] - self.robot_pos[j]) <= (2.0 * self.cfg.robot_radius):
                    collision_flags[i] = True
                    collision_flags[j] = True

        dist = np.linalg.norm(self.robot_pos - self.goals, axis=1)
        newly_reached = (dist <= self.cfg.goal_tolerance) & (~self.reached)
        self.reached = self.reached | (dist <= self.cfg.goal_tolerance)

        all_reached = bool(self.reached.all())
        timeout = self.steps >= self.cfg.max_steps
        done = all_reached or timeout

        min_robot_clear, min_obs_clear = self._all_clearances(self.robot_pos)
        progress = prev_dist - dist

        progress_reward = 4.5 * float(np.sum(np.clip(progress, -0.20, 0.55)))
        goal_bonus = 6.0 * float(np.sum(newly_reached))
        completion_bonus = 30.0 if all_reached else 0.0

        time_penalty = -0.01 * float(np.sum(~self.reached))
        intervention_penalty = -0.08 * float(np.sum(safety_interventions))

        near_robot_penalty = -0.20 * float(np.sum(np.maximum(0.0, self.cfg.safety_distance - min_robot_clear)))
        near_obstacle_penalty = -0.12 * float(np.sum(np.maximum(0.0, 0.16 - min_obs_clear)))

        hard_collision_penalty = -7.5 * float(np.sum(collision_flags))
        stagnation_penalty = -0.05 if float(np.mean(np.linalg.norm(self.robot_pos - prev_pos, axis=1))) < 1e-3 else 0.0

        reward = (
            progress_reward
            + goal_bonus
            + completion_bonus
            + time_penalty
            + intervention_penalty
            + near_robot_penalty
            + near_obstacle_penalty
            + hard_collision_penalty
            + stagnation_penalty
        )
        if timeout and not all_reached:
            reward -= 0.8

        info = {
            "all_reached": all_reached,
            "timeout": timeout,
            "n_reached": int(np.sum(self.reached)),
            "n_collisions": int(np.sum(collision_flags)),
            "n_safety_interventions": int(np.sum(safety_interventions)),
            "mean_goal_dist": float(np.mean(dist)),
            "min_robot_clearance": float(np.min(min_robot_clear) if len(min_robot_clear) else 0.0),
            "min_obstacle_clearance": float(np.min(min_obs_clear) if len(min_obs_clear) else 0.0),
            "steps": self.steps,
        }
        return self._get_obs(), float(reward), done, info

    def _sample_obstacles(self, n: int) -> list[tuple[float, float, float]]:
        obstacles: list[tuple[float, float, float]] = []
        margin = 0.8
        for _ in range(n):
            for _try in range(320):
                r = float(self.rng.uniform(self.cfg.obstacle_radius_min, self.cfg.obstacle_radius_max))
                x = float(self.rng.uniform(r + margin, self.cfg.world_size - r - margin))
                y = float(self.rng.uniform(r + margin, self.cfg.world_size - r - margin))
                ok = True
                for ox, oy, orad in obstacles:
                    if math.hypot(x - ox, y - oy) < (r + orad + 0.35):
                        ok = False
                        break
                if ok:
                    obstacles.append((x, y, r))
                    break
        return obstacles

    def _sample_start_and_goals(self) -> tuple[np.ndarray, np.ndarray]:
        starts = np.zeros((self.cfg.n_robots, 2), dtype=np.float32)
        goals = np.zeros((self.cfg.n_robots, 2), dtype=np.float32)

        min_sep = 2.0 * self.cfg.robot_radius + self.cfg.safety_distance + 0.05
        for i in range(self.cfg.n_robots):
            starts[i] = self._sample_free_point(existing=starts[:i], min_sep=min_sep)

        for i in range(self.cfg.n_robots):
            for _ in range(600):
                g = self._sample_free_point(existing=goals[:i], min_sep=min_sep)
                if np.linalg.norm(g - starts[i]) >= self.cfg.min_start_goal_dist:
                    goals[i] = g
                    break
            else:
                goals[i] = self._sample_free_point(existing=goals[:i], min_sep=min_sep)

        return starts, goals

    def _sample_free_point(self, existing: np.ndarray, min_sep: float) -> np.ndarray:
        for _ in range(700):
            p = np.array(
                [
                    self.rng.uniform(0.8, self.cfg.world_size - 0.8),
                    self.rng.uniform(0.8, self.cfg.world_size - 0.8),
                ],
                dtype=np.float32,
            )
            if self._collides_obstacle_with_margin(p, self.cfg.obstacle_clearance):
                continue
            if self._out_of_bounds(p):
                continue
            ok = True
            for e in existing:
                if np.linalg.norm(p - e) < min_sep:
                    ok = False
                    break
            if ok:
                return p
        raise RuntimeError("Failed to sample free point for multi-robot environment")

    def _blend_angles(self, a1: float, a2: float, w_goal: float, w_avoid: float) -> float:
        x = w_goal * math.cos(a1) + w_avoid * math.cos(a2)
        y = w_goal * math.sin(a1) + w_avoid * math.sin(a2)
        return math.atan2(y, x)

    def _wrap_angle(self, a: float) -> float:
        return math.atan2(math.sin(a), math.cos(a))

    def _avoidance_vector(self, i: int) -> np.ndarray:
        p = self.robot_pos[i]
        vec = np.zeros(2, dtype=np.float32)

        safe_pair = 2.0 * self.cfg.robot_radius + self.cfg.safety_distance
        for j in range(self.cfg.n_robots):
            if i == j:
                continue
            dxy = p - self.robot_pos[j]
            d = float(np.linalg.norm(dxy))
            if d < 1e-6:
                continue
            if d < safe_pair + 1.0:
                w = ((safe_pair + 1.0 - d) / max(d, 1e-6)) ** 1.5
                vec += (dxy / d) * w

        for ox, oy, r in self.obstacles:
            c = np.array([ox, oy], dtype=np.float32)
            dxy = p - c
            d = float(np.linalg.norm(dxy))
            if d < 1e-6:
                continue
            influence = r + self.cfg.robot_radius + self.cfg.obstacle_clearance + 1.1
            if d < influence:
                w = ((influence - d) / max(d, 1e-6)) ** 1.7
                vec += (dxy / d) * w

        # LiDAR-based repulsion: short rays create stronger push in opposite direction.
        lidar = self._lidar_scan(i)
        for k, d in enumerate(lidar):
            if d >= self.cfg.lidar_max_range:
                continue
            world_ang = float(self.robot_theta[i] + self.lidar_angles[k])
            ray_dir = np.array([math.cos(world_ang), math.sin(world_ang)], dtype=np.float32)
            strength = ((self.cfg.lidar_max_range - float(d)) / max(self.cfg.lidar_max_range, 1e-6)) ** 2
            vec -= ray_dir * float(1.2 * strength)

        return vec

    def _ray_cast_distance(self, origin: np.ndarray, direction: np.ndarray) -> float:
        # Intersect ray with world bounds.
        eps = 1e-8
        t_best = float(self.cfg.lidar_max_range)
        min_b = self.cfg.robot_radius
        max_b = self.cfg.world_size - self.cfg.robot_radius

        dx = float(direction[0])
        dy = float(direction[1])
        ox = float(origin[0])
        oy = float(origin[1])

        if abs(dx) > eps:
            tx1 = (min_b - ox) / dx
            tx2 = (max_b - ox) / dx
            for t in (tx1, tx2):
                if t > 0.0 and t < t_best:
                    y = oy + t * dy
                    if min_b <= y <= max_b:
                        t_best = t

        if abs(dy) > eps:
            ty1 = (min_b - oy) / dy
            ty2 = (max_b - oy) / dy
            for t in (ty1, ty2):
                if t > 0.0 and t < t_best:
                    x = ox + t * dx
                    if min_b <= x <= max_b:
                        t_best = t

        # Intersect ray with circular obstacles.
        for oxc, oyc, r in self.obstacles:
            center = np.array([oxc, oyc], dtype=np.float32)
            R = float(r + self.cfg.robot_radius)
            oc = origin - center
            b = float(np.dot(oc, direction))
            c = float(np.dot(oc, oc) - R * R)
            disc = b * b - c
            if disc < 0.0:
                continue
            sq = math.sqrt(disc)
            t1 = -b - sq
            t2 = -b + sq
            for t in (t1, t2):
                if t > 0.0 and t < t_best:
                    t_best = t

        return float(np.clip(t_best, 0.0, self.cfg.lidar_max_range))

    def _lidar_scan(self, i: int) -> np.ndarray:
        origin = self.robot_pos[i]
        scan = np.full((self.cfg.n_lidar_rays,), fill_value=self.cfg.lidar_max_range, dtype=np.float32)
        for k, rel_ang in enumerate(self.lidar_angles):
            world_ang = float(self.robot_theta[i] + rel_ang)
            direction = np.array([math.cos(world_ang), math.sin(world_ang)], dtype=np.float32)
            scan[k] = self._ray_cast_distance(origin, direction)
        return scan

    def _project_to_safe_position(
        self,
        i: int,
        start: np.ndarray,
        candidate: np.ndarray,
        new_positions: np.ndarray,
        processed: np.ndarray,
    ) -> tuple[np.ndarray, bool]:
        # Try full step first, then backtrack along segment to preserve progress while guaranteeing safety.
        for frac in (1.0, 0.8, 0.6, 0.45, 0.3, 0.2, 0.1, 0.0):
            p = start + frac * (candidate - start)
            if self._is_safe_pose_for_robot(i, p, new_positions, processed):
                return p.astype(np.float32), bool(frac < 0.999)
        return start.astype(np.float32), True

    def _is_safe_pose_for_robot(self, i: int, p: np.ndarray, new_positions: np.ndarray, processed: np.ndarray) -> bool:
        if self._out_of_bounds(p):
            return False
        if self._collides_obstacle_with_margin(p, self.cfg.obstacle_clearance):
            return False

        min_sep = 2.0 * self.cfg.robot_radius + self.cfg.safety_distance
        for j in range(self.cfg.n_robots):
            if i == j:
                continue
            other = new_positions[j] if processed[j] else self.robot_pos[j]
            if np.linalg.norm(p - other) < min_sep:
                return False
        return True

    def _collides_obstacle(self, pos: np.ndarray) -> bool:
        return self._collides_obstacle_with_margin(pos, margin=0.0)

    def _collides_obstacle_with_margin(self, pos: np.ndarray, margin: float) -> bool:
        for ox, oy, r in self.obstacles:
            if np.linalg.norm(pos - np.array([ox, oy], dtype=np.float32)) <= (r + self.cfg.robot_radius + margin):
                return True
        return False

    def _out_of_bounds(self, pos: np.ndarray) -> bool:
        m = self.cfg.robot_radius
        return bool(pos[0] < m or pos[1] < m or pos[0] > self.cfg.world_size - m or pos[1] > self.cfg.world_size - m)

    def _robot_clearances(self, positions: np.ndarray) -> np.ndarray:
        clear = np.full((self.cfg.n_robots,), fill_value=self.cfg.world_size, dtype=np.float32)
        for i in range(self.cfg.n_robots):
            for j in range(self.cfg.n_robots):
                if i == j:
                    continue
                d = np.linalg.norm(positions[i] - positions[j]) - 2.0 * self.cfg.robot_radius
                clear[i] = min(clear[i], float(d))
        return clear

    def _obstacle_clearances(self, positions: np.ndarray) -> np.ndarray:
        clear = np.full((self.cfg.n_robots,), fill_value=self.cfg.world_size, dtype=np.float32)
        for i in range(self.cfg.n_robots):
            for ox, oy, r in self.obstacles:
                d = np.linalg.norm(positions[i] - np.array([ox, oy], dtype=np.float32)) - (r + self.cfg.robot_radius)
                clear[i] = min(clear[i], float(d))
        return clear

    def _all_clearances(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self._robot_clearances(positions), self._obstacle_clearances(positions)

    def _nearest_robot_features(self, i: int) -> tuple[float, float, float]:
        p = self.robot_pos[i]
        best = 1e9
        dx = 0.0
        dy = 0.0
        clear = self.cfg.world_size

        for j in range(self.cfg.n_robots):
            if i == j:
                continue
            dxy = self.robot_pos[j] - p
            d = float(np.linalg.norm(dxy))
            if d < best:
                best = d
                dx = float(dxy[0] / self.cfg.world_size)
                dy = float(dxy[1] / self.cfg.world_size)
                clear = d - 2.0 * self.cfg.robot_radius

        clear_norm = float(np.clip(clear / self.cfg.world_size, -1.0, 1.0))
        return dx, dy, clear_norm

    def _nearest_obstacle_features(self, i: int) -> tuple[float, float, float]:
        p = self.robot_pos[i]
        best = 1e9
        dx = 0.0
        dy = 0.0
        clear = self.cfg.world_size

        for ox, oy, r in self.obstacles:
            dxy = np.array([ox, oy], dtype=np.float32) - p
            center_d = float(np.linalg.norm(dxy))
            c = center_d - (r + self.cfg.robot_radius)
            if c < best:
                best = c
                dx = float(dxy[0] / self.cfg.world_size)
                dy = float(dxy[1] / self.cfg.world_size)
                clear = c

        clear_norm = float(np.clip(clear / self.cfg.world_size, -1.0, 1.0))
        return dx, dy, clear_norm

    def _get_obs(self) -> np.ndarray:
        obs = np.zeros((self.cfg.n_robots, self.observation_dim), dtype=np.float32)
        robot_clear = self._robot_clearances(self.robot_pos)
        obs_clear = self._obstacle_clearances(self.robot_pos)

        for i in range(self.cfg.n_robots):
            p = self.robot_pos[i]
            th = float(self.robot_theta[i])

            goal_rel = (self.goals[i] - p) / max(self.cfg.world_size, 1e-6)
            goal_dist = float(np.linalg.norm(self.goals[i] - p))
            goal_heading = math.atan2(float(self.goals[i, 1] - p[1]), float(self.goals[i, 0] - p[0]))
            heading_err = self._wrap_angle(goal_heading - th)

            nr_dx, nr_dy, nr_clear = self._nearest_robot_features(i)
            no_dx, no_dy, no_clear = self._nearest_obstacle_features(i)
            lidar_scan = self._lidar_scan(i)
            lidar_norm = np.clip(lidar_scan / max(self.cfg.lidar_max_range, 1e-6), 0.0, 1.0).astype(np.float32)

            core = np.array(
                [
                    p[0] / self.cfg.world_size,
                    p[1] / self.cfg.world_size,
                    math.cos(th),
                    math.sin(th),
                    self.last_linear[i] / max(self.cfg.max_linear_speed, 1e-6),
                    self.last_angular[i] / max(self.cfg.max_angular_speed, 1e-6),
                    goal_rel[0],
                    goal_rel[1],
                    goal_dist / self.cfg.world_size,
                    heading_err / math.pi,
                    nr_dx,
                    nr_dy,
                    nr_clear,
                    no_dx,
                    no_dy,
                    no_clear,
                    float(np.clip(robot_clear[i] / self.cfg.world_size, -1.0, 1.0)),
                    float(np.clip(obs_clear[i] / self.cfg.world_size, -1.0, 1.0)),
                    float(self.reached[i]),
                    self.steps / max(1, self.cfg.max_steps),
                ],
                dtype=np.float32,
            )
            obs[i] = np.concatenate([core, lidar_norm], axis=0)

        return obs

    def render(self) -> dict:
        lidar = np.stack([self._lidar_scan(i) for i in range(self.cfg.n_robots)], axis=0)
        return {
            "world_size": self.cfg.world_size,
            "obstacles": list(self.obstacles),
            "robot_pos": self.robot_pos.copy(),
            "robot_theta": self.robot_theta.copy(),
            "goals": self.goals.copy(),
            "reached": self.reached.copy(),
            "robot_radius": self.cfg.robot_radius,
            "safety_distance": self.cfg.safety_distance,
            "lidar_ranges": lidar,
            "lidar_angles": self.lidar_angles.copy(),
            "steps": self.steps,
        }
