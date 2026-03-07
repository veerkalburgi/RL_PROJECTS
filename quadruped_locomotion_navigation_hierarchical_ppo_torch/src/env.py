from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class QuadNavEnvConfig:
    world_size: float = 10.0
    n_obstacles: int = 6
    obstacle_radius_min: float = 0.35
    obstacle_radius_max: float = 0.8
    robot_radius: float = 0.28
    goal_radius: float = 0.55
    max_steps: int = 300

    dt: float = 0.12
    max_lin_speed: float = 0.85
    max_turn_rate: float = 1.3
    gait_freq_min: float = 1.2
    gait_freq_max: float = 3.5

    min_start_goal_dist: float = 2.5
    obstacle_clearance: float = 0.3


class QuadrupedLocomotionNavEnv:
    """2D quadruped navigation with simplified gait dynamics and obstacle avoidance.

    State uses planar pose + gait oscillator phases for four legs.
    Motion quality depends on phase coordination: well-coordinated trot yields higher effective speed
    and less slip, making navigation and locomotion jointly learnable with continuous control.
    """

    def __init__(self, cfg: QuadNavEnvConfig | None = None, seed: int = 0):
        self.cfg = cfg or QuadNavEnvConfig()
        self.rng = np.random.default_rng(seed)

        self.action_dim = 7
        self.observation_dim = 20

        self.step_count = 0
        self.pos = np.zeros(2, dtype=np.float32)
        self.theta = 0.0
        self.lin_vel = 0.0
        self.ang_vel = 0.0
        self.goal = np.zeros(2, dtype=np.float32)
        self.obstacles: list[tuple[float, float, float]] = []

        self.phases = np.zeros(4, dtype=np.float32)
        self.prev_dist_goal = 0.0
        self.collision = False
        self.success = False

    def _sample_point(self, margin: float = 0.7) -> np.ndarray:
        return self.rng.uniform(margin, self.cfg.world_size - margin, size=2).astype(np.float32)

    def _is_inside_obstacle(self, p: np.ndarray, pad: float = 0.0) -> bool:
        for ox, oy, r in self.obstacles:
            if np.linalg.norm(p - np.array([ox, oy], dtype=np.float32)) <= (r + pad):
                return True
        return False

    def _sample_world(self) -> None:
        self.obstacles = []
        attempts = 0
        while len(self.obstacles) < self.cfg.n_obstacles and attempts < 3000:
            attempts += 1
            c = self._sample_point(margin=1.0)
            r = float(self.rng.uniform(self.cfg.obstacle_radius_min, self.cfg.obstacle_radius_max))

            ok = True
            for ox, oy, orad in self.obstacles:
                if np.linalg.norm(c - np.array([ox, oy], dtype=np.float32)) < (r + orad + 0.45):
                    ok = False
                    break
            if ok:
                self.obstacles.append((float(c[0]), float(c[1]), r))

        # Start / goal sampling with obstacle clearance and minimum separation.
        for _ in range(2000):
            start = self._sample_point(margin=0.8)
            goal = self._sample_point(margin=0.8)
            if np.linalg.norm(goal - start) < self.cfg.min_start_goal_dist:
                continue
            if self._is_inside_obstacle(start, pad=self.cfg.robot_radius + self.cfg.obstacle_clearance):
                continue
            if self._is_inside_obstacle(goal, pad=self.cfg.goal_radius + self.cfg.obstacle_clearance):
                continue
            self.pos = start
            self.goal = goal
            return

        self.pos = np.array([1.0, 1.0], dtype=np.float32)
        self.goal = np.array([self.cfg.world_size - 1.0, self.cfg.world_size - 1.0], dtype=np.float32)

    def _nearest_obstacle_features(self) -> tuple[np.ndarray, float]:
        if not self.obstacles:
            return np.zeros(2, dtype=np.float32), 99.0

        best_vec = None
        best_clear = 1e9
        for ox, oy, r in self.obstacles:
            delta = np.array([ox, oy], dtype=np.float32) - self.pos
            d = float(np.linalg.norm(delta))
            clear = d - (r + self.cfg.robot_radius)
            if clear < best_clear:
                best_clear = clear
                best_vec = delta

        assert best_vec is not None
        return best_vec, best_clear

    def _gait_quality(self) -> tuple[float, float]:
        # Leg order: [FL, FR, RL, RR]. Target trot relation:
        # FL and RR in phase, FR and RL in phase, left-right pairs out of phase.
        fl, fr, rl, rr = [float(x) for x in self.phases]

        diag_sync = 0.5 * ((1 + np.cos(fl - rr)) + (1 + np.cos(fr - rl)))
        lr_anti = 0.5 * ((1 - np.cos(fl - fr)) + (1 - np.cos(rl - rr)))
        gait_score = 0.5 * (diag_sync + lr_anti)
        gait_score = float(np.clip(gait_score, 0.0, 1.0))

        contacts = (np.sin(self.phases) > 0.0).astype(np.float32)
        support = float(np.clip(np.sum(contacts) / 4.0, 0.0, 1.0))
        return gait_score, support

    def _obs(self) -> np.ndarray:
        dgoal = self.goal - self.pos
        dist_goal = float(np.linalg.norm(dgoal))
        goal_dir = np.arctan2(dgoal[1], dgoal[0])
        heading_err = np.arctan2(np.sin(goal_dir - self.theta), np.cos(goal_dir - self.theta))

        nearest_vec, nearest_clear = self._nearest_obstacle_features()
        gait_score, support = self._gait_quality()

        obs = np.array(
            [
                dgoal[0] / self.cfg.world_size,
                dgoal[1] / self.cfg.world_size,
                dist_goal / self.cfg.world_size,
                heading_err / np.pi,
                self.lin_vel / max(self.cfg.max_lin_speed, 1e-6),
                self.ang_vel / max(self.cfg.max_turn_rate, 1e-6),
                gait_score,
                support,
                nearest_vec[0] / self.cfg.world_size,
                nearest_vec[1] / self.cfg.world_size,
                np.clip(nearest_clear / self.cfg.world_size, -1.0, 1.0),
                np.sin(self.phases[0]),
                np.cos(self.phases[0]),
                np.sin(self.phases[1]),
                np.cos(self.phases[1]),
                np.sin(self.phases[2]),
                np.cos(self.phases[2]),
                np.sin(self.phases[3]),
                np.cos(self.phases[3]),
                self.step_count / max(1, self.cfg.max_steps),
            ],
            dtype=np.float32,
        )
        return obs

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.step_count = 0
        self.theta = float(self.rng.uniform(-np.pi, np.pi))
        self.lin_vel = 0.0
        self.ang_vel = 0.0
        self.collision = False
        self.success = False

        base_trot = np.array([0.0, np.pi, np.pi, 0.0], dtype=np.float32)
        self.phases = base_trot + self.rng.uniform(-0.25, 0.25, size=4).astype(np.float32)

        self._sample_world()
        self.prev_dist_goal = float(np.linalg.norm(self.goal - self.pos))
        return self._obs()

    def _check_collision(self) -> bool:
        x, y = float(self.pos[0]), float(self.pos[1])
        if x <= self.cfg.robot_radius or y <= self.cfg.robot_radius:
            return True
        if x >= self.cfg.world_size - self.cfg.robot_radius:
            return True
        if y >= self.cfg.world_size - self.cfg.robot_radius:
            return True

        for ox, oy, r in self.obstacles:
            if np.linalg.norm(self.pos - np.array([ox, oy], dtype=np.float32)) <= (r + self.cfg.robot_radius):
                return True
        return False

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        a = np.asarray(action, dtype=np.float32)
        if a.shape != (self.action_dim,):
            raise ValueError(f"action shape must be ({self.action_dim},), got {a.shape}")
        a = np.clip(a, -1.0, 1.0)

        forward_cmd = float((a[0] + 1.0) * 0.5)
        turn_cmd = float(a[1])
        gait_freq_cmd = float(a[2])
        phase_delta = a[3:]

        gait_freq = 0.5 * (gait_freq_cmd + 1.0) * (self.cfg.gait_freq_max - self.cfg.gait_freq_min) + self.cfg.gait_freq_min
        self.phases += (2.0 * np.pi * gait_freq * self.cfg.dt + 0.20 * phase_delta).astype(np.float32)
        self.phases = np.mod(self.phases, 2.0 * np.pi)

        gait_score, support = self._gait_quality()

        nearest_vec, nearest_clear = self._nearest_obstacle_features()
        avoid_heading = float(np.arctan2(-nearest_vec[1], -nearest_vec[0]))
        goal_heading = float(np.arctan2(self.goal[1] - self.pos[1], self.goal[0] - self.pos[0]))

        if nearest_clear < 1.2:
            w_goal = 0.85
            w_avoid = 0.65 * float(np.clip((1.2 - nearest_clear) / 1.2, 0.0, 1.0))
            desired_heading = float(
                np.arctan2(
                    w_goal * np.sin(goal_heading) + w_avoid * np.sin(avoid_heading),
                    w_goal * np.cos(goal_heading) + w_avoid * np.cos(avoid_heading),
                )
            )
        else:
            desired_heading = goal_heading

        heading_err = float(np.arctan2(np.sin(desired_heading - self.theta), np.cos(desired_heading - self.theta)))
        turn_assist = float(np.clip(heading_err / np.pi, -1.0, 1.0))

        speed_scale = (0.3 + 0.7 * gait_score) * (0.35 + 0.65 * support)
        lin_gate = max(0.0, float(np.cos(heading_err)))
        near_goal_scale = float(np.clip(self.prev_dist_goal / 1.8, 0.2, 1.0))
        obstacle_scale = float(np.clip((nearest_clear + 0.25) / 1.2, 0.15, 1.0))

        self.lin_vel = forward_cmd * self.cfg.max_lin_speed * speed_scale * lin_gate * near_goal_scale * obstacle_scale
        self.ang_vel = float(np.clip(0.7 * turn_cmd + 0.3 * turn_assist, -1.0, 1.0)) * self.cfg.max_turn_rate

        self.theta += self.ang_vel * self.cfg.dt
        self.theta = float(np.arctan2(np.sin(self.theta), np.cos(self.theta)))

        move = np.array([np.cos(self.theta), np.sin(self.theta)], dtype=np.float32) * self.lin_vel * self.cfg.dt
        self.pos = self.pos + move

        self.step_count += 1

        dist_goal = float(np.linalg.norm(self.goal - self.pos))
        progress = self.prev_dist_goal - dist_goal
        self.prev_dist_goal = dist_goal

        reward = 0.0
        reward += 8.0 * progress
        reward += 0.45 * float(np.cos(heading_err))
        reward += 0.15 * gait_score
        reward -= 0.008

        if support < 0.30:
            reward -= 0.08

        if nearest_clear < 0.80:
            reward -= 0.45 * float(0.80 - nearest_clear)

        self.collision = self._check_collision()
        self.success = dist_goal <= self.cfg.goal_radius

        done = False
        if self.collision:
            reward -= 10.0
            done = True
        elif self.success:
            reward += 15.0
            done = True
        elif self.step_count >= self.cfg.max_steps:
            done = True
            reward -= 1.0

        info = {
            "success": bool(self.success),
            "collision": bool(self.collision),
            "distance_to_goal": dist_goal,
            "gait_score": gait_score,
            "support": support,
            "step": self.step_count,
        }
        return self._obs(), float(reward), bool(done), info

    def foot_positions(self) -> np.ndarray:
        # Body-frame nominal hip anchors: FL, FR, RL, RR.
        anchors = np.array(
            [
                [0.22, 0.14],
                [0.22, -0.14],
                [-0.22, 0.14],
                [-0.22, -0.14],
            ],
            dtype=np.float32,
        )

        stride = 0.12
        feet_body = anchors.copy()
        feet_body[:, 0] += stride * np.sin(self.phases)

        c, s = np.cos(self.theta), np.sin(self.theta)
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        feet_world = (feet_body @ rot.T) + self.pos[None, :]
        return feet_world.astype(np.float32)

    def render(self) -> dict:
        return {
            "world_size": self.cfg.world_size,
            "robot_pos": self.pos.copy(),
            "robot_theta": float(self.theta),
            "goal": self.goal.copy(),
            "obstacles": list(self.obstacles),
            "foot_positions": self.foot_positions(),
        }
