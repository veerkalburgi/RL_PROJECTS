from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np


@dataclass
class RRTStarConfig:
    max_iters: int = 700
    step_size: float = 0.45
    search_radius: float = 1.2
    goal_sample_rate: float = 0.2
    goal_tolerance: float = 0.35
    clearance: float = 0.06


@dataclass
class Node:
    point: np.ndarray
    parent: int
    cost: float


class RRTStarPlanner:
    def __init__(self, world_size: float, robot_radius: float, cfg: RRTStarConfig | None = None, seed: int = 0):
        self.world_size = world_size
        self.robot_radius = robot_radius
        self.cfg = cfg or RRTStarConfig()
        self.rng = np.random.default_rng(seed)

    def seed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def plan(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        obstacles: list[tuple[float, float, float]],
    ) -> tuple[list[np.ndarray], dict]:
        start_t = time.perf_counter()
        nodes: list[Node] = [Node(point=start.astype(np.float32), parent=-1, cost=0.0)]

        goal_idx = -1
        for _ in range(self.cfg.max_iters):
            sample = self._sample(goal)
            nearest_idx = self._nearest(nodes, sample)
            new_point = self._steer(nodes[nearest_idx].point, sample, self.cfg.step_size)

            if not self._point_valid(new_point, obstacles):
                continue
            if not self._segment_collision_free(nodes[nearest_idx].point, new_point, obstacles):
                continue

            near_idxs = self._near(nodes, new_point)
            parent_idx, best_cost = self._choose_parent(nodes, near_idxs, nearest_idx, new_point, obstacles)
            nodes.append(Node(point=new_point, parent=parent_idx, cost=best_cost))
            new_idx = len(nodes) - 1

            self._rewire(nodes, near_idxs, new_idx, obstacles)

            if np.linalg.norm(new_point - goal) <= self.cfg.goal_tolerance:
                if self._segment_collision_free(new_point, goal, obstacles):
                    goal_cost = nodes[new_idx].cost + float(np.linalg.norm(goal - new_point))
                    nodes.append(Node(point=goal.astype(np.float32), parent=new_idx, cost=goal_cost))
                    goal_idx = len(nodes) - 1
                    break

        if goal_idx < 0:
            # Connect best node near goal if possible.
            candidate_idxs = np.argsort([np.linalg.norm(n.point - goal) for n in nodes])[:20]
            for idx in candidate_idxs:
                if self._segment_collision_free(nodes[idx].point, goal, obstacles):
                    goal_cost = nodes[idx].cost + float(np.linalg.norm(goal - nodes[idx].point))
                    nodes.append(Node(point=goal.astype(np.float32), parent=int(idx), cost=goal_cost))
                    goal_idx = len(nodes) - 1
                    break

        plan_time = time.perf_counter() - start_t
        if goal_idx < 0:
            return [], {"plan_time": plan_time, "nodes": len(nodes), "status": "failed"}

        path = self._extract_path(nodes, goal_idx)
        return path, {"plan_time": plan_time, "nodes": len(nodes), "status": "success"}

    def _sample(self, goal: np.ndarray) -> np.ndarray:
        if self.rng.random() < self.cfg.goal_sample_rate:
            return goal.astype(np.float32)
        return np.array(
            [
                float(self.rng.uniform(0.0, self.world_size)),
                float(self.rng.uniform(0.0, self.world_size)),
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _steer(from_point: np.ndarray, to_point: np.ndarray, step_size: float) -> np.ndarray:
        direction = to_point - from_point
        dist = float(np.linalg.norm(direction))
        if dist <= step_size:
            return to_point.astype(np.float32)
        return (from_point + direction / max(dist, 1e-9) * step_size).astype(np.float32)

    @staticmethod
    def _nearest(nodes: list[Node], point: np.ndarray) -> int:
        dists = [np.linalg.norm(n.point - point) for n in nodes]
        return int(np.argmin(dists))

    def _near(self, nodes: list[Node], point: np.ndarray) -> list[int]:
        if len(nodes) <= 2:
            return list(range(len(nodes)))
        radius = min(
            self.cfg.search_radius,
            self.cfg.search_radius * math.sqrt(math.log(len(nodes) + 1) / (len(nodes) + 1)),
        )
        radius = max(radius, self.cfg.step_size * 1.5)
        near_idxs = [i for i, n in enumerate(nodes) if np.linalg.norm(n.point - point) <= radius]
        return near_idxs

    def _choose_parent(
        self,
        nodes: list[Node],
        near_idxs: list[int],
        nearest_idx: int,
        new_point: np.ndarray,
        obstacles: list[tuple[float, float, float]],
    ) -> tuple[int, float]:
        best_parent = nearest_idx
        best_cost = nodes[nearest_idx].cost + float(np.linalg.norm(nodes[nearest_idx].point - new_point))

        for idx in near_idxs:
            if not self._segment_collision_free(nodes[idx].point, new_point, obstacles):
                continue
            cost = nodes[idx].cost + float(np.linalg.norm(nodes[idx].point - new_point))
            if cost < best_cost:
                best_cost = cost
                best_parent = idx

        return best_parent, best_cost

    def _rewire(
        self,
        nodes: list[Node],
        near_idxs: list[int],
        new_idx: int,
        obstacles: list[tuple[float, float, float]],
    ) -> None:
        for idx in near_idxs:
            if idx == new_idx:
                continue
            if not self._segment_collision_free(nodes[new_idx].point, nodes[idx].point, obstacles):
                continue
            new_cost = nodes[new_idx].cost + float(np.linalg.norm(nodes[new_idx].point - nodes[idx].point))
            if new_cost < nodes[idx].cost:
                nodes[idx].parent = new_idx
                nodes[idx].cost = new_cost

    def _extract_path(self, nodes: list[Node], goal_idx: int) -> list[np.ndarray]:
        path = []
        idx = goal_idx
        while idx >= 0:
            path.append(nodes[idx].point.copy())
            idx = nodes[idx].parent
        path.reverse()
        return path

    def _point_valid(self, point: np.ndarray, obstacles: list[tuple[float, float, float]]) -> bool:
        if point[0] < 0.0 or point[1] < 0.0 or point[0] > self.world_size or point[1] > self.world_size:
            return False
        inflation = self.robot_radius + self.cfg.clearance
        for ox, oy, r in obstacles:
            if np.linalg.norm(point - np.array([ox, oy], dtype=np.float32)) <= (r + inflation):
                return False
        return True

    def _segment_collision_free(
        self,
        a: np.ndarray,
        b: np.ndarray,
        obstacles: list[tuple[float, float, float]],
    ) -> bool:
        seg_len = float(np.linalg.norm(b - a))
        n_samples = max(2, int(seg_len / 0.06))
        for i in range(n_samples + 1):
            t = i / n_samples
            p = a * (1.0 - t) + b * t
            if not self._point_valid(p, obstacles):
                return False
        return True


def find_lookahead_target(path: list[np.ndarray], robot_pos: np.ndarray, lookahead: float = 0.55) -> np.ndarray:
    if len(path) == 0:
        return robot_pos
    if len(path) == 1:
        return path[0]

    for i in range(len(path) - 1):
        a = path[i]
        b = path[i + 1]
        seg = b - a
        seg_len = float(np.linalg.norm(seg))
        if seg_len < 1e-8:
            continue
        to_robot = robot_pos - a
        t = float(np.dot(to_robot, seg) / (seg_len * seg_len))
        t = float(np.clip(t, 0.0, 1.0))
        proj = a + t * seg
        d = float(np.linalg.norm(proj - robot_pos))
        if d <= lookahead:
            remaining = lookahead - d
            if t < 1.0:
                return a + min(1.0, t + remaining / seg_len) * seg
    return path[-1]


def waypoint_to_action(
    robot_pos: np.ndarray,
    robot_theta: float,
    waypoint: np.ndarray,
    max_linear_speed: float,
    max_angular_speed: float,
) -> np.ndarray:
    vec = waypoint - robot_pos
    dist = float(np.linalg.norm(vec))
    if dist < 1e-6:
        return np.zeros(2, dtype=np.float32)

    target_heading = math.atan2(float(vec[1]), float(vec[0]))
    heading_error = math.atan2(math.sin(target_heading - robot_theta), math.cos(target_heading - robot_theta))

    ang_cmd = np.clip(heading_error / max(max_angular_speed, 1e-6), -1.0, 1.0)
    heading_alignment = max(0.0, math.cos(heading_error))
    lin_speed = min(max_linear_speed, dist) * heading_alignment
    lin_cmd = np.clip(lin_speed / max(max_linear_speed, 1e-6), -1.0, 1.0)

    return np.array([lin_cmd, ang_cmd], dtype=np.float32)
