from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from pathlib import Path
from statistics import mean
import time

import numpy as np
import torch

from src.env import EnvConfig, PathPlanningEnv
from src.rrt_star import RRTStarConfig, RRTStarPlanner, find_lookahead_target, waypoint_to_action
from src.sac_agent import SACAgent, SACConfig
from src.utils import ensure_dir, resolve_device


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare SAC policy against RRT* baseline")
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])

    p.add_argument("--model_path", type=str, default="", help="SAC model path. If empty, only RRT* runs")

    p.add_argument("--world_size", type=float, default=10.0)
    p.add_argument("--n_obstacles", type=int, default=8)
    p.add_argument("--max_steps_per_episode", type=int, default=300)
    p.add_argument("--dynamic_obstacles", action="store_true", default=True)
    p.add_argument("--no_dynamic_obstacles", action="store_false", dest="dynamic_obstacles")
    p.add_argument("--moving_goal", action="store_true", default=True)
    p.add_argument("--no_moving_goal", action="store_false", dest="moving_goal")
    p.add_argument("--obstacle_speed_min", type=float, default=0.04)
    p.add_argument("--obstacle_speed_max", type=float, default=0.18)
    p.add_argument("--goal_speed", type=float, default=0.10)
    p.add_argument("--goal_motion", type=str, default="circle", choices=["circle", "line"])
    p.add_argument("--goal_orbit_radius", type=float, default=1.4)

    p.add_argument("--rrt_max_iters", type=int, default=700)
    p.add_argument("--rrt_step_size", type=float, default=0.45)
    p.add_argument("--rrt_search_radius", type=float, default=1.2)
    p.add_argument("--rrt_goal_sample_rate", type=float, default=0.2)
    p.add_argument("--rrt_clearance", type=float, default=0.06)
    p.add_argument("--rrt_lookahead", type=float, default=0.55)
    p.add_argument("--rrt_replan_every", type=int, default=1)

    p.add_argument("--output_dir", type=str, default="outputs/baseline_compare")
    return p.parse_args()


def run_episode_sac(agent: SACAgent, env: PathPlanningEnv) -> dict[str, float]:
    obs = env.reset()
    done = False
    ep_reward = 0.0
    steps = 0
    info = {"success": False, "collision": False, "distance_to_goal": 0.0}
    t0 = time.perf_counter()

    while not done:
        action = agent.act(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
        ep_reward += float(reward)
        steps += 1

    dt = time.perf_counter() - t0
    return {
        "reward": ep_reward,
        "steps": steps,
        "success": float(info.get("success", False)),
        "collision": float(info.get("collision", False)),
        "distance_to_goal": float(info.get("distance_to_goal", 0.0)),
        "episode_time_s": dt,
        "planner_time_s": 0.0,
        "planner_success_ratio": 0.0,
    }


def run_episode_rrt(
    env: PathPlanningEnv,
    planner: RRTStarPlanner,
    lookahead: float,
    replan_every: int,
) -> dict[str, float]:
    _ = env.reset()
    done = False
    ep_reward = 0.0
    steps = 0
    info = {"success": False, "collision": False, "distance_to_goal": 0.0}
    t0 = time.perf_counter()

    path: list[np.ndarray] = []
    plan_time_total = 0.0
    successful_plans = 0
    n_plans = 0

    while not done:
        if steps % replan_every == 0 or len(path) < 2:
            state = env.render()
            n_plans += 1
            path, pinfo = planner.plan(
                start=state["robot_pos"],
                goal=state["goal"],
                obstacles=state["obstacles"],
            )
            plan_time_total += float(pinfo["plan_time"])
            if pinfo["status"] == "success":
                successful_plans += 1

        if len(path) >= 2:
            waypoint = find_lookahead_target(path, env.robot_pos, lookahead=lookahead)
        else:
            waypoint = env.goal.copy()

        action = waypoint_to_action(
            robot_pos=env.robot_pos,
            robot_theta=env.robot_theta,
            waypoint=waypoint,
            max_linear_speed=env.cfg.max_linear_speed,
            max_angular_speed=env.cfg.max_angular_speed,
        )

        _, reward, done, info = env.step(action)
        ep_reward += float(reward)
        steps += 1

    dt = time.perf_counter() - t0
    planner_success_ratio = (successful_plans / n_plans) if n_plans > 0 else 0.0

    return {
        "reward": ep_reward,
        "steps": steps,
        "success": float(info.get("success", False)),
        "collision": float(info.get("collision", False)),
        "distance_to_goal": float(info.get("distance_to_goal", 0.0)),
        "episode_time_s": dt,
        "planner_time_s": plan_time_total,
        "planner_success_ratio": planner_success_ratio,
    }


def summarize(metrics: list[dict[str, float]], name: str) -> dict[str, float | str]:
    return {
        "method": name,
        "episodes": len(metrics),
        "avg_reward": mean([m["reward"] for m in metrics]),
        "avg_steps": mean([m["steps"] for m in metrics]),
        "success_rate": mean([m["success"] for m in metrics]),
        "collision_rate": mean([m["collision"] for m in metrics]),
        "avg_distance_to_goal": mean([m["distance_to_goal"] for m in metrics]),
        "avg_episode_time_s": mean([m["episode_time_s"] for m in metrics]),
        "avg_planner_time_s": mean([m["planner_time_s"] for m in metrics]),
        "avg_planner_success_ratio": mean([m["planner_success_ratio"] for m in metrics]),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    ensure_dir(str(out_dir))

    env_cfg = EnvConfig(
        world_size=args.world_size,
        n_obstacles=args.n_obstacles,
        dynamic_obstacles=args.dynamic_obstacles,
        moving_goal=args.moving_goal,
        obstacle_speed_min=args.obstacle_speed_min,
        obstacle_speed_max=args.obstacle_speed_max,
        goal_speed=args.goal_speed,
        goal_motion=args.goal_motion,
        goal_orbit_radius=args.goal_orbit_radius,
        max_steps=args.max_steps_per_episode,
    )

    planner_cfg = RRTStarConfig(
        max_iters=args.rrt_max_iters,
        step_size=args.rrt_step_size,
        search_radius=args.rrt_search_radius,
        goal_sample_rate=args.rrt_goal_sample_rate,
        goal_tolerance=env_cfg.goal_tolerance,
        clearance=args.rrt_clearance,
    )

    rrt_metrics: list[dict[str, float]] = []
    sac_metrics: list[dict[str, float]] = []

    # Optional SAC setup.
    sac_agent = None
    if args.model_path:
        device = resolve_device(args.device)
        print(f"Using device for SAC: {device}")
        sac_env_for_dims = PathPlanningEnv(env_cfg, seed=args.seed)
        sac_agent = SACAgent(sac_env_for_dims.observation_dim, sac_env_for_dims.action_dim, device=device, cfg=SACConfig())
        sac_agent.load(args.model_path)

    for ep in range(args.episodes):
        ep_seed = args.seed + ep

        # RRT* episode
        env_rrt = PathPlanningEnv(env_cfg, seed=ep_seed)
        planner = RRTStarPlanner(
            world_size=env_cfg.world_size,
            robot_radius=env_cfg.robot_radius,
            cfg=planner_cfg,
            seed=ep_seed,
        )
        rrt_out = run_episode_rrt(env_rrt, planner, lookahead=args.rrt_lookahead, replan_every=args.rrt_replan_every)
        rrt_metrics.append(rrt_out)

        # SAC episode on same seed.
        if sac_agent is not None:
            env_sac = PathPlanningEnv(env_cfg, seed=ep_seed)
            sac_out = run_episode_sac(sac_agent, env_sac)
            sac_metrics.append(sac_out)

        if (ep + 1) % 5 == 0 or ep == args.episodes - 1:
            print(f"Episode {ep + 1}/{args.episodes} complete")

    summary_rows = [summarize(rrt_metrics, "RRT*")]
    if sac_metrics:
        summary_rows.append(summarize(sac_metrics, "SAC"))

    # Print summary.
    print("\nComparison Summary")
    for row in summary_rows:
        print(
            f"{row['method']:>5} | "
            f"Success {row['success_rate']:.2%} | "
            f"Collision {row['collision_rate']:.2%} | "
            f"AvgReward {row['avg_reward']:.2f} | "
            f"AvgSteps {row['avg_steps']:.1f}"
        )

    write_csv(out_dir / "summary.csv", summary_rows)

    # Write per-episode files.
    for method_name, metrics in [("rrt_star", rrt_metrics), ("sac", sac_metrics)]:
        if not metrics:
            continue
        rows = []
        for i, m in enumerate(metrics):
            row = {"episode": i, **m}
            rows.append(row)
        write_csv(out_dir / f"episodes_{method_name}.csv", rows)

    # Persist config for reproducibility.
    with open(out_dir / "run_config.txt", "w", encoding="utf-8") as f:
        f.write("Environment config\n")
        f.write(str(asdict(env_cfg)) + "\n\n")
        f.write("RRT* config\n")
        f.write(str(asdict(planner_cfg)) + "\n")

    print(f"\nSaved reports to: {out_dir}")


if __name__ == "__main__":
    main()
