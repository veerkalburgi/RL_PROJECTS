from __future__ import annotations

import argparse
import csv
import os
from statistics import mean

from src.env import MultiRobotCoordinationEnv, MultiRobotEnvConfig
from src.mappo_agent import MAPPOAgent, MAPPOConfig
from src.sac_agent import CentralizedSAC, MARLConfig
from src.utils import ensure_dir, resolve_device


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare MAPPO vs centralized SAC on same eval seeds")
    p.add_argument("--mappo_model", type=str, required=True)
    p.add_argument("--sac_model", type=str, required=True)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--episode_seed_stride", type=int, default=1009)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])

    p.add_argument("--n_robots", type=int, default=2)
    p.add_argument("--world_size", type=float, default=10.0)
    p.add_argument("--n_obstacles", type=int, default=4)
    p.add_argument("--max_steps_per_episode", type=int, default=260)
    p.add_argument("--safety_distance", type=float, default=0.06)
    p.add_argument("--obstacle_clearance", type=float, default=0.08)
    p.add_argument("--goal_tolerance", type=float, default=0.50)
    p.add_argument("--min_start_goal_dist", type=float, default=2.2)
    p.add_argument("--n_lidar_rays", type=int, default=16)
    p.add_argument("--lidar_max_range", type=float, default=3.5)

    p.add_argument("--out_dir", type=str, default="outputs/compare")
    return p.parse_args()


def run_eval(env: MultiRobotCoordinationEnv, episodes: int, seed: int, seed_stride: int, policy_fn):
    rows = []
    for ep in range(episodes):
        obs = env.reset(seed=seed + ep * seed_stride)
        done = False
        ep_reward = 0.0
        ep_len = 0
        info = None

        while not done:
            action = policy_fn(obs)
            obs, reward, done, info = env.step(action)
            ep_reward += reward
            ep_len += 1

        rows.append(
            {
                "episode": ep,
                "reward": float(ep_reward),
                "length": int(ep_len),
                "all_reached": int(bool(info and info.get("all_reached"))),
                "collisions": int(info.get("n_collisions", 0) if info else 0),
            }
        )
    return rows


def summarize(rows: list[dict]) -> dict[str, float]:
    return {
        "avg_reward": float(mean([r["reward"] for r in rows])),
        "avg_length": float(mean([r["length"] for r in rows])),
        "all_reached_rate": float(mean([r["all_reached"] for r in rows])),
        "mean_collisions": float(mean([r["collisions"] for r in rows])),
    }


def main() -> None:
    args = parse_args()
    ensure_dir(args.out_dir)

    cfg = MultiRobotEnvConfig(
        n_robots=args.n_robots,
        world_size=args.world_size,
        n_obstacles=args.n_obstacles,
        safety_distance=args.safety_distance,
        obstacle_clearance=args.obstacle_clearance,
        goal_tolerance=args.goal_tolerance,
        min_start_goal_dist=args.min_start_goal_dist,
        n_lidar_rays=args.n_lidar_rays,
        lidar_max_range=args.lidar_max_range,
        max_steps=args.max_steps_per_episode,
    )

    device = resolve_device(args.device)
    print(f"Using device: {device}")

    env_mappo = MultiRobotCoordinationEnv(cfg, seed=args.seed)
    env_sac = MultiRobotCoordinationEnv(cfg, seed=args.seed)

    mappo = MAPPOAgent(cfg.n_robots, env_mappo.observation_dim, env_mappo.action_dim, device=device, cfg=MAPPOConfig())
    mappo.load(args.mappo_model, actor_only=True)

    sac = CentralizedSAC(cfg.n_robots, env_sac.observation_dim, env_sac.action_dim, device=device, cfg=MARLConfig())
    sac.load_actor_only(args.sac_model)

    mappo_rows = run_eval(
        env_mappo,
        episodes=args.episodes,
        seed=args.seed,
        seed_stride=args.episode_seed_stride,
        policy_fn=lambda obs: mappo.act(obs, deterministic=True)[0],
    )
    sac_rows = run_eval(
        env_sac,
        episodes=args.episodes,
        seed=args.seed,
        seed_stride=args.episode_seed_stride,
        policy_fn=lambda obs: sac.act(obs, deterministic=True, noise_std=0.0),
    )

    mappo_summary = summarize(mappo_rows)
    sac_summary = summarize(sac_rows)

    with open(os.path.join(args.out_dir, "episodes_mappo.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["episode", "reward", "length", "all_reached", "collisions"])
        w.writeheader()
        w.writerows(mappo_rows)

    with open(os.path.join(args.out_dir, "episodes_sac.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["episode", "reward", "length", "all_reached", "collisions"])
        w.writeheader()
        w.writerows(sac_rows)

    with open(os.path.join(args.out_dir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        fieldnames = ["algorithm", "avg_reward", "avg_length", "all_reached_rate", "mean_collisions"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerow({"algorithm": "mappo", **mappo_summary})
        w.writerow({"algorithm": "sac", **sac_summary})

    print("Comparison Summary")
    print(
        f"MAPPO | Reward {mappo_summary['avg_reward']:.3f} | Len {mappo_summary['avg_length']:.2f} | "
        f"AllReached {mappo_summary['all_reached_rate']:.2%} | Collisions {mappo_summary['mean_collisions']:.2f}"
    )
    print(
        f"SAC   | Reward {sac_summary['avg_reward']:.3f} | Len {sac_summary['avg_length']:.2f} | "
        f"AllReached {sac_summary['all_reached_rate']:.2%} | Collisions {sac_summary['mean_collisions']:.2f}"
    )
    print(f"Saved comparison artifacts to: {args.out_dir}")


if __name__ == "__main__":
    main()
