from __future__ import annotations

import argparse
from statistics import mean

from src.env import MultiRobotCoordinationEnv, MultiRobotEnvConfig
from src.mappo_agent import MAPPOAgent, MAPPOConfig
from src.sac_agent import CentralizedSAC, MARLConfig
from src.utils import resolve_device


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate MAPPO or centralized SAC")
    p.add_argument("--algo", type=str, required=True, choices=["mappo", "sac"])
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--episodes", type=int, default=30)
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

    return p.parse_args()


def main() -> None:
    args = parse_args()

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

    env = MultiRobotCoordinationEnv(cfg, seed=args.seed)
    device = resolve_device(args.device)
    print(f"Using device: {device}")

    if args.algo == "mappo":
        agent = MAPPOAgent(cfg.n_robots, env.observation_dim, env.action_dim, device=device, cfg=MAPPOConfig())
        agent.load(args.model_path, actor_only=True)

        def policy(obs):
            action, _, _ = agent.act(obs, deterministic=True)
            return action

    else:
        agent = CentralizedSAC(cfg.n_robots, env.observation_dim, env.action_dim, device=device, cfg=MARLConfig())
        agent.load_actor_only(args.model_path)

        def policy(obs):
            return agent.act(obs, deterministic=True, noise_std=0.0)

    rewards = []
    lengths = []
    all_reached = 0
    collisions = 0

    for ep in range(args.episodes):
        obs = env.reset(seed=args.seed + ep * args.episode_seed_stride)
        done = False
        ep_reward = 0.0
        ep_len = 0
        info = None

        while not done:
            action = policy(obs)
            obs, reward, done, info = env.step(action)
            ep_reward += reward
            ep_len += 1

        rewards.append(ep_reward)
        lengths.append(ep_len)
        all_reached += int(bool(info and info.get("all_reached")))
        collisions += int(info.get("n_collisions", 0) if info else 0)

    print("Evaluation Summary")
    print(f"Algorithm            : {args.algo}")
    print(f"Episodes             : {args.episodes}")
    print(f"Average Reward       : {mean(rewards):.3f}")
    print(f"Average Length       : {mean(lengths):.2f}")
    print(f"All-Reached Rate     : {all_reached / args.episodes:.2%}")
    print(f"Mean Collisions/Ep   : {collisions / args.episodes:.2f}")


if __name__ == "__main__":
    main()
