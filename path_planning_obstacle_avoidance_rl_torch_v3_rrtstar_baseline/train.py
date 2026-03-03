from __future__ import annotations

import argparse
import os
from statistics import mean

import numpy as np
import torch

from src.env import EnvConfig, PathPlanningEnv
from src.replay_buffer import ReplayBuffer
from src.sac_agent import SACAgent, SACConfig
from src.utils import CSVLogger, ensure_dir, resolve_device, set_seed


def evaluate(
    agent: SACAgent,
    env: PathPlanningEnv,
    episodes: int = 10,
    base_seed: int = 0,
    seed_stride: int = 1009,
) -> dict[str, float]:
    rewards = []
    lengths = []
    success = 0
    collisions = 0

    for ep in range(episodes):
        ep_seed = base_seed + ep * seed_stride
        obs = env.reset(seed=ep_seed)
        done = False
        ep_reward = 0.0
        ep_steps = 0
        final_info = None

        while not done:
            action = agent.act(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            ep_reward += reward
            ep_steps += 1 # ep_step
            final_info = info

        rewards.append(ep_reward)
        lengths.append(ep_steps)
        if final_info and final_info.get("success"):
            success += 1
        if final_info and final_info.get("collision"):
            collisions += 1

    return {
        "eval_reward": float(mean(rewards)),
        "eval_length": float(mean(lengths)),
        "eval_success_rate": float(success / episodes),
        "eval_collision_rate": float(collisions / episodes),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SAC for path planning + obstacle avoidance")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--total_steps", type=int, default=200000)
    parser.add_argument("--random_steps", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--buffer_capacity", type=int, default=300000)
    parser.add_argument("--updates_per_step", type=int, default=1)
    parser.add_argument("--eval_interval", type=int, default=5000)
    parser.add_argument("--eval_episodes", type=int, default=10)
    parser.add_argument("--eval_seed_stride", type=int, default=1009)
    parser.add_argument("--save_dir", type=str, default="outputs")

    parser.add_argument("--world_size", type=float, default=10.0)
    parser.add_argument("--n_obstacles", type=int, default=8)
    parser.add_argument("--max_steps_per_episode", type=int, default=300)
    parser.add_argument("--dynamic_obstacles", action="store_true", default=True)
    parser.add_argument("--no_dynamic_obstacles", action="store_false", dest="dynamic_obstacles")
    parser.add_argument("--moving_goal", action="store_true", default=True)
    parser.add_argument("--no_moving_goal", action="store_false", dest="moving_goal")
    parser.add_argument("--obstacle_speed_min", type=float, default=0.04)
    parser.add_argument("--obstacle_speed_max", type=float, default=0.18)
    parser.add_argument("--goal_speed", type=float, default=0.10)
    parser.add_argument("--goal_motion", type=str, default="circle", choices=["circle", "line"])
    parser.add_argument("--goal_orbit_radius", type=float, default=1.4)

    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--actor_lr", type=float, default=3e-4)
    parser.add_argument("--critic_lr", type=float, default=3e-4)
    parser.add_argument("--alpha_lr", type=float, default=3e-4)
    parser.add_argument("--hidden_dim", type=int, default=256)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    save_dir = os.path.join(args.save_dir, "path_planning_sac")
    ensure_dir(save_dir)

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
    env = PathPlanningEnv(env_cfg, seed=args.seed)
    eval_env = PathPlanningEnv(env_cfg, seed=args.seed + 1000)

    device = resolve_device(args.device)
    print(f"Using device: {device}")
    agent_cfg = SACConfig(
        gamma=args.gamma,
        tau=args.tau,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        alpha_lr=args.alpha_lr,
        hidden_dim=args.hidden_dim,
    )
    agent = SACAgent(env.observation_dim, env.action_dim, device=device, cfg=agent_cfg)

    replay = ReplayBuffer(env.observation_dim, env.action_dim, args.buffer_capacity, device=device)

    logger = CSVLogger(
        os.path.join(save_dir, "metrics.csv"),
        [
            "step",
            "episode",
            "episode_reward",
            "episode_length",
            "success",
            "collision",
            "distance_to_goal",
            "critic_loss",
            "actor_loss",
            "alpha",
            "eval_reward",
            "eval_success_rate",
            "eval_collision_rate",
        ],
    )

    obs = env.reset()
    episode_reward = 0.0
    episode_len = 0
    episode_idx = 0
    running_losses = []
    best_eval_success = -1.0

    for step in range(1, args.total_steps + 1):
        if step <= args.random_steps:
            action = np.random.uniform(-1.0, 1.0, size=(env.action_dim,)).astype(np.float32)
        else:
            action = agent.act(obs, deterministic=False)

        next_obs, reward, done, info = env.step(action)
        replay.add(obs, action, reward, next_obs, done)

        obs = next_obs
        episode_reward += reward
        episode_len += 1

        if replay.size >= args.batch_size and step > args.random_steps:
            for _ in range(args.updates_per_step):
                batch = replay.sample(args.batch_size)
                losses = agent.update(batch)
                running_losses.append(losses)

        if done:
            avg_critic = float(np.mean([x["critic_loss"] for x in running_losses[-100:]])) if running_losses else 0.0
            avg_actor = float(np.mean([x["actor_loss"] for x in running_losses[-100:]])) if running_losses else 0.0
            avg_alpha = float(np.mean([x["alpha"] for x in running_losses[-100:]])) if running_losses else 0.0

            logger.log(
                {
                    "step": step,
                    "episode": episode_idx,
                    "episode_reward": episode_reward,
                    "episode_length": episode_len,
                    "success": int(info.get("success", False)),
                    "collision": int(info.get("collision", False)),
                    "distance_to_goal": info.get("distance_to_goal", 0.0),
                    "critic_loss": avg_critic,
                    "actor_loss": avg_actor,
                    "alpha": avg_alpha,
                    "eval_reward": "",
                    "eval_success_rate": "",
                    "eval_collision_rate": "",
                }
            )

            obs = env.reset()
            episode_reward = 0.0
            episode_len = 0
            episode_idx += 1

        if step % args.eval_interval == 0:
            eval_stats = evaluate(
                agent,
                eval_env,
                episodes=args.eval_episodes,
                base_seed=args.seed + step,
                seed_stride=args.eval_seed_stride,
            )

            avg_critic = float(np.mean([x["critic_loss"] for x in running_losses[-100:]])) if running_losses else 0.0
            avg_actor = float(np.mean([x["actor_loss"] for x in running_losses[-100:]])) if running_losses else 0.0
            avg_alpha = float(np.mean([x["alpha"] for x in running_losses[-100:]])) if running_losses else 0.0

            logger.log(
                {
                    "step": step,
                    "episode": episode_idx,
                    "episode_reward": "",
                    "episode_length": "",
                    "success": "",
                    "collision": "",
                    "distance_to_goal": "",
                    "critic_loss": avg_critic,
                    "actor_loss": avg_actor,
                    "alpha": avg_alpha,
                    "eval_reward": eval_stats["eval_reward"],
                    "eval_success_rate": eval_stats["eval_success_rate"],
                    "eval_collision_rate": eval_stats["eval_collision_rate"],
                }
            )

            print(
                f"Step {step:7d} | "
                f"EvalReward {eval_stats['eval_reward']:.2f} | "
                f"Success {eval_stats['eval_success_rate']:.2%} | "
                f"Collision {eval_stats['eval_collision_rate']:.2%}"
            )

            if eval_stats["eval_success_rate"] > best_eval_success:
                best_eval_success = eval_stats["eval_success_rate"]
                agent.save(os.path.join(save_dir, "best_model.pt"))

    agent.save(os.path.join(save_dir, "final_model.pt"))
    logger.close()
    print(f"Training complete. Models and logs written to: {save_dir}")


if __name__ == "__main__":
    main()
