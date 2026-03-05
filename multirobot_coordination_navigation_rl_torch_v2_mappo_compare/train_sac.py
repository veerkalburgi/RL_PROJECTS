from __future__ import annotations

import argparse
import os
from statistics import mean

import numpy as np

from src.env import MultiRobotCoordinationEnv, MultiRobotEnvConfig
from src.replay_buffer import JointReplayBuffer
from src.sac_agent import CentralizedSAC, MARLConfig
from src.utils import CSVLogger, ensure_dir, resolve_device, set_seed


def evaluate(agent: CentralizedSAC, env: MultiRobotCoordinationEnv, episodes: int, base_seed: int, seed_stride: int) -> dict[str, float]:
    rewards = []
    lengths = []
    all_reached_count = 0
    collisions = 0

    for ep in range(episodes):
        obs = env.reset(seed=base_seed + ep * seed_stride)
        done = False
        ep_reward = 0.0
        ep_steps = 0
        info = None

        while not done:
            action = agent.act(obs, deterministic=True, noise_std=0.0)
            obs, reward, done, info = env.step(action)
            ep_reward += reward
            ep_steps += 1

        rewards.append(ep_reward)
        lengths.append(ep_steps)
        all_reached_count += int(bool(info and info.get("all_reached")))
        collisions += int(info.get("n_collisions", 0) if info else 0)

    return {
        "eval_reward": float(mean(rewards)),
        "eval_length": float(mean(lengths)),
        "eval_all_reached_rate": float(all_reached_count / episodes),
        "eval_mean_collisions": float(collisions / episodes),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train centralized SAC baseline for multi-robot coordination")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])

    p.add_argument("--n_robots", type=int, default=2)
    p.add_argument("--world_size", type=float, default=8.5)
    p.add_argument("--n_obstacles", type=int, default=1)
    p.add_argument("--max_steps_per_episode", type=int, default=220)
    p.add_argument("--safety_distance", type=float, default=0.05)
    p.add_argument("--obstacle_clearance", type=float, default=0.06)
    p.add_argument("--goal_tolerance", type=float, default=0.80)
    p.add_argument("--min_start_goal_dist", type=float, default=1.0)
    p.add_argument("--n_lidar_rays", type=int, default=16)
    p.add_argument("--lidar_max_range", type=float, default=3.5)
    p.add_argument("--use_curriculum", action="store_true", default=True)
    p.add_argument("--no_curriculum", action="store_false", dest="use_curriculum")
    p.add_argument("--curriculum_steps", type=int, default=180000)
    p.add_argument("--min_obstacles", type=int, default=0)
    p.add_argument("--start_goal_tolerance", type=float, default=1.10)
    p.add_argument("--start_min_start_goal_dist", type=float, default=0.6)

    p.add_argument("--total_steps", type=int, default=450000)
    p.add_argument("--random_steps", type=int, default=8000)
    p.add_argument("--batch_size", type=int, default=384)
    p.add_argument("--buffer_capacity", type=int, default=900000)
    p.add_argument("--updates_per_step", type=int, default=1)

    p.add_argument("--eval_interval", type=int, default=5000)
    p.add_argument("--eval_episodes", type=int, default=25)
    p.add_argument("--eval_seed_stride", type=int, default=1009)

    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--actor_lr", type=float, default=3e-4)
    p.add_argument("--critic_lr", type=float, default=3e-4)
    p.add_argument("--alpha_lr", type=float, default=3e-4)
    p.add_argument("--hidden_dim", type=int, default=256)

    p.add_argument("--exploration_noise_start", type=float, default=0.30)
    p.add_argument("--exploration_noise_end", type=float, default=0.05)
    p.add_argument("--exploration_decay_steps", type=int, default=250000)

    p.add_argument("--save_dir", type=str, default="outputs")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    save_dir = os.path.join(args.save_dir, "sac")
    ensure_dir(save_dir)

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
    eval_env = MultiRobotCoordinationEnv(cfg, seed=args.seed + 999)

    device = resolve_device(args.device)
    print(f"Using device: {device}")

    agent = CentralizedSAC(
        cfg.n_robots,
        env.observation_dim,
        env.action_dim,
        device=device,
        cfg=MARLConfig(
            gamma=args.gamma,
            tau=args.tau,
            actor_lr=args.actor_lr,
            critic_lr=args.critic_lr,
            alpha_lr=args.alpha_lr,
            hidden_dim=args.hidden_dim,
        ),
    )

    replay = JointReplayBuffer(cfg.n_robots, env.observation_dim, env.action_dim, args.buffer_capacity, device=device)

    logger = CSVLogger(
        os.path.join(save_dir, "metrics.csv"),
        [
            "step",
            "episode",
            "episode_reward",
            "episode_length",
            "all_reached",
            "episode_collisions",
            "mean_goal_dist",
            "critic_loss",
            "actor_loss",
            "alpha",
            "eval_reward",
            "eval_all_reached_rate",
            "eval_mean_collisions",
        ],
    )

    obs = env.reset(seed=args.seed)
    episode_reward = 0.0
    episode_len = 0
    episode_idx = 0
    running_losses = []
    best_eval_score = -1e9

    target_n_obstacles = args.n_obstacles
    target_goal_tolerance = args.goal_tolerance
    target_min_start_goal_dist = args.min_start_goal_dist

    if args.use_curriculum:
        env.cfg.n_obstacles = args.min_obstacles
        env.cfg.goal_tolerance = args.start_goal_tolerance
        env.cfg.min_start_goal_dist = args.start_min_start_goal_dist

    def apply_curriculum(step_now: int) -> None:
        if not args.use_curriculum:
            return
        p_curr = min(step_now / max(1, args.curriculum_steps), 1.0)
        env.cfg.n_obstacles = int(round(args.min_obstacles + p_curr * (target_n_obstacles - args.min_obstacles)))
        env.cfg.goal_tolerance = args.start_goal_tolerance + p_curr * (target_goal_tolerance - args.start_goal_tolerance)
        env.cfg.min_start_goal_dist = (
            args.start_min_start_goal_dist + p_curr * (target_min_start_goal_dist - args.start_min_start_goal_dist)
        )

    for step in range(1, args.total_steps + 1):
        apply_curriculum(step)
        p = min(step / max(1, args.exploration_decay_steps), 1.0)
        noise_std = args.exploration_noise_start + p * (args.exploration_noise_end - args.exploration_noise_start)

        if step <= args.random_steps:
            action = np.random.uniform(-1.0, 1.0, size=(cfg.n_robots, env.action_dim)).astype(np.float32)
        else:
            action = agent.act(obs, deterministic=False, noise_std=noise_std)

        next_obs, reward, done, info = env.step(action)
        replay.add(obs, action, reward, next_obs, done)

        obs = next_obs
        episode_reward += reward
        episode_len += 1

        if replay.size >= args.batch_size and step > args.random_steps:
            for _ in range(args.updates_per_step):
                losses = agent.update(replay.sample(args.batch_size))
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
                    "all_reached": int(info.get("all_reached", False)),
                    "episode_collisions": int(info.get("n_collisions", 0)),
                    "mean_goal_dist": info.get("mean_goal_dist", 0.0),
                    "critic_loss": avg_critic,
                    "actor_loss": avg_actor,
                    "alpha": avg_alpha,
                    "eval_reward": "",
                    "eval_all_reached_rate": "",
                    "eval_mean_collisions": "",
                }
            )

            obs = env.reset(seed=args.seed + step + episode_idx)
            episode_reward = 0.0
            episode_len = 0
            episode_idx += 1

        if step % args.eval_interval == 0:
            eval_stats = evaluate(agent, eval_env, args.eval_episodes, args.seed + step, args.eval_seed_stride)

            avg_critic = float(np.mean([x["critic_loss"] for x in running_losses[-100:]])) if running_losses else 0.0
            avg_actor = float(np.mean([x["actor_loss"] for x in running_losses[-100:]])) if running_losses else 0.0
            avg_alpha = float(np.mean([x["alpha"] for x in running_losses[-100:]])) if running_losses else 0.0

            logger.log(
                {
                    "step": step,
                    "episode": episode_idx,
                    "episode_reward": "",
                    "episode_length": "",
                    "all_reached": "",
                    "episode_collisions": "",
                    "mean_goal_dist": "",
                    "critic_loss": avg_critic,
                    "actor_loss": avg_actor,
                    "alpha": avg_alpha,
                    "eval_reward": eval_stats["eval_reward"],
                    "eval_all_reached_rate": eval_stats["eval_all_reached_rate"],
                    "eval_mean_collisions": eval_stats["eval_mean_collisions"],
                }
            )

            print(
                f"Step {step:7d} | EvalReward {eval_stats['eval_reward']:.2f} | "
                f"AllReached {eval_stats['eval_all_reached_rate']:.2%} | "
                f"MeanCollisions {eval_stats['eval_mean_collisions']:.2f} | "
                f"TrainObs {env.cfg.n_obstacles} | GoalTol {env.cfg.goal_tolerance:.2f}"
            )

            score = eval_stats["eval_all_reached_rate"] - 0.05 * eval_stats["eval_mean_collisions"]
            if score > best_eval_score:
                best_eval_score = score
                agent.save(os.path.join(save_dir, "best_model.pt"))

    agent.save(os.path.join(save_dir, "final_model.pt"))
    logger.close()
    print(f"SAC training complete. Artifacts saved to: {save_dir}")


if __name__ == "__main__":
    main()
