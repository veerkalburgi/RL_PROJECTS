from __future__ import annotations

import argparse
import os
from statistics import mean

import numpy as np

from src.env import MultiRobotCoordinationEnv, MultiRobotEnvConfig
from src.mappo_agent import MAPPOAgent, MAPPOConfig
from src.utils import CSVLogger, ensure_dir, resolve_device, set_seed


def evaluate(agent: MAPPOAgent, env: MultiRobotCoordinationEnv, episodes: int, base_seed: int, seed_stride: int) -> dict[str, float]:
    rewards = []
    lengths = []
    all_reached = 0
    collisions = 0

    for ep in range(episodes):
        obs = env.reset(seed=base_seed + ep * seed_stride)
        done = False
        ep_reward = 0.0
        ep_len = 0
        info = None

        while not done:
            action, _, _ = agent.act(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            ep_reward += reward
            ep_len += 1

        rewards.append(ep_reward)
        lengths.append(ep_len)
        all_reached += int(bool(info and info.get("all_reached")))
        collisions += int(info.get("n_collisions", 0) if info else 0)

    return {
        "eval_reward": float(mean(rewards)),
        "eval_length": float(mean(lengths)),
        "eval_all_reached_rate": float(all_reached / episodes),
        "eval_mean_collisions": float(collisions / episodes),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train MAPPO for multi-robot coordination")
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
    p.add_argument("--curriculum_steps", type=int, default=160000)
    p.add_argument("--min_obstacles", type=int, default=0)
    p.add_argument("--start_goal_tolerance", type=float, default=1.10)
    p.add_argument("--start_min_start_goal_dist", type=float, default=0.6)

    p.add_argument("--total_steps", type=int, default=450000)
    p.add_argument("--rollout_steps", type=int, default=640)
    p.add_argument("--eval_interval", type=int, default=5000)
    p.add_argument("--eval_episodes", type=int, default=25)
    p.add_argument("--eval_seed_stride", type=int, default=1009)

    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--ent_coef", type=float, default=0.003)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--actor_lr", type=float, default=3e-4)
    p.add_argument("--critic_lr", type=float, default=3e-4)
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--update_epochs", type=int, default=10)
    p.add_argument("--minibatch_size", type=int, default=160)
    p.add_argument("--max_grad_norm", type=float, default=0.5)

    p.add_argument("--save_dir", type=str, default="outputs")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    save_dir = os.path.join(args.save_dir, "mappo")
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

    agent = MAPPOAgent(
        n_agents=cfg.n_robots,
        obs_dim=env.observation_dim,
        action_dim=env.action_dim,
        device=device,
        cfg=MAPPOConfig(
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_eps=args.clip_eps,
            ent_coef=args.ent_coef,
            vf_coef=args.vf_coef,
            actor_lr=args.actor_lr,
            critic_lr=args.critic_lr,
            hidden_dim=args.hidden_dim,
            update_epochs=args.update_epochs,
            minibatch_size=args.minibatch_size,
            max_grad_norm=args.max_grad_norm,
        ),
    )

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
            "actor_loss",
            "critic_loss",
            "entropy",
            "eval_reward",
            "eval_all_reached_rate",
            "eval_mean_collisions",
        ],
    )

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

    obs = env.reset(seed=args.seed)
    step = 0
    episode_idx = 0
    episode_reward = 0.0
    episode_len = 0
    best_eval_score = -1e9

    while step < args.total_steps:
        rollout_obs = []
        rollout_gobs = []
        rollout_actions = []
        rollout_logps = []
        rollout_rewards = []
        rollout_dones = []
        rollout_values = []

        for _ in range(args.rollout_steps):
            apply_curriculum(step)
            action, logp, value = agent.act(obs, deterministic=False)
            next_obs, reward, done, info = env.step(action)

            rollout_obs.append(obs.copy())
            rollout_gobs.append(obs.reshape(-1).copy())
            rollout_actions.append(action.copy())
            rollout_logps.append(logp.copy())
            rollout_rewards.append(float(reward))
            rollout_dones.append(float(done))
            rollout_values.append(float(value))

            obs = next_obs
            episode_reward += reward
            episode_len += 1
            step += 1

            if done:
                logger.log(
                    {
                        "step": step,
                        "episode": episode_idx,
                        "episode_reward": episode_reward,
                        "episode_length": episode_len,
                        "all_reached": int(info.get("all_reached", False)),
                        "episode_collisions": int(info.get("n_collisions", 0)),
                        "mean_goal_dist": info.get("mean_goal_dist", 0.0),
                        "actor_loss": "",
                        "critic_loss": "",
                        "entropy": "",
                        "eval_reward": "",
                        "eval_all_reached_rate": "",
                        "eval_mean_collisions": "",
                    }
                )
                obs = env.reset(seed=args.seed + step + episode_idx)
                episode_reward = 0.0
                episode_len = 0
                episode_idx += 1

            if step >= args.total_steps:
                break

        next_value = 0.0 if (len(rollout_dones) > 0 and rollout_dones[-1] > 0.5) else agent.value(obs)
        losses = agent.update(
            {
                "obs": np.asarray(rollout_obs, dtype=np.float32),
                "global_obs": np.asarray(rollout_gobs, dtype=np.float32),
                "actions": np.asarray(rollout_actions, dtype=np.float32),
                "log_probs": np.asarray(rollout_logps, dtype=np.float32),
                "rewards": np.asarray(rollout_rewards, dtype=np.float32),
                "dones": np.asarray(rollout_dones, dtype=np.float32),
                "values": np.asarray(rollout_values, dtype=np.float32),
            },
            next_value=next_value,
        )

        logger.log(
            {
                "step": step,
                "episode": episode_idx,
                "episode_reward": "",
                "episode_length": "",
                "all_reached": "",
                "episode_collisions": "",
                "mean_goal_dist": "",
                "actor_loss": losses["actor_loss"],
                "critic_loss": losses["critic_loss"],
                "entropy": losses["entropy"],
                "eval_reward": "",
                "eval_all_reached_rate": "",
                "eval_mean_collisions": "",
            }
        )

        if step % args.eval_interval < args.rollout_steps:
            eval_stats = evaluate(agent, eval_env, args.eval_episodes, args.seed + step, args.eval_seed_stride)
            logger.log(
                {
                    "step": step,
                    "episode": episode_idx,
                    "episode_reward": "",
                    "episode_length": "",
                    "all_reached": "",
                    "episode_collisions": "",
                    "mean_goal_dist": "",
                    "actor_loss": losses["actor_loss"],
                    "critic_loss": losses["critic_loss"],
                    "entropy": losses["entropy"],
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
    print(f"MAPPO training complete. Artifacts saved to: {save_dir}")


if __name__ == "__main__":
    main()
