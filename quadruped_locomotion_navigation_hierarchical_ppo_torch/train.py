from __future__ import annotations

import argparse
import os
from statistics import mean

import numpy as np
import torch

from src.env import QuadNavEnvConfig, QuadrupedLocomotionNavEnv
from src.hier_ppo import PPOConfig, PPOPolicy, RolloutBuffer
from src.utils import CSVLogger, ensure_dir, resolve_device, set_seed


def manager_obs(obs: np.ndarray) -> np.ndarray:
    # Navigation-centric subset from env observation.
    return obs[:11].astype(np.float32)


def heuristic_manager_cmd(obs: np.ndarray) -> np.ndarray:
    # obs fields: dx,dy,dist,heading_err,...,nearest_clear at index 10
    heading_err = float(np.clip(obs[3], -1.0, 1.0))  # normalized by pi
    nearest_clear = float(obs[10])
    # Encourage forward if aligned and obstacle clearance is decent.
    forward = float(np.clip(0.85 * max(0.0, np.cos(np.pi * heading_err)), 0.0, 1.0))
    if nearest_clear < 0.08:
        forward *= 0.45
    elif nearest_clear < 0.16:
        forward *= 0.70
    forward_cmd = float(np.clip(2.0 * forward - 1.0, -1.0, 1.0))
    turn_cmd = float(np.clip(heading_err, -1.0, 1.0))
    return np.array([forward_cmd, turn_cmd], dtype=np.float32)


def blend_manager_cmd(raw_cmd: np.ndarray, obs: np.ndarray, guidance_weight: float) -> np.ndarray:
    g = heuristic_manager_cmd(obs)
    w = float(np.clip(guidance_weight, 0.0, 1.0))
    return np.clip((1.0 - w) * raw_cmd + w * g, -1.0, 1.0).astype(np.float32)


def compose_env_action(manager_cmd: np.ndarray, worker_action: np.ndarray) -> np.ndarray:
    # manager_cmd: [desired_forward, desired_turn]
    # worker_action: [forward_residual, turn_residual, gait_freq_cmd, phase_deltas(4)]
    manager_f = float((manager_cmd[0] + 1.0) * 0.5)
    worker_f = float((worker_action[0] + 1.0) * 0.5)
    forward_norm = float(np.clip(0.90 * manager_f + 0.10 * worker_f, 0.0, 1.0))
    forward = float(np.clip(2.0 * forward_norm - 1.0, -1.0, 1.0))
    turn = float(np.clip(0.90 * manager_cmd[1] + 0.10 * worker_action[1], -1.0, 1.0))
    out = np.zeros((7,), dtype=np.float32)
    out[0] = forward
    out[1] = turn
    out[2:] = worker_action[2:]
    return out


def evaluate(
    manager: PPOPolicy,
    worker: PPOPolicy,
    env: QuadrupedLocomotionNavEnv,
    episodes: int,
    base_seed: int,
    seed_stride: int,
    high_level_interval: int,
    manager_mode: str,
    manager_guidance_weight: float,
) -> dict[str, float]:
    rewards = []
    lengths = []
    successes = 0
    collisions = 0

    for ep in range(episodes):
        obs = env.reset(seed=base_seed + ep * seed_stride)
        done = False
        ep_reward = 0.0
        ep_len = 0
        info = None

        cmd = np.zeros((2,), dtype=np.float32)
        t_h = 0

        while not done:
            if t_h % high_level_interval == 0:
                if manager_mode == "learned":
                    raw_cmd, _, _ = manager.act(manager_obs(obs), deterministic=True)
                    cmd = blend_manager_cmd(raw_cmd, obs, manager_guidance_weight)
                else:
                    cmd = heuristic_manager_cmd(obs)

            worker_in = np.concatenate([obs, cmd], axis=0).astype(np.float32)
            w_action, _, _ = worker.act(worker_in, deterministic=True)
            action = compose_env_action(cmd, w_action)

            obs, r, done, info = env.step(action)
            ep_reward += r
            ep_len += 1
            t_h += 1

        rewards.append(ep_reward)
        lengths.append(ep_len)
        if info and info.get("success"):
            successes += 1
        if info and info.get("collision"):
            collisions += 1

    return {
        "eval_reward": float(mean(rewards)),
        "eval_length": float(mean(lengths)),
        "eval_success_rate": float(successes / episodes),
        "eval_collision_rate": float(collisions / episodes),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Hierarchical PPO for quadruped locomotion + navigation")

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])

    p.add_argument("--total_steps", type=int, default=300000)
    p.add_argument("--rollout_steps", type=int, default=1536)
    p.add_argument("--eval_interval", type=int, default=5000)
    p.add_argument("--eval_episodes", type=int, default=12)
    p.add_argument("--eval_seed_stride", type=int, default=1009)
    p.add_argument("--high_level_interval", type=int, default=4)
    p.add_argument("--manager_mode", type=str, default="heuristic", choices=["heuristic", "learned"])
    p.add_argument("--manager_guidance_start", type=float, default=0.70)
    p.add_argument("--manager_guidance_end", type=float, default=0.25)
    p.add_argument("--manager_guidance_decay_steps", type=int, default=180000)

    p.add_argument("--world_size", type=float, default=10.0)
    p.add_argument("--n_obstacles", type=int, default=6)
    p.add_argument("--max_steps_per_episode", type=int, default=300)
    p.add_argument("--goal_radius", type=float, default=0.55)
    p.add_argument("--min_start_goal_dist", type=float, default=2.5)

    p.add_argument("--use_curriculum", action="store_true", default=True)
    p.add_argument("--no_curriculum", action="store_false", dest="use_curriculum")
    p.add_argument("--curriculum_steps", type=int, default=180000)
    p.add_argument("--min_obstacles", type=int, default=0)
    p.add_argument("--start_goal_radius", type=float, default=0.9)
    p.add_argument("--start_min_start_goal_dist", type=float, default=1.0)

    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--max_grad_norm", type=float, default=0.5)

    p.add_argument("--manager_lr", type=float, default=3e-4)
    p.add_argument("--worker_lr", type=float, default=3e-4)
    p.add_argument("--manager_hidden_dim", type=int, default=256)
    p.add_argument("--worker_hidden_dim", type=int, default=256)
    p.add_argument("--manager_ent_coef", type=float, default=0.001)
    p.add_argument("--worker_ent_coef", type=float, default=0.003)
    p.add_argument("--update_epochs", type=int, default=8)
    p.add_argument("--minibatch_size", type=int, default=256)

    p.add_argument("--save_dir", type=str, default="outputs")
    p.add_argument("--init_manager_model", type=str, default="", help="Optional manager checkpoint to warm-start from")
    p.add_argument("--init_worker_model", type=str, default="", help="Optional worker checkpoint to warm-start from")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    run_dir = os.path.join(args.save_dir, "quadruped_hier_ppo")
    ensure_dir(run_dir)

    cfg = QuadNavEnvConfig(
        world_size=args.world_size,
        n_obstacles=args.n_obstacles,
        max_steps=args.max_steps_per_episode,
        goal_radius=args.goal_radius,
        min_start_goal_dist=args.min_start_goal_dist,
    )
    env = QuadrupedLocomotionNavEnv(cfg, seed=args.seed)
    eval_env = QuadrupedLocomotionNavEnv(cfg, seed=args.seed + 999)

    device = resolve_device(args.device)
    print(f"Using device: {device}")

    manager_dim = 11
    worker_dim = env.observation_dim + 2

    manager = PPOPolicy(
        obs_dim=manager_dim,
        action_dim=2,
        device=device,
        cfg=PPOConfig(
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_eps=args.clip_eps,
            ent_coef=args.manager_ent_coef,
            vf_coef=args.vf_coef,
            lr=args.manager_lr,
            hidden_dim=args.manager_hidden_dim,
            update_epochs=args.update_epochs,
            minibatch_size=args.minibatch_size,
            max_grad_norm=args.max_grad_norm,
        ),
    )

    worker = PPOPolicy(
        obs_dim=worker_dim,
        action_dim=7,
        device=device,
        cfg=PPOConfig(
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_eps=args.clip_eps,
            ent_coef=args.worker_ent_coef,
            vf_coef=args.vf_coef,
            lr=args.worker_lr,
            hidden_dim=args.worker_hidden_dim,
            update_epochs=args.update_epochs,
            minibatch_size=args.minibatch_size,
            max_grad_norm=args.max_grad_norm,
        ),
    )

    if args.init_manager_model:
        manager.load(args.init_manager_model, weights_only=True)
        print(f"Loaded manager init weights: {args.init_manager_model}")
    if args.init_worker_model:
        worker.load(args.init_worker_model, weights_only=True)
        print(f"Loaded worker init weights: {args.init_worker_model}")

    logger = CSVLogger(
        os.path.join(run_dir, "metrics.csv"),
        [
            "step",
            "episode",
            "episode_reward",
            "episode_length",
            "success",
            "collision",
            "distance_to_goal",
            "manager_actor_loss",
            "manager_critic_loss",
            "worker_actor_loss",
            "worker_critic_loss",
            "eval_reward",
            "eval_success_rate",
            "eval_collision_rate",
        ],
    )

    target_obstacles = args.n_obstacles
    target_goal_radius = args.goal_radius
    target_min_start_goal_dist = args.min_start_goal_dist
    if args.use_curriculum:
        env.cfg.n_obstacles = args.min_obstacles
        env.cfg.goal_radius = args.start_goal_radius
        env.cfg.min_start_goal_dist = args.start_min_start_goal_dist

    def apply_curriculum(step: int) -> None:
        if not args.use_curriculum:
            return
        p = min(1.0, step / max(1, args.curriculum_steps))
        env.cfg.n_obstacles = int(round(args.min_obstacles + p * (target_obstacles - args.min_obstacles)))
        env.cfg.goal_radius = float(args.start_goal_radius + p * (target_goal_radius - args.start_goal_radius))
        env.cfg.min_start_goal_dist = float(
            args.start_min_start_goal_dist + p * (target_min_start_goal_dist - args.start_min_start_goal_dist)
        )

    obs = env.reset(seed=args.seed)
    step = 0
    episode_idx = 0
    ep_reward = 0.0
    ep_len = 0
    best_score = -1e9

    worker_buffer = RolloutBuffer()

    cmd = np.zeros((2,), dtype=np.float32)
    cmd_logp = 0.0
    cmd_value = 0.0
    cmd_obs = manager_obs(obs)
    interval_reward = 0.0
    interval_progress = 0.0
    interval_heading_bonus = 0.0
    interval_steps = 0

    while step < args.total_steps:
        # rollout
        for _ in range(args.rollout_steps):
            apply_curriculum(step)

            if interval_steps == 0:
                cmd_obs = manager_obs(obs)
                if args.manager_mode == "learned":
                    cmd, cmd_logp, cmd_value = manager.act(cmd_obs, deterministic=False)
                    g_p = min(step / max(1, args.manager_guidance_decay_steps), 1.0)
                    guidance_w = args.manager_guidance_start + g_p * (args.manager_guidance_end - args.manager_guidance_start)
                    cmd_used = blend_manager_cmd(cmd, obs, guidance_w)
                else:
                    cmd = heuristic_manager_cmd(obs)
                    cmd_logp = 0.0
                    cmd_value = 0.0
                    cmd_used = cmd
            else:
                if args.manager_mode == "learned":
                    cmd_used = blend_manager_cmd(cmd, obs, guidance_w)
                else:
                    cmd_used = cmd

            w_obs = np.concatenate([obs, cmd_used], axis=0).astype(np.float32)
            w_action, w_logp, w_value = worker.act(w_obs, deterministic=False)
            env_action = compose_env_action(cmd_used, w_action)

            next_obs, reward, done, info = env.step(env_action)

            # worker learns every step from task reward
            worker_buffer.add(w_obs, w_action, w_logp, reward, done, w_value)

            # manager learns from temporally-abstract reward across interval
            interval_reward += reward
            interval_progress += float(obs[2] - next_obs[2])
            interval_heading_bonus += float(np.cos(np.pi * next_obs[3]))
            interval_steps += 1
            if interval_steps >= args.high_level_interval or done:
                if args.manager_mode == "learned":
                    manager_reward = interval_reward + 6.0 * interval_progress + 0.15 * interval_heading_bonus
                    manager_buffer.add(cmd_obs, cmd, cmd_logp, manager_reward, done, cmd_value)
                interval_reward = 0.0
                interval_progress = 0.0
                interval_heading_bonus = 0.0
                interval_steps = 0

            obs = next_obs
            ep_reward += reward
            ep_len += 1
            step += 1

            if done:
                logger.log(
                    {
                        "step": step,
                        "episode": episode_idx,
                        "episode_reward": ep_reward,
                        "episode_length": ep_len,
                        "success": int(info.get("success", False)),
                        "collision": int(info.get("collision", False)),
                        "distance_to_goal": info.get("distance_to_goal", 0.0),
                        "manager_actor_loss": "",
                        "manager_critic_loss": "",
                        "worker_actor_loss": "",
                        "worker_critic_loss": "",
                        "eval_reward": "",
                        "eval_success_rate": "",
                        "eval_collision_rate": "",
                    }
                )
                obs = env.reset(seed=args.seed + step + episode_idx)
                ep_reward = 0.0
                ep_len = 0
                episode_idx += 1
                interval_reward = 0.0
                interval_progress = 0.0
                interval_heading_bonus = 0.0
                interval_steps = 0

            if step >= args.total_steps:
                break

        # update both levels
        worker_next_value = 0.0 if (len(worker_buffer) > 0 and worker_buffer.dones[-1] > 0.5) else worker.value(
            np.concatenate([obs, cmd], axis=0).astype(np.float32)
        )
        if args.manager_mode == "learned":
            manager_next_value = (
                0.0 if (len(manager_buffer) > 0 and manager_buffer.dones[-1] > 0.5) else manager.value(manager_obs(obs))
            )
        else:
            manager_next_value = 0.0

        worker_losses = worker.update(worker_buffer, next_value=worker_next_value)
        if args.manager_mode == "learned":
            manager_losses = manager.update(manager_buffer, next_value=manager_next_value)
            manager_buffer.clear()
        else:
            manager_losses = {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0}
        worker_buffer.clear()

        logger.log(
            {
                "step": step,
                "episode": episode_idx,
                "episode_reward": "",
                "episode_length": "",
                "success": "",
                "collision": "",
                "distance_to_goal": "",
                "manager_actor_loss": manager_losses["actor_loss"],
                "manager_critic_loss": manager_losses["critic_loss"],
                "worker_actor_loss": worker_losses["actor_loss"],
                "worker_critic_loss": worker_losses["critic_loss"],
                "eval_reward": "",
                "eval_success_rate": "",
                "eval_collision_rate": "",
            }
        )

        if step % args.eval_interval < args.rollout_steps:
            eval_stats = evaluate(
                manager=manager,
                worker=worker,
                env=eval_env,
                episodes=args.eval_episodes,
                base_seed=args.seed + step,
                seed_stride=args.eval_seed_stride,
                high_level_interval=args.high_level_interval,
                manager_mode=args.manager_mode,
                manager_guidance_weight=args.manager_guidance_end,
            )

            logger.log(
                {
                    "step": step,
                    "episode": episode_idx,
                    "episode_reward": "",
                    "episode_length": "",
                    "success": "",
                    "collision": "",
                    "distance_to_goal": "",
                    "manager_actor_loss": manager_losses["actor_loss"],
                    "manager_critic_loss": manager_losses["critic_loss"],
                    "worker_actor_loss": worker_losses["actor_loss"],
                    "worker_critic_loss": worker_losses["critic_loss"],
                    "eval_reward": eval_stats["eval_reward"],
                    "eval_success_rate": eval_stats["eval_success_rate"],
                    "eval_collision_rate": eval_stats["eval_collision_rate"],
                }
            )

            score = eval_stats["eval_success_rate"] - 0.15 * eval_stats["eval_collision_rate"]
            if score > best_score:
                best_score = score
                manager.save(os.path.join(run_dir, "best_manager.pt"))
                worker.save(os.path.join(run_dir, "best_worker.pt"))

            print(
                f"Step {step:7d} | EvalReward {eval_stats['eval_reward']:8.3f} | "
                f"Success {eval_stats['eval_success_rate']:.2%} | "
                f"Collision {eval_stats['eval_collision_rate']:.2%} | "
                f"TrainObs {env.cfg.n_obstacles} | GoalR {env.cfg.goal_radius:.2f}"
            )

    manager.save(os.path.join(run_dir, "final_manager.pt"))
    worker.save(os.path.join(run_dir, "final_worker.pt"))
    logger.close()
    print(f"Training complete. Artifacts: {run_dir}")


if __name__ == "__main__":
    main()
