import argparse
import os
from datetime import datetime

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch

from src.env import EnvConfig, MultiTerrainQuadrupedEnv
from src.ppo_agent import PPOAgent, PPOConfig, RolloutBuffer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--num_agents", type=int, default=8)
    p.add_argument("--total_updates", type=int, default=1000)
    p.add_argument("--rollout_steps", type=int, default=512)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--save_dir", type=str, default="outputs")
    p.add_argument("--no_render", action="store_true")

    p.add_argument("--terrain_types", type=str, default="flat,rough,slope,steps")
    p.add_argument("--terrain_randomize", action="store_true")
    p.add_argument("--friction_disable", action="store_true")

    p.add_argument("--learning_rate", type=float, default=3e-4)
    p.add_argument("--ent_coef", type=float, default=0.01)
    p.add_argument("--clip_range", type=float, default=0.2)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--resume_strict", action="store_true")
    p.add_argument("--curriculum", action="store_true")
    p.add_argument("--curriculum_threshold", type=float, default=0.2)
    p.add_argument("--curriculum_patience", type=int, default=3)
    p.add_argument("--min_reward_target", type=float, default=0.05)
    p.add_argument("--reward_offset_step", type=float, default=0.1)
    p.add_argument("--reward_offset_max", type=float, default=1.5)
    p.add_argument("--reward_tune_every", type=int, default=10)
    p.add_argument("--reward_tune_patience", type=int, default=2)
    p.add_argument("--reward_scale", type=float, default=1.0)
    p.add_argument("--height_target", type=float, default=0.45)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    all_terrain_types = [t.strip() for t in args.terrain_types.split(",") if t.strip()]

    def build_curriculum(types):
        if "flat" in types:
            stages = [("flat",)]
            cur = ["flat"]
            for t in types:
                if t == "flat":
                    continue
                cur = cur + [t]
                stages.append(tuple(cur))
            return stages
        stages = []
        for i in range(1, len(types) + 1):
            stages.append(tuple(types[:i]))
        return stages

    curriculum_stages = build_curriculum(all_terrain_types) if args.curriculum else [tuple(all_terrain_types)]
    curriculum_idx = 0

    def make_env(terrain_types):
        cfg = EnvConfig(
            num_agents=args.num_agents,
            render=not args.no_render,
            terrain_types=terrain_types,
            terrain_randomize=args.terrain_randomize,
            friction_randomize=not args.friction_disable,
            reward_scale=args.reward_scale,
            height_target=args.height_target,
        )
        return cfg, MultiTerrainQuadrupedEnv(cfg)

    env_cfg, env = make_env(curriculum_stages[curriculum_idx])

    ppo_cfg = PPOConfig(
        obs_dim=env.obs_dim,
        act_dim=env.action_dim,
        lr=args.learning_rate,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        ent_coef=args.ent_coef,
        rollout_steps=args.rollout_steps,
        minibatch_size=max(256, args.num_agents * args.rollout_steps // 8),
    )
    agent = PPOAgent(ppo_cfg, device)

    obs = env.reset()
    obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
    obs_t = agent.normalize_obs(obs_t, update=True)

    os.makedirs(args.save_dir, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.save_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)

    start_update = 1
    bad_reward_streak = 0
    curriculum_streak = 0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        agent.model.load_state_dict(ckpt["model"], strict=args.resume_strict)
        if "optimizer" in ckpt:
            agent.optimizer.load_state_dict(ckpt["optimizer"])
        if "obs_rms" in ckpt:
            agent.obs_rms.load_state_dict(ckpt["obs_rms"])
        if "cfg" in ckpt:
            ckpt_cfg = ckpt["cfg"]
            if ckpt_cfg.get("obs_dim") != ppo_cfg.obs_dim or ckpt_cfg.get("act_dim") != ppo_cfg.act_dim:
                raise ValueError("Checkpoint obs_dim/act_dim does not match current environment.")
        if "update" in ckpt:
            start_update = int(ckpt["update"]) + 1
        print(f"resumed | checkpoint={args.resume} | start_update={start_update}")

    for update in range(start_update, args.total_updates + 1):
        buffer = RolloutBuffer(env.obs_dim, env.action_dim, args.rollout_steps, args.num_agents, device)
        comp_sums = None
        comp_count = 0

        for _ in range(args.rollout_steps):
            with torch.no_grad():
                action, log_prob, _, value = agent.model.get_action_and_value(obs_t)
            action_np = action.cpu().numpy()

            next_obs, reward, done, infos = env.step(action_np)

            if infos and "reward_components" in infos[0]:
                if comp_sums is None:
                    comp_sums = {k: 0.0 for k in infos[0]["reward_components"].keys()}
                for k in comp_sums.keys():
                    comp_sums[k] += sum(info["reward_components"][k] for info in infos) / len(infos)
                comp_count += 1

            buffer.add(
                obs_t,
                action,
                log_prob,
                torch.tensor(reward, dtype=torch.float32, device=device),
                torch.tensor(done, dtype=torch.float32, device=device),
                value,
            )

            obs = next_obs
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
            obs_t = agent.normalize_obs(obs_t, update=True)

        with torch.no_grad():
            _, _, _, last_values = agent.model.get_action_and_value(obs_t)

        agent.update(buffer, last_values)

        if update % args.reward_tune_every == 0:
            avg_reward = buffer.rewards.mean().item()
            print(f"update {update:04d} | avg reward {avg_reward:.3f}")
            if comp_sums is not None and comp_count > 0:
                comp_avgs = {k: v / comp_count for k, v in comp_sums.items()}
                comp_str = " | ".join(f"{k}={v:+.3f}" for k, v in comp_avgs.items())
                print(f"components | {comp_str}")

            if avg_reward < args.min_reward_target:
                bad_reward_streak += 1
            else:
                bad_reward_streak = 0

            if bad_reward_streak >= args.reward_tune_patience:
                old_offset = env.cfg.reward_offset
                new_offset = min(args.reward_offset_max, old_offset + args.reward_offset_step)
                env.cfg.reward_offset = new_offset
                bad_reward_streak = 0
                print(
                    f"auto-tune | reward_offset {old_offset:.3f} -> {new_offset:.3f} "
                    f"(target {args.min_reward_target:.3f})"
                )

            if args.curriculum and curriculum_idx + 1 < len(curriculum_stages):
                if avg_reward >= args.curriculum_threshold:
                    curriculum_streak += 1
                else:
                    curriculum_streak = 0
                if curriculum_streak >= args.curriculum_patience:
                    curriculum_idx += 1
                    curriculum_streak = 0
                    env.close()
                    env_cfg, env = make_env(curriculum_stages[curriculum_idx])
                    agent.reset_obs_stats()
                    obs = env.reset()
                    obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
                    obs_t = agent.normalize_obs(obs_t, update=True)
                    print(
                        "curriculum | stage "
                        f"{curriculum_idx + 1}/{len(curriculum_stages)} | "
                        f"terrains={curriculum_stages[curriculum_idx]}"
                    )

        if update % 100 == 0:
            model_path = os.path.join(run_dir, f"ppo_multiterrain_{update:04d}.pt")
            torch.save(
                {
                    "model": agent.model.state_dict(),
                    "optimizer": agent.optimizer.state_dict(),
                    "obs_rms": agent.obs_rms.state_dict(),
                    "cfg": ppo_cfg.__dict__,
                    "env_cfg": env_cfg.__dict__,
                    "update": update,
                },
                model_path,
            )

    env.close()


if __name__ == "__main__":
    main()
