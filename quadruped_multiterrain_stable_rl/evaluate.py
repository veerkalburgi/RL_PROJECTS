import argparse
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch

from src.env import EnvConfig, MultiTerrainQuadrupedEnv
from src.ppo_agent import ActorCritic, RunningMeanStd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--num_agents", type=int, default=4)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--render", action="store_true")
    p.add_argument("--terrain_types", type=str, default="flat,rough,slope,steps")
    p.add_argument("--terrain_randomize", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    terrain_types = tuple(t.strip() for t in args.terrain_types.split(",") if t.strip())
    env_cfg = EnvConfig(
        num_agents=args.num_agents,
        render=args.render,
        terrain_types=terrain_types,
        terrain_randomize=args.terrain_randomize,
    )
    env = MultiTerrainQuadrupedEnv(env_cfg)

    ckpt = torch.load(Path(args.checkpoint), map_location="cpu")
    model = ActorCritic(env.obs_dim, env.action_dim)
    model.load_state_dict(ckpt["model"])
    model.eval()
    obs_rms = None
    if "obs_rms" in ckpt:
        obs_rms = RunningMeanStd(env.obs_dim, device=torch.device("cpu"))
        obs_rms.load_state_dict(ckpt["obs_rms"])

    obs = env.reset()
    obs_t = torch.tensor(obs, dtype=torch.float32)
    if obs_rms is not None:
        obs_t = obs_rms.normalize(obs_t)

    rewards = []
    for _ in range(args.steps):
        with torch.no_grad():
            action, _, _, _ = model.get_action_and_value(obs_t)
        obs, reward, done, _ = env.step(action.numpy())
        obs_t = torch.tensor(obs, dtype=torch.float32)
        if obs_rms is not None:
            obs_t = obs_rms.normalize(obs_t)
        rewards.append(float(np.mean(reward)))

    env.close()
    print(f"mean_reward={np.mean(rewards):.3f} std_reward={np.std(rewards):.3f}")


if __name__ == "__main__":
    main()
