from __future__ import annotations

import argparse
import time
from statistics import mean

import numpy as np

from src.env import QuadNavEnvConfig, QuadrupedLocomotionNavEnv
from src.hier_ppo import PPOConfig, PPOPolicy
from src.utils import resolve_device


def manager_obs(obs: np.ndarray) -> np.ndarray:
    return obs[:11].astype(np.float32)


def heuristic_manager_cmd(obs: np.ndarray) -> np.ndarray:
    heading_err = float(np.clip(obs[3], -1.0, 1.0))
    nearest_clear = float(obs[10])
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Hierarchical PPO quadruped navigation")
    p.add_argument("--manager_model", type=str, default="")
    p.add_argument("--worker_model", type=str, required=True)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=-1)
    p.add_argument("--episode_seed_stride", type=int, default=1009)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])

    p.add_argument("--high_level_interval", type=int, default=8)
    p.add_argument("--manager_mode", type=str, default="heuristic", choices=["heuristic", "learned"])
    p.add_argument("--manager_guidance_weight", type=float, default=0.35)

    p.add_argument("--world_size", type=float, default=12.0)
    p.add_argument("--n_obstacles", type=int, default=8)
    p.add_argument("--max_steps_per_episode", type=int, default=320)
    p.add_argument("--goal_radius", type=float, default=0.45)

    p.add_argument("--plot", action="store_true")
    p.add_argument("--plot_mode", type=str, default="static", choices=["static", "animate"])
    p.add_argument("--save_gif", type=str, default="")
    p.add_argument("--gif_fps", type=int, default=10)
    return p.parse_args()


def _draw_world(ax, state: dict) -> None:
    from matplotlib.patches import Circle

    ax.clear()
    ax.set_xlim(0, state["world_size"])
    ax.set_ylim(0, state["world_size"])
    ax.set_aspect("equal")
    ax.set_title("Hierarchical PPO Quadruped Rollout")

    for ox, oy, r in state["obstacles"]:
        ax.add_patch(Circle((ox, oy), r, color="tab:red", alpha=0.35))

    g = state["goal"]
    ax.scatter(g[0], g[1], c="tab:green", marker="*", s=160, label="Goal")


def plot_static(env: QuadrupedLocomotionNavEnv, traj: list[np.ndarray], feet_hist: list[np.ndarray]) -> None:
    import matplotlib.pyplot as plt

    state = env.render()
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    _draw_world(axes[0], state)
    t = np.asarray(traj)
    axes[0].plot(t[:, 0], t[:, 1], c="tab:blue", lw=2, label="Body")
    axes[0].scatter(t[0, 0], t[0, 1], c="black", s=40, label="Start")
    axes[0].scatter(t[-1, 0], t[-1, 1], c="tab:orange", s=40, label="End")
    axes[0].legend(loc="upper right")

    feet = np.asarray(feet_hist)
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:purple"]
    names = ["FL", "FR", "RL", "RR"]
    axes[1].set_title("Foot Trajectories")
    for i in range(4):
        axes[1].plot(feet[:, i, 0], feet[:, i, 1], color=colors[i], lw=1.2, label=names[i])
    axes[1].set_aspect("equal")
    axes[1].legend(loc="upper right")

    plt.tight_layout()
    plt.show()


def plot_animated(
    env: QuadrupedLocomotionNavEnv,
    traj: list[np.ndarray],
    feet_hist: list[np.ndarray],
    gif_path: str,
    gif_fps: int,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    state = env.render()
    t = np.asarray(traj)
    feet = np.asarray(feet_hist)

    fig, ax = plt.subplots(figsize=(7, 7))

    def update(k: int):
        _draw_world(ax, state)
        ax.plot(t[: k + 1, 0], t[: k + 1, 1], c="tab:blue", lw=2)
        ax.scatter(t[k, 0], t[k, 1], c="tab:orange", s=48, label="Robot")
        for i, c in enumerate(["tab:blue", "tab:orange", "tab:green", "tab:purple"]):
            ax.scatter(feet[k, i, 0], feet[k, i, 1], c=c, s=18)
        ax.legend(loc="upper right")
        ax.set_xlabel(f"Step {k}")

    anim = FuncAnimation(fig, update, frames=len(traj), interval=max(40, int(1000 / max(gif_fps, 1))))
    if gif_path:
        anim.save(gif_path, writer=PillowWriter(fps=gif_fps))
        print(f"Saved GIF: {gif_path}")

    plt.tight_layout()
    plt.show()


def main() -> None:
    args = parse_args()

    if args.save_gif and args.plot_mode != "animate":
        raise ValueError("--save_gif requires --plot_mode animate")

    base_seed = args.seed if args.seed >= 0 else int(time.time_ns() % 1_000_000_000)
    if args.seed < 0:
        print(f"Using randomized eval seed: {base_seed}")

    env = QuadrupedLocomotionNavEnv(
        QuadNavEnvConfig(
            world_size=args.world_size,
            n_obstacles=args.n_obstacles,
            max_steps=args.max_steps_per_episode,
            goal_radius=args.goal_radius,
        ),
        seed=base_seed,
    )

    device = resolve_device(args.device)
    print(f"Using device: {device}")

    worker = PPOPolicy(obs_dim=env.observation_dim + 2, action_dim=7, device=device, cfg=PPOConfig())
    manager = PPOPolicy(obs_dim=11, action_dim=2, device=device, cfg=PPOConfig())
    if args.manager_mode == "learned":
        if not args.manager_model:
            raise ValueError("--manager_model is required when --manager_mode learned")
        manager.load(args.manager_model, weights_only=True)
    worker.load(args.worker_model, weights_only=True)

    rewards = []
    lengths = []
    successes = 0
    collisions = 0

    saved_traj = None
    saved_feet = None

    for ep in range(args.episodes):
        obs = env.reset(seed=base_seed + ep * args.episode_seed_stride)
        done = False
        ep_reward = 0.0
        ep_len = 0
        info = None
        cmd = np.zeros((2,), dtype=np.float32)

        traj = [env.pos.copy()]
        feet_hist = [env.foot_positions().copy()]

        while not done:
            if ep_len % args.high_level_interval == 0:
                if args.manager_mode == "learned":
                    raw_cmd, _, _ = manager.act(manager_obs(obs), deterministic=True)
                    cmd = blend_manager_cmd(raw_cmd, obs, args.manager_guidance_weight)
                else:
                    cmd = heuristic_manager_cmd(obs)
            cmd_used = cmd

            w_obs = np.concatenate([obs, cmd_used], axis=0).astype(np.float32)
            w_action, _, _ = worker.act(w_obs, deterministic=True)
            action = compose_env_action(cmd_used, w_action)

            obs, r, done, info = env.step(action)
            ep_reward += r
            ep_len += 1
            traj.append(env.pos.copy())
            feet_hist.append(env.foot_positions().copy())

        rewards.append(ep_reward)
        lengths.append(ep_len)
        successes += int(bool(info and info.get("success")))
        collisions += int(bool(info and info.get("collision")))

        if args.plot and ep == 0:
            saved_traj = traj
            saved_feet = feet_hist

    print("Evaluation Summary")
    print(f"Episodes         : {args.episodes}")
    print(f"Average Reward   : {mean(rewards):.3f}")
    print(f"Average Length   : {mean(lengths):.2f}")
    print(f"Success Rate     : {successes / args.episodes:.2%}")
    print(f"Collision Rate   : {collisions / args.episodes:.2%}")

    if args.plot and saved_traj is not None and saved_feet is not None:
        if args.plot_mode == "static":
            plot_static(env, saved_traj, saved_feet)
        else:
            plot_animated(env, saved_traj, saved_feet, args.save_gif, args.gif_fps)


if __name__ == "__main__":
    main()
