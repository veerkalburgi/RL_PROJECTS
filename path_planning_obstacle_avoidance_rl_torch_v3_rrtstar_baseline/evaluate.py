from __future__ import annotations

import argparse
from statistics import mean

import numpy as np
import torch

from src.env import EnvConfig, PathPlanningEnv
from src.sac_agent import SACAgent, SACConfig
from src.utils import resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained SAC navigation policy")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--episode_seed_stride", type=int, default=1009)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--plot", action="store_true", help="Visualize one rollout")
    parser.add_argument(
        "--plot_mode",
        type=str,
        default="static",
        choices=["static", "animate"],
        help="Visualization mode when --plot is enabled",
    )
    parser.add_argument("--save_gif", type=str, default="", help="Optional GIF path when --plot_mode=animate")
    parser.add_argument("--gif_fps", type=int, default=10, help="GIF FPS for animated visualization")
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
    parser.add_argument("--print_episode_goals", action="store_true", help="Print start/goal for each eval episode")
    return parser.parse_args()


def _draw_world(ax, state: dict) -> None:
    from matplotlib.patches import Circle

    ax.clear()
    ax.set_xlim(0, state["world_size"])
    ax.set_ylim(0, state["world_size"])
    ax.set_aspect("equal")
    ax.set_title("Dynamic Obstacle Avoidance + Moving Goal Rollout")
    for ox, oy, r in state["obstacles"]:
        circ = Circle((ox, oy), r, color="tab:red", alpha=0.35)
        ax.add_patch(circ)
    goal = state["goal"]
    ax.scatter(goal[0], goal[1], c="tab:green", s=120, label="Goal")


def plot_rollout_static(
    states: list[dict],
    trajectory: list[np.ndarray],
    headings: list[float],
    lidar_ranges: list[np.ndarray],
    lidar_angles: list[np.ndarray],
) -> None:
    import matplotlib.pyplot as plt

    state = states[-1]
    fig, ax = plt.subplots(figsize=(6, 6))
    _draw_world(ax, state)

    traj = np.asarray(trajectory)
    ax.plot(traj[:, 0], traj[:, 1], c="tab:blue", lw=2, label="Trajectory")
    ax.scatter(traj[0, 0], traj[0, 1], c="black", s=45, label="Start")
    ax.scatter(traj[-1, 0], traj[-1, 1], c="tab:orange", s=45, label="End")

    # Heading arrow at final state.
    last_theta = headings[-1]
    ax.arrow(
        traj[-1, 0],
        traj[-1, 1],
        0.4 * np.cos(last_theta),
        0.4 * np.sin(last_theta),
        width=0.02,
        color="tab:orange",
    )

    # Lidar rays at final state.
    final_ranges = lidar_ranges[-1]
    final_angles = lidar_angles[-1]
    for dist, ang in zip(final_ranges, final_angles, strict=True):
        end_x = traj[-1, 0] + dist * np.cos(ang)
        end_y = traj[-1, 1] + dist * np.sin(ang)
        ax.plot([traj[-1, 0], end_x], [traj[-1, 1], end_y], c="gray", lw=0.8, alpha=0.6)

    ax.legend()
    plt.tight_layout()
    plt.show()


def plot_rollout_animated(
    states: list[dict],
    trajectory: list[np.ndarray],
    headings: list[float],
    lidar_ranges: list[np.ndarray],
    lidar_angles: list[np.ndarray],
    gif_path: str = "",
    gif_fps: int = 10,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    fig, ax = plt.subplots(figsize=(6, 6))
    traj = np.asarray(trajectory)

    def update(frame_idx: int):
        state = states[frame_idx]
        _draw_world(ax, state)
        ax.plot(traj[: frame_idx + 1, 0], traj[: frame_idx + 1, 1], c="tab:blue", lw=2, label="Trajectory")
        ax.scatter(traj[0, 0], traj[0, 1], c="black", s=45, label="Start")
        ax.scatter(traj[frame_idx, 0], traj[frame_idx, 1], c="tab:orange", s=45, label="Robot")

        theta = headings[frame_idx]
        ax.arrow(
            traj[frame_idx, 0],
            traj[frame_idx, 1],
            0.35 * np.cos(theta),
            0.35 * np.sin(theta),
            width=0.02,
            color="tab:orange",
        )

        ranges = lidar_ranges[frame_idx]
        angles = lidar_angles[frame_idx]
        for dist, ang in zip(ranges, angles, strict=True):
            end_x = traj[frame_idx, 0] + dist * np.cos(ang)
            end_y = traj[frame_idx, 1] + dist * np.sin(ang)
            ax.plot([traj[frame_idx, 0], end_x], [traj[frame_idx, 1], end_y], c="gray", lw=0.7, alpha=0.5)

        ax.legend(loc="upper right")
        ax.set_xlabel(f"Step: {frame_idx}")

    anim = FuncAnimation(fig, update, frames=len(trajectory), interval=max(40, int(1000 / max(gif_fps, 1))))

    if gif_path:
        writer = PillowWriter(fps=gif_fps)
        anim.save(gif_path, writer=writer)
        print(f"Saved GIF: {gif_path}")

    plt.tight_layout()
    plt.show()


def main() -> None:
    args = parse_args()

    if args.save_gif and args.plot_mode != "animate":
        raise ValueError("--save_gif can be used only with --plot_mode animate")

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

    device = resolve_device(args.device)
    print(f"Using device: {device}")
    agent = SACAgent(env.observation_dim, env.action_dim, device=device, cfg=SACConfig())
    agent.load(args.model_path)

    rewards = []
    lengths = []
    successes = 0
    collisions = 0
    saved_traj = None
    saved_headings = None
    saved_lidar_ranges = None
    saved_lidar_angles = None
    saved_states = None

    for ep in range(args.episodes):
        ep_seed = args.seed + ep * args.episode_seed_stride
        obs = env.reset(seed=ep_seed)
        done = False
        ep_reward = 0.0
        ep_len = 0
        trajectory = [env.robot_pos.copy()]
        headings = [env.robot_theta]
        ranges0, angles0 = env.lidar_for_visualization()
        lidar_ranges = [ranges0]
        lidar_angles = [angles0]
        states = [env.render()]
        info = None

        if args.print_episode_goals:
            print(
                f"Episode {ep:03d} | seed={ep_seed} | "
                f"start=({env.robot_pos[0]:.3f}, {env.robot_pos[1]:.3f}) | "
                f"goal=({env.goal[0]:.3f}, {env.goal[1]:.3f})"
            )

        while not done:
            action = agent.act(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            ep_reward += reward
            ep_len += 1
            trajectory.append(env.robot_pos.copy())
            headings.append(env.robot_theta)
            ranges, angles = env.lidar_for_visualization()
            lidar_ranges.append(ranges)
            lidar_angles.append(angles)
            states.append(env.render())

        rewards.append(ep_reward)
        lengths.append(ep_len)
        if info and info.get("success"):
            successes += 1
        if info and info.get("collision"):
            collisions += 1

        if args.plot and ep == 0:
            saved_traj = trajectory
            saved_headings = headings
            saved_lidar_ranges = lidar_ranges
            saved_lidar_angles = lidar_angles
            saved_states = states

    print("Evaluation Summary")
    print(f"Episodes         : {args.episodes}")
    print(f"Average Reward   : {mean(rewards):.3f}")
    print(f"Average Length   : {mean(lengths):.2f}")
    print(f"Success Rate     : {successes / args.episodes:.2%}")
    print(f"Collision Rate   : {collisions / args.episodes:.2%}")

    if args.plot and saved_traj is not None:
        if args.plot_mode == "static":
            plot_rollout_static(saved_states, saved_traj, saved_headings, saved_lidar_ranges, saved_lidar_angles)
        else:
            plot_rollout_animated(
                saved_states,
                saved_traj,
                saved_headings,
                saved_lidar_ranges,
                saved_lidar_angles,
                gif_path=args.save_gif,
                gif_fps=args.gif_fps,
            )


if __name__ == "__main__":
    main()
