# Path Planning + Obstacle Avoidance (V3: SAC + RRT* Baseline)

This is a new project version with a **classical planner baseline (RRT*)** for direct comparison against the learned SAC policy.

Project path:
- `RL_Projects/path_planning_obstacle_avoidance_rl_torch_v3_rrtstar_baseline`


## Added in V3

1. `src/rrt_star.py`
- RRT* planner implementation
- Collision-aware sampling in 2D with obstacle inflation
- Rewiring and path extraction
- Pure-pursuit-like target selection and action conversion

2. `compare_baselines.py`
- Runs **RRT*** and (optionally) **SAC** on matched episode seeds
- Outputs comparable metrics:
  - success rate
  - collision rate
  - average reward
  - average steps
  - planner timing stats

## Setup

```bash
cd RL_Projects/path_planning_obstacle_avoidance_rl_torch_v3_rrtstar_baseline
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train SAC (optional)

```bash
python train.py --device mps --total_steps 200000 --dynamic_obstacles --moving_goal --goal_motion circle
```

```bash
python train.py \
  --device mps \
  --total_steps 350000 \
  --random_steps 10000 \
  --eval_interval 5000 \
  --eval_episodes 20 \
  --dynamic_obstacles \
  --moving_goal \
  --goal_motion circle \
  --goal_speed 0.10 \
  --obstacle_speed_min 0.04 \
  --obstacle_speed_min 0.18 

 
```

## Compare: RRT* only

```bash
python compare_baselines.py \
  --episodes 30 \
  --device mps \
  --dynamic_obstacles \
  --moving_goal \
  --goal_motion circle
```

## Compare: SAC vs RRT*

```bash
python compare_baselines.py \
  --episodes 30 \
  --device mps \
  --model_path outputs/path_planning_sac/best_model.pt \
  --dynamic_obstacles \
  --moving_goal \
  --goal_motion circle
```

```bash
python compare_baselines.py \
  --episodes 30 \
  --device mps \
  --model_path outputs/path_planning_sac/best_model.pt \
  --no_dynamic_obstacles \
  --no_moving_goal 
  
```

## Evaluate with guaranteed per-episode goal randomization

Use the evaluation script with per-episode reseeding:

```bash
python evaluate.py \
  --model_path outputs/path_planning_sac/best_model.pt \
  --episodes 20 \
  --device mps \
  --episode_seed_stride 1009 \
  --print_episode_goals\
  --plot \
  --plot_mode static
```

```bash
python evaluate.py \
  --model_path outputs/path_planning_sac/best_model.pt \
  --episodes 20 \
  --device mps \
  --episode_seed_stride 1009 \
  --print_episode_goals\
  --plot \
  --plot_mode animate
```

Notes:
- `--episode_seed_stride` controls how episode seeds advance (`seed + episode_idx * stride`).
- `--print_episode_goals` prints each episode's start/goal so you can verify variation.

## Output files

Saved in `outputs/baseline_compare/` by default:

- `summary.csv` (method-level aggregates)
- `episodes_rrt_star.csv` (per-episode RRT* metrics)
- `episodes_sac.csv` (per-episode SAC metrics, if model path given)
- `run_config.txt` (env + planner settings)

## RRT* tuning flags

- `--rrt_max_iters` (default `700`)
- `--rrt_step_size` (default `0.45`)
- `--rrt_search_radius` (default `1.2`)
- `--rrt_goal_sample_rate` (default `0.2`)
- `--rrt_clearance` (default `0.06`)
- `--rrt_lookahead` (default `0.55`)
- `--rrt_replan_every` (default `1`)

## MacBook M3 quick run

```bash
python compare_baselines.py --episodes 20 --device mps --model_path outputs/path_planning_sac/best_model.pt
```
