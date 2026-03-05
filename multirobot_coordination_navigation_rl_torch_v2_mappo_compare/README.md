# Multi-Robot Coordination and Navigation (MAPPO vs Centralized SAC)

The project with:

- **MAPPO** implementation (primary)
- **Centralized SAC** baseline
- Side-by-side comparison script on identical evaluation seeds

## Structure

```text
multirobot_coordination_navigation_rl_torch_v2_mappo_compare/
├── train_mappo.py
├── train_sac.py
├── evaluate.py
├── compare_algorithms.py
├── requirements.txt
└── src/
    ├── env.py
    ├── mappo_agent.py
    ├── sac_agent.py
    ├── sac_networks.py
    ├── replay_buffer.py
    └── utils.py
```

## Install

```bash
cd RL_Projects/multirobot_coordination_navigation_rl_torch_v2_mappo_compare
pip install -r requirements.txt
```

## Train MAPPO

```bash
python train_mappo.py --device auto --total_steps 450000
```

High-success low-complexity MAPPO run (recommended):

```bash
python train_mappo.py \
  --device auto \
  --total_steps 450000 \
  --n_obstacles 3 \
  --goal_tolerance 0.80 \
  --min_start_goal_dist 1.0 \
  --use_curriculum \
  --min_obstacles 0 \
  --start_goal_tolerance 1.10 \
  --start_min_start_goal_dist 0.6
```

Outputs:

- `outputs/mappo/best_model.pt`
- `outputs/mappo/final_model.pt`
- `outputs/mappo/metrics.csv`

## Train SAC Baseline

```bash
python train_sac.py --device auto --total_steps 450000
```

High-success low-complexity SAC run (recommended):

```bash
python train_sac.py \
  --device auto \
  --total_steps 450000 \
  --n_obstacles 3 \
  --goal_tolerance 0.80 \
  --min_start_goal_dist 1.0 \
  --use_curriculum \
  --min_obstacles 0 \
  --start_goal_tolerance 1.10 \
  --start_min_start_goal_dist 0.6
```

Outputs:

- `outputs/sac/best_model.pt`
- `outputs/sac/final_model.pt`
- `outputs/sac/metrics.csv`

## Evaluate one model

MAPPO:

```bash
python evaluate.py \
--algo mappo \
--model_path outputs/mappo/best_model.pt \
--episodes 30 --device auto \
--n_robot 2
```

SAC:

```bash
python evaluate.py \
--algo sac \
--model_path outputs/sac/best_model.pt \ 
--episodes 30 --device auto \
--n_robot 2

```

## Compare MAPPO vs SAC

```bash
python compare_algorithms.py \
  --mappo_model outputs/mappo/best_model.pt \
  --sac_model outputs/sac/best_model.pt \
  --episodes 50 \
  --device auto
```

Comparison outputs:

- `outputs/compare/episodes_mappo.csv`
- `outputs/compare/episodes_sac.csv`
- `outputs/compare/summary.csv`

