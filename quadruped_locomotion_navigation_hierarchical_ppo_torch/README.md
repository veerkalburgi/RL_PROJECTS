# Quadruped Locomotion + Navigation using Hierarchical PPO (PyTorch)

This project implements **Hierarchical PPO** for quadruped locomotion and navigation.

- **Manager policy (high level)**: can be learned or heuristic.  
Default mode uses a heuristic manager for higher stability.
- **Worker policy (low level)**: outputs locomotion controls each step (gait + residual control).
- Final action to environment is a composition of manager command and worker residual control.

## Project Structure

```text
quadruped_locomotion_navigation_hierarchical_ppo_torch/
├── train.py
├── evaluate.py
├── run_high_success.py
├── requirements.txt
├── README.md
├── presets/
│   └── high_success.json
└── src/
    ├── env.py
    ├── hier_ppo.py
    ├── utils.py
    └── __init__.py
```

## Install

```bash
cd RL_Projects/quadruped_locomotion_navigation_hierarchical_ppo_torch
pip install -r requirements.txt
```

## Train

```bash
python train.py --device auto
```

High-success training flags:

```bash
python train.py \
  --device auto \
  --use_curriculum \
  --manager_mode heuristic \
  --high_level_interval 4 \
  --manager_guidance_start 0.70 \
  --manager_guidance_end 0.25
```

```bash
python train.py \
  --device auto \
  --total_steps 450000 \
  --n_obstacles 3 \
  --use_curriculum 


Outputs:

- `outputs/quadruped_hier_ppo/best_manager.pt`
- `outputs/quadruped_hier_ppo/best_worker.pt`
- `outputs/quadruped_hier_ppo/final_manager.pt`
- `outputs/quadruped_hier_ppo/final_worker.pt`
- `outputs/quadruped_hier_ppo/metrics.csv`

## High-Success Two-Stage Launcher

Easy curriculum first, then harder fine-tune:

```bash
python run_high_success.py --device auto
```

Artifacts:

- `outputs_high_success/stage1_easy/quadruped_hier_ppo/...`
- `outputs_high_success/stage2_hard_finetune/quadruped_hier_ppo/...`

## Evaluate

```bash
python evaluate.py \
  --worker_model outputs/quadruped_hier_ppo/best_worker.pt \
  --episodes 20 \
  --manager_mode heuristic \
  --high_level_interval 4 \
  --device auto
```

If you want to evaluate with learned manager instead:

```bash
python evaluate.py \
  --manager_mode learned \
  --manager_model outputs/quadruped_hier_ppo/best_manager.pt \
  --worker_model outputs/quadruped_hier_ppo/best_worker.pt \
  --episodes 20 \
  --device auto
```

With visualization:

```bash
python evaluate.py \
  --manager_model outputs/quadruped_hier_ppo/best_manager.pt \
  --worker_model outputs/quadruped_hier_ppo/best_worker.pt \
  --episodes 10 \
  --plot --plot_mode animate --save_gif rollout.gif \
  --device auto
```


