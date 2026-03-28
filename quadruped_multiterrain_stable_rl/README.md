# Multi‑Terrain Stable Locomotion (PyBullet, PPO)

This project trains a quadruped (Laikago) for **stable, balanced walking** over multiple terrains using PPO in PyBullet.

## Why PPO?
PPO is a strong baseline for continuous control. It is stable, sample‑efficient, and easy to tune for locomotion tasks.

## Setup

```bash
pip install -r requirements.txt
```

## Train

```bash
python train.py --num_agents 8 --rollout_steps 512 --total_updates 10000 --no_render --terrain_randomize --device mps
```





Disable pushes and friction randomization if you want an easier training setup:

```bash
python train.py --push_disable --friction_disable --no_render
```

## Evaluate

```bash
python evaluate.py --checkpoint outputs/20260325_144637/ppo_multiterrain_10000.pt --render



```


## Files

- `src/env.py`: multi‑terrain environment with stability rewards
- `src/ppo_agent.py`: PPO implementation
- `train.py`: training loop
- `evaluate.py`: evaluation
