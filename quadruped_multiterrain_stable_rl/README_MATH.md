# Multi‑Terrain Stable Quadruped Locomotion — Mathematical Formulation

This document summarizes the **current** environment dynamics, observation/action spaces, reward, and PPO objective used in `quadruped_multiterrain_stable_rl`.

## 1. Markov Decision Process

We model locomotion as an MDP:

- State: $s_t \in \mathcal{S}$ (full simulator state, not fully observed)
- Observation: $o_t \in \mathcal{O}$
- Action: $a_t \in \mathcal{A}$
- Transition: $s_{t+1} \sim P(\cdot\mid s_t, a_t)$
- Reward: $r_t = r(s_t, a_t)$
- Objective: maximize discounted return

$$
J(\pi) = \mathbb{E}_\pi\Big[\sum_{t=0}^\infty \gamma^t r_t\Big]
$$

## 2. Observation and Action Spaces

**Observation** is a stacked vector (per robot):

$$
 o_t = [h_t,\; \mathbf{v}_t,\; \boldsymbol{\omega}_t,\; \boldsymbol{\phi}_t,\; \mathbf{q}_t,\; \dot{\mathbf{q}}_t]
$$

Where:
- $h_t$ = base height
- $\mathbf{v}_t \in \mathbb{R}^3$ = base linear velocity (world frame)
- $\boldsymbol{\omega}_t \in \mathbb{R}^3$ = base angular velocity (world frame)
- $\boldsymbol{\phi}_t = [\text{roll},\text{pitch},\text{yaw}]$
- $\mathbf{q}_t \in \mathbb{R}^{12}$ = joint positions (Laikago)
- $\dot{\mathbf{q}}_t \in \mathbb{R}^{12}$ = joint velocities

**Observation dimension**:

$$
|o_t| = 1 + 3 + 3 + 3 + 2\,\text{action\_dim}
$$

**Action** is a bounded joint‑target offset:

$$
 a_t \in [-1, 1]^{12}
$$

The commanded joint target is:

$$
 \mathbf{q}_t^{\text{target}} = \mathbf{q}^{\text{default}} + \alpha a_t
$$

with scale $\alpha = \texttt{action\_scale}$. Actions are applied via **position control** for `action_repeat` physics steps.

## 3. Terrain Model

Terrain is a tiled heightfield. Each tile is sampled from:

$$
\mathcal{T} = \{\text{flat},\;\text{rough},\;\text{slope},\;\text{steps}\}
$$

Tiles are randomized per reset when `terrain_randomize=True`. The heightfield uses `terrain_height_scale` and `terrain_cells_per_tile` to define resolution.

**Friction randomization** (per reset):

$$
\mu \sim \mathcal{U}(\mu_{\min}, \mu_{\max})
$$

with $(\mu_{\min},\mu_{\max})=\texttt{friction\_range}$.

## 4. Reset Randomization

For each agent, we randomize initial pose when `random_start=True`:

- $x,y \sim \mathcal{U}(-\texttt{start\_xy\_range},\;\texttt{start\_xy\_range})$
- $\psi \sim \mathcal{U}(-\texttt{start\_yaw\_range},\;\texttt{start\_yaw\_range})$
- Base height is offset by the local terrain height

The base orientation is initialized with roll $= \pi/2$, pitch $=0$, yaw $=\psi$ (current implementation).

## 5. Reward Function (Stable Locomotion)

Let:

- $\mathbf{v}=[v_x,v_y,v_z]$ = base linear velocity (world frame)
- $\psi$ = yaw
- $\omega_z$ = yaw rate
- $\phi_r, \phi_p$ = roll, pitch
- $h$ = base height
- $h^*$ = target height

We project velocity into the robot heading:

$$
 v_{\text{fwd}} = \cos\psi\, v_x + \sin\psi\, v_y
$$
$$
 v_{\text{lat}} = \big| -\sin\psi\, v_x + \cos\psi\, v_y \big|
$$

Define penalties:

$$
\text{tilt} = |\phi_r| + |\phi_p|, \qquad
\Delta h = |h - h^*|, \qquad
p_a = \frac{1}{12}\sum_i a_{t,i}^2
$$

A speed‑tracking term encourages a target forward speed $v^*$:

$$
\text{track} = \text{clip}(1 - |v_{\text{fwd}} - v^*|,\; -1,\; 1)
$$

Total penalty (clipped):

$$
P = \text{clip}(w_l v_{\text{lat}} + w_y |\omega_z| + w_t\,\text{tilt} + w_h\,\Delta h + w_a p_a,\; 0,\; P_{\max})
$$

Reward:

$$
\begin{aligned}
 r_t = \text{scale} \Big(& b_0 + b_s + w_f\,\max(v_{\text{fwd}},0) + 0.3\,\text{track} - P \Big)
\end{aligned}
$$

Where (from config):
- $w_f$ = `forward_weight`
- $w_l$ = `lateral_weight`
- $w_y$ = `yaw_rate_weight`
- $w_t$ = `tilt_weight`
- $w_h$ = `height_weight`
- $w_a$ = `action_weight`
- $b_s$ = `survival_bonus`
- $b_0$ = `reward_offset`
- $v^*$ = `target_vx`
- $P_{\max}$ = `max_penalty`
- `scale` = `reward_scale`

## 6. Termination

Episode terminates if any condition is true:

$$
 h < h_{\min}\quad \text{or}\quad |\phi_r| > \phi_{\max}^r\quad \text{or}\quad |\phi_p| > \phi_{\max}^p\quad \text{or}\quad t \geq T_{\max}
$$

where $T_{\max} = \texttt{episode\_steps}$.

## 7. PPO Objective

Policy $\pi_\theta$ is trained with PPO. The clipped surrogate objective is:

$$
L^{\text{CLIP}}(\theta) = \mathbb{E}_t\big[\min(r_t(\theta)\hat{A}_t,\;\text{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat{A}_t)\big]
$$

with ratio:

$$
 r_t(\theta) = \frac{\pi_\theta(a_t|o_t)}{\pi_{\theta_{\text{old}}}(a_t|o_t)}
$$

The full loss:

$$
\mathcal{L} = -L^{\text{CLIP}} + c_v\,\mathcal{L}_\text{value} - c_e\,\mathcal{H}(\pi_\theta)
$$

where:

$$
\mathcal{L}_\text{value} = \mathbb{E}_t[(V_\theta(o_t)-\hat{R}_t)^2]
$$

and $\mathcal{H}$ is policy entropy.

## 8. Notes

- Reward weights, speed target, and termination thresholds are exposed in `EnvConfig`.
- The formulation is designed to prioritize **stability** with forward progress while regularizing lateral drift, yawing, tilt, height deviation, and action magnitude.
