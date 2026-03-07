# Mathematical Expressions: Quadruped Locomotion + Navigation (Hierarchical PPO)

Project: `RL_Projects/quadruped_locomotion_navigation_hierarchical_ppo_torch`

This document summarizes the mathematical formulation implemented in `src/env.py`, `src/hier_ppo.py`, and `train.py`.

## 1. Hierarchical Setup

At environment step `t`:

- Full environment observation: $`o_t \in \mathbb{R}^{20}`$
- Manager observation (navigation subset): $`o_t^M = o_t[0:11] \in \mathbb{R}^{11}`$
- Worker observation: $`o_t^W = [o_t, c_t] \in \mathbb{R}^{22}`$, where $`c_t \in \mathbb{R}^2`$ is the manager command.

Manager acts every `H` steps ($`H = high_level_interval`$):

$$
c_k \sim \pi_M(\cdot \mid o_k^M), \quad k = 0,1,2,\dots
$$

Worker acts every step:

$$
w_t \sim \pi_W(\cdot \mid o_t^W), \quad w_t \in [-1,1]^7
$$

## 2. Manager Guidance Blend

When using learned manager with heuristic guidance:

$$
\tilde{c}_t = (1-\alpha_t)c_t + \alpha_t g(o_t), \quad \tilde{c}_t \in [-1,1]^2
$$

where $`g(o_t)`$ is the heuristic manager command and:

$$
\alpha_t = \alpha_{start} + p_t(\alpha_{end}-\alpha_{start}), \quad
p_t = \min\left(1,\frac{t}{T_{decay}}\right)
$$

## 3. Manager-Worker Action Composition

Manager command: $`\tilde{c}_t = [\tilde{c}_t^{fwd}, \tilde{c}_t^{turn}]`$

Worker action:

$$
w_t = [w_t^{fwd}, w_t^{turn}, w_t^{freq}, w_t^{FL}, w_t^{FR}, w_t^{RL}, w_t^{RR}]
$$

Forward fusion:

$$
m_t^{fwd} = \frac{\tilde{c}_t^{fwd}+1}{2}, \quad
u_t^{fwd} = \frac{w_t^{fwd}+1}{2}
$$

$$
\hat{f}_t = \operatorname{clip}(0.9\,m_t^{fwd} + 0.1\,u_t^{fwd},\,0,\,1)
$$

$$
a_t^{fwd} = 2\hat{f}_t - 1
$$

Turn fusion:

$$
a_t^{turn} = \operatorname{clip}(0.9\,\tilde{c}_t^{turn} + 0.1\,w_t^{turn},\,-1,\,1)
$$

Final environment action:

$$
a_t = [a_t^{fwd},\,a_t^{turn},\,w_t^{freq},\,w_t^{FL},\,w_t^{FR},\,w_t^{RL},\,w_t^{RR}] \in [-1,1]^7
$$

## 4. Environment Dynamics and Gait Terms

Gait frequency mapping:

$$
f_t = \frac{a_t^{freq}+1}{2}(f_{max}-f_{min}) + f_{min}
$$

Phase update for each leg $`i \in \{FL,FR,RL,RR\}`$:

$$
\phi_{t+1}^i = \operatorname{mod}\left(\phi_t^i + 2\pi f_t\Delta t + 0.20\,a_t^i,\;2\pi\right)
$$

Gait quality:

$$
\text{diag\_sync}=\frac{1}{2}\left[(1+\cos(\phi^{FL}-\phi^{RR})) + (1+\cos(\phi^{FR}-\phi^{RL}))\right]
$$

$$
\text{lr\_anti}=\frac{1}{2}\left[(1-\cos(\phi^{FL}-\phi^{FR})) + (1-\cos(\phi^{RL}-\phi^{RR}))\right]
$$

$$
g_t=\operatorname{clip}\left(\frac{\text{diag\_sync}+\text{lr\_anti}}{2},\,0,\,1\right)
$$

Support ratio:

$$
s_t=\operatorname{clip}\left(\frac{1}{4}\sum_i \mathbf{1}[\sin(\phi_t^i)>0],\,0,\,1\right)
$$

Nearest obstacle clearance:

$$
\kappa_t = \min_j\left(\|p_t-o_j\|-(r_j+r_{robot})\right)
$$

Heading error to desired heading:

$$
e_t = \operatorname{wrap}(\psi_t^{des}-\theta_t)
$$

Velocity model:

$$
v_t = \frac{a_t^{fwd}+1}{2}\;v_{max}\;(0.3+0.7g_t)(0.35+0.65s_t)\max(0,\cos e_t)\operatorname{clip}\!\left(\frac{d_{t-1}}{1.8},0.2,1\right)\operatorname{clip}\!\left(\frac{\kappa_t+0.25}{1.2},0.15,1\right)
$$

$$
\omega_t = \operatorname{clip}(0.7a_t^{turn}+0.3\operatorname{clip}(e_t/\pi,-1,1),-1,1)\,\omega_{max}
$$

Pose integration:

$$
\theta_{t+1} = \operatorname{wrap}(\theta_t+\omega_t\Delta t), \quad
p_{t+1}=p_t+\Delta t\,v_t[\cos\theta_{t+1},\sin\theta_{t+1}]^\top
$$

## 5. Task Reward (Worker Reward)

Distance to goal:

$$
d_t = \|p_t-g\|, \quad \Delta d_t = d_{t-1}-d_t
$$

Per-step reward:

$$
r_t =
8\Delta d_t
+0.45\cos(e_t)
+0.15g_t
-0.008
-0.08\,\mathbf{1}[s_t<0.30]
-0.45\max(0,0.80-\kappa_t)
$$

Terminal bonuses/penalties:

- Collision: $`r_t \leftarrow r_t - 10`$
- Success $(`d_t \le r_{goal}`): `r_t \leftarrow r_t + 15`$
- Timeout $(`t \ge T_{max}`): `r_t \leftarrow r_t - 1`$

## 6. Manager Temporal-Abstraction Reward

Over each manager interval $`\mathcal{I}_k`$ (length up to `H`):

$$
R_k^{sum}=\sum_{t\in\mathcal{I}_k} r_t,\quad
P_k=\sum_{t\in\mathcal{I}_k}(d_t-d_{t+1}),\quad
H_k=\sum_{t\in\mathcal{I}_k}\cos(\pi\,h_{t+1})
$$

where $`h_t`$ is normalized heading error observation $(`obs[3]` in code)$.  
Manager reward used for PPO update:

$$
r_k^M = R_k^{sum} + 6.0\,P_k + 0.15\,H_k
$$

## 7. PPO Objective (Both Levels)

Both manager and worker use tanh-squashed Gaussian policy:

$$
u_t \sim \mathcal{N}(\mu_\theta(s_t),\sigma_\theta),\quad a_t=\tanh(u_t)
$$

Log probability with tanh correction:

$$
\log\pi_\theta(a_t\mid s_t)=\sum_j\left[\log\mathcal{N}(u_{t,j};\mu_{t,j},\sigma_j)-\log(1-a_{t,j}^2+\epsilon)\right]
$$

GAE:

$$
\delta_t=r_t+\gamma(1-d_t)V_\phi(s_{t+1})-V_\phi(s_t)
$$

$$
A_t=\delta_t+\gamma\lambda(1-d_t)A_{t+1}
$$

$$
\hat{R}_t=A_t+V_\phi(s_t)
$$

Probability ratio:

$$
\rho_t=\exp\!\left(\log\pi_\theta(a_t\mid s_t)-\log\pi_{\theta_{old}}(a_t\mid s_t)\right)
$$

Clipped surrogate:

$$
\mathcal{L}_{clip}=\mathbb{E}\left[\min\left(\rho_tA_t,\;\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t\right)\right]
$$

Actor loss (as minimized in code):

$$
\mathcal{L}_{actor}=-\mathcal{L}_{clip}-\beta\,\mathbb{E}[\mathcal{H}(\pi_\theta(\cdot\mid s_t))]
$$

Critic loss:

$$
\mathcal{L}_{critic}=\mathbb{E}\left[(V_\phi(s_t)-\hat{R}_t)^2\right]
$$

Total loss:

$$
\mathcal{L}=\mathcal{L}_{actor}+c_v\mathcal{L}_{critic}
$$

with hyperparameters:

- $`\epsilon = clip_eps`$
- $`\beta = ent_coef`$
- $`c_v = vf_coef`$

## 8. Evaluation and Model Selection

Across `E` evaluation episodes:

$$
\text{AvgReward}=\frac{1}{E}\sum_{e=1}^{E}\sum_t r_t^{(e)},\quad
\text{SuccessRate}=\frac{1}{E}\sum_{e=1}^{E}\mathbf{1}[\text{success}_e],\quad
\text{CollisionRate}=\frac{1}{E}\sum_{e=1}^{E}\mathbf{1}[\text{collision}_e]
$$

Best-checkpoint score:

$$
\text{Score}=\text{SuccessRate}-0.15\cdot\text{CollisionRate}
$$
