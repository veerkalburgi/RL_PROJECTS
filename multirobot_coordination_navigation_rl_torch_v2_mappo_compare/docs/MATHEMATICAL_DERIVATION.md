# Mathematical Derivation: Multi-Robot Coordination and Navigation (MAPPO vs Centralized SAC)

This document gives the full mathematical formulation used by the project:

- `RL_Projects/multirobot_coordination_navigation_rl_torch_v2_mappo_compare`

It matches the implemented environment and training pipelines (`train_mappo.py`, `train_sac.py`, `src/env.py`, `src/mappo_agent.py`, `src/sac_agent.py`).

## 1. Problem Setup

We model a cooperative multi-agent Markov game with homogeneous robots.

- Number of robots: `N`
- Continuous world: square `[0, W] \times [0, W]`
- Obstacles: circles $$`\mathcal{O} = \{(c_k, r_k)\}_{k=1}^{K}`$$
- Robot `i` state at time `t`: position $$`p_i^t \in \mathbb{R}^2`$$, heading $$`\theta_i^t \in [-\pi,\pi]`$$
- Goal for robot $$`i`: `g_i \in \mathbb{R}^2`$$
- Action per robot: $$`a_i^t = [a_{i,lin}^t, a_{i,ang}^t] \in [-1,1]^2`$$

Joint action/state:
$$
a^t = (a_1^t,\dots,a_N^t),\quad s^t = (p_1^t,\theta_1^t,\dots,p_N^t,\theta_N^t,\mathcal{O},g_1,\dots,g_N).
$$

Team reward is shared (fully cooperative):
$$
r_t = r(s_t, a_t, s_{t+1}).
$$

## 2. Environment Dynamics (Implemented)

For robot `i`, before safety projection:

1. Convert normalized commands
$$
\nu_i^t = \frac{a_{i,lin}^t + 1}{2} \in [0,1],
\quad
\omega_i^{cmd,t} = a_{i,ang}^t \in [-1,1].
$$

2. Desired heading blend:
- Goal heading:
$$
\phi_i^{goal,t} = \operatorname{atan2}(g_{i,y}-p_{i,y}^t,\, g_{i,x}-p_{i,x}^t).
$$
- Avoidance heading from repulsion vector $$`v_i^{avoid,t}`$$ (robot-robot + obstacle + LiDAR):
$$
\phi_i^{avoid,t} = \operatorname{atan2}(v_{i,y}^{avoid,t}, v_{i,x}^{avoid,t}).
$$
- Blended angle by weighted unit vectors:
$$
\phi_i^{blend,t} = \operatorname{atan2}(w_g\sin\phi_i^{goal,t}+w_a\sin\phi_i^{avoid,t},\, w_g\cos\phi_i^{goal,t}+w_a\cos\phi_i^{avoid,t}).
$$

3. Heading error and commanded angular speed:
$$
e_i^t = \operatorname{wrap}(\phi_i^{blend,t}-\theta_i^t),
$$
$$
\omega_i^t = \omega_{max}\,\operatorname{clip}\left(0.75\,\omega_i^{cmd,t}+0.25\frac{e_i^t}{\pi},\,-1,1\right).
$$

4. Linear speed gate by heading and goal-distance scaling:
$$
\alpha_i^t = \max(0,\cos e_i^t),
\quad
\beta_i^t = \operatorname{clip}\left(\frac{\|g_i-p_i^t\|}{d_0},\,\beta_{min},1\right),
$$
$$
v_i^t = \nu_i^t\,v_{max}\,\alpha_i^t\,\beta_i^t.
$$

5. Kinematic step:
$$
\theta_i^{t+1,*} = \operatorname{wrap}(\theta_i^t + \omega_i^t\,\Delta t),
$$
$$
\tilde p_i^{t+1} = p_i^t + v_i^t\Delta t\begin{bmatrix}\cos\theta_i^{t+1,*}\\ \sin\theta_i^{t+1,*}\end{bmatrix}.
$$

6. Safety projection:
- Candidate projected along segment $$`p_i^t \to \tilde p_i^{t+1}`$$ with fractions $$`\{1,0.8,0.6,0.45,0.3,0.2,0.1,0\}`$$.
- Accept first point satisfying:
  - in-bounds,
  - obstacle clearance,
  - inter-robot minimum separation.

This enforces collision-free interaction up to numerical tolerance.

## 3. LiDAR 1D Ray Model

Each robot has `M` rays, relative angles $$`\alpha_m`$$ evenly spaced on $$`[-\pi,\pi]`$$.
World ray direction for robot `i`:
$$
d_{i,m}^t = [\cos(\theta_i^t+\alpha_m),\sin(\theta_i^t+\alpha_m)]^\top.
$$

Ray distance is
$$
\rho_{i,m}^t = \min\{\text{first positive intersection with walls or obstacle discs},\, R_{max}\}.
$$

Normalized LiDAR observation:
$$
\bar\rho_{i,m}^t = \rho_{i,m}^t / R_{max} \in [0,1].
$$

LiDAR repulsion term adds to avoidance vector:
$$
v_{i,\text{lidar}}^{avoid,t} = -\sum_{m=1}^M \kappa\left(\frac{R_{max}-\rho_{i,m}^t}{R_{max}}\right)^2 d_{i,m}^t.
$$

## 4. Reward Function

Let:
$$
D_i^t = \|p_i^t-g_i\|,
\quad
\Delta D_i^t = D_i^t - D_i^{t+1}.
$$

Episode reward at step `t` (team shared):
$$
r_t = r_{prog}+r_{goal}+r_{complete}+r_{time}+r_{intervention}+r_{prox}+r_{coll}+r_{stagnation}+r_{timeout}.
$$

Implemented terms (conceptually):

- Progress:
$$
r_{prog} = c_p\sum_{i=1}^N \operatorname{clip}(\Delta D_i^t,\Delta_{min},\Delta_{max}).$$

- Newly reached goals:
$$
r_{goal} = c_g\sum_{i=1}^N \mathbf{1}[D_i^{t+1}\le\epsilon_g \wedge \text{not reached before}].$$

- Completion bonus:
$$
r_{complete}=c_c\,\mathbf{1}[\forall i,\ D_i^{t+1}\le\epsilon_g].$$

- Time penalty for unfinished robots:
$$
r_{time} = -c_t\sum_{i=1}^N \mathbf{1}[\text{robot }i\text{ not reached}].$$

- Safety intervention penalty:
$$
r_{intervention} = -c_I\sum_{i=1}^N \mathbf{1}[\text{projection intervened on }i].$$

- Proximity penalties (robot-robot and robot-obstacle clearances).

- Hard collision penalty:
$$
r_{coll} = -c_{coll}\sum_{i=1}^N \mathbf{1}[\text{collision for }i].$$

- Stagnation/timeout penalties as implemented.

## 5. Observation Model

Per-robot local observation $$`o_i^t`$$ is concatenation of:

1. Self kinematics: normalized position, heading sine/cosine, recent linear/angular velocity.
2. Goal features: relative vector, normalized distance, heading error.
3. Neighbor features: nearest-robot relative features and clearances.
4. Obstacle features: nearest-obstacle relative features and clearances.
5. Episode/reached flags.
6. LiDAR vector $$`\bar\rho_i^t \in [0,1]^M`$$.

Joint observation tensor:
$$
O_t \in \mathbb{R}^{N\times d_o}.
$$
Global observation for centralized critics:
$$
\hat o_t = \operatorname{vec}(O_t) \in \mathbb{R}^{N d_o}.
$$

## 6. MAPPO Derivation (Primary)

### 6.1 Shared policy and centralized value

All agents share actor $$`\pi_\theta(a_i|o_i)`$$ and use centralized value $$`V_\psi(\hat o)`$$.

Actor outputs Gaussian in pre-squash space:
$$
\nu_i \sim \mathcal{N}(\mu_\theta(o_i),\sigma_\theta),\quad a_i=\tanh(\nu_i).
$$

Tanh-squashed log-probability used in code:
$$
\log\pi_\theta(a_i|o_i)=\log\mathcal{N}(\nu_i;\mu_\theta,\sigma_\theta)-\sum_j\log(1-a_{i,j}^2+\varepsilon),
$$
with $$`\nu_i = \operatorname{atanh}(a_i)`$$ during update.

### 6.2 Advantage estimation (GAE)

With shared team reward and centralized value:
$$
\delta_t = r_t + \gamma(1-d_t)V_\psi(\hat o_{t+1}) - V_\psi(\hat o_t),
$$
$$
A_t = \delta_t + \gamma\lambda(1-d_t)A_{t+1},
$$
$$
R_t = A_t + V_\psi(\hat o_t).
$$
Advantages are normalized before optimization.

### 6.3 PPO clipped objective

Per-agent ratio:
$$
\rho_{t,i}(\theta)=\exp\left(\log\pi_\theta(a_{t,i}|o_{t,i})-\log\pi_{\theta_{old}}(a_{t,i}|o_{t,i})\right).
$$

Surrogate:
$$
L_t^{CLIP}(\theta)=\frac{1}{N}\sum_{i=1}^N
\min\left(\rho_{t,i}A_t,\operatorname{clip}(\rho_{t,i},1-\epsilon,1+\epsilon)A_t\right).
$$

Actor loss minimized:
$$
\mathcal{L}_{actor} = -\mathbb{E}[L_t^{CLIP}] - c_H\,\mathbb{E}[\mathcal{H}(\pi_\theta)].
$$

Value loss:
$$
\mathcal{L}_{value}=\mathbb{E}\left[(V_\psi(\hat o_t)-R_t)^2\right].
$$

Total optimization (implemented with separate optimizers):
$$
\min_\theta \mathcal{L}_{actor},\quad \min_\psi c_V\mathcal{L}_{value}.
$$

### 6.4 Gradient updates

Actor step:
$$
\theta \leftarrow \theta - \eta_\pi \nabla_\theta \mathcal{L}_{actor}
$$
with gradient clipping.

Critic step:
$$
\psi \leftarrow \psi - \eta_V \nabla_\psi \left(c_V\mathcal{L}_{value}\right)
$$
with gradient clipping.

## 7. Centralized SAC Derivation (Baseline)

### 7.1 Architecture

- Shared actor for each robot: $$`\pi_\theta(a_i|o_i)`$$.
- Centralized Q-function $$`Q_\phi(\hat o, \hat a)`$$ with
$$
\hat o = \operatorname{vec}(O),\quad \hat a = \operatorname{vec}(A).
$$

### 7.2 Bellman target

For replay tuple $$`(O_t, A_t, r_t, O_{t+1}, d_t)`$$:
$$
Y_t = r_t + \gamma(1-d_t)\left(Q_{\bar\phi}(\hat o_{t+1},\hat a'_{t+1}) - \alpha\,\bar{\log\pi}_{t+1}\right),
$$
where
$$
\hat a'_{t+1}=\operatorname{vec}(a'_{1},\dots,a'_{N}),\quad a'_i\sim \pi_\theta(\cdot|o'_{i}),
$$
$$
\bar{\log\pi}_{t+1} = \frac{1}{N}\sum_{i=1}^{N}\log\pi_\theta(a'_i|o'_i).
$$

### 7.3 Critic loss
$$
\mathcal{L}_Q(\phi)=\mathbb{E}\left[\left(Q_\phi(\hat o_t,\hat a_t)-Y_t\right)^2\right].
$$

### 7.4 Actor loss
$$
\mathcal{L}_\pi(\theta)=\mathbb{E}\left[\alpha\,\bar{\log\pi}_t - Q_\phi(\hat o_t,\hat a_t^{\pi})\right].
$$

### 7.5 Temperature loss
$$
\mathcal{L}_\alpha = -\mathbb{E}\left[\log\alpha\,\left(\bar{\log\pi}_t + \mathcal{H}_{target}\right)\right].
$$

### 7.6 Target network update
$$
\bar\phi \leftarrow (1-\tau)\bar\phi + \tau\phi.
$$
(Actor target exists in code but critic target drives Bellman backup.)

## 8. Evaluation Metrics

Over `E` episodes:

- Average reward:
$$
\text{AvgReward}=\frac{1}{E}\sum_{e=1}^{E}\sum_{t=0}^{T_e-1}r_t^{(e)}.
$$

- Average length:
$$
\text{AvgLength}=\frac{1}{E}\sum_{e=1}^{E}T_e.
$$

- All-reached rate:
$$
\text{AllReachedRate}=\frac{1}{E}\sum_{e=1}^{E}\mathbf{1}[\text{all robots reached goals in episode }e].
$$

- Mean collisions per episode:
$$
\text{MeanCollisions}=\frac{1}{E}\sum_{e=1}^{E}C_e.
$$

Training selects best checkpoint by:
$$
\text{Score}=\text{AllReachedRate} - 0.05\times \text{MeanCollisions}.
$$

## 9. Why Lower-Complexity Curriculum Improves Success

Let $$`\mathcal{D}(t)`$$ denote environment difficulty schedule. Early training uses easier settings:

- fewer obstacles,
- larger goal tolerance,
- shorter start-goal distances.

This increases probability of successful trajectories and positive advantages early:
$$
\mathbb{P}(\text{success} \mid \mathcal{D}_{easy}) > \mathbb{P}(\text{success} \mid \mathcal{D}_{hard}),
$$
which improves signal-to-noise in $$`A_t`$$  (MAPPO) and target-Q quality (SAC replay), giving faster policy improvement.

## 10. Assumptions and Scope

- Dynamics are simplified planar kinematics, not rigid-body dynamics.
- Safety projection modifies commanded actions; this is part of environment transition.
- Shared team reward defines a fully cooperative objective.
- Derivations match implementation choices (including tanh-squash log-prob and centralized critics).
