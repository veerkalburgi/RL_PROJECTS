from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


@dataclass
class PPOConfig:
    obs_dim: int
    act_dim: int
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    rollout_steps: int = 2048
    update_epochs: int = 10
    minibatch_size: int = 256


class RunningMeanStd:
    def __init__(self, shape, device: torch.device, eps: float = 1e-4):
        self.mean = torch.zeros(shape, device=device)
        self.var = torch.ones(shape, device=device)
        self.count = torch.tensor(eps, device=device)

    def update(self, x: torch.Tensor):
        if x.numel() == 0:
            return
        x = x.float()
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        batch_count = torch.tensor(x.shape[0], device=x.device, dtype=torch.float32)
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.pow(2) * self.count * batch_count / tot_count
        new_var = m2 / tot_count
        self.mean = new_mean
        self.var = new_var
        self.count = tot_count

    def normalize(self, x: torch.Tensor, eps: float = 1e-8):
        return (x - self.mean) / torch.sqrt(self.var + eps)

    def state_dict(self):
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, state):
        device = self.mean.device
        self.mean = state["mean"].to(device)
        self.var = state["var"].to(device)
        self.count = state["count"].to(device)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
        )
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor(obs)
        value = self.critic(obs).squeeze(-1)
        std = torch.exp(self.log_std).clamp(1e-3, 2.0)
        return mean, std, value

    def get_action_and_value(self, obs: torch.Tensor):
        mean, std, value = self.forward(obs)
        dist = Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        return action, log_prob, dist.entropy().sum(-1), value

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        mean, std, value = self.forward(obs)
        dist = Normal(mean, std)
        log_prob = dist.log_prob(actions).sum(-1)
        entropy = dist.entropy().sum(-1)
        return log_prob, entropy, value


class RolloutBuffer:
    def __init__(self, obs_dim: int, act_dim: int, size: int, num_envs: int, device: torch.device):
        self.obs = torch.zeros((size, num_envs, obs_dim), device=device)
        self.actions = torch.zeros((size, num_envs, act_dim), device=device)
        self.log_probs = torch.zeros((size, num_envs), device=device)
        self.rewards = torch.zeros((size, num_envs), device=device)
        self.dones = torch.zeros((size, num_envs), device=device)
        self.values = torch.zeros((size, num_envs), device=device)
        self.ptr = 0
        self.size = size
        self.num_envs = num_envs

    def add(self, obs, action, log_prob, reward, done, value):
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.log_probs[self.ptr] = log_prob
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = done
        self.values[self.ptr] = value
        self.ptr += 1

    def compute_returns_advantages(self, last_value, gamma, gae_lambda):
        advantages = torch.zeros_like(self.rewards)
        last_gae = torch.zeros(self.num_envs, device=self.rewards.device)
        for t in reversed(range(self.size)):
            next_non_terminal = 1.0 - self.dones[t]
            next_value = last_value if t == self.size - 1 else self.values[t + 1]
            delta = self.rewards[t] + gamma * next_value * next_non_terminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae
        returns = advantages + self.values
        return advantages, returns


class PPOAgent:
    def __init__(self, cfg: PPOConfig, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.model = ActorCritic(cfg.obs_dim, cfg.act_dim).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)
        self.obs_rms = RunningMeanStd(cfg.obs_dim, device)

    def normalize_obs(self, obs: torch.Tensor, update: bool = True) -> torch.Tensor:
        if update:
            self.obs_rms.update(obs)
        return self.obs_rms.normalize(obs)

    def reset_obs_stats(self):
        self.obs_rms = RunningMeanStd(self.cfg.obs_dim, self.device)

    def update(self, buffer: RolloutBuffer, last_value: torch.Tensor):
        advantages, returns = buffer.compute_returns_advantages(last_value, self.cfg.gamma, self.cfg.gae_lambda)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        batch_size = buffer.size * buffer.num_envs
        indices = np.arange(batch_size)
        flat_obs = buffer.obs.reshape(batch_size, -1)
        flat_actions = buffer.actions.reshape(batch_size, -1)
        flat_log_probs = buffer.log_probs.reshape(batch_size)
        flat_returns = returns.reshape(batch_size)
        flat_advantages = advantages.reshape(batch_size)

        for _ in range(self.cfg.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, batch_size, self.cfg.minibatch_size):
                end = start + self.cfg.minibatch_size
                mb_idx = indices[start:end]

                obs = flat_obs[mb_idx]
                actions = flat_actions[mb_idx]
                old_log_probs = flat_log_probs[mb_idx]
                mb_advantages = flat_advantages[mb_idx]
                mb_returns = flat_returns[mb_idx]

                log_probs, entropy, values = self.model.evaluate_actions(obs, actions)
                ratio = (log_probs - old_log_probs).exp()

                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_range, 1.0 + self.cfg.clip_range) * mb_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = 0.5 * (mb_returns - values).pow(2).mean()
                entropy_loss = -entropy.mean()

                loss = policy_loss + self.cfg.vf_coef * value_loss + self.cfg.ent_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()
