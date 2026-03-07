from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Normal


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int):
        super().__init__()
        self.actor_body = MLP(obs_dim, hidden_dim, hidden_dim)
        self.actor_mu = nn.Linear(hidden_dim, action_dim)
        self.actor_log_std = nn.Parameter(torch.zeros(action_dim))
        self.critic = MLP(obs_dim, hidden_dim, 1)

    def policy_dist(self, obs: torch.Tensor) -> tuple[Normal, torch.Tensor, torch.Tensor]:
        h = self.actor_body(obs)
        mu = self.actor_mu(h)
        log_std = torch.clamp(self.actor_log_std, -4.0, 1.0).expand_as(mu)
        std = log_std.exp()
        dist = Normal(mu, std)
        return dist, mu, std

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs)


@dataclass
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.005
    vf_coef: float = 0.5
    lr: float = 3e-4
    hidden_dim: int = 256
    update_epochs: int = 8
    minibatch_size: int = 256
    max_grad_norm: float = 0.5


class RolloutBuffer:
    def __init__(self):
        self.obs = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.dones = []
        self.values = []

    def add(self, obs, action, log_prob, reward, done, value) -> None:
        self.obs.append(np.asarray(obs, dtype=np.float32))
        self.actions.append(np.asarray(action, dtype=np.float32))
        self.log_probs.append(np.asarray(log_prob, dtype=np.float32))
        self.rewards.append(float(reward))
        self.dones.append(float(done))
        self.values.append(float(value))

    def __len__(self) -> int:
        return len(self.rewards)

    def clear(self) -> None:
        self.obs.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.dones.clear()
        self.values.clear()


class PPOPolicy:
    def __init__(self, obs_dim: int, action_dim: int, device: torch.device, cfg: PPOConfig | None = None):
        self.cfg = cfg or PPOConfig()
        self.device = device
        self.model = ActorCritic(obs_dim, action_dim, hidden_dim=self.cfg.hidden_dim).to(device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)

    def _squashed_log_prob(self, dist: Normal, pre_tanh: torch.Tensor, action_tanh: torch.Tensor) -> torch.Tensor:
        lp = dist.log_prob(pre_tanh) - torch.log(1.0 - action_tanh.pow(2) + 1e-6)
        return lp.sum(dim=-1)

    @torch.no_grad()
    def act(self, obs_np: np.ndarray, deterministic: bool = False) -> tuple[np.ndarray, float, float]:
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        dist, mu, _ = self.model.policy_dist(obs)
        pre_tanh = mu if deterministic else dist.rsample()
        action = torch.tanh(pre_tanh)
        log_prob = self._squashed_log_prob(dist, pre_tanh, action)
        value = self.model.value(obs).squeeze(-1)
        return (
            action.squeeze(0).cpu().numpy().astype(np.float32),
            float(log_prob.item()),
            float(value.item()),
        )

    def value(self, obs_np: np.ndarray) -> float:
        with torch.no_grad():
            obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
            return float(self.model.value(obs).item())

    def update(self, buffer: RolloutBuffer, next_value: float) -> dict[str, float]:
        T = len(buffer)
        if T == 0:
            return {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0}

        rewards = np.asarray(buffer.rewards, dtype=np.float32)
        dones = np.asarray(buffer.dones, dtype=np.float32)
        values = np.asarray(buffer.values, dtype=np.float32)

        advantages = np.zeros((T,), dtype=np.float32)
        gae = 0.0
        for t in reversed(range(T)):
            next_v = next_value if t == T - 1 else values[t + 1]
            mask = 1.0 - dones[t]
            delta = rewards[t] + self.cfg.gamma * mask * next_v - values[t]
            gae = delta + self.cfg.gamma * self.cfg.gae_lambda * mask * gae
            advantages[t] = gae

        returns = advantages + values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        obs_t = torch.as_tensor(np.asarray(buffer.obs, dtype=np.float32), device=self.device)
        actions_t = torch.as_tensor(np.asarray(buffer.actions, dtype=np.float32), device=self.device)
        old_logp_t = torch.as_tensor(np.asarray(buffer.log_probs, dtype=np.float32), device=self.device)
        adv_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)

        idx_all = np.arange(T)
        actor_losses = []
        critic_losses = []
        entropies = []

        for _ in range(self.cfg.update_epochs):
            np.random.shuffle(idx_all)
            for start in range(0, T, self.cfg.minibatch_size):
                idx = idx_all[start : start + self.cfg.minibatch_size]

                mb_obs = obs_t[idx]
                mb_actions = actions_t[idx].clamp(-1.0 + 1e-6, 1.0 - 1e-6)
                mb_old_logp = old_logp_t[idx]
                mb_adv = adv_t[idx]
                mb_ret = ret_t[idx]

                dist, _, _ = self.model.policy_dist(mb_obs)
                pre_tanh = torch.atanh(mb_actions)
                new_logp = self._squashed_log_prob(dist, pre_tanh, mb_actions)
                entropy = dist.entropy().sum(dim=-1)
                value = self.model.value(mb_obs).squeeze(-1)

                ratio = torch.exp(new_logp - mb_old_logp)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * mb_adv

                actor_loss = -torch.min(surr1, surr2).mean() - self.cfg.ent_coef * entropy.mean()
                critic_loss = F.mse_loss(value, mb_ret)
                loss = actor_loss + self.cfg.vf_coef * critic_loss

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.opt.step()

                actor_losses.append(float(actor_loss.item()))
                critic_losses.append(float(critic_loss.item()))
                entropies.append(float(entropy.mean().item()))

        return {
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
            "critic_loss": float(np.mean(critic_losses)) if critic_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
        }

    def save(self, path: str) -> None:
        torch.save({"model": self.model.state_dict(), "opt": self.opt.state_dict(), "cfg": self.cfg.__dict__}, path)

    def load(self, path: str, weights_only: bool = False) -> None:
        payload = torch.load(path, map_location=self.device)
        self.model.load_state_dict(payload["model"])
        if not weights_only and "opt" in payload:
            self.opt.load_state_dict(payload["opt"])
