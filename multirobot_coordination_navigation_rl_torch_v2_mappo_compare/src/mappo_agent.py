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
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SharedPolicy(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int):
        super().__init__()
        self.backbone = MLP(obs_dim, hidden_dim, hidden_dim)
        self.mu = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(obs)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std, -4.0, 1.0)
        std = log_std.exp().expand_as(mu)
        return mu, std


class CentralValue(nn.Module):
    def __init__(self, global_obs_dim: int, hidden_dim: int):
        super().__init__()
        self.v = MLP(global_obs_dim, hidden_dim, 1)

    def forward(self, gobs: torch.Tensor) -> torch.Tensor:
        return self.v(gobs)


@dataclass
class MAPPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    hidden_dim: int = 256
    update_epochs: int = 10
    minibatch_size: int = 256
    max_grad_norm: float = 0.5


class MAPPOAgent:
    def __init__(self, n_agents: int, obs_dim: int, action_dim: int, device: torch.device, cfg: MAPPOConfig | None = None):
        self.cfg = cfg or MAPPOConfig()
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = device
        self.global_obs_dim = n_agents * obs_dim

        self.actor = SharedPolicy(obs_dim, action_dim, hidden_dim=self.cfg.hidden_dim).to(device)
        self.critic = CentralValue(self.global_obs_dim, hidden_dim=self.cfg.hidden_dim).to(device)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.cfg.critic_lr)

    def _squashed_log_prob(self, dist: Normal, pre_tanh: torch.Tensor, action_tanh: torch.Tensor) -> torch.Tensor:
        # log pi(a) for a=tanh(u), u~N(mu,std)
        lp = dist.log_prob(pre_tanh) - torch.log(1.0 - action_tanh.pow(2) + 1e-6)
        return lp.sum(dim=-1)

    @torch.no_grad()
    def act(self, obs_np: np.ndarray, deterministic: bool = False) -> tuple[np.ndarray, np.ndarray, float]:
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)  # [N,O]
        mu, std = self.actor(obs)
        dist = Normal(mu, std)

        if deterministic:
            pre_tanh = mu
        else:
            pre_tanh = dist.rsample()

        action = torch.tanh(pre_tanh)
        log_prob = self._squashed_log_prob(dist, pre_tanh, action)  # [N]

        gobs = obs.reshape(1, -1)
        value = self.critic(gobs).squeeze(0).squeeze(-1)

        return (
            action.cpu().numpy().astype(np.float32),
            log_prob.cpu().numpy().astype(np.float32),
            float(value.item()),
        )

    @torch.no_grad()
    def value(self, obs_np: np.ndarray) -> float:
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device).reshape(1, -1)
        return float(self.critic(obs).item())

    def _evaluate_actions(
        self,
        obs: torch.Tensor,
        global_obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # obs [B,N,O], global_obs [B,G], actions [B,N,A]
        b, n, o = obs.shape
        flat_obs = obs.reshape(b * n, o)
        mu, std = self.actor(flat_obs)

        dist = Normal(mu, std)
        flat_actions = actions.reshape(b * n, self.action_dim).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        pre_tanh = torch.atanh(flat_actions)
        log_prob = self._squashed_log_prob(dist, pre_tanh, flat_actions).reshape(b, n)
        entropy = dist.entropy().sum(dim=-1).reshape(b, n)
        values = self.critic(global_obs).squeeze(-1)  # [B]
        return log_prob, entropy, values

    def update(self, rollout: dict[str, np.ndarray], next_value: float) -> dict[str, float]:
        rewards = rollout["rewards"]  # [T]
        dones = rollout["dones"]  # [T]
        values = rollout["values"]  # [T]

        T = rewards.shape[0]
        adv = np.zeros((T,), dtype=np.float32)
        gae = 0.0
        for t in reversed(range(T)):
            next_v = next_value if t == T - 1 else values[t + 1]
            mask = 1.0 - dones[t]
            delta = rewards[t] + self.cfg.gamma * mask * next_v - values[t]
            gae = delta + self.cfg.gamma * self.cfg.gae_lambda * mask * gae
            adv[t] = gae

        returns = adv + values
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs_t = torch.as_tensor(rollout["obs"], dtype=torch.float32, device=self.device)  # [T,N,O]
        gobs_t = torch.as_tensor(rollout["global_obs"], dtype=torch.float32, device=self.device)  # [T,G]
        actions_t = torch.as_tensor(rollout["actions"], dtype=torch.float32, device=self.device)  # [T,N,A]
        old_logp_t = torch.as_tensor(rollout["log_probs"], dtype=torch.float32, device=self.device)  # [T,N]
        adv_t = torch.as_tensor(adv, dtype=torch.float32, device=self.device)  # [T]
        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)  # [T]

        idx_all = np.arange(T)
        actor_losses = []
        critic_losses = []
        entropies = []

        for _ in range(self.cfg.update_epochs):
            np.random.shuffle(idx_all)
            for start in range(0, T, self.cfg.minibatch_size):
                idx = idx_all[start : start + self.cfg.minibatch_size]
                mb_obs = obs_t[idx]
                mb_gobs = gobs_t[idx]
                mb_actions = actions_t[idx]
                mb_old_logp = old_logp_t[idx]
                mb_adv = adv_t[idx]
                mb_ret = ret_t[idx]

                new_logp, entropy, v_pred = self._evaluate_actions(mb_obs, mb_gobs, mb_actions)

                ratio = torch.exp(new_logp - mb_old_logp)
                mb_adv_agents = mb_adv.unsqueeze(-1).expand_as(ratio)
                surr1 = ratio * mb_adv_agents
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * mb_adv_agents
                actor_loss = -torch.min(surr1, surr2).mean() - self.cfg.ent_coef * entropy.mean()

                critic_loss = F.mse_loss(v_pred, mb_ret)

                self.actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.max_grad_norm)
                self.actor_opt.step()

                self.critic_opt.zero_grad(set_to_none=True)
                (self.cfg.vf_coef * critic_loss).backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.max_grad_norm)
                self.critic_opt.step()

                actor_losses.append(float(actor_loss.item()))
                critic_losses.append(float(critic_loss.item()))
                entropies.append(float(entropy.mean().item()))

        return {
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
            "critic_loss": float(np.mean(critic_losses)) if critic_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
        }

    def save(self, path: str) -> None:
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "actor_opt": self.actor_opt.state_dict(),
                "critic_opt": self.critic_opt.state_dict(),
                "cfg": self.cfg.__dict__,
                "n_agents": self.n_agents,
                "obs_dim": self.obs_dim,
                "action_dim": self.action_dim,
            },
            path,
        )

    def load(self, path: str, actor_only: bool = False) -> None:
        payload = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(payload["actor"])
        if not actor_only:
            self.critic.load_state_dict(payload["critic"])
            self.actor_opt.load_state_dict(payload["actor_opt"])
            self.critic_opt.load_state_dict(payload["critic_opt"])
