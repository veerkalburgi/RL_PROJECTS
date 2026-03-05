from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.distributions import Normal

from .sac_networks import CentralCritic, SharedActor


@dataclass
class MARLConfig:
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    hidden_dim: int = 256
    target_entropy: float | None = None


class CentralizedSAC:
    """Shared actor + centralized critic for cooperative homogeneous robots."""

    def __init__(self, n_agents: int, obs_dim: int, action_dim: int, device: torch.device, cfg: MARLConfig | None = None):
        self.cfg = cfg or MARLConfig()
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = device

        self.actor = SharedActor(obs_dim, action_dim, hidden_dim=self.cfg.hidden_dim).to(device)
        self.actor_target = copy.deepcopy(self.actor).to(device)

        self.critic = CentralCritic(n_agents * obs_dim, n_agents * action_dim, hidden_dim=self.cfg.hidden_dim).to(device)
        self.critic_target = copy.deepcopy(self.critic).to(device)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.cfg.critic_lr)

        if self.cfg.target_entropy is None:
            self.target_entropy = -float(action_dim)
        else:
            self.target_entropy = self.cfg.target_entropy

        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=self.cfg.alpha_lr)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def _sample_actions_and_log_prob(self, obs: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        # obs shape [B,N,O]
        b, n, o = obs.shape
        flat_obs = obs.reshape(b * n, o)
        mu, log_std = self.actor(flat_obs)
        std = log_std.exp()
        dist = Normal(mu, std)

        if deterministic:
            pre_tanh = mu
        else:
            pre_tanh = dist.rsample()

        actions = torch.tanh(pre_tanh)
        log_prob = dist.log_prob(pre_tanh) - torch.log(1 - actions.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True).reshape(b, n, 1)

        return actions.reshape(b, n, self.action_dim), log_prob

    @torch.no_grad()
    def act(self, obs_np, deterministic: bool = False, noise_std: float = 0.0):
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        actions, _ = self._sample_actions_and_log_prob(obs, deterministic=deterministic)
        act = actions.squeeze(0).cpu().numpy()
        if noise_std > 0:
            act = act + noise_std * torch.randn_like(torch.as_tensor(act)).numpy()
        return act.clip(-1.0, 1.0)

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        obs = batch["obs"]  # [B,N,O]
        actions = batch["actions"]  # [B,N,A]
        rewards = batch["rewards"]  # [B,1]
        next_obs = batch["next_obs"]
        dones = batch["dones"]

        b = obs.shape[0]

        with torch.no_grad():
            next_actions, next_log_prob = self._sample_actions_and_log_prob(next_obs, deterministic=False)
            next_joint_obs = next_obs.reshape(b, -1)
            next_joint_actions = next_actions.reshape(b, -1)
            next_q = self.critic_target(next_joint_obs, next_joint_actions)

            # team entropy regularization: mean over agents
            team_log_prob = next_log_prob.mean(dim=1)
            target_q = rewards + self.cfg.gamma * (1.0 - dones) * (next_q - self.alpha.detach() * team_log_prob)

        joint_obs = obs.reshape(b, -1)
        joint_actions = actions.reshape(b, -1)

        q = self.critic(joint_obs, joint_actions)
        critic_loss = F.mse_loss(q, target_q)

        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()

        new_actions, log_prob = self._sample_actions_and_log_prob(obs, deterministic=False)
        q_pi = self.critic(joint_obs, new_actions.reshape(b, -1))
        team_log_prob = log_prob.mean(dim=1)
        actor_loss = (self.alpha.detach() * team_log_prob - q_pi).mean()

        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()

        alpha_loss = -(self.log_alpha * (team_log_prob + self.target_entropy).detach()).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            for p, p_targ in zip(self.actor.parameters(), self.actor_target.parameters(), strict=True):
                p_targ.data.mul_(1.0 - self.cfg.tau)
                p_targ.data.add_(self.cfg.tau * p.data)
            for p, p_targ in zip(self.critic.parameters(), self.critic_target.parameters(), strict=True):
                p_targ.data.mul_(1.0 - self.cfg.tau)
                p_targ.data.add_(self.cfg.tau * p.data)

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha_loss": float(alpha_loss.item()),
            "alpha": float(self.alpha.item()),
            "q_mean": float(q.mean().item()),
        }

    def save(self, path: str) -> None:
        payload = {
            "actor": self.actor.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "alpha_opt": self.alpha_opt.state_dict(),
            "cfg": self.cfg.__dict__,
            "n_agents": self.n_agents,
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
        }
        torch.save(payload, path)

    def load(self, path: str) -> None:
        payload = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(payload["actor"])
        self.actor_target.load_state_dict(payload["actor_target"])
        self.critic.load_state_dict(payload["critic"])
        self.critic_target.load_state_dict(payload["critic_target"])
        self.log_alpha.data.copy_(payload["log_alpha"].to(self.device))
        self.actor_opt.load_state_dict(payload["actor_opt"])
        self.critic_opt.load_state_dict(payload["critic_opt"])
        self.alpha_opt.load_state_dict(payload["alpha_opt"])

    def load_actor_only(self, path: str) -> None:
        """Load only actor weights for inference across different n_agents settings.

        The centralized critic depends on joint dimensions (n_agents * obs/action), so
        critic weights are intentionally skipped here.
        """
        payload = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(payload["actor"])
        if "actor_target" in payload:
            self.actor_target.load_state_dict(payload["actor_target"])
