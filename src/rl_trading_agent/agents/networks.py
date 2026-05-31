from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def get_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class PolicyNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)

    def action_distribution(self, obs: torch.Tensor) -> Categorical:
        return Categorical(logits=self.forward(obs))


class ActorCriticNetwork(nn.Module):
    """Shared-trunk actor-critic network for discrete actions."""

    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 64):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
        )
        self.actor_head = nn.Linear(hidden_dim, n_actions)
        self.critic_head = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(obs)
        return self.actor_head(h), self.critic_head(h).squeeze(-1)

    def action_distribution(self, obs: torch.Tensor) -> Categorical:
        logits, _ = self.forward(obs)
        return Categorical(logits=logits)


def select_action(policy: PolicyNetwork, state, device: torch.device):
    state_t = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
    dist = policy.action_distribution(state_t)
    action = dist.sample()
    probs = dist.probs.detach().cpu().numpy().squeeze(0)
    return int(action.item()), dist.log_prob(action).squeeze(0), dist.entropy().squeeze(0), probs


def greedy_action_from_probs(probs: np.ndarray) -> int:
    return int(np.argmax(probs))
