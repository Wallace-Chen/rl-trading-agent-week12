from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from rl_trading_agent.agents import ActorCriticNetwork, get_device
from rl_trading_agent.training.common import compute_returns


def collect_ac_trajectory(env, model: ActorCriticNetwork, device: torch.device, seed: Optional[int] = None):
    state = env.reset(seed=seed)
    done = False
    out = {"rewards": [], "log_probs": [], "entropies": [], "values": [], "action_probs": [], "infos": []}
    while not done:
        state_t = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        logits, value = model(state_t)
        dist = Categorical(logits=logits)
        action = dist.sample()
        next_state, reward, done, info = env.step(int(action.item()))
        out["rewards"].append(reward)
        out["log_probs"].append(dist.log_prob(action).squeeze(0))
        out["entropies"].append(dist.entropy().squeeze(0))
        out["values"].append(value.squeeze(0))
        out["action_probs"].append(dist.probs.detach().cpu().numpy().squeeze(0))
        out["infos"].append(info)
        state = next_state
    return out


def train_actor_critic_mc(env_factory, episodes=450, gamma=0.99, lr=1e-3, value_coef=0.5, entropy_coef=0.01, seed=72_000, device="auto"):
    device_t = get_device(device)
    env = env_factory()
    model = ActorCriticNetwork(env.obs_dim, env.n_actions).to(device_t)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    rows = []
    for ep in range(episodes):
        traj = collect_ac_trajectory(env, model, device_t, seed=seed + ep)
        returns = compute_returns(traj["rewards"], gamma=gamma, device=device_t)
        values = torch.stack(traj["values"])
        advantages = returns - values.detach()
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        log_probs = torch.stack(traj["log_probs"])
        entropy = torch.stack(traj["entropies"]).mean()
        actor_loss = -(log_probs * advantages).mean()
        critic_loss = nn.functional.mse_loss(values, returns)
        loss = actor_loss + value_coef * critic_loss - entropy_coef * entropy
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        rows.append({
            "episode": ep,
            "episode_return": float(np.sum(traj["rewards"])),
            "actor_loss": float(actor_loss.detach().cpu()),
            "critic_loss": float(critic_loss.detach().cpu()),
            "entropy": float(entropy.detach().cpu()),
        })
    return model, pd.DataFrame(rows)
