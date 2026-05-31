from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from rl_trading_agent.agents import PolicyNetwork, get_device, select_action
from rl_trading_agent.training.common import compute_returns


def collect_trajectory(env, policy: PolicyNetwork, device: torch.device, seed: Optional[int] = None):
    state = env.reset(seed=seed)
    done = False
    out = {"states": [], "actions": [], "rewards": [], "log_probs": [], "entropies": [], "action_probs": [], "infos": []}
    while not done:
        action, log_prob, entropy, probs = select_action(policy, state, device)
        next_state, reward, done, info = env.step(action)
        out["states"].append(state)
        out["actions"].append(action)
        out["rewards"].append(reward)
        out["log_probs"].append(log_prob)
        out["entropies"].append(entropy)
        out["action_probs"].append(probs)
        out["infos"].append(info)
        state = next_state
    return out


def train_reinforce(env_factory, episodes=400, gamma=0.99, lr=2e-3, entropy_coef=0.01, seed=100, device="auto"):
    device_t = get_device(device)
    env = env_factory()
    policy = PolicyNetwork(env.obs_dim, env.n_actions).to(device_t)
    optimizer = optim.Adam(policy.parameters(), lr=lr)
    history = []
    running_baseline = 0.0
    baseline_beta = 0.95

    for ep in range(episodes):
        traj = collect_trajectory(env, policy, device_t, seed=seed + ep)
        returns = compute_returns(traj["rewards"], gamma=gamma, device=device_t)
        episode_return = float(np.sum(traj["rewards"]))
        running_baseline = baseline_beta * running_baseline + (1 - baseline_beta) * episode_return
        advantages = returns - running_baseline
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        log_probs = torch.stack(traj["log_probs"])
        entropies = torch.stack(traj["entropies"])
        policy_loss = -(log_probs * advantages.detach()).mean()
        entropy = entropies.mean()
        loss = policy_loss - entropy_coef * entropy
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
        optimizer.step()

        mean_probs = np.vstack(traj["action_probs"]).mean(axis=0)
        history.append({
            "episode": ep,
            "episode_return": episode_return,
            "policy_loss": float(policy_loss.detach().cpu()),
            "entropy": float(entropy.detach().cpu()),
            "baseline": running_baseline,
            **{f"prob_action_{i}": p for i, p in enumerate(mean_probs)},
        })
    return policy, pd.DataFrame(history)
