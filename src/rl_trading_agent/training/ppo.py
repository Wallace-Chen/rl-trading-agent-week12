from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from rl_trading_agent.agents import ActorCriticNetwork, get_device


def compute_gae(rewards, values, dones, gamma=0.99, gae_lambda=0.95, last_value=0.0, device="auto"):
    device_t = get_device(device) if not isinstance(device, torch.device) else device
    rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=device_t)
    values_t = torch.as_tensor(values, dtype=torch.float32, device=device_t)
    dones_t = torch.as_tensor(dones, dtype=torch.float32, device=device_t)
    advantages = torch.zeros_like(rewards_t)
    gae = 0.0
    next_value = torch.as_tensor(last_value, dtype=torch.float32, device=device_t)

    for t in reversed(range(len(rewards))):
        if t == len(rewards) - 1:
            next_non_terminal = 1.0 - dones_t[t]
            next_v = next_value
        else:
            next_non_terminal = 1.0 - dones_t[t]
            next_v = values_t[t + 1]
        delta = rewards_t[t] + gamma * next_v * next_non_terminal - values_t[t]
        gae = delta + gamma * gae_lambda * next_non_terminal * gae
        advantages[t] = gae
    returns = advantages + values_t
    return advantages, returns


def collect_ppo_rollout(env_factory, model: ActorCriticNetwork, device: torch.device, episodes_per_update=4, seed=90_000):
    rollout = {"states": [], "actions": [], "old_log_probs": [], "values": [], "rewards": [], "dones": [], "infos": []}
    episode_summaries = []
    for ep in range(episodes_per_update):
        env = env_factory()
        state = env.reset(seed=seed + ep)
        done = False
        ep_reward = 0.0
        ep_fills = 0
        ep_abs_inventory = []
        while not done:
            state_t = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                logits, value = model(state_t)
                dist = Categorical(logits=logits)
                action_t = dist.sample()
                old_log_prob = dist.log_prob(action_t)
            next_state, reward, done, info = env.step(int(action_t.item()))
            rollout["states"].append(state)
            rollout["actions"].append(int(action_t.item()))
            rollout["old_log_probs"].append(float(old_log_prob.item()))
            rollout["values"].append(float(value.squeeze(0).item()))
            rollout["rewards"].append(float(reward))
            rollout["dones"].append(float(done))
            rollout["infos"].append(info)
            ep_reward += float(reward)
            ep_fills += int(info.get("bid_fill", False)) + int(info.get("ask_fill", False))
            ep_abs_inventory.append(abs(info.get("inventory", 0)))
            state = next_state
        episode_summaries.append({
            "episode_return": ep_reward,
            "final_wealth": info.get("wealth", np.nan),
            "fills": ep_fills,
            "avg_abs_inventory": float(np.mean(ep_abs_inventory)) if ep_abs_inventory else 0.0,
        })
    return rollout, pd.DataFrame(episode_summaries)


def ppo_update(model, optimizer, batch, ppo_epochs=4, minibatch_size=128, clip_coef=0.20, value_coef=0.50, entropy_coef=0.01):
    states = batch["states"]
    actions = batch["actions"]
    old_log_probs = batch["old_log_probs"]
    advantages = batch["advantages"].clone()
    returns = batch["returns"]
    if len(advantages) > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    n = states.shape[0]
    metrics = []
    for _ in range(ppo_epochs):
        permutation = torch.randperm(n, device=states.device)
        for start in range(0, n, minibatch_size):
            idx = permutation[start:start + minibatch_size]
            logits, values = model(states[idx])
            dist = Categorical(logits=logits)
            new_log_probs = dist.log_prob(actions[idx])
            entropy = dist.entropy().mean()
            log_ratio = new_log_probs - old_log_probs[idx]
            ratio = log_ratio.exp()
            unclipped = ratio * advantages[idx]
            clipped = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef) * advantages[idx]
            policy_loss = -torch.min(unclipped, clipped).mean()
            value_loss = nn.functional.mse_loss(values, returns[idx])
            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio).mean().detach().cpu().item()
                clip_frac = ((ratio - 1.0).abs() > clip_coef).float().mean().detach().cpu().item()
            metrics.append({
                "policy_loss": float(policy_loss.detach().cpu()),
                "value_loss": float(value_loss.detach().cpu()),
                "entropy": float(entropy.detach().cpu()),
                "approx_kl": approx_kl,
                "clip_frac": clip_frac,
            })
    return pd.DataFrame(metrics).mean(numeric_only=True).to_dict()


def train_ppo(env_factory, updates=80, episodes_per_update=4, gamma=0.99, gae_lambda=0.95, lr=5e-4, ppo_epochs=4, minibatch_size=128, clip_coef=0.20, value_coef=0.50, entropy_coef=0.01, seed=91_000, device="auto"):
    device_t = get_device(device)
    env = env_factory()
    model = ActorCriticNetwork(env.obs_dim, env.n_actions).to(device_t)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    rows = []
    for update in range(updates):
        raw, episodes = collect_ppo_rollout(env_factory, model, device_t, episodes_per_update, seed + update * episodes_per_update)
        advantages, returns = compute_gae(raw["rewards"], raw["values"], raw["dones"], gamma, gae_lambda, device=device_t)
        batch = {
            "states": torch.as_tensor(np.asarray(raw["states"]), dtype=torch.float32, device=device_t),
            "actions": torch.as_tensor(raw["actions"], dtype=torch.long, device=device_t),
            "old_log_probs": torch.as_tensor(raw["old_log_probs"], dtype=torch.float32, device=device_t),
            "advantages": advantages.detach(),
            "returns": returns.detach(),
        }
        metrics = ppo_update(model, optimizer, batch, ppo_epochs, minibatch_size, clip_coef, value_coef, entropy_coef)
        rows.append({
            "update": update,
            "mean_episode_return": episodes["episode_return"].mean(),
            "std_episode_return": episodes["episode_return"].std(),
            "mean_final_wealth": episodes["final_wealth"].mean(),
            "mean_fills": episodes["fills"].mean(),
            "mean_abs_inventory": episodes["avg_abs_inventory"].mean(),
            **metrics,
        })
    return model, pd.DataFrame(rows)
