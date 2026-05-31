import numpy as np
import pandas as pd
import torch
from torch.distributions import Categorical

from rl_trading_agent.agents import ActorCriticNetwork, get_device
from rl_trading_agent.envs import MiniMarketMakingEnv


def evaluate_actor_critic_episode(model: ActorCriticNetwork, seed: int = 123, greedy: bool = True, device="auto"):
    device_t = get_device(device)
    env = MiniMarketMakingEnv()
    state = env.reset(seed=seed)
    rows = []
    done = False
    step = 0
    while not done:
        state_t = torch.as_tensor(state, dtype=torch.float32, device=device_t).unsqueeze(0)
        with torch.no_grad():
            logits, value = model(state_t)
            dist = Categorical(logits=logits)
            probs = dist.probs.detach().cpu().numpy().squeeze(0)
        action = int(np.argmax(probs)) if greedy else int(dist.sample().item())
        next_state, reward, done, info = env.step(action)
        rows.append({
            "step": step,
            "action": action,
            "reward": reward,
            "value_estimate": float(value.detach().cpu().squeeze(0)),
            **info,
            **{f"prob_action_{i}": p for i, p in enumerate(probs)},
        })
        state = next_state
        step += 1
    return pd.DataFrame(rows)


def evaluate_actor_critic_policy(model: ActorCriticNetwork, n_episodes=100, greedy=True, seed=72_500, device="auto"):
    rows = []
    for ep in range(n_episodes):
        path = evaluate_actor_critic_episode(model, seed=seed + ep, greedy=greedy, device=device)
        rows.append({
            "episode": ep,
            "total_reward": path["reward"].sum(),
            "final_wealth": path["wealth"].iloc[-1],
            "fills": int(path["bid_fill"].sum() + path["ask_fill"].sum()),
            "avg_abs_inventory": path["inventory"].abs().mean(),
        })
    return pd.DataFrame(rows)


def summarize_results(policy_name: str, results: pd.DataFrame) -> dict:
    return {
        "policy": policy_name,
        "mean_reward": results["total_reward"].mean(),
        "std_reward": results["total_reward"].std(),
        "mean_final_wealth": results["final_wealth"].mean(),
        "mean_fills": results["fills"].mean(),
        "mean_abs_inventory": results["avg_abs_inventory"].mean(),
    }
