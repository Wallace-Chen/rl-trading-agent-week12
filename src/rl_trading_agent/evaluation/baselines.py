import numpy as np
import pandas as pd

from rl_trading_agent.envs import MiniMarketMakingEnv


def no_quote_policy(state):
    return 0


def fixed_spread_policy(state):
    return 2


def inventory_aware_policy(state):
    inv_norm = state[5]
    if inv_norm > 0.35:
        return 4
    if inv_norm < -0.35:
        return 5
    return 2


def random_mm_policy(state):
    return np.random.randint(6)


def evaluate_rule_policy(policy_fn, n_episodes=100, seed=20_000):
    rows = []
    for ep in range(n_episodes):
        env = MiniMarketMakingEnv()
        state = env.reset(seed=seed + ep)
        done = False
        total_reward = 0.0
        fills = 0
        abs_inventory = []
        while not done:
            action = policy_fn(state)
            state, reward, done, info = env.step(action)
            total_reward += reward
            fills += int(info["bid_fill"]) + int(info["ask_fill"])
            abs_inventory.append(abs(info["inventory"]))
        rows.append({
            "episode": ep,
            "total_reward": total_reward,
            "final_wealth": info["wealth"],
            "fills": fills,
            "avg_abs_inventory": np.mean(abs_inventory),
        })
    return pd.DataFrame(rows)
