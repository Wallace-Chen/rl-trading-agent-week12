"""Final experiment suite for Week 12 Day 3-4.

This module builds on the Day 1-2 refactor and turns the notebook work into a
repeatable policy-comparison suite. It intentionally evaluates simple rules and
trained-model hooks with risk diagnostics, because market-making reward without
inventory/drawdown context is misleading.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from rl_trading_agent.envs import MiniMarketMakingConfig, MiniMarketMakingEnv
from rl_trading_agent.evaluation.baselines import (
    fixed_spread_policy,
    inventory_aware_policy,
    no_quote_policy,
    random_mm_policy,
)


PolicyFn = Callable[[np.ndarray], int]


def tight_spread_policy(state: np.ndarray) -> int:
    return 1


def wide_spread_policy(state: np.ndarray) -> int:
    return 3


def risk_guard_policy(state: np.ndarray) -> int:
    """Inventory-aware rule with explicit stress guards.

    The policy skews when inventory grows, widens quotes in volatile/imbalanced
    states, and stops quoting near episode end if inventory is already extreme.
    """
    rolling_vol = float(state[2])
    imbalance = float(state[4])
    inv_norm = float(state[5])
    time_remaining = float(state[7])

    if abs(inv_norm) > 0.75 and time_remaining < 0.25:
        return 0
    if rolling_vol > 0.55 and abs(imbalance) > 0.70:
        return 3
    if inv_norm > 0.25:
        return 4
    if inv_norm < -0.25:
        return 5
    return 2


POLICIES: dict[str, PolicyFn] = {
    "no_quote": no_quote_policy,
    "random": random_mm_policy,
    "tight_spread": tight_spread_policy,
    "fixed_spread": fixed_spread_policy,
    "wide_spread": wide_spread_policy,
    "inventory_aware": inventory_aware_policy,
    "risk_guard": risk_guard_policy,
}

SCENARIOS: dict[str, dict] = {
    "base": {},
    "high_vol": {"vol": 0.012},
    "low_fill": {"base_fill_prob": 0.12},
    "wide_spread": {"base_spread": 0.08},
    "high_inventory_cost": {"inventory_penalty": 0.007, "liquidation_cost": 0.06},
}


def max_drawdown(values: pd.Series) -> float:
    running_peak = values.cummax()
    return float((values - running_peak).min())


def run_policy_episode(policy_fn: PolicyFn, config: MiniMarketMakingConfig, seed: int) -> pd.DataFrame:
    env = MiniMarketMakingEnv(config)
    state = env.reset(seed=seed)
    rows = []
    done = False
    step = 0
    while not done:
        action = int(policy_fn(state))
        next_state, reward, done, info = env.step(action)
        rows.append({"step": step, "action": action, "reward": reward, **info})
        state = next_state
        step += 1
    return pd.DataFrame(rows)


def summarize_episode(path: pd.DataFrame) -> dict:
    return {
        "total_reward": float(path["reward"].sum()),
        "final_wealth": float(path["wealth"].iloc[-1]),
        "fills": int(path["bid_fill"].sum() + path["ask_fill"].sum()),
        "avg_abs_inventory": float(path["inventory"].abs().mean()),
        "max_abs_inventory": float(path["inventory"].abs().max()),
        "wealth_drawdown": max_drawdown(path["wealth"]),
        "liquidation_penalty": float(path["liquidation_penalty"].sum()),
        "spread_captured": float(path["spread_captured"].sum()),
        "positive_reward_step_rate": float((path["reward"] > 0).mean()),
    }


def summarize_policy(policy_name: str, scenario_name: str, episodes: pd.DataFrame) -> dict:
    reward_std = float(episodes["total_reward"].std())
    reward_mean = float(episodes["total_reward"].mean())
    return {
        "scenario": scenario_name,
        "policy": policy_name,
        "mean_reward": reward_mean,
        "std_reward": reward_std,
        "reward_sharpe_like": reward_mean / reward_std if reward_std > 1e-12 else np.nan,
        "p05_reward": float(episodes["total_reward"].quantile(0.05)),
        "p50_reward": float(episodes["total_reward"].quantile(0.50)),
        "mean_final_wealth": float(episodes["final_wealth"].mean()),
        "mean_fills": float(episodes["fills"].mean()),
        "mean_abs_inventory": float(episodes["avg_abs_inventory"].mean()),
        "mean_max_abs_inventory": float(episodes["max_abs_inventory"].mean()),
        "mean_wealth_drawdown": float(episodes["wealth_drawdown"].mean()),
        "mean_liquidation_penalty": float(episodes["liquidation_penalty"].mean()),
        "mean_spread_captured": float(episodes["spread_captured"].mean()),
        "positive_reward_step_rate": float(episodes["positive_reward_step_rate"].mean()),
    }


def run_final_suite(
    episodes: int = 200,
    seed: int = 20260530,
    policies: Iterable[str] | None = None,
    scenarios: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the final Day 3-4 experiment suite.

    Returns:
        summary_df: one row per policy/scenario.
        episodes_df: one row per episode.
        sample_paths_df: first episode path for each policy/scenario.
    """
    policy_names = list(policies or POLICIES.keys())
    scenario_names = list(scenarios or SCENARIOS.keys())
    base_config = MiniMarketMakingConfig()
    episode_rows = []
    sample_paths = []

    for scenario_idx, scenario_name in enumerate(scenario_names):
        config = replace(base_config, **SCENARIOS[scenario_name])
        for policy_idx, policy_name in enumerate(policy_names):
            policy_fn = POLICIES[policy_name]
            for ep in range(episodes):
                ep_seed = seed + 10_000 * scenario_idx + 1_000 * policy_idx + ep
                path = run_policy_episode(policy_fn, config, ep_seed)
                episode_rows.append({
                    "scenario": scenario_name,
                    "policy": policy_name,
                    "episode": ep,
                    **summarize_episode(path),
                })
                if ep == 0:
                    sample_paths.append(path.assign(scenario=scenario_name, policy=policy_name, episode=ep))

    episodes_df = pd.DataFrame(episode_rows)
    summary_rows = []
    for (scenario_name, policy_name), group in episodes_df.groupby(["scenario", "policy"], sort=False):
        summary_rows.append(summarize_policy(policy_name, scenario_name, group))
    summary_df = pd.DataFrame(summary_rows).sort_values(["scenario", "mean_reward"], ascending=[True, False])
    sample_paths_df = pd.concat(sample_paths, ignore_index=True) if sample_paths else pd.DataFrame()
    return summary_df, episodes_df, sample_paths_df


def save_final_suite(output_dir: str | Path, episodes: int = 200, seed: int = 20260530) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_df, episodes_df, sample_paths_df = run_final_suite(episodes=episodes, seed=seed)
    paths = {
        "summary": output_dir / "final_experiment_summary.csv",
        "episodes": output_dir / "final_experiment_episodes.csv",
        "sample_paths": output_dir / "sample_policy_paths.csv",
    }
    summary_df.to_csv(paths["summary"], index=False)
    episodes_df.to_csv(paths["episodes"], index=False)
    sample_paths_df.to_csv(paths["sample_paths"], index=False)
    return paths
