# Week 12 Paper-Style Report: RL Market-Making Agent Project

## Abstract

This project refactors notebook-based reinforcement-learning trading work into a reusable Python package and a reproducible experiment suite. The environment is a compact synthetic market-making simulator with stochastic mid-price movement, spread variation, order-flow imbalance, transaction costs, inventory penalties, and terminal liquidation cost. The final experiment suite compares no-quote, random, fixed-spread, inventory-aware, and risk-guard quoting rules across base and stress scenarios. The main conclusion is that market-making agents must be judged by reward and risk jointly: active quoting can create fills and spread capture while still underperforming a no-quote control after inventory and liquidation costs.

## 1. Introduction

The Week 10-11 notebooks developed the core reinforcement-learning ideas: value-based methods, policy gradients, actor-critic training, and PPO. Week 12 turns those ideas into a project artifact suitable for review and interview discussion. The goal is not to claim production trading performance; the goal is to show a clean experimental workflow and honest risk-aware evaluation.

Research question:

> In a controlled market-making simulator, how do simple quoting policies trade off reward, fill activity, inventory exposure, drawdown, and liquidation cost?

## 2. Environment

The simulator exposes an eight-dimensional state: recent returns, rolling volatility, spread, imbalance, inventory, cash, and time remaining. The action space contains six discrete quoting choices: no quote, tight quote, normal quote, wide quote, upward skew, and downward skew.

The reward is mark-to-market wealth change minus an inventory penalty, with a terminal liquidation cost. This reward design intentionally prevents a policy from looking good merely by accumulating risky inventory.

## 3. Methods

The project contains reusable modules for environments, neural-network policies, REINFORCE, actor-critic, PPO, baseline diagnostics, and the final suite. The final suite evaluates transparent rule-based policies first, because any learned PPO/actor-critic policy should be required to beat simple baselines and the no-quote control under identical metrics.

## 4. Experiment Design

Each policy is evaluated over 200 episodes per scenario. The five scenarios are base, high volatility, low fill probability, wider spread, and higher inventory/liquidation cost. Primary metrics include mean reward, reward standard deviation, 5th-percentile reward, final wealth, fills, average absolute inventory, maximum absolute inventory, wealth drawdown, liquidation penalty, spread captured, and positive reward step rate.

## 5. Results

Generated files:

- `reports/final_suite/final_experiment_summary.csv`
- `reports/final_suite/final_experiment_episodes.csv`
- `reports/final_suite/sample_policy_paths.csv`

### 5.1 Base scenario

| policy | mean reward | std reward | p05 reward | fills | avg abs inventory | wealth drawdown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| no_quote | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| tight_spread | -0.431 | 18.814 | -34.659 | 30.470 | 2.636 | -19.361 |
| fixed_spread | -2.809 | 21.169 | -37.370 | 25.880 | 2.566 | -20.109 |
| random | -2.850 | 19.119 | -40.202 | 22.290 | 2.388 | -18.781 |
| wide_spread | -5.178 | 24.560 | -43.799 | 20.640 | 2.531 | -21.295 |
| risk_guard | -6.164 | 28.800 | -56.303 | 22.315 | 3.713 | -28.941 |
| inventory_aware | -7.270 | 31.609 | -62.154 | 25.480 | 3.541 | -29.767 |

### 5.2 Best active policy by scenario

| scenario | best active policy | mean reward | fills | avg abs inventory | wealth drawdown |
| --- | --- | ---: | ---: | ---: | ---: |
| base | tight_spread | -0.431 | 30.470 | 2.636 | -19.361 |
| high_inventory_cost | tight_spread | -4.523 | 30.535 | 2.440 | -17.981 |
| high_vol | random | -3.219 | 21.830 | 2.302 | -37.423 |
| low_fill | risk_guard | -0.966 | 13.825 | 2.297 | -17.486 |
| wide_spread | fixed_spread | -0.394 | 26.820 | 2.534 | -18.830 |

## 6. Interpretation

The no-quote policy is a necessary control because it earns zero reward with zero exposure. In the generated runs, no active rule beats that control on mean reward. This is not a failure of the suite; it is the economically useful result. It shows that active quoting, by itself, does not prove market-making quality. Tight and fixed spread rules produce fills, but they also carry inventory and drawdown. Inventory-aware and risk-guard rules add more realistic behavior, but under this calibration they still do not overcome costs and liquidation risk.

For the learned-policy track, this creates a clear benchmark: a PPO or actor-critic agent must improve reward while keeping inventory and drawdown controlled. A training curve alone would be insufficient evidence.

## 7. Limitations

The simulator is deliberately compact. It does not model queue position, latency, calibrated order arrivals, exchange fees, multi-level books, or live data. It is best understood as a conceptual benchmark for RL workflow, not a production trading backtest.

## 8. Conclusion

Week 12 now has a polished project structure, a final experiment suite, generated CSV outputs, and this paper-style report. The core lesson is that trading RL projects should report risk diagnostics alongside reward. PPO or actor-critic agents are only convincing if they improve on simple baselines while controlling inventory, drawdown, and liquidation risk.

## Reproducibility

```bash
pip install -r requirements.txt
pip install -e .
PYTHONPATH=src python scripts/smoke_test.py
PYTHONPATH=src python scripts/run_final_experiments.py --episodes 200 --out reports/final_suite
```
