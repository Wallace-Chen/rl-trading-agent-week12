# Day 3-4: Final Experiment Suite

## Objective

Convert the Week 12 Day 1-2 refactor into a reproducible final experiment harness. The suite compares simple market-making policies across base and stress scenarios, then reports reward together with risk diagnostics.

## Added artifacts

- `src/rl_trading_agent/evaluation/final_suite.py`
- `scripts/run_final_experiments.py`
- `configs/final_experiment_suite.yaml`
- `tests/test_final_suite.py`
- generated files under `reports/final_suite/`

## Policies

- `no_quote`: control policy with zero exposure.
- `random`: random action baseline.
- `tight_spread`: aggressive symmetric quoting.
- `fixed_spread`: normal symmetric quoting.
- `wide_spread`: conservative symmetric quoting.
- `inventory_aware`: skewed quoting when inventory is large.
- `risk_guard`: inventory-aware rule with explicit no-quote/wide-quote guards in stressed states.

## Scenarios

- `base`
- `high_vol`
- `low_fill`
- `wide_spread`
- `high_inventory_cost`

## Metrics

The suite reports mean reward, reward volatility, 5th-percentile reward, median reward, final wealth, fills, average and maximum absolute inventory, wealth drawdown, liquidation penalties, spread captured, and positive reward step rate.

## Run command

```bash
PYTHONPATH=src python scripts/run_final_experiments.py --episodes 200 --out reports/final_suite
```

This is the Day 3-4 completion point: the project now has a final, rerunnable experiment table rather than only notebook plots.
