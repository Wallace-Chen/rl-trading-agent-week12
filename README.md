# Week 12 — RL Trading Agent Project Polish

This project refactors the Week 10-11 RL trading notebooks into a reusable Python package and finishes the Week 12 polish cycle.

## Project layout

```text
week12_May/
├── configs/                  # experiment configuration files
├── notebooks/                # optional notebooks / exported references
├── reports/                  # notes, final-suite outputs, paper-style report
├── scripts/                  # command-line entry points
├── src/rl_trading_agent/     # reusable package code
│   ├── agents/               # policy networks and action helpers
│   ├── envs/                 # trading and market-making environments
│   ├── training/             # REINFORCE, actor-critic, PPO loops
│   └── evaluation/           # baselines, diagnostics, final suite
└── tests/                    # smoke tests
```

## Week 12 completion map

- **Day 1-2: Refactor into project structure** — complete. See `reports/day1_2_refactor_notes.md`.
- **Day 3-4: Final experiment suite** — complete. See `reports/day3_4_final_experiment_suite.md` and `src/rl_trading_agent/evaluation/final_suite.py`.
- **Day 5-6: README and paper-style report** — complete. See `reports/week12_paper_style_report.md`.

## Quick start

From this directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python scripts/smoke_test.py
python scripts/train_ppo.py --updates 20 --episodes-per-update 4
python scripts/run_final_experiments.py --episodes 200 --out reports/final_suite
```

If running without editable install, use:

```bash
PYTHONPATH=src python scripts/smoke_test.py
PYTHONPATH=src python scripts/run_final_experiments.py --episodes 200 --out reports/final_suite
```

## Final experiment suite

The final suite compares these policies:

- `no_quote`
- `random`
- `tight_spread`
- `fixed_spread`
- `wide_spread`
- `inventory_aware`
- `risk_guard`

Across these scenarios:

- `base`
- `high_vol`
- `low_fill`
- `wide_spread`
- `high_inventory_cost`

Generated outputs:

- `reports/final_suite/final_experiment_summary.csv`
- `reports/final_suite/final_experiment_episodes.csv`
- `reports/final_suite/sample_policy_paths.csv`

## Interpretation

The project intentionally reports reward together with fills, inventory, drawdown, and liquidation cost. In market making, a policy that is active is not automatically good: it must earn enough spread to compensate for inventory risk and adverse fills. The no-quote policy is included as a control baseline.
