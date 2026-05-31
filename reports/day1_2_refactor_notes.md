# Day 1-2: Refactor into Project Structure

## What changed

The Week 10-11 notebook code has been reorganized into a reusable Python project:

- environments moved to `src/rl_trading_agent/envs/`
- neural-network policies moved to `src/rl_trading_agent/agents/`
- training loops moved to `src/rl_trading_agent/training/`
- baselines and diagnostics moved to `src/rl_trading_agent/evaluation/`
- command-line scripts moved to `scripts/`
- report artifacts and writeups moved to `reports/`

## Why this matters

The project is now easier to test, rerun, and explain in a paper-style final writeup. The notebook can remain a teaching artifact, while the package code becomes the reproducible experiment implementation.

## Day 1-2 completion checklist

- [x] Create project directory structure.
- [x] Move environment logic into modules.
- [x] Move policy and actor-critic networks into modules.
- [x] Move REINFORCE, actor-critic, and PPO training code into modules.
- [x] Add baseline evaluation utilities.
- [x] Add smoke test entry point.
- [x] Add PPO training script.
- [x] Add requirements and editable-install metadata.

## Next suggested Week 12 steps

1. Add unit tests for environment boundary cases.
2. Add experiment result CSVs and plots.
3. Draft the paper-style report with sections: abstract, environment, algorithms, experiments, results, limitations, conclusion.
4. Add reproducibility notes: seeds, hyperparameters, hardware, and package versions.
