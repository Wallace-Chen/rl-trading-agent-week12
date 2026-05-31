import argparse
from pathlib import Path

from rl_trading_agent.evaluation.final_suite import save_final_suite


def main():
    parser = argparse.ArgumentParser(description="Run Week 12 Day 3-4 final experiment suite.")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260530)
    parser.add_argument("--out", type=Path, default=Path("reports/final_suite"))
    args = parser.parse_args()

    paths = save_final_suite(args.out, episodes=args.episodes, seed=args.seed)
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
