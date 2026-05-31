import argparse
from pathlib import Path

from rl_trading_agent.envs import MiniMarketMakingEnv
from rl_trading_agent.training import train_ppo


def main():
    parser = argparse.ArgumentParser(description="Train conceptual PPO market-making agent.")
    parser.add_argument("--updates", type=int, default=80)
    parser.add_argument("--episodes-per-update", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("reports/ppo_training_history.csv"))
    args = parser.parse_args()

    model, history = train_ppo(
        lambda: MiniMarketMakingEnv(),
        updates=args.updates,
        episodes_per_update=args.episodes_per_update,
        entropy_coef=0.02,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    history.to_csv(args.out, index=False)
    print(history.tail())
    print(f"Saved training history to {args.out}")


if __name__ == "__main__":
    main()
