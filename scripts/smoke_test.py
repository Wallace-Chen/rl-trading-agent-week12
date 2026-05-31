from rl_trading_agent.envs import MiniMarketMakingEnv, SimpleTradingEnv
from rl_trading_agent.evaluation.baselines import evaluate_rule_policy, inventory_aware_policy
from rl_trading_agent.training.ppo import compute_gae


def main():
    simple = SimpleTradingEnv()
    state = simple.reset(seed=1)
    assert state.shape[0] == simple.obs_dim
    _, reward, done, info = simple.step(1)
    assert isinstance(reward, float)

    mm = MiniMarketMakingEnv()
    state = mm.reset(seed=2)
    assert state.shape[0] == mm.obs_dim
    _, reward, done, info = mm.step(2)
    assert "wealth" in info

    adv, ret = compute_gae([1.0, 0.5], [0.2, 0.1], [0.0, 1.0], device="cpu")
    assert adv.shape == ret.shape

    baseline = evaluate_rule_policy(inventory_aware_policy, n_episodes=2)
    assert len(baseline) == 2
    print("Smoke test passed.")


if __name__ == "__main__":
    main()
