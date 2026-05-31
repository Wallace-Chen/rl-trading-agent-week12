from rl_trading_agent.evaluation.final_suite import run_final_suite


def test_final_suite_smoke():
    summary, episodes, sample_paths = run_final_suite(
        episodes=2,
        policies=["no_quote", "fixed_spread"],
        scenarios=["base"],
        seed=123,
    )
    assert len(summary) == 2
    assert len(episodes) == 4
    assert not sample_paths.empty
    assert {"mean_reward", "mean_abs_inventory", "mean_wealth_drawdown"}.issubset(summary.columns)
