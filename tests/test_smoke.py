from rl_trading_agent.envs import MiniMarketMakingEnv, SimpleTradingEnv


def test_env_shapes():
    simple = SimpleTradingEnv()
    assert simple.reset(seed=1).shape[0] == simple.obs_dim
    mm = MiniMarketMakingEnv()
    assert mm.reset(seed=1).shape[0] == mm.obs_dim
