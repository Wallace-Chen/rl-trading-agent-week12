from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class SimpleTradingConfig:
    episode_length: int = 80
    start_price: float = 100.0
    drift_scale: float = 0.0008
    vol_low: float = 0.004
    vol_high: float = 0.012
    transaction_cost: float = 0.0008
    inventory_penalty: float = 0.0002
    regime_switch_prob: float = 0.04


class SimpleTradingEnv:
    """Small discrete-action environment for policy-gradient experiments.

    Actions:
        0 = short one unit
        1 = flat
        2 = long one unit
    """

    action_to_position = {0: -1.0, 1: 0.0, 2: 1.0}

    def __init__(self, config: SimpleTradingConfig = SimpleTradingConfig()):
        self.config = config
        self.n_actions = 3
        self.obs_dim = 4
        self.reset()

    def reset(self, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.price = self.config.start_price
        self.position = 0.0
        self.last_return = 0.0
        self.rolling_vol = self.config.vol_low
        self.regime = self.rng.choice([-1.0, 1.0])
        self.vol_regime = self.rng.choice([self.config.vol_low, self.config.vol_high])
        self.history = []
        return self._state()

    def _state(self):
        time_remaining = 1.0 - self.t / self.config.episode_length
        return np.array([
            self.last_return / 0.02,
            self.position,
            self.rolling_vol / self.config.vol_high,
            time_remaining,
        ], dtype=np.float32)

    def step(self, action: int):
        old_position = self.position
        new_position = self.action_to_position[int(action)]
        trade_size = abs(new_position - old_position)

        if self.rng.random() < self.config.regime_switch_prob:
            self.regime *= -1.0
        if self.rng.random() < self.config.regime_switch_prob:
            self.vol_regime = self.config.vol_high if self.vol_regime == self.config.vol_low else self.config.vol_low

        drift = self.regime * self.config.drift_scale
        ret = drift + self.rng.normal(0.0, self.vol_regime)
        old_price = self.price
        self.price *= float(np.exp(ret))

        pnl = old_position * (self.price - old_price)
        cost = self.config.transaction_cost * old_price * trade_size
        inv_penalty = self.config.inventory_penalty * (new_position ** 2) * old_price
        reward = pnl - cost - inv_penalty

        self.position = new_position
        self.last_return = ret
        self.rolling_vol = 0.94 * self.rolling_vol + 0.06 * abs(ret)
        self.t += 1
        done = self.t >= self.config.episode_length

        info = {
            "price": self.price,
            "return": ret,
            "position": self.position,
            "pnl": pnl,
            "cost": cost,
            "inventory_penalty": inv_penalty,
            "reward": reward,
            "regime": self.regime,
            "vol_regime": self.vol_regime,
        }
        self.history.append(info)
        return self._state(), float(reward), done, info
