from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class MiniMarketMakingConfig:
    episode_length: int = 100
    start_mid: float = 100.0
    base_spread: float = 0.04
    vol: float = 0.006
    max_inventory: int = 8
    base_fill_prob: float = 0.22
    transaction_cost: float = 0.002
    inventory_penalty: float = 0.003
    liquidation_cost: float = 0.03


class MiniMarketMakingEnv:
    """Compact synthetic market-making environment.

    Actions:
        0 = do not quote
        1 = tight two-sided quote
        2 = normal two-sided quote
        3 = wide two-sided quote
        4 = upward-skewed quote, encourages selling inventory
        5 = downward-skewed quote, encourages buying inventory
    """

    def __init__(self, config: MiniMarketMakingConfig = MiniMarketMakingConfig()):
        self.config = config
        self.n_actions = 6
        self.obs_dim = 8
        self.reset()

    def reset(self, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.mid = self.config.start_mid
        self.prev_mid = self.mid
        self.inventory = 0
        self.cash = 0.0
        self.last_return = 0.0
        self.ret_buffer = [0.0] * 5
        self.imbalance = 0.0
        self.spread = self.config.base_spread
        self.wealth = self.cash + self.inventory * self.mid
        self.history = []
        return self._state()

    def _state(self):
        mid_return_1 = self.last_return / 0.02
        mid_return_5 = np.sum(self.ret_buffer) / 0.05
        rolling_vol = np.std(self.ret_buffer) / 0.02
        spread_norm = self.spread / self.config.base_spread
        inv_norm = self.inventory / self.config.max_inventory
        cash_norm = self.cash / (self.config.start_mid * self.config.max_inventory)
        time_remaining = 1.0 - self.t / self.config.episode_length
        return np.array([
            mid_return_1,
            mid_return_5,
            rolling_vol,
            spread_norm,
            self.imbalance,
            inv_norm,
            cash_norm,
            time_remaining,
        ], dtype=np.float32)

    def _quote_params(self, action: int):
        if action == 0:
            return None, None
        width_multiplier = {1: 0.7, 2: 1.0, 3: 1.5, 4: 1.0, 5: 1.0}[action]
        skew = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.35, 5: -0.35}[action]
        half_spread = 0.5 * self.spread * width_multiplier
        bid = self.mid - half_spread + skew * self.spread
        ask = self.mid + half_spread + skew * self.spread
        return bid, ask

    def step(self, action: int):
        old_wealth = self.wealth
        self.prev_mid = self.mid

        ret = self.rng.normal(0.0, self.config.vol)
        self.mid *= float(np.exp(ret))
        self.last_return = ret
        self.ret_buffer = self.ret_buffer[1:] + [ret]
        self.imbalance = float(np.clip(0.85 * self.imbalance + self.rng.normal(0, 0.35), -1, 1))
        self.spread = self.config.base_spread * float(np.exp(self.rng.normal(0, 0.15)))

        bid, ask = self._quote_params(int(action))
        bid_fill = False
        ask_fill = False
        spread_captured = 0.0

        if bid is not None:
            distance_bid = max(self.mid - bid, 0.0) / max(self.spread, 1e-8)
            distance_ask = max(ask - self.mid, 0.0) / max(self.spread, 1e-8)
            bid_prob = self.config.base_fill_prob * np.exp(-distance_bid) * (1 - 0.35 * self.imbalance)
            ask_prob = self.config.base_fill_prob * np.exp(-distance_ask) * (1 + 0.35 * self.imbalance)
            bid_prob = float(np.clip(bid_prob, 0.01, 0.85))
            ask_prob = float(np.clip(ask_prob, 0.01, 0.85))

            if self.inventory < self.config.max_inventory and self.rng.random() < bid_prob:
                self.inventory += 1
                self.cash -= bid + self.config.transaction_cost
                bid_fill = True
                spread_captured += max(self.mid - bid, 0.0)

            if self.inventory > -self.config.max_inventory and self.rng.random() < ask_prob:
                self.inventory -= 1
                self.cash += ask - self.config.transaction_cost
                ask_fill = True
                spread_captured += max(ask - self.mid, 0.0)

        self.wealth = self.cash + self.inventory * self.mid
        reward = (self.wealth - old_wealth) - self.config.inventory_penalty * (self.inventory ** 2)

        self.t += 1
        done = self.t >= self.config.episode_length
        liquidation_penalty = 0.0
        if done:
            liquidation_penalty = self.config.liquidation_cost * abs(self.inventory)
            reward -= liquidation_penalty
            self.cash += self.inventory * self.mid - liquidation_penalty
            self.inventory = 0
            self.wealth = self.cash

        info = {
            "mid": self.mid,
            "spread": self.spread,
            "inventory": self.inventory,
            "cash": self.cash,
            "wealth": self.wealth,
            "reward": reward,
            "bid_fill": bid_fill,
            "ask_fill": ask_fill,
            "spread_captured": spread_captured,
            "liquidation_penalty": liquidation_penalty,
            "imbalance": self.imbalance,
        }
        self.history.append(info)
        return self._state(), float(reward), done, info
