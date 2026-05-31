# %% [markdown]
# # 10 — PPO, Actor-Critic, and Policy Gradients
#
# **Week 11, Day 1-2: REINFORCE and Policy Gradients**  
# Study plan: `Phase2_Week10-12_RL_Trading_Agent_Project.md`
#
# This notebook focuses on the first part of Week 11:
#
# 1. policy-gradient intuition,
# 2. a parameterized stochastic policy,
# 3. trajectory collection,
# 4. Monte Carlo returns,
# 5. REINFORCE loss,
# 6. baseline / advantage variance reduction,
# 7. entropy regularization,
# 8. diagnostic plots and interview-ready explanations.
#
# Later Week 11 sections can extend this notebook with actor-critic and PPO, but the Day 1-2 goal is to understand vanilla policy gradients clearly before adding more machinery.

# %% [markdown]
# ## 0. Setup
#
# The code is intentionally small and readable. It uses a simple synthetic trading environment first, then shows how the exact same REINFORCE machinery can plug into a market-making-like environment.

# %%
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

plt.style.use("seaborn-v0_8")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEVICE

# %% [markdown]
# ## 1. Policy-gradient theory
#
# A value-based method such as DQN learns an action-value function:
#
# $$
# Q_\phi(s,a) \approx \mathbb{E}[G_t \mid s_t=s, a_t=a].
# $$
#
# A policy-gradient method instead parameterizes the policy directly:
#
# $$
# \pi_\theta(a \mid s).
# $$
#
# The objective is expected return:
#
# $$
# J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_{t=0}^{T-1} \gamma^t r_t\right].
# $$
#
# The REINFORCE estimator is:
#
# $$
# \nabla_\theta J(\theta) \approx \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t) G_t.
# $$
#
# With a baseline:
#
# $$
# \nabla_\theta J(\theta) \approx \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t) \left(G_t - b(s_t)\right).
# $$
#
# The baseline should reduce variance without changing the expected gradient. In actor-critic, this baseline becomes a learned value function $V_\phi(s)$. For Day 1-2, we start with a simple running-mean baseline.

# %% [markdown]
# ## 2. A small synthetic trading environment
#
# This environment is intentionally simple:
#
# - one risky asset with regime-dependent drift,
# - actions are discrete positions: short, flat, long,
# - reward is next-period PnL minus transaction cost and inventory penalty,
# - state contains recent return, current position, volatility estimate, and time remaining.
#
# It is not a full market-making simulator. It is a clean sandbox for policy-gradient mechanics.

# %%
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
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        else:
            self.rng = np.random.default_rng()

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


def run_random_episode(env, seed=0):
    state = env.reset(seed=seed)
    done = False
    rows = []
    while not done:
        action = np.random.randint(env.n_actions)
        next_state, reward, done, info = env.step(action)
        rows.append({"action": action, **info})
        state = next_state
    return pd.DataFrame(rows)

random_episode = run_random_episode(SimpleTradingEnv(), seed=1)
random_episode.head()

# %%
fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
random_episode["price"].plot(ax=axes[0], title="Random episode: price")
random_episode["position"].plot(ax=axes[1], title="Random episode: position")
random_episode["reward"].cumsum().plot(ax=axes[2], title="Random episode: cumulative reward")
axes[2].set_xlabel("step")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Policy network and action sampling
#
# For a discrete action space, the policy network outputs logits. A softmax converts logits into action probabilities:
#
# $$
# \pi_\theta(a \mid s) = \text{softmax}(f_\theta(s))_a.
# $$
#
# During training, we sample from the categorical distribution. Sampling is important because REINFORCE learns from stochastic exploration.

# %%
class PolicyNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)

    def action_distribution(self, obs: torch.Tensor) -> Categorical:
        logits = self.forward(obs)
        return Categorical(logits=logits)


def select_action(policy: PolicyNetwork, state: np.ndarray):
    state_t = torch.as_tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
    dist = policy.action_distribution(state_t)
    action = dist.sample()
    log_prob = dist.log_prob(action)
    entropy = dist.entropy()
    return int(action.item()), log_prob.squeeze(0), entropy.squeeze(0), dist.probs.detach().cpu().numpy().squeeze(0)

policy = PolicyNetwork(obs_dim=4, n_actions=3).to(DEVICE)
state = SimpleTradingEnv().reset(seed=123)
select_action(policy, state)

# %% [markdown]
# ## 4. Trajectory collection and Monte Carlo returns
#
# REINFORCE is an on-policy Monte Carlo method:
#
# 1. collect a full trajectory using the current policy,
# 2. compute return-to-go $G_t$,
# 3. update the policy using $-\log\pi_\theta(a_t\mid s_t)G_t$.
#
# We minimize the negative objective because PyTorch optimizers minimize losses.

# %%
def collect_trajectory(env, policy: PolicyNetwork, seed: Optional[int] = None) -> Dict[str, List]:
    state = env.reset(seed=seed)
    done = False

    states, actions, rewards = [], [], []
    log_probs, entropies, action_probs = [], [], []
    infos = []

    while not done:
        action, log_prob, entropy, probs = select_action(policy, state)
        next_state, reward, done, info = env.step(action)

        states.append(state)
        actions.append(action)
        rewards.append(reward)
        log_probs.append(log_prob)
        entropies.append(entropy)
        action_probs.append(probs)
        infos.append(info)

        state = next_state

    return {
        "states": states,
        "actions": actions,
        "rewards": rewards,
        "log_probs": log_probs,
        "entropies": entropies,
        "action_probs": action_probs,
        "infos": infos,
    }


def compute_returns(rewards: List[float], gamma: float = 0.99) -> torch.Tensor:
    returns = []
    running = 0.0
    for r in reversed(rewards):
        running = r + gamma * running
        returns.append(running)
    returns.reverse()
    return torch.as_tensor(returns, dtype=torch.float32, device=DEVICE)

traj = collect_trajectory(SimpleTradingEnv(), policy, seed=7)
returns = compute_returns(traj["rewards"], gamma=0.99)
len(traj["rewards"]), returns[:5]

# %% [markdown]
# ## 5. REINFORCE training loop
#
# Important implementation details:
#
# - **Normalize returns** within each episode to reduce scale sensitivity.
# - **Running baseline** subtracts a moving average of episode returns.
# - **Entropy bonus** discourages the policy from becoming deterministic too early.
#
# This is still a high-variance algorithm. The goal is not perfect performance; the goal is to see policy-gradient mechanics clearly.

# %%
def train_reinforce(
    env_factory,
    episodes: int = 400,
    gamma: float = 0.99,
    lr: float = 2e-3,
    entropy_coef: float = 0.01,
    use_running_baseline: bool = True,
    normalize_returns: bool = True,
    seed: int = 100,
):
    env = env_factory()
    policy = PolicyNetwork(env.obs_dim, env.n_actions).to(DEVICE)
    optimizer = optim.Adam(policy.parameters(), lr=lr)

    history = []
    running_baseline = 0.0
    baseline_beta = 0.95

    for ep in range(episodes):
        traj = collect_trajectory(env, policy, seed=seed + ep)
        rewards = traj["rewards"]
        returns = compute_returns(rewards, gamma=gamma)

        episode_return = float(np.sum(rewards))
        running_baseline = baseline_beta * running_baseline + (1 - baseline_beta) * episode_return

        advantages = returns.clone()
        if use_running_baseline:
            advantages = advantages - running_baseline
        if normalize_returns and len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        log_probs = torch.stack(traj["log_probs"])
        entropies = torch.stack(traj["entropies"])

        policy_loss = -(log_probs * advantages.detach()).mean()
        entropy = entropies.mean()
        loss = policy_loss - entropy_coef * entropy

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
        optimizer.step()

        mean_probs = np.vstack(traj["action_probs"]).mean(axis=0)
        history.append({
            "episode": ep,
            "episode_return": episode_return,
            "policy_loss": float(policy_loss.detach().cpu()),
            "entropy": float(entropy.detach().cpu()),
            "baseline": running_baseline,
            "prob_short": mean_probs[0],
            "prob_flat": mean_probs[1],
            "prob_long": mean_probs[2],
        })

    return policy, pd.DataFrame(history)

reinforce_policy, reinforce_hist = train_reinforce(
    env_factory=lambda: SimpleTradingEnv(),
    episodes=400,
    entropy_coef=0.01,
    use_running_baseline=True,
)

reinforce_hist.tail()

# %%
fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)

reinforce_hist.set_index("episode")["episode_return"].rolling(20).mean().plot(ax=axes[0])
axes[0].set_title("REINFORCE episode return, 20-episode rolling mean")
axes[0].set_ylabel("return")

reinforce_hist.set_index("episode")["policy_loss"].rolling(20).mean().plot(ax=axes[1], color="tab:orange")
axes[1].set_title("Policy loss")
axes[1].set_ylabel("loss")

reinforce_hist.set_index("episode")["entropy"].rolling(20).mean().plot(ax=axes[2], color="tab:green")
axes[2].set_title("Policy entropy")
axes[2].set_ylabel("entropy")

reinforce_hist.set_index("episode")[["prob_short", "prob_flat", "prob_long"]].rolling(20).mean().plot(ax=axes[3])
axes[3].set_title("Average action probabilities")
axes[3].set_ylabel("probability")
axes[3].set_xlabel("episode")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Evaluation helper
#
# Training uses sampled actions. Evaluation usually uses either:
#
# - greedy action: $\arg\max_a \pi(a \mid s)$, or
# - stochastic action with fixed seeds to estimate expected behavior.
#
# For trading, use many seeds and report distributions rather than one lucky episode.

# %%
def evaluate_policy(env_factory, policy: PolicyNetwork, n_episodes: int = 100, greedy: bool = True, seed: int = 10_000):
    rows = []
    episode_paths = []

    for ep in range(n_episodes):
        env = env_factory()
        state = env.reset(seed=seed + ep)
        done = False
        total_reward = 0.0
        actions = []
        path = []

        while not done:
            state_t = torch.as_tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            with torch.no_grad():
                dist = policy.action_distribution(state_t)
                if greedy:
                    action = int(torch.argmax(dist.probs, dim=-1).item())
                else:
                    action = int(dist.sample().item())
            next_state, reward, done, info = env.step(action)
            total_reward += reward
            actions.append(action)
            path.append({"episode": ep, "action": action, **info})
            state = next_state

        rows.append({
            "episode": ep,
            "total_reward": total_reward,
            "mean_action": np.mean(actions),
            "short_frac": np.mean(np.array(actions) == 0),
            "flat_frac": np.mean(np.array(actions) == 1),
            "long_frac": np.mean(np.array(actions) == 2),
        })
        episode_paths.append(pd.DataFrame(path))

    return pd.DataFrame(rows), episode_paths

reinforce_eval, reinforce_paths = evaluate_policy(lambda: SimpleTradingEnv(), reinforce_policy, n_episodes=100, greedy=True)
reinforce_eval.describe()

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
reinforce_eval["total_reward"].hist(ax=axes[0], bins=25)
axes[0].set_title("Evaluation total reward distribution")
axes[0].set_xlabel("total reward")

sample_path = reinforce_paths[0]
sample_path["reward"].cumsum().plot(ax=axes[1])
axes[1].set_title("Sample greedy evaluation cumulative reward")
axes[1].set_xlabel("step")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 7. REINFORCE on a mini market-making environment
#
# The previous environment taught the algorithm. Now we connect the same policy-gradient code to a market-making-style simulator.
#
# Actions:
#
# ```text
# 0 = do not quote
# 1 = quote narrow spread
# 2 = quote normal spread
# 3 = quote wide spread
# 4 = skew upward   # make ask more attractive, reduce long inventory
# 5 = skew downward # make bid more attractive, reduce short inventory
# ```
#
# This is deliberately compact so Week 11 can focus on policy gradients. A fuller environment belongs in `09_market_making_environment.ipynb`.

# %%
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
    """Compact market-making environment for policy-gradient experiments."""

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

        # Mid-price and microstructure state update.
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

            # Imbalance > 0 means more buy pressure, so asks are more likely to fill.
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
        if done:
            liquidation_penalty = self.config.liquidation_cost * abs(self.inventory)
            reward -= liquidation_penalty
            self.cash += self.inventory * self.mid - liquidation_penalty
            self.inventory = 0
            self.wealth = self.cash
        else:
            liquidation_penalty = 0.0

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
        }
        self.history.append(info)
        return self._state(), float(reward), done, info

mm_env = MiniMarketMakingEnv()
mm_state = mm_env.reset(seed=1)
mm_state, mm_env.n_actions

# %%
mm_policy, mm_hist = train_reinforce(
    env_factory=lambda: MiniMarketMakingEnv(),
    episodes=500,
    gamma=0.99,
    lr=1e-3,
    entropy_coef=0.02,
    use_running_baseline=True,
    seed=50_000,
)

mm_hist.tail()

# %%
fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)

mm_hist.set_index("episode")["episode_return"].rolling(25).mean().plot(ax=axes[0])
axes[0].set_title("Mini market-making REINFORCE return")

mm_hist.set_index("episode")["policy_loss"].rolling(25).mean().plot(ax=axes[1], color="tab:orange")
axes[1].set_title("Policy loss")

mm_hist.set_index("episode")["entropy"].rolling(25).mean().plot(ax=axes[2], color="tab:green")
axes[2].set_title("Entropy")

prob_cols = [c for c in mm_hist.columns if c.startswith("prob_")]
# The generic training logger names only the first three action probabilities.
# For six-action environments, use a direct rollout diagnostic below.
mm_hist.set_index("episode")[prob_cols].rolling(25).mean().plot(ax=axes[3])
axes[3].set_title("Logged action probabilities")

plt.tight_layout()
plt.show()

# %% [markdown]
# ### Market-making evaluation diagnostics
#
# For the market-making variant, the most important question is not only reward. Check inventory and wealth paths to catch dangerous behavior such as over-inventorying or earning reward only by taking hidden tail risk.

# %%
def evaluate_mm_episode(policy: PolicyNetwork, seed: int = 123, greedy: bool = True):
    env = MiniMarketMakingEnv()
    state = env.reset(seed=seed)
    rows = []
    done = False
    step = 0
    while not done:
        state_t = torch.as_tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        with torch.no_grad():
            dist = policy.action_distribution(state_t)
            probs = dist.probs.detach().cpu().numpy().squeeze(0)
            action = int(np.argmax(probs)) if greedy else int(dist.sample().item())
        next_state, reward, done, info = env.step(action)
        rows.append({"step": step, "action": action, "reward": reward, **info, **{f"prob_action_{i}": p for i, p in enumerate(probs)}})
        state = next_state
        step += 1
    return pd.DataFrame(rows)

mm_eval_path = evaluate_mm_episode(mm_policy, seed=99, greedy=True)
mm_eval_path.head()

# %%
fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
mm_eval_path.set_index("step")["mid"].plot(ax=axes[0], title="Evaluation: mid price")
mm_eval_path.set_index("step")["inventory"].plot(ax=axes[1], title="Evaluation: inventory")
mm_eval_path.set_index("step")["wealth"].plot(ax=axes[2], title="Evaluation: mark-to-market wealth")
prob_action_cols = [c for c in mm_eval_path.columns if c.startswith("prob_action_")]
mm_eval_path.set_index("step")[prob_action_cols].plot(ax=axes[3], title="Policy action probabilities during evaluation")
axes[3].set_xlabel("step")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 8. Baseline comparison template
#
# A policy-gradient agent should eventually be compared against simple non-RL baselines:
#
# - no trade,
# - random policy,
# - fixed-spread market maker,
# - inventory-aware market maker,
# - DQN from Week 10.
#
# For Day 1-2, this helper gives a starting point for simple policy evaluation.

# %%
def no_quote_policy(state):
    return 0


def fixed_spread_policy(state):
    return 2


def inventory_aware_policy(state):
    # MiniMarketMakingEnv state index 5 is normalized inventory.
    inv_norm = state[5]
    if inv_norm > 0.35:
        return 4  # skew upward to encourage selling
    if inv_norm < -0.35:
        return 5  # skew downward to encourage buying
    return 2


def random_mm_policy(state):
    return np.random.randint(6)


def evaluate_rule_policy(policy_fn, n_episodes=100, seed=20_000):
    rows = []
    for ep in range(n_episodes):
        env = MiniMarketMakingEnv()
        state = env.reset(seed=seed + ep)
        done = False
        total_reward = 0.0
        fills = 0
        abs_inventory = []
        while not done:
            action = policy_fn(state)
            state, reward, done, info = env.step(action)
            total_reward += reward
            fills += int(info["bid_fill"]) + int(info["ask_fill"])
            abs_inventory.append(abs(info["inventory"]))
        rows.append({
            "episode": ep,
            "total_reward": total_reward,
            "final_wealth": info["wealth"],
            "fills": fills,
            "avg_abs_inventory": np.mean(abs_inventory),
        })
    return pd.DataFrame(rows)

baseline_results = []
for name, fn in [
    ("no_quote", no_quote_policy),
    ("random", random_mm_policy),
    ("fixed_spread", fixed_spread_policy),
    ("inventory_aware", inventory_aware_policy),
]:
    df = evaluate_rule_policy(fn, n_episodes=100)
    baseline_results.append({
        "policy": name,
        "mean_reward": df["total_reward"].mean(),
        "std_reward": df["total_reward"].std(),
        "mean_final_wealth": df["final_wealth"].mean(),
        "mean_fills": df["fills"].mean(),
        "mean_abs_inventory": df["avg_abs_inventory"].mean(),
    })

baseline_table = pd.DataFrame(baseline_results).sort_values("mean_reward", ascending=False)
baseline_table

# %% [markdown]
# ## 9. What to write in the project report
#
# Useful interpretation points:
#
# 1. **REINFORCE is conceptually clean but noisy.** It uses full-episode Monte Carlo returns, so each gradient estimate can have high variance.
# 2. **Baselines reduce variance.** Subtracting a baseline turns returns into advantages: better-than-usual actions are reinforced; worse-than-usual actions are discouraged.
# 3. **Entropy helps exploration.** In trading, premature certainty is dangerous because one regime may not represent future regimes.
# 4. **Policy gradients are extensible.** They naturally support stochastic policies and can later be extended to continuous quote width, quote skew, and order size.
# 5. **Market-making evaluation must include risk diagnostics.** Reward alone is not enough; always inspect inventory, drawdown, fill rate, and behavior under stress.

# %% [markdown]
# ## 10. Interview questions — short answers
#
# **1. What is the difference between value-based and policy-gradient methods?**  
# Value-based methods learn a value function such as $Q(s,a)$ and derive a policy from it. Policy-gradient methods parameterize $\pi(a\mid s)$ directly and optimize expected return by gradient ascent.
#
# **2. Why does REINFORCE have high variance?**  
# It uses full Monte Carlo returns from sampled trajectories. A single lucky or unlucky episode can strongly influence the gradient even if the action was not truly good or bad.
#
# **3. What does a baseline do?**  
# A baseline subtracts a reference value from returns. It does not change the expected policy gradient if it does not depend on the action, but it reduces variance by asking whether an action did better or worse than expected.
#
# **4. Why might entropy regularization help?**  
# Entropy keeps the policy stochastic longer. This prevents early collapse to one action and improves exploration across regimes.
#
# **5. Why are policy gradients useful for continuous actions?**  
# DQN needs a discrete action set. Policy gradients can parameterize distributions over continuous controls, such as quote width, quote skew, and order size.
#
# **6. Why is this relevant for market making?**  
# Market making decisions are naturally policy decisions under uncertainty: how wide to quote, how to skew with inventory, and when not to quote. A stochastic policy can adapt quote behavior across noisy regimes.

# %% [markdown]
# ## 11. Next steps for Day 3-6
#
# Extend this same notebook with:
#
# 1. **Actor-Critic**
#    - Replace running baseline with learned $V_\phi(s)$.
#    - Use TD targets and advantages.
#
# 2. **PPO**
#    - Store old log probabilities.
#    - Compute probability ratios.
#    - Apply clipped objective and multiple epochs per rollout.
#
# 3. **Project comparison**
#    - Compare DQN, actor-critic, PPO-style agent, fixed-spread baseline, and inventory-aware baseline.
#    - Report both performance and risk metrics.
#
# Remember the study-plan warning: clean conceptual implementation is enough. Do not over-optimize performance at the expense of clarity and honest evaluation.

# %% [markdown]
# ---
# ## 12. Day 3-4: Actor-Critic
#
# Actor-Critic keeps the policy-gradient idea, but replaces the simple running baseline with a learned state-value function:
#
# $$V_\phi(s) \approx \mathbb{E}[G_t \mid s_t=s].$$
#
# The actor learns the policy $\pi_\theta(a\mid s)$ and the critic learns $V_\phi(s)$. A simple Monte Carlo advantage estimate is:
#
# $$A_t = G_t - V_\phi(s_t).$$
#
# Actor loss:
#
# $$\mathcal{L}_{actor} = -\log \pi_\theta(a_t\mid s_t) A_t.$$
#
# Critic loss:
#
# $$\mathcal{L}_{critic} = \left(G_t - V_\phi(s_t)\right)^2.$$
#
# In this section the actor and critic share a trunk network, then split into two heads: one head outputs action logits, and the other outputs a scalar value estimate.

# %%
class ActorCriticNetwork(nn.Module):
    """Shared-trunk actor-critic network for discrete actions."""
    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 64):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
        )
        self.actor_head = nn.Linear(hidden_dim, n_actions)
        self.critic_head = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor):
        h = self.trunk(obs)
        return self.actor_head(h), self.critic_head(h).squeeze(-1)

# %%
def collect_ac_trajectory(env, model: ActorCriticNetwork, seed: Optional[int] = None):
    s = env.reset(seed=seed)
    done = False
    out = {"rewards": [], "log_probs": [], "entropies": [], "values": [], "action_probs": []}
    while not done:
        st = torch.as_tensor(s, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        logits, v = model(st)
        dist = Categorical(logits=logits)
        a = dist.sample()
        ns, r, done, info = env.step(int(a.item()))
        out["rewards"].append(r)
        out["log_probs"].append(dist.log_prob(a).squeeze(0))
        out["entropies"].append(dist.entropy().squeeze(0))
        out["values"].append(v.squeeze(0))
        out["action_probs"].append(dist.probs.detach().cpu().numpy().squeeze(0))
        s = ns
    return out

# %%
def train_actor_critic_mc(env_factory, episodes=450, gamma=0.99, lr=1e-3, value_coef=0.5, entropy_coef=0.01, seed=72000):
    env = env_factory()
    model = ActorCriticNetwork(env.obs_dim, env.n_actions).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=lr)
    rows = []
    for ep in range(episodes):
        traj = collect_ac_trajectory(env, model, seed=seed+ep)
        returns = compute_returns(traj["rewards"], gamma=gamma)
        values = torch.stack(traj["values"])
        adv = returns - values.detach()
        if len(adv) > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        log_probs = torch.stack(traj["log_probs"])
        ent = torch.stack(traj["entropies"]).mean()
        actor_loss = -(log_probs * adv).mean()
        critic_loss = nn.functional.mse_loss(values, returns)
        loss = actor_loss + value_coef * critic_loss - entropy_coef * ent
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        rows.append({
            "episode": ep,
            "episode_return": float(np.sum(traj["rewards"])),
            "actor_loss": float(actor_loss.detach().cpu()),
            "critic_loss": float(critic_loss.detach().cpu()),
            "entropy": float(ent.detach().cpu()),
        })
    return model, pd.DataFrame(rows)

# %%
ac_model, ac_hist = train_actor_critic_mc(lambda: MiniMarketMakingEnv(), episodes=500, lr=8e-4, entropy_coef=0.02)
ac_hist.tail()

# %%
fig, axes = plt.subplots(3,1, figsize=(10,10), sharex=True)
ac_hist.set_index("episode")["episode_return"].rolling(25).mean().plot(ax=axes[0], title="Actor-Critic return")
ac_hist.set_index("episode")[["actor_loss","critic_loss"]].rolling(25).mean().plot(ax=axes[1], title="Actor/Critic losses")
ac_hist.set_index("episode")["entropy"].rolling(25).mean().plot(ax=axes[2], title="Entropy")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### Actor-Critic evaluation diagnostics
#
# The training curve is not enough. Evaluate the learned actor-critic policy the same way we evaluated REINFORCE and the rule-based market-making baselines:
#
# - total reward and final wealth,
# - number of fills,
# - average absolute inventory,
# - a single path plot for inventory, wealth, and action probabilities.

# %%
def actor_critic_action_distribution(model: ActorCriticNetwork, state):
    state_t = torch.as_tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
    with torch.no_grad():
        logits, value = model(state_t)
        dist = Categorical(logits=logits)
        probs = dist.probs.detach().cpu().numpy().squeeze(0)
    return dist, probs, float(value.detach().cpu().squeeze(0))


def evaluate_actor_critic_episode(model: ActorCriticNetwork, seed: int = 123, greedy: bool = True):
    env = MiniMarketMakingEnv()
    state = env.reset(seed=seed)
    rows = []
    done = False
    step = 0
    while not done:
        dist, probs, value = actor_critic_action_distribution(model, state)
        action = int(np.argmax(probs)) if greedy else int(dist.sample().item())
        next_state, reward, done, info = env.step(action)
        rows.append({
            "step": step,
            "action": action,
            "reward": reward,
            "value_estimate": value,
            **info,
            **{f"prob_action_{i}": p for i, p in enumerate(probs)},
        })
        state = next_state
        step += 1
    return pd.DataFrame(rows)


ac_eval_path = evaluate_actor_critic_episode(ac_model, seed=2026, greedy=True)
ac_eval_path.head()

# %%
fig, axes = plt.subplots(5, 1, figsize=(12, 14), sharex=True)
ac_eval_path.set_index("step")["mid"].plot(ax=axes[0], title="Actor-Critic evaluation: mid price")
ac_eval_path.set_index("step")["inventory"].plot(ax=axes[1], title="Actor-Critic evaluation: inventory")
ac_eval_path.set_index("step")["wealth"].plot(ax=axes[2], title="Actor-Critic evaluation: wealth")
ac_eval_path.set_index("step")[["prob_action_0", "prob_action_1", "prob_action_2", "prob_action_3", "prob_action_4", "prob_action_5"]].plot(ax=axes[3], title="Actor-Critic action probabilities")
ac_eval_path.set_index("step")["value_estimate"].plot(ax=axes[4], title="Critic value estimate")
plt.tight_layout(); plt.show()

# %%
def evaluate_actor_critic_policy(model: ActorCriticNetwork, n_episodes=100, greedy=True, seed=72_500):
    rows = []
    for ep in range(n_episodes):
        path = evaluate_actor_critic_episode(model, seed=seed + ep, greedy=greedy)
        rows.append({
            "episode": ep,
            "total_reward": path["reward"].sum(),
            "final_wealth": path["wealth"].iloc[-1],
            "fills": int(path["bid_fill"].sum() + path["ask_fill"].sum()),
            "avg_abs_inventory": path["inventory"].abs().mean(),
        })
    return pd.DataFrame(rows)

ac_eval = evaluate_actor_critic_policy(ac_model, n_episodes=100, greedy=True)
ac_summary = pd.DataFrame([{
    "policy": "actor_critic_mc",
    "mean_reward": ac_eval["total_reward"].mean(),
    "std_reward": ac_eval["total_reward"].std(),
    "mean_final_wealth": ac_eval["final_wealth"].mean(),
    "mean_fills": ac_eval["fills"].mean(),
    "mean_abs_inventory": ac_eval["avg_abs_inventory"].mean(),
}])

pd.concat([baseline_table, ac_summary], ignore_index=True).sort_values("mean_reward", ascending=False)

# %% [markdown]
# ### Actor-Critic takeaway
#
# Compared with REINFORCE, the actor-critic implementation adds a learned value baseline. In practice, the critic should reduce variance, but it also introduces a new modeling risk: if the critic learns poor values, the actor receives poor advantage signals. That is why the notebook tracks both reward and critic loss, then checks inventory and wealth behavior during evaluation.

# %% [markdown]
# ## 13. Day 3-4 interview answers
#
# - **Actor**: policy network producing $\pi_\theta(a\mid s)$.
# - **Critic**: value network estimating $V_\phi(s)$.
# - **Advantage**: relative quality of action vs. baseline, e.g. $G_t - V_\phi(s_t)$.
# - **Why lower variance than REINFORCE**: the state-dependent critic gives a more informative baseline than a single running average.
# - **Why the critic can help trading agents**: the value estimate can learn that some states are risky, such as high inventory near the end of an episode.
# - **Main failure mode**: an inaccurate critic can mislead the actor, so loss curves and risk diagnostics still matter.

# %% [markdown]
# ---
# ## 14. Day 5-6: PPO Conceptual Implementation
#
# Proximal Policy Optimization (PPO) is an actor-critic method that tries to make policy-gradient updates less fragile.
#
# Vanilla policy gradient can take one very large step if the sampled advantage is large. PPO adds a **trust-region-like constraint** without solving a constrained optimization problem.
#
# For each sampled transition, store the old policy log probability:
#
# $$\log \pi_{\theta_{old}}(a_t\mid s_t).$$
#
# During training, compare the new policy to the old policy with the probability ratio:
#
# $$r_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{old}}(a_t\mid s_t)} = \exp(\log\pi_\theta - \log\pi_{\theta_{old}}).$$
#
# The clipped PPO actor objective is:
#
# $$L^{CLIP}(\theta)=\mathbb{E}_t\left[\min\left(r_t(\theta)A_t, \text{clip}(r_t(\theta),1-\epsilon,1+\epsilon)A_t\right)\right].$$
#
# Implementation idea:
#
# 1. Collect fresh on-policy episodes with the current actor-critic model.
# 2. Save states, actions, old log-probabilities, value estimates, rewards, and done flags.
# 3. Estimate advantages, usually with Generalized Advantage Estimation (GAE).
# 4. Reuse the same rollout for several minibatch epochs, but clip policy updates so the policy does not move too far.
# 5. Track risk diagnostics, not just reward, because trading agents can look profitable while hiding inventory or tail-risk exposure.

# %%
def compute_gae(rewards, values, dones, gamma=0.99, gae_lambda=0.95, last_value=0.0):
    """Generalized Advantage Estimation for a flattened rollout.

    Because this notebook collects complete episodes, `last_value` is usually zero at terminal states.
    The function still accepts it to show the standard PPO shape.
    """
    rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=DEVICE)
    values_t = torch.as_tensor(values, dtype=torch.float32, device=DEVICE)
    dones_t = torch.as_tensor(dones, dtype=torch.float32, device=DEVICE)

    advantages = torch.zeros_like(rewards_t)
    gae = 0.0
    next_value = torch.as_tensor(last_value, dtype=torch.float32, device=DEVICE)

    for t in reversed(range(len(rewards))):
        if t == len(rewards) - 1:
            next_non_terminal = 1.0 - dones_t[t]
            next_v = next_value
        else:
            next_non_terminal = 1.0 - dones_t[t]
            next_v = values_t[t + 1]
        delta = rewards_t[t] + gamma * next_v * next_non_terminal - values_t[t]
        gae = delta + gamma * gae_lambda * next_non_terminal * gae
        advantages[t] = gae

    returns = advantages + values_t
    return advantages, returns

# %%
def collect_ppo_rollout(env_factory, model: ActorCriticNetwork, episodes_per_update=4, seed=90_000):
    """Collect a small on-policy PPO batch from complete episodes."""
    rollout = {
        "states": [], "actions": [], "old_log_probs": [], "values": [],
        "rewards": [], "dones": [], "episode": [], "infos": []
    }
    episode_summaries = []

    for ep in range(episodes_per_update):
        env = env_factory()
        state = env.reset(seed=seed + ep)
        done = False
        ep_reward = 0.0
        ep_fills = 0
        ep_abs_inventory = []
        step = 0

        while not done:
            state_t = torch.as_tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            with torch.no_grad():
                logits, value = model(state_t)
                dist = Categorical(logits=logits)
                action_t = dist.sample()
                old_log_prob = dist.log_prob(action_t)

            next_state, reward, done, info = env.step(int(action_t.item()))

            rollout["states"].append(state)
            rollout["actions"].append(int(action_t.item()))
            rollout["old_log_probs"].append(float(old_log_prob.item()))
            rollout["values"].append(float(value.squeeze(0).item()))
            rollout["rewards"].append(float(reward))
            rollout["dones"].append(float(done))
            rollout["episode"].append(ep)
            rollout["infos"].append(info)

            ep_reward += float(reward)
            ep_fills += int(info.get("bid_fill", False)) + int(info.get("ask_fill", False))
            ep_abs_inventory.append(abs(info.get("inventory", 0)))
            state = next_state
            step += 1

        episode_summaries.append({
            "episode_return": ep_reward,
            "final_wealth": info.get("wealth", np.nan),
            "fills": ep_fills,
            "avg_abs_inventory": float(np.mean(ep_abs_inventory)) if ep_abs_inventory else 0.0,
            "length": step,
        })

    advantages, returns = compute_gae(
        rollout["rewards"], rollout["values"], rollout["dones"],
        gamma=0.99, gae_lambda=0.95
    )

    batch = {
        "states": torch.as_tensor(np.asarray(rollout["states"]), dtype=torch.float32, device=DEVICE),
        "actions": torch.as_tensor(rollout["actions"], dtype=torch.long, device=DEVICE),
        "old_log_probs": torch.as_tensor(rollout["old_log_probs"], dtype=torch.float32, device=DEVICE),
        "values": torch.as_tensor(rollout["values"], dtype=torch.float32, device=DEVICE),
        "advantages": advantages.detach(),
        "returns": returns.detach(),
        "episode_summaries": pd.DataFrame(episode_summaries),
        "raw": rollout,
    }
    return batch

# %%
def ppo_update(
    model: ActorCriticNetwork,
    optimizer,
    batch,
    ppo_epochs=4,
    minibatch_size=128,
    clip_coef=0.20,
    value_coef=0.50,
    entropy_coef=0.01,
):
    states = batch["states"]
    actions = batch["actions"]
    old_log_probs = batch["old_log_probs"]
    advantages = batch["advantages"].clone()
    returns = batch["returns"]

    if len(advantages) > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    n = states.shape[0]
    metrics = []

    for _ in range(ppo_epochs):
        permutation = torch.randperm(n, device=DEVICE)
        for start in range(0, n, minibatch_size):
            idx = permutation[start:start + minibatch_size]
            logits, values = model(states[idx])
            dist = Categorical(logits=logits)
            new_log_probs = dist.log_prob(actions[idx])
            entropy = dist.entropy().mean()

            log_ratio = new_log_probs - old_log_probs[idx]
            ratio = log_ratio.exp()

            unclipped = ratio * advantages[idx]
            clipped = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef) * advantages[idx]
            policy_loss = -torch.min(unclipped, clipped).mean()
            value_loss = nn.functional.mse_loss(values, returns[idx])
            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio).mean().detach().cpu().item()
                clip_frac = ((ratio - 1.0).abs() > clip_coef).float().mean().detach().cpu().item()

            metrics.append({
                "policy_loss": float(policy_loss.detach().cpu()),
                "value_loss": float(value_loss.detach().cpu()),
                "entropy": float(entropy.detach().cpu()),
                "approx_kl": approx_kl,
                "clip_frac": clip_frac,
            })

    return pd.DataFrame(metrics).mean(numeric_only=True).to_dict()

# %%
def train_ppo(
    env_factory,
    updates=80,
    episodes_per_update=4,
    gamma=0.99,
    gae_lambda=0.95,
    lr=5e-4,
    ppo_epochs=4,
    minibatch_size=128,
    clip_coef=0.20,
    value_coef=0.50,
    entropy_coef=0.01,
    seed=91_000,
):
    """Compact PPO training loop for the mini market-making environment."""
    env = env_factory()
    model = ActorCriticNetwork(env.obs_dim, env.n_actions).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    rows = []

    for update in range(updates):
        batch = collect_ppo_rollout(
            env_factory, model,
            episodes_per_update=episodes_per_update,
            seed=seed + update * episodes_per_update,
        )
        # Recompute GAE with the requested hyperparameters for transparency.
        adv, ret = compute_gae(
            batch["raw"]["rewards"], batch["raw"]["values"], batch["raw"]["dones"],
            gamma=gamma, gae_lambda=gae_lambda
        )
        batch["advantages"] = adv.detach()
        batch["returns"] = ret.detach()

        update_metrics = ppo_update(
            model, optimizer, batch,
            ppo_epochs=ppo_epochs,
            minibatch_size=minibatch_size,
            clip_coef=clip_coef,
            value_coef=value_coef,
            entropy_coef=entropy_coef,
        )
        ep = batch["episode_summaries"]
        rows.append({
            "update": update,
            "mean_episode_return": ep["episode_return"].mean(),
            "std_episode_return": ep["episode_return"].std(),
            "mean_final_wealth": ep["final_wealth"].mean(),
            "mean_fills": ep["fills"].mean(),
            "mean_abs_inventory": ep["avg_abs_inventory"].mean(),
            **update_metrics,
        })

    return model, pd.DataFrame(rows)

ppo_model, ppo_hist = train_ppo(
    lambda: MiniMarketMakingEnv(),
    updates=80,
    episodes_per_update=4,
    lr=5e-4,
    entropy_coef=0.02,
    clip_coef=0.20,
)
ppo_hist.tail()

# %%
fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
ppo_hist.set_index("update")["mean_episode_return"].rolling(10).mean().plot(ax=axes[0], title="PPO mean episode return")
ppo_hist.set_index("update")[["policy_loss", "value_loss"]].rolling(10).mean().plot(ax=axes[1], title="PPO losses")
ppo_hist.set_index("update")[["entropy", "approx_kl", "clip_frac"]].rolling(10).mean().plot(ax=axes[2], title="PPO update diagnostics")
ppo_hist.set_index("update")[["mean_fills", "mean_abs_inventory"]].rolling(10).mean().plot(ax=axes[3], title="Trading risk / activity diagnostics")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### PPO evaluation and comparison
#
# For trading-style RL, compare policy quality with several lenses:
#
# - **Mean reward / final wealth**: did it make money in the simulator?
# - **Reward volatility**: is the result stable or lottery-like?
# - **Fills**: is the agent actually quoting, or earning a trivial score by doing nothing?
# - **Inventory exposure**: is it quietly taking too much directional risk?
# - **Clip fraction and approximate KL**: are PPO updates staying near the old policy?

# %%
def actor_critic_action_probs(model: ActorCriticNetwork, state):
    state_t = torch.as_tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
    with torch.no_grad():
        logits, value = model(state_t)
        dist = Categorical(logits=logits)
        probs = dist.probs.detach().cpu().numpy().squeeze(0)
    return probs, float(value.detach().cpu().squeeze(0))


def evaluate_actor_critic_mm(model: ActorCriticNetwork, n_episodes=100, greedy=True, seed=110_000):
    rows = []
    paths = []
    for ep in range(n_episodes):
        env = MiniMarketMakingEnv()
        state = env.reset(seed=seed + ep)
        done = False
        total_reward = 0.0
        fills = 0
        abs_inventory = []
        step = 0
        while not done:
            probs, value = actor_critic_action_probs(model, state)
            if greedy:
                action = int(np.argmax(probs))
            else:
                action = int(np.random.choice(len(probs), p=probs))
            next_state, reward, done, info = env.step(action)
            total_reward += reward
            fills += int(info["bid_fill"]) + int(info["ask_fill"])
            abs_inventory.append(abs(info["inventory"]))
            paths.append({
                "episode": ep, "step": step, "action": action, "reward": reward,
                "value_estimate": value, **info,
                **{f"prob_action_{i}": p for i, p in enumerate(probs)}
            })
            state = next_state
            step += 1
        rows.append({
            "episode": ep,
            "total_reward": total_reward,
            "final_wealth": info["wealth"],
            "fills": fills,
            "avg_abs_inventory": np.mean(abs_inventory),
        })
    return pd.DataFrame(rows), pd.DataFrame(paths)

ppo_eval, ppo_paths = evaluate_actor_critic_mm(ppo_model, n_episodes=100, greedy=True, seed=120_000)
ppo_eval.describe()

# %%
ac_eval, _ = evaluate_actor_critic_mm(ac_model, n_episodes=100, greedy=True, seed=121_000)

rl_comparison = pd.DataFrame([
    {
        "policy": "actor_critic_mc",
        "mean_reward": ac_eval["total_reward"].mean(),
        "std_reward": ac_eval["total_reward"].std(),
        "mean_final_wealth": ac_eval["final_wealth"].mean(),
        "mean_fills": ac_eval["fills"].mean(),
        "mean_abs_inventory": ac_eval["avg_abs_inventory"].mean(),
    },
    {
        "policy": "ppo_clipped",
        "mean_reward": ppo_eval["total_reward"].mean(),
        "std_reward": ppo_eval["total_reward"].std(),
        "mean_final_wealth": ppo_eval["final_wealth"].mean(),
        "mean_fills": ppo_eval["fills"].mean(),
        "mean_abs_inventory": ppo_eval["avg_abs_inventory"].mean(),
    },
])

comparison_table = pd.concat([baseline_table, rl_comparison], ignore_index=True).sort_values("mean_reward", ascending=False)
comparison_table

# %%
example_path = ppo_paths[ppo_paths["episode"] == 0].copy()
fig, axes = plt.subplots(5, 1, figsize=(12, 14), sharex=True)
example_path.set_index("step")["mid"].plot(ax=axes[0], title="PPO evaluation: mid price")
example_path.set_index("step")["inventory"].plot(ax=axes[1], title="PPO evaluation: inventory")
example_path.set_index("step")["wealth"].plot(ax=axes[2], title="PPO evaluation: wealth")
example_path.set_index("step")[["prob_action_0", "prob_action_1", "prob_action_2", "prob_action_3", "prob_action_4", "prob_action_5"]].plot(ax=axes[3], title="PPO action probabilities")
example_path.set_index("step")["value_estimate"].plot(ax=axes[4], title="PPO critic value estimate")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 15. Day 5-6 interview answers
#
# - **Why PPO stores old log probabilities**: PPO needs to compare the current policy to the behavior policy that generated the rollout. The stored log-probability lets us compute the probability ratio without keeping a frozen copy of every old policy.
# - **What the PPO ratio means**: $r_t(\theta)>1$ means the new policy makes the sampled action more likely than before; $r_t(\theta)<1$ means it makes that action less likely.
# - **Why clipping helps**: clipping limits how much a single update can increase or decrease the policy objective for a sampled action, reducing destructive policy jumps.
# - **Why PPO can reuse data for multiple epochs**: the rollout is still on-policy initially, and clipping discourages the policy from drifting too far while reusing that batch.
# - **What approximate KL and clip fraction diagnose**: large KL or high clip fraction suggest the policy update is too aggressive; lower the learning rate, reduce PPO epochs, or shrink the clip range.
# - **Why reward alone is insufficient in trading**: a policy may earn reward by taking hidden inventory risk. Always report inventory, fills, drawdowns or wealth volatility, and compare against simple rule-based baselines.
# - **PPO vs DQN**: DQN learns action values off-policy; PPO directly optimizes a stochastic policy on-policy using actor-critic advantages and clipped policy updates.

# %% [markdown]
# ## 16. Project report checklist for Week 11
#
# Use the notebook outputs to write a concise report section:
#
# 1. Explain REINFORCE, actor-critic, and PPO in one paragraph each.
# 2. Include the clipped PPO objective and define the ratio, advantage, and clip range.
# 3. Show training curves for return, value loss, entropy, approximate KL, and clip fraction.
# 4. Compare PPO with actor-critic and rule-based baselines.
# 5. Discuss whether the policy is truly market-making or merely avoiding risk.
# 6. State limitations honestly: synthetic fills, simplified price process, no latency, no queue position, and no transaction-cost calibration.
