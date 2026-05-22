# env.py — OPTION B (no separate risk manager)
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from collections import deque

class UniversalTradingEnv(gym.Env):
    def __init__(self, sequences, prices,
                 initial_balance=10000, transaction_fee=0.0015):
        super().__init__()
        self.sequences        = sequences   # (T, seq_len-1, 4)
        self.prices           = prices      # (T,)
        self.initial_balance  = initial_balance
        self.transaction_fee  = transaction_fee

        seq_len, input_dim = sequences.shape[1], sequences.shape[2]

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )
        # Flattened sequence + position + net_worth_ratio
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(seq_len * input_dim + 2,),
            dtype=np.float32
        )
        self.return_history = deque(maxlen=20)

    def reset(self, seed=None):
        self.current_step   = 0
        self.position       = 0.0
        self.net_worth      = self.initial_balance
        self.return_history = deque(maxlen=20)
        return self._get_obs(), {}

    def _get_obs(self):
        seq = self.sequences[self.current_step].flatten()
        ctx = np.array([
            self.position,
            self.net_worth / self.initial_balance - 1
        ], dtype=np.float32)
        return np.concatenate([seq, ctx]).astype(np.float32)

    def step(self, action):
        current_price = self.prices[self.current_step]
        desired_pos   = float(action[0])

        # Transaction cost
        delta = abs(desired_pos - self.position)
        if delta > 0.05:
            self.net_worth -= self.net_worth * self.transaction_fee * delta
            self.position   = desired_pos

        self.current_step += 1
        next_price   = self.prices[self.current_step]
        asset_return = (next_price - current_price) / current_price

        # PnL
        step_return    = self.position * asset_return
        self.net_worth *= (1 + step_return)
        self.return_history.append(step_return)

        # ── Universal reward (no SPY, works for any asset) ────────────
        # Sharpe-like component
        if len(self.return_history) >= 10:
            mean_r = np.mean(self.return_history)
            std_r  = np.std(self.return_history) + 1e-9
            sharpe_reward = np.clip(mean_r / std_r, -1.0, 1.0)  # ← tighter clip
        else:
            sharpe_reward = np.clip(step_return * 10, -1.0, 1.0)


        # Drawdown penalty
        drawdown         = min(0, self.net_worth / self.initial_balance - 1)
        drawdown_penalty = np.clip(drawdown * 2, -1.0, 0.0)
        # Direction bonus
        direction_correct = np.sign(self.position) == np.sign(asset_return)
        direction_bonus   = 0.02 if direction_correct else -0.01  # ← was 0.05/-0.02

        # Total reward now always in [-2, +2]
        reward = sharpe_reward + drawdown_penalty + direction_bonus
        reward = np.clip(reward, -2.0, 2.0)

        done = (self.current_step >= len(self.prices) - 1)
        return self._get_obs(), reward, done, False, {"net_worth": self.net_worth}