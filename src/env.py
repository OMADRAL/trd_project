import gymnasium as gym
from gymnasium import spaces
import numpy as np

class UniversalTradingEnv(gym.Env):
    def __init__(self, sequences, prices, initial_balance=10000, fee=0.001):
        super().__init__()
        self.sequences = sequences   
        self.prices = prices      
        self.initial_balance = initial_balance
        self.fee = fee

        self.action_space = spaces.Box(low=-1, high=1, shape=(1,), dtype=np.float32)
        # obs = flattened sequence + 2 context features
        obs_shape = sequences.shape[1] * sequences.shape[2] + 2
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_shape,), dtype=np.float32)

    def reset(self, seed=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.net_worth = self.initial_balance
        self.position = 0.0
        return self._get_obs(), {}

    def _get_obs(self):
        seq = self.sequences[self.current_step].flatten()
        ctx = np.array([self.position, (self.net_worth / self.initial_balance) - 1.0], dtype=np.float32)
        return np.concatenate([seq, ctx])

    def step(self, action):
        current_p = self.prices[self.current_step]
        target_pos = np.clip(float(action[0]), -1, 1)

        # Transaction Fee
        trade_diff = abs(target_pos - self.position)
        cost = self.net_worth * trade_diff * self.fee
        self.net_worth -= cost
        self.position = target_pos

        # Market Move
        self.current_step += 1
        next_p = self.prices[self.current_step]
        step_return = self.position * ((next_p - current_p) / current_p)
        
        self.net_worth *= (1.0 + step_return)
        
        # Reward: Return scaled + Loss Penalty (AGI research suggests asymmetric rewards work best)
        reward = step_return * 100.0
        if step_return < 0:
            reward *= 1.5 # Penalize losses harder to encourage capital preservation

        done = (self.current_step >= len(self.prices) - 1) or (self.net_worth < self.initial_balance * 0.4)
        return self._get_obs(), reward, done, False, {"net_worth": self.net_worth}