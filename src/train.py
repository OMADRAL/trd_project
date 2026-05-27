import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from data_prep import get_universal_data
from env import UniversalTradingEnv
from agi_network import AGIFeatureExtractor

def make_env(s, p):
    return lambda: UniversalTradingEnv(s, p)

if __name__ == '__main__':
    tickers = ['AAPL', 'MSFT', 'TSLA', 'SPY', 'QQQ', 'GLD', 'BTC-USD', 'NVDA', 'BABA', 'V']
    periods = [("2015-01-01", "2023-01-01"), ("2020-01-01", "2022-01-01")]

    envs_list = []
    for ticker in tickers:
        for start, end in periods:
            s, p, _ = get_universal_data(ticker, start, end)
            if s is not None:
                envs_list.append(make_env(s, p))
                print(f"Loaded {ticker}")

    venv = DummyVecEnv(envs_list)

    policy_kwargs = dict(
        features_extractor_class=AGIFeatureExtractor,
        features_extractor_kwargs=dict(seq_len=30, input_dim=4, d_model=128),
        net_arch=dict(pi=[128, 64], vf=[128, 64])
    )

    model = PPO("MlpPolicy", venv, policy_kwargs=policy_kwargs, verbose=1, 
                batch_size=512, n_steps=1024, learning_rate=2e-4)
    
    model.learn(total_timesteps=1_500_000)
    model.save("models/agi_trading_agent")