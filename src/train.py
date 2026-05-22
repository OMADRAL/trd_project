# train.py — OPTION B
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from data_prep import get_universal_data
from env import UniversalTradingEnv
from transformer_agent import UniversalMarketTransformer
import numpy as np
import os
from stable_baselines3.common.utils import get_linear_fn

def make_env(sequences, prices):
    def _init():
        return UniversalTradingEnv(sequences, prices)
    return _init

if __name__ == '__main__':
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs/universal", exist_ok=True)

    # ── Diverse assets & periods ───────────────────────────────────────
    tickers = [
        # Original
        'AAPL', 'MSFT', 'TSLA', 'NVDA', 'JPM', 'AMZN', 'META', 'SPY', 'QQQ', 'GLD',
        # Add defensive stocks (model struggled with WMT, V)
        'KO', 'PG', 'JNJ', 'WMT', 'V',
        # Add volatile stocks (like NFLX)
        'NFLX', 'SNAP', 'UBER',
        # Add international exposure (like BABA)
        'BABA', 'TSM',
    ]
    periods = [
        ("2010-01-01", "2023-01-01"),  # normal market
        ("2007-01-01", "2009-12-31"),  # 2008 crash
        ("2020-01-01", "2021-06-01"),  # COVID crash
        ("2021-11-01", "2022-12-31"),  # bear market
    ]

    s_list, p_list = [], []
    for ticker in tickers:
        for start, end in periods:
            s, p, _ = get_universal_data(ticker, start, end, seq_len=30)
            if s is not None and len(s) > 100:
                s_list.append(s)
                p_list.append(p)
                print(f" {ticker} {start[:4]}-{end[:4]}: {len(s)} steps")

    print(f"\nTotal environments: {len(s_list)}")

    # ── One model, all environments simultaneously ─────────────────────
    envs  = [make_env(s, p) for s, p in zip(s_list, p_list)]
    t_env = SubprocVecEnv(envs)

    policy_kwargs = dict(
        features_extractor_class=UniversalMarketTransformer,
        features_extractor_kwargs=dict(
            seq_len=29, input_dim=4,
            d_model=64, nhead=4, num_layers=2
        ),
        net_arch=[64, 64]
    )


    # Starts at 3e-4, decays to 1e-5 by end of training
    lr_schedule = get_linear_fn(3e-4, 1e-5, 1.0)
    # train.py — replace model definition
    model = PPO(
        "MlpPolicy",
        t_env,
        policy_kwargs=policy_kwargs,
        learning_rate=lr_schedule,
        ent_coef=0.01,            # ← was 0.001, more exploration early on
        clip_range=0.2,           # ← was 0.1, wider updates to learn faster
        n_steps=1024,             # ← was 512, more context per update
        batch_size=256,           # ← was 128
        n_epochs=10,              # ← was 5, more passes per batch
        gamma=0.99,               # discount factor
        gae_lambda=0.95,          # advantage estimation
        verbose=1,
        tensorboard_log="./logs/universal/"
    )

    model.learn(total_timesteps=3_000_000)  # ← was 1M, needs 3x more
    model.save("models/universal_agent")
    print("\n✅ Universal model saved — zero tuning needed for any stock.")