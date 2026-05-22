# data_prep.py — OPTION B
import yfinance as yf
import pandas as pd
import numpy as np

def get_universal_data(ticker, start_date, end_date, seq_len=30):
    df = yf.download(ticker, start=start_date, end=end_date, progress=False)
    if df.empty:
        return None, None, None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    closes  = df['Close'].values.flatten()
    volumes = df['Volume'].values.flatten()
    highs   = df['High'].values.flatten()
    lows    = df['Low'].values.flatten()

    sequences, prices = [], []

    for i in range(seq_len, len(closes) - 1):
        window_close  = closes[i - seq_len:i]
        window_volume = volumes[i - seq_len:i]
        window_high   = highs[i - seq_len:i]
        window_low    = lows[i - seq_len:i]

        # Feature 1: log returns (scale-invariant, works for any asset)
        log_returns = np.log(
            window_close[1:] / (window_close[:-1] + 1e-9)
        )

        # Feature 2: high/low range ratio (volatility)
        hl_ratio = (window_high[1:] - window_low[1:]) / (window_close[1:] + 1e-9)

        # Feature 3: volume relative to window mean
        vol_mean   = window_volume.mean() + 1e-9
        rel_volume = window_volume[1:] / vol_mean

        # Feature 4: price position in recent range (momentum)
        roll_max       = np.maximum.accumulate(window_close[1:])
        roll_min       = np.minimum.accumulate(window_close[1:])
        price_position = (window_close[1:] - roll_min) / (roll_max - roll_min + 1e-9)

        # Shape: (seq_len-1, 4)
        features = np.stack([
            log_returns,
            hl_ratio,
            rel_volume,
            price_position
        ], axis=1)

        # Clip outliers (handles crypto spikes)
        features = np.clip(features, -3.0, 3.0)

        sequences.append(features.astype(np.float32))
        prices.append(closes[i])

    if len(sequences) == 0:
        return None, None, None

    return (
        np.array(sequences, dtype=np.float32),  # (T, seq_len-1, 4)
        np.array(prices,    dtype=np.float32),   # (T,)
        df
    )