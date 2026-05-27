import yfinance as yf
import pandas as pd
import numpy as np

def get_universal_data(ticker, start_date, end_date, seq_len=30):
    df = yf.download(ticker, start=start_date, end=end_date, progress=False)
    if df.empty or len(df) < seq_len + 20: return None, None, None
    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)

    # 1. Feature Engineering
    log_ret = np.log(df['Close'] / df['Close'].shift(1))
    volat = (df['High'] - df['Low']) / df['Close']
    rel_vol = df['Volume'] / (df['Volume'].rolling(20).mean() + 1e-9)
    
    # Rolling Z-Score Normalization (Critical for AGI)
    def z_score(series, window=20):
        return (series - series.rolling(window).mean()) / (series.rolling(window).std() + 1e-9)

    df['f_ret'] = z_score(log_ret)
    df['f_volat'] = z_score(volat)
    df['f_volum'] = z_score(rel_vol)
    df['f_pos'] = (df['Close'] - df['Close'].rolling(20).min()) / (df['Close'].rolling(20).max() - df['Close'].rolling(20).min() + 1e-9)

    df = df.dropna()
    features = df[['f_ret', 'f_volat', 'f_volum', 'f_pos']].values.astype(np.float32)
    closes = df['Close'].values.astype(np.float32)

    sequences, prices = [], []
    for i in range(seq_len, len(features)):
        sequences.append(features[i-seq_len:i])
        prices.append(closes[i])
        
    return np.array(sequences), np.array(prices), df