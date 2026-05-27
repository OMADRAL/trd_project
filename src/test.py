import os
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from stable_baselines3 import PPO
from data_prep import get_universal_data
from env import UniversalTradingEnv
from sklearn.metrics import precision_score, recall_score, accuracy_score

SAVE_PATH = "plots/"
os.makedirs(SAVE_PATH, exist_ok=True)

# ── Load Model ─────────────────────────────────────────────────────────────
model = PPO.load("models/agi_trading_agent")

TEST_TICKERS = ["TSLA", "HOOD", "PLTR", "MCD", "XOM", "DIS", "BTC-USD"]
results_summary = []

for TICKER in TEST_TICKERS:
    print(f"\nTesting: {TICKER}")

    s, p, df_ohlc = get_universal_data(TICKER, "2023-01-01", "2025-01-01", seq_len=30)
    if s is None: continue

    env = UniversalTradingEnv(s, p)
    obs, _ = env.reset()

    net_worths, positions, daily_returns, drawdowns = [], [], [], []
    y_true, y_pred = [], [] # For ML Metrics
    peak = 10000.0

    while True:
        # 1. Predict
        action, _ = model.predict(obs, deterministic=True)
        current_p = env.prices[env.current_step]
        
        # 2. Step
        obs, _, done, _, info = env.step(action)
        nw = info['net_worth']

        # 3. Track Ground Truth vs Prediction (Directional)
        if env.current_step < len(env.prices):
            next_p = env.prices[env.current_step]
            actual_move = 1 if next_p > current_p else 0
            predicted_move = 1 if action[0] > 0.1 else 0 # 0.1 threshold for 'Long'
            y_true.append(actual_move)
            y_pred.append(predicted_move)

        # 4. Standard Metrics
        if nw > peak: peak = nw
        drawdown = (nw - peak) / peak * 100
        net_worths.append(nw)
        positions.append(float(action[0]))
        drawdowns.append(drawdown)

        if len(net_worths) > 1:
            daily_returns.append(((net_worths[-1] - net_worths[-2]) / net_worths[-2]) * 100)
        else:
            daily_returns.append(0.0)

        if done: break

    # ── Final Calculations ──────────────────────────────────────────
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall    = recall_score(y_true, y_pred, zero_division=0)
    accuracy  = accuracy_score(y_true, y_pred)
    
    dates     = df_ohlc.index[31:31+len(net_worths)]
    bh_return = (p[1:len(net_worths)+1] / p[0]) * 10000
    total_ret = ((net_worths[-1] - 10000) / 10000) * 100
    sharpe    = (np.mean(daily_returns) / (np.std(daily_returns) + 1e-9)) * np.sqrt(252)

    results_summary.append({
        'ticker': TICKER, 'final_ia': net_worths[-1], 'accuracy': accuracy, 
        'precision': precision, 'recall': recall, 'beat': net_worths[-1] > bh_return[-1]
    })

    # ── PLOT (4 Subplots) ───────────────────────────────────────────
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04,
        row_heights=[0.4, 0.2, 0.2, 0.2],
        subplot_titles=("Portfolio Performance", "Agent Position", "Drawdown (%)", "Daily Return (%)")
    )

    # Subplot 1: Equity Curve
    fig.add_trace(go.Scatter(x=dates, y=net_worths, name="AGI Agent", line=dict(color='#00FF00', width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=bh_return, name="Buy & Hold", line=dict(color='gray', dash='dash')), row=1, col=1)

    # Subplot 2: Positions
    pos_colors = ['#00CC00' if v > 0.1 else '#CC0000' if v < -0.1 else '#888888' for v in positions]
    fig.add_trace(go.Bar(x=dates, y=positions, name="Position", marker_color=pos_colors), row=2, col=1)

    # Subplot 3: Drawdown
    fig.add_trace(go.Scatter(x=dates, y=drawdowns, name="Drawdown", fill='tozeroy', line=dict(color='#FF4444')), row=3, col=1)

    # Subplot 4: Daily Returns
    ret_colors = ['#00CC00' if r > 0 else '#CC0000' for r in daily_returns]
    fig.add_trace(go.Bar(x=dates, y=daily_returns, name="Return %", marker_color=ret_colors), row=4, col=1)

    # ── UPDATED Metrics Annotation (Including Precision/Recall) ──────
    metrics_text = (
        f"Return: {total_ret:+.1f}% | Sharpe: {sharpe:.2f} | "
        f"Acc: {accuracy:.2f} | Prec: {precision:.2f} | Rec: {recall:.2f}"
    )

    fig.update_layout(
        title=f"AGI BACKTEST: {TICKER}",
        template="plotly_dark", height=1000, showlegend=True,
        annotations=[dict(
            xref='paper', yref='paper', x=0.5, y=-0.05,
            showarrow=False, text=metrics_text, font=dict(size=12, color="cyan")
        )]
    )

    fig.write_html(f"{SAVE_PATH}backtest_{TICKER}.html")

# ── Summary Table ──────────────────────────────────────────────────────────
print(f"\n{'Ticker':<8} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'Final $':>10} {'Result'}")
print("-" * 65)
for r in results_summary:
    res = "BEAT" if r['beat'] else "LOST"
    print(f"{r['ticker']:<8} {r['accuracy']:>10.2f} {r['precision']:>10.2f} {r['recall']:>10.2f} ${r['final_ia']:>9.0f} {res}")