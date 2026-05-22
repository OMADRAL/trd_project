# test.py — OPTION B (with full diagrams)
import os
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from stable_baselines3 import PPO
from data_prep import get_universal_data
from env import UniversalTradingEnv

SAVE_PATH = "plots/"
os.makedirs(SAVE_PATH, exist_ok=True)

# ── Load ONE model ─────────────────────────────────────────────────────────
model = PPO.load("models/universal_agent")

# test.py
TRAINING_TICKERS = [
    'AAPL','MSFT','TSLA','NVDA','JPM','AMZN','META',
    'SPY','QQQ','GLD','KO','PG','JNJ','WMT','V',
    'NFLX','SNAP','UBER','BABA','TSM'
]
TEST_TICKERS = [
    "TSLA",   # seen — baseline
    "HOOD",   # unseen — volatile fintech
    "PLTR",   # unseen — volatile tech
    "MCD",    # unseen — defensive
    "XOM",    # unseen — energy sector
    "DIS",    # unseen — media/entertainment
]

results_summary = []

for TICKER in TEST_TICKERS:
    print(f"\n{'='*50}")
    print(f"Testing: {TICKER} ({'SEEN' if TICKER in TRAINING_TICKERS else 'UNSEEN'})")

    s, p, df_ohlc = get_universal_data(TICKER, "2023-01-01", "2025-01-01", seq_len=30)
    if s is None:
        print(f"No data, skipping.")
        continue

    env    = UniversalTradingEnv(s, p)
    obs, _ = env.reset()

    net_worths     = []
    positions      = []
    daily_returns  = []
    drawdowns      = []
    peak           = 10000.0

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, info = env.step(action)

        nw = info['net_worth']

        # Track peak for drawdown calculation
        if nw > peak:
            peak = nw
        drawdown = (nw - peak) / peak * 100  # in %

        net_worths.append(nw)
        positions.append(float(action[0]))
        drawdowns.append(drawdown)

        if len(net_worths) > 1:
            ret = (net_worths[-1] - net_worths[-2]) / (net_worths[-2] + 1e-9) * 100
            daily_returns.append(ret)
        else:
            daily_returns.append(0.0)

        if done:
            break

    # ── Metrics ───────────────────────────────────────────────────────
    dates     = df_ohlc.index[1:len(net_worths)+1]
    bh_return = (p[1:len(net_worths)+1] / p[0]) * 10000
    final_ia  = net_worths[-1]
    final_bh  = bh_return[-1]
    beat      = final_ia > final_bh

    total_return   = (final_ia - 10000) / 10000 * 100
    bh_total       = (final_bh - 10000) / 10000 * 100
    max_drawdown   = min(drawdowns)
    sharpe         = (np.mean(daily_returns) / (np.std(daily_returns) + 1e-9)) * np.sqrt(252)
    win_days       = sum(1 for r in daily_returns if r > 0)
    win_rate       = win_days / max(1, len(daily_returns)) * 100
    long_days      = sum(1 for p_ in positions if p_ > 0.1)
    short_days     = sum(1 for p_ in positions if p_ < -0.1)
    flat_days      = len(positions) - long_days - short_days

    results_summary.append({
        'ticker': TICKER, 'final_ia': final_ia,
        'final_bh': final_bh, 'beat': beat,
        'seen': TICKER in TRAINING_TICKERS,
        'sharpe': sharpe, 'max_dd': max_drawdown,
        'win_rate': win_rate
    })

    print(f"IA:  ${final_ia:,.2f} (+{total_return:.1f}%)")
    print(f"B&H: ${final_bh:,.2f} (+{bh_total:.1f}%)")
    print(f"Sharpe: {sharpe:.2f} | MaxDD: {max_drawdown:.1f}% | WinRate: {win_rate:.1f}%")
    print(f"{' Beat market' if beat else ' Underperformed'}")

    # ── Plot (4 subplots like Option A) ───────────────────────────────
    seen_label = "SEEN (training)" if TICKER in TRAINING_TICKERS else "UNSEEN (generalization)"

    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.40, 0.20, 0.20, 0.20],
        subplot_titles=(
            " Portfolio Performance",
            " Agent Position [-1=Short, 0=Flat, 1=Long]",
            " Drawdown (%)",
            " Daily Return (%)"
        )
    )

    # Row 1 — Net Worth vs Buy & Hold
    fig.add_trace(go.Scatter(
        x=dates, y=net_worths,
        name="IA Net Worth",
        line=dict(color='#00FF00', width=2)
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=dates, y=bh_return,
        name="Buy & Hold",
        line=dict(color='gray', dash='dash', width=1.5)
    ), row=1, col=1)

    # Shade area between IA and B&H
    fig.add_trace(go.Scatter(
        x=list(dates) + list(dates[::-1]),
        y=net_worths + list(bh_return[::-1]),
        fill='toself',
        fillcolor='rgba(0,255,0,0.05)',
        line=dict(color='rgba(255,255,255,0)'),
        showlegend=False
    ), row=1, col=1)

    # Row 2 — Agent Position
    pos_colors = [
        '#00CC00' if v > 0.1 else '#CC0000' if v < -0.1 else '#888888'
        for v in positions
    ]
    fig.add_trace(go.Bar(
        x=dates, y=positions,
        name="Position",
        marker_color=pos_colors
    ), row=2, col=1)

    # Zero line for position
    fig.add_hline(y=0, line_dash="dash", line_color="white",
                  line_width=0.5, row=2, col=1)

    # Row 3 — Drawdown
    fig.add_trace(go.Scatter(
        x=dates, y=drawdowns,
        name="Drawdown",
        fill='tozeroy',
        line=dict(color='#FF4444', width=1),
        fillcolor='rgba(255,68,68,0.3)'
    ), row=3, col=1)

    # Row 4 — Daily Returns
    ret_colors = ['#00CC00' if r > 0 else '#CC0000' for r in daily_returns]
    fig.add_trace(go.Bar(
        x=dates, y=daily_returns,
        name="Daily Return %",
        marker_color=ret_colors
    ), row=4, col=1)

    # ── Annotations (metrics box) ──────────────────────────────────────
    metrics_text = (
        f"IA Return: {total_return:+.1f}%  |  "
        f"B&H Return: {bh_total:+.1f}%  |  "
        f"Sharpe: {sharpe:.2f}  |  "
        f"Max Drawdown: {max_drawdown:.1f}%  |  "
        f"Win Rate: {win_rate:.1f}%  |  "
        f"Long: {long_days}d  Short: {short_days}d  Flat: {flat_days}d"
    )

    fig.update_layout(
        title=dict(
            text=(
                f"BACKTEST — ONE UNIVERSAL MODEL — [{seen_label}]<br>"
                f"<sup>{TICKER} | IA: ${final_ia:,.2f} vs B&H: ${final_bh:,.2f} "
                f"| {' Beat Market' if beat else ' Underperformed'}</sup>"
            ),
            font=dict(size=16)
        ),
        template="plotly_dark",
        height=1200,
        showlegend=True,
        legend=dict(x=0.01, y=0.99),
        annotations=[dict(
            xref='paper', yref='paper',
            x=0.5, y=-0.03,
            showarrow=False,
            text=metrics_text,
            font=dict(size=11, color='white'),
            bgcolor='rgba(255,255,255,0.1)',
            bordercolor='white',
            borderwidth=1
        )]
    )

    # Y-axis labels
    fig.update_yaxes(title_text="Portfolio ($)", row=1, col=1)
    fig.update_yaxes(title_text="Position",      row=2, col=1)
    fig.update_yaxes(title_text="Drawdown (%)",  row=3, col=1)
    fig.update_yaxes(title_text="Return (%)",    row=4, col=1)

    # Save
    file_name = f"{SAVE_PATH}backtest_{TICKER}.html"
    fig.write_html(file_name)
    print(f" Chart saved: {file_name}")

# ── Final summary table ────────────────────────────────────────────────────
print(f"\n{'='*75}")
print(f"{'UNIVERSAL MODEL — GENERALIZATION RESULTS':^75}")
print(f"{'='*75}")
print(f"{'Ticker':<8} {'Status':<12} {'IA':>10} {'B&H':>10} "
      f"{'Sharpe':>8} {'MaxDD':>8} {'WinRate':>9} {'Result':>8}")
print(f"{'-'*75}")

for r in results_summary:
    status = " SEEN"  if r['seen'] else " UNSEEN"
    result = " Beat"  if r['beat'] else " Lost"
    print(
        f"{r['ticker']:<8} {status:<12} "
        f"${r['final_ia']:>9,.0f} ${r['final_bh']:>9,.0f} "
        f"{r['sharpe']:>8.2f} {r['max_dd']:>7.1f}% "
        f"{r['win_rate']:>8.1f}% {result:>8}"
    )

unseen   = [r for r in results_summary if not r['seen']]
gen_rate = sum(1 for r in unseen if r['beat']) / max(1, len(unseen))

print(f"\n Generalization rate on UNSEEN stocks: {gen_rate*100:.0f}%")
print(f"   (AGI target: >50%)")
print(f"\n All charts saved in: {SAVE_PATH}")