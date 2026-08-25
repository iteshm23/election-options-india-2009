"""
Visualization Module
=====================
Consistent, publication-quality charts for the election-options study.

All functions accept matplotlib Axes objects so they can be embedded
inside a multi-panel figure or saved individually.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import seaborn as sns

# ── Global style ──────────────────────────────────────────────────────────
PALETTE = {
    'profit': '#2ecc71',
    'loss':   '#e74c3c',
    'neutral':'#3498db',
    'accent': '#f39c12',
    'dark':   '#2c3e50',
    'grid':   '#ecf0f1',
}

def _setup_style():
    plt.rcParams.update({
        'figure.facecolor': 'white',
        'axes.facecolor':   'white',
        'axes.edgecolor':   '#555',
        'axes.labelcolor':  '#222',
        'axes.grid':        True,
        'grid.color':       '#ddd',
        'grid.linestyle':   '--',
        'grid.linewidth':   0.6,
        'xtick.color':      '#444',
        'ytick.color':      '#444',
        'font.family':      'DejaVu Sans',
        'font.size':        11,
    })

_setup_style()


# ── 1. Strategy payoff diagram ────────────────────────────────────────────

def plot_payoff(strat, ax=None, show_breakeven=True, title_suffix=''):
    """
    Plot profit-and-loss profile for a single strategy at expiry.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 5))
    else:
        fig = ax.figure

    x   = strat['spot_range']
    pnl = strat['pnl']

    # Fill profit / loss zones
    ax.fill_between(x, pnl, 0, where=(pnl >= 0),
                    alpha=0.25, color=PALETTE['profit'], label='Profit zone')
    ax.fill_between(x, pnl, 0, where=(pnl < 0),
                    alpha=0.25, color=PALETTE['loss'], label='Loss zone')
    ax.plot(x, pnl, color=PALETTE['dark'], linewidth=2.2, label=strat['name'])
    ax.axhline(0, color='#888', linewidth=1.0, linestyle='--')

    # Breakeven lines
    if show_breakeven:
        for be in strat['breakeven']:
            ax.axvline(be, color=PALETTE['accent'], linewidth=1.2,
                       linestyle=':', label=f'B/E ₹{be:.0f}')

    ax.set_xlabel('Nifty / Stock Price at Expiry  (₹)', fontsize=12)
    ax.set_ylabel('Profit / Loss  (₹ per unit)', fontsize=12)
    title = strat['name'] + (f'  –  {title_suffix}' if title_suffix else '')
    ax.set_title(title, fontsize=13, fontweight='bold', pad=10)
    ax.legend(loc='upper left', fontsize=9, framealpha=0.7)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f'₹{v:,.0f}'))
    return fig, ax


def plot_multi_strategies(strategies, ncols=2, suptitle='Options Strategy Payoff Profiles',
                           figsize=None):
    """
    Plot multiple strategies in a grid.
    """
    n     = len(strategies)
    nrows = (n + ncols - 1) // ncols
    if figsize is None:
        figsize = (ncols * 9, nrows * 5)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.array(axes).flatten()

    for i, strat in enumerate(strategies):
        plot_payoff(strat, ax=axes[i])

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(suptitle, fontsize=15, fontweight='bold', y=1.01)
    fig.tight_layout()
    return fig


# ── 2. Nifty price history ────────────────────────────────────────────────

def plot_nifty_history(df, date_col='Date', close_col='Close',
                       ax=None, events=None, title='CNX Nifty – Price History'):
    """
    Line chart of Nifty closing prices with optional event annotations.

    events : list of (date_str, label) tuples
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 5))

    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    ax.plot(df[date_col], df[close_col],
            color=PALETTE['neutral'], linewidth=2, marker='o', markersize=5)
    ax.fill_between(df[date_col], df[close_col].min() * 0.99, df[close_col],
                    alpha=0.12, color=PALETTE['neutral'])

    if events:
        for d, label in events:
            dt = pd.to_datetime(d)
            row = df[df[date_col] == dt]
            if not row.empty:
                y = float(row[close_col].iloc[0])
                ax.axvline(dt, color=PALETTE['accent'], linewidth=1.3, linestyle='--')
                ax.annotate(label, xy=(dt, y),
                            xytext=(10, 15), textcoords='offset points',
                            fontsize=9, color=PALETTE['accent'],
                            arrowprops=dict(arrowstyle='->', color=PALETTE['accent']))

    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel('Date')
    ax.set_ylabel('Closing Price (₹)')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f'₹{v:,.0f}'))
    plt.xticks(rotation=30)
    return ax.figure, ax


# ── 3. Implied volatility surface ────────────────────────────────────────

def plot_iv_surface(iv_df, strike_col='Strike', iv_col='IV',
                    option_type_col='OptionType', ax=None):
    """
    IV smile – plot implied volatility vs. strike for calls and puts.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 5))

    colors = {'Call': PALETTE['neutral'], 'Put': PALETTE['loss']}
    markers = {'Call': 'o', 'Put': 's'}

    for otype, grp in iv_df.groupby(option_type_col):
        grp_clean = grp.dropna(subset=[iv_col])
        ax.plot(grp_clean[strike_col], grp_clean[iv_col] * 100,
                marker=markers.get(otype, 'o'),
                color=colors.get(otype, PALETTE['dark']),
                linewidth=2, markersize=7, label=otype)

    ax.set_xlabel('Strike Price (₹)', fontsize=12)
    ax.set_ylabel('Implied Volatility (%)', fontsize=12)
    ax.set_title('Implied Volatility Smile – Nifty Options (May 15, 2009)',
                 fontsize=13, fontweight='bold')
    ax.legend()
    return ax.figure, ax


# ── 4. Stock return bar chart ─────────────────────────────────────────────

def plot_stock_returns(df, symbol_col='Symbol', return_col='Return_Pct',
                       industry_col='Industry', ax=None, title=None):
    """
    Horizontal bar chart of Nifty 50 stock returns, colour-coded by return level.
    """
    df = df.sort_values(return_col, ascending=True).reset_index(drop=True)
    if ax is None:
        fig, ax = plt.subplots(figsize=(11, 14))

    colours = [PALETTE['loss'] if r < 5 else
               (PALETTE['accent'] if r < 15 else PALETTE['profit'])
               for r in df[return_col]]

    bars = ax.barh(df[symbol_col], df[return_col], color=colours, edgecolor='white', height=0.7)

    # Value labels
    for bar, val in zip(bars, df[return_col]):
        ax.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2,
                f'{val:.1f}%', va='center', fontsize=8.5)

    ax.axvline(df[return_col].mean(), color=PALETTE['dark'],
               linewidth=1.5, linestyle='--', label=f'Mean {df[return_col].mean():.1f}%')
    ax.set_xlabel('Return % (May 15 → May 19, 2009)', fontsize=12)
    ax.set_title(title or 'Nifty 50 Stock Returns – Election Rally', fontsize=13, fontweight='bold')
    ax.legend()

    # Legend patches
    patches = [
        mpatches.Patch(color=PALETTE['loss'],   label='< 5% (Underperformer)'),
        mpatches.Patch(color=PALETTE['accent'],  label='5–15% (Market-paced)'),
        mpatches.Patch(color=PALETTE['profit'], label='> 15% (Outperformer)'),
    ]
    ax.legend(handles=patches, loc='lower right', fontsize=9)
    return ax.figure, ax


# ── 5. Industry-level box plot ────────────────────────────────────────────

def plot_industry_returns(df, return_col='Return_Pct', industry_col='Industry', ax=None):
    """Box-plot of returns by sector."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))

    order = (df.groupby(industry_col)[return_col].median()
               .sort_values(ascending=False).index.tolist())

    sns.boxplot(data=df, x=industry_col, y=return_col, order=order,
                palette='Blues', ax=ax, width=0.5)
    ax.axhline(df[return_col].mean(), color=PALETTE['loss'],
               linestyle='--', linewidth=1.3, label='Overall mean')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha='right', fontsize=9)
    ax.set_title('Returns by Industry Sector – May 2009 Election Rally', fontsize=13, fontweight='bold')
    ax.set_ylabel('Return %')
    ax.legend()
    return ax.figure, ax


# ── 6. Hedging effectiveness bar ─────────────────────────────────────────

def plot_hedge_comparison(labels, unhedged_pnls, hedged_pnls,
                           ax=None, title='Delta-Hedge Effectiveness'):
    """Side-by-side bars comparing hedged vs. unhedged P&L."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 5))

    x  = np.arange(len(labels))
    w  = 0.35
    ax.bar(x - w/2, unhedged_pnls, w, label='Unhedged',
           color=PALETTE['loss'], alpha=0.8)
    ax.bar(x + w/2, hedged_pnls, w, label='Delta-Hedged',
           color=PALETTE['profit'], alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel('P&L per 100 shares (₹)', fontsize=12)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f'₹{v:,.0f}'))
    return ax.figure, ax


# ── 7. Circuit breaker diagram ────────────────────────────────────────────

def plot_circuit_scenario(df_jan08, df_may09, ax=None):
    """Two-panel chart contrasting Jan 2008 crash with May 2009 rally."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for df, ax_, label, color in [
        (df_jan08, ax1, 'Jan 2008 – Lower Circuit Crash', PALETTE['loss']),
        (df_may09, ax2, 'May 2009 – Upper Circuit Rally', PALETTE['profit']),
    ]:
        d = df.copy()
        d['Date'] = pd.to_datetime(d['Date'])
        ax_.plot(d['Date'], d['Close'], color=color, linewidth=2.2, marker='o')
        ax_.fill_between(d['Date'], d['Close'].min() * 0.97, d['Close'],
                         alpha=0.15, color=color)
        ax_.set_title(label, fontsize=12, fontweight='bold')
        ax_.set_ylabel('Nifty Close (₹)')
        ax_.tick_params(axis='x', rotation=30)
        ax_.yaxis.set_major_formatter(mticker.FuncFormatter(
            lambda v, _: f'{v:,.0f}'))

    fig.suptitle('NSE Nifty – Circuit Breaker Events', fontsize=14, fontweight='bold')
    fig.tight_layout()
    return fig
