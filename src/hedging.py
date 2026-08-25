"""
Hedging Effectiveness Module
==============================
Measures how well an option position offsets the risk of holding the underlying.

Methods implemented
-------------------
1. Delta-hedge P&L  – hold –Δ options to neutralise first-order price risk.
2. Minimum-Variance Hedge Ratio  – OLS regression approach.
3. Hedge Effectiveness (HE)  – variance-reduction metric:
       HE = 1 – Var(hedged portfolio) / Var(unhedged portfolio)
4. Portfolio simulation over the observed spot-price path.

Reference: Hull, J.C. (2022) "Options, Futures, and Other Derivatives", 11e
"""

import numpy as np
import pandas as pd
from scipy.stats import pearsonr


# ---------------------------------------------------------------------------
# Delta-hedge portfolio
# ---------------------------------------------------------------------------

def delta_hedge_pnl(spot_entry, spot_exit,
                    option_delta_entry,
                    option_premium_entry, option_ltp_exit,
                    option_type='call',
                    n_shares=1):
    """
    Compute P&L of a delta-hedged position.

    Scenario: Investor holds n_shares of the stock and buys options as hedge.
              Hedge ratio (number of options) = n_shares / |delta|

    Parameters
    ----------
    spot_entry           : float – stock price on entry (May 15)
    spot_exit            : float – stock price on exit  (May 19)
    option_delta_entry   : float – delta of the hedge option on entry
    option_premium_entry : float – option premium paid on entry
    option_ltp_exit      : float – last traded option price on exit
    option_type          : 'call' or 'put'
    n_shares             : int   – number of shares held

    Returns
    -------
    dict with unhedged/hedged P&L components
    """
    hedge_ratio   = n_shares / abs(option_delta_entry)   # options needed
    stock_pnl     = n_shares * (spot_exit - spot_entry)
    option_pnl    = hedge_ratio * (option_ltp_exit - option_premium_entry)

    # For a put hedge: long put gains when stock falls  →  positive offset
    if option_type == 'put':
        hedged_pnl = stock_pnl + option_pnl
    else:
        # long call used as a standalone bet (not a classic hedge of stock)
        hedged_pnl = stock_pnl + option_pnl

    return {
        'n_shares':       n_shares,
        'hedge_ratio':    round(hedge_ratio, 4),
        'stock_pnl':      round(stock_pnl, 2),
        'option_pnl':     round(option_pnl, 2),
        'unhedged_pnl':   round(stock_pnl, 2),
        'hedged_pnl':     round(hedged_pnl, 2),
    }


# ---------------------------------------------------------------------------
# Minimum-Variance Hedge Ratio (OLS)
# ---------------------------------------------------------------------------

def mv_hedge_ratio(delta_S, delta_F):
    """
    Minimum-variance hedge ratio: h* = Cov(ΔS, ΔF) / Var(ΔF)

    Parameters
    ----------
    delta_S : array-like – changes in spot price
    delta_F : array-like – changes in futures / option price

    Returns
    -------
    dict with h*, correlation, R²
    """
    delta_S = np.asarray(delta_S, dtype=float)
    delta_F = np.asarray(delta_F, dtype=float)

    cov_mat = np.cov(delta_S, delta_F, ddof=1)
    h_star  = cov_mat[0, 1] / cov_mat[1, 1]
    rho, _  = pearsonr(delta_S, delta_F)
    r2      = rho ** 2

    return {'h_star': round(h_star, 4),
            'rho':    round(rho, 4),
            'R2':     round(r2, 4)}


# ---------------------------------------------------------------------------
# Hedge Effectiveness
# ---------------------------------------------------------------------------

def hedge_effectiveness(unhedged_returns, hedged_returns):
    """
    HE = 1 – Var(hedged) / Var(unhedged)

    A value of 1.0 = perfect hedge; 0 = no reduction in risk.
    """
    var_u = np.var(unhedged_returns, ddof=1)
    var_h = np.var(hedged_returns, ddof=1)
    if var_u == 0:
        return np.nan
    return round(1.0 - var_h / var_u, 4)


# ---------------------------------------------------------------------------
# Simulate hedged portfolio over a price path
# ---------------------------------------------------------------------------

def simulate_delta_hedge(spot_path, option_prices, deltas,
                          premium_entry, r=0.06, dt=1/365):
    """
    Dynamic delta-hedge simulation over a discrete price path.

    At each step, rebalance to maintain delta-neutral position.
    Track cumulative hedging cost and portfolio value.

    Parameters
    ----------
    spot_path      : 1-D array of spot prices (length N)
    option_prices  : 1-D array of option MTM prices (length N)
    deltas         : 1-D array of option deltas  (length N)
    premium_entry  : float – option price at t=0
    r              : float – daily risk-free rate (default 6% p.a.)
    dt             : float – time step in years

    Returns
    -------
    pd.DataFrame with columns: spot, option_price, delta, hedge_units,
                                stock_position, option_position, portfolio_value
    """
    N       = len(spot_path)
    records = []

    # initial position: long option, short delta shares
    hedge_units = deltas[0]          # shares to short
    cash        = hedge_units * spot_path[0] - premium_entry   # cash from short + option cost

    for i in range(N):
        S   = spot_path[i]
        opt = option_prices[i]
        d   = deltas[i]

        stock_pos  = -hedge_units * S      # short delta shares
        option_pos = opt
        portfolio  = stock_pos + option_pos + cash * np.exp(r * i * dt)

        records.append({
            'step':             i,
            'spot':             S,
            'option_price':     opt,
            'delta':            d,
            'hedge_units':      hedge_units,
            'stock_position':   stock_pos,
            'option_position':  option_pos,
            'cash':             cash * np.exp(r * i * dt),
            'portfolio_value':  portfolio,
        })

        # Rebalance at next step
        if i < N - 1:
            d_new      = deltas[i + 1]
            trade      = (d_new - hedge_units) * spot_path[i]  # cost to rebalance
            cash      -= trade
            hedge_units = d_new

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Moneyness-based hedge summary for a strip of options
# ---------------------------------------------------------------------------

def hedge_summary_table(options_df, spot_col='Underlying',
                         delta_col='Delta', pnl_col='PnL'):
    """
    Aggregate hedging statistics grouped by moneyness and option type.

    options_df must contain columns: OptionType, Moneyness,
                                     spot_col, delta_col, pnl_col
    """
    grp = options_df.groupby(['OptionType', 'Moneyness'])
    summary = grp.agg(
        count=(pnl_col, 'count'),
        mean_delta=(delta_col, 'mean'),
        mean_pnl=(pnl_col, 'mean'),
        total_pnl=(pnl_col, 'sum'),
        pnl_std=(pnl_col, 'std'),
    ).reset_index()
    return summary
