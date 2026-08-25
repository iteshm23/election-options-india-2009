"""
Options Strategy Module
========================
Builds payoff profiles and P&L tables for standard strategies:

  Bullish  : Long Call, Bull Call Spread, Covered Call
  Bearish  : Long Put, Bear Put Spread, Protective Put
  Volatile : Long Straddle, Long Strangle
  Neutral  : Short Straddle, Iron Condor (bonus)

Each function returns a dict with:
  - 'name'         : strategy label
  - 'legs'         : list of leg descriptions
  - 'max_profit'   : theoretical max profit
  - 'max_loss'     : theoretical max loss
  - 'breakeven'    : list of breakeven points
  - 'spot_range'   : np.array of spot prices
  - 'payoff'       : np.array of payoffs at expiry
  - 'pnl'          : np.array of net P&L (after premium)
"""

import numpy as np


def _call_payoff(S_arr, K):
    return np.maximum(S_arr - K, 0.0)


def _put_payoff(S_arr, K):
    return np.maximum(K - S_arr, 0.0)


def _spot_range(S, width=0.40, n=500):
    low  = S * (1 - width)
    high = S * (1 + width)
    return np.linspace(low, high, n)


# -------------------------------------------------------------------------
# 1. Long Call  (aggressive bullish)
# -------------------------------------------------------------------------

def long_call(S, K, premium, spot_range=None):
    """Buy one call option."""
    if spot_range is None:
        spot_range = _spot_range(S)
    payoff = _call_payoff(spot_range, K)
    pnl    = payoff - premium
    return {
        'name':       f'Long Call (K={K})',
        'legs':       [f'Buy Call K={K} @ ₹{premium}'],
        'max_profit': 'Unlimited',
        'max_loss':   -premium,
        'breakeven':  [K + premium],
        'spot_range': spot_range,
        'payoff':     payoff,
        'pnl':        pnl,
    }


# -------------------------------------------------------------------------
# 2. Bull Call Spread  (defensive bullish)
# -------------------------------------------------------------------------

def bull_call_spread(S, K_low, K_high, prem_low, prem_high, spot_range=None):
    """Buy lower-strike call, sell higher-strike call."""
    if spot_range is None:
        spot_range = _spot_range(S)
    net_premium = prem_low - prem_high
    payoff = (_call_payoff(spot_range, K_low)
              - _call_payoff(spot_range, K_high))
    pnl    = payoff - net_premium
    return {
        'name':       f'Bull Call Spread (K={K_low}/{K_high})',
        'legs':       [f'Buy Call K={K_low} @ ₹{prem_low}',
                       f'Sell Call K={K_high} @ ₹{prem_high}'],
        'max_profit': (K_high - K_low) - net_premium,
        'max_loss':   -net_premium,
        'breakeven':  [K_low + net_premium],
        'spot_range': spot_range,
        'payoff':     payoff,
        'pnl':        pnl,
    }


# -------------------------------------------------------------------------
# 3. Long Straddle  (volatile – market-neutral direction)
# -------------------------------------------------------------------------

def long_straddle(S, K, call_prem, put_prem, spot_range=None):
    """Buy ATM call and ATM put at the same strike."""
    if spot_range is None:
        spot_range = _spot_range(S)
    total_premium = call_prem + put_prem
    payoff = _call_payoff(spot_range, K) + _put_payoff(spot_range, K)
    pnl    = payoff - total_premium
    return {
        'name':       f'Long Straddle (K={K})',
        'legs':       [f'Buy Call K={K} @ ₹{call_prem}',
                       f'Buy Put  K={K} @ ₹{put_prem}'],
        'max_profit': 'Unlimited',
        'max_loss':   -total_premium,
        'breakeven':  [K - total_premium, K + total_premium],
        'spot_range': spot_range,
        'payoff':     payoff,
        'pnl':        pnl,
    }


# -------------------------------------------------------------------------
# 4. Long Strangle  (volatile – cheaper than straddle)
# -------------------------------------------------------------------------

def long_strangle(S, K_put, K_call, put_prem, call_prem, spot_range=None):
    """Buy OTM put (K_put < S) and OTM call (K_call > S)."""
    if spot_range is None:
        spot_range = _spot_range(S)
    total_premium = call_prem + put_prem
    payoff = _call_payoff(spot_range, K_call) + _put_payoff(spot_range, K_put)
    pnl    = payoff - total_premium
    return {
        'name':       f'Long Strangle (K_put={K_put}, K_call={K_call})',
        'legs':       [f'Buy Put  K={K_put}  @ ₹{put_prem}',
                       f'Buy Call K={K_call} @ ₹{call_prem}'],
        'max_profit': 'Unlimited',
        'max_loss':   -total_premium,
        'breakeven':  [K_put - total_premium, K_call + total_premium],
        'spot_range': spot_range,
        'payoff':     payoff,
        'pnl':        pnl,
    }


# -------------------------------------------------------------------------
# 5. Long Put  (bearish / protective)
# -------------------------------------------------------------------------

def long_put(S, K, premium, spot_range=None):
    """Buy one put option."""
    if spot_range is None:
        spot_range = _spot_range(S)
    payoff = _put_payoff(spot_range, K)
    pnl    = payoff - premium
    return {
        'name':       f'Long Put (K={K})',
        'legs':       [f'Buy Put K={K} @ ₹{premium}'],
        'max_profit': K - premium,
        'max_loss':   -premium,
        'breakeven':  [K - premium],
        'spot_range': spot_range,
        'payoff':     payoff,
        'pnl':        pnl,
    }


# -------------------------------------------------------------------------
# 6. Bear Put Spread  (defensive bearish)
# -------------------------------------------------------------------------

def bear_put_spread(S, K_high, K_low, prem_high, prem_low, spot_range=None):
    """Buy higher-strike put, sell lower-strike put."""
    if spot_range is None:
        spot_range = _spot_range(S)
    net_premium = prem_high - prem_low
    payoff = (_put_payoff(spot_range, K_high)
              - _put_payoff(spot_range, K_low))
    pnl    = payoff - net_premium
    return {
        'name':       f'Bear Put Spread (K={K_high}/{K_low})',
        'legs':       [f'Buy Put  K={K_high} @ ₹{prem_high}',
                       f'Sell Put K={K_low}  @ ₹{prem_low}'],
        'max_profit': (K_high - K_low) - net_premium,
        'max_loss':   -net_premium,
        'breakeven':  [K_high - net_premium],
        'spot_range': spot_range,
        'payoff':     payoff,
        'pnl':        pnl,
    }


# -------------------------------------------------------------------------
# 7. Protective Put  (equity + long put)
# -------------------------------------------------------------------------

def protective_put(S, K, premium, spot_range=None):
    """Hold the underlying + buy a put as insurance."""
    if spot_range is None:
        spot_range = _spot_range(S)
    stock_pnl = spot_range - S
    put_pnl   = _put_payoff(spot_range, K) - premium
    pnl       = stock_pnl + put_pnl
    return {
        'name':       f'Protective Put (K={K})',
        'legs':       [f'Long Stock @ ₹{S}',
                       f'Buy Put K={K} @ ₹{premium}'],
        'max_profit': 'Unlimited',
        'max_loss':   -(S - K + premium),
        'breakeven':  [S + premium],
        'spot_range': spot_range,
        'payoff':     pnl,   # combined payoff IS the P&L
        'pnl':        pnl,
    }


# -------------------------------------------------------------------------
# Utility: summarise a strategy into a printable table
# -------------------------------------------------------------------------

def strategy_summary(strat):
    """Print a short text summary of a strategy."""
    lines = [
        f"\n{'='*55}",
        f"  Strategy : {strat['name']}",
        f"{'='*55}",
    ]
    for i, leg in enumerate(strat['legs'], 1):
        lines.append(f"  Leg {i}: {leg}")
    mp = strat['max_profit']
    ml = strat['max_loss']
    lines.append(f"  Max Profit : {'₹'+str(round(mp,2)) if isinstance(mp, float) else mp}")
    lines.append(f"  Max Loss   : ₹{round(ml, 2)}")
    bes = ', '.join(f'₹{round(b,2)}' for b in strat['breakeven'])
    lines.append(f"  Breakeven  : {bes}")
    lines.append(f"{'='*55}")
    return '\n'.join(lines)


# -------------------------------------------------------------------------
# Utility: compute realised P&L at a given spot
# -------------------------------------------------------------------------

def realised_pnl(strat, spot_at_expiry):
    """Interpolate (or compute) the strategy P&L at a specific spot."""
    idx = np.argmin(np.abs(strat['spot_range'] - spot_at_expiry))
    return float(strat['pnl'][idx])
