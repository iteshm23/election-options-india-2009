"""
Black-Scholes Options Pricing Module
=====================================
Implements:
  - BSM call / put pricing
  - Greeks (delta, gamma, vega, theta, rho)
  - Implied Volatility via Newton-Raphson bisection
  - Binomial (CRR) pricer for American options

Reference: Black & Scholes (1973), Cox, Ross & Rubinstein (1979)
"""

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq


# ---------------------------------------------------------------------------
# Black-Scholes-Merton (European)
# ---------------------------------------------------------------------------

def _d1d2(S, K, T, r, sigma):
    """Compute d1 and d2 for BSM formula."""
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


def bsm_call(S, K, T, r, sigma):
    """
    Black-Scholes-Merton European call price.

    Parameters
    ----------
    S     : float  – spot price
    K     : float  – strike price
    T     : float  – time to expiry (years)
    r     : float  – risk-free rate (annual, continuous)
    sigma : float  – implied volatility (annual)

    Returns
    -------
    float – theoretical call price
    """
    if T <= 0:
        return max(S - K, 0.0)
    d1, d2 = _d1d2(S, K, T, r, sigma)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bsm_put(S, K, T, r, sigma):
    """Black-Scholes-Merton European put price."""
    if T <= 0:
        return max(K - S, 0.0)
    d1, d2 = _d1d2(S, K, T, r, sigma)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


# ---------------------------------------------------------------------------
# Greeks
# ---------------------------------------------------------------------------

def delta(S, K, T, r, sigma, option_type='call'):
    """Option delta (rate of change of price w.r.t. spot)."""
    if T <= 0:
        return 1.0 if (option_type == 'call' and S > K) else 0.0
    d1, _ = _d1d2(S, K, T, r, sigma)
    if option_type == 'call':
        return norm.cdf(d1)
    else:
        return norm.cdf(d1) - 1


def gamma(S, K, T, r, sigma):
    """Option gamma (rate of change of delta w.r.t. spot)."""
    if T <= 0:
        return 0.0
    d1, _ = _d1d2(S, K, T, r, sigma)
    return norm.pdf(d1) / (S * sigma * np.sqrt(T))


def vega(S, K, T, r, sigma):
    """Option vega (sensitivity to 1-unit change in volatility)."""
    if T <= 0:
        return 0.0
    d1, _ = _d1d2(S, K, T, r, sigma)
    return S * norm.pdf(d1) * np.sqrt(T) / 100   # per 1% change in vol


def theta(S, K, T, r, sigma, option_type='call'):
    """Option theta (daily time decay, in price per calendar day)."""
    if T <= 0:
        return 0.0
    d1, d2 = _d1d2(S, K, T, r, sigma)
    term1 = -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
    if option_type == 'call':
        return (term1 - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
    else:
        return (term1 + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365


def rho(S, K, T, r, sigma, option_type='call'):
    """Option rho (sensitivity to 1% change in risk-free rate)."""
    if T <= 0:
        return 0.0
    _, d2 = _d1d2(S, K, T, r, sigma)
    if option_type == 'call':
        return K * T * np.exp(-r * T) * norm.cdf(d2) / 100
    else:
        return -K * T * np.exp(-r * T) * norm.cdf(-d2) / 100


def all_greeks(S, K, T, r, sigma, option_type='call'):
    """Return all Greeks as a dict."""
    return {
        'price':  bsm_call(S, K, T, r, sigma) if option_type == 'call' else bsm_put(S, K, T, r, sigma),
        'delta':  delta(S, K, T, r, sigma, option_type),
        'gamma':  gamma(S, K, T, r, sigma),
        'vega':   vega(S, K, T, r, sigma),
        'theta':  theta(S, K, T, r, sigma, option_type),
        'rho':    rho(S, K, T, r, sigma, option_type),
    }


# ---------------------------------------------------------------------------
# Implied Volatility
# ---------------------------------------------------------------------------

def implied_vol(market_price, S, K, T, r, option_type='call',
                lower=1e-6, upper=10.0):
    """
    Compute implied volatility using Brent's method.

    Returns NaN if no solution is found in [lower, upper].
    """
    if T <= 0 or market_price <= 0:
        return np.nan

    pricer = bsm_call if option_type == 'call' else bsm_put

    # Intrinsic-value check
    intrinsic = max(S - K, 0.0) if option_type == 'call' else max(K - S, 0.0)
    if market_price <= intrinsic:
        return np.nan

    try:
        iv = brentq(lambda v: pricer(S, K, T, r, v) - market_price,
                    lower, upper, xtol=1e-8, maxiter=500)
        return iv
    except (ValueError, RuntimeError):
        return np.nan


# ---------------------------------------------------------------------------
# American option pricing via Cox-Ross-Rubinstein Binomial Tree
# ---------------------------------------------------------------------------

def crr_price(S, K, T, r, sigma, n_steps=200, option_type='call'):
    """
    American option price using the CRR binomial tree.

    Parameters
    ----------
    n_steps : int  – number of time steps (more = more accurate)

    Returns
    -------
    float – option price
    """
    dt = T / n_steps
    u  = np.exp(sigma * np.sqrt(dt))
    d  = 1.0 / u
    p  = (np.exp(r * dt) - d) / (u - d)   # risk-neutral prob of up-move
    disc = np.exp(-r * dt)

    # Terminal stock prices
    j = np.arange(n_steps + 1)
    ST = S * u ** (n_steps - j) * d ** j

    # Terminal payoffs
    if option_type == 'call':
        V = np.maximum(ST - K, 0.0)
    else:
        V = np.maximum(K - ST, 0.0)

    # Backward induction with early-exercise check
    for i in range(n_steps - 1, -1, -1):
        ST = S * u ** (i - np.arange(i + 1)) * d ** np.arange(i + 1)
        V  = disc * (p * V[:-1] + (1 - p) * V[1:])
        if option_type == 'call':
            V = np.maximum(V, ST - K)
        else:
            V = np.maximum(V, K - ST)

    return float(V[0])


# ---------------------------------------------------------------------------
# Moneyness label helper
# ---------------------------------------------------------------------------

def moneyness(S, K, option_type='call'):
    """Return 'ITM', 'ATM', or 'OTM' label."""
    ratio = S / K
    if option_type == 'call':
        if ratio > 1.02:   return 'ITM'
        elif ratio < 0.98: return 'OTM'
        else:              return 'ATM'
    else:
        if ratio < 0.98:   return 'ITM'
        elif ratio > 1.02: return 'OTM'
        else:              return 'ATM'
