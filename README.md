# Parliamentary Election Impact on Indian Capital Markets (2009)
### Financial Econometrics — ECO764 | Python Implementation

> **Case Study**: W14299 — *Parliamentary Election Impact on Indian Capital Markets*  
> Ivey Business School, Western University (2014)

---

## Project Overview

This project replicates and extends the classical Ivey case study on how India's 2009 general election created extraordinary derivative trading opportunities on the NSE. The analysis is fully implemented in **Python** using Black-Scholes pricing, the CRR binomial model, and **machine learning (K-Means clustering)** to classify stock return behaviour.

The market outcome was historic: on May 18, 2009, the NSE Nifty hit **two consecutive upper circuits** (+17.33%) — the first time in India's capital-market history.

---

## Repository Structure

```
election-options-india-2009/
├── analysis.py               # Main analysis script (all 5 questions)
├── requirements.txt
├── data/
│   ├── nifty_may2009.csv         # Exhibit 1 – Nifty OHLC, May 2009
│   ├── nifty_jan2008.csv         # Exhibit 2 – Nifty OHLC, Jan 2008 (crash)
│   ├── nifty_options_may15.csv   # Exhibit 3 – Nifty European options, May 15
│   ├── nifty_options_may18_19.csv# Exhibit 6 – Nifty options, May 18–19
│   ├── icici_options.csv         # ICICI Bank American options
│   ├── reliance_options.csv      # Reliance Industries American options
│   └── nifty50_stocks.csv        # Exhibit 5 – Nifty 50 stock returns
├── src/
│   ├── black_scholes.py          # BSM pricing, Greeks, implied volatility, CRR
│   ├── options_strategies.py     # Payoff functions for 7 standard strategies
│   ├── hedging.py                # Delta-hedge P&L, hedge effectiveness (HE)
│   └── visualization.py         # All charts (payoff, IV smile, returns, clusters)
└── outputs/
    ├── q1_options_strategies.png
    ├── q2_performance_evaluation.png
    ├── q3_hedging_effectiveness.png
    ├── q4a_stock_returns.png
    ├── q4b_industry_returns.png
    ├── q4c_kmeans_pca.png
    ├── q4d_iv_smile.png
    ├── q5_bearish_strategies.png
    ├── nifty_may2009_history.png
    └── circuit_comparison.png
```

---

## Questions Answered

### Q1 — Options Strategy Design (COB May 15, 2009)

Raj Sharma recommended four strategies ahead of election results, using **Nifty index European options** (Exhibit 3) with the underlying at ₹3,671.65:

| Strategy | Legs | Premium Paid | Max Loss | Breakeven |
|---|---|---|---|---|
| **Long Call** (aggressive bullish) | Buy Call K=3700 @ ₹150 | ₹150 | ₹150 | ₹3,850 |
| **Bull Call Spread** (defensive bullish) | Buy K=3700, Sell K=4000 | ₹107.4 | ₹107.4 | ₹3,807.4 |
| **Long Straddle** (volatile) | Buy Call+Put K=3700 | ₹312 | ₹312 | ₹3,388 / ₹4,012 |
| **Long Strangle** (volatile, cheaper) | Put K=3600, Call K=3800 | ₹227.65 | ₹227.65 | ₹3,372 / ₹4,028 |

**Rationale**: INC-UPA was the most likely winner, but a fragmented mandate was possible. Bullish strategies (long call, bull spread) capture the upside; volatile strategies (straddle, strangle) profit from any large move.

---

### Q2 — Strategy Performance (Exit: May 19, 2009 @ ₹4,318.45)

The market surged **+17.62%** over the weekend. May 18 had negligible liquidity (two circuit halts), so exit prices are taken from May 19.

| Strategy | Premium | P&L / Unit | P&L / Lot (50) | Return % |
|---|---|---|---|---|
| Long Call (K=3700) | ₹150 | **₹469.90** | ₹23,495 | **+313%** |
| Bull Call Spread (K=3700/4000) | ₹107.4 | ₹192.60 | ₹9,630 | +179% |
| Long Straddle (K=3700) | ₹312 | ₹307.90 | ₹15,395 | +99% |
| Long Strangle (K=3600/3800) | ₹227.65 | ₹292.25 | ₹14,612 | +128% |

> The Long Call delivered **313% return** in under 72 hours — the "exponential profits" Sharma reported to his superiors.

---

### Q3 — Hedging Effectiveness: ICICI Bank & Reliance

American put options are priced using the **CRR binomial tree** (200 steps). Implied volatilities exceed 100% — consistent with extreme pre-election uncertainty.

**Delta-hedging setup**: Hold 100 shares; buy `1/|Δ|` put options to offset first-order price risk.

| Stock | Spot Move | Unhedged P&L | Best-Strike Put | Hedged P&L | Risk Reduction |
|---|---|---|---|---|---|
| ICICI Bank | ₹574.70 → ₹756.15 (+31.6%) | ₹18,145 | K=560, Δ=−0.40 | ₹11,541 | 36% |
| Reliance | ₹1,950.70 → ₹2,230.90 (+14.4%) | ₹28,020 | K=1950, Δ=−0.47 | ₹13,636 | 51% |

**Key insight**: Put options act as portfolio insurance. The high implied volatility (>100%) means the hedge is expensive, but an ATM put (Δ ≈ −0.5) provides the best variance reduction in a one-directional extreme move.

---

### Q4 — Return Potential & ML Clustering

**K-Means (k=3)** clustering on return + industry features identifies three distinct tiers:

| Cluster | Avg Return | Stocks |
|---|---|---|
| **High-Beta Leaders** | 21.8% | Banks (SBI +32.4%, Kotak +32.9%), Engineering (L&T +36.4%), Construction (DLF +46.1%) |
| **Market-Paced** | 16.6% | Cement (ACC, Grasim, Ambuja, UltraCemco) |
| **Defensive Laggards** | 4.7% | Pharma (Cipla −1.6%, Dr. Reddy +3%), FMCG (HUL +2.4%), IT (TCS +2.8%) |

**Why the divergence?**
- **Banks & Infrastructure** are most sensitive to political stability: a stable UPA government signalled continuity of growth-friendly policies, interest rate management, and faster infrastructure approvals → re-rating.
- **Pharma & FMCG** are defensive sectors whose revenues are largely independent of the electoral outcome — no valuation re-rating occurred.
- **Construction (DLF +46.1%)** saw the biggest move: a stable government implied faster environmental/land clearances, benefiting real-estate developers directly.

The implied volatility smile (computed from Exhibit 3) shows **60–75% ATM IV** — far above normal — confirming market-wide uncertainty before the results.

---

### Q5 — Strategies for Lower-Circuit / High-Volatility Scenarios

Reference: January 2008 crash (Exhibit 2) — Nifty fell ~19% in 6 days.  
Hypothetical: Fragmented election verdict → −10% to −20% Nifty decline.

| Strategy | Premium | Max Profit | Max Loss | Breakeven | P&L at −20% Circuit |
|---|---|---|---|---|---|
| **Long Put** (K=3600) | ₹119.65 | ₹3,480 | ₹119.65 | ₹3,480 | **+₹544** |
| **Bear Put Spread** (K=3600/3300) | ₹73.65 | ₹226.35 | ₹73.65 | ₹3,526 | +₹226 |
| **Long Straddle** (K=3700) | ₹312 | Unlimited | ₹312 | ₹3,388/₹4,012 | +₹452 |
| **Long Strangle** (K=3400/3900) | ₹133 | Unlimited | ₹133 | ₹3,267/₹4,033 | +₹331 |
| **Protective Put** (K=3600) | ₹119.65 | Unlimited | ₹191.30 | ₹3,791 | −₹191 (floor hit) |

**Recommendation**: The Long Straddle is optimal when direction is uncertain but a large move is guaranteed. If strongly bearish, the Long Put offers the best return-to-risk. The Bear Put Spread is cheapest for a directional bet with limited downside.

---

## Technical Implementation

### Black-Scholes Module (`src/black_scholes.py`)
- European call/put pricing (BSM formula)
- Full Greeks: Δ, Γ, ν (vega), Θ, ρ
- Implied volatility via Brent's method (scipy.optimize)
- American option pricing: CRR binomial tree (200 steps)

### Strategy Module (`src/options_strategies.py`)
- Vectorised payoff arrays (numpy)
- 7 strategies: Long Call/Put, Bull/Bear Spread, Straddle, Strangle, Protective Put
- Per-unit and per-lot P&L

### Hedging Module (`src/hedging.py`)
- Delta-hedge P&L computation
- Minimum-variance hedge ratio (OLS regression)
- Hedge Effectiveness metric: HE = 1 − Var(hedged)/Var(unhedged)
- Dynamic delta-hedge simulation (path-based)

### ML Analysis (`analysis.py`)
- **K-Means clustering** (scikit-learn) on stock returns + industry features
- **PCA** dimensionality reduction for cluster visualisation
- StandardScaler normalisation

---

## How to Run

```bash
git clone https://github.com/<your-username>/election-options-india-2009
cd election-options-india-2009
pip install -r requirements.txt
python analysis.py
```

All charts are saved to `outputs/`.

---

## Key Results

| Metric | Value |
|---|---|
| Nifty return (May 15→19) | **+17.62%** |
| Long Call return (1 lot) | **+313% in 72 hours** |
| Implied volatility (ATM) | **57–61%** |
| Best hedged stock (ICICI, K=560 put) | 36% variance reduction |
| Stocks outperforming 20%+ | 19 out of 47 (40%) |
| Stocks underperforming 5% | 12 out of 47 (26%) |

---

## Data Sources

- National Stock Exchange (NSE), India
- Case W14299, Ivey Publishing (2014)
- RBI Exchange Rate Database

---

## Dependencies

```
numpy · pandas · scipy · matplotlib · seaborn · scikit-learn
```

---

*Built as part of ECO764 – Financial Econometrics coursework. All data from NSE / Ivey case W14299.*
