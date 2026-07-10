# RegimeShift

> **Institutional-Grade Market Regime Detection & Dynamic Asset Allocation**

A production-quality quantitative research framework for detecting hidden market regimes using Hidden Markov Models and dynamically reallocating a multi-asset portfolio conditioned on the current regime.

Built to the standards of a systematic quantitative asset management firm.

---

## Overview

RegimeShift implements a complete systematic trading research pipeline:

```
Market Data
    ↓
Feature Engineering (15+ lookahead-free features)
    ↓
HMM Model Selection (AIC/BIC grid search: 2–5 states)
    ↓
Gaussian HMM Training (full covariance, 10× random restarts)
    ↓
Regime Statistics Layer (Ledoit-Wolf covariance per regime)
    ↓
Data-Driven Regime Labelling
    ↓
Portfolio Optimization (CVXPY MVO + turnover penalty)
    ↓
Walk-Forward Validation (rolling 2yr train / 6mo test)
    ↓
Performance Analysis + Benchmark Comparison
    ↓
Publication-Quality Figures (13 figures)
    ↓
Research Report (Markdown, academic style)
```

---

## Asset Universe

| Asset | Ticker | Role |
|---|---|---|
| NIFTY 50 | `^NSEI` | Primary equity |
| Gold ETF | `GLD` | Inflation hedge |
| Long Treasury | `TLT` | Risk-off refuge |

All configurable in `config/settings.yaml`.

---

## Project Structure

```
RegimeShift/
├── config/
│   ├── settings.yaml          ← Master configuration (all parameters)
│   └── logging.yaml           ← Log rotation and formatting
│
├── data/
│   ├── loader.py              ← yfinance download, calendar alignment, Parquet cache
│   ├── preprocessor.py        ← Return computation, quality audit
│   └── cache/                 ← Auto-generated data cache
│
├── features/
│   ├── market_features.py     ← 15+ lookahead-free features
│   └── feature_pipeline.py   ← sklearn-compatible scaler wrapper
│
├── models/
│   ├── hmm_model.py           ← GaussianHMM wrapper (multi-restart EM)
│   └── model_selection.py     ← AIC/BIC grid search
│
├── regimes/
│   ├── regime_statistics.py  ← Intermediate statistical layer (Ledoit-Wolf)
│   ├── classifier.py          ← Data-driven regime labelling
│   └── transition_analysis.py ← Stationary distribution, persistence, durations
│
├── portfolio/
│   ├── constraints.py         ← Immutable constraint dataclass
│   ├── optimizer.py           ← CVXPY MVO + turnover penalty
│   └── allocator.py           ← Hard/probabilistic blending allocation
│
├── execution/
│   └── rebalance.py           ← Rebalance engine (regime + drift triggers)
│
├── validation/
│   └── walk_forward.py        ← Strict temporal walk-forward validator
│
├── metrics/
│   └── performance.py         ← Sharpe, Sortino, Calmar, MDD, Ulcer, ...
│
├── visualization/
│   └── plots.py               ← 13 publication-quality figures
│
├── reports/
│   ├── generator.py           ← Auto-generated research report
│   ├── figures/               ← Auto-generated figures
│   └── results/               ← CSV outputs
│
├── utils/
│   ├── logger.py              ← Centralised logging
│   └── seed.py                ← Global RNG seeding
│
├── main.py                    ← CLI entry point
├── requirements.txt
└── README.md
```

---

## Installation

```bash
# Clone or navigate to the project directory
cd "Regime Shift"

# Create virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

---

## Quick Start

```bash
# Full pipeline (downloads data, trains, validates, generates report)
python main.py

# Validate configuration only
python main.py --dry-run

# Data download only
python main.py --phase data

# Model selection only (AIC/BIC)
python main.py --phase model_select

# Force re-download from Yahoo Finance
python main.py --force-download

# Skip visualisation (faster)
python main.py --no-plots

# Skip report generation
python main.py --no-report
```

---

## Configuration

All parameters are in `config/settings.yaml`. Key parameters:

```yaml
assets:
  tickers: ["^NSEI", "GLD", "TLT"]   # Swap for Indian ETFs if preferred

data:
  start_date: "2015-01-01"

hmm:
  n_states_grid: [2, 3, 4, 5]        # BIC selects the best
  n_restarts: 10                      # Random EM restarts
  selection_criterion: "bic"          # Never use backtest performance

portfolio:
  risk_aversion: 1.0                  # lambda in MVO objective
  turnover_penalty: 0.5               # gamma — discourages over-trading

execution:
  transaction_cost_bps: 7             # Basis points per unit turnover

walk_forward:
  train_years: 2
  test_months: 6
  step_months: 3
```

---

## Research Integrity Guarantees

| Risk | Mitigation |
|---|---|
| Lookahead bias | `.shift(1)` on all rolling features; scaler fit on train only |
| Data leakage | Strict temporal ordering in walk-forward; no cross-fold contamination |
| Regime count overfitting | BIC selection — never backtest-optimised |
| Covariance estimation error | Ledoit-Wolf shrinkage by default |
| Transaction cost neglect | 7 bps incorporated in both objective and simulation |
| Regime labelling bias | Data-driven composite score — no hardcoded assumptions |

---

## Output Files

After a full run:

```
reports/
├── research_report.md          ← Academic-style research paper
├── regimeshift.log             ← Full execution log
├── figures/
│   ├── 01_regime_timeline.png
│   ├── 02_posterior_probabilities.png
│   ├── 03_transition_heatmap.png
│   ├── 04_stationary_distribution.png
│   ├── 05_weight_evolution.png
│   ├── 06_equity_curves.png
│   ├── 07_rolling_drawdown.png
│   ├── 08_rolling_sharpe.png
│   ├── 09_benchmark_comparison.png
│   ├── 10_turnover_timeline.png
│   ├── 11_regime_duration_hist.png
│   ├── 12_model_selection.png
│   └── 13_correlation_heatmap.png
└── results/
    ├── model_selection.csv
    ├── transition_matrix.csv
    ├── performance_comparison.csv
    ├── portfolio_returns.csv
    └── weight_history.csv
```

---

## Performance Metrics Computed

| Category | Metrics |
|---|---|
| Return | Total Return, CAGR |
| Risk | Annual Volatility, Max Drawdown, Ulcer Index, Avg Drawdown |
| Risk-Adjusted | Sharpe, Sortino, Calmar, Recovery Factor |
| Tail | Skewness, Kurtosis |
| Execution | Turnover, Rebalances/Year |
| Rolling | Rolling Sharpe (63d), Rolling Vol (21d), Rolling Drawdown |

---

## Technical Stack

| Library | Role |
|---|---|
| `hmmlearn` | Gaussian HMM training (EM algorithm) |
| `cvxpy` | Convex portfolio optimisation (MVO) |
| `scikit-learn` | Ledoit-Wolf covariance, feature scaling |
| `yfinance` | Market data acquisition |
| `pandas` / `numpy` | Data manipulation |
| `matplotlib` / `seaborn` | Publication-quality visualisation |
| `joblib` | Model serialisation |
| `pyyaml` | Configuration management |

---

## References

1. Hamilton (1989) — Regime-switching model foundations
2. Ledoit & Wolf (2004) — Shrinkage covariance estimation
3. Markowitz (1952) — Mean-Variance Optimisation
4. Ang & Bekaert (2002) — International asset allocation with regime shifts
5. Guidolin & Timmermann (2007) — Asset allocation under multivariate regime switching

---

## Disclaimer

This framework is for **research and educational purposes only**.
Historical backtest results do not guarantee future performance.
This is not investment advice.
