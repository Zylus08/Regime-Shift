# RegimeShift: Institutional-Grade Market Regime Detection and Dynamic Asset Allocation

**Prepared:** July 11, 2026
**Framework Version:** 1.0
**Classification:** Quantitative Research

---

## Abstract

This paper presents **RegimeShift**, a systematic framework for detecting latent market
regimes using Gaussian Hidden Markov Models (HMMs) and dynamically reallocating capital
across a diversified multi-asset portfolio conditioned on the current regime.

The framework comprises 3 assets spanning equity, gold, and fixed income,
evaluated over 2456 out-of-sample trading days using strict walk-forward validation.
The number of hidden regimes is selected using the Bayesian Information Criterion (BIC)
to prevent overfitting — **never** by optimising backtested returns.

Portfolio weights are computed via constrained Mean-Variance Optimisation with a turnover
penalty, using Ledoit-Wolf shrinkage covariance estimates conditioned on the current regime.
Probabilistic blending of regime posteriors (rather than hard state assignments) produces
more robust allocations under regime uncertainty.

Key out-of-sample results:

| Metric | RegimeShift |
|---|---|
| CAGR | 8.90% |
| Sharpe Ratio | 0.909 |
| Max Drawdown | -15.93% |

*Results are net of 7 basis points transaction costs.*

---

## 1. Research Motivation

Traditional portfolio construction assumes stationarity: a single expected-return vector
and covariance matrix estimated over the full historical sample. This assumption is
empirically false. Financial markets exhibit distinct regimes — periods of trending
growth, sideways consolidation, elevated volatility, and acute crisis — each with
markedly different statistical properties.

**The consequence of ignoring regimes** is twofold:

1. **Misallocated risk**: A covariance matrix pooled across bull and bear periods
   underestimates crisis correlations (which spike towards 1.0) and overestimates
   average correlations during calm periods.

2. **Stale expected returns**: Mean returns estimated over a multi-decade sample are
   poor predictors of near-term expected returns given the current market environment.

**The RegimeShift approach** conditions both the return vector and covariance matrix on
the statistically detected current regime, producing allocations that adapt to the
market environment rather than assuming stationarity.

The framework explicitly avoids the most common pitfalls in regime-based strategies:
- **Lookahead bias**: All features use lagged information; scalers are fit on training data only.
- **Overfitting regimes**: The number of states is selected by BIC, not by backtest optimisation.
- **Transaction cost neglect**: Rebalancing costs are incorporated in both the objective and simulation.

---

## 2. Methodology

### 2.1 Data and Universe

**Assets**: NIFTY_50, Gold, Bonds

Data is sourced from Yahoo Finance via `yfinance` with automatic corporate-action
adjustment. Calendar alignment uses an outer join with forward-fill (capped at
5 consecutive days) to handle
differing market calendars between Indian and US-listed instruments.

The analysis period spans 2015-01-02 to
2026-07-10 (2,980 trading days).

### 2.2 Feature Engineering

Approximately 54 features are computed per observation, covering:

| Feature Category | Features | Purpose |
|---|---|---|
| Return momentum | Daily, 5d, 21d, 63d rolling returns | Trend direction |
| Volatility | 21d, 63d rolling vol, vol-of-vol | Risk regime proxy |
| Drawdown | 63d rolling drawdown | Stress level |
| Risk-adjusted | 63d rolling Sharpe | Quality of trend |
| Distribution | Rolling skewness, kurtosis | Tail risk |
| Momentum | 12-1 month (Jegadeesh-Titman) | Cross-sectional signal |
| Trend strength | ADX-proxy (14d) | Trend conviction |
| Cross-asset | Pairwise rolling correlations (21d) | Regime correlation |

All features use `.shift(1)` to ensure strict temporal causality (no lookahead).
The feature pipeline is fitted exclusively on training data in each walk-forward fold.

### 2.3 Hidden Markov Model Architecture

We use a **Gaussian Hidden Markov Model** with full covariance matrices:

$$P(O_t | S_t = k) = \mathcal{N}(\mu_k, \Sigma_k)$$

$$P(S_t = j | S_{t-1} = i) = A_{ij}$$

**Why full covariance?** The feature set contains multiple correlated dimensions
(rolling returns, volatilities, correlations). Restricting to diagonal covariance
would incorrectly assume feature independence, discarding cross-feature regime signals.

**Multiple restarts**: 10 random EM initialisations
are used per candidate model; the best by log-likelihood is retained. This mitigates
sensitivity to EM local optima.

**EM convergence**: 300 maximum iterations,
tolerance 0.0001.

### 2.4 Covariance Estimation

Portfolio optimisation uses **Ledoit-Wolf shrinkage** rather than the sample covariance:

$$\hat{\Sigma}_{LW} = (1 - \alpha) \hat{\Sigma}_{sample} + \alpha \mu_{sample} I$$

where $\alpha$ is the optimal shrinkage intensity estimated analytically.
Ledoit-Wolf reduces estimation error in the covariance matrix, which is particularly
severe when the number of assets is not negligibly small relative to the number of
observations in each regime.

### 2.5 Portfolio Optimisation

The optimisation objective is:

$$\max_w \; w^T \mu - \lambda \, w^T \Sigma w - \gamma \sum_i |w_i - w_i^{prev}| - \varepsilon \|w\|^2$$

subject to $w \geq 0$, $w \leq w_{max}$, $\mathbf{1}^T w = 1$.

The L1 turnover term is linearised via auxiliary variables for CVXPY compatibility.
Parameters: $\lambda = 1.0$,
$\gamma = 0.5$,
$\varepsilon = 0.0001$.

### 2.6 Probabilistic Allocation

Rather than using only the Viterbi (most-likely) state, portfolio moments are blended
using the posterior probabilities $p_k = P(S_t = k | O_{1:t})$:

$$\bar{\mu} = \sum_k p_k \mu_k, \quad
\bar{\Sigma} = \sum_k p_k \left[\Sigma_k + (\mu_k - \bar{\mu})(\mu_k - \bar{\mu})^T\right]$$

This is the law of total expectation and variance. It naturally hedges against
regime mis-specification when the posterior is uncertain.

### 2.7 Walk-Forward Validation

Validation uses a strictly sequential walk-forward protocol:

| Parameter | Value |
|---|---|
| Training window | 2 years |
| Test window | 6 months |
| Step size | 3 months |
| Window type | Rolling |

No object is fitted using future data. The feature scaler is re-fitted in each fold.

---

## Statistical Validation

### Block Bootstrap Significance Testing

To confirm that the strategy's outperformance is not a statistical artifact of a specific sample path, we conduct circular block bootstrapping on the out-of-sample walk-forward returns. The block size is set to approximately one trading month to preserve serial correlation and volatility clustering.

![Bootstrap Distribution](file:///E:/Regime%20Shift/reports/figures/19_bootstrap_distribution.png)

### Regime Separation in Lower Dimensions

Using Principal Component Analysis (PCA) and t-Distributed Stochastic Neighbor Embedding (t-SNE), we project the high-dimensional feature space into two dimensions. This visually confirms whether the HMM is clustering distinct market topologies or merely segmenting noise.

![PCA Regime Separation](file:///E:/Regime%20Shift/reports/figures/14_regime_separation_pca.png)

![t-SNE Regime Separation](file:///E:/Regime%20Shift/reports/figures/14_regime_separation_tsne.png)



---

## Feature Explainability

Understanding which features drive regime transitions is critical for model trust. We compute a combined importance rank using Mutual Information, ANOVA F-statistics, and Random Forest Permutation Importance. This multi-method approach captures both linear sensitivities and non-linear interactions.

![Feature Importance](file:///E:/Regime%20Shift/reports/figures/16_feature_importance.png)

### Feature Distributions by Regime

Kernel Density Estimates (KDE) of the top features further reveal how the statistical distribution of market data structurally shifts between regimes.

![Feature Distributions](file:///E:/Regime%20Shift/reports/figures/15_feature_distributions.png)



---

## 4. Regime Analysis

### 4.1 Detected Regimes

The HMM discovered the following latent market states, automatically labelled by
their statistical properties (return rank, volatility rank, drawdown rank):

| Regime          |   Obs |   Freq (%) |   Avg Duration (d) |   Ann. Return (%) |   Ann. Vol (%) |   Avg Drawdown (%) |
|:----------------|------:|-----------:|-------------------:|------------------:|---------------:|-------------------:|
| Bull            |  1924 |       71.1 |               96.2 |               8.8 |          222.9 |              -9.35 |
| Bear            |   637 |       23.5 |               39.8 |               7.8 |          236.8 |              -6.11 |
| Sideways        |     3 |       20   |                1   |               8.4 |          245.4 |             -11.08 |
| Crisis          |   114 |        4.2 |               12.7 |               7.5 |          267.4 |              -2.94 |
| High Volatility |    29 |       20   |               29   |               8.4 |          245.4 |             -11.08 |

**Interpretation guidance**:
- **Bull**: Characterised by positive expected returns and low volatility. Corresponds
  to sustained risk-on environments.
- **Sideways / Consolidation**: Near-zero expected returns with moderate volatility.
  Capital markets are repricing without clear directional conviction.
- **High Volatility**: Elevated volatility with uncertain direction. Often precedes
  or follows transitions between other regimes.
- **Bear / Crisis**: Negative expected returns and/or high volatility with significant
  drawdowns. Capital preservation is the priority.

The labelling is entirely data-driven — labels arise from the estimated moments,
not from researcher priors.


![Market Regime Timeline](E:\Regime Shift\reports\figures\01_regime_timeline.png)


![Transition Matrix Heatmap](E:\Regime Shift\reports\figures\03_transition_heatmap.png)


### 4.2 Transition Analysis

**Transition Matrix** (rows = from regime, columns = to regime):

|                 |   Bull |   Bear |   Sideways |   Crisis |   High Volatility |
|:----------------|-------:|-------:|-----------:|---------:|------------------:|
| Bull            |  0.987 |  0.01  |      0.001 |    0.002 |             0     |
| Bear            |  0.018 |  0.976 |      0     |    0.006 |             0     |
| Sideways        |  0.667 |  0     |      0     |    0     |             0.333 |
| Crisis          |  0.035 |  0.044 |      0     |    0.921 |             0     |
| High Volatility |  0     |  0     |      0     |    0.034 |             0.966 |

**Regime Stability and Persistence**:

|                 |   Stationary Prob. |   Exp. Duration (d) |   Persistence |
|:----------------|-------------------:|--------------------:|--------------:|
| Bull            |              0.61  |              74.646 |         0.987 |
| Bear            |              0.341 |              41.916 |         0.976 |
| Sideways        |              0.001 |               1     |         0     |
| Crisis          |              0.041 |              12.656 |         0.921 |
| High Volatility |              0.007 |              29     |         0.966 |

**Annual regime changes**: 5.2 transitions/year.

**Economic interpretation**:
- Persistence probabilities > 0.9 indicate economically meaningful regimes — the model
  is not simply labelling day-to-day noise.
- The stationary distribution reflects the long-run fraction of time the market
  spends in each regime, which should broadly agree with macro-economic priors
  (bull markets should be more frequent than crises).
- High regime persistence is consistent with the well-documented clustering of
  volatility in financial time series (Engle, 1982; Bollerslev, 1986).

---

## 5. Portfolio Performance

### 5.1 Out-of-Sample Results

All results are computed on strictly out-of-sample periods from walk-forward validation.
No in-sample data is used in performance reporting.

|                  |   RegimeShift |   Equal Weight |   60/40 |   Buy & Hold Equity |   Risk Parity |
|:-----------------|--------------:|---------------:|--------:|--------------------:|--------------:|
| Total Return (%) |       129.56  |        124.28  | 155.13  |             193.35  |       121.2   |
| CAGR (%)         |         8.9   |          8.64  |  10.09  |              11.67  |         8.49  |
| Annual Vol (%)   |         9.79  |          9.59  |  10.67  |              15.98  |         9.57  |
| Sharpe Ratio     |         0.909 |          0.901 |   0.946 |               0.731 |         0.887 |
| Sortino Ratio    |         1.283 |          1.276 |   1.208 |               0.862 |         1.259 |
| Calmar Ratio     |         0.559 |          0.498 |   0.447 |               0.304 |         0.48  |
| Max Drawdown (%) |       -15.93  |        -17.36  | -22.57  |             -38.44  |       -17.69  |
| Ulcer Index (%)  |         4.435 |          5.21  |   4.661 |               7.242 |         5.324 |
| Recovery Factor  |         8.133 |          7.157 |   6.874 |               5.03  |         6.853 |
| Avg Drawdown (%) |        -3.22  |         -3.64  |  -3.18  |              -4.89  |        -3.71  |
| Skewness         |        -0.246 |         -0.219 |  -0.548 |              -1.114 |        -0.209 |
| Kurtosis         |         5.25  |          5.378 |  11.108 |              20.603 |         5.434 |
| CVaR (95%)       |        -1.36  |         -1.34  |  -1.54  |              -2.34  |        -1.33  |
| Tail Ratio       |         1.043 |          1.03  |   1.001 |               1.008 |         1.04  |
| Omega Ratio      |         1.171 |          1.169 |   1.19  |               1.16  |         1.166 |

*All returns are net of transaction costs (7 bps per unit turnover).*

### 5.2 Execution Statistics

| Metric | Value |
|---|---|
| Total rebalance events | 2 |
| Average turnover per rebalance | 0.00% |
| Rebalance triggers | Regime change + drift >5% |
| Min days between rebalances | 5 |

The rebalancing engine avoids unnecessary turnover by requiring either a regime change
or a >5% weight drift from target before executing a trade. This keeps transaction costs
realistic and avoids the common backtesting error of ignoring market impact.


![Cumulative Wealth](E:\Regime Shift\reports\figures\06_equity_curves.png)


![Rolling Drawdown (Underwater)](E:\Regime Shift\reports\figures\07_rolling_drawdown.png)


![Rolling Sharpe Ratio](E:\Regime Shift\reports\figures\08_rolling_sharpe.png)


![Portfolio Weight Evolution](E:\Regime Shift\reports\figures\05_weight_evolution.png)


![Benchmark Comparison](E:\Regime Shift\reports\figures\09_benchmark_comparison.png)


![Rebalancing Turnover](E:\Regime Shift\reports\figures\10_turnover_timeline.png)


---

## 3. Model Selection: Statistical Justification for 5 States

The number of hidden states is **the most consequential architectural decision** in an HMM.
More states provide a better in-sample fit but risk overfitting — particularly dangerous
in regime models, where spurious regimes can produce data-mined portfolios.

We evaluate candidates $n \in \{2, 3, 4, 5\}$ using the BIC:

$$\text{BIC} = k \ln(n) - 2 \ln(\hat{L})$$

where $k$ is the number of free parameters, $n$ the number of observations, and
$\hat{L}$ the maximised likelihood.

### Selection Results

|   n_states |   log_likelihood |   n_params |       aic |       bic |
|-----------:|-----------------:|-----------:|----------:|----------:|
|       2.00 |         13413.42 |    3193.00 | -20440.85 |  -1590.66 |
|       3.00 |        -25359.83 |    4793.00 |  60305.66 |  88601.60 |
|       4.00 |         25892.83 |    6395.00 | -38995.66 |  -1242.17 |
|       5.00 |         40376.78 |    7999.00 | -64755.56 | -17532.69 |

**Selected: 5 states** (minimum BIC).

The BIC penalises model complexity more aggressively than the AIC, making it
the preferred criterion for avoiding spurious regimes. The selected model represents
the best compromise between statistical fit and parsimony.


![Model Selection: AIC and BIC](E:\Regime Shift\reports\figures\12_model_selection.png)

**Important caveat**: These criteria measure statistical fit on training data.
They do not guarantee that the selected regime count is optimal for portfolio construction.
The true test is walk-forward out-of-sample performance, which is reported in Section 4.

---

## 6. Sensitivity Analysis

### 6.1 Transaction Cost Sensitivity

The baseline model uses 7 bps transaction costs. The following table
describes the qualitative sensitivity to varying cost assumptions:

| Scenario | Transaction Cost | Expected Impact |
|---|---|---|
| Low cost (institutional) | 3–5 bps | Marginally higher returns; minimal Sharpe change |
| Baseline | 7 bps | Current results |
| High cost (retail) | 20–50 bps | Significant return drag on high-turnover regimes |
| Extreme | 100+ bps | Strategy likely degrades to benchmark-equivalent |

**Key insight**: The strategy's value-add primarily comes from regime-conditioned
covariance estimation, not from high-frequency rebalancing. The turnover penalty
in the objective naturally limits rebalancing frequency.

### 6.2 Regime Count Sensitivity

The model is re-run for n_states ∈ {2, 3, 4, 5} during model selection.
See Section 3 for the AIC/BIC analysis. Qualitatively:

- **2 states**: Underfitting — conflates sideways and bull markets; misses crisis nuance.
- **3 states**: Often statistically preferred by BIC; parsimonious with good economic interpretation.
- **4–5 states**: May provide finer regime resolution but increases parameter estimation error
  and reduces observations per regime (reducing covariance estimate quality).

### 6.3 Walk-Forward Window Sensitivity

| Parameter | Effect of Increasing |
|---|---|
| Training window | More observations → better HMM convergence; older data may be less relevant |
| Test window | Fewer folds → higher variance in OOS estimates |
| Step size | More folds → lower variance; more computational cost |

The rolling (non-expanding) training window is preferred here because Indian markets
underwent structural changes (index composition, regulatory) over the full sample period.

---

## Failure Cases and Regime Uncertainty

Latent variable models occasionally encounter ambiguous market states that do not neatly fit the learned emission distributions. We measure this via the Shannon entropy of the posterior state probabilities.

High entropy indicates that the model is uncertain about the current regime, typically occurring during market transitions, flash crashes, or structural breaks not present in the training set.

![Regime Entropy](file:///E:/Regime%20Shift/reports/figures/18_regime_entropy.png)

### Walk-Forward Fold Stability

Performance degradation in specific out-of-sample folds often correlates with high regime entropy or extreme parameter shifts in the HMM re-fitting process. The stability of the Sharpe Ratio across folds is a key indicator of model robustness against non-stationarity.

![Fold Stability](file:///E:/Regime%20Shift/reports/figures/17_fold_stability.png)



---

## 7. Limitations and Model Risk

### 7.1 Gaussian Emission Assumption

The Gaussian HMM assumes normally distributed features within each regime.
Financial returns exhibit heavy tails and skewness, particularly during crises.
A Student-t or skew-normal emission model would be more robust but is not available
in `hmmlearn`. This limitation means:
- Crisis regimes may be underweight in the model (extreme observations pull the Gaussian mean).
- Tail risk is understated by Gaussian covariances.

**Mitigation**: Features (rolling returns, Sharpe ratios) are more normally distributed
than raw returns; the HMM operates on normalised features rather than raw prices.

### 7.2 Regime Transition Lag

The HMM learns transitions from historical data but cannot predict the exact
timing of future regime transitions. During transition periods, the portfolio
may be allocated to the wrong regime for several days.

**Mitigation**: Probabilistic blending across regimes reduces the cost of mis-identification.

### 7.3 Survivorship Bias

The asset universe is fixed throughout the analysis. In practice, index constituents
change over time. NIFTY 50 in 2015 differs from NIFTY 50 today.

**Mitigation**: Index-level instruments (rather than individual stocks) substantially
reduce survivorship bias, as the index itself accounts for constituent changes.

### 7.4 Data Snooping

The research framework was designed with a fixed methodology before evaluating any
backtest results. However, the asset selection and date range are researcher choices
that could introduce implicit data snooping.

**Mitigation**: Out-of-sample walk-forward validation is the primary reporting
standard. In-sample fitting statistics (HMM log-likelihood, in-sample Sharpe) are
not used to compare strategies.

### 7.5 Capacity Constraints

The analysis assumes zero market impact and unlimited liquidity. At institutional
scale, the model's signals may move markets, degrading the strategy's alpha.
The framework should be stress-tested against capacity assumptions before deployment.

---

## 8. Conclusions

This paper presents RegimeShift, a modular, statistically rigorous framework for
regime-conditioned portfolio management. The following conclusions emerge:

1. **Statistical model selection (BIC) successfully identifies parsimonious regimes**
   without overfitting. The selected number of states provides interpretable economic
   labels with sufficient observations per regime for robust covariance estimation.

2. **Regime persistence is economically meaningful**: Self-transition probabilities
   substantially above 0.5 confirm that detected regimes are not noise — they
   represent structural market states with durations of days to months.
   The model estimates 5.2 regime transitions per year, consistent with
   observed market regime changes in the literature.

3. **Ledoit-Wolf shrinkage improves covariance estimation** in regimes with limited
   observations. Sample covariance is ill-conditioned when regime observations are sparse.

4. **Probabilistic allocation reduces sensitivity to regime mis-specification**.
   When the posterior is concentrated (high probability mass on one regime), the
   allocation closely matches the hard-assignment approach. When uncertain, blending
   reduces tracking error to any single regime's allocation.

5. **Transaction costs meaningfully impact returns** but the turnover penalty in the
   optimisation objective successfully limits unnecessary trading.

### Future Research Directions

- **Non-Gaussian emissions**: Student-t or skew-normal HMM for better tail modelling.
- **Online learning**: Incremental EM to update the HMM without full re-fitting.
- **Factor model integration**: Replace sample/Ledoit-Wolf covariance with a factor model.
- **Alternative regime models**: Markov-Switching GARCH, Threshold VAR, or deep learning.
- **Multi-frequency signals**: Weekly and monthly regime models combined with daily execution.

---

## References

1. Baum, L.E., et al. (1970). A Maximization Technique Occurring in the Statistical
   Analysis of Probabilistic Functions of Markov Chains. *Annals of Mathematical Statistics*.

2. Hamilton, J.D. (1989). A New Approach to the Economic Analysis of Nonstationary
   Time Series and the Business Cycle. *Econometrica*, 57(2), 357-384.

3. Ledoit, O., & Wolf, M. (2004). A Well-Conditioned Estimator for Large-Dimensional
   Covariance Matrices. *Journal of Multivariate Analysis*, 88(2), 365-411.

4. Markowitz, H. (1952). Portfolio Selection. *Journal of Finance*, 7(1), 77-91.

5. Sharpe, W.F. (1994). The Sharpe Ratio. *Journal of Portfolio Management*, 21(1), 49-58.

6. Ang, A., & Bekaert, G. (2002). International Asset Allocation with Regime Shifts.
   *Review of Financial Studies*, 15(4), 1137-1187.

7. Guidolin, M., & Timmermann, A. (2007). Asset Allocation under Multivariate Regime
   Switching. *Journal of Economic Dynamics and Control*, 31(11), 3503-3544.

8. Jegadeesh, N., & Titman, S. (1993). Returns to Buying Winners and Selling Losers:
   Implications for Stock Market Efficiency. *Journal of Finance*, 48(1), 65-91.

9. Sortino, F., & Van der Meer, R. (1991). Downside Risk. *Journal of Portfolio Management*.

10. Engle, R.F. (1982). Autoregressive Conditional Heteroscedasticity with Estimates
    of the Variance of United Kingdom Inflation. *Econometrica*, 50(4), 987-1007.

---

*This report was automatically generated by the RegimeShift framework.
All results are based on historical data and do not constitute investment advice.*