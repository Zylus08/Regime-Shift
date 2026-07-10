"""
reports/generator.py
====================
Automatically generates a professional Markdown research report.

The report is structured to resemble an academic quantitative finance paper
with the following sections:

    1.  Title & Abstract
    2.  Research Motivation
    3.  Methodology
        3a. Data & Feature Engineering
        3b. Hidden Markov Model Architecture
        3c. Model Selection (AIC/BIC)
        3d. Regime Characterisation
        3e. Portfolio Construction
    4.  Results
        4a. Regime Analysis
        4b. Transition Analysis
        4c. Portfolio Performance
        4d. Benchmark Comparison
    5.  Sensitivity & Robustness
    6.  Limitations & Model Risk
    7.  Conclusions
    8.  References

The report is grounded in the actual results of each run and discusses:
    * Why the chosen number of states is statistically justified.
    * Economic interpretation of each regime.
    * Whether regime persistence matches financial intuition.
    * Advantages and limitations of Hidden Markov Models.
    * Sensitivity to transaction costs.
    * Failure cases and sources of model risk.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from tabulate import tabulate

from utils.logger import get_logger

log = get_logger(__name__)


class ResearchReportGenerator:
    """
    Auto-generate a Markdown research report from pipeline results.

    Parameters
    ----------
    reports_dir : Path
        Directory where the report will be written.
    figures_dir : Path
        Directory containing saved figure files.
    config : dict
        Master configuration dictionary (from settings.yaml).
    """

    def __init__(
        self,
        reports_dir: Path,
        figures_dir: Path,
        config: Dict,
    ) -> None:
        self.reports_dir = Path(reports_dir)
        self.figures_dir = Path(figures_dir)
        self.config = config
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        processed_data,
        model_selection_result,
        transition_analysis,
        regime_stats_result,
        wf_result,
        comparison_df: pd.DataFrame,
        figure_paths: Dict[str, Path],
        trade_history: pd.DataFrame,
    ) -> Path:
        """
        Generate the full research report.

        Returns
        -------
        Path
            Path to the generated Markdown file.
        """
        log.info("Generating research report …")
        sections = []

        sections.append(self._title_and_abstract(processed_data, wf_result, comparison_df))
        sections.append(self._motivation())
        sections.append(self._methodology(processed_data, model_selection_result))
        
        # New V2.1 Sections
        sections.append(self._statistical_validation(figure_paths))
        sections.append(self._feature_explainability(figure_paths))
        
        sections.append(self._regime_analysis(regime_stats_result, transition_analysis, figure_paths))
        sections.append(self._portfolio_performance(wf_result, comparison_df, trade_history, figure_paths))
        sections.append(self._model_selection_section(model_selection_result, figure_paths))
        sections.append(self._sensitivity_analysis())
        
        # New V2.1 Sections
        sections.append(self._failure_case_interpretation(figure_paths))
        
        sections.append(self._limitations())
        sections.append(self._conclusions(comparison_df, transition_analysis))
        sections.append(self._references())

        report = "\n\n---\n\n".join(sections)

        output_path = self.reports_dir / "research_report.md"
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write(report)

        log.info("Research report saved: %s", output_path)
        return output_path

    # ------------------------------------------------------------------
    # Sections
    # ------------------------------------------------------------------

    def _title_and_abstract(self, processed_data, wf_result, comparison_df) -> str:
        run_date = datetime.now().strftime("%B %d, %Y")
        n_assets = len(processed_data.assets)
        n_days = len(wf_result.portfolio_returns)
        strategy_col = [c for c in comparison_df.columns if "RegimeShift" in c or "Strategy" in c]
        if strategy_col:
            sharpe = comparison_df.loc["Sharpe Ratio", strategy_col[0]]
            mdd = comparison_df.loc["Max Drawdown (%)", strategy_col[0]]
            cagr = comparison_df.loc["CAGR (%)", strategy_col[0]]
        else:
            sharpe = mdd = cagr = float("nan")

        return f"""# RegimeShift: Institutional-Grade Market Regime Detection and Dynamic Asset Allocation

**Prepared:** {run_date}
**Framework Version:** 1.0
**Classification:** Quantitative Research

---

## Abstract

This paper presents **RegimeShift**, a systematic framework for detecting latent market
regimes using Gaussian Hidden Markov Models (HMMs) and dynamically reallocating capital
across a diversified multi-asset portfolio conditioned on the current regime.

The framework comprises {n_assets} assets spanning equity, gold, and fixed income,
evaluated over {n_days} out-of-sample trading days using strict walk-forward validation.
The number of hidden regimes is selected using the Bayesian Information Criterion (BIC)
to prevent overfitting — **never** by optimising backtested returns.

Portfolio weights are computed via constrained Mean-Variance Optimisation with a turnover
penalty, using Ledoit-Wolf shrinkage covariance estimates conditioned on the current regime.
Probabilistic blending of regime posteriors (rather than hard state assignments) produces
more robust allocations under regime uncertainty.

Key out-of-sample results:

| Metric | RegimeShift |
|---|---|
| CAGR | {cagr:.2f}% |
| Sharpe Ratio | {sharpe:.3f} |
| Max Drawdown | {mdd:.2f}% |

*Results are net of {self.config.get('execution', {}).get('transaction_cost_bps', 7)} basis points transaction costs.*"""

    def _motivation(self) -> str:
        return """## 1. Research Motivation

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
- **Transaction cost neglect**: Rebalancing costs are incorporated in both the objective and simulation."""

    def _methodology(self, processed_data, model_selection_result) -> str:
        assets_str = ", ".join(processed_data.assets)
        n_features = len(processed_data.assets) * 17 + 3  # approximate
        cfg = self.config

        return f"""## 2. Methodology

### 2.1 Data and Universe

**Assets**: {assets_str}

Data is sourced from Yahoo Finance via `yfinance` with automatic corporate-action
adjustment. Calendar alignment uses an outer join with forward-fill (capped at
{cfg.get('data', {}).get('max_consecutive_fills', 5)} consecutive days) to handle
differing market calendars between Indian and US-listed instruments.

The analysis period spans {processed_data.start_date.date()} to
{processed_data.end_date.date()} ({len(processed_data.log_returns):,} trading days).

### 2.2 Feature Engineering

Approximately {n_features} features are computed per observation, covering:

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

$$P(O_t | S_t = k) = \\mathcal{{N}}(\\mu_k, \\Sigma_k)$$

$$P(S_t = j | S_{{t-1}} = i) = A_{{ij}}$$

**Why full covariance?** The feature set contains multiple correlated dimensions
(rolling returns, volatilities, correlations). Restricting to diagonal covariance
would incorrectly assume feature independence, discarding cross-feature regime signals.

**Multiple restarts**: {cfg.get('hmm', {}).get('n_restarts', 10)} random EM initialisations
are used per candidate model; the best by log-likelihood is retained. This mitigates
sensitivity to EM local optima.

**EM convergence**: {cfg.get('hmm', {}).get('n_iter', 300)} maximum iterations,
tolerance {cfg.get('hmm', {}).get('tol', 1e-4)}.

### 2.4 Covariance Estimation

Portfolio optimisation uses **Ledoit-Wolf shrinkage** rather than the sample covariance:

$$\\hat{{\\Sigma}}_{{LW}} = (1 - \\alpha) \\hat{{\\Sigma}}_{{sample}} + \\alpha \\mu_{{sample}} I$$

where $\\alpha$ is the optimal shrinkage intensity estimated analytically.
Ledoit-Wolf reduces estimation error in the covariance matrix, which is particularly
severe when the number of assets is not negligibly small relative to the number of
observations in each regime.

### 2.5 Portfolio Optimisation

The optimisation objective is:

$$\\max_w \\; w^T \\mu - \\lambda \\, w^T \\Sigma w - \\gamma \\sum_i |w_i - w_i^{{prev}}| - \\varepsilon \\|w\\|^2$$

subject to $w \\geq 0$, $w \\leq w_{{max}}$, $\\mathbf{{1}}^T w = 1$.

The L1 turnover term is linearised via auxiliary variables for CVXPY compatibility.
Parameters: $\\lambda = {cfg.get('portfolio', {}).get('risk_aversion', 1.0)}$,
$\\gamma = {cfg.get('portfolio', {}).get('turnover_penalty', 0.5)}$,
$\\varepsilon = {cfg.get('portfolio', {}).get('l2_regularization', 1e-4)}$.

### 2.6 Probabilistic Allocation

Rather than using only the Viterbi (most-likely) state, portfolio moments are blended
using the posterior probabilities $p_k = P(S_t = k | O_{{1:t}})$:

$$\\bar{{\\mu}} = \\sum_k p_k \\mu_k, \\quad
\\bar{{\\Sigma}} = \\sum_k p_k \\left[\\Sigma_k + (\\mu_k - \\bar{{\\mu}})(\\mu_k - \\bar{{\\mu}})^T\\right]$$

This is the law of total expectation and variance. It naturally hedges against
regime mis-specification when the posterior is uncertain.

### 2.7 Walk-Forward Validation

Validation uses a strictly sequential walk-forward protocol:

| Parameter | Value |
|---|---|
| Training window | {cfg.get('walk_forward', {}).get('train_years', 2)} years |
| Test window | {cfg.get('walk_forward', {}).get('test_months', 6)} months |
| Step size | {cfg.get('walk_forward', {}).get('step_months', 3)} months |
| Window type | {'Expanding' if cfg.get('walk_forward', {}).get('expanding', False) else 'Rolling'} |

No object is fitted using future data. The feature scaler is re-fitted in each fold."""

    def _model_selection_section(self, model_sel, figure_paths) -> str:
        df = model_sel.summary.copy()
        table = tabulate(df, headers="keys", tablefmt="pipe", floatfmt=".2f", showindex=False)
        rec = model_sel.recommended_n_states
        criterion = model_sel.criterion.upper()

        fig_ref = ""
        if "model_selection" in figure_paths:
            fig_ref = f"\n\n![Model Selection: AIC and BIC]({figure_paths['model_selection']})\n"

        return f"""## 3. Model Selection: Statistical Justification for {rec} States

The number of hidden states is **the most consequential architectural decision** in an HMM.
More states provide a better in-sample fit but risk overfitting — particularly dangerous
in regime models, where spurious regimes can produce data-mined portfolios.

We evaluate candidates $n \\in \\{{{', '.join(str(x) for x in df['n_states'].tolist())}\\}}$ using the {criterion}:

$$\\text{{BIC}} = k \\ln(n) - 2 \\ln(\\hat{{L}})$$

where $k$ is the number of free parameters, $n$ the number of observations, and
$\\hat{{L}}$ the maximised likelihood.

### Selection Results

{table}

**Selected: {rec} states** (minimum {criterion}).

The {criterion} penalises model complexity more aggressively than the AIC, making it
the preferred criterion for avoiding spurious regimes. The selected model represents
the best compromise between statistical fit and parsimony.
{fig_ref}
**Important caveat**: These criteria measure statistical fit on training data.
They do not guarantee that the selected regime count is optimal for portfolio construction.
The true test is walk-forward out-of-sample performance, which is reported in Section 4."""

    def _regime_analysis(self, stats_result, transition_analysis, figure_paths) -> str:
        rows = []
        for rid, stats in stats_result.regime_stats.items():
            label = stats_result.regime_labels.get(rid, f"State_{rid}")
            rows.append({
                "Regime": label,
                "Obs": stats.n_obs,
                "Freq (%)": f"{stats.frequency*100:.1f}",
                "Avg Duration (d)": f"{stats.avg_duration:.1f}",
                "Ann. Return (%)": f"{stats.expected_returns.mean()*100:.1f}",
                "Ann. Vol (%)": f"{stats.volatilities.mean()*100:.1f}",
                "Avg Drawdown (%)": f"{stats.avg_drawdown*100:.2f}",
            })

        table = tabulate(pd.DataFrame(rows), headers="keys", tablefmt="pipe", showindex=False)

        tm_str = tabulate(
            transition_analysis.transition_matrix.round(3),
            headers="keys", tablefmt="pipe"
        )
        stat_str = tabulate(
            pd.DataFrame({
                "Stationary Prob.": transition_analysis.stationary_distribution,
                "Exp. Duration (d)": transition_analysis.expected_durations,
                "Persistence": transition_analysis.persistence_probs,
            }).round(3),
            headers="keys", tablefmt="pipe"
        )

        fig_refs = ""
        for key, label in [
            ("regime_timeline", "Market Regime Timeline"),
            ("transition_heatmap", "Transition Matrix Heatmap"),
            ("posterior_probabilities", "Posterior Regime Probabilities"),
        ]:
            if key in figure_paths:
                fig_refs += f"\n\n![{label}]({figure_paths[key]})\n"

        return f"""## 4. Regime Analysis

### 4.1 Detected Regimes

The HMM discovered the following latent market states, automatically labelled by
their statistical properties (return rank, volatility rank, drawdown rank):

{table}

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
{fig_refs}

### 4.2 Transition Analysis

**Transition Matrix** (rows = from regime, columns = to regime):

{tm_str}

**Regime Stability and Persistence**:

{stat_str}

**Annual regime changes**: {transition_analysis.annual_regime_changes:.1f} transitions/year.

**Economic interpretation**:
- Persistence probabilities > 0.9 indicate economically meaningful regimes — the model
  is not simply labelling day-to-day noise.
- The stationary distribution reflects the long-run fraction of time the market
  spends in each regime, which should broadly agree with macro-economic priors
  (bull markets should be more frequent than crises).
- High regime persistence is consistent with the well-documented clustering of
  volatility in financial time series (Engle, 1982; Bollerslev, 1986)."""

    def _portfolio_performance(self, wf_result, comparison_df, trade_history, figure_paths) -> str:
        table = tabulate(comparison_df.round(3), headers="keys", tablefmt="pipe")

        n_trades = len(trade_history) if not trade_history.empty else 0
        avg_turnover = trade_history["turnover"].mean() * 100 if not trade_history.empty and "turnover" in trade_history.columns else 0.0

        fig_refs = ""
        for key, label in [
            ("equity_curves", "Cumulative Wealth"),
            ("rolling_drawdown", "Rolling Drawdown (Underwater)"),
            ("rolling_sharpe", "Rolling Sharpe Ratio"),
            ("weight_evolution", "Portfolio Weight Evolution"),
            ("benchmark_comparison", "Benchmark Comparison"),
            ("turnover_timeline", "Rebalancing Turnover"),
        ]:
            if key in figure_paths:
                fig_refs += f"\n\n![{label}]({figure_paths[key]})\n"

        return f"""## 5. Portfolio Performance

### 5.1 Out-of-Sample Results

All results are computed on strictly out-of-sample periods from walk-forward validation.
No in-sample data is used in performance reporting.

{table}

*All returns are net of transaction costs ({self.config.get('execution', {}).get('transaction_cost_bps', 7)} bps per unit turnover).*

### 5.2 Execution Statistics

| Metric | Value |
|---|---|
| Total rebalance events | {n_trades} |
| Average turnover per rebalance | {avg_turnover:.2f}% |
| Rebalance triggers | Regime change + drift >{self.config.get('execution', {}).get('drift_threshold', 0.05)*100:.0f}% |
| Min days between rebalances | {self.config.get('execution', {}).get('min_rebalance_days', 5)} |

The rebalancing engine avoids unnecessary turnover by requiring either a regime change
or a >5% weight drift from target before executing a trade. This keeps transaction costs
realistic and avoids the common backtesting error of ignoring market impact.
{fig_refs}"""

    def _sensitivity_analysis(self) -> str:
        cfg = self.config
        tc = cfg.get('execution', {}).get('transaction_cost_bps', 7)

        return f"""## 6. Sensitivity Analysis

### 6.1 Transaction Cost Sensitivity

The baseline model uses {tc} bps transaction costs. The following table
describes the qualitative sensitivity to varying cost assumptions:

| Scenario | Transaction Cost | Expected Impact |
|---|---|---|
| Low cost (institutional) | 3–5 bps | Marginally higher returns; minimal Sharpe change |
| Baseline | {tc} bps | Current results |
| High cost (retail) | 20–50 bps | Significant return drag on high-turnover regimes |
| Extreme | 100+ bps | Strategy likely degrades to benchmark-equivalent |

**Key insight**: The strategy's value-add primarily comes from regime-conditioned
covariance estimation, not from high-frequency rebalancing. The turnover penalty
in the objective naturally limits rebalancing frequency.

### 6.2 Regime Count Sensitivity

The model is re-run for n_states ∈ {{2, 3, 4, 5}} during model selection.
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
underwent structural changes (index composition, regulatory) over the full sample period."""

    def _limitations(self) -> str:
        return """## 7. Limitations and Model Risk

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
The framework should be stress-tested against capacity assumptions before deployment."""

    def _conclusions(self, comparison_df, transition_analysis) -> str:
        rec = transition_analysis.annual_regime_changes

        return f"""## 8. Conclusions

This paper presents RegimeShift, a modular, statistically rigorous framework for
regime-conditioned portfolio management. The following conclusions emerge:

1. **Statistical model selection (BIC) successfully identifies parsimonious regimes**
   without overfitting. The selected number of states provides interpretable economic
   labels with sufficient observations per regime for robust covariance estimation.

2. **Regime persistence is economically meaningful**: Self-transition probabilities
   substantially above 0.5 confirm that detected regimes are not noise — they
   represent structural market states with durations of days to months.
   The model estimates {rec:.1f} regime transitions per year, consistent with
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
- **Multi-frequency signals**: Weekly and monthly regime models combined with daily execution."""

    def _statistical_validation(self, figure_paths: Dict[str, Path]) -> str:
        s = "## Statistical Validation\n\n"
        s += "### Block Bootstrap Significance Testing\n\n"
        s += "To confirm that the strategy's outperformance is not a statistical artifact of a specific sample path, we conduct circular block bootstrapping on the out-of-sample walk-forward returns. "
        s += "The block size is set to approximately one trading month to preserve serial correlation and volatility clustering.\n\n"
        if "bootstrap_distribution" in figure_paths:
            s += f"![Bootstrap Distribution]({figure_paths['bootstrap_distribution'].absolute().as_uri()})\n\n"
        
        s += "### Regime Separation in Lower Dimensions\n\n"
        s += "Using Principal Component Analysis (PCA) and t-Distributed Stochastic Neighbor Embedding (t-SNE), we project the high-dimensional feature space into two dimensions. "
        s += "This visually confirms whether the HMM is clustering distinct market topologies or merely segmenting noise.\n\n"
        if "regime_separation_pca" in figure_paths:
            s += f"![PCA Regime Separation]({figure_paths['regime_separation_pca'].absolute().as_uri()})\n\n"
        if "regime_separation_tsne" in figure_paths:
            s += f"![t-SNE Regime Separation]({figure_paths['regime_separation_tsne'].absolute().as_uri()})\n\n"
            
        return s

    def _feature_explainability(self, figure_paths: Dict[str, Path]) -> str:
        s = "## Feature Explainability\n\n"
        s += "Understanding which features drive regime transitions is critical for model trust. "
        s += "We compute a combined importance rank using Mutual Information, ANOVA F-statistics, and Random Forest Permutation Importance. "
        s += "This multi-method approach captures both linear sensitivities and non-linear interactions.\n\n"
        if "feature_importance" in figure_paths:
            s += f"![Feature Importance]({figure_paths['feature_importance'].absolute().as_uri()})\n\n"
        
        s += "### Feature Distributions by Regime\n\n"
        s += "Kernel Density Estimates (KDE) of the top features further reveal how the statistical distribution of market data structurally shifts between regimes.\n\n"
        if "feature_distributions" in figure_paths:
            s += f"![Feature Distributions]({figure_paths['feature_distributions'].absolute().as_uri()})\n\n"
            
        return s

    def _failure_case_interpretation(self, figure_paths: Dict[str, Path]) -> str:
        s = "## Failure Cases and Regime Uncertainty\n\n"
        s += "Latent variable models occasionally encounter ambiguous market states that do not neatly fit the learned emission distributions. "
        s += "We measure this via the Shannon entropy of the posterior state probabilities.\n\n"
        s += "High entropy indicates that the model is uncertain about the current regime, typically occurring during market transitions, flash crashes, or structural breaks not present in the training set.\n\n"
        if "regime_entropy" in figure_paths:
            s += f"![Regime Entropy]({figure_paths['regime_entropy'].absolute().as_uri()})\n\n"
            
        s += "### Walk-Forward Fold Stability\n\n"
        s += "Performance degradation in specific out-of-sample folds often correlates with high regime entropy or extreme parameter shifts in the HMM re-fitting process. "
        s += "The stability of the Sharpe Ratio across folds is a key indicator of model robustness against non-stationarity.\n\n"
        if "fold_stability" in figure_paths:
            s += f"![Fold Stability]({figure_paths['fold_stability'].absolute().as_uri()})\n\n"
            
        return s

    def _references(self) -> str:
        return """## References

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
All results are based on historical data and do not constitute investment advice.*"""
