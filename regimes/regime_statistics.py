"""
regimes/regime_statistics.py
=============================
Intermediate statistical layer between the HMM and the portfolio optimizer.

Architecture
------------
    Market Data → Features → HMM → [Regime Statistics] → Portfolio Optimizer

The optimizer must NEVER receive the raw HMM model or feature matrix directly.
Instead, this module computes a clean set of financial statistics for each
detected regime:

    * Expected return vector (per asset, annualised)
    * Covariance matrix (with optional Ledoit-Wolf shrinkage)
    * Annualised volatility per asset
    * Average drawdown
    * Average regime duration
    * Regime frequency (fraction of time in each regime)

These quantities are estimated using ONLY the observations belonging to
a given regime (dynamic parameter estimation requirement).

Covariance Estimation
---------------------
Two estimators are supported:

    1. ``"sample"``      — Standard sample covariance matrix (MLE).
       Suffers from estimation error in high dimensions (p ≈ n).

    2. ``"ledoit_wolf"`` — Oracle approximating shrinkage estimator.
       (Ledoit & Wolf, 2004; Chen, Wiesel, Eldar & Hero, 2010)
       Shrinks the sample covariance towards a scaled identity matrix,
       reducing estimation error at the cost of bias.
       Recommended for financial covariance estimation.

The regime statistics layer intentionally decouples statistical estimation
from portfolio optimisation, making each independently testable and swappable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf, EmpiricalCovariance

from models.hmm_model import HMMResult
from utils.logger import get_logger

log = get_logger(__name__)

_ANNUALIZATION = 252


@dataclass
class RegimeStats:
    """
    Per-regime statistical summary consumed by the portfolio optimizer.

    Attributes
    ----------
    regime_id : int
        Anonymous regime identifier (0-indexed from HMM).
    n_obs : int
        Number of observations assigned to this regime.
    expected_returns : pd.Series
        Annualised mean log return per asset.
    covariance : pd.DataFrame
        Annualised covariance matrix (n_assets × n_assets).
    volatilities : pd.Series
        Annualised volatility per asset (sqrt of diagonal of cov).
    avg_drawdown : float
        Average drawdown during this regime (negative number).
    avg_duration : float
        Average number of consecutive days in this regime.
    frequency : float
        Fraction of total observations in this regime.
    sharpe_ratios : pd.Series
        Per-asset Sharpe ratio within this regime (annualised, no rf).
    """

    regime_id: int
    n_obs: int
    expected_returns: pd.Series
    covariance: pd.DataFrame
    volatilities: pd.Series
    avg_drawdown: float
    avg_duration: float
    frequency: float
    sharpe_ratios: pd.Series
    skewness: pd.Series
    kurtosis: pd.Series
    max_drawdown: float


@dataclass
class RegimeStatisticsResult:
    """
    Collection of per-regime statistics plus cross-regime summary.

    Attributes
    ----------
    regime_stats : Dict[int, RegimeStats]
        Statistics for each regime, keyed by regime_id.
    regime_labels : Dict[int, str]
        Semantic labels assigned to each regime (set by classifier).
    n_regimes : int
        Total number of regimes.
    assets : List[str]
    """

    regime_stats: Dict[int, RegimeStats]
    regime_labels: Dict[int, str] = field(default_factory=dict)
    n_regimes: int = 0
    assets: List[str] = field(default_factory=list)

    def get_stats(self, regime_id: int) -> RegimeStats:
        """Retrieve stats for a specific regime."""
        if regime_id not in self.regime_stats:
            raise KeyError(f"Regime {regime_id} not found in statistics.")
        return self.regime_stats[regime_id]

    def summary_table(self) -> pd.DataFrame:
        """Return a formatted summary DataFrame of all regimes."""
        rows = []
        for rid, stats in self.regime_stats.items():
            label = self.regime_labels.get(rid, f"State_{rid}")
            rows.append({
                "Regime": rid,
                "Label": label,
                "N_Obs": stats.n_obs,
                "Frequency (%)": f"{stats.frequency * 100:.1f}",
                "Avg Duration (days)": f"{stats.avg_duration:.1f}",
                "Avg Drawdown (%)": f"{stats.avg_drawdown * 100:.2f}",
                "Max Drawdown (%)": f"{stats.max_drawdown * 100:.2f}",
            })
        return pd.DataFrame(rows).set_index("Regime")


class RegimeStatisticsEstimator:
    """
    Estimate financial statistics for each detected regime.

    Parameters
    ----------
    covariance_estimator : str
        ``"sample"`` or ``"ledoit_wolf"``.
    annualization_factor : int
        Number of trading days per year for annualising statistics.
    min_obs_per_regime : int
        Minimum observations required to estimate statistics for a regime.
        If a regime has fewer, it falls back to the pooled estimate.
    """

    def __init__(
        self,
        covariance_estimator: str = "ledoit_wolf",
        annualization_factor: int = _ANNUALIZATION,
        min_obs_per_regime: int = 30,
    ) -> None:
        if covariance_estimator not in {"sample", "ledoit_wolf"}:
            raise ValueError(
                f"Unknown covariance estimator: '{covariance_estimator}'. "
                "Use 'sample' or 'ledoit_wolf'."
            )
        self.covariance_estimator = covariance_estimator
        self.annualization_factor = annualization_factor
        self.min_obs_per_regime = min_obs_per_regime

    def estimate(
        self,
        hmm_result: HMMResult,
        simple_returns: pd.DataFrame,
    ) -> RegimeStatisticsResult:
        """
        Compute per-regime statistics from HMM output and return data.

        Parameters
        ----------
        hmm_result : HMMResult
            Output from GaussianHMMModel.predict().
        simple_returns : pd.DataFrame
            Simple (not log) returns aligned to the same index.
            Using simple returns for statistics preserves correct P&L aggregation.

        Returns
        -------
        RegimeStatisticsResult
        """
        # Align returns to HMM index
        aligned_returns = simple_returns.reindex(hmm_result.index).dropna()
        state_series = pd.Series(
            hmm_result.state_sequence,
            index=hmm_result.index,
            name="state",
        ).reindex(aligned_returns.index)

        assets = list(aligned_returns.columns)
        n_regimes = hmm_result.n_states
        n_total = len(aligned_returns)

        log.info(
            "Estimating regime statistics (%s covariance, %d regimes, %d obs) …",
            self.covariance_estimator,
            n_regimes,
            n_total,
        )

        # Pooled statistics as fallback for sparse regimes
        pooled_returns, pooled_cov = self._estimate_moments(
            aligned_returns.values, assets
        )

        regime_stats: Dict[int, RegimeStats] = {}

        for regime_id in range(n_regimes):
            mask = state_series == regime_id
            n_obs = int(mask.sum())

            if n_obs < self.min_obs_per_regime:
                log.warning(
                    "Regime %d has only %d observations — using pooled fallback.",
                    regime_id,
                    n_obs,
                )
                regime_returns_vals = aligned_returns.values
                use_pooled = True
            else:
                regime_returns_vals = aligned_returns[mask].values
                use_pooled = False

            exp_ret, cov = self._estimate_moments(regime_returns_vals, assets)

            if use_pooled:
                exp_ret = pooled_returns
                cov = pooled_cov

            vols = pd.Series(
                np.sqrt(np.diag(cov.values)) * np.sqrt(self.annualization_factor),
                index=assets,
            )

            sharpe = pd.Series(
                {
                    a: (exp_ret[a] / (vols[a] + 1e-10))
                    for a in assets
                }
            )

            avg_drawdown = self._compute_avg_drawdown(
                aligned_returns[mask] if not use_pooled else aligned_returns
            )
            
            # Additional advanced metrics
            regime_ret_df = aligned_returns[mask] if not use_pooled else aligned_returns
            max_drawdown = float(self._compute_max_drawdown(regime_ret_df))
            skewness = regime_ret_df.skew()
            kurtosis = regime_ret_df.kurtosis()
            
            avg_duration = self._compute_avg_duration(state_series, regime_id)
            frequency = n_obs / n_total if not use_pooled else 1.0 / n_regimes

            regime_stats[regime_id] = RegimeStats(
                regime_id=regime_id,
                n_obs=n_obs,
                expected_returns=exp_ret,
                covariance=cov,
                volatilities=vols,
                avg_drawdown=avg_drawdown,
                avg_duration=avg_duration,
                frequency=frequency,
                sharpe_ratios=sharpe,
                skewness=skewness,
                kurtosis=kurtosis,
                max_drawdown=max_drawdown,
            )

            log.info(
                "  Regime %d: n_obs=%d, freq=%.1f%%, avg_dur=%.1fd, "
                "avg_dd=%.2f%%",
                regime_id,
                n_obs,
                frequency * 100,
                avg_duration,
                avg_drawdown * 100,
            )

        return RegimeStatisticsResult(
            regime_stats=regime_stats,
            n_regimes=n_regimes,
            assets=assets,
        )

    # ------------------------------------------------------------------
    # Moment estimation
    # ------------------------------------------------------------------

    def _estimate_moments(
        self,
        returns_array: np.ndarray,
        assets: List[str],
    ) -> tuple[pd.Series, pd.DataFrame]:
        """
        Estimate annualised expected returns and covariance matrix.

        Returns
        -------
        (expected_returns : pd.Series, covariance : pd.DataFrame)
        """
        if len(returns_array) < 2:
            n_assets = len(assets)
            zero_ret = pd.Series(np.zeros(n_assets), index=assets)
            eye_cov = pd.DataFrame(
                np.eye(n_assets) * 0.04,
                index=assets,
                columns=assets,
            )
            return zero_ret, eye_cov

        ann = self.annualization_factor

        # Expected returns: annualised mean
        mu = returns_array.mean(axis=0) * ann
        expected_returns = pd.Series(mu, index=assets)

        # Covariance: choose estimator
        if self.covariance_estimator == "ledoit_wolf":
            estimator = LedoitWolf()
        else:
            estimator = EmpiricalCovariance()

        try:
            estimator.fit(returns_array)
            cov_raw = estimator.covariance_
        except Exception as exc:
            log.warning(
                "Covariance estimation failed (%s); falling back to sample. %s",
                self.covariance_estimator,
                exc,
            )
            cov_raw = np.cov(returns_array, rowvar=False)
            if cov_raw.ndim == 0:
                cov_raw = np.array([[float(cov_raw)]])

        cov_annualised = cov_raw * ann
        covariance = pd.DataFrame(cov_annualised, index=assets, columns=assets)

        return expected_returns, covariance

    # ------------------------------------------------------------------
    # Auxiliary statistics
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_avg_drawdown(returns: pd.DataFrame) -> float:
        """Compute the average daily drawdown across all assets."""
        if returns.empty:
            return 0.0
        # Convert simple returns to price index
        idx = (1.0 + returns).cumprod()
        running_max = idx.cummax()
        drawdowns = (idx - running_max) / running_max
        return float(drawdowns.mean().mean())

    @staticmethod
    def _compute_max_drawdown(returns: pd.DataFrame) -> float:
        """Compute the maximum drawdown across all assets."""
        if returns.empty:
            return 0.0
        # Convert simple returns to price index
        idx = (1.0 + returns).cumprod()
        running_max = idx.cummax()
        drawdowns = (idx - running_max) / running_max
        return float(drawdowns.min().min())

    @staticmethod
    def _compute_avg_duration(
        state_series: pd.Series,
        regime_id: int,
    ) -> float:
        """Average length of consecutive runs in this regime."""
        durations = []
        count = 0
        for state in state_series:
            if state == regime_id:
                count += 1
            else:
                if count > 0:
                    durations.append(count)
                count = 0
        if count > 0:
            durations.append(count)

        return float(np.mean(durations)) if durations else 0.0
