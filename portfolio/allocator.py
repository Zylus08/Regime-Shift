"""
portfolio/allocator.py
======================
Regime-conditioned capital allocation dispatcher.

This module bridges the regime statistics layer and the portfolio optimizer.
It supports two allocation modes:

Hard allocation
---------------
Use the most likely (Viterbi) regime to select the regime statistics and
optimise a single portfolio.

Probabilistic allocation
------------------------
Weight the regime statistics by the posterior probabilities:

    μ_blend  = Σ_k  P(k | obs) * μ_k
    Σ_blend  = Σ_k  P(k | obs) * [Σ_k + (μ_k - μ_blend)(μ_k - μ_blend)^T]

This is the law of total expectation and total variance.  It produces a
blended covariance that accounts for both within-regime uncertainty and
between-regime uncertainty, and is more robust to regime mis-specification.

Architecture
------------
    RegimeStatisticsResult
    HMMResult (posterior probs)
          ↓
       Allocator
          ↓
    MeanVarianceOptimizer
          ↓
    pd.Series (weights)

The allocator is designed to be extended without changing the optimizer:
new allocation strategies (e.g. factor-model-based blending) can be added
as new allocation modes.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from models.hmm_model import HMMResult
from portfolio.constraints import PortfolioConstraints
from portfolio.optimizer import MeanVarianceOptimizer
from regimes.regime_statistics import RegimeStatisticsResult
from utils.logger import get_logger

log = get_logger(__name__)


class RegimeAllocator:
    """
    Dispatch capital allocation using regime-conditioned statistics.

    Parameters
    ----------
    optimizer : MeanVarianceOptimizer
        Fitted or configured optimizer instance.
    mode : str
        ``"hard"`` — use most-likely regime only.
        ``"probabilistic"`` — blend across all regimes via posterior probs.
    prob_threshold : float
        Posterior probabilities below this threshold are zeroed out (sparse
        blending) to reduce noise from near-zero probabilities.
    """

    def __init__(
        self,
        optimizer: MeanVarianceOptimizer,
        mode: str = "probabilistic",
        prob_threshold: float = 0.05,
    ) -> None:
        if mode not in {"hard", "probabilistic"}:
            raise ValueError(
                f"Unknown allocation mode '{mode}'. Use 'hard' or 'probabilistic'."
            )
        self.optimizer = optimizer
        self.mode = mode
        self.prob_threshold = prob_threshold

    def allocate(
        self,
        stats_result: RegimeStatisticsResult,
        hmm_result: HMMResult,
        observation_date: pd.Timestamp,
        prev_weights: Optional[pd.Series] = None,
    ) -> pd.Series:
        """
        Compute optimal portfolio weights for a given date.

        Parameters
        ----------
        stats_result : RegimeStatisticsResult
            Per-regime estimated moments.
        hmm_result : HMMResult
            Full HMM inference result including posterior probabilities.
        observation_date : pd.Timestamp
            The date at which allocation is computed (used to look up
            posterior probabilities).
        prev_weights : pd.Series, optional
            Previous weights for turnover computation.

        Returns
        -------
        pd.Series
            Portfolio weights, indexed by asset name.
        """
        if self.mode == "probabilistic":
            return self._probabilistic_allocate(
                stats_result, hmm_result, observation_date, prev_weights
            )
        else:
            return self._hard_allocate(
                stats_result, hmm_result, observation_date, prev_weights
            )

    # ------------------------------------------------------------------
    # Allocation strategies
    # ------------------------------------------------------------------

    def _hard_allocate(
        self,
        stats_result: RegimeStatisticsResult,
        hmm_result: HMMResult,
        observation_date: pd.Timestamp,
        prev_weights: Optional[pd.Series],
    ) -> pd.Series:
        """Allocate using the single most-likely (Viterbi) regime."""
        # Locate the Viterbi state at observation_date
        if observation_date in hmm_result.index:
            loc = hmm_result.index.get_loc(observation_date)
        else:
            # Use the last available state
            loc = -1

        regime_id = int(hmm_result.state_sequence[loc])
        stats = stats_result.get_stats(regime_id)

        log.debug(
            "Hard allocation: regime %d on %s.",
            regime_id,
            observation_date.date(),
        )

        return self.optimizer.optimize(
            expected_returns=stats.expected_returns,
            covariance=stats.covariance,
            prev_weights=prev_weights,
        )

    def _probabilistic_allocate(
        self,
        stats_result: RegimeStatisticsResult,
        hmm_result: HMMResult,
        observation_date: pd.Timestamp,
        prev_weights: Optional[pd.Series],
    ) -> pd.Series:
        """
        Blend regime statistics using posterior probabilities.

        Uses the law of total expectation and total variance:
            E[r] = Σ_k p_k μ_k
            Var[r] = Σ_k p_k (Σ_k + (μ_k - μ)(μ_k - μ)^T)
        """
        if observation_date in hmm_result.index:
            loc = hmm_result.index.get_loc(observation_date)
        else:
            loc = -1

        posterior_row = hmm_result.posterior_probs.iloc[loc].values
        n_regimes = hmm_result.n_states
        assets = stats_result.assets

        # Apply probability threshold (sparse blending)
        posterior_row = np.where(
            posterior_row >= self.prob_threshold, posterior_row, 0.0
        )
        total = posterior_row.sum()
        if total < 1e-10:
            # Uniform fallback
            posterior_row = np.ones(n_regimes) / n_regimes
        else:
            posterior_row /= total

        log.debug(
            "Probabilistic allocation on %s: regime probs = %s",
            observation_date.date(),
            {k: f"{p:.3f}" for k, p in enumerate(posterior_row)},
        )

        # Blended expected returns (law of total expectation)
        blended_mu = np.zeros(len(assets))
        for k in range(n_regimes):
            if posterior_row[k] < 1e-10:
                continue
            stats = stats_result.get_stats(k)
            blended_mu += posterior_row[k] * stats.expected_returns.values

        blended_mu_series = pd.Series(blended_mu, index=assets)

        # Blended covariance (law of total variance)
        n_assets = len(assets)
        blended_cov = np.zeros((n_assets, n_assets))

        for k in range(n_regimes):
            if posterior_row[k] < 1e-10:
                continue
            stats = stats_result.get_stats(k)
            mu_k = stats.expected_returns.values
            cov_k = stats.covariance.values
            diff = (mu_k - blended_mu).reshape(-1, 1)
            blended_cov += posterior_row[k] * (cov_k + diff @ diff.T)

        blended_cov_df = pd.DataFrame(blended_cov, index=assets, columns=assets)

        return self.optimizer.optimize(
            expected_returns=blended_mu_series,
            covariance=blended_cov_df,
            prev_weights=prev_weights,
        )
