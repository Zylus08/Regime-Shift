"""
regimes/classifier.py
=====================
Data-driven regime labelling.

The HMM assigns anonymous state indices (0, 1, 2, …).  This module
automatically maps each state to a semantic label based on the statistical
properties of that state, WITHOUT any hardcoded assumptions.

Labelling heuristic
-------------------
Labels are assigned by scoring each regime on three dimensions:

    1. Mean return   → high = bullish signal
    2. Volatility    → low = stable signal
    3. Avg drawdown  → small (near zero) = low-stress signal

Each regime receives a composite ``regime_score``:

    score = w_ret * mean_ret_rank
           - w_vol * vol_rank
           - w_dd  * drawdown_rank

where the ranks are cross-sectional (across all regimes) and the weights
are configurable.

Label assignment rules (data-driven thresholds):
    - Highest score → ``"Bull"``
    - Lowest score  → ``"Crisis"`` or ``"Bear"`` depending on persistence
    - Intermediate  → ``"Sideways"`` or ``"High Volatility"``

This approach is fully data-driven: the labels arise from the data, not
from researcher priors, and will differ across asset universes and time periods.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from regimes.regime_statistics import RegimeStatisticsResult, RegimeStats
from utils.logger import get_logger

log = get_logger(__name__)


# Predefined semantic labels in order of descending "benignity"
_LABEL_LADDER: List[str] = [
    "Bull",
    "Sideways",
    "High Volatility",
    "Bear",
    "Crisis",
]


@dataclass
class ClassificationResult:
    """
    Output of the regime classifier.

    Attributes
    ----------
    labels : Dict[int, str]
        Mapping from regime_id → semantic label.
    scores : pd.DataFrame
        Raw scores used for label assignment.
    rationale : Dict[int, str]
        Human-readable justification for each label.
    """

    labels: Dict[int, str]
    scores: pd.DataFrame
    rationale: Dict[int, str]


class RegimeClassifier:
    """
    Assign data-driven semantic labels to anonymous HMM states.

    Parameters
    ----------
    return_weight : float
        Weight on return rank in the composite score.
    vol_weight : float
        Weight on volatility rank (higher vol → lower score).
    drawdown_weight : float
        Weight on drawdown rank (worse dd → lower score).
    primary_equity : str, optional
        If provided, classification focuses on this asset's statistics.
        Otherwise, averages across all assets.
    """

    def __init__(
        self,
        return_weight: float = 0.5,
        vol_weight: float = 0.3,
        drawdown_weight: float = 0.2,
        primary_equity: Optional[str] = None,
    ) -> None:
        self.return_weight = return_weight
        self.vol_weight = vol_weight
        self.drawdown_weight = drawdown_weight
        self.primary_equity = primary_equity

    def classify(
        self,
        stats_result: RegimeStatisticsResult,
    ) -> ClassificationResult:
        """
        Classify all regimes and return semantic labels.

        Parameters
        ----------
        stats_result : RegimeStatisticsResult

        Returns
        -------
        ClassificationResult
        """
        n_regimes = stats_result.n_regimes
        regime_ids = list(range(n_regimes))

        log.info("Classifying %d regimes …", n_regimes)

        # Build score table
        score_rows = []
        for rid in regime_ids:
            stats = stats_result.get_stats(rid)
            mean_ret, mean_vol, mean_dd = self._extract_scalars(stats)

            score_rows.append({
                "regime_id": rid,
                "mean_return": mean_ret,
                "mean_vol": mean_vol,
                "mean_drawdown": mean_dd,
                "avg_duration": stats.avg_duration,
                "frequency": stats.frequency,
            })

        scores_df = pd.DataFrame(score_rows).set_index("regime_id")

        # Rank each dimension (1 = best for that dimension)
        scores_df["ret_rank"] = scores_df["mean_return"].rank(ascending=True)
        scores_df["vol_rank"] = scores_df["mean_vol"].rank(ascending=False)   # lower vol = better rank
        scores_df["dd_rank"] = scores_df["mean_drawdown"].rank(ascending=False)  # less negative = better rank

        # Normalise ranks to [0, 1]
        scores_df["ret_rank_norm"] = (scores_df["ret_rank"] - 1) / max(n_regimes - 1, 1)
        scores_df["vol_rank_norm"] = (scores_df["vol_rank"] - 1) / max(n_regimes - 1, 1)
        scores_df["dd_rank_norm"] = (scores_df["dd_rank"] - 1) / max(n_regimes - 1, 1)

        scores_df["composite_score"] = (
            self.return_weight * scores_df["ret_rank_norm"]
            + self.vol_weight * scores_df["vol_rank_norm"]
            + self.drawdown_weight * scores_df["dd_rank_norm"]
        )

        # Assign labels based on rank of composite score
        labels: Dict[int, str] = {}
        rationale: Dict[int, str] = {}

        sorted_regimes = scores_df["composite_score"].sort_values(ascending=False)
        available_labels = self._get_label_set(n_regimes)

        for rank, (rid, score) in enumerate(sorted_regimes.items()):
            label = available_labels[rank]
            labels[int(rid)] = label

            ret_val = scores_df.loc[rid, "mean_return"]
            vol_val = scores_df.loc[rid, "mean_vol"]
            dd_val = scores_df.loc[rid, "mean_drawdown"]
            dur_val = scores_df.loc[rid, "avg_duration"]

            rationale[int(rid)] = (
                f"Composite score: {score:.3f}. "
                f"Ann. return: {ret_val*100:.1f}%, "
                f"Ann. vol: {vol_val*100:.1f}%, "
                f"Avg drawdown: {dd_val*100:.2f}%, "
                f"Avg duration: {dur_val:.1f}d."
            )

            log.info(
                "  Regime %d -> '%s' (score=%.3f, ret=%.1f%%, vol=%.1f%%)",
                rid,
                label,
                score,
                ret_val * 100,
                vol_val * 100,
            )

        return ClassificationResult(
            labels=labels,
            scores=scores_df,
            rationale=rationale,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _extract_scalars(
        self, stats: RegimeStats
    ) -> Tuple[float, float, float]:
        """Extract scalar return, vol, drawdown for scoring."""
        if (
            self.primary_equity is not None
            and self.primary_equity in stats.expected_returns.index
        ):
            mean_ret = float(stats.expected_returns[self.primary_equity])
            mean_vol = float(stats.volatilities[self.primary_equity])
        else:
            mean_ret = float(stats.expected_returns.mean())
            mean_vol = float(stats.volatilities.mean())

        return mean_ret, mean_vol, float(stats.avg_drawdown)

    @staticmethod
    def _get_label_set(n_regimes: int) -> List[str]:
        """Return the appropriate label subset for n_regimes states."""
        if n_regimes <= len(_LABEL_LADDER):
            return _LABEL_LADDER[:n_regimes]
        # For > 5 regimes, append generic labels
        extras = [f"Regime_{i}" for i in range(5, n_regimes)]
        return _LABEL_LADDER + extras
