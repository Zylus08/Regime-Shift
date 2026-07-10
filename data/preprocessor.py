"""
data/preprocessor.py
====================
Transforms raw aligned prices into analysis-ready returns and diagnostics.

Responsibilities
----------------
* Compute log returns (preferred over simple returns for HMM feature inputs
  due to additivity and approximate normality).
* Drop leading NaN rows that arise from calendar alignment.
* Validate data quality and emit warnings for suspicious observations.
* Produce a clean ``ProcessedData`` object consumed downstream.

Note on return convention
-------------------------
Log return: r_t = ln(P_t / P_{t-1})

Log returns are used as the primary representation because:
1. They are time-additive (multi-period return = sum of daily returns).
2. They are better approximated by a normal distribution than simple returns.
3. The Gaussian HMM assumption is more defensible on log-return features.

Simple returns are also retained for portfolio P&L calculations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from data.loader import RawMarketData
from utils.logger import get_logger

log = get_logger(__name__)

# Threshold: flag individual returns larger than this as potentially erroneous
_EXTREME_RETURN_THRESHOLD: float = 0.20   # 20% single-day move


@dataclass
class ProcessedData:
    """
    Analysis-ready dataset produced by the preprocessor.

    Attributes
    ----------
    log_returns : pd.DataFrame
        Daily log returns.  Shape: (T-1, n_assets).
    simple_returns : pd.DataFrame
        Daily simple returns.  Shape: (T-1, n_assets).
    prices : pd.DataFrame
        Aligned adjusted closing prices.  Shape: (T, n_assets).
    volumes : pd.DataFrame
        Aligned volumes (may be empty).
    assets : List[str]
        Asset labels (column names).
    start_date : pd.Timestamp
    end_date : pd.Timestamp
    quality_report : Dict[str, object]
        Diagnostic statistics on data quality.
    """

    log_returns: pd.DataFrame
    simple_returns: pd.DataFrame
    prices: pd.DataFrame
    volumes: pd.DataFrame
    assets: List[str]
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    quality_report: Dict[str, object] = field(default_factory=dict)


class DataPreprocessor:
    """
    Convert ``RawMarketData`` into ``ProcessedData``.

    Parameters
    ----------
    min_obs_required : int
        Minimum number of observations required to proceed.
    extreme_return_threshold : float
        Flag daily returns exceeding this magnitude as suspicious.
    """

    def __init__(
        self,
        min_obs_required: int = 252,
        extreme_return_threshold: float = _EXTREME_RETURN_THRESHOLD,
    ) -> None:
        self.min_obs_required = min_obs_required
        self.extreme_return_threshold = extreme_return_threshold

    def process(self, raw: RawMarketData) -> ProcessedData:
        """
        Run the full preprocessing pipeline.

        Steps
        -----
        1. Drop rows where any asset price is missing (after ffill exhausted).
        2. Validate minimum observation count.
        3. Compute log and simple returns.
        4. Run data quality audit.

        Parameters
        ----------
        raw : RawMarketData

        Returns
        -------
        ProcessedData
        """
        log.info("Preprocessing raw market data …")

        prices = raw.prices.copy()
        volumes = raw.volumes.copy()

        # ── Step 1: Remove rows with any remaining NaN ─────────────────────
        n_before = len(prices)
        prices = prices.dropna(how="any")
        n_dropped = n_before - len(prices)
        if n_dropped > 0:
            log.warning(
                "Dropped %d rows with NaN prices after calendar alignment.",
                n_dropped,
            )

        # Align volumes to the same index
        if not volumes.empty:
            volumes = volumes.reindex(prices.index).fillna(0.0)

        # ── Step 2: Validate observation count ─────────────────────────────
        n_obs = len(prices)
        if n_obs < self.min_obs_required:
            raise ValueError(
                f"Insufficient data: {n_obs} observations available, "
                f"but {self.min_obs_required} required. "
                "Extend the date range or reduce min_obs_required."
            )
        log.info("Price history spans %d trading days.", n_obs)

        # ── Step 3: Compute returns ─────────────────────────────────────────
        log_returns = np.log(prices / prices.shift(1)).dropna()
        simple_returns = prices.pct_change().dropna()

        log.info(
            "Returns computed: %d observations, %d assets.",
            len(log_returns),
            len(log_returns.columns),
        )

        # ── Step 4: Quality audit ───────────────────────────────────────────
        quality_report = self._audit(prices, log_returns)

        return ProcessedData(
            log_returns=log_returns,
            simple_returns=simple_returns,
            prices=prices,
            volumes=volumes,
            assets=list(prices.columns),
            start_date=prices.index[0],
            end_date=prices.index[-1],
            quality_report=quality_report,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _audit(
        self,
        prices: pd.DataFrame,
        log_returns: pd.DataFrame,
    ) -> Dict[str, object]:
        """
        Produce a data quality report.

        Returns
        -------
        dict with audit statistics
        """
        report: Dict[str, object] = {}

        for col in log_returns.columns:
            series = log_returns[col]
            extreme_mask = series.abs() > self.extreme_return_threshold
            n_extreme = int(extreme_mask.sum())

            if n_extreme > 0:
                log.warning(
                    "Asset '%s': %d daily log-returns exceed %.0f%% — "
                    "verify these are real moves, not data errors.",
                    col,
                    n_extreme,
                    self.extreme_return_threshold * 100,
                )
                log.debug(
                    "Extreme dates for %s:\n%s",
                    col,
                    series[extreme_mask].to_string(),
                )

            report[col] = {
                "n_obs": len(series),
                "mean": float(series.mean()),
                "std": float(series.std()),
                "min": float(series.min()),
                "max": float(series.max()),
                "n_extreme": n_extreme,
                "n_zero_prices": int((prices[col] == 0).sum()),
            }

        log.info("Data quality audit complete.")
        return report
