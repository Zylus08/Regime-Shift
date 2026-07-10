"""
execution/rebalance.py
======================
Portfolio rebalancing engine.

Rebalancing philosophy
----------------------
Rebalancing incurs transaction costs and market impact.  This engine
rebalances only when:

    1. A regime change is detected (the primary signal).
    2. Portfolio drift exceeds a configurable threshold (risk control).
    3. A minimum number of days has elapsed since the last rebalance
       (cooldown to prevent rapid oscillation).

This avoids the two failure modes:
    - Over-rebalancing: chasing every minor regime probability shift.
    - Under-rebalancing: holding stale allocations through structural changes.

Transaction cost model
----------------------
    Cost = Σ |w_new_i - w_old_i| × cost_bps × portfolio_value

where cost_bps is in basis points (1 bp = 0.0001).

The cost is subtracted from portfolio returns on the rebalancing day.

Trade log
---------
Every rebalance event is recorded with:
    - Date
    - Previous weights
    - New weights
    - Turnover
    - Transaction cost
    - Trigger (regime_change | drift | scheduled)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class TradeRecord:
    """A single rebalancing event record."""
    date: pd.Timestamp
    trigger: str                    # "regime_change" | "drift" | "scheduled"
    prev_weights: pd.Series
    new_weights: pd.Series
    turnover: float
    transaction_cost_bps: float
    transaction_cost_fraction: float  # as fraction of portfolio value
    prev_regime: Optional[int]
    new_regime: Optional[int]


@dataclass
class RebalanceHistory:
    """Complete rebalancing log over the backtest."""
    trades: List[TradeRecord] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert trade records to a flat DataFrame."""
        if not self.trades:
            return pd.DataFrame()
        rows = []
        for t in self.trades:
            row = {
                "date": t.date,
                "trigger": t.trigger,
                "turnover": t.turnover,
                "cost_bps": t.transaction_cost_bps,
                "cost_fraction": t.transaction_cost_fraction,
                "prev_regime": t.prev_regime,
                "new_regime": t.new_regime,
            }
            for asset, w in t.new_weights.items():
                row[f"w_{asset}"] = w
            rows.append(row)
        return pd.DataFrame(rows).set_index("date")

    @property
    def n_trades(self) -> int:
        return len(self.trades)

    @property
    def avg_turnover(self) -> float:
        if not self.trades:
            return 0.0
        return float(np.mean([t.turnover for t in self.trades]))

    @property
    def total_cost_fraction(self) -> float:
        return float(sum(t.transaction_cost_fraction for t in self.trades))


class RebalanceEngine:
    """
    Manages portfolio rebalancing decisions.

    Parameters
    ----------
    transaction_cost_bps : float
        Cost per unit of one-way turnover in basis points.
        e.g. 7 bps means 0.0007 per unit turnover.
    drift_threshold : float
        Fractional drift from target that triggers rebalancing.
        e.g. 0.05 = 5% absolute weight drift on any asset.
    min_rebalance_days : int
        Minimum calendar days between rebalances (cooldown).
    """

    def __init__(
        self,
        transaction_cost_bps: float = 7.0,
        drift_threshold: float = 0.05,
        min_rebalance_days: int = 5,
    ) -> None:
        self.cost_per_turnover = transaction_cost_bps / 10_000
        self.drift_threshold = drift_threshold
        self.min_rebalance_days = min_rebalance_days

        self._current_weights: Optional[pd.Series] = None
        self._current_regime: Optional[int] = None
        self._last_rebalance_date: Optional[pd.Timestamp] = None
        self.history: RebalanceHistory = RebalanceHistory()

    def should_rebalance(
        self,
        date: pd.Timestamp,
        target_weights: pd.Series,
        current_regime: int,
    ) -> Tuple[bool, str]:
        """
        Determine whether a rebalance should occur on the given date.

        Parameters
        ----------
        date : pd.Timestamp
        target_weights : pd.Series
            Newly computed optimal weights.
        current_regime : int
            The current regime from the HMM.

        Returns
        -------
        (should_rebalance: bool, trigger: str)
        """
        # First trade
        if self._current_weights is None:
            return True, "initial"

        # Cooldown check
        if self._last_rebalance_date is not None:
            days_since = (date - self._last_rebalance_date).days
            if days_since < self.min_rebalance_days:
                return False, "cooldown"

        # Regime change
        if current_regime != self._current_regime:
            return True, "regime_change"

        # Drift check
        drift = (target_weights - self._current_weights).abs().max()
        if drift > self.drift_threshold:
            return True, "drift"

        return False, "none"

    def execute(
        self,
        date: pd.Timestamp,
        target_weights: pd.Series,
        current_regime: int,
        trigger: str,
    ) -> float:
        """
        Execute a rebalance and return the transaction cost fraction.

        Parameters
        ----------
        date : pd.Timestamp
        target_weights : pd.Series
        current_regime : int
        trigger : str

        Returns
        -------
        float
            Transaction cost as a fraction of portfolio value.
        """
        prev_weights = (
            self._current_weights
            if self._current_weights is not None
            else pd.Series(
                np.ones(len(target_weights)) / len(target_weights),
                index=target_weights.index,
            )
        )

        turnover = (target_weights - prev_weights).abs().sum()
        cost_fraction = turnover * self.cost_per_turnover

        record = TradeRecord(
            date=date,
            trigger=trigger,
            prev_weights=prev_weights.copy(),
            new_weights=target_weights.copy(),
            turnover=float(turnover),
            transaction_cost_bps=self.cost_per_turnover * 10_000,
            transaction_cost_fraction=float(cost_fraction),
            prev_regime=self._current_regime,
            new_regime=current_regime,
        )
        self.history.trades.append(record)

        log.debug(
            "Rebalance on %s [%s]: turnover=%.2f%%, cost=%.2f bps",
            date.date(),
            trigger,
            turnover * 100,
            cost_fraction * 10_000,
        )

        self._current_weights = target_weights.copy()
        self._current_regime = current_regime
        self._last_rebalance_date = date

        return float(cost_fraction)

    def drift_from_target(self, target_weights: pd.Series) -> float:
        """Return maximum absolute drift from target weights."""
        if self._current_weights is None:
            return float("inf")
        return float((target_weights - self._current_weights).abs().max())

    @property
    def current_weights(self) -> Optional[pd.Series]:
        return self._current_weights

    def reset(self) -> None:
        """Reset engine state (used between walk-forward folds)."""
        self._current_weights = None
        self._current_regime = None
        self._last_rebalance_date = None
        self.history = RebalanceHistory()
