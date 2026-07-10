"""
portfolio/constraints.py
========================
Defines portfolio constraint specifications as immutable dataclasses.

Centralising constraint definitions serves two purposes:
1. All constraint parameters live in one place — easy to audit and modify.
2. The optimizer receives a strongly-typed object rather than a loose dict.

All constraints are imposed at the portfolio level (not per-asset sector
exposures, which would require a more complex risk model).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass(frozen=True)
class PortfolioConstraints:
    """
    Immutable specification of portfolio construction constraints.

    Attributes
    ----------
    min_weight : float
        Lower bound on each asset weight.  0.0 for long-only.
    max_weight : float
        Upper bound on each individual asset weight.
    max_single_asset : float
        Hard cap on any single position (< max_weight if concentration risk
        is a concern).
    risk_aversion : float
        Lambda — risk-return trade-off coefficient in MVO objective.
        Higher λ → more risk-averse allocations.
    turnover_penalty : float
        Gamma — penalty on portfolio turnover in the objective.
        Higher γ → smaller trades, lower implicit transaction costs.
    l2_regularization : float
        Ridge penalty on weight magnitudes to avoid corner solutions.
    long_only : bool
        If True, enforces min_weight >= 0.0 (no short-selling).
    sum_to_one : bool
        If True, enforces Σ weights = 1 (fully invested).
    asset_lower_bounds : Dict[str, float], optional
        Per-asset minimum weight overrides.
    asset_upper_bounds : Dict[str, float], optional
        Per-asset maximum weight overrides.
    """

    min_weight: float = 0.0
    max_weight: float = 1.0
    max_single_asset: float = 0.70
    risk_aversion: float = 1.0
    turnover_penalty: float = 0.5
    l2_regularization: float = 1e-4
    long_only: bool = True
    sum_to_one: bool = True
    asset_lower_bounds: Dict[str, float] = field(default_factory=dict)
    asset_upper_bounds: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_weight <= self.max_weight <= 1.0:
            raise ValueError(
                f"Invalid weight bounds: [{self.min_weight}, {self.max_weight}]."
            )
        if not 0.0 < self.max_single_asset <= 1.0:
            raise ValueError(
                f"max_single_asset must be in (0, 1]: {self.max_single_asset}"
            )
        if self.risk_aversion < 0:
            raise ValueError("risk_aversion must be non-negative.")
        if self.turnover_penalty < 0:
            raise ValueError("turnover_penalty must be non-negative.")
        if self.l2_regularization < 0:
            raise ValueError("l2_regularization must be non-negative.")

    def get_lower_bound(self, asset: str) -> float:
        """Return the effective lower bound for a given asset."""
        return self.asset_lower_bounds.get(asset, self.min_weight)

    def get_upper_bound(self, asset: str) -> float:
        """Return the effective upper bound for a given asset."""
        return min(
            self.asset_upper_bounds.get(asset, self.max_weight),
            self.max_single_asset,
        )
