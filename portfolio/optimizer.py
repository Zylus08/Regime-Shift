"""
portfolio/optimizer.py
=======================
Constrained Mean-Variance Optimization using CVXPY.

Objective
---------
Maximise the risk-adjusted return net of turnover costs:

    max  w^T μ - λ * w^T Σ w - γ * Σ|w_i - w_prev_i| - ε * ||w||^2

Subject to:
    w_i ≥ lb_i              (per-asset lower bound)
    w_i ≤ ub_i              (per-asset upper bound)
    Σ w_i = 1              (fully invested)

where:
    μ         = expected return vector (annualised)
    Σ         = covariance matrix (annualised)
    λ         = risk aversion coefficient
    γ         = turnover penalty coefficient
    ε         = L2 regularisation strength
    w_prev    = previous portfolio weights (for turnover calculation)

Turnover is modelled using the L1 norm of weight changes:
    Turnover = Σ |w_i - w_prev_i|

The L1 turnover term is linearised via auxiliary variables for CVXPY
compatibility with quadratic + linear objectives.

Design notes
------------
* The objective is formulated in absolute (not relative) terms so that
  the trade-off between return and risk is economically interpretable.
* Ledoit-Wolf shrinkage is applied at the statistics layer, so the optimizer
  receives a well-conditioned covariance matrix.
* Multiple fallback solvers are tried if the primary solver fails.
* An equal-weight fallback is returned if all solvers fail, with a warning.
"""

from __future__ import annotations

from typing import List, Optional

import cvxpy as cp
import numpy as np
import pandas as pd

from portfolio.constraints import PortfolioConstraints
from utils.logger import get_logger

log = get_logger(__name__)

_FALLBACK_SOLVERS = ["CLARABEL", "SCS", "ECOS"]


class MeanVarianceOptimizer:
    """
    CVXPY-based mean-variance optimizer with turnover penalty.

    Parameters
    ----------
    constraints : PortfolioConstraints
        Constraint specification.
    solver : str
        Primary CVXPY solver.
    verbose : bool
        Whether to print solver output.
    """

    def __init__(
        self,
        constraints: PortfolioConstraints,
        solver: str = "CLARABEL",
        verbose: bool = False,
    ) -> None:
        self.constraints = constraints
        self.solver = solver
        self.verbose = verbose

    def optimize(
        self,
        expected_returns: pd.Series,
        covariance: pd.DataFrame,
        prev_weights: Optional[pd.Series] = None,
    ) -> pd.Series:
        """
        Solve the MVO problem and return optimal weights.

        Parameters
        ----------
        expected_returns : pd.Series
            Annualised expected return per asset.
        covariance : pd.DataFrame
            Annualised covariance matrix (n_assets × n_assets).
        prev_weights : pd.Series, optional
            Previous portfolio weights for turnover penalty.
            If None, turnover penalty is computed against equal weights.

        Returns
        -------
        pd.Series
            Optimal portfolio weights.  Index matches ``expected_returns.index``.
        """
        assets = list(expected_returns.index)
        n = len(assets)
        C = self.constraints

        # Validate inputs
        if np.any(np.isnan(expected_returns.values)):
            log.warning("NaN in expected returns — replacing with 0.")
            expected_returns = expected_returns.fillna(0.0)

        cov_array = covariance.values
        if np.any(np.isnan(cov_array)):
            log.warning("NaN in covariance matrix — using identity fallback.")
            cov_array = np.eye(n) * 0.04

        # Ensure PSD covariance (numerical symmetrisation)
        cov_array = (cov_array + cov_array.T) / 2
        cov_array += np.eye(n) * 1e-8   # small ridge for numerical stability

        mu = expected_returns.values.astype(np.float64)
        Sigma = cov_array.astype(np.float64)

        if prev_weights is None:
            w_prev = np.ones(n) / n
        else:
            w_prev = prev_weights.reindex(assets).fillna(1.0 / n).values

        # ── CVXPY problem ─────────────────────────────────────────────
        w = cp.Variable(n, name="weights")

        # Linearise L1 turnover: |w - w_prev| ≤ t, t ≥ 0
        t = cp.Variable(n, name="turnover_aux", nonneg=True)

        # Objective components
        return_term = mu @ w
        risk_term = cp.quad_form(w, Sigma)
        turnover_term = cp.sum(t)
        l2_term = cp.sum_squares(w)

        objective = cp.Maximize(
            return_term
            - C.risk_aversion * risk_term
            - C.turnover_penalty * turnover_term
            - C.l2_regularization * l2_term
        )

        # Constraints
        lower_bounds = np.array([C.get_lower_bound(a) for a in assets])
        upper_bounds = np.array([C.get_upper_bound(a) for a in assets])

        constraint_list = [
            w >= lower_bounds,
            w <= upper_bounds,
            t >= w - w_prev,
            t >= -(w - w_prev),
        ]

        if C.sum_to_one:
            constraint_list.append(cp.sum(w) == 1.0)

        problem = cp.Problem(objective, constraint_list)

        # ── Solve with fallbacks ──────────────────────────────────────
        solved = False
        solver_order = [self.solver] + [s for s in _FALLBACK_SOLVERS if s != self.solver]

        for solver_name in solver_order:
            try:
                problem.solve(solver=solver_name, verbose=self.verbose)
                if problem.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
                    if problem.status == cp.OPTIMAL_INACCURATE:
                        log.warning(
                            "Solver %s returned OPTIMAL_INACCURATE — results may "
                            "be slightly suboptimal.",
                            solver_name,
                        )
                    solved = True
                    break
                else:
                    log.debug(
                        "Solver %s: status = %s, trying next …",
                        solver_name,
                        problem.status,
                    )
            except Exception as exc:
                log.debug("Solver %s raised an exception: %s", solver_name, exc)

        if not solved or w.value is None:
            log.warning(
                "All solvers failed — returning equal-weight portfolio. "
                "Problem status: %s",
                problem.status,
            )
            return pd.Series(np.ones(n) / n, index=assets, name="weights")

        raw_weights = w.value

        # Post-processing: clip numerical noise and renormalise
        weights = np.clip(raw_weights, lower_bounds, upper_bounds)
        if C.sum_to_one and weights.sum() > 1e-6:
            weights /= weights.sum()

        result = pd.Series(weights, index=assets, name="weights")

        log.debug(
            "Optimal weights: %s",
            {a: f"{v:.3f}" for a, v in result.items()},
        )

        return result
