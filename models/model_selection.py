"""
models/model_selection.py
==========================
Statistical model selection for Hidden Markov Models.

Philosophy
----------
The number of hidden states is a structural model parameter that must be
selected using **statistical evidence**, not backtested performance.
Choosing n_states to maximise returns would constitute a form of
look-ahead bias at the modelling level.

Information criteria
--------------------
Both AIC and BIC penalise model complexity to guard against overfitting:

    AIC = 2k - 2 * ln(L)
    BIC = k * ln(n) - 2 * ln(L)

where:
    k = number of free parameters
    n = number of observations
    L = maximised likelihood

BIC has a stronger penalty for large models and is generally preferred for
model selection in regime-detection applications (the regime interpretation
deteriorates as states multiply).

The ``selection_criterion`` configuration key determines which criterion to
use for the final recommendation.

Implementation notes
--------------------
* Each candidate model is fitted with the same ``n_restarts`` as the main HMM
  to ensure the comparison is fair.
* Results are logged and returned as a structured DataFrame for inclusion in
  the research report.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from models.hmm_model import GaussianHMMModel
from utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class ModelSelectionResult:
    """
    Container for model selection outputs.

    Attributes
    ----------
    summary : pd.DataFrame
        Table with columns: n_states, log_likelihood, n_params, aic, bic.
    recommended_n_states : int
        The statistically preferred number of states.
    criterion : str
        Which information criterion was used (``"aic"`` or ``"bic"``).
    best_model : GaussianHMMModel
        The fitted model corresponding to the recommended number of states.
    """

    summary: pd.DataFrame
    recommended_n_states: int
    criterion: str
    best_model: GaussianHMMModel


class HMMModelSelector:
    """
    Fit HMMs for a range of state counts and select the best via AIC/BIC.

    Parameters
    ----------
    n_states_grid : List[int]
        Candidate numbers of hidden states to evaluate.
    covariance_type : str
        Passed to all candidate models.
    n_iter : int
        EM max iterations.
    tol : float
        EM convergence tolerance.
    n_restarts : int
        Random restarts per candidate.
    random_seed : int
        Base random seed.
    criterion : str
        Selection criterion: ``"aic"`` | ``"bic"`` | ``"ll"``.
        ``"bic"`` is recommended; ``"ll"`` is provided for diagnostic purposes only.
    """

    def __init__(
        self,
        n_states_grid: List[int],
        covariance_type: str = "full",
        n_iter: int = 300,
        tol: float = 1e-4,
        n_restarts: int = 10,
        random_seed: int = 42,
        criterion: str = "bic",
    ) -> None:
        if not n_states_grid or len(n_states_grid) < 2:
            raise ValueError("n_states_grid must contain at least 2 candidates.")
        if criterion not in {"aic", "bic", "ll"}:
            raise ValueError(
                f"Unknown criterion '{criterion}'. Use 'aic', 'bic', or 'll'."
            )

        self.n_states_grid = sorted(n_states_grid)
        self.covariance_type = covariance_type
        self.n_iter = n_iter
        self.tol = tol
        self.n_restarts = n_restarts
        self.random_seed = random_seed
        self.criterion = criterion

    def select(self, features: pd.DataFrame) -> ModelSelectionResult:
        """
        Evaluate all candidate models and return the selection result.

        Parameters
        ----------
        features : pd.DataFrame
            Scaled, NaN-free feature matrix.

        Returns
        -------
        ModelSelectionResult
        """
        n_obs = len(features)
        records = []
        fitted_models: dict[int, GaussianHMMModel] = {}

        log.info(
            "=== HMM Model Selection (%s criterion) ===",
            self.criterion.upper(),
        )
        log.info("Evaluating %d candidate models …", len(self.n_states_grid))

        for n_states in self.n_states_grid:
            log.info("  Fitting n_states = %d …", n_states)

            model = GaussianHMMModel(
                n_states=n_states,
                covariance_type=self.covariance_type,
                n_iter=self.n_iter,
                tol=self.tol,
                n_restarts=self.n_restarts,
                random_seed=self.random_seed,
            )

            try:
                model.fit(features)
            except RuntimeError as exc:
                log.warning("  n_states=%d: fitting failed — %s", n_states, exc)
                records.append({
                    "n_states": n_states,
                    "log_likelihood": np.nan,
                    "n_params": np.nan,
                    "aic": np.nan,
                    "bic": np.nan,
                })
                continue

            ll = model.score(features)
            k = model.n_parameters()
            aic = self._aic(ll, k)
            bic = self._bic(ll, k, n_obs)

            log.info(
                "  n_states=%d: LL=%.2f, k=%d, AIC=%.2f, BIC=%.2f",
                n_states,
                ll,
                k,
                aic,
                bic,
            )

            records.append({
                "n_states": n_states,
                "log_likelihood": ll,
                "n_params": k,
                "aic": aic,
                "bic": bic,
            })
            fitted_models[n_states] = model

        if not records:
            raise RuntimeError("All candidate HMM fits failed.")

        summary = pd.DataFrame(records).set_index("n_states")

        # Select the best model
        valid = summary.dropna(subset=[self.criterion if self.criterion != "ll"
                                        else "log_likelihood"])

        if self.criterion == "ll":
            best_idx = valid["log_likelihood"].idxmax()
            note = "Selecting maximum log-likelihood (diagnostic only — may overfit)."
        else:
            # Lower AIC/BIC is better
            col = self.criterion
            best_idx = valid[col].idxmin()
            note = f"Selecting minimum {self.criterion.upper()}."

        recommended_n_states = int(best_idx)
        log.info(
            "=== Model Selection Result: n_states = %d (%s) ===",
            recommended_n_states,
            note,
        )

        self._log_comparison_table(summary)

        return ModelSelectionResult(
            summary=summary.reset_index(),
            recommended_n_states=recommended_n_states,
            criterion=self.criterion,
            best_model=fitted_models[recommended_n_states],
        )

    # ------------------------------------------------------------------
    # Information criteria
    # ------------------------------------------------------------------

    @staticmethod
    def _aic(log_likelihood: float, n_params: int) -> float:
        """Akaike Information Criterion (lower is better)."""
        return 2.0 * n_params - 2.0 * log_likelihood

    @staticmethod
    def _bic(log_likelihood: float, n_params: int, n_obs: int) -> float:
        """Bayesian Information Criterion (lower is better)."""
        return n_params * np.log(n_obs) - 2.0 * log_likelihood

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log_comparison_table(self, summary: pd.DataFrame) -> None:
        """Log a formatted comparison table."""
        log.info("\n" + "=" * 60)
        log.info("  HMM Model Comparison")
        log.info("=" * 60)
        log.info(
            f"  {'States':>6} {'LL':>12} {'Params':>8} {'AIC':>12} {'BIC':>12}"
        )
        log.info("-" * 60)
        for idx, row in summary.iterrows():
            log.info(
                f"  {idx:>6} {row['log_likelihood']:>12.2f} "
                f"{row.get('n_params', 0):>8.0f} "
                f"{row['aic']:>12.2f} {row['bic']:>12.2f}"
            )
        log.info("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# Stability Analysis
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class StabilityResult:
    n_states: int
    log_likelihoods: List[float]
    converged: List[bool]
    mean_ll: float
    std_ll: float
    failure_rate: float
    is_stable: bool


class HMMStabilityAnalyzer:
    """
    Evaluates the initialization sensitivity of an HMM.
    Runs the model over multiple random seeds and collects the distribution
    of final log-likelihoods.
    """

    def __init__(
        self,
        n_states: int,
        covariance_type: str = "full",
        n_iter: int = 300,
        tol: float = 1e-4,
        n_runs: int = 20,
        random_seed: int = 42,
    ) -> None:
        self.n_states = n_states
        self.covariance_type = covariance_type
        self.n_iter = n_iter
        self.tol = tol
        self.n_runs = n_runs
        self.random_seed = random_seed

    def analyze(self, features: pd.DataFrame) -> StabilityResult:
        X = features.values.astype(np.float64)
        log_likelihoods = []
        converged = []
        
        log.info(
            "=== Stability Analysis (n_states=%d, runs=%d) ===", 
            self.n_states, self.n_runs
        )
        
        # We use hmmlearn directly here to bypass GaussianHMMModel's internal restart logic,
        # so we can track exactly one initialization per run and see its outcome.
        from hmmlearn import hmm
        import warnings
        
        for run in range(self.n_runs):
            seed = self.random_seed + run * 100
            model = hmm.GaussianHMM(
                n_components=self.n_states,
                covariance_type=self.covariance_type,
                n_iter=self.n_iter,
                tol=self.tol,
                random_state=seed,
                init_params="stmc",
                params="stmc",
                verbose=False
            )
            
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    model.fit(X)
                    # Check if monitor says it converged
                    is_conv = model.monitor_.converged
                    ll = model.score(X)
                    log_likelihoods.append(ll)
                    converged.append(is_conv)
                except Exception as exc:
                    log_likelihoods.append(np.nan)
                    converged.append(False)
                    
        valid_lls = [ll for ll in log_likelihoods if not np.isnan(ll)]
        
        mean_ll = float(np.mean(valid_lls)) if valid_lls else np.nan
        std_ll = float(np.std(valid_lls)) if valid_lls else np.nan
        failure_rate = (self.n_runs - len(valid_lls)) / self.n_runs
        
        # A model is considered stable if the std dev of LLs is small relative to the mean,
        # or if the absolute std dev is relatively small (e.g., < 1% of mean LL magnitude).
        # We also require a low failure rate.
        is_stable = False
        if valid_lls and failure_rate < 0.5:
            cv = abs(std_ll / mean_ll) if mean_ll != 0 else np.inf
            if cv < 0.05: # Less than 5% coefficient of variation
                is_stable = True
                
        log.info("  Mean LL: %.2f | Std LL: %.2f | Failure Rate: %.1f%%", mean_ll, std_ll, failure_rate * 100)
        log.info("  Stability Assessment: %s", "STABLE" if is_stable else "SENSITIVE")
                
        return StabilityResult(
            n_states=self.n_states,
            log_likelihoods=log_likelihoods,
            converged=converged,
            mean_ll=mean_ll,
            std_ll=std_ll,
            failure_rate=failure_rate,
            is_stable=is_stable
        )
