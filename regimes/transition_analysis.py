"""
regimes/transition_analysis.py
================================
Computes and interprets HMM transition matrix quantities.

Outputs
-------
* Transition probability matrix
* Stationary distribution (long-run regime frequencies)
* Expected regime duration
* Regime persistence probability
* Average number of regime changes per year
* Regime timeline (labelled time series)

Statistical notes
-----------------
Stationary distribution
    Solved as the left eigenvector of the transition matrix corresponding
    to eigenvalue 1:  π A = π,  Σ π_i = 1.
    Alternative: power iteration (A^∞).

Expected duration
    For a geometrically distributed sojourn time in state i:
    E[T_i] = 1 / (1 - A[i, i])

Persistence probability
    P(S_{t+1} = i | S_t = i) = A[i, i]  (self-transition probability).

Regime changes per year
    Annual_changes = (1 - Σ_i π_i * A[i,i]) * 252
    (Expected fraction of days with a state change × trading days/year)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from models.hmm_model import HMMResult
from utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class TransitionAnalysis:
    """
    Complete transition analysis for an HMM.

    Attributes
    ----------
    transition_matrix : pd.DataFrame
        A[i, j] = P(next state = j | current state = i).
    stationary_distribution : pd.Series
        Long-run fraction of time in each state.
    expected_durations : pd.Series
        Expected number of consecutive days in each state.
    persistence_probs : pd.Series
        Self-transition probability per state (= diagonal of A).
    annual_regime_changes : float
        Expected number of regime transitions per year.
    regime_timeline : pd.Series
        Day-by-day state sequence with date index.
    regime_spans : pd.DataFrame
        Start/end date and duration of each consecutive regime run.
    regime_labels : Dict[int, str]
        Semantic labels (set externally by classifier).
    """

    transition_matrix: pd.DataFrame
    stationary_distribution: pd.Series
    expected_durations: pd.Series
    persistence_probs: pd.Series
    annual_regime_changes: float
    regime_timeline: pd.Series
    regime_spans: pd.DataFrame
    regime_labels: Dict[int, str] = field(default_factory=dict)


class TransitionAnalyser:
    """
    Compute transition statistics from an HMM result.

    Parameters
    ----------
    annualization_factor : int
        Trading days per year (for annual_regime_changes calculation).
    """

    def __init__(self, annualization_factor: int = 252) -> None:
        self.annualization_factor = annualization_factor

    def analyse(
        self,
        hmm_result: HMMResult,
        regime_labels: Optional[Dict[int, str]] = None,
    ) -> TransitionAnalysis:
        """
        Run the full transition analysis.

        Parameters
        ----------
        hmm_result : HMMResult
        regime_labels : dict, optional
            Maps regime_id → semantic label.

        Returns
        -------
        TransitionAnalysis
        """
        labels = regime_labels or {
            k: f"State_{k}" for k in range(hmm_result.n_states)
        }
        state_names = [labels.get(k, f"State_{k}") for k in range(hmm_result.n_states)]

        A = hmm_result.transmat
        n = hmm_result.n_states

        # Transition matrix DataFrame
        tm_df = pd.DataFrame(A, index=state_names, columns=state_names)

        # Stationary distribution
        stationary = self._stationary_distribution(A)
        stationary_s = pd.Series(stationary, index=state_names, name="Stationary Prob.")

        # Expected duration: E[T_i] = 1 / (1 - A[i,i])
        persistence = np.diag(A)
        expected_dur = 1.0 / (1.0 - persistence + 1e-10)
        expected_dur_s = pd.Series(expected_dur, index=state_names, name="Exp. Duration (days)")
        persistence_s = pd.Series(persistence, index=state_names, name="Persistence Prob.")

        # Annual regime changes
        p_change = 1.0 - np.dot(stationary, persistence)
        annual_changes = float(p_change * self.annualization_factor)

        # Timeline and spans
        timeline = pd.Series(
            [labels.get(s, f"State_{s}") for s in hmm_result.state_sequence],
            index=hmm_result.index,
            name="regime",
        )
        spans = self._extract_spans(
            hmm_result.state_sequence,
            hmm_result.index,
            labels,
        )

        log.info("=== Transition Analysis ===")
        log.info("Stationary distribution:\n%s", stationary_s.to_string())
        log.info("Expected durations (days):\n%s", expected_dur_s.round(1).to_string())
        log.info(
            "Expected regime changes per year: %.1f", annual_changes
        )

        return TransitionAnalysis(
            transition_matrix=tm_df,
            stationary_distribution=stationary_s,
            expected_durations=expected_dur_s,
            persistence_probs=persistence_s,
            annual_regime_changes=annual_changes,
            regime_timeline=timeline,
            regime_spans=spans,
            regime_labels=labels,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _stationary_distribution(A: np.ndarray) -> np.ndarray:
        """
        Compute the stationary distribution π such that πA = π, Σπ_i = 1.

        Method: solve the linear system (A^T - I) π = 0 with constraint Σπ = 1.
        Robust to numerical issues via SVD.
        """
        n = A.shape[0]
        # Build system: (A.T - I) x = 0
        # Replace last equation with normalisation constraint
        M = A.T - np.eye(n)
        M[-1, :] = 1.0
        b = np.zeros(n)
        b[-1] = 1.0

        try:
            pi = np.linalg.solve(M, b)
        except np.linalg.LinAlgError:
            # Fallback: power iteration
            pi = np.ones(n) / n
            for _ in range(1000):
                pi = pi @ A
        
        # Clip numerical negatives and re-normalise
        pi = np.clip(pi, 0, None)
        pi /= pi.sum()
        return pi

    @staticmethod
    def _extract_spans(
        state_sequence: np.ndarray,
        index: pd.DatetimeIndex,
        labels: Dict[int, str],
    ) -> pd.DataFrame:
        """Extract start/end/duration of each consecutive regime run."""
        if len(state_sequence) == 0:
            return pd.DataFrame(columns=["start", "end", "regime", "duration_days"])

        spans = []
        current_state = state_sequence[0]
        start_idx = 0

        for i in range(1, len(state_sequence)):
            if state_sequence[i] != current_state:
                spans.append({
                    "start": index[start_idx],
                    "end": index[i - 1],
                    "regime": labels.get(current_state, f"State_{current_state}"),
                    "duration_days": i - start_idx,
                })
                current_state = state_sequence[i]
                start_idx = i

        # Last span
        spans.append({
            "start": index[start_idx],
            "end": index[-1],
            "regime": labels.get(current_state, f"State_{current_state}"),
            "duration_days": len(state_sequence) - start_idx,
        })

        return pd.DataFrame(spans)
