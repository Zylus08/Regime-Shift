"""
regimes/diagnostics.py
======================
Diagnostics for HMM regime outputs, focusing on posterior uncertainty.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from models.hmm_model import HMMResult
from utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class UncertaintyResult:
    """
    Container for regime uncertainty metrics.
    """
    entropy: pd.Series
    confidence: pd.Series
    avg_entropy: float
    avg_confidence: float
    confidence_hist: tuple[np.ndarray, np.ndarray]  # counts, bins


class RegimeUncertaintyAnalyzer:
    """
    Computes uncertainty metrics from HMM posterior probabilities.
    """

    def __init__(self, bins: int = 20) -> None:
        self.bins = bins

    def analyze(self, hmm_result: HMMResult) -> UncertaintyResult:
        """
        Analyze the posterior probabilities for uncertainty and confidence.

        Parameters
        ----------
        hmm_result : HMMResult
            The result object containing posterior_probs.

        Returns
        -------
        UncertaintyResult
        """
        probs = hmm_result.posterior_probs.values
        
        # Avoid log(0)
        safe_probs = np.clip(probs, 1e-15, 1.0)
        
        # Entropy: H = - sum(p * log(p))
        entropy_vals = -np.sum(safe_probs * np.log(safe_probs), axis=1)
        entropy = pd.Series(entropy_vals, index=hmm_result.index, name="entropy")
        
        # Confidence: max posterior probability
        confidence_vals = np.max(probs, axis=1)
        confidence = pd.Series(confidence_vals, index=hmm_result.index, name="confidence")
        
        avg_entropy = float(entropy.mean())
        avg_confidence = float(confidence.mean())
        
        counts, bins = np.histogram(confidence_vals, bins=self.bins, range=(0.0, 1.0))
        
        log.info(
            "Regime Uncertainty: Avg Entropy=%.3f | Avg Confidence=%.1f%%", 
            avg_entropy, avg_confidence * 100
        )
        
        return UncertaintyResult(
            entropy=entropy,
            confidence=confidence,
            avg_entropy=avg_entropy,
            avg_confidence=avg_confidence,
            confidence_hist=(counts, bins)
        )
