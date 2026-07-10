"""
models/hmm_model.py
===================
Gaussian Hidden Markov Model wrapper built on top of hmmlearn.

Design goals
------------
* Encapsulate all hmmlearn-specific API details behind a clean interface.
* Support multiple random restarts to mitigate EM local-optima sensitivity.
* Expose posterior state probabilities (not just hard assignments) to
  support probabilistic portfolio allocation (Phase 4 requirement).
* Provide serialisation/deserialisation via joblib for reproducible
  experiment persistence.
* Never modify model state after fit; all inference methods are read-only.

Statistical notes
-----------------
* Covariance type ``"full"`` is used by default because the feature set
  contains multiple correlated dimensions; restricting to diagonal covariance
  would ignore cross-feature dependencies that carry regime signal.
* EM convergence is declared when the log-likelihood change across iterations
  falls below ``tol``.  With ``n_restarts`` initialisations, we select the
  model with the highest converged log-likelihood.
* The fitted ``transmat_`` is the estimated transition probability matrix
  A[i, j] = P(S_t = j | S_{t-1} = i).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from hmmlearn import hmm

from utils.logger import get_logger
from utils.seed import make_rng

log = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Result container
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class HMMResult:
    """
    Immutable container for all HMM inference outputs.

    Attributes
    ----------
    state_sequence : np.ndarray
        Most-likely hidden state for each observation (Viterbi decoding).
        Shape: (T,).  Values in {0, 1, ..., n_states-1}.
    posterior_probs : pd.DataFrame
        Posterior probability P(S_t = k | observations).
        Shape: (T, n_states).  Columns: ['state_0', 'state_1', ...].
    log_likelihood : float
        Log-likelihood of the observations under the fitted model.
    transmat : np.ndarray
        Transition probability matrix.  Shape: (n_states, n_states).
    means : np.ndarray
        Gaussian emission means per state.  Shape: (n_states, n_features).
    covars : np.ndarray
        Gaussian emission covariance matrices per state.
        Shape: (n_states, n_features, n_features) for full covariance.
    startprob : np.ndarray
        Initial state probability vector.  Shape: (n_states,).
    n_states : int
        Number of hidden states.
    index : pd.DatetimeIndex
        Temporal index corresponding to the observations.
    """

    state_sequence: np.ndarray
    posterior_probs: pd.DataFrame
    log_likelihood: float
    transmat: np.ndarray
    means: np.ndarray
    covars: np.ndarray
    startprob: np.ndarray
    n_states: int
    index: pd.DatetimeIndex


# ─────────────────────────────────────────────────────────────────────────────
# HMM wrapper
# ─────────────────────────────────────────────────────────────────────────────

class GaussianHMMModel:
    """
    Gaussian HMM with multiple random restarts for robust EM convergence.

    Parameters
    ----------
    n_states : int
        Number of hidden states.
    covariance_type : str
        Covariance structure: ``"full"`` | ``"diag"`` | ``"tied"`` | ``"spherical"``.
    n_iter : int
        Maximum EM iterations.
    tol : float
        EM convergence tolerance.
    n_restarts : int
        Number of random initialisations; best by log-likelihood is kept.
    random_seed : int
        Base seed for reproducibility.  Each restart uses seed + restart_index.
    """

    def __init__(
        self,
        n_states: int = 3,
        covariance_type: str = "full",
        n_iter: int = 300,
        tol: float = 1e-4,
        n_restarts: int = 10,
        random_seed: int = 42,
    ) -> None:
        self.n_states = n_states
        self.covariance_type = covariance_type
        self.n_iter = n_iter
        self.tol = tol
        self.n_restarts = n_restarts
        self.random_seed = random_seed

        self._model: Optional[hmm.GaussianHMM] = None
        self._is_fitted: bool = False

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, features: pd.DataFrame) -> "GaussianHMMModel":
        """
        Fit the HMM using multiple random restarts.

        Parameters
        ----------
        features : pd.DataFrame
            Scaled feature matrix.  Shape: (T, n_features).
            Must be NaN-free.

        Returns
        -------
        self
        """
        X = features.values.astype(np.float64)
        self._validate_input(X)

        best_model: Optional[hmm.GaussianHMM] = None
        best_ll: float = -np.inf

        log.info(
            "Fitting GaussianHMM (n_states=%d, cov=%s, restarts=%d) …",
            self.n_states,
            self.covariance_type,
            self.n_restarts,
        )

        for restart in range(self.n_restarts):
            seed = self.random_seed + restart
            model = hmm.GaussianHMM(
                n_components=self.n_states,
                covariance_type=self.covariance_type,
                n_iter=self.n_iter,
                tol=self.tol,
                random_state=seed,
                verbose=False,
            )

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    model.fit(X)
                except Exception as exc:
                    log.debug(
                        "Restart %d failed: %s — skipping.", restart, exc
                    )
                    continue

            try:
                ll = model.score(X)
            except Exception:
                continue

            log.debug(
                "  Restart %d/%d: log-likelihood = %.4f%s",
                restart + 1,
                self.n_restarts,
                ll,
                " (new best)" if ll > best_ll else "",
            )

            if ll > best_ll:
                best_ll = ll
                best_model = model

        if best_model is None:
            raise RuntimeError(
                f"All {self.n_restarts} HMM fitting attempts failed. "
                "Check for degenerate input features or insufficient data."
            )

        self._model = best_model
        self._is_fitted = True

        log.info(
            "HMM fitted. Best log-likelihood = %.4f (n_states=%d).",
            best_ll,
            self.n_states,
        )
        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, features: pd.DataFrame) -> HMMResult:
        """
        Run Viterbi decoding and forward-backward for posterior probabilities.

        Parameters
        ----------
        features : pd.DataFrame
            Scaled feature matrix (train or test).

        Returns
        -------
        HMMResult
        """
        self._check_fitted()
        X = features.values.astype(np.float64)
        self._validate_input(X)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            state_sequence = self._model.predict(X)
            posterior_probs = self._model.predict_proba(X)
            log_likelihood = self._model.score(X)

        posterior_df = pd.DataFrame(
            posterior_probs,
            index=features.index,
            columns=[f"state_{k}" for k in range(self.n_states)],
        )

        return HMMResult(
            state_sequence=state_sequence,
            posterior_probs=posterior_df,
            log_likelihood=log_likelihood,
            transmat=self._model.transmat_.copy(),
            means=self._model.means_.copy(),
            covars=self._model.covars_.copy(),
            startprob=self._model.startprob_.copy(),
            n_states=self.n_states,
            index=features.index,
        )

    def score(self, features: pd.DataFrame) -> float:
        """Return log-likelihood of observations under the fitted model."""
        self._check_fitted()
        X = features.values.astype(np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return float(self._model.score(X))

    def n_parameters(self) -> int:
        """
        Count the number of free parameters in the fitted model.

        Used for AIC/BIC computation:
        - Transition matrix: n_states × (n_states - 1)
        - Initial probabilities: n_states - 1
        - Means: n_states × n_features
        - Full covariance: n_states × n_features × (n_features + 1) / 2
        """
        self._check_fitted()
        k = self.n_states
        d = self._model.means_.shape[1]

        trans_params = k * (k - 1)
        init_params = k - 1
        mean_params = k * d

        if self.covariance_type == "full":
            cov_params = k * d * (d + 1) // 2
        elif self.covariance_type == "diag":
            cov_params = k * d
        elif self.covariance_type == "tied":
            cov_params = d * (d + 1) // 2
        elif self.covariance_type == "spherical":
            cov_params = k
        else:
            cov_params = k * d * (d + 1) // 2

        return trans_params + init_params + mean_params + cov_params

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Path) -> None:
        """Serialise the fitted model to disk using joblib."""
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        log.info("HMM model saved to: %s", path)

    @classmethod
    def load(cls, path: Path) -> "GaussianHMMModel":
        """Deserialise a model from disk."""
        model = joblib.load(Path(path))
        if not isinstance(model, cls):
            raise TypeError(f"Loaded object is not a {cls.__name__}.")
        log.info("HMM model loaded from: %s", path)
        return model

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def transmat(self) -> np.ndarray:
        self._check_fitted()
        return self._model.transmat_.copy()

    @property
    def means(self) -> np.ndarray:
        self._check_fitted()
        return self._model.means_.copy()

    @property
    def covars(self) -> np.ndarray:
        self._check_fitted()
        return self._model.covars_.copy()

    @property
    def startprob(self) -> np.ndarray:
        self._check_fitted()
        return self._model.startprob_.copy()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError(
                "Model must be fitted before calling this method."
            )

    @staticmethod
    def _validate_input(X: np.ndarray) -> None:
        if np.any(np.isnan(X)):
            raise ValueError(
                "Feature matrix contains NaN values. "
                "Ensure the feature pipeline drops or imputes NaN before fitting."
            )
        if np.any(np.isinf(X)):
            raise ValueError("Feature matrix contains infinite values.")
        if X.ndim != 2:
            raise ValueError(
                f"Expected 2-D feature matrix; got shape {X.shape}."
            )
