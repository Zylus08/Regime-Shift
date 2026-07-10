"""
features/feature_pipeline.py
=============================
Wraps feature computation and normalisation into a single, sklearn-compatible
pipeline that can be fit on a training window and applied to an out-of-sample
test window without data leakage.

Design
------
The pipeline has two stages:

1. **Feature Builder** (``MarketFeatureBuilder``) — stateless; computes raw
   features using only lagged information.
2. **Scaler** (``StandardScaler`` by default) — stateful; fit exclusively on
   training data and used to transform both train and test features.

This is analogous to a scikit-learn Pipeline but purpose-built for time-series
data where the split must respect temporal ordering.

Leakage Prevention Checklist
-----------------------------
[✓] Scaler is fit only on training observations.
[✓] Features are computed with .shift(1) — see market_features.py.
[✓] No future observations enter any computation before calling .fit().
[✓] Pipeline state is frozen after .fit() and cannot be updated by .transform().
"""

from __future__ import annotations

from typing import Optional

import numpy as np

_SCALER_NAME_MAP = {
    "StandardScaler": "standard",
    "RobustScaler": "robust",
    "MinMaxScaler": "minmax",
}
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from features.market_features import MarketFeatureBuilder
from utils.logger import get_logger

log = get_logger(__name__)

_SCALER_MAP = {
    "standard": StandardScaler,
    "robust": RobustScaler,
    "minmax": MinMaxScaler,
}


class FeaturePipeline:
    """
    Stateful feature pipeline: build features → scale → return clean matrix.

    Parameters
    ----------
    builder : MarketFeatureBuilder
        Configured feature builder instance.
    scaler_name : str
        One of ``"standard"``, ``"robust"``, or ``"minmax"``.
    drop_na : bool
        Whether to drop rows with any remaining NaN after feature computation.

    Attributes
    ----------
    is_fitted : bool
        True after ``.fit()`` has been called.
    feature_names : list[str]
        Names of features in the order they appear in the output matrix.
    """

    def __init__(
        self,
        builder: MarketFeatureBuilder,
        scaler_name: str = "standard",
        drop_na: bool = True,
    ) -> None:
        self.builder = builder
        self.drop_na = drop_na
        self.is_fitted: bool = False
        self.feature_names: list[str] = []

        if scaler_name not in _SCALER_MAP:
            raise ValueError(
                f"Unknown scaler '{scaler_name}'. "
                f"Choose from: {list(_SCALER_MAP)}"
            )
        self._scaler = _SCALER_MAP[scaler_name]()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fit(
        self,
        log_returns: pd.DataFrame,
        prices: pd.DataFrame,
    ) -> "FeaturePipeline":
        """
        Build features from training data and fit the scaler.

        Parameters
        ----------
        log_returns : pd.DataFrame
            Training log returns.
        prices : pd.DataFrame
            Training prices (same or slightly longer index than log_returns).

        Returns
        -------
        self
        """
        raw_features = self.builder.build(log_returns, prices)

        if self.drop_na:
            raw_features = raw_features.dropna()

        if raw_features.empty:
            raise ValueError(
                "Feature matrix is empty after dropping NaN. "
                "Extend the training window."
            )

        self._scaler.fit(raw_features.values)
        self.feature_names = list(raw_features.columns)
        self._train_index = raw_features.index
        self.is_fitted = True

        log.info(
            "FeaturePipeline fitted on %d observations, %d features.",
            len(raw_features),
            len(self.feature_names),
        )
        return self

    def transform(
        self,
        log_returns: pd.DataFrame,
        prices: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Build features and apply the fitted scaler.

        Parameters
        ----------
        log_returns : pd.DataFrame
        prices : pd.DataFrame

        Returns
        -------
        pd.DataFrame
            Scaled feature matrix (no NaN rows).

        Raises
        ------
        RuntimeError
            If called before ``.fit()``.
        """
        if not self.is_fitted:
            raise RuntimeError(
                "FeaturePipeline must be fitted before calling transform."
            )

        raw_features = self.builder.build(log_returns, prices)

        if self.drop_na:
            raw_features = raw_features.dropna()

        if raw_features.empty:
            log.warning("Transform produced an empty feature matrix.")
            return pd.DataFrame(columns=self.feature_names)

        # Ensure column order matches fit-time order
        raw_features = raw_features.reindex(columns=self.feature_names)

        scaled = self._scaler.transform(raw_features.values)
        result = pd.DataFrame(
            scaled,
            index=raw_features.index,
            columns=self.feature_names,
        )

        log.debug(
            "Transformed %d observations with %d features.",
            len(result),
            len(self.feature_names),
        )
        return result

    def fit_transform(
        self,
        log_returns: pd.DataFrame,
        prices: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Fit and immediately transform (convenience method for full-sample use).

        Parameters
        ----------
        log_returns : pd.DataFrame
        prices : pd.DataFrame

        Returns
        -------
        pd.DataFrame
        """
        self.fit(log_returns, prices)
        return self.transform(log_returns, prices)

    def clone(self) -> "FeaturePipeline":
        """
        Return an unfitted copy of this pipeline with the same configuration.

        Used during walk-forward validation to create fresh pipelines for
        each training fold without sharing any scaler state.
        """
        scaler_name = _SCALER_NAME_MAP.get(
            type(self._scaler).__name__, "standard"
        )
        new = FeaturePipeline(
            builder=self.builder,
            scaler_name=scaler_name,
            drop_na=self.drop_na,
        )
        return new
