"""
validation/walk_forward.py
==========================
Strict walk-forward cross-validation engine.

Protocol
--------
The walk-forward procedure ensures zero lookahead at every step:

    ┌─────────────────────────────────────┐
    │  FOLD k                             │
    │                                     │
    │  [──── TRAIN ────][─ TEST ─]        │
    │         ↓                           │
    │  1. Fit FeaturePipeline             │
    │  2. Fit GaussianHMM                 │
    │  3. Estimate RegimeStatistics       │
    │  4. Optimise Portfolio              │
    │  5. Evaluate on Test Window         │
    │         ↓                           │
    │  Roll forward by step_months        │
    └─────────────────────────────────────┘

Key invariants
--------------
* The feature pipeline scaler is ALWAYS fit only on the training window.
* The HMM is ALWAYS fit only on the training window.
* Regime statistics are estimated ONLY from training-window observations.
* Portfolio weights are applied ONLY to test-window returns.
* No object is reused across folds without re-fitting.

Rolling vs Expanding
--------------------
* Rolling (default): training window has constant length; older data is discarded.
* Expanding: training window grows with each fold; uses all available history.

Rolling is more appropriate when market regimes are not stationary and
older data may be misleading.  Expanding is appropriate when regime priors
benefit from longer history (more observations improve HMM convergence).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

from data.preprocessor import ProcessedData
from execution.rebalance import RebalanceEngine
from features.feature_pipeline import FeaturePipeline
from models.hmm_model import GaussianHMMModel, HMMResult
from portfolio.allocator import RegimeAllocator
from regimes.classifier import RegimeClassifier
from regimes.regime_statistics import RegimeStatisticsEstimator
from regimes.transition_analysis import TransitionAnalyser
from utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class FoldResult:
    """
    Result from a single walk-forward fold.

    Attributes
    ----------
    fold_id : int
    train_start, train_end : pd.Timestamp
    test_start, test_end : pd.Timestamp
    portfolio_returns : pd.Series
        Daily net-of-cost returns over the test window.
    weight_history : pd.DataFrame
        Daily portfolio weights over the test window.
    regime_timeline : pd.Series
        Daily regime label over the test window.
    posterior_probs : pd.DataFrame
        Posterior regime probabilities over the test window.
    n_rebalances : int
    total_turnover : float
    hmm_n_states : int
    """

    fold_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    portfolio_returns: pd.Series
    weight_history: pd.DataFrame
    regime_timeline: pd.Series
    posterior_probs: pd.DataFrame
    n_rebalances: int
    total_turnover: float
    hmm_n_states: int


@dataclass
class WalkForwardResult:
    """
    Aggregated results from all walk-forward folds.

    Attributes
    ----------
    portfolio_returns : pd.Series
        Concatenated out-of-sample returns (no overlap).
    weight_history : pd.DataFrame
        Concatenated weight history.
    regime_timeline : pd.Series
        Concatenated regime timeline.
    posterior_probs : pd.DataFrame
        Concatenated posterior probabilities.
    fold_results : List[FoldResult]
    """

    portfolio_returns: pd.Series
    weight_history: pd.DataFrame
    regime_timeline: pd.Series
    posterior_probs: pd.DataFrame
    fold_results: List[FoldResult] = field(default_factory=list)


class WalkForwardValidator:
    """
    Orchestrates the walk-forward cross-validation pipeline.

    Parameters
    ----------
    feature_pipeline : FeaturePipeline
        Template pipeline (unfitted); cloned for each fold.
    hmm_config : dict
        Kwargs for GaussianHMMModel (n_states, covariance_type, etc.).
    stats_estimator : RegimeStatisticsEstimator
    classifier : RegimeClassifier
    allocator : RegimeAllocator
    rebalance_engine : RebalanceEngine
        Template engine; reset for each fold.
    train_years : int
        Training window length in years.
    test_months : int
        Test window length in months.
    step_months : int
        Step size between folds in months.
    expanding : bool
        If True, use expanding training window.
    """

    def __init__(
        self,
        feature_pipeline: FeaturePipeline,
        hmm_config: Dict,
        stats_estimator: RegimeStatisticsEstimator,
        classifier: RegimeClassifier,
        allocator: RegimeAllocator,
        rebalance_engine: RebalanceEngine,
        train_years: int = 2,
        test_months: int = 6,
        step_months: int = 3,
        expanding: bool = False,
    ) -> None:
        self.feature_pipeline = feature_pipeline
        self.hmm_config = hmm_config
        self.stats_estimator = stats_estimator
        self.classifier = classifier
        self.allocator = allocator
        self.rebalance_engine = rebalance_engine
        self.train_years = train_years
        self.test_months = test_months
        self.step_months = step_months
        self.expanding = expanding

    def run(self, processed_data: ProcessedData) -> WalkForwardResult:
        """
        Execute the full walk-forward validation.

        Parameters
        ----------
        processed_data : ProcessedData

        Returns
        -------
        WalkForwardResult
        """
        fold_results: List[FoldResult] = []
        dates = processed_data.log_returns.index

        folds = list(self._generate_folds(dates))
        log.info(
            "Walk-forward validation: %d folds, %dy train / %dmo test / %dmo step",
            len(folds),
            self.train_years,
            self.test_months,
            self.step_months,
        )

        for fold_id, (train_start, train_end, test_start, test_end) in enumerate(folds):
            log.info(
                "=== Fold %d/%d: Train [%s -- %s], Test [%s -- %s] ===",
                fold_id + 1,
                len(folds),
                train_start.date(),
                train_end.date(),
                test_start.date(),
                test_end.date(),
            )

            try:
                fold_result = self._run_fold(
                    fold_id=fold_id,
                    train_start=train_start,
                    train_end=train_end,
                    test_start=test_start,
                    test_end=test_end,
                    processed_data=processed_data,
                )
                fold_results.append(fold_result)

            except Exception as exc:
                log.error(
                    "Fold %d failed: %s — skipping.", fold_id + 1, exc, exc_info=True
                )
                continue

        if not fold_results:
            raise RuntimeError("All walk-forward folds failed.")

        log.info(
            "Walk-forward complete: %d/%d folds successful.",
            len(fold_results),
            len(folds),
        )

        # Aggregate results
        return self._aggregate(fold_results)

    # ------------------------------------------------------------------
    # Single-fold execution
    # ------------------------------------------------------------------

    def _run_fold(
        self,
        fold_id: int,
        train_start: pd.Timestamp,
        train_end: pd.Timestamp,
        test_start: pd.Timestamp,
        test_end: pd.Timestamp,
        processed_data: ProcessedData,
    ) -> FoldResult:
        """Execute one fold of the walk-forward pipeline."""

        # ── Slice training data ────────────────────────────────────────
        train_lr = processed_data.log_returns.loc[train_start:train_end]
        train_sr = processed_data.simple_returns.loc[train_start:train_end]
        train_px = processed_data.prices.loc[train_start:train_end]

        # ── Slice test data ────────────────────────────────────────────
        test_lr = processed_data.log_returns.loc[test_start:test_end]
        test_sr = processed_data.simple_returns.loc[test_start:test_end]
        test_px = processed_data.prices.loc[test_start:test_end]

        if len(train_lr) < 60 or len(test_lr) < 5:
            raise ValueError(
                f"Insufficient data: train={len(train_lr)} obs, test={len(test_lr)} obs."
            )

        # ── Step 1: Fit feature pipeline on TRAIN only ─────────────────
        pipeline = self._clone_pipeline()
        train_features = pipeline.fit_transform(train_lr, train_px)

        # ── Step 2: Fit HMM on TRAIN features ─────────────────────────
        model = GaussianHMMModel(**self.hmm_config)
        model.fit(train_features)

        # ── Step 3: Estimate regime statistics from TRAIN ───────────────
        train_hmm_result = model.predict(train_features)
        regime_stats = self.stats_estimator.estimate(
            train_hmm_result, train_sr.reindex(train_features.index)
        )

        # Classify regimes
        classification = self.classifier.classify(regime_stats)
        regime_stats.regime_labels = classification.labels

        # ── Step 4: Transform TEST features using TRAIN scaler ──────────
        # Merge train + test for feature computation context
        # (features require a look-back window), but scaler is frozen
        full_lr = pd.concat([train_lr, test_lr])
        full_px = pd.concat([train_px, test_px])
        full_features = pipeline.transform(full_lr, full_px)
        test_features = full_features.loc[test_start:test_end]

        if test_features.empty:
            raise ValueError("Test feature matrix is empty after transformation.")

        # ── Step 5: Run HMM inference on TEST features ──────────────────
        test_hmm_result = model.predict(test_features)

        # ── Step 6: Simulate portfolio over TEST window ─────────────────
        self.rebalance_engine.reset()

        portfolio_returns, weight_history = self._simulate_portfolio(
            test_sr=test_sr.reindex(test_features.index),
            test_hmm_result=test_hmm_result,
            regime_stats=regime_stats,
        )

        regime_timeline = pd.Series(
            [classification.labels.get(s, f"State_{s}")
             for s in test_hmm_result.state_sequence],
            index=test_hmm_result.index,
            name="regime",
        )

        return FoldResult(
            fold_id=fold_id,
            train_start=train_start,
            train_end=train_end,
            test_start=test_start,
            test_end=test_end,
            portfolio_returns=portfolio_returns,
            weight_history=weight_history,
            regime_timeline=regime_timeline,
            posterior_probs=test_hmm_result.posterior_probs,
            n_rebalances=self.rebalance_engine.history.n_trades,
            total_turnover=sum(
                t.turnover for t in self.rebalance_engine.history.trades
            ),
            hmm_n_states=self.hmm_config.get("n_states", 3),
        )

    def _simulate_portfolio(
        self,
        test_sr: pd.DataFrame,
        test_hmm_result: HMMResult,
        regime_stats,
    ) -> Tuple[pd.Series, pd.DataFrame]:
        """
        Simulate daily portfolio returns over the test window.

        On each day:
        1. Determine if rebalancing is triggered.
        2. If so, compute new target weights and execute the trade.
        3. Apply portfolio weights to that day's returns.
        4. Subtract any transaction costs.
        """
        portfolio_rets: Dict[pd.Timestamp, float] = {}
        weight_rows: Dict[pd.Timestamp, pd.Series] = {}

        current_weights: Optional[pd.Series] = None
        current_regime: Optional[int] = None

        for i, date in enumerate(test_sr.index):
            if date not in test_hmm_result.index:
                continue

            regime_id = int(test_hmm_result.state_sequence[
                test_hmm_result.index.get_loc(date)
            ])

            # Compute target weights
            target_weights = self.allocator.allocate(
                stats_result=regime_stats,
                hmm_result=test_hmm_result,
                observation_date=date,
                prev_weights=current_weights,
            )

            # Check rebalance trigger
            should_reb, trigger = self.rebalance_engine.should_rebalance(
                date=date,
                target_weights=target_weights,
                current_regime=regime_id,
            )

            cost_fraction = 0.0
            if should_reb:
                cost_fraction = self.rebalance_engine.execute(
                    date=date,
                    target_weights=target_weights,
                    current_regime=regime_id,
                    trigger=trigger,
                )
                current_weights = target_weights.copy()
                current_regime = regime_id
            elif current_weights is None:
                # Initialise without a trade record
                current_weights = target_weights.copy()
                current_regime = regime_id

            # Compute portfolio return for this day
            day_returns = test_sr.loc[date]
            port_ret = float((current_weights * day_returns).sum()) - cost_fraction

            portfolio_rets[date] = port_ret
            weight_rows[date] = current_weights.copy()

        portfolio_returns = pd.Series(portfolio_rets, name="strategy")
        weight_history = pd.DataFrame.from_dict(weight_rows, orient="index")
        weight_history.index.name = "date"

        return portfolio_returns, weight_history

    # ------------------------------------------------------------------
    # Fold generation
    # ------------------------------------------------------------------

    def _generate_folds(
        self,
        dates: pd.DatetimeIndex,
    ) -> Iterator[Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
        """Generate (train_start, train_end, test_start, test_end) tuples."""
        data_start = dates[0]
        data_end = dates[-1]
        train_delta = relativedelta(years=self.train_years)
        test_delta = relativedelta(months=self.test_months)
        step_delta = relativedelta(months=self.step_months)

        # First train window ends at data_start + train_years
        current_train_end = data_start + train_delta

        while True:
            test_start = current_train_end + relativedelta(days=1)
            test_end = test_start + test_delta - relativedelta(days=1)

            if test_end > data_end:
                break

            # Find actual data dates closest to boundaries
            train_start_actual = data_start if self.expanding else max(
                data_start,
                current_train_end - train_delta,
            )
            train_end_actual = dates[dates <= current_train_end][-1]
            test_start_actual = dates[dates >= test_start][0]
            test_end_actual = dates[dates <= test_end][-1]

            yield (
                train_start_actual,
                train_end_actual,
                test_start_actual,
                test_end_actual,
            )

            current_train_end += step_delta

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------

    def _aggregate(self, fold_results: List[FoldResult]) -> WalkForwardResult:
        """Concatenate fold results, removing any date overlaps."""
        seen_dates: set = set()
        ret_parts, wt_parts, rt_parts, pp_parts = [], [], [], []

        for fold in fold_results:
            new_dates = [d for d in fold.portfolio_returns.index if d not in seen_dates]
            seen_dates.update(new_dates)

            ret_parts.append(fold.portfolio_returns.loc[new_dates])
            wt_parts.append(fold.weight_history.loc[
                [d for d in new_dates if d in fold.weight_history.index]
            ])
            rt_parts.append(fold.regime_timeline.loc[
                [d for d in new_dates if d in fold.regime_timeline.index]
            ])
            pp_parts.append(fold.posterior_probs.loc[
                [d for d in new_dates if d in fold.posterior_probs.index]
            ])

        return WalkForwardResult(
            portfolio_returns=pd.concat(ret_parts).sort_index(),
            weight_history=pd.concat(wt_parts).sort_index(),
            regime_timeline=pd.concat(rt_parts).sort_index(),
            posterior_probs=pd.concat(pp_parts).sort_index(),
            fold_results=fold_results,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _clone_pipeline(self) -> FeaturePipeline:
        """Return a fresh, unfitted pipeline for the current fold."""
        _SCALER_NAME_MAP = {
            "StandardScaler": "standard",
            "RobustScaler": "robust",
            "MinMaxScaler": "minmax",
        }
        scaler_cls_name = type(self.feature_pipeline._scaler).__name__
        scaler_name = _SCALER_NAME_MAP.get(scaler_cls_name, "standard")
        return FeaturePipeline(
            builder=self.feature_pipeline.builder,
            scaler_name=scaler_name,
            drop_na=self.feature_pipeline.drop_na,
        )

