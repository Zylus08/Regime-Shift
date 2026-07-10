"""
metrics/performance.py
=======================
Comprehensive portfolio performance metrics suite.

All metrics follow standard institutional conventions:

Return metrics
--------------
* Total Return         : (1 + r_1)(1 + r_2)…(1 + r_T) - 1
* CAGR                 : (1 + TotalReturn)^(252/T) - 1
* Annual Volatility    : std(daily_returns) * sqrt(252)

Risk-adjusted metrics
---------------------
* Sharpe Ratio         : (CAGR - rf) / Annual_Vol   [rf default = 0]
* Sortino Ratio        : (CAGR - rf) / Downside_Std * sqrt(252)
* Calmar Ratio         : CAGR / |Max_Drawdown|

Drawdown metrics
----------------
* Maximum Drawdown     : max peak-to-trough decline
* Ulcer Index          : sqrt(mean(DD_i^2))  — penalises prolonged drawdowns
* Recovery Factor      : TotalReturn / |Max_Drawdown|

Tail statistics
---------------
* Skewness             : third standardised moment of daily returns
* Kurtosis             : fourth standardised moment (excess)

Execution metrics
-----------------
* Turnover             : mean daily absolute weight change × 252
* Avg Rebalances       : mean rebalances per year

Rolling metrics
---------------
* Rolling Sharpe       : 63-day rolling Sharpe ratio
* Rolling Volatility   : 21-day rolling annualised volatility
* Rolling Drawdown     : running peak-to-trough decline series

References
----------
* Sharpe, W.F. (1994). The Sharpe Ratio. JPM.
* Sortino, F., & Van der Meer, R. (1991). Downside Risk. JPM.
* Martin, P. (1987). The Ulcer Index.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from utils.logger import get_logger

log = get_logger(__name__)

_ANN = 252       # trading days per year
_RF_DAILY = 0.0  # daily risk-free rate (0 = excess return = raw return)


@dataclass
class PerformanceMetrics:
    """
    Container for all performance statistics.

    All return figures are annualised unless stated otherwise.
    """

    # Return metrics
    total_return: float
    cagr: float
    annual_volatility: float

    # Risk-adjusted
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float

    # Drawdown
    max_drawdown: float
    ulcer_index: float
    recovery_factor: float
    avg_drawdown: float

    # Tail
    skewness: float
    kurtosis: float
    cvar: float
    tail_ratio: float
    omega_ratio: float

    # Execution
    avg_daily_turnover: Optional[float] = None
    avg_rebalances_per_year: Optional[float] = None
    annual_turnover: Optional[float] = None

    # Meta
    n_days: int = 0
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    name: str = "Portfolio"

    def to_dict(self) -> Dict[str, float]:
        """Flat dictionary representation for tabulation."""
        return {
            "Total Return (%)": round(self.total_return * 100, 2),
            "CAGR (%)": round(self.cagr * 100, 2),
            "Annual Vol (%)": round(self.annual_volatility * 100, 2),
            "Sharpe Ratio": round(self.sharpe_ratio, 3),
            "Sortino Ratio": round(self.sortino_ratio, 3),
            "Calmar Ratio": round(self.calmar_ratio, 3),
            "Max Drawdown (%)": round(self.max_drawdown * 100, 2),
            "Ulcer Index (%)": round(self.ulcer_index * 100, 3),
            "Recovery Factor": round(self.recovery_factor, 3),
            "Avg Drawdown (%)": round(self.avg_drawdown * 100, 2),
            "Skewness": round(self.skewness, 4),
            "Kurtosis": round(self.kurtosis, 4),
            "CVaR (95%)": round(self.cvar * 100, 2),
            "Tail Ratio": round(self.tail_ratio, 3),
            "Omega Ratio": round(self.omega_ratio, 3),
        }
        if self.annual_turnover is not None:
            res["Annual Turnover (%)"] = round(self.annual_turnover * 100, 2)
        return res

    def to_series(self) -> pd.Series:
        return pd.Series(self.to_dict(), name=self.name)


class PerformanceAnalyser:
    """
    Compute performance metrics for a returns series.

    Parameters
    ----------
    risk_free_rate : float
        Annual risk-free rate for Sharpe/Sortino calculation.
    annualization_factor : int
        Trading days per year.
    rolling_sharpe_window : int
        Window for rolling Sharpe computation.
    rolling_vol_window : int
        Window for rolling volatility computation.
    """

    def __init__(
        self,
        risk_free_rate: float = 0.0,
        annualization_factor: int = _ANN,
        rolling_sharpe_window: int = 63,
        rolling_vol_window: int = 21,
    ) -> None:
        self.risk_free_rate = risk_free_rate
        self.ann = annualization_factor
        self.rf_daily = (1 + risk_free_rate) ** (1 / self.ann) - 1
        self.rolling_sharpe_window = rolling_sharpe_window
        self.rolling_vol_window = rolling_vol_window

    def analyse(
        self,
        returns: pd.Series,
        name: str = "Portfolio",
        turnover_series: Optional[pd.Series] = None,
    ) -> PerformanceMetrics:
        """
        Compute all performance metrics for a daily returns series.

        Parameters
        ----------
        returns : pd.Series
            Daily simple returns (not log returns).
        name : str
            Label for this series.
        turnover_series : pd.Series, optional
            Daily turnover values for execution metrics.

        Returns
        -------
        PerformanceMetrics
        """
        r = returns.dropna()
        if len(r) < 5:
            log.warning("Insufficient data for %s: only %d observations.", name, len(r))

        n = len(r)
        total_ret = float((1 + r).prod() - 1)
        cagr = float((1 + total_ret) ** (self.ann / max(n, 1)) - 1)
        ann_vol = float(r.std() * np.sqrt(self.ann))

        # Risk-adjusted
        sharpe = (cagr - self.risk_free_rate) / (ann_vol + 1e-10)
        sortino = self._sortino(r, cagr)
        max_dd = self._max_drawdown(r)
        calmar = cagr / (abs(max_dd) + 1e-10)

        # Drawdown series
        dd_series = self._drawdown_series(r)
        ulcer = self._ulcer_index(dd_series)
        avg_dd = float(dd_series.mean())
        recovery = total_ret / (abs(max_dd) + 1e-10)

        # Tail
        skew = float(scipy_stats.skew(r.values))
        kurt = float(scipy_stats.kurtosis(r.values, fisher=True))
        cvar = self._cvar(r)
        tail_ratio = self._tail_ratio(r)
        omega = self._omega_ratio(r)

        # Execution
        avg_turnover = None
        avg_rebalances = None
        ann_turnover = None
        if turnover_series is not None and len(turnover_series) > 0:
            avg_turnover = float(turnover_series.mean())
            ann_turnover = float(avg_turnover * self.ann)
            avg_rebalances = float((turnover_series > 0).sum() / max(n / self.ann, 1))

        return PerformanceMetrics(
            total_return=total_ret,
            cagr=cagr,
            annual_volatility=ann_vol,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            calmar_ratio=calmar,
            max_drawdown=max_dd,
            ulcer_index=ulcer,
            recovery_factor=recovery,
            avg_drawdown=avg_dd,
            skewness=skew,
            kurtosis=kurt,
            cvar=cvar,
            tail_ratio=tail_ratio,
            omega_ratio=omega,
            avg_daily_turnover=avg_turnover,
            avg_rebalances_per_year=avg_rebalances,
            annual_turnover=ann_turnover,
            n_days=n,
            start_date=str(r.index[0].date()) if len(r) > 0 else None,
            end_date=str(r.index[-1].date()) if len(r) > 0 else None,
            name=name,
        )

    def compare(
        self,
        returns_dict: Dict[str, pd.Series],
    ) -> pd.DataFrame:
        """
        Analyse multiple strategies and return a comparison table.

        Parameters
        ----------
        returns_dict : Dict[str, pd.Series]
            Mapping of strategy name → daily returns.

        Returns
        -------
        pd.DataFrame
            Comparison table with strategies as columns.
        """
        metrics_list = []
        for name, ret in returns_dict.items():
            metrics = self.analyse(ret, name=name)
            metrics_list.append(metrics.to_series())

        return pd.concat(metrics_list, axis=1)

    # ------------------------------------------------------------------
    # Rolling analytics
    # ------------------------------------------------------------------

    def rolling_sharpe(self, returns: pd.Series) -> pd.Series:
        """Rolling annualised Sharpe ratio."""
        w = self.rolling_sharpe_window
        mu = returns.rolling(w).mean()
        sigma = returns.rolling(w).std()
        return (mu / (sigma + 1e-10) * np.sqrt(self.ann)).rename("rolling_sharpe")

    def rolling_volatility(self, returns: pd.Series) -> pd.Series:
        """Rolling annualised volatility."""
        w = self.rolling_vol_window
        return (
            returns.rolling(w).std() * np.sqrt(self.ann)
        ).rename("rolling_vol")

    def rolling_drawdown(self, returns: pd.Series) -> pd.Series:
        """Running peak-to-trough drawdown series."""
        return self._drawdown_series(returns).rename("rolling_drawdown")

    def equity_curve(self, returns: pd.Series, initial: float = 1.0) -> pd.Series:
        """Cumulative wealth index starting at ``initial``."""
        return (initial * (1 + returns).cumprod()).rename("equity_curve")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _cvar(self, returns: pd.Series, alpha: float = 0.05) -> float:
        """Conditional Value at Risk (Expected Shortfall) at alpha."""
        if len(returns) == 0:
            return 0.0
        var = np.percentile(returns, alpha * 100)
        cvar = returns[returns <= var].mean()
        return float(cvar) if not np.isnan(cvar) else 0.0

    def _tail_ratio(self, returns: pd.Series) -> float:
        """Ratio of right tail (95th percentile) to left tail (5th percentile)."""
        if len(returns) == 0:
            return 0.0
        p95 = np.percentile(returns, 95)
        p5 = np.percentile(returns, 5)
        return float(abs(p95 / p5)) if p5 != 0 else 0.0

    def _omega_ratio(self, returns: pd.Series, threshold: float = 0.0) -> float:
        """Ratio of probability weighted gains vs losses relative to threshold."""
        if len(returns) == 0:
            return 0.0
        diff = returns - threshold
        gains = diff[diff > 0].sum()
        losses = abs(diff[diff < 0].sum())
        return float(gains / losses) if losses != 0 else float(np.inf)

    def _sortino(self, returns: pd.Series, cagr: float) -> float:
        """Annualised Sortino ratio using downside deviation."""
        excess = returns - self.rf_daily
        downside = excess[excess < 0]
        if len(downside) < 2:
            return np.nan
        downside_std = float(downside.std() * np.sqrt(self.ann))
        return (cagr - self.risk_free_rate) / (downside_std + 1e-10)

    @staticmethod
    def _max_drawdown(returns: pd.Series) -> float:
        """Maximum peak-to-trough decline."""
        cum = (1 + returns).cumprod()
        peak = cum.cummax()
        dd = (cum - peak) / (peak + 1e-10)
        return float(dd.min())

    @staticmethod
    def _drawdown_series(returns: pd.Series) -> pd.Series:
        """Running drawdown series (values ≤ 0)."""
        cum = (1 + returns).cumprod()
        peak = cum.cummax()
        return (cum - peak) / (peak + 1e-10)

    @staticmethod
    def _ulcer_index(drawdown_series: pd.Series) -> float:
        """Ulcer Index: sqrt(mean(DD^2))."""
        return float(np.sqrt((drawdown_series ** 2).mean()))


def compute_benchmarks(
    processed_data,
    analyser: PerformanceAnalyser,
    enable_equal_weight: bool = True,
    enable_sixty_forty: bool = True,
    enable_buy_hold: bool = True,
    enable_risk_parity: bool = True,
) -> Dict[str, pd.Series]:
    """
    Compute benchmark returns using the same underlying asset data.

    Parameters
    ----------
    processed_data : ProcessedData
    analyser : PerformanceAnalyser

    Returns
    -------
    Dict[str, pd.Series]
        Benchmark name → daily returns.
    """
    sr = processed_data.simple_returns
    assets = processed_data.assets
    benchmarks: Dict[str, pd.Series] = {}

    if enable_equal_weight:
        ew_weights = np.ones(len(assets)) / len(assets)
        benchmarks["Equal Weight"] = sr @ ew_weights

    if enable_sixty_forty and len(assets) >= 2:
        # 60% first asset (equity), 40% split equally among others
        equity_wt = 0.6
        other_wt = 0.4 / (len(assets) - 1)
        w6040 = np.array(
            [equity_wt] + [other_wt] * (len(assets) - 1)
        )
        benchmarks["60/40"] = sr @ w6040

    if enable_buy_hold:
        benchmarks["Buy & Hold Equity"] = sr.iloc[:, 0]

    if enable_risk_parity:
        # Naive risk parity: weight inversely proportional to trailing vol
        trailing_vol = sr.rolling(63).std().mean() + 1e-10
        rp_weights = (1 / trailing_vol)
        rp_weights = rp_weights / rp_weights.sum()
        benchmarks["Risk Parity"] = (sr * rp_weights).sum(axis=1)

    log.info("Computed %d benchmark series.", len(benchmarks))
    return benchmarks
