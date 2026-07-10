"""
features/market_features.py
============================
Computes informative market microstructure and statistical features
for use as HMM input observations.

Lookahead-Bias Prevention
--------------------------
Every feature uses only information available at time t to compute its value
at time t.  This is enforced by:

  1. Applying `.shift(1)` to all rolling features — the window at time t
     covers [t-window, t-1], i.e. it excludes the current observation.
  2. Momentum computations omit the most recent month (skip=21 days) following
     standard academic practice (Jegadeesh & Titman, 1993).
  3. All features are computed on the raw log-return series before any
     train/test split; lookahead is prevented at the computation level, not
     by splitting first.

Feature set
-----------
For each asset:
  - Daily log return
  - Rolling returns: 5d, 21d, 63d
  - Rolling volatility: 21d, 63d
  - Rolling mean: 21d
  - Moving average slope: 10d, 21d (price MA slope)
  - ATR (Average True Range): 14d
  - Rolling drawdown: 63d
  - Rolling Sharpe: 63d
  - Rolling skewness: 63d
  - Rolling kurtosis: 63d
  - Momentum: 12-1 month
  - Trend strength (ADX-proxy): 14d
  - Vol-of-vol: 21d

Cross-asset:
  - Pairwise rolling correlations (equity–gold, equity–bond)

Regime-relevant aggregate:
  - Cross-asset average volatility (market stress indicator)

"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from utils.logger import get_logger

log = get_logger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Low-level building blocks (stateless functions)
# ─────────────────────────────────────────────────────────────────────────────

def _rolling_return(
    log_returns: pd.Series,
    window: int,
) -> pd.Series:
    """
    Rolling cumulative log return over ``window`` days, lagged by 1.

    Parameters
    ----------
    log_returns : pd.Series
        Daily log returns.
    window : int
        Rolling window in trading days.

    Returns
    -------
    pd.Series
        Lagged rolling sum of log returns.
    """
    return log_returns.rolling(window).sum().shift(1)


def _rolling_volatility(
    log_returns: pd.Series,
    window: int,
    annualization_factor: int = 252,
) -> pd.Series:
    """
    Rolling annualised volatility (std of log returns), lagged by 1.
    """
    return (
        log_returns.rolling(window).std().shift(1) * np.sqrt(annualization_factor)
    )


def _rolling_mean(
    log_returns: pd.Series,
    window: int,
) -> pd.Series:
    """Rolling mean of log returns, lagged by 1."""
    return log_returns.rolling(window).mean().shift(1)


def _ma_slope(
    prices: pd.Series,
    window: int,
) -> pd.Series:
    """
    Slope of the moving average of prices.

    Computed as: (MA_t - MA_{t-window}) / MA_{t-window}
    Represents the percentage change in the moving average — a directional
    momentum signal.  All terms are lagged by 1.
    """
    ma = prices.rolling(window).mean().shift(1)
    ma_prev = ma.shift(window)
    return (ma - ma_prev) / (ma_prev.abs() + 1e-10)


def _atr(
    prices: pd.Series,
    window: int = 14,
) -> pd.Series:
    """
    Average True Range (ATR) normalised by price, lagged by 1.

    Since we only have Close prices (no High/Low for index tickers),
    we approximate TR as the absolute log-return (|r_t|), which captures
    intra-period volatility proxy under the same spirit.

    ATR_t = rolling_mean(|r_{t-window+1} … r_{t-1}|)  (shifted)
    """
    log_ret = np.log(prices / prices.shift(1))
    tr = log_ret.abs()
    return tr.rolling(window).mean().shift(1)


def _rolling_drawdown(
    log_returns: pd.Series,
    window: int,
) -> pd.Series:
    """
    Maximum drawdown over a rolling window, lagged by 1.

    Drawdown at each point = (running max - current) / running max of
    the cumulative return series within the window.

    Returns a negative series (drawdown is a loss).
    """
    cum = log_returns.cumsum()

    def _max_dd(x: np.ndarray) -> float:
        if len(x) < 2:
            return 0.0
        peaks = np.maximum.accumulate(x)
        dd = (x - peaks) / (np.abs(peaks) + 1e-10)
        return float(dd.min())

    result = (
        cum.rolling(window)
        .apply(_max_dd, raw=True)
        .shift(1)
    )
    return result


def _rolling_sharpe(
    log_returns: pd.Series,
    window: int,
    annualization_factor: int = 252,
) -> pd.Series:
    """
    Rolling annualised Sharpe ratio (excess return assumed = raw return),
    lagged by 1.

    Sharpe_t = mean(r) / std(r) * sqrt(252)

    Note: risk-free rate is omitted here as it is embedded in the regime
    characterisation relative comparisons rather than absolute Sharpe values.
    """
    mu = log_returns.rolling(window).mean()
    sigma = log_returns.rolling(window).std()
    return (mu / (sigma + 1e-10) * np.sqrt(annualization_factor)).shift(1)


def _rolling_skewness(
    log_returns: pd.Series,
    window: int,
) -> pd.Series:
    """Rolling skewness of log returns, lagged by 1."""
    return log_returns.rolling(window).skew().shift(1)


def _rolling_kurtosis(
    log_returns: pd.Series,
    window: int,
) -> pd.Series:
    """Rolling excess kurtosis of log returns, lagged by 1."""
    return log_returns.rolling(window).kurt().shift(1)


def _momentum(
    log_returns: pd.Series,
    lookback: int = 252,
    skip: int = 21,
) -> pd.Series:
    """
    Cross-sectional momentum: cumulative log return over [t-lookback, t-skip].

    Following Jegadeesh & Titman (1993), the most recent ``skip`` days are
    excluded to avoid short-term reversal contamination.

    Both the sum and the shift ensure no lookahead.
    """
    cum_long = log_returns.rolling(lookback).sum()
    cum_short = log_returns.rolling(skip).sum()
    return (cum_long - cum_short).shift(skip + 1)


def _trend_strength(
    log_returns: pd.Series,
    window: int = 14,
) -> pd.Series:
    """
    ADX-proxy: ratio of directional movement to total movement.

    Approximation: |sum(r)| / sum(|r|) over the window.
    Range: [0, 1].  Values near 1 indicate a strong trend; near 0 → choppy.
    Lagged by 1.
    """
    directional = log_returns.rolling(window).sum().abs()
    total = log_returns.abs().rolling(window).sum()
    return (directional / (total + 1e-10)).shift(1)


def _vol_of_vol(
    log_returns: pd.Series,
    short_vol_window: int = 5,
    outer_window: int = 21,
) -> pd.Series:
    """
    Volatility of volatility: rolling std of short-term rolling vol.

    Captures regime-switching signals — regimes that are changing often
    show elevated vol-of-vol even before a full regime transition occurs.
    Lagged by 1.
    """
    short_vol = log_returns.rolling(short_vol_window).std()
    return short_vol.rolling(outer_window).std().shift(1)


def _rolling_correlation(
    series_a: pd.Series,
    series_b: pd.Series,
    window: int = 21,
) -> pd.Series:
    """
    Rolling Pearson correlation between two return series, lagged by 1.

    Cross-asset correlations are a key regime indicator: during stress
    regimes, correlations typically spike, reducing diversification benefits.
    """
    return series_a.rolling(window).corr(series_b).shift(1)


# ─────────────────────────────────────────────────────────────────────────────
# Main feature builder
# ─────────────────────────────────────────────────────────────────────────────

class MarketFeatureBuilder:
    """
    Compute the full feature matrix from log returns and prices.

    Parameters
    ----------
    short_window : int
        Short rolling window (e.g. 5 days).
    medium_window : int
        Medium rolling window (e.g. 21 days).
    long_window : int
        Long rolling window (e.g. 63 days).
    momentum_window : int
        Momentum lookback window.
    momentum_skip : int
        Skip period for momentum (avoids short-term reversal).
    atr_window : int
        ATR window.
    drawdown_window : int
        Drawdown rolling window.
    sharpe_window : int
        Sharpe ratio rolling window.
    corr_window : int
        Cross-asset correlation window.
    skew_window : int
        Skewness rolling window.
    kurt_window : int
        Kurtosis rolling window.
    trend_window : int
        Trend strength (ADX-proxy) window.
    vol_of_vol_window : int
        Outer window for vol-of-vol computation.
    primary_equity : str
        Label of the primary equity asset for cross-asset correlations.
    """

    def __init__(
        self,
        short_window: int = 5,
        medium_window: int = 21,
        long_window: int = 63,
        momentum_window: int = 252,
        momentum_skip: int = 21,
        atr_window: int = 14,
        drawdown_window: int = 63,
        sharpe_window: int = 63,
        corr_window: int = 21,
        skew_window: int = 63,
        kurt_window: int = 63,
        trend_window: int = 14,
        vol_of_vol_window: int = 21,
        primary_equity: Optional[str] = None,
    ) -> None:
        self.short_window = short_window
        self.medium_window = medium_window
        self.long_window = long_window
        self.momentum_window = momentum_window
        self.momentum_skip = momentum_skip
        self.atr_window = atr_window
        self.drawdown_window = drawdown_window
        self.sharpe_window = sharpe_window
        self.corr_window = corr_window
        self.skew_window = skew_window
        self.kurt_window = kurt_window
        self.trend_window = trend_window
        self.vol_of_vol_window = vol_of_vol_window
        self.primary_equity = primary_equity

    def build(
        self,
        log_returns: pd.DataFrame,
        prices: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Compute all features and return a joint feature DataFrame.

        Parameters
        ----------
        log_returns : pd.DataFrame
            Daily log returns.  Shape: (T, n_assets).
        prices : pd.DataFrame
            Aligned closing prices.  Shape: (T+1, n_assets).

        Returns
        -------
        pd.DataFrame
            Feature matrix with NaN rows removed.
            All columns are named descriptively.
        """
        log.info(
            "Building feature matrix for %d assets over %d days …",
            len(log_returns.columns),
            len(log_returns),
        )

        frames: List[pd.DataFrame] = []

        for asset in log_returns.columns:
            ret = log_returns[asset]
            price = prices[asset].reindex(log_returns.index)

            asset_features = self._per_asset_features(
                ret=ret,
                price=price,
                prefix=asset,
            )
            frames.append(asset_features)

        # Cross-asset features
        cross_features = self._cross_asset_features(log_returns)
        frames.append(cross_features)

        # Aggregate market stress
        avg_vol = pd.concat(
            [
                _rolling_volatility(log_returns[a], self.medium_window)
                for a in log_returns.columns
            ],
            axis=1,
        ).mean(axis=1)
        avg_vol.name = "market_avg_volatility_21d"
        frames.append(avg_vol.to_frame())

        feature_df = pd.concat(frames, axis=1)

        # Remove rows where all features are NaN (initial burn-in period)
        n_before = len(feature_df)
        feature_df = feature_df.dropna(how="all")
        n_after = len(feature_df)
        log.info(
            "Feature matrix shape: %d × %d (dropped %d burn-in rows).",
            n_after,
            feature_df.shape[1],
            n_before - n_after,
        )

        return feature_df

    # ------------------------------------------------------------------
    # Per-asset features
    # ------------------------------------------------------------------

    def _per_asset_features(
        self,
        ret: pd.Series,
        price: pd.Series,
        prefix: str,
    ) -> pd.DataFrame:
        """Compute all single-asset features and return as a DataFrame."""
        p = prefix
        cols: Dict[str, pd.Series] = {}

        # Daily log return (no shift — this IS the observation at t)
        cols[f"{p}_log_return"] = ret

        # Rolling returns
        cols[f"{p}_ret_{self.short_window}d"] = _rolling_return(
            ret, self.short_window
        )
        cols[f"{p}_ret_{self.medium_window}d"] = _rolling_return(
            ret, self.medium_window
        )
        cols[f"{p}_ret_{self.long_window}d"] = _rolling_return(
            ret, self.long_window
        )

        # Rolling volatility
        cols[f"{p}_vol_{self.medium_window}d"] = _rolling_volatility(
            ret, self.medium_window
        )
        cols[f"{p}_vol_{self.long_window}d"] = _rolling_volatility(
            ret, self.long_window
        )

        # Rolling mean
        cols[f"{p}_mean_{self.medium_window}d"] = _rolling_mean(
            ret, self.medium_window
        )

        # MA slopes
        cols[f"{p}_ma_slope_{self.short_window}d"] = _ma_slope(
            price, self.short_window * 2   # 2× for meaningful slope
        )
        cols[f"{p}_ma_slope_{self.medium_window}d"] = _ma_slope(
            price, self.medium_window
        )

        # ATR
        cols[f"{p}_atr_{self.atr_window}d"] = _atr(price, self.atr_window)

        # Drawdown
        cols[f"{p}_drawdown_{self.drawdown_window}d"] = _rolling_drawdown(
            ret, self.drawdown_window
        )

        # Sharpe
        cols[f"{p}_sharpe_{self.sharpe_window}d"] = _rolling_sharpe(
            ret, self.sharpe_window
        )

        # Skewness & Kurtosis
        cols[f"{p}_skew_{self.skew_window}d"] = _rolling_skewness(
            ret, self.skew_window
        )
        cols[f"{p}_kurt_{self.kurt_window}d"] = _rolling_kurtosis(
            ret, self.kurt_window
        )

        # Momentum
        cols[f"{p}_momentum"] = _momentum(
            ret,
            lookback=self.momentum_window,
            skip=self.momentum_skip,
        )

        # Trend strength
        cols[f"{p}_trend_{self.trend_window}d"] = _trend_strength(
            ret, self.trend_window
        )

        # Vol-of-vol
        cols[f"{p}_vol_of_vol_{self.vol_of_vol_window}d"] = _vol_of_vol(
            ret,
            short_vol_window=self.short_window,
            outer_window=self.vol_of_vol_window,
        )

        return pd.DataFrame(cols, index=ret.index)

    # ------------------------------------------------------------------
    # Cross-asset features
    # ------------------------------------------------------------------

    def _cross_asset_features(
        self,
        log_returns: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Compute pairwise rolling correlations between all asset pairs.

        Cross-asset correlations are among the most informative regime
        signals: during crisis, equity–bond correlation often shifts from
        negative (flight-to-quality) to positive (risk-off de-leveraging).
        """
        cols: Dict[str, pd.Series] = {}
        assets = list(log_returns.columns)

        for i in range(len(assets)):
            for j in range(i + 1, len(assets)):
                a_i, a_j = assets[i], assets[j]
                col_name = f"corr_{a_i}_{a_j}_{self.corr_window}d"
                cols[col_name] = _rolling_correlation(
                    log_returns[a_i],
                    log_returns[a_j],
                    window=self.corr_window,
                )

        return pd.DataFrame(cols, index=log_returns.index)
