"""
data/loader.py
==============
Responsible for downloading and caching multi-asset historical data from
Yahoo Finance via yfinance.

Design principles
-----------------
* All raw data is persisted to disk in Parquet format to avoid redundant
  API calls and to ensure reproducibility across runs.
* Calendar alignment uses an outer join followed by forward-fill (capped),
  which is the most conservative approach: we never invent prices, we only
  carry the last known price forward for a bounded number of days.
* The loader is stateless — it returns plain DataFrames and does not mutate
  any module-level state.
* No return computation or feature engineering happens here.  This module
  exclusively handles acquisition and alignment.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import yfinance as yf

from utils.logger import get_logger

log = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Data-transfer object
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RawMarketData:
    """
    Container for aligned, raw (unadjusted-close-equivalent) price data.

    Attributes
    ----------
    prices : pd.DataFrame
        Adjusted closing prices aligned to a common calendar.
        Shape: (T, n_assets).  Column names are human-readable asset labels.
    volumes : pd.DataFrame
        Trading volume aligned to the same calendar.
        May contain NaN for assets without volume data (e.g. index tickers).
    tickers : List[str]
        Original yfinance ticker symbols in the order of columns.
    names : Dict[str, str]
        Mapping from ticker → human-readable name.
    start_date : str
    end_date : str
    fill_stats : Dict[str, int]
        Number of forward-filled observations per ticker (diagnostic).
    """

    prices: pd.DataFrame
    volumes: pd.DataFrame
    tickers: List[str]
    names: Dict[str, str]
    start_date: str
    end_date: str
    fill_stats: Dict[str, int] = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# Loader class
# ─────────────────────────────────────────────────────────────────────────────

class MarketDataLoader:
    """
    Download and align multi-asset price data from Yahoo Finance.

    Parameters
    ----------
    tickers : List[str]
        yfinance ticker symbols to download.
    names : Dict[str, str]
        Human-readable labels keyed by ticker.
    start_date : str
        Start date in YYYY-MM-DD format.
    end_date : Optional[str]
        End date in YYYY-MM-DD format.  If None, defaults to today.
    cache_dir : Path
        Directory for Parquet cache files.
    max_consecutive_fills : int
        Maximum consecutive forward-fills before raising a warning.
    """

    def __init__(
        self,
        tickers: List[str],
        names: Dict[str, str],
        start_date: str,
        end_date: Optional[str],
        cache_dir: Path,
        max_consecutive_fills: int = 5,
    ) -> None:
        self.tickers = tickers
        self.names = names
        self.start_date = start_date
        self.end_date = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        self.cache_dir = Path(cache_dir)
        self.max_consecutive_fills = max_consecutive_fills

        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def load(self, force_download: bool = False) -> RawMarketData:
        """
        Load data, using cache when available.

        Parameters
        ----------
        force_download : bool
            If True, ignore cache and re-download from Yahoo Finance.

        Returns
        -------
        RawMarketData
        """
        cache_path = self._cache_path()

        if not force_download and cache_path.exists():
            log.info("Loading data from cache: %s", cache_path)
            return self._load_from_cache(cache_path)

        log.info(
            "Downloading data for %d tickers from %s to %s …",
            len(self.tickers),
            self.start_date,
            self.end_date,
        )
        raw = self._download()
        self._save_to_cache(raw, cache_path)
        return raw

    # ------------------------------------------------------------------
    # Private methods
    # ------------------------------------------------------------------

    def _download(self) -> RawMarketData:
        """Download, align, and fill price data from Yahoo Finance."""
        price_frames: Dict[str, pd.Series] = {}
        volume_frames: Dict[str, pd.Series] = {}
        fill_stats: Dict[str, int] = {}

        for ticker in self.tickers:
            label = self.names.get(ticker, ticker)
            log.debug("Downloading %s (%s) …", ticker, label)

            try:
                df = yf.download(
                    ticker,
                    start=self.start_date,
                    end=self.end_date,
                    auto_adjust=True,
                    progress=False,
                    threads=False,
                )
            except Exception as exc:
                log.error("Failed to download %s: %s", ticker, exc)
                raise RuntimeError(
                    f"yfinance download failed for {ticker}"
                ) from exc

            if df.empty:
                raise ValueError(
                    f"No data returned for ticker '{ticker}'. "
                    "Check the ticker symbol and date range."
                )

            # Handle MultiIndex columns (yfinance ≥ 0.2.x)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            price_frames[label] = df["Close"].rename(label)

            if "Volume" in df.columns:
                volume_frames[label] = df["Volume"].rename(label)
            else:
                log.debug("No volume data available for %s.", ticker)

            log.info(
                "  %s: %d observations (%s -- %s)",
                label,
                len(df),
                df.index[0].date(),
                df.index[-1].date(),
            )

        # Align on union of all calendars (outer join)
        prices = pd.concat(price_frames.values(), axis=1, join="outer")
        volumes = pd.concat(volume_frames.values(), axis=1, join="outer") \
            if volume_frames else pd.DataFrame(index=prices.index)

        prices, fill_stats = self._align_and_fill(prices)
        volumes, _ = self._align_and_fill(volumes)

        return RawMarketData(
            prices=prices,
            volumes=volumes,
            tickers=self.tickers,
            names=self.names,
            start_date=self.start_date,
            end_date=self.end_date,
            fill_stats=fill_stats,
        )

    def _align_and_fill(
        self,
        df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, Dict[str, int]]:
        """
        Forward-fill gaps up to ``max_consecutive_fills`` days.

        Strategy:
        -  Prices on non-trading days (e.g. one market is open, another closed)
           are filled forward from the last observed price.
        -  Gaps longer than ``max_consecutive_fills`` are left as NaN to signal
           potential data quality issues rather than silently propagating stale
           prices indefinitely.

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        (filled DataFrame, fill_stats dict)
        """
        fill_stats: Dict[str, int] = {}

        if df.empty:
            return df, fill_stats

        # Sort by date
        df = df.sort_index()

        for col in df.columns:
            n_missing_before = df[col].isna().sum()
            # Forward-fill with a limit
            df[col] = df[col].ffill(limit=self.max_consecutive_fills)
            n_filled = n_missing_before - df[col].isna().sum()
            fill_stats[col] = int(n_filled)

            if n_filled > 0:
                log.debug(
                    "  %s: forward-filled %d observations.", col, n_filled
                )

        remaining_na = df.isna().sum().sum()
        if remaining_na > 0:
            log.warning(
                "%d NaN values remain after forward-fill — likely at the "
                "start of the series or after extended data gaps.",
                remaining_na,
            )

        # Drop rows where ALL assets are NaN
        df = df.dropna(how="all")

        return df, fill_stats

    def _cache_path(self) -> Path:
        """Generate a deterministic cache file path based on request params."""
        key = "_".join(sorted(self.tickers)) + f"_{self.start_date}_{self.end_date}"
        digest = hashlib.md5(key.encode()).hexdigest()[:8]
        return self.cache_dir / f"raw_data_{digest}.parquet"

    def _save_to_cache(self, data: RawMarketData, path: Path) -> None:
        """Persist price and volume DataFrames to a single Parquet file."""
        combined = pd.concat(
            [data.prices.add_prefix("price_"), data.volumes.add_prefix("vol_")],
            axis=1,
        )
        combined.to_parquet(path)
        log.info("Data cached at: %s", path)

    def _load_from_cache(self, path: Path) -> RawMarketData:
        """Reconstruct RawMarketData from cached Parquet file."""
        combined = pd.read_parquet(path)

        price_cols = [c for c in combined.columns if c.startswith("price_")]
        vol_cols = [c for c in combined.columns if c.startswith("vol_")]

        prices = combined[price_cols].rename(
            columns={c: c.removeprefix("price_") for c in price_cols}
        )
        volumes = combined[vol_cols].rename(
            columns={c: c.removeprefix("vol_") for c in vol_cols}
        )

        return RawMarketData(
            prices=prices,
            volumes=volumes,
            tickers=self.tickers,
            names=self.names,
            start_date=self.start_date,
            end_date=self.end_date,
        )
