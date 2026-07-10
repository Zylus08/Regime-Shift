"""
visualization/plots.py
=======================
Publication-quality figures for the RegimeShift research report.

All figures use a consistent institutional style:
    - Dark background with carefully chosen accent colours
    - Readable fonts (matplotlib default + bold for emphasis)
    - Grid lines at reduced opacity
    - Clear axis labels with units
    - Tight layout to prevent clipping

Figure inventory
----------------
1.  regime_timeline          — Colour-coded regime periods on equity price
2.  posterior_probabilities  — Stacked area chart of P(state | obs)
3.  transition_heatmap       — Annotated transition matrix heatmap
4.  stationary_distribution  — Bar chart of long-run state frequencies
5.  weight_evolution         — Stacked area chart of portfolio weights
6.  equity_curves            — Strategy vs benchmark cumulative returns
7.  rolling_drawdown         — Underwater equity curve
8.  rolling_sharpe           — Rolling Sharpe ratio over time
9.  benchmark_comparison     — Grouped bar chart of key metrics
10. turnover_timeline        — Daily/monthly turnover bar chart
11. regime_duration_hist     — Histogram of regime durations
12. model_selection_plot     — AIC/BIC vs n_states
13. correlation_heatmap      — Asset return correlation heatmap
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from utils.logger import get_logger

log = get_logger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Style constants
# ─────────────────────────────────────────────────────────────────────────────

_STYLE = "dark_background"
_FIGSIZE_WIDE = (16, 6)
_FIGSIZE_SQUARE = (10, 8)
_FIGSIZE_TALL = (16, 10)
_DPI = 150

_REGIME_PALETTE = {
    "Bull": "#2ecc71",
    "Sideways": "#f39c12",
    "High Volatility": "#e67e22",
    "Bear": "#e74c3c",
    "Crisis": "#8e44ad",
}
_DEFAULT_REGIME_COLOURS = [
    "#2ecc71", "#f39c12", "#e67e22", "#e74c3c", "#8e44ad",
]

_ASSET_COLOURS = ["#3498db", "#f1c40f", "#95a5a6", "#e74c3c", "#2ecc71"]
_BENCH_COLOURS = {
    "RegimeShift": "#3498db",
    "Equal Weight": "#f39c12",
    "60/40": "#2ecc71",
    "Buy & Hold Equity": "#e74c3c",
    "Risk Parity": "#9b59b6",
}


def _setup_style() -> None:
    plt.style.use(_STYLE)
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "legend.fontsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.2,
        "figure.facecolor": "#1a1a2e",
        "axes.facecolor": "#16213e",
        "axes.edgecolor": "#333366",
        "grid.color": "#333366",
    })


_setup_style()


class RegimePlotter:
    """
    Factory class for all RegimeShift publication-quality figures.

    Parameters
    ----------
    figures_dir : Path
        Directory where figures will be saved.
    dpi : int
        Output resolution.
    """

    def __init__(self, figures_dir: Path, dpi: int = _DPI) -> None:
        self.figures_dir = Path(figures_dir)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = dpi

    # ------------------------------------------------------------------
    # 1. Regime Timeline
    # ------------------------------------------------------------------

    def plot_regime_timeline(
        self,
        prices: pd.DataFrame,
        regime_timeline: pd.Series,
        primary_asset: str,
        regime_labels: Optional[Dict[int, str]] = None,
    ) -> Path:
        """
        Plot price series with regime periods as coloured background spans.
        """
        fig, ax = plt.subplots(figsize=_FIGSIZE_WIDE)

        price_series = prices[primary_asset].reindex(regime_timeline.index).dropna()
        ax.plot(
            price_series.index,
            price_series.values,
            color="#ecf0f1",
            lw=1.5,
            zorder=3,
            label=primary_asset,
        )

        unique_regimes = regime_timeline.unique()
        colour_map = self._build_colour_map(unique_regimes)

        # Shade regime spans
        prev_regime = None
        span_start = None

        for date, regime in regime_timeline.items():
            if regime != prev_regime:
                if span_start is not None:
                    ax.axvspan(
                        span_start, date,
                        alpha=0.25,
                        color=colour_map[prev_regime],
                        zorder=1,
                    )
                span_start = date
                prev_regime = regime

        if span_start is not None:
            ax.axvspan(
                span_start,
                regime_timeline.index[-1],
                alpha=0.25,
                color=colour_map[prev_regime],
                zorder=1,
            )

        # Legend patches
        patches = [
            mpatches.Patch(color=colour_map[r], alpha=0.7, label=r)
            for r in unique_regimes
        ]
        ax.legend(handles=patches + [plt.Line2D([0], [0], color="#ecf0f1", lw=1.5, label=primary_asset)],
                  loc="upper left", framealpha=0.3)
        ax.set_title(f"Market Regime Timeline — {primary_asset}", fontweight="bold")
        ax.set_ylabel("Price")
        ax.set_xlabel("Date")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

        return self._save(fig, "01_regime_timeline.png")

    # ------------------------------------------------------------------
    # 2. Posterior Probabilities
    # ------------------------------------------------------------------

    def plot_posterior_probabilities(
        self,
        posterior_probs: pd.DataFrame,
        regime_labels: Optional[Dict[int, str]] = None,
        state_sequence: Optional[np.ndarray] = None,
    ) -> Path:
        """Stacked area chart of posterior state probabilities."""
        fig, ax = plt.subplots(figsize=_FIGSIZE_WIDE)

        labels = {
            int(col.split("_")[1]): regime_labels.get(int(col.split("_")[1]), col)
            if regime_labels else col
            for col in posterior_probs.columns
        }

        # Use consistent colours from the palette if we have labels
        colours = []
        for i in range(len(posterior_probs.columns)):
            lbl = labels.get(i, "")
            colours.append(_REGIME_PALETTE.get(lbl, _DEFAULT_REGIME_COLOURS[i % len(_DEFAULT_REGIME_COLOURS)]))

        ax.stackplot(
            posterior_probs.index,
            [posterior_probs[col].values for col in posterior_probs.columns],
            labels=[labels.get(i, col) for i, col in enumerate(posterior_probs.columns)],
            colors=colours,
            alpha=0.8,
        )
        
        # Overlay Viterbi detected switches
        if state_sequence is not None:
            switches = np.where(np.diff(state_sequence) != 0)[0]
            for idx in switches:
                ax.axvline(x=posterior_probs.index[idx + 1], color='white', linestyle='--', alpha=0.3, linewidth=1)

        ax.set_ylim(0, 1)
        ax.set_title("Posterior Regime Probability Evolution", fontweight="bold")
        ax.set_ylabel("Probability")
        ax.set_xlabel("Date")
        ax.legend(loc="upper left", framealpha=0.3)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))

        return self._save(fig, "02_posterior_probabilities.png")

    # ------------------------------------------------------------------
    # 3. Transition Matrix Heatmap
    # ------------------------------------------------------------------

    def plot_transition_heatmap(
        self,
        transition_matrix: pd.DataFrame,
    ) -> Path:
        """Annotated heatmap of regime transition probabilities."""
        fig, ax = plt.subplots(figsize=(8, 6))

        sns.heatmap(
            transition_matrix,
            annot=True,
            fmt=".3f",
            cmap="Blues",
            ax=ax,
            linewidths=0.5,
            linecolor="#333",
            cbar_kws={"label": "Transition Probability"},
            vmin=0,
            vmax=1,
        )

        ax.set_title("Regime Transition Probability Matrix", fontweight="bold")
        ax.set_xlabel("To Regime")
        ax.set_ylabel("From Regime")

        return self._save(fig, "03_transition_heatmap.png")

    # ------------------------------------------------------------------
    # 4. Stationary Distribution
    # ------------------------------------------------------------------

    def plot_stationary_distribution(
        self,
        stationary: pd.Series,
        expected_durations: pd.Series,
    ) -> Path:
        """Bar chart of stationary distribution and expected durations."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        colours = [
            _REGIME_PALETTE.get(r, _DEFAULT_REGIME_COLOURS[i % 5])
            for i, r in enumerate(stationary.index)
        ]

        ax1.bar(stationary.index, stationary.values * 100, color=colours, alpha=0.85, edgecolor="#fff")
        ax1.set_title("Stationary Distribution", fontweight="bold")
        ax1.set_ylabel("Long-run Frequency (%)")
        ax1.set_xlabel("Regime")
        for i, (regime, val) in enumerate(stationary.items()):
            ax1.text(i, val * 100 + 0.5, f"{val*100:.1f}%", ha="center", fontsize=9)

        ax2.bar(expected_durations.index, expected_durations.values, color=colours, alpha=0.85, edgecolor="#fff")
        ax2.set_title("Expected Regime Duration", fontweight="bold")
        ax2.set_ylabel("Expected Duration (trading days)")
        ax2.set_xlabel("Regime")
        for i, (regime, val) in enumerate(expected_durations.items()):
            ax2.text(i, val + 0.3, f"{val:.1f}d", ha="center", fontsize=9)

        plt.tight_layout()
        return self._save(fig, "04_stationary_distribution.png")

    # ------------------------------------------------------------------
    # 5. Weight Evolution
    # ------------------------------------------------------------------

    def plot_weight_evolution(
        self,
        weight_history: pd.DataFrame,
    ) -> Path:
        """Stacked area chart of portfolio weights over time."""
        fig, ax = plt.subplots(figsize=_FIGSIZE_WIDE)

        assets = list(weight_history.columns)
        colours = _ASSET_COLOURS[:len(assets)]

        ax.stackplot(
            weight_history.index,
            [weight_history[a].values for a in assets],
            labels=assets,
            colors=colours,
            alpha=0.85,
        )

        ax.set_ylim(0, 1)
        ax.set_title("Portfolio Weight Evolution", fontweight="bold")
        ax.set_ylabel("Portfolio Weight")
        ax.set_xlabel("Date")
        ax.legend(loc="upper right", framealpha=0.3)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))

        return self._save(fig, "05_weight_evolution.png")

    # ------------------------------------------------------------------
    # 6. Equity Curves
    # ------------------------------------------------------------------

    def plot_equity_curves(
        self,
        strategy_returns: pd.Series,
        benchmark_returns: Dict[str, pd.Series],
        initial_value: float = 1.0,
    ) -> Path:
        """Cumulative wealth index for strategy vs benchmarks."""
        fig, ax = plt.subplots(figsize=_FIGSIZE_WIDE)

        all_series = {"RegimeShift": strategy_returns}
        all_series.update(benchmark_returns)

        for name, ret in all_series.items():
            curve = initial_value * (1 + ret.dropna()).cumprod()
            colour = _BENCH_COLOURS.get(name, None)
            lw = 2.5 if name == "RegimeShift" else 1.5
            ls = "-" if name == "RegimeShift" else "--"
            ax.plot(curve.index, curve.values, label=name,
                    color=colour, lw=lw, linestyle=ls, alpha=0.9)

        ax.set_title("Strategy vs Benchmark — Cumulative Wealth", fontweight="bold")
        ax.set_ylabel("Portfolio Value (initial = 1.0)")
        ax.set_xlabel("Date")
        ax.legend(loc="upper left", framealpha=0.3)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.2f}x"))

        return self._save(fig, "06_equity_curves.png")

    # ------------------------------------------------------------------
    # 7. Rolling Drawdown (Underwater Plot)
    # ------------------------------------------------------------------

    def plot_rolling_drawdown(
        self,
        strategy_returns: pd.Series,
        benchmark_returns: Optional[Dict[str, pd.Series]] = None,
    ) -> Path:
        """Underwater equity curve."""
        fig, ax = plt.subplots(figsize=_FIGSIZE_WIDE)

        def _dd(returns: pd.Series) -> pd.Series:
            cum = (1 + returns).cumprod()
            peak = cum.cummax()
            return (cum - peak) / (peak + 1e-10) * 100

        dd_strategy = _dd(strategy_returns.dropna())
        ax.fill_between(
            dd_strategy.index, dd_strategy.values, 0,
            color="#e74c3c", alpha=0.7, label="RegimeShift"
        )

        if benchmark_returns:
            for name, ret in list(benchmark_returns.items())[:2]:
                dd = _dd(ret.dropna())
                ax.plot(dd.index, dd.values, lw=1, alpha=0.6,
                        linestyle="--", label=name,
                        color=_BENCH_COLOURS.get(name, None))

        ax.set_title("Underwater Drawdown Plot", fontweight="bold")
        ax.set_ylabel("Drawdown (%)")
        ax.set_xlabel("Date")
        ax.legend(loc="lower left", framealpha=0.3)

        return self._save(fig, "07_rolling_drawdown.png")

    # ------------------------------------------------------------------
    # 8. Rolling Sharpe
    # ------------------------------------------------------------------

    def plot_rolling_sharpe(
        self,
        strategy_returns: pd.Series,
        benchmark_returns: Optional[Dict[str, pd.Series]] = None,
        window: int = 63,
    ) -> Path:
        """Rolling Sharpe ratio over time."""
        fig, ax = plt.subplots(figsize=_FIGSIZE_WIDE)

        def _rs(returns: pd.Series) -> pd.Series:
            mu = returns.rolling(window).mean()
            sigma = returns.rolling(window).std()
            return (mu / (sigma + 1e-10) * np.sqrt(252))

        rs_strategy = _rs(strategy_returns.dropna())
        ax.plot(rs_strategy.index, rs_strategy.values,
                color="#3498db", lw=2, label=f"RegimeShift ({window}d)")
        ax.axhline(0, color="#ffffff", lw=0.5, alpha=0.5)

        if benchmark_returns:
            for name, ret in list(benchmark_returns.items())[:2]:
                rs = _rs(ret.dropna())
                ax.plot(rs.index, rs.values, lw=1, alpha=0.5, linestyle="--",
                        label=name, color=_BENCH_COLOURS.get(name, None))

        ax.fill_between(
            rs_strategy.index, rs_strategy.values, 0,
            where=rs_strategy >= 0, color="#2ecc71", alpha=0.2
        )
        ax.fill_between(
            rs_strategy.index, rs_strategy.values, 0,
            where=rs_strategy < 0, color="#e74c3c", alpha=0.2
        )

        ax.set_title(f"Rolling {window}-Day Sharpe Ratio", fontweight="bold")
        ax.set_ylabel("Sharpe Ratio")
        ax.set_xlabel("Date")
        ax.legend(loc="upper left", framealpha=0.3)

        return self._save(fig, "08_rolling_sharpe.png")

    # ------------------------------------------------------------------
    # 9. Benchmark Comparison Bar Chart
    # ------------------------------------------------------------------

    def plot_benchmark_comparison(
        self,
        comparison_df: pd.DataFrame,
    ) -> Path:
        """Grouped bar chart of key metrics."""
        metrics = [
            "CAGR (%)", "Annual Vol (%)", "Sharpe Ratio",
            "Max Drawdown (%)", "Calmar Ratio",
        ]
        available = [m for m in metrics if m in comparison_df.index]
        n_metrics = len(available)
        n_strategies = len(comparison_df.columns)

        fig, axes = plt.subplots(1, n_metrics, figsize=(4 * n_metrics, 5))
        if n_metrics == 1:
            axes = [axes]

        bar_colours = list(_BENCH_COLOURS.values())[:n_strategies]
        if len(bar_colours) < n_strategies:
            bar_colours += _DEFAULT_REGIME_COLOURS[:(n_strategies - len(bar_colours))]

        for ax, metric in zip(axes, available):
            vals = comparison_df.loc[metric]
            bars = ax.bar(
                range(n_strategies),
                vals.values,
                color=bar_colours[:n_strategies],
                alpha=0.85,
                edgecolor="#fff",
            )
            ax.set_xticks(range(n_strategies))
            ax.set_xticklabels(comparison_df.columns, rotation=35, ha="right", fontsize=8)
            ax.set_title(metric, fontweight="bold", fontsize=10)
            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + abs(height) * 0.02,
                    f"{height:.2f}",
                    ha="center", va="bottom", fontsize=8,
                )

        plt.suptitle("Performance Comparison: RegimeShift vs Benchmarks",
                     fontweight="bold", fontsize=13, y=1.02)
        plt.tight_layout()
        return self._save(fig, "09_benchmark_comparison.png")

    # ------------------------------------------------------------------
    # 10. Turnover Timeline
    # ------------------------------------------------------------------

    def plot_turnover_timeline(
        self,
        trade_history: pd.DataFrame,
    ) -> Path:
        """Bar chart of turnover at each rebalance event."""
        if trade_history.empty:
            fig, ax = plt.subplots(figsize=_FIGSIZE_WIDE)
            ax.text(0.5, 0.5, "No rebalance events recorded.",
                    ha="center", transform=ax.transAxes)
            return self._save(fig, "10_turnover_timeline.png")

        fig, ax = plt.subplots(figsize=_FIGSIZE_WIDE)

        if "turnover" in trade_history.columns:
            ax.bar(
                trade_history.index,
                trade_history["turnover"] * 100,
                width=5,
                color="#f39c12",
                alpha=0.85,
                label="Turnover",
            )
            ax.set_ylabel("Turnover (%)")
        else:
            ax.text(0.5, 0.5, "No turnover data.", ha="center", transform=ax.transAxes)

        ax.set_title("Portfolio Turnover at Rebalance Events", fontweight="bold")
        ax.set_xlabel("Date")
        ax.legend(framealpha=0.3)

        return self._save(fig, "10_turnover_timeline.png")

    # ------------------------------------------------------------------
    # 11. Regime Duration Histogram
    # ------------------------------------------------------------------

    def plot_regime_duration_histogram(
        self,
        regime_spans: pd.DataFrame,
    ) -> Path:
        """Histogram of regime durations by regime type."""
        if regime_spans.empty:
            fig, ax = plt.subplots(figsize=_FIGSIZE_SQUARE)
            ax.text(0.5, 0.5, "No regime span data.", ha="center", transform=ax.transAxes)
            return self._save(fig, "11_regime_duration_hist.png")

        unique_regimes = regime_spans["regime"].unique()
        n_regimes = len(unique_regimes)
        fig, axes = plt.subplots(
            1, n_regimes, figsize=(5 * n_regimes, 5), sharey=False
        )
        if n_regimes == 1:
            axes = [axes]

        colour_map = self._build_colour_map(unique_regimes)

        for ax, regime in zip(axes, unique_regimes):
            durations = regime_spans[regime_spans["regime"] == regime]["duration_days"]
            ax.hist(
                durations.values, bins=15,
                color=colour_map[regime], alpha=0.85, edgecolor="#fff"
            )
            ax.set_title(f"{regime}\n(n={len(durations)})", fontweight="bold")
            ax.set_xlabel("Duration (days)")
            ax.set_ylabel("Count")
            ax.axvline(durations.mean(), color="#fff", ls="--", lw=1.5,
                       label=f"Mean: {durations.mean():.1f}d")
            ax.legend(framealpha=0.3, fontsize=9)

        plt.suptitle("Regime Duration Distribution", fontweight="bold", fontsize=13)
        plt.tight_layout()
        return self._save(fig, "11_regime_duration_hist.png")

    # ------------------------------------------------------------------
    # 12. Model Selection Plot
    # ------------------------------------------------------------------

    def plot_model_selection(
        self,
        selection_summary: pd.DataFrame,
        recommended_n_states: int,
    ) -> Path:
        """Line plot of AIC and BIC vs number of hidden states."""
        fig, ax = plt.subplots(figsize=(9, 5))

        n_states_col = "n_states" if "n_states" in selection_summary.columns else selection_summary.index.name
        x = selection_summary["n_states"] if "n_states" in selection_summary.columns else selection_summary.index

        if "aic" in selection_summary.columns:
            ax.plot(x, selection_summary["aic"], "o-",
                    color="#f39c12", lw=2, ms=7, label="AIC")
        if "bic" in selection_summary.columns:
            ax.plot(x, selection_summary["bic"], "s-",
                    color="#3498db", lw=2, ms=7, label="BIC")

        ax.axvline(
            recommended_n_states, color="#2ecc71", ls="--", lw=1.5,
            label=f"Selected: {recommended_n_states} states"
        )

        ax.set_title("HMM Model Selection: AIC and BIC vs. Number of States",
                     fontweight="bold")
        ax.set_xlabel("Number of Hidden States")
        ax.set_ylabel("Information Criterion (lower = better)")
        ax.legend(framealpha=0.3)
        ax.xaxis.set_major_locator(mticker.MultipleLocator(1))

        return self._save(fig, "12_model_selection.png")

    # ------------------------------------------------------------------
    # 13. Correlation Heatmap
    # ------------------------------------------------------------------

    def plot_correlation_heatmap(
        self,
        returns: pd.DataFrame,
        title: str = "Asset Return Correlation Matrix",
    ) -> Path:
        """Annotated correlation heatmap of asset returns."""
        corr = returns.corr()
        fig, ax = plt.subplots(figsize=(7, 6))

        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)  # upper triangle only
        sns.heatmap(
            corr,
            annot=True,
            fmt=".3f",
            cmap="coolwarm",
            ax=ax,
            linewidths=0.5,
            linecolor="#333",
            vmin=-1, vmax=1,
            cbar_kws={"label": "Pearson Correlation"},
        )
        ax.set_title(title, fontweight="bold")

        return self._save(fig, "13_correlation_heatmap.png")

    # ------------------------------------------------------------------
    # 13. Regime Separation and Feature Distributions
    # ------------------------------------------------------------------

    def plot_regime_separation(
        self,
        separation_df: pd.DataFrame,
        method: str,
        regime_labels: Optional[Dict[int, str]] = None,
    ) -> Path:
        """Scatter plot of PCA or t-SNE components coloured by regime."""
        fig, ax = plt.subplots(figsize=_FIGSIZE_SQUARE)
        
        x_col = separation_df.columns[0]
        y_col = separation_df.columns[1]

        for regime_id in sorted(separation_df["Regime"].unique()):
            mask = separation_df["Regime"] == regime_id
            lbl = regime_labels.get(regime_id, f"Regime {regime_id}") if regime_labels else f"Regime {regime_id}"
            colour = _REGIME_PALETTE.get(lbl, _DEFAULT_REGIME_COLOURS[regime_id % len(_DEFAULT_REGIME_COLOURS)])
            
            ax.scatter(
                separation_df.loc[mask, x_col],
                separation_df.loc[mask, y_col],
                c=colour,
                label=lbl,
                alpha=0.6,
                s=15,
                edgecolors="none"
            )
            
        ax.set_title(f"Regime Separation — {method.upper()}", fontweight="bold")
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.legend(loc="best", framealpha=0.3)
        
        return self._save(fig, f"14_regime_separation_{method.lower()}.png")

    def plot_feature_distributions(
        self,
        features: pd.DataFrame,
        state_sequence: np.ndarray,
        regime_labels: Optional[Dict[int, str]] = None,
    ) -> Path:
        """Plot KDE of feature distributions split by regime."""
        # Pick top 6 features to plot to avoid massive grid
        top_features = features.columns[:6]
        
        fig, axes = plt.subplots(nrows=3, ncols=2, figsize=_FIGSIZE_TALL)
        axes = axes.flatten()
        
        for i, feat in enumerate(top_features):
            ax = axes[i]
            for regime_id in sorted(np.unique(state_sequence)):
                mask = state_sequence == regime_id
                lbl = regime_labels.get(regime_id, f"Regime {regime_id}") if regime_labels else f"Regime {regime_id}"
                colour = _REGIME_PALETTE.get(lbl, _DEFAULT_REGIME_COLOURS[regime_id % len(_DEFAULT_REGIME_COLOURS)])
                
                sns.kdeplot(
                    features.loc[mask, feat],
                    ax=ax,
                    label=lbl,
                    color=colour,
                    fill=True,
                    alpha=0.3,
                )
            ax.set_title(f"Distribution: {feat}")
            ax.set_xlabel("")
            if i == 0:
                ax.legend(loc="best", framealpha=0.3)
                
        plt.tight_layout()
        return self._save(fig, "15_feature_distributions.png")

    def plot_feature_importance(
        self,
        combined_rank: pd.Series,
    ) -> Path:
        """Horizontal bar chart of feature importance based on combined rank."""
        fig, ax = plt.subplots(figsize=(10, max(6, len(combined_rank) * 0.3)))
        
        # Sort ascending since lower rank is better (1 is best)
        # But for bar chart, we want best at top. 
        # So we invert the rank or just plot the inverse
        scores = 1.0 / combined_rank
        scores = scores.sort_values(ascending=True)
        
        scores.plot(kind="barh", ax=ax, color="#3498db", alpha=0.8)
        
        ax.set_title("Feature Importance (Inverse Combined Rank)", fontweight="bold")
        ax.set_xlabel("Importance Score")
        
        plt.tight_layout()
        return self._save(fig, "16_feature_importance.png")

    def plot_fold_stability(
        self,
        fold_metrics: pd.DataFrame,
    ) -> Path:
        """Plot out-of-sample Sharpe Ratio and Volatility across walk-forward folds."""
        fig, ax1 = plt.subplots(figsize=_FIGSIZE_WIDE)
        
        ax2 = ax1.twinx()
        
        folds = fold_metrics["Fold"]
        sharpe = fold_metrics["Sharpe"]
        vol = fold_metrics["Volatility"] * 100  # convert to %
        
        # Bar chart for Sharpe
        bars = ax1.bar(folds, sharpe, alpha=0.7, color="#3498db", label="Sharpe Ratio (LHS)")
        
        # Line plot for Volatility
        line = ax2.plot(folds, vol, color="#e74c3c", marker="o", linewidth=2, label="Volatility % (RHS)")
        
        ax1.set_xlabel("Walk-Forward Fold")
        ax1.set_ylabel("Out-of-Sample Sharpe Ratio")
        ax2.set_ylabel("Out-of-Sample Volatility (%)")
        
        ax1.set_title("Walk-Forward Fold Stability", fontweight="bold")
        
        # Align legends
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", framealpha=0.3)
        
        return self._save(fig, "17_fold_stability.png")

    def plot_regime_entropy(
        self,
        entropy_series: pd.Series,
        regime_timeline: pd.Series,
        regime_labels: Optional[Dict[int, str]] = None,
    ) -> Path:
        """Plot the Shannon entropy of the regime posteriors over time."""
        fig, ax = plt.subplots(figsize=_FIGSIZE_WIDE)
        
        # We can colour the entropy points by the dominant regime
        if isinstance(regime_timeline, pd.Series):
            unique_regimes = sorted(regime_timeline.unique())
        else:
            unique_regimes = sorted(np.unique(regime_timeline))
            
        for regime_id in unique_regimes:
            mask = regime_timeline == regime_id
            lbl = regime_labels.get(regime_id, f"Regime {regime_id}") if regime_labels else f"Regime {regime_id}"
            colour = _REGIME_PALETTE.get(lbl, _DEFAULT_REGIME_COLOURS[regime_id % len(_DEFAULT_REGIME_COLOURS)])
            
            ax.scatter(
                entropy_series[mask].index,
                entropy_series[mask].values,
                c=colour,
                label=lbl,
                alpha=0.5,
                s=10,
                edgecolors="none"
            )
            
        ax.set_title("Regime Classification Entropy (Uncertainty)", fontweight="bold")
        ax.set_ylabel("Shannon Entropy")
        ax.set_xlabel("Date")
        ax.legend(loc="upper left", framealpha=0.3)
        
        return self._save(fig, "18_regime_entropy.png")

    def plot_bootstrap_distribution(
        self,
        strat_metrics: np.ndarray,
        bench_metrics: np.ndarray,
        metric_name: str,
    ) -> Path:
        """Plot the distribution of the bootstrapped metrics."""
        fig, ax = plt.subplots(figsize=_FIGSIZE_SQUARE)
        
        sns.kdeplot(strat_metrics, ax=ax, label="Strategy", color="#3498db", fill=True, alpha=0.5)
        sns.kdeplot(bench_metrics, ax=ax, label="Benchmark", color="#e74c3c", fill=True, alpha=0.5)
        
        ax.axvline(np.mean(strat_metrics), color="#3498db", linestyle="--", alpha=0.8)
        ax.axvline(np.mean(bench_metrics), color="#e74c3c", linestyle="--", alpha=0.8)
        
        ax.set_title(f"Bootstrap Distribution: {metric_name}", fontweight="bold")
        ax.set_xlabel(metric_name)
        ax.set_ylabel("Density")
        ax.legend(loc="best", framealpha=0.3)
        
        return self._save(fig, "19_bootstrap_distribution.png")

    # ------------------------------------------------------------------
    # Pipeline Generation
    # ------------------------------------------------------------------

    def generate_all(
        self,
        prices: pd.DataFrame,
        processed_data,
        wf_result,
        transition_analysis,
        model_selection_result,
        benchmark_returns: Dict[str, pd.Series],
        comparison_df: pd.DataFrame,
        trade_history: pd.DataFrame,
        primary_asset: str,
        regime_labels: Dict[int, str],
    ) -> Dict[str, Path]:
        """Generate all figures and return a name → path mapping."""
        paths: Dict[str, Path] = {}
        log.info("Generating all publication-quality figures …")

        try:
            paths["regime_timeline"] = self.plot_regime_timeline(
                prices=prices,
                regime_timeline=wf_result.regime_timeline,
                primary_asset=primary_asset,
                regime_labels=regime_labels,
            )
        except Exception as e:
            log.warning("regime_timeline failed: %s", e)

        try:
            paths["posterior_probabilities"] = self.plot_posterior_probabilities(
                posterior_probs=wf_result.posterior_probs,
                regime_labels=regime_labels,
                state_sequence=wf_result.regime_timeline.values
            )
        except Exception as e:
            log.warning("posterior_probabilities failed: %s", e)

        try:
            paths["transition_heatmap"] = self.plot_transition_heatmap(
                transition_matrix=transition_analysis.transition_matrix,
            )
        except Exception as e:
            log.warning("transition_heatmap failed: %s", e)

        try:
            paths["stationary_distribution"] = self.plot_stationary_distribution(
                stationary=transition_analysis.stationary_distribution,
                expected_durations=transition_analysis.expected_durations,
            )
        except Exception as e:
            log.warning("stationary_distribution failed: %s", e)

        try:
            paths["weight_evolution"] = self.plot_weight_evolution(
                weight_history=wf_result.weight_history,
            )
        except Exception as e:
            log.warning("weight_evolution failed: %s", e)

        try:
            paths["equity_curves"] = self.plot_equity_curves(
                strategy_returns=wf_result.portfolio_returns,
                benchmark_returns=benchmark_returns,
            )
        except Exception as e:
            log.warning("equity_curves failed: %s", e)

        try:
            paths["rolling_drawdown"] = self.plot_rolling_drawdown(
                strategy_returns=wf_result.portfolio_returns,
                benchmark_returns=benchmark_returns,
            )
        except Exception as e:
            log.warning("rolling_drawdown failed: %s", e)

        try:
            paths["rolling_sharpe"] = self.plot_rolling_sharpe(
                strategy_returns=wf_result.portfolio_returns,
                benchmark_returns=benchmark_returns,
            )
        except Exception as e:
            log.warning("rolling_sharpe failed: %s", e)

        try:
            paths["benchmark_comparison"] = self.plot_benchmark_comparison(
                comparison_df=comparison_df,
            )
        except Exception as e:
            log.warning("benchmark_comparison failed: %s", e)

        try:
            paths["turnover_timeline"] = self.plot_turnover_timeline(
                trade_history=trade_history,
            )
        except Exception as e:
            log.warning("turnover_timeline failed: %s", e)

        try:
            paths["regime_duration_hist"] = self.plot_regime_duration_histogram(
                regime_spans=transition_analysis.regime_spans,
            )
        except Exception as e:
            log.warning("regime_duration_hist failed: %s", e)

        try:
            paths["model_selection"] = self.plot_model_selection(
                selection_summary=model_selection_result.summary,
                recommended_n_states=model_selection_result.recommended_n_states,
            )
        except Exception as e:
            log.warning("model_selection failed: %s", e)

        try:
            paths["correlation_heatmap"] = self.plot_correlation_heatmap(
                returns=processed_data.simple_returns,
            )
        except Exception as e:
            log.warning("correlation_heatmap failed: %s", e)

        log.info("Generated %d figures in %s", len(paths), self.figures_dir)
        return paths

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _save(self, fig: plt.Figure, filename: str) -> Path:
        """Save figure to disk and close it."""
        path = self.figures_dir / filename
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        log.debug("Saved figure: %s", path.name)
        return path

    @staticmethod
    def _build_colour_map(regimes) -> Dict[str, str]:
        """Map regime labels to colours."""
        colour_map: Dict[str, str] = {}
        fallback = _DEFAULT_REGIME_COLOURS
        for i, r in enumerate(regimes):
            colour_map[r] = _REGIME_PALETTE.get(str(r), fallback[i % len(fallback)])
        return colour_map
