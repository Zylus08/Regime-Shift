"""
metrics/bootstrap.py
====================
Block bootstrap statistical testing for strategy performance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from scipy import stats

from utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class BootstrapResult:
    """
    Container for bootstrap statistical testing.
    """
    metric_name: str
    strategy_mean: float
    benchmark_mean: float
    strategy_ci: Tuple[float, float]
    benchmark_ci: Tuple[float, float]
    p_value: float  # H0: strategy <= benchmark
    outperformance_prob: float
    strat_metrics: np.ndarray
    bench_metrics: np.ndarray


class BootstrapEvaluator:
    """
    Evaluates strategy robustness using circular block bootstrapping.
    """
    
    def __init__(
        self,
        n_bootstraps: int = 1000,
        block_size: int = 21,  # roughly one month
        random_seed: int = 42,
    ) -> None:
        self.n_bootstraps = n_bootstraps
        self.block_size = block_size
        self.random_seed = random_seed
        self.rng = np.random.default_rng(random_seed)

    def evaluate(
        self,
        strategy_returns: pd.Series,
        benchmark_returns: pd.Series,
        metric_fn: callable,
        metric_name: str = "Sharpe Ratio",
    ) -> BootstrapResult:
        """
        Compute bootstrap confidence intervals and outperformance p-value.
        
        Parameters
        ----------
        strategy_returns : pd.Series
            Daily returns of the strategy.
        benchmark_returns : pd.Series
            Daily returns of the benchmark.
        metric_fn : callable
            Function taking a return array and returning a float metric.
        metric_name : str
            Name of the metric for reporting.
            
        Returns
        -------
        BootstrapResult
        """
        log.info("Running block bootstrap for %s (n=%d, block=%d) …", metric_name, self.n_bootstraps, self.block_size)
        
        # Align series
        df = pd.concat([strategy_returns, benchmark_returns], axis=1).dropna()
        strat_vals = df.iloc[:, 0].values
        bench_vals = df.iloc[:, 1].values
        
        n_obs = len(strat_vals)
        n_blocks = int(np.ceil(n_obs / self.block_size))
        
        strat_metrics = np.zeros(self.n_bootstraps)
        bench_metrics = np.zeros(self.n_bootstraps)
        
        for i in range(self.n_bootstraps):
            # Circular block bootstrap indices
            start_indices = self.rng.integers(0, n_obs, size=n_blocks)
            
            boot_idx = np.concatenate([
                np.arange(start, start + self.block_size) % n_obs 
                for start in start_indices
            ])[:n_obs]
            
            strat_boot = strat_vals[boot_idx]
            bench_boot = bench_vals[boot_idx]
            
            strat_metrics[i] = metric_fn(pd.Series(strat_boot))
            bench_metrics[i] = metric_fn(pd.Series(bench_boot))
            
        # Actual values
        strat_actual = metric_fn(pd.Series(strat_vals))
        bench_actual = metric_fn(pd.Series(bench_vals))
        
        # CIs
        strat_ci = (float(np.percentile(strat_metrics, 2.5)), float(np.percentile(strat_metrics, 97.5)))
        bench_ci = (float(np.percentile(bench_metrics, 2.5)), float(np.percentile(bench_metrics, 97.5)))
        
        # p-value for H0: strat <= bench
        diffs = strat_metrics - bench_metrics
        p_val = float(np.mean(diffs <= 0))
        out_prob = float(np.mean(diffs > 0))
        
        log.info("Bootstrap %s: Strat=%.3f [%.3f, %.3f] | Bench=%.3f [%.3f, %.3f]", 
                 metric_name, strat_actual, strat_ci[0], strat_ci[1],
                 bench_actual, bench_ci[0], bench_ci[1])
        log.info("Outperformance Prob = %.1f%% (p-val = %.3f)", out_prob * 100, p_val)
        
        return BootstrapResult(
            metric_name=metric_name,
            strategy_mean=strat_actual,
            benchmark_mean=bench_actual,
            strategy_ci=strat_ci,
            benchmark_ci=bench_ci,
            p_value=p_val,
            outperformance_prob=out_prob,
            strat_metrics=strat_metrics,
            bench_metrics=bench_metrics
        )
