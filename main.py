"""
main.py
=======
RegimeShift — Command-Line Entry Point

Usage
-----
    python main.py                          # Full pipeline
    python main.py --phase data             # Data download only
    python main.py --phase features         # Data + features
    python main.py --phase model_select     # Data + features + model selection
    python main.py --phase full             # Equivalent to default
    python main.py --force-download         # Re-download from Yahoo Finance
    python main.py --config config/settings.yaml
    python main.py --no-report              # Skip report generation
    python main.py --dry-run                # Validate config only

Pipeline Stages
---------------
    1. Load configuration
    2. Seed random state
    3. Download and preprocess market data
    4. Compute features
    5. HMM model selection (AIC/BIC grid)
    6. Fit optimal HMM on full training set
    7. Regime characterisation and labelling
    8. Transition analysis
    9. Walk-forward validation
    10. Benchmark computation
    11. Performance comparison
    12. Visualisation
    13. Research report generation

All intermediate results are logged.  Critical failures raise exceptions.
Non-critical failures (e.g. a single plot) are logged as warnings.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# ── Bootstrap logging first ────────────────────────────────────────────────
from utils.logger import get_logger, setup_logging

setup_logging()
log = get_logger("regimeshift.main")


def load_config(config_path: str) -> dict:
    """Load and validate the master configuration file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    log.info("Configuration loaded from: %s", path)
    return config


def run_pipeline(config: dict, args: argparse.Namespace) -> None:
    """
    Execute the full RegimeShift pipeline.

    Parameters
    ----------
    config : dict
        Master configuration dictionary.
    args : argparse.Namespace
        Parsed CLI arguments.
    """
    from utils.seed import set_global_seed
    from data.loader import MarketDataLoader
    from data.preprocessor import DataPreprocessor
    from features.market_features import MarketFeatureBuilder
    from features.feature_pipeline import FeaturePipeline
    from models.hmm_model import GaussianHMMModel
    from models.model_selection import HMMModelSelector, HMMStabilityAnalyzer
    from regimes.classifier import RegimeClassifier
    from regimes.regime_statistics import RegimeStatisticsEstimator
    from regimes.transition_analysis import TransitionAnalyser
    from portfolio.constraints import PortfolioConstraints
    from portfolio.optimizer import MeanVarianceOptimizer
    from portfolio.allocator import RegimeAllocator
    from execution.rebalance import RebalanceEngine
    from validation.walk_forward import WalkForwardValidator
    from metrics.performance import PerformanceAnalyser, compute_benchmarks
    from visualization.plots import RegimePlotter
    from reports.generator import ResearchReportGenerator

    t_start = time.time()
    phase = args.phase

    # ── 1. Resolve paths ───────────────────────────────────────────────
    project_root = Path(__file__).parent
    paths_cfg = config.get("paths", {})

    cache_dir = project_root / paths_cfg.get("data_cache", "data/cache")
    models_dir = project_root / paths_cfg.get("models_dir", "models/saved")
    reports_dir = project_root / paths_cfg.get("reports_dir", "reports")
    figures_dir = project_root / paths_cfg.get("figures_dir", "reports/figures")
    results_dir = project_root / paths_cfg.get("results_dir", "reports/results")

    for d in [cache_dir, models_dir, reports_dir, figures_dir, results_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # ── 2. Seed random state ───────────────────────────────────────────
    seed = config.get("experiment", {}).get("random_seed", 42)
    set_global_seed(seed)
    log.info("Random seed: %d", seed)

    # ── 3. Data ────────────────────────────────────────────────────────
    log.info("=== Phase 1: Data Engineering ===")
    assets_cfg = config["assets"]
    data_cfg = config["data"]

    loader = MarketDataLoader(
        tickers=assets_cfg["tickers"],
        names=assets_cfg["names"],
        start_date=data_cfg["start_date"],
        end_date=data_cfg.get("end_date"),
        cache_dir=cache_dir,
        max_consecutive_fills=data_cfg.get("max_consecutive_fills", 5),
    )
    raw_data = loader.load(force_download=args.force_download)

    preprocessor = DataPreprocessor(
        min_obs_required=data_cfg.get("min_obs_required", 252),
    )
    processed = preprocessor.process(raw_data)

    log.info(
        "Data ready: %d assets, %d trading days (%s -- %s)",
        len(processed.assets),
        len(processed.log_returns),
        processed.start_date.date(),
        processed.end_date.date(),
    )

    if phase == "data":
        log.info("Phase 'data' complete. Exiting.")
        return

    # ── 4. Features ────────────────────────────────────────────────────
    log.info("=== Phase 2: Feature Engineering ===")
    feat_cfg = config["features"]

    builder = MarketFeatureBuilder(
        short_window=feat_cfg.get("short_window", 5),
        medium_window=feat_cfg.get("medium_window", 21),
        long_window=feat_cfg.get("long_window", 63),
        momentum_window=feat_cfg.get("momentum_window", 252),
        momentum_skip=feat_cfg.get("momentum_skip", 21),
        atr_window=feat_cfg.get("atr_window", 14),
        drawdown_window=feat_cfg.get("drawdown_window", 63),
        sharpe_window=feat_cfg.get("sharpe_window", 63),
        corr_window=feat_cfg.get("corr_window", 21),
        skew_window=feat_cfg.get("skew_window", 63),
        kurt_window=feat_cfg.get("kurt_window", 63),
        trend_window=feat_cfg.get("trend_window", 14),
        vol_of_vol_window=feat_cfg.get("vol_of_vol_window", 21),
        primary_equity=assets_cfg.get("primary_equity"),
    )

    pipeline_template = FeaturePipeline(
        builder=builder,
        scaler_name=feat_cfg.get("scaler", "standard"),
        drop_na=feat_cfg.get("drop_na", True),
    )

    # Full-sample features for model selection (no train/test split here)
    full_features = pipeline_template.fit_transform(
        processed.log_returns, processed.prices
    )
    log.info(
        "Feature matrix: %d × %d", full_features.shape[0], full_features.shape[1]
    )

    if phase == "features":
        log.info("Phase 'features' complete. Exiting.")
        return

    # ── 5. Model Selection ─────────────────────────────────────────────
    log.info("=== Phase 3: HMM Model Selection (AIC/BIC) ===")
    hmm_cfg = config["hmm"]

    selector = HMMModelSelector(
        n_states_grid=hmm_cfg.get("n_states_grid", [2, 3, 4, 5]),
        covariance_type=hmm_cfg.get("covariance_type", "full"),
        n_iter=hmm_cfg.get("n_iter", 300),
        tol=hmm_cfg.get("tol", 1e-4),
        n_restarts=hmm_cfg.get("n_restarts", 10),
        random_seed=seed,
        criterion=hmm_cfg.get("selection_criterion", "bic"),
    )
    model_selection_result = selector.select(full_features)

    # Save selection summary
    sel_path = results_dir / "model_selection.csv"
    model_selection_result.summary.to_csv(sel_path, index=False)
    log.info("Model selection results saved: %s", sel_path)

    # Phase 1.1: HMM Stability Analysis
    log.info("=== Phase 3.1: HMM Stability Verification ===")
    analyzer = HMMStabilityAnalyzer(
        n_states=model_selection_result.recommended_n_states,
        covariance_type=hmm_cfg.get("covariance_type", "full"),
        n_iter=hmm_cfg.get("n_iter", 300),
        tol=hmm_cfg.get("tol", 1e-4),
        n_runs=20,
        random_seed=seed,
    )
    stability = analyzer.analyze(full_features)
    
    pd.DataFrame({
        "run": range(1, analyzer.n_runs + 1),
        "converged": stability.converged,
        "log_likelihood": stability.log_likelihoods
    }).to_csv(results_dir / "hmm_stability.csv", index=False)

    if phase == "model_select":
        log.info("Phase 'model_select' complete. Exiting.")
        return

    # ── 6. Full-sample HMM inference (for analysis and report) ─────────
    log.info("=== Phase 4-5: Regime Characterisation & Transition Analysis ===")
    optimal_n_states = model_selection_result.recommended_n_states
    best_model = model_selection_result.best_model

    # Predict on full sample for analysis
    full_hmm_result = best_model.predict(full_features)

    # Regime statistics
    rs_cfg = config.get("regime_stats", {})
    stats_estimator = RegimeStatisticsEstimator(
        covariance_estimator=rs_cfg.get("covariance_estimator", "ledoit_wolf"),
        annualization_factor=rs_cfg.get("annualization_factor", 252),
        min_obs_per_regime=rs_cfg.get("min_obs_per_regime", 30),
    )
    regime_stats = stats_estimator.estimate(
        full_hmm_result,
        processed.simple_returns.reindex(full_features.index)
    )

    # Classify
    classifier = RegimeClassifier(
        primary_equity=assets_cfg.get("primary_equity"),
    )
    classification = classifier.classify(regime_stats)
    regime_stats.regime_labels = classification.labels

    log.info("Regime labels assigned: %s", classification.labels)
    
    # Phase 2: Regime Uncertainty Analysis
    from regimes.diagnostics import RegimeUncertaintyAnalyzer
    uncertainty_analyzer = RegimeUncertaintyAnalyzer()
    uncertainty_res = uncertainty_analyzer.analyze(full_hmm_result)
    pd.DataFrame({
        "entropy": uncertainty_res.entropy,
        "confidence": uncertainty_res.confidence
    }).to_csv(results_dir / "regime_uncertainty.csv")

    # Phase 4: Regime Separation Analysis
    from features.diagnostics import RegimeSeparationAnalyzer
    separation_analyzer = RegimeSeparationAnalyzer(random_seed=seed)
    separation_res = separation_analyzer.analyze(
        features=full_features, 
        state_sequence=full_hmm_result.state_sequence
    )
    separation_res.pca_2d.to_csv(results_dir / "regime_pca.csv")
    separation_res.tsne_2d.to_csv(results_dir / "regime_tsne.csv")

    # Phase 5: Feature Explainability
    log.info("=== Phase 5: Feature Explainability ===")
    from features.diagnostics import FeatureExplainer
    explainer = FeatureExplainer(random_seed=seed)
    feature_importance_res = explainer.explain(
        features=full_features,
        state_sequence=full_hmm_result.state_sequence
    )
    feature_importance_res.combined_rank.to_frame("Rank").to_csv(results_dir / "feature_importance.csv")

    # Phase 9: Feature Correlation Audit
    log.info("=== Phase 9: Feature Correlation Audit ===")
    from features.diagnostics import CorrelationAuditor
    corr_auditor = CorrelationAuditor()
    corr_res = corr_auditor.audit(full_features)
    corr_res.pearson.to_csv(results_dir / "feature_pearson_corr.csv")
    corr_res.spearman.to_csv(results_dir / "feature_spearman_corr.csv")
    corr_res.vif.to_frame("VIF").to_csv(results_dir / "feature_vif.csv")

    # Transition analysis
    analyser = TransitionAnalyser()
    transition = analyser.analyse(full_hmm_result, classification.labels)

    # Save transition matrix
    tm_path = results_dir / "transition_matrix.csv"
    transition.transition_matrix.to_csv(tm_path)

    # ── 7. Walk-Forward Validation ─────────────────────────────────────
    log.info("=== Phase 10: Walk-Forward Validation ===")
    port_cfg = config["portfolio"]
    alloc_cfg = config.get("allocation", {})
    exec_cfg = config["execution"]
    wf_cfg = config["walk_forward"]

    constraints = PortfolioConstraints(
        min_weight=port_cfg.get("min_weight", 0.0),
        max_weight=port_cfg.get("max_weight", 1.0),
        max_single_asset=port_cfg.get("max_single_asset", 0.70),
        risk_aversion=port_cfg.get("risk_aversion", 1.0),
        turnover_penalty=port_cfg.get("turnover_penalty", 0.5),
        l2_regularization=port_cfg.get("l2_regularization", 1e-4),
    )

    optimizer = MeanVarianceOptimizer(
        constraints=constraints,
        solver=port_cfg.get("solver", "CLARABEL"),
        verbose=port_cfg.get("solver_verbose", False),
    )

    allocator = RegimeAllocator(
        optimizer=optimizer,
        mode=alloc_cfg.get("mode", "probabilistic"),
        prob_threshold=alloc_cfg.get("prob_threshold", 0.05),
    )

    rebalance_engine = RebalanceEngine(
        transaction_cost_bps=exec_cfg.get("transaction_cost_bps", 7),
        drift_threshold=exec_cfg.get("drift_threshold", 0.05),
        min_rebalance_days=exec_cfg.get("min_rebalance_days", 5),
    )

    hmm_config = {
        "n_states": optimal_n_states,
        "covariance_type": hmm_cfg.get("covariance_type", "full"),
        "n_iter": hmm_cfg.get("n_iter", 300),
        "tol": hmm_cfg.get("tol", 1e-4),
        "n_restarts": hmm_cfg.get("n_restarts", 10),
        "random_seed": seed,
    }

    validator = WalkForwardValidator(
        feature_pipeline=pipeline_template,
        hmm_config=hmm_config,
        stats_estimator=stats_estimator,
        classifier=classifier,
        allocator=allocator,
        rebalance_engine=rebalance_engine,
        train_years=wf_cfg.get("train_years", 2),
        test_months=wf_cfg.get("test_months", 6),
        step_months=wf_cfg.get("step_months", 3),
        expanding=wf_cfg.get("expanding", False),
    )

    wf_result = validator.run(processed)

    # Aggregate trade history across folds
    all_trade_records = []
    for fold in wf_result.fold_results:
        # Re-run fold engine history is embedded in the validator
        pass
    trade_history = rebalance_engine.history.to_dataframe()

    # Save portfolio returns
    ret_path = results_dir / "portfolio_returns.csv"
    wf_result.portfolio_returns.to_csv(ret_path)
    wf_result.weight_history.to_csv(results_dir / "weight_history.csv")
    
    # Phase 8: Walk-Forward Diagnostics
    log.info("=== Phase 10.1: Walk-Forward Diagnostics ===")
    fold_metrics = []
    for fold in wf_result.fold_results:
        ret = fold.portfolio_returns
        cagr = (1 + ret).prod() ** (252 / max(len(ret), 1)) - 1
        vol = ret.std() * np.sqrt(252)
        sharpe = cagr / (vol + 1e-10)
        fold_metrics.append({
            "Fold": fold.fold_id,
            "Train_Start": fold.train_start.date(),
            "Test_Start": fold.test_start.date(),
            "Test_End": fold.test_end.date(),
            "CAGR": cagr,
            "Volatility": vol,
            "Sharpe": sharpe,
            "Turnover": fold.total_turnover,
            "N_States": fold.hmm_n_states
        })
    df_folds = pd.DataFrame(fold_metrics)
    df_folds.to_csv(results_dir / "fold_metrics.csv", index=False)

    # ── 8. Benchmarks ──────────────────────────────────────────────────
    log.info("=== Phase 11: Benchmarks ===")
    bench_cfg = config.get("benchmarks", {})
    analyser_perf = PerformanceAnalyser(risk_free_rate=0.0)

    # Align benchmarks to WF result dates
    bench_returns = compute_benchmarks(
        processed_data=processed,
        analyser=analyser_perf,
        enable_equal_weight=bench_cfg.get("equal_weight", True),
        enable_sixty_forty=bench_cfg.get("sixty_forty", True),
        enable_buy_hold=bench_cfg.get("buy_hold_equity", True),
        enable_risk_parity=bench_cfg.get("risk_parity", True),
    )

    # Align to strategy dates
    wf_dates = wf_result.portfolio_returns.index
    bench_aligned = {
        k: v.reindex(wf_dates) for k, v in bench_returns.items()
    }

    # ── 9. Performance comparison ──────────────────────────────────────
    log.info("=== Phase 12: Performance Metrics ===")
    all_returns = {"RegimeShift": wf_result.portfolio_returns}
    all_returns.update(bench_aligned)
    comparison_df = analyser_perf.compare(all_returns)

    # Save comparison
    comp_path = results_dir / "performance_comparison.csv"
    comparison_df.to_csv(comp_path)
    log.info("\n%s", comparison_df.to_string())

    # Phase 7: Bootstrap Statistical Testing
    log.info("=== Phase 12.1: Bootstrap Statistical Testing ===")
    from metrics.bootstrap import BootstrapEvaluator
    
    boot_evaluator = BootstrapEvaluator(random_seed=seed)
    
    # We will test Strategy vs Buy & Hold Equity using Sharpe Ratio
    def sharpe_fn(r: pd.Series) -> float:
        ann_vol = r.std() * np.sqrt(252)
        cagr = (1 + r).prod() ** (252 / max(len(r), 1)) - 1
        return float(cagr / ann_vol) if ann_vol > 0 else 0.0

    if "Buy & Hold Equity" in bench_aligned:
        boot_res = boot_evaluator.evaluate(
            strategy_returns=wf_result.portfolio_returns,
            benchmark_returns=bench_aligned["Buy & Hold Equity"],
            metric_fn=sharpe_fn,
            metric_name="Sharpe Ratio"
        )
        
        pd.DataFrame({
            "Metric": [boot_res.metric_name],
            "Strategy_Mean": [boot_res.strategy_mean],
            "Benchmark_Mean": [boot_res.benchmark_mean],
            "Strategy_CI_Lower": [boot_res.strategy_ci[0]],
            "Strategy_CI_Upper": [boot_res.strategy_ci[1]],
            "Benchmark_CI_Lower": [boot_res.benchmark_ci[0]],
            "Benchmark_CI_Upper": [boot_res.benchmark_ci[1]],
            "p_value": [boot_res.p_value],
            "Outperformance_Prob": [boot_res.outperformance_prob],
        }).to_csv(results_dir / "bootstrap_significance.csv", index=False)

    # ── 10. Visualisation ──────────────────────────────────────────────
    if not args.no_plots:
        log.info("=== Phase 13: Visualisation ===")
        plotter = RegimePlotter(figures_dir=figures_dir)
        figure_paths = plotter.generate_all(
            prices=processed.prices,
            processed_data=processed,
            wf_result=wf_result,
            transition_analysis=transition,
            model_selection_result=model_selection_result,
            benchmark_returns=bench_aligned,
            comparison_df=comparison_df,
            trade_history=trade_history,
            primary_asset=assets_cfg["names"].get(
                assets_cfg.get("primary_equity", ""),
                processed.assets[0],
            ),
            regime_labels=classification.labels,
        )
        
        # New plots for V2.1
        try:
            figure_paths["regime_separation_pca"] = plotter.plot_regime_separation(
                separation_res.pca_2d, "pca", classification.labels
            )
            figure_paths["regime_separation_tsne"] = plotter.plot_regime_separation(
                separation_res.tsne_2d, "tsne", classification.labels
            )
            figure_paths["feature_distributions"] = plotter.plot_feature_distributions(
                full_features, full_hmm_result.state_sequence, classification.labels
            )
            figure_paths["feature_importance"] = plotter.plot_feature_importance(
                feature_importance_res.combined_rank
            )
            figure_paths["fold_stability"] = plotter.plot_fold_stability(
                df_folds
            )
            figure_paths["regime_entropy"] = plotter.plot_regime_entropy(
                uncertainty_res.entropy,
                full_hmm_result.state_sequence,
                classification.labels
            )
            if "Buy & Hold Equity" in bench_aligned:
                figure_paths["bootstrap_distribution"] = plotter.plot_bootstrap_distribution(
                    boot_res.strat_metrics,
                    boot_res.bench_metrics,
                    boot_res.metric_name
                )
        except Exception as e:
            log.warning("Failed to generate V2.1 separation/distribution plots: %s", e)

    else:
        figure_paths = {}
        log.info("Skipping visualisation (--no-plots).")

    # ── 11. Research Report ────────────────────────────────────────────
    if not args.no_report:
        log.info("=== Phase 14: Research Report ===")
        reporter = ResearchReportGenerator(
            reports_dir=reports_dir,
            figures_dir=figures_dir,
            config=config,
        )
        report_path = reporter.generate(
            processed_data=processed,
            model_selection_result=model_selection_result,
            transition_analysis=transition,
            regime_stats_result=regime_stats,
            wf_result=wf_result,
            comparison_df=comparison_df,
            figure_paths=figure_paths,
            trade_history=trade_history,
        )
        log.info("Research report: %s", report_path)
    else:
        log.info("Skipping report generation (--no-report).")

    elapsed = time.time() - t_start
    log.info("=== RegimeShift pipeline complete in %.1f seconds ===", elapsed)
    log.info("Outputs:")
    log.info("  Results:  %s", results_dir)
    log.info("  Figures:  %s", figures_dir)
    log.info("  Report:   %s", reports_dir / "research_report.md")
    log.info("  Log:      %s", reports_dir / "regimeshift.log")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        prog="regimeshift",
        description=(
            "RegimeShift: HMM-based Market Regime Detection "
            "and Dynamic Asset Allocation"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--config",
        default="config/settings.yaml",
        help="Path to settings YAML (default: config/settings.yaml)",
    )
    parser.add_argument(
        "--phase",
        choices=["data", "features", "model_select", "full"],
        default="full",
        help=(
            "Pipeline phase to run and exit after: "
            "data | features | model_select | full (default: full)"
        ),
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Ignore cached data and re-download from Yahoo Finance.",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="Skip research report generation.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip figure generation (faster dry runs).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load and validate configuration only. Do not run the pipeline.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    log.info("=" * 60)
    log.info(" RegimeShift — Institutional HMM Portfolio Framework")
    log.info("=" * 60)

    try:
        config = load_config(args.config)
    except FileNotFoundError as e:
        log.critical("Configuration error: %s", e)
        sys.exit(1)

    if args.dry_run:
        log.info("Dry-run: configuration loaded successfully.")
        log.info("Experiment: %s", config.get("experiment", {}).get("name", "N/A"))
        log.info("Assets: %s", config.get("assets", {}).get("tickers", []))
        log.info("No pipeline stages will execute.")
        return

    try:
        run_pipeline(config, args)
    except KeyboardInterrupt:
        log.warning("Pipeline interrupted by user.")
        sys.exit(130)
    except Exception as exc:
        log.critical(
            "Pipeline failed with unhandled exception: %s", exc, exc_info=True
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
