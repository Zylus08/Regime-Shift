"""
features/diagnostics.py
=======================
Diagnostic tools for feature engineering and regime separation analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.feature_selection import mutual_info_classif, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

from utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class SeparationResult:
    """
    Container for dimensionality reduction results used to evaluate regime separation.
    """
    pca_2d: pd.DataFrame
    tsne_2d: pd.DataFrame
    explained_variance_ratio: np.ndarray


class RegimeSeparationAnalyzer:
    """
    Analyzes how well the engineered features separate the detected regimes in
    lower-dimensional space.
    """

    def __init__(self, random_seed: int = 42) -> None:
        self.random_seed = random_seed

    def analyze(
        self,
        features: pd.DataFrame,
        state_sequence: np.ndarray,
        subsample: int = 2000,
    ) -> SeparationResult:
        """
        Run PCA and t-SNE on the features, labeled by state.

        Parameters
        ----------
        features : pd.DataFrame
            The feature matrix (N x D).
        state_sequence : np.ndarray
            The corresponding HMM state sequence (N,).
        subsample : int
            Number of points to subsample for t-SNE (t-SNE is O(N^2) normally).

        Returns
        -------
        SeparationResult
        """
        log.info("Running Regime Separation Analysis (PCA & t-SNE) …")
        
        # We need to make sure we don't pass NaNs
        valid_idx = features.dropna().index
        X = features.loc[valid_idx].values
        
        # state_sequence might be longer or shorter if NaNs were dropped.
        # Ensure alignment:
        if len(state_sequence) != len(features):
            raise ValueError("state_sequence and features must have the same length.")
            
        y = state_sequence[features.index.isin(valid_idx)]

        # PCA is fast, run on full dataset
        pca = PCA(n_components=2, random_state=self.random_seed)
        pca_proj = pca.fit_transform(X)
        
        df_pca = pd.DataFrame(
            pca_proj, 
            index=valid_idx, 
            columns=["PC1", "PC2"]
        )
        df_pca["Regime"] = y
        
        # t-SNE is slow, subsample if necessary
        if len(X) > subsample:
            log.info("Subsampling data for t-SNE from %d to %d points.", len(X), subsample)
            np.random.seed(self.random_seed)
            idx = np.random.choice(len(X), size=subsample, replace=False)
            X_tsne = X[idx]
            y_tsne = y[idx]
            valid_idx_tsne = valid_idx[idx]
        else:
            X_tsne = X
            y_tsne = y
            valid_idx_tsne = valid_idx
            
        tsne = TSNE(n_components=2, random_state=self.random_seed, n_jobs=-1)
        tsne_proj = tsne.fit_transform(X_tsne)
        
        df_tsne = pd.DataFrame(
            tsne_proj,
            index=valid_idx_tsne,
            columns=["tSNE1", "tSNE2"]
        )
        df_tsne["Regime"] = y_tsne
        
        log.info("PCA explained variance: %s", pca.explained_variance_ratio_)
        
        return SeparationResult(
            pca_2d=df_pca,
            tsne_2d=df_tsne,
            explained_variance_ratio=pca.explained_variance_ratio_,
        )


@dataclass
class FeatureImportanceResult:
    """
    Container for feature explainability metrics.
    """
    mutual_info: pd.Series
    anova_f: pd.Series
    anova_p: pd.Series
    permutation_importance: pd.Series
    pca_loadings: pd.DataFrame
    combined_rank: pd.Series


class FeatureExplainer:
    """
    Evaluates which features are driving the HMM regime classification using
    information theory, ANOVA, and permutation importance.
    """
    
    def __init__(self, random_seed: int = 42) -> None:
        self.random_seed = random_seed
        
    def explain(
        self,
        features: pd.DataFrame,
        state_sequence: np.ndarray,
    ) -> FeatureImportanceResult:
        """
        Compute feature importance metrics.
        """
        log.info("Running Feature Explainability Analysis …")
        
        valid_idx = features.dropna().index
        X = features.loc[valid_idx]
        y = state_sequence[features.index.isin(valid_idx)]
        feature_names = X.columns
        
        # 1. Mutual Information
        mi = mutual_info_classif(X.values, y, random_state=self.random_seed)
        mi_series = pd.Series(mi, index=feature_names, name="Mutual_Information")
        
        # 2. ANOVA F-statistic
        f_stat, p_val = f_classif(X.values, y)
        anova_f_series = pd.Series(f_stat, index=feature_names, name="ANOVA_F")
        anova_p_series = pd.Series(p_val, index=feature_names, name="ANOVA_p")
        
        # 3. Random Forest Permutation Importance (proxy for HMM non-linear importance)
        rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=self.random_seed, n_jobs=-1)
        rf.fit(X.values, y)
        perm_res = permutation_importance(rf, X.values, y, n_repeats=5, random_state=self.random_seed, n_jobs=-1)
        perm_series = pd.Series(perm_res.importances_mean, index=feature_names, name="Permutation_Importance")
        
        # 4. PCA Loadings
        pca = PCA(n_components=2, random_state=self.random_seed)
        pca.fit(X.values)
        loadings = pd.DataFrame(
            pca.components_.T,
            columns=["PC1", "PC2"],
            index=feature_names
        )
        
        # 5. Combined Ranking (Borda count style)
        rank_mi = mi_series.rank(ascending=False)
        rank_anova = anova_f_series.rank(ascending=False)
        rank_perm = perm_series.rank(ascending=False)
        
        combined = (rank_mi + rank_anova + rank_perm) / 3.0
        combined_rank = combined.sort_values(ascending=True)
        
        log.info("Top 3 most important features: %s", ", ".join(combined_rank.index[:3]))
        
        return FeatureImportanceResult(
            mutual_info=mi_series.sort_values(ascending=False),
            anova_f=anova_f_series.sort_values(ascending=False),
            anova_p=anova_p_series,
            permutation_importance=perm_series.sort_values(ascending=False),
            pca_loadings=loadings,
            combined_rank=combined_rank
        )


@dataclass
class CorrelationResult:
    """
    Container for feature correlation audit.
    """
    pearson: pd.DataFrame
    spearman: pd.DataFrame
    vif: pd.Series


class CorrelationAuditor:
    """
    Audits feature correlations and multicollinearity.
    """
    
    def audit(self, features: pd.DataFrame) -> CorrelationResult:
        log.info("Running Feature Correlation Audit …")
        valid_idx = features.dropna().index
        X = features.loc[valid_idx]
        
        pearson = X.corr(method="pearson")
        spearman = X.corr(method="spearman")
        
        # Calculate VIF
        try:
            from statsmodels.stats.outliers_influence import variance_inflation_factor
            vif_data = []
            X_vals = X.values
            for i in range(X.shape[1]):
                # Add small noise to avoid singular matrix if features are perfectly collinear
                vif = variance_inflation_factor(X_vals + np.random.normal(0, 1e-8, X_vals.shape), i)
                vif_data.append(vif)
            vif_series = pd.Series(vif_data, index=X.columns, name="VIF")
        except ImportError:
            log.warning("statsmodels not installed, skipping VIF computation.")
            vif_series = pd.Series(np.nan, index=X.columns, name="VIF")
            
        log.info("Correlation Audit complete. Max VIF: %.2f", vif_series.max())
        
        return CorrelationResult(
            pearson=pearson,
            spearman=spearman,
            vif=vif_series
        )
