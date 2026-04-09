"""
LASSO Logistic Regression Baseline (Phase 2.6 Enhancement).

Advantages over Random Forest:
1. Automatic feature selection (L1 regularization drives coefficients to zero)
2. Interpretable coefficients (clinical collaborators can understand)
3. Calibrated probabilities (important for clinical decision-making)
4. Less prone to overfitting on small datasets (n<100)

Use Cases:
- Primary baseline when n_subjects < 100
- Feature discovery: which features matter most?
- Sanity check: if LASSO ≈ RF, RF is not overfitting
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.metrics import roc_auc_score, roc_curve, classification_report
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass


@dataclass
class LASSOResults:
    """Results from LASSO baseline evaluation."""
    cv_auc_mean: float
    cv_auc_std: float
    cv_accuracy_mean: float
    cv_accuracy_std: float
    selected_features: List[str]  # Features with non-zero coefficients
    coefficients: Dict[str, float]  # Feature -> coefficient
    optimal_alpha: float  # Best regularization strength
    num_features_selected: int


class LASSOBaseline:
    """
    LASSO (L1-Regularized) Logistic Regression for Cognitive Health Classification.

    Uses Cross-Validated LASSO to:
    1. Automatically select most predictive features
    2. Provide interpretable linear model
    3. Avoid overfitting on small clinical datasets

    Example:
        >>> lasso = LASSOBaseline()
        >>> results = lasso.fit_and_evaluate(X_train, y_train)
        >>> print(f"Selected {results.num_features_selected} features")
        >>> print(f"Top 3: {results.selected_features[:3]}")
    """

    def __init__(
        self,
        cv: int = 5,
        max_iter: int = 10000,
        random_state: int = 42
    ):
        """
        Args:
            cv: Number of cross-validation folds for alpha selection
            max_iter: Maximum iterations for optimization
            random_state: Random seed for reproducibility
        """
        self.cv = cv
        self.max_iter = max_iter
        self.random_state = random_state

        # Model components
        self.scaler = StandardScaler()  # LASSO requires standardization
        self.model = None
        self.feature_names = None

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        """
        Fit LASSO model with cross-validated regularization strength.

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Labels (n_samples,)

        Notes:
            Uses LogisticRegressionCV to automatically select best alpha
            via cross-validation. Tests alphas from 10^-4 to 10^2.
        """
        self.feature_names = list(X.columns)

        # Standardize features (critical for LASSO!)
        X_scaled = self.scaler.fit_transform(X)

        # Fit LASSO with cross-validated alpha selection
        # C = 1/alpha in sklearn (smaller C = stronger regularization)
        self.model = LogisticRegressionCV(
            penalty='l1',
            solver='saga',  # Only solver supporting L1
            Cs=np.logspace(-4, 2, 20),  # Test 20 alpha values
            cv=self.cv,
            max_iter=self.max_iter,
            random_state=self.random_state,
            scoring='roc_auc',
            n_jobs=-1  # Parallel CV
        )

        self.model.fit(X_scaled, y)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict class probabilities.

        Args:
            X: Feature matrix

        Returns:
            (n_samples, 2) array of [P(healthy), P(impaired)]
        """
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class labels (0 or 1)."""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def get_coefficients(self) -> Dict[str, float]:
        """
        Get feature coefficients.

        Returns:
            Dict mapping feature_name -> coefficient

        Notes:
            - Positive coefficient: feature increases P(impaired)
            - Negative coefficient: feature decreases P(impaired)
            - Coefficient = 0: feature excluded by LASSO
        """
        coefs = self.model.coef_[0]  # Shape: (n_features,)
        return {
            name: float(coef)
            for name, coef in zip(self.feature_names, coefs)
        }

    def get_selected_features(self, threshold: float = 1e-5) -> List[str]:
        """
        Get features with non-zero coefficients.

        Args:
            threshold: Minimum |coefficient| to consider non-zero

        Returns:
            List of selected feature names, sorted by |coefficient|
        """
        coefs = self.get_coefficients()
        selected = {
            name: coef
            for name, coef in coefs.items()
            if abs(coef) > threshold
        }

        # Sort by absolute coefficient (importance)
        return sorted(selected.keys(), key=lambda k: abs(selected[k]), reverse=True)

    def fit_and_evaluate(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        cv: Optional[int] = None,
        verbose: bool = True
    ) -> LASSOResults:
        """
        Fit model and perform cross-validation evaluation.

        Args:
            X: Feature matrix
            y: Labels
            cv: Number of CV folds (uses self.cv if None)
            verbose: Print detailed report

        Returns:
            LASSOResults with performance metrics and selected features
        """
        if cv is None:
            cv = self.cv

        # Fit model on full dataset
        self.fit(X, y)

        # Cross-validation evaluation (using same CV strategy as fitting)
        X_scaled = self.scaler.transform(X)

        cv_strategy = StratifiedKFold(
            n_splits=cv,
            shuffle=True,
            random_state=self.random_state
        )

        # Compute CV metrics
        auc_scores = cross_val_score(
            self.model, X_scaled, y,
            cv=cv_strategy, scoring='roc_auc'
        )

        acc_scores = cross_val_score(
            self.model, X_scaled, y,
            cv=cv_strategy, scoring='accuracy'
        )

        # Get selected features
        selected_features = self.get_selected_features()
        coefficients = self.get_coefficients()

        # Optimal regularization strength
        optimal_C = self.model.C_[0]
        optimal_alpha = 1.0 / optimal_C

        results = LASSOResults(
            cv_auc_mean=float(np.mean(auc_scores)),
            cv_auc_std=float(np.std(auc_scores)),
            cv_accuracy_mean=float(np.mean(acc_scores)),
            cv_accuracy_std=float(np.std(acc_scores)),
            selected_features=selected_features,
            coefficients=coefficients,
            optimal_alpha=optimal_alpha,
            num_features_selected=len(selected_features)
        )

        if verbose:
            print("\n" + "="*70)
            print("LASSO LOGISTIC REGRESSION BASELINE")
            print("="*70)

            print(f"\n--- Cross-Validation Results (k={cv}) ---")
            print(f"AUC:      {results.cv_auc_mean:.3f} ± {results.cv_auc_std:.3f}")
            print(f"Accuracy: {results.cv_accuracy_mean:.3f} ± {results.cv_accuracy_std:.3f}")

            print(f"\n--- Feature Selection ---")
            print(f"Total features: {len(self.feature_names)}")
            print(f"Selected features: {results.num_features_selected}")
            print(f"Optimal alpha (regularization): {results.optimal_alpha:.4f}")

            print(f"\n--- Top 10 Features (by |coefficient|) ---")
            for i, feat in enumerate(selected_features[:10], 1):
                coef = coefficients[feat]
                direction = "↑ Impaired" if coef > 0 else "↓ Healthy"
                print(f"{i:2d}. {feat:30s} {coef:+.4f}  {direction}")

            if len(selected_features) < len(self.feature_names):
                excluded = set(self.feature_names) - set(selected_features)
                print(f"\n--- Excluded Features ({len(excluded)}) ---")
                print(f"LASSO set coefficients to zero for: {', '.join(list(excluded)[:5])}")
                if len(excluded) > 5:
                    print(f"... and {len(excluded) - 5} more")

            print("="*70)

        return results

    def plot_feature_importance(
        self,
        top_n: int = 15,
        save_path: Optional[str] = None
    ):
        """
        Visualize feature coefficients (importance + direction).

        Args:
            top_n: Number of top features to show
            save_path: Optional path to save figure
        """
        import matplotlib.pyplot as plt

        coefs = self.get_coefficients()

        # Sort by absolute value
        sorted_features = sorted(
            coefs.items(),
            key=lambda x: abs(x[1]),
            reverse=True
        )[:top_n]

        names, values = zip(*sorted_features)

        # Plot horizontal bar chart
        fig, ax = plt.subplots(figsize=(10, 6))

        colors = ['red' if v > 0 else 'blue' for v in values]
        ax.barh(range(len(names)), values, color=colors, alpha=0.7)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names)
        ax.set_xlabel('LASSO Coefficient')
        ax.set_title(f'Top {top_n} Features by LASSO Importance')
        ax.axvline(0, color='black', linewidth=0.8, linestyle='--')
        ax.grid(axis='x', alpha=0.3)

        # Legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='red', alpha=0.7, label='Increases P(Impaired)'),
            Patch(facecolor='blue', alpha=0.7, label='Decreases P(Impaired)')
        ]
        ax.legend(handles=legend_elements, loc='lower right')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved feature importance plot: {save_path}")

        return fig


def compare_lasso_vs_rf(
    lasso_results: LASSOResults,
    rf_results: Dict[str, float],
    verbose: bool = True
) -> Dict[str, str]:
    """
    Compare LASSO and Random Forest performance.

    Args:
        lasso_results: Results from LASSOBaseline.fit_and_evaluate()
        rf_results: Results from RandomForestBaseline.evaluate()
        verbose: Print comparison report

    Returns:
        Dict with comparison verdict

    Interpretation:
    - If LASSO ≈ RF: Simple linear model sufficient, RF not overfitting
    - If RF >> LASSO: Non-linear patterns exist, OR RF is overfitting
    - If LASSO > RF: Possible RF misconfiguration (check hyperparameters)
    """
    lasso_auc = lasso_results.cv_auc_mean
    rf_auc = rf_results['auc_mean']

    diff = rf_auc - lasso_auc
    percent_diff = (diff / lasso_auc) * 100 if lasso_auc > 0 else 0

    if abs(diff) < 0.05:
        verdict = "EQUIVALENT"
        interpretation = "Simple linear model is sufficient. RF not overfitting."
    elif diff > 0.1:
        verdict = "RF BETTER"
        interpretation = "Non-linear patterns detected OR RF overfitting. Check with test set."
    elif diff < -0.05:
        verdict = "LASSO BETTER"
        interpretation = "Unexpected. Check RF hyperparameters or class imbalance."
    else:
        verdict = "LASSO SLIGHTLY BETTER"
        interpretation = "Linear model preferred (simpler + interpretable)."

    comparison = {
        'verdict': verdict,
        'interpretation': interpretation,
        'auc_difference': diff,
        'percent_difference': percent_diff
    }

    if verbose:
        print("\n" + "="*70)
        print("LASSO vs RANDOM FOREST COMPARISON")
        print("="*70)
        print(f"LASSO AUC:  {lasso_auc:.3f} ± {lasso_results.cv_auc_std:.3f}")
        print(f"RF AUC:     {rf_auc:.3f} ± {rf_results['auc_std']:.3f}")
        print(f"Difference: {diff:+.3f} ({percent_diff:+.1f}%)")
        print(f"\nVerdict: {verdict}")
        print(f"Interpretation: {interpretation}")
        print("="*70)

    return comparison
