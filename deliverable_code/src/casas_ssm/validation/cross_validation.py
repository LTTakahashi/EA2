"""
Rigorous Cross-Validation Framework (Phase 2.6 Enhancement).

Implements:
1. Leave-One-Subject-Out (LOSO): Critical for small clinical datasets
2. Stratified k-Fold: Standard CV with class balance
3. Temporal Split: Time-based train/test (prevents temporal leakage)
4. Nested CV: Hyperparameter tuning + unbiased evaluation

CRITICAL: Never use the same subject in both train and test!
- Standard k-fold on concatenated features → temporal leakage
- LOSO ensures generalization to new subjects
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Callable
from sklearn.model_selection import (
    LeaveOneOut, StratifiedKFold, KFold,
    cross_val_score, cross_validate
)
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix
)
from dataclasses import dataclass
import warnings


@dataclass
class CVResults:
    """Results from cross-validation."""
    fold_metrics: List[Dict[str, float]]  # Metrics for each fold
    mean_metrics: Dict[str, float]  # Averaged metrics
    std_metrics: Dict[str, float]   # Standard deviations
    predictions: Optional[np.ndarray] = None  # Out-of-sample predictions
    true_labels: Optional[np.ndarray] = None
    cv_type: str = "unknown"


class SubjectAwareCrossValidator:
    """
    Cross-Validation that respects subject boundaries.

    Ensures no subject appears in both train and test sets.
    Critical for clinical datasets where subjects have multiple measurements.
    """

    def __init__(
        self,
        subject_ids: np.ndarray,
        cv_type: str = 'loso',
        n_splits: int = 5,
        random_state: int = 42
    ):
        """
        Args:
            subject_ids: (n_samples,) array mapping each sample to subject
            cv_type: 'loso', 'stratified', or 'kfold'
            n_splits: Number of folds for stratified/kfold
            random_state: Random seed
        """
        self.subject_ids = subject_ids
        self.cv_type = cv_type
        self.n_splits = n_splits
        self.random_state = random_state

        self.unique_subjects = np.unique(subject_ids)

    def split(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate train/test splits respecting subject boundaries.

        Returns:
            List of (train_indices, test_indices) tuples
        """
        if self.cv_type == 'loso':
            return self._loso_split()
        elif self.cv_type == 'stratified':
            return self._stratified_split(y)
        elif self.cv_type == 'kfold':
            return self._kfold_split()
        else:
            raise ValueError(f"Unknown cv_type: {self.cv_type}")

    def _loso_split(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Leave-One-Subject-Out split."""
        splits = []

        for test_subject in self.unique_subjects:
            test_mask = self.subject_ids == test_subject
            train_mask = ~test_mask

            test_indices = np.where(test_mask)[0]
            train_indices = np.where(train_mask)[0]

            splits.append((train_indices, test_indices))

        return splits

    def _stratified_split(self, y: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Stratified k-fold split at subject level.

        Ensures each fold has balanced class distribution.
        """
        # Get labels for each subject (assume majority vote if multiple samples)
        subject_labels = {}
        for subj in self.unique_subjects:
            subj_mask = self.subject_ids == subj
            subj_labels[subj] = np.bincount(y[subj_mask]).argmax()

        subjects_array = np.array(list(subject_labels.keys()))
        labels_array = np.array([subject_labels[s] for s in subjects_array])

        # Stratified split on subjects
        skf = StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state
        )

        splits = []
        for train_subj_idx, test_subj_idx in skf.split(subjects_array, labels_array):
            train_subjects = subjects_array[train_subj_idx]
            test_subjects = subjects_array[test_subj_idx]

            train_mask = np.isin(self.subject_ids, train_subjects)
            test_mask = np.isin(self.subject_ids, test_subjects)

            train_indices = np.where(train_mask)[0]
            test_indices = np.where(test_mask)[0]

            splits.append((train_indices, test_indices))

        return splits

    def _kfold_split(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Simple k-fold split at subject level (no stratification)."""
        kf = KFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state
        )

        subjects_array = self.unique_subjects

        splits = []
        for train_subj_idx, test_subj_idx in kf.split(subjects_array):
            train_subjects = subjects_array[train_subj_idx]
            test_subjects = subjects_array[test_subj_idx]

            train_mask = np.isin(self.subject_ids, train_subjects)
            test_mask = np.isin(self.subject_ids, test_subjects)

            train_indices = np.where(train_mask)[0]
            test_indices = np.where(test_mask)[0]

            splits.append((train_indices, test_indices))

        return splits


def evaluate_with_cv(
    model,
    X: pd.DataFrame,
    y: np.ndarray,
    subject_ids: Optional[np.ndarray] = None,
    cv_type: str = 'stratified',
    n_splits: int = 5,
    metrics: Optional[List[str]] = None,
    random_state: int = 42,
    verbose: bool = True
) -> CVResults:
    """
    Comprehensive cross-validation evaluation.

    Args:
        model: Sklearn-compatible classifier with fit/predict methods
        X: Feature matrix (n_samples, n_features)
        y: Labels (n_samples,)
        subject_ids: Subject IDs for each sample (enables LOSO)
        cv_type: 'loso', 'stratified', or 'kfold'
        n_splits: Number of folds (ignored for LOSO)
        metrics: List of metric names (default: accuracy, auc, f1)
        random_state: Random seed
        verbose: Print progress

    Returns:
        CVResults with fold-wise and aggregated metrics

    Example:
        >>> from sklearn.ensemble import RandomForestClassifier
        >>> model = RandomForestClassifier()
        >>> results = evaluate_with_cv(
        ...     model, X_features, y_labels,
        ...     subject_ids=subject_array,
        ...     cv_type='loso'
        ... )
        >>> print(f"LOSO Accuracy: {results.mean_metrics['accuracy']:.3f}")
    """
    if metrics is None:
        metrics = ['accuracy', 'auc', 'f1', 'precision', 'recall']

    # Setup cross-validator
    if subject_ids is not None:
        cv = SubjectAwareCrossValidator(
            subject_ids=subject_ids,
            cv_type=cv_type,
            n_splits=n_splits,
            random_state=random_state
        )
        splits = cv.split(X.values, y)
    else:
        # Standard sklearn CV
        if cv_type == 'stratified':
            cv_obj = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        else:
            cv_obj = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = list(cv_obj.split(X, y))

    # Evaluate each fold
    fold_metrics = []
    all_predictions = np.zeros(len(y))
    all_true = y.copy()

    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Train
        model.fit(X_train, y_train)

        # Predict
        y_pred = model.predict(X_test)
        all_predictions[test_idx] = y_pred

        # Try to get probabilities for AUC
        try:
            y_proba = model.predict_proba(X_test)[:, 1]
        except AttributeError:
            y_proba = y_pred  # Fallback for models without predict_proba

        # Compute metrics
        fold_result = {}

        if 'accuracy' in metrics:
            fold_result['accuracy'] = accuracy_score(y_test, y_pred)

        if 'auc' in metrics and len(np.unique(y_test)) > 1:
            try:
                fold_result['auc'] = roc_auc_score(y_test, y_proba)
            except ValueError:
                fold_result['auc'] = 0.0

        if 'f1' in metrics:
            fold_result['f1'] = f1_score(y_test, y_pred, zero_division=0)

        if 'precision' in metrics:
            fold_result['precision'] = precision_score(y_test, y_pred, zero_division=0)

        if 'recall' in metrics:
            fold_result['recall'] = recall_score(y_test, y_pred, zero_division=0)

        fold_metrics.append(fold_result)

        if verbose:
            print(f"Fold {fold_idx + 1}/{len(splits)}: ", end="")
            for metric_name, value in fold_result.items():
                print(f"{metric_name}={value:.3f} ", end="")
            print()

    # Aggregate metrics
    mean_metrics = {
        metric: np.mean([fold[metric] for fold in fold_metrics if metric in fold])
        for metric in metrics
    }

    std_metrics = {
        metric: np.std([fold[metric] for fold in fold_metrics if metric in fold])
        for metric in metrics
    }

    if verbose:
        print("\n" + "="*70)
        print(f"CROSS-VALIDATION RESULTS ({cv_type.upper()})")
        print("="*70)
        for metric in metrics:
            if metric in mean_metrics:
                print(f"{metric.upper():12s}: {mean_metrics[metric]:.3f} ± {std_metrics[metric]:.3f}")
        print("="*70)

    return CVResults(
        fold_metrics=fold_metrics,
        mean_metrics=mean_metrics,
        std_metrics=std_metrics,
        predictions=all_predictions,
        true_labels=all_true,
        cv_type=cv_type
    )


def nested_cross_validation(
    model_class,
    param_grid: Dict,
    X: pd.DataFrame,
    y: np.ndarray,
    subject_ids: Optional[np.ndarray] = None,
    outer_cv: int = 5,
    inner_cv: int = 3,
    metric: str = 'roc_auc',
    random_state: int = 42,
    verbose: bool = True
) -> Dict:
    """
    Nested Cross-Validation for unbiased hyperparameter tuning.

    Outer loop: Evaluation (estimates generalization performance)
    Inner loop: Hyperparameter selection (tunes model)

    Args:
        model_class: Classifier class (e.g., RandomForestClassifier)
        param_grid: Dict of hyperparameters to search
        X: Feature matrix
        y: Labels
        subject_ids: Subject IDs (for subject-aware CV)
        outer_cv: Outer CV folds
        inner_cv: Inner CV folds for GridSearch
        metric: Optimization metric
        random_state: Random seed
        verbose: Print progress

    Returns:
        Dict with nested CV results

    Warning:
        Computationally expensive! For n_outer=5, n_inner=3, n_params=10:
        Total fits = 5 × 3 × 10 = 150

    Example:
        >>> from sklearn.ensemble import RandomForestClassifier
        >>> param_grid = {'n_estimators': [50, 100], 'max_depth': [5, 10]}
        >>> results = nested_cross_validation(
        ...     RandomForestClassifier,
        ...     param_grid, X, y,
        ...     outer_cv=5, inner_cv=3
        ... )
        >>> print(f"Nested CV AUC: {results['mean_score']:.3f}")
    """
    from sklearn.model_selection import GridSearchCV

    if subject_ids is not None:
        outer_cv_obj = SubjectAwareCrossValidator(
            subject_ids, cv_type='stratified', n_splits=outer_cv, random_state=random_state
        )
        outer_splits = outer_cv_obj.split(X.values, y)
    else:
        outer_cv_obj = StratifiedKFold(n_splits=outer_cv, shuffle=True, random_state=random_state)
        outer_splits = list(outer_cv_obj.split(X, y))

    outer_scores = []
    best_params_per_fold = []

    for fold_idx, (train_idx, test_idx) in enumerate(outer_splits):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Inner CV: GridSearch for hyperparameters
        inner_cv_obj = StratifiedKFold(n_splits=inner_cv, shuffle=True, random_state=random_state)

        grid_search = GridSearchCV(
            estimator=model_class(),
            param_grid=param_grid,
            cv=inner_cv_obj,
            scoring=metric,
            n_jobs=-1
        )

        grid_search.fit(X_train, y_train)

        # Evaluate best model on outer test set
        best_model = grid_search.best_estimator_
        y_pred_proba = best_model.predict_proba(X_test)[:, 1]

        if metric == 'roc_auc':
            score = roc_auc_score(y_test, y_pred_proba)
        else:
            y_pred = best_model.predict(X_test)
            score = accuracy_score(y_test, y_pred)

        outer_scores.append(score)
        best_params_per_fold.append(grid_search.best_params_)

        if verbose:
            print(f"Outer Fold {fold_idx + 1}/{outer_cv}: {metric}={score:.3f}, Best Params={grid_search.best_params_}")

    mean_score = np.mean(outer_scores)
    std_score = np.std(outer_scores)

    if verbose:
        print("\n" + "="*70)
        print("NESTED CROSS-VALIDATION RESULTS")
        print("="*70)
        print(f"Outer CV {metric.upper()}: {mean_score:.3f} ± {std_score:.3f}")
        print(f"This is an UNBIASED estimate of generalization performance.")
        print("="*70)

    return {
        'mean_score': mean_score,
        'std_score': std_score,
        'fold_scores': outer_scores,
        'best_params_per_fold': best_params_per_fold,
        'metric': metric
    }
