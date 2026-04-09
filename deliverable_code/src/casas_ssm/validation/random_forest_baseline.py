import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score
from typing import List, Dict

class RandomForestBaseline:
    """
    Random Forest Baseline for Diagnostic Classification.
    """
    
    def __init__(self, n_estimators=100, max_depth=None):
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators, 
            max_depth=max_depth, 
            random_state=42
        )
        
    def train(self, X: pd.DataFrame, y: pd.Series):
        """Trains the model."""
        self.clf.fit(X, y)
        
    def evaluate(self, X: pd.DataFrame, y: pd.Series, cv=5) -> Dict[str, float]:
        """
        Evaluates the model using Cross-Validation.
        
        Returns:
            Dict with 'auc_mean', 'auc_std', 'accuracy_mean', 'accuracy_std'
        """
        cv_strategy = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        
        # AUC
        try:
            auc_scores = cross_val_score(self.clf, X, y, cv=cv_strategy, scoring='roc_auc')
            auc_mean = auc_scores.mean()
            auc_std = auc_scores.std()
        except ValueError:
            # Handle case with only one class
            auc_mean = 0.0
            auc_std = 0.0
            
        # Accuracy
        acc_scores = cross_val_score(self.clf, X, y, cv=cv_strategy, scoring='accuracy')
        
        return {
            'auc_mean': auc_mean,
            'auc_std': auc_std,
            'accuracy_mean': acc_scores.mean(),
            'accuracy_std': acc_scores.std()
        }
    
    def feature_importance(self, feature_names: List[str]) -> pd.Series:
        """Returns feature importances."""
        return pd.Series(self.clf.feature_importances_, index=feature_names).sort_values(ascending=False)
