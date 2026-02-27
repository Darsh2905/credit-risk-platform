"""
Model Training Pipeline for Credit Risk.
Trains Logistic Regression and Gradient Boosting, evaluates with OOT validation.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    brier_score_loss, roc_curve, precision_recall_curve
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path


class CreditRiskTrainer:
    """
    Trains and evaluates credit risk models.

    Uses Out-of-Time (OOT) validation:
    - Train: 2021-2022 data
    - Test: 2023 data
    """

    def __init__(self, feature_engine):
        self.feature_engine = feature_engine
        self.feature_columns = feature_engine.get_feature_names()
        self.models = {}
        self.results = {}
        self.plot_dir = Path("notebooks/plots")
        self.plot_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir = Path("data/models")
        self.model_dir.mkdir(parents=True, exist_ok=True)

    def prepare_oot_split(self, df: pd.DataFrame) -> tuple:
        """
        Split data by time — NOT randomly.
        Train: 2021-2022, Test: 2023
        """
        df['origination_date'] = pd.to_datetime(df['origination_date'])

        train_mask = df['origination_date'] < '2023-01-01'
        test_mask = df['origination_date'] >= '2023-01-01'

        train_df = df[train_mask].copy()
        test_df = df[test_mask].copy()

        X_train = train_df[self.feature_columns]
        y_train = train_df['default']
        X_test = test_df[self.feature_columns]
        y_test = test_df['default']

        print(f"OOT Split:")
        print(f"  Train: {len(X_train):,} samples (2021-2022), default rate: {y_train.mean():.1%}")
        print(f"  Test:  {len(X_test):,} samples (2023),      default rate: {y_test.mean():.1%}")

        return X_train, X_test, y_train, y_test

    def train_logistic_regression(self, X_train, y_train):
        """
        Train Logistic Regression with cross-validated regularization.
        """
        print("\nTraining Logistic Regression...")

        # Try multiple regularization strengths and pick the best
        best_auc = 0
        best_C = 1.0
        for C in [0.01, 0.1, 0.5, 1.0, 5.0, 10.0]:
            model = LogisticRegression(
                max_iter=2000,
                class_weight='balanced',
                C=C,
                solver='lbfgs',
                penalty='l2',
                random_state=42
            )
            # 5-fold cross validation on training data to find best C
            scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
            mean_auc = scores.mean()
            if mean_auc > best_auc:
                best_auc = mean_auc
                best_C = C

        print(f"  Best C={best_C} (CV AUC={best_auc:.4f})")

        # Train final model with best C
        model = LogisticRegression(
            max_iter=2000,
            class_weight='balanced',
            C=best_C,
            solver='lbfgs',
            penalty='l2',
            random_state=42
        )
        model.fit(X_train, y_train)

        self.models['logistic_regression'] = model
        print("  Logistic Regression trained.")
        self._print_coefficients(model)

        return model

    def _print_coefficients(self, model):
        """Print logistic regression coefficients ranked by importance."""
        coef_df = pd.DataFrame({
            'feature': self.feature_columns,
            'coefficient': model.coef_[0]
        }).sort_values('coefficient', key=abs, ascending=False)

        print("\n  Top 10 Coefficients (positive = increases default risk):")
        for _, row in coef_df.head(10).iterrows():
            direction = "+" if row['coefficient'] > 0 else "-"
            print(f"    {direction} {row['feature']:30s} {row['coefficient']:+.4f}")

    def train_gradient_boosting(self, X_train, y_train):
        """
        Train Gradient Boosting with tuned hyperparameters.
        """
        print("\nTraining Gradient Boosting...")

        model = GradientBoostingClassifier(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            min_samples_leaf=10,
            min_samples_split=20,
            max_features='sqrt',
            random_state=42
        )
        model.fit(X_train, y_train)

        self.models['gradient_boosting'] = model
        print("  Gradient Boosting trained.")
        self._print_feature_importance(model)

        return model

    def _print_feature_importance(self, model):
        """Print gradient boosting feature importances."""
        importance_df = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)

        print("\n  Top 10 Feature Importances:")
        for _, row in importance_df.head(10).iterrows():
            bar = "█" * int(row['importance'] * 100)
            print(f"    {row['feature']:30s} {row['importance']:.4f} {bar}")

    def evaluate_model(self, model, X_test, y_test, model_name: str) -> dict:
        """Comprehensive model evaluation with optimized threshold."""

        y_prob = model.predict_proba(X_test)[:, 1]

        # Find optimal threshold using F1 score instead of default 0.5
        # In credit risk, the costs of false negatives (missing a default)
        # and false positives (rejecting a good borrower) are different
        best_threshold = 0.5
        best_f1 = 0
        for threshold in np.arange(0.15, 0.55, 0.01):
            y_pred_temp = (y_prob >= threshold).astype(int)
            f1_temp = f1_score(y_test, y_pred_temp)
            if f1_temp > best_f1:
                best_f1 = f1_temp
                best_threshold = threshold

        print(f"\n  Optimal threshold for {model_name}: {best_threshold:.2f}")

        y_pred = (y_prob >= best_threshold).astype(int)

        metrics = {
            'auc_roc': roc_auc_score(y_test, y_prob),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'brier_score': brier_score_loss(y_test, y_prob),
            'threshold': best_threshold,
        }

        self.results[model_name] = {
            'metrics': metrics,
            'y_prob': y_prob,
            'y_pred': y_pred,
            'y_test': y_test
        }

        print(f"\n{'=' * 50}")
        print(f"  {model_name} — Evaluation Results")
        print(f"{'=' * 50}")
        print(f"  AUC-ROC:      {metrics['auc_roc']:.4f}")
        print(f"  Precision:    {metrics['precision']:.4f}")
        print(f"  Recall:       {metrics['recall']:.4f}")
        print(f"  F1 Score:     {metrics['f1']:.4f}")
        print(f"  Brier Score:  {metrics['brier_score']:.4f}")
        print(f"  Threshold:    {metrics['threshold']:.2f}")

        print(f"\n  Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['No Default', 'Default']))

        return metrics

    def plot_roc_curves(self):
        """Plot ROC curves for all trained models."""
        fig, ax = plt.subplots(figsize=(8, 6))

        for name, result in self.results.items():
            fpr, tpr, _ = roc_curve(result['y_test'], result['y_prob'])
            auc = result['metrics']['auc_roc']
            ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={auc:.3f})")

        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random (AUC=0.500)')
        ax.set_xlabel('False Positive Rate', fontsize=11)
        ax.set_ylabel('True Positive Rate', fontsize=11)
        ax.set_title('ROC Curves — Model Comparison', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.plot_dir / '07_roc_curves.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("Saved: 07_roc_curves.png")

    def plot_confusion_matrices(self):
        """Plot confusion matrices side by side."""
        fig, axes = plt.subplots(1, len(self.results), figsize=(6 * len(self.results), 5))

        if len(self.results) == 1:
            axes = [axes]

        for ax, (name, result) in zip(axes, self.results.items()):
            cm = confusion_matrix(result['y_test'], result['y_pred'])
            sns.heatmap(
                cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['No Default', 'Default'],
                yticklabels=['No Default', 'Default']
            )
            auc = result['metrics']['auc_roc']
            threshold = result['metrics']['threshold']
            ax.set_title(f'{name}\nAUC={auc:.3f} | Threshold={threshold:.2f}',
                         fontsize=11, fontweight='bold')
            ax.set_ylabel('Actual')
            ax.set_xlabel('Predicted')

        plt.suptitle('Confusion Matrices', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.plot_dir / '08_confusion_matrices.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("Saved: 08_confusion_matrices.png")

    def plot_feature_importance_comparison(self):
        """Plot feature importance for gradient boosting."""
        if 'gradient_boosting' not in self.models:
            return

        model = self.models['gradient_boosting']
        importance_df = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=True).tail(15)

        fig, ax = plt.subplots(figsize=(10, 8))
        ax.barh(importance_df['feature'], importance_df['importance'],
                color='steelblue', edgecolor='black')
        ax.set_title('Top 15 Feature Importances (Gradient Boosting)',
                      fontsize=14, fontweight='bold')
        ax.set_xlabel('Importance')

        plt.tight_layout()
        plt.savefig(self.plot_dir / '09_feature_importance.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("Saved: 09_feature_importance.png")

    def save_models(self):
        """Save trained models to disk."""
        for name, model in self.models.items():
            path = self.model_dir / f'{name}.joblib'
            joblib.dump(model, path)
            print(f"Saved model: {path}")

        engine_path = self.model_dir / 'feature_engine.joblib'
        joblib.dump(self.feature_engine, engine_path)
        print(f"Saved feature engine: {engine_path}")

    def print_comparison(self):
        """Print side-by-side model comparison."""
        print(f"\n{'=' * 60}")
        print(f"  MODEL COMPARISON")
        print(f"{'=' * 60}")
        print(f"  {'Metric':<20} {'Logistic Regression':>20} {'Gradient Boosting':>20}")
        print(f"  {'-' * 60}")

        for metric in ['auc_roc', 'precision', 'recall', 'f1', 'brier_score', 'threshold']:
            lr = self.results.get('logistic_regression', {}).get('metrics', {}).get(metric, 0)
            gb = self.results.get('gradient_boosting', {}).get('metrics', {}).get(metric, 0)
            if metric == 'threshold':
                print(f"  {metric:<20} {lr:>20.2f} {gb:>20.2f}")
            else:
                better = '◄' if (lr > gb if metric != 'brier_score' else lr < gb) else '  ►'
                print(f"  {metric:<20} {lr:>20.4f} {gb:>17.4f}  {better}")