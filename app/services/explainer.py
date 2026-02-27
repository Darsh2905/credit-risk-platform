"""
SHAP-based Model Explainability for Credit Risk.
Explains WHY the model made each prediction.
"""

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from pathlib import Path


class RiskExplainer:
    """
    Uses SHAP (SHapley Additive exPlanations) to explain predictions.
    
    SHAP comes from game theory. It answers:
    "How much did each feature contribute to THIS specific prediction?"
    
    For example, for a borrower with 40% default probability:
    - credit_score=580 pushed it UP by +12%
    - income=90000 pushed it DOWN by -8%
    - dti_ratio=0.45 pushed it UP by +15%
    - ... etc
    
    This is legally required in many jurisdictions — if you deny
    someone a loan, you must explain why.
    """

    def __init__(self, model, feature_names: list):
        self.model = model
        self.feature_names = feature_names
        self.explainer = None
        self.shap_values = None
        self.plot_dir = Path("notebooks/plots")
        self.plot_dir.mkdir(parents=True, exist_ok=True)

    def fit(self, X_train: pd.DataFrame):
        """
        Create the SHAP explainer using a background sample.
        
        We use a sample of 100 rows as the 'background' dataset.
        SHAP compares each prediction against this background
        to determine feature contributions.
        """
        print("Fitting SHAP explainer...")

        # Use a sample for speed — 100 rows is standard
        background = X_train.sample(n=min(100, len(X_train)), random_state=42)

        # TreeExplainer is fast for tree-based models
        # For logistic regression, we use KernelExplainer
        model_type = type(self.model).__name__

        if 'GradientBoosting' in model_type or 'XGB' in model_type:
            self.explainer = shap.TreeExplainer(self.model)
            print("  Using TreeExplainer (optimized for tree models)")
        else:
            self.explainer = shap.LinearExplainer(self.model, background)
            print("  Using LinearExplainer (optimized for linear models)")

        print("  SHAP explainer ready.")

    def explain_dataset(self, X: pd.DataFrame):
        """
        Compute SHAP values for an entire dataset.
        Returns the SHAP values matrix.
        """
        print(f"Computing SHAP values for {len(X)} samples...")
        self.shap_values = self.explainer.shap_values(X)

        # For binary classification, some explainers return a list [class_0, class_1]
        if isinstance(self.shap_values, list):
            self.shap_values = self.shap_values[1]  # take the default class

        print(f"  SHAP values shape: {self.shap_values.shape}")
        return self.shap_values

    def explain_single(self, X_single: pd.DataFrame, borrower_id: str = "Borrower"):
        """
        Explain a single prediction — what drove this specific score.
        
        This is what you'd show a loan officer:
        "Here's why this borrower got a 35% default probability"
        """
        shap_vals = self.explainer.shap_values(X_single)

        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]

        # Get predicted probability
        prob = self.model.predict_proba(X_single)[:, 1][0]

        # Create explanation dataframe
        explanation = pd.DataFrame({
            'feature': self.feature_names,
            'feature_value': X_single.iloc[0].values,
            'shap_value': shap_vals[0]
        }).sort_values('shap_value', key=abs, ascending=False)

        print(f"\n  {borrower_id} — Predicted Default Probability: {prob:.1%}")
        print(f"  {'Feature':<30} {'Value':>10} {'SHAP Impact':>12}")
        print(f"  {'-' * 55}")

        for _, row in explanation.head(8).iterrows():
            direction = "▲ RISK" if row['shap_value'] > 0 else "▼ safe"
            print(f"  {row['feature']:<30} {row['feature_value']:>10.3f} "
                  f"{row['shap_value']:>+10.4f}  {direction}")

        return explanation, prob

    def plot_global_importance(self, X: pd.DataFrame):
        """
        Bar plot of mean absolute SHAP values.
        Shows which features matter MOST across all predictions.
        """
        if self.shap_values is None:
            self.explain_dataset(X)

        fig, ax = plt.subplots(figsize=(10, 8))

        mean_shap = np.abs(self.shap_values).mean(axis=0)
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'mean_shap': mean_shap
        }).sort_values('mean_shap', ascending=True).tail(15)

        ax.barh(importance_df['feature'], importance_df['mean_shap'],
                color='steelblue', edgecolor='black')
        ax.set_title('Global Feature Importance (Mean |SHAP|)',
                      fontsize=14, fontweight='bold')
        ax.set_xlabel('Mean |SHAP Value|')

        plt.tight_layout()
        plt.savefig(self.plot_dir / '12_shap_global_importance.png',
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("Saved: 12_shap_global_importance.png")

    def plot_beeswarm(self, X: pd.DataFrame):
        """
        Beeswarm plot — the signature SHAP visualization.
        
        Each dot is one borrower. Position on x-axis shows impact.
        Color shows feature value (red=high, blue=low).
        
        This single plot tells the whole story of your model.
        """
        if self.shap_values is None:
            self.explain_dataset(X)

        fig, ax = plt.subplots(figsize=(12, 8))
        shap.summary_plot(
            self.shap_values, X,
            feature_names=self.feature_names,
            show=False, max_display=15
        )
        plt.title('SHAP Beeswarm Plot — Feature Impact on Default Prediction',
                   fontsize=13, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.plot_dir / '13_shap_beeswarm.png',
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("Saved: 13_shap_beeswarm.png")

    def plot_single_explanation(self, X_single: pd.DataFrame, borrower_id: str = "Borrower"):
        """
        Waterfall plot for a single borrower — shows how each feature
        pushed the prediction from the base rate to the final score.
        """
        shap_vals = self.explainer.shap_values(X_single)

        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]

        fig, ax = plt.subplots(figsize=(10, 6))

        explanation = pd.DataFrame({
            'feature': self.feature_names,
            'shap_value': shap_vals[0]
        }).sort_values('shap_value', key=abs, ascending=True).tail(10)

        colors = ['salmon' if v > 0 else 'steelblue' for v in explanation['shap_value']]
        ax.barh(explanation['feature'], explanation['shap_value'],
                color=colors, edgecolor='black')
        ax.set_title(f'{borrower_id} — What Drove This Prediction',
                      fontsize=13, fontweight='bold')
        ax.set_xlabel('SHAP Value (positive = increases default risk)')
        ax.axvline(x=0, color='black', linewidth=0.5)

        plt.tight_layout()
        plt.savefig(self.plot_dir / f'14_shap_{borrower_id.lower().replace(" ", "_")}.png',
                    dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: 14_shap_{borrower_id.lower().replace(' ', '_')}.png")