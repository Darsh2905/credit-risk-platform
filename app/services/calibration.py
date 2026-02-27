"""
Probability Calibration for Credit Risk Models.
Ensures predicted probabilities match actual default rates.
"""

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss
import matplotlib.pyplot as plt
from pathlib import Path


class ProbabilityCalibrator:
    """
    Calibrates model probabilities using two methods:
    
    1. Platt Scaling (sigmoid) — fits a logistic curve to the predictions.
       Best when the model's probabilities are off by a consistent stretch.
    
    2. Isotonic Regression — fits a non-parametric monotonic function.
       More flexible, but needs more data to avoid overfitting.
    
    Why calibrate?
    A model might output 0.4, but if only 25% of borrowers at that score
    actually default, the probability is misleading. Banks use these numbers
    to calculate dollar losses — they MUST be accurate.
    """

    def __init__(self):
        self.calibrated_models = {}
        self.plot_dir = Path("notebooks/plots")
        self.plot_dir.mkdir(parents=True, exist_ok=True)

    def calibrate_model(self, model, X_train, y_train, model_name: str, method: str = 'isotonic'):
        """
        Calibrate a model using cross-validation.
        
        Args:
            model: trained sklearn model
            X_train: training features
            y_train: training labels
            model_name: name for storage
            method: 'sigmoid' (Platt) or 'isotonic'
        """
        print(f"\nCalibrating {model_name} with {method} method...")

        calibrated = CalibratedClassifierCV(
            estimator=model,
            method=method,
            cv=5  # 5-fold cross-validation for calibration
        )
        calibrated.fit(X_train, y_train)

        self.calibrated_models[model_name] = calibrated
        print(f"  {model_name} calibrated.")

        return calibrated

    def evaluate_calibration(self, model, calibrated_model, X_test, y_test, model_name: str):
        """
        Compare calibration before and after.
        
        Brier Score measures probability accuracy (lower = better):
        - 0.0 = perfect probabilities
        - 0.25 = random guessing on balanced classes
        """
        # Before calibration
        y_prob_raw = model.predict_proba(X_test)[:, 1]
        brier_raw = brier_score_loss(y_test, y_prob_raw)

        # After calibration
        y_prob_cal = calibrated_model.predict_proba(X_test)[:, 1]
        brier_cal = brier_score_loss(y_test, y_prob_cal)

        improvement = ((brier_raw - brier_cal) / brier_raw) * 100

        print(f"\n  {model_name} Calibration Results:")
        print(f"    Brier Score (before): {brier_raw:.4f}")
        print(f"    Brier Score (after):  {brier_cal:.4f}")
        print(f"    Improvement:          {improvement:.1f}%")

        return {
            'brier_raw': brier_raw,
            'brier_calibrated': brier_cal,
            'improvement_pct': improvement,
            'y_prob_raw': y_prob_raw,
            'y_prob_calibrated': y_prob_cal,
        }

    def plot_calibration_curves(self, results: dict, y_test):
        """
        Plot calibration curves — the key diagnostic.
        
        A perfectly calibrated model follows the diagonal:
        - If it says 30% default, 30% actually default
        - If it says 70% default, 70% actually default
        
        Curves above the diagonal = model underestimates risk
        Curves below the diagonal = model overestimates risk
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        for idx, (model_name, result) in enumerate(results.items()):
            ax = axes[idx]

            # Raw calibration curve
            fraction_raw, mean_predicted_raw = calibration_curve(
                y_test, result['y_prob_raw'], n_bins=10, strategy='uniform'
            )
            ax.plot(mean_predicted_raw, fraction_raw,
                    marker='s', linewidth=2, color='salmon',
                    label=f"Before (Brier={result['brier_raw']:.4f})")

            # Calibrated curve
            fraction_cal, mean_predicted_cal = calibration_curve(
                y_test, result['y_prob_calibrated'], n_bins=10, strategy='uniform'
            )
            ax.plot(mean_predicted_cal, fraction_cal,
                    marker='o', linewidth=2, color='steelblue',
                    label=f"After (Brier={result['brier_calibrated']:.4f})")

            # Perfect calibration line
            ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Perfect Calibration')

            ax.set_title(f'{model_name}', fontsize=12, fontweight='bold')
            ax.set_xlabel('Mean Predicted Probability')
            ax.set_ylabel('Fraction of Positives (Actual)')
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)

        plt.suptitle('Calibration Curves — Before vs After',
                      fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.plot_dir / '10_calibration_curves.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("Saved: 10_calibration_curves.png")

    def plot_probability_distributions(self, results: dict):
        """
        Plot how predicted probabilities are distributed.
        
        A good model should spread predictions across the range,
        not cluster everything around one value.
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 5))

        for idx, (model_name, result) in enumerate(results.items()):
            ax = axes[idx]

            ax.hist(result['y_prob_raw'], bins=50, alpha=0.5,
                    color='salmon', label='Before Calibration', density=True)
            ax.hist(result['y_prob_calibrated'], bins=50, alpha=0.5,
                    color='steelblue', label='After Calibration', density=True)

            ax.set_title(f'{model_name}', fontsize=12, fontweight='bold')
            ax.set_xlabel('Predicted Default Probability')
            ax.set_ylabel('Density')
            ax.legend(fontsize=9)

        plt.suptitle('Probability Distribution — Before vs After Calibration',
                      fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.plot_dir / '11_probability_distributions.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("Saved: 11_probability_distributions.png")