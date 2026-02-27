"""
Step 5: Probability Calibration + SHAP Explainability
"""
import numpy as np

import pandas as pd
import joblib
import sys
sys.path.append('.')

from app.services.feature_engine import FeatureEngine
from app.models.trainer import CreditRiskTrainer
from app.services.calibration import ProbabilityCalibrator
from app.services.explainer import RiskExplainer

# --- Load data and prepare ---
print("=" * 60)
print("STEP 5: CALIBRATION + EXPLAINABILITY")
print("=" * 60)

df = pd.read_csv("data/credit_risk_data.csv")

engine = FeatureEngine()
df_transformed = engine.fit_transform(df)

trainer = CreditRiskTrainer(engine)
X_train, X_test, y_train, y_test = trainer.prepare_oot_split(df_transformed)

# Load trained models
lr_model = joblib.load("data/models/logistic_regression.joblib")
gb_model = joblib.load("data/models/gradient_boosting.joblib")

# --- Part 1: Probability Calibration ---
print("\n" + "=" * 60)
print("PART 1: PROBABILITY CALIBRATION")
print("=" * 60)

calibrator = ProbabilityCalibrator()

# Calibrate both models
lr_calibrated = calibrator.calibrate_model(lr_model, X_train, y_train,
                                            'logistic_regression', method='isotonic')
gb_calibrated = calibrator.calibrate_model(gb_model, X_train, y_train,
                                            'gradient_boosting', method='isotonic')

# Evaluate calibration
results = {}
results['logistic_regression'] = calibrator.evaluate_calibration(
    lr_model, lr_calibrated, X_test, y_test, 'logistic_regression'
)
results['gradient_boosting'] = calibrator.evaluate_calibration(
    gb_model, gb_calibrated, X_test, y_test, 'gradient_boosting'
)

# Plot calibration curves
calibrator.plot_calibration_curves(results, y_test)
calibrator.plot_probability_distributions(results)

# Save calibrated models
joblib.dump(lr_calibrated, "data/models/logistic_regression_calibrated.joblib")
joblib.dump(gb_calibrated, "data/models/gradient_boosting_calibrated.joblib")
print("\nCalibrated models saved.")

# --- Part 2: SHAP Explainability ---
print("\n" + "=" * 60)
print("PART 2: SHAP EXPLAINABILITY")
print("=" * 60)

feature_names = engine.get_feature_names()

# Explain gradient boosting (more interesting for SHAP)
explainer = RiskExplainer(gb_model, feature_names)
explainer.fit(X_train)

# Global explanations
explainer.explain_dataset(X_test)
explainer.plot_global_importance(X_test)
explainer.plot_beeswarm(X_test)

# Individual explanations — pick 3 interesting borrowers
# Highest risk borrower
probs = gb_model.predict_proba(X_test)[:, 1]
high_risk_idx = probs.argmax()
low_risk_idx = probs.argmin()
mid_risk_idx = (probs - 0.5).abs().argmin() if hasattr(probs, 'abs') else np.abs(probs - 0.5).argmin()

print("\n--- Individual Explanations ---")
explainer.explain_single(X_test.iloc[[high_risk_idx]], "High Risk Borrower")
explainer.plot_single_explanation(X_test.iloc[[high_risk_idx]], "High Risk Borrower")

explainer.explain_single(X_test.iloc[[low_risk_idx]], "Low Risk Borrower")
explainer.plot_single_explanation(X_test.iloc[[low_risk_idx]], "Low Risk Borrower")

explainer.explain_single(X_test.iloc[[mid_risk_idx]], "Medium Risk Borrower")
explainer.plot_single_explanation(X_test.iloc[[mid_risk_idx]], "Medium Risk Borrower")

print("\n" + "=" * 60)
print("STEP 5 COMPLETE")
print("Check notebooks/plots/ for all visualizations.")
print("=" * 60)