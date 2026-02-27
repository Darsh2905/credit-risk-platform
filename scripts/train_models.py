"""
Train and evaluate credit risk models.
"""

import pandas as pd
import sys
sys.path.append('.')

from app.services.feature_engine import FeatureEngine
from app.models.trainer import CreditRiskTrainer

# Load data
print("Loading data...")
df = pd.read_csv("data/credit_risk_data.csv")

# Feature engineering
engine = FeatureEngine()
df_transformed = engine.fit_transform(df)

# Initialize trainer
trainer = CreditRiskTrainer(engine)

# OOT split
X_train, X_test, y_train, y_test = trainer.prepare_oot_split(df_transformed)

# Train models
trainer.train_logistic_regression(X_train, y_train)
trainer.train_gradient_boosting(X_train, y_train)

# Evaluate both
trainer.evaluate_model(trainer.models['logistic_regression'], X_test, y_test, 'logistic_regression')
trainer.evaluate_model(trainer.models['gradient_boosting'], X_test, y_test, 'gradient_boosting')

# Compare
trainer.print_comparison()

# Generate plots
trainer.plot_roc_curves()
trainer.plot_confusion_matrices()
trainer.plot_feature_importance_comparison()

# Save models
trainer.save_models()

print("\nDone! Check notebooks/plots/ for visualizations.")