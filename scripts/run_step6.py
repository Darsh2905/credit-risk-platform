"""
Step 6: Expected Loss Simulation
"""

import pandas as pd
import numpy as np
import joblib
import sys
sys.path.append('.')

from app.services.feature_engine import FeatureEngine
from app.services.risk_simulator import RiskSimulator

# --- Load data and get predictions ---
print("=" * 60)
print("STEP 6: EXPECTED LOSS SIMULATION")
print("=" * 60)

df = pd.read_csv("data/credit_risk_data.csv")

# Load feature engine and calibrated model
engine = FeatureEngine()
df_transformed = engine.fit_transform(df)

# Use calibrated gradient boosting (best Brier score)
gb_calibrated = joblib.load("data/models/gradient_boosting_calibrated.joblib")
feature_cols = engine.get_feature_names()

# Get calibrated PD predictions for ALL borrowers
df['pd'] = gb_calibrated.predict_proba(df_transformed[feature_cols])[:, 1]

print(f"\nPD Statistics:")
print(f"  Mean PD:   {df['pd'].mean():.2%}")
print(f"  Median PD: {df['pd'].median():.2%}")
print(f"  Min PD:    {df['pd'].min():.2%}")
print(f"  Max PD:    {df['pd'].max():.2%}")

# --- Run simulation ---
simulator = RiskSimulator()

# Calculate deterministic expected loss
df = simulator.calculate_expected_loss(df)

# Run Monte Carlo simulation
portfolio_losses = simulator.run_monte_carlo(df, n_simulations=10000)

# --- Generate plots ---
total_exposure = df['ead'].sum()
simulator.plot_loss_distribution(portfolio_losses, total_exposure)
simulator.plot_risk_grade_breakdown(df)
simulator.plot_stress_test(df)

print("\n" + "=" * 60)
print("STEP 6 COMPLETE")
print("Check notebooks/plots/ for all visualizations.")
print("=" * 60)