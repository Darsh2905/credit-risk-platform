"""Quick test of the feature engineering pipeline."""

import pandas as pd
import sys
sys.path.append('.')

from app.services.feature_engine import FeatureEngine

# Load data
df = pd.read_csv("data/credit_risk_data.csv")
print(f"Raw data: {df.shape}")

# Initialize and run
engine = FeatureEngine()
df_transformed = engine.fit_transform(df)

# Show results
features = engine.get_feature_names()
print(f"\nFeature columns ({len(features)}):")
for f in features:
    print(f"  {f}")

print(f"\nTransformed data shape: {df_transformed.shape}")