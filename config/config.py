"""
Configuration management for the Credit Risk API.
"""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = DATA_DIR / "models"

# Database — SQLite for development, PostgreSQL for production
# To switch to PostgreSQL, just change this line:
# DATABASE_URL = "postgresql://user:password@localhost:5432/credit_risk"
DATABASE_URL = f"sqlite:///{DATA_DIR}/predictions.db"

# Model files
LR_MODEL_PATH = MODEL_DIR / "logistic_regression_calibrated.joblib"
GB_MODEL_PATH = MODEL_DIR / "gradient_boosting_calibrated.joblib"
FEATURE_ENGINE_PATH = MODEL_DIR / "feature_engine.joblib"

# API settings
API_TITLE = "Credit Risk Intelligence Platform"
API_VERSION = "1.0.0"
MODEL_VERSION = "v1.0"