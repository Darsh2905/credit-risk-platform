"""
Database ORM models — defines what gets stored.
"""

from sqlalchemy import Column, Integer, Float, String, DateTime, JSON
from datetime import datetime, timezone
from app.db.database import Base


class PredictionLog(Base):
    """
    Every prediction gets logged here.
    
    This is critical for:
    - Auditing (regulators need to see why loans were approved/denied)
    - Monitoring (detect if model performance degrades over time)
    - Retraining (use logged predictions to improve the model)
    """
    __tablename__ = "prediction_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    # Input features
    age = Column(Integer)
    income = Column(Integer)
    employment_length = Column(Integer)
    loan_amount = Column(Integer)
    interest_rate = Column(Float)
    credit_score = Column(Integer)
    dti_ratio = Column(Float)
    num_credit_lines = Column(Integer)
    num_delinquencies = Column(Integer)
    credit_history_length = Column(Integer)
    loan_purpose = Column(String)
    home_ownership = Column(String)

    # Model outputs
    pd_score = Column(Float)          # Probability of default
    risk_grade = Column(String)        # A through E
    expected_loss = Column(Float)      # PD x LGD x EAD
    model_version = Column(String)     # Which model made this prediction

    # SHAP explanation stored as JSON
    top_risk_drivers = Column(JSON)