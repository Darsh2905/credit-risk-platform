"""
API Routes — the actual endpoints users hit.
"""

import pandas as pd
import numpy as np
import joblib
import shap
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from datetime import datetime, timezone
from pathlib import Path

from app.db.database import get_db
from app.db.models import PredictionLog
from app.api.schemas import BorrowerInput, PredictionResponse, HealthResponse
from app.services.feature_engine import FeatureEngine

router = APIRouter()

# --- Load models at startup ---
MODEL_DIR = Path("data/models")

try:
    feature_engine = joblib.load(MODEL_DIR / "feature_engine.joblib")
    model = joblib.load(MODEL_DIR / "gradient_boosting_calibrated.joblib")
    gb_raw = joblib.load(MODEL_DIR / "gradient_boosting.joblib")
    MODELS_LOADED = True
    print("Models loaded successfully.")
except Exception as e:
    MODELS_LOADED = False
    print(f"Error loading models: {e}")

# SHAP explainer
if MODELS_LOADED:
    try:
        explainer = shap.TreeExplainer(gb_raw)
        print("SHAP explainer ready.")
    except:
        explainer = None
        print("SHAP explainer not available.")


def _assign_risk_grade(pd_score: float) -> str:
    """Convert PD score to risk grade."""
    if pd_score < 0.10:
        return "A - Very Low"
    elif pd_score < 0.20:
        return "B - Low"
    elif pd_score < 0.35:
        return "C - Medium"
    elif pd_score < 0.50:
        return "D - High"
    else:
        return "E - Very High"


def _get_shap_explanation(features_df: pd.DataFrame, feature_names: list) -> list:
    """Get top SHAP risk drivers for a single prediction."""
    if explainer is None:
        return []

    try:
        shap_values = explainer.shap_values(features_df)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        explanation = pd.DataFrame({
            'feature': feature_names,
            'shap_value': shap_values[0]
        }).sort_values('shap_value', key=abs, ascending=False)

        top_drivers = []
        for _, row in explanation.head(5).iterrows():
            direction = "increases risk" if row['shap_value'] > 0 else "decreases risk"
            top_drivers.append({
                'feature': row['feature'],
                'impact': round(float(row['shap_value']), 4),
                'direction': direction
            })

        return top_drivers
    except:
        return []


@router.post("/predict", response_model=PredictionResponse)
def predict(borrower: BorrowerInput, db: Session = Depends(get_db)):
    """
    Score a single borrower.
    
    Returns probability of default, risk grade, expected loss,
    and top risk drivers explaining the prediction.
    """
    if not MODELS_LOADED:
        raise HTTPException(status_code=503, detail="Models not loaded")

    # Convert input to DataFrame
    input_data = pd.DataFrame([borrower.model_dump()])

    # Add required columns that feature engine expects
    input_data['origination_date'] = datetime.now().strftime('%Y-%m-%d')

    # Transform features
    transformed = feature_engine.transform(input_data)
    feature_cols = feature_engine.get_feature_names()
    X = transformed[feature_cols]

    # Predict
    pd_score = float(model.predict_proba(X)[:, 1][0])
    risk_grade = _assign_risk_grade(pd_score)

    # Expected loss
    lgd = 1 - borrower.recovery_rate
    expected_loss = pd_score * lgd * borrower.loan_amount

    # SHAP explanation
    top_drivers = _get_shap_explanation(X, feature_cols)

    # Log to database
    log_entry = PredictionLog(
        age=borrower.age,
        income=borrower.income,
        employment_length=borrower.employment_length,
        loan_amount=borrower.loan_amount,
        interest_rate=borrower.interest_rate,
        credit_score=borrower.credit_score,
        dti_ratio=borrower.dti_ratio,
        num_credit_lines=borrower.num_credit_lines,
        num_delinquencies=borrower.num_delinquencies,
        credit_history_length=borrower.credit_history_length,
        loan_purpose=borrower.loan_purpose,
        home_ownership=borrower.home_ownership,
        pd_score=pd_score,
        risk_grade=risk_grade,
        expected_loss=expected_loss,
        model_version="gb_calibrated_v1",
        top_risk_drivers=top_drivers,
    )
    db.add(log_entry)
    db.commit()
    db.refresh(log_entry)

    return PredictionResponse(
        prediction_id=log_entry.id,
        pd_score=round(pd_score, 4),
        risk_grade=risk_grade,
        expected_loss=round(expected_loss, 2),
        lgd=round(lgd, 4),
        top_risk_drivers=top_drivers,
        timestamp=log_entry.timestamp,
    )


@router.get("/health", response_model=HealthResponse)
def health_check(db: Session = Depends(get_db)):
    """Check if the system is running properly."""
    try:
        total = db.query(PredictionLog).count()
        db_connected = True
    except:
        total = 0
        db_connected = False

    return HealthResponse(
        status="healthy" if MODELS_LOADED and db_connected else "degraded",
        model_loaded=MODELS_LOADED,
        database_connected=db_connected,
        total_predictions=total,
    )


@router.get("/predictions")
def get_predictions(limit: int = 10, db: Session = Depends(get_db)):
    """Retrieve recent predictions from the log."""
    predictions = db.query(PredictionLog).order_by(
        PredictionLog.timestamp.desc()
    ).limit(limit).all()

    return [{
        "id": p.id,
        "timestamp": p.timestamp,
        "credit_score": p.credit_score,
        "loan_amount": p.loan_amount,
        "pd_score": p.pd_score,
        "risk_grade": p.risk_grade,
        "expected_loss": p.expected_loss,
    } for p in predictions]