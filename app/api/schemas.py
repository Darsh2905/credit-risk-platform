"""
Pydantic models — define the shape of API requests and responses.
These validate incoming data and format outgoing responses.
"""

from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


class BorrowerInput(BaseModel):
    """What the API expects when you submit a borrower for scoring."""
    age: int = Field(ge=21, le=70, description="Borrower age")
    income: int = Field(ge=15000, le=300000, description="Annual income")
    employment_length: int = Field(ge=0, le=30, description="Years at current job")
    loan_amount: int = Field(ge=1000, le=100000, description="Requested loan amount")
    interest_rate: float = Field(ge=3.5, le=30.0, description="Interest rate %")
    credit_score: int = Field(ge=300, le=850, description="Credit score")
    dti_ratio: float = Field(ge=0.01, le=0.60, description="Debt-to-income ratio")
    num_credit_lines: int = Field(ge=0, le=20, description="Number of open credit lines")
    num_delinquencies: int = Field(ge=0, le=10, description="Past delinquencies")
    credit_history_length: int = Field(ge=1, le=40, description="Years of credit history")
    loan_purpose: str = Field(description="Purpose of the loan")
    home_ownership: str = Field(description="RENT, MORTGAGE, or OWN")
    recovery_rate: Optional[float] = Field(default=0.4, description="Expected recovery rate")

    class Config:
        json_schema_extra = {
            "example": {
                "age": 35,
                "income": 75000,
                "employment_length": 8,
                "loan_amount": 25000,
                "interest_rate": 12.5,
                "credit_score": 680,
                "dti_ratio": 0.25,
                "num_credit_lines": 5,
                "num_delinquencies": 1,
                "credit_history_length": 10,
                "loan_purpose": "debt_consolidation",
                "home_ownership": "RENT",
                "recovery_rate": 0.4
            }
        }


class PredictionResponse(BaseModel):
    """What the API returns after scoring a borrower."""
    prediction_id: int
    pd_score: float = Field(description="Probability of default (0 to 1)")
    risk_grade: str = Field(description="Risk grade A through E")
    expected_loss: float = Field(description="Expected loss in dollars")
    lgd: float = Field(description="Loss given default")
    top_risk_drivers: list = Field(description="Top features driving the prediction")
    timestamp: datetime


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    database_connected: bool
    total_predictions: int