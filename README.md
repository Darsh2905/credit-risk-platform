# Credit Risk Intelligence Platform

A production-ready ML system for predicting borrower default risk, generating interpretable risk scores, and simulating expected financial loss.

**Built by:** Darsh Sharma | VIT Vellore — CSE (Data Science)

---

## What This Does

A bank receives a loan application. This system answers three questions:
1. **Will this borrower default?** → Probability of Default (PD) score
2. **Why does the model think that?** → SHAP-based feature explanations
3. **How much money could we lose?** → Expected Loss simulation with Monte Carlo

---

## Architecture
```
credit-risk-platform/
├── app/
│   ├── api/              # FastAPI endpoints (predict, health, predictions)
│   │   ├── main.py       # App entry point
│   │   ├── routes.py     # API route definitions
│   │   └── schemas.py    # Pydantic request/response models
│   ├── db/               # Database layer (SQLAlchemy ORM)
│   │   ├── database.py   # Engine & session (SQLite dev / PostgreSQL prod)
│   │   └── models.py     # PredictionLog table
│   ├── models/           # ML model training
│   │   └── trainer.py    # LR + Gradient Boosting with OOT validation
│   └── services/         # Business logic
│       ├── feature_engine.py   # 23-feature engineering pipeline
│       ├── calibration.py      # Probability calibration (Platt/Isotonic)
│       ├── explainer.py        # SHAP explainability
│       └── risk_simulator.py   # Monte Carlo expected loss simulation
├── scripts/              # Runnable scripts
│   ├── generate_data.py  # Synthetic data generator
│   ├── train_models.py   # Model training pipeline
│   ├── run_step5.py      # Calibration + SHAP
│   ├── run_step6.py      # Expected loss simulation
│   └── run_api.py        # API launcher
├── notebooks/
│   ├── eda.py            # Exploratory data analysis
│   └── plots/            # All generated visualizations
├── data/                 # Datasets and saved models
└── requirements.txt
```

---

## Key Features

### Dual-Model Prediction
- **Logistic Regression** (AUC: 0.854) — interpretable baseline with coefficient analysis
- **Gradient Boosting** (AUC: 0.847) — high-performance ensemble model
- Out-of-Time validation: trained on 2021-2022, tested on 2023

### Advanced Feature Engineering
- 12 raw features → 23 model features
- Domain features: loan-to-income ratio, payment burden index, delinquency rate, income stability score
- Interaction features: DTI×income, loan×credit risk, rate×DTI stress
- Addresses multicollinearity (age ↔ credit_history at 0.83 correlation)

### Probability Calibration
- Isotonic regression calibration
- Logistic Regression Brier score improved 19.2% after calibration
- Ensures predicted probabilities match actual default rates

### SHAP Explainability
- Global feature importance rankings
- Per-prediction explanations (top risk drivers for each borrower)
- Beeswarm and waterfall visualizations

### Expected Loss Simulation
- Monte Carlo simulation (10,000 scenarios)
- Portfolio metrics: VaR 95%, VaR 99%, CVaR
- Risk grade assignment (A through E)
- Stress testing (1x to 3x PD multipliers)

### Production API (FastAPI)
- `POST /api/v1/predict` — score a single borrower with SHAP explanation
- `GET /api/v1/health` — system health check
- `GET /api/v1/predictions` — retrieve prediction history
- Every prediction logged to database with full audit trail

### Database
- SQLite for local development
- PostgreSQL-ready — single config line change:
```python
  # In app/db/database.py, change:
  DATABASE_URL = "sqlite:///data/predictions.db"
  # To:
  DATABASE_URL = "postgresql://user:password@localhost:5432/credit_risk"
```
- SQLAlchemy ORM ensures zero code changes between databases

---

## Quick Start

### 1. Setup
```bash
git clone https://github.com/YOUR_USERNAME/credit-risk-platform.git
cd credit-risk-platform
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Generate Data & Train Models
```bash
python scripts/generate_data.py
python scripts/train_models.py
python scripts/run_step5.py
python scripts/run_step6.py
```

### 3. Start the API
```bash
python scripts/run_api.py
# Visit http://localhost:8000/docs for Swagger UI
```

### 4. Make a Prediction
```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 35, "income": 75000, "employment_length": 8,
    "loan_amount": 25000, "interest_rate": 12.5, "credit_score": 680,
    "dti_ratio": 0.25, "num_credit_lines": 5, "num_delinquencies": 1,
    "credit_history_length": 10, "loan_purpose": "debt_consolidation",
    "home_ownership": "RENT", "recovery_rate": 0.4
  }'
```

---

## Model Performance

| Metric | Logistic Regression | Gradient Boosting |
|--------|-------------------:|------------------:|
| AUC-ROC | 0.854 | 0.847 |
| Precision | 0.565 | 0.628 |
| Recall | 0.753 | 0.669 |
| F1 Score | 0.646 | 0.648 |
| Brier Score | 0.156 → 0.126 (calibrated) | 0.130 → 0.129 (calibrated) |

Validated with Out-of-Time split (train: 2021-2022, test: 2023).

---

## Tech Stack

- **ML:** scikit-learn, SHAP, NumPy, Pandas
- **API:** FastAPI, Uvicorn, Pydantic
- **Database:** SQLAlchemy (SQLite dev / PostgreSQL prod)
- **Visualization:** Matplotlib, Seaborn

---

## License

MIT
