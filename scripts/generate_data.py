"""
Synthetic Credit Risk Data Generator
Generates realistic borrower data with controlled default relationships.
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)
N_SAMPLES = 10_000

def generate_borrower_features(n: int) -> pd.DataFrame:
    """Generate realistic borrower profiles."""
    
    # --- Borrower Demographics ---
    age = np.clip(np.random.normal(loc=38, scale=10, size=n), 21, 70).astype(int)
    
    income = np.clip(
        np.random.lognormal(mean=10.9, sigma=0.5, size=n), 15000, 300000
    ).astype(int)
    
    employment_length = np.clip(
        np.random.exponential(scale=5, size=n), 0, 30
    ).astype(int)
    # --- Credit Profile ---
    income_factor = (income - income.mean()) / income.std() * 30
    credit_score = np.clip(
        np.random.normal(loc=680, scale=60, size=n) + income_factor,
        300, 850
    ).astype(int)
    
    credit_history_length = np.clip(
        (age - 20) * np.random.uniform(0.3, 0.8, size=n)
        + np.random.normal(0, 2, size=n),
        1, 40
    ).astype(int)
    
    num_credit_lines = np.clip(np.random.poisson(lam=5, size=n), 0, 20)
    
    num_delinquencies = np.clip(np.random.poisson(lam=0.8, size=n), 0, 10)
    # --- Loan Details ---
    loan_amount = np.clip(
        np.random.lognormal(mean=9.8, sigma=0.6, size=n), 1000, 100000
    ).astype(int)
    
    base_rate = 25 - (credit_score - 300) / (850 - 300) * 20
    interest_rate = np.clip(
        base_rate + np.random.normal(0, 2, size=n), 3.5, 30.0
    ).round(2)
    
    dti_ratio = np.clip(
        np.random.beta(a=2, b=5, size=n) * 0.6, 0.01, 0.60
    ).round(4)
    
    # --- Categorical Features ---
    loan_purpose = np.random.choice(
        ['debt_consolidation', 'home_improvement', 'major_purchase',
         'medical', 'education', 'small_business', 'car', 'other'],
        size=n,
        p=[0.30, 0.15, 0.12, 0.10, 0.10, 0.08, 0.10, 0.05]
    )
    
    home_ownership = np.random.choice(
        ['RENT', 'MORTGAGE', 'OWN'],
        size=n,
        p=[0.40, 0.45, 0.15]
    )
    return pd.DataFrame({
        'age': age,
        'income': income,
        'employment_length': employment_length,
        'loan_amount': loan_amount,
        'interest_rate': interest_rate,
        'credit_score': credit_score,
        'dti_ratio': dti_ratio,
        'num_credit_lines': num_credit_lines,
        'num_delinquencies': num_delinquencies,
        'credit_history_length': credit_history_length,
        'loan_purpose': loan_purpose,
        'home_ownership': home_ownership,
    })

def generate_default_labels(df: pd.DataFrame) -> np.ndarray:
    """
    Generate default labels using a realistic log-odds model.
    
    This mimics how logistic regression works internally:
    1. Compute a score from weighted features
    2. Convert score to probability using sigmoid function
    3. Sample 0/1 from that probability
    """
    
    # Each feature contributes to default risk with a realistic weight
    # Positive weight = increases default risk
    # Negative weight = decreases default risk
    log_odds = (
        -1.5                                                # base rate (keeps default around 15-20%)
        - 0.03 * (df['credit_score'] - 600) / 50           # higher score = less risk
        + 0.8 * (df['dti_ratio'] - 0.2) / 0.1              # higher DTI = more risk
        - 0.5 * (df['income'] - 50000) / 30000              # higher income = less risk
        + 0.4 * (df['interest_rate'] - 12) / 5              # higher rate = more risk
        + 0.3 * df['num_delinquencies']                     # past problems = more risk
        - 0.2 * (df['employment_length'] - 5) / 3           # stable job = less risk
        + 0.3 * (df['loan_amount'] - 15000) / 10000         # bigger loan = more risk
        - 0.1 * (df['credit_history_length'] - 10) / 5      # longer history = less risk
    )
    # Categorical effects — some loan purposes are riskier
    purpose_risk = df['loan_purpose'].map({
        'small_business': 0.6,
        'medical': 0.3,
        'debt_consolidation': 0.2,
        'other': 0.1,
        'major_purchase': 0.0,
        'car': -0.1,
        'education': -0.1,
        'home_improvement': -0.2,
    }).fillna(0)
    
    ownership_risk = df['home_ownership'].map({
        'RENT': 0.2,
        'MORTGAGE': -0.1,
        'OWN': -0.3,
    }).fillna(0)
    
    log_odds = log_odds + purpose_risk + ownership_risk

    # Add noise — real data is messy, not perfectly predictable
    noise = np.random.normal(0, 0.5, size=len(df))
    log_odds = log_odds + noise
    
    # Sigmoid function: converts log-odds to probability between 0 and 1
    # This is the exact same function logistic regression uses
    probability_of_default = 1 / (1 + np.exp(-log_odds))
    
    # Sample actual defaults from these probabilities
    # Someone with 30% probability won't always default —
    # they default 30% of the time. np.random.binomial handles this.
    default = np.random.binomial(1, probability_of_default)
    
    return default, probability_of_default


def main():
    """Generate and save the complete dataset."""
    
    print("Generating borrower features...")
    df = generate_borrower_features(N_SAMPLES)
    
    print("Generating default labels...")
    df['default'], df['true_probability'] = generate_default_labels(df)
    
    # Basic dataset statistics
    default_rate = df['default'].mean()
    print(f"\nDataset Summary:")
    print(f"  Total samples: {len(df):,}")
    print(f"  Default rate: {default_rate:.1%}")
    print(f"  Defaults: {df['default'].sum():,}")
    print(f"  Non-defaults: {(1 - df['default']).sum():,.0f}")
    
    # Save to CSV
    output_path = Path("data/credit_risk_data.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nData saved to {output_path}")
    
    # Save a quick statistical summary too
    summary_path = Path("data/data_summary.txt")
    with open(summary_path, 'w') as f:
        f.write("CREDIT RISK DATASET SUMMARY\n")
        f.write("=" * 40 + "\n\n")
        f.write(df.describe().to_string())
        f.write(f"\n\nDefault Rate: {default_rate:.1%}\n")
        f.write(f"Shape: {df.shape}\n")
    print(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()