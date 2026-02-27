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

    # --- Time Dimension for Out-of-Time validation ---
    start_date = pd.Timestamp('2021-01-01')
    end_date = pd.Timestamp('2023-12-31')
    days_range = (end_date - start_date).days
    origination_date = pd.to_datetime(
        start_date + pd.to_timedelta(np.random.randint(0, days_range, size=n), unit='D')
    )

    # --- Recovery Rate for Expected Loss calculation ---
    base_recovery = np.where(
        np.isin(loan_purpose, ['car', 'home_improvement']),
        np.random.beta(8, 3, size=n),
        np.random.beta(3, 5, size=n)
    )
    recovery_rate = np.clip(base_recovery, 0.05, 0.95).round(4)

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
        'origination_date': origination_date,
        'recovery_rate': recovery_rate,
    })


def generate_default_labels(df: pd.DataFrame) -> np.ndarray:
    """
    Generate default labels using a realistic log-odds model.
    Stronger feature weights and more interaction terms for 0.85+ AUC.
    """

    # Standardize key features for cleaner signal
    credit_norm = (df['credit_score'] - df['credit_score'].mean()) / df['credit_score'].std()
    income_norm = (np.log1p(df['income']) - np.log1p(df['income']).mean()) / np.log1p(df['income']).std()
    dti_norm = (df['dti_ratio'] - df['dti_ratio'].mean()) / df['dti_ratio'].std()
    loan_norm = (np.log1p(df['loan_amount']) - np.log1p(df['loan_amount']).mean()) / np.log1p(df['loan_amount']).std()
    rate_norm = (df['interest_rate'] - df['interest_rate'].mean()) / df['interest_rate'].std()
    emp_norm = (df['employment_length'] - df['employment_length'].mean()) / df['employment_length'].std()
    hist_norm = (df['credit_history_length'] - df['credit_history_length'].mean()) / df['credit_history_length'].std()
    delin_norm = (df['num_delinquencies'] - df['num_delinquencies'].mean()) / df['num_delinquencies'].std()

    # Main effects — stronger weights on standardized features
    log_odds = (
        -1.8
        - 0.70 * credit_norm         # credit score is the strongest protector
        + 0.65 * dti_norm             # DTI is the strongest risk factor
        - 0.50 * income_norm          # higher income protects
        + 0.45 * loan_norm            # bigger loan = more risk
        + 0.40 * rate_norm            # higher rate = more risk
        + 0.40 * delin_norm           # past delinquencies matter a lot
        - 0.30 * emp_norm             # job stability protects
        - 0.20 * hist_norm            # longer credit history helps
    )

    # Interaction effects — these give gradient boosting an edge
    # High DTI + low income = severe compounding risk
    log_odds += 0.35 * dti_norm * (-income_norm).clip(lower=0)

    # Big loan + bad credit = dangerous combination
    log_odds += 0.30 * loan_norm.clip(lower=0) * (-credit_norm).clip(lower=0)

    # High rate + high DTI = already struggling and paying more
    log_odds += 0.25 * rate_norm.clip(lower=0) * dti_norm.clip(lower=0)

    # Young + no credit history + big loan = unproven with high exposure
    young_flag = ((30 - df['age'].clip(lower=21, upper=30)) / 10)
    short_hist = ((5 - df['credit_history_length'].clip(upper=5)) / 5)
    log_odds += 0.20 * young_flag * short_hist * loan_norm.clip(lower=0)

    # Many delinquencies + high DTI = pattern of financial distress
    log_odds += 0.20 * delin_norm.clip(lower=0) * dti_norm.clip(lower=0)

    # Categorical effects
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

    # Moderate noise — enough for realism, not so much that signal is drowned
    noise = np.random.normal(0, 0.30, size=len(df))
    log_odds = log_odds + noise

    # Sigmoid function
    probability_of_default = 1 / (1 + np.exp(-log_odds))

    # Sample actual defaults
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