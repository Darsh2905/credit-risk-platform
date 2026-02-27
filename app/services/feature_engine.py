"""
Feature Engineering Pipeline for Credit Risk Model.
Transforms raw borrower data into predictive features.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')


class FeatureEngine:
    """
    Builds features in three stages:
    1. Domain features — ratios and combinations that credit analysts actually use
    2. Interaction features — non-linear combinations found in EDA
    3. Encoding & scaling — prepare for model input
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self._is_fitted = False
        # Features the model will actually use (set during fit)
        self.feature_columns = []
        # Columns we never feed to the model
        self.drop_columns = [
            'default', 'true_probability', 'origination_date',
            'recovery_rate', 'loan_purpose', 'home_ownership'
        ]

    def _create_domain_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create features that credit risk analysts actually use.
        Each feature has a clear business meaning.
        """
        df = df.copy()

        # 1. Loan-to-Income Ratio
        # How large is the loan relative to their income?
        # Someone borrowing 50k on 60k income is stretched thin
        df['loan_to_income'] = df['loan_amount'] / df['income'].clip(lower=1)

        # 2. Payment Burden Index
        # Estimated monthly payment as fraction of monthly income
        # Uses simple interest approximation: (loan * rate) / (12 * income)
        df['payment_burden'] = (
            df['loan_amount'] * df['interest_rate'] / 100
        ) / (df['income'].clip(lower=1) * 12)

        # 3. Credit Utilization Proxy
        # More credit lines with high DTI = maxing out available credit
        df['credit_utilization_proxy'] = df['dti_ratio'] * df['num_credit_lines']

        # 4. Delinquency Rate
        # Delinquencies per year of credit history
        # 3 delinquencies in 20 years is different from 3 in 2 years
        df['delinquency_rate'] = (
            df['num_delinquencies'] / df['credit_history_length'].clip(lower=1)
        )

        # 5. Income Stability Score
        # Combines employment length and income
        # Long employment + high income = very stable
        df['income_stability'] = (
            np.log1p(df['income']) * df['employment_length']
        ) / 100  # scale down to reasonable range

        # 6. Credit Age Ratio
        # What fraction of their life has credit history?
        # 0.5 means half their life they've had credit — very established
        df['credit_age_ratio'] = (
            df['credit_history_length'] / df['age'].clip(lower=21)
        )

        return df

    def _create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create interaction features based on EDA findings.
        These capture non-linear risk patterns that linear models miss.
        """
        df = df.copy()

        # 1. DTI x Income interaction
        # High DTI is much worse when income is low
        # We use log income so extreme values don't dominate
        df['dti_income_interaction'] = df['dti_ratio'] * np.log1p(df['income'])

        # 2. Loan amount relative to credit score
        # Big loan + low credit score = compounding risk
        # Normalize both to 0-1 range before multiplying
        df['loan_credit_risk'] = (
            (df['loan_amount'] / df['loan_amount'].max())
            * (1 - (df['credit_score'] - 300) / 550)  # inverted: lower score = higher value
        )

        # 3. Young and inexperienced
        # Young age + short credit history = unproven borrower
        df['young_inexperienced'] = (
            np.maximum(0, 35 - df['age']) / 15  # 0 for 35+, up to 1 for age 20
            * np.maximum(0, 5 - df['credit_history_length']) / 5  # 0 for 5+ years
        )

        # 4. High rate and high DTI
        # Already paying high interest AND high debt ratio = double trouble
        df['rate_dti_stress'] = (
            (df['interest_rate'] / 30)  # normalize to ~0-1
            * df['dti_ratio']
        )

        # 5. Credit score bins
        # Non-linear relationship: difference between 600-650 matters more
        # than difference between 750-800
        df['credit_score_bin'] = pd.cut(
            df['credit_score'],
            bins=[0, 580, 640, 700, 750, 850],
            labels=[0, 1, 2, 3, 4]
        ).astype(float)

        return df

    def _encode_categoricals(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """
        Encode categorical variables as numbers.
        Uses label encoding for tree models, but stores encoders
        so the same mapping is applied to new data.
        """
        df = df.copy()

        categorical_cols = ['loan_purpose', 'home_ownership']

        for col in categorical_cols:
            encoded_col = f'{col}_encoded'
            if fit:
                # Create and fit a new encoder
                le = LabelEncoder()
                df[encoded_col] = le.fit_transform(df[col])
                self.label_encoders[col] = le
            else:
                # Use the existing encoder
                le = self.label_encoders[col]
                # Handle unseen categories gracefully
                df[encoded_col] = df[col].map(
                    dict(zip(le.classes_, le.transform(le.classes_)))
                ).fillna(-1).astype(int)

        return df

    def _scale_features(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """
        Standardize numeric features to mean=0, std=1.
        Critical for logistic regression (coefficients need comparable scales).
        XGBoost doesn't need this, but it doesn't hurt either.
        """
        if fit:
            df[self.feature_columns] = self.scaler.fit_transform(df[self.feature_columns])
        else:
            df[self.feature_columns] = self.scaler.transform(df[self.feature_columns])

        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit the pipeline on training data and return transformed features.
        Call this ONCE on training data.
        """
        print("Feature Engineering: fit_transform on training data...")

        # Stage 1: Domain features
        df = self._create_domain_features(df)
        print(f"  Created domain features: {df.shape[1]} columns")

        # Stage 2: Interaction features
        df = self._create_interaction_features(df)
        print(f"  Created interaction features: {df.shape[1]} columns")

        # Stage 3: Encode categoricals
        df = self._encode_categoricals(df, fit=True)
        print(f"  Encoded categoricals: {df.shape[1]} columns")

        # Determine which columns the model will use
        self.feature_columns = [
            col for col in df.columns
            if col not in self.drop_columns
        ]
        print(f"  Final feature count: {len(self.feature_columns)}")

        # Stage 4: Scale features
        df = self._scale_features(df, fit=True)

        self._is_fitted = True
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform new data using the fitted pipeline.
        Call this on validation/test data or new API requests.
        """
        if not self._is_fitted:
            raise RuntimeError("FeatureEngine not fitted. Call fit_transform() first.")

        df = self._create_domain_features(df)
        df = self._create_interaction_features(df)
        df = self._encode_categoricals(df, fit=False)
        df = self._scale_features(df, fit=False)

        return df

    def get_feature_names(self) -> list:
        """Return the list of feature columns used by the model."""
        return self.feature_columns.copy()