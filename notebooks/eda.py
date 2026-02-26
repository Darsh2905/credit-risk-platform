"""
Exploratory Data Analysis for Credit Risk Dataset
Generates visualizations and statistical summaries.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set plot style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 11

# Create output directory for plots
PLOT_DIR = Path("notebooks/plots")
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# Load data
df = pd.read_csv("data/credit_risk_data.csv")
print(f"Dataset shape: {df.shape}")
print(f"Default rate: {df['default'].mean():.1%}")


def dataset_overview(df):
    """Print comprehensive dataset summary."""
    
    print("\n" + "=" * 50)
    print("DATASET OVERVIEW")
    print("=" * 50)
    
    print(f"\nShape: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Default rate: {df['default'].mean():.1%}")
    print(f"Date range: {df['origination_date'].min()} to {df['origination_date'].max()}")
    
    print("\n--- Missing Values ---")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("No missing values found.")
    else:
        print(missing[missing > 0])
    
    print("\n--- Numeric Features Summary ---")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Remove target and true_probability from summary
    numeric_cols = [c for c in numeric_cols if c not in ['default', 'true_probability']]
    print(df[numeric_cols].describe().round(2).to_string())
    
    print("\n--- Categorical Features ---")
    for col in ['loan_purpose', 'home_ownership']:
        print(f"\n{col}:")
        print(df[col].value_counts().to_string())


dataset_overview(df)


def plot_numeric_distributions(df):
    """Plot distribution of each numeric feature, split by default status."""
    
    numeric_cols = ['age', 'income', 'employment_length', 'loan_amount',
                    'interest_rate', 'credit_score', 'dti_ratio',
                    'num_credit_lines', 'num_delinquencies', 'credit_history_length']
    
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()
    
    for i, col in enumerate(numeric_cols):
        ax = axes[i]
        # Plot separate histograms for default=0 and default=1
        df[df['default'] == 0][col].hist(
            ax=ax, bins=30, alpha=0.5, color='steelblue', label='No Default', density=True
        )
        df[df['default'] == 1][col].hist(
            ax=ax, bins=30, alpha=0.5, color='salmon', label='Default', density=True
        )
        ax.set_title(col, fontsize=10, fontweight='bold')
        ax.legend(fontsize=7)
    
    plt.suptitle('Feature Distributions by Default Status', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(PLOT_DIR / '01_numeric_distributions.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: 01_numeric_distributions.png")


plot_numeric_distributions(df)


def plot_correlation_matrix(df):
    """Plot correlation heatmap of numeric features."""
    
    numeric_cols = ['age', 'income', 'employment_length', 'loan_amount',
                    'interest_rate', 'credit_score', 'dti_ratio',
                    'num_credit_lines', 'num_delinquencies',
                    'credit_history_length', 'default']
    
    corr = df[numeric_cols].corr()
    
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        corr, annot=True, fmt='.2f', cmap='RdBu_r',
        center=0, vmin=-1, vmax=1,
        square=True, linewidths=0.5, ax=ax
    )
    ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(PLOT_DIR / '02_correlation_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: 02_correlation_matrix.png")


plot_correlation_matrix(df)


def plot_categorical_default_rates(df):
    """Plot default rates by categorical features."""
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Default rate by loan purpose
    purpose_rates = df.groupby('loan_purpose')['default'].mean().sort_values(ascending=False)
    purpose_rates.plot(kind='barh', ax=axes[0], color='steelblue', edgecolor='black')
    axes[0].set_title('Default Rate by Loan Purpose', fontweight='bold')
    axes[0].set_xlabel('Default Rate')
    # Add percentage labels on bars
    for i, v in enumerate(purpose_rates):
        axes[0].text(v + 0.005, i, f'{v:.1%}', va='center', fontsize=9)
    
    # Default rate by home ownership
    ownership_rates = df.groupby('home_ownership')['default'].mean().sort_values(ascending=False)
    ownership_rates.plot(kind='barh', ax=axes[1], color='steelblue', edgecolor='black')
    axes[1].set_title('Default Rate by Home Ownership', fontweight='bold')
    axes[1].set_xlabel('Default Rate')
    for i, v in enumerate(ownership_rates):
        axes[1].text(v + 0.005, i, f'{v:.1%}', va='center', fontsize=9)
    
    plt.suptitle('Default Rates by Category', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(PLOT_DIR / '03_categorical_default_rates.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: 03_categorical_default_rates.png")


plot_categorical_default_rates(df)

def plot_default_rate_over_time(df):
    """Plot monthly default rate trend."""
    
    df_time = df.copy()
    df_time['origination_date'] = pd.to_datetime(df_time['origination_date'])
    df_time['month'] = df_time['origination_date'].dt.to_period('M')
    
    monthly = df_time.groupby('month').agg(
        default_rate=('default', 'mean'),
        count=('default', 'count')
    ).reset_index()
    monthly['month'] = monthly['month'].astype(str)
    
    fig, ax1 = plt.subplots(figsize=(14, 5))
    
    # Default rate line
    ax1.plot(monthly['month'], monthly['default_rate'],
             color='crimson', marker='o', linewidth=2, markersize=4, label='Default Rate')
    ax1.set_ylabel('Default Rate', color='crimson', fontsize=11)
    ax1.tick_params(axis='y', labelcolor='crimson')
    ax1.set_ylim(0, 0.45)
    
    # Volume bars on secondary axis
    ax2 = ax1.twinx()
    ax2.bar(monthly['month'], monthly['count'], alpha=0.2, color='steelblue', label='Loan Volume')
    ax2.set_ylabel('Monthly Loan Volume', color='steelblue', fontsize=11)
    
    ax1.set_title('Default Rate and Loan Volume Over Time', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Month')
    plt.xticks(rotation=45, ha='right')
    
    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    
    plt.tight_layout()
    plt.savefig(PLOT_DIR / '04_default_rate_over_time.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: 04_default_rate_over_time.png")


plot_default_rate_over_time(df)


def plot_boxplots_by_default(df):
    """Boxplots of key features split by default status."""
    
    features = ['credit_score', 'dti_ratio', 'income', 'interest_rate',
                'loan_amount', 'num_delinquencies']
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()
    
    for i, col in enumerate(features):
        sns.boxplot(
            data=df, x='default', y=col, ax=axes[i],
            hue='default', palette=['steelblue', 'salmon'], legend=False
        )
        axes[i].set_title(col, fontsize=11, fontweight='bold')
        axes[i].set_xticklabels(['No Default', 'Default'])
        axes[i].set_xlabel('')
        axes[i].set_ylabel('')

    plt.suptitle('Feature Distributions: Default vs Non-Default',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(PLOT_DIR / '05_boxplots_by_default.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: 05_boxplots_by_default.png")


plot_boxplots_by_default(df)

def plot_recovery_rate(df):
    """Plot recovery rate distribution by loan type."""
    
    df_plot = df.copy()
    df_plot['loan_type'] = np.where(
        df_plot['loan_purpose'].isin(['car', 'home_improvement']),
        'Secured', 'Unsecured'
    )
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    for loan_type, color in [('Secured', 'steelblue'), ('Unsecured', 'salmon')]:
        subset = df_plot[df_plot['loan_type'] == loan_type]['recovery_rate']
        subset.hist(ax=ax, bins=40, alpha=0.5, color=color,
                    label=f'{loan_type} (mean={subset.mean():.2f})', density=True)
    
    ax.set_title('Recovery Rate Distribution by Loan Type', fontsize=14, fontweight='bold')
    ax.set_xlabel('Recovery Rate')
    ax.set_ylabel('Density')
    ax.legend(fontsize=11)
    
    plt.tight_layout()
    plt.savefig(PLOT_DIR / '06_recovery_rate.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: 06_recovery_rate.png")


plot_recovery_rate(df)


def print_eda_summary(df):
    """Print key EDA findings that inform modeling decisions."""
    
    print("\n" + "=" * 50)
    print("EDA KEY FINDINGS")
    print("=" * 50)
    
    # Top features by correlation with default
    numeric_cols = ['credit_score', 'dti_ratio', 'income', 'interest_rate',
                    'loan_amount', 'num_delinquencies', 'employment_length',
                    'num_credit_lines', 'age', 'credit_history_length']
    
    corrs = df[numeric_cols].corrwith(df['default']).abs().sort_values(ascending=False)
    print("\n1. Feature Importance (absolute correlation with default):")
    for feat, val in corrs.items():
        print(f"   {feat:30s} {val:.3f}")
    
    print("\n2. Multicollinearity Concerns:")
    print(f"   age <-> credit_history_length: {df['age'].corr(df['credit_history_length']):.2f}")
    print(f"   credit_score <-> interest_rate: {df['credit_score'].corr(df['interest_rate']):.2f}")
    
    print("\n3. Modeling Decisions Based on EDA:")
    print("   - DTI ratio is the strongest single predictor")
    print("   - age & credit_history_length are highly correlated (0.83)")
    print("     -> Consider dropping one or combining them")
    print("   - credit_score & interest_rate are correlated (-0.77)")
    print("     -> Keep both but monitor VIF in logistic regression")
    print("   - num_credit_lines has near-zero correlation with default")
    print("     -> May become useful in interaction features")
    print("   - Default rate is stable over time -> OOT validation is valid")


print_eda_summary(df)