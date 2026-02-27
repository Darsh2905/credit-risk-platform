"""
Expected Loss & Monte Carlo Portfolio Simulation.
Connects ML predictions to actual dollar losses.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


class RiskSimulator:
    """
    Simulates portfolio losses using Monte Carlo methods.
    
    Expected Loss = PD x LGD x EAD
    
    Where:
    - PD = Probability of Default (from our model)
    - LGD = Loss Given Default = 1 - recovery_rate
    - EAD = Exposure at Default (loan amount)
    
    Monte Carlo runs thousands of scenarios where each borrower
    either defaults or doesn't (based on their PD), and we
    sum up the total portfolio loss each time.
    """

    def __init__(self):
        self.plot_dir = Path("notebooks/plots")
        self.plot_dir.mkdir(parents=True, exist_ok=True)
        self.simulation_results = None

    def calculate_expected_loss(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate expected loss for each borrower.
        
        This is the deterministic (non-simulated) calculation.
        Every borrower gets one EL number.
        """
        df = df.copy()

        # LGD = 1 - recovery_rate
        # If recovery is 0.70 (bank gets 70% back), LGD is 0.30
        df['lgd'] = 1 - df['recovery_rate']

        # EAD = loan amount (simplification — in reality it's outstanding balance)
        df['ead'] = df['loan_amount']

        # Expected Loss for each borrower
        df['expected_loss'] = df['pd'] * df['lgd'] * df['ead']

        # Risk grade based on PD
        df['risk_grade'] = pd.cut(
            df['pd'],
            bins=[0, 0.10, 0.20, 0.35, 0.50, 1.0],
            labels=['A - Very Low', 'B - Low', 'C - Medium', 'D - High', 'E - Very High']
        )

        # Summary
        total_exposure = df['ead'].sum()
        total_el = df['expected_loss'].sum()
        avg_pd = df['pd'].mean()
        avg_lgd = df['lgd'].mean()

        print(f"\nPortfolio Expected Loss Summary:")
        print(f"  Total Exposure (EAD):     ${total_exposure:>14,.0f}")
        print(f"  Total Expected Loss:      ${total_el:>14,.0f}")
        print(f"  EL as % of Exposure:      {total_el / total_exposure:>14.2%}")
        print(f"  Average PD:               {avg_pd:>14.2%}")
        print(f"  Average LGD:              {avg_lgd:>14.2%}")
        print(f"  Number of Borrowers:      {len(df):>14,}")

        print(f"\n  Risk Grade Distribution:")
        grade_summary = df.groupby('risk_grade', observed=True).agg(
            count=('pd', 'count'),
            avg_pd=('pd', 'mean'),
            total_el=('expected_loss', 'sum'),
            total_ead=('ead', 'sum')
        )
        for grade, row in grade_summary.iterrows():
            print(f"    {grade}: {row['count']:>5} borrowers | "
                  f"Avg PD: {row['avg_pd']:.1%} | "
                  f"EL: ${row['total_el']:>12,.0f}")

        return df

    def run_monte_carlo(self, df: pd.DataFrame, n_simulations: int = 10000) -> np.ndarray:
        """
        Monte Carlo simulation of portfolio losses.
        
        For each simulation:
        1. For each borrower, randomly decide if they default (based on PD)
        2. If default: loss = LGD x EAD
        3. Sum all losses = portfolio loss for this scenario
        
        After n_simulations, we have a distribution of possible losses.
        """
        print(f"\nRunning Monte Carlo simulation ({n_simulations:,} scenarios)...")

        pds = df['pd'].values
        lgds = df['lgd'].values
        eads = df['ead'].values
        n_borrowers = len(df)

        # Pre-allocate array for speed
        portfolio_losses = np.zeros(n_simulations)

        # Run simulations
        for i in range(n_simulations):
            # For each borrower, draw a random number [0,1]
            # If random < PD, they default
            random_draws = np.random.random(n_borrowers)
            defaults = (random_draws < pds).astype(float)

            # Loss = default_flag x LGD x EAD
            losses = defaults * lgds * eads

            # Total portfolio loss for this scenario
            portfolio_losses[i] = losses.sum()

            # Progress update every 2500 simulations
            if (i + 1) % 2500 == 0:
                print(f"  Completed {i + 1:,} / {n_simulations:,} simulations")

        self.simulation_results = portfolio_losses

        # Calculate risk metrics
        mean_loss = portfolio_losses.mean()
        std_loss = portfolio_losses.std()
        var_95 = np.percentile(portfolio_losses, 95)
        var_99 = np.percentile(portfolio_losses, 99)
        cvar_95 = portfolio_losses[portfolio_losses >= var_95].mean()
        cvar_99 = portfolio_losses[portfolio_losses >= var_99].mean()
        max_loss = portfolio_losses.max()
        min_loss = portfolio_losses.min()

        total_exposure = eads.sum()

        print(f"\n  Monte Carlo Results ({n_simulations:,} simulations):")
        print(f"  {'=' * 50}")
        print(f"  Mean Loss:              ${mean_loss:>14,.0f}  ({mean_loss/total_exposure:.2%} of exposure)")
        print(f"  Std Deviation:          ${std_loss:>14,.0f}")
        print(f"  Min Loss:               ${min_loss:>14,.0f}")
        print(f"  Max Loss:               ${max_loss:>14,.0f}")
        print(f"  {'─' * 50}")
        print(f"  VaR (95%):              ${var_95:>14,.0f}  ({var_95/total_exposure:.2%} of exposure)")
        print(f"  VaR (99%):              ${var_99:>14,.0f}  ({var_99/total_exposure:.2%} of exposure)")
        print(f"  CVaR (95%):             ${cvar_95:>14,.0f}  ({cvar_95/total_exposure:.2%} of exposure)")
        print(f"  CVaR (99%):             ${cvar_99:>14,.0f}  ({cvar_99/total_exposure:.2%} of exposure)")

        return portfolio_losses

    def plot_loss_distribution(self, portfolio_losses: np.ndarray, total_exposure: float):
        """
        Plot the loss distribution with VaR markers.
        
        This is THE plot that risk managers look at.
        It shows the range of possible outcomes.
        """
        var_95 = np.percentile(portfolio_losses, 95)
        var_99 = np.percentile(portfolio_losses, 99)
        mean_loss = portfolio_losses.mean()

        fig, ax = plt.subplots(figsize=(14, 6))

        # Histogram
        ax.hist(portfolio_losses, bins=100, density=True,
                color='steelblue', alpha=0.7, edgecolor='white')

        # Mark mean, VaR 95, VaR 99
        ax.axvline(mean_loss, color='green', linewidth=2, linestyle='-',
                    label=f'Mean Loss: ${mean_loss:,.0f}')
        ax.axvline(var_95, color='orange', linewidth=2, linestyle='--',
                    label=f'VaR 95%: ${var_95:,.0f}')
        ax.axvline(var_99, color='red', linewidth=2, linestyle='--',
                    label=f'VaR 99%: ${var_99:,.0f}')

        # Shade the tail beyond VaR 95
        x_tail = portfolio_losses[portfolio_losses >= var_95]
        ax.hist(x_tail, bins=50, density=True,
                color='salmon', alpha=0.8, edgecolor='white')

        ax.set_title('Portfolio Loss Distribution (Monte Carlo Simulation)',
                      fontsize=14, fontweight='bold')
        ax.set_xlabel('Portfolio Loss ($)')
        ax.set_ylabel('Density')
        ax.legend(fontsize=11, loc='upper right')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.plot_dir / '15_loss_distribution.png',
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("Saved: 15_loss_distribution.png")

    def plot_risk_grade_breakdown(self, df: pd.DataFrame):
        """
        Plot expected loss breakdown by risk grade.
        Shows where the risk is concentrated.
        """
        grade_summary = df.groupby('risk_grade', observed=True).agg(
            count=('pd', 'count'),
            total_el=('expected_loss', 'sum'),
            total_ead=('ead', 'sum')
        ).reset_index()

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # Left: EL by risk grade
        colors = ['#2ecc71', '#3498db', '#f39c12', '#e74c3c', '#8e44ad']
        axes[0].bar(grade_summary['risk_grade'], grade_summary['total_el'],
                    color=colors[:len(grade_summary)], edgecolor='black')
        axes[0].set_title('Expected Loss by Risk Grade', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Total Expected Loss ($)')
        axes[0].tick_params(axis='x', rotation=20)

        # Add dollar labels on bars
        for i, v in enumerate(grade_summary['total_el']):
            axes[0].text(i, v + v * 0.02, f'${v:,.0f}', ha='center', fontsize=9)

        # Right: Borrower count by risk grade
        axes[1].bar(grade_summary['risk_grade'], grade_summary['count'],
                    color=colors[:len(grade_summary)], edgecolor='black')
        axes[1].set_title('Borrower Count by Risk Grade', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Number of Borrowers')
        axes[1].tick_params(axis='x', rotation=20)

        for i, v in enumerate(grade_summary['count']):
            axes[1].text(i, v + v * 0.02, f'{v:,}', ha='center', fontsize=9)

        plt.suptitle('Portfolio Risk Breakdown', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.plot_dir / '16_risk_grade_breakdown.png',
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("Saved: 16_risk_grade_breakdown.png")

    def plot_stress_test(self, df: pd.DataFrame, stress_multipliers: list = None):
        """
        Simple stress test — what happens if default rates increase?
        
        Multipliers represent economic scenarios:
        - 1.0x = normal conditions
        - 1.5x = mild recession
        - 2.0x = severe recession
        - 3.0x = crisis scenario
        """
        if stress_multipliers is None:
            stress_multipliers = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0]

        results = []
        for mult in stress_multipliers:
            stressed_pd = (df['pd'] * mult).clip(upper=1.0)
            stressed_el = (stressed_pd * df['lgd'] * df['ead']).sum()
            results.append({
                'scenario': f'{mult:.1f}x PD',
                'multiplier': mult,
                'total_el': stressed_el
            })

        stress_df = pd.DataFrame(results)

        print(f"\n  Stress Test Results:")
        print(f"  {'Scenario':<15} {'Total Expected Loss':>20} {'vs Baseline':>15}")
        print(f"  {'─' * 50}")
        baseline = stress_df.iloc[0]['total_el']
        for _, row in stress_df.iterrows():
            change = (row['total_el'] - baseline) / baseline * 100
            print(f"  {row['scenario']:<15} ${row['total_el']:>18,.0f} {change:>+13.1f}%")

        # Plot
        fig, ax = plt.subplots(figsize=(10, 6))

        colors = ['#2ecc71', '#3498db', '#f39c12', '#e67e22', '#e74c3c', '#8e44ad']
        ax.bar(stress_df['scenario'], stress_df['total_el'],
               color=colors[:len(stress_df)], edgecolor='black')

        ax.set_title('Stress Test — Expected Loss Under Different Scenarios',
                      fontsize=14, fontweight='bold')
        ax.set_ylabel('Total Expected Loss ($)')
        ax.set_xlabel('Scenario (PD Multiplier)')
        ax.grid(True, alpha=0.3, axis='y')

        for i, v in enumerate(stress_df['total_el']):
            ax.text(i, v + v * 0.02, f'${v:,.0f}', ha='center', fontsize=9)

        plt.tight_layout()
        plt.savefig(self.plot_dir / '17_stress_test.png',
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("Saved: 17_stress_test.png")