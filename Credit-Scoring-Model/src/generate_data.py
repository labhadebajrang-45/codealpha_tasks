from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

def main():
    rng = np.random.default_rng(42)
    n = 3000

    annual_income = rng.integers(180_000, 2_000_001, n)
    monthly_debt = rng.integers(0, 90_001, n)
    payment_history_score = rng.integers(0, 13, n)  # on-time payments in last 12 months
    credit_utilization = rng.uniform(0.01, 1.20, n).round(3)
    account_age_years = rng.integers(0, 26, n)
    recent_late_payments = rng.integers(0, 7, n)

    income_monthly = annual_income / 12
    debt_to_income = monthly_debt / np.maximum(income_monthly, 1)

    # Synthetic relationship created only for demonstrating ML workflows.
    score = (
        1.7 * (payment_history_score / 12)
        - 1.6 * credit_utilization
        - 1.8 * debt_to_income
        + 0.035 * account_age_years
        - 0.25 * recent_late_payments
        + rng.normal(0, 0.55, n)
    )
    probability = 1 / (1 + np.exp(-score))
    target = (rng.random(n) < probability).astype(int)

    df = pd.DataFrame({
        "annual_income": annual_income,
        "monthly_debt": monthly_debt,
        "payment_history_score": payment_history_score,
        "credit_utilization": credit_utilization,
        "account_age_years": account_age_years,
        "recent_late_payments": recent_late_payments,
        "debt_to_income_ratio": debt_to_income.round(3),
        "creditworthy_demo_label": target,
    })
    output = DATA_DIR / "credit_demo.csv"
    df.to_csv(output, index=False)
    print(f"Created {len(df)} synthetic rows: {output}")
    print("Reminder: synthetic data is for education only, not real credit decisions.")

if __name__ == "__main__":
    main()
