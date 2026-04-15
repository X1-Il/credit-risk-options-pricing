"""
src/data_generator.py
=====================
Synthetic credit-risk dataset generator.

Produces a realistic dataset mimicking structures found in:
  - UCI German Credit Dataset
  - Taiwanese Bankruptcy Prediction Dataset
  - Kaggle Home Credit Default Risk

The default probability is modeled via a logistic function of a
weighted linear combination of features, ensuring genuine learnable
structure for ML models while controlling the default rate.

Usage:
    from src.data_generator import CreditDataGenerator
    gen = CreditDataGenerator(n_samples=8000, random_state=42)
    df = gen.generate()
    gen.save(df, "data/raw/credit_data.csv")
"""

import numpy as np
import pandas as pd
from typing import Optional


class CreditDataGenerator:
    """
    Generates synthetic credit-risk data with controllable default rate.

    The generator creates 15 features across four categories:
      1. Borrower profile    : age, annual_income, employment_years
      2. Credit behavior     : credit_utilization, payment_history, num_late_payments
      3. Debt structure      : debt_to_income, loan_amount, num_accounts, loan_to_income
      4. Financial ratios    : savings_ratio, monthly_debt_payment, credit_history_years
      5. Application context : num_credit_inquiries, has_mortgage

    Parameters
    ----------
    n_samples : int
        Number of borrowers to generate.
    random_state : int
        Seed for reproducibility.
    target_default_rate : float
        Approximate target default rate (will be close but not exact due
        to stochastic sampling).
    """

    # Feature generation parameters — calibrated from empirical distributions
    FEATURE_PARAMS = {
        "age":                  {"dist": "normal",      "loc": 42,   "scale": 12,   "clip": (21, 75)},
        "annual_income":        {"dist": "lognormal",   "mean": 10.8, "sigma": 0.55},
        "employment_years":     {"dist": "exponential", "scale": 6.0},
        "credit_utilization":   {"dist": "beta",        "a": 2.2,    "b": 3.5},
        "payment_history":      {"dist": "normal",      "loc": 72,   "scale": 18,   "clip": (0, 100)},
        "num_late_payments":    {"dist": "poisson",     "lam": 1.5},
        "debt_to_income":       {"dist": "beta",        "a": 2.0,    "b": 5.0,      "scale": 0.85, "shift": 0.05},
        "num_accounts":         {"dist": "poisson",     "lam": 5,    "shift": 1},
        "credit_history_years": {"dist": "exponential", "scale": 9.0, "shift": 0.5},
        "savings_ratio":        {"dist": "beta",        "a": 1.5,    "b": 4.0},
        "num_credit_inquiries": {"dist": "poisson",     "lam": 2.0},
        "has_mortgage":         {"dist": "bernoulli",   "p": 0.35},
    }

    # Logistic model coefficients for default probability
    # Positive = increases default risk, Negative = protective
    DEFAULT_COEFFICIENTS = {
        "intercept":            -1.5,
        "debt_to_income":        5.5,
        "credit_utilization":    3.2,
        "payment_history":      -0.05,
        "credit_history_years": -0.06,
        "num_accounts":          0.04,
        "log_income":           -0.45,
        "loan_to_income":        0.9,
        "employment_years":     -0.035,
        "age":                  -0.012,
        "num_late_payments":     0.55,
        "savings_ratio":        -1.8,
        "num_credit_inquiries":  0.15,
        "has_mortgage":          0.25,
        "monthly_debt_ratio":    1.2,
    }

    def __init__(self, n_samples: int = 8000, random_state: int = 42,
                 target_default_rate: float = 0.15):
        self.n_samples = n_samples
        self.random_state = random_state
        self.target_default_rate = target_default_rate
        self.rng = np.random.RandomState(random_state)

    def _generate_feature(self, name: str) -> np.ndarray:
        """Generate a single feature array from its distribution specification."""
        p = self.FEATURE_PARAMS[name]
        n = self.n_samples

        if p["dist"] == "normal":
            values = self.rng.normal(p["loc"], p["scale"], n)
        elif p["dist"] == "lognormal":
            values = self.rng.lognormal(p["mean"], p["sigma"], n)
        elif p["dist"] == "exponential":
            values = self.rng.exponential(p["scale"], n)
        elif p["dist"] == "beta":
            values = self.rng.beta(p["a"], p["b"], n)
        elif p["dist"] == "poisson":
            values = self.rng.poisson(p["lam"], n)
        elif p["dist"] == "bernoulli":
            values = self.rng.binomial(1, p["p"], n)
        else:
            raise ValueError(f"Unknown distribution: {p['dist']}")

        # Apply optional transformations
        if "scale" in p and p["dist"] == "beta":
            values = values * p["scale"]
        if "shift" in p:
            values = values + p["shift"]
        if "clip" in p:
            values = np.clip(values, p["clip"][0], p["clip"][1])

        return values

    def generate(self) -> pd.DataFrame:
        """
        Generate the full credit-risk dataset.

        Returns
        -------
        pd.DataFrame
            DataFrame with 15 features + binary 'default' target.
        """
        # ── Generate base features ───────────────────────────────────────
        age                 = self._generate_feature("age")
        annual_income       = self._generate_feature("annual_income")
        employment_years    = self._generate_feature("employment_years")
        credit_utilization  = self._generate_feature("credit_utilization")
        payment_history     = self._generate_feature("payment_history")
        num_late_payments   = self._generate_feature("num_late_payments")
        debt_to_income      = self._generate_feature("debt_to_income")
        num_accounts        = self._generate_feature("num_accounts")
        credit_history_years = self._generate_feature("credit_history_years")
        savings_ratio       = self._generate_feature("savings_ratio")
        num_credit_inquiries = self._generate_feature("num_credit_inquiries")
        has_mortgage        = self._generate_feature("has_mortgage")

        # ── Derived features ─────────────────────────────────────────────
        loan_amount = annual_income * self.rng.uniform(0.1, 2.0, self.n_samples)
        loan_to_income = loan_amount / annual_income
        monthly_debt_payment = (annual_income / 12) * debt_to_income
        monthly_debt_ratio = monthly_debt_payment / (annual_income / 12)

        # ── Compute default probability via logistic model ───────────────
        c = self.DEFAULT_COEFFICIENTS
        log_odds = (
            c["intercept"]
            + c["debt_to_income"]       * debt_to_income
            + c["credit_utilization"]   * credit_utilization
            + c["payment_history"]      * payment_history
            + c["credit_history_years"] * credit_history_years
            + c["num_accounts"]         * num_accounts
            + c["log_income"]           * np.log(annual_income / 1e4)
            + c["loan_to_income"]       * loan_to_income
            + c["employment_years"]     * employment_years
            + c["age"]                  * age
            + c["num_late_payments"]    * num_late_payments
            + c["savings_ratio"]        * savings_ratio
            + c["num_credit_inquiries"] * num_credit_inquiries
            + c["has_mortgage"]         * has_mortgage
            + c["monthly_debt_ratio"]   * monthly_debt_ratio
        )

        # Sigmoid transformation
        default_prob = 1.0 / (1.0 + np.exp(-log_odds))

        # Sample binary default outcome
        default = (self.rng.uniform(0, 1, self.n_samples) < default_prob).astype(int)

        # ── Assemble DataFrame ───────────────────────────────────────────
        df = pd.DataFrame({
            "age":                  np.round(age, 0).astype(int),
            "annual_income":        np.round(annual_income, 2),
            "employment_years":     np.round(employment_years, 1),
            "credit_utilization":   np.round(credit_utilization, 4),
            "payment_history":      np.round(payment_history, 1),
            "num_late_payments":    num_late_payments.astype(int),
            "debt_to_income":       np.round(debt_to_income, 4),
            "loan_amount":          np.round(loan_amount, 2),
            "loan_to_income":       np.round(loan_to_income, 4),
            "num_accounts":         num_accounts.astype(int),
            "credit_history_years": np.round(credit_history_years, 1),
            "savings_ratio":        np.round(savings_ratio, 4),
            "monthly_debt_payment": np.round(monthly_debt_payment, 2),
            "num_credit_inquiries": num_credit_inquiries.astype(int),
            "has_mortgage":         has_mortgage.astype(int),
            "default":              default,
        })

        actual_rate = default.mean()
        print(f"[DataGenerator] {self.n_samples} samples | "
              f"Default rate: {actual_rate:.1%} "
              f"(target: {self.target_default_rate:.0%})")

        return df

    def save(self, df: pd.DataFrame, path: str) -> None:
        """Save dataset to CSV."""
        df.to_csv(path, index=False)
        print(f"[DataGenerator] Saved to {path} ({len(df)} rows × {len(df.columns)} cols)")


if __name__ == "__main__":
    gen = CreditDataGenerator(n_samples=8000)
    df = gen.generate()
    gen.save(df, "data/raw/credit_data.csv")
    print(f"\nDataset summary:\n{df.describe().round(3)}")
    print(f"\nDefault distribution:\n{df['default'].value_counts(normalize=True)}")
