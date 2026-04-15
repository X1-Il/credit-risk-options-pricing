# Credit Risk Modeling with Explainable ML & Options Pricing

> **Comparing Stochastic Models vs. Deep Learning**

---

## Overview

### Part 1 — Credit Risk Modeling

Train and compare five classifiers for credit default prediction on a synthetic dataset (8,000 borrowers, 15 features, ~15% default rate):

| Model | Description |
|---|---|
| Logistic Regression | Interpretable baseline with coefficient analysis |
| Random Forest | Bagging ensemble (500 trees) |
| Gradient Boosting | Sequential boosting (300 trees) |
| XGBoost (Proxy) | Aggressive boosting configuration |
| Neural Network (MLP) | Feed-forward network (128→64→32) |

**Evaluation**: AUC-ROC, Precision-Recall, F1, Calibration curves, 5-fold CV  
**Explainability**: Ensemble feature importance consensus + LR coefficients

### Part 2 — Options Pricing

Compare three European call option pricing methods across 10 scenarios:

| Method | Approach |
|---|---|
| Black-Scholes | Analytical closed-form (benchmark) |
| Monte-Carlo | 200K GBM paths + antithetic variates |
| Neural Network | MLP trained on 50K BS prices |

**Includes**: Option Greeks (Δ, Γ, ν, Θ, ρ), MC convergence analysis, price surfaces

---

## Project Structure

```
credit-risk-options-pricing/
├── configs/
│   └── config.yaml              # All hyperparameters
├── data/
│   ├── raw/                     # Generated datasets
│   └── processed/               # Exported results (CSV, JSON)
├── figures/                     # All visualizations (PNG, 300 DPI)
├── src/
│   ├── __init__.py
│   ├── data_generator.py        # Synthetic data generation engine
│   ├── credit_models.py         # ML classification pipeline
│   ├── options_pricing.py       # BS, MC, NN pricing engines
│   ├── visualizations.py        # Publication-quality figures
│   └── generate_latex_tables.py # LaTeX table generation
├── tests/
│   └── test_black_scholes.py    # Unit tests (BS, MC, pipeline)
├── main.py                      # Pipeline orchestrator
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
# Clone
git clone https://github.com/x1-il/credit-risk-options-pricing.git
cd credit-risk-options-pricing

# Install dependencies
pip install -r requirements.txt

# Run full pipeline
python main.py

# Run credit risk only
python main.py --credit-only

# Run options pricing only
python main.py --options-only

# Generate LaTeX tables from results
python -m src.generate_latex_tables
```

---

## Key Results

### Credit Risk

- **Best model**: Gradient Boosting (highest AUC-ROC)
- **Top risk factors**: `debt_to_income`, `credit_utilization`, `num_late_payments`
- **Top protective factors**: `payment_history`, `savings_ratio`, `annual_income`
- Calibration analysis shows Logistic Regression and Gradient Boosting are best calibrated

### Options Pricing

- **NN Pricer**: R² > 0.999, MAE < 0.5, sub-millisecond batch inference
- **MC Convergence**: < 0.5% average error with 200K antithetic paths
- **Greeks**: Analytical computation with sensitivity visualizations

---

## Figures

The pipeline generates 13 publication-quality figures:

| # | Figure | Description |
|---|--------|-------------|
| 1 | `roc_curves.png` | ROC curves (all 5 models) |
| 2 | `pr_curves.png` | Precision-Recall curves |
| 3 | `feature_importance.png` | Ensemble consensus importance |
| 4 | `lr_coefficients.png` | Logistic Regression coefficients |
| 5 | `confusion_matrices.png` | Confusion matrices grid |
| 6 | `calibration_curves.png` | Reliability diagrams |
| 7 | `correlation_heatmap.png` | Feature correlation matrix |
| 8 | `nn_scatter.png` | NN predicted vs true prices |
| 9 | `nn_error_dist.png` | NN error distribution |
| 10 | `pricing_comparison.png` | BS vs MC vs NN bar chart |
| 11 | `price_surface.png` | BS price surface (S × K) |
| 12 | `mc_convergence.png` | MC convergence analysis |
| 13 | `greeks_sensitivity.png` | Delta & Gamma vs S |

---

## Configuration

All hyperparameters are centralized in `configs/config.yaml`. Modify and re-run `python main.py` to reproduce with different settings.

---

## Testing

```bash
pytest tests/ -v
```

---

## Tech Stack

- **Python 3.10+** — NumPy, Pandas, SciPy, scikit-learn
- **Visualization** — Matplotlib, Seaborn
- **Report** — LaTeX (TeX Live)
- **Testing** — pytest

---

## Author

**Ibrahim Laklaa** — Quantitative Developer
[ibrahimlaklaa@outlook.fr](mailto:ibrahimlaklaa@outlook.fr) · [laklaa.com](https://laklaa.com)
