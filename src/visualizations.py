"""
src/visualizations.py
=====================
Publication-quality figure generation for the project report.

All figures are saved as high-DPI PNGs suitable for LaTeX inclusion.
Follows a consistent color palette and typography.

Figure catalog:
  Credit Risk:
    1. ROC Curves (all models)
    2. Precision-Recall Curves
    3. Feature Importance (ensemble consensus)
    4. Logistic Regression Coefficients
    5. Confusion Matrices (2×3 grid)
    6. Calibration Curves
    7. Feature Correlation Heatmap

  Options Pricing:
    8. NN Predicted vs True (scatter)
    9. NN Error Distribution
    10. BS vs MC vs NN Price Comparison (grouped bar)
    11. BS Price Surface (contour)
    12. MC Convergence Analysis
    13. Greeks Sensitivity (Delta vs S)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from typing import Dict, List
from scipy.stats import norm

from src.options_pricing import BlackScholes, bs_call_price


# ── Global Style ─────────────────────────────────────────────────────────────
PALETTE = {
    "navy":     "#1B3A5C",
    "blue":     "#2E86AB",
    "red":      "#C4453C",
    "teal":     "#2A9D8F",
    "gold":     "#E9C46A",
    "dark":     "#264653",
    "slate":    "#5C7080",
    "light_bg": "#FAFBFC",
    "grid":     "#E2E8F0",
}

MODEL_COLORS = {
    "Logistic Regression": PALETTE["navy"],
    "Random Forest":       PALETTE["blue"],
    "Gradient Boosting":   PALETTE["red"],
    "XGBoost (Proxy)":     PALETTE["gold"],
    "Neural Network":      PALETTE["teal"],
}


def setup_style():
    """Apply global matplotlib style for consistent figures."""
    plt.rcParams.update({
        "figure.facecolor":    PALETTE["light_bg"],
        "axes.facecolor":      PALETTE["light_bg"],
        "axes.edgecolor":      PALETTE["slate"],
        "axes.grid":           True,
        "grid.color":          PALETTE["grid"],
        "grid.alpha":          0.6,
        "grid.linewidth":      0.5,
        "font.family":         "serif",
        "font.serif":          ["Computer Modern Roman", "DejaVu Serif"],
        "font.size":           11,
        "axes.titlesize":      13,
        "axes.titleweight":    "bold",
        "axes.labelsize":      11,
        "xtick.labelsize":     9,
        "ytick.labelsize":     9,
        "legend.fontsize":     9,
        "legend.framealpha":   0.9,
        "figure.dpi":          150,
        "savefig.dpi":         300,
        "savefig.bbox":        "tight",
    })


setup_style()


# =============================================================================
# CREDIT RISK FIGURES
# =============================================================================

def plot_roc_curves(results: dict, save_path: str) -> None:
    """Plot ROC curves for all credit risk models."""
    fig, ax = plt.subplots(figsize=(7, 5.5))

    for name, r in results.items():
        color = MODEL_COLORS.get(name, PALETTE["slate"])
        ax.plot(r["fpr"], r["tpr"], color=color, linewidth=2.0,
                label=f'{name} (AUC = {r["auc"]:.4f})')

    ax.plot([0, 1], [0, 1], "k--", alpha=0.35, linewidth=0.8)
    ax.set_xlabel("False Positive Rate (1 − Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("ROC Curves — Credit Default Prediction")
    ax.legend(loc="lower right", framealpha=0.95)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  ✓ Saved {save_path}")


def plot_precision_recall_curves(results: dict, save_path: str) -> None:
    """Plot Precision-Recall curves."""
    fig, ax = plt.subplots(figsize=(7, 5.5))

    for name, r in results.items():
        color = MODEL_COLORS.get(name, PALETTE["slate"])
        ax.plot(r["pr_recall"], r["pr_precision"], color=color, linewidth=2.0,
                label=f'{name} (AP = {r["avg_precision"]:.4f})')

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves")
    ax.legend(loc="upper right", framealpha=0.95)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  ✓ Saved {save_path}")


def plot_feature_importance(importance_df: pd.DataFrame, save_path: str) -> None:
    """Plot consensus feature importance from ensemble models."""
    fig, ax = plt.subplots(figsize=(8, 6))

    imp = importance_df["avg_importance"].sort_values(ascending=True)
    colors = [PALETTE["red"] if i >= len(imp) - 3 else PALETTE["blue"]
              for i in range(len(imp))]
    ax.barh(imp.index, imp.values, color=colors,
            edgecolor=PALETTE["dark"], linewidth=0.4, height=0.65)
    ax.set_xlabel("Average Importance (Gini)")
    ax.set_title("Feature Importance — Ensemble Consensus")

    # Annotate values
    for i, (feat, val) in enumerate(imp.items()):
        ax.text(val + imp.max() * 0.01, i, f"{val:.4f}",
                va="center", fontsize=8, color=PALETTE["dark"])

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  ✓ Saved {save_path}")


def plot_lr_coefficients(coefs: pd.Series, save_path: str) -> None:
    """Plot Logistic Regression standardized coefficients."""
    fig, ax = plt.subplots(figsize=(8, 6))

    colors = [PALETTE["red"] if v > 0 else PALETTE["teal"] for v in coefs.values]
    ax.barh(coefs.index, coefs.values, color=colors,
            edgecolor=PALETTE["dark"], linewidth=0.4, height=0.65)
    ax.axvline(x=0, color="black", linewidth=0.8)
    ax.set_xlabel("Standardized Coefficient")
    ax.set_title("Logistic Regression — Feature Coefficients")

    # Add direction labels
    ax.text(0.98, 0.02, "→ Increases Default Risk",
            transform=ax.transAxes, ha="right", fontsize=8,
            color=PALETTE["red"], style="italic")
    ax.text(0.02, 0.02, "← Decreases Default Risk",
            transform=ax.transAxes, ha="left", fontsize=8,
            color=PALETTE["teal"], style="italic")

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  ✓ Saved {save_path}")


def plot_confusion_matrices(results: dict, save_path: str) -> None:
    """Plot confusion matrices in a grid."""
    names = list(results.keys())
    n_models = len(names)
    ncols = 3
    nrows = (n_models + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4.2 * nrows))
    if nrows == 1:
        axes = axes.reshape(1, -1)

    for idx, name in enumerate(names):
        row, col = idx // ncols, idx % ncols
        ax = axes[row, col]
        cm = results[name]["confusion_matrix"]

        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["No Default", "Default"],
                    yticklabels=["No Default", "Default"],
                    cbar=False, linewidths=1.5, linecolor="white",
                    annot_kws={"fontsize": 11, "fontweight": "bold"})
        ax.set_title(name, fontsize=10, fontweight="bold")
        ax.set_ylabel("True Label" if col == 0 else "")
        ax.set_xlabel("Predicted Label")

    # Hide unused subplots
    for idx in range(n_models, nrows * ncols):
        row, col = idx // ncols, idx % ncols
        axes[row, col].set_visible(False)

    fig.suptitle("Confusion Matrices — All Models",
                 fontweight="bold", y=1.02, fontsize=14)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  ✓ Saved {save_path}")


def plot_calibration_curves(results: dict, save_path: str) -> None:
    """Plot reliability diagrams (calibration curves)."""
    fig, ax = plt.subplots(figsize=(7, 5.5))

    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=0.8, label="Perfectly calibrated")

    for name, r in results.items():
        color = MODEL_COLORS.get(name, PALETTE["slate"])
        ax.plot(r["cal_pred"], r["cal_true"], "o-", color=color,
                linewidth=1.5, markersize=5, label=name)

    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title("Calibration Curves (Reliability Diagrams)")
    ax.legend(loc="lower right", framealpha=0.95)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  ✓ Saved {save_path}")


def plot_correlation_heatmap(df: pd.DataFrame, save_path: str) -> None:
    """Plot feature correlation matrix."""
    corr = df.drop(columns=["default"], errors="ignore").corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap="RdBu_r", center=0, ax=ax,
                linewidths=0.5, linecolor="white",
                annot_kws={"fontsize": 7},
                cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Matrix", fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  ✓ Saved {save_path}")


# =============================================================================
# OPTIONS PRICING FIGURES
# =============================================================================

def plot_nn_scatter(y_test, y_pred, metrics, save_path: str) -> None:
    """Plot NN predicted vs true prices."""
    fig, ax = plt.subplots(figsize=(7, 6))

    n_plot = min(3000, len(y_test))
    idx = np.random.choice(len(y_test), n_plot, replace=False)

    ax.scatter(y_test[idx], y_pred[idx], alpha=0.25, s=8,
               c=PALETTE["blue"], edgecolors="none")
    lims = [0, max(y_test.max(), y_pred.max()) * 1.05]
    ax.plot(lims, lims, "k--", linewidth=1.0, alpha=0.5, label="Perfect fit")

    ax.set_xlabel("True Price (Black-Scholes)")
    ax.set_ylabel("NN Predicted Price")
    ax.set_title("Neural Network Pricer — Predicted vs True")
    ax.legend(fontsize=9)

    # Metrics annotation box
    textstr = (f"$R^2$ = {metrics['r2']:.6f}\n"
               f"MAE = {metrics['mae']:.4f}\n"
               f"RMSE = {metrics['rmse']:.4f}\n"
               f"MAPE = {metrics['mape']:.2f}%")
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=9,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor=PALETTE["slate"], alpha=0.9))

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  ✓ Saved {save_path}")


def plot_nn_error_dist(y_test, y_pred, save_path: str) -> None:
    """Plot NN prediction error distribution."""
    errors = y_pred - y_test

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(errors, bins=100, color=PALETTE["blue"], edgecolor="white",
            alpha=0.85, density=True)
    ax.axvline(0, color=PALETTE["red"], linewidth=1.5, linestyle="--", alpha=0.8)
    ax.set_xlabel("Prediction Error (NN − BS)")
    ax.set_ylabel("Density")
    ax.set_title("Neural Network — Error Distribution")

    ax.text(0.96, 0.94,
            f"μ = {errors.mean():.4f}\nσ = {errors.std():.4f}\n"
            f"Skew = {pd.Series(errors).skew():.3f}",
            transform=ax.transAxes, fontsize=9, ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor=PALETTE["slate"], alpha=0.9))

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  ✓ Saved {save_path}")


def plot_pricing_comparison(comparison_df: pd.DataFrame, save_path: str) -> None:
    """Grouped bar chart comparing BS, MC, NN prices."""
    fig, ax = plt.subplots(figsize=(12, 5.5))

    scenarios = comparison_df["Scenario"].values
    x = np.arange(len(scenarios))
    w = 0.25

    ax.bar(x - w, comparison_df["BS Price"], w, label="Black-Scholes",
           color=PALETTE["navy"], edgecolor="white")
    ax.bar(x, comparison_df["MC Price"], w, label="Monte-Carlo",
           color=PALETTE["blue"], edgecolor="white")
    ax.bar(x + w, comparison_df["NN Price"], w, label="Neural Network",
           color=PALETTE["red"], edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Option Price ($)")
    ax.set_title("Options Pricing — Three Methods Compared")
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  ✓ Saved {save_path}")


def plot_price_surface(save_path: str) -> None:
    """Black-Scholes call price surface (S × K)."""
    S_range = np.linspace(50, 180, 80)
    K_range = np.linspace(50, 180, 80)
    S_grid, K_grid = np.meshgrid(S_range, K_range)

    prices = bs_call_price(S_grid, K_grid, T=1.0, r=0.05, sigma=0.25)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.contourf(S_grid, K_grid, prices, levels=30, cmap="RdYlBu_r")
    fig.colorbar(im, ax=ax, label="Call Price ($)", shrink=0.85)
    ax.set_xlabel("Stock Price $S$")
    ax.set_ylabel("Strike Price $K$")
    ax.set_title("Black-Scholes Call Price Surface ($T$=1Y, $r$=5%, $\\sigma$=25%)")
    ax.plot([50, 180], [50, 180], "k--", alpha=0.5, linewidth=1.0,
            label="ATM ($S=K$)")
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  ✓ Saved {save_path}")


def plot_mc_convergence(save_path: str) -> None:
    """Monte-Carlo convergence analysis."""
    from src.options_pricing import MonteCarlo

    bs = BlackScholes(100, 100, 1.0, 0.05, 0.20)
    bs_price = bs.call_price()

    sim_counts = [500, 1000, 2000, 5000, 10000, 25000, 50000, 100000, 200000, 500000]
    errors = []
    std_errors = []
    for n in sim_counts:
        np.random.seed(42)
        mc = MonteCarlo(100, 100, 1.0, 0.05, 0.20, n_sims=n, antithetic=True)
        price, se, _ = mc.price_call()
        errors.append(abs(price - bs_price))
        std_errors.append(se)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Absolute error
    ax1.loglog(sim_counts, errors, "o-", color=PALETTE["navy"],
               linewidth=1.5, markersize=5)
    ax1.set_xlabel("Number of Simulations")
    ax1.set_ylabel("Absolute Error vs BS")
    ax1.set_title("MC Convergence — Absolute Error")

    # Standard error
    ax2.loglog(sim_counts, std_errors, "s-", color=PALETTE["red"],
               linewidth=1.5, markersize=5)
    # Theoretical 1/√n rate
    theoretical = std_errors[0] * np.sqrt(sim_counts[0]) / np.sqrt(sim_counts)
    ax2.loglog(sim_counts, theoretical, "k--", alpha=0.4, linewidth=1.0,
               label="$O(1/\\sqrt{n})$ rate")
    ax2.set_xlabel("Number of Simulations")
    ax2.set_ylabel("Standard Error")
    ax2.set_title("MC Convergence — Standard Error")
    ax2.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  ✓ Saved {save_path}")


def plot_greeks_sensitivity(save_path: str) -> None:
    """Plot Delta and Gamma as a function of stock price."""
    S_range = np.linspace(60, 140, 200)
    deltas = []
    gammas = []
    for s in S_range:
        bs = BlackScholes(s, 100, 1.0, 0.05, 0.20)
        g = bs.greeks()
        deltas.append(g["delta_call"])
        gammas.append(g["gamma"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(S_range, deltas, color=PALETTE["navy"], linewidth=2.0)
    ax1.axvline(100, color=PALETTE["red"], linestyle="--", alpha=0.4, label="ATM ($K$=100)")
    ax1.axhline(0.5, color=PALETTE["slate"], linestyle=":", alpha=0.4)
    ax1.set_xlabel("Stock Price $S$")
    ax1.set_ylabel("Delta (Δ)")
    ax1.set_title("Call Delta vs Stock Price")
    ax1.legend(fontsize=9)

    ax2.plot(S_range, gammas, color=PALETTE["teal"], linewidth=2.0)
    ax2.axvline(100, color=PALETTE["red"], linestyle="--", alpha=0.4, label="ATM ($K$=100)")
    ax2.set_xlabel("Stock Price $S$")
    ax2.set_ylabel("Gamma (Γ)")
    ax2.set_title("Call Gamma vs Stock Price")
    ax2.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  ✓ Saved {save_path}")
