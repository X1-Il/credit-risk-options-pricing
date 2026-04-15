#!/usr/bin/env python3
"""
main.py
=======
Main orchestrator for the Credit Risk & Options Pricing project.

Runs the full pipeline:
  1. Generate synthetic credit data
  2. Train & evaluate credit risk models
  3. Generate credit risk visualizations
  4. Run options pricing comparison (BS vs MC vs NN)
  5. Generate options pricing visualizations
  6. Export results to CSV/JSON for the LaTeX report

Usage:
    python main.py                   # Run full pipeline
    python main.py --credit-only     # Run credit risk only
    python main.py --options-only    # Run options pricing only

All outputs go to figures/ and data/processed/.
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import yaml

# ── Project imports ──────────────────────────────────────────────────────────
from src.data_generator import CreditDataGenerator
from src.credit_models import CreditRiskPipeline
from src.options_pricing import (
    BlackScholes, MonteCarlo, NeuralNetworkPricer, run_pricing_comparison
)
from src.visualizations import (
    plot_roc_curves, plot_precision_recall_curves,
    plot_feature_importance, plot_lr_coefficients,
    plot_confusion_matrices, plot_calibration_curves,
    plot_correlation_heatmap,
    plot_nn_scatter, plot_nn_error_dist,
    plot_pricing_comparison, plot_price_surface,
    plot_mc_convergence, plot_greeks_sensitivity,
)


def load_config(path: str = "configs/config.yaml") -> dict:
    """Load project configuration from YAML."""
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    print(f"[Config] Loaded from {path}")
    return config


def run_credit_risk(config: dict) -> dict:
    """
    Execute the credit risk modeling pipeline.

    Steps:
      1. Generate synthetic dataset (8000 samples, ~15% default)
      2. Preprocess (stratified split, scaling)
      3. Train 5 models (LogReg, RF, GB, XGB-proxy, MLP)
      4. Evaluate metrics + cross-validation
      5. Extract feature importance & coefficients
      6. Generate all credit risk figures
      7. Export results to CSV

    Returns
    -------
    dict : All results including model metrics and DataFrames
    """
    print("\n" + "=" * 70)
    print("  PART 1: CREDIT RISK MODELING")
    print("=" * 70)

    # ── 1. Data generation ───────────────────────────────────────────────
    data_cfg = config.get("data", {})
    gen = CreditDataGenerator(
        n_samples=data_cfg.get("n_samples", 8000),
        random_state=data_cfg.get("random_state", 42),
        target_default_rate=data_cfg.get("target_default_rate", 0.15),
    )
    df = gen.generate()
    gen.save(df, "data/raw/credit_data.csv")

    # ── 2-4. Pipeline ────────────────────────────────────────────────────
    pipeline = CreditRiskPipeline(config)
    pipeline.load_data("data/raw/credit_data.csv")
    pipeline.preprocess()
    results = pipeline.train_all()

    # ── 5. Explainability ────────────────────────────────────────────────
    importance_df = pipeline.get_feature_importance()
    lr_coefs = pipeline.get_lr_coefficients()
    perf_table = pipeline.get_performance_table()

    print("\n  Performance Summary:")
    print(perf_table.to_string(index=False))

    # ── 6. Figures ───────────────────────────────────────────────────────
    print("\n  Generating figures...")
    fig_dir = config["paths"]["figures"]

    plot_roc_curves(results, f"{fig_dir}/roc_curves.png")
    plot_precision_recall_curves(results, f"{fig_dir}/pr_curves.png")
    plot_feature_importance(importance_df, f"{fig_dir}/feature_importance.png")
    plot_lr_coefficients(lr_coefs, f"{fig_dir}/lr_coefficients.png")
    plot_confusion_matrices(results, f"{fig_dir}/confusion_matrices.png")
    plot_calibration_curves(results, f"{fig_dir}/calibration_curves.png")
    plot_correlation_heatmap(df, f"{fig_dir}/correlation_heatmap.png")

    # ── 7. Export ────────────────────────────────────────────────────────
    perf_table.to_csv("data/processed/credit_performance.csv", index=False)
    importance_df.to_csv("data/processed/feature_importance.csv")
    lr_coefs.to_csv("data/processed/lr_coefficients.csv")

    print(f"\n  Credit risk pipeline complete — {len(results)} models trained")

    return {
        "pipeline": pipeline,
        "results": results,
        "performance": perf_table,
        "importance": importance_df,
        "lr_coefs": lr_coefs,
        "data": df,
    }


def run_options_pricing(config: dict) -> dict:
    """
    Execute the options pricing pipeline.

    Steps:
      1. Train Neural Network pricer (50K samples)
      2. Run 10-scenario BS vs MC vs NN comparison
      3. MC convergence analysis
      4. Greeks computation
      5. Generate all options figures
      6. Export results

    Returns
    -------
    dict : All results including comparison tables and NN metrics
    """
    print("\n" + "=" * 70)
    print("  PART 2: OPTIONS PRICING")
    print("=" * 70)

    fig_dir = config["paths"]["figures"]

    # ── 1. Neural Network Pricer ─────────────────────────────────────────
    nn_pricer = NeuralNetworkPricer(config)
    nn_pricer.generate_training_data()
    nn_pricer.train()
    nn_metrics = nn_pricer.evaluate()

    # ── 2. Three-method comparison ───────────────────────────────────────
    print("\n  Running pricing comparison (10 scenarios)...")
    comparison_df = run_pricing_comparison(nn_pricer)
    print(comparison_df[["Scenario", "BS Price", "MC Price", "NN Price",
                          "MC Err (%)", "NN Err (%)"]].to_string(index=False))

    # ── 3. MC Convergence ────────────────────────────────────────────────
    print("\n  Running MC convergence analysis...")
    mc = MonteCarlo(100, 100, 1.0, 0.05, 0.20, n_sims=200000)
    convergence_df = mc.convergence_analysis()

    # ── 4. Greeks for a reference option ─────────────────────────────────
    bs_ref = BlackScholes(100, 100, 1.0, 0.05, 0.20)
    greeks = bs_ref.greeks()
    print(f"\n  Reference Greeks (ATM, 1Y): {greeks}")

    # ── 5. Figures ───────────────────────────────────────────────────────
    print("\n  Generating figures...")
    plot_nn_scatter(nn_pricer.y_test, nn_pricer.y_pred, nn_metrics,
                    f"{fig_dir}/nn_scatter.png")
    plot_nn_error_dist(nn_pricer.y_test, nn_pricer.y_pred,
                       f"{fig_dir}/nn_error_dist.png")
    plot_pricing_comparison(comparison_df, f"{fig_dir}/pricing_comparison.png")
    plot_price_surface(f"{fig_dir}/price_surface.png")
    plot_mc_convergence(f"{fig_dir}/mc_convergence.png")
    plot_greeks_sensitivity(f"{fig_dir}/greeks_sensitivity.png")

    # ── 6. Export ────────────────────────────────────────────────────────
    comparison_df.to_csv("data/processed/pricing_comparison.csv", index=False)
    convergence_df.to_csv("data/processed/mc_convergence.csv", index=False)

    nn_metrics_export = {k: float(v) for k, v in nn_metrics.items()}
    with open("data/processed/nn_metrics.json", "w") as f:
        json.dump(nn_metrics_export, f, indent=2)

    with open("data/processed/greeks_reference.json", "w") as f:
        json.dump(greeks, f, indent=2)

    print(f"\n  Options pricing pipeline complete")

    return {
        "nn_pricer": nn_pricer,
        "nn_metrics": nn_metrics,
        "comparison": comparison_df,
        "convergence": convergence_df,
        "greeks": greeks,
    }


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Credit Risk & Options Pricing Pipeline"
    )
    parser.add_argument("--credit-only", action="store_true",
                        help="Run credit risk pipeline only")
    parser.add_argument("--options-only", action="store_true",
                        help="Run options pricing pipeline only")
    parser.add_argument("--config", default="configs/config.yaml",
                        help="Path to config file")
    args = parser.parse_args()

    # ── Setup ────────────────────────────────────────────────────────────
    config = load_config(args.config)

    # Ensure directories exist
    for key in ["data_raw", "data_processed", "figures", "report"]:
        os.makedirs(config["paths"][key], exist_ok=True)

    t_start = time.time()

    print("\n" + "╔" + "═" * 68 + "╗")
    print("║  CREDIT RISK MODELING & OPTIONS PRICING — FULL PIPELINE" +
          " " * 11 + "║")
    print("╚" + "═" * 68 + "╝")

    # ── Execute ──────────────────────────────────────────────────────────
    credit_out = None
    options_out = None

    if not args.options_only:
        credit_out = run_credit_risk(config)

    if not args.credit_only:
        options_out = run_options_pricing(config)

    # ── Summary ──────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    print("\n" + "=" * 70)
    print(f"   PIPELINE COMPLETE — Total time: {elapsed:.1f}s")
    print("=" * 70)

    if credit_out:
        best = credit_out["performance"].iloc[0]
        print(f"  Best credit model: {best['Model']} "
              f"(AUC = {best['AUC-ROC']:.4f})")

    if options_out:
        m = options_out["nn_metrics"]
        print(f"  NN Pricer: R² = {m['r2']:.6f}, MAE = {m['mae']:.4f}")
        avg_mc = options_out["comparison"]["MC Err (%)"].mean()
        avg_nn = options_out["comparison"]["NN Err (%)"].mean()
        print(f"  Avg MC error: {avg_mc:.4f}% | Avg NN error: {avg_nn:.4f}%")

    print(f"\n  Figures → figures/")
    print(f"  Data   → data/processed/")

    return credit_out, options_out


if __name__ == "__main__":
    main()
