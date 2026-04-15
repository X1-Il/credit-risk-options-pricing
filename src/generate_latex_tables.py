"""
src/generate_latex_tables.py
============================
Reads computed results from data/processed/ and generates
LaTeX table fragments that are \input{} into the main report.
"""

import json
import pandas as pd
import os


def generate_performance_table(csv_path: str, output_path: str) -> None:
    """Generate the credit model performance table."""
    df = pd.read_csv(csv_path)

    # Find best values for bolding
    best = {
        "AUC-ROC":   df["AUC-ROC"].max(),
        "CV AUC":    df["CV AUC"].max(),
        "Accuracy":  df["Accuracy"].max(),
        "Precision":  df["Precision"].max(),
        "Recall":    df["Recall"].max(),
        "F1-Score":  df["F1-Score"].max(),
    }

    lines = []
    lines.append(r"\begin{tabular}{@{}lcccccccc@{}}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Model} & \textbf{AUC-ROC} & \textbf{CV AUC} & "
                 r"\textbf{Accuracy} & \textbf{Precision} & \textbf{Recall} & "
                 r"\textbf{F1} & \textbf{Time (s)} \\")
    lines.append(r"\midrule")

    for _, row in df.iterrows():
        cells = [row["Model"].replace("_", r"\_")]
        for col in ["AUC-ROC", "CV AUC", "Accuracy", "Precision", "Recall", "F1-Score"]:
            val = f"{row[col]:.4f}"
            if abs(row[col] - best[col]) < 1e-6:
                val = r"\textbf{" + val + "}"
            cells.append(val)
        cells.append(f"{row['Train Time (s)']:.3f}")
        lines.append(" & ".join(cells) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")

    with open(output_path, "w") as f:
        f.write("\n".join(lines))
    print(f"  ✓ Generated {output_path}")


def generate_nn_metrics_table(json_path: str, output_path: str) -> None:
    """Generate the NN pricer metrics table."""
    with open(json_path) as f:
        m = json.load(f)

    lines = []
    lines.append(r"\begin{tabular}{@{}lr@{}}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Metric} & \textbf{Value} \\")
    lines.append(r"\midrule")
    lines.append(f"Mean Absolute Error (MAE) & {m['mae']:.4f} \\\\")
    lines.append(f"Root Mean Squared Error (RMSE) & {m['rmse']:.4f} \\\\")
    lines.append(f"Mean Absolute \\% Error (MAPE) & {m['mape']:.2f}\\% \\\\")
    lines.append(f"$R^2$ (Coefficient of Determination) & {m['r2']:.6f} \\\\")
    lines.append(f"Maximum Absolute Error & {m['max_error']:.4f} \\\\")
    lines.append(f"Training Time & {m['train_time']:.2f} s \\\\")
    lines.append(f"Inference Time (10K options) & {m['predict_time']*1000:.2f} ms \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")

    with open(output_path, "w") as f:
        f.write("\n".join(lines))
    print(f"  ✓ Generated {output_path}")


def generate_pricing_comparison_table(csv_path: str, output_path: str) -> None:
    """Generate the pricing comparison table."""
    df = pd.read_csv(csv_path)

    lines = []
    lines.append(r"\begin{tabular}{@{}lccccccc@{}}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Scenario} & \textbf{BS} & \textbf{MC} & "
                 r"\textbf{MC SE} & \textbf{NN} & "
                 r"\textbf{MC Err} & \textbf{NN Err} & \textbf{$\Delta$} \\")
    lines.append(r" & \textbf{Price} & \textbf{Price} & & \textbf{Price} & "
                 r"\textbf{(\%)} & \textbf{(\%)} & \\")
    lines.append(r"\midrule")

    for _, row in df.iterrows():
        scenario = str(row["Scenario"]).replace("σ", r"$\sigma$").replace("%", r"\%")
        line = (f"{scenario} & {row['BS Price']:.4f} & {row['MC Price']:.4f} & "
                f"{row['MC SE']:.4f} & {row['NN Price']:.4f} & "
                f"{row['MC Err (%)']:.3f} & {row['NN Err (%)']:.3f} & "
                f"{row['Delta']:.4f} \\\\")
        lines.append(line)

    lines.append(r"\midrule")
    # Average row
    avg_mc = df["MC Err (%)"].mean()
    avg_nn = df["NN Err (%)"].mean()
    lines.append(f"\\textit{{Average}} & & & & & {avg_mc:.3f} & {avg_nn:.3f} & \\\\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")

    with open(output_path, "w") as f:
        f.write("\n".join(lines))
    print(f"  ✓ Generated {output_path}")


def main():
    """Generate all LaTeX tables from processed data."""
    os.makedirs("report/tables", exist_ok=True)

    print("\n  Generating LaTeX tables...")
    generate_performance_table(
        "data/processed/credit_performance.csv",
        "report/tables/performance_table.tex"
    )
    generate_nn_metrics_table(
        "data/processed/nn_metrics.json",
        "report/tables/nn_metrics_table.tex"
    )
    generate_pricing_comparison_table(
        "data/processed/pricing_comparison.csv",
        "report/tables/pricing_comparison_table.tex"
    )
    print("  All LaTeX tables generated\n")


if __name__ == "__main__":
    main()
