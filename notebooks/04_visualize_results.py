import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

p = argparse.ArgumentParser()
p.add_argument("--csv", default="results/robustness_results.csv")
p.add_argument("--out", default="results/robustness_curves.png")
args = p.parse_args()

# Load results (supports both 08_robustness_stats.py 'auroc_raw' and 03_robustness_eval.py 'auroc')
results_df = pd.read_csv(args.csv)
auroc_col = "auroc_raw" if "auroc_raw" in results_df.columns else "auroc"
print(results_df)

# Set up the plot style
plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Degradation curves
ax1 = axes[0]
colors = {"brightness": "#e74c3c", "noise": "#3498db", "blur": "#2ecc71"}

for deg_type in ["brightness", "noise", "blur"]:
    data = results_df[results_df["degradation"] == deg_type]
    ax1.plot(
        data["severity"],
        data[auroc_col],
        marker="o",
        linewidth=2,
        markersize=8,
        label=deg_type.capitalize(),
        color=colors[deg_type],
    )
    if {"ci_low", "ci_high"}.issubset(data.columns):
        ax1.fill_between(data["severity"], data["ci_low"], data["ci_high"], color=colors[deg_type], alpha=0.15)

# Add baseline
baseline = results_df[results_df["degradation"] == "none"][auroc_col].values[0]
ax1.axhline(y=baseline, color="gray", linestyle="--", label=f"Baseline ({baseline:.3f})")

ax1.set_xlabel("Severity Level", fontsize=12)
ax1.set_ylabel("AUROC", fontsize=12)
ax1.set_title("PatchCore Robustness Under Industrial Degradations", fontsize=14)
ax1.legend(loc="lower left")
ax1.set_ylim(0.25, 1.02)
ax1.set_xticks([1, 2, 3, 4, 5])

# Plot 2: Heatmap
ax2 = axes[1]
pivot_data = results_df[results_df["degradation"] != "none"].pivot(
    index="degradation", columns="severity", values=auroc_col
)
sns.heatmap(
    pivot_data,
    annot=True,
    fmt=".2f",
    cmap="RdYlGn",
    vmin=0.35,
    vmax=1.0,
    ax=ax2,
    cbar_kws={"label": "AUROC"},
)
ax2.set_title("Sensitivity Heatmap", fontsize=14)
ax2.set_xlabel("Severity Level", fontsize=12)
ax2.set_ylabel("Degradation Type", fontsize=12)

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
plt.tight_layout()
plt.savefig(args.out, dpi=150, bbox_inches="tight")
plt.close(fig)

print("Deployment Thresholds (AUROC >= 0.90):")
print("=" * 40)

for deg_type in ["brightness", "noise", "blur"]:
    data = results_df[results_df["degradation"] == deg_type]
    safe_levels = data[data[auroc_col] >= 0.90]["severity"].tolist()
    if safe_levels:
        max_safe = max(safe_levels)
        print(f"{deg_type.capitalize()}: AUROC >= 0.90 up to severity {max_safe}")
    else:
        print(f"{deg_type.capitalize()}: Below 0.90 at all tested severities")

print(f"\nVisualization saved to {args.out}")