import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE_DIR / "results"

# Load model results
with open(RESULTS_DIR / "baseline_metrics.json") as file:
    baseline = json.load(file)

with open(RESULTS_DIR / "random_forest_metrics.json") as file:
    random_forest = json.load(file)

# Create comparison table
comparison = pd.DataFrame([baseline, random_forest])

comparison.to_csv(
    RESULTS_DIR / "model_comparison.csv",
    index=False
)

print("=" * 60)
print("MODEL PERFORMANCE COMPARISON")
print("=" * 60)

print(comparison.to_string(index=False))

# Performance comparison chart
metrics = [
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1"
]

labels = [
    "Accuracy",
    "Macro Precision",
    "Macro Recall",
    "Macro F1"
]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))

bars1 = ax.bar(
    x - width / 2,
    [baseline[m] * 100 for m in metrics],
    width,
    label="Logistic Regression",
    color="steelblue"
)

bars2 = ax.bar(
    x + width / 2,
    [random_forest[m] * 100 for m in metrics],
    width,
    label="Random Forest",
    color="seagreen"
)

ax.bar_label(bars1, fmt="%.2f%%", padding=3)
ax.bar_label(bars2, fmt="%.2f%%", padding=3)

ax.set_ylabel("Performance (%)")
ax.set_title("CI/CD Failure Classification - Model Comparison")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 105)
ax.legend()
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "model_performance_comparison.png",
    dpi=300
)

plt.close()

# Training time comparison
plt.figure(figsize=(8, 5))

bars = plt.bar(
    comparison["model"],
    comparison["training_time_seconds"],
    color=["steelblue", "seagreen"]
)

plt.bar_label(bars, fmt="%.3f s", padding=3)

plt.ylabel("Training time (seconds)")
plt.title("Model Training Time Comparison")
plt.ylim(
    0,
    comparison["training_time_seconds"].max() * 1.25
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "training_time_comparison.png",
    dpi=300
)

plt.close()

# Select best model using validation macro-F1
best_model = comparison.loc[
    comparison["macro_f1"].idxmax()
]

print("\nBEST VALIDATION MODEL")
print("Model:", best_model["model"])
print("Macro F1:", round(best_model["macro_f1"], 4))

print("\nComparison CSV and charts saved successfully.")

