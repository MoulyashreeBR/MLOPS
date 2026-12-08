
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score, f1_score

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(BASE_DIR / "src"))

from data_preparation import prepare_features

DATA_DIR = BASE_DIR / "data" / "leakage_controlled"
MODEL_PATH = BASE_DIR / "models" / "random_forest_v2.joblib"
RESULTS_DIR = BASE_DIR / "results" / "monitoring"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Preserve existing monitoring thresholds
KS_THRESHOLD = 0.20
DRIFT_RATIO_THRESHOLD = 0.10
ACCURACY_THRESHOLD = 0.75
F1_THRESHOLD = 0.70

# Load data
train_df = pd.read_csv(DATA_DIR / "train_clean.csv")
val_df = pd.read_csv(DATA_DIR / "val_clean.csv")

X_reference, _ = prepare_features(train_df)
X_normal, y_actual = prepare_features(val_df)

model = joblib.load(MODEL_PATH)

features = list(model.feature_names_in_)

X_reference = X_reference[features]
X_normal = X_normal[features]

# Create severe synthetic feature corruption
X_severe = X_normal.copy()

# Simulate extreme changes in log characteristics
X_severe["msg_length"] = X_severe["msg_length"] * 5
X_severe["n_words"] = X_severe["n_words"] * 5
X_severe["n_digits"] = X_severe["n_digits"] * 10

# Simulate corrupted TF-IDF feature extraction
tfidf_features = [
    col for col in features
    if col.startswith("tfidf_")
]

for col in tfidf_features:
    X_severe[col] = 1.0

# Calculate feature distribution changes
drift_rows = []

for feature in features:

    statistic, p_value = ks_2samp(
        X_reference[feature],
        X_severe[feature]
    )

    drift_rows.append({
        "feature": feature,
        "ks_statistic": float(statistic),
        "p_value": float(p_value),
        "drift_detected": bool(
            statistic >= KS_THRESHOLD
        )
    })

drift_report = pd.DataFrame(drift_rows)

drift_report = drift_report.sort_values(
    "ks_statistic",
    ascending=False
)

# Evaluate model performance
predictions = model.predict(X_severe)

accuracy = accuracy_score(
    y_actual,
    predictions
)

macro_f1 = f1_score(
    y_actual,
    predictions,
    labels=model.classes_,
    average="macro",
    zero_division=0
)

drifted_features = int(
    drift_report["drift_detected"].sum()
)

drift_ratio = drifted_features / len(features)

# Identify alert reasons
reasons = []

if drift_ratio >= DRIFT_RATIO_THRESHOLD:
    reasons.append("Data drift threshold exceeded")

if accuracy < ACCURACY_THRESHOLD:
    reasons.append("Accuracy below threshold")

if macro_f1 < F1_THRESHOLD:
    reasons.append("Macro F1 below threshold")

retraining_recommended = bool(reasons)

# Save stress-test results
result = {
    "scenario": "severe_simulated_drift",
    "records": len(X_severe),
    "total_features": len(features),
    "drifted_features": drifted_features,
    "drift_percentage": round(drift_ratio * 100, 2),
    "accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "retraining_recommended": retraining_recommended,
    "alert_reasons": reasons
}

drift_report.to_csv(
    RESULTS_DIR / "severe_drift_report.csv",
    index=False
)

with open(
    RESULTS_DIR / "stress_test_results.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(result, file, indent=4)

# Combine all three monitoring scenarios
previous = pd.read_csv(
    RESULTS_DIR / "monitoring_summary.csv"
)

combined = pd.concat(
    [previous, pd.DataFrame([result])],
    ignore_index=True
)

combined.to_csv(
    RESULTS_DIR / "complete_monitoring_summary.csv",
    index=False
)

# Generate performance comparison
combined.set_index("scenario")[
    ["accuracy", "macro_f1"]
].plot(
    kind="bar",
    figsize=(10, 5),
    color=["steelblue", "seagreen"]
)

plt.axhline(
    ACCURACY_THRESHOLD,
    color="blue",
    linestyle="--",
    label="Accuracy threshold"
)

plt.axhline(
    F1_THRESHOLD,
    color="red",
    linestyle="--",
    label="Macro F1 threshold"
)

plt.title("Model Performance Under Data Drift")
plt.ylabel("Score")
plt.xlabel("Monitoring Scenario")
plt.ylim(0, 1.05)
plt.xticks(rotation=0)
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "complete_monitoring_performance.png",
    dpi=300
)

plt.close()

# Generate drift comparison
plt.figure(figsize=(10, 5))

plt.bar(
    combined["scenario"],
    combined["drift_percentage"],
    color=["steelblue", "darkorange", "firebrick"]
)

plt.axhline(
    DRIFT_RATIO_THRESHOLD * 100,
    color="red",
    linestyle="--",
    label="Drift alert threshold"
)

plt.title("Data Drift and Retraining Trigger")
plt.ylabel("Drifted Features (%)")
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "complete_drift_comparison.png",
    dpi=300
)

plt.close()

# Display results
print("=" * 60)
print("SEVERE DATA DRIFT STRESS TEST")
print("=" * 60)

print("Records:", len(X_severe))
print("Total features:", len(features))
print("Drifted features:", drifted_features)
print(f"Drift percentage: {drift_ratio * 100:.2f}%")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro F1: {macro_f1:.4f}")

print("\nRetraining recommended:", retraining_recommended)

print("\nAlert reasons:")

for reason in reasons:
    print("-", reason)

if retraining_recommended:
    print("\nACTION: Investigate data quality and review retraining.")
else:
    print("\nACTION: Continue monitoring.")

print("\nResults saved to:", RESULTS_DIR)
print("Stress test completed successfully.")
