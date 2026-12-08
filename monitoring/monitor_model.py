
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

# Monitoring thresholds
KS_THRESHOLD = 0.20
DRIFT_RATIO_THRESHOLD = 0.10
ACCURACY_THRESHOLD = 0.75
F1_THRESHOLD = 0.70

# Load reference and incoming datasets
train_df = pd.read_csv(DATA_DIR / "train_clean.csv")
val_df = pd.read_csv(DATA_DIR / "val_clean.csv")

X_reference, _ = prepare_features(train_df)
X_normal, y_normal = prepare_features(val_df)

# Load deployed model
model = joblib.load(MODEL_PATH)

FEATURE_NAMES = list(model.feature_names_in_)

X_reference = X_reference[FEATURE_NAMES]
X_normal = X_normal[FEATURE_NAMES]

# Simulate changes in incoming log characteristics
X_shifted = X_normal.copy()

X_shifted["msg_length"] = X_shifted["msg_length"] * 2
X_shifted["n_words"] = X_shifted["n_words"] * 2
X_shifted["n_digits"] = X_shifted["n_digits"] * 3

# Data drift detection
def detect_drift(reference, incoming):

    rows = []

    for feature in FEATURE_NAMES:

        statistic, p_value = ks_2samp(
            reference[feature],
            incoming[feature]
        )

        rows.append({
            "feature": feature,
            "ks_statistic": float(statistic),
            "p_value": float(p_value),
            "drift_detected": bool(
                statistic >= KS_THRESHOLD
            )
        })

    return pd.DataFrame(rows).sort_values(
        "ks_statistic",
        ascending=False
    )


# Monitor model performance
def monitor_batch(name, incoming, actual):

    drift_report = detect_drift(
        X_reference,
        incoming
    )

    predictions = model.predict(incoming)

    accuracy = accuracy_score(actual, predictions)

    macro_f1 = f1_score(
        actual,
        predictions,
        labels=model.classes_,
        average="macro",
        zero_division=0
    )

    drifted_features = int(
        drift_report["drift_detected"].sum()
    )

    drift_ratio = drifted_features / len(FEATURE_NAMES)

    retraining_required = (
        drift_ratio >= DRIFT_RATIO_THRESHOLD
        or accuracy < ACCURACY_THRESHOLD
        or macro_f1 < F1_THRESHOLD
    )

    result = {
        "scenario": name,
        "records": len(incoming),
        "total_features": len(FEATURE_NAMES),
        "drifted_features": drifted_features,
        "drift_percentage": round(drift_ratio * 100, 2),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "retraining_recommended": bool(retraining_required)
    }

    drift_report.to_csv(
        RESULTS_DIR / f"{name}_drift_report.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("MONITORING SCENARIO:", name)
    print("=" * 60)
    print("Records:", len(incoming))
    print("Total features:", len(FEATURE_NAMES))
    print("Drifted features:", drifted_features)
    print(f"Drift percentage: {drift_ratio * 100:.2f}%")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print("Retraining recommended:", retraining_required)

    print("\nTop five distribution changes:")

    print(
        drift_report[
            ["feature", "ks_statistic", "drift_detected"]
        ].head(5).to_string(index=False)
    )

    return result


# Run monitoring experiments
normal_result = monitor_batch(
    "normal_data",
    X_normal,
    y_normal
)

shifted_result = monitor_batch(
    "simulated_drift",
    X_shifted,
    y_normal
)

summary = pd.DataFrame([
    normal_result,
    shifted_result
])

summary.to_csv(
    RESULTS_DIR / "monitoring_summary.csv",
    index=False
)

# Save retraining recommendations
with open(
    RESULTS_DIR / "retraining_decision.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        {
            "thresholds": {
                "ks_statistic": KS_THRESHOLD,
                "drift_ratio": DRIFT_RATIO_THRESHOLD,
                "accuracy": ACCURACY_THRESHOLD,
                "macro_f1": F1_THRESHOLD
            },
            "monitoring_results": [
                normal_result,
                shifted_result
            ]
        },
        file,
        indent=4
    )

# Performance comparison chart
summary.set_index("scenario")[
    ["accuracy", "macro_f1"]
].plot(
    kind="bar",
    figsize=(9, 5),
    color=["steelblue", "seagreen"]
)

plt.title("Model Performance Monitoring")
plt.ylabel("Score")
plt.xlabel("Monitoring Scenario")
plt.ylim(0, 1.05)
plt.xticks(rotation=0)
plt.legend(["Accuracy", "Macro F1"])
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "monitoring_performance.png",
    dpi=300
)

plt.close()

# Data drift comparison chart
plt.figure(figsize=(8, 5))

plt.bar(
    summary["scenario"],
    summary["drift_percentage"],
    color=["steelblue", "darkorange"]
)

plt.axhline(
    DRIFT_RATIO_THRESHOLD * 100,
    color="red",
    linestyle="--",
    label="Drift alert threshold"
)

plt.title("Data Drift Monitoring")
plt.ylabel("Drifted Features (%)")
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "data_drift_comparison.png",
    dpi=300
)

plt.close()

print("\n" + "=" * 60)
print("Monitoring completed successfully.")
print("Results saved to:", RESULTS_DIR)
print("=" * 60)

