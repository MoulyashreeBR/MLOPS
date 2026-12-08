import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from data_preparation import prepare_features

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data" / "leakage_controlled"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

# Load selected model
model = joblib.load(
    MODELS_DIR / "random_forest_v2.joblib"
)

# Load datasets
train = pd.read_csv(DATA_DIR / "train_clean.csv")
test = pd.read_csv(DATA_DIR / "test_clean.csv")

X_test, y_test = prepare_features(test)

# Verify feature consistency
assert list(X_test.columns) == list(
    model.feature_names_in_
)

# Map category IDs to category names
category_mapping = (
    train[["category_id", "category"]]
    .drop_duplicates()
    .set_index("category_id")["category"]
    .to_dict()
)

labels = sorted(category_mapping.keys())

class_names = [
    category_mapping[label]
    for label in labels
]

print("=" * 60)
print("FINAL MODEL TEST EVALUATION")
print("=" * 60)

print("Selected model: Random Forest V2")
print("Test records:", len(X_test))
print("Input features:", X_test.shape[1])
print("Target categories:", len(labels))

# Generate predictions
predictions = model.predict(X_test)

# Calculate final metrics
metrics = {
    "model": "Random Forest V2",
    "test_records": len(X_test),
    "accuracy": accuracy_score(
        y_test, predictions
    ),
    "macro_precision": precision_score(
        y_test, predictions,
        labels=labels,
        average="macro",
        zero_division=0
    ),
    "macro_recall": recall_score(
        y_test, predictions,
        labels=labels,
        average="macro",
        zero_division=0
    ),
    "macro_f1": f1_score(
        y_test, predictions,
        labels=labels,
        average="macro",
        zero_division=0
    )
}

print("\nFINAL TEST RESULTS")
print("-" * 60)

for key, value in metrics.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")

# Save final metrics
with open(
    RESULTS_DIR / "final_test_metrics.json",
    "w"
) as file:
    json.dump(metrics, file, indent=4)

# Classification report
report = classification_report(
    y_test,
    predictions,
    labels=labels,
    target_names=class_names,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print(report)

with open(
    RESULTS_DIR / "final_classification_report.txt",
    "w"
) as file:
    file.write(report)

# Generate confusion matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

fig, ax = plt.subplots(figsize=(15, 13))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=90,
    colorbar=True
)

ax.set_title(
    "Random Forest V2 - Test Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "final_confusion_matrix.png",
    dpi=300
)

plt.close()

# Per-category performance
report_dict = classification_report(
    y_test,
    predictions,
    labels=labels,
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

category_results = pd.DataFrame([
    {
        "category": name,
        "precision": report_dict[name]["precision"],
        "recall": report_dict[name]["recall"],
        "f1_score": report_dict[name]["f1-score"],
        "support": report_dict[name]["support"]
    }
    for name in class_names
])

category_results.to_csv(
    RESULTS_DIR / "per_category_performance.csv",
    index=False
)

# Generate per-category F1 chart
category_results = category_results.sort_values(
    "f1_score"
)

plt.figure(figsize=(10, 9))

plt.barh(
    category_results["category"],
    category_results["f1_score"] * 100,
    color="steelblue"
)

plt.xlabel("F1 Score (%)")
plt.ylabel("Failure Category")
plt.title("Random Forest V2 - Per-category F1 Score")
plt.xlim(0, 100)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "per_category_f1.png",
    dpi=300
)

plt.close()

# Save individual predictions
prediction_results = pd.DataFrame({
    "id": test["id"],
    "actual_category_id": y_test,
    "predicted_category_id": predictions
})

prediction_results["actual_category"] = (
    prediction_results["actual_category_id"]
    .map(category_mapping)
)

prediction_results["predicted_category"] = (
    prediction_results["predicted_category_id"]
    .map(category_mapping)
)

prediction_results["correct_prediction"] = (
    prediction_results["actual_category_id"]
    == prediction_results["predicted_category_id"]
)

prediction_results.to_csv(
    RESULTS_DIR / "final_predictions.csv",
    index=False
)

print("\nFinal metrics saved successfully.")
print("Confusion matrix generated successfully.")
print("Per-category performance chart saved.")
print("Prediction results saved successfully.")
print("\nFINAL MODEL EVALUATION COMPLETED.")
