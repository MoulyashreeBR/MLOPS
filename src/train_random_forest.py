import time
import json
import joblib
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

from data_preparation import load_datasets, prepare_features

BASE_DIR = Path(__file__).resolve().parents[1]

MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# Load datasets
train, val, test = load_datasets()

X_train, y_train = prepare_features(train)
X_val, y_val = prepare_features(val)

assert X_train.columns.equals(X_val.columns)

print("=" * 60)
print("ITERATION 2: RANDOM FOREST")
print("=" * 60)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Input features:", X_train.shape[1])

# Configure Random Forest
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Train model
print("\nTraining Random Forest model...")

start_time = time.time()
model.fit(X_train, y_train)
training_time = time.time() - start_time

# Validation predictions
predictions = model.predict(X_val)

# Calculate evaluation metrics
metrics = {
    "model": "Random Forest",
    "accuracy": accuracy_score(y_val, predictions),
    "macro_precision": precision_score(
        y_val, predictions,
        average="macro", zero_division=0
    ),
    "macro_recall": recall_score(
        y_val, predictions,
        average="macro", zero_division=0
    ),
    "macro_f1": f1_score(
        y_val, predictions,
        average="macro", zero_division=0
    ),
    "training_time_seconds": training_time
}

print("\nVALIDATION RESULTS")
print("-" * 60)

for key, value in metrics.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")

# Classification report
report = classification_report(
    y_val, predictions, zero_division=0
)

print("\nCLASSIFICATION REPORT")
print(report)

# Save trained model
joblib.dump(
    model,
    MODELS_DIR / "random_forest.joblib"
)

# Save evaluation metrics
with open(
    RESULTS_DIR / "random_forest_metrics.json",
    "w"
) as file:
    json.dump(metrics, file, indent=4)

# Save classification report
with open(
    RESULTS_DIR / "random_forest_report.txt",
    "w"
) as file:
    file.write(report)

print("\nModel saved successfully.")
print("Evaluation results saved successfully.")
print("Random Forest training completed.")

