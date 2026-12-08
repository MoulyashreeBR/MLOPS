import time
import joblib
import pandas as pd
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

from data_preparation import prepare_features

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data" / "leakage_controlled"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load leakage-controlled datasets
train = pd.read_csv(DATA_DIR / "train_clean.csv")
val = pd.read_csv(DATA_DIR / "val_clean.csv")

X_train, y_train = prepare_features(train)
X_val, y_val = prepare_features(val)

assert X_train.columns.equals(X_val.columns)

print("=" * 60)
print("LEAKAGE-CONTROLLED MODEL RETRAINING")
print("=" * 60)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Input features:", X_train.shape[1])
print("Target classes:", y_train.nunique())

# Configure models
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            random_state=42
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

results = []

# Train and evaluate both models
for name, model in models.items():

    print("\n" + "=" * 60)
    print("Training:", name)
    print("=" * 60)

    start_time = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - start_time

    predictions = model.predict(X_val)

    metrics = {
        "model": name,
        "accuracy": accuracy_score(
            y_val, predictions
        ),
        "macro_precision": precision_score(
            y_val, predictions,
            average="macro",
            zero_division=0
        ),
        "macro_recall": recall_score(
            y_val, predictions,
            average="macro",
            zero_division=0
        ),
        "macro_f1": f1_score(
            y_val, predictions,
            average="macro",
            zero_division=0
        ),
        "training_time_seconds": training_time
    }

    results.append(metrics)

    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    filename = name.lower().replace(" ", "_")

    # Save retrained model
    joblib.dump(
        model,
        MODELS_DIR / f"{filename}_v2.joblib"
    )

    # Save classification report
    report = classification_report(
        y_val,
        predictions,
        zero_division=0
    )

    with open(
        RESULTS_DIR / f"{filename}_v2_report.txt",
        "w"
    ) as file:
        file.write(report)

# Save retraining results
comparison = pd.DataFrame(results)

comparison.to_csv(
    RESULTS_DIR / "retrained_model_comparison.csv",
    index=False
)

print("\n" + "=" * 60)
print("RETRAINED MODEL COMPARISON")
print("=" * 60)

print(comparison.to_string(index=False))

# Select model using validation macro-F1
best_model = comparison.loc[
    comparison["macro_f1"].idxmax()
]

print("\nBEST VALIDATION MODEL")
print("Model:", best_model["model"])
print("Accuracy:", round(best_model["accuracy"], 4))
print("Macro F1:", round(best_model["macro_f1"], 4))

print("\nRetrained models saved successfully.")
print("Original models preserved.")
print("Retraining completed.")
