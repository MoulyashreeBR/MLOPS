import argparse
import time
import json
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# Azure dataset input arguments
parser = argparse.ArgumentParser()

parser.add_argument("--train_data", required=True)
parser.add_argument("--val_data", required=True)
parser.add_argument("--test_data", required=True)

args = parser.parse_args()

print("=" * 60)
print("AZURE CLOUD MODEL TRAINING")
print("=" * 60)

# Load Azure datasets
train = pd.read_csv(args.train_data)
val = pd.read_csv(args.val_data)
test = pd.read_csv(args.test_data)

print("Training records:", len(train))
print("Validation records:", len(val))
print("Testing records:", len(test))

# Verify dataset versions by expected row counts
assert len(train) == 5245
assert len(val) == 1104
assert len(test) == 1094

# Apply the same feature preparation
# used during local training
def prepare_features(df):

    drop_columns = [
        "id",
        "category",
        "category_id",
        "source"
    ]

    drop_columns += [
        col for col in df.columns
        if col.startswith("log_tag_")
        or col.startswith("pipeline_stage_")
    ]

    X = df.drop(columns=drop_columns)
    y = df["category_id"]

    return X, y


X_train, y_train = prepare_features(train)
X_val, y_val = prepare_features(val)
X_test, y_test = prepare_features(test)

assert X_train.columns.equals(X_val.columns)
assert X_train.columns.equals(X_test.columns)

print("Input features:", X_train.shape[1])
print("Failure categories:", y_train.nunique())

# Random Forest configuration
parameters = {
    "n_estimators": 200,
    "max_depth": 20,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "class_weight": "balanced",
    "random_state": 42,
    "n_jobs": -1
}

model = RandomForestClassifier(**parameters)

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

with mlflow.start_run():

    # Log model parameters
    mlflow.log_params(parameters)

    # Log dataset information
    mlflow.log_param("dataset_version", 2)
    mlflow.log_param("training_records", len(train))
    mlflow.log_param("validation_records", len(val))
    mlflow.log_param("testing_records", len(test))
    mlflow.log_param("input_features", X_train.shape[1])
    mlflow.log_param("target_categories", y_train.nunique())

    # Train model
    print("\nTraining Random Forest...")

    start_time = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - start_time

    mlflow.log_metric(
        "training_time_seconds",
        training_time
    )

    all_metrics = {}

    # Evaluate validation and test datasets
    for split, X, y in [
        ("validation", X_val, y_val),
        ("test", X_test, y_test)
    ]:

        predictions = model.predict(X)

        metrics = {
            "accuracy": accuracy_score(y, predictions),
            "macro_precision": precision_score(
                y, predictions,
                average="macro",
                zero_division=0
            ),
            "macro_recall": recall_score(
                y, predictions,
                average="macro",
                zero_division=0
            ),
            "macro_f1": f1_score(
                y, predictions,
                average="macro",
                zero_division=0
            )
        }

        print(f"\n{split.upper()} RESULTS")

        for name, value in metrics.items():

            print(f"{name}: {value:.4f}")

            mlflow.log_metric(
                f"{split}_{name}",
                value
            )

        all_metrics[split] = metrics

        report = classification_report(
            y,
            predictions,
            zero_division=0
        )

        report_path = (
            output_dir / f"{split}_report.txt"
        )

        report_path.write_text(
            report,
            encoding="utf-8"
        )

        mlflow.log_artifact(str(report_path))

    # Save model
    model_path = output_dir / "random_forest_cloud.joblib"

    joblib.dump(model, model_path)

    # Save metrics
    metrics_path = output_dir / "cloud_metrics.json"

    with open(metrics_path, "w") as file:
        json.dump(all_metrics, file, indent=4)

    mlflow.log_artifact(str(metrics_path))

    # Save MLflow model with input signature
    signature = mlflow.models.infer_signature(
        X_train.head(5),
        model.predict(X_train.head(5))
    )

    mlflow.sklearn.log_model(
        model,
        artifact_path="model",
        signature=signature,
        input_example=X_train.head(5)
    )

print("\nModel saved successfully.")
print("MLflow tracking completed.")
print("AZURE CLOUD TRAINING COMPLETED.")
