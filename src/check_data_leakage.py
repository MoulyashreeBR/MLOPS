import pandas as pd
from pathlib import Path

from data_preparation import (
    load_datasets,
    prepare_features
)

BASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE_DIR / "results"

train, val, test = load_datasets()

X_train, y_train = prepare_features(train)
X_val, y_val = prepare_features(val)
X_test, y_test = prepare_features(test)

assert X_train.columns.equals(X_val.columns)
assert X_train.columns.equals(X_test.columns)

print("=" * 60)
print("DATA LEAKAGE AND DUPLICATE PATTERN CHECK")
print("=" * 60)

# Generate hashes for feature patterns
train_hash = pd.util.hash_pandas_object(
    X_train, index=False
)

val_hash = pd.util.hash_pandas_object(
    X_val, index=False
)

test_hash = pd.util.hash_pandas_object(
    X_test, index=False
)

# Check duplicates within datasets
print("\nWITHIN-DATASET DUPLICATES")

print("Training duplicates:",
      X_train.duplicated().sum())

print("Validation duplicates:",
      X_val.duplicated().sum())

print("Testing duplicates:",
      X_test.duplicated().sum())

# Check overlap between datasets
train_val = val_hash.isin(train_hash).sum()

train_test = test_hash.isin(train_hash).sum()

val_test = test_hash.isin(val_hash).sum()

print("\nCROSS-DATASET FEATURE OVERLAP")

print("Validation rows matching training:",
      train_val)

print("Testing rows matching training:",
      train_test)

print("Testing rows matching validation:",
      val_test)

# Check direct target leakage
print("\nDIRECT TARGET COLUMN CHECK")

for column in ["id", "category", "category_id", "source"]:
    if column in X_train.columns:
        print(column, ": WARNING - present")
    else:
        print(column, ": excluded")

# Save audit results
audit = pd.DataFrame([
    {
        "check": "Training duplicates",
        "count": X_train.duplicated().sum()
    },
    {
        "check": "Validation duplicates",
        "count": X_val.duplicated().sum()
    },
    {
        "check": "Testing duplicates",
        "count": X_test.duplicated().sum()
    },
    {
        "check": "Training-validation overlap",
        "count": train_val
    },
    {
        "check": "Training-testing overlap",
        "count": train_test
    },
    {
        "check": "Validation-testing overlap",
        "count": val_test
    }
])

audit.to_csv(
    RESULTS_DIR / "data_leakage_audit.csv",
    index=False
)

print("\nAudit results saved successfully.")
print("Data leakage check completed.")
