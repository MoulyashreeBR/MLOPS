import pandas as pd
from pathlib import Path

from data_preparation import (
    load_datasets,
    prepare_features
)

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

OUTPUT_DIR = DATA_DIR / "leakage_controlled"
OUTPUT_DIR.mkdir(exist_ok=True)

train, val, test = load_datasets()

print("=" * 60)
print("DATA LEAKAGE CONTROL")
print("=" * 60)


def feature_hash(df):
    X, y = prepare_features(df)

    return pd.util.hash_pandas_object(
        X, index=False
    )


# Identify identical feature patterns
# associated with conflicting target labels
combined = pd.concat(
    [train, val, test],
    ignore_index=True
)

combined["_feature_hash"] = feature_hash(combined)

label_counts = combined.groupby(
    "_feature_hash"
)["category_id"].nunique()

conflicting_hashes = label_counts[
    label_counts > 1
].index

print("\nConflicting feature patterns:",
      len(conflicting_hashes))


def remove_conflicts(df):
    hashes = feature_hash(df)

    return df.loc[
        ~hashes.isin(conflicting_hashes)
    ].copy()


def remove_duplicates(df):
    hashes = feature_hash(df)

    return df.loc[
        ~hashes.duplicated()
    ].copy()


# Remove ambiguous and duplicate patterns
train_new = remove_duplicates(
    remove_conflicts(train)
)

val_new = remove_duplicates(
    remove_conflicts(val)
)

test_new = remove_duplicates(
    remove_conflicts(test)
)

# Remove validation patterns found in training
train_hash = feature_hash(train_new)

val_new = val_new.loc[
    ~feature_hash(val_new).isin(train_hash)
].copy()

# Remove test patterns found in original
# training or validation datasets
excluded_hashes = pd.concat([
    feature_hash(train),
    feature_hash(val)
])

test_new = test_new.loc[
    ~feature_hash(test_new).isin(excluded_hashes)
].copy()

# Verify zero exact feature overlap
train_hash = feature_hash(train_new)
val_hash = feature_hash(val_new)
test_hash = feature_hash(test_new)

assert not val_hash.isin(train_hash).any()
assert not test_hash.isin(train_hash).any()
assert not test_hash.isin(val_hash).any()

# Save separate datasets
train_new.to_csv(
    OUTPUT_DIR / "train_clean.csv",
    index=False
)

val_new.to_csv(
    OUTPUT_DIR / "val_clean.csv",
    index=False
)

test_new.to_csv(
    OUTPUT_DIR / "test_clean.csv",
    index=False
)

# Generate summary
summary = pd.DataFrame([
    {
        "dataset": "Training",
        "original": len(train),
        "retained": len(train_new),
        "removed": len(train) - len(train_new),
        "classes": train_new["category_id"].nunique()
    },
    {
        "dataset": "Validation",
        "original": len(val),
        "retained": len(val_new),
        "removed": len(val) - len(val_new),
        "classes": val_new["category_id"].nunique()
    },
    {
        "dataset": "Testing",
        "original": len(test),
        "retained": len(test_new),
        "removed": len(test) - len(test_new),
        "classes": test_new["category_id"].nunique()
    }
])

summary.to_csv(
    RESULTS_DIR / "leakage_control_summary.csv",
    index=False
)

print("\nDATASET CLEANING SUMMARY")
print(summary.to_string(index=False))

print("\nCROSS-DATASET OVERLAP AFTER CLEANING")

print("Training-validation:",
      val_hash.isin(train_hash).sum())

print("Training-testing:",
      test_hash.isin(train_hash).sum())

print("Validation-testing:",
      test_hash.isin(val_hash).sum())

print("\nOriginal datasets preserved.")
print("New datasets saved successfully.")
print("Data leakage control completed.")
