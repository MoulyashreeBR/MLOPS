from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"

TARGET = "category_id"


def load_datasets():
    train = pd.read_csv(DATA_DIR / "train_clean.csv")
    val = pd.read_csv(DATA_DIR / "val_clean.csv")
    test = pd.read_csv(DATA_DIR / "test_clean.csv")

    return train, val, test


def prepare_features(df):
    # Remove identifiers, target labels and data source
    drop_columns = [
        "id",
        "category",
        "category_id",
        "source"
    ]

    # Conservatively exclude potentially target-derived features
    drop_columns += [
        col for col in df.columns
        if col.startswith(("log_tag_", "pipeline_stage_"))
    ]

    X = df.drop(columns=drop_columns)
    y = df[TARGET]

    return X, y


if __name__ == "__main__":

    train, val, test = load_datasets()

    print("=" * 50)
    print("CI/CD DATASET PREPARATION")
    print("=" * 50)

    for name, df in [
        ("Training", train),
        ("Validation", val),
        ("Testing", test)
    ]:
        X, y = prepare_features(df)

        print(f"\n{name} Dataset")
        print("Records:", len(df))
        print("Input features:", X.shape[1])
        print("Target classes:", y.nunique())
        print("Missing values:", X.isnull().sum().sum())
        print("Non-numeric features:",
              X.select_dtypes(exclude="number").shape[1])

    print("\nData preparation completed.")
