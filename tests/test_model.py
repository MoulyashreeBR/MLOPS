import sys
import joblib
import numpy as np
import pandas as pd
import pytest

from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(BASE_DIR / "src"))

from data_preparation import prepare_features

DATA_DIR = BASE_DIR / "data" / "leakage_controlled"
MODEL_PATH = BASE_DIR / "models" / "random_forest_v2.joblib"


@pytest.fixture(scope="module")
def datasets():
    return {
        split: pd.read_csv(DATA_DIR / f"{split}_clean.csv")
        for split in ["train", "val", "test"]
    }


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL_PATH)


# Test 1: Dataset sizes
def test_dataset_sizes(datasets):
    assert len(datasets["train"]) == 5245
    assert len(datasets["val"]) == 1104
    assert len(datasets["test"]) == 1094


# Test 2: Missing values
def test_missing_values(datasets):
    for df in datasets.values():
        assert df.isnull().sum().sum() == 0


# Test 3: Target categories
def test_target_categories(datasets):
    for df in datasets.values():
        assert set(df["category_id"]) == set(range(18))


# Test 4: Feature consistency
def test_feature_consistency(datasets):
    X_train, _ = prepare_features(datasets["train"])
    X_val, _ = prepare_features(datasets["val"])
    X_test, _ = prepare_features(datasets["test"])

    assert X_train.columns.equals(X_val.columns)
    assert X_train.columns.equals(X_test.columns)


# Test 5: Exact feature overlap
def test_no_cross_dataset_overlap(datasets):
    hashes = {}

    for split, df in datasets.items():
        X, _ = prepare_features(df)

        hashes[split] = set(
            pd.util.hash_pandas_object(X, index=False)
        )

    assert not hashes["train"] & hashes["val"]
    assert not hashes["train"] & hashes["test"]
    assert not hashes["val"] & hashes["test"]


# Test 6: Model file exists
def test_model_exists():
    assert MODEL_PATH.exists()


# Test 7: Prediction validity
def test_model_predictions(model, datasets):
    X, _ = prepare_features(datasets["val"])

    predictions = model.predict(X.head(10))

    assert len(predictions) == 10
    assert np.isin(predictions, range(18)).all()


# Test 8: Prediction probabilities
def test_prediction_probabilities(model, datasets):
    X, _ = prepare_features(datasets["val"])

    probabilities = model.predict_proba(X.head(10))

    assert probabilities.shape == (10, 18)
    assert np.allclose(probabilities.sum(axis=1), 1)


# Test 9: Minimum validation accuracy
def test_model_accuracy(model, datasets):
    X, y = prepare_features(datasets["val"])

    predictions = model.predict(X)

    assert accuracy_score(y, predictions) >= 0.75


# Test 10: Minimum validation macro F1
def test_model_f1(model, datasets):
    X, y = prepare_features(datasets["val"])

    predictions = model.predict(X)

    assert f1_score(
        y,
        predictions,
        average="macro"
    ) >= 0.70
