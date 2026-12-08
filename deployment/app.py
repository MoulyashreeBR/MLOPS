
from pathlib import Path
import math
import json
import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "random_forest_v2.joblib"
CATEGORY_PATH = BASE_DIR / "deployment" / "category_map.json"

# Load trained model
model = joblib.load(MODEL_PATH)

# Obtain expected feature names
FEATURE_NAMES = list(model.feature_names_in_)

# Load category mapping
with open(CATEGORY_PATH, "r", encoding="utf-8") as file:
    CATEGORY_MAP = {
        int(key): value
        for key, value in json.load(file).items()
    }

assert set(CATEGORY_MAP) == set(model.classes_)

# Initialise FastAPI
app = FastAPI(
    title="CI/CD Failure Classification API",
    description="Container-ready Random Forest model serving",
    version="2.0.0"
)


class PredictionRequest(BaseModel):
    features: dict[str, float]


@app.get("/")
def home():
    return {
        "message": "CI/CD Failure Classification API",
        "model": "Random Forest V2",
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True,
        "expected_features": len(FEATURE_NAMES),
        "number_of_classes": len(model.classes_)
    }


@app.get("/features")
def get_features():
    return {
        "feature_count": len(FEATURE_NAMES),
        "features": FEATURE_NAMES
    }


@app.post("/predict")
def predict(request: PredictionRequest):

    missing = [
        name for name in FEATURE_NAMES
        if name not in request.features
    ]

    unexpected = [
        name for name in request.features
        if name not in FEATURE_NAMES
    ]

    if missing or unexpected:
        raise HTTPException(
            status_code=422,
            detail={
                "missing_features": missing,
                "unexpected_features": unexpected
            }
        )

    if not all(math.isfinite(v) for v in request.features.values()):
        raise HTTPException(
            status_code=422,
            detail="All features must be finite numbers"
        )

    input_df = pd.DataFrame(
        [request.features],
        columns=FEATURE_NAMES
    )

    prediction = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]
    confidence = float(max(probabilities))

    return {
        "predicted_category_id": prediction,
        "predicted_category": CATEGORY_MAP.get(
            prediction, "Unknown"
        ),
        "confidence": round(confidence, 4),
        "confidence_percentage": round(confidence * 100, 2),
        "model": "Random Forest V2"
    }
