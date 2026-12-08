import shap
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from data_preparation import prepare_features

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data" / "leakage_controlled"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

print("=" * 60)
print("EXPLAINABLE AI USING SHAP")
print("=" * 60)

# Load trained model
model = joblib.load(
    MODELS_DIR / "random_forest_v2.joblib"
)

# Load training and validation datasets
train = pd.read_csv(DATA_DIR / "train_clean.csv")
val = pd.read_csv(DATA_DIR / "val_clean.csv")

X_val, y_val = prepare_features(val)

assert list(X_val.columns) == list(
    model.feature_names_in_
)

# Map category IDs to names
category_mapping = (
    train[["category_id", "category"]]
    .drop_duplicates()
    .set_index("category_id")["category"]
    .to_dict()
)

# Select reproducible sample
X_sample = X_val.sample(
    n=min(100, len(X_val)),
    random_state=42
)

print("Model: Random Forest V2")
print("SHAP version:", shap.__version__)
print("Explanation records:", len(X_sample))
print("Input features:", X_sample.shape[1])

# Create SHAP explainer
print("\nCreating SHAP TreeExplainer...")

explainer = shap.TreeExplainer(model)

print("Calculating SHAP values...")

shap_values = explainer(X_sample)

values = np.asarray(shap_values.values)

print("SHAP values shape:", values.shape)

# Global feature importance
# Average absolute SHAP values across
# records and output classes
if values.ndim == 3:
    importance = np.abs(values).mean(
        axis=(0, 2)
    )
else:
    importance = np.abs(values).mean(axis=0)

feature_importance = pd.DataFrame({
    "feature": X_sample.columns,
    "mean_absolute_shap": importance
})

feature_importance = (
    feature_importance.sort_values(
        "mean_absolute_shap",
        ascending=False
    )
)

# Save global importance
feature_importance.to_csv(
    RESULTS_DIR / "shap_feature_importance.csv",
    index=False
)

print("\nTOP 15 IMPORTANT FEATURES")
print("-" * 60)

print(
    feature_importance.head(15)
    .to_string(index=False)
)

# Generate global importance chart
top_features = (
    feature_importance.head(15)
    .sort_values("mean_absolute_shap")
)

plt.figure(figsize=(10, 8))

plt.barh(
    top_features["feature"],
    top_features["mean_absolute_shap"],
    color="steelblue"
)

plt.xlabel("Mean Absolute SHAP Value")
plt.ylabel("Input Feature")
plt.title("Global SHAP Feature Importance")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "shap_global_importance.png",
    dpi=300
)

plt.close()

# Explain one individual prediction
sample = X_sample.iloc[[0]]

predicted_id = model.predict(sample)[0]

predicted_category = category_mapping[
    predicted_id
]

actual_id = y_val.loc[sample.index[0]]

actual_category = category_mapping[
    actual_id
]

class_index = list(model.classes_).index(
    predicted_id
)

print("\nINDIVIDUAL PREDICTION EXPLANATION")
print("-" * 60)

print("Actual category:", actual_category)
print("Predicted category:", predicted_category)

# Select SHAP values for predicted class
if values.ndim == 3:
    local_explanation = shap_values[
        0, :, class_index
    ]
else:
    local_explanation = shap_values[0]

# Generate waterfall chart
shap.plots.waterfall(
    local_explanation,
    max_display=12,
    show=False
)

plt.title(
    f"Prediction: {predicted_category}"
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "shap_local_explanation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close("all")

# Save individual explanation
local_results = pd.DataFrame({
    "feature": X_sample.columns,
    "feature_value": sample.iloc[0].values,
    "shap_value": local_explanation.values
})

local_results["absolute_shap"] = (
    local_results["shap_value"].abs()
)

local_results = local_results.sort_values(
    "absolute_shap",
    ascending=False
)

local_results.to_csv(
    RESULTS_DIR / "shap_local_explanation.csv",
    index=False
)

print("\nTOP 10 LOCAL FEATURE CONTRIBUTIONS")

print(
    local_results.head(10)
    .to_string(index=False)
)

print("\nGlobal SHAP chart saved.")
print("Local SHAP waterfall chart saved.")
print("SHAP feature importance saved.")

print("\nEXPLAINABLE AI COMPLETED.")
