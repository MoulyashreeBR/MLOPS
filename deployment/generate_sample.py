import json
import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

# Load trained model
model = joblib.load(
    BASE_DIR / "models" / "random_forest_v2.joblib"
)

# Load validation dataset
df = pd.read_csv(
    BASE_DIR / "data" / "leakage_controlled" / "val_clean.csv"
)

# Select first validation sample
sample = df.iloc[0]

# Obtain the required 93 model features
feature_names = list(model.feature_names_in_)

features = {
    name: float(sample[name])
    for name in feature_names
}

payload = {"features": features}

# Save JSON request
output_path = BASE_DIR / "deployment" / "sample_request.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(payload, file, indent=4, allow_nan=False)

print("Sample request generated successfully")
print("Number of features:", len(features))
print("Actual category:", sample["category"])
print("Actual category ID:", sample["category_id"])
print("Saved to:", output_path)
