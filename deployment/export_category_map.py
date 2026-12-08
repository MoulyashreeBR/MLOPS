
import json
import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR / "data" / "leakage_controlled" / "train_clean.csv"
)

MODEL_PATH = BASE_DIR / "models" / "random_forest_v2.joblib"

df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

mapping = df[["category_id", "category"]].drop_duplicates()

assert mapping["category_id"].is_unique
assert mapping["category"].is_unique

category_map = {
    int(row.category_id): str(row.category)
    for row in mapping.itertuples(index=False)
}

assert set(category_map) == set(model.classes_)

output_path = BASE_DIR / "deployment" / "category_map.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(category_map, file, indent=4)

print("Category mapping exported successfully")
print("Number of categories:", len(category_map))
print("Saved to:", output_path)
