import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.app_utils import FEATURE_SPECS
from src.data import MODEL_DIR, load_split

X_train, _, y_train, _ = load_split()

stats = {
    c: {
        "min": float(X_train[c].min()),
        "max": float(X_train[c].max()),
        "median": float(X_train[c].median()),
    }
    for c in X_train.columns
}
stats["_meta"] = {"prevalence": float(y_train.mean())}

with open(MODEL_DIR / "feature_stats.json", "w") as f:
    json.dump(stats, f, indent=2)

unknown = [c for c in X_train.columns if c not in FEATURE_SPECS]
print("Saved models/feature_stats.json")
print("Columns without a custom label:", unknown)