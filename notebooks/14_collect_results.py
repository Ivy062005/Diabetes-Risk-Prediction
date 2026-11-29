import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import MODEL_DIR, REPORT_DIR, load_clean_data, load_split

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)
lines = []

# Data facts
raw, _ = load_clean_data(drop_duplicates=False)
clean, n_dupes = load_clean_data(drop_duplicates=True)
X_train, X_test, y_train, y_test = load_split()
lines += [
    "== DATA ==",
    f"rows after dropping ID, before dedup: {len(raw)}",
    f"duplicate rows removed: {n_dupes}",
    f"rows after dedup: {len(clean)}",
    f"train shape: {X_train.shape}, test shape: {X_test.shape}",
    f"positive rate train: {y_train.mean():.4f}, test: {y_test.mean():.4f}",
    f"features: {list(X_train.columns)}",
    "",
]

# Saved thresholds
with open(MODEL_DIR / "thresholds.json") as f:
    lines += ["== THRESHOLDS ==", json.dumps(json.load(f), indent=2), ""]

# Every report table
files = [
    "day1_cv_comparison_deduped.csv",
    "day2_fold_metrics.csv",
    "day3_calibration_metrics.csv",
    "final_test_metrics_deduped.csv",
    "day4_shap_importance.csv",
    "day4_shap_vs_logreg.csv",
    "day4_stability_metrics.csv",
    "day4_stability_summary.csv",
    "day5_subgroup_metrics.csv",
    "day5_subgroup_shap_drivers.csv",
]
for name in files:
    path = REPORT_DIR / name
    lines.append(f"== {name} ==")
    if path.exists():
        lines.append(pd.read_csv(path).to_string(index=False))
    else:
        lines.append("FILE NOT FOUND")
    lines.append("")

out = REPORT_DIR / "all_results.txt"
out.write_text("\n".join(lines), encoding="utf-8")
print(f"Saved {out}")