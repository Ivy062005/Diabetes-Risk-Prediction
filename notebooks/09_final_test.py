import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration import CalibratedModel, expected_calibration_error  # noqa: F401
from src.data import MODEL_DIR, REPORT_DIR, load_split
from src.evaluate import metrics_at_threshold, threshold_free_metrics

THRESHOLD_STYLE = "recall70"  # or "best_f1"

model = joblib.load(MODEL_DIR / "final_calibrated.joblib")
with open(MODEL_DIR / "thresholds.json") as f:
    thresholds = json.load(f)

_, X_test, _, y_test = load_split()
p = model.predict_proba(X_test)[:, 1]

result = {**threshold_free_metrics(y_test, p), "ece": expected_calibration_error(y_test, p)}
rows = [{"setting": "threshold_free", **result}]
for key in ["best_f1", "recall70"]:
    rows.append({"setting": key, **metrics_at_threshold(y_test, p, thresholds[key])})

out = pd.DataFrame(rows).round(4)
print(out.T)
out.to_csv(REPORT_DIR / "final_test_metrics_deduped.csv", index=False)

# Save test predictions for the subgroup analysis on Day 5
pd.DataFrame({"y_true": y_test.values, "p_calibrated": p}).to_csv(
    REPORT_DIR / "test_predictions.csv", index=False
)

chosen_thr = thresholds[THRESHOLD_STYLE]
ConfusionMatrixDisplay.from_predictions(
    y_test, (p >= chosen_thr).astype(int),
    display_labels=["No diabetes", "Diabetes"], values_format="d",
)
plt.title(f"Test set, threshold {chosen_thr:.3f} ({THRESHOLD_STYLE})")
plt.tight_layout()
plt.savefig(REPORT_DIR / "final_test_confusion_matrix_deduped.png", dpi=300)
plt.close()
print("Saved final test files to reports/")