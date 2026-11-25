import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration import (
    CalibratedModel, apply_calibrator, expected_calibration_error, fit_calibrator,
)
from src.data import MODEL_DIR, REPORT_DIR
from src.evaluate import best_f1_threshold, metrics_at_threshold, threshold_for_recall

FINAL_MODEL = "XGBoost"

oof = pd.read_csv(REPORT_DIR / "oof_probabilities.csv")
y = oof["y_true"].values
p_raw = oof[FINAL_MODEL].values

# 1. Cross-fitted calibration: fit the calibrator on 4 parts, score on the 5th
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
versions = {"uncalibrated": p_raw}
for method in ["sigmoid", "isotonic"]:
    p_cal = np.zeros_like(p_raw)
    for tr, va in cv.split(p_raw, y):
        cal = fit_calibrator(p_raw[tr], y[tr], method)
        p_cal[va] = apply_calibrator(cal, p_raw[va], method)
    versions[method] = p_cal

# 2. Metrics table
rows = []
for name, p in versions.items():
    rows.append({
        "version": name,
        "brier": brier_score_loss(y, p),
        "ece": expected_calibration_error(y, p),
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
    })
table = pd.DataFrame(rows).round(5)
print(table)
table.to_csv(REPORT_DIR / "day3_calibration_metrics.csv", index=False)

# 3. Reliability plot
fig, ax = plt.subplots(figsize=(6, 6))
for name, p in versions.items():
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
    ax.plot(mean_pred, frac_pos, marker="o", label=name)
ax.plot([0, 1], [0, 1], "k--", label="perfect")
ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Observed fraction of positives")
ax.set_title(f"Reliability plot ({FINAL_MODEL}, out-of-fold)")
ax.legend()
plt.tight_layout()
plt.savefig(REPORT_DIR / "day3_reliability.png", dpi=300)
plt.close()

# 4. Choose the better calibrator by Brier score
chosen = min(["sigmoid", "isotonic"], key=lambda m: brier_score_loss(y, versions[m]))
print(f"\nChosen calibration method: {chosen}")

# 5. Thresholds chosen on calibrated out-of-fold probabilities (training data only)
p_chosen = versions[chosen]
thresholds = {
    "model": FINAL_MODEL,
    "method": chosen,
    "best_f1": best_f1_threshold(y, p_chosen),
    "recall70": threshold_for_recall(y, p_chosen, 0.70),
}
for key in ["best_f1", "recall70"]:
    print(key, {k: round(v, 4) for k, v in metrics_at_threshold(y, p_chosen, thresholds[key]).items()})
with open(MODEL_DIR / "thresholds.json", "w") as f:
    json.dump(thresholds, f, indent=2)

# 6. Fit the final calibrator on all out-of-fold predictions and save one object
base = joblib.load(MODEL_DIR / "final_uncalibrated.joblib")
final_cal = fit_calibrator(p_raw, y, chosen)
joblib.dump(CalibratedModel(base, final_cal, chosen), MODEL_DIR / "final_calibrated.joblib")
print("Saved models/final_calibrated.joblib and models/thresholds.json")