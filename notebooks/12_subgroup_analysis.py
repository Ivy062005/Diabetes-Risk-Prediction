import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import MODEL_DIR, REPORT_DIR, load_split
from src.explain import compute_shap, mean_abs_shap
from src.subgroups import assign_groups, group_metrics

_, X_test, _, y_test = load_split()
pred = pd.read_csv(REPORT_DIR / "test_predictions.csv")
assert len(pred) == len(X_test)
assert (pred["y_true"].values == y_test.values).all()

p = pred["p_calibrated"].values
y = y_test.values
with open(MODEL_DIR / "thresholds.json") as f:
    thr = json.load(f)["recall70"]

groups = assign_groups(X_test)

# 1. Performance and calibration per group
rows = []
for attr, labels in groups.items():
    for g in labels.dropna().unique():
        mask = (labels == g).values
        if mask.sum() < 200 or y[mask].sum() < 30:
            print(f"Skipping {attr}={g} (too few cases)")
            continue
        rows.append({"attribute": attr, "group": g, **group_metrics(y[mask], p[mask], thr)})

table = pd.DataFrame(rows).round(4)
table.to_csv(REPORT_DIR / "day5_subgroup_metrics.csv", index=False)
pd.set_option("display.width", 200)
print(table[["attribute", "group", "n", "prevalence", "roc_auc", "recall",
             "precision", "fpr", "mean_pred", "ece"]].to_string(index=False))

# 2. Figure: ROC-AUC with 95% CI and recall by group
fig, axes = plt.subplots(1, 2, figsize=(12, 7), sharey=True)
labels = [f"{r.attribute}: {r.group}" for r in table.itertuples()]
ypos = np.arange(len(table))[::-1]
axes[0].errorbar(
    table["roc_auc"], ypos,
    xerr=[table["roc_auc"] - table["auc_ci_low"], table["auc_ci_high"] - table["roc_auc"]],
    fmt="o", capsize=3,
)
axes[0].set_title("ROC-AUC (95% bootstrap CI)")
axes[1].scatter(table["recall"], ypos)
axes[1].axvline(0.70, color="k", linestyle="--", linewidth=1)
axes[1].set_title(f"Recall at threshold {thr:.3f}")
axes[0].set_yticks(ypos)
axes[0].set_yticklabels(labels)
plt.tight_layout()
plt.savefig(REPORT_DIR / "day5_subgroup_plot.png", dpi=300)
plt.close()

# 3. Do the SHAP drivers differ across groups? (full test set)
base = joblib.load(MODEL_DIR / "final_uncalibrated.joblib")
_, sv = compute_shap(base, X_test)
cols = list(X_test.columns)
overall = mean_abs_shap(sv, cols)

drv_rows = []
for attr, labels_s in groups.items():
    for g in labels_s.dropna().unique():
        mask = (labels_s == g).values
        if mask.sum() < 200:
            continue
        imp = mean_abs_shap(sv[mask], cols)
        rho = spearmanr(imp[cols], overall[cols])[0]
        drv_rows.append({
            "attribute": attr, "group": g, "n": int(mask.sum()),
            "top5": ", ".join(imp.nlargest(5).index),
            "spearman_vs_overall": round(float(rho), 3),
        })
drivers = pd.DataFrame(drv_rows)
drivers.to_csv(REPORT_DIR / "day5_subgroup_shap_drivers.csv", index=False)
print("\n", drivers.to_string(index=False))
print("\nSaved Day 5 files to reports/")