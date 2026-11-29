import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import json
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration import CalibratedModel  # noqa: F401  (needed to load the file)
from src.data import MODEL_DIR, REPORT_DIR, load_split
from src.explain import base_value, compute_shap, explain_sample, mean_abs_shap
from src.models import get_models

X_train, X_test, y_train, _ = load_split()
cols = list(X_train.columns)

base = joblib.load(MODEL_DIR / "final_uncalibrated.joblib")
calibrated = joblib.load(MODEL_DIR / "final_calibrated.joblib")

Xs = explain_sample(X_test, n=4000)
explainer, sv = compute_shap(base, Xs)
print("SHAP values computed:", sv.shape)

# 1. Global importance table, bar plot and beeswarm
importance = mean_abs_shap(sv, cols).sort_values(ascending=False)
importance.to_csv(REPORT_DIR / "day4_shap_importance.csv", header=["mean_abs_shap"])
print(importance.head(10).round(4))

shap.summary_plot(sv, Xs, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig(REPORT_DIR / "day4_shap_bar.png", dpi=300, bbox_inches="tight")
plt.close()

shap.summary_plot(sv, Xs, show=False)
plt.tight_layout()
plt.savefig(REPORT_DIR / "day4_shap_beeswarm.png", dpi=300, bbox_inches="tight")
plt.close()

# 2. Local waterfall plots for three real examples
probs = calibrated.predict_proba(Xs)[:, 1]
with open(MODEL_DIR / "thresholds.json") as f:
    thr = json.load(f)["recall70"]
picks = {
    "high_risk": int(np.argmax(probs)),
    "low_risk": int(np.argmin(probs)),
    "borderline": int(np.argmin(np.abs(probs - thr))),
}
for label, i in picks.items():
    exp = shap.Explanation(
        values=sv[i], base_values=base_value(explainer),
        data=Xs.iloc[i].values, feature_names=cols,
    )
    shap.plots.waterfall(exp, max_display=10, show=False)
    plt.title(f"{label}: calibrated risk {probs[i]:.3f}")
    plt.savefig(REPORT_DIR / f"day4_shap_waterfall_{label}.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(label, "risk", round(float(probs[i]), 3))

# 3. Sanity check: logistic regression coefficients vs mean |SHAP|
lr = get_models()["Logistic Regression"]
lr.fit(X_train, y_train)
coefs = pd.Series(np.abs(lr.named_steps["clf"].coef_[0]), index=cols)
rho, _ = spearmanr(coefs[cols], importance[cols])
print(f"\nSpearman rank correlation, |LR coefficient| vs mean |SHAP|: {rho:.3f}")

pd.DataFrame({
    "mean_abs_shap_xgb": importance[cols],
    "abs_coef_logreg": coefs[cols],
}).sort_values("mean_abs_shap_xgb", ascending=False).to_csv(
    REPORT_DIR / "day4_shap_vs_logreg.csv"
)
print("Saved Day 4 global and local files to reports/")