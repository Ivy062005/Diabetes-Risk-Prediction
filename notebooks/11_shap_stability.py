import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import REPORT_DIR, load_split
from src.explain import compute_shap, explain_sample, mean_abs_shap
from src.models import get_models

N_RUNS = 10
TOP_K = 5

X_train, X_test, y_train, _ = load_split()
cols = list(X_train.columns)
Xs = explain_sample(X_test, n=4000)
template = get_models()["XGBoost"]

importances = []
for run in range(N_RUNS):
    print(f"Run {run + 1}/{N_RUNS}")
    idx = X_train.sample(frac=0.8, random_state=100 + run).index
    model = clone(template).set_params(random_state=100 + run)
    model.fit(X_train.loc[idx], y_train.loc[idx])
    _, sv = compute_shap(model, Xs)
    importances.append(mean_abs_shap(sv, cols))

imp = pd.DataFrame(importances).reset_index(drop=True)
imp.to_csv(REPORT_DIR / "day4_stability_importances.csv", index=False)

# Pairwise rank correlation and top-5 overlap
rhos, overlaps = [], []
for a, b in combinations(range(N_RUNS), 2):
    rhos.append(spearmanr(imp.iloc[a], imp.iloc[b])[0])
    top_a = set(imp.iloc[a].nlargest(TOP_K).index)
    top_b = set(imp.iloc[b].nlargest(TOP_K).index)
    overlaps.append(len(top_a & top_b) / TOP_K)

print(f"\nMean Spearman rank correlation: {np.mean(rhos):.3f} (min {np.min(rhos):.3f})")
print(f"Mean top-{TOP_K} overlap: {np.mean(overlaps):.2f} (min {np.min(overlaps):.2f})")

# Per-feature rank across runs
ranks = imp.rank(axis=1, ascending=False)
summary = pd.DataFrame({
    "mean_importance": imp.mean(),
    "std_importance": imp.std(),
    "mean_rank": ranks.mean(),
    "rank_std": ranks.std(),
}).sort_values("mean_rank").round(4)
print(summary.head(10))
summary.to_csv(REPORT_DIR / "day4_stability_summary.csv")

pd.DataFrame([{
    "n_runs": N_RUNS,
    "mean_spearman": np.mean(rhos),
    "min_spearman": np.min(rhos),
    "mean_top5_overlap": np.mean(overlaps),
    "min_top5_overlap": np.min(overlaps),
}]).round(4).to_csv(REPORT_DIR / "day4_stability_metrics.csv", index=False)
print("Saved stability files to reports/")