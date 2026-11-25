import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import MODEL_DIR, REPORT_DIR, load_split
from src.models import get_models

# Change this after you read the table the script prints
FINAL_MODEL = "XGBoost"

X_train, _, y_train, _ = load_split()
oof = pd.read_csv(REPORT_DIR / "oof_probabilities.csv")
y = oof["y_true"].values

# Same folds as Day 1, so the fold scores match the saved predictions
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

rows = []
for name in get_models():
    p = oof[name].values
    aucs, aps = [], []
    for _, idx in cv.split(X_train, y_train):
        aucs.append(roc_auc_score(y[idx], p[idx]))
        aps.append(average_precision_score(y[idx], p[idx]))
    rows.append({
        "model": name,
        "roc_auc_mean": pd.Series(aucs).mean(),
        "roc_auc_std": pd.Series(aucs).std(),
        "pr_auc_mean": pd.Series(aps).mean(),
        "pr_auc_std": pd.Series(aps).std(),
    })

table = pd.DataFrame(rows).round(4)
print(table)
table.to_csv(REPORT_DIR / "day2_fold_metrics.csv", index=False)

# Fit the chosen model on the full training set and save it
model = get_models()[FINAL_MODEL]
model.fit(X_train, y_train)
MODEL_DIR.mkdir(exist_ok=True)
joblib.dump(model, MODEL_DIR / "final_uncalibrated.joblib")
joblib.dump(list(X_train.columns), MODEL_DIR / "feature_names.joblib")
print(f"Saved {FINAL_MODEL} to models/final_uncalibrated.joblib")