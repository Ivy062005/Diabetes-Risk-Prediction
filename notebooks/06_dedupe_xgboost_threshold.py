import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import (
    REPORT_DIR, load_clean_data, load_split, make_split, save_split,
)
from src.evaluate import (
    best_f1_threshold, metrics_at_threshold,
    threshold_for_recall, threshold_free_metrics,
)
from src.models import get_models

REPORT_DIR.mkdir(exist_ok=True)

# 1. Deduplicate, split once, save the split to disk
df, n_dupes = load_clean_data(drop_duplicates=True)
print(f"Duplicate rows removed: {n_dupes}")
print(f"Rows after deduplication: {len(df)}")

X_train, X_test, y_train, y_test = make_split(df)
save_split(X_train, X_test, y_train, y_test)
X_train, X_test, y_train, y_test = load_split()

print(f"Train: {X_train.shape}  Test: {X_test.shape}")
print(f"Positive rate (train): {y_train.mean():.4f}")

# 2. Out-of-fold probabilities on the TRAINING data only
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = {}
for name, model in get_models().items():
    print(f"Running 5-fold CV for {name} ...")
    oof[name] = cross_val_predict(
        model, X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]

pd.DataFrame(oof).assign(y_true=y_train.values).to_csv(
    REPORT_DIR / "oof_probabilities.csv", index=False
)

# 3. Summary table with two candidate thresholds per model
rows = []
for name, p in oof.items():
    row = {"model": name, **threshold_free_metrics(y_train, p)}

    t_f1 = best_f1_threshold(y_train, p)
    m = metrics_at_threshold(y_train, p, t_f1)
    row.update({f"{k}_bestF1": m[k] for k in ["threshold", "precision", "recall", "f1"]})

    t_rec = threshold_for_recall(y_train, p, 0.70)
    m = metrics_at_threshold(y_train, p, t_rec)
    row.update({f"{k}_recall70": m[k] for k in ["threshold", "precision", "recall", "f1"]})

    rows.append(row)

summary = pd.DataFrame(rows).round(4)
print(summary.T)
summary.to_csv(REPORT_DIR / "day1_cv_comparison_deduped.csv", index=False)
print("Saved reports/day1_cv_comparison_deduped.csv")