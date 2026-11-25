import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.calibration import expected_calibration_error
from src.evaluate import metrics_at_threshold

AGE_BANDS = [
    ("18-39", 1, 4), ("40-54", 5, 7), ("55-64", 8, 9),
    ("65-74", 10, 11), ("75+", 12, 13),
]
INCOME_BANDS = [
    ("<20k", 1, 3), ("20-35k", 4, 5), ("35-75k", 6, 7), (">=75k", 8, 8),
]
EDU_BANDS = [
    ("Below high school", 1, 3), ("High school grad", 4, 4),
    ("Some college", 5, 5), ("College grad", 6, 6),
]


def _band(series, bands):
    out = pd.Series(index=series.index, dtype=object)
    for label, lo, hi in bands:
        out[(series >= lo) & (series <= hi)] = label
    return out


def assign_groups(X):
    """Return a dict: attribute name -> Series of group labels (same index as X)."""
    return {
        "Sex": X["Sex"].map({0: "Female", 1: "Male"}),
        "Age": _band(X["Age"], AGE_BANDS),
        "Income": _band(X["Income"], INCOME_BANDS),
        "Education": _band(X["Education"], EDU_BANDS),
    }


def bootstrap_auc_ci(y, p, n_boot=200, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    aucs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        aucs.append(roc_auc_score(y[i], p[i]))
    return np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)


def group_metrics(y, p, threshold):
    y, p = np.asarray(y), np.asarray(p)
    m = metrics_at_threshold(y, p, threshold)
    lo, hi = bootstrap_auc_ci(y, p)
    fpr = m["fp"] / (m["fp"] + m["tn"]) if (m["fp"] + m["tn"]) else np.nan
    return {
        "n": len(y),
        "prevalence": y.mean(),
        "roc_auc": roc_auc_score(y, p),
        "auc_ci_low": lo,
        "auc_ci_high": hi,
        "pr_auc": average_precision_score(y, p),
        "mean_pred": p.mean(),
        "ece": expected_calibration_error(y, p),
        "flag_rate": (p >= threshold).mean(),
        "recall": m["recall"],
        "precision": m["precision"],
        "fpr": fpr,
    }