import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrator(p, y, method):
    if method == "sigmoid":
        cal = LogisticRegression(C=1e6, max_iter=1000)
        cal.fit(_logit(p), y)
    elif method == "isotonic":
        cal = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        cal.fit(p, y)
    else:
        raise ValueError("method must be 'sigmoid' or 'isotonic'")
    return cal


def apply_calibrator(cal, p, method):
    if method == "sigmoid":
        return cal.predict_proba(_logit(p))[:, 1]
    return cal.predict(p)


def expected_calibration_error(y, p, n_bins=10):
    """ECE with equal-count bins, which suits imbalanced data."""
    y = np.asarray(y)
    p = np.asarray(p)
    order = np.argsort(p)
    ece = 0.0
    for idx in np.array_split(order, n_bins):
        if len(idx) == 0:
            continue
        ece += len(idx) / len(p) * abs(y[idx].mean() - p[idx].mean())
    return float(ece)


class CalibratedModel:
    """A fitted base model plus a probability calibrator, saved as one object."""

    def __init__(self, base, calibrator, method):
        self.base = base
        self.calibrator = calibrator
        self.method = method

    def predict_proba(self, X):
        raw = self.base.predict_proba(X)[:, 1]
        cal = apply_calibrator(self.calibrator, raw, self.method)
        return np.column_stack([1 - cal, cal])