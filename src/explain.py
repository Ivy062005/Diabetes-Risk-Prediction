import numpy as np
import pandas as pd
import shap


def explain_sample(X, n=4000, seed=42):
    """A fixed random sample of rows, so every SHAP run uses the same people."""
    return X.sample(n=min(n, len(X)), random_state=seed)


def compute_shap(model, X):
    """SHAP values for a fitted tree model. Returns the explainer and an array."""
    explainer = shap.TreeExplainer(model)
    values = np.asarray(explainer.shap_values(X))
    return explainer, values


def mean_abs_shap(values, feature_names):
    return pd.Series(np.abs(values).mean(axis=0), index=feature_names)


def base_value(explainer):
    return float(np.ravel(explainer.expected_value)[0])