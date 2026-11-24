
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# --------------------------------------------------
# 1. Load data and recreate the same split
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "diabetes.csv")

TARGET = "Diabetes_binary"

if TARGET not in df.columns:
    raise ValueError(f"Target column {TARGET} not found.")

label_columns = [
    c for c in ["Diabetes_binary", "Diabetes_012"]
    if c in df.columns
]

X = df.drop(columns=label_columns).copy()
y = df[TARGET].astype(int)

if y.isnull().any() or not set(y.unique()).issubset({0, 1}):
    raise ValueError("Target must contain only non-missing 0/1 values.")

if len(X.select_dtypes(exclude="number").columns) > 0:
    raise ValueError("Encode non-numeric features before comparison.")

X = X.replace([np.inf, -np.inf], np.nan)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

# --------------------------------------------------
# 2. Define leakage-safe pipelines
# --------------------------------------------------

models = {
    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000)),
    ]),

    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=20,
            random_state=42,
        )),
    ]),

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        )),
    ]),
}

# --------------------------------------------------
# 3. Cross-validate on training data only
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

scoring = {
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "recall": "recall",
    "precision": "precision",
    "f1": "f1",
}

results = []
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

for name, pipeline in models.items():
    print(f"\nEvaluating: {name}")

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=False,
    )

    row = {"model": name}

    for metric in scoring:
        values = scores[f"test_{metric}"]
        row[f"{metric}_mean"] = values.mean()
        row[f"{metric}_std"] = values.std()

    results.append(row)

    # Fit a reusable candidate pipeline on the full training set.
    # The test set is not used in fitting.
    pipeline.fit(X_train, y_train)

    filename = name.lower().replace(" ", "_") + ".joblib"
    joblib.dump(pipeline, MODEL_DIR / filename)

    print("Mean CV ROC-AUC:", f"{row['roc_auc_mean']:.4f}")
    print("Mean CV Average Precision:",
          f"{row['average_precision_mean']:.4f}")

# --------------------------------------------------
# 4. Save comparison results
# --------------------------------------------------

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    "roc_auc_mean", ascending=False
)

results_df.to_csv(
    REPORT_DIR / "model_comparison_cv.csv",
    index=False,
)

print("\n--- CROSS-VALIDATION COMPARISON ---")
print(results_df.round(4).to_string(index=False))

print("\nSaved comparison to:")
print(REPORT_DIR / "model_comparison_cv.csv")

print("\nSaved candidate pipelines to:")
print(MODEL_DIR)
