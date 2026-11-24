
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    ConfusionMatrixDisplay,
)

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "diabetes.csv")

TARGET = "Diabetes_binary"

# CHANGE THIS after reviewing model_comparison_cv.csv
SELECTED_MODEL = "Logistic Regression"

model_files = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
}

if SELECTED_MODEL not in model_files:
    raise ValueError("Unknown model selected.")

target_columns = [
    c for c in ["Diabetes_binary", "Diabetes_012"]
    if c in df.columns
]

X = df.drop(columns=target_columns).copy()
y = df[TARGET].astype(int)

if y.isnull().any() or not set(y.unique()).issubset({0, 1}):
    raise ValueError("Check the target values.")

X = X.replace([np.inf, -np.inf], np.nan)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

model_path = ROOT / "models" / model_files[SELECTED_MODEL]

if not model_path.exists():
    raise FileNotFoundError(f"Model file not found: {model_path}")

model = joblib.load(model_path)

# Evaluate once on the held-out test set
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

metrics = {
    "selected_model": SELECTED_MODEL,
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred, zero_division=0),
    "recall": recall_score(y_test, y_pred, zero_division=0),
    "f1_score": f1_score(y_test, y_pred, zero_division=0),
    "roc_auc": roc_auc_score(y_test, y_prob),
    "average_precision": average_precision_score(y_test, y_prob),
}

print("\n--- FINAL HELD-OUT TEST RESULTS ---")
for name, value in metrics.items():
    if isinstance(value, (float, np.floating)):
        print(f"{name}: {value:.4f}")
    else:
        print(f"{name}: {value}")

print("\n--- CLASSIFICATION REPORT ---")
print(classification_report(y_test, y_pred, zero_division=0))

report_dir = ROOT / "reports"
report_dir.mkdir(exist_ok=True)

pd.DataFrame([metrics]).to_csv(
    report_dir / "final_test_metrics.csv",
    index=False,
)

display = ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    labels=[0, 1],
    display_labels=["Class 0", "Class 1"],
    values_format="d",
)

display.ax_.set_title(f"{SELECTED_MODEL} - Held-out Test Set")
plt.tight_layout()
plt.savefig(
    report_dir / "final_test_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()

print("\nFinal evaluation files saved in reports/.")
