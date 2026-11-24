
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    ConfusionMatrixDisplay,
    confusion_matrix,
)

# --------------------------------------------------
# 1. Paths and dataset
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "diabetes.csv"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

TARGET = "Diabetes_binary"

if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' not found.")

# Exclude all known target columns from the inputs
label_columns = [
    col for col in ["Diabetes_binary", "Diabetes_012"]
    if col in df.columns
]

X = df.drop(columns=label_columns).copy()
y = df[TARGET].copy()

if y.isnull().any():
    raise ValueError("Target has missing values.")

if not set(y.unique()).issubset({0, 1}):
    raise ValueError("Expected a binary target with values 0 and 1.")

# This baseline expects numeric health-indicator features
non_numeric = X.select_dtypes(exclude="number").columns.tolist()

if non_numeric:
    raise ValueError(
        f"Non-numeric features need encoding first: {non_numeric}"
    )

# Replace infinite numeric values with missing values.
# The imputer below will handle them using training data.
X = X.replace([np.inf, -np.inf], np.nan)
y = y.astype(int)

# --------------------------------------------------
# 2. Stratified train/test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("=" * 55)
print("LOGISTIC REGRESSION BASELINE")
print("=" * 55)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))
print("Number of features:", X_train.shape[1])

# --------------------------------------------------
# 3. Build a leakage-safe pipeline
# --------------------------------------------------

model = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median"),
    ),
    (
        "scaler",
        StandardScaler(),
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),
    ),
])

# The imputer, scaler and classifier are fitted on training data only
model.fit(X_train, y_train)

# --------------------------------------------------
# 4. Predict on the held-out test set
# --------------------------------------------------

y_pred = model.predict(X_test)
y_probability = model.predict_proba(X_test)[:, 1]

# --------------------------------------------------
# 5. Evaluate the model
# --------------------------------------------------

metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(
        y_test, y_pred, zero_division=0
    ),
    "recall": recall_score(
        y_test, y_pred, zero_division=0
    ),
    "f1_score": f1_score(
        y_test, y_pred, zero_division=0
    ),
    "roc_auc": roc_auc_score(y_test, y_probability),
    "pr_auc_average_precision": average_precision_score(
        y_test, y_probability
    ),
}

print("\n--- TEST METRICS ---")

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")

print("\n--- CLASSIFICATION REPORT ---")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "Neither diabetes nor prediabetes",
            "Prediabetes or diabetes",
        ],
        zero_division=0,
    )
)

# --------------------------------------------------
# 6. Confusion matrix
# --------------------------------------------------

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

print("\n--- CONFUSION MATRIX ---")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Class 0", "Class 1"],
)

display.plot(values_format="d")
plt.title("Logistic Regression - Test Confusion Matrix")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "logistic_regression_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()

# --------------------------------------------------
# 7. Save evaluation results
# --------------------------------------------------

pd.DataFrame([metrics]).to_csv(
    REPORT_DIR / "logistic_regression_metrics.csv",
    index=False,
)
# Save the complete fitted pipeline
import joblib

model_path = MODEL_DIR / "logistic_regression_pipeline.joblib"
joblib.dump(model, model_path)

print("Model saved to:", model_path.resolve())
print("File exists:", model_path.exists())
# Save the entire fitted pipeline, not just the classifier
joblib.dump(
    model,
    MODEL_DIR / "logistic_regression_pipeline.joblib",
)

print("\nSaved files:")
print("- reports/logistic_regression_metrics.csv")
print("- reports/logistic_regression_confusion_matrix.png")
print("- models/logistic_regression_pipeline.joblib")

print("\nBaseline training and evaluation completed.")
