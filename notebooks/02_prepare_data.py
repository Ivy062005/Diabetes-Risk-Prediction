
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# --------------------------------------------------
# 1. Set paths and load the dataset
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "diabetes.csv"
REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("=" * 55)
print("DIABETES DATA PREPARATION")
print("=" * 55)

print("\nOriginal dataset shape:", df.shape)

# --------------------------------------------------
# 2. Identify the target
# --------------------------------------------------

TARGET = "Diabetes_binary"

if TARGET not in df.columns:
    raise ValueError(
        f"Target '{TARGET}' was not found. "
        f"Available columns: {df.columns.tolist()}"
    )

if df[TARGET].isnull().any():
    raise ValueError(
        "The target contains missing values. "
        "Investigate these before splitting."
    )

# Remove rows with an invalid target label, if any
valid_target_values = {0, 1}

if not set(df[TARGET].unique()).issubset(valid_target_values):
    raise ValueError(
        "The target is not binary 0/1. "
        "Verify the dataset and target definition."
    )

# --------------------------------------------------
# 3. Separate features (X) and target (y)
# --------------------------------------------------

# Exclude alternative target/label columns if present.
# Otherwise, they could reveal the answer to the model.
possible_target_columns = [
    "Diabetes_binary",
    "Diabetes_012",
]

columns_to_exclude = [
    col for col in possible_target_columns
    if col in df.columns
]

X = df.drop(columns=columns_to_exclude)
y = df[TARGET].astype(int)

print("\nFeature matrix shape:", X.shape)
print("Target shape:", y.shape)
print("Target column:", TARGET)
print("Excluded label columns:", columns_to_exclude)

print("\nFeatures used:")
print(X.columns.tolist())

# --------------------------------------------------
# 4. Check feature data quality
# --------------------------------------------------

print("\nMissing feature values:", int(X.isnull().sum().sum()))
print("Infinite numeric values:",
      int(X.select_dtypes(include="number")
          .isin([float("inf"), float("-inf")]).sum().sum()))

print("\nTarget distribution:")
print(y.value_counts().sort_index())

# --------------------------------------------------
# 5. Create stratified train/test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n--- SPLIT RESULTS ---")
print("Training feature rows:", len(X_train))
print("Testing feature rows:", len(X_test))
print("Training target rows:", len(y_train))
print("Testing target rows:", len(y_test))

print("\nTraining target proportions:")
print(y_train.value_counts(normalize=True).sort_index().round(4))

print("\nTesting target proportions:")
print(y_test.value_counts(normalize=True).sort_index().round(4))

# --------------------------------------------------
# 6. Verify the split
# --------------------------------------------------

assert len(X_train) + len(X_test) == len(df)
assert len(X_train) == len(y_train)
assert len(X_test) == len(y_test)

assert X_train.index.intersection(X_test.index).empty

print("\nVerification passed:")
print("- No rows overlap between training and test sets.")
print("- Features and targets have matching row counts.")
print("- Stratification was requested.")

# Save a compact record of the split for reproducibility
split_summary = pd.DataFrame({
    "dataset": ["training", "testing"],
    "rows": [len(X_train), len(X_test)],
    "class_0_count": [
        int((y_train == 0).sum()),
        int((y_test == 0).sum())
    ],
    "class_1_count": [
        int((y_train == 1).sum()),
        int((y_test == 1).sum())
    ],
})

split_summary.to_csv(
    REPORT_DIR / "train_test_split_summary.csv",
    index=False
)

print("\nSplit summary saved to reports/train_test_split_summary.csv")
