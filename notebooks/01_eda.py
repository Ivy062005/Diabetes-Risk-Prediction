
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Locate the CSV relative to the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "diabetes.csv"

df = pd.read_csv(DATA_PATH)

print("=" * 50)
print("DIABETES DATASET: INITIAL EXPLORATION")
print("=" * 50)

print("\n1. Dataset dimensions:")
print(f"Rows: {df.shape[0]:,}")
print(f"Columns: {df.shape[1]}")

print("\n2. Column names:")
print(df.columns.tolist())

print("\n3. First five records:")
print(df.head())

print("\n4. Data types:")
print(df.dtypes)

print("\n5. Missing values:")
print(df.isnull().sum())

print("\n6. Duplicate rows:")
print(df.duplicated().sum())

print("\n7. Summary statistics:")
print(df.describe().T)
TARGET = "Diabetes_binary"

if TARGET not in df.columns:
    print(f"\nTarget '{TARGET}' was not found.")
    print("Check the column names and dataset documentation.")
else:
    print("\n8. Target class counts:")
    print(df[TARGET].value_counts(dropna=False).sort_index())

    print("\n9. Target class percentages:")
    print(
        (df[TARGET].value_counts(normalize=True) * 100)
        .sort_index()
        .round(2)
    )

    df[TARGET].value_counts().sort_index().plot(
        kind="bar",
        rot=0,
        figsize=(6, 4)
    )

    plt.title("Distribution of Diabetes Target Classes")
    plt.xlabel("Target class (0 = neither, 1 = prediabetes/diabetes)")
    plt.ylabel("Number of records")
    plt.tight_layout()
    plt.show()


print("\n10. Data quality checks")

print("Missing cells:", int(df.isnull().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))

if TARGET in df.columns:
    print("Missing target values:", int(df[TARGET].isnull().sum()))

    print("\nValues in the target column:")
    print(df[TARGET].value_counts(dropna=False))

print("\nUnique values per column:")
print(df.nunique().sort_values())



# Common columns in the UCI CDC Diabetes Health Indicators dataset
candidate_features = [
    "BMI",
    "Age",
    "HighBP",
    "HighChol",
    "PhysActivity",
    "GenHlth"
]

available_features = [
    col for col in candidate_features if col in df.columns
]

if available_features:
    df[available_features].hist(
        bins=20,
        figsize=(12, 8),
        edgecolor="black"
    )

    plt.suptitle("Distributions of Selected Health Indicators")
    plt.tight_layout()
    plt.show()
else:
    print("None of the expected feature columns were found.")


REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)

# Save summary statistics and data-quality results
df.describe(include="all").T.to_csv(
    REPORT_DIR / "summary_statistics.csv"
)

quality_report = pd.DataFrame({
    "data_type": df.dtypes.astype(str),
    "missing_values": df.isnull().sum(),
    "unique_values": df.nunique(),
})

quality_report.to_csv(REPORT_DIR / "data_quality_report.csv")

print("\nEDA summary files saved in:", REPORT_DIR)
