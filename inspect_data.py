
import pandas as pd
from pathlib import Path

# Locate and load the dataset
file_path = Path("data/diabetes.csv")

if not file_path.exists():
    raise FileNotFoundError(
        "Dataset not found. Check that data/diabetes.csv exists."
    )

df = pd.read_csv(file_path)

# Basic dataset information
print("\n--- DATASET OVERVIEW ---")
print("Number of rows and columns:", df.shape)

print("\n--- FIRST FIVE ROWS ---")
print(df.head())

print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

print("\n--- DATA TYPES ---")
print(df.dtypes)

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# Check the expected target column
target_column = "Diabetes_binary"

print("\n--- TARGET CHECK ---")
if target_column in df.columns:
    print("Target column found:", target_column)
    print(df[target_column].value_counts(dropna=False))
    print("\nTarget proportions:")
    print(df[target_column].value_counts(normalize=True))
else:
    print("Expected target column not found.")
    print("Check the dataset columns and documentation.")
