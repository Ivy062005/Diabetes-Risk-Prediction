from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "diabetes.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"
MODEL_DIR = PROJECT_ROOT / "models"

TARGET = "Diabetes_binary"
LABEL_COLUMNS = ["Diabetes_binary", "Diabetes_012"]
RANDOM_STATE = 42


ID_COLUMNS = ["ID"]


def load_clean_data(drop_duplicates=True):
    """Load the CDC file, drop identifier columns, then remove duplicate rows."""
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=[c for c in ID_COLUMNS if c in df.columns])
    n_before = len(df)
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    return df, n_before - len(df)


def make_split(df, test_size=0.20):
    drop_cols = [c for c in LABEL_COLUMNS if c in df.columns]
    X = df.drop(columns=drop_cols)
    y = df[TARGET].astype(int)
    return train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )


def save_split(X_train, X_test, y_train, y_test):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    X_train.to_csv(PROCESSED_DIR / "X_train.csv", index=False)
    X_test.to_csv(PROCESSED_DIR / "X_test.csv", index=False)
    y_train.to_csv(PROCESSED_DIR / "y_train.csv", index=False)
    y_test.to_csv(PROCESSED_DIR / "y_test.csv", index=False)


def load_split():
    X_train = pd.read_csv(PROCESSED_DIR / "X_train.csv")
    X_test = pd.read_csv(PROCESSED_DIR / "X_test.csv")
    y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv").iloc[:, 0]
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv").iloc[:, 0]
    return X_train, X_test, y_train, y_test