"""Load, clean and split the credit risk dataset."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "credit_risk_dataset.csv"
TARGET = "loan_status"
SEED = 42


def load_raw(path=DATA_PATH):
    return pd.read_csv(path)


def clean(df):
    """Drop exact duplicates and impossible ages / employment lengths.

    Missing values are left in place: they are imputed inside the model
    pipeline, from training rows only.
    """
    df = df.drop_duplicates()
    ok = (df["person_age"] <= 100) & ~(df["person_emp_length"] > 60)
    return df[ok].reset_index(drop=True)


def load_clean(path=DATA_PATH):
    return clean(load_raw(path))


def split(df):
    X, y = df.drop(columns=TARGET), df[TARGET]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
