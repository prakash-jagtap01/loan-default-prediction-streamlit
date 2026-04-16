"""
preprocessing.py
Reusable preprocessing utilities for the Loan Default Prediction pipeline.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os

# ── Column categories ─────────────────────────────────────────────────────────
NUMERIC_COLS = [
    "loan_amount", "rate_of_interest", "Interest_rate_spread",
    "Upfront_charges", "term", "property_value",
    "income", "Credit_Score", "LTV", "dtir1"
]

CATEGORICAL_COLS = [
    "loan_limit", "Gender", "approv_in_adv", "loan_type", "loan_purpose",
    "Credit_Worthiness", "open_credit", "business_or_commercial",
    "Neg_ammortization", "interest_only", "lump_sum_payment",
    "construction_type", "occupancy_type", "Secured_by", "total_units",
    "credit_type", "co-applicant_credit_type", "age",
    "submission_of_application", "Region", "Security_Type"
]

TARGET = "Status"


def load_data(path: str) -> pd.DataFrame:
    """Load raw CSV and return a DataFrame."""
    df = pd.read_csv(path)
    return df


def basic_info(df: pd.DataFrame) -> dict:
    """Return basic dataset statistics for reporting."""
    return {
        "shape": df.shape,
        "missing_counts": df.isnull().sum().to_dict(),
        "missing_pct": (df.isnull().mean() * 100).round(2).to_dict(),
        "target_dist": df[TARGET].value_counts().to_dict(),
        "target_pct": (df[TARGET].value_counts(normalize=True) * 100).round(2).to_dict(),
        "duplicates": df.duplicated().sum(),
    }


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values:
    - Numeric  → median
    - Categorical → mode (most frequent)
    """
    df = df.copy()
    for col in NUMERIC_COLS:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    for col in CATEGORICAL_COLS:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    return df


def encode_categoricals(df: pd.DataFrame,
                         encoders: dict = None,
                         fit: bool = True) -> tuple:
    """
    Label-encode all categorical columns.
    Returns (transformed_df, encoders_dict).
    Pass encoders + fit=False at inference time.
    """
    df = df.copy()
    if encoders is None:
        encoders = {}

    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            continue
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders.get(col)
            if le:
                # handle unseen labels gracefully
                known = set(le.classes_)
                df[col] = df[col].astype(str).apply(
                    lambda x: x if x in known else le.classes_[0]
                )
                df[col] = le.transform(df[col])

    return df, encoders


def scale_numerics(df: pd.DataFrame,
                   scaler: StandardScaler = None,
                   fit: bool = True) -> tuple:
    """
    StandardScale all numeric columns present in df.
    Returns (transformed_df, scaler).
    """
    df = df.copy()
    cols = [c for c in NUMERIC_COLS if c in df.columns]

    if fit:
        scaler = StandardScaler()
        df[cols] = scaler.fit_transform(df[cols])
    else:
        df[cols] = scaler.transform(df[cols])

    return df, scaler


def get_feature_cols(df: pd.DataFrame) -> list:
    """Return model feature columns (everything except ID, year, Status)."""
    drop = {"ID", "year", TARGET}
    return [c for c in df.columns if c not in drop]


def full_preprocess(df: pd.DataFrame,
                    encoders: dict = None,
                    scaler: StandardScaler = None,
                    fit: bool = True) -> tuple:
    """
    Full preprocessing pipeline:
      missing → encode → scale
    Returns (X, y, encoders, scaler)
    """
    df = handle_missing(df)
    df, encoders = encode_categoricals(df, encoders, fit=fit)
    df, scaler = scale_numerics(df, scaler, fit=fit)

    feature_cols = get_feature_cols(df)
    X = df[feature_cols]
    y = df[TARGET] if TARGET in df.columns else None

    return X, y, encoders, scaler


def save_artifacts(model, scaler, encoders, model_dir: str = "model"):
    """Persist model, scaler, and encoders to disk."""
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(model,    os.path.join(model_dir, "loan_model.pkl"))
    joblib.dump(scaler,   os.path.join(model_dir, "scaler.pkl"))
    joblib.dump(encoders, os.path.join(model_dir, "encoders.pkl"))
    print(f"[✓] Artifacts saved to '{model_dir}/'")


def load_artifacts(model_dir: str = "model"):
    """Load persisted model, scaler, and encoders."""
    model    = joblib.load(os.path.join(model_dir, "loan_model.pkl"))
    scaler   = joblib.load(os.path.join(model_dir, "scaler.pkl"))
    encoders = joblib.load(os.path.join(model_dir, "encoders.pkl"))
    return model, scaler, encoders
