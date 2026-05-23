from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_loan_data(path: str | Path) -> pd.DataFrame:
    """Load the loan dataset and validate the target column."""
    df = pd.read_csv(path)
    if "TARGET" not in df.columns:
        raise ValueError("The dataset must contain a TARGET column.")
    return df


def drop_high_missing_columns(
    df: pd.DataFrame,
    missing_threshold: float = 0.60,
    protected_columns: tuple[str, ...] = ("TARGET",),
) -> tuple[pd.DataFrame, list[str]]:
    """Drop columns whose missing fraction is above the threshold."""
    missing_fraction = df.isna().mean()
    drop_cols = [
        col for col, frac in missing_fraction.items()
        if frac > missing_threshold and col not in protected_columns
    ]
    return df.drop(columns=drop_cols), drop_cols


def split_features_target(
    df: pd.DataFrame,
    id_columns: tuple[str, ...] = ("SK_ID_CURR",),
) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate predictors from the binary target and remove identifier-like columns."""
    drop_cols = [col for col in id_columns if col in df.columns]
    X = df.drop(columns=["TARGET"] + drop_cols)
    y = df["TARGET"].astype(int)
    return X, y


def identify_column_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    categorical_columns = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric_columns = [col for col in X.columns if col not in categorical_columns]
    return numeric_columns, categorical_columns


def _make_one_hot_encoder() -> OneHotEncoder:
    """Support both older and newer scikit-learn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_columns, categorical_columns = identify_column_types(X)

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", _make_one_hot_encoder()),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_columns),
            ("cat", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )


def prepare_model_data(
    df: pd.DataFrame,
    missing_threshold: float = 0.60,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Drop high-missing columns, split X/y, and return removed column names."""
    cleaned_df, dropped_columns = drop_high_missing_columns(
        df,
        missing_threshold=missing_threshold,
    )
    X, y = split_features_target(cleaned_df)
    return X, y, dropped_columns
