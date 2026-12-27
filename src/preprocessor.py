"""Tabular data preprocessing pipeline with strict input validation and clear error messages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


class InputValidationError(ValueError):
    """Raised when user-supplied dataset, columns, or parameters fail validation."""


@dataclass(frozen=True)
class SplitDatasets:
    """Container for train/test feature matrices and target vectors."""

    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def load_csv_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load a CSV file after validating path existence, extension, and non-empty contents."""
    path = Path(csv_path)
    if not path.exists():
        raise InputValidationError(
            f"Input file not found: '{path}'. Provide a valid path to a CSV dataset."
        )
    if not path.is_file():
        raise InputValidationError(
            f"Input path '{path}' is a directory, not a CSV file."
        )
    if path.suffix.lower() != ".csv":
        raise InputValidationError(
            f"Unsupported file type '{path.suffix}' for '{path.name}'. Expected a '.csv' file."
        )
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise InputValidationError(
            f"Input CSV '{path.name}' is completely empty and has no header or rows."
        ) from exc
    except Exception as exc:
        raise InputValidationError(
            f"Could not read CSV file '{path.name}': {exc}"
        ) from exc

    if df.empty:
        raise InputValidationError(
            f"Input CSV '{path.name}' has headers {list(df.columns)} but 0 data rows."
        )
    return df


def validate_inputs(
    df: pd.DataFrame,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    target_col: str,
    iqr_multiplier: float = 1.5,
    test_size: float = 0.2,
) -> None:
    """Validate DataFrame schema, column types, and preprocessing parameters."""
    if not isinstance(df, pd.DataFrame):
        raise InputValidationError(
            f"Expected a pandas DataFrame, got {type(df).__name__}."
        )
    if df.empty:
        raise InputValidationError(
            "Input DataFrame is empty (0 rows). Provide at least 2 rows before preprocessing."
        )

    required = list(dict.fromkeys([*numeric_cols, *categorical_cols, target_col]))
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise InputValidationError(
            f"Missing required column(s): {missing}. Available columns: {list(df.columns)}."
        )

    overlap = set(numeric_cols) & set(categorical_cols)
    if overlap:
        raise InputValidationError(
            f"Columns cannot be both numeric and categorical: {sorted(overlap)}."
        )
    if target_col in numeric_cols or target_col in categorical_cols:
        raise InputValidationError(
            f"Target column '{target_col}' must not be listed in numeric or categorical feature columns."
        )

    for col in numeric_cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise InputValidationError(
                f"Numeric column '{col}' contains non-numeric values (dtype='{df[col].dtype}')."
            )
        if df[col].dropna().empty:
            raise InputValidationError(
                f"Numeric column '{col}' contains only missing values and cannot be imputed."
            )

    if df[target_col].isna().any():
        bad_count = int(df[target_col].isna().sum())
        raise InputValidationError(
            f"Target column '{target_col}' has {bad_count} missing value(s). Drop or fix target labels first."
        )

    if iqr_multiplier <= 0:
        raise InputValidationError(
            f"Invalid iqr_multiplier={iqr_multiplier}. Must be a positive number > 0 (e.g., 1.5)."
        )
    if not (0.0 < test_size < 1.0):
        raise InputValidationError(
            f"Invalid test_size={test_size}. Must be strictly between 0 and 1 (e.g., 0.2)."
        )
    if len(df) < 2:
        raise InputValidationError(
            f"Dataset has only {len(df)} row(s); at least 2 rows are required for a train/test split."
        )


def clean_missing_and_outliers(
    df: pd.DataFrame,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    iqr_multiplier: float = 1.5,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
    """Impute missing values and clip numeric outliers using IQR fences."""
    cleaned = df.copy()
    outlier_report: Dict[str, Dict[str, float]] = {}

    for col in numeric_cols:
        median_val = float(cleaned[col].median())
        cleaned[col] = cleaned[col].fillna(median_val)
        q1 = float(cleaned[col].quantile(0.25))
        q3 = float(cleaned[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - iqr_multiplier * iqr
        upper = q3 + iqr_multiplier * iqr
        outlier_count = int(((cleaned[col] < lower) | (cleaned[col] > upper)).sum())
        cleaned[col] = cleaned[col].clip(lower=lower, upper=upper)
        outlier_report[col] = {
            "median_imputed": median_val,
            "lower_bound": lower,
            "upper_bound": upper,
            "outliers_clipped": float(outlier_count),
        }

    for col in categorical_cols:
        modes = cleaned[col].dropna().mode()
        fill_value = str(modes.iloc[0]) if not modes.empty else "unknown"
        cleaned[col] = cleaned[col].fillna(fill_value).astype(str)

    return cleaned, outlier_report


def encode_categorical_features(
    df: pd.DataFrame,
    categorical_cols: Sequence[str],
) -> pd.DataFrame:
    """One-hot encode categorical columns into deterministic integer indicator columns."""
    if not categorical_cols:
        return df.copy()
    encoded = pd.get_dummies(df, columns=list(categorical_cols), dtype=int)
    return encoded


def split_dataset(
    df: pd.DataFrame,
    target_col: str,
    drop_cols: Sequence[str] = (),
    test_size: float = 0.2,
    random_state: int = 42,
) -> SplitDatasets:
    """Shuffle and split features and target into non-empty train and test sets."""
    feature_cols = [c for c in df.columns if c != target_col and c not in drop_cols]
    if not feature_cols:
        raise InputValidationError(
            "No feature columns remain after excluding target and dropped ID columns."
        )

    n_rows = len(df)
    n_test = max(1, int(round(n_rows * test_size)))
    n_train = n_rows - n_test
    if n_train < 1 or n_test < 1:
        raise InputValidationError(
            f"Cannot split {n_rows} row(s) with test_size={test_size}: train and test sets must both be non-empty."
        )

    rng = np.random.default_rng(random_state)
    shuffled_idx = rng.permutation(n_rows)
    test_idx = shuffled_idx[:n_test]
    train_idx = shuffled_idx[n_test:]

    x_all = df[feature_cols]
    y_all = df[target_col]

    return SplitDatasets(
        x_train=x_all.iloc[train_idx].reset_index(drop=True),
        x_test=x_all.iloc[test_idx].reset_index(drop=True),
        y_train=y_all.iloc[train_idx].reset_index(drop=True),
        y_test=y_all.iloc[test_idx].reset_index(drop=True),
    )


def preprocess_pipeline(
    df: pd.DataFrame,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    target_col: str,
    drop_cols: Sequence[str] = ("record_id",),
    iqr_multiplier: float = 1.5,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[SplitDatasets, Dict[str, object]]:
    """Run full validation, missing/outlier cleaning, categorical encoding, and train/test split."""
    validate_inputs(
        df=df,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        target_col=target_col,
        iqr_multiplier=iqr_multiplier,
        test_size=test_size,
    )
    cleaned_df, outlier_report = clean_missing_and_outliers(
        df=df,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        iqr_multiplier=iqr_multiplier,
    )
    encoded_df = encode_categorical_features(cleaned_df, categorical_cols=categorical_cols)
    splits = split_dataset(
        encoded_df,
        target_col=target_col,
        drop_cols=drop_cols,
        test_size=test_size,
        random_state=random_state,
    )
    summary: Dict[str, object] = {
        "input_rows": len(df),
        "input_columns": len(df.columns),
        "encoded_feature_count": splits.x_train.shape[1],
        "train_rows": len(splits.x_train),
        "test_rows": len(splits.x_test),
        "outliers": outlier_report,
    }
    return splits, summary
