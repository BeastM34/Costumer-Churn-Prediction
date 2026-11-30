"""Dataset ingestion, schema validation, cleaning, inspection, and stratified splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from churn_pipeline.config import AppConfig, load_config
from churn_pipeline.logging_utils import setup_logging

logger = setup_logging(__name__)

REQUIRED_COLUMNS: tuple[str, ...] = (
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
)

NUMERIC_COLUMNS: tuple[str, ...] = (
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
)


class DataValidationError(ValueError):
    """Raised when the dataset fails structural or content validation."""


@dataclass(frozen=True)
class DatasetSplit:
    """Container for leakage-safe stratified train and test splits."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def validate_dataset_columns(
    df: pd.DataFrame,
    required_columns: tuple[str, ...] = REQUIRED_COLUMNS,
) -> None:
    """Verify that all required columns exist regardless of column ordering.

    Args:
        df: Input DataFrame to validate.
        required_columns: Expected column names.

    Raises:
        DataValidationError: If `df` is not a DataFrame, is empty, or is missing
            any required column.
    """
    if not isinstance(df, pd.DataFrame):
        raise DataValidationError("Input dataset must be a pandas DataFrame.")

    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise DataValidationError(
            f"Dataset is missing required columns: {', '.join(missing_columns)}"
        )

    if df.empty:
        raise DataValidationError("Dataset contains 0 rows.")


def load_raw_dataset(
    config: AppConfig | None = None,
    file_path: Path | str | None = None,
) -> pd.DataFrame:
    """Load the raw IBM Telco Customer Churn CSV using configuration paths.

    Args:
        config: Optional loaded `AppConfig`. Loaded automatically if omitted.
        file_path: Optional override path for testing or custom CSV input.

    Returns:
        Raw DataFrame loaded from CSV after validating required columns.

    Raises:
        FileNotFoundError: If the expected dataset file does not exist.
        DataValidationError: If the CSV cannot be parsed or lacks required columns.
    """
    cfg = config or load_config()
    resolved_path = Path(file_path).resolve() if file_path is not None else cfg.paths.raw_data_path

    if not resolved_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at expected path: {resolved_path}. "
            "Place 'WA_Fn-UseC_-Telco-Customer-Churn.csv' at this location before running ingestion."
        )

    try:
        df = pd.read_csv(resolved_path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError, UnicodeDecodeError) as exc:
        raise DataValidationError(
            f"Failed to read CSV dataset at {resolved_path}: {exc}"
        ) from exc

    validate_dataset_columns(df)
    logger.info(
        "Loaded raw dataset from %s with %d rows and %d columns.",
        resolved_path,
        len(df),
        df.shape[1],
    )
    return df


def _strip_string_whitespace(df: pd.DataFrame) -> pd.DataFrame:
    """Strip leading/trailing whitespace on string values without altering missing values."""
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].map(
                lambda val: (val.strip() if val.strip() != "" else np.nan)
                if isinstance(val, str)
                else val
            )
    return df


def _coerce_numeric_column(series: pd.Series, prefer_integer: bool = False) -> pd.Series:
    """Coerce a series to numeric, preserving integer dtype only when no NaNs exist."""
    numeric = pd.to_numeric(series, errors="coerce")
    if prefer_integer and not numeric.isna().any():
        return numeric.astype("int64")
    return numeric.astype("float64")


def clean_dataset(
    df: pd.DataFrame,
    config: AppConfig | None = None,
) -> pd.DataFrame:
    """Clean and validate the raw Telco Customer Churn DataFrame.

    Cleaning steps:
    1. Copy the input DataFrame and validate required columns.
    2. Strip leading/trailing whitespace from string values (converting empty strings to NaN).
    3. Safely coerce `TotalCharges`, `tenure`, `MonthlyCharges`, and `SeniorCitizen` to numeric.
       Missing `TotalCharges` values (including expected blank strings at `tenure == 0`) are
       retained as `NaN` rather than silently replaced with 0 or imputed with global statistics,
       preventing data leakage prior to train/test splitting.
    4. Drop exact duplicate rows.
    5. Drop rows with missing or unrecognized target (`Churn`) labels before resolving
       conflicting `customerID` duplicates so invalid records do not shadow valid ones.
    6. Drop remaining conflicting duplicate `customerID` rows deterministically (`keep="first"`).
    7. Map `Churn` from `Yes`/`No` to integer `1`/`0`.

    Args:
        df: Raw Telco DataFrame.
        config: Optional `AppConfig`. Loaded automatically if omitted.

    Returns:
        Cleaned DataFrame with numeric types standardized and binary integer target `Churn`.
    """
    cfg = config or load_config()
    validate_dataset_columns(df)

    cleaned = df.copy()
    initial_rows = len(cleaned)
    cleaned = _strip_string_whitespace(cleaned)

    # Coerce numeric columns safely.
    cleaned["TotalCharges"] = _coerce_numeric_column(cleaned["TotalCharges"], prefer_integer=False)
    cleaned["MonthlyCharges"] = _coerce_numeric_column(
        cleaned["MonthlyCharges"], prefer_integer=False
    )
    cleaned["tenure"] = _coerce_numeric_column(cleaned["tenure"], prefer_integer=True)
    cleaned["SeniorCitizen"] = _coerce_numeric_column(
        cleaned["SeniorCitizen"], prefer_integer=True
    )

    # Investigate and log TotalCharges missingness without inventing values or leaking splits.
    missing_total_mask = cleaned["TotalCharges"].isna()
    missing_total_count = int(missing_total_mask.sum())
    if missing_total_count > 0:
        zero_tenure_missing = int((missing_total_mask & (cleaned["tenure"] == 0)).sum())
        nonzero_tenure_missing = missing_total_count - zero_tenure_missing
        logger.info(
            "Detected %d missing/blank TotalCharges values (%d with tenure == 0, %d with tenure > 0); "
            "retaining as NaN for fold-safe pipeline handling.",
            missing_total_count,
            zero_tenure_missing,
            nonzero_tenure_missing,
        )

    # Remove exact duplicate rows.
    before_exact_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    exact_duplicates_removed = before_exact_dedup - len(cleaned)
    if exact_duplicates_removed > 0:
        logger.info("Removed %d exact duplicate rows.", exact_duplicates_removed)

    # Validate target labels before resolving conflicting customerID duplicates so that
    # an earlier invalid-target row cannot cause a later valid-target row to be dropped.
    target_col = cfg.data.target_column
    pos_label = cfg.data.positive_label
    neg_label = cfg.data.negative_label
    valid_targets = {pos_label, neg_label}

    valid_target_mask = cleaned[target_col].isin(valid_targets)
    invalid_target_count = int((~valid_target_mask).sum())
    if invalid_target_count > 0:
        cleaned = cleaned.loc[valid_target_mask].copy()
        logger.info(
            "Removed %d rows with missing or invalid target '%s' values.",
            invalid_target_count,
            target_col,
        )

    if cleaned.empty:
        raise DataValidationError("No valid records remain after cleaning and target validation.")

    # Resolve remaining conflicting duplicate customerID records deterministically (policy: keep='first').
    id_col = cfg.data.id_column
    before_id_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=[id_col], keep="first")
    duplicate_ids_removed = before_id_dedup - len(cleaned)
    if duplicate_ids_removed > 0:
        logger.info(
            "Removed %d conflicting duplicate %s records (policy: keep='first').",
            duplicate_ids_removed,
            id_col,
        )

    cleaned[target_col] = cleaned[target_col].map({pos_label: 1, neg_label: 0}).astype("int64")
    cleaned = cleaned.reset_index(drop=True)

    logger.info(
        "Cleaning complete: %d -> %d rows retained (%d removed total).",
        initial_rows,
        len(cleaned),
        initial_rows - len(cleaned),
    )
    return cleaned


def summarize_dataset(
    df: pd.DataFrame,
    target_column: str = "Churn",
    id_column: str = "customerID",
) -> dict[str, Any]:
    """Build a concise summary dictionary describing dataset shape, quality, and distributions.

    Args:
        df: Input DataFrame (raw or cleaned).
        target_column: Name of the target column.
        id_column: Name of the customer identifier column.

    Returns:
        Dictionary containing row/column counts, dtypes, missing counts, duplicate counts,
        target distribution (counts and percentages), and numeric summary statistics.
    """
    row_count, col_count = df.shape
    missing_counts = {str(col): int(count) for col, count in df.isna().sum().items()}
    exact_duplicates = int(df.duplicated().sum())
    duplicate_ids = int(df.duplicated(subset=[id_column]).sum()) if id_column in df.columns else 0

    target_distribution: dict[str, dict[str, float | int]] = {}
    if target_column in df.columns and row_count > 0:
        counts = df[target_column].value_counts(dropna=False)
        for label, count in counts.items():
            key = "NaN" if pd.isna(label) else str(label)
            target_distribution[key] = {
                "count": int(count),
                "percentage": round(float(count) / row_count * 100.0, 2),
            }

    numeric_df = df.select_dtypes(include=[np.number])
    numeric_summary: dict[str, dict[str, float]] = {}
    if not numeric_df.empty:
        described = numeric_df.describe()
        for col in described.columns:
            numeric_summary[str(col)] = {
                str(stat): (round(float(val), 4) if pd.notna(val) else float("nan"))
                for stat, val in described[col].items()
            }

    return {
        "row_count": int(row_count),
        "column_count": int(col_count),
        "columns": [str(col) for col in df.columns],
        "dtypes": {str(col): str(dtype) for col, dtype in df.dtypes.items()},
        "missing_counts": missing_counts,
        "exact_duplicate_count": exact_duplicates,
        "duplicate_id_count": duplicate_ids,
        "target_distribution": target_distribution,
        "numeric_summary": numeric_summary,
    }


def split_train_test(
    df: pd.DataFrame,
    config: AppConfig | None = None,
) -> DatasetSplit:
    """Split a cleaned dataset into stratified training and holdout test sets.

    Separates predictors (`X`) and target (`y`), explicitly removes the identifier
    column (`customerID`) from `X`, and applies `train_test_split` with stratification
    and the configured random seed prior to fitting any learned transformations.

    Args:
        df: Cleaned DataFrame containing predictors and binary target.
        config: Optional `AppConfig`. Loaded automatically if omitted.

    Returns:
        `DatasetSplit` holding `X_train`, `X_test`, `y_train`, and `y_test`.

    Raises:
        DataValidationError: If target column is missing, contains NaNs, or cannot be stratified.
    """
    cfg = config or load_config()
    target_col = cfg.data.target_column
    id_col = cfg.data.id_column

    if target_col not in df.columns:
        raise DataValidationError(f"Target column '{target_col}' not found in dataset.")

    y = df[target_col]
    if y.isna().any():
        raise DataValidationError(
            f"Target column '{target_col}' contains missing values; clean dataset before splitting."
        )

    if y.nunique() < 2:
        raise DataValidationError(
            f"Target column '{target_col}' must contain at least 2 classes for stratified splitting."
        )

    columns_to_drop = [col for col in (target_col, id_col) if col in df.columns]
    X = df.drop(columns=columns_to_drop).copy()

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y.astype("int64"),
            test_size=cfg.data.test_size,
            stratify=y,
            random_state=cfg.project.random_seed,
        )
    except ValueError as exc:
        raise DataValidationError(f"Stratified train/test split failed: {exc}") from exc

    logger.info(
        "Stratified split complete (seed=%d, test_size=%.2f): train=%d rows, test=%d rows.",
        cfg.project.random_seed,
        cfg.data.test_size,
        len(X_train),
        len(X_test),
    )
    return DatasetSplit(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
    )
