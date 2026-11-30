"""Unit tests for dataset ingestion, validation, cleaning, summarization, and splitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from churn_pipeline.config import load_config
from churn_pipeline.data import (
    DataValidationError,
    REQUIRED_COLUMNS,
    clean_dataset,
    load_raw_dataset,
    split_train_test,
    summarize_dataset,
    validate_dataset_columns,
)


def _make_raw_row(**overrides: object) -> dict[str, object]:
    """Create a single synthetic raw Telco-style record for testing."""
    row: dict[str, object] = {
        "customerID": "0001-TEST",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 55.0,
        "TotalCharges": "660.0",
        "Churn": "No",
    }
    row.update(overrides)
    return row


def _make_sample_df(n_rows: int = 20) -> pd.DataFrame:
    """Create a balanced synthetic raw Telco DataFrame for unit tests."""
    rows = []
    for idx in range(n_rows):
        churn = "Yes" if idx % 4 == 0 else "No"
        tenure = 0 if idx == 0 else (idx * 3)
        total = " " if tenure == 0 else f"{tenure * 50.0:.2f}"
        rows.append(
            _make_raw_row(
                customerID=f"{idx:04d}-CUST",
                tenure=tenure,
                MonthlyCharges=50.0 + idx,
                TotalCharges=total,
                Churn=churn,
            )
        )
    return pd.DataFrame(rows)


def test_load_raw_dataset_success_and_reordered_columns(tmp_path: Path) -> None:
    """CSV loads cleanly even when columns appear in a non-default order."""
    df = _make_sample_df(6)
    reordered_cols = list(reversed(REQUIRED_COLUMNS))
    csv_path = tmp_path / "telco.csv"
    df[reordered_cols].to_csv(csv_path, index=False)

    loaded = load_raw_dataset(file_path=csv_path)
    assert len(loaded) == 6
    assert set(REQUIRED_COLUMNS).issubset(loaded.columns)


def test_load_raw_dataset_missing_file_raises(tmp_path: Path) -> None:
    """Missing CSV path raises FileNotFoundError with expected path details."""
    missing = tmp_path / "missing.csv"
    with pytest.raises(FileNotFoundError, match="Dataset file not found at expected path"):
        load_raw_dataset(file_path=missing)


def test_validate_dataset_columns_missing_raises() -> None:
    """Missing required columns produce a clear DataValidationError."""
    df = _make_sample_df(4).drop(columns=["TotalCharges", "Contract"])
    with pytest.raises(DataValidationError, match="Contract, TotalCharges"):
        validate_dataset_columns(df)


def test_clean_dataset_does_not_mutate_input_and_strips_whitespace() -> None:
    """Cleaning copies input, strips string whitespace, and preserves service categories."""
    raw = pd.DataFrame(
        [
            _make_raw_row(
                customerID=" 1001-A ",
                Contract=" Month-to-month ",
                MultipleLines=" No phone service ",
                OnlineSecurity=" No internet service ",
                TotalCharges=" 120.50 ",
                Churn=" Yes ",
            ),
            _make_raw_row(customerID="1002-B", Churn="No"),
        ]
    )
    snapshot = raw.copy(deep=True)

    cleaned = clean_dataset(raw)
    pd.testing.assert_frame_equal(raw, snapshot)

    assert cleaned.loc[0, "customerID"] == "1001-A"
    assert cleaned.loc[0, "Contract"] == "Month-to-month"
    assert cleaned.loc[0, "MultipleLines"] == "No phone service"
    assert cleaned.loc[0, "OnlineSecurity"] == "No internet service"
    assert cleaned.loc[0, "TotalCharges"] == pytest.approx(120.50)
    assert cleaned.loc[0, "Churn"] == 1
    assert cleaned.loc[1, "Churn"] == 0


def test_clean_dataset_handles_blank_total_charges_and_zero_tenure() -> None:
    """Blank TotalCharges and zero-tenure records become NaN without dropping or zero-filling."""
    raw = pd.DataFrame(
        [
            _make_raw_row(customerID="1001-ZERO", tenure=0, TotalCharges=" ", Churn="No"),
            _make_raw_row(customerID="1002-BAD", tenure=5, TotalCharges="not_a_number", Churn="Yes"),
            _make_raw_row(customerID="1003-OK", tenure=10, TotalCharges="500.0", Churn="No"),
        ]
    )
    cleaned = clean_dataset(raw)

    assert len(cleaned) == 3
    assert pd.api.types.is_float_dtype(cleaned["TotalCharges"])
    assert np.isnan(cleaned.loc[0, "TotalCharges"])
    assert np.isnan(cleaned.loc[1, "TotalCharges"])
    assert cleaned.loc[2, "TotalCharges"] == pytest.approx(500.0)


def test_clean_dataset_removes_exact_and_customer_id_duplicates() -> None:
    """Exact duplicates and duplicate customerIDs are removed deterministically (keep='first')."""
    row_a = _make_raw_row(customerID="1001-A", MonthlyCharges=50.0, Churn="No")
    row_a_exact = _make_raw_row(customerID="1001-A", MonthlyCharges=50.0, Churn="No")
    row_a_conflict = _make_raw_row(customerID="1001-A", MonthlyCharges=99.0, Churn="Yes")
    row_b = _make_raw_row(customerID="1002-B", MonthlyCharges=70.0, Churn="Yes")

    raw = pd.DataFrame([row_a, row_a_exact, row_a_conflict, row_b])
    cleaned = clean_dataset(raw)

    assert len(cleaned) == 2
    assert list(cleaned["customerID"]) == ["1001-A", "1002-B"]
    assert cleaned.loc[0, "MonthlyCharges"] == pytest.approx(50.0)
    assert cleaned.loc[0, "Churn"] == 0


def test_clean_dataset_removes_invalid_targets_and_maps_yes_no() -> None:
    """Rows with missing or invalid Churn values are dropped; Yes/No maps to 1/0."""
    raw = pd.DataFrame(
        [
            _make_raw_row(customerID="1001-A", Churn="Yes"),
            _make_raw_row(customerID="1002-B", Churn="No"),
            _make_raw_row(customerID="1003-C", Churn=np.nan),
            _make_raw_row(customerID="1004-D", Churn=" "),
            _make_raw_row(customerID="1005-E", Churn="Unknown"),
        ]
    )
    cleaned = clean_dataset(raw)

    assert len(cleaned) == 2
    assert list(cleaned["Churn"]) == [1, 0]
    assert pd.api.types.is_integer_dtype(cleaned["Churn"])


def test_clean_dataset_retains_valid_duplicate_customer_id_when_first_has_invalid_target() -> None:
    """Invalid-target rows are removed before resolving duplicate customerIDs."""
    import io
    import logging

    from churn_pipeline import data as data_module

    raw = pd.DataFrame(
        [
            _make_raw_row(customerID="9999-REG", MonthlyCharges=99.0, Churn="Invalid"),
            _make_raw_row(customerID="9999-REG", MonthlyCharges=65.0, Churn="Yes"),
        ]
    )

    log_stream = io.StringIO()
    stream_handler = logging.StreamHandler(log_stream)
    data_module.logger.addHandler(stream_handler)
    try:
        cleaned = clean_dataset(raw)
    finally:
        data_module.logger.removeHandler(stream_handler)

    assert len(cleaned) == 1
    assert cleaned.loc[0, "customerID"] == "9999-REG"
    assert cleaned.loc[0, "MonthlyCharges"] == pytest.approx(65.0)
    assert cleaned.loc[0, "Churn"] == 1
    assert "9999-REG" not in log_stream.getvalue()


def test_summarize_dataset_returns_expected_structure() -> None:
    """Dataset summary captures counts, missingness, duplicates, target distribution, and stats."""
    raw = pd.DataFrame(
        [
            _make_raw_row(customerID="1001-A", tenure=0, TotalCharges=" ", Churn="No"),
            _make_raw_row(customerID="1001-A", tenure=0, TotalCharges=" ", Churn="No"),
            _make_raw_row(customerID="1002-B", tenure=12, TotalCharges="600.0", Churn="Yes"),
            _make_raw_row(customerID="1003-C", tenure=24, TotalCharges="1200.0", Churn="No"),
        ]
    )
    summary = summarize_dataset(raw)

    assert summary["row_count"] == 4
    assert summary["column_count"] == 21
    assert summary["exact_duplicate_count"] == 1
    assert summary["duplicate_id_count"] == 1
    assert summary["target_distribution"]["No"]["count"] == 3
    assert summary["target_distribution"]["No"]["percentage"] == pytest.approx(75.0)
    assert summary["target_distribution"]["Yes"]["count"] == 1
    assert "tenure" in summary["numeric_summary"]


def test_split_train_test_stratified_reproducible_and_excludes_id_and_target() -> None:
    """Train/test split is stratified (80/20), reproducible, and drops customerID and Churn."""
    cfg = load_config()
    raw = _make_sample_df(40)  # 10 positives (25%), 30 negatives (75%)
    cleaned = clean_dataset(raw, config=cfg)

    split1 = split_train_test(cleaned, config=cfg)
    split2 = split_train_test(cleaned, config=cfg)

    assert len(split1.X_train) == 32
    assert len(split1.X_test) == 8
    assert "customerID" not in split1.X_train.columns
    assert "Churn" not in split1.X_train.columns
    assert "customerID" not in split1.X_test.columns
    assert "Churn" not in split1.X_test.columns

    # Stratification check: 25% positive rate in both train (8/32) and test (2/8)
    assert split1.y_train.sum() == 8
    assert split1.y_test.sum() == 2

    # Reproducibility check
    pd.testing.assert_frame_equal(split1.X_train, split2.X_train)
    pd.testing.assert_frame_equal(split1.X_test, split2.X_test)
    pd.testing.assert_series_equal(split1.y_train, split2.y_train)
    pd.testing.assert_series_equal(split1.y_test, split2.y_test)
