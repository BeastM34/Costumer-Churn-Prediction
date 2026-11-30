"""Unit tests for the leakage-free TelcoFeatureEngineer transformer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from churn_pipeline.features import (
    ENGINEERED_CATEGORICAL_FEATURES,
    ENGINEERED_NUMERIC_FEATURES,
    TelcoFeatureEngineer,
)


def _make_feature_df(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Build a test DataFrame populated with default Telco predictor columns."""
    defaults: dict[str, object] = {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 10,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.0,
        "TotalCharges": 700.0,
    }
    records = []
    for row in rows:
        merged = dict(defaults)
        merged.update(row)
        records.append(merged)
    return pd.DataFrame(records)


def test_all_six_engineered_features_and_metadata_exclusion() -> None:
    """All six features are created and customerID/Churn are excluded without mutating input."""
    df = _make_feature_df(
        [
            {"customerID": "0001-A", "Churn": 1, "tenure": 6, "MonthlyCharges": 50.0, "TotalCharges": 300.0},
            {"customerID": "0002-B", "Churn": 0, "tenure": 24, "MonthlyCharges": 80.0, "TotalCharges": 1920.0},
        ]
    )
    df.index = pd.Index(["row_a", "row_b"], name="custom_idx")
    original_snapshot = df.copy(deep=True)

    transformer = TelcoFeatureEngineer()
    transformed = transformer.fit_transform(df)

    # Original input must not be mutated
    pd.testing.assert_frame_equal(df, original_snapshot)

    # Row count and custom index preserved
    assert len(transformed) == 2
    assert list(transformed.index) == ["row_a", "row_b"]

    # Identifiers and target excluded; predictors preserved
    assert "customerID" not in transformed.columns
    assert "Churn" not in transformed.columns
    assert "gender" in transformed.columns

    for col in (*ENGINEERED_NUMERIC_FEATURES, *ENGINEERED_CATEGORICAL_FEATURES):
        assert col in transformed.columns


def test_tenure_group_boundaries() -> None:
    """Tenure boundary values map to the exact expected bucket labels."""
    tenures = [0, 12, 13, 24, 25, 48, 49, 60, 61, 72]
    expected = [
        "0-12m",
        "0-12m",
        "13-24m",
        "13-24m",
        "25-48m",
        "25-48m",
        "49-60m",
        "49-60m",
        "61+m",
        "61+m",
    ]
    df = _make_feature_df([{"tenure": t, "TotalCharges": float(t * 50)} for t in tenures])

    transformed = TelcoFeatureEngineer().fit_transform(df)
    assert list(transformed["tenure_group"]) == expected


def test_avg_monthly_spend_and_zero_tenure_fallback() -> None:
    """avg_monthly_spend uses TotalCharges/tenure and falls back to MonthlyCharges when tenure == 0."""
    df = _make_feature_df(
        [
            {"tenure": 10, "MonthlyCharges": 60.0, "TotalCharges": 500.0},
            {"tenure": 0, "MonthlyCharges": 45.5, "TotalCharges": np.nan},
            {"tenure": 5, "MonthlyCharges": 20.0, "TotalCharges": np.nan},
        ]
    )
    transformed = TelcoFeatureEngineer().fit_transform(df)

    assert transformed.loc[0, "avg_monthly_spend"] == pytest.approx(50.0)
    assert transformed.loc[1, "avg_monthly_spend"] == pytest.approx(45.5)
    assert np.isnan(transformed.loc[2, "avg_monthly_spend"])


def test_total_services_counts_only_exact_yes_values() -> None:
    """Only exact normalized 'Yes' counts; 'No phone service' and 'No internet service' are excluded."""
    df = _make_feature_df(
        [
            {
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "No",
                "OnlineSecurity": "No internet service",
                "OnlineBackup": "No internet service",
                "DeviceProtection": "No internet service",
                "TechSupport": "No internet service",
                "StreamingTV": "No internet service",
                "StreamingMovies": "No internet service",
            },
            {
                "PhoneService": " Yes ",
                "MultipleLines": "Yes",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "Yes",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "No",
            },
        ]
    )
    transformed = TelcoFeatureEngineer().fit_transform(df)
    assert list(transformed["total_services"]) == [0, 5]


def test_is_month_to_month_and_charge_to_avg_ratio() -> None:
    """is_month_to_month and charge_to_avg_ratio handle contracts and low-spend floors."""
    df = _make_feature_df(
        [
            {"Contract": "Month-to-month", "tenure": 10, "MonthlyCharges": 80.0, "TotalCharges": 400.0},
            {"Contract": "One year", "tenure": 10, "MonthlyCharges": 10.0, "TotalCharges": 5.0},
            {"Contract": "Two year", "tenure": 10, "MonthlyCharges": 50.0, "TotalCharges": np.nan},
        ]
    )
    transformed = TelcoFeatureEngineer().fit_transform(df)

    assert list(transformed["is_month_to_month"]) == [1, 0, 0]
    # avg_monthly_spend = 40.0 -> 80.0 / 40.0 = 2.0
    assert transformed.loc[0, "charge_to_avg_ratio"] == pytest.approx(2.0)
    # avg_monthly_spend = 0.5 -> floored at 1.0 -> 10.0 / 1.0 = 10.0
    assert transformed.loc[1, "charge_to_avg_ratio"] == pytest.approx(10.0)
    # TotalCharges is NaN -> charge_to_avg_ratio is NaN safely
    assert np.isnan(transformed.loc[2, "charge_to_avg_ratio"])


def test_high_monthly_charges_threshold_learned_without_data_leakage() -> None:
    """Quantile threshold is learned strictly in fit() and never updated during transform()."""
    train_df = _make_feature_df(
        [
            {"MonthlyCharges": 20.0},
            {"MonthlyCharges": 30.0},
            {"MonthlyCharges": 40.0},
            {"MonthlyCharges": 50.0},
        ]
    )
    expected_train_q75 = float(train_df["MonthlyCharges"].quantile(0.75))

    # Test data has vastly higher charges; if leakage occurred, threshold would jump above 42.5
    test_df = _make_feature_df(
        [
            {"MonthlyCharges": 100.0},
            {"MonthlyCharges": 200.0},
            {"MonthlyCharges": 300.0},
            {"MonthlyCharges": 400.0},
        ]
    )

    transformer = TelcoFeatureEngineer(high_monthly_charges_quantile=0.75)
    train_out = transformer.fit_transform(train_df)
    assert transformer.monthly_charge_threshold_ == pytest.approx(expected_train_q75)
    assert list(train_out["is_high_monthly_charges"]) == [0, 0, 0, 1]

    test_out = transformer.transform(test_df)
    # Threshold must remain anchored to training distribution
    assert transformer.monthly_charge_threshold_ == pytest.approx(expected_train_q75)
    # Every test customer exceeds the training 75th percentile (42.5)
    assert list(test_out["is_high_monthly_charges"]) == [1, 1, 1, 1]


def test_transform_before_fit_raises_not_fitted_error() -> None:
    """Calling transform() prior to fit() raises NotFittedError."""
    df = _make_feature_df([{"MonthlyCharges": 50.0}])
    transformer = TelcoFeatureEngineer()
    with pytest.raises(NotFittedError):
        transformer.transform(df)


def test_missing_required_columns_raises_value_error() -> None:
    """Missing required input columns produce an informative ValueError."""
    df = _make_feature_df([{"MonthlyCharges": 50.0}]).drop(columns=["Contract", "TechSupport"])
    transformer = TelcoFeatureEngineer()
    with pytest.raises(ValueError, match="Contract, TechSupport"):
        transformer.fit(df)


def test_transformer_supports_sklearn_clone() -> None:
    """TelcoFeatureEngineer can be cloned cleanly via sklearn.base.clone."""
    original = TelcoFeatureEngineer(high_monthly_charges_quantile=0.8)
    df = _make_feature_df([{"MonthlyCharges": 30.0}, {"MonthlyCharges": 90.0}])
    original.fit(df)

    cloned = clone(original)
    assert isinstance(cloned, TelcoFeatureEngineer)
    assert cloned.high_monthly_charges_quantile == 0.8
    assert not hasattr(cloned, "monthly_charge_threshold_")

    with pytest.raises(NotFittedError):
        cloned.transform(df)
