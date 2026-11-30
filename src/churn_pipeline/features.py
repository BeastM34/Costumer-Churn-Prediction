"""Leakage-free scikit-learn feature engineering transformer for Telco Churn."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

SERVICE_COLUMNS: tuple[str, ...] = (
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)

REQUIRED_FEATURE_INPUT_COLUMNS: tuple[str, ...] = (
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    *SERVICE_COLUMNS,
)

RAW_NUMERIC_FEATURES: tuple[str, ...] = (
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
)

RAW_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "gender",
    "Partner",
    "Dependents",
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
)

ENGINEERED_NUMERIC_FEATURES: tuple[str, ...] = (
    "avg_monthly_spend",
    "total_services",
    "is_month_to_month",
    "is_high_monthly_charges",
    "charge_to_avg_ratio",
)

ENGINEERED_CATEGORICAL_FEATURES: tuple[str, ...] = ("tenure_group",)

NUMERIC_FEATURES: tuple[str, ...] = RAW_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES
CATEGORICAL_FEATURES: tuple[str, ...] = RAW_CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL_FEATURES


class TelcoFeatureEngineer(BaseEstimator, TransformerMixin):
    """Engineer domain-specific Telco churn features without data leakage.

    Engineered features:
    - `tenure_group` (categorical): Bucketed tenure (`0-12m`, `13-24m`, `25-48m`, `49-60m`, `61+m`).
    - `avg_monthly_spend` (numerical): `TotalCharges / tenure` with `MonthlyCharges` fallback when `tenure == 0`.
    - `total_services` (numerical): Count of exact normalized `'Yes'` values across 8 service columns.
    - `is_month_to_month` (numerical): Binary indicator (`1` if `Contract == 'Month-to-month'`, else `0`).
    - `is_high_monthly_charges` (numerical): Binary indicator (`1` if `MonthlyCharges > learned_threshold_`).
    - `charge_to_avg_ratio` (numerical): `MonthlyCharges / max(avg_monthly_spend, 1.0)`.

    The quantile threshold for `is_high_monthly_charges` is learned exclusively during `fit()`
    and reused unchanged during `transform()`. Identifier and target columns are excluded from output.
    """

    def __init__(
        self,
        high_monthly_charges_quantile: float = 0.75,
        tenure_bins: tuple[int, ...] = (0, 12, 24, 48, 60, 1000),
        tenure_labels: tuple[str, ...] = ("0-12m", "13-24m", "25-48m", "49-60m", "61+m"),
        id_column: str = "customerID",
        target_column: str = "Churn",
    ) -> None:
        self.high_monthly_charges_quantile = high_monthly_charges_quantile
        self.tenure_bins = tenure_bins
        self.tenure_labels = tenure_labels
        self.id_column = id_column
        self.target_column = target_column

    def _validate_parameters(self) -> None:
        """Validate configuration parameters prior to fitting or transforming."""
        if not 0.0 < float(self.high_monthly_charges_quantile) < 1.0:
            raise ValueError("high_monthly_charges_quantile must lie strictly between 0 and 1.")

        bins = list(self.tenure_bins)
        labels = list(self.tenure_labels)
        if len(bins) < 2 or any(b1 >= b2 for b1, b2 in zip(bins, bins[1:])):
            raise ValueError("tenure_bins must contain at least 2 strictly increasing integers.")
        if len(labels) != len(bins) - 1:
            raise ValueError("tenure_labels must have length equal to len(tenure_bins) - 1.")

    @staticmethod
    def _validate_input_dataframe(X: pd.DataFrame) -> None:
        """Ensure input is a pandas DataFrame containing all required columns."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("TelcoFeatureEngineer expects a pandas DataFrame as input.")

        missing = [col for col in REQUIRED_FEATURE_INPUT_COLUMNS if col not in X.columns]
        if missing:
            raise ValueError(
                f"Input DataFrame is missing required columns for feature engineering: {', '.join(missing)}"
            )

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> "TelcoFeatureEngineer":
        """Learn the high MonthlyCharges quantile threshold strictly from training data.

        Args:
            X: Training feature DataFrame.
            y: Optional target values (unused; accepted for scikit-learn Pipeline compatibility).

        Returns:
            Fitted `TelcoFeatureEngineer` instance.
        """
        self._validate_parameters()
        self._validate_input_dataframe(X)

        if X.empty:
            raise ValueError("Cannot fit TelcoFeatureEngineer on an empty DataFrame.")

        monthly_charges = pd.to_numeric(X["MonthlyCharges"], errors="coerce").dropna()
        if monthly_charges.empty:
            raise ValueError(
                "Cannot learn high_monthly_charges threshold: no valid numeric MonthlyCharges found."
            )

        self.monthly_charge_threshold_: float = float(
            monthly_charges.quantile(self.high_monthly_charges_quantile)
        )
        excluded = {self.id_column, self.target_column}
        self.feature_names_in_ = np.asarray(
            [col for col in X.columns if col not in excluded], dtype=object
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply deterministic feature transformations using fitted thresholds.

        Args:
            X: Input DataFrame to transform.

        Returns:
            New DataFrame containing permitted original predictor columns plus the six
            engineered features, preserving row count and original index.
        """
        check_is_fitted(self, attributes=["monthly_charge_threshold_"])
        self._validate_parameters()
        self._validate_input_dataframe(X)

        excluded = {self.id_column, self.target_column}
        permitted_columns = [col for col in X.columns if col not in excluded]
        out = X.loc[:, permitted_columns].copy()

        tenure = pd.to_numeric(X["tenure"], errors="coerce")
        monthly_charges = pd.to_numeric(X["MonthlyCharges"], errors="coerce")
        total_charges = pd.to_numeric(X["TotalCharges"], errors="coerce")

        # Feature 1: tenure_group (categorical bucketed tenure).
        bins = list(self.tenure_bins)
        # Ensure values above the finite upper config bound (e.g. > 1000) fall into the top bucket.
        effective_bins = [bins[0], *bins[1:-1], float("inf")]
        tenure_for_cut = tenure.where(tenure >= bins[0], np.nan)
        tenure_group = pd.cut(
            tenure_for_cut,
            bins=effective_bins,
            labels=list(self.tenure_labels),
            include_lowest=True,
            right=True,
        )
        out["tenure_group"] = tenure_group.astype("object")

        # Feature 2: avg_monthly_spend (TotalCharges / tenure, fallback to MonthlyCharges when tenure == 0).
        positive_tenure = tenure > 0
        safe_tenure = tenure.where(positive_tenure, 1.0)
        computed_avg = total_charges / safe_tenure
        avg_monthly_spend = pd.Series(
            np.where(
                tenure.isna(),
                np.nan,
                np.where(positive_tenure, computed_avg, monthly_charges),
            ),
            index=X.index,
            dtype="float64",
        )
        out["avg_monthly_spend"] = avg_monthly_spend

        # Feature 3: total_services (count exact normalized 'Yes' across the 8 service columns).
        service_flags = pd.DataFrame(index=X.index)
        for col in SERVICE_COLUMNS:
            service_flags[col] = X[col].map(
                lambda val: 1 if isinstance(val, str) and val.strip().lower() == "yes" else 0
            )
        out["total_services"] = service_flags.sum(axis=1).astype("int64")

        # Feature 4: is_month_to_month binary indicator.
        out["is_month_to_month"] = (
            X["Contract"]
            .map(lambda val: 1 if isinstance(val, str) and val.strip() == "Month-to-month" else 0)
            .astype("int64")
        )

        # Feature 5: is_high_monthly_charges using threshold learned strictly during fit().
        is_high = np.where(
            monthly_charges.isna(),
            np.nan,
            (monthly_charges > self.monthly_charge_threshold_).astype("float64"),
        )
        if not np.isnan(is_high).any():
            out["is_high_monthly_charges"] = pd.Series(is_high, index=X.index).astype("int64")
        else:
            out["is_high_monthly_charges"] = pd.Series(is_high, index=X.index, dtype="float64")

        # Feature 6: charge_to_avg_ratio = MonthlyCharges / max(avg_monthly_spend, 1.0).
        safe_avg_spend = np.maximum(avg_monthly_spend, 1.0)
        charge_to_avg_ratio = pd.Series(
            np.where(
                monthly_charges.isna() | avg_monthly_spend.isna(),
                np.nan,
                monthly_charges / safe_avg_spend,
            ),
            index=X.index,
            dtype="float64",
        )
        out["charge_to_avg_ratio"] = charge_to_avg_ratio

        return out
