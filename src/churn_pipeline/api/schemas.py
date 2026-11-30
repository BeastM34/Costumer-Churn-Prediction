"""Pydantic v2 request and response schemas for the Telco Churn Prediction API."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PREDICTOR_COLUMNS: tuple[str, ...] = (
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
)


def _validate_strict_int(value: object, field_name: str) -> int:
    """Ensure a value is a genuine integer (rejecting booleans, floats, and strings)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer without string or boolean coercion.")
    return value


def _validate_strict_finite_float(value: object, field_name: str) -> float:
    """Ensure a value is a finite int or float (rejecting booleans, strings, NaN, and Inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number without string or boolean coercion.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be a finite number (NaN and Infinity are not allowed).")
    return numeric


class CustomerChurnRequest(BaseModel):
    """Validated customer subscription attributes matching the 19 raw model predictors.

    Extra/unknown fields are explicitly forbidden (`extra='forbid'`) so misspelled
    predictor names are rejected with HTTP 422 rather than silently ignored.
    """

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 3,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 89.5,
                "TotalCharges": 268.5,
            }
        },
    )

    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1] = Field(
        ...,
        description="Binary senior citizen indicator (0 = No, 1 = Yes).",
    )
    Partner: Literal["No", "Yes"]
    Dependents: Literal["No", "Yes"]
    tenure: int = Field(
        ...,
        ge=0,
        le=72,
        description="Months the customer has stayed with the company (observed dataset domain: 0–72).",
    )
    PhoneService: Literal["No", "Yes"]
    MultipleLines: Literal["No", "No phone service", "Yes"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["No", "No internet service", "Yes"]
    OnlineBackup: Literal["No", "No internet service", "Yes"]
    DeviceProtection: Literal["No", "No internet service", "Yes"]
    TechSupport: Literal["No", "No internet service", "Yes"]
    StreamingTV: Literal["No", "No internet service", "Yes"]
    StreamingMovies: Literal["No", "No internet service", "Yes"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["No", "Yes"]
    PaymentMethod: Literal[
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ]
    MonthlyCharges: float = Field(
        ...,
        ge=0.0,
        description="Current monthly charge amount (non-negative finite number).",
    )
    TotalCharges: float | None = Field(
        default=None,
        ge=0.0,
        description=(
            "Cumulative charges billed to date. May be null/omitted for zero-tenure customers "
            "(matching blank TotalCharges in the Telco dataset) or a non-negative finite number."
        ),
    )

    @field_validator("SeniorCitizen", mode="before")
    @classmethod
    def check_senior_citizen(cls, value: object) -> int:
        """Accept only strict integer 0 or 1."""
        parsed = _validate_strict_int(value, "SeniorCitizen")
        if parsed not in (0, 1):
            raise ValueError("SeniorCitizen must be 0 or 1.")
        return parsed

    @field_validator("tenure", mode="before")
    @classmethod
    def check_tenure_type(cls, value: object) -> int:
        """Reject non-integer types for tenure before range checking."""
        return _validate_strict_int(value, "tenure")

    @field_validator("MonthlyCharges", mode="before")
    @classmethod
    def check_monthly_charges(cls, value: object) -> float:
        """Reject non-numeric or non-finite values for MonthlyCharges."""
        return _validate_strict_finite_float(value, "MonthlyCharges")

    @field_validator("TotalCharges", mode="before")
    @classmethod
    def check_total_charges(cls, value: object) -> float | None:
        """Allow None (validated against tenure) or a strict non-negative finite number."""
        if value is None:
            return None
        return _validate_strict_finite_float(value, "TotalCharges")

    @model_validator(mode="after")
    def validate_total_charges_for_tenure(self) -> "CustomerChurnRequest":
        """Allow missing TotalCharges only for zero-tenure customers, matching dataset semantics."""
        if self.tenure > 0 and self.TotalCharges is None:
            raise ValueError(
                "TotalCharges is required when tenure > 0; null/omitted TotalCharges is only valid when tenure == 0."
            )
        return self


class RootInfoResponse(BaseModel):
    """Service overview returned by GET /."""

    api_name: str
    api_version: str
    description: str
    model_loaded: bool
    model_name: str | None = None
    decision_threshold: float | None = None


class HealthResponse(BaseModel):
    """Readiness status returned by GET /health."""

    status: Literal["healthy", "unhealthy"]
    model_loaded: bool
    model_name: str | None = None
    decision_threshold: float | None = None
    trained_at_utc: str | None = None
    detail: str | None = None


class PredictionResponse(BaseModel):
    """Structured prediction payload returned by POST /predict."""

    churn_probability: float = Field(..., ge=0.0, le=1.0)
    churn_prediction: Literal[0, 1]
    churn_label: Literal["No", "Yes"]
    decision_threshold: float = Field(..., gt=0.0, lt=1.0)
    model_name: str


class ErrorResponse(BaseModel):
    """Safe error payload for service-level errors."""

    detail: str
