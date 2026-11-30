"""HTTP API client, payload builder, and report-loading helpers for the Streamlit dashboard.

This module communicates strictly with the FastAPI prediction service via HTTP and reads
only pre-generated evaluation reports. It never loads `churn_pipeline.joblib` or runs
scikit-learn inference locally.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
PROJECT_ROOT = Path(__file__).resolve().parents[1]

GENDER_OPTIONS: tuple[str, ...] = ("Female", "Male")
YES_NO_OPTIONS: tuple[str, ...] = ("No", "Yes")
MULTIPLE_LINES_OPTIONS: tuple[str, ...] = ("No", "No phone service", "Yes")
INTERNET_SERVICE_OPTIONS: tuple[str, ...] = ("DSL", "Fiber optic", "No")
INTERNET_ADDON_OPTIONS: tuple[str, ...] = ("No", "No internet service", "Yes")
CONTRACT_OPTIONS: tuple[str, ...] = ("Month-to-month", "One year", "Two year")
PAYMENT_METHOD_OPTIONS: tuple[str, ...] = (
    "Bank transfer (automatic)",
    "Credit card (automatic)",
    "Electronic check",
    "Mailed check",
)

EXPECTED_PREDICTOR_FIELDS: tuple[str, ...] = (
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


@dataclass(frozen=True)
class ApiHealthStatus:
    """Result of querying GET /health on the FastAPI service."""

    is_reachable: bool
    is_ready: bool
    status_code: int | None
    status: str
    model_name: str | None = None
    decision_threshold: float | None = None
    trained_at_utc: str | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class ApiPredictionResult:
    """Result of calling POST /predict on the FastAPI service."""

    success: bool
    status_code: int | None
    churn_probability: float | None = None
    churn_prediction: int | None = None
    churn_label: str | None = None
    decision_threshold: float | None = None
    model_name: str | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class PerformanceReportBundle:
    """Pre-computed model evaluation reports loaded from artifacts/."""

    final_test_metrics: dict[str, Any] | None
    model_comparison_df: pd.DataFrame | None
    model_metadata: dict[str, Any] | None
    warnings: list[str]


def resolve_api_base_url(
    configured_url: str | None = None,
    env_var: str = "CHURN_API_BASE_URL",
) -> str:
    """Resolve and validate the FastAPI base URL without trailing slashes."""
    candidate = configured_url if configured_url and configured_url.strip() else os.getenv(env_var)
    resolved = (candidate or DEFAULT_API_BASE_URL).strip().rstrip("/")
    if not (resolved.startswith("http://") or resolved.startswith("https://")):
        raise ValueError("API base URL must start with 'http://' or 'https://'.")
    return resolved


def build_customer_payload(
    *,
    gender: str,
    senior_citizen: int,
    partner: str,
    dependents: str,
    tenure: int,
    phone_service: str,
    multiple_lines: str,
    internet_service: str,
    online_security: str,
    online_backup: str,
    device_protection: str,
    tech_support: str,
    streaming_tv: str,
    streaming_movies: str,
    contract: str,
    paperless_billing: str,
    payment_method: str,
    monthly_charges: float,
    total_charges: float | None,
    omit_total_charges_for_zero_tenure: bool = False,
) -> dict[str, Any]:
    """Construct the exact 19-field JSON request payload expected by POST /predict."""
    int_tenure = int(tenure)
    resolved_total_charges: float | None
    if int_tenure == 0 and (omit_total_charges_for_zero_tenure or total_charges is None):
        resolved_total_charges = None
    elif total_charges is None:
        resolved_total_charges = None
    else:
        resolved_total_charges = round(float(total_charges), 2)

    return {
        "gender": gender,
        "SeniorCitizen": int(senior_citizen),
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int_tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": round(float(monthly_charges), 2),
        "TotalCharges": resolved_total_charges,
    }


def _extract_error_detail(response: httpx.Response) -> str:
    """Extract a concise, safe error message from an API error response."""
    try:
        data = response.json()
    except ValueError:
        return f"API returned HTTP {response.status_code}."

    if isinstance(data, dict):
        detail = data.get("detail")
        if isinstance(detail, str) and detail.strip():
            return detail.strip()
        if isinstance(detail, list) and detail:
            messages: list[str] = []
            for item in detail[:3]:
                if isinstance(item, dict):
                    loc = ".".join(str(part) for part in item.get("loc", []) if part != "body")
                    msg = str(item.get("msg", "Invalid value"))
                    messages.append(f"{loc}: {msg}" if loc else msg)
            if messages:
                return "; ".join(messages)
    return f"API returned HTTP {response.status_code}."


def check_api_health(
    base_url: str,
    timeout_seconds: float = 3.0,
    client: httpx.Client | None = None,
) -> ApiHealthStatus:
    """Query GET /health and return a structured readiness status without raising."""
    try:
        normalized_url = resolve_api_base_url(base_url)
    except ValueError as exc:
        return ApiHealthStatus(
            is_reachable=False,
            is_ready=False,
            status_code=None,
            status="invalid_url",
            error_message=str(exc),
        )

    url = f"{normalized_url}/health"
    try:
        if client is not None:
            response = client.get(url, timeout=timeout_seconds)
        else:
            with httpx.Client(timeout=timeout_seconds) as temp_client:
                response = temp_client.get(url)
    except httpx.TimeoutException:
        return ApiHealthStatus(
            is_reachable=False,
            is_ready=False,
            status_code=None,
            status="timeout",
            error_message="Health check timed out while contacting the FastAPI service.",
        )
    except httpx.RequestError:
        return ApiHealthStatus(
            is_reachable=False,
            is_ready=False,
            status_code=None,
            status="unreachable",
            error_message="FastAPI prediction server is unreachable. Start FastAPI and refresh.",
        )

    try:
        payload = response.json()
    except ValueError:
        return ApiHealthStatus(
            is_reachable=True,
            is_ready=False,
            status_code=response.status_code,
            status="invalid_response",
            error_message=f"Unexpected non-JSON response from /health (HTTP {response.status_code}).",
        )

    if not isinstance(payload, dict):
        return ApiHealthStatus(
            is_reachable=True,
            is_ready=False,
            status_code=response.status_code,
            status="invalid_response",
            error_message="Health endpoint returned an unexpected JSON structure.",
        )

    if response.status_code == 200 and payload.get("status") == "healthy" and payload.get("model_loaded") is True:
        return ApiHealthStatus(
            is_reachable=True,
            is_ready=True,
            status_code=200,
            status="healthy",
            model_name=payload.get("model_name"),
            decision_threshold=payload.get("decision_threshold"),
            trained_at_utc=payload.get("trained_at_utc"),
            error_message=None,
        )

    detail = payload.get("detail") or f"API model is not ready (HTTP {response.status_code})."
    return ApiHealthStatus(
        is_reachable=True,
        is_ready=False,
        status_code=response.status_code,
        status=str(payload.get("status", "unhealthy")),
        model_name=payload.get("model_name"),
        decision_threshold=payload.get("decision_threshold"),
        trained_at_utc=payload.get("trained_at_utc"),
        error_message=str(detail),
    )


def request_prediction(
    base_url: str,
    payload: dict[str, Any],
    timeout_seconds: float = 5.0,
    client: httpx.Client | None = None,
) -> ApiPredictionResult:
    """Submit a customer payload to POST /predict and parse the prediction or error safely."""
    try:
        normalized_url = resolve_api_base_url(base_url)
    except ValueError as exc:
        return ApiPredictionResult(
            success=False,
            status_code=None,
            error_message=str(exc),
        )

    url = f"{normalized_url}/predict"
    try:
        if client is not None:
            response = client.post(url, json=payload, timeout=timeout_seconds)
        else:
            with httpx.Client(timeout=timeout_seconds) as temp_client:
                response = temp_client.post(url, json=payload)
    except httpx.TimeoutException:
        return ApiPredictionResult(
            success=False,
            status_code=None,
            error_message="Prediction request timed out while waiting for FastAPI.",
        )
    except httpx.RequestError:
        return ApiPredictionResult(
            success=False,
            status_code=None,
            error_message="Cannot reach the FastAPI server. Ensure FastAPI is running and try again.",
        )

    if response.status_code == 422:
        detail = _extract_error_detail(response)
        return ApiPredictionResult(
            success=False,
            status_code=422,
            error_message=f"Input validation failed: {detail}",
        )

    if response.status_code == 503:
        detail = _extract_error_detail(response)
        return ApiPredictionResult(
            success=False,
            status_code=503,
            error_message=f"Model unavailable (HTTP 503): {detail}",
        )

    if response.status_code != 200:
        detail = _extract_error_detail(response)
        return ApiPredictionResult(
            success=False,
            status_code=response.status_code,
            error_message=f"Prediction failed (HTTP {response.status_code}): {detail}",
        )

    try:
        data = response.json()
    except ValueError:
        return ApiPredictionResult(
            success=False,
            status_code=response.status_code,
            error_message="Received an invalid non-JSON response from /predict.",
        )

    required_keys = {"churn_probability", "churn_prediction", "decision_threshold", "model_name"}
    if not isinstance(data, dict) or not required_keys.issubset(data.keys()):
        return ApiPredictionResult(
            success=False,
            status_code=response.status_code,
            error_message="Prediction API response is missing required fields.",
        )

    try:
        prob = float(data["churn_probability"])
        pred = int(data["churn_prediction"])
        threshold = float(data["decision_threshold"])
        model_name = str(data["model_name"])
    except (TypeError, ValueError):
        return ApiPredictionResult(
            success=False,
            status_code=response.status_code,
            error_message="Prediction API returned malformed field types.",
        )

    if not (0.0 <= prob <= 1.0) or pred not in (0, 1) or not (0.0 < threshold < 1.0):
        return ApiPredictionResult(
            success=False,
            status_code=response.status_code,
            error_message="Prediction API returned out-of-range probability, class, or threshold values.",
        )

    label = str(data.get("churn_label") or ("Yes" if pred == 1 else "No"))
    return ApiPredictionResult(
        success=True,
        status_code=200,
        churn_probability=prob,
        churn_prediction=pred,
        churn_label=label,
        decision_threshold=threshold,
        model_name=model_name,
        error_message=None,
    )


def describe_threshold_decision(
    churn_probability: float,
    decision_threshold: float,
    churn_prediction: int,
) -> str:
    """Return a clear plain-language explanation comparing probability to the API threshold."""
    prob_pct = churn_probability * 100.0
    thresh_pct = decision_threshold * 100.0
    predicted_text = "Yes (Churn)" if churn_prediction == 1 else "No (Retain)"
    comparator = "meets or exceeds" if churn_probability >= decision_threshold else "is below"
    return (
        f"The estimated churn probability ({prob_pct:.2f}%) {comparator} the model's decision "
        f"threshold ({thresh_pct:.1f}%), resulting in a binary prediction of **{predicted_text}**."
    )


def load_performance_reports(project_root: Path | None = None) -> PerformanceReportBundle:
    """Load pre-computed evaluation reports and model metadata from artifacts/ (read-only)."""
    root = (project_root or PROJECT_ROOT).resolve()
    test_metrics_path = root / "artifacts" / "reports" / "final_test_metrics.json"
    comparison_path = root / "artifacts" / "reports" / "model_comparison.csv"
    metadata_path = root / "artifacts" / "model_metadata.json"

    warnings: list[str] = []
    final_test_metrics: dict[str, Any] | None = None
    model_comparison_df: pd.DataFrame | None = None
    model_metadata: dict[str, Any] | None = None

    if test_metrics_path.exists():
        try:
            final_test_metrics = json.loads(test_metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            warnings.append("Could not parse final_test_metrics.json.")
    else:
        warnings.append("Holdout test metrics file (final_test_metrics.json) was not found.")

    if comparison_path.exists():
        try:
            model_comparison_df = pd.read_csv(comparison_path)
        except (OSError, ValueError):
            warnings.append("Could not parse model_comparison.csv.")
    else:
        warnings.append("Model comparison table (model_comparison.csv) was not found.")

    if metadata_path.exists():
        try:
            model_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            warnings.append("Could not parse model_metadata.json.")
    else:
        warnings.append("Model metadata file (model_metadata.json) was not found.")

    return PerformanceReportBundle(
        final_test_metrics=final_test_metrics,
        model_comparison_df=model_comparison_df,
        model_metadata=model_metadata,
        warnings=warnings,
    )
