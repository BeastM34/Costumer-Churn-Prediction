"""Unit tests for the Streamlit dashboard HTTP client, payload builder, and report loader."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from app.client import (
    DEFAULT_API_BASE_URL,
    EXPECTED_PREDICTOR_FIELDS,
    build_customer_payload,
    check_api_health,
    describe_threshold_decision,
    load_performance_reports,
    request_prediction,
    resolve_api_base_url,
)
from churn_pipeline.api.schemas import CustomerChurnRequest


def _sample_payload(**overrides: object) -> dict[str, object]:
    """Create a complete 19-field customer payload via build_customer_payload."""
    defaults: dict[str, object] = {
        "gender": "Female",
        "senior_citizen": 0,
        "partner": "No",
        "dependents": "No",
        "tenure": 3,
        "phone_service": "Yes",
        "multiple_lines": "No",
        "internet_service": "Fiber optic",
        "online_security": "No",
        "online_backup": "No",
        "device_protection": "No",
        "tech_support": "No",
        "streaming_tv": "Yes",
        "streaming_movies": "Yes",
        "contract": "Month-to-month",
        "paperless_billing": "Yes",
        "payment_method": "Electronic check",
        "monthly_charges": 89.5,
        "total_charges": 268.5,
        "omit_total_charges_for_zero_tenure": False,
    }
    defaults.update(overrides)
    return build_customer_payload(**defaults)  # type: ignore[arg-type]


def test_resolve_api_base_url_priority_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """API URL resolves from explicit value, env var, or default and rejects invalid schemes."""
    monkeypatch.delenv("CHURN_API_BASE_URL", raising=False)
    assert resolve_api_base_url() == DEFAULT_API_BASE_URL

    monkeypatch.setenv("CHURN_API_BASE_URL", "http://127.0.0.1:9000/")
    assert resolve_api_base_url() == "http://127.0.0.1:9000"
    assert resolve_api_base_url("https://api.example.com/") == "https://api.example.com"

    with pytest.raises(ValueError, match="http://"):
        resolve_api_base_url("ftp://localhost:8000")


def test_check_api_health_success() -> None:
    """GET /health returning 200 healthy maps to is_ready=True with model metadata."""
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={
                "status": "healthy",
                "model_loaded": True,
                "model_name": "gradient_boosting",
                "decision_threshold": 0.33,
                "trained_at_utc": "2026-11-30T14:32:18+00:00",
            },
        )
    )
    with httpx.Client(transport=transport) as client:
        status = check_api_health(DEFAULT_API_BASE_URL, client=client)

    assert status.is_reachable is True
    assert status.is_ready is True
    assert status.status_code == 200
    assert status.model_name == "gradient_boosting"
    assert status.decision_threshold == pytest.approx(0.33)


def test_check_api_health_failures() -> None:
    """Unhealthy 503, timeouts, and connection errors report is_ready=False gracefully."""
    transport_503 = httpx.MockTransport(
        lambda request: httpx.Response(
            503,
            json={"status": "unhealthy", "model_loaded": False, "detail": "Model unavailable."},
        )
    )
    with httpx.Client(transport=transport_503) as client:
        s503 = check_api_health(DEFAULT_API_BASE_URL, client=client)
    assert s503.is_reachable is True
    assert s503.is_ready is False
    assert s503.status_code == 503
    assert "Model unavailable" in (s503.error_message or "")

    def _raise_connect(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    with httpx.Client(transport=httpx.MockTransport(_raise_connect)) as client:
        s_conn = check_api_health(DEFAULT_API_BASE_URL, client=client)
    assert s_conn.is_reachable is False
    assert s_conn.is_ready is False
    assert s_conn.status == "unreachable"

    def _raise_timeout(_: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out")

    with httpx.Client(transport=httpx.MockTransport(_raise_timeout)) as client:
        s_time = check_api_health(DEFAULT_API_BASE_URL, client=client)
    assert s_time.is_reachable is False
    assert s_time.is_ready is False
    assert s_time.status == "timeout"


def test_request_prediction_success() -> None:
    """Successful POST /predict returns parsed probability, binary class, and threshold."""
    payload = _sample_payload()
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={
                "churn_probability": 0.779368,
                "churn_prediction": 1,
                "churn_label": "Yes",
                "decision_threshold": 0.33,
                "model_name": "gradient_boosting",
            },
        )
    )
    with httpx.Client(transport=transport) as client:
        result = request_prediction(DEFAULT_API_BASE_URL, payload=payload, client=client)

    assert result.success is True
    assert result.status_code == 200
    assert result.churn_probability == pytest.approx(0.779368)
    assert result.churn_prediction == 1
    assert result.churn_label == "Yes"
    assert result.decision_threshold == pytest.approx(0.33)
    assert result.model_name == "gradient_boosting"


def test_request_prediction_validation_and_unavailable_errors() -> None:
    """422 validation errors, 503 unavailability, and connection failures return clean messages."""
    payload = _sample_payload()

    transport_422 = httpx.MockTransport(
        lambda request: httpx.Response(
            422,
            json={
                "detail": [
                    {"loc": ["body", "tenure"], "msg": "Input should be <= 72", "type": "less_than_equal"}
                ]
            },
        )
    )
    with httpx.Client(transport=transport_422) as client:
        res_422 = request_prediction(DEFAULT_API_BASE_URL, payload=payload, client=client)
    assert res_422.success is False
    assert res_422.status_code == 422
    assert "tenure" in (res_422.error_message or "")

    transport_503 = httpx.MockTransport(
        lambda request: httpx.Response(503, json={"detail": "Model service not ready."})
    )
    with httpx.Client(transport=transport_503) as client:
        res_503 = request_prediction(DEFAULT_API_BASE_URL, payload=payload, client=client)
    assert res_503.success is False
    assert res_503.status_code == 503

    def _raise_connect(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    with httpx.Client(transport=httpx.MockTransport(_raise_connect)) as client:
        res_conn = request_prediction(DEFAULT_API_BASE_URL, payload=payload, client=client)
    assert res_conn.success is False
    assert res_conn.status_code is None
    assert "FastAPI" in (res_conn.error_message or "")


def test_build_customer_payload_19_fields_and_zero_tenure_total_charges() -> None:
    """Payload matches all 19 Pydantic API schema fields and handles zero-tenure TotalCharges."""
    payload = _sample_payload()
    assert tuple(payload.keys()) == EXPECTED_PREDICTOR_FIELDS
    assert "customerID" not in payload
    assert "Churn" not in payload
    CustomerChurnRequest.model_validate(payload)

    zero_null_payload = _sample_payload(
        tenure=0,
        total_charges=0.0,
        omit_total_charges_for_zero_tenure=True,
    )
    assert zero_null_payload["TotalCharges"] is None
    CustomerChurnRequest.model_validate(zero_null_payload)

    zero_num_payload = _sample_payload(
        tenure=0,
        total_charges=0.0,
        omit_total_charges_for_zero_tenure=False,
    )
    assert zero_num_payload["TotalCharges"] == 0.0
    CustomerChurnRequest.model_validate(zero_num_payload)


def test_describe_threshold_decision_interpretation() -> None:
    """Threshold explanation clearly distinguishes probability from binary threshold rule."""
    text_yes = describe_threshold_decision(0.779368, 0.33, 1)
    assert "77.94%" in text_yes
    assert "33.0%" in text_yes
    assert "Yes (Churn)" in text_yes

    text_no = describe_threshold_decision(0.20, 0.33, 0)
    assert "20.00%" in text_no
    assert "is below" in text_no
    assert "No (Retain)" in text_no


def test_load_performance_reports_real_and_missing_files(tmp_path: Path) -> None:
    """Loads existing saved reports cleanly and degrades gracefully when files are missing."""
    bundle = load_performance_reports()
    assert bundle.warnings == []
    assert bundle.final_test_metrics is not None
    assert bundle.model_comparison_df is not None
    assert bundle.model_metadata is not None
    assert bundle.final_test_metrics["model_name"] == bundle.model_metadata["model_name"]

    missing_bundle = load_performance_reports(project_root=tmp_path)
    assert missing_bundle.final_test_metrics is None
    assert missing_bundle.model_comparison_df is None
    assert missing_bundle.model_metadata is None
    assert len(missing_bundle.warnings) == 3


def test_dashboard_does_not_import_sklearn_or_joblib() -> None:
    """Architecture boundary: dashboard code must never import joblib or scikit-learn."""
    import ast

    root = Path(__file__).resolve().parents[1]
    forbidden_roots = {"joblib", "sklearn"}
    for filename in ("client.py", "dashboard.py"):
        source = (root / "app" / filename).read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_roots
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_roots
                assert not node.module.startswith("churn_pipeline")
