"""Integration and validation tests for the FastAPI churn prediction service."""

from __future__ import annotations

import io
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from churn_pipeline.api import service as service_module
from churn_pipeline.api.main import create_app
from churn_pipeline.config import load_config


def _valid_payload(**overrides: object) -> dict[str, Any]:
    """Return a valid customer payload matching the 19 Telco predictor attributes."""
    payload: dict[str, Any] = {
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
    payload.update(overrides)
    return payload


@pytest.fixture()
def copied_artifacts(tmp_path: Path) -> tuple[Path, Path]:
    """Copy the saved model pipeline and metadata into a temporary directory."""
    cfg = load_config()
    if not cfg.paths.model_path.exists() or not cfg.paths.metadata_path.exists():
        pytest.skip("Saved model artifacts not found for API integration test.")

    model_copy = tmp_path / "churn_pipeline.joblib"
    meta_copy = tmp_path / "model_metadata.json"
    shutil.copy2(cfg.paths.model_path, model_copy)
    shutil.copy2(cfg.paths.metadata_path, meta_copy)
    return model_copy, meta_copy


def test_root_and_health_endpoints_with_loaded_model(copied_artifacts: tuple[Path, Path]) -> None:
    """GET / and GET /health report accurate readiness and metadata without exposing paths."""
    model_copy, meta_copy = copied_artifacts
    meta = json.loads(meta_copy.read_text(encoding="utf-8"))
    app = create_app(model_path=model_copy, metadata_path=meta_copy)

    with TestClient(app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        root_data = root_resp.json()
        assert root_data["model_loaded"] is True
        assert root_data["model_name"] == meta["model_name"]
        assert root_data["decision_threshold"] == pytest.approx(meta["decision_threshold"])
        assert "D:" not in json.dumps(root_data)

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "healthy"
        assert health_data["model_loaded"] is True
        assert health_data["model_name"] == meta["model_name"]
        assert health_data["decision_threshold"] == pytest.approx(meta["decision_threshold"])


def test_missing_model_artifact_returns_503_safely(tmp_path: Path) -> None:
    """Missing model artifact marks service unhealthy (503) and blocks /predict (503)."""
    missing_model = tmp_path / "missing.joblib"
    missing_meta = tmp_path / "missing.json"
    app = create_app(model_path=missing_model, metadata_path=missing_meta)

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 503
        health_data = health_resp.json()
        assert health_data["status"] == "unhealthy"
        assert health_data["model_loaded"] is False
        assert str(tmp_path) not in json.dumps(health_data)

        pred_resp = client.post("/predict", json=_valid_payload())
        assert pred_resp.status_code == 503
        assert str(tmp_path) not in pred_resp.text


@pytest.mark.parametrize(
    "meta_content",
    [
        "{not valid json",
        json.dumps({"model_name": "gradient_boosting"}),  # missing threshold
        json.dumps({"model_name": "gradient_boosting", "decision_threshold": 1.25}),
        json.dumps({"model_name": "gradient_boosting", "decision_threshold": 0.0}),
        json.dumps({"model_name": "", "decision_threshold": 0.33}),
    ],
)
def test_malformed_or_invalid_metadata_returns_503(
    copied_artifacts: tuple[Path, Path], meta_content: str
) -> None:
    """Malformed or invalid metadata fails readiness validation with HTTP 503."""
    model_copy, meta_copy = copied_artifacts
    meta_copy.write_text(meta_content, encoding="utf-8")
    app = create_app(model_path=model_copy, metadata_path=meta_copy)

    with TestClient(app) as client:
        assert client.get("/health").status_code == 503
        assert client.post("/predict", json=_valid_payload()).status_code == 503


def test_model_loaded_once_at_startup_not_per_request(
    monkeypatch: pytest.MonkeyPatch, copied_artifacts: tuple[Path, Path]
) -> None:
    """Artifacts are loaded exactly once during lifespan startup across multiple predictions."""
    model_copy, meta_copy = copied_artifacts
    real_loader = service_module.load_model_artifacts
    call_count = 0

    def _counting_loader(*args: Any, **kwargs: Any) -> Any:
        nonlocal call_count
        call_count += 1
        return real_loader(*args, **kwargs)

    monkeypatch.setattr(service_module, "load_model_artifacts", _counting_loader)
    app = create_app(model_path=model_copy, metadata_path=meta_copy)

    with TestClient(app) as client:
        for _ in range(3):
            resp = client.post("/predict", json=_valid_payload())
            assert resp.status_code == 200

    assert call_count == 1


def test_predict_valid_payload_and_threshold_rule(copied_artifacts: tuple[Path, Path]) -> None:
    """POST /predict returns valid probability, binary label, and uses metadata threshold."""
    model_copy, meta_copy = copied_artifacts
    meta = json.loads(meta_copy.read_text(encoding="utf-8"))
    app = create_app(model_path=model_copy, metadata_path=meta_copy)

    with TestClient(app) as client:
        resp = client.post("/predict", json=_valid_payload())
        assert resp.status_code == 200
        body = resp.json()

        assert 0.0 <= body["churn_probability"] <= 1.0
        assert body["churn_prediction"] in (0, 1)
        assert body["decision_threshold"] == pytest.approx(meta["decision_threshold"])
        assert body["model_name"] == meta["model_name"]

        expected_pred = 1 if body["churn_probability"] >= body["decision_threshold"] else 0
        assert body["churn_prediction"] == expected_pred
        assert body["churn_label"] == ("Yes" if expected_pred == 1 else "No")


def test_predict_reads_threshold_dynamically_from_metadata(
    copied_artifacts: tuple[Path, Path],
) -> None:
    """Changing metadata threshold changes binary prediction without modifying API code."""
    model_copy, meta_copy = copied_artifacts
    meta = json.loads(meta_copy.read_text(encoding="utf-8"))
    meta["decision_threshold"] = 0.99
    meta_copy.write_text(json.dumps(meta), encoding="utf-8")

    app = create_app(model_path=model_copy, metadata_path=meta_copy)
    with TestClient(app) as client:
        resp = client.post("/predict", json=_valid_payload())
        assert resp.status_code == 200
        body = resp.json()
        assert body["decision_threshold"] == pytest.approx(0.99)
        assert body["churn_prediction"] == (1 if body["churn_probability"] >= 0.99 else 0)


def test_zero_tenure_with_zero_null_or_omitted_total_charges(
    copied_artifacts: tuple[Path, Path],
) -> None:
    """Zero-tenure customers succeed with TotalCharges=0.0, null, or omitted consistently."""
    model_copy, meta_copy = copied_artifacts
    app = create_app(model_path=model_copy, metadata_path=meta_copy)

    payload_zero = _valid_payload(tenure=0, TotalCharges=0.0)
    payload_null = _valid_payload(tenure=0, TotalCharges=None)
    payload_omitted = _valid_payload(tenure=0)
    payload_omitted.pop("TotalCharges")

    with TestClient(app) as client:
        r_zero = client.post("/predict", json=payload_zero)
        r_null = client.post("/predict", json=payload_null)
        r_omit = client.post("/predict", json=payload_omitted)

        assert r_zero.status_code == 200
        assert r_null.status_code == 200
        assert r_omit.status_code == 200
        assert r_null.json()["churn_probability"] == pytest.approx(
            r_omit.json()["churn_probability"]
        )


@pytest.mark.parametrize(
    "mutated_payload",
    [
        # Missing required field
        {k: v for k, v in _valid_payload().items() if k != "Contract"},
        # Missing TotalCharges when tenure > 0
        {k: v for k, v in _valid_payload(tenure=5).items() if k != "TotalCharges"},
        # Null TotalCharges when tenure > 0
        _valid_payload(tenure=5, TotalCharges=None),
        # Unexpected extra field / customerID rejected
        _valid_payload(customerID="7590-VHVEG"),
        _valid_payload(unexpected_field="abc"),
        # Invalid categorical value
        _valid_payload(Contract="Weekly"),
        _valid_payload(PaymentMethod="Cash"),
        # Invalid SeniorCitizen
        _valid_payload(SeniorCitizen=2),
        _valid_payload(SeniorCitizen=-1),
        _valid_payload(SeniorCitizen=True),
        _valid_payload(SeniorCitizen="1"),
        # Negative or out-of-domain tenure, or non-int tenure
        _valid_payload(tenure=-1),
        _valid_payload(tenure=73),
        _valid_payload(tenure=3.5),
        _valid_payload(tenure="3"),
        # Negative or non-numeric charges
        _valid_payload(MonthlyCharges=-0.01),
        _valid_payload(TotalCharges=-10.0),
        _valid_payload(MonthlyCharges="89.5"),
        _valid_payload(TotalCharges=" "),
        _valid_payload(MonthlyCharges=False),
    ],
)
def test_invalid_payloads_return_422(
    copied_artifacts: tuple[Path, Path], mutated_payload: dict[str, Any]
) -> None:
    """Invalid types, categories, bounds, missing fields, and extra fields return HTTP 422."""
    model_copy, meta_copy = copied_artifacts
    app = create_app(model_path=model_copy, metadata_path=meta_copy)

    with TestClient(app) as client:
        resp = client.post("/predict", json=mutated_payload)
        assert resp.status_code == 422


@pytest.mark.parametrize("raw_number", ["NaN", "Infinity", "-Infinity"])
def test_nan_and_infinity_rejected_with_422(
    copied_artifacts: tuple[Path, Path], raw_number: str
) -> None:
    """Raw JSON NaN and Infinity numeric values are rejected with HTTP 422."""
    model_copy, meta_copy = copied_artifacts
    app = create_app(model_path=model_copy, metadata_path=meta_copy)
    raw_json = json.dumps(_valid_payload()).replace("89.5", raw_number)

    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            content=raw_json,
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 422


def test_inference_failure_returns_safe_500_without_leaking_internals(
    copied_artifacts: tuple[Path, Path],
) -> None:
    """Unexpected inference errors return HTTP 500 with generic detail and no stack traces."""
    model_copy, meta_copy = copied_artifacts
    app = create_app(model_path=model_copy, metadata_path=meta_copy)

    class _BrokenPipeline:
        def predict_proba(self, df: Any) -> np.ndarray:
            raise RuntimeError("sensitive_internal_failure_C:\\secret\\path")

    with TestClient(app) as client:
        app.state.churn_service._pipeline = _BrokenPipeline()
        resp = client.post("/predict", json=_valid_payload())
        assert resp.status_code == 500
        body = resp.json()
        assert body == {"detail": "Internal inference error."}
        assert "sensitive_internal_failure" not in resp.text


def test_api_logs_do_not_contain_submitted_customer_data(
    copied_artifacts: tuple[Path, Path],
) -> None:
    """Operational logs must never record submitted customer attributes."""
    model_copy, meta_copy = copied_artifacts
    app = create_app(model_path=model_copy, metadata_path=meta_copy)

    log_stream = io.StringIO()
    handler = logging.StreamHandler(log_stream)
    service_module.logger.addHandler(handler)
    try:
        with TestClient(app) as client:
            resp = client.post("/predict", json=_valid_payload())
            assert resp.status_code == 200
    finally:
        service_module.logger.removeHandler(handler)

    logged_text = log_stream.getvalue()
    for sensitive_fragment in ("Electronic check", "Fiber optic", "Month-to-month", "89.5", "268.5"):
        assert sensitive_fragment not in logged_text
