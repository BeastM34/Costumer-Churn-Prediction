"""Model loading, validation, and inference service for the FastAPI layer."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from churn_pipeline.api.schemas import (
    CustomerChurnRequest,
    PREDICTOR_COLUMNS,
    PredictionResponse,
)
from churn_pipeline.config import AppConfig, load_config
from churn_pipeline.logging_utils import setup_logging
from churn_pipeline.modeling import load_model_artifacts

logger = setup_logging("churn_pipeline.api")


class ModelNotReadyError(RuntimeError):
    """Raised when the serialized model pipeline or metadata is missing or invalid."""


class InferenceError(RuntimeError):
    """Raised when an unexpected failure occurs during model inference."""


class ChurnModelService:
    """In-memory inference wrapper holding a single loaded pipeline and metadata."""

    def __init__(self) -> None:
        self._pipeline: Pipeline | None = None
        self._metadata: dict[str, Any] | None = None
        self._model_name: str | None = None
        self._decision_threshold: float | None = None
        self._trained_at_utc: str | None = None
        self._startup_error: str | None = "Model artifacts have not been loaded."

    @property
    def is_ready(self) -> bool:
        """Whether a validated pipeline and metadata are loaded for inference."""
        return (
            self._pipeline is not None
            and self._metadata is not None
            and self._model_name is not None
            and self._decision_threshold is not None
        )

    @property
    def model_name(self) -> str | None:
        """Selected model name from metadata."""
        return self._model_name

    @property
    def decision_threshold(self) -> float | None:
        """Decision threshold loaded from metadata."""
        return self._decision_threshold

    @property
    def trained_at_utc(self) -> str | None:
        """Training timestamp loaded from metadata."""
        return self._trained_at_utc

    @property
    def startup_error(self) -> str | None:
        """Sanitized status message when the service is not ready."""
        return self._startup_error

    @staticmethod
    def _validate_metadata(metadata: Any) -> tuple[str, float, str | None]:
        """Validate required metadata keys and threshold domain."""
        if not isinstance(metadata, dict):
            raise ModelNotReadyError("Model metadata must be a JSON object.")

        model_name = metadata.get("model_name")
        if not isinstance(model_name, str) or not model_name.strip():
            raise ModelNotReadyError("Metadata is missing a valid 'model_name'.")

        raw_threshold = metadata.get("decision_threshold")
        if isinstance(raw_threshold, bool) or not isinstance(raw_threshold, (int, float)):
            raise ModelNotReadyError("Metadata is missing a numeric 'decision_threshold'.")

        threshold = float(raw_threshold)
        if not math.isfinite(threshold) or not (0.0 < threshold < 1.0):
            raise ModelNotReadyError(
                "Metadata 'decision_threshold' must be finite and strictly between 0 and 1."
            )

        trained_at = metadata.get("trained_at_utc")
        trained_at_str = str(trained_at) if trained_at is not None else None
        return model_name.strip(), threshold, trained_at_str

    def load(
        self,
        config: AppConfig | None = None,
        model_path: Path | None = None,
        metadata_path: Path | None = None,
    ) -> None:
        """Load the serialized pipeline and metadata once at application startup."""
        self._reset()
        try:
            cfg = config or load_config()
            pipeline, metadata = load_model_artifacts(
                config=cfg,
                model_path=model_path,
                metadata_path=metadata_path,
            )
            if not hasattr(pipeline, "predict_proba"):
                raise ModelNotReadyError("Loaded pipeline does not implement predict_proba().")

            model_name, threshold, trained_at_utc = self._validate_metadata(metadata)
        except FileNotFoundError as exc:
            logger.error("Model artifact or metadata missing during API startup: %s", type(exc).__name__)
            self._startup_error = "Model artifact or metadata file is unavailable."
            raise ModelNotReadyError(self._startup_error) from exc
        except (json.JSONDecodeError, ValueError, TypeError, OSError) as exc:
            logger.error("Failed to load or validate model artifacts (%s).", type(exc).__name__)
            self._startup_error = "Model artifact or metadata failed validation."
            raise ModelNotReadyError(self._startup_error) from exc
        except ModelNotReadyError as exc:
            logger.error("Model metadata validation failed: %s", exc)
            self._startup_error = str(exc)
            raise
        except Exception as exc:
            logger.error("Unexpected failure loading model artifacts (%s).", type(exc).__name__)
            self._startup_error = "Model service failed to initialize."
            raise ModelNotReadyError(self._startup_error) from exc

        self._pipeline = pipeline
        self._metadata = metadata
        self._model_name = model_name
        self._decision_threshold = threshold
        self._trained_at_utc = trained_at_utc
        self._startup_error = None
        logger.info(
            "Loaded churn prediction pipeline once at startup: model=%s, threshold=%.4f.",
            self._model_name,
            self._decision_threshold,
        )

    def _reset(self) -> None:
        """Clear loaded state cleanly."""
        self._pipeline = None
        self._metadata = None
        self._model_name = None
        self._decision_threshold = None
        self._trained_at_utc = None

    @staticmethod
    def _build_feature_dataframe(customer: CustomerChurnRequest) -> pd.DataFrame:
        """Convert validated API input into a single-row DataFrame matching pipeline predictors."""
        payload = customer.model_dump()
        if payload["TotalCharges"] is None:
            payload["TotalCharges"] = np.nan

        row = {col: payload[col] for col in PREDICTOR_COLUMNS}
        df = pd.DataFrame([row], columns=list(PREDICTOR_COLUMNS))
        df["SeniorCitizen"] = df["SeniorCitizen"].astype("int64")
        df["tenure"] = df["tenure"].astype("int64")
        df["MonthlyCharges"] = df["MonthlyCharges"].astype("float64")
        df["TotalCharges"] = df["TotalCharges"].astype("float64")
        return df

    def predict(self, customer: CustomerChurnRequest) -> PredictionResponse:
        """Run inference using the pre-loaded pipeline and metadata decision threshold."""
        if not self.is_ready or self._pipeline is None or self._decision_threshold is None or self._model_name is None:
            raise ModelNotReadyError(
                self._startup_error or "Prediction service is not ready."
            )

        input_df = self._build_feature_dataframe(customer)
        try:
            probabilities = self._pipeline.predict_proba(input_df)
            churn_prob = float(probabilities[0, 1])
        except Exception as exc:
            logger.error("Model inference failed (%s).", type(exc).__name__)
            raise InferenceError("Unable to compute churn prediction.") from exc

        if not math.isfinite(churn_prob) or not (0.0 <= churn_prob <= 1.0):
            logger.error("Model returned invalid probability value.")
            raise InferenceError("Model produced an invalid probability output.")

        churn_prediction = 1 if churn_prob >= self._decision_threshold else 0
        churn_label = "Yes" if churn_prediction == 1 else "No"

        logger.info(
            "Prediction completed: model=%s prediction=%d.",
            self._model_name,
            churn_prediction,
        )
        return PredictionResponse(
            churn_probability=round(churn_prob, 6),
            churn_prediction=churn_prediction,
            churn_label=churn_label,
            decision_threshold=self._decision_threshold,
            model_name=self._model_name,
        )
