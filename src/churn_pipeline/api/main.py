"""FastAPI application exposing churn prediction and health endpoints."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from churn_pipeline import __version__
from churn_pipeline.api.schemas import (
    CustomerChurnRequest,
    ErrorResponse,
    HealthResponse,
    PredictionResponse,
    RootInfoResponse,
)
from churn_pipeline.api.service import ChurnModelService, InferenceError, ModelNotReadyError
from churn_pipeline.config import AppConfig, load_config
from churn_pipeline.logging_utils import setup_logging

logger = setup_logging("churn_pipeline.api")


def create_app(
    config: AppConfig | None = None,
    model_path: Path | None = None,
    metadata_path: Path | None = None,
) -> FastAPI:
    """Create and configure the FastAPI inference application."""
    resolved_config = config or load_config()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        service = ChurnModelService()
        try:
            service.load(
                config=resolved_config,
                model_path=model_path,
                metadata_path=metadata_path,
            )
        except ModelNotReadyError:
            # Keep app running in unready state so /health and /predict return HTTP 503.
            logger.warning("FastAPI started without a ready model; endpoints will return HTTP 503.")
        application.state.churn_service = service
        yield

    application = FastAPI(
        title=f"{resolved_config.project.name} API",
        version=__version__,
        description=(
            "REST API serving the pre-trained Telco customer churn prediction pipeline. "
            "Performs inference only using the saved scikit-learn Pipeline and metadata threshold."
        ),
        lifespan=lifespan,
    )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Return clean 422 JSON without raw input values (safe for NaN/Inf and privacy)."""
        sanitized_errors = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "Validation error")),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={"detail": sanitized_errors},
        )

    @application.get(
        "/",
        response_model=RootInfoResponse,
        summary="API metadata",
        tags=["System"],
    )
    def read_root(request: Request) -> RootInfoResponse:
        """Return basic API metadata and currently loaded model details."""
        service: ChurnModelService | None = getattr(request.app.state, "churn_service", None)
        is_ready = bool(service and service.is_ready)
        return RootInfoResponse(
            api_name=f"{resolved_config.project.name} API",
            api_version=__version__,
            description="Inference service for telecom customer churn prediction.",
            model_loaded=is_ready,
            model_name=service.model_name if is_ready and service else None,
            decision_threshold=service.decision_threshold if is_ready and service else None,
        )

    @application.get(
        "/health",
        response_model=HealthResponse,
        responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": HealthResponse}},
        summary="Service and model readiness check",
        tags=["System"],
    )
    def health_check(request: Request) -> HealthResponse | JSONResponse:
        """Return HTTP 200 when the model is ready for inference, or HTTP 503 otherwise."""
        service: ChurnModelService | None = getattr(request.app.state, "churn_service", None)
        if service is None or not service.is_ready:
            payload = HealthResponse(
                status="unhealthy",
                model_loaded=False,
                detail=(service.startup_error if service else "Model service not initialized."),
            )
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=payload.model_dump(),
            )

        return HealthResponse(
            status="healthy",
            model_loaded=True,
            model_name=service.model_name,
            decision_threshold=service.decision_threshold,
            trained_at_utc=service.trained_at_utc,
        )

    @application.post(
        "/predict",
        response_model=PredictionResponse,
        responses={
            status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
            status.HTTP_500_INTERNAL_SERVER_ERROR: {"model": ErrorResponse},
        },
        summary="Predict customer churn probability and class",
        tags=["Inference"],
    )
    def predict_churn(
        customer: CustomerChurnRequest,
        request: Request,
    ) -> PredictionResponse | JSONResponse:
        """Predict churn probability and binary churn label for one customer subscription."""
        service: ChurnModelService | None = getattr(request.app.state, "churn_service", None)
        if service is None or not service.is_ready:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=ErrorResponse(
                    detail=service.startup_error if service and service.startup_error else "Model service unavailable."
                ).model_dump(),
            )

        try:
            return service.predict(customer)
        except ModelNotReadyError as exc:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=ErrorResponse(detail=str(exc)).model_dump(),
            )
        except InferenceError:
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content=ErrorResponse(detail="Internal inference error.").model_dump(),
            )
        except Exception as exc:
            logger.error("Unhandled inference endpoint error (%s).", type(exc).__name__)
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content=ErrorResponse(detail="Internal inference error.").model_dump(),
            )

    return application


app = create_app()
