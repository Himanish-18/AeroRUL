"""FastAPI application entrypoint for AeroRUL live RUL inference."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import os

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.config import AVAILABLE_SUBSETS

from api.schemas import (
    HealthResponse,
    ModelsResponse,
    PredictionRequest,
    PredictionResponse,
)
from api.service import InferenceService, InferenceValidationError

inference_service = InferenceService()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load frozen Phase 5 models once when the ASGI server starts."""
    inference_service.load_all()
    yield


app = FastAPI(
    title="AeroRUL Inference Service",
    description="Live sequential RUL inference over frozen Phase 5 NASA C-MAPSS LightGBM models.",
    version="1.0.0",
    lifespan=lifespan,
)

# Configure CORS for local development (Vite dev/preview servers)
default_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]
extra_origins = [
    o.strip()
    for o in os.environ.get("AERORUL_CORS_ORIGINS", "").split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=default_origins + extra_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(InferenceValidationError)
async def _handle_inference_validation_error(
    _request: Request, exc: InferenceValidationError
) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": exc.code,
                "message": exc.message,
            },
            "detail": exc.message,
        },
    )


@app.exception_handler(RequestValidationError)
async def _handle_pydantic_validation_error(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    errors = exc.errors()
    summary_parts = []
    for err in errors[:3]:
        loc = ".".join(str(part) for part in err.get("loc", []))
        msg = err.get("msg", "Invalid input")
        summary_parts.append(f"{loc}: {msg}" if loc else msg)
    summary = "; ".join(summary_parts) if summary_parts else "Invalid request payload."
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "SCHEMA_VALIDATION_ERROR",
                "message": summary,
            },
            "detail": summary,
        },
    )


@app.exception_handler(Exception)
async def _handle_unexpected_error(_request: Request, _exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": "INTERNAL_SERVER_ERROR",
                "message": "An unexpected error occurred during inference.",
            },
            "detail": "An unexpected error occurred during inference.",
        },
    )


@app.get("/api/v1/health", response_model=HealthResponse)
async def health_check() -> HealthResponse | JSONResponse:
    """Return service readiness and loaded frozen model inventory."""
    now = datetime.now(timezone.utc).isoformat()
    if inference_service.is_ready:
        return HealthResponse(
            status="ok",
            models_loaded=True,
            loaded_datasets=list(inference_service.bundles.keys()),
            expected_datasets=list(AVAILABLE_SUBSETS),
            timestamp=now,
            detail=None,
        )

    return JSONResponse(
        status_code=503,
        content=HealthResponse(
            status="degraded",
            models_loaded=False,
            loaded_datasets=list(inference_service.bundles.keys()),
            expected_datasets=list(AVAILABLE_SUBSETS),
            timestamp=now,
            detail=inference_service.load_error or "Models are not yet initialized.",
        ).model_dump(),
    )


@app.get("/api/v1/models", response_model=ModelsResponse)
def list_models() -> ModelsResponse:
    """Return frozen Phase 5 model metadata and supported operating regimes."""
    return inference_service.get_models_response()


@app.post("/api/v1/predict", response_model=PredictionResponse)
def predict_rul(request: PredictionRequest) -> PredictionResponse:
    """Validate manual cycle history and execute frozen RUL inference."""
    return inference_service.predict(request)
