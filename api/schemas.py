"""Pydantic v2 request and response schemas for the AeroRUL inference service."""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BeforeValidator, ConfigDict, Field, BaseModel, model_validator

DatasetIdLiteral = Literal["FD001", "FD002", "FD003", "FD004"]


def _validate_positive_strict_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("Value must be a positive integer.")
    if value <= 0:
        raise ValueError("Value must be >= 1.")
    return value


def _validate_finite_float(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Measurement must be a finite real number.")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError("Measurement must be finite (NaN and Inf are rejected).")
    return num


PositiveStrictInt = Annotated[int, BeforeValidator(_validate_positive_strict_int)]
FiniteFloat = Annotated[float, AfterValidator(_validate_finite_float), BeforeValidator(_validate_finite_float)]


class CycleObservation(BaseModel):
    """Single C-MAPSS turbofan engine cycle observation (26 canonical fields)."""

    model_config = ConfigDict(extra="forbid")

    unit_id: PositiveStrictInt
    cycle: PositiveStrictInt
    op_setting_1: FiniteFloat
    op_setting_2: FiniteFloat
    op_setting_3: FiniteFloat
    sensor_1: FiniteFloat
    sensor_2: FiniteFloat
    sensor_3: FiniteFloat
    sensor_4: FiniteFloat
    sensor_5: FiniteFloat
    sensor_6: FiniteFloat
    sensor_7: FiniteFloat
    sensor_8: FiniteFloat
    sensor_9: FiniteFloat
    sensor_10: FiniteFloat
    sensor_11: FiniteFloat
    sensor_12: FiniteFloat
    sensor_13: FiniteFloat
    sensor_14: FiniteFloat
    sensor_15: FiniteFloat
    sensor_16: FiniteFloat
    sensor_17: FiniteFloat
    sensor_18: FiniteFloat
    sensor_19: FiniteFloat
    sensor_20: FiniteFloat
    sensor_21: FiniteFloat


class PredictionRequest(BaseModel):
    """Request payload for sequential manual-entry RUL prediction."""

    model_config = ConfigDict(extra="forbid")

    dataset: DatasetIdLiteral
    unit_id: PositiveStrictInt
    observations: list[CycleObservation] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _check_non_empty(self) -> "PredictionRequest":
        if not self.observations:
            raise ValueError("At least one cycle observation is required.")
        return self


class RegimeSpec(BaseModel):
    """Frozen operating-regime definition derived from norm_params.json."""

    regime_key: str
    op_setting_1: float
    op_setting_2: float
    op_setting_3: float
    n_observations: int


class ModelInfo(BaseModel):
    """Read-only metadata describing a frozen Phase 5 production model."""

    dataset: DatasetIdLiteral
    conditions: int
    fault_modes: int
    description: str
    model_family: str
    feature_configuration: str
    feature_count: int
    target_cap: str
    output_constraint: str
    needs_regime_normalization: bool
    max_temporal_window: int
    supported_regimes: list[RegimeSpec]
    frozen_timestamp: str


class ModelsResponse(BaseModel):
    """Response payload for GET /api/v1/models."""

    status: Literal["ok"]
    frozen_timestamp: str
    models: dict[DatasetIdLiteral, ModelInfo]
    op_setting_specifications: dict[str, dict[str, str]]
    sensor_specifications: dict[str, dict[str, str]]


class HealthResponse(BaseModel):
    """Response payload for GET /api/v1/health."""

    status: Literal["ok", "degraded"]
    models_loaded: bool
    loaded_datasets: list[str]
    expected_datasets: list[str]
    timestamp: str
    detail: str | None = None


class PredictionResponse(BaseModel):
    """Response payload for POST /api/v1/predict (never exposes official test truth)."""

    dataset: DatasetIdLiteral
    unit_id: int
    predicted_rul: float
    raw_model_output: float
    final_postprocessed_output: float
    last_observed_cycle: int
    observations_used: int
    observations_submitted: int
    model_family: str
    feature_configuration: str
    feature_count: int
    output_constraint: str
    target_cap: str
    inference_latency_ms: float
    prediction_timestamp: str
    detected_endpoint_regime: str | None = None
    disclaimer: str
