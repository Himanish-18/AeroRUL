"""Core inference service loading frozen Phase 5 LightGBM bundles and executing causal predictions."""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    AVAILABLE_SUBSETS,
    COLUMN_NAMES,
    OP_SETTING_COLUMNS,
    PROJECT_ROOT,
    REPORTS_DIR,
    SENSOR_COLUMNS,
    SUBSET_METADATA,
)
from src.features import _parse_feature_name, generate_multiscale_features
from src.generate_dataset_explorer_artifacts import (
    OP_SETTING_SPECIFICATIONS,
    SENSOR_SPECIFICATIONS,
)
from src.normalization import apply_regime_normalization, identify_operating_regimes

from api.schemas import (
    DatasetIdLiteral,
    ModelInfo,
    ModelsResponse,
    PredictionRequest,
    PredictionResponse,
    RegimeSpec,
)

MAX_TEMPORAL_WINDOW = 75
MODELS_FINAL_DIR = PROJECT_ROOT / "models" / "final"
MANIFEST_PATH = REPORTS_DIR / "phase5" / "final_model_manifest.json"

_REGIME_KEY_PATTERN = re.compile(
    r"^regime_\(\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\)$"
)


class InferenceValidationError(Exception):
    """Domain validation error converted cleanly to HTTP 4xx without leaking tracebacks."""

    def __init__(self, code: str, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class LoadedModelBundle:
    dataset: DatasetIdLiteral
    model: Any
    feature_names: list[str]
    used_sensors: list[str]
    required_windows: list[int] | None
    expected_feature_count: int
    model_family: str
    feature_configuration: str
    target_cap_str: str
    target_cap_float: float | None
    output_constraint: str
    needs_regime_normalization: bool
    norm_params: dict[str, Any] | None
    supported_regimes: list[RegimeSpec]
    frozen_timestamp: str
    conditions: int
    fault_modes: int
    description: str


def parse_regime_coordinates(regime_key: str) -> tuple[float, float, float]:
    """Parse canonical tuple coordinates from a saved norm_params regime key."""
    match = _REGIME_KEY_PATTERN.match(regime_key.strip())
    if not match:
        raise ValueError(f"Invalid regime key format in frozen norm_params: {regime_key!r}")
    return (float(match.group(1)), float(match.group(2)), float(match.group(3)))


class InferenceService:
    """Thread-safe registry holding the four frozen C-MAPSS model bundles."""

    def __init__(
        self,
        models_dir: Path = MODELS_FINAL_DIR,
        manifest_path: Path = MANIFEST_PATH,
    ) -> None:
        self.models_dir = models_dir
        self.manifest_path = manifest_path
        self.bundles: dict[str, LoadedModelBundle] = {}
        self.manifest_frozen_timestamp: str = ""
        self.load_error: str | None = None

    @property
    def is_ready(self) -> bool:
        return (
            self.load_error is None
            and all(subset in self.bundles for subset in AVAILABLE_SUBSETS)
        )

    def load_all(self) -> None:
        """Load and cross-verify all four frozen Phase 5 model bundles at startup."""
        try:
            if not self.manifest_path.exists():
                raise FileNotFoundError(f"Model manifest not found: {self.manifest_path}")

            with open(self.manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)

            self.manifest_frozen_timestamp = str(manifest.get("frozen_timestamp", ""))
            selected_configs = manifest.get("selected_configurations", {})

            loaded: dict[str, LoadedModelBundle] = {}
            for subset in AVAILABLE_SUBSETS:
                subset_dir = self.models_dir / subset
                model_path = subset_dir / "model.joblib"
                feat_path = subset_dir / "feature_names.json"
                meta_path = subset_dir / "config_metadata.json"
                norm_path = subset_dir / "norm_params.json"

                for required_path in (model_path, feat_path, meta_path):
                    if not required_path.exists():
                        raise FileNotFoundError(
                            f"Missing required frozen model artifact for {subset}: {required_path}"
                        )

                model = joblib.load(model_path)
                # Use single-thread execution in memory for low-latency deterministic single-row predict
                if hasattr(model, "set_params"):
                    model.set_params(n_jobs=1)
                with open(feat_path, "r", encoding="utf-8") as f:
                    feature_names = json.load(f)
                with open(meta_path, "r", encoding="utf-8") as f:
                    config_meta = json.load(f)

                manifest_cfg = selected_configs.get(subset)
                if not manifest_cfg:
                    raise ValueError(f"Missing manifest configuration entry for {subset}")

                if not isinstance(feature_names, list) or not all(
                    isinstance(c, str) for c in feature_names
                ):
                    raise ValueError(f"Invalid feature_names.json schema for {subset}")

                expected_n = int(config_meta["n_features"])
                if len(feature_names) != expected_n:
                    raise ValueError(
                        f"Feature count mismatch for {subset}: feature_names has {len(feature_names)}, "
                        f"config_metadata specifies {expected_n}"
                    )
                if int(manifest_cfg["n_features"]) != expected_n:
                    raise ValueError(
                        f"Manifest feature count mismatch for {subset}: "
                        f"manifest={manifest_cfg['n_features']} vs config={expected_n}"
                    )

                if str(config_meta["model_family"]) != str(manifest_cfg["model_family"]):
                    raise ValueError(f"Model family mismatch for {subset}")
                if str(config_meta["feature_configuration"]) != str(
                    manifest_cfg["feature_configuration"]
                ):
                    raise ValueError(f"Feature configuration mismatch for {subset}")

                cap_str = str(config_meta["target_cap"])
                if cap_str != str(manifest_cfg["target_cap"]):
                    raise ValueError(f"Target cap mismatch for {subset}")

                cap_float = None if cap_str == "None" else float(cap_str)
                output_constraint = str(manifest_cfg["output_constraint"])

                subset_meta = SUBSET_METADATA[subset]
                needs_norm = int(subset_meta["conditions"]) > 1
                norm_params: dict[str, Any] | None = None
                supported_regimes: list[RegimeSpec] = []

                if needs_norm:
                    if not norm_path.exists():
                        raise FileNotFoundError(
                            f"Missing required norm_params.json for multi-condition subset {subset}"
                        )
                    with open(norm_path, "r", encoding="utf-8") as f:
                        norm_params = json.load(f)
                    if not isinstance(norm_params, dict) or not norm_params:
                        raise ValueError(f"Empty or invalid norm_params.json for {subset}")
                    for r_key, r_stats in norm_params.items():
                        s1, s2, s3 = parse_regime_coordinates(r_key)
                        supported_regimes.append(
                            RegimeSpec(
                                regime_key=r_key,
                                op_setting_1=s1,
                                op_setting_2=s2,
                                op_setting_3=s3,
                                n_observations=int(r_stats.get("n_observations", 0)),
                            )
                        )
                    supported_regimes.sort(
                        key=lambda r: (r.op_setting_1, r.op_setting_2, r.op_setting_3)
                    )
                else:
                    if norm_path.exists():
                        raise ValueError(
                            f"Unexpected norm_params.json found for single-condition subset {subset}"
                        )

                parsed_sensors = {
                    parsed[0]
                    for fname in feature_names
                    if (parsed := _parse_feature_name(fname)) is not None
                }
                used_sensors = [s for s in SENSOR_COLUMNS if s in parsed_sensors] or list(SENSOR_COLUMNS)
                feat_cfg = str(config_meta["feature_configuration"])
                required_windows: list[int] | None = (
                    [int(feat_cfg[1:])] if feat_cfg.startswith("W") and feat_cfg[1:].isdigit() else None
                )

                loaded[subset] = LoadedModelBundle(
                    dataset=subset,  # type: ignore[arg-type]
                    model=model,
                    feature_names=feature_names,
                    used_sensors=used_sensors,
                    required_windows=required_windows,
                    expected_feature_count=expected_n,
                    model_family=str(config_meta["model_family"]),
                    feature_configuration=feat_cfg,
                    target_cap_str=cap_str,
                    target_cap_float=cap_float,
                    output_constraint=output_constraint,
                    needs_regime_normalization=needs_norm,
                    norm_params=norm_params,
                    supported_regimes=supported_regimes,
                    frozen_timestamp=self.manifest_frozen_timestamp,
                    conditions=int(subset_meta["conditions"]),
                    fault_modes=int(subset_meta["fault_modes"]),
                    description=str(subset_meta["description"]),
                )

            self.bundles = loaded
            self.load_error = None
        except Exception as exc:
            self.bundles = {}
            self.load_error = str(exc)
            raise

    def get_models_response(self) -> ModelsResponse:
        if not self.is_ready:
            raise InferenceValidationError(
                "SERVICE_UNAVAILABLE",
                "Frozen model bundles are not loaded.",
                status_code=503,
            )

        models_payload: dict[DatasetIdLiteral, ModelInfo] = {}
        for subset in AVAILABLE_SUBSETS:
            b = self.bundles[subset]
            models_payload[subset] = ModelInfo(  # type: ignore[index]
                dataset=b.dataset,
                conditions=b.conditions,
                fault_modes=b.fault_modes,
                description=b.description,
                model_family=b.model_family,
                feature_configuration=b.feature_configuration,
                feature_count=b.expected_feature_count,
                target_cap=b.target_cap_str,
                output_constraint=b.output_constraint,
                needs_regime_normalization=b.needs_regime_normalization,
                max_temporal_window=MAX_TEMPORAL_WINDOW,
                supported_regimes=b.supported_regimes,
                frozen_timestamp=b.frozen_timestamp,
            )

        return ModelsResponse(
            status="ok",
            frozen_timestamp=self.manifest_frozen_timestamp,
            models=models_payload,
            op_setting_specifications=OP_SETTING_SPECIFICATIONS,
            sensor_specifications=SENSOR_SPECIFICATIONS,
        )

    def _validate_history_and_extract_df(
        self,
        request: PredictionRequest,
        bundle: LoadedModelBundle,
    ) -> tuple[pd.DataFrame, int, int, str | None]:
        observations = request.observations
        n_submitted = len(observations)
        if n_submitted == 0:
            raise InferenceValidationError(
                "EMPTY_HISTORY",
                "At least one engine cycle observation is required.",
            )

        # 1. Verify unit_id consistency across every observation
        for obs in observations:
            if obs.unit_id != request.unit_id:
                raise InferenceValidationError(
                    "ENGINE_ID_MISMATCH",
                    f"Observation at cycle {obs.cycle} belongs to unit_id {obs.unit_id}, "
                    f"expected configured engine unit_id {request.unit_id}.",
                )

        # 2. Validate cycle sequence: no duplicates, strictly increasing, consecutive (+1)
        cycles = [obs.cycle for obs in observations]
        seen: set[int] = set()
        for c in cycles:
            if c in seen:
                raise InferenceValidationError(
                    "DUPLICATE_CYCLE",
                    f"Duplicate cycle number detected: cycle {c}. Each cycle must appear at most once.",
                )
            seen.add(c)

        for i in range(1, len(cycles)):
            if cycles[i] < cycles[i - 1]:
                raise InferenceValidationError(
                    "UNORDERED_CYCLES",
                    f"Observations must be sorted in ascending cycle order "
                    f"(found cycle {cycles[i]} after cycle {cycles[i - 1]}).",
                )

        for i in range(1, len(cycles)):
            if cycles[i] != cycles[i - 1] + 1:
                raise InferenceValidationError(
                    "MISSING_CYCLES",
                    f"Non-consecutive cycle sequence between cycle {cycles[i - 1]} and cycle {cycles[i]}. "
                    "Consecutive cycles without gaps are required.",
                )

        # 3. History window completeness policy (max temporal window = 75)
        endpoint_cycle = cycles[-1]
        if endpoint_cycle < MAX_TEMPORAL_WINDOW:
            if cycles[0] != 1 or len(cycles) != endpoint_cycle:
                raise InferenceValidationError(
                    "INCOMPLETE_HISTORY",
                    f"For endpoint cycle {endpoint_cycle} (< {MAX_TEMPORAL_WINDOW}), complete history "
                    f"from cycle 1 through cycle {endpoint_cycle} is required "
                    f"(received cycles {cycles[0]}..{endpoint_cycle}).",
                )
        else:
            if len(cycles) < MAX_TEMPORAL_WINDOW:
                raise InferenceValidationError(
                    "INCOMPLETE_HISTORY",
                    f"For endpoint cycle {endpoint_cycle} (>= {MAX_TEMPORAL_WINDOW}), at least "
                    f"{MAX_TEMPORAL_WINDOW} consecutive observations ending at cycle {endpoint_cycle} "
                    f"are required (received {len(cycles)} observation(s)).",
                )
        # Preserve submitted valid consecutive sequence for causal feature alignment
        effective_start_idx = 0

        # 4. Build raw DataFrame from all submitted rows to verify finiteness & regimes across every row
        all_rows = [obs.model_dump() for obs in observations]
        all_df = pd.DataFrame(all_rows, columns=COLUMN_NAMES)

        numeric_values = all_df[OP_SETTING_COLUMNS + SENSOR_COLUMNS].to_numpy(dtype=np.float64)
        if not np.isfinite(numeric_values).all():
            raise InferenceValidationError(
                "NON_FINITE_INPUT",
                "All operational settings and sensor measurements must be finite numbers.",
            )

        # 5. Operating-regime validation on EVERY observation (FD002 & FD004 only)
        detected_endpoint_regime: str | None = None
        if bundle.needs_regime_normalization:
            assert bundle.norm_params is not None
            all_regimes = identify_operating_regimes(all_df)
            supported_keys = set(bundle.norm_params.keys())

            for cyc, regime_label in zip(all_df["cycle"].tolist(), all_regimes.tolist()):
                if regime_label not in supported_keys:
                    raise InferenceValidationError(
                        "UNSUPPORTED_REGIME",
                        f"Cycle {cyc} specifies unsupported operating regime '{regime_label}' "
                        f"for {bundle.dataset}. Supported regimes: {', '.join(sorted(supported_keys))}.",
                    )

            proc_df = all_df.iloc[effective_start_idx:].copy().reset_index(drop=True)
            proc_regimes = all_regimes.iloc[effective_start_idx:].reset_index(drop=True)
            detected_endpoint_regime = str(proc_regimes.iloc[-1])

            norm_df = apply_regime_normalization(proc_df, bundle.norm_params, proc_regimes)
            for col in SENSOR_COLUMNS:
                norm_col = f"{col}_norm"
                if norm_col in norm_df.columns:
                    proc_df[col] = norm_df[norm_col].values
        else:
            # FD001 / FD003: Single operating condition; MUST NOT receive regime normalization
            proc_df = all_df.iloc[effective_start_idx:].copy().reset_index(drop=True)

        return proc_df, n_submitted, len(proc_df), detected_endpoint_regime

    def predict(self, request: PredictionRequest) -> PredictionResponse:
        if not self.is_ready:
            raise InferenceValidationError(
                "SERVICE_UNAVAILABLE",
                "Inference models are not loaded on the backend.",
                status_code=503,
            )

        bundle = self.bundles.get(request.dataset)
        if bundle is None:
            raise InferenceValidationError(
                "UNKNOWN_DATASET",
                f"No frozen model bundle available for dataset {request.dataset!r}.",
                status_code=404,
            )

        t_start = time.perf_counter()

        proc_df, n_submitted, n_used, detected_endpoint_regime = (
            self._validate_history_and_extract_df(request, bundle)
        )

        # Generate causal partial-history features using the canonical research implementation
        feats_df = generate_multiscale_features(
            proc_df,
            windows=bundle.required_windows,
            sensor_columns=bundle.used_sensors,
            partial_history=True,
        )
        last_row_df = feats_df.iloc[[-1]]

        missing_cols = [c for c in bundle.feature_names if c not in last_row_df.columns]
        if missing_cols:
            raise InferenceValidationError(
                "FEATURE_SCHEMA_MISMATCH",
                f"Generated feature matrix is missing {len(missing_cols)} expected columns "
                f"(first missing: {missing_cols[0]}).",
                status_code=500,
            )

        X_endpoint = last_row_df[bundle.feature_names].to_numpy(dtype=np.float64)
        if X_endpoint.shape != (1, bundle.expected_feature_count):
            raise InferenceValidationError(
                "FEATURE_COUNT_MISMATCH",
                f"Expected feature shape (1, {bundle.expected_feature_count}), got {X_endpoint.shape}.",
                status_code=500,
            )

        if not np.isfinite(X_endpoint).all():
            raise InferenceValidationError(
                "NON_FINITE_FEATURES",
                "Engineered temporal features contain non-finite values (NaN or Inf). "
                "Verify sensor measurement magnitudes are physically valid.",
                status_code=422,
            )

        raw_pred = float(bundle.model.predict(X_endpoint)[0])
        if not math.isfinite(raw_pred):
            raise InferenceValidationError(
                "NON_FINITE_PREDICTION",
                "Model produced a non-finite prediction output.",
                status_code=500,
            )

        final_pred = max(0.0, raw_pred)
        if bundle.target_cap_float is not None:
            final_pred = min(final_pred, bundle.target_cap_float)

        latency_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        timestamp = datetime.now(timezone.utc).isoformat()
        last_cycle = int(proc_df["cycle"].iloc[-1])

        return PredictionResponse(
            dataset=bundle.dataset,
            unit_id=int(request.unit_id),
            predicted_rul=final_pred,
            raw_model_output=raw_pred,
            final_postprocessed_output=final_pred,
            last_observed_cycle=last_cycle,
            observations_used=n_used,
            observations_submitted=n_submitted,
            model_family=bundle.model_family,
            feature_configuration=bundle.feature_configuration,
            feature_count=bundle.expected_feature_count,
            output_constraint=bundle.output_constraint,
            target_cap=bundle.target_cap_str,
            inference_latency_ms=latency_ms,
            prediction_timestamp=timestamp,
            detected_endpoint_regime=detected_endpoint_regime,
            disclaimer=(
                "Statistical model estimate generated by the frozen Phase 5 LightGBM model; "
                "not an aviation-certified maintenance recommendation."
            ),
        )
