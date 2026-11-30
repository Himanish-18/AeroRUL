"""Backend & Official 707-Engine Parity Test Suite for AeroRUL Live Inference API."""

from __future__ import annotations

import asyncio
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import pandas as pd
import pytest

from src.config import AVAILABLE_SUBSETS, COLUMN_NAMES, OP_SETTING_COLUMNS, RAW_DATA_DIR, SENSOR_COLUMNS
from api.main import app, inference_service
from api.schemas import PredictionRequest
from api.service import MAX_TEMPORAL_WINDOW


class _SyncASGITestClient:
    """Version-independent synchronous wrapper over httpx.ASGITransport + FastAPI lifespan."""

    def __init__(self, asgi_app) -> None:
        self._app = asgi_app
        self._loop = asyncio.new_event_loop()
        self._lifespan_cm = asgi_app.router.lifespan_context(asgi_app)
        self._transport = httpx.ASGITransport(app=asgi_app)
        self._client = httpx.AsyncClient(transport=self._transport, base_url="http://testserver")

    def __enter__(self) -> "_SyncASGITestClient":
        self._loop.run_until_complete(self._lifespan_cm.__aenter__())
        self._loop.run_until_complete(self._client.__aenter__())
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._loop.run_until_complete(self._client.__aexit__(exc_type, exc, tb))
        self._loop.run_until_complete(self._lifespan_cm.__aexit__(exc_type, exc, tb))
        self._loop.close()

    def get(self, path: str, **kwargs) -> httpx.Response:
        return self._loop.run_until_complete(self._client.get(path, **kwargs))

    def post(self, path: str, **kwargs) -> httpx.Response:
        return self._loop.run_until_complete(self._client.post(path, **kwargs))


@pytest.fixture(scope="module")
def api_client():
    """Create FastAPI ASGI test client triggering startup lifespan model loading."""
    with _SyncASGITestClient(app) as client:
        yield client


def _make_sample_observation(
    unit_id: int = 1,
    cycle: int = 1,
    op_setting_1: float = 0.0,
    op_setting_2: float = 0.0,
    op_setting_3: float = 100.0,
    sensor_base: float = 500.0,
) -> dict:
    obs: dict[str, int | float] = {
        "unit_id": unit_id,
        "cycle": cycle,
        "op_setting_1": op_setting_1,
        "op_setting_2": op_setting_2,
        "op_setting_3": op_setting_3,
    }
    for i in range(1, 22):
        obs[f"sensor_{i}"] = sensor_base + i * 0.5 + cycle * 0.01
    return obs


def _build_fd001_unit1_observations() -> list[dict]:
    """Load real FD001 test unit 1 observations from raw C-MAPSS data (sensor inputs only)."""
    df = pd.read_csv(RAW_DATA_DIR / "test_FD001.txt", sep=r"\s+", header=None, names=COLUMN_NAMES)
    u1 = df[df["unit_id"] == 1].sort_values("cycle")
    records = []
    for _, row in u1.iterrows():
        rec = {
            "unit_id": int(row["unit_id"]),
            "cycle": int(row["cycle"]),
        }
        for col in OP_SETTING_COLUMNS + SENSOR_COLUMNS:
            rec[col] = float(row[col])
        records.append(rec)
    return records


class TestModelLoadingAndMetadata:
    """Verify startup loading, health endpoint, and artifact consistency."""

    def test_health_reports_all_four_models_loaded(self, api_client: _SyncASGITestClient) -> None:
        resp = api_client.get("/api/v1/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["models_loaded"] is True
        assert body["loaded_datasets"] == ["FD001", "FD002", "FD003", "FD004"]
        assert body["expected_datasets"] == ["FD001", "FD002", "FD003", "FD004"]

    def test_models_endpoint_metadata_and_regimes(self, api_client: TestClient) -> None:
        resp = api_client.get("/api/v1/models")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        models = body["models"]
        assert set(models.keys()) == {"FD001", "FD002", "FD003", "FD004"}

        expected_features = {"FD001": 670, "FD002": 231, "FD003": 681, "FD004": 768}
        expected_cfg = {"FD001": "ALL_WINDOWS", "FD002": "W75", "FD003": "ALL_WINDOWS", "FD004": "ALL_WINDOWS"}
        expected_cap = {"FD001": "150", "FD002": "150", "FD003": "None", "FD004": "None"}

        for subset in AVAILABLE_SUBSETS:
            m = models[subset]
            assert m["model_family"] == "LightGBM"
            assert m["feature_count"] == expected_features[subset]
            assert m["feature_configuration"] == expected_cfg[subset]
            assert m["target_cap"] == expected_cap[subset]
            assert m["max_temporal_window"] == 75
            if subset in ("FD002", "FD004"):
                assert m["needs_regime_normalization"] is True
                assert len(m["supported_regimes"]) == 6
            else:
                assert m["needs_regime_normalization"] is False
                assert m["supported_regimes"] == []

        assert len(body["sensor_specifications"]) == 21
        assert len(body["op_setting_specifications"]) == 3


class TestValidationAndErrorHandling:
    """Verify strict schema, sequence, finiteness, and regime checks."""

    def test_rejects_empty_observations(self, api_client: TestClient) -> None:
        resp = api_client.post(
            "/api/v1/predict",
            json={"dataset": "FD001", "unit_id": 1, "observations": []},
        )
        assert resp.status_code == 422

    @pytest.mark.parametrize("bad_uid", [0, -5, True, 1.5, "abc"])
    def test_rejects_invalid_engine_id(self, api_client: TestClient, bad_uid) -> None:
        obs = _make_sample_observation(unit_id=1, cycle=1)
        resp = api_client.post(
            "/api/v1/predict",
            json={"dataset": "FD001", "unit_id": bad_uid, "observations": [obs]},
        )
        assert resp.status_code == 422

    def test_rejects_engine_id_mismatch_inside_observations(self, api_client: TestClient) -> None:
        obs = [_make_sample_observation(unit_id=1, cycle=1), _make_sample_observation(unit_id=2, cycle=2)]
        resp = api_client.post(
            "/api/v1/predict",
            json={"dataset": "FD001", "unit_id": 1, "observations": obs},
        )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "ENGINE_ID_MISMATCH"

    def test_rejects_duplicate_cycles(self, api_client: TestClient) -> None:
        obs = [_make_sample_observation(1, 1), _make_sample_observation(1, 1)]
        resp = api_client.post(
            "/api/v1/predict",
            json={"dataset": "FD001", "unit_id": 1, "observations": obs},
        )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "DUPLICATE_CYCLE"

    def test_rejects_out_of_order_cycles(self, api_client: TestClient) -> None:
        obs = [_make_sample_observation(1, 1), _make_sample_observation(1, 3), _make_sample_observation(1, 2)]
        resp = api_client.post(
            "/api/v1/predict",
            json={"dataset": "FD001", "unit_id": 1, "observations": obs},
        )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "UNORDERED_CYCLES"

    def test_rejects_missing_cycle_gap(self, api_client: TestClient) -> None:
        obs = [_make_sample_observation(1, 1), _make_sample_observation(1, 2), _make_sample_observation(1, 4)]
        resp = api_client.post(
            "/api/v1/predict",
            json={"dataset": "FD001", "unit_id": 1, "observations": obs},
        )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "MISSING_CYCLES"

    def test_rejects_short_history_not_starting_at_cycle_1(self, api_client: TestClient) -> None:
        obs = [_make_sample_observation(1, c) for c in range(10, 30)]
        resp = api_client.post(
            "/api/v1/predict",
            json={"dataset": "FD001", "unit_id": 1, "observations": obs},
        )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "INCOMPLETE_HISTORY"

    def test_rejects_endpoint_75_plus_with_fewer_than_75_observations(self, api_client: TestClient) -> None:
        obs = [_make_sample_observation(1, c) for c in range(30, 80)]  # 50 cycles ending at 79
        resp = api_client.post(
            "/api/v1/predict",
            json={"dataset": "FD001", "unit_id": 1, "observations": obs},
        )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "INCOMPLETE_HISTORY"

    def test_rejects_non_finite_json_inputs(self, api_client: TestClient) -> None:
        obs = _make_sample_observation(1, 1)
        obs["sensor_2"] = None  # missing / null
        resp = api_client.post(
            "/api/v1/predict",
            json={"dataset": "FD001", "unit_id": 1, "observations": [obs]},
        )
        assert resp.status_code == 422

        # Direct Pydantic schema check for NaN/Inf
        obs_inf = _make_sample_observation(1, 1)
        obs_inf["sensor_4"] = float("inf")
        with pytest.raises(ValueError):
            PredictionRequest(dataset="FD001", unit_id=1, observations=[obs_inf])  # type: ignore[list-item]

    def test_rejects_extra_forbidden_fields(self, api_client: TestClient) -> None:
        obs = _make_sample_observation(1, 1)
        obs["actual_rul_official"] = 99.0
        resp = api_client.post(
            "/api/v1/predict",
            json={"dataset": "FD001", "unit_id": 1, "observations": [obs]},
        )
        assert resp.status_code == 422

    def test_rejects_non_finite_engineered_features(self, api_client: _SyncASGITestClient) -> None:
        # Alternating +-1e308 is finite at input, but range (max - min) overflows to Inf
        obs = [
            _make_sample_observation(1, c, sensor_base=(1e308 if c % 2 == 1 else -1e308))
            for c in range(1, 6)
        ]
        resp = api_client.post(
            "/api/v1/predict",
            json={"dataset": "FD001", "unit_id": 1, "observations": obs},
        )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "NON_FINITE_FEATURES"

    def test_rejects_unsupported_regime_in_fd002_and_fd004(self, api_client: TestClient) -> None:
        # Cycle 2 switches into unsupported altitude/Mach combination
        obs = [
            _make_sample_observation(1, 1, op_setting_1=0.0, op_setting_2=0.0, op_setting_3=100.0),
            _make_sample_observation(1, 2, op_setting_1=15.0, op_setting_2=0.0, op_setting_3=75.0),
        ]
        for ds in ("FD002", "FD004"):
            resp = api_client.post(
                "/api/v1/predict",
                json={"dataset": ds, "unit_id": 1, "observations": obs},
            )
            assert resp.status_code == 422
            body = resp.json()
            assert body["error"]["code"] == "UNSUPPORTED_REGIME"
            assert "Cycle 2" in body["error"]["message"]

    def test_fd001_and_fd003_do_not_require_or_apply_regime_normalization(self, api_client: TestClient) -> None:
        obs = [
            _make_sample_observation(1, 1, op_setting_1=15.0, op_setting_2=0.0, op_setting_3=75.0),
            _make_sample_observation(1, 2, op_setting_1=15.0, op_setting_2=0.0, op_setting_3=75.0),
        ]
        for ds in ("FD001", "FD003"):
            resp = api_client.post(
                "/api/v1/predict",
                json={"dataset": ds, "unit_id": 1, "observations": obs},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["detected_endpoint_regime"] is None
            assert body["observations_used"] == 2

    def test_response_schema_and_no_ground_truth_leak(self, api_client: TestClient) -> None:
        obs = _build_fd001_unit1_observations()
        resp = api_client.post(
            "/api/v1/predict",
            json={"dataset": "FD001", "unit_id": 1, "observations": obs},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "actual_rul_official" not in body
        assert body["dataset"] == "FD001"
        assert body["unit_id"] == 1
        assert body["last_observed_cycle"] == 31
        assert body["observations_used"] == 31
        assert body["observations_submitted"] == 31
        assert body["model_family"] == "LightGBM"
        assert body["feature_configuration"] == "ALL_WINDOWS"
        assert body["feature_count"] == 670
        assert 0.0 <= body["final_postprocessed_output"] <= 150.0
        assert body["predicted_rul"] == body["final_postprocessed_output"]

    def test_postprocessing_target_cap_vs_nonnegative_only(self, api_client: TestClient) -> None:
        obs = [_make_sample_observation(1, c) for c in range(1, 11)]
        bundle_fd001 = inference_service.bundles["FD001"]
        bundle_fd003 = inference_service.bundles["FD003"]

        with patch.object(bundle_fd001.model, "predict", return_value=np.array([175.5])):
            r1 = api_client.post("/api/v1/predict", json={"dataset": "FD001", "unit_id": 1, "observations": obs})
            assert r1.status_code == 200
            b1 = r1.json()
            assert b1["raw_model_output"] == pytest.approx(175.5)
            assert b1["final_postprocessed_output"] == pytest.approx(150.0)

        with patch.object(bundle_fd003.model, "predict", return_value=np.array([175.5])):
            r3 = api_client.post("/api/v1/predict", json={"dataset": "FD003", "unit_id": 1, "observations": obs})
            assert r3.status_code == 200
            b3 = r3.json()
            assert b3["raw_model_output"] == pytest.approx(175.5)
            assert b3["final_postprocessed_output"] == pytest.approx(175.5)

        with patch.object(bundle_fd003.model, "predict", return_value=np.array([-12.3])):
            r3_neg = api_client.post("/api/v1/predict", json={"dataset": "FD003", "unit_id": 1, "observations": obs})
            assert r3_neg.status_code == 200
            b3_neg = r3_neg.json()
            assert b3_neg["raw_model_output"] == pytest.approx(-12.3)
            assert b3_neg["final_postprocessed_output"] == pytest.approx(0.0)


def _verify_parity_chunk(chunk_items: list[tuple[str, int]]) -> tuple[int, float, float, dict[str, int]]:
    """Run POST /api/v1/predict for a chunk of (subset, unit_id) pairs inside a worker process."""
    ref_df = pd.read_csv(Path("reports/phase5/final_test_predictions.csv"))
    subset_frames = {
        subset: pd.read_csv(
            RAW_DATA_DIR / f"test_{subset}.txt",
            sep=r"\s+",
            header=None,
            names=COLUMN_NAMES,
        )
        for subset in {s for s, _ in chunk_items}
    }

    verified = 0
    max_raw_diff = 0.0
    max_final_diff = 0.0
    counts: dict[str, int] = {}
    sliced_per_subset: dict[str, int] = {}

    with _SyncASGITestClient(app) as client:
        for subset, uid in chunk_items:
            udf = subset_frames[subset]
            udf = udf[udf["unit_id"] == uid].sort_values("cycle")
            all_obs = []
            for _, row in udf.iterrows():
                rec: dict[str, int | float] = {
                    "unit_id": int(row["unit_id"]),
                    "cycle": int(row["cycle"]),
                }
                for col in OP_SETTING_COLUMNS + SENSOR_COLUMNS:
                    rec[col] = float(row[col])
                all_obs.append(rec)

            resp = client.post(
                "/api/v1/predict",
                json={"dataset": subset, "unit_id": int(uid), "observations": all_obs},
            )
            assert resp.status_code == 200, f"Failed for {subset} unit {uid}: {resp.text}"
            pred_body = resp.json()

            ref_row = ref_df[(ref_df["dataset"] == subset) & (ref_df["unit_id"] == uid)].iloc[0]
            raw_diff = abs(pred_body["raw_model_output"] - float(ref_row["predicted_rul_raw"]))
            final_diff = abs(pred_body["final_postprocessed_output"] - float(ref_row["predicted_rul_final"]))
            max_raw_diff = max(max_raw_diff, raw_diff)
            max_final_diff = max(max_final_diff, final_diff)

            assert raw_diff < 1e-9, f"{subset} unit {uid} raw mismatch: {raw_diff}"
            assert final_diff < 1e-9, f"{subset} unit {uid} final mismatch: {final_diff}"
            assert pred_body["last_observed_cycle"] == int(ref_row["last_observed_cycle"])
            assert pred_body["observations_submitted"] == len(all_obs)
            assert pred_body["observations_used"] == len(all_obs)

            # Also verify trailing 75-cycle sliced input for a deterministic sample per dataset
            seen_sliced = sliced_per_subset.get(subset, 0)
            if len(all_obs) > MAX_TEMPORAL_WINDOW and seen_sliced < 10:
                resp_sliced = client.post(
                    "/api/v1/predict",
                    json={"dataset": subset, "unit_id": int(uid), "observations": all_obs[-MAX_TEMPORAL_WINDOW:]},
                )
                assert resp_sliced.status_code == 200
                sliced_body = resp_sliced.json()
                assert sliced_body["observations_used"] == MAX_TEMPORAL_WINDOW
                assert sliced_body["observations_submitted"] == MAX_TEMPORAL_WINDOW
                if subset in ("FD002", "FD004"):
                    assert abs(sliced_body["final_postprocessed_output"] - float(ref_row["predicted_rul_final"])) < 1e-9
                sliced_per_subset[subset] = seen_sliced + 1

            counts[subset] = counts.get(subset, 0) + 1
            verified += 1

    return verified, max_raw_diff, max_final_diff, counts


class TestOfficial707EngineParity:
    """Mandatory offline parity check against reports/phase5/final_test_predictions.csv."""

    def test_exact_parity_all_707_official_test_engines(self) -> None:
        ref_path = Path("reports/phase5/final_test_predictions.csv")
        assert ref_path.exists()
        ref_df = pd.read_csv(ref_path)

        expected_counts = {"FD001": 100, "FD002": 259, "FD003": 100, "FD004": 248}
        all_tasks: list[tuple[str, int]] = []
        for subset in AVAILABLE_SUBSETS:
            test_df = pd.read_csv(
                RAW_DATA_DIR / f"test_{subset}.txt",
                sep=r"\s+",
                header=None,
                names=COLUMN_NAMES,
            )
            sub_ref = ref_df[ref_df["dataset"] == subset]
            units = sorted(test_df["unit_id"].unique().tolist())
            assert len(units) == expected_counts[subset]
            assert len(sub_ref) == expected_counts[subset]
            all_tasks.extend((subset, int(uid)) for uid in units)

        assert len(all_tasks) == 707
        n_workers = min(4, os.cpu_count() or 1)
        chunks = [all_tasks[i::n_workers] for i in range(n_workers)]

        total_engines_verified = 0
        max_raw_diff = 0.0
        max_final_diff = 0.0
        verified_by_subset: dict[str, int] = {}

        if n_workers <= 1:
            results = [_verify_parity_chunk(all_tasks)]
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                results = list(pool.map(_verify_parity_chunk, chunks))

        for verified, chunk_raw, chunk_final, chunk_counts in results:
            total_engines_verified += verified
            max_raw_diff = max(max_raw_diff, chunk_raw)
            max_final_diff = max(max_final_diff, chunk_final)
            for k, v in chunk_counts.items():
                verified_by_subset[k] = verified_by_subset.get(k, 0) + v

        print(
            f"[Parity Summary] total={total_engines_verified}/707 "
            f"counts={verified_by_subset} max_raw_diff={max_raw_diff:.3e} max_final_diff={max_final_diff:.3e}",
            flush=True,
        )

        assert total_engines_verified == 707
        assert verified_by_subset == expected_counts
        assert max_raw_diff < 1e-9
        assert max_final_diff < 1e-9

    def test_unexpected_internal_error_hides_stack_trace(self) -> None:
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://testserver",
        )
        obs = [_make_sample_observation(1, c) for c in range(1, 5)]
        with patch.object(inference_service, "predict", side_effect=RuntimeError("SECRET_DB_OR_PATH_LEAK")):
            loop = asyncio.new_event_loop()
            try:
                resp = loop.run_until_complete(
                    client.post("/api/v1/predict", json={"dataset": "FD001", "unit_id": 1, "observations": obs})
                )
            finally:
                loop.run_until_complete(client.aclose())
                loop.close()
        assert resp.status_code == 500
        body = resp.json()
        assert body["error"]["code"] == "INTERNAL_SERVER_ERROR"
        assert "SECRET_DB_OR_PATH_LEAK" not in resp.text
        assert "Traceback" not in resp.text
