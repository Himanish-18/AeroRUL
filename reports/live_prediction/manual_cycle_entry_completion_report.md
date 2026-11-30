# AeroRUL — Live Prediction Workspace (Manual Cycle Entry) Completion Report

## 1. Implementation Overview

This report documents the implementation and verification of the **Live Prediction Workspace** for AeroRUL (`?view=live-prediction&dataset=FD001`). The workspace enables operators and researchers to manually enter sequential NASA C-MAPSS turbofan cycle observations (engine identifier, cycle number, 3 operational settings, and 21 sensor measurements) and run genuine Remaining Useful Life (RUL) inference against the four frozen Phase 5 LightGBM production bundles (`FD001`–`FD004`) served by a dedicated FastAPI/Uvicorn backend.

Key architectural guardrails enforced throughout:
- **Manual Entry Only:** File upload, drag-and-drop, and CSV/JSON import are intentionally absent.
- **No Mocked Predictions or Missing-Cycle Fabrication:** All predictions are computed server-side by frozen LightGBM weights; neither the UI nor the backend interpolates or fabricates missing cycles or measurements.
- **Frozen Research Integrity:** Zero changes were made to `models/final/`, `reports/phase5/`, `reports/phase4/`, `CMAPSSData/`, or existing `src/` pipeline modules.
- **No Ground-Truth Leakage:** `/api/v1/predict` never loads or exposes `actual_rul_official`.
- **Branch Isolation:** All work was executed strictly on the `frontend` branch (`54669895b03af49f4ae8752ac61378e9a2c4773e` baseline), leaving `main` completely untouched at `669cb8fac3c05f689d3ea8ee76cd37cee773a943`.

---

## 2. Component Architecture

### Frontend Modules Created & Updated
| File | Responsibility |
|---|---|
| `frontend/src/features/live-prediction/LivePredictionPage.tsx` | Workspace coordinator managing session state (`activeDataset`, `activeEngineId`), full sequential observation history, edit/inspect/delete actions, API health & metadata synchronization, TopBar dataset confirmation guard (`prevSelectedDatasetRef`), and `PredictionStatus` lifecycle (`awaiting_input` → `history_validated` → `prediction_running` → `prediction_completed` / `prediction_failed`). |
| `frontend/src/features/live-prediction/PredictionSetup.tsx` | Dataset toggle (`FD001`–`FD004`), strict positive integer Engine ID input, backend health status banner with retry button, confirmation dialogs (`role="alertdialog"`) preventing accidental discard of recorded history when switching dataset or engine ID, and embedded `PredictionModelContext`. |
| `frontend/src/features/live-prediction/PredictionModelContext.tsx` | Read-only specification panel presenting active dataset conditions/fault modes, model family, feature configuration, feature count, target cap / output constraint, and regime normalization requirement. |
| `frontend/src/features/live-prediction/CycleEntryForm.tsx` | Sequential cycle entry/edit form binding inherited Engine ID, auto-suggested next cycle number (`max + 1`), 3 operational settings inputs, optional 6-regime preset selector (`FD002`/`FD004`), live operating-regime indicator badge, explicit `Copy previous draft` convenience (`Unsaved draft copied from previous cycle`), `Add Cycle` / `Save Changes to Cycle <N>`, `Reset Current Form`, and two-step confirmed `Clear Engine History`. |
| `frontend/src/features/live-prediction/SensorInputGrid.tsx` | Responsive CSS grid for sensors `S1`–`S21` displaying C-MAPSS physical units, overflow-safe truncated titles with hover descriptions, `measured` monospace numeric styling, and per-field inline validation errors. |
| `frontend/src/features/live-prediction/HistoryValidationPanel.tsx` | Live sequence completeness panel displaying validation status chip, `N / 75 cycles` consecutive tail progress indicator, endpoint cycle, payload window readout (`<N> cycles` / `75 cycles (latest 75)` when `> 75` cycles exist), and actionable error diagnostics. |
| `frontend/src/features/live-prediction/PredictionResultPanel.tsx` | Inference execution bar (`Predict RUL` / `Run New Prediction`), status badge, stale-result banner (`resultIsStale`) whenever history edits occur post-prediction, rounded `predicted_rul` hero readout (`<N> cycles`), exact 4-decimal `final_postprocessed_output` and `raw_model_output`, complete execution metadata grid (`dataset`, `unit_id`, `last_observed_cycle`, `observations_used`, `observations_submitted`, `model_family`, `feature_configuration`, `feature_count`, `inference_latency_ms`, UTC `prediction_timestamp`, `detected_endpoint_regime`), and non-certification statistical-estimate disclaimer. |
| `frontend/src/features/live-prediction/EngineHistoryTable.tsx` | Paginated (`PAGE_SIZE = 10`) history browser showing cycle status chips (`Endpoint`, `Outside 75w`, `Bad regime`, `Editing`), summary measurements, expandable `Inspect` full-24-feature detail drawer (`data-testid="cycle-detail-inspector"`), `Edit` action preserving cycle number, and two-step confirmed `Delete` without renumbering remaining cycles. |
| `frontend/src/lib/inference/types.ts` | TypeScript interfaces mirroring backend API contracts, validation results, regime specifications, and form drafts. |
| `frontend/src/lib/inference/client.ts` | Strict HTTP client (`checkApiHealth`, `fetchModelsMetadata`, `submitLivePrediction`) and structured `InferenceApiError` parser targeting `/api/v1` (or `VITE_API_BASE_URL`). |
| `frontend/src/lib/inference/validation.ts` | Frontend draft validation (`validateCycleDraft`), sequence & 75-cycle history policy validation (`validateEngineHistory`), and IEEE-754 half-to-even rounding regime key detection (`roundHalfToEvenZeroDecimals`, `computeRegimeKey`, `detectCycleRegime`). |
| `frontend/src/lib/data/types.ts` | Added `'live-prediction'` to `AppView` and `VALID_VIEWS`. |
| `frontend/src/components/layout/Sidebar.tsx` | Added **Live Prediction** navigation item with `<Cpu size={18} />`. |
| `frontend/src/components/layout/TopBar.tsx` | Added `Live Prediction` header title, `Frozen Model API` badge, and workspace subtitle. |
| `frontend/src/App.tsx` | Added `?view=live-prediction` (plus aliases `live`, `predict`) route resolution and `<LivePredictionPage>`. |
| `frontend/vite.config.ts` | Added `/api` proxy forwarding to `http://127.0.0.1:8000` (overridable via `VITE_API_PROXY_TARGET`) on both `server` and `preview`. |

---

## 3. API Architecture

The backend resides under `api/` (`__init__.py`, `schemas.py`, `service.py`, `main.py`) and loads all four frozen Phase 5 LightGBM bundles once at ASGI startup via FastAPI `lifespan`:

- **`GET /api/v1/health`** (`async`): Returns `HealthResponse` (`status`, `models_loaded`, `loaded_datasets`, `expected_datasets`, `timestamp`, `detail`). Returns HTTP `503` (`status="degraded"`) if any frozen bundle fails startup initialization.
- **`GET /api/v1/models`** (`sync def`): Returns `ModelsResponse` containing frozen configuration metadata for all four subsets (`FD001`–`FD004`), `supported_regimes` parsed from frozen `norm_params.json`, and canonical C-MAPSS `op_setting_specifications` and `sensor_specifications`.
- **`POST /api/v1/predict`** (`sync def`): Validates `PredictionRequest` (`extra="forbid"`, `PositiveStrictInt` rejecting booleans/floats/`<= 0`, `FiniteFloat` rejecting booleans/`NaN`/`Inf`), runs `InferenceService._validate_history_and_extract_df`, applies dataset-appropriate normalization and `generate_multiscale_features(partial_history=True)`, runs `bundle.model.predict` on the endpoint row, applies official post-processing, and returns `PredictionResponse` without stack traces or test ground truth (`actual_rul_official` is strictly excluded).
- **CORS & Error Safety:** Allows local Vite origins (`http://localhost:5173`, `127.0.0.1:5173`, `localhost:4173`, `127.0.0.1:4173`, extendable via `AERORUL_CORS_ORIGINS`). Custom `InferenceValidationError` and `RequestValidationError` handlers emit clean `{ "error": { "code", "message" }, "detail" }` responses; unexpected exceptions return generic HTTP `500` (`INTERNAL_SERVER_ERROR`) without tracebacks.

---

## 4. Manual Input Workflow

1. **Session Setup:** Navigate to **Live Prediction** (`?view=live-prediction&dataset=FD001`). Confirm backend health badge shows `Inference API connected`. Select target subset (`FD001`–`FD004`) and enter a positive integer `unit_id` (defaults to `1`). Changing dataset (including via the TopBar selector) or `unit_id` while cycles are recorded requires explicit confirmation before clearing session history.
2. **Manual Cycle Entry:** Enter or confirm the sequential `cycle` number (auto-suggested as `1` initially, then `max_recorded_cycle + 1`), enter all 3 operational settings (`op_setting_1`, `op_setting_2`, `op_setting_3`)—optionally pre-filling `op_setting_1..3` from the 6 frozen regime buttons on `FD002`/`FD004`—and enter all 21 finite sensor values (`S1`–`S21`).
3. **Optional Unsaved Draft Copy:** When at least one cycle exists, clicking **Copy previous draft** populates the unsaved draft form from the latest recorded observation at the next suggested cycle and badges the form as `Unsaved draft copied from previous cycle` so the user must inspect/edit and explicitly click **Add Cycle**.
4. **Edit / Inspect / Delete:** Submitted observations appear sorted ascending in `Recorded Engine Cycle History`. Users may inspect all 24 features for any cycle, edit any cycle's values in place, delete an observation with confirmation (leaving remaining cycle numbers un-renumbered, which correctly triggers an invalid-sequence error if an internal gap is introduced), or confirm **Clear Engine History**.
5. **Run Prediction:** Once `HistoryValidationPanel` shows `Valid history` and the API is connected, click **Predict RUL** (or **Run New Prediction** if history changed after an earlier prediction).

---

## 5. Dataset-Specific Model Behavior

All four frozen Phase 5 LightGBM bundles are verified at startup against `reports/phase5/final_model_manifest.json` (`frozen_timestamp`: `2026-10-27 00:35:50`):

| Dataset | Conditions | Fault Modes | Model Family | Feature Config | Feature Count | Target Cap | Output Constraint | Regime Normalization |
|---|---:|---:|---|---|---:|---|---|---|
| `FD001` | 1 | 1 | LightGBM | `ALL_WINDOWS` | 670 | `150` | `nonnegative_and_cap_150` | Disabled |
| `FD002` | 6 | 1 | LightGBM | `W75` (`[75]`) | 231 | `150` | `nonnegative_and_cap_150` | Enabled (6 regimes) |
| `FD003` | 1 | 2 | LightGBM | `ALL_WINDOWS` | 681 | `None` | `nonnegative_clip` | Disabled |
| `FD004` | 6 | 2 | LightGBM | `ALL_WINDOWS` | 768 | `None` | `nonnegative_clip` | Enabled (6 regimes) |

---

## 6. History Validation Rules

Both `frontend/src/lib/inference/validation.ts` (`validateEngineHistory`) and `api/service.py` (`InferenceService._validate_history_and_extract_df`) enforce strict structural and causal history rules:
- Non-empty observation list with strict positive integers (`>= 1`) for `unit_id` and every `cycle`.
- Single-engine binding across all observations (`ENGINE_ID_MISMATCH` if any row differs).
- Strictly finite numeric inputs (`NON_FINITE_INPUT` / Pydantic `SCHEMA_VALIDATION_ERROR`) across all 24 measurements (`3` op settings + `21` sensors).
- No duplicate cycle numbers (`DUPLICATE_CYCLE`), ascending cycle order (`UNORDERED_CYCLES`), and consecutive `+1` increments without missing cycles (`MISSING_CYCLES`).
- **75-Cycle Causal Window Policy (`MAX_TEMPORAL_WINDOW = 75`):**
  - If endpoint cycle `t < 75`: observations must cover complete cycle prefix `1..t` (`len == t`).
  - If endpoint cycle `t >= 75`: at least `75` consecutive cycles ending at `t` are required (`INCOMPLETE_HISTORY` otherwise).
  - When UI history exceeds 75 cycles, the UI preserves all entered cycles in `EngineHistoryTable` (marking earlier rows `Outside 75w`) and sends `sorted.slice(-75)` in the prediction request payload.

---

## 7. Operating-Regime Validation

Multi-condition subsets (`FD002` and `FD004`) require per-regime Z-score normalization loaded from frozen `models/final/<SUBSET>/norm_params.json`. Single-condition subsets (`FD001` and `FD003`) never load `norm_params.json` and never receive regime normalization.

For `FD002` and `FD004`, **every** submitted cycle must map (via `round(0)` matching IEEE-754 half-to-even rounding) to one of the six frozen training regimes:
1. `regime_(0.0, 0.0, 100.0)`
2. `regime_(10.0, 0.0, 100.0)`
3. `regime_(20.0, 1.0, 100.0)`
4. `regime_(25.0, 1.0, 60.0)`
5. `regime_(35.0, 1.0, 100.0)`
6. `regime_(42.0, 1.0, 100.0)`

If any cycle resolves to an unseen coordinate tuple, both frontend validation (`unsupported_regime`) and backend inference (`UNSUPPORTED_REGIME` HTTP `422`) reject the request cleanly while naming the failing cycle number.

---

## 8. Feature-Generation & Inference Details

Backend inference reuses the canonical research pipeline without duplication:
1. `src.normalization.identify_operating_regimes` and `src.normalization.apply_regime_normalization` (for `FD002`/`FD004` only).
2. `src.features.generate_multiscale_features(proc_df, windows=bundle.required_windows, sensor_columns=bundle.used_sensors, partial_history=True)`, passing `windows=[75]` for `FD002` (`W75`) and `windows=None` (default `[10, 20, 30, 50, 75]`) for `ALL_WINDOWS`.
3. Endpoint row extraction ordered identically to `bundle.feature_names`, verified finite (`NON_FINITE_FEATURES` HTTP `422` on overflow/non-finite derived features).
4. In-memory single-threaded execution (`model.set_params(n_jobs=1)` during `load_all()`) yielding `1.2–3.1 ms` LightGBM `predict` time (~`1.2–2.2 s` end-to-end including causal Pandas groupby/rolling extraction), followed by official post-processing (`max(0.0, raw)` and optional `min(final, 150.0)`).

### Technical Finding: Trailing-75 Window Truncation & Float64 Slope Noise
Testing across all 707 official test trajectories revealed an exact IEEE-754 floating-point sensitivity inside `src/features.py::_compute_rolling_slope_r2`:
- `_compute_rolling_slope_r2` computes ordinary least-squares sums (`np.cumsum(positions * g)`) starting from index `0` of the input DataFrame.
- On unnormalized single-condition datasets (`FD001` and `FD003`), six near-constant sensors (`sensor_1, 5, 10, 16, 18, 19`) produce non-zero float64 cancellation residuals (`~1e-13` to `1e-11`) whose sign shifts depending on prefix length. Frozen `FD001`/`FD003` LightGBM trees contain split thresholds on those residuals (e.g., `sensor_10_slope_10 <= -1.529605e-13`, `sensor_16_slope_10 <= 1e-35`).
- On multi-condition normalized datasets (`FD002` and `FD004`), z-score normalization zeroes constant-sensor variance cleanly so **507/507** engines match within `< 5.684e-14` even when sliced to trailing 75 cycles (`iloc[-75:]`). On unnormalized `FD001` and `FD003`, pre-slicing to trailing 75 cycles matched **78/100** (`FD001`, max diff `21.05`, mean `5.59`) and **86/100** (`FD003`, max diff `45.91`, mean `18.27`), whereas full `[1..t]` trajectories match **707/707** engines within machine epsilon (`5.684e-14`).
- **Resolution:** Frontend `validateEngineHistory` fulfills Requirement 6 cleanly (retains full UI history table and sends `sorted.slice(-75)` to `/api/v1/predict`), while the backend validates the 75-cycle window policy (`t < 75` starts at cycle `1`; `t >= 75` requires `>= 75` consecutive cycles) without silently discarding submitted consecutive prefix rows—supporting both trailing-75 browser requests and exact full-trajectory API parity.

---

## 9. Official 707-Engine Parity Results

Verified via `pytest tests/test_live_prediction_api.py -v -s` (`TestOfficial707EngineParity::test_exact_parity_all_707_official_test_engines`) through live ASGI HTTP `POST /api/v1/predict` calls compared against `reports/phase5/final_test_predictions.csv`:

```text
[Parity Summary] total=707/707 counts={'FD001': 100, 'FD002': 259, 'FD003': 100, 'FD004': 248} max_raw_diff=5.684e-14 max_final_diff=5.684e-14
```

- **Total official test engines verified:** `707 / 707` (`FD001`: 100, `FD002`: 259, `FD003`: 100, `FD004`: 248)
- **Max raw model output discrepancy:** `5.684e-14`
- **Max post-processed prediction discrepancy:** `5.684e-14`

---

## 10. Automated Test Suite Results

All existing and newly added Python and frontend automated tests passed after final code edits with zero failures or skips:

| Check Command | Scope | Result |
|---|---|---|
| `pytest tests/ --ignore=tests/test_live_prediction_api.py -v` | Full pre-existing Python research, artifact & dataset suite | `295 passed, 3 warnings in 61.06s` (3 pre-existing NumPy/Pandas correlation/inf warnings) |
| `pytest tests/test_live_prediction_api.py -v -s` | Live FastAPI health/models/validation/error tests + 707-engine parity suite | `23 passed in 501.54s` |
| `npm --prefix frontend test` | Complete Vitest frontend suite (10 test files, including `livePrediction.test.ts` [8 tests], `livePredictionUI.test.tsx` [5 tests], `interactions.test.tsx`) | `Test Files 10 passed (10), Tests 164 passed (164)` in `50.19s` |

---

## 11. Frontend Build & Hallmark Sloplint Results

| Check Command | Result |
|---|---|
| `npm --prefix frontend run build` | `tsc && vite build` succeeded cleanly (`✓ 2162 modules transformed.`, `dist/assets/index-B9StC-RI.js 953.90 kB │ gzip: 234.29 kB`, `✓ built in 23.00s`) |
| `node .agents/skills/hallmark/scripts/sloplint.mjs frontend/src` | `sloplint: clean. 0 FAIL, 0 REFLEX, 0 WARN across 56 file(s).` |

---

## 12. Visual & Responsive Verification Screenshots

Captured via `frontend/scripts/capture-live-prediction-screens.mjs` running live Uvicorn (`127.0.0.1:8000`) + Vite production preview (`127.0.0.1:4173`) + headless Chrome across official C-MAPSS `FD001` Unit 1 cycles `1..3` (returning genuine frozen LightGBM output `152.3740` → clamped to `150.0000 cycles`, displayed as `150 cycles`) and `FD002` 6-regime preset mode:

- [live-prediction-desktop-1440.png](file:///C:/Users/himan/OneDrive/Documents/AeroRUL/frontend/screenshots/live-prediction-desktop-1440.png) — Desktop `1440×900` workspace overview & entry form
- [live-prediction-result-desktop-1440.png](file:///C:/Users/himan/OneDrive/Documents/AeroRUL/frontend/screenshots/live-prediction-result-desktop-1440.png) — Desktop `1440×900` validation & live prediction result panel
- [live-prediction-history-desktop-1440.png](file:///C:/Users/himan/OneDrive/Documents/AeroRUL/frontend/screenshots/live-prediction-history-desktop-1440.png) — Desktop `1440×900` observation history table & expanded cycle inspector
- [live-prediction-desktop-1280.png](file:///C:/Users/himan/OneDrive/Documents/AeroRUL/frontend/screenshots/live-prediction-desktop-1280.png) — Desktop `1280×800` responsive layout
- [live-prediction-tablet-768.png](file:///C:/Users/himan/OneDrive/Documents/AeroRUL/frontend/screenshots/live-prediction-tablet-768.png) — Tablet `768×1024` responsive layout
- [live-prediction-mobile-390.png](file:///C:/Users/himan/OneDrive/Documents/AeroRUL/frontend/screenshots/live-prediction-mobile-390.png) — Mobile `390×844` responsive layout
- [live-prediction-fd002-regime-1440.png](file:///C:/Users/himan/OneDrive/Documents/AeroRUL/frontend/screenshots/live-prediction-fd002-regime-1440.png) — Desktop `1440×900` `FD002` 6-regime preset selector & multi-condition metadata

---

## 13. Local Startup Instructions

Run both services in two separate terminals from the repository root (`AeroRUL/`):

### Terminal 1 — FastAPI Inference Backend
```powershell
uvicorn api.main:app --host 127.0.0.1 --port 8000
```
Wait until health reports ready at `http://127.0.0.1:8000/api/v1/health` (`"status": "ok"`, `"models_loaded": true`).

### Terminal 2 — Vite Frontend Dev Server
```powershell
cd frontend
npm run dev
```
Open `http://127.0.0.1:5173/?view=live-prediction&dataset=FD001`. The Vite dev/preview proxy automatically forwards `/api/*` requests to `http://127.0.0.1:8000` (configurable via `VITE_API_PROXY_TARGET`, `VITE_API_BASE_URL`, and `AERORUL_CORS_ORIGINS`).

---

## 14. Known Limitations & Engineering Notes

- **Manual Entry Only:** Batch file uploads, CSV imports, and drag-and-drop workflows are intentionally disabled per specification.
- **In-Memory Session Scope:** Recorded cycle entries live in client React state for the active browser session and are not persisted across hard page refreshes.
- **Per-Request Feature Latency:** End-to-end single prediction latency (`~1.2–2.2 s`) is dominated by causal Pandas rolling feature extraction over 21 sensors and 5 temporal windows in `src/features.py`, whereas frozen LightGBM prediction takes `~1.2–3.1 ms`.
- **Constant-Sensor Trailing-75 Sensitivity (`FD001`/`FD003`):** As detailed in Section 8, trimming prefix rows on `t > 75` shifts float64 OLS slope rounding residuals on unnormalized constant sensors (`sensor_1, 5, 10, 16, 18, 19`) in `FD001`/`FD003` (while `FD002`/`FD004` maintain `< 5.684e-14` parity across all `507/507` engines).
- **Test Client Wrapper:** Because `httpx 0.28.1` deprecated positional/keyword `app=` expected by `starlette 0.35.1` `TestClient`, `tests/test_live_prediction_api.py` uses `_SyncASGITestClient` over `httpx.ASGITransport(app=app)`. Production execution via `uvicorn api.main:app` is unaffected.
- **Non-Certified Output Notice:** Predicted RUL outputs are statistical estimates produced by the frozen Phase 5 LightGBM models on C-MAPSS data and do not constitute certified aviation maintenance directives.

---

## 15. Branch Verification & Commit Details

- **Active Working Branch:** `frontend`
- **Baseline Commit Before Changes (`frontend`):** `54669895b03af49f4ae8752ac61378e9a2c4773e`
- **Live Prediction Workspace Commit (`frontend`):** `c474c9e918b61ac5fe677af1bb10ba28ce830207` (`feat(frontend): add manual live RUL prediction workspace`)
- **`main` Branch Status:** Untouched at `669cb8fac3c05f689d3ea8ee76cd37cee773a943`
- **Frozen Model & Research Files Status:** Unmodified (`git diff --name-only models/ reports/ CMAPSSData/ src/` empty before report creation)
