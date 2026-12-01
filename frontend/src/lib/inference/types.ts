/**
 * AeroRUL — Live Prediction Inference Types & State Contracts
 */

import { DatasetId } from '../data/types';

export interface CycleObservation {
  unit_id: number;
  cycle: number;
  op_setting_1: number;
  op_setting_2: number;
  op_setting_3: number;
  sensor_1: number;
  sensor_2: number;
  sensor_3: number;
  sensor_4: number;
  sensor_5: number;
  sensor_6: number;
  sensor_7: number;
  sensor_8: number;
  sensor_9: number;
  sensor_10: number;
  sensor_11: number;
  sensor_12: number;
  sensor_13: number;
  sensor_14: number;
  sensor_15: number;
  sensor_16: number;
  sensor_17: number;
  sensor_18: number;
  sensor_19: number;
  sensor_20: number;
  sensor_21: number;
}

export interface RegimeSpec {
  regime_key: string;
  op_setting_1: number;
  op_setting_2: number;
  op_setting_3: number;
  n_observations: number;
}

export interface ModelInfo {
  dataset: DatasetId;
  conditions: number;
  fault_modes: number;
  description: string;
  model_family: string;
  feature_configuration: string;
  feature_count: number;
  target_cap: string;
  output_constraint: string;
  needs_regime_normalization: boolean;
  max_temporal_window: number;
  supported_regimes: RegimeSpec[];
  frozen_timestamp: string;
}

export interface FieldSpecification {
  name: string;
  unit: string;
  type?: string;
  description?: string;
}

export interface ModelsApiResponse {
  status: 'ok';
  frozen_timestamp: string;
  models: Record<DatasetId, ModelInfo>;
  op_setting_specifications: Record<string, FieldSpecification>;
  sensor_specifications: Record<string, FieldSpecification>;
}

export interface HealthApiResponse {
  status: 'ok' | 'degraded';
  models_loaded: boolean;
  loaded_datasets: string[];
  expected_datasets: string[];
  timestamp: string;
  detail: string | null;
}

export interface PredictionRequestPayload {
  dataset: DatasetId;
  unit_id: number;
  observations: CycleObservation[];
}

export interface PredictionApiResponse {
  dataset: DatasetId;
  unit_id: number;
  predicted_rul: number;
  raw_model_output: number;
  final_postprocessed_output: number;
  last_observed_cycle: number;
  observations_used: number;
  observations_submitted: number;
  model_family: string;
  feature_configuration: string;
  feature_count: number;
  output_constraint: string;
  target_cap: string;
  inference_latency_ms: number;
  prediction_timestamp: string;
  detected_endpoint_regime: string | null;
  disclaimer: string;
}

export type ApiConnectionStatus = 'checking' | 'available' | 'unavailable';

export type PredictionStatus =
  | 'awaiting_input'
  | 'history_validated'
  | 'prediction_running'
  | 'prediction_completed'
  | 'prediction_failed';

export type HistoryValidationStatus =
  | 'empty'
  | 'invalid_engine'
  | 'invalid_values'
  | 'missing_measurements'
  | 'invalid_sequence'
  | 'unsupported_regime'
  | 'incomplete_history'
  | 'valid';

export interface HistoryValidationResult {
  isValid: boolean;
  status: HistoryValidationStatus;
  statusLabel: string;
  message: string;
  totalObservations: number;
  firstObservedCycle: number | null;
  lastObservedCycle: number | null;
  requiredWindowCount: number;
  consecutiveTailCount: number;
  usingLatestWindow: boolean;
  effectiveObservations: CycleObservation[];
}

export type CycleFieldKey =
  | 'cycle'
  | 'op_setting_1'
  | 'op_setting_2'
  | 'op_setting_3'
  | 'sensor_1'
  | 'sensor_2'
  | 'sensor_3'
  | 'sensor_4'
  | 'sensor_5'
  | 'sensor_6'
  | 'sensor_7'
  | 'sensor_8'
  | 'sensor_9'
  | 'sensor_10'
  | 'sensor_11'
  | 'sensor_12'
  | 'sensor_13'
  | 'sensor_14'
  | 'sensor_15'
  | 'sensor_16'
  | 'sensor_17'
  | 'sensor_18'
  | 'sensor_19'
  | 'sensor_20'
  | 'sensor_21';

export type CycleDraft = Record<CycleFieldKey, string>;

export interface CycleDraftValidation {
  isValid: boolean;
  fieldErrors: Partial<Record<CycleFieldKey, string>>;
  formErrors: string[];
  parsedObservation: CycleObservation | null;
  detectedRegime: {
    required: boolean;
    regimeKey: string | null;
    supported: boolean;
    matchedPreset: RegimeSpec | null;
  };
}
