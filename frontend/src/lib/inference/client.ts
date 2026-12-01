/**
 * AeroRUL — Live Inference HTTP Client
 *
 * Strictly connects to the real FastAPI inference backend.
 * Zero client-side approximations or mocked prediction fallbacks.
 */

import { DatasetId } from '../data/types';
import {
  CycleObservation,
  HealthApiResponse,
  ModelsApiResponse,
  PredictionApiResponse,
  PredictionRequestPayload,
} from './types';

export class InferenceApiError extends Error {
  public readonly statusCode: number;
  public readonly code: string;

  constructor(message: string, statusCode = 0, code = 'API_ERROR') {
    super(message);
    this.name = 'InferenceApiError';
    this.statusCode = statusCode;
    this.code = code;
  }
}

export function getInferenceApiBaseUrl(): string {
  const configured =
    typeof import.meta !== 'undefined' && import.meta.env
      ? (import.meta.env.VITE_API_BASE_URL as string | undefined)
      : undefined;
  if (configured && configured.trim()) {
    return configured.trim().replace(/\/+$/, '');
  }
  return '/api/v1';
}

async function parseErrorResponse(res: Response): Promise<InferenceApiError> {
  try {
    const body = await res.json();
    if (body?.error?.message) {
      return new InferenceApiError(
        String(body.error.message),
        res.status,
        String(body.error.code || `HTTP_${res.status}`)
      );
    }
    if (typeof body?.detail === 'string') {
      return new InferenceApiError(body.detail, res.status, `HTTP_${res.status}`);
    }
  } catch {
    // Non-JSON error body
  }
  return new InferenceApiError(
    `Inference service returned HTTP ${res.status}${res.statusText ? ` (${res.statusText})` : ''}.`,
    res.status,
    `HTTP_${res.status}`
  );
}

export async function checkApiHealth(baseUrl = getInferenceApiBaseUrl()): Promise<HealthApiResponse> {
  let res: Response;
  try {
    res = await fetch(`${baseUrl}/health`, {
      method: 'GET',
      headers: { Accept: 'application/json' },
    });
  } catch {
    throw new InferenceApiError(
      'Unable to reach the AeroRUL inference server. Start the FastAPI service (uvicorn api.main:app) and retry.',
      0,
      'API_UNAVAILABLE'
    );
  }

  if (!res.ok) {
    throw await parseErrorResponse(res);
  }

  return (await res.json()) as HealthApiResponse;
}

export async function fetchModelsMetadata(baseUrl = getInferenceApiBaseUrl()): Promise<ModelsApiResponse> {
  let res: Response;
  try {
    res = await fetch(`${baseUrl}/models`, {
      method: 'GET',
      headers: { Accept: 'application/json' },
    });
  } catch {
    throw new InferenceApiError(
      'Unable to load frozen model metadata from the inference backend.',
      0,
      'API_UNAVAILABLE'
    );
  }

  if (!res.ok) {
    throw await parseErrorResponse(res);
  }

  return (await res.json()) as ModelsApiResponse;
}

export async function submitLivePrediction(
  dataset: DatasetId,
  unitId: number,
  observations: CycleObservation[],
  baseUrl = getInferenceApiBaseUrl()
): Promise<PredictionApiResponse> {
  const payload: PredictionRequestPayload = {
    dataset,
    unit_id: unitId,
    observations,
  };

  let res: Response;
  try {
    res = await fetch(`${baseUrl}/predict`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json',
      },
      body: JSON.stringify(payload),
    });
  } catch {
    throw new InferenceApiError(
      'Network failure contacting inference API during prediction. Check that the backend server is running.',
      0,
      'API_UNAVAILABLE'
    );
  }

  if (!res.ok) {
    throw await parseErrorResponse(res);
  }

  return (await res.json()) as PredictionApiResponse;
}
