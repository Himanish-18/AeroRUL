/**
 * AeroRUL — Preliminary Frontend Validation & Regime Recognition
 *
 * Authoritative validation also executes on the FastAPI backend.
 * Zero prediction estimation or missing-cycle fabrication happens here.
 */

import {
  CycleDraft,
  CycleDraftValidation,
  CycleFieldKey,
  CycleObservation,
  HistoryValidationResult,
  ModelInfo,
} from './types';

export const MAX_TEMPORAL_WINDOW = 75;

export const OP_SETTING_KEYS: readonly CycleFieldKey[] = [
  'op_setting_1',
  'op_setting_2',
  'op_setting_3',
];

export const SENSOR_KEYS: readonly CycleFieldKey[] = Array.from(
  { length: 21 },
  (_, i) => `sensor_${i + 1}` as CycleFieldKey
);

export const ALL_MEASUREMENT_KEYS: readonly CycleFieldKey[] = [
  ...OP_SETTING_KEYS,
  ...SENSOR_KEYS,
];

const STRICT_POSITIVE_INT_REGEX = /^[1-9]\d*$/;
const STRICT_FLOAT_REGEX = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;

/**
 * Python/IEEE-754 round-half-to-even so frontend regime rounding matches numpy/pandas round(0) + 0.0.
 */
export function roundHalfToEvenZeroDecimals(value: number): number {
  if (!Number.isFinite(value)) return NaN;
  const floorVal = Math.floor(value);
  const diff = value - floorVal;
  let rounded: number;
  if (Math.abs(diff - 0.5) < 1e-12) {
    rounded = floorVal % 2 === 0 ? floorVal : floorVal + 1;
  } else {
    rounded = Math.round(value);
  }
  return rounded === 0 ? 0 : rounded;
}

function formatPyFloatZeroDecimals(n: number): string {
  const clean = n === 0 ? 0 : n;
  return Number.isInteger(clean) ? `${clean}.0` : `${clean}`;
}

/**
 * Build the exact canonical regime label key used in frozen norm_params.json files.
 */
export function computeRegimeKey(op1: number, op2: number, op3: number): string {
  const r1 = formatPyFloatZeroDecimals(roundHalfToEvenZeroDecimals(op1));
  const r2 = formatPyFloatZeroDecimals(roundHalfToEvenZeroDecimals(op2));
  const r3 = formatPyFloatZeroDecimals(roundHalfToEvenZeroDecimals(op3));
  return `regime_(${r1}, ${r2}, ${r3})`;
}

export function detectCycleRegime(
  op1: number,
  op2: number,
  op3: number,
  modelInfo: ModelInfo | null
): CycleDraftValidation['detectedRegime'] {
  if (!modelInfo || !modelInfo.needs_regime_normalization) {
    return {
      required: false,
      regimeKey: null,
      supported: true,
      matchedPreset: null,
    };
  }

  if (!Number.isFinite(op1) || !Number.isFinite(op2) || !Number.isFinite(op3)) {
    return {
      required: true,
      regimeKey: null,
      supported: false,
      matchedPreset: null,
    };
  }

  const regimeKey = computeRegimeKey(op1, op2, op3);
  const matched =
    modelInfo.supported_regimes.find((r) => r.regime_key === regimeKey) || null;
  return {
    required: true,
    regimeKey,
    supported: matched !== null,
    matchedPreset: matched,
  };
}

export function parseStrictPositiveInteger(raw: string): number | null {
  const trimmed = raw.trim();
  if (!STRICT_POSITIVE_INT_REGEX.test(trimmed)) return null;
  const num = Number(trimmed);
  return Number.isSafeInteger(num) && num >= 1 ? num : null;
}

export function parseStrictFiniteNumber(raw: string): number | null {
  const trimmed = raw.trim();
  if (!trimmed || !STRICT_FLOAT_REGEX.test(trimmed)) return null;
  const num = Number(trimmed);
  return Number.isFinite(num) ? num : null;
}

export function createEmptyCycleDraft(suggestedCycle = 1): CycleDraft {
  const draft: Partial<CycleDraft> = {
    cycle: String(suggestedCycle),
    op_setting_1: '',
    op_setting_2: '',
    op_setting_3: '',
  };
  for (const key of SENSOR_KEYS) {
    draft[key] = '';
  }
  return draft as CycleDraft;
}

export function observationToDraft(obs: CycleObservation): CycleDraft {
  const draft: Partial<CycleDraft> = {
    cycle: String(obs.cycle),
    op_setting_1: String(obs.op_setting_1),
    op_setting_2: String(obs.op_setting_2),
    op_setting_3: String(obs.op_setting_3),
  };
  for (const key of SENSOR_KEYS) {
    draft[key] = String(obs[key]);
  }
  return draft as CycleDraft;
}

export function getNextSuggestedCycle(history: CycleObservation[]): number {
  if (history.length === 0) return 1;
  let maxCycle = 0;
  for (const obs of history) {
    if (obs.cycle > maxCycle) maxCycle = obs.cycle;
  }
  return maxCycle + 1;
}

export function sortHistoryByCycle(history: CycleObservation[]): CycleObservation[] {
  return [...history].sort((a, b) => a.cycle - b.cycle);
}

/**
 * Validate the active cycle entry form before allowing Add Cycle or Save Changes.
 */
export function validateCycleDraft(
  draft: CycleDraft,
  engineId: number | null,
  existingHistory: CycleObservation[],
  modelInfo: ModelInfo | null,
  editingOriginalCycle: number | null
): CycleDraftValidation {
  const fieldErrors: Partial<Record<CycleFieldKey, string>> = {};
  const formErrors: string[] = [];

  if (engineId === null || !Number.isSafeInteger(engineId) || engineId < 1) {
    formErrors.push('Configure a valid positive integer Engine ID first.');
  }

  const parsedCycle = parseStrictPositiveInteger(draft.cycle || '');
  if (parsedCycle === null) {
    fieldErrors.cycle = 'Must be integer >= 1';
  } else {
    const duplicate = existingHistory.some(
      (obs) => obs.cycle === parsedCycle && obs.cycle !== editingOriginalCycle
    );
    if (duplicate) {
      fieldErrors.cycle = `Cycle ${parsedCycle} already exists`;
    }
  }

  const parsedMeasurements: Record<string, number> = {};
  for (const key of ALL_MEASUREMENT_KEYS) {
    const rawVal = draft[key] ?? '';
    if (!rawVal.trim()) {
      fieldErrors[key] = 'Required';
      continue;
    }
    const num = parseStrictFiniteNumber(rawVal);
    if (num === null) {
      fieldErrors[key] = 'Invalid finite number';
      continue;
    }
    parsedMeasurements[key] = num;
  }

  // Operating regime check when op_settings are valid numbers
  let detectedRegime: CycleDraftValidation['detectedRegime'] = {
    required: Boolean(modelInfo?.needs_regime_normalization),
    regimeKey: null,
    supported: !modelInfo?.needs_regime_normalization,
    matchedPreset: null,
  };

  if (
    parsedMeasurements.op_setting_1 !== undefined &&
    parsedMeasurements.op_setting_2 !== undefined &&
    parsedMeasurements.op_setting_3 !== undefined
  ) {
    detectedRegime = detectCycleRegime(
      parsedMeasurements.op_setting_1,
      parsedMeasurements.op_setting_2,
      parsedMeasurements.op_setting_3,
      modelInfo
    );

    if (detectedRegime.required && !detectedRegime.supported) {
      const supportedMsg = detectedRegime.regimeKey
        ? `Unsupported regime ${detectedRegime.regimeKey}`
        : 'Unsupported operating regime';
      fieldErrors.op_setting_1 = fieldErrors.op_setting_1 || supportedMsg;
      formErrors.push(
        `${supportedMsg} for ${modelInfo?.dataset}. Select a frozen preset or enter valid C-MAPSS operating settings.`
      );
    }
  }

  const isValid =
    formErrors.length === 0 &&
    Object.keys(fieldErrors).length === 0 &&
    parsedCycle !== null &&
    engineId !== null;

  let parsedObservation: CycleObservation | null = null;
  if (isValid && parsedCycle !== null && engineId !== null) {
    parsedObservation = {
      unit_id: engineId,
      cycle: parsedCycle,
      ...(parsedMeasurements as Omit<CycleObservation, 'unit_id' | 'cycle'>),
    };
  }

  return {
    isValid,
    fieldErrors,
    formErrors,
    parsedObservation,
    detectedRegime,
  };
}

/**
 * Validate complete engine observation history according to Section 6 & 7 rules.
 */
export function validateEngineHistory(
  history: CycleObservation[],
  engineId: number | null,
  modelInfo: ModelInfo | null
): HistoryValidationResult {
  if (engineId === null || !Number.isSafeInteger(engineId) || engineId < 1) {
    return {
      isValid: false,
      status: 'invalid_engine',
      statusLabel: 'Invalid numeric values',
      message: 'Engine ID must be a positive integer (>= 1).',
      totalObservations: history.length,
      firstObservedCycle: history[0]?.cycle ?? null,
      lastObservedCycle: history[history.length - 1]?.cycle ?? null,
      requiredWindowCount: MAX_TEMPORAL_WINDOW,
      consecutiveTailCount: 0,
      usingLatestWindow: false,
      effectiveObservations: [],
    };
  }

  if (history.length === 0) {
    return {
      isValid: false,
      status: 'empty',
      statusLabel: 'Incomplete history',
      message: 'No cycles recorded yet. Add at least cycle 1 (or 75 consecutive cycles for t >= 75).',
      totalObservations: 0,
      firstObservedCycle: null,
      lastObservedCycle: null,
      requiredWindowCount: 1,
      consecutiveTailCount: 0,
      usingLatestWindow: false,
      effectiveObservations: [],
    };
  }

  const sorted = sortHistoryByCycle(history);
  const firstCycle = sorted[0].cycle;
  const lastCycle = sorted[sorted.length - 1].cycle;

  // Verify measurements & unit_id consistency across every observation
  for (const obs of sorted) {
    if (!Number.isSafeInteger(obs.cycle) || obs.cycle < 1) {
      return {
        isValid: false,
        status: 'invalid_values',
        statusLabel: 'Invalid numeric values',
        message: `Invalid cycle identifier found: ${obs.cycle}. Cycles must be positive integers.`,
        totalObservations: sorted.length,
        firstObservedCycle: firstCycle,
        lastObservedCycle: lastCycle,
        requiredWindowCount: Math.min(lastCycle, MAX_TEMPORAL_WINDOW),
        consecutiveTailCount: 0,
        usingLatestWindow: false,
        effectiveObservations: [],
      };
    }

    if (obs.unit_id !== engineId) {
      return {
        isValid: false,
        status: 'invalid_sequence',
        statusLabel: 'Invalid cycle sequence',
        message: `Cycle ${obs.cycle} belongs to Engine #${obs.unit_id}, expected Engine #${engineId}.`,
        totalObservations: sorted.length,
        firstObservedCycle: firstCycle,
        lastObservedCycle: lastCycle,
        requiredWindowCount: Math.min(lastCycle, MAX_TEMPORAL_WINDOW),
        consecutiveTailCount: 0,
        usingLatestWindow: false,
        effectiveObservations: [],
      };
    }

    for (const key of ALL_MEASUREMENT_KEYS) {
      const val = obs[key];
      if (val === undefined || val === null) {
        return {
          isValid: false,
          status: 'missing_measurements',
          statusLabel: 'Missing measurements',
          message: `Cycle ${obs.cycle} is missing measurement ${key}.`,
          totalObservations: sorted.length,
          firstObservedCycle: firstCycle,
          lastObservedCycle: lastCycle,
          requiredWindowCount: Math.min(lastCycle, MAX_TEMPORAL_WINDOW),
          consecutiveTailCount: 0,
          usingLatestWindow: false,
          effectiveObservations: [],
        };
      }
      if (!Number.isFinite(val)) {
        return {
          isValid: false,
          status: 'invalid_values',
          statusLabel: 'Invalid numeric values',
          message: `Cycle ${obs.cycle} contains non-finite value in ${key}.`,
          totalObservations: sorted.length,
          firstObservedCycle: firstCycle,
          lastObservedCycle: lastCycle,
          requiredWindowCount: Math.min(lastCycle, MAX_TEMPORAL_WINDOW),
          consecutiveTailCount: 0,
          usingLatestWindow: false,
          effectiveObservations: [],
        };
      }
    }

    // Operating regime check on every observation for FD002/FD004
    if (modelInfo?.needs_regime_normalization) {
      const reg = detectCycleRegime(obs.op_setting_1, obs.op_setting_2, obs.op_setting_3, modelInfo);
      if (!reg.supported) {
        return {
          isValid: false,
          status: 'unsupported_regime',
          statusLabel: 'Unsupported operating regime',
          message: `Cycle ${obs.cycle} specifies unsupported regime ${reg.regimeKey || ''} for ${modelInfo.dataset}.`,
          totalObservations: sorted.length,
          firstObservedCycle: firstCycle,
          lastObservedCycle: lastCycle,
          requiredWindowCount: Math.min(lastCycle, MAX_TEMPORAL_WINDOW),
          consecutiveTailCount: 0,
          usingLatestWindow: false,
          effectiveObservations: [],
        };
      }
    }
  }

  // Check duplicate cycles & sequential gaps across full sorted history
  for (let i = 1; i < sorted.length; i++) {
    if (sorted[i].cycle === sorted[i - 1].cycle) {
      return {
        isValid: false,
        status: 'invalid_sequence',
        statusLabel: 'Invalid cycle sequence',
        message: `Duplicate cycle detected at cycle ${sorted[i].cycle}.`,
        totalObservations: sorted.length,
        firstObservedCycle: firstCycle,
        lastObservedCycle: lastCycle,
        requiredWindowCount: Math.min(lastCycle, MAX_TEMPORAL_WINDOW),
        consecutiveTailCount: 0,
        usingLatestWindow: false,
        effectiveObservations: [],
      };
    }
    if (sorted[i].cycle !== sorted[i - 1].cycle + 1) {
      return {
        isValid: false,
        status: 'invalid_sequence',
        statusLabel: 'Invalid cycle sequence',
        message: `Cycle gap detected between cycle ${sorted[i - 1].cycle} and cycle ${sorted[i].cycle}. Sequential consecutive cycles are required without fabrication.`,
        totalObservations: sorted.length,
        firstObservedCycle: firstCycle,
        lastObservedCycle: lastCycle,
        requiredWindowCount: Math.min(lastCycle, MAX_TEMPORAL_WINDOW),
        consecutiveTailCount: 0,
        usingLatestWindow: false,
        effectiveObservations: [],
      };
    }
  }

  // Calculate consecutive tail count ending at lastCycle
  let consecutiveTail = 1;
  for (let i = sorted.length - 1; i > 0; i--) {
    if (sorted[i].cycle === sorted[i - 1].cycle + 1) {
      consecutiveTail += 1;
    } else {
      break;
    }
  }

  // History Window Policy (Section 6)
  if (lastCycle < MAX_TEMPORAL_WINDOW) {
    if (firstCycle !== 1 || sorted.length !== lastCycle) {
      return {
        isValid: false,
        status: 'incomplete_history',
        statusLabel: 'Incomplete history',
        message: `For endpoint cycle ${lastCycle} (< ${MAX_TEMPORAL_WINDOW}), observations must start at cycle 1 through cycle ${lastCycle} (currently starts at cycle ${firstCycle}).`,
        totalObservations: sorted.length,
        firstObservedCycle: firstCycle,
        lastObservedCycle: lastCycle,
        requiredWindowCount: lastCycle,
        consecutiveTailCount: consecutiveTail,
        usingLatestWindow: false,
        effectiveObservations: [],
      };
    }

    return {
      isValid: true,
      status: 'valid',
      statusLabel: 'Valid history',
      message: `Valid sequential prefix (${sorted.length} consecutive cycles: 1 to ${lastCycle}) ready for causal partial-history inference.`,
      totalObservations: sorted.length,
      firstObservedCycle: firstCycle,
      lastObservedCycle: lastCycle,
      requiredWindowCount: lastCycle,
      consecutiveTailCount: consecutiveTail,
      usingLatestWindow: false,
      effectiveObservations: sorted,
    };
  }

  // Endpoint t >= 75 requires >= 75 consecutive cycles ending at lastCycle
  if (sorted.length < MAX_TEMPORAL_WINDOW) {
    return {
      isValid: false,
      status: 'incomplete_history',
      statusLabel: 'Incomplete history',
      message: `For endpoint cycle ${lastCycle} (>= ${MAX_TEMPORAL_WINDOW}), ${MAX_TEMPORAL_WINDOW} consecutive cycles ending at cycle ${lastCycle} are required (${sorted.length} / ${MAX_TEMPORAL_WINDOW} recorded).`,
      totalObservations: sorted.length,
      firstObservedCycle: firstCycle,
      lastObservedCycle: lastCycle,
      requiredWindowCount: MAX_TEMPORAL_WINDOW,
      consecutiveTailCount: consecutiveTail,
      usingLatestWindow: false,
      effectiveObservations: [],
    };
  }

  const effectiveObservations = sorted.slice(-MAX_TEMPORAL_WINDOW);
  const usingLatestWindow = sorted.length > MAX_TEMPORAL_WINDOW;
  const effStart = effectiveObservations[0].cycle;

  return {
    isValid: true,
    status: 'valid',
    statusLabel: 'Valid history',
    message: usingLatestWindow
      ? `Valid history (${sorted.length} cycles recorded; trailing ${MAX_TEMPORAL_WINDOW} cycles [${effStart}..${lastCycle}] will be sent for inference).`
      : `Valid full ${MAX_TEMPORAL_WINDOW}-cycle window (${effStart}..${lastCycle}) ready for inference.`,
    totalObservations: sorted.length,
    firstObservedCycle: firstCycle,
    lastObservedCycle: lastCycle,
    requiredWindowCount: MAX_TEMPORAL_WINDOW,
    consecutiveTailCount: Math.min(consecutiveTail, MAX_TEMPORAL_WINDOW),
    usingLatestWindow,
    effectiveObservations,
  };
}
