/**
 * AeroRUL — Live Prediction Unit & Validation Regression Tests
 */

import { describe, expect, it } from 'vitest';
import {
  computeRegimeKey,
  createEmptyCycleDraft,
  detectCycleRegime,
  getNextSuggestedCycle,
  observationToDraft,
  roundHalfToEvenZeroDecimals,
  sortHistoryByCycle,
  validateCycleDraft,
  validateEngineHistory,
} from '../src/lib/inference/validation';
import { CycleObservation, ModelInfo } from '../src/lib/inference/types';

const FD001_MODEL: ModelInfo = {
  dataset: 'FD001',
  conditions: 1,
  fault_modes: 1,
  description: 'ONE condition (Sea Level), ONE fault mode',
  model_family: 'LightGBM',
  feature_configuration: 'ALL_WINDOWS',
  feature_count: 670,
  target_cap: '150',
  output_constraint: 'nonnegative_and_cap_150',
  needs_regime_normalization: false,
  max_temporal_window: 75,
  supported_regimes: [],
  frozen_timestamp: '2026-10-27 00:35:50',
};

const FD002_MODEL: ModelInfo = {
  dataset: 'FD002',
  conditions: 6,
  fault_modes: 1,
  description: 'SIX conditions, ONE fault mode',
  model_family: 'LightGBM',
  feature_configuration: 'W75',
  feature_count: 231,
  target_cap: '150',
  output_constraint: 'nonnegative_and_cap_150',
  needs_regime_normalization: true,
  max_temporal_window: 75,
  supported_regimes: [
    { regime_key: 'regime_(0.0, 0.0, 100.0)', op_setting_1: 0, op_setting_2: 0, op_setting_3: 100, n_observations: 8044 },
    { regime_key: 'regime_(10.0, 0.0, 100.0)', op_setting_1: 10, op_setting_2: 0, op_setting_3: 100, n_observations: 8096 },
    { regime_key: 'regime_(20.0, 1.0, 100.0)', op_setting_1: 20, op_setting_2: 1, op_setting_3: 100, n_observations: 8122 },
    { regime_key: 'regime_(25.0, 1.0, 60.0)', op_setting_1: 25, op_setting_2: 1, op_setting_3: 60, n_observations: 8002 },
    { regime_key: 'regime_(35.0, 1.0, 100.0)', op_setting_1: 35, op_setting_2: 1, op_setting_3: 100, n_observations: 8037 },
    { regime_key: 'regime_(42.0, 1.0, 100.0)', op_setting_1: 42, op_setting_2: 1, op_setting_3: 100, n_observations: 13458 },
  ],
  frozen_timestamp: '2026-10-27 00:35:50',
};

function makeObs(
  cycle: number,
  unitId = 1,
  op1 = 0.0,
  op2 = 0.0,
  op3 = 100.0
): CycleObservation {
  const obs: Record<string, number> = {
    unit_id: unitId,
    cycle,
    op_setting_1: op1,
    op_setting_2: op2,
    op_setting_3: op3,
  };
  for (let s = 1; s <= 21; s++) {
    obs[`sensor_${s}`] = 500 + s * 0.25 + cycle * 0.05;
  }
  return obs as unknown as CycleObservation;
}

describe('Live Prediction Validation & Regime Detection', () => {
  it('computes next sequential cycle suggestion cleanly', () => {
    expect(getNextSuggestedCycle([])).toBe(1);
    expect(getNextSuggestedCycle([makeObs(1)])).toBe(2);
    expect(getNextSuggestedCycle([makeObs(1), makeObs(2), makeObs(3)])).toBe(4);
  });

  it('matches Python IEEE-754 round-half-to-even regime keys', () => {
    expect(roundHalfToEvenZeroDecimals(0.5)).toBe(0);
    expect(roundHalfToEvenZeroDecimals(1.5)).toBe(2);
    expect(roundHalfToEvenZeroDecimals(-0.0007)).toBe(0);
    expect(computeRegimeKey(35.0023, 0.8401, 100.0)).toBe('regime_(35.0, 1.0, 100.0)');
    expect(computeRegimeKey(-0.0007, 0.0002, 100.0)).toBe('regime_(0.0, 0.0, 100.0)');
  });

  it('detects supported vs unsupported regimes for FD002 and leaves FD001 unnormalized', () => {
    const fd1Reg = detectCycleRegime(15.0, 0.0, 75.0, FD001_MODEL);
    expect(fd1Reg.required).toBe(false);
    expect(fd1Reg.supported).toBe(true);
    expect(fd1Reg.regimeKey).toBeNull();

    const fd2Ok = detectCycleRegime(25.003, 0.62, 60.0, FD002_MODEL);
    expect(fd2Ok.required).toBe(true);
    expect(fd2Ok.supported).toBe(true);
    expect(fd2Ok.regimeKey).toBe('regime_(25.0, 1.0, 60.0)');

    const fd2Bad = detectCycleRegime(15.0, 0.0, 75.0, FD002_MODEL);
    expect(fd2Bad.required).toBe(true);
    expect(fd2Bad.supported).toBe(false);
    expect(fd2Bad.regimeKey).toBe('regime_(15.0, 0.0, 75.0)');
  });

  it('rejects duplicate cycles, missing measurements, and non-finite inputs in draft form', () => {
    const existing = [makeObs(1), makeObs(2)];
    const validDraft = observationToDraft(makeObs(3));

    const okResult = validateCycleDraft(validDraft, 1, existing, FD001_MODEL, null);
    expect(okResult.isValid).toBe(true);
    expect(okResult.parsedObservation?.cycle).toBe(3);

    // Duplicate cycle rejected when adding
    const dupDraft = observationToDraft(makeObs(2));
    const dupResult = validateCycleDraft(dupDraft, 1, existing, FD001_MODEL, null);
    expect(dupResult.isValid).toBe(false);
    expect(dupResult.fieldErrors.cycle).toMatch(/already exists/i);

    // Same cycle allowed when editing cycle 2 itself
    const editSelfResult = validateCycleDraft(dupDraft, 1, existing, FD001_MODEL, 2);
    expect(editSelfResult.isValid).toBe(true);

    // Missing sensor rejected
    const missingDraft = { ...validDraft, sensor_11: '' };
    const missingRes = validateCycleDraft(missingDraft, 1, existing, FD001_MODEL, null);
    expect(missingRes.isValid).toBe(false);
    expect(missingRes.fieldErrors.sensor_11).toBe('Required');

    // Non-finite text rejected
    const nanDraft = { ...validDraft, sensor_4: 'NaN' };
    const nanRes = validateCycleDraft(nanDraft, 1, existing, FD001_MODEL, null);
    expect(nanRes.isValid).toBe(false);
    expect(nanRes.fieldErrors.sensor_4).toBe('Invalid finite number');
  });

  it('enforces the 75-cycle history window policy accurately', () => {
    // Empty history
    expect(validateEngineHistory([], 1, FD001_MODEL).isValid).toBe(false);

    // Short prefix 1..10 is valid (t < 75 starting at 1)
    const prefix10 = Array.from({ length: 10 }, (_, i) => makeObs(i + 1));
    const res10 = validateEngineHistory(prefix10, 1, FD001_MODEL);
    expect(res10.isValid).toBe(true);
    expect(res10.effectiveObservations).toHaveLength(10);
    expect(res10.usingLatestWindow).toBe(false);

    // Arbitrary start 10..30 (t < 75) is invalid
    const badStart = Array.from({ length: 21 }, (_, i) => makeObs(i + 10));
    const resBadStart = validateEngineHistory(badStart, 1, FD001_MODEL);
    expect(resBadStart.isValid).toBe(false);
    expect(resBadStart.status).toBe('incomplete_history');

    // Sequence gap (1, 2, 4) rejected
    const gap = [makeObs(1), makeObs(2), makeObs(4)];
    const resGap = validateEngineHistory(gap, 1, FD001_MODEL);
    expect(resGap.isValid).toBe(false);
    expect(resGap.status).toBe('invalid_sequence');

    // Endpoint 90 with only 50 consecutive cycles (41..90) is incomplete (< 75)
    const shortTail = Array.from({ length: 50 }, (_, i) => makeObs(i + 41));
    const resShortTail = validateEngineHistory(shortTail, 1, FD001_MODEL);
    expect(resShortTail.isValid).toBe(false);
    expect(resShortTail.status).toBe('incomplete_history');

    // Endpoint 90 with 75 consecutive cycles (16..90) is valid
    const exactTail = Array.from({ length: 75 }, (_, i) => makeObs(i + 16));
    const resExactTail = validateEngineHistory(exactTail, 1, FD001_MODEL);
    expect(resExactTail.isValid).toBe(true);
    expect(resExactTail.effectiveObservations).toHaveLength(75);
    expect(resExactTail.usingLatestWindow).toBe(false);

    // 100 observations (1..100): UI retains 100, slices latest 75 (26..100) for backend payload
    const full100 = Array.from({ length: 100 }, (_, i) => makeObs(i + 1));
    const res100 = validateEngineHistory(full100, 1, FD001_MODEL);
    expect(res100.isValid).toBe(true);
    expect(res100.totalObservations).toBe(100);
    expect(res100.usingLatestWindow).toBe(true);
    expect(res100.effectiveObservations).toHaveLength(75);
    expect(res100.effectiveObservations[0].cycle).toBe(26);
    expect(res100.effectiveObservations[74].cycle).toBe(100);
  });

  it('rejects history if any observation specifies unsupported operating regime on FD002', () => {
    const obsList = [
      makeObs(1, 1, 0, 0, 100),
      makeObs(2, 1, 18, 0.5, 80), // unsupported regime
    ];
    const res = validateEngineHistory(obsList, 1, FD002_MODEL);
    expect(res.isValid).toBe(false);
    expect(res.status).toBe('unsupported_regime');
    expect(res.message).toContain('Cycle 2');
  });

  it('sorts observations ascending without mutating input array', () => {
    const raw = [makeObs(3), makeObs(1), makeObs(2)];
    const sorted = sortHistoryByCycle(raw);
    expect(sorted.map((r) => r.cycle)).toEqual([1, 2, 3]);
    expect(raw.map((r) => r.cycle)).toEqual([3, 1, 2]);
  });

  it('initializes empty draft with suggested cycle', () => {
    const draft = createEmptyCycleDraft(7);
    expect(draft.cycle).toBe('7');
    expect(draft.op_setting_1).toBe('');
    expect(draft.sensor_1).toBe('');
  });
});
