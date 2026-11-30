import React, { useState, useEffect } from 'react';
import { DatasetId } from '../../lib/data/types';
import {
  CycleDraft,
  CycleFieldKey,
  CycleObservation,
  FieldSpecification,
  ModelInfo,
  RegimeSpec,
} from '../../lib/inference/types';
import {
  OP_SETTING_KEYS,
  validateCycleDraft,
} from '../../lib/inference/validation';
import { SensorInputGrid } from './SensorInputGrid';
import {
  AlertCircle,
  CheckCircle2,
  Copy,
  Edit3,
  Plus,
  RotateCcw,
  Trash2,
} from 'lucide-react';

interface CycleEntryFormProps {
  dataset: DatasetId;
  engineId: number;
  modelInfo: ModelInfo | null;
  opSettingSpecifications: Record<string, FieldSpecification>;
  sensorSpecifications: Record<string, FieldSpecification>;
  existingHistory: CycleObservation[];
  draft: CycleDraft;
  editingOriginalCycle: number | null;
  isCopiedDraft: boolean;
  onChangeField: (key: CycleFieldKey, value: string) => void;
  onSelectRegimePreset: (preset: RegimeSpec) => void;
  onCopyPreviousToDraft: () => void;
  onSubmitCycle: (obs: CycleObservation) => void;
  onCancelEdit: () => void;
  onResetForm: () => void;
  onClearHistory: () => void;
}

const DEFAULT_OP_SPECS: Record<string, FieldSpecification> = {
  op_setting_1: {
    name: 'Altitude / Setting 1',
    unit: 'kft',
    description: 'Flight altitude (0 to ~42 kft)',
  },
  op_setting_2: {
    name: 'Mach Number / Setting 2',
    unit: 'Mach',
    description: 'Flight Mach number (0 to ~0.84)',
  },
  op_setting_3: {
    name: 'TRA / Setting 3',
    unit: 'TRA',
    description: 'Throttle resolver angle / sea level temp modifier (60 to 100)',
  },
};

export const CycleEntryForm: React.FC<CycleEntryFormProps> = ({
  dataset,
  engineId,
  modelInfo,
  opSettingSpecifications,
  sensorSpecifications,
  existingHistory,
  draft,
  editingOriginalCycle,
  isCopiedDraft,
  onChangeField,
  onSelectRegimePreset,
  onCopyPreviousToDraft,
  onSubmitCycle,
  onCancelEdit,
  onResetForm,
  onClearHistory,
}) => {
  const [showAllErrors, setShowAllErrors] = useState(false);
  const [confirmClearHistory, setConfirmClearHistory] = useState(false);

  const isEditing = editingOriginalCycle !== null;

  // Reset validation display mode when form resets or switches edit target
  useEffect(() => {
    setShowAllErrors(false);
  }, [editingOriginalCycle, dataset]);

  const validation = validateCycleDraft(
    draft,
    engineId,
    existingHistory,
    modelInfo,
    editingOriginalCycle
  );

  // Determine which errors to show immediately (dirty non-empty invalid fields, duplicate cycle, regime errors) vs on submit attempt
  const displayedFieldErrors: Partial<Record<CycleFieldKey, string>> = {};
  for (const [k, msg] of Object.entries(validation.fieldErrors)) {
    const key = k as CycleFieldKey;
    const raw = (draft[key] ?? '').trim();
    if (showAllErrors || raw !== '' || key === 'cycle') {
      displayedFieldErrors[key] = msg;
    }
  }

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!validation.isValid || !validation.parsedObservation) {
      setShowAllErrors(true);
      return;
    }
    setShowAllErrors(false);
    onSubmitCycle(validation.parsedObservation);
  };

  const handleConfirmClear = () => {
    setConfirmClearHistory(false);
    setShowAllErrors(false);
    onClearHistory();
  };

  const opValuesEntered =
    (draft.op_setting_1 ?? '').trim() !== '' &&
    (draft.op_setting_2 ?? '').trim() !== '' &&
    (draft.op_setting_3 ?? '').trim() !== '';

  return (
    <section
      className="panel"
      style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-md)' }}
      aria-label="Manual cycle observation entry"
    >
      {/* Header */}
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: 'var(--space-sm)',
          paddingBottom: 'var(--space-sm)',
          borderBottom: 'var(--rule-hair) solid var(--color-rule)',
        }}
      >
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-xs)', flexWrap: 'wrap' }}>
            <h2 style={{ fontSize: 'var(--text-lg)', color: 'var(--color-ink)', margin: 0 }}>
              {isEditing
                ? `Edit Cycle ${editingOriginalCycle} Observation`
                : 'Sequential Cycle Observation Entry'}
            </h2>
            {isEditing && (
              <span className="chip chip-accent" style={{ fontSize: 'var(--text-xs)' }}>
                <Edit3 size={12} /> Editing Cycle {editingOriginalCycle}
              </span>
            )}
            {isCopiedDraft && !isEditing && (
              <span className="chip chip-accent" style={{ fontSize: 'var(--text-xs)' }} data-testid="unsaved-draft-badge">
                Unsaved draft copied from previous cycle
              </span>
            )}
          </div>
          <p style={{ fontSize: 'var(--text-xs)', color: 'var(--color-muted)', margin: '2px 0 0 0' }}>
            Enter 3 operational settings and 21 sensor measurements for Engine #{engineId} ({dataset}). Manual entry only.
          </p>
        </div>

        {/* Copy Previous Convenience (explicit draft only) */}
        <div style={{ display: 'flex', gap: 'var(--space-xs)', flexWrap: 'wrap' }}>
          {!isEditing && existingHistory.length > 0 && (
            <button
              type="button"
              className="btn btn-sm"
              onClick={onCopyPreviousToDraft}
              id="btn-copy-prev-draft"
              title="Populate form draft from previous cycle values for review before adding"
              style={{ whiteSpace: 'nowrap' }}
            >
              <Copy size={13} />
              Copy previous draft
            </button>
          )}
        </div>
      </div>

      <form onSubmit={handleSubmit} noValidate style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-md)' }}>
        {/* Identifier & Cycle Metadata Bar */}
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))',
            gap: 'var(--space-md)',
            padding: 'var(--space-sm)',
            borderRadius: 'var(--radius-sm)',
            background: 'var(--color-paper-3)',
            border: 'var(--rule-hair) solid var(--color-rule)',
          }}
        >
          <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
            <span style={{ fontSize: 'var(--text-xs)', color: 'var(--color-muted)' }}>
              Inherited Engine ID
            </span>
            <span className="measured" style={{ fontSize: 'var(--text-sm)', color: 'var(--color-ink)', fontWeight: 600 }}>
              Engine #{engineId} ({dataset})
            </span>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
            <label htmlFor="input-live-cycle" style={{ fontSize: 'var(--text-xs)', color: 'var(--color-muted)' }}>
              Observation Cycle Number
            </label>
            <input
              id="input-live-cycle"
              type="text"
              inputMode="numeric"
              className="input-text measured"
              value={draft.cycle}
              onChange={(e) => onChangeField('cycle', e.target.value)}
              aria-invalid={Boolean(displayedFieldErrors.cycle)}
              aria-describedby={displayedFieldErrors.cycle ? 'error-live-cycle' : undefined}
              style={{
                height: '32px',
                fontSize: 'var(--text-xs)',
                background: 'var(--color-paper)',
                borderColor: displayedFieldErrors.cycle ? 'var(--color-bad)' : 'var(--color-rule)',
              }}
            />
            {displayedFieldErrors.cycle && (
              <span id="error-live-cycle" role="alert" style={{ fontSize: '0.68rem', color: 'var(--color-bad)' }}>
                {displayedFieldErrors.cycle}
              </span>
            )}
          </div>

          {/* Live Detected Operating Regime Indicator */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
            <span style={{ fontSize: 'var(--text-xs)', color: 'var(--color-muted)' }}>
              Operating Regime Status
            </span>
            {!modelInfo?.needs_regime_normalization ? (
              <span className="chip" style={{ fontSize: 'var(--text-xs)', width: 'fit-content' }} data-testid="regime-status-badge">
                Single Sea-Level Envelope (Unnormalized)
              </span>
            ) : !opValuesEntered ? (
              <span className="chip" style={{ fontSize: 'var(--text-xs)', width: 'fit-content' }} data-testid="regime-status-badge">
                Awaiting 3 operational settings
              </span>
            ) : validation.detectedRegime.supported ? (
              <span className="chip chip-ok" style={{ fontSize: 'var(--text-xs)', width: 'fit-content' }} data-testid="regime-status-badge">
                <CheckCircle2 size={12} />
                {validation.detectedRegime.regimeKey} (Supported)
              </span>
            ) : (
              <span className="chip chip-bad" style={{ fontSize: 'var(--text-xs)', width: 'fit-content' }} data-testid="regime-status-badge">
                <AlertCircle size={12} />
                {validation.detectedRegime.regimeKey || 'Invalid settings'} (Unsupported)
              </span>
            )}
          </div>
        </div>

        {/* Operational Settings Group */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-xs)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 'var(--space-xs)' }}>
            <h3 style={{ fontSize: 'var(--text-sm)', color: 'var(--color-ink)', margin: 0, fontWeight: 600 }}>
              Operational Settings (3 Required Inputs)
            </h3>
            {modelInfo?.needs_regime_normalization && modelInfo.supported_regimes.length > 0 && (
              <span style={{ fontSize: 'var(--text-xs)', color: 'var(--color-muted)' }}>
                {dataset} uses 6 frozen training regimes (rounded to 0 decimals)
              </span>
            )}
          </div>

          {/* 6 Operating Regime Presets for FD002 / FD004 */}
          {modelInfo?.needs_regime_normalization && modelInfo.supported_regimes.length > 0 && (
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                flexWrap: 'wrap',
                gap: '6px',
                padding: 'var(--space-xs)',
                borderRadius: 'var(--radius-sm)',
                background: 'var(--color-paper-3)',
                border: 'var(--rule-hair) solid var(--color-rule)',
              }}
              aria-label="Frozen operating regime presets"
            >
              <span style={{ fontSize: 'var(--text-xs)', color: 'var(--color-muted)', marginRight: '4px' }}>
                Regime presets:
              </span>
              {modelInfo.supported_regimes.map((preset) => {
                const isMatched = validation.detectedRegime.matchedPreset?.regime_key === preset.regime_key;
                return (
                  <button
                    key={preset.regime_key}
                    type="button"
                    className={`btn btn-sm ${isMatched ? 'btn-primary' : ''}`}
                    onClick={() => onSelectRegimePreset(preset)}
                    style={{
                      height: '26px',
                      padding: '0 var(--space-xs)',
                      fontSize: '0.7rem',
                      fontFamily: 'var(--font-outlier)',
                    }}
                    title={`Populate op settings: Alt=${preset.op_setting_1}, Mach=${preset.op_setting_2}, TRA=${preset.op_setting_3} (${preset.n_observations} training obs)`}
                  >
                    ({preset.op_setting_1}, {preset.op_setting_2}, {preset.op_setting_3})
                  </button>
                );
              })}
            </div>
          )}

          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
              gap: 'var(--space-xs)',
            }}
          >
            {OP_SETTING_KEYS.map((key, idx) => {
              const spec = opSettingSpecifications[key] || DEFAULT_OP_SPECS[key];
              const errorMsg = displayedFieldErrors[key];
              const inputId = `input-live-${key}`;
              const errorId = `error-live-${key}`;

              return (
                <div
                  key={key}
                  style={{
                    display: 'flex',
                    flexDirection: 'column',
                    gap: '4px',
                    padding: 'var(--space-xs)',
                    borderRadius: 'var(--radius-sm)',
                    background: 'var(--color-paper-3)',
                    border: `var(--rule-hair) solid ${errorMsg ? 'var(--color-bad)' : 'var(--color-rule)'}`,
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '4px' }}>
                    <label htmlFor={inputId} style={{ fontSize: 'var(--text-xs)', fontWeight: 500, color: 'var(--color-ink)' }}>
                      <span className="measured" style={{ color: 'var(--color-cool)' }}>Op {idx + 1}</span>{' '}
                      {spec.name}
                    </label>
                    <span style={{ fontSize: '0.68rem', color: 'var(--color-muted)', fontFamily: 'var(--font-outlier)' }}>
                      {spec.unit}
                    </span>
                  </div>

                  <input
                    id={inputId}
                    type="text"
                    inputMode="decimal"
                    className="input-text measured"
                    placeholder="0.0000"
                    value={draft[key] ?? ''}
                    onChange={(e) => onChangeField(key, e.target.value)}
                    aria-label={`Operational Setting ${idx + 1} (${spec.name}, ${spec.unit})`}
                    aria-invalid={Boolean(errorMsg)}
                    aria-describedby={errorMsg ? errorId : undefined}
                    style={{
                      height: '32px',
                      fontSize: 'var(--text-xs)',
                      background: 'var(--color-paper)',
                      borderColor: errorMsg ? 'var(--color-bad)' : 'var(--color-rule)',
                    }}
                  />

                  <span style={{ fontSize: '0.68rem', color: 'var(--color-muted)' }}>
                    {spec.description}
                  </span>

                  {errorMsg && (
                    <span id={errorId} role="alert" style={{ fontSize: '0.68rem', color: 'var(--color-bad)' }}>
                      {errorMsg}
                    </span>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        {/* 21 Sensors Input Grid */}
        <SensorInputGrid
          draft={draft}
          fieldErrors={displayedFieldErrors}
          sensorSpecifications={sensorSpecifications}
          onFieldChange={onChangeField}
        />

        {/* Form-level validation error summary */}
        {showAllErrors && !validation.isValid && (
          <div
            className="panel-subtle"
            role="alert"
            style={{
              borderColor: 'var(--color-bad)',
              background: 'var(--color-bad-soft)',
              fontSize: 'var(--text-xs)',
              color: 'var(--color-ink)',
            }}
          >
            <strong>Cannot save cycle observation:</strong>{' '}
            {validation.formErrors[0] ||
              `${Object.keys(validation.fieldErrors).length} measurement or sequence field(s) require valid finite inputs.`}
          </div>
        )}

        {/* Form Actions */}
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            flexWrap: 'wrap',
            gap: 'var(--space-sm)',
            paddingTop: 'var(--space-sm)',
            borderTop: 'var(--rule-hair) solid var(--color-rule)',
          }}
        >
          <div style={{ display: 'flex', gap: 'var(--space-xs)', flexWrap: 'wrap' }}>
            <button
              type="submit"
              className="btn btn-primary"
              id="btn-submit-cycle"
            >
              <Plus size={15} />
              {isEditing ? `Save Changes to Cycle ${editingOriginalCycle}` : 'Add Cycle'}
            </button>

            {isEditing && (
              <button
                type="button"
                className="btn"
                onClick={onCancelEdit}
                id="btn-cancel-edit"
              >
                Cancel Edit
              </button>
            )}

            <button
              type="button"
              className="btn"
              onClick={() => {
                setShowAllErrors(false);
                onResetForm();
              }}
              id="btn-reset-cycle-form"
            >
              <RotateCcw size={14} />
              Reset Current Form
            </button>
          </div>

          {/* Clear Engine History with confirmation */}
          <div>
            {existingHistory.length > 0 && !confirmClearHistory && (
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setConfirmClearHistory(true)}
                id="btn-clear-history"
                style={{ borderColor: 'var(--color-bad)', color: 'var(--color-bad)' }}
              >
                <Trash2 size={13} />
                Clear Engine History
              </button>
            )}
            {confirmClearHistory && (
              <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-xs)' }}>
                <span style={{ fontSize: 'var(--text-xs)', color: 'var(--color-bad)', fontWeight: 500 }}>
                  Clear all {existingHistory.length} cycle(s)?
                </span>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={handleConfirmClear}
                  id="btn-confirm-clear-history"
                  style={{ background: 'var(--color-bad)', borderColor: 'var(--color-bad)', color: 'var(--color-accent-ink)' }}
                >
                  Confirm Clear
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setConfirmClearHistory(false)}
                  id="btn-cancel-clear-history"
                >
                  Cancel
                </button>
              </div>
            )}
          </div>
        </div>
      </form>
    </section>
  );
};
