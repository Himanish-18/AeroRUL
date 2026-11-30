import React from 'react';
import { DatasetId } from '../../lib/data/types';
import { HistoryValidationResult } from '../../lib/inference/types';
import { MAX_TEMPORAL_WINDOW } from '../../lib/inference/validation';
import {
  AlertCircle,
  CheckCircle2,
  Clock,
  Layers,
} from 'lucide-react';

interface HistoryValidationPanelProps {
  dataset: DatasetId;
  engineId: number;
  validation: HistoryValidationResult;
}

export const HistoryValidationPanel: React.FC<HistoryValidationPanelProps> = ({
  dataset,
  engineId,
  validation,
}) => {
  const progressCount = Math.min(validation.consecutiveTailCount, MAX_TEMPORAL_WINDOW);
  const endpointCycle = validation.lastObservedCycle;

  return (
    <section
      className="panel"
      style={{
        display: 'flex',
        flexDirection: 'column',
        gap: 'var(--space-sm)',
        borderLeft: `3px solid ${
          validation.isValid
            ? 'var(--color-ok)'
            : validation.status === 'empty'
            ? 'var(--color-rule-2)'
            : 'var(--color-bad)'
        }`,
      }}
      aria-label="History validation and completeness status"
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 'var(--space-xs)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-xs)' }}>
          {validation.isValid ? (
            <CheckCircle2 size={18} color="var(--color-ok)" />
          ) : validation.status === 'empty' ? (
            <Clock size={18} color="var(--color-muted)" />
          ) : (
            <AlertCircle size={18} color="var(--color-bad)" />
          )}
          <h3 style={{ fontSize: 'var(--text-md)', margin: 0, color: 'var(--color-ink)' }}>
            History Completeness &amp; Validation
          </h3>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-xs)', flexWrap: 'wrap' }}>
          <span
            className={`chip ${
              validation.isValid
                ? 'chip-ok'
                : validation.status === 'empty'
                ? ''
                : 'chip-bad'
            }`}
            data-testid="validation-status-chip"
          >
            {validation.statusLabel}
          </span>

          <span className="chip measured" data-testid="cycle-progress-badge">
            {progressCount} / {MAX_TEMPORAL_WINDOW} cycles
          </span>
        </div>
      </div>

      <p
        style={{
          fontSize: 'var(--text-xs)',
          color: validation.isValid ? 'var(--color-ink-2)' : validation.status === 'empty' ? 'var(--color-muted)' : 'var(--color-bad)',
          margin: 0,
        }}
        data-testid="validation-message"
      >
        {validation.message}
      </p>

      {/* Summary metrics grid */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))',
          gap: 'var(--space-xs)',
          paddingTop: 'var(--space-xs)',
          borderTop: 'var(--rule-hair) solid var(--color-rule)',
        }}
      >
        <div>
          <span style={{ fontSize: '0.7rem', color: 'var(--color-muted)', display: 'block' }}>Engine / Subset</span>
          <span className="measured" style={{ fontSize: 'var(--text-xs)', color: 'var(--color-ink)', fontWeight: 500 }}>
            #{engineId} ({dataset})
          </span>
        </div>
        <div>
          <span style={{ fontSize: '0.7rem', color: 'var(--color-muted)', display: 'block' }}>Total observations</span>
          <span className="measured" style={{ fontSize: 'var(--text-xs)', color: 'var(--color-ink)', fontWeight: 500 }}>
            {validation.totalObservations}
          </span>
        </div>
        <div>
          <span style={{ fontSize: '0.7rem', color: 'var(--color-muted)', display: 'block' }}>Observed cycle span</span>
          <span className="measured" style={{ fontSize: 'var(--text-xs)', color: 'var(--color-ink)', fontWeight: 500 }}>
            {validation.firstObservedCycle !== null && validation.lastObservedCycle !== null
              ? `${validation.firstObservedCycle} to ${validation.lastObservedCycle}`
              : 'None'}
          </span>
        </div>
        <div>
          <span style={{ fontSize: '0.7rem', color: 'var(--color-muted)', display: 'block' }}>Endpoint to predict</span>
          <span className="measured" style={{ fontSize: 'var(--text-xs)', color: 'var(--color-accent)', fontWeight: 600 }} data-testid="endpoint-cycle-indicator">
            {endpointCycle !== null ? `Cycle ${endpointCycle}` : 'Not set'}
          </span>
        </div>
        <div>
          <span style={{ fontSize: '0.7rem', color: 'var(--color-muted)', display: 'block' }}>Payload window sent</span>
          <span className="measured" style={{ fontSize: 'var(--text-xs)', color: 'var(--color-ink-2)', fontWeight: 500 }}>
            <Layers size={11} style={{ marginRight: '3px', verticalAlign: 'middle' }} />
            {validation.isValid
              ? `${validation.effectiveObservations.length} cycles${validation.usingLatestWindow ? ' (latest 75)' : ''}`
              : 'Blocked until valid'}
          </span>
        </div>
      </div>
    </section>
  );
};
