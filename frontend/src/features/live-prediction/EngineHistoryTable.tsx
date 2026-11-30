import React, { useState, useEffect } from 'react';
import { DatasetId } from '../../lib/data/types';
import {
  CycleObservation,
  FieldSpecification,
  ModelInfo,
} from '../../lib/inference/types';
import {
  detectCycleRegime,
  MAX_TEMPORAL_WINDOW,
  SENSOR_KEYS,
} from '../../lib/inference/validation';
import { DEFAULT_SENSOR_SPECS } from './SensorInputGrid';
import {
  ChevronLeft,
  ChevronRight,
  Edit3,
  Eye,
  Trash2,
} from 'lucide-react';

interface EngineHistoryTableProps {
  dataset: DatasetId;
  history: CycleObservation[];
  modelInfo: ModelInfo | null;
  sensorSpecifications: Record<string, FieldSpecification>;
  inspectedCycle: number | null;
  editingCycle: number | null;
  onInspectCycle: (cycle: number | null) => void;
  onEditCycle: (obs: CycleObservation) => void;
  onDeleteCycle: (cycle: number) => void;
}

const PAGE_SIZE = 10;

export const EngineHistoryTable: React.FC<EngineHistoryTableProps> = ({
  dataset,
  history,
  modelInfo,
  sensorSpecifications,
  inspectedCycle,
  editingCycle,
  onInspectCycle,
  onEditCycle,
  onDeleteCycle,
}) => {
  const [page, setPage] = useState(1);
  const [confirmDeleteCycle, setConfirmDeleteCycle] = useState<number | null>(null);

  const totalPages = Math.max(1, Math.ceil(history.length / PAGE_SIZE));

  useEffect(() => {
    if (page > totalPages) {
      setPage(totalPages);
    }
  }, [page, totalPages]);

  const startIdx = (page - 1) * PAGE_SIZE;
  const pageRows = history.slice(startIdx, startIdx + PAGE_SIZE);

  const inspectedObservation =
    inspectedCycle !== null
      ? history.find((obs) => obs.cycle === inspectedCycle) || null
      : null;

  const lastCycle = history.length > 0 ? history[history.length - 1].cycle : null;
  const effectiveStartCycle =
    history.length > MAX_TEMPORAL_WINDOW
      ? history[history.length - MAX_TEMPORAL_WINDOW].cycle
      : history[0]?.cycle ?? null;

  return (
    <section
      className="panel"
      style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-md)' }}
      aria-label="Engine observation history table"
    >
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: 'var(--space-sm)',
        }}
      >
        <div>
          <h3 style={{ fontSize: 'var(--text-md)', margin: 0, color: 'var(--color-ink)' }}>
            Recorded Engine Cycle History ({history.length})
          </h3>
          <span style={{ fontSize: 'var(--text-xs)', color: 'var(--color-muted)' }}>
            Inspect, edit, or delete individual cycles. Deleting preserves existing cycle numbers without renumbering.
          </span>
        </div>

        {totalPages > 1 && (
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-xs)' }}>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              disabled={page <= 1}
              aria-label="Previous history page"
            >
              <ChevronLeft size={14} />
            </button>
            <span className="measured" style={{ fontSize: 'var(--text-xs)', color: 'var(--color-ink-2)' }}>
              Page {page} of {totalPages}
            </span>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              disabled={page >= totalPages}
              aria-label="Next history page"
            >
              <ChevronRight size={14} />
            </button>
          </div>
        )}
      </div>

      {history.length === 0 ? (
        <div
          className="panel-subtle"
          style={{ textAlign: 'center', padding: 'var(--space-xl)', color: 'var(--color-muted)', fontSize: 'var(--text-xs)' }}
          data-testid="empty-history-state"
        >
          No engine observations recorded yet. Fill in the cycle form above and click Add Cycle to build the sequential history.
        </div>
      ) : (
        <div className="table-container" style={{ maxHeight: '380px', overflowY: 'auto' }}>
          <table className="data-table" style={{ fontSize: 'var(--text-xs)' }}>
            <thead>
              <tr>
                <th>Cycle</th>
                <th style={{ textAlign: 'right' }}>Op Setting 1</th>
                <th style={{ textAlign: 'right' }}>Op Setting 2</th>
                <th style={{ textAlign: 'right' }}>Op Setting 3</th>
                <th>Sensor Readings Summary</th>
                <th style={{ textAlign: 'right' }}>Actions</th>
              </tr>
            </thead>
            <tbody>
              {pageRows.map((obs) => {
                const isSelected = inspectedCycle === obs.cycle;
                const isEditingRow = editingCycle === obs.cycle;
                const isEndpoint = lastCycle === obs.cycle;
                const inInferenceWindow =
                  effectiveStartCycle !== null && obs.cycle >= effectiveStartCycle;
                const regime = detectCycleRegime(
                  obs.op_setting_1,
                  obs.op_setting_2,
                  obs.op_setting_3,
                  modelInfo
                );

                return (
                  <tr
                    key={obs.cycle}
                    className={isSelected ? 'selected' : ''}
                    data-testid={`history-row-${obs.cycle}`}
                  >
                    <td>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '6px', flexWrap: 'wrap' }}>
                        <span className="measured" style={{ fontWeight: 600 }}>
                          {obs.cycle}
                        </span>
                        {isEndpoint && (
                          <span className="chip chip-accent" style={{ fontSize: '0.65rem', padding: '0 4px' }}>
                            Endpoint
                          </span>
                        )}
                        {history.length > MAX_TEMPORAL_WINDOW && !inInferenceWindow && (
                          <span className="chip" style={{ fontSize: '0.65rem', padding: '0 4px' }}>
                            Outside 75w
                          </span>
                        )}
                        {regime.required && !regime.supported && (
                          <span className="chip chip-bad" style={{ fontSize: '0.65rem', padding: '0 4px' }}>
                            Bad regime
                          </span>
                        )}
                        {isEditingRow && (
                          <span className="chip chip-cool" style={{ fontSize: '0.65rem', padding: '0 4px' }}>
                            Editing
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="measured" style={{ textAlign: 'right' }}>{obs.op_setting_1.toFixed(4)}</td>
                    <td className="measured" style={{ textAlign: 'right' }}>{obs.op_setting_2.toFixed(4)}</td>
                    <td className="measured" style={{ textAlign: 'right' }}>{obs.op_setting_3.toFixed(1)}</td>
                    <td className="measured" style={{ color: 'var(--color-muted)' }}>
                      S2: {obs.sensor_2.toFixed(2)}, S3: {obs.sensor_3.toFixed(2)}, S4: {obs.sensor_4.toFixed(2)}, S11: {obs.sensor_11.toFixed(2)}
                    </td>
                    <td style={{ textAlign: 'right', whiteSpace: 'nowrap' }}>
                      {confirmDeleteCycle === obs.cycle ? (
                        <div style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => {
                              setConfirmDeleteCycle(null);
                              onDeleteCycle(obs.cycle);
                            }}
                            style={{
                              height: '24px',
                              padding: '0 8px',
                              background: 'var(--color-bad)',
                              borderColor: 'var(--color-bad)',
                              color: 'var(--color-accent-ink)',
                              fontSize: '0.7rem',
                            }}
                            aria-label={`Confirm delete cycle ${obs.cycle}`}
                          >
                            Confirm
                          </button>
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => setConfirmDeleteCycle(null)}
                            style={{ height: '24px', padding: '0 8px', fontSize: '0.7rem' }}
                          >
                            Cancel
                          </button>
                        </div>
                      ) : (
                        <div style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => onInspectCycle(isSelected ? null : obs.cycle)}
                            aria-label={`Inspect cycle ${obs.cycle}`}
                            style={{ height: '26px', padding: '0 8px', fontSize: '0.7rem' }}
                          >
                            <Eye size={12} />
                            Inspect
                          </button>
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => onEditCycle(obs)}
                            aria-label={`Edit cycle ${obs.cycle}`}
                            style={{ height: '26px', padding: '0 8px', fontSize: '0.7rem' }}
                          >
                            <Edit3 size={12} />
                            Edit
                          </button>
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => setConfirmDeleteCycle(obs.cycle)}
                            aria-label={`Delete cycle ${obs.cycle}`}
                            style={{ height: '26px', padding: '0 8px', fontSize: '0.7rem', color: 'var(--color-bad)' }}
                          >
                            <Trash2 size={12} />
                            Delete
                          </button>
                        </div>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {/* Selected Cycle Detail Inspector */}
      {inspectedObservation && (
        <div
          className="panel-subtle"
          style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-sm)' }}
          data-testid="cycle-detail-inspector"
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 'var(--space-xs)' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-xs)' }}>
              <h4 style={{ fontSize: 'var(--text-sm)', margin: 0, color: 'var(--color-ink)' }}>
                Cycle {inspectedObservation.cycle} Detailed Measurements ({dataset} Engine #{inspectedObservation.unit_id})
              </h4>
              {(() => {
                const reg = detectCycleRegime(
                  inspectedObservation.op_setting_1,
                  inspectedObservation.op_setting_2,
                  inspectedObservation.op_setting_3,
                  modelInfo
                );
                if (!reg.required) return null;
                return (
                  <span className={`chip ${reg.supported ? 'chip-ok' : 'chip-bad'}`} style={{ fontSize: '0.7rem' }}>
                    {reg.regimeKey}
                  </span>
                );
              })()}
            </div>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => onInspectCycle(null)}
              style={{ height: '26px', fontSize: 'var(--text-xs)' }}
            >
              Close Inspector
            </button>
          </div>

          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fill, minmax(180px, 1fr))',
              gap: '6px',
            }}
          >
            {(['op_setting_1', 'op_setting_2', 'op_setting_3'] as const).map((k, idx) => (
              <div
                key={k}
                style={{
                  padding: '6px 8px',
                  borderRadius: 'var(--radius-sm)',
                  background: 'var(--color-paper)',
                  border: 'var(--rule-hair) solid var(--color-rule)',
                }}
              >
                <div style={{ fontSize: '0.68rem', color: 'var(--color-cool)' }}>Op Setting {idx + 1}</div>
                <div className="measured" style={{ fontSize: 'var(--text-xs)', color: 'var(--color-ink)', fontWeight: 600 }}>
                  {inspectedObservation[k]}
                </div>
              </div>
            ))}

            {SENSOR_KEYS.map((sKey, idx) => {
              const spec = sensorSpecifications[sKey] || DEFAULT_SENSOR_SPECS[sKey];
              return (
                <div
                  key={sKey}
                  style={{
                    padding: '6px 8px',
                    borderRadius: 'var(--radius-sm)',
                    background: 'var(--color-paper)',
                    border: 'var(--rule-hair) solid var(--color-rule)',
                  }}
                >
                  <div
                    title={spec?.name || sKey}
                    style={{
                      fontSize: '0.68rem',
                      color: 'var(--color-muted)',
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                    }}
                  >
                    S{idx + 1} ({spec?.name || sKey})
                  </div>
                  <div className="measured" style={{ fontSize: 'var(--text-xs)', color: 'var(--color-ink)' }}>
                    {inspectedObservation[sKey]}{' '}
                    <span style={{ color: 'var(--color-muted)', fontSize: '0.68rem' }}>
                      {spec?.unit && spec.unit !== '—' ? spec.unit : ''}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
};
