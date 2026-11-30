import React from 'react';
import { CycleDraft, CycleFieldKey, FieldSpecification } from '../../lib/inference/types';
import { SENSOR_KEYS } from '../../lib/inference/validation';

interface SensorInputGridProps {
  draft: CycleDraft;
  fieldErrors: Partial<Record<CycleFieldKey, string>>;
  sensorSpecifications: Record<string, FieldSpecification>;
  onFieldChange: (key: CycleFieldKey, value: string) => void;
  disabled?: boolean;
}

export const DEFAULT_SENSOR_SPECS: Record<string, FieldSpecification> = {
  sensor_1: { name: 'Total temp at fan inlet', unit: '°R', type: 'Temperature' },
  sensor_2: { name: 'Total temp at LPC outlet', unit: '°R', type: 'Temperature' },
  sensor_3: { name: 'Total temp at HPC outlet', unit: '°R', type: 'Temperature' },
  sensor_4: { name: 'Total temp at LPT outlet', unit: '°R', type: 'Temperature' },
  sensor_5: { name: 'Pressure at fan inlet', unit: 'psia', type: 'Pressure' },
  sensor_6: { name: 'Total pressure in bypass duct', unit: 'psia', type: 'Pressure' },
  sensor_7: { name: 'Total pressure at HPC outlet', unit: 'psia', type: 'Pressure' },
  sensor_8: { name: 'Physical fan speed', unit: 'rpm', type: 'Speed' },
  sensor_9: { name: 'Physical core speed', unit: 'rpm', type: 'Speed' },
  sensor_10: { name: 'Engine pressure ratio (P50/P2)', unit: 'ratio', type: 'Ratio' },
  sensor_11: { name: 'Static pressure at HPC outlet', unit: 'psia', type: 'Pressure' },
  sensor_12: { name: 'Ratio of fuel flow to Ps30', unit: 'pps/psia', type: 'Ratio' },
  sensor_13: { name: 'Corrected fan speed', unit: 'rpm', type: 'Speed' },
  sensor_14: { name: 'Corrected core speed', unit: 'rpm', type: 'Speed' },
  sensor_15: { name: 'Bypass ratio', unit: 'ratio', type: 'Ratio' },
  sensor_16: { name: 'Burner fuel-air ratio', unit: 'ratio', type: 'Ratio' },
  sensor_17: { name: 'Bleed enthalpy', unit: 'enthalpy', type: 'Enthalpy' },
  sensor_18: { name: 'Demanded fan speed', unit: 'rpm', type: 'Speed' },
  sensor_19: { name: 'Demanded corrected fan speed', unit: 'rpm', type: 'Speed' },
  sensor_20: { name: 'HPT coolant bleed', unit: 'lbm/s', type: 'Flow' },
  sensor_21: { name: 'LPT coolant bleed', unit: 'lbm/s', type: 'Flow' },
};

export const SensorInputGrid: React.FC<SensorInputGridProps> = ({
  draft,
  fieldErrors,
  sensorSpecifications,
  onFieldChange,
  disabled = false,
}) => {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-xs)' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', flexWrap: 'wrap', gap: 'var(--space-xs)' }}>
        <h3 style={{ fontSize: 'var(--text-sm)', color: 'var(--color-ink)', margin: 0, fontWeight: 600 }}>
          Sensor Measurements (S1 to S21)
        </h3>
        <span style={{ fontSize: 'var(--text-xs)', color: 'var(--color-muted)' }}>
          All 21 finite numeric sensor measurements required per cycle
        </span>
      </div>

      <div
        className="live-sensor-grid"
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fill, minmax(196px, 1fr))',
          gap: 'var(--space-xs)',
        }}
      >
        {SENSOR_KEYS.map((key, idx) => {
          const sensorNum = idx + 1;
          const spec = sensorSpecifications[key] || DEFAULT_SENSOR_SPECS[key];
          const errorMsg = fieldErrors[key];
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
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '4px', minWidth: 0 }}>
                <label
                  htmlFor={inputId}
                  title={spec ? `${spec.name} (${spec.unit})` : key}
                  style={{
                    fontSize: 'var(--text-xs)',
                    fontWeight: 500,
                    color: 'var(--color-ink)',
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: '4px',
                    minWidth: 0,
                    overflow: 'hidden',
                  }}
                >
                  <span className="measured" style={{ color: 'var(--color-accent)', flexShrink: 0 }}>S{sensorNum}</span>
                  <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                    {spec?.name || key}
                  </span>
                </label>
                <span
                  style={{
                    fontSize: '0.68rem',
                    color: 'var(--color-muted)',
                    fontFamily: 'var(--font-outlier)',
                    flexShrink: 0,
                  }}
                  title={spec ? `${spec.name} (${spec.unit})` : key}
                >
                  {spec?.unit && spec.unit !== '—' ? spec.unit : 'dimless'}
                </span>
              </div>

              <input
                id={inputId}
                type="text"
                inputMode="decimal"
                className="input-text measured"
                placeholder="0.00"
                value={draft[key] ?? ''}
                onChange={(e) => onFieldChange(key, e.target.value)}
                disabled={disabled}
                aria-label={`Sensor ${sensorNum} (${spec?.name || key}, ${spec?.unit || ''})`}
                aria-invalid={Boolean(errorMsg)}
                aria-describedby={errorMsg ? errorId : undefined}
                style={{
                  height: '30px',
                  fontSize: 'var(--text-xs)',
                  padding: '0 var(--space-xs)',
                  background: 'var(--color-paper)',
                  borderColor: errorMsg ? 'var(--color-bad)' : 'var(--color-rule)',
                }}
              />

              {errorMsg && (
                <span
                  id={errorId}
                  role="alert"
                  style={{
                    fontSize: '0.68rem',
                    color: 'var(--color-bad)',
                    lineHeight: 1.2,
                  }}
                >
                  {errorMsg}
                </span>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};
