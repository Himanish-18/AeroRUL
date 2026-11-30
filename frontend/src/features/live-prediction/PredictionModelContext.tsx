import React from 'react';
import { DatasetId } from '../../lib/data/types';
import { ModelInfo } from '../../lib/inference/types';
import { Cpu, ShieldCheck, Layers } from 'lucide-react';

interface PredictionModelContextProps {
  dataset: DatasetId;
  modelInfo: ModelInfo | null;
}

const FALLBACK_META: Record<
  DatasetId,
  {
    modelFamily: string;
    featureConfig: string;
    featureCount: number;
    constraint: string;
    conditions: number;
    faultModes: number;
  }
> = {
  FD001: {
    modelFamily: 'LightGBM',
    featureConfig: 'ALL_WINDOWS',
    featureCount: 670,
    constraint: 'Clamped to 0–150 cycles (Cap 150)',
    conditions: 1,
    faultModes: 1,
  },
  FD002: {
    modelFamily: 'LightGBM',
    featureConfig: 'W75',
    featureCount: 231,
    constraint: 'Clamped to 0–150 cycles (Cap 150)',
    conditions: 6,
    faultModes: 1,
  },
  FD003: {
    modelFamily: 'LightGBM',
    featureConfig: 'ALL_WINDOWS',
    featureCount: 681,
    constraint: 'Nonnegative (>= 0, no upper cap)',
    conditions: 1,
    faultModes: 2,
  },
  FD004: {
    modelFamily: 'LightGBM',
    featureConfig: 'ALL_WINDOWS',
    featureCount: 768,
    constraint: 'Nonnegative (>= 0, no upper cap)',
    conditions: 6,
    faultModes: 2,
  },
};

export const PredictionModelContext: React.FC<PredictionModelContextProps> = ({
  dataset,
  modelInfo,
}) => {
  const fb = FALLBACK_META[dataset];
  const family = modelInfo?.model_family ?? fb.modelFamily;
  const featureCfg = modelInfo?.feature_configuration ?? fb.featureConfig;
  const featureCount = modelInfo?.feature_count ?? fb.featureCount;
  const targetCap = modelInfo?.target_cap;
  const constraintLabel =
    targetCap === '150'
      ? '0–150 cycles (Nonnegative & Cap 150)'
      : targetCap === 'None'
      ? 'Nonnegative (>= 0, Uncapped)'
      : fb.constraint;
  const needsRegime = modelInfo ? modelInfo.needs_regime_normalization : fb.conditions > 1;
  const conditions = modelInfo?.conditions ?? fb.conditions;
  const faultModes = modelInfo?.fault_modes ?? fb.faultModes;

  return (
    <div
      className="panel-subtle"
      style={{
        display: 'flex',
        flexDirection: 'column',
        gap: 'var(--space-sm)',
      }}
      data-testid="prediction-model-context"
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 'var(--space-xs)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-xs)' }}>
          <Cpu size={15} color="var(--color-accent)" />
          <span style={{ fontSize: 'var(--text-xs)', fontWeight: 600, color: 'var(--color-ink)' }}>
            Frozen Phase 5 Model Specification ({dataset})
          </span>
        </div>
        <span className="chip chip-cool" style={{ fontSize: 'var(--text-xs)' }}>
          {conditions} {conditions === 1 ? 'Condition' : 'Operating Regimes'} · {faultModes} {faultModes === 1 ? 'Fault Mode' : 'Fault Modes'}
        </span>
      </div>

      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))',
          gap: 'var(--space-sm)',
        }}
      >
        <div style={{ display: 'flex', flexDirection: 'column', gap: '2px' }}>
          <span style={{ fontSize: 'var(--text-xs)', color: 'var(--color-muted)' }}>Model family</span>
          <span className="measured" style={{ fontSize: 'var(--text-sm)', color: 'var(--color-ink)', fontWeight: 500 }}>
            {family}
          </span>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '2px' }}>
          <span style={{ fontSize: 'var(--text-xs)', color: 'var(--color-muted)' }}>Feature configuration</span>
          <span className="measured" style={{ fontSize: 'var(--text-sm)', color: 'var(--color-ink)', fontWeight: 500 }}>
            {featureCfg} ({featureCount} features)
          </span>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '2px' }}>
          <span style={{ fontSize: 'var(--text-xs)', color: 'var(--color-muted)' }}>Output constraint</span>
          <span style={{ fontSize: 'var(--text-xs)', color: 'var(--color-ink-2)', fontWeight: 500 }}>
            {constraintLabel}
          </span>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '2px' }}>
          <span style={{ fontSize: 'var(--text-xs)', color: 'var(--color-muted)' }}>Regime normalization</span>
          <span style={{ fontSize: 'var(--text-xs)', color: needsRegime ? 'var(--color-accent)' : 'var(--color-ink-2)', fontWeight: 500 }}>
            {needsRegime
              ? 'Training-fitted 6-regime z-score required'
              : 'None (single sea-level envelope)'}
          </span>
        </div>
      </div>

      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: 'var(--space-sm)',
          paddingTop: 'var(--space-xs)',
          borderTop: 'var(--rule-hair) solid var(--color-rule)',
          fontSize: 'var(--text-xs)',
          color: 'var(--color-muted)',
        }}
      >
        <span style={{ display: 'inline-flex', alignItems: 'flex-start', gap: '6px', lineHeight: 1.4 }}>
          <Layers size={13} style={{ flexShrink: 0, marginTop: '2px' }} />
          <span>
            Max temporal window: <strong style={{ color: 'var(--color-ink-2)' }}>75 cycles</strong> (partial-history causal mode supported for t &lt; 75 starting at cycle 1)
          </span>
        </span>
        {modelInfo?.frozen_timestamp && (
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
            <ShieldCheck size={13} color="var(--color-cool)" style={{ flexShrink: 0 }} />
            <span>Frozen manifest: {modelInfo.frozen_timestamp}</span>
          </span>
        )}
      </div>
    </div>
  );
};
