import React from 'react';
import { DatasetId } from '../../lib/data/types';
import {
  ApiConnectionStatus,
  HistoryValidationResult,
  ModelInfo,
  PredictionApiResponse,
  PredictionStatus,
} from '../../lib/inference/types';
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Play,
  RefreshCw,
  ShieldAlert,
} from 'lucide-react';

interface PredictionResultPanelProps {
  dataset: DatasetId;
  engineId: number;
  apiStatus: ApiConnectionStatus;
  historyValidation: HistoryValidationResult;
  predictionStatus: PredictionStatus;
  predictionResult: PredictionApiResponse | null;
  predictionError: string | null;
  resultIsStale: boolean;
  modelInfo: ModelInfo | null;
  onRunPrediction: () => void;
}

const STATUS_BADGE_CONFIG: Record<
  PredictionStatus,
  { label: string; className: string }
> = {
  awaiting_input: { label: 'Awaiting input', className: 'chip' },
  history_validated: { label: 'History validated', className: 'chip chip-cool' },
  prediction_running: { label: 'Prediction running', className: 'chip chip-accent' },
  prediction_completed: { label: 'Prediction completed', className: 'chip chip-ok' },
  prediction_failed: { label: 'Prediction failed', className: 'chip chip-bad' },
};

export const PredictionResultPanel: React.FC<PredictionResultPanelProps> = ({
  dataset,
  engineId,
  apiStatus,
  historyValidation,
  predictionStatus,
  predictionResult,
  predictionError,
  resultIsStale,
  modelInfo,
  onRunPrediction,
}) => {
  const isRunning = predictionStatus === 'prediction_running';
  const canPredict =
    historyValidation.isValid &&
    apiStatus === 'available' &&
    !isRunning;

  const statusMeta = STATUS_BADGE_CONFIG[predictionStatus];
  const showRunNewLabel = predictionResult !== null && resultIsStale;
  const actionLabel = isRunning
    ? 'Running inference…'
    : showRunNewLabel
    ? 'Run New Prediction'
    : 'Predict RUL';

  return (
    <section
      className="panel"
      style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-md)' }}
      aria-label="Live RUL prediction execution and result"
      data-testid="prediction-result-panel"
    >
      {/* Panel Header & Action Trigger */}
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
        <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-xs)', flexWrap: 'wrap' }}>
            <h2 style={{ fontSize: 'var(--text-lg)', margin: 0, color: 'var(--color-ink)' }}>
              Predicted Remaining Useful Life
            </h2>
            <span className={statusMeta.className} data-testid="prediction-status-badge">
              {statusMeta.label}
            </span>
          </div>
          <span style={{ fontSize: 'var(--text-xs)', color: 'var(--color-muted)' }}>
            Executed on frozen Phase 5 LightGBM weights via FastAPI inference backend
          </span>
        </div>

        <button
          type="button"
          className="btn btn-primary"
          onClick={onRunPrediction}
          disabled={!canPredict}
          id="btn-predict-rul"
          style={{ minWidth: '160px', whiteSpace: 'nowrap' }}
        >
          {isRunning ? <RefreshCw size={15} /> : showRunNewLabel ? <RefreshCw size={15} /> : <Play size={15} />}
          {actionLabel}
        </button>
      </div>

      {/* Disabled Reason Hint */}
      {!canPredict && !isRunning && (
        <div
          className="panel-subtle"
          style={{ fontSize: 'var(--text-xs)', color: 'var(--color-muted)' }}
          data-testid="predict-disabled-reason"
        >
          {apiStatus !== 'available'
            ? 'Inference execution is disabled while the backend API is unreachable.'
            : `Inference execution requires a valid history (${historyValidation.statusLabel}: ${historyValidation.message})`}
        </div>
      )}

      {/* Prediction Failed Banner */}
      {predictionStatus === 'prediction_failed' && predictionError && (
        <div
          className="panel-subtle"
          role="alert"
          style={{
            borderColor: 'var(--color-bad)',
            background: 'var(--color-bad-soft)',
            display: 'flex',
            alignItems: 'flex-start',
            gap: 'var(--space-xs)',
          }}
        >
          <AlertTriangle size={16} color="var(--color-bad)" style={{ flexShrink: 0, marginTop: '2px' }} />
          <div style={{ fontSize: 'var(--text-xs)', color: 'var(--color-ink)' }}>
            <strong>Prediction failed:</strong> {predictionError}
          </div>
        </div>
      )}

      {/* Stale Result Warning when History Modified After Inference */}
      {predictionResult && resultIsStale && (
        <div
          className="panel-subtle"
          role="status"
          style={{
            borderColor: 'var(--color-accent)',
            background: 'var(--color-accent-soft)',
            fontSize: 'var(--text-xs)',
            color: 'var(--color-ink)',
          }}
        >
          Engine history or configuration changed since the prediction below was generated. Click{' '}
          <strong>Run New Prediction</strong> once validation passes to compute an updated estimate.
        </div>
      )}

      {/* Result Content Area */}
      {predictionResult ? (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-md)' }}>
          {/* Hero Numeric RUL Card */}
          <div
            className="panel-subtle"
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              flexWrap: 'wrap',
              gap: 'var(--space-md)',
              borderColor: 'var(--color-ok)',
              background: 'var(--color-paper-3)',
              padding: 'var(--space-lg)',
            }}
          >
            <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
              <span style={{ fontSize: 'var(--text-xs)', color: 'var(--color-muted)' }}>
                Model RUL Estimate at Cycle {predictionResult.last_observed_cycle}
              </span>
              <div style={{ display: 'flex', alignItems: 'baseline', gap: 'var(--space-xs)' }}>
                <span
                  className="measured"
                  style={{ fontSize: '2.5rem', fontWeight: 600, color: 'var(--color-accent)', lineHeight: 1 }}
                  data-testid="predicted-rul-headline"
                >
                  {Math.round(predictionResult.predicted_rul)} cycles
                </span>
              </div>
              <span className="measured" style={{ fontSize: 'var(--text-xs)', color: 'var(--color-ink-2)' }}>
                Final post-processed: {predictionResult.final_postprocessed_output.toFixed(4)} cycles (Raw LightGBM output: {predictionResult.raw_model_output.toFixed(4)})
              </span>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '4px', alignItems: 'flex-end' }}>
              <span className="chip chip-ok" style={{ fontSize: 'var(--text-xs)' }}>
                <CheckCircle2 size={13} />
                Verified Frozen Output
              </span>
              <span className="measured" style={{ fontSize: 'var(--text-xs)', color: 'var(--color-muted)' }}>
                Constraint: {predictionResult.output_constraint}
              </span>
              {predictionResult.detected_endpoint_regime && (
                <span className="measured" style={{ fontSize: 'var(--text-xs)', color: 'var(--color-cool)' }}>
                  Endpoint regime: {predictionResult.detected_endpoint_regime}
                </span>
              )}
            </div>
          </div>

          {/* Detailed Prediction Metadata Grid */}
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))',
              gap: 'var(--space-sm)',
            }}
          >
            <div className="panel-subtle" style={{ padding: 'var(--space-sm)' }}>
              <span style={{ fontSize: '0.7rem', color: 'var(--color-muted)', display: 'block' }}>Dataset</span>
              <span className="measured" style={{ fontSize: 'var(--text-sm)', color: 'var(--color-ink)', fontWeight: 500 }}>
                {predictionResult.dataset}
              </span>
            </div>

            <div className="panel-subtle" style={{ padding: 'var(--space-sm)' }}>
              <span style={{ fontSize: '0.7rem', color: 'var(--color-muted)', display: 'block' }}>Engine ID</span>
              <span className="measured" style={{ fontSize: 'var(--text-sm)', color: 'var(--color-ink)', fontWeight: 500 }}>
                #{predictionResult.unit_id}
              </span>
            </div>

            <div className="panel-subtle" style={{ padding: 'var(--space-sm)' }}>
              <span style={{ fontSize: '0.7rem', color: 'var(--color-muted)', display: 'block' }}>Last Observed Cycle</span>
              <span className="measured" style={{ fontSize: 'var(--text-sm)', color: 'var(--color-ink)', fontWeight: 500 }}>
                {predictionResult.last_observed_cycle}
              </span>
            </div>

            <div className="panel-subtle" style={{ padding: 'var(--space-sm)' }}>
              <span style={{ fontSize: '0.7rem', color: 'var(--color-muted)', display: 'block' }}>Observations Used</span>
              <span className="measured" style={{ fontSize: 'var(--text-sm)', color: 'var(--color-ink)', fontWeight: 500 }}>
                {predictionResult.observations_used} cycles
                {predictionResult.observations_submitted > predictionResult.observations_used
                  ? ` (from ${predictionResult.observations_submitted})`
                  : ''}
              </span>
            </div>

            <div className="panel-subtle" style={{ padding: 'var(--space-sm)' }}>
              <span style={{ fontSize: '0.7rem', color: 'var(--color-muted)', display: 'block' }}>Model Family</span>
              <span className="measured" style={{ fontSize: 'var(--text-sm)', color: 'var(--color-ink)', fontWeight: 500 }}>
                {predictionResult.model_family}
              </span>
            </div>

            <div className="panel-subtle" style={{ padding: 'var(--space-sm)' }}>
              <span style={{ fontSize: '0.7rem', color: 'var(--color-muted)', display: 'block' }}>Feature Configuration</span>
              <span className="measured" style={{ fontSize: 'var(--text-sm)', color: 'var(--color-ink)', fontWeight: 500 }}>
                {predictionResult.feature_configuration}
              </span>
            </div>

            <div className="panel-subtle" style={{ padding: 'var(--space-sm)' }}>
              <span style={{ fontSize: '0.7rem', color: 'var(--color-muted)', display: 'block' }}>Feature Count</span>
              <span className="measured" style={{ fontSize: 'var(--text-sm)', color: 'var(--color-ink)', fontWeight: 500 }}>
                {predictionResult.feature_count}
              </span>
            </div>

            <div className="panel-subtle" style={{ padding: 'var(--space-sm)' }}>
              <span style={{ fontSize: '0.7rem', color: 'var(--color-muted)', display: 'block' }}>Inference Latency</span>
              <span className="measured" style={{ fontSize: 'var(--text-sm)', color: 'var(--color-ink)', fontWeight: 500 }}>
                {predictionResult.inference_latency_ms.toFixed(2)} ms
              </span>
            </div>

            <div className="panel-subtle" style={{ padding: 'var(--space-sm)', gridColumn: '1 / -1' }}>
              <span style={{ fontSize: '0.7rem', color: 'var(--color-muted)', display: 'block' }}>Prediction Timestamp (UTC)</span>
              <span className="measured" style={{ fontSize: 'var(--text-xs)', color: 'var(--color-ink-2)' }}>
                {predictionResult.prediction_timestamp}
              </span>
            </div>
          </div>

          {/* Non-certification notice */}
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 'var(--space-xs)',
              fontSize: 'var(--text-xs)',
              color: 'var(--color-muted)',
              paddingTop: 'var(--space-xs)',
              borderTop: 'var(--rule-hair) solid var(--color-rule)',
            }}
          >
            <ShieldAlert size={14} color="var(--color-accent)" style={{ flexShrink: 0 }} />
            <span>{predictionResult.disclaimer}</span>
          </div>
        </div>
      ) : (
        <div
          className="panel-subtle"
          style={{
            padding: 'var(--space-lg)',
            display: 'flex',
            flexDirection: 'column',
            gap: 'var(--space-xs)',
            alignItems: 'center',
            textAlign: 'center',
          }}
        >
          <Cpu size={24} color="var(--color-muted)" />
          <span style={{ fontSize: 'var(--text-sm)', color: 'var(--color-ink)' }}>
            {predictionStatus === 'history_validated'
              ? `Ready to predict RUL for ${dataset} Engine #${engineId} at Cycle ${historyValidation.lastObservedCycle}`
              : 'Enter sequential cycle observations to enable RUL inference'}
          </span>
          <span style={{ fontSize: 'var(--text-xs)', color: 'var(--color-muted)' }}>
            Model output is a statistical estimate from frozen {modelInfo?.model_family || 'LightGBM'} weights, not an aviation-certified maintenance directive.
          </span>
        </div>
      )}
    </section>
  );
};
