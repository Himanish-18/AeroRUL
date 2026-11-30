import React, { useState, useEffect } from 'react';
import { DatasetId, VALID_DATASETS } from '../../lib/data/types';
import { ApiConnectionStatus, ModelInfo } from '../../lib/inference/types';
import { parseStrictPositiveInteger } from '../../lib/inference/validation';
import { PredictionModelContext } from './PredictionModelContext';
import {
  AlertTriangle,
  CheckCircle2,
  Database,
  RefreshCw,
  Server,
  WifiOff,
} from 'lucide-react';

interface PredictionSetupProps {
  activeDataset: DatasetId;
  activeEngineId: number;
  historyCount: number;
  modelInfo: ModelInfo | null;
  apiStatus: ApiConnectionStatus;
  apiError: string | null;
  modelsLoading: boolean;
  onRetryHealth: () => void;
  onRequestDatasetChange: (nextDataset: DatasetId) => void;
  onRequestEngineIdChange: (nextEngineId: number) => void;
  pendingDatasetSwitch: DatasetId | null;
  onConfirmDatasetSwitch: () => void;
  onCancelDatasetSwitch: () => void;
}

export const PredictionSetup: React.FC<PredictionSetupProps> = ({
  activeDataset,
  activeEngineId,
  historyCount,
  modelInfo,
  apiStatus,
  apiError,
  modelsLoading,
  onRetryHealth,
  onRequestDatasetChange,
  onRequestEngineIdChange,
  pendingDatasetSwitch,
  onConfirmDatasetSwitch,
  onCancelDatasetSwitch,
}) => {
  const [engineInput, setEngineInput] = useState<string>(String(activeEngineId));
  const [engineError, setEngineError] = useState<string | null>(null);
  const [pendingEngineId, setPendingEngineId] = useState<number | null>(null);

  useEffect(() => {
    setEngineInput(String(activeEngineId));
    setEngineError(null);
    setPendingEngineId(null);
  }, [activeEngineId]);

  const handleEngineInputChange = (val: string) => {
    setEngineInput(val);
    const parsed = parseStrictPositiveInteger(val);
    if (parsed === null) {
      setEngineError('Engine ID must be a positive integer (>= 1).');
      return;
    }
    setEngineError(null);

    if (parsed === activeEngineId) {
      setPendingEngineId(null);
      return;
    }

    if (historyCount === 0) {
      onRequestEngineIdChange(parsed);
    } else {
      setPendingEngineId(parsed);
    }
  };

  const handleConfirmEngineChange = () => {
    if (pendingEngineId !== null) {
      onRequestEngineIdChange(pendingEngineId);
      setPendingEngineId(null);
    }
  };

  const handleCancelEngineChange = () => {
    setPendingEngineId(null);
    setEngineInput(String(activeEngineId));
    setEngineError(null);
  };

  return (
    <section
      className="panel"
      style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-md)' }}
      aria-label="Engine configuration panel"
    >
      {/* Top Row: Workspace heading + Backend API status */}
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
          <h2 style={{ fontSize: 'var(--text-lg)', color: 'var(--color-ink)', margin: 0 }}>
            Engine Configuration &amp; Frozen Model Context
          </h2>
          <p style={{ fontSize: 'var(--text-xs)', color: 'var(--color-muted)', margin: '2px 0 0 0' }}>
            Configure target subset and engine identifier before recording sequential cycle measurements.
          </p>
        </div>

        {/* Live API Connectivity Indicator */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-xs)', flexWrap: 'wrap' }}>
          {apiStatus === 'checking' || modelsLoading ? (
            <span className="chip chip-cool" data-testid="api-status-badge">
              <RefreshCw size={12} />
              Checking inference API…
            </span>
          ) : apiStatus === 'available' ? (
            <span className="chip chip-ok" data-testid="api-status-badge">
              <CheckCircle2 size={12} />
              Inference API connected
            </span>
          ) : (
            <span className="chip chip-bad" data-testid="api-status-badge">
              <WifiOff size={12} />
              Inference API unavailable
            </span>
          )}

          <button
            type="button"
            className="btn btn-sm"
            onClick={onRetryHealth}
            disabled={apiStatus === 'checking'}
            aria-label="Check inference API connection"
            id="btn-recheck-api"
          >
            <Server size={13} />
            Check API
          </button>
        </div>
      </div>

      {/* API Error Alert when unavailable */}
      {apiStatus === 'unavailable' && (
        <div
          className="panel-subtle"
          role="alert"
          style={{
            borderColor: 'var(--color-bad)',
            background: 'var(--color-bad-soft)',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            flexWrap: 'wrap',
            gap: 'var(--space-sm)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'flex-start', gap: 'var(--space-xs)' }}>
            <AlertTriangle size={16} color="var(--color-bad)" style={{ marginTop: '2px', flexShrink: 0 }} />
            <div style={{ fontSize: 'var(--text-xs)', color: 'var(--color-ink)' }}>
              <strong>Backend Inference Service Unreachable:</strong>{' '}
              {apiError || 'Start FastAPI with "uvicorn api.main:app --port 8000" to execute live predictions.'}
            </div>
          </div>
          <button type="button" className="btn btn-sm" onClick={onRetryHealth}>
            <RefreshCw size={12} />
            Retry connection
          </button>
        </div>
      )}

      {/* Configuration Controls: Dataset + Engine ID */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))',
          gap: 'var(--space-md)',
          alignItems: 'start',
        }}
      >
        {/* Dataset Selector */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-2xs)' }}>
          <label
            style={{
              fontSize: 'var(--text-xs)',
              color: 'var(--color-muted)',
              display: 'flex',
              alignItems: 'center',
              gap: '4px',
            }}
          >
            <Database size={12} />
            Target Dataset Model
          </label>
          <div
            role="group"
            aria-label="Configure prediction dataset"
            style={{
              display: 'inline-flex',
              flexWrap: 'wrap',
              gap: '4px',
              padding: '3px',
              borderRadius: 'var(--radius-pill)',
              background: 'var(--color-paper-3)',
              border: 'var(--rule-hair) solid var(--color-rule)',
              width: 'fit-content',
            }}
          >
            {VALID_DATASETS.map((ds) => {
              const selected = ds === activeDataset;
              return (
                <button
                  key={ds}
                  type="button"
                  id={`live-dataset-btn-${ds}`}
                  aria-pressed={selected}
                  onClick={() => onRequestDatasetChange(ds)}
                  style={{
                    height: '30px',
                    padding: '0 var(--space-sm)',
                    borderRadius: 'var(--radius-sm)',
                    border: 'none',
                    fontFamily: 'var(--font-outlier)',
                    fontSize: 'var(--text-xs)',
                    fontWeight: selected ? 600 : 400,
                    background: selected ? 'var(--color-accent)' : 'transparent',
                    color: selected ? 'var(--color-accent-ink)' : 'var(--color-ink-2)',
                    cursor: 'pointer',
                  }}
                >
                  {ds}
                </button>
              );
            })}
          </div>
          <span style={{ fontSize: 'var(--text-xs)', color: 'var(--color-muted)' }}>
            Active session locked to <strong>{activeDataset}</strong> ({historyCount} cycle{historyCount === 1 ? '' : 's'} entered)
          </span>
        </div>

        {/* Engine Identifier */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-2xs)' }}>
          <label
            htmlFor="input-live-engine-id"
            style={{ fontSize: 'var(--text-xs)', color: 'var(--color-muted)' }}
          >
            Engine Identifier (unit_id)
          </label>
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-xs)' }}>
            <input
              id="input-live-engine-id"
              type="text"
              inputMode="numeric"
              className="input-text measured"
              value={engineInput}
              onChange={(e) => handleEngineInputChange(e.target.value)}
              aria-invalid={Boolean(engineError)}
              aria-describedby={engineError ? 'error-live-engine-id' : undefined}
              style={{
                width: '140px',
                borderColor: engineError ? 'var(--color-bad)' : undefined,
              }}
            />
            <span className="chip measured" style={{ fontSize: 'var(--text-xs)' }}>
              Active Engine #{activeEngineId}
            </span>
          </div>
          {engineError ? (
            <span
              id="error-live-engine-id"
              role="alert"
              style={{ fontSize: 'var(--text-xs)', color: 'var(--color-bad)' }}
            >
              {engineError}
            </span>
          ) : (
            <span style={{ fontSize: 'var(--text-xs)', color: 'var(--color-muted)' }}>
              Positive integer bound to all sequential observations in this session.
            </span>
          )}
        </div>
      </div>

      {/* Confirmation Banner for Dataset Switch with Existing History */}
      {pendingDatasetSwitch && pendingDatasetSwitch !== activeDataset && (
        <div
          className="panel-subtle"
          role="alertdialog"
          aria-label="Confirm dataset change"
          style={{
            borderColor: 'var(--color-accent)',
            background: 'var(--color-accent-soft)',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            flexWrap: 'wrap',
            gap: 'var(--space-sm)',
          }}
        >
          <div style={{ fontSize: 'var(--text-xs)', color: 'var(--color-ink)' }}>
            <strong>Discard {activeDataset} history?</strong> Switching to{' '}
            <strong>{pendingDatasetSwitch}</strong> requires clearing your {historyCount} recorded{' '}
            {activeDataset} observation{historyCount === 1 ? '' : 's'} because feature schemas and normalization are dataset-specific.
          </div>
          <div style={{ display: 'flex', gap: 'var(--space-xs)' }}>
            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={onConfirmDatasetSwitch}
              id="btn-confirm-dataset-switch"
            >
              Discard &amp; switch to {pendingDatasetSwitch}
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={onCancelDatasetSwitch}
              id="btn-cancel-dataset-switch"
            >
              Keep {activeDataset} history
            </button>
          </div>
        </div>
      )}

      {/* Confirmation Banner for Engine ID Change with Existing History */}
      {pendingEngineId !== null && pendingEngineId !== activeEngineId && (
        <div
          className="panel-subtle"
          role="alertdialog"
          aria-label="Confirm engine ID change"
          style={{
            borderColor: 'var(--color-accent)',
            background: 'var(--color-accent-soft)',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            flexWrap: 'wrap',
            gap: 'var(--space-sm)',
          }}
        >
          <div style={{ fontSize: 'var(--text-xs)', color: 'var(--color-ink)' }}>
            <strong>Reset history for Engine #{pendingEngineId}?</strong> All {historyCount} cycle(s) currently belong to Engine #{activeEngineId}. Switching engine identifier clears current history.
          </div>
          <div style={{ display: 'flex', gap: 'var(--space-xs)' }}>
            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={handleConfirmEngineChange}
              id="btn-confirm-engine-switch"
              style={{ whiteSpace: 'nowrap' }}
            >
              Confirm Change
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={handleCancelEngineChange}
              id="btn-cancel-engine-switch"
            >
              Keep Engine #{activeEngineId}
            </button>
          </div>
        </div>
      )}

      {/* Frozen Model Metadata Context */}
      <PredictionModelContext dataset={activeDataset} modelInfo={modelInfo} />
    </section>
  );
};
