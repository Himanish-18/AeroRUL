import React, { useState, useEffect, useCallback, useMemo, useRef } from 'react';
import { DatasetId } from '../../lib/data/types';
import {
  ApiConnectionStatus,
  CycleDraft,
  CycleFieldKey,
  CycleObservation,
  ModelsApiResponse,
  PredictionApiResponse,
  PredictionStatus,
  RegimeSpec,
} from '../../lib/inference/types';
import {
  checkApiHealth,
  fetchModelsMetadata,
  submitLivePrediction,
} from '../../lib/inference/client';
import {
  createEmptyCycleDraft,
  getNextSuggestedCycle,
  observationToDraft,
  sortHistoryByCycle,
  validateEngineHistory,
} from '../../lib/inference/validation';
import { PredictionSetup } from './PredictionSetup';
import { CycleEntryForm } from './CycleEntryForm';
import { HistoryValidationPanel } from './HistoryValidationPanel';
import { EngineHistoryTable } from './EngineHistoryTable';
import { PredictionResultPanel } from './PredictionResultPanel';

interface LivePredictionPageProps {
  selectedDataset: DatasetId;
  onSelectDataset: (dataset: DatasetId) => void;
}

export const LivePredictionPage: React.FC<LivePredictionPageProps> = ({
  selectedDataset,
  onSelectDataset,
}) => {
  // Active engine session configuration
  const [activeDataset, setActiveDataset] = useState<DatasetId>(selectedDataset);
  const [activeEngineId, setActiveEngineId] = useState<number>(1);
  const [pendingDatasetSwitch, setPendingDatasetSwitch] = useState<DatasetId | null>(null);

  // Manual observation history & active form draft
  const [history, setHistory] = useState<CycleObservation[]>([]);
  const [draft, setDraft] = useState<CycleDraft>(() => createEmptyCycleDraft(1));
  const [editingOriginalCycle, setEditingOriginalCycle] = useState<number | null>(null);
  const [isCopiedDraft, setIsCopiedDraft] = useState<boolean>(false);
  const [inspectedCycle, setInspectedCycle] = useState<number | null>(null);

  // Inference backend connectivity & frozen metadata
  const [apiStatus, setApiStatus] = useState<ApiConnectionStatus>('checking');
  const [apiError, setApiError] = useState<string | null>(null);
  const [modelsLoading, setModelsLoading] = useState<boolean>(true);
  const [modelsResponse, setModelsResponse] = useState<ModelsApiResponse | null>(null);

  // Prediction lifecycle state
  const [predictionStatus, setPredictionStatus] = useState<PredictionStatus>('awaiting_input');
  const [predictionResult, setPredictionResult] = useState<PredictionApiResponse | null>(null);
  const [predictionError, setPredictionError] = useState<string | null>(null);
  const [resultIsStale, setResultIsStale] = useState<boolean>(false);

  const loadBackendContext = useCallback(async () => {
    setApiStatus('checking');
    setApiError(null);
    setModelsLoading(true);
    try {
      const health = await checkApiHealth();
      if (!health.models_loaded || health.status !== 'ok') {
        throw new Error(health.detail || 'Inference backend models are not loaded.');
      }
      const models = await fetchModelsMetadata();
      setModelsResponse(models);
      setApiStatus('available');
      setApiError(null);
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : 'Failed to contact the FastAPI live prediction backend.';
      setApiStatus('unavailable');
      setApiError(msg);
    } finally {
      setModelsLoading(false);
    }
  }, []);

  useEffect(() => {
    loadBackendContext();
  }, [loadBackendContext]);

  const activeModelInfo = modelsResponse?.models[activeDataset] || null;
  const opSettingSpecs = modelsResponse?.op_setting_specifications || {};
  const sensorSpecs = modelsResponse?.sensor_specifications || {};

  // Compute live validation over full ordered history
  const historyValidation = useMemo(() => {
    return validateEngineHistory(history, activeEngineId, activeModelInfo);
  }, [history, activeEngineId, activeModelInfo]);

  // Synchronize predictionStatus cleanly when history changes outside active execution
  useEffect(() => {
    if (predictionStatus === 'prediction_running') return;
    if (predictionResult && !resultIsStale) {
      setPredictionStatus('prediction_completed');
      return;
    }
    if (predictionStatus === 'prediction_failed' && predictionError && !resultIsStale) {
      return;
    }
    setPredictionStatus(historyValidation.isValid ? 'history_validated' : 'awaiting_input');
  }, [
    historyValidation.isValid,
    predictionResult,
    resultIsStale,
    predictionStatus,
    predictionError,
  ]);

  const resetSession = useCallback((nextDataset: DatasetId, nextEngineId: number) => {
    setActiveDataset(nextDataset);
    setActiveEngineId(nextEngineId);
    setHistory([]);
    setDraft(createEmptyCycleDraft(1));
    setEditingOriginalCycle(null);
    setIsCopiedDraft(false);
    setInspectedCycle(null);
    setPredictionResult(null);
    setPredictionError(null);
    setResultIsStale(false);
    setPredictionStatus('awaiting_input');
  }, []);

  // Coordinate TopBar dataset changes safely without silent history loss
  const prevSelectedDatasetRef = useRef<DatasetId>(selectedDataset);
  useEffect(() => {
    if (prevSelectedDatasetRef.current === selectedDataset) {
      return;
    }
    prevSelectedDatasetRef.current = selectedDataset;
    if (selectedDataset === activeDataset) {
      setPendingDatasetSwitch(null);
      return;
    }
    if (history.length === 0) {
      resetSession(selectedDataset, activeEngineId);
      setPendingDatasetSwitch(null);
    } else {
      setPendingDatasetSwitch(selectedDataset);
    }
  }, [selectedDataset, activeDataset, history.length, activeEngineId, resetSession]);

  const handleRequestDatasetChange = (nextDataset: DatasetId) => {
    if (nextDataset === activeDataset) return;
    if (history.length === 0) {
      resetSession(nextDataset, activeEngineId);
      onSelectDataset(nextDataset);
    } else {
      setPendingDatasetSwitch(nextDataset);
    }
  };

  const handleConfirmDatasetSwitch = () => {
    if (!pendingDatasetSwitch) return;
    const targetDs = pendingDatasetSwitch;
    setPendingDatasetSwitch(null);
    resetSession(targetDs, activeEngineId);
    onSelectDataset(targetDs);
  };

  const handleCancelDatasetSwitch = () => {
    setPendingDatasetSwitch(null);
    if (selectedDataset !== activeDataset) {
      onSelectDataset(activeDataset);
    }
  };

  const handleRequestEngineIdChange = (nextEngineId: number) => {
    resetSession(activeDataset, nextEngineId);
  };

  const handleFieldChange = (key: CycleFieldKey, value: string) => {
    setDraft((prev) => ({
      ...prev,
      [key]: value,
    }));
  };

  const handleSelectRegimePreset = (preset: RegimeSpec) => {
    setDraft((prev) => ({
      ...prev,
      op_setting_1: String(preset.op_setting_1),
      op_setting_2: String(preset.op_setting_2),
      op_setting_3: String(preset.op_setting_3),
    }));
  };

  const handleCopyPreviousToDraft = () => {
    if (history.length === 0 || editingOriginalCycle !== null) return;
    const latest = history[history.length - 1];
    const copied = observationToDraft(latest);
    copied.cycle = String(getNextSuggestedCycle(history));
    setDraft(copied);
    setIsCopiedDraft(true);
  };

  const handleSubmitCycle = (obs: CycleObservation) => {
    let updated: CycleObservation[];
    if (editingOriginalCycle !== null) {
      updated = history.map((item) =>
        item.cycle === editingOriginalCycle ? obs : item
      );
      if (inspectedCycle === editingOriginalCycle) {
        setInspectedCycle(obs.cycle);
      }
      setEditingOriginalCycle(null);
    } else {
      updated = [...history, obs];
    }

    const sorted = sortHistoryByCycle(updated);
    setHistory(sorted);
    setDraft(createEmptyCycleDraft(getNextSuggestedCycle(sorted)));
    setIsCopiedDraft(false);
    setPredictionError(null);
    if (predictionResult) {
      setResultIsStale(true);
    }
    setPredictionStatus('awaiting_input');
  };

  const handleEditCycle = (obs: CycleObservation) => {
    setEditingOriginalCycle(obs.cycle);
    setDraft(observationToDraft(obs));
    setIsCopiedDraft(false);
  };

  const handleCancelEdit = () => {
    setEditingOriginalCycle(null);
    setDraft(createEmptyCycleDraft(getNextSuggestedCycle(history)));
    setIsCopiedDraft(false);
  };

  const handleDeleteCycle = (cycleToDelete: number) => {
    const remaining = sortHistoryByCycle(
      history.filter((item) => item.cycle !== cycleToDelete)
    );
    setHistory(remaining);
    if (inspectedCycle === cycleToDelete) {
      setInspectedCycle(null);
    }
    if (editingOriginalCycle === cycleToDelete) {
      setEditingOriginalCycle(null);
      setDraft(createEmptyCycleDraft(getNextSuggestedCycle(remaining)));
    } else if (editingOriginalCycle === null) {
      setDraft((prev) => ({
        ...prev,
        cycle: String(getNextSuggestedCycle(remaining)),
      }));
    }
    setPredictionError(null);
    if (predictionResult) {
      setResultIsStale(true);
    }
    setPredictionStatus('awaiting_input');
  };

  const handleResetCurrentForm = () => {
    setEditingOriginalCycle(null);
    setIsCopiedDraft(false);
    setDraft(createEmptyCycleDraft(getNextSuggestedCycle(history)));
  };

  const handleClearHistory = () => {
    resetSession(activeDataset, activeEngineId);
  };

  const handleRunPrediction = async () => {
    if (!historyValidation.isValid || apiStatus !== 'available') return;

    setPredictionStatus('prediction_running');
    setPredictionError(null);

    try {
      const result = await submitLivePrediction(
        activeDataset,
        activeEngineId,
        historyValidation.effectiveObservations
      );
      setPredictionResult(result);
      setResultIsStale(false);
      setPredictionStatus('prediction_completed');
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : 'Prediction request failed unexpectedly.';
      setPredictionResult(null);
      setResultIsStale(false);
      setPredictionError(msg);
      setPredictionStatus('prediction_failed');
    }
  };

  return (
    <div
      style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-lg)', paddingBottom: 'var(--space-2xl)' }}
      data-testid="live-prediction-page"
    >
      {/* Principal Area 1: Engine Configuration & Frozen Model Metadata */}
      <PredictionSetup
        activeDataset={activeDataset}
        activeEngineId={activeEngineId}
        historyCount={history.length}
        modelInfo={activeModelInfo}
        apiStatus={apiStatus}
        apiError={apiError}
        modelsLoading={modelsLoading}
        onRetryHealth={loadBackendContext}
        onRequestDatasetChange={handleRequestDatasetChange}
        onRequestEngineIdChange={handleRequestEngineIdChange}
        pendingDatasetSwitch={pendingDatasetSwitch}
        onConfirmDatasetSwitch={handleConfirmDatasetSwitch}
        onCancelDatasetSwitch={handleCancelDatasetSwitch}
      />

      {/* Principal Area 2: Sequential Cycle Entry Form */}
      <CycleEntryForm
        dataset={activeDataset}
        engineId={activeEngineId}
        modelInfo={activeModelInfo}
        opSettingSpecifications={opSettingSpecs}
        sensorSpecifications={sensorSpecs}
        existingHistory={history}
        draft={draft}
        editingOriginalCycle={editingOriginalCycle}
        isCopiedDraft={isCopiedDraft}
        onChangeField={handleFieldChange}
        onSelectRegimePreset={handleSelectRegimePreset}
        onCopyPreviousToDraft={handleCopyPreviousToDraft}
        onSubmitCycle={handleSubmitCycle}
        onCancelEdit={handleCancelEdit}
        onResetForm={handleResetCurrentForm}
        onClearHistory={handleClearHistory}
      />

      {/* History Completeness Validation & Inference Action / Result Split Grid */}
      <div
        className="live-inference-split"
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(min(320px, 100%), 1fr))',
          gap: 'var(--space-lg)',
          alignItems: 'start',
        }}
      >
        <HistoryValidationPanel
          dataset={activeDataset}
          engineId={activeEngineId}
          validation={historyValidation}
        />

        <PredictionResultPanel
          dataset={activeDataset}
          engineId={activeEngineId}
          apiStatus={apiStatus}
          historyValidation={historyValidation}
          predictionStatus={predictionStatus}
          predictionResult={predictionResult}
          predictionError={predictionError}
          resultIsStale={resultIsStale}
          modelInfo={activeModelInfo}
          onRunPrediction={handleRunPrediction}
        />
      </div>

      {/* Recorded Sequential Engine History Table & Cycle Inspector */}
      <EngineHistoryTable
        dataset={activeDataset}
        history={history}
        modelInfo={activeModelInfo}
        sensorSpecifications={sensorSpecs}
        inspectedCycle={inspectedCycle}
        editingCycle={editingOriginalCycle}
        onInspectCycle={setInspectedCycle}
        onEditCycle={handleEditCycle}
        onDeleteCycle={handleDeleteCycle}
      />
    </div>
  );
};
