import React, { useState, useEffect, useCallback } from 'react';
import { DatasetId, VALID_DATASETS, AppView, VALID_VIEWS } from './lib/data/types';
import { AppShell } from './components/layout/AppShell';
import { OverviewDashboard } from './features/overview/OverviewDashboard';
import { EnginePredictionsPage } from './features/predictions/EnginePredictionsPage';
import { ModelEvaluationPage } from './features/models/ModelEvaluationPage';
import { FeatureIntelligencePage } from './features/feature-intelligence/FeatureIntelligencePage';
import { DatasetExplorerPage } from './features/datasets/DatasetExplorerPage';
import { LivePredictionPage } from './features/live-prediction/LivePredictionPage';

function getInitialDataset(): DatasetId {
  try {
    const params = new URLSearchParams(window.location.search);
    const ds = params.get('dataset') as DatasetId | null;
    if (ds && VALID_DATASETS.includes(ds)) {
      return ds;
    }
  } catch {
    // fallback to FD001 if window.location is unavailable
  }
  return 'FD001';
}

function getInitialView(): AppView {
  try {
    const params = new URLSearchParams(window.location.search);
    const raw = params.get('view');
    if (raw === 'feature-intelligence' || raw === 'features') {
      return 'features';
    }
    if (raw === 'datasets' || raw === 'dataset' || raw === 'data') {
      return 'datasets';
    }
    if (raw === 'live-prediction' || raw === 'live' || raw === 'predict') {
      return 'live-prediction';
    }
    const v = raw as AppView | null;
    if (v && VALID_VIEWS.includes(v)) {
      return v;
    }
  } catch {
    // fallback to overview
  }
  return 'overview';
}

export const App: React.FC = () => {
  const [selectedDataset, setSelectedDataset] = useState<DatasetId>(getInitialDataset);
  const [currentView, setCurrentView] = useState<AppView>(getInitialView);

  // Sync state to URL query parameter
  const updateUrlParams = useCallback((view: AppView, dataset: DatasetId) => {
    try {
      const url = new URL(window.location.href);
      url.searchParams.set('view', view);
      url.searchParams.set('dataset', dataset);
      window.history.pushState({}, '', url.pathname + url.search);
    } catch {
      // Ignore if URL manipulations fail
    }
  }, []);

  const handleSelectDataset = useCallback((dataset: DatasetId) => {
    setSelectedDataset(dataset);
    updateUrlParams(currentView, dataset);
  }, [currentView, updateUrlParams]);

  const handleNavigate = useCallback((view: AppView) => {
    setCurrentView(view);
    updateUrlParams(view, selectedDataset);
  }, [selectedDataset, updateUrlParams]);

  // Ensure URL query parameters reflect initial view and dataset on mount
  useEffect(() => {
    try {
      const params = new URLSearchParams(window.location.search);
      const hasView = params.has('view');
      const hasDs = params.has('dataset');
      if (!hasView || !hasDs) {
        const url = new URL(window.location.href);
        if (!hasView) url.searchParams.set('view', currentView);
        if (!hasDs) url.searchParams.set('dataset', selectedDataset);
        window.history.replaceState({}, '', url.pathname + url.search);
      }
    } catch {
      // Ignore if URL manipulations fail
    }
  }, [currentView, selectedDataset]);

  // Sync state when browser forward/back button is used
  useEffect(() => {
    const onPopState = () => {
      setSelectedDataset(getInitialDataset());
      setCurrentView(getInitialView());
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  return (
    <AppShell
      currentView={currentView}
      onNavigate={handleNavigate}
      selectedDataset={selectedDataset}
      onSelectDataset={handleSelectDataset}
      frozenTimestamp="2026-10-27 00:35:50"
    >
      {currentView === 'models' ? (
        <ModelEvaluationPage selectedDataset={selectedDataset} />
      ) : currentView === 'predictions' ? (
        <EnginePredictionsPage selectedDataset={selectedDataset} />
      ) : currentView === 'features' ? (
        <FeatureIntelligencePage selectedDataset={selectedDataset} />
      ) : currentView === 'datasets' ? (
        <DatasetExplorerPage selectedDataset={selectedDataset} onSelectDataset={handleSelectDataset} />
      ) : currentView === 'live-prediction' ? (
        <LivePredictionPage selectedDataset={selectedDataset} onSelectDataset={handleSelectDataset} />
      ) : (
        <OverviewDashboard selectedDataset={selectedDataset} />
      )}
    </AppShell>
  );
};
