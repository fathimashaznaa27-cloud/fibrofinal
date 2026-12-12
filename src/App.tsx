import { useCallback, useEffect, useState } from 'react';
import { AboutPage } from './components/AboutPage';
import { ExplainableAIPage } from './components/ExplainableAIPage';
import { HistoryPage } from './components/HistoryPage';
import { ModelPerformancePage } from './components/ModelPerformancePage';
import { NewAnalysisPage } from './components/NewAnalysisPage';
import { OverviewPage } from './components/OverviewPage';
import { ResultsPage } from './components/ResultsPage';
import { SidebarShell } from './components/SidebarShell';
import { fibrolensApi } from './services/api';
import type {
  AnalysisRecord,
  AppPage,
  DashboardStats,
  HealthStatus,
  PerformanceData,
  RegionAnalysisResult,
  RobustnessTestResponse,
} from './types/fibrolens';

export default function App() {
  const [page, setPage] = useState<AppPage>('overview');
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [stats, setStats] = useState<DashboardStats | null>(null);
  const [statsLoading, setStatsLoading] = useState(true);
  const [history, setHistory] = useState<AnalysisRecord[]>([]);
  const [historyLoading, setHistoryLoading] = useState(true);
  const [performance, setPerformance] = useState<PerformanceData | null>(null);
  const [performanceLoading, setPerformanceLoading] = useState(true);
  const [selectedResult, setSelectedResult] = useState<AnalysisRecord | null>(null);
  const [selectedPreviewUrl, setSelectedPreviewUrl] = useState<string | null>(null);
  const [selectedOriginalFile, setSelectedOriginalFile] = useState<File | null>(null);
  const [robustnessById, setRobustnessById] = useState<
    Record<number, RobustnessTestResponse>
  >({});

  const refreshAll = useCallback(async () => {
    setStatsLoading(true);
    setHistoryLoading(true);
    try {
      const [healthRes, statsRes, historyRes] = await Promise.all([
        fibrolensApi.getHealth(),
        fibrolensApi.getDashboardStats(),
        fibrolensApi.getHistory(),
      ]);
      setHealth(healthRes);
      setStats(statsRes);
      setHistory(historyRes.items);
    } catch {
      // Keep graceful state if backend is still starting up
    } finally {
      setStatsLoading(false);
      setHistoryLoading(false);
    }
  }, []);

  useEffect(() => {
    refreshAll();
    (async () => {
      setPerformanceLoading(true);
      try {
        const perf = await fibrolensApi.getModelPerformance();
        setPerformance(perf);
      } catch {
        setPerformance(null);
      } finally {
        setPerformanceLoading(false);
      }
    })();
  }, [refreshAll]);

  // Poll backend health until FastAPI finishes importing TensorFlow and loading both models
  useEffect(() => {
    if (health?.models_loaded) return;
    const timer = window.setInterval(async () => {
      try {
        const healthRes = await fibrolensApi.getHealth();
        setHealth(healthRes);
        if (healthRes.models_loaded) {
          refreshAll();
        }
      } catch {
        // Backend is still starting up; retry on next tick
      }
    }, 2500);
    return () => window.clearInterval(timer);
  }, [health?.models_loaded, refreshAll]);

  const handleNavigate = (target: AppPage) => {
    setPage(target);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleAnalysisComplete = async (
    record: AnalysisRecord,
    previewUrl: string,
    file: File,
  ) => {
    setSelectedResult(record);
    setSelectedPreviewUrl(previewUrl);
    setSelectedOriginalFile(file);
    await refreshAll();
    setPage('results');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleSelectResult = (record: AnalysisRecord) => {
    setSelectedResult(record);
    setSelectedPreviewUrl(record.image_thumbnail);
    setSelectedOriginalFile(null);
    setPage('results');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleDeleteRecord = async (id: number) => {
    await fibrolensApi.deleteHistoryItem(id);
    if (selectedResult?.id === id) {
      setSelectedResult(null);
      setSelectedPreviewUrl(null);
      setSelectedOriginalFile(null);
    }
    setRobustnessById((prev) => {
      if (!(id in prev)) return prev;
      const next = { ...prev };
      delete next[id];
      return next;
    });
    await refreshAll();
  };

  const handleRegionAnalysisUpdated = (
    analysisId: number,
    updated: RegionAnalysisResult,
  ) => {
    setSelectedResult((prev) =>
      prev && prev.id === analysisId ? { ...prev, region_analysis: updated } : prev,
    );
    setHistory((prev) =>
      prev.map((item) =>
        item.id === analysisId ? { ...item, region_analysis: updated } : item,
      ),
    );
  };

  const handleRobustnessComplete = (
    analysisId: number,
    result: RobustnessTestResponse,
  ) => {
    setRobustnessById((prev) => ({ ...prev, [analysisId]: result }));
  };

  return (
    <SidebarShell currentPage={page} health={health} onNavigate={handleNavigate}>
      {page === 'overview' && (
        <OverviewPage
          stats={stats}
          statsLoading={statsLoading}
          health={health}
          performance={performance}
          onNavigate={handleNavigate}
          onSelectResult={handleSelectResult}
        />
      )}
      {page === 'new-analysis' && (
        <NewAnalysisPage health={health} onAnalysisComplete={handleAnalysisComplete} />
      )}
      {page === 'history' && (
        <HistoryPage
          history={history}
          loading={historyLoading}
          onNavigate={handleNavigate}
          onViewResult={handleSelectResult}
          onDeleteRecord={handleDeleteRecord}
        />
      )}
      {page === 'performance' && (
        <ModelPerformancePage performance={performance} loading={performanceLoading} />
      )}
      {page === 'explainable-ai' && (
        <ExplainableAIPage
          history={history}
          health={health}
          onNavigate={handleNavigate}
          onViewResult={handleSelectResult}
        />
      )}
      {page === 'about' && <AboutPage />}
      {page === 'results' && selectedResult && (
        <ResultsPage
          record={selectedResult}
          previewUrl={selectedPreviewUrl}
          originalFile={selectedOriginalFile}
          robustnessResult={robustnessById[selectedResult.id] ?? null}
          onNavigate={handleNavigate}
          onRegionAnalysisUpdated={handleRegionAnalysisUpdated}
          onRobustnessComplete={handleRobustnessComplete}
        />
      )}
    </SidebarShell>
  );
}