import { useCallback, useEffect, useRef, useState } from 'react';
import {
  DashboardApiError,
  fetchEquity,
  fetchEvents,
  fetchHistory,
  fetchOverview,
  fetchPositions,
  fetchStats,
} from '../lib/api';
import type {
  AccountFilterValue,
  EquityResponse,
  EventsResponse,
  HistoryResponse,
  HistoryResultFilter,
  OverviewResponse,
  PositionsResponse,
  StatsResponse,
} from '../types/api';

const REFRESH_INTERVAL_MS = 20_000;
const DEFAULT_HISTORY_LIMIT = 25;

export interface DashboardDataState {
  account: AccountFilterValue;
  setAccount: (next: AccountFilterValue) => void;
  equityDays: number;
  setEquityDays: (days: number) => void;
  historyResult: HistoryResultFilter;
  setHistoryResult: (result: HistoryResultFilter) => void;
  historyPage: number;
  setHistoryPage: (page: number) => void;
  historyLimit: number;
  overview: OverviewResponse | null;
  positions: PositionsResponse | null;
  history: HistoryResponse | null;
  stats: StatsResponse | null;
  equity: EquityResponse | null;
  events: EventsResponse | null;
  isLoading: boolean;
  isRefreshing: boolean;
  error: string | null;
  errorStatus: number | null;
  lastUpdatedAt: Date | null;
  refresh: () => Promise<void>;
}

export function useDashboardData(): DashboardDataState {
  const [account, setAccountState] = useState<AccountFilterValue>('all');
  const [equityDays, setEquityDays] = useState<number>(30);
  const [historyResult, setHistoryResultState] = useState<HistoryResultFilter>('all');
  const [historyPage, setHistoryPage] = useState<number>(0);

  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [positions, setPositions] = useState<PositionsResponse | null>(null);
  const [history, setHistory] = useState<HistoryResponse | null>(null);
  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [equity, setEquity] = useState<EquityResponse | null>(null);
  const [events, setEvents] = useState<EventsResponse | null>(null);

  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [isRefreshing, setIsRefreshing] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [errorStatus, setErrorStatus] = useState<number | null>(null);
  const [lastUpdatedAt, setLastUpdatedAt] = useState<Date | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const hasLoadedOnceRef = useRef<boolean>(false);

  const setAccount = useCallback((next: AccountFilterValue) => {
    setAccountState(next);
    setHistoryPage(0);
  }, []);

  const setHistoryResult = useCallback((result: HistoryResultFilter) => {
    setHistoryResultState(result);
    setHistoryPage(0);
  }, []);

  const loadAll = useCallback(async () => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    if (hasLoadedOnceRef.current) {
      setIsRefreshing(true);
    } else {
      setIsLoading(true);
    }

    try {
      const offset = historyPage * DEFAULT_HISTORY_LIMIT;
      const [ov, pos, hist, st, eq, ev] = await Promise.all([
        fetchOverview(controller.signal),
        fetchPositions(account, controller.signal),
        fetchHistory(
          { account, result: historyResult, limit: DEFAULT_HISTORY_LIMIT, offset },
          controller.signal,
        ),
        fetchStats(account, controller.signal),
        fetchEquity(account, equityDays, controller.signal),
        fetchEvents(account, 50, controller.signal),
      ]);

      if (controller.signal.aborted) {
        return;
      }

      setOverview(ov);
      setPositions(pos);
      setHistory(hist);
      setStats(st);
      setEquity(eq);
      setEvents(ev);
      setError(null);
      setErrorStatus(null);
      setLastUpdatedAt(new Date());
      hasLoadedOnceRef.current = true;
    } catch (err) {
      if (controller.signal.aborted) {
        return;
      }
      const message = err instanceof Error ? err.message : 'Не удалось загрузить данные дашборда';
      const status = err instanceof DashboardApiError ? err.status : null;
      setError(message);
      setErrorStatus(status);
    } finally {
      if (!controller.signal.aborted) {
        setIsLoading(false);
        setIsRefreshing(false);
      }
    }
  }, [account, equityDays, historyPage, historyResult]);

  useEffect(() => {
    void loadAll();
    const timer = window.setInterval(() => {
      if (errorStatus === 401 || errorStatus === 403) {
        return;
      }
      void loadAll();
    }, REFRESH_INTERVAL_MS);

    return () => {
      window.clearInterval(timer);
      abortRef.current?.abort();
    };
  }, [loadAll, errorStatus]);

  return {
    account,
    setAccount,
    equityDays,
    setEquityDays,
    historyResult,
    setHistoryResult,
    historyPage,
    setHistoryPage,
    historyLimit: DEFAULT_HISTORY_LIMIT,
    overview,
    positions,
    history,
    stats,
    equity,
    events,
    isLoading,
    isRefreshing,
    error,
    errorStatus,
    lastUpdatedAt,
    refresh: loadAll,
  };
}
