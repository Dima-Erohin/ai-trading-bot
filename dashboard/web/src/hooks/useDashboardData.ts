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
import { DashboardWsClient } from '../lib/ws';
import type {
  AccountFilterValue,
  ConnectionStatus,
  EquityResponse,
  EventsResponse,
  HistoryResponse,
  HistoryResultFilter,
  OverviewResponse,
  PositionsResponse,
  StatsResponse,
  WsFullDataPayload,
  WsLiveDataPayload,
} from '../types/api';

const FALLBACK_POLL_INTERVAL_MS = 20_000;
const DEFAULT_HISTORY_LIMIT = 25;
const DEFAULT_EVENTS_LIMIT = 50;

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
  connectionStatus: ConnectionStatus;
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
  const [connectionStatus, setConnectionStatus] = useState<ConnectionStatus>('connecting');
  const [lastUpdatedAt, setLastUpdatedAt] = useState<Date | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const wsClientRef = useRef<DashboardWsClient | null>(null);
  const refreshTimerRef = useRef<number | null>(null);
  const hasLoadedOnceRef = useRef<boolean>(false);
  const errorStatusRef = useRef<number | null>(null);
  const paramsRef = useRef({
    account,
    equityDays,
    historyResult,
    historyLimit: DEFAULT_HISTORY_LIMIT,
    historyOffset: historyPage * DEFAULT_HISTORY_LIMIT,
    eventsLimit: DEFAULT_EVENTS_LIMIT,
  });

  paramsRef.current = {
    account,
    equityDays,
    historyResult,
    historyLimit: DEFAULT_HISTORY_LIMIT,
    historyOffset: historyPage * DEFAULT_HISTORY_LIMIT,
    eventsLimit: DEFAULT_EVENTS_LIMIT,
  };
  errorStatusRef.current = errorStatus;

  const clearRefreshFeedbackTimer = useCallback(() => {
    if (refreshTimerRef.current !== null) {
      window.clearTimeout(refreshTimerRef.current);
      refreshTimerRef.current = null;
    }
  }, []);

  const applyFullPayload = useCallback(
    (payload: WsFullDataPayload) => {
      setOverview(payload.overview);
      setPositions(payload.positions);
      setHistory(payload.history);
      setStats(payload.stats);
      setEquity(payload.equity);
      setEvents(payload.events);
      setError(null);
      setErrorStatus(null);
      setLastUpdatedAt(new Date());
      setIsLoading(false);
      setIsRefreshing(false);
      clearRefreshFeedbackTimer();
      hasLoadedOnceRef.current = true;
    },
    [clearRefreshFeedbackTimer],
  );

  const applyLivePayload = useCallback((payload: WsLiveDataPayload) => {
    setOverview(payload.overview);
    setPositions(payload.positions);
    setError(null);
    setErrorStatus(null);
    setLastUpdatedAt(new Date());
  }, []);

  const setAccount = useCallback((next: AccountFilterValue) => {
    setAccountState(next);
    setHistoryPage(0);
  }, []);

  const setHistoryResult = useCallback((result: HistoryResultFilter) => {
    setHistoryResultState(result);
    setHistoryPage(0);
  }, []);

  const loadAllRest = useCallback(
    async (silent = false) => {
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      if (!silent) {
        if (hasLoadedOnceRef.current) {
          setIsRefreshing(true);
        } else {
          setIsLoading(true);
        }
      }

      const p = paramsRef.current;
      try {
        const [ov, pos, hist, st, eq, ev] = await Promise.all([
          fetchOverview(controller.signal),
          fetchPositions(p.account, controller.signal),
          fetchHistory(
            {
              account: p.account,
              result: p.historyResult,
              limit: p.historyLimit,
              offset: p.historyOffset,
            },
            controller.signal,
          ),
          fetchStats(p.account, controller.signal),
          fetchEquity(p.account, p.equityDays, controller.signal),
          fetchEvents(p.account, p.eventsLimit, controller.signal),
        ]);

        if (controller.signal.aborted) {
          return;
        }

        applyFullPayload({
          overview: ov,
          positions: pos,
          history: hist,
          stats: st,
          equity: eq,
          events: ev,
        });
      } catch (err) {
        if (controller.signal.aborted) {
          return;
        }
        const message = err instanceof Error ? err.message : 'Не удалось загрузить данные дашборда';
        const status = err instanceof DashboardApiError ? err.status : null;
        setError(message);
        setErrorStatus(status);
        setIsLoading(false);
        setIsRefreshing(false);
      }
    },
    [applyFullPayload],
  );

  const probeUnauthorizedDetail = useCallback(async (fallbackReason: string) => {
    try {
      await fetchOverview();
      // Unexpectedly succeeded via REST despite WS 4001
      setError(fallbackReason);
      setErrorStatus(401);
    } catch (err) {
      const message = err instanceof Error ? err.message : fallbackReason;
      const status = err instanceof DashboardApiError ? err.status : 401;
      setError(message);
      setErrorStatus(status);
    } finally {
      setIsLoading(false);
      setIsRefreshing(false);
    }
  }, []);

  // Lifecycle: WebSocket primary transport + Telegram WebView visibility/online reconnection
  useEffect(() => {
    const client = new DashboardWsClient(paramsRef.current, {
      onStatusChange: (nextStatus) => {
        setConnectionStatus(nextStatus);
      },
      onSnapshot: (payload) => {
        applyFullPayload(payload);
      },
      onLive: (payload) => {
        applyLivePayload(payload);
      },
      onDbUpdate: (payload) => {
        applyFullPayload(payload);
      },
      onUnauthorized: (reason) => {
        void probeUnauthorizedDetail(reason);
      },
    });

    wsClientRef.current = client;
    client.start();

    const handleVisibilityOrOnline = () => {
      if (document.visibilityState === 'hidden') {
        return;
      }
      if (errorStatusRef.current === 401 || errorStatusRef.current === 403) {
        return;
      }
      client.reconnectNow(false);
    };

    document.addEventListener('visibilitychange', handleVisibilityOrOnline);
    window.addEventListener('online', handleVisibilityOrOnline);

    return () => {
      document.removeEventListener('visibilitychange', handleVisibilityOrOnline);
      window.removeEventListener('online', handleVisibilityOrOnline);
      clearRefreshFeedbackTimer();
      abortRef.current?.abort();
      client.stop();
      wsClientRef.current = null;
    };
  }, [applyFullPayload, applyLivePayload, clearRefreshFeedbackTimer, probeUnauthorizedDetail]);

  // Push account/filter changes immediately over WS (or REST when in fallback)
  const isFirstFilterEffectRef = useRef(true);
  useEffect(() => {
    if (isFirstFilterEffectRef.current) {
      isFirstFilterEffectRef.current = false;
      return;
    }
    const client = wsClientRef.current;
    const sent = client?.updateSubscription(paramsRef.current) ?? false;
    if (!sent && errorStatusRef.current !== 401 && errorStatusRef.current !== 403) {
      void loadAllRest(true);
    }
  }, [account, equityDays, historyResult, historyPage, loadAllRest]);

  // Quiet REST fallback polling when WS is temporarily unavailable
  useEffect(() => {
    if (connectionStatus !== 'fallback') {
      return;
    }
    if (errorStatus === 401 || errorStatus === 403) {
      return;
    }

    void loadAllRest(hasLoadedOnceRef.current);
    const timer = window.setInterval(() => {
      if (errorStatusRef.current === 401 || errorStatusRef.current === 403) {
        return;
      }
      void loadAllRest(true);
    }, FALLBACK_POLL_INTERVAL_MS);

    return () => {
      window.clearInterval(timer);
    };
  }, [connectionStatus, errorStatus, loadAllRest]);

  const refresh = useCallback(async () => {
    const client = wsClientRef.current;
    if (client && client.isLive()) {
      setIsRefreshing(true);
      clearRefreshFeedbackTimer();
      refreshTimerRef.current = window.setTimeout(() => {
        setIsRefreshing(false);
        refreshTimerRef.current = null;
      }, 3_000);
      if (client.requestRefresh(paramsRef.current)) {
        return;
      }
    }

    // Fallback or AccessDenied retry: reload via REST and re-attempt WS handshake
    const wasAuthError = errorStatusRef.current === 401 || errorStatusRef.current === 403;
    await loadAllRest(false);
    if (client) {
      client.reconnectNow(wasAuthError);
    }
  }, [clearRefreshFeedbackTimer, loadAllRest]);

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
    connectionStatus,
    lastUpdatedAt,
    refresh,
  };
}
