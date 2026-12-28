import { useCallback, useEffect, useRef, useState } from 'react';
import {
  DashboardApiError,
  fetchEquity,
  fetchEvents,
  fetchHistory,
  fetchMe,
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
  MeResponse,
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
  me: MeResponse | null;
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
  refresh: () => Promise<void>;
}

export function useDashboardData(): DashboardDataState {
  const [me, setMe] = useState<MeResponse | null>(null);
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

  const mountedRef = useRef<boolean>(true);
  const abortRef = useRef<AbortController | null>(null);
  const probeAbortRef = useRef<AbortController | null>(null);
  const wsClientRef = useRef<DashboardWsClient | null>(null);
  const refreshTimerRef = useRef<number | null>(null);
  const hasLoadedOnceRef = useRef<boolean>(false);
  const errorStatusRef = useRef<number | null>(null);
  const connectionStatusRef = useRef<ConnectionStatus>(connectionStatus);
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
  connectionStatusRef.current = connectionStatus;

  const clearRefreshFeedbackTimer = useCallback(() => {
    if (refreshTimerRef.current !== null) {
      window.clearTimeout(refreshTimerRef.current);
      refreshTimerRef.current = null;
    }
  }, []);

  const applyFullPayload = useCallback(
    (payload: WsFullDataPayload, nextMe?: MeResponse) => {
      if (!mountedRef.current) {
        return;
      }
      if (nextMe) {
        setMe(nextMe);
      }
      setOverview(payload.overview);
      setPositions(payload.positions);
      setHistory(payload.history);
      setStats(payload.stats);
      setEquity(payload.equity);
      setEvents(payload.events);
      errorStatusRef.current = null;
      setError(null);
      setErrorStatus(null);
      setIsLoading(false);
      setIsRefreshing(false);
      clearRefreshFeedbackTimer();
      hasLoadedOnceRef.current = true;
    },
    [clearRefreshFeedbackTimer],
  );

  const applyLivePayload = useCallback((payload: WsLiveDataPayload) => {
    if (!mountedRef.current) {
      return;
    }
    setOverview(payload.overview);
    setPositions(payload.positions);
    errorStatusRef.current = null;
    setError(null);
    setErrorStatus(null);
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
    async (silent = false): Promise<boolean> => {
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
        const meProfile = await fetchMe(controller.signal);
        if (controller.signal.aborted || !mountedRef.current) {
          return false;
        }

        const canViewTech = Boolean(meProfile.permissions.can_view_tech);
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
          canViewTech
            ? fetchEvents(p.account, p.eventsLimit, controller.signal)
            : Promise.resolve<EventsResponse>({
                account: p.account,
                count: 0,
                events: [],
              }),
        ]);

        if (controller.signal.aborted || !mountedRef.current) {
          return false;
        }

        applyFullPayload(
          {
            overview: ov,
            positions: pos,
            history: hist,
            stats: st,
            equity: eq,
            events: ev,
          },
          meProfile,
        );
        return true;
      } catch (err) {
        if (controller.signal.aborted || !mountedRef.current) {
          return false;
        }
        const message = err instanceof Error ? err.message : 'Не удалось загрузить данные дашборда';
        const status = err instanceof DashboardApiError ? err.status : null;
        if (status === 401 || status === 403) {
          setMe(null);
          setOverview(null);
        }
        errorStatusRef.current = status;
        setError(message);
        setErrorStatus(status);
        setIsLoading(false);
        setIsRefreshing(false);
        return false;
      }
    },
    [applyFullPayload],
  );

  const probeUnauthorizedDetail = useCallback(async (fallbackReason: string, closeCode?: number) => {
    if (!mountedRef.current) {
      return;
    }
    if (closeCode === 4003) {
      setMe(null);
      setOverview(null);
      errorStatusRef.current = 403;
      setError(fallbackReason || 'Access revoked');
      setErrorStatus(403);
      setIsLoading(false);
      setIsRefreshing(false);
      return;
    }

    probeAbortRef.current?.abort();
    const controller = new AbortController();
    probeAbortRef.current = controller;

    try {
      await fetchMe(controller.signal);
      if (controller.signal.aborted || !mountedRef.current) {
        return;
      }
      errorStatusRef.current = 401;
      setError(fallbackReason);
      setErrorStatus(401);
    } catch (err) {
      if (controller.signal.aborted || !mountedRef.current) {
        return;
      }
      const message = err instanceof Error ? err.message : fallbackReason;
      const status = err instanceof DashboardApiError ? err.status : 401;
      setMe(null);
      setOverview(null);
      errorStatusRef.current = status;
      setError(message);
      setErrorStatus(status);
    } finally {
      if (!controller.signal.aborted && mountedRef.current) {
        setIsLoading(false);
        setIsRefreshing(false);
      }
    }
  }, []);

  // Lifecycle: WebSocket primary transport + Telegram WebView visibility/resume recovery
  useEffect(() => {
    mountedRef.current = true;

    const client = new DashboardWsClient(paramsRef.current, {
      onStatusChange: (nextStatus) => {
        if (!mountedRef.current) {
          return;
        }
        connectionStatusRef.current = nextStatus;
        setConnectionStatus(nextStatus);
      },
      onSnapshot: (payload, _serverTime, nextMe, msgAccount) => {
        if (msgAccount && msgAccount !== paramsRef.current.account) {
          return;
        }
        abortRef.current?.abort();
        abortRef.current = null;
        applyFullPayload(payload, nextMe);
      },
      onLive: (payload, _serverTime, msgAccount) => {
        if (msgAccount && msgAccount !== paramsRef.current.account) {
          return;
        }
        abortRef.current?.abort();
        abortRef.current = null;
        applyLivePayload(payload);
      },
      onDbUpdate: (payload, _serverTime, nextMe, msgAccount) => {
        if (msgAccount && msgAccount !== paramsRef.current.account) {
          return;
        }
        abortRef.current?.abort();
        abortRef.current = null;
        applyFullPayload(payload, nextMe);
      },
      onUnauthorized: (reason, closeCode) => {
        void probeUnauthorizedDetail(reason, closeCode);
      },
    });

    wsClientRef.current = client;
    client.start();

    const handleResume = () => {
      if (typeof document !== 'undefined' && document.visibilityState === 'hidden') {
        return;
      }
      if (errorStatusRef.current === 401 || errorStatusRef.current === 403) {
        return;
      }
      client.probeOrReconnect();
    };

    const handleVisibilityChange = () => {
      if (document.visibilityState === 'visible') {
        handleResume();
      }
    };

    const tgWebApp = typeof window !== 'undefined' ? window.Telegram?.WebApp : undefined;

    document.addEventListener('visibilitychange', handleVisibilityChange);
    window.addEventListener('focus', handleResume);
    window.addEventListener('online', handleResume);
    window.addEventListener('pageshow', handleResume);
    tgWebApp?.onEvent?.('activated', handleResume);

    return () => {
      mountedRef.current = false;
      document.removeEventListener('visibilitychange', handleVisibilityChange);
      window.removeEventListener('focus', handleResume);
      window.removeEventListener('online', handleResume);
      window.removeEventListener('pageshow', handleResume);
      tgWebApp?.offEvent?.('activated', handleResume);
      clearRefreshFeedbackTimer();
      abortRef.current?.abort();
      probeAbortRef.current?.abort();
      client.stop();
      wsClientRef.current = null;
    };
  }, [applyFullPayload, applyLivePayload, clearRefreshFeedbackTimer, probeUnauthorizedDetail]);

  // Push account/filter changes immediately over WS (or REST only when in fallback mode)
  const filterKey = JSON.stringify({ account, equityDays, historyResult, historyPage });
  const prevFilterKeyRef = useRef<string>(filterKey);

  useEffect(() => {
    if (prevFilterKeyRef.current === filterKey) {
      return;
    }
    prevFilterKeyRef.current = filterKey;

    const client = wsClientRef.current;
    const sent = client?.updateSubscription(paramsRef.current) ?? false;
    if (
      !sent &&
      connectionStatusRef.current === 'fallback' &&
      errorStatusRef.current !== 401 &&
      errorStatusRef.current !== 403
    ) {
      void loadAllRest(true);
    }
  }, [filterKey, loadAllRest]);

  // Quiet REST fallback polling when WS is temporarily unavailable
  useEffect(() => {
    if (connectionStatus !== 'fallback') {
      return;
    }
    if (errorStatus === 401 || errorStatus === 403) {
      return;
    }

    if (typeof document === 'undefined' || document.visibilityState !== 'hidden') {
      void loadAllRest(hasLoadedOnceRef.current);
    }
    const timer = window.setInterval(() => {
      if (typeof document !== 'undefined' && document.visibilityState === 'hidden') {
        return;
      }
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

    const wasAuthError = errorStatusRef.current === 401 || errorStatusRef.current === 403;
    const ok = await loadAllRest(false);
    if (client && errorStatusRef.current !== 401 && errorStatusRef.current !== 403) {
      client.reconnectNow(wasAuthError && ok);
    }
  }, [clearRefreshFeedbackTimer, loadAllRest]);

  return {
    me,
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
    refresh,
  };
}
