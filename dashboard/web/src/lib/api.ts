import { getInitData } from './telegram';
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

export class DashboardApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'DashboardApiError';
    this.status = status;
  }
}

async function apiGet<T>(path: string, signal?: AbortSignal): Promise<T> {
  const headers: Record<string, string> = {
    Accept: 'application/json',
  };
  const initData = getInitData();
  if (initData) {
    headers['X-Telegram-Init-Data'] = initData;
  }

  const response = await fetch(path, {
    method: 'GET',
    headers,
    signal,
  });

  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const body = (await response.json()) as { detail?: string };
      if (body?.detail) {
        detail = body.detail;
      }
    } catch {
      // Ignore non-JSON error body
    }
    throw new DashboardApiError(detail, response.status);
  }

  return (await response.json()) as T;
}

export function fetchOverview(signal?: AbortSignal): Promise<OverviewResponse> {
  return apiGet<OverviewResponse>('/api/overview', signal);
}

export function fetchPositions(
  account: AccountFilterValue,
  signal?: AbortSignal,
): Promise<PositionsResponse> {
  const params = new URLSearchParams({ account });
  return apiGet<PositionsResponse>(`/api/positions?${params.toString()}`, signal);
}

export function fetchHistory(
  options: {
    account: AccountFilterValue;
    result: HistoryResultFilter;
    limit: number;
    offset: number;
  },
  signal?: AbortSignal,
): Promise<HistoryResponse> {
  const params = new URLSearchParams({
    account: options.account,
    result: options.result,
    limit: String(options.limit),
    offset: String(options.offset),
  });
  return apiGet<HistoryResponse>(`/api/history?${params.toString()}`, signal);
}

export function fetchStats(
  account: AccountFilterValue,
  signal?: AbortSignal,
): Promise<StatsResponse> {
  const params = new URLSearchParams({ account });
  return apiGet<StatsResponse>(`/api/stats?${params.toString()}`, signal);
}

export function fetchEquity(
  account: AccountFilterValue,
  days = 30,
  signal?: AbortSignal,
): Promise<EquityResponse> {
  const params = new URLSearchParams({ account, days: String(days) });
  return apiGet<EquityResponse>(`/api/equity?${params.toString()}`, signal);
}

export function fetchEvents(
  account: AccountFilterValue,
  limit = 50,
  signal?: AbortSignal,
): Promise<EventsResponse> {
  const params = new URLSearchParams({ account, limit: String(limit) });
  return apiGet<EventsResponse>(`/api/events?${params.toString()}`, signal);
}
