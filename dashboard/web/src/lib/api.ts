import { getInitData } from './telegram';
import type {
  AccessInviteRecord,
  AccessSummaryResponse,
  AccessUserRecord,
  AccountFilterValue,
  EquityResponse,
  EventsResponse,
  GranularFlag,
  HistoryResponse,
  HistoryResultFilter,
  MeResponse,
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

async function apiRequest<T>(
  path: string,
  options: {
    method?: 'GET' | 'POST' | 'PATCH' | 'DELETE';
    body?: Record<string, unknown>;
    signal?: AbortSignal;
  } = {},
): Promise<T> {
  const headers: Record<string, string> = {
    Accept: 'application/json',
  };
  const initData = getInitData();
  if (initData) {
    headers['X-Telegram-Init-Data'] = initData;
  }
  if (options.body !== undefined) {
    headers['Content-Type'] = 'application/json';
  }

  const response = await fetch(path, {
    method: options.method ?? 'GET',
    headers,
    body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
    signal: options.signal,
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

export function fetchMe(signal?: AbortSignal): Promise<MeResponse> {
  return apiRequest<MeResponse>('/api/me', { signal });
}

export function fetchOverview(signal?: AbortSignal): Promise<OverviewResponse> {
  return apiRequest<OverviewResponse>('/api/overview', { signal });
}

export function fetchPositions(
  account: AccountFilterValue,
  signal?: AbortSignal,
): Promise<PositionsResponse> {
  const params = new URLSearchParams({ account });
  return apiRequest<PositionsResponse>(`/api/positions?${params.toString()}`, { signal });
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
  return apiRequest<HistoryResponse>(`/api/history?${params.toString()}`, { signal });
}

export function fetchStats(
  account: AccountFilterValue,
  signal?: AbortSignal,
): Promise<StatsResponse> {
  const params = new URLSearchParams({ account });
  return apiRequest<StatsResponse>(`/api/stats?${params.toString()}`, { signal });
}

export function fetchEquity(
  account: AccountFilterValue,
  days = 30,
  signal?: AbortSignal,
): Promise<EquityResponse> {
  const params = new URLSearchParams({ account, days: String(days) });
  return apiRequest<EquityResponse>(`/api/equity?${params.toString()}`, { signal });
}

export function fetchEvents(
  account: AccountFilterValue,
  limit = 50,
  signal?: AbortSignal,
): Promise<EventsResponse> {
  const params = new URLSearchParams({ account, limit: String(limit) });
  return apiRequest<EventsResponse>(`/api/events?${params.toString()}`, { signal });
}

export function fetchAccessSummary(signal?: AbortSignal): Promise<AccessSummaryResponse> {
  return apiRequest<AccessSummaryResponse>('/api/access/summary', { signal });
}

export function createAccessInvite(): Promise<AccessInviteRecord> {
  return apiRequest<AccessInviteRecord>('/api/access/invites', { method: 'POST' });
}

export function prepareInviteShare(token: string): Promise<{ prepared_message_id: string }> {
  return apiRequest<{ prepared_message_id: string }>(
    `/api/access/invites/${encodeURIComponent(token)}/prepare`,
    { method: 'POST' },
  );
}

export function revokeAccessInvite(token: string): Promise<{ status: string; token: string }> {
  return apiRequest<{ status: string; token: string }>(
    `/api/access/invites/${encodeURIComponent(token)}`,
    { method: 'DELETE' },
  );
}

export function updateAccessUserFlag(
  userId: number,
  flag: GranularFlag,
  enabled: boolean,
): Promise<{ user: AccessUserRecord }> {
  return apiRequest<{ user: AccessUserRecord }>(`/api/access/users/${userId}/flags`, {
    method: 'PATCH',
    body: { flag, enabled },
  });
}

export function updateAccessUserRole(
  userId: number,
  role: 'admin' | 'viewer',
): Promise<{ user: AccessUserRecord }> {
  return apiRequest<{ user: AccessUserRecord }>(`/api/access/users/${userId}/role`, {
    method: 'PATCH',
    body: { role },
  });
}

export function removeAccessUser(userId: number): Promise<{ status: string; user_id: number }> {
  return apiRequest<{ status: string; user_id: number }>(`/api/access/users/${userId}`, {
    method: 'DELETE',
  });
}
