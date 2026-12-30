export type AccountFilterValue = 'all' | 'demo_1pct' | 'demo_2pct' | (string & {});

export type HistoryResultFilter = 'all' | 'win' | 'loss';

export type ServiceStatus = 'online' | 'degraded' | 'offline';

export interface LastScanSummary {
  timestamp_utc: string | null;
  source: string | null;
  status: string | null;
  duration_sec: number | null;
  symbols_loaded: number;
  candidates_total: number;
  candidates_passed: number;
  orders_opened: number;
  error_message: string | null;
}

export interface AccountOverview {
  account: string;
  label: string;
  server: string | null;
  status: string;
  mt5_connected: boolean;
  last_tick_utc: string | null;
  last_error: string | null;
  balance: number | null;
  equity: number | null;
  floating_pnl: number | null;
  margin_free: number | null;
  open_positions_count: number;
}

export interface OverviewTotals {
  balance: number | null;
  equity: number | null;
  floating_pnl: number | null;
  margin_free: number | null;
  open_positions_count: number;
}

export interface OverviewResponse {
  service_status: ServiceStatus;
  heartbeat_age_sec: number | null;
  updated_at_utc: string | null;
  broker_type: string | null;
  api_target: string | null;
  last_scan: LastScanSummary | null;
  accounts: AccountOverview[];
  totals: OverviewTotals;
}

export interface OpenPosition {
  account: string;
  account_label: string;
  position_id: number | null;
  ticket: number | null;
  symbol: string;
  broker_symbol: string;
  direction: 'LONG' | 'SHORT' | string;
  volume: number | null;
  entry_price: number;
  current_price: number | null;
  sl: number;
  tp: number;
  floating_pnl_usd: number | null;
  floating_pnl_r: number | null;
  pips?: number | null;
  swap: number | null;
  commission: number | null;
  opened_at_utc: string | null;
}

export interface PositionsResponse {
  account: string;
  updated_at_utc: string | null;
  count: number;
  positions: OpenPosition[];
}

export interface ClosedTrade {
  id: number;
  account: string;
  account_label: string;
  symbol: string;
  broker_symbol: string;
  direction: 'LONG' | 'SHORT' | string;
  volume: number | null;
  entry_price: number;
  exit_price: number | null;
  sl?: number | null;
  tp?: number | null;
  pnl_usd: number | null;
  pnl_r: number;
  pips?: number | null;
  commission: number | null;
  swap: number | null;
  spread_pips: number | null;
  slippage_pips: number | null;
  close_reason: string;
  opened_at_utc: string | null;
  closed_at_utc: string | null;
}

export interface HistoryResponse {
  account: string;
  result: HistoryResultFilter;
  total: number;
  limit: number;
  offset: number;
  trades: ClosedTrade[];
}

export interface DirectionPerformance {
  trades_count: number;
  wins: number;
  winrate: number;
  total_r: number;
}

export interface PerformanceStats {
  label?: string;
  trades_count: number;
  wins: number;
  losses: number;
  breakevens: number;
  winrate: number;
  total_r: number;
  avg_r?: number | null;
  total_usd: number | null;
  profit_factor: number | null;
  max_drawdown_r: number;
  max_drawdown_pct: number | null;
  max_drawdown_usd: number | null;
  avg_spread_pips: number | null;
  avg_slippage_pips: number | null;
  total_commission: number | null;
  total_swap: number | null;
  by_direction?: Record<string, DirectionPerformance>;
}

export interface StatsResponse {
  account: string;
  summary: PerformanceStats;
  accounts: Record<string, PerformanceStats>;
}

export interface EquityPoint {
  timestamp_utc: string;
  balance: number;
  equity: number;
  floating_pnl: number;
  margin_free: number | null;
  open_positions_count: number;
}

export interface CombinedEquityPoint {
  timestamp_utc: string;
  total_equity: number;
  [accountKey: string]: string | number;
}

export interface EquityResponse {
  account: string;
  days: number;
  series: Record<string, EquityPoint[]>;
  combined: CombinedEquityPoint[];
}

export type EventSeverity = 'info' | 'success' | 'warning' | 'error';

export type ScanCandidateDirection = 'LONG' | 'SHORT' | 'NEUTRAL';

export type ScanCandidateVerdict = 'ACTIONABLE' | 'WAITING' | 'REJECTED' | 'NEUTRAL';

export type ScanSpreadSource = 'live' | 'static';

export interface ScanScreenerStats {
  total_loaded: number | null;
  low_vol_filtered: number | null;
  analyzed_count: number | null;
}

export interface ScanCandidateSummary {
  rank: number;
  symbol: string;
  direction: ScanCandidateDirection;
  verdict: ScanCandidateVerdict;
  reject_reason: string | null;
  confidence: number | null;
  adx_1h: number | null;
  r2: number | null;
  spread_pips: number | null;
  spread_source: ScanSpreadSource | null;
}

export interface ScanRunDetails {
  feed_group: string | null;
  data_source: string | null;
  live_spreads_count: number | null;
  screener: ScanScreenerStats | null;
  top_candidates: ScanCandidateSummary[];
}

export interface DashboardEvent {
  id: string;
  kind: 'event' | 'scan';
  account: string;
  account_label: string;
  timestamp_utc: string;
  event_type: string;
  severity: EventSeverity;
  symbol: string | null;
  message: string;
  details: Record<string, unknown> | null;
  scan_details?: ScanRunDetails | null;
}

export interface EventsResponse {
  account: string;
  count: number;
  events: DashboardEvent[];
}

export type UserRole = 'super_admin' | 'admin' | 'viewer';

export type GranularFlag =
  | 'can_view_account'
  | 'can_invite'
  | 'can_pause'
  | 'can_close_all'
  | 'can_view_tech';

export interface UserPermissions {
  can_view_account: boolean;
  can_invite: boolean;
  can_pause: boolean;
  can_close_all: boolean;
  can_view_tech: boolean;
  can_manage_users: boolean;
  can_manage_admins: boolean;
}

export interface MeResponse {
  user_id: number;
  username: string | null;
  first_name: string | null;
  role: UserRole;
  permissions: UserPermissions;
}

export interface AccessUserRecord {
  user_id: number;
  username: string | null;
  first_name: string | null;
  role: UserRole;
  can_view_account: boolean;
  can_invite: boolean;
  can_pause: boolean;
  can_close_all: boolean;
  can_view_tech: boolean;
  invited_by: number | null;
  created_at: string;
  last_seen_at: string | null;
  permissions: UserPermissions;
}

export interface AccessInviteRecord {
  token: string;
  url: string;
  share_text: string;
  prepared_message_id?: string | null;
  created_by: number;
  creator_username?: string | null;
  creator_first_name?: string | null;
  created_at: string;
  expires_at: string;
}

export interface AccessSummaryResponse {
  me: MeResponse;
  invites: AccessInviteRecord[];
  users: AccessUserRecord[];
}

export type ConnectionStatus = 'live' | 'connecting' | 'reconnecting' | 'fallback';

export interface WsFullDataPayload {
  overview: OverviewResponse;
  positions: PositionsResponse;
  equity: EquityResponse;
  history: HistoryResponse;
  stats: StatsResponse;
  events: EventsResponse;
}

export interface WsLiveDataPayload {
  overview: OverviewResponse;
  positions: PositionsResponse;
}

export type WsServerMessage =
  | {
      type: 'snapshot';
      account: string;
      server_time: string;
      me?: MeResponse;
      data: WsFullDataPayload;
    }
  | {
      type: 'live';
      account: string;
      server_time: string;
      data: WsLiveDataPayload;
    }
  | {
      type: 'db_update';
      account: string;
      server_time: string;
      me?: MeResponse;
      data: WsFullDataPayload;
    }
  | {
      type: 'ping';
      server_time?: string;
    }
  | {
      type: 'pong';
      server_time?: string;
    };
