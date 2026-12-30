import type {
  AccountFilterValue,
  AccountOverview,
  EquityResponse,
  OverviewResponse,
  PerformanceStats,
  StatsResponse,
} from '../types/api';

export interface AccountCardModel {
  id: AccountFilterValue;
  title: string;
  riskTag: string;
  balance: number | null;
  equity: number | null;
  floatingPnl: number | null;
  marginFree: number | null;
  openPositionsCount: number;
  statusLabel: string;
  statusTone: 'online' | 'degraded' | 'offline';
  stats: PerformanceStats | null;
}

export interface NormalizedEquityPoint {
  index: number;
  timestamp: string;
  shortDate: string;
  fullUtc: string;
  equity: number;
  balance: number | null;
}

export interface ActiveEquityBundle {
  points: NormalizedEquityPoint[];
  minValue: number;
  maxValue: number;
  latestIndex: number;
  deltaUsd: number;
  deltaPct: number;
  seriesKeys: string[];
  isCombined: boolean;
}

export interface AccountMetricsSummary {
  balance: number | null;
  equity: number | null;
  floatingPnl: number | null;
  marginFree: number | null;
  openCount: number;
  tradesCount: number;
  wins: number;
  losses: number;
  winrateDisplay: string;
  totalR: number | null;
  avgR: number | null;
  totalUsd: number | null;
  profitFactorDisplay: string;
  maxDrawdownR: number | null;
  maxDrawdownPct: number | null;
  maxDrawdownUsd: number | null;
  avgSpreadDisplay: string;
  totalCommission: number | null;
  byDirection: PerformanceStats['by_direction'];
}

function safeFinite(value: unknown, fallback = 0): number {
  const n = typeof value === 'number' ? value : Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function safeNullableFinite(value: unknown): number | null {
  if (value === null || value === undefined) return null;
  const n = typeof value === 'number' ? value : Number(value);
  return Number.isFinite(n) ? n : null;
}

function deriveBrokerName(account: AccountOverview): string | null {
  const srv = (account.server ?? '').toLowerCase();
  if (srv.includes('pepperstone')) return 'PEPPERSTONE';
  if (srv.includes('fxpro')) return 'FXPRO';
  if (srv.includes('icmarkets') || srv.includes('ic markets')) return 'IC MARKETS';
  if (account.server && account.server.trim()) return account.server.trim().toUpperCase();
  return null;
}

function deriveRiskTag(accountKey: string): string {
  if (accountKey === 'all') return 'ALL';
  if (accountKey.includes('1pct')) return '1% RISK';
  if (accountKey.includes('2pct')) return '2% RISK';
  return 'MT5';
}

function mapStatusTone(
  connected: boolean,
  status: string | undefined,
): 'online' | 'degraded' | 'offline' {
  const normalized = (status ?? '').toLowerCase();
  if (connected && (normalized === 'ok' || normalized === 'online')) return 'online';
  if (normalized === 'degraded' || normalized === 'stale') return 'degraded';
  return 'offline';
}

export function buildAccountCards(
  overview: OverviewResponse | null,
  stats: StatsResponse | null,
  cachedAllStats?: StatsResponse | null,
): AccountCardModel[] {
  const accounts = overview?.accounts ?? [];
  const totals = overview?.totals;
  const effectiveAllStats = cachedAllStats ?? (stats?.account === 'all' ? stats : null);

  const totalTone: 'online' | 'degraded' | 'offline' =
    overview?.service_status === 'online'
      ? 'online'
      : overview?.service_status === 'degraded'
        ? 'degraded'
        : 'offline';

  const totalCard: AccountCardModel = {
    id: 'all',
    title: 'QWESER TOTAL',
    riskTag: 'ALL',
    balance: safeNullableFinite(totals?.balance),
    equity: safeNullableFinite(totals?.equity),
    floatingPnl: safeNullableFinite(totals?.floating_pnl),
    marginFree: safeNullableFinite(totals?.margin_free),
    openPositionsCount: safeFinite(totals?.open_positions_count, 0),
    statusLabel:
      overview?.service_status === 'online'
        ? 'Онлайн'
        : overview?.service_status === 'degraded'
          ? 'Задержка'
          : 'Офлайн',
    statusTone: totalTone,
    stats: effectiveAllStats?.summary ?? (stats?.account === 'all' ? stats.summary : null),
  };

  const orderedAccounts = [...accounts].sort((a, b) => {
    const order = (k: string) => (k === 'demo_1pct' ? 1 : k === 'demo_2pct' ? 2 : 3);
    return order(a.account) - order(b.account);
  });

  const perAccountCards: AccountCardModel[] = orderedAccounts.map((acc) => {
    const broker = deriveBrokerName(acc);
    const tone = mapStatusTone(acc.mt5_connected, acc.status);
    const labelBase = acc.label ? acc.label.toUpperCase() : acc.account.toUpperCase();
    const accStats =
      stats?.accounts?.[acc.account] ??
      (stats?.account === acc.account ? stats.summary : null) ??
      effectiveAllStats?.accounts?.[acc.account] ??
      null;

    return {
      id: acc.account,
      title: broker ? `${labelBase} · ${broker}` : labelBase,
      riskTag: deriveRiskTag(acc.account),
      balance: safeNullableFinite(acc.balance),
      equity: safeNullableFinite(acc.equity),
      floatingPnl: safeNullableFinite(acc.floating_pnl),
      marginFree: safeNullableFinite(acc.margin_free),
      openPositionsCount: safeFinite(acc.open_positions_count, 0),
      statusLabel:
        tone === 'online' ? 'Подключён' : tone === 'degraded' ? 'Задержка' : 'Офлайн',
      statusTone: tone,
      stats: accStats,
    };
  });

  return [totalCard, ...perAccountCards];
}

export function getAccountMetrics(
  account: AccountFilterValue,
  overview: OverviewResponse | null,
  stats: StatsResponse | null,
): AccountMetricsSummary {
  const selected =
    account !== 'all' ? overview?.accounts.find((a) => a.account === account) ?? null : null;

  const summary = stats?.summary ?? null;
  const hasStats = summary !== null;
  const tradesCount = safeFinite(summary?.trades_count, 0);
  const wins = safeFinite(summary?.wins, 0);
  const losses = safeFinite(summary?.losses, 0);

  let profitFactorDisplay = '—';
  if (summary && tradesCount > 0) {
    if (summary.profit_factor === null) {
      profitFactorDisplay = wins > 0 && losses === 0 ? '∞' : '—';
    } else if (Number.isFinite(summary.profit_factor)) {
      profitFactorDisplay = summary.profit_factor.toFixed(2);
    }
  }

  const winrateVal = safeNullableFinite(summary?.winrate);
  const winrateDisplay =
    tradesCount > 0 && winrateVal !== null ? `${winrateVal.toFixed(1)}%` : '—';

  const avgSpreadVal = safeNullableFinite(summary?.avg_spread_pips);
  const avgSpreadDisplay =
    tradesCount > 0 && avgSpreadVal !== null ? `${avgSpreadVal.toFixed(2)}p` : '—';

  return {
    balance: safeNullableFinite(selected ? selected.balance : overview?.totals.balance),
    equity: safeNullableFinite(selected ? selected.equity : overview?.totals.equity),
    floatingPnl: safeNullableFinite(
      selected ? selected.floating_pnl : overview?.totals.floating_pnl,
    ),
    marginFree: safeNullableFinite(selected ? selected.margin_free : overview?.totals.margin_free),
    openCount: safeFinite(
      selected ? selected.open_positions_count : overview?.totals.open_positions_count,
      0,
    ),
    tradesCount,
    wins,
    losses,
    winrateDisplay,
    totalR: !hasStats ? null : tradesCount > 0 ? safeNullableFinite(summary?.total_r) : 0,
    avgR:
      !hasStats || tradesCount === 0
        ? null
        : summary?.avg_r !== undefined
          ? safeNullableFinite(summary.avg_r)
          : safeNullableFinite(summary?.total_r) !== null
            ? Number((safeFinite(summary?.total_r, 0) / tradesCount).toFixed(2))
            : null,
    totalUsd:
      !hasStats || summary?.total_usd === null
        ? null
        : tradesCount > 0
          ? safeNullableFinite(summary?.total_usd)
          : 0,
    profitFactorDisplay,
    maxDrawdownR: hasStats ? safeNullableFinite(summary?.max_drawdown_r) : null,
    maxDrawdownPct: hasStats ? safeNullableFinite(summary?.max_drawdown_pct) : null,
    maxDrawdownUsd: hasStats ? safeNullableFinite(summary?.max_drawdown_usd) : null,
    avgSpreadDisplay,
    totalCommission: hasStats ? safeNullableFinite(summary?.total_commission) : null,
    byDirection: summary?.by_direction,
  };
}

function formatUtcShortDate(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso.slice(0, 5);
  const dd = String(d.getUTCDate()).padStart(2, '0');
  const mm = String(d.getUTCMonth() + 1).padStart(2, '0');
  return `${dd}.${mm}`;
}

function formatUtcFull(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return `${d.toISOString().replace('T', ' ').slice(0, 16)} UTC`;
}

export function getActiveEquityBundle(
  equity: EquityResponse | null,
  account: AccountFilterValue,
): ActiveEquityBundle {
  const seriesKeys = Object.keys(equity?.series ?? {});
  const validCombined = (equity?.combined ?? []).filter((pt) =>
    Number.isFinite(Number(pt.total_equity)),
  );
  const isCombined = account === 'all' && seriesKeys.length > 1 && validCombined.length > 0;

  let points: NormalizedEquityPoint[] = [];

  if (isCombined) {
    points = validCombined.map((pt, idx) => ({
      index: idx,
      timestamp: pt.timestamp_utc,
      shortDate: formatUtcShortDate(pt.timestamp_utc),
      fullUtc: formatUtcFull(pt.timestamp_utc),
      equity: Number(pt.total_equity),
      balance: null,
    }));
  } else {
    const key = account !== 'all' ? account : seriesKeys[0];
    const raw = key ? equity?.series?.[key] ?? [] : [];
    points = raw
      .map((pt, idx) => ({
        index: idx,
        timestamp: pt.timestamp_utc,
        shortDate: formatUtcShortDate(pt.timestamp_utc),
        fullUtc: formatUtcFull(pt.timestamp_utc),
        equity: Number(pt.equity),
        balance: safeNullableFinite(pt.balance),
      }))
      .filter((pt) => Number.isFinite(pt.equity));
  }

  if (points.length === 0) {
    return {
      points: [],
      minValue: 0,
      maxValue: 0,
      latestIndex: 0,
      deltaUsd: 0,
      deltaPct: 0,
      seriesKeys,
      isCombined,
    };
  }

  let minValue = points[0].equity;
  let maxValue = points[0].equity;
  for (const pt of points) {
    if (pt.equity > maxValue) maxValue = pt.equity;
    if (pt.equity < minValue) minValue = pt.equity;
  }

  const startEquity = points[0].equity;
  const latestEquity = points[points.length - 1].equity;
  const deltaUsd = latestEquity - startEquity;
  const deltaPct = startEquity > 0 ? (deltaUsd / startEquity) * 100 : 0;

  return {
    points,
    minValue,
    maxValue,
    latestIndex: points.length - 1,
    deltaUsd: Number.isFinite(deltaUsd) ? deltaUsd : 0,
    deltaPct: Number.isFinite(deltaPct) ? deltaPct : 0,
    seriesKeys,
    isCombined,
  };
}

export function darkPnlTone(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value) || Math.abs(value) < 1e-6) {
    return 'text-zinc-400';
  }
  return value > 0 ? 'text-emerald-400' : 'text-rose-400';
}

export function compactUsd(value: number | null | undefined, signed = false): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  const abs = Math.abs(value);
  const formatted =
    abs >= 1000
      ? abs.toLocaleString('en-US', { minimumFractionDigits: 0, maximumFractionDigits: 0 })
      : abs.toFixed(0);
  if (value < 0) return `-$${formatted}`;
  if (signed && value > 0) return `+$${formatted}`;
  return `$${formatted}`;
}

export function safeFixed(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  return value.toFixed(digits);
}
