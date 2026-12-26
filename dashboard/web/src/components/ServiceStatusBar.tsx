import { Activity, RefreshCw, Server } from 'lucide-react';
import { formatAge, formatShortUtc } from '../lib/format';
import type { OverviewResponse, ServiceStatus } from '../types/api';

interface ServiceStatusBarProps {
  overview: OverviewResponse | null;
  isRefreshing: boolean;
  onRefresh: () => void;
}

const STATUS_META: Record<
  ServiceStatus,
  { label: string; badgeClass: string; dotClass: string }
> = {
  online: {
    label: 'Online',
    badgeClass: 'border-emerald-200 bg-emerald-50 text-emerald-700',
    dotClass: 'bg-emerald-500',
  },
  degraded: {
    label: 'Degraded',
    badgeClass: 'border-amber-200 bg-amber-50 text-amber-700',
    dotClass: 'bg-amber-500',
  },
  offline: {
    label: 'Offline',
    badgeClass: 'border-rose-200 bg-rose-50 text-rose-700',
    dotClass: 'bg-rose-500',
  },
};

export function ServiceStatusBar({
  overview,
  isRefreshing,
  onRefresh,
}: ServiceStatusBarProps) {
  const status: ServiceStatus = overview?.service_status ?? 'offline';
  const meta = STATUS_META[status];
  const lastScan = overview?.last_scan ?? null;

  return (
    <header className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-xs sm:p-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-2">
            <Activity className="h-5 w-5 text-slate-700" aria-hidden="true" />
            <h1 className="text-base font-semibold tracking-tight text-slate-900 sm:text-lg">
              Kronos Dashboard
            </h1>
          </div>

          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${meta.badgeClass}`}
          >
            <span className={`h-2 w-2 rounded-full ${meta.dotClass}`} aria-hidden="true" />
            {meta.label}
          </span>

          {overview?.api_target && (
            <span className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 text-xs font-medium text-slate-600 uppercase">
              <Server className="h-3.5 w-3.5" aria-hidden="true" />
              {overview.api_target}
            </span>
          )}
        </div>

        <button
          type="button"
          onClick={onRefresh}
          disabled={isRefreshing}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50 disabled:opacity-60"
        >
          <RefreshCw
            className={`h-3.5 w-3.5 ${isRefreshing ? 'animate-spin' : ''}`}
            aria-hidden="true"
          />
          Обновить
        </button>
      </div>

      <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1.5 border-t border-slate-100 pt-2.5 text-xs text-slate-500">
        <span>
          Heartbeat:{' '}
          <strong className="font-medium text-slate-700">
            {formatAge(overview?.heartbeat_age_sec)}
          </strong>
        </span>

        <span>
          Последний скан:{' '}
          <strong className="font-medium text-slate-700">
            {lastScan
              ? `${String(lastScan.status ?? 'ok').toUpperCase()} (${formatShortUtc(lastScan.timestamp_utc)})`
              : '—'}
          </strong>
        </span>

        {overview?.accounts && overview.accounts.length > 0 && (
          <div className="flex flex-wrap items-center gap-1.5">
            {overview.accounts.map((acc) => (
              <span
                key={acc.account}
                className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-[11px] font-medium ${
                  acc.mt5_connected && acc.status === 'ok'
                    ? 'border-emerald-200 bg-emerald-50/70 text-emerald-700'
                    : 'border-amber-200 bg-amber-50/70 text-amber-700'
                }`}
              >
                <span>{acc.label}</span>
                {acc.server ? <span className="text-slate-400">· {acc.server}</span> : null}
              </span>
            ))}
          </div>
        )}
      </div>
    </header>
  );
}
