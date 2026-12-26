import { formatShortUtc } from '../lib/format';
import type { DashboardEvent, EventSeverity } from '../types/api';

interface EventsLogFeedProps {
  events: DashboardEvent[];
}

const SEVERITY_BADGE: Record<EventSeverity, string> = {
  info: 'border-slate-200 bg-slate-50 text-slate-700',
  success: 'border-emerald-200 bg-emerald-50 text-emerald-700',
  warning: 'border-amber-200 bg-amber-50 text-amber-700',
  error: 'border-rose-200 bg-rose-50 text-rose-700',
};

export function EventsLogFeed({ events }: EventsLogFeedProps) {
  return (
    <section
      aria-label="Журнал событий и сканов"
      className="rounded-xl border border-slate-200 bg-white p-4"
    >
      <div className="mb-3 flex items-center justify-between">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">
            Лента событий и AI-сканов ({events.length})
          </h2>
          <p className="text-xs text-slate-500">
            Объединённая хронология scan_runs и events_log
          </p>
        </div>
      </div>

      {events.length === 0 ? (
        <div className="rounded-lg border border-dashed border-slate-200 py-8 text-center text-xs text-slate-500">
          События пока не зафиксированы
        </div>
      ) : (
        <ul className="divide-y divide-slate-100">
          {events.map((ev) => (
            <li key={ev.id} className="flex flex-col gap-1 py-2.5 sm:flex-row sm:items-start sm:justify-between sm:gap-4">
              <div className="min-w-0 flex-1 space-y-1">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span
                    className={`inline-flex rounded border px-1.5 py-0.5 text-[10px] font-semibold uppercase ${SEVERITY_BADGE[ev.severity]}`}
                  >
                    {ev.event_type}
                  </span>
                  <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-medium text-slate-600">
                    {ev.account_label}
                  </span>
                  <span className="text-[10px] font-medium uppercase text-slate-400">
                    {ev.kind === 'scan' ? 'AI Scan' : 'Event'}
                  </span>
                  {ev.symbol && (
                    <span className="text-[11px] font-semibold text-slate-700">
                      {ev.symbol}
                    </span>
                  )}
                </div>
                <p className="break-words text-xs text-slate-700">{ev.message}</p>
              </div>
              <time
                dateTime={ev.timestamp_utc}
                className="shrink-0 whitespace-nowrap text-[11px] tabular-nums text-slate-400"
              >
                {formatShortUtc(ev.timestamp_utc)}
              </time>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
