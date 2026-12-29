import { useEffect } from 'react';
import { Radio, Zap } from 'lucide-react';
import { formatPrice, formatR, formatShortUtc, formatUsd } from '../lib/format';
import { darkPnlTone, safeFixed } from '../lib/selectors';
import { ScanDetailsDisclosure } from './ScanDetailsDisclosure';
import type {
  ClosedTrade,
  DashboardEvent,
  HistoryResultFilter,
  OpenPosition,
} from '../types/api';

const RESULT_OPTIONS: Array<{ id: HistoryResultFilter; label: string }> = [
  { id: 'all', label: 'Все' },
  { id: 'win', label: 'Прибыль' },
  { id: 'loss', label: 'Убыток' },
];

function DirectionBadge({ direction }: { direction: string }) {
  const normalized = direction?.toUpperCase() ?? '';
  const isLong = normalized === 'LONG';
  return (
    <span
      className={`inline-flex shrink-0 items-center rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold tracking-wide ${
        isLong
          ? 'bg-emerald-500/15 text-emerald-400'
          : 'bg-rose-500/15 text-rose-400'
      }`}
    >
      {normalized || direction}
    </span>
  );
}

export function OpenPositionsSection({ positions }: { positions: OpenPosition[] }) {
  return (
    <section
      aria-label="Открытые позиции"
      className="rounded-[24px] bg-[#08080A] p-5 shadow-[inset_0_1px_0_rgba(255,255,255,0.08),inset_0_0_0_1px_rgba(255,255,255,0.05)]"
    >
      <div className="mb-4 flex items-center justify-between gap-2">
        <h2 className="text-base font-semibold tracking-tight text-white">Открытые позиции</h2>
        <span className="rounded-full bg-white/[0.08] px-2.5 py-0.5 font-mono text-xs tabular-nums text-zinc-200">
          {positions.length}
        </span>
      </div>

      {positions.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-white/10 px-4 py-10 text-center">
          <p className="text-xs font-medium text-zinc-400">Сейчас открытых позиций нет</p>
          <p className="mt-1 text-[11px] text-zinc-600">
            Активные сделки появятся здесь после срабатывания AI-сигнала
          </p>
        </div>
      ) : (
        <div className="divide-y divide-white/[0.07]">
          {positions.map((pos, idx) => (
            <div
              key={`${pos.account}-${pos.ticket ?? pos.position_id ?? idx}`}
              className="flex flex-col gap-2 py-3.5 first:pt-1 last:pb-1 sm:flex-row sm:items-center sm:justify-between"
            >
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-sm font-semibold text-white">{pos.symbol}</span>
                  <DirectionBadge direction={pos.direction} />
                  <span className="font-mono text-[11px] tabular-nums text-zinc-400">
                    {safeFixed(pos.volume, 2)} lot
                  </span>
                  <span className="rounded-full bg-white/[0.06] px-2 py-0.5 text-[10px] text-zinc-400">
                    {pos.account_label}
                  </span>
                </div>
                <p className="mt-1 font-mono text-[11px] tabular-nums text-zinc-500">
                  {formatPrice(pos.entry_price)} → {formatPrice(pos.current_price)} · SL{' '}
                  {formatPrice(pos.sl)} / TP {formatPrice(pos.tp)}
                </p>
              </div>

              <div className="flex items-baseline justify-between sm:block sm:text-right">
                <p
                  className={`font-mono text-sm font-semibold tabular-nums ${darkPnlTone(
                    pos.floating_pnl_usd,
                  )}`}
                >
                  {formatUsd(pos.floating_pnl_usd, true)}
                </p>
                <p className="font-mono text-[11px] tabular-nums text-zinc-500">
                  <span className={darkPnlTone(pos.floating_pnl_r)}>
                    {formatR(pos.floating_pnl_r)}
                  </span>{' '}
                  · {formatShortUtc(pos.opened_at_utc)}
                </p>
              </div>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

interface TradeHistorySectionProps {
  trades: ClosedTrade[];
  total: number;
  page: number;
  limit: number;
  resultFilter: HistoryResultFilter;
  onResultFilterChange: (next: HistoryResultFilter) => void;
  onPageChange: (nextPage: number) => void;
}

export function TradeHistorySection({
  trades,
  total,
  page,
  limit,
  resultFilter,
  onResultFilterChange,
  onPageChange,
}: TradeHistorySectionProps) {
  const totalPages = Math.max(1, Math.ceil(total / Math.max(1, limit)));
  const safePage = Math.min(Math.max(0, page), totalPages - 1);

  useEffect(() => {
    if (page > totalPages - 1) {
      onPageChange(Math.max(0, totalPages - 1));
    }
  }, [page, totalPages, onPageChange]);

  return (
    <section
      aria-label="История сделок"
      className="rounded-[24px] bg-[#08080A] p-5 shadow-[inset_0_1px_0_rgba(255,255,255,0.08),inset_0_0_0_1px_rgba(255,255,255,0.05)]"
    >
      <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold tracking-tight text-white">
            История сделок ({total})
          </h2>
          <p className="mt-0.5 text-xs text-zinc-500">
            Чистый результат с комиссией, свопом и проскальзыванием
          </p>
        </div>

        <div
          role="group"
          aria-label="Фильтр сделок"
          className="inline-flex items-center rounded-full border border-white/12 bg-black p-1"
        >
          {RESULT_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              onClick={() => onResultFilterChange(opt.id)}
              className={`rounded-full px-3.5 py-1.5 text-xs font-semibold transition-colors duration-150 ${
                resultFilter === opt.id
                  ? 'bg-white text-black shadow-[0_4px_16px_rgba(255,255,255,0.2)]'
                  : 'text-zinc-400 hover:text-white'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {trades.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-white/10 px-4 py-10 text-center">
          <p className="text-xs font-medium text-zinc-400">
            {resultFilter === 'all'
              ? 'Закрытых сделок пока нет'
              : 'Закрытых сделок по выбранному фильтру нет'}
          </p>
          <p className="mt-1 text-[11px] text-zinc-600">
            Завершённые сделки будут отображаться с учётом фактических издержек MT5
          </p>
        </div>
      ) : (
        <>
          <div className="divide-y divide-white/[0.07]">
            {trades.map((tr) => (
              <div
                key={`${tr.account}-${tr.id}`}
                className="flex flex-col gap-2 py-3.5 first:pt-1 last:pb-1 sm:flex-row sm:items-center sm:justify-between"
              >
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-semibold text-white">{tr.symbol}</span>
                    <DirectionBadge direction={tr.direction} />
                    <span className="font-mono text-[11px] tabular-nums text-zinc-400">
                      {safeFixed(tr.volume, 2)}
                    </span>
                    <span className="rounded-full bg-white/[0.07] px-2 py-0.5 font-mono text-[10px] text-zinc-300">
                      {tr.close_reason}
                    </span>
                    <span className="text-[11px] text-zinc-500">{tr.account_label}</span>
                  </div>
                  <p className="mt-1 font-mono text-[11px] tabular-nums text-zinc-500">
                    {formatPrice(tr.entry_price)} → {formatPrice(tr.exit_price)} · Спред{' '}
                    {safeFixed(tr.spread_pips, 1)}p · Ком. {formatUsd(tr.commission, true)}
                  </p>
                </div>

                <div className="flex items-baseline justify-between sm:block sm:text-right">
                  <p
                    className={`font-mono text-sm font-semibold tabular-nums ${darkPnlTone(
                      tr.pnl_usd,
                    )}`}
                  >
                    {formatUsd(tr.pnl_usd, true)}
                  </p>
                  <p className="font-mono text-[11px] tabular-nums text-zinc-500">
                    <span className={darkPnlTone(tr.pnl_r)}>{formatR(tr.pnl_r)}</span> ·{' '}
                    {formatShortUtc(tr.closed_at_utc)}
                  </p>
                </div>
              </div>
            ))}
          </div>

          <div className="mt-4 flex items-center justify-between border-t border-white/10 pt-3.5 text-xs text-zinc-400">
            <span className="font-mono tabular-nums">
              {safePage + 1} / {totalPages}
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={safePage <= 0}
                onClick={() => onPageChange(safePage - 1)}
                className="rounded-full border border-white/15 px-4 py-1.5 text-xs font-medium text-zinc-200 transition-colors duration-150 hover:border-white/35 hover:bg-white/5 disabled:opacity-35"
              >
                Назад
              </button>
              <button
                type="button"
                disabled={safePage + 1 >= totalPages}
                onClick={() => onPageChange(safePage + 1)}
                className="rounded-full bg-white px-4 py-1.5 text-xs font-semibold text-black transition-opacity duration-150 hover:opacity-90 disabled:opacity-35"
              >
                Вперёд
              </button>
            </div>
          </div>
        </>
      )}
    </section>
  );
}

export function EventsFeedSection({
  events,
  canViewTech = false,
}: {
  events: DashboardEvent[];
  canViewTech?: boolean;
}) {
  const latestScanWithCandidatesId = canViewTech
    ? events.find(
        (ev) => ev.kind === 'scan' && (ev.scan_details?.top_candidates?.length ?? 0) > 0,
      )?.id
    : undefined;

  return (
    <section
      aria-label="Лента событий и сканов"
      className="rounded-[24px] bg-[#08080A] p-5 shadow-[inset_0_1px_0_rgba(255,255,255,0.08),inset_0_0_0_1px_rgba(255,255,255,0.05)]"
    >
      <div className="mb-4 flex items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold tracking-tight text-white">Сканы и события</h2>
          <p className="mt-0.5 text-xs text-zinc-500">
            Хронология AI-контура Modal L4 и исполнителя MT5
          </p>
        </div>
        <span className="rounded-full bg-white/[0.08] px-2.5 py-0.5 font-mono text-xs tabular-nums text-zinc-200">
          {events.length}
        </span>
      </div>

      {events.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-white/10 px-4 py-10 text-center">
          <p className="text-xs font-medium text-zinc-400">События пока не зафиксированы</p>
          <p className="mt-1 text-[11px] text-zinc-600">
            Логи AI-сканов (00:00, 06:00, 08:00 UTC) и ордеров появятся здесь
          </p>
        </div>
      ) : (
        <ul className="divide-y divide-white/[0.07]">
          {events.map((ev) => {
            const isScan = ev.kind === 'scan';
            const sevDot =
              ev.severity === 'success'
                ? 'bg-emerald-400'
                : ev.severity === 'warning'
                  ? 'bg-amber-400'
                  : ev.severity === 'error'
                    ? 'bg-rose-400'
                    : 'bg-zinc-400';

            return (
              <li key={ev.id} className="flex items-start gap-3.5 py-3.5 first:pt-1 last:pb-1">
                <div className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-2xl border border-white/10 bg-white/[0.04] text-zinc-300">
                  {isScan ? (
                    <Zap className="h-4 w-4" aria-hidden="true" />
                  ) : (
                    <Radio className="h-4 w-4" aria-hidden="true" />
                  )}
                </div>

                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className={`h-1.5 w-1.5 rounded-full ${sevDot}`} aria-hidden="true" />
                      <span className="text-xs font-semibold text-white">{ev.event_type}</span>
                      {ev.symbol && (
                        <span className="font-mono text-xs text-zinc-300">{ev.symbol}</span>
                      )}
                      <span className="text-[11px] text-zinc-500">{ev.account_label}</span>
                    </div>
                    <time
                      dateTime={ev.timestamp_utc}
                      className="font-mono text-[11px] tabular-nums text-zinc-500"
                    >
                      {formatShortUtc(ev.timestamp_utc)}
                    </time>
                  </div>
                  <p className="mt-1 break-words text-xs leading-relaxed text-zinc-400">
                    {ev.message}
                  </p>
                  {canViewTech && isScan && ev.scan_details && (
                    <ScanDetailsDisclosure
                      eventId={ev.id}
                      scanDetails={ev.scan_details}
                      defaultOpen={ev.id === latestScanWithCandidatesId}
                    />
                  )}
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
