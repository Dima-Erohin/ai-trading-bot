import { Radio } from 'lucide-react';
import { formatR } from '../lib/format';
import { darkPnlTone } from '../lib/selectors';
import type { AccountMetricsSummary } from '../lib/selectors';
import type { ServiceStatus } from '../types/api';

interface SignalsHeroCardProps {
  metrics: AccountMetricsSummary;
  openSignalsCount: number;
  serviceStatus: ServiceStatus;
}

export function SignalsHeroCard({
  metrics,
  openSignalsCount,
  serviceStatus,
}: SignalsHeroCardProps) {
  const isLive = serviceStatus === 'online';
  const badgeText = isLive ? 'LIVE' : 'PAUSED';
  const statusDot = isLive
    ? 'bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.7)]'
    : 'bg-amber-400';

  const hasTrades = metrics.tradesCount > 0;
  const totalRDisplay = hasTrades ? formatR(metrics.totalR) : '—';

  return (
    <section
      aria-label="Сводка сигналов Qweser"
      className="mx-auto w-full max-w-xl"
    >
      <div className="kronos-liquid-card-active relative overflow-hidden rounded-[24px] p-5 text-left">
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-x-0 top-0 h-24 bg-gradient-to-b from-white/[0.08] via-white/[0.02] to-transparent"
        />

        <div className="relative z-10 flex min-h-[196px] flex-col justify-between">
          <div className="flex items-start justify-between gap-2">
            <div className="flex min-w-0 items-center gap-2.5">
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-2xl bg-white/[0.08] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.18)]">
                <Radio className="h-4 w-4" aria-hidden="true" />
              </div>
              <div className="min-w-0">
                <p className="text-[10px] font-medium tracking-wider text-zinc-400">
                  SIGNALS MODE
                </p>
                <p className="truncate text-sm font-semibold tracking-tight text-white">
                  QWESER SIGNALS
                </p>
              </div>
            </div>

            <span className="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full bg-white/[0.08] px-2.5 py-1 font-mono text-[11px] font-medium tracking-wider text-zinc-100">
              <span className={`h-1.5 w-1.5 rounded-full ${statusDot}`} aria-hidden="true" />
              <span>{badgeText}</span>
            </span>
          </div>

          <div className="my-5">
            <p className="text-xs text-zinc-400">Суммарный результат сигналов</p>
            <div className="mt-1 flex flex-wrap items-baseline gap-x-2.5 gap-y-1">
              <span
                className={`text-[28px] font-bold leading-none tracking-tight tabular-nums sm:text-[30px] ${
                  hasTrades ? darkPnlTone(metrics.totalR) : 'text-zinc-200'
                }`}
              >
                {totalRDisplay}
              </span>
              {hasTrades && (
                <span className="font-mono text-xs text-zinc-400 tabular-nums">
                  PF {metrics.profitFactorDisplay}
                </span>
              )}
            </div>
          </div>

          <div className="grid grid-cols-3 gap-2 border-t border-white/[0.07] pt-3 text-xs">
            <div className="min-w-0">
              <span className="block text-[11px] text-zinc-500">Активных</span>
              <span className="font-mono text-xs font-semibold tabular-nums text-white">
                {openSignalsCount}
              </span>
            </div>
            <div className="min-w-0 text-center">
              <span className="block text-[11px] text-zinc-500">Закрыто</span>
              <span className="font-mono text-xs font-semibold tabular-nums text-zinc-200">
                {metrics.tradesCount}
              </span>
            </div>
            <div className="min-w-0 text-right">
              <span className="block text-[11px] text-zinc-500">Винрейт</span>
              <span className="font-mono text-xs font-semibold tabular-nums text-zinc-200">
                {metrics.winrateDisplay}
              </span>
            </div>
          </div>
        </div>

        <span
          aria-hidden="true"
          className="pointer-events-none absolute inset-x-10 bottom-0 h-[1.5px] bg-gradient-to-r from-transparent via-white/45 to-transparent"
        />
      </div>
    </section>
  );
}
