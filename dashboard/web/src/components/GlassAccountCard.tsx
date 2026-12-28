import { formatR, formatUsd } from '../lib/format';
import { darkPnlTone } from '../lib/selectors';
import type { AccountCardModel } from '../lib/selectors';

interface GlassAccountCardProps {
  card: AccountCardModel;
  isActive: boolean;
  onSelect: () => void;
}

function CardChipSvg() {
  return (
    <svg
      width="32"
      height="24"
      viewBox="0 0 32 24"
      fill="none"
      aria-hidden="true"
      className="opacity-75"
    >
      <rect
        x="0.75"
        y="0.75"
        width="30.5"
        height="22.5"
        rx="4.5"
        stroke="rgba(255,255,255,0.34)"
        strokeWidth="1.1"
        fill="rgba(255,255,255,0.04)"
      />
      <path
        d="M11 1V23M21 1V23M1 9H11M21 9H31M1 15H11M21 15H31"
        stroke="rgba(255,255,255,0.24)"
        strokeWidth="0.9"
      />
    </svg>
  );
}

export function GlassAccountCard({ card, isActive, onSelect }: GlassAccountCardProps) {
  const statusDot =
    card.statusTone === 'online'
      ? 'bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.65)]'
      : card.statusTone === 'degraded'
        ? 'bg-amber-400'
        : 'bg-zinc-500';

  const hasTrades = (card.stats?.trades_count ?? 0) > 0;
  const totalRDisplay = hasTrades ? formatR(card.stats?.total_r) : '—';

  return (
    <button
      type="button"
      onClick={onSelect}
      aria-pressed={isActive}
      className={`group relative block h-full w-full overflow-hidden rounded-[24px] text-left transition-[transform,opacity,box-shadow,background] duration-200 ease-[cubic-bezier(0.22,1,0.36,1)] ${
        isActive
          ? 'kronos-liquid-card-active opacity-100'
          : 'kronos-liquid-card opacity-90 hover:opacity-100'
      }`}
    >
      <div
        aria-hidden="true"
        className={`pointer-events-none absolute inset-x-0 top-0 h-24 bg-gradient-to-b transition-opacity duration-200 ${
          isActive
            ? 'from-white/[0.08] via-white/[0.02] to-transparent opacity-100'
            : 'from-white/[0.04] via-transparent to-transparent opacity-80 group-hover:opacity-100'
        }`}
      />

      <div className="relative z-10 flex h-full min-h-[208px] flex-col justify-between p-5">
        <div className="flex items-start justify-between gap-2">
          <div className="flex min-w-0 items-center gap-2.5">
            <div className="shrink-0">
              <CardChipSvg />
            </div>
            <div className="min-w-0">
              <p className="text-[10px] font-medium tracking-wider text-zinc-400">
                {card.riskTag}
              </p>
              <p className="truncate text-xs font-semibold tracking-tight text-white">
                {card.title}
              </p>
            </div>
          </div>

          <span className="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full bg-white/[0.06] px-2.5 py-1 text-[11px] font-medium text-zinc-200">
            <span className={`h-1.5 w-1.5 rounded-full ${statusDot}`} aria-hidden="true" />
            <span>{card.openPositionsCount} поз.</span>
          </span>
        </div>

        <div className="my-5">
          <p className="text-xs text-zinc-400">Текущий эквити</p>
          <div className="mt-1 flex flex-wrap items-baseline gap-x-2.5 gap-y-1">
            <span className="text-[26px] font-bold leading-none tracking-tight tabular-nums text-white sm:text-[28px]">
              {formatUsd(card.equity)}
            </span>
            <span
              className={`font-mono text-xs font-semibold tabular-nums ${darkPnlTone(
                card.floatingPnl,
              )}`}
            >
              {formatUsd(card.floatingPnl, true)}
            </span>
          </div>
        </div>

        <div className="flex items-center justify-between gap-2 border-t border-white/[0.07] pt-3 text-xs">
          <div className="min-w-0">
            <span className="block text-[11px] text-zinc-500">Баланс</span>
            <span className="font-mono text-xs font-medium tabular-nums text-zinc-200">
              {formatUsd(card.balance)}
            </span>
          </div>
          <div className="text-center">
            <span className="block text-[11px] text-zinc-500">Результат</span>
            <span
              className={`font-mono text-xs font-medium tabular-nums ${
                hasTrades ? darkPnlTone(card.stats?.total_r) : 'text-zinc-500'
              }`}
            >
              {totalRDisplay}
            </span>
          </div>
          <div className="text-right">
            <span className="block text-[11px] text-zinc-500">Статус</span>
            <span className="whitespace-nowrap text-xs font-medium text-zinc-300">
              {card.statusLabel}
            </span>
          </div>
        </div>
      </div>

      <span
        aria-hidden="true"
        className={`pointer-events-none absolute inset-x-10 bottom-0 h-[1.5px] bg-gradient-to-r from-transparent via-white/45 to-transparent transition-opacity duration-200 ${
          isActive ? 'opacity-100' : 'opacity-0'
        }`}
      />
    </button>
  );
}
