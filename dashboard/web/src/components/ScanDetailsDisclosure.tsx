import { useEffect, useState } from 'react';
import { ChevronRight } from 'lucide-react';
import type { ScanCandidateSummary, ScanRunDetails } from '../types/api';

interface ScanDetailsDisclosureProps {
  eventId: string;
  scanDetails: ScanRunDetails;
  defaultOpen?: boolean;
}

const STATIC_REJECT_LABELS: Record<string, string> = {
  MODEL_DISAGREEMENT: 'Small ≠ Base',
  SPREAD_TOO_HIGH: 'Спред/SL',
  SPREAD_TO_SL_TOO_HIGH: 'Спред/SL',
  LOW_RR: 'R:R низкий',
  LOW_VOL: 'Низкая волат.',
  EXCLUDED_ASSET_CLASS: 'Класс исключён',
  LOW_CONSENSUS: 'Консенсус низкий',
  HIGH_IQR: 'IQR высокий',
  HIGH_MAE: 'MAE высокий',
  PREDICTED_STOP_HIT: 'Вынос SL',
  LOW_CONFIDENCE: 'Conf низкий',
  SL_ATR_TOO_TIGHT: 'SL/ATR узкий',
  SL_ATR_TOO_WIDE: 'SL/ATR широкий',
  INTRA_HOUR_DRIFT: 'Дрейф цены',
  LOW_MACRO_RETURN: 'Малый ход',
  NO_REWARD_AFTER_SPREAD: 'Нет профита',
  INVALID_PULLBACK_GEOMETRY: 'Геометрия входа',
  INVALID_MACRO_TRAJECTORY: 'Траектория 1h',
  INVALID_MICRO_FORECAST: 'Прогноз 15m',
  NEUTRAL_MARKET: 'Нейтрально',
};

function isFiniteNum(value: number | null | undefined): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function formatCandidatesTriggerLabel(count: number): string {
  if (count === 1) return 'Топ-1 кандидат';
  if (count >= 2 && count <= 4) return `Топ-${count} кандидата`;
  return `Топ-${count} кандидатов`;
}

function formatCandidateVerdict(candidate: ScanCandidateSummary): {
  label: string;
  className: string;
  title?: string;
} {
  const verdict = candidate.verdict?.toUpperCase() ?? 'NEUTRAL';
  if (verdict === 'ACTIONABLE') {
    return {
      label: 'Вход',
      className: 'bg-emerald-500/15 text-emerald-300 ring-1 ring-inset ring-emerald-400/25',
    };
  }
  if (verdict === 'WAITING') {
    return {
      label: 'Ожидание',
      className: 'bg-amber-500/15 text-amber-300 ring-1 ring-inset ring-amber-400/25',
    };
  }

  const code = candidate.reject_reason?.trim() ?? '';
  if (!code) {
    return {
      label: verdict === 'REJECTED' ? 'Отклонён' : 'Нейтрально',
      className: 'bg-white/[0.06] text-zinc-300 ring-1 ring-inset ring-white/10',
    };
  }

  const upperCode = code.toUpperCase();
  let label: string;
  let title: string | undefined = code;

  if (upperCode === 'ADX_TOO_HIGH') {
    label = isFiniteNum(candidate.adx_1h) ? `ADX ${candidate.adx_1h.toFixed(1)}` : 'ADX ≥ 30';
    title = 'ADX ≥ 30 (перегретый тренд)';
  } else if (upperCode === 'LOW_R2') {
    label = isFiniteNum(candidate.r2) ? `R² низкий · ${candidate.r2.toFixed(2)}` : 'R² низкий';
    title = 'Низкий R² макро-прогноза';
  } else if (STATIC_REJECT_LABELS[upperCode]) {
    label = STATIC_REJECT_LABELS[upperCode];
  } else {
    label = code;
  }

  if (verdict === 'NEUTRAL') {
    return {
      label,
      title,
      className: 'bg-white/[0.06] text-zinc-300 ring-1 ring-inset ring-white/10',
    };
  }

  return {
    label,
    title,
    className: 'bg-rose-500/12 text-rose-200/90 ring-1 ring-inset ring-rose-400/20',
  };
}

function CandidateDirectionBadge({ direction }: { direction: string }) {
  const norm = direction?.toUpperCase() ?? 'NEUTRAL';
  const toneClass =
    norm === 'LONG'
      ? 'bg-emerald-500/15 text-emerald-400'
      : norm === 'SHORT'
        ? 'bg-rose-500/15 text-rose-400'
        : 'bg-white/[0.07] text-zinc-400';

  return (
    <span
      className={`inline-flex shrink-0 items-center rounded px-1.5 py-0.5 font-mono text-[9px] font-semibold tracking-wide ${toneClass}`}
    >
      {norm}
    </span>
  );
}

function formatSpreadCaption(
  spreadPips: number | null | undefined,
  spreadSource: string | null | undefined,
): string | null {
  if (!isFiniteNum(spreadPips)) return null;
  const formatted = spreadPips >= 10 ? spreadPips.toFixed(0) : spreadPips.toFixed(1);
  const src =
    spreadSource === 'live' || spreadSource === 'static' ? ` ${spreadSource}` : '';
  return `${formatted}p${src}`;
}

export function ScanDetailsDisclosure({
  eventId,
  scanDetails,
  defaultOpen = false,
}: ScanDetailsDisclosureProps) {
  const [isOpen, setIsOpen] = useState<boolean>(defaultOpen);

  useEffect(() => {
    setIsOpen(defaultOpen);
  }, [eventId, defaultOpen]);

  const candidates = Array.isArray(scanDetails.top_candidates)
    ? scanDetails.top_candidates.slice(0, 6)
    : [];

  const screener = scanDetails.screener;
  let screenerLabel: string | null = null;
  if (screener) {
    const filtered = screener.low_vol_filtered;
    const loaded = screener.total_loaded;
    if (isFiniteNum(filtered) && isFiniteNum(loaded)) {
      screenerLabel = `LOW_VOL ${filtered}/${loaded}`;
    } else if (isFiniteNum(filtered)) {
      screenerLabel = `LOW_VOL ${filtered}`;
    } else if (isFiniteNum(loaded)) {
      screenerLabel = `Скринер ${loaded}`;
    }
  }

  const liveSpreadsLabel = isFiniteNum(scanDetails.live_spreads_count)
    ? `Live-спреды ${scanDetails.live_spreads_count}`
    : null;

  if (!screenerLabel && !liveSpreadsLabel && candidates.length === 0) {
    return null;
  }

  const metaPills = (
    <>
      {screenerLabel && (
        <span className="inline-flex items-center rounded-full bg-white/[0.05] px-2 py-0.5 font-mono text-[10px] tabular-nums text-zinc-300 shadow-[inset_0_0_0_1px_rgba(255,255,255,0.08)]">
          {screenerLabel}
        </span>
      )}
      {liveSpreadsLabel && (
        <span className="inline-flex items-center rounded-full bg-white/[0.05] px-2 py-0.5 font-mono text-[10px] tabular-nums text-zinc-300 shadow-[inset_0_0_0_1px_rgba(255,255,255,0.08)]">
          {liveSpreadsLabel}
        </span>
      )}
    </>
  );

  if (candidates.length === 0) {
    return <div className="mt-2 flex flex-wrap items-center gap-1.5">{metaPills}</div>;
  }

  return (
    <details
      className="kronos-scan-details mt-2"
      open={isOpen}
      onToggle={(event) => setIsOpen(event.currentTarget.open)}
    >
      <summary className="kronos-scan-summary flex cursor-pointer select-none flex-wrap items-center gap-1.5 rounded-xl focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white/80">
        {metaPills}
        <span className="inline-flex items-center gap-1 rounded-full bg-white/[0.09] px-2.5 py-0.5 font-mono text-[10px] font-medium tabular-nums text-zinc-100 shadow-[inset_0_1px_0_rgba(255,255,255,0.14),inset_0_0_0_1px_rgba(255,255,255,0.1)] transition-colors duration-150 hover:bg-white/[0.14]">
          <ChevronRight
            className={`h-3 w-3 shrink-0 text-zinc-300 transition-transform duration-200 ${
              isOpen ? 'rotate-90' : ''
            }`}
            aria-hidden="true"
          />
          <span>{formatCandidatesTriggerLabel(candidates.length)}</span>
        </span>
      </summary>

      <div className="mt-2 rounded-2xl bg-white/[0.025] px-2.5 py-1.5 shadow-[inset_0_1px_0_rgba(255,255,255,0.06),inset_0_0_0_1px_rgba(255,255,255,0.05)]">
        <ol className="divide-y divide-white/[0.06]">
          {candidates.map((cand, idx) => {
            const verdictBadge = formatCandidateVerdict(cand);
            const rankNum = isFiniteNum(cand.rank) ? cand.rank : idx + 1;
            const spreadCaption = formatSpreadCaption(cand.spread_pips, cand.spread_source);
            const metaParts: string[] = [];

            if (isFiniteNum(cand.confidence)) {
              metaParts.push(`Conf ${cand.confidence.toFixed(1)}%`);
            }
            if (isFiniteNum(cand.r2)) {
              metaParts.push(`R² ${cand.r2.toFixed(2)}`);
            }
            if (isFiniteNum(cand.adx_1h)) {
              metaParts.push(`ADX ${cand.adx_1h.toFixed(1)}`);
            }
            if (spreadCaption) {
              metaParts.push(spreadCaption);
            }

            return (
              <li
                key={`${eventId}-cand-${rankNum}-${cand.symbol || idx}`}
                className="min-w-0 py-2 first:pt-1 last:pb-1"
              >
                <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-1">
                  <div className="flex min-w-0 items-center gap-1.5">
                    <span className="shrink-0 font-mono text-[10px] tabular-nums text-zinc-500">
                      #{rankNum}
                    </span>
                    <span className="truncate font-mono text-xs font-semibold text-white">
                      {cand.symbol || '—'}
                    </span>
                    <CandidateDirectionBadge direction={cand.direction} />
                  </div>

                  <span
                    title={verdictBadge.title}
                    className={`inline-flex max-w-full items-center truncate rounded-full px-2 py-0.5 font-mono text-[10px] font-medium tabular-nums ${verdictBadge.className}`}
                  >
                    {verdictBadge.label}
                  </span>
                </div>

                {metaParts.length > 0 && (
                  <p className="mt-1 break-words font-mono text-[10px] leading-relaxed tabular-nums text-zinc-500">
                    {metaParts.join(' · ')}
                  </p>
                )}
              </li>
            );
          })}
        </ol>
      </div>
    </details>
  );
}
