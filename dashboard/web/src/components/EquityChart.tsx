import { useId, useMemo } from 'react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { formatUsd } from '../lib/format';
import { compactUsd, darkPnlTone, getActiveEquityBundle } from '../lib/selectors';
import type { AccountFilterValue, EquityResponse } from '../types/api';

interface EquityChartProps {
  account: AccountFilterValue;
  days: number;
  onDaysChange: (days: number) => void;
  equity: EquityResponse | null;
}

const DAY_OPTIONS = [
  { d: 7, label: '7 дней' },
  { d: 14, label: '14 дней' },
  { d: 30, label: '30 дней' },
];

function formatAxisDate(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return `${String(d.getUTCDate()).padStart(2, '0')}.${String(d.getUTCMonth() + 1).padStart(
    2,
    '0',
  )}`;
}

function formatTooltipUsd(value: unknown): string {
  if (value === null || value === undefined || value === '') {
    return '—';
  }
  const num = Number(value);
  return Number.isFinite(num) ? formatUsd(num) : '—';
}

function pluralizeSnapshots(count: number): string {
  const mod100 = Math.abs(count) % 100;
  const mod10 = mod100 % 10;
  if (mod100 >= 11 && mod100 <= 19) return `${count} снимков`;
  if (mod10 === 1) return `${count} снимок`;
  if (mod10 >= 2 && mod10 <= 4) return `${count} снимка`;
  return `${count} снимков`;
}

export function EquityChart({ account, days, onDaysChange, equity }: EquityChartProps) {
  const uid = useId().replace(/:/g, '');
  const bundle = useMemo(() => getActiveEquityBundle(equity, account), [equity, account]);
  const combinedRows = useMemo(
    () => (equity?.combined ?? []).filter((pt) => Number.isFinite(Number(pt.total_equity))),
    [equity?.combined],
  );
  const isMultiProfile = bundle.isCombined;
  const chartData = isMultiProfile ? combinedRows : bundle.points;
  const latestPoint = bundle.points[bundle.latestIndex] ?? null;
  const isSparse = chartData.length > 0 && chartData.length <= 2;

  // Safe Y-axis domain covering ALL plotted series (including individual account lines in multi-profile mode)
  const yDomain = useMemo<[number | 'auto', number | 'auto']>(() => {
    if (chartData.length === 0) return ['auto', 'auto'];

    let minVal = Number.POSITIVE_INFINITY;
    let maxVal = Number.NEGATIVE_INFINITY;

    if (isMultiProfile) {
      const keys = ['total_equity', ...bundle.seriesKeys];
      for (const row of combinedRows) {
        for (const key of keys) {
          const raw = row[key];
          if (raw === null || raw === undefined || raw === '') continue;
          const num = Number(raw);
          if (Number.isFinite(num)) {
            if (num < minVal) minVal = num;
            if (num > maxVal) maxVal = num;
          }
        }
      }
    } else {
      for (const pt of bundle.points) {
        if (Number.isFinite(pt.equity)) {
          if (pt.equity < minVal) minVal = pt.equity;
          if (pt.equity > maxVal) maxVal = pt.equity;
        }
        if (pt.balance !== null && Number.isFinite(pt.balance)) {
          if (pt.balance < minVal) minVal = pt.balance;
          if (pt.balance > maxVal) maxVal = pt.balance;
        }
      }
    }

    if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) {
      return ['auto', 'auto'];
    }
    const span = maxVal - minVal;
    if (span < 1) {
      const pad = Math.max(Math.abs(maxVal) * 0.01, 50);
      return [Math.floor(minVal - pad), Math.ceil(maxVal + pad)];
    }
    const pad = Math.max(span * 0.06, 10);
    return [Math.floor(minVal - pad), Math.ceil(maxVal + pad)];
  }, [chartData.length, isMultiProfile, bundle.seriesKeys, bundle.points, combinedRows]);

  const sparseDot = isSparse
    ? { r: 3.5, fill: '#ffffff', stroke: '#08080a', strokeWidth: 1.5 }
    : false;

  return (
    <section
      aria-label="Динамика эквити"
      className="relative overflow-hidden rounded-[24px] bg-[#08080A] p-5 shadow-[inset_0_1px_0_rgba(255,255,255,0.08),inset_0_0_0_1px_rgba(255,255,255,0.05),0_18px_44px_rgba(0,0,0,0.6)]"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="text-xs text-zinc-400">Динамика капитала</p>
          <div className="mt-1 flex flex-wrap items-baseline gap-2.5">
            <h2 className="text-2xl font-bold tracking-tight tabular-nums text-white sm:text-3xl">
              {latestPoint ? formatUsd(latestPoint.equity) : '—'}
            </h2>
            {bundle.points.length >= 2 && (
              <span
                className={`font-mono text-xs font-medium tabular-nums ${darkPnlTone(
                  bundle.deltaUsd,
                )}`}
              >
                {formatUsd(bundle.deltaUsd, true)} ({bundle.deltaPct >= 0 ? '+' : ''}
                {bundle.deltaPct.toFixed(2)}%)
              </span>
            )}
          </div>
          <p className="mt-0.5 font-mono text-[11px] tabular-nums text-zinc-500">
            {latestPoint
              ? `${latestPoint.fullUtc}${
                  isSparse
                    ? ` · ${pluralizeSnapshots(chartData.length)} (накопление)`
                    : isMultiProfile
                      ? ' · Сравнение профилей MT5'
                      : latestPoint.balance !== null
                        ? ` · Баланс ${formatUsd(latestPoint.balance)}`
                        : ''
                }`
              : 'Ожидание снимков эквити'}
          </p>
        </div>

        <div
          role="group"
          aria-label="Период графика"
          className="inline-flex items-center rounded-full border border-white/10 bg-black p-1"
        >
          {DAY_OPTIONS.map((opt) => (
            <button
              key={opt.d}
              type="button"
              onClick={() => onDaysChange(opt.d)}
              className={`rounded-full px-3 py-1 text-xs font-medium transition-colors duration-150 ${
                days === opt.d ? 'bg-white text-black' : 'text-zinc-400 hover:text-white'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      <div className="mt-4">
        {chartData.length === 0 ? (
          <div className="flex h-60 flex-col items-center justify-center gap-1 rounded-2xl border border-dashed border-white/10 px-4 text-center">
            <p className="text-xs font-medium text-zinc-400">
              Снимков эквити за последние {days} дн. пока нет
            </p>
            <p className="text-[11px] text-zinc-600">
              Кривая появится автоматически после первых тиков торгового контура
            </p>
          </div>
        ) : (
          <div className="h-64 w-full sm:h-72">
            <ResponsiveContainer width="100%" height="100%">
              {isMultiProfile ? (
                <LineChart data={chartData} margin={{ top: 10, right: 6, left: -12, bottom: 0 }}>
                  <CartesianGrid stroke="#1A1A20" strokeDasharray="2 3" vertical={false} />
                  <XAxis
                    dataKey="timestamp_utc"
                    tickFormatter={formatAxisDate}
                    tick={{ fontSize: 10, fill: '#71717a', fontFamily: 'var(--font-mono)' }}
                    axisLine={{ stroke: '#1F1F24' }}
                    tickLine={false}
                    minTickGap={26}
                  />
                  <YAxis
                    orientation="right"
                    tickFormatter={(v: number) => compactUsd(v)}
                    tick={{ fontSize: 10, fill: '#71717a', fontFamily: 'var(--font-mono)' }}
                    axisLine={false}
                    tickLine={false}
                    width={58}
                    domain={yDomain}
                  />
                  <Tooltip
                    cursor={{ stroke: 'rgba(255,255,255,0.22)', strokeDasharray: '2 3' }}
                    labelFormatter={(label) => {
                      const d = new Date(String(label));
                      return Number.isNaN(d.getTime())
                        ? String(label)
                        : `${d.toISOString().replace('T', ' ').slice(0, 16)} UTC`;
                    }}
                    formatter={(value: unknown, name: string) => [
                      formatTooltipUsd(value),
                      name === 'total_equity' ? 'Total Equity' : name,
                    ]}
                    contentStyle={{
                      backgroundColor: 'rgba(14, 14, 18, 0.94)',
                      border: '1px solid rgba(255, 255, 255, 0.12)',
                      borderRadius: '12px',
                      fontSize: '11px',
                      fontFamily: 'var(--font-mono)',
                      color: '#fafafa',
                    }}
                  />
                  <Line
                    type="linear"
                    dataKey="total_equity"
                    name="Total"
                    stroke="#ffffff"
                    strokeWidth={1.85}
                    dot={sparseDot}
                    activeDot={{ r: 3.5, fill: '#ffffff', stroke: '#08080a', strokeWidth: 1.5 }}
                    isAnimationActive={false}
                  />
                  {bundle.seriesKeys.map((key, idx) => (
                    <Line
                      key={key}
                      type="linear"
                      dataKey={key}
                      name={key}
                      stroke={idx === 0 ? '#a1a1aa' : '#52525b'}
                      strokeWidth={1.3}
                      strokeDasharray={idx === 0 ? undefined : '4 3'}
                      dot={isSparse ? { r: 2.5, fill: idx === 0 ? '#a1a1aa' : '#71717a' } : false}
                      activeDot={{ r: 3, fill: idx === 0 ? '#a1a1aa' : '#71717a' }}
                      isAnimationActive={false}
                    />
                  ))}
                </LineChart>
              ) : (
                <AreaChart data={chartData} margin={{ top: 10, right: 6, left: -12, bottom: 0 }}>
                  <defs>
                    <linearGradient id={`eq-fill-${uid}`} x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#ffffff" stopOpacity={0.16} />
                      <stop offset="75%" stopColor="#ffffff" stopOpacity={0.02} />
                      <stop offset="100%" stopColor="#ffffff" stopOpacity={0.0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid stroke="#1A1A20" strokeDasharray="2 3" vertical={false} />
                  <XAxis
                    dataKey="shortDate"
                    tick={{ fontSize: 10, fill: '#71717a', fontFamily: 'var(--font-mono)' }}
                    axisLine={{ stroke: '#1F1F24' }}
                    tickLine={false}
                    minTickGap={24}
                  />
                  <YAxis
                    orientation="right"
                    tickFormatter={(v: number) => compactUsd(v)}
                    tick={{ fontSize: 10, fill: '#71717a', fontFamily: 'var(--font-mono)' }}
                    axisLine={false}
                    tickLine={false}
                    width={58}
                    domain={yDomain}
                  />
                  <Tooltip
                    cursor={{ stroke: 'rgba(255,255,255,0.22)', strokeDasharray: '2 3' }}
                    labelFormatter={(_, payload) =>
                      payload?.[0]?.payload?.fullUtc ? String(payload[0].payload.fullUtc) : ''
                    }
                    formatter={(value: unknown, name: string) => [
                      formatTooltipUsd(value),
                      name === 'equity' ? 'Эквити' : 'Баланс',
                    ]}
                    contentStyle={{
                      backgroundColor: 'rgba(14, 14, 18, 0.94)',
                      border: '1px solid rgba(255, 255, 255, 0.12)',
                      borderRadius: '12px',
                      fontSize: '11px',
                      fontFamily: 'var(--font-mono)',
                      color: '#fafafa',
                    }}
                  />
                  <Area
                    type="linear"
                    dataKey="equity"
                    stroke="#ffffff"
                    strokeWidth={1.85}
                    fill={`url(#eq-fill-${uid})`}
                    dot={sparseDot}
                    activeDot={{ r: 3.5, fill: '#ffffff', stroke: '#08080a', strokeWidth: 1.5 }}
                    isAnimationActive={false}
                  />
                  <Line
                    type="linear"
                    dataKey="balance"
                    stroke="#71717a"
                    strokeWidth={1.25}
                    strokeDasharray="3 3"
                    dot={false}
                    isAnimationActive={false}
                  />
                </AreaChart>
              )}
            </ResponsiveContainer>
          </div>
        )}
      </div>
    </section>
  );
}
