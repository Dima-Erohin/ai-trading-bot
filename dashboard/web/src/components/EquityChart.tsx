import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { formatUsd } from '../lib/format';
import type { AccountFilterValue, EquityResponse } from '../types/api';

interface EquityChartProps {
  account: AccountFilterValue;
  days: number;
  onDaysChange: (days: number) => void;
  equity: EquityResponse | null;
}

const LINE_COLORS = ['#0f172a', '#2563eb', '#059669', '#d97706'];
const DAY_OPTIONS = [7, 14, 30];

function formatAxisDate(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  const dd = String(date.getUTCDate()).padStart(2, '0');
  const mm = String(date.getUTCMonth() + 1).padStart(2, '0');
  return `${dd}.${mm}`;
}

export function EquityChart({
  account,
  days,
  onDaysChange,
  equity,
}: EquityChartProps) {
  const accountKeys = Object.keys(equity?.series ?? {});
  const isSingleAccount = account !== 'all' || accountKeys.length === 1;
  const singleKey = account !== 'all' ? account : accountKeys[0];
  const singleData = singleKey ? equity?.series[singleKey] ?? [] : [];
  const chartData = isSingleAccount ? singleData : equity?.combined ?? [];

  return (
    <section
      aria-label="Кривая эквити"
      className="rounded-xl border border-slate-200 bg-white p-4"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">Кривая эквити</h2>
          <p className="text-xs text-slate-500">
            {isSingleAccount
              ? 'Эквити и баланс по снимкам SQLite'
              : 'Сравнение эквити профилей'}
          </p>
        </div>

        <div className="inline-flex items-center gap-1 rounded-lg border border-slate-200 p-0.5">
          {DAY_OPTIONS.map((d) => (
            <button
              key={d}
              type="button"
              onClick={() => onDaysChange(d)}
              className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                days === d
                  ? 'bg-slate-900 text-white'
                  : 'text-slate-600 hover:bg-slate-100'
              }`}
            >
              {d}д
            </button>
          ))}
        </div>
      </div>

      {chartData.length === 0 ? (
        <div className="flex h-60 items-center justify-center rounded-lg border border-dashed border-slate-200 text-xs text-slate-500">
          Нет снимков equity_snapshots за выбранный период
        </div>
      ) : (
        <div className="h-64 w-full sm:h-72">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis
                dataKey="timestamp_utc"
                tickFormatter={formatAxisDate}
                tick={{ fontSize: 11, fill: '#64748b' }}
                minTickGap={28}
              />
              <YAxis
                tickFormatter={(val: number) => `$${Math.round(val).toLocaleString('en-US')}`}
                tick={{ fontSize: 11, fill: '#64748b' }}
                width={68}
                domain={['auto', 'auto']}
              />
              <Tooltip
                labelFormatter={(label) => {
                  const d = new Date(String(label));
                  return Number.isNaN(d.getTime())
                    ? String(label)
                    : d.toISOString().replace('T', ' ').slice(0, 16) + ' UTC';
                }}
                formatter={(value: unknown, name: string) => [
                  formatUsd(Number(value)),
                  name,
                ]}
                contentStyle={{
                  fontSize: '12px',
                  borderRadius: '8px',
                  borderColor: '#e2e8f0',
                }}
              />
              <Legend wrapperStyle={{ fontSize: '12px' }} />

              {isSingleAccount ? (
                <>
                  <Line
                    type="monotone"
                    dataKey="equity"
                    name="Эквити"
                    stroke="#0f172a"
                    strokeWidth={2}
                    dot={false}
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="balance"
                    name="Баланс"
                    stroke="#94a3b8"
                    strokeWidth={1.5}
                    strokeDasharray="4 4"
                    dot={false}
                    isAnimationActive={false}
                  />
                </>
              ) : (
                accountKeys.map((key, idx) => (
                  <Line
                    key={key}
                    type="monotone"
                    dataKey={key}
                    name={key}
                    stroke={LINE_COLORS[idx % LINE_COLORS.length]}
                    strokeWidth={2}
                    dot={false}
                    isAnimationActive={false}
                  />
                ))
              )}
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
    </section>
  );
}
