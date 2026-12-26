import {
  formatPrice,
  formatR,
  formatShortUtc,
  formatUsd,
  pnlToneClass,
} from '../lib/format';
import type { ClosedTrade, HistoryResultFilter } from '../types/api';

interface TradeHistoryTableProps {
  trades: ClosedTrade[];
  total: number;
  page: number;
  limit: number;
  resultFilter: HistoryResultFilter;
  onResultFilterChange: (next: HistoryResultFilter) => void;
  onPageChange: (nextPage: number) => void;
}

const RESULT_OPTIONS: Array<{ id: HistoryResultFilter; label: string }> = [
  { id: 'all', label: 'Все' },
  { id: 'win', label: 'Прибыль' },
  { id: 'loss', label: 'Убыток' },
];

export function TradeHistoryTable({
  trades,
  total,
  page,
  limit,
  resultFilter,
  onResultFilterChange,
  onPageChange,
}: TradeHistoryTableProps) {
  const totalPages = Math.max(1, Math.ceil(total / limit));
  const canPrev = page > 0;
  const canNext = page + 1 < totalPages;

  return (
    <section
      aria-label="История сделок"
      className="rounded-xl border border-slate-200 bg-white p-4"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">
            История сделок ({total})
          </h2>
          <p className="text-xs text-slate-500">
            Закрытые сделки с учётом комиссий, свопа, спреда и проскальзывания
          </p>
        </div>

        <div className="inline-flex items-center gap-1 rounded-lg border border-slate-200 p-0.5">
          {RESULT_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              onClick={() => onResultFilterChange(opt.id)}
              className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                resultFilter === opt.id
                  ? 'bg-slate-900 text-white'
                  : 'text-slate-600 hover:bg-slate-100'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {trades.length === 0 ? (
        <div className="rounded-lg border border-dashed border-slate-200 py-8 text-center text-xs text-slate-500">
          Закрытых сделок по выбранному фильтру нет
        </div>
      ) : (
        <>
          <div
            tabIndex={0}
            role="region"
            aria-label="Таблица истории закрытых сделок"
            className="max-h-[70vh] overflow-auto rounded-lg border border-slate-200"
          >
            <table className="w-full min-w-[920px] border-separate border-spacing-0 text-left text-xs">
              <thead className="sticky top-0 z-10 bg-slate-50 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                <tr>
                  <th scope="col" className="border-b border-slate-200 px-3 py-2.5">
                    Счёт
                  </th>
                  <th scope="col" className="border-b border-slate-200 px-3 py-2.5">
                    Инструмент
                  </th>
                  <th scope="col" className="border-b border-slate-200 px-3 py-2.5">
                    Сторона
                  </th>
                  <th scope="col" className="border-b border-slate-200 px-3 py-2.5 text-right">
                    Лот
                  </th>
                  <th scope="col" className="border-b border-slate-200 px-3 py-2.5 text-right">
                    Вход → Выход
                  </th>
                  <th scope="col" className="border-b border-slate-200 px-3 py-2.5 text-right">
                    PnL ($ / R)
                  </th>
                  <th scope="col" className="border-b border-slate-200 px-3 py-2.5 text-right">
                    Ком. / Своп
                  </th>
                  <th scope="col" className="border-b border-slate-200 px-3 py-2.5 text-right">
                    Спред / Слип.
                  </th>
                  <th scope="col" className="border-b border-slate-200 px-3 py-2.5">
                    Причина
                  </th>
                  <th scope="col" className="border-b border-slate-200 px-3 py-2.5 text-right">
                    Закрыта
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {trades.map((tr) => (
                  <tr key={`${tr.account}-${tr.id}`}>
                    <td className="whitespace-nowrap px-3 py-2.5 font-medium text-slate-700">
                      {tr.account_label}
                    </td>
                    <th scope="row" className="whitespace-nowrap px-3 py-2.5 font-semibold text-slate-900">
                      <div>{tr.symbol}</div>
                      {tr.broker_symbol && tr.broker_symbol !== tr.symbol && (
                        <div className="text-[11px] font-normal text-slate-400">
                          {tr.broker_symbol}
                        </div>
                      )}
                    </th>
                    <td className="whitespace-nowrap px-3 py-2.5">
                      <span
                        className={`inline-block rounded px-1.5 py-0.5 text-[11px] font-semibold ${
                          tr.direction === 'LONG'
                            ? 'bg-emerald-50 text-emerald-700'
                            : 'bg-rose-50 text-rose-700'
                        }`}
                      >
                        {tr.direction}
                      </span>
                    </td>
                    <td className="whitespace-nowrap px-3 py-2.5 text-right tabular-nums text-slate-700">
                      {tr.volume.toFixed(2)}
                    </td>
                    <td className="whitespace-nowrap px-3 py-2.5 text-right tabular-nums text-slate-700">
                      {formatPrice(tr.entry_price)} → {formatPrice(tr.exit_price)}
                    </td>
                    <td
                      className={`whitespace-nowrap px-3 py-2.5 text-right font-semibold tabular-nums ${pnlToneClass(tr.pnl_usd)}`}
                    >
                      <div>{formatUsd(tr.pnl_usd, true)}</div>
                      <div className="text-[11px] font-normal">{formatR(tr.pnl_r)}</div>
                    </td>
                    <td className="whitespace-nowrap px-3 py-2.5 text-right tabular-nums text-slate-500">
                      {formatUsd(tr.commission, true)} / {formatUsd(tr.swap, true)}
                    </td>
                    <td className="whitespace-nowrap px-3 py-2.5 text-right tabular-nums text-slate-500">
                      {tr.spread_pips.toFixed(1)}p / {tr.slippage_pips.toFixed(2)}p
                    </td>
                    <td className="whitespace-nowrap px-3 py-2.5">
                      <span className="rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 text-[11px] font-medium text-slate-600">
                        {tr.close_reason}
                      </span>
                    </td>
                    <td className="whitespace-nowrap px-3 py-2.5 text-right tabular-nums text-slate-500">
                      {formatShortUtc(tr.closed_at_utc)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="mt-3 flex items-center justify-between text-xs text-slate-500">
            <span>
              Страница {page + 1} из {totalPages}
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={!canPrev}
                onClick={() => onPageChange(page - 1)}
                className="rounded-md border border-slate-200 px-3 py-1 font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
              >
                Назад
              </button>
              <button
                type="button"
                disabled={!canNext}
                onClick={() => onPageChange(page + 1)}
                className="rounded-md border border-slate-200 px-3 py-1 font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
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
