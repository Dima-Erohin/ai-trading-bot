import {
  formatPrice,
  formatR,
  formatShortUtc,
  formatUsd,
  pnlToneClass,
} from '../lib/format';
import type { OpenPosition } from '../types/api';

interface OpenPositionsTableProps {
  positions: OpenPosition[];
}

export function OpenPositionsTable({ positions }: OpenPositionsTableProps) {
  return (
    <section
      aria-label="Открытые позиции"
      className="rounded-xl border border-slate-200 bg-white p-4"
    >
      <div className="mb-3 flex items-center justify-between">
        <h2 className="text-sm font-semibold text-slate-900">
          Открытые позиции ({positions.length})
        </h2>
      </div>

      {positions.length === 0 ? (
        <div className="rounded-lg border border-dashed border-slate-200 py-8 text-center text-xs text-slate-500">
          Открытых позиций нет
        </div>
      ) : (
        <div
          tabIndex={0}
          role="region"
          aria-label="Таблица открытых позиций"
          className="max-h-[70vh] overflow-auto rounded-lg border border-slate-200"
        >
          <table className="w-full min-w-[740px] border-separate border-spacing-0 text-left text-xs">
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
                  Вход → Тек.
                </th>
                <th scope="col" className="border-b border-slate-200 px-3 py-2.5 text-right">
                  SL / TP
                </th>
                <th scope="col" className="border-b border-slate-200 px-3 py-2.5 text-right">
                  PnL ($ / R)
                </th>
                <th scope="col" className="border-b border-slate-200 px-3 py-2.5 text-right">
                  Открыта
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {positions.map((pos, idx) => (
                <tr key={`${pos.account}-${pos.ticket ?? pos.position_id ?? idx}`}>
                  <td className="whitespace-nowrap px-3 py-2.5 font-medium text-slate-700">
                    {pos.account_label}
                  </td>
                  <th scope="row" className="whitespace-nowrap px-3 py-2.5 font-semibold text-slate-900">
                    <div>{pos.symbol}</div>
                    {pos.broker_symbol && pos.broker_symbol !== pos.symbol && (
                      <div className="text-[11px] font-normal text-slate-400">
                        {pos.broker_symbol}
                      </div>
                    )}
                  </th>
                  <td className="whitespace-nowrap px-3 py-2.5">
                    <span
                      className={`inline-block rounded px-1.5 py-0.5 text-[11px] font-semibold ${
                        pos.direction === 'LONG'
                          ? 'bg-emerald-50 text-emerald-700'
                          : 'bg-rose-50 text-rose-700'
                      }`}
                    >
                      {pos.direction}
                    </span>
                  </td>
                  <td className="whitespace-nowrap px-3 py-2.5 text-right tabular-nums text-slate-700">
                    {pos.volume.toFixed(2)}
                  </td>
                  <td className="whitespace-nowrap px-3 py-2.5 text-right tabular-nums text-slate-700">
                    {formatPrice(pos.entry_price)} → {formatPrice(pos.current_price)}
                  </td>
                  <td className="whitespace-nowrap px-3 py-2.5 text-right tabular-nums text-slate-500">
                    {formatPrice(pos.sl)} / {formatPrice(pos.tp)}
                  </td>
                  <td
                    className={`whitespace-nowrap px-3 py-2.5 text-right font-semibold tabular-nums ${pnlToneClass(pos.floating_pnl_usd)}`}
                  >
                    <div>{formatUsd(pos.floating_pnl_usd, true)}</div>
                    <div className="text-[11px] font-normal">
                      {formatR(pos.floating_pnl_r)}
                    </div>
                  </td>
                  <td className="whitespace-nowrap px-3 py-2.5 text-right tabular-nums text-slate-500">
                    {formatShortUtc(pos.opened_at_utc)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
