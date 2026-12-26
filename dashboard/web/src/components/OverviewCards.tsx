import { formatR, formatUsd, pnlToneClass } from '../lib/format';
import type {
  AccountFilterValue,
  OverviewResponse,
  StatsResponse,
} from '../types/api';

interface OverviewCardsProps {
  account: AccountFilterValue;
  overview: OverviewResponse | null;
  stats: StatsResponse | null;
}

export function OverviewCards({ account, overview, stats }: OverviewCardsProps) {
  const selectedAccount =
    account !== 'all'
      ? overview?.accounts.find((a) => a.account === account) ?? null
      : null;

  const balance = selectedAccount ? selectedAccount.balance : overview?.totals.balance;
  const equity = selectedAccount ? selectedAccount.equity : overview?.totals.equity;
  const floatingPnl = selectedAccount
    ? selectedAccount.floating_pnl
    : overview?.totals.floating_pnl;
  const openCount = selectedAccount
    ? selectedAccount.open_positions_count
    : overview?.totals.open_positions_count ?? 0;
  const marginFree = selectedAccount
    ? selectedAccount.margin_free
    : overview?.totals.margin_free;

  const summary = stats?.summary;
  const pfDisplay =
    summary === undefined
      ? '—'
      : summary.profit_factor === null
        ? '∞'
        : summary.profit_factor.toFixed(2);

  return (
    <section aria-label="Сводные показатели" className="space-y-4">
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <p className="text-xs font-medium text-slate-500">Баланс</p>
          <p className="mt-1 text-lg font-semibold tabular-nums text-slate-900 sm:text-xl">
            {formatUsd(balance)}
          </p>
          <p className="mt-1 text-xs text-slate-400">
            Св. маржа: {formatUsd(marginFree)}
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <p className="text-xs font-medium text-slate-500">Эквити</p>
          <p className="mt-1 text-lg font-semibold tabular-nums text-slate-900 sm:text-xl">
            {formatUsd(equity)}
          </p>
          <p className="mt-1 text-xs text-slate-400">Открытых позиций: {openCount}</p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <p className="text-xs font-medium text-slate-500">Плавающий PnL</p>
          <p
            className={`mt-1 text-lg font-semibold tabular-nums sm:text-xl ${pnlToneClass(floatingPnl)}`}
          >
            {formatUsd(floatingPnl, true)}
          </p>
          <p className="mt-1 text-xs text-slate-400">
            Реализовано: {formatUsd(summary?.total_usd, true)}
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <p className="text-xs font-medium text-slate-500">Эффективность</p>
          <p
            className={`mt-1 text-lg font-semibold tabular-nums sm:text-xl ${pnlToneClass(summary?.total_r)}`}
          >
            {formatR(summary?.total_r)}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            WR {summary ? `${summary.winrate.toFixed(1)}%` : '—'} · PF {pfDisplay} · DD{' '}
            {summary ? `${summary.max_drawdown_pct.toFixed(2)}%` : '—'}
          </p>
        </div>
      </div>

      {summary && (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="rounded-lg border border-slate-200 bg-white px-3.5 py-2.5 text-xs">
            <span className="text-slate-500">Сделок (W/L)</span>
            <p className="mt-0.5 font-semibold text-slate-800 tabular-nums">
              {summary.trades_count} ({summary.wins}/{summary.losses})
            </p>
          </div>
          <div className="rounded-lg border border-slate-200 bg-white px-3.5 py-2.5 text-xs">
            <span className="text-slate-500">Max Drawdown</span>
            <p className="mt-0.5 font-semibold text-slate-800 tabular-nums">
              {summary.max_drawdown_pct.toFixed(2)}% ({formatUsd(summary.max_drawdown_usd)})
            </p>
          </div>
          <div className="rounded-lg border border-slate-200 bg-white px-3.5 py-2.5 text-xs">
            <span className="text-slate-500">Ср. спред / слиппедж</span>
            <p className="mt-0.5 font-semibold text-slate-800 tabular-nums">
              {summary.avg_spread_pips.toFixed(2)}p / {summary.avg_slippage_pips.toFixed(2)}p
            </p>
          </div>
          <div className="rounded-lg border border-slate-200 bg-white px-3.5 py-2.5 text-xs">
            <span className="text-slate-500">Комиссия / Своп</span>
            <p className="mt-0.5 font-semibold text-slate-800 tabular-nums">
              {formatUsd(summary.total_commission, true)} / {formatUsd(summary.total_swap, true)}
            </p>
          </div>
        </div>
      )}

      {account === 'all' && overview && overview.accounts.length > 1 && (
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {overview.accounts.map((acc) => {
            const accStats = stats?.accounts[acc.account];
            return (
              <div
                key={acc.account}
                className="rounded-xl border border-slate-200 bg-white p-4"
              >
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-slate-900">{acc.label}</h3>
                    <p className="text-xs text-slate-500">{acc.server ?? acc.account}</p>
                  </div>
                  <span
                    className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                      acc.mt5_connected && acc.status === 'ok'
                        ? 'bg-emerald-50 text-emerald-700'
                        : 'bg-amber-50 text-amber-700'
                    }`}
                  >
                    {acc.status}
                  </span>
                </div>

                <dl className="mt-3 grid grid-cols-3 gap-2 border-t border-slate-100 pt-3 text-xs">
                  <div>
                    <dt className="text-slate-400">Баланс</dt>
                    <dd className="font-semibold text-slate-800 tabular-nums">
                      {formatUsd(acc.balance)}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-400">Эквити</dt>
                    <dd className="font-semibold text-slate-800 tabular-nums">
                      {formatUsd(acc.equity)}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-400">Плавающий</dt>
                    <dd className={`font-semibold tabular-nums ${pnlToneClass(acc.floating_pnl)}`}>
                      {formatUsd(acc.floating_pnl, true)}
                    </dd>
                  </div>
                </dl>

                {accStats && (
                  <div className="mt-2.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-slate-500">
                    <span>Сделок: {accStats.trades_count}</span>
                    <span>WR: {accStats.winrate.toFixed(1)}%</span>
                    <span>
                      PF:{' '}
                      {accStats.profit_factor === null ? '∞' : accStats.profit_factor.toFixed(2)}
                    </span>
                    <span className={pnlToneClass(accStats.total_r)}>
                      {formatR(accStats.total_r)}
                    </span>
                    <span>DD: {accStats.max_drawdown_pct.toFixed(2)}%</span>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
