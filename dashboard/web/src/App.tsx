import { useState } from 'react';
import {
  BarChart3,
  Briefcase,
  History,
  ScrollText,
} from 'lucide-react';
import { AccountFilter } from './components/AccountFilter';
import { EquityChart } from './components/EquityChart';
import { EventsLogFeed } from './components/EventsLogFeed';
import { OpenPositionsTable } from './components/OpenPositionsTable';
import { OverviewCards } from './components/OverviewCards';
import { ServiceStatusBar } from './components/ServiceStatusBar';
import { TradeHistoryTable } from './components/TradeHistoryTable';
import { useDashboardData } from './hooks/useDashboardData';

type DashboardTab = 'overview' | 'positions' | 'history' | 'events';

const NAV_ITEMS: Array<{
  id: DashboardTab;
  label: string;
  icon: typeof BarChart3;
}> = [
  { id: 'overview', label: 'Обзор', icon: BarChart3 },
  { id: 'positions', label: 'Сделки', icon: Briefcase },
  { id: 'history', label: 'История', icon: History },
  { id: 'events', label: 'События', icon: ScrollText },
];

export function App() {
  const [activeTab, setActiveTab] = useState<DashboardTab>('overview');
  const data = useDashboardData();

  return (
    <div className="mx-auto flex min-h-screen max-w-6xl flex-col gap-4 px-3 py-3 pb-8 sm:px-6 sm:py-5">
      <ServiceStatusBar
        overview={data.overview}
        isRefreshing={data.isRefreshing}
        onRefresh={() => void data.refresh()}
      />

      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <nav
          aria-label="Разделы дашборда"
          className="flex items-center gap-1 overflow-x-auto border-b border-slate-200"
        >
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
            const active = activeTab === id;
            const badge =
              id === 'positions' && data.positions
                ? data.positions.count
                : id === 'history' && data.history
                  ? data.history.total
                  : null;

            return (
              <button
                key={id}
                type="button"
                aria-current={active ? 'page' : undefined}
                onClick={() => setActiveTab(id)}
                className={`relative inline-flex shrink-0 items-center gap-1.5 px-3 py-2.5 text-xs font-medium transition sm:text-sm ${
                  active
                    ? 'text-slate-950 after:absolute after:inset-x-0 after:bottom-0 after:border-b-2 after:border-slate-900 after:content-[""]'
                    : 'text-slate-500 hover:text-slate-800'
                }`}
              >
                <Icon className="h-4 w-4" aria-hidden="true" />
                <span>{label}</span>
                {badge !== null && (
                  <span className="rounded-full bg-slate-100 px-1.5 py-0.5 text-[10px] font-semibold tabular-nums text-slate-600">
                    {badge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        <AccountFilter
          value={data.account}
          accounts={data.overview?.accounts ?? []}
          onChange={data.setAccount}
        />
      </div>

      {data.error && (
        <div
          role="alert"
          className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-700"
        >
          Ошибка загрузки данных: <strong>{data.error}</strong>
        </div>
      )}

      {data.isLoading ? (
        <div className="rounded-xl border border-slate-200 bg-white p-10 text-center text-sm text-slate-500">
          Загрузка данных дашборда...
        </div>
      ) : (
        <main className="space-y-4">
          {activeTab === 'overview' && (
            <>
              <OverviewCards
                account={data.account}
                overview={data.overview}
                stats={data.stats}
              />
              <EquityChart
                account={data.account}
                days={data.equityDays}
                onDaysChange={data.setEquityDays}
                equity={data.equity}
              />
              <OpenPositionsTable positions={data.positions?.positions ?? []} />
            </>
          )}

          {activeTab === 'positions' && (
            <OpenPositionsTable positions={data.positions?.positions ?? []} />
          )}

          {activeTab === 'history' && (
            <TradeHistoryTable
              trades={data.history?.trades ?? []}
              total={data.history?.total ?? 0}
              page={data.historyPage}
              limit={data.historyLimit}
              resultFilter={data.historyResult}
              onResultFilterChange={data.setHistoryResult}
              onPageChange={data.setHistoryPage}
            />
          )}

          {activeTab === 'events' && (
            <EventsLogFeed events={data.events?.events ?? []} />
          )}
        </main>
      )}
    </div>
  );
}

export default App;
