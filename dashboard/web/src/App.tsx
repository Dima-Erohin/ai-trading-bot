import { useEffect, useMemo, useState } from 'react';
import { Users } from 'lucide-react';
import { AccessDeniedView } from './components/AccessDeniedView';
import { AccessDrawerModal } from './components/AccessDrawerModal';
import { AccountCardCarousel } from './components/AccountCardCarousel';
import {
  EventsFeedSection,
  OpenPositionsSection,
  TradeHistorySection,
} from './components/DashboardSections';
import { EquityChart } from './components/EquityChart';
import { GlassAccountCard } from './components/GlassAccountCard';
import { useDashboardData } from './hooks/useDashboardData';
import { formatAge, formatR, formatShortUtc, formatUsd } from './lib/format';
import { buildAccountCards, darkPnlTone, getAccountMetrics } from './lib/selectors';
import { triggerLightHaptic } from './lib/telegram';
import type { ConnectionStatus, StatsResponse } from './types/api';

type DashboardTab = 'overview' | 'positions' | 'history' | 'events';

const ALL_NAV_TABS: Array<{ id: DashboardTab; label: string; techOnly?: boolean }> = [
  { id: 'overview', label: 'Обзор' },
  { id: 'positions', label: 'Позиции' },
  { id: 'history', label: 'История' },
  { id: 'events', label: 'События', techOnly: true },
];

export function App() {
  const [activeTab, setActiveTab] = useState<DashboardTab>('overview');
  const [accessOpen, setAccessOpen] = useState(false);
  const data = useDashboardData();

  const canViewTech = Boolean(data.me?.permissions.can_view_tech);
  const canOpenAccess = Boolean(
    data.me?.permissions.can_invite || data.me?.permissions.can_manage_users,
  );

  const navTabs = useMemo(
    () => ALL_NAV_TABS.filter((tab) => !tab.techOnly || canViewTech),
    [canViewTech],
  );

  // Immediately kick viewer off the Events tab if tech permission is absent or revoked live
  useEffect(() => {
    if (!canViewTech && activeTab === 'events') {
      setActiveTab('overview');
    }
  }, [canViewTech, activeTab]);

  // Close Access panel if permissions were revoked live
  useEffect(() => {
    if (!canOpenAccess && accessOpen) {
      setAccessOpen(false);
    }
  }, [canOpenAccess, accessOpen]);

  // Preserve full-portfolio stats so inactive carousel cards keep accurate R when filtering a single account
  const [cachedAllStats, setCachedAllStats] = useState<StatsResponse | null>(null);

  useEffect(() => {
    if (data.stats?.account === 'all') {
      setCachedAllStats(data.stats);
    }
  }, [data.stats]);

  const cards = useMemo(
    () => buildAccountCards(data.overview, data.stats, cachedAllStats),
    [data.overview, data.stats, cachedAllStats],
  );

  const metrics = useMemo(
    () => getAccountMetrics(data.account, data.overview, data.stats),
    [data.account, data.overview, data.stats],
  );

  const status = data.overview?.service_status ?? 'offline';
  const statusDot =
    status === 'online'
      ? 'bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.7)]'
      : status === 'degraded'
        ? 'bg-amber-400'
        : 'bg-zinc-500';

  const lastScan = canViewTech ? data.overview?.last_scan : null;

  const pillMeta: Record<
    ConnectionStatus,
    { label: string; dotClass: string; textClass: string; title: string }
  > = {
    live: {
      label: 'LIVE',
      dotClass: 'bg-emerald-400/90 kronos-live-dot',
      textClass: 'text-zinc-100',
      title: 'Реал-тайм поток активен · Нажмите для обновления',
    },
    connecting: {
      label: 'SYNC',
      dotClass: 'bg-amber-300/80 kronos-sync-dot',
      textClass: 'text-zinc-300',
      title: 'Подключение к потоку обновлений · Нажмите для обновления',
    },
    reconnecting: {
      label: 'RETRY',
      dotClass: 'bg-amber-400/85 kronos-sync-dot',
      textClass: 'text-amber-200/90',
      title: 'Переподключение · Нажмите для обновления',
    },
    fallback: {
      label: 'POLL',
      dotClass: 'bg-zinc-400/80',
      textClass: 'text-zinc-300',
      title: 'Обновление каждые 20с · Нажмите для обновления',
    },
  };
  const currentPill = pillMeta[data.connectionStatus];

  const handleStatusPillClick = () => {
    triggerLightHaptic();
    void data.refresh();
  };

  const handleOpenAccess = () => {
    triggerLightHaptic();
    setAccessOpen(true);
  };

  const isAccessDenied =
    data.errorStatus === 401 ||
    data.errorStatus === 403 ||
    Boolean(
      !data.overview &&
        data.error &&
        /initdata|not authorized|signature|authentication|revoked/i.test(data.error),
    );

  if (isAccessDenied) {
    return (
      <AccessDeniedView
        status={data.errorStatus}
        detail={data.error}
        isRefreshing={data.isRefreshing}
        onRetry={() => void data.refresh()}
      />
    );
  }

  if (data.isLoading && !data.overview) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-black px-4 text-zinc-50">
        <div className="kronos-liquid-card rounded-[24px] px-7 py-5 text-center">
          <p className="text-sm font-semibold tracking-tight text-white">Kronos</p>
          <p className="mt-1 text-xs text-zinc-400">Проверка доступа и загрузка данных...</p>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-black text-zinc-50">
      <div className="mx-auto max-w-6xl px-3 pb-10 pt-3 sm:px-6 sm:pt-5">
        {/* Floating Liquid Glass Pill Header */}
        <header className="relative z-20 flex items-center justify-between gap-2 rounded-full bg-zinc-950/75 px-3 py-2 shadow-[inset_0_1px_0_rgba(255,255,255,0.12),inset_0_0_0_1px_rgba(255,255,255,0.06)] backdrop-blur-md sm:px-4">
          <div className="flex min-w-0 items-center gap-2.5 pl-1">
            <span className={`h-2 w-2 shrink-0 rounded-full ${statusDot}`} aria-hidden="true" />
            <h1 className="truncate text-sm font-bold tracking-tight text-white sm:text-base">
              Kronos
            </h1>
            {canViewTech && (
              <span className="hidden truncate text-xs text-zinc-500 sm:inline">
                {formatAge(data.overview?.heartbeat_age_sec)}
                {lastScan ? ` · скан ${formatShortUtc(lastScan.timestamp_utc)}` : ''}
              </span>
            )}
          </div>

          <nav aria-label="Разделы дашборда" className="hidden items-center gap-1 md:flex">
            {navTabs.map((tab) => {
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  aria-current={active ? 'page' : undefined}
                  onClick={() => setActiveTab(tab.id)}
                  className={`rounded-full px-3.5 py-1.5 text-xs font-medium transition-colors duration-150 ${
                    active ? 'bg-white font-semibold text-black' : 'text-zinc-400 hover:text-white'
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </nav>

          <div className="flex shrink-0 items-center gap-1.5">
            {canOpenAccess && data.me && (
              <button
                type="button"
                onClick={handleOpenAccess}
                aria-label="Управление доступом и приглашениями"
                title="Доступ и приглашения"
                className="kronos-status-pill inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full px-2.5 py-1.5 text-xs font-medium text-zinc-200 transition-[transform,opacity,background] duration-150 active:scale-[0.96] sm:px-3"
              >
                <Users className="h-3.5 w-3.5 text-zinc-200" aria-hidden="true" />
                <span className="hidden sm:inline">Доступ</span>
              </button>
            )}

            <button
              type="button"
              onClick={handleStatusPillClick}
              aria-busy={data.isRefreshing}
              aria-label={`Статус потока: ${currentPill.label}. Нажмите для обновления данных`}
              title={currentPill.title}
              className={`kronos-status-pill inline-flex shrink-0 items-center gap-2 whitespace-nowrap rounded-full px-3 py-1.5 font-mono text-[11px] font-medium tracking-[0.12em] transition-[transform,opacity,background] duration-150 active:scale-[0.96] ${
                currentPill.textClass
              } ${data.isRefreshing ? 'opacity-70' : 'opacity-100'}`}
            >
              <span className="relative flex h-2 w-2 items-center justify-center" aria-hidden="true">
                {data.connectionStatus === 'live' && !data.isRefreshing && (
                  <span className="kronos-live-ring absolute inset-0 rounded-full bg-emerald-400/60" />
                )}
                <span
                  className={`relative h-1.5 w-1.5 rounded-full transition-transform duration-150 ${
                    data.isRefreshing
                      ? 'scale-75 bg-white/85 kronos-sync-dot'
                      : currentPill.dotClass
                  }`}
                />
              </span>
              <span>{data.isRefreshing ? 'SYNC' : currentPill.label}</span>
            </button>
          </div>
        </header>

        {/* Liquid Glass Stage: KRONOS lettering refracting naturally behind account cards */}
        <div className="relative mt-4 pt-9 sm:pt-14">
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-x-0 top-0 flex select-none justify-center overflow-hidden"
          >
            <div className="absolute top-4 h-24 w-64 rounded-full bg-white/[0.10] blur-3xl sm:h-32 sm:w-[420px]" />
            <span className="relative text-[4.4rem] font-extrabold leading-[0.82] tracking-[-0.055em] text-white/92 sm:text-[7.2rem] md:text-[8.8rem]">
              KRONOS
            </span>
          </div>

          <div className="relative z-10">
            <AccountCardCarousel
              cards={cards}
              activeAccount={data.account}
              onSelectAccount={data.setAccount}
              renderCard={(card, isActive, onSelect) => (
                <GlassAccountCard card={card} isActive={isActive} onSelect={onSelect} />
              )}
            />
          </div>
        </div>

        {/* Mobile pill navigation bar */}
        <nav
          aria-label="Разделы дашборда (мобильный)"
          className="mt-4 flex items-center gap-1 overflow-x-auto rounded-full bg-[#08080A] p-1 shadow-[inset_0_0_0_1px_rgba(255,255,255,0.08)] no-scrollbar md:hidden"
        >
          {navTabs.map((tab) => {
            const active = activeTab === tab.id;
            const count =
              tab.id === 'positions'
                ? data.positions?.count
                : tab.id === 'history'
                  ? data.history?.total
                  : undefined;

            return (
              <button
                key={tab.id}
                type="button"
                aria-current={active ? 'page' : undefined}
                onClick={() => setActiveTab(tab.id)}
                className={`inline-flex flex-1 shrink-0 items-center justify-center gap-1.5 rounded-full px-3 py-2 text-xs font-medium transition-colors duration-150 ${
                  active ? 'bg-white font-semibold text-black' : 'text-zinc-400 hover:text-white'
                }`}
              >
                <span>{tab.label}</span>
                {count !== undefined && (
                  <span
                    className={`font-mono text-[10px] tabular-nums ${
                      active ? 'text-black/70' : 'text-zinc-500'
                    }`}
                  >
                    {count}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Mobile technical status strip (strictly hidden for viewers without can_view_tech) */}
        {canViewTech && (
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 px-1 text-[11px] text-zinc-500 md:hidden">
            <span>Heartbeat: {formatAge(data.overview?.heartbeat_age_sec)}</span>
            <span>
              Скан:{' '}
              {lastScan
                ? `${String(lastScan.status ?? 'ok').toUpperCase()} · ${formatShortUtc(
                    lastScan.timestamp_utc,
                  )}`
                : '—'}
            </span>
          </div>
        )}

        {data.error && (
          <div
            role="alert"
            className="mt-4 rounded-2xl border border-rose-500/30 bg-rose-950/30 px-4 py-3 text-xs text-rose-300"
          >
            Ошибка загрузки данных: {data.error}
          </div>
        )}

        {data.isLoading ? (
          <div className="mt-4 rounded-[24px] bg-[#08080A] p-12 text-center text-sm text-zinc-400 shadow-[inset_0_0_0_1px_rgba(255,255,255,0.06)]">
            Загрузка портфеля Kronos...
          </div>
        ) : (
          <main className="mt-4 space-y-4">
            {activeTab === 'overview' && (
              <>
                <section
                  aria-label="Ключевые метрики"
                  className="grid grid-cols-2 gap-3 lg:grid-cols-4"
                >
                  <div className="rounded-[22px] bg-[#0A0A0D] p-4 shadow-[inset_0_1px_0_rgba(255,255,255,0.07),inset_0_0_0_1px_rgba(255,255,255,0.05)]">
                    <p className="text-xs text-zinc-400">Чистая прибыль</p>
                    <p
                      className={`mt-1.5 text-xl font-bold tracking-tight tabular-nums ${darkPnlTone(
                        metrics.totalUsd,
                      )}`}
                    >
                      {formatUsd(metrics.totalUsd, true)}
                    </p>
                    <p className="mt-1 font-mono text-[11px] tabular-nums text-zinc-500">
                      {metrics.tradesCount > 0 ? formatR(metrics.totalR) : '0.00R'} ·{' '}
                      {metrics.tradesCount} сд.
                    </p>
                  </div>

                  <div className="rounded-[22px] bg-[#0A0A0D] p-4 shadow-[inset_0_1px_0_rgba(255,255,255,0.07),inset_0_0_0_1px_rgba(255,255,255,0.05)]">
                    <p className="text-xs text-zinc-400">Винрейт и PF</p>
                    <p className="mt-1.5 text-xl font-bold tracking-tight tabular-nums text-white">
                      {metrics.winrateDisplay}
                    </p>
                    <p className="mt-1 font-mono text-[11px] tabular-nums text-zinc-500">
                      PF {metrics.profitFactorDisplay} · {metrics.wins}W / {metrics.losses}L
                    </p>
                  </div>

                  <div className="rounded-[22px] bg-[#0A0A0D] p-4 shadow-[inset_0_1px_0_rgba(255,255,255,0.07),inset_0_0_0_1px_rgba(255,255,255,0.05)]">
                    <p className="text-xs text-zinc-400">Макс. просадка</p>
                    <p className="mt-1.5 text-xl font-bold tracking-tight tabular-nums text-white">
                      {metrics.maxDrawdownPct.toFixed(2)}%
                    </p>
                    <p className="mt-1 font-mono text-[11px] tabular-nums text-zinc-500">
                      {formatUsd(metrics.maxDrawdownUsd)} · {metrics.maxDrawdownR.toFixed(2)}R
                    </p>
                  </div>

                  <div className="rounded-[22px] bg-[#0A0A0D] p-4 shadow-[inset_0_1px_0_rgba(255,255,255,0.07),inset_0_0_0_1px_rgba(255,255,255,0.05)]">
                    <p className="text-xs text-zinc-400">Свободная маржа</p>
                    <p className="mt-1.5 text-xl font-bold tracking-tight tabular-nums text-white">
                      {formatUsd(metrics.marginFree)}
                    </p>
                    <p className="mt-1 font-mono text-[11px] tabular-nums text-zinc-500">
                      Спред {metrics.avgSpreadDisplay} · Ком.{' '}
                      {formatUsd(metrics.totalCommission, true)}
                    </p>
                  </div>
                </section>

                <EquityChart
                  account={data.account}
                  days={data.equityDays}
                  onDaysChange={data.setEquityDays}
                  equity={data.equity}
                />

                <OpenPositionsSection positions={data.positions?.positions ?? []} />
              </>
            )}

            {activeTab === 'positions' && (
              <OpenPositionsSection positions={data.positions?.positions ?? []} />
            )}

            {activeTab === 'history' && (
              <TradeHistorySection
                trades={data.history?.trades ?? []}
                total={data.history?.total ?? 0}
                page={data.historyPage}
                limit={data.historyLimit}
                resultFilter={data.historyResult}
                onResultFilterChange={data.setHistoryResult}
                onPageChange={data.setHistoryPage}
              />
            )}

            {activeTab === 'events' && canViewTech && (
              <EventsFeedSection events={data.events?.events ?? []} />
            )}
          </main>
        )}
      </div>

      {canOpenAccess && data.me && (
        <AccessDrawerModal
          open={accessOpen}
          me={data.me}
          onClose={() => setAccessOpen(false)}
        />
      )}
    </div>
  );
}

export default App;
