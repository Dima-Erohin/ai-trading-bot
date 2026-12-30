import { Suspense, lazy, useEffect, useMemo, useState } from 'react';
import { Users } from 'lucide-react';
import { AccessDeniedView } from './components/AccessDeniedView';
import { AccountCardCarousel } from './components/AccountCardCarousel';
import {
  EventsFeedSection,
  OpenPositionsSection,
  TradeHistorySection,
} from './components/DashboardSections';
import { GlassAccountCard } from './components/GlassAccountCard';
import { SignalsHeroCard } from './components/SignalsHeroCard';
import { useDashboardData } from './hooks/useDashboardData';
import { formatAge, formatR, formatShortUtc, formatUsd } from './lib/format';
import { buildAccountCards, darkPnlTone, getAccountMetrics } from './lib/selectors';
import { triggerLightHaptic } from './lib/telegram';
import type { ConnectionStatus, StatsResponse } from './types/api';

const EquityChart = lazy(() =>
  import('./components/EquityChart').then((m) => ({ default: m.EquityChart })),
);

const AccessDrawerModal = lazy(() =>
  import('./components/AccessDrawerModal').then((m) => ({ default: m.AccessDrawerModal })),
);

type DashboardTab = 'overview' | 'positions' | 'history' | 'events';

const ALL_NAV_TABS: Array<{ id: DashboardTab; label: string; techOnly?: boolean }> = [
  { id: 'overview', label: 'Обзор' },
  { id: 'positions', label: 'Позиции' },
  { id: 'history', label: 'История' },
  { id: 'events', label: 'События', techOnly: true },
];

function EquityChartSkeleton() {
  return (
    <section
      aria-label="Загрузка графика эквити"
      className="relative overflow-hidden rounded-[24px] bg-[#08080A] p-5 shadow-[inset_0_1px_0_rgba(255,255,255,0.08),inset_0_0_0_1px_rgba(255,255,255,0.05),0_18px_44px_rgba(0,0,0,0.6)]"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-2">
          <div className="h-3 w-28 rounded-full bg-white/[0.06]" />
          <div className="h-7 w-36 rounded-lg bg-white/[0.08]" />
          <div className="h-3 w-44 rounded-full bg-white/[0.05]" />
        </div>
        <div className="h-8 w-44 rounded-full bg-white/[0.05]" />
      </div>
      <div className="mt-4 h-64 w-full rounded-2xl bg-white/[0.03] sm:h-72" />
    </section>
  );
}

export function App() {
  const [activeTab, setActiveTab] = useState<DashboardTab>('overview');
  const [accessOpen, setAccessOpen] = useState(false);
  const data = useDashboardData();

  const canViewTech = Boolean(data.me?.permissions.can_view_tech);
  const canViewAccount = Boolean(data.me?.permissions.can_view_account);
  const canOpenAccess = Boolean(
    data.me?.permissions.can_invite || data.me?.permissions.can_manage_users,
  );

  // Keep account filter clean when switching into signal-only mode live via WebSocket
  useEffect(() => {
    if (!canViewAccount && data.account !== 'all') {
      data.setAccount('all');
    }
  }, [canViewAccount, data.account, data.setAccount]);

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

  const matchingStats =
    !data.stats || !data.stats.account || data.stats.account === data.account ? data.stats : null;

  const metrics = useMemo(
    () => getAccountMetrics(data.account, data.overview, matchingStats),
    [data.account, data.overview, matchingStats],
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
          <p className="text-sm font-semibold tracking-tight text-white">Qweser</p>
          <p className="mt-1 text-xs text-zinc-400">Проверка доступа и загрузка данных...</p>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-black text-zinc-50">
      <div className="app-safe-shell mx-auto max-w-6xl">
        {/* Floating Liquid Glass Pill Header */}
        <header className="relative z-20 flex items-center justify-between gap-2 rounded-full bg-zinc-950/75 px-3 py-2 shadow-[inset_0_1px_0_rgba(255,255,255,0.12),inset_0_0_0_1px_rgba(255,255,255,0.06)] backdrop-blur-md sm:px-4">
          <div className="flex min-w-0 items-center gap-2.5 pl-1">
            <span className={`h-2 w-2 shrink-0 rounded-full ${statusDot}`} aria-hidden="true" />
            <h1 className="truncate text-sm font-bold tracking-tight text-white sm:text-base">
              Qweser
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

        {/* Liquid Glass Stage: QWESER lettering refracting naturally behind account cards */}
        <div className="relative mt-4 pt-9 sm:pt-14">
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-x-0 top-0 flex select-none justify-center overflow-hidden"
          >
            <div className="absolute top-4 h-24 w-64 rounded-full bg-white/[0.10] blur-3xl sm:h-32 sm:w-[420px]" />
            <span className="relative text-[4.4rem] font-extrabold leading-[0.82] tracking-[-0.055em] text-white/92 sm:text-[7.2rem] md:text-[8.8rem]">
              QWESER
            </span>
          </div>

          <div className="relative z-10">
            {canViewAccount ? (
              <AccountCardCarousel
                cards={cards}
                activeAccount={data.account}
                onSelectAccount={data.setAccount}
                renderCard={(card, isActive, onSelect) => (
                  <GlassAccountCard card={card} isActive={isActive} onSelect={onSelect} />
                )}
              />
            ) : (
              <SignalsHeroCard
                metrics={metrics}
                openSignalsCount={
                  data.positions?.count ?? data.overview?.totals.open_positions_count ?? 0
                }
                serviceStatus={status}
              />
            )}
          </div>
        </div>

        {/* Mobile pill navigation bar */}
        <nav
          aria-label="Разделы дашборда (мобильный)"
          className="mt-4 flex items-center gap-0.5 overflow-x-auto rounded-full bg-[#08080A] p-1 shadow-[inset_0_0_0_1px_rgba(255,255,255,0.08)] no-scrollbar sm:gap-1 md:hidden"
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
                className={`inline-flex flex-1 shrink-0 items-center justify-center gap-1 whitespace-nowrap rounded-full px-2 py-2 text-[11px] font-medium transition-colors duration-150 sm:gap-1.5 sm:px-3 sm:text-xs ${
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
            className="mt-4 flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-rose-500/30 bg-rose-950/30 px-4 py-3 text-xs text-rose-300"
          >
            <span className="min-w-0 flex-1 break-words">Ошибка загрузки данных: {data.error}</span>
            <button
              type="button"
              disabled={data.isRefreshing}
              onClick={() => {
                triggerLightHaptic();
                void data.refresh();
              }}
              className="inline-flex shrink-0 items-center gap-1.5 rounded-full bg-rose-500/20 px-3 py-1.5 text-[11px] font-semibold text-rose-100 transition-colors hover:bg-rose-500/30 disabled:opacity-50"
            >
              {data.isRefreshing ? 'Обновление...' : 'Повторить'}
            </button>
          </div>
        )}

        {data.isLoading ? (
          <div className="mt-4 rounded-[24px] bg-[#08080A] p-12 text-center text-sm text-zinc-400 shadow-[inset_0_0_0_1px_rgba(255,255,255,0.06)]">
            Загрузка портфеля Qweser...
          </div>
        ) : (
          <main className="mt-4 space-y-4">
            {activeTab === 'overview' && canViewAccount && (
              <>
                <section
                  aria-label="Ключевые метрики"
                  className="grid grid-cols-2 gap-3 lg:grid-cols-4"
                >
                  <div className="min-w-0 rounded-[22px] bg-[#0A0A0D] p-3.5 shadow-[inset_0_1px_0_rgba(255,255,255,0.07),inset_0_0_0_1px_rgba(255,255,255,0.05)] sm:p-4">
                    <p className="text-xs text-zinc-400">Чистая прибыль</p>
                    <p
                      className={`mt-1.5 truncate text-lg font-bold tracking-tight tabular-nums sm:text-xl ${darkPnlTone(
                        metrics.totalUsd,
                      )}`}
                    >
                      {formatUsd(metrics.totalUsd, true)}
                    </p>
                    <p className="mt-1 font-mono text-[10px] leading-snug tabular-nums text-zinc-500 sm:text-[11px]">
                      {metrics.totalR === null
                        ? '—'
                        : `${metrics.tradesCount > 0 ? formatR(metrics.totalR) : '0.00R'} · ${metrics.tradesCount} сд.`}
                    </p>
                  </div>

                  <div className="min-w-0 rounded-[22px] bg-[#0A0A0D] p-3.5 shadow-[inset_0_1px_0_rgba(255,255,255,0.07),inset_0_0_0_1px_rgba(255,255,255,0.05)] sm:p-4">
                    <p className="text-xs text-zinc-400">Винрейт и PF</p>
                    <p className="mt-1.5 truncate text-lg font-bold tracking-tight tabular-nums text-white sm:text-xl">
                      {metrics.winrateDisplay}
                    </p>
                    <p className="mt-1 font-mono text-[10px] leading-snug tabular-nums text-zinc-500 sm:text-[11px]">
                      {metrics.totalR === null
                        ? 'PF —'
                        : `PF ${metrics.profitFactorDisplay} · ${metrics.wins}W / ${metrics.losses}L`}
                    </p>
                  </div>

                  <div className="min-w-0 rounded-[22px] bg-[#0A0A0D] p-3.5 shadow-[inset_0_1px_0_rgba(255,255,255,0.07),inset_0_0_0_1px_rgba(255,255,255,0.05)] sm:p-4">
                    <p className="text-xs text-zinc-400">Макс. просадка</p>
                    <p className="mt-1.5 truncate text-lg font-bold tracking-tight tabular-nums text-white sm:text-xl">
                      {metrics.maxDrawdownPct !== null
                        ? `${metrics.maxDrawdownPct.toFixed(2)}%`
                        : '—'}
                    </p>
                    <p className="mt-1 font-mono text-[10px] leading-snug tabular-nums text-zinc-500 sm:text-[11px]">
                      {metrics.maxDrawdownUsd !== null || metrics.maxDrawdownR !== null
                        ? `${formatUsd(metrics.maxDrawdownUsd)} · ${
                            metrics.maxDrawdownR !== null
                              ? `${metrics.maxDrawdownR.toFixed(2)}R`
                              : '—'
                          }`
                        : '—'}
                    </p>
                  </div>

                  <div className="min-w-0 rounded-[22px] bg-[#0A0A0D] p-3.5 shadow-[inset_0_1px_0_rgba(255,255,255,0.07),inset_0_0_0_1px_rgba(255,255,255,0.05)] sm:p-4">
                    <p className="text-xs text-zinc-400">Свободная маржа</p>
                    <p className="mt-1.5 truncate text-lg font-bold tracking-tight tabular-nums text-white sm:text-xl">
                      {formatUsd(metrics.marginFree)}
                    </p>
                    <p className="mt-1 font-mono text-[10px] leading-snug tabular-nums text-zinc-500 sm:text-[11px]">
                      Спред {metrics.avgSpreadDisplay} · Ком.{' '}
                      {formatUsd(metrics.totalCommission, true)}
                    </p>
                  </div>
                </section>

                <Suspense fallback={<EquityChartSkeleton />}>
                  <EquityChart
                    account={data.account}
                    days={data.equityDays}
                    onDaysChange={data.setEquityDays}
                    equity={data.equity}
                  />
                </Suspense>

                <OpenPositionsSection
                  positions={data.positions?.positions ?? []}
                  canViewAccount={true}
                />
              </>
            )}

            {activeTab === 'overview' && !canViewAccount && (
              <>
                <section
                  aria-label="Аналитика сигналов"
                  className="grid grid-cols-2 gap-3 lg:grid-cols-4"
                >
                  <div className="min-w-0 rounded-[22px] bg-[#0A0A0D] p-3.5 shadow-[inset_0_1px_0_rgba(255,255,255,0.07),inset_0_0_0_1px_rgba(255,255,255,0.05)] sm:p-4">
                    <p className="text-xs text-zinc-400">Суммарный R</p>
                    <p
                      className={`mt-1.5 truncate text-lg font-bold tracking-tight tabular-nums sm:text-xl ${
                        metrics.tradesCount > 0 ? darkPnlTone(metrics.totalR) : 'text-zinc-300'
                      }`}
                    >
                      {metrics.tradesCount > 0 ? formatR(metrics.totalR) : '—'}
                    </p>
                    <p className="mt-1 font-mono text-[10px] leading-snug tabular-nums text-zinc-500 sm:text-[11px]">
                      {metrics.tradesCount} закрыто
                    </p>
                  </div>

                  <div className="min-w-0 rounded-[22px] bg-[#0A0A0D] p-3.5 shadow-[inset_0_1px_0_rgba(255,255,255,0.07),inset_0_0_0_1px_rgba(255,255,255,0.05)] sm:p-4">
                    <p className="text-xs text-zinc-400">Винрейт и PF</p>
                    <p className="mt-1.5 truncate text-lg font-bold tracking-tight tabular-nums text-white sm:text-xl">
                      {metrics.winrateDisplay}
                    </p>
                    <p className="mt-1 font-mono text-[10px] leading-snug tabular-nums text-zinc-500 sm:text-[11px]">
                      {metrics.tradesCount === 0
                        ? 'PF —'
                        : `PF ${metrics.profitFactorDisplay} · ${metrics.wins}W / ${metrics.losses}L`}
                    </p>
                  </div>

                  <div className="min-w-0 rounded-[22px] bg-[#0A0A0D] p-3.5 shadow-[inset_0_1px_0_rgba(255,255,255,0.07),inset_0_0_0_1px_rgba(255,255,255,0.05)] sm:p-4">
                    <p className="text-xs text-zinc-400">Средний R</p>
                    <p
                      className={`mt-1.5 truncate text-lg font-bold tracking-tight tabular-nums sm:text-xl ${
                        metrics.avgR !== null ? darkPnlTone(metrics.avgR) : 'text-zinc-300'
                      }`}
                    >
                      {metrics.avgR !== null ? formatR(metrics.avgR) : '—'}
                    </p>
                    <p className="mt-1 font-mono text-[10px] leading-snug tabular-nums text-zinc-500 sm:text-[11px]">
                      Просадка:{' '}
                      {metrics.maxDrawdownR !== null && metrics.tradesCount > 0
                        ? `${metrics.maxDrawdownR.toFixed(2)}R`
                        : '—'}
                    </p>
                  </div>

                  <div className="min-w-0 rounded-[22px] bg-[#0A0A0D] p-3.5 shadow-[inset_0_1px_0_rgba(255,255,255,0.07),inset_0_0_0_1px_rgba(255,255,255,0.05)] sm:p-4">
                    <p className="text-xs text-zinc-400">Направления (R)</p>
                    {metrics.byDirection && (metrics.byDirection.LONG || metrics.byDirection.SHORT) ? (
                      <div className="mt-1.5 space-y-1 font-mono text-[11px] tabular-nums">
                        {metrics.byDirection.LONG && (
                          <p className="flex items-center justify-between gap-2">
                            <span className="text-emerald-400">LONG</span>
                            <span className={darkPnlTone(metrics.byDirection.LONG.total_r)}>
                              {formatR(metrics.byDirection.LONG.total_r)}
                            </span>
                          </p>
                        )}
                        {metrics.byDirection.SHORT && (
                          <p className="flex items-center justify-between gap-2">
                            <span className="text-rose-400">SHORT</span>
                            <span className={darkPnlTone(metrics.byDirection.SHORT.total_r)}>
                              {formatR(metrics.byDirection.SHORT.total_r)}
                            </span>
                          </p>
                        )}
                      </div>
                    ) : (
                      <p className="mt-1.5 text-lg font-bold tracking-tight tabular-nums text-zinc-300 sm:text-xl">
                        —
                      </p>
                    )}
                  </div>
                </section>

                <OpenPositionsSection
                  positions={data.positions?.positions ?? []}
                  canViewAccount={false}
                />
              </>
            )}

            {activeTab === 'positions' && (
              <OpenPositionsSection
                positions={data.positions?.positions ?? []}
                canViewAccount={canViewAccount}
              />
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
                canViewAccount={canViewAccount}
              />
            )}

            {activeTab === 'events' && canViewTech && (
              <EventsFeedSection
                events={data.events?.events ?? []}
                canViewTech={canViewTech}
              />
            )}
          </main>
        )}
      </div>

      {canOpenAccess && data.me && accessOpen && (
        <Suspense fallback={null}>
          <AccessDrawerModal
            open={accessOpen}
            me={data.me}
            onClose={() => setAccessOpen(false)}
          />
        </Suspense>
      )}
    </div>
  );
}
