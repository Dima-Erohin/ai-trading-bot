import { Lock, RefreshCw } from 'lucide-react';

interface AccessDeniedViewProps {
  status: number | null;
  detail: string | null;
  isRefreshing: boolean;
  onRetry: () => void;
}

function resolveCopy(status: number | null, detail: string | null): {
  title: string;
  description: string;
} {
  const lower = (detail ?? '').toLowerCase();

  if (lower.includes('revoked')) {
    return {
      title: 'Доступ закрыт',
      description:
        'Ваш доступ к дашборду Qweser был отозван администратором. Для входа потребуется новая ссылка-приглашение.',
    };
  }

  if (status === 403 || lower.includes('not authorized')) {
    return {
      title: 'Доступ только по приглашению',
      description:
        'Для просмотра дашборда Qweser необходимо активировать одноразовую ссылку-приглашение в Telegram-боте.',
    };
  }

  if (lower.includes('expired')) {
    return {
      title: 'Сессия истекла',
      description:
        'Срок действия авторизации Telegram истёк. Закройте окно и откройте дашборд заново из бота.',
    };
  }

  return {
    title: 'Доступ только по приглашению',
    description:
      'Этот дашборд доступен только приглашённым пользователям через Telegram Mini App.',
  };
}

export function AccessDeniedView({
  status,
  detail,
  isRefreshing,
  onRetry,
}: AccessDeniedViewProps) {
  const { title, description } = resolveCopy(status, detail);

  return (
    <div className="flex min-h-screen items-center justify-center bg-black px-4 py-10 text-zinc-50">
      <main className="relative w-full max-w-md pt-10 sm:pt-12">
        {/* Signature V2 QWESER backdrop refracting softly through the top of the Liquid Glass card */}
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-x-0 top-0 flex select-none justify-center overflow-hidden"
        >
          <div className="absolute top-3 h-24 w-60 rounded-full bg-white/[0.10] blur-3xl" />
          <span className="relative text-[4.2rem] font-extrabold leading-[0.82] tracking-[-0.055em] text-white/92 sm:text-[5.2rem]">
            QWESER
          </span>
        </div>

        {/* Liquid Glass Gate Card */}
        <section
          aria-label="Доступ ограничен"
          className="kronos-liquid-card-active relative z-10 overflow-hidden rounded-[26px] p-6 text-center sm:p-8"
        >
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-x-0 top-0 h-28 bg-gradient-to-b from-white/[0.08] via-white/[0.02] to-transparent"
          />

          <div className="relative z-10 flex flex-col items-center">
            <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-white/[0.07] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.18),inset_0_0_0_1px_rgba(255,255,255,0.08)]">
              <Lock className="h-5 w-5" aria-hidden="true" />
            </div>

            <h1 className="mt-5 text-xl font-bold tracking-tight text-white sm:text-2xl">
              {title}
            </h1>

            <p className="mt-2.5 max-w-[34ch] text-sm leading-relaxed text-zinc-400">
              {description}
            </p>

            <button
              type="button"
              onClick={onRetry}
              disabled={isRefreshing}
              className="mt-6 inline-flex items-center justify-center gap-2 rounded-full bg-white px-5 py-2.5 text-xs font-semibold text-black transition-opacity duration-150 hover:opacity-90 disabled:opacity-50"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${isRefreshing ? 'animate-spin' : ''}`}
                aria-hidden="true"
              />
              <span>Проверить доступ</span>
            </button>

            <div className="mt-6 w-full border-t border-white/[0.07] pt-3.5 font-mono text-[11px] tabular-nums text-zinc-500">
              {status ? `HTTP ${status}` : 'AUTH'}
              {detail ? ` · ${detail}` : ''}
            </div>
          </div>

          <span
            aria-hidden="true"
            className="pointer-events-none absolute inset-x-12 bottom-0 h-[1.5px] bg-gradient-to-r from-transparent via-white/35 to-transparent"
          />
        </section>
      </main>
    </div>
  );
}
