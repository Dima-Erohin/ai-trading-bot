import { useCallback, useEffect, useId, useRef, useState } from 'react';
import {
  Check,
  Copy,
  Link2,
  Send,
  Shield,
  ShieldOff,
  Trash2,
  UserPlus,
  Users,
  X,
} from 'lucide-react';
import {
  createAccessInvite,
  fetchAccessSummary,
  prepareInviteShare,
  removeAccessUser,
  revokeAccessInvite,
  updateAccessUserFlag,
  updateAccessUserRole,
} from '../lib/api';
import {
  openTelegramShareLink,
  sharePreparedMessage,
  supportsNativeShareMessage,
  triggerLightHaptic,
} from '../lib/telegram';
import type {
  AccessInviteRecord,
  AccessUserRecord,
  GranularFlag,
  MeResponse,
  UserRole,
} from '../types/api';

interface AccessDrawerModalProps {
  open: boolean;
  me: MeResponse;
  onClose: () => void;
}

const FLAG_CONTROLS: Array<{ key: GranularFlag; label: string; hint: string }> = [
  { key: 'can_invite', label: 'Приглашать друзей', hint: 'Создание одноразовых ссылок' },
  { key: 'can_pause', label: 'Пауза бота', hint: 'Команды /pause и /resume' },
  { key: 'can_close_all', label: 'Закрытие позиций', hint: 'Экстренный /close_all' },
  { key: 'can_view_tech', label: 'Тех. данные и события', hint: 'События, /health и мосты' },
];

function formatRemainingTime(expiresAtIso: string, nowMs: number): string {
  const expMs = Date.parse(expiresAtIso);
  if (!Number.isFinite(expMs)) return '24ч';
  const diffSec = Math.max(0, Math.floor((expMs - nowMs) / 1000));
  if (diffSec <= 0) return 'истёк';
  const h = Math.floor(diffSec / 3600);
  const m = Math.floor((diffSec % 3600) / 60);
  if (h > 0) return `${h}ч ${m}м`;
  return `${Math.max(1, m)}м`;
}

function getRoleMeta(role: UserRole): { label: string; className: string } {
  if (role === 'super_admin') {
    return {
      label: 'SUPER ADMIN',
      className: 'bg-white text-black font-semibold',
    };
  }
  if (role === 'admin') {
    return {
      label: 'ADMIN',
      className: 'bg-emerald-500/18 text-emerald-300 shadow-[inset_0_0_0_1px_rgba(52,211,153,0.3)]',
    };
  }
  return {
    label: 'USER',
    className: 'bg-white/[0.08] text-zinc-300 shadow-[inset_0_0_0_1px_rgba(255,255,255,0.1)]',
  };
}

function getUserDisplayName(user: AccessUserRecord): string {
  if (user.first_name?.trim()) return user.first_name.trim();
  if (user.username?.trim()) return `@${user.username.trim().replace(/^@/, '')}`;
  return `ID ${user.user_id}`;
}

async function copyTextToClipboard(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Fallback below
  }
  try {
    const textarea = document.createElement('textarea');
    textarea.value = text;
    textarea.setAttribute('readonly', '');
    textarea.style.position = 'fixed';
    textarea.style.opacity = '0';
    document.body.appendChild(textarea);
    textarea.select();
    const ok = document.execCommand('copy');
    document.body.removeChild(textarea);
    return ok;
  } catch {
    return false;
  }
}

export function AccessDrawerModal({ open, me, onClose }: AccessDrawerModalProps) {
  const titleId = useId();
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const pressedOutsideRef = useRef(false);

  const [invites, setInvites] = useState<AccessInviteRecord[]>([]);
  const [users, setUsers] = useState<AccessUserRecord[]>([]);
  const [latestInvite, setLatestInvite] = useState<AccessInviteRecord | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [isCreatingInvite, setIsCreatingInvite] = useState(false);
  const [busyKey, setBusyKey] = useState<string | null>(null);
  const [copiedToken, setCopiedToken] = useState<string | null>(null);
  const [confirmRemoveId, setConfirmRemoveId] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [nowMs, setNowMs] = useState(() => Date.now());

  const loadSummary = useCallback(async () => {
    setIsLoading(true);
    setError(null);
    try {
      const res = await fetchAccessSummary();
      setInvites(res.invites);
      setUsers(res.users);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Не удалось загрузить настройки доступа');
    } finally {
      setIsLoading(false);
    }
  }, []);

  // Sync native <dialog> showModal() / close() lifecycle
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open) {
      if (!dialog.open) {
        dialog.showModal();
      }
      setConfirmRemoveId(null);
      setLatestInvite(null);
      void loadSummary();
    } else if (dialog.open) {
      dialog.close();
    }
  }, [open, loadSummary]);

  // Live countdown tick while modal is open
  useEffect(() => {
    if (!open) return;
    setNowMs(Date.now());
    const timer = window.setInterval(() => setNowMs(Date.now()), 30_000);
    return () => window.clearInterval(timer);
  }, [open]);

  // Native close event + Safari light-dismiss fallback when `closedBy` is unsupported
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    const handleNativeClose = () => {
      dialog.returnValue = '';
      onClose();
    };
    dialog.addEventListener('close', handleNativeClose);

    if ('closedBy' in HTMLDialogElement.prototype) {
      return () => {
        dialog.removeEventListener('close', handleNativeClose);
      };
    }

    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    const onPointerDown = (e: PointerEvent) => {
      pressedOutsideRef.current = isOutside(e);
    };
    const onPointerUp = (e: PointerEvent) => {
      if (pressedOutsideRef.current && isOutside(e)) {
        dialog.close();
      }
      pressedOutsideRef.current = false;
    };

    dialog.addEventListener('pointerdown', onPointerDown);
    dialog.addEventListener('pointerup', onPointerUp);
    return () => {
      dialog.removeEventListener('close', handleNativeClose);
      dialog.removeEventListener('pointerdown', onPointerDown);
      dialog.removeEventListener('pointerup', onPointerUp);
    };
  }, [onClose]);

  const handleCreateInvite = async () => {
    triggerLightHaptic();
    setIsCreatingInvite(true);
    setError(null);
    try {
      const created = await createAccessInvite();
      setLatestInvite(created);
      setInvites((prev) => [created, ...prev.filter((i) => i.token !== created.token)]);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Не удалось создать приглашение');
    } finally {
      setIsCreatingInvite(false);
    }
  };

  const handleCopyInvite = async (invite: AccessInviteRecord) => {
    triggerLightHaptic();
    const ok = await copyTextToClipboard(invite.url);
    if (ok) {
      setCopiedToken(invite.token);
      window.setTimeout(() => {
        setCopiedToken((cur) => (cur === invite.token ? null : cur));
      }, 2000);
    }
  };

  const handleShareInvite = async (invite: AccessInviteRecord) => {
    triggerLightHaptic();
    if (!supportsNativeShareMessage()) {
      openTelegramShareLink(invite.url, invite.share_text);
      return;
    }

    const shareKey = `share:${invite.token}`;
    setBusyKey(shareKey);
    setError(null);
    try {
      const { prepared_message_id } = await prepareInviteShare(invite.token);
      const opened = sharePreparedMessage(prepared_message_id);
      if (!opened) {
        setError('Не удалось открыть окно отправки Telegram. Скопируйте ссылку кнопкой рядом.');
      }
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Не удалось подготовить отправку в Telegram. Скопируйте ссылку кнопкой рядом.',
      );
    } finally {
      setBusyKey((cur) => (cur === shareKey ? null : cur));
    }
  };

  const handleRevokeInvite = async (token: string) => {
    triggerLightHaptic();
    setBusyKey(`inv:${token}`);
    setError(null);
    try {
      await revokeAccessInvite(token);
      setInvites((prev) => prev.filter((i) => i.token !== token));
      setLatestInvite((cur) => (cur?.token === token ? null : cur));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Не удалось отозвать приглашение');
    } finally {
      setBusyKey(null);
    }
  };

  const handleToggleFlag = async (targetUser: AccessUserRecord, flag: GranularFlag, enabled: boolean) => {
    triggerLightHaptic();
    const key = `flag:${targetUser.user_id}:${flag}`;
    setBusyKey(key);
    setError(null);
    try {
      const { user: updated } = await updateAccessUserFlag(targetUser.user_id, flag, enabled);
      setUsers((prev) => prev.map((u) => (u.user_id === updated.user_id ? updated : u)));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Не удалось обновить право');
    } finally {
      setBusyKey(null);
    }
  };

  const handleChangeRole = async (targetUser: AccessUserRecord, nextRole: 'admin' | 'viewer') => {
    triggerLightHaptic();
    setBusyKey(`role:${targetUser.user_id}`);
    setError(null);
    try {
      const { user: updated } = await updateAccessUserRole(targetUser.user_id, nextRole);
      setUsers((prev) => prev.map((u) => (u.user_id === updated.user_id ? updated : u)));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Не удалось изменить роль');
    } finally {
      setBusyKey(null);
    }
  };

  const handleConfirmRemove = async (targetUserId: number) => {
    triggerLightHaptic();
    setBusyKey(`del:${targetUserId}`);
    setError(null);
    try {
      await removeAccessUser(targetUserId);
      setUsers((prev) => prev.filter((u) => u.user_id !== targetUserId));
      setConfirmRemoveId(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Не удалось удалить пользователя');
    } finally {
      setBusyKey(null);
    }
  };

  const canInvite = me.permissions.can_invite;
  const canManageUsers = me.permissions.can_manage_users;
  const canManageAdmins = me.permissions.can_manage_admins;

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby={titleId}
      {...({ closedby: 'any' } as Record<string, string>)}
      className="kronos-access-dialog m-auto w-[calc(100%-1rem)] max-w-xl overflow-visible bg-transparent p-0 text-zinc-50"
    >
      <div className="kronos-liquid-card-active relative flex max-h-[86dvh] flex-col overflow-hidden rounded-[26px]">
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-x-0 top-0 h-24 bg-gradient-to-b from-white/[0.08] via-white/[0.02] to-transparent"
        />

        {/* Header */}
        <div className="relative z-10 flex items-center justify-between gap-3 border-b border-white/[0.08] px-5 py-4">
          <div className="flex min-w-0 items-center gap-2.5">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-2xl bg-white/[0.08] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.18)]">
              <Users className="h-4 w-4" aria-hidden="true" />
            </div>
            <div className="min-w-0">
              <h1 id={titleId} className="truncate text-base font-bold tracking-tight text-white">
                Управление доступом
              </h1>
              <p className="text-[11px] text-zinc-400">
                Приглашения и права пользователей Kronos
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={() => dialogRef.current?.close()}
            aria-label="Закрыть панель доступа"
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-white/[0.07] text-zinc-300 transition-colors hover:bg-white/[0.14] hover:text-white"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        {/* Scrollable Content */}
        <div className="relative z-10 flex-1 space-y-5 overflow-y-auto px-5 py-4">
          {error && (
            <div
              role="alert"
              className="rounded-2xl border border-rose-500/35 bg-rose-950/35 px-3.5 py-2.5 text-xs text-rose-200"
            >
              {error}
            </div>
          )}

          {/* Invite Section */}
          {canInvite && (
            <section aria-label="Приглашения" className="space-y-3">
              <div className="flex items-center justify-between gap-2">
                <div>
                  <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                    Пригласить друга
                  </h2>
                  <p className="mt-0.5 text-[11px] text-zinc-500">
                    Одноразовая ссылка действует 24 часа · роль USER без тех. данных
                  </p>
                </div>

                <button
                  type="button"
                  onClick={() => void handleCreateInvite()}
                  disabled={isCreatingInvite}
                  className="inline-flex shrink-0 items-center gap-1.5 rounded-full bg-white px-4 py-2 text-xs font-semibold text-black transition-opacity hover:opacity-90 disabled:opacity-50"
                >
                  <UserPlus className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>{isCreatingInvite ? 'Создаём...' : 'Пригласить друга'}</span>
                </button>
              </div>

              {latestInvite && (
                <div className="rounded-2xl bg-white/[0.05] p-3.5 shadow-[inset_0_1px_0_rgba(255,255,255,0.14),inset_0_0_0_1px_rgba(255,255,255,0.08)]">
                  <div className="flex items-center justify-between gap-2 text-[11px]">
                    <span className="inline-flex items-center gap-1.5 font-medium text-emerald-300">
                      <Link2 className="h-3.5 w-3.5" aria-hidden="true" />
                      Ссылка готова
                    </span>
                    <span className="font-mono tabular-nums text-zinc-400">
                      Осталось: {formatRemainingTime(latestInvite.expires_at, nowMs)}
                    </span>
                  </div>

                  <p className="mt-2 break-all rounded-xl bg-black/50 px-3 py-2 font-mono text-[11px] text-zinc-200">
                    {latestInvite.url}
                  </p>

                  <div className="mt-3 flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      disabled={busyKey === `share:${latestInvite.token}`}
                      onClick={() => void handleShareInvite(latestInvite)}
                      className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-full bg-white px-3.5 py-2 text-xs font-semibold text-black transition-opacity hover:opacity-90 disabled:opacity-50"
                    >
                      <Send className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>
                        {busyKey === `share:${latestInvite.token}`
                          ? 'Подготовка...'
                          : 'Отправить в Telegram'}
                      </span>
                    </button>

                    <button
                      type="button"
                      onClick={() => void handleCopyInvite(latestInvite)}
                      className="inline-flex items-center justify-center gap-1.5 rounded-full bg-white/[0.09] px-3.5 py-2 text-xs font-medium text-white shadow-[inset_0_0_0_1px_rgba(255,255,255,0.14)] transition-colors hover:bg-white/[0.15]"
                    >
                      {copiedToken === latestInvite.token ? (
                        <>
                          <Check className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
                          <span>Скопировано</span>
                        </>
                      ) : (
                        <>
                          <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>Скопировать</span>
                        </>
                      )}
                    </button>
                  </div>
                </div>
              )}

              {invites.length > 0 && (
                <div className="space-y-2">
                  <p className="text-[11px] font-medium text-zinc-500">
                    Активные приглашения ({invites.length})
                  </p>
                  <ul className="space-y-2">
                    {invites.map((inv) => {
                      const isRevoking = busyKey === `inv:${inv.token}`;
                      return (
                        <li
                          key={inv.token}
                          className="flex flex-wrap items-center justify-between gap-2 rounded-2xl bg-black/45 px-3.5 py-2.5 shadow-[inset_0_0_0_1px_rgba(255,255,255,0.06)]"
                        >
                          <div className="min-w-0 flex-1">
                            <p className="truncate font-mono text-[11px] text-zinc-300">
                              {inv.url}
                            </p>
                            <p className="mt-0.5 text-[10px] text-zinc-500">
                              Истекает через {formatRemainingTime(inv.expires_at, nowMs)}
                            </p>
                          </div>

                          <div className="flex items-center gap-1.5">
                            <button
                              type="button"
                              onClick={() => void handleCopyInvite(inv)}
                              aria-label="Скопировать ссылку"
                              className="flex h-7 w-7 items-center justify-center rounded-full bg-white/[0.07] text-zinc-300 hover:bg-white/[0.14] hover:text-white"
                            >
                              {copiedToken === inv.token ? (
                                <Check className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
                              ) : (
                                <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                              )}
                            </button>
                            <button
                              type="button"
                              disabled={busyKey === `share:${inv.token}`}
                              onClick={() => void handleShareInvite(inv)}
                              aria-label="Отправить в Telegram"
                              className="flex h-7 w-7 items-center justify-center rounded-full bg-white/[0.07] text-zinc-300 hover:bg-white/[0.14] hover:text-white disabled:opacity-40"
                            >
                              <Send className="h-3.5 w-3.5" aria-hidden="true" />
                            </button>
                            <button
                              type="button"
                              disabled={isRevoking}
                              onClick={() => void handleRevokeInvite(inv.token)}
                              className="rounded-full bg-rose-500/15 px-2.5 py-1 text-[11px] font-medium text-rose-300 transition-colors hover:bg-rose-500/25 disabled:opacity-40"
                            >
                              Отозвать
                            </button>
                          </div>
                        </li>
                      );
                    })}
                  </ul>
                </div>
              )}
            </section>
          )}

          {/* Users Management Section (admin & super_admin only) */}
          {canManageUsers && (
            <section aria-label="Пользователи" className="space-y-3 border-t border-white/[0.08] pt-4">
              <div className="flex items-center justify-between">
                <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                  Пользователи ({users.length})
                </h2>
                {isLoading && <span className="text-[11px] text-zinc-500">Обновление...</span>}
              </div>

              {users.length === 0 && !isLoading ? (
                <p className="rounded-2xl border border-dashed border-white/10 py-6 text-center text-xs text-zinc-500">
                  Пользователи не найдены
                </p>
              ) : (
                <div className="space-y-3">
                  {users.map((u) => {
                    const roleMeta = getRoleMeta(u.role);
                    const isSelf = u.user_id === me.user_id;
                    const isSuperAdmin = u.role === 'super_admin';
                    const isAdmin = u.role === 'admin';
                    const isViewer = u.role === 'viewer';

                    const canEditFlags = isViewer && !isSuperAdmin;
                    const canToggleRole = canManageAdmins && !isSuperAdmin && !isSelf;
                    const canDelete =
                      !isSuperAdmin &&
                      !isSelf &&
                      (me.role === 'super_admin' || (me.role === 'admin' && isViewer));

                    const isConfirmingDelete = confirmRemoveId === u.user_id;

                    return (
                      <article
                        key={u.user_id}
                        className="rounded-2xl bg-black/50 p-4 shadow-[inset_0_1px_0_rgba(255,255,255,0.08),inset_0_0_0_1px_rgba(255,255,255,0.06)]"
                      >
                        <div className="flex flex-wrap items-start justify-between gap-2">
                          <div className="min-w-0">
                            <div className="flex flex-wrap items-center gap-2">
                              <span className="truncate text-sm font-semibold text-white">
                                {getUserDisplayName(u)}
                              </span>
                              <span
                                className={`inline-flex items-center rounded-full px-2 py-0.5 font-mono text-[10px] tracking-wide ${roleMeta.className}`}
                              >
                                {roleMeta.label}
                              </span>
                              {isSelf && (
                                <span className="text-[10px] text-zinc-500">(вы)</span>
                              )}
                            </div>
                            <p className="mt-0.5 font-mono text-[11px] text-zinc-500">
                              {u.username ? `@${u.username.replace(/^@/, '')} · ` : ''}
                              ID {u.user_id}
                            </p>
                          </div>

                          <div className="flex items-center gap-1.5">
                            {canToggleRole && (
                              <button
                                type="button"
                                disabled={busyKey === `role:${u.user_id}`}
                                onClick={() =>
                                  void handleChangeRole(u, isAdmin ? 'viewer' : 'admin')
                                }
                                className="inline-flex items-center gap-1 rounded-full bg-white/[0.08] px-3 py-1.5 text-[11px] font-medium text-zinc-200 shadow-[inset_0_0_0_1px_rgba(255,255,255,0.1)] transition-colors hover:bg-white/[0.15] disabled:opacity-45"
                              >
                                {isAdmin ? (
                                  <>
                                    <ShieldOff className="h-3 w-3" aria-hidden="true" />
                                    <span>Снять админа</span>
                                  </>
                                ) : (
                                  <>
                                    <Shield className="h-3 w-3" aria-hidden="true" />
                                    <span>Назначить админом</span>
                                  </>
                                )}
                              </button>
                            )}

                            {canDelete && !isConfirmingDelete && (
                              <button
                                type="button"
                                onClick={() => setConfirmRemoveId(u.user_id)}
                                aria-label={`Удалить доступ для ${getUserDisplayName(u)}`}
                                className="flex h-7 w-7 items-center justify-center rounded-full bg-rose-500/12 text-rose-300 transition-colors hover:bg-rose-500/25"
                              >
                                <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                              </button>
                            )}
                          </div>
                        </div>

                        {canDelete && isConfirmingDelete && (
                          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-rose-500/30 bg-rose-950/30 px-3 py-2">
                            <span className="text-xs text-rose-200">
                              Закрыть доступ пользователю?
                            </span>
                            <div className="flex items-center gap-2">
                              <button
                                type="button"
                                disabled={busyKey === `del:${u.user_id}`}
                                onClick={() => void handleConfirmRemove(u.user_id)}
                                className="rounded-full bg-rose-500 px-3 py-1 text-[11px] font-semibold text-white transition-opacity hover:opacity-90 disabled:opacity-50"
                              >
                                Удалить
                              </button>
                              <button
                                type="button"
                                onClick={() => setConfirmRemoveId(null)}
                                className="rounded-full bg-white/[0.1] px-3 py-1 text-[11px] font-medium text-zinc-200 hover:bg-white/[0.16]"
                              >
                                Отмена
                              </button>
                            </div>
                          </div>
                        )}

                        {canEditFlags && (
                          <div className="mt-3 grid grid-cols-1 gap-2 border-t border-white/[0.06] pt-3 sm:grid-cols-2">
                            {FLAG_CONTROLS.map((ctrl) => {
                              const checked = Boolean(u[ctrl.key]);
                              const disabled = busyKey === `flag:${u.user_id}:${ctrl.key}`;
                              const inputId = `flag-${u.user_id}-${ctrl.key}`;
                              return (
                                <label
                                  key={ctrl.key}
                                  htmlFor={inputId}
                                  className="flex cursor-pointer items-center justify-between gap-2.5 rounded-xl bg-white/[0.03] px-3 py-2 transition-colors hover:bg-white/[0.06]"
                                >
                                  <span className="min-w-0">
                                    <span className="block text-xs font-medium text-zinc-200">
                                      {ctrl.label}
                                    </span>
                                    <span className="block text-[10px] text-zinc-500">
                                      {ctrl.hint}
                                    </span>
                                  </span>
                                  <input
                                    id={inputId}
                                    type="checkbox"
                                    {...({ switch: '' } as Record<string, string>)}
                                    checked={checked}
                                    disabled={disabled}
                                    onChange={(e) =>
                                      void handleToggleFlag(u, ctrl.key, e.target.checked)
                                    }
                                    className="kronos-glass-switch shrink-0"
                                  />
                                </label>
                              );
                            })}
                          </div>
                        )}
                      </article>
                    );
                  })}
                </div>
              )}
            </section>
          )}
        </div>
      </div>
    </dialog>
  );
}
