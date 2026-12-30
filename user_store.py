"""
Multi-user RBAC & invite-link store for Kronos Trading Bot and Dashboard.

Shared SQLite database (`reports/users.db`) used by both `autonomous-trader`
and `dashboard` containers (both running as UID 1000 `appuser`):
- WAL journal mode + `busy_timeout = 5000` for safe concurrent multi-process access
- Atomic `BEGIN IMMEDIATE` write transactions
- Strict server-side enforcement of role hierarchy (`super_admin` > `admin` > `viewer`)
- Immutable `super_admin` protection for `TELEGRAM_CHAT_ID`
"""

from __future__ import annotations

import json
import math
import os
import secrets
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

ROLE_SUPER_ADMIN = "super_admin"
ROLE_ADMIN = "admin"
ROLE_VIEWER = "viewer"
VALID_ROLES = (ROLE_SUPER_ADMIN, ROLE_ADMIN, ROLE_VIEWER)

GRANULAR_FLAGS = (
    "can_invite",
    "can_pause",
    "can_close_all",
    "can_view_tech",
    "can_view_account",
)

DEFAULT_INVITE_TTL_HOURS = 24.0
DEFAULT_REQUEST_COOLDOWN_SEC = 60.0
DEFAULT_REQUEST_BLOCK_HOURS = 24.0
DEFAULT_PENDING_REQUEST_TTL_HOURS = 24.0
MAX_ACTIVE_INVITES_PER_VIEWER = 5

REQUEST_STATUS_PENDING = "pending"
REQUEST_STATUS_APPROVED = "approved"
REQUEST_STATUS_REJECTED = "rejected"
REQUEST_STATUS_BLOCKED = "blocked"

DEFAULT_BOT_COMMANDS: tuple = (
    {"command": "start", "description": "Начать работу или активировать приглашение"},
    {"command": "help", "description": "Справка по доступным командам"},
)


def build_telegram_commands_for_user(user: Optional[Dict[str, Any]]) -> List[Dict[str, str]]:
    """
    Build the exact Telegram Bot API `setMyCommands` list for a registered user
    according to their effective permissions (`BotCommandScopeChat`).
    """
    if not user:
        return [dict(c) for c in DEFAULT_BOT_COMMANDS]

    perms = user.get("permissions") if isinstance(user.get("permissions"), dict) else get_effective_permissions(user)
    can_view_tech = bool(perms.get("can_view_tech"))
    can_view_account = bool(perms.get("can_view_account"))

    cmds: List[Dict[str, str]] = [
        {"command": "start", "description": "Приветствие и открытие дашборда"},
        {
            "command": "status",
            "description": (
                "Состояние счетов, мостов и последнего скана"
                if can_view_tech
                else (
                    "Балансы, эквити, плавающий PnL и статус торговли"
                    if can_view_account
                    else "Статус бота и активные сигналы"
                )
            ),
        },
        {
            "command": "positions",
            "description": (
                "Открытые сделки и плавающий PnL"
                if can_view_account
                else "Активные сигналы (вход, SL, TP, результат в R)"
            ),
        },
        {"command": "history", "description": "Последние закрытые сделки (/history N)"},
        {
            "command": "stats",
            "description": (
                "Сводная статистика по счетам"
                if can_view_account
                else "Сводная статистика сигналов"
            ),
        },
    ]

    if can_view_tech:
        cmds.append({"command": "health", "description": "Подробная диагностика сервисов и мостов"})
    if perms.get("can_pause"):
        cmds.append({"command": "pause", "description": "Поставить открытие новых сделок на паузу"})
        cmds.append({"command": "resume", "description": "Возобновить торговлю после паузы"})
    if perms.get("can_close_all"):
        cmds.append({"command": "close_all", "description": "Экстренно закрыть все открытые позиции"})
    if perms.get("can_invite"):
        cmds.append({"command": "invite", "description": "Создать одноразовую ссылку-приглашение"})
    if perms.get("can_manage_users"):
        cmds.append({"command": "users", "description": "Список пользователей и их прав"})
        cmds.append({"command": "flag", "description": "Изменить флаг прав (/flag ID FLAG on|off)"})
        cmds.append({"command": "kick", "description": "Удалить доступ пользователя (/kick ID)"})
    if perms.get("can_manage_admins"):
        cmds.append({"command": "promote", "description": "Назначить администратора (/promote ID)"})
        cmds.append({"command": "demote", "description": "Снять права администратора (/demote ID)"})

    cmds.append({"command": "help", "description": "Справка по командам бота"})
    return cmds


class AccessError(Exception):
    """Base error for user access and RBAC operations."""


class PermissionDeniedError(AccessError):
    """Raised when an actor lacks permission for an RBAC mutation."""


class NotFoundError(AccessError):
    """Raised when a target user or invite does not exist."""


class InviteError(AccessError):
    """Raised when an invite operation is invalid (expired, revoked, already used)."""


class InviteLimitError(InviteError, ValueError):
    """Raised when a non-admin user reaches the active invite cap."""


def _utc_now(now_utc: Optional[datetime] = None) -> datetime:
    if now_utc is None:
        return datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        return now_utc.replace(tzinfo=timezone.utc)
    return now_utc.astimezone(timezone.utc)


def _iso_utc(dt: datetime) -> str:
    return _utc_now(dt).isoformat()


def _parse_iso_utc(raw: Any) -> Optional[datetime]:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return _utc_now(dt)


def parse_telegram_id(raw: Any) -> Optional[int]:
    """Parse a Telegram user/chat ID to int, returning None if empty or invalid."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    text = str(raw).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def resolve_users_db_path(
    db_path: Optional[Union[str, Path]] = None,
    reports_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve `reports/users.db` path from explicit override, USERS_DB_PATH, or REPORTS_DIR."""
    if db_path is not None and str(db_path).strip():
        return Path(db_path)
    env_db = os.getenv("USERS_DB_PATH", "").strip()
    if env_db:
        return Path(env_db)
    if reports_dir is not None and str(reports_dir).strip():
        return Path(reports_dir) / "users.db"
    env_reports = os.getenv("REPORTS_DIR", "").strip()
    if env_reports:
        return Path(env_reports) / "users.db"
    return Path(__file__).resolve().parent / "reports" / "users.db"


def get_effective_permissions(user: Optional[Dict[str, Any]]) -> Dict[str, bool]:
    """
    Compute effective permissions for a user record according to strict RBAC rules:
    - super_admin: all flags True + can_manage_users=True + can_manage_admins=True
    - admin: all operational/tech flags True + can_manage_users=True, can_manage_admins=False
    - viewer: only explicitly granted DB flags (0/1), can_manage_users=False, can_manage_admins=False
    """
    if not user:
        return {
            "can_invite": False,
            "can_pause": False,
            "can_close_all": False,
            "can_view_tech": False,
            "can_view_account": False,
            "can_manage_users": False,
            "can_manage_admins": False,
        }

    role = str(user.get("role") or ROLE_VIEWER).strip().lower()
    if role == ROLE_SUPER_ADMIN:
        return {
            "can_invite": True,
            "can_pause": True,
            "can_close_all": True,
            "can_view_tech": True,
            "can_view_account": True,
            "can_manage_users": True,
            "can_manage_admins": True,
        }
    if role == ROLE_ADMIN:
        return {
            "can_invite": True,
            "can_pause": True,
            "can_close_all": True,
            "can_view_tech": True,
            "can_view_account": True,
            "can_manage_users": True,
            "can_manage_admins": False,
        }
    return {
        "can_invite": bool(user.get("can_invite", 0)),
        "can_pause": bool(user.get("can_pause", 0)),
        "can_close_all": bool(user.get("can_close_all", 0)),
        "can_view_tech": bool(user.get("can_view_tech", 0)),
        "can_view_account": bool(user.get("can_view_account", 0)),
        "can_manage_users": False,
        "can_manage_admins": False,
    }


def _row_to_user_dict(row: sqlite3.Row) -> Dict[str, Any]:
    keys = row.keys()
    can_view_account = bool(row["can_view_account"]) if "can_view_account" in keys else False
    d: Dict[str, Any] = {
        "user_id": int(row["user_id"]),
        "username": row["username"],
        "first_name": row["first_name"],
        "role": str(row["role"]),
        "can_invite": bool(row["can_invite"]),
        "can_pause": bool(row["can_pause"]),
        "can_close_all": bool(row["can_close_all"]),
        "can_view_tech": bool(row["can_view_tech"]),
        "can_view_account": can_view_account,
        "invited_by": int(row["invited_by"]) if row["invited_by"] is not None else None,
        "created_at": str(row["created_at"]),
        "last_seen_at": row["last_seen_at"],
    }
    d["permissions"] = get_effective_permissions(d)
    return d


def _row_to_invite_dict(row: sqlite3.Row) -> Dict[str, Any]:
    keys = row.keys()
    d: Dict[str, Any] = {
        "token": str(row["token"]),
        "created_by": int(row["created_by"]),
        "created_at": str(row["created_at"]),
        "expires_at": str(row["expires_at"]),
        "used_by": int(row["used_by"]) if row["used_by"] is not None else None,
        "used_at": row["used_at"],
        "revoked": bool(row["revoked"]),
    }
    if "creator_username" in keys:
        d["creator_username"] = row["creator_username"]
    if "creator_first_name" in keys:
        d["creator_first_name"] = row["creator_first_name"]
    return d


def _parse_admin_messages_json(raw: Any) -> List[Dict[str, int]]:
    if not raw or not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(raw)
    except ValueError:
        return []
    if not isinstance(parsed, list):
        return []
    out: List[Dict[str, int]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        cid = parse_telegram_id(item.get("chat_id"))
        mid = parse_telegram_id(item.get("message_id"))
        if cid is not None and mid is not None:
            out.append({"chat_id": cid, "message_id": mid})
    return out


def _row_to_access_request_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "user_id": int(row["user_id"]),
        "username": row["username"],
        "first_name": row["first_name"],
        "status": str(row["status"]),
        "rejection_count": int(row["rejection_count"] or 0),
        "requested_at": str(row["requested_at"]),
        "resolved_at": row["resolved_at"],
        "resolved_by": int(row["resolved_by"]) if row["resolved_by"] is not None else None,
        "cooldown_until": row["cooldown_until"],
        "blocked_until": row["blocked_until"],
        "admin_messages": _parse_admin_messages_json(row["admin_messages_json"]),
    }


class UserStore:
    """Thread-safe and multi-process-safe SQLite store for Kronos users and invites."""

    def __init__(
        self,
        db_path: Optional[Union[str, Path]] = None,
        reports_dir: Optional[Union[str, Path]] = None,
        super_admin_id: Optional[Union[int, str]] = None,
        auto_seed_env: bool = True,
    ) -> None:
        self.db_path: Path = resolve_users_db_path(db_path=db_path, reports_dir=reports_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._last_cleanup_monotonic: float = 0.0
        self._cleanup_interval_sec: float = 3600.0
        self._init_schema()
        self._maybe_cleanup_stale()

        explicit_sa = parse_telegram_id(super_admin_id)
        if explicit_sa is not None and explicit_sa > 0:
            self.ensure_super_admin(explicit_sa)
        elif auto_seed_env:
            self.seed_from_env()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=5.0,
            isolation_level=None,
            check_same_thread=False,
        )
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout = 5000;")
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            return conn
        except Exception:
            conn.close()
            raise

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id INTEGER PRIMARY KEY,
                    username TEXT,
                    first_name TEXT,
                    role TEXT NOT NULL CHECK (role IN ('super_admin', 'admin', 'viewer')),
                    can_invite INTEGER NOT NULL DEFAULT 0,
                    can_pause INTEGER NOT NULL DEFAULT 0,
                    can_close_all INTEGER NOT NULL DEFAULT 0,
                    can_view_tech INTEGER NOT NULL DEFAULT 0,
                    can_view_account INTEGER NOT NULL DEFAULT 0,
                    invited_by INTEGER,
                    created_at TEXT NOT NULL,
                    last_seen_at TEXT
                );
                """
            )
            user_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(users);").fetchall()
            }
            if "can_view_account" not in user_cols:
                conn.execute(
                    "ALTER TABLE users ADD COLUMN can_view_account INTEGER NOT NULL DEFAULT 0;"
                )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS invites (
                    token TEXT PRIMARY KEY,
                    created_by INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    used_by INTEGER,
                    used_at TEXT,
                    revoked INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS access_requests (
                    user_id INTEGER PRIMARY KEY,
                    username TEXT,
                    first_name TEXT,
                    status TEXT NOT NULL CHECK (status IN ('pending', 'approved', 'rejected', 'blocked')),
                    rejection_count INTEGER NOT NULL DEFAULT 0,
                    requested_at TEXT NOT NULL,
                    resolved_at TEXT,
                    resolved_by INTEGER,
                    cooldown_until TEXT,
                    blocked_until TEXT,
                    admin_messages_json TEXT NOT NULL DEFAULT '[]'
                );
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_invites_created_by ON invites (created_by);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_invites_expires_at ON invites (expires_at);")
            conn.execute("COMMIT;")
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Seeding & Super-Admin Guarantee
    # ------------------------------------------------------------------

    def ensure_super_admin(
        self,
        user_id: Union[int, str],
        username: Optional[str] = None,
        first_name: Optional[str] = None,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        uid = parse_telegram_id(user_id)
        if uid is None:
            raise ValueError(f"Invalid super_admin user_id: {user_id!r}")
        now_iso = _iso_utc(_utc_now(now_utc))
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO users (
                        user_id, username, first_name, role,
                        can_invite, can_pause, can_close_all, can_view_tech, can_view_account,
                        invited_by, created_at, last_seen_at
                    ) VALUES (?, ?, ?, ?, 1, 1, 1, 1, 1, NULL, ?, ?)
                    """,
                    (uid, username, first_name, ROLE_SUPER_ADMIN, now_iso, now_iso),
                )
            else:
                new_username = username if username else row["username"]
                new_first = first_name if first_name else row["first_name"]
                conn.execute(
                    """
                    UPDATE users
                    SET role = ?,
                        can_invite = 1,
                        can_pause = 1,
                        can_close_all = 1,
                        can_view_tech = 1,
                        can_view_account = 1,
                        username = ?,
                        first_name = ?
                    WHERE user_id = ?
                    """,
                    (ROLE_SUPER_ADMIN, new_username, new_first, uid),
                )
            updated = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
            conn.execute("COMMIT;")
            return _row_to_user_dict(updated)
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def seed_from_env(
        self,
        chat_id: Optional[Union[str, int]] = None,
        allowed_user_ids: Optional[Iterable[Union[str, int]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Seed immutable super_admin from TELEGRAM_CHAT_ID (when positive integer user ID).
        If TELEGRAM_CHAT_ID is a negative group ID and TELEGRAM_ALLOWED_USER_IDS is set
        on an empty database, bootstrap those user IDs as super_admin for legacy compatibility.
        """
        seeded: List[Dict[str, Any]] = []
        raw_chat = str(chat_id if chat_id is not None else os.getenv("TELEGRAM_CHAT_ID", "")).strip()
        chat_int = parse_telegram_id(raw_chat.split(",")[0].strip() if raw_chat else "")
        if chat_int is not None and chat_int > 0:
            seeded.append(self.ensure_super_admin(chat_int))
            return seeded

        # Legacy group-chat mode: TELEGRAM_CHAT_ID is negative or unset, fallback to TELEGRAM_ALLOWED_USER_IDS
        # ONLY when the users table is empty (so kicked users are never re-added).
        if allowed_user_ids is not None:
            raw_ids: Sequence[Union[str, int]] = list(allowed_user_ids)
        else:
            raw_env = os.getenv("TELEGRAM_ALLOWED_USER_IDS", "").strip()
            raw_ids = [tok.strip() for tok in raw_env.split(",") if tok.strip()]

        if raw_ids and not self.list_users():
            for item in raw_ids:
                uid = parse_telegram_id(item)
                if uid is not None and uid > 0:
                    seeded.append(self.ensure_super_admin(uid))
        return seeded

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_user(self, user_id: Union[int, str]) -> Optional[Dict[str, Any]]:
        uid = parse_telegram_id(user_id)
        if uid is None:
            return None
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
            return _row_to_user_dict(row) if row is not None else None
        finally:
            conn.close()

    def list_users(self) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT * FROM users
                ORDER BY
                    CASE role
                        WHEN 'super_admin' THEN 0
                        WHEN 'admin' THEN 1
                        ELSE 2
                    END ASC,
                    created_at ASC,
                    user_id ASC
                """
            ).fetchall()
            return [_row_to_user_dict(r) for r in rows]
        finally:
            conn.close()

    def get_users_with_permission(self, permission_name: str) -> List[Dict[str, Any]]:
        """Return all registered users whose effective permissions grant `permission_name`."""
        return [
            u for u in self.list_users()
            if bool(u["permissions"].get(permission_name, False))
        ]

    def get_admin_users(self) -> List[Dict[str, Any]]:
        """Return all users with role `admin` or `super_admin`."""
        return [
            u for u in self.list_users()
            if u["role"] in (ROLE_ADMIN, ROLE_SUPER_ADMIN)
        ]

    def cleanup_stale_records(
        self,
        expired_invite_grace_days: int = 30,
        resolved_request_grace_days: int = 30,
        pending_request_ttl_hours: int = 24,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, int]:
        """
        Prune stale invites and access requests:
        - Delete expired, used, or revoked invites older than `expired_invite_grace_days`.
        - Delete stale `pending` access requests older than `pending_request_ttl_hours`
          so guests are never permanently stuck in `already_pending`.
        - Delete old resolved (`approved`/`rejected`/`blocked`) access requests older
          than `resolved_request_grace_days` (preserving any still-active blocks).
        """
        now = _utc_now(now_utc)
        now_iso = _iso_utc(now)
        invite_cutoff_iso = _iso_utc(now - timedelta(days=max(0, int(expired_invite_grace_days))))
        pending_cutoff_iso = _iso_utc(now - timedelta(hours=max(1, int(pending_request_ttl_hours))))
        resolved_cutoff_iso = _iso_utc(now - timedelta(days=max(0, int(resolved_request_grace_days))))

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            cur_inv = conn.execute(
                """
                DELETE FROM invites
                WHERE expires_at < ?
                   OR (used_by IS NOT NULL AND COALESCE(used_at, created_at) < ?)
                   OR (revoked = 1 AND created_at < ?)
                """,
                (invite_cutoff_iso, invite_cutoff_iso, invite_cutoff_iso),
            )
            cur_pend = conn.execute(
                """
                DELETE FROM access_requests
                WHERE status = ? AND requested_at < ?
                """,
                (REQUEST_STATUS_PENDING, pending_cutoff_iso),
            )
            cur_res = conn.execute(
                """
                DELETE FROM access_requests
                WHERE status != ?
                  AND COALESCE(resolved_at, requested_at) < ?
                  AND (blocked_until IS NULL OR blocked_until <= ?)
                """,
                (REQUEST_STATUS_PENDING, resolved_cutoff_iso, now_iso),
            )
            conn.execute("COMMIT;")
            return {
                "deleted_invites": int(cur_inv.rowcount or 0),
                "expired_pending_requests": int(cur_pend.rowcount or 0),
                "deleted_resolved_requests": int(cur_res.rowcount or 0),
            }
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def _maybe_cleanup_stale(self) -> None:
        now_mono = time.monotonic()
        if (
            self._last_cleanup_monotonic > 0.0
            and (now_mono - self._last_cleanup_monotonic) < self._cleanup_interval_sec
        ):
            return
        self._last_cleanup_monotonic = now_mono
        try:
            self.cleanup_stale_records()
        except sqlite3.Error:
            pass

    def touch_user(
        self,
        user_id: Union[int, str],
        username: Optional[str] = None,
        first_name: Optional[str] = None,
        now_utc: Optional[datetime] = None,
        min_touch_interval_sec: float = 60.0,
    ) -> Optional[Dict[str, Any]]:
        uid = parse_telegram_id(user_id)
        if uid is None:
            return None
        now = _utc_now(now_utc)
        now_iso = _iso_utc(now)
        interval = max(0.0, float(min_touch_interval_sec))

        conn = self._connect()
        try:
            # Fast read-only pre-check to avoid BEGIN IMMEDIATE WAL write amplification
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
            if row is None:
                return None

            clean_username = username.lstrip("@").strip() if isinstance(username, str) and username.strip() else row["username"]
            clean_first = first_name.strip() if isinstance(first_name, str) and first_name.strip() else row["first_name"]
            profile_changed = (clean_username != row["username"]) or (clean_first != row["first_name"])

            last_seen_dt = _parse_iso_utc(row["last_seen_at"])
            needs_time_update = (
                last_seen_dt is None
                or interval <= 0.0
                or (now - last_seen_dt).total_seconds() >= interval
            )
            if not profile_changed and not needs_time_update:
                return _row_to_user_dict(row)

            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
            if row is None:
                conn.execute("COMMIT;")
                return None
            clean_username = username.lstrip("@").strip() if isinstance(username, str) and username.strip() else row["username"]
            clean_first = first_name.strip() if isinstance(first_name, str) and first_name.strip() else row["first_name"]
            conn.execute(
                """
                UPDATE users
                SET username = ?, first_name = ?, last_seen_at = ?
                WHERE user_id = ?
                """,
                (clean_username, clean_first, now_iso, uid),
            )
            updated = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
            conn.execute("COMMIT;")
            return _row_to_user_dict(updated)
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def get_invite(self, token: str) -> Optional[Dict[str, Any]]:
        clean = (token or "").strip()
        if not clean:
            return None
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM invites WHERE token = ?", (clean,)).fetchone()
            return _row_to_invite_dict(row) if row is not None else None
        finally:
            conn.close()

    def list_active_invites(
        self,
        actor_id: Optional[Union[int, str]] = None,
        now_utc: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        """
        Return active (unrevoked, unused, unexpired) invites.
        - admin/super_admin (or actor_id=None): all active invites
        - viewer with can_invite: only invites created by actor_id
        - viewer without can_invite: empty list
        """
        now = _utc_now(now_utc)
        now_iso = _iso_utc(now)
        filter_by_creator: Optional[int] = None
        if actor_id is not None:
            actor = self.get_user(actor_id)
            if not actor or not actor["permissions"]["can_invite"]:
                return []
            if actor["role"] == ROLE_VIEWER:
                filter_by_creator = actor["user_id"]

        conn = self._connect()
        try:
            if filter_by_creator is not None:
                rows = conn.execute(
                    """
                    SELECT i.*, u.username AS creator_username, u.first_name AS creator_first_name
                    FROM invites i
                    LEFT JOIN users u ON u.user_id = i.created_by
                    WHERE i.revoked = 0 AND i.used_by IS NULL AND i.expires_at > ? AND i.created_by = ?
                    ORDER BY i.created_at DESC
                    """,
                    (now_iso, filter_by_creator),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT i.*, u.username AS creator_username, u.first_name AS creator_first_name
                    FROM invites i
                    LEFT JOIN users u ON u.user_id = i.created_by
                    WHERE i.revoked = 0 AND i.used_by IS NULL AND i.expires_at > ?
                    ORDER BY i.created_at DESC
                    """,
                    (now_iso,),
                ).fetchall()

            active: List[Dict[str, Any]] = []
            for r in rows:
                exp = _parse_iso_utc(r["expires_at"])
                if exp is not None and exp > now:
                    active.append(_row_to_invite_dict(r))
            return active
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Mutations (Strict RBAC Enforcement)
    # ------------------------------------------------------------------

    def create_invite(
        self,
        actor_id: Union[int, str],
        ttl_hours: float = DEFAULT_INVITE_TTL_HOURS,
        now_utc: Optional[datetime] = None,
        max_viewer_active_invites: int = MAX_ACTIVE_INVITES_PER_VIEWER,
    ) -> Dict[str, Any]:
        aid = parse_telegram_id(actor_id)
        if aid is None:
            raise PermissionDeniedError("Недействительный идентификатор пользователя")

        if now_utc is None:
            self._maybe_cleanup_stale()

        ttl = max(0.1, float(ttl_hours))
        now = _utc_now(now_utc)
        created_iso = _iso_utc(now)
        expires_iso = _iso_utc(now + timedelta(hours=ttl))
        token = secrets.token_urlsafe(16)

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            actor_row = conn.execute("SELECT * FROM users WHERE user_id = ?", (aid,)).fetchone()
            if actor_row is None:
                raise PermissionDeniedError("Пользователь не зарегистрирован")
            actor = _row_to_user_dict(actor_row)
            if not actor["permissions"]["can_invite"]:
                raise PermissionDeniedError("Недостаточно прав для создания приглашений")

            if actor["role"] == ROLE_VIEWER:
                cap = max(1, int(max_viewer_active_invites))
                cnt_row = conn.execute(
                    """
                    SELECT COUNT(*) AS cnt FROM invites
                    WHERE created_by = ? AND revoked = 0 AND used_by IS NULL AND expires_at > ?
                    """,
                    (aid, created_iso),
                ).fetchone()
                active_cnt = int(cnt_row["cnt"] or 0) if cnt_row is not None else 0
                if active_cnt >= cap:
                    raise InviteLimitError(
                        f"Достигнут лимит активных приглашений ({cap}). "
                        "Дождитесь активации или отзовите старые ссылки."
                    )

            conn.execute(
                """
                INSERT INTO invites (token, created_by, created_at, expires_at, used_by, used_at, revoked)
                VALUES (?, ?, ?, ?, NULL, NULL, 0)
                """,
                (token, aid, created_iso, expires_iso),
            )
            inv_row = conn.execute("SELECT * FROM invites WHERE token = ?", (token,)).fetchone()
            conn.execute("COMMIT;")
            return _row_to_invite_dict(inv_row)
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def redeem_invite(
        self,
        token: str,
        user_id: Union[int, str],
        username: Optional[str] = None,
        first_name: Optional[str] = None,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Atomically validate and redeem a one-time invite token.

        Returns a structured dict:
        {
            "ok": bool,
            "status": "redeemed" | "already_registered" | "not_found" | "revoked" | "already_used" | "expired",
            "user": Optional[dict],
            "invite": Optional[dict],
            "message": str,
        }
        """
        clean_token = (token or "").strip()
        uid = parse_telegram_id(user_id)
        if uid is None or not clean_token:
            return {
                "ok": False,
                "status": "not_found",
                "user": None,
                "invite": None,
                "message": "Ссылка-приглашение недействительна.",
            }

        now = _utc_now(now_utc)
        now_iso = _iso_utc(now)
        clean_username = username.lstrip("@").strip() if isinstance(username, str) and username.strip() else None
        clean_first = first_name.strip() if isinstance(first_name, str) and first_name.strip() else None

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            inv_row = conn.execute("SELECT * FROM invites WHERE token = ?", (clean_token,)).fetchone()
            existing_row = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()

            if inv_row is None:
                if existing_row is not None:
                    conn.execute("COMMIT;")
                    return {
                        "ok": True,
                        "status": "already_registered",
                        "user": _row_to_user_dict(existing_row),
                        "invite": None,
                        "message": "У вас уже есть доступ к боту.",
                    }
                conn.execute("COMMIT;")
                return {
                    "ok": False,
                    "status": "not_found",
                    "user": None,
                    "invite": None,
                    "message": "Ссылка-приглашение не найдена или недействительна.",
                }

            inv = _row_to_invite_dict(inv_row)

            # If user is already registered, do NOT consume the token!
            if existing_row is not None:
                upd_username = clean_username or existing_row["username"]
                upd_first = clean_first or existing_row["first_name"]
                conn.execute(
                    "UPDATE users SET username = ?, first_name = ?, last_seen_at = ? WHERE user_id = ?",
                    (upd_username, upd_first, now_iso, uid),
                )
                refreshed = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
                conn.execute("COMMIT;")
                return {
                    "ok": True,
                    "status": "already_registered",
                    "user": _row_to_user_dict(refreshed),
                    "invite": inv,
                    "message": "У вас уже есть доступ к боту.",
                }

            if inv["revoked"]:
                conn.execute("COMMIT;")
                return {
                    "ok": False,
                    "status": "revoked",
                    "user": None,
                    "invite": inv,
                    "message": "Приглашение было отозвано.",
                }

            if inv["used_by"] is not None:
                conn.execute("COMMIT;")
                return {
                    "ok": False,
                    "status": "already_used",
                    "user": None,
                    "invite": inv,
                    "message": "Это приглашение уже было использовано.",
                }

            expires_dt = _parse_iso_utc(inv["expires_at"])
            if expires_dt is None or expires_dt <= now:
                conn.execute("COMMIT;")
                return {
                    "ok": False,
                    "status": "expired",
                    "user": None,
                    "invite": inv,
                    "message": "Срок действия приглашения истёк.",
                }

            cur = conn.execute(
                """
                UPDATE invites
                SET used_by = ?, used_at = ?
                WHERE token = ? AND used_by IS NULL AND revoked = 0
                """,
                (uid, now_iso, clean_token),
            )
            if cur.rowcount != 1:
                conn.execute("ROLLBACK;")
                return {
                    "ok": False,
                    "status": "already_used",
                    "user": None,
                    "invite": inv,
                    "message": "Это приглашение уже было использовано.",
                }

            conn.execute(
                """
                INSERT INTO users (
                    user_id, username, first_name, role,
                    can_invite, can_pause, can_close_all, can_view_tech, can_view_account,
                    invited_by, created_at, last_seen_at
                ) VALUES (?, ?, ?, ?, 0, 0, 0, 0, 0, ?, ?, ?)
                """,
                (uid, clean_username, clean_first, ROLE_VIEWER, inv["created_by"], now_iso, now_iso),
            )
            # Clear any pending/rejected/blocked access request for this user
            conn.execute(
                """
                UPDATE access_requests
                SET status = ?,
                    rejection_count = 0,
                    resolved_at = ?,
                    resolved_by = ?,
                    cooldown_until = NULL,
                    blocked_until = NULL
                WHERE user_id = ?
                """,
                (REQUEST_STATUS_APPROVED, now_iso, inv["created_by"], uid),
            )
            new_user_row = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
            new_inv_row = conn.execute("SELECT * FROM invites WHERE token = ?", (clean_token,)).fetchone()
            conn.execute("COMMIT;")
            return {
                "ok": True,
                "status": "redeemed",
                "user": _row_to_user_dict(new_user_row),
                "invite": _row_to_invite_dict(new_inv_row),
                "message": "Добро пожаловать! Доступ успешно активирован.",
            }
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def set_user_flag(
        self,
        actor_id: Union[int, str],
        target_id: Union[int, str],
        flag_name: str,
        value: bool,
    ) -> Dict[str, Any]:
        flag = str(flag_name or "").strip().lower()
        if flag not in GRANULAR_FLAGS:
            raise ValueError(f"Unknown flag: {flag_name!r}. Allowed: {', '.join(GRANULAR_FLAGS)}")

        aid = parse_telegram_id(actor_id)
        tid = parse_telegram_id(target_id)
        if aid is None or tid is None:
            raise ValueError("Invalid actor_id or target_id")

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            actor_row = conn.execute("SELECT * FROM users WHERE user_id = ?", (aid,)).fetchone()
            if actor_row is None or str(actor_row["role"]) not in (ROLE_ADMIN, ROLE_SUPER_ADMIN):
                raise PermissionDeniedError("Только администратор может изменять права пользователей")

            target_row = conn.execute("SELECT * FROM users WHERE user_id = ?", (tid,)).fetchone()
            if target_row is None:
                raise NotFoundError(f"Пользователь {tid} не найден")

            target_role = str(target_row["role"])
            if target_role == ROLE_SUPER_ADMIN:
                raise PermissionDeniedError("Нельзя изменять права super_admin")
            if target_role == ROLE_ADMIN:
                raise PermissionDeniedError("Нельзя изменять флаги администратора (у admin все операционные права активны)")

            # flag is strictly validated against GRANULAR_FLAGS allowlist above
            conn.execute(
                f"UPDATE users SET {flag} = ? WHERE user_id = ?",
                (1 if bool(value) else 0, tid),
            )
            updated = conn.execute("SELECT * FROM users WHERE user_id = ?", (tid,)).fetchone()
            conn.execute("COMMIT;")
            return _row_to_user_dict(updated)
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def update_user_flags(
        self,
        actor_id: Union[int, str],
        target_id: Union[int, str],
        flags: Dict[str, bool],
    ) -> Dict[str, Any]:
        """Atomically update one or more granular flags on a viewer user."""
        if not isinstance(flags, dict) or not flags:
            raise ValueError("flags must be a non-empty dict")

        normalized: Dict[str, int] = {}
        for raw_key, raw_val in flags.items():
            flag = str(raw_key or "").strip().lower()
            if flag not in GRANULAR_FLAGS:
                raise ValueError(f"Unknown flag: {raw_key!r}. Allowed: {', '.join(GRANULAR_FLAGS)}")
            normalized[flag] = 1 if bool(raw_val) else 0

        aid = parse_telegram_id(actor_id)
        tid = parse_telegram_id(target_id)
        if aid is None or tid is None:
            raise ValueError("Invalid actor_id or target_id")

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            actor_row = conn.execute("SELECT * FROM users WHERE user_id = ?", (aid,)).fetchone()
            if actor_row is None or str(actor_row["role"]) not in (ROLE_ADMIN, ROLE_SUPER_ADMIN):
                raise PermissionDeniedError("Только администратор может изменять права пользователей")

            target_row = conn.execute("SELECT * FROM users WHERE user_id = ?", (tid,)).fetchone()
            if target_row is None:
                raise NotFoundError(f"Пользователь {tid} не найден")

            target_role = str(target_row["role"])
            if target_role == ROLE_SUPER_ADMIN:
                raise PermissionDeniedError("Нельзя изменять права super_admin")
            if target_role == ROLE_ADMIN:
                raise PermissionDeniedError("Нельзя изменять флаги администратора (у admin все операционные права активны)")

            assignments = ", ".join(f"{col} = ?" for col in normalized.keys())
            params = list(normalized.values()) + [tid]
            conn.execute(f"UPDATE users SET {assignments} WHERE user_id = ?", params)
            updated = conn.execute("SELECT * FROM users WHERE user_id = ?", (tid,)).fetchone()
            conn.execute("COMMIT;")
            return _row_to_user_dict(updated)
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def set_user_role(
        self,
        actor_id: Union[int, str],
        target_id: Union[int, str],
        new_role: str,
    ) -> Dict[str, Any]:
        role = str(new_role or "").strip().lower()
        if role not in (ROLE_ADMIN, ROLE_VIEWER):
            raise ValueError("new_role must be 'admin' or 'viewer'")

        aid = parse_telegram_id(actor_id)
        tid = parse_telegram_id(target_id)
        if aid is None or tid is None:
            raise ValueError("Invalid actor_id or target_id")

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            actor_row = conn.execute("SELECT * FROM users WHERE user_id = ?", (aid,)).fetchone()
            if actor_row is None or str(actor_row["role"]) != ROLE_SUPER_ADMIN:
                raise PermissionDeniedError("Только super_admin может назначать или снимать администраторов")

            target_row = conn.execute("SELECT * FROM users WHERE user_id = ?", (tid,)).fetchone()
            if target_row is None:
                raise NotFoundError(f"Пользователь {tid} не найден")

            if str(target_row["role"]) == ROLE_SUPER_ADMIN:
                raise PermissionDeniedError("Нельзя изменять роль super_admin")

            if role == ROLE_VIEWER:
                conn.execute(
                    """
                    UPDATE users
                    SET role = ?,
                        can_invite = 0,
                        can_pause = 0,
                        can_close_all = 0,
                        can_view_tech = 0,
                        can_view_account = 0
                    WHERE user_id = ?
                    """,
                    (role, tid),
                )
            else:
                conn.execute("UPDATE users SET role = ? WHERE user_id = ?", (role, tid))
            updated = conn.execute("SELECT * FROM users WHERE user_id = ?", (tid,)).fetchone()
            conn.execute("COMMIT;")
            return _row_to_user_dict(updated)
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def remove_user(
        self,
        actor_id: Union[int, str],
        target_id: Union[int, str],
    ) -> Dict[str, Any]:
        aid = parse_telegram_id(actor_id)
        tid = parse_telegram_id(target_id)
        if aid is None or tid is None:
            raise ValueError("Invalid actor_id or target_id")

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            actor_row = conn.execute("SELECT * FROM users WHERE user_id = ?", (aid,)).fetchone()
            if actor_row is None or str(actor_row["role"]) not in (ROLE_ADMIN, ROLE_SUPER_ADMIN):
                raise PermissionDeniedError("Недостаточно прав для удаления пользователей")

            target_row = conn.execute("SELECT * FROM users WHERE user_id = ?", (tid,)).fetchone()
            if target_row is None:
                raise NotFoundError(f"Пользователь {tid} не найден")

            actor_role = str(actor_row["role"])
            target_role = str(target_row["role"])

            if target_role == ROLE_SUPER_ADMIN:
                raise PermissionDeniedError("Нельзя удалить super_admin")
            if aid == tid:
                raise PermissionDeniedError("Нельзя удалить самого себя")
            if actor_role == ROLE_ADMIN and target_role != ROLE_VIEWER:
                raise PermissionDeniedError("Администратор может удалять только обычных пользователей")

            removed = _row_to_user_dict(target_row)
            conn.execute("DELETE FROM users WHERE user_id = ?", (tid,))
            conn.execute(
                "UPDATE invites SET revoked = 1 WHERE created_by = ? AND used_by IS NULL AND revoked = 0",
                (tid,),
            )
            conn.execute("COMMIT;")
            return removed
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def revoke_invite(
        self,
        actor_id: Union[int, str],
        token: str,
    ) -> Dict[str, Any]:
        aid = parse_telegram_id(actor_id)
        clean_token = (token or "").strip()
        if aid is None or not clean_token:
            raise ValueError("Invalid actor_id or token")

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            actor_row = conn.execute("SELECT * FROM users WHERE user_id = ?", (aid,)).fetchone()
            if actor_row is None:
                raise PermissionDeniedError("Пользователь не зарегистрирован")

            inv_row = conn.execute("SELECT * FROM invites WHERE token = ?", (clean_token,)).fetchone()
            if inv_row is None:
                raise NotFoundError("Приглашение не найдено")

            actor_role = str(actor_row["role"])
            if int(inv_row["created_by"]) != aid and actor_role not in (ROLE_ADMIN, ROLE_SUPER_ADMIN):
                raise PermissionDeniedError("Недостаточно прав для отзыва этого приглашения")

            if inv_row["used_by"] is not None:
                raise InviteError("Приглашение уже использовано")

            conn.execute("UPDATE invites SET revoked = 1 WHERE token = ?", (clean_token,))
            updated = conn.execute("SELECT * FROM invites WHERE token = ?", (clean_token,)).fetchone()
            conn.execute("COMMIT;")
            return _row_to_invite_dict(updated)
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Access Requests & Anti-Spam Cooldown / 24h Block
    # ------------------------------------------------------------------

    def get_access_request(self, user_id: Union[int, str]) -> Optional[Dict[str, Any]]:
        uid = parse_telegram_id(user_id)
        if uid is None:
            return None
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM access_requests WHERE user_id = ?", (uid,)).fetchone()
            return _row_to_access_request_dict(row) if row is not None else None
        finally:
            conn.close()

    def create_access_request(
        self,
        user_id: Union[int, str],
        username: Optional[str] = None,
        first_name: Optional[str] = None,
        cooldown_sec: float = DEFAULT_REQUEST_COOLDOWN_SEC,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Atomically create or re-open an access request for a guest user with anti-spam guards:
        - `already_member`: user already registered in `users`
        - `blocked`: active 24h block (`blocked_until > now`), includes `retry_after_sec`
        - `already_pending`: active pending request exists (prevents duplicate admin spam)
        - `cooldown`: within post-rejection cooldown (`cooldown_until > now`), includes `retry_after_sec`
        - `created`: pending request recorded, includes `rejection_count`, `attempt_number`,
          and `show_block_button = (rejection_count >= 2)`
        """
        uid = parse_telegram_id(user_id)
        if uid is None or uid <= 0:
            raise ValueError(f"Invalid user_id for access request: {user_id!r}")

        if now_utc is None:
            self._maybe_cleanup_stale()

        now = _utc_now(now_utc)
        now_iso = _iso_utc(now)
        clean_username = username.lstrip("@").strip() if isinstance(username, str) and username.strip() else None
        clean_first = first_name.strip() if isinstance(first_name, str) and first_name.strip() else None

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            existing_user = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
            if existing_user is not None:
                conn.execute("COMMIT;")
                return {
                    "ok": False,
                    "status": "already_member",
                    "user": _row_to_user_dict(existing_user),
                }

            req_row = conn.execute("SELECT * FROM access_requests WHERE user_id = ?", (uid,)).fetchone()
            rejection_count = 0

            if req_row is not None:
                req_dict = _row_to_access_request_dict(req_row)
                rejection_count = int(req_row["rejection_count"] or 0)

                blocked_dt = _parse_iso_utc(req_row["blocked_until"])
                if blocked_dt is not None:
                    if blocked_dt > now:
                        retry_after = max(1, int(math.ceil((blocked_dt - now).total_seconds())))
                        conn.execute("COMMIT;")
                        return {
                            "ok": False,
                            "status": "blocked",
                            "retry_after_sec": retry_after,
                            "blocked_until": req_row["blocked_until"],
                            "request": req_dict,
                        }
                    # Previous 24h block has expired -> reset counters cleanly
                    rejection_count = 0

                if str(req_row["status"]) == REQUEST_STATUS_PENDING:
                    req_dt = _parse_iso_utc(req_row["requested_at"])
                    pending_expired = (
                        req_dt is not None
                        and (now - req_dt).total_seconds() >= DEFAULT_PENDING_REQUEST_TTL_HOURS * 3600.0
                    )
                    if not pending_expired:
                        conn.execute("COMMIT;")
                        return {
                            "ok": False,
                            "status": "already_pending",
                            "request": req_dict,
                        }

                cooldown_dt = _parse_iso_utc(req_row["cooldown_until"])
                if cooldown_dt is not None and cooldown_dt > now:
                    retry_after = max(1, int(math.ceil((cooldown_dt - now).total_seconds())))
                    conn.execute("COMMIT;")
                    return {
                        "ok": False,
                        "status": "cooldown",
                        "retry_after_sec": retry_after,
                        "cooldown_until": req_row["cooldown_until"],
                        "request": req_dict,
                    }

                final_username = clean_username if clean_username is not None else req_row["username"]
                final_first = clean_first if clean_first is not None else req_row["first_name"]
                conn.execute(
                    """
                    UPDATE access_requests
                    SET username = ?,
                        first_name = ?,
                        status = ?,
                        rejection_count = ?,
                        requested_at = ?,
                        resolved_at = NULL,
                        resolved_by = NULL,
                        cooldown_until = NULL,
                        blocked_until = NULL,
                        admin_messages_json = '[]'
                    WHERE user_id = ?
                    """,
                    (final_username, final_first, REQUEST_STATUS_PENDING, rejection_count, now_iso, uid),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO access_requests (
                        user_id, username, first_name, status, rejection_count,
                        requested_at, resolved_at, resolved_by,
                        cooldown_until, blocked_until, admin_messages_json
                    ) VALUES (?, ?, ?, ?, 0, ?, NULL, NULL, NULL, NULL, '[]')
                    """,
                    (uid, clean_username, clean_first, REQUEST_STATUS_PENDING, now_iso),
                )

            created_row = conn.execute("SELECT * FROM access_requests WHERE user_id = ?", (uid,)).fetchone()
            conn.execute("COMMIT;")
            created_dict = _row_to_access_request_dict(created_row)
            return {
                "ok": True,
                "status": "created",
                "rejection_count": rejection_count,
                "attempt_number": rejection_count + 1,
                "show_block_button": rejection_count >= 2,
                "request": created_dict,
            }
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def cancel_pending_request(self, user_id: Union[int, str]) -> bool:
        """
        Roll back a newly created `pending` access request (e.g., when delivery to
        all admins failed) so the guest is not stranded in `already_pending`.
        Preserves prior `rejection_count` if the user had earlier rejections.
        """
        uid = parse_telegram_id(user_id)
        if uid is None:
            return False
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute("SELECT * FROM access_requests WHERE user_id = ?", (uid,)).fetchone()
            if row is None or str(row["status"]) != REQUEST_STATUS_PENDING:
                conn.execute("COMMIT;")
                return False
            rej_cnt = int(row["rejection_count"] or 0)
            if rej_cnt > 0:
                conn.execute(
                    """
                    UPDATE access_requests
                    SET status = ?,
                        cooldown_until = NULL,
                        admin_messages_json = '[]'
                    WHERE user_id = ? AND status = ?
                    """,
                    (REQUEST_STATUS_REJECTED, uid, REQUEST_STATUS_PENDING),
                )
            else:
                conn.execute(
                    "DELETE FROM access_requests WHERE user_id = ? AND status = ?",
                    (uid, REQUEST_STATUS_PENDING),
                )
            conn.execute("COMMIT;")
            return True
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def save_request_admin_messages(
        self,
        user_id: Union[int, str],
        messages: Sequence[Dict[str, Any]],
    ) -> None:
        """Persist `(chat_id, message_id)` pairs of admin notification cards for synchronized editing."""
        uid = parse_telegram_id(user_id)
        if uid is None:
            return
        normalized: List[Dict[str, int]] = []
        for item in messages or ():
            if not isinstance(item, dict):
                continue
            cid = parse_telegram_id(item.get("chat_id"))
            mid = parse_telegram_id(item.get("message_id"))
            if cid is not None and mid is not None:
                normalized.append({"chat_id": cid, "message_id": mid})
        encoded = json.dumps(normalized, separators=(",", ":"))
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                "UPDATE access_requests SET admin_messages_json = ? WHERE user_id = ?",
                (encoded, uid),
            )
            conn.execute("COMMIT;")
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def approve_access_request(
        self,
        actor_id: Union[int, str],
        target_user_id: Union[int, str],
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Atomically approve a pending access request and grant `viewer` access (all flags 0)."""
        aid = parse_telegram_id(actor_id)
        tid = parse_telegram_id(target_user_id)
        if aid is None or tid is None:
            raise ValueError("Invalid actor_id or target_user_id")

        now_iso = _iso_utc(_utc_now(now_utc))
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            actor_row = conn.execute("SELECT * FROM users WHERE user_id = ?", (aid,)).fetchone()
            if actor_row is None or str(actor_row["role"]) not in (ROLE_ADMIN, ROLE_SUPER_ADMIN):
                raise PermissionDeniedError("Только администратор может обрабатывать запросы на доступ")

            req_row = conn.execute("SELECT * FROM access_requests WHERE user_id = ?", (tid,)).fetchone()
            if req_row is None:
                raise NotFoundError(f"Заявка пользователя {tid} не найдена")

            admin_messages = _parse_admin_messages_json(req_row["admin_messages_json"])
            if str(req_row["status"]) != REQUEST_STATUS_PENDING:
                conn.execute("COMMIT;")
                return {
                    "ok": False,
                    "status": "already_resolved",
                    "request": _row_to_access_request_dict(req_row),
                    "admin_messages": admin_messages,
                }

            existing_user = conn.execute("SELECT * FROM users WHERE user_id = ?", (tid,)).fetchone()
            if existing_user is None:
                conn.execute(
                    """
                    INSERT INTO users (
                        user_id, username, first_name, role,
                        can_invite, can_pause, can_close_all, can_view_tech, can_view_account,
                        invited_by, created_at, last_seen_at
                    ) VALUES (?, ?, ?, ?, 0, 0, 0, 0, 0, ?, ?, ?)
                    """,
                    (tid, req_row["username"], req_row["first_name"], ROLE_VIEWER, aid, now_iso, now_iso),
                )

            conn.execute(
                """
                UPDATE access_requests
                SET status = ?,
                    rejection_count = 0,
                    resolved_at = ?,
                    resolved_by = ?,
                    cooldown_until = NULL,
                    blocked_until = NULL
                WHERE user_id = ?
                """,
                (REQUEST_STATUS_APPROVED, now_iso, aid, tid),
            )
            user_row = conn.execute("SELECT * FROM users WHERE user_id = ?", (tid,)).fetchone()
            updated_req = conn.execute("SELECT * FROM access_requests WHERE user_id = ?", (tid,)).fetchone()
            conn.execute("COMMIT;")
            return {
                "ok": True,
                "status": REQUEST_STATUS_APPROVED,
                "user": _row_to_user_dict(user_row),
                "request": _row_to_access_request_dict(updated_req),
                "admin_messages": admin_messages,
            }
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def reject_access_request(
        self,
        actor_id: Union[int, str],
        target_user_id: Union[int, str],
        cooldown_sec: float = DEFAULT_REQUEST_COOLDOWN_SEC,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Atomically reject a pending request, increment `rejection_count`, and set 60s cooldown."""
        aid = parse_telegram_id(actor_id)
        tid = parse_telegram_id(target_user_id)
        if aid is None or tid is None:
            raise ValueError("Invalid actor_id or target_user_id")

        now = _utc_now(now_utc)
        now_iso = _iso_utc(now)
        cooldown_iso = _iso_utc(now + timedelta(seconds=max(1.0, float(cooldown_sec))))

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            actor_row = conn.execute("SELECT * FROM users WHERE user_id = ?", (aid,)).fetchone()
            if actor_row is None or str(actor_row["role"]) not in (ROLE_ADMIN, ROLE_SUPER_ADMIN):
                raise PermissionDeniedError("Только администратор может обрабатывать запросы на доступ")

            req_row = conn.execute("SELECT * FROM access_requests WHERE user_id = ?", (tid,)).fetchone()
            if req_row is None:
                raise NotFoundError(f"Заявка пользователя {tid} не найдена")

            admin_messages = _parse_admin_messages_json(req_row["admin_messages_json"])
            if str(req_row["status"]) != REQUEST_STATUS_PENDING:
                conn.execute("COMMIT;")
                return {
                    "ok": False,
                    "status": "already_resolved",
                    "request": _row_to_access_request_dict(req_row),
                    "admin_messages": admin_messages,
                }

            new_rejections = int(req_row["rejection_count"] or 0) + 1
            conn.execute(
                """
                UPDATE access_requests
                SET status = ?,
                    rejection_count = ?,
                    resolved_at = ?,
                    resolved_by = ?,
                    cooldown_until = ?,
                    blocked_until = NULL
                WHERE user_id = ?
                """,
                (REQUEST_STATUS_REJECTED, new_rejections, now_iso, aid, cooldown_iso, tid),
            )
            updated_req = conn.execute("SELECT * FROM access_requests WHERE user_id = ?", (tid,)).fetchone()
            conn.execute("COMMIT;")
            return {
                "ok": True,
                "status": REQUEST_STATUS_REJECTED,
                "rejection_count": new_rejections,
                "cooldown_until": cooldown_iso,
                "request": _row_to_access_request_dict(updated_req),
                "admin_messages": admin_messages,
            }
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def block_access_request(
        self,
        actor_id: Union[int, str],
        target_user_id: Union[int, str],
        block_hours: float = DEFAULT_REQUEST_BLOCK_HOURS,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Atomically block a pending access request for 24h (anti-spam block on repeat attempts)."""
        aid = parse_telegram_id(actor_id)
        tid = parse_telegram_id(target_user_id)
        if aid is None or tid is None:
            raise ValueError("Invalid actor_id or target_user_id")

        now = _utc_now(now_utc)
        now_iso = _iso_utc(now)
        blocked_iso = _iso_utc(now + timedelta(hours=max(0.1, float(block_hours))))

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            actor_row = conn.execute("SELECT * FROM users WHERE user_id = ?", (aid,)).fetchone()
            if actor_row is None or str(actor_row["role"]) not in (ROLE_ADMIN, ROLE_SUPER_ADMIN):
                raise PermissionDeniedError("Только администратор может обрабатывать запросы на доступ")

            req_row = conn.execute("SELECT * FROM access_requests WHERE user_id = ?", (tid,)).fetchone()
            if req_row is None:
                raise NotFoundError(f"Заявка пользователя {tid} не найдена")

            admin_messages = _parse_admin_messages_json(req_row["admin_messages_json"])
            if str(req_row["status"]) != REQUEST_STATUS_PENDING:
                conn.execute("COMMIT;")
                return {
                    "ok": False,
                    "status": "already_resolved",
                    "request": _row_to_access_request_dict(req_row),
                    "admin_messages": admin_messages,
                }

            new_rejections = int(req_row["rejection_count"] or 0) + 1
            conn.execute(
                """
                UPDATE access_requests
                SET status = ?,
                    rejection_count = ?,
                    resolved_at = ?,
                    resolved_by = ?,
                    cooldown_until = NULL,
                    blocked_until = ?
                WHERE user_id = ?
                """,
                (REQUEST_STATUS_BLOCKED, new_rejections, now_iso, aid, blocked_iso, tid),
            )
            updated_req = conn.execute("SELECT * FROM access_requests WHERE user_id = ?", (tid,)).fetchone()
            conn.execute("COMMIT;")
            return {
                "ok": True,
                "status": REQUEST_STATUS_BLOCKED,
                "rejection_count": new_rejections,
                "blocked_until": blocked_iso,
                "request": _row_to_access_request_dict(updated_req),
                "admin_messages": admin_messages,
            }
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()
