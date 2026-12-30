import concurrent.futures
import html
import json
import logging
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

import requests

from data_provider import DataProvider
from market_regime import get_market_session
from user_store import (
    DEFAULT_BOT_COMMANDS,
    GRANULAR_FLAGS,
    ROLE_ADMIN,
    ROLE_SUPER_ADMIN,
    ROLE_VIEWER,
    AccessError,
    UserStore,
    build_telegram_commands_for_user,
    get_effective_permissions,
    parse_telegram_id,
)

logger = logging.getLogger("TelegramController")

TELEGRAM_MAX_MESSAGE_LEN = 4096
MAX_COMMAND_AGE_SEC = 120
MSK_TZ = timezone(timedelta(hours=3))

BOT_COMMANDS: tuple = (
    {"command": "status", "description": "Состояние счетов, мостов и последнего скана"},
    {"command": "positions", "description": "Открытые сделки и плавающий PnL"},
    {"command": "history", "description": "Последние закрытые сделки (/history N)"},
    {"command": "stats", "description": "Сводная статистика DEMO 1% vs DEMO 2%"},
    {"command": "health", "description": "Подробная диагностика сервисов и мостов"},
    {"command": "pause", "description": "Поставить открытие новых сделок на паузу"},
    {"command": "resume", "description": "Возобновить торговлю после паузы"},
    {"command": "close_all", "description": "Экстренно закрыть все открытые позиции"},
    {"command": "help", "description": "Справка по командам бота"},
)

_HTML_TAG_RE = re.compile(r"<(/?)(b|i|code|pre|u|s|a)(?:\s[^>]*)?>", re.IGNORECASE)
_ANY_TAG_RE = re.compile(r"<[^>]+>")

FLAG_ALIASES: Dict[str, str] = {
    "invite": "can_invite",
    "pause": "can_pause",
    "close_all": "can_close_all",
    "tech": "can_view_tech",
    "account": "can_view_account",
}

VIEWER_OPEN_DEDUP_TTL_SEC = 900.0   # 15 minutes
VIEWER_CLOSE_DEDUP_TTL_SEC = 300.0  # 5 minutes

_BROKER_NAME_RE = re.compile(
    r"\b(pepperstone|fxpro|ic\s*markets|icmarkets|exness|metaquotes|mt5|demo|live|real|server|ecn|raw)\b",
    re.IGNORECASE,
)


def _normalize_viewer_symbol(raw_symbol: Any) -> Tuple[str, str]:
    """Return `(display_symbol, norm_key)` for clean viewer signal output & dedup."""
    s = str(raw_symbol or "").strip().upper()
    if s.endswith("=X"):
        s = s[:-2]
    if "/" not in s and len(s) == 6 and s.isalpha():
        display = f"{s[:3]}/{s[3:]}"
    else:
        display = s or "?"
    norm_key = re.sub(r"[^A-Z0-9]", "", display)
    return display, norm_key


def _clean_viewer_account_label(raw_label: Optional[str]) -> Optional[str]:
    """Sanitize account label for viewers: e.g. 'DEMO 1%' -> 'Счёт 1%', never leaks broker names."""
    if not raw_label or not str(raw_label).strip():
        return None
    text = str(raw_label).strip()
    m_pct = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|pct\b)", text, re.IGNORECASE)
    if m_pct:
        num = m_pct.group(1)
        return f"Счёт {num}%"
    cleaned = _BROKER_NAME_RE.sub("", text)
    cleaned = re.sub(r"[\[\]()\-_|/]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return "Основной счёт"
    return cleaned


def humanize_close_reason(raw_reason: Optional[str]) -> str:
    """Map technical exit reason codes to concise Russian labels without tech/MT5 tokens."""
    r = str(raw_reason or "").strip().upper()
    r = re.sub(r"\[[^\]]*\]", "", r).strip()
    if not r or r in ("CLOSED", "SERVER_CLOSED", "MT5_SERVER_CLOSED", "SERVER"):
        return "Закрыта сервером"
    if "BREAKEVEN" in r or r in ("BE", "BE_SL", "SL_BE"):
        return "Безубыток"
    if r == "TP" or "TAKE_PROFIT" in r or r.startswith("TP_") or r.endswith("_TP"):
        return "Тейк-профит"
    if r in ("SL", "STOP_LOSS", "STOP_OUT") or r.startswith("SL_") or r.endswith("_SL"):
        return "Стоп-лосс"
    if any(
        tok in r
        for tok in ("TIME_EXIT", "REVERSAL", "MANUAL", "EMERGENCY", "CLOSE_ALL", "KILL_SWITCH", "BOT")
    ):
        return "Закрыта ботом"
    return "Закрыта сервером"


def _fmt_signed_usd(value: float) -> str:
    if value < 0:
        return f"-${abs(value):,.2f}"
    return f"+${value:,.2f}"


def _calc_position_pips(
    symbol: str,
    direction: str,
    entry_price: Any,
    other_price: Any,
) -> Optional[float]:
    if entry_price is None or other_price is None:
        return None
    try:
        ep = float(entry_price)
        op = float(other_price)
        if ep <= 0.0 or op <= 0.0:
            return None
        pip = DataProvider.get_pip_size(symbol)
        if pip <= 0.0:
            return None
        diff = (op - ep) if str(direction or "").upper() in ("LONG", "BUY") else (ep - op)
        return round(diff / pip, 1)
    except Exception:
        return None


def _esc(value: Any) -> str:
    """Safely HTML-escape any value for Telegram HTML parse mode."""
    return html.escape("" if value is None else str(value), quote=False)


def _strip_html(text: str) -> str:
    """Strip HTML tags and unescape entities for plain-text fallback."""
    return html.unescape(_ANY_TAG_RE.sub("", text))


def _close_unbalanced_html_tags(text: str) -> str:
    """Ensure any opened Telegram HTML tags (<b>, <i>, <code>, <pre>) are cleanly closed."""
    stack: List[str] = []
    for m in _HTML_TAG_RE.finditer(text):
        is_close = bool(m.group(1))
        tag = m.group(2).lower()
        if not is_close:
            stack.append(tag)
        else:
            if tag in stack:
                # Close innermost matching tag
                for idx in range(len(stack) - 1, -1, -1):
                    if stack[idx] == tag:
                        stack.pop(idx)
                        break
    if not stack:
        return text
    closing = "".join(f"</{t}>" for t in reversed(stack))
    return text + closing


def _truncate_message(text: str, max_len: int = TELEGRAM_MAX_MESSAGE_LEN) -> str:
    """Truncate text to Telegram's 4096-char limit without breaking HTML tags."""
    if len(text) <= max_len:
        return text
    suffix = "\n... [truncated]"
    # Reserve small budget for closing any open tags (e.g. </b></code>)
    reserve = len(suffix) + 32
    cutoff = max(0, max_len - reserve)
    truncated = text[:cutoff]
    last_lt = truncated.rfind("<")
    last_gt = truncated.rfind(">")
    if last_lt > last_gt:
        truncated = truncated[:last_lt]
    closed = _close_unbalanced_html_tags(truncated)
    result = closed + suffix
    if len(result) > max_len:
        result = _strip_html(text)[: max(0, max_len - len(suffix))] + suffix
    return result


def _as_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None:
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def _extract_field(obj: Any, *keys: str, default: Any = None) -> Any:
    """Extract first matching key/attribute from a dict or object."""
    for key in keys:
        if isinstance(obj, dict) and key in obj and obj[key] is not None:
            return obj[key]
        if hasattr(obj, key):
            val = getattr(obj, key)
            if val is not None:
                return val
    return default


def _fmt_price(value: Any, symbol: str = "") -> str:
    if value is None:
        return "—"
    decimals = DataProvider.get_price_decimals(symbol) if symbol else 5
    return f"{_as_float(value):.{decimals}f}"


class TelegramController:
    """
    Production-hardened Telegram Bot controller using `requests`.

    Key guarantees:
    - Separate thread-safe `requests.Session` for outbound alerts vs background polling.
    - Strict token redaction in all logs & exception messages.
    - Valid JSON-encoded `allowed_updates` in `getUpdates` (no HTTP 400).
    - Persistent `update_offset` in SQLite (`bot_state`) + startup backlog flush + 120s max command age (anti-replay).
    - HTML auto-truncation with tag balancing + automatic plain-text fallback on HTTP 400 parse errors.
    - Exponential backoff on 409 Conflict and clean socket-unblocking `stop_polling()`.
    - Deduplicated 24/7 error push alerts (`send_error_alert`) and `/health` diagnostics command.
    """

    BOT_COMMANDS = BOT_COMMANDS

    SUPPORTED_COMMANDS = (
        ("/status", "Статус мостов, свежесть тика, баланс, эквити, плавающий PnL и последний скан"),
        ("/positions", "Открытые позиции (вход → текущая, SL/TP, PnL в $ и R) и лимитки"),
        ("/history", "Последние N закрытых сделок (/history [N], по умолчанию 10, макс. 30)"),
        ("/stats", "Сводная статистика и сравнение профилей (WR, R, $, PF, Max DD, спред/слиппедж)"),
        ("/health", "Состояние 24/7: MT5, Modal GPU, время последних тиков/сканов и ошибки"),
        ("/pause", "Поставить на паузу открытие новых сделок"),
        ("/resume", "Снять паузу/Kill-Switch и возобновить торговлю"),
        ("/close_all", "Экстренно закрыть все позиции, отменить лимитки и поставить паузу"),
        ("/help", "Показать список доступных команд"),
    )

    def __init__(
        self,
        bot_token: Optional[str] = None,
        chat_id: Optional[Union[str, int]] = None,
        db: Any = None,
        trade_manager: Any = None,
        accounts: Optional[List[Dict[str, Any]]] = None,
        get_next_scan_fn: Optional[Callable[[], Optional[datetime]]] = None,
        get_health_fn: Optional[Callable[[], Dict[str, Any]]] = None,
        get_live_state_fn: Optional[Callable[[], Dict[str, Any]]] = None,
        dashboard_url: Optional[str] = None,
        on_pause: Optional[Callable[[], Any]] = None,
        on_resume: Optional[Callable[[], Any]] = None,
        on_close_all: Optional[Callable[[], Any]] = None,
        allowed_user_ids: Optional[Set[str]] = None,
        api_base_url: str = "https://api.telegram.org",
        request_timeout: float = 10.0,
        poll_timeout: int = 20,
        poll_interval: float = 1.5,
        retry_backoff_sec: float = 0.75,
        user_store: Optional[UserStore] = None,
        users_db_path: Optional[Union[str, Path]] = None,
        bot_username: Optional[str] = None,
    ):
        raw_token = bot_token if bot_token is not None else os.getenv("TELEGRAM_BOT_TOKEN", "")
        raw_chat_id = chat_id if chat_id is not None else os.getenv("TELEGRAM_CHAT_ID", "")

        self.bot_token: str = str(raw_token).strip()
        self.chat_id: str = str(raw_chat_id).strip()
        self.enabled: bool = bool(self.bot_token and self.chat_id)
        raw_dash_url = dashboard_url if dashboard_url is not None else os.getenv("DASHBOARD_URL", "")
        self.dashboard_url: str = str(raw_dash_url or "").strip()

        if allowed_user_ids is not None:
            self.allowed_user_ids: Set[str] = {str(u).strip() for u in allowed_user_ids if str(u).strip()}
        else:
            raw_users = os.getenv("TELEGRAM_ALLOWED_USER_IDS", "").strip()
            self.allowed_user_ids = {u.strip() for u in raw_users.split(",") if u.strip()}

        self.db = db
        self.trade_manager = trade_manager
        self.accounts: List[Dict[str, Any]] = list(accounts) if accounts else []
        if self.accounts and self.db is None:
            self.db = self.accounts[0].get("db")
        if self.accounts and self.trade_manager is None:
            self.trade_manager = self.accounts[0].get("trade_manager")
        self.get_next_scan_fn = get_next_scan_fn
        self.get_health_fn = get_health_fn
        self.get_live_state_fn = get_live_state_fn
        self.on_pause = on_pause
        self.on_resume = on_resume
        self.on_close_all = on_close_all

        self.api_base_url = api_base_url.rstrip("/")
        self.request_timeout = float(request_timeout)
        self.poll_timeout = int(poll_timeout)
        self.poll_interval = float(poll_interval)
        self.retry_backoff_sec = float(retry_backoff_sec)
        self.close_all_timeout_sec = float(os.getenv("TELEGRAM_CLOSE_ALL_TIMEOUT_SEC", "20.0") or "20.0")

        # Multi-user RBAC store (`reports/users.db`)
        # Prefer live `getMe` over TELEGRAM_BOT_USERNAME env var (keep explicit constructor arg if provided).
        self._bot_username: Optional[str] = (
            str(bot_username).strip().lstrip("@") or None
            if bot_username is not None
            else None
        )
        self._env_bot_username: Optional[str] = (
            os.getenv("TELEGRAM_BOT_USERNAME", "").strip().lstrip("@") or None
        )
        self._synced_command_users: Set[int] = set()
        self.user_store: Optional[UserStore] = self._init_user_store(
            explicit_store=user_store,
            explicit_path=users_db_path,
        )

        # Раздельные HTTP-сессии для потокобезопасности (outbound alerts vs background polling)
        self._send_session = requests.Session()
        self._send_lock = threading.Lock()
        self._poll_session = requests.Session()

        self._stop_event = threading.Event()
        self._poll_thread: Optional[threading.Thread] = None
        self._update_offset: Optional[int] = self._load_persisted_offset()
        self._error_alert_last_sent: Dict[str, float] = {}
        self._error_alert_lock = threading.Lock()
        self._viewer_signal_dedup: Dict[Tuple[Any, ...], float] = {}
        self._viewer_signal_lock = threading.Lock()

        if not self.enabled:
            logger.info(
                "TelegramController запущен в offline/no-op режиме "
                "(TELEGRAM_BOT_TOKEN или TELEGRAM_CHAT_ID не заданы)."
            )

    def _init_user_store(
        self,
        explicit_store: Optional[UserStore],
        explicit_path: Optional[Union[str, Path]],
    ) -> Optional[UserStore]:
        if explicit_store is not None:
            sa_id = parse_telegram_id(self.chat_id)
            if sa_id is not None and sa_id > 0:
                explicit_store.ensure_super_admin(sa_id)
            return explicit_store

        resolved_path: Optional[Path] = None
        if explicit_path is not None and str(explicit_path).strip():
            resolved_path = Path(explicit_path)
        elif os.getenv("USERS_DB_PATH", "").strip():
            resolved_path = Path(os.getenv("USERS_DB_PATH", "").strip())
        elif self.db is not None and getattr(self.db, "db_path", None):
            resolved_path = Path(str(self.db.db_path)).resolve().parent / "users.db"
        elif os.getenv("REPORTS_DIR", "").strip():
            resolved_path = Path(os.getenv("REPORTS_DIR", "").strip()) / "users.db"
        elif self.enabled or self.chat_id:
            resolved_path = Path(__file__).resolve().parent / "reports" / "users.db"
        else:
            return None

        sa_id = parse_telegram_id(self.chat_id)
        store = UserStore(
            db_path=resolved_path,
            super_admin_id=sa_id if (sa_id is not None and sa_id > 0) else None,
            auto_seed_env=False,
        )
        if sa_id is None or sa_id <= 0:
            store.seed_from_env(chat_id=self.chat_id, allowed_user_ids=self.allowed_user_ids)
        return store

    def _mask_secrets(self, text: Any) -> str:
        s = str(text)
        if self.bot_token:
            s = s.replace(self.bot_token, "<REDACTED_TOKEN>")
        return s

    def _api_url(self, method: str) -> str:
        return f"{self.api_base_url}/bot{self.bot_token}/{method}"

    def _offset_state_key(self) -> str:
        if ":" in self.bot_token:
            bot_id = self.bot_token.split(":", 1)[0].strip()
            if bot_id:
                return f"tg_update_offset:{bot_id}"
        return "tg_update_offset"

    def _load_persisted_offset(self) -> Optional[int]:
        if self.db is not None and hasattr(self.db, "get_state"):
            try:
                raw = self.db.get_state(self._offset_state_key())
                if raw is not None and str(raw).strip().isdigit():
                    return int(str(raw).strip())
            except Exception as exc:
                logger.debug("Could not load %s: %s", self._offset_state_key(), exc)
        return None

    def _persist_offset(self, offset: int) -> None:
        self._update_offset = int(offset)
        if self.db is not None and hasattr(self.db, "set_state"):
            try:
                self.db.set_state(self._offset_state_key(), str(int(offset)))
            except Exception as exc:
                logger.debug("Could not persist %s: %s", self._offset_state_key(), exc)

    def _resolve_actor_id(
        self,
        chat_id: Union[str, int, None],
        user_id: Union[str, int, None] = None,
    ) -> Optional[int]:
        uid = parse_telegram_id(user_id)
        if uid is not None:
            return uid
        return parse_telegram_id(chat_id)

    def _get_actor(
        self,
        chat_id: Union[str, int, None],
        user_id: Union[str, int, None] = None,
        touch: bool = False,
        username: Optional[str] = None,
        first_name: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        actor_id = self._resolve_actor_id(chat_id=chat_id, user_id=user_id)
        if actor_id is None:
            return None
        if self.user_store is not None:
            user = self.user_store.get_user(actor_id)
            if user is None:
                return None
            if touch:
                updated = self.user_store.touch_user(actor_id, username=username, first_name=first_name)
                if updated is not None:
                    return updated
            return user
        # Fallback when running without UserStore (e.g., fully offline unit test)
        if self.chat_id and str(chat_id).strip() == self.chat_id:
            if not self.allowed_user_ids or (user_id is not None and str(user_id).strip() in self.allowed_user_ids):
                return {
                    "user_id": actor_id,
                    "username": username,
                    "first_name": first_name,
                    "role": ROLE_SUPER_ADMIN,
                    "permissions": get_effective_permissions({"role": ROLE_SUPER_ADMIN}),
                }
        return None

    def is_authorized(
        self,
        chat_id: Union[str, int, None],
        user_id: Union[str, int, None] = None,
    ) -> bool:
        """Check whether sender is a registered user in `users.db` (or legacy fallback)."""
        return self._get_actor(chat_id=chat_id, user_id=user_id, touch=False) is not None

    def get_bot_username(self) -> Optional[str]:
        """Resolve and cache the bot's Telegram username via `getMe`, falling back to TELEGRAM_BOT_USERNAME."""
        if self._bot_username:
            return self._bot_username
        env_fallback = os.getenv("TELEGRAM_BOT_USERNAME", "").strip().lstrip("@") or self._env_bot_username or None
        if not self.bot_token:
            return env_fallback
        url = self._api_url("getMe")
        try:
            with self._send_lock:
                resp = self._send_session.get(url, timeout=self.request_timeout)
            if not resp.ok:
                logger.warning(
                    "Telegram getMe failed HTTP %s: %s",
                    resp.status_code,
                    self._mask_secrets(resp.text[:200]),
                )
                return env_fallback
            data = resp.json()
            uname = ((data.get("result") or {}).get("username") or "").strip().lstrip("@")
            if uname:
                self._bot_username = uname
                return uname
        except Exception as exc:
            logger.warning("Telegram getMe error: %s", self._mask_secrets(exc))
        return env_fallback

    def get_command_reply_markup(
        self,
        text_or_command: str,
        chat_type: Optional[str] = None,
        chat_id: Optional[Union[str, int]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Возвращает inline-кнопку WebApp для /status и /start в приватных чатах, если задан DASHBOARD_URL."""
        if chat_type is not None and str(chat_type).strip().lower() != "private":
            return None
        parsed_cid = parse_telegram_id(chat_id)
        if parsed_cid is not None and parsed_cid < 0:
            return None
        url = (self.dashboard_url or os.getenv("DASHBOARD_URL", "")).strip()
        if not url:
            return None
        cleaned = (text_or_command or "").strip()
        if not cleaned:
            return None
        token = cleaned.split(maxsplit=1)[0]
        cmd = token.split("@")[0].lower()
        if cmd in ("/status", "/start"):
            return {
                "inline_keyboard": [
                    [{"text": "📊 Открыть дашборд", "web_app": {"url": url}}]
                ]
            }
        return None

    def sync_user_commands(self, user_id: Union[int, str]) -> bool:
        """
        Устанавливает персональное меню команд (`BotCommandScopeChat`) строго по
        эффективным правам пользователя из `users.db`.
        """
        if not self.bot_token:
            return False
        uid = parse_telegram_id(user_id)
        if uid is None:
            return False
        user = self.user_store.get_user(uid) if self.user_store is not None else None
        if user is None:
            return self.delete_user_commands(uid)

        commands = build_telegram_commands_for_user(user)
        url = self._api_url("setMyCommands")
        payload = {
            "commands": commands,
            "scope": {"type": "chat", "chat_id": uid},
        }
        max_attempts = 2
        for attempt in range(1, max_attempts + 1):
            try:
                with self._send_lock:
                    resp = self._send_session.post(url, json=payload, timeout=self.request_timeout)
                if not resp.ok:
                    if resp.status_code == 429 and attempt < max_attempts:
                        retry_after = 1.0
                        try:
                            retry_after = float(resp.json().get("parameters", {}).get("retry_after", 1.0))
                        except Exception:
                            pass
                        logger.warning(
                            "Telegram setMyCommands(chat=%s) rate-limited HTTP 429, retrying in %.2fs...",
                            uid,
                            retry_after,
                        )
                        time.sleep(min(max(0.1, retry_after), 5.0))
                        continue
                    logger.warning(
                        "Telegram setMyCommands(chat=%s) failed HTTP %s: %s",
                        uid,
                        resp.status_code,
                        self._mask_secrets(resp.text[:200]),
                    )
                    return False
                try:
                    data = resp.json()
                except Exception:
                    data = None
                if isinstance(data, dict) and data.get("ok") is False:
                    logger.warning(
                        "Telegram setMyCommands(chat=%s) rejected: %s",
                        uid,
                        self._mask_secrets(data.get("description") or resp.text[:200]),
                    )
                    return False
                self._synced_command_users.add(uid)
                return True
            except Exception as exc:
                logger.warning("Telegram setMyCommands(chat=%s) error: %s", uid, self._mask_secrets(exc))
                return False
        return False

    def delete_user_commands(self, user_id: Union[int, str]) -> bool:
        """Сбрасывает персональное меню команд для пользователя (`deleteMyCommands`)."""
        if not self.bot_token:
            return False
        uid = parse_telegram_id(user_id)
        if uid is None:
            return False
        self._synced_command_users.discard(uid)
        url = self._api_url("deleteMyCommands")
        payload = {"scope": {"type": "chat", "chat_id": uid}}
        try:
            with self._send_lock:
                resp = self._send_session.post(url, json=payload, timeout=self.request_timeout)
            if not resp.ok:
                logger.warning(
                    "Telegram deleteMyCommands(chat=%s) failed HTTP %s: %s",
                    uid,
                    resp.status_code,
                    self._mask_secrets(resp.text[:200]),
                )
                return False
            return True
        except Exception as exc:
            logger.warning("Telegram deleteMyCommands(chat=%s) error: %s", uid, self._mask_secrets(exc))
            return False

    def sync_all_user_commands(self, pace_sec: float = 0.05) -> int:
        """Синхронизирует персональные меню команд для всех пользователей из `users.db` с pacing."""
        if not self.bot_token or self.user_store is None:
            return 0
        users = self.user_store.list_users()
        synced = 0
        delay = max(0.0, float(pace_sec))
        for idx, user in enumerate(users):
            if self.sync_user_commands(user["user_id"]):
                synced += 1
            if delay > 0.0 and idx < len(users) - 1:
                time.sleep(delay)
        return synced

    def register_commands(self) -> bool:
        """
        Регистрирует минимальное глобальное меню команд (`start`, `help`) через `setMyCommands`
        и синхронизирует персональные меню (`BotCommandScopeChat`) для всех пользователей из `users.db`.
        Ошибки сети/API не роняют бота — логируются в WARNING.
        """
        if not self.bot_token:
            return False

        commands = [dict(c) for c in DEFAULT_BOT_COMMANDS]
        url = self._api_url("setMyCommands")
        ok = False
        try:
            with self._send_lock:
                resp = self._send_session.post(
                    url,
                    json={"commands": commands},
                    timeout=self.request_timeout,
                )
            if not resp.ok:
                logger.warning(
                    "Telegram setMyCommands failed HTTP %s: %s",
                    resp.status_code,
                    self._mask_secrets(resp.text[:200]),
                )
            else:
                try:
                    data = resp.json()
                except Exception:
                    data = None
                if isinstance(data, dict) and data.get("ok") is False:
                    logger.warning(
                        "Telegram setMyCommands rejected: %s",
                        self._mask_secrets(data.get("description") or resp.text[:200]),
                    )
                else:
                    logger.info("Telegram bot commands registered (%d default commands)", len(commands))
                    ok = True
        except Exception as exc:
            logger.warning("Telegram setMyCommands error: %s", self._mask_secrets(exc))

        if ok:
            self.sync_all_user_commands()
        return ok

    def _send_message_internal(
        self,
        text: str,
        parse_mode: Optional[str] = "HTML",
        reply_markup: Optional[Dict[str, Any]] = None,
        chat_id: Optional[Union[str, int]] = None,
    ) -> Tuple[bool, Optional[int]]:
        """
        Internal thread-safe sendMessage returning `(ok, message_id)` with HTML tag balancing,
        retries on 429/5xx, secret redaction in logs, and plain-text fallback on HTTP 400.
        """
        target_chat = str(chat_id).strip() if chat_id is not None else self.chat_id
        if not self.bot_token or not target_chat:
            logger.debug("Telegram disabled (no-op). Message skipped: %s", str(text)[:120])
            return (False, None)

        safe_text = _truncate_message(str(text), TELEGRAM_MAX_MESSAGE_LEN)
        payload: Dict[str, Any] = {
            "chat_id": target_chat,
            "text": safe_text,
            "disable_web_page_preview": True,
        }
        if parse_mode:
            payload["parse_mode"] = parse_mode
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup

        url = self._api_url("sendMessage")
        max_attempts = 3

        def _extract_msg_id(response: Any) -> Optional[int]:
            try:
                body = response.json()
                if isinstance(body, dict):
                    res = body.get("result")
                    if isinstance(res, dict) and res.get("message_id") is not None:
                        return int(res["message_id"])
            except Exception:
                pass
            return None

        with self._send_lock:
            for attempt in range(1, max_attempts + 1):
                try:
                    resp = self._send_session.post(url, json=payload, timeout=self.request_timeout)
                    if resp.ok:
                        return (True, _extract_msg_id(resp))

                    status = resp.status_code
                    # Автоматический fallback без reply_markup при BUTTON_TYPE_INVALID (например, web_app в группе)
                    if status == 400 and reply_markup is not None and "BUTTON_TYPE_INVALID" in (resp.text or "").upper():
                        logger.warning(
                            "Telegram HTTP 400 BUTTON_TYPE_INVALID (%s) — retrying without reply_markup.",
                            self._mask_secrets(resp.text[:200]),
                        )
                        no_kb_payload = {k: v for k, v in payload.items() if k != "reply_markup"}
                        fb_kb = self._send_session.post(url, json=no_kb_payload, timeout=self.request_timeout)
                        if fb_kb.ok:
                            return (True, _extract_msg_id(fb_kb))
                        if fb_kb.status_code == 400 and no_kb_payload.get("parse_mode"):
                            plain_no_kb = {
                                "chat_id": target_chat,
                                "text": _strip_html(safe_text)[:TELEGRAM_MAX_MESSAGE_LEN],
                                "disable_web_page_preview": True,
                            }
                            fb_plain = self._send_session.post(url, json=plain_no_kb, timeout=self.request_timeout)
                            if fb_plain.ok:
                                return (True, _extract_msg_id(fb_plain))
                        logger.error(
                            "Telegram fallback without reply_markup failed HTTP %s: %s",
                            fb_kb.status_code,
                            self._mask_secrets(fb_kb.text[:200]),
                        )
                        return (False, None)

                    # Автоматический fallback в plain-text, если Telegram отклонил HTML-разметку
                    if status == 400 and payload.get("parse_mode"):
                        logger.warning(
                            "Telegram HTTP 400 with parse_mode=%s (%s) — retrying as plain text.",
                            payload.get("parse_mode"),
                            self._mask_secrets(resp.text[:200]),
                        )
                        plain_payload: Dict[str, Any] = {
                            "chat_id": target_chat,
                            "text": _strip_html(safe_text)[:TELEGRAM_MAX_MESSAGE_LEN],
                            "disable_web_page_preview": True,
                        }
                        if reply_markup is not None:
                            plain_payload["reply_markup"] = reply_markup
                        fb = self._send_session.post(url, json=plain_payload, timeout=self.request_timeout)
                        if fb.ok:
                            return (True, _extract_msg_id(fb))
                        logger.error(
                            "Telegram plain-text fallback failed HTTP %s: %s",
                            fb.status_code,
                            self._mask_secrets(fb.text[:200]),
                        )
                        return (False, None)

                    is_transient = status == 429 or status >= 500
                    if is_transient and attempt < max_attempts:
                        retry_after = self.retry_backoff_sec * attempt
                        if status == 429:
                            try:
                                retry_after = float(
                                    resp.json().get("parameters", {}).get("retry_after", retry_after)
                                )
                            except Exception:
                                pass
                        logger.warning(
                            "Telegram sendMessage transient HTTP %s (attempt %d/%d), retrying in %.2fs...",
                            status,
                            attempt,
                            max_attempts,
                            retry_after,
                        )
                        time.sleep(min(retry_after, 5.0))
                        continue

                    if status == 403:
                        logger.warning(
                            "Telegram sendMessage forbidden (HTTP 403, user may have blocked bot): %s",
                            self._mask_secrets(resp.text[:300]),
                        )
                    else:
                        logger.error(
                            "Telegram sendMessage failed HTTP %s: %s",
                            status,
                            self._mask_secrets(resp.text[:300]),
                        )
                    return (False, None)
                except requests.RequestException as exc:
                    safe_err = self._mask_secrets(exc)
                    if attempt < max_attempts:
                        delay = self.retry_backoff_sec * attempt
                        logger.warning(
                            "Telegram sendMessage network error (attempt %d/%d): %s. Retrying in %.2fs...",
                            attempt,
                            max_attempts,
                            safe_err,
                            delay,
                        )
                        time.sleep(delay)
                    else:
                        logger.error(
                            "Telegram sendMessage failed after %d attempts: %s",
                            max_attempts,
                            safe_err,
                        )
                        return (False, None)

        return (False, None)

    def send_message(
        self,
        text: str,
        parse_mode: Optional[str] = "HTML",
        reply_markup: Optional[Dict[str, Any]] = None,
        chat_id: Optional[Union[str, int]] = None,
    ) -> bool:
        """
        Thread-safe sendMessage with HTML tag balancing, 2 retries on 429/5xx,
        secret redaction in logs, optional target `chat_id` and inline `reply_markup`,
        and automatic plain-text fallback on HTML 400 parse errors.
        """
        ok, _ = self._send_message_internal(
            text=text,
            parse_mode=parse_mode,
            reply_markup=reply_markup,
            chat_id=chat_id,
        )
        return ok

    def send_message_returning_id(
        self,
        text: str,
        parse_mode: Optional[str] = "HTML",
        reply_markup: Optional[Dict[str, Any]] = None,
        chat_id: Optional[Union[str, int]] = None,
    ) -> Optional[int]:
        """Send a Telegram message and return its `message_id` on success (or None)."""
        ok, msg_id = self._send_message_internal(
            text=text,
            parse_mode=parse_mode,
            reply_markup=reply_markup,
            chat_id=chat_id,
        )
        return msg_id if ok else None

    def answer_callback_query(
        self,
        callback_query_id: str,
        text: Optional[str] = None,
        show_alert: bool = False,
    ) -> bool:
        """Acknowledge an inline button press via Telegram Bot API `answerCallbackQuery`."""
        cb_id = str(callback_query_id or "").strip()
        if not self.bot_token or not cb_id:
            return False
        payload: Dict[str, Any] = {"callback_query_id": cb_id}
        if text:
            payload["text"] = str(text)[:200]
        if show_alert:
            payload["show_alert"] = True
        url = self._api_url("answerCallbackQuery")
        try:
            with self._send_lock:
                resp = self._send_session.post(url, json=payload, timeout=self.request_timeout)
            if not resp.ok:
                logger.warning(
                    "Telegram answerCallbackQuery failed HTTP %s: %s",
                    resp.status_code,
                    self._mask_secrets(resp.text[:200]),
                )
                return False
            return True
        except Exception as exc:
            logger.warning("Telegram answerCallbackQuery error: %s", self._mask_secrets(exc))
            return False

    def edit_message_text(
        self,
        chat_id: Union[str, int],
        message_id: int,
        text: str,
        parse_mode: Optional[str] = "HTML",
        reply_markup: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Edit an existing Telegram message text and inline keyboard via `editMessageText`."""
        if not self.bot_token:
            return False
        safe_text = _truncate_message(str(text), TELEGRAM_MAX_MESSAGE_LEN)
        payload: Dict[str, Any] = {
            "chat_id": str(chat_id).strip(),
            "message_id": int(message_id),
            "text": safe_text,
            "disable_web_page_preview": True,
        }
        if parse_mode:
            payload["parse_mode"] = parse_mode
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        url = self._api_url("editMessageText")
        try:
            with self._send_lock:
                resp = self._send_session.post(url, json=payload, timeout=self.request_timeout)
            if not resp.ok:
                logger.warning(
                    "Telegram editMessageText(chat=%s, msg=%s) failed HTTP %s: %s",
                    chat_id,
                    message_id,
                    resp.status_code,
                    self._mask_secrets(resp.text[:200]),
                )
                return False
            return True
        except Exception as exc:
            logger.warning(
                "Telegram editMessageText(chat=%s, msg=%s) error: %s",
                chat_id,
                message_id,
                self._mask_secrets(exc),
            )
            return False

    def send_tech_message(
        self,
        text: str,
        parse_mode: Optional[str] = "HTML",
        reply_markup: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Отправляет техническое/системное уведомление СТРОГО пользователям с `can_view_tech=True`.
        Обычные `viewer` без `can_view_tech` никогда не получают эти сообщения.
        """
        recipients: List[Union[int, str]] = []
        if self.user_store is not None:
            tech_users = self.user_store.get_users_with_permission("can_view_tech")
            recipients = [u["user_id"] for u in tech_users]
        if not recipients and self.chat_id:
            recipients = [self.chat_id]
        if not recipients:
            return False

        any_ok = False
        seen: Set[str] = set()
        for target in recipients:
            key = str(target).strip()
            if not key or key in seen:
                continue
            seen.add(key)
            if self.send_message(text, parse_mode=parse_mode, reply_markup=reply_markup, chat_id=target):
                any_ok = True
        return any_ok

    def send_error_alert(
        self,
        component: str,
        error: Any,
        context: str = "",
        cooldown_sec: float = 300.0,
    ) -> bool:
        """
        Отправляет пуш-уведомление об ошибке ТОЛЬКО пользователям с `can_view_tech=True`
        с дедупликацией (анти-спам).
        """
        safe_err = self._mask_secrets(error)
        dedup_key = f"{component}:{safe_err[:120]}"
        now_mono = time.monotonic()

        with self._error_alert_lock:
            last_ts = self._error_alert_last_sent.get(dedup_key)
            if last_ts is not None and (now_mono - last_ts) < max(0.0, float(cooldown_sec)):
                return False
            self._error_alert_last_sent[dedup_key] = now_mono

        now_utc = datetime.now(timezone.utc)
        now_msk = now_utc.astimezone(MSK_TZ)
        lines = [
            f"🚨 <b>ОШИБКА БОТА</b> | <code>{_esc(component)}</code>",
            f"🕒 Время: <code>{now_utc.strftime('%H:%M:%S UTC')} ({now_msk.strftime('%H:%M:%S МСК')})</code>",
            f"❌ <code>{_esc(safe_err[:900])}</code>",
        ]
        if context:
            lines.append(f"ℹ️ <i>{_esc(self._mask_secrets(context)[:400])}</i>")
        return self.send_tech_message("\n".join(lines), parse_mode="HTML")

    @staticmethod
    def format_event_alert(event: Dict[str, Any]) -> str:
        """
        Format a TradeManager event dict into an HTML-escaped concise Telegram alert.
        Supports: ORDER_PLACED, ORDER_FILLED, ORDER_CANCELLED,
                  BREAKEVEN_MOVED, POSITION_CLOSED, KILL_SWITCH, ORDER_ERROR, REVERSAL_CLOSE.
        """
        raw_type = str(
            event.get("type") or event.get("event_type") or event.get("event") or "EVENT"
        ).upper()
        data = event.get("data") if isinstance(event.get("data"), dict) else {}

        def pick(*keys: str, default: Any = None) -> Any:
            val = _extract_field(event, *keys, default=None)
            if val is not None:
                return val
            return _extract_field(data, *keys, default=default)

        raw_symbol = str(pick("symbol", "pair", "ticker", default=""))
        symbol = _esc(raw_symbol)
        side = _esc(str(pick("side", "action", "direction", default="")).upper())
        order_type = _esc(str(pick("order_type", "kind", default="")).upper())
        reason = _esc(pick("exit_reason", "close_reason", "reason", "error", "message", "detail", default=""))
        price = pick("exit_price", "close_price", "price", "entry_price", "fill_price", "limit_price")
        sl = pick("current_sl", "stop_loss", "sl", "new_sl")
        tp = pick("take_profit", "tp")
        lots = pick("lot_size", "lots", "volume", "size")
        pnl = pick("pnl_usd", "pnl", "realized_pnl", "daily_pnl")
        pnl_r = pick("pnl_r", "r_multiple", "r")
        commission = pick("commission")
        swap = pick("swap")

        if raw_type == "ORDER_PLACED":
            header = f"📝 <b>ORDER PLACED</b> | <b>{symbol}</b> {side}"
            if order_type:
                header += f" ({order_type})"
            lines = [header]
            if price is not None:
                lines.append(f"💰 Entry: <code>{_fmt_price(price, raw_symbol)}</code>")
            if sl is not None or tp is not None:
                lines.append(f"🛑 SL: <code>{_fmt_price(sl, raw_symbol)}</code> | 🎯 TP: <code>{_fmt_price(tp, raw_symbol)}</code>")
            if lots is not None:
                lines.append(f"📦 Lots: <code>{_as_float(lots):.2f}</code>")
            if reason:
                lines.append(f"ℹ️ <i>{reason}</i>")
            return "\n".join(lines)

        if raw_type == "ORDER_FILLED":
            icon = "🟢" if side in ("LONG", "BUY") else "🔴"
            lines = [f"{icon} <b>ORDER FILLED</b> | <b>{symbol}</b> {side}"]
            if price is not None:
                lines.append(f"💰 Fill: <code>{_fmt_price(price, raw_symbol)}</code>")
            if sl is not None or tp is not None:
                lines.append(f"🛑 SL: <code>{_fmt_price(sl, raw_symbol)}</code> | 🎯 TP: <code>{_fmt_price(tp, raw_symbol)}</code>")
            if lots is not None:
                lines.append(f"📦 Lots: <code>{_as_float(lots):.2f}</code>")
            if reason:
                lines.append(f"ℹ️ <i>{reason}</i>")
            return "\n".join(lines)

        if raw_type == "ORDER_CANCELLED":
            lines = [f"🚫 <b>ORDER CANCELLED</b> | <b>{symbol}</b> {side}".strip()]
            if price is not None:
                lines.append(f"💰 Price: <code>{_fmt_price(price, raw_symbol)}</code>")
            if reason:
                lines.append(f"📝 Причина: <i>{reason}</i>")
            return "\n".join(lines)

        if raw_type == "BREAKEVEN_MOVED":
            lines = [f"🛡 <b>BREAKEVEN MOVED</b> | <b>{symbol}</b> {side}".strip()]
            if sl is not None:
                lines.append(f"🔒 Новый SL: <code>{_fmt_price(sl, raw_symbol)}</code>")
            if price is not None:
                lines.append(f"📈 Текущая цена: <code>{_fmt_price(price, raw_symbol)}</code>")
            if reason:
                lines.append(f"ℹ️ <i>{reason}</i>")
            return "\n".join(lines)

        if raw_type in ("POSITION_CLOSED", "REVERSAL_CLOSE"):
            pnl_val = _as_float(pnl, 0.0)
            icon = "✅" if pnl_val >= 0 else "❌"
            lines = [f"{icon} <b>{_esc(raw_type)}</b> | <b>{symbol}</b> {side}".strip()]
            if price is not None:
                lines.append(f"💰 Close: <code>{_fmt_price(price, raw_symbol)}</code>")
            pnl_parts = []
            if pnl is not None:
                pnl_parts.append(f"<b>{pnl_val:+.2f}$</b>")
            if pnl_r is not None:
                pnl_parts.append(f"(<b>{_as_float(pnl_r):+.2f}R</b>)")
            if pnl_parts:
                lines.append("💵 PnL: " + " ".join(pnl_parts))
            if commission is not None or swap is not None:
                comm_v = _as_float(commission, 0.0)
                swap_v = _as_float(swap, 0.0)
                lines.append(f"💸 Комиссия: <code>{comm_v:+.2f}$</code> | Своп: <code>{swap_v:+.2f}$</code>")
            if reason:
                lines.append(f"📝 Причина: <i>{reason}</i>")
            return "\n".join(lines)

        if raw_type == "KILL_SWITCH":
            lines = ["🚨 <b>KILL-SWITCH ACTIVATED</b>"]
            if pnl is not None:
                lines.append(f"📉 Дневной PnL: <b>{_as_float(pnl):+.2f}</b>")
            if reason:
                lines.append(f"⚠️ <i>{reason}</i>")
            else:
                lines.append("⚠️ <i>Торговля автоматически приостановлена до следующего торгового дня.</i>")
            return "\n".join(lines)

        if raw_type == "ORDER_ERROR":
            lines = [f"🚨 <b>ORDER ERROR</b> | <b>{symbol}</b> {side}".strip()]
            if reason:
                lines.append(f"❌ <i>{reason}</i>")
            return "\n".join(lines)

        lines = [f"🔔 <b>{_esc(raw_type)}</b>"]
        if symbol:
            lines[0] += f" | <b>{symbol}</b>"
        if reason:
            lines.append(f"<i>{reason}</i>")
        return "\n".join(lines)

    def send_event_alert(self, event: Dict[str, Any], account_label: Optional[str] = None) -> bool:
        """Format and send a single event alert, optionally tagged with account label (e.g. [DEMO 1%])."""
        raw_type = str(
            event.get("type") or event.get("event_type") or event.get("event") or "EVENT"
        ).upper()
        msg = self.format_event_alert(event)
        if account_label:
            msg = f"🏷 <b>[{_esc(account_label)}]</b>\n{msg}"
        if raw_type in ("ORDER_ERROR", "KILL_SWITCH"):
            return self.send_tech_message(msg, parse_mode="HTML")
        return self.send_message(msg, parse_mode="HTML")

    def _should_send_viewer_signal(
        self,
        key: Tuple[Any, ...],
        ttl_sec: float,
        now_mono: Optional[float] = None,
    ) -> bool:
        now = time.monotonic() if now_mono is None else float(now_mono)
        prune_age = max(float(ttl_sec), 3600.0)
        with self._viewer_signal_lock:
            stale_keys = [k for k, ts in self._viewer_signal_dedup.items() if (now - ts) > prune_age]
            for k in stale_keys:
                self._viewer_signal_dedup.pop(k, None)
            last_ts = self._viewer_signal_dedup.get(key)
            if last_ts is not None and (now - last_ts) < float(ttl_sec):
                return False
            self._viewer_signal_dedup[key] = now
            return True

    def _get_viewer_recipients(self) -> Tuple[List[int], List[int]]:
        """
        Return `(signals_only_ids, account_viewer_ids)` strictly for users with `can_view_tech == False`.
        Admins, super_admins, and tech-enabled viewers are never included.
        """
        if self.user_store is None:
            return ([], [])
        signals_only: List[int] = []
        with_account: List[int] = []
        for u in self.user_store.list_users():
            perms = u.get("permissions") or get_effective_permissions(u)
            if perms.get("can_view_tech"):
                continue
            uid = int(u["user_id"])
            if perms.get("can_view_account"):
                with_account.append(uid)
            else:
                signals_only.append(uid)
        return (signals_only, with_account)

    def _deliver_to_viewer_group(self, user_ids: List[int], text: str) -> int:
        delivered = 0
        for uid in user_ids:
            try:
                ok = self.send_message(text, parse_mode="HTML", chat_id=uid)
                if ok:
                    delivered += 1
                else:
                    logger.warning("Viewer signal delivery returned False for user_id=%s", uid)
            except Exception as exc:
                logger.warning(
                    "Viewer signal delivery error for user_id=%s: %s",
                    uid,
                    self._mask_secrets(exc),
                )
        return delivered

    def broadcast_viewer_trade_open(
        self,
        symbol: str,
        direction: str,
        entry_price: Any,
        stop_loss: Any,
        take_profit: Any,
        account_label: Optional[str] = None,
        equity_usd: Optional[float] = None,
        dedup_key: Optional[str] = None,
    ) -> int:
        """
        Broadcast a clean trade-open signal to users with `can_view_tech=False`:
        - `can_view_account=False`: signals-only (no $, lots, broker, ticket), 15m dedup by (symbol, direction)
        - `can_view_account=True`: signals + clean account label & optional equity (no lots, broker, ticket),
          15m dedup by (account_label, symbol, direction)
        """
        signals_only_ids, account_viewer_ids = self._get_viewer_recipients()
        if not signals_only_ids and not account_viewer_ids:
            return 0

        display_sym, norm_sym = _normalize_viewer_symbol(symbol)
        norm_dir = str(direction or "").strip().upper() or "LONG"
        icon = "📉" if norm_dir in ("SHORT", "SELL") else "📈"

        entry_f = _as_float(entry_price, 0.0) if entry_price is not None else None
        sl_f = _as_float(stop_loss, 0.0) if stop_loss is not None else None
        tp_f = _as_float(take_profit, 0.0) if take_profit is not None else None
        rr_val: Optional[float] = None
        if entry_f is not None and sl_f is not None and tp_f is not None:
            risk_d = abs(entry_f - sl_f)
            reward_d = abs(tp_f - entry_f)
            if risk_d > 1e-12 and reward_d > 0.0:
                rr_val = reward_d / risk_d

        body_lines = [
            f"🎯 Вход: <code>{_fmt_price(entry_price, display_sym)}</code>",
            f"🛑 Стоп-лосс: <code>{_fmt_price(stop_loss, display_sym)}</code>",
            f"✅ Тейк-профит: <code>{_fmt_price(take_profit, display_sym)}</code>",
        ]
        if rr_val is not None:
            body_lines.append(f"⚖️ R:R ≈ <b>1 : {rr_val:.1f}</b>")

        sent_total = 0

        if signals_only_ids:
            sig_key = ("open", "signals", norm_sym, norm_dir)
            if self._should_send_viewer_signal(sig_key, VIEWER_OPEN_DEDUP_TTL_SEC):
                msg_signals = "\n".join([
                    f"{icon} <b>Сигнал Qweser | {_esc(display_sym)} — {_esc(norm_dir)}</b>",
                    "",
                    *body_lines,
                ])
                sent_total += self._deliver_to_viewer_group(signals_only_ids, msg_signals)

        if account_viewer_ids:
            clean_acc = _clean_viewer_account_label(account_label)
            acc_key = ("open", "account", clean_acc or "default", norm_sym, norm_dir)
            allow_acc = self._should_send_viewer_signal(acc_key, VIEWER_OPEN_DEDUP_TTL_SEC)
            if allow_acc and dedup_key:
                allow_acc = self._should_send_viewer_signal(
                    ("open_dk", "account", str(dedup_key)),
                    VIEWER_OPEN_DEDUP_TTL_SEC,
                )
            if allow_acc:
                acc_suffix = f" ({_esc(clean_acc)})" if clean_acc else ""
                acc_lines = [
                    f"{icon} <b>Сигнал Qweser | {_esc(display_sym)} — {_esc(norm_dir)}</b>{acc_suffix}",
                    "",
                    *body_lines,
                ]
                if equity_usd is not None:
                    acc_lines.append(f"💼 Эквити счёта: <code>${_as_float(equity_usd):,.2f}</code>")
                sent_total += self._deliver_to_viewer_group(account_viewer_ids, "\n".join(acc_lines))

        return sent_total

    def broadcast_viewer_trade_close(
        self,
        symbol: str,
        direction: str,
        close_price: Any,
        r_multiple: Optional[float] = None,
        pips: Optional[float] = None,
        pnl_usd: Optional[float] = None,
        equity_usd: Optional[float] = None,
        close_reason: Optional[str] = None,
        account_label: Optional[str] = None,
        dedup_key: Optional[str] = None,
    ) -> int:
        """
        Broadcast a clean trade-close card to users with `can_view_tech=False`:
        - `can_view_account=False`: R & pips only (no $, lots, commissions, broker, ticket), 5m dedup by (symbol, direction)
        - `can_view_account=True`: R, pips, net $ PnL & account equity (no commissions/swaps/tickets/broker),
          5m dedup by (account_label, symbol, direction)
        """
        signals_only_ids, account_viewer_ids = self._get_viewer_recipients()
        if not signals_only_ids and not account_viewer_ids:
            return 0

        display_sym, norm_sym = _normalize_viewer_symbol(symbol)
        norm_dir = str(direction or "").strip().upper() or "LONG"
        reason_ru = humanize_close_reason(close_reason)

        if r_multiple is not None:
            is_pos = _as_float(r_multiple) >= 0.0
        elif pips is not None:
            is_pos = _as_float(pips) >= 0.0
        elif pnl_usd is not None:
            is_pos = _as_float(pnl_usd) >= 0.0
        else:
            is_pos = True
        icon = "✅" if is_pos else "❌"

        if r_multiple is not None and pips is not None:
            r_pips_text = f"{_as_float(r_multiple):+.2f}R ({_as_float(pips):+.1f} п.)"
        elif r_multiple is not None:
            r_pips_text = f"{_as_float(r_multiple):+.2f}R"
        elif pips is not None:
            r_pips_text = f"{_as_float(pips):+.1f} п."
        else:
            r_pips_text = "—"

        exit_line = f"📍 Выход: <code>{_fmt_price(close_price, display_sym)}</code> ({_esc(reason_ru)})"
        sent_total = 0

        if signals_only_ids:
            sig_key = ("close", "signals", norm_sym, norm_dir)
            if self._should_send_viewer_signal(sig_key, VIEWER_CLOSE_DEDUP_TTL_SEC):
                msg_signals = "\n".join([
                    f"{icon} <b>Сделка закрыта | {_esc(display_sym)} — {_esc(norm_dir)}</b>",
                    "",
                    exit_line,
                    f"📊 Результат: <b>{_esc(r_pips_text)}</b>",
                ])
                sent_total += self._deliver_to_viewer_group(signals_only_ids, msg_signals)

        if account_viewer_ids:
            clean_acc = _clean_viewer_account_label(account_label)
            acc_key = ("close", "account", clean_acc or "default", norm_sym, norm_dir)
            allow_acc = self._should_send_viewer_signal(acc_key, VIEWER_CLOSE_DEDUP_TTL_SEC)
            if allow_acc and dedup_key:
                allow_acc = self._should_send_viewer_signal(
                    ("close_dk", "account", str(dedup_key)),
                    VIEWER_CLOSE_DEDUP_TTL_SEC,
                )
            if allow_acc:
                acc_suffix = f" ({_esc(clean_acc)})" if clean_acc else ""
                if pnl_usd is not None:
                    usd_str = _fmt_signed_usd(_as_float(pnl_usd))
                    res_text = f"{r_pips_text} | {usd_str}" if r_pips_text != "—" else usd_str
                else:
                    res_text = r_pips_text
                acc_lines = [
                    f"{icon} <b>Сделка закрыта | {_esc(display_sym)} — {_esc(norm_dir)}</b>{acc_suffix}",
                    "",
                    exit_line,
                    f"📊 Результат: <b>{_esc(res_text)}</b>",
                ]
                if equity_usd is not None:
                    acc_lines.append(f"💼 Эквити счёта: <code>${_as_float(equity_usd):,.2f}</code>")
                sent_total += self._deliver_to_viewer_group(account_viewer_ids, "\n".join(acc_lines))

        return sent_total

    def _select_target_accounts(self, arg: str = "") -> List[Dict[str, Any]]:
        """Возвращает список целевых аккаунтов (все или один по имени/метке)."""
        if not self.accounts:
            return []
        q = (arg or "").strip().lower()
        if not q:
            return list(self.accounts)
        matched = [
            a for a in self.accounts
            if q == str(a.get("name", "")).lower() or q in str(a.get("label", "")).lower()
        ]
        return matched

    @staticmethod
    def _is_blocking_broker(broker: Any) -> bool:
        if broker is None:
            return False
        return (
            hasattr(broker, "get_cached_account_info")
            or hasattr(broker, "get_cached_live_positions")
            or hasattr(broker, "_connected")
            or hasattr(broker, "_mt5")
        )

    def _get_nonblocking_status_snapshot(
        self,
        db_obj: Any,
        tm_obj: Any,
        live_entry: Optional[Dict[str, Any]] = None,
        bridge_degraded: bool = False,
    ) -> Dict[str, Any]:
        """
        Build a status snapshot without blocking the polling thread on live RPyC calls
        whenever fresh live_state data exists or the bridge is degraded.
        """
        live = live_entry if isinstance(live_entry, dict) else {}
        broker = getattr(tm_obj, "broker", None) if tm_obj is not None else None
        is_bridge_broker = self._is_blocking_broker(broker)
        broker_disconnected = getattr(broker, "_connected", True) is False if broker is not None else False
        effective_degraded = bool(bridge_degraded or broker_disconnected)

        # Decide whether calling live tm_obj.get_status() is safe & needed
        skip_live_tm = (
            tm_obj is None
            or (is_bridge_broker and (effective_degraded or bool(live)))
            or (hasattr(tm_obj, "_manual_paused") and (effective_degraded or bool(live)))
            or (effective_degraded and db_obj is not None and bool(live) and not hasattr(broker, "_quote_provider"))
        )
        if not skip_live_tm:
            return self._get_status_snapshot_for(db_obj, tm_obj)

        snapshot: Dict[str, Any] = {}
        if live:
            if live.get("balance") is not None:
                snapshot["balance"] = live.get("balance")
            if live.get("equity") is not None:
                snapshot["equity"] = live.get("equity")
            if live.get("floating_pnl") is not None:
                snapshot["floating_pnl"] = live.get("floating_pnl")
            if isinstance(live.get("open_positions"), list):
                snapshot["open_positions_count"] = len(live.get("open_positions") or [])

        # Zero-RPyC in-memory cache from MT5Broker if available
        if broker is not None and callable(getattr(broker, "get_cached_account_info", None)):
            try:
                cached = broker.get_cached_account_info()
                if isinstance(cached, dict):
                    snapshot.setdefault("balance", cached.get("balance"))
                    snapshot.setdefault("equity", cached.get("equity"))
                    snapshot.setdefault("floating_pnl", cached.get("floating_pnl"))
            except Exception:
                pass

        # Fast local SQLite read-only state (account_state, pending orders, open positions)
        if db_obj is not None:
            if hasattr(db_obj, "get_account_state"):
                try:
                    acc = db_obj.get_account_state()
                    if isinstance(acc, dict):
                        snapshot.setdefault("balance", acc.get("balance"))
                        snapshot.setdefault("daily_pnl", acc.get("daily_pnl"))
                        snapshot.setdefault("consecutive_losses", acc.get("consecutive_losses"))
                        if "paused" not in snapshot and "is_paused" in acc:
                            snapshot["paused"] = bool(acc["is_paused"])
                        if "kill_switch" not in snapshot and acc.get("pause_reason"):
                            pr = str(acc.get("pause_reason", "")).lower()
                            if "kill" in pr or "loss" in pr or "drawdown" in pr:
                                snapshot["kill_switch"] = True
                            snapshot.setdefault("pause_reason", acc.get("pause_reason"))
                except Exception:
                    pass
            if "open_positions_count" not in snapshot and hasattr(db_obj, "get_open_positions"):
                try:
                    snapshot["open_positions_count"] = len(db_obj.get_open_positions() or [])
                except Exception:
                    pass
            if "pending_orders_count" not in snapshot and hasattr(db_obj, "get_pending_orders"):
                try:
                    snapshot["pending_orders_count"] = len(db_obj.get_pending_orders() or [])
                except Exception:
                    pass
            if "paused" not in snapshot and hasattr(db_obj, "get_state"):
                try:
                    raw = db_obj.get_state("paused", "0")
                    snapshot["paused"] = str(raw).lower() in ("1", "true", "yes")
                except Exception:
                    pass
            if "kill_switch" not in snapshot and hasattr(db_obj, "get_state"):
                try:
                    raw = db_obj.get_state("kill_switch_active", "0")
                    snapshot["kill_switch"] = str(raw).lower() in ("1", "true", "yes")
                except Exception:
                    pass

        # Non-blocking local flags on TradeManager
        if tm_obj is not None:
            if getattr(tm_obj, "_manual_paused", False):
                snapshot["paused"] = True
            elif "paused" not in snapshot and hasattr(tm_obj, "is_paused"):
                val = tm_obj.is_paused
                snapshot["paused"] = val() if callable(val) else bool(val)
            if "kill_switch" not in snapshot:
                for attr in ("kill_switch_active", "is_kill_switch_active"):
                    if hasattr(tm_obj, attr):
                        val = getattr(tm_obj, attr)
                        snapshot["kill_switch"] = val() if callable(val) else bool(val)
                        break

        return snapshot

    def _get_status_snapshot_for(self, db_obj: Any, tm_obj: Any) -> Dict[str, Any]:
        old_db, old_tm = self.db, self.trade_manager
        try:
            self.db, self.trade_manager = db_obj, tm_obj
            return self._get_status_snapshot()
        finally:
            self.db, self.trade_manager = old_db, old_tm

    # ------------------------------------------------------------------
    # Command Handlers (decoupled from network for easy offline testing)
    # ------------------------------------------------------------------

    def _get_status_snapshot(self) -> Dict[str, Any]:
        snapshot: Dict[str, Any] = {}
        if self.trade_manager is not None and hasattr(self.trade_manager, "get_status"):
            try:
                res = self.trade_manager.get_status()
                if isinstance(res, dict):
                    snapshot.update(res)
            except Exception as exc:
                logger.warning("trade_manager.get_status() failed: %s", exc)

        # Нормализуем ключи TradeManager (is_paused -> paused, kill_switch_active -> kill_switch)
        if "paused" not in snapshot and "is_paused" in snapshot:
            snapshot["paused"] = bool(snapshot["is_paused"])
        if "kill_switch" not in snapshot and "kill_switch_active" in snapshot:
            snapshot["kill_switch"] = bool(snapshot["kill_switch_active"])

        if "balance" not in snapshot or "equity" not in snapshot:
            if self.trade_manager is not None and hasattr(self.trade_manager, "broker"):
                broker = getattr(self.trade_manager, "broker", None)
                if broker is not None and hasattr(broker, "get_account_info"):
                    try:
                        info = broker.get_account_info()
                        if isinstance(info, dict):
                            snapshot.setdefault("balance", info.get("balance"))
                            snapshot.setdefault("equity", info.get("equity"))
                    except Exception:
                        pass
                elif broker is not None and hasattr(broker, "balance"):
                    snapshot.setdefault("balance", getattr(broker, "balance"))

        if "balance" not in snapshot and self.db is not None:
            if hasattr(self.db, "get_account_state"):
                try:
                    acc = self.db.get_account_state()
                    if isinstance(acc, dict):
                        snapshot.setdefault("balance", acc.get("balance"))
                        snapshot.setdefault("daily_pnl", acc.get("daily_pnl"))
                        snapshot.setdefault("consecutive_losses", acc.get("consecutive_losses"))
                        if "paused" not in snapshot and "is_paused" in acc:
                            snapshot["paused"] = bool(acc["is_paused"])
                        if "kill_switch" not in snapshot and acc.get("pause_reason"):
                            pr = str(acc.get("pause_reason", "")).lower()
                            if "kill" in pr or "loss" in pr or "drawdown" in pr:
                                snapshot["kill_switch"] = True
                            snapshot.setdefault("pause_reason", acc.get("pause_reason"))
                except Exception:
                    pass

        if "paused" not in snapshot:
            if self.trade_manager is not None and hasattr(self.trade_manager, "is_paused"):
                val = self.trade_manager.is_paused
                snapshot["paused"] = val() if callable(val) else bool(val)
            elif self.db is not None and hasattr(self.db, "get_state"):
                try:
                    raw = self.db.get_state("paused", "0")
                    snapshot["paused"] = str(raw).lower() in ("1", "true", "yes")
                except Exception:
                    pass

        if "kill_switch" not in snapshot:
            if self.trade_manager is not None:
                for attr in ("kill_switch_active", "is_kill_switch_active"):
                    if hasattr(self.trade_manager, attr):
                        val = getattr(self.trade_manager, attr)
                        snapshot["kill_switch"] = val() if callable(val) else bool(val)
                        break
            if "kill_switch" not in snapshot and self.db is not None and hasattr(self.db, "get_state"):
                try:
                    raw = self.db.get_state("kill_switch_active", "0")
                    snapshot["kill_switch"] = str(raw).lower() in ("1", "true", "yes")
                except Exception:
                    pass

        return snapshot

    @staticmethod
    def _format_age_str(iso_ts: Optional[str], now_utc: datetime) -> str:
        if not iso_ts or not isinstance(iso_ts, str):
            return "—"
        raw = iso_ts.strip()
        if not raw:
            return "—"
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            else:
                dt = dt.astimezone(timezone.utc)
            age_s = max(0, int((now_utc - dt).total_seconds()))
            if age_s < 60:
                return f"{age_s}с назад"
            if age_s < 3600:
                return f"{age_s // 60}м {age_s % 60}с назад"
            return dt.strftime("%m-%d %H:%M UTC")
        except ValueError:
            return raw

    def _get_live_state_safe(self) -> Dict[str, Any]:
        if self.get_live_state_fn is not None:
            try:
                res = self.get_live_state_fn()
                if isinstance(res, dict):
                    return res
            except Exception as exc:
                logger.debug("get_live_state_fn failed: %s", exc)
        return {}

    def _get_last_scan_line(self, live_state: Dict[str, Any]) -> str:
        last_scan = live_state.get("last_scan") if isinstance(live_state.get("last_scan"), dict) else None
        if last_scan is None:
            dbs_to_check = [a.get("db") for a in self.accounts] if self.accounts else [self.db]
            for d in dbs_to_check:
                if d is not None and callable(getattr(d, "get_latest_scan_run", None)):
                    try:
                        row = d.get_latest_scan_run()
                        if isinstance(row, dict):
                            last_scan = row
                            break
                    except Exception:
                        pass
        if not last_scan:
            return "📡 Последний скан: <code>—</code>"
        ts = str(last_scan.get("timestamp_utc") or "—")
        if "T" in ts:
            ts = ts.replace("T", " ")[:19] + " UTC"
        src = str(last_scan.get("source") or "modal").upper()
        st = str(last_scan.get("status") or "ok").lower()
        st_icon = "✅" if st == "ok" else ("⏭" if st == "skipped" else "❌")
        opened = int(last_scan.get("orders_opened") or 0)
        return f"📡 Последний скан ({_esc(src)}): {st_icon} <b>{_esc(st)}</b> | <code>{_esc(ts)}</code> | ордеров: <b>{opened}</b>"

    def _collect_signal_only_positions(self, live_state: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], bool]:
        """
        Non-blocking collection of deduplicated active & pending signals plus paused state
        for `can_view_account == False` viewers (zero RPyC calls, zero $, zero lots).
        """
        live_accounts = live_state.get("accounts") if isinstance(live_state.get("accounts"), dict) else {}
        open_items: List[Dict[str, Any]] = []
        pending_items: List[Dict[str, Any]] = []
        seen_open: Set[Tuple[str, str]] = set()
        seen_pending: Set[Tuple[str, str]] = set()
        any_paused = False
        any_active = False

        if len(self.accounts) > 1:
            sources: List[Tuple[str, Any, Any, Dict[str, Any]]] = []
            for acc in self.accounts:
                acc_name = str(acc.get("name") or "")
                le = live_accounts.get(acc_name) if isinstance(live_accounts.get(acc_name), dict) else {}
                sources.append((acc_name, acc.get("db"), acc.get("trade_manager"), le))
        else:
            single_le = next(iter(live_accounts.values()), {}) if live_accounts else {}
            if not isinstance(single_le, dict):
                single_le = {}
            sources = [("primary", self.db, self.trade_manager, single_le)]

        for _, db_obj, tm_obj, le in sources:
            bridge_st = str(le.get("status") or "ok").lower()
            snap = self._get_nonblocking_status_snapshot(
                db_obj,
                tm_obj,
                live_entry=le,
                bridge_degraded=(bridge_st != "ok"),
            )
            paused = bool(snap.get("paused", snap.get("is_paused", False)))
            kill_switch = bool(snap.get("kill_switch", snap.get("kill_switch_active", False)))
            if paused or kill_switch:
                any_paused = True
            else:
                any_active = True

            raw_open: List[Any] = []
            if isinstance(le.get("open_positions"), list):
                raw_open = list(le.get("open_positions") or [])
            elif db_obj is not None and hasattr(db_obj, "get_open_positions"):
                try:
                    raw_open = list(db_obj.get_open_positions() or [])
                except Exception:
                    raw_open = []

            for pos in raw_open:
                raw_sym = str(_extract_field(pos, "symbol", "pair", "ticker", default="?"))
                disp_sym, norm_sym = _normalize_viewer_symbol(raw_sym)
                side = str(_extract_field(pos, "direction", "side", "action", default="")).upper()
                key = (norm_sym, side)
                if key in seen_open:
                    continue
                seen_open.add(key)
                entry = _extract_field(pos, "entry_price", "open_price", "price")
                cur_px = _extract_field(pos, "current_price", "mark_price")
                sl = _extract_field(pos, "current_sl", "stop_loss", "sl")
                tp = _extract_field(pos, "take_profit", "tp")
                upnl_r = _extract_field(pos, "floating_pnl_r")
                if upnl_r is None:
                    upnl = _extract_field(pos, "unrealized_pnl", "floating_pnl_usd", "floating_pnl", "pnl_usd", "pnl")
                    risk_amt = _as_float(_extract_field(pos, "risk_amount", default=0.0))
                    if upnl is not None and risk_amt > 1e-6:
                        upnl_r = _as_float(upnl) / risk_amt
                pips = _calc_position_pips(raw_sym, side, entry, cur_px)
                open_items.append({
                    "symbol": disp_sym,
                    "direction": side,
                    "entry_price": entry,
                    "current_price": cur_px,
                    "sl": sl,
                    "tp": tp,
                    "r": upnl_r,
                    "pips": pips,
                    "be": bool(_extract_field(pos, "breakeven_moved", default=False)),
                })

            if db_obj is not None and hasattr(db_obj, "get_pending_orders"):
                try:
                    raw_pending = list(db_obj.get_pending_orders() or [])
                except Exception:
                    raw_pending = []
                for order in raw_pending:
                    raw_sym = str(_extract_field(order, "symbol", "pair", "ticker", default="?"))
                    disp_sym, norm_sym = _normalize_viewer_symbol(raw_sym)
                    side = str(_extract_field(order, "direction", "side", "action", default="")).upper()
                    key = (norm_sym, side)
                    if key in seen_pending:
                        continue
                    seen_pending.add(key)
                    pending_items.append({
                        "symbol": disp_sym,
                        "direction": side,
                        "entry_price": _extract_field(order, "entry_price", "limit_price", "price"),
                        "sl": _extract_field(order, "stop_loss", "sl"),
                        "tp": _extract_field(order, "take_profit", "tp"),
                    })

        is_paused = any_paused and not any_active
        return open_items, pending_items, is_paused

    @staticmethod
    def _format_signal_only_item_line(item: Dict[str, Any]) -> str:
        sym = str(item.get("symbol") or "?")
        side = str(item.get("direction") or "").upper()
        entry = item.get("entry_price")
        cur_px = item.get("current_price")
        sl = item.get("sl")
        tp = item.get("tp")
        r_val = item.get("r")
        pips_val = item.get("pips")
        be_tag = " 🛡BE" if item.get("be") else ""

        price_part = (
            f"<code>{_fmt_price(entry, sym)}</code> → <code>{_fmt_price(cur_px, sym)}</code>"
            if cur_px is not None
            else f"<code>{_fmt_price(entry, sym)}</code>"
        )
        res_parts: List[str] = []
        if r_val is not None:
            res_parts.append(f"{_as_float(r_val):+.2f}R")
        if pips_val is not None:
            res_parts.append(f"{_as_float(pips_val):+.1f} п.")
        res_suffix = f" | <b>{_esc(' / '.join(res_parts))}</b>" if res_parts else ""
        return (
            f"• <b>{_esc(sym)}</b> {_esc(side)}{be_tag} @ {price_part} "
            f"| SL: <code>{_fmt_price(sl, sym)}</code> | TP: <code>{_fmt_price(tp, sym)}</code>{res_suffix}"
        )

    def _cmd_status(
        self,
        arg: str = "",
        can_view_tech: bool = True,
        can_view_account: bool = True,
    ) -> str:
        now_utc = datetime.now(timezone.utc)
        session_name = get_market_session(now_utc)
        live_state = self._get_live_state_safe()
        live_accounts = live_state.get("accounts") if isinstance(live_state.get("accounts"), dict) else {}

        if not can_view_tech and not can_view_account:
            open_signals, _, is_paused = self._collect_signal_only_positions(live_state)
            trade_status = "⏸ На паузе" if is_paused else "🟢 Активен"
            lines = [
                "📡 <b>Qweser — Статус сигналов</b>",
                f"Состояние бота: <b>{trade_status}</b>",
            ]
            if open_signals:
                lines.append(f"\n<b>Активные сигналы ({len(open_signals)}):</b>")
                for item in open_signals:
                    lines.append(self._format_signal_only_item_line(item))
            else:
                lines.append("\nАктивных сигналов сейчас нет.")
            return "\n".join(lines)

        next_scan_str = "N/A"
        if can_view_tech and self.get_next_scan_fn is not None:
            try:
                next_dt = self.get_next_scan_fn()
                if isinstance(next_dt, datetime):
                    if next_dt.tzinfo is None:
                        next_dt = next_dt.replace(tzinfo=timezone.utc)
                    else:
                        next_dt = next_dt.astimezone(timezone.utc)
                    next_msk = next_dt.astimezone(MSK_TZ)
                    next_scan_str = (
                        f"{next_dt.strftime('%Y-%m-%d %H:%M:%S UTC')} "
                        f"({next_msk.strftime('%H:%M:%S МСК')})"
                    )
            except Exception as exc:
                logger.warning("get_next_scan_fn failed: %s", exc)

        last_scan_line = self._get_last_scan_line(live_state) if can_view_tech else ""

        if len(self.accounts) > 1:
            targets = self._select_target_accounts(arg)
            if not targets:
                return f"❓ Аккаунт <code>{_esc(arg)}</code> не найден."

            if not can_view_tech:
                lines = [
                    "📊 <b>Qweser — Статус счетов</b>",
                ]
                for acc in targets:
                    acc_name = str(acc.get("name") or "")
                    label = str(acc.get("label") or acc_name or "ACCOUNT")
                    live_entry = live_accounts.get(acc_name) if isinstance(live_accounts.get(acc_name), dict) else {}
                    bridge_st = str(
                        live_entry.get("status")
                        or acc.get("tick_status")
                        or ("ok" if acc.get("status", "available") == "available" else "degraded")
                    ).lower()
                    snap = self._get_nonblocking_status_snapshot(
                        acc.get("db"),
                        acc.get("trade_manager"),
                        live_entry=live_entry,
                        bridge_degraded=(bridge_st != "ok"),
                    )
                    balance = live_entry.get("balance") if live_entry.get("balance") is not None else snap.get("balance")
                    equity = live_entry.get("equity") if live_entry.get("equity") is not None else snap.get("equity")
                    fpnl = live_entry.get("floating_pnl")
                    if fpnl is None and balance is not None and equity is not None:
                        fpnl = _as_float(equity) - _as_float(balance)
                    daily_pnl = snap.get("daily_pnl")
                    paused = bool(snap.get("paused", snap.get("is_paused", False)))
                    kill_switch = bool(snap.get("kill_switch", snap.get("kill_switch_active", False)))
                    trade_status = "⏸ На паузе" if (paused or kill_switch) else "🟢 Торговля активна"
                    bal_s = f"${_as_float(balance):,.2f}" if balance is not None else "N/A"
                    eq_s = f"${_as_float(equity):,.2f}" if equity is not None else "N/A"
                    fpnl_s = f"{_as_float(fpnl):+.2f}$" if fpnl is not None else "—"
                    dpnl_s = f" | День: <code>{_as_float(daily_pnl):+.2f}$</code>" if daily_pnl is not None else ""
                    open_cnt = (
                        len(live_entry.get("open_positions") or [])
                        if "open_positions" in live_entry
                        else int(snap.get("open_positions_count") or 0)
                    )
                    pend_cnt = int(snap.get("pending_orders_count") or 0)
                    lines.append(
                        f"\n🏷 <b>[{_esc(label)}]</b> — <b>{trade_status}</b>\n"
                        f"  💰 Баланс: <code>{_esc(bal_s)}</code> | Эквити: <code>{_esc(eq_s)}</code>\n"
                        f"  📊 Плавающий PnL: <b>{_esc(fpnl_s)}</b>{dpnl_s}\n"
                        f"  📂 Открытых позиций: <b>{open_cnt}</b> | Ордеров: <b>{pend_cnt}</b>"
                    )
                return "\n".join(lines)

            lines = [
                "🤖 <b>Qweser Dual-Demo Bot — Статус</b>",
                f"🌍 Сессия: <b>{_esc(session_name)}</b>",
            ]
            for acc in targets:
                acc_name = str(acc.get("name") or "")
                label = str(acc.get("label") or acc_name or "ACCOUNT")
                risk_pct = acc.get("risk_pct")
                live_entry = live_accounts.get(acc_name) if isinstance(live_accounts.get(acc_name), dict) else {}
                bridge_st = str(
                    live_entry.get("status")
                    or acc.get("tick_status")
                    or ("ok" if acc.get("status", "available") == "available" else "degraded")
                ).lower()
                bridge_icon = "🟢" if bridge_st == "ok" else "⚠️"
                last_tick_iso = live_entry.get("last_tick_utc") or acc.get("last_tick_utc")
                tick_fresh = self._format_age_str(last_tick_iso, now_utc)

                snap = self._get_nonblocking_status_snapshot(
                    acc.get("db"),
                    acc.get("trade_manager"),
                    live_entry=live_entry,
                    bridge_degraded=(bridge_st != "ok"),
                )
                balance = live_entry.get("balance") if live_entry.get("balance") is not None else snap.get("balance")
                equity = live_entry.get("equity") if live_entry.get("equity") is not None else snap.get("equity")
                fpnl = live_entry.get("floating_pnl")
                if fpnl is None and balance is not None and equity is not None:
                    fpnl = _as_float(equity) - _as_float(balance)
                daily_pnl = snap.get("daily_pnl")
                paused = bool(snap.get("paused", snap.get("is_paused", False)))
                kill_switch = bool(snap.get("kill_switch", snap.get("kill_switch_active", False)))
                state_parts = [f"{bridge_icon} {bridge_st}"]
                if kill_switch:
                    state_parts.append("🚨 KILL-SWITCH")
                elif paused:
                    state_parts.append("⏸ PAUSED")
                bal_s = f"${_as_float(balance):,.2f}" if balance is not None else "N/A"
                eq_s = f"${_as_float(equity):,.2f}" if equity is not None else "N/A"
                fpnl_s = f"{_as_float(fpnl):+.2f}$" if fpnl is not None else "—"
                dpnl_s = f" | День: <code>{_as_float(daily_pnl):+.2f}$</code>" if daily_pnl is not None else ""
                open_cnt = (
                    len(live_entry.get("open_positions") or [])
                    if "open_positions" in live_entry
                    else int(snap.get("open_positions_count") or 0)
                )
                pend_cnt = int(snap.get("pending_orders_count") or 0)
                risk_tag = f" ({float(risk_pct):g}%)" if risk_pct is not None else ""
                lines.append(
                    f"\n🏷 <b>[{_esc(label)}]</b>{_esc(risk_tag)} — <b>{_esc(' | '.join(state_parts))}</b>\n"
                    f"  ⏱ Тик: <code>{_esc(tick_fresh)}</code> | Позиции: <b>{open_cnt}</b> | Лимитки: <b>{pend_cnt}</b>\n"
                    f"  💰 Баланс: <code>{_esc(bal_s)}</code> | Эквити: <code>{_esc(eq_s)}</code>\n"
                    f"  📊 Плавающий PnL: <b>{_esc(fpnl_s)}</b>{dpnl_s}"
                )
            lines.append(f"\n{last_scan_line}")
            lines.append(f"🕒 Следующий AI-скан: <code>{_esc(next_scan_str)}</code>")
            return "\n".join(lines)

        single_live: Dict[str, Any] = {}
        if live_accounts:
            single_live = next(iter(live_accounts.values()), {})
        single_bridge_st = str(single_live.get("status") or "ok").lower()
        snap = self._get_nonblocking_status_snapshot(
            self.db,
            self.trade_manager,
            live_entry=single_live,
            bridge_degraded=(single_bridge_st != "ok"),
        )

        balance = single_live.get("balance") if single_live.get("balance") is not None else snap.get("balance")
        equity = single_live.get("equity") if single_live.get("equity") is not None else snap.get("equity")
        fpnl = single_live.get("floating_pnl")
        if fpnl is None and balance is not None and equity is not None:
            fpnl = _as_float(equity) - _as_float(balance)
        daily_pnl = snap.get("daily_pnl")
        paused = bool(snap.get("paused", snap.get("is_paused", False)))
        kill_switch = bool(snap.get("kill_switch", snap.get("kill_switch_active", False)))
        pause_reason = snap.get("pause_reason") or snap.get("kill_switch_reason")
        open_cnt = (
            len(single_live.get("open_positions") or [])
            if "open_positions" in single_live
            else snap.get("open_positions_count")
        )
        pend_cnt = snap.get("pending_orders_count")

        balance_str = f"${_as_float(balance):,.2f}" if balance is not None else "N/A"
        equity_str = f" | Эквити: <code>${_as_float(equity):,.2f}</code>" if equity is not None else ""
        fpnl_str = f"{_as_float(fpnl):+.2f}$" if fpnl is not None else "—"
        daily_pnl_str = f"{_as_float(daily_pnl):+.2f}$" if daily_pnl is not None else "N/A"

        if not can_view_tech:
            trade_status = "⏸ На паузе" if (paused or kill_switch) else "🟢 Торговля активна"
            lines = [
                "📊 <b>Qweser — Статус</b>",
                f"Состояние: <b>{trade_status}</b>",
                f"💰 Баланс: <code>{_esc(balance_str)}</code>{equity_str}",
                f"📊 Плавающий PnL: <b>{_esc(fpnl_str)}</b> | Дневной PnL: <code>{_esc(daily_pnl_str)}</code>",
            ]
            if open_cnt is not None or pend_cnt is not None:
                lines.append(f"📂 Открытых позиций: <b>{int(open_cnt or 0)}</b> | Ордеров: <b>{int(pend_cnt or 0)}</b>")
            return "\n".join(lines)

        bridge_st = str(single_live.get("status") or "ok").lower()
        bridge_icon = "🟢" if bridge_st == "ok" else "⚠️"
        tick_fresh = self._format_age_str(single_live.get("last_tick_utc"), now_utc)

        state_parts = [f"{bridge_icon} {bridge_st}"]
        if kill_switch:
            state_parts.append("🚨 KILL-SWITCH")
        elif paused:
            state_parts.append("⏸ PAUSED")
        else:
            state_parts.append("ACTIVE")

        lines = [
            "🤖 <b>Qweser Autonomous Bot — Статус</b>",
            f"⚙️ Мост/Режим: <b>{_esc(' | '.join(state_parts))}</b> | Тик: <code>{_esc(tick_fresh)}</code>",
        ]
        if pause_reason and (paused or kill_switch):
            lines.append(f"⚠️ Причина: <i>{_esc(pause_reason)}</i>")
        lines.extend([
            f"🌍 Сессия: <b>{_esc(session_name)}</b>",
            f"💰 Баланс: <code>{_esc(balance_str)}</code>{equity_str}",
            f"📊 Плавающий PnL: <b>{_esc(fpnl_str)}</b> | Дневной PnL: <code>{_esc(daily_pnl_str)}</code>",
        ])
        if open_cnt is not None or pend_cnt is not None:
            lines.append(f"📂 Позиции: <b>{int(open_cnt or 0)}</b> | Лимитки: <b>{int(pend_cnt or 0)}</b>")
        lines.append(last_scan_line)
        lines.append(f"🕒 Следующий AI-скан: <code>{_esc(next_scan_str)}</code>")
        return "\n".join(lines)

    def _cmd_health(self) -> str:
        health: Dict[str, Any] = {}
        if self.get_health_fn is not None:
            try:
                res = self.get_health_fn()
                if isinstance(res, dict):
                    health = res
            except Exception as exc:
                logger.warning("get_health_fn failed: %s", exc)

        uptime_min = int(health.get("uptime_minutes", 0) or 0)
        hours, mins = divmod(uptime_min, 60)
        ai_mode = health.get("ai_mode", "N/A")
        broker_type = str(health.get("broker_type", "N/A")).upper()
        last_tick = health.get("last_tick_ok_utc", "—")
        last_scan = health.get("last_scan_ok_utc", "—")
        last_slot = health.get("last_scan_slot") or "—"
        scan_hours = health.get("scan_hours_utc", [])
        last_error = health.get("last_error", "Нет ошибок")

        lines = [
            "🩺 <b>Qweser Bot — Диагностика 24/7</b>",
            f"⏱ Аптайм: <b>{hours}ч {mins}м</b>",
            f"🏦 Брокер: <code>{_esc(broker_type)}</code>",
            f"🧠 AI-движок: <code>{_esc(ai_mode)}</code>",
            f"🗓 Часы сканов UTC: <code>{_esc(scan_hours)}</code>",
            f"✅ Последний тик: <code>{_esc(last_tick)}</code>",
            f"📡 Последний скан: <code>{_esc(last_scan)}</code> (слот <code>{_esc(last_slot)}</code>)",
            f"🧯 Последняя ошибка: <i>{_esc(last_error)}</i>",
        ]
        return "\n".join(lines)

    def _cmd_positions(
        self,
        arg: str = "",
        _live_entry: Optional[Dict[str, Any]] = None,
        _bridge_degraded: bool = False,
        can_view_tech: bool = True,
        can_view_account: bool = True,
    ) -> str:
        live_state = self._get_live_state_safe()
        live_accounts = live_state.get("accounts") if isinstance(live_state.get("accounts"), dict) else {}

        if not can_view_tech and not can_view_account:
            open_signals, pending_signals, _ = self._collect_signal_only_positions(live_state)
            lines = ["📡 <b>Активные сигналы</b>"]
            if open_signals:
                lines.append(f"\n<b>Открытые сигналы ({len(open_signals)}):</b>")
                for item in open_signals:
                    lines.append(self._format_signal_only_item_line(item))
            else:
                lines.append("\nАктивных сигналов сейчас нет.")
            if pending_signals:
                lines.append(f"\n<b>Ожидающие лимитные сигналы ({len(pending_signals)}):</b>")
                for item in pending_signals:
                    sym = str(item.get("symbol") or "?")
                    side = str(item.get("direction") or "").upper()
                    lines.append(
                        f"• ⏳ <b>{_esc(sym)}</b> {_esc(side)} @ <code>{_fmt_price(item.get('entry_price'), sym)}</code> "
                        f"| SL: <code>{_fmt_price(item.get('sl'), sym)}</code> | TP: <code>{_fmt_price(item.get('tp'), sym)}</code>"
                    )
            return "\n".join(lines)

        if len(self.accounts) > 1:
            targets = self._select_target_accounts(arg)
            if not targets:
                return f"❓ Аккаунт <code>{_esc(arg)}</code> не найден."
            header = "📊 <b>Открытые позиции</b>" if not can_view_tech else "📊 <b>Позиции и Ордера (Dual-Demo)</b>"
            blocks = [header]
            old_db, old_tm, old_accs = self.db, self.trade_manager, self.accounts
            try:
                self.accounts = []
                for acc in targets:
                    acc_name = str(acc.get("name") or "")
                    raw_label = str(acc.get("label") or acc_name or "ACCOUNT")
                    label = _clean_viewer_account_label(raw_label) or raw_label if not can_view_tech else raw_label
                    live_entry = live_accounts.get(acc_name) if isinstance(live_accounts.get(acc_name), dict) else {}
                    bridge_st = str(
                        live_entry.get("status")
                        or acc.get("tick_status")
                        or ("ok" if acc.get("status", "available") == "available" else "degraded")
                    ).lower()
                    self.db = acc.get("db")
                    self.trade_manager = acc.get("trade_manager")
                    sub = self._cmd_positions(
                        _live_entry=live_entry,
                        _bridge_degraded=(bridge_st != "ok"),
                        can_view_tech=can_view_tech,
                        can_view_account=can_view_account,
                    ).replace("📊 <b>Позиции и Ордера</b>\n", "")
                    blocks.append(f"\n🏷 <b>[{_esc(label)}]</b>\n{sub}")
            finally:
                self.db, self.trade_manager, self.accounts = old_db, old_tm, old_accs
            return "\n".join(blocks)

        open_positions: List[Any] = []
        pending_orders: List[Any] = []

        live_entry = _live_entry
        if live_entry is None and live_accounts:
            live_entry = next(iter(live_accounts.values()), {})
        if not isinstance(live_entry, dict):
            live_entry = {}

        broker = getattr(self.trade_manager, "broker", None) if self.trade_manager is not None else None
        broker_disconnected = getattr(broker, "_connected", True) is False if broker is not None else False
        effective_degraded = bool(
            _bridge_degraded
            or broker_disconnected
            or (live_entry and str(live_entry.get("status") or "ok").lower() != "ok")
        )

        # Приоритет 1: неблокирующий снимок live_state (уже содержит current_price, floating_pnl_usd/r)
        if isinstance(live_entry.get("open_positions"), list):
            open_positions = list(live_entry.get("open_positions") or [])
        else:
            # Приоритет 2: локальная БД + кэш брокера при деградации моста; live broker только если мост здоров
            if (
                not effective_degraded
                and broker is not None
                and hasattr(broker, "get_open_positions")
            ):
                try:
                    open_positions = list(broker.get_open_positions() or [])
                except Exception as exc:
                    logger.warning("broker.get_open_positions() failed: %s", exc)
            if not open_positions and self.db is not None and hasattr(self.db, "get_open_positions"):
                try:
                    open_positions = list(self.db.get_open_positions() or [])
                except Exception as exc:
                    logger.warning("db.get_open_positions() failed: %s", exc)

        if self.db is not None and hasattr(self.db, "get_pending_orders"):
            try:
                pending_orders = list(self.db.get_pending_orders() or [])
            except Exception as exc:
                logger.warning("db.get_pending_orders() failed: %s", exc)
        elif not effective_degraded and broker is not None and hasattr(broker, "get_pending_orders"):
            try:
                pending_orders = list(broker.get_pending_orders() or [])
            except Exception:
                pass

        lines = ["📊 <b>Позиции и Ордера</b>"]

        if open_positions:
            lines.append(f"\n<b>Открытые позиции ({len(open_positions)}):</b>")
            for pos in open_positions:
                raw_sym = str(_extract_field(pos, "symbol", "pair", "ticker", default="?"))
                sym = _esc(raw_sym)
                side = _esc(str(_extract_field(pos, "direction", "side", "action", default="")).upper())
                entry = _extract_field(pos, "entry_price", "open_price", "price")
                cur_px = _extract_field(pos, "current_price", "mark_price")
                sl = _extract_field(pos, "current_sl", "stop_loss", "sl")
                tp = _extract_field(pos, "take_profit", "tp")
                lots = _as_float(_extract_field(pos, "lot_size", "lots", "volume", default=0.0))
                upnl = _extract_field(pos, "unrealized_pnl", "floating_pnl_usd", "floating_pnl", "pnl_usd", "pnl")
                risk_amt = _as_float(_extract_field(pos, "risk_amount", default=0.0))
                upnl_r = _extract_field(pos, "floating_pnl_r")
                if upnl_r is None and upnl is not None and risk_amt > 1e-6:
                    upnl_r = _as_float(upnl) / risk_amt
                be_tag = " 🛡BE" if _extract_field(pos, "breakeven_moved", default=False) else ""
                price_part = (
                    f"<code>{_fmt_price(entry, raw_sym)}</code> → <code>{_fmt_price(cur_px, raw_sym)}</code>"
                    if cur_px is not None
                    else f"<code>{_fmt_price(entry, raw_sym)}</code>"
                )
                pnl_part = ""
                if upnl is not None:
                    r_sub = f" ({_as_float(upnl_r):+.2f}R)" if upnl_r is not None else ""
                    pnl_part = f" | PnL: <b>{_as_float(upnl):+.2f}${_esc(r_sub)}</b>"
                lot_part = f" ({lots:.2f} lot)" if can_view_tech else ""
                lines.append(
                    f"• <b>{sym}</b> {side}{lot_part}{be_tag} @ {price_part} "
                    f"| SL: <code>{_fmt_price(sl, raw_sym)}</code> | TP: <code>{_fmt_price(tp, raw_sym)}</code>{pnl_part}"
                )
        else:
            lines.append("\nОткрытых позиций нет.")

        if pending_orders:
            lines.append(f"\n<b>Отложенные лимитные ордера ({len(pending_orders)}):</b>")
            for order in pending_orders:
                raw_sym = str(_extract_field(order, "symbol", "pair", "ticker", default="?"))
                sym = _esc(raw_sym)
                side = _esc(str(_extract_field(order, "direction", "side", "action", default="")).upper())
                price = _extract_field(order, "entry_price", "limit_price", "price")
                sl = _extract_field(order, "stop_loss", "sl")
                tp = _extract_field(order, "take_profit", "tp")
                lots = _as_float(_extract_field(order, "lot_size", "lots", "volume", default=0.0))
                lot_part = f" ({lots:.2f} lot)" if can_view_tech else ""
                lines.append(
                    f"• ⏳ <b>{sym}</b> {side}{lot_part} LIMIT @ <code>{_fmt_price(price, raw_sym)}</code> "
                    f"| SL: <code>{_fmt_price(sl, raw_sym)}</code> | TP: <code>{_fmt_price(tp, raw_sym)}</code>"
                )
        else:
            lines.append("Отложенных ордеров нет.")

        return "\n".join(lines)

    def _cmd_history(
        self,
        arg: str = "",
        can_view_tech: bool = True,
        can_view_account: bool = True,
    ) -> str:
        """Последние N закрытых сделок (по умолчанию 10, максимум 30) с итогом выборки."""
        limit = 10
        filter_tokens: List[str] = []
        for tok in str(arg or "").strip().split():
            if tok.isdigit():
                limit = max(1, min(30, int(tok)))
            else:
                filter_tokens.append(tok)
        account_filter = " ".join(filter_tokens).strip() if (can_view_tech or can_view_account) else ""

        rows: List[Dict[str, Any]] = []
        is_multi = len(self.accounts) > 1
        if is_multi:
            targets = self._select_target_accounts(account_filter)
            if not targets:
                return f"❓ Аккаунт <code>{_esc(account_filter)}</code> не найден."
            for acc in targets:
                db_obj = acc.get("db")
                if db_obj is None or not hasattr(db_obj, "get_closed_positions"):
                    continue
                raw_lbl = str(acc.get("label") or acc.get("name") or "")
                lbl = _clean_viewer_account_label(raw_lbl) or raw_lbl if not can_view_tech else raw_lbl
                try:
                    for p in db_obj.get_closed_positions(limit=limit) or []:
                        item = dict(p)
                        item["_account_label"] = lbl
                        rows.append(item)
                except Exception as exc:
                    logger.warning("db.get_closed_positions() failed for %s: %s", lbl, exc)
            rows.sort(key=lambda r: (str(r.get("closed_at_utc") or ""), int(r.get("id") or 0)), reverse=True)
            if not can_view_tech and not can_view_account:
                deduped: List[Dict[str, Any]] = []
                seen_sig: Set[Tuple[str, str, str]] = set()
                for r in rows:
                    _, nsym = _normalize_viewer_symbol(r.get("symbol") or r.get("ticker"))
                    ndir = str(r.get("direction") or "").upper()
                    ts_bucket = str(r.get("closed_at_utc") or "")[:15]
                    sk = (nsym, ndir, ts_bucket)
                    if sk in seen_sig:
                        continue
                    seen_sig.add(sk)
                    deduped.append(r)
                rows = deduped
            rows = rows[:limit]
        else:
            if self.db is not None and hasattr(self.db, "get_closed_positions"):
                try:
                    rows = list(self.db.get_closed_positions(limit=limit) or [])
                except Exception as exc:
                    logger.warning("db.get_closed_positions() failed: %s", exc)

        if not rows:
            return "📜 <b>История сделок</b>\nЗакрытых сделок пока нет."

        lines = [f"📜 <b>История сделок (последние {len(rows)})</b>"]
        sum_usd = 0.0
        sum_r = 0.0
        wins = 0
        losses = 0

        for pos in rows:
            disp_sym, _ = _normalize_viewer_symbol(pos.get("symbol") or pos.get("ticker") or "?")
            sym = _esc(disp_sym) if not can_view_tech else _esc(str(pos.get("symbol") or pos.get("ticker") or "?"))
            side = _esc(str(pos.get("direction") or "").upper())
            pnl_usd = _as_float(pos.get("pnl_usd"), 0.0)
            pnl_r = _as_float(pos.get("pnl_r"), 0.0)
            raw_reason = str(pos.get("exit_reason") or pos.get("close_reason") or "CLOSED")
            reason = _esc(humanize_close_reason(raw_reason)) if not can_view_tech else _esc(raw_reason)
            closed_raw = str(pos.get("closed_at_utc") or "")
            closed_short = closed_raw[5:16].replace("T", " ") if len(closed_raw) >= 16 else closed_raw
            sum_usd += pnl_usd
            sum_r += pnl_r
            if pnl_r > 0.0 or (pnl_r == 0.0 and pnl_usd > 0.0):
                icon = "✅"
                wins += 1
            elif pnl_r < 0.0 or (pnl_r == 0.0 and pnl_usd < 0.0):
                icon = "❌"
                losses += 1
            else:
                icon = "⚪"

            if not can_view_tech and not can_view_account:
                pips = pos.get("pnl_pips")
                pips_part = f" ({_as_float(pips):+.1f} п.)" if pips is not None else ""
                lines.append(
                    f"{icon} <b>{sym}</b> {side} | <b>{pnl_r:+.2f}R{_esc(pips_part)}</b> "
                    f"| <i>{reason}</i> | <code>{_esc(closed_short)}</code>"
                )
            else:
                acc_prefix = f"[{_esc(pos['_account_label'])}] " if is_multi and pos.get("_account_label") else ""
                lines.append(
                    f"{icon} {acc_prefix}<b>{sym}</b> {side} | <b>{pnl_usd:+.2f}$</b> (<b>{pnl_r:+.2f}R</b>) "
                    f"| <i>{reason}</i> | <code>{_esc(closed_short)}</code>"
                )

        if not can_view_tech and not can_view_account:
            lines.append(f"\n🧾 <b>Итого ({len(rows)}):</b> <b>{sum_r:+.2f}R</b> | W:{wins} / L:{losses}")
        else:
            lines.append(
                f"\n🧾 <b>Итого ({len(rows)}):</b> <b>{sum_usd:+.2f}$</b> (<b>{sum_r:+.2f}R</b>) | W:{wins} / L:{losses}"
            )
        return "\n".join(lines)

    def _cmd_stats(
        self,
        arg: str = "",
        can_view_tech: bool = True,
        can_view_account: bool = True,
    ) -> str:
        if len(self.accounts) > 1:
            if not can_view_tech and not can_view_account:
                # Signal-only stats from primary profile (avoids doubling counts across mirrored accounts)
                primary_acc = self.accounts[0]
                old_db, old_tm, old_accs = self.db, self.trade_manager, self.accounts
                try:
                    self.accounts = []
                    self.db = primary_acc.get("db")
                    self.trade_manager = primary_acc.get("trade_manager")
                    return self._cmd_stats(can_view_tech=False, can_view_account=False)
                finally:
                    self.db, self.trade_manager, self.accounts = old_db, old_tm, old_accs

            targets = self._select_target_accounts(arg)
            if not targets:
                return f"❓ Аккаунт <code>{_esc(arg)}</code> не найден."
            blocks = ["📈 <b>Сравнение статистики (Dual-Demo)</b>" if can_view_tech else "📈 <b>Статистика по счетам</b>"]
            old_db, old_tm, old_accs = self.db, self.trade_manager, self.accounts
            try:
                self.accounts = []
                for acc in targets:
                    raw_label = str(acc.get("label") or acc.get("name") or "ACCOUNT")
                    label = _clean_viewer_account_label(raw_label) or raw_label if not can_view_tech else raw_label
                    self.db = acc.get("db")
                    self.trade_manager = acc.get("trade_manager")
                    sub = self._cmd_stats(
                        can_view_tech=can_view_tech,
                        can_view_account=can_view_account,
                    ).replace("📈 <b>Статистика торговли</b>\n", "").replace("📉 <b>Статистика</b>\n", "")
                    blocks.append(f"\n🏷 <b>[{_esc(label)}]</b>\n{sub}")
            finally:
                self.db, self.trade_manager, self.accounts = old_db, old_tm, old_accs
            return "\n".join(blocks)

        stats: Dict[str, Any] = {}
        if self.db is not None:
            for attr in ("get_stats", "get_performance_stats", "get_trade_stats"):
                if hasattr(self.db, attr):
                    try:
                        res = getattr(self.db, attr)()
                        if isinstance(res, dict):
                            stats = res
                        break
                    except Exception as exc:
                        logger.warning("db.%s() failed: %s", attr, exc)

        if not stats:
            return "📉 <b>Статистика</b>\nНет закрытых сделок или БД не подключена."

        total_trades = int(_extract_field(stats, "total_trades", "trades_count", "count", default=0))
        win_rate = _as_float(_extract_field(stats, "win_rate_pct", "win_rate", "winrate", default=0.0))
        if 0.0 < win_rate <= 1.0 and "win_rate_pct" not in stats:
            win_rate *= 100.0
        raw_pf = _extract_field(stats, "profit_factor", "pf", default=0.0)
        pf_val = _as_float(raw_pf, 0.0)
        pf_str = "∞" if pf_val == float("inf") else f"{pf_val:.2f}"
        total_r = _as_float(_extract_field(stats, "total_r", "net_r", "r_total", default=0.0))

        # Поддерживаем оба формата Max DD: в R и в % (по equity_snapshots / кривой сделок)
        max_dd_r = _extract_field(stats, "max_drawdown_r", "max_dd_r")
        max_dd_pct = _extract_field(stats, "max_drawdown_pct", "max_dd_pct", "max_dd")

        if not can_view_tech and not can_view_account:
            dd_r_str = f"{_as_float(max_dd_r):.2f}R" if max_dd_r is not None else "0.00R"
            return "\n".join([
                "📈 <b>Статистика сигналов Qweser</b>",
                f"🔢 Всего сигналов: <b>{total_trades}</b> | 🎯 WinRate: <b>{win_rate:.1f}%</b>",
                f"⚖️ Profit Factor: <b>{_esc(pf_str)}</b> | 📐 Total R: <b>{total_r:+.2f}R</b>",
                f"📉 Max DD: <b>{_esc(dd_r_str)}</b>",
            ])

        dd_parts: List[str] = []
        if max_dd_r is not None:
            dd_parts.append(f"{_as_float(max_dd_r):.2f}R")
        if max_dd_pct is not None:
            dd_parts.append(f"{_as_float(max_dd_pct):.2f}%")
        dd_str = " / ".join(dd_parts) if dd_parts else "0.00R"

        total_pnl = _extract_field(stats, "total_pnl_usd", "total_pnl", "net_pnl")
        avg_spread = _extract_field(stats, "avg_spread_pips")
        avg_slip = _extract_field(stats, "avg_slippage_pips")

        lines = [
            "📈 <b>Статистика торговли</b>",
            f"🔢 Всего сделок: <b>{total_trades}</b> | 🎯 WinRate: <b>{win_rate:.1f}%</b>",
            f"⚖️ Profit Factor: <b>{_esc(pf_str)}</b> | 📐 Total R: <b>{total_r:+.2f}R</b>",
            f"📉 Max DD: <b>{_esc(dd_str)}</b>",
        ]
        if total_pnl is not None:
            lines.append(f"💵 Total $: <b>{_as_float(total_pnl):+.2f} USD</b>")
        if can_view_tech and (avg_spread is not None or avg_slip is not None):
            sp_s = f"{_as_float(avg_spread):.2f}p" if avg_spread is not None else "—"
            sl_s = f"{_as_float(avg_slip):+.2f}p" if avg_slip is not None else "—"
            lines.append(f"📏 Ср. спред: <code>{_esc(sp_s)}</code> | Ср. проскальзывание: <code>{_esc(sl_s)}</code>")
        return "\n".join(lines)

    def _cmd_pause(self, arg: str = "") -> str:
        if len(self.accounts) > 1 and self.on_pause is None:
            targets = self._select_target_accounts(arg)
            if not targets:
                return f"❓ Аккаунт <code>{_esc(arg)}</code> не найден."
            paused_labels = []
            for acc in targets:
                tm = acc.get("trade_manager")
                if tm is not None and hasattr(tm, "pause"):
                    tm.pause(reason="Telegram /pause")
                    paused_labels.append(str(acc.get("label") or acc.get("name")))
            return f"⏸ <b>Пауза включена для:</b> <code>{_esc(', '.join(paused_labels))}</code>."

        if self.on_pause is not None:
            self.on_pause()
        elif self.trade_manager is not None and hasattr(self.trade_manager, "pause"):
            self.trade_manager.pause(reason="Telegram /pause")
        elif self.db is not None and hasattr(self.db, "set_state"):
            self.db.set_state("paused", "1")
        else:
            return "⚠️ Не удалось поставить на паузу: TradeManager/DB не подключены."
        return "⏸ <b>Торговля поставлена на паузу.</b> Новые входы отключены; текущие позиции продолжают сопровождаться."

    def _cmd_resume(self, arg: str = "") -> str:
        tokens = [t for t in str(arg or "").strip().split() if t]
        explicit_reset = any(t.lower() in ("reset", "--reset", "reset_daily") for t in tokens)
        target_tokens = [t for t in tokens if t.lower() not in ("reset", "--reset", "reset_daily")]
        target_arg = " ".join(target_tokens)

        if len(self.accounts) > 1 and self.on_resume is None:
            targets = self._select_target_accounts(target_arg)
            if not targets:
                return f"❓ Аккаунт <code>{_esc(target_arg)}</code> не найден."
            resumed_labels = []
            for acc in targets:
                tm = acc.get("trade_manager")
                if tm is not None and hasattr(tm, "resume"):
                    try:
                        tm.resume(reset_daily_counters=explicit_reset)
                    except TypeError:
                        tm.resume()
                    resumed_labels.append(str(acc.get("label") or acc.get("name")))
            suffix = " (дневные счётчики риска сброшены)" if explicit_reset else " (дневные счётчики риска сохранены)"
            return f"▶️ <b>Торговля возобновлена для:</b> <code>{_esc(', '.join(resumed_labels))}</code>{suffix}."

        if self.on_resume is not None:
            self.on_resume()
        elif self.trade_manager is not None and hasattr(self.trade_manager, "resume"):
            try:
                self.trade_manager.resume(reset_daily_counters=explicit_reset)
            except TypeError:
                self.trade_manager.resume()
        elif self.db is not None and hasattr(self.db, "set_state"):
            self.db.set_state("paused", "0")
        else:
            return "⚠️ Не удалось снять паузу: TradeManager/DB не подключены."
        if explicit_reset:
            return "▶️ <b>Торговля возобновлена.</b> Пауза и дневные счётчики риска сброшены."
        return "▶️ <b>Торговля возобновлена.</b> Пауза снята (дневные счётчики риска сохранены)."

    def _execute_close_all_for_tm(self, tm: Any, use_callback: bool = False) -> str:
        result: Any = None
        if use_callback and self.on_close_all is not None:
            result = self.on_close_all()
        elif tm is not None and hasattr(tm, "emergency_close_all"):
            result = tm.emergency_close_all()
        else:
            return "⚠️ Не удалось выполнить /close_all: TradeManager не подключён."

        report = (
            getattr(tm, "last_emergency_close_report", None)
            if tm is not None
            else None
        )
        rem_open = 0
        rem_pending = 0
        rem_intents = 0
        reconcile_ok = True
        if isinstance(report, dict):
            rem_open = int(report.get("remaining_open_positions", 0) or 0)
            rem_pending = int(report.get("remaining_pending_orders", 0) or 0)
            rem_intents = int(report.get("remaining_intents", 0) or 0)
            reconcile_ok = bool(report.get("reconcile_ok", True))

        if isinstance(result, dict):
            closed = int(result.get("closed_positions", result.get("closed", 0)) or 0)
            cancelled = int(result.get("cancelled_orders", result.get("cancelled", 0)) or 0)
            errors = int(result.get("errors", 0) or 0)
            rem_open = max(rem_open, int(result.get("remaining_open_positions", 0) or 0))
            rem_pending = max(rem_pending, int(result.get("remaining_pending_orders", 0) or 0))
            rem_intents = max(rem_intents, int(result.get("remaining_intents", 0) or 0))
            if result.get("reconcile_ok") is False:
                reconcile_ok = False
            has_residual = bool(
                result.get("residual_exposure")
                or rem_open > 0
                or rem_pending > 0
                or rem_intents > 0
                or not reconcile_ok
            )
            if errors > 0 or has_residual:
                return (
                    f"⚠️ <b>Экстренное закрытие завершено С ОШИБКАМИ / ОСТАТОЧНОЙ ЭКСПОЗИЦИЕЙ!</b>\n"
                    f"Закрыто: <b>{closed}</b> | Отменено: <b>{cancelled}</b> | ❌ Ошибок: <b>{errors}</b>\n"
                    f"Остаток — открытых позиций: <b>{rem_open}</b> | ордеров: <b>{rem_pending}</b> | "
                    f"UNKNOWN intents: <b>{rem_intents}</b>\n"
                    f"<i>Проверьте терминал MT5 вручную!</i>"
                )
            return (
                f"🛑 <b>Экстренное закрытие выполнено (торговля на паузе).</b>\n"
                f"Закрыто позиций: <b>{closed}</b> | Отменено ордеров: <b>{cancelled}</b>"
            )
        if isinstance(result, list):
            closed = sum(1 for e in result if isinstance(e, dict) and str(e.get("type", "")).upper() == "POSITION_CLOSED")
            cancelled = sum(1 for e in result if isinstance(e, dict) and str(e.get("type", "")).upper() == "ORDER_CANCELLED")
            partial = sum(1 for e in result if isinstance(e, dict) and str(e.get("type", "")).upper() == "POSITION_PARTIAL_CLOSED")
            errors = [e for e in result if isinstance(e, dict) and str(e.get("type", "")).upper() == "ORDER_ERROR"]
            has_residual = bool(
                rem_open > 0
                or rem_pending > 0
                or rem_intents > 0
                or not reconcile_ok
                or partial > 0
            )
            if errors or has_residual:
                err_msgs = "; ".join(
                    str((e.get("data") or {}).get("error") or e.get("reason") or e.get("message") or "MT5 error")
                    for e in errors[:3]
                )
                err_line = f"\n❌ <code>{_esc(err_msgs[:300])}</code>" if err_msgs else ""
                return (
                    f"⚠️ <b>Экстренное закрытие выполнено С ОШИБКАМИ ({len(errors)}) / ОСТАТОЧНОЙ ЭКСПОЗИЦИЕЙ!</b>\n"
                    f"Закрыто: <b>{closed}</b> | Отменено: <b>{cancelled}</b>\n"
                    f"Остаток — открытых позиций: <b>{rem_open}</b> | ордеров: <b>{rem_pending}</b> | "
                    f"UNKNOWN intents: <b>{rem_intents}</b>{err_line}\n"
                    f"<i>Проверьте терминал MT5 вручную!</i>"
                )
            return (
                f"🛑 <b>Экстренное закрытие выполнено (торговля на паузе).</b>\n"
                f"Закрыто позиций: <b>{closed}</b> | Отменено ордеров: <b>{cancelled}</b>"
            )
        if rem_open > 0 or rem_pending > 0 or rem_intents > 0 or not reconcile_ok:
            return (
                f"⚠️ <b>Экстренное закрытие завершено С ОСТАТОЧНОЙ ЭКСПОЗИЦИЕЙ!</b>\n"
                f"Остаток — открытых позиций: <b>{rem_open}</b> | ордеров: <b>{rem_pending}</b> | "
                f"UNKNOWN intents: <b>{rem_intents}</b>\n"
                f"<i>Проверьте терминал MT5 вручную!</i>"
            )
        return "🛑 <b>Экстренное закрытие выполнено (торговля на паузе).</b>"

    def _cmd_close_all(self, arg: str = "") -> str:
        if len(self.accounts) > 1 and self.on_close_all is None:
            targets = self._select_target_accounts(arg)
            if not targets:
                return f"❓ Аккаунт <code>{_esc(arg)}</code> не найден."
            lines = ["🛑 <b>Экстренное закрытие (Dual-Demo):</b>"]
            timeout_sec = max(0.05, float(getattr(self, "close_all_timeout_sec", 20.0)))
            executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=max(1, len(targets)),
                thread_name_prefix="TGCloseAll",
            )
            futures: List[Any] = []
            try:
                for acc in targets:
                    label = str(acc.get("label") or acc.get("name"))
                    tm = acc.get("trade_manager")
                    fut = executor.submit(self._execute_close_all_for_tm, tm, False)
                    futures.append((label, fut))

                concurrent.futures.wait(
                    [f for _, f in futures],
                    timeout=timeout_sec,
                    return_when=concurrent.futures.ALL_COMPLETED,
                )

                for label, fut in futures:
                    if fut.done():
                        try:
                            sub = fut.result()
                        except Exception as exc:
                            sub = (
                                f"❌ <b>Ошибка экстренного закрытия:</b> <code>{_esc(str(exc)[:300])}</code>\n"
                                f"<i>Проверьте терминал MT5 вручную!</i>"
                            )
                    else:
                        sub = (
                            f"⚠️ <b>Таймаут экстренного закрытия (&gt;{timeout_sec:.1f}с)</b> — "
                            f"операция по счёту зависла.\n<i>Проверьте терминал MT5 вручную!</i>"
                        )
                    lines.append(f"\n🏷 <b>[{_esc(label)}]</b>\n{sub}")
            finally:
                executor.shutdown(wait=False, cancel_futures=True)
            return "\n".join(lines)

        return self._execute_close_all_for_tm(self.trade_manager, use_callback=True)

    @staticmethod
    def _format_user_display(user: Dict[str, Any]) -> str:
        first = str(user.get("first_name") or "").strip()
        uname = str(user.get("username") or "").strip().lstrip("@")
        uid = user.get("user_id")
        if first and uname:
            return f"{_esc(first)} (@{_esc(uname)})"
        if uname:
            return f"@{_esc(uname)}"
        if first:
            return _esc(first)
        return f"ID {_esc(uid)}"

    def _cmd_invite(self, actor: Dict[str, Any]) -> str:
        if self.user_store is None:
            return "⚠️ Система приглашений недоступна."
        inv = self.user_store.create_invite(actor["user_id"], ttl_hours=24.0)
        token = inv["token"]
        bot_uname = self.get_bot_username()
        if bot_uname:
            link = f"https://t.me/{bot_uname}?start=inv_{token}"
            return (
                "🔗 <b>Одноразовая ссылка-приглашение (24ч):</b>\n"
                f"<code>{_esc(link)}</code>\n\n"
                "Отправьте ссылку другу — после перехода он получит базовый доступ (<code>viewer</code>)."
            )
        return (
            "🔗 <b>Приглашение создано (24ч):</b>\n"
            f"Команда активации: <code>/start inv_{_esc(token)}</code>"
        )

    def _cmd_users(self) -> str:
        if self.user_store is None:
            return "⚠️ База пользователей недоступна."
        users = self.user_store.list_users()
        if not users:
            return "👥 <b>Пользователи</b>\nСписок пуст."
        role_badges = {
            ROLE_SUPER_ADMIN: "👑 SUPER ADMIN",
            ROLE_ADMIN: "🛡 ADMIN",
            ROLE_VIEWER: "👤 USER",
        }
        flag_labels = (
            ("can_view_account", "account"),
            ("can_invite", "invite"),
            ("can_pause", "pause"),
            ("can_close_all", "close_all"),
            ("can_view_tech", "tech"),
        )
        lines = [f"👥 <b>Пользователи Qweser ({len(users)}):</b>"]
        for u in users:
            role = u["role"]
            badge = role_badges.get(role, role.upper())
            display = self._format_user_display(u)
            uid = u["user_id"]
            if role == ROLE_VIEWER:
                active_flags = [lbl for key, lbl in flag_labels if u["permissions"].get(key)]
                flags_str = ", ".join(active_flags) if active_flags else "нет доп. прав"
                lines.append(
                    f"• {display} | <code>{uid}</code> | <b>{badge}</b>\n"
                    f"  Флаги: <code>{_esc(flags_str)}</code>"
                )
            else:
                lines.append(f"• {display} | <code>{uid}</code> | <b>{badge}</b>")
        return "\n".join(lines)

    def _cmd_flag(self, actor: Dict[str, Any], arg: str) -> str:
        if self.user_store is None:
            return "⚠️ База пользователей недоступна."
        parts = [p for p in str(arg or "").strip().split() if p]
        if len(parts) != 3:
            allowed_flags = "|".join(GRANULAR_FLAGS)
            return (
                f"ℹ️ Использование: <code>/flag &lt;user_id&gt; &lt;{allowed_flags}&gt; &lt;on|off&gt;</code>\n"
                "Алиасы: <code>account</code>, <code>invite</code>, <code>pause</code>, <code>close_all</code>, <code>tech</code>"
            )
        target_id = parse_telegram_id(parts[0])
        raw_flag = parts[1].strip().lower()
        flag_name = FLAG_ALIASES.get(raw_flag, raw_flag)
        raw_val = parts[2].strip().lower()
        if target_id is None:
            return "❌ Некорректный <code>user_id</code>."
        if raw_val in ("on", "1", "true", "yes"):
            enabled = True
        elif raw_val in ("off", "0", "false", "no"):
            enabled = False
        else:
            return "❌ Значение должно быть <code>on</code> или <code>off</code>."

        updated = self.user_store.set_user_flag(actor["user_id"], target_id, flag_name, enabled)
        self.sync_user_commands(target_id)
        state_word = "включён" if enabled else "отключён"
        self.send_message(
            f"🔔 Ваши права в Qweser обновлены: <code>{_esc(flag_name)}</code> — <b>{state_word}</b>.",
            parse_mode="HTML",
            chat_id=target_id,
        )
        return (
            f"✅ Флаг <code>{_esc(flag_name)}</code> для {self._format_user_display(updated)} "
            f"(<code>{target_id}</code>) <b>{state_word}</b>."
        )

    def _cmd_kick(self, actor: Dict[str, Any], arg: str) -> str:
        if self.user_store is None:
            return "⚠️ База пользователей недоступна."
        target_id = parse_telegram_id(str(arg or "").strip().split()[0] if str(arg or "").strip() else "")
        if target_id is None:
            return "ℹ️ Использование: <code>/kick &lt;user_id&gt;</code>"
        removed = self.user_store.remove_user(actor["user_id"], target_id)
        self.delete_user_commands(target_id)
        self.send_message(
            "🔒 Ваш доступ к боту Qweser закрыт.",
            parse_mode="HTML",
            chat_id=target_id,
        )
        return f"🗑 Доступ пользователя {self._format_user_display(removed)} (<code>{target_id}</code>) удалён."

    def _cmd_promote(self, actor: Dict[str, Any], arg: str) -> str:
        if self.user_store is None:
            return "⚠️ База пользователей недоступна."
        target_id = parse_telegram_id(str(arg or "").strip().split()[0] if str(arg or "").strip() else "")
        if target_id is None:
            return "ℹ️ Использование: <code>/promote &lt;user_id&gt;</code>"
        updated = self.user_store.set_user_role(actor["user_id"], target_id, ROLE_ADMIN)
        self.sync_user_commands(target_id)
        self.send_message(
            "🛡 Вам назначена роль <b>admin</b> в Qweser. Меню команд обновлено.",
            parse_mode="HTML",
            chat_id=target_id,
        )
        return f"✅ Пользователь {self._format_user_display(updated)} (<code>{target_id}</code>) назначен <b>admin</b>."

    def _cmd_demote(self, actor: Dict[str, Any], arg: str) -> str:
        if self.user_store is None:
            return "⚠️ База пользователей недоступна."
        target_id = parse_telegram_id(str(arg or "").strip().split()[0] if str(arg or "").strip() else "")
        if target_id is None:
            return "ℹ️ Использование: <code>/demote &lt;user_id&gt;</code>"
        updated = self.user_store.set_user_role(actor["user_id"], target_id, ROLE_VIEWER)
        self.sync_user_commands(target_id)
        self.send_message(
            "👤 Ваша роль в Qweser изменена на <b>viewer</b>. Меню команд обновлено.",
            parse_mode="HTML",
            chat_id=target_id,
        )
        return f"✅ С пользователя {self._format_user_display(updated)} (<code>{target_id}</code>) сняты права администратора."

    @staticmethod
    def _request_access_markup() -> Dict[str, Any]:
        return {
            "inline_keyboard": [
                [{"text": "🔑 Запросить доступ", "callback_data": "req_access"}]
            ]
        }

    @staticmethod
    def _format_duration_short(seconds: int) -> str:
        secs = max(1, int(seconds))
        if secs < 60:
            return f"{secs} сек."
        mins = (secs + 59) // 60
        if mins < 60:
            return f"{mins} мин."
        hours, rem_mins = divmod(mins, 60)
        if rem_mins == 0:
            return f"{hours}ч"
        return f"{hours}ч {rem_mins}м"

    def _cmd_start_authorized(self, actor: Optional[Dict[str, Any]] = None) -> str:
        uid = parse_telegram_id((actor or {}).get("user_id"))
        if uid is not None and uid > 0 and self.user_store is not None:
            try:
                if self.user_store.get_user(uid) is not None:
                    self.sync_user_commands(uid)
            except Exception as exc:
                logger.warning(
                    "Best-effort sync_user_commands failed on /start for user %s: %s",
                    uid,
                    self._mask_secrets(exc),
                )
        return (
            "👋 <b>Добро пожаловать в Qweser!</b>\n\n"
            "Бот для мониторинга торговых счетов, открытых позиций, "
            "истории сделок и статистики в реальном времени.\n\n"
            "📖 Список доступных команд — /help"
        )

    @staticmethod
    def _cmd_start_guest() -> str:
        return (
            "👋 <b>Добро пожаловать в Qweser!</b>\n\n"
            "Бот для мониторинга торговых счетов, открытых позиций, "
            "истории сделок и статистики в реальном времени.\n\n"
            "🔒 Вы пока не добавлены в список доступа. "
            "Нажмите кнопку ниже, чтобы отправить запрос администраторам."
        )

    def _build_admin_request_card_text(
        self,
        req: Dict[str, Any],
        attempt_number: Optional[int] = None,
        status_line: Optional[str] = None,
    ) -> str:
        display = self._format_user_display(req)
        uid = req.get("user_id")
        rejections = int(req.get("rejection_count") or 0)
        lines = [
            "🔔 <b>Запрос на доступ в Qweser</b>",
            f"👤 Пользователь: <b>{display}</b>",
            f"🆔 ID: <code>{_esc(uid)}</code>",
        ]
        if attempt_number is not None and rejections > 0:
            lines.append(f"⚠️ Попытка #{attempt_number} (ранее отклонено: {rejections})")
        elif status_line is None and rejections > 0:
            lines.append(f"⚠️ Попытка #{rejections + 1} (ранее отклонено: {rejections})")
        if status_line:
            lines.append(f"\n{status_line}")
        return "\n".join(lines)

    @staticmethod
    def _build_admin_request_markup(target_user_id: int, show_block_button: bool) -> Dict[str, Any]:
        rows: List[List[Dict[str, str]]] = [
            [
                {"text": "✅ Принять", "callback_data": f"req_approve:{target_user_id}"},
                {"text": "❌ Отклонить", "callback_data": f"req_reject:{target_user_id}"},
            ]
        ]
        if show_block_button:
            rows.append([{"text": "⛔ Блок на 24ч", "callback_data": f"req_block:{target_user_id}"}])
        return {"inline_keyboard": rows}

    def _handle_request_access_callback(
        self,
        cb_id: str,
        actor_id: int,
        username: Optional[str],
        first_name: Optional[str],
        msg_chat_id: Optional[int],
    ) -> bool:
        """Handle guest clicking `req_access`. Returns True if callback query was answered."""
        assert self.user_store is not None
        try:
            res = self.user_store.create_access_request(
                user_id=actor_id,
                username=username,
                first_name=first_name,
            )
        except Exception as exc:
            logger.warning("create_access_request failed for %s: %s", actor_id, exc)
            self.answer_callback_query(cb_id, "Не удалось создать запрос. Попробуйте позже.", show_alert=True)
            return True

        status = res.get("status")
        if status == "already_member":
            self.answer_callback_query(cb_id, "У вас уже есть доступ к Qweser.")
            return True
        if status == "already_pending":
            self.answer_callback_query(cb_id, "Запрос уже отправлен. Ожидайте решения администратора.")
            return True
        if status == "cooldown":
            retry_sec = int(res.get("retry_after_sec") or 60)
            self.answer_callback_query(
                cb_id,
                f"Повторный запрос будет доступен через {retry_sec} сек.",
                show_alert=True,
            )
            return True
        if status == "blocked":
            retry_sec = int(res.get("retry_after_sec") or 3600)
            rem_str = self._format_duration_short(retry_sec)
            self.answer_callback_query(
                cb_id,
                f"Запросы доступа временно заблокированы (осталось ~{rem_str}).",
                show_alert=True,
            )
            return True

        # status == "created"
        guest_chat = msg_chat_id or actor_id
        req_obj = res["request"]
        card_text = self._build_admin_request_card_text(
            req_obj,
            attempt_number=int(res.get("attempt_number") or 1),
        )
        card_markup = self._build_admin_request_markup(
            target_user_id=actor_id,
            show_block_button=bool(res.get("show_block_button", False)),
        )

        admin_messages: List[Dict[str, int]] = []
        for adm in self.user_store.get_admin_users():
            adm_uid = adm["user_id"]
            sent_id = self.send_message_returning_id(
                card_text,
                parse_mode="HTML",
                reply_markup=card_markup,
                chat_id=adm_uid,
            )
            if sent_id is not None:
                admin_messages.append({"chat_id": adm_uid, "message_id": sent_id})

        if len(admin_messages) == 0:
            logger.error("Failed to deliver access request card for user %s to any admin; rolling back pending.", actor_id)
            try:
                self.user_store.cancel_pending_request(actor_id)
            except Exception as rb_exc:
                logger.warning("Failed to rollback pending request for %s: %s", actor_id, rb_exc)
            self.answer_callback_query(
                cb_id,
                "Не удалось доставить запрос администраторам. Попробуйте позже.",
                show_alert=True,
            )
            self.send_message(
                "⚠️ Не удалось доставить запрос администраторам. Пожалуйста, попробуйте чуть позже.",
                parse_mode="HTML",
                reply_markup=self._request_access_markup(),
                chat_id=guest_chat,
            )
            return True

        self.user_store.save_request_admin_messages(actor_id, admin_messages)
        self.answer_callback_query(cb_id, "Запрос отправлен администраторам.")
        self.send_message(
            "📨 Запрос на доступ отправлен администраторам. Как только его рассмотрят, я напишу.",
            parse_mode="HTML",
            chat_id=guest_chat,
        )
        return True

    def _handle_access_decision_callback(
        self,
        cb_id: str,
        actor_id: int,
        username: Optional[str],
        first_name: Optional[str],
        matched_action: str,
        target_uid: int,
        msg_chat_id: Optional[int],
        msg_id: Optional[int],
    ) -> bool:
        """Handle admin clicking approve/reject/block on an access request card."""
        assert self.user_store is not None
        actor = self.user_store.touch_user(actor_id, username=username, first_name=first_name)
        if actor is None or actor["role"] not in (ROLE_ADMIN, ROLE_SUPER_ADMIN):
            self.answer_callback_query(cb_id, "Недостаточно прав для этого действия.", show_alert=True)
            return True

        try:
            if matched_action == "approve":
                res = self.user_store.approve_access_request(actor_id, target_uid)
            elif matched_action == "reject":
                res = self.user_store.reject_access_request(actor_id, target_uid)
            else:
                res = self.user_store.block_access_request(actor_id, target_uid)
        except AccessError as exc:
            self.answer_callback_query(cb_id, str(exc), show_alert=True)
            return True
        except Exception as exc:
            logger.warning("Access request action %s failed: %s", matched_action, exc)
            self.answer_callback_query(cb_id, "Не удалось обработать заявку.", show_alert=True)
            return True

        req_obj = res.get("request") or {"user_id": target_uid}
        if res.get("status") == "already_resolved":
            self.answer_callback_query(cb_id, "Заявка уже обработана другим администратором.")
            if msg_chat_id is not None and msg_id is not None:
                stale_text = self._build_admin_request_card_text(
                    req_obj,
                    status_line="ℹ️ <i>Заявка уже была обработана ранее.</i>",
                )
                self.edit_message_text(
                    chat_id=msg_chat_id,
                    message_id=msg_id,
                    text=stale_text,
                    parse_mode="HTML",
                    reply_markup={"inline_keyboard": []},
                )
            return True

        actor_display = self._format_user_display(actor)
        if matched_action == "approve":
            status_line = f"✅ <b>Одобрено</b> администратором {actor_display}"
            cb_toast = "Доступ одобрен."
        elif matched_action == "reject":
            rej_cnt = int(res.get("rejection_count") or 1)
            status_line = f"❌ <b>Отклонено</b> администратором {actor_display} (отклонений: {rej_cnt})"
            cb_toast = "Запрос отклонён."
        else:
            status_line = f"⛔ <b>Заблокировано на 24ч</b> администратором {actor_display}"
            cb_toast = "Пользователь заблокирован на 24ч."

        # Acknowledge callback query immediately after DB commit so Telegram spinner clears fast
        self.answer_callback_query(cb_id, cb_toast)

        updated_card_text = self._build_admin_request_card_text(req_obj, status_line=status_line)
        cards_to_edit: List[Dict[str, int]] = list(res.get("admin_messages") or [])
        if msg_chat_id is not None and msg_id is not None:
            if not any(c["chat_id"] == msg_chat_id and c["message_id"] == msg_id for c in cards_to_edit):
                cards_to_edit.append({"chat_id": msg_chat_id, "message_id": msg_id})

        for card in cards_to_edit:
            self.edit_message_text(
                chat_id=card["chat_id"],
                message_id=card["message_id"],
                text=updated_card_text,
                parse_mode="HTML",
                reply_markup={"inline_keyboard": []},
            )

        # Notify the applicant
        if matched_action == "approve":
            self.sync_user_commands(target_uid)
            self.send_message(
                "✅ <b>Доступ к Qweser одобрен!</b>\n\n"
                "Теперь вам доступен мониторинг счетов, открытых позиций, "
                "истории сделок и статистики.\n\n"
                "📖 Список доступных команд — /help",
                parse_mode="HTML",
                reply_markup=self.get_command_reply_markup("/start", chat_id=target_uid),
                chat_id=target_uid,
            )
        elif matched_action == "reject":
            self.send_message(
                "❌ <b>Запрос на доступ отклонён.</b>\n"
                "Повторно отправить запрос можно через 1 минуту.",
                parse_mode="HTML",
                reply_markup=self._request_access_markup(),
                chat_id=target_uid,
            )
        else:
            self.send_message(
                "⛔ <b>Запрос отклонён.</b>\n"
                "Возможность запрашивать доступ ограничена на 24 часа.",
                parse_mode="HTML",
                chat_id=target_uid,
            )
        return True

    def _handle_callback_query(self, callback_query: Dict[str, Any]) -> None:
        """Process inline keyboard callback_query updates for access requests and admin approvals."""
        cb_id = str(callback_query.get("id") or "").strip()
        answered = False
        try:
            data = str(callback_query.get("data") or "").strip()
            sender = callback_query.get("from") or {}
            actor_id = parse_telegram_id(sender.get("id"))
            username = sender.get("username")
            first_name = sender.get("first_name")
            msg = callback_query.get("message") or {}
            msg_chat_id = parse_telegram_id((msg.get("chat") or {}).get("id"))
            msg_id = parse_telegram_id(msg.get("message_id"))

            if self.user_store is None or actor_id is None:
                self.answer_callback_query(cb_id, "Сервис доступа временно недоступен.", show_alert=True)
                answered = True
                return

            # 1. Guest clicks "🔑 Запросить доступ"
            if data == "req_access":
                answered = self._handle_request_access_callback(
                    cb_id=cb_id,
                    actor_id=actor_id,
                    username=username,
                    first_name=first_name,
                    msg_chat_id=msg_chat_id,
                )
                return

            # 2. Admin clicks "✅ Принять" / "❌ Отклонить" / "⛔ Блок на 24ч"
            action_map = {
                "req_approve:": "approve",
                "req_reject:": "reject",
                "req_block:": "block",
            }
            matched_action = None
            target_uid = None
            for prefix, act_name in action_map.items():
                if data.startswith(prefix):
                    matched_action = act_name
                    target_uid = parse_telegram_id(data[len(prefix):])
                    break

            if matched_action is None or target_uid is None:
                self.answer_callback_query(cb_id)
                answered = True
                return

            answered = self._handle_access_decision_callback(
                cb_id=cb_id,
                actor_id=actor_id,
                username=username,
                first_name=first_name,
                matched_action=matched_action,
                target_uid=target_uid,
                msg_chat_id=msg_chat_id,
                msg_id=msg_id,
            )
        except Exception as exc:
            logger.error(
                "Unexpected error in _handle_callback_query: %s",
                self._mask_secrets(exc),
                exc_info=True,
            )
            if cb_id and not answered:
                self.answer_callback_query(cb_id, "⚠️ Внутренняя ошибка")

    def _cmd_help(self, actor: Optional[Dict[str, Any]] = None) -> str:
        cmds = build_telegram_commands_for_user(actor) if actor is not None else [
            {"command": c.lstrip("/"), "description": d} for c, d in self.SUPPORTED_COMMANDS
        ]
        lines = ["🧭 <b>Доступные команды Qweser:</b>"]
        for item in cmds:
            lines.append(f"• <code>/{_esc(item['command'])}</code> — {_esc(item['description'])}")
        if actor is not None:
            perms = actor.get("permissions") or get_effective_permissions(actor)
            if perms.get("can_manage_users"):
                lines.append(
                    "\n⚙️ Флаги <code>/flag</code>: <code>can_view_account</code> (алиас <code>account</code>), "
                    "<code>can_invite</code>, <code>can_pause</code>, <code>can_close_all</code>, <code>can_view_tech</code>"
                )
        return "\n".join(lines)

    def _handle_invite_redemption(
        self,
        token: str,
        actor_id: Optional[int],
        username: Optional[str] = None,
        first_name: Optional[str] = None,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        if self.user_store is None or actor_id is None:
            return ("🔒 Доступ к боту предоставляется только по приглашению.", None)

        res = self.user_store.redeem_invite(
            token=token,
            user_id=actor_id,
            username=username,
            first_name=first_name,
        )
        status = res.get("status")
        if status == "redeemed":
            user = res["user"]
            inv = res["invite"]
            self.sync_user_commands(actor_id)

            # Уведомляем создателя инвайта и super_admin (если создатель другой)
            display = self._format_user_display(user)
            notify_text = f"👤 Пользователь <b>{display}</b> (<code>{actor_id}</code>) присоединился как <code>viewer</code>."
            notify_targets: List[int] = []
            creator_id = inv.get("created_by") if isinstance(inv, dict) else None
            if isinstance(creator_id, int) and creator_id != actor_id:
                notify_targets.append(creator_id)
            for u in self.user_store.list_users():
                if u["role"] == ROLE_SUPER_ADMIN and u["user_id"] != actor_id and u["user_id"] not in notify_targets:
                    notify_targets.append(u["user_id"])
            for target_uid in notify_targets:
                self.send_message(notify_text, parse_mode="HTML", chat_id=target_uid)

            welcome = (
                "👋 <b>Добро пожаловать в Qweser!</b>\n\n"
                "Ваш доступ активирован. Доступны просмотр балансов, открытых позиций, "
                "истории сделок и статистики:\n"
                "• <code>/status</code> — состояние счетов\n"
                "• <code>/positions</code> — открытые позиции\n"
                "• <code>/history</code> — история сделок\n"
                "• <code>/stats</code> — статистика\n"
                "• <code>/help</code> — список команд"
            )
            return (welcome, self.get_command_reply_markup("/start"))

        if status == "already_registered":
            if actor_id is not None and actor_id > 0:
                try:
                    self.sync_user_commands(actor_id)
                except Exception as exc:
                    logger.warning(
                        "Best-effort sync_user_commands failed on /start invite for user %s: %s",
                        actor_id,
                        self._mask_secrets(exc),
                    )
            return (
                "✅ У вас уже есть доступ к Qweser. Используйте /status или /help.",
                self.get_command_reply_markup("/start"),
            )

        return (f"⛔ {_esc(res.get('message') or 'Приглашение недействительно.')}", None)

    def handle_incoming_message(
        self,
        text: str,
        chat_id: Optional[Union[str, int]] = None,
        user_id: Optional[Union[str, int]] = None,
        username: Optional[str] = None,
        first_name: Optional[str] = None,
        enforce_auth: bool = True,
        chat_type: Optional[str] = None,
    ) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """
        Process any incoming Telegram message (commands and plain text) with full RBAC.
        Returns `(reply_text, reply_markup)`.
        """
        if chat_type is not None and str(chat_type).strip().lower() != "private":
            return (None, None)
        cleaned = (text or "").strip()
        if not cleaned:
            return (None, None)

        parts = cleaned.split(maxsplit=1)
        first_tok = parts[0]
        arg = parts[1].strip() if len(parts) > 1 else ""
        is_cmd = cleaned.startswith("/")
        command = first_tok.split("@")[0].lower() if is_cmd else ""

        actor: Optional[Dict[str, Any]]
        if not enforce_auth:
            aid = self._resolve_actor_id(chat_id=chat_id, user_id=user_id) or 0
            actor = {
                "user_id": aid,
                "username": username,
                "first_name": first_name,
                "role": ROLE_SUPER_ADMIN,
                "permissions": get_effective_permissions({"role": ROLE_SUPER_ADMIN}),
            }
        else:
            actor = self._get_actor(
                chat_id=chat_id,
                user_id=user_id,
                touch=True,
                username=username,
                first_name=first_name,
            )

        # Invite link activation works for unregistered (and already-registered) users
        if command == "/start" and arg.startswith("inv_"):
            token = arg[4:].strip()
            aid = self._resolve_actor_id(chat_id=chat_id, user_id=user_id)
            return self._handle_invite_redemption(
                token=token,
                actor_id=aid,
                username=username,
                first_name=first_name,
            )

        if actor is None:
            if command == "/start":
                return (self._cmd_start_guest(), self._request_access_markup())
            logger.warning("Unauthorized Telegram message from chat_id=%s user_id=%s", chat_id, user_id)
            return (
                "🔒 Доступ к боту предоставляется только по приглашению. "
                "Нажмите /start, чтобы запросить доступ.",
                None,
            )

        if not is_cmd:
            return (None, None)

        perms = actor.get("permissions") or get_effective_permissions(actor)
        denied_msg = "⛔ Недостаточно прав для выполнения этой команды."

        def _require(perm_key: str, fn: Callable[[], str]) -> str:
            if not perms.get(perm_key, False):
                return denied_msg
            return fn()

        can_tech = bool(perms.get("can_view_tech"))
        can_acc = bool(perms.get("can_view_account"))

        handlers: Dict[str, Callable[[], str]] = {
            "/status": lambda: self._cmd_status(arg, can_view_tech=can_tech, can_view_account=can_acc),
            "/health": lambda: _require("can_view_tech", self._cmd_health),
            "/positions": lambda: self._cmd_positions(arg, can_view_tech=can_tech, can_view_account=can_acc),
            "/history": lambda: self._cmd_history(arg, can_view_tech=can_tech, can_view_account=can_acc),
            "/stats": lambda: self._cmd_stats(arg, can_view_tech=can_tech, can_view_account=can_acc),
            "/pause": lambda: _require("can_pause", lambda: self._cmd_pause(arg)),
            "/resume": lambda: _require("can_pause", lambda: self._cmd_resume(arg)),
            "/close_all": lambda: _require("can_close_all", lambda: self._cmd_close_all(arg)),
            "/invite": lambda: _require("can_invite", lambda: self._cmd_invite(actor)),
            "/users": lambda: _require("can_manage_users", self._cmd_users),
            "/flag": lambda: _require("can_manage_users", lambda: self._cmd_flag(actor, arg)),
            "/kick": lambda: _require("can_manage_users", lambda: self._cmd_kick(actor, arg)),
            "/promote": lambda: _require("can_manage_admins", lambda: self._cmd_promote(actor, arg)),
            "/demote": lambda: _require("can_manage_admins", lambda: self._cmd_demote(actor, arg)),
            "/help": lambda: self._cmd_help(actor),
            "/start": lambda: self._cmd_start_authorized(actor),
        }

        handler = handlers.get(command)
        if handler is None:
            return (f"❓ Неизвестная команда: <code>{_esc(command)}</code>. Используйте /help.", None)

        try:
            reply = handler()
        except AccessError as exc:
            return (f"⛔ {_esc(str(exc))}", None)
        except ValueError as exc:
            return (f"❌ {_esc(str(exc))}", None)
        except Exception as exc:
            logger.error("Error executing Telegram command %s: %s", command, self._mask_secrets(exc), exc_info=True)
            if perms.get("can_view_tech"):
                return (
                    f"❌ Ошибка выполнения команды <code>{_esc(command)}</code>: <i>{_esc(self._mask_secrets(exc))}</i>",
                    None,
                )
            return ("❌ Не удалось выполнить команду. Попробуйте позже.", None)

        markup = self.get_command_reply_markup(cleaned, chat_type=chat_type, chat_id=chat_id)
        return (reply, markup)

    def handle_command(
        self,
        text: str,
        chat_id: Optional[Union[str, int]] = None,
        user_id: Optional[Union[str, int]] = None,
        enforce_auth: bool = True,
        username: Optional[str] = None,
        first_name: Optional[str] = None,
    ) -> Optional[str]:
        """
        Parse and dispatch a Telegram bot command with RBAC enforcement.
        """
        reply, _ = self.handle_incoming_message(
            text=text,
            chat_id=chat_id,
            user_id=user_id,
            username=username,
            first_name=first_name,
            enforce_auth=enforce_auth,
        )
        return reply

    # ------------------------------------------------------------------
    # Background Polling Thread
    # ------------------------------------------------------------------

    def _flush_stale_updates_if_fresh_start(self, url: str) -> None:
        """
        При первом старте без сохранённого tg_update_offset сбрасываем старую очередь,
        чтобы древний /close_all из прошлых сессий не исполнился случайно.
        """
        if self._update_offset is not None:
            return
        try:
            resp = self._poll_session.get(
                url,
                params={"offset": -1, "timeout": 0, "allowed_updates": json.dumps(["message", "callback_query"])},
                timeout=self.request_timeout,
            )
            if resp.ok:
                updates = (resp.json() or {}).get("result", [])
                if updates and isinstance(updates[-1], dict):
                    last_id = updates[-1].get("update_id")
                    if isinstance(last_id, int):
                        self._persist_offset(last_id + 1)
                        logger.info("Telegram startup flush: skipped stale updates up to id=%d", last_id)
        except Exception as exc:
            logger.debug("Telegram startup flush skipped: %s", self._mask_secrets(exc))

    def _poll_loop(self) -> None:
        logger.info("Telegram polling thread started.")
        self.register_commands()
        url = self._api_url("getUpdates")
        self._flush_stale_updates_if_fresh_start(url)

        conflict_backoff = 5.0
        while not self._stop_event.is_set():
            try:
                params: Dict[str, Any] = {
                    "timeout": self.poll_timeout,
                    "allowed_updates": json.dumps(["message", "callback_query"]),
                }
                if self._update_offset is not None:
                    params["offset"] = self._update_offset

                resp = self._poll_session.get(
                    url,
                    params=params,
                    timeout=self.poll_timeout + self.request_timeout,
                )
                if not resp.ok:
                    status = resp.status_code
                    logger.warning(
                        "Telegram getUpdates HTTP %s: %s",
                        status,
                        self._mask_secrets(resp.text[:200]),
                    )
                    if status == 409:
                        # Параллельный инстанс бота на том же токене — экспоненциальный backoff
                        self._stop_event.wait(conflict_backoff)
                        conflict_backoff = min(conflict_backoff * 2.0, 60.0)
                    else:
                        self._stop_event.wait(max(self.poll_interval, 3.0))
                    continue

                conflict_backoff = 5.0
                data = resp.json()
                updates = data.get("result", []) if isinstance(data, dict) else []
                now_epoch = time.time()

                for update in updates:
                    update_id = update.get("update_id")
                    if isinstance(update_id, int):
                        self._persist_offset(update_id + 1)

                    cb_query = update.get("callback_query")
                    if isinstance(cb_query, dict):
                        try:
                            self._handle_callback_query(cb_query)
                        except Exception as cb_exc:
                            logger.error(
                                "Error handling Telegram callback_query: %s",
                                self._mask_secrets(cb_exc),
                                exc_info=True,
                            )
                        continue

                    msg = update.get("message") or {}
                    text = msg.get("text")
                    msg_chat = msg.get("chat") or {}
                    msg_chat_id = msg_chat.get("id")
                    msg_chat_type = str(msg_chat.get("type") or "").strip().lower()
                    sender = msg.get("from") or {}
                    msg_user_id = sender.get("id")
                    msg_username = sender.get("username")
                    msg_first_name = sender.get("first_name")
                    msg_date = msg.get("date")
                    if not text:
                        continue

                    if msg_chat_type and msg_chat_type != "private":
                        logger.debug(
                            "Ignored Telegram message from non-private chat (type=%s, chat_id=%s)",
                            msg_chat_type,
                            msg_chat_id,
                        )
                        continue

                    # Анти-replay: игнорируем команды старше MAX_COMMAND_AGE_SEC (120с)
                    if isinstance(msg_date, (int, float)) and (now_epoch - float(msg_date)) > MAX_COMMAND_AGE_SEC:
                        logger.warning(
                            "Ignored stale Telegram command (%ds old): %s",
                            int(now_epoch - float(msg_date)),
                            str(text)[:40],
                        )
                        continue

                    reply, markup = self.handle_incoming_message(
                        text=text,
                        chat_id=msg_chat_id,
                        user_id=msg_user_id,
                        username=msg_username,
                        first_name=msg_first_name,
                        enforce_auth=True,
                        chat_type=msg_chat_type or None,
                    )
                    if reply and msg_chat_id is not None:
                        self.send_message(reply, parse_mode="HTML", reply_markup=markup, chat_id=msg_chat_id)
                        # Opportunistic first-command menu sync for users not yet synced in this process lifetime
                        aid = self._resolve_actor_id(chat_id=msg_chat_id, user_id=msg_user_id)
                        if (
                            aid is not None
                            and aid > 0
                            and aid not in self._synced_command_users
                            and self.user_store is not None
                            and self.user_store.get_user(aid) is not None
                        ):
                            self.sync_user_commands(aid)

            except requests.RequestException as exc:
                if not self._stop_event.is_set():
                    logger.warning("Telegram polling network error: %s", self._mask_secrets(exc))
                    self._stop_event.wait(max(self.poll_interval, 3.0))
            except Exception as exc:
                if not self._stop_event.is_set():
                    logger.error(
                        "Unexpected error in Telegram polling loop: %s",
                        self._mask_secrets(exc),
                        exc_info=True,
                    )
                    self._stop_event.wait(max(self.poll_interval, 3.0))

        logger.info("Telegram polling thread stopped.")

    def start_polling(self) -> bool:
        """Start background command polling thread. Returns False if not configured."""
        if not self.enabled:
            logger.info("Telegram polling not started (credentials not configured).")
            return False

        if self._poll_thread is not None and self._poll_thread.is_alive():
            return True

        self._stop_event.clear()
        self._poll_session = requests.Session()
        self._poll_thread = threading.Thread(
            target=self._poll_loop,
            name="TelegramPollingThread",
            daemon=True,
        )
        self._poll_thread.start()
        return True

    def stop_polling(self, join_timeout: float = 5.0) -> None:
        """Signal polling thread to stop, close polling session to unblock sockets, and join."""
        self._stop_event.set()
        try:
            self._poll_session.close()
        except Exception:
            pass
        if self._poll_thread is not None and self._poll_thread.is_alive():
            self._poll_thread.join(timeout=join_timeout)
        if self._poll_thread is not None and not self._poll_thread.is_alive():
            self._poll_thread = None
        try:
            self._send_session.close()
        except Exception:
            pass
