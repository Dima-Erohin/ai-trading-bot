import html
import logging
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Union

import requests

from market_regime import get_market_session

logger = logging.getLogger("TelegramController")

TELEGRAM_MAX_MESSAGE_LEN = 4096
MSK_TZ = timezone(timedelta(hours=3))


def _esc(value: Any) -> str:
    """Safely HTML-escape any value for Telegram HTML parse mode."""
    return html.escape("" if value is None else str(value), quote=False)


def _truncate_message(text: str, max_len: int = TELEGRAM_MAX_MESSAGE_LEN) -> str:
    """Truncate text to Telegram's 4096-char limit without exceeding max_len."""
    if len(text) <= max_len:
        return text
    suffix = "\n... [truncated]"
    cutoff = max(0, max_len - len(suffix))
    truncated = text[:cutoff]
    # Avoid cutting inside an HTML tag like <b...
    last_lt = truncated.rfind("<")
    last_gt = truncated.rfind(">")
    if last_lt > last_gt:
        truncated = truncated[:last_lt]
    return truncated + suffix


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


class TelegramController:
    """
    Lightweight Telegram Bot controller using `requests` only.

    Supports:
    - Outbound HTML alerts with auto-truncation (4096 chars) and 2 retries on transient errors.
    - Formatting structured TradeManager event alerts.
    - Background long-polling thread for remote control commands strictly from authorized chat_id.
    - Graceful no-op mode when TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID is not configured.
    """

    SUPPORTED_COMMANDS = (
        ("/status", "Баланс, дневной PnL, сессия, Kill-Switch/пауза, следующий AI-скан"),
        ("/positions", "Открытые позиции и отложенные лимитные ордера"),
        ("/stats", "Статистика из БД: WinRate, Profit Factor, Total R, Max DD"),
        ("/pause", "Поставить на паузу открытие новых сделок"),
        ("/resume", "Снять паузу и возобновить торговлю"),
        ("/close_all", "Экстренно закрыть все позиции и отменить лимитные ордера"),
        ("/help", "Показать список доступных команд"),
    )

    def __init__(
        self,
        bot_token: Optional[str] = None,
        chat_id: Optional[Union[str, int]] = None,
        db: Any = None,
        trade_manager: Any = None,
        get_next_scan_fn: Optional[Callable[[], Optional[datetime]]] = None,
        on_pause: Optional[Callable[[], Any]] = None,
        on_resume: Optional[Callable[[], Any]] = None,
        on_close_all: Optional[Callable[[], Any]] = None,
        api_base_url: str = "https://api.telegram.org",
        request_timeout: float = 10.0,
        poll_timeout: int = 20,
        poll_interval: float = 1.5,
        retry_backoff_sec: float = 0.75,
    ):
        raw_token = bot_token if bot_token is not None else os.getenv("TELEGRAM_BOT_TOKEN", "")
        raw_chat_id = chat_id if chat_id is not None else os.getenv("TELEGRAM_CHAT_ID", "")

        self.bot_token: str = str(raw_token).strip()
        self.chat_id: str = str(raw_chat_id).strip()
        self.enabled: bool = bool(self.bot_token and self.chat_id)

        self.db = db
        self.trade_manager = trade_manager
        self.get_next_scan_fn = get_next_scan_fn
        self.on_pause = on_pause
        self.on_resume = on_resume
        self.on_close_all = on_close_all

        self.api_base_url = api_base_url.rstrip("/")
        self.request_timeout = float(request_timeout)
        self.poll_timeout = int(poll_timeout)
        self.poll_interval = float(poll_interval)
        self.retry_backoff_sec = float(retry_backoff_sec)

        self._session = requests.Session()
        self._stop_event = threading.Event()
        self._poll_thread: Optional[threading.Thread] = None
        self._update_offset: Optional[int] = None

        if not self.enabled:
            logger.info(
                "TelegramController запущен в offline/no-op режиме "
                "(TELEGRAM_BOT_TOKEN или TELEGRAM_CHAT_ID не заданы)."
            )

    def _api_url(self, method: str) -> str:
        return f"{self.api_base_url}/bot{self.bot_token}/{method}"

    def is_authorized(self, chat_id: Union[str, int, None]) -> bool:
        """Strictly verify that incoming command belongs to the configured chat_id."""
        if not self.chat_id or chat_id is None:
            return False
        return str(chat_id).strip() == self.chat_id

    def send_message(self, text: str, parse_mode: str = "HTML") -> bool:
        """
        Send a message to the configured Telegram chat.
        Auto-truncates to 4096 chars and retries twice on transient errors.
        """
        if not self.enabled:
            logger.debug("Telegram disabled (no-op). Message skipped: %s", str(text)[:120])
            return False

        safe_text = _truncate_message(str(text), TELEGRAM_MAX_MESSAGE_LEN)
        payload: Dict[str, Any] = {
            "chat_id": self.chat_id,
            "text": safe_text,
            "disable_web_page_preview": True,
        }
        if parse_mode:
            payload["parse_mode"] = parse_mode

        url = self._api_url("sendMessage")
        max_attempts = 3  # 1 initial + 2 retries

        for attempt in range(1, max_attempts + 1):
            try:
                resp = self._session.post(url, json=payload, timeout=self.request_timeout)
                if resp.ok:
                    return True

                status = resp.status_code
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

                logger.error(
                    "Telegram sendMessage failed HTTP %s: %s",
                    status,
                    resp.text[:300],
                )
                return False
            except requests.RequestException as exc:
                if attempt < max_attempts:
                    delay = self.retry_backoff_sec * attempt
                    logger.warning(
                        "Telegram sendMessage network error (attempt %d/%d): %s. Retrying in %.2fs...",
                        attempt,
                        max_attempts,
                        exc,
                        delay,
                    )
                    time.sleep(delay)
                else:
                    logger.error(
                        "Telegram sendMessage failed after %d attempts: %s",
                        max_attempts,
                        exc,
                    )
                    return False

        return False

    @staticmethod
    def format_event_alert(event: Dict[str, Any]) -> str:
        """
        Format a TradeManager event dict into an HTML-escaped concise Telegram alert.
        Supports: ORDER_PLACED, ORDER_FILLED, ORDER_CANCELLED,
                  BREAKEVEN_MOVED, POSITION_CLOSED, KILL_SWITCH.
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

        symbol = _esc(pick("symbol", "pair", "ticker", default=""))
        side = _esc(str(pick("side", "action", "direction", default="")).upper())
        order_type = _esc(str(pick("order_type", "kind", default="")).upper())
        reason = _esc(pick("reason", "message", "detail", default=""))
        price = pick("price", "entry_price", "fill_price", "close_price")
        sl = pick("stop_loss", "sl", "new_sl")
        tp = pick("take_profit", "tp")
        lots = pick("lots", "volume", "size")
        pnl = pick("pnl", "realized_pnl", "daily_pnl")
        pnl_r = pick("r_multiple", "pnl_r", "r")

        def fmt_num(v: Any, digits: int = 5) -> str:
            if v is None:
                return "—"
            return f"{_as_float(v):.{digits}f}"

        if raw_type == "ORDER_PLACED":
            header = f"📝 <b>ORDER PLACED</b> | <b>{symbol}</b> {side}"
            if order_type:
                header += f" ({order_type})"
            lines = [header]
            if price is not None:
                lines.append(f"💰 Entry: <code>{fmt_num(price)}</code>")
            if sl is not None or tp is not None:
                lines.append(f"🛑 SL: <code>{fmt_num(sl)}</code> | 🎯 TP: <code>{fmt_num(tp)}</code>")
            if lots is not None:
                lines.append(f"📦 Lots: <code>{_as_float(lots):.2f}</code>")
            if reason:
                lines.append(f"ℹ️ <i>{reason}</i>")
            return "\n".join(lines)

        if raw_type == "ORDER_FILLED":
            icon = "🟢" if side in ("LONG", "BUY") else "🔴"
            lines = [f"{icon} <b>ORDER FILLED</b> | <b>{symbol}</b> {side}"]
            if price is not None:
                lines.append(f"💰 Fill: <code>{fmt_num(price)}</code>")
            if sl is not None or tp is not None:
                lines.append(f"🛑 SL: <code>{fmt_num(sl)}</code> | 🎯 TP: <code>{fmt_num(tp)}</code>")
            if lots is not None:
                lines.append(f"📦 Lots: <code>{_as_float(lots):.2f}</code>")
            if reason:
                lines.append(f"ℹ️ <i>{reason}</i>")
            return "\n".join(lines)

        if raw_type == "ORDER_CANCELLED":
            lines = [f"🚫 <b>ORDER CANCELLED</b> | <b>{symbol}</b> {side}".strip()]
            if price is not None:
                lines.append(f"💰 Price: <code>{fmt_num(price)}</code>")
            if reason:
                lines.append(f"📝 Причина: <i>{reason}</i>")
            return "\n".join(lines)

        if raw_type == "BREAKEVEN_MOVED":
            lines = [f"🛡 <b>BREAKEVEN MOVED</b> | <b>{symbol}</b> {side}".strip()]
            if sl is not None:
                lines.append(f"🔒 Новый SL: <code>{fmt_num(sl)}</code>")
            if price is not None:
                lines.append(f"📈 Текущая цена: <code>{fmt_num(price)}</code>")
            if reason:
                lines.append(f"ℹ️ <i>{reason}</i>")
            return "\n".join(lines)

        if raw_type == "POSITION_CLOSED":
            pnl_val = _as_float(pnl, 0.0)
            icon = "✅" if pnl_val >= 0 else "❌"
            lines = [f"{icon} <b>POSITION CLOSED</b> | <b>{symbol}</b> {side}".strip()]
            if price is not None:
                lines.append(f"💰 Close: <code>{fmt_num(price)}</code>")
            pnl_parts = []
            if pnl is not None:
                pnl_parts.append(f"<b>{pnl_val:+.2f}</b>")
            if pnl_r is not None:
                pnl_parts.append(f"(<b>{_as_float(pnl_r):+.2f}R</b>)")
            if pnl_parts:
                lines.append("💵 PnL: " + " ".join(pnl_parts))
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

        # Generic fallback
        lines = [f"🔔 <b>{_esc(raw_type)}</b>"]
        if symbol:
            lines[0] += f" | <b>{symbol}</b>"
        if reason:
            lines.append(f"<i>{reason}</i>")
        return "\n".join(lines)

    def send_event_alert(self, event: Dict[str, Any]) -> bool:
        """Format and send a single event alert."""
        return self.send_message(self.format_event_alert(event), parse_mode="HTML")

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

        if "balance" not in snapshot:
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
                    snapshot["balance"] = getattr(broker, "balance")

        if "balance" not in snapshot and self.db is not None:
            for attr in ("get_balance", "get_account_balance"):
                if hasattr(self.db, attr):
                    try:
                        snapshot["balance"] = getattr(self.db, attr)()
                        break
                    except Exception:
                        pass

        if "daily_pnl" not in snapshot and self.db is not None:
            for attr in ("get_daily_pnl", "get_today_pnl"):
                if hasattr(self.db, attr):
                    try:
                        snapshot["daily_pnl"] = getattr(self.db, attr)()
                        break
                    except Exception:
                        pass

        if "paused" not in snapshot:
            if self.trade_manager is not None:
                if hasattr(self.trade_manager, "is_paused"):
                    val = self.trade_manager.is_paused
                    snapshot["paused"] = val() if callable(val) else bool(val)
                elif hasattr(self.trade_manager, "paused"):
                    snapshot["paused"] = bool(self.trade_manager.paused)
            if "paused" not in snapshot and self.db is not None and hasattr(self.db, "get_state"):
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

    def _cmd_status(self) -> str:
        now_utc = datetime.now(timezone.utc)
        session_name = get_market_session(now_utc)
        snap = self._get_status_snapshot()

        balance = snap.get("balance")
        equity = snap.get("equity")
        daily_pnl = snap.get("daily_pnl")
        paused = bool(snap.get("paused", False))
        kill_switch = bool(snap.get("kill_switch", False))

        balance_str = f"{_as_float(balance):,.2f}" if balance is not None else "N/A"
        equity_str = f" (Equity: {_as_float(equity):,.2f})" if equity is not None else ""
        daily_pnl_str = f"{_as_float(daily_pnl):+.2f}" if daily_pnl is not None else "N/A"

        state_parts: List[str] = []
        if kill_switch:
            state_parts.append("🚨 KILL-SWITCH")
        if paused:
            state_parts.append("⏸ PAUSED")
        if not state_parts:
            state_parts.append("🟢 ACTIVE")

        next_scan_str = "N/A"
        if self.get_next_scan_fn is not None:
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

        lines = [
            "🤖 <b>Kronos Autonomous Bot — Статус</b>",
            f"⚙️ Режим: <b>{_esc(' | '.join(state_parts))}</b>",
            f"🌍 Сессия: <b>{_esc(session_name)}</b>",
            f"💰 Баланс: <code>{_esc(balance_str)}</code>{_esc(equity_str)}",
            f"📈 Дневной PnL: <code>{_esc(daily_pnl_str)}</code>",
            f"🕒 Следующий AI-скан: <code>{_esc(next_scan_str)}</code>",
        ]
        return "\n".join(lines)

    def _cmd_positions(self) -> str:
        open_positions: List[Any] = []
        pending_orders: List[Any] = []

        if self.db is not None:
            if hasattr(self.db, "get_open_positions"):
                try:
                    open_positions = list(self.db.get_open_positions() or [])
                except Exception as exc:
                    logger.warning("db.get_open_positions() failed: %s", exc)
            if hasattr(self.db, "get_pending_orders"):
                try:
                    pending_orders = list(self.db.get_pending_orders() or [])
                except Exception as exc:
                    logger.warning("db.get_pending_orders() failed: %s", exc)
        elif self.trade_manager is not None:
            broker = getattr(self.trade_manager, "broker", None)
            if broker is not None:
                if hasattr(broker, "get_open_positions"):
                    open_positions = list(broker.get_open_positions() or [])
                if hasattr(broker, "get_pending_orders"):
                    pending_orders = list(broker.get_pending_orders() or [])

        lines = ["📊 <b>Позиции и Ордера</b>"]

        if open_positions:
            lines.append(f"\n<b>Открытые позиции ({len(open_positions)}):</b>")
            for pos in open_positions:
                sym = _esc(_extract_field(pos, "symbol", "pair", "ticker", default="?"))
                side = _esc(str(_extract_field(pos, "side", "action", "direction", default="")).upper())
                entry = _as_float(_extract_field(pos, "entry_price", "open_price", "price", default=0.0))
                sl = _as_float(_extract_field(pos, "stop_loss", "sl", default=0.0))
                tp = _as_float(_extract_field(pos, "take_profit", "tp", default=0.0))
                lots = _as_float(_extract_field(pos, "lots", "volume", default=0.0))
                upnl = _extract_field(pos, "unrealized_pnl", "floating_pnl", "pnl")
                upnl_part = f" | PnL: <b>{_as_float(upnl):+.2f}</b>" if upnl is not None else ""
                lines.append(
                    f"• <b>{sym}</b> {side} ({lots:.2f} lot) @ <code>{entry:.5f}</code> "
                    f"| SL: <code>{sl:.5f}</code> | TP: <code>{tp:.5f}</code>{upnl_part}"
                )
        else:
            lines.append("\nОткрытых позиций нет.")

        if pending_orders:
            lines.append(f"\n<b>Отложенные лимитные ордера ({len(pending_orders)}):</b>")
            for order in pending_orders:
                sym = _esc(_extract_field(order, "symbol", "pair", "ticker", default="?"))
                side = _esc(str(_extract_field(order, "side", "action", "direction", default="")).upper())
                price = _as_float(_extract_field(order, "limit_price", "entry_price", "price", default=0.0))
                sl = _as_float(_extract_field(order, "stop_loss", "sl", default=0.0))
                tp = _as_float(_extract_field(order, "take_profit", "tp", default=0.0))
                lines.append(
                    f"• ⏳ <b>{sym}</b> {side} LIMIT @ <code>{price:.5f}</code> "
                    f"| SL: <code>{sl:.5f}</code> | TP: <code>{tp:.5f}</code>"
                )
        else:
            lines.append("Отложенных ордеров нет.")

        return "\n".join(lines)

    def _cmd_stats(self) -> str:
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
        win_rate = _as_float(_extract_field(stats, "win_rate", "winrate", "win_rate_pct", default=0.0))
        # Normalize 0..1 ratio to percentage if needed
        if 0.0 < win_rate <= 1.0 and "win_rate_pct" not in stats:
            win_rate *= 100.0
        profit_factor = _as_float(_extract_field(stats, "profit_factor", "pf", default=0.0))
        total_r = _as_float(_extract_field(stats, "total_r", "net_r", "r_total", default=0.0))
        max_dd = _as_float(_extract_field(stats, "max_drawdown_pct", "max_dd_pct", "max_dd", default=0.0))
        total_pnl = _extract_field(stats, "total_pnl", "net_pnl")

        lines = [
            "📈 <b>Статистика торговли</b>",
            f"🔢 Всего сделок: <b>{total_trades}</b>",
            f"🎯 WinRate: <b>{win_rate:.1f}%</b>",
            f"⚖️ Profit Factor: <b>{profit_factor:.2f}</b>",
            f"📐 Total R: <b>{total_r:+.2f}R</b>",
            f"📉 Max DD: <b>{max_dd:.2f}%</b>",
        ]
        if total_pnl is not None:
            lines.append(f"💵 Net PnL: <b>{_as_float(total_pnl):+.2f}</b>")
        return "\n".join(lines)

    def _cmd_pause(self) -> str:
        if self.on_pause is not None:
            self.on_pause()
        elif self.trade_manager is not None and hasattr(self.trade_manager, "pause"):
            self.trade_manager.pause()
        elif self.db is not None and hasattr(self.db, "set_state"):
            self.db.set_state("paused", "1")
        else:
            return "⚠️ Не удалось поставить на паузу: TradeManager/DB не подключены."
        return "⏸ <b>Торговля поставлена на паузу.</b> Новые входы отключены; текущие позиции продолжают сопровождаться."

    def _cmd_resume(self) -> str:
        if self.on_resume is not None:
            self.on_resume()
        elif self.trade_manager is not None and hasattr(self.trade_manager, "resume"):
            self.trade_manager.resume()
        elif self.db is not None and hasattr(self.db, "set_state"):
            self.db.set_state("paused", "0")
        else:
            return "⚠️ Не удалось снять паузу: TradeManager/DB не подключены."
        return "▶️ <b>Торговля возобновлена.</b> Пауза снята, новые AI-сигналы снова разрешены."

    def _cmd_close_all(self) -> str:
        result: Any = None
        if self.on_close_all is not None:
            result = self.on_close_all()
        elif self.trade_manager is not None and hasattr(self.trade_manager, "emergency_close_all"):
            result = self.trade_manager.emergency_close_all()
        else:
            return "⚠️ Не удалось выполнить /close_all: TradeManager не подключён."

        if isinstance(result, dict):
            closed = result.get("closed_positions", result.get("closed", 0))
            cancelled = result.get("cancelled_orders", result.get("cancelled", 0))
            return (
                f"🛑 <b>Экстренное закрытие выполнено.</b>\n"
                f"Закрыто позиций: <b>{_esc(closed)}</b> | Отменено ордеров: <b>{_esc(cancelled)}</b>"
            )
        if isinstance(result, list):
            return f"🛑 <b>Экстренное закрытие выполнено.</b> Событий обработано: <b>{len(result)}</b>."
        return "🛑 <b>Экстренное закрытие выполнено.</b> Все открытые позиции и лимитные ордера закрыты."

    def _cmd_help(self) -> str:
        lines = ["🧭 <b>Команды управления Kronos Bot:</b>"]
        for cmd, desc in self.SUPPORTED_COMMANDS:
            lines.append(f"• <code>{_esc(cmd)}</code> — {_esc(desc)}")
        return "\n".join(lines)

    def handle_command(
        self,
        text: str,
        chat_id: Optional[Union[str, int]] = None,
        enforce_auth: bool = True,
    ) -> Optional[str]:
        """
        Parse and dispatch a Telegram bot command.
        If `enforce_auth` is True (default), commands from unauthorized chats return None.
        """
        if enforce_auth and not self.is_authorized(chat_id):
            logger.warning("Ignored unauthorized Telegram command from chat_id=%s", chat_id)
            return None

        cleaned = (text or "").strip()
        if not cleaned.startswith("/"):
            return None

        # Extract base command without arguments or @BotName suffix
        token = cleaned.split()[0]
        command = token.split("@")[0].lower()

        handlers: Dict[str, Callable[[], str]] = {
            "/status": self._cmd_status,
            "/positions": self._cmd_positions,
            "/stats": self._cmd_stats,
            "/pause": self._cmd_pause,
            "/resume": self._cmd_resume,
            "/close_all": self._cmd_close_all,
            "/help": self._cmd_help,
            "/start": self._cmd_help,
        }

        handler = handlers.get(command)
        if handler is None:
            return f"❓ Неизвестная команда: <code>{_esc(command)}</code>. Используйте /help."

        try:
            return handler()
        except Exception as exc:
            logger.error("Error executing Telegram command %s: %s", command, exc, exc_info=True)
            return f"❌ Ошибка выполнения команды <code>{_esc(command)}</code>: <i>{_esc(exc)}</i>"

    # ------------------------------------------------------------------
    # Background Polling Thread
    # ------------------------------------------------------------------

    def _poll_loop(self) -> None:
        logger.info("Telegram polling thread started.")
        url = self._api_url("getUpdates")

        while not self._stop_event.is_set():
            try:
                params: Dict[str, Any] = {
                    "timeout": self.poll_timeout,
                    "allowed_updates": ["message"],
                }
                if self._update_offset is not None:
                    params["offset"] = self._update_offset

                resp = self._session.get(
                    url,
                    params=params,
                    timeout=self.poll_timeout + self.request_timeout,
                )
                if not resp.ok:
                    logger.warning("Telegram getUpdates HTTP %s: %s", resp.status_code, resp.text[:200])
                    self._stop_event.wait(max(self.poll_interval, 3.0))
                    continue

                data = resp.json()
                updates = data.get("result", []) if isinstance(data, dict) else []
                for update in updates:
                    update_id = update.get("update_id")
                    if isinstance(update_id, int):
                        self._update_offset = update_id + 1

                    msg = update.get("message") or {}
                    text = msg.get("text")
                    msg_chat_id = (msg.get("chat") or {}).get("id")
                    if not text:
                        continue

                    reply = self.handle_command(text=text, chat_id=msg_chat_id, enforce_auth=True)
                    if reply:
                        self.send_message(reply, parse_mode="HTML")

            except requests.RequestException as exc:
                if not self._stop_event.is_set():
                    logger.warning("Telegram polling network error: %s", exc)
                    self._stop_event.wait(max(self.poll_interval, 3.0))
            except Exception as exc:
                if not self._stop_event.is_set():
                    logger.error("Unexpected error in Telegram polling loop: %s", exc, exc_info=True)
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
        self._poll_thread = threading.Thread(
            target=self._poll_loop,
            name="TelegramPollingThread",
            daemon=True,
        )
        self._poll_thread.start()
        return True

    def stop_polling(self, join_timeout: float = 5.0) -> None:
        """Signal the background polling thread to stop and wait briefly."""
        self._stop_event.set()
        if self._poll_thread is not None and self._poll_thread.is_alive():
            self._poll_thread.join(timeout=join_timeout)
        self._poll_thread = None
