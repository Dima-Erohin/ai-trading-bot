import inspect
import logging
import math
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import config
from market_regime import (
    compute_trading_hours_between,
    get_market_session,
    get_spread_pips,
    is_instrument_session_open,
    strip_broker_suffix,
)

logger = logging.getLogger("TradeManager")

_DATA_PROVIDER_CLS = None
_DATA_PROVIDER_CHECKED = False


def _get_data_provider_cls() -> Optional[Any]:
    """Лениво импортирует DataProvider, чтобы TradeManager работал даже без yfinance/pandas."""
    global _DATA_PROVIDER_CLS, _DATA_PROVIDER_CHECKED
    if not _DATA_PROVIDER_CHECKED:
        _DATA_PROVIDER_CHECKED = True
        try:
            from data_provider import DataProvider  # type: ignore

            _DATA_PROVIDER_CLS = DataProvider
        except Exception:
            _DATA_PROVIDER_CLS = None
    return _DATA_PROVIDER_CLS


def _get_display_symbol(ticker: str) -> str:
    dp_cls = _get_data_provider_cls()
    if dp_cls is not None:
        return str(dp_cls.get_display_symbol(ticker))
    raw = str(ticker).replace("=X", "")
    if len(raw) == 6:
        return f"{raw[:3]}/{raw[3:]}"
    return raw


def _get_pip_size(symbol: str) -> float:
    dp_cls = _get_data_provider_cls()
    if dp_cls is not None:
        return float(dp_cls.get_pip_size(symbol))
    return 0.01 if "JPY" in str(symbol).upper() else 0.0001


def _get_price_decimals(symbol: str) -> int:
    dp_cls = _get_data_provider_cls()
    if dp_cls is not None:
        return int(dp_cls.get_price_decimals(symbol))
    return 3 if "JPY" in str(symbol).upper() else 5


def _to_utc(now_utc: Optional[datetime] = None) -> datetime:
    """Приводит datetime к tz-aware UTC (naive трактуется как UTC)."""
    if now_utc is None:
        return datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        return now_utc.replace(tzinfo=timezone.utc)
    return now_utc.astimezone(timezone.utc)


def _parse_utc_datetime(value: Any) -> Optional[datetime]:
    """Парсит datetime, ISO-строку или Unix-таймстамп в tz-aware UTC datetime."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return _to_utc(value)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
            return _to_utc(dt)
        except ValueError:
            return None
    return None


def _is_valid_price(value: Any) -> bool:
    """Проверяет, что значение цены является конечным положительным числом."""
    if value is None or isinstance(value, bool):
        return False
    try:
        num = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(num) and num > 0.0


def _to_optional_float(value: Any) -> Optional[float]:
    """Безопасно конвертирует значение в конечный float или None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _normalize_ticker_key(ticker: str) -> str:
    """Нормализует тикер для сопоставления ('EUR/USD', 'EURUSDm', 'EURUSD=X', 'XAUUSD.m', 'US500')."""
    return strip_broker_suffix(ticker)


def _extract_quote_prices(
    quote: Dict[str, Any],
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float], Optional[float]]:
    """Извлекает (bid, ask, mid, high, low) с безопасными фоллбэками."""
    bid = _to_optional_float(quote.get("bid"))
    ask = _to_optional_float(quote.get("ask"))
    mid = _to_optional_float(quote.get("mid"))
    high = _to_optional_float(quote.get("high"))
    low = _to_optional_float(quote.get("low"))

    if mid is None and bid is not None and ask is not None:
        mid = (bid + ask) / 2.0
    if bid is None and mid is not None:
        bid = mid
    if ask is None and mid is not None:
        ask = mid

    return bid, ask, mid, high, low


def _make_event(
    event_type: str,
    ticker: str,
    symbol: str,
    message: str,
    data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Формирует структурированное событие для логирования и отправки в Telegram."""
    return {
        "type": event_type,
        "ticker": ticker,
        "symbol": symbol,
        "message": message,
        "data": data if data is not None else {},
    }


def _cfg_float(upper_name: str, lower_name: str, default: float) -> float:
    """Читает числовой параметр из config (UPPER или lower) с фоллбэком на default."""
    val = getattr(config, upper_name, getattr(config, lower_name, default))
    return float(default if val is None else val)


def _normalize_signal_rejection_reason(raw_reason: Optional[str]) -> str:
    """Нормализует текст причины отклонения риск-менеджера к компактному машинному коду (T31)."""
    text = str(raw_reason or "").strip()
    if not text:
        return "RISK_REJECTED"
    up = text.upper()
    known_codes = (
        "EQUITY_KILL_SWITCH",
        "MAX_OPEN_POSITIONS",
        "MAX_TOTAL_OPEN_RISK",
        "CURRENCY_CORRELATION",
        "NEWS_BLOCKED",
        "INVALID_GEOMETRY",
        "DUPLICATE_SYMBOL",
        "LOW_CONFIDENCE",
        "PREDICTED_STOP_HIT",
        "DAILY_RESET_BLOCKED",
        "RECONCILE_BLOCKED",
        "DAILY_RISK_BUDGET",
        "ACTIVE_ORDER_INTENTS",
        "UNPROTECTED_EXPOSURE",
        "LOT_SIZE_ZERO",
        "ORDER_ERROR",
        "PAUSED",
        "ADX_TOO_HIGH",
        "SL_ATR_TOO_TIGHT",
        "SL_ATR_TOO_WIDE",
        "SPREAD_TO_SL_TOO_HIGH",
        "LIVE_SPREAD_TO_SL_TOO_HIGH",
        "SCREENER_RANK_TOO_LOW",
    )
    if up in known_codes:
        return up
    if "LIVE_SPREAD_TO_SL_TOO_HIGH" in up:
        return "LIVE_SPREAD_TO_SL_TOO_HIGH"
    if "SPREAD_TO_SL_TOO_HIGH" in up:
        return "SPREAD_TO_SL_TOO_HIGH"
    if "ADX_TOO_HIGH" in up:
        return "ADX_TOO_HIGH"
    if "SL_ATR_TOO_TIGHT" in up:
        return "SL_ATR_TOO_TIGHT"
    if "SL_ATR_TOO_WIDE" in up:
        return "SL_ATR_TOO_WIDE"
    if "KILL-SWITCH" in up or "KILL_SWITCH" in up or "EQUITY" in up:
        return "EQUITY_KILL_SWITCH"
    if "ВАЛЮТ" in up or "КОРРЕЛЯЦ" in up or "CORRELAT" in up:
        return "CURRENCY_CORRELATION"
    if "СОВОКУПНОГО ОТКРЫТОГО РИСКА" in up or "TOTAL_OPEN_RISK" in up:
        return "MAX_TOTAL_OPEN_RISK"
    if "ЛИМИТ ОТКРЫТЫХ" in up or ("МАКСИМУМ" in up and "ПОЗИЦ" in up) or "MAX_OPEN_POSITIONS" in up:
        return "MAX_OPEN_POSITIONS"
    if "ОСТАТОК ДНЕВНОГО РИСК-БЮДЖЕТА" in up or ("DAILY" in up and "BUDGET" in up):
        return "DAILY_RISK_BUDGET"
    if "УЖЕ ЕСТЬ ОТКРЫТАЯ ПОЗИЦИЯ" in up or ("УЖЕ ЕСТЬ" in up and "ОРДЕР" in up) or "DUPLICATE" in up:
        return "DUPLICATE_SYMBOL"
    if "ORDER_INTENTS" in up or ("НЕЗАКРЫТЫЕ" in up and "INTENT" in up):
        return "ACTIVE_ORDER_INTENTS"
    if "БЕЗ СЕРВЕРНОГО SL" in up or "НЕИЗВЕСТНЫМ РИСКОМ" in up or "UNPROTECTED" in up:
        return "UNPROTECTED_EXPOSURE"
    if "ПАУЗ" in up or "PAUS" in up:
        return "PAUSED"
    if "НОВОСТ" in up or "NEWS" in up:
        return "NEWS_BLOCKED"
    if "ЛОТ <= 0" in up or ("LOT" in up and "<= 0" in up):
        return "LOT_SIZE_ZERO"
    return "RISK_REJECTED"


class TradeManager:
    """
    Быстрый контур исполнения и сопровождения сделок (без AI):
    - Обрабатывает входящие AI-сигналы (Market LONG/SHORT и Limit WAIT_PULLBACK)
    - Защищает открытые позиции от сильного консенсусного разворота
    - Сопровождает ордера и позиции на каждом тике: TTL лимиток, отмена при уходе >= 50% к TP,
      консервативная проверка SL -> TP, перевод в Breakeven (+1.0 R), Time-Exit (16h)
    """

    def __init__(
        self,
        broker: Any,
        risk_manager: Any,
        news_filter: Optional[Any] = None,
        limit_order_ttl_hours: Optional[float] = None,
        limit_cancel_progress_pct: Optional[float] = None,
        breakeven_trigger_r: Optional[float] = None,
        max_hold_hours: Optional[float] = None,
        reversal_consensus_threshold: Optional[float] = None,
        news_before_hours: Optional[float] = None,
        news_after_hours: Optional[float] = None,
        market_closed_retry_cooldown_sec: Optional[float] = None,
    ):
        self.broker = broker
        self.risk_manager = risk_manager
        self.news_filter = news_filter

        self.limit_order_ttl_hours: float = (
            float(limit_order_ttl_hours)
            if limit_order_ttl_hours is not None
            else _cfg_float("LIMIT_ORDER_TTL_HOURS", "limit_order_ttl_hours", 4.0)
        )
        self.limit_cancel_progress_pct: float = (
            float(limit_cancel_progress_pct)
            if limit_cancel_progress_pct is not None
            else _cfg_float("LIMIT_CANCEL_PROGRESS_PCT", "limit_cancel_progress_pct", 0.50)
        )
        self.breakeven_trigger_r: float = (
            float(breakeven_trigger_r)
            if breakeven_trigger_r is not None
            else _cfg_float("BREAKEVEN_TRIGGER_R", "breakeven_trigger_r", 1.0)
        )
        self.max_hold_hours: float = (
            float(max_hold_hours)
            if max_hold_hours is not None
            else _cfg_float("MAX_HOLD_HOURS", "max_hold_hours", 16.0)
        )
        self.reversal_consensus_threshold: float = (
            float(reversal_consensus_threshold)
            if reversal_consensus_threshold is not None
            else _cfg_float("REVERSAL_CONSENSUS_THRESHOLD", "reversal_consensus_threshold", 0.80)
        )
        self.news_before_hours: Optional[float] = (
            float(news_before_hours)
            if news_before_hours is not None
            else getattr(config, "NEWS_BLOCK_BEFORE_HOURS", getattr(config, "NEWS_BEFORE_HOURS", None))
        )
        self.news_after_hours: Optional[float] = (
            float(news_after_hours)
            if news_after_hours is not None
            else getattr(config, "NEWS_BLOCK_AFTER_HOURS", getattr(config, "NEWS_AFTER_HOURS", None))
        )
        self.market_closed_retry_cooldown_sec: float = (
            float(market_closed_retry_cooldown_sec)
            if market_closed_retry_cooldown_sec is not None
            else _cfg_float("MARKET_CLOSED_RETRY_COOLDOWN_SEC", "market_closed_retry_cooldown_sec", 300.0)
        )
        self._deferred_market_closed: Dict[Tuple[str, Any], datetime] = {}
        self._deferred_session_logged: set = set()
        self._manual_paused: bool = False
        self._last_reconcile_ok: bool = True
        self._last_reconcile_error: Optional[str] = None
        self._last_daily_reset_ok: bool = True
        self._last_daily_reset_error: Optional[str] = None
        self.last_emergency_close_report: Optional[Dict[str, Any]] = None
        self.signal_audit_log: List[Dict[str, Any]] = []
        self._lock = threading.RLock()

    def _record_signal_audit(
        self,
        *,
        now: datetime,
        sig: Dict[str, Any],
        ticker: str,
        symbol: str,
        action: str,
        decision: str,
        direction: Optional[str] = None,
        rejection_reason: Optional[str] = None,
        detail: Optional[str] = None,
    ) -> None:
        """Фиксирует принятие/отклонение кандидата в памяти и в SQLite signal_audit (T31)."""
        raw_rank = sig.get("rank", sig.get("screener_rank"))
        rank_val: Optional[int] = None
        if raw_rank is not None:
            try:
                rank_val = int(raw_rank)
            except (TypeError, ValueError):
                rank_val = None
        conf_val = _to_optional_float(sig.get("confidence_score"))
        rrr_val = _to_optional_float(
            sig.get("pullback_rrr") if action == "WAIT_PULLBACK" and sig.get("pullback_rrr") is not None else sig.get("risk_reward_ratio")
        )
        norm_reason = (
            _normalize_signal_rejection_reason(rejection_reason)
            if decision == "REJECTED"
            else None
        )
        details_payload: Optional[Dict[str, Any]] = None
        if detail or (rejection_reason and norm_reason and str(rejection_reason) != norm_reason):
            details_payload = {
                "raw_reason": str(detail or rejection_reason),
            }
        rec = {
            "timestamp_utc": now.isoformat(),
            "ticker": ticker,
            "symbol": symbol,
            "rank": rank_val,
            "action": action,
            "direction": direction,
            "confidence_score": conf_val,
            "rrr": rrr_val,
            "decision": decision,
            "rejection_reason": norm_reason,
            "details": details_payload,
        }
        self.signal_audit_log.append(rec)
        db = getattr(self.broker, "db", None)
        log_fn = getattr(db, "log_signal_audit", None) if db is not None else None
        if callable(log_fn):
            try:
                log_fn(
                    ticker=ticker,
                    symbol=symbol,
                    action=action,
                    decision=decision,
                    rank=rank_val,
                    direction=direction,
                    confidence_score=conf_val,
                    rrr=rrr_val,
                    rejection_reason=norm_reason,
                    details=details_payload,
                    timestamp_utc=now,
                )
            except Exception as exc:
                logger.warning(f"[TradeManager] Не удалось записать signal_audit для {symbol}: {exc}")

    def _maybe_reset_daily_state(self, now: datetime) -> bool:
        """
        Сбрасывает дневную статистику в SQLite при наступлении нового дня UTC (00:00 UTC),
        предварительно запрашивая свежий снимок счёта у брокера (broker.get_account_info()).
        Базой нового дня всегда является свежий Balance на 00:00 UTC.
        При сбое получения свежего снимка не фиксирует устаревшую базу из SQLite и возвращает False.
        """
        db = getattr(self.broker, "db", None)
        if db is None:
            self._last_daily_reset_ok = True
            self._last_daily_reset_error = None
            return True

        reset_fn = None
        for method_name in ("reset_daily_counters_if_new_day", "reset_daily_state_if_new_day"):
            candidate = getattr(db, method_name, None)
            if callable(candidate):
                reset_fn = candidate
                break
        if reset_fn is None:
            self._last_daily_reset_ok = True
            self._last_daily_reset_error = None
            return True

        # Проверяем, действительно ли наступил новый торговый день UTC
        target_date = now.strftime("%Y-%m-%d")
        get_db_state = getattr(db, "get_account_state", None)
        if callable(get_db_state):
            try:
                db_state = get_db_state() or {}
                cur_date = str(db_state.get("daily_date_utc") or "")
                if cur_date and target_date <= cur_date:
                    self._last_daily_reset_ok = True
                    self._last_daily_reset_error = None
                    return True
            except Exception as exc:
                self._last_daily_reset_ok = False
                self._last_daily_reset_error = f"Ошибка чтения daily_date_utc из SQLite: {exc}"
                logger.warning(f"[TradeManager] {self._last_daily_reset_error}")
                return False

        # Наступил новый день UTC: сначала получаем свежий снимок счёта от брокера
        try:
            fresh_info = self.broker.get_account_info()
        except Exception as exc:
            self._last_daily_reset_ok = False
            self._last_daily_reset_error = (
                f"Сбой получения свежего снимка счёта при смене дня UTC ({target_date}): {exc}"
            )
            logger.error(f"[TradeManager] {self._last_daily_reset_error}")
            return False

        fresh_balance = (
            _to_optional_float(fresh_info.get("balance"))
            if isinstance(fresh_info, dict)
            else None
        )
        if fresh_balance is None or fresh_balance <= 0.0:
            self._last_daily_reset_ok = False
            self._last_daily_reset_error = (
                f"Невалидный снимок счёта при смене дня UTC ({target_date}): "
                f"balance={fresh_info.get('balance') if isinstance(fresh_info, dict) else fresh_info!r}"
            )
            logger.error(f"[TradeManager] {self._last_daily_reset_error}")
            return False

        try:
            accepts_fresh_bal = False
            try:
                sig = inspect.signature(reset_fn)
                accepts_fresh_bal = (
                    "fresh_balance" in sig.parameters
                    or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                )
            except (TypeError, ValueError):
                accepts_fresh_bal = False

            if accepts_fresh_bal:
                reset_fn(now, fresh_balance=fresh_balance)
            else:
                if callable(getattr(db, "update_account_state", None)):
                    db.update_account_state(balance=fresh_balance, updated_at_utc=now)
                reset_fn(now)
            self._last_daily_reset_ok = True
            self._last_daily_reset_error = None
            return True
        except Exception as exc:
            self._last_daily_reset_ok = False
            self._last_daily_reset_error = f"Ошибка daily reset ({target_date}): {exc}"
            logger.warning(f"[TradeManager] {self._last_daily_reset_error}")
            return False

    def _is_kill_switch_pause(self, account_state: Dict[str, Any]) -> bool:
        """
        Определяет, вызвана ли текущая пауза именно Kill-Switch (а НЕ обычной ручной паузой /pause).
        """
        if not bool(account_state.get("is_paused", False)):
            return False
        pause_reason = str(account_state.get("pause_reason") or "").strip()
        reason_up = pause_reason.upper()
        if reason_up.startswith("MANUAL"):
            return False
        if "KILL-SWITCH" in reason_up or "KILL_SWITCH" in reason_up:
            return True
        if callable(getattr(self.risk_manager, "check_kill_switch", None)):
            probe_state = dict(account_state)
            probe_state["is_paused"] = False
            blocked, _ = self.risk_manager.check_kill_switch(probe_state)
            return bool(blocked)
        return False

    def _cancel_pending_orders_on_kill_switch(self, now: datetime) -> List[Dict[str, Any]]:
        """
        Отменяет все активные PENDING-ордера при активации Kill-Switch (T14 / X-5 / S4),
        уважая закрытие сессии инструмента и cooldown 10018 MARKET_CLOSED (T24),
        изолируя ошибки по каждому ордеру и фиксируя ORDER_ERROR при сбое отмены или гонке исполнения.
        """
        events: List[Dict[str, Any]] = []
        try:
            pending_orders = list(self.broker.get_pending_orders() or [])
        except Exception as exc:
            err_msg = f"[ERROR] Kill-Switch: не удалось получить список PENDING-ордеров: {exc}"
            logger.error(err_msg)
            events.append(
                _make_event(
                    "ORDER_ERROR",
                    "",
                    "SYSTEM",
                    err_msg,
                    {"operation": "KILL_SWITCH_LIST_PENDING", "error": str(exc)},
                )
            )
            return events

        db = getattr(self.broker, "db", None)
        for order in pending_orders:
            order_id = order["id"]
            ticker = str(order.get("ticker", ""))
            symbol = str(order.get("symbol") or _get_display_symbol(ticker))
            direction = str(order.get("direction", "")).upper()
            defer_key = ("KILL_SWITCH", order_id)

            retry_until = self._deferred_market_closed.get(defer_key)
            if retry_until is not None and now < retry_until:
                continue

            tradable, closed_reason = self._is_instrument_tradable_now(ticker, now)
            if not tradable:
                if defer_key not in self._deferred_session_logged:
                    logger.info(
                        f"[KILL_SWITCH:DEFERRED] Лимитка {direction} {symbol} (#{order_id}): "
                        f"{closed_reason} — отмена по Kill-Switch отложена до открытия сессии."
                    )
                    self._deferred_session_logged.add(defer_key)
                continue

            try:
                cancelled = self.broker.cancel_order(order_id, "KILL_SWITCH", now_utc=now)
                if cancelled:
                    self._deferred_market_closed.pop(defer_key, None)
                    self._deferred_session_logged.discard(defer_key)
                    msg = f"[KILL_SWITCH] Отменен лимитный ордер {direction} {symbol} (#{order_id})"
                    logger.warning(msg)
                    events.append(
                        _make_event(
                            "ORDER_CANCELLED",
                            ticker,
                            symbol,
                            msg,
                            {
                                "order_id": order_id,
                                "order_type": "LIMIT",
                                "direction": direction,
                                "price": order.get("entry_price"),
                                "reason": "KILL_SWITCH",
                            },
                        )
                    )
                elif getattr(self.broker, "last_cancel_retcode", None) == 10018:
                    next_try = now + timedelta(seconds=self.market_closed_retry_cooldown_sec)
                    self._deferred_market_closed[defer_key] = next_try
                    logger.info(
                        f"[KILL_SWITCH:DEFERRED] Лимитка {direction} {symbol} (#{order_id}): "
                        f"10018 MARKET_CLOSED — повтор отмены не ранее {next_try.strftime('%H:%M:%S UTC')}."
                    )
                else:
                    refreshed_status: Optional[str] = None
                    if db is not None and callable(getattr(db, "get_order", None)):
                        refreshed = db.get_order(order_id)
                        if refreshed is not None:
                            refreshed_status = str(refreshed.get("status") or "").upper()
                    if refreshed_status == "FILLED":
                        err_msg = (
                            f"[ERROR] Kill-Switch: лимитный ордер {direction} {symbol} (#{order_id}) "
                            "успел исполниться (FILLED) во время отмены"
                        )
                    else:
                        err_msg = (
                            f"[ERROR] Kill-Switch: не удалось отменить лимитный ордер "
                            f"{direction} {symbol} (#{order_id}): cancel_order вернул False "
                            f"(status={refreshed_status or 'UNKNOWN'})"
                        )
                    logger.error(err_msg)
                    events.append(
                        _make_event(
                            "ORDER_ERROR",
                            ticker,
                            symbol,
                            err_msg,
                            {
                                "operation": "KILL_SWITCH_CANCEL",
                                "order_id": order_id,
                                "status": refreshed_status,
                                "error": err_msg,
                            },
                        )
                    )
            except Exception as exc:
                if self._is_market_closed_error(exc):
                    next_try = now + timedelta(seconds=self.market_closed_retry_cooldown_sec)
                    self._deferred_market_closed[defer_key] = next_try
                    logger.info(
                        f"[KILL_SWITCH:DEFERRED] Лимитка {direction} {symbol} (#{order_id}): "
                        f"рынок закрыт ({exc}) — повтор отмены не ранее {next_try.strftime('%H:%M:%S UTC')}."
                    )
                    continue
                err_msg = f"[ERROR] Kill-Switch: ошибка отмены лимитного ордера {symbol} (#{order_id}): {exc}"
                logger.error(err_msg)
                events.append(
                    _make_event(
                        "ORDER_ERROR",
                        ticker,
                        symbol,
                        err_msg,
                        {
                            "operation": "KILL_SWITCH_CANCEL",
                            "order_id": order_id,
                            "error": str(exc),
                        },
                    )
                )

        return events

    def _maybe_trigger_kill_switch(
        self,
        now: datetime,
        *,
        retry_paused_pending: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Проверяет срабатывание Kill-Switch, ставит счет на паузу и немедленно
        отменяет все активные PENDING-ордера на сервере (T14 / X-5).
        Если счёт уже стоит на паузе по причине Kill-Switch и остались неотменённые
        PENDING-ордера (например, после 10018 MARKET_CLOSED или сбоя IPC), продолжает
        повторять их отмену на следующих тиках до обнуления (S4).
        """
        if not callable(getattr(self.risk_manager, "check_kill_switch", None)):
            return []

        try:
            account_state = self.broker.get_account_info() or {}
        except Exception as exc:
            logger.warning(f"[TradeManager] Ошибка чтения account_info в Kill-Switch: {exc}")
            return []

        if bool(account_state.get("is_paused", False)):
            if retry_paused_pending and self._is_kill_switch_pause(account_state):
                try:
                    pending = self.broker.get_pending_orders() or []
                except Exception as exc:
                    err_msg = f"[ERROR] Kill-Switch: не удалось получить список PENDING-ордеров: {exc}"
                    logger.error(err_msg)
                    return [
                        _make_event(
                            "ORDER_ERROR",
                            "",
                            "SYSTEM",
                            err_msg,
                            {"operation": "KILL_SWITCH_LIST_PENDING", "error": str(exc)},
                        )
                    ]
                if pending:
                    return self._cancel_pending_orders_on_kill_switch(now)
            return []

        blocked, reason = self.risk_manager.check_kill_switch(account_state)
        if not blocked:
            return []

        db = getattr(self.broker, "db", None)
        if db is not None and callable(getattr(db, "update_account_state", None)):
            try:
                db.update_account_state(
                    is_paused=True,
                    pause_reason=reason,
                    updated_at_utc=now,
                )
                if callable(getattr(db, "log_event", None)):
                    db.log_event(
                        event_type="KILL_SWITCH",
                        message=reason,
                        payload={
                            "daily_pnl": account_state.get("daily_pnl"),
                            "consecutive_losses": account_state.get("consecutive_losses"),
                        },
                        timestamp_utc=now,
                    )
            except Exception as exc:
                logger.warning(f"[TradeManager] Не удалось сохранить Kill-Switch в БД: {exc}")

        msg = f"[KILL_SWITCH] {reason}"
        logger.warning(msg)
        events: List[Dict[str, Any]] = [
            _make_event(
                "KILL_SWITCH",
                "",
                "SYSTEM",
                msg,
                {
                    "reason": reason,
                    "pnl": account_state.get("daily_pnl"),
                    "daily_pnl": account_state.get("daily_pnl"),
                    "consecutive_losses": account_state.get("consecutive_losses"),
                },
            )
        ]
        events.extend(self._cancel_pending_orders_on_kill_switch(now))
        return events

    def pause(self, reason: str = "MANUAL: Пауза пользователем") -> None:
        """Ставит открытие новых сделок на паузу (сопровождение открытых позиций продолжается)."""
        with self._lock:
            self._manual_paused = True
            norm_reason = reason if str(reason).strip().upper().startswith("MANUAL") else f"MANUAL: {reason}"
            db = getattr(self.broker, "db", None)
            if db is not None and callable(getattr(db, "update_account_state", None)):
                db.update_account_state(
                    is_paused=True,
                    pause_reason=norm_reason,
                    updated_at_utc=_to_utc(),
                )

    def resume(
        self,
        reset_daily_counters: bool = False,
        *,
        reset_kill_switch: Optional[bool] = None,
    ) -> None:
        """
        Снимает ручную/дневную паузу торговли.
        По умолчанию (reset_daily_counters=False) снимает паузу БЕЗ сброса
        daily_pnl, consecutive_losses и daily_start_balance.
        Явный сброс дневных счётчиков риска выполняется только при reset_daily_counters=True.
        """
        with self._lock:
            self._manual_paused = False
            should_reset = (
                bool(reset_daily_counters or reset_kill_switch)
                if reset_kill_switch is not None
                else bool(reset_daily_counters)
            )
            db = getattr(self.broker, "db", None)
            if db is not None and callable(getattr(db, "update_account_state", None)):
                now = _to_utc()
                if should_reset:
                    state = self.broker.get_account_info() or {}
                    cur_bal = _to_optional_float(state.get("balance"))
                    if cur_bal is None or cur_bal <= 0.0:
                        cur_bal = _to_optional_float(state.get("daily_start_balance"))
                    kwargs: Dict[str, Any] = {
                        "is_paused": False,
                        "pause_reason": None,
                        "consecutive_losses": 0,
                        "daily_pnl": 0.0,
                        "updated_at_utc": now,
                    }
                    if cur_bal is not None and cur_bal > 0.0:
                        kwargs["daily_start_balance"] = cur_bal
                    db.update_account_state(**kwargs)
                else:
                    db.update_account_state(
                        is_paused=False,
                        pause_reason=None,
                        updated_at_utc=now,
                    )

    def _get_active_order_intents(self) -> List[Dict[str, Any]]:
        """Возвращает незакрытые order_intents (SUBMITTED/UNKNOWN) из брокера или SQLite БД."""
        fn = getattr(self.broker, "get_active_order_intents", None)
        if callable(fn):
            try:
                return list(fn() or [])
            except Exception as exc:
                logger.warning(f"[TradeManager] Ошибка чтения active_order_intents у брокера: {exc}")
        db = getattr(self.broker, "db", None)
        db_fn = getattr(db, "get_active_order_intents", None) if db is not None else None
        if callable(db_fn):
            try:
                return list(db_fn() or [])
            except Exception as exc:
                logger.warning(f"[TradeManager] Ошибка чтения active_order_intents из БД: {exc}")
        return []

    def get_status(self) -> Dict[str, Any]:
        """Возвращает агрегированный снимок состояния счета, позиций и ордеров."""
        with self._lock:
            state = dict(self.broker.get_account_info() or {})
            open_positions = list(self.broker.get_open_positions() or [])
            pending_orders = list(self.broker.get_pending_orders() or [])
            active_intents = self._get_active_order_intents()
            state["is_paused"] = bool(self._manual_paused or state.get("is_paused", False))
            state["open_positions"] = open_positions
            state["pending_orders"] = pending_orders
            state["open_positions_count"] = len(open_positions)
            state["pending_orders_count"] = len(pending_orders)
            state["active_order_intents"] = active_intents
            state["active_order_intents_count"] = len(active_intents)
            reconcile_ok, reconcile_err = self._is_reconcile_healthy()
            state["last_reconcile_ok"] = reconcile_ok
            state["last_reconcile_error"] = reconcile_err or None
            return state

    @staticmethod
    def _is_market_closed_error(exc: Exception) -> bool:
        """Определяет, вызвано ли исключение временным закрытием рынка (10018 MARKET_CLOSED / trade_mode)."""
        if getattr(exc, "retcode", None) == 10018:
            return True
        cls_name = type(exc).__name__
        if cls_name == "MarketClosedError":
            return True
        text = str(exc).upper()
        return ("10018" in text) or ("MARKET_CLOSED" in text) or ("MARKET CLOSED" in text) or ("TRADE_MODE_DISABLED" in text)

    def _is_instrument_tradable_now(self, ticker: str, now: datetime) -> Tuple[bool, str]:
        """Проверяет доступность торговой сессии инструмента (расписание + broker.is_symbol_market_open)."""
        if not is_instrument_session_open(ticker, now):
            return False, f"Внебиржевой/ночной перерыв торговой сессии для {ticker}"
        broker_check = getattr(self.broker, "is_symbol_market_open", None)
        if callable(broker_check):
            try:
                res = broker_check(ticker, now_utc=now)
                if isinstance(res, tuple) and len(res) >= 2:
                    return bool(res[0]), str(res[1] or "")
                return bool(res), ""
            except Exception as exc:
                logger.debug(f"[TradeManager] Ошибка проверки is_symbol_market_open({ticker}): {exc}")
        return True, ""

    def _prefetch_news_calendar(self, now: datetime) -> None:
        """
        Прогревает/обновляет кеш календаря новостей ДО захвата self._lock,
        чтобы сетевые HTTP-запросы никогда не удерживали торговый замок TradeManager.
        """
        if self.news_filter is None:
            return
        refresh_fn = getattr(self.news_filter, "refresh", None)
        if not callable(refresh_fn):
            return
        try:
            sig = inspect.signature(refresh_fn)
            params = sig.parameters
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if "now_utc" in params or accepts_var_kw:
                refresh_fn(now_utc=now)
            else:
                refresh_fn()
        except Exception as exc:
            logger.warning(f"[TradeManager] Ошибка предзагрузки календаря новостей: {exc}")

    def _check_news_filter(self, ticker: str, now: datetime) -> Tuple[bool, str]:
        """Вызывает news_filter.is_currency_blocked_by_news с учетом сигнатуры реализации."""
        if self.news_filter is None:
            return False, ""

        fn = self.news_filter.is_currency_blocked_by_news
        kwargs: Dict[str, Any] = {}
        try:
            sig = inspect.signature(fn)
            params = sig.parameters
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

            if "now_utc" in params or accepts_var_kw:
                kwargs["now_utc"] = now
            if "before_hours" in params or accepts_var_kw:
                if self.news_before_hours is not None:
                    kwargs["before_hours"] = float(self.news_before_hours)
                elif "before_hours" in params and params["before_hours"].default is inspect.Parameter.empty:
                    kwargs["before_hours"] = 2.0
            if "after_hours" in params or accepts_var_kw:
                if self.news_after_hours is not None:
                    kwargs["after_hours"] = float(self.news_after_hours)
                elif "after_hours" in params and params["after_hours"].default is inspect.Parameter.empty:
                    kwargs["after_hours"] = 1.0
        except (TypeError, ValueError):
            kwargs = {"now_utc": now}

        res = fn(ticker, **kwargs)
        if isinstance(res, tuple) and len(res) >= 2:
            return bool(res[0]), str(res[1] or "")
        return bool(res), ""

    def _get_market_exit_price(
        self,
        ticker: str,
        direction: str,
        quotes: Dict[str, Dict[str, Any]],
        fallback_price: Optional[float] = None,
    ) -> Optional[float]:
        """Определяет цену рыночного закрытия позиции (bid для LONG, ask для SHORT)."""
        quote = quotes.get(ticker)
        if quote:
            bid, ask, mid, _, _ = _extract_quote_prices(quote)
            if direction == "LONG":
                if bid is not None:
                    return bid
                if mid is not None:
                    return mid
            elif direction == "SHORT":
                if ask is not None:
                    return ask
                if mid is not None:
                    return mid
        return fallback_price

    def _apply_reversal_protection(
        self,
        signals: List[Dict[str, Any]],
        now: datetime,
    ) -> List[Dict[str, Any]]:
        """
        Закрывает открытые позиции и отменяет встречные PENDING лимитки с причиной 'REVERSAL',
        если по тому же тикеру пришел сильный противоположный макро-сигнал
        (LONG/SHORT, включая WAIT_PULLBACK/NEUTRAL с macro_direction и консенсусом >= threshold).
        """
        events: List[Dict[str, Any]] = []
        open_positions = list(self.broker.get_open_positions() or [])
        pending_orders = list(self.broker.get_pending_orders() or [])
        if not open_positions and not pending_orders:
            return events

        # Сопоставляем тикер -> самый сильный сигнал разворота (учитываем macro_direction/direction/action)
        reversal_signals: Dict[str, Tuple[str, float, Dict[str, Any]]] = {}
        for sig in signals:
            action = str(sig.get("action", "")).strip().upper()
            macro_dir = str(
                sig.get("macro_direction") or sig.get("direction") or (action if action in ("LONG", "SHORT") else "")
            ).strip().upper()
            if macro_dir not in ("LONG", "SHORT"):
                continue
            ticker = str(sig.get("ticker", "")).strip()
            if not ticker:
                continue
            consensus = _to_optional_float(
                sig.get("directional_consensus", sig.get("consensus", 0.0))
            )
            if consensus is None or consensus + 1e-9 < self.reversal_consensus_threshold:
                continue

            key = _normalize_ticker_key(ticker)
            prev = reversal_signals.get(key)
            if prev is None or consensus > prev[1]:
                reversal_signals[key] = (macro_dir, consensus, sig)

        if not reversal_signals:
            return events

        # 1. Отменяем встречные отложенные лимитки
        for order in pending_orders:
            ord_ticker = str(order.get("ticker", "")).strip()
            ord_dir = str(order.get("direction", "")).strip().upper()
            match = reversal_signals.get(_normalize_ticker_key(ord_ticker))
            if match is None:
                continue
            sig_dir, sig_consensus, _ = match
            if ord_dir in ("LONG", "SHORT") and ord_dir != sig_dir:
                order_id = order["id"]
                symbol = str(order.get("symbol") or _get_display_symbol(ord_ticker))
                try:
                    if self.broker.cancel_order(order_id, "REVERSAL", now_utc=now):
                        msg = f"[REVERSAL] Отменена встречная лимитка {ord_dir} {symbol} (#{order_id}) при развороте в {sig_dir}"
                        logger.info(msg)
                        events.append(
                            _make_event(
                                "ORDER_CANCELLED",
                                ord_ticker,
                                symbol,
                                msg,
                                {
                                    "order_id": order_id,
                                    "direction": ord_dir,
                                    "opposing_action": sig_dir,
                                    "directional_consensus": sig_consensus,
                                    "reason": "REVERSAL",
                                },
                            )
                        )
                except Exception as exc:
                    err_msg = f"[ERROR] Ошибка REVERSAL отмены лимитки {symbol} (#{order_id}): {exc}"
                    logger.error(err_msg)
                    events.append(
                        _make_event(
                            "ORDER_ERROR",
                            ord_ticker,
                            symbol,
                            err_msg,
                            {"operation": "REVERSAL_CANCEL", "order_id": order_id, "error": str(exc)},
                        )
                    )

        # 2. Закрываем встречные открытые позиции
        positions_to_close: List[Tuple[Dict[str, Any], str, float, Dict[str, Any]]] = []
        for pos in open_positions:
            pos_ticker = str(pos.get("ticker", "")).strip()
            pos_dir = str(pos.get("direction", "")).strip().upper()
            key = _normalize_ticker_key(pos_ticker)
            match = reversal_signals.get(key)
            if match is None:
                continue
            sig_dir, sig_consensus, sig = match
            if pos_dir in ("LONG", "SHORT") and pos_dir != sig_dir:
                positions_to_close.append((pos, sig_dir, sig_consensus, sig))

        if not positions_to_close:
            return events

        tickers_needed = list(dict.fromkeys(str(p.get("ticker", "")) for p, _, _, _ in positions_to_close))
        quotes: Dict[str, Dict[str, Any]] = {}
        try:
            quotes = self.broker.get_quotes(tickers_needed) or {}
        except Exception as exc:
            logger.warning(f"[TradeManager] Не удалось получить котировки для REVERSAL закрытия: {exc}")

        for pos, sig_dir, sig_consensus, sig in positions_to_close:
            pos_id = pos["id"]
            ticker = str(pos.get("ticker", ""))
            symbol = str(pos.get("symbol") or _get_display_symbol(ticker))
            pos_dir = str(pos.get("direction", "")).strip().upper()
            fallback_px = _to_optional_float(sig.get("entry_price"))
            if fallback_px is None:
                fallback_px = _to_optional_float(pos.get("entry_price"))

            exit_price = self._get_market_exit_price(ticker, pos_dir, quotes, fallback_price=fallback_px)
            if exit_price is None:
                logger.warning(f"[TradeManager] Пропуск REVERSAL закрытия {symbol} ({pos_id}): нет цены выхода.")
                continue

            try:
                ev = self._close_and_record(
                    pos,
                    exit_price,
                    "REVERSAL",
                    now,
                    extra_data={
                        "opposing_action": sig_dir,
                        "directional_consensus": sig_consensus,
                    },
                )
                events.append(ev)
            except Exception as exc:
                err_msg = f"[ERROR] Ошибка REVERSAL закрытия {symbol} (#{pos_id}): {exc}"
                logger.error(err_msg)
                events.append(
                    _make_event(
                        "ORDER_ERROR",
                        ticker,
                        symbol,
                        err_msg,
                        {"operation": "REVERSAL_CLOSE", "position_id": pos_id, "error": str(exc)},
                    )
                )

        return events

    def _is_reconcile_healthy(self) -> Tuple[bool, str]:
        """Проверяет, завершилась ли последняя сверка состояния брокера успешно."""
        broker_ok = getattr(self.broker, "last_reconcile_ok", True)
        if broker_ok is False:
            err = str(
                getattr(self.broker, "last_reconcile_error", None)
                or self._last_reconcile_error
                or "Сбой сверки состояния брокера (reconcile_state)"
            )
            return False, err
        if not self._last_reconcile_ok:
            return False, str(self._last_reconcile_error or "Сбой сверки состояния брокера (reconcile_state)")
        return True, ""

    def _reconcile_broker(self, now: datetime) -> List[Dict[str, Any]]:
        """Выполняет синхронизацию состояния брокера (MT5 -> SQLite), если поддерживается."""
        reconcile_fn = getattr(self.broker, "reconcile_state", None)
        if not callable(reconcile_fn):
            self._last_reconcile_ok = True
            self._last_reconcile_error = None
            return []
        try:
            events = list(reconcile_fn(now_utc=now) or [])
            if getattr(self.broker, "last_reconcile_ok", True) is False:
                self._last_reconcile_ok = False
                self._last_reconcile_error = str(
                    getattr(self.broker, "last_reconcile_error", None)
                    or "Сбой сверки состояния брокера (reconcile_state)"
                )
            else:
                self._last_reconcile_ok = True
                self._last_reconcile_error = None
            return events
        except Exception as exc:
            self._last_reconcile_ok = False
            self._last_reconcile_error = str(exc)
            if hasattr(self.broker, "last_reconcile_ok"):
                try:
                    self.broker.last_reconcile_ok = False
                    self.broker.last_reconcile_error = str(exc)
                except Exception:
                    pass
            logger.warning(f"[TradeManager] Ошибка reconcile_state брокера: {exc}")
            return []

    def process_ai_signals(
        self,
        signals: List[Dict[str, Any]],
        now_utc: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        """
        Обрабатывает пачку AI-сигналов (потокобезопасно под self._lock):
        0. Синхронизация состояния брокера (MT5 -> SQLite).
        1. Опциональная защита от разворота по открытым позициям и лимиткам (REVERSAL).
        2. Проверка уверенности (включая WAIT_PULLBACK), новостного фильтра и риск-менеджера.
        3. Выставление Market (LONG/SHORT) и Limit (WAIT_PULLBACK) ордеров.
        """
        if not signals:
            return []

        now = _to_utc(now_utc)
        self._prefetch_news_calendar(now)

        with self._lock:
            daily_reset_ok = self._maybe_reset_daily_state(now)
            events: List[Dict[str, Any]] = []

            # 0. Синхронизируем состояние брокера перед принятием решений
            sync_events = self._reconcile_broker(now)
            events.extend(sync_events)

            # 1. Защита от разворота до открытия новых позиций
            rev_events = self._apply_reversal_protection(signals, now)
            events.extend(rev_events)

            # 1.4. Блокируем новые входы, если на смене дня UTC не удалось получить свежий снимок счёта (T16)
            if not daily_reset_ok:
                reset_err = str(
                    self._last_daily_reset_error
                    or "Сбой получения свежего снимка счёта при смене дня UTC"
                )
                logger.warning(
                    f"[TradeManager] Новые входы заблокированы: {reset_err}."
                )
                for sig in signals:
                    action = str(sig.get("action", "")).strip().upper()
                    if action not in ("LONG", "SHORT", "WAIT_PULLBACK"):
                        continue
                    ticker = str(sig.get("ticker", "")).strip()
                    if not ticker:
                        continue
                    symbol = str(sig.get("symbol") or _get_display_symbol(ticker))
                    msg = f"[DAILY RESET BLOCK] {symbol} ({action}): новые входы заблокированы — {reset_err}"
                    self._record_signal_audit(
                        now=now,
                        sig=sig,
                        ticker=ticker,
                        symbol=symbol,
                        action=action,
                        decision="REJECTED",
                        rejection_reason="DAILY_RESET_BLOCKED",
                        detail=reset_err,
                    )
                    events.append(
                        _make_event(
                            "SIGNAL_BLOCKED_DAILY_RESET",
                            ticker,
                            symbol,
                            msg,
                            {"action": action, "reason": reset_err},
                        )
                    )
                return events

            # 1.45. Проверяем Kill-Switch (при срабатывании ставит паузу и отменяет все PENDING-ордера)
            events.extend(self._maybe_trigger_kill_switch(now))

            # 1.5. Блокируем новые входы, если последняя сверка брокера завершилась сбоем (X-3)
            reconcile_ok, reconcile_err = self._is_reconcile_healthy()
            if not reconcile_ok:
                logger.warning(
                    f"[TradeManager] Новые входы заблокированы: сбой сверки брокера ({reconcile_err})."
                )
                for sig in signals:
                    action = str(sig.get("action", "")).strip().upper()
                    if action not in ("LONG", "SHORT", "WAIT_PULLBACK"):
                        continue
                    ticker = str(sig.get("ticker", "")).strip()
                    if not ticker:
                        continue
                    symbol = str(sig.get("symbol") or _get_display_symbol(ticker))
                    msg = f"[RECONCILE BLOCK] {symbol} ({action}): новые входы заблокированы — {reconcile_err}"
                    self._record_signal_audit(
                        now=now,
                        sig=sig,
                        ticker=ticker,
                        symbol=symbol,
                        action=action,
                        decision="REJECTED",
                        rejection_reason="RECONCILE_BLOCKED",
                        detail=reconcile_err,
                    )
                    events.append(
                        _make_event(
                            "SIGNAL_BLOCKED_RECONCILE",
                            ticker,
                            symbol,
                            msg,
                            {"action": action, "reason": reconcile_err},
                        )
                    )
                return events

            # Получаем актуальное состояние счета, позиций, ордеров и активных order_intents
            account_state = self.broker.get_account_info() or {}
            open_positions = list(self.broker.get_open_positions() or [])
            pending_orders = list(self.broker.get_pending_orders() or [])
            active_intents = self._get_active_order_intents()
            min_conf = float(getattr(config, "MIN_CONFIDENCE_SCORE", 60.0))

            for sig in signals:
                action = str(sig.get("action", "")).strip().upper()
                if action not in ("LONG", "SHORT", "WAIT_PULLBACK"):
                    continue

                ticker = str(sig.get("ticker", "")).strip()
                if not ticker:
                    continue
                symbol = str(sig.get("symbol") or _get_display_symbol(ticker))

                # Защитная проверка уверенности (включая WAIT_PULLBACK) и predicted_stop_hit
                sig_conf = _to_optional_float(sig.get("confidence_score"))
                if sig_conf is not None and sig_conf < min_conf:
                    logger.info(f"[TradeManager] Пропуск {symbol} ({action}): уверенность {sig_conf:.1f}% < {min_conf:.0f}%.")
                    self._record_signal_audit(
                        now=now,
                        sig=sig,
                        ticker=ticker,
                        symbol=symbol,
                        action=action,
                        decision="REJECTED",
                        rejection_reason="LOW_CONFIDENCE",
                        detail=f"confidence {sig_conf:.1f}% < {min_conf:.0f}%",
                    )
                    continue
                if bool(sig.get("predicted_stop_hit", False)):
                    logger.info(f"[TradeManager] Пропуск {symbol} ({action}): predicted_stop_hit=True.")
                    self._record_signal_audit(
                        now=now,
                        sig=sig,
                        ticker=ticker,
                        symbol=symbol,
                        action=action,
                        decision="REJECTED",
                        rejection_reason="PREDICTED_STOP_HIT",
                    )
                    continue

                if not _is_valid_price(sig.get("stop_loss")) or not _is_valid_price(sig.get("take_profit")):
                    logger.warning(f"[TradeManager] Пропуск {symbol} ({action}): невалидные SL/TP.")
                    self._record_signal_audit(
                        now=now,
                        sig=sig,
                        ticker=ticker,
                        symbol=symbol,
                        action=action,
                        decision="REJECTED",
                        rejection_reason="INVALID_GEOMETRY",
                        detail="Invalid SL/TP",
                    )
                    continue

                stop_loss = float(sig["stop_loss"])
                take_profit = float(sig["take_profit"])
                raw_entry = _to_optional_float(sig.get("entry_price"))
                pullback_entry = _to_optional_float(sig.get("pullback_entry"))

                if action in ("LONG", "SHORT"):
                    if not _is_valid_price(raw_entry):
                        logger.warning(f"[TradeManager] Пропуск {symbol} ({action}): невалидный entry_price.")
                        self._record_signal_audit(
                            now=now,
                            sig=sig,
                            ticker=ticker,
                            symbol=symbol,
                            action=action,
                            direction=action,
                            decision="REJECTED",
                            rejection_reason="INVALID_GEOMETRY",
                            detail="Invalid entry_price",
                        )
                        continue
                    direction = action
                    order_entry = float(raw_entry)
                    if direction == "LONG" and not (stop_loss < order_entry < take_profit):
                        logger.warning(f"[TradeManager] Пропуск {symbol} (LONG): нарушена геометрия SL < Entry < TP.")
                        self._record_signal_audit(
                            now=now,
                            sig=sig,
                            ticker=ticker,
                            symbol=symbol,
                            action=action,
                            direction=direction,
                            decision="REJECTED",
                            rejection_reason="INVALID_GEOMETRY",
                            detail="Violated SL < Entry < TP",
                        )
                        continue
                    if direction == "SHORT" and not (take_profit < order_entry < stop_loss):
                        logger.warning(f"[TradeManager] Пропуск {symbol} (SHORT): нарушена геометрия TP < Entry < SL.")
                        self._record_signal_audit(
                            now=now,
                            sig=sig,
                            ticker=ticker,
                            symbol=symbol,
                            action=action,
                            direction=direction,
                            decision="REJECTED",
                            rejection_reason="INVALID_GEOMETRY",
                            detail="Violated TP < Entry < SL",
                        )
                        continue
                else:
                    # WAIT_PULLBACK
                    if not _is_valid_price(pullback_entry):
                        logger.warning(f"[TradeManager] Пропуск {symbol} (WAIT_PULLBACK): невалидный pullback_entry.")
                        self._record_signal_audit(
                            now=now,
                            sig=sig,
                            ticker=ticker,
                            symbol=symbol,
                            action=action,
                            decision="REJECTED",
                            rejection_reason="INVALID_GEOMETRY",
                            detail="Invalid pullback_entry",
                        )
                        continue
                    ref_entry = float(raw_entry) if _is_valid_price(raw_entry) else float(pullback_entry)
                    if take_profit > ref_entry:
                        direction = "LONG"
                    elif take_profit < ref_entry:
                        direction = "SHORT"
                    else:
                        logger.warning(f"[TradeManager] Пропуск {symbol} (WAIT_PULLBACK): TP равен entry_price.")
                        self._record_signal_audit(
                            now=now,
                            sig=sig,
                            ticker=ticker,
                            symbol=symbol,
                            action=action,
                            decision="REJECTED",
                            rejection_reason="INVALID_GEOMETRY",
                            detail="TP equals entry_price",
                        )
                        continue

                    order_entry = float(pullback_entry)
                    if direction == "LONG" and not (stop_loss < order_entry < take_profit):
                        logger.warning(f"[TradeManager] Пропуск {symbol} (WAIT_PULLBACK LONG): нарушена геометрия SL < Limit < TP.")
                        self._record_signal_audit(
                            now=now,
                            sig=sig,
                            ticker=ticker,
                            symbol=symbol,
                            action=action,
                            direction=direction,
                            decision="REJECTED",
                            rejection_reason="INVALID_GEOMETRY",
                            detail="Violated SL < Limit < TP",
                        )
                        continue
                    if direction == "SHORT" and not (take_profit < order_entry < stop_loss):
                        logger.warning(f"[TradeManager] Пропуск {symbol} (WAIT_PULLBACK SHORT): нарушена геометрия TP < Limit < SL.")
                        self._record_signal_audit(
                            now=now,
                            sig=sig,
                            ticker=ticker,
                            symbol=symbol,
                            action=action,
                            direction=direction,
                            decision="REJECTED",
                            rejection_reason="INVALID_GEOMETRY",
                            detail="Violated TP < Limit < SL",
                        )
                        continue

                # Проверка новостного фильтра
                if self.news_filter is not None:
                    blocked, news_reason = self._check_news_filter(ticker, now)
                    if blocked:
                        msg = f"[NEWS BLOCK] {symbol} ({action}): {news_reason}"
                        logger.info(msg)
                        self._record_signal_audit(
                            now=now,
                            sig=sig,
                            ticker=ticker,
                            symbol=symbol,
                            action=action,
                            direction=direction,
                            decision="REJECTED",
                            rejection_reason="NEWS_BLOCKED",
                            detail=news_reason,
                        )
                        events.append(
                            _make_event(
                                "SIGNAL_BLOCKED_NEWS",
                                ticker,
                                symbol,
                                msg,
                                {"action": action, "direction": direction, "reason": news_reason},
                            )
                        )
                        continue

                # Расчет спреда и SL в пипсах для оценки риска
                pip_size = _get_pip_size(ticker)
                decimals = _get_price_decimals(symbol)
                spread_pips = (
                    float(sig["spread_pips"])
                    if sig.get("spread_pips") is not None
                    else float(get_spread_pips(ticker))
                )
                spread_price = max(spread_pips, 0.0) * pip_size

                if action == "WAIT_PULLBACK":
                    # Защита геометрии SELL LIMIT: запас до SL должен быть строго больше спреда
                    if direction == "SHORT" and (stop_loss - order_entry) <= spread_price + 1e-12:
                        logger.warning(
                            f"[TradeManager] Пропуск {symbol} (WAIT_PULLBACK SHORT): дистанция SL - Limit "
                            f"({stop_loss - order_entry:.{decimals}f}) <= spread ({spread_price:.{decimals}f})."
                        )
                        self._record_signal_audit(
                            now=now,
                            sig=sig,
                            ticker=ticker,
                            symbol=symbol,
                            action=action,
                            direction=direction,
                            decision="REJECTED",
                            rejection_reason="INVALID_GEOMETRY",
                            detail="SL - Limit <= spread",
                        )
                        continue
                    # Лимитка исполняется строго по limit_price -> риск = |limit_price - stop_loss| без +spread
                    raw_sl_pips = abs(order_entry - stop_loss) / pip_size
                    sl_pips = round(max(raw_sl_pips, 0.1), 1)
                elif _to_optional_float(sig.get("risk_pips")) is not None and float(sig["risk_pips"]) > 0:
                    sl_pips = float(sig["risk_pips"])
                else:
                    raw_sl_pips = abs(order_entry - stop_loss) / pip_size
                    sl_pips = round(max(raw_sl_pips + max(spread_pips, 0.0), 0.1), 1)

                # Передаём живые спецификации символа от брокера (если поддерживаются)
                sym_specs = None
                specs_fn = getattr(self.broker, "get_symbol_risk_specs", None)
                if callable(specs_fn):
                    try:
                        sym_specs = specs_fn(ticker)
                    except Exception:
                        sym_specs = None

                eval_kwargs: Dict[str, Any] = {
                    "ticker": ticker,
                    "entry_price": order_entry,
                    "sl_pips": sl_pips,
                    "account_state": account_state,
                    "open_positions": open_positions,
                    "pending_orders": pending_orders,
                }
                try:
                    eval_params = inspect.signature(self.risk_manager.evaluate_trade_approval).parameters
                    if "symbol_specs" in eval_params:
                        eval_kwargs["symbol_specs"] = sym_specs
                    if "active_intents" in eval_params:
                        eval_kwargs["active_intents"] = active_intents
                    if "direction" in eval_params:
                        eval_kwargs["direction"] = direction
                    if "sl_price" in eval_params:
                        eval_kwargs["sl_price"] = stop_loss
                    if "broker" in eval_params:
                        eval_kwargs["broker"] = self.broker
                    if "require_equity" in eval_params:
                        eval_kwargs["require_equity"] = True
                except (TypeError, ValueError):
                    pass

                approval = self.risk_manager.evaluate_trade_approval(**eval_kwargs) or {}

                approved = bool(approval.get("approved", False))
                reject_reason = str(approval.get("reason") or "Отклонено риск-менеджером")
                if approved and active_intents:
                    approved = False
                    reject_reason = (
                        f"Новые входы заблокированы: есть незакрытые order_intents ({len(active_intents)}) — "
                        "требуется сверка reconcile_state()"
                    )
                if approved and (self._manual_paused or account_state.get("is_paused")):
                    approved = False
                    reject_reason = str(account_state.get("pause_reason") or "Торговля на паузе")

                lot_size = float(approval.get("lot_size") or 0.0)
                risk_amount = float(approval.get("risk_amount") or 0.0)

                if not approved or lot_size <= 0.0:
                    if approved and lot_size <= 0.0:
                        reject_reason = "Рассчитанный лот <= 0"
                    msg = f"[RISK REJECT] {symbol} ({action}): {reject_reason}"
                    logger.info(msg)
                    self._record_signal_audit(
                        now=now,
                        sig=sig,
                        ticker=ticker,
                        symbol=symbol,
                        action=action,
                        direction=direction,
                        decision="REJECTED",
                        rejection_reason=reject_reason,
                        detail=reject_reason,
                    )
                    events.append(
                        _make_event(
                            "SIGNAL_REJECTED_RISK",
                            ticker,
                            symbol,
                            msg,
                            {
                                "action": action,
                                "direction": direction,
                                "reason": reject_reason,
                                "lot_size": lot_size,
                                "risk_amount": risk_amount,
                            },
                        )
                    )
                    continue

                meta = {
                    "signal_action": action,
                    "signal_market_price": float(raw_entry) if _is_valid_price(raw_entry) else order_entry,
                    "rank": sig.get("rank"),
                    "confidence_score": sig.get("confidence_score"),
                    "risk_reward_ratio": sig.get("risk_reward_ratio"),
                    "pullback_rrr": sig.get("pullback_rrr"),
                    "directional_consensus": sig.get("directional_consensus"),
                    "reason": sig.get("reason"),
                }

                try:
                    if action in ("LONG", "SHORT"):
                        order_res = self.broker.place_market_order(
                            ticker=ticker,
                            symbol=symbol,
                            direction=direction,
                            entry_price=order_entry,
                            stop_loss=stop_loss,
                            take_profit=take_profit,
                            lot_size=lot_size,
                            risk_amount=risk_amount,
                            risk_pips=sl_pips,
                            spread_pips=spread_pips,
                            now_utc=now,
                            meta=meta,
                        )
                        if not order_res or (isinstance(order_res, dict) and order_res.get("success") is False):
                            raise RuntimeError(str(order_res))

                        actual_entry = (
                            _to_optional_float(order_res.get("fill_price"))
                            or _to_optional_float(order_res.get("entry_price"))
                            or order_entry
                        ) if isinstance(order_res, dict) else order_entry
                        actual_lot = (
                            _to_optional_float(order_res.get("lot_size")) or lot_size
                        ) if isinstance(order_res, dict) else lot_size
                        actual_risk = (
                            _to_optional_float(order_res.get("risk_amount")) or risk_amount
                        ) if isinstance(order_res, dict) else risk_amount
                        actual_risk_pips = (
                            _to_optional_float(order_res.get("risk_pips")) or sl_pips
                        ) if isinstance(order_res, dict) else sl_pips
                        planned_risk_usd = (
                            _to_optional_float(order_res.get("planned_risk_usd"))
                            if isinstance(order_res, dict)
                            else None
                        )
                        if planned_risk_usd is None:
                            planned_risk_usd = round(float(risk_amount), 2)
                        actual_risk_usd = (
                            _to_optional_float(order_res.get("actual_risk_usd"))
                            if isinstance(order_res, dict)
                            else None
                        )
                        if actual_risk_usd is None:
                            actual_risk_usd = round(float(actual_risk), 2)
                        actual_spread_pips = (
                            _to_optional_float(order_res.get("actual_spread_pips"))
                            if isinstance(order_res, dict)
                            else None
                        )
                        if actual_spread_pips is None:
                            actual_spread_pips = round(float(spread_pips), 4)
                        slippage_pips = (
                            _to_optional_float(order_res.get("slippage_pips"))
                            if isinstance(order_res, dict)
                            else None
                        )
                        if slippage_pips is None:
                            slippage_pips = round(
                                ((order_entry - actual_entry) if direction == "LONG" else (actual_entry - order_entry))
                                / pip_size,
                                4,
                            )

                        msg = (
                            f"[MARKET] Открыт {direction} {symbol} @ {actual_entry:.{decimals}f} | "
                            f"SL: {stop_loss:.{decimals}f} | TP: {take_profit:.{decimals}f} | "
                            f"Лот: {actual_lot:.2f} | Риск: ${actual_risk:.2f} ({actual_risk_pips:.1f}p)"
                        )
                        logger.info(msg)
                        self._record_signal_audit(
                            now=now,
                            sig=sig,
                            ticker=ticker,
                            symbol=symbol,
                            action=action,
                            direction=direction,
                            decision="ACCEPTED",
                        )
                        events.append(
                            _make_event(
                                "ORDER_FILLED",
                                ticker,
                                symbol,
                                msg,
                                {
                                    "order_type": "MARKET",
                                    "direction": direction,
                                    "price": actual_entry,
                                    "entry_price": actual_entry,
                                    "stop_loss": stop_loss,
                                    "take_profit": take_profit,
                                    "lots": actual_lot,
                                    "lot_size": actual_lot,
                                    "risk_amount": actual_risk,
                                    "planned_risk_usd": planned_risk_usd,
                                    "actual_risk_usd": actual_risk_usd,
                                    "actual_spread_pips": actual_spread_pips,
                                    "slippage_pips": slippage_pips,
                                    "risk_pips": actual_risk_pips,
                                    "spread_pips": actual_spread_pips,
                                    "reason": sig.get("reason") or "Market entry",
                                    "order": order_res,
                                },
                            )
                        )
                    else:
                        expires_at = now + timedelta(hours=self.limit_order_ttl_hours)
                        order_res = self.broker.place_limit_order(
                            ticker=ticker,
                            symbol=symbol,
                            direction=direction,
                            limit_price=order_entry,
                            stop_loss=stop_loss,
                            take_profit=take_profit,
                            lot_size=lot_size,
                            risk_amount=risk_amount,
                            risk_pips=sl_pips,
                            spread_pips=spread_pips,
                            expires_at_utc=expires_at,
                            now_utc=now,
                            meta=meta,
                        )
                        if not order_res or (isinstance(order_res, dict) and order_res.get("success") is False):
                            raise RuntimeError(str(order_res))

                        msg = (
                            f"[LIMIT] Выставлен {direction} Limit {symbol} @ {order_entry:.{decimals}f} | "
                            f"SL: {stop_loss:.{decimals}f} | TP: {take_profit:.{decimals}f} | "
                            f"Лот: {lot_size:.2f} | TTL до {expires_at.strftime('%H:%M UTC')}"
                        )
                        logger.info(msg)
                        self._record_signal_audit(
                            now=now,
                            sig=sig,
                            ticker=ticker,
                            symbol=symbol,
                            action=action,
                            direction=direction,
                            decision="ACCEPTED",
                        )
                        events.append(
                            _make_event(
                                "ORDER_PLACED",
                                ticker,
                                symbol,
                                msg,
                                {
                                    "order_type": "LIMIT",
                                    "direction": direction,
                                    "price": order_entry,
                                    "limit_price": order_entry,
                                    "stop_loss": stop_loss,
                                    "take_profit": take_profit,
                                    "lots": lot_size,
                                    "lot_size": lot_size,
                                    "risk_amount": risk_amount,
                                    "risk_pips": sl_pips,
                                    "spread_pips": spread_pips,
                                    "expires_at_utc": expires_at.isoformat(),
                                    "reason": f"Limit TTL {self.limit_order_ttl_hours:.1f}h",
                                    "order": order_res,
                                },
                            )
                        )

                    # Обязательно перечитываем позиции, отложенные ордера и active_intents после каждой сделки
                    account_state = self.broker.get_account_info() or account_state
                    open_positions = list(self.broker.get_open_positions() or [])
                    pending_orders = list(self.broker.get_pending_orders() or [])
                    active_intents = self._get_active_order_intents()

                except Exception as exc:
                    err_msg = f"[ERROR] Ошибка выставления {action} {symbol}: {exc}"
                    logger.error(err_msg)
                    exc_reason_code = (
                        "LIVE_SPREAD_TO_SL_TOO_HIGH"
                        if "LIVE_SPREAD_TO_SL_TOO_HIGH" in str(exc).upper()
                        else "ORDER_ERROR"
                    )
                    self._record_signal_audit(
                        now=now,
                        sig=sig,
                        ticker=ticker,
                        symbol=symbol,
                        action=action,
                        direction=direction,
                        decision="REJECTED",
                        rejection_reason=exc_reason_code,
                        detail=str(exc),
                    )
                    events.append(
                        _make_event(
                            "ORDER_ERROR",
                            ticker,
                            symbol,
                            err_msg,
                            {"action": action, "direction": direction, "error": str(exc)},
                        )
                    )
                    # Перечитываем состояние после ошибки (напр. при записи UNKNOWN order_intent)
                    open_positions = list(self.broker.get_open_positions() or [])
                    pending_orders = list(self.broker.get_pending_orders() or [])
                    active_intents = self._get_active_order_intents()

            return events

    def _fill_limit_order(self, order: Dict[str, Any], now: datetime) -> Any:
        """Исполняет лимитный ордер через broker.fill_limit_order (если есть) или market + cancel."""
        order_id = order["id"]
        if callable(getattr(self.broker, "fill_limit_order", None)):
            fn = self.broker.fill_limit_order
            try:
                sig = inspect.signature(fn)
                params = sig.parameters
                if "now_utc" in params:
                    kwargs: Dict[str, Any] = {"now_utc": now}
                    if "fill_price" in params and params["fill_price"].default is inspect.Parameter.empty:
                        kwargs["fill_price"] = float(order.get("entry_price", order.get("limit_price")))
                    return fn(order_id, **kwargs)
                if len(params) >= 2:
                    return fn(order_id, now)
                return fn(order_id)
            except (TypeError, ValueError):
                return fn(order_id, now)

        entry_price = float(order.get("entry_price", order.get("limit_price")))
        meta = dict(order.get("meta") or {})
        meta["filled_from_limit_id"] = order_id

        pos = self.broker.place_market_order(
            ticker=order["ticker"],
            symbol=order.get("symbol") or _get_display_symbol(order["ticker"]),
            direction=str(order["direction"]).upper(),
            entry_price=entry_price,
            stop_loss=float(order["stop_loss"]),
            take_profit=float(order["take_profit"]),
            lot_size=float(order["lot_size"]),
            risk_amount=float(order["risk_amount"]),
            risk_pips=float(order["risk_pips"]),
            spread_pips=float(order.get("spread_pips", 0.0)),
            now_utc=now,
            meta=meta,
        )
        if not pos or (isinstance(pos, dict) and pos.get("success") is False):
            raise RuntimeError(f"place_market_order failed on limit fill: {pos}")

        self.broker.cancel_order(order_id, "FILLED", now_utc=now)
        return pos

    def _process_pending_orders(
        self,
        pending_orders: List[Dict[str, Any]],
        quotes: Dict[str, Dict[str, Any]],
        now: datetime,
        allow_client_triggers: bool = True,
    ) -> List[Dict[str, Any]]:
        """Проверяет TTL (в торговых часах), клиентское исполнение (только Paper) и уход цены >= 50% к TP."""
        events: List[Dict[str, Any]] = []
        server_managed_limits = bool(getattr(self.broker, "manages_limit_orders_on_server", False))

        for order in pending_orders:
            order_id = order["id"]
            ticker = str(order["ticker"])
            symbol = str(order.get("symbol") or _get_display_symbol(ticker))
            direction = str(order["direction"]).upper()
            entry_price = float(order.get("entry_price", order.get("limit_price")))
            take_profit = float(order["take_profit"])
            stop_loss = float(order["stop_loss"])
            decimals = _get_price_decimals(symbol)
            meta = order.get("meta") or {}

            try:
                # 1. Истечение срока жизни (TTL считается в торговых часах без выходных и ночных пауз)
                created_at = _parse_utc_datetime(order.get("created_at_utc"))
                expires_at = _parse_utc_datetime(order.get("expires_at_utc"))
                ttl_expired = False
                if created_at is not None:
                    ttl_expired = (
                        compute_trading_hours_between(created_at, now, ticker=ticker) + 1e-9
                        >= self.limit_order_ttl_hours
                    )
                elif expires_at is not None:
                    ttl_expired = now >= expires_at

                if ttl_expired:
                    defer_key = ("EXPIRED_TTL", order_id)
                    retry_until = self._deferred_market_closed.get(defer_key)
                    if retry_until is not None and now < retry_until:
                        continue

                    tradable, closed_reason = self._is_instrument_tradable_now(ticker, now)
                    if not tradable:
                        if defer_key not in self._deferred_session_logged:
                            logger.info(
                                f"[EXPIRED_TTL:DEFERRED] Лимитка {direction} {symbol} (#{order_id}): "
                                f"{closed_reason} — отмена отложена до открытия сессии."
                            )
                            self._deferred_session_logged.add(defer_key)
                        continue

                    try:
                        cancelled = self.broker.cancel_order(order_id, "EXPIRED_TTL", now_utc=now)
                    except Exception as cancel_exc:
                        if self._is_market_closed_error(cancel_exc):
                            next_try = now + timedelta(seconds=self.market_closed_retry_cooldown_sec)
                            self._deferred_market_closed[defer_key] = next_try
                            logger.info(
                                f"[EXPIRED_TTL:DEFERRED] Лимитка {direction} {symbol} (#{order_id}): "
                                f"рынок закрыт ({cancel_exc}) — повтор не ранее {next_try.strftime('%H:%M:%S UTC')}."
                            )
                            continue
                        raise

                    if cancelled:
                        self._deferred_market_closed.pop(defer_key, None)
                        self._deferred_session_logged.discard(defer_key)
                        msg = f"[CANCEL] Лимитка {direction} {symbol} (#{order_id}) отменена: EXPIRED_TTL"
                        logger.info(msg)
                        events.append(
                            _make_event(
                                "ORDER_CANCELLED",
                                ticker,
                                symbol,
                                msg,
                                {
                                    "order_id": order_id,
                                    "order_type": "LIMIT",
                                    "direction": direction,
                                    "price": entry_price,
                                    "entry_price": entry_price,
                                    "reason": "EXPIRED_TTL",
                                },
                            )
                        )
                    elif getattr(self.broker, "last_cancel_retcode", None) == 10018:
                        next_try = now + timedelta(seconds=self.market_closed_retry_cooldown_sec)
                        self._deferred_market_closed[defer_key] = next_try
                        logger.info(
                            f"[EXPIRED_TTL:DEFERRED] Лимитка {direction} {symbol} (#{order_id}): "
                            f"10018 MARKET_CLOSED — повтор не ранее {next_try.strftime('%H:%M:%S UTC')}."
                        )
                    continue

                # 1.5. Повторная проверка новостного фильтра для активной лимитки (T23 / P1-7)
                if self.news_filter is not None:
                    news_blocked, news_reason = self._check_news_filter(ticker, now)
                    if news_blocked:
                        cancelled = self.broker.cancel_order(order_id, "NEWS_APPROACHING", now_utc=now)
                        if cancelled:
                            msg = (
                                f"[CANCEL] Лимитка {direction} {symbol} (#{order_id}) отменена: "
                                f"NEWS_APPROACHING ({news_reason})"
                            )
                            logger.info(msg)
                            events.append(
                                _make_event(
                                    "ORDER_CANCELLED",
                                    ticker,
                                    symbol,
                                    msg,
                                    {
                                        "order_id": order_id,
                                        "order_type": "LIMIT",
                                        "direction": direction,
                                        "price": entry_price,
                                        "entry_price": entry_price,
                                        "reason": "NEWS_APPROACHING",
                                        "news_reason": news_reason,
                                    },
                                )
                            )
                        else:
                            logger.warning(
                                f"[TradeManager] Не удалось отменить лимитку {direction} {symbol} (#{order_id}) "
                                "по NEWS_APPROACHING (cancel_order=False; возможна гонка исполнения или сбой IPC)."
                            )
                        continue

                quote = quotes.get(ticker)
                if not quote:
                    logger.warning(f"[TradeManager] Нет котировки для лимитки {symbol} (#{order_id}).")
                    continue

                bid, ask, mid, high, low = _extract_quote_prices(quote)
                bar_ts = _parse_utc_datetime(quote.get("bar_timestamp_utc"))
                # Не используем high/low минутной/5m свечи, которая началась ДО создания ордера!
                use_bar_extremes = (bar_ts is None or created_at is None or bar_ts >= created_at)
                spread_est = max(0.0, (ask - bid)) if (ask is not None and bid is not None) else 0.0

                # 2. Проверка касания цены лимитного входа — ТОЛЬКО для клиентских брокеров (PaperBroker)!
                # Для MT5Broker лимитки исполняются сервером MT5 и синхронизируются в reconcile_state(),
                # что полностью исключает двойное открытие позиций!
                if not server_managed_limits and allow_client_triggers:
                    if direction == "LONG":
                        # BUY LIMIT исполняется по Ask <= limit_price (bar low в Bid -> Ask_low = low + spread)
                        ask_low = (low + spread_est) if (use_bar_extremes and low is not None) else None
                        reached_limit = (ask is not None and ask <= entry_price) or (
                            ask_low is not None and ask_low <= entry_price
                        )
                    elif direction == "SHORT":
                        # SELL LIMIT исполняется по Bid >= limit_price
                        bid_high = high if use_bar_extremes else None
                        reached_limit = (bid is not None and bid >= entry_price) or (
                            bid_high is not None and bid_high >= entry_price
                        )
                    else:
                        continue

                    if reached_limit:
                        fill_res = self._fill_limit_order(order, now)
                        if not fill_res or (isinstance(fill_res, dict) and fill_res.get("success") is False):
                            raise RuntimeError(str(fill_res))
                        msg = (
                            f"[FILLED] Исполнен лимитный {direction} {symbol} (#{order_id}) "
                            f"@ {entry_price:.{decimals}f} | SL: {stop_loss:.{decimals}f} | TP: {take_profit:.{decimals}f}"
                        )
                        logger.info(msg)
                        events.append(
                            _make_event(
                                "ORDER_FILLED",
                                ticker,
                                symbol,
                                msg,
                                {
                                    "order_id": order_id,
                                    "order_type": "LIMIT",
                                    "direction": direction,
                                    "price": entry_price,
                                    "entry_price": entry_price,
                                    "stop_loss": stop_loss,
                                    "take_profit": take_profit,
                                    "lots": order.get("lot_size"),
                                    "lot_size": order.get("lot_size"),
                                    "reason": "FILLED",
                                    "fill_result": fill_res,
                                },
                            )
                        )
                        continue

                # 3. Отмена, если цена ушла >= 50% пути к TP от РЫНОЧНОЙ цены момента сигнала (а не от pullback_entry!)
                signal_ref_px = _to_optional_float(meta.get("signal_market_price"))
                base_px = signal_ref_px if (signal_ref_px is not None and signal_ref_px > 0) else entry_price
                progress: Optional[float] = None
                if take_profit > 0.0:
                    if direction == "LONG":
                        tp_dist = take_profit - base_px
                        cur_px = bid if bid is not None else mid
                        if tp_dist > 0.0 and cur_px is not None:
                            progress = (cur_px - base_px) / tp_dist
                    else:
                        tp_dist = base_px - take_profit
                        cur_px = ask if ask is not None else mid
                        if tp_dist > 0.0 and cur_px is not None:
                            progress = (base_px - cur_px) / tp_dist

                if progress is not None and progress + 1e-9 >= self.limit_cancel_progress_pct:
                    cancelled = self.broker.cancel_order(order_id, "MISSED_MOVE_50PCT", now_utc=now)
                    if cancelled:
                        msg = (
                            f"[CANCEL] Лимитка {direction} {symbol} (#{order_id}) отменена: "
                            f"MISSED_MOVE_50PCT (пройдено {progress:.0%} пути к TP)"
                        )
                        logger.info(msg)
                        events.append(
                            _make_event(
                                "ORDER_CANCELLED",
                                ticker,
                                symbol,
                                msg,
                                {
                                    "order_id": order_id,
                                    "order_type": "LIMIT",
                                    "direction": direction,
                                    "price": entry_price,
                                    "entry_price": entry_price,
                                    "take_profit": take_profit,
                                    "progress_pct": round(progress, 4),
                                    "reason": "MISSED_MOVE_50PCT",
                                },
                            )
                        )
            except Exception as exc:
                err_msg = f"[ERROR] Ошибка обработки лимитки {symbol} (#{order_id}): {exc}"
                logger.error(err_msg)
                events.append(
                    _make_event(
                        "ORDER_ERROR",
                        ticker,
                        symbol,
                        err_msg,
                        {"operation": "PENDING_ORDER_TICK", "order_id": order_id, "error": str(exc)},
                    )
                )

        return events

    def _close_and_record(
        self,
        pos: Dict[str, Any],
        exit_price: float,
        exit_reason: str,
        now: datetime,
        extra_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Закрывает открытую позицию у брокера и формирует событие POSITION_CLOSED с фактической ценой выхода."""
        pos_id = pos["id"]
        ticker = str(pos["ticker"])
        symbol = str(pos.get("symbol") or _get_display_symbol(ticker))
        direction = str(pos["direction"]).upper()
        decimals = _get_price_decimals(symbol)

        close_res = self.broker.close_position(pos_id, exit_price, exit_reason, now_utc=now)
        actual_exit = (
            _to_optional_float(close_res.get("exit_price")) or exit_price
        ) if isinstance(close_res, dict) else exit_price

        is_partial = isinstance(close_res, dict) and (
            bool(close_res.get("partial_close"))
            or close_res.get("closed") is False
            or str(close_res.get("status", "")).upper() == "OPEN"
        )
        if is_partial:
            rem_vol = _to_optional_float(close_res.get("remaining_volume"))
            filled_vol = _to_optional_float(close_res.get("filled_volume"))
            msg = (
                f"[PARTIAL_CLOSE:{exit_reason}] Частично закрыт {direction} {symbol} (#{pos_id}) "
                f"@ {actual_exit:.{decimals}f} | закрыто={filled_vol}, остаток={rem_vol} лота (OPEN)"
            )
            logger.warning(msg)
            data: Dict[str, Any] = {
                "position_id": pos_id,
                "direction": direction,
                "entry_price": pos.get("entry_price"),
                "price": actual_exit,
                "close_price": actual_exit,
                "exit_price": actual_exit,
                "exit_reason": exit_reason,
                "reason": exit_reason,
                "closed": False,
                "partial_close": True,
                "filled_volume": filled_vol,
                "remaining_volume": rem_vol,
                "lot_size": close_res.get("lot_size"),
                "risk_amount": close_res.get("risk_amount"),
                "close_result": close_res,
            }
            if extra_data:
                data.update(extra_data)
            return _make_event("POSITION_PARTIAL_CLOSED", ticker, symbol, msg, data)

        msg = (
            f"[CLOSE:{exit_reason}] Закрыт {direction} {symbol} (#{pos_id}) "
            f"@ {actual_exit:.{decimals}f}"
        )
        logger.info(msg)
        data: Dict[str, Any] = {
            "position_id": pos_id,
            "direction": direction,
            "entry_price": pos.get("entry_price"),
            "price": actual_exit,
            "close_price": actual_exit,
            "exit_price": actual_exit,
            "exit_reason": exit_reason,
            "reason": exit_reason,
            "close_result": close_res,
        }
        if isinstance(close_res, dict):
            if close_res.get("pnl_usd") is not None:
                data["pnl"] = close_res.get("pnl_usd")
            elif close_res.get("pnl") is not None:
                data["pnl"] = close_res.get("pnl")
            if close_res.get("pnl_r") is not None:
                data["pnl_r"] = close_res.get("pnl_r")
            if close_res.get("pnl_pips") is not None:
                data["pnl_pips"] = close_res.get("pnl_pips")
            if close_res.get("commission") is not None:
                data["commission"] = close_res.get("commission")
            if close_res.get("swap") is not None:
                data["swap"] = close_res.get("swap")
        if extra_data:
            data.update(extra_data)
        return _make_event("POSITION_CLOSED", ticker, symbol, msg, data)

    def _process_open_positions(
        self,
        open_positions: List[Dict[str, Any]],
        quotes: Dict[str, Dict[str, Any]],
        now: datetime,
        allow_client_triggers: bool = True,
    ) -> List[Dict[str, Any]]:
        """Проверяет SL -> TP (для клиентских брокеров), Time-Exit (торговые часы) и Breakeven (+1.0 R)."""
        events: List[Dict[str, Any]] = []
        server_managed_sl_tp = bool(getattr(self.broker, "manages_sl_tp_on_server", False))

        for pos in open_positions:
            pos_id = pos["id"]
            ticker = str(pos["ticker"])
            symbol = str(pos.get("symbol") or _get_display_symbol(ticker))
            direction = str(pos["direction"]).upper()

            try:
                quote = quotes.get(ticker)
                if not quote:
                    logger.warning(f"[TradeManager] Нет котировки для открытой позиции {symbol} (#{pos_id}).")
                    continue

                bid, ask, mid, high, low = _extract_quote_prices(quote)
                entry_price = float(pos["entry_price"])
                current_sl = float(pos["current_sl"])
                initial_sl = float(pos.get("initial_sl", current_sl))
                take_profit = float(pos["take_profit"])
                breakeven_moved = bool(pos.get("breakeven_moved", False))
                decimals = _get_price_decimals(symbol)
                opened_at = _parse_utc_datetime(pos.get("opened_at_utc"))
                bar_ts = _parse_utc_datetime(quote.get("bar_timestamp_utc"))
                use_bar_extremes = (bar_ts is None or opened_at is None or bar_ts >= opened_at)
                spread_est = max(0.0, (ask - bid)) if (ask is not None and bid is not None) else 0.0

                # 1. Клиентская проверка SL -> TP (только для PaperBroker; у MT5 серверные SL/TP)
                if not server_managed_sl_tp and allow_client_triggers:
                    if direction == "LONG":
                        # LONG закрывается по Bid
                        bid_low = low if use_bar_extremes else None
                        bid_high = high if use_bar_extremes else None
                        sl_hit = (bid is not None and bid <= current_sl) or (bid_low is not None and bid_low <= current_sl)
                        if sl_hit:
                            reason = "BREAKEVEN" if breakeven_moved else "SL"
                            events.append(self._close_and_record(pos, current_sl, reason, now))
                            continue

                        tp_hit = (bid is not None and bid >= take_profit) or (bid_high is not None and bid_high >= take_profit)
                        if tp_hit:
                            events.append(self._close_and_record(pos, take_profit, "TP", now))
                            continue

                    elif direction == "SHORT":
                        # SHORT закрывается по Ask = Bid + spread
                        ask_high = (high + spread_est) if (use_bar_extremes and high is not None) else None
                        ask_low = (low + spread_est) if (use_bar_extremes and low is not None) else None
                        sl_hit = (ask is not None and ask >= current_sl) or (ask_high is not None and ask_high >= current_sl)
                        if sl_hit:
                            reason = "BREAKEVEN" if breakeven_moved else "SL"
                            events.append(self._close_and_record(pos, current_sl, reason, now))
                            continue

                        tp_hit = (ask is not None and ask <= take_profit) or (ask_low is not None and ask_low <= take_profit)
                        if tp_hit:
                            events.append(self._close_and_record(pos, take_profit, "TP", now))
                            continue
                    else:
                        continue

                # 2. Time-Exit (16 ТОРГОВЫХ часов по умолчанию — выходные и ночные перерывы индексов исключаются!)
                if opened_at is not None and allow_client_triggers:
                    held_trading_hours = compute_trading_hours_between(opened_at, now, ticker=ticker)
                    if held_trading_hours + 1e-9 >= self.max_hold_hours:
                        defer_key = ("TIME_EXIT", pos_id)
                        retry_until = self._deferred_market_closed.get(defer_key)
                        if retry_until is not None and now < retry_until:
                            continue

                        tradable, closed_reason = self._is_instrument_tradable_now(ticker, now)
                        if not tradable:
                            if defer_key not in self._deferred_session_logged:
                                logger.info(
                                    f"[TIME_EXIT:DEFERRED] Позиция {direction} {symbol} (#{pos_id}): "
                                    f"{closed_reason} — закрытие отложено до открытия сессии."
                                )
                                self._deferred_session_logged.add(defer_key)
                            continue

                        exit_price = self._get_market_exit_price(ticker, direction, quotes, fallback_price=mid)
                        if exit_price is not None:
                            try:
                                ev = self._close_and_record(
                                    pos,
                                    exit_price,
                                    "TIME_EXIT",
                                    now,
                                    extra_data={"held_hours": round(held_trading_hours, 2)},
                                )
                            except Exception as close_exc:
                                if self._is_market_closed_error(close_exc):
                                    next_try = now + timedelta(seconds=self.market_closed_retry_cooldown_sec)
                                    self._deferred_market_closed[defer_key] = next_try
                                    logger.info(
                                        f"[TIME_EXIT:DEFERRED] Позиция {direction} {symbol} (#{pos_id}): "
                                        f"рынок закрыт ({close_exc}) — повтор не ранее {next_try.strftime('%H:%M:%S UTC')}."
                                    )
                                    continue
                                raise
                            self._deferred_market_closed.pop(defer_key, None)
                            self._deferred_session_logged.discard(defer_key)
                            events.append(ev)
                            continue

                # 3. Перевод в безубыток (+1.0 R -> entry_price; заблокирован в окне ролловера)
                if allow_client_triggers and not breakeven_moved and initial_sl > 0.0:
                    initial_risk = (
                        (entry_price - initial_sl) if direction == "LONG" else (initial_sl - entry_price)
                    )
                    ref_price = (bid if bid is not None else mid) if direction == "LONG" else (ask if ask is not None else mid)

                    if initial_risk > 0.0 and ref_price is not None:
                        favorable_move = (
                            (ref_price - entry_price) if direction == "LONG" else (entry_price - ref_price)
                        )
                        r_multiple = favorable_move / initial_risk
                        if r_multiple + 1e-9 >= self.breakeven_trigger_r:
                            raw_be_sl = entry_price
                            be_sl = round(raw_be_sl, decimals + 1)

                            improves_sl = (
                                (current_sl < be_sl < take_profit)
                                if direction == "LONG"
                                else (take_profit < be_sl < current_sl)
                            )
                            if improves_sl:
                                updated = self.broker.modify_position_sl(pos_id, be_sl, breakeven_moved=True)
                                if updated:
                                    msg = (
                                        f"[BREAKEVEN] Позиция {direction} {symbol} (#{pos_id}) достигла "
                                        f"+{r_multiple:.2f}R -> SL перенесен в {be_sl:.{decimals}f} (entry)"
                                    )
                                    logger.info(msg)
                                    events.append(
                                        _make_event(
                                            "BREAKEVEN_MOVED",
                                            ticker,
                                            symbol,
                                            msg,
                                            {
                                                "position_id": pos_id,
                                                "direction": direction,
                                                "price": ref_price,
                                                "entry_price": entry_price,
                                                "old_sl": current_sl,
                                                "new_sl": be_sl,
                                                "stop_loss": be_sl,
                                                "r_multiple": round(r_multiple, 3),
                                                "reason": f"+{r_multiple:.2f}R -> entry",
                                            },
                                        )
                                    )
            except Exception as exc:
                err_msg = f"[ERROR] Ошибка сопровождения позиции {symbol} (#{pos_id}): {exc}"
                logger.error(err_msg)
                events.append(
                    _make_event(
                        "ORDER_ERROR",
                        ticker,
                        symbol,
                        err_msg,
                        {"operation": "OPEN_POSITION_TICK", "position_id": pos_id, "error": str(exc)},
                    )
                )

        return events

    def tick(self, now_utc: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """
        Один цикл сопровождения всех активных лимитных ордеров и открытых позиций (потокобезопасно).
        Учитывает выходные/ролловер, синхронизирует MT5 и проверяет Kill-Switch по плавающей просадке.
        """
        now = _to_utc(now_utc)
        self._prefetch_news_calendar(now)

        with self._lock:
            self._maybe_reset_daily_state(now)
            events: List[Dict[str, Any]] = []

            # 1. Сначала синхронизируем состояние брокера (MT5 -> SQLite)
            events.extend(self._reconcile_broker(now))

            # 2. В выходные рынок закрыт — не шлём ордера на закрытие/отмену в закрытый рынок
            session = get_market_session(now)
            if session == "WEEKEND" and bool(getattr(config, "BLOCK_WEEKEND", True)):
                events.extend(self._maybe_trigger_kill_switch(now))
                return events

            # 2.5. Проверяем Kill-Switch ДО обработки лимиток (чтобы отменить PENDING при просадке equity)
            events.extend(self._maybe_trigger_kill_switch(now))

            allow_client_triggers = not (session == "ROLLOVER" and bool(getattr(config, "BLOCK_ROLLOVER", True)))

            pending_orders = list(self.broker.get_pending_orders() or [])
            open_positions = list(self.broker.get_open_positions() or [])

            tickers = list(
                dict.fromkeys(
                    [str(o["ticker"]) for o in pending_orders if o.get("ticker")]
                    + [str(p["ticker"]) for p in open_positions if p.get("ticker")]
                )
            )
            if tickers:
                quotes = self.broker.get_quotes(tickers) or {}
                events.extend(
                    self._process_pending_orders(
                        pending_orders, quotes, now, allow_client_triggers=allow_client_triggers
                    )
                )
                events.extend(
                    self._process_open_positions(
                        open_positions, quotes, now, allow_client_triggers=allow_client_triggers
                    )
                )

            # 3. Повторно проверяем Kill-Switch после сопровождения позиций (на случай закрытия по SL)
            events.extend(self._maybe_trigger_kill_switch(now, retry_paused_pending=False))
            return events

    def emergency_close_all(self, now_utc: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """
        Атомарное экстренное закрытие (/close_all, P0-6):
        1. Установить паузу (is_paused = True).
        2. Синхронизировать с сервером (reconcile_state).
        3. Отменить все PENDING-ордера (перехватывая ошибки по каждому ордеру отдельно).
        4. Повторно синхронизировать с MT5 (подхватить лимитки, успевшие исполниться во время отмены).
        5. Закрыть все фактически открытые позиции (перехватывая ошибки по каждой позиции отдельно).
        6. Выполнить финальную серверную проверку остаточных ордеров, позиций, UNKNOWN intents и IPC.
        7. Зафиксировать ORDER_ERROR и флаг residual_exposure при любой остаточной экспозиции/ошибке.
        """
        with self._lock:
            now = _to_utc(now_utc)
            # 1. Пауза до любых действий, чтобы параллельный AI-скан не открыл новые сделки
            self.pause("MANUAL: Экстренное закрытие /close_all")
            events: List[Dict[str, Any]] = []

            # 2. Первичная синхронизация с сервером
            events.extend(self._reconcile_broker(now))

            # 3. Отмена всех PENDING-ордеров (с раздельной обработкой ошибок и проверкой исполнения в гонке)
            pending_orders = list(self.broker.get_pending_orders() or [])
            db = getattr(self.broker, "db", None)
            for order in pending_orders:
                order_id = order["id"]
                ticker = str(order.get("ticker", ""))
                symbol = str(order.get("symbol") or _get_display_symbol(ticker))
                direction = str(order.get("direction", "")).upper()
                try:
                    cancelled = self.broker.cancel_order(order_id, "MANUAL", now_utc=now)
                    if cancelled:
                        msg = f"[MANUAL] Отменен лимитный ордер {direction} {symbol} (#{order_id})"
                        logger.info(msg)
                        events.append(
                            _make_event(
                                "ORDER_CANCELLED",
                                ticker,
                                symbol,
                                msg,
                                {
                                    "order_id": order_id,
                                    "order_type": "LIMIT",
                                    "direction": direction,
                                    "price": order.get("entry_price"),
                                    "reason": "MANUAL",
                                },
                            )
                        )
                    else:
                        # Проверяем: ордер успел исполниться (FILLED) или реально остался PENDING/не отменился?
                        refreshed_status: Optional[str] = None
                        if db is not None and callable(getattr(db, "get_order", None)):
                            refreshed = db.get_order(order_id)
                            if refreshed is not None:
                                refreshed_status = str(refreshed.get("status") or "").upper()
                        if refreshed_status == "FILLED":
                            logger.info(
                                f"[MANUAL] Лимитный ордер {direction} {symbol} (#{order_id}) "
                                "успел исполниться во время отмены — будет закрыт на следующем шаге."
                            )
                        else:
                            err_msg = (
                                f"[ERROR] Не удалось отменить лимитный ордер {direction} {symbol} (#{order_id}): "
                                "cancel_order вернул False (ордер остаётся PENDING)"
                            )
                            logger.error(err_msg)
                            events.append(
                                _make_event(
                                    "ORDER_ERROR",
                                    ticker,
                                    symbol,
                                    err_msg,
                                    {
                                        "operation": "MANUAL_CANCEL",
                                        "order_id": order_id,
                                        "error": "cancel_order returned False",
                                    },
                                )
                            )
                except Exception as exc:
                    err_msg = f"[ERROR] Ошибка экстренной отмены ордера {symbol} (#{order_id}): {exc}"
                    logger.error(err_msg)
                    events.append(
                        _make_event(
                            "ORDER_ERROR",
                            ticker,
                            symbol,
                            err_msg,
                            {"operation": "MANUAL_CANCEL", "order_id": order_id, "error": str(exc)},
                        )
                    )

            # 4. Повторная синхронизация с MT5, чтобы подхватить любую лимитку, исполнившуюся во время отмены
            events.extend(self._reconcile_broker(now))

            # 5. Закрытие ВСЕХ фактически открытых позиций (свежий список после повторной сверки!)
            open_positions = list(self.broker.get_open_positions() or [])
            if open_positions:
                pos_tickers = list(dict.fromkeys(str(p["ticker"]) for p in open_positions if p.get("ticker")))
                quotes: Dict[str, Dict[str, Any]] = {}
                if pos_tickers:
                    try:
                        quotes = self.broker.get_quotes(pos_tickers) or {}
                    except Exception as exc:
                        logger.warning(f"[TradeManager] Не удалось получить котировки при emergency_close_all: {exc}")

                for pos in open_positions:
                    pos_id = pos["id"]
                    ticker = str(pos.get("ticker", ""))
                    symbol = str(pos.get("symbol") or _get_display_symbol(ticker))
                    direction = str(pos.get("direction", "")).upper()
                    fallback_px = _to_optional_float(pos.get("entry_price"))
                    exit_price = self._get_market_exit_price(ticker, direction, quotes, fallback_price=fallback_px)
                    if exit_price is None:
                        err_msg = f"[ERROR] Нет цены для экстренного закрытия {symbol} (#{pos_id})"
                        logger.error(err_msg)
                        events.append(
                            _make_event(
                                "ORDER_ERROR",
                                ticker,
                                symbol,
                                err_msg,
                                {"operation": "MANUAL_CLOSE", "position_id": pos_id, "error": "Missing quote"},
                            )
                        )
                        continue
                    try:
                        close_ev = self._close_and_record(pos, exit_price, "MANUAL", now)
                        events.append(close_ev)
                        if close_ev.get("type") == "POSITION_PARTIAL_CLOSED":
                            rem_vol = (close_ev.get("data") or {}).get("remaining_volume")
                            err_msg = (
                                f"[ERROR] Неполное экстренное закрытие {symbol} (#{pos_id}): "
                                f"остаток {rem_vol} лота остаётся OPEN"
                            )
                            logger.error(err_msg)
                            events.append(
                                _make_event(
                                    "ORDER_ERROR",
                                    ticker,
                                    symbol,
                                    err_msg,
                                    {
                                        "operation": "MANUAL_CLOSE_PARTIAL",
                                        "position_id": pos_id,
                                        "remaining_volume": rem_vol,
                                        "error": err_msg,
                                    },
                                )
                            )
                    except Exception as exc:
                        err_msg = f"[ERROR] Ошибка экстренного закрытия {symbol} (#{pos_id}): {exc}"
                        logger.error(err_msg)
                        events.append(
                            _make_event(
                                "ORDER_ERROR",
                                ticker,
                                symbol,
                                err_msg,
                                {"operation": "MANUAL_CLOSE", "position_id": pos_id, "error": str(exc)},
                            )
                        )

            # 6. Финальная серверная проверка остаточных ордеров, позиций, UNKNOWN intents и состояния IPC
            events.extend(self._reconcile_broker(now))
            reconcile_ok, reconcile_err = self._is_reconcile_healthy()
            remaining_open = list(self.broker.get_open_positions() or [])
            remaining_pending = list(self.broker.get_pending_orders() or [])
            remaining_intents = self._get_active_order_intents()
            residual_exposure = bool(
                (not reconcile_ok)
                or len(remaining_open) > 0
                or len(remaining_pending) > 0
                or len(remaining_intents) > 0
            )

            # 7. Фиксация ORDER_ERROR и структурированного отчёта при остаточной экспозиции / сбое сверки
            if residual_exposure:
                parts: List[str] = []
                if remaining_open:
                    parts.append(f"открытых позиций: {len(remaining_open)}")
                if remaining_pending:
                    parts.append(f"отложенных ордеров: {len(remaining_pending)}")
                if remaining_intents:
                    parts.append(f"незакрытых intents: {len(remaining_intents)}")
                if not reconcile_ok:
                    parts.append(f"сбой сверки MT5: {reconcile_err}")
                summary = ", ".join(parts)
                err_msg = f"[ERROR] После /close_all осталась остаточная экспозиция/ошибка ({summary})"
                logger.error(err_msg)
                events.append(
                    _make_event(
                        "ORDER_ERROR",
                        "",
                        "SYSTEM",
                        err_msg,
                        {
                            "operation": "EMERGENCY_CLOSE_VERIFY",
                            "residual_exposure": True,
                            "remaining_open_positions": len(remaining_open),
                            "remaining_pending_orders": len(remaining_pending),
                            "remaining_intents": len(remaining_intents),
                            "reconcile_ok": reconcile_ok,
                            "reconcile_error": reconcile_err or None,
                            "error": summary,
                        },
                    )
                )

            error_events = [e for e in events if str(e.get("type", "")).upper() == "ORDER_ERROR"]
            closed_count = sum(1 for e in events if str(e.get("type", "")).upper() == "POSITION_CLOSED")
            cancelled_count = sum(1 for e in events if str(e.get("type", "")).upper() == "ORDER_CANCELLED")
            self.last_emergency_close_report = {
                "ok": (not residual_exposure) and (len(error_events) == 0),
                "residual_exposure": residual_exposure,
                "closed_positions": closed_count,
                "cancelled_orders": cancelled_count,
                "errors": len(error_events),
                "remaining_open_positions": len(remaining_open),
                "remaining_pending_orders": len(remaining_pending),
                "remaining_intents": len(remaining_intents),
                "reconcile_ok": reconcile_ok,
                "reconcile_error": reconcile_err or None,
            }
            return events
