import json
import logging
import math
import os
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple, Union

import config
from broker import BaseBroker
from data_provider import DataProvider
from market_regime import BROKER_SYMBOL_ALIASES, is_instrument_session_open, strip_broker_suffix
from storage import TradeDatabase

logger = logging.getLogger("MT5Broker")

from mt5_bridge import get_mt5_lock, get_mt5_module, is_mt5_bridge_mode, reset_mt5_bridge


_TRANSIENT_RETCODES = frozenset({
    10004,  # TRADE_RETCODE_REQUOTE
    10020,  # TRADE_RETCODE_PRICE_CHANGED
    10021,  # TRADE_RETCODE_PRICE_OFF
    10024,  # TRADE_RETCODE_TOO_MANY_REQUESTS
})

_AMBIGUOUS_RETCODES = frozenset({
    10012,  # TRADE_RETCODE_TIMEOUT
    10031,  # TRADE_RETCODE_CONNECTION
})

TRADE_RETCODE_MARKET_CLOSED = 10018


class MarketClosedError(RuntimeError):
    """Рынок инструмента временно закрыт (ночной перерыв / 10018 MARKET_CLOSED / SYMBOL_TRADE_MODE_DISABLED)."""

    def __init__(
        self,
        message: str,
        *,
        retcode: Optional[int] = TRADE_RETCODE_MARKET_CLOSED,
        symbol: str = "",
    ):
        super().__init__(message)
        self.retcode = retcode
        self.symbol = symbol


class _OrderPrecheckRejected(RuntimeError):
    """Локальный отказ ревалидации ДО вызова order_send (intent переводится в FAILED, не UNKNOWN)."""


def is_live_trading_env_enabled() -> bool:
    """Второй ключ для Live-торговли: активен ТОЛЬКО при ALLOW_LIVE_TRADING=1."""
    return os.getenv("ALLOW_LIVE_TRADING", "0").strip() == "1"


def is_dual_demo_env_enabled() -> bool:
    """Проверяет, включён ли Dual-Demo режим через переменную окружения DUAL_DEMO_MODE."""
    return os.getenv("DUAL_DEMO_MODE", "").strip().lower() in ("1", "true", "yes")


def validate_live_trading_guard(allow_live: bool, dual_demo: bool = False) -> None:
    """
    Двухключевая защита Live-торговли и безусловный запрет Live в Dual-Demo:
    - В Dual-Demo (--dual-demo / DUAL_DEMO_MODE=1 / >1 профиля) allow_live=True запрещён ВСЕГДА.
    - В single-режиме allow_live=True требует строго ALLOW_LIVE_TRADING=1 в окружении.
    """
    if not allow_live:
        return
    if dual_demo or is_dual_demo_env_enabled():
        raise RuntimeError(
            "ЗАЩИТА: Live-торговля (--allow-live) безусловно запрещена в режиме Dual-Demo "
            "(--dual-demo / DUAL_DEMO_MODE=1), даже если установлен ALLOW_LIVE_TRADING=1."
        )
    if not is_live_trading_env_enabled():
        raise RuntimeError(
            "ЗАЩИТА: Для Live-торговли требуются оба ключа: allow_live=True (--allow-live) "
            "и переменная окружения ALLOW_LIVE_TRADING=1."
        )


def _format_bound_account_json(login: int, server: str, trade_mode: int) -> str:
    return json.dumps(
        {"login": int(login), "server": str(server).strip(), "trade_mode": int(trade_mode)},
        sort_keys=True,
    )


def _parse_bound_account_json(raw: str) -> Tuple[int, str, int]:
    try:
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("not a JSON object")
        b_login = int(payload["login"])
        b_server = str(payload["server"]).strip()
        b_mode = int(payload["trade_mode"])
        if b_login <= 0 or not b_server:
            raise ValueError("empty login/server")
        return (b_login, b_server, b_mode)
    except Exception as exc:
        raise RuntimeError(
            f"ЗАЩИТА: Повреждена запись привязки счёта mt5_bound_account в SQLite: {exc}"
        ) from exc


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _to_utc_dt(value: Optional[Union[datetime, str]]) -> datetime:
    if value is None:
        return _utc_now()
    if isinstance(value, datetime):
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    raw = str(value).strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt = datetime.fromisoformat(raw)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _normalize_ticker_base(ticker: str) -> str:
    return strip_broker_suffix(ticker)


def _pip_size(ticker: str) -> float:
    return DataProvider.get_pip_size(ticker)


def _compute_slippage_pips(
    direction: str,
    expected_price: float,
    fill_price: float,
    pip_size: float,
) -> float:
    """
    Вычисляет проскальзывание со знаком в пипсах (T32):
    - отрицательное = неблагоприятное проскальзывание;
    - положительное = улучшение цены исполнения.
    """
    if pip_size <= 0.0 or not (math.isfinite(expected_price) and math.isfinite(fill_price)):
        return 0.0
    is_long = str(direction).upper() == "LONG"
    diff = (expected_price - fill_price) if is_long else (fill_price - expected_price)
    return round(diff / pip_size, 4)


def _round_to_tick(price: float, sym_info: Any) -> float:
    digits = int(getattr(sym_info, "digits", 5) or 5)
    tick_size = float(getattr(sym_info, "trade_tick_size", 0.0) or 0.0)
    if tick_size > 0.0 and math.isfinite(tick_size):
        rounded = round(round(float(price) / tick_size) * tick_size, digits)
        return float(rounded)
    return round(float(price), digits)


class MT5Broker(BaseBroker):
    """
    Боевой/Demo брокерский адаптер для MetaTrader 5 (Windows).

    Ключевые гарантии безопасности и надёжности:
    - Потокобезопасность IPC через общий замок config.MT5_IPC_LOCK.
    - Автопереподключение при разрыве связи с терминалом и ретраи транзиентных ошибок.
    - По умолчанию разрешён ТОЛЬКО Demo-счёт (ACCOUNT_TRADE_MODE_DEMO); для Live нужен --allow-live.
    - Серверные лимитки и SL/TP управляются сервером MT5 (manages_limit_orders_on_server=True)
      с полноценной синхронизацией reconcile_state() против двойного исполнения и «сиротских» позиций.
    - НИКОГДА не закрывает позицию и не отменяет ордер в SQLite при отказе/разрыве MT5.
    - Валидация tick_size, trade_stops_level, trade_freeze_level, свободной маржи и объёма (floor).
    """

    manages_limit_orders_on_server: bool = True
    manages_sl_tp_on_server: bool = True

    def __init__(
        self,
        db: TradeDatabase,
        terminal_path: Optional[str] = None,
        login: Optional[int] = None,
        password: Optional[str] = None,
        server: Optional[str] = None,
        magic_number: Optional[int] = None,
        allow_live: bool = False,
        deviation: int = 20,
        max_order_retries: int = 3,
        bridge_host: Optional[str] = None,
        bridge_port: Optional[int] = None,
        dual_demo: bool = False,
        commission_enabled: bool = True,
    ):
        self.bridge_host = bridge_host
        self.bridge_port = bridge_port
        self.allow_live = bool(allow_live)
        self.dual_demo = bool(dual_demo) or is_dual_demo_env_enabled()
        self.commission_enabled = bool(commission_enabled)

        # Немедленная проверка двухключевой защиты Live и безусловного запрета Live в Dual-Demo
        validate_live_trading_guard(allow_live=self.allow_live, dual_demo=self.dual_demo)

        self._ipc_lock = get_mt5_lock(bridge_host=self.bridge_host, bridge_port=self.bridge_port)
        self._mt5 = get_mt5_module(bridge_host=bridge_host, bridge_port=bridge_port)

        self.db = db
        self.terminal_path = terminal_path or os.getenv("MT5_TERMINAL_PATH") or getattr(config, "MT5_TERMINAL_PATH", None)
        self.magic_number = int(magic_number if magic_number is not None else getattr(config, "MT5_MAGIC_NUMBER", 20261209))
        self.deviation = int(deviation)
        self.max_order_retries = max(1, int(max_order_retries))

        # В Dual-Demo НЕ подставляем single-account MT5_LOGIN/MT5_PASSWORD/MT5_SERVER,
        # чтобы исключить кросс-контаминацию между Account #1 и Account #2.
        if self.dual_demo:
            self.login = int(login) if login is not None else None
            self.password = password or None
            self.server = str(server).strip() if server and str(server).strip() else None
        else:
            env_login = os.getenv("MT5_LOGIN", "").strip()
            self.login = int(login) if login is not None else (int(env_login) if env_login else None)
            self.password = password or os.getenv("MT5_PASSWORD") or None
            raw_server = server if server is not None else os.getenv("MT5_SERVER")
            self.server = str(raw_server).strip() if raw_server and str(raw_server).strip() else None

        self._symbol_map: Dict[str, str] = {}
        self._all_broker_symbols: List[str] = []
        self._connected = False
        self._bound_account: Optional[Tuple[int, str, int]] = None
        self._account_company: Optional[str] = None
        self._server_utc_offset_hours: Optional[float] = None
        self.last_reconcile_ok: bool = True
        self.last_reconcile_error: Optional[str] = None
        self.last_cancel_retcode: Optional[int] = None
        self._cached_unrealized_pnl_by_pos_id: Dict[int, float] = {}
        self._cached_unrealized_pnl_by_ident: Dict[int, float] = {}
        self._cached_unrealized_pnl_by_ticket: Dict[int, float] = {}
        self._cached_account_info: Optional[Dict[str, Any]] = None
        self._cached_live_positions: Dict[int, Dict[str, Any]] = {}
        self._data_helper = DataProvider(
            source="mt5",
            mt5_broker=self,
            mt5_bridge_host=self.bridge_host,
            mt5_bridge_port=self.bridge_port,
        )
        self.connect()

    def _extract_account_identity(self, acc: Any) -> Tuple[int, str, int]:
        if acc is None:
            raise RuntimeError("MT5 account_info() вернул None при проверке идентичности счёта.")
        try:
            acc_login = int(getattr(acc, "login", 0) or 0)
        except (TypeError, ValueError):
            acc_login = 0
        acc_server = str(getattr(acc, "server", "") or "").strip()
        raw_mode = getattr(acc, "trade_mode", None)
        if acc_login <= 0 or not acc_server or raw_mode is None:
            raise RuntimeError(
                f"ЗАЩИТА: Некорректная идентификация MT5-счёта "
                f"(login={acc_login!r}, server={acc_server!r}, trade_mode={raw_mode!r})."
            )
        return (acc_login, acc_server, int(raw_mode))

    def _validate_trade_mode(self, acc_login: int, acc_server: str, acc_trade_mode: int) -> bool:
        validate_live_trading_guard(allow_live=self.allow_live, dual_demo=self.dual_demo)
        demo_mode = int(self._mt5.ACCOUNT_TRADE_MODE_DEMO)
        is_demo = acc_trade_mode == demo_mode
        if not is_demo and not self.allow_live:
            real_mode = getattr(self._mt5, "ACCOUNT_TRADE_MODE_REAL", 2)
            contest_mode = getattr(self._mt5, "ACCOUNT_TRADE_MODE_CONTEST", 1)
            if acc_trade_mode == real_mode:
                mode_name = "REAL"
            elif acc_trade_mode == contest_mode:
                mode_name = "CONTEST"
            else:
                mode_name = str(acc_trade_mode)
            raise RuntimeError(
                f"ЗАЩИТА: MT5 подключен к счету режима {mode_name} (login={acc_login}, server={acc_server}). "
                "По умолчанию разрешен только DEMO-счет. Для реального счета требуются --allow-live и ALLOW_LIVE_TRADING=1."
            )
        return is_demo

    def _assert_account_identity(self, acc: Optional[Any] = None) -> Any:
        """
        Непрерывная проверка идентичности активного счёта MT5 (login + server + trade_mode),
        двухключевой защиты Live/Demo и SQLite-привязки mt5_bound_account.
        Должна вызываться внутри MT5_IPC_LOCK непосредственно перед брокерскими операциями.
        """
        if self._mt5 is None:
            raise RuntimeError("MT5 модуль не инициализирован.")
        validate_live_trading_guard(allow_live=self.allow_live, dual_demo=self.dual_demo)
        if acc is None:
            acc = self._mt5.account_info()
        current_id = self._extract_account_identity(acc)
        acc_login, acc_server, acc_trade_mode = current_id
        self._validate_trade_mode(acc_login, acc_server, acc_trade_mode)

        if self.login is not None and acc_login != int(self.login):
            raise RuntimeError(
                f"ЗАЩИТА: Несовпадение MT5 login (ожидался {self.login}, подключён {acc_login}). Операция заблокирована."
            )
        if self.server is not None and acc_server != str(self.server).strip():
            raise RuntimeError(
                f"ЗАЩИТА: Несовпадение MT5 server (ожидался {self.server!r}, подключён {acc_server!r}). Операция заблокирована."
            )
        if self._bound_account is None:
            raise RuntimeError("ЗАЩИТА: MT5Broker не привязан к счёту (_bound_account не установлен).")
        if current_id != self._bound_account:
            raise RuntimeError(
                f"ЗАЩИТА: Обнаружено переключение счёта MT5! "
                f"Привязанный счёт={self._bound_account}, текущий={current_id}. Операция заблокирована."
            )

        raw_db_bound = self.db.get_state("mt5_bound_account")
        if raw_db_bound is not None and raw_db_bound.strip():
            db_bound = _parse_bound_account_json(raw_db_bound)
            if current_id != db_bound:
                raise RuntimeError(
                    f"ЗАЩИТА: Несовпадение с привязкой SQLite mt5_bound_account! "
                    f"SQLite={db_bound}, текущий MT5={current_id}. Операция заблокирована."
                )
        return acc

    def _ensure_connected(self) -> None:
        """Проверяет живое соединение с терминалом MT5 (или Wine-мостом), идентичность счёта и при обрыве переподключается."""
        with self._ipc_lock:
            try:
                term = self._mt5.terminal_info() if self._mt5 is not None else None
                acc = self._mt5.account_info() if term is not None else None
            except Exception as exc:
                self._connected = False
                logger.warning("[MT5Broker] Ошибка проверки соединения MT5 (%s) — сброс моста...", exc)
                if is_mt5_bridge_mode(bridge_host=self.bridge_host):
                    self._mt5 = None
                    reset_mt5_bridge(bridge_host=self.bridge_host, bridge_port=self.bridge_port)
                    self._mt5 = get_mt5_module(bridge_host=self.bridge_host, bridge_port=self.bridge_port)
                term = None
                acc = None

            if term is not None and acc is not None and getattr(term, "connected", True):
                try:
                    self._assert_account_identity(acc)
                    return
                except RuntimeError as id_err:
                    has_matching_creds = bool(
                        self.login
                        and self.password
                        and self.server
                        and self._bound_account is not None
                        and int(self.login) == self._bound_account[0]
                        and str(self.server).strip() == self._bound_account[1]
                    )
                    if not has_matching_creds:
                        self._connected = False
                        raise
                    logger.warning(
                        "[MT5Broker] Обнаружено переключение счёта MT5 (%s) — попытка повторного входа в привязанный счёт %s...",
                        id_err,
                        self._bound_account,
                    )
                    self._connected = False
                    self.connect()
                    return

            logger.warning("[MT5Broker] Обнаружен разрыв связи с терминалом MT5 — выполняем переподключение...")
            self._connected = False
            self.connect()

    def connect(self) -> Dict[str, Any]:
        """Инициализирует подключение к терминалу MT5, проверяет Demo/Live guard, привязку счёта и синхронизирует состояние."""
        validate_live_trading_guard(allow_live=self.allow_live, dual_demo=self.dual_demo)
        if self._mt5 is None:
            self._mt5 = get_mt5_module(bridge_host=self.bridge_host, bridge_port=self.bridge_port)
        with self._ipc_lock:
            init_kwargs: Dict[str, Any] = {}
            if self.terminal_path and not is_mt5_bridge_mode(bridge_host=self.bridge_host):
                init_kwargs["path"] = self.terminal_path
            if self.login and self.password and self.server:
                init_kwargs["login"] = self.login
                init_kwargs["password"] = self.password
                init_kwargs["server"] = self.server

            if not self._mt5.initialize(**init_kwargs):
                err = self._mt5.last_error()
                raise RuntimeError(
                    f"Не удалось подключиться к MetaTrader 5 (path={self.terminal_path}): {err}. "
                    "Убедитесь, что терминал MT5 установлен и выполнен вход в торговый счет."
                )

            try:
                acc = self._mt5.account_info()
                if acc is None:
                    err = self._mt5.last_error()
                    raise RuntimeError(f"MT5 запущен, но account_info() вернул None (выполните вход в счет): {err}")

                current_id = self._extract_account_identity(acc)
                acc_login, acc_server, acc_trade_mode = current_id
                is_demo = self._validate_trade_mode(acc_login, acc_server, acc_trade_mode)

                if self.login is not None and acc_login != int(self.login):
                    raise RuntimeError(
                        f"ЗАЩИТА: MT5 подключён к счёту login={acc_login}, но ожидался login={self.login}."
                    )
                if self.server is not None and acc_server != str(self.server).strip():
                    raise RuntimeError(
                        f"ЗАЩИТА: MT5 подключён к серверу {acc_server!r}, но ожидался {self.server!r}."
                    )

                raw_db_bound = self.db.get_state("mt5_bound_account")
                if raw_db_bound is not None and raw_db_bound.strip():
                    db_bound = _parse_bound_account_json(raw_db_bound)
                    if current_id != db_bound:
                        raise RuntimeError(
                            f"ЗАЩИТА: SQLite БД уже привязана к счёту {db_bound}, "
                            f"но MT5 подключён к {current_id}. Смешивание счетов или Demo/Live в одной БД запрещено!"
                        )
                if self._bound_account is not None and current_id != self._bound_account:
                    raise RuntimeError(
                        f"ЗАЩИТА: Экземпляр MT5Broker привязан к счёту {self._bound_account}, "
                        f"но переподключение вернуло {current_id}."
                    )

                if raw_db_bound is None or not raw_db_bound.strip():
                    self.db.set_state(
                        "mt5_bound_account",
                        _format_bound_account_json(acc_login, acc_server, acc_trade_mode),
                    )
                self._bound_account = current_id
                self._account_company = str(getattr(acc, "company", "") or "").strip() or None
            except Exception:
                self._connected = False
                self._mt5.shutdown()
                raise

            term = self._mt5.terminal_info()
            if term is not None and not term.trade_allowed:
                logger.warning(
                    "В терминале MT5 отключена 'Алгоритмическая торговля' (trade_allowed=False). "
                    "Котировки и чтение счета работают, но выставление ордеров будет отклонено до включения кнопки Algo Trading."
                )

            self._connected = True
            self._build_symbol_cache()
            self._presubscribe_active_universe()
            self._server_utc_offset_hours = self._data_helper.detect_mt5_server_utc_offset_hours(self._mt5)

            # Сначала актуализируем реальный баланс из MT5, затем выполняем daily reset (чтобы daily_start_balance был точным!)
            real_balance = float(acc.balance)
            state = self.db.get_account_state()
            init_updates: Dict[str, Any] = {"balance": real_balance}
            if abs(float(state.get("daily_start_balance", 0.0)) - float(state.get("initial_balance", 0.0))) < 1e-6 and float(state.get("daily_pnl", 0.0)) == 0.0:
                init_updates["initial_balance"] = real_balance
                init_updates["daily_start_balance"] = real_balance
            self.db.update_account_state(**init_updates)
            self.db.reset_daily_counters_if_new_day(_utc_now())

            logger.info(
                f"[MT5Broker] Подключено к MT5: login={acc.login} | server={acc.server} | "
                f"mode={'DEMO' if is_demo else 'LIVE'} | balance={real_balance:.2f} {acc.currency} | "
                f"leverage=1:{acc.leverage} | utc_offset={self._server_utc_offset_hours:+.0f}h | "
                f"trade_allowed={bool(term.trade_allowed) if term else False}"
            )
            info = {
                "login": acc.login,
                "server": acc.server,
                "company": acc.company,
                "currency": acc.currency,
                "balance": real_balance,
                "equity": float(acc.equity),
                "leverage": int(acc.leverage),
                "is_demo": is_demo,
                "trade_allowed": bool(term.trade_allowed) if term else False,
                "symbols_count": len(self._all_broker_symbols),
                "server_utc_offset_hours": self._server_utc_offset_hours,
            }

        # Сразу сверяем открытые позиции и отложенные ордера при старте
        try:
            self.reconcile_state(_utc_now())
        except Exception as exc:
            logger.warning(f"[MT5Broker] Ошибка стартовой синхронизации с MT5: {exc}")

        return info

    def disconnect(self) -> None:
        with self._ipc_lock:
            if self._connected and self._mt5 is not None:
                self._mt5.shutdown()
                self._connected = False

    def get_feed_group_key(self, default_server: str = "") -> str:
        """
        Read-only идентификатор брокерского фида без блокирующих RPyC-вызовов.
        Использует закэшированные при connect() метаданные (_bound_account, _server_utc_offset_hours)
        или fallback на self.server / default_server.
        """
        raw_server = ""
        trade_mode = 0
        if self._bound_account is not None:
            raw_server = str(self._bound_account[1] or "")
            trade_mode = int(self._bound_account[2])
        if not raw_server and isinstance(self._cached_account_info, dict):
            raw_server = str(self._cached_account_info.get("server") or "")
        if not raw_server and self.server:
            raw_server = str(self.server)
        if not raw_server and default_server:
            raw_server = str(default_server)

        norm_server = raw_server.strip().lower()
        if not norm_server:
            if self.bridge_host:
                norm_server = f"{str(self.bridge_host).strip().lower()}:{self.bridge_port or 18812}"
            else:
                norm_server = "unknown"

        raw_offset = self._server_utc_offset_hours
        if raw_offset is not None and not isinstance(raw_offset, bool):
            try:
                off_f = float(raw_offset)
                tz_token = str(int(off_f)) if math.isfinite(off_f) else (default_server.strip().lower() or "unknown")
            except (TypeError, ValueError):
                tz_token = default_server.strip().lower() or "unknown"
        else:
            tz_token = default_server.strip().lower() or "unknown"

        return f"{norm_server}|mode={trade_mode}|tz={tz_token}"

    def _build_symbol_cache(self) -> None:
        symbols = self._mt5.symbols_get()
        if not symbols:
            return
        self._all_broker_symbols = [s.name for s in symbols]
        self._symbol_map = {}

    def _presubscribe_active_universe(self) -> int:
        """
        Предварительно подписывает в Market Watch инструменты активной вселенной,
        присутствующие у брокера (безопасно, без падения при ошибке отдельного символа).
        """
        if not self._all_broker_symbols:
            return 0
        try:
            universe = list(config.get_active_trading_universe(include_metals_and_indices=True))
        except Exception as exc:
            logger.warning(f"[MT5Broker] Не удалось получить активную вселенную для Market Watch: {exc}")
            return 0

        subscribed = 0
        for ticker in universe:
            try:
                sym = self.resolve_symbol(ticker)
                if sym:
                    subscribed += 1
            except Exception as exc:
                logger.warning(f"[MT5Broker] Пропуск предподписки {ticker} в Market Watch: {exc}")

        if subscribed > 0:
            logger.info(
                f"[MT5Broker] Предподписано в Market Watch: {subscribed}/{len(universe)} инструментов активной вселенной."
            )
        return subscribed

    def resolve_symbol_with_status(self, ticker: str) -> Tuple[Optional[str], bool]:
        """
        Сопоставляет тикер ('EURUSD=X' / 'EUR/USD' / 'XAUUSD' / 'US500') с торгуемым символом MT5
        и возвращает (broker_symbol, newly_selected), фиксируя visible ДО вызова symbol_select().
        """
        base = _normalize_ticker_base(ticker)
        if not base:
            return None, False

        with self._ipc_lock:
            if base in self._symbol_map:
                sym_name = self._symbol_map[base]
                info = self._mt5.symbol_info(sym_name)
                was_visible = bool(getattr(info, "visible", True)) if info is not None else True
                if not was_visible:
                    if self._mt5.symbol_select(sym_name, True):
                        return sym_name, True
                return sym_name, False

            if not self._all_broker_symbols:
                self._build_symbol_cache()

            trade_mode_full = getattr(self._mt5, "SYMBOL_TRADE_MODE_FULL", 4)
            trade_mode_disabled = getattr(self._mt5, "SYMBOL_TRADE_MODE_DISABLED", 0)

            def _trade_priority(sym_name: str) -> Tuple[int, bool]:
                info = self._mt5.symbol_info(sym_name)
                if info is None:
                    return -1, True
                mode = int(getattr(info, "trade_mode", trade_mode_full))
                if mode == trade_mode_disabled:
                    return -1, True
                was_visible = bool(getattr(info, "visible", True))
                return (2 if mode == trade_mode_full else 1), was_visible

            # 1. Точное совпадение
            for name in self._all_broker_symbols:
                if name.upper() == base:
                    prio, was_visible = _trade_priority(name)
                    if prio > 0 and self._mt5.symbol_select(name, True):
                        self._symbol_map[base] = name
                        return name, (not was_visible)

            # 2. Строгое точное совпадение (case-insensitive) по таблице брокерских алиасов
            aliases = BROKER_SYMBOL_ALIASES.get(base, ())
            if aliases:
                alias_scored: List[Tuple[int, int, str, bool]] = []
                for alias_idx, alias in enumerate(aliases):
                    alias_upper = alias.upper()
                    for name in self._all_broker_symbols:
                        if name.upper() == alias_upper:
                            prio, was_visible = _trade_priority(name)
                            if prio > 0:
                                alias_scored.append((-prio, alias_idx, name, was_visible))
                if alias_scored:
                    alias_scored.sort()
                    for _, _, chosen, was_visible in alias_scored:
                        if self._mt5.symbol_select(chosen, True):
                            self._symbol_map[base] = chosen
                            return chosen, (not was_visible)

            # 3. Совпадение с суффиксом брокера (исключая коллизию цифр вроде US30 -> US300)
            scored: List[Tuple[int, int, str, bool]] = []
            for name in self._all_broker_symbols:
                nu = name.upper()
                if not nu.startswith(base) or len(nu) > len(base) + 6:
                    continue
                tail = nu[len(base):]
                if tail and base[-1].isdigit() and tail[0].isdigit():
                    continue
                prio, was_visible = _trade_priority(name)
                if prio > 0:
                    scored.append((-prio, len(name), name, was_visible))

            if scored:
                scored.sort()
                for _, _, chosen, was_visible in scored:
                    if self._mt5.symbol_select(chosen, True):
                        self._symbol_map[base] = chosen
                        return chosen, (not was_visible)
        return None, False

    def resolve_symbol(self, ticker: str) -> Optional[str]:
        """Сопоставляет тикер ('EURUSD=X' / 'EUR/USD' / 'XAUUSD' / 'US500') с торгуемым символом MT5."""
        sym, _ = self.resolve_symbol_with_status(ticker)
        return sym

    def get_symbol_risk_specs(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Возвращает живые параметры MT5 symbol_info для точного расчёта лота в RiskManager."""
        try:
            self._ensure_connected()
            sym = self.resolve_symbol(ticker)
            if not sym:
                return None
            with self._ipc_lock:
                info = self._mt5.symbol_info(sym)
                acc = self._mt5.account_info()
            if info is None:
                return None
            acc_currency = str(getattr(acc, "currency", "") or "").strip() if acc is not None else ""
            return {
                "broker_symbol": sym,
                "tick_value": float(getattr(info, "trade_tick_value", 0.0) or 0.0),
                "tick_value_loss": float(getattr(info, "trade_tick_value_loss", 0.0) or 0.0),
                "tick_size": float(getattr(info, "trade_tick_size", 0.0) or 0.0),
                "contract_size": float(getattr(info, "trade_contract_size", 0.0) or 0.0),
                "volume_min": float(getattr(info, "volume_min", 0.01) or 0.01),
                "volume_max": float(getattr(info, "volume_max", 50.0) or 50.0),
                "volume_step": float(getattr(info, "volume_step", 0.01) or 0.01),
                "digits": int(getattr(info, "digits", 5) or 5),
                "account_currency": acc_currency,
                "require_exact_specs": True,
            }
        except Exception as exc:
            logger.warning(f"[MT5Broker] Не удалось получить risk specs для {ticker}: {exc}")
            return None

    def _calc_exact_loss_locked(
        self,
        sym: str,
        sym_info: Any,
        direction: str,
        entry_price: float,
        sl_price: float,
        lot_size: float = 1.0,
    ) -> Optional[float]:
        """
        Рассчитывает точный денежный убыток в валюте депозита (внутри MT5_IPC_LOCK):
        1. Основной источник: нативный MT5 order_calc_profit(order_type, sym, lot_size, entry_price, sl_price).
           Принимается только конечное отрицательное значение (возвращается abs(profit)).
        2. Допустимый фолбэк: ТОЛЬКО достоверный серверный trade_tick_value_loss / trade_tick_value > 0
           при известной валюте счёта и валидной геометрии SL/Entry.
        3. При битой геометрии или отсутствии достоверных серверных спецификаций возвращает None.
        """
        norm_dir = str(direction or "").strip().upper()
        if norm_dir not in ("LONG", "SHORT"):
            return None
        try:
            entry = float(entry_price)
            sl = float(sl_price)
            vol = float(lot_size)
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(entry) and math.isfinite(sl) and math.isfinite(vol)):
            return None
        if entry <= 0.0 or sl <= 0.0 or vol <= 0.0:
            return None

        is_long = norm_dir == "LONG"
        # Битая геометрия: без фолбэка, сразу отказ
        if is_long and sl >= entry:
            return None
        if (not is_long) and sl <= entry:
            return None

        order_type = self._mt5.ORDER_TYPE_BUY if is_long else self._mt5.ORDER_TYPE_SELL

        calc_profit_fn = getattr(self._mt5, "order_calc_profit", None)
        if callable(calc_profit_fn):
            try:
                profit = calc_profit_fn(order_type, sym, vol, entry, sl)
            except Exception as exc:
                logger.warning(f"[MT5Broker] Ошибка order_calc_profit для {sym}: {exc}")
                profit = None
            if profit is not None and not isinstance(profit, bool):
                try:
                    pf = float(profit)
                except (TypeError, ValueError):
                    pf = float("nan")
                if math.isfinite(pf) and pf < 0.0:
                    return abs(pf)

        # Фолбэк ТОЛЬКО на достоверный серверный trade_tick_value_loss / trade_tick_value > 0 при известной валюте счёта
        if sym_info is None:
            sym_info = self._mt5.symbol_info(sym)
        if sym_info is None:
            return None
        acc = self._mt5.account_info()
        acc_currency = str(getattr(acc, "currency", "") or "").strip() if acc is not None else ""
        if not acc_currency:
            return None

        tick_size = float(getattr(sym_info, "trade_tick_size", 0.0) or 0.0)
        tick_val_loss = float(getattr(sym_info, "trade_tick_value_loss", 0.0) or 0.0)
        tick_val_raw = float(getattr(sym_info, "trade_tick_value", 0.0) or 0.0)
        tick_val = tick_val_loss if (math.isfinite(tick_val_loss) and tick_val_loss > 0.0) else tick_val_raw

        if math.isfinite(tick_size) and tick_size > 0.0 and math.isfinite(tick_val) and tick_val > 0.0:
            loss = (abs(entry - sl) / tick_size) * tick_val * vol
            if math.isfinite(loss) and loss > 0.0:
                return loss
        return None

    def calc_exact_loss(
        self,
        ticker: str,
        direction: str,
        entry_price: float,
        sl_price: float,
        lot_size: float = 1.0,
    ) -> Optional[float]:
        """Возвращает точный денежный убыток в валюте депозита для заданного объёма или None."""
        try:
            self._ensure_connected()
            sym = self.resolve_symbol(ticker)
            if not sym:
                return None
            with self._ipc_lock:
                sym_info = self._mt5.symbol_info(sym)
                return self._calc_exact_loss_locked(
                    sym=sym,
                    sym_info=sym_info,
                    direction=direction,
                    entry_price=entry_price,
                    sl_price=sl_price,
                    lot_size=lot_size,
                )
        except Exception as exc:
            logger.warning(f"[MT5Broker] Не удалось рассчитать точный убыток для {ticker}: {exc}")
            return None

    def calc_exact_loss_per_lot(
        self,
        ticker: str,
        direction: str,
        entry_price: float,
        sl_price: float,
    ) -> Optional[float]:
        """Возвращает точный денежный убыток на 1.00 лот в валюте депозита через MT5 order_calc_profit или None."""
        return self.calc_exact_loss(
            ticker=ticker,
            direction=direction,
            entry_price=entry_price,
            sl_price=sl_price,
            lot_size=1.0,
        )

    def _candidate_filling_modes(self, sym_info: Any, is_pending: bool = False) -> List[int]:
        """Возвращает приоритетный список режимов исполнения (с fallback при 10030 INVALID_FILL)."""
        if is_pending:
            return [self._mt5.ORDER_FILLING_RETURN, self._mt5.ORDER_FILLING_IOC, self._mt5.ORDER_FILLING_FOK]
        filling = int(getattr(sym_info, "filling_mode", 0) or 0)
        modes: List[int] = []
        if filling & 1:
            modes.append(self._mt5.ORDER_FILLING_FOK)
        if filling & 2:
            modes.append(self._mt5.ORDER_FILLING_IOC)
        if self._mt5.ORDER_FILLING_RETURN not in modes:
            modes.append(self._mt5.ORDER_FILLING_RETURN)
        for fallback in (self._mt5.ORDER_FILLING_IOC, self._mt5.ORDER_FILLING_FOK):
            if fallback not in modes:
                modes.append(fallback)
        return modes

    @staticmethod
    def _normalize_volume(sym_info: Any, lot_size: float) -> float:
        """
        Нормализует объём строго ВНИЗ (floor) по volume_step.
        Если lot_size меньше volume_min более чем в MAX_LOT_RISK_OVERSHOOT раз — отклоняет ордер,
        не допуская молчаливого 10x–100x завышения риска!
        """
        vmin = float(getattr(sym_info, "volume_min", 0.01) or 0.01)
        vmax = float(getattr(sym_info, "volume_max", 100.0) or 100.0)
        vstep = float(getattr(sym_info, "volume_step", 0.01) or 0.01)
        req_lot = float(lot_size)
        if not math.isfinite(req_lot) or req_lot <= 0.0:
            raise ValueError(f"Некорректный объём ордера: {lot_size}")

        overshoot = float(getattr(config, "MAX_LOT_RISK_OVERSHOOT", 1.35))
        if req_lot < vmin:
            if vmin > req_lot * overshoot:
                raise ValueError(
                    f"Запрошенный лот {req_lot:.4f} ниже volume_min={vmin} "
                    f"(превышение риска > {overshoot:.2f}x — ордер отклонён)"
                )
            return vmin

        clamped = min(req_lot, vmax)
        steps = math.floor(((clamped - vmin) + 1e-12) / vstep)
        vol = vmin + max(0, steps) * vstep
        decimals = max(0, len(f"{vstep:.8f}".rstrip("0").split(".")[-1]))
        return round(max(vmin, min(vol, vmax)), decimals)

    def _validate_stops_geometry(
        self,
        sym: str,
        sym_info: Any,
        is_long: bool,
        exec_price: float,
        sl_price: float,
        tp_price: float,
        bid: Optional[float] = None,
        ask: Optional[float] = None,
        is_pending: bool = False,
    ) -> None:
        """
        Проверяет геометрию SL/TP и минимальные дистанции trade_stops_level / trade_freeze_level
        строго по спецификации MQL5:
        - Рыночный LONG (вход по Ask): SL и TP проверяются относительно живого Bid (Bid - SL >= min_dist, TP - Bid >= min_dist).
        - Рыночный SHORT (вход по Bid): SL и TP проверяются относительно живого Ask (SL - Ask >= min_dist и Ask < SL, Ask - TP >= min_dist).
        - Отложенный LIMIT: SL и TP проверяются относительно цены ордера exec_price.
        """
        point = float(getattr(sym_info, "point", 0.0) or 0.0)
        stops_lvl = int(getattr(sym_info, "trade_stops_level", 0) or 0)
        freeze_lvl = int(getattr(sym_info, "trade_freeze_level", 0) or 0)
        min_dist = max(stops_lvl, freeze_lvl) * point

        if not is_pending and bid is not None and ask is not None:
            b = float(bid)
            a = float(ask)
            if not (math.isfinite(b) and math.isfinite(a) and b > 0.0 and a > 0.0 and a >= b):
                raise ValueError(f"Невалидные живые котировки Bid/Ask для {sym}: bid={bid}, ask={ask}")

            if is_long:
                if not (sl_price < b < tp_price) or not (sl_price < exec_price):
                    raise ValueError(
                        f"Нарушена MQL5-геометрия рыночного LONG для {sym}: "
                        f"SL={sl_price}, Bid={b}, Ask={a}, Entry={exec_price}, TP={tp_price}"
                    )
                if min_dist > 0.0:
                    if (b - sl_price) < min_dist - 1e-12:
                        raise ValueError(
                            f"SL слишком близко к Bid для LONG {sym}: "
                            f"Bid-SL={b - sl_price:.6f} < min={min_dist:.6f}"
                        )
                    if (tp_price - b) < min_dist - 1e-12:
                        raise ValueError(
                            f"TP слишком близко к Bid для LONG {sym}: "
                            f"TP-Bid={tp_price - b:.6f} < min={min_dist:.6f}"
                        )
            else:
                if not (tp_price < a < sl_price) or not (exec_price < sl_price):
                    raise ValueError(
                        f"Нарушена MQL5-геометрия рыночного SHORT для {sym}: "
                        f"TP={tp_price}, Bid={b}, Ask={a}, Entry={exec_price}, SL={sl_price}"
                    )
                if min_dist > 0.0:
                    if (sl_price - a) < min_dist - 1e-12:
                        raise ValueError(
                            f"SL слишком близко к Ask для SHORT {sym}: "
                            f"SL-Ask={sl_price - a:.6f} < min={min_dist:.6f}"
                        )
                    if (a - tp_price) < min_dist - 1e-12:
                        raise ValueError(
                            f"TP слишком близко к Ask для SHORT {sym}: "
                            f"Ask-TP={a - tp_price:.6f} < min={min_dist:.6f}"
                        )
            return

        if is_long:
            if not (sl_price < exec_price < tp_price):
                raise ValueError(
                    f"Нарушена геометрия LONG для {sym}: SL={sl_price}, Entry={exec_price}, TP={tp_price}"
                )
        else:
            if not (tp_price < exec_price < sl_price):
                raise ValueError(
                    f"Нарушена геометрия SHORT для {sym}: TP={tp_price}, Entry={exec_price}, SL={sl_price}"
                )

        if min_dist > 0.0:
            if abs(exec_price - sl_price) < min_dist - 1e-12:
                raise ValueError(f"SL слишком близко к цене для {sym}: dist={abs(exec_price - sl_price):.6f} < min={min_dist:.6f}")
            if abs(tp_price - exec_price) < min_dist - 1e-12:
                raise ValueError(f"TP слишком близко к цене для {sym}: dist={abs(tp_price - exec_price):.6f} < min={min_dist:.6f}")

    def _validate_stops_and_margin(
        self,
        sym: str,
        sym_info: Any,
        order_type: int,
        is_long: bool,
        exec_price: float,
        sl_price: float,
        tp_price: float,
        vol: float,
        bid: Optional[float] = None,
        ask: Optional[float] = None,
        is_pending: bool = False,
    ) -> None:
        """Проверяет геометрию SL/TP (по живым Bid/Ask для рыночных ордеров), stops/freeze level и свободную маржу."""
        self._validate_stops_geometry(
            sym=sym,
            sym_info=sym_info,
            is_long=is_long,
            exec_price=exec_price,
            sl_price=sl_price,
            tp_price=tp_price,
            bid=bid,
            ask=ask,
            is_pending=is_pending,
        )

        # Проверка свободной маржи
        acc = self._mt5.account_info()
        if acc is not None:
            margin_req = self._mt5.order_calc_margin(order_type, sym, vol, exec_price)
            if margin_req is not None and margin_req > float(acc.margin_free):
                raise ValueError(
                    f"Недостаточно свободной маржи для {sym} ({vol} lot): "
                    f"требуется {margin_req:.2f}, свободно {float(acc.margin_free):.2f}"
                )

    def _get_commission_per_lot_usd(self, symbol: str) -> float:
        """Возвращает round-trip комиссию за 1.00 лот (USD) с учётом флага профиля commission_enabled."""
        return config.get_round_trip_commission_per_lot_usd(
            symbol,
            enabled=bool(getattr(self, "commission_enabled", True)),
        )

    def _fit_volume_to_risk_budget_locked(
        self,
        *,
        sym: str,
        sym_info: Any,
        direction: str,
        exec_price: float,
        sl_price: float,
        max_vol: float,
        risk_budget: float,
        order_kind: str = "MARKET",
    ) -> Tuple[float, float, float, float]:
        """
        Проверяет суммарный денежный риск (exact_price_loss + abs(vol) * comm_per_lot) против risk_budget
        и при превышении безопасно масштабирует объём ВНИЗ по volume_step (без округления вверх сверх бюджета).
        Возвращает (validated_vol, total_risk, price_loss, est_commission).
        """
        comm_per_lot = self._get_commission_per_lot_usd(sym)
        candidate_vol = float(max_vol)
        price_loss = self._calc_exact_loss_locked(
            sym=sym,
            sym_info=sym_info,
            direction=direction,
            entry_price=exec_price,
            sl_price=sl_price,
            lot_size=candidate_vol,
        )
        if price_loss is None or not math.isfinite(price_loss) or price_loss <= 0.0:
            raise _OrderPrecheckRejected(
                f"Не удалось достоверно рассчитать фактический денежный риск для {sym} по цене {exec_price}"
            )

        est_comm = abs(candidate_vol) * comm_per_lot
        actual_total_risk = price_loss + est_comm

        budget = float(risk_budget)
        if math.isfinite(budget) and budget > 0.0 and actual_total_risk > budget + 1e-6:
            price_loss_per_lot = self._calc_exact_loss_locked(
                sym=sym,
                sym_info=sym_info,
                direction=direction,
                entry_price=exec_price,
                sl_price=sl_price,
                lot_size=1.0,
            )
            if price_loss_per_lot is None or not math.isfinite(price_loss_per_lot) or price_loss_per_lot <= 0.0:
                raise _OrderPrecheckRejected(
                    f"Не удалось рассчитать loss_per_lot для пересчёта лота {sym} по цене {exec_price}"
                )
            total_loss_per_lot = price_loss_per_lot + comm_per_lot

            vmin = float(getattr(sym_info, "volume_min", 0.01) or 0.01)
            vmax = float(getattr(sym_info, "volume_max", 100.0) or 100.0)
            vstep = float(getattr(sym_info, "volume_step", 0.01) or 0.01)
            safe_step = vstep if (math.isfinite(vstep) and vstep > 0.0) else 0.01
            decimals = max(0, len(f"{safe_step:.8f}".rstrip("0").split(".")[-1]))

            raw_lot = budget / total_loss_per_lot
            if raw_lot < vmin - 1e-12:
                vmin_price_loss = self._calc_exact_loss_locked(
                    sym=sym,
                    sym_info=sym_info,
                    direction=direction,
                    entry_price=exec_price,
                    sl_price=sl_price,
                    lot_size=vmin,
                )
                vmin_comm = abs(vmin) * comm_per_lot
                vmin_total_risk = (
                    (vmin_price_loss + vmin_comm)
                    if (vmin_price_loss is not None and math.isfinite(vmin_price_loss) and vmin_price_loss > 0.0)
                    else None
                )
                if vmin_total_risk is None or vmin_total_risk > budget + 1e-6:
                    raise _OrderPrecheckRejected(
                        f"Фактический риск {sym} при цене {exec_price} превышает бюджет {budget:.2f} "
                        f"даже при минимальном лоте {vmin} "
                        f"(price_loss={vmin_price_loss}, est_comm={vmin_comm:.2f}, total={vmin_total_risk})"
                    )
                candidate_vol = vmin
                price_loss = float(vmin_price_loss)
                est_comm = vmin_comm
                actual_total_risk = float(vmin_total_risk)
            else:
                clamped = min(raw_lot, candidate_vol, vmax)
                steps = math.floor(((clamped - vmin) + 1e-12) / safe_step)
                candidate_vol = round(max(vmin, min(vmin + max(0, steps) * safe_step, candidate_vol, vmax)), decimals)
                price_loss = self._calc_exact_loss_locked(
                    sym=sym,
                    sym_info=sym_info,
                    direction=direction,
                    entry_price=exec_price,
                    sl_price=sl_price,
                    lot_size=candidate_vol,
                )
                if price_loss is None or not math.isfinite(price_loss) or price_loss <= 0.0:
                    raise _OrderPrecheckRejected(
                        f"Повторная проверка убытка для {sym} ({candidate_vol} lot) вернула невалидное значение"
                    )
                est_comm = abs(candidate_vol) * comm_per_lot
                actual_total_risk = price_loss + est_comm
                while actual_total_risk > budget + 1e-6:
                    next_vol = round(candidate_vol - safe_step, decimals)
                    if next_vol < vmin - 1e-12:
                        raise _OrderPrecheckRejected(
                            f"Фактический риск {sym} (price_loss={price_loss:.2f} + est_comm={est_comm:.2f} = "
                            f"{actual_total_risk:.2f}) превышает бюджет ({budget:.2f}) даже при минимальном лоте {vmin}"
                        )
                    candidate_vol = next_vol
                    price_loss = self._calc_exact_loss_locked(
                        sym=sym,
                        sym_info=sym_info,
                        direction=direction,
                        entry_price=exec_price,
                        sl_price=sl_price,
                        lot_size=candidate_vol,
                    )
                    if price_loss is None or not math.isfinite(price_loss) or price_loss <= 0.0:
                        raise _OrderPrecheckRejected(
                            f"Повторная проверка убытка для {sym} ({candidate_vol} lot) вернула невалидное значение"
                        )
                    est_comm = abs(candidate_vol) * comm_per_lot
                    actual_total_risk = price_loss + est_comm

        if comm_per_lot > 0.0:
            budget_part = f" <= budget=${budget:.2f}" if (math.isfinite(budget) and budget > 0.0) else ""
            logger.info(
                "[MT5Broker] Pre-send ревалидация %s %s (%s): vol=%.2f | "
                "price_loss=$%.2f + est_comm=$%.2f = $%.2f%s",
                order_kind,
                sym,
                direction,
                candidate_vol,
                price_loss,
                est_comm,
                actual_total_risk,
                budget_part,
            )

        return candidate_vol, actual_total_risk, float(price_loss), float(est_comm)

    def _revalidate_market_attempt_locked(
        self,
        sym: str,
        sym_info: Any,
        order_type: int,
        direction: str,
        sl_price: float,
        tp_price: float,
        max_vol: float,
        risk_budget: float,
        signal_entry_price: Optional[float] = None,
    ) -> Tuple[float, float, float, float, float]:
        """
        Выполняет полную ревалидацию живой котировки, геометрии SL/TP по Bid/Ask,
        фактического денежного риска (order_calc_profit / серверные tick_value) и маржи
        непосредственно перед отправкой рыночного ордера (и на каждом ретрае).
        Возвращает (exec_price, validated_vol, actual_risk_amount, bid, ask).
        При невозможности уложиться в бюджет риска или нарушении геометрии бросает _OrderPrecheckRejected.
        """
        is_long = str(direction).upper() == "LONG"
        tick = self._mt5.symbol_info_tick(sym)
        if tick is None:
            raise _OrderPrecheckRejected(f"Нет живой котировки MT5 для {sym}")

        if hasattr(tick, "time") and tick.time is not None:
            try:
                tick_ts = int(tick.time)
            except (TypeError, ValueError):
                tick_ts = 0
            if tick_ts <= 0:
                raise _OrderPrecheckRejected(f"Несвежая котировка MT5 (time={tick.time}) для {sym}")

        try:
            bid = float(getattr(tick, "bid", 0.0) or 0.0)
            ask = float(getattr(tick, "ask", 0.0) or 0.0)
        except (TypeError, ValueError) as exc:
            raise _OrderPrecheckRejected(f"Некорректная котировка MT5 для {sym}: {exc}") from exc

        if not (math.isfinite(bid) and math.isfinite(ask) and bid > 0.0 and ask > 0.0 and ask >= bid):
            raise _OrderPrecheckRejected(f"Невалидные Bid/Ask MT5 для {sym}: bid={bid}, ask={ask}")

        exec_price = _round_to_tick(ask if is_long else bid, sym_info)

        # 1. Проверка геометрии SL/TP по живым Bid/Ask (MQL5) и stops/freeze level
        try:
            self._validate_stops_geometry(
                sym=sym,
                sym_info=sym_info,
                is_long=is_long,
                exec_price=exec_price,
                sl_price=sl_price,
                tp_price=tp_price,
                bid=bid,
                ask=ask,
                is_pending=False,
            )
        except ValueError as geo_exc:
            raise _OrderPrecheckRejected(str(geo_exc)) from geo_exc

        # 1.5. Обязательный живой pre-trade гейт: live_spread / actual_sl_dist <= config.MAX_SPREAD_TO_SL_RATIO
        live_spread = ask - bid
        actual_sl_dist = abs(exec_price - sl_price)
        max_spread_ratio = float(getattr(config, "MAX_SPREAD_TO_SL_RATIO", 0.15))
        if actual_sl_dist <= 0.0 or not math.isfinite(actual_sl_dist):
            raise _OrderPrecheckRejected(
                f"LIVE_SPREAD_TO_SL_TOO_HIGH: некорректная дистанция до SL для {sym} "
                f"(exec_price={exec_price}, sl_price={sl_price})"
            )
        if max_spread_ratio > 0.0 and (live_spread / actual_sl_dist) > max_spread_ratio + 1e-9:
            raise _OrderPrecheckRejected(
                f"LIVE_SPREAD_TO_SL_TOO_HIGH: живой спред {sym} превышает порог "
                f"(live_spread={live_spread:.6f}, sl_dist={actual_sl_dist:.6f}, "
                f"ratio={live_spread / actual_sl_dist:.4f} > {max_spread_ratio:.2f})"
            )

        # 1.6. Защита от импульсного дрейфа цены входа относительно исходного сигнала
        max_drift_ratio = float(getattr(config, "MAX_ENTRY_DRIFT_SL_RATIO", 0.35))
        if (
            max_drift_ratio > 0.0
            and signal_entry_price is not None
            and not isinstance(signal_entry_price, bool)
        ):
            try:
                sig_entry = float(signal_entry_price)
            except (TypeError, ValueError):
                sig_entry = float("nan")
            if math.isfinite(sig_entry) and sig_entry > 0.0:
                sig_sl_dist = abs(sig_entry - sl_price)
                if math.isfinite(sig_sl_dist) and sig_sl_dist > 0.0:
                    drift = abs(exec_price - sig_entry)
                    drift_ratio = drift / sig_sl_dist
                    if drift_ratio > max_drift_ratio + 1e-9:
                        logger.warning(
                            "[MT5Broker] entry_price_drift_exceeded для %s (%s): "
                            "signal_entry=%.5f, exec_price=%.5f, sl=%.5f, drift=%.5f, "
                            "sl_dist=%.5f, drift/sl=%.4f > %.2f",
                            sym,
                            direction,
                            sig_entry,
                            exec_price,
                            sl_price,
                            drift,
                            sig_sl_dist,
                            drift_ratio,
                            max_drift_ratio,
                        )
                        raise _OrderPrecheckRejected(
                            f"entry_price_drift_exceeded: дрейф цены входа {sym} превышает порог "
                            f"(signal_entry={sig_entry:.5f}, exec_price={exec_price:.5f}, "
                            f"drift={drift:.5f}, sl_dist={sig_sl_dist:.5f}, "
                            f"ratio={drift_ratio:.4f} > {max_drift_ratio:.2f})"
                        )

        # 2. Точный расчёт фактического денежного риска (SL + round-trip комиссия) по новой живой цене открытия
        candidate_vol, actual_loss, _, _ = self._fit_volume_to_risk_budget_locked(
            sym=sym,
            sym_info=sym_info,
            direction=direction,
            exec_price=exec_price,
            sl_price=sl_price,
            max_vol=float(max_vol),
            risk_budget=float(risk_budget),
            order_kind="MARKET",
        )

        # 3. Финальная проверка геометрии и свободной маржи для итогового объёма candidate_vol
        try:
            self._validate_stops_and_margin(
                sym=sym,
                sym_info=sym_info,
                order_type=order_type,
                is_long=is_long,
                exec_price=exec_price,
                sl_price=sl_price,
                tp_price=tp_price,
                vol=candidate_vol,
                bid=bid,
                ask=ask,
                is_pending=False,
            )
        except ValueError as val_exc:
            raise _OrderPrecheckRejected(str(val_exc)) from val_exc

        return exec_price, candidate_vol, round(actual_loss, 2), bid, ask

    def _send_with_retries(
        self,
        request: Dict[str, Any],
        sym_info: Any,
        is_pending: bool = False,
        refresh_price_fn: Optional[Any] = None,
        refresh_request_fn: Optional[Any] = None,
    ) -> Any:
        """
        Отправляет order_send с fallback по filling_mode (10030) и ретраями ТОЛЬКО
        гарантированно неисполненных транзиентных ошибок (_TRANSIENT_RETCODES).
        На каждой повторной попытке обновляет котировку и ревалидирует параметры через refresh_request_fn.
        Неопределённые ответы (10012 TIMEOUT, 10031 CONNECTION, None) НИКОГДА не повторяются вслепую!
        """
        invalid_fill = getattr(self._mt5, "TRADE_RETCODE_INVALID_FILL", 10030)
        done_codes = [
            self._mt5.TRADE_RETCODE_DONE,
            getattr(self._mt5, "TRADE_RETCODE_DONE_PARTIAL", 10010),
        ]
        if is_pending:
            done_codes.append(getattr(self._mt5, "TRADE_RETCODE_PLACED", 10008))
        done_codes_tuple = tuple(done_codes)
        filling_modes = self._candidate_filling_modes(sym_info, is_pending=is_pending)

        last_res = None
        for attempt in range(self.max_order_retries):
            attempt_req = dict(request)
            if attempt > 0:
                if refresh_request_fn is not None:
                    attempt_req = refresh_request_fn(attempt_req)
                elif refresh_price_fn is not None:
                    fresh_px = refresh_price_fn()
                    if fresh_px is not None:
                        attempt_req["price"] = fresh_px

            for fmode in filling_modes:
                req = dict(attempt_req)
                req["type_filling"] = fmode

                self._assert_account_identity()
                res = self._mt5.order_send(req)
                last_res = res
                if res is not None and res.retcode in done_codes_tuple:
                    return res
                if res is not None and res.retcode == invalid_fill:
                    continue
                break

            code = getattr(last_res, "retcode", None)
            if code in _AMBIGUOUS_RETCODES or last_res is None:
                break
            if code in _TRANSIENT_RETCODES and attempt + 1 < self.max_order_retries:
                time.sleep(0.4 * (attempt + 1))
                continue
            break

        return last_res

    @staticmethod
    def _make_intent_id_and_comment(order_kind: str) -> Tuple[str, str]:
        """Генерирует уникальный intent_id и короткий тег comment (<= 31 символ) для MT5."""
        intent_id = uuid.uuid4().hex[:12]
        prefix = "KAI_" if str(order_kind).upper() == "MARKET" else "KAIL_"
        return intent_id, f"{prefix}{intent_id}"[:31]

    def get_active_order_intents(self, symbol: Optional[str] = None) -> List[Dict[str, Any]]:
        """Возвращает незакрытые order_intents (SUBMITTED / UNKNOWN)."""
        return self.db.get_active_order_intents(symbol=symbol)

    @staticmethod
    def _extract_position_identifier(lp: Any) -> int:
        """Извлекает стабильный POSITION_IDENTIFIER позиции MT5 с фолбэком на ticket."""
        ident = int(getattr(lp, "identifier", 0) or 0)
        if ident > 0:
            return ident
        return int(getattr(lp, "ticket", 0) or 0)

    def _estimate_risk_amount_usd(
        self,
        broker_symbol: str,
        entry_price: float,
        stop_loss: float,
        volume: float,
    ) -> float:
        """Оценивает денежный риск в валюте счёта через order_calc_profit / серверные спецификации; 0.0 если оценить нельзя."""
        if entry_price <= 0.0 or stop_loss <= 0.0 or volume <= 0.0:
            return 0.0
        if not (math.isfinite(entry_price) and math.isfinite(stop_loss) and math.isfinite(volume)):
            return 0.0
        if abs(float(entry_price) - float(stop_loss)) <= 1e-12:
            return 0.0
        sym_info = self._mt5.symbol_info(broker_symbol)
        if sym_info is None:
            return 0.0
        direction = "LONG" if float(stop_loss) < float(entry_price) else "SHORT"
        loss = self._calc_exact_loss_locked(
            sym=broker_symbol,
            sym_info=sym_info,
            direction=direction,
            entry_price=float(entry_price),
            sl_price=float(stop_loss),
            lot_size=float(volume),
        )
        if loss is not None and math.isfinite(loss) and loss > 0.0:
            est_comm = abs(float(volume)) * self._get_commission_per_lot_usd(broker_symbol)
            return round(loss + est_comm, 2)
        return 0.0

    def _get_server_offset_sec_safe(self) -> int:
        """Безопасно возвращает смещение сервера MT5 относительно UTC в секундах (best-effort)."""
        try:
            return int(self._get_server_offset_sec())
        except Exception:
            return int(round(float(getattr(self, "_server_utc_offset_hours", 0.0) or 0.0) * 3600))

    def _history_deals_get_range(
        self,
        date_from_utc: Union[datetime, str],
        date_to_utc: Union[datetime, str],
    ) -> Any:
        """
        Безопасный запрос `history_deals_get(date_from, date_to)` с выравниванием окна
        под серверное время брокера MT5 (`UTC + server_offset_sec`, без сдвига на 2ч).

        Сначала использует серверные Unix-timestamp (`int`), что исключает зависимость от
        `datetime` в RPyC-namespace `mt5linux==0.1.9` и от локальной TZ ОС.
        При `TypeError` (если обёртка/мок требует `datetime`) делает фолбэк на серверные naive `datetime`.
        """
        utc_from = _to_utc_dt(date_from_utc)
        utc_to = _to_utc_dt(date_to_utc)
        offset_sec = self._get_server_offset_sec_safe()
        ts_from = int(utc_from.timestamp()) + offset_sec
        ts_to = int(utc_to.timestamp()) + offset_sec
        try:
            return self._mt5.history_deals_get(ts_from, ts_to)
        except TypeError:
            dt_from = (utc_from + timedelta(seconds=offset_sec)).replace(tzinfo=None)
            dt_to = (utc_to + timedelta(seconds=offset_sec)).replace(tzinfo=None)
            try:
                return self._mt5.history_deals_get(dt_from, dt_to)
            except TypeError:
                return None

    def _get_deals_for_order(
        self,
        order_ticket: int,
        deal_ticket: int = 0,
        now: Optional[datetime] = None,
    ) -> List[Any]:
        """
        Получает сделки по ордеру строго через документированный контракт MT5:
        1) history_deals_get(ticket=order_ticket) с фильтрацией в Python по deal.order / deal.ticket.
        2) Фолбэк: history_deals_get(date_from, date_to) с фильтрацией в Python.
        НЕ использует недокументированный аргумент `order=` и НЕ передаёт `deal_ticket` в `ticket=`.
        """
        order_id = int(order_ticket or 0)
        deal_id = int(deal_ticket or 0)
        if order_id <= 0 and deal_id <= 0:
            return []

        def _filter_deals(raw_deals: Any, allow_untyped_stub: bool = False) -> List[Any]:
            if not raw_deals:
                return []
            exact_deal: List[Any] = []
            by_order: List[Any] = []
            for d in raw_deals:
                d_ticket = int(getattr(d, "ticket", 0) or 0)
                d_order = int(getattr(d, "order", 0) or 0)
                if deal_id > 0 and d_ticket == deal_id:
                    exact_deal.append(d)
                elif order_id > 0 and d_order == order_id:
                    by_order.append(d)
                elif allow_untyped_stub and d_order == 0 and d_ticket == 0:
                    by_order.append(d)
            return exact_deal + by_order

        if order_id > 0:
            raw = self._mt5.history_deals_get(ticket=order_id)
            matched = _filter_deals(raw, allow_untyped_stub=True)
            if matched:
                return matched

        ref_now = _to_utc_dt(now)
        raw_range = self._history_deals_get_range(
            ref_now - timedelta(days=7),
            ref_now + timedelta(days=1),
        )
        return _filter_deals(raw_range, allow_untyped_stub=False)

    def _get_deals_for_position(
        self,
        pos_identifier: int,
        fallback_ticket: int = 0,
        now: Optional[datetime] = None,
    ) -> List[Any]:
        """
        Получает сделки по позиции через документированный контракт MT5:
        1) history_deals_get(position=pos_identifier) (с фолбэком на fallback_ticket для старых записей).
        2) Фолбэк: history_deals_get(date_from, date_to) с фильтрацией по deal.position_id.
        """
        ident = int(pos_identifier or 0)
        fb_ticket = int(fallback_ticket or 0)
        target_ids = {i for i in (ident, fb_ticket) if i > 0}
        if not target_ids:
            return []

        def _filter_pos_deals(raw_deals: Any, allow_untyped_stub: bool = False) -> List[Any]:
            if not raw_deals:
                return []
            res: List[Any] = []
            for d in raw_deals:
                p_id = int(getattr(d, "position_id", 0) or 0)
                if p_id in target_ids or (allow_untyped_stub and p_id == 0):
                    res.append(d)
            return res

        if ident > 0:
            raw = self._mt5.history_deals_get(position=ident)
            matched = _filter_pos_deals(raw, allow_untyped_stub=True)
            if matched:
                return matched

        if fb_ticket > 0 and fb_ticket != ident:
            raw = self._mt5.history_deals_get(position=fb_ticket)
            matched = _filter_pos_deals(raw, allow_untyped_stub=True)
            if matched:
                return matched

        ref_now = _to_utc_dt(now)
        raw_range = self._history_deals_get_range(
            ref_now - timedelta(days=30),
            ref_now + timedelta(days=1),
        )
        return _filter_pos_deals(raw_range, allow_untyped_stub=False)

    def _resolve_position_identity_from_result(
        self,
        result: Any,
        broker_symbol: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Tuple[int, int]:
        """
        Извлекает пару (mt5_ticket, mt5_position_identifier) из результата исполнения MT5
        (работает для Hedging и Netting, когда order, deal, ticket и identifier различаются).
        """
        order_ticket = int(getattr(result, "order", 0) or 0)
        deal_ticket = int(getattr(result, "deal", 0) or 0)

        pos_identifier = 0
        try:
            deals = self._get_deals_for_order(order_ticket, deal_ticket=deal_ticket, now=now)
        except Exception as exc:
            logger.warning(
                "[MT5Broker] Ошибка post-fill чтения сделок _get_deals_for_order(order=%s, deal=%s): %s. "
                "Продолжаем определение позиции через positions_get/result.",
                order_ticket,
                deal_ticket,
                exc,
            )
            deals = []
        if deals:
            pos_identifier = int(getattr(deals[0], "position_id", 0) or 0)

        live_raw = None
        try:
            if broker_symbol:
                live_raw = self._mt5.positions_get(symbol=broker_symbol)
            if not live_raw:
                live_raw = self._mt5.positions_get()
        except Exception as exc:
            logger.warning(
                "[MT5Broker] Ошибка post-fill positions_get(symbol=%s) для order=%s: %s. "
                "Используем тикет из result.",
                broker_symbol,
                order_ticket,
                exc,
            )
            live_raw = None

        if live_raw:
            candidates = [
                lp for lp in live_raw
                if (not hasattr(lp, "magic")) or int(getattr(lp, "magic", 0) or 0) == self.magic_number
            ]
            matched_lp = None
            if pos_identifier > 0:
                for lp in candidates:
                    if self._extract_position_identifier(lp) == pos_identifier or int(getattr(lp, "ticket", 0) or 0) == pos_identifier:
                        matched_lp = lp
                        break
            if matched_lp is None and order_ticket > 0:
                for lp in candidates:
                    if self._extract_position_identifier(lp) == order_ticket or int(getattr(lp, "ticket", 0) or 0) == order_ticket:
                        matched_lp = lp
                        break
            if matched_lp is not None:
                live_ticket = int(getattr(matched_lp, "ticket", 0) or 0)
                lp_ident = int(getattr(matched_lp, "identifier", 0) or 0)
                resolved_ident = lp_ident if lp_ident > 0 else (pos_identifier if pos_identifier > 0 else live_ticket)
                return (live_ticket, resolved_ident)

        fallback_id = pos_identifier if pos_identifier > 0 else (order_ticket if order_ticket > 0 else deal_ticket)
        return (fallback_id, fallback_id)

    def _resolve_position_ticket_from_deal(self, result: Any) -> int:
        """Корректно извлекает position ticket/identifier из результата сделки MT5."""
        mt5_ticket, _ = self._resolve_position_identity_from_result(result)
        return mt5_ticket

    def _find_live_position_for_db_pos(
        self,
        pos: Dict[str, Any],
        sym: str,
    ) -> Tuple[Optional[Any], int, int]:
        """
        Ищет живую позицию на сервере MT5 для записи БД (вызывать внутри MT5_IPC_LOCK).
        Приоритет:
        1) По mt5_position_identifier (устойчиво к смене тикета на сервере).
        2) По mt5_ticket (обратная совместимость со старыми записями SQLite).
        3) Если оба отсутствуют (<=0) — пытается однозначно найти на сервере по symbol + magic + direction;
           если не найдена или найдено >1 — бросает RuntimeError (запрет молчаливого закрытия в БД!).
        Возвращает (live_pos_or_None, resolved_ticket, resolved_identifier).
        """
        meta = dict(pos.get("meta") or {})
        mt5_ticket = int(meta.get("mt5_ticket") or 0)
        mt5_ident = int(meta.get("mt5_position_identifier") or 0)

        matched_lp = None

        if mt5_ticket > 0:
            by_ticket = self._mt5.positions_get(ticket=mt5_ticket)
            if by_ticket is None:
                raise RuntimeError(
                    f"Сбой IPC MT5 при проверке позиции #{mt5_ticket}: {self._mt5.last_error()} "
                    "(позиция НЕ изменена в БД!)"
                )
            if len(by_ticket) > 0:
                cand = by_ticket[0]
                cand_ident = self._extract_position_identifier(cand)
                if mt5_ident <= 0 or cand_ident == mt5_ident:
                    matched_lp = cand

        if matched_lp is None:
            all_live = self._mt5.positions_get(symbol=sym)
            if all_live is None:
                raise RuntimeError(
                    f"Сбой IPC MT5 при поиске позиции #{pos['id']} ({sym}): {self._mt5.last_error()} "
                    "(позиция НЕ изменена в БД!)"
                )
            our_live = [
                lp for lp in all_live
                if (not hasattr(lp, "magic")) or int(getattr(lp, "magic", 0) or 0) == self.magic_number
            ]

            if mt5_ident > 0:
                for lp in our_live:
                    if self._extract_position_identifier(lp) == mt5_ident:
                        matched_lp = lp
                        break

            if matched_lp is None and mt5_ticket > 0:
                for lp in our_live:
                    if self._extract_position_identifier(lp) == mt5_ticket or int(getattr(lp, "ticket", 0) or 0) == mt5_ticket:
                        matched_lp = lp
                        break

            if matched_lp is None and mt5_ticket <= 0 and mt5_ident <= 0:
                is_long = str(pos.get("direction", "")).upper() == "LONG"
                expected_type = self._mt5.POSITION_TYPE_BUY if is_long else self._mt5.POSITION_TYPE_SELL
                pos_norm = strip_broker_suffix(str(pos.get("ticker") or sym))

                # Исключаем тикеты/идентификаторы, уже привязанные к другим открытым позициям БД
                bound_tickets = set()
                bound_idents = set()
                for other in self.db.get_open_positions():
                    if int(other["id"]) == int(pos["id"]):
                        continue
                    om = other.get("meta") or {}
                    ot = int(om.get("mt5_ticket") or 0)
                    oi = int(om.get("mt5_position_identifier") or 0)
                    if ot > 0:
                        bound_tickets.add(ot)
                    if oi > 0:
                        bound_idents.add(oi)

                sym_matches = []
                for lp in our_live:
                    lp_t = int(getattr(lp, "ticket", 0) or 0)
                    lp_i = self._extract_position_identifier(lp)
                    if lp_t in bound_tickets or lp_i in bound_idents:
                        continue
                    lp_sym = str(getattr(lp, "symbol", "") or "")
                    if lp_sym != sym and strip_broker_suffix(lp_sym) != pos_norm:
                        continue
                    if int(getattr(lp, "type", -1)) != expected_type:
                        continue
                    sym_matches.append(lp)

                if len(sym_matches) == 1:
                    matched_lp = sym_matches[0]
                elif len(sym_matches) > 1:
                    raise RuntimeError(
                        f"Невозможно закрыть позицию #{pos['id']} ({sym}): отсутствует mt5_ticket/identifier, "
                        f"а на сервере найдено {len(sym_matches)} однонаправленных позиций (неоднозначность)."
                    )
                else:
                    raise RuntimeError(
                        f"Невозможно закрыть позицию #{pos['id']} ({sym}): отсутствует валидный mt5_ticket/identifier "
                        "и позиция не найдена на сервере MT5 (молчаливое закрытие в БД запрещено!)."
                    )

        if matched_lp is not None:
            live_ticket = int(getattr(matched_lp, "ticket", 0) or 0)
            live_ident = self._extract_position_identifier(matched_lp)
            if live_ticket != mt5_ticket or live_ident != mt5_ident:
                meta["mt5_ticket"] = live_ticket
                meta["mt5_position_identifier"] = live_ident
                self.db.update_position_meta(pos["id"], meta=meta)
            return (matched_lp, live_ticket, live_ident)

        resolved_ident = mt5_ident if mt5_ident > 0 else mt5_ticket
        return (None, mt5_ticket, resolved_ident)

    def _find_live_position_after_close(
        self,
        sym: str,
        close_ticket: int,
        resolved_ident: int,
    ) -> Tuple[Optional[Any], bool]:
        """
        Проверяет, осталась ли позиция на сервере MT5 после запроса закрытия (внутри MT5_IPC_LOCK).
        Возвращает (live_pos_or_None, lookup_ok).
        """
        by_ticket = self._mt5.positions_get(ticket=close_ticket)
        if by_ticket is not None and len(by_ticket) > 0:
            cand = by_ticket[0]
            cand_ident = self._extract_position_identifier(cand)
            if resolved_ident <= 0 or cand_ident == resolved_ident:
                return (cand, True)

        by_sym = self._mt5.positions_get(symbol=sym)
        if by_sym is None:
            return (None, by_ticket is not None)

        for lp in by_sym:
            if hasattr(lp, "magic") and int(getattr(lp, "magic", 0) or 0) != self.magic_number:
                continue
            lp_ticket = int(getattr(lp, "ticket", 0) or 0)
            lp_ident = self._extract_position_identifier(lp)
            if resolved_ident > 0 and lp_ident == resolved_ident:
                return (lp, True)
            if close_ticket > 0 and (lp_ticket == close_ticket or lp_ident == close_ticket):
                return (lp, True)
        return (None, True)

    def _get_server_offset_sec(self) -> int:
        self._server_utc_offset_hours = self._data_helper.detect_mt5_server_utc_offset_hours(self._mt5)
        return int(round(float(self._server_utc_offset_hours or 0.0) * 3600))

    def get_cached_account_info(self) -> Optional[Dict[str, Any]]:
        """Возвращает последний закешированный снимок счёта без дополнительных RPyC-вызовов."""
        cached = getattr(self, "_cached_account_info", None)
        return dict(cached) if isinstance(cached, dict) else None

    def get_cached_live_positions(self) -> Dict[int, Dict[str, Any]]:
        """Возвращает последний закешированный снимок живых позиций MT5 (ticket/ident -> dict) без RPyC."""
        cached = getattr(self, "_cached_live_positions", None)
        return {k: dict(v) for k, v in cached.items()} if isinstance(cached, dict) else {}

    def refresh_live_telemetry_cache(self) -> bool:
        """
        Лёгкий read-only опрос MT5 (account_info + positions_get) для обновления
        in-memory кеша телеметрии (.live_state.json) без записи в SQLite, без сброса моста
        и без вмешательства в торговую логику.
        """
        if not self._connected or getattr(self, "_mt5", None) is None:
            return False
        if not self._ipc_lock.acquire(blocking=False):
            return False
        try:
            mt5 = getattr(self, "_mt5", None)
            if not self._connected or mt5 is None:
                return False

            new_acc_cache: Optional[Dict[str, Any]] = None
            new_pos_cache: Optional[Dict[int, Dict[str, Any]]] = None

            acc = mt5.account_info()
            if acc is not None:
                acc_login = int(getattr(acc, "login", 0) or 0)
                bound_ok = (self._bound_account is None) or (acc_login == self._bound_account[0])
                if bound_ok:
                    balance = self._safe_float_attr(acc, "balance", None)
                    equity = self._safe_float_attr(acc, "equity", None)
                    if balance is not None and equity is not None:
                        margin_free = self._safe_float_attr(acc, "margin_free", None)
                        prev_acc = self._cached_account_info if isinstance(self._cached_account_info, dict) else {}
                        new_acc_cache = {
                            "balance": balance,
                            "equity": equity,
                            "floating_pnl": round(equity - balance, 2),
                            "margin_free": round(margin_free, 2) if margin_free is not None else prev_acc.get("margin_free"),
                            "currency": getattr(acc, "currency", None) or prev_acc.get("currency"),
                            "login": acc_login or prev_acc.get("login"),
                            "server": getattr(acc, "server", None) or prev_acc.get("server") or self.server,
                        }
                else:
                    logger.warning(
                        "[MT5Broker] refresh_live_telemetry_cache пропущен: login=%s не совпадает с привязанным %s",
                        acc_login,
                        self._bound_account,
                    )
            else:
                logger.debug("[MT5Broker] refresh_live_telemetry_cache: account_info() вернул None (кеш сохранён).")

            live_raw = mt5.positions_get()
            if live_raw is not None:
                pos_cache: Dict[int, Dict[str, Any]] = {}
                for lp in live_raw:
                    if hasattr(lp, "magic") and int(getattr(lp, "magic", 0) or 0) != self.magic_number:
                        continue
                    lp_ticket = int(getattr(lp, "ticket", 0) or 0)
                    lp_ident = self._extract_position_identifier(lp)
                    cache_entry = self._build_live_position_cache_entry(lp)
                    if lp_ticket > 0:
                        pos_cache[lp_ticket] = cache_entry
                    if lp_ident > 0:
                        pos_cache[lp_ident] = cache_entry
                new_pos_cache = pos_cache
            else:
                logger.debug("[MT5Broker] refresh_live_telemetry_cache: positions_get() вернул None (кеш сохранён).")

            # Коммитим оба кеша только после успешного завершения обоих RPyC-вызовов
            # (при ошибке на втором вызове предыдущее консистентное состояние не портится).
            updated = False
            if new_acc_cache is not None:
                self._cached_account_info = new_acc_cache
                updated = True
            if new_pos_cache is not None:
                self._cached_live_positions = new_pos_cache
                updated = True
            return updated
        except Exception as exc:
            logger.warning("[MT5Broker] Транзиентная ошибка RPyC в refresh_live_telemetry_cache: %s", exc)
            return False
        finally:
            self._ipc_lock.release()

    @staticmethod
    def _safe_float_attr(obj: Any, attr: str, default: Optional[float] = None) -> Optional[float]:
        raw = getattr(obj, attr, None)
        if raw is None or isinstance(raw, bool):
            return default
        if type(raw).__module__.startswith("unittest.mock"):
            return default
        try:
            val = float(raw)
            return val if math.isfinite(val) else default
        except (TypeError, ValueError):
            return default

    def _build_live_position_cache_entry(self, lp: Any) -> Dict[str, Any]:
        lp_ticket = int(getattr(lp, "ticket", 0) or 0)
        lp_ident = self._extract_position_identifier(lp)
        upnl = self._compute_live_position_unrealized_pnl(lp)
        cur_px = self._safe_float_attr(lp, "price_current", None)
        swap = self._safe_float_attr(lp, "swap", 0.0) or 0.0
        commission = self._safe_float_attr(lp, "commission", 0.0) or 0.0
        broker_sym = str(getattr(lp, "symbol", "") or "")
        return {
            "ticket": lp_ticket,
            "identifier": lp_ident,
            "broker_symbol": broker_sym,
            "current_price": cur_px,
            "floating_pnl_usd": round(upnl, 2) if upnl is not None else None,
            "swap": round(swap, 2),
            "commission": round(commission, 2),
        }

    def get_account_info(self) -> Dict[str, Any]:
        self._ensure_connected()
        with self._ipc_lock:
            acc = self._assert_account_identity()
        state = self.db.get_account_state()
        if acc is not None:
            balance = float(acc.balance)
            equity = float(acc.equity)
            floating_pnl = round(equity - balance, 2)
            margin_free = self._safe_float_attr(acc, "margin_free", None)
            self.db.update_account_state(balance=balance)
            state["balance"] = balance
            state["equity"] = equity
            state["floating_pnl"] = floating_pnl
            state["margin_free"] = round(margin_free, 2) if margin_free is not None else None
            state["currency"] = getattr(acc, "currency", None)
            state["login"] = getattr(acc, "login", None)
            state["server"] = getattr(acc, "server", None)
            state["is_demo"] = (acc.trade_mode == self._mt5.ACCOUNT_TRADE_MODE_DEMO)
            self._cached_account_info = {
                "balance": balance,
                "equity": equity,
                "floating_pnl": floating_pnl,
                "margin_free": state["margin_free"],
                "currency": state["currency"],
                "login": state["login"],
                "server": state["server"],
            }
        else:
            state["equity"] = None
            state["floating_pnl"] = None
            state["margin_free"] = None
        return state

    def get_quotes(self, tickers: List[str]) -> Dict[str, Dict[str, Any]]:
        """
        Возвращает чистые текущие котировки (bid/ask/mid) без подмешивания до-входовых
        экстремумов M1-бара (исключает фантомные срабатывания SL/TP/Limit).
        """
        self._ensure_connected()
        quotes: Dict[str, Dict[str, Any]] = {}
        offset_sec = self._get_server_offset_sec()
        for ticker in tickers:
            sym = self.resolve_symbol(ticker)
            if not sym:
                logger.warning(f"[MT5Broker] Символ {ticker} не найден у брокера MT5.")
                continue
            with self._ipc_lock:
                tick = self._mt5.symbol_info_tick(sym)
            if tick is None or tick.bid <= 0 or tick.ask <= 0:
                continue
            bid = float(tick.bid)
            ask = float(tick.ask)
            mid = (bid + ask) / 2.0
            tick_utc_iso = datetime.fromtimestamp(int(tick.time) - offset_sec, tz=timezone.utc).isoformat()
            spread_pips = round((ask - bid) / _pip_size(ticker), 2)
            quotes[ticker] = {
                "broker_symbol": sym,
                "bid": bid,
                "ask": ask,
                "mid": mid,
                "high": ask,
                "low": bid,
                "spread_pips": spread_pips,
                "bar_timestamp_utc": tick_utc_iso,
            }
        return quotes

    def collect_live_spreads_pips(
        self,
        symbols: List[str],
        *,
        lock_timeout_sec: float = 2.0,
        max_total_sec: float = 10.0,
    ) -> Dict[str, float]:
        """
        Лёгкий read-only сбор живых спредов брокера в пипсах (в масштабе DataProvider.get_pip_size)
        для переданного списка канонических символов (например, pairs_1h.keys()).

        Гарантии безопасности:
        - Не создаёт новых потоков к RPyC-мосту; использует короткое ограниченное ожидание `_ipc_lock`.
        - Исключает аномальные тики (отсутствующий тик, bid/ask <= 0, ask <= bid, NaN/Inf) —
          для таких символов Analyzer откатывается на статический SPREAD_PIPS.
        - Транзиентные ошибки по символу или RPyC логируются и никогда не роняют AI-скан.
        """
        spreads: Dict[str, float] = {}
        if not symbols or not self._connected or getattr(self, "_mt5", None) is None:
            return spreads

        deadline = time.monotonic() + max(0.5, float(max_total_sec))
        lock_wait = max(0.05, float(lock_timeout_sec))

        for ticker in symbols:
            if time.monotonic() > deadline:
                logger.warning(
                    "[MT5Broker] collect_live_spreads_pips: превышен лимит времени (%.1fs), собрано %d/%d.",
                    max_total_sec,
                    len(spreads),
                    len(symbols),
                )
                break
            if not self._connected or getattr(self, "_mt5", None) is None:
                break

            base = _normalize_ticker_base(ticker)
            if not base:
                continue

            if not self._ipc_lock.acquire(timeout=lock_wait):
                logger.debug(
                    "[MT5Broker] collect_live_spreads_pips: _ipc_lock занят >%.2fs, пропуск оставшихся символов (%d/%d).",
                    lock_wait,
                    len(spreads),
                    len(symbols),
                )
                break
            try:
                mt5 = getattr(self, "_mt5", None)
                if not self._connected or mt5 is None:
                    break

                sym = self._symbol_map.get(base)
                if not sym:
                    sym = self.resolve_symbol(ticker)
                if not sym:
                    logger.debug("[MT5Broker] collect_live_spreads_pips: символ %s не найден у брокера.", ticker)
                    continue

                tick = mt5.symbol_info_tick(sym)
                if tick is None:
                    continue

                bid = self._safe_float_attr(tick, "bid", None)
                ask = self._safe_float_attr(tick, "ask", None)
                if bid is None or ask is None or bid <= 0.0 or ask <= 0.0 or ask <= bid:
                    continue

                pip_sz = _pip_size(ticker)
                if not math.isfinite(pip_sz) or pip_sz <= 0.0:
                    continue

                spread_pips = (ask - bid) / pip_sz
                if not math.isfinite(spread_pips) or spread_pips <= 0.0:
                    continue

                spreads[str(ticker)] = round(float(spread_pips), 4)
            except Exception as exc:
                if DataProvider._is_mt5_transport_error(exc):
                    logger.warning(
                        "[MT5Broker] Транзиентная ошибка RPyC в collect_live_spreads_pips на %s: %s (собрано %d/%d).",
                        ticker,
                        exc,
                        len(spreads),
                        len(symbols),
                    )
                    break
                logger.debug(
                    "[MT5Broker] Пропуск живого спреда для %s из-за ошибки: %s",
                    ticker,
                    exc,
                )
            finally:
                self._ipc_lock.release()

        return spreads

    def reconcile_state(self, now_utc: Optional[Union[datetime, str]] = None) -> List[Dict[str, Any]]:
        """
        Полная синхронизация MT5 -> SQLite по magic_number:
        1. Серверно исполненные PENDING лимитки -> перевод в FILLED + OPEN позицию (без дублей!).
        2. Серверно истёкшие/отменённые PENDING лимитки -> EXPIRED/CANCELLED.
        3. Серверно закрытые OPEN позиции (SL/TP/ручное закрытие) -> CLOSED с реальным PnL/комиссией/свопом.
        4. Сиротские живые позиции с нашим magic_number в MT5 -> восстановление в SQLite.

        Обновляет self.last_reconcile_ok / self.last_reconcile_error, чтобы TradeManager
        блокировал новые входы при сбое IPC/сверки.
        """
        try:
            return self._reconcile_state_inner(now_utc=now_utc)
        except Exception as exc:
            self.last_reconcile_ok = False
            self.last_reconcile_error = str(exc)
            raise

    def _reconcile_state_inner(self, now_utc: Optional[Union[datetime, str]] = None) -> List[Dict[str, Any]]:
        self._ensure_connected()
        now = _to_utc_dt(now_utc)
        events: List[Dict[str, Any]] = []

        with self._ipc_lock:
            self._assert_account_identity()
            live_positions_raw = self._mt5.positions_get()
            live_orders_raw = self._mt5.orders_get()
            if live_positions_raw is None or live_orders_raw is None:
                err_info = self._mt5.last_error()
                self.last_reconcile_ok = False
                self.last_reconcile_error = f"Сбой IPC MT5 при сверке состояния ({err_info})"
                logger.warning(f"[MT5Broker] reconcile_state пропущен: сбой IPC ({err_info}).")
                return events

            live_our_positions = [
                p for p in live_positions_raw
                if int(getattr(p, "magic", 0)) == self.magic_number
            ]
            live_pos_by_ticket = {
                int(p.ticket): p
                for p in live_our_positions
            }
            live_pos_by_identifier = {
                self._extract_position_identifier(p): p
                for p in live_our_positions
                if self._extract_position_identifier(p) > 0
            }
            # Обновляем кеш плавающего PnL живых позиций для RiskManager (S2 / T13) и live_state
            self._cached_unrealized_pnl_by_ticket.clear()
            self._cached_unrealized_pnl_by_ident.clear()
            if not hasattr(self, "_cached_live_positions") or not isinstance(self._cached_live_positions, dict):
                self._cached_live_positions = {}
            self._cached_live_positions.clear()
            for lp in live_our_positions:
                lp_t = int(getattr(lp, "ticket", 0) or 0)
                lp_i = self._extract_position_identifier(lp)
                cache_entry = self._build_live_position_cache_entry(lp)
                if lp_t > 0:
                    self._cached_live_positions[lp_t] = cache_entry
                if lp_i > 0:
                    self._cached_live_positions[lp_i] = cache_entry
                upnl_lp = self._compute_live_position_unrealized_pnl(lp)
                if upnl_lp is None:
                    continue
                if lp_t > 0:
                    self._cached_unrealized_pnl_by_ticket[lp_t] = upnl_lp
                if lp_i > 0:
                    self._cached_unrealized_pnl_by_ident[lp_i] = upnl_lp
            live_ord_by_ticket = {
                int(o.ticket): o
                for o in live_orders_raw
                if int(getattr(o, "magic", 0)) == self.magic_number
            }

            # 1. Синхронизация PENDING ордеров БД
            db_pending = self.db.get_pending_orders()
            known_mt5_order_tickets = set()
            for order in db_pending:
                meta = dict(order.get("meta") or {})
                ord_ticket = int(meta.get("mt5_order_ticket") or 0)
                if ord_ticket > 0 and ord_ticket in live_ord_by_ticket:
                    known_mt5_order_tickets.add(ord_ticket)
                    continue
                if ord_ticket <= 0:
                    continue

                # Ордера больше нет в активных MT5 — проверяем, исполнился ли он в позицию или сделку
                matched_pos = live_pos_by_identifier.get(ord_ticket) or live_pos_by_ticket.get(ord_ticket)
                deals = self._get_deals_for_order(ord_ticket, now=now)
                deal_pos_ident = int(getattr(deals[0], "position_id", 0) or 0) if deals else 0
                if matched_pos is None and deal_pos_ident > 0:
                    matched_pos = live_pos_by_identifier.get(deal_pos_ident) or live_pos_by_ticket.get(deal_pos_ident)

                if matched_pos is not None:
                    fill_px = float(matched_pos.price_open)
                    actual_vol = float(matched_pos.volume)
                    live_ticket = int(matched_pos.ticket)
                    lp_ident = int(getattr(matched_pos, "identifier", 0) or 0)
                    pos_ident = lp_ident if lp_ident > 0 else (deal_pos_ident if deal_pos_ident > 0 else live_ticket)
                    broker_sym = str(meta.get("broker_symbol") or getattr(matched_pos, "symbol", "") or "")
                    pip = _pip_size(order["ticker"])
                    expected_lim_px = float(order["entry_price"])
                    sl_for_risk = float(matched_pos.sl) if float(matched_pos.sl) > 0 else float(order["stop_loss"])
                    planned_risk_usd = round(float(meta.get("planned_risk_usd") or order["risk_amount"] or 0.0), 2)
                    actual_risk_usd = planned_risk_usd
                    if broker_sym and sl_for_risk > 0.0 and actual_vol > 0.0:
                        est_actual = self._estimate_risk_amount_usd(broker_sym, fill_px, sl_for_risk, actual_vol)
                        if est_actual > 0.0:
                            actual_risk_usd = round(est_actual, 2)
                    actual_spread_pips = float(order.get("spread_pips") or 0.0)
                    if broker_sym:
                        try:
                            tick_now = self._mt5.symbol_info_tick(broker_sym)
                            if tick_now is not None and float(tick_now.ask) >= float(tick_now.bid) > 0.0:
                                actual_spread_pips = round((float(tick_now.ask) - float(tick_now.bid)) / pip, 4)
                        except Exception:
                            pass
                    slippage_pips = _compute_slippage_pips(order["direction"], expected_lim_px, fill_px, pip)
                    actual_risk_pips = (
                        max(round(abs(fill_px - sl_for_risk) / pip, 2), 0.1)
                        if sl_for_risk > 0.0
                        else float(order["risk_pips"])
                    )
                    meta["mt5_ticket"] = live_ticket
                    meta["mt5_position_identifier"] = pos_ident
                    meta["planned_risk_usd"] = planned_risk_usd
                    meta["actual_risk_usd"] = actual_risk_usd
                    meta["actual_spread_pips"] = actual_spread_pips
                    meta["slippage_pips"] = slippage_pips
                    meta["expected_entry_price"] = expected_lim_px
                    with self.db.transaction():
                        self.db.update_order_status(order["id"], status="FILLED", filled_at_utc=now)
                        pos_id = self.db.create_position(
                            order_id=order["id"],
                            ticker=order["ticker"],
                            symbol=order["symbol"],
                            direction=order["direction"],
                            entry_price=fill_px,
                            initial_sl=float(order["stop_loss"]),
                            current_sl=sl_for_risk,
                            take_profit=float(matched_pos.tp) if float(matched_pos.tp) > 0 else float(order["take_profit"]),
                            lot_size=actual_vol,
                            risk_amount=actual_risk_usd,
                            risk_pips=actual_risk_pips,
                            spread_pips=actual_spread_pips,
                            opened_at_utc=now,
                            meta=meta,
                        )
                        self.db.log_event(
                            event_type="ORDER_FILLED",
                            ticker=order["ticker"],
                            message=(
                                f"[MT5 SYNC] Сервер исполнил лимитку {order['direction']} {order['symbol']} "
                                f"(#{order['id']} -> pos_id={pos_id}) @ {fill_px}"
                            ),
                            payload={
                                "order_id": order["id"],
                                "position_id": pos_id,
                                "order_type": "LIMIT",
                                "direction": order["direction"],
                                "expected_entry_price": expected_lim_px,
                                "entry_price": fill_px,
                                "lot_size": actual_vol,
                                "planned_risk_usd": planned_risk_usd,
                                "actual_risk_usd": actual_risk_usd,
                                "actual_spread_pips": actual_spread_pips,
                                "slippage_pips": slippage_pips,
                            },
                            timestamp_utc=now,
                        )
                    msg = (
                        f"[MT5 SYNC] Сервер исполнил лимитку {order['direction']} {order['symbol']} "
                        f"(#{order['id']} -> pos_id={pos_id}, ticket={live_ticket}, identifier={pos_ident}) @ {fill_px}"
                    )
                    logger.info(msg)
                    events.append({
                        "type": "ORDER_FILLED",
                        "ticker": order["ticker"],
                        "symbol": order["symbol"],
                        "message": msg,
                        "data": {
                            "order_id": order["id"],
                            "position_id": pos_id,
                            "mt5_ticket": live_ticket,
                            "mt5_position_identifier": pos_ident,
                            "entry_price": fill_px,
                            "lot_size": actual_vol,
                            "planned_risk_usd": planned_risk_usd,
                            "actual_risk_usd": actual_risk_usd,
                            "actual_spread_pips": actual_spread_pips,
                            "slippage_pips": slippage_pips,
                        },
                    })
                else:
                    # Проверяем, была ли сделка уже открыта И закрыта между тиками
                    if deals:
                        # Позиция открылась и сразу закрылась на сервере
                        pos_ident = deal_pos_ident if deal_pos_ident > 0 else ord_ticket
                        pos_deals = self._get_deals_for_position(pos_ident, now=now) or deals
                        entry_px = float(getattr(pos_deals[0], "price", order["entry_price"]) or order["entry_price"])
                        exit_px = float(getattr(pos_deals[-1], "price", entry_px) or entry_px)
                        total_commission = round(sum(float(getattr(d, "commission", 0.0) or 0.0) for d in pos_deals), 2)
                        total_swap = round(sum(float(getattr(d, "swap", 0.0) or 0.0) for d in pos_deals), 2)
                        net_usd = round(sum(
                            float(getattr(d, "profit", 0.0) or 0.0)
                            + float(getattr(d, "commission", 0.0) or 0.0)
                            + float(getattr(d, "swap", 0.0) or 0.0)
                            for d in pos_deals
                        ), 2)
                        pip = _pip_size(order["ticker"])
                        is_long = str(order["direction"]).upper() == "LONG"
                        diff = (exit_px - entry_px) if is_long else (entry_px - exit_px)
                        pnl_pips = round(diff / pip, 2)
                        risk_amt = max(float(order.get("risk_amount") or 1.0), 1e-6)
                        pnl_r = round(net_usd / risk_amt, 4)
                        meta["mt5_ticket"] = pos_ident
                        meta["mt5_position_identifier"] = pos_ident
                        with self.db.transaction():
                            self.db.update_order_status(order["id"], status="FILLED", filled_at_utc=now)
                            pos_id = self.db.create_position(
                                order_id=order["id"],
                                ticker=order["ticker"],
                                symbol=order["symbol"],
                                direction=order["direction"],
                                entry_price=entry_px,
                                initial_sl=float(order["stop_loss"]),
                                current_sl=float(order["stop_loss"]),
                                take_profit=float(order["take_profit"]),
                                lot_size=float(order["lot_size"]),
                                risk_amount=float(order["risk_amount"]),
                                risk_pips=float(order["risk_pips"]),
                                spread_pips=float(order.get("spread_pips") or 0.0),
                                opened_at_utc=now,
                                meta=meta,
                            )
                            self.db.close_position(
                                pos_id=pos_id,
                                exit_price=exit_px,
                                exit_reason="SERVER_CLOSED",
                                pnl_pips=pnl_pips,
                                pnl_r=pnl_r,
                                pnl_usd=net_usd,
                                commission=total_commission,
                                swap=total_swap,
                                closed_at_utc=now,
                            )
                            self._update_account_after_close_locked(net_usd, now)
                        msg = (
                            f"[MT5 SYNC] Лимитка {order['symbol']} (#{order['id']}) исполнена и закрыта сервером "
                            f"@ {exit_px} (PnL: ${net_usd:+.2f})"
                        )
                        logger.info(msg)
                        events.append({
                            "type": "POSITION_CLOSED",
                            "ticker": order["ticker"],
                            "symbol": order["symbol"],
                            "message": msg,
                            "data": {
                                "position_id": pos_id,
                                "exit_price": exit_px,
                                "exit_reason": "SERVER_CLOSED",
                                "pnl": net_usd,
                                "pnl_usd": net_usd,
                                "pnl_r": pnl_r,
                                "commission": total_commission,
                                "swap": total_swap,
                            },
                        })
                    else:
                        # Ордер истёк или был отменён на сервере
                        expires_at = order.get("expires_at_utc")
                        expired = expires_at is not None and now >= _to_utc_dt(expires_at)
                        status = "EXPIRED" if expired else "CANCELLED"
                        reason = "SERVER_EXPIRED" if expired else "SERVER_CANCELLED"
                        self.db.update_order_status(order["id"], status=status, cancel_reason=reason)
                        msg = f"[MT5 SYNC] Лимитка {order['symbol']} (#{order['id']}) снята сервером ({reason})"
                        logger.info(msg)
                        events.append({
                            "type": "ORDER_CANCELLED",
                            "ticker": order["ticker"],
                            "symbol": order["symbol"],
                            "message": msg,
                            "data": {"order_id": order["id"], "reason": reason},
                        })

            # 2. Синхронизация OPEN позиций БД (обнаружение закрытий по SL/TP или руками в терминале)
            db_open = self.db.get_open_positions()
            known_mt5_tickets = set()
            known_mt5_identifiers = set()
            for pos in db_open:
                meta = dict(pos.get("meta") or {})
                mt5_ticket = int(meta.get("mt5_ticket") or 0)
                mt5_ident = int(meta.get("mt5_position_identifier") or 0)

                # Сопоставление с живой позицией: приоритет POSITION_IDENTIFIER, фолбэк на mt5_ticket (для старых БД)
                matched_lp = None
                if mt5_ident > 0:
                    matched_lp = live_pos_by_identifier.get(mt5_ident)
                if matched_lp is None and mt5_ticket > 0:
                    matched_lp = live_pos_by_identifier.get(mt5_ticket) or live_pos_by_ticket.get(mt5_ticket)

                if matched_lp is not None:
                    live_ticket = int(matched_lp.ticket)
                    live_ident = self._extract_position_identifier(matched_lp)
                    known_mt5_tickets.add(live_ticket)
                    if live_ident > 0:
                        known_mt5_identifiers.add(live_ident)
                    live_upnl = self._compute_live_position_unrealized_pnl(matched_lp)
                    if live_upnl is not None:
                        self._cached_unrealized_pnl_by_pos_id[int(pos["id"])] = live_upnl

                    live_vol = float(getattr(matched_lp, "volume", pos["lot_size"]) or 0.0)
                    live_sl = float(getattr(matched_lp, "sl", 0.0) or 0.0)
                    live_tp = float(getattr(matched_lp, "tp", 0.0) or 0.0)
                    db_vol = float(pos.get("lot_size") or 0.0)
                    db_sl = float(pos.get("current_sl") or 0.0)
                    db_tp = float(pos.get("take_profit") or 0.0)

                    meta_changed = False
                    if mt5_ticket != live_ticket or mt5_ident != live_ident:
                        meta["mt5_ticket"] = live_ticket
                        meta["mt5_position_identifier"] = live_ident
                        meta_changed = True

                    new_risk_amount: Optional[float] = None
                    new_risk_pips: Optional[float] = None
                    if live_sl <= 0.0:
                        if not meta.get("missing_sl") or not meta.get("unprotected") or not meta.get("unknown_risk"):
                            meta["missing_sl"] = True
                            meta["unprotected"] = True
                            meta["unknown_risk"] = True
                            meta_changed = True
                    else:
                        if meta.get("missing_sl") or meta.get("unprotected"):
                            meta["missing_sl"] = False
                            meta["unprotected"] = False
                            meta_changed = True
                        if meta.get("unknown_risk"):
                            existing_risk = float(pos.get("risk_amount") or 0.0)
                            if existing_risk > 0.0 and not meta.get("recovered_orphan"):
                                meta["unknown_risk"] = False
                                meta_changed = True
                            else:
                                broker_sym = str(meta.get("broker_symbol") or getattr(matched_lp, "symbol", "") or "")
                                est_risk = self._estimate_risk_amount_usd(
                                    broker_sym, float(pos["entry_price"]), live_sl, live_vol
                                )
                                if est_risk > 0.0:
                                    pip = _pip_size(pos["ticker"])
                                    new_risk_amount = est_risk
                                    new_risk_pips = max(round(abs(float(pos["entry_price"]) - live_sl) / pip, 1), 0.1)
                                    meta["unknown_risk"] = False
                                    meta_changed = True

                    vol_changed = live_vol > 0.0 and abs(live_vol - db_vol) > 1e-8
                    sl_changed = abs(live_sl - db_sl) > 1e-8
                    tp_changed = abs(live_tp - db_tp) > 1e-8

                    if vol_changed and new_risk_amount is None and db_vol > 0.0:
                        existing_risk = float(pos.get("risk_amount") or 0.0)
                        if existing_risk > 0.0:
                            new_risk_amount = max(0.01, round(existing_risk * (live_vol / db_vol), 2))

                    if meta_changed or vol_changed or sl_changed or tp_changed or new_risk_amount is not None:
                        self.db.sync_position_from_broker(
                            pos["id"],
                            lot_size=live_vol if vol_changed else None,
                            current_sl=live_sl if sl_changed else None,
                            take_profit=live_tp if tp_changed else None,
                            risk_amount=new_risk_amount,
                            risk_pips=new_risk_pips,
                            meta=meta if meta_changed else None,
                        )
                        logger.info(
                            f"[MT5 SYNC] Синхронизирована позиция #{pos['id']} ({pos['symbol']}): "
                            f"ticket={live_ticket}, identifier={live_ident}, vol={live_vol}, sl={live_sl}, tp={live_tp}"
                        )
                    continue

                if mt5_ticket > 0:
                    known_mt5_tickets.add(mt5_ticket)
                if mt5_ident > 0:
                    known_mt5_identifiers.add(mt5_ident)
                if mt5_ticket <= 0 and mt5_ident <= 0:
                    continue

                # Позиция закрылась на сервере MT5 — читаем реальную закрывающую сделку по POSITION_IDENTIFIER
                history_ident = mt5_ident if mt5_ident > 0 else mt5_ticket
                pos_deals = self._get_deals_for_position(history_ident, fallback_ticket=mt5_ticket, now=now)
                out_deals = [d for d in pos_deals if int(getattr(d, "entry", -1)) in (1, 2, 3)]  # OUT / INOUT / OUT_BY
                if out_deals:
                    events.append(
                        self._finalize_position_from_deals_locked(pos, pos_deals, out_deals, mt5_ticket, now)
                    )
                else:
                    # История сделок терминала ещё не синхронизирована — НЕ выдумываем -1R убыток!
                    pending_meta = dict(meta)
                    pending_meta.setdefault("pending_history_since_utc", now.isoformat())
                    pending_meta["pending_history_checks"] = int(pending_meta.get("pending_history_checks") or 0) + 1
                    self.db.mark_position_pending_history(pos["id"], meta=pending_meta)
                    msg = (
                        f"[MT5 SYNC] Позиция {pos['direction']} {pos['symbol']} (#{pos['id']}, "
                        f"ticket={mt5_ticket}, identifier={history_ident}) исчезла с сервера MT5, "
                        f"но закрывающая сделка ещё отсутствует в истории — переведена в CLOSED_PENDING_HISTORY "
                        f"(без фиктивного PnL)."
                    )
                    logger.warning(msg)
                    events.append({
                        "type": "POSITION_PENDING_HISTORY",
                        "ticker": pos["ticker"],
                        "symbol": pos["symbol"],
                        "message": msg,
                        "data": {
                            "position_id": pos["id"],
                            "mt5_ticket": mt5_ticket,
                            "mt5_position_identifier": history_ident,
                        },
                    })

            # 2b. Повторная проверка позиций в статусе CLOSED_PENDING_HISTORY по POSITION_IDENTIFIER
            pending_warn_sec = float(getattr(config, "PENDING_HISTORY_WARN_SECONDS", 300.0) or 300.0)
            for pos in self.db.get_pending_history_positions():
                meta = dict(pos.get("meta") or {})
                mt5_ticket = int(meta.get("mt5_ticket") or 0)
                mt5_ident = int(meta.get("mt5_position_identifier") or 0)
                history_ident = mt5_ident if mt5_ident > 0 else mt5_ticket
                if mt5_ticket > 0:
                    known_mt5_tickets.add(mt5_ticket)
                if mt5_ident > 0:
                    known_mt5_identifiers.add(mt5_ident)
                if history_ident <= 0:
                    continue

                pos_deals = self._get_deals_for_position(history_ident, fallback_ticket=mt5_ticket, now=now)
                out_deals = [d for d in pos_deals if int(getattr(d, "entry", -1)) in (1, 2, 3)]
                if out_deals:
                    events.append(
                        self._finalize_position_from_deals_locked(pos, pos_deals, out_deals, mt5_ticket, now)
                    )
                else:
                    checks = int(meta.get("pending_history_checks") or 0) + 1
                    since_raw = meta.get("pending_history_since_utc")
                    if not since_raw:
                        meta["pending_history_since_utc"] = now.isoformat()
                        since_dt = now
                    else:
                        since_dt = _to_utc_dt(since_raw)
                    meta["pending_history_checks"] = checks
                    elapsed_sec = max(0.0, (now - since_dt).total_seconds())
                    if elapsed_sec >= pending_warn_sec:
                        logger.warning(
                            f"[MT5 SYNC] Позиция #{pos['id']} ({pos['symbol']}, identifier={history_ident}) "
                            f"ожидает историю закрытия уже {elapsed_sec:.0f}s (проверок: {checks}); "
                            f"статус остаётся CLOSED_PENDING_HISTORY без выдуманного убытка."
                        )
                    self.db.update_position_meta(pos["id"], meta=meta)

            # 2c. Сверка незакрытых order_intents (SUBMITTED / UNKNOWN) ДО восстановления сирот (P0-3)
            events.extend(
                self._reconcile_order_intents_locked(
                    now=now,
                    live_our_positions=live_our_positions,
                    live_pos_by_identifier=live_pos_by_identifier,
                    live_ord_by_ticket=live_ord_by_ticket,
                    known_mt5_tickets=known_mt5_tickets,
                    known_mt5_identifiers=known_mt5_identifiers,
                    known_mt5_order_tickets=known_mt5_order_tickets,
                )
            )

            # 1b. Обратный проход по серверным PENDING ордерам с нашим magic_number (P2-3)
            buy_pending_types = {
                int(getattr(self._mt5, "ORDER_TYPE_BUY_LIMIT", 2)),
                int(getattr(self._mt5, "ORDER_TYPE_BUY_STOP", 4)),
                int(getattr(self._mt5, "ORDER_TYPE_BUY_STOP_LIMIT", 6)),
            }
            sell_pending_types = {
                int(getattr(self._mt5, "ORDER_TYPE_SELL_LIMIT", 3)),
                int(getattr(self._mt5, "ORDER_TYPE_SELL_STOP", 5)),
                int(getattr(self._mt5, "ORDER_TYPE_SELL_STOP_LIMIT", 7)),
            }
            for ord_ticket, lo in live_ord_by_ticket.items():
                if ord_ticket in known_mt5_order_tickets:
                    continue
                lo_type = int(getattr(lo, "type", -1))
                if lo_type in buy_pending_types:
                    direction = "LONG"
                elif lo_type in sell_pending_types:
                    direction = "SHORT"
                else:
                    continue

                broker_sym = str(getattr(lo, "symbol", "") or "")
                ticker = strip_broker_suffix(broker_sym)
                display = DataProvider.get_display_symbol(ticker)
                entry_px = float(getattr(lo, "price_open", 0.0) or 0.0)
                raw_sl = float(getattr(lo, "sl", 0.0) or 0.0)
                raw_tp = float(getattr(lo, "tp", 0.0) or 0.0)
                vol = float(
                    getattr(lo, "volume_current", 0.0)
                    or getattr(lo, "volume_initial", 0.0)
                    or getattr(lo, "volume", 0.0)
                    or 0.0
                )
                sl_px = raw_sl if raw_sl > 0.0 else 0.0
                tp_px = raw_tp if raw_tp > 0.0 else 0.0
                missing_sl = sl_px <= 0.0
                if not missing_sl:
                    pip = _pip_size(ticker)
                    risk_pips = max(round(abs(entry_px - sl_px) / pip, 1), 0.1)
                    risk_amount = self._estimate_risk_amount_usd(broker_sym, entry_px, sl_px, vol)
                    unknown_risk = risk_amount <= 0.0
                else:
                    risk_pips = 0.0
                    risk_amount = 0.0
                    unknown_risk = True

                raw_exp = int(getattr(lo, "time_expiration", 0) or 0)
                if raw_exp > 0:
                    expires_at = datetime.fromtimestamp(raw_exp - self._get_server_offset_sec(), tz=timezone.utc)
                else:
                    ttl_h = float(getattr(config, "LIMIT_ORDER_TTL_HOURS", 4.0) or 4.0)
                    expires_at = now + timedelta(hours=ttl_h)

                ord_meta = {
                    "mt5_order_ticket": ord_ticket,
                    "broker_symbol": broker_sym,
                    "recovered_orphan": True,
                    "missing_sl": missing_sl,
                    "unprotected": missing_sl,
                    "unknown_risk": unknown_risk,
                }
                with self.db.transaction():
                    order_id = self.db.create_order(
                        ticker=ticker,
                        symbol=display,
                        direction=direction,
                        order_type="LIMIT",
                        status="PENDING",
                        entry_price=entry_px,
                        stop_loss=sl_px,
                        take_profit=tp_px,
                        lot_size=vol,
                        risk_amount=risk_amount,
                        risk_pips=risk_pips,
                        spread_pips=0.0,
                        created_at_utc=now,
                        expires_at_utc=expires_at,
                        meta=ord_meta,
                    )
                msg = (
                    f"[MT5 SYNC] Восстановлен сиротский лимитный ордер MT5 ticket={ord_ticket} "
                    f"({direction} {broker_sym} @ {entry_px}, vol={vol}, sl={sl_px}) -> order_id={order_id}"
                )
                logger.warning(msg)
                events.append({
                    "type": "ORDER_RECOVERED",
                    "ticker": ticker,
                    "symbol": display,
                    "message": msg,
                    "data": {
                        "order_id": order_id,
                        "mt5_order_ticket": ord_ticket,
                        "entry_price": entry_px,
                        "stop_loss": sl_px,
                        "take_profit": tp_px,
                        "lot_size": vol,
                        "risk_amount": risk_amount,
                        "missing_sl": missing_sl,
                        "unknown_risk": unknown_risk,
                    },
                })

            # 3. Восстановление сиротских позиций MT5 с нашим magic_number (напр. после крэша при открытии)
            # Запрет выдуманного 1% SL / 2% TP (X-4): фиксируем фактические значения сервера!
            for ticket, lp in live_pos_by_ticket.items():
                ident = self._extract_position_identifier(lp)
                if ticket in known_mt5_tickets or (ident > 0 and ident in known_mt5_identifiers):
                    continue
                direction = "LONG" if int(lp.type) == self._mt5.POSITION_TYPE_BUY else "SHORT"
                broker_sym = str(lp.symbol)
                ticker = strip_broker_suffix(broker_sym)
                display = DataProvider.get_display_symbol(ticker)
                entry_px = float(lp.price_open)
                raw_sl = float(getattr(lp, "sl", 0.0) or 0.0)
                raw_tp = float(getattr(lp, "tp", 0.0) or 0.0)
                vol = float(getattr(lp, "volume", 0.0) or 0.0)
                sl_px = raw_sl if raw_sl > 0.0 else 0.0
                tp_px = raw_tp if raw_tp > 0.0 else 0.0
                missing_sl = sl_px <= 0.0
                if not missing_sl:
                    pip = _pip_size(ticker)
                    risk_pips = max(round(abs(entry_px - sl_px) / pip, 1), 0.1)
                    risk_amount = self._estimate_risk_amount_usd(broker_sym, entry_px, sl_px, vol)
                    unknown_risk = risk_amount <= 0.0
                else:
                    risk_pips = 0.0
                    risk_amount = 0.0
                    unknown_risk = True

                with self.db.transaction():
                    pos_id = self.db.create_position(
                        order_id=None,
                        ticker=ticker,
                        symbol=display,
                        direction=direction,
                        entry_price=entry_px,
                        initial_sl=sl_px,
                        current_sl=sl_px,
                        take_profit=tp_px,
                        lot_size=vol,
                        risk_amount=risk_amount,
                        risk_pips=risk_pips,
                        spread_pips=0.0,
                        opened_at_utc=now,
                        meta={
                            "mt5_ticket": ticket,
                            "mt5_position_identifier": ident,
                            "broker_symbol": broker_sym,
                            "recovered_orphan": True,
                            "missing_sl": missing_sl,
                            "unprotected": missing_sl,
                            "unknown_risk": unknown_risk,
                        },
                    )
                if missing_sl:
                    logger.warning(
                        f"[MT5 SYNC] ВНИМАНИЕ: сиротская позиция MT5 ticket={ticket} ({direction} {broker_sym} @ {entry_px}) "
                        f"БЕЗ серверного SL (sl=0.0) -> pos_id={pos_id}. Новые входы заблокированы до установки SL/закрытия!"
                    )
                else:
                    logger.warning(
                        f"[MT5 SYNC] Восстановлена сиротская позиция MT5 ticket={ticket} "
                        f"({direction} {broker_sym} @ {entry_px}, sl={sl_px}, risk=${risk_amount:.2f}) -> pos_id={pos_id}"
                    )

        self.last_reconcile_ok = True
        self.last_reconcile_error = None
        return events

    def _find_history_deals_for_intent_locked(self, intent: Dict[str, Any], now: datetime) -> List[Any]:
        """Ищет сделки по order_intent в истории MT5 строго по документированному контракту (T04)."""
        ord_ticket = int(intent.get("mt5_order_ticket") or 0)
        if ord_ticket > 0:
            deals = self._get_deals_for_order(ord_ticket, now=now)
            if deals:
                return deals

        intent_comment = str(intent.get("comment") or "").strip()
        if not intent_comment:
            return []

        raw_range = self._history_deals_get_range(
            now - timedelta(days=7),
            now + timedelta(days=1),
        )
        if not raw_range:
            return []

        matched: List[Any] = []
        for d in raw_range:
            if hasattr(d, "magic") and int(getattr(d, "magic", 0) or 0) != self.magic_number:
                continue
            d_comment = str(getattr(d, "comment", "") or "").strip()
            if d_comment == intent_comment:
                matched.append(d)
        return matched

    def _reconcile_order_intents_locked(
        self,
        now: datetime,
        live_our_positions: List[Any],
        live_pos_by_identifier: Dict[int, Any],
        live_ord_by_ticket: Dict[int, Any],
        known_mt5_tickets: set,
        known_mt5_identifiers: set,
        known_mt5_order_tickets: set,
    ) -> List[Dict[str, Any]]:
        """
        Сверяет активные order_intents (SUBMITTED / UNKNOWN) с сервером MT5 (позиции, ордера, история).
        Переводит intent в RECONCILED ТОЛЬКО после достоверного подтверждения на сервере;
        если приказ не найден на сервере -> оставляет UNKNOWN.
        """
        events: List[Dict[str, Any]] = []
        active_intents = self.db.get_active_order_intents()
        if not active_intents:
            return events

        buy_pending_types = {
            int(getattr(self._mt5, "ORDER_TYPE_BUY_LIMIT", 2)),
            int(getattr(self._mt5, "ORDER_TYPE_BUY_STOP", 4)),
            int(getattr(self._mt5, "ORDER_TYPE_BUY_STOP_LIMIT", 6)),
        }
        sell_pending_types = {
            int(getattr(self._mt5, "ORDER_TYPE_SELL_LIMIT", 3)),
            int(getattr(self._mt5, "ORDER_TYPE_SELL_STOP", 5)),
            int(getattr(self._mt5, "ORDER_TYPE_SELL_STOP_LIMIT", 7)),
        }

        for intent in active_intents:
            intent_id = str(intent["intent_id"])
            order_kind = str(intent["order_kind"]).upper()
            direction = str(intent["direction"]).upper()
            intent_comment = str(intent.get("comment") or "").strip()
            intent_meta = dict(intent.get("meta") or {})
            reserved_risk = float(intent.get("reserved_risk") or 0.0)
            intent_mt5_order = int(intent.get("mt5_order_ticket") or 0)
            intent_mt5_ident = int(intent.get("mt5_position_identifier") or 0)

            ticker = str(intent_meta.get("ticker") or intent.get("symbol") or "")
            broker_sym_hint = str(intent_meta.get("broker_symbol") or intent.get("symbol") or ticker)
            target_norm = strip_broker_suffix(broker_sym_hint or ticker)
            display = str(intent_meta.get("symbol") or DataProvider.get_display_symbol(ticker or target_norm))

            # 1) Ищем среди живых позиций MT5 (MARKET или уже исполненная LIMIT)
            expected_pos_type = self._mt5.POSITION_TYPE_BUY if direction == "LONG" else self._mt5.POSITION_TYPE_SELL
            matched_lp = None
            if intent_comment:
                for lp in live_our_positions:
                    if str(getattr(lp, "comment", "") or "").strip() == intent_comment:
                        matched_lp = lp
                        break
            if matched_lp is None and intent_mt5_ident > 0:
                matched_lp = live_pos_by_identifier.get(intent_mt5_ident)
            if matched_lp is None and order_kind == "MARKET":
                unbound_matches = [
                    lp for lp in live_our_positions
                    if int(getattr(lp, "ticket", 0) or 0) not in known_mt5_tickets
                    and self._extract_position_identifier(lp) not in known_mt5_identifiers
                    and strip_broker_suffix(str(getattr(lp, "symbol", "") or "")) == target_norm
                    and int(getattr(lp, "type", -1)) == expected_pos_type
                ]
                if len(unbound_matches) == 1:
                    matched_lp = unbound_matches[0]

            if matched_lp is not None:
                live_ticket = int(getattr(matched_lp, "ticket", 0) or 0)
                live_ident = self._extract_position_identifier(matched_lp)
                broker_sym = str(getattr(matched_lp, "symbol", "") or broker_sym_hint)

                if live_ticket not in known_mt5_tickets and live_ident not in known_mt5_identifiers:
                    fill_px = float(getattr(matched_lp, "price_open", 0.0) or intent_meta.get("entry_price") or 0.0)
                    actual_vol = float(getattr(matched_lp, "volume", 0.0) or intent_meta.get("lot_size") or 0.0)
                    raw_sl = float(getattr(matched_lp, "sl", 0.0) or 0.0)
                    raw_tp = float(getattr(matched_lp, "tp", 0.0) or 0.0)
                    sl_px = raw_sl if raw_sl > 0.0 else float(intent_meta.get("stop_loss") or 0.0)
                    tp_px = raw_tp if raw_tp > 0.0 else float(intent_meta.get("take_profit") or 0.0)
                    risk_pips = float(intent_meta.get("risk_pips") or 0.0)
                    if risk_pips <= 0.0 and sl_px > 0.0 and fill_px > 0.0:
                        risk_pips = max(round(abs(fill_px - sl_px) / _pip_size(ticker or target_norm), 1), 0.1)
                    risk_amount = reserved_risk if reserved_risk > 0.0 else self._estimate_risk_amount_usd(
                        broker_sym, fill_px, sl_px, actual_vol
                    )
                    spread_pips = float(intent_meta.get("actual_spread_pips") or intent_meta.get("spread_pips") or 0.0)
                    pip = _pip_size(ticker or target_norm)
                    expected_px = float(intent_meta.get("entry_price") or intent_meta.get("limit_price") or fill_px)
                    planned_risk_usd = round(float(intent_meta.get("planned_risk_usd") or risk_amount), 2)
                    actual_risk_usd = round(float(risk_amount), 2)
                    slippage_pips = _compute_slippage_pips(direction, expected_px, fill_px, pip)
                    pos_meta = dict(intent_meta.get("caller_meta") or {})
                    pos_meta.update({
                        "mt5_ticket": live_ticket,
                        "mt5_position_identifier": live_ident,
                        "broker_symbol": broker_sym,
                        "intent_id": intent_id,
                        "reconciled_from_intent": True,
                        "missing_sl": raw_sl <= 0.0,
                        "unprotected": raw_sl <= 0.0,
                        "unknown_risk": risk_amount <= 0.0 or raw_sl <= 0.0,
                        "planned_risk_usd": planned_risk_usd,
                        "actual_risk_usd": actual_risk_usd,
                        "actual_spread_pips": spread_pips,
                        "slippage_pips": slippage_pips,
                        "expected_entry_price": expected_px,
                    })
                    with self.db.transaction():
                        order_id = self.db.create_order(
                            ticker=ticker or target_norm,
                            symbol=display,
                            direction=direction,
                            order_type=order_kind,
                            status="FILLED",
                            entry_price=fill_px,
                            stop_loss=sl_px,
                            take_profit=tp_px,
                            lot_size=actual_vol,
                            risk_amount=risk_amount,
                            risk_pips=risk_pips,
                            spread_pips=spread_pips,
                            created_at_utc=now,
                            filled_at_utc=now,
                            meta=pos_meta,
                        )
                        pos_id = self.db.create_position(
                            order_id=order_id,
                            ticker=ticker or target_norm,
                            symbol=display,
                            direction=direction,
                            entry_price=fill_px,
                            initial_sl=sl_px,
                            current_sl=sl_px,
                            take_profit=tp_px,
                            lot_size=actual_vol,
                            risk_amount=risk_amount,
                            risk_pips=risk_pips,
                            spread_pips=spread_pips,
                            opened_at_utc=now,
                            meta=pos_meta,
                        )
                        intent_meta["reconciled_order_id"] = order_id
                        intent_meta["reconciled_position_id"] = pos_id
                        self.db.update_order_intent(
                            intent_id,
                            status="RECONCILED",
                            mt5_order_ticket=intent_mt5_order or live_ticket,
                            mt5_position_identifier=live_ident,
                            updated_at=now,
                            meta=intent_meta,
                        )
                    known_mt5_tickets.add(live_ticket)
                    if live_ident > 0:
                        known_mt5_identifiers.add(live_ident)
                    msg = (
                        f"[MT5 SYNC] Подтверждён intent={intent_id} -> живая позиция {direction} {display} "
                        f"(pos_id={pos_id}, ticket={live_ticket}, identifier={live_ident}) @ {fill_px}"
                    )
                    logger.info(msg)
                    events.append({
                        "type": "ORDER_FILLED",
                        "ticker": ticker or target_norm,
                        "symbol": display,
                        "message": msg,
                        "data": {
                            "intent_id": intent_id,
                            "order_id": order_id,
                            "position_id": pos_id,
                            "mt5_ticket": live_ticket,
                            "mt5_position_identifier": live_ident,
                            "entry_price": fill_px,
                            "lot_size": actual_vol,
                        },
                    })
                else:
                    self.db.update_order_intent(
                        intent_id,
                        status="RECONCILED",
                        mt5_order_ticket=intent_mt5_order or live_ticket,
                        mt5_position_identifier=live_ident,
                        updated_at=now,
                        meta=intent_meta,
                    )
                continue

            # 2) Ищем среди живых отложенных ордеров MT5 (для LIMIT intent)
            if order_kind == "LIMIT":
                matched_lo = None
                if intent_comment:
                    for lo in live_ord_by_ticket.values():
                        if str(getattr(lo, "comment", "") or "").strip() == intent_comment:
                            matched_lo = lo
                            break
                if matched_lo is None and intent_mt5_order > 0:
                    matched_lo = live_ord_by_ticket.get(intent_mt5_order)
                if matched_lo is None:
                    expected_ord_types = buy_pending_types if direction == "LONG" else sell_pending_types
                    unbound_ord = [
                        lo for ot, lo in live_ord_by_ticket.items()
                        if ot not in known_mt5_order_tickets
                        and strip_broker_suffix(str(getattr(lo, "symbol", "") or "")) == target_norm
                        and int(getattr(lo, "type", -1)) in expected_ord_types
                    ]
                    if len(unbound_ord) == 1:
                        matched_lo = unbound_ord[0]

                if matched_lo is not None:
                    lo_ticket = int(getattr(matched_lo, "ticket", 0) or 0)
                    broker_sym = str(getattr(matched_lo, "symbol", "") or broker_sym_hint)
                    if lo_ticket not in known_mt5_order_tickets:
                        lim_px = float(getattr(matched_lo, "price_open", 0.0) or intent_meta.get("limit_price") or 0.0)
                        raw_sl = float(getattr(matched_lo, "sl", 0.0) or 0.0)
                        raw_tp = float(getattr(matched_lo, "tp", 0.0) or 0.0)
                        sl_px = raw_sl if raw_sl > 0.0 else float(intent_meta.get("stop_loss") or 0.0)
                        tp_px = raw_tp if raw_tp > 0.0 else float(intent_meta.get("take_profit") or 0.0)
                        vol = float(
                            getattr(matched_lo, "volume_current", 0.0)
                            or getattr(matched_lo, "volume_initial", 0.0)
                            or intent_meta.get("lot_size")
                            or 0.0
                        )
                        risk_pips = float(intent_meta.get("risk_pips") or 0.0)
                        if risk_pips <= 0.0 and sl_px > 0.0 and lim_px > 0.0:
                            risk_pips = max(round(abs(lim_px - sl_px) / _pip_size(ticker or target_norm), 1), 0.1)
                        risk_amount = reserved_risk if reserved_risk > 0.0 else self._estimate_risk_amount_usd(
                            broker_sym, lim_px, sl_px, vol
                        )
                        spread_pips = float(intent_meta.get("spread_pips") or 0.0)
                        raw_exp = intent_meta.get("expires_at_utc")
                        if raw_exp:
                            exp_dt = _to_utc_dt(raw_exp)
                        else:
                            raw_mt5_exp = int(getattr(matched_lo, "time_expiration", 0) or 0)
                            if raw_mt5_exp > 0:
                                exp_dt = datetime.fromtimestamp(raw_mt5_exp - self._get_server_offset_sec(), tz=timezone.utc)
                            else:
                                exp_dt = now + timedelta(hours=float(getattr(config, "LIMIT_ORDER_TTL_HOURS", 4.0) or 4.0))
                        ord_meta = dict(intent_meta.get("caller_meta") or {})
                        ord_meta.update({
                            "mt5_order_ticket": lo_ticket,
                            "broker_symbol": broker_sym,
                            "intent_id": intent_id,
                            "reconciled_from_intent": True,
                            "missing_sl": raw_sl <= 0.0,
                            "unprotected": raw_sl <= 0.0,
                            "unknown_risk": risk_amount <= 0.0 or raw_sl <= 0.0,
                        })
                        with self.db.transaction():
                            order_id = self.db.create_order(
                                ticker=ticker or target_norm,
                                symbol=display,
                                direction=direction,
                                order_type="LIMIT",
                                status="PENDING",
                                entry_price=lim_px,
                                stop_loss=sl_px,
                                take_profit=tp_px,
                                lot_size=vol,
                                risk_amount=risk_amount,
                                risk_pips=risk_pips,
                                spread_pips=spread_pips,
                                created_at_utc=now,
                                expires_at_utc=exp_dt,
                                meta=ord_meta,
                            )
                            intent_meta["reconciled_order_id"] = order_id
                            self.db.update_order_intent(
                                intent_id,
                                status="RECONCILED",
                                mt5_order_ticket=lo_ticket,
                                updated_at=now,
                                meta=intent_meta,
                            )
                        known_mt5_order_tickets.add(lo_ticket)
                        msg = (
                            f"[MT5 SYNC] Подтверждён intent={intent_id} -> активная лимитка {direction} {display} "
                            f"(order_id={order_id}, ticket={lo_ticket}) @ {lim_px}"
                        )
                        logger.info(msg)
                        events.append({
                            "type": "ORDER_PLACED",
                            "ticker": ticker or target_norm,
                            "symbol": display,
                            "message": msg,
                            "data": {
                                "intent_id": intent_id,
                                "order_id": order_id,
                                "mt5_order_ticket": lo_ticket,
                                "limit_price": lim_px,
                                "lot_size": vol,
                            },
                        })
                    else:
                        self.db.update_order_intent(
                            intent_id,
                            status="RECONCILED",
                            mt5_order_ticket=lo_ticket,
                            updated_at=now,
                            meta=intent_meta,
                        )
                    continue

            # 3) Ищем в истории сделок (если приказ успел открыться и сразу закрыться на сервере)
            hist_deals = self._find_history_deals_for_intent_locked(intent, now)
            if hist_deals:
                deal_ord = int(getattr(hist_deals[0], "order", 0) or intent_mt5_order or 0)
                deal_pos_ident = int(getattr(hist_deals[0], "position_id", 0) or intent_mt5_ident or 0)
                pos_deals = (
                    self._get_deals_for_position(deal_pos_ident, fallback_ticket=deal_ord, now=now)
                    if deal_pos_ident > 0
                    else hist_deals
                ) or hist_deals
                entry_px = float(getattr(pos_deals[0], "price", 0.0) or intent_meta.get("entry_price") or intent_meta.get("limit_price") or 0.0)
                exit_px = float(getattr(pos_deals[-1], "price", entry_px) or entry_px)
                total_commission = round(sum(float(getattr(d, "commission", 0.0) or 0.0) for d in pos_deals), 2)
                total_swap = round(sum(float(getattr(d, "swap", 0.0) or 0.0) for d in pos_deals), 2)
                net_usd = round(sum(
                    float(getattr(d, "profit", 0.0) or 0.0)
                    + float(getattr(d, "commission", 0.0) or 0.0)
                    + float(getattr(d, "swap", 0.0) or 0.0)
                    for d in pos_deals
                ), 2)
                pip = _pip_size(ticker or target_norm)
                diff = (exit_px - entry_px) if direction == "LONG" else (entry_px - exit_px)
                pnl_pips = round(diff / pip, 2)
                risk_amt = max(reserved_risk, 1e-6)
                pnl_r = round(net_usd / risk_amt, 4)
                sl_px = float(intent_meta.get("stop_loss") or 0.0)
                tp_px = float(intent_meta.get("take_profit") or 0.0)
                vol = float(getattr(pos_deals[0], "volume", 0.0) or intent_meta.get("lot_size") or 0.0)
                risk_pips = float(intent_meta.get("risk_pips") or 0.0)
                spread_pips = float(intent_meta.get("spread_pips") or 0.0)
                pos_meta = dict(intent_meta.get("caller_meta") or {})
                pos_meta.update({
                    "mt5_ticket": deal_pos_ident or deal_ord,
                    "mt5_position_identifier": deal_pos_ident or deal_ord,
                    "broker_symbol": broker_sym_hint,
                    "intent_id": intent_id,
                    "reconciled_from_intent": True,
                })
                with self.db.transaction():
                    order_id = self.db.create_order(
                        ticker=ticker or target_norm,
                        symbol=display,
                        direction=direction,
                        order_type=order_kind,
                        status="FILLED",
                        entry_price=entry_px,
                        stop_loss=sl_px,
                        take_profit=tp_px,
                        lot_size=vol,
                        risk_amount=reserved_risk,
                        risk_pips=risk_pips,
                        spread_pips=spread_pips,
                        created_at_utc=now,
                        filled_at_utc=now,
                        meta=pos_meta,
                    )
                    pos_id = self.db.create_position(
                        order_id=order_id,
                        ticker=ticker or target_norm,
                        symbol=display,
                        direction=direction,
                        entry_price=entry_px,
                        initial_sl=sl_px,
                        current_sl=sl_px,
                        take_profit=tp_px,
                        lot_size=vol,
                        risk_amount=reserved_risk,
                        risk_pips=risk_pips,
                        spread_pips=spread_pips,
                        opened_at_utc=now,
                        meta=pos_meta,
                    )
                    self.db.close_position(
                        pos_id=pos_id,
                        exit_price=exit_px,
                        exit_reason="SERVER_CLOSED",
                        pnl_pips=pnl_pips,
                        pnl_r=pnl_r,
                        pnl_usd=net_usd,
                        commission=total_commission,
                        swap=total_swap,
                        closed_at_utc=now,
                    )
                    self._update_account_after_close_locked(net_usd, now)
                    intent_meta["reconciled_order_id"] = order_id
                    intent_meta["reconciled_position_id"] = pos_id
                    self.db.update_order_intent(
                        intent_id,
                        status="RECONCILED",
                        mt5_order_ticket=deal_ord or None,
                        mt5_position_identifier=deal_pos_ident or None,
                        updated_at=now,
                        meta=intent_meta,
                    )
                msg = (
                    f"[MT5 SYNC] Подтверждён intent={intent_id} -> открыта и закрыта сервером {display} "
                    f"@ {exit_px} (PnL: ${net_usd:+.2f})"
                )
                logger.info(msg)
                events.append({
                    "type": "POSITION_CLOSED",
                    "ticker": ticker or target_norm,
                    "symbol": display,
                    "message": msg,
                    "data": {
                        "intent_id": intent_id,
                        "position_id": pos_id,
                        "exit_price": exit_px,
                        "exit_reason": "SERVER_CLOSED",
                        "pnl": net_usd,
                        "pnl_usd": net_usd,
                        "pnl_r": pnl_r,
                        "commission": total_commission,
                        "swap": total_swap,
                    },
                })
                continue

            # 4) Приказ не подтверждён на сервере — оставляем UNKNOWN (переводим SUBMITTED -> UNKNOWN)
            if str(intent.get("status", "")).upper() != "UNKNOWN":
                self.db.update_order_intent(intent_id, status="UNKNOWN", updated_at=now)
            logger.warning(
                f"[MT5 SYNC] order_intent={intent_id} ({order_kind} {direction} {display}, "
                f"reserved_risk=${reserved_risk:.2f}) ещё не подтверждён на сервере — остаётся UNKNOWN."
            )

        return events

    def _finalize_position_from_deals_locked(
        self,
        pos: Dict[str, Any],
        pos_deals: List[Any],
        out_deals: List[Any],
        mt5_ticket: int,
        now: datetime,
    ) -> Dict[str, Any]:
        """Финализирует позицию в CLOSED по фактическим закрывающим сделкам MT5 (внутри MT5_IPC_LOCK)."""
        exit_px = float(out_deals[-1].price)
        total_commission = round(sum(float(getattr(d, "commission", 0.0) or 0.0) for d in pos_deals), 2)
        total_swap = round(sum(float(getattr(d, "swap", 0.0) or 0.0) for d in pos_deals), 2)
        net_usd = round(sum(
            float(getattr(d, "profit", 0.0) or 0.0)
            + float(getattr(d, "commission", 0.0) or 0.0)
            + float(getattr(d, "swap", 0.0) or 0.0)
            for d in pos_deals
        ), 2)
        reason_code = int(getattr(out_deals[-1], "reason", -1))
        if reason_code == getattr(self._mt5, "DEAL_REASON_SL", 4):
            exit_reason = "BREAKEVEN" if bool(pos.get("breakeven_moved")) else "SL"
        elif reason_code == getattr(self._mt5, "DEAL_REASON_TP", 5):
            exit_reason = "TP"
        elif reason_code == getattr(self._mt5, "DEAL_REASON_SO", 6):
            exit_reason = "STOP_OUT"
        else:
            exit_reason = "SERVER_CLOSED"

        entry_px = float(pos["entry_price"])
        is_long = str(pos["direction"]).upper() == "LONG"
        diff = (exit_px - entry_px) if is_long else (entry_px - exit_px)
        pip = _pip_size(pos["ticker"])
        pnl_pips = round(diff / pip, 2)
        raw_init_sl = float(pos.get("initial_sl") or 0.0)
        init_risk_px = abs(entry_px - raw_init_sl) if raw_init_sl > 0.0 else 0.0
        risk_amt = float(pos.get("risk_amount") or 0.0)
        pnl_usd = net_usd
        if risk_amt > 1e-6:
            pnl_r = round(pnl_usd / risk_amt, 4)
        else:
            pnl_r = round(diff / init_risk_px, 4) if init_risk_px > 1e-12 else 0.0

        with self.db.transaction():
            self.db.close_position(
                pos_id=pos["id"],
                exit_price=exit_px,
                exit_reason=exit_reason,
                pnl_pips=pnl_pips,
                pnl_r=pnl_r,
                pnl_usd=pnl_usd,
                commission=total_commission,
                swap=total_swap,
                closed_at_utc=now,
            )
            self._update_account_after_close_locked(pnl_usd, now)

        msg = (
            f"[MT5 SYNC] Позиция {pos['direction']} {pos['symbol']} (#{pos['id']}, ticket={mt5_ticket}) "
            f"закрыта сервером ({exit_reason}) @ {exit_px} | {pnl_pips:+.1f}p ({pnl_r:+.2f}R / ${pnl_usd:+.2f})"
        )
        logger.info(msg)
        return {
            "type": "POSITION_CLOSED",
            "ticker": pos["ticker"],
            "symbol": pos["symbol"],
            "message": msg,
            "data": {
                "position_id": pos["id"],
                "mt5_ticket": mt5_ticket,
                "exit_price": exit_px,
                "exit_reason": exit_reason,
                "pnl_pips": pnl_pips,
                "pnl_r": pnl_r,
                "pnl": pnl_usd,
                "pnl_usd": pnl_usd,
                "commission": total_commission,
                "swap": total_swap,
            },
        }

    def _update_account_after_close_locked(self, pnl_usd: float, now: datetime) -> Dict[str, Any]:
        """Обновляет баланс (из реального MT5), daily_pnl и consecutive_losses (внутри lock/tx)."""
        acc = self._assert_account_identity()
        state = self.db.get_account_state()
        new_bal = float(acc.balance) if acc is not None else float(state["balance"]) + pnl_usd
        new_daily_pnl = round(float(state["daily_pnl"]) + pnl_usd, 2)
        # Микро-проскальзывание на BE (|pnl| < $0.50) не ломает серию убытков
        if pnl_usd > 0.50:
            consec = 0
        elif pnl_usd < -0.50:
            consec = int(state["consecutive_losses"]) + 1
        else:
            consec = int(state["consecutive_losses"])
        return self.db.update_account_state(
            balance=new_bal,
            daily_pnl=new_daily_pnl,
            consecutive_losses=consec,
            updated_at_utc=now,
        )

    def place_market_order(
        self,
        ticker: str,
        symbol: str,
        direction: str,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        lot_size: float,
        risk_amount: float,
        risk_pips: float,
        spread_pips: float,
        now_utc: Optional[Union[datetime, str]] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self._ensure_connected()
        now = _to_utc_dt(now_utc)
        sym = self.resolve_symbol(ticker)
        if not sym:
            raise RuntimeError(f"Символ {ticker} не найден в MT5")

        is_long = direction.upper() == "LONG"
        order_type = self._mt5.ORDER_TYPE_BUY if is_long else self._mt5.ORDER_TYPE_SELL

        with self._ipc_lock:
            self._assert_account_identity()
            sym_info = self._mt5.symbol_info(sym)
            if sym_info is None:
                raise RuntimeError(f"Нет symbol_info MT5 для {sym}")

            digits = int(sym_info.digits)
            initial_vol = self._normalize_volume(sym_info, lot_size)
            sl_price = _round_to_tick(float(stop_loss), sym_info)
            tp_price = _round_to_tick(float(take_profit), sym_info)
            risk_budget = float(risk_amount)
            pip_sz = _pip_size(ticker)
            planned_risk_usd = round(float(risk_amount), 2)

            intent_id, intent_comment = self._make_intent_id_and_comment("MARKET")
            intent_meta: Dict[str, Any] = {
                "ticker": ticker,
                "symbol": symbol,
                "broker_symbol": sym,
                "entry_price": float(entry_price),
                "signal_entry_price": float(entry_price),
                "stop_loss": sl_price,
                "take_profit": tp_price,
                "lot_size": initial_vol,
                "risk_amount": risk_budget,
                "planned_risk_usd": planned_risk_usd,
                "risk_pips": float(risk_pips),
                "spread_pips": float(spread_pips),
                "caller_meta": dict(meta or {}),
            }
            self.db.create_order_intent(
                intent_id=intent_id,
                symbol=symbol,
                direction=direction.upper(),
                order_kind="MARKET",
                status="PREPARED",
                reserved_risk=float(risk_budget),
                comment=intent_comment,
                created_at=now,
                meta=intent_meta,
            )

            try:
                exec_price, vol, actual_risk_amount, exec_bid, exec_ask = self._revalidate_market_attempt_locked(
                    sym=sym,
                    sym_info=sym_info,
                    order_type=order_type,
                    direction=direction.upper(),
                    sl_price=sl_price,
                    tp_price=tp_price,
                    max_vol=initial_vol,
                    risk_budget=risk_budget,
                    signal_entry_price=float(entry_price),
                )
            except _OrderPrecheckRejected as pre_exc:
                intent_meta["error"] = str(pre_exc)
                self.db.update_order_intent(intent_id, status="FAILED", updated_at=now, meta=intent_meta)
                raise RuntimeError(f"MT5 market order отклонён при ревалидации {sym}: {pre_exc}") from pre_exc

            self._assert_account_identity()

            initial_actual_spread_pips = round(max(0.0, float(exec_ask) - float(exec_bid)) / pip_sz, 4)
            intent_meta["entry_price"] = exec_price
            intent_meta["lot_size"] = vol
            intent_meta["risk_amount"] = actual_risk_amount
            intent_meta["actual_spread_pips"] = initial_actual_spread_pips

            request = {
                "action": self._mt5.TRADE_ACTION_DEAL,
                "symbol": sym,
                "volume": vol,
                "type": order_type,
                "price": exec_price,
                "sl": sl_price,
                "tp": tp_price,
                "deviation": self.deviation,
                "magic": self.magic_number,
                "comment": intent_comment,
                "type_time": self._mt5.ORDER_TIME_GTC,
            }

            latest_state: Dict[str, float] = {
                "exec_price": exec_price,
                "vol": vol,
                "actual_risk": actual_risk_amount,
                "bid": float(exec_bid),
                "ask": float(exec_ask),
            }

            def _refresh_request(req_to_update: Dict[str, Any]) -> Dict[str, Any]:
                new_px, new_vol, new_risk, new_bid, new_ask = self._revalidate_market_attempt_locked(
                    sym=sym,
                    sym_info=sym_info,
                    order_type=order_type,
                    direction=direction.upper(),
                    sl_price=sl_price,
                    tp_price=tp_price,
                    max_vol=initial_vol,
                    risk_budget=risk_budget,
                    signal_entry_price=float(entry_price),
                )
                latest_state["exec_price"] = new_px
                latest_state["vol"] = new_vol
                latest_state["actual_risk"] = new_risk
                latest_state["bid"] = float(new_bid)
                latest_state["ask"] = float(new_ask)
                intent_meta["entry_price"] = new_px
                intent_meta["lot_size"] = new_vol
                intent_meta["risk_amount"] = new_risk
                intent_meta["actual_spread_pips"] = round(max(0.0, float(new_ask) - float(new_bid)) / pip_sz, 4)
                self.db.update_order_intent(
                    intent_id,
                    reserved_risk=float(new_risk),
                    updated_at=now,
                    meta=intent_meta,
                )
                updated = dict(req_to_update)
                updated["price"] = new_px
                updated["volume"] = new_vol
                return updated

            self.db.update_order_intent(
                intent_id,
                status="SUBMITTED",
                reserved_risk=float(actual_risk_amount),
                updated_at=now,
                meta=intent_meta,
            )
            done_codes = (self._mt5.TRADE_RETCODE_DONE, getattr(self._mt5, "TRADE_RETCODE_DONE_PARTIAL", 10010))
            ambiguous_reason: Optional[str] = None
            result = None
            try:
                result = self._send_with_retries(
                    request,
                    sym_info,
                    is_pending=False,
                    refresh_request_fn=_refresh_request,
                )
            except _OrderPrecheckRejected as pre_exc:
                intent_meta["error"] = str(pre_exc)
                self.db.update_order_intent(intent_id, status="FAILED", updated_at=now, meta=intent_meta)
                raise RuntimeError(f"MT5 market order отклонён при ревалидации {sym}: {pre_exc}") from pre_exc
            except Exception as send_exc:
                ambiguous_reason = f"исключение при отправке ({type(send_exc).__name__}: {send_exc})"
                intent_meta["error"] = str(send_exc)
                self.db.update_order_intent(intent_id, status="UNKNOWN", updated_at=now, meta=intent_meta)

            if ambiguous_reason is None:
                code = getattr(result, "retcode", None)
                if result is None or code in _AMBIGUOUS_RETCODES:
                    comment = getattr(result, "comment", self._mt5.last_error())
                    ambiguous_reason = f"retcode={code}, comment={comment}"
                    intent_meta["retcode"] = code
                    intent_meta["error"] = str(comment)
                    self.db.update_order_intent(intent_id, status="UNKNOWN", updated_at=now, meta=intent_meta)
                elif code not in done_codes:
                    comment = getattr(result, "comment", self._mt5.last_error())
                    intent_meta["retcode"] = code
                    intent_meta["error"] = str(comment)
                    self.db.update_order_intent(intent_id, status="FAILED", updated_at=now, meta=intent_meta)
                    raise RuntimeError(f"MT5 market order отклонен для {sym}: retcode={code}, comment={comment}")
                else:
                    fill_price = float(result.price) if getattr(result, "price", 0.0) > 0 else latest_state["exec_price"]
                    filled_vol = float(getattr(result, "volume", latest_state["vol"]) or latest_state["vol"])
                    try:
                        recalc_loss = self._calc_exact_loss_locked(
                            sym=sym,
                            sym_info=sym_info,
                            direction=direction.upper(),
                            entry_price=fill_price,
                            sl_price=sl_price,
                            lot_size=filled_vol,
                        )
                    except Exception as post_exc:
                        logger.warning(
                            "[MT5Broker] Post-fill пересчёт риска для %s (order=%s) завершился ошибкой: %s. "
                            "Используем pre-trade risk=%.2f.",
                            sym,
                            getattr(result, "order", 0),
                            post_exc,
                            latest_state["actual_risk"],
                        )
                        recalc_loss = None
                    comm_per_lot = self._get_commission_per_lot_usd(sym)
                    est_comm_filled = abs(filled_vol) * comm_per_lot
                    final_risk_amount = (
                        round(recalc_loss + est_comm_filled, 2)
                        if (recalc_loss is not None and math.isfinite(recalc_loss) and recalc_loss > 0.0)
                        else latest_state["actual_risk"]
                    )
                    final_risk_pips = max(round(abs(fill_price - sl_price) / _pip_size(ticker), 2), 0.1)
                    try:
                        mt5_ticket, mt5_pos_ident = self._resolve_position_identity_from_result(
                            result, broker_symbol=sym, now=now
                        )
                    except Exception as post_exc:
                        fallback_id = int(getattr(result, "order", 0) or 0) or int(getattr(result, "deal", 0) or 0)
                        logger.warning(
                            "[MT5Broker] Post-fill _resolve_position_identity_from_result для %s "
                            "(order=%s, deal=%s) завершился ошибкой: %s. "
                            "Продолжаем регистрацию ORDER_FILLED с fallback ticket=%s.",
                            sym,
                            getattr(result, "order", 0),
                            getattr(result, "deal", 0),
                            post_exc,
                            fallback_id,
                        )
                        mt5_ticket, mt5_pos_ident = fallback_id, fallback_id

        if ambiguous_reason is not None:
            try:
                self.reconcile_state(now_utc=now)
            except Exception as rec_exc:
                logger.warning(f"[MT5Broker] Немедленная сверка intent={intent_id} не удалась: {rec_exc}")
            cur_intent = self.db.get_order_intent(intent_id)
            if cur_intent is not None and cur_intent.get("status") == "RECONCILED":
                rec_meta = cur_intent.get("meta") or {}
                rec_pos_id = rec_meta.get("reconciled_position_id")
                rec_order_id = rec_meta.get("reconciled_order_id")
                if rec_pos_id is not None:
                    pos_row = self.db.get_position(int(rec_pos_id))
                    if pos_row is not None:
                        res_dict = dict(pos_row)
                        res_dict.update({
                            "order_id": rec_order_id,
                            "position_id": int(rec_pos_id),
                            "fill_price": float(pos_row["entry_price"]),
                            "position": pos_row,
                            "intent_id": intent_id,
                        })
                        return res_dict
            raise RuntimeError(
                f"Неопределённый исход MT5 market order для {sym} (intent={intent_id}): {ambiguous_reason}. "
                "Intent переведён в UNKNOWN; повтор заблокирован до завершения сверки."
            )

        actual_spread_pips = round(max(0.0, latest_state["ask"] - latest_state["bid"]) / pip_sz, 4)
        expected_exec_price = float(latest_state["exec_price"])
        slippage_pips = _compute_slippage_pips(direction, expected_exec_price, fill_price, pip_sz)
        actual_risk_usd = round(float(final_risk_amount), 2)
        est_comm_usd = round(abs(float(filled_vol)) * self._get_commission_per_lot_usd(sym), 2)

        full_meta = dict(meta or {})
        full_meta.update({
            "mt5_ticket": mt5_ticket,
            "mt5_position_identifier": mt5_pos_ident,
            "mt5_order": int(getattr(result, "order", 0) or 0),
            "mt5_deal": int(getattr(result, "deal", 0) or 0),
            "broker_symbol": sym,
            "intent_id": intent_id,
            "partial_fill": bool(result.retcode == getattr(self._mt5, "TRADE_RETCODE_DONE_PARTIAL", 10010)),
            "planned_risk_usd": planned_risk_usd,
            "actual_risk_usd": actual_risk_usd,
            "estimated_commission_usd": est_comm_usd,
            "actual_spread_pips": actual_spread_pips,
            "signal_spread_pips": float(spread_pips),
            "slippage_pips": slippage_pips,
            "expected_entry_price": expected_exec_price,
            "signal_entry_price": float(entry_price),
        })
        intent_meta["entry_price"] = fill_price
        intent_meta["lot_size"] = filled_vol
        intent_meta["risk_amount"] = final_risk_amount
        intent_meta["actual_risk_usd"] = actual_risk_usd
        intent_meta["actual_spread_pips"] = actual_spread_pips
        intent_meta["slippage_pips"] = slippage_pips

        with self.db.transaction():
            order_id = self.db.create_order(
                ticker=ticker,
                symbol=symbol,
                direction=direction.upper(),
                order_type="MARKET",
                status="FILLED",
                entry_price=fill_price,
                stop_loss=sl_price,
                take_profit=tp_price,
                lot_size=filled_vol,
                risk_amount=final_risk_amount,
                risk_pips=final_risk_pips,
                spread_pips=actual_spread_pips,
                created_at_utc=now,
                filled_at_utc=now,
                meta=full_meta,
            )
            pos_id = self.db.create_position(
                order_id=order_id,
                ticker=ticker,
                symbol=symbol,
                direction=direction.upper(),
                entry_price=fill_price,
                initial_sl=sl_price,
                current_sl=sl_price,
                take_profit=tp_price,
                lot_size=filled_vol,
                risk_amount=final_risk_amount,
                risk_pips=final_risk_pips,
                spread_pips=actual_spread_pips,
                opened_at_utc=now,
                meta=full_meta,
            )
            self.db.log_event(
                event_type="ORDER_FILLED",
                ticker=ticker,
                message=(
                    f"[MT5Broker] Открыт {direction.upper()} {sym} (ticket={mt5_ticket}, pos_id={pos_id}) "
                    f"@ {fill_price:.{digits}f} | planned=${planned_risk_usd:.2f}, actual=${actual_risk_usd:.2f}, "
                    f"spread={actual_spread_pips:.2f}p, slip={slippage_pips:+.2f}p"
                ),
                payload={
                    "order_id": order_id,
                    "position_id": pos_id,
                    "order_type": "MARKET",
                    "direction": direction.upper(),
                    "expected_entry_price": expected_exec_price,
                    "entry_price": fill_price,
                    "lot_size": filled_vol,
                    "planned_risk_usd": planned_risk_usd,
                    "actual_risk_usd": actual_risk_usd,
                    "actual_spread_pips": actual_spread_pips,
                    "slippage_pips": slippage_pips,
                },
                timestamp_utc=now,
            )
            self.db.update_order_intent(
                intent_id,
                status="CONFIRMED",
                reserved_risk=float(final_risk_amount),
                mt5_order_ticket=int(getattr(result, "order", 0) or 0) or mt5_ticket,
                mt5_position_identifier=mt5_pos_ident,
                updated_at=now,
                meta=intent_meta,
            )
            pos_row = self.db.get_position(pos_id)

        logger.info(
            f"[MT5Broker] Открыт {direction} {sym} (ticket={mt5_ticket}, pos_id={pos_id}) "
            f"@ {fill_price:.{digits}f} | SL={sl_price:.{digits}f} | TP={tp_price:.{digits}f} | "
            f"vol={filled_vol} | risk={final_risk_amount:.2f}"
        )
        res_dict = dict(pos_row or {})
        res_dict.update({
            "order_id": order_id,
            "position_id": pos_id,
            "fill_price": fill_price,
            "lot_size": filled_vol,
            "risk_amount": final_risk_amount,
            "planned_risk_usd": planned_risk_usd,
            "actual_risk_usd": actual_risk_usd,
            "actual_spread_pips": actual_spread_pips,
            "slippage_pips": slippage_pips,
            "risk_pips": final_risk_pips,
            "position": pos_row,
        })
        return res_dict

    def place_limit_order(
        self,
        ticker: str,
        symbol: str,
        direction: str,
        limit_price: float,
        stop_loss: float,
        take_profit: float,
        lot_size: float,
        risk_amount: float,
        risk_pips: float,
        spread_pips: float,
        expires_at_utc: Union[datetime, str],
        now_utc: Optional[Union[datetime, str]] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self._ensure_connected()
        now = _to_utc_dt(now_utc)
        exp_utc = _to_utc_dt(expires_at_utc)
        sym = self.resolve_symbol(ticker)
        if not sym:
            raise RuntimeError(f"Символ {ticker} не найден в MT5")

        is_long = direction.upper() == "LONG"
        order_type = self._mt5.ORDER_TYPE_BUY_LIMIT if is_long else self._mt5.ORDER_TYPE_SELL_LIMIT

        with self._ipc_lock:
            self._assert_account_identity()
            sym_info = self._mt5.symbol_info(sym)
            tick = self._mt5.symbol_info_tick(sym)
            if sym_info is None or tick is None or tick.bid <= 0 or tick.ask <= 0:
                raise RuntimeError(f"Нет symbol_info/tick MT5 для {sym}")

            digits = int(sym_info.digits)
            initial_vol = self._normalize_volume(sym_info, lot_size)
            vol = initial_vol
            lim_price = _round_to_tick(float(limit_price), sym_info)
            sl_price = _round_to_tick(float(stop_loss), sym_info)
            tp_price = _round_to_tick(float(take_profit), sym_info)
            pip_sz = _pip_size(ticker)
            risk_budget = float(risk_amount)
            actual_limit_risk = round(risk_budget, 2)

            intent_id, intent_comment = self._make_intent_id_and_comment("LIMIT")
            intent_meta: Dict[str, Any] = {
                "ticker": ticker,
                "symbol": symbol,
                "broker_symbol": sym,
                "limit_price": lim_price,
                "stop_loss": sl_price,
                "take_profit": tp_price,
                "lot_size": vol,
                "risk_amount": actual_limit_risk,
                "planned_risk_usd": round(risk_budget, 2),
                "risk_pips": float(risk_pips),
                "spread_pips": float(spread_pips),
                "expires_at_utc": exp_utc.isoformat(),
                "caller_meta": dict(meta or {}),
            }
            self.db.create_order_intent(
                intent_id=intent_id,
                symbol=symbol,
                direction=direction.upper(),
                order_kind="LIMIT",
                status="PREPARED",
                reserved_risk=float(risk_budget),
                comment=intent_comment,
                created_at=now,
                meta=intent_meta,
            )

            latest_limit_tick: Dict[str, float] = {"bid": float(tick.bid), "ask": float(tick.ask)}

            def _validate_limit_live_tick(cur_tick: Any) -> Tuple[float, float]:
                nonlocal vol, actual_limit_risk
                if cur_tick is None:
                    raise _OrderPrecheckRejected(f"Нет живой котировки MT5 для лимитного ордера {sym}")
                cur_bid = float(getattr(cur_tick, "bid", 0.0) or 0.0)
                cur_ask = float(getattr(cur_tick, "ask", 0.0) or 0.0)
                if not (math.isfinite(cur_bid) and math.isfinite(cur_ask) and cur_bid > 0.0 and cur_ask > 0.0 and cur_ask >= cur_bid):
                    raise _OrderPrecheckRejected(
                        f"Невалидные Bid/Ask MT5 для лимитного ордера {sym}: bid={cur_bid}, ask={cur_ask}"
                    )
                if is_long and lim_price >= cur_ask:
                    raise _OrderPrecheckRejected(f"BUY LIMIT {sym} ({lim_price}) >= текущего Ask ({cur_ask})")
                if (not is_long) and lim_price <= cur_bid:
                    raise _OrderPrecheckRejected(f"SELL LIMIT {sym} ({lim_price}) <= текущего Bid ({cur_bid})")

                # Pre-send проверка суммарного риска (SL + round-trip комиссия) с масштабированием объёма вниз
                probe_price_loss = self._calc_exact_loss_locked(
                    sym=sym,
                    sym_info=sym_info,
                    direction=direction.upper(),
                    entry_price=lim_price,
                    sl_price=sl_price,
                    lot_size=initial_vol,
                )
                if probe_price_loss is not None and math.isfinite(probe_price_loss) and probe_price_loss > 0.0:
                    fitted_vol, fitted_risk, _, _ = self._fit_volume_to_risk_budget_locked(
                        sym=sym,
                        sym_info=sym_info,
                        direction=direction.upper(),
                        exec_price=lim_price,
                        sl_price=sl_price,
                        max_vol=initial_vol,
                        risk_budget=risk_budget,
                        order_kind="LIMIT",
                    )
                    vol = fitted_vol
                    actual_limit_risk = round(fitted_risk, 2)
                    intent_meta["lot_size"] = vol
                    intent_meta["risk_amount"] = actual_limit_risk

                try:
                    self._validate_stops_and_margin(
                        sym,
                        sym_info,
                        order_type,
                        is_long,
                        lim_price,
                        sl_price,
                        tp_price,
                        vol,
                        bid=cur_bid,
                        ask=cur_ask,
                        is_pending=True,
                    )
                except ValueError as val_exc:
                    raise _OrderPrecheckRejected(str(val_exc)) from val_exc

                # Обязательный живой pre-trade гейт для лимиток: live_spread / |limit_price - sl_price| <= MAX_SPREAD_TO_SL_RATIO
                live_spread = cur_ask - cur_bid
                actual_sl_dist = abs(lim_price - sl_price)
                max_spread_ratio = float(getattr(config, "MAX_SPREAD_TO_SL_RATIO", 0.15))
                if actual_sl_dist <= 0.0 or not math.isfinite(actual_sl_dist):
                    raise _OrderPrecheckRejected(
                        f"LIVE_SPREAD_TO_SL_TOO_HIGH: некорректная дистанция до SL лимитки {sym} "
                        f"(limit_price={lim_price}, sl_price={sl_price})"
                    )
                if max_spread_ratio > 0.0 and (live_spread / actual_sl_dist) > max_spread_ratio + 1e-9:
                    raise _OrderPrecheckRejected(
                        f"LIVE_SPREAD_TO_SL_TOO_HIGH: живой спред {sym} превышает порог для лимитки "
                        f"(live_spread={live_spread:.6f}, sl_dist={actual_sl_dist:.6f}, "
                        f"ratio={live_spread / actual_sl_dist:.4f} > {max_spread_ratio:.2f})"
                    )
                latest_limit_tick["bid"] = cur_bid
                latest_limit_tick["ask"] = cur_ask
                intent_meta["actual_spread_pips"] = round(max(0.0, live_spread) / pip_sz, 4)
                return cur_bid, cur_ask

            try:
                _validate_limit_live_tick(tick)
            except _OrderPrecheckRejected as pre_exc:
                intent_meta["error"] = str(pre_exc)
                self.db.update_order_intent(intent_id, status="FAILED", updated_at=now, meta=intent_meta)
                raise RuntimeError(f"MT5 limit order отклонён при ревалидации {sym}: {pre_exc}") from pre_exc

            self._assert_account_identity()

            # Переводим UTC expiration в серверное время брокера MT5 и проверяем поддержку SYMBOL_EXPIRATION_SPECIFIED
            exp_mode = int(getattr(sym_info, "expiration_mode", 0) or 0)
            supports_specified = bool(exp_mode & getattr(self._mt5, "SYMBOL_EXPIRATION_SPECIFIED", 4))
            server_exp_epoch = int(exp_utc.timestamp()) + self._get_server_offset_sec()

            request: Dict[str, Any] = {
                "action": self._mt5.TRADE_ACTION_PENDING,
                "symbol": sym,
                "volume": vol,
                "type": order_type,
                "price": lim_price,
                "sl": sl_price,
                "tp": tp_price,
                "magic": self.magic_number,
                "comment": intent_comment,
                "type_time": self._mt5.ORDER_TIME_SPECIFIED if supports_specified else self._mt5.ORDER_TIME_GTC,
            }
            if supports_specified:
                request["expiration"] = server_exp_epoch

            def _refresh_limit_request(req_to_update: Dict[str, Any]) -> Dict[str, Any]:
                fresh_tick = self._mt5.symbol_info_tick(sym)
                _validate_limit_live_tick(fresh_tick)
                self.db.update_order_intent(
                    intent_id,
                    reserved_risk=float(actual_limit_risk),
                    updated_at=now,
                    meta=intent_meta,
                )
                updated = dict(req_to_update)
                updated["volume"] = vol
                return updated

            self.db.update_order_intent(
                intent_id,
                status="SUBMITTED",
                reserved_risk=float(actual_limit_risk),
                updated_at=now,
                meta=intent_meta,
            )
            placed_codes = (
                self._mt5.TRADE_RETCODE_DONE,
                getattr(self._mt5, "TRADE_RETCODE_PLACED", 10008),
            )
            ambiguous_reason: Optional[str] = None
            result = None
            try:
                result = self._send_with_retries(
                    request,
                    sym_info,
                    is_pending=True,
                    refresh_request_fn=_refresh_limit_request,
                )
            except _OrderPrecheckRejected as pre_exc:
                intent_meta["error"] = str(pre_exc)
                self.db.update_order_intent(intent_id, status="FAILED", updated_at=now, meta=intent_meta)
                raise RuntimeError(f"MT5 limit order отклонён при ревалидации {sym}: {pre_exc}") from pre_exc
            except Exception as send_exc:
                ambiguous_reason = f"исключение при отправке ({type(send_exc).__name__}: {send_exc})"
                intent_meta["error"] = str(send_exc)
                self.db.update_order_intent(intent_id, status="UNKNOWN", updated_at=now, meta=intent_meta)

            if ambiguous_reason is None:
                code = getattr(result, "retcode", None)
                if result is None or code in _AMBIGUOUS_RETCODES:
                    comment = getattr(result, "comment", self._mt5.last_error())
                    ambiguous_reason = f"retcode={code}, comment={comment}"
                    intent_meta["retcode"] = code
                    intent_meta["error"] = str(comment)
                    self.db.update_order_intent(intent_id, status="UNKNOWN", updated_at=now, meta=intent_meta)
                elif code not in placed_codes:
                    comment = getattr(result, "comment", self._mt5.last_error())
                    intent_meta["retcode"] = code
                    intent_meta["error"] = str(comment)
                    self.db.update_order_intent(intent_id, status="FAILED", updated_at=now, meta=intent_meta)
                    raise RuntimeError(f"MT5 limit order отклонен для {sym}: retcode={code}, comment={comment}")
                else:
                    mt5_order_ticket = int(result.order)

        if ambiguous_reason is not None:
            try:
                self.reconcile_state(now_utc=now)
            except Exception as rec_exc:
                logger.warning(f"[MT5Broker] Немедленная сверка intent={intent_id} не удалась: {rec_exc}")
            cur_intent = self.db.get_order_intent(intent_id)
            if cur_intent is not None and cur_intent.get("status") == "RECONCILED":
                rec_meta = cur_intent.get("meta") or {}
                rec_order_id = rec_meta.get("reconciled_order_id")
                if rec_order_id is not None:
                    order_row = self.db.get_order(int(rec_order_id))
                    if order_row is not None:
                        res_dict = dict(order_row)
                        res_dict.update({"order_id": int(rec_order_id), "order": order_row, "intent_id": intent_id})
                        return res_dict
            raise RuntimeError(
                f"Неопределённый исход MT5 limit order для {sym} (intent={intent_id}): {ambiguous_reason}. "
                "Intent переведён в UNKNOWN; повтор заблокирован до завершения сверки."
            )

        placed_spread_pips = round(max(0.0, latest_limit_tick["ask"] - latest_limit_tick["bid"]) / pip_sz, 4)
        est_limit_comm_usd = round(abs(float(vol)) * self._get_commission_per_lot_usd(sym), 2)
        full_meta = dict(meta or {})
        full_meta.update({
            "mt5_order_ticket": mt5_order_ticket,
            "broker_symbol": sym,
            "intent_id": intent_id,
            "planned_risk_usd": round(float(risk_amount), 2),
            "actual_risk_usd": round(float(actual_limit_risk), 2),
            "estimated_commission_usd": est_limit_comm_usd,
            "placed_spread_pips": placed_spread_pips,
        })

        with self.db.transaction():
            order_id = self.db.create_order(
                ticker=ticker,
                symbol=symbol,
                direction=direction.upper(),
                order_type="LIMIT",
                status="PENDING",
                entry_price=lim_price,
                stop_loss=sl_price,
                take_profit=tp_price,
                lot_size=vol,
                risk_amount=actual_limit_risk,
                risk_pips=risk_pips,
                spread_pips=spread_pips,
                created_at_utc=now,
                expires_at_utc=exp_utc,
                meta=full_meta,
            )
            self.db.update_order_intent(
                intent_id,
                status="CONFIRMED",
                mt5_order_ticket=mt5_order_ticket,
                updated_at=now,
            )
            order_row = self.db.get_order(order_id)

        logger.info(
            f"[MT5Broker] Выставлен {direction} LIMIT {sym} (ticket={mt5_order_ticket}, order_id={order_id}) "
            f"@ {lim_price:.{digits}f} | SL={sl_price:.{digits}f} | TP={tp_price:.{digits}f}"
        )
        res_dict = dict(order_row or {})
        res_dict.update({"order_id": order_id, "order": order_row})
        return res_dict

    def is_symbol_market_open(
        self,
        ticker: str,
        now_utc: Optional[Union[datetime, str]] = None,
    ) -> Tuple[bool, str]:
        """
        Проверяет, открыт ли рынок для данного инструмента:
        1) локальное расписание торговых сессий (is_instrument_session_open);
        2) серверный trade_mode символа в MT5 (SYMBOL_TRADE_MODE_DISABLED).
        """
        now = _to_utc_dt(now_utc)
        if not is_instrument_session_open(ticker, now):
            return False, f"Торговая сессия {ticker} закрыта (внебиржевой/ночной перерыв)"
        if self._connected and self._mt5 is not None:
            try:
                sym = self.resolve_symbol(ticker)
                if sym:
                    with self._ipc_lock:
                        sym_info = self._mt5.symbol_info(sym)
                    if sym_info is not None:
                        disabled = int(getattr(self._mt5, "SYMBOL_TRADE_MODE_DISABLED", 0))
                        mode = int(getattr(sym_info, "trade_mode", 4))
                        if mode == disabled:
                            return False, f"Символ {sym} в MT5 закрыт (SYMBOL_TRADE_MODE_DISABLED)"
            except Exception as exc:
                logger.debug(f"[MT5Broker] Проверка trade_mode для {ticker} пропущена: {exc}")
        return True, ""

    def cancel_order(self, order_id: int, reason: str, now_utc: Optional[Union[datetime, str]] = None) -> bool:
        self._ensure_connected()
        self.last_cancel_retcode = None
        now = _to_utc_dt(now_utc)
        order = self.db.get_order(order_id)
        if not order or order.get("status") != "PENDING":
            return False

        meta = order.get("meta") or {}
        mt5_ticket = int(meta.get("mt5_order_ticket") or 0)
        needs_reconcile = False
        if mt5_ticket > 0:
            with self._ipc_lock:
                self._assert_account_identity()
                existing = self._mt5.orders_get(ticket=mt5_ticket)
                if existing is None:
                    logger.error(f"[MT5Broker] Сбой IPC при проверке ордера #{mt5_ticket} — отмена в БД заблокирована.")
                    return False

                check_if_filled = False
                if len(existing) == 0:
                    check_if_filled = True
                else:
                    req = {"action": self._mt5.TRADE_ACTION_REMOVE, "order": mt5_ticket}
                    self._assert_account_identity()
                    res = self._mt5.order_send(req)
                    if res is None:
                        logger.error(
                            f"[MT5Broker] ОТКАЗ отмены ордера MT5 #{mt5_ticket}: "
                            f"retcode=None, comment={self._mt5.last_error()} (статус в БД сохранён PENDING!)"
                        )
                        return False
                    market_closed_code = int(
                        getattr(self._mt5, "TRADE_RETCODE_MARKET_CLOSED", TRADE_RETCODE_MARKET_CLOSED)
                    )
                    if res.retcode == self._mt5.TRADE_RETCODE_INVALID_ORDER:
                        check_if_filled = True
                    elif int(getattr(res, "retcode", 0) or 0) == market_closed_code:
                        self.last_cancel_retcode = market_closed_code
                        logger.info(
                            f"[MT5Broker] Отмена ордера MT5 #{mt5_ticket} отложена: рынок закрыт "
                            f"(retcode={market_closed_code}, comment={getattr(res, 'comment', '')})"
                        )
                        return False
                    elif res.retcode != self._mt5.TRADE_RETCODE_DONE:
                        self.last_cancel_retcode = int(getattr(res, "retcode", 0) or 0)
                        logger.error(
                            f"[MT5Broker] ОТКАЗ отмены ордера MT5 #{mt5_ticket}: "
                            f"retcode={getattr(res, 'retcode', None)}, comment={getattr(res, 'comment', self._mt5.last_error())} "
                            "(статус в БД сохранён PENDING!)"
                        )
                        return False

                if check_if_filled:
                    live_pos_raw = self._mt5.positions_get()
                    if live_pos_raw is None:
                        logger.error(
                            f"[MT5Broker] Сбой IPC (positions_get -> None) при проверке исполнения ордера #{mt5_ticket} — "
                            "статус в БД сохранён PENDING!"
                        )
                        return False
                    deals = self._get_deals_for_order(mt5_ticket, now=now)
                    deal_pos_ids = {
                        int(getattr(d, "position_id", 0) or 0)
                        for d in deals
                        if int(getattr(d, "position_id", 0) or 0) > 0
                    }
                    turned_into_position = False
                    for lp in live_pos_raw:
                        if hasattr(lp, "magic") and int(getattr(lp, "magic", 0) or 0) != self.magic_number:
                            continue
                        lp_ticket = int(getattr(lp, "ticket", 0) or 0)
                        lp_ident = self._extract_position_identifier(lp)
                        if (
                            lp_ticket == mt5_ticket
                            or lp_ident == mt5_ticket
                            or lp_ticket in deal_pos_ids
                            or lp_ident in deal_pos_ids
                        ):
                            turned_into_position = True
                            break
                    if turned_into_position or len(deals) > 0:
                        logger.warning(
                            f"[MT5Broker] Ордер MT5 #{mt5_ticket} (order_id={order_id}) уже исполнился в сделку/позицию — "
                            "НЕ помечаем CANCELLED, запускаем reconcile_state()!"
                        )
                        needs_reconcile = True

        if needs_reconcile:
            try:
                self.reconcile_state(now_utc=now)
            except Exception as exc:
                logger.warning(f"[MT5Broker] Ошибка reconcile_state() после обнаружения исполнения ордера #{mt5_ticket}: {exc}")
            return False

        status = "EXPIRED" if "EXPIRED" in reason.upper() else "CANCELLED"
        return self.db.update_order_status(order_id, status=status, cancel_reason=reason)

    def modify_position_sl(self, position_id: int, new_sl: float, breakeven_moved: bool = True) -> bool:
        self._ensure_connected()
        pos = self.db.get_position(position_id)
        if not pos or pos.get("status") != "OPEN":
            return False
        direction = str(pos.get("direction", "")).strip().upper()
        if direction not in ("LONG", "SHORT"):
            return False
        try:
            req_sl = float(new_sl)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(req_sl) or req_sl <= 0.0:
            return False

        meta = pos.get("meta") or {}
        sym = meta.get("broker_symbol") or self.resolve_symbol(pos["ticker"])
        if not sym:
            return False

        with self._ipc_lock:
            self._assert_account_identity()
            try:
                live_lp, resolved_ticket, _ = self._find_live_position_for_db_pos(pos, sym)
            except RuntimeError as exc:
                logger.warning(f"[MT5Broker] modify_position_sl(#{position_id}) отклонён: {exc}")
                return False
            mt5_ticket = int(live_lp.ticket) if live_lp is not None else int(resolved_ticket)
            if mt5_ticket <= 0:
                return False
            sym_info = self._mt5.symbol_info(sym)
            tick = self._mt5.symbol_info_tick(sym)
            if sym_info is None or tick is None:
                logger.warning(f"[MT5Broker] modify_position_sl(#{position_id}) отклонён: нет symbol_info/tick для {sym}")
                return False

            bid = float(getattr(tick, "bid", 0.0) or 0.0)
            ask = float(getattr(tick, "ask", 0.0) or 0.0)
            if not (math.isfinite(bid) and math.isfinite(ask) and bid > 0.0 and ask > 0.0 and ask >= bid):
                logger.warning(
                    f"[MT5Broker] modify_position_sl(#{position_id}) отклонён: невалидные Bid/Ask ({bid}/{ask}) для {sym}"
                )
                return False

            sl_val = _round_to_tick(req_sl, sym_info)
            raw_tp = pos.get("take_profit")
            if (raw_tp is None or float(raw_tp) <= 0.0) and live_lp is not None:
                live_tp = float(getattr(live_lp, "tp", 0.0) or 0.0)
                raw_tp = live_tp if live_tp > 0.0 else 0.0
            tp_val = _round_to_tick(float(raw_tp), sym_info) if (raw_tp is not None and float(raw_tp) > 0.0) else 0.0

            point = float(getattr(sym_info, "point", 0.0) or 0.0)
            stops_lvl = int(getattr(sym_info, "trade_stops_level", 0) or 0)
            freeze_lvl = int(getattr(sym_info, "trade_freeze_level", 0) or 0)
            min_dist = max(stops_lvl, freeze_lvl) * point

            is_long = direction == "LONG"
            if is_long:
                if sl_val >= bid:
                    logger.warning(
                        f"[MT5Broker] modify_position_sl(#{position_id}, LONG {sym}) отклонён до order_send: "
                        f"SL={sl_val} >= Bid={bid}"
                    )
                    return False
                if min_dist > 0.0 and (bid - sl_val) < min_dist - 1e-12:
                    logger.warning(
                        f"[MT5Broker] modify_position_sl(#{position_id}, LONG {sym}) отклонён до order_send: "
                        f"Bid-SL={bid - sl_val:.6f} < min_dist={min_dist:.6f} "
                        f"(stops={stops_lvl}, freeze={freeze_lvl})"
                    )
                    return False
                if tp_val > 0.0 and sl_val >= tp_val:
                    logger.warning(
                        f"[MT5Broker] modify_position_sl(#{position_id}, LONG {sym}) отклонён до order_send: "
                        f"SL={sl_val} >= TP={tp_val}"
                    )
                    return False
            else:
                if sl_val <= ask:
                    logger.warning(
                        f"[MT5Broker] modify_position_sl(#{position_id}, SHORT {sym}) отклонён до order_send: "
                        f"SL={sl_val} <= Ask={ask}"
                    )
                    return False
                if min_dist > 0.0 and (sl_val - ask) < min_dist - 1e-12:
                    logger.warning(
                        f"[MT5Broker] modify_position_sl(#{position_id}, SHORT {sym}) отклонён до order_send: "
                        f"SL-Ask={sl_val - ask:.6f} < min_dist={min_dist:.6f} "
                        f"(stops={stops_lvl}, freeze={freeze_lvl})"
                    )
                    return False
                if tp_val > 0.0 and sl_val <= tp_val:
                    logger.warning(
                        f"[MT5Broker] modify_position_sl(#{position_id}, SHORT {sym}) отклонён до order_send: "
                        f"SL={sl_val} <= TP={tp_val}"
                    )
                    return False

            req = {
                "action": self._mt5.TRADE_ACTION_SLTP,
                "position": mt5_ticket,
                "symbol": sym,
                "sl": sl_val,
                "tp": tp_val,
            }
            self._assert_account_identity()
            res = self._mt5.order_send(req)
            if res is None or res.retcode != self._mt5.TRADE_RETCODE_DONE:
                logger.warning(
                    f"[MT5Broker] Не удалось изменить SL позиции MT5 #{mt5_ticket}: "
                    f"retcode={getattr(res, 'retcode', None)}, comment={getattr(res, 'comment', self._mt5.last_error())}"
                )
                return False
        return self.db.update_position_sl(position_id, new_sl=sl_val, breakeven_moved=breakeven_moved)

    def close_position(
        self,
        position_id: int,
        exit_price: float,
        exit_reason: str,
        now_utc: Optional[Union[datetime, str]] = None,
    ) -> Dict[str, Any]:
        self._ensure_connected()
        now = _to_utc_dt(now_utc)
        pos = self.db.get_position(position_id)
        if not pos:
            raise ValueError(f"Position {position_id} not found")
        if pos.get("status") != "OPEN":
            raise ValueError(f"Position {position_id} is already {pos.get('status')}")

        meta = pos.get("meta") or {}
        sym = meta.get("broker_symbol") or self.resolve_symbol(pos["ticker"])
        if not sym:
            raise RuntimeError(
                f"Символ {pos['ticker']} не найден в MT5 — закрытие позиции #{position_id} в БД заблокировано."
            )

        actual_exit = float(exit_price)
        real_net_usd: Optional[float] = None
        total_commission = 0.0
        total_swap = 0.0

        with self._ipc_lock:
            self._assert_account_identity()
            lp, resolved_ticket, resolved_ident = self._find_live_position_for_db_pos(pos, sym)
            was_live = lp is not None

            if lp is not None:
                close_ticket = int(lp.ticket)
                sym_info = self._mt5.symbol_info(sym)
                if sym_info is not None:
                    disabled_mode = int(getattr(self._mt5, "SYMBOL_TRADE_MODE_DISABLED", 0))
                    if int(getattr(sym_info, "trade_mode", 4)) == disabled_mode:
                        raise MarketClosedError(
                            f"MT5 рынок закрыт для {sym} #{close_ticket}: SYMBOL_TRADE_MODE_DISABLED",
                            retcode=TRADE_RETCODE_MARKET_CLOSED,
                            symbol=sym,
                        )
                tick = self._mt5.symbol_info_tick(sym)
                if sym_info is None or tick is None or tick.bid <= 0 or tick.ask <= 0:
                    raise RuntimeError(f"Нет живой котировки MT5 для закрытия {sym} #{close_ticket}")

                requested_vol = float(lp.volume)
                is_long = pos["direction"].upper() == "LONG"
                close_type = self._mt5.ORDER_TYPE_SELL if is_long else self._mt5.ORDER_TYPE_BUY
                close_px = _round_to_tick(float(tick.bid if is_long else tick.ask), sym_info)
                req = {
                    "action": self._mt5.TRADE_ACTION_DEAL,
                    "position": close_ticket,
                    "symbol": sym,
                    "volume": requested_vol,
                    "type": close_type,
                    "price": close_px,
                    "deviation": self.deviation,
                    "magic": self.magic_number,
                    "comment": f"Qweser_{exit_reason}"[:31],
                    "type_time": self._mt5.ORDER_TIME_GTC,
                }

                def _refresh_close_px() -> Optional[float]:
                    t = self._mt5.symbol_info_tick(sym)
                    if t is None or t.bid <= 0 or t.ask <= 0:
                        return None
                    return _round_to_tick(float(t.bid if is_long else t.ask), sym_info)

                res = self._send_with_retries(req, sym_info, is_pending=False, refresh_price_fn=_refresh_close_px)
                done_partial_code = int(getattr(self._mt5, "TRADE_RETCODE_DONE_PARTIAL", 10010))
                market_closed_code = int(
                    getattr(self._mt5, "TRADE_RETCODE_MARKET_CLOSED", TRADE_RETCODE_MARKET_CLOSED)
                )
                done_codes = (self._mt5.TRADE_RETCODE_DONE, done_partial_code)
                if res is not None and int(getattr(res, "retcode", 0) or 0) == market_closed_code:
                    comment = getattr(res, "comment", self._mt5.last_error())
                    raise MarketClosedError(
                        f"MT5 рынок закрыт при закрытии позиции #{close_ticket} ({sym}): "
                        f"retcode={market_closed_code}, comment={comment}",
                        retcode=market_closed_code,
                        symbol=sym,
                    )
                if res is None or res.retcode not in done_codes:
                    code = getattr(res, "retcode", None)
                    comment = getattr(res, "comment", self._mt5.last_error())
                    raise RuntimeError(
                        f"MT5 ОТКЛОНИЛ закрытие позиции #{close_ticket} ({sym}): retcode={code}, comment={comment} "
                        "(позиция остаётся OPEN в БД!)"
                    )
                if getattr(res, "price", 0.0) > 0:
                    actual_exit = float(res.price)

                # Проверяем частичное закрытие: приоритетно по свежему positions_get, с фолбэком old_volume - filled_volume
                vmin = float(getattr(sym_info, "volume_min", 0.01) or 0.01)
                vstep = float(getattr(sym_info, "volume_step", 0.01) or 0.01)
                vol_decimals = max(0, len(f"{vstep:.8f}".rstrip("0").split(".")[-1]))
                vol_tol = max(1e-8, min(vmin, vstep) * 0.5)

                retcode_partial = int(res.retcode) == done_partial_code
                raw_res_vol = getattr(res, "volume", None)
                has_res_vol = raw_res_vol is not None and math.isfinite(float(raw_res_vol))
                res_vol = float(raw_res_vol) if has_res_vol else requested_vol

                fresh_lp, lookup_ok = self._find_live_position_after_close(sym, close_ticket, resolved_ident)
                if fresh_lp is not None:
                    remaining_vol = round(max(0.0, float(getattr(fresh_lp, "volume", 0.0) or 0.0)), vol_decimals)
                    filled_vol = round(max(0.0, requested_vol - remaining_vol), vol_decimals)
                    if filled_vol <= 0.0 and has_res_vol and res_vol > 0.0:
                        filled_vol = round(min(requested_vol, res_vol), vol_decimals)
                elif lookup_ok:
                    remaining_vol = 0.0
                    filled_vol = requested_vol
                else:
                    partial_by_vol = has_res_vol and res_vol >= 0.0 and (res_vol < requested_vol - vol_tol)
                    if retcode_partial or partial_by_vol:
                        eff_filled = res_vol if (has_res_vol and res_vol >= 0.0) else 0.0
                        remaining_vol = round(max(0.0, requested_vol - eff_filled), vol_decimals)
                        filled_vol = round(max(0.0, eff_filled), vol_decimals)
                    else:
                        remaining_vol = 0.0
                        filled_vol = requested_vol

                if remaining_vol >= vol_tol:
                    live_ticket = int(getattr(fresh_lp, "ticket", close_ticket) or close_ticket) if fresh_lp is not None else close_ticket
                    live_ident = (
                        self._extract_position_identifier(fresh_lp)
                        if fresh_lp is not None
                        else resolved_ident
                    )
                    base_lot = float(pos.get("lot_size") or 0.0)
                    if base_lot <= 0.0:
                        base_lot = requested_vol
                    old_risk = float(pos.get("risk_amount") or 0.0)
                    if old_risk > 0.0 and base_lot > 0.0:
                        remaining_risk = max(0.01, round(old_risk * (remaining_vol / base_lot), 2))
                    else:
                        sl_ref = float(pos.get("current_sl") or pos.get("initial_sl") or 0.0)
                        remaining_risk = self._estimate_risk_amount_usd(sym, float(pos["entry_price"]), sl_ref, remaining_vol)

                    updated_meta = dict(meta)
                    updated_meta.update({
                        "mt5_ticket": live_ticket,
                        "mt5_position_identifier": live_ident,
                        "broker_symbol": sym,
                        "partial_close": True,
                        "last_partial_close_at_utc": now.isoformat(),
                        "last_partial_close_reason": exit_reason,
                        "last_partial_close_filled_volume": filled_vol,
                        "last_partial_close_remaining_volume": remaining_vol,
                    })
                    with self.db.transaction():
                        self.db.sync_position_from_broker(
                            position_id,
                            lot_size=remaining_vol,
                            risk_amount=remaining_risk,
                            meta=updated_meta,
                        )
                        updated_pos = self.db.get_position(position_id)

                    logger.warning(
                        f"[MT5Broker] Частичное закрытие позиции #{position_id} ({sym}, ticket={live_ticket}): "
                        f"закрыто {filled_vol} из {requested_vol} лота, остаток {remaining_vol} лота "
                        f"(risk=${remaining_risk:.2f}), позиция остаётся OPEN!"
                    )
                    res_dict = dict(updated_pos or {})
                    res_dict.update({
                        "position_id": position_id,
                        "status": "OPEN",
                        "closed": False,
                        "partial_close": True,
                        "requested_volume": requested_vol,
                        "filled_volume": filled_vol,
                        "remaining_volume": remaining_vol,
                        "lot_size": remaining_vol,
                        "risk_amount": remaining_risk,
                        "exit_price": actual_exit,
                        "exit_reason": exit_reason,
                        "position": updated_pos,
                    })
                    return res_dict

            # Читаем фактический PnL + комиссию + своп из истории сделок MT5 по POSITION_IDENTIFIER
            try:
                deals = self._get_deals_for_position(resolved_ident, fallback_ticket=resolved_ticket, now=now)
            except Exception as post_exc:
                logger.warning(
                    "[MT5Broker] Post-close чтение истории сделок для позиции #%s (%s, ident=%s) "
                    "завершилось ошибкой: %s. Используем расчёт PnL по цене закрытия.",
                    position_id,
                    sym,
                    resolved_ident,
                    post_exc,
                )
                deals = []
            if deals:
                out_deals = [d for d in deals if int(getattr(d, "entry", -1)) in (1, 2)]
                if out_deals and not was_live:
                    actual_exit = float(out_deals[-1].price)
                total_commission = round(sum(float(getattr(d, "commission", 0.0) or 0.0) for d in deals), 2)
                total_swap = round(sum(float(getattr(d, "swap", 0.0) or 0.0) for d in deals), 2)
                real_net_usd = round(sum(
                    float(getattr(d, "profit", 0.0) or 0.0)
                    + float(getattr(d, "commission", 0.0) or 0.0)
                    + float(getattr(d, "swap", 0.0) or 0.0)
                    for d in deals
                ), 2)

        entry = float(pos["entry_price"])
        is_long = pos["direction"].upper() == "LONG"
        diff = (actual_exit - entry) if is_long else (entry - actual_exit)
        pip = _pip_size(pos["ticker"])
        pnl_pips = round(diff / pip, 2)
        init_risk_px = abs(entry - float(pos["initial_sl"]))
        risk_amt = float(pos.get("risk_amount") or 0.0)

        if real_net_usd is not None:
            pnl_usd = real_net_usd
            pnl_r = round(pnl_usd / risk_amt, 4) if risk_amt > 1e-6 else (
                round(diff / init_risk_px, 4) if init_risk_px > 1e-12 else 0.0
            )
        else:
            pnl_r = round(diff / init_risk_px, 4) if init_risk_px > 1e-12 else 0.0
            pnl_usd = round(pnl_r * risk_amt, 2)

        with self._ipc_lock:
            self._assert_account_identity()
            with self.db.transaction():
                closed_ok = self.db.close_position(
                    pos_id=position_id,
                    exit_price=actual_exit,
                    exit_reason=exit_reason,
                    pnl_pips=pnl_pips,
                    pnl_r=pnl_r,
                    pnl_usd=pnl_usd,
                    commission=total_commission,
                    swap=total_swap,
                    closed_at_utc=now,
                )
                if not closed_ok:
                    raise RuntimeError(f"Position {position_id} could not be marked CLOSED (already closed?)")
                updated_account = self._update_account_after_close_locked(pnl_usd, now)
                closed_pos = self.db.get_position(position_id)
        self._cached_unrealized_pnl_by_pos_id.pop(int(position_id), None)

        res_dict = dict(closed_pos or {})
        res_dict.update({
            "position_id": position_id,
            "status": "CLOSED",
            "closed": True,
            "partial_close": False,
            "remaining_volume": 0.0,
            "exit_price": actual_exit,
            "exit_reason": exit_reason,
            "pnl_pips": pnl_pips,
            "pnl_r": pnl_r,
            "pnl_usd": pnl_usd,
            "commission": total_commission,
            "swap": total_swap,
            "balance": updated_account["balance"],
            "daily_pnl": updated_account["daily_pnl"],
            "consecutive_losses": updated_account["consecutive_losses"],
            "position": closed_pos,
            "account": updated_account,
        })
        return res_dict

    @staticmethod
    def _compute_live_position_unrealized_pnl(lp: Any) -> Optional[float]:
        """Безопасно вычисляет плавающий PnL (profit + swap) живой MT5-позиции (S2 / T13)."""
        raw_profit = getattr(lp, "profit", None)
        if raw_profit is None or isinstance(raw_profit, bool):
            return None
        if type(raw_profit).__module__.startswith("unittest.mock"):
            return None
        try:
            profit = float(raw_profit)
            if not math.isfinite(profit):
                return None
        except (TypeError, ValueError):
            return None

        raw_swap = getattr(lp, "swap", 0.0)
        swap = 0.0
        if raw_swap is not None and not isinstance(raw_swap, bool) and not type(raw_swap).__module__.startswith("unittest.mock"):
            try:
                parsed_swap = float(raw_swap)
                if math.isfinite(parsed_swap):
                    swap = parsed_swap
            except (TypeError, ValueError):
                swap = 0.0

        total = profit + swap
        return round(total, 6) if math.isfinite(total) else None

    def get_open_positions(self) -> List[Dict[str, Any]]:
        positions = self.db.get_open_positions()
        if not positions:
            return []

        live_by_ident: Dict[int, float] = {}
        live_by_ticket: Dict[int, float] = {}
        live_meta_by_key: Dict[int, Dict[str, Any]] = {}
        if self._connected and getattr(self, "_mt5", None) is not None:
            try:
                with self._ipc_lock:
                    live_raw = self._mt5.positions_get()
                if live_raw is not None:
                    if not hasattr(self, "_cached_live_positions") or not isinstance(self._cached_live_positions, dict):
                        self._cached_live_positions = {}
                    for lp in live_raw:
                        if int(getattr(lp, "magic", 0) or 0) != self.magic_number:
                            continue
                        lp_ticket = int(getattr(lp, "ticket", 0) or 0)
                        lp_ident = self._extract_position_identifier(lp)
                        cache_entry = self._build_live_position_cache_entry(lp)
                        if lp_ticket > 0:
                            live_meta_by_key[lp_ticket] = cache_entry
                            self._cached_live_positions[lp_ticket] = cache_entry
                        if lp_ident > 0:
                            live_meta_by_key[lp_ident] = cache_entry
                            self._cached_live_positions[lp_ident] = cache_entry
                        upnl = self._compute_live_position_unrealized_pnl(lp)
                        if upnl is None:
                            continue
                        if lp_ticket > 0:
                            live_by_ticket[lp_ticket] = upnl
                        if lp_ident > 0:
                            live_by_ident[lp_ident] = upnl
            except Exception as exc:
                logger.debug(f"[MT5Broker] get_open_positions: фолбэк на кешированный unrealized_pnl ({exc})")

        cached_live_map = self.get_cached_live_positions()
        enriched: List[Dict[str, Any]] = []
        for pos in positions:
            item = dict(pos)
            meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
            pos_id = int(item.get("id") or 0)
            mt5_ident = int(meta.get("mt5_position_identifier") or 0)
            mt5_ticket = int(meta.get("mt5_ticket") or 0)

            upnl: Optional[float] = None
            if mt5_ident > 0 and mt5_ident in live_by_ident:
                upnl = live_by_ident[mt5_ident]
            elif mt5_ticket > 0 and mt5_ticket in live_by_ident:
                upnl = live_by_ident[mt5_ticket]
            elif mt5_ticket > 0 and mt5_ticket in live_by_ticket:
                upnl = live_by_ticket[mt5_ticket]
            elif pos_id > 0 and pos_id in self._cached_unrealized_pnl_by_pos_id:
                upnl = self._cached_unrealized_pnl_by_pos_id[pos_id]
            elif mt5_ident > 0 and mt5_ident in self._cached_unrealized_pnl_by_ident:
                upnl = self._cached_unrealized_pnl_by_ident[mt5_ident]
            elif mt5_ticket > 0 and mt5_ticket in self._cached_unrealized_pnl_by_ticket:
                upnl = self._cached_unrealized_pnl_by_ticket[mt5_ticket]

            if upnl is not None:
                item["unrealized_pnl"] = upnl
                if pos_id > 0:
                    self._cached_unrealized_pnl_by_pos_id[pos_id] = upnl

            live_extra = (
                live_meta_by_key.get(mt5_ident)
                or live_meta_by_key.get(mt5_ticket)
                or cached_live_map.get(mt5_ident)
                or cached_live_map.get(mt5_ticket)
            )
            if isinstance(live_extra, dict):
                if live_extra.get("current_price") is not None:
                    item["current_price"] = live_extra["current_price"]
                if live_extra.get("swap") is not None:
                    item["swap"] = live_extra["swap"]
                if live_extra.get("commission") is not None:
                    item["commission"] = live_extra["commission"]
            enriched.append(item)
        return enriched

    def get_pending_orders(self) -> List[Dict[str, Any]]:
        return self.db.get_pending_orders()
