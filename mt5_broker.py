import json
import logging
import math
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple, Union

import config
from broker import BaseBroker
from data_provider import DataProvider
from market_regime import strip_broker_suffix
from storage import TradeDatabase

logger = logging.getLogger("MT5Broker")

from mt5_bridge import get_mt5_module, is_mt5_bridge_mode, reset_mt5_bridge


_TRANSIENT_RETCODES = frozenset({
    10004,  # TRADE_RETCODE_REQUOTE
    10012,  # TRADE_RETCODE_TIMEOUT
    10020,  # TRADE_RETCODE_PRICE_CHANGED
    10021,  # TRADE_RETCODE_PRICE_OFF
    10031,  # TRADE_RETCODE_CONNECTION
})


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
    ):
        self.bridge_host = bridge_host
        self.bridge_port = bridge_port
        self.allow_live = bool(allow_live)
        self.dual_demo = bool(dual_demo) or is_dual_demo_env_enabled()

        # Немедленная проверка двухключевой защиты Live и безусловного запрета Live в Dual-Demo
        validate_live_trading_guard(allow_live=self.allow_live, dual_demo=self.dual_demo)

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
        self._server_utc_offset_hours: Optional[float] = None
        self.last_reconcile_ok: bool = True
        self.last_reconcile_error: Optional[str] = None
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
        with config.MT5_IPC_LOCK:
            try:
                term = self._mt5.terminal_info() if self._mt5 is not None else None
                acc = self._mt5.account_info() if term is not None else None
            except Exception as exc:
                logger.warning("[MT5Broker] Ошибка проверки соединения MT5 (%s) — сброс моста...", exc)
                if is_mt5_bridge_mode(bridge_host=self.bridge_host):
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
        with config.MT5_IPC_LOCK:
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
        with config.MT5_IPC_LOCK:
            if self._connected and self._mt5 is not None:
                self._mt5.shutdown()
                self._connected = False

    def _build_symbol_cache(self) -> None:
        symbols = self._mt5.symbols_get()
        if not symbols:
            return
        self._all_broker_symbols = [s.name for s in symbols]
        self._symbol_map = {}

    def resolve_symbol(self, ticker: str) -> Optional[str]:
        """Сопоставляет тикер ('EURUSD=X' / 'EUR/USD' / 'XAUUSD' / 'US500') с торгуемым символом MT5."""
        base = _normalize_ticker_base(ticker)
        if not base:
            return None

        with config.MT5_IPC_LOCK:
            if base in self._symbol_map:
                return self._symbol_map[base]

            if not self._all_broker_symbols:
                self._build_symbol_cache()

            trade_mode_full = getattr(self._mt5, "SYMBOL_TRADE_MODE_FULL", 4)
            trade_mode_disabled = getattr(self._mt5, "SYMBOL_TRADE_MODE_DISABLED", 0)

            def _trade_priority(sym_name: str) -> int:
                info = self._mt5.symbol_info(sym_name)
                if info is None:
                    return -1
                mode = int(getattr(info, "trade_mode", trade_mode_full))
                if mode == trade_mode_disabled:
                    return -1
                return 2 if mode == trade_mode_full else 1

            # 1. Точное совпадение
            for name in self._all_broker_symbols:
                if name.upper() == base:
                    if _trade_priority(name) > 0 and self._mt5.symbol_select(name, True):
                        self._symbol_map[base] = name
                        return name

            # 2. Совпадение с суффиксом брокера (исключая коллизию цифр вроде US30 -> US300)
            scored: List[Tuple[int, int, str]] = []
            for name in self._all_broker_symbols:
                nu = name.upper()
                if not nu.startswith(base) or len(nu) > len(base) + 6:
                    continue
                tail = nu[len(base):]
                if tail and base[-1].isdigit() and tail[0].isdigit():
                    continue
                prio = _trade_priority(name)
                if prio > 0:
                    scored.append((-prio, len(name), name))

            if scored:
                scored.sort()
                for _, _, chosen in scored:
                    if self._mt5.symbol_select(chosen, True):
                        self._symbol_map[base] = chosen
                        return chosen
        return None

    def get_symbol_risk_specs(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Возвращает живые параметры MT5 symbol_info для точного расчёта лота в RiskManager."""
        try:
            self._ensure_connected()
            sym = self.resolve_symbol(ticker)
            if not sym:
                return None
            with config.MT5_IPC_LOCK:
                info = self._mt5.symbol_info(sym)
                acc = self._mt5.account_info()
            if info is None:
                return None
            return {
                "broker_symbol": sym,
                "tick_value": float(getattr(info, "trade_tick_value", 0.0) or 0.0),
                "tick_size": float(getattr(info, "trade_tick_size", 0.0) or 0.0),
                "contract_size": float(getattr(info, "trade_contract_size", 0.0) or 0.0),
                "volume_min": float(getattr(info, "volume_min", 0.01) or 0.01),
                "volume_max": float(getattr(info, "volume_max", 50.0) or 50.0),
                "volume_step": float(getattr(info, "volume_step", 0.01) or 0.01),
                "digits": int(getattr(info, "digits", 5) or 5),
                "account_currency": str(getattr(acc, "currency", "USD")) if acc is not None else "USD",
            }
        except Exception as exc:
            logger.warning(f"[MT5Broker] Не удалось получить risk specs для {ticker}: {exc}")
            return None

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
    ) -> None:
        """Проверяет геометрию SL/TP, минимальную дистанцию stops_level/freeze_level и свободную маржу."""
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

        point = float(getattr(sym_info, "point", 0.0) or 0.0)
        stops_lvl = int(getattr(sym_info, "trade_stops_level", 0) or 0)
        freeze_lvl = int(getattr(sym_info, "trade_freeze_level", 0) or 0)
        min_dist = max(stops_lvl, freeze_lvl) * point
        if min_dist > 0.0:
            if abs(exec_price - sl_price) < min_dist - 1e-12:
                raise ValueError(f"SL слишком близко к цене для {sym}: dist={abs(exec_price - sl_price):.6f} < min={min_dist:.6f}")
            if abs(tp_price - exec_price) < min_dist - 1e-12:
                raise ValueError(f"TP слишком близко к цене для {sym}: dist={abs(tp_price - exec_price):.6f} < min={min_dist:.6f}")

        # Проверка свободной маржи
        acc = self._mt5.account_info()
        if acc is not None:
            margin_req = self._mt5.order_calc_margin(order_type, sym, vol, exec_price)
            if margin_req is not None and margin_req > float(acc.margin_free):
                raise ValueError(
                    f"Недостаточно свободной маржи для {sym} ({vol} lot): "
                    f"требуется {margin_req:.2f}, свободно {float(acc.margin_free):.2f}"
                )

    def _send_with_retries(
        self,
        request: Dict[str, Any],
        sym_info: Any,
        is_pending: bool = False,
        refresh_price_fn: Optional[Any] = None,
    ) -> Any:
        """Отправляет order_send с fallback по filling_mode (10030) и ретраями транзиентных ошибок."""
        invalid_fill = getattr(self._mt5, "TRADE_RETCODE_INVALID_FILL", 10030)
        done_codes = (
            self._mt5.TRADE_RETCODE_DONE,
            getattr(self._mt5, "TRADE_RETCODE_DONE_PARTIAL", 10010),
        )
        filling_modes = self._candidate_filling_modes(sym_info, is_pending=is_pending)

        last_res = None
        for attempt in range(self.max_order_retries):
            for fmode in filling_modes:
                req = dict(request)
                req["type_filling"] = fmode
                if refresh_price_fn is not None and attempt > 0:
                    fresh_px = refresh_price_fn()
                    if fresh_px is not None:
                        req["price"] = fresh_px

                self._assert_account_identity()
                res = self._mt5.order_send(req)
                last_res = res
                if res is not None and res.retcode in done_codes:
                    return res
                if res is not None and res.retcode == invalid_fill:
                    continue
                break

            code = getattr(last_res, "retcode", None)
            if code in _TRANSIENT_RETCODES and attempt + 1 < self.max_order_retries:
                time.sleep(0.4 * (attempt + 1))
                continue
            break

        return last_res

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
        """Оценивает денежный риск (USD) по серверным спецификациям символа; возвращает 0.0, если оценить нельзя."""
        if entry_price <= 0.0 or stop_loss <= 0.0 or volume <= 0.0:
            return 0.0
        if not (math.isfinite(entry_price) and math.isfinite(stop_loss) and math.isfinite(volume)):
            return 0.0
        sym_info = self._mt5.symbol_info(broker_symbol)
        if sym_info is None:
            return 0.0
        tick_size = float(getattr(sym_info, "trade_tick_size", 0.0) or 0.0)
        tick_val = float(getattr(sym_info, "trade_tick_value", 0.0) or 0.0)
        if tick_size > 0.0 and tick_val > 0.0 and math.isfinite(tick_size) and math.isfinite(tick_val):
            ticks = abs(float(entry_price) - float(stop_loss)) / tick_size
            risk_usd = round(ticks * tick_val * float(volume), 2)
            return risk_usd if risk_usd > 0.0 and math.isfinite(risk_usd) else 0.0
        return 0.0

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
        date_from = (ref_now - timedelta(days=7)).replace(tzinfo=None)
        date_to = (ref_now + timedelta(days=1)).replace(tzinfo=None)
        try:
            raw_range = self._mt5.history_deals_get(date_from, date_to)
        except TypeError:
            raw_range = None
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
        date_from = (ref_now - timedelta(days=30)).replace(tzinfo=None)
        date_to = (ref_now + timedelta(days=1)).replace(tzinfo=None)
        try:
            raw_range = self._mt5.history_deals_get(date_from, date_to)
        except TypeError:
            raw_range = None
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
        deals = self._get_deals_for_order(order_ticket, deal_ticket=deal_ticket, now=now)
        if deals:
            pos_identifier = int(getattr(deals[0], "position_id", 0) or 0)

        live_raw = None
        if broker_symbol:
            live_raw = self._mt5.positions_get(symbol=broker_symbol)
        if not live_raw:
            live_raw = self._mt5.positions_get()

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

        fallback_id = pos_identifier if pos_identifier > 0 else order_ticket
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

    def _get_server_offset_sec(self) -> int:
        if self._server_utc_offset_hours is None:
            self._server_utc_offset_hours = self._data_helper.detect_mt5_server_utc_offset_hours(self._mt5)
        return int(round(float(self._server_utc_offset_hours or 0.0) * 3600))

    def get_account_info(self) -> Dict[str, Any]:
        self._ensure_connected()
        with config.MT5_IPC_LOCK:
            acc = self._assert_account_identity()
        state = self.db.get_account_state()
        if acc is not None:
            balance = float(acc.balance)
            equity = float(acc.equity)
            self.db.update_account_state(balance=balance)
            state["balance"] = balance
            state["equity"] = equity
            state["currency"] = acc.currency
            state["login"] = acc.login
            state["server"] = acc.server
            state["is_demo"] = (acc.trade_mode == self._mt5.ACCOUNT_TRADE_MODE_DEMO)
        else:
            state.setdefault("equity", float(state.get("balance", 0.0)))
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
            with config.MT5_IPC_LOCK:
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

        with config.MT5_IPC_LOCK:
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
                    meta["mt5_ticket"] = live_ticket
                    meta["mt5_position_identifier"] = pos_ident
                    with self.db.transaction():
                        self.db.update_order_status(order["id"], status="FILLED", filled_at_utc=now)
                        pos_id = self.db.create_position(
                            order_id=order["id"],
                            ticker=order["ticker"],
                            symbol=order["symbol"],
                            direction=order["direction"],
                            entry_price=fill_px,
                            initial_sl=float(order["stop_loss"]),
                            current_sl=float(matched_pos.sl) if float(matched_pos.sl) > 0 else float(order["stop_loss"]),
                            take_profit=float(matched_pos.tp) if float(matched_pos.tp) > 0 else float(order["take_profit"]),
                            lot_size=actual_vol,
                            risk_amount=float(order["risk_amount"]),
                            risk_pips=float(order["risk_pips"]),
                            spread_pips=float(order.get("spread_pips") or 0.0),
                            opened_at_utc=now,
                            meta=meta,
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
                            "data": {"position_id": pos_id, "exit_price": exit_px, "exit_reason": "SERVER_CLOSED", "pnl": net_usd, "pnl_r": pnl_r},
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
                out_deals = [d for d in pos_deals if int(getattr(d, "entry", -1)) in (1, 2)]  # DEAL_ENTRY_OUT / INOUT
                if out_deals:
                    exit_px = float(out_deals[-1].price)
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
                else:
                    raw_curr_sl = float(pos.get("current_sl") or 0.0)
                    exit_px = raw_curr_sl if raw_curr_sl > 0.0 else float(pos["entry_price"])
                    exit_reason = "SERVER_CLOSED"
                    net_usd = None

                entry_px = float(pos["entry_price"])
                is_long = str(pos["direction"]).upper() == "LONG"
                diff = (exit_px - entry_px) if is_long else (entry_px - exit_px)
                pip = _pip_size(pos["ticker"])
                pnl_pips = round(diff / pip, 2)
                raw_init_sl = float(pos.get("initial_sl") or 0.0)
                init_risk_px = abs(entry_px - raw_init_sl) if raw_init_sl > 0.0 else 0.0
                if net_usd is not None and float(pos.get("risk_amount") or 0.0) > 1e-6:
                    pnl_usd = net_usd
                    pnl_r = round(pnl_usd / float(pos["risk_amount"]), 4)
                else:
                    pnl_r = round(diff / init_risk_px, 4) if init_risk_px > 1e-12 else 0.0
                    pnl_usd = round(pnl_r * float(pos.get("risk_amount") or 0.0), 2)

                with self.db.transaction():
                    self.db.close_position(
                        pos_id=pos["id"],
                        exit_price=exit_px,
                        exit_reason=exit_reason,
                        pnl_pips=pnl_pips,
                        pnl_r=pnl_r,
                        pnl_usd=pnl_usd,
                        closed_at_utc=now,
                    )
                    self._update_account_after_close_locked(pnl_usd, now)

                msg = (
                    f"[MT5 SYNC] Позиция {pos['direction']} {pos['symbol']} (#{pos['id']}, ticket={mt5_ticket}) "
                    f"закрыта сервером ({exit_reason}) @ {exit_px} | {pnl_pips:+.1f}p ({pnl_r:+.2f}R / ${pnl_usd:+.2f})"
                )
                logger.info(msg)
                events.append({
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

        with config.MT5_IPC_LOCK:
            self._assert_account_identity()
            sym_info = self._mt5.symbol_info(sym)
            tick = self._mt5.symbol_info_tick(sym)
            if sym_info is None or tick is None or tick.bid <= 0 or tick.ask <= 0:
                raise RuntimeError(f"Нет котировки MT5 для {sym}")

            digits = int(sym_info.digits)
            vol = self._normalize_volume(sym_info, lot_size)
            exec_price = _round_to_tick(float(tick.ask if is_long else tick.bid), sym_info)
            sl_price = _round_to_tick(float(stop_loss), sym_info)
            tp_price = _round_to_tick(float(take_profit), sym_info)

            # Проверка проскальзывания/лага AI-сигнала: если реальная дистанция до SL раздулась > 1.35x, отклоняем!
            planned_sl_dist = abs(float(entry_price) - float(stop_loss))
            actual_sl_dist = abs(exec_price - sl_price)
            if planned_sl_dist > 1e-12 and actual_sl_dist > planned_sl_dist * float(getattr(config, "MAX_LOT_RISK_OVERSHOOT", 1.35)):
                raise RuntimeError(
                    f"Цена {sym} ушла с момента AI-сигнала (planned SL dist={planned_sl_dist:.{digits}f}, "
                    f"actual={actual_sl_dist:.{digits}f} > 1.35x) — рыночный вход отменён"
                )

            self._validate_stops_and_margin(sym, sym_info, order_type, is_long, exec_price, sl_price, tp_price, vol)
            self._assert_account_identity()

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
                "comment": "KronosAI",
                "type_time": self._mt5.ORDER_TIME_GTC,
            }

            def _refresh_px() -> Optional[float]:
                t = self._mt5.symbol_info_tick(sym)
                if t is None or t.bid <= 0 or t.ask <= 0:
                    return None
                return _round_to_tick(float(t.ask if is_long else t.bid), sym_info)

            result = self._send_with_retries(request, sym_info, is_pending=False, refresh_price_fn=_refresh_px)
            done_codes = (self._mt5.TRADE_RETCODE_DONE, getattr(self._mt5, "TRADE_RETCODE_DONE_PARTIAL", 10010))
            if result is None or result.retcode not in done_codes:
                code = getattr(result, "retcode", None)
                comment = getattr(result, "comment", self._mt5.last_error())
                raise RuntimeError(f"MT5 market order отклонен для {sym}: retcode={code}, comment={comment}")

            fill_price = float(result.price) if getattr(result, "price", 0.0) > 0 else exec_price
            filled_vol = float(getattr(result, "volume", vol) or vol)
            mt5_ticket, mt5_pos_ident = self._resolve_position_identity_from_result(result, broker_symbol=sym, now=now)

        full_meta = dict(meta or {})
        full_meta.update({
            "mt5_ticket": mt5_ticket,
            "mt5_position_identifier": mt5_pos_ident,
            "mt5_order": int(getattr(result, "order", 0) or 0),
            "mt5_deal": int(getattr(result, "deal", 0) or 0),
            "broker_symbol": sym,
            "partial_fill": bool(result.retcode == getattr(self._mt5, "TRADE_RETCODE_DONE_PARTIAL", 10010)),
        })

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
                risk_amount=risk_amount,
                risk_pips=risk_pips,
                spread_pips=spread_pips,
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
                risk_amount=risk_amount,
                risk_pips=risk_pips,
                spread_pips=spread_pips,
                opened_at_utc=now,
                meta=full_meta,
            )
            pos_row = self.db.get_position(pos_id)

        logger.info(
            f"[MT5Broker] Открыт {direction} {sym} (ticket={mt5_ticket}, pos_id={pos_id}) "
            f"@ {fill_price:.{digits}f} | SL={sl_price:.{digits}f} | TP={tp_price:.{digits}f} | vol={filled_vol}"
        )
        res_dict = dict(pos_row or {})
        res_dict.update({
            "order_id": order_id,
            "position_id": pos_id,
            "fill_price": fill_price,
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

        with config.MT5_IPC_LOCK:
            self._assert_account_identity()
            sym_info = self._mt5.symbol_info(sym)
            tick = self._mt5.symbol_info_tick(sym)
            if sym_info is None or tick is None or tick.bid <= 0 or tick.ask <= 0:
                raise RuntimeError(f"Нет symbol_info/tick MT5 для {sym}")

            digits = int(sym_info.digits)
            vol = self._normalize_volume(sym_info, lot_size)
            lim_price = _round_to_tick(float(limit_price), sym_info)
            sl_price = _round_to_tick(float(stop_loss), sym_info)
            tp_price = _round_to_tick(float(take_profit), sym_info)

            # Проверка, что лимитка находится с правильной стороны от текущего рынка
            if is_long and lim_price >= float(tick.ask):
                raise RuntimeError(f"BUY LIMIT {sym} ({lim_price}) >= текущего Ask ({tick.ask})")
            if (not is_long) and lim_price <= float(tick.bid):
                raise RuntimeError(f"SELL LIMIT {sym} ({lim_price}) <= текущего Bid ({tick.bid})")

            self._validate_stops_and_margin(sym, sym_info, order_type, is_long, lim_price, sl_price, tp_price, vol)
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
                "comment": "KronosAI_Limit",
                "type_time": self._mt5.ORDER_TIME_SPECIFIED if supports_specified else self._mt5.ORDER_TIME_GTC,
            }
            if supports_specified:
                request["expiration"] = server_exp_epoch

            result = self._send_with_retries(request, sym_info, is_pending=True)
            if result is None or result.retcode != self._mt5.TRADE_RETCODE_DONE:
                code = getattr(result, "retcode", None)
                comment = getattr(result, "comment", self._mt5.last_error())
                raise RuntimeError(f"MT5 limit order отклонен для {sym}: retcode={code}, comment={comment}")

            mt5_order_ticket = int(result.order)

        full_meta = dict(meta or {})
        full_meta.update({"mt5_order_ticket": mt5_order_ticket, "broker_symbol": sym})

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
                risk_amount=risk_amount,
                risk_pips=risk_pips,
                spread_pips=spread_pips,
                created_at_utc=now,
                expires_at_utc=exp_utc,
                meta=full_meta,
            )
            order_row = self.db.get_order(order_id)

        logger.info(
            f"[MT5Broker] Выставлен {direction} LIMIT {sym} (ticket={mt5_order_ticket}, order_id={order_id}) "
            f"@ {lim_price:.{digits}f} | SL={sl_price:.{digits}f} | TP={tp_price:.{digits}f}"
        )
        res_dict = dict(order_row or {})
        res_dict.update({"order_id": order_id, "order": order_row})
        return res_dict

    def cancel_order(self, order_id: int, reason: str, now_utc: Optional[Union[datetime, str]] = None) -> bool:
        self._ensure_connected()
        order = self.db.get_order(order_id)
        if not order or order.get("status") != "PENDING":
            return False

        meta = order.get("meta") or {}
        mt5_ticket = int(meta.get("mt5_order_ticket") or 0)
        if mt5_ticket > 0:
            with config.MT5_IPC_LOCK:
                self._assert_account_identity()
                existing = self._mt5.orders_get(ticket=mt5_ticket)
                if existing is None:
                    logger.error(f"[MT5Broker] Сбой IPC при проверке ордера #{mt5_ticket} — отмена в БД заблокирована.")
                    return False
                if len(existing) > 0:
                    req = {"action": self._mt5.TRADE_ACTION_REMOVE, "order": mt5_ticket}
                    self._assert_account_identity()
                    res = self._mt5.order_send(req)
                    if res is None or res.retcode not in (self._mt5.TRADE_RETCODE_DONE, self._mt5.TRADE_RETCODE_INVALID_ORDER):
                        logger.error(
                            f"[MT5Broker] ОТКАЗ отмены ордера MT5 #{mt5_ticket}: "
                            f"retcode={getattr(res, 'retcode', None)}, comment={getattr(res, 'comment', self._mt5.last_error())} "
                            "(статус в БД сохранён PENDING!)"
                        )
                        return False

        status = "EXPIRED" if "EXPIRED" in reason.upper() else "CANCELLED"
        return self.db.update_order_status(order_id, status=status, cancel_reason=reason)

    def modify_position_sl(self, position_id: int, new_sl: float, breakeven_moved: bool = True) -> bool:
        self._ensure_connected()
        pos = self.db.get_position(position_id)
        if not pos or pos.get("status") != "OPEN":
            return False
        meta = pos.get("meta") or {}
        sym = meta.get("broker_symbol") or self.resolve_symbol(pos["ticker"])
        if not sym:
            return False

        with config.MT5_IPC_LOCK:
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
            if sym_info is None:
                return False
            sl_val = _round_to_tick(float(new_sl), sym_info)
            tp_val = _round_to_tick(float(pos["take_profit"]), sym_info)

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

        with config.MT5_IPC_LOCK:
            self._assert_account_identity()
            lp, resolved_ticket, resolved_ident = self._find_live_position_for_db_pos(pos, sym)
            was_live = lp is not None

            if lp is not None:
                close_ticket = int(lp.ticket)
                sym_info = self._mt5.symbol_info(sym)
                tick = self._mt5.symbol_info_tick(sym)
                if sym_info is None or tick is None or tick.bid <= 0 or tick.ask <= 0:
                    raise RuntimeError(f"Нет живой котировки MT5 для закрытия {sym} #{close_ticket}")

                is_long = pos["direction"].upper() == "LONG"
                close_type = self._mt5.ORDER_TYPE_SELL if is_long else self._mt5.ORDER_TYPE_BUY
                close_px = _round_to_tick(float(tick.bid if is_long else tick.ask), sym_info)
                req = {
                    "action": self._mt5.TRADE_ACTION_DEAL,
                    "position": close_ticket,
                    "symbol": sym,
                    "volume": float(lp.volume),
                    "type": close_type,
                    "price": close_px,
                    "deviation": self.deviation,
                    "magic": self.magic_number,
                    "comment": f"Kronos_{exit_reason}"[:31],
                    "type_time": self._mt5.ORDER_TIME_GTC,
                }

                def _refresh_close_px() -> Optional[float]:
                    t = self._mt5.symbol_info_tick(sym)
                    if t is None or t.bid <= 0 or t.ask <= 0:
                        return None
                    return _round_to_tick(float(t.bid if is_long else t.ask), sym_info)

                res = self._send_with_retries(req, sym_info, is_pending=False, refresh_price_fn=_refresh_close_px)
                done_codes = (self._mt5.TRADE_RETCODE_DONE, getattr(self._mt5, "TRADE_RETCODE_DONE_PARTIAL", 10010))
                if res is None or res.retcode not in done_codes:
                    code = getattr(res, "retcode", None)
                    comment = getattr(res, "comment", self._mt5.last_error())
                    raise RuntimeError(
                        f"MT5 ОТКЛОНИЛ закрытие позиции #{close_ticket} ({sym}): retcode={code}, comment={comment} "
                        "(позиция остаётся OPEN в БД!)"
                    )
                if getattr(res, "price", 0.0) > 0:
                    actual_exit = float(res.price)

            # Читаем фактический PnL + комиссию + своп из истории сделок MT5 по POSITION_IDENTIFIER
            deals = self._get_deals_for_position(resolved_ident, fallback_ticket=resolved_ticket, now=now)
            if deals:
                out_deals = [d for d in deals if int(getattr(d, "entry", -1)) in (1, 2)]
                if out_deals and not was_live:
                    actual_exit = float(out_deals[-1].price)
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

        with config.MT5_IPC_LOCK:
            self._assert_account_identity()
            with self.db.transaction():
                closed_ok = self.db.close_position(
                    pos_id=position_id,
                    exit_price=actual_exit,
                    exit_reason=exit_reason,
                    pnl_pips=pnl_pips,
                    pnl_r=pnl_r,
                    pnl_usd=pnl_usd,
                    closed_at_utc=now,
                )
                if not closed_ok:
                    raise RuntimeError(f"Position {position_id} could not be marked CLOSED (already closed?)")
                updated_account = self._update_account_after_close_locked(pnl_usd, now)
                closed_pos = self.db.get_position(position_id)

        res_dict = dict(closed_pos or {})
        res_dict.update({
            "position_id": position_id,
            "exit_price": actual_exit,
            "exit_reason": exit_reason,
            "pnl_pips": pnl_pips,
            "pnl_r": pnl_r,
            "pnl_usd": pnl_usd,
            "balance": updated_account["balance"],
            "daily_pnl": updated_account["daily_pnl"],
            "consecutive_losses": updated_account["consecutive_losses"],
            "position": closed_pos,
            "account": updated_account,
        })
        return res_dict

    def get_open_positions(self) -> List[Dict[str, Any]]:
        return self.db.get_open_positions()

    def get_pending_orders(self) -> List[Dict[str, Any]]:
        return self.db.get_pending_orders()
