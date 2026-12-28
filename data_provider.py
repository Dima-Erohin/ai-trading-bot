import logging
import os
import time
from datetime import datetime, timezone
from typing import Any, List, Dict, Tuple, Optional
import pandas as pd
import numpy as np
import yfinance as yf

import config
from market_regime import (
    BROKER_SYMBOL_ALIASES,
    KNOWN_INDICES,
    KNOWN_METALS,
    compute_trading_hours_between,
    get_forex_ny_close_hour_utc,
    is_forex_weekend_closed,
    strip_broker_suffix,
)

logger = logging.getLogger("DataProvider")


class DataProvider:
    """
    Провайдер рыночных данных для валютных пар Forex, металлов и индексов.
    Поддерживает два источника:
    - "yfinance" (Yahoo Finance)
    - "mt5" (прямые свечи и котировки терминала MetaTrader 5 на Windows)
    """
    def __init__(
        self,
        pairs: Optional[List[str]] = None,
        source: Optional[str] = None,
        mt5_broker: Optional[Any] = None,
        mt5_bridge_host: Optional[str] = None,
        mt5_bridge_port: Optional[int] = None,
        utc_offset_ttl_sec: Optional[float] = None,
    ):
        from mt5_bridge import get_mt5_lock

        self.pairs = pairs or config.FOREX_PAIRS
        self.source = (source or getattr(config, "DATA_SOURCE", "yfinance")).strip().lower()
        self.mt5_broker = mt5_broker
        self.mt5_bridge_host = mt5_bridge_host
        self.mt5_bridge_port = mt5_bridge_port
        broker_lock = getattr(mt5_broker, "_ipc_lock", None) if mt5_broker is not None else None
        self._ipc_lock = (
            broker_lock
            if broker_lock is not None
            else get_mt5_lock(bridge_host=self.mt5_bridge_host, bridge_port=self.mt5_bridge_port)
        )
        self._mt5_symbol_cache: Optional[List[str]] = None
        self._mt5_utc_offset_hours: Optional[float] = None
        self._mt5_utc_offset_cached_at: Optional[float] = None
        self._mt5_utc_offset_ttl_sec: float = (
            float(utc_offset_ttl_sec)
            if utc_offset_ttl_sec is not None
            else float(getattr(config, "MT5_UTC_OFFSET_TTL_SEC", 900.0))
        )
        self._last_newly_selected_symbols: List[str] = []
        self._last_newly_selected_count: int = 0
        self._last_incomplete_symbols: Dict[str, str] = {}

    @staticmethod
    def get_display_symbol(ticker: str) -> str:
        """
        Преобразует тикер ('EURUSD=X', 'EURUSDm', 'XAUUSD.m', 'US500.cash') в читаемый вид.
        """
        raw = strip_broker_suffix(ticker)
        if len(raw) == 6 and raw.isalpha():
            return f"{raw[:3]}/{raw[3:]}"
        return raw

    @staticmethod
    def get_pip_size(symbol: str) -> float:
        """
        Размер 1 пипса / пункта (устойчиво к брокерским суффиксам вида EURUSD.1 / EURUSDm):
        - Золото / платина / палладий (XAU, XPT, XPD): 0.1
        - Серебро (XAG): 0.01
        - Индексы и нефть (US500, USTEC, US30, DE40, UK100, DAX, SPX, USOIL и т.д.): 1.0
        - Валютные пары с JPY: 0.01
        - Стандартные валютные пары Forex: 0.0001
        """
        s = strip_broker_suffix(symbol)
        if s.startswith(("XAU", "XPT", "XPD")):
            return 0.1
        if s.startswith("XAG"):
            return 0.01
        if s in KNOWN_INDICES or any(ch.isdigit() for ch in s):
            return 1.0
        if "JPY" in s:
            return 0.01
        return 0.0001

    @staticmethod
    def get_price_decimals(symbol: str) -> int:
        """
        Количество знаков после запятой для отображения котировки.
        """
        s = strip_broker_suffix(symbol)
        if s.startswith(("XAU", "XPT", "XPD")):
            return 2
        if s.startswith("XAG"):
            return 3
        if s in KNOWN_INDICES or any(ch.isdigit() for ch in s):
            return 2
        if "JPY" in s:
            return 3
        return 5

    @classmethod
    def calc_pips(cls, symbol: str, price_diff: float) -> float:
        """
        Перевод разницы цен в пипсы.
        """
        pip_size = cls.get_pip_size(symbol)
        return round(float(price_diff) / pip_size, 1)

    @staticmethod
    def _is_mt5_transport_error(exc: BaseException) -> bool:
        """Определяет транспортную/сетевую ошибку RPyC-моста MT5 (в отличие от per-symbol ошибок данных)."""
        if isinstance(exc, (EOFError, TimeoutError, OSError, ConnectionError)):
            return True
        exc_type = type(exc)
        mod = (getattr(exc_type, "__module__", "") or "").lower()
        name = (getattr(exc_type, "__name__", "") or "").lower()
        if "rpyc" in mod or "rpyc" in name:
            return True
        if "asyncresulttimeout" in name or "eof" in name or "timeout" in name:
            return True
        return False

    def _reset_current_mt5_bridge(self) -> None:
        """Сбрасывает кэшированный RPyC-клиент текущего MT5-моста при транспортной ошибке."""
        try:
            from mt5_bridge import reset_mt5_bridge

            b_host = self.mt5_bridge_host
            b_port = self.mt5_bridge_port
            if b_host is None and self.mt5_broker is not None:
                b_host = getattr(self.mt5_broker, "bridge_host", None)
                b_port = getattr(self.mt5_broker, "bridge_port", None)
            if b_host is not None:
                reset_mt5_bridge(bridge_host=b_host, bridge_port=b_port)
            else:
                reset_mt5_bridge()
        except Exception as reset_exc:
            logger.debug(f"[MT5] Ошибка сброса RPyC-моста после транспортного сбоя: {reset_exc}")

    def _ensure_mt5_ready(self) -> Any:
        """Возвращает модуль/мост MetaTrader5, инициализируя подключение при необходимости."""
        from mt5_bridge import get_mt5_module, is_mt5_bridge_mode

        mt5 = get_mt5_module(bridge_host=self.mt5_bridge_host, bridge_port=self.mt5_bridge_port)
        try:
            with self._ipc_lock:
                if mt5.terminal_info() is None:
                    if is_mt5_bridge_mode(bridge_host=self.mt5_bridge_host):
                        ok = mt5.initialize()
                    else:
                        term_path = os.getenv("MT5_TERMINAL_PATH", "").strip() or getattr(config, "MT5_TERMINAL_PATH", None)
                        ok = mt5.initialize(path=term_path) if term_path else mt5.initialize()
                    if not ok:
                        raise RuntimeError(f"Не удалось инициализировать MT5 для загрузки свечей: {mt5.last_error()}")
        except Exception as exc:
            if self._is_mt5_transport_error(exc):
                self._reset_current_mt5_bridge()
            raise
        return mt5

    def _sync_broker_utc_offset(self, offset: float, cached_at: Optional[float] = None) -> None:
        """Синхронизирует актуальное UTC-смещение со связанным MT5Broker и его helper-экземпляром."""
        if self.mt5_broker is None:
            return
        try:
            self.mt5_broker._server_utc_offset_hours = offset
            helper = getattr(self.mt5_broker, "_data_helper", None)
            if helper is not None and helper is not self:
                helper._mt5_utc_offset_hours = offset
                if cached_at is not None:
                    helper._mt5_utc_offset_cached_at = cached_at
        except Exception:
            pass

    def detect_mt5_server_utc_offset_hours(self, mt5: Any, probe_symbol: Optional[str] = None) -> float:
        """
        Определяет смещение серверного времени MT5 относительно UTC (в часах, обычно +2 зимой / +3 летом)
        с TTL кэша (по умолчанию 15 минут / 900 сек) и детекцией сезонного сдвига без принудительного US DST.
        Можно переопределить через env MT5_SERVER_UTC_OFFSET_HOURS.
        """
        raw_env = os.getenv("MT5_SERVER_UTC_OFFSET_HOURS", "").strip()
        if raw_env:
            override = float(raw_env)
            self._sync_broker_utc_offset(override)
            return override

        cfg_override = getattr(config, "MT5_SERVER_UTC_OFFSET_HOURS", None)
        if cfg_override is not None:
            override = float(cfg_override)
            self._sync_broker_utc_offset(override)
            return override

        now_epoch = time.time()
        if (
            self._mt5_utc_offset_hours is not None
            and self._mt5_utc_offset_cached_at is not None
            and 0.0 <= (now_epoch - self._mt5_utc_offset_cached_at) < self._mt5_utc_offset_ttl_sec
        ):
            self._sync_broker_utc_offset(self._mt5_utc_offset_hours, cached_at=self._mt5_utc_offset_cached_at)
            return self._mt5_utc_offset_hours

        prev_offset = self._mt5_utc_offset_hours
        now_dt = datetime.fromtimestamp(now_epoch, tz=timezone.utc)

        def _try_tick_offset(sym: str) -> Optional[float]:
            tick = mt5.symbol_info_tick(sym)
            if tick is not None and getattr(tick, "time", 0) > 0:
                diff_sec = float(tick.time) - now_epoch
                # В будни тик свежий (< 15ч от текущего UTC) — прямое измерение смещения
                if abs(diff_sec) <= 15 * 3600:
                    offset = float(round(diff_sec / 3600.0))
                    if -12.0 <= offset <= 14.0:
                        return offset
            return None

        def _commit_offset(offset: float, source_desc: str) -> float:
            self._mt5_utc_offset_hours = offset
            self._mt5_utc_offset_cached_at = now_epoch
            self._sync_broker_utc_offset(offset, cached_at=now_epoch)
            if prev_offset is not None and abs(offset - prev_offset) > 1e-9:
                logger.warning(
                    f"WARNING: MT5 server UTC offset changed from {prev_offset:+.0f} to {offset:+.0f} ({source_desc})"
                )
            elif prev_offset is None:
                logger.info(f"[MT5] Автоопределено смещение сервера MT5: UTC{offset:+.0f}h ({source_desc})")
            return offset

        # 1. Сначала пробуем probe_symbol (быстрый путь без лишних резолвов)
        if probe_symbol:
            with self._ipc_lock:
                measured = _try_tick_offset(probe_symbol)
            if measured is not None:
                return _commit_offset(measured, f"по тику {probe_symbol}")

        # 2. Пробуем резервные ликвидные символы
        candidates: List[str] = []
        if probe_symbol:
            candidates.append(probe_symbol)
        for fallback in ("EURUSD", "GBPUSD", "USDJPY", "XAUUSD"):
            resolved = self._resolve_mt5_symbol(mt5, fallback)
            if resolved and resolved not in candidates:
                candidates.append(resolved)

        with self._ipc_lock:
            for sym in candidates:
                if sym == probe_symbol:
                    continue
                measured = _try_tick_offset(sym)
                if measured is not None:
                    return _commit_offset(measured, f"по тику {sym}")

            # Если ранее уже было валидное значение, а при обновлении TTL тик временно недоступен —
            # безопасно сохраняем последнее валидное значение и повторим попытку на следующем обращении.
            if prev_offset is not None:
                self._sync_broker_utc_offset(prev_offset)
                logger.warning(
                    f"[MT5] Не удалось обновить UTC-смещение по тику после истечения TTL; "
                    f"сохранено последнее валидное значение UTC{prev_offset:+.0f}h (повтор на следующем вызове)."
                )
                return prev_offset

            # Фолбэк при холодном старте (например, в выходные, когда последний тик был в пятницу):
            # сравниваем час последнего пятничного H1-бара с часом закрытия NY в UTC
            for sym in candidates:
                rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_H1, 0, 48)
                if rates is not None and len(rates) > 0:
                    last_bar_epoch = int(rates[-1]["time"])
                    last_bar_dt = datetime.fromtimestamp(last_bar_epoch, tz=timezone.utc)
                    ny_close_utc = get_forex_ny_close_hour_utc(now_dt)
                    # Последний H1-бар перед закрытием в NY имеет время открытия = (server_close_hour - 1)
                    inferred = float((last_bar_dt.hour + 1) - ny_close_utc)
                    if inferred > 14.0:
                        inferred -= 24.0
                    elif inferred < -12.0:
                        inferred += 24.0
                    return _commit_offset(inferred, f"по последнему H1 бару {sym}")

        logger.warning("[MT5] Не удалось автоопределить смещение сервера MT5; используется UTC+0h (задайте MT5_SERVER_UTC_OFFSET_HOURS).")
        return 0.0

    def _resolve_mt5_symbol_with_status(self, mt5: Any, ticker: str) -> Tuple[Optional[str], bool]:
        """
        Резолвит символ MT5 и возвращает (broker_symbol, newly_selected),
        проверяя visible ДО вызова symbol_select().
        """
        if self.mt5_broker is not None:
            if hasattr(self.mt5_broker, "resolve_symbol_with_status"):
                return self.mt5_broker.resolve_symbol_with_status(ticker)
            if hasattr(self.mt5_broker, "resolve_symbol"):
                base = strip_broker_suffix(ticker)
                pre_visible: Optional[bool] = None
                try:
                    with self._ipc_lock:
                        pre_info = mt5.symbol_info(base)
                        if pre_info is not None:
                            pre_visible = bool(getattr(pre_info, "visible", True))
                except Exception:
                    pre_visible = None
                sym = self.mt5_broker.resolve_symbol(ticker)
                if not sym:
                    return None, False
                return sym, (pre_visible is False)

        with self._ipc_lock:
            if not self._mt5_symbol_cache:
                syms = mt5.symbols_get()
                if syms:
                    self._mt5_symbol_cache = [s.name for s in syms]
                else:
                    return None, False

            base = strip_broker_suffix(ticker)
            trade_mode_disabled = getattr(mt5, "SYMBOL_TRADE_MODE_DISABLED", 0)
            trade_mode_full = getattr(mt5, "SYMBOL_TRADE_MODE_FULL", 4)

            def _is_usable(sym_name: str) -> Tuple[bool, int, bool]:
                info = mt5.symbol_info(sym_name)
                if info is None:
                    return False, 0, True
                mode = int(getattr(info, "trade_mode", trade_mode_full))
                if mode == trade_mode_disabled:
                    return False, 0, True
                was_visible = bool(getattr(info, "visible", True))
                return True, (2 if mode == trade_mode_full else 1), was_visible

            for name in self._mt5_symbol_cache:
                if name.upper() == base:
                    ok_mode, _, was_visible = _is_usable(name)
                    if ok_mode and mt5.symbol_select(name, True):
                        return name, (not was_visible)

            # Строгое точное совпадение (case-insensitive) по таблице брокерских алиасов
            aliases = BROKER_SYMBOL_ALIASES.get(base, ())
            if aliases:
                alias_scored: List[Tuple[int, int, str, bool]] = []
                for alias_idx, alias in enumerate(aliases):
                    alias_upper = alias.upper()
                    for name in self._mt5_symbol_cache:
                        if name.upper() == alias_upper:
                            ok_mode, prio, was_visible = _is_usable(name)
                            if ok_mode:
                                alias_scored.append((-prio, alias_idx, name, was_visible))
                if alias_scored:
                    alias_scored.sort()
                    for _, _, cand, was_visible in alias_scored:
                        if mt5.symbol_select(cand, True):
                            return cand, (not was_visible)

            # Только допустимые брокерские суффиксы (разделитель или короткий буквенный суффикс, исключая US30 -> US300)
            scored: List[Tuple[int, int, str, bool]] = []
            for n in self._mt5_symbol_cache:
                nu = n.upper()
                if not nu.startswith(base) or len(nu) > len(base) + 6:
                    continue
                tail = nu[len(base):]
                if tail and base[-1].isdigit() and tail[0].isdigit():
                    continue
                ok_mode, prio, was_visible = _is_usable(n)
                if ok_mode:
                    scored.append((-prio, len(n), n, was_visible))

            if scored:
                scored.sort()
                for _, _, cand, was_visible in scored:
                    if mt5.symbol_select(cand, True):
                        return cand, (not was_visible)
        return None, False

    def _resolve_mt5_symbol(self, mt5: Any, ticker: str) -> Optional[str]:
        sym, _ = self._resolve_mt5_symbol_with_status(mt5, ticker)
        return sym

    def get_forex_pairs_list(self, limit: Optional[int] = None) -> List[str]:
        """
        Возвращает список валютных пар Forex.
        В режиме source='mt5' автоматически фильтрует только реально доступные у брокера MT5 символы.
        """
        pairs = list(self.pairs)
        if self.source == "mt5":
            try:
                mt5 = self._ensure_mt5_ready()
                available = [p for p in pairs if self._resolve_mt5_symbol(mt5, p) is not None]
                if available:
                    pairs = available
            except Exception as exc:
                logger.warning(f"Не удалось отфильтровать доступные символы MT5: {exc}")

        if limit is None:
            return pairs
        if limit <= 0:
            return []
        return pairs[:limit]

    @staticmethod
    def _get_timeframe_delta(timeframe: str) -> pd.Timedelta:
        """Возвращает длительность одного бара для указанного таймфрейма."""
        tf = timeframe.strip().lower()
        if tf in ("1h", "60m"):
            return pd.Timedelta(hours=1)
        if tf in ("5m", "5min"):
            return pd.Timedelta(minutes=5)
        if tf in ("15m", "15min"):
            return pd.Timedelta(minutes=15)
        if tf in ("30m", "30min"):
            return pd.Timedelta(minutes=30)
        if tf in ("4h",):
            return pd.Timedelta(hours=4)
        if tf in ("1d",):
            return pd.Timedelta(days=1)
        return pd.Timedelta(hours=1)

    @classmethod
    def check_data_freshness(
        cls,
        df: pd.DataFrame,
        timeframe: str,
        now_utc: Optional[datetime] = None,
    ) -> Tuple[bool, float]:
        """
        Проверяет актуальность данных (возвращает (is_fresh, age_hours)).
        Учитывает выходное закрытие Forex (Пт 22:00 — Вс 22:00 UTC):
        в будни порог свежести — 3.0 ч для 1h и 0.5 ч (30 мин) для 5m.
        """
        if df is None or df.empty:
            logger.warning(f"Проверка свежести ({timeframe}): пустой DataFrame.")
            return False, float("inf")

        if "timestamps" in df.columns:
            last_raw = df["timestamps"].iloc[-1]
        else:
            last_raw = df.index[-1]

        last_ts = pd.to_datetime(last_raw, utc=True).tz_localize(None)

        if now_utc is None:
            now_ts = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
        elif now_utc.tzinfo is not None:
            now_ts = pd.Timestamp(now_utc.astimezone(timezone.utc).replace(tzinfo=None))
        else:
            now_ts = pd.Timestamp(now_utc)

        raw_age_hours = (now_ts - last_ts).total_seconds() / 3600.0
        if raw_age_hours < -0.5:
            logger.warning(
                f"Аномалия меток времени ({timeframe}): последняя свеча {last_ts} UTC "
                f"на {-raw_age_hours:.2f}ч в будущем относительно {now_ts} UTC (проверьте UTC-смещение брокера!)."
            )
            return False, round(raw_age_hours, 2)

        age_hours = max(0.0, raw_age_hours)

        tf = timeframe.strip().lower()
        if tf in ("5m", "5min"):
            max_age_hours = 0.5
        elif tf in ("15m", "15min"):
            max_age_hours = 1.0
        elif tf in ("1h", "60m"):
            max_age_hours = 3.0
        else:
            bar_hours = cls._get_timeframe_delta(timeframe).total_seconds() / 3600.0
            max_age_hours = max(3.0, bar_hours * 3.0)

        # Вычитаем часы, попавшие на выходное закрытие Forex (с учётом US DST)
        effective_age_hours = compute_trading_hours_between(last_ts.to_pydatetime(), now_ts.to_pydatetime()) if now_ts > last_ts else 0.0

        is_fresh = effective_age_hours <= max_age_hours
        if not is_fresh:
            logger.warning(
                f"Устаревшие данные ({timeframe}): последняя свеча {last_ts} UTC, "
                f"возраст {age_hours:.2f}ч (торговый возраст {effective_age_hours:.2f}ч > порога {max_age_hours:.2f}ч)."
            )

        return is_fresh, round(age_hours, 2)

    @staticmethod
    def _sanitize_ohlc_df(df: pd.DataFrame) -> pd.DataFrame:
        """Сортирует по времени, убирает дубликаты, NaN/Inf/<=0 и исправляет/отбрасывает инверсии OHLC."""
        cols = ["open", "high", "low", "close"]
        df = df.copy()
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(subset=cols + ["timestamps"], inplace=True)
        df = df[(df[cols] > 0).all(axis=1)]
        # Инвариант OHLC: high >= max(open, close) >= min(open, close) >= low и high >= low
        df = df[df["high"] >= df["low"]]
        max_oc = df[["open", "close"]].max(axis=1)
        min_oc = df[["open", "close"]].min(axis=1)
        df["high"] = np.maximum(df["high"].to_numpy(dtype=np.float64), max_oc.to_numpy(dtype=np.float64))
        df["low"] = np.minimum(df["low"].to_numpy(dtype=np.float64), min_oc.to_numpy(dtype=np.float64))
        df.sort_values("timestamps", inplace=True)
        df.drop_duplicates(subset=["timestamps"], keep="last", inplace=True)
        return df

    @classmethod
    def validate_h1_m15_alignment(
        cls,
        df_1h: Optional[pd.DataFrame],
        df_15m: Optional[pd.DataFrame],
        *,
        min_bars_1h: int = 1,
        min_bars_15m: int = 1,
        max_trading_lag_hours: float = 4.0,
    ) -> Tuple[bool, str]:
        """
        Проверяет полноту и согласованность последних временных меток H1 и M15
        (с учётом выходного закрытия Forex через compute_trading_hours_between).
        """
        if df_1h is None or df_1h.empty or len(df_1h) < int(min_bars_1h):
            got_h1 = 0 if df_1h is None else len(df_1h)
            return False, f"недостаточно H1 баров ({got_h1} < {min_bars_1h})"
        if df_15m is None or df_15m.empty or len(df_15m) < int(min_bars_15m):
            got_m15 = 0 if df_15m is None else len(df_15m)
            return False, f"недостаточно M15 баров ({got_m15} < {min_bars_15m})"

        last_1h = pd.Timestamp(df_1h["timestamps"].iloc[-1])
        last_15m = pd.Timestamp(df_15m["timestamps"].iloc[-1])
        if last_15m > last_1h:
            lag_h = compute_trading_hours_between(last_1h.to_pydatetime(), last_15m.to_pydatetime())
            if lag_h > float(max_trading_lag_hours):
                return (
                    False,
                    f"обрыв H1: последняя свеча H1 ({last_1h} UTC) отстаёт от M15 ({last_15m} UTC) "
                    f"на {lag_h:.2f} торг.ч (> {max_trading_lag_hours:.2f}ч)",
                )
        elif last_1h > last_15m:
            lag_h = compute_trading_hours_between(last_15m.to_pydatetime(), last_1h.to_pydatetime())
            if lag_h > float(max_trading_lag_hours):
                return (
                    False,
                    f"обрыв M15: последняя свеча M15 ({last_15m} UTC) отстаёт от H1 ({last_1h} UTC) "
                    f"на {lag_h:.2f} торг.ч (> {max_trading_lag_hours:.2f}ч)",
                )
        return True, "OK"

    def _poll_newly_selected_mt5_symbols(
        self,
        mt5: Any,
        newly_selected_syms: List[str],
        mt5_tf: Any,
        min_bars: int,
        *,
        max_polls: int = 3,
        poll_interval_sec: float = 0.25,
    ) -> None:
        """
        Короткий цикл опроса подкачки истории для вновь добавленных в Market Watch символов
        с проверкой фактического покрытия данных (вместо слепого sleep).
        """
        pending = list(dict.fromkeys(newly_selected_syms))
        if not pending:
            return
        logger.info(
            f"[MT5] Прогрев Market Watch для {len(pending)} новых символов "
            f"(опрос покрытия истории, до {max_polls} попыток)..."
        )
        for poll_idx in range(max(1, int(max_polls))):
            still_waiting: List[str] = []
            for sym in pending:
                with self._ipc_lock:
                    info = mt5.symbol_info(sym)
                    is_vis = bool(getattr(info, "visible", False)) if info is not None else False
                    rates = mt5.copy_rates_from_pos(sym, mt5_tf, 0, min_bars) if is_vis else None
                if not is_vis or rates is None or len(rates) < min_bars:
                    still_waiting.append(sym)
            if not still_waiting:
                break
            pending = still_waiting
            if poll_idx + 1 < max_polls and poll_interval_sec > 0.0:
                time.sleep(poll_interval_sec)

    def _get_m15_latest_closed_ts_mt5(
        self,
        mt5: Any,
        broker_sym: str,
        offset_sec: int,
        now_naive_utc: datetime,
        drop_incomplete_bar: bool,
    ) -> Optional[pd.Timestamp]:
        """Возвращает UTC-метку последнего закрытого M15-бара для сверки обрыва H1."""
        m15_tf = getattr(mt5, "TIMEFRAME_M15", None)
        if m15_tf is None:
            return None
        with self._ipc_lock:
            m15_rates = mt5.copy_rates_from_pos(broker_sym, m15_tf, 0, 8)
        if m15_rates is None or len(m15_rates) == 0:
            return None
        m15_df = pd.DataFrame(m15_rates)
        if "time" not in m15_df.columns:
            return None
        m15_ts = pd.to_datetime(m15_df["time"].astype(np.int64) - offset_sec, unit="s", utc=True).dt.tz_localize(None)
        m15_ts = m15_ts.sort_values().drop_duplicates()
        m15_delta = pd.Timedelta(minutes=15)
        if drop_incomplete_bar:
            while not m15_ts.empty and (pd.Timestamp(m15_ts.iloc[-1]) + m15_delta > now_naive_utc):
                m15_ts = m15_ts.iloc[:-1]
        if m15_ts.empty:
            return None
        return pd.Timestamp(m15_ts.iloc[-1])

    def _fetch_ohlcv_mt5(
        self,
        symbols: List[str],
        timeframe: str = "1h",
        lookback: int = 496,
        drop_incomplete_bar: bool = True,
        enforce_freshness: bool = False,
        max_retries: int = 3,
        retry_delay_sec: float = 0.5,
        max_h1_m15_lag_hours: Optional[float] = 4.0,
    ) -> Dict[str, pd.DataFrame]:
        """Прямая загрузка исторических свечей OHLC из терминала MetaTrader 5 с переводом в истинный UTC."""
        mt5 = self._ensure_mt5_ready()
        tf_clean = timeframe.strip().lower()
        tf_map = {
            "1h": mt5.TIMEFRAME_H1,
            "60m": mt5.TIMEFRAME_H1,
            "15m": mt5.TIMEFRAME_M15,
            "15min": mt5.TIMEFRAME_M15,
            "5m": mt5.TIMEFRAME_M5,
            "5min": mt5.TIMEFRAME_M5,
            "30m": mt5.TIMEFRAME_M30,
            "4h": mt5.TIMEFRAME_H4,
            "1d": mt5.TIMEFRAME_D1,
        }
        mt5_tf = tf_map.get(tf_clean, mt5.TIMEFRAME_H1)
        bar_delta = self._get_timeframe_delta(timeframe)
        fetch_count = lookback + 12  # запас на отбрасывание live-бара и дефектных строк
        attempts = max(1, int(max_retries))

        logger.info(
            f"[MT5] Загрузка котировок для {len(symbols)} пар на таймфрейме {timeframe} "
            f"(глубина {lookback} свечей, drop_incomplete_bar={drop_incomplete_bar})..."
        )

        # Предварительный прогрев Market Watch: фиксируем visible ДО symbol_select,
        # чтобы newly_selected корректно учитывал холодные символы.
        resolved_map: Dict[str, str] = {}
        newly_selected_syms: List[str] = []
        try:
            for ticker in symbols:
                broker_sym, was_newly_selected = self._resolve_mt5_symbol_with_status(mt5, ticker)
                if broker_sym:
                    resolved_map[ticker] = broker_sym
                    if was_newly_selected:
                        newly_selected_syms.append(broker_sym)
                    else:
                        with self._ipc_lock:
                            info = mt5.symbol_info(broker_sym)
                            if info is not None and not getattr(info, "visible", True):
                                mt5.symbol_select(broker_sym, True)
                                newly_selected_syms.append(broker_sym)

            self._last_newly_selected_symbols = list(dict.fromkeys(newly_selected_syms))
            self._last_newly_selected_count = len(self._last_newly_selected_symbols)
            self._last_incomplete_symbols = {}

            if self._last_newly_selected_symbols:
                self._poll_newly_selected_mt5_symbols(
                    mt5,
                    self._last_newly_selected_symbols,
                    mt5_tf,
                    min_bars=lookback,
                    max_polls=min(3, attempts),
                    poll_interval_sec=min(0.25, max(0.0, float(retry_delay_sec))),
                )
        except Exception as exc:
            if self._is_mt5_transport_error(exc):
                logger.error(
                    f"[MT5] Транспортная ошибка RPyC на прогреве Market Watch ({timeframe}): {exc} "
                    f"— сброс моста и прерывание загрузки."
                )
                self._reset_current_mt5_bridge()
            raise

        results: Dict[str, pd.DataFrame] = {}
        now_naive_utc = datetime.fromtimestamp(time.time(), tz=timezone.utc).replace(tzinfo=None)

        for ticker in symbols:
            try:
                broker_sym = resolved_map.get(ticker)
                if not broker_sym:
                    logger.warning(f"[MT5] Символ {ticker} отсутствует у брокера, пропускаем.")
                    continue

                offset_hours = self.detect_mt5_server_utc_offset_hours(mt5, probe_symbol=broker_sym)
                offset_sec = int(round(offset_hours * 3600))

                df = None
                for read_attempt in range(attempts):
                    with self._ipc_lock:
                        # Берём с pos=0 и отрезаем ТОЛЬКО действительно незакрытый бар по истинному UTC
                        rates = mt5.copy_rates_from_pos(broker_sym, mt5_tf, 0, fetch_count)

                    if rates is None or len(rates) < lookback:
                        got = 0 if rates is None else len(rates)
                        if read_attempt + 1 < attempts:
                            with self._ipc_lock:
                                mt5.symbol_select(broker_sym, True)
                            if retry_delay_sec > 0.0:
                                time.sleep(retry_delay_sec)
                            continue
                        reason = f"недостаточно баров ({timeframe}): {got} из {lookback}"
                        self._last_incomplete_symbols[ticker] = reason
                        logger.warning(f"[MT5] Неполная история {broker_sym}: {reason}")
                        df = None
                        break

                    cand_df = pd.DataFrame(rates)
                    utc_epoch = cand_df["time"].astype(np.int64) - offset_sec
                    cand_df["timestamps"] = pd.to_datetime(utc_epoch, unit="s", utc=True).dt.tz_localize(None)
                    cand_df = cand_df[["open", "high", "low", "close", "timestamps"]].copy()
                    cand_df = self._sanitize_ohlc_df(cand_df)

                    if drop_incomplete_bar:
                        while not cand_df.empty and (pd.Timestamp(cand_df["timestamps"].iloc[-1]) + bar_delta > now_naive_utc):
                            dropped_ts = cand_df["timestamps"].iloc[-1]
                            cand_df = cand_df.iloc[:-1]
                            logger.debug(f"[MT5] {broker_sym} ({timeframe}): отброшена незакрытая свеча {dropped_ts} UTC")

                    if len(cand_df) < lookback:
                        if read_attempt + 1 < attempts:
                            if retry_delay_sec > 0.0:
                                time.sleep(retry_delay_sec)
                            continue
                        reason = f"после очистки ({timeframe}) осталось {len(cand_df)} из {lookback}"
                        self._last_incomplete_symbols[ticker] = reason
                        logger.warning(f"[MT5] Неполная история {broker_sym}: {reason}")
                        df = None
                        break

                    cand_df = cand_df.iloc[-lookback:].reset_index(drop=True)

                    # Проверка согласованности H1 vs M15 (защита от обрыва H1 на холодном терминале)
                    if tf_clean in ("1h", "60m") and max_h1_m15_lag_hours is not None:
                        m15_last = self._get_m15_latest_closed_ts_mt5(
                            mt5, broker_sym, offset_sec, now_naive_utc, drop_incomplete_bar
                        )
                        if m15_last is not None:
                            h1_last = pd.Timestamp(cand_df["timestamps"].iloc[-1])
                            if m15_last > h1_last:
                                lag_h = compute_trading_hours_between(
                                    h1_last.to_pydatetime(), m15_last.to_pydatetime()
                                )
                                if lag_h > float(max_h1_m15_lag_hours):
                                    if read_attempt + 1 < attempts:
                                        logger.info(
                                            f"[MT5] {broker_sym}: H1 ({h1_last} UTC) отстаёт от M15 ({m15_last} UTC) "
                                            f"на {lag_h:.2f} торг.ч — повторный запрос ({read_attempt + 1}/{attempts})..."
                                        )
                                        with self._ipc_lock:
                                            mt5.symbol_select(broker_sym, True)
                                        if retry_delay_sec > 0.0:
                                            time.sleep(retry_delay_sec)
                                        continue
                                    reason = (
                                        f"обрыв H1 ({h1_last} UTC) относительно M15 ({m15_last} UTC): "
                                        f"отставание {lag_h:.2f} торг.ч > {max_h1_m15_lag_hours:.2f}ч"
                                    )
                                    self._last_incomplete_symbols[ticker] = reason
                                    logger.warning(f"[MT5] Пропуск неполного инструмента {broker_sym}: {reason}")
                                    df = None
                                    break

                    if enforce_freshness:
                        is_fresh, _ = self.check_data_freshness(cand_df, timeframe)
                        if not is_fresh:
                            if read_attempt + 1 < attempts:
                                # Даём терминалу время на синхронизацию кэша и пробуем прочитать ещё раз
                                with self._ipc_lock:
                                    mt5.symbol_select(broker_sym, True)
                                if retry_delay_sec > 0.0:
                                    time.sleep(max(retry_delay_sec, 0.7))
                                continue
                            reason = f"котировки ({timeframe}) устарели"
                            self._last_incomplete_symbols[ticker] = reason
                            logger.warning(f"[MT5] Пропуск {broker_sym} ({timeframe}): котировки устарели.")
                            df = None
                            break

                    df = cand_df
                    break

                if df is None:
                    continue

                df["volume"] = 0.0
                df["amount"] = 0.0
                feature_cols = ["open", "high", "low", "close", "volume", "amount"]
                df[feature_cols] = df[feature_cols].astype(np.float64)
                results[ticker] = df
            except Exception as exc:
                if self._is_mt5_transport_error(exc):
                    logger.error(
                        f"[MT5] Транспортная ошибка RPyC при загрузке {ticker} ({timeframe}): {exc} "
                        f"— сброс моста и прерывание цикла загрузки."
                    )
                    self._reset_current_mt5_bridge()
                    raise
                logger.error(f"[MT5] Ошибка загрузки {ticker} ({timeframe}): {exc}")

        logger.info(f"[MT5] Успешно обработано {len(results)}/{len(symbols)} пар на таймфрейме {timeframe}.")
        return results

    def fetch_aligned_ohlcv(
        self,
        symbols: List[str],
        *,
        macro_timeframe: str = config.MACRO_TIMEFRAME,
        micro_timeframe: str = config.MICRO_TIMEFRAME,
        macro_lookback: int = config.MACRO_LOOKBACK,
        micro_lookback: int = config.MICRO_LOOKBACK,
        drop_incomplete_bar: bool = True,
        enforce_freshness: bool = False,
        max_trading_lag_hours: float = 4.0,
        max_retries: int = 3,
        retry_delay_sec: float = 0.5,
    ) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
        """
        Загружает и валидирует согласованную пару таймфреймов (H1 + M15):
        - сохраняет учёт newly_selected при холодном Market Watch;
        - при обрыве H1 относительно M15 или нехватке баров выполняет ограниченные ретраи;
        - при сохраняющейся неполноте логирует WARNING и отклоняет инструмент из обоих словарей.
        """
        if not symbols:
            self._last_newly_selected_symbols = []
            self._last_newly_selected_count = 0
            self._last_incomplete_symbols = {}
            return {}, {}

        newly_accum: List[str] = []
        incomplete_accum: Dict[str, str] = {}

        def _fetch_one(target_syms: List[str], tf: str, lb: int) -> Dict[str, pd.DataFrame]:
            if self.source == "mt5":
                res = self._fetch_ohlcv_mt5(
                    symbols=target_syms,
                    timeframe=tf,
                    lookback=lb,
                    drop_incomplete_bar=drop_incomplete_bar,
                    enforce_freshness=enforce_freshness,
                    max_retries=max_retries,
                    retry_delay_sec=retry_delay_sec,
                    max_h1_m15_lag_hours=max_trading_lag_hours,
                )
            else:
                res = self.fetch_ohlcv(
                    symbols=target_syms,
                    timeframe=tf,
                    lookback=lb,
                    drop_incomplete_bar=drop_incomplete_bar,
                    enforce_freshness=enforce_freshness,
                )
            for s in self._last_newly_selected_symbols:
                if s not in newly_accum:
                    newly_accum.append(s)
            incomplete_accum.update(self._last_incomplete_symbols)
            return res

        raw_macro = _fetch_one(symbols, macro_timeframe, macro_lookback)
        raw_micro = _fetch_one(symbols, micro_timeframe, micro_lookback)

        aligned_macro: Dict[str, pd.DataFrame] = {}
        aligned_micro: Dict[str, pd.DataFrame] = {}
        attempts = max(1, int(max_retries))

        for ticker in symbols:
            df_h1 = raw_macro.get(ticker)
            df_m15 = raw_micro.get(ticker)
            ok, reason = self.validate_h1_m15_alignment(
                df_h1,
                df_m15,
                min_bars_1h=macro_lookback,
                min_bars_15m=micro_lookback,
                max_trading_lag_hours=max_trading_lag_hours,
            )
            if not ok and ticker not in incomplete_accum:
                for retry_idx in range(1, attempts):
                    if retry_delay_sec > 0.0:
                        time.sleep(retry_delay_sec)
                    retry_h1 = _fetch_one([ticker], macro_timeframe, macro_lookback)
                    retry_m15 = _fetch_one([ticker], micro_timeframe, micro_lookback)
                    df_h1 = retry_h1.get(ticker, df_h1)
                    df_m15 = retry_m15.get(ticker, df_m15)
                    ok, reason = self.validate_h1_m15_alignment(
                        df_h1,
                        df_m15,
                        min_bars_1h=macro_lookback,
                        min_bars_15m=micro_lookback,
                        max_trading_lag_hours=max_trading_lag_hours,
                    )
                    if ok:
                        incomplete_accum.pop(ticker, None)
                        break

            if ok and df_h1 is not None and df_m15 is not None:
                incomplete_accum.pop(ticker, None)
                aligned_macro[ticker] = df_h1
                aligned_micro[ticker] = df_m15
            else:
                final_reason = incomplete_accum.get(ticker) or reason
                incomplete_accum[ticker] = final_reason
                logger.warning(
                    f"[DataProvider] Инструмент {ticker} отклонён из-за неполной/рассинхронизированной истории "
                    f"H1/M15: {final_reason}"
                )

        self._last_newly_selected_symbols = newly_accum
        self._last_newly_selected_count = len(newly_accum)
        self._last_incomplete_symbols = incomplete_accum
        return aligned_macro, aligned_micro

    def fetch_ohlcv(
        self,
        symbols: List[str],
        timeframe: str = "1h",
        lookback: int = config.MACRO_LOOKBACK,
        drop_incomplete_bar: bool = True,
        enforce_freshness: bool = False,
    ) -> Dict[str, pd.DataFrame]:
        """
        Пакетная выгрузка OHLCV данных для списка валютных пар на заданном таймфрейме.
        """
        if not symbols:
            return {}

        if self.source == "mt5":
            return self._fetch_ohlcv_mt5(
                symbols=symbols,
                timeframe=timeframe,
                lookback=lookback,
                drop_incomplete_bar=drop_incomplete_bar,
                enforce_freshness=enforce_freshness,
            )

        logger.info(f"Загрузка Forex котировок для {len(symbols)} пар на таймфрейме {timeframe} (глубина {lookback} свечей)...")

        # Определение периода для yfinance (с запасом на выходные и праздники)
        if timeframe == "1h":
            period = "60d"
        elif timeframe in ("15m", "15min"):
            period = "30d"
        elif timeframe == "5m":
            period = "10d"
        else:
            period = "30d"

        try:
            raw_data = yf.download(
                tickers=symbols,
                period=period,
                interval=timeframe,
                progress=False,
                group_by="ticker",
                auto_adjust=False
            )
        except Exception as e:
            logger.error(f"Ошибка выгрузки данных через yfinance: {e}")
            return {}

        if raw_data is None or raw_data.empty:
            logger.warning(f"yfinance вернул пустой DataFrame для {len(symbols)} пар на {timeframe}.")
            return {}

        results: Dict[str, pd.DataFrame] = {}
        is_multi = isinstance(raw_data.columns, pd.MultiIndex)
        lvl0 = raw_data.columns.get_level_values(0) if is_multi else None
        lvl1 = raw_data.columns.get_level_values(1) if is_multi else None
        bar_delta = self._get_timeframe_delta(timeframe)
        now_naive_utc = datetime.now(timezone.utc).replace(tzinfo=None)

        for ticker in symbols:
            try:
                if is_multi:
                    if ticker in lvl0:
                        df = raw_data[ticker].copy()
                    elif ticker in lvl1:
                        df = raw_data.xs(ticker, axis=1, level=1).copy()
                    else:
                        continue
                elif len(symbols) == 1:
                    df = raw_data.copy()
                else:
                    continue

                # Приведение названий колонок к нижнему регистру
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = [
                        str(c[-1] if str(c[-1]).lower() in ("open", "high", "low", "close", "volume") else c[0]).lower()
                        for c in df.columns
                    ]
                else:
                    df.columns = [str(c).lower() for c in df.columns]

                required_cols = ["open", "high", "low", "close"]
                if not all(col in df.columns for col in required_cols):
                    logger.warning(f"Отсутствуют обязательные OHLC колонки для {ticker} на {timeframe}")
                    continue

                df = df[required_cols].copy()
                df["timestamps"] = pd.to_datetime(df.index, utc=True).tz_localize(None)
                df = self._sanitize_ohlc_df(df)

                # Сначала строго отбрасываем ВСЕ незакрытые live-свечи (и дублирующие тиковые строки Yahoo),
                # и только ПОСЛЕ этого проверяем len(df) >= lookback — исключает утечку при len == lookback!
                if drop_incomplete_bar:
                    while not df.empty and (pd.Timestamp(df["timestamps"].iloc[-1]) + bar_delta > now_naive_utc):
                        dropped_ts = df["timestamps"].iloc[-1]
                        df = df.iloc[:-1]
                        logger.debug(
                            f"{ticker} ({timeframe}): отброшена незакрытая live-свеча {dropped_ts} UTC"
                        )

                if len(df) < lookback:
                    logger.warning(f"Недостаточно данных для {ticker} на {timeframe}: получено {len(df)} из {lookback}")
                    continue

                # Берем ровно последние lookback закрытых свечей
                df = df.iloc[-lookback:].reset_index(drop=True)

                if enforce_freshness:
                    is_fresh, _ = self.check_data_freshness(df, timeframe)
                    if not is_fresh:
                        logger.warning(f"Пропуск {ticker} ({timeframe}): котировки yfinance устарели.")
                        continue

                # На Forex Yahoo Finance возвращает нулевой или спорадический тиковый объем;
                # фиксируем 0.0 для консистентной нормализации в Kronos без ложных выбросов.
                df["volume"] = 0.0
                df["amount"] = 0.0

                feature_cols = ["open", "high", "low", "close", "volume", "amount"]
                df[feature_cols] = df[feature_cols].astype(np.float64)

                results[ticker] = df

            except Exception as e:
                logger.error(f"Ошибка обработки данных для {ticker}: {e}")

        logger.info(f"Успешно обработано {len(results)}/{len(symbols)} пар на таймфрейме {timeframe}.")
        return results

    @staticmethod
    def _is_forex_weekend_closed(ts: pd.Timestamp) -> bool:
        """
        Рынок Forex закрыт на выходные с учётом US DST (Пт 21:00/22:00 UTC .. Вс 21:00/22:00 UTC).
        """
        return is_forex_weekend_closed(ts.to_pydatetime())

    @classmethod
    def prepare_timestamps(cls, df: pd.DataFrame, pred_len: int = 24, freq: str = "1h") -> Tuple[pd.Series, pd.Series]:
        """
        Формирует x_timestamp (исторические UTC) и y_timestamp (будущие торговые UTC метки
        с пропуском выходного закрытия Forex) для Kronos.
        """
        if df.empty or "timestamps" not in df.columns:
            raise ValueError("DataFrame пуст или не содержит колонку 'timestamps'")

        x_timestamp = pd.Series(pd.to_datetime(df["timestamps"], utc=True).dt.tz_localize(None)).reset_index(drop=True)
        last_time = x_timestamp.iloc[-1]

        delta = cls._get_timeframe_delta(freq)

        y_dates: List[pd.Timestamp] = []
        cursor = last_time
        while len(y_dates) < pred_len:
            cursor = cursor + delta
            if not cls._is_forex_weekend_closed(cursor):
                y_dates.append(cursor)

        y_timestamp = pd.Series(y_dates).reset_index(drop=True)
        return x_timestamp, y_timestamp
