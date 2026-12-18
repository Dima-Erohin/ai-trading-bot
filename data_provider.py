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
    ):
        self.pairs = pairs or config.FOREX_PAIRS
        self.source = (source or getattr(config, "DATA_SOURCE", "yfinance")).strip().lower()
        self.mt5_broker = mt5_broker
        self.mt5_bridge_host = mt5_bridge_host
        self.mt5_bridge_port = mt5_bridge_port
        self._mt5_symbol_cache: Optional[List[str]] = None
        self._mt5_utc_offset_hours: Optional[float] = None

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

    def _ensure_mt5_ready(self) -> Any:
        """Возвращает модуль/мост MetaTrader5, инициализируя подключение при необходимости."""
        from mt5_bridge import get_mt5_module, is_mt5_bridge_mode

        mt5 = get_mt5_module(bridge_host=self.mt5_bridge_host, bridge_port=self.mt5_bridge_port)
        with config.MT5_IPC_LOCK:
            if mt5.terminal_info() is None:
                if is_mt5_bridge_mode(bridge_host=self.mt5_bridge_host):
                    ok = mt5.initialize()
                else:
                    term_path = os.getenv("MT5_TERMINAL_PATH", "").strip() or getattr(config, "MT5_TERMINAL_PATH", None)
                    ok = mt5.initialize(path=term_path) if term_path else mt5.initialize()
                if not ok:
                    raise RuntimeError(f"Не удалось инициализировать MT5 для загрузки свечей: {mt5.last_error()}")
        return mt5

    def detect_mt5_server_utc_offset_hours(self, mt5: Any, probe_symbol: Optional[str] = None) -> float:
        """
        Определяет смещение серверного времени MT5 относительно UTC (в часах, обычно +2 зимой / +3 летом).
        Можно переопределить через env MT5_SERVER_UTC_OFFSET_HOURS.
        """
        env_override = getattr(config, "MT5_SERVER_UTC_OFFSET_HOURS", None)
        if env_override is not None:
            return float(env_override)
        if self._mt5_utc_offset_hours is not None:
            return self._mt5_utc_offset_hours

        candidates = []
        if probe_symbol:
            candidates.append(probe_symbol)
        for fallback in ("EURUSD", "GBPUSD", "USDJPY", "XAUUSD"):
            resolved = self._resolve_mt5_symbol(mt5, fallback)
            if resolved and resolved not in candidates:
                candidates.append(resolved)

        now_epoch = time.time()
        now_dt = datetime.now(timezone.utc)

        with config.MT5_IPC_LOCK:
            for sym in candidates:
                tick = mt5.symbol_info_tick(sym)
                if tick is not None and getattr(tick, "time", 0) > 0:
                    diff_sec = float(tick.time) - now_epoch
                    # В будни тик свежий (< 15ч от текущего UTC) — прямое измерение смещения
                    if abs(diff_sec) <= 15 * 3600:
                        offset = float(round(diff_sec / 3600.0))
                        if -12.0 <= offset <= 14.0:
                            self._mt5_utc_offset_hours = offset
                            logger.info(f"[MT5] Автоопределено смещение сервера MT5: UTC{offset:+.0f}h (по тику {sym})")
                            return offset

            # Фолбэк (например, в выходные, когда последний тик был в пятницу):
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
                    self._mt5_utc_offset_hours = inferred
                    logger.info(f"[MT5] Определено смещение сервера MT5 по последнему H1 бару ({sym}): UTC{inferred:+.0f}h")
                    return inferred

        logger.warning("[MT5] Не удалось автоопределить смещение сервера MT5; используется UTC+0h (задайте MT5_SERVER_UTC_OFFSET_HOURS).")
        return 0.0

    def _resolve_mt5_symbol(self, mt5: Any, ticker: str) -> Optional[str]:
        if self.mt5_broker is not None and hasattr(self.mt5_broker, "resolve_symbol"):
            return self.mt5_broker.resolve_symbol(ticker)

        with config.MT5_IPC_LOCK:
            if not self._mt5_symbol_cache:
                syms = mt5.symbols_get()
                if syms:
                    self._mt5_symbol_cache = [s.name for s in syms]
                else:
                    return None

            base = strip_broker_suffix(ticker)
            trade_mode_disabled = getattr(mt5, "SYMBOL_TRADE_MODE_DISABLED", 0)
            trade_mode_full = getattr(mt5, "SYMBOL_TRADE_MODE_FULL", 4)

            def _is_usable(sym_name: str) -> Tuple[bool, int]:
                info = mt5.symbol_info(sym_name)
                if info is None:
                    return False, 0
                mode = int(getattr(info, "trade_mode", trade_mode_full))
                if mode == trade_mode_disabled:
                    return False, 0
                return True, (2 if mode == trade_mode_full else 1)

            for name in self._mt5_symbol_cache:
                if name.upper() == base:
                    ok_mode, _ = _is_usable(name)
                    if ok_mode and mt5.symbol_select(name, True):
                        return name

            # Только допустимые брокерские суффиксы (разделитель или короткий буквенный суффикс, исключая US30 -> US300)
            scored: List[Tuple[int, int, str]] = []
            for n in self._mt5_symbol_cache:
                nu = n.upper()
                if not nu.startswith(base) or len(nu) > len(base) + 6:
                    continue
                tail = nu[len(base):]
                if tail and base[-1].isdigit() and tail[0].isdigit():
                    continue
                ok_mode, prio = _is_usable(n)
                if ok_mode:
                    scored.append((-prio, len(n), n))

            if scored:
                scored.sort()
                for _, _, cand in scored:
                    if mt5.symbol_select(cand, True):
                        return cand
        return None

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

    def _fetch_ohlcv_mt5(
        self,
        symbols: List[str],
        timeframe: str = "1h",
        lookback: int = 496,
        drop_incomplete_bar: bool = True,
        enforce_freshness: bool = False,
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

        logger.info(
            f"[MT5] Загрузка котировок для {len(symbols)} пар на таймфрейме {timeframe} "
            f"(глубина {lookback} свечей, drop_incomplete_bar={drop_incomplete_bar})..."
        )

        # Предварительный прогрев Market Watch: подписываем все символы разом до чтения баров,
        # чтобы терминал успел синхронизировать свежие свечи с сервером брокера.
        resolved_map: Dict[str, str] = {}
        newly_selected = 0
        for ticker in symbols:
            broker_sym = self._resolve_mt5_symbol(mt5, ticker)
            if broker_sym:
                resolved_map[ticker] = broker_sym
                with config.MT5_IPC_LOCK:
                    info = mt5.symbol_info(broker_sym)
                    if info is not None and not getattr(info, "visible", True):
                        mt5.symbol_select(broker_sym, True)
                        newly_selected += 1
        if newly_selected > 0:
            logger.info(f"[MT5] Прогрев Market Watch для {newly_selected} новых символов (ожидание 0.8с)...")
            time.sleep(0.8)

        results: Dict[str, pd.DataFrame] = {}
        now_naive_utc = datetime.now(timezone.utc).replace(tzinfo=None)

        for ticker in symbols:
            try:
                broker_sym = resolved_map.get(ticker)
                if not broker_sym:
                    logger.warning(f"[MT5] Символ {ticker} отсутствует у брокера, пропускаем.")
                    continue

                offset_hours = self.detect_mt5_server_utc_offset_hours(mt5, probe_symbol=broker_sym)
                offset_sec = int(round(offset_hours * 3600))

                df = None
                for read_attempt in range(2):
                    with config.MT5_IPC_LOCK:
                        # Берём с pos=0 и отрезаем ТОЛЬКО действительно незакрытый бар по истинному UTC
                        rates = mt5.copy_rates_from_pos(broker_sym, mt5_tf, 0, fetch_count)

                    if rates is None or len(rates) < lookback:
                        if read_attempt == 0:
                            time.sleep(0.5)
                            continue
                        got = 0 if rates is None else len(rates)
                        logger.warning(f"[MT5] Недостаточно баров для {broker_sym} ({timeframe}): {got} из {lookback}")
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
                        if read_attempt == 0:
                            time.sleep(0.5)
                            continue
                        logger.warning(f"[MT5] После очистки для {broker_sym} ({timeframe}) осталось {len(cand_df)} из {lookback}")
                        df = None
                        break

                    cand_df = cand_df.iloc[-lookback:].reset_index(drop=True)
                    if enforce_freshness:
                        is_fresh, _ = self.check_data_freshness(cand_df, timeframe)
                        if not is_fresh:
                            if read_attempt == 0:
                                # Даём терминалу 0.7с на синхронизацию кэша и пробуем прочитать ещё раз
                                with config.MT5_IPC_LOCK:
                                    mt5.symbol_select(broker_sym, True)
                                time.sleep(0.7)
                                continue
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
                logger.error(f"[MT5] Ошибка загрузки {ticker} ({timeframe}): {exc}")

        logger.info(f"[MT5] Успешно обработано {len(results)}/{len(symbols)} пар на таймфрейме {timeframe}.")
        return results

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
