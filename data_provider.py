import logging
from datetime import datetime, timezone
from typing import Any, List, Dict, Tuple, Optional
import pandas as pd
import numpy as np
import yfinance as yf

import config

logger = logging.getLogger("DataProvider")


class DataProvider:
    """
    Провайдер рыночных данных для валютных пар Forex.
    Поддерживает два источника:
    - "yfinance" (Yahoo Finance)
    - "mt5" (прямые свечи и котировки терминала MetaTrader 5 на Windows)
    """
    def __init__(
        self,
        pairs: Optional[List[str]] = None,
        source: Optional[str] = None,
        mt5_broker: Optional[Any] = None,
    ):
        self.pairs = pairs or config.FOREX_PAIRS
        self.source = (source or getattr(config, "DATA_SOURCE", "yfinance")).strip().lower()
        self.mt5_broker = mt5_broker
        self._mt5_symbol_cache: Optional[List[str]] = None

    @staticmethod
    def get_display_symbol(ticker: str) -> str:
        """
        Преобразует тикер ('EURUSD=X', 'XAUUSD', 'US500', 'USTEC') в читаемый вид.
        """
        raw = ticker.strip().upper().replace("=X", "")
        if any(raw.startswith(p) for p in ("XAU", "XAG", "XPT", "XPD")) and len(raw) == 6:
            return f"{raw[:3]}/{raw[3:]}"
        if len(raw) == 6 and raw.isalpha():
            return f"{raw[:3]}/{raw[3:]}"
        return raw

    @staticmethod
    def get_pip_size(symbol: str) -> float:
        """
        Размер 1 пипса / пункта:
        - Золото / платина / палладий (XAU, XPT, XPD): 0.1
        - Серебро (XAG): 0.01
        - Индексы (US500, USTEC, US30, DE40, UK100, JPN225 и т.д.): 1.0
        - Валютные пары с JPY: 0.01
        - Стандартные валютные пары Forex: 0.0001
        """
        s = symbol.strip().upper().replace("=X", "").replace("/", "")
        if s.startswith(("XAU", "XPT", "XPD")):
            return 0.1
        if s.startswith("XAG"):
            return 0.01
        if any(ch.isdigit() for ch in s) or s in ("USTEC", "NAS100", "SPX500", "DOW30"):
            return 1.0
        if "JPY" in s:
            return 0.01
        return 0.0001

    @staticmethod
    def get_price_decimals(symbol: str) -> int:
        """
        Количество знаков после запятой для отображения котировки.
        """
        s = symbol.strip().upper().replace("=X", "").replace("/", "")
        if s.startswith(("XAU", "XPT", "XPD")):
            return 2
        if s.startswith("XAG"):
            return 3
        if any(ch.isdigit() for ch in s) or s in ("USTEC", "NAS100", "SPX500", "DOW30"):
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
        """Возвращает модуль MetaTrader5, инициализируя подключение при необходимости."""
        try:
            import MetaTrader5 as mt5
        except ImportError as exc:
            raise RuntimeError("Пакет MetaTrader5 не установлен в текущем окружении.") from exc

        if mt5.terminal_info() is None:
            term_path = getattr(config, "MT5_TERMINAL_PATH", None)
            ok = mt5.initialize(path=term_path) if term_path else mt5.initialize()
            if not ok:
                raise RuntimeError(f"Не удалось инициализировать MT5 для загрузки свечей: {mt5.last_error()}")
        return mt5

    def _resolve_mt5_symbol(self, mt5: Any, ticker: str) -> Optional[str]:
        if self.mt5_broker is not None and hasattr(self.mt5_broker, "resolve_symbol"):
            return self.mt5_broker.resolve_symbol(ticker)

        if self._mt5_symbol_cache is None:
            syms = mt5.symbols_get()
            self._mt5_symbol_cache = [s.name for s in syms] if syms else []

        base = ticker.strip().upper().replace("=X", "").replace("/", "")
        for name in self._mt5_symbol_cache:
            if name.upper() == base:
                mt5.symbol_select(name, True)
                return name
        candidates = [n for n in self._mt5_symbol_cache if n.upper().startswith(base) and len(n) <= len(base) + 6]
        if candidates:
            candidates.sort(key=len)
            mt5.symbol_select(candidates[0], True)
            return candidates[0]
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

        age_hours = max(0.0, (now_ts - last_ts).total_seconds() / 3600.0)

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

        # Вычитаем часы, попавшие на выходное закрытие Forex (Пт 22:00 — Вс 22:00 UTC)
        effective_age_hours = age_hours
        if now_ts > last_ts:
            weekend_closed_hours = 0.0
            # Находим все пятницы 22:00 UTC, которые могут пересекать [last_ts, now_ts]
            first_day = last_ts.normalize() - pd.Timedelta(days=last_ts.weekday())
            fri_close = first_day + pd.Timedelta(days=4, hours=22)
            while fri_close < now_ts:
                sun_open = fri_close + pd.Timedelta(hours=48)
                overlap_start = max(last_ts, fri_close)
                overlap_end = min(now_ts, sun_open)
                if overlap_end > overlap_start:
                    weekend_closed_hours += (overlap_end - overlap_start).total_seconds() / 3600.0
                fri_close += pd.Timedelta(days=7)
            effective_age_hours = max(0.0, age_hours - weekend_closed_hours)

        is_fresh = effective_age_hours <= max_age_hours
        if not is_fresh:
            logger.warning(
                f"Устаревшие данные ({timeframe}): последняя свеча {last_ts} UTC, "
                f"возраст {age_hours:.2f}ч (торговый возраст {effective_age_hours:.2f}ч > порога {max_age_hours:.2f}ч)."
            )

        return is_fresh, round(age_hours, 2)

    def _fetch_ohlcv_mt5(
        self,
        symbols: List[str],
        timeframe: str = "1h",
        lookback: int = 496,
        drop_incomplete_bar: bool = True,
    ) -> Dict[str, pd.DataFrame]:
        """Прямая загрузка исторических свечей OHLC из терминала MetaTrader 5."""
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
        start_pos = 1 if drop_incomplete_bar else 0

        logger.info(
            f"[MT5] Загрузка котировок для {len(symbols)} пар на таймфрейме {timeframe} "
            f"(глубина {lookback} свечей, drop_incomplete_bar={drop_incomplete_bar})..."
        )
        results: Dict[str, pd.DataFrame] = {}

        for ticker in symbols:
            try:
                broker_sym = self._resolve_mt5_symbol(mt5, ticker)
                if not broker_sym:
                    logger.warning(f"[MT5] Символ {ticker} отсутствует у брокера, пропускаем.")
                    continue

                rates = mt5.copy_rates_from_pos(broker_sym, mt5_tf, start_pos, lookback)
                if rates is None or len(rates) < lookback:
                    got = 0 if rates is None else len(rates)
                    logger.warning(f"[MT5] Недостаточно баров для {broker_sym} ({timeframe}): {got} из {lookback}")
                    continue

                df = pd.DataFrame(rates)
                df["timestamps"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_localize(None)
                df = df[["open", "high", "low", "close", "timestamps"]].copy()
                df.replace([np.inf, -np.inf], np.nan, inplace=True)
                df.dropna(subset=["open", "high", "low", "close"], inplace=True)
                df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]

                if len(df) < lookback:
                    logger.warning(f"[MT5] После очистки для {broker_sym} ({timeframe}) осталось {len(df)} из {lookback}")
                    continue

                df = df.iloc[-lookback:].reset_index(drop=True)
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
        lookback: int = 488,
        drop_incomplete_bar: bool = True,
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

                # Очистка от NaN, ±Inf и некорректных <= 0 цен
                df = df[required_cols].copy()
                df.replace([np.inf, -np.inf], np.nan, inplace=True)
                df.dropna(subset=required_cols, inplace=True)
                df = df[(df[required_cols] > 0).all(axis=1)]

                if len(df) < lookback:
                    logger.warning(f"Недостаточно данных для {ticker} на {timeframe}: получено {len(df)} из {lookback}")
                    continue

                # Отбрасываем незакрытую текущую live-свечу, если она еще формируется
                if drop_incomplete_bar and len(df) > lookback:
                    bar_delta = self._get_timeframe_delta(timeframe)
                    last_bar_utc = pd.to_datetime(df.index[-1], utc=True).tz_localize(None)
                    now_naive_utc = datetime.now(timezone.utc).replace(tzinfo=None)
                    if last_bar_utc + bar_delta > now_naive_utc:
                        df = df.iloc[:-1]
                        logger.debug(
                            f"{ticker} ({timeframe}): отброшена незакрытая live-свеча {last_bar_utc} UTC"
                        )

                # Берем ровно последние lookback свечей
                df = df.iloc[-lookback:].copy()

                # Нормализация timestamps к tz-naive UTC
                ts_utc = pd.to_datetime(df.index, utc=True).tz_localize(None)
                df["timestamps"] = ts_utc
                df.reset_index(drop=True, inplace=True)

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
        Рынок Forex закрыт с пятницы ~22:00 UTC до воскресенья ~22:00 UTC.
        """
        wd = ts.weekday()  # Mon=0 .. Fri=4, Sat=5, Sun=6
        if wd == 5:
            return True
        if wd == 4 and ts.hour >= 22:
            return True
        if wd == 6 and ts.hour < 22:
            return True
        return False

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
