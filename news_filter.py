import json
import logging
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

import config
from market_regime import KNOWN_METALS, strip_broker_suffix

logger = logging.getLogger("NewsFilter")

FF_CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
FF_NEXTWEEK_URL = "https://nfs.faireconomy.media/ff_calendar_nextweek.json"
DEFAULT_CACHE_TTL_HOURS = 6.0
DEFAULT_STALE_MAX_HOURS = 24.0
DEFAULT_TIMEOUT_SECONDS = 8.0

# Сопоставление эквивалентных кодов валют в календаре (напр. новости CNY двигают USDCNH)
_CURRENCY_ALIASES: Dict[str, Tuple[str, ...]] = {
    "CNH": ("CNH", "CNY"),
    "CNY": ("CNY", "CNH"),
}

# Сопоставление индексов/сырья с влияющими на них макроэкономическими валютами календаря
_INDEX_NEWS_CURRENCIES: Dict[str, Tuple[str, ...]] = {
    "US500": ("USD",), "SPX500": ("USD",), "SPX": ("USD",),
    "USTEC": ("USD",), "NAS100": ("USD",), "NDX": ("USD",),
    "US30": ("USD",), "DOW30": ("USD",), "DJI": ("USD",),
    "US2000": ("USD",), "USOIL": ("USD",), "UKOIL": ("USD", "GBP"),
    "DE40": ("EUR",), "GER40": ("EUR",), "DAX": ("EUR",),
    "EUSTX50": ("EUR",), "EU50": ("EUR",), "FRA40": ("EUR",),
    "ESP35": ("EUR",), "IT40": ("EUR",), "NETH25": ("EUR",),
    "UK100": ("GBP",), "FTSE": ("GBP",),
    "JPN225": ("JPY",),
    "HK50": ("CNY", "USD"),
    "AUS200": ("AUD",),
    "CA60": ("CAD", "USD"),
    "SWI20": ("CHF",),
}


class NewsFilter:
    """
    Фильтр экономических новостей (ForexFactory Calendar):
    - загружает текущую и следующую неделю (устраняет слепую зону утра понедельника);
    - кеширует календарь в reports/news_calendar_cache.json с TTL 6 часов и экспоненциальным backoff при 429/сбоях;
    - поддерживает fail-closed защиту (блокирует торговлю, если календарь недоступен и кеш устарел >24ч);
    - поддерживает Forex, металлы (с учётом USD), индексы и тикеры с брокерскими суффиксами.
    """

    def __init__(
        self,
        events: Optional[List[Dict[str, Any]]] = None,
        cache_path: Optional[Path] = None,
        overrides_path: Optional[Path] = None,
        cache_ttl_hours: Optional[float] = None,
        timeout: Optional[float] = None,
        calendar_url: str = FF_CALENDAR_URL,
        nextweek_url: Optional[str] = FF_NEXTWEEK_URL,
        fail_closed_on_error: Optional[bool] = None,
        block_holidays: bool = False,
    ):
        self._static_events: Optional[List[Dict[str, Any]]] = (
            list(events) if events is not None else None
        )

        reports_dir = Path(getattr(config, "REPORTS_DIR", Path("reports")))
        base_dir = Path(getattr(config, "BASE_DIR", Path(".")))

        self.cache_path: Path = Path(cache_path) if cache_path else reports_dir / "news_calendar_cache.json"
        self.overrides_path: Path = (
            Path(overrides_path) if overrides_path else base_dir / "news_overrides.json"
        )
        self.cache_ttl_hours: float = float(
            getattr(config, "NEWS_CACHE_TTL_HOURS", DEFAULT_CACHE_TTL_HOURS)
            if cache_ttl_hours is None
            else cache_ttl_hours
        )
        self.timeout: float = float(
            getattr(config, "NEWS_FETCH_TIMEOUT", DEFAULT_TIMEOUT_SECONDS)
            if timeout is None
            else timeout
        )
        self.calendar_url: str = calendar_url
        self.nextweek_url: Optional[str] = nextweek_url
        self.fail_closed_on_error: bool = bool(
            getattr(config, "NEWS_FAIL_CLOSED", True)
            if fail_closed_on_error is None
            else fail_closed_on_error
        )
        self.block_holidays: bool = bool(block_holidays)

        self._memory_events: Optional[List[Dict[str, Any]]] = None
        self._memory_fetched_at: Optional[datetime] = None
        self._last_network_fail_at: Optional[datetime] = None
        self._consecutive_net_failures: int = 0
        self._calendar_degraded: bool = False

    @staticmethod
    def _to_utc(dt: Optional[datetime] = None) -> datetime:
        """Приводит datetime к tz-aware UTC."""
        if dt is None:
            return datetime.now(timezone.utc)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    @staticmethod
    def _parse_event_datetime(raw_date: Any, warn_naive: bool = False) -> Optional[datetime]:
        """Парсит ISO-дату события (включая смещение вроде -05:00 или суффикс Z) в UTC."""
        if not raw_date or not isinstance(raw_date, str):
            return None
        try:
            text = raw_date.strip()
            if text.endswith("Z"):
                text = text[:-1] + "+00:00"
            dt = datetime.fromisoformat(text)
            if dt.tzinfo is None:
                if warn_naive:
                    logger.warning(f"NewsFilter: наивная дата без таймзоны '{raw_date}' трактуется как UTC.")
                return dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except ValueError:
            return None

    @staticmethod
    def _extract_currencies(ticker: str) -> Optional[Tuple[str, ...]]:
        """
        Извлекает кортеж валют календаря для Forex, металлов, индексов и тикеров с суффиксами.
        Примеры: 'GBPAUD=X' -> ('GBP', 'AUD'), 'EURUSDm' -> ('EUR', 'USD'),
                 'XAUEUR' -> ('XAU', 'EUR', 'USD'), 'US500.cash' -> ('USD',).
        """
        if not ticker or not isinstance(ticker, str):
            return None
        clean = strip_broker_suffix(ticker)
        if not clean:
            return None
        if clean in _INDEX_NEWS_CURRENCIES:
            return _INDEX_NEWS_CURRENCIES[clean]
        if len(clean) == 6 and clean.isalpha():
            base, quote = clean[:3], clean[3:]
            if base in KNOWN_METALS:
                return (base, quote, "USD") if quote != "USD" else (base, "USD")
            return (base, quote)
        return None

    def _read_json_events(self, path: Path) -> Tuple[Optional[List[Dict[str, Any]]], Optional[datetime]]:
        """Читает события и время кеширования из JSON-файла, не выбрасывая исключений."""
        if not path.exists():
            return None, None
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as exc:
            logger.warning(f"Не удалось прочитать файл календаря {path}: {exc}")
            return None, None

        fetched_at: Optional[datetime] = None
        events: List[Dict[str, Any]] = []

        if isinstance(payload, list):
            events = [e for e in payload if isinstance(e, dict)]
        elif isinstance(payload, dict):
            raw_events = payload.get("events", [])
            if isinstance(raw_events, list):
                events = [e for e in raw_events if isinstance(e, dict)]
            fetched_at = self._parse_event_datetime(payload.get("fetched_at"))

        if fetched_at is None:
            try:
                mtime = path.stat().st_mtime
                fetched_at = datetime.fromtimestamp(mtime, tz=timezone.utc)
            except OSError:
                fetched_at = None

        return events, fetched_at

    def _write_cache(self, events: List[Dict[str, Any]], fetched_at: datetime) -> None:
        """Атомарно записывает кеш календаря на диск (уникальный temp-файл для Windows)."""
        tmp_path = None
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.cache_path.with_name(f"{self.cache_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
            payload = {
                "fetched_at": fetched_at.isoformat(),
                "events": events,
            }
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self.cache_path)
        except Exception as exc:
            logger.warning(f"Не удалось сохранить кеш новостей в {self.cache_path}: {exc}")
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def _is_cache_fresh(self, fetched_at: Optional[datetime], now_utc: datetime, max_hours: Optional[float] = None) -> bool:
        """Проверяет, не истек ли TTL кеша (с допуском 5 мин на обратную NTP-коррекцию часов)."""
        if fetched_at is None:
            return False
        limit = self.cache_ttl_hours if max_hours is None else max_hours
        age = now_utc - fetched_at
        return -timedelta(minutes=5) <= age <= timedelta(hours=limit)

    def _in_network_backoff(self, now_utc: datetime) -> bool:
        if self._last_network_fail_at is None or self._consecutive_net_failures <= 0:
            return False
        cooldown_sec = min(300.0 * (2 ** (self._consecutive_net_failures - 1)), 3600.0)
        return (now_utc - self._last_network_fail_at).total_seconds() < cooldown_sec

    def _fetch_single_url(self, url: str) -> Optional[List[Dict[str, Any]]]:
        try:
            headers = {"User-Agent": "KronosForexBot/1.0"}
            resp = requests.get(url, headers=headers, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, list):
                logger.warning(f"ForexFactory API ({url}) вернул неожиданный формат (ожидался list).")
                return None
            return [e for e in data if isinstance(e, dict)]
        except Exception as exc:
            logger.warning(f"Ошибка загрузки календаря новостей ({url}): {exc}")
            return None

    def _fetch_from_network(self) -> Optional[List[Dict[str, Any]]]:
        """Запрашивает текущую и (опционально) следующую неделю календаря ForexFactory."""
        this_week = self._fetch_single_url(self.calendar_url)
        if this_week is None:
            return None

        merged = list(this_week)
        if self.nextweek_url and self.nextweek_url != self.calendar_url:
            next_week = self._fetch_single_url(self.nextweek_url)
            if next_week:
                seen = {
                    (str(e.get("date", "")), str(e.get("country", "")), str(e.get("title", "")))
                    for e in merged
                }
                for ev in next_week:
                    key = (str(ev.get("date", "")), str(ev.get("country", "")), str(ev.get("title", "")))
                    if key not in seen:
                        seen.add(key)
                        merged.append(ev)
        return merged

    def _load_overrides(self) -> List[Dict[str, Any]]:
        """Загружает ручные события из news_overrides.json (если файл существует)."""
        events, _ = self._read_json_events(self.overrides_path)
        return events or []

    def refresh(self, force: bool = False, now_utc: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """
        Возвращает актуальный список событий с учётом кеша, backoff и отслеживания деградации фида.
        """
        if self._static_events is not None:
            self._calendar_degraded = False
            return list(self._static_events)

        now = self._to_utc(now_utc)
        overrides = self._load_overrides()

        if not force and self._memory_events is not None and self._is_cache_fresh(self._memory_fetched_at, now):
            self._calendar_degraded = False
            return self._memory_events + overrides

        cached_events, cached_at = self._read_json_events(self.cache_path)
        if not force and cached_events is not None and self._is_cache_fresh(cached_at, now):
            self._memory_events = cached_events
            self._memory_fetched_at = cached_at
            self._calendar_degraded = False
            return cached_events + overrides

        remote_events = None
        if force or not self._in_network_backoff(now):
            remote_events = self._fetch_from_network()
            if remote_events is not None:
                self._consecutive_net_failures = 0
                self._last_network_fail_at = None
                self._memory_events = remote_events
                self._memory_fetched_at = now
                self._calendar_degraded = False
                self._write_cache(remote_events, now)
                return remote_events + overrides
            else:
                self._consecutive_net_failures += 1
                self._last_network_fail_at = now

        # Офлайн-фолбэк: кэш считается приемлемым, если ему <= 24 часов; иначе помечаем деградацию
        if cached_events is not None:
            is_within_grace = self._is_cache_fresh(cached_at, now, max_hours=DEFAULT_STALE_MAX_HOURS)
            self._calendar_degraded = not is_within_grace
            self._memory_events = cached_events
            self._memory_fetched_at = cached_at
            if is_within_grace:
                logger.info("Используется резервный кеш календаря новостей ForexFactory (<=24ч).")
            else:
                logger.warning("Кеш календаря новостей устарел (>24ч), сетевой источник недоступен.")
            return cached_events + overrides

        if self._memory_events is not None:
            is_within_grace = self._is_cache_fresh(self._memory_fetched_at, now, max_hours=DEFAULT_STALE_MAX_HOURS)
            self._calendar_degraded = not is_within_grace
            return self._memory_events + overrides

        self._calendar_degraded = True
        return overrides

    def _iter_parsed_high_impact(self, events: List[Dict[str, Any]]) -> List[Tuple[datetime, str, str, Dict[str, Any]]]:
        """Фильтрует и нормализует High-impact (и опционально Holiday) события."""
        parsed: List[Tuple[datetime, str, str, Dict[str, Any]]] = []
        allowed_impacts = {"high", "holiday"} if self.block_holidays else {"high"}
        for ev in events:
            if not isinstance(ev, dict):
                continue
            impact = str(ev.get("impact", "")).strip().lower()
            if impact not in allowed_impacts:
                continue

            ev_dt = self._parse_event_datetime(ev.get("date"), warn_naive=True)
            if ev_dt is None:
                continue

            ev_ccy = str(ev.get("country") or ev.get("currency") or "").strip().upper()
            if not ev_ccy:
                continue

            title = str(ev.get("title") or "High-Impact Event").strip()
            parsed.append((ev_dt, ev_ccy, title, ev))
        return parsed

    def is_currency_blocked_by_news(
        self,
        ticker: str,
        now_utc: Optional[datetime] = None,
        before_hours: float = 3.0,
        after_hours: float = 1.0,
    ) -> Tuple[bool, str]:
        """
        Проверяет, попадает ли какая-либо High-impact новость по валютам инструмента
        (или 'ALL') в окно [now_utc - after_hours, now_utc + before_hours].
        При недоступном/устаревшем (>24ч) календаре и fail_closed_on_error=True блокирует вход.
        """
        currencies = self._extract_currencies(ticker)
        if currencies is None:
            logger.warning(f"NewsFilter: не удалось определить валюты тикера {ticker!r}")
            if self.fail_closed_on_error:
                return True, f"NewsFilter fail-closed: неизвестные валюты инструмента {ticker}"
            return False, ""

        target_currencies = {"ALL"}
        for ccy in currencies:
            target_currencies.update(_CURRENCY_ALIASES.get(ccy, (ccy,)))

        now = self._to_utc(now_utc)
        events = self.refresh(now_utc=now)
        if self._calendar_degraded and self.fail_closed_on_error:
            return True, "NewsFilter fail-closed: календарь новостей недоступен или устарел (>24ч)"

        high_events = self._iter_parsed_high_impact(events)

        matches: List[Tuple[float, str, str]] = []
        for ev_dt, ev_ccy, title, _ in high_events:
            if ev_ccy not in target_currencies:
                continue
            delta_hours = (ev_dt - now).total_seconds() / 3600.0
            if -float(after_hours) <= delta_hours <= float(before_hours):
                matches.append((delta_hours, ev_ccy, title))

        if not matches:
            return False, ""

        # Берем ближайшее по времени событие
        delta_hours, ev_ccy, title = min(matches, key=lambda item: abs(item[0]))
        if delta_hours >= 0:
            reason = f"Новость {ev_ccy}: {title} через {delta_hours:.1f}ч"
        else:
            reason = f"Новость {ev_ccy}: {title} {abs(delta_hours):.1f}ч назад"
        return True, reason

    def get_upcoming_high_impact(
        self,
        now_utc: Optional[datetime] = None,
        hours_ahead: float = 24.0,
    ) -> List[Dict[str, Any]]:
        """
        Возвращает список High-impact событий в ближайшие hours_ahead часов,
        отсортированный по времени наступления.
        """
        now = self._to_utc(now_utc)
        events = self.refresh(now_utc=now)
        high_events = self._iter_parsed_high_impact(events)

        upcoming: List[Tuple[datetime, Dict[str, Any]]] = []
        for ev_dt, ev_ccy, title, raw_ev in high_events:
            delta_hours = (ev_dt - now).total_seconds() / 3600.0
            if 0.0 <= delta_hours <= float(hours_ahead):
                enriched = dict(raw_ev)
                enriched.setdefault("title", title)
                enriched.setdefault("country", ev_ccy)
                enriched["date_utc"] = ev_dt.isoformat()
                enriched["hours_until"] = round(delta_hours, 2)
                upcoming.append((ev_dt, enriched))

        upcoming.sort(key=lambda pair: pair[0])
        return [item[1] for item in upcoming]
