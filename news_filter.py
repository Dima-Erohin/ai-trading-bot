import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

import config

logger = logging.getLogger("NewsFilter")

FF_CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
DEFAULT_CACHE_TTL_HOURS = 6.0
DEFAULT_TIMEOUT_SECONDS = 8.0

# Сопоставление эквивалентных кодов валют в календаре (напр. новости CNY двигают USDCNH)
_CURRENCY_ALIASES: Dict[str, Tuple[str, ...]] = {
    "CNH": ("CNH", "CNY"),
    "CNY": ("CNY", "CNH"),
}


class NewsFilter:
    """
    Фильтр экономических новостей (ForexFactory Calendar):
    - загружает события с публичного JSON-эндпоинта ForexFactory (timeout=8s);
    - кеширует календарь в reports/news_calendar_cache.json с TTL 6 часов;
    - при сетевых сбоях безопасно работает на кеше и/или ручном файле news_overrides.json;
    - поддерживает передачу фиксированного списка events в __init__ для детерминированных тестов.
    """

    def __init__(
        self,
        events: Optional[List[Dict[str, Any]]] = None,
        cache_path: Optional[Path] = None,
        overrides_path: Optional[Path] = None,
        cache_ttl_hours: Optional[float] = None,
        timeout: Optional[float] = None,
        calendar_url: str = FF_CALENDAR_URL,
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

        self._memory_events: Optional[List[Dict[str, Any]]] = None
        self._memory_fetched_at: Optional[datetime] = None

    @staticmethod
    def _to_utc(dt: Optional[datetime] = None) -> datetime:
        """Приводит datetime к tz-aware UTC."""
        if dt is None:
            return datetime.now(timezone.utc)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    @staticmethod
    def _parse_event_datetime(raw_date: Any) -> Optional[datetime]:
        """Парсит ISO-дату события (включая смещение вроде -05:00 или суффикс Z) в UTC."""
        if not raw_date or not isinstance(raw_date, str):
            return None
        try:
            text = raw_date.strip()
            if text.endswith("Z"):
                text = text[:-1] + "+00:00"
            dt = datetime.fromisoformat(text)
            if dt.tzinfo is None:
                return dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except ValueError:
            return None

    @staticmethod
    def _extract_currencies(ticker: str) -> Optional[Tuple[str, str]]:
        """Безопасно извлекает (base, quote) из тикера вида 'GBPAUD=X' или 'GBP/AUD'."""
        if not ticker or not isinstance(ticker, str):
            return None
        clean = ticker.strip().upper()
        if clean.endswith("=X"):
            clean = clean[:-2]
        for sep in ("/", "-", "_", " "):
            clean = clean.replace(sep, "")
        if len(clean) == 6 and clean.isalpha():
            return clean[:3], clean[3:]
        return None

    def _read_json_events(self, path: Path) -> Tuple[List[Dict[str, Any]], Optional[datetime]]:
        """Читает события и время кеширования из JSON-файла, не выбрасывая исключений."""
        if not path.exists():
            return [], None
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as exc:
            logger.warning(f"Не удалось прочитать файл календаря {path}: {exc}")
            return [], None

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
        """Атомарно записывает кеш календаря на диск."""
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.cache_path.with_suffix(".json.tmp")
            payload = {
                "fetched_at": fetched_at.isoformat(),
                "events": events,
            }
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self.cache_path)
        except Exception as exc:
            logger.warning(f"Не удалось сохранить кеш новостей в {self.cache_path}: {exc}")

    def _is_cache_fresh(self, fetched_at: Optional[datetime], now_utc: datetime) -> bool:
        """Проверяет, не истек ли TTL кеша."""
        if fetched_at is None:
            return False
        age = now_utc - fetched_at
        return timedelta(0) <= age <= timedelta(hours=self.cache_ttl_hours)

    def _fetch_from_network(self) -> Optional[List[Dict[str, Any]]]:
        """Запрашивает недельный календарь ForexFactory с обработкой любых сетевых сбоев."""
        try:
            headers = {"User-Agent": "KronosForexBot/1.0"}
            resp = requests.get(self.calendar_url, headers=headers, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, list):
                logger.warning("ForexFactory API вернул неожиданный формат (ожидался list).")
                return None
            return [e for e in data if isinstance(e, dict)]
        except Exception as exc:
            logger.warning(f"Ошибка загрузки календаря новостей ForexFactory: {exc}")
            return None

    def _load_overrides(self) -> List[Dict[str, Any]]:
        """Загружает ручные события из news_overrides.json (если файл существует)."""
        events, _ = self._read_json_events(self.overrides_path)
        return events

    def refresh(self, force: bool = False, now_utc: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """
        Возвращает актуальный список событий, используя:
        1) статический список events (если передан в __init__);
        2) свежий in-memory или дисковый кеш (TTL 6 часов);
        3) запрос к ForexFactory JSON API;
        4) офлайн-фолбэк на устаревший кеш и/или news_overrides.json.
        """
        if self._static_events is not None:
            return list(self._static_events)

        now = self._to_utc(now_utc)
        overrides = self._load_overrides()

        if not force and self._memory_events is not None and self._is_cache_fresh(self._memory_fetched_at, now):
            return self._memory_events + overrides

        cached_events, cached_at = self._read_json_events(self.cache_path)
        if not force and cached_events and self._is_cache_fresh(cached_at, now):
            self._memory_events = cached_events
            self._memory_fetched_at = cached_at
            return cached_events + overrides

        remote_events = self._fetch_from_network()
        if remote_events is not None:
            self._memory_events = remote_events
            self._memory_fetched_at = now
            self._write_cache(remote_events, now)
            return remote_events + overrides

        # Офлайн-фолбэк: возвращаем даже просроченный кеш или только ручные overrides
        if cached_events:
            logger.info("Используется офлайн-кеш календаря новостей ForexFactory.")
            self._memory_events = cached_events
            self._memory_fetched_at = cached_at
            return cached_events + overrides

        if self._memory_events is not None:
            return self._memory_events + overrides

        return overrides

    def _iter_parsed_high_impact(self, events: List[Dict[str, Any]]) -> List[Tuple[datetime, str, str, Dict[str, Any]]]:
        """Фильтрует и нормализует High-impact события."""
        parsed: List[Tuple[datetime, str, str, Dict[str, Any]]] = []
        for ev in events:
            if not isinstance(ev, dict):
                continue
            impact = str(ev.get("impact", "")).strip().lower()
            if impact != "high":
                continue

            ev_dt = self._parse_event_datetime(ev.get("date"))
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
        Проверяет, попадает ли какая-либо High-impact новость по базовой/котируемой валюте
        (или 'ALL') в окно [now_utc - after_hours, now_utc + before_hours].
        Возвращает (True, "Новость AUD: RBA Cash Rate через 1.2ч") или (False, "").
        """
        currencies = self._extract_currencies(ticker)
        if currencies is None:
            logger.warning(f"NewsFilter: не удалось определить валюты тикера {ticker!r}")
            return False, ""

        base, quote = currencies
        target_currencies = {"ALL"}
        for ccy in (base, quote):
            target_currencies.update(_CURRENCY_ALIASES.get(ccy, (ccy,)))

        now = self._to_utc(now_utc)
        events = self.refresh(now_utc=now)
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
