from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import json
import logging
import math
import os
import threading
import uuid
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
DEFAULT_MAX_RETRY_AFTER_SEC = 3600.0
DEFAULT_NEXTWEEK_404_COOLDOWN_SEC = 21600.0  # 6 часов при 404 (фид следующей недели ещё не опубликован)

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

# Глобальные фондовые индексы, чувствительные к макростатистике США (CPI/NFP/FOMC)
_GLOBAL_EQUITY_INDICES = frozenset({
    "DE40", "GER40", "DAX",
    "EUSTX50", "EU50", "FRA40", "ESP35", "IT40", "NETH25",
    "UK100", "FTSE",
    "JPN225", "HK50", "AUS200", "CA60", "SWI20",
})


@dataclass
class _FeedState:
    """Независимое состояние загрузки и свежести отдельного календарного фида (thisweek / nextweek)."""

    events: Optional[List[Dict[str, Any]]] = None
    fetched_at: Optional[datetime] = None
    last_ok: bool = False
    degraded: bool = False
    last_fail_at: Optional[datetime] = None
    consecutive_failures: int = 0
    retry_after_until: Optional[datetime] = None
    last_error: Optional[str] = None
    last_status_code: Optional[int] = None


class NewsFilter:
    """
    Фильтр экономических новостей (ForexFactory Calendar):
    - загружает текущую и следующую неделю с независимым статусом свежести для thisweek и nextweek;
    - кеширует календарь в reports/news_calendar_cache.json с TTL 6 часов, уважает HTTP 429 / Retry-After
      и использует отложенный повтор без блокирующего sleep();
    - поддерживает fail-closed защиту (блокирует торговлю, если календарь недоступен и кеш устарел >24ч,
      а в Пт–Вс также при деградации nextweek);
    - поддерживает Forex, металлы (с учётом USD), глобальные индексы (опционально с USD) и суффиксы брокера.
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
        include_usd_for_global_indices: Optional[bool] = None,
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
        self._include_usd_for_global_indices_override: Optional[bool] = (
            None if include_usd_for_global_indices is None else bool(include_usd_for_global_indices)
        )

        self._lock = threading.RLock()
        self._thisweek_state = _FeedState()
        self._nextweek_state = _FeedState()
        self._last_fetch_meta: Dict[str, Dict[str, Any]] = {}

        # Совместимость со старыми атрибутами
        self._memory_events: Optional[List[Dict[str, Any]]] = None
        self._memory_fetched_at: Optional[datetime] = None
        self._last_network_fail_at: Optional[datetime] = None
        self._consecutive_net_failures: int = 0
        self._calendar_degraded: bool = False

    @property
    def include_usd_for_global_indices(self) -> bool:
        if self._include_usd_for_global_indices_override is not None:
            return self._include_usd_for_global_indices_override
        return bool(getattr(config, "NEWS_INCLUDE_USD_FOR_GLOBAL_INDICES", True))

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
    def _parse_retry_after(
        raw_value: Any,
        now_utc: datetime,
        max_sec: float = DEFAULT_MAX_RETRY_AFTER_SEC,
    ) -> Optional[float]:
        """Парсит заголовок Retry-After (секунды или HTTP-date) с верхним ограничением max_sec."""
        if raw_value is None:
            return None
        text = str(raw_value).strip()
        if not text:
            return None
        try:
            sec = float(text)
            if math.isfinite(sec) and sec >= 0.0:
                return min(max(sec, 1.0), float(max_sec))
        except ValueError:
            pass
        try:
            dt = parsedate_to_datetime(text)
            if dt is not None:
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                else:
                    dt = dt.astimezone(timezone.utc)
                delta = (dt - now_utc).total_seconds()
                if math.isfinite(delta):
                    return min(max(delta, 1.0), float(max_sec))
        except Exception:
            pass
        return None

    @staticmethod
    def _extract_currencies(
        ticker: str,
        include_usd_for_global_indices: Optional[bool] = None,
    ) -> Optional[Tuple[str, ...]]:
        """
        Извлекает кортеж валют календаря для Forex, металлов, индексов и тикеров с суффиксами.
        Примеры: 'GBPAUD=X' -> ('GBP', 'AUD'), 'EURUSDm' -> ('EUR', 'USD'),
                 'XAUEUR' -> ('XAU', 'EUR', 'USD'), 'DE40' -> ('EUR', 'USD').
        """
        if not ticker or not isinstance(ticker, str):
            return None
        clean = strip_broker_suffix(ticker)
        if not clean:
            return None
        if clean in _INDEX_NEWS_CURRENCIES:
            ccys = _INDEX_NEWS_CURRENCIES[clean]
            include_usd = (
                bool(getattr(config, "NEWS_INCLUDE_USD_FOR_GLOBAL_INDICES", True))
                if include_usd_for_global_indices is None
                else bool(include_usd_for_global_indices)
            )
            if include_usd and clean in _GLOBAL_EQUITY_INDICES and "USD" not in ccys:
                return ccys + ("USD",)
            return ccys
        if len(clean) == 6 and clean.isalpha():
            base, quote = clean[:3], clean[3:]
            if base in KNOWN_METALS:
                return (base, quote, "USD") if quote != "USD" else (base, "USD")
            return (base, quote)
        return None

    @staticmethod
    def _merge_event_lists(
        primary: Optional[List[Dict[str, Any]]],
        secondary: Optional[List[Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        """Объединяет события двух недель с дедупликацией по (date, country, title)."""
        merged: List[Dict[str, Any]] = []
        seen = set()
        for source in (primary or [], secondary or []):
            for ev in source:
                if not isinstance(ev, dict):
                    continue
                key = (str(ev.get("date", "")), str(ev.get("country", "")), str(ev.get("title", "")))
                if key not in seen:
                    seen.add(key)
                    merged.append(ev)
        return merged

    def _is_nextweek_enabled(self) -> bool:
        return bool(self.nextweek_url and self.nextweek_url != self.calendar_url)

    @staticmethod
    def _is_nextweek_required(now_utc: datetime) -> bool:
        """В пятницу–воскресенье (weekday 4, 5, 6) события следующей недели критичны для fail-closed."""
        return now_utc.weekday() in (4, 5, 6)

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

    def _read_cache_payload(self) -> Optional[Dict[str, Any]]:
        """Читает структурированный кеш календаря (поддерживает и legacy, и раздельный thisweek/nextweek формат)."""
        if not self.cache_path.exists():
            return None
        try:
            with open(self.cache_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as exc:
            logger.warning(f"Не удалось прочитать файл календаря {self.cache_path}: {exc}")
            return None

        if isinstance(payload, dict) and ("thisweek" in payload or "nextweek" in payload):
            tw = payload.get("thisweek") if isinstance(payload.get("thisweek"), dict) else {}
            nw = payload.get("nextweek") if isinstance(payload.get("nextweek"), dict) else {}
            tw_events = tw.get("events")
            nw_events = nw.get("events")
            return {
                "structured": True,
                "thisweek_events": [e for e in tw_events if isinstance(e, dict)] if isinstance(tw_events, list) else None,
                "thisweek_fetched_at": self._parse_event_datetime(tw.get("fetched_at")),
                "nextweek_events": [e for e in nw_events if isinstance(e, dict)] if isinstance(nw_events, list) else None,
                "nextweek_fetched_at": self._parse_event_datetime(nw.get("fetched_at")),
            }

        events, fetched_at = self._read_json_events(self.cache_path)
        if events is None:
            return None
        return {
            "structured": False,
            "events": events,
            "fetched_at": fetched_at,
        }

    def _write_cache(self, events: List[Dict[str, Any]], fetched_at: Optional[datetime]) -> None:
        """Атомарно записывает кеш календаря на диск с раздельными метаданными thisweek и nextweek."""
        tmp_path = None
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.cache_path.with_name(f"{self.cache_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
            payload = {
                "fetched_at": fetched_at.isoformat() if fetched_at is not None else None,
                "events": events,
                "thisweek": {
                    "fetched_at": (
                        self._thisweek_state.fetched_at.isoformat()
                        if self._thisweek_state.fetched_at is not None
                        else None
                    ),
                    "events": self._thisweek_state.events,
                },
                "nextweek": {
                    "fetched_at": (
                        self._nextweek_state.fetched_at.isoformat()
                        if self._nextweek_state.fetched_at is not None
                        else None
                    ),
                    "events": self._nextweek_state.events,
                },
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

    @staticmethod
    def _in_feed_backoff(state: _FeedState, now_utc: datetime) -> bool:
        if state.retry_after_until is not None:
            return now_utc < state.retry_after_until
        if state.last_fail_at is None or state.consecutive_failures <= 0:
            return False
        cooldown_sec = min(300.0 * (2 ** (state.consecutive_failures - 1)), 3600.0)
        return (now_utc - state.last_fail_at).total_seconds() < cooldown_sec

    def _in_network_backoff(self, now_utc: datetime) -> bool:
        return self._in_feed_backoff(self._thisweek_state, now_utc)

    @staticmethod
    def _extract_retry_after_header(resp: Any) -> Any:
        headers = getattr(resp, "headers", None)
        if not headers:
            return None
        try:
            for key in ("Retry-After", "retry-after", "RETRY-AFTER"):
                val = headers.get(key)
                if val is not None:
                    return val
            for k, v in headers.items():
                if str(k).lower() == "retry-after":
                    return v
        except Exception:
            pass
        return None

    def _fetch_single_url(self, url: str, now_utc: Optional[datetime] = None) -> Optional[List[Dict[str, Any]]]:
        now = self._to_utc(now_utc)
        self._last_fetch_meta[url] = {
            "status_code": None,
            "retry_after_sec": None,
            "error": None,
        }
        try:
            headers = {"User-Agent": "QweserTradingBot/1.0"}
            resp = requests.get(url, headers=headers, timeout=self.timeout)
            status_code = getattr(resp, "status_code", None)
            if status_code == 429:
                raw_ra = self._extract_retry_after_header(resp)
                ra_sec = self._parse_retry_after(raw_ra, now)
                self._last_fetch_meta[url] = {
                    "status_code": 429,
                    "retry_after_sec": ra_sec,
                    "error": f"HTTP 429 Too Many Requests (Retry-After={raw_ra!r})",
                }
                logger.warning(
                    f"ForexFactory API ({url}) вернул HTTP 429 (Retry-After={raw_ra!r}, "
                    f"отложенный повтор через {ra_sec if ra_sec is not None else 'backoff'}с)."
                )
                return None

            if status_code == 404 and self.nextweek_url and url == self.nextweek_url:
                cooldown_sec = float(DEFAULT_NEXTWEEK_404_COOLDOWN_SEC)
                self._last_fetch_meta[url] = {
                    "status_code": 404,
                    "retry_after_sec": cooldown_sec,
                    "error": "HTTP 404 Not Found (nextweek feed not published yet)",
                }
                logger.info(
                    f"ForexFactory API ({url}) вернул HTTP 404 (фид следующей недели ещё не опубликован); "
                    f"повторная попытка через {cooldown_sec / 3600.0:.1f}ч."
                )
                return None

            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, list):
                self._last_fetch_meta[url] = {
                    "status_code": status_code,
                    "retry_after_sec": None,
                    "error": "Unexpected payload format (expected list)",
                }
                logger.warning(f"ForexFactory API ({url}) вернул неожиданный формат (ожидался list).")
                return None
            self._last_fetch_meta[url] = {
                "status_code": status_code or 200,
                "retry_after_sec": None,
                "error": None,
            }
            return [e for e in data if isinstance(e, dict)]
        except Exception as exc:
            resp_obj = getattr(exc, "response", None)
            status_code = getattr(resp_obj, "status_code", None) if resp_obj is not None else None
            ra_sec: Optional[float] = None
            if status_code == 429:
                ra_sec = self._parse_retry_after(self._extract_retry_after_header(resp_obj), now)
            elif status_code == 404 and self.nextweek_url and url == self.nextweek_url:
                ra_sec = float(DEFAULT_NEXTWEEK_404_COOLDOWN_SEC)
                self._last_fetch_meta[url] = {
                    "status_code": 404,
                    "retry_after_sec": ra_sec,
                    "error": str(exc),
                }
                logger.info(
                    f"ForexFactory API ({url}) вернул HTTP 404 (фид следующей недели ещё не опубликован); "
                    f"повторная попытка через {ra_sec / 3600.0:.1f}ч."
                )
                return None
            self._last_fetch_meta[url] = {
                "status_code": status_code,
                "retry_after_sec": ra_sec,
                "error": str(exc),
            }
            logger.warning(f"Ошибка загрузки календаря новостей ({url}): {exc}")
            return None

    def _fetch_from_network(self) -> Optional[List[Dict[str, Any]]]:
        """Совместимый хелпер: запрашивает текущую и (опционально) следующую неделю."""
        this_week = self._fetch_single_url(self.calendar_url)
        if this_week is None:
            return None
        next_week = None
        if self._is_nextweek_enabled():
            next_week = self._fetch_single_url(self.nextweek_url)  # type: ignore[arg-type]
        return self._merge_event_lists(this_week, next_week)

    def _load_overrides(self) -> List[Dict[str, Any]]:
        """Загружает ручные события из news_overrides.json (если файл существует)."""
        events, _ = self._read_json_events(self.overrides_path)
        return events or []

    def _apply_feed_failure(self, state: _FeedState, url: str, now: datetime) -> None:
        meta = self._last_fetch_meta.get(url) or {}
        state.last_ok = False
        state.consecutive_failures += 1
        state.last_fail_at = now
        state.last_error = meta.get("error") or "Network fetch failed"
        state.last_status_code = meta.get("status_code")
        ra_sec = meta.get("retry_after_sec")
        if ra_sec is not None:
            state.retry_after_until = now + timedelta(seconds=float(ra_sec))
        else:
            state.retry_after_until = None
        state.degraded = not (
            state.events is not None
            and self._is_cache_fresh(state.fetched_at, now, max_hours=DEFAULT_STALE_MAX_HOURS)
        )

    def _apply_feed_success(self, state: _FeedState, events: List[Dict[str, Any]], now: datetime) -> None:
        state.events = list(events)
        state.fetched_at = now
        state.last_ok = True
        state.degraded = False
        state.consecutive_failures = 0
        state.last_fail_at = None
        state.retry_after_until = None
        state.last_error = None
        state.last_status_code = 200

    def _sync_compat_fields(self, now: datetime) -> None:
        """Синхронизирует агрегированные поля и флаг общей деградации с учётом дня недели."""
        nextweek_enabled = self._is_nextweek_enabled()
        tw = self._thisweek_state
        nw = self._nextweek_state

        tw_grace = tw.events is not None and self._is_cache_fresh(tw.fetched_at, now, max_hours=DEFAULT_STALE_MAX_HOURS)
        tw.degraded = not tw_grace

        if nextweek_enabled:
            nw_grace = nw.events is not None and self._is_cache_fresh(nw.fetched_at, now, max_hours=DEFAULT_STALE_MAX_HOURS)
            nw.degraded = not nw_grace
        else:
            nw.degraded = False

        if tw.events is not None or (nextweek_enabled and nw.events is not None):
            self._memory_events = self._merge_event_lists(tw.events, nw.events if nextweek_enabled else None)
        else:
            self._memory_events = None
        self._memory_fetched_at = tw.fetched_at
        self._last_network_fail_at = tw.last_fail_at
        self._consecutive_net_failures = tw.consecutive_failures

        nextweek_required = nextweek_enabled and self._is_nextweek_required(now)
        self._calendar_degraded = bool(tw.degraded or (nextweek_required and nw.degraded))

    def get_calendar_status(self, now_utc: Optional[datetime] = None) -> Dict[str, Any]:
        """Возвращает независимый статус свежести и деградации для thisweek и nextweek."""
        now = self._to_utc(now_utc)
        with self._lock:
            if self._static_events is not None:
                static_info = {
                    "ok": True,
                    "fresh": True,
                    "degraded": False,
                    "fetched_at": None,
                    "retry_after_until": None,
                    "consecutive_failures": 0,
                    "last_error": None,
                    "events_count": len(self._static_events),
                }
                return {
                    "thisweek": dict(static_info),
                    "nextweek": dict(static_info),
                    "degraded": False,
                }

            nextweek_enabled = self._is_nextweek_enabled()

            def _fmt(st: _FeedState, enabled: bool = True) -> Dict[str, Any]:
                if not enabled:
                    return {
                        "ok": True,
                        "fresh": True,
                        "degraded": False,
                        "fetched_at": None,
                        "retry_after_until": None,
                        "consecutive_failures": 0,
                        "last_error": None,
                        "events_count": 0,
                    }
                fresh = st.events is not None and self._is_cache_fresh(st.fetched_at, now)
                return {
                    "ok": bool(st.last_ok and fresh) if st.last_fail_at is None else bool(st.last_ok),
                    "fresh": fresh,
                    "degraded": bool(st.degraded),
                    "fetched_at": st.fetched_at.isoformat() if st.fetched_at is not None else None,
                    "retry_after_until": (
                        st.retry_after_until.isoformat() if st.retry_after_until is not None else None
                    ),
                    "consecutive_failures": st.consecutive_failures,
                    "last_error": st.last_error,
                    "events_count": len(st.events) if st.events is not None else 0,
                }

            return {
                "thisweek": _fmt(self._thisweek_state, True),
                "nextweek": _fmt(self._nextweek_state, nextweek_enabled),
                "degraded": bool(self._calendar_degraded),
            }

    def refresh(self, force: bool = False, now_utc: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """
        Возвращает актуальный список событий с независимым кешированием thisweek и nextweek,
        учётом HTTP 429 / Retry-After и отслеживанием деградации фида.
        Сетевые вызовы выполняются вне self._lock.
        """
        if self._static_events is not None:
            with self._lock:
                self._calendar_degraded = False
                self._thisweek_state.degraded = False
                self._nextweek_state.degraded = False
            return list(self._static_events)

        now = self._to_utc(now_utc)
        overrides = self._load_overrides()
        nextweek_enabled = self._is_nextweek_enabled()

        # Шаг 1: чтение текущего состояния и дискового кеша под коротким замком
        with self._lock:
            disk_cache = self._read_cache_payload()
            if disk_cache is not None:
                if disk_cache.get("structured"):
                    tw_disk_at = disk_cache.get("thisweek_fetched_at")
                    tw_disk_ev = disk_cache.get("thisweek_events")
                    if tw_disk_ev is not None and (
                        self._thisweek_state.fetched_at is None
                        or (tw_disk_at is not None and tw_disk_at > self._thisweek_state.fetched_at)
                    ):
                        self._thisweek_state.events = tw_disk_ev
                        self._thisweek_state.fetched_at = tw_disk_at
                        if self._is_cache_fresh(tw_disk_at, now):
                            self._thisweek_state.last_ok = True

                    nw_disk_at = disk_cache.get("nextweek_fetched_at")
                    nw_disk_ev = disk_cache.get("nextweek_events")
                    if nw_disk_ev is not None and (
                        self._nextweek_state.fetched_at is None
                        or (nw_disk_at is not None and nw_disk_at > self._nextweek_state.fetched_at)
                    ):
                        self._nextweek_state.events = nw_disk_ev
                        self._nextweek_state.fetched_at = nw_disk_at
                        if self._is_cache_fresh(nw_disk_at, now):
                            self._nextweek_state.last_ok = True
                else:
                    # Legacy-кеш (единый список events + fetched_at) — сохраняем полную обратную совместимость
                    leg_events = disk_cache.get("events")
                    leg_at = disk_cache.get("fetched_at")
                    if leg_events is not None and (
                        self._thisweek_state.fetched_at is None
                        or (leg_at is not None and leg_at > self._thisweek_state.fetched_at)
                    ):
                        self._thisweek_state.events = leg_events
                        self._thisweek_state.fetched_at = leg_at
                        if self._is_cache_fresh(leg_at, now):
                            self._thisweek_state.last_ok = True
                            if nextweek_enabled and self._nextweek_state.fetched_at is None:
                                self._nextweek_state.events = []
                                self._nextweek_state.fetched_at = leg_at
                                self._nextweek_state.last_ok = True

            tw_fresh = (
                self._thisweek_state.events is not None
                and self._is_cache_fresh(self._thisweek_state.fetched_at, now)
            )
            nw_fresh = (
                (not nextweek_enabled)
                or (
                    self._nextweek_state.events is not None
                    and self._is_cache_fresh(self._nextweek_state.fetched_at, now)
                )
            )

            need_tw = force or (not tw_fresh)
            need_nw = nextweek_enabled and (force or (not nw_fresh))

            can_fetch_tw = need_tw and (force or not self._in_feed_backoff(self._thisweek_state, now))
            can_fetch_nw = need_nw and (force or not self._in_feed_backoff(self._nextweek_state, now))

            cal_url = self.calendar_url
            nw_url = self.nextweek_url

        # Шаг 2: сетевые запросы ВНЕ self._lock (никогда не блокируют TradeManager)
        tw_fetched: Optional[List[Dict[str, Any]]] = None
        nw_fetched: Optional[List[Dict[str, Any]]] = None
        tw_attempted = False
        nw_attempted = False

        if can_fetch_tw:
            tw_attempted = True
            tw_fetched = self._fetch_single_url(cal_url, now_utc=now)

        # Если thisweek только что упал при сетевом запросе, не бьём в тот же rate-limited хост вторым запросом
        if can_fetch_nw and nw_url and (not tw_attempted or tw_fetched is not None):
            nw_attempted = True
            nw_fetched = self._fetch_single_url(nw_url, now_utc=now)

        # Шаг 3: обновление состояния и запись кеша под замком
        with self._lock:
            any_success = False
            if tw_attempted:
                if tw_fetched is not None:
                    self._apply_feed_success(self._thisweek_state, tw_fetched, now)
                    any_success = True
                else:
                    self._apply_feed_failure(self._thisweek_state, cal_url, now)

            if nw_attempted and nw_url:
                if nw_fetched is not None:
                    self._apply_feed_success(self._nextweek_state, nw_fetched, now)
                    any_success = True
                else:
                    self._apply_feed_failure(self._nextweek_state, nw_url, now)
            elif can_fetch_nw and tw_attempted and tw_fetched is None:
                # thisweek упал / получил 429 -> nextweek пропущен; пропагируем backoff и Retry-After,
                # чтобы следующий вызов внутри TradeManager._lock не бил в FF_NEXTWEEK_URL (S5 / T23).
                prev_nw_retry_after = self._nextweek_state.retry_after_until
                self._apply_feed_failure(self._nextweek_state, cal_url, now)
                tw_retry_after = self._thisweek_state.retry_after_until
                retry_candidates = [
                    dt
                    for dt in (prev_nw_retry_after, self._nextweek_state.retry_after_until, tw_retry_after)
                    if dt is not None
                ]
                if retry_candidates:
                    self._nextweek_state.retry_after_until = max(retry_candidates)

            self._sync_compat_fields(now)

            if any_success and self._memory_events is not None:
                self._write_cache(self._memory_events, self._thisweek_state.fetched_at or now)
            elif self._thisweek_state.events is not None and not self._thisweek_state.degraded and tw_attempted:
                logger.info("Используется резервный кеш календаря новостей ForexFactory (<=24ч).")
            elif self._thisweek_state.degraded and tw_attempted:
                logger.warning("Кеш календаря новостей устарел (>24ч), сетевой источник недоступен.")

            base_events = list(self._memory_events) if self._memory_events is not None else []
            return base_events + overrides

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
        При недоступном/устаревшем (>24ч) календаре (а в Пт–Вс также при деградации nextweek)
        и fail_closed_on_error=True блокирует вход.
        """
        currencies = self._extract_currencies(
            ticker,
            include_usd_for_global_indices=self.include_usd_for_global_indices,
        )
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
            if not self._thisweek_state.degraded and self._nextweek_state.degraded:
                return True, "NewsFilter fail-closed: календарь следующей недели (nextweek) недоступен или устарел"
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
