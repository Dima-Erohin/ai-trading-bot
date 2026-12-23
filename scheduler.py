import argparse
from dataclasses import dataclass
import gzip
import html
import inspect
import json
import logging
import os
import signal
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import requests

import config
from market_regime import is_tradable_session
from telegram_bot import TelegramController

logger = logging.getLogger("AutonomousScheduler")

# Default AI scan hours & tick interval from config.py (single source of truth)
AI_SCAN_HOURS_UTC: Tuple[int, ...] = tuple(getattr(config, "AI_SCAN_HOURS_UTC", (0, 6, 8)))
AI_SCAN_SECOND_UTC: int = 15
AI_SCAN_WINDOW_MINUTES: int = 10
MSK_TZ = timezone(timedelta(hours=3))


def _serialize_ohlcv_map(df_map: Dict[str, pd.DataFrame]) -> Dict[str, Dict[str, List[Any]]]:
    """Компактная сериализация OHLCV DataFrame в JSON-словарь (epoch_s + списки float, pandas 2/3 safe)."""
    out: Dict[str, Dict[str, List[Any]]] = {}
    for ticker, df in df_map.items():
        if df is None or df.empty:
            continue
        ts_utc = pd.to_datetime(df["timestamps"], utc=True)
        ts_sec = [int(t.timestamp()) for t in ts_utc]
        out[str(ticker)] = {
            "t": ts_sec,
            "o": [round(float(x), 6) for x in df["open"].tolist()],
            "h": [round(float(x), 6) for x in df["high"].tolist()],
            "l": [round(float(x), 6) for x in df["low"].tolist()],
            "c": [round(float(x), 6) for x in df["close"].tolist()],
        }
    return out


@dataclass
class AccountProfile:
    """Конфигурация одного изолированного торгового счёта (для single или dual-demo режима)."""
    name: str
    label: str
    risk_per_trade_pct: float = 1.0
    max_total_open_risk_pct: float = 2.0
    daily_max_loss_pct: float = 2.0
    db_path: Optional[str] = None
    bridge_host: Optional[str] = None
    bridge_port: Optional[int] = None
    magic_number: Optional[int] = None
    login: Optional[int] = None
    password: Optional[str] = None
    server: Optional[str] = None


def build_dual_demo_profiles(broker_type: str = "mt5") -> List[AccountProfile]:
    """
    Создаёт стандартную пару профилей для двойного демо-контура:
    - demo_1pct: риск 1.0% / лимит открытого риска 2.0% / дневной Kill-Switch 2.0%
    - demo_2pct: риск 2.0% / лимит открытого риска 4.0% / дневной Kill-Switch 4.0%
    """
    b = (broker_type or "paper").strip().lower()
    prefix = "mt5_demo" if b == "mt5" else "paper"

    def _opt_int(env_key: str) -> Optional[int]:
        raw = os.getenv(env_key, "").strip()
        return int(raw) if raw.isdigit() else None

    r1 = float(os.getenv("RISK_PCT_1", "1.0") or "1.0")
    r2 = float(os.getenv("RISK_PCT_2", "2.0") or "2.0")

    p1 = AccountProfile(
        name="demo_1pct",
        label=f"DEMO {r1:g}%",
        risk_per_trade_pct=r1,
        max_total_open_risk_pct=float(os.getenv("MAX_OPEN_RISK_PCT_1", str(r1 * 2.0))),
        daily_max_loss_pct=float(os.getenv("DAILY_MAX_LOSS_PCT_1", str(r1 * 2.0))),
        db_path=str(config.REPORTS_DIR / f"{prefix}_1pct.db"),
        bridge_host=(os.getenv("MT5_BRIDGE_HOST_1PCT", "mt5-wine-1pct").strip() if b == "mt5" else None),
        bridge_port=(int(os.getenv("MT5_BRIDGE_PORT_1PCT", "18812") or "18812") if b == "mt5" else None),
        magic_number=int(os.getenv("MT5_MAGIC_1PCT", "20261201")),
        login=_opt_int("MT5_LOGIN_1PCT"),
        password=os.getenv("MT5_PASSWORD_1PCT", "").strip() or None,
        server=os.getenv("MT5_SERVER_1PCT", "").strip() or None,
    )
    p2 = AccountProfile(
        name="demo_2pct",
        label=f"DEMO {r2:g}%",
        risk_per_trade_pct=r2,
        max_total_open_risk_pct=float(os.getenv("MAX_OPEN_RISK_PCT_2", str(r2 * 2.0))),
        daily_max_loss_pct=float(os.getenv("DAILY_MAX_LOSS_PCT_2", str(r2 * 2.0))),
        db_path=str(config.REPORTS_DIR / f"{prefix}_2pct.db"),
        bridge_host=(os.getenv("MT5_BRIDGE_HOST_2PCT", "mt5-wine-2pct").strip() if b == "mt5" else None),
        bridge_port=(int(os.getenv("MT5_BRIDGE_PORT_2PCT", "18812") or "18812") if b == "mt5" else None),
        magic_number=int(os.getenv("MT5_MAGIC_2PCT", "20261202")),
        login=_opt_int("MT5_LOGIN_2PCT"),
        password=os.getenv("MT5_PASSWORD_2PCT", "").strip() or None,
        server=os.getenv("MT5_SERVER_2PCT", "").strip() or None,
    )
    return [p1, p2]


def _normalize_utc(now_utc: Optional[datetime] = None) -> datetime:
    """Convert datetime to tz-aware UTC (naive datetimes are treated as UTC)."""
    if now_utc is None:
        return datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        return now_utc.replace(tzinfo=timezone.utc)
    return now_utc.astimezone(timezone.utc)


def _validate_scan_hours(scan_hours: Sequence[int]) -> List[int]:
    unique_sorted = sorted({int(h) for h in scan_hours})
    if not unique_sorted:
        raise ValueError("scan_hours must not be empty")
    for h in unique_sorted:
        if not (0 <= h <= 23):
            raise ValueError(f"Invalid scan hour: {h} (expected 0..23)")
    return unique_sorted


def get_next_ai_scan_utc(
    now_utc: Optional[datetime] = None,
    scan_hours: Sequence[int] = AI_SCAN_HOURS_UTC,
) -> datetime:
    """
    Compute the exact next valid non-weekend/non-rollover AI scan timestamp at HH:00:15 UTC.
    """
    now = _normalize_utc(now_utc)
    hours = _validate_scan_hours(scan_hours)
    base_day = now.replace(hour=0, minute=0, second=0, microsecond=0)

    for day_offset in range(0, 14):
        day_start = base_day + timedelta(days=day_offset)
        for hour in hours:
            candidate = day_start.replace(hour=hour, minute=0, second=AI_SCAN_SECOND_UTC, microsecond=0)
            if candidate <= now:
                continue
            allowed, _, _ = is_tradable_session(
                now_utc=candidate,
                block_weekend=config.BLOCK_WEEKEND,
                block_rollover=config.BLOCK_ROLLOVER,
            )
            if allowed:
                return candidate

    raise RuntimeError(f"Unable to find a tradable AI scan slot within 14 days for scan_hours={hours}")


def should_trigger_ai_scan(
    now_utc: datetime,
    last_scan_slot: Optional[str],
    scan_hours: Sequence[int] = AI_SCAN_HOURS_UTC,
) -> Tuple[bool, str]:
    """
    Determine whether an AI scan should trigger at `now_utc`.

    Returns `(True, "YYYY-MM-DD HH")` when:
    - `now_utc.hour` is in `scan_hours`
    - `now_utc.minute < 10`
    - `now_utc.second >= 15` or `now_utc.minute >= 1`
    - `last_scan_slot != slot`
    - `is_tradable_session(now_utc)` is allowed (not weekend / rollover)
    """
    now = _normalize_utc(now_utc)
    hours = _validate_scan_hours(scan_hours)
    slot = now.strftime("%Y-%m-%d %H")

    if now.hour not in hours:
        return (False, slot)

    if now.minute >= AI_SCAN_WINDOW_MINUTES:
        return (False, slot)

    if now.minute == 0 and now.second < AI_SCAN_SECOND_UTC:
        return (False, slot)

    if last_scan_slot == slot:
        return (False, slot)

    allowed, _, _ = is_tradable_session(
        now_utc=now,
        block_weekend=config.BLOCK_WEEKEND,
        block_rollover=config.BLOCK_ROLLOVER,
    )
    if not allowed:
        return (False, slot)

    return (True, slot)


def _instantiate_with_supported_kwargs(cls: Any, **candidates: Any) -> Any:
    """
    Instantiate `cls` passing only keyword arguments accepted by its `__init__`,
    or all non-None candidates if `__init__` accepts `**kwargs`.
    """
    sig = inspect.signature(cls.__init__)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    filtered: Dict[str, Any] = {}
    for k, v in candidates.items():
        if v is None:
            continue
        if accepts_var_kw or k in params:
            filtered[k] = v
    return cls(**filtered)


class AutonomousScheduler:
    """
    Stateful schedule controller tracking AI scan slots and next scan timestamps.
    """

    def __init__(
        self,
        scan_hours: Sequence[int] = AI_SCAN_HOURS_UTC,
        last_scan_slot: Optional[str] = None,
    ):
        self.scan_hours: Tuple[int, ...] = tuple(_validate_scan_hours(scan_hours))
        self.last_scan_slot: Optional[str] = last_scan_slot

    def get_next_scan_utc(self, now_utc: Optional[datetime] = None) -> datetime:
        return get_next_ai_scan_utc(now_utc=now_utc, scan_hours=self.scan_hours)

    def should_trigger(self, now_utc: Optional[datetime] = None) -> Tuple[bool, str]:
        now = _normalize_utc(now_utc)
        return should_trigger_ai_scan(
            now_utc=now,
            last_scan_slot=self.last_scan_slot,
            scan_hours=self.scan_hours,
        )

    def mark_scanned(self, slot: str) -> None:
        self.last_scan_slot = slot


def _validate_live_guard(allow_live: bool, dual_demo: bool = False) -> None:
    """Единая точка проверки двухключевого Live guard и безусловного запрета Live в Dual-Demo."""
    if not allow_live:
        return
    try:
        from mt5_broker import validate_live_trading_guard
    except ImportError:
        if dual_demo or os.getenv("DUAL_DEMO_MODE", "").strip().lower() in ("1", "true", "yes"):
            raise RuntimeError(
                "ЗАЩИТА: Live-торговля (--allow-live) безусловно запрещена в режиме Dual-Demo "
                "(--dual-demo / DUAL_DEMO_MODE=1), даже если установлен ALLOW_LIVE_TRADING=1."
            )
        if os.getenv("ALLOW_LIVE_TRADING", "0").strip() != "1":
            raise RuntimeError(
                "ЗАЩИТА: Для Live-торговли требуются оба ключа: allow_live=True (--allow-live) "
                "и переменная окружения ALLOW_LIVE_TRADING=1."
            )
        return
    validate_live_trading_guard(allow_live=allow_live, dual_demo=dual_demo)


class AutonomousRunner:
    """
    24/7 Two-Contour Autonomous Trading Runner:
    - Contour 1 (Scheduled AI Scan): fetches Kronos signals via local ForexTradingBot
      or remote Kronos API (`POST /api/scan`) and feeds them into TradeManager.
    - Contour 2 (Fast Execution Tick): runs `trade_manager.tick()` every `tick_interval_sec`
      (default 60s) and streams events + command controls via TelegramController.
    """

    def __init__(
        self,
        num_pairs: int = config.NUM_PAIRS_SCAN,
        top_n: int = config.TOP_CANDIDATES_COUNT,
        tick_interval_sec: Optional[int] = None,
        scan_hours: Optional[Sequence[int]] = None,
        kronos_api_url: Optional[str] = None,
        modal_endpoint_url: Optional[str] = None,
        device: Optional[str] = None,
        db_path: Optional[str] = None,
        api_timeout_sec: float = 900.0,
        broker_type: Optional[str] = None,
        mt5_path: Optional[str] = None,
        allow_live: bool = False,
        top_pct: float = 0.25,
        dual_demo: Optional[bool] = None,
        account_profiles: Optional[Sequence[AccountProfile]] = None,
    ):
        self.num_pairs = int(num_pairs)
        self.top_n = int(top_n)
        self.top_pct = float(top_pct)
        raw_tick = getattr(config, "TRADE_TICK_INTERVAL_SEC", 60) if tick_interval_sec is None else tick_interval_sec
        # Ограничиваем интервал <= 300с, чтобы цикл никогда не перешагнул 10-минутное окно скана
        self.tick_interval_sec = max(5, min(int(raw_tick), 300))
        self.modal_endpoint_url = (
            modal_endpoint_url.rstrip("/")
            if modal_endpoint_url
            else os.getenv("MODAL_ENDPOINT_URL", "").strip().rstrip("/") or None
        )
        self.kronos_api_url = (
            kronos_api_url.rstrip("/")
            if kronos_api_url
            else os.getenv("KRONOS_API_URL", "").strip().rstrip("/") or None
        )
        self.api_key = os.getenv("KRONOS_API_KEY", "").strip() or None
        self.modal_connect_timeout = float(getattr(config, "MODAL_CONNECT_TIMEOUT_SEC", 15.0))
        self.modal_read_timeout = float(getattr(config, "MODAL_READ_TIMEOUT_SEC", 145.0))
        self.device = device
        self.broker_type = (broker_type if broker_type is not None else os.getenv("BROKER_TYPE", "paper")).strip().lower() or "paper"
        self.mt5_path = mt5_path
        self.allow_live = bool(allow_live)
        self.db_path = db_path or str(config.get_default_db_path(self.broker_type, allow_live=self.allow_live))
        self.api_timeout_sec = float(api_timeout_sec)

        env_dual = os.getenv("DUAL_DEMO_MODE", "").strip().lower() in ("1", "true", "yes")
        self.dual_demo = env_dual if dual_demo is None else bool(dual_demo)
        if account_profiles is not None:
            self.account_profiles: List[AccountProfile] = list(account_profiles)
        elif self.dual_demo:
            self.account_profiles = build_dual_demo_profiles(self.broker_type)
        else:
            self.account_profiles = []
        self._account_runtimes: List[Dict[str, Any]] = []

        # Безусловный запрет Live в Dual-Demo (>1 профиля / --dual-demo / DUAL_DEMO_MODE=1)
        # и двухключевая проверка ALLOW_LIVE_TRADING=1 для single-Live.
        _validate_live_guard(
            allow_live=self.allow_live,
            dual_demo=(self.dual_demo or env_dual or len(self.account_profiles) > 1),
        )

        eff_scan_hours = scan_hours if scan_hours is not None else tuple(getattr(config, "AI_SCAN_HOURS_UTC", AI_SCAN_HOURS_UTC))
        self.scheduler = AutonomousScheduler(scan_hours=eff_scan_hours)
        self._stop_event = threading.Event()
        self._http = requests.Session()
        self._scan_lock = threading.Lock()
        self._scan_thread: Optional[threading.Thread] = None
        self._last_scan_fail_at: float = 0.0
        self._scan_retry_cooldown_sec: float = 120.0
        self._started_at_utc: datetime = datetime.now(timezone.utc)
        self._last_tick_ok_utc: Optional[datetime] = None
        self._last_scan_ok_utc: Optional[datetime] = None
        self._last_error: Optional[str] = None
        self._data_provider: Any = None

        # Lazily initialized components
        self._db: Any = None
        self._broker: Any = None
        self._risk_manager: Any = None
        self._news_filter: Any = None
        self._trade_manager: Any = None
        self._telegram: Optional[TelegramController] = None
        self._local_bot: Any = None

    def _ensure_components(self) -> None:
        """Lazily wire TradeDatabase, Broker, RiskManager, NewsFilter, TradeManager, TelegramController."""
        if self._account_runtimes and self._telegram is not None:
            return

        if self._news_filter is None:
            from news_filter import NewsFilter

            self._news_filter = _instantiate_with_supported_kwargs(NewsFilter)

        if not self._account_runtimes:
            from storage import TradeDatabase
            from risk_manager import RiskManager
            from trade_manager import TradeManager

            profiles = self.account_profiles or [
                AccountProfile(
                    name="primary",
                    label="",
                    risk_per_trade_pct=float(getattr(config, "RISK_PER_TRADE_PCT", 1.0)),
                    max_total_open_risk_pct=float(getattr(config, "MAX_TOTAL_OPEN_RISK_PCT", 2.0)),
                    daily_max_loss_pct=float(getattr(config, "DAILY_MAX_LOSS_PCT", 2.0)),
                    db_path=self.db_path,
                    bridge_host=os.getenv("MT5_BRIDGE_HOST", "").strip() or None,
                    bridge_port=(int(os.getenv("MT5_BRIDGE_PORT", "18812") or "18812") if os.getenv("MT5_BRIDGE_HOST", "").strip() else None),
                    magic_number=int(getattr(config, "MT5_MAGIC_NUMBER", 20261209)),
                )
            ]

            for prof in profiles:
                acc_db = _instantiate_with_supported_kwargs(
                    TradeDatabase,
                    db_path=prof.db_path or self.db_path,
                    path=prof.db_path or self.db_path,
                    initial_balance=float(getattr(config, "INITIAL_BALANCE", 10000.0)),
                )
                if self.broker_type == "mt5":
                    from mt5_broker import MT5Broker

                    acc_broker = MT5Broker(
                        db=acc_db,
                        terminal_path=self.mt5_path,
                        login=prof.login,
                        password=prof.password,
                        server=prof.server,
                        magic_number=prof.magic_number,
                        allow_live=self.allow_live,
                        bridge_host=prof.bridge_host,
                        bridge_port=prof.bridge_port,
                        dual_demo=(self.dual_demo or len(profiles) > 1),
                    )
                else:
                    from broker import PaperBroker

                    acc_broker = _instantiate_with_supported_kwargs(PaperBroker, db=acc_db)

                acc_rm = _instantiate_with_supported_kwargs(
                    RiskManager,
                    risk_per_trade_pct=prof.risk_per_trade_pct,
                    max_total_open_risk_pct=prof.max_total_open_risk_pct,
                    daily_max_loss_pct=prof.daily_max_loss_pct,
                )
                acc_tm = _instantiate_with_supported_kwargs(
                    TradeManager,
                    db=acc_db,
                    broker=acc_broker,
                    risk_manager=acc_rm,
                    news_filter=self._news_filter,
                )
                self._account_runtimes.append({
                    "name": prof.name,
                    "label": prof.label,
                    "risk_pct": prof.risk_per_trade_pct,
                    "profile": prof,
                    "db": acc_db,
                    "broker": acc_broker,
                    "risk_manager": acc_rm,
                    "trade_manager": acc_tm,
                })

            # Первичные ссылки для обратной совместимости (single-account атрибуты)
            first = self._account_runtimes[0]
            self._db = first["db"]
            self._broker = first["broker"]
            self._risk_manager = first["risk_manager"]
            self._trade_manager = first["trade_manager"]

            if hasattr(self._db, "get_state") and self.scheduler.last_scan_slot is None:
                try:
                    saved_slot = self._db.get_state("last_scan_slot")
                    if saved_slot:
                        self.scheduler.mark_scanned(str(saved_slot))
                except Exception as exc:
                    logger.debug("Could not restore last_scan_slot from DB: %s", exc)

        if self._telegram is None:
            tg_accounts = self._account_runtimes if len(self._account_runtimes) > 1 else None
            self._telegram = TelegramController(
                db=self._db,
                trade_manager=self._trade_manager,
                accounts=tg_accounts,
                get_next_scan_fn=self.scheduler.get_next_scan_utc,
                get_health_fn=self.get_health_snapshot,
            )

    def get_health_snapshot(self) -> Dict[str, Any]:
        """Снимок состояния системы для команды Telegram /health."""
        uptime_min = int((datetime.now(timezone.utc) - self._started_at_utc).total_seconds() // 60)
        ai_mode = (
            f"Modal L4 ({self.modal_endpoint_url})"
            if self.modal_endpoint_url
            else (f"API ({self.kronos_api_url})" if self.kronos_api_url else f"Local ({self.device or 'auto'})")
        )
        return {
            "broker_type": self.broker_type,
            "allow_live": self.allow_live,
            "ai_mode": ai_mode,
            "uptime_minutes": uptime_min,
            "scan_hours_utc": list(self.scheduler.scan_hours),
            "last_scan_slot": self.scheduler.last_scan_slot,
            "last_tick_ok_utc": self._last_tick_ok_utc.strftime("%Y-%m-%d %H:%M:%S UTC") if self._last_tick_ok_utc else "—",
            "last_scan_ok_utc": self._last_scan_ok_utc.strftime("%Y-%m-%d %H:%M:%S UTC") if self._last_scan_ok_utc else "—",
            "last_error": self._last_error or "Нет ошибок",
        }

    def _ensure_data_provider(self) -> Any:
        if self._data_provider is None:
            from data_provider import DataProvider

            data_src = "mt5" if self.broker_type == "mt5" else getattr(config, "DATA_SOURCE", "yfinance")
            b_host = None
            b_port = None
            if self._account_runtimes:
                prof = self._account_runtimes[0].get("profile")
                if prof is not None:
                    b_host = prof.bridge_host
                    b_port = prof.bridge_port
            self._data_provider = DataProvider(
                source=data_src,
                mt5_bridge_host=b_host,
                mt5_bridge_port=b_port,
            )
        return self._data_provider

    def _fetch_signals_from_modal(self, force_scan: bool = False) -> Dict[str, Any]:
        """
        Собирает свежие 1h + 15m свечи локально (MT5/yfinance), сжимает gzip и отправляет
        на Modal.com NVIDIA L4 endpoint со строгими таймаутами (connect=15s, read=145s)
        и максимум 1 ретраем только на транзиентный 502/503/504 (защита квоты GPU).
        """
        if not self.modal_endpoint_url:
            raise RuntimeError("MODAL_ENDPOINT_URL не задан.")

        dp = self._ensure_data_provider()
        include_extra = self.broker_type == "mt5"
        universe = config.get_active_trading_universe(include_metals_and_indices=include_extra)
        if self.num_pairs > 0 and self.num_pairs < len(universe):
            target_symbols = universe[: self.num_pairs]
        else:
            target_symbols = universe

        logger.info(
            "[ModalClient] Подготовка свежих 1h + 15m свечей (%s) для %d инструментов...",
            dp.source,
            len(target_symbols),
        )
        pairs_1h = dp.fetch_ohlcv(
            symbols=target_symbols,
            timeframe=config.MACRO_TIMEFRAME,
            lookback=config.MACRO_LOOKBACK,
            drop_incomplete_bar=config.DROP_INCOMPLETE_BAR,
            enforce_freshness=(not force_scan),
        )
        if not pairs_1h:
            raise RuntimeError(f"[ModalClient] Не удалось загрузить свежие 1h свечи ({dp.source}) ни по одной паре.")

        # Для 15m загружаем только те символы, по которым есть свежие 1h бары
        symbols_15m = list(pairs_1h.keys())
        pairs_15m = dp.fetch_ohlcv(
            symbols=symbols_15m,
            timeframe=config.MICRO_TIMEFRAME,
            lookback=config.MICRO_LOOKBACK,
            drop_incomplete_bar=config.DROP_INCOMPLETE_BAR,
            enforce_freshness=(not force_scan),
        )
        if not pairs_15m:
            raise RuntimeError(f"[ModalClient] Не удалось загрузить свежие 15m свечи ({dp.source}).")

        payload_obj: Dict[str, Any] = {
            "force_scan": bool(force_scan),
            "top_pct": self.top_pct,
            "ohlcv_1h": _serialize_ohlcv_map(pairs_1h),
            "ohlcv_15m": _serialize_ohlcv_map(pairs_15m),
        }
        raw_bytes = json.dumps(payload_obj, separators=(",", ":")).encode("utf-8")
        gz_bytes = gzip.compress(raw_bytes, compresslevel=6)
        headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "Content-Encoding": "gzip",
        }
        if self.api_key:
            headers["X-API-Key"] = self.api_key

        logger.info(
            "[ModalClient] Отправка POST %s | 1h=%d, 15m=%d | payload=%.1f КБ (gzip) | timeout=(%.0fs, %.0fs)",
            self.modal_endpoint_url,
            len(pairs_1h),
            len(pairs_15m),
            len(gz_bytes) / 1024.0,
            self.modal_connect_timeout,
            self.modal_read_timeout,
        )

        # Максимум 2 попытки; при ReadTimeout НЕ повторяем, чтобы не запускать второй GPU-контейнер!
        last_exc: Optional[Exception] = None
        for attempt in range(1, 3):
            try:
                t0 = time.monotonic()
                resp = self._http.post(
                    self.modal_endpoint_url,
                    data=gz_bytes,
                    headers=headers,
                    timeout=(self.modal_connect_timeout, self.modal_read_timeout),
                )
                elapsed = time.monotonic() - t0
                if resp.ok:
                    data = resp.json()
                    logger.info(
                        "[ModalClient] Ответ получен за %.2fs (GPU=%s, signals=%d, actionable=%s, waiting=%s)",
                        elapsed,
                        data.get("gpu", "?"),
                        len(data.get("signals", [])),
                        data.get("actionable_signals_count", 0),
                        data.get("waiting_signals_count", 0),
                    )
                    return data if isinstance(data, dict) else {"signals": []}

                status = resp.status_code
                body_preview = resp.text[:300]
                if status in (502, 503, 504) and attempt == 1:
                    logger.warning(
                        "[ModalClient] Транзиентный HTTP %d (cold-start?), повтор через 5с: %s",
                        status,
                        body_preview,
                    )
                    time.sleep(5.0)
                    continue
                raise RuntimeError(f"Modal HTTP {status}: {body_preview}")

            except requests.ReadTimeout as exc:
                raise RuntimeError(
                    f"Modal ReadTimeout (>{self.modal_read_timeout:.0f}с) — повтор отключён для защиты квоты GPU"
                ) from exc
            except (requests.ConnectTimeout, requests.ConnectionError) as exc:
                last_exc = exc
                if attempt == 1:
                    logger.warning("[ModalClient] Ошибка подключения к Modal (%s), повтор через 5с...", exc)
                    time.sleep(5.0)
                    continue
                raise RuntimeError(f"Modal connection failed after 2 attempts: {exc}") from exc

        raise RuntimeError(f"Modal request failed: {last_exc}")

    def _ensure_local_bot(self) -> Any:
        if self._local_bot is None:
            from bot import ForexTradingBot

            data_src = "mt5" if self.broker_type == "mt5" else getattr(config, "DATA_SOURCE", "yfinance")
            mt5_b = self._broker if self.broker_type == "mt5" else None
            self._local_bot = ForexTradingBot(device=self.device, data_source=data_src, mt5_broker=mt5_b)
        return self._local_bot

    def _emit_events(self, events: Any, account_label: Optional[str] = None) -> int:
        """Forward TradeManager events to TelegramController."""
        if not events:
            return 0
        if isinstance(events, dict):
            events_list = events.get("events", [])
        elif isinstance(events, list):
            events_list = events
        else:
            events_list = []

        sent = 0
        for ev in events_list:
            if not isinstance(ev, dict):
                continue
            logger.info("TradeManager event%s: %s", f" [{account_label}]" if account_label else "", ev)
            if self._telegram is not None:
                ok = self._telegram.send_event_alert(ev, account_label=account_label)
                if ok:
                    sent += 1
        return sent

    def fetch_ai_signals(self, force_scan: bool = False) -> Dict[str, Any]:
        """
        Fetch AI signals from:
        1) Modal.com Serverless L4 (`modal_endpoint_url`, stateless gzip OHLCV)
        2) Remote `kronos_api_url` (`POST /api/scan`)
        3) Local `ForexTradingBot.run_iteration(...)`.
        """
        if self.modal_endpoint_url:
            return self._fetch_signals_from_modal(force_scan=force_scan)

        if self.kronos_api_url:
            url = f"{self.kronos_api_url}/api/scan"
            payload = {
                "num_pairs": self.num_pairs,
                "top_n": self.top_n,
                "force_scan": force_scan,
            }
            headers: Dict[str, str] = {}
            if self.api_key:
                headers["X-API-Key"] = self.api_key
            logger.info("Requesting remote Kronos AI scan: POST %s %s", url, payload)
            resp = self._http.post(url, json=payload, headers=headers, timeout=self.api_timeout_sec)
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, dict) else {"signals": []}

        logger.info(
            "Running local Kronos AI scan (pairs=%d, top=%d, force=%s)...",
            self.num_pairs,
            self.top_n,
            force_scan,
        )
        bot = self._ensure_local_bot()
        result = bot.run_iteration(
            num_pairs=self.num_pairs,
            top_n=self.top_n,
            force_scan=force_scan,
        )
        return result if isinstance(result, dict) else {"signals": []}

    def run_tick(self) -> List[Dict[str, Any]]:
        """Run a single Contour 2 execution tick across all configured accounts."""
        self._ensure_components()
        all_events: List[Dict[str, Any]] = []
        multi = len(self._account_runtimes) > 1
        any_ok = False

        for acc in self._account_runtimes:
            lbl = acc["label"] if multi else None
            try:
                raw_events = acc["trade_manager"].tick()
                any_ok = True
                self._emit_events(raw_events, account_label=lbl)
                if isinstance(raw_events, list):
                    all_events.extend(raw_events)
                elif isinstance(raw_events, dict) and isinstance(raw_events.get("events"), list):
                    all_events.extend(raw_events["events"])
            except Exception as exc:
                tag = f"Tick [{lbl}]" if lbl else "TradeManager Tick (MT5/Broker)"
                self._last_error = f"[{tag}] {exc}"
                logger.error("Error during Contour 2 %s: %s", tag, exc, exc_info=True)
                if self._telegram is not None:
                    self._telegram.send_error_alert(component=tag, error=exc, cooldown_sec=300.0)
                if not multi:
                    raise

        if any_ok:
            self._last_tick_ok_utc = datetime.now(timezone.utc)
        return all_events

    def run_scan(self, force_scan: bool = False) -> Dict[str, Any]:
        """Run ONE single Contour 1 AI scan and dispatch identical signals to all accounts (1% / 2%)."""
        self._ensure_components()
        scan_result = self.fetch_ai_signals(force_scan=force_scan)
        self._last_scan_ok_utc = datetime.now(timezone.utc)
        signals = scan_result.get("signals", []) if isinstance(scan_result, dict) else []

        multi = len(self._account_runtimes) > 1
        logger.info(
            "AI scan returned %d signals. Dispatching to %d account(s)...",
            len(signals),
            len(self._account_runtimes),
        )
        all_trade_events: List[Dict[str, Any]] = []
        for acc in self._account_runtimes:
            lbl = acc["label"] if multi else None
            try:
                ev = acc["trade_manager"].process_ai_signals(signals)
                self._emit_events(ev, account_label=lbl)
                if isinstance(ev, list):
                    all_trade_events.extend(ev)
                elif isinstance(ev, dict) and isinstance(ev.get("events"), list):
                    all_trade_events.extend(ev["events"])
            except Exception as exc:
                tag = f"AI-Dispatch [{lbl}]" if lbl else "AI-Dispatch"
                self._last_error = f"[{tag}] {exc}"
                logger.error("Error dispatching signals to %s: %s", tag, exc, exc_info=True)
                if self._telegram is not None:
                    self._telegram.send_error_alert(component=tag, error=exc, cooldown_sec=120.0)
                if not multi:
                    raise

        # Отправляем краткую сводку скана на телефон (чтобы всегда видеть, что скан прошёл успешно)
        if self._telegram is not None and isinstance(scan_result, dict):
            actionable = int(scan_result.get("actionable_signals_count", 0) or 0)
            waiting = int(scan_result.get("waiting_signals_count", 0) or 0)
            scanned = int(scan_result.get("scanned_pairs_count", 0) or 0)
            elapsed = scan_result.get("elapsed_seconds", "?")
            gpu_tag = scan_result.get("gpu")
            tg_msg = scan_result.get("telegram_message")
            if tg_msg and (actionable > 0 or waiting > 0):
                self._telegram.send_message(str(tg_msg), parse_mode="HTML")
            else:
                gpu_part = f" | GPU: <code>{html.escape(str(gpu_tag))}</code>" if gpu_tag else ""
                acc_part = f" | Счета: <b>{len(self._account_runtimes)}</b>" if multi else ""
                self._telegram.send_message(
                    f"📡 <b>AI-скан завершён</b> ({html.escape(str(elapsed))}с{gpu_part}{acc_part})\n"
                    f"Проверено пар: <b>{scanned}</b> | Входы: <b>{actionable}</b> | Лимитки: <b>{waiting}</b>",
                    parse_mode="HTML",
                )

        return {
            "scan": scan_result,
            "events": all_trade_events,
        }

    def _persist_scan_slot(self, slot: str) -> None:
        self.scheduler.mark_scanned(slot)
        if self._db is not None and hasattr(self._db, "set_state"):
            try:
                self._db.set_state("last_scan_slot", slot)
            except Exception as exc:
                logger.debug("Could not persist last_scan_slot to DB: %s", exc)

    def stop(self) -> None:
        self._stop_event.set()

    def close(self) -> None:
        """Безопасно освобождает все ресурсы (Telegram, все MT5-брокеры, все SQLite БД, HTTP)."""
        if self._telegram is not None:
            try:
                self._telegram.stop_polling()
            except Exception as exc:
                logger.debug("Error stopping Telegram polling: %s", exc)
        closed_brokers: set = set()
        closed_dbs: set = set()
        for acc in self._account_runtimes:
            b = acc.get("broker")
            if b is not None and id(b) not in closed_brokers and callable(getattr(b, "disconnect", None)):
                closed_brokers.add(id(b))
                try:
                    b.disconnect()
                except Exception as exc:
                    logger.debug("Error disconnecting broker %s: %s", acc.get("name"), exc)
            d = acc.get("db")
            if d is not None and id(d) not in closed_dbs and callable(getattr(d, "close", None)):
                closed_dbs.add(id(d))
                try:
                    d.close()
                except Exception as exc:
                    logger.debug("Error closing DB %s: %s", acc.get("name"), exc)
        if self._broker is not None and id(self._broker) not in closed_brokers and callable(getattr(self._broker, "disconnect", None)):
            try:
                self._broker.disconnect()
            except Exception:
                pass
        if self._db is not None and id(self._db) not in closed_dbs and callable(getattr(self._db, "close", None)):
            try:
                self._db.close()
            except Exception:
                pass
        try:
            self._http.close()
        except Exception:
            pass

    def _install_signal_handlers(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return

        # Внутри signal handler избегаем вызова logger.info() (не reentrant-safe для stdout)
        def _handle_signal(_signum: int, _frame: Any) -> None:
            self._stop_event.set()

        sigs = [signal.SIGINT, signal.SIGTERM]
        if hasattr(signal, "SIGBREAK"):
            sigs.append(signal.SIGBREAK)
        for sig in sigs:
            try:
                signal.signal(sig, _handle_signal)
            except (ValueError, OSError):
                pass

    def _run_scheduled_scan_bg(self, slot: str) -> None:
        """Выполняет плановый AI-скан в отдельном потоке, не замораживая 60s тик сопровождения."""
        try:
            self.run_scan(force_scan=False)
            # Фиксируем слот в БД и памяти ТОЛЬКО ПОСЛЕ успешного завершения скана!
            self._persist_scan_slot(slot)
            logger.info("Scheduled AI scan for slot %s UTC completed and persisted.", slot)
        except Exception as exc:
            self._last_scan_fail_at = time.monotonic()
            self._last_error = f"[AI-Scan {slot}] {exc}"
            logger.error("Error during Contour 1 AI scan (slot %s): %s", slot, exc, exc_info=True)
            if self._telegram is not None:
                self._telegram.send_error_alert(
                    component=f"AI-Scan ({slot} UTC)",
                    error=exc,
                    cooldown_sec=120.0,
                )
        finally:
            self._scan_lock.release()

    def run_daemon(self) -> None:
        """
        Main 24/7 2-contour autonomous loop:
        - Contour 2 tick every `tick_interval_sec` (never blocked by Contour 1!)
        - Contour 1 AI scan on scheduled UTC hours (`HH:00:15 UTC`) in a single-flight background thread
        - Telegram command polling in background thread
        """
        self._install_signal_handlers()
        self._stop_event.clear()

        try:
            self._ensure_components()

            if self._telegram is not None:
                self._telegram.start_polling()
                next_dt = self.scheduler.get_next_scan_utc()
                next_msk = next_dt.astimezone(MSK_TZ)
                if self.modal_endpoint_url:
                    raw_mode = f"Modal L4 ({self.modal_endpoint_url})"
                elif self.kronos_api_url:
                    raw_mode = f"API ({self.kronos_api_url})"
                else:
                    raw_mode = f"Local Kronos ({self.broker_type})"
                mode_label = html.escape(raw_mode)
                self._telegram.send_message(
                    f"🚀 <b>Kronos Autonomous Trader запущен</b>\n"
                    f"⚙️ Режим AI: <code>{mode_label}</code>\n"
                    f"🏦 Брокер: <code>{html.escape(self.broker_type.upper())}</code>\n"
                    f"⏱ Тик сопровождения: <b>{self.tick_interval_sec}s</b>\n"
                    f"🕒 Следующий AI-скан: <code>{next_dt.strftime('%Y-%m-%d %H:%M:%S UTC')} "
                    f"({next_msk.strftime('%H:%M:%S МСК')})</code>",
                    parse_mode="HTML",
                )

            logger.info(
                "AutonomousRunner daemon started (tick=%ds, scan_hours=%s, broker=%s, api_url=%s)",
                self.tick_interval_sec,
                self.scheduler.scan_hours,
                self.broker_type,
                self.kronos_api_url or "LOCAL",
            )

            while not self._stop_event.is_set():
                loop_start = time.monotonic()

                # Contour 2: Fast TradeManager tick
                try:
                    self.run_tick()
                except Exception as exc:
                    self._last_error = f"[Tick] {exc}"
                    logger.error("Error during Contour 2 tick: %s", exc, exc_info=True)
                    if self._telegram is not None:
                        self._telegram.send_error_alert(
                            component="TradeManager Tick (MT5/Broker)",
                            error=exc,
                            cooldown_sec=300.0,
                        )

                # Contour 1: Scheduled AI scan (вычисляем свежее now_utc после тика и запускаем асинхронно)
                try:
                    now_scan_utc = datetime.now(timezone.utc)
                    trigger, slot = self.scheduler.should_trigger(now_scan_utc)
                    in_retry_cooldown = (time.monotonic() - self._last_scan_fail_at) < self._scan_retry_cooldown_sec
                    if trigger and not in_retry_cooldown:
                        if self._scan_lock.acquire(blocking=False):
                            logger.info("Scheduled AI scan triggered for slot %s UTC (background thread)", slot)
                            self._scan_thread = threading.Thread(
                                target=self._run_scheduled_scan_bg,
                                args=(slot,),
                                name=f"AIScan-{slot}",
                                daemon=True,
                            )
                            self._scan_thread.start()
                        else:
                            logger.debug("AI scan already in progress; skipping duplicate launch for slot %s", slot)
                except Exception as exc:
                    logger.error("Error scheduling Contour 1 AI scan: %s", exc, exc_info=True)

                elapsed = time.monotonic() - loop_start
                sleep_for = max(1.0, self.tick_interval_sec - elapsed)
                self._stop_event.wait(timeout=sleep_for)
        finally:
            if self._scan_thread is not None and self._scan_thread.is_alive():
                self._scan_thread.join(timeout=5.0)
            self.close()
            logger.info("AutonomousRunner daemon stopped cleanly.")


def build_arg_parser() -> argparse.ArgumentParser:
    max_pairs = len(getattr(config, "FULL_TRADING_UNIVERSE", config.FOREX_PAIRS))
    parser = argparse.ArgumentParser(
        description="Kronos Forex AI 24/7 Autonomous Scheduler & Trade Runner"
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--daemon",
        action="store_true",
        help="Запустить 24/7 автономный 2-контурный цикл",
    )
    mode_group.add_argument(
        "--once-tick",
        action="store_true",
        help="Выполнить один тик сопровождения позиций (Contour 2) и выйти",
    )
    mode_group.add_argument(
        "--once-scan",
        action="store_true",
        help="Выполнить один AI-скан (Contour 1) и передать сигналы в TradeManager",
    )
    parser.add_argument(
        "--pairs",
        type=int,
        default=len(config.get_active_trading_universe(include_metals_and_indices=True))
        if os.getenv("MODAL_ENDPOINT_URL", "").strip()
        else config.NUM_PAIRS_SCAN,
        help=f"Количество инструментов для сканирования (1..{max_pairs})",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=config.TOP_CANDIDATES_COUNT,
        help="Количество кандидатов для глубокого анализа (для локального/API режима)",
    )
    parser.add_argument(
        "--top-pct",
        type=float,
        default=0.25,
        help="Доля кандидатов для Kronos-base в Modal режиме (по умолчанию 0.25)",
    )
    parser.add_argument(
        "--modal-url",
        type=str,
        default=None,
        help="URL Modal.com L4 endpoint (или переменная MODAL_ENDPOINT_URL)",
    )
    parser.add_argument(
        "--api-url",
        type=str,
        default=None,
        help="URL удалённого Kronos API сервера (например http://kronos-api:8000)",
    )
    parser.add_argument(
        "--tick-interval",
        type=int,
        default=int(getattr(config, "TRADE_TICK_INTERVAL_SEC", 60)),
        help="Интервал тика TradeManager в секундах (5..300, по умолчанию из config.py)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Устройство для локального инференса (cpu или cuda:0)",
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default=None,
        help="Путь к SQLite базе сделок",
    )
    parser.add_argument(
        "--broker",
        type=str,
        choices=("paper", "mt5"),
        default=os.getenv("BROKER_TYPE", "paper").strip().lower() or "paper",
        help="Режим брокера: paper (виртуальный) или mt5 (MetaTrader 5 на Windows)",
    )
    parser.add_argument(
        "--mt5-path",
        type=str,
        default=None,
        help="Путь к terminal64.exe (по умолчанию из config.MT5_TERMINAL_PATH)",
    )
    parser.add_argument(
        "--allow-live",
        action="store_true",
        help="Разрешить торговлю на РЕАЛЬНОМ счете MT5 (по умолчанию разрешен только DEMO)",
    )
    parser.add_argument(
        "--dual-demo",
        action="store_true",
        help="Запустить двойной демо-контур (2 счёта: риск 1%% и риск 2%% на один Modal-скан)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Игнорировать фильтр торговых сессий при --once-scan",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    max_pairs = len(getattr(config, "FULL_TRADING_UNIVERSE", config.FOREX_PAIRS))
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not (1 <= args.pairs <= max_pairs):
        parser.error(f"--pairs должно быть в диапазоне 1..{max_pairs}")
    if not (1 <= args.top <= args.pairs):
        parser.error(f"--top должно быть в диапазоне 1..{args.pairs}")

    env_dual = os.getenv("DUAL_DEMO_MODE", "").strip().lower() in ("1", "true", "yes")
    _validate_live_guard(
        allow_live=bool(args.allow_live),
        dual_demo=bool(args.dual_demo or env_dual),
    )

    dual_flag = True if args.dual_demo else None
    runner = AutonomousRunner(
        num_pairs=args.pairs,
        top_n=args.top,
        top_pct=args.top_pct,
        tick_interval_sec=args.tick_interval,
        kronos_api_url=args.api_url,
        modal_endpoint_url=args.modal_url,
        device=args.device,
        db_path=args.db_path,
        broker_type=args.broker,
        mt5_path=args.mt5_path,
        allow_live=args.allow_live,
        dual_demo=dual_flag,
    )

    try:
        if args.once_tick:
            events = runner.run_tick()
            logger.info("Single tick completed. Events emitted: %d", len(events))
        elif args.once_scan:
            result = runner.run_scan(force_scan=args.force)
            signals = result.get("scan", {}).get("signals", [])
            logger.info("Single AI scan completed. Signals received: %d", len(signals))
        else:
            # Default to daemon when --daemon is passed or no mode flag is given
            runner.run_daemon()
    finally:
        runner.close()


if __name__ == "__main__":
    main()
