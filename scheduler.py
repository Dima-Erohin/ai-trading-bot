import argparse
import concurrent.futures
from dataclasses import dataclass
import gzip
import html
import inspect
import json
import logging
import math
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
from market_regime import is_forex_weekend_closed, is_tradable_session
from telegram_bot import TelegramController

logger = logging.getLogger("AutonomousScheduler")

# Default AI scan hours & tick interval from config.py (single source of truth)
AI_SCAN_HOURS_UTC: Tuple[int, ...] = tuple(getattr(config, "AI_SCAN_HOURS_UTC", (0, 6, 8)))
AI_SCAN_SECOND_UTC: int = 15
AI_SCAN_WINDOW_MINUTES: int = 10
MSK_TZ = timezone(timedelta(hours=3))


def _format_top_candidates_summary(
    top_candidates: Sequence[Dict[str, Any]],
    screener_info: Optional[Dict[str, Any]] = None,
) -> str:
    """Форматирует компактную однострочную сводку топ-6 кандидатов для docker logs."""
    parts: List[str] = []
    for item in list(top_candidates)[:6]:
        if not isinstance(item, dict):
            continue
        sym = str(item.get("symbol") or "?")
        verdict = str(item.get("verdict") or "NEUTRAL").strip().upper()
        direction = str(item.get("direction") or "").strip().upper()
        reason = str(item.get("reject_reason") or "").strip()

        if verdict == "ACTIONABLE":
            parts.append(f"{sym}:{direction or 'ACTIONABLE'}")
        elif verdict == "WAITING":
            parts.append(f"{sym}:WAIT_{direction}" if direction in ("LONG", "SHORT") else f"{sym}:WAITING")
        elif reason:
            detail = ""
            if reason == "ADX_TOO_HIGH" and item.get("adx_1h") is not None:
                try:
                    detail = f"({float(item['adx_1h']):.1f})"
                except (TypeError, ValueError):
                    detail = ""
            elif reason == "LOW_R2" and item.get("r2") is not None:
                try:
                    detail = f"({float(item['r2']):.2f})"
                except (TypeError, ValueError):
                    detail = ""
            elif reason in ("SPREAD_TO_SL_TOO_HIGH", "SPREAD_TOO_HIGH") and item.get("spread_pips") is not None:
                try:
                    detail = f"({float(item['spread_pips']):.1f}p)"
                except (TypeError, ValueError):
                    detail = ""
            elif reason == "LOW_CONFIDENCE" and item.get("confidence") is not None:
                try:
                    detail = f"({float(item['confidence']):.0f}%)"
                except (TypeError, ValueError):
                    detail = ""
            parts.append(f"{sym}:{reason}{detail}")
        else:
            parts.append(f"{sym}:{verdict}")

    if parts:
        return ", ".join(parts)
    if isinstance(screener_info, dict):
        low_vol = screener_info.get("low_vol_filtered")
        if low_vol is not None:
            return f"none (low_vol_filtered={low_vol})"
    return "none"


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
    feed_group: Optional[str] = None
    commission_enabled: bool = True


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

    def _opt_bool(env_key: str, default: bool = True) -> bool:
        raw = os.getenv(env_key, "").strip().lower()
        if not raw:
            return default
        return raw not in ("0", "false", "no", "off")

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
        feed_group=os.getenv("MT5_FEED_GROUP_1PCT", "").strip() or None,
        commission_enabled=_opt_bool("COMMISSION_ENABLED_1PCT", True),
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
        feed_group=os.getenv("MT5_FEED_GROUP_2PCT", "").strip() or None,
        commission_enabled=_opt_bool("COMMISSION_ENABLED_2PCT", True),
    )
    return [p1, p2]


def _normalize_utc(now_utc: Optional[datetime] = None) -> datetime:
    """Convert datetime to tz-aware UTC (naive datetimes are treated as UTC)."""
    if now_utc is None:
        return datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        return now_utc.replace(tzinfo=timezone.utc)
    return now_utc.astimezone(timezone.utc)


def get_heartbeat_path(path: Optional[str] = None) -> str:
    """Возвращает путь к файлу heartbeat (TRADER_HEARTBEAT_PATH или <REPORTS_DIR>/.heartbeat)."""
    if path is not None and str(path).strip():
        return str(path).strip()
    env_path = os.getenv("TRADER_HEARTBEAT_PATH", "").strip()
    if env_path:
        return env_path
    return str(config.REPORTS_DIR / ".heartbeat")


def get_live_state_path(path: Optional[str] = None) -> str:
    """Возвращает путь к файлу live-снимка (TRADER_LIVE_STATE_PATH или <REPORTS_DIR>/.live_state.json)."""
    if path is not None and str(path).strip():
        return str(path).strip()
    env_path = os.getenv("TRADER_LIVE_STATE_PATH", "").strip()
    if env_path:
        return env_path
    return str(config.REPORTS_DIR / ".live_state.json")


def _parse_iso_utc(raw: Any) -> Optional[datetime]:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return _normalize_utc(dt)


def check_trader_heartbeat(
    path: Optional[str] = None,
    max_age_sec: float = 180.0,
    now_utc: Optional[datetime] = None,
) -> bool:
    """
    Проверяет свежесть и состояние heartbeat-файла автономного трейдера.
    Возвращает False, если:
    - файл отсутствует или повреждён;
    - updated_at_utc старше max_age_sec (по умолчанию 180с);
    - все настроенные профили мертвы (mt5_connected=False, status='error' или их last_tick_utc протух).
    Возвращает True (включая degraded-живой Dual-Demo), если хотя бы один профиль подключён и тикает.
    """
    hb_path = get_heartbeat_path(path)
    try:
        with open(hb_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, ValueError, TypeError):
        return False

    if not isinstance(payload, dict):
        return False

    now = _normalize_utc(now_utc)
    updated_at = _parse_iso_utc(payload.get("updated_at_utc"))
    if updated_at is None:
        return False
    if (now - updated_at).total_seconds() > float(max_age_sec):
        return False

    accounts = payload.get("accounts")
    if not isinstance(accounts, dict) or not accounts:
        return False

    for entry in accounts.values():
        if not isinstance(entry, dict):
            continue
        if not bool(entry.get("mt5_connected", False)):
            continue
        status = str(entry.get("status", "")).strip().lower()
        if status == "error":
            continue
        last_tick = _parse_iso_utc(entry.get("last_tick_utc"))
        if last_tick is None:
            continue
        if (now - last_tick).total_seconds() <= float(max_age_sec):
            return True

    return False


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
        self._active_data_runtime_by_group: Dict[str, str] = {}
        self._data_failover_lock = threading.Lock()
        self.heartbeat_path: Optional[str] = None
        self.live_state_path: Optional[str] = None
        self.profile_reinit_cooldown_sec: float = float(
            os.getenv("PROFILE_REINIT_COOLDOWN_SEC", "30.0") or "30.0"
        )
        raw_eq_min = os.getenv(
            "EQUITY_SNAPSHOT_INTERVAL_MIN",
            str(getattr(config, "EQUITY_SNAPSHOT_INTERVAL_MIN", 15)),
        ).strip()
        self.equity_snapshot_interval_sec: float = max(60.0, float(raw_eq_min or "15") * 60.0)
        raw_tel_open = os.getenv(
            "LIVE_TELEMETRY_OPEN_SEC",
            str(getattr(config, "LIVE_TELEMETRY_OPEN_SEC", 4.0)),
        ).strip()
        raw_tel_idle = os.getenv(
            "LIVE_TELEMETRY_IDLE_SEC",
            str(getattr(config, "LIVE_TELEMETRY_IDLE_SEC", 20.0)),
        ).strip()
        try:
            self.live_telemetry_open_sec: float = max(1.0, float(raw_tel_open or "4.0"))
        except ValueError:
            self.live_telemetry_open_sec = 4.0
        try:
            self.live_telemetry_idle_sec: float = max(1.0, float(raw_tel_idle or "20.0"))
        except ValueError:
            self.live_telemetry_idle_sec = 20.0
        raw_tel_timeout = os.getenv(
            "LIVE_TELEMETRY_TIMEOUT_SEC",
            str(getattr(config, "LIVE_TELEMETRY_TIMEOUT_SEC", 4.0)),
        ).strip()
        try:
            self.live_telemetry_timeout_sec: float = max(0.2, min(float(raw_tel_timeout or "4.0"), 10.0))
        except ValueError:
            self.live_telemetry_timeout_sec = 4.0
        raw_daily_h = os.getenv(
            "DAILY_REPORT_UTC_HOUR",
            str(getattr(config, "DAILY_REPORT_UTC_HOUR", 21)),
        ).strip()
        try:
            self.daily_report_utc_hour: int = max(0, min(23, int(raw_daily_h)))
        except ValueError:
            self.daily_report_utc_hour = 21
        self.healthchecks_ping_url: Optional[str] = (
            os.getenv("HEALTHCHECKS_PING_URL", str(getattr(config, "HEALTHCHECKS_PING_URL", ""))).strip() or None
        )
        self.healthchecks_ping_interval_sec: float = 300.0
        self._last_healthchecks_ping_at: Optional[float] = None
        self._healthchecks_lock = threading.Lock()
        self._last_daily_report_date_utc: Optional[str] = None
        self._last_scan_summary: Optional[Dict[str, Any]] = None
        self._skipped_scan_slots_logged: set = set()
        self._paused_scan_slots_logged: set = set()
        self._last_modal_symbols_loaded: int = 0
        self._tick_state_lock = threading.RLock()
        self._tick_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._telemetry_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._scan_dispatch_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
        default_wait = min(
            max(1.0, float(self.tick_interval_sec) * 0.8),
            float(getattr(config, "MT5_BRIDGE_TIMEOUT_SEC", 20.0)) + 5.0,
        )
        self.tick_wait_timeout_sec: float = float(
            os.getenv("TICK_WAIT_TIMEOUT_SEC", "").strip() or default_wait
        )
        default_scan_dispatch_wait = max(
            30.0,
            float(getattr(config, "MT5_BRIDGE_TIMEOUT_SEC", 45.0)) + 15.0,
        )
        try:
            self.scan_dispatch_timeout_sec: float = max(
                1.0,
                float(os.getenv("SCAN_DISPATCH_TIMEOUT_SEC", "").strip() or default_scan_dispatch_wait),
            )
        except ValueError:
            self.scan_dispatch_timeout_sec = default_scan_dispatch_wait

        # Lazily initialized components
        self._db: Any = None
        self._broker: Any = None
        self._risk_manager: Any = None
        self._news_filter: Any = None
        self._trade_manager: Any = None
        self._telegram: Optional[TelegramController] = None
        self._local_bot: Any = None

    def _build_profile_components(
        self,
        prof: AccountProfile,
        is_multi: bool,
        existing_db: Any = None,
        existing_rm: Any = None,
    ) -> Tuple[Any, Any, Any, Any]:
        from storage import TradeDatabase
        from risk_manager import RiskManager
        from trade_manager import TradeManager

        acc_db = existing_db
        if acc_db is None:
            acc_db = _instantiate_with_supported_kwargs(
                TradeDatabase,
                db_path=prof.db_path or self.db_path,
                path=prof.db_path or self.db_path,
                initial_balance=float(getattr(config, "INITIAL_BALANCE", 10000.0)),
                account_profile=prof.name,
            )

        acc_rm = existing_rm
        if acc_rm is None:
            acc_rm = _instantiate_with_supported_kwargs(
                RiskManager,
                risk_per_trade_pct=prof.risk_per_trade_pct,
                max_total_open_risk_pct=prof.max_total_open_risk_pct,
                daily_max_loss_pct=prof.daily_max_loss_pct,
                commission_enabled=bool(getattr(prof, "commission_enabled", True)),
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
                dual_demo=(self.dual_demo or is_multi),
                commission_enabled=bool(getattr(prof, "commission_enabled", True)),
            )
        else:
            from broker import PaperBroker

            acc_broker = _instantiate_with_supported_kwargs(PaperBroker, db=acc_db)

        acc_tm = _instantiate_with_supported_kwargs(
            TradeManager,
            db=acc_db,
            broker=acc_broker,
            risk_manager=acc_rm,
            news_filter=self._news_filter,
        )
        return acc_db, acc_broker, acc_rm, acc_tm

    def _refresh_primary_refs(self) -> None:
        """Обновляет первичные single-account ссылки на первый доступный профиль."""
        if not self._account_runtimes:
            return
        primary = next(
            (
                acc
                for acc in self._account_runtimes
                if acc.get("status", "available") == "available" and acc.get("trade_manager") is not None
            ),
            self._account_runtimes[0],
        )
        self._db = primary.get("db")
        self._broker = primary.get("broker")
        self._risk_manager = primary.get("risk_manager")
        self._trade_manager = primary.get("trade_manager")
        if self._telegram is not None:
            if self._telegram.db is None and self._db is not None:
                self._telegram.db = self._db
            if self._telegram.trade_manager is None and self._trade_manager is not None:
                self._telegram.trade_manager = self._trade_manager

    def _retry_degraded_profiles(self) -> None:
        """Периодически пытается переинициализировать недоступные (degraded) профили."""
        if not self._account_runtimes:
            return
        is_multi = len(self._account_runtimes) > 1
        now_m = time.monotonic()
        for acc in self._account_runtimes:
            if acc.get("status", "available") != "degraded" and acc.get("trade_manager") is not None:
                continue
            prof = acc.get("profile")
            if prof is None:
                continue
            last_try = float(acc.get("last_init_attempt_monotonic", 0.0) or 0.0)
            if (now_m - last_try) < self.profile_reinit_cooldown_sec:
                continue
            acc["last_init_attempt_monotonic"] = now_m
            lbl = acc.get("label") or acc.get("name") or "account"
            try:
                if self.broker_type == "mt5" and prof.bridge_host:
                    from mt5_bridge import reset_mt5_bridge

                    reset_mt5_bridge(bridge_host=prof.bridge_host, bridge_port=prof.bridge_port)
                acc_db, acc_broker, acc_rm, acc_tm = self._build_profile_components(
                    prof=prof,
                    is_multi=is_multi,
                    existing_db=acc.get("db"),
                    existing_rm=acc.get("risk_manager"),
                )
                with self._tick_state_lock:
                    acc["db"] = acc_db
                    acc["broker"] = acc_broker
                    acc["risk_manager"] = acc_rm
                    acc["trade_manager"] = acc_tm
                    acc["status"] = "available"
                    acc["available"] = True
                    acc["last_error"] = None
                    acc["data_provider"] = None
                logger.info("[ProfileRecovery] Профиль [%s] успешно восстановлен и подключён.", lbl)
                self._refresh_primary_refs()
            except Exception as exc:
                with self._tick_state_lock:
                    acc["status"] = "degraded"
                    acc["available"] = False
                    acc["last_error"] = str(exc)
                logger.warning("[ProfileRecovery] Повторная инициализация [%s] не удалась: %s", lbl, exc)

    def _ensure_components(self) -> None:
        """Lazily wire TradeDatabase, Broker, RiskManager, NewsFilter, TradeManager, TelegramController."""
        if self._account_runtimes and self._telegram is not None:
            self._retry_degraded_profiles()
            return

        if self._news_filter is None:
            from news_filter import NewsFilter

            self._news_filter = _instantiate_with_supported_kwargs(NewsFilter)

        if not self._account_runtimes:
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
            is_multi = len(profiles) > 1

            for prof in profiles:
                acc_db = None
                acc_rm = None
                acc_broker = None
                acc_tm = None
                init_error: Optional[str] = None
                try:
                    from storage import TradeDatabase
                    from risk_manager import RiskManager

                    acc_db = _instantiate_with_supported_kwargs(
                        TradeDatabase,
                        db_path=prof.db_path or self.db_path,
                        path=prof.db_path or self.db_path,
                        initial_balance=float(getattr(config, "INITIAL_BALANCE", 10000.0)),
                        account_profile=prof.name,
                    )
                    acc_rm = _instantiate_with_supported_kwargs(
                        RiskManager,
                        risk_per_trade_pct=prof.risk_per_trade_pct,
                        max_total_open_risk_pct=prof.max_total_open_risk_pct,
                        daily_max_loss_pct=prof.daily_max_loss_pct,
                        commission_enabled=bool(getattr(prof, "commission_enabled", True)),
                    )
                    acc_db, acc_broker, acc_rm, acc_tm = self._build_profile_components(
                        prof=prof,
                        is_multi=is_multi,
                        existing_db=acc_db,
                        existing_rm=acc_rm,
                    )
                except Exception as exc:
                    if not is_multi:
                        raise
                    init_error = str(exc)
                    self._last_error = f"[Init {prof.label or prof.name}] {init_error}"
                    logger.error(
                        "[ProfileInit] Сбой инициализации профиля [%s]: %s. Продолжаем запуск остальных профилей.",
                        prof.label or prof.name,
                        exc,
                        exc_info=True,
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
                    "status": "available" if acc_tm is not None else "degraded",
                    "available": acc_tm is not None,
                    "last_error": init_error,
                    "last_init_attempt_monotonic": time.monotonic(),
                    "last_tick_utc": None,
                    "data_provider": None,
                })

            # Первичные ссылки для обратной совместимости (первый доступный профиль)
            self._refresh_primary_refs()

            if self.scheduler.last_scan_slot is None:
                restored_slots: List[str] = []
                dbs_checked = 0
                for acc in self._account_runtimes:
                    db_obj = acc.get("db")
                    if db_obj is not None and hasattr(db_obj, "get_state"):
                        dbs_checked += 1
                        try:
                            saved_slot = db_obj.get_state("last_scan_slot")
                            if saved_slot:
                                restored_slots.append(str(saved_slot))
                        except Exception as exc:
                            logger.debug("Could not restore last_scan_slot from DB: %s", exc)
                if dbs_checked > 0 and len(restored_slots) == dbs_checked:
                    self.scheduler.mark_scanned(min(restored_slots))

        if self._telegram is None:
            tg_accounts = self._account_runtimes if len(self._account_runtimes) > 1 else None
            self._telegram = TelegramController(
                db=self._db,
                trade_manager=self._trade_manager,
                accounts=tg_accounts,
                get_next_scan_fn=self.scheduler.get_next_scan_utc,
                get_health_fn=self.get_health_snapshot,
                get_live_state_fn=self.get_live_state_snapshot,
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

    def _is_runtime_healthy_for_data(self, acc: Dict[str, Any]) -> bool:
        if acc.get("status", "available") == "degraded" or not acc.get("available", True):
            return False
        if self.broker_type == "mt5":
            broker = acc.get("broker")
            if broker is None and acc.get("data_provider") is None:
                return False
            if broker is not None and getattr(broker, "_connected", True) is False:
                return False
        return True

    def _get_data_provider_for_runtime(self, acc: Dict[str, Any]) -> Any:
        existing = acc.get("data_provider")
        if existing is not None:
            return existing
        broker = acc.get("broker")
        data_helper = getattr(broker, "_data_helper", None) if broker is not None else None
        if data_helper is not None and callable(getattr(data_helper, "fetch_ohlcv", None)):
            return data_helper
        from data_provider import DataProvider

        data_src = "mt5" if self.broker_type == "mt5" else getattr(config, "DATA_SOURCE", "yfinance")
        prof = acc.get("profile")
        b_host = getattr(broker, "bridge_host", None) if broker is not None else None
        b_port = getattr(broker, "bridge_port", None) if broker is not None else None
        if b_host is None and prof is not None:
            b_host = prof.bridge_host
            b_port = prof.bridge_port
        dp = DataProvider(
            source=data_src,
            mt5_broker=broker,
            mt5_bridge_host=b_host,
            mt5_bridge_port=b_port,
        )
        acc["data_provider"] = dp
        return dp

    def _is_group_scans_by_broker_enabled(self) -> bool:
        return bool(getattr(config, "GROUP_SCANS_BY_BROKER", True))

    def _resolve_runtime_feed_group(self, acc: Dict[str, Any]) -> str:
        """
        Определяет детерминированный ключ feed-группы для профиля (без RPyC-вызовов):
        - при GROUP_SCANS_BY_BROKER=False всегда возвращает 'shared';
        - при наличии явного profile.feed_group использует его;
        - иначе использует broker.get_feed_group_key(profile.server) или fallback по server/bridge.
        """
        if not self._is_group_scans_by_broker_enabled():
            return "shared"

        prof = acc.get("profile")
        explicit = getattr(prof, "feed_group", None) if prof is not None else None
        if explicit is not None and str(explicit).strip():
            return str(explicit).strip().lower()

        default_server = str(getattr(prof, "server", "") or "").strip() if prof is not None else ""
        broker = acc.get("broker")
        get_key_fn = getattr(broker, "get_feed_group_key", None) if broker is not None else None
        if callable(get_key_fn):
            try:
                key = str(get_key_fn(default_server=default_server) or "").strip()
                if key:
                    return key
            except Exception as exc:
                logger.debug("Could not resolve feed_group from broker for [%s]: %s", acc.get("name"), exc)

        broker_server = str(getattr(broker, "server", "") or "").strip() if broker is not None else ""
        eff_server = broker_server or default_server
        if eff_server:
            return f"{eff_server.lower()}|mode=0|tz={eff_server.lower()}"
        if self.broker_type == "mt5" and prof is not None and prof.bridge_host:
            host_key = f"{str(prof.bridge_host).strip().lower()}:{prof.bridge_port or 18812}"
            return f"{host_key}|mode=0|tz=unknown"
        return "shared"

    def _build_feed_groups(self, runtimes: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        """Группирует профили по feed_group с сохранением порядка."""
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for acc in runtimes:
            g_key = self._resolve_runtime_feed_group(acc)
            groups.setdefault(g_key, []).append(acc)
        return groups

    def _get_profile_last_scan_slot(self, acc: Dict[str, Any]) -> Optional[str]:
        db = acc.get("db")
        if db is not None and callable(getattr(db, "get_state", None)):
            try:
                saved = db.get_state("last_scan_slot")
                if saved:
                    return str(saved)
            except Exception as exc:
                logger.debug("Could not read last_scan_slot from DB [%s]: %s", acc.get("name"), exc)
        in_mem = acc.get("_last_scan_slot")
        return str(in_mem) if in_mem else None

    def _get_pending_runtimes_for_slot(self, slot_key: Optional[str]) -> List[Dict[str, Any]]:
        if not slot_key:
            return list(self._account_runtimes)
        pending: List[Dict[str, Any]] = []
        for acc in self._account_runtimes:
            if self._get_profile_last_scan_slot(acc) != slot_key:
                pending.append(acc)
        return pending

    def _is_runtime_paused(self, acc: Dict[str, Any]) -> bool:
        """
        Проверяет (без RPyC-вызовов), находится ли профиль на паузе (/pause или Kill-Switch):
        1) TradeManager._manual_paused / is_paused
        2) SQLite account_state.is_paused
        """
        tm = acc.get("trade_manager")
        if tm is not None:
            raw_manual = getattr(tm, "_manual_paused", None)
            if isinstance(raw_manual, bool) and raw_manual:
                return True
            raw_tm_paused = getattr(tm, "is_paused", None)
            if isinstance(raw_tm_paused, bool) and raw_tm_paused:
                return True
            if callable(raw_tm_paused) and not type(raw_tm_paused).__module__.startswith("unittest.mock"):
                try:
                    res = raw_tm_paused()
                    if isinstance(res, bool) and res:
                        return True
                except Exception:
                    pass

        db = acc.get("db")
        if db is not None and callable(getattr(db, "get_account_state", None)):
            try:
                st = db.get_account_state()
                if isinstance(st, dict):
                    val = st.get("is_paused")
                    if isinstance(val, (bool, int)) and bool(val):
                        return True
            except Exception as exc:
                logger.debug("Could not read is_paused from DB [%s]: %s", acc.get("name"), exc)
        return False

    def _all_runtimes_completed_slot(self, slot_key: str) -> bool:
        if not self._account_runtimes:
            return True
        return all(self._get_profile_last_scan_slot(acc) == slot_key for acc in self._account_runtimes)

    def _get_ordered_data_candidates(
        self,
        group_key: Optional[str] = None,
        group_runtimes: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> List[Tuple[str, str, Any]]:
        """
        Возвращает упорядоченный список кандидатов (name, label, DataProvider) для контролируемого failover.
        При переданном group_runtimes failover строго изолирован внутри этой feed-группы.
        """
        eff_group = str(group_key or "shared")
        runtimes = list(group_runtimes) if group_runtimes is not None else list(self._account_runtimes)

        if self.broker_type == "mt5" and runtimes:
            healthy = [acc for acc in runtimes if self._is_runtime_healthy_for_data(acc)]
            ordered = list(healthy)
            # Если уже переключились на рабочий резервный профиль внутри группы — ставим его первым, пока он здоров
            with self._data_failover_lock:
                active_name = self._active_data_runtime_by_group.get(eff_group)
            if active_name:
                for idx, acc in enumerate(ordered):
                    if acc.get("name") == active_name:
                        if idx > 0:
                            ordered.insert(0, ordered.pop(idx))
                        break
            if not ordered:
                ordered = [
                    acc
                    for acc in runtimes
                    if acc.get("data_provider") is not None or acc.get("broker") is not None or acc.get("profile") is not None
                ]
            candidates: List[Tuple[str, str, Any]] = []
            for acc in ordered:
                name = str(acc.get("name") or "account")
                label = str(acc.get("label") or name)
                candidates.append((name, label, self._get_data_provider_for_runtime(acc)))
            if candidates:
                return candidates

        if runtimes:
            custom_candidates: List[Tuple[str, str, Any]] = []
            for acc in runtimes:
                if acc.get("data_provider") is not None:
                    name = str(acc.get("name") or "account")
                    label = str(acc.get("label") or name)
                    custom_candidates.append((name, label, acc["data_provider"]))
            if custom_candidates:
                return custom_candidates

        dp = self._ensure_data_provider(group_key=eff_group, group_runtimes=runtimes)
        return [("default", getattr(dp, "source", "default"), dp)]

    def _ensure_data_provider(
        self,
        group_key: Optional[str] = None,
        group_runtimes: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Any:
        eff_group = str(group_key or "shared")
        runtimes = list(group_runtimes) if group_runtimes is not None else list(self._account_runtimes)

        if self.broker_type == "mt5" and runtimes:
            healthy = [acc for acc in runtimes if self._is_runtime_healthy_for_data(acc)]
            chosen = None
            with self._data_failover_lock:
                active_name = self._active_data_runtime_by_group.get(eff_group)
            if active_name:
                chosen = next((a for a in healthy if a.get("name") == active_name), None)
            if chosen is None and healthy:
                chosen = healthy[0]
            if chosen is not None:
                dp = self._get_data_provider_for_runtime(chosen)
                self._data_provider = dp
                with self._data_failover_lock:
                    self._active_data_runtime_by_group[eff_group] = str(chosen.get("name") or "")
                return dp

        if self._data_provider is None:
            from data_provider import DataProvider

            data_src = "mt5" if self.broker_type == "mt5" else getattr(config, "DATA_SOURCE", "yfinance")
            b_host = None
            b_port = None
            if runtimes:
                prof = runtimes[0].get("profile")
                if prof is not None:
                    b_host = prof.bridge_host
                    b_port = prof.bridge_port
            self._data_provider = DataProvider(
                source=data_src,
                mt5_bridge_host=b_host,
                mt5_bridge_port=b_port,
            )
        return self._data_provider

    def _fetch_ohlcv_with_failover_with_source(
        self,
        symbols: Sequence[str],
        timeframe: str,
        lookback: int,
        drop_incomplete_bar: bool,
        enforce_freshness: bool,
        group_key: Optional[str] = None,
        group_runtimes: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Tuple[Dict[str, pd.DataFrame], str]:
        """
        Загружает OHLCV через первичный источник с автоматическим failover строго внутри
        указанной feed-группы. Возвращает (df_map, data_source_label).
        """
        eff_group = str(group_key or "shared")
        candidates = self._get_ordered_data_candidates(
            group_key=eff_group,
            group_runtimes=group_runtimes,
        )
        failed_sources: List[str] = []
        last_exc: Optional[Exception] = None

        for name, label, dp in candidates:
            try:
                data = dp.fetch_ohlcv(
                    symbols=list(symbols),
                    timeframe=timeframe,
                    lookback=lookback,
                    drop_incomplete_bar=drop_incomplete_bar,
                    enforce_freshness=enforce_freshness,
                )
                if data:
                    if failed_sources:
                        logger.warning(
                            "[DataFailover][group=%s] Источник данных (%s) переключён с [%s] на [%s] (загружено %d инструментов).",
                            eff_group,
                            timeframe,
                            ", ".join(failed_sources),
                            label,
                            len(data),
                        )
                    self._data_provider = dp
                    if name != "default":
                        with self._data_failover_lock:
                            self._active_data_runtime_by_group[eff_group] = name
                    return data, str(label)
                failed_sources.append(f"{label} (empty)")
                logger.warning(
                    "[DataFailover][group=%s] Источник [%s] вернул пустые %s свечи — пробуем следующий активный брокер группы...",
                    eff_group,
                    label,
                    timeframe,
                )
            except Exception as exc:
                last_exc = exc
                failed_sources.append(f"{label} ({exc})")
                logger.warning(
                    "[DataFailover][group=%s] Ошибка источника [%s] при загрузке %s свечей: %s — переключение внутри группы...",
                    eff_group,
                    label,
                    timeframe,
                    exc,
                )

        err_tail = f": {last_exc}" if last_exc is not None else ""
        raise RuntimeError(
            f"[ModalClient][group={eff_group}] Не удалось загрузить свежие {timeframe} свечи ни с одного источника "
            f"({'; '.join(failed_sources)}){err_tail}"
        )

    def _fetch_ohlcv_with_failover(
        self,
        symbols: Sequence[str],
        timeframe: str,
        lookback: int,
        drop_incomplete_bar: bool,
        enforce_freshness: bool,
        group_key: Optional[str] = None,
        group_runtimes: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Dict[str, pd.DataFrame]:
        """Загружает OHLCV с автоматическим failover строго внутри указанной feed-группы."""
        data, _ = self._fetch_ohlcv_with_failover_with_source(
            symbols=symbols,
            timeframe=timeframe,
            lookback=lookback,
            drop_incomplete_bar=drop_incomplete_bar,
            enforce_freshness=enforce_freshness,
            group_key=group_key,
            group_runtimes=group_runtimes,
        )
        return data

    def _collect_group_live_spreads(
        self,
        group_key: str,
        group_runtimes: Optional[Sequence[Dict[str, Any]]],
        symbols: Sequence[str],
    ) -> Dict[str, float]:
        """
        Собирает живые спреды (в пипсах) с активного брокера данной feed-группы.
        Никогда не роняет скан: при ошибке или отсутствии метода возвращает {}.
        """
        if not symbols:
            return {}

        runtimes = list(group_runtimes) if group_runtimes is not None else list(self._account_runtimes)
        chosen_broker: Any = None
        with self._data_failover_lock:
            active_name = self._active_data_runtime_by_group.get(str(group_key or "shared"))

        if active_name and runtimes:
            for acc in runtimes:
                if acc.get("name") == active_name and acc.get("broker") is not None:
                    chosen_broker = acc.get("broker")
                    break

        if chosen_broker is None and runtimes:
            for acc in runtimes:
                if self._is_runtime_healthy_for_data(acc) and acc.get("broker") is not None:
                    chosen_broker = acc.get("broker")
                    break
            if chosen_broker is None:
                for acc in runtimes:
                    if acc.get("broker") is not None:
                        chosen_broker = acc.get("broker")
                        break

        if chosen_broker is None:
            chosen_broker = self._broker

        collect_fn = getattr(chosen_broker, "collect_live_spreads_pips", None) if chosen_broker is not None else None
        if not callable(collect_fn):
            return {}

        try:
            raw_map = collect_fn(list(symbols))
        except Exception as exc:
            logger.warning(
                "[ModalClient][group=%s] Ошибка сбора живых спредов (fallback на SPREAD_PIPS): %s",
                group_key,
                exc,
            )
            return {}

        if not isinstance(raw_map, dict):
            return {}

        cleaned: Dict[str, float] = {}
        for k, v in raw_map.items():
            if v is None or isinstance(v, bool):
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fv) and fv > 0.0:
                cleaned[str(k)] = round(fv, 4)
        return cleaned

    def _prefetch_group_ohlcv(
        self,
        group_key: str,
        group_runtimes: Optional[Sequence[Dict[str, Any]]],
        force_scan: bool = False,
    ) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Dict[str, float], str, int]:
        """
        Фаза A для одной feed-группы: загружает свежие 1h и 15m свечи строго с мостов этой группы
        и сразу собирает живые спреды с того же активного брокера группы.
        Возвращает (pairs_1h, pairs_15m, spread_pips_map, data_source_label, target_symbols_count).
        """
        include_extra = self.broker_type == "mt5"
        universe = config.get_active_trading_universe(include_metals_and_indices=include_extra)
        if self.num_pairs > 0 and self.num_pairs < len(universe):
            target_symbols = universe[: self.num_pairs]
        else:
            target_symbols = universe

        logger.info(
            "[ModalClient][group=%s] Подготовка свежих 1h + 15m свечей для %d инструментов...",
            group_key,
            len(target_symbols),
        )
        pairs_1h, data_source = self._fetch_ohlcv_with_failover_with_source(
            symbols=target_symbols,
            timeframe=config.MACRO_TIMEFRAME,
            lookback=config.MACRO_LOOKBACK,
            drop_incomplete_bar=config.DROP_INCOMPLETE_BAR,
            enforce_freshness=(not force_scan),
            group_key=group_key,
            group_runtimes=group_runtimes,
        )
        self._last_modal_symbols_loaded = len(pairs_1h)

        # Для 15m загружаем только те символы, по которым есть свежие 1h бары
        symbols_15m = list(pairs_1h.keys())
        pairs_15m, data_source_15m = self._fetch_ohlcv_with_failover_with_source(
            symbols=symbols_15m,
            timeframe=config.MICRO_TIMEFRAME,
            lookback=config.MICRO_LOOKBACK,
            drop_incomplete_bar=config.DROP_INCOMPLETE_BAR,
            enforce_freshness=(not force_scan),
            group_key=group_key,
            group_runtimes=group_runtimes,
        )
        spread_pips_map = self._collect_group_live_spreads(
            group_key=group_key,
            group_runtimes=group_runtimes,
            symbols=symbols_15m,
        )
        return pairs_1h, pairs_15m, spread_pips_map, (data_source_15m or data_source), len(target_symbols)

    def _post_modal_ohlcv(
        self,
        pairs_1h: Dict[str, pd.DataFrame],
        pairs_15m: Dict[str, pd.DataFrame],
        force_scan: bool = False,
        group_key: Optional[str] = None,
        spread_pips_map: Optional[Dict[str, float]] = None,
    ) -> Tuple[Dict[str, Any], float]:
        """
        Фаза B: сжимает уже загруженные 1h + 15m свечи (и опциональные живые спреды) в gzip и отправляет HTTP POST
        на Modal.com со строгими таймаутами (connect=15s, read=145s) и максимум 1 ретраем
        только на транзиентный 502/503/504 или ConnectError. Возвращает (response_dict, elapsed_sec).
        """
        if not self.modal_endpoint_url:
            raise RuntimeError("MODAL_ENDPOINT_URL не задан.")

        grp_tag = f"[group={group_key}]" if group_key else ""
        payload_obj: Dict[str, Any] = {
            "force_scan": bool(force_scan),
            "top_pct": self.top_pct,
            "ohlcv_1h": _serialize_ohlcv_map(pairs_1h),
            "ohlcv_15m": _serialize_ohlcv_map(pairs_15m),
        }
        clean_spreads: Dict[str, float] = {}
        if isinstance(spread_pips_map, dict):
            for k, v in spread_pips_map.items():
                if v is None or isinstance(v, bool):
                    continue
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fv) and fv > 0.0:
                    clean_spreads[str(k)] = round(fv, 4)
        if clean_spreads:
            payload_obj["spread_pips_map"] = clean_spreads

        raw_bytes = json.dumps(payload_obj, separators=(",", ":")).encode("utf-8")
        gz_bytes = gzip.compress(raw_bytes, compresslevel=6)
        headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "Content-Encoding": "gzip",
        }
        if self.api_key:
            headers["X-API-Key"] = self.api_key

        logger.info(
            "[ModalClient]%s Отправка POST %s | 1h=%d, 15m=%d, live_spreads=%d/%d | payload=%.1f КБ (gzip) | timeout=(%.0fs, %.0fs)",
            grp_tag,
            self.modal_endpoint_url,
            len(pairs_1h),
            len(pairs_15m),
            len(clean_spreads),
            len(pairs_1h),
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
                        "[ModalClient]%s Ответ получен за %.2fs (GPU=%s, signals=%d, actionable=%s, waiting=%s)",
                        grp_tag,
                        elapsed,
                        data.get("gpu", "?"),
                        len(data.get("signals", [])),
                        data.get("actionable_signals_count", 0),
                        data.get("waiting_signals_count", 0),
                    )
                    return (data if isinstance(data, dict) else {"signals": []}), elapsed

                status = resp.status_code
                body_preview = resp.text[:300]
                if status in (502, 503, 504) and attempt == 1:
                    logger.warning(
                        "[ModalClient]%s Транзиентный HTTP %d (cold-start?), повтор через 5с: %s",
                        grp_tag,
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
                    logger.warning("[ModalClient]%s Ошибка подключения к Modal (%s), повтор через 5с...", grp_tag, exc)
                    time.sleep(5.0)
                    continue
                raise RuntimeError(f"Modal connection failed after 2 attempts: {exc}") from exc

        raise RuntimeError(f"Modal request failed: {last_exc}")

    def _fetch_signals_from_modal(
        self,
        force_scan: bool = False,
        group_key: Optional[str] = None,
        group_runtimes: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Собирает свежие 1h + 15m свечи (для указанной группы или всех профилей) и отправляет
        на Modal.com endpoint.
        """
        if not self.modal_endpoint_url:
            raise RuntimeError("MODAL_ENDPOINT_URL не задан.")

        eff_group = str(group_key or "shared")
        pairs_1h, pairs_15m, spread_pips_map, _, _ = self._prefetch_group_ohlcv(
            group_key=eff_group,
            group_runtimes=group_runtimes,
            force_scan=force_scan,
        )
        data, _ = self._post_modal_ohlcv(
            pairs_1h=pairs_1h,
            pairs_15m=pairs_15m,
            force_scan=force_scan,
            group_key=eff_group,
            spread_pips_map=spread_pips_map,
        )
        return data

    def _ensure_local_bot(self) -> Any:
        if self._local_bot is None:
            from bot import ForexTradingBot

            data_src = "mt5" if self.broker_type == "mt5" else getattr(config, "DATA_SOURCE", "yfinance")
            mt5_b = self._broker if self.broker_type == "mt5" else None
            self._local_bot = ForexTradingBot(device=self.device, data_source=data_src, mt5_broker=mt5_b)
        return self._local_bot

    def _resolve_account_equity_nonblocking(self, acc: Optional[Dict[str, Any]] = None) -> Optional[float]:
        """Best-effort non-blocking equity lookup for viewer notifications (never calls live RPyC)."""
        acc_name = str(acc.get("name") or "") if isinstance(acc, dict) else ""
        live = getattr(self, "_last_live_state", None)
        if isinstance(live, dict):
            live_accs = live.get("accounts")
            if isinstance(live_accs, dict):
                entry = live_accs.get(acc_name) if acc_name else (next(iter(live_accs.values()), None))
                if isinstance(entry, dict) and entry.get("equity") is not None:
                    try:
                        return float(entry["equity"])
                    except (TypeError, ValueError):
                        pass

        tm = acc.get("trade_manager") if isinstance(acc, dict) else self._trade_manager
        broker = getattr(tm, "broker", None) if tm is not None else None
        if broker is not None and callable(getattr(broker, "get_cached_account_info", None)):
            try:
                cached = broker.get_cached_account_info()
                if isinstance(cached, dict) and cached.get("equity") is not None:
                    return float(cached["equity"])
            except Exception:
                pass

        db_obj = acc.get("db") if isinstance(acc, dict) else self._db
        if db_obj is not None and callable(getattr(db_obj, "get_account_state", None)):
            try:
                st = db_obj.get_account_state()
                if isinstance(st, dict) and st.get("balance") is not None:
                    return float(st["balance"])
            except Exception:
                pass
        return None

    def _broadcast_viewer_signal_for_event(
        self,
        ev: Dict[str, Any],
        account_label: Optional[str] = None,
        acc: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Dispatch clean viewer trade open/close notifications without blocking the trading loop."""
        if self._telegram is None:
            return
        ev_type = str(ev.get("type") or ev.get("event_type") or ev.get("event") or "").upper()
        if ev_type not in ("ORDER_FILLED", "LIMIT_FILLED", "POSITION_CLOSED", "REVERSAL_CLOSE"):
            return

        data = ev.get("data") if isinstance(ev.get("data"), dict) else {}
        db_obj = acc.get("db") if isinstance(acc, dict) else self._db
        pos_id = data.get("position_id") or ev.get("position_id")
        if pos_id is None and isinstance(data.get("order"), dict):
            pos_id = data["order"].get("position_id")
        if pos_id is None and isinstance(data.get("fill_result"), dict):
            pos_id = data["fill_result"].get("position_id")

        pos_row: Dict[str, Any] = {}
        if pos_id is not None and db_obj is not None and callable(getattr(db_obj, "get_position", None)):
            try:
                fetched = db_obj.get_position(int(pos_id))
                if isinstance(fetched, dict):
                    pos_row = fetched
            except Exception:
                pos_row = {}

        acc_key = str(acc.get("name") or account_label or "primary") if isinstance(acc, dict) else str(account_label or "primary")
        dedup_key = f"{acc_key}:pos:{pos_id}" if pos_id is not None else None

        symbol = str(
            ev.get("symbol")
            or data.get("symbol")
            or pos_row.get("symbol")
            or ev.get("ticker")
            or pos_row.get("ticker")
            or ""
        )
        direction = str(
            data.get("direction")
            or ev.get("direction")
            or pos_row.get("direction")
            or ""
        ).upper()
        if not symbol:
            return

        if ev_type in ("ORDER_FILLED", "LIMIT_FILLED"):
            open_fn = getattr(self._telegram, "broadcast_viewer_trade_open", None)
            if not callable(open_fn):
                return
            entry_price = (
                data.get("entry_price")
                if data.get("entry_price") is not None
                else (data.get("price") if data.get("price") is not None else pos_row.get("entry_price"))
            )
            stop_loss = (
                data.get("stop_loss")
                if data.get("stop_loss") is not None
                else (pos_row.get("current_sl") if pos_row.get("current_sl") is not None else pos_row.get("initial_sl"))
            )
            take_profit = (
                data.get("take_profit")
                if data.get("take_profit") is not None
                else pos_row.get("take_profit")
            )
            equity_usd = self._resolve_account_equity_nonblocking(acc)
            open_fn(
                symbol=symbol,
                direction=direction or "LONG",
                entry_price=entry_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                account_label=account_label,
                equity_usd=equity_usd,
                dedup_key=dedup_key,
            )
            return

        close_fn = getattr(self._telegram, "broadcast_viewer_trade_close", None)
        if not callable(close_fn):
            return
        close_price = (
            data.get("exit_price")
            if data.get("exit_price") is not None
            else (data.get("close_price") if data.get("close_price") is not None else pos_row.get("exit_price"))
        )
        r_multiple = data.get("pnl_r") if data.get("pnl_r") is not None else pos_row.get("pnl_r")
        pips = data.get("pnl_pips") if data.get("pnl_pips") is not None else pos_row.get("pnl_pips")
        if pips is None and close_price is not None:
            entry_ref = data.get("entry_price") if data.get("entry_price") is not None else pos_row.get("entry_price")
            if entry_ref is not None:
                try:
                    pip_sz = DataProvider.get_pip_size(str(ev.get("ticker") or pos_row.get("ticker") or symbol))
                    if pip_sz > 0:
                        diff = (
                            (float(close_price) - float(entry_ref))
                            if (direction or "LONG") == "LONG"
                            else (float(entry_ref) - float(close_price))
                        )
                        pips = round(diff / pip_sz, 1)
                except Exception:
                    pass
        pnl_usd = (
            data.get("pnl_usd")
            if data.get("pnl_usd") is not None
            else (data.get("pnl") if data.get("pnl") is not None else pos_row.get("pnl_usd"))
        )
        close_reason = (
            data.get("exit_reason")
            or data.get("close_reason")
            or pos_row.get("exit_reason")
            or data.get("reason")
            or "SERVER_CLOSED"
        )
        # Prefer freshly updated DB balance right after close, fallback to live_state equity
        equity_usd: Optional[float] = None
        if db_obj is not None and callable(getattr(db_obj, "get_account_state", None)):
            try:
                st = db_obj.get_account_state()
                if isinstance(st, dict) and st.get("balance") is not None:
                    equity_usd = float(st["balance"])
            except Exception:
                pass
        if equity_usd is None:
            equity_usd = self._resolve_account_equity_nonblocking(acc)

        close_fn(
            symbol=symbol,
            direction=direction or "LONG",
            close_price=close_price,
            r_multiple=r_multiple,
            pips=pips,
            pnl_usd=pnl_usd,
            equity_usd=equity_usd,
            close_reason=close_reason,
            account_label=account_label,
            dedup_key=dedup_key,
        )

    def _emit_events(
        self,
        events: Any,
        account_label: Optional[str] = None,
        acc: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Forward TradeManager events to TelegramController (admin alerts + viewer signal cards)."""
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
                try:
                    self._broadcast_viewer_signal_for_event(ev, account_label=account_label, acc=acc)
                except Exception as exc:
                    logger.warning("Viewer signal broadcast failed (non-fatal): %s", exc)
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

    def _get_account_tick_lock(self, acc: Dict[str, Any]) -> threading.Lock:
        with self._tick_state_lock:
            lock = acc.get("tick_lock")
            if lock is None:
                lock = threading.Lock()
                acc["tick_lock"] = lock
            return lock

    def _get_tick_executor(self, worker_count: int) -> concurrent.futures.ThreadPoolExecutor:
        with self._tick_state_lock:
            if self._tick_executor is None:
                self._tick_executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=max(2, int(worker_count)),
                    thread_name_prefix="AccountTick",
                )
            return self._tick_executor

    def _get_telemetry_executor(self, worker_count: int) -> concurrent.futures.ThreadPoolExecutor:
        with self._tick_state_lock:
            if self._telemetry_executor is None:
                self._telemetry_executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=max(2, int(worker_count)),
                    thread_name_prefix="LiveTelemetry",
                )
            return self._telemetry_executor

    def _get_scan_dispatch_executor(self, worker_count: int) -> concurrent.futures.ThreadPoolExecutor:
        with self._tick_state_lock:
            if self._scan_dispatch_executor is None:
                self._scan_dispatch_executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=max(2, int(worker_count)),
                    thread_name_prefix="ScanDispatch",
                )
            return self._scan_dispatch_executor

    def _is_account_mt5_connected(self, acc: Dict[str, Any]) -> bool:
        """Неблокирующая проверка состояния подключения брокера для heartbeat."""
        broker = acc.get("broker")
        if broker is None:
            return False if self.broker_type == "mt5" else (acc.get("trade_manager") is not None)
        is_conn_fn = getattr(broker, "is_connected", None)
        if callable(is_conn_fn):
            try:
                return bool(is_conn_fn())
            except Exception:
                return False
        if self.broker_type == "mt5":
            return bool(getattr(broker, "_connected", False))
        return bool(getattr(broker, "_connected", True))

    def _get_api_target(self) -> str:
        if self.modal_endpoint_url:
            return "modal"
        if self.kronos_api_url:
            return "api"
        return "local"

    def _get_scan_source(self) -> str:
        return "modal" if self.modal_endpoint_url else "local"

    def _compute_account_hb_status(self, acc: Dict[str, Any]) -> Tuple[str, bool]:
        mt5_conn = self._is_account_mt5_connected(acc)
        with self._tick_state_lock:
            raw_tick_status = acc.get("tick_status")
            acc_status = acc.get("status")
            has_tm = acc.get("trade_manager") is not None
        if raw_tick_status in ("ok", "degraded", "error"):
            hb_status = str(raw_tick_status)
            if hb_status == "ok" and not mt5_conn:
                hb_status = "degraded"
        elif acc_status == "degraded" or not has_tm:
            hb_status = "degraded"
        else:
            hb_status = "ok" if mt5_conn else "degraded"
        return hb_status, bool(mt5_conn)

    def _collect_account_live_metrics(
        self,
        acc: Dict[str, Any],
        mt5_conn: bool,
        hb_status: str,
    ) -> Dict[str, Any]:
        """
        Собирает метрики счёта и открытых позиций без зависания тика и без спама RPyC:
        - при отвале моста использует только память/SQLite (0 RPyC-вызовов);
        - при здоровом мосте предпочитает кеш, обновлённый в текущем тике.
        """
        broker = acc.get("broker")
        db = acc.get("db")
        prof = acc.get("profile")

        acc_info: Dict[str, Any] = {}
        is_healthy = bool(mt5_conn and hb_status == "ok" and broker is not None)

        # 1. Account metrics (balance, equity, floating_pnl, margin_free, server)
        cached_acc_fn = getattr(broker, "get_cached_account_info", None) if broker is not None else None
        if callable(cached_acc_fn):
            try:
                cached = cached_acc_fn()
                if isinstance(cached, dict) and cached:
                    acc_info.update(cached)
            except Exception:
                pass

        if not acc_info and is_healthy and not callable(cached_acc_fn):
            get_info_fn = getattr(broker, "get_account_info", None)
            if callable(get_info_fn):
                try:
                    live_info = get_info_fn()
                    if isinstance(live_info, dict):
                        acc_info.update(live_info)
                except Exception as exc:
                    logger.debug("Live state get_account_info fallback for %s: %s", acc.get("name"), exc)

        if (not acc_info or acc_info.get("balance") is None) and db is not None and hasattr(db, "get_account_state"):
            try:
                db_state = db.get_account_state()
                if isinstance(db_state, dict):
                    acc_info.setdefault("balance", db_state.get("balance"))
            except Exception:
                pass

        balance = acc_info.get("balance")
        balance_f = round(float(balance), 2) if balance is not None else None
        equity = acc_info.get("equity")
        equity_f = round(float(equity), 2) if equity is not None else balance_f
        raw_fpnl = acc_info.get("floating_pnl")
        if raw_fpnl is not None:
            floating_pnl_f: Optional[float] = round(float(raw_fpnl), 2)
        elif balance_f is not None and equity_f is not None:
            floating_pnl_f = round(equity_f - balance_f, 2)
        else:
            floating_pnl_f = None
        margin_free = acc_info.get("margin_free")
        margin_free_f = round(float(margin_free), 2) if margin_free is not None else None

        server = (
            acc_info.get("server")
            or (getattr(broker, "server", None) if broker is not None else None)
            or (getattr(prof, "server", None) if prof is not None else None)
        )

        # 2. Open positions (prefer DB + broker in-memory cache; never call live RPyC when degraded)
        raw_positions: List[Dict[str, Any]] = []
        cached_pos_map: Dict[int, Dict[str, Any]] = {}
        cached_pos_fn = getattr(broker, "get_cached_live_positions", None) if broker is not None else None
        if callable(cached_pos_fn):
            try:
                cmap = cached_pos_fn()
                if isinstance(cmap, dict):
                    cached_pos_map = cmap
            except Exception:
                pass

        if db is not None and hasattr(db, "get_open_positions"):
            try:
                raw_positions = list(db.get_open_positions() or [])
            except Exception:
                raw_positions = []

        # Для брокеров без get_cached_live_positions (например, PaperBroker) безопасно читаем живые котировки
        if is_healthy and not callable(cached_pos_fn) and broker is not None and callable(getattr(broker, "get_open_positions", None)):
            try:
                broker_positions = list(broker.get_open_positions() or [])
                if broker_positions:
                    raw_positions = broker_positions
            except Exception:
                pass

        open_positions_out: List[Dict[str, Any]] = []
        for pos in raw_positions:
            meta = pos.get("meta") if isinstance(pos.get("meta"), dict) else {}
            pos_id = pos.get("id")
            mt5_ticket = int(meta.get("mt5_ticket") or 0)
            mt5_ident = int(meta.get("mt5_position_identifier") or 0)
            live_extra = (
                cached_pos_map.get(mt5_ident)
                or cached_pos_map.get(mt5_ticket)
                or {}
            )

            entry_px = float(pos.get("entry_price") or 0.0)
            cur_px_raw = (
                live_extra.get("current_price")
                if live_extra.get("current_price") is not None
                else pos.get("current_price")
            )
            cur_px = float(cur_px_raw) if cur_px_raw is not None else None

            upnl_raw = (
                live_extra.get("floating_pnl_usd")
                if live_extra.get("floating_pnl_usd") is not None
                else pos.get("unrealized_pnl")
            )
            upnl_usd = round(float(upnl_raw), 2) if upnl_raw is not None else None
            risk_amt = float(pos.get("risk_amount") or 0.0)
            if upnl_usd is not None and risk_amt > 1e-6:
                upnl_r: Optional[float] = round(upnl_usd / risk_amt, 4)
            else:
                upnl_r = None

            swap_val = float(
                live_extra.get("swap")
                if live_extra.get("swap") is not None
                else (pos.get("swap") or 0.0)
            )
            comm_val = float(
                live_extra.get("commission")
                if live_extra.get("commission") is not None
                else (pos.get("commission") or 0.0)
            )
            broker_sym = str(
                live_extra.get("broker_symbol")
                or pos.get("broker_symbol")
                or meta.get("broker_symbol")
                or pos.get("ticker")
                or ""
            )

            open_positions_out.append({
                "position_id": pos_id,
                "ticket": mt5_ticket if mt5_ticket > 0 else pos_id,
                "symbol": str(pos.get("symbol") or pos.get("ticker") or ""),
                "broker_symbol": broker_sym,
                "direction": str(pos.get("direction") or "").upper(),
                "volume": float(pos.get("lot_size") or 0.0),
                "entry_price": entry_px,
                "current_price": cur_px,
                "sl": float(pos.get("current_sl") if pos.get("current_sl") is not None else (pos.get("initial_sl") or 0.0)),
                "tp": float(pos.get("take_profit") or 0.0),
                "floating_pnl_usd": upnl_usd,
                "floating_pnl_r": upnl_r,
                "swap": round(swap_val, 2),
                "commission": round(comm_val, 2),
                "opened_at_utc": pos.get("opened_at_utc"),
            })

        with self._tick_state_lock:
            last_error_val = acc.get("last_error")
            last_tick_utc_val = acc.get("last_tick_utc")
            telemetry_updated_at_val = acc.get("telemetry_updated_at_utc") or last_tick_utc_val

        return {
            "label": str(acc.get("label") or acc.get("name") or "account"),
            "server": server,
            "feed_group": self._resolve_runtime_feed_group(acc),
            "status": hb_status,
            "mt5_connected": bool(mt5_conn),
            "last_error": last_error_val,
            "last_tick_utc": last_tick_utc_val,
            "telemetry_updated_at_utc": telemetry_updated_at_val,
            "balance": balance_f,
            "equity": equity_f,
            "floating_pnl": floating_pnl_f,
            "margin_free": margin_free_f,
            "open_positions": open_positions_out,
        }

    def _get_last_scan_payload(self) -> Optional[Dict[str, Any]]:
        if self._last_scan_summary is not None:
            return dict(self._last_scan_summary)
        for acc in self._account_runtimes:
            db = acc.get("db")
            if db is not None and callable(getattr(db, "get_latest_scan_run", None)):
                try:
                    latest = db.get_latest_scan_run()
                    if isinstance(latest, dict):
                        return {
                            "timestamp_utc": latest.get("timestamp_utc"),
                            "source": latest.get("source"),
                            "status": latest.get("status"),
                            "duration_sec": latest.get("duration_sec"),
                            "symbols_loaded": latest.get("symbols_loaded"),
                            "candidates_total": latest.get("candidates_total"),
                            "candidates_passed": latest.get("candidates_passed"),
                            "orders_opened": latest.get("orders_opened"),
                            "error_message": latest.get("error_message"),
                        }
                except Exception:
                    pass
        return None

    def get_live_state_snapshot(self, now_utc: Optional[datetime] = None) -> Dict[str, Any]:
        """Формирует актуальный JSON-контракт live-снимка без блокировки RPyC."""
        now_iso = _normalize_utc(now_utc).isoformat()
        accounts_payload: Dict[str, Dict[str, Any]] = {}
        for idx, acc in enumerate(self._account_runtimes):
            name = str(acc.get("name") or f"account_{idx + 1}")
            hb_status, mt5_conn = self._compute_account_hb_status(acc)
            accounts_payload[name] = self._collect_account_live_metrics(acc, mt5_conn, hb_status)

        return {
            "updated_at_utc": now_iso,
            "broker_type": self.broker_type,
            "api_target": self._get_api_target(),
            "last_scan": self._get_last_scan_payload(),
            "accounts": accounts_payload,
        }

    def _write_live_state(self, now_utc: Optional[datetime] = None) -> Dict[str, Any]:
        """Атомарно записывает reports/.live_state.json (temp-файл + os.replace)."""
        payload = self.get_live_state_snapshot(now_utc=now_utc)
        target = get_live_state_path(self.live_state_path)
        parent = os.path.dirname(os.path.abspath(target))
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = f"{target}.tmp.{os.getpid()}.{threading.get_ident()}"
        try:
            with open(tmp_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
                fh.flush()
            os.replace(tmp_path, target)
        except Exception as exc:
            logger.warning("Could not write live state to %s: %s", target, exc)
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
        return payload

    def _has_active_positions_or_orders(self) -> bool:
        """Проверяет (read-only), есть ли открытые позиции или активные лимитки на любом профиле."""
        for acc in self._account_runtimes:
            db = acc.get("db")
            if db is not None:
                if callable(getattr(db, "get_open_positions", None)):
                    try:
                        if db.get_open_positions():
                            return True
                    except Exception:
                        pass
                if callable(getattr(db, "get_pending_orders", None)):
                    try:
                        if db.get_pending_orders():
                            return True
                    except Exception:
                        pass
            broker = acc.get("broker")
            cached_pos_fn = getattr(broker, "get_cached_live_positions", None) if broker is not None else None
            if callable(cached_pos_fn):
                try:
                    if cached_pos_fn():
                        return True
                except Exception:
                    pass
        return False

    def get_live_telemetry_interval_sec(self, now_utc: Optional[datetime] = None) -> Optional[float]:
        """
        Возвращает адаптивный интервал (сек) быстрого обновления .live_state.json:
        - None в WEEKEND (быстрый опрос отключён, остаётся стандартный цикл 60s);
        - LIVE_TELEMETRY_OPEN_SEC (4.0s) при наличии открытых позиций или активных лимиток;
        - LIVE_TELEMETRY_IDLE_SEC (20.0s) в простое при открытом рынке.
        """
        now = _normalize_utc(now_utc)
        if is_forex_weekend_closed(now):
            return None
        if self._has_active_positions_or_orders():
            return float(self.live_telemetry_open_sec)
        return float(self.live_telemetry_idle_sec)

    def _record_telemetry_failure(self, acc: Dict[str, Any], now_m: float, reason: str) -> None:
        with self._tick_state_lock:
            fails = int(acc.get("telemetry_fail_count") or 0) + 1
            backoff_sec = min(15.0 * (2 ** (fails - 1)), 60.0)
            acc["telemetry_fail_count"] = fails
            acc["telemetry_backoff_until_monotonic"] = now_m + backoff_sec
        logger.warning(
            "Fast live telemetry refresh for [%s] failed (%s); backing off for %.0fs (attempt #%d).",
            acc.get("name"),
            reason,
            backoff_sec,
            fails,
        )

    def _record_telemetry_success(self, acc: Dict[str, Any], now_iso: str) -> None:
        with self._tick_state_lock:
            acc["telemetry_fail_count"] = 0
            acc["telemetry_backoff_until_monotonic"] = 0.0
            acc["telemetry_updated_at_utc"] = now_iso

    def refresh_live_telemetry(self, now_utc: Optional[datetime] = None) -> bool:
        """
        Лёгкое ограниченное по времени (bounded timeout) read-only обновление .live_state.json
        между 60s тиками:
        - никогда не блокирует MainThread дольше live_telemetry_timeout_sec (~4с) при зависании RPyC;
        - использует per-account backoff (15с -> 30с -> 60с) при повторяющихся сбоях RPyC;
        - пропускается, если идёт AI-Scan или тик конкретного профиля ещё занят;
        - обновляет .live_state.json только если хотя бы один профиль реально обновил телеметрию;
        - не пишет в SQLite, не меняет статус счёта и не шлёт алерты в Telegram при сбое RPyC.
        """
        if not self._account_runtimes:
            return False
        if self._scan_lock.locked():
            logger.debug("Skipping fast live telemetry refresh while AI-Scan is running.")
            return False

        now = _normalize_utc(now_utc)
        now_iso = now.isoformat()
        now_m = time.monotonic()

        def _worker(refresh_fn: Any, lock: threading.Lock) -> bool:
            try:
                return bool(refresh_fn())
            finally:
                lock.release()

        submitted: List[Tuple[Dict[str, Any], concurrent.futures.Future]] = []
        any_refreshed = False

        for acc in self._account_runtimes:
            hb_status, mt5_conn = self._compute_account_hb_status(acc)
            broker = acc.get("broker")
            if not (mt5_conn and hb_status == "ok" and broker is not None):
                continue

            with self._tick_state_lock:
                backoff_until = float(acc.get("telemetry_backoff_until_monotonic") or 0.0)
            if now_m < backoff_until:
                logger.debug(
                    "Skipping fast live telemetry refresh for [%s]: in failure backoff (%.1fs left).",
                    acc.get("name"),
                    backoff_until - now_m,
                )
                continue

            acc_lock = self._get_account_tick_lock(acc)
            if not acc_lock.acquire(blocking=False):
                logger.debug(
                    "Skipping fast live telemetry refresh for [%s]: account tick lock busy.",
                    acc.get("name"),
                )
                continue

            refresh_fn = getattr(broker, "refresh_live_telemetry_cache", None)
            if not callable(refresh_fn):
                acc_lock.release()
                self._record_telemetry_success(acc, now_iso)
                any_refreshed = True
                continue

            try:
                executor = self._get_telemetry_executor(len(self._account_runtimes))
                fut = executor.submit(_worker, refresh_fn, acc_lock)
                submitted.append((acc, fut))
            except Exception as exc:
                acc_lock.release()
                self._record_telemetry_failure(acc, now_m, f"submit error: {exc}")

        if submitted:
            timeout_sec = max(0.2, float(getattr(self, "live_telemetry_timeout_sec", 4.0)))
            concurrent.futures.wait(
                [f for _, f in submitted],
                timeout=timeout_sec,
                return_when=concurrent.futures.ALL_COMPLETED,
            )
            done_m = time.monotonic()
            for acc, fut in submitted:
                if fut.done():
                    try:
                        refreshed = bool(fut.result())
                    except Exception as exc:
                        self._record_telemetry_failure(acc, done_m, f"transient RPyC error: {exc}")
                        continue
                    if refreshed:
                        self._record_telemetry_success(acc, now_iso)
                        any_refreshed = True
                    else:
                        self._record_telemetry_failure(acc, done_m, "refresh_live_telemetry_cache returned False")
                else:
                    self._record_telemetry_failure(acc, done_m, f"timeout >{timeout_sec:.1f}s")

        if not any_refreshed:
            return True

        try:
            self._write_live_state(now_utc=now)
            return True
        except Exception as exc:
            logger.warning("Fast live telemetry write failed: %s", exc)
            return False

    def _wait_between_ticks(self, loop_start: float) -> None:
        """
        Нарезает ожидание до следующего 60s тика на адаптивные шаги быстрого
        обновления .live_state.json без создания конкурирующих потоков.
        """
        next_tick_at = max(loop_start + float(self.tick_interval_sec), time.monotonic() + 1.0)
        while not self._stop_event.is_set():
            remaining = next_tick_at - time.monotonic()
            if remaining <= 0.0:
                break
            interval = self.get_live_telemetry_interval_sec()
            if interval is None or remaining <= interval:
                self._stop_event.wait(timeout=max(0.05, remaining))
                break
            if self._stop_event.wait(timeout=interval):
                break
            if (next_tick_at - time.monotonic()) <= 1.0:
                continue
            self.refresh_live_telemetry()

    def _maybe_record_equity_snapshots(
        self,
        acc_events_by_name: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        now_utc: Optional[datetime] = None,
        live_payload: Optional[Dict[str, Any]] = None,
    ) -> int:
        """
        Записывает equity_snapshots в SQLite:
        - периодически раз в EQUITY_SNAPSHOT_INTERVAL_MIN (по умолчанию 15 мин);
        - принудительно сразу при открытии/закрытии сделки (ORDER_FILLED / LIMIT_FILLED / POSITION_CLOSED / REVERSAL_CLOSE).
        """
        now = _normalize_utc(now_utc)
        now_m = time.monotonic()
        trade_trigger_types = {"ORDER_FILLED", "LIMIT_FILLED", "POSITION_CLOSED", "REVERSAL_CLOSE"}
        accounts_map = (live_payload or {}).get("accounts", {}) if isinstance(live_payload, dict) else {}
        written = 0

        for idx, acc in enumerate(self._account_runtimes):
            db = acc.get("db")
            if db is None or not callable(getattr(db, "record_equity_snapshot", None)):
                continue
            name = str(acc.get("name") or f"account_{idx + 1}")
            ev_list = (acc_events_by_name or {}).get(name, [])
            forced = any(
                isinstance(e, dict) and str(e.get("type", "")).upper() in trade_trigger_types
                for e in ev_list
            )
            last_m = acc.get("last_equity_snapshot_monotonic")
            due = (last_m is None) or ((now_m - float(last_m)) >= self.equity_snapshot_interval_sec)
            if not forced and not due:
                continue

            entry = accounts_map.get(name)
            if not isinstance(entry, dict):
                hb_status, mt5_conn = self._compute_account_hb_status(acc)
                entry = self._collect_account_live_metrics(acc, mt5_conn, hb_status)

            bal = entry.get("balance")
            eq = entry.get("equity")
            if bal is None:
                continue
            if eq is None:
                eq = bal
            try:
                db.record_equity_snapshot(
                    balance=float(bal),
                    equity=float(eq),
                    floating_pnl=entry.get("floating_pnl"),
                    margin_free=entry.get("margin_free"),
                    open_positions_count=len(entry.get("open_positions") or []),
                    timestamp_utc=now,
                )
                acc["last_equity_snapshot_monotonic"] = now_m
                written += 1
            except Exception as exc:
                logger.warning("Could not record equity_snapshot for [%s]: %s", name, exc)
        return written

    def _record_scan_run_for_runtimes(
        self,
        runtimes: Sequence[Dict[str, Any]],
        *,
        source: str,
        status: str,
        duration_sec: Optional[float] = None,
        symbols_loaded: int = 0,
        candidates_total: int = 0,
        candidates_passed: int = 0,
        orders_opened_by_acc: Optional[Dict[str, int]] = None,
        total_orders_opened: int = 0,
        error_message: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        now_utc: Optional[datetime] = None,
        update_summary: bool = True,
    ) -> None:
        now = _normalize_utc(now_utc)
        if update_summary:
            self._last_scan_summary = {
                "timestamp_utc": now.isoformat(),
                "source": str(source).strip().lower(),
                "status": str(status).strip().lower(),
                "duration_sec": round(float(duration_sec), 3) if duration_sec is not None else None,
                "symbols_loaded": int(symbols_loaded),
                "candidates_total": int(candidates_total),
                "candidates_passed": int(candidates_passed),
                "orders_opened": int(total_orders_opened),
                "error_message": error_message,
            }
        seen_dbs: set = set()
        for idx, acc in enumerate(runtimes):
            db = acc.get("db")
            if db is None or id(db) in seen_dbs or not callable(getattr(db, "record_scan_run", None)):
                continue
            seen_dbs.add(id(db))
            name = str(acc.get("name") or f"account_{idx + 1}")
            acc_opened = (
                int(orders_opened_by_acc.get(name, 0))
                if orders_opened_by_acc is not None
                else int(total_orders_opened)
            )
            try:
                db.record_scan_run(
                    source=source,
                    status=status,
                    duration_sec=duration_sec,
                    symbols_loaded=symbols_loaded,
                    candidates_total=candidates_total,
                    candidates_passed=candidates_passed,
                    orders_opened=acc_opened,
                    error_message=error_message,
                    details=details,
                    timestamp_utc=now,
                )
            except Exception as exc:
                logger.warning("Could not record scan_run for [%s]: %s", name, exc)

    def _record_scan_run_all_dbs(
        self,
        *,
        source: str,
        status: str,
        duration_sec: Optional[float] = None,
        symbols_loaded: int = 0,
        candidates_total: int = 0,
        candidates_passed: int = 0,
        orders_opened_by_acc: Optional[Dict[str, int]] = None,
        total_orders_opened: int = 0,
        error_message: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        now_utc: Optional[datetime] = None,
    ) -> None:
        self._record_scan_run_for_runtimes(
            self._account_runtimes,
            source=source,
            status=status,
            duration_sec=duration_sec,
            symbols_loaded=symbols_loaded,
            candidates_total=candidates_total,
            candidates_passed=candidates_passed,
            orders_opened_by_acc=orders_opened_by_acc,
            total_orders_opened=total_orders_opened,
            error_message=error_message,
            details=details,
            now_utc=now_utc,
            update_summary=True,
        )

    def _check_bridge_status_transitions(self, now_utc: Optional[datetime] = None) -> None:
        """
        Отслеживает переходы состояния моста каждого профиля (ok <-> degraded) с антиспамом:
        алерт в Telegram уходит строго 1 раз при переходе, без дублей на следующих тиках.
        Технические алерты мостов отправляются только пользователям с `can_view_tech=True`.
        """
        now = _normalize_utc(now_utc)
        send_fn = (
            (getattr(self._telegram, "send_tech_message", None) or getattr(self._telegram, "send_message", None))
            if self._telegram is not None
            else None
        )

        for idx, acc in enumerate(self._account_runtimes):
            hb_status, mt5_conn = self._compute_account_hb_status(acc)
            cur_state = "ok" if (hb_status == "ok" and mt5_conn) else "degraded"
            prev_state = acc.get("last_notified_bridge_state")
            label = str(acc.get("label") or acc.get("name") or f"account_{idx + 1}")
            db = acc.get("db")

            if prev_state is None:
                acc["last_notified_bridge_state"] = cur_state
                if cur_state == "ok":
                    continue
                # Профиль стартовал сразу в degraded — фиксируем 1 алерт и инцидент
                err_txt = str(acc.get("last_error") or "Потеря связи с MT5 мостом")
                acc["bridge_outages_today"] = int(acc.get("bridge_outages_today") or 0) + 1
                if db is not None and callable(getattr(db, "log_event", None)):
                    try:
                        db.log_event(
                            event_type="BRIDGE_DEGRADED",
                            message=f"[{label}] Мост недоступен (degraded): {err_txt}",
                            payload={"status": hb_status, "mt5_connected": mt5_conn, "error": err_txt},
                            timestamp_utc=now,
                        )
                    except Exception:
                        pass
                if callable(send_fn):
                    send_fn(
                        f"⚠️ <b>Алерт моста MT5</b> | 🏷 <b>[{html.escape(label)}]</b>\n"
                        f"Статус: <b>DEGRADED</b> (<code>{html.escape(hb_status)}</code>)\n"
                        f"❌ Причина: <code>{html.escape(err_txt[:300])}</code>\n"
                        f"🕒 Время: <code>{now.strftime('%Y-%m-%d %H:%M:%S UTC')}</code>",
                        parse_mode="HTML",
                    )
                continue

            if prev_state == cur_state:
                continue

            acc["last_notified_bridge_state"] = cur_state
            if cur_state == "degraded":
                err_txt = str(acc.get("last_error") or "Потеря связи с MT5 мостом")
                acc["bridge_outages_today"] = int(acc.get("bridge_outages_today") or 0) + 1
                if db is not None and callable(getattr(db, "log_event", None)):
                    try:
                        db.log_event(
                            event_type="BRIDGE_DEGRADED",
                            message=f"[{label}] Переход ok -> degraded: {err_txt}",
                            payload={"status": hb_status, "mt5_connected": mt5_conn, "error": err_txt},
                            timestamp_utc=now,
                        )
                    except Exception:
                        pass
                if callable(send_fn):
                    send_fn(
                        f"⚠️ <b>Деградация моста MT5</b> | 🏷 <b>[{html.escape(label)}]</b>\n"
                        f"Переход: <code>ok → degraded</code>\n"
                        f"❌ Причина: <code>{html.escape(err_txt[:300])}</code>\n"
                        f"🕒 Время: <code>{now.strftime('%Y-%m-%d %H:%M:%S UTC')}</code>",
                        parse_mode="HTML",
                    )
            else:
                if db is not None and callable(getattr(db, "log_event", None)):
                    try:
                        db.log_event(
                            event_type="BRIDGE_RECOVERED",
                            message=f"[{label}] Переход degraded -> ok",
                            payload={"status": "ok", "mt5_connected": True},
                            timestamp_utc=now,
                        )
                    except Exception:
                        pass
                if callable(send_fn):
                    send_fn(
                        f"✅ <b>Мост MT5 восстановлен</b> | 🏷 <b>[{html.escape(label)}]</b>\n"
                        f"Переход: <code>degraded → ok</code>\n"
                        f"🕒 Время: <code>{now.strftime('%Y-%m-%d %H:%M:%S UTC')}</code>",
                        parse_mode="HTML",
                    )

    def maybe_send_daily_report(self, now_utc: Optional[datetime] = None) -> bool:
        """
        Отправляет ежедневную сводку в Telegram раз в UTC-сутки в час DAILY_REPORT_UTC_HOUR (по умолчанию 21 UTC).
        Дата последней отправки сохраняется в SQLite (bot_state.last_daily_report_date_utc),
        чтобы рестарт контейнера не слал дубликат.
        """
        now = _normalize_utc(now_utc)
        if now.hour < self.daily_report_utc_hour:
            return False

        today_str = now.strftime("%Y-%m-%d")
        if self._last_daily_report_date_utc == today_str:
            return False

        # Проверяем сохранённую дату в БД (защита от дубля после рестарта)
        for acc in self._account_runtimes:
            db = acc.get("db")
            if db is not None and callable(getattr(db, "get_state", None)):
                try:
                    saved = db.get_state("last_daily_report_date_utc")
                    if saved == today_str:
                        self._last_daily_report_date_utc = today_str
                        return False
                except Exception:
                    pass

        send_fn = (
            (getattr(self._telegram, "send_tech_message", None) or getattr(self._telegram, "send_message", None))
            if self._telegram is not None
            else None
        )
        if not callable(send_fn):
            return False

        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        lines = [
            f"📅 <b>Ежедневная сводка Qweser Bot — {html.escape(today_str)} UTC</b>",
        ]

        total_incidents_all = 0
        for idx, acc in enumerate(self._account_runtimes):
            label = str(acc.get("label") or acc.get("name") or f"ACCOUNT {idx + 1}")
            db = acc.get("db")
            hb_status, mt5_conn = self._compute_account_hb_status(acc)
            metrics = self._collect_account_live_metrics(acc, mt5_conn, hb_status)

            closed_today: List[Dict[str, Any]] = []
            incidents_today = 0
            if db is not None:
                if callable(getattr(db, "get_closed_positions", None)):
                    try:
                        closed_today = db.get_closed_positions(limit=None, since_utc=day_start, until_utc=now)
                    except TypeError:
                        closed_today = [
                            p for p in (db.get_closed_positions(limit=200) or [])
                            if str(p.get("closed_at_utc") or "") >= day_start.isoformat()
                        ]
                    except Exception:
                        closed_today = []
                if callable(getattr(db, "get_events", None)):
                    try:
                        evs = db.get_events(limit=500, event_type="BRIDGE_DEGRADED", since_utc=day_start, until_utc=now)
                        incidents_today = len(evs)
                    except TypeError:
                        evs = db.get_events(limit=200, event_type="BRIDGE_DEGRADED")
                        incidents_today = sum(
                            1 for e in evs if str(e.get("timestamp_utc") or "") >= day_start.isoformat()
                        )
                    except Exception:
                        incidents_today = int(acc.get("bridge_outages_today") or 0)
            else:
                incidents_today = int(acc.get("bridge_outages_today") or 0)

            total_incidents_all += incidents_today
            day_usd = round(sum(float(p.get("pnl_usd") or 0.0) for p in closed_today), 2)
            day_r = round(sum(float(p.get("pnl_r") or 0.0) for p in closed_today), 2)
            wins = sum(1 for p in closed_today if float(p.get("pnl_r") or 0.0) > 0.0)
            losses = sum(1 for p in closed_today if float(p.get("pnl_r") or 0.0) < 0.0)

            bal = metrics.get("balance")
            eq = metrics.get("equity")
            fpnl = metrics.get("floating_pnl")
            open_pos = metrics.get("open_positions") or []

            bal_s = f"${bal:,.2f}" if bal is not None else "N/A"
            eq_s = f"${eq:,.2f}" if eq is not None else "N/A"
            fpnl_s = f"{fpnl:+.2f}$" if fpnl is not None else "—"
            icon = "🟢" if day_usd >= 0 else "🔴"

            block = [
                f"\n🏷 <b>[{html.escape(label)}]</b> ({html.escape(hb_status)})",
                f"  {icon} Итог дня: <b>{day_usd:+.2f}$</b> (<b>{day_r:+.2f}R</b>) | Сделок: <b>{len(closed_today)}</b> (W:{wins}/L:{losses})",
                f"  💰 Баланс: <code>{html.escape(bal_s)}</code> | Эквити: <code>{html.escape(eq_s)}</code> | Плавающий: <code>{html.escape(fpnl_s)}</code>",
                f"  🌙 На ночь открыто: <b>{len(open_pos)}</b> | ⚠️ Инцидентов моста: <b>{incidents_today}</b>",
            ]
            for op in open_pos[:5]:
                op_sym = html.escape(str(op.get("symbol") or "?"))
                op_dir = html.escape(str(op.get("direction") or ""))
                op_pnl = op.get("floating_pnl_usd")
                op_pnl_s = f" ({op_pnl:+.2f}$)" if op_pnl is not None else ""
                block.append(f"    • <b>{op_sym}</b> {op_dir} ({float(op.get('volume') or 0.0):.2f} lot){op_pnl_s}")
            lines.extend(block)

        lines.append(f"\n🛡 Всего инцидентов мостов за сутки: <b>{total_incidents_all}</b>")
        ok = bool(send_fn("\n".join(lines), parse_mode="HTML"))
        if ok:
            self._last_daily_report_date_utc = today_str
            for acc in self._account_runtimes:
                db = acc.get("db")
                if db is not None and callable(getattr(db, "set_state", None)):
                    try:
                        db.set_state("last_daily_report_date_utc", today_str, now_utc=now)
                    except Exception:
                        pass
        return ok

    def _send_healthchecks_ping_request(self, url: str) -> bool:
        try:
            resp = requests.get(url, timeout=5.0)
            if not getattr(resp, "ok", True):
                logger.warning(
                    "[Healthchecks] Dead Man's Switch ping returned HTTP %s",
                    getattr(resp, "status_code", "?"),
                )
                return False
            return True
        except Exception as exc:
            logger.warning("[Healthchecks] Dead Man's Switch ping failed: %s", exc)
            return False

    def maybe_ping_healthchecks(
        self,
        now_monotonic: Optional[float] = None,
        now_utc: Optional[datetime] = None,
        blocking: bool = False,
    ) -> bool:
        """
        Внешний Dead Man's Switch (HEALTHCHECKS_PING_URL):
        раз в 5 минут (300с), если check_trader_heartbeat() == True, выполняет неблокирующий HTTP GET (timeout=5s).
        Сетевые ошибки/таймауты только логируются в WARNING и никогда не роняют тик.
        """
        url = (self.healthchecks_ping_url or "").strip()
        if not url:
            return False

        now_m = time.monotonic() if now_monotonic is None else float(now_monotonic)
        with self._healthchecks_lock:
            if (
                self._last_healthchecks_ping_at is not None
                and (now_m - self._last_healthchecks_ping_at) < self.healthchecks_ping_interval_sec
            ):
                return False

            if not check_trader_heartbeat(self.heartbeat_path, now_utc=now_utc):
                return False

            self._last_healthchecks_ping_at = now_m

        if blocking:
            return self._send_healthchecks_ping_request(url)

        t = threading.Thread(
            target=self._send_healthchecks_ping_request,
            args=(url,),
            name="HealthchecksPing",
            daemon=True,
        )
        t.start()
        return True

    def _write_heartbeat(self) -> None:
        """Атомарно записывает JSON heartbeat (temp-файл + os.replace) со статусом каждого профиля."""
        target = get_heartbeat_path(self.heartbeat_path)
        now_iso = datetime.now(timezone.utc).isoformat()
        accounts_payload: Dict[str, Dict[str, Any]] = {}

        for idx, acc in enumerate(self._account_runtimes):
            name = str(acc.get("name") or f"account_{idx + 1}")
            hb_status, mt5_conn = self._compute_account_hb_status(acc)
            with self._tick_state_lock:
                last_tick_utc_val = acc.get("last_tick_utc")
                last_error_val = acc.get("last_error")

            accounts_payload[name] = {
                "label": str(acc.get("label") or name),
                "last_tick_utc": last_tick_utc_val,
                "status": hb_status,
                "mt5_connected": bool(mt5_conn),
                "last_error": last_error_val,
            }

        payload = {
            "updated_at_utc": now_iso,
            "pid": os.getpid(),
            "broker_type": self.broker_type,
            "accounts": accounts_payload,
        }

        parent = os.path.dirname(os.path.abspath(target))
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = f"{target}.tmp.{os.getpid()}.{threading.get_ident()}"
        try:
            with open(tmp_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
                fh.flush()
            os.replace(tmp_path, target)
        except Exception as exc:
            logger.warning("Could not write trader heartbeat to %s: %s", target, exc)
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass

    def _execute_single_account_tick(
        self,
        acc: Dict[str, Any],
        multi: bool,
        tick_lock: Optional[threading.Lock] = None,
    ) -> Tuple[bool, List[Dict[str, Any]]]:
        lbl = acc.get("label") if multi else None
        events_out: List[Dict[str, Any]] = []
        try:
            tm = acc.get("trade_manager")
            if tm is None:
                with self._tick_state_lock:
                    acc["tick_status"] = "degraded"
                return (False, events_out)
            raw_events = tm.tick()
            tick_iso = datetime.now(timezone.utc).isoformat()
            mt5_ok = self._is_account_mt5_connected(acc)
            with self._tick_state_lock:
                acc["last_tick_utc"] = tick_iso
                acc["last_error"] = None
                acc["tick_status"] = "ok" if mt5_ok else "degraded"
                if mt5_ok:
                    acc["telemetry_updated_at_utc"] = tick_iso
                    acc["telemetry_fail_count"] = 0
                    acc["telemetry_backoff_until_monotonic"] = 0.0
            self._emit_events(raw_events, account_label=lbl, acc=acc)
            if isinstance(raw_events, list):
                events_out.extend(raw_events)
            elif isinstance(raw_events, dict) and isinstance(raw_events.get("events"), list):
                events_out.extend(raw_events["events"])
            return (True, events_out)
        except Exception as exc:
            tag = f"Tick [{lbl}]" if lbl else "TradeManager Tick (MT5/Broker)"
            self._last_error = f"[{tag}] {exc}"
            with self._tick_state_lock:
                acc["last_error"] = str(exc)
                acc["tick_status"] = "error"
            logger.error("Error during Contour 2 %s: %s", tag, exc, exc_info=True)
            if self._telegram is not None:
                self._telegram.send_error_alert(component=tag, error=exc, cooldown_sec=300.0)
            if not multi:
                raise
            return (False, events_out)
        finally:
            if tick_lock is not None:
                tick_lock.release()

    def run_tick(self) -> List[Dict[str, Any]]:
        """Run a single Contour 2 execution tick across all configured accounts."""
        self._ensure_components()
        all_events: List[Dict[str, Any]] = []
        acc_events_by_name: Dict[str, List[Dict[str, Any]]] = {}
        multi = len(self._account_runtimes) > 1
        any_ok = False

        try:
            if not multi:
                for idx, acc in enumerate(self._account_runtimes):
                    name = str(acc.get("name") or f"account_{idx + 1}")
                    ok, evs = self._execute_single_account_tick(acc, multi=False, tick_lock=None)
                    if ok:
                        any_ok = True
                    acc_events_by_name[name] = evs
                    all_events.extend(evs)
            else:
                executor = self._get_tick_executor(len(self._account_runtimes))
                submitted: List[Tuple[Dict[str, Any], concurrent.futures.Future]] = []
                for acc in self._account_runtimes:
                    lbl = acc.get("label") or acc.get("name") or "account"
                    if acc.get("trade_manager") is None:
                        with self._tick_state_lock:
                            acc["tick_status"] = "degraded"
                        continue
                    acc_lock = self._get_account_tick_lock(acc)
                    if not acc_lock.acquire(blocking=False):
                        with self._tick_state_lock:
                            acc["tick_status"] = "degraded"
                        logger.warning(
                            "Skipping overlapping tick for [%s]: previous tick is still running.",
                            lbl,
                        )
                        continue
                    try:
                        fut = executor.submit(self._execute_single_account_tick, acc, True, acc_lock)
                        submitted.append((acc, fut))
                    except Exception:
                        acc_lock.release()
                        raise

                if submitted:
                    timeout_sec = max(0.05, float(getattr(self, "tick_wait_timeout_sec", 20.0)))
                    concurrent.futures.wait(
                        [f for _, f in submitted],
                        timeout=timeout_sec,
                        return_when=concurrent.futures.ALL_COMPLETED,
                    )
                    for idx, (acc, fut) in enumerate(submitted):
                        name = str(acc.get("name") or f"account_{idx + 1}")
                        lbl = acc.get("label") or name
                        if fut.done():
                            try:
                                ok, evs = fut.result()
                                if ok:
                                    any_ok = True
                                acc_events_by_name[name] = evs
                                all_events.extend(evs)
                            except Exception as exc:
                                tag = f"Tick [{lbl}]"
                                self._last_error = f"[{tag}] {exc}"
                                with self._tick_state_lock:
                                    acc["last_error"] = str(exc)
                                    acc["tick_status"] = "error"
                                logger.error("Unexpected error collecting %s: %s", tag, exc, exc_info=True)
                        else:
                            with self._tick_state_lock:
                                acc["tick_status"] = "degraded"
                                acc["last_error"] = f"tick timeout (>{timeout_sec:.1f}s)"
                            logger.warning(
                                "Tick [%s] still running after %.2fs; continuing without blocking other accounts.",
                                lbl,
                                timeout_sec,
                            )

            if any_ok:
                self._last_tick_ok_utc = datetime.now(timezone.utc)
            return all_events
        finally:
            tick_now = datetime.now(timezone.utc)
            try:
                self._write_heartbeat()
            except Exception as exc:
                logger.debug("Heartbeat update skipped due to error: %s", exc)
            live_payload = None
            try:
                live_payload = self._write_live_state(now_utc=tick_now)
            except Exception as exc:
                logger.debug("Live state update skipped due to error: %s", exc)
            try:
                self._maybe_record_equity_snapshots(
                    acc_events_by_name=acc_events_by_name,
                    now_utc=tick_now,
                    live_payload=live_payload,
                )
            except Exception as exc:
                logger.debug("Equity snapshot recording skipped due to error: %s", exc)
            try:
                self._check_bridge_status_transitions(now_utc=tick_now)
            except Exception as exc:
                logger.debug("Bridge status transition check skipped due to error: %s", exc)
            try:
                self.maybe_ping_healthchecks(now_utc=tick_now, blocking=False)
            except Exception as exc:
                logger.debug("Healthchecks ping skipped due to error: %s", exc)

    def _dispatch_signals_to_runtimes(
        self,
        runtimes: Sequence[Dict[str, Any]],
        signals: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]], Dict[str, int]]:
        """Параллельно (или последовательно для 1 профиля) передаёт сигналы в TradeManager профилей группы."""
        all_trade_events: List[Dict[str, Any]] = []
        acc_events_by_name: Dict[str, List[Dict[str, Any]]] = {}
        orders_opened_by_acc: Dict[str, int] = {}
        open_event_types = {"ORDER_PLACED", "ORDER_FILLED"}
        is_global_multi = len(self._account_runtimes) > 1

        def _dispatch_to_account(acc: Dict[str, Any], name: str, lbl: Optional[str]) -> Tuple[List[Dict[str, Any]], int]:
            tm = acc.get("trade_manager")
            if tm is None:
                logger.warning(
                    "Skipping AI signal dispatch for [%s]: profile is currently %s (%s).",
                    lbl or acc.get("name"),
                    acc.get("status", "degraded"),
                    acc.get("last_error") or "unavailable",
                )
                return ([], 0)
            try:
                ev = tm.process_ai_signals(signals)
                self._emit_events(ev, account_label=lbl, acc=acc)
                ev_list: List[Dict[str, Any]] = []
                if isinstance(ev, list):
                    ev_list = ev
                elif isinstance(ev, dict) and isinstance(ev.get("events"), list):
                    ev_list = ev["events"]
                opened_cnt = sum(
                    1
                    for e in ev_list
                    if isinstance(e, dict) and str(e.get("type", "")).upper() in open_event_types
                )
                return (ev_list, opened_cnt)
            except Exception as exc:
                tag = f"AI-Dispatch [{lbl}]" if lbl else "AI-Dispatch"
                self._last_error = f"[{tag}] {exc}"
                logger.error("Error dispatching signals to %s: %s", tag, exc, exc_info=True)
                if self._telegram is not None:
                    self._telegram.send_error_alert(component=tag, error=exc, cooldown_sec=120.0)
                if not is_global_multi:
                    raise
                return ([], 0)

        if len(runtimes) <= 1:
            for idx, acc in enumerate(runtimes):
                name = str(acc.get("name") or f"account_{idx + 1}")
                lbl = (acc.get("label") or name) if is_global_multi else None
                ev_list, opened_cnt = _dispatch_to_account(acc, name, lbl)
                acc_events_by_name[name] = ev_list
                orders_opened_by_acc[name] = opened_cnt
                all_trade_events.extend(ev_list)
            return all_trade_events, acc_events_by_name, orders_opened_by_acc

        executor = self._get_scan_dispatch_executor(len(self._account_runtimes))
        submitted_dispatch: List[Tuple[str, Dict[str, Any], concurrent.futures.Future]] = []
        for idx, acc in enumerate(runtimes):
            name = str(acc.get("name") or f"account_{idx + 1}")
            lbl = acc.get("label") or name
            if acc.get("trade_manager") is None:
                logger.warning(
                    "Skipping AI signal dispatch for [%s]: profile is currently %s (%s).",
                    lbl,
                    acc.get("status", "degraded"),
                    acc.get("last_error") or "unavailable",
                )
                acc_events_by_name[name] = []
                orders_opened_by_acc[name] = 0
                continue
            fut = executor.submit(_dispatch_to_account, acc, name, lbl)
            submitted_dispatch.append((name, acc, fut))

        if submitted_dispatch:
            dispatch_timeout = max(1.0, float(getattr(self, "scan_dispatch_timeout_sec", 60.0)))
            concurrent.futures.wait(
                [f for _, _, f in submitted_dispatch],
                timeout=dispatch_timeout,
                return_when=concurrent.futures.ALL_COMPLETED,
            )
            for name, acc, fut in submitted_dispatch:
                lbl = acc.get("label") or name
                if fut.done():
                    try:
                        ev_list, opened_cnt = fut.result()
                        acc_events_by_name[name] = ev_list
                        orders_opened_by_acc[name] = opened_cnt
                        all_trade_events.extend(ev_list)
                    except Exception as exc:
                        tag = f"AI-Dispatch [{lbl}]"
                        self._last_error = f"[{tag}] {exc}"
                        acc_events_by_name[name] = []
                        orders_opened_by_acc[name] = 0
                        logger.error("Unexpected error collecting %s: %s", tag, exc, exc_info=True)
                else:
                    tag = f"AI-Dispatch [{lbl}]"
                    timeout_err = TimeoutError(f"AI-Dispatch timeout (>{dispatch_timeout:.1f}s)")
                    self._last_error = f"[{tag}] {timeout_err}"
                    acc_events_by_name[name] = []
                    orders_opened_by_acc[name] = 0
                    logger.warning(
                        "%s still running after %.1fs; continuing without blocking other accounts.",
                        tag,
                        dispatch_timeout,
                    )
                    if self._telegram is not None:
                        self._telegram.send_error_alert(component=tag, error=timeout_err, cooldown_sec=120.0)

        return all_trade_events, acc_events_by_name, orders_opened_by_acc

    def run_scan(self, force_scan: bool = False, slot_key: Optional[str] = None) -> Dict[str, Any]:
        """
        Выполняет Contour 1 AI-скан с группировкой по уникальному брокерскому фиду (`GROUP_SCANS_BY_BROKER`):
        - Фаза A: параллельная предзагрузка 1h + 15m OHLCV по каждой ожидающей группе (failover строго внутри группы).
        - Фаза B: последовательная отправка POST на Modal GPU (переиспользование прогретого контейнера).
        - Фаза C: диспетчеризация сигналов, запись scan_runs и фиксация last_scan_slot независимо по каждой группе.
        При частичном сбое успешные группы фиксируют slot_key, а упавшие допрогоняются на ретрае без дублей.
        """
        self._ensure_components()
        t_total_start = time.monotonic()
        scan_source = self._get_scan_source()
        self._last_modal_symbols_loaded = 0

        pending_runtimes = self._get_pending_runtimes_for_slot(slot_key)
        if not pending_runtimes:
            if slot_key:
                self.scheduler.mark_scanned(slot_key)
                logger.info("[Scan] Все профили уже завершили слот %s UTC — пропуск.", slot_key)
            return {
                "scan": {"signals": [], "status": "already_completed"},
                "events": [],
                "groups": {},
                "slot_key": slot_key,
                "completed_groups": [],
                "failed_groups": {},
                "partial_failure": False,
            }

        paused_runtimes = [acc for acc in pending_runtimes if self._is_runtime_paused(acc)]
        active_runtimes = [acc for acc in pending_runtimes if not self._is_runtime_paused(acc)]

        if not active_runtimes:
            paused_names = tuple(
                str(a.get("name") or f"account_{idx + 1}")
                for idx, a in enumerate(paused_runtimes)
            )
            log_key = ("all", slot_key, paused_names)
            if log_key not in self._paused_scan_slots_logged:
                if len(self._paused_scan_slots_logged) > 64:
                    self._paused_scan_slots_logged.clear()
                self._paused_scan_slots_logged.add(log_key)
                logger.info(
                    "[Scan] Slot %s skipped: all active profiles are paused (%s) — 0 OHLCV, 0 Modal calls",
                    slot_key or "manual",
                    ", ".join(paused_names),
                )
            return {
                "scan": {"signals": [], "status": "skipped_paused"},
                "events": [],
                "groups": {},
                "slot_key": slot_key,
                "completed_groups": [],
                "failed_groups": {},
                "paused_profiles": list(paused_names),
                "skipped_paused": True,
                "partial_failure": False,
            }

        # Сброс антиспам-кэша для данного слота, если хотя бы один профиль активен (например, после /resume)
        self._paused_scan_slots_logged = {
            k for k in self._paused_scan_slots_logged
            if not (len(k) >= 2 and k[0] == "all" and k[1] == slot_key)
        }
        if paused_runtimes:
            paused_names = tuple(
                str(a.get("name") or f"account_{idx + 1}")
                for idx, a in enumerate(paused_runtimes)
            )
            partial_log_key = ("partial", slot_key, paused_names)
            if partial_log_key not in self._paused_scan_slots_logged:
                if len(self._paused_scan_slots_logged) > 64:
                    self._paused_scan_slots_logged.clear()
                self._paused_scan_slots_logged.add(partial_log_key)
                logger.info(
                    "[Scan] Slot %s: skipping paused profile(s) (%s); scanning active profile(s) (%s)",
                    slot_key or "manual",
                    ", ".join(paused_names),
                    ", ".join(str(a.get("name") or "") for a in active_runtimes),
                )

        feed_groups = self._build_feed_groups(active_runtimes)
        logger.info(
            "[Scan] Старт AI-скана (slot=%s, grouped=%s, groups=%d: %s)",
            slot_key or "manual",
            self._is_group_scans_by_broker_enabled(),
            len(feed_groups),
            ", ".join(
                f"{g}=[{','.join(str(a.get('name') or '') for a in rts)}]"
                for g, rts in feed_groups.items()
            ),
        )

        has_custom_fetch = "fetch_ai_signals" in self.__dict__
        use_modal_grouped = bool(self.modal_endpoint_url) and not has_custom_fetch

        prefetched: Dict[str, Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Dict[str, float], str, int, float]] = {}
        modal_results: Dict[str, Tuple[Dict[str, Any], float, int, int, str, int]] = {}
        group_errors: Dict[str, Exception] = {}

        if use_modal_grouped:
            # --- Фаза A: Параллельная предзагрузка OHLCV + живые спреды по группам ---
            def _fetch_one_group(
                g_key: str,
                g_rts: List[Dict[str, Any]],
            ) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Dict[str, float], str, int, float]:
                t_a = time.monotonic()
                p1h, p15m, sp_map, src_lbl, target_cnt = self._prefetch_group_ohlcv(
                    group_key=g_key,
                    group_runtimes=g_rts,
                    force_scan=force_scan,
                )
                return p1h, p15m, sp_map, src_lbl, target_cnt, (time.monotonic() - t_a)

            if len(feed_groups) == 1:
                only_key, only_rts = next(iter(feed_groups.items()))
                try:
                    prefetched[only_key] = _fetch_one_group(only_key, only_rts)
                except Exception as exc:
                    group_errors[only_key] = exc
                    logger.error("[Scan][group=%s] Ошибка сбора OHLCV: %s", only_key, exc, exc_info=True)
                    self._record_scan_run_for_runtimes(
                        only_rts,
                        source=scan_source,
                        status="error",
                        duration_sec=time.monotonic() - t_total_start,
                        symbols_loaded=0,
                        error_message=str(exc),
                        details={
                            "force_scan": bool(force_scan),
                            "feed_group": only_key,
                            "stage": "ohlcv",
                            "slot": slot_key,
                        },
                        update_summary=False,
                    )
            else:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=len(feed_groups),
                    thread_name_prefix="OHLCVPrefetch",
                ) as prefetch_exec:
                    fut_map = {
                        g_key: prefetch_exec.submit(_fetch_one_group, g_key, g_rts)
                        for g_key, g_rts in feed_groups.items()
                    }
                    for g_key, fut in fut_map.items():
                        g_rts = feed_groups[g_key]
                        try:
                            prefetched[g_key] = fut.result()
                        except Exception as exc:
                            group_errors[g_key] = exc
                            logger.error("[Scan][group=%s] Ошибка сбора OHLCV: %s", g_key, exc, exc_info=True)
                            self._record_scan_run_for_runtimes(
                                g_rts,
                                source=scan_source,
                                status="error",
                                duration_sec=time.monotonic() - t_total_start,
                                symbols_loaded=0,
                                error_message=str(exc),
                                details={
                                    "force_scan": bool(force_scan),
                                    "feed_group": g_key,
                                    "stage": "ohlcv",
                                    "slot": slot_key,
                                },
                                update_summary=False,
                            )

            # --- Фаза B: Последовательный вызов Modal GPU (переиспользование прогретого контейнера) ---
            for g_key, (pairs_1h, pairs_15m, spread_pips_map, data_source, target_cnt, ohlcv_sec) in prefetched.items():
                g_rts = feed_groups[g_key]
                t_b = time.monotonic()
                try:
                    scan_res, modal_elapsed = self._post_modal_ohlcv(
                        pairs_1h=pairs_1h,
                        pairs_15m=pairs_15m,
                        force_scan=force_scan,
                        group_key=g_key,
                        spread_pips_map=spread_pips_map,
                    )
                    modal_results[g_key] = (
                        scan_res,
                        modal_elapsed,
                        len(pairs_1h),
                        target_cnt,
                        data_source,
                        len(spread_pips_map),
                    )
                except Exception as exc:
                    group_errors[g_key] = exc
                    logger.error("[Scan][group=%s] Ошибка вызова Modal: %s", g_key, exc, exc_info=True)
                    self._record_scan_run_for_runtimes(
                        g_rts,
                        source=scan_source,
                        status="error",
                        duration_sec=ohlcv_sec + (time.monotonic() - t_b),
                        symbols_loaded=len(pairs_1h),
                        error_message=str(exc),
                        details={
                            "force_scan": bool(force_scan),
                            "feed_group": g_key,
                            "data_source": data_source,
                            "live_spreads_count": len(spread_pips_map),
                            "stage": "modal",
                            "slot": slot_key,
                        },
                        update_summary=False,
                    )
        else:
            # Non-Modal (local bot / legacy API) или кастомный/подменённый fetch_ai_signals
            for g_key, g_rts in feed_groups.items():
                t_g = time.monotonic()
                try:
                    scan_res = self.fetch_ai_signals(force_scan=force_scan)
                    elapsed_g = time.monotonic() - t_g
                    loaded_cnt = int(
                        (scan_res.get("scanned_pairs_count") if isinstance(scan_res, dict) else 0)
                        or self._last_modal_symbols_loaded
                        or 0
                    )
                    target_cnt = loaded_cnt or self.num_pairs
                    modal_results[g_key] = (scan_res, elapsed_g, loaded_cnt, target_cnt, scan_source, 0)
                except Exception as exc:
                    group_errors[g_key] = exc
                    logger.error("[Scan][group=%s] Ошибка получения AI-сигналов: %s", g_key, exc, exc_info=True)
                    self._record_scan_run_for_runtimes(
                        g_rts,
                        source=scan_source,
                        status="error",
                        duration_sec=time.monotonic() - t_g,
                        symbols_loaded=self._last_modal_symbols_loaded,
                        error_message=str(exc),
                        details={
                            "force_scan": bool(force_scan),
                            "feed_group": g_key,
                            "stage": "fetch",
                            "slot": slot_key,
                        },
                        update_summary=False,
                    )

        # --- Фаза C: Диспетчеризация, запись scan_runs и фиксация слота независимо по каждой успешной группе ---
        all_trade_events: List[Dict[str, Any]] = []
        all_acc_events_by_name: Dict[str, List[Dict[str, Any]]] = {}
        group_summaries: Dict[str, Dict[str, Any]] = {}
        completed_groups: List[str] = []

        agg_symbols_loaded = 0
        agg_candidates_total = 0
        agg_candidates_passed = 0
        agg_orders_opened = 0
        any_skipped = False
        first_scan_result: Optional[Dict[str, Any]] = None

        for g_key, (scan_result, modal_elapsed, loaded_1h, target_cnt, data_source, live_spreads_count) in modal_results.items():
            g_rts = feed_groups[g_key]
            if first_scan_result is None and isinstance(scan_result, dict):
                first_scan_result = scan_result

            signals = scan_result.get("signals", []) if isinstance(scan_result, dict) else []
            raw_top_cands = scan_result.get("candidates_summary") if isinstance(scan_result, dict) else None
            top_candidates_summary: List[Dict[str, Any]] = (
                [c for c in raw_top_cands if isinstance(c, dict)][:6]
                if isinstance(raw_top_cands, list)
                else []
            )
            raw_screener_stats = scan_result.get("screener_stats") if isinstance(scan_result, dict) else None
            screener_info: Optional[Dict[str, Any]] = (
                dict(raw_screener_stats) if isinstance(raw_screener_stats, dict) else None
            )
            is_skipped = bool(
                isinstance(scan_result, dict)
                and (
                    str(scan_result.get("status", "")).strip().lower() == "skipped"
                    or bool(scan_result.get("skipped", False))
                )
            )
            if is_skipped:
                any_skipped = True

            g_events, g_acc_events, g_orders_by_acc = self._dispatch_signals_to_runtimes(g_rts, signals)
            all_trade_events.extend(g_events)
            all_acc_events_by_name.update(g_acc_events)

            symbols_loaded = int(
                (scan_result.get("scanned_pairs_count") if isinstance(scan_result, dict) else 0)
                or loaded_1h
                or len(signals)
            )
            candidates_total = int(
                (scan_result.get("candidates_total") if isinstance(scan_result, dict) else None)
                if isinstance(scan_result, dict) and scan_result.get("candidates_total") is not None
                else len(signals)
            )
            actionable_cnt = int(scan_result.get("actionable_signals_count", 0) or 0) if isinstance(scan_result, dict) else 0
            waiting_cnt = int(scan_result.get("waiting_signals_count", 0) or 0) if isinstance(scan_result, dict) else 0
            candidates_passed = actionable_cnt + waiting_cnt
            if candidates_passed == 0 and signals:
                candidates_passed = sum(
                    1
                    for s in signals
                    if isinstance(s, dict) and str(s.get("action", "")).upper() in ("LONG", "SHORT", "WAIT_PULLBACK")
                )
            group_orders_opened = sum(g_orders_by_acc.values())
            skip_reason = (
                str(scan_result.get("reason") or scan_result.get("message") or "SKIPPED")
                if is_skipped and isinstance(scan_result, dict)
                else None
            )

            self._record_scan_run_for_runtimes(
                g_rts,
                source=scan_source,
                status="skipped" if is_skipped else "ok",
                duration_sec=modal_elapsed,
                symbols_loaded=symbols_loaded,
                candidates_total=candidates_total,
                candidates_passed=candidates_passed,
                orders_opened_by_acc=g_orders_by_acc,
                total_orders_opened=group_orders_opened,
                error_message=skip_reason,
                details={
                    "force_scan": bool(force_scan),
                    "feed_group": g_key,
                    "data_source": data_source,
                    "live_spreads_count": int(live_spreads_count),
                    "gpu": scan_result.get("gpu") if isinstance(scan_result, dict) else None,
                    "actionable": actionable_cnt,
                    "waiting": waiting_cnt,
                    "orders_opened_by_account": g_orders_by_acc,
                    "modal_elapsed_sec": round(modal_elapsed, 3),
                    "target_symbols": target_cnt,
                    "slot": slot_key,
                    "screener": screener_info,
                    "top_candidates": top_candidates_summary,
                },
                update_summary=False,
            )

            if slot_key:
                self._persist_scan_slot_for_runtimes(slot_key, g_rts)

            completed_groups.append(g_key)
            agg_symbols_loaded += symbols_loaded
            agg_candidates_total += candidates_total
            agg_candidates_passed += candidates_passed
            agg_orders_opened += group_orders_opened

            profile_names = ",".join(str(a.get("name") or "") for a in g_rts)
            logger.info(
                "[Scan][group=%s] profiles=%s symbols=%d/%d live_spreads=%d modal=%.1fs signals=%d(act=%d,wait=%d) opened=%d source=%s",
                g_key,
                profile_names,
                symbols_loaded,
                max(target_cnt, symbols_loaded),
                int(live_spreads_count),
                modal_elapsed,
                len(signals),
                actionable_cnt,
                waiting_cnt,
                group_orders_opened,
                data_source,
            )
            if top_candidates_summary or screener_info is not None:
                logger.info(
                    "[Scan][group=%s] top_summary: %s",
                    g_key,
                    _format_top_candidates_summary(top_candidates_summary, screener_info=screener_info),
                )

            group_summaries[g_key] = {
                "profiles": [str(a.get("name") or "") for a in g_rts],
                "data_source": data_source,
                "symbols_loaded": symbols_loaded,
                "target_symbols": max(target_cnt, symbols_loaded),
                "modal_elapsed_sec": round(modal_elapsed, 3),
                "signals_count": len(signals),
                "actionable": actionable_cnt,
                "waiting": waiting_cnt,
                "orders_opened": group_orders_opened,
                "scan": scan_result,
                "events": g_events,
            }

            # Отправляем краткую сводку скана только пользователям с can_view_tech=True
            if self._telegram is not None and isinstance(scan_result, dict):
                tech_send = getattr(self._telegram, "send_tech_message", None) or getattr(self._telegram, "send_message", None)
                if callable(tech_send):
                    elapsed_val = scan_result.get("elapsed_seconds", f"{modal_elapsed:.1f}")
                    gpu_tag = scan_result.get("gpu")
                    tg_msg = scan_result.get("telegram_message")
                    grp_hdr = f" [<code>{html.escape(g_key)}</code>]" if len(feed_groups) > 1 else ""
                    if tg_msg and (actionable_cnt > 0 or waiting_cnt > 0):
                        prefix = f"📡 <b>Группа {html.escape(g_key)}</b> ({html.escape(profile_names)})\n" if len(feed_groups) > 1 else ""
                        tech_send(f"{prefix}{tg_msg}", parse_mode="HTML")
                    else:
                        gpu_part = f" | GPU: <code>{html.escape(str(gpu_tag))}</code>" if gpu_tag else ""
                        acc_part = f" | Профили: <b>{html.escape(profile_names)}</b>" if len(self._account_runtimes) > 1 else ""
                        tech_send(
                            f"📡 <b>AI-скан завершён</b>{grp_hdr} ({html.escape(str(elapsed_val))}с{gpu_part}{acc_part})\n"
                            f"Проверено пар: <b>{symbols_loaded}</b> | Входы: <b>{actionable_cnt}</b> | Лимитки: <b>{waiting_cnt}</b>",
                            parse_mode="HTML",
                        )

        total_dur = time.monotonic() - t_total_start
        now_done = datetime.now(timezone.utc)
        failed_groups_str = {g: str(exc) for g, exc in group_errors.items()}

        if completed_groups:
            self._last_scan_ok_utc = now_done

        if not completed_groups and group_errors:
            first_err_grp, first_exc = next(iter(group_errors.items()))
            self._last_scan_summary = {
                "timestamp_utc": now_done.isoformat(),
                "source": str(scan_source).strip().lower(),
                "status": "error",
                "duration_sec": round(total_dur, 3),
                "symbols_loaded": int(self._last_modal_symbols_loaded),
                "candidates_total": 0,
                "candidates_passed": 0,
                "orders_opened": 0,
                "error_message": str(first_exc),
                "failed_groups": failed_groups_str,
            }
            try:
                self._write_live_state(now_utc=now_done)
            except Exception:
                pass
            raise first_exc

        overall_status = (
            "partial_error"
            if group_errors
            else ("skipped" if any_skipped and len(completed_groups) == 1 else "ok")
        )
        self._last_scan_summary = {
            "timestamp_utc": now_done.isoformat(),
            "source": str(scan_source).strip().lower(),
            "status": overall_status,
            "duration_sec": round(total_dur, 3),
            "symbols_loaded": int(agg_symbols_loaded),
            "candidates_total": int(agg_candidates_total),
            "candidates_passed": int(agg_candidates_passed),
            "orders_opened": int(agg_orders_opened),
            "error_message": (
                "; ".join(f"{g}: {m}" for g, m in failed_groups_str.items()) if failed_groups_str else None
            ),
        }

        if group_errors:
            self._last_scan_fail_at = time.monotonic()
            self._last_error = f"[AI-Scan partial] {self._last_scan_summary['error_message']}"
            if self._telegram is not None:
                for g_key, exc in group_errors.items():
                    self._telegram.send_error_alert(
                        component=f"AI-Scan [{g_key}]",
                        error=exc,
                        cooldown_sec=120.0,
                    )
        elif slot_key and self._all_runtimes_completed_slot(slot_key):
            self.scheduler.mark_scanned(slot_key)

        try:
            live_payload = self._write_live_state(now_utc=now_done)
            self._maybe_record_equity_snapshots(
                acc_events_by_name=all_acc_events_by_name,
                now_utc=now_done,
                live_payload=live_payload,
            )
        except Exception:
            pass

        return {
            "scan": first_scan_result if first_scan_result is not None else {"signals": []},
            "events": all_trade_events,
            "groups": group_summaries,
            "slot_key": slot_key,
            "completed_groups": completed_groups,
            "failed_groups": failed_groups_str,
            "partial_failure": bool(group_errors),
        }

    def _persist_scan_slot_for_runtimes(self, slot: str, runtimes: Sequence[Dict[str, Any]]) -> None:
        seen_dbs: set = set()
        for acc in runtimes:
            acc["_last_scan_slot"] = slot
            db = acc.get("db")
            if db is None or id(db) in seen_dbs or not hasattr(db, "set_state"):
                continue
            seen_dbs.add(id(db))
            try:
                db.set_state("last_scan_slot", slot)
            except Exception as exc:
                logger.debug("Could not persist last_scan_slot to DB [%s]: %s", acc.get("name"), exc)

    def _persist_scan_slot(self, slot: str) -> None:
        self.scheduler.mark_scanned(slot)
        self._persist_scan_slot_for_runtimes(slot, self._account_runtimes)
        if not self._account_runtimes and self._db is not None and hasattr(self._db, "set_state"):
            try:
                self._db.set_state("last_scan_slot", slot)
            except Exception as exc:
                logger.debug("Could not persist last_scan_slot to DB: %s", exc)

    def stop(self) -> None:
        self._stop_event.set()

    def close(self) -> None:
        """Безопасно освобождает все ресурсы (Telegram, исполнители тиков, все MT5-брокеры, все SQLite БД, HTTP)."""
        with self._tick_state_lock:
            tick_exec = self._tick_executor
            self._tick_executor = None
            telemetry_exec = self._telemetry_executor
            self._telemetry_executor = None
            scan_dispatch_exec = self._scan_dispatch_executor
            self._scan_dispatch_executor = None
        for exec_name, exec_obj in (
            ("tick", tick_exec),
            ("telemetry", telemetry_exec),
            ("scan_dispatch", scan_dispatch_exec),
        ):
            if exec_obj is not None:
                try:
                    exec_obj.shutdown(wait=False, cancel_futures=True)
                except Exception as exc:
                    logger.debug("Error shutting down %s executor: %s", exec_name, exc)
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
            res = self.run_scan(force_scan=False, slot_key=slot)
            if isinstance(res, dict) and res.get("skipped_paused"):
                pass
            elif isinstance(res, dict) and res.get("partial_failure"):
                self._last_scan_fail_at = time.monotonic()
                logger.warning(
                    "Scheduled AI scan for slot %s UTC partially failed (completed=%s, failed=%s); "
                    "will retry failed group(s) after cooldown.",
                    slot,
                    res.get("completed_groups"),
                    list((res.get("failed_groups") or {}).keys()),
                )
            else:
                if self._all_runtimes_completed_slot(slot):
                    self.scheduler.mark_scanned(slot)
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
                    raw_mode = f"Local Qweser ({self.broker_type})"
                mode_label = html.escape(raw_mode)
                startup_send = getattr(self._telegram, "send_tech_message", None) or self._telegram.send_message
                startup_send(
                    f"🚀 <b>Qweser Autonomous Trader запущен</b>\n"
                    f"⚙️ Режим AI: <code>{mode_label}</code>\n"
                    f"🏦 Брокер: <code>{html.escape(self.broker_type.upper())}</code>\n"
                    f"⏱ Тик сопровождения: <b>{self.tick_interval_sec}s</b>\n"
                    f"🕒 Следующий AI-скан: <code>{next_dt.strftime('%Y-%m-%d %H:%M:%S UTC')} "
                    f"({next_msk.strftime('%H:%M:%S МСК')})</code>",
                    parse_mode="HTML",
                )

            if self.modal_endpoint_url:
                from urllib.parse import urlparse
                modal_host = urlparse(self.modal_endpoint_url).hostname or "configured"
                ai_backend = f"Modal L4 ({modal_host})"
            elif self.kronos_api_url:
                ai_backend = self.kronos_api_url
            else:
                ai_backend = "LOCAL"

            logger.info(
                "AutonomousRunner daemon started (tick=%ds, scan_hours=%s, broker=%s, api_url=%s)",
                self.tick_interval_sec,
                self.scheduler.scan_hours,
                self.broker_type,
                ai_backend,
            )
            startup_groups = self._build_feed_groups(self._account_runtimes)
            logger.info(
                "Feed groups configured (GROUP_SCANS_BY_BROKER=%s, groups=%d): %s",
                self._is_group_scans_by_broker_enabled(),
                len(startup_groups),
                ", ".join(
                    f"{g}=[{','.join(str(a.get('name') or '') for a in rts)}]"
                    for g, rts in startup_groups.items()
                ),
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
                        pending_for_slot = self._get_pending_runtimes_for_slot(slot)
                        if pending_for_slot and all(self._is_runtime_paused(acc) for acc in pending_for_slot):
                            self.run_scan(force_scan=False, slot_key=slot)
                        elif self._scan_lock.acquire(blocking=False):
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
                    elif (
                        not trigger
                        and now_scan_utc.hour in self.scheduler.scan_hours
                        and now_scan_utc.minute < AI_SCAN_WINDOW_MINUTES
                        and (now_scan_utc.minute >= 1 or now_scan_utc.second >= AI_SCAN_SECOND_UTC)
                        and self.scheduler.last_scan_slot != slot
                        and slot not in self._skipped_scan_slots_logged
                    ):
                        allowed, sess_name, block_reason = is_tradable_session(
                            now_utc=now_scan_utc,
                            block_weekend=config.BLOCK_WEEKEND,
                            block_rollover=config.BLOCK_ROLLOVER,
                        )
                        if not allowed:
                            self._skipped_scan_slots_logged.add(slot)
                            self._record_scan_run_all_dbs(
                                source=self._get_scan_source(),
                                status="skipped",
                                duration_sec=0.0,
                                error_message=str(block_reason or sess_name or "SESSION_BLOCKED"),
                                details={"slot": slot, "session": sess_name},
                                now_utc=now_scan_utc,
                            )
                except Exception as exc:
                    logger.error("Error scheduling Contour 1 AI scan: %s", exc, exc_info=True)

                # Daily summary report (once per UTC day at DAILY_REPORT_UTC_HOUR)
                try:
                    self.maybe_send_daily_report(now_utc=datetime.now(timezone.utc))
                except Exception as exc:
                    logger.error("Error sending daily summary report: %s", exc, exc_info=True)

                self._wait_between_ticks(loop_start)
        finally:
            if self._scan_thread is not None and self._scan_thread.is_alive():
                self._scan_thread.join(timeout=5.0)
            self.close()
            logger.info("AutonomousRunner daemon stopped cleanly.")


def build_arg_parser() -> argparse.ArgumentParser:
    max_pairs = len(getattr(config, "FULL_TRADING_UNIVERSE", config.FOREX_PAIRS))
    parser = argparse.ArgumentParser(
        description="Qweser Forex AI 24/7 Autonomous Scheduler & Trade Runner"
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
        help="URL удалённого Qweser API сервера (legacy, опционально)",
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
