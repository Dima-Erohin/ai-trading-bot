import argparse
import html
import inspect
import logging
import os
import signal
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests

import config
from market_regime import is_tradable_session
from telegram_bot import TelegramController

logger = logging.getLogger("AutonomousScheduler")

# Default AI scan hours & tick interval from config.py (single source of truth)
AI_SCAN_HOURS_UTC: Tuple[int, ...] = tuple(getattr(config, "AI_SCAN_HOURS_UTC", (0, 6, 7, 8, 10, 12, 14, 16)))
AI_SCAN_SECOND_UTC: int = 15
AI_SCAN_WINDOW_MINUTES: int = 10
MSK_TZ = timezone(timedelta(hours=3))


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
        device: Optional[str] = None,
        db_path: Optional[str] = None,
        api_timeout_sec: float = 900.0,
        broker_type: Optional[str] = None,
        mt5_path: Optional[str] = None,
        allow_live: bool = False,
    ):
        self.num_pairs = int(num_pairs)
        self.top_n = int(top_n)
        raw_tick = getattr(config, "TRADE_TICK_INTERVAL_SEC", 60) if tick_interval_sec is None else tick_interval_sec
        # Ограничиваем интервал <= 300с, чтобы цикл никогда не перешагнул 10-минутное окно скана
        self.tick_interval_sec = max(5, min(int(raw_tick), 300))
        self.kronos_api_url = (
            kronos_api_url.rstrip("/")
            if kronos_api_url
            else os.getenv("KRONOS_API_URL", "").strip().rstrip("/") or None
        )
        self.api_key = os.getenv("KRONOS_API_KEY", "").strip() or None
        self.device = device
        self.broker_type = (broker_type if broker_type is not None else os.getenv("BROKER_TYPE", "paper")).strip().lower() or "paper"
        self.mt5_path = mt5_path
        self.allow_live = bool(allow_live)
        self.db_path = db_path or str(config.get_default_db_path(self.broker_type, allow_live=self.allow_live))
        self.api_timeout_sec = float(api_timeout_sec)

        eff_scan_hours = scan_hours if scan_hours is not None else tuple(getattr(config, "AI_SCAN_HOURS_UTC", AI_SCAN_HOURS_UTC))
        self.scheduler = AutonomousScheduler(scan_hours=eff_scan_hours)
        self._stop_event = threading.Event()
        self._http = requests.Session()
        self._scan_lock = threading.Lock()
        self._scan_thread: Optional[threading.Thread] = None
        self._last_scan_fail_at: float = 0.0
        self._scan_retry_cooldown_sec: float = 60.0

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
        if self._trade_manager is not None and self._telegram is not None:
            return

        if self._db is None:
            from storage import TradeDatabase

            self._db = _instantiate_with_supported_kwargs(
                TradeDatabase,
                db_path=self.db_path,
                path=self.db_path,
                initial_balance=float(getattr(config, "INITIAL_BALANCE", 10000.0)),
            )
            # Restore persisted last_scan_slot if available
            if hasattr(self._db, "get_state") and self.scheduler.last_scan_slot is None:
                try:
                    saved_slot = self._db.get_state("last_scan_slot")
                    if saved_slot:
                        self.scheduler.mark_scanned(str(saved_slot))
                except Exception as exc:
                    logger.debug("Could not restore last_scan_slot from DB: %s", exc)

        if self._broker is None:
            if self.broker_type == "mt5":
                from mt5_broker import MT5Broker

                self._broker = MT5Broker(
                    db=self._db,
                    terminal_path=self.mt5_path,
                    allow_live=self.allow_live,
                )
            else:
                from broker import PaperBroker

                self._broker = _instantiate_with_supported_kwargs(
                    PaperBroker,
                    db=self._db,
                )

        if self._risk_manager is None:
            from risk_manager import RiskManager

            self._risk_manager = _instantiate_with_supported_kwargs(
                RiskManager,
                db=self._db,
            )

        if self._news_filter is None:
            from news_filter import NewsFilter

            self._news_filter = _instantiate_with_supported_kwargs(
                NewsFilter,
            )

        if self._trade_manager is None:
            from trade_manager import TradeManager

            self._trade_manager = _instantiate_with_supported_kwargs(
                TradeManager,
                db=self._db,
                broker=self._broker,
                risk_manager=self._risk_manager,
                news_filter=self._news_filter,
            )

        if self._telegram is None:
            self._telegram = TelegramController(
                db=self._db,
                trade_manager=self._trade_manager,
                get_next_scan_fn=self.scheduler.get_next_scan_utc,
            )

    def _ensure_local_bot(self) -> Any:
        if self._local_bot is None:
            from bot import ForexTradingBot

            data_src = "mt5" if self.broker_type == "mt5" else getattr(config, "DATA_SOURCE", "yfinance")
            mt5_b = self._broker if self.broker_type == "mt5" else None
            self._local_bot = ForexTradingBot(device=self.device, data_source=data_src, mt5_broker=mt5_b)
        return self._local_bot

    def _emit_events(self, events: Any) -> int:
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
            logger.info("TradeManager event: %s", ev)
            if self._telegram is not None:
                ok = self._telegram.send_event_alert(ev)
                if ok:
                    sent += 1
        return sent

    def fetch_ai_signals(self, force_scan: bool = False) -> Dict[str, Any]:
        """
        Fetch AI signals either from remote `kronos_api_url` (`POST /api/scan`)
        or from local `ForexTradingBot.run_iteration(...)`.
        """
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
        """Run a single Contour 2 execution tick and send any resulting alerts to Telegram."""
        self._ensure_components()
        raw_events = self._trade_manager.tick()
        self._emit_events(raw_events)
        if isinstance(raw_events, list):
            return raw_events
        if isinstance(raw_events, dict) and isinstance(raw_events.get("events"), list):
            return raw_events["events"]
        return []

    def run_scan(self, force_scan: bool = False) -> Dict[str, Any]:
        """Run a single Contour 1 AI scan, pass signals to TradeManager, and notify Telegram."""
        self._ensure_components()
        scan_result = self.fetch_ai_signals(force_scan=force_scan)
        signals = scan_result.get("signals", []) if isinstance(scan_result, dict) else []

        logger.info("AI scan returned %d signals. Passing to TradeManager...", len(signals))
        trade_events = self._trade_manager.process_ai_signals(signals)
        self._emit_events(trade_events)

        # Optionally forward formatted scan summary if present and actionable/waiting exist
        if self._telegram is not None and isinstance(scan_result, dict):
            actionable = int(scan_result.get("actionable_signals_count", 0) or 0)
            waiting = int(scan_result.get("waiting_signals_count", 0) or 0)
            tg_msg = scan_result.get("telegram_message")
            if tg_msg and (actionable > 0 or waiting > 0):
                self._telegram.send_message(str(tg_msg), parse_mode="HTML")

        return {
            "scan": scan_result,
            "events": trade_events,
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
        """Безопасно освобождает все ресурсы (Telegram, MT5, SQLite, HTTP)."""
        if self._telegram is not None:
            try:
                self._telegram.stop_polling()
            except Exception as exc:
                logger.debug("Error stopping Telegram polling: %s", exc)
        if self._broker is not None and callable(getattr(self._broker, "disconnect", None)):
            try:
                self._broker.disconnect()
            except Exception as exc:
                logger.debug("Error disconnecting broker: %s", exc)
        if self._db is not None and callable(getattr(self._db, "close", None)):
            try:
                self._db.close()
            except Exception as exc:
                logger.debug("Error closing TradeDatabase: %s", exc)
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
            logger.error("Error during Contour 1 AI scan (slot %s): %s", slot, exc, exc_info=True)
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
                mode_label = html.escape(f"API ({self.kronos_api_url})" if self.kronos_api_url else f"Local Kronos ({self.broker_type})")
                self._telegram.send_message(
                    f"🚀 <b>Kronos Autonomous Trader запущен</b>\n"
                    f"⚙️ Режим AI: <code>{mode_label}</code>\n"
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
                    logger.error("Error during Contour 2 tick: %s", exc, exc_info=True)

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
    max_pairs = len(config.FOREX_PAIRS)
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
        default=config.NUM_PAIRS_SCAN,
        help=f"Количество валютных пар для сканирования (1..{max_pairs})",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=config.TOP_CANDIDATES_COUNT,
        help="Количество кандидатов для глубокого анализа",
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
    max_pairs = len(config.FOREX_PAIRS)
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not (1 <= args.pairs <= max_pairs):
        parser.error(f"--pairs должно быть в диапазоне 1..{max_pairs}")
    if not (1 <= args.top <= args.pairs):
        parser.error(f"--top должно быть в диапазоне 1..{args.pairs}")

    runner = AutonomousRunner(
        num_pairs=args.pairs,
        top_n=args.top,
        tick_interval_sec=args.tick_interval,
        kronos_api_url=args.api_url,
        device=args.device,
        db_path=args.db_path,
        broker_type=args.broker,
        mt5_path=args.mt5_path,
        allow_live=args.allow_live,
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
