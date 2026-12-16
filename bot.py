import os
import sys
import time
import json
import uuid
import signal
import argparse
import logging
from logging.handlers import RotatingFileHandler
from urllib.parse import urlsplit
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, List, Optional
import requests

import config
from utils import sanitize_for_json
from data_provider import DataProvider
from market_regime import is_tradable_session
from screener import Screener
from analyzer import Analyzer

logger = logging.getLogger("ForexTradingBot")


def _configure_cli_logging() -> None:
    """Настраивает логирование с ротацией ТОЛЬКО при CLI-запуске (не при импорте модуля)."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            RotatingFileHandler(
                config.REPORTS_DIR / "bot.log",
                maxBytes=5 * 1024 * 1024,
                backupCount=3,
                encoding="utf-8",
            ),
        ],
    )


def _redact_url(url: str) -> str:
    try:
        parts = urlsplit(url)
        return f"{parts.scheme}://{parts.hostname or ''}{f':{parts.port}' if parts.port else ''}{parts.path}"
    except Exception:
        return "<webhook-url>"


class ForexTradingBot:
    """
    Торговый бот для валютного рынка Forex:
    Иерархический ансамблевый каскад: MACRO_TIMEFRAME (1h) + MICRO_TIMEFRAME (15m).
    """
    def __init__(
        self,
        device: Optional[str] = None,
        data_source: Optional[str] = None,
        mt5_broker: Optional[Any] = None,
    ):
        self.device = device
        src = (data_source or getattr(config, "DATA_SOURCE", "yfinance")).strip().lower()
        logger.info(
            f"=== Запуск Forex AI Trading Bot на базе Kronos "
            f"({config.MACRO_TIMEFRAME} -> {config.MICRO_TIMEFRAME} Ансамбль, данные: {src}) ==="
        )
        self.data_provider = DataProvider(source=src, mt5_broker=mt5_broker)
        self.screener = Screener(device=self.device)
        # Переиспользуем единый экземпляр KronosTokenizer для экономии RAM/VRAM
        self.analyzer = Analyzer(device=self.device, tokenizer=self.screener.tokenizer)

    def print_signals_table(self, signals: List[Dict[str, Any]]):
        """
        Форматированный вывод таблицы сигналов в консоль с пипсами и уровнями.
        """
        print("\n" + "=" * 155)
        print(
            f"{'#':<3} {'ВАЛЮТА':<9} {'СИГНАЛ':<14} {'ВХОД':<11} "
            f"{'TAKE-PROFIT':<20} {'STOP-LOSS':<20} {'R:R':<7} "
            f"{f'{config.MACRO_PRED_LEN}H (PIPS)':<14} {'УВЕРЕННОСТЬ':<12} {'СТАТУС / ПРИЧИНА'}"
        )
        print("-" * 155)

        for s in signals:
            act = s["action"]
            color_prefix = ""
            color_suffix = ""
            if act == "LONG":
                color_prefix = "\033[92m"  # Green
                color_suffix = "\033[0m"
            elif act == "SHORT":
                color_prefix = "\033[91m"  # Red
                color_suffix = "\033[0m"
            elif act == "WAIT_PULLBACK":
                color_prefix = "\033[93m"  # Yellow
                color_suffix = "\033[0m"

            decimals = DataProvider.get_price_decimals(s["symbol"])
            act_str = f"{color_prefix}{act:<14}{color_suffix}"
            entry_str = f"{s['entry_price']:.{decimals}f}"
            tp_str = (
                f"{s['take_profit']:.{decimals}f} (+{s['reward_pips']}p)"
                if s.get("take_profit") is not None else "—"
            )
            sl_str = (
                f"{s['stop_loss']:.{decimals}f} (-{s['risk_pips']}p)"
                if s.get("stop_loss") is not None else "—"
            )
            macro_str = f"{s['macro_expected_pips']:+.1f} pips"

            print(
                f"{s['rank']:<3} {s['symbol']:<9} {act_str} "
                f"{entry_str:<11} {tp_str:<20} {sl_str:<20} "
                f"1:{s['risk_reward_ratio']:<5.1f} {macro_str:<14} "
                f"{s['confidence_score']:>5.1f}%       {s['reason']}"
            )
        print("=" * 155 + "\n")

    def export_report(self, report_data: Dict[str, Any]):
        """
        Экспорт отчета в JSON (с санитайзингом и атомарной записью) и отправка Webhook (n8n).
        """
        clean_data = sanitize_for_json(report_data)
        timestamp_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        history_file = config.REPORTS_DIR / f"forex_signals_{timestamp_str}.json"
        latest_file = config.REPORTS_DIR / "latest_forex_signals.json"
        tmp_latest = config.REPORTS_DIR / f"latest_forex_signals.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"

        with open(history_file, "w", encoding="utf-8") as f:
            json.dump(clean_data, f, ensure_ascii=False, indent=2, allow_nan=False)

        try:
            with open(tmp_latest, "w", encoding="utf-8") as f:
                json.dump(clean_data, f, ensure_ascii=False, indent=2, allow_nan=False)
            os.replace(tmp_latest, latest_file)
        finally:
            if tmp_latest.exists():
                try:
                    tmp_latest.unlink()
                except OSError:
                    pass

        logger.info(f"Отчет сохранен в {latest_file}")

        if config.WEBHOOK_URL:
            try:
                logger.info(f"Отправка сигнала в Webhook: {_redact_url(config.WEBHOOK_URL)}")
                resp = requests.post(config.WEBHOOK_URL, json=clean_data, timeout=10)
                if not resp.ok:
                    logger.error(f"Ошибка Webhook HTTP {resp.status_code}: {resp.text[:300]}")
                else:
                    logger.info(f"Webhook успешно доставлен (HTTP {resp.status_code})")
            except Exception as e:
                logger.error(f"Ошибка отправки Webhook ({type(e).__name__})")

    def run_iteration(
        self,
        num_pairs: int = config.NUM_PAIRS_SCAN,
        top_n: int = config.TOP_CANDIDATES_COUNT,
        force_scan: bool = False,
    ) -> Dict[str, Any]:
        """
        Один полный каскадный цикл с проверкой торговой сессии, ансамблем Kronos и 5m OHLC-снайпером.
        """
        start_time = time.time()
        now_utc = datetime.now(timezone.utc)
        iter_time = now_utc.strftime("%Y-%m-%d %H:%M:%S UTC")

        tradable, session_name, session_reason = is_tradable_session(
            now_utc=now_utc,
            block_weekend=config.BLOCK_WEEKEND,
            block_rollover=config.BLOCK_ROLLOVER,
        )
        if not tradable and not force_scan:
            logger.info(f">>> [ПРОПУСК ЦИКЛА {iter_time}] Сессия {session_name}: {session_reason}")
            return {
                "market": "FOREX",
                "market_session": session_name,
                "tradable_session": False,
                "session_reason": session_reason,
                "timestamp": iter_time,
                "elapsed_seconds": 0.0,
                "scanned_pairs_count": 0,
                "top_candidates_count": 0,
                "actionable_signals_count": 0,
                "waiting_signals_count": 0,
                "signals": [],
            }

        logger.info(f"\n>>> [СТАРТ FOREX ЦИКЛА {iter_time}] Сессия: {session_name} | Сканирование рынка...")

        # 1. Загрузка пар на макро-таймфрейме (с контролем свежести, если это не force_scan)
        symbols = self.data_provider.get_forex_pairs_list(limit=num_pairs)
        pairs_data_1h = self.data_provider.fetch_ohlcv(
            symbols=symbols,
            timeframe=config.MACRO_TIMEFRAME,
            lookback=config.MACRO_LOOKBACK,
            drop_incomplete_bar=config.DROP_INCOMPLETE_BAR,
            enforce_freshness=(not force_scan),
        )

        if not pairs_data_1h:
            raise RuntimeError(
                f"Не удалось получить актуальные {config.MACRO_TIMEFRAME} данные Forex (источник: {self.data_provider.source})."
            )

        # 2. Этап 1: Ансамблевый скрининг через Kronos-small
        top_candidates = self.screener.screen_pairs(pairs_data_1h=pairs_data_1h, top_n=top_n)
        if not top_candidates:
            logger.warning("Скринер не выделил кандидатов. Завершение цикла с 0 сигналами.")
            return {
                "market": "FOREX",
                "market_session": session_name,
                "tradable_session": tradable,
                "timestamp": iter_time,
                "elapsed_seconds": round(time.time() - start_time, 2),
                "scanned_pairs_count": len(pairs_data_1h),
                "top_candidates_count": 0,
                "actionable_signals_count": 0,
                "waiting_signals_count": 0,
                "signals": [],
            }

        # 3. Загрузка микро-данных ТОЛЬКО для отобранных пар
        top_tickers = [c["ticker"] for c in top_candidates]
        pairs_data_5m = self.data_provider.fetch_ohlcv(
            symbols=top_tickers,
            timeframe=config.MICRO_TIMEFRAME,
            lookback=config.MICRO_LOOKBACK,
            drop_incomplete_bar=config.DROP_INCOMPLETE_BAR,
            enforce_freshness=(not force_scan),
        )
        if not pairs_data_5m:
            raise RuntimeError(
                f"Не удалось получить актуальные {config.MICRO_TIMEFRAME} данные для кандидатов {top_tickers}."
            )

        # 4. Этап 2 и 3: Ансамблевый анализ через Kronos-base (1h макро + 15m OHLC-снайпер)
        final_signals = self.analyzer.analyze_candidates(
            top_candidates=top_candidates,
            pairs_data_1h=pairs_data_1h,
            pairs_data_5m=pairs_data_5m
        )

        elapsed_sec = round(time.time() - start_time, 2)
        logger.info(f"<<< [FOREX ЦИКЛ ЗАВЕРШЕН за {elapsed_sec} сек]")

        # 5. Печать красивой таблицы сигналов
        self.print_signals_table(final_signals)

        # 6. Экспорт отчета (actionable согласован с api_server.py: только LONG/SHORT)
        actionable = [s for s in final_signals if s["action"] in ("LONG", "SHORT")]
        waiting = [s for s in final_signals if s["action"] == "WAIT_PULLBACK"]
        report_data = {
            "market": "FOREX",
            "market_session": session_name,
            "tradable_session": tradable,
            "timestamp": iter_time,
            "elapsed_seconds": elapsed_sec,
            "scanned_pairs_count": len(pairs_data_1h),
            "top_candidates_count": len(top_candidates),
            "actionable_signals_count": len(actionable),
            "waiting_signals_count": len(waiting),
            "signals": final_signals
        }

        self.export_report(report_data)
        return report_data

    def start_hourly_daemon(
        self,
        num_pairs: int = config.NUM_PAIRS_SCAN,
        top_n: int = config.TOP_CANDIDATES_COUNT,
        force_scan: bool = False,
    ):
        """
        Фоновый запуск по расписанию config.AI_SCAN_HOURS_UTC (UTC) с обработкой SIGINT/SIGTERM.
        """
        stop_flag = False

        def _on_stop(_signum, _frame):
            nonlocal stop_flag
            stop_flag = True

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _on_stop)
            except (ValueError, OSError):
                pass

        scan_hours = set(getattr(config, "AI_SCAN_HOURS_UTC", tuple(range(24))))
        logger.info(f"Запуск демона для Forex (часы скана UTC: {sorted(scan_hours)})...")
        try:
            self.run_iteration(num_pairs=num_pairs, top_n=top_n, force_scan=force_scan)
        except Exception as e:
            logger.error(f"Ошибка в первичном запуске: {e}", exc_info=True)

        while not stop_flag:
            try:
                now = datetime.now(timezone.utc)
                seconds_to_next_hour = (60 - now.minute - 1) * 60 + (60 - now.second) + 20
                next_run_time = now + timedelta(seconds=seconds_to_next_hour)
                logger.info(f"Следующий тик проверки расписания: {next_run_time.strftime('%Y-%m-%d %H:%M:%S UTC')} (через {seconds_to_next_hour} сек.)")

                for _ in range(max(1, int(seconds_to_next_hour))):
                    if stop_flag:
                        break
                    time.sleep(1.0)
                if stop_flag:
                    break

                cur_hour = datetime.now(timezone.utc).hour
                if force_scan or cur_hour in scan_hours:
                    self.run_iteration(num_pairs=num_pairs, top_n=top_n, force_scan=force_scan)
            except KeyboardInterrupt:
                logger.info("Остановка бота пользователем (Ctrl+C).")
                break
            except Exception as e:
                logger.error(f"Ошибка в цикле демона: {e}", exc_info=True)
                time.sleep(60)


def main():
    _configure_cli_logging()
    max_pairs = len(config.FOREX_PAIRS)
    parser = argparse.ArgumentParser(description="Kronos Forex AI Multi-Timeframe Trading Bot")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--once", action="store_true", help="Выполнить один цикл анализа")
    mode_group.add_argument("--daemon", action="store_true", help="Запустить фоновый мониторинг по расписанию UTC")
    parser.add_argument("--pairs", type=int, default=config.NUM_PAIRS_SCAN, help=f"Количество валютных пар для сканирования (1..{max_pairs})")
    parser.add_argument("--top", type=int, default=config.TOP_CANDIDATES_COUNT, help="Количество кандидатов для глубокого анализа")
    parser.add_argument("--device", type=str, default=None, help="Устройство (cpu или cuda:0)")
    parser.add_argument("--source", type=str, choices=("yfinance", "mt5"), default=None, help="Источник котировок (yfinance или mt5)")
    parser.add_argument("--force", action="store_true", help="Игнорировать фильтр торговых сессий (выходные/ролловер)")

    args = parser.parse_args()
    if not (1 <= args.pairs <= max_pairs):
        parser.error(f"--pairs должно быть в диапазоне 1..{max_pairs}")
    if not (1 <= args.top <= args.pairs):
        parser.error(f"--top должно быть в диапазоне 1..{args.pairs}")

    bot = ForexTradingBot(device=args.device, data_source=args.source)
    try:
        if args.daemon:
            bot.start_hourly_daemon(num_pairs=args.pairs, top_n=args.top, force_scan=args.force)
        else:
            bot.run_iteration(num_pairs=args.pairs, top_n=args.top, force_scan=args.force)
    finally:
        if bot.data_provider.source == "mt5":
            try:
                import MetaTrader5 as mt5
                with config.MT5_IPC_LOCK:
                    if mt5.terminal_info() is not None:
                        mt5.shutdown()
            except Exception:
                pass


if __name__ == "__main__":
    main()
