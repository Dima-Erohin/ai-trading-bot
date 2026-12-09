"""
Выгрузка чистой исторической базы 1h + 15m свечей из MetaTrader 5 (Forex + Металлы + Индексы)
для последующего GPU-бэктеста без look-ahead bias.

Пример запуска на Windows ПК (при открытом и авторизованном MT5):
    .\.venv\Scripts\python.exe export_mt5_history.py --months 12
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

import config
from data_provider import DataProvider
from market_regime import get_spread_pips

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("MT5HistoryExporter")

FOREX_MAJORS = {"EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD", "NZDUSD"}
FOREX_CROSSES = {
    "EURGBP", "EURJPY", "GBPJPY", "AUDJPY", "EURAUD", "EURCAD", "EURNZD",
    "EURCHF", "GBPCHF", "GBPAUD", "GBPCAD", "GBPNZD", "AUDCAD", "AUDCHF",
    "AUDNZD", "CADJPY", "CHFJPY", "CADCHF", "NZDJPY", "NZDCAD", "NZDCHF",
}

METALS_UNIVERSE = [
    "XAUUSD", "XAUEUR", "XAUAUD", "XAUCHF", "XAUGBP",
    "XAGUSD", "XAGEUR", "XAGAUD", "XPTUSD", "XPDUSD",
]

INDICES_UNIVERSE = [
    "US500", "USTEC", "US30", "US2000", "DE40", "UK100",
    "EUSTX50", "FRA40", "ESP35", "JPN225", "HK50", "AUS200",
    "CA60", "SWI20", "IT40", "NETH25",
]


def classify_asset(symbol: str) -> str:
    s = symbol.strip().upper().replace("=X", "").replace("/", "")
    if s in FOREX_MAJORS:
        return "FOREX_MAJOR"
    if s in FOREX_CROSSES:
        return "FOREX_CROSS"
    if s.startswith(("XAU", "XAG", "XPT", "XPD")):
        return "METAL"
    if any(ch.isdigit() for ch in s) or s in ("USTEC", "NAS100", "SPX500", "DOW30"):
        return "INDEX"
    return "FOREX_EXOTIC"


def build_default_universe() -> List[str]:
    forex_clean = [p.replace("=X", "") for p in config.FOREX_PAIRS]
    return forex_clean + METALS_UNIVERSE + INDICES_UNIVERSE


def _clean_rates(rates: Any, drop_last_live: bool = True) -> pd.DataFrame:
    if rates is None or len(rates) == 0:
        return pd.DataFrame()
    df = pd.DataFrame(rates)
    if drop_last_live and len(df) > 1:
        df = df.iloc[:-1].copy()
    df["timestamps"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_localize(None)
    df = df[["timestamps", "open", "high", "low", "close"]].copy()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    df = df.drop_duplicates(subset=["timestamps"], keep="last")
    df = df.sort_values("timestamps").reset_index(drop=True)
    return df


def export_history(
    out_dir: Path,
    months: int = 12,
    terminal_path: str = config.MT5_TERMINAL_PATH,
    symbols: List[str] = None,
) -> Dict[str, Any]:
    try:
        import MetaTrader5 as mt5
    except ImportError:
        logger.error("MetaTrader5 не установлен. Запустите скрипт в Windows .venv (Python 3.11/3.12).")
        sys.exit(1)

    if not mt5.initialize(path=terminal_path):
        logger.error(f"Не удалось подключиться к MT5 ({terminal_path}): {mt5.last_error()}")
        sys.exit(1)

    try:
        all_mt5_syms = [s.name for s in (mt5.symbols_get() or [])]
        mt5_lookup = {s.upper(): s for s in all_mt5_syms}

        target_symbols = symbols or build_default_universe()
        now_utc = datetime.now(timezone.utc)
        start_utc = now_utc - timedelta(days=int(months * 31))

        dir_1h = out_dir / "1h"
        dir_15m = out_dir / "15m"
        dir_1h.mkdir(parents=True, exist_ok=True)
        dir_15m.mkdir(parents=True, exist_ok=True)

        manifest_items: List[Dict[str, Any]] = []
        logger.info(
            f"Начинаем выгрузку истории MT5 за {months} мес. ({start_utc.strftime('%Y-%m-%d')} .. "
            f"{now_utc.strftime('%Y-%m-%d')} UTC) для {len(target_symbols)} инструментов..."
        )

        for raw_sym in target_symbols:
            key = raw_sym.strip().upper().replace("=X", "").replace("/", "")
            broker_sym = mt5_lookup.get(key)
            if not broker_sym:
                # Поиск с суффиксом брокера
                cands = [n for n in all_mt5_syms if n.upper().startswith(key) and len(n) <= len(key) + 5]
                if cands:
                    cands.sort(key=len)
                    broker_sym = cands[0]
            if not broker_sym:
                logger.warning(f"  [SKIP] {key}: отсутствует у брокера MT5")
                continue

            mt5.symbol_select(broker_sym, True)
            info = mt5.symbol_info(broker_sym)
            tick = mt5.symbol_info_tick(broker_sym)

            rates_1h = mt5.copy_rates_range(broker_sym, mt5.TIMEFRAME_H1, start_utc, now_utc)
            rates_15m = mt5.copy_rates_range(broker_sym, mt5.TIMEFRAME_M15, start_utc, now_utc)

            df_1h = _clean_rates(rates_1h, drop_last_live=True)
            df_15m = _clean_rates(rates_15m, drop_last_live=True)

            if len(df_1h) < config.MACRO_LOOKBACK + 48 or len(df_15m) < config.MICRO_LOOKBACK + 64:
                logger.warning(
                    f"  [SKIP] {broker_sym}: мало истории (1h={len(df_1h)}, 15m={len(df_15m)})"
                )
                continue

            df_1h.to_csv(dir_1h / f"{key}.csv", index=False)
            df_15m.to_csv(dir_15m / f"{key}.csv", index=False)

            pip_size = DataProvider.get_pip_size(key)
            if tick is not None and tick.bid > 0 and tick.ask > tick.bid:
                live_spread_pips = round((float(tick.ask) - float(tick.bid)) / pip_size, 2)
            else:
                live_spread_pips = get_spread_pips(key)

            item = {
                "symbol": key,
                "broker_symbol": broker_sym,
                "display_symbol": DataProvider.get_display_symbol(key),
                "asset_class": classify_asset(key),
                "digits": int(info.digits) if info else DataProvider.get_price_decimals(key),
                "pip_size": pip_size,
                "spread_pips": max(live_spread_pips, 0.2),
                "bars_1h": int(len(df_1h)),
                "bars_15m": int(len(df_15m)),
                "start_1h_utc": str(df_1h["timestamps"].iloc[0]),
                "end_1h_utc": str(df_1h["timestamps"].iloc[-1]),
                "start_15m_utc": str(df_15m["timestamps"].iloc[0]),
                "end_15m_utc": str(df_15m["timestamps"].iloc[-1]),
            }
            manifest_items.append(item)
            logger.info(
                f"  [OK] {key:<8} ({item['asset_class']:<12}) | 1h: {len(df_1h):>5} ({item['start_1h_utc'][:10]}..{item['end_1h_utc'][:10]}) | "
                f"15m: {len(df_15m):>6} | spread: {item['spread_pips']}p"
            )

        manifest = {
            "exported_at_utc": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
            "months_requested": months,
            "total_instruments": len(manifest_items),
            "by_asset_class": {
                cls_name: sum(1 for x in manifest_items if x["asset_class"] == cls_name)
                for cls_name in sorted({x["asset_class"] for x in manifest_items})
            },
            "instruments": manifest_items,
        }
        manifest_path = out_dir / "universe_manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info(
            f"Выгрузка завершена: {len(manifest_items)}/{len(target_symbols)} инструментов сохранены в {out_dir}. "
            f"Распределение: {manifest['by_asset_class']}"
        )
        return manifest
    finally:
        mt5.shutdown()


def main():
    parser = argparse.ArgumentParser(description="Export MT5 1h+15m history for GPU Walk-Forward Backtest")
    parser.add_argument("--months", type=int, default=12, help="Глубина выгрузки в месяцах (по умолчанию 12)")
    parser.add_argument("--out-dir", type=str, default=str(config.BASE_DIR / "data_history"), help="Папка вывода")
    parser.add_argument("--mt5-path", type=str, default=config.MT5_TERMINAL_PATH, help="Путь к terminal64.exe")
    args = parser.parse_args()

    export_history(
        out_dir=Path(args.out_dir),
        months=args.months,
        terminal_path=args.mt5_path,
    )


if __name__ == "__main__":
    main()
