r"""
Выгрузка чистой исторической базы 1h + 15m свечей из MetaTrader 5 (Forex + Металлы + Индексы)
в истинном UTC с медианным историческим спредом и проверкой целостности баров.

Пример запуска на Windows ПК (при открытом и авторизованном MT5):
    .\.venv\Scripts\python.exe export_mt5_history.py --months 12
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

import config
from data_provider import DataProvider
from market_regime import get_forex_ny_close_hour_utc, get_spread_pips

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


def build_default_universe(active_only: bool = False) -> List[str]:
    if active_only:
        raw = config.get_active_trading_universe(include_metals_and_indices=True)
        return [p.replace("=X", "") for p in raw]
    forex_clean = [p.replace("=X", "") for p in config.FOREX_PAIRS]
    return forex_clean + METALS_UNIVERSE + INDICES_UNIVERSE


def detect_weekly_utc_offset_schedule(
    ref_rates_1h: Any,
    fallback_offset_hours: float,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """
    Определяет точное смещение сервера MT5 -> UTC отдельно для каждой торговой недели
    по последнему пятничному H1-бару ликвидного FX-эталона (EURUSD/GBPUSD/USDJPY)
    относительно закрытия Нью-Йорка (17:00 NY = 21:00 UTC летом / 22:00 UTC зимой).

    Корректно обрабатывает US DST, EU DST, переходные недели марта/октября,
    фиксированный UTC и ранние праздничные закрытия (защита |offset - fallback| <= 1h).
    Возвращает (weekend_mid_bounds_srv, week_offset_secs, summary_segments), где
    len(week_offset_secs) == len(weekend_mid_bounds_srv) + 1 (последний элемент — для текущей незавершённой недели).
    """
    fb_h = float(fallback_offset_hours)
    fb_sec = int(round(fb_h * 3600))
    if ref_rates_1h is None or len(ref_rates_1h) < 48:
        return np.empty(0, dtype=np.int64), np.array([fb_sec], dtype=np.int64), []

    df_ref = pd.DataFrame(ref_rates_1h)
    if "time" not in df_ref.columns or df_ref.empty:
        return np.empty(0, dtype=np.int64), np.array([fb_sec], dtype=np.int64), []

    times = np.unique(df_ref["time"].astype(np.int64).to_numpy())
    if len(times) < 48:
        return np.empty(0, dtype=np.int64), np.array([fb_sec], dtype=np.int64), []

    diffs = np.diff(times)
    gap_indices = np.where(diffs >= 24 * 3600)[0]
    if len(gap_indices) == 0:
        return np.empty(0, dtype=np.int64), np.array([fb_sec], dtype=np.int64), []

    bounds: List[int] = []
    raw_offsets: List[Any] = []
    fri_dates: List[str] = []

    for idx in gap_indices:
        last_srv = int(times[idx])
        next_srv = int(times[idx + 1])
        gap_mid = (last_srv + next_srv) // 2

        approx_utc = datetime.fromtimestamp(last_srv - fb_sec, tz=timezone.utc)
        # Пропускаем не-пятничные разрывы (например, единичный сбой истории в будни)
        if approx_utc.weekday() != 4:
            continue

        ny_close_utc = get_forex_ny_close_hour_utc(
            approx_utc.replace(hour=12, minute=0, second=0, microsecond=0)
        )
        expected_last_bar_utc_h = ny_close_utc - 1  # 20 летом (EDT), 21 зимой (EST)
        srv_h = datetime.fromtimestamp(last_srv, tz=timezone.utc).hour
        inferred_h = float(srv_h - expected_last_bar_utc_h)
        if inferred_h > 14.0:
            inferred_h -= 24.0
        elif inferred_h <= -12.0:
            inferred_h += 24.0

        # Защита от раннего праздничного закрытия (например, Сочельник / Страстная пятница):
        # реальный DST-сдвиг сервера не превышает ±1 час относительно текущего смещения.
        valid_h = inferred_h if abs(inferred_h - fb_h) <= 1.0 + 1e-9 else None
        bounds.append(gap_mid)
        raw_offsets.append(valid_h)
        fri_dates.append(approx_utc.strftime("%Y-%m-%d"))

    if not bounds:
        return np.empty(0, dtype=np.int64), np.array([fb_sec], dtype=np.int64), []

    # Заполняем отбракованные праздничные недели от ближайшей валидной соседней недели
    resolved_h: List[float] = []
    for i, val in enumerate(raw_offsets):
        if val is not None:
            resolved_h.append(float(val))
            continue
        neighbor = None
        for step in range(1, len(raw_offsets)):
            if i - step >= 0 and raw_offsets[i - step] is not None:
                neighbor = float(raw_offsets[i - step])
                break
            if i + step < len(raw_offsets) and raw_offsets[i + step] is not None:
                neighbor = float(raw_offsets[i + step])
                break
        resolved_h.append(neighbor if neighbor is not None else fb_h)

    # Для текущей незавершённой недели после последней пятницы используем живой fallback_offset_hours
    resolved_h.append(fb_h)
    offset_secs = np.array([int(round(h * 3600)) for h in resolved_h], dtype=np.int64)
    bounds_arr = np.array(bounds, dtype=np.int64)

    # Компактная сводка интервалов смещения для манифеста и логов
    segments: List[Dict[str, Any]] = []
    for i, h in enumerate(resolved_h):
        label = fri_dates[i] if i < len(fri_dates) else "current"
        if segments and abs(segments[-1]["offset_hours"] - h) < 1e-9:
            segments[-1]["to_week"] = label
            segments[-1]["weeks"] += 1
        else:
            segments.append({
                "from_week": label,
                "to_week": label,
                "offset_hours": h,
                "weeks": 1,
            })

    return bounds_arr, offset_secs, segments


def _clean_rates(
    rates: Any,
    bar_delta: pd.Timedelta,
    now_naive_utc: datetime,
    offset_sec: int = 0,
    drop_last_live: bool = True,
    weekly_bounds: Any = None,
    weekly_offsets: Any = None,
) -> pd.DataFrame:
    if rates is None or len(rates) == 0:
        return pd.DataFrame()
    df = pd.DataFrame(rates)
    srv_epoch = df["time"].astype(np.int64).to_numpy()
    if (
        weekly_bounds is not None
        and weekly_offsets is not None
        and len(weekly_offsets) == len(weekly_bounds) + 1
        and len(weekly_bounds) > 0
    ):
        bucket_idx = np.searchsorted(weekly_bounds, srv_epoch, side="left")
        per_bar_offset = weekly_offsets[bucket_idx]
        utc_epoch = srv_epoch - per_bar_offset
    else:
        utc_epoch = srv_epoch - int(offset_sec)
    df["timestamps"] = pd.to_datetime(utc_epoch, unit="s", utc=True).tz_localize(None)
    keep_cols = ["timestamps", "open", "high", "low", "close"]
    if "spread" in df.columns:
        keep_cols.append("spread")
    df = df[keep_cols].copy()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    df = df[df["high"] >= df["low"]]
    max_oc = df[["open", "close"]].max(axis=1)
    min_oc = df[["open", "close"]].min(axis=1)
    df["high"] = np.maximum(df["high"].to_numpy(dtype=np.float64), max_oc.to_numpy(dtype=np.float64))
    df["low"] = np.minimum(df["low"].to_numpy(dtype=np.float64), min_oc.to_numpy(dtype=np.float64))
    df = df.drop_duplicates(subset=["timestamps"], keep="last")
    df = df.sort_values("timestamps").reset_index(drop=True)

    # Отрезаем хвостовой бар ТОЛЬКО если он реально ещё не закрылся по UTC
    if drop_last_live:
        while not df.empty and (pd.Timestamp(df["timestamps"].iloc[-1]) + bar_delta > now_naive_utc):
            df = df.iloc[:-1]
    return df.reset_index(drop=True)


def export_history(
    out_dir: Path,
    months: int = 12,
    terminal_path: str = config.MT5_TERMINAL_PATH,
    symbols: List[str] = None,
    utc_offset_hours: float = None,
    start_date: str = None,
    lookback_buffer_days: int = 35,
    active_only: bool = False,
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
        dp = DataProvider(source="mt5")
        if utc_offset_hours is None:
            offset_h = dp.detect_mt5_server_utc_offset_hours(mt5)
            auto_weekly_dst = True
        else:
            offset_h = float(utc_offset_hours)
            auto_weekly_dst = False
        offset_sec = int(round(offset_h * 3600))
        logger.info(
            f"Текущее смещение сервера MT5 -> UTC: {offset_h:+.0f}h ({offset_sec:+d}s) | "
            f"режим DST: {'понедельный авто-DST' if auto_weekly_dst else 'фиксированный (--utc-offset)'}"
        )

        all_mt5_syms = [s.name for s in (mt5.symbols_get() or [])]
        mt5_lookup = {s.upper(): s for s in all_mt5_syms}
        trade_mode_disabled = getattr(mt5, "SYMBOL_TRADE_MODE_DISABLED", 0)

        target_symbols = symbols or build_default_universe(active_only=active_only)
        now_utc = datetime.now(timezone.utc)
        now_naive_utc = now_utc.replace(tzinfo=None)
        if start_date:
            parsed_start = pd.Timestamp(start_date)
            if parsed_start.tzinfo is None:
                parsed_start = parsed_start.tz_localize("UTC")
            else:
                parsed_start = parsed_start.tz_convert("UTC")
            start_utc = parsed_start.to_pydatetime() - timedelta(days=max(0, int(lookback_buffer_days)))
        else:
            start_utc = now_utc - timedelta(days=int(months * 31))
        # copy_rates_range принимает серверное время MT5 (берём с запасом ±1 день под смену DST)
        start_srv = start_utc + timedelta(seconds=offset_sec) - timedelta(hours=3)
        end_srv = now_utc + timedelta(seconds=offset_sec) + timedelta(hours=3)

        weekly_bounds = np.empty(0, dtype=np.int64)
        weekly_offsets = np.array([offset_sec], dtype=np.int64)
        dst_segments: List[Dict[str, Any]] = []
        if auto_weekly_dst:
            ref_start_srv = start_srv - timedelta(days=7)
            for ref_key in ("EURUSD", "GBPUSD", "USDJPY"):
                ref_sym = mt5_lookup.get(ref_key)
                if not ref_sym:
                    ref_cands = [n for n in all_mt5_syms if n.upper().startswith(ref_key) and len(n) <= len(ref_key) + 5]
                    ref_sym = sorted(ref_cands, key=len)[0] if ref_cands else None
                if not ref_sym:
                    continue
                mt5.symbol_select(ref_sym, True)
                ref_rates = mt5.copy_rates_range(ref_sym, mt5.TIMEFRAME_H1, ref_start_srv, end_srv)
                wb, wo, segs = detect_weekly_utc_offset_schedule(ref_rates, fallback_offset_hours=offset_h)
                if len(wb) > 0:
                    weekly_bounds, weekly_offsets, dst_segments = wb, wo, segs
                    logger.info(
                        f"Авто-DST определён по эталону {ref_sym} ({len(wb)} недель): {dst_segments}"
                    )
                    break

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
                cands = []
                for n in all_mt5_syms:
                    nu = n.upper()
                    if not nu.startswith(key) or len(nu) > len(key) + 5:
                        continue
                    tail = nu[len(key):]
                    # Защита от коллизии US30 -> US300
                    if tail and key[-1].isdigit() and tail[0].isdigit():
                        continue
                    sinfo = mt5.symbol_info(n)
                    if sinfo is not None and int(getattr(sinfo, "trade_mode", 4)) != trade_mode_disabled:
                        cands.append(n)
                if cands:
                    cands.sort(key=len)
                    broker_sym = cands[0]
            if not broker_sym:
                logger.warning(f"  [SKIP] {key}: отсутствует у брокера MT5")
                continue

            info = mt5.symbol_info(broker_sym)
            was_visible = bool(getattr(info, "visible", True)) if info is not None else False
            mt5.symbol_select(broker_sym, True)
            info = mt5.symbol_info(broker_sym)

            min_1h_bars = config.MACRO_LOOKBACK + 48
            min_15m_bars = config.MICRO_LOOKBACK + 64
            df_1h = pd.DataFrame()
            df_15m = pd.DataFrame()
            align_ok = False
            align_reason = "нет данных"
            max_export_retries = 4
            for attempt in range(max_export_retries):
                if attempt > 0 or not was_visible:
                    time.sleep(0.8)
                    mt5.symbol_select(broker_sym, True)
                rates_1h = mt5.copy_rates_range(broker_sym, mt5.TIMEFRAME_H1, start_srv, end_srv)
                rates_15m = mt5.copy_rates_range(broker_sym, mt5.TIMEFRAME_M15, start_srv, end_srv)

                df_1h = _clean_rates(
                    rates_1h,
                    pd.Timedelta(hours=1),
                    now_naive_utc,
                    offset_sec=offset_sec,
                    drop_last_live=True,
                    weekly_bounds=weekly_bounds,
                    weekly_offsets=weekly_offsets,
                )
                df_15m = _clean_rates(
                    rates_15m,
                    pd.Timedelta(minutes=15),
                    now_naive_utc,
                    offset_sec=offset_sec,
                    drop_last_live=True,
                    weekly_bounds=weekly_bounds,
                    weekly_offsets=weekly_offsets,
                )

                align_ok, align_reason = DataProvider.validate_h1_m15_alignment(
                    df_1h,
                    df_15m,
                    min_bars_1h=min_1h_bars,
                    min_bars_15m=min_15m_bars,
                    max_trading_lag_hours=6.0,
                )
                if align_ok:
                    # Дополнительно проверяем, что MT5 успел докачать хвост истории до сегодня
                    # (а не отдал старый локальный кэш недельной давности одинаково для 1h и 15m).
                    fresh_1h, age_h = DataProvider.check_data_freshness(df_1h, "1h", now_utc=now_utc)
                    fresh_15m, _ = DataProvider.check_data_freshness(df_15m, "15m", now_utc=now_utc)
                    if fresh_1h and fresh_15m:
                        break
                    if attempt + 1 < max_export_retries:
                        logger.info(
                            f"  [RETRY {attempt + 1}/{max_export_retries}] {broker_sym}: "
                            f"устаревший локальный кэш MT5 (end_1h={df_1h['timestamps'].iloc[-1]}, age={age_h:.1f}ч) — докачиваем..."
                        )
                        continue
                    break
                if attempt + 1 < max_export_retries:
                    logger.info(
                        f"  [RETRY {attempt + 1}/{max_export_retries}] {broker_sym}: {align_reason}"
                    )

            if not align_ok:
                logger.warning(
                    f"  [SKIP] {broker_sym}: неполная/рассинхронизированная история ({align_reason}; "
                    f"1h={len(df_1h)}, 15m={len(df_15m)})"
                )
                continue

            # Расчёт фактического медианного исторического спреда из поля `spread` баров 15m
            # без тихой подмены на табличные SPREAD_PIPS
            pip_size = DataProvider.get_pip_size(key)
            ref_spread_pips = float(get_spread_pips(key))
            point = float(getattr(info, "point", 0.0) or 0.0) if info else 0.0
            tick_size = float(getattr(info, "trade_tick_size", 0.0) or 0.0) if info else 0.0
            if tick_size <= 0.0 and point > 0.0:
                tick_size = point

            raw_spread_pips = None
            spread_source = "fallback_table"
            if "spread" in df_15m.columns and point > 0.0:
                sp_vals = pd.to_numeric(df_15m["spread"], errors="coerce").dropna()
                sp_vals = sp_vals[sp_vals > 0]
                if len(sp_vals) > 0:
                    raw_spread_pips = round(float(sp_vals.median()) * point / pip_size, 4)
                    spread_source = "mt5_rates_median"

            if raw_spread_pips is None and info is not None and point > 0.0:
                info_sp = float(getattr(info, "spread", 0.0) or 0.0)
                if info_sp > 0.0:
                    raw_spread_pips = round(info_sp * point / pip_size, 4)
                    spread_source = "mt5_symbol_info"

            if raw_spread_pips is None or raw_spread_pips <= 0.0:
                raw_spread_pips = ref_spread_pips
                spread_source = "fallback_table"
                logger.warning(
                    f"  [SPREAD] {key}: отсутствует фактический спред MT5 — использован fallback {ref_spread_pips}p."
                )

            # Сохраняем OHLC + сырую побарную колонку spread (в пунктах MT5), если она присутствует
            cols_1h = ["timestamps", "open", "high", "low", "close"] + (["spread"] if "spread" in df_1h.columns else [])
            cols_15m = ["timestamps", "open", "high", "low", "close"] + (["spread"] if "spread" in df_15m.columns else [])
            df_1h[cols_1h].to_csv(dir_1h / f"{key}.csv", index=False)
            df_15m[cols_15m].to_csv(dir_15m / f"{key}.csv", index=False)

            ratio_15m_to_1h = round(len(df_15m) / max(len(df_1h), 1), 2)
            if ratio_15m_to_1h < 3.6:
                logger.warning(f"  [GAPS] {key}: неполное покрытие 15m относительно 1h (ratio={ratio_15m_to_1h} < 3.6)")

            item = {
                "symbol": key,
                "broker_symbol": broker_sym,
                "display_symbol": DataProvider.get_display_symbol(key),
                "asset_class": classify_asset(key),
                "digits": int(info.digits) if info else DataProvider.get_price_decimals(key),
                "pip_size": pip_size,
                "point": point,
                "tick_size": tick_size,
                "raw_spread_pips": raw_spread_pips,
                "spread_pips": raw_spread_pips,
                "spread_source": spread_source,
                "bars_1h": int(len(df_1h)),
                "bars_15m": int(len(df_15m)),
                "ratio_15m_to_1h": ratio_15m_to_1h,
                "start_1h_utc": str(df_1h["timestamps"].iloc[0]),
                "end_1h_utc": str(df_1h["timestamps"].iloc[-1]),
                "start_15m_utc": str(df_15m["timestamps"].iloc[0]),
                "end_15m_utc": str(df_15m["timestamps"].iloc[-1]),
            }
            manifest_items.append(item)
            logger.info(
                f"  [OK] {key:<8} ({item['asset_class']:<12}) | 1h: {len(df_1h):>5} ({item['start_1h_utc'][:10]}..{item['end_1h_utc'][:10]}) | "
                f"15m: {len(df_15m):>6} (x{ratio_15m_to_1h:.2f}) | spread: {item['spread_pips']}p"
            )

        manifest = {
            "exported_at_utc": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
            "timestamps_tz": "UTC",
            "server_utc_offset_hours": offset_h,
            "dst_mode": "weekly_auto_ny_close" if auto_weekly_dst and len(weekly_bounds) > 0 else "fixed",
            "dst_segments": dst_segments,
            "start_date_requested": start_date,
            "lookback_buffer_days": lookback_buffer_days if start_date else None,
            "active_only": bool(active_only),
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
    parser = argparse.ArgumentParser(description="Export MT5 1h+15m history (true UTC) for GPU Walk-Forward Backtest")
    parser.add_argument("--months", type=int, default=12, help="Глубина выгрузки в месяцах (по умолчанию 12)")
    parser.add_argument("--start-date", type=str, default=None, help="Дата начала бэктеста YYYY-MM-DD (автоматически добавляется буфер lookback)")
    parser.add_argument("--lookback-buffer-days", type=int, default=35, help="Запас календарных дней ДО --start-date под MACRO_LOOKBACK (по умолчанию 35)")
    parser.add_argument("--active-only", action="store_true", help="Выгружать только активную боевую вселенную (55 инструментов без EXCLUDE_ASSET_CLASSES)")
    parser.add_argument("--out-dir", type=str, default=str(config.BASE_DIR / "data_history"), help="Папка вывода")
    parser.add_argument("--mt5-path", type=str, default=config.MT5_TERMINAL_PATH, help="Путь к terminal64.exe")
    parser.add_argument("--utc-offset", type=float, default=None, help="Явное фиксированное смещение сервера MT5 в часах (по умолчанию понедельный авто-DST)")
    args = parser.parse_args()

    export_history(
        out_dir=Path(args.out_dir),
        months=args.months,
        terminal_path=args.mt5_path,
        utc_offset_hours=args.utc_offset,
        start_date=args.start_date,
        lookback_buffer_days=args.lookback_buffer_days,
        active_only=args.active_only,
    )


if __name__ == "__main__":
    main()
