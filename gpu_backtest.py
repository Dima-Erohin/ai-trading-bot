"""
GPU Walk-Forward Research Backtester для Kronos Multi-Asset AI Trading Bot
(Forex + Металлы + Индексы, каскад 1h 496->16 + 15m 400->16).

Гарантии честности (ZERO LOOK-AHEAD BIAS):
- На каждой точке принятия решения t (UTC) в модели, ADR, ATR, ADX, RSI и перцентиль
  волатильности подаются СТРОГО свечи с timestamp < t (проверяется runtime assert).
- Симуляция исхода сделки использует СТРОГО будущие 15m свечи с timestamp >= t.
- Консервативная симуляция: спред брокера + проскальзывание, SL проверяется раньше TP
  на одном баре, TTL лимиток 4ч + отмена при >50% ухода к TP, безубыток +1.0R, Time-Exit 16ч.

Запуск на GPU-хосте (одной командой через run_gpu_backtest.sh):
    python gpu_backtest.py --data-dir data_history --top-pct 0.25 --device cuda:0
"""

import argparse
import contextlib
import json
import logging
import math
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

import config
from data_provider import DataProvider
from market_regime import get_market_session, is_tradable_session, get_spread_pips
from utils import sanitize_for_json

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("GPUBacktest")


# ---------------------------------------------------------------------------
# Классификатор рыночного цикла (СТРОГО по историческим данным < t)
# ---------------------------------------------------------------------------

def compute_adx_1h(df_1h: pd.DataFrame, period: int = 14) -> float:
    """Классический Wilder ADX(14) на 1h для определения фазы тренда vs флэта."""
    if df_1h is None or len(df_1h) < period * 2:
        return 0.0
    high = df_1h["high"].astype(np.float64)
    low = df_1h["low"].astype(np.float64)
    close = df_1h["close"].astype(np.float64)

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)

    alpha = 1.0 / period
    atr = tr.ewm(alpha=alpha, adjust=False).mean()
    plus_di = 100.0 * (plus_dm.ewm(alpha=alpha, adjust=False).mean() / (atr + 1e-12))
    minus_di = 100.0 * (minus_dm.ewm(alpha=alpha, adjust=False).mean() / (atr + 1e-12))
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-12)
    adx = float(dx.ewm(alpha=alpha, adjust=False).mean().iloc[-1])
    return round(adx, 2) if math.isfinite(adx) else 0.0


def classify_market_regime(df_1h_hist: pd.DataFrame, decision_time_utc: datetime) -> Dict[str, Any]:
    """
    Определяет «паспорт рыночного цикла» строго по историческим данным до t:
    - trend_regime: STRONG_TREND (ADX >= 25), WEAK_TREND (18..25), RANGE (< 18)
    - vol_regime:   LOW_VOL (<33%), NORMAL_VOL (33..67%), HIGH_VOL (>67%) по перцентилю ATR_1h
    - session:      ASIAN / LONDON / OVERLAP / NEW_YORK
    - month:        YYYY-MM
    """
    adx = compute_adx_1h(df_1h_hist, period=14)
    if adx >= 25.0:
        trend_regime = "STRONG_TREND"
    elif adx >= 18.0:
        trend_regime = "WEAK_TREND"
    else:
        trend_regime = "RANGE"

    # Перцентиль текущего ATR(24) относительно всей видимой истории (~21 день)
    close = df_1h_hist["close"].astype(np.float64)
    prev_close = close.shift(1)
    tr = pd.concat([
        df_1h_hist["high"].astype(np.float64) - df_1h_hist["low"].astype(np.float64),
        (df_1h_hist["high"].astype(np.float64) - prev_close).abs(),
        (df_1h_hist["low"].astype(np.float64) - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr_series = tr.ewm(alpha=1.0 / 24.0, adjust=False).mean().dropna()
    if len(atr_series) >= 48:
        curr_atr = float(atr_series.iloc[-1])
        vol_pct = float((atr_series <= curr_atr).mean() * 100.0)
    else:
        vol_pct = 50.0

    if vol_pct < 33.3:
        vol_regime = "LOW_VOL"
    elif vol_pct <= 66.7:
        vol_regime = "NORMAL_VOL"
    else:
        vol_regime = "HIGH_VOL"

    return {
        "adx_1h": adx,
        "trend_regime": trend_regime,
        "vol_percentile": round(vol_pct, 1),
        "vol_regime": vol_regime,
        "session": get_market_session(decision_time_utc),
        "month": decision_time_utc.strftime("%Y-%m"),
    }


# ---------------------------------------------------------------------------
# Консервативная симуляция сделки на будущих 15m свечах (timestamp >= t)
# ---------------------------------------------------------------------------

def simulate_signal_on_future(
    signal: Dict[str, Any],
    future_15m: pd.DataFrame,
    decision_time_utc: datetime,
    spread_pips: float,
    slippage_pips: float = 0.3,
    limit_ttl_hours: float = config.LIMIT_ORDER_TTL_HOURS,
    limit_cancel_progress_pct: float = config.LIMIT_CANCEL_PROGRESS_PCT,
    breakeven_trigger_r: float = config.BREAKEVEN_TRIGGER_R,
    max_hold_hours: float = config.MAX_HOLD_HOURS,
) -> Optional[Dict[str, Any]]:
    """
    Симулирует исполнение LONG / SHORT / WAIT_PULLBACK строго на будущих 15m свечах (>= t).
    Возвращает словарь завершенной сделки или None, если лимитка не исполнилась.
    """
    action = signal.get("action")
    if action not in ("LONG", "SHORT", "WAIT_PULLBACK"):
        return None
    if signal.get("stop_loss") is None or signal.get("take_profit") is None:
        return None
    if future_15m is None or future_15m.empty:
        return None

    # Строгая проверка отсутствия утечки из прошлого
    first_fut_ts = pd.Timestamp(future_15m["timestamps"].iloc[0])
    dec_naive = pd.Timestamp(decision_time_utc).tz_localize(None) if getattr(decision_time_utc, "tzinfo", None) else pd.Timestamp(decision_time_utc)
    assert first_fut_ts >= dec_naive, f"LOOK-AHEAD VIOLATION: future bar {first_fut_ts} < decision {dec_naive}"

    ticker = signal["ticker"]
    pip = DataProvider.get_pip_size(ticker)
    cost_price = (spread_pips + slippage_pips) * pip

    tp = float(signal["take_profit"])
    sl = float(signal["stop_loss"])
    ref_entry = float(signal["entry_price"])

    if action == "WAIT_PULLBACK":
        direction = "LONG" if tp > ref_entry else "SHORT"
        limit_px = float(signal.get("pullback_entry") or ref_entry)
        ttl_deadline = dec_naive + pd.Timedelta(hours=limit_ttl_hours)
        is_limit = True
    else:
        direction = action
        limit_px = ref_entry
        ttl_deadline = dec_naive
        is_limit = False

    is_long = direction == "LONG"

    # 1. Фаза ожидания лимитки (для WAIT_PULLBACK)
    fill_idx = 0
    if is_limit:
        filled = False
        target_dist = abs(tp - limit_px)
        for i, row in enumerate(future_15m.itertuples(index=False)):
            bar_ts = pd.Timestamp(row.timestamps)
            if bar_ts > ttl_deadline:
                return None  # EXPIRED_TTL
            if is_long and float(row.low) <= limit_px:
                fill_idx = i
                filled = True
                break
            if not is_long and float(row.high) >= limit_px:
                fill_idx = i
                filled = True
                break
            # Отмена, если цена ушла > 50% к TP без нас
            if target_dist > 0:
                prog = (float(row.high) - limit_px) / target_dist if is_long else (limit_px - float(row.low)) / target_dist
                if prog >= limit_cancel_progress_pct:
                    return None  # MISSED_MOVE_50PCT
        if not filled:
            return None
        entry_exec = limit_px + (cost_price if is_long else -cost_price)
        opened_at = pd.Timestamp(future_15m["timestamps"].iloc[fill_idx])
    else:
        # Рыночный вход по open первой будущей 15m свечи + спред и проскальзывание
        first_open = float(future_15m["open"].iloc[0])
        entry_exec = first_open + (cost_price if is_long else -cost_price)
        opened_at = first_fut_ts

    initial_risk = (entry_exec - sl) if is_long else (sl - entry_exec)
    if initial_risk <= 0:
        return None  # Цена уже за стопом на открытии

    current_sl = sl
    be_moved = False
    hold_deadline = opened_at + pd.Timedelta(hours=max_hold_hours)

    exit_price = float(future_15m["close"].iloc[-1])
    exit_reason = "TIME_EXIT"
    closed_at = pd.Timestamp(future_15m["timestamps"].iloc[-1])
    holding_bars = 0

    for j in range(fill_idx, len(future_15m)):
        row = future_15m.iloc[j]
        bar_ts = pd.Timestamp(row["timestamps"])
        holding_bars = j - fill_idx + 1
        hi = float(row["high"])
        lo = float(row["low"])
        cl = float(row["close"])

        # Консервативно: SL проверяем РАНЬШЕ TP на одном баре
        if is_long:
            if lo <= current_sl:
                exit_price = current_sl
                exit_reason = "BREAKEVEN" if be_moved else "SL"
                closed_at = bar_ts
                break
            if hi >= tp:
                exit_price = tp
                exit_reason = "TP"
                closed_at = bar_ts
                break
        else:
            if hi >= current_sl:
                exit_price = current_sl
                exit_reason = "BREAKEVEN" if be_moved else "SL"
                closed_at = bar_ts
                break
            if lo <= tp:
                exit_price = tp
                exit_reason = "TP"
                closed_at = bar_ts
                break

        # Time-Exit по истечении горизонта
        if bar_ts >= hold_deadline:
            exit_price = cl
            exit_reason = "TIME_EXIT"
            closed_at = bar_ts
            break

        # Перевод в безубыток при достижении +1.0R
        if not be_moved:
            fav = (hi - entry_exec) if is_long else (entry_exec - lo)
            if fav >= breakeven_trigger_r * initial_risk:
                current_sl = entry_exec + (spread_pips * pip if is_long else -spread_pips * pip)
                be_moved = True

    pnl_price = (exit_price - entry_exec) if is_long else (entry_exec - exit_price)
    pnl_pips = round(pnl_price / pip, 2)
    pnl_r = round(pnl_price / initial_risk, 4)

    return {
        "decision_time_utc": str(dec_naive),
        "opened_at_utc": str(opened_at),
        "closed_at_utc": str(closed_at),
        "ticker": ticker,
        "symbol": signal.get("symbol", ticker),
        "order_mode": "LIMIT" if is_limit else "MARKET",
        "direction": direction,
        "entry_price": round(entry_exec, 5),
        "stop_loss": round(sl, 5),
        "take_profit": round(tp, 5),
        "exit_price": round(exit_price, 5),
        "exit_reason": exit_reason,
        "breakeven_moved": be_moved,
        "holding_bars_15m": holding_bars,
        "spread_pips": spread_pips,
        "pnl_pips": pnl_pips,
        "pnl_r": pnl_r,
        "confidence_score": signal.get("confidence_score", 0.0),
        "directional_consensus": signal.get("directional_consensus", 0.0),
        "macro_r2": signal.get("macro_r2", 0.0),
        "mae_atr_ratio": signal.get("mae_atr_ratio", 0.0),
        "risk_reward_ratio": signal.get("risk_reward_ratio", 0.0),
    }


# ---------------------------------------------------------------------------
# Агрегация статистики по парам, месяцам и рыночным циклам
# ---------------------------------------------------------------------------

def aggregate_group_stats(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not trades:
        return {
            "trades": 0, "wins": 0, "losses": 0, "win_rate_pct": 0.0,
            "profit_factor": 0.0, "expectancy_r": 0.0, "total_r": 0.0,
            "total_pips": 0.0, "max_dd_r": 0.0, "tp_count": 0, "sl_count": 0,
            "be_count": 0, "time_exit_count": 0,
        }
    rs = [float(t["pnl_r"]) for t in trades]
    pips = [float(t["pnl_pips"]) for t in trades]
    wins = sum(1 for r in rs if r > 0.02)
    losses = sum(1 for r in rs if r < -0.02)
    gross_win = sum(r for r in rs if r > 0)
    gross_loss = abs(sum(r for r in rs if r < 0))
    pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (99.99 if gross_win > 0 else 0.0)

    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for r in rs:
        cum += r
        peak = max(peak, cum)
        max_dd = max(max_dd, peak - cum)

    return {
        "trades": len(trades),
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round(wins / len(trades) * 100.0, 1),
        "profit_factor": pf,
        "expectancy_r": round(float(np.mean(rs)), 3),
        "total_r": round(sum(rs), 2),
        "total_pips": round(sum(pips), 1),
        "max_dd_r": round(max_dd, 2),
        "tp_count": sum(1 for t in trades if t["exit_reason"] == "TP"),
        "sl_count": sum(1 for t in trades if t["exit_reason"] == "SL"),
        "be_count": sum(1 for t in trades if t["exit_reason"] == "BREAKEVEN"),
        "time_exit_count": sum(1 for t in trades if t["exit_reason"] == "TIME_EXIT"),
    }


def build_breakdown_df(trades: List[Dict[str, Any]], group_col: str) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame()
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for t in trades:
        k = str(t.get(group_col, "UNKNOWN"))
        buckets.setdefault(k, []).append(t)
    rows = []
    for k, grp in buckets.items():
        st = aggregate_group_stats(grp)
        rows.append({group_col: k, **st})
    df = pd.DataFrame(rows)
    if group_col == "month":
        df.sort_values("month", inplace=True)
    else:
        df.sort_values(["total_r", "profit_factor"], ascending=[False, False], inplace=True)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Загрузка датасета и основной GPU Walk-Forward цикл
# ---------------------------------------------------------------------------

def load_history_dataset(data_dir: Path) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Dict[str, Dict[str, Any]]]:
    manifest_path = data_dir / "universe_manifest.json"
    meta_by_sym: Dict[str, Dict[str, Any]] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for item in manifest.get("instruments", []):
            meta_by_sym[item["symbol"]] = item

    dir_1h = data_dir / "1h"
    dir_15m = data_dir / "15m"
    data_1h: Dict[str, pd.DataFrame] = {}
    data_15m: Dict[str, pd.DataFrame] = {}

    for csv_1h in sorted(dir_1h.glob("*.csv")):
        sym = csv_1h.stem
        csv_15m = dir_15m / f"{sym}.csv"
        if not csv_15m.is_file():
            continue
        df1 = pd.read_csv(csv_1h)
        df15 = pd.read_csv(csv_15m)
        for idx_df, df in enumerate((df1, df15)):
            df["timestamps"] = pd.to_datetime(df["timestamps"], utc=True).dt.tz_localize(None)
            df = df.sort_values("timestamps").reset_index(drop=True)
            df["volume"] = 0.0
            df["amount"] = 0.0
            for c in ("open", "high", "low", "close", "volume", "amount"):
                df[c] = df[c].astype(np.float64)
            if idx_df == 0:
                df1 = df
            else:
                df15 = df
        data_1h[sym] = df1
        data_15m[sym] = df15
        if sym not in meta_by_sym:
            meta_by_sym[sym] = {
                "symbol": sym,
                "asset_class": "FOREX",
                "spread_pips": get_spread_pips(sym),
            }

    logger.info(f"Загружен датасет из {data_dir}: {len(data_1h)} инструментов (1h + 15m).")
    return data_1h, data_15m, meta_by_sym


class _MockPredictor:
    """Быстрый детерминированный предиктор только для --mock-model самопроверки без GPU."""
    def predict(self, df, x_timestamp, y_timestamp, pred_len, T=0.5, top_k=0, top_p=0.9, sample_count=1, verbose=False, return_samples=False):
        c_hist = df["close"].values.astype(np.float64)
        base = float(c_hist[-1])
        mom = (c_hist[-1] - c_hist[-min(24, len(c_hist))]) / max(base, 1e-12)
        dfs = []
        for s in range(sample_count):
            drift = np.linspace(mom * 0.1, mom * (1.2 + 0.05 * s), pred_len)
            c = base * (1.0 + drift)
            dfs.append(pd.DataFrame({
                "open": c * 0.9999, "high": c * 1.0008, "low": c * 0.9992,
                "close": c, "volume": 0.0, "amount": 0.0,
            }, index=y_timestamp))
        return dfs if return_samples else dfs[0]

    def predict_batch(self, df_list, x_timestamp_list, y_timestamp_list, pred_len, T=0.5, top_k=0, top_p=0.9, sample_count=1, verbose=False, return_samples=False):
        return [
            self.predict(df, x, y, pred_len, T, top_k, top_p, sample_count, verbose, return_samples)
            for df, x, y in zip(df_list, x_timestamp_list, y_timestamp_list)
        ]


def run_gpu_backtest(
    data_dir: Path,
    out_dir: Path,
    device: str = "auto",
    top_pct: float = 0.25,
    scan_hours: Sequence[int] = (0, 6, 8, 12, 14),
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    slippage_pips: float = 0.3,
    max_scans: Optional[int] = None,
    use_amp: bool = True,
    mock_model: bool = False,
    weights_dir: Optional[Path] = None,
    disable_breakeven: bool = False,
) -> Dict[str, Any]:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = out_dir / "checkpoint_trades.jsonl"

    # Поддержка альтернативной папки весов (например weights_finetuned/)
    if weights_dir is not None:
        wdir = Path(weights_dir)
        if (wdir / "Kronos-small").is_dir():
            config.SMALL_MODEL_PATH = str(wdir / "Kronos-small")
        if (wdir / "Kronos-base").is_dir():
            config.BASE_MODEL_PATH = str(wdir / "Kronos-base")
        if (wdir / "Kronos-Tokenizer-base").is_dir():
            config.TOKENIZER_PATH = str(wdir / "Kronos-Tokenizer-base")
        logger.info(f"Используются веса из {wdir} (small={config.SMALL_MODEL_PATH}, base={config.BASE_MODEL_PATH})")

    data_1h, data_15m, meta_by_sym = load_history_dataset(data_dir)
    if not data_1h:
        raise RuntimeError(f"В {data_dir} нет выгруженных 1h+15m CSV файлов. Сначала запустите export_mt5_history.py")

    if device == "auto":
        resolved_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        resolved_device = device

    logger.info(f"Инициализация бэктеста | device={resolved_device} | instruments={len(data_1h)} | top_pct={top_pct:.0%}")

    from screener import Screener
    from analyzer import Analyzer

    if mock_model:
        screener = object.__new__(Screener)
        screener.device = "cpu"
        screener.predictor = _MockPredictor()
        analyzer = object.__new__(Analyzer)
        analyzer.device = "cpu"
        analyzer.predictor = _MockPredictor()
    else:
        screener = Screener(device=resolved_device)
        analyzer = Analyzer(device=resolved_device)

    # Строим единую сетку моментов принятия решения t (UTC)
    all_ts_1h = sorted({
        ts for df in data_1h.values() for ts in df["timestamps"].iloc[config.MACRO_LOOKBACK:].tolist()
    })
    scan_hours_set = set(int(h) for h in scan_hours)
    decision_times: List[pd.Timestamp] = []
    start_bound = pd.Timestamp(start_date) if start_date else None
    end_bound = pd.Timestamp(end_date) if end_date else None

    for ts in all_ts_1h:
        if start_bound is not None and ts < start_bound:
            continue
        if end_bound is not None and ts > end_bound:
            continue
        if ts.hour not in scan_hours_set:
            continue
        ok, _, _ = is_tradable_session(ts.to_pydatetime().replace(tzinfo=timezone.utc), block_weekend=True, block_rollover=True)
        if ok:
            decision_times.append(ts)

    if max_scans is not None and max_scans > 0:
        decision_times = decision_times[:max_scans]

    logger.info(f"Запланировано {len(decision_times)} walk-forward сканов (часы UTC: {sorted(scan_hours_set)}).")

    # Индексируем timestamps для быстрого O(log N) среза через searchsorted (ZERO LOOK-AHEAD)
    ts_arr_1h = {s: df["timestamps"].values for s, df in data_1h.items()}
    ts_arr_15m = {s: df["timestamps"].values for s, df in data_15m.items()}

    # Настройка GPU mixed precision (bf16 на Ampere+, fp16 на Turing/Volta)
    amp_ctx = contextlib.nullcontext()
    if use_amp and resolved_device.startswith("cuda") and torch.cuda.is_available():
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype)
        logger.info(f"Включен GPU autocast ({amp_dtype}).")

    all_trades: List[Dict[str, Any]] = []
    # Загрузка существующего чекпоинта (если перезапуск)
    done_slots = set()
    if ckpt_file.is_file():
        for line in ckpt_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                all_trades.append(rec)
                done_slots.add(rec["decision_time_utc"])
        logger.info(f"Восстановлено {len(all_trades)} сделок из чекпоинта ({len(done_slots)} слотов).")

    for step_idx, t_dec in enumerate(decision_times, 1):
        t_str = str(t_dec)
        if t_str in done_slots:
            continue
        t_np = np.datetime64(t_dec)

        # 1. СТРОГИЙ КАУЗАЛЬНЫЙ СРЕЗ 1h (< t_dec)
        slice_1h: Dict[str, pd.DataFrame] = {}
        for sym, df1 in data_1h.items():
            pos = int(np.searchsorted(ts_arr_1h[sym], t_np, side="left"))  # строго < t_dec
            if pos >= config.MACRO_LOOKBACK:
                sub = df1.iloc[pos - config.MACRO_LOOKBACK : pos].reset_index(drop=True)
                assert sub["timestamps"].iloc[-1] < t_dec, f"LOOK-AHEAD BUG 1h on {sym}"
                slice_1h[sym] = sub

        if not slice_1h:
            continue

        top_n = max(1, int(round(len(slice_1h) * top_pct)))

        with amp_ctx:
            top_candidates = screener.screen_pairs(pairs_data_1h=slice_1h, top_n=top_n)
            if not top_candidates:
                continue

            # 2. СТРОГИЙ КАУЗАЛЬНЫЙ СРЕЗ 15m (< t_dec) только для ТОП-N (20-25%)
            slice_15m: Dict[str, pd.DataFrame] = {}
            for cand in top_candidates:
                sym = cand["ticker"]
                df15 = data_15m.get(sym)
                if df15 is None:
                    continue
                pos15 = int(np.searchsorted(ts_arr_15m[sym], t_np, side="left"))  # строго < t_dec
                if pos15 >= config.MICRO_LOOKBACK:
                    sub15 = df15.iloc[pos15 - config.MICRO_LOOKBACK : pos15].reset_index(drop=True)
                    assert sub15["timestamps"].iloc[-1] < t_dec, f"LOOK-AHEAD BUG 15m on {sym}"
                    slice_15m[sym] = sub15

            signals = analyzer.analyze_candidates(
                top_candidates=top_candidates,
                pairs_data_1h=slice_1h,
                pairs_data_5m=slice_15m,
            )

        # 3. Симуляция сделок на СТРОГО будущих 15m свечах (>= t_dec)
        t_utc = t_dec.to_pydatetime().replace(tzinfo=timezone.utc)
        hold_bars = int((config.MAX_HOLD_HOURS + config.LIMIT_ORDER_TTL_HOURS + 2) * 4)

        step_trades: List[Dict[str, Any]] = []
        for sig in signals:
            if sig["action"] not in ("LONG", "SHORT", "WAIT_PULLBACK"):
                continue
            sym = sig["ticker"]
            df15 = data_15m.get(sym)
            if df15 is None:
                continue
            fut_pos = int(np.searchsorted(ts_arr_15m[sym], t_np, side="left"))  # строго >= t_dec
            fut_15m = df15.iloc[fut_pos : fut_pos + hold_bars].reset_index(drop=True)
            if fut_15m.empty:
                continue

            sym_meta = meta_by_sym.get(sym, {})
            sp_pips = float(sym_meta.get("spread_pips", get_spread_pips(sym)))

            trade = simulate_signal_on_future(
                signal=sig,
                future_15m=fut_15m,
                decision_time_utc=t_utc,
                spread_pips=sp_pips,
                slippage_pips=slippage_pips,
                breakeven_trigger_r=(9999.0 if disable_breakeven else config.BREAKEVEN_TRIGGER_R),
            )
            if trade is not None:
                regime = classify_market_regime(slice_1h[sym], t_utc)
                trade.update(regime)
                trade["asset_class"] = sym_meta.get("asset_class", "UNKNOWN")
                step_trades.append(trade)
                all_trades.append(trade)

        if step_trades:
            with open(ckpt_file, "a", encoding="utf-8") as cf:
                for tr in step_trades:
                    cf.write(json.dumps(sanitize_for_json(tr), ensure_ascii=False) + "\n")

        if step_idx % 10 == 0 or step_idx == len(decision_times):
            st_now = aggregate_group_stats(all_trades)
            logger.info(
                f"Прогресс [{step_idx}/{len(decision_times)}] ({t_str}) | "
                f"Сделок: {st_now['trades']} | WinRate: {st_now['win_rate_pct']}% | "
                f"PF: {st_now['profit_factor']} | Total R: {st_now['total_r']:+.2f}R"
            )

    # 4. Итоговые аналитические таблицы
    overall = aggregate_group_stats(all_trades)
    df_trades = pd.DataFrame(all_trades)
    df_by_symbol = build_breakdown_df(all_trades, "symbol")
    df_by_month = build_breakdown_df(all_trades, "month")
    df_by_trend = build_breakdown_df(all_trades, "trend_regime")
    df_by_vol = build_breakdown_df(all_trades, "vol_regime")
    df_by_session = build_breakdown_df(all_trades, "session")
    df_by_class = build_breakdown_df(all_trades, "asset_class")

    if not df_trades.empty:
        df_trades.to_csv(out_dir / "trades.csv", index=False)
        df_by_symbol.to_csv(out_dir / "by_symbol.csv", index=False)
        df_by_month.to_csv(out_dir / "by_month.csv", index=False)
        pd.concat([
            df_by_trend.assign(dimension="trend_regime").rename(columns={"trend_regime": "bucket"}),
            df_by_vol.assign(dimension="vol_regime").rename(columns={"vol_regime": "bucket"}),
            df_by_session.assign(dimension="session").rename(columns={"session": "bucket"}),
            df_by_class.assign(dimension="asset_class").rename(columns={"asset_class": "bucket"}),
        ], ignore_index=True).to_csv(out_dir / "by_regime.csv", index=False)

    elapsed = round(time.time() - t_start, 2)
    summary = sanitize_for_json({
        "elapsed_seconds": elapsed,
        "device": resolved_device,
        "instruments_count": len(data_1h),
        "top_pct": top_pct,
        "scans_executed": len(decision_times),
        "overall": overall,
        "by_month": df_by_month.to_dict(orient="records") if not df_by_month.empty else [],
        "top_symbols": df_by_symbol.head(20).to_dict(orient="records") if not df_by_symbol.empty else [],
        "by_trend_regime": df_by_trend.to_dict(orient="records") if not df_by_trend.empty else [],
        "by_vol_regime": df_by_vol.to_dict(orient="records") if not df_by_vol.empty else [],
        "by_session": df_by_session.to_dict(orient="records") if not df_by_session.empty else [],
        "by_asset_class": df_by_class.to_dict(orient="records") if not df_by_class.empty else [],
    })
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 100)
    print(f"GPU WALK-FORWARD BACKTEST COMPLETE ({elapsed}s) | Device: {resolved_device} | Instruments: {len(data_1h)}")
    print(
        f"OVERALL: Trades={overall['trades']} | WinRate={overall['win_rate_pct']}% | "
        f"PF={overall['profit_factor']} | Exp={overall['expectancy_r']:+.3f}R | "
        f"Total={overall['total_r']:+.2f}R ({overall['total_pips']:+.1f}p) | MaxDD={overall['max_dd_r']:.2f}R"
    )
    print("-" * 100)
    if not df_by_month.empty:
        print("\n>>> ПОМЕСЯЧНАЯ ДИНАМИКА (Concept Drift Check):")
        print(df_by_month.to_string(index=False))
    if not df_by_symbol.empty:
        print("\n>>> ТОП-15 ЛУЧШИХ ИНСТРУМЕНТОВ:")
        print(df_by_symbol.head(15).to_string(index=False))
    if not df_by_trend.empty:
        print("\n>>> ПО ФАЗАМ РЫНКА (ADX Trend Regime):")
        print(df_by_trend.to_string(index=False))
    if not df_by_class.empty:
        print("\n>>> ПО КЛАССАМ АКТИВОВ (Forex / Metals / Indices):")
        print(df_by_class.to_string(index=False))
    print(f"\nПолные отчеты сохранены в: {out_dir}")
    print("=" * 100 + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Zero-Lookahead GPU Walk-Forward Research Backtester")
    parser.add_argument("--data-dir", type=str, default=str(config.BASE_DIR / "data_history"))
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto", help="auto, cuda:0, cpu")
    parser.add_argument("--top-pct", type=float, default=0.25, help="Доля инструментов для Kronos-base (0.20..0.25)")
    parser.add_argument("--scan-hours", type=str, default="0,6,8,12,14", help="Часы UTC для сканов (через запятую)")
    parser.add_argument("--start-date", type=str, default=None, help="Начало теста YYYY-MM-DD (например после даты обучения)")
    parser.add_argument("--end-date", type=str, default=None, help="Конец теста YYYY-MM-DD")
    parser.add_argument("--slippage-pips", type=float, default=0.3)
    parser.add_argument("--max-scans", type=int, default=None, help="Ограничить число сканов (для быстрого теста)")
    parser.add_argument("--no-amp", action="store_true", help="Отключить GPU bfloat16/float16 autocast")
    parser.add_argument("--mock-model", action="store_true", help="Самопроверка конвейера без загрузки весов Kronos")
    parser.add_argument("--weights-dir", type=str, default=None, help="Папка с весами (например weights_finetuned)")
    parser.add_argument("--no-breakeven", action="store_true", help="Отключить перенос SL в безубыток (+1R)")
    args = parser.parse_args()

    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else (config.REPORTS_DIR / f"gpu_backtest_{ts_tag}")
    hours = [int(h.strip()) for h in args.scan_hours.split(",") if h.strip()]

    run_gpu_backtest(
        data_dir=Path(args.data_dir),
        out_dir=out_dir,
        device=args.device,
        top_pct=args.top_pct,
        scan_hours=hours,
        start_date=args.start_date,
        end_date=args.end_date,
        slippage_pips=args.slippage_pips,
        max_scans=args.max_scans,
        use_amp=not args.no_amp,
        mock_model=args.mock_model,
        weights_dir=Path(args.weights_dir) if args.weights_dir else None,
        disable_breakeven=args.no_breakeven,
    )


if __name__ == "__main__":
    main()
