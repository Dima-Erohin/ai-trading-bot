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
import hashlib
import json
import logging
import math
import subprocess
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
from market_regime import (
    compute_trading_hours_between,
    get_market_session,
    get_spread_pips,
    is_tradable_session,
    strip_broker_suffix,
)
from risk_manager import RiskManager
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

def resolve_instrument_spread_pips(sym: str, sym_meta: Optional[Dict[str, Any]] = None) -> float:
    """
    Возвращает фактический спред инструмента из манифеста (raw_spread_pips / spread_pips)
    без искусственного коридора 0.5x..2.0x. Откат на табличный SPREAD_PIPS допускается
    ТОЛЬКО если фактический спред отсутствует или <= 0.
    """
    meta = sym_meta or {}
    for key in ("raw_spread_pips", "spread_pips"):
        val = meta.get(key)
        if val is not None:
            try:
                fval = float(val)
                if math.isfinite(fval) and fval > 0.0:
                    return fval
            except (TypeError, ValueError):
                pass
    return float(get_spread_pips(sym))


def simulate_signal_on_future(
    signal: Dict[str, Any],
    future_15m: pd.DataFrame,
    decision_time_utc: datetime,
    spread_pips: float,
    slippage_pips: float = 0.3,
    commission_r: float = 0.0,
    limit_ttl_hours: float = config.LIMIT_ORDER_TTL_HOURS,
    limit_cancel_progress_pct: float = config.LIMIT_CANCEL_PROGRESS_PCT,
    breakeven_trigger_r: float = config.BREAKEVEN_TRIGGER_R,
    max_hold_hours: float = config.MAX_HOLD_HOURS,
    swap_r_per_day: float = 0.0,
    point: Optional[float] = None,
    return_unfilled: bool = False,
    max_spread_to_sl_ratio: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """
    Консервативная симуляция LONG / SHORT / WAIT_PULLBACK на будущих 15m Bid-свечах (>= t):
    - Плановый initial_risk = |ref_entry - sl| (исключает гэп-искажения R до +7.16R).
    - SHORT SL/TP и BUY LIMIT учитывают Ask = Bid + spread.
    - Без внутрибарного lookahead на баре исполнения лимитки (j == fill_idx: только консервативный SL).
    - Гэпы через SL исполняются с реальным проскальзыванием (open бара), а не по номинальному SL.
    - Time-Exit и TTL считаются в торговых часах; обрезка в конце истории помечается END_OF_DATA.
    - Breakeven переводит SL в истинный 0R безубыток (без фантомной прибыли +spread).
    """
    action = signal.get("action")
    if action not in ("LONG", "SHORT", "WAIT_PULLBACK"):
        return None
    if signal.get("stop_loss") is None or signal.get("take_profit") is None:
        return None
    if future_15m is None or future_15m.empty:
        return None

    first_fut_ts = pd.Timestamp(future_15m["timestamps"].iloc[0])
    dec_naive = pd.Timestamp(decision_time_utc).tz_localize(None) if getattr(decision_time_utc, "tzinfo", None) else pd.Timestamp(decision_time_utc)
    assert first_fut_ts >= dec_naive, f"LOOK-AHEAD VIOLATION: future bar {first_fut_ts} < decision {dec_naive}"

    # Не перепрыгиваем закрытую ночную/клиринговую сессию на 1–9 часов вперёд для рыночного входа
    if action in ("LONG", "SHORT") and (first_fut_ts - dec_naive) > pd.Timedelta(minutes=30):
        return None

    ticker = signal["ticker"]
    pip = DataProvider.get_pip_size(ticker)
    base_spread_price = max(0.0, float(spread_pips)) * pip
    slip_price = max(0.0, float(slippage_pips)) * pip

    pt = 0.0
    if point is not None:
        try:
            fpt = float(point)
            if math.isfinite(fpt) and fpt > 0.0:
                pt = fpt
        except (TypeError, ValueError):
            pt = 0.0
    has_bar_spread = (pt > 0.0) and ("spread" in future_15m.columns)
    bar_spread_arr = (
        pd.to_numeric(future_15m["spread"], errors="coerce").to_numpy(dtype=np.float64)
        if has_bar_spread
        else None
    )

    def _get_bar_spread_price(bar_idx: int) -> float:
        if bar_spread_arr is not None and 0 <= bar_idx < len(bar_spread_arr):
            v = float(bar_spread_arr[bar_idx])
            if math.isfinite(v) and v > 0.0:
                return v * pt
        return base_spread_price

    entry_bar_spread = _get_bar_spread_price(0)

    tp = float(signal["take_profit"])
    sl = float(signal["stop_loss"])
    ref_entry = float(signal["entry_price"])

    if action == "WAIT_PULLBACK":
        direction = "LONG" if tp > ref_entry else "SHORT"
        limit_px = float(signal.get("pullback_entry") or ref_entry)
        is_limit = True
    else:
        direction = action
        limit_px = ref_entry
        is_limit = False

    is_long = direction == "LONG"
    planned_entry = limit_px if is_limit else ref_entry
    planned_risk = (planned_entry - sl) if is_long else (sl - planned_entry)
    if planned_risk <= 1e-12:
        return None
    if max_spread_to_sl_ratio is not None and float(max_spread_to_sl_ratio) > 0.0:
        if (entry_bar_spread / planned_risk) > float(max_spread_to_sl_ratio) + 1e-9:
            return None
    if is_limit:
        if is_long and not (sl < limit_px < tp):
            return None
        if (not is_long) and (not (tp < limit_px < sl) or planned_risk <= entry_bar_spread + 1e-12):
            return None

    # 1. Фаза ожидания лимитки (для WAIT_PULLBACK)
    fill_idx = 0
    if is_limit:
        filled = False
        unfilled_reason = "UNFILLED_END_OF_DATA"
        unfilled_ts: Optional[pd.Timestamp] = None
        # Прогресс 50% к TP считается от рыночной цены момента сигнала ref_entry (как в TradeManager)
        target_dist = (tp - ref_entry) if is_long else (ref_entry - tp)
        for i, row in enumerate(future_15m.itertuples(index=False)):
            bar_ts = pd.Timestamp(row.timestamps)
            if compute_trading_hours_between(dec_naive.to_pydatetime(), bar_ts.to_pydatetime()) >= limit_ttl_hours:
                unfilled_reason = "EXPIRED_TTL"
                unfilled_ts = bar_ts
                break

            bar_open = float(row.open)
            bar_hi = float(row.high)
            bar_lo = float(row.low)
            bar_sp = _get_bar_spread_price(i)

            # Сначала проверяем, не открылся ли бар уже за порогом 50% ухода к TP
            if target_dist > 1e-12:
                open_prog = ((bar_open - ref_entry) / target_dist) if is_long else ((ref_entry - (bar_open + bar_sp)) / target_dist)
                if open_prog >= limit_cancel_progress_pct:
                    unfilled_reason = "MISSED_MOVE_50PCT"
                    unfilled_ts = bar_ts
                    break

            # BUY LIMIT исполняется по Ask_low = Bid_low + spread <= limit_px; SELL LIMIT — по Bid_high >= limit_px
            if is_long and (bar_lo + bar_sp) <= limit_px:
                fill_idx = i
                filled = True
                break
            if (not is_long) and bar_hi >= limit_px:
                fill_idx = i
                filled = True
                break

            if target_dist > 1e-12:
                prog = ((bar_hi - ref_entry) / target_dist) if is_long else ((ref_entry - (bar_lo + bar_sp)) / target_dist)
                if prog >= limit_cancel_progress_pct:
                    unfilled_reason = "MISSED_MOVE_50PCT"
                    unfilled_ts = bar_ts + pd.Timedelta(minutes=15)
                    break
        if not filled:
            if not return_unfilled:
                return None
            if unfilled_ts is None:
                unfilled_ts = pd.Timestamp(future_15m["timestamps"].iloc[-1]) + pd.Timedelta(minutes=15)
            return {
                "is_filled": False,
                "status": "PENDING",
                "decision_time_utc": str(dec_naive),
                "opened_at_utc": None,
                "closed_at_utc": str(unfilled_ts),
                "expires_at_utc": str(unfilled_ts),
                "ticker": ticker,
                "symbol": signal.get("symbol", ticker),
                "order_mode": "LIMIT",
                "direction": direction,
                "entry_price": round(limit_px, 5),
                "stop_loss": round(sl, 5),
                "take_profit": round(tp, 5),
                "exit_price": None,
                "exit_reason": unfilled_reason,
                "breakeven_moved": False,
                "holding_bars_15m": 0,
                "risk_pips": round(planned_risk / pip, 2),
                "spread_pips": round(entry_bar_spread / pip, 4),
                "slippage_pips": round(max(0.0, float(slippage_pips)), 4),
                "commission_r": 0.0,
                "swap_r": 0.0,
                "overnight_days": 0,
                "pnl_pips": 0.0,
                "pnl_r": 0.0,
                "confidence_score": signal.get("confidence_score", 0.0),
                "directional_consensus": signal.get("directional_consensus", 0.0),
                "macro_r2": signal.get("macro_r2", 0.0),
                "mae_atr_ratio": signal.get("mae_atr_ratio", 0.0),
                "risk_reward_ratio": signal.get("risk_reward_ratio", 0.0),
            }
        # Лимитный ордер исполняется по цене не хуже limit_px (Ask для LONG, Bid для SHORT)
        entry_exec = limit_px
        opened_at = pd.Timestamp(future_15m["timestamps"].iloc[fill_idx])
        effective_entry_spread = _get_bar_spread_price(fill_idx)
    else:
        # Рыночный вход по open первой будущей 15m Bid-свечи:
        # LONG покупает по Ask = open + spread + slip; SHORT продаёт по Bid = open - slip
        first_open = float(future_15m["open"].iloc[0])
        effective_entry_spread = entry_bar_spread
        entry_exec = (first_open + effective_entry_spread + slip_price) if is_long else (first_open - slip_price)
        opened_at = first_fut_ts

        # Отклоняем вход, если гэп на открытии уже пробил SL или раздул дистанцию до SL > 1.35x
        actual_sl_dist = (entry_exec - sl) if is_long else (sl - entry_exec)
        if actual_sl_dist <= 0.0 or actual_sl_dist > planned_risk * float(getattr(config, "MAX_LOT_RISK_OVERSHOOT", 1.35)):
            return None

    # База риска 1.0R фиксируется по плановой дистанции (как в RiskManager при расчёте лота!)
    initial_risk = planned_risk
    current_sl = sl
    be_moved = False

    # По умолчанию, если история оборвалась до истечения max_hold_hours — это END_OF_DATA, а не TIME_EXIT
    last_row = future_15m.iloc[-1]
    last_bar_sp = _get_bar_spread_price(len(future_15m) - 1)
    exit_price = float(last_row["close"]) if is_long else (float(last_row["close"]) + last_bar_sp)
    exit_reason = "END_OF_DATA"
    closed_at = pd.Timestamp(last_row["timestamps"]) + pd.Timedelta(minutes=15)
    holding_bars = len(future_15m) - fill_idx

    for j in range(fill_idx, len(future_15m)):
        row = future_15m.iloc[j]
        bar_ts = pd.Timestamp(row["timestamps"])
        bar_end_ts = bar_ts + pd.Timedelta(minutes=15)
        holding_bars = j - fill_idx + 1
        op = float(row["open"])
        hi = float(row["high"])
        lo = float(row["low"])
        cl = float(row["close"])
        bar_sp = _get_bar_spread_price(j)
        is_limit_fill_bar = is_limit and (j == fill_idx)

        # Консервативно: SL проверяется РАНЬШЕ TP (с учётом Ask для SHORT и гэпа через SL!).
        # Внутрибарное закрытие на M15-свече становится известно портфелю строго в bar_ts + 15m;
        # исключение — только пробой уровня уже на Open самой свечи (bar_ts).
        if is_long:
            if not is_limit_fill_bar and op <= current_sl:
                exit_price = op - slip_price
                exit_reason = "BREAKEVEN" if be_moved else "SL"
                closed_at = bar_ts
                break
            if lo <= current_sl:
                exit_price = current_sl - slip_price
                exit_reason = "BREAKEVEN" if be_moved else "SL"
                closed_at = bar_end_ts
                break
            if not is_limit_fill_bar and op >= tp:
                exit_price = tp
                exit_reason = "TP"
                closed_at = bar_ts
                break
            if not is_limit_fill_bar and hi >= tp:
                exit_price = tp
                exit_reason = "TP"
                closed_at = bar_end_ts
                break
        else:
            # SHORT закрывается по Ask = Bid + spread
            ask_op = op + bar_sp
            ask_hi = hi + bar_sp
            ask_lo = lo + bar_sp
            if not is_limit_fill_bar and ask_op >= current_sl:
                exit_price = ask_op + slip_price
                exit_reason = "BREAKEVEN" if be_moved else "SL"
                closed_at = bar_ts
                break
            if ask_hi >= current_sl:
                exit_price = current_sl + slip_price
                exit_reason = "BREAKEVEN" if be_moved else "SL"
                closed_at = bar_end_ts
                break
            if not is_limit_fill_bar and ask_op <= tp:
                exit_price = tp
                exit_reason = "TP"
                closed_at = bar_ts
                break
            if not is_limit_fill_bar and ask_lo <= tp:
                exit_price = tp
                exit_reason = "TP"
                closed_at = bar_end_ts
                break

        # Time-Exit по истечении max_hold_hours ТОРГОВЫХ часов (исполняется по close бара -> bar_end_ts)
        if compute_trading_hours_between(opened_at.to_pydatetime(), bar_ts.to_pydatetime()) >= max_hold_hours:
            exit_price = (cl - slip_price) if is_long else (cl + bar_sp + slip_price)
            exit_reason = "TIME_EXIT"
            closed_at = bar_end_ts
            break

        # Перевод в безубыток при достижении +1.0R (строго ПОСЛЕ бара заполнения лимитки — без внутрибарного lookahead!)
        if not be_moved and not is_limit_fill_bar:
            fav = (hi - entry_exec) if is_long else (entry_exec - (lo + bar_sp))
            if fav >= breakeven_trigger_r * initial_risk:
                # Истинный 0R безубыток: LONG закрывается по Bid=entry_exec, SHORT по Ask=entry_exec
                candidate_be = entry_exec
                if (is_long and current_sl < candidate_be < tp) or ((not is_long) and tp < candidate_be < current_sl):
                    current_sl = candidate_be
                    be_moved = True

    overnight_days = max(0, (closed_at.date() - opened_at.date()).days)
    comm_cost_r = float(commission_r)
    swap_cost_r = float(swap_r_per_day) * overnight_days
    pnl_price = (exit_price - entry_exec) if is_long else (entry_exec - exit_price)
    pnl_pips = round(pnl_price / pip, 2)
    pnl_r = round((pnl_price / initial_risk) - comm_cost_r - swap_cost_r, 4)

    return {
        "is_filled": True,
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
        "risk_pips": round(initial_risk / pip, 2),
        "spread_pips": round(effective_entry_spread / pip, 4),
        "slippage_pips": round(max(0.0, float(slippage_pips)), 4),
        "commission_r": round(comm_cost_r, 4),
        "swap_r": round(swap_cost_r, 4),
        "overnight_days": int(overnight_days),
        "pnl_pips": pnl_pips,
        "pnl_r": pnl_r,
        "confidence_score": signal.get("confidence_score", 0.0),
        "directional_consensus": signal.get("directional_consensus", 0.0),
        "macro_r2": signal.get("macro_r2", 0.0),
        "mae_atr_ratio": signal.get("mae_atr_ratio", 0.0),
        "risk_reward_ratio": signal.get("risk_reward_ratio", 0.0),
    }


# ---------------------------------------------------------------------------
# Каузальный портфельный движок бэктеста (паритет с Live / TradeManager)
# ---------------------------------------------------------------------------

def _to_naive_ts(dt: Any) -> pd.Timestamp:
    ts = pd.Timestamp(dt)
    if ts.tzinfo is not None:
        return ts.tz_convert("UTC").tz_localize(None)
    return ts


class BacktestPortfolioEngine:
    """
    Каузальный портфельный движок риск-менеджмента для walk-forward бэктеста.
    - Учитывает открытые позиции И ожидающие LIMIT-ордера (включая неисполненные до TTL/отмены).
    - Завершает позиции строго в момент, когда закрытие становится известно портфелю (closed_at_utc <= t_dec).
    """

    def __init__(
        self,
        max_open_positions: int = config.MAX_OPEN_POSITIONS,
        risk_per_trade_pct: float = config.RISK_PER_TRADE_PCT,
        max_total_open_risk_pct: float = config.MAX_TOTAL_OPEN_RISK_PCT,
        daily_max_loss_pct: float = config.DAILY_MAX_LOSS_PCT,
        max_consecutive_losses: int = config.MAX_CONSECUTIVE_LOSSES,
        risk_mgr: Optional[RiskManager] = None,
        enable_open_risk: bool = True,
        enable_equity_kill_switch: bool = True,
        enable_reversal: bool = True,
        reversal_consensus_threshold: float = config.REVERSAL_CONSENSUS_THRESHOLD,
        news_filter: Optional[Any] = None,
        enable_news_filter: Optional[bool] = None,
        news_block_before_hours: float = config.NEWS_BLOCK_BEFORE_HOURS,
        news_block_after_hours: float = config.NEWS_BLOCK_AFTER_HOURS,
    ):
        self.max_open_positions = int(max_open_positions)
        self.risk_per_trade_pct = float(risk_per_trade_pct)
        self.max_total_open_risk_pct = float(max_total_open_risk_pct)
        self.daily_max_loss_pct = float(daily_max_loss_pct)
        self.max_consecutive_losses = int(max_consecutive_losses)
        self.risk_mgr = risk_mgr if risk_mgr is not None else RiskManager()

        self.enable_open_risk = bool(enable_open_risk)
        self.enable_equity_kill_switch = bool(enable_equity_kill_switch)
        self.enable_reversal = bool(enable_reversal)
        self.reversal_consensus_threshold = float(reversal_consensus_threshold)
        self.news_filter = news_filter
        self.enable_news_filter = (news_filter is not None) if enable_news_filter is None else bool(enable_news_filter)
        self.news_block_before_hours = float(news_block_before_hours)
        self.news_block_after_hours = float(news_block_after_hours)

        self.active_sim_trades: List[Dict[str, Any]] = []
        self.closed_trades: List[Dict[str, Any]] = []
        self.candidate_audit: List[Dict[str, Any]] = []
        self.daily_pnl_r: Dict[str, float] = {}
        self.consec_losses_by_day: Dict[str, int] = {}
        self.kill_switch_dates: set = set()
        self.daily_start_equity: Dict[str, float] = {}

    @staticmethod
    def _normalize_rejection_reason(raw_reason: str) -> str:
        text = str(raw_reason or "").strip()
        if not text:
            return "REJECTED"
        up = text.upper()
        if up == "DAILY_KILL_SWITCH" or "KILL_SWITCH" in up:
            return "EQUITY_KILL_SWITCH"
        if up == "DUPLICATE_TICKER" or up == "DUPLICATE_SYMBOL":
            return "DUPLICATE_SYMBOL"
        if up.startswith("NEWS_BLOCKED"):
            return "NEWS_BLOCKED"
        if up == "SIMULATION_REJECTED":
            return "INVALID_GEOMETRY"
        if "ВАЛЮТ" in up or "КОРРЕЛЯЦ" in up or "CURRENCY_CORRELATION" in up or "CORRELAT" in up:
            return "CURRENCY_CORRELATION"
        if up in (
            "MAX_OPEN_POSITIONS",
            "MAX_TOTAL_OPEN_RISK",
            "DAILY_MAX_LOSS",
            "MAX_CONSECUTIVE_LOSSES",
            "INVALID_GEOMETRY",
            "ADX_TOO_HIGH",
            "SL_ATR_TOO_TIGHT",
            "SL_ATR_TOO_WIDE",
            "SPREAD_TO_SL_TOO_HIGH",
            "LIVE_SPREAD_TO_SL_TOO_HIGH",
            "SCREENER_RANK_TOO_LOW",
        ):
            return up
        return up

    @staticmethod
    def _infer_signal_direction(signal: Dict[str, Any]) -> str:
        action = str(signal.get("action", "")).strip().upper()
        if action in ("LONG", "SHORT"):
            return action
        tp_val = signal.get("take_profit")
        ep_val = signal.get("entry_price")
        if tp_val is not None and ep_val is not None:
            try:
                return "LONG" if float(tp_val) > float(ep_val) else "SHORT"
            except (TypeError, ValueError):
                pass
        return ""

    def record_candidate_audit(
        self,
        *,
        signal: Dict[str, Any],
        decision_time_utc: Any,
        decision: str,
        rejection_reason: str = "",
        detail: str = "",
    ) -> Dict[str, Any]:
        """Записывает кандидата, дошедшего до портфельного фильтра, с итоговым решением и причиной (T31)."""
        t_naive = _to_naive_ts(decision_time_utc)
        t_iso = t_naive.to_pydatetime().replace(tzinfo=timezone.utc).isoformat()
        action = str(signal.get("action", "")).strip().upper()
        direction = self._infer_signal_direction(signal)
        raw_rank = signal.get("screener_rank", signal.get("rank"))
        rank_val = int(raw_rank) if raw_rank is not None else None
        rrr_raw = (
            signal.get("pullback_rrr")
            if action == "WAIT_PULLBACK" and signal.get("pullback_rrr") is not None
            else signal.get("risk_reward_ratio")
        )
        norm_reason = self._normalize_rejection_reason(rejection_reason) if decision == "REJECTED" else ""
        rec = sanitize_for_json({
            "decision_ts_utc": t_iso,
            "ticker": str(signal.get("ticker", "")),
            "symbol": str(signal.get("symbol") or signal.get("ticker", "")),
            "screener_rank": rank_val,
            "action": action,
            "direction": direction,
            "confidence_score": float(signal.get("confidence_score", 0.0) or 0.0),
            "rrr": float(rrr_raw or 0.0),
            "decision": str(decision).upper(),
            "rejection_reason": norm_reason,
            "rejection_detail": str(detail or rejection_reason or "") if decision == "REJECTED" else "",
        })
        self.candidate_audit.append(rec)
        return rec

    def to_checkpoint_state(self) -> Dict[str, Any]:
        """Сериализует полное состояние портфеля (активные позиции, лимитки, дневное состояние)."""
        return sanitize_for_json({
            "active_sim_trades": list(self.active_sim_trades),
            "daily_pnl_r": dict(self.daily_pnl_r),
            "consec_losses_by_day": dict(self.consec_losses_by_day),
            "kill_switch_dates": sorted(self.kill_switch_dates),
            "daily_start_equity": dict(self.daily_start_equity),
        })

    def load_checkpoint_state(self, state: Optional[Dict[str, Any]]) -> None:
        """Восстанавливает полное состояние портфеля из чекпоинта без обнуления активных позиций/лимиток."""
        if not isinstance(state, dict):
            return
        self.active_sim_trades = [dict(tr) for tr in state.get("active_sim_trades", []) if isinstance(tr, dict)]
        self.daily_pnl_r = {str(k): float(v) for k, v in (state.get("daily_pnl_r") or {}).items()}
        self.consec_losses_by_day = {str(k): int(v) for k, v in (state.get("consec_losses_by_day") or {}).items()}
        self.kill_switch_dates = {str(d) for d in (state.get("kill_switch_dates") or [])}
        self.daily_start_equity = {str(k): float(v) for k, v in (state.get("daily_start_equity") or {}).items()}

    def _record_closed_trade(self, tr: Dict[str, Any]) -> None:
        self.closed_trades.append(tr)
        c_day = _to_naive_ts(tr["closed_at_utc"]).strftime("%Y-%m-%d")
        r_val = float(tr["pnl_r"])
        self.daily_pnl_r[c_day] = self.daily_pnl_r.get(c_day, 0.0) + r_val
        if r_val < -0.05:
            self.consec_losses_by_day[c_day] = self.consec_losses_by_day.get(c_day, 0) + 1
        elif r_val > 0.05:
            self.consec_losses_by_day[c_day] = 0

    @staticmethod
    def _lookup_mark_price(
        ticker: str,
        mark_prices: Optional[Dict[str, Any]],
    ) -> Optional[Tuple[float, float]]:
        """Возвращает (bid, spread_price) для инструмента из словаря mark_prices."""
        if not mark_prices:
            return None
        candidates = (ticker, strip_broker_suffix(ticker))
        for key in candidates:
            if key in mark_prices and mark_prices[key] is not None:
                val = mark_prices[key]
                if isinstance(val, (tuple, list)) and len(val) >= 2:
                    return float(val[0]), max(0.0, float(val[1]))
                if isinstance(val, dict):
                    return float(val["bid"]), max(0.0, float(val.get("spread_price", 0.0)))
                return float(val), 0.0
        return None

    def _compute_floating_pnl_pct(
        self,
        t_naive: pd.Timestamp,
        mark_prices: Optional[Dict[str, Any]],
    ) -> float:
        """Вычисляет суммарный плавающий PnL (%) всех открытых на момент t_naive позиций."""
        if not mark_prices:
            return 0.0
        open_pos, _ = self._split_active_at(t_naive)
        total_floating_pct = 0.0
        for tr in open_pos:
            mp = self._lookup_mark_price(tr["ticker"], mark_prices)
            if mp is None:
                continue
            bid, sp_price = mp
            entry_px = float(tr["entry_price"])
            sl_px = float(tr["stop_loss"])
            pip = DataProvider.get_pip_size(tr["ticker"])
            risk_pips = float(tr.get("risk_pips", 0.0) or 0.0)
            init_risk = (risk_pips * pip) if risk_pips > 1e-9 else abs(entry_px - sl_px)
            if init_risk <= 1e-12:
                continue
            is_long = tr.get("direction") == "LONG"
            curr_exit = bid if is_long else (bid + sp_price)
            pnl_price = (curr_exit - entry_px) if is_long else (entry_px - curr_exit)
            unrealized_r = pnl_price / init_risk
            tr_risk_pct = float(tr.get("risk_pct", self.risk_per_trade_pct))
            total_floating_pct += unrealized_r * tr_risk_pct
        return total_floating_pct

    def advance_to(
        self,
        t_dec: Any,
        mark_prices: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Продвигает портфельные часы до t_dec (UTC):
        - Закрывает все позиции и снимает истекшие/отменённые лимитки с closed_at_utc <= t_dec.
        - Отменяет ожидающие LIMIT-ордера, попавшие в новостное окно (NewsFilter).
        - Оценивает mark-to-market Equity Kill-Switch (плавающий + реализованный дневной PnL)
          и при срабатывании блокирует день и отменяет ожидающие лимитки.
        - Возвращает список вновь закрывшихся исполненных сделок на этом шаге.
        """
        t_naive = _to_naive_ts(t_dec)
        t_utc = t_naive.to_pydatetime().replace(tzinfo=timezone.utc)
        day_key = t_naive.strftime("%Y-%m-%d")

        newly_closed: List[Dict[str, Any]] = []
        still_active: List[Dict[str, Any]] = []
        for tr in self.active_sim_trades:
            closed_ts = _to_naive_ts(tr["closed_at_utc"])
            if closed_ts <= t_naive:
                if tr.get("is_filled", True):
                    self._record_closed_trade(tr)
                    newly_closed.append(tr)
            else:
                still_active.append(tr)
        self.active_sim_trades = still_active

        # NewsFilter: отменяем ожидающие (ещё не исполненные) LIMIT-ордера в новостном окне
        if self.enable_news_filter and self.news_filter is not None and self.active_sim_trades:
            open_pos, pending_ord = self._split_active_at(t_naive)
            kept_pending: List[Dict[str, Any]] = []
            for pend in pending_ord:
                blocked, _ = self.news_filter.is_currency_blocked_by_news(
                    pend["ticker"],
                    now_utc=t_utc,
                    before_hours=self.news_block_before_hours,
                    after_hours=self.news_block_after_hours,
                )
                if not blocked:
                    kept_pending.append(pend)
            self.active_sim_trades = open_pos + kept_pending

        # Equity Kill-Switch: mark-to-market оценка дневной просадки по открытым позициям
        if self.enable_equity_kill_switch:
            realized_pct = self.daily_pnl_r.get(day_key, 0.0) * self.risk_per_trade_pct
            floating_pct = self._compute_floating_pnl_pct(t_naive, mark_prices)
            if (realized_pct + floating_pct) <= -self.daily_max_loss_pct + 1e-9:
                self.kill_switch_dates.add(day_key)
                # При срабатывании Kill-Switch отменяем все ожидающие лимитки
                open_pos, _ = self._split_active_at(t_naive)
                self.active_sim_trades = open_pos

        return newly_closed

    def process_reversal_signals(
        self,
        signals: Sequence[Dict[str, Any]],
        decision_time_utc: Any,
        mark_prices: Optional[Dict[str, Any]] = None,
        slippage_pips: float = 0.3,
        commission_r: float = 0.0,
        swap_r_per_day: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """
        Закрывает открытые позиции по встречному сигналу с консенсусом >= reversal_consensus_threshold
        на текущем скане с причиной REVERSAL и пересчётом PnL (с учётом spread/slippage/commission/swap).
        """
        if not self.enable_reversal or not signals or not self.active_sim_trades:
            return []

        t_naive = _to_naive_ts(decision_time_utc)
        reversed_trades: List[Dict[str, Any]] = []

        for sig in signals:
            action = sig.get("action")
            if action not in ("LONG", "SHORT", "WAIT_PULLBACK"):
                continue
            consensus = float(sig.get("directional_consensus", 0.0) or 0.0)
            if consensus < self.reversal_consensus_threshold:
                continue
            if action == "WAIT_PULLBACK":
                tp_val = sig.get("take_profit")
                ep_val = sig.get("entry_price")
                if tp_val is None or ep_val is None:
                    continue
                sig_dir = "LONG" if float(tp_val) > float(ep_val) else "SHORT"
            else:
                sig_dir = action

            sig_sym = strip_broker_suffix(sig["ticker"])
            remaining: List[Dict[str, Any]] = []
            for tr in self.active_sim_trades:
                opened_raw = tr.get("opened_at_utc")
                is_open_now = (
                    bool(tr.get("is_filled", True))
                    and opened_raw is not None
                    and _to_naive_ts(opened_raw) <= t_naive
                )
                if is_open_now and strip_broker_suffix(tr["ticker"]) == sig_sym and tr.get("direction") != sig_dir:
                    pip = DataProvider.get_pip_size(tr["ticker"])
                    slip_price = max(0.0, float(slippage_pips)) * pip
                    mp = self._lookup_mark_price(tr["ticker"], mark_prices)
                    if mp is not None:
                        bid, sp_price = mp
                    else:
                        bid = float(sig.get("entry_price", tr["entry_price"]))
                        sp_price = float(tr.get("spread_pips", 0.0) or 0.0) * pip

                    is_long = tr.get("direction") == "LONG"
                    exit_px = (bid - slip_price) if is_long else (bid + sp_price + slip_price)
                    entry_px = float(tr["entry_price"])
                    sl_px = float(tr["stop_loss"])
                    risk_pips = float(tr.get("risk_pips", 0.0) or 0.0)
                    init_risk = (risk_pips * pip) if risk_pips > 1e-9 else abs(entry_px - sl_px)

                    opened_ts = _to_naive_ts(opened_raw)
                    overnight_days = max(0, (t_naive.date() - opened_ts.date()).days)
                    comm_cost_r = float(commission_r)
                    swap_cost_r = float(swap_r_per_day) * overnight_days
                    pnl_price = (exit_px - entry_px) if is_long else (entry_px - exit_px)
                    pnl_pips = round(pnl_price / pip, 2)
                    pnl_r = round((pnl_price / max(init_risk, 1e-12)) - comm_cost_r - swap_cost_r, 4)

                    closed_tr = dict(tr)
                    closed_tr.update({
                        "closed_at_utc": str(t_naive),
                        "exit_price": round(exit_px, 5),
                        "exit_reason": "REVERSAL",
                        "slippage_pips": round(max(0.0, float(slippage_pips)), 4),
                        "commission_r": round(comm_cost_r, 4),
                        "swap_r": round(swap_cost_r, 4),
                        "overnight_days": int(overnight_days),
                        "pnl_pips": pnl_pips,
                        "pnl_r": pnl_r,
                    })
                    self._record_closed_trade(closed_tr)
                    reversed_trades.append(closed_tr)
                else:
                    remaining.append(tr)
            self.active_sim_trades = remaining

        return reversed_trades

    def _split_active_at(self, t_naive: pd.Timestamp) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Разделяет active_sim_trades на открытые позиции и ожидающие лимитки на момент t_naive."""
        open_positions: List[Dict[str, Any]] = []
        pending_orders: List[Dict[str, Any]] = []
        for tr in self.active_sim_trades:
            opened_raw = tr.get("opened_at_utc")
            is_filled = bool(tr.get("is_filled", True))
            if is_filled and opened_raw is not None and _to_naive_ts(opened_raw) <= t_naive:
                open_positions.append(tr)
            else:
                pending_orders.append(tr)
        return open_positions, pending_orders

    def can_open_trade(self, sym: str, decision_time_utc: Any) -> Tuple[bool, str]:
        t_naive = _to_naive_ts(decision_time_utc)
        t_utc = t_naive.to_pydatetime().replace(tzinfo=timezone.utc)
        day_key = t_naive.strftime("%Y-%m-%d")

        if day_key in self.kill_switch_dates:
            return False, "DAILY_KILL_SWITCH"
        max_loss_r = self.daily_max_loss_pct / max(self.risk_per_trade_pct, 0.1)
        if self.daily_pnl_r.get(day_key, 0.0) <= -max_loss_r + 1e-9:
            self.kill_switch_dates.add(day_key)
            return False, "DAILY_MAX_LOSS"
        if self.consec_losses_by_day.get(day_key, 0) >= self.max_consecutive_losses:
            return False, "MAX_CONSECUTIVE_LOSSES"
        if len(self.active_sim_trades) >= self.max_open_positions:
            return False, "MAX_OPEN_POSITIONS"
        if self.enable_open_risk:
            current_open_risk = sum(
                float(tr.get("risk_pct", self.risk_per_trade_pct))
                for tr in self.active_sim_trades
            )
            if current_open_risk + self.risk_per_trade_pct > self.max_total_open_risk_pct + 1e-9:
                return False, "MAX_TOTAL_OPEN_RISK"
        if any(strip_broker_suffix(tr["ticker"]) == strip_broker_suffix(sym) for tr in self.active_sim_trades):
            return False, "DUPLICATE_TICKER"
        open_pos, pending_ord = self._split_active_at(t_naive)
        open_refs = [{"ticker": tr["ticker"], "status": "OPEN"} for tr in open_pos]
        pending_refs = [{"ticker": tr["ticker"], "status": "PENDING"} for tr in pending_ord]
        corr_ok, corr_reason = self.risk_mgr.check_currency_correlation(sym, open_refs, pending_refs)
        if not corr_ok:
            return False, corr_reason or "CURRENCY_CORRELATION"
        if self.enable_news_filter and self.news_filter is not None:
            blocked, news_reason = self.news_filter.is_currency_blocked_by_news(
                sym,
                now_utc=t_utc,
                before_hours=self.news_block_before_hours,
                after_hours=self.news_block_after_hours,
            )
            if blocked:
                return False, f"NEWS_BLOCKED: {news_reason}"
        return True, "OK"

    @staticmethod
    def _check_entry_spread_gate(
        *,
        signal: Dict[str, Any],
        future_15m: pd.DataFrame,
        spread_pips: float,
        slippage_pips: float = 0.3,
        point: Optional[float] = None,
    ) -> Tuple[bool, str]:
        """Паритет с живым pre-trade гейтом MT5Broker: live_spread / SL <= MAX_SPREAD_TO_SL_RATIO."""
        max_spread_ratio = float(getattr(config, "MAX_SPREAD_TO_SL_RATIO", 0.15))
        if max_spread_ratio <= 0.0 or future_15m is None or future_15m.empty:
            return True, ""
        sl_val = signal.get("stop_loss")
        action_u = str(signal.get("action", "")).strip().upper()
        entry_ref = (
            signal.get("pullback_entry") or signal.get("entry_price")
            if action_u == "WAIT_PULLBACK"
            else signal.get("entry_price")
        )
        if sl_val is None or entry_ref is None:
            return True, ""
        sym = str(signal.get("ticker", ""))
        pip_sz = DataProvider.get_pip_size(sym)
        entry_sp_px = max(0.0, float(spread_pips)) * pip_sz
        pt_val = 0.0
        if point is not None:
            try:
                fpt = float(point)
                if math.isfinite(fpt) and fpt > 0.0:
                    pt_val = fpt
            except (TypeError, ValueError):
                pt_val = 0.0
        if pt_val > 0.0 and "spread" in future_15m.columns:
            raw_bar_sp = pd.to_numeric(future_15m["spread"].iloc[0], errors="coerce")
            if pd.notna(raw_bar_sp) and math.isfinite(float(raw_bar_sp)) and float(raw_bar_sp) > 0.0:
                entry_sp_px = float(raw_bar_sp) * pt_val
        if action_u in ("LONG", "SHORT") and "open" in future_15m.columns:
            first_open = float(future_15m["open"].iloc[0])
            slip_px = max(0.0, float(slippage_pips)) * pip_sz
            exec_est = (first_open + entry_sp_px + slip_px) if action_u == "LONG" else (first_open - slip_px)
            sl_dist_est = (exec_est - float(sl_val)) if action_u == "LONG" else (float(sl_val) - exec_est)
        else:
            sl_dist_est = abs(float(entry_ref) - float(sl_val))
        if sl_dist_est <= 1e-12 or (entry_sp_px / sl_dist_est) > max_spread_ratio + 1e-9:
            ratio_val = (entry_sp_px / sl_dist_est) if sl_dist_est > 1e-12 else float("inf")
            return (
                False,
                f"entry_spread={entry_sp_px:.6f}, sl_dist={sl_dist_est:.6f}, "
                f"ratio={ratio_val:.4f} > {max_spread_ratio:.2f}",
            )
        return True, ""

    def submit_signal(
        self,
        signal: Dict[str, Any],
        future_15m: pd.DataFrame,
        decision_time_utc: datetime,
        spread_pips: float,
        slippage_pips: float = 0.3,
        commission_r: float = 0.0,
        limit_ttl_hours: float = config.LIMIT_ORDER_TTL_HOURS,
        limit_cancel_progress_pct: float = config.LIMIT_CANCEL_PROGRESS_PCT,
        breakeven_trigger_r: float = config.BREAKEVEN_TRIGGER_R,
        max_hold_hours: float = config.MAX_HOLD_HOURS,
        swap_r_per_day: float = 0.0,
        point: Optional[float] = None,
        extra_fields: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        sym = signal["ticker"]

        # Паритет с ScreenerRank <= MAX_SCREENER_RANK
        max_rank = int(getattr(config, "MAX_SCREENER_RANK", 6))
        raw_rank = signal.get("screener_rank", signal.get("rank"))
        if max_rank > 0 and raw_rank is not None:
            try:
                if int(raw_rank) > max_rank:
                    self.record_candidate_audit(
                        signal=signal,
                        decision_time_utc=decision_time_utc,
                        decision="REJECTED",
                        rejection_reason="SCREENER_RANK_TOO_LOW",
                        detail=f"screener_rank={int(raw_rank)} > {max_rank}",
                    )
                    return {"accepted": False, "reason": "SCREENER_RANK_TOO_LOW", "trade": None}
            except (TypeError, ValueError):
                pass

        # Паритет с живым pre-trade гейтом MT5Broker: live_spread / SL <= MAX_SPREAD_TO_SL_RATIO
        sp_ok, detail_sp = self._check_entry_spread_gate(
            signal=signal,
            future_15m=future_15m,
            spread_pips=spread_pips,
            slippage_pips=slippage_pips,
            point=point,
        )
        if not sp_ok:
            self.record_candidate_audit(
                signal=signal,
                decision_time_utc=decision_time_utc,
                decision="REJECTED",
                rejection_reason="LIVE_SPREAD_TO_SL_TOO_HIGH",
                detail=detail_sp,
            )
            return {"accepted": False, "reason": "LIVE_SPREAD_TO_SL_TOO_HIGH", "trade": None}

        ok, reason = self.can_open_trade(sym, decision_time_utc)
        if not ok:
            norm_reason = self._normalize_rejection_reason(reason)
            self.record_candidate_audit(
                signal=signal,
                decision_time_utc=decision_time_utc,
                decision="REJECTED",
                rejection_reason=norm_reason,
                detail=reason,
            )
            return {"accepted": False, "reason": norm_reason, "trade": None}

        trade = simulate_signal_on_future(
            signal=signal,
            future_15m=future_15m,
            decision_time_utc=decision_time_utc,
            spread_pips=spread_pips,
            slippage_pips=slippage_pips,
            commission_r=commission_r,
            limit_ttl_hours=limit_ttl_hours,
            limit_cancel_progress_pct=limit_cancel_progress_pct,
            breakeven_trigger_r=breakeven_trigger_r,
            max_hold_hours=max_hold_hours,
            swap_r_per_day=swap_r_per_day,
            point=point,
            return_unfilled=True,
        )
        if trade is None:
            self.record_candidate_audit(
                signal=signal,
                decision_time_utc=decision_time_utc,
                decision="REJECTED",
                rejection_reason="INVALID_GEOMETRY",
                detail="SIMULATION_REJECTED",
            )
            return {"accepted": False, "reason": "INVALID_GEOMETRY", "trade": None}

        if extra_fields:
            trade.update(extra_fields)
        trade["risk_pct"] = self.risk_per_trade_pct

        self.active_sim_trades.append(trade)
        self.record_candidate_audit(
            signal=signal,
            decision_time_utc=decision_time_utc,
            decision="ACCEPTED",
        )
        return {"accepted": True, "reason": "OK", "trade": trade}

    def flush_remaining(self) -> List[Dict[str, Any]]:
        """Финализирует оставшиеся открытые позиции в конце бэктеста (неисполненные лимитки отбрасываются)."""
        flushed: List[Dict[str, Any]] = []
        for tr in self.active_sim_trades:
            if tr.get("is_filled", True):
                self._record_closed_trade(tr)
                flushed.append(tr)
        self.active_sim_trades = []
        return flushed


# ---------------------------------------------------------------------------
# Сигнатура прогона, хэш датасета и сериализация чекпоинтов (T28 / Y-3)
# ---------------------------------------------------------------------------

def compute_dataset_hash(data_dir: Path) -> str:
    """
    Вычисляет детерминированный SHA-256 хэш версии исторических данных:
    содержимое universe_manifest.json (если есть) + список CSV-файлов 1h/15m с их размерами и mtime.
    """
    h = hashlib.sha256()
    d = Path(data_dir)
    manifest_path = d / "universe_manifest.json"
    if manifest_path.is_file():
        h.update(b"manifest:")
        h.update(manifest_path.read_bytes())

    for sub in ("1h", "15m"):
        sub_dir = d / sub
        if not sub_dir.is_dir():
            continue
        for csv_path in sorted(sub_dir.glob("*.csv")):
            st = csv_path.stat()
            rec = f"{sub}/{csv_path.name}:{st.st_size}:{st.st_mtime_ns}\n"
            h.update(rec.encode("utf-8"))
    return h.hexdigest()[:16]


def compute_run_signature(
    *,
    top_pct: float,
    scan_hours: Sequence[int],
    start_date: Optional[str],
    end_date: Optional[str],
    weights_dir: Optional[Any],
    disable_breakeven: bool,
    unconstrained: bool,
    server_utc_offset_hours: float,
    exclude_classes: Sequence[str],
    slippage_pips: float = 0.3,
    commission_r: float = 0.0,
    swap_r_per_day: float = 0.0,
    breakeven_trigger_r: float = config.BREAKEVEN_TRIGGER_R,
    dataset_hash: str = "",
    enable_open_risk: bool = True,
    enable_equity_kill_switch: bool = True,
    enable_reversal: bool = True,
    enable_news_filter: bool = False,
    max_open_positions: int = config.MAX_OPEN_POSITIONS,
    risk_per_trade_pct: float = config.RISK_PER_TRADE_PCT,
    max_total_open_risk_pct: float = config.MAX_TOTAL_OPEN_RISK_PCT,
    daily_max_loss_pct: float = config.DAILY_MAX_LOSS_PCT,
    max_consecutive_losses: int = config.MAX_CONSECUTIVE_LOSSES,
    reversal_consensus_threshold: float = config.REVERSAL_CONSENSUS_THRESHOLD,
    max_screener_rank: Optional[int] = None,
    max_adx_1h: Optional[float] = None,
    max_spread_to_sl_ratio: Optional[float] = None,
    min_sl_atr_1h: Optional[float] = None,
    max_sl_atr_1h: Optional[float] = None,
) -> str:
    """Полная сигнатура прогона бэктеста: изменение любого влияющего параметра инвалидирует чекпоинт."""
    eff_max_screener_rank = int(
        getattr(config, "MAX_SCREENER_RANK", 6) if max_screener_rank is None else max_screener_rank
    )
    eff_max_adx_1h = float(
        getattr(config, "MAX_ADX_1H", 30.0) if max_adx_1h is None else max_adx_1h
    )
    eff_max_spread_to_sl_ratio = float(
        getattr(config, "MAX_SPREAD_TO_SL_RATIO", 0.15)
        if max_spread_to_sl_ratio is None
        else max_spread_to_sl_ratio
    )
    eff_min_sl_atr_1h = float(
        getattr(config, "MIN_SL_ATR_1H", 0.55) if min_sl_atr_1h is None else min_sl_atr_1h
    )
    eff_max_sl_atr_1h = float(
        getattr(config, "MAX_SL_ATR_1H", 1.30) if max_sl_atr_1h is None else max_sl_atr_1h
    )
    payload = {
        "top_pct": float(top_pct),
        "scan_hours": sorted(int(h) for h in scan_hours),
        "start_date": start_date,
        "end_date": end_date,
        "weights_dir": str(weights_dir or ""),
        "disable_breakeven": bool(disable_breakeven),
        "breakeven_trigger_r": float(breakeven_trigger_r),
        "unconstrained": bool(unconstrained),
        "offset": float(server_utc_offset_hours),
        "exclude_classes": sorted(str(c).upper() for c in exclude_classes),
        "slippage_pips": float(slippage_pips),
        "commission_r": float(commission_r),
        "swap_r_per_day": float(swap_r_per_day),
        "dataset_hash": str(dataset_hash or ""),
        "parity": {
            "open_risk": bool(enable_open_risk),
            "equity_kill_switch": bool(enable_equity_kill_switch),
            "reversal": bool(enable_reversal),
            "news_filter": bool(enable_news_filter),
        },
        "risk": {
            "max_open_positions": int(max_open_positions),
            "risk_per_trade_pct": float(risk_per_trade_pct),
            "max_total_open_risk_pct": float(max_total_open_risk_pct),
            "daily_max_loss_pct": float(daily_max_loss_pct),
            "max_consecutive_losses": int(max_consecutive_losses),
            "reversal_consensus_threshold": float(reversal_consensus_threshold),
        },
        "strategy_gates": {
            "max_screener_rank": eff_max_screener_rank,
            "max_adx_1h": eff_max_adx_1h,
            "max_spread_to_sl_ratio": eff_max_spread_to_sl_ratio,
            "min_sl_atr_1h": eff_min_sl_atr_1h,
            "max_sl_atr_1h": eff_max_sl_atr_1h,
        },
        "min_r2": float(config.MIN_MACRO_R2),
        "min_vol_pct": float(getattr(config, "MIN_VOLATILITY_PERCENTILE", 0.0)),
        "limit_ttl_hours": float(config.LIMIT_ORDER_TTL_HOURS),
        "max_hold_hours": float(config.MAX_HOLD_HOURS),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def write_candidate_audit(records: Sequence[Dict[str, Any]], out_dir: Path) -> Path:
    """Сохраняет полный журнал кандидатов и причин отклонений в candidates.jsonl и candidates.csv (T31)."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_path / "candidates.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(sanitize_for_json(rec), ensure_ascii=False) + "\n")
    if records:
        pd.DataFrame([sanitize_for_json(r) for r in records]).to_csv(out_path / "candidates.csv", index=False)
    return jsonl_path


def get_git_commit(repo_dir: Optional[Path] = None) -> str:
    """Безопасно возвращает SHA текущего git-коммита (фолбэк: 'unknown') (T33)."""
    cwd = str(repo_dir or config.BASE_DIR)
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        commit = (proc.stdout or "").strip()
        if proc.returncode == 0 and commit:
            return commit
    except Exception:
        pass
    return "unknown"


def _hash_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def describe_model_weights(model_ref: Optional[Any]) -> Dict[str, Any]:
    """
    Возвращает воспроизводимое описание весов модели (T33):
    - для локального файла или директории: путь, размер и SHA-256 хэш весов;
    - для строкового идентификатора (HuggingFace repo/name[@revision]): identifier + revision.
    """
    if model_ref is None or not str(model_ref).strip():
        return {"identifier": "unknown", "path": "", "source": "unknown", "revision": None, "sha256": None}

    raw = str(model_ref).strip()
    p = Path(raw)
    if p.is_file():
        return {
            "identifier": p.name,
            "path": str(p),
            "source": "local_file",
            "revision": None,
            "size_bytes": int(p.stat().st_size),
            "sha256": _hash_file_sha256(p),
        }
    if p.is_dir():
        weight_exts = {".safetensors", ".bin", ".pt", ".pth", ".onnx"}
        candidates = sorted(
            f for f in p.rglob("*") if f.is_file() and (f.suffix.lower() in weight_exts or f.name == "config.json")
        )
        if not candidates:
            candidates = sorted(f for f in p.rglob("*") if f.is_file())
        h = hashlib.sha256()
        total_bytes = 0
        rel_files: List[str] = []
        for fpath in candidates:
            rel = fpath.relative_to(p).as_posix()
            rel_files.append(rel)
            total_bytes += int(fpath.stat().st_size)
            h.update(rel.encode("utf-8"))
            h.update(b":")
            h.update(_hash_file_sha256(fpath).encode("utf-8"))
            h.update(b"\n")
        return {
            "identifier": p.name,
            "path": str(p),
            "source": "local_dir",
            "revision": None,
            "files": rel_files,
            "size_bytes": total_bytes,
            "sha256": h.hexdigest() if candidates else None,
        }

    revision: Optional[str] = None
    if "@" in raw:
        _, rev = raw.rsplit("@", 1)
        revision = rev.strip() or None
    return {
        "identifier": raw,
        "path": raw,
        "source": "model_id",
        "revision": revision,
        "sha256": None,
    }


def build_run_metadata(
    *,
    dataset_hash: str,
    run_sig: str,
    small_model_path: Optional[Any] = None,
    base_model_path: Optional[Any] = None,
    tokenizer_path: Optional[Any] = None,
    commission_r: float = 0.0,
    swap_r_per_day: float = 0.0,
    slippage_pips: float = 0.3,
    breakeven_trigger_r: float = config.BREAKEVEN_TRIGGER_R,
    disable_breakeven: bool = False,
    unconstrained: bool = False,
    top_pct: float = 0.25,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    server_utc_offset_hours: float = 0.0,
    exclude_classes: Sequence[str] = (),
    enable_open_risk: bool = True,
    enable_equity_kill_switch: bool = True,
    enable_reversal: bool = True,
    enable_news_filter: bool = False,
    risk_per_trade_pct: float = config.RISK_PER_TRADE_PCT,
    max_total_open_risk_pct: float = config.MAX_TOTAL_OPEN_RISK_PCT,
    daily_max_loss_pct: float = config.DAILY_MAX_LOSS_PCT,
    max_open_positions: int = config.MAX_OPEN_POSITIONS,
    max_consecutive_losses: int = config.MAX_CONSECUTIVE_LOSSES,
    reversal_consensus_threshold: float = config.REVERSAL_CONSENSUS_THRESHOLD,
    scan_hours_utc: Sequence[int] = config.AI_SCAN_HOURS_UTC,
    started_at_utc: Optional[str] = None,
    mock_model: bool = False,
    device: str = "auto",
    git_commit: Optional[str] = None,
    max_screener_rank: Optional[int] = None,
    max_adx_1h: Optional[float] = None,
    max_spread_to_sl_ratio: Optional[float] = None,
    min_sl_atr_1h: Optional[float] = None,
    max_sl_atr_1h: Optional[float] = None,
) -> Dict[str, Any]:
    """Собирает полный воспроизводимый блок метаданных прогона бэктеста (T33)."""
    started_iso = started_at_utc or datetime.now(timezone.utc).isoformat()
    commit = git_commit if git_commit is not None else get_git_commit()
    resolved_small = config.SMALL_MODEL_PATH if small_model_path is None else small_model_path
    resolved_base = config.BASE_MODEL_PATH if base_model_path is None else base_model_path
    resolved_tok = config.TOKENIZER_PATH if tokenizer_path is None else tokenizer_path

    eff_max_screener_rank = int(
        getattr(config, "MAX_SCREENER_RANK", 6) if max_screener_rank is None else max_screener_rank
    )
    eff_max_adx_1h = float(
        getattr(config, "MAX_ADX_1H", 30.0) if max_adx_1h is None else max_adx_1h
    )
    eff_max_spread_to_sl_ratio = float(
        getattr(config, "MAX_SPREAD_TO_SL_RATIO", 0.15)
        if max_spread_to_sl_ratio is None
        else max_spread_to_sl_ratio
    )
    eff_min_sl_atr_1h = float(
        getattr(config, "MIN_SL_ATR_1H", 0.55) if min_sl_atr_1h is None else min_sl_atr_1h
    )
    eff_max_sl_atr_1h = float(
        getattr(config, "MAX_SL_ATR_1H", 1.30) if max_sl_atr_1h is None else max_sl_atr_1h
    )

    strategy_gates = {
        "max_screener_rank": eff_max_screener_rank,
        "max_adx_1h": eff_max_adx_1h,
        "max_spread_to_sl_ratio": eff_max_spread_to_sl_ratio,
        "min_sl_atr_1h": eff_min_sl_atr_1h,
        "max_sl_atr_1h": eff_max_sl_atr_1h,
    }

    params = {
        "commission_r": float(commission_r),
        "swap_r_per_day": float(swap_r_per_day),
        "slippage_pips": float(slippage_pips),
        "breakeven_trigger_r": float(breakeven_trigger_r),
        "disable_breakeven": bool(disable_breakeven),
        "unconstrained": bool(unconstrained),
        "top_pct": float(top_pct),
        "start_date": start_date,
        "end_date": end_date,
        "server_utc_offset_hours": float(server_utc_offset_hours),
        "exclude_classes": sorted(str(c).upper() for c in exclude_classes),
        "enable_open_risk": bool(enable_open_risk),
        "enable_equity_kill_switch": bool(enable_equity_kill_switch),
        "enable_reversal": bool(enable_reversal),
        "enable_news_filter": bool(enable_news_filter),
        "risk_per_trade_pct": float(risk_per_trade_pct),
        "max_total_open_risk_pct": float(max_total_open_risk_pct),
        "daily_max_loss_pct": float(daily_max_loss_pct),
        "max_open_positions": int(max_open_positions),
        "max_consecutive_losses": int(max_consecutive_losses),
        "reversal_consensus_threshold": float(reversal_consensus_threshold),
        "max_screener_rank": eff_max_screener_rank,
        "max_adx_1h": eff_max_adx_1h,
        "max_spread_to_sl_ratio": eff_max_spread_to_sl_ratio,
        "min_sl_atr_1h": eff_min_sl_atr_1h,
        "max_sl_atr_1h": eff_max_sl_atr_1h,
        "scan_hours_utc": sorted(int(h) for h in scan_hours_utc),
        "started_at_utc": started_iso,
        "mock_model": bool(mock_model),
        "device": str(device),
    }

    return sanitize_for_json({
        "git_commit": commit,
        "dataset_hash": str(dataset_hash or ""),
        "run_sig": str(run_sig or ""),
        "started_at_utc": started_iso,
        "model_weights": {
            "kronos_small": describe_model_weights(resolved_small),
            "kronos_base": describe_model_weights(resolved_base),
            "tokenizer": describe_model_weights(resolved_tok),
        },
        "strategy_gates": strategy_gates,
        "params": params,
    })


def save_backtest_checkpoint(
    slots_file: Path,
    ckpt_file: Path,
    run_sig: str,
    done_slots: set,
    portfolio_engine: Optional[BacktestPortfolioEngine] = None,
    new_closed_trades: Optional[List[Dict[str, Any]]] = None,
    reset_trades_file: bool = False,
) -> None:
    """Атомарно сохраняет завершённые слоты, состояние портфеля и дописывает закрытые сделки."""
    if reset_trades_file and ckpt_file.is_file():
        ckpt_file.unlink()
    if new_closed_trades:
        with open(ckpt_file, "a", encoding="utf-8") as cf:
            for tr in new_closed_trades:
                cf.write(json.dumps(sanitize_for_json(tr), ensure_ascii=False) + "\n")
    payload: Dict[str, Any] = {
        "run_sig": run_sig,
        "done_slots": sorted(done_slots),
        "portfolio_state": portfolio_engine.to_checkpoint_state() if portfolio_engine is not None else None,
    }
    slots_file.write_text(json.dumps(sanitize_for_json(payload), ensure_ascii=False), encoding="utf-8")


def load_backtest_checkpoint(
    slots_file: Path,
    ckpt_file: Path,
    run_sig: str,
    portfolio_engine: Optional[BacktestPortfolioEngine] = None,
) -> Tuple[List[Dict[str, Any]], set, bool]:
    """
    Загружает чекпоинт, ТОЛЬКО если run_sig совпадает.
    Восстанавливает завершённые сделки, done_slots и полное состояние portfolio_engine.
    """
    if not slots_file.is_file():
        return [], set(), False
    try:
        slot_meta = json.loads(slots_file.read_text(encoding="utf-8"))
        if slot_meta.get("run_sig") != run_sig:
            logger.warning(
                "Конфигурация запуска или датасет отличаются от старого чекпоинта "
                f"(expected={run_sig}, found={slot_meta.get('run_sig')}) — стартуем с чистого листа."
            )
            return [], set(), False
        done_slots = set(slot_meta.get("done_slots", []))
        restored_trades: List[Dict[str, Any]] = []
        if ckpt_file.is_file():
            for line in ckpt_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("decision_time_utc") in done_slots:
                        restored_trades.append(rec)
        if portfolio_engine is not None:
            portfolio_engine.load_checkpoint_state(slot_meta.get("portfolio_state"))
            portfolio_engine.closed_trades = list(restored_trades)
        logger.info(
            f"Восстановлено {len(restored_trades)} сделок из чекпоинта "
            f"({len(done_slots)} слотов, активных={len(portfolio_engine.active_sim_trades) if portfolio_engine else 0})."
        )
        return restored_trades, done_slots, True
    except Exception as exc:
        logger.warning(f"Не удалось загрузить чекпоинт ({exc}) — стартуем с чистого листа.")
        return [], set(), False


# ---------------------------------------------------------------------------
# Агрегация статистики по парам, месяцам и рыночным циклам
# ---------------------------------------------------------------------------

def build_daily_returns_series(trades: List[Dict[str, Any]]) -> pd.Series:
    """
    Строит дневной ряд доходностей (в R) для расчёта Sharpe (T29 / Y-4):
    объединяет календарь рабочих дней pd.bdate_range() с фактическими датами закрытия сделок
    (включая воскресенье/субботу), чтобы ни одна сделка не выпадала из расчёта Sharpe
    и всегда выполнялось sum(daily_returns) == sum(trades.pnl_r).
    """
    if not trades:
        return pd.Series(dtype=np.float64)
    ordered = sorted(trades, key=lambda t: str(t.get("closed_at_utc") or t.get("decision_time_utc") or ""))
    rs = [float(t["pnl_r"]) for t in ordered]
    close_dates = [pd.Timestamp(t["closed_at_utc"]).normalize() for t in ordered if t.get("closed_at_utc")]
    if len(close_dates) != len(ordered) or not close_dates:
        return pd.Series(dtype=np.float64)
    s = pd.Series(rs, index=close_dates, dtype=np.float64).groupby(level=0).sum()
    bcal = pd.bdate_range(start=min(close_dates), end=max(close_dates))
    full_idx = bcal.union(s.index).sort_values()
    return s.reindex(full_idx, fill_value=0.0)


def aggregate_group_stats(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not trades:
        return {
            "trades": 0, "wins": 0, "losses": 0, "win_rate_pct": 0.0,
            "profit_factor": 0.0, "expectancy_r": 0.0, "total_r": 0.0,
            "sharpe_daily": 0.0, "max_dd_r": 0.0, "tp_count": 0, "sl_count": 0,
            "be_count": 0, "time_exit_count": 0, "end_of_data_count": 0,
        }
    # Сортируем по фактическому времени закрытия для честной кривой капитала и MaxDD
    ordered = sorted(trades, key=lambda t: str(t.get("closed_at_utc") or t.get("decision_time_utc") or ""))
    rs = [float(t["pnl_r"]) for t in ordered]

    # BREAKEVEN никогда не засчитывается как победа (wins)
    wins = sum(1 for t in ordered if t.get("exit_reason") != "BREAKEVEN" and float(t["pnl_r"]) > 0.05)
    losses = sum(1 for t in ordered if float(t["pnl_r"]) < -0.05)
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

    # Дневной Sharpe по календарю рабочих дней + фактическим датам закрытия (включая выходные)
    sharpe_daily = 0.0
    try:
        daily = build_daily_returns_series(ordered)
        if len(daily) >= 2:
            std_d = float(daily.std(ddof=1))
            if std_d > 1e-12:
                sharpe_daily = round(float(daily.mean() / std_d * math.sqrt(252.0)), 2)
    except Exception:
        sharpe_daily = 0.0

    return {
        "trades": len(ordered),
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round(wins / len(ordered) * 100.0, 1),
        "profit_factor": pf,
        "expectancy_r": round(float(np.mean(rs)), 3),
        "total_r": round(sum(rs), 2),
        "sharpe_daily": sharpe_daily,
        "max_dd_r": round(max_dd, 2),
        "tp_count": sum(1 for t in ordered if t["exit_reason"] == "TP"),
        "sl_count": sum(1 for t in ordered if t["exit_reason"] == "SL"),
        "be_count": sum(1 for t in ordered if t["exit_reason"] == "BREAKEVEN"),
        "time_exit_count": sum(1 for t in ordered if t["exit_reason"] == "TIME_EXIT"),
        "end_of_data_count": sum(1 for t in ordered if t["exit_reason"] == "END_OF_DATA"),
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

def load_history_dataset(
    data_dir: Path,
    server_utc_offset_hours: float = 0.0,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Dict[str, Dict[str, Any]]]:
    manifest_path = data_dir / "universe_manifest.json"
    meta_by_sym: Dict[str, Dict[str, Any]] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for item in manifest.get("instruments", []):
            meta_by_sym[item["symbol"]] = item

    offset_delta = pd.Timedelta(hours=float(server_utc_offset_hours))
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
            df["timestamps"] = pd.to_datetime(df["timestamps"], utc=True).dt.tz_localize(None) - offset_delta
            df = df.sort_values("timestamps").drop_duplicates(subset=["timestamps"], keep="last").reset_index(drop=True)
            df["volume"] = 0.0
            df["amount"] = 0.0
            for c in ("open", "high", "low", "close", "volume", "amount"):
                df[c] = df[c].astype(np.float64)
            if "spread" in df.columns:
                df["spread"] = pd.to_numeric(df["spread"], errors="coerce").astype(np.float64)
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

    logger.info(f"Загружен датасет из {data_dir}: {len(data_1h)} инструментов (1h + 15m, offset={server_utc_offset_hours:+.1f}h).")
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
    scan_hours: Sequence[int] = config.AI_SCAN_HOURS_UTC,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    slippage_pips: float = 0.3,
    commission_r: float = 0.0,
    swap_r_per_day: float = 0.0,
    max_scans: Optional[int] = None,
    use_amp: bool = True,
    mock_model: bool = False,
    weights_dir: Optional[Path] = None,
    disable_breakeven: bool = False,
    unconstrained: bool = False,
    server_utc_offset_hours: float = 0.0,
    exclude_classes: Optional[Sequence[str]] = None,
    enable_open_risk: bool = True,
    enable_equity_kill_switch: bool = True,
    enable_reversal: bool = True,
    news_filter: Optional[Any] = None,
    enable_news_filter: Optional[bool] = None,
) -> Dict[str, Any]:
    t_start = time.time()
    started_at_utc = datetime.now(timezone.utc).isoformat()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = out_dir / "checkpoint_trades.jsonl"
    slots_file = out_dir / "checkpoint_slots.json"
    unconstrained_candidate_audit: List[Dict[str, Any]] = []

    # Сохраняем исходные пути и фильтры config и гарантированно восстанавливаем их в finally
    saved_paths = (config.SMALL_MODEL_PATH, config.BASE_MODEL_PATH, config.TOKENIZER_PATH)
    saved_exclude = getattr(config, "EXCLUDE_ASSET_CLASSES", ())
    try:
        if exclude_classes is not None:
            config.EXCLUDE_ASSET_CLASSES = tuple(c.strip().upper() for c in exclude_classes if c.strip())
        active_exclude = set(getattr(config, "EXCLUDE_ASSET_CLASSES", ()))
        if weights_dir is not None:
            wdir = Path(weights_dir)
            if (wdir / "Kronos-small").is_dir():
                config.SMALL_MODEL_PATH = str(wdir / "Kronos-small")
            if (wdir / "Kronos-base").is_dir():
                config.BASE_MODEL_PATH = str(wdir / "Kronos-base")
            if (wdir / "Kronos-Tokenizer-base").is_dir():
                config.TOKENIZER_PATH = str(wdir / "Kronos-Tokenizer-base")
            logger.info(f"Используются веса из {wdir} (small={config.SMALL_MODEL_PATH}, base={config.BASE_MODEL_PATH})")

        data_1h, data_15m, meta_by_sym = load_history_dataset(data_dir, server_utc_offset_hours=server_utc_offset_hours)
        if active_exclude:
            data_1h = {k: v for k, v in data_1h.items() if meta_by_sym.get(k, {}).get("asset_class") not in active_exclude}
            data_15m = {k: v for k, v in data_15m.items() if k in data_1h}
            meta_by_sym = {k: v for k, v in meta_by_sym.items() if k in data_1h}
            logger.info(f"Фильтр классов активов {sorted(active_exclude)}: активных инструментов = {len(data_1h)}")
        if not data_1h:
            raise RuntimeError(f"В {data_dir} нет выгруженных 1h+15m CSV файлов. Сначала запустите export_mt5_history.py")

        resolved_device = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        logger.info(
            f"Инициализация бэктеста | device={resolved_device} | instruments={len(data_1h)} | "
            f"top_pct={top_pct:.0%} | portfolio_risk={'OFF (--unconstrained)' if unconstrained else 'ON (prod parity)'}"
        )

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
            analyzer = Analyzer(device=resolved_device, tokenizer=screener.tokenizer)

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

        ts_arr_1h = {s: df["timestamps"].values for s, df in data_1h.items()}
        ts_arr_15m = {s: df["timestamps"].values for s, df in data_15m.items()}

        # Используем bf16 autocast только если GPU поддерживает bf16 (fp16 переполняет логиты при T=0.5)
        amp_ctx = contextlib.nullcontext()
        if use_amp and resolved_device.startswith("cuda") and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16)
            logger.info("Включен GPU autocast (torch.bfloat16).")

        # Изоляция чекпоинтов по полной сигнатуре конфигурации и хэшу датасета (T28 / Y-3)
        effective_be_r = 9999.0 if disable_breakeven else float(config.BREAKEVEN_TRIGGER_R)
        effective_news_filter = (news_filter is not None) if enable_news_filter is None else bool(enable_news_filter)
        dataset_hash = compute_dataset_hash(data_dir)
        run_sig = compute_run_signature(
            top_pct=top_pct,
            scan_hours=sorted(scan_hours_set),
            start_date=start_date,
            end_date=end_date,
            weights_dir=weights_dir,
            disable_breakeven=disable_breakeven,
            unconstrained=unconstrained,
            server_utc_offset_hours=server_utc_offset_hours,
            exclude_classes=sorted(active_exclude),
            slippage_pips=slippage_pips,
            commission_r=commission_r,
            swap_r_per_day=swap_r_per_day,
            breakeven_trigger_r=effective_be_r,
            dataset_hash=dataset_hash,
            enable_open_risk=enable_open_risk,
            enable_equity_kill_switch=enable_equity_kill_switch,
            enable_reversal=enable_reversal,
            enable_news_filter=effective_news_filter,
        )

        # Портфельный движок риск-менеджмента (паритет с продакшеном)
        portfolio_engine = BacktestPortfolioEngine(
            risk_mgr=RiskManager(),
            enable_open_risk=enable_open_risk,
            enable_equity_kill_switch=enable_equity_kill_switch,
            enable_reversal=enable_reversal,
            news_filter=news_filter,
            enable_news_filter=effective_news_filter,
        )

        all_trades, done_slots, restored_ok = load_backtest_checkpoint(
            slots_file=slots_file,
            ckpt_file=ckpt_file,
            run_sig=run_sig,
            portfolio_engine=None if unconstrained else portfolio_engine,
        )
        if not restored_ok and ckpt_file.is_file():
            # Не смешиваем старые сделки от несовместимого прогона с новым
            ckpt_file.unlink()

        for step_idx, t_dec in enumerate(decision_times, 1):
            t_str = str(t_dec)
            if t_str in done_slots:
                continue
            t_np = np.datetime64(t_dec)
            t_utc = t_dec.to_pydatetime().replace(tzinfo=timezone.utc)

            # Строим каузальные mark-to-market цены (< t_dec) для открытых позиций
            mark_prices_t: Dict[str, Tuple[float, float]] = {}
            if not unconstrained:
                for tr_act in portfolio_engine.active_sim_trades:
                    act_sym = tr_act["ticker"]
                    df15_act = data_15m.get(act_sym)
                    if df15_act is None:
                        continue
                    pos_act = int(np.searchsorted(ts_arr_15m[act_sym], t_np, side="left"))
                    if pos_act > 0:
                        last_row_act = df15_act.iloc[pos_act - 1]
                        bid_now = float(last_row_act["close"])
                        sym_meta_act = meta_by_sym.get(act_sym, {})
                        pt_act = float(sym_meta_act.get("point") or 0.0)
                        if pt_act > 0.0 and "spread" in df15_act.columns and math.isfinite(float(last_row_act["spread"])) and float(last_row_act["spread"]) > 0.0:
                            sp_px_now = float(last_row_act["spread"]) * pt_act
                        else:
                            sp_px_now = resolve_instrument_spread_pips(act_sym, sym_meta_act) * DataProvider.get_pip_size(act_sym)
                        mark_prices_t[act_sym] = (bid_now, sp_px_now)

            # Обновляем закрывшиеся к моменту t_dec активные сделки (для портфельного режима)
            newly_closed_step: List[Dict[str, Any]] = []
            if not unconstrained:
                newly_closed_step = portfolio_engine.advance_to(t_dec, mark_prices=mark_prices_t)
                if newly_closed_step:
                    all_trades.extend(newly_closed_step)

            # 1. СТРОГИЙ КАУЗАЛЬНЫЙ СРЕЗ 1h (< t_dec) + КОНТРОЛЬ СВЕЖЕСТИ (исключает мёртвые графики вроде UK100!)
            slice_1h: Dict[str, pd.DataFrame] = {}
            for sym, df1 in data_1h.items():
                pos = int(np.searchsorted(ts_arr_1h[sym], t_np, side="left"))
                if pos >= config.MACRO_LOOKBACK:
                    sub = df1.iloc[pos - config.MACRO_LOOKBACK : pos].reset_index(drop=True)
                    assert sub["timestamps"].iloc[-1] < t_dec, f"LOOK-AHEAD BUG 1h on {sym}"
                    is_fresh, _ = DataProvider.check_data_freshness(sub, "1h", now_utc=t_utc)
                    if is_fresh:
                        slice_1h[sym] = sub

            if not slice_1h:
                done_slots.add(t_str)
                continue

            top_n = max(1, int(round(len(slice_1h) * top_pct)))
            max_rank = int(getattr(config, "MAX_SCREENER_RANK", 6))
            if max_rank > 0:
                top_n = min(top_n, max_rank)

            with amp_ctx:
                top_candidates = screener.screen_pairs(pairs_data_1h=slice_1h, top_n=top_n)
                if not top_candidates:
                    done_slots.add(t_str)
                    continue

                # 2. СТРОГИЙ КАУЗАЛЬНЫЙ СРЕЗ 15m (< t_dec) + свежесть 15m + каузальный спред
                slice_15m: Dict[str, pd.DataFrame] = {}
                causal_spread_pips_map: Dict[str, float] = {}
                for cand in top_candidates:
                    sym = cand["ticker"]
                    df15 = data_15m.get(sym)
                    if df15 is None:
                        continue
                    pos15 = int(np.searchsorted(ts_arr_15m[sym], t_np, side="left"))
                    if pos15 >= config.MICRO_LOOKBACK:
                        sub15 = df15.iloc[pos15 - config.MICRO_LOOKBACK : pos15].reset_index(drop=True)
                        assert sub15["timestamps"].iloc[-1] < t_dec, f"LOOK-AHEAD BUG 15m on {sym}"
                        is_fresh_15m, _ = DataProvider.check_data_freshness(sub15, "15m", now_utc=t_utc)
                        if is_fresh_15m:
                            slice_15m[sym] = sub15
                            sym_meta_c = meta_by_sym.get(sym, {})
                            sp_c = resolve_instrument_spread_pips(sym, sym_meta_c)
                            pt_c = float(sym_meta_c.get("point") or 0.0)
                            if pt_c > 0.0 and "spread" in sub15.columns:
                                raw_sp_last = pd.to_numeric(sub15["spread"].iloc[-1], errors="coerce")
                                if pd.notna(raw_sp_last) and math.isfinite(float(raw_sp_last)) and float(raw_sp_last) > 0.0:
                                    sp_c = (float(raw_sp_last) * pt_c) / DataProvider.get_pip_size(sym)
                            causal_spread_pips_map[sym] = sp_c

                signals = analyzer.analyze_candidates(
                    top_candidates=top_candidates,
                    pairs_data_1h=slice_1h,
                    pairs_data_5m=slice_15m,
                    spread_pips_map=causal_spread_pips_map,
                )

            # 3. Симуляция сделок на СТРОГО будущих 15m свечах (>= t_dec)
            hold_bars = int((config.MAX_HOLD_HOURS + config.LIMIT_ORDER_TTL_HOURS + 6) * 4)
            step_trades: List[Dict[str, Any]] = list(newly_closed_step)

            # REVERSAL-защита (T30): закрываем открытые позиции при встречном сигнале >= REVERSAL_CONSENSUS_THRESHOLD
            if not unconstrained and signals:
                reversed_step = portfolio_engine.process_reversal_signals(
                    signals=signals,
                    decision_time_utc=t_utc,
                    mark_prices=mark_prices_t,
                    slippage_pips=slippage_pips,
                    commission_r=commission_r,
                    swap_r_per_day=swap_r_per_day,
                )
                if reversed_step:
                    step_trades.extend(reversed_step)
                    all_trades.extend(reversed_step)

            rank_by_ticker = {
                str(c.get("ticker", "")): int(c.get("screener_rank", c.get("rank", idx)))
                for idx, c in enumerate(top_candidates, 1)
            }
            strategy_gate_codes = frozenset({
                "ADX_TOO_HIGH",
                "SL_ATR_TOO_TIGHT",
                "SL_ATR_TOO_WIDE",
                "SPREAD_TO_SL_TOO_HIGH",
            })
            for sig in signals:
                if sig.get("rank") is None and sig.get("screener_rank") is None:
                    sig["rank"] = rank_by_ticker.get(str(sig.get("ticker", "")))
                if sig["action"] not in ("LONG", "SHORT", "WAIT_PULLBACK"):
                    rej_code = str(sig.get("rejection_code") or "").strip().upper()
                    if rej_code in strategy_gate_codes:
                        audit_rec = portfolio_engine.record_candidate_audit(
                            signal=sig,
                            decision_time_utc=t_utc,
                            decision="REJECTED",
                            rejection_reason=rej_code,
                            detail=str(sig.get("reason") or ""),
                        )
                        if unconstrained:
                            unconstrained_candidate_audit.append(audit_rec)
                    continue
                sym = sig["ticker"]
                df15 = data_15m.get(sym)
                if df15 is None:
                    continue

                fut_pos = int(np.searchsorted(ts_arr_15m[sym], t_np, side="left"))
                fut_15m = df15.iloc[fut_pos : fut_pos + hold_bars].reset_index(drop=True)
                if fut_15m.empty:
                    continue

                sym_meta = meta_by_sym.get(sym, {})
                sp_pips = resolve_instrument_spread_pips(sym, sym_meta)
                regime = classify_market_regime(slice_1h[sym], t_utc)
                extra_fields = {**regime, "asset_class": sym_meta.get("asset_class", "UNKNOWN")}

                if unconstrained:
                    sp_ok, detail_sp = portfolio_engine._check_entry_spread_gate(
                        signal=sig,
                        future_15m=fut_15m,
                        spread_pips=sp_pips,
                        slippage_pips=slippage_pips,
                        point=sym_meta.get("point"),
                    )
                    if not sp_ok:
                        unconstrained_candidate_audit.append(
                            portfolio_engine.record_candidate_audit(
                                signal=sig,
                                decision_time_utc=t_utc,
                                decision="REJECTED",
                                rejection_reason="LIVE_SPREAD_TO_SL_TOO_HIGH",
                                detail=detail_sp,
                            )
                        )
                        continue
                    max_sp_ratio = float(getattr(config, "MAX_SPREAD_TO_SL_RATIO", 0.15))
                    trade = simulate_signal_on_future(
                        signal=sig,
                        future_15m=fut_15m,
                        decision_time_utc=t_utc,
                        spread_pips=sp_pips,
                        slippage_pips=slippage_pips,
                        commission_r=commission_r,
                        breakeven_trigger_r=(9999.0 if disable_breakeven else config.BREAKEVEN_TRIGGER_R),
                        swap_r_per_day=swap_r_per_day,
                        point=sym_meta.get("point"),
                        max_spread_to_sl_ratio=max_sp_ratio if max_sp_ratio > 0.0 else None,
                    )
                    if trade is not None:
                        trade.update(extra_fields)
                        step_trades.append(trade)
                        all_trades.append(trade)
                        unconstrained_candidate_audit.append(
                            portfolio_engine.record_candidate_audit(
                                signal=sig,
                                decision_time_utc=t_utc,
                                decision="ACCEPTED",
                            )
                        )
                    else:
                        unconstrained_candidate_audit.append(
                            portfolio_engine.record_candidate_audit(
                                signal=sig,
                                decision_time_utc=t_utc,
                                decision="REJECTED",
                                rejection_reason="INVALID_GEOMETRY",
                                detail="SIMULATION_REJECTED",
                            )
                        )
                else:
                    portfolio_engine.submit_signal(
                        signal=sig,
                        future_15m=fut_15m,
                        decision_time_utc=t_utc,
                        spread_pips=sp_pips,
                        slippage_pips=slippage_pips,
                        commission_r=commission_r,
                        breakeven_trigger_r=(9999.0 if disable_breakeven else config.BREAKEVEN_TRIGGER_R),
                        swap_r_per_day=swap_r_per_day,
                        point=sym_meta.get("point"),
                        extra_fields=extra_fields,
                    )

            done_slots.add(t_str)
            save_backtest_checkpoint(
                slots_file=slots_file,
                ckpt_file=ckpt_file,
                run_sig=run_sig,
                done_slots=done_slots,
                portfolio_engine=None if unconstrained else portfolio_engine,
                new_closed_trades=step_trades,
            )

            if step_idx % 10 == 0 or step_idx == len(decision_times):
                st_now = aggregate_group_stats(all_trades)
                logger.info(
                    f"Прогресс [{step_idx}/{len(decision_times)}] ({t_str}) | "
                    f"Сделок: {st_now['trades']} | WinRate: {st_now['win_rate_pct']}% | "
                    f"PF: {st_now['profit_factor']} | Sharpe: {st_now['sharpe_daily']:.2f} | Total R: {st_now['total_r']:+.2f}R"
                )

        if not unconstrained:
            flushed = portfolio_engine.flush_remaining()
            if flushed:
                all_trades.extend(flushed)
                save_backtest_checkpoint(
                    slots_file=slots_file,
                    ckpt_file=ckpt_file,
                    run_sig=run_sig,
                    done_slots=done_slots,
                    portfolio_engine=portfolio_engine,
                    new_closed_trades=flushed,
                )

        # 4. Итоговые аналитические таблицы и артефакты аудита/метаданных (T31, T33)
        audit_records = unconstrained_candidate_audit if unconstrained else portfolio_engine.candidate_audit
        write_candidate_audit(audit_records, out_dir)

        run_metadata = build_run_metadata(
            dataset_hash=dataset_hash,
            run_sig=run_sig,
            small_model_path=config.SMALL_MODEL_PATH,
            base_model_path=config.BASE_MODEL_PATH,
            tokenizer_path=config.TOKENIZER_PATH,
            commission_r=commission_r,
            swap_r_per_day=swap_r_per_day,
            slippage_pips=slippage_pips,
            breakeven_trigger_r=effective_be_r,
            disable_breakeven=disable_breakeven,
            unconstrained=unconstrained,
            top_pct=top_pct,
            start_date=start_date,
            end_date=end_date,
            server_utc_offset_hours=server_utc_offset_hours,
            exclude_classes=sorted(active_exclude),
            enable_open_risk=enable_open_risk,
            enable_equity_kill_switch=enable_equity_kill_switch,
            enable_reversal=enable_reversal,
            enable_news_filter=effective_news_filter,
            risk_per_trade_pct=portfolio_engine.risk_per_trade_pct,
            max_total_open_risk_pct=portfolio_engine.max_total_open_risk_pct,
            daily_max_loss_pct=portfolio_engine.daily_max_loss_pct,
            max_open_positions=portfolio_engine.max_open_positions,
            max_consecutive_losses=portfolio_engine.max_consecutive_losses,
            reversal_consensus_threshold=portfolio_engine.reversal_consensus_threshold,
            scan_hours_utc=sorted(scan_hours_set),
            started_at_utc=started_at_utc,
            mock_model=mock_model,
            device=resolved_device,
        )
        (out_dir / "run_metadata.json").write_text(
            json.dumps(run_metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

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
            "unconstrained": unconstrained,
            "server_utc_offset_hours": server_utc_offset_hours,
            "scans_executed": len(decision_times),
            "run_metadata": run_metadata,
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
            f"Total={overall['total_r']:+.2f}R | Sharpe={overall['sharpe_daily']:.2f} | MaxDD={overall['max_dd_r']:.2f}R"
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
    finally:
        config.SMALL_MODEL_PATH, config.BASE_MODEL_PATH, config.TOKENIZER_PATH = saved_paths
        config.EXCLUDE_ASSET_CLASSES = saved_exclude


def main():
    parser = argparse.ArgumentParser(description="Zero-Lookahead GPU Walk-Forward Research Backtester")
    parser.add_argument("--data-dir", type=str, default=str(config.BASE_DIR / "data_history"))
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto", help="auto, cuda:0, cpu")
    parser.add_argument("--top-pct", type=float, default=0.25, help="Доля инструментов для Kronos-base (0.20..0.25)")
    parser.add_argument(
        "--scan-hours",
        type=str,
        default=",".join(str(h) for h in config.AI_SCAN_HOURS_UTC),
        help="Часы UTC для сканов (через запятую, по умолчанию из config.AI_SCAN_HOURS_UTC)",
    )
    parser.add_argument("--start-date", type=str, default=None, help="Начало теста YYYY-MM-DD (например после даты обучения)")
    parser.add_argument("--end-date", type=str, default=None, help="Конец теста YYYY-MM-DD")
    parser.add_argument("--slippage-pips", type=float, default=0.3)
    parser.add_argument("--commission-r", type=float, default=0.0, help="Комиссия за круг в долях R (напр. 0.02)")
    parser.add_argument("--swap-r-per-day", type=float, default=0.0, help="Своп за перенос через сутки в долях R (напр. 0.01)")
    parser.add_argument("--max-scans", type=int, default=None, help="Ограничить число сканов (для быстрого теста)")
    parser.add_argument("--no-amp", action="store_true", help="Отключить GPU bfloat16 autocast")
    parser.add_argument("--mock-model", action="store_true", help="Самопроверка конвейера без загрузки весов Kronos")
    parser.add_argument("--weights-dir", type=str, default=None, help="Папка с весами (например weights_finetuned)")
    parser.add_argument("--no-breakeven", action="store_true", help="Отключить перенос SL в безубыток (+1R)")
    parser.add_argument("--unconstrained", action="store_true", help="Отключить портфельный риск-менеджер (чистый тест сигналов)")
    parser.add_argument("--server-utc-offset", type=float, default=0.0, help="Сдвиг часов для старых CSV в серверном времени MT5 (напр. 2 или 3)")
    parser.add_argument(
        "--exclude-classes",
        type=str,
        default=None,
        help="Классы активов для исключения через запятую (по умолчанию config.EXCLUDE_ASSET_CLASSES; '' = все классы)",
    )
    parser.add_argument("--no-open-risk", action="store_true", help="Отключить проверку MAX_TOTAL_OPEN_RISK_PCT")
    parser.add_argument("--no-equity-kill-switch", action="store_true", help="Отключить Equity Kill-Switch по плавающей просадке")
    parser.add_argument("--no-reversal", action="store_true", help="Отключить закрытие позиций по встречному сигналу REVERSAL")
    parser.add_argument("--news-events-json", type=str, default=None, help="Путь к JSON-файлу с историческими событиями календаря для NewsFilter")
    args = parser.parse_args()

    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else (config.REPORTS_DIR / f"gpu_backtest_{ts_tag}")
    hours = [int(h.strip()) for h in args.scan_hours.split(",") if h.strip()]
    excl = None if args.exclude_classes is None else [c.strip() for c in args.exclude_classes.split(",") if c.strip()]

    nf_instance = None
    if args.news_events_json:
        from news_filter import NewsFilter
        raw_events = json.loads(Path(args.news_events_json).read_text(encoding="utf-8"))
        nf_instance = NewsFilter(events=raw_events if isinstance(raw_events, list) else [])

    run_gpu_backtest(
        data_dir=Path(args.data_dir),
        out_dir=out_dir,
        device=args.device,
        top_pct=args.top_pct,
        scan_hours=hours,
        start_date=args.start_date,
        end_date=args.end_date,
        slippage_pips=args.slippage_pips,
        commission_r=args.commission_r,
        swap_r_per_day=args.swap_r_per_day,
        max_scans=args.max_scans,
        use_amp=not args.no_amp,
        mock_model=args.mock_model,
        weights_dir=Path(args.weights_dir) if args.weights_dir else None,
        disable_breakeven=args.no_breakeven,
        unconstrained=args.unconstrained,
        server_utc_offset_hours=args.server_utc_offset,
        exclude_classes=excl,
        enable_open_risk=not args.no_open_risk,
        enable_equity_kill_switch=not args.no_equity_kill_switch,
        enable_reversal=not args.no_reversal,
        news_filter=nf_instance,
        enable_news_filter=(nf_instance is not None),
    )


if __name__ == "__main__":
    main()
