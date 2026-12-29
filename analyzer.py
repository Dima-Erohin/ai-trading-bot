import hashlib
import os
import sys
import math
import logging
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
import torch

import config
if str(config.KRONOS_DIR) not in sys.path:
    sys.path.append(str(config.KRONOS_DIR))

from model import Kronos, KronosTokenizer, KronosPredictor
from data_provider import DataProvider
from ensemble import predict_ensemble
from metrics import (
    evaluate_trajectory_metrics,
    analyze_micro_ohlc,
    compute_calibrated_confidence,
)
from market_regime import (
    get_spread_pips,
    get_spread_price,
    classify_asset_class,
    compute_vol_percentile_1h,
)

logger = logging.getLogger("Analyzer")


def _deterministic_seed(*parts: Any) -> int:
    raw = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(raw, digest_size=4).digest(), "little") & 0x7FFFFFFF


def _resolve_valid_spread_override(spread_pips_override: Any) -> Optional[float]:
    if spread_pips_override is None or isinstance(spread_pips_override, bool):
        return None
    try:
        val = float(spread_pips_override)
    except (TypeError, ValueError):
        return None
    return val if (math.isfinite(val) and val > 0.0) else None


def build_candidates_summary(
    signals: List[Dict[str, Any]],
    max_items: int = 6,
) -> List[Dict[str, Any]]:
    """
    Формирует компактную машиночитаемую сводку по топ-N (по умолчанию топ-6) кандидатам,
    прошедшим скринер в Analyzer (включая отклонённых на ADX_TOO_HIGH, LOW_R2,
    MODEL_DISAGREEMENT, SPREAD_TO_SL_TOO_HIGH, LOW_RR и др., а также ACTIONABLE/WAITING).
    """
    summary: List[Dict[str, Any]] = []
    if not signals:
        return summary

    cap = max(1, int(max_items)) if max_items else len(signals)
    for pos, sig in enumerate(signals[:cap], 1):
        if not isinstance(sig, dict):
            continue
        action = str(sig.get("action") or "NEUTRAL").strip().upper()
        raw_dir = str(sig.get("direction") or "NEUTRAL").strip().upper()
        if raw_dir not in ("LONG", "SHORT"):
            scr_dir = str(sig.get("screener_direction") or "NEUTRAL").strip().upper()
            direction = scr_dir if scr_dir in ("LONG", "SHORT") else "NEUTRAL"
        else:
            direction = raw_dir

        raw_code = str(sig.get("rejection_code") or "").strip() or None
        if action in ("LONG", "SHORT"):
            verdict = "ACTIONABLE"
            reject_reason = None
        elif action == "WAIT_PULLBACK":
            verdict = "WAITING"
            reject_reason = None
        elif raw_code and raw_code != "NEUTRAL_MARKET":
            verdict = "REJECTED"
            reject_reason = raw_code
        else:
            verdict = "NEUTRAL"
            reject_reason = raw_code

        raw_rank = sig.get("screener_rank", sig.get("rank", pos))
        try:
            rank_val = int(raw_rank) if raw_rank is not None else pos
        except (TypeError, ValueError):
            rank_val = pos

        def _opt_round(val: Any, digits: int) -> Optional[float]:
            if val is None or isinstance(val, bool):
                return None
            try:
                f = float(val)
                return round(f, digits) if math.isfinite(f) else None
            except (TypeError, ValueError):
                return None

        r2_val: Optional[float]
        if raw_code in ("EXCLUDED_ASSET_CLASS", "LOW_VOL", "ADX_TOO_HIGH"):
            r2_val = None
        else:
            r2_val = _opt_round(sig.get("macro_r2"), 3)

        spread_src = str(sig.get("spread_source") or "static").strip().lower()
        if spread_src not in ("live", "static"):
            spread_src = "static"

        summary.append({
            "rank": rank_val,
            "symbol": str(sig.get("symbol") or sig.get("ticker") or ""),
            "direction": direction,
            "verdict": verdict,
            "reject_reason": reject_reason,
            "confidence": _opt_round(sig.get("confidence_score"), 1),
            "adx_1h": _opt_round(sig.get("adx_1h"), 2),
            "r2": r2_val,
            "spread_pips": _opt_round(sig.get("spread_pips"), 4),
            "spread_source": spread_src,
        })
    return summary


class Analyzer:
    """
    Этап 2 и 3: Двухтаймфреймовый ансамблевый каскад на старшей модели Kronos-base (102.3M параметров).
    - Макро-валидация (MACRO_TIMEFRAME 1h, multi-sample): консенсус, IQR/ATR, R², MAE и Sharpe.
    - Микро-снайпер (MICRO_TIMEFRAME 15m, OHLC): Wilder RSI, ATR-стоп, защита от stop-hit,
      спред-скорректированный R:R и калиброванная уверенность.
    """
    def __init__(self, device: Optional[str] = None, tokenizer: Optional[Any] = None):
        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        if not os.path.isdir(config.BASE_MODEL_PATH):
            raise FileNotFoundError(f"Папка весов Kronos-base не найдена: {config.BASE_MODEL_PATH}")
        if tokenizer is None and not os.path.isdir(config.TOKENIZER_PATH):
            raise FileNotFoundError(f"Папка весов KronosTokenizer не найдена: {config.TOKENIZER_PATH}")

        logger.info(f"[Analyzer] Инициализация Kronos-base (102.3M параметров) на: {self.device}...")
        self.tokenizer = tokenizer if tokenizer is not None else KronosTokenizer.from_pretrained(config.TOKENIZER_PATH)
        self.model = Kronos.from_pretrained(config.BASE_MODEL_PATH)
        self.tokenizer.eval()
        self.model.eval()
        self.predictor = KronosPredictor(
            self.model,
            self.tokenizer,
            device=self.device,
            max_context=config.MAX_CONTEXT_WINDOW
        )
        self.last_candidates_summary: List[Dict[str, Any]] = []
        logger.info(
            f"[Analyzer] Kronos-base готова (eval mode, max_context={config.MAX_CONTEXT_WINDOW}, "
            f"samples={config.ANALYZER_SAMPLE_COUNT}, T={config.TEMPERATURE})."
        )

    @staticmethod
    def _compute_atr(df: pd.DataFrame, period: int = 24) -> float:
        """
        Расчет EWMA ATR по всей доступной истории (без потери бара 0 из-за shift).
        """
        if df is None or df.empty or not all(c in df.columns for c in ("high", "low", "close")):
            return 0.0
        prev_close = df["close"].shift(1)
        tr = pd.concat([
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ], axis=1).max(axis=1)
        atr = float(tr.ewm(alpha=1.0 / max(int(period), 1), adjust=False).mean().iloc[-1])
        return atr if math.isfinite(atr) and atr > 0 else 0.0

    @staticmethod
    def _compute_adx(df_1h: pd.DataFrame, period: int = 14) -> float:
        """
        Классический Wilder ADX(14) на 1h (единый паритет с gpu_backtest.compute_adx_1h).
        При недостатке или невалидности данных возвращает NaN (fail-closed для гейта ADX).
        """
        if df_1h is None or len(df_1h) < period * 2 or not all(c in df_1h.columns for c in ("high", "low", "close")):
            return float("nan")
        high = pd.to_numeric(df_1h["high"], errors="coerce").astype(np.float64)
        low = pd.to_numeric(df_1h["low"], errors="coerce").astype(np.float64)
        close = pd.to_numeric(df_1h["close"], errors="coerce").astype(np.float64)
        if not (
            np.all(np.isfinite(high.to_numpy()))
            and np.all(np.isfinite(low.to_numpy()))
            and np.all(np.isfinite(close.to_numpy()))
        ):
            return float("nan")

        up_move = high.diff()
        down_move = -low.diff()
        plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
        minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

        prev_close = close.shift(1)
        tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)

        alpha = 1.0 / float(period)
        atr = tr.ewm(alpha=alpha, adjust=False).mean()
        plus_di = 100.0 * (plus_dm.ewm(alpha=alpha, adjust=False).mean() / (atr + 1e-12))
        minus_di = 100.0 * (minus_dm.ewm(alpha=alpha, adjust=False).mean() / (atr + 1e-12))
        dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-12)
        adx = float(dx.ewm(alpha=alpha, adjust=False).mean().iloc[-1])
        return adx if math.isfinite(adx) else float("nan")

    @staticmethod
    def _compute_adr(df_1h: pd.DataFrame, days: int = config.ADR_LOOKBACK_DAYS) -> float:
        """
        Расчет среднего дневного диапазона (Average Daily Range) за последние N ЗАВЕРШЁННЫХ торговых дней.
        Текущая незавершённая дата строго исключается, чтобы сканы в 12:00–16:00 UTC не занижали ADR.
        Порог минимального числа баров в дне адаптируется к медианной длине торгового дня инструмента:
        для 24ч Forex (~23–24 бара) отфильтровываются короткие воскресные куски (1–3 бара и неполные дни),
        а для не-круглосуточных индексов (CA60: 6–8 баров, SWI20: 10–13 баров) корректно считается ADR > 0.
        """
        if df_1h is None or df_1h.empty or "timestamps" not in df_1h.columns:
            return 0.0
        ts = pd.to_datetime(df_1h["timestamps"], utc=True).dt.tz_localize(None)
        last_date = ts.iloc[-1].date()
        tmp = pd.DataFrame({
            "date": ts.dt.date,
            "high": df_1h["high"].astype(np.float64).values,
            "low": df_1h["low"].astype(np.float64).values,
        })
        grouped = list(tmp.groupby("date"))
        completed = [(d, g) for d, g in grouped if d < last_date]

        def _adaptive_min_bars(groups: List[Any]) -> int:
            counts = [len(g) for _, g in groups]
            if not counts:
                return 4
            # Исключаем короткие воскресные/праздничные куски (1–3 бара) при оценке типичной длины дня
            typical = [c for c in counts if c >= 4]
            ref_counts = typical if typical else counts
            median_bars = float(np.median(ref_counts))
            return max(4, int(round(0.6 * median_bars)))

        min_bars = _adaptive_min_bars(completed)
        daily_ranges = [
            float(g["high"].max() - g["low"].min())
            for _, g in completed
            if len(g) >= min_bars
        ]
        if not daily_ranges:
            # Фолбэк, если вся история умещается в 1 день
            fallback_min_bars = _adaptive_min_bars(grouped)
            daily_ranges = [
                float(g["high"].max() - g["low"].min())
                for _, g in grouped
                if len(g) >= fallback_min_bars
            ]
        if not daily_ranges:
            return 0.0
        adr = float(np.mean(daily_ranges[-days:]))
        return adr if math.isfinite(adr) and adr > 0 else 0.0

    @staticmethod
    def _compute_wilder_rsi(close: pd.Series, period: int = 14) -> float:
        """
        Стандартный Wilder EMA RSI(14) с корректной обработкой флэта (gain=0, loss=0 -> 50.0).
        """
        delta = close.astype(np.float64).diff().dropna()
        if delta.empty:
            return 50.0

        gains = delta.clip(lower=0.0)
        losses = (-delta).clip(lower=0.0)

        avg_gain = float(gains.ewm(alpha=1.0 / period, adjust=False).mean().iloc[-1])
        avg_loss = float(losses.ewm(alpha=1.0 / period, adjust=False).mean().iloc[-1])

        if avg_gain == 0.0 and avg_loss == 0.0:
            return 50.0
        if avg_loss == 0.0:
            return 100.0

        rs = avg_gain / avg_loss
        rsi = 100.0 - (100.0 / (1.0 + rs))
        return float(rsi) if math.isfinite(rsi) else 50.0

    def calculate_micro_levels(
        self,
        ticker: str,
        current_price: float,
        direction: str,
        macro_tp_price: float,
        df_5m: pd.DataFrame,
        df_1h: pd.DataFrame,
        pred_5m: Optional[pd.DataFrame] = None,
        spread_pips_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Расчет адаптивного Stop-Loss по структуре 5m (масштабированного по ATR),
        Take-Profit по макро-цели 1h и спред-скорректированного R:R.
        """
        decimals = DataProvider.get_price_decimals(ticker)
        atr_1h = self._compute_atr(df_1h, period=24)
        atr_5m = self._compute_atr(df_5m, period=24)
        adr = self._compute_adr(df_1h, days=config.ADR_LOOKBACK_DAYS)
        adr_pips = DataProvider.calc_pips(ticker, adr) if adr > 0 else 0.0
        if atr_5m <= 0:
            atr_5m = (atr_1h / 2.0) if atr_1h > 0 else float(current_price * 0.0008)

        pip_size = DataProvider.get_pip_size(ticker)
        valid_spread_override = _resolve_valid_spread_override(spread_pips_override)
        if valid_spread_override is not None:
            spread_pips = valid_spread_override
            spread_price = spread_pips * pip_size
            spread_source = "live"
        else:
            spread_pips = get_spread_pips(ticker)
            spread_price = get_spread_price(ticker, pip_size)
            spread_source = "static"

        # Масштабируем стоп под реальный микро-таймфрейм (15m vs 5m) и строго соблюдаем MAX_SL_ATR_1H_MULT
        micro_bar_minutes = max(int(DataProvider._get_timeframe_delta(config.MICRO_TIMEFRAME).total_seconds() // 60), 1)
        # На 15m: 1.0 * atr_15m (~0.5*ATR_1h) и 6 баров (~1.5ч); на 5m: 2.0 * atr_5m и 12 баров (1ч)
        micro_sl_mult = 1.0 if micro_bar_minutes >= 15 else 2.0
        swing_buf_mult = 0.65 if micro_bar_minutes >= 15 else 1.2
        swing_lookback = max(4, min(12, int(round(90.0 / micro_bar_minutes)))) if micro_bar_minutes >= 15 else 12

        min_sl_dist = max(
            config.MIN_SL_ATR_1H_MULT * atr_1h if atr_1h > 0 else 15.0 * pip_size,
            micro_sl_mult * atr_5m,
            3.0 * spread_price,
        )
        raw_max_sl = config.MAX_SL_ATR_1H_MULT * atr_1h if atr_1h > 0 else 45.0 * pip_size
        max_sl_dist = max(raw_max_sl, min_sl_dist)
        max_adr_tp_dist = (config.MAX_TP_ADR_MULT * adr) if adr > 0 else float("inf")

        recent_bars = df_5m.tail(swing_lookback)

        if direction == "LONG":
            swing_low = float(recent_bars["low"].min())
            raw_sl = swing_low - swing_buf_mult * atr_5m
            sl_dist = min(max(current_price - raw_sl, min_sl_dist), max_sl_dist)
            stop_loss = current_price - sl_dist

            # Intraday Take-Profit: ограничен и R:R (<= MAX_RISK_REWARD_RATIO), и дневным ходом (<= 70% ADR)
            max_rr_tp_dist = config.MAX_RISK_REWARD_RATIO * (sl_dist + spread_price) + spread_price
            max_tp_price = current_price + min(max_rr_tp_dist, max_adr_tp_dist)
            take_profit = min(float(macro_tp_price), max_tp_price)

            pullback_entry = max(stop_loss + 0.65 * sl_dist, current_price - 0.5 * atr_5m)
            raw_risk = max(current_price - stop_loss, 0.0)
            raw_reward = take_profit - current_price

        elif direction == "SHORT":
            swing_high = float(recent_bars["high"].max())
            raw_sl = swing_high + swing_buf_mult * atr_5m
            sl_dist = min(max(raw_sl - current_price, min_sl_dist), max_sl_dist)
            stop_loss = current_price + sl_dist

            # Intraday Take-Profit: ограничен и R:R (<= MAX_RISK_REWARD_RATIO), и дневным ходом (<= 70% ADR)
            max_rr_tp_dist = config.MAX_RISK_REWARD_RATIO * (sl_dist + spread_price) + spread_price
            max_tp_price = current_price - min(max_rr_tp_dist, max_adr_tp_dist)
            take_profit = max(float(macro_tp_price), max_tp_price)

            pullback_entry = min(stop_loss - 0.65 * sl_dist, current_price + 0.5 * atr_5m)
            raw_risk = max(stop_loss - current_price, 0.0)
            raw_reward = current_price - take_profit

        else:
            return {
                "entry_price": round(float(current_price), decimals),
                "take_profit": None,
                "stop_loss": None,
                "pullback_entry": None,
                "risk_pips": 0.0,
                "reward_pips": 0.0,
                "risk_reward_ratio": 0.0,
                "pullback_rrr": 0.0,
                "pullback_risk_pips": 0.0,
                "pullback_reward_pips": 0.0,
                "pullback_valid": False,
                "raw_risk_reward_ratio": 0.0,
                "spread_pips": spread_pips,
                "spread_price": spread_price,
                "spread_source": spread_source,
                "adr_pips": adr_pips,
                "atr_5m_pips": DataProvider.calc_pips(ticker, atr_5m),
                "atr_5m": atr_5m,
                "micro_slope_atr": 0.0,
                "micro_aligned": False,
                "predicted_stop_hit": False,
                "micro_valid": True,
            }

        # Полный OHLC-анализ микро-прогноза + спред-скорректированный R:R
        micro_valid = True
        if pred_5m is not None and not pred_5m.empty:
            micro = analyze_micro_ohlc(
                direction=direction,
                entry_price=current_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                pred_5m_df=pred_5m,
                atr_5m=atr_5m,
                spread_price=spread_price,
            )
            micro_valid = bool(micro.get("valid", False))
            if micro_valid and micro.get("pullback_entry") is not None:
                pullback_entry = float(micro["pullback_entry"])
            eff_risk = float(micro["effective_risk"])
            eff_reward = float(micro["effective_reward"])
            effective_rrr = float(micro["effective_rrr"])
            raw_rrr = float(micro["raw_rrr"])
            micro_slope_atr = float(micro["micro_slope_atr"])
            micro_aligned = bool(micro["micro_aligned"])
            predicted_stop_hit = bool(micro["predicted_stop_hit"])
        else:
            micro_valid = (pred_5m is None)
            eff_risk = max(raw_risk + spread_price, 1e-12)
            eff_reward = max(raw_reward - spread_price, 0.0)
            effective_rrr = round(eff_reward / eff_risk, 2) if eff_reward > 0 else 0.0
            raw_rrr = round(raw_reward / raw_risk, 2) if (raw_risk > 0 and raw_reward > 0) else 0.0
            micro_slope_atr = 0.0
            micro_aligned = False
            predicted_stop_hit = False

        risk_pips = DataProvider.calc_pips(ticker, eff_risk)
        reward_pips = DataProvider.calc_pips(ticker, eff_reward)

        # Расчет точного R:R при входе лимитом от pullback_entry:
        # BUY LIMIT исполняется строго по Ask = pullback_entry (SL/TP по Bid),
        # SELL LIMIT исполняется строго по Bid = pullback_entry (SL/TP по Ask),
        # поэтому фактический риск равен |pullback_entry - stop_loss| без двойного учёта спреда.
        if direction == "LONG":
            pb_risk_raw = pullback_entry - stop_loss
            pb_valid_geom = (pb_risk_raw > 1e-12) and (take_profit > pullback_entry)
            pb_risk = max(pb_risk_raw, 1e-12)
            pb_reward = max(take_profit - pullback_entry, 0.0)
        else:
            pb_risk_raw = stop_loss - pullback_entry
            # Для SELL LIMIT дистанция до SL обязана быть строго больше спреда, чтобы Ask при активации не выбил SL
            pb_valid_geom = (pb_risk_raw > spread_price + 1e-12) and (pullback_entry > take_profit)
            pb_risk = max(pb_risk_raw, 1e-12)
            pb_reward = max(pullback_entry - take_profit, 0.0)
        pullback_rrr = round(pb_reward / pb_risk, 2) if (pb_valid_geom and pb_reward > 0) else 0.0
        pullback_risk_pips = DataProvider.calc_pips(ticker, pb_risk_raw) if pb_valid_geom else 0.0
        pullback_reward_pips = DataProvider.calc_pips(ticker, pb_reward) if pb_valid_geom else 0.0

        return {
            "entry_price": round(float(current_price), decimals),
            "take_profit": round(float(take_profit), decimals),
            "stop_loss": round(float(stop_loss), decimals),
            "pullback_entry": round(float(pullback_entry), decimals),
            "risk_pips": risk_pips,
            "reward_pips": reward_pips,
            "pullback_risk_pips": pullback_risk_pips,
            "pullback_reward_pips": pullback_reward_pips,
            "pullback_valid": pb_valid_geom,
            "risk_reward_ratio": effective_rrr,
            "pullback_rrr": pullback_rrr,
            "raw_risk_reward_ratio": raw_rrr,
            "spread_pips": spread_pips,
            "spread_price": spread_price,
            "spread_source": spread_source,
            "adr_pips": adr_pips,
            "atr_5m_pips": DataProvider.calc_pips(ticker, atr_5m),
            "atr_5m": atr_5m,
            "micro_slope_atr": round(micro_slope_atr, 3),
            "micro_aligned": micro_aligned,
            "predicted_stop_hit": predicted_stop_hit,
            "micro_valid": micro_valid,
        }

    def analyze_candidates(
        self,
        top_candidates: List[Dict[str, Any]],
        pairs_data_1h: Dict[str, pd.DataFrame],
        pairs_data_5m: Dict[str, pd.DataFrame],
        spread_pips_map: Optional[Dict[str, float]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Полный каскадный анализ отобранных пар:
        1. Строгий срез по ScreenerRank <= config.MAX_SCREENER_RANK (без добора #7+).
        2. Ансамблевая 1h макро-валидация на Kronos-base (MACRO_LOOKBACK -> MACRO_PRED_LEN, multi-sample).
        3. Проверка консенсуса, IQR/ATR, R², MAE/ATR и B-soft гейтов качества сетапа
           (ADX_1h < MAX_ADX_1H, MIN_SL_ATR_1H <= SL/ATR_1h <= MAX_SL_ATR_1H, spread/SL <= MAX_SPREAD_TO_SL_RATIO).
        4. Ансамблевый микро-снайпер по полному OHLC (stop-hit, pullback_entry, spread-adjusted R:R).
        5. Калиброванная уверенность и строгие фильтры по порогам config.py (включая WAIT_PULLBACK).
        """
        final_signals = []
        self.last_candidates_summary = []
        max_rank = int(getattr(config, "MAX_SCREENER_RANK", 6))
        max_adx_1h = float(getattr(config, "MAX_ADX_1H", 30.0))
        min_sl_atr_1h = float(getattr(config, "MIN_SL_ATR_1H", 0.55))
        max_sl_atr_1h = float(getattr(config, "MAX_SL_ATR_1H", 1.30))
        max_spread_to_sl = float(getattr(config, "MAX_SPREAD_TO_SL_RATIO", 0.15))
        eps = 1e-9

        eligible_candidates: List[tuple] = []
        for pos_idx, candidate in enumerate(top_candidates, 1):
            raw_rank = candidate.get("screener_rank", candidate.get("rank", pos_idx))
            screener_rank = int(raw_rank) if raw_rank is not None else pos_idx
            if max_rank > 0 and screener_rank > max_rank:
                continue
            eligible_candidates.append((screener_rank, candidate))

        logger.info(
            f"[Analyzer] Глубокий ансамблевый анализ ({config.MACRO_TIMEFRAME} + {config.MICRO_TIMEFRAME}) для {len(eligible_candidates)} пар "
            f"(samples={config.ANALYZER_SAMPLE_COUNT}, max_rank={max_rank})..."
        )

        with torch.no_grad():
            for idx, candidate in eligible_candidates:
                ticker = candidate["ticker"]
                display_name = candidate["display_name"]
                decimals = DataProvider.get_price_decimals(ticker)
                df_1h = pairs_data_1h.get(ticker)
                df_5m = pairs_data_5m.get(ticker)
                sp_override = spread_pips_map.get(ticker) if isinstance(spread_pips_map, dict) else None
                eff_spread_source = "live" if _resolve_valid_spread_override(sp_override) is not None else "static"
                small_dir_early = str(candidate.get("direction") or "NEUTRAL").strip().upper()

                if df_1h is None or len(df_1h) < config.MACRO_LOOKBACK:
                    logger.warning(f"[Analyzer] Недостаточно {config.MACRO_TIMEFRAME} данных для {ticker}, пропускаем.")
                    continue
                if df_5m is None or len(df_5m) < config.MICRO_LOOKBACK:
                    logger.warning(f"[Analyzer] Недостаточно {config.MICRO_TIMEFRAME} данных для {ticker}, пропускаем.")
                    continue

                df_1h = df_1h.iloc[-config.MACRO_LOOKBACK:].reset_index(drop=True)
                df_5m = df_5m.iloc[-config.MICRO_LOOKBACK:].reset_index(drop=True)

                curr_price_1h = float(df_1h["close"].iloc[-1])
                curr_price_5m = float(df_5m["close"].iloc[-1])
                atr_1h = self._compute_atr(df_1h, period=24)
                atr_5m = self._compute_atr(df_5m, period=24)
                if atr_5m <= 0:
                    atr_5m = (atr_1h / 2.0) if atr_1h > 0 else float(curr_price_5m * 0.0008)

                # Ранние структурные гейты ДО запуска Kronos-base (экономит GPU/CPU и защищает от слабых сегментов)
                excluded_classes = set(getattr(config, "EXCLUDE_ASSET_CLASSES", ()))
                asset_cls = classify_asset_class(ticker)
                vol_pct_1h = compute_vol_percentile_1h(df_1h, period=24)
                min_vol_pct = float(getattr(config, "MIN_VOLATILITY_PERCENTILE", 0.0))

                raw_adx_1h = self._compute_adx(df_1h, period=14)
                adx_1h = float(raw_adx_1h) if (raw_adx_1h is not None and math.isfinite(float(raw_adx_1h))) else float("nan")
                adx_invalid = (not math.isfinite(adx_1h)) or (adx_1h < 0.0)
                adx_too_high = (max_adx_1h > 0.0) and (adx_invalid or adx_1h >= max_adx_1h)

                if (
                    (excluded_classes and asset_cls in excluded_classes)
                    or (min_vol_pct > 0.0 and vol_pct_1h < min_vol_pct)
                    or adx_too_high
                ):
                    neutral_levels = self.calculate_micro_levels(
                        ticker,
                        curr_price_5m,
                        "NEUTRAL",
                        curr_price_5m,
                        df_5m,
                        df_1h,
                        spread_pips_override=sp_override,
                    )
                    rsi_5m = self._compute_wilder_rsi(df_5m["close"], period=14)
                    if excluded_classes and asset_cls in excluded_classes:
                        rejection_code = "EXCLUDED_ASSET_CLASS"
                        reason = f"Исключённый класс актива ({asset_cls})"
                    elif min_vol_pct > 0.0 and vol_pct_1h < min_vol_pct:
                        rejection_code = "LOW_VOL"
                        reason = f"Низкая волатильность 1h (LOW_VOL: {vol_pct_1h:.1f}% < {min_vol_pct:.1f}%)"
                    else:
                        rejection_code = "ADX_TOO_HIGH"
                        if adx_invalid:
                            reason = f"ADX_TOO_HIGH: невалидное значение ADX 1h ({raw_adx_1h})"
                        else:
                            reason = f"ADX_TOO_HIGH: перегретый тренд 1h (ADX {adx_1h:.2f} >= {max_adx_1h:.1f})"
                    early_spread_source = str(neutral_levels.get("spread_source") or eff_spread_source)
                    final_signals.append({
                        "rank": idx,
                        "screener_rank": idx,
                        "ticker": ticker,
                        "symbol": display_name,
                        "action": "NEUTRAL",
                        "direction": "NEUTRAL",
                        "macro_direction": "NEUTRAL",
                        "screener_direction": small_dir_early,
                        "confidence_score": 0.0,
                        "entry_price": neutral_levels["entry_price"],
                        "take_profit": None,
                        "stop_loss": None,
                        "pullback_entry": None,
                        "risk_pips": 0.0,
                        "reward_pips": 0.0,
                        "risk_reward_ratio": 0.0,
                        "pullback_rrr": 0.0,
                        "micro_timeframe": config.MICRO_TIMEFRAME,
                        "spread_pips": neutral_levels["spread_pips"],
                        "spread_source": early_spread_source,
                        "adr_pips": neutral_levels["adr_pips"],
                        "macro_expected_pips": 0.0,
                        "macro_return_pct": 0.0,
                        "macro_r2": 0.0,
                        "mae_atr_ratio": 0.0,
                        "forecast_sharpe": 0.0,
                        "directional_consensus": 0.0,
                        "iqr_atr_ratio": 0.0,
                        "micro_expected_pips": 0.0,
                        "micro_slope_atr": 0.0,
                        "predicted_stop_hit": False,
                        "rsi_5m": round(float(rsi_5m), 1),
                        "vol_percentile_1h": round(float(vol_pct_1h), 1),
                        "adx_1h": round(adx_1h, 2) if math.isfinite(adx_1h) else None,
                        "atr_1h": round(float(atr_1h), 8) if math.isfinite(atr_1h) else 0.0,
                        "sl_atr_ratio": None,
                        "spread_to_sl_ratio": None,
                        "rejection_code": rejection_code,
                        "reason": reason,
                    })
                    adx_log_str = f"{adx_1h:.2f}" if math.isfinite(adx_1h) else "NaN"
                    logger.info(
                        f"[Analyzer] #{idx} {display_name:<8} => {'NEUTRAL':<13} | "
                        f"Dir: {small_dir_early:<7} | Вход: {neutral_levels['entry_price']} | "
                        f"спр {neutral_levels['spread_pips']}p/{early_spread_source} | "
                        f"ADX_1h:{adx_log_str} VolPct:{vol_pct_1h:.1f}% | [{rejection_code}] {reason}"
                    )
                    continue

                # -------------------------------------------------------------
                # Шаг 1: 1h Макро-валидация (ансамбль Kronos-base)
                # -------------------------------------------------------------
                x_ts_1h, y_ts_1h = DataProvider.prepare_timestamps(
                    df_1h, pred_len=config.MACRO_PRED_LEN, freq=config.MACRO_TIMEFRAME
                )
                seed_1h = _deterministic_seed("analyzer_1h", ticker, x_ts_1h.iloc[-1])
                ens_1h = predict_ensemble(
                    predictor=self.predictor,
                    df=df_1h,
                    x_timestamp=x_ts_1h,
                    y_timestamp=y_ts_1h,
                    pred_len=config.MACRO_PRED_LEN,
                    T=config.TEMPERATURE,
                    top_p=config.TOP_P,
                    sample_count=config.ANALYZER_SAMPLE_COUNT,
                    current_price=curr_price_1h,
                    atr=atr_1h,
                    min_return_pct=config.MIN_EXPECTED_RETURN_PCT,
                    max_iqr_atr_ratio=config.MAX_IQR_ATR_RATIO,
                    min_consensus=config.MIN_SAMPLE_CONSENSUS,
                    verbose=False,
                    seed=seed_1h,
                )

                pred_1h = ens_1h["median_df"]
                if pred_1h.empty:
                    logger.warning(f"[Analyzer] Пустой {config.MACRO_TIMEFRAME} прогноз для {ticker}, пропускаем.")
                    continue

                pred_1h_close = pred_1h["close"].values.astype(np.float64)
                macro_final_price = float(pred_1h_close[-1])
                macro_diff = macro_final_price - curr_price_1h
                macro_pips = DataProvider.calc_pips(ticker, macro_diff)
                macro_return_pct = float(macro_diff / curr_price_1h * 100.0)
                base_macro_direction = ens_1h["median_direction"]

                # Защита от рассинхрона curr_price_1h vs curr_price_5m при внутричасовых сканах:
                # если цена сдвинулась против 1h закрытия > 0.75*ATR_1h, не раздуваем искусственный R:R.
                intra_hour_drift = curr_price_5m - curr_price_1h
                adverse_drift_against_1h = (
                    (base_macro_direction == "LONG" and intra_hour_drift < -0.75 * atr_1h and atr_1h > 0)
                    or (base_macro_direction == "SHORT" and intra_hour_drift > 0.75 * atr_1h and atr_1h > 0)
                )
                macro_tp_price = macro_final_price if base_macro_direction != "NEUTRAL" else curr_price_5m

                consensus_1h = float(ens_1h["directional_consensus"])
                iqr_atr_1h = float(ens_1h["iqr_atr_ratio"])

                traj_1h = evaluate_trajectory_metrics(
                    current_price=curr_price_1h,
                    pred_df=pred_1h,
                    atr=atr_1h,
                    direction=base_macro_direction,
                )
                macro_r2 = float(traj_1h["trend_r2"])
                mae_atr_1h = float(traj_1h["mae_atr_ratio"])
                sharpe_1h = float(traj_1h["forecast_sharpe"])

                small_direction = candidate["direction"]
                small_ret = float(candidate.get("expected_return_pct", 0.0))
                macro_models_agree = (base_macro_direction == small_direction and base_macro_direction != "NEUTRAL")
                small_base_ratio = (
                    min(abs(small_ret), abs(macro_return_pct)) / max(abs(small_ret), abs(macro_return_pct), 1e-6)
                    if macro_models_agree else 0.0
                )

                # Wilder EMA RSI(14) на микро-таймфрейме
                rsi_5m = self._compute_wilder_rsi(df_5m["close"], period=14)
                neutral_levels = self.calculate_micro_levels(
                    ticker,
                    curr_price_5m,
                    "NEUTRAL",
                    curr_price_5m,
                    df_5m,
                    df_1h,
                    spread_pips_override=sp_override,
                )
                rejection_code = ""
                sl_atr_ratio: Optional[float] = None
                spread_to_sl_ratio: Optional[float] = None

                # Ранний отсев по 1h-гейтам ДО тяжёлого запуска 15m ансамбля Kronos-base
                macro_gate_failed = False
                if not traj_1h.get("valid", False):
                    macro_gate_failed = True
                    rejection_code = "INVALID_MACRO_TRAJECTORY"
                    reason = "Невалидная макро-траектория Kronos-base"
                    confidence = 0.0
                elif not macro_models_agree:
                    macro_gate_failed = True
                    rejection_code = "MODEL_DISAGREEMENT"
                    reason = "Расхождение макро-моделей (Small vs Base на 1h)"
                    confidence = 20.0
                elif adverse_drift_against_1h:
                    macro_gate_failed = True
                    rejection_code = "INTRA_HOUR_DRIFT"
                    reason = "Внутричасовой импульс против закрытия 1h (>0.75 ATR) — прогноз 1h устарел"
                    confidence = 20.0
                elif abs(macro_return_pct) < config.MIN_MACRO_RETURN_PCT:
                    macro_gate_failed = True
                    rejection_code = "LOW_MACRO_RETURN"
                    reason = f"Малый {config.MACRO_PRED_LEN}h потенциал ({macro_return_pct:+.2f}%, минимум {config.MIN_MACRO_RETURN_PCT:.2f}%)"
                    confidence = 25.0
                elif config.ANALYZER_SAMPLE_COUNT > 1 and consensus_1h < config.MIN_SAMPLE_CONSENSUS:
                    macro_gate_failed = True
                    rejection_code = "LOW_CONSENSUS"
                    reason = f"Низкий консенсус сэмплов Kronos-base ({consensus_1h:.0%} < {config.MIN_SAMPLE_CONSENSUS:.0%})"
                    confidence = 30.0
                elif config.ANALYZER_SAMPLE_COUNT > 1 and iqr_atr_1h > config.MAX_IQR_ATR_RATIO:
                    macro_gate_failed = True
                    rejection_code = "HIGH_IQR"
                    reason = f"Высокая неопределённость ансамбля (IQR/ATR {iqr_atr_1h:.2f} > {config.MAX_IQR_ATR_RATIO:.2f})"
                    confidence = 30.0
                elif mae_atr_1h > config.MAX_MAE_ATR_RATIO:
                    macro_gate_failed = True
                    rejection_code = "HIGH_MAE"
                    reason = f"Глубокая прогнозируемая просадка MAE/ATR ({mae_atr_1h:.2f} > {config.MAX_MAE_ATR_RATIO:.2f})"
                    confidence = 35.0
                elif macro_r2 < config.MIN_MACRO_R2:
                    macro_gate_failed = True
                    rejection_code = "LOW_R2"
                    reason = f"Нелинейная 1h траектория Kronos-base (R² {macro_r2:.2f} < {config.MIN_MACRO_R2:.2f})"
                    confidence = 35.0

                if macro_gate_failed:
                    levels = neutral_levels
                    action = "NEUTRAL"
                    micro_pips = 0.0
                else:
                    # ---------------------------------------------------------
                    # Шаг 2: Микро-снайпер (ансамбль Kronos-base на MICRO_TIMEFRAME)
                    # ---------------------------------------------------------
                    x_ts_5m, y_ts_5m = DataProvider.prepare_timestamps(
                        df_5m, pred_len=config.MICRO_PRED_LEN, freq=config.MICRO_TIMEFRAME
                    )
                    seed_5m = _deterministic_seed("analyzer_micro", ticker, x_ts_5m.iloc[-1])
                    ens_5m = predict_ensemble(
                        predictor=self.predictor,
                        df=df_5m,
                        x_timestamp=x_ts_5m,
                        y_timestamp=y_ts_5m,
                        pred_len=config.MICRO_PRED_LEN,
                        T=config.TEMPERATURE,
                        top_p=config.TOP_P,
                        sample_count=config.SCREENER_SAMPLE_COUNT,
                        current_price=curr_price_5m,
                        atr=atr_5m,
                        min_return_pct=0.0,
                        max_iqr_atr_ratio=config.MAX_IQR_ATR_RATIO,
                        verbose=False,
                        seed=seed_5m,
                    )
                    pred_5m = ens_5m["median_df"]
                    micro_final_price = float(pred_5m["close"].iloc[-1]) if not pred_5m.empty else curr_price_5m
                    micro_pips = DataProvider.calc_pips(ticker, micro_final_price - curr_price_5m)

                    levels = self.calculate_micro_levels(
                        ticker=ticker,
                        current_price=curr_price_5m,
                        direction=base_macro_direction,
                        macro_tp_price=macro_tp_price,
                        df_5m=df_5m,
                        df_1h=df_1h,
                        pred_5m=pred_5m,
                        spread_pips_override=sp_override,
                    )

                    confidence = compute_calibrated_confidence(
                        directional_consensus=consensus_1h,
                        trend_r2=macro_r2,
                        forecast_sharpe=sharpe_1h,
                        mae_atr_ratio=mae_atr_1h,
                        small_base_ratio=small_base_ratio,
                        micro_aligned=levels["micro_aligned"],
                        predicted_stop_hit=levels["predicted_stop_hit"],
                        effective_rrr=levels["risk_reward_ratio"],
                        min_rrr=config.MIN_RISK_REWARD_RATIO,
                    )

                    if not levels.get("micro_valid", True):
                        action = "NEUTRAL"
                        rejection_code = "INVALID_MICRO_FORECAST"
                        reason = f"Невалидный {config.MICRO_TIMEFRAME} OHLC-прогноз Kronos-base"
                    elif levels["reward_pips"] <= 0:
                        action = "NEUTRAL"
                        rejection_code = "NO_REWARD_AFTER_SPREAD"
                        reason = "Цена уже достигла 1h цели или спред перекрывает потенциал"
                    elif levels["predicted_stop_hit"]:
                        # Прогноз прямого сноса стопа ОБЯЗАН блокировать вход, а не ставить лимитку навстречу стопу
                        action = "NEUTRAL"
                        rejection_code = "PREDICTED_STOP_HIT"
                        reason = (
                            f"Отклонено: {config.MICRO_TIMEFRAME} прогноз предсказывает выбивание Stop-Loss "
                            f"(predicted_stop_hit=True)"
                        )
                    elif levels["risk_reward_ratio"] < config.MIN_RISK_REWARD_RATIO:
                        if levels["pullback_rrr"] >= config.MIN_RISK_REWARD_RATIO:
                            action = "WAIT_PULLBACK"
                            move_word = "откат" if base_macro_direction == "LONG" else "отскок"
                            reason = (
                                f"С рынка R:R 1:{levels['risk_reward_ratio']:.2f}, но при входе на {move_word}е "
                                f"к {levels['pullback_entry']:.{decimals}f} R:R вырастает до 1:{levels['pullback_rrr']:.2f}"
                            )
                        else:
                            action = "NEUTRAL"
                            rejection_code = "LOW_RR"
                            reason = (
                                f"Недостаточный Risk/Reward с учётом спреда (с рынка 1:{levels['risk_reward_ratio']:.2f}, "
                                f"от отката 1:{levels['pullback_rrr']:.2f}, минимум 1:{config.MIN_RISK_REWARD_RATIO:.1f})"
                            )
                    elif base_macro_direction == "LONG":
                        if rsi_5m > 75.0:
                            action = "WAIT_PULLBACK"
                            reason = (
                                f"Макро-тренд вверх (+{macro_pips} p), но {config.MICRO_TIMEFRAME} перекуплен (RSI {rsi_5m:.1f}). "
                                f"Ждём откат к {levels['pullback_entry']:.{decimals}f}"
                            )
                        elif levels["micro_aligned"]:
                            action = "LONG"
                            reason = (
                                f"Подтверждённый вход: 1h ансамбль (+{macro_pips} p, {consensus_1h:.0%}, R² {macro_r2:.2f}), "
                                f"{config.MICRO_TIMEFRAME} импульс вверх"
                            )
                        else:
                            action = "WAIT_PULLBACK"
                            reason = (
                                f"Макро-тренд вверх, на {config.MICRO_TIMEFRAME} нет подтверждённого импульса. "
                                f"Ждём откат к {levels['pullback_entry']:.{decimals}f}"
                            )
                    elif base_macro_direction == "SHORT":
                        if rsi_5m < 25.0:
                            action = "WAIT_PULLBACK"
                            reason = (
                                f"Макро-тренд вниз ({macro_pips} p), но {config.MICRO_TIMEFRAME} перепродан (RSI {rsi_5m:.1f}). "
                                f"Ждём отскок к {levels['pullback_entry']:.{decimals}f}"
                            )
                        elif levels["micro_aligned"]:
                            action = "SHORT"
                            reason = (
                                f"Подтверждённый вход: 1h ансамбль ({macro_pips} p, {consensus_1h:.0%}, R² {macro_r2:.2f}), "
                                f"{config.MICRO_TIMEFRAME} импульс вниз"
                            )
                        else:
                            action = "WAIT_PULLBACK"
                            reason = (
                                f"Макро-тренд вниз, на {config.MICRO_TIMEFRAME} нет подтверждённого импульса. "
                                f"Ждём отскок к {levels['pullback_entry']:.{decimals}f}"
                            )
                    else:
                        action = "NEUTRAL"
                        rejection_code = "NEUTRAL_MARKET"
                        reason = "Боковой рынок / флэт"

                    # Для лимитного входа WAIT_PULLBACK проверяем геометрию и пересчитываем confidence по pullback_rrr
                    if action == "WAIT_PULLBACK":
                        if not levels.get("pullback_valid", True):
                            action = "NEUTRAL"
                            rejection_code = "INVALID_PULLBACK_GEOMETRY"
                            reason = "Отклонено: нарушена геометрия лимитного ордера (дистанция до SL <= спред)"
                        else:
                            confidence = compute_calibrated_confidence(
                                directional_consensus=consensus_1h,
                                trend_r2=macro_r2,
                                forecast_sharpe=sharpe_1h,
                                mae_atr_ratio=mae_atr_1h,
                                small_base_ratio=small_base_ratio,
                                micro_aligned=levels["micro_aligned"],
                                predicted_stop_hit=levels["predicted_stop_hit"],
                                effective_rrr=levels["pullback_rrr"],
                                min_rrr=config.MIN_RISK_REWARD_RATIO,
                            )

                    # Гейт уверенности применяется и к рыночным входам, и к боевым лимиткам WAIT_PULLBACK
                    if action in ("LONG", "SHORT", "WAIT_PULLBACK") and confidence < config.MIN_CONFIDENCE_SCORE:
                        action = "NEUTRAL"
                        rejection_code = "LOW_CONFIDENCE"
                        reason = f"Низкая калиброванная уверенность ({confidence:.1f}%, минимум {config.MIN_CONFIDENCE_SCORE:.0f}%)"

                    # B-soft гейты качества сетапа до финального выпуска LONG / SHORT / WAIT_PULLBACK:
                    # 2) Коридор стопа к ATR_1h: MIN_SL_ATR_1H <= sl_dist / atr_1h <= MAX_SL_ATR_1H
                    # 3) Налог спреда: spread_price / sl_dist <= MAX_SPREAD_TO_SL_RATIO
                    if action in ("LONG", "SHORT", "WAIT_PULLBACK"):
                        actual_entry_px = levels.get("pullback_entry") if action == "WAIT_PULLBACK" else levels.get("entry_price")
                        sl_px = levels.get("stop_loss")
                        if actual_entry_px is None or sl_px is None:
                            sl_dist = 0.0
                        else:
                            sl_dist = abs(float(actual_entry_px) - float(sl_px))

                        pip_size = DataProvider.get_pip_size(ticker)
                        if levels.get("spread_price") is not None:
                            spread_price = float(levels["spread_price"])
                        elif levels.get("spread_pips") is not None:
                            spread_price = float(levels["spread_pips"]) * pip_size
                        else:
                            spread_price = get_spread_price(ticker, pip_size)

                        if atr_1h <= 0.0 or not math.isfinite(atr_1h) or sl_dist <= 0.0 or not math.isfinite(sl_dist):
                            action = "NEUTRAL"
                            rejection_code = "SL_ATR_TOO_TIGHT"
                            reason = (
                                f"SL_ATR_TOO_TIGHT: некорректная дистанция стопа или ATR_1h "
                                f"(sl_dist={sl_dist:.6f}, atr_1h={atr_1h:.6f})"
                            )
                        else:
                            sl_atr_ratio = sl_dist / atr_1h
                            if min_sl_atr_1h > 0.0 and sl_atr_ratio < min_sl_atr_1h - eps:
                                action = "NEUTRAL"
                                rejection_code = "SL_ATR_TOO_TIGHT"
                                reason = (
                                    f"SL_ATR_TOO_TIGHT: стоп слишком узкий "
                                    f"(SL/ATR_1h={sl_atr_ratio:.3f} < {min_sl_atr_1h:.2f})"
                                )
                            elif max_sl_atr_1h > 0.0 and sl_atr_ratio > max_sl_atr_1h + eps:
                                action = "NEUTRAL"
                                rejection_code = "SL_ATR_TOO_WIDE"
                                reason = (
                                    f"SL_ATR_TOO_WIDE: стоп слишком широкий "
                                    f"(SL/ATR_1h={sl_atr_ratio:.3f} > {max_sl_atr_1h:.2f})"
                                )

                        if action in ("LONG", "SHORT", "WAIT_PULLBACK"):
                            if not math.isfinite(spread_price) or spread_price < 0.0 or sl_dist <= 0.0:
                                action = "NEUTRAL"
                                rejection_code = "SPREAD_TO_SL_TOO_HIGH"
                                reason = (
                                    f"SPREAD_TO_SL_TOO_HIGH: некорректный спред/стоп "
                                    f"(spread={spread_price}, sl_dist={sl_dist})"
                                )
                            else:
                                spread_to_sl_ratio = spread_price / sl_dist
                                if max_spread_to_sl > 0.0 and spread_to_sl_ratio > max_spread_to_sl + eps:
                                    action = "NEUTRAL"
                                    rejection_code = "SPREAD_TO_SL_TOO_HIGH"
                                    reason = (
                                        f"SPREAD_TO_SL_TOO_HIGH: высокий налог спреда "
                                        f"(spread/SL={spread_to_sl_ratio:.3f} > {max_spread_to_sl:.2f})"
                                    )

                    if action == "NEUTRAL":
                        levels = neutral_levels

                final_spread_source = str(levels.get("spread_source") or eff_spread_source)
                signal_summary = {
                    "rank": idx,
                    "screener_rank": idx,
                    "ticker": ticker,
                    "symbol": display_name,
                    "action": action,
                    "direction": base_macro_direction,
                    "macro_direction": base_macro_direction,
                    "screener_direction": small_dir_early,
                    "confidence_score": round(float(confidence), 1),
                    "entry_price": levels["entry_price"],
                    "take_profit": levels["take_profit"],
                    "stop_loss": levels["stop_loss"],
                    "pullback_entry": levels["pullback_entry"],
                    "risk_pips": levels.get("pullback_risk_pips", levels["risk_pips"]) if action == "WAIT_PULLBACK" else levels["risk_pips"],
                    "reward_pips": levels.get("pullback_reward_pips", levels["reward_pips"]) if action == "WAIT_PULLBACK" else levels["reward_pips"],
                    "risk_reward_ratio": levels["risk_reward_ratio"],
                    "pullback_rrr": levels["pullback_rrr"],
                    "micro_timeframe": config.MICRO_TIMEFRAME,
                    "spread_pips": levels["spread_pips"],
                    "spread_source": final_spread_source,
                    "adr_pips": levels["adr_pips"],
                    "macro_expected_pips": macro_pips,
                    "macro_return_pct": round(float(macro_return_pct), 2),
                    "macro_r2": round(macro_r2, 3),
                    "mae_atr_ratio": round(mae_atr_1h, 3),
                    "forecast_sharpe": round(sharpe_1h, 2),
                    "directional_consensus": round(consensus_1h, 3),
                    "iqr_atr_ratio": round(iqr_atr_1h, 3),
                    "micro_expected_pips": micro_pips,
                    "micro_slope_atr": levels["micro_slope_atr"],
                    "predicted_stop_hit": levels["predicted_stop_hit"],
                    "rsi_5m": round(float(rsi_5m), 1),
                    "adx_1h": round(adx_1h, 2) if math.isfinite(adx_1h) else None,
                    "atr_1h": round(float(atr_1h), 8) if math.isfinite(atr_1h) else 0.0,
                    "sl_atr_ratio": round(float(sl_atr_ratio), 4) if sl_atr_ratio is not None else None,
                    "spread_to_sl_ratio": round(float(spread_to_sl_ratio), 4) if spread_to_sl_ratio is not None else None,
                    "rejection_code": rejection_code,
                    "reason": reason
                }
                final_signals.append(signal_summary)

                tp_log = f"{levels['take_profit']} (+{levels['reward_pips']} p)" if levels["take_profit"] is not None else "—"
                sl_log = f"{levels['stop_loss']} (-{levels['risk_pips']} p)" if levels["stop_loss"] is not None else "—"
                logger.info(
                    f"[Analyzer] #{idx} {display_name:<8} => {action:<13} | "
                    f"Вход: {levels['entry_price']} | TP: {tp_log} | SL: {sl_log} | "
                    f"R:R 1:{levels['risk_reward_ratio']} (спр {levels['spread_pips']}p/{final_spread_source}) | "
                    f"Cons:{consensus_1h:.0%} R2:{macro_r2:.2f} MAE:{mae_atr_1h:.2f} Conf:{confidence:.0f}% | {reason}"
                )

        self.last_candidates_summary = build_candidates_summary(
            final_signals,
            max_items=max_rank if max_rank > 0 else len(final_signals),
        )
        return final_signals
