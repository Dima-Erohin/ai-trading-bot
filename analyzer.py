import sys
import math
import logging
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
import torch

import config
sys.path.append(str(config.KRONOS_DIR))

from model import Kronos, KronosTokenizer, KronosPredictor
from data_provider import DataProvider
from ensemble import predict_ensemble
from metrics import (
    evaluate_trajectory_metrics,
    analyze_micro_ohlc,
    compute_calibrated_confidence,
)
from market_regime import get_spread_pips, get_spread_price

logger = logging.getLogger("Analyzer")


class Analyzer:
    """
    Этап 2 и 3: Двухтаймфреймовый ансамблевый каскад на старшей модели Kronos-base (102.3M параметров).
    - 1h Макро-валидация (488h -> 24h, multi-sample): консенсус сэмплов, IQR/ATR, R², MAE и Sharpe.
    - 5m Микро-снайпер (400m -> 24m, OHLC): Wilder RSI, ATR-стоп, защита от stop-hit,
      спред-скорректированный R:R и калиброванная уверенность.
    """
    def __init__(self, device: Optional[str] = None):
        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        logger.info(f"[Analyzer] Инициализация Kronos-base (102.3M параметров) на: {self.device}...")
        self.tokenizer = KronosTokenizer.from_pretrained(config.TOKENIZER_PATH)
        self.model = Kronos.from_pretrained(config.BASE_MODEL_PATH)
        self.tokenizer.eval()
        self.model.eval()
        self.predictor = KronosPredictor(
            self.model,
            self.tokenizer,
            device=self.device,
            max_context=config.MAX_CONTEXT_WINDOW
        )
        logger.info(
            f"[Analyzer] Kronos-base готова (eval mode, max_context={config.MAX_CONTEXT_WINDOW}, "
            f"samples={config.ANALYZER_SAMPLE_COUNT}, T={config.TEMPERATURE})."
        )

    @staticmethod
    def _compute_atr(df: pd.DataFrame, period: int = 24) -> float:
        """
        Расчет EWMA ATR по всей доступной истории (без потери бара 0 из-за shift).
        """
        prev_close = df["close"].shift(1)
        tr = pd.concat([
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ], axis=1).max(axis=1)
        atr = float(tr.ewm(alpha=1.0 / period, adjust=False).mean().iloc[-1])
        return atr if math.isfinite(atr) and atr > 0 else 0.0

    @staticmethod
    def _compute_adr(df_1h: pd.DataFrame, days: int = config.ADR_LOOKBACK_DAYS) -> float:
        """
        Расчет среднего дневного диапазона (Average Daily Range) за последние N полных торговых дней.
        """
        if df_1h is None or df_1h.empty or "timestamps" not in df_1h.columns:
            return 0.0
        ts = pd.to_datetime(df_1h["timestamps"], utc=True).dt.tz_localize(None)
        tmp = pd.DataFrame({
            "date": ts.dt.date,
            "high": df_1h["high"].astype(np.float64).values,
            "low": df_1h["low"].astype(np.float64).values,
        })
        grouped = tmp.groupby("date")
        # Берем только полные дни (>= 12 часовых свечей), чтобы не искажать ADR текущим неполным днем или воскресеньем
        daily_ranges = [
            float(g["high"].max() - g["low"].min())
            for _, g in grouped
            if len(g) >= 12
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
        spread_pips = get_spread_pips(ticker)
        spread_price = get_spread_price(ticker, pip_size)

        # Автоматический масштаб стопа по часовой волатильности конкретной пары (ATR_1h),
        # не зависит от разрядности котировки и защищает от ложных выбиваний на узком азиатском флэте
        min_sl_dist = max(
            config.MIN_SL_ATR_1H_MULT * atr_1h if atr_1h > 0 else 15.0 * pip_size,
            2.0 * atr_5m,
            3.0 * spread_price,
        )
        max_sl_dist = max(
            config.MAX_SL_ATR_1H_MULT * atr_1h if atr_1h > 0 else 45.0 * pip_size,
            min_sl_dist * 1.5,
        )
        max_adr_tp_dist = (config.MAX_TP_ADR_MULT * adr) if adr > 0 else float("inf")

        recent_bars = df_5m.tail(12)

        if direction == "LONG":
            swing_low = float(recent_bars["low"].min())
            raw_sl = swing_low - 1.2 * atr_5m
            sl_dist = min(max(current_price - raw_sl, min_sl_dist), max_sl_dist)
            stop_loss = current_price - sl_dist

            # Intraday Take-Profit: ограничен и R:R (<= MAX_RISK_REWARD_RATIO), и дневным ходом (<= 70% ADR)
            max_rr_tp_dist = config.MAX_RISK_REWARD_RATIO * (sl_dist + spread_price) + spread_price
            max_tp_price = current_price + min(max_rr_tp_dist, max_adr_tp_dist)
            take_profit = min(float(macro_tp_price), max_tp_price)

            pullback_entry = max(stop_loss + 0.55 * sl_dist, current_price - 0.5 * atr_5m)
            raw_risk = max(current_price - stop_loss, 0.0)
            raw_reward = take_profit - current_price

        elif direction == "SHORT":
            swing_high = float(recent_bars["high"].max())
            raw_sl = swing_high + 1.2 * atr_5m
            sl_dist = min(max(raw_sl - current_price, min_sl_dist), max_sl_dist)
            stop_loss = current_price + sl_dist

            # Intraday Take-Profit: ограничен и R:R (<= MAX_RISK_REWARD_RATIO), и дневным ходом (<= 70% ADR)
            max_rr_tp_dist = config.MAX_RISK_REWARD_RATIO * (sl_dist + spread_price) + spread_price
            max_tp_price = current_price - min(max_rr_tp_dist, max_adr_tp_dist)
            take_profit = max(float(macro_tp_price), max_tp_price)

            pullback_entry = min(stop_loss - 0.55 * sl_dist, current_price + 0.5 * atr_5m)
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
                "raw_risk_reward_ratio": 0.0,
                "spread_pips": spread_pips,
                "adr_pips": adr_pips,
                "atr_5m_pips": DataProvider.calc_pips(ticker, atr_5m),
                "atr_5m": atr_5m,
                "micro_slope_atr": 0.0,
                "micro_aligned": False,
                "predicted_stop_hit": False,
            }

        # Полный OHLC-анализ 5m прогноза + спред-скорректированный R:R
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
            if micro.get("pullback_entry") is not None:
                pullback_entry = float(micro["pullback_entry"])
            eff_risk = float(micro["effective_risk"])
            eff_reward = float(micro["effective_reward"])
            effective_rrr = float(micro["effective_rrr"])
            raw_rrr = float(micro["raw_rrr"])
            micro_slope_atr = float(micro["micro_slope_atr"])
            micro_aligned = bool(micro["micro_aligned"])
            predicted_stop_hit = bool(micro["predicted_stop_hit"])
        else:
            eff_risk = max(raw_risk + spread_price, 1e-12)
            eff_reward = max(raw_reward - spread_price, 0.0)
            effective_rrr = round(eff_reward / eff_risk, 2) if eff_reward > 0 else 0.0
            raw_rrr = round(raw_reward / raw_risk, 2) if (raw_risk > 0 and raw_reward > 0) else 0.0
            micro_slope_atr = 0.0
            micro_aligned = False
            predicted_stop_hit = False

        risk_pips = DataProvider.calc_pips(ticker, eff_risk)
        reward_pips = DataProvider.calc_pips(ticker, eff_reward)

        # Расчет спред-скорректированного R:R при входе лимитом от pullback_entry
        if direction == "LONG":
            pb_risk = max((pullback_entry - stop_loss) + spread_price, 1e-12)
            pb_reward = max((take_profit - pullback_entry) - spread_price, 0.0)
        else:
            pb_risk = max((stop_loss - pullback_entry) + spread_price, 1e-12)
            pb_reward = max((pullback_entry - take_profit) - spread_price, 0.0)
        pullback_rrr = round(pb_reward / pb_risk, 2) if pb_reward > 0 else 0.0

        return {
            "entry_price": round(float(current_price), decimals),
            "take_profit": round(float(take_profit), decimals),
            "stop_loss": round(float(stop_loss), decimals),
            "pullback_entry": round(float(pullback_entry), decimals),
            "risk_pips": risk_pips,
            "reward_pips": reward_pips,
            "risk_reward_ratio": effective_rrr,
            "pullback_rrr": pullback_rrr,
            "raw_risk_reward_ratio": raw_rrr,
            "spread_pips": spread_pips,
            "adr_pips": adr_pips,
            "atr_5m_pips": DataProvider.calc_pips(ticker, atr_5m),
            "atr_5m": atr_5m,
            "micro_slope_atr": round(micro_slope_atr, 3),
            "micro_aligned": micro_aligned,
            "predicted_stop_hit": predicted_stop_hit,
        }

    def analyze_candidates(
        self,
        top_candidates: List[Dict[str, Any]],
        pairs_data_1h: Dict[str, pd.DataFrame],
        pairs_data_5m: Dict[str, pd.DataFrame]
    ) -> List[Dict[str, Any]]:
        """
        Полный каскадный анализ отобранных пар:
        1. Ансамблевая 1h макро-валидация на Kronos-base (488 -> 24, multi-sample).
        2. Проверка консенсуса, IQR/ATR, R² и MAE/ATR на 1h.
        3. Ансамблевый 5m микро-снайпер по полному OHLC (stop-hit, pullback_entry, spread-adjusted R:R).
        4. Калиброванная уверенность и строгие фильтры по порогам config.py.
        """
        final_signals = []
        logger.info(
            f"[Analyzer] Глубокий ансамблевый анализ (1h + 5m) для {len(top_candidates)} пар "
            f"(samples={config.ANALYZER_SAMPLE_COUNT})..."
        )

        with torch.no_grad():
            for idx, candidate in enumerate(top_candidates, 1):
                ticker = candidate["ticker"]
                display_name = candidate["display_name"]
                decimals = DataProvider.get_price_decimals(ticker)
                df_1h = pairs_data_1h[ticker]
                df_5m = pairs_data_5m.get(ticker)

                if df_5m is None or len(df_5m) < config.MICRO_LOOKBACK:
                    logger.warning(f"[Analyzer] Недостаточно 5m данных для {ticker}, пропускаем.")
                    continue

                curr_price_1h = float(df_1h["close"].iloc[-1])
                curr_price_5m = float(df_5m["close"].iloc[-1])
                atr_1h = self._compute_atr(df_1h, period=24)
                atr_5m = self._compute_atr(df_5m, period=24)

                # -------------------------------------------------------------
                # Шаг 1: 1h Макро-валидация (ансамбль Kronos-base)
                # -------------------------------------------------------------
                x_ts_1h, y_ts_1h = DataProvider.prepare_timestamps(df_1h, pred_len=config.MACRO_PRED_LEN, freq="1h")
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
                )

                pred_1h = ens_1h["median_df"]
                if pred_1h.empty:
                    logger.warning(f"[Analyzer] Пустой 1h прогноз для {ticker}, пропускаем.")
                    continue

                pred_1h_close = pred_1h["close"].values.astype(np.float64)
                macro_final_price = float(pred_1h_close[-1])
                macro_diff = macro_final_price - curr_price_1h
                macro_pips = DataProvider.calc_pips(ticker, macro_diff)
                macro_return_pct = float(macro_diff / curr_price_1h * 100.0)
                base_macro_direction = ens_1h["median_direction"]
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

                # -------------------------------------------------------------
                # Шаг 2: Микро-снайпер (ансамбль Kronos-base на 15m по полному OHLC)
                # -------------------------------------------------------------
                x_ts_5m, y_ts_5m = DataProvider.prepare_timestamps(
                    df_5m, pred_len=config.MICRO_PRED_LEN, freq=config.MICRO_TIMEFRAME
                )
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
                )
                pred_5m = ens_5m["median_df"]
                micro_final_price = float(pred_5m["close"].iloc[-1]) if not pred_5m.empty else curr_price_5m
                micro_pips = DataProvider.calc_pips(ticker, micro_final_price - curr_price_5m)

                # Wilder EMA RSI(14) на 5m
                rsi_5m = self._compute_wilder_rsi(df_5m["close"], period=14)

                # -------------------------------------------------------------
                # Шаг 3: Синтез сигналов, гейты качества и калиброванная уверенность
                # -------------------------------------------------------------
                neutral_levels = self.calculate_micro_levels(ticker, curr_price_5m, "NEUTRAL", curr_price_5m, df_5m, df_1h)

                if not macro_models_agree:
                    levels = neutral_levels
                    action = "NEUTRAL"
                    reason = "Расхождение макро-моделей (Small vs Base на 1h)"
                    confidence = 20.0
                elif abs(macro_return_pct) < config.MIN_MACRO_RETURN_PCT:
                    levels = neutral_levels
                    action = "NEUTRAL"
                    reason = f"Малый суточный потенциал ({macro_return_pct:+.2f}%, минимум {config.MIN_MACRO_RETURN_PCT:.2f}%)"
                    confidence = 25.0
                elif config.ANALYZER_SAMPLE_COUNT > 1 and consensus_1h < config.MIN_SAMPLE_CONSENSUS:
                    levels = neutral_levels
                    action = "NEUTRAL"
                    reason = f"Низкий консенсус сэмплов Kronos-base ({consensus_1h:.0%} < {config.MIN_SAMPLE_CONSENSUS:.0%})"
                    confidence = 30.0
                elif config.ANALYZER_SAMPLE_COUNT > 1 and iqr_atr_1h > config.MAX_IQR_ATR_RATIO:
                    levels = neutral_levels
                    action = "NEUTRAL"
                    reason = f"Высокая неопределённость ансамбля (IQR/ATR {iqr_atr_1h:.2f} > {config.MAX_IQR_ATR_RATIO:.2f})"
                    confidence = 30.0
                elif mae_atr_1h > config.MAX_MAE_ATR_RATIO:
                    levels = neutral_levels
                    action = "NEUTRAL"
                    reason = f"Глубокая прогнозируемая просадка MAE/ATR ({mae_atr_1h:.2f} > {config.MAX_MAE_ATR_RATIO:.2f})"
                    confidence = 35.0
                elif macro_r2 < config.MIN_MACRO_R2:
                    levels = neutral_levels
                    action = "NEUTRAL"
                    reason = f"Нелинейная 1h траектория Kronos-base (R² {macro_r2:.2f} < {config.MIN_MACRO_R2:.2f})"
                    confidence = 35.0
                else:
                    levels = self.calculate_micro_levels(
                        ticker=ticker,
                        current_price=curr_price_5m,
                        direction=base_macro_direction,
                        macro_tp_price=macro_tp_price,
                        df_5m=df_5m,
                        df_1h=df_1h,
                        pred_5m=pred_5m,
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

                    if levels["reward_pips"] <= 0:
                        action = "NEUTRAL"
                        reason = "Цена уже достигла 1h цели или спред перекрывает потенциал"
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
                            reason = (
                                f"Недостаточный Risk/Reward с учётом спреда (с рынка 1:{levels['risk_reward_ratio']:.2f}, "
                                f"от отката 1:{levels['pullback_rrr']:.2f}, минимум 1:{config.MIN_RISK_REWARD_RATIO:.1f})"
                            )
                    elif levels["predicted_stop_hit"]:
                        action = "WAIT_PULLBACK"
                        reason = (
                            f"1h тренд подтверждён ({macro_pips:+.1f} p, консенсус {consensus_1h:.0%}), "
                            f"но {config.MICRO_TIMEFRAME} прогноз допускает тест стопа — ждём коррекцию к {levels['pullback_entry']:.{decimals}f}"
                        )
                    elif base_macro_direction == "LONG":
                        if rsi_5m > 75.0:
                            action = "WAIT_PULLBACK"
                            reason = (
                                f"Макро-тренд вверх (+{macro_pips} p), но 5m перекуплен (RSI {rsi_5m:.1f}). "
                                f"Ждём откат к {levels['pullback_entry']:.{decimals}f}"
                            )
                        elif levels["micro_aligned"]:
                            action = "LONG"
                            reason = (
                                f"Подтверждённый вход: 1h ансамбль (+{macro_pips} p, {consensus_1h:.0%}, R² {macro_r2:.2f}), "
                                f"5m импульс вверх"
                            )
                        else:
                            action = "WAIT_PULLBACK"
                            reason = (
                                f"Макро-тренд вверх, на 5m нет подтверждённого импульса. "
                                f"Ждём откат к {levels['pullback_entry']:.{decimals}f}"
                            )
                    elif base_macro_direction == "SHORT":
                        if rsi_5m < 25.0:
                            action = "WAIT_PULLBACK"
                            reason = (
                                f"Макро-тренд вниз ({macro_pips} p), но 5m перепродан (RSI {rsi_5m:.1f}). "
                                f"Ждём отскок к {levels['pullback_entry']:.{decimals}f}"
                            )
                        elif levels["micro_aligned"]:
                            action = "SHORT"
                            reason = (
                                f"Подтверждённый вход: 1h ансамбль ({macro_pips} p, {consensus_1h:.0%}, R² {macro_r2:.2f}), "
                                f"5m импульс вниз"
                            )
                        else:
                            action = "WAIT_PULLBACK"
                            reason = (
                                f"Макро-тренд вниз, на 5m нет подтверждённого импульса. "
                                f"Ждём отскок к {levels['pullback_entry']:.{decimals}f}"
                            )
                    else:
                        action = "NEUTRAL"
                        reason = "Боковой рынок / флэт"

                    if action in ("LONG", "SHORT") and confidence < config.MIN_CONFIDENCE_SCORE:
                        action = "NEUTRAL"
                        reason = f"Низкая калиброванная уверенность ({confidence:.1f}%, минимум {config.MIN_CONFIDENCE_SCORE:.0f}%)"

                    if action == "NEUTRAL":
                        levels = neutral_levels

                signal_summary = {
                    "rank": idx,
                    "ticker": ticker,
                    "symbol": display_name,
                    "action": action,
                    "confidence_score": round(float(confidence), 1),
                    "entry_price": levels["entry_price"],
                    "take_profit": levels["take_profit"],
                    "stop_loss": levels["stop_loss"],
                    "pullback_entry": levels["pullback_entry"],
                    "risk_pips": levels["risk_pips"],
                    "reward_pips": levels["reward_pips"],
                    "risk_reward_ratio": levels["risk_reward_ratio"],
                    "pullback_rrr": levels["pullback_rrr"],
                    "micro_timeframe": config.MICRO_TIMEFRAME,
                    "spread_pips": levels["spread_pips"],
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
                    "reason": reason
                }
                final_signals.append(signal_summary)

                tp_log = f"{levels['take_profit']} (+{levels['reward_pips']} p)" if levels["take_profit"] is not None else "—"
                sl_log = f"{levels['stop_loss']} (-{levels['risk_pips']} p)" if levels["stop_loss"] is not None else "—"
                logger.info(
                    f"[Analyzer] #{idx} {display_name:<8} => {action:<13} | "
                    f"Вход: {levels['entry_price']} | TP: {tp_log} | SL: {sl_log} | "
                    f"R:R 1:{levels['risk_reward_ratio']} (спр {levels['spread_pips']}p) | "
                    f"Cons:{consensus_1h:.0%} R2:{macro_r2:.2f} MAE:{mae_atr_1h:.2f} Conf:{confidence:.0f}% | {reason}"
                )

        return final_signals
