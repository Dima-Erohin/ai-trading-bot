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
from ensemble import predict_batch_ensemble
from metrics import evaluate_trajectory_metrics, compute_quality_score
from market_regime import get_spread_pips, get_spread_price

logger = logging.getLogger("Screener")


class Screener:
    """
    Этап 1: Макро-скрининг валютных пар Forex на таймфрейме 1h.
    Младшая модель Kronos-small анализирует 488 свечей истории (~20 дней)
    и строит ансамбль прогнозов на 24 часа для отбора ТОП-N пар с лучшим трендом.
    """
    def __init__(self, device: Optional[str] = None):
        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        logger.info(f"[Screener] Инициализация Kronos-small для Forex (1h скрининг) на: {self.device}...")
        self.tokenizer = KronosTokenizer.from_pretrained(config.TOKENIZER_PATH)
        self.model = Kronos.from_pretrained(config.SMALL_MODEL_PATH)
        self.tokenizer.eval()
        self.model.eval()
        self.predictor = KronosPredictor(
            self.model,
            self.tokenizer,
            device=self.device,
            max_context=config.MAX_CONTEXT_WINDOW
        )
        logger.info(
            f"[Screener] Kronos-small готова (eval mode, max_context={config.MAX_CONTEXT_WINDOW}, "
            f"samples={config.SCREENER_SAMPLE_COUNT}, T={config.TEMPERATURE})."
        )

    @staticmethod
    def _compute_atr_1h(historical_df: pd.DataFrame, period: int = 24) -> float:
        prev_close = historical_df["close"].shift(1)
        tr = pd.concat([
            historical_df["high"] - historical_df["low"],
            (historical_df["high"] - prev_close).abs(),
            (historical_df["low"] - prev_close).abs(),
        ], axis=1).max(axis=1)
        atr = float(tr.ewm(alpha=1.0 / period, adjust=False).mean().iloc[-1])
        return atr if math.isfinite(atr) and atr > 0 else 0.0

    def evaluate_macro_trajectory(
        self,
        ticker: str,
        current_price: float,
        pred_df: pd.DataFrame,
        historical_df: pd.DataFrame,
        directional_consensus: float = 1.0,
        iqr_atr_ratio: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Оценка 24-часовой макро-траектории на таймфрейме 1h:
        R², MAE/MFE, прогнозный Sharpe, ансамблевый консенсус, IQR и стоимость спреда.
        """
        decimals = DataProvider.get_price_decimals(ticker)
        display_name = DataProvider.get_display_symbol(ticker)
        spread_pips = get_spread_pips(ticker)
        pip_size = DataProvider.get_pip_size(ticker)
        spread_price = get_spread_price(ticker, pip_size)

        if pred_df is None or pred_df.empty or current_price <= 0:
            return {
                "quality_score": 0.0,
                "ticker": ticker,
                "display_name": display_name,
                "direction": "NEUTRAL",
                "expected_return_pct": 0.0,
                "expected_pips": 0.0,
                "current_price": round(float(current_price), decimals),
                "pred_final_price": round(float(current_price), decimals),
                "pred_high": round(float(current_price), decimals),
                "pred_low": round(float(current_price), decimals),
                "max_up_pips": 0.0,
                "max_down_pips": 0.0,
                "trend_r2": 0.0,
                "expected_atr_move": 0.0,
                "mae_atr_ratio": 0.0,
                "mfe_mae_ratio": 0.0,
                "forecast_sharpe": 0.0,
                "directional_consensus": round(float(directional_consensus), 3),
                "iqr_atr_ratio": round(float(iqr_atr_ratio), 3),
                "spread_pips": spread_pips,
            }

        pred_close = pred_df["close"].values.astype(np.float64)
        n_steps = len(pred_close)
        if not np.all(np.isfinite(pred_close)):
            return self.evaluate_macro_trajectory(ticker, current_price, pd.DataFrame(), historical_df)

        final_price = float(pred_close[-1])
        price_diff = final_price - current_price
        expected_return_pct = float(price_diff / current_price * 100.0)
        expected_pips = DataProvider.calc_pips(ticker, price_diff)

        pred_high = float(np.max(pred_df["high"].values)) if "high" in pred_df.columns else float(np.max(pred_close))
        pred_low = float(np.min(pred_df["low"].values)) if "low" in pred_df.columns else float(np.min(pred_close))
        max_up_pips = DataProvider.calc_pips(ticker, pred_high - current_price)
        max_down_pips = DataProvider.calc_pips(ticker, pred_low - current_price)

        if expected_return_pct >= config.MIN_EXPECTED_RETURN_PCT:
            direction = "LONG"
        elif expected_return_pct <= -config.MIN_EXPECTED_RETURN_PCT:
            direction = "SHORT"
        else:
            direction = "NEUTRAL"

        atr_1h = self._compute_atr_1h(historical_df, period=24)
        traj = evaluate_trajectory_metrics(
            current_price=current_price,
            pred_df=pred_df,
            atr=atr_1h,
            direction=direction,
        )

        horizon_vol = max(atr_1h * math.sqrt(n_steps), current_price * 1e-4)
        spread_cost_atr = spread_price / horizon_vol

        quality_score = compute_quality_score(
            expected_atr_move=traj["expected_atr_move"],
            trend_r2=traj["trend_r2"],
            forecast_sharpe=traj["forecast_sharpe"],
            mae_atr_ratio=traj["mae_atr_ratio"],
            directional_consensus=directional_consensus if direction != "NEUTRAL" else 0.0,
            iqr_atr_ratio=iqr_atr_ratio,
            spread_cost_atr=spread_cost_atr,
        )

        return {
            "quality_score": round(float(quality_score), 2),
            "ticker": ticker,
            "display_name": display_name,
            "direction": direction,
            "expected_return_pct": round(expected_return_pct, 2),
            "expected_pips": expected_pips,
            "current_price": round(float(current_price), decimals),
            "pred_final_price": round(final_price, decimals),
            "pred_high": round(pred_high, decimals),
            "pred_low": round(pred_low, decimals),
            "max_up_pips": max_up_pips,
            "max_down_pips": max_down_pips,
            "trend_r2": round(float(traj["trend_r2"]), 3),
            "expected_atr_move": round(float(traj["expected_atr_move"]), 2),
            "mae_atr_ratio": round(float(traj["mae_atr_ratio"]), 3),
            "mfe_mae_ratio": round(float(traj["mfe_mae_ratio"]), 2),
            "forecast_sharpe": round(float(traj["forecast_sharpe"]), 2),
            "directional_consensus": round(float(directional_consensus), 3),
            "iqr_atr_ratio": round(float(iqr_atr_ratio), 3),
            "spread_pips": spread_pips,
        }

    def screen_pairs(
        self,
        pairs_data_1h: Dict[str, pd.DataFrame],
        top_n: int = config.TOP_CANDIDATES_COUNT
    ) -> List[Dict[str, Any]]:
        """
        Батчевый ансамблевый прогон Forex пар через Kronos-small и отбор ТОП-N направленных кандидатов.
        """
        symbols = list(pairs_data_1h.keys())
        if not symbols or top_n <= 0:
            logger.warning("[Screener] Нет данных 1h для анализа или некорректный top_n.")
            return []

        logger.info(
            f"[Screener] Запуск ансамблевого батч-инференса Kronos-small для {len(symbols)} Forex пар "
            f"({config.MACRO_LOOKBACK}h -> {config.MACRO_PRED_LEN}h, samples={config.SCREENER_SAMPLE_COUNT})..."
        )

        df_list = []
        x_ts_list = []
        y_ts_list = []
        atr_list = []
        price_list = []
        valid_symbols = []

        for sym in symbols:
            df = pairs_data_1h[sym]
            if len(df) == config.MACRO_LOOKBACK:
                x_ts, y_ts = DataProvider.prepare_timestamps(df, pred_len=config.MACRO_PRED_LEN, freq="1h")
                df_list.append(df)
                x_ts_list.append(x_ts)
                y_ts_list.append(y_ts)
                atr_list.append(self._compute_atr_1h(df, period=24))
                price_list.append(float(df["close"].iloc[-1]))
                valid_symbols.append(sym)

        if not valid_symbols:
            logger.error("[Screener] Нет пар с требуемой глубиной 488 свечей.")
            return []

        # На GPU используем крупный батч для максимальной утилизации VRAM, на CPU — компактный
        if "cuda" in str(self.device):
            batch_size = 32
        else:
            batch_size = 5 if config.SCREENER_SAMPLE_COUNT > 1 else 10
        all_ensembles: List[Dict[str, Any]] = []

        with torch.no_grad():
            for i in range(0, len(valid_symbols), batch_size):
                chunk_ensembles = predict_batch_ensemble(
                    predictor=self.predictor,
                    df_list=df_list[i : i + batch_size],
                    x_timestamp_list=x_ts_list[i : i + batch_size],
                    y_timestamp_list=y_ts_list[i : i + batch_size],
                    pred_len=config.MACRO_PRED_LEN,
                    T=config.TEMPERATURE,
                    top_p=config.TOP_P,
                    sample_count=config.SCREENER_SAMPLE_COUNT,
                    current_prices=price_list[i : i + batch_size],
                    atrs=atr_list[i : i + batch_size],
                    min_return_pct=config.MIN_EXPECTED_RETURN_PCT,
                    max_iqr_atr_ratio=config.MAX_IQR_ATR_RATIO,
                    verbose=False,
                )
                all_ensembles.extend(chunk_ensembles)

        candidates = []
        for sym, historical_df, ens in zip(valid_symbols, df_list, all_ensembles):
            curr_price = float(historical_df["close"].iloc[-1])
            median_df = ens["median_df"]
            eval_res = self.evaluate_macro_trajectory(
                ticker=sym,
                current_price=curr_price,
                pred_df=median_df,
                historical_df=historical_df,
                directional_consensus=ens["directional_consensus"],
                iqr_atr_ratio=ens["iqr_atr_ratio"],
            )
            eval_res["pred_df_1h"] = median_df
            candidates.append(eval_res)

        # Приоритет: направленные кандидаты с достаточным запасом хода (>= MIN_SCREENER_ATR_MOVE),
        # затем остальные направленные, затем NEUTRAL
        min_atr_move = getattr(config, "MIN_SCREENER_ATR_MOVE", 0.45)
        strong_dir = [c for c in candidates if c["direction"] != "NEUTRAL" and c["expected_atr_move"] >= min_atr_move]
        weak_dir = [c for c in candidates if c["direction"] != "NEUTRAL" and c["expected_atr_move"] < min_atr_move]
        neutral = [c for c in candidates if c["direction"] == "NEUTRAL"]
        strong_dir.sort(key=lambda x: x["quality_score"], reverse=True)
        weak_dir.sort(key=lambda x: x["quality_score"], reverse=True)
        neutral.sort(key=lambda x: x["quality_score"], reverse=True)

        ranked = strong_dir + weak_dir + neutral
        top_candidates = ranked[:top_n]

        logger.info(f"[Screener] Скрининг 1h завершен. Отобраны ТОП-{len(top_candidates)} валютных пар:")
        for idx, c in enumerate(top_candidates, 1):
            logger.info(
                f"  #{idx} {c['display_name']:<9} {c['direction']:<7} "
                f"Ход: {c['expected_pips']:+6.1f}p ({c['expected_return_pct']:+5.2f}%, {c['expected_atr_move']:.2f} ATR) | "
                f"R2:{c['trend_r2']:.2f} MAE:{c['mae_atr_ratio']:.2f} Sh:{c['forecast_sharpe']:+.2f} "
                f"Cons:{c['directional_consensus']:.0%} IQR:{c['iqr_atr_ratio']:.2f} | Скор:{c['quality_score']:.1f}"
            )

        return top_candidates
