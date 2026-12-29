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
from ensemble import predict_batch_ensemble
from metrics import evaluate_trajectory_metrics, compute_quality_score
from market_regime import (
    get_spread_pips,
    get_spread_price,
    classify_asset_class,
    compute_vol_percentile_1h,
)

logger = logging.getLogger("Screener")


def _deterministic_seed(*parts: Any) -> int:
    raw = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(raw, digest_size=4).digest(), "little") & 0x7FFFFFFF


class Screener:
    """
    Этап 1: Макро-скрининг инструментов на таймфрейме config.MACRO_TIMEFRAME (1h).
    Младшая модель Kronos-small анализирует MACRO_LOOKBACK свечей истории
    и строит ансамбль прогнозов на MACRO_PRED_LEN баров для отбора ТОП-N кандидатов.
    """
    def __init__(self, device: Optional[str] = None, tokenizer: Optional[Any] = None):
        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        if not os.path.isdir(config.SMALL_MODEL_PATH):
            raise FileNotFoundError(f"Папка весов Kronos-small не найдена: {config.SMALL_MODEL_PATH}")
        if tokenizer is None and not os.path.isdir(config.TOKENIZER_PATH):
            raise FileNotFoundError(f"Папка весов KronosTokenizer не найдена: {config.TOKENIZER_PATH}")

        logger.info(f"[Screener] Инициализация Kronos-small ({config.MACRO_TIMEFRAME} скрининг) на: {self.device}...")
        self.tokenizer = tokenizer if tokenizer is not None else KronosTokenizer.from_pretrained(config.TOKENIZER_PATH)
        self.model = Kronos.from_pretrained(config.SMALL_MODEL_PATH)
        self.tokenizer.eval()
        self.model.eval()
        self.predictor = KronosPredictor(
            self.model,
            self.tokenizer,
            device=self.device,
            max_context=config.MAX_CONTEXT_WINDOW
        )
        self.last_screen_stats: Dict[str, int] = {}
        logger.info(
            f"[Screener] Kronos-small готова (eval mode, max_context={config.MAX_CONTEXT_WINDOW}, "
            f"samples={config.SCREENER_SAMPLE_COUNT}, T={config.TEMPERATURE})."
        )

    @staticmethod
    def _compute_atr_1h(historical_df: pd.DataFrame, period: int = 24) -> float:
        if historical_df is None or historical_df.empty or not all(c in historical_df.columns for c in ("high", "low", "close")):
            return 0.0
        prev_close = historical_df["close"].shift(1)
        tr = pd.concat([
            historical_df["high"] - historical_df["low"],
            (historical_df["high"] - prev_close).abs(),
            (historical_df["low"] - prev_close).abs(),
        ], axis=1).max(axis=1)
        atr = float(tr.ewm(alpha=1.0 / max(int(period), 1), adjust=False).mean().iloc[-1])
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

        def _neutral_result() -> Dict[str, Any]:
            safe_px = round(float(current_price), decimals) if (current_price is not None and math.isfinite(float(current_price))) else 0.0
            return {
                "quality_score": 0.0,
                "ticker": ticker,
                "display_name": display_name,
                "direction": "NEUTRAL",
                "expected_return_pct": 0.0,
                "expected_pips": 0.0,
                "current_price": safe_px,
                "pred_final_price": safe_px,
                "pred_high": safe_px,
                "pred_low": safe_px,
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

        if pred_df is None or pred_df.empty or current_price is None or not math.isfinite(float(current_price)) or float(current_price) <= 0:
            return _neutral_result()

        current_price = float(current_price)
        pred_close = pred_df["close"].values.astype(np.float64)
        n_steps = len(pred_close)
        if n_steps == 0 or not np.all(np.isfinite(pred_close)) or np.any(pred_close <= 0):
            return _neutral_result()

        final_price = float(pred_close[-1])
        price_diff = final_price - current_price
        expected_return_pct = float(price_diff / current_price * 100.0)
        expected_pips = DataProvider.calc_pips(ticker, price_diff)

        raw_high = pred_df["high"].values.astype(np.float64) if "high" in pred_df.columns else pred_close
        raw_low = pred_df["low"].values.astype(np.float64) if "low" in pred_df.columns else pred_close
        if not np.all(np.isfinite(raw_high)) or not np.all(np.isfinite(raw_low)):
            return _neutral_result()
        pred_high = float(np.max(raw_high))
        pred_low = float(np.min(raw_low))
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
        if not traj.get("valid", False):
            return _neutral_result()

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
        self.last_screen_stats = {
            "total_loaded": len(symbols),
            "class_filtered": 0,
            "low_vol_filtered": 0,
            "screened_count": 0,
            "top_selected": 0,
        }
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

        excluded_classes = set(getattr(config, "EXCLUDE_ASSET_CLASSES", ()))
        min_vol_pct = float(getattr(config, "MIN_VOLATILITY_PERCENTILE", 0.0))
        skipped_class = 0
        skipped_low_vol = 0

        for sym in symbols:
            if excluded_classes and classify_asset_class(sym) in excluded_classes:
                skipped_class += 1
                continue
            df = pairs_data_1h[sym]
            if df is not None and len(df) >= config.MACRO_LOOKBACK:
                df_win = df.iloc[-config.MACRO_LOOKBACK:].reset_index(drop=True)
                if min_vol_pct > 0.0:
                    vol_pct = compute_vol_percentile_1h(df_win, period=24)
                    if vol_pct < min_vol_pct:
                        skipped_low_vol += 1
                        continue
                x_ts, y_ts = DataProvider.prepare_timestamps(
                    df_win, pred_len=config.MACRO_PRED_LEN, freq=config.MACRO_TIMEFRAME
                )
                df_list.append(df_win)
                x_ts_list.append(x_ts)
                y_ts_list.append(y_ts)
                atr_list.append(self._compute_atr_1h(df_win, period=24))
                price_list.append(float(df_win["close"].iloc[-1]))
                valid_symbols.append(sym)

        if skipped_class or skipped_low_vol:
            logger.info(
                f"[Screener] Фильтр сегментов: исключено по классу={skipped_class}, "
                f"LOW_VOL (<{min_vol_pct:.1f}%)={skipped_low_vol}, осталось={len(valid_symbols)}."
            )

        self.last_screen_stats.update({
            "class_filtered": skipped_class,
            "low_vol_filtered": skipped_low_vol,
            "screened_count": len(valid_symbols),
        })

        if not valid_symbols:
            logger.info(f"[Screener] Нет активных пар после фильтров (из {len(symbols)}).")
            return []

        # На GPU используем умеренный батч с авто-fallback при CUDA OOM, на CPU — компактный
        is_cuda = "cuda" in str(self.device).lower()
        if is_cuda:
            batch_size = 16
        else:
            batch_size = 5 if config.SCREENER_SAMPLE_COUNT > 1 else 10
        all_ensembles: List[Dict[str, Any]] = []

        with torch.no_grad():
            idx = 0
            while idx < len(valid_symbols):
                end = min(idx + batch_size, len(valid_symbols))
                chunk_seed = _deterministic_seed(
                    "screener",
                    valid_symbols[idx],
                    x_ts_list[idx].iloc[-1] if len(x_ts_list[idx]) else 0,
                )
                try:
                    chunk_ensembles = predict_batch_ensemble(
                        predictor=self.predictor,
                        df_list=df_list[idx:end],
                        x_timestamp_list=x_ts_list[idx:end],
                        y_timestamp_list=y_ts_list[idx:end],
                        pred_len=config.MACRO_PRED_LEN,
                        T=config.TEMPERATURE,
                        top_p=config.TOP_P,
                        sample_count=config.SCREENER_SAMPLE_COUNT,
                        current_prices=price_list[idx:end],
                        atrs=atr_list[idx:end],
                        min_return_pct=config.MIN_EXPECTED_RETURN_PCT,
                        max_iqr_atr_ratio=config.MAX_IQR_ATR_RATIO,
                        verbose=False,
                        seed=chunk_seed,
                    )
                    all_ensembles.extend(chunk_ensembles)
                    idx = end
                except torch.cuda.OutOfMemoryError:
                    if is_cuda:
                        torch.cuda.empty_cache()
                    if batch_size <= 1:
                        raise
                    batch_size = max(1, batch_size // 2)
                    logger.warning(f"[Screener] CUDA OOM — уменьшаем batch_size до {batch_size} и повторяем.")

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
        max_rank = int(getattr(config, "MAX_SCREENER_RANK", 6))
        effective_top_n = min(int(top_n), max_rank) if max_rank > 0 else int(top_n)
        top_candidates = ranked[:effective_top_n]
        self.last_screen_stats["top_selected"] = len(top_candidates)
        for idx, c in enumerate(top_candidates, 1):
            c["screener_rank"] = idx
            c["rank"] = idx

        logger.info(
            f"[Screener] Скрининг 1h завершен. Отобраны ТОП-{len(top_candidates)} валютных пар "
            f"(срез ScreenerRank <= {max_rank if max_rank > 0 else top_n}):"
        )
        for idx, c in enumerate(top_candidates, 1):
            logger.info(
                f"  #{idx} {c['display_name']:<9} {c['direction']:<7} "
                f"Ход: {c['expected_pips']:+6.1f}p ({c['expected_return_pct']:+5.2f}%, {c['expected_atr_move']:.2f} ATR) | "
                f"R2:{c['trend_r2']:.2f} MAE:{c['mae_atr_ratio']:.2f} Sh:{c['forecast_sharpe']:+.2f} "
                f"Cons:{c['directional_consensus']:.0%} IQR:{c['iqr_atr_ratio']:.2f} | Скор:{c['quality_score']:.1f}"
            )

        return top_candidates
