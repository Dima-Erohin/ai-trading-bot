import contextlib
import importlib
import math
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
import mt5_broker
from storage import TradeDatabase


def _load_strategy_modules(monkeypatch: pytest.MonkeyPatch) -> Tuple[Any, Any, Any]:
    try:
        import torch  # type: ignore

        if not hasattr(torch, "no_grad"):
            monkeypatch.setattr(torch, "no_grad", contextlib.nullcontext, raising=False)
    except ImportError:
        fake_torch = ModuleType("torch")
        fake_torch.no_grad = contextlib.nullcontext  # type: ignore[attr-defined]
        fake_torch.cuda = SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None, OutOfMemoryError=RuntimeError)  # type: ignore[attr-defined]
        fake_model = ModuleType("model")
        fake_model.Kronos = object  # type: ignore[attr-defined]
        fake_model.KronosTokenizer = object  # type: ignore[attr-defined]
        fake_model.KronosPredictor = object  # type: ignore[attr-defined]
        fake_ensemble = ModuleType("ensemble")
        fake_ensemble.predict_ensemble = lambda *a, **kw: None  # type: ignore[attr-defined]
        fake_ensemble.predict_batch_ensemble = lambda *a, **kw: []  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "model", fake_model)
        monkeypatch.setitem(sys.modules, "ensemble", fake_ensemble)

    screener_mod = importlib.import_module("screener")
    analyzer_mod = importlib.import_module("analyzer")
    gpu_bt_mod = importlib.import_module("gpu_backtest")
    for mod in (screener_mod, analyzer_mod):
        if hasattr(mod, "torch") and not hasattr(mod.torch, "no_grad"):
            monkeypatch.setattr(mod.torch, "no_grad", contextlib.nullcontext, raising=False)
    return screener_mod, analyzer_mod, gpu_bt_mod


def _make_oscillating_ohlc(
    n: int,
    base_price: float,
    freq: str = "1h",
    amp: float = 0.0020,
    wick: float = 0.0015,
) -> pd.DataFrame:
    """Низкий ADX (< 25) с ненулевым ATR."""
    ts = pd.date_range("2026-03-02 08:00:00", periods=n, freq=freq)
    idx = np.arange(n, dtype=np.float64)
    closes = base_price + amp * np.sin(idx * 0.9)
    opens = np.concatenate(([base_price], closes[:-1]))
    highs = np.maximum(opens, closes) + wick
    lows = np.minimum(opens, closes) - wick
    return pd.DataFrame(
        {
            "timestamps": ts,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": np.full(n, 100.0, dtype=np.float64),
        }
    )


def _make_trending_ohlc(
    n: int,
    base_price: float,
    freq: str = "1h",
    step: float = 0.0005,
    wick: float = 0.0010,
) -> pd.DataFrame:
    """Монотонный тренд с перегретым ADX (>= 30, в пределе -> 100)."""
    ts = pd.date_range("2026-03-02 08:00:00", periods=n, freq=freq)
    idx = np.arange(n, dtype=np.float64)
    closes = base_price + idx * step
    opens = np.concatenate(([base_price], closes[:-1]))
    highs = np.maximum(opens, closes) + wick
    lows = np.minimum(opens, closes) - wick
    return pd.DataFrame(
        {
            "timestamps": ts,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": np.full(n, 100.0, dtype=np.float64),
        }
    )


def _make_pred_df(start_price: float, end_price: float, n_steps: int, half_wick: float = 0.0002) -> pd.DataFrame:
    closes = np.linspace(start_price, end_price, n_steps, dtype=np.float64)
    opens = np.concatenate(([start_price], closes[:-1]))
    return pd.DataFrame(
        {
            "open": opens,
            "high": np.maximum(opens, closes) + half_wick,
            "low": np.minimum(opens, closes) - half_wick,
            "close": closes,
        }
    )


# ==============================================================================
# 1. ScreenerRank <= 6 without pre-ranking ADX filtering and without backfill #7+
# ==============================================================================
def test_screener_cuts_at_rank_6_without_backfill(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Из 10 кандидатов в Analyzer доходят строго ранги 1..6 (config.MAX_SCREENER_RANK == 6);
    ADX не фильтруется до присвоения ранга; даже если 3 из 6 отклонены по ADX >= 30,
    ранг #7 не подтягивается, а порядок сигналов остаётся по screener_rank (не confidence_score).
    """
    assert getattr(config, "MAX_SCREENER_RANK", None) == 6
    screener_mod, analyzer_mod, _ = _load_strategy_modules(monkeypatch)

    tickers = [
        "EURUSD=X",
        "GBPUSD=X",
        "USDJPY=X",
        "USDCHF=X",
        "AUDUSD=X",
        "USDCAD=X",
        "NZDUSD=X",
        "XAUUSD",
        "XAGUSD",
        "XPTUSD",
    ]
    base_prices = {
        "EURUSD=X": 1.1000,
        "GBPUSD=X": 1.2600,
        "USDJPY=X": 150.00,
        "USDCHF=X": 0.8800,
        "AUDUSD=X": 0.6500,
        "USDCAD=X": 1.3600,
        "NZDUSD=X": 0.6000,
        "XAUUSD": 2650.0,
        "XAGUSD": 30.0,
        "XPTUSD": 950.0,
    }
    # Ранги 2, 4, 6 (индексы 1, 3, 5) имеют перегретый тренд ADX >= 30;
    # ранги 1, 3, 5 и 7..10 — нормальный ADX < 30.
    high_adx_tickers = {tickers[1], tickers[3], tickers[5]}

    pairs_1h: Dict[str, pd.DataFrame] = {}
    pairs_15m: Dict[str, pd.DataFrame] = {}
    for sym in tickers:
        px = base_prices[sym]
        scale = px * 0.001
        if sym in high_adx_tickers:
            pairs_1h[sym] = _make_trending_ohlc(config.MACRO_LOOKBACK, px, freq="1h", step=scale * 0.6, wick=scale)
        else:
            pairs_1h[sym] = _make_oscillating_ohlc(config.MACRO_LOOKBACK, px, freq="1h", amp=scale * 2.0, wick=scale * 1.2)
        last_px = float(pairs_1h[sym]["close"].iloc[-1])
        pairs_15m[sym] = _make_oscillating_ohlc(config.MICRO_LOOKBACK, last_px, freq="15min", amp=scale * 0.5, wick=scale * 0.4)

    # Мокаем Screener так, чтобы quality_score строго убывал от tickers[0] к tickers[9]
    monkeypatch.setattr(screener_mod, "compute_vol_percentile_1h", lambda df, period=24: 70.0)
    monkeypatch.setattr(analyzer_mod, "compute_vol_percentile_1h", lambda df, period=24: 70.0)

    def fake_batch_ensemble(df_list, current_prices, atrs=None, **kwargs):
        results = []
        for pos, (df_i, curr_px) in enumerate(zip(df_list, current_prices)):
            # Вычисляем индекс по начальному уровню цены
            matched_idx = min(range(len(tickers)), key=lambda i: abs(float(df_i["close"].iloc[0]) - base_prices[tickers[i]]))
            atr_i = float(atrs[pos]) if (atrs is not None and pos < len(atrs) and atrs[pos] > 0) else curr_px * 0.002
            # Масштабируем ход в единицах ATR_1h: строго убывающий quality_score -> ранг = matched_idx + 1
            atr_mult = 12.0 - matched_idx * 0.9
            move = max(atr_i * atr_mult, curr_px * 0.005)
            pred_df = _make_pred_df(curr_px + move * 0.1, curr_px + move, config.MACRO_PRED_LEN, half_wick=atr_i * 0.05)
            results.append(
                {
                    "median_df": pred_df,
                    "directional_consensus": 1.0,
                    "iqr_atr_ratio": 0.05,
                }
            )
        return results

    monkeypatch.setattr(screener_mod, "predict_batch_ensemble", fake_batch_ensemble)

    screener = screener_mod.Screener.__new__(screener_mod.Screener)
    screener.device = "cpu"
    screener.predictor = None

    # Даже при запросе top_n=10 Screener обязан отрезать строго по MAX_SCREENER_RANK == 6
    # БЕЗ предварительной фильтрации ADX (высокий ADX на #2, #4, #6 сохраняет свои ранги!)
    top_candidates = screener.screen_pairs(pairs_data_1h=pairs_1h, top_n=10)
    assert len(top_candidates) == 6
    assert [c["ticker"] for c in top_candidates] == tickers[:6]
    assert [c["screener_rank"] for c in top_candidates] == [1, 2, 3, 4, 5, 6]

    # Теперь проверяем Analyzer даже если ему напрямую передать все 10 кандидатов (1..10):
    # - доходят только ранги 1..6 (ранги 7..10 НЕ анализируются и НЕ добираются взамен отклонённых по ADX!)
    # - 3 кандидата с высоким ADX (#2, #4, #6) отклоняются в NEUTRAL (ADX_TOO_HIGH)
    # - 3 прошедших (#1, #3, #5) сохраняют исходный порядок по screener_rank (не пересортировываются по confidence_score)
    all_10_candidates = [
        {
            "ticker": sym,
            "display_name": sym.replace("=X", ""),
            "direction": "LONG",
            "expected_return_pct": 1.5,
            "expected_pips": 100.0,
            "screener_rank": idx,
        }
        for idx, sym in enumerate(tickers, 1)
    ]

    analyzed_tickers_base: List[str] = []

    def fake_predict_ensemble(df, current_price, pred_len, **kwargs):
        # Определяем инструмент по цене
        matched_sym = min(tickers, key=lambda s: abs(float(pairs_1h[s]["close"].iloc[-1]) - current_price))
        if len(df) == config.MACRO_LOOKBACK:
            analyzed_tickers_base.append(matched_sym)
            # Даём рангу #5 намеренно более высокий консенсус/уверенность, чем рангу #1
            cons = 0.98 if matched_sym == tickers[4] else 0.80
            pred_df = _make_pred_df(current_price * 1.001, current_price * 1.015, pred_len, half_wick=current_price * 0.0002)
            return {
                "median_df": pred_df,
                "median_direction": "LONG",
                "directional_consensus": cons,
                "iqr_atr_ratio": 0.05,
                "median_return_pct": 1.5,
                "passed": True,
                "direction": "LONG",
            }
        pred_df = _make_pred_df(current_price, current_price * 1.003, pred_len, half_wick=current_price * 0.0001)
        return {
            "median_df": pred_df,
            "median_direction": "LONG",
            "directional_consensus": 0.90,
            "iqr_atr_ratio": 0.05,
            "median_return_pct": 0.3,
            "passed": True,
            "direction": "LONG",
        }

    monkeypatch.setattr(analyzer_mod, "predict_ensemble", fake_predict_ensemble)

    analyzer = analyzer_mod.Analyzer.__new__(analyzer_mod.Analyzer)
    analyzer.device = "cpu"
    analyzer.predictor = None

    def fake_levels(ticker, current_price, direction, macro_tp_price, df_5m, df_1h, pred_5m=None, **kwargs):
        atr_1h = analyzer._compute_atr(df_1h, period=24)
        sl_dist = 0.90 * atr_1h  # строго внутри [0.55, 1.30]
        if direction == "NEUTRAL":
            return {
                "entry_price": current_price,
                "take_profit": None,
                "stop_loss": None,
                "pullback_entry": None,
                "risk_pips": 0.0,
                "reward_pips": 0.0,
                "pullback_risk_pips": 0.0,
                "pullback_reward_pips": 0.0,
                "pullback_valid": False,
                "risk_reward_ratio": 0.0,
                "pullback_rrr": 0.0,
                "raw_risk_reward_ratio": 0.0,
                "spread_pips": 1.0,
                "spread_price": 0.05 * sl_dist,
                "adr_pips": 100.0,
                "atr_5m_pips": 10.0,
                "atr_5m": atr_1h * 0.3,
                "micro_slope_atr": 0.0,
                "micro_aligned": False,
                "predicted_stop_hit": False,
                "micro_valid": True,
            }
        return {
            "entry_price": current_price,
            "take_profit": current_price + 2.5 * sl_dist,
            "stop_loss": current_price - sl_dist,
            "pullback_entry": current_price - 0.2 * sl_dist,
            "risk_pips": 20.0,
            "reward_pips": 50.0,
            "pullback_risk_pips": 16.0,
            "pullback_reward_pips": 54.0,
            "pullback_valid": True,
            "risk_reward_ratio": 2.5,
            "pullback_rrr": 3.0,
            "raw_risk_reward_ratio": 2.6,
            "spread_pips": 1.0,
            "spread_price": 0.05 * sl_dist,  # 5% <= 15%
            "adr_pips": 100.0,
            "atr_5m_pips": 10.0,
            "atr_5m": atr_1h * 0.3,
            "micro_slope_atr": 0.15,
            "micro_aligned": True,
            "predicted_stop_hit": False,
            "micro_valid": True,
        }

    monkeypatch.setattr(analyzer, "calculate_micro_levels", fake_levels)

    signals = analyzer.analyze_candidates(
        top_candidates=all_10_candidates,
        pairs_data_1h=pairs_1h,
        pairs_data_5m=pairs_15m,
    )

    # Строго 6 результатов (ранги 1..6); ранг #7+ не подтянулся!
    assert len(signals) == 6
    assert [s["ticker"] for s in signals] == tickers[:6]
    assert [s["rank"] for s in signals] == [1, 2, 3, 4, 5, 6]
    assert [s["screener_rank"] for s in signals] == [1, 2, 3, 4, 5, 6]
    # Ни один инструмент с рангом #7..#10 не попадал в Kronos-base
    for sym_7plus in tickers[6:]:
        assert sym_7plus not in analyzed_tickers_base
    # 3 кандидата с ADX >= 30 (#2, #4, #6) отклонены в NEUTRAL с причиной ADX_TOO_HIGH (и не тратили Kronos-base)
    for high_idx in (1, 3, 5):
        assert signals[high_idx]["action"] == "NEUTRAL"
        assert "ADX_TOO_HIGH" in signals[high_idx]["reason"]
        assert tickers[high_idx] not in analyzed_tickers_base
    # Прошедшие (#1, #3, #5) активны и идут строго в порядке screener_rank (1, 3, 5), даже если conf(#5) > conf(#1)
    active_signals = [s for s in signals if s["action"] == "LONG"]
    assert [s["screener_rank"] for s in active_signals] == [1, 3, 5]
    assert active_signals[2]["confidence_score"] > active_signals[0]["confidence_score"]


# ==============================================================================
# 2. Boundary checks in Analyzer: ADX, SL/ATR corridor, Spread/SL (MARKET & WAIT_PULLBACK)
# ==============================================================================
@pytest.mark.parametrize("mode", ["MARKET", "WAIT_PULLBACK"])
def test_analyzer_enforces_adx_sl_atr_and_spread_ratio(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """
    Пограничные проверки B-soft в Analyzer для MARKET и WAIT_PULLBACK:
    - ADX = 29.9 (pass) vs 30.0 (reject ADX_TOO_HIGH) vs NaN (reject ADX_TOO_HIGH)
    - SL/ATR = 0.54 (reject SL_ATR_TOO_TIGHT) / 0.55 (pass) / 1.30 (pass) / 1.31 (reject SL_ATR_TOO_WIDE)
    - spread/SL = 0.15 (pass) vs 0.151 (reject SPREAD_TO_SL_TOO_HIGH)
    """
    assert getattr(config, "MAX_ADX_1H", None) == pytest.approx(30.0)
    assert getattr(config, "MIN_SL_ATR_1H", None) == pytest.approx(0.55)
    assert getattr(config, "MAX_SL_ATR_1H", None) == pytest.approx(1.30)
    assert getattr(config, "MAX_SPREAD_TO_SL_RATIO", None) == pytest.approx(0.15)

    _, analyzer_mod, _ = _load_strategy_modules(monkeypatch)
    ticker = "EURUSD=X"
    df_1h = _make_oscillating_ohlc(config.MACRO_LOOKBACK, 1.1000, freq="1h", amp=0.0020, wick=0.0015)
    df_15m = _make_oscillating_ohlc(config.MICRO_LOOKBACK, 1.1000, freq="15min", amp=0.0005, wick=0.0004)
    atr_1h_fixed = 0.01000  # 100.0 pips

    monkeypatch.setattr(analyzer_mod, "compute_vol_percentile_1h", lambda df, period=24: 75.0)
    monkeypatch.setattr(config, "MIN_RISK_REWARD_RATIO", 1.8)
    monkeypatch.setattr(config, "MIN_CONFIDENCE_SCORE", 55.0)

    def _run_case(*, adx_val: float, sl_atr_ratio: float, spread_to_sl_ratio: float) -> Dict[str, Any]:
        analyzer = analyzer_mod.Analyzer.__new__(analyzer_mod.Analyzer)
        analyzer.device = "cpu"
        analyzer.predictor = None

        monkeypatch.setattr(analyzer_mod.Analyzer, "_compute_adx", staticmethod(lambda df, period=14: adx_val))
        monkeypatch.setattr(
            analyzer_mod.Analyzer,
            "_compute_atr",
            staticmethod(lambda df, period=24: atr_1h_fixed if len(df) == config.MACRO_LOOKBACK else 0.00200),
        )

        curr_1h = float(df_1h["close"].iloc[-1])
        curr_15m = float(df_15m["close"].iloc[-1])
        pred_1h = _make_pred_df(curr_1h + 0.0010, curr_1h + 0.0250, config.MACRO_PRED_LEN, half_wick=0.0002)
        pred_15m = _make_pred_df(curr_15m, curr_15m + 0.0020, config.MICRO_PRED_LEN, half_wick=0.0001)

        call_no = {"n": 0}

        def fake_ens(*args, **kwargs):
            call_no["n"] += 1
            if call_no["n"] == 1:
                return {
                    "median_df": pred_1h,
                    "median_direction": "LONG",
                    "directional_consensus": 0.90,
                    "iqr_atr_ratio": 0.05,
                    "median_return_pct": 2.2,
                    "passed": True,
                    "direction": "LONG",
                }
            return {
                "median_df": pred_15m,
                "median_direction": "LONG",
                "directional_consensus": 0.90,
                "iqr_atr_ratio": 0.05,
                "median_return_pct": 0.2,
                "passed": True,
                "direction": "LONG",
            }

        monkeypatch.setattr(analyzer_mod, "predict_ensemble", fake_ens)

        actual_sl_dist = sl_atr_ratio * atr_1h_fixed
        spread_price = spread_to_sl_ratio * actual_sl_dist
        spread_pips = spread_price / 0.0001

        if mode == "MARKET":
            entry_px = 1.10000
            sl_px = round(entry_px - actual_sl_dist, 5)
            tp_px = round(entry_px + 2.5 * actual_sl_dist, 5)
            pb_px = round(entry_px - 0.2 * actual_sl_dist, 5)
            stub_lvl = {
                "entry_price": entry_px,
                "take_profit": tp_px,
                "stop_loss": sl_px,
                "pullback_entry": pb_px,
                "risk_pips": round(actual_sl_dist / 0.0001, 2),
                "reward_pips": round(2.5 * actual_sl_dist / 0.0001, 2),
                "pullback_risk_pips": round(0.8 * actual_sl_dist / 0.0001, 2),
                "pullback_reward_pips": round(2.7 * actual_sl_dist / 0.0001, 2),
                "pullback_valid": True,
                "risk_reward_ratio": 2.5,
                "pullback_rrr": 3.0,
                "raw_risk_reward_ratio": 2.6,
                "spread_pips": spread_pips,
                "spread_price": spread_price,
                "adr_pips": 150.0,
                "atr_5m_pips": 20.0,
                "atr_5m": 0.00200,
                "micro_slope_atr": 0.20,
                "micro_aligned": True,
                "predicted_stop_hit": False,
                "micro_valid": True,
            }
        else:
            # Для WAIT_PULLBACK намеренно разводим entry_price и pullback_entry (+20p),
            # чтобы доказать: проверяется именно |pullback_entry - stop_loss|, а не рыночный SL!
            entry_px = 1.10000
            pb_px = 1.09800
            sl_px = round(pb_px - actual_sl_dist, 5)
            tp_px = round(pb_px + 2.6 * actual_sl_dist, 5)
            stub_lvl = {
                "entry_price": entry_px,
                "take_profit": tp_px,
                "stop_loss": sl_px,
                "pullback_entry": pb_px,
                "risk_pips": round((entry_px - sl_px) / 0.0001, 2),
                "reward_pips": round((tp_px - entry_px) / 0.0001, 2),
                "pullback_risk_pips": round(actual_sl_dist / 0.0001, 2),
                "pullback_reward_pips": round(2.6 * actual_sl_dist / 0.0001, 2),
                "pullback_valid": True,
                "risk_reward_ratio": 1.35,  # < 1.8 -> переходим в WAIT_PULLBACK
                "pullback_rrr": 2.60,       # >= 1.8 -> валидная лимитка
                "raw_risk_reward_ratio": 1.45,
                "spread_pips": spread_pips,
                "spread_price": spread_price,
                "adr_pips": 150.0,
                "atr_5m_pips": 20.0,
                "atr_5m": 0.00200,
                "micro_slope_atr": 0.01,
                "micro_aligned": False,
                "predicted_stop_hit": False,
                "micro_valid": True,
            }

        def fake_calc_levels(*args, **kwargs):
            direction = kwargs.get("direction") if "direction" in kwargs else (args[2] if len(args) > 2 else "NEUTRAL")
            if direction == "NEUTRAL":
                return {
                    **stub_lvl,
                    "take_profit": None,
                    "stop_loss": None,
                    "pullback_entry": None,
                    "risk_pips": 0.0,
                    "reward_pips": 0.0,
                    "risk_reward_ratio": 0.0,
                    "pullback_rrr": 0.0,
                    "pullback_valid": False,
                }
            return dict(stub_lvl)

        monkeypatch.setattr(analyzer, "calculate_micro_levels", fake_calc_levels)
        cand = {
            "ticker": ticker,
            "display_name": "EUR/USD",
            "direction": "LONG",
            "expected_return_pct": 2.2,
            "expected_pips": 220.0,
            "screener_rank": 1,
        }
        res = analyzer.analyze_candidates([cand], {ticker: df_1h}, {ticker: df_15m})
        assert len(res) == 1
        return res[0]

    expected_pass = "LONG" if mode == "MARKET" else "WAIT_PULLBACK"

    # 1. ADX: 29.9 pass vs 30.0 reject vs NaN reject
    s_adx_ok = _run_case(adx_val=29.9, sl_atr_ratio=0.90, spread_to_sl_ratio=0.05)
    assert s_adx_ok["action"] == expected_pass

    s_adx_bad = _run_case(adx_val=30.0, sl_atr_ratio=0.90, spread_to_sl_ratio=0.05)
    assert s_adx_bad["action"] == "NEUTRAL"
    assert "ADX_TOO_HIGH" in s_adx_bad["reason"]

    s_adx_nan = _run_case(adx_val=float("nan"), sl_atr_ratio=0.90, spread_to_sl_ratio=0.05)
    assert s_adx_nan["action"] == "NEUTRAL"
    assert "ADX_TOO_HIGH" in s_adx_nan["reason"]

    # 2. SL/ATR corridor: 0.54 reject, 0.55 pass, 1.30 pass, 1.31 reject
    s_sl_tight = _run_case(adx_val=20.0, sl_atr_ratio=0.54, spread_to_sl_ratio=0.05)
    assert s_sl_tight["action"] == "NEUTRAL"
    assert "SL_ATR_TOO_TIGHT" in s_sl_tight["reason"]

    s_sl_min = _run_case(adx_val=20.0, sl_atr_ratio=0.55, spread_to_sl_ratio=0.05)
    assert s_sl_min["action"] == expected_pass

    s_sl_max = _run_case(adx_val=20.0, sl_atr_ratio=1.30, spread_to_sl_ratio=0.05)
    assert s_sl_max["action"] == expected_pass

    s_sl_wide = _run_case(adx_val=20.0, sl_atr_ratio=1.31, spread_to_sl_ratio=0.05)
    assert s_sl_wide["action"] == "NEUTRAL"
    assert "SL_ATR_TOO_WIDE" in s_sl_wide["reason"]

    # 3. Spread/SL ratio: 0.15 pass vs 0.151 reject
    s_sp_ok = _run_case(adx_val=20.0, sl_atr_ratio=1.00, spread_to_sl_ratio=0.15)
    assert s_sp_ok["action"] == expected_pass

    s_sp_bad = _run_case(adx_val=20.0, sl_atr_ratio=1.00, spread_to_sl_ratio=0.151)
    assert s_sp_bad["action"] == "NEUTRAL"
    assert "SPREAD_TO_SL_TOO_HIGH" in s_sp_bad["reason"]


# ==============================================================================
# 3. MT5Broker live spread gate: Market initial, Market retry (PRICE_CHANGED), Limit
# ==============================================================================
class _FakeMT5LiveSpread:
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_CONTEST = 1
    ACCOUNT_TRADE_MODE_REAL = 2
    SYMBOL_TRADE_MODE_DISABLED = 0
    SYMBOL_TRADE_MODE_FULL = 4
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    ORDER_TYPE_BUY_LIMIT = 2
    ORDER_TYPE_SELL_LIMIT = 3
    POSITION_TYPE_BUY = 0
    POSITION_TYPE_SELL = 1
    ORDER_FILLING_FOK = 0
    ORDER_FILLING_IOC = 1
    ORDER_FILLING_RETURN = 2
    ORDER_TIME_GTC = 0
    ORDER_TIME_SPECIFIED = 2
    SYMBOL_EXPIRATION_SPECIFIED = 4
    TRADE_ACTION_DEAL = 1
    TRADE_ACTION_PENDING = 5
    TRADE_RETCODE_PLACED = 10008
    TRADE_RETCODE_DONE = 10009
    TRADE_RETCODE_DONE_PARTIAL = 10010
    TRADE_RETCODE_PRICE_CHANGED = 10020

    def __init__(
        self,
        ticks_seq: List[SimpleNamespace],
        send_handler: Optional[Callable[[Dict[str, Any], int], SimpleNamespace]] = None,
    ) -> None:
        self._ticks_seq = list(ticks_seq)
        self._tick_idx = 0
        self._send_handler = send_handler
        self.order_send_calls: List[Dict[str, Any]] = []

    def initialize(self, **kwargs: Any) -> bool:
        return True

    def shutdown(self) -> None:
        pass

    def last_error(self) -> tuple:
        return (0, "OK")

    def terminal_info(self) -> SimpleNamespace:
        return SimpleNamespace(connected=True, trade_allowed=True)

    def account_info(self) -> SimpleNamespace:
        return SimpleNamespace(
            login=600123,
            server="Demo-Server",
            company="TestBroker",
            currency="USD",
            balance=10000.0,
            equity=10000.0,
            margin_free=50000.0,
            leverage=100,
            trade_mode=self.ACCOUNT_TRADE_MODE_DEMO,
        )

    def symbols_get(self) -> List[SimpleNamespace]:
        return [SimpleNamespace(name="EURUSD")]

    def symbol_select(self, name: str, enable: bool) -> bool:
        return name == "EURUSD"

    def symbol_info(self, name: str) -> Optional[SimpleNamespace]:
        if name != "EURUSD":
            return None
        return SimpleNamespace(
            name="EURUSD",
            digits=5,
            point=0.00001,
            trade_tick_size=0.00001,
            trade_tick_value=1.0,
            trade_tick_value_loss=1.0,
            trade_contract_size=100000.0,
            volume_min=0.01,
            volume_max=50.0,
            volume_step=0.01,
            filling_mode=2,
            trade_mode=self.SYMBOL_TRADE_MODE_FULL,
            trade_stops_level=0,
            trade_freeze_level=0,
            expiration_mode=self.SYMBOL_EXPIRATION_SPECIFIED,
        )

    def symbol_info_tick(self, name: str) -> Optional[SimpleNamespace]:
        if name != "EURUSD":
            return None
        idx = min(self._tick_idx, len(self._ticks_seq) - 1)
        tick = self._ticks_seq[idx]
        self._tick_idx += 1
        return tick

    def order_calc_margin(self, order_type: int, symbol: str, volume: float, price: float) -> float:
        return 10.0 * volume

    def order_calc_profit(self, action: int, symbol: str, volume: float, price_open: float, price_close: float) -> float:
        sign = 1.0 if action == self.ORDER_TYPE_BUY else -1.0
        return (price_close - price_open) * sign * 100000.0 * volume

    def positions_get(self, **kwargs: Any) -> tuple:
        return ()

    def orders_get(self, **kwargs: Any) -> tuple:
        return ()

    def history_deals_get(self, *args: Any, **kwargs: Any) -> tuple:
        return ()

    def order_send(self, request: Dict[str, Any]) -> SimpleNamespace:
        idx = len(self.order_send_calls)
        self.order_send_calls.append(dict(request))
        if self._send_handler is not None:
            return self._send_handler(request, idx)
        is_pending = request.get("action") == self.TRADE_ACTION_PENDING
        return SimpleNamespace(
            retcode=self.TRADE_RETCODE_PLACED if is_pending else self.TRADE_RETCODE_DONE,
            order=91000 + idx,
            deal=92000 + idx,
            price=request["price"],
            volume=request["volume"],
            comment="OK",
        )


def _make_mt5_broker(monkeypatch: pytest.MonkeyPatch, fake_mt5: _FakeMT5LiveSpread) -> mt5_broker.MT5Broker:
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake_mt5)
    monkeypatch.setattr(mt5_broker, "is_mt5_bridge_mode", lambda **kwargs: False)
    monkeypatch.setattr(mt5_broker.time, "sleep", lambda _s: None)
    db = TradeDatabase(db_path=":memory:", initial_balance=10000.0)
    return mt5_broker.MT5Broker(db=db, allow_live=False, dual_demo=False, max_order_retries=3)


def test_mt5_broker_live_spread_gate_blocks_market_retry_and_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Ночное 2x расширение живого спреда (live_spread / SL = 0.20 > 0.15):
    - place_market_order (попытка 0) отклоняется ДО order_send() с LIVE_SPREAD_TO_SL_TOO_HIGH и intent -> FAILED.
    - place_market_order на ретрае после 10020 PRICE_CHANGED при расширении спреда до 0.20
      отклоняется ДО повторного order_send() с LIVE_SPREAD_TO_SL_TOO_HIGH и intent -> FAILED.
    - place_limit_order при live_spread / |limit - SL| = 0.20 > 0.15 отклоняется ДО order_send()
      с LIVE_SPREAD_TO_SL_TOO_HIGH и intent -> FAILED.
    - Контроль границы: live_spread / SL = 0.15 проходит и для MARKET, и для LIMIT.
    """
    now_ts = int(time.time())
    now_utc = datetime(2026, 12, 23, 0, 0, 15, tzinfo=timezone.utc)
    exp_utc = now_utc + timedelta(hours=4)

    # --- Case 1: Market attempt 0 с живым спредом 4p на SL 20p (ratio = 0.20 > 0.15) ---
    fake_mkt_block = _FakeMT5LiveSpread(
        ticks_seq=[
            SimpleNamespace(bid=1.10000, ask=1.10020, time=now_ts),  # connect() offset probe
            SimpleNamespace(bid=1.10000, ask=1.10040, time=now_ts),  # attempt 0: 2x spread (4p), exec=1.10040, SL=1.09840 (20p) -> 0.20
        ]
    )
    broker_mkt_block = _make_mt5_broker(monkeypatch, fake_mkt_block)
    with pytest.raises(RuntimeError, match="LIVE_SPREAD_TO_SL_TOO_HIGH"):
        broker_mkt_block.place_market_order(
            ticker="EURUSD=X",
            symbol="EUR/USD",
            direction="LONG",
            entry_price=1.10020,
            stop_loss=1.09840,
            take_profit=1.10640,
            lot_size=0.50,
            risk_amount=100.0,
            risk_pips=20.0,
            spread_pips=2.0,
            now_utc=now_utc,
        )
    assert len(fake_mkt_block.order_send_calls) == 0
    assert broker_mkt_block.db.get_open_positions() == []
    assert broker_mkt_block.db.get_active_order_intents() == []
    mkt_intents = broker_mkt_block.db.get_order_intents()
    assert len(mkt_intents) == 1
    assert mkt_intents[0]["status"] == "FAILED"

    # --- Case 2: Market retry после 10020 PRICE_CHANGED, где спред расширился 2x -> 0.20 > 0.15 ---
    def price_changed_once(req: Dict[str, Any], attempt_idx: int) -> SimpleNamespace:
        return SimpleNamespace(
            retcode=_FakeMT5LiveSpread.TRADE_RETCODE_PRICE_CHANGED,
            order=0,
            deal=0,
            price=0.0,
            volume=0.0,
            comment="Price changed",
        )

    fake_mkt_retry = _FakeMT5LiveSpread(
        ticks_seq=[
            SimpleNamespace(bid=1.10000, ask=1.10020, time=now_ts),  # connect()
            SimpleNamespace(bid=1.10000, ask=1.10020, time=now_ts),  # attempt 0: spread=2p, SL=1.09820 (20p) -> 0.10 PASS
            SimpleNamespace(bid=1.09980, ask=1.10020, time=now_ts),  # retry 1: spread=4p (2x), exec=1.10020, SL=1.09820 (20p) -> 0.20 REJECT
        ],
        send_handler=price_changed_once,
    )
    broker_mkt_retry = _make_mt5_broker(monkeypatch, fake_mkt_retry)
    with pytest.raises(RuntimeError, match="LIVE_SPREAD_TO_SL_TOO_HIGH"):
        broker_mkt_retry.place_market_order(
            ticker="EURUSD=X",
            symbol="EUR/USD",
            direction="LONG",
            entry_price=1.10020,
            stop_loss=1.09820,
            take_profit=1.10620,
            lot_size=0.50,
            risk_amount=100.0,
            risk_pips=20.0,
            spread_pips=2.0,
            now_utc=now_utc,
        )
    assert len(fake_mkt_retry.order_send_calls) == 1  # только 1-я попытка; ретрай остановлен ДО order_send!
    assert broker_mkt_retry.db.get_open_positions() == []
    assert broker_mkt_retry.db.get_active_order_intents() == []
    retry_intents = broker_mkt_retry.db.get_order_intents()
    assert len(retry_intents) == 1
    assert retry_intents[0]["status"] == "FAILED"

    # --- Case 3: Limit order при ночном 2x спреде (4p / 20p = 0.20 > 0.15) ---
    fake_lim_block = _FakeMT5LiveSpread(
        ticks_seq=[
            SimpleNamespace(bid=1.10000, ask=1.10020, time=now_ts),  # connect()
            SimpleNamespace(bid=1.10000, ask=1.10040, time=now_ts),  # place_limit_order: spread=4p, |limit-SL|=20p -> 0.20 REJECT
        ]
    )
    broker_lim_block = _make_mt5_broker(monkeypatch, fake_lim_block)
    with pytest.raises(RuntimeError, match="LIVE_SPREAD_TO_SL_TOO_HIGH"):
        broker_lim_block.place_limit_order(
            ticker="EURUSD=X",
            symbol="EUR/USD",
            direction="LONG",
            limit_price=1.09900,
            stop_loss=1.09700,
            take_profit=1.10500,
            lot_size=0.50,
            risk_amount=100.0,
            risk_pips=20.0,
            spread_pips=2.0,
            expires_at_utc=exp_utc,
            now_utc=now_utc,
        )
    assert len(fake_lim_block.order_send_calls) == 0
    assert broker_lim_block.db.get_pending_orders() == []
    assert broker_lim_block.db.get_active_order_intents() == []
    lim_intents = broker_lim_block.db.get_order_intents()
    assert len(lim_intents) == 1
    assert lim_intents[0]["status"] == "FAILED"

    # --- Case 4: Контроль точной границы 0.15 (3p / 20p) проходит для MARKET и LIMIT ---
    fake_boundary_ok = _FakeMT5LiveSpread(
        ticks_seq=[
            SimpleNamespace(bid=1.10000, ask=1.10030, time=now_ts),  # connect()
            SimpleNamespace(bid=1.10000, ask=1.10030, time=now_ts),  # market: 3p / 20p = 0.15 PASS
            SimpleNamespace(bid=1.10000, ask=1.10030, time=now_ts),  # limit: 3p / 20p = 0.15 PASS
        ]
    )
    broker_ok = _make_mt5_broker(monkeypatch, fake_boundary_ok)
    mkt_ok = broker_ok.place_market_order(
        ticker="EURUSD=X",
        symbol="EUR/USD",
        direction="LONG",
        entry_price=1.10030,
        stop_loss=1.09830,
        take_profit=1.10630,
        lot_size=0.50,
        risk_amount=100.0,
        risk_pips=20.0,
        spread_pips=3.0,
        now_utc=now_utc,
    )
    assert mkt_ok["position_id"] > 0
    lim_ok = broker_ok.place_limit_order(
        ticker="EURUSD=X",
        symbol="EUR/USD",
        direction="LONG",
        limit_price=1.09900,
        stop_loss=1.09700,
        take_profit=1.10500,
        lot_size=0.50,
        risk_amount=100.0,
        risk_pips=20.0,
        spread_pips=3.0,
        expires_at_utc=exp_utc,
        now_utc=now_utc,
    )
    assert lim_ok["order_id"] > 0
    assert len(fake_boundary_ok.order_send_calls) == 2


# ==============================================================================
# 4. Backtest run_sig (T28) and run_metadata (T33) include all 5 strategy gates
# ==============================================================================
def test_backtest_run_sig_and_metadata_include_strategy_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Изменение любого из 5 порогов пакета B-soft + Rank <= 6 в config автоматически меняет
    compute_run_signature() (T28) и отражается в build_run_metadata() (T33).
    """
    _, _, gpu_backtest = _load_strategy_modules(monkeypatch)

    dummy_small = tmp_path / "Kronos-small"
    dummy_base = tmp_path / "Kronos-base"
    dummy_tok = tmp_path / "Kronos-Tokenizer-base"
    for d, payload in ((dummy_small, b"small"), (dummy_base, b"base"), (dummy_tok, b"tok")):
        d.mkdir(parents=True, exist_ok=True)
        (d / "model.safetensors").write_bytes(payload)

    meta_weight_kwargs = dict(
        small_model_path=str(dummy_small),
        base_model_path=str(dummy_base),
        tokenizer_path=str(dummy_tok),
    )

    sig_kwargs = dict(
        top_pct=0.25,
        scan_hours=[0, 6, 8],
        start_date="2026-01-01",
        end_date="2026-03-01",
        weights_dir="",
        disable_breakeven=False,
        unconstrained=False,
        server_utc_offset_hours=0.0,
        exclude_classes=["FOREX_CROSS"],
        dataset_hash="deadbeef12345678",
    )
    base_sig = gpu_backtest.compute_run_signature(**sig_kwargs)
    base_meta = gpu_backtest.build_run_metadata(
        dataset_hash="deadbeef12345678",
        run_sig=base_sig,
        git_commit="testsha",
        started_at_utc="2026-03-01T00:00:00+00:00",
        **meta_weight_kwargs,
    )

    params = base_meta["params"]
    assert params["max_screener_rank"] == 6
    assert params["max_adx_1h"] == pytest.approx(30.0)
    assert params["max_spread_to_sl_ratio"] == pytest.approx(0.15)
    assert params["min_sl_atr_1h"] == pytest.approx(0.55)
    assert params["max_sl_atr_1h"] == pytest.approx(1.30)

    mutations = [
        ("MAX_SCREENER_RANK", "max_screener_rank", 4),
        ("MAX_ADX_1H", "max_adx_1h", 28.0),
        ("MAX_SPREAD_TO_SL_RATIO", "max_spread_to_sl_ratio", 0.12),
        ("MIN_SL_ATR_1H", "min_sl_atr_1h", 0.60),
        ("MAX_SL_ATR_1H", "max_sl_atr_1h", 1.25),
    ]
    for cfg_attr, param_key, mutated_val in mutations:
        with monkeypatch.context() as mp:
            mp.setattr(config, cfg_attr, mutated_val)
            new_sig = gpu_backtest.compute_run_signature(**sig_kwargs)
            assert new_sig != base_sig, f"Changing config.{cfg_attr} did not change run_sig!"
            new_meta = gpu_backtest.build_run_metadata(
                dataset_hash="deadbeef12345678",
                run_sig=new_sig,
                git_commit="testsha",
                started_at_utc="2026-03-01T00:00:00+00:00",
                **meta_weight_kwargs,
            )
            assert new_meta["params"][param_key] == pytest.approx(mutated_val)


# ==============================================================================
# 5. Backtest portfolio parity & candidate_audit (T31) for strategy gates
# ==============================================================================
def test_backtest_portfolio_live_spread_gate_and_candidate_audit(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Паритет gpu_backtest.BacktestPortfolioEngine с live pre-trade гейтом spread/SL <= 15%
    и корректная фиксация причин отклонения B-soft в candidate_audit (T31).
    """
    _, _, gpu_backtest = _load_strategy_modules(monkeypatch)
    t_scan = datetime(2026, 2, 10, 0, 0, 0, tzinfo=timezone.utc)

    engine = gpu_backtest.BacktestPortfolioEngine(
        max_open_positions=3,
        risk_per_trade_pct=1.0,
        max_total_open_risk_pct=3.0,
    )
    engine.advance_to(t_scan)

    # Побарный ночной спайк спреда: 40 pts * 0.00001 = 0.00040 (4p) при SL = 20p -> ratio 0.20 > 0.15
    bars_wide = pd.DataFrame(
        [
            {
                "timestamps": pd.Timestamp(datetime(2026, 2, 10, 0, 0, 0) + timedelta(minutes=15 * i)),
                "open": 1.10000,
                "high": 1.10100,
                "low": 1.09950,
                "close": 1.10050,
                "spread": 40,
            }
            for i in range(4)
        ]
    )
    sig_eur = {
        "ticker": "EURUSD=X",
        "symbol": "EURUSD",
        "screener_rank": 1,
        "action": "LONG",
        "entry_price": 1.10000,
        "stop_loss": 1.09800,
        "take_profit": 1.10500,
        "confidence_score": 82.0,
        "directional_consensus": 0.90,
        "risk_reward_ratio": 2.5,
    }
    res_wide = engine.submit_signal(
        signal=sig_eur,
        future_15m=bars_wide,
        decision_time_utc=t_scan,
        spread_pips=1.0,
        slippage_pips=0.0,
        point=0.00001,
    )
    assert res_wide["accepted"] is False
    assert res_wide["reason"] == "LIVE_SPREAD_TO_SL_TOO_HIGH"
    assert len(engine.candidate_audit) == 1
    assert engine.candidate_audit[0]["decision"] == "REJECTED"
    assert engine.candidate_audit[0]["rejection_reason"] == "LIVE_SPREAD_TO_SL_TOO_HIGH"

    # На границе 30 pts * 0.00001 = 3p при SL = 20p -> ratio 0.15 <= 0.15 -> PASS
    bars_ok = bars_wide.copy()
    bars_ok["spread"] = 30
    res_ok = engine.submit_signal(
        signal=sig_eur,
        future_15m=bars_ok,
        decision_time_utc=t_scan,
        spread_pips=1.0,
        slippage_pips=0.0,
        point=0.00001,
    )
    assert res_ok["accepted"] is True
    assert engine.candidate_audit[-1]["decision"] == "ACCEPTED"
