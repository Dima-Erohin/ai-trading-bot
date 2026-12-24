import contextlib
import importlib
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, List, Tuple

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from broker import PaperBroker
from metrics import compute_calibrated_confidence
from risk_manager import RiskManager
from storage import TradeDatabase
from trade_manager import TradeManager


def _load_analyzer_and_backtest(monkeypatch: pytest.MonkeyPatch) -> Tuple[Any, Any]:
    try:
        import torch  # type: ignore
        if not hasattr(torch, "no_grad"):
            monkeypatch.setattr(torch, "no_grad", contextlib.nullcontext, raising=False)
    except ImportError:
        fake_torch = ModuleType("torch")
        fake_torch.no_grad = contextlib.nullcontext  # type: ignore[attr-defined]
        fake_model = ModuleType("model")
        fake_model.Kronos = object  # type: ignore[attr-defined]
        fake_model.KronosTokenizer = object  # type: ignore[attr-defined]
        fake_model.KronosPredictor = object  # type: ignore[attr-defined]
        fake_ensemble = ModuleType("ensemble")
        fake_ensemble.predict_ensemble = lambda *a, **kw: None  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "model", fake_model)
        monkeypatch.setitem(sys.modules, "ensemble", fake_ensemble)
    analyzer_mod = importlib.import_module("analyzer")
    if not hasattr(analyzer_mod.torch, "no_grad"):
        monkeypatch.setattr(analyzer_mod.torch, "no_grad", contextlib.nullcontext, raising=False)
    gpu_bt_mod = importlib.import_module("gpu_backtest")
    return analyzer_mod, gpu_bt_mod


def _make_ohlc_df(
    n: int,
    start_price: float,
    freq: str = "1h",
    step: float = 0.0001,
    spread_range: float = 0.0006,
) -> pd.DataFrame:
    ts = pd.date_range("2026-03-02 08:00:00", periods=n, freq=freq)
    closes = np.array([start_price + i * step for i in range(n)], dtype=np.float64)
    opens = np.concatenate(([start_price], closes[:-1]))
    highs = np.maximum(opens, closes) + spread_range
    lows = np.minimum(opens, closes) - spread_range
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


def test_wait_pullback_uses_pullback_rrr_and_exact_limit_risk(monkeypatch, tmp_path):
    """
    T25:
    1. Для WAIT_PULLBACK с рыночным RRR = 1.35 и лимитным pullback_rrr = 2.60
       итоговый confidence соответствует 2.60, а не 1.35.
    2. Расчёт risk_pips / денежного риска лимитного ордера в analyzer.py,
       trade_manager.py, PaperBroker и gpu_backtest.py совпадает и равен
       |limit_price - stop_loss| без двойного учёта спреда.
    """
    analyzer_mod, gpu_backtest = _load_analyzer_and_backtest(monkeypatch)
    Analyzer = analyzer_mod.Analyzer

    # ------------------------------------------------------------------
    # Часть 1: WAIT_PULLBACK должен считать confidence по pullback_rrr (2.60), а не по рыночному RRR (1.35)
    # ------------------------------------------------------------------
    ticker = "EURUSD=X"
    df_1h = _make_ohlc_df(max(config.MACRO_LOOKBACK, 120), 1.1000, freq="1h", step=0.0002, spread_range=0.0014)
    df_5m = _make_ohlc_df(max(config.MICRO_LOOKBACK, 120), float(df_1h["close"].iloc[-1]), freq="15min", step=0.00005, spread_range=0.0004)
    curr_1h = float(df_1h["close"].iloc[-1])
    curr_5m = float(df_5m["close"].iloc[-1])

    pred_1h_close = np.linspace(curr_1h + 0.0010, curr_1h + 0.0120, config.MACRO_PRED_LEN)
    pred_1h_df = pd.DataFrame(
        {
            "open": pred_1h_close - 0.0002,
            "high": pred_1h_close + 0.0004,
            "low": pred_1h_close - 0.0004,
            "close": pred_1h_close,
        }
    )
    pred_5m_close = np.linspace(curr_5m, curr_5m + 0.0015, config.MICRO_PRED_LEN)
    pred_5m_df = pd.DataFrame(
        {
            "open": pred_5m_close - 0.0001,
            "high": pred_5m_close + 0.0003,
            "low": pred_5m_close - 0.0003,
            "close": pred_5m_close,
        }
    )

    call_idx = {"n": 0}

    def fake_predict_ensemble(*args, **kwargs):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return {
                "median_df": pred_1h_df,
                "median_direction": "LONG",
                "directional_consensus": 0.90,
                "iqr_atr_ratio": 0.10,
                "median_return_pct": 1.0,
                "passed": True,
                "direction": "LONG",
            }
        return {
            "median_df": pred_5m_df,
            "median_direction": "LONG",
            "directional_consensus": 0.85,
            "iqr_atr_ratio": 0.10,
            "median_return_pct": 0.15,
            "passed": True,
            "direction": "LONG",
        }

    monkeypatch.setattr(analyzer_mod, "predict_ensemble", fake_predict_ensemble)
    monkeypatch.setattr(analyzer_mod, "compute_vol_percentile_1h", lambda df, period=24: 75.0)
    monkeypatch.setattr(analyzer_mod.Analyzer, "_compute_adx", staticmethod(lambda df, period=14: 20.0))
    monkeypatch.setattr(config, "MIN_RISK_REWARD_RATIO", 2.0)
    monkeypatch.setattr(config, "MIN_CONFIDENCE_SCORE", 55.0)

    analyzer = Analyzer.__new__(Analyzer)
    analyzer.predictor = None

    stub_levels = {
        "entry_price": round(curr_5m, 5),
        "take_profit": round(curr_5m + 0.0078, 5),
        "stop_loss": round(curr_5m - 0.0040, 5),
        "pullback_entry": round(curr_5m - 0.0010, 5),  # |limit - SL| = 30.0p
        "risk_pips": 45.0,
        "reward_pips": 60.0,
        "pullback_risk_pips": 30.0,
        "pullback_reward_pips": 78.0,
        "pullback_valid": True,
        "risk_reward_ratio": 1.35,
        "pullback_rrr": 2.60,
        "raw_risk_reward_ratio": 1.50,
        "spread_pips": 3.0,
        "adr_pips": 100.0,
        "atr_5m_pips": 10.0,
        "atr_5m": 0.0010,
        "micro_slope_atr": 0.05,
        "micro_aligned": False,
        "predicted_stop_hit": False,
        "micro_valid": True,
    }
    monkeypatch.setattr(analyzer, "calculate_micro_levels", lambda *args, **kwargs: dict(stub_levels))

    candidate = {
        "ticker": ticker,
        "display_name": "EUR/USD",
        "direction": "LONG",
        "expected_pips": 120.0,
        "expected_return_pct": float((pred_1h_close[-1] - curr_1h) / curr_1h * 100.0),
    }
    signals = analyzer.analyze_candidates(
        top_candidates=[candidate],
        pairs_data_1h={ticker: df_1h},
        pairs_data_5m={ticker: df_5m},
    )
    assert len(signals) == 1
    sig = signals[0]
    assert sig["action"] == "WAIT_PULLBACK"

    expected_conf_pullback = round(
        compute_calibrated_confidence(
            directional_consensus=0.90,
            trend_r2=sig["macro_r2"],
            forecast_sharpe=sig["forecast_sharpe"],
            mae_atr_ratio=sig["mae_atr_ratio"],
            small_base_ratio=1.0,
            micro_aligned=False,
            predicted_stop_hit=False,
            effective_rrr=2.60,
            min_rrr=2.0,
        ),
        1,
    )
    wrong_conf_market = round(
        compute_calibrated_confidence(
            directional_consensus=0.90,
            trend_r2=sig["macro_r2"],
            forecast_sharpe=sig["forecast_sharpe"],
            mae_atr_ratio=sig["mae_atr_ratio"],
            small_base_ratio=1.0,
            micro_aligned=False,
            predicted_stop_hit=False,
            effective_rrr=1.35,
            min_rrr=2.0,
        ),
        1,
    )
    assert expected_conf_pullback > wrong_conf_market
    assert sig["confidence_score"] == pytest.approx(expected_conf_pullback, abs=0.1)
    assert sig["risk_pips"] == pytest.approx(30.0, abs=0.1)

    # ------------------------------------------------------------------
    # Часть 2: Согласованный расчёт risk_pips / денежного риска лимитки во всех 4 модулях
    # (|limit_price - stop_loss| БЕЗ повторного + spread_price)
    # ------------------------------------------------------------------
    wide_spread_pips = 10.0
    monkeypatch.setattr(analyzer_mod, "get_spread_price", lambda t, p: wide_spread_pips * p)

    real_analyzer = Analyzer.__new__(Analyzer)
    real_analyzer.predictor = None

    # 2a. analyzer.py: calculate_micro_levels
    entry_px = 1.10000
    macro_tp = 1.11200
    lvl_df_1h = _make_ohlc_df(60, entry_px, freq="1h", step=0.0, spread_range=0.0020)
    lvl_df_5m = _make_ohlc_df(60, entry_px, freq="15min", step=0.0, spread_range=0.0008)
    levels = real_analyzer.calculate_micro_levels(
        ticker=ticker,
        current_price=entry_px,
        direction="LONG",
        macro_tp_price=macro_tp,
        df_5m=lvl_df_5m,
        df_1h=lvl_df_1h,
        pred_5m=None,
    )
    expected_pb_risk_pips = round((levels["pullback_entry"] - levels["stop_loss"]) / 0.0001, 1)
    assert levels["pullback_risk_pips"] == pytest.approx(expected_pb_risk_pips, abs=0.2)
    expected_pb_rrr = round(
        (levels["take_profit"] - levels["pullback_entry"]) / (levels["pullback_entry"] - levels["stop_loss"]),
        2,
    )
    assert levels["pullback_rrr"] == pytest.approx(expected_pb_rrr, abs=0.02)

    # 2b. trade_manager.py + 2c. PaperBroker: |limit - SL| = 30.0p, spread = 10.0p
    limit_px = 1.09900
    sl_px = 1.09600
    tp_px = 1.10800
    exact_risk_pips = 30.0

    db = TradeDatabase(str(tmp_path / "t25.db"), initial_balance=10000.0)
    broker = PaperBroker(db=db)
    rm = RiskManager(risk_per_trade_pct=1.0, max_open_positions=5)

    captured_sl_pips: List[float] = []
    orig_eval = rm.evaluate_trade_approval

    def spy_eval(*args, **kwargs):
        captured_sl_pips.append(float(kwargs["sl_pips"]))
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(rm, "evaluate_trade_approval", spy_eval)

    tm = TradeManager(broker=broker, risk_manager=rm, news_filter=None)
    now = datetime(2026, 3, 2, 12, 0, tzinfo=timezone.utc)
    limit_sig = {
        "ticker": ticker,
        "symbol": "EUR/USD",
        "action": "WAIT_PULLBACK",
        "direction": "LONG",
        "entry_price": 1.10000,
        "pullback_entry": limit_px,
        "stop_loss": sl_px,
        "take_profit": tp_px,
        "spread_pips": wide_spread_pips,
        "confidence_score": 80.0,
        "predicted_stop_hit": False,
        "risk_reward_ratio": 1.35,
        "pullback_rrr": 3.00,
    }
    tm.process_ai_signals([limit_sig], now_utc=now)
    assert len(captured_sl_pips) == 1
    assert captured_sl_pips[0] == pytest.approx(exact_risk_pips, abs=0.05)

    pending = broker.get_pending_orders()
    assert len(pending) == 1
    assert pending[0]["risk_pips"] == pytest.approx(exact_risk_pips, abs=0.05)

    fill_res = broker.fill_limit_order(pending[0]["id"], fill_price=limit_px, now_utc=now + timedelta(minutes=15))
    close_res = broker.close_position(fill_res["position_id"], exit_price=sl_px, exit_reason="SL", now_utc=now + timedelta(minutes=30))
    assert close_res["pnl_r"] == pytest.approx(-1.0, abs=1e-4)
    assert close_res["pnl_usd"] == pytest.approx(-float(pending[0]["risk_amount"]), abs=0.05)

    # 2d. gpu_backtest.py: simulate_signal для WAIT_PULLBACK
    future_15m = pd.DataFrame(
        {
            "timestamps": pd.date_range("2026-03-02 12:00:00", periods=3, freq="15min"),
            "open": [1.09950, 1.09850, 1.09650],
            "high": [1.09980, 1.09880, 1.09700],
            "low": [1.09780, 1.09550, 1.09500],
            "close": [1.09850, 1.09620, 1.09550],
        }
    )
    bt_res = gpu_backtest.simulate_signal_on_future(
        signal=limit_sig,
        future_15m=future_15m,
        decision_time_utc=now,
        spread_pips=wide_spread_pips,
        slippage_pips=0.0,
        commission_r=0.0,
    )
    assert bt_res is not None
    assert bt_res["exit_reason"] == "SL"
    assert bt_res["risk_pips"] == pytest.approx(exact_risk_pips, abs=0.05)
    assert bt_res["pnl_r"] == pytest.approx(-1.0, abs=1e-4)


def test_limit_geometry_guard_rejects_short_limit_within_spread(monkeypatch, tmp_path):
    """
    T25: Для SELL LIMIT дистанция (stop_loss - limit_price) обязана быть строго больше spread_price,
    иначе лимитка мгновенно закроется по Ask при активации.
    """
    _, gpu_backtest = _load_analyzer_and_backtest(monkeypatch)
    ticker = "EURUSD=X"
    spread_pips = 10.0  # 0.0010
    limit_px = 1.10000
    sl_px = 1.10080  # 8p <= 10p spread!
    tp_px = 1.09500
    now = datetime(2026, 3, 2, 12, 0, tzinfo=timezone.utc)

    # 1. PaperBroker.place_limit_order
    db = TradeDatabase(str(tmp_path / "t25_guard.db"), initial_balance=10000.0)
    broker = PaperBroker(db=db)
    with pytest.raises(ValueError, match="spread"):
        broker.place_limit_order(
            ticker=ticker,
            symbol="EUR/USD",
            direction="SHORT",
            limit_price=limit_px,
            stop_loss=sl_px,
            take_profit=tp_px,
            lot_size=0.1,
            risk_amount=100.0,
            risk_pips=8.0,
            spread_pips=spread_pips,
            expires_at_utc=now + timedelta(hours=4),
            now_utc=now,
        )

    # 2. TradeManager.process_signals
    rm = RiskManager(risk_per_trade_pct=1.0, max_open_positions=5)
    tm = TradeManager(broker=broker, risk_manager=rm, news_filter=None)
    bad_short_sig = {
        "ticker": ticker,
        "symbol": "EUR/USD",
        "action": "WAIT_PULLBACK",
        "direction": "SHORT",
        "entry_price": 1.09900,
        "pullback_entry": limit_px,
        "stop_loss": sl_px,
        "take_profit": tp_px,
        "spread_pips": spread_pips,
        "confidence_score": 85.0,
        "predicted_stop_hit": False,
        "risk_reward_ratio": 1.5,
        "pullback_rrr": 2.5,
    }
    tm.process_ai_signals([bad_short_sig], now_utc=now)
    assert len(broker.get_pending_orders()) == 0

    # 3. gpu_backtest.simulate_signal
    future_15m = pd.DataFrame(
        {
            "timestamps": pd.date_range("2026-03-02 12:00:00", periods=3, freq="15min"),
            "open": [1.09950, 1.09900, 1.09800],
            "high": [1.10020, 1.09950, 1.09850],
            "low": [1.09900, 1.09700, 1.09400],
            "close": [1.09920, 1.09800, 1.09500],
        }
    )
    bt_res = gpu_backtest.simulate_signal_on_future(
        signal=bad_short_sig,
        future_15m=future_15m,
        decision_time_utc=now,
        spread_pips=spread_pips,
        slippage_pips=0.0,
        commission_r=0.0,
    )
    assert bt_res is None
