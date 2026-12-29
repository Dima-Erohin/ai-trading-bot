"""
Тесты передачи живых спредов брокера (spread_pips_map) в Modal GPU,
логирования раннего отсева ADX_TOO_HIGH в Analyzer, сводки кандидатов
(candidates_summary) и идемпотентной миграции/сохранения scan_runs.details_json.
"""

from __future__ import annotations

import asyncio
import contextlib
import gzip
import importlib
import json
import logging
import math
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
import mt5_broker
from dashboard.data_reader import DashboardDataReader
from market_regime import get_spread_pips
from scheduler import AccountProfile, AutonomousRunner
from storage import TradeDatabase


def _load_analyzer_mod(monkeypatch: pytest.MonkeyPatch) -> Any:
    try:
        import torch  # type: ignore

        if not hasattr(torch, "no_grad"):
            monkeypatch.setattr(torch, "no_grad", contextlib.nullcontext, raising=False)
    except ImportError:
        fake_torch = ModuleType("torch")
        fake_torch.no_grad = contextlib.nullcontext  # type: ignore[attr-defined]
        fake_torch.cuda = SimpleNamespace(
            is_available=lambda: False,
            is_bf16_supported=lambda: False,
            empty_cache=lambda: None,
            OutOfMemoryError=RuntimeError,
        )  # type: ignore[attr-defined]
        fake_torch.amp = SimpleNamespace(autocast=lambda *a, **kw: contextlib.nullcontext())  # type: ignore[attr-defined]
        fake_torch.bfloat16 = "bf16"  # type: ignore[attr-defined]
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

    analyzer_mod = importlib.import_module("analyzer")
    if hasattr(analyzer_mod, "torch") and not hasattr(analyzer_mod.torch, "no_grad"):
        monkeypatch.setattr(analyzer_mod.torch, "no_grad", contextlib.nullcontext, raising=False)
    return analyzer_mod


def _make_oscillating_ohlc(
    n: int,
    base_price: float,
    freq: str = "1h",
    amp: float = 0.0020,
    wick: float = 0.0015,
) -> pd.DataFrame:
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
# 1. MT5Broker.collect_live_spreads_pips(): pip_size parity & anomaly guards
# ==============================================================================

def test_collect_live_spreads_pips_conversion_and_anomaly_filters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now_ts = int(time.time())
    broker_symbols = [
        "EURUSD",
        "USDJPY",
        "XAUUSD",
        "XAGUSD",
        "US500",
        "GER40",       # alias for DE40
        "US30",        # zero spread (ask == bid)
        "GBPUSD",      # inverted spread (ask < bid)
        "AUDUSD",      # bid <= 0
        "NZDUSD",      # missing tick (None)
        "USDCAD",      # NaN ask
    ]
    ticks: Dict[str, Optional[SimpleNamespace]] = {
        "EURUSD": SimpleNamespace(bid=1.10000, ask=1.10012, time=now_ts),   # 1.2p
        "USDJPY": SimpleNamespace(bid=150.000, ask=150.015, time=now_ts),   # 1.5p
        "XAUUSD": SimpleNamespace(bid=2650.00, ask=2650.25, time=now_ts),   # 2.5p (pip=0.1)
        "XAGUSD": SimpleNamespace(bid=30.000, ask=30.025, time=now_ts),     # 2.5p (pip=0.01)
        "US500": SimpleNamespace(bid=5900.00, ask=5900.60, time=now_ts),    # 0.6p (pip=1.0)
        "GER40": SimpleNamespace(bid=19500.0, ask=19501.5, time=now_ts),    # 1.5p (pip=1.0)
        "US30": SimpleNamespace(bid=42000.0, ask=42000.0, time=now_ts),     # 0.0p -> excluded
        "GBPUSD": SimpleNamespace(bid=1.26020, ask=1.26010, time=now_ts),   # ask < bid -> excluded
        "AUDUSD": SimpleNamespace(bid=0.0, ask=0.65010, time=now_ts),       # bid <= 0 -> excluded
        "NZDUSD": None,                                                     # missing -> excluded
        "USDCAD": SimpleNamespace(bid=1.36000, ask=float("nan"), time=now_ts),  # NaN -> excluded
    }

    class _FakeMT5Spreads:
        ACCOUNT_TRADE_MODE_DEMO = 0
        ACCOUNT_TRADE_MODE_CONTEST = 1
        ACCOUNT_TRADE_MODE_REAL = 2
        SYMBOL_TRADE_MODE_DISABLED = 0
        SYMBOL_TRADE_MODE_FULL = 4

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
                login=70001,
                server="Pepperstone-Demo",
                company="Pepperstone",
                currency="USD",
                balance=10000.0,
                equity=10000.0,
                margin_free=10000.0,
                leverage=100,
                trade_mode=self.ACCOUNT_TRADE_MODE_DEMO,
            )

        def symbols_get(self) -> list:
            return [SimpleNamespace(name=s, visible=True, trade_mode=4) for s in broker_symbols]

        def symbol_select(self, sym: str, enable: bool = True) -> bool:
            return sym in broker_symbols

        def symbol_info(self, sym: str) -> Optional[SimpleNamespace]:
            if sym not in broker_symbols:
                return None
            return SimpleNamespace(name=sym, visible=True, trade_mode=4)

        def symbol_info_tick(self, sym: str) -> Optional[SimpleNamespace]:
            return ticks.get(sym)

        def positions_get(self, **kwargs: Any) -> tuple:
            return ()

        def orders_get(self, **kwargs: Any) -> tuple:
            return ()

        def history_deals_get(self, *args: Any, **kwargs: Any) -> tuple:
            return ()

    fake = _FakeMT5Spreads()
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake)
    monkeypatch.setattr(mt5_broker, "is_mt5_bridge_mode", lambda **kwargs: False)

    db = TradeDatabase(":memory:", initial_balance=10000.0)
    broker = mt5_broker.MT5Broker(db=db, allow_live=False)
    try:
        res = broker.collect_live_spreads_pips([
            "EURUSD=X",
            "USDJPY=X",
            "XAUUSD",
            "XAGUSD",
            "US500",
            "DE40",
            "US30",
            "GBPUSD=X",
            "AUDUSD=X",
            "NZDUSD=X",
            "USDCAD=X",
            "UNKNOWNXYZ",
        ])
        assert res["EURUSD=X"] == pytest.approx(1.2, abs=1e-4)
        assert res["USDJPY=X"] == pytest.approx(1.5, abs=1e-4)
        assert res["XAUUSD"] == pytest.approx(2.5, abs=1e-4)
        assert res["XAGUSD"] == pytest.approx(2.5, abs=1e-4)
        assert res["US500"] == pytest.approx(0.6, abs=1e-4)
        assert res["DE40"] == pytest.approx(1.5, abs=1e-4)

        # All anomalous / missing symbols excluded so Analyzer falls back to SPREAD_PIPS
        for excluded in ("US30", "GBPUSD=X", "AUDUSD=X", "NZDUSD=X", "USDCAD=X", "UNKNOWNXYZ"):
            assert excluded not in res

        # Transport error mid-loop must not crash and returns collected subset safely
        def _boom_tick(sym: str) -> Optional[SimpleNamespace]:
            if sym == "USDJPY":
                raise EOFError("RPyC stream closed")
            return ticks.get(sym)

        fake.symbol_info_tick = _boom_tick  # type: ignore[method-assign]
        partial = broker.collect_live_spreads_pips(["EURUSD=X", "USDJPY=X", "XAUUSD"])
        assert partial == {"EURUSD=X": pytest.approx(1.2, abs=1e-4)}
    finally:
        db.close()


# ==============================================================================
# 2. Analyzer: live spread_pips_map impact + ADX_TOO_HIGH INFO log + summary
# ==============================================================================

def test_analyzer_live_spread_rejects_and_static_fallback_and_adx_log(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    analyzer_mod = _load_analyzer_mod(monkeypatch)
    monkeypatch.setattr(analyzer_mod, "compute_vol_percentile_1h", lambda df, period=24: 75.0)
    monkeypatch.setattr(config, "MIN_RISK_REWARD_RATIO", 1.8)
    monkeypatch.setattr(config, "MIN_CONFIDENCE_SCORE", 55.0)

    # 1) USDSEK=X: static SPREAD_PIPS is 25.0p, live spread is 150.0p -> fails spread/SL <= 15%!
    assert get_spread_pips("USDSEK=X") == pytest.approx(25.0)
    df_1h_sek = _make_oscillating_ohlc(config.MACRO_LOOKBACK, 10.5000, freq="1h", amp=0.09, wick=0.04)
    df_15m_sek = _make_oscillating_ohlc(config.MICRO_LOOKBACK, float(df_1h_sek["close"].iloc[-1]), freq="15min", amp=0.008, wick=0.004)
    atr_1h_fixed = 0.0800  # 800 pips; SL ~ 0.55..0.9*ATR; 25p passes (<=15%), 150p fails (>15%)!

    # 2) XPTUSD: ADX >= 30 -> early ADX_TOO_HIGH rejection with INFO log
    df_1h_xpt = _make_trending_ohlc(config.MACRO_LOOKBACK, 950.0, freq="1h", step=2.5, wick=1.0)
    df_15m_xpt = _make_oscillating_ohlc(config.MICRO_LOOKBACK, float(df_1h_xpt["close"].iloc[-1]), freq="15min", amp=1.0, wick=0.5)

    # 3) EURUSD=X: model disagreement (Small LONG vs Base SHORT)
    df_1h_eur = _make_oscillating_ohlc(config.MACRO_LOOKBACK, 1.1000, freq="1h", amp=0.0020, wick=0.0015)
    df_15m_eur = _make_oscillating_ohlc(config.MICRO_LOOKBACK, float(df_1h_eur["close"].iloc[-1]), freq="15min", amp=0.0004, wick=0.0003)

    analyzer = analyzer_mod.Analyzer.__new__(analyzer_mod.Analyzer)
    analyzer.device = "cpu"
    analyzer.predictor = None

    orig_compute_adx = analyzer_mod.Analyzer._compute_adx

    def _stub_adx(df: pd.DataFrame, period: int = 14) -> float:
        last_c = float(df["close"].iloc[-1])
        if last_c > 500.0:
            return 34.25  # XPTUSD -> ADX_TOO_HIGH
        return 18.5

    def _stub_atr(df: pd.DataFrame, period: int = 24) -> float:
        last_c = float(df["close"].iloc[-1])
        if 5.0 < last_c < 20.0 and len(df) == config.MACRO_LOOKBACK:
            return atr_1h_fixed
        if 5.0 < last_c < 20.0:
            return 0.0150
        return 0.0050 if len(df) == config.MACRO_LOOKBACK else 0.0012

    monkeypatch.setattr(analyzer_mod.Analyzer, "_compute_adx", staticmethod(_stub_adx))
    monkeypatch.setattr(analyzer_mod.Analyzer, "_compute_atr", staticmethod(_stub_atr))

    def _stub_predict_ensemble(df: pd.DataFrame, current_price: float, pred_len: int, **kwargs: Any) -> Dict[str, Any]:
        # EURUSD (~1.1) -> Base disagrees (SHORT while Small is LONG)
        if current_price < 3.0 and len(df) == config.MACRO_LOOKBACK:
            pred_df = _make_pred_df(current_price - 0.001, current_price - 0.015, pred_len, half_wick=0.0002)
            return {
                "median_df": pred_df,
                "median_direction": "SHORT",
                "directional_consensus": 0.90,
                "iqr_atr_ratio": 0.05,
                "median_return_pct": -1.3,
                "passed": True,
                "direction": "SHORT",
            }
        # USDSEK (~10.5) -> strong linear LONG trend on 1h & aligned 15m
        if len(df) == config.MACRO_LOOKBACK:
            pred_df = _make_pred_df(current_price + 0.01, current_price + 0.30, pred_len, half_wick=0.001)
            return {
                "median_df": pred_df,
                "median_direction": "LONG",
                "directional_consensus": 0.95,
                "iqr_atr_ratio": 0.05,
                "median_return_pct": 2.8,
                "passed": True,
                "direction": "LONG",
            }
        pred_df = _make_pred_df(current_price, current_price + 0.03, pred_len, half_wick=0.0005)
        return {
            "median_df": pred_df,
            "median_direction": "LONG",
            "directional_consensus": 0.95,
            "iqr_atr_ratio": 0.05,
            "median_return_pct": 0.28,
            "passed": True,
            "direction": "LONG",
        }

    monkeypatch.setattr(analyzer_mod, "predict_ensemble", _stub_predict_ensemble)

    candidates = [
        {"ticker": "USDSEK=X", "display_name": "USD/SEK", "direction": "LONG", "expected_return_pct": 2.8, "screener_rank": 1},
        {"ticker": "XPTUSD", "display_name": "XPT/USD", "direction": "SHORT", "expected_return_pct": -1.9, "screener_rank": 2},
        {"ticker": "EURUSD=X", "display_name": "EUR/USD", "direction": "LONG", "expected_return_pct": 1.4, "screener_rank": 3},
    ]
    pairs_1h = {"USDSEK=X": df_1h_sek, "XPTUSD": df_1h_xpt, "EURUSD=X": df_1h_eur}
    pairs_15m = {"USDSEK=X": df_15m_sek, "XPTUSD": df_15m_xpt, "EURUSD=X": df_15m_eur}

    # A) Without live spread (fallback to static 25.0p) -> USD/SEK passes!
    sigs_static = analyzer.analyze_candidates(
        top_candidates=candidates[:1],
        pairs_data_1h=pairs_1h,
        pairs_data_5m=pairs_15m,
        spread_pips_map={"USDSEK=X": 0.0},  # invalid 0.0p -> static fallback
    )
    assert len(sigs_static) == 1
    assert sigs_static[0]["action"] == "LONG"
    assert sigs_static[0]["spread_pips"] == pytest.approx(25.0)
    assert sigs_static[0]["spread_source"] == "static"
    assert analyzer.last_candidates_summary[0]["verdict"] == "ACTIONABLE"
    assert analyzer.last_candidates_summary[0]["reject_reason"] is None
    assert analyzer.last_candidates_summary[0]["spread_source"] == "static"

    # B) With live spread 150.0p on USD/SEK + ADX_TOO_HIGH on XPT/USD + MODEL_DISAGREEMENT on EUR/USD
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="Analyzer"):
        sigs_live = analyzer.analyze_candidates(
            top_candidates=candidates,
            pairs_data_1h=pairs_1h,
            pairs_data_5m=pairs_15m,
            spread_pips_map={"USDSEK=X": 150.0, "XPTUSD": 8.5},
        )

    assert len(sigs_live) == 3

    # USD/SEK rejected due to live spread/SL > 15%
    sek = sigs_live[0]
    assert sek["action"] == "NEUTRAL"
    assert sek["rejection_code"] == "SPREAD_TO_SL_TOO_HIGH"
    assert sek["spread_pips"] == pytest.approx(150.0)
    assert sek["spread_source"] == "live"
    assert sek["spread_to_sl_ratio"] is not None and sek["spread_to_sl_ratio"] > 0.15

    # XPT/USD rejected early on ADX_TOO_HIGH AND logged at INFO level
    xpt = sigs_live[1]
    assert xpt["action"] == "NEUTRAL"
    assert xpt["rejection_code"] == "ADX_TOO_HIGH"
    assert xpt["adx_1h"] == pytest.approx(34.25)
    assert xpt["spread_pips"] == pytest.approx(8.5)
    assert xpt["spread_source"] == "live"

    info_logs = "\n".join(r.message for r in caplog.records if r.levelno == logging.INFO)
    assert "XPT/USD" in info_logs
    assert "ADX_TOO_HIGH" in info_logs
    assert "34.25" in info_logs
    assert "SHORT" in info_logs

    # EUR/USD rejected on MODEL_DISAGREEMENT with static fallback spread
    eur = sigs_live[2]
    assert eur["action"] == "NEUTRAL"
    assert eur["rejection_code"] == "MODEL_DISAGREEMENT"
    assert eur["spread_source"] == "static"

    # Verify structured candidates_summary contract
    summary = analyzer.last_candidates_summary
    assert len(summary) == 3
    assert summary[0]["rank"] == 1
    assert summary[0]["symbol"] == "USD/SEK"
    assert summary[0]["verdict"] == "REJECTED"
    assert summary[0]["reject_reason"] == "SPREAD_TO_SL_TOO_HIGH"
    assert summary[0]["spread_pips"] == pytest.approx(150.0)
    assert summary[0]["spread_source"] == "live"

    assert summary[1]["rank"] == 2
    assert summary[1]["symbol"] == "XPT/USD"
    assert summary[1]["direction"] == "SHORT"
    assert summary[1]["verdict"] == "REJECTED"
    assert summary[1]["reject_reason"] == "ADX_TOO_HIGH"
    assert summary[1]["adx_1h"] == pytest.approx(34.25)
    assert summary[1]["r2"] is None
    assert summary[1]["spread_pips"] == pytest.approx(8.5)
    assert summary[1]["spread_source"] == "live"

    assert summary[2]["rank"] == 3
    assert summary[2]["symbol"] == "EUR/USD"
    assert summary[2]["verdict"] == "REJECTED"
    assert summary[2]["reject_reason"] == "MODEL_DISAGREEMENT"
    assert summary[2]["spread_source"] == "static"

    assert orig_compute_adx is not None


# ==============================================================================
# 3. Modal endpoint contract (optional spread_pips_map + candidates_summary)
# ==============================================================================

def _import_modal_inference_stubbed(monkeypatch: pytest.MonkeyPatch) -> Any:
    _load_analyzer_mod(monkeypatch)
    fake_modal = ModuleType("modal")

    class _FakeImage:
        @classmethod
        def debian_slim(cls, **kwargs: Any) -> "_FakeImage":
            return cls()

        def pip_install(self, *args: Any, **kwargs: Any) -> "_FakeImage":
            return self

        def env(self, *args: Any, **kwargs: Any) -> "_FakeImage":
            return self

        def add_local_file(self, *args: Any, **kwargs: Any) -> "_FakeImage":
            return self

        def add_local_dir(self, *args: Any, **kwargs: Any) -> "_FakeImage":
            return self

    class _FakeApp:
        def __init__(self, name: str) -> None:
            self.name = name

        def cls(self, **kwargs: Any):
            return lambda c: c

    fake_modal.Image = _FakeImage  # type: ignore[attr-defined]
    fake_modal.App = _FakeApp  # type: ignore[attr-defined]
    fake_modal.Volume = SimpleNamespace(from_name=lambda *a, **kw: object())  # type: ignore[attr-defined]
    fake_modal.Secret = SimpleNamespace(from_name=lambda *a, **kw: object())  # type: ignore[attr-defined]
    fake_modal.concurrent = lambda **kw: (lambda c: c)  # type: ignore[attr-defined]
    fake_modal.enter = lambda: (lambda fn: fn)  # type: ignore[attr-defined]
    fake_modal.fastapi_endpoint = lambda **kw: (lambda fn: fn)  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    sys.modules.pop("modal_inference", None)
    return importlib.import_module("modal_inference")


def test_modal_inference_scan_handles_optional_spread_map_and_returns_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mi = _import_modal_inference_stubbed(monkeypatch)
    monkeypatch.setenv("KRONOS_API_KEY", "unit-test-secret")

    # Verify Basket C names are unchanged
    assert mi.APP_NAME == "kronos-trading-inference"
    assert mi.WEIGHTS_VOLUME_NAME == "kronos-finetuned-weights"
    assert mi.API_SECRET_NAME == "kronos-api-secret"
    assert mi.KronosInferenceService.__name__ == "KronosInferenceService"

    captured_spread_maps: List[Optional[Dict[str, float]]] = []

    class _StubScreener:
        def __init__(self) -> None:
            self.last_screen_stats: Dict[str, int] = {}

        def screen_pairs(self, pairs_1h: Dict[str, pd.DataFrame], top_n: int = 6) -> List[Dict[str, Any]]:
            self.last_screen_stats = {
                "total_loaded": len(pairs_1h),
                "class_filtered": 0,
                "low_vol_filtered": 1,
                "screened_count": len(pairs_1h),
                "top_selected": 1,
            }
            return [{"ticker": "EURUSD=X", "display_name": "EUR/USD", "direction": "LONG", "screener_rank": 1}]

    class _StubAnalyzer:
        def analyze_candidates(
            self,
            top_candidates: List[Dict[str, Any]],
            pairs_data_1h: Dict[str, pd.DataFrame],
            pairs_data_5m: Dict[str, pd.DataFrame],
            spread_pips_map: Optional[Dict[str, float]] = None,
        ) -> List[Dict[str, Any]]:
            captured_spread_maps.append(spread_pips_map)
            sp = spread_pips_map.get("EURUSD=X") if spread_pips_map else 0.8
            src = "live" if (spread_pips_map and "EURUSD=X" in spread_pips_map) else "static"
            return [
                {
                    "rank": 1,
                    "screener_rank": 1,
                    "ticker": "EURUSD=X",
                    "symbol": "EUR/USD",
                    "action": "NEUTRAL",
                    "direction": "NEUTRAL",
                    "screener_direction": "LONG",
                    "confidence_score": 0.0,
                    "adx_1h": 35.1,
                    "macro_r2": 0.0,
                    "spread_pips": sp,
                    "spread_source": src,
                    "rejection_code": "ADX_TOO_HIGH",
                    "reason": "ADX_TOO_HIGH",
                }
            ]

    svc = mi.KronosInferenceService()
    svc.device = "cpu"
    svc.gpu_name = "Test-GPU"
    svc.logger = logging.getLogger("TestModal")
    svc.screener = _StubScreener()
    svc.analyzer = _StubAnalyzer()

    now_epoch = int(datetime(2026, 12, 29, 8, 0, tzinfo=timezone.utc).timestamp())
    ohlcv_payload = {
        "EURUSD=X": {
            "t": [now_epoch - 3600, now_epoch],
            "o": [1.1000, 1.1010],
            "h": [1.1020, 1.1030],
            "l": [1.0990, 1.1000],
            "c": [1.1010, 1.1020],
        }
    }

    class _FakeRequest:
        def __init__(self, body_dict: Dict[str, Any], use_gzip: bool = True) -> None:
            raw = json.dumps(body_dict).encode("utf-8")
            self._data = gzip.compress(raw) if use_gzip else raw
            self.headers = {
                "x-api-key": "unit-test-secret",
                "content-encoding": "gzip" if use_gzip else "",
            }

        async def body(self) -> bytes:
            return self._data

    # Case 1: With live spread_pips_map (including an invalid <= 0 entry that must be dropped)
    req_with_spreads = _FakeRequest(
        {
            "force_scan": True,
            "ohlcv_1h": ohlcv_payload,
            "ohlcv_15m": ohlcv_payload,
            "spread_pips_map": {"EURUSD=X": 1.35, "US30": 0.0, "BAD": -2.0},
        }
    )
    resp1 = asyncio.run(svc.scan(req_with_spreads))
    assert captured_spread_maps[0] == {"EURUSD=X": 1.35}
    assert resp1["gpu"] == "Test-GPU"
    assert resp1["scanned_pairs_count"] == 1
    assert len(resp1["signals"]) == 1
    assert resp1["screener_stats"]["low_vol_filtered"] == 1
    assert resp1["screener_stats"]["analyzed_count"] == 1
    assert len(resp1["candidates_summary"]) == 1
    assert resp1["candidates_summary"][0]["reject_reason"] == "ADX_TOO_HIGH"
    assert resp1["candidates_summary"][0]["spread_pips"] == pytest.approx(1.35)
    assert resp1["candidates_summary"][0]["spread_source"] == "live"

    # Case 2: Backward compatibility — request WITHOUT spread_pips_map
    req_legacy = _FakeRequest(
        {
            "force_scan": True,
            "ohlcv_1h": ohlcv_payload,
            "ohlcv_15m": ohlcv_payload,
        }
    )
    resp2 = asyncio.run(svc.scan(req_legacy))
    assert captured_spread_maps[1] is None
    assert resp2["candidates_summary"][0]["spread_source"] == "static"


# ==============================================================================
# 4. Scheduler: per-group spread_pips_map, optional candidates_summary, logs & DB
# ==============================================================================

def _make_small_df(base_price: float = 1.1000) -> pd.DataFrame:
    now = datetime(2026, 12, 29, 6, 0, tzinfo=timezone.utc).replace(tzinfo=None)
    times = [now - timedelta(hours=10 - i) for i in range(10)]
    return pd.DataFrame(
        {
            "timestamps": times,
            "open": [base_price] * 10,
            "high": [base_price + 0.0005] * 10,
            "low": [base_price - 0.0005] * 10,
            "close": [base_price + 0.0001] * 10,
        }
    )


def test_scheduler_sends_per_group_spreads_and_persists_summary_and_handles_legacy_modal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(config, "GROUP_SCANS_BY_BROKER", True)
    monkeypatch.setenv("TRADER_HEARTBEAT_PATH", str(tmp_path / ".heartbeat"))
    monkeypatch.setenv("TRADER_LIVE_STATE_PATH", str(tmp_path / ".live_state.json"))

    class _BrokerWithSpreads:
        def __init__(self, server: str, spreads: Dict[str, float]) -> None:
            self.server = server
            self._connected = True
            self._spreads = dict(spreads)

        def get_feed_group_key(self, default_server: str = "") -> str:
            return f"{self.server.lower()}|mode=0|tz=2"

        def collect_live_spreads_pips(self, symbols: List[str]) -> Dict[str, float]:
            return {s: self._spreads[s] for s in symbols if s in self._spreads}

        def get_cached_account_info(self) -> Dict[str, Any]:
            return {"balance": 10000.0, "equity": 10000.0, "floating_pnl": 0.0, "margin_free": 10000.0, "server": self.server}

        def get_cached_live_positions(self) -> Dict[int, Dict[str, Any]]:
            return {}

    class _SimpleDP:
        source = "mt5"

        def __init__(self, base_price: float) -> None:
            self._df = _make_small_df(base_price)

        def fetch_ohlcv(self, symbols, timeframe, lookback, **kwargs):
            return {s: self._df for s in symbols}

    class _NoopTM:
        def process_ai_signals(self, signals):
            return []

    db1 = TradeDatabase(tmp_path / "mt5_demo_1pct.db", initial_balance=10000.0, account_profile="demo_1pct")
    db2 = TradeDatabase(tmp_path / "mt5_demo_2pct.db", initial_balance=10000.0, account_profile="demo_2pct")

    rt1 = {
        "name": "demo_1pct",
        "label": "DEMO 1%",
        "risk_pct": 1.0,
        "profile": AccountProfile(name="demo_1pct", label="DEMO 1%", server="Pepperstone-Demo"),
        "db": db1,
        "broker": _BrokerWithSpreads("Pepperstone-Demo", {"EURUSD=X": 0.7, "GBPUSD=X": 1.1}),
        "risk_manager": None,
        "trade_manager": _NoopTM(),
        "status": "available",
        "available": True,
        "last_error": None,
        "last_tick_utc": None,
        "data_provider": _SimpleDP(1.1000),
    }
    rt2 = {
        "name": "demo_2pct",
        "label": "DEMO 2%",
        "risk_pct": 2.0,
        "profile": AccountProfile(name="demo_2pct", label="DEMO 2%", server="FxPro-MT5 Demo"),
        "db": db2,
        "broker": _BrokerWithSpreads("FxPro-MT5 Demo", {"EURUSD=X": 1.9, "GBPUSD=X": 2.4}),
        "risk_manager": None,
        "trade_manager": _NoopTM(),
        "status": "available",
        "available": True,
        "last_error": None,
        "last_tick_utc": None,
        "data_provider": _SimpleDP(1.5000),
    }

    runner = AutonomousRunner(
        broker_type="mt5",
        dual_demo=True,
        modal_endpoint_url="https://modal.example.test/scan",
        num_pairs=2,
    )
    runner._account_runtimes = [rt1, rt2]
    runner._refresh_primary_refs()
    runner._telegram = SimpleNamespace(
        send_event_alert=lambda *a, **kw: True,
        send_error_alert=lambda *a, **kw: True,
        send_tech_message=lambda *a, **kw: True,
        send_message=lambda *a, **kw: True,
        stop_polling=lambda: None,
    )

    sent_payloads: List[Dict[str, Any]] = []

    def _fake_post(url, data=None, headers=None, timeout=None):
        payload = json.loads(gzip.decompress(data).decode("utf-8"))
        sent_payloads.append(payload)
        first_sym = next(iter(payload["ohlcv_1h"].keys()))
        is_pep = payload["ohlcv_1h"][first_sym]["o"][0] < 1.3
        if is_pep:
            # New Modal response with candidates_summary & screener_stats (>6 items to test truncation to 6)
            resp = {
                "signals": [],
                "scanned_pairs_count": 2,
                "actionable_signals_count": 0,
                "waiting_signals_count": 0,
                "gpu": "L4",
                "screener_stats": {"total_loaded": 2, "low_vol_filtered": 0, "analyzed_count": 2},
                "candidates_summary": [
                    {"rank": 1, "symbol": "XPT/USD", "direction": "SHORT", "verdict": "REJECTED", "reject_reason": "ADX_TOO_HIGH", "confidence": 0.0, "adx_1h": 34.2, "r2": None, "spread_pips": 8.0, "spread_source": "live"},
                    {"rank": 2, "symbol": "NOK/JPY", "direction": "LONG", "verdict": "REJECTED", "reject_reason": "LOW_R2", "confidence": 35.0, "adx_1h": 21.0, "r2": 0.37, "spread_pips": 4.2, "spread_source": "live"},
                    {"rank": 3, "symbol": "GBP/USD", "direction": "SHORT", "verdict": "REJECTED", "reject_reason": "MODEL_DISAGREEMENT", "confidence": 20.0, "adx_1h": 19.5, "r2": 0.72, "spread_pips": 1.1, "spread_source": "live"},
                    {"rank": 4, "symbol": "EUR/USD", "direction": "LONG", "verdict": "REJECTED", "reject_reason": "LOW_RR", "confidence": 50.0, "adx_1h": 18.0, "r2": 0.80, "spread_pips": 0.7, "spread_source": "live"},
                    {"rank": 5, "symbol": "AUD/USD", "direction": "LONG", "verdict": "REJECTED", "reject_reason": "LOW_CONFIDENCE", "confidence": 48.0, "adx_1h": 22.0, "r2": 0.70, "spread_pips": 1.0, "spread_source": "static"},
                    {"rank": 6, "symbol": "USD/CHF", "direction": "SHORT", "verdict": "REJECTED", "reject_reason": "SPREAD_TO_SL_TOO_HIGH", "confidence": 65.0, "adx_1h": 20.0, "r2": 0.75, "spread_pips": 3.5, "spread_source": "live"},
                    {"rank": 7, "symbol": "EXTRA/ONE", "direction": "LONG", "verdict": "REJECTED", "reject_reason": "LOW_R2", "confidence": 30.0, "adx_1h": 15.0, "r2": 0.20, "spread_pips": 1.0, "spread_source": "static"},
                ],
            }
        else:
            # Legacy Modal response WITHOUT candidates_summary / screener_stats -> must NOT crash
            resp = {
                "signals": [],
                "scanned_pairs_count": 2,
                "actionable_signals_count": 0,
                "waiting_signals_count": 0,
                "gpu": "L4",
            }
        return SimpleNamespace(ok=True, status_code=200, text="{}", json=lambda: resp)

    monkeypatch.setattr(runner._http, "post", _fake_post)

    try:
        with caplog.at_level(logging.INFO, logger="AutonomousScheduler"):
            res = runner.run_scan(force_scan=True, slot_key="2026-12-29 08")
        assert res["partial_failure"] is False
        assert len(sent_payloads) == 2

        # Each feed group sent its own distinct broker spreads!
        assert sent_payloads[0]["spread_pips_map"]["EURUSD=X"] == pytest.approx(0.7)
        assert sent_payloads[1]["spread_pips_map"]["EURUSD=X"] == pytest.approx(1.9)

        # DB1 (Pepperstone) persisted live_spreads_count, screener, and top_candidates capped to 6
        runs1 = db1.get_scan_runs(limit=5)
        assert len(runs1) == 1
        d1 = runs1[0]["details"]
        assert d1["feed_group"] == "pepperstone-demo|mode=0|tz=2"
        assert d1["live_spreads_count"] == 2
        assert d1["screener"]["total_loaded"] == 2
        assert len(d1["top_candidates"]) == 6
        assert d1["top_candidates"][0]["symbol"] == "XPT/USD"
        assert d1["top_candidates"][0]["reject_reason"] == "ADX_TOO_HIGH"

        # DB2 (FxPro, legacy Modal response) saved cleanly with empty top_candidates and live_spreads_count=2
        runs2 = db2.get_scan_runs(limit=5)
        assert len(runs2) == 1
        d2 = runs2[0]["details"]
        assert d2["feed_group"] == "fxpro-mt5 demo|mode=0|tz=2"
        assert d2["live_spreads_count"] == 2
        assert d2["top_candidates"] == []

        # Concise top_summary and live_spreads appear in logs
        log_text = "\n".join(r.message for r in caplog.records)
        assert "live_spreads=2/2" in log_text
        assert "top_summary: XPT/USD:ADX_TOO_HIGH(34.2), NOK/JPY:LOW_R2(0.37), GBP/USD:MODEL_DISAGREEMENT" in log_text
    finally:
        runner.close()


# ==============================================================================
# 5. Legacy scan_runs DB migration (add details_json) + DashboardDataReader QA
# ==============================================================================

def test_scan_runs_details_json_migration_and_dashboard_reader_compatibility(tmp_path: Path) -> None:
    db_file = tmp_path / "mt5_demo_1pct.db"

    # Create a legacy DB where scan_runs exists WITHOUT details_json column
    raw_conn = sqlite3.connect(str(db_file))
    try:
        raw_conn.executescript(
            """
            CREATE TABLE scan_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                source TEXT NOT NULL,
                status TEXT NOT NULL,
                duration_sec REAL,
                symbols_loaded INTEGER NOT NULL DEFAULT 0,
                candidates_total INTEGER NOT NULL DEFAULT 0,
                candidates_passed INTEGER NOT NULL DEFAULT 0,
                orders_opened INTEGER NOT NULL DEFAULT 0,
                error_message TEXT
            );
            INSERT INTO scan_runs (
                timestamp_utc, source, status, duration_sec,
                symbols_loaded, candidates_total, candidates_passed, orders_opened, error_message
            ) VALUES (
                '2026-12-28T06:00:15+00:00', 'modal', 'ok', 8.4, 54, 6, 1, 1, NULL
            );
            """
        )
        raw_conn.commit()
    finally:
        raw_conn.close()

    # Opening via TradeDatabase migrates scan_runs idempotently without losing existing rows
    db = TradeDatabase(db_file, initial_balance=10000.0, account_profile="demo_1pct")
    try:
        cols = {
            str(r["name"])
            for r in db._conn.execute("PRAGMA table_info(scan_runs)").fetchall()
        }
        assert "details_json" in cols

        # Idempotency check: re-running migration does not raise
        db._migrate_scan_runs_columns()

        # Insert new scan_run with compact summary JSON
        db.record_scan_run(
            source="modal",
            status="ok",
            duration_sec=7.2,
            symbols_loaded=54,
            candidates_total=6,
            candidates_passed=0,
            orders_opened=0,
            details={
                "feed_group": "pepperstone-demo|mode=0|tz=2",
                "data_source": "DEMO 1%",
                "live_spreads_count": 51,
                "screener": {"total_loaded": 54, "low_vol_filtered": 18, "analyzed_count": 6},
                "top_candidates": [
                    {
                        "rank": 1,
                        "symbol": "XPT/USD",
                        "direction": "SHORT",
                        "verdict": "REJECTED",
                        "reject_reason": "ADX_TOO_HIGH",
                        "confidence": 0.0,
                        "adx_1h": 34.2,
                        "r2": None,
                        "spread_pips": 8.0,
                        "spread_source": "live",
                    }
                ],
            },
            timestamp_utc="2026-12-29T06:00:15+00:00",
        )

        runs = db.get_scan_runs(limit=10)
        assert len(runs) == 2
        assert runs[0]["details"]["live_spreads_count"] == 51
        assert runs[0]["details"]["top_candidates"][0]["reject_reason"] == "ADX_TOO_HIGH"
        # Legacy row preserved with details=None
        assert runs[1]["symbols_loaded"] == 54
        assert runs[1]["details"] is None

        integrity = db._conn.execute("PRAGMA integrity_check;").fetchone()[0]
        assert integrity == "ok"
    finally:
        db.close()

    # Regression check: DashboardDataReader reads migrated DB strictly in mode=ro without errors
    reader = DashboardDataReader(tmp_path)
    overview = reader.get_overview()
    assert overview["last_scan"] is not None
    assert overview["last_scan"]["symbols_loaded"] == 54

    events_resp = reader.get_events(account="all", limit=20)
    scan_events = [e for e in events_resp["events"] if e["kind"] == "scan"]
    assert len(scan_events) == 2
    assert scan_events[0]["details"]["meta"]["live_spreads_count"] == 51
    assert scan_events[0]["details"]["meta"]["top_candidates"][0]["symbol"] == "XPT/USD"
    assert scan_events[1]["details"]["meta"] is None
