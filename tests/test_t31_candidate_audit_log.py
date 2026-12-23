import contextlib
import importlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd
import pytest

from broker import PaperBroker
from risk_manager import RiskManager
from storage import TradeDatabase
from trade_manager import TradeManager


def _load_gpu_backtest(monkeypatch: pytest.MonkeyPatch) -> Any:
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
    return importlib.import_module("gpu_backtest")


def _make_m15_bars(start_dt: datetime, ohlc_list):
    rows = []
    for i, (op, hi, lo, cl) in enumerate(ohlc_list):
        rows.append(
            {
                "timestamps": pd.Timestamp(start_dt + timedelta(minutes=15 * i)),
                "open": float(op),
                "high": float(hi),
                "low": float(lo),
                "close": float(cl),
                "volume": 100.0,
            }
        )
    return pd.DataFrame(rows)


def test_candidates_and_rejection_reasons_recorded_in_backtest_and_live(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    gpu_backtest = _load_gpu_backtest(monkeypatch)
    # ------------------------------------------------------------------
    # 1. BacktestPortfolioEngine / gpu_backtest.py
    # ------------------------------------------------------------------
    t_scan = datetime(2026, 2, 10, 6, 0, 0, tzinfo=timezone.utc)
    engine = gpu_backtest.BacktestPortfolioEngine(
        max_open_positions=3,
        risk_per_trade_pct=1.0,
        max_total_open_risk_pct=1.0,  # 2-я сделка по другой паре будет отклонена по MAX_TOTAL_OPEN_RISK
        daily_max_loss_pct=3.0,
        enable_open_risk=True,
    )
    engine.advance_to(t_scan)

    bars_eur = _make_m15_bars(
        datetime(2026, 2, 10, 6, 0, 0),
        [(1.1000, 1.1020, 1.0990, 1.1010)] * 8,
    )
    bars_gbp = _make_m15_bars(
        datetime(2026, 2, 10, 6, 0, 0),
        [(1.2500, 1.2520, 1.2490, 1.2510)] * 8,
    )
    bars_jpy = _make_m15_bars(
        datetime(2026, 2, 10, 6, 0, 0),
        [(100.00, 100.20, 99.90, 100.10)] * 8,
    )

    sig_eur = {
        "ticker": "EURUSD=X",
        "symbol": "EURUSD",
        "rank": 1,
        "action": "LONG",
        "entry_price": 1.1000,
        "stop_loss": 1.0950,
        "take_profit": 1.1100,
        "confidence_score": 88.0,
        "directional_consensus": 0.90,
        "risk_reward_ratio": 2.0,
    }
    sig_gbp = {
        "ticker": "GBPUSD=X",
        "symbol": "GBPUSD",
        "rank": 2,
        "action": "LONG",
        "entry_price": 1.2500,
        "stop_loss": 1.2450,
        "take_profit": 1.2600,
        "confidence_score": 81.0,
        "directional_consensus": 0.85,
        "risk_reward_ratio": 2.0,
    }
    sig_audjpy = {
        "ticker": "AUDJPY=X",
        "symbol": "AUDJPY",
        "rank": 3,
        "action": "LONG",
        "entry_price": 100.00,
        "stop_loss": 99.50,
        "take_profit": 101.00,
        "confidence_score": 76.0,
        "directional_consensus": 0.80,
        "risk_reward_ratio": 2.0,
    }

    r1 = engine.submit_signal(sig_eur, bars_eur, t_scan, spread_pips=0.5, slippage_pips=0.1)
    assert r1["accepted"] is True

    # Для проверки валютной корзины временно увеличим риск-лимит, затем снова ограничим
    engine.max_total_open_risk_pct = 3.0
    r2 = engine.submit_signal(sig_gbp, bars_gbp, t_scan, spread_pips=0.5, slippage_pips=0.1)
    assert r2["accepted"] is False

    engine.max_total_open_risk_pct = 1.0
    r3 = engine.submit_signal(sig_audjpy, bars_jpy, t_scan, spread_pips=0.5, slippage_pips=0.1)
    assert r3["accepted"] is False

    assert hasattr(engine, "candidate_audit"), "BacktestPortfolioEngine must record candidate_audit"
    assert len(engine.candidate_audit) == 3

    rec1, rec2, rec3 = engine.candidate_audit
    for rec in (rec1, rec2, rec3):
        for field in (
            "decision_ts_utc",
            "symbol",
            "screener_rank",
            "action",
            "direction",
            "confidence_score",
            "rrr",
            "decision",
            "rejection_reason",
        ):
            assert field in rec, f"Missing field {field} in candidate_audit record"

    assert rec1["symbol"] == "EURUSD"
    assert rec1["screener_rank"] == 1
    assert rec1["decision"] == "ACCEPTED"
    assert not rec1["rejection_reason"]

    assert rec2["symbol"] == "GBPUSD"
    assert rec2["screener_rank"] == 2
    assert rec2["decision"] == "REJECTED"
    assert rec2["rejection_reason"] == "CURRENCY_CORRELATION"

    assert rec3["symbol"] == "AUDJPY"
    assert rec3["screener_rank"] == 3
    assert rec3["decision"] == "REJECTED"
    assert rec3["rejection_reason"] == "MAX_TOTAL_OPEN_RISK"

    # Проверка сохранения артефакта candidates.jsonl / candidates.csv
    jsonl_path = gpu_backtest.write_candidate_audit(engine.candidate_audit, tmp_path)
    assert jsonl_path.is_file()
    lines = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 3
    assert lines[0]["decision"] == "ACCEPTED"
    assert lines[1]["rejection_reason"] == "CURRENCY_CORRELATION"
    assert lines[2]["rejection_reason"] == "MAX_TOTAL_OPEN_RISK"
    assert (tmp_path / "candidates.csv").is_file()

    # ------------------------------------------------------------------
    # 2. Live TradeManager.process_ai_signals() + TradeDatabase signal_audit
    # ------------------------------------------------------------------
    db = TradeDatabase(db_path=":memory:", initial_balance=10000.0)
    quotes = {
        "EURUSD=X": {"bid": 1.1000, "ask": 1.1001, "mid": 1.10005, "spread_pips": 1.0},
        "GBPUSD=X": {"bid": 1.2500, "ask": 1.2501, "mid": 1.25005, "spread_pips": 1.0},
    }
    broker = PaperBroker(db=db, quote_provider=lambda tickers: {t: quotes[t] for t in tickers if t in quotes})
    rm = RiskManager(
        risk_per_trade_pct=1.0,
        max_open_positions=3,
        max_total_open_risk_pct=3.0,
        daily_max_loss_pct=3.0,
    )
    tm = TradeManager(broker=broker, risk_manager=rm)

    live_signals = [
        {
            "ticker": "EURUSD=X",
            "symbol": "EUR/USD",
            "rank": 1,
            "action": "LONG",
            "entry_price": 1.1000,
            "stop_loss": 1.0950,
            "take_profit": 1.1100,
            "confidence_score": 85.0,
            "risk_reward_ratio": 2.0,
            "spread_pips": 1.0,
        },
        {
            "ticker": "GBPUSD=X",
            "symbol": "GBP/USD",
            "rank": 2,
            "action": "LONG",
            "entry_price": 1.2500,
            "stop_loss": 1.2450,
            "take_profit": 1.2600,
            "confidence_score": 80.0,
            "risk_reward_ratio": 2.0,
            "spread_pips": 1.0,
        },
        {
            "ticker": "AUDJPY=X",
            "symbol": "AUD/JPY",
            "rank": 3,
            "action": "LONG",
            "entry_price": 100.00,
            "stop_loss": 101.00,  # Нарушена геометрия SL > Entry для LONG
            "take_profit": 102.00,
            "confidence_score": 78.0,
            "risk_reward_ratio": 2.0,
        },
    ]

    tm.process_ai_signals(live_signals, now_utc=t_scan)

    audit_rows = db.get_signal_audit(limit=20)
    assert len(audit_rows) == 3

    by_symbol = {r["symbol"]: r for r in audit_rows}
    assert by_symbol["EUR/USD"]["decision"] == "ACCEPTED"
    assert by_symbol["EUR/USD"]["rank"] == 1
    assert by_symbol["EUR/USD"]["action"] == "LONG"
    assert by_symbol["EUR/USD"]["confidence_score"] == pytest.approx(85.0)
    assert not by_symbol["EUR/USD"]["rejection_reason"]

    assert by_symbol["GBP/USD"]["decision"] == "REJECTED"
    assert by_symbol["GBP/USD"]["rank"] == 2
    assert by_symbol["GBP/USD"]["rejection_reason"] == "CURRENCY_CORRELATION"

    assert by_symbol["AUD/JPY"]["decision"] == "REJECTED"
    assert by_symbol["AUD/JPY"]["rank"] == 3
    assert by_symbol["AUD/JPY"]["rejection_reason"] == "INVALID_GEOMETRY"
