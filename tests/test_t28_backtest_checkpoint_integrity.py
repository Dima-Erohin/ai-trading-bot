import contextlib
import importlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, List

import pandas as pd
import pytest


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


def _make_m15_bars(start_dt: datetime, prices: List[tuple]) -> pd.DataFrame:
    rows = []
    for i, (o, h, l, c) in enumerate(prices):
        ts = start_dt + timedelta(minutes=15 * i)
        rows.append({
            "timestamps": pd.Timestamp(ts),
            "open": float(o),
            "high": float(h),
            "low": float(l),
            "close": float(c),
            "volume": 0.0,
            "amount": 0.0,
        })
    return pd.DataFrame(rows)


def test_checkpoint_signature_rejects_mismatch_and_restores_active_portfolio(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """
    T28 (Y-3):
    1. Изменение commission_r, swap_r_per_day, breakeven_trigger_r или хэша данных меняет
       run_sig — несовместимый чекпоинт не загружается.
    2. Сериализация и восстановление чекпоинта при наличии активной открытой сделки,
       активной LIMIT-заявки и накопленного дневного убытка полностью восстанавливает
       их состояние без обнуления.
    """
    gpu_backtest = _load_gpu_backtest(monkeypatch)

    # --- Часть 1: run_sig чувствителен к commission_r, swap_r_per_day, breakeven_trigger_r и dataset_hash ---
    data_dir = tmp_path / "data"
    (data_dir / "1h").mkdir(parents=True)
    (data_dir / "15m").mkdir(parents=True)
    (data_dir / "universe_manifest.json").write_text(
        json.dumps({"version": 1, "instruments": [{"symbol": "EURUSD", "spread_pips": 0.5}]}),
        encoding="utf-8",
    )
    (data_dir / "1h" / "EURUSD.csv").write_text("timestamps,open,high,low,close\n2026-01-05 00:00:00,1.1,1.1,1.1,1.1\n", encoding="utf-8")
    (data_dir / "15m" / "EURUSD.csv").write_text("timestamps,open,high,low,close\n2026-01-05 00:00:00,1.1,1.1,1.1,1.1\n", encoding="utf-8")

    ds_hash_1 = gpu_backtest.compute_dataset_hash(data_dir)
    base_kwargs = dict(
        top_pct=0.25,
        scan_hours=[0, 6, 8],
        start_date="2026-01-01",
        end_date="2026-02-01",
        weights_dir="",
        disable_breakeven=False,
        unconstrained=False,
        server_utc_offset_hours=0.0,
        exclude_classes=["FOREX_CROSS"],
        slippage_pips=0.3,
        commission_r=0.02,
        swap_r_per_day=0.01,
        breakeven_trigger_r=1.0,
        dataset_hash=ds_hash_1,
        enable_open_risk=True,
        enable_equity_kill_switch=True,
        enable_reversal=True,
        enable_news_filter=False,
    )
    sig_base = gpu_backtest.compute_run_signature(**base_kwargs)
    assert sig_base != gpu_backtest.compute_run_signature(**{**base_kwargs, "commission_r": 0.05})
    assert sig_base != gpu_backtest.compute_run_signature(**{**base_kwargs, "swap_r_per_day": 0.03})
    assert sig_base != gpu_backtest.compute_run_signature(**{**base_kwargs, "breakeven_trigger_r": 1.5})
    assert sig_base != gpu_backtest.compute_run_signature(**{**base_kwargs, "enable_reversal": False})

    # Меняем данные в data_dir -> хэш датасета и run_sig обязаны измениться
    (data_dir / "universe_manifest.json").write_text(
        json.dumps({"version": 2, "instruments": [{"symbol": "EURUSD", "spread_pips": 0.8}]}),
        encoding="utf-8",
    )
    ds_hash_2 = gpu_backtest.compute_dataset_hash(data_dir)
    assert ds_hash_2 != ds_hash_1
    sig_new_data = gpu_backtest.compute_run_signature(**{**base_kwargs, "dataset_hash": ds_hash_2})
    assert sig_new_data != sig_base

    # --- Часть 2: сохранение и восстановление полного портфельного состояния ---
    t_06 = datetime(2026, 1, 5, 6, 0, 0, tzinfo=timezone.utc)
    t_08 = datetime(2026, 1, 5, 8, 0, 0, tzinfo=timezone.utc)

    engine = gpu_backtest.BacktestPortfolioEngine(
        max_open_positions=3,
        risk_per_trade_pct=1.0,
        max_total_open_risk_pct=3.0,
    )
    # Имитируем накопленный дневной убыток (-1.0R) и 1 последовательный стоп
    engine.daily_pnl_r["2026-01-05"] = -1.0
    engine.consec_losses_by_day["2026-01-05"] = 1

    # 1) Активная открытая сделка (EURUSD MARKET, закроется только в 10:15)
    bars_eur = _make_m15_bars(
        datetime(2026, 1, 5, 6, 0, 0),
        [(1.1000, 1.1020, 1.0990, 1.1010)] * 16 + [(1.1010, 1.1120, 1.1005, 1.1110)],
    )
    sig_eur = {
        "ticker": "EURUSD=X",
        "symbol": "EURUSD",
        "action": "LONG",
        "entry_price": 1.1000,
        "stop_loss": 1.0950,
        "take_profit": 1.1100,
        "confidence_score": 82.0,
        "directional_consensus": 0.90,
        "risk_reward_ratio": 2.0,
    }
    # 2) Активная ожидающая LIMIT-заявка (AUDJPY WAIT_PULLBACK, не исполняется до 10:00)
    bars_audjpy = _make_m15_bars(
        datetime(2026, 1, 5, 6, 0, 0),
        [(100.00, 100.20, 99.90, 100.10)] * 20,
    )
    sig_audjpy_limit = {
        "ticker": "AUDJPY=X",
        "symbol": "AUDJPY",
        "action": "WAIT_PULLBACK",
        "entry_price": 100.00,
        "pullback_entry": 99.60,
        "stop_loss": 99.20,
        "take_profit": 101.20,
        "confidence_score": 80.0,
        "directional_consensus": 0.85,
        "risk_reward_ratio": 4.0,
    }

    engine.advance_to(t_06)
    assert engine.submit_signal(sig_eur, bars_eur, t_06, spread_pips=0.0, slippage_pips=0.0)["accepted"]
    assert engine.submit_signal(sig_audjpy_limit, bars_audjpy, t_06, spread_pips=0.0, slippage_pips=0.0)["accepted"]
    assert len(engine.active_sim_trades) == 2

    # Сохраняем чекпоинт
    slots_file = tmp_path / "checkpoint_slots.json"
    ckpt_file = tmp_path / "checkpoint_trades.jsonl"
    prior_closed_trade = {
        "decision_time_utc": "2026-01-05 00:00:00",
        "opened_at_utc": "2026-01-05 00:00:00",
        "closed_at_utc": "2026-01-05 02:15:00",
        "ticker": "USDCHF=X",
        "symbol": "USDCHF",
        "exit_reason": "SL",
        "pnl_r": -1.0,
    }
    gpu_backtest.save_backtest_checkpoint(
        slots_file=slots_file,
        ckpt_file=ckpt_file,
        run_sig=sig_base,
        done_slots={"2026-01-05 00:00:00", "2026-01-05 06:00:00"},
        portfolio_engine=engine,
        new_closed_trades=[prior_closed_trade],
    )

    # Попытка загрузки с НЕВЕРНЫМ run_sig должна отклонить чекпоинт и оставить движок пустым
    engine_mismatch = gpu_backtest.BacktestPortfolioEngine(max_open_positions=3)
    trades_mm, slots_mm, ok_mm = gpu_backtest.load_backtest_checkpoint(
        slots_file=slots_file,
        ckpt_file=ckpt_file,
        run_sig=sig_new_data,
        portfolio_engine=engine_mismatch,
    )
    assert ok_mm is False
    assert trades_mm == []
    assert slots_mm == set()
    assert engine_mismatch.active_sim_trades == []
    assert engine_mismatch.daily_pnl_r == {}

    # Загрузка с ПРАВИЛЬНЫМ run_sig полностью восстанавливает сделки, активные позиции, лимитки и дневной убыток
    engine_restored = gpu_backtest.BacktestPortfolioEngine(max_open_positions=3)
    trades_ok, slots_ok, ok_restored = gpu_backtest.load_backtest_checkpoint(
        slots_file=slots_file,
        ckpt_file=ckpt_file,
        run_sig=sig_base,
        portfolio_engine=engine_restored,
    )
    assert ok_restored is True
    assert len(trades_ok) == 1
    assert slots_ok == {"2026-01-05 00:00:00", "2026-01-05 06:00:00"}
    assert len(engine_restored.active_sim_trades) == 2
    assert {t["order_mode"] for t in engine_restored.active_sim_trades} == {"MARKET", "LIMIT"}
    assert engine_restored.daily_pnl_r["2026-01-05"] == pytest.approx(-1.0, abs=1e-9)
    assert engine_restored.consec_losses_by_day["2026-01-05"] == 1

    # Проверяем, что восстановленная лимитка AUDJPY всё ещё блокирует AUDUSD в 08:00
    engine_restored.advance_to(t_08)
    ok_audusd, _ = engine_restored.can_open_trade("AUDUSD=X", t_08)
    assert ok_audusd is False
