import contextlib
import importlib
import sys
from types import ModuleType
from typing import Any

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


def test_sharpe_includes_sunday_closed_trades(monkeypatch: pytest.MonkeyPatch):
    """
    T29 (Y-4):
    На выборке сделок, включающей закрытие в воскресенье (+3.8758R, как GBPZAR на открытии рынка),
    сумма дневного ряда для Sharpe равна сумме pnl_r всех сделок, а изменение результата
    воскресной сделки реально меняет итоговый Sharpe.
    """
    gpu_backtest = _load_gpu_backtest(monkeypatch)

    # 2026-01-09 = Пятница, 2026-01-11 = Воскресенье, 2026-01-12 = Понедельник
    trades_with_sunday_win = [
        {"closed_at_utc": "2026-01-09 10:15:00", "exit_reason": "TP", "pnl_r": 1.5},
        {"closed_at_utc": "2026-01-11 22:15:00", "exit_reason": "TP", "pnl_r": 3.8758},  # Воскресенье!
        {"closed_at_utc": "2026-01-12 14:15:00", "exit_reason": "SL", "pnl_r": -1.0},
        {"closed_at_utc": "2026-01-13 11:15:00", "exit_reason": "TP", "pnl_r": 1.2},
    ]
    trades_with_sunday_loss = [
        {"closed_at_utc": "2026-01-09 10:15:00", "exit_reason": "TP", "pnl_r": 1.5},
        {"closed_at_utc": "2026-01-11 22:15:00", "exit_reason": "SL", "pnl_r": -1.0},  # Воскресенье!
        {"closed_at_utc": "2026-01-12 14:15:00", "exit_reason": "SL", "pnl_r": -1.0},
        {"closed_at_utc": "2026-01-13 11:15:00", "exit_reason": "TP", "pnl_r": 1.2},
    ]

    # 1. Дневной ряд не теряет воскресную сделку: sum(daily) == sum(pnl_r)
    daily = gpu_backtest.build_daily_returns_series(trades_with_sunday_win)
    expected_sum = sum(t["pnl_r"] for t in trades_with_sunday_win)
    assert float(daily.sum()) == pytest.approx(expected_sum, abs=1e-9)

    # 2. Изменение результата воскресной сделки реально меняет итоговый Sharpe
    st_win = gpu_backtest.aggregate_group_stats(trades_with_sunday_win)
    st_loss = gpu_backtest.aggregate_group_stats(trades_with_sunday_loss)
    assert st_win["sharpe_daily"] != st_loss["sharpe_daily"]
    assert st_win["sharpe_daily"] > st_loss["sharpe_daily"]
