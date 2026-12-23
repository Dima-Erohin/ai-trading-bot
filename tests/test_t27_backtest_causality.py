import contextlib
import importlib
import sys
from datetime import datetime, timedelta, timezone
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
    """Создаёт DataFrame 15m свечей из списка (open, high, low, close)."""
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


def test_pending_limit_blocks_slot_until_ttl_and_m15_close_not_known_at_bar_open(
    monkeypatch: pytest.MonkeyPatch,
):
    """
    T27 (Y-1, Y-2):
    1. Неисполненная лимитка, выставленная в 06:00 с TTL=4ч, занимает слот и валютную
       корзину в 06:00 и 08:00, блокируя конкурирующий сигнал в 08:00, и освобождает
       слот только после 10:00.
    2. Позиция, достигающая TP внутри свечи M15 08:00-08:15 (при Open < TP <= High),
       на скане 08:00:00 всё ещё считается открытой и НЕ освобождает слот / не добавляет
       PnL в 08:00:00.
    """
    gpu_backtest = _load_gpu_backtest(monkeypatch)

    # --- Часть 1: Y-1 (неисполненная лимитка занимает слот и валютную корзину до TTL=4ч) ---
    t_06 = datetime(2026, 1, 5, 6, 0, 0, tzinfo=timezone.utc)  # Понедельник 06:00 UTC
    t_08 = datetime(2026, 1, 5, 8, 0, 0, tzinfo=timezone.utc)
    t_10 = datetime(2026, 1, 5, 10, 0, 0, tzinfo=timezone.utc)

    # 20 баров по 15м (5 часов: 06:00 .. 10:45). Цена держится в 1.1000..1.1020:
    # не откатывается к limit_px=1.0980 и не уходит на 50% к TP=1.1100 (порог 1.1050).
    flat_bars_eur = _make_m15_bars(
        datetime(2026, 1, 5, 6, 0, 0),
        [(1.1000, 1.1020, 1.0990, 1.1005)] * 24,
    )
    # Конкурирующий GBPUSD (общая валюта USD) на 08:00 и 10:00
    bars_gbp_08 = _make_m15_bars(
        datetime(2026, 1, 5, 8, 0, 0),
        [(1.2500, 1.2510, 1.2495, 1.2505), (1.2505, 1.2620, 1.2500, 1.2600)],
    )
    bars_gbp_10 = _make_m15_bars(
        datetime(2026, 1, 5, 10, 0, 0),
        [(1.2500, 1.2510, 1.2495, 1.2505), (1.2505, 1.2620, 1.2500, 1.2600)],
    )

    sig_eur_limit = {
        "ticker": "EURUSD=X",
        "symbol": "EURUSD",
        "action": "WAIT_PULLBACK",
        "entry_price": 1.1000,
        "pullback_entry": 1.0980,
        "stop_loss": 1.0950,
        "take_profit": 1.1100,
        "confidence_score": 80.0,
        "directional_consensus": 0.90,
        "risk_reward_ratio": 4.0,
    }
    sig_gbp_market = {
        "ticker": "GBPUSD=X",
        "symbol": "GBPUSD",
        "action": "LONG",
        "entry_price": 1.2500,
        "stop_loss": 1.2450,
        "take_profit": 1.2600,
        "confidence_score": 80.0,
        "directional_consensus": 0.90,
        "risk_reward_ratio": 2.0,
    }

    engine = gpu_backtest.BacktestPortfolioEngine(
        max_open_positions=2,
        risk_per_trade_pct=1.0,
        max_total_open_risk_pct=2.0,
    )

    # В 06:00 выставляем неисполняемую лимитку EURUSD
    engine.advance_to(t_06)
    res_06 = engine.submit_signal(
        signal=sig_eur_limit,
        future_15m=flat_bars_eur,
        decision_time_utc=t_06,
        spread_pips=0.5,
        slippage_pips=0.0,
        limit_ttl_hours=4.0,
    )
    assert res_06["accepted"] is True
    assert len(engine.active_sim_trades) == 1
    assert engine.active_sim_trades[0]["order_mode"] == "LIMIT"

    # В 08:00 лимитка EURUSD всё ещё активна (TTL=4ч истекает в 10:00) ->
    # конкурирующий сигнал GBPUSD (общая валюта USD) должен быть ЗАБЛОКИРОВАН.
    engine.advance_to(t_08)
    assert len(engine.active_sim_trades) == 1
    res_08 = engine.submit_signal(
        signal=sig_gbp_market,
        future_15m=bars_gbp_08,
        decision_time_utc=t_08,
        spread_pips=0.5,
        slippage_pips=0.0,
    )
    assert res_08["accepted"] is False

    # В 10:00 (TTL=4ч истёк) лимитка освобождает слот и валюту USD -> GBPUSD принимается.
    engine.advance_to(t_10)
    assert len(engine.active_sim_trades) == 0
    res_10 = engine.submit_signal(
        signal=sig_gbp_market,
        future_15m=bars_gbp_10,
        decision_time_utc=t_10,
        spread_pips=0.5,
        slippage_pips=0.0,
    )
    assert res_10["accepted"] is True

    # --- Часть 2: Y-2 (внутрибарное закрытие на 08:00-08:15 НЕ известно в 08:00:00) ---
    # Позиция открывается в 06:00, на баре 08:00-08:15 (индекс 8): Open=1.1020 < TP=1.1100 <= High=1.1120
    bars_tp_at_08 = [(1.1000, 1.1030, 1.0990, 1.1020)] * 8 + [
        (1.1020, 1.1120, 1.1010, 1.1110),  # 08:00-08:15: TP достигнут внутри свечи!
        (1.1110, 1.1130, 1.1100, 1.1120),  # 08:15-08:30
    ]
    df_tp_08 = _make_m15_bars(datetime(2026, 1, 5, 6, 0, 0), bars_tp_at_08)

    sig_eur_mkt = {
        "ticker": "EURUSD=X",
        "symbol": "EURUSD",
        "action": "LONG",
        "entry_price": 1.1000,
        "stop_loss": 1.0950,
        "take_profit": 1.1100,
        "confidence_score": 85.0,
        "directional_consensus": 0.90,
        "risk_reward_ratio": 2.0,
    }

    tr = gpu_backtest.simulate_signal_on_future(
        signal=sig_eur_mkt,
        future_15m=df_tp_08,
        decision_time_utc=t_06,
        spread_pips=0.0,
        slippage_pips=0.0,
    )
    assert tr is not None
    assert tr["exit_reason"] == "TP"
    # Внутрибарное закрытие на свече 08:00-08:15 становится известно строго в 08:15:00!
    assert pd.Timestamp(tr["closed_at_utc"]) == pd.Timestamp("2026-01-05 08:15:00")

    # Проверяем в портфельном движке с max_open_positions=1:
    engine2 = gpu_backtest.BacktestPortfolioEngine(
        max_open_positions=1,
        risk_per_trade_pct=1.0,
        max_total_open_risk_pct=2.0,
    )
    engine2.advance_to(t_06)
    r_open = engine2.submit_signal(
        signal=sig_eur_mkt,
        future_15m=df_tp_08,
        decision_time_utc=t_06,
        spread_pips=0.0,
        slippage_pips=0.0,
    )
    assert r_open["accepted"] is True

    # На скане 08:00:00 позиция ВСЁ ЕЩЁ открыта -> слот занят, PnL ещё не добавлен!
    engine2.advance_to(t_08)
    assert len(engine2.active_sim_trades) == 1
    assert engine2.daily_pnl_r.get("2026-01-05", 0.0) == pytest.approx(0.0, abs=1e-9)

    sig_aud = {
        "ticker": "AUDNZD=X",
        "symbol": "AUDNZD",
        "action": "LONG",
        "entry_price": 1.0800,
        "stop_loss": 1.0750,
        "take_profit": 1.0900,
        "confidence_score": 80.0,
        "directional_consensus": 0.90,
        "risk_reward_ratio": 2.0,
    }
    bars_aud = _make_m15_bars(
        datetime(2026, 1, 5, 8, 0, 0),
        [(1.0800, 1.0820, 1.0790, 1.0810)] * 4,
    )
    r_blocked = engine2.submit_signal(
        signal=sig_aud,
        future_15m=bars_aud,
        decision_time_utc=t_08,
        spread_pips=0.0,
        slippage_pips=0.0,
    )
    assert r_blocked["accepted"] is False

    # В 08:15:00 свеча 08:00-08:15 закрылась -> позиция закрыта, слот свободен, PnL учтён!
    t_0815 = datetime(2026, 1, 5, 8, 15, 0, tzinfo=timezone.utc)
    engine2.advance_to(t_0815)
    assert len(engine2.active_sim_trades) == 0
    assert engine2.daily_pnl_r.get("2026-01-05", 0.0) > 1.5
