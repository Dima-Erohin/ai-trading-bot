import contextlib
import importlib
import sys
from datetime import datetime, timedelta, timezone
from types import ModuleType
from typing import Any, List, Tuple

import pandas as pd
import pytest

from news_filter import NewsFilter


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


def test_backtest_enforces_open_risk_equity_kill_switch_reversal_and_news(
    monkeypatch: pytest.MonkeyPatch,
):
    """
    T30 — 4 механики паритета Live в gpu_backtest.py:
    1. Лимит открытого риска: при risk_per_trade_pct=1.0, max_total_open_risk_pct=2.0,
       max_open_positions=3 третья одновременная сделка отклоняется по лимиту риска.
    2. Equity Kill-Switch: открытая позиция в плавающем минусе -2.2% при лимите дня 2.0%
       активирует Kill-Switch и блокирует новый вход (даже при 0 закрытых убытков).
    3. REVERSAL: встречный сигнал с консенсусом 0.85 закрывает открытую позицию на текущем
       скане с exit_reason == "REVERSAL".
    4. NewsFilter: блокирующий news_filter отклоняет новый вход и отменяет ожидающую лимитку.
    """
    gpu_backtest = _load_gpu_backtest(monkeypatch)

    t_06 = datetime(2026, 1, 5, 6, 0, 0, tzinfo=timezone.utc)
    t_08 = datetime(2026, 1, 5, 8, 0, 0, tzinfo=timezone.utc)

    # ------------------------------------------------------------------
    # 1. Проверка MAX_TOTAL_OPEN_RISK_PCT (3-я сделка отклоняется при max_open_positions=3)
    # ------------------------------------------------------------------
    eng_risk = gpu_backtest.BacktestPortfolioEngine(
        max_open_positions=3,
        risk_per_trade_pct=1.0,
        max_total_open_risk_pct=2.0,
        enable_open_risk=True,
    )
    eng_risk.advance_to(t_06)

    # Три некоррелированные пары (EURUSD, GBPJPY, AUDCAD — все валюты разные)
    pairs_specs = [
        ("EURUSD=X", "EURUSD", 1.1000, 1.0950, 1.1100),
        ("GBPJPY=X", "GBPJPY", 190.00, 189.00, 192.00),
        ("AUDCAD=X", "AUDCAD", 0.9000, 0.8950, 0.9100),
    ]
    results_risk = []
    for ticker, sym, entry, sl, tp in pairs_specs:
        bars = _make_m15_bars(
            datetime(2026, 1, 5, 6, 0, 0),
            [(entry, entry + (tp - entry) * 0.2, entry - (entry - sl) * 0.2, entry)] * 16,
        )
        sig = {
            "ticker": ticker,
            "symbol": sym,
            "action": "LONG",
            "entry_price": entry,
            "stop_loss": sl,
            "take_profit": tp,
            "confidence_score": 82.0,
            "directional_consensus": 0.90,
            "risk_reward_ratio": 2.0,
        }
        results_risk.append(eng_risk.submit_signal(sig, bars, t_06, spread_pips=0.0, slippage_pips=0.0))

    assert results_risk[0]["accepted"] is True
    assert results_risk[1]["accepted"] is True
    assert results_risk[2]["accepted"] is False
    assert "RISK" in results_risk[2]["reason"]

    # ------------------------------------------------------------------
    # 2. Equity Kill-Switch по плавающей просадке (-2.2% при лимите 2.0%, 0 закрытых убытков)
    # ------------------------------------------------------------------
    eng_eq = gpu_backtest.BacktestPortfolioEngine(
        max_open_positions=3,
        risk_per_trade_pct=1.0,
        max_total_open_risk_pct=3.0,
        daily_max_loss_pct=2.0,
        enable_equity_kill_switch=True,
    )
    eng_eq.advance_to(t_06)

    # Открываем LONG EURUSD (entry=1.1000, sl=1.0950 -> 1R = 0.0050), который сам по себе
    # держится открытым до 12:00. На скане 08:00 mark-to-market цена = 1.0890 (-2.2R = -2.2% Equity).
    bars_hold = _make_m15_bars(
        datetime(2026, 1, 5, 6, 0, 0),
        [(1.1000, 1.1010, 1.0960, 1.0990)] * 24,
    )
    sig_eur = {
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
    assert eng_eq.submit_signal(sig_eur, bars_hold, t_06, spread_pips=0.0, slippage_pips=0.0)["accepted"]
    assert eng_eq.daily_pnl_r.get("2026-01-05", 0.0) == pytest.approx(0.0, abs=1e-9)

    # Продвигаемся к 08:00 с плавающей ценой 1.0890 (убыток -0.0110 / 0.0050 = -2.2R = -2.2% Equity)
    eng_eq.advance_to(t_08, mark_prices={"EURUSD": (1.0890, 0.0)})
    assert "2026-01-05" in eng_eq.kill_switch_dates

    # Новый вход на 08:00 (GBPJPY) обязан быть заблокирован Equity Kill-Switch
    bars_gbpjpy = _make_m15_bars(
        datetime(2026, 1, 5, 8, 0, 0),
        [(190.0, 190.5, 189.8, 190.2)] * 8,
    )
    sig_gbpjpy = {
        "ticker": "GBPJPY=X",
        "symbol": "GBPJPY",
        "action": "LONG",
        "entry_price": 190.00,
        "stop_loss": 189.00,
        "take_profit": 192.00,
        "confidence_score": 85.0,
        "directional_consensus": 0.90,
        "risk_reward_ratio": 2.0,
    }
    res_eq_blocked = eng_eq.submit_signal(sig_gbpjpy, bars_gbpjpy, t_08, spread_pips=0.0, slippage_pips=0.0)
    assert res_eq_blocked["accepted"] is False
    assert "KILL_SWITCH" in res_eq_blocked["reason"]

    # ------------------------------------------------------------------
    # 3. REVERSAL: встречный сигнал с consensus=0.85 закрывает открытую позицию на 08:00
    # ------------------------------------------------------------------
    eng_rev = gpu_backtest.BacktestPortfolioEngine(
        max_open_positions=3,
        enable_reversal=True,
        reversal_consensus_threshold=0.80,
    )
    eng_rev.advance_to(t_06)
    assert eng_rev.submit_signal(sig_eur, bars_hold, t_06, spread_pips=0.5, slippage_pips=0.0)["accepted"]
    assert len(eng_rev.active_sim_trades) == 1

    eng_rev.advance_to(t_08, mark_prices={"EURUSD": (1.1030, 0.00005)})
    opposite_sig = {
        "ticker": "EURUSD=X",
        "symbol": "EURUSD",
        "action": "SHORT",
        "entry_price": 1.1030,
        "stop_loss": 1.1080,
        "take_profit": 1.0930,
        "confidence_score": 88.0,
        "directional_consensus": 0.85,
        "risk_reward_ratio": 2.0,
    }
    reversed_trades = eng_rev.process_reversal_signals(
        signals=[opposite_sig],
        decision_time_utc=t_08,
        mark_prices={"EURUSD": (1.1030, 0.00005)},
        slippage_pips=0.0,
        commission_r=0.02,
    )
    assert len(reversed_trades) == 1
    assert reversed_trades[0]["exit_reason"] == "REVERSAL"
    assert pd.Timestamp(reversed_trades[0]["closed_at_utc"]) == pd.Timestamp("2026-01-05 08:00:00")
    assert len(eng_rev.active_sim_trades) == 0
    assert any(tr["exit_reason"] == "REVERSAL" for tr in eng_rev.closed_trades)

    # ------------------------------------------------------------------
    # 4. NewsFilter: блокирует новый вход и отменяет ожидающую LIMIT-заявку
    # ------------------------------------------------------------------
    # High-impact новость по USD в 09:00 UTC -> окно блокировки [06:00, 10:00] при before=3h, after=1h.
    # Для проверки отмены существующей лимитки: ставим новость в 10:30 UTC:
    # в 06:00 (4.5ч до новости) EURUSD лимитка разрешена, а в 08:00 (2.5ч до новости) -> заблокирована!
    nf = NewsFilter(
        events=[
            {
                "title": "US CPI y/y",
                "country": "USD",
                "date": "2026-01-05T10:30:00+00:00",
                "impact": "High",
            }
        ],
        fail_closed_on_error=True,
    )
    eng_news = gpu_backtest.BacktestPortfolioEngine(
        max_open_positions=3,
        news_filter=nf,
        enable_news_filter=True,
        news_block_before_hours=3.0,
        news_block_after_hours=1.0,
    )

    # В 06:00 (за 4.5ч до USD CPI) выставляем LIMIT EURUSD, которая исполнилась бы в 09:00
    bars_eur_fill_at_09 = _make_m15_bars(
        datetime(2026, 1, 5, 6, 0, 0),
        [(1.1000, 1.1010, 1.0990, 1.1000)] * 12  # 06:00..08:45 — не касается 1.0980
        + [(1.0995, 1.1000, 1.0975, 1.0990)]     # 09:00 — коснулась бы limit_px=1.0980
        + [(1.0990, 1.1120, 1.0985, 1.1110)],    # 09:15 — TP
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
    eng_news.advance_to(t_06)
    res_lim = eng_news.submit_signal(sig_eur_limit, bars_eur_fill_at_09, t_06, spread_pips=0.0, slippage_pips=0.0)
    assert res_lim["accepted"] is True
    assert len(eng_news.active_sim_trades) == 1

    # В 08:00 (2.5ч до USD CPI <= 3.0ч) -> NewsFilter ОБЯЗАН отменить ожидающую лимитку EURUSD
    # и отклонить новый вход по GBPUSD!
    eng_news.advance_to(t_08)
    assert len(eng_news.active_sim_trades) == 0  # Лимитка отменена до своего исполнения в 09:00!

    bars_gbp = _make_m15_bars(
        datetime(2026, 1, 5, 8, 0, 0),
        [(1.2500, 1.2510, 1.2495, 1.2505)] * 4,
    )
    sig_gbp = {
        "ticker": "GBPUSD=X",
        "symbol": "GBPUSD",
        "action": "LONG",
        "entry_price": 1.2500,
        "stop_loss": 1.2450,
        "take_profit": 1.2600,
        "confidence_score": 82.0,
        "directional_consensus": 0.90,
        "risk_reward_ratio": 2.0,
    }
    res_news_blocked = eng_news.submit_signal(sig_gbp, bars_gbp, t_08, spread_pips=0.0, slippage_pips=0.0)
    assert res_news_blocked["accepted"] is False
    assert "NEWS" in res_news_blocked["reason"]
