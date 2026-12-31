import contextlib
import importlib
import sys
from datetime import datetime, timedelta, timezone
from types import ModuleType, SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from mt5_broker import MT5Broker
from storage import TradeDatabase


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


class _FakeMT5Execution:
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    ORDER_TYPE_BUY_LIMIT = 2
    ORDER_TYPE_SELL_LIMIT = 3
    TRADE_ACTION_DEAL = 1
    TRADE_ACTION_PENDING = 5
    ORDER_TIME_GTC = 0
    ORDER_TIME_SPECIFIED = 2
    ORDER_FILLING_FOK = 0
    ORDER_FILLING_IOC = 1
    ORDER_FILLING_RETURN = 2
    TRADE_RETCODE_DONE = 10009
    TRADE_RETCODE_DONE_PARTIAL = 10010
    TRADE_RETCODE_PLACED = 10008
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_REAL = 2
    SYMBOL_TRADE_MODE_FULL = 4
    POSITION_TYPE_BUY = 0
    POSITION_TYPE_SELL = 1

    def __init__(self, *, bid: float, ask: float, fill_price: float, ticket_start: int = 5000):
        self.bid = float(bid)
        self.ask = float(ask)
        self.fill_price = float(fill_price)
        self._next_ticket = ticket_start

    def account_info(self):
        return SimpleNamespace(
            login=777001,
            server="Demo-Server",
            trade_mode=self.ACCOUNT_TRADE_MODE_DEMO,
            balance=10000.0,
            equity=10000.0,
            margin_free=9000.0,
        )

    def symbol_info(self, sym: str):
        return SimpleNamespace(
            name=sym,
            digits=5,
            point=0.00001,
            trade_tick_size=0.00001,
            trade_tick_value=1.0,
            trade_tick_value_loss=1.0,
            trade_contract_size=100000.0,
            volume_min=0.01,
            volume_max=100.0,
            volume_step=0.01,
            filling_mode=2,
            trade_stops_level=0,
            trade_freeze_level=0,
            trade_mode=self.SYMBOL_TRADE_MODE_FULL,
            expiration_mode=0,
        )

    def symbol_info_tick(self, sym: str):
        return SimpleNamespace(
            bid=self.bid,
            ask=self.ask,
            time=1770000000,
        )

    def order_calc_profit(self, order_type, sym, volume, price_open, price_close):
        # 1 стандартный лот EURUSD = $10 за 1 пипс (0.0001) => $100000 за 1.0 цены
        diff = (float(price_close) - float(price_open)) if order_type == self.ORDER_TYPE_BUY else (float(price_open) - float(price_close))
        return round(diff * 100000.0 * float(volume), 4)

    def order_calc_margin(self, order_type, sym, volume, price):
        return round(float(volume) * 200.0, 2)

    def order_send(self, request):
        self._next_ticket += 1
        t = self._next_ticket
        return SimpleNamespace(
            retcode=self.TRADE_RETCODE_DONE,
            price=self.fill_price,
            volume=float(request["volume"]),
            order=t,
            deal=t + 1000,
            comment="OK",
        )

    def positions_get(self, **kwargs):
        return []

    def history_deals_get(self, *args, **kwargs):
        return []

    def last_error(self):
        return (0, "OK")


def _make_broker(fake_mt5: _FakeMT5Execution, monkeypatch: pytest.MonkeyPatch) -> tuple[MT5Broker, TradeDatabase]:
    import mt5_broker as mt5_broker_mod

    monkeypatch.setattr(mt5_broker_mod, "get_mt5_module", lambda **kwargs: fake_mt5)
    monkeypatch.setattr(MT5Broker, "connect", lambda self: {})
    db = TradeDatabase(db_path=":memory:", initial_balance=10000.0)
    broker = MT5Broker(db=db, allow_live=False, commission_enabled=False)
    broker._connected = True
    broker._bound_account = (777001, "Demo-Server", fake_mt5.ACCOUNT_TRADE_MODE_DEMO)
    broker._symbol_map = {"EURUSD": "EURUSD"}
    return broker, db


def test_execution_records_planned_actual_risk_spread_and_slippage(monkeypatch: pytest.MonkeyPatch):
    gpu_backtest = _load_gpu_backtest(monkeypatch)
    now = datetime(2026, 2, 10, 8, 0, 0, tzinfo=timezone.utc)

    # ------------------------------------------------------------------
    # 1. LONG с расширенным спредом (3.0p) и негативным проскальзыванием (-2.0p)
    # ------------------------------------------------------------------
    # Ask=1.1003, Bid=1.1000 -> actual_spread_pips = 3.0
    # fill_price = 1.1005 (на 2 пипса хуже Ask 1.1003 -> slippage_pips = -2.0)
    # SL=1.0950, planned_risk=100.0 ($100), initial_vol=0.20 (на 50p).
    # На Ask=1.1003 дистанция до SL = 53p -> при 0.20 лота риск $106 > $100 -> лот урезан до 0.18 ($95.40).
    # По факту fill=1.1005 (55p) и 0.18 лота -> actual_risk_usd = 55 * 1.8 = $99.00.
    mt5_long = _FakeMT5Execution(bid=1.1000, ask=1.1003, fill_price=1.1005)
    broker_long, db_long = _make_broker(mt5_long, monkeypatch)

    res_long = broker_long.place_market_order(
        ticker="EURUSD=X",
        symbol="EUR/USD",
        direction="LONG",
        entry_price=1.1000,
        stop_loss=1.0950,
        take_profit=1.1150,
        lot_size=0.20,
        risk_amount=100.0,
        risk_pips=50.0,
        spread_pips=1.0,  # устаревший расчётный спред
        now_utc=now,
    )

    pos_long = db_long.get_position(res_long["position_id"])
    assert pos_long is not None
    meta_long = pos_long["meta"]

    assert meta_long["planned_risk_usd"] == pytest.approx(100.0, abs=1e-2)
    assert meta_long["actual_risk_usd"] == pytest.approx(99.0, abs=1e-2)
    assert meta_long["actual_spread_pips"] == pytest.approx(3.0, abs=1e-4)
    assert meta_long["slippage_pips"] == pytest.approx(-2.0, abs=1e-4)

    events_long = db_long.get_events(event_type="ORDER_FILLED")
    assert len(events_long) >= 1
    ev_payload = events_long[0]["payload"]
    assert ev_payload["planned_risk_usd"] == pytest.approx(100.0, abs=1e-2)
    assert ev_payload["actual_risk_usd"] == pytest.approx(99.0, abs=1e-2)
    assert ev_payload["actual_spread_pips"] == pytest.approx(3.0, abs=1e-4)
    assert ev_payload["slippage_pips"] == pytest.approx(-2.0, abs=1e-4)

    # ------------------------------------------------------------------
    # 2. SHORT с негативным проскальзыванием (-2.5p) и спредом 4.0p
    # ------------------------------------------------------------------
    # Bid=1.1000, Ask=1.1004 -> actual_spread_pips = 4.0
    # SHORT продаёт по Bid=1.1000, но исполняется хуже по 1.09975 -> slippage_pips = -2.5
    mt5_short_bad = _FakeMT5Execution(bid=1.1000, ask=1.1004, fill_price=1.09975)
    broker_sb, db_sb = _make_broker(mt5_short_bad, monkeypatch)
    res_sb = broker_sb.place_market_order(
        ticker="EURUSD=X",
        symbol="EUR/USD",
        direction="SHORT",
        entry_price=1.1000,
        stop_loss=1.1050,
        take_profit=1.0900,
        lot_size=0.20,
        risk_amount=100.0,
        risk_pips=50.0,
        spread_pips=1.0,
        now_utc=now,
    )
    meta_sb = db_sb.get_position(res_sb["position_id"])["meta"]
    assert meta_sb["planned_risk_usd"] == pytest.approx(100.0, abs=1e-2)
    assert meta_sb["actual_risk_usd"] == pytest.approx(105.0, abs=1e-2)  # 52.5p * 0.20 * $10
    assert meta_sb["actual_spread_pips"] == pytest.approx(4.0, abs=1e-4)
    assert meta_sb["slippage_pips"] == pytest.approx(-2.5, abs=1e-4)

    # ------------------------------------------------------------------
    # 3. SHORT с положительным проскальзыванием (price improvement +1.5p)
    # ------------------------------------------------------------------
    mt5_short_good = _FakeMT5Execution(bid=1.1000, ask=1.1002, fill_price=1.10015)
    broker_sg, db_sg = _make_broker(mt5_short_good, monkeypatch)
    res_sg = broker_sg.place_market_order(
        ticker="EURUSD=X",
        symbol="EUR/USD",
        direction="SHORT",
        entry_price=1.1000,
        stop_loss=1.1050,
        take_profit=1.0900,
        lot_size=0.20,
        risk_amount=100.0,
        risk_pips=50.0,
        spread_pips=1.0,
        now_utc=now,
    )
    meta_sg = db_sg.get_position(res_sg["position_id"])["meta"]
    assert meta_sg["actual_spread_pips"] == pytest.approx(2.0, abs=1e-4)
    assert meta_sg["slippage_pips"] == pytest.approx(1.5, abs=1e-4)

    # ------------------------------------------------------------------
    # 4. Backtest simulate_signal_on_future включает явные spread_pips, slippage_pips, commission_r, swap_r
    # ------------------------------------------------------------------
    bars = pd.DataFrame(
        [
            {
                "timestamps": pd.Timestamp(datetime(2026, 2, 10, 8, 0, 0) + timedelta(minutes=15 * i)),
                "open": 1.1000,
                "high": 1.1120 if i == 2 else 1.1010,
                "low": 1.0995,
                "close": 1.1110 if i == 2 else 1.1005,
                "volume": 100.0,
            }
            for i in range(4)
        ]
    )
    tr = gpu_backtest.simulate_signal_on_future(
        signal={
            "ticker": "EURUSD=X",
            "symbol": "EURUSD",
            "action": "LONG",
            "entry_price": 1.1000,
            "stop_loss": 1.0950,
            "take_profit": 1.1100,
        },
        future_15m=bars,
        decision_time_utc=now,
        spread_pips=1.8,
        slippage_pips=0.4,
        commission_r=0.03,
        swap_r_per_day=0.01,
    )
    assert tr is not None
    assert tr["spread_pips"] == pytest.approx(1.8, abs=1e-4)
    assert tr["slippage_pips"] == pytest.approx(0.4, abs=1e-4)
    assert tr["commission_r"] == pytest.approx(0.03, abs=1e-4)
    assert "swap_r" in tr
