import time
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

import mt5_broker
from mt5_broker import MT5Broker
from risk_manager import RiskManager
from storage import TradeDatabase
from trade_manager import TradeManager


class FakeMT5PartialClose:
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_CONTEST = 1
    ACCOUNT_TRADE_MODE_REAL = 2

    SYMBOL_TRADE_MODE_DISABLED = 0
    SYMBOL_TRADE_MODE_FULL = 4

    ORDER_FILLING_FOK = 0
    ORDER_FILLING_IOC = 1
    ORDER_FILLING_RETURN = 2

    ORDER_TIME_GTC = 0
    ORDER_TIME_SPECIFIED = 2

    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    ORDER_TYPE_BUY_LIMIT = 2
    ORDER_TYPE_SELL_LIMIT = 3

    POSITION_TYPE_BUY = 0
    POSITION_TYPE_SELL = 1

    TRADE_ACTION_DEAL = 1
    TRADE_ACTION_PENDING = 5
    TRADE_ACTION_SLTP = 6
    TRADE_ACTION_REMOVE = 8

    TRADE_RETCODE_DONE = 10009
    TRADE_RETCODE_DONE_PARTIAL = 10010
    TRADE_RETCODE_INVALID_ORDER = 10013
    TRADE_RETCODE_INVALID_FILL = 10030

    DEAL_REASON_SL = 4
    DEAL_REASON_TP = 5
    DEAL_REASON_SO = 6

    def __init__(self, *, fill_volume: float = 0.6, post_close_ipc_none: bool = False):
        self.fill_volume = float(fill_volume)
        self.post_close_ipc_none = bool(post_close_ipc_none)
        self.close_called = False
        self.balance = 10000.0
        self.positions = [
            SimpleNamespace(
                ticket=5001,
                identifier=9001,
                magic=20261209,
                symbol="EURUSD",
                type=self.POSITION_TYPE_BUY,
                volume=1.0,
                price_open=1.1000,
                sl=1.0950,
                tp=1.1150,
            )
        ]
        self.deals = []
        self._sym_info = SimpleNamespace(
            name="EURUSD",
            digits=5,
            point=0.00001,
            trade_tick_size=0.00001,
            trade_tick_value=1.0,
            trade_contract_size=100000.0,
            volume_min=0.01,
            volume_max=100.0,
            volume_step=0.01,
            filling_mode=3,
            trade_mode=self.SYMBOL_TRADE_MODE_FULL,
            trade_stops_level=0,
            trade_freeze_level=0,
            expiration_mode=0,
        )

    def initialize(self, **kwargs):
        return True

    def shutdown(self):
        return True

    def last_error(self):
        return (0, "OK")

    def terminal_info(self):
        return SimpleNamespace(connected=True, trade_allowed=True)

    def account_info(self):
        return SimpleNamespace(
            login=123456,
            server="Demo-Server",
            company="TestBroker",
            currency="USD",
            balance=self.balance,
            equity=self.balance,
            margin_free=self.balance,
            leverage=100,
            trade_mode=self.ACCOUNT_TRADE_MODE_DEMO,
        )

    def symbols_get(self):
        return [self._sym_info]

    def symbol_info(self, symbol):
        return self._sym_info if symbol == "EURUSD" else None

    def symbol_select(self, symbol, enable):
        return symbol == "EURUSD"

    def symbol_info_tick(self, symbol):
        return SimpleNamespace(bid=1.1020, ask=1.1021, time=int(time.time()))

    def order_calc_margin(self, order_type, symbol, volume, price):
        return 100.0

    def orders_get(self, **kwargs):
        return ()

    def positions_get(self, **kwargs):
        if self.close_called and self.post_close_ipc_none:
            return None
        ticket = kwargs.get("ticket")
        symbol = kwargs.get("symbol")
        out = list(self.positions)
        if ticket is not None:
            out = [p for p in out if int(p.ticket) == int(ticket)]
        if symbol is not None:
            out = [p for p in out if str(p.symbol) == str(symbol)]
        return tuple(out)

    def history_deals_get(self, *args, **kwargs):
        return tuple(self.deals)

    def order_send(self, request):
        if request.get("action") == self.TRADE_ACTION_DEAL and request.get("position"):
            self.close_called = True
            target_ticket = int(request["position"])
            req_vol = float(request["volume"])
            filled = min(req_vol, self.fill_volume)
            remaining = round(max(0.0, req_vol - filled), 2)
            new_positions = []
            for p in self.positions:
                if int(p.ticket) == target_ticket:
                    if remaining > 0.0:
                        p.volume = remaining
                        new_positions.append(p)
                else:
                    new_positions.append(p)
            self.positions = new_positions
            self.deals.append(
                SimpleNamespace(
                    ticket=7001,
                    order=6001,
                    position_id=9001,
                    entry=1,
                    price=1.1020,
                    volume=filled,
                    profit=120.0 * (filled / 0.6) if filled > 0 else 0.0,
                    commission=0.0,
                    swap=0.0,
                    reason=0,
                )
            )
            retcode = (
                self.TRADE_RETCODE_DONE_PARTIAL
                if remaining > 0.0
                else self.TRADE_RETCODE_DONE
            )
            return SimpleNamespace(
                retcode=retcode,
                order=6001,
                deal=7001,
                volume=filled,
                price=1.1020,
                comment="Partial fill" if remaining > 0.0 else "Done",
            )
        return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, order=1, deal=1, volume=0.0, price=1.1020, comment="OK")


def _make_broker_with_open_pos(tmp_path, monkeypatch, fake_mt5: FakeMT5PartialClose):
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kw: fake_mt5)
    monkeypatch.setattr(mt5_broker, "is_mt5_bridge_mode", lambda **kw: False)
    db = TradeDatabase(tmp_path / "t07.db", initial_balance=10000.0)
    pos_id = db.create_position(
        order_id=None,
        ticker="EURUSD=X",
        symbol="EUR/USD",
        direction="LONG",
        entry_price=1.1000,
        initial_sl=1.0950,
        current_sl=1.0950,
        take_profit=1.1150,
        lot_size=1.0,
        risk_amount=100.0,
        risk_pips=50.0,
        spread_pips=1.0,
        opened_at_utc=datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc),
        meta={
            "mt5_ticket": 5001,
            "mt5_position_identifier": 9001,
            "broker_symbol": "EURUSD",
        },
    )
    broker = MT5Broker(db=db, login=123456, server="Demo-Server", magic_number=20261209)
    return broker, db, pos_id


def test_partial_close_keeps_remaining_volume_open(tmp_path, monkeypatch):
    fake_mt5 = FakeMT5PartialClose(fill_volume=0.6)
    broker, db, pos_id = _make_broker_with_open_pos(tmp_path, monkeypatch, fake_mt5)

    now = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
    res = broker.close_position(pos_id, exit_price=1.1020, exit_reason="MANUAL", now_utc=now)

    # close_position must NOT report full closure when 0.4 lot remains open
    assert res.get("closed") is False
    assert res.get("partial_close") is True
    assert res.get("status") == "OPEN"
    assert res.get("remaining_volume") == pytest.approx(0.4, abs=1e-6)
    assert res.get("filled_volume") == pytest.approx(0.6, abs=1e-6)

    pos = db.get_position(pos_id)
    assert pos is not None
    assert pos["status"] == "OPEN"
    assert pos["lot_size"] == pytest.approx(0.4, abs=1e-6)
    assert pos["risk_amount"] == pytest.approx(40.0, abs=1e-2)
    assert pos["risk_amount"] > 0.0

    # Subsequent reconcile_state must NOT create an orphan duplicate
    broker.reconcile_state(now_utc=now)
    open_positions = db.get_open_positions()
    assert len(open_positions) == 1
    assert open_positions[0]["id"] == pos_id
    assert open_positions[0]["lot_size"] == pytest.approx(0.4, abs=1e-6)
    assert open_positions[0]["risk_amount"] == pytest.approx(40.0, abs=1e-2)


def test_partial_close_fallback_volume_when_post_lookup_fails(tmp_path, monkeypatch):
    fake_mt5 = FakeMT5PartialClose(fill_volume=0.6, post_close_ipc_none=True)
    broker, db, pos_id = _make_broker_with_open_pos(tmp_path, monkeypatch, fake_mt5)

    now = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
    res = broker.close_position(pos_id, exit_price=1.1020, exit_reason="MANUAL", now_utc=now)

    assert res.get("closed") is False
    assert res.get("partial_close") is True
    assert res.get("remaining_volume") == pytest.approx(0.4, abs=1e-6)

    pos = db.get_position(pos_id)
    assert pos["status"] == "OPEN"
    assert pos["lot_size"] == pytest.approx(0.4, abs=1e-6)
    assert pos["risk_amount"] == pytest.approx(40.0, abs=1e-2)


def test_partial_close_not_reported_as_full_success_by_emergency_close_all(tmp_path, monkeypatch):
    fake_mt5 = FakeMT5PartialClose(fill_volume=0.6)
    broker, db, pos_id = _make_broker_with_open_pos(tmp_path, monkeypatch, fake_mt5)
    tm = TradeManager(broker=broker, risk_manager=RiskManager())

    now = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
    events = tm.emergency_close_all(now_utc=now)

    event_types = [e["type"] for e in events]
    assert "POSITION_CLOSED" not in event_types
    assert "POSITION_PARTIAL_CLOSED" in event_types
    assert "ORDER_ERROR" in event_types
    assert len(db.get_open_positions()) == 1
    assert db.get_position(pos_id)["lot_size"] == pytest.approx(0.4, abs=1e-6)


def test_full_close_marks_position_closed_normally(tmp_path, monkeypatch):
    fake_mt5 = FakeMT5PartialClose(fill_volume=1.0)
    broker, db, pos_id = _make_broker_with_open_pos(tmp_path, monkeypatch, fake_mt5)

    now = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
    res = broker.close_position(pos_id, exit_price=1.1020, exit_reason="MANUAL", now_utc=now)

    assert res.get("closed") is True
    assert res.get("partial_close") is False
    assert res.get("status") == "CLOSED"
    assert db.get_position(pos_id)["status"] == "CLOSED"
