import importlib.util
import sys
import types
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

if "yfinance" not in sys.modules and importlib.util.find_spec("yfinance") is None:
    sys.modules["yfinance"] = types.ModuleType("yfinance")

import mt5_broker
from mt5_broker import MT5Broker
from storage import TradeDatabase


class FakeMT5:
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_REAL = 2
    SYMBOL_TRADE_MODE_DISABLED = 0
    SYMBOL_TRADE_MODE_FULL = 4
    SYMBOL_EXPIRATION_SPECIFIED = 4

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
    TRADE_RETCODE_INVALID_FILL = 10030

    POSITION_TYPE_BUY = 0
    POSITION_TYPE_SELL = 1

    def __init__(self, filling_mode: int = 1, order_send_responses: Optional[List[SimpleNamespace]] = None) -> None:
        self.filling_mode = filling_mode
        self.order_send_calls: List[Dict[str, Any]] = []
        self._order_send_responses = list(order_send_responses or [])
        self._next_ticket = 1001
        self._positions: Dict[int, SimpleNamespace] = {}
        self._deals: Dict[int, SimpleNamespace] = {}
        self._orders: Dict[int, SimpleNamespace] = {}

    def initialize(self, **kwargs: Any) -> bool:
        return True

    def shutdown(self) -> None:
        return None

    def last_error(self):
        return (1, "Success")

    def terminal_info(self) -> SimpleNamespace:
        return SimpleNamespace(connected=True, trade_allowed=True)

    def account_info(self) -> SimpleNamespace:
        return SimpleNamespace(
            login=123456,
            server="DemoServer",
            company="FakeBroker",
            currency="USD",
            balance=10000.0,
            equity=10000.0,
            margin_free=10000.0,
            leverage=100,
            trade_mode=self.ACCOUNT_TRADE_MODE_DEMO,
        )

    def symbols_get(self):
        return [SimpleNamespace(name="EURUSD")]

    def symbol_info(self, symbol: str) -> Optional[SimpleNamespace]:
        if symbol != "EURUSD":
            return None
        return SimpleNamespace(
            name="EURUSD",
            digits=5,
            point=0.00001,
            trade_tick_size=0.00001,
            trade_tick_value=1.0,
            trade_contract_size=100000.0,
            volume_min=0.01,
            volume_max=100.0,
            volume_step=0.01,
            trade_stops_level=0,
            trade_freeze_level=0,
            trade_mode=self.SYMBOL_TRADE_MODE_FULL,
            expiration_mode=self.SYMBOL_EXPIRATION_SPECIFIED,
            filling_mode=self.filling_mode,
        )

    def symbol_select(self, symbol: str, enable: bool) -> bool:
        return symbol == "EURUSD"

    def symbol_info_tick(self, symbol: str) -> Optional[SimpleNamespace]:
        if symbol != "EURUSD":
            return None
        now_ts = int(datetime.now(timezone.utc).timestamp())
        return SimpleNamespace(bid=1.10000, ask=1.10010, time=now_ts)

    def order_calc_margin(self, order_type: int, symbol: str, volume: float, price: float) -> float:
        return 100.0

    def order_send(self, request: Dict[str, Any]) -> SimpleNamespace:
        self.order_send_calls.append(dict(request))
        if self._order_send_responses:
            return self._order_send_responses.pop(0)

        ticket = self._next_ticket
        self._next_ticket += 1
        req_action = request.get("action")
        req_price = float(request.get("price", 1.10010))
        req_vol = float(request.get("volume", 0.1))

        if req_action == self.TRADE_ACTION_DEAL and "position" in request:
            pos_ticket = int(request["position"])
            self._positions.pop(pos_ticket, None)
            deal = SimpleNamespace(
                ticket=ticket,
                position_id=pos_ticket,
                entry=1,
                price=req_price,
                profit=25.0,
                commission=-1.0,
                swap=0.0,
            )
            self._deals[ticket] = deal
            return SimpleNamespace(
                retcode=self.TRADE_RETCODE_DONE,
                order=ticket,
                deal=ticket,
                price=req_price,
                volume=req_vol,
                comment="Closed",
            )

        if req_action == self.TRADE_ACTION_DEAL:
            pos_type = (
                self.POSITION_TYPE_BUY
                if request.get("type") == self.ORDER_TYPE_BUY
                else self.POSITION_TYPE_SELL
            )
            self._positions[ticket] = SimpleNamespace(
                ticket=ticket,
                symbol=request["symbol"],
                type=pos_type,
                volume=req_vol,
                price_open=req_price,
                sl=float(request.get("sl", 0.0)),
                tp=float(request.get("tp", 0.0)),
            )
            self._deals[ticket] = SimpleNamespace(
                ticket=ticket,
                position_id=ticket,
                entry=0,
                price=req_price,
                profit=0.0,
                commission=-1.0,
                swap=0.0,
            )
            return SimpleNamespace(
                retcode=self.TRADE_RETCODE_DONE,
                order=ticket,
                deal=ticket,
                price=req_price,
                volume=req_vol,
                comment="Done",
            )

        if req_action == self.TRADE_ACTION_PENDING:
            self._orders[ticket] = SimpleNamespace(
                ticket=ticket,
                symbol=request["symbol"],
                type=request["type"],
                volume_current=req_vol,
                price_open=req_price,
            )
            return SimpleNamespace(
                retcode=self.TRADE_RETCODE_DONE,
                order=ticket,
                deal=0,
                price=req_price,
                volume=req_vol,
                comment="Pending placed",
            )

        return SimpleNamespace(retcode=self.TRADE_RETCODE_INVALID_FILL, comment="Unexpected")

    def positions_get(self, ticket: Optional[int] = None, symbol: Optional[str] = None):
        if ticket is not None:
            pos = self._positions.get(int(ticket))
            return (pos,) if pos is not None else ()
        return tuple(self._positions.values())

    def orders_get(self, ticket: Optional[int] = None, symbol: Optional[str] = None):
        if ticket is not None:
            ord_obj = self._orders.get(int(ticket))
            return (ord_obj,) if ord_obj is not None else ()
        return tuple(self._orders.values())

    def history_deals_get(self, ticket: Optional[int] = None, position: Optional[int] = None):
        if ticket is not None:
            deal = self._deals.get(int(ticket))
            return (deal,) if deal is not None else ()
        if position is not None:
            return tuple(d for d in self._deals.values() if d.position_id == int(position))
        return tuple(self._deals.values())


@pytest.fixture
def make_broker(monkeypatch):
    def _factory(
        filling_mode: int = 1,
        order_send_responses: Optional[List[SimpleNamespace]] = None,
    ):
        fake = FakeMT5(filling_mode=filling_mode, order_send_responses=order_send_responses)
        monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake)
        db = TradeDatabase(":memory:")
        broker = MT5Broker(db=db, allow_live=False)
        return broker, fake, db

    return _factory


def test_market_limit_close_reach_order_send(make_broker):
    broker, fake, _ = make_broker(filling_mode=1)
    now = datetime(2026, 12, 23, 12, 0, 0, tzinfo=timezone.utc)

    # 1. Market order
    market_res = broker.place_market_order(
        ticker="EURUSD=X",
        symbol="EURUSD",
        direction="LONG",
        entry_price=1.10010,
        stop_loss=1.09500,
        take_profit=1.11000,
        lot_size=0.10,
        risk_amount=51.0,
        risk_pips=51.0,
        spread_pips=1.0,
        now_utc=now,
    )
    assert len(fake.order_send_calls) == 1
    assert fake.order_send_calls[0]["action"] == fake.TRADE_ACTION_DEAL
    assert fake.order_send_calls[0]["type_filling"] == fake.ORDER_FILLING_FOK
    pos_id = market_res["position_id"]
    assert pos_id > 0

    # 2. Limit order (must use ORDER_FILLING_RETURN first)
    limit_res = broker.place_limit_order(
        ticker="EURUSD=X",
        symbol="EURUSD",
        direction="LONG",
        limit_price=1.09800,
        stop_loss=1.09300,
        take_profit=1.10800,
        lot_size=0.10,
        risk_amount=50.0,
        risk_pips=50.0,
        spread_pips=1.0,
        expires_at_utc=now + timedelta(hours=4),
        now_utc=now,
    )
    assert len(fake.order_send_calls) == 2
    assert fake.order_send_calls[1]["action"] == fake.TRADE_ACTION_PENDING
    assert fake.order_send_calls[1]["type_filling"] == fake.ORDER_FILLING_RETURN
    assert limit_res["order_id"] > 0

    # 3. Close position
    close_res = broker.close_position(
        position_id=pos_id,
        exit_price=1.10000,
        exit_reason="MANUAL",
        now_utc=now + timedelta(minutes=15),
    )
    assert len(fake.order_send_calls) == 3
    assert fake.order_send_calls[2]["action"] == fake.TRADE_ACTION_DEAL
    assert "position" in fake.order_send_calls[2]
    assert close_res["status"] == "CLOSED"


@pytest.mark.parametrize(
    "filling_bitmask,is_pending,expected_prefix",
    [
        (1, False, [FakeMT5.ORDER_FILLING_FOK]),
        (2, False, [FakeMT5.ORDER_FILLING_IOC]),
        (3, False, [FakeMT5.ORDER_FILLING_FOK, FakeMT5.ORDER_FILLING_IOC]),
        (0, False, [FakeMT5.ORDER_FILLING_RETURN]),
        (1, True, [FakeMT5.ORDER_FILLING_RETURN, FakeMT5.ORDER_FILLING_IOC, FakeMT5.ORDER_FILLING_FOK]),
        (3, True, [FakeMT5.ORDER_FILLING_RETURN, FakeMT5.ORDER_FILLING_IOC, FakeMT5.ORDER_FILLING_FOK]),
    ],
)
def test_candidate_filling_modes_bitmasks(make_broker, filling_bitmask, is_pending, expected_prefix):
    broker, _, _ = make_broker(filling_mode=filling_bitmask)
    sym_info = SimpleNamespace(filling_mode=filling_bitmask)
    modes = broker._candidate_filling_modes(sym_info, is_pending=is_pending)
    assert modes[: len(expected_prefix)] == expected_prefix
    assert len(modes) == len(set(modes))


def test_order_send_fallback_on_invalid_fill(make_broker):
    responses = [
        SimpleNamespace(retcode=FakeMT5.TRADE_RETCODE_INVALID_FILL, comment="Unsupported filling mode"),
        SimpleNamespace(
            retcode=FakeMT5.TRADE_RETCODE_DONE,
            order=5001,
            deal=5002,
            price=1.10010,
            volume=0.10,
            comment="Done on fallback",
        ),
    ]
    broker, fake, _ = make_broker(filling_mode=3, order_send_responses=responses)
    now = datetime(2026, 12, 23, 12, 0, 0, tzinfo=timezone.utc)

    res = broker.place_market_order(
        ticker="EURUSD=X",
        symbol="EURUSD",
        direction="LONG",
        entry_price=1.10010,
        stop_loss=1.09500,
        take_profit=1.11000,
        lot_size=0.10,
        risk_amount=51.0,
        risk_pips=51.0,
        spread_pips=1.0,
        now_utc=now,
    )

    assert res["position_id"] > 0
    assert len(fake.order_send_calls) == 2
    assert fake.order_send_calls[0]["type_filling"] == fake.ORDER_FILLING_FOK
    assert fake.order_send_calls[1]["type_filling"] == fake.ORDER_FILLING_IOC
