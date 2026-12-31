from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import pytest

import mt5_broker
from mt5_broker import MT5Broker
from storage import TradeDatabase


class StrictContractMT5:
    """
    Fake MetaTrader5 strictly enforcing documented history_deals_get contract:
    - Accepts ONLY (date_from, date_to), (ticket=order_ticket), or (position=pos_identifier).
    - Passing unsupported keyword `order=` raises TypeError (same as real MT5 API).
    - `ticket=` matches `deal.order` (NOT `deal.ticket`).
    - Supports distinct order, deal, position ticket, and position identifier values.
    """

    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_CONTEST = 1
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
    TRADE_ACTION_SLTP = 6
    TRADE_ACTION_REMOVE = 8

    ORDER_TIME_GTC = 0
    ORDER_TIME_SPECIFIED = 2

    ORDER_FILLING_FOK = 0
    ORDER_FILLING_IOC = 1
    ORDER_FILLING_RETURN = 2

    TRADE_RETCODE_DONE = 10009
    TRADE_RETCODE_DONE_PARTIAL = 10010
    TRADE_RETCODE_INVALID_ORDER = 10013
    TRADE_RETCODE_INVALID_FILL = 10030

    POSITION_TYPE_BUY = 0
    POSITION_TYPE_SELL = 1

    DEAL_ENTRY_IN = 0
    DEAL_ENTRY_OUT = 1

    DEAL_REASON_SL = 4
    DEAL_REASON_TP = 5
    DEAL_REASON_SO = 6

    def __init__(self, balance: float = 10000.0) -> None:
        self.login = 777001
        self.server = "StrictDemo-1"
        self.trade_mode = self.ACCOUNT_TRADE_MODE_DEMO
        self.balance = balance
        self.equity = balance
        self.connected = True
        self.trade_allowed = True

        self.positions: Dict[int, SimpleNamespace] = {}
        self.orders: Dict[int, SimpleNamespace] = {}
        self.deals: List[SimpleNamespace] = []

        self.order_send_calls: List[Dict[str, Any]] = []
        self.history_deals_calls: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []

        # Explicitly distinct IDs to test X-2 and X-7
        self.next_order_id = 1001
        self.next_deal_id = 3001
        self.next_pos_ticket = 2001
        self.next_pos_identifier = 5001

    def initialize(self, **kwargs: Any) -> bool:
        return True

    def shutdown(self) -> None:
        pass

    def last_error(self):
        return (1, "Success")

    def terminal_info(self) -> SimpleNamespace:
        return SimpleNamespace(connected=self.connected, trade_allowed=self.trade_allowed)

    def account_info(self) -> SimpleNamespace:
        return SimpleNamespace(
            login=self.login,
            server=self.server,
            company="StrictBroker",
            currency="USD",
            balance=self.balance,
            equity=self.equity,
            margin_free=self.balance,
            leverage=100,
            trade_mode=self.trade_mode,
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
            trade_mode=self.SYMBOL_TRADE_MODE_FULL,
            trade_stops_level=0,
            trade_freeze_level=0,
            filling_mode=2,  # IOC
            expiration_mode=self.SYMBOL_EXPIRATION_SPECIFIED,
            visible=True,
        )

    def symbol_select(self, symbol: str, enable: bool = True) -> bool:
        return symbol == "EURUSD"

    def symbol_info_tick(self, symbol: str) -> Optional[SimpleNamespace]:
        if symbol != "EURUSD":
            return None
        return SimpleNamespace(
            bid=1.10000,
            ask=1.10020,
            time=int(datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc).timestamp()),
        )

    def order_calc_margin(self, action: int, symbol: str, volume: float, price: float) -> float:
        return 100.0 * float(volume)

    def order_send(self, request: Dict[str, Any]) -> SimpleNamespace:
        self.order_send_calls.append(dict(request))
        action = request.get("action")

        if action == self.TRADE_ACTION_DEAL and "position" not in request:
            order_id = self.next_order_id
            deal_id = self.next_deal_id
            pos_ticket = self.next_pos_ticket
            pos_ident = self.next_pos_identifier
            self.next_order_id += 1
            self.next_deal_id += 1
            self.next_pos_ticket += 1
            self.next_pos_identifier += 1

            pos_type = self.POSITION_TYPE_BUY if request["type"] == self.ORDER_TYPE_BUY else self.POSITION_TYPE_SELL
            self.positions[pos_ticket] = SimpleNamespace(
                ticket=pos_ticket,
                identifier=pos_ident,
                symbol=request["symbol"],
                type=pos_type,
                volume=float(request["volume"]),
                price_open=float(request["price"]),
                sl=float(request.get("sl") or 0.0),
                tp=float(request.get("tp") or 0.0),
                magic=int(request.get("magic") or 0),
            )
            self.deals.append(
                SimpleNamespace(
                    ticket=deal_id,
                    order=order_id,
                    position_id=pos_ident,
                    entry=self.DEAL_ENTRY_IN,
                    price=float(request["price"]),
                    profit=0.0,
                    commission=-1.5,
                    swap=0.0,
                    reason=0,
                    time=int(datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc).timestamp()),
                )
            )
            return SimpleNamespace(
                retcode=self.TRADE_RETCODE_DONE,
                order=order_id,
                deal=deal_id,
                price=float(request["price"]),
                volume=float(request["volume"]),
                comment="Request executed",
            )

        if action == self.TRADE_ACTION_DEAL and "position" in request:
            pos_ticket = int(request["position"])
            lp = self.positions.pop(pos_ticket, None)
            if lp is None:
                return SimpleNamespace(retcode=self.TRADE_RETCODE_INVALID_ORDER, comment="Position not found")
            order_id = self.next_order_id
            deal_id = self.next_deal_id
            self.next_order_id += 1
            self.next_deal_id += 1
            close_px = float(request["price"])
            self.deals.append(
                SimpleNamespace(
                    ticket=deal_id,
                    order=order_id,
                    position_id=int(lp.identifier),
                    entry=self.DEAL_ENTRY_OUT,
                    price=close_px,
                    profit=45.0,
                    commission=-1.5,
                    swap=0.0,
                    reason=0,
                    time=int(datetime(2026, 12, 23, 12, 5, tzinfo=timezone.utc).timestamp()),
                )
            )
            self.balance += 42.0
            self.equity = self.balance
            return SimpleNamespace(
                retcode=self.TRADE_RETCODE_DONE,
                order=order_id,
                deal=deal_id,
                price=close_px,
                volume=float(request["volume"]),
                comment="Position closed",
            )

        if action == self.TRADE_ACTION_PENDING:
            order_id = self.next_order_id
            self.next_order_id += 1
            self.orders[order_id] = SimpleNamespace(
                ticket=order_id,
                symbol=request["symbol"],
                type=request["type"],
                volume_current=float(request["volume"]),
                volume_initial=float(request["volume"]),
                price_open=float(request["price"]),
                sl=float(request.get("sl") or 0.0),
                tp=float(request.get("tp") or 0.0),
                magic=int(request.get("magic") or 0),
                time_expiration=int(request.get("expiration") or 0),
            )
            return SimpleNamespace(
                retcode=self.TRADE_RETCODE_DONE,
                order=order_id,
                deal=0,
                price=float(request["price"]),
                volume=float(request["volume"]),
                comment="Limit placed",
            )

        return SimpleNamespace(retcode=self.TRADE_RETCODE_INVALID_FILL, comment="Unexpected")

    def positions_get(self, ticket: Optional[int] = None, symbol: Optional[str] = None):
        if ticket is not None:
            pos = self.positions.get(int(ticket))
            return (pos,) if pos is not None else ()
        res = list(self.positions.values())
        if symbol is not None:
            res = [p for p in res if p.symbol == symbol]
        return tuple(res)

    def orders_get(self, ticket: Optional[int] = None, symbol: Optional[str] = None):
        if ticket is not None:
            ord_obj = self.orders.get(int(ticket))
            return (ord_obj,) if ord_obj is not None else ()
        res = list(self.orders.values())
        if symbol is not None:
            res = [o for o in res if o.symbol == symbol]
        return tuple(res)

    def history_deals_get(
        self,
        *args: Any,
        ticket: Optional[int] = None,
        position: Optional[int] = None,
    ):
        """
        Documented MT5 Python API signature ONLY:
        - history_deals_get(date_from, date_to)
        - history_deals_get(ticket=order_ticket)
        - history_deals_get(position=position_identifier)
        Notice: `order=` is intentionally NOT accepted!
        """
        self.history_deals_calls.append((args, {"ticket": ticket, "position": position}))
        if ticket is not None:
            return tuple(d for d in self.deals if int(d.order) == int(ticket))
        if position is not None:
            return tuple(d for d in self.deals if int(d.position_id) == int(position))
        if len(args) >= 2:
            return tuple(self.deals)
        return ()


@pytest.fixture
def make_broker(monkeypatch, tmp_path):
    def _factory():
        fake_mt5 = StrictContractMT5()
        monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake_mt5)
        monkeypatch.setattr(mt5_broker.DataProvider, "detect_mt5_server_utc_offset_hours", lambda self, mt5: 0.0)
        db = TradeDatabase(db_path=str(tmp_path / "t04.db"), initial_balance=10000.0)
        broker = MT5Broker(db=db, magic_number=20261209, commission_enabled=False)
        return broker, fake_mt5, db

    return _factory


def test_position_ticket_change_preserves_identity(make_broker):
    """
    T04 (X-2 + X-7):
    - Distinct order (1001), deal (3001), position_ticket (2001), position_identifier (5001).
    - Server changes position ticket 2001 -> 2999 while identifier stays 5001.
    - reconcile_state() must keep position OPEN, preserve risk_amount, NOT create fake -1R loss or orphan duplicate,
      and update stored mt5_ticket to 2999.
    - Subsequent close_position() must close ticket 2999 and query deals by position=5001.
    """
    broker, fake_mt5, db = make_broker()
    now = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)

    res = broker.place_market_order(
        ticker="EURUSD=X",
        symbol="EUR/USD",
        direction="LONG",
        entry_price=1.10020,
        stop_loss=1.09520,
        take_profit=1.11020,
        lot_size=0.20,
        risk_amount=100.0,
        risk_pips=50.0,
        spread_pips=2.0,
        now_utc=now,
    )
    pos_id = res["position_id"]
    pos_before = db.get_position(pos_id)
    assert pos_before is not None
    assert pos_before["meta"]["mt5_ticket"] == 2001
    assert pos_before["meta"]["mt5_position_identifier"] == 5001

    # Verify history_deals_get was NEVER called with deal_ticket=3001 as ticket=
    for _args, kwargs in fake_mt5.history_deals_calls:
        assert kwargs.get("ticket") != 3001

    # Server changes position ticket from 2001 -> 2999, identifier remains 5001
    lp = fake_mt5.positions.pop(2001)
    lp.ticket = 2999
    fake_mt5.positions[2999] = lp

    events = broker.reconcile_state(now_utc=now + timedelta(minutes=1))

    assert not any(e.get("type") == "POSITION_CLOSED" for e in events)
    open_positions = db.get_open_positions()
    closed_positions = db.get_closed_positions()
    assert len(open_positions) == 1
    assert len(closed_positions) == 0

    pos_after = open_positions[0]
    assert pos_after["id"] == pos_id
    assert pos_after["status"] == "OPEN"
    assert pos_after["risk_amount"] == pytest.approx(100.0)
    assert pos_after["meta"]["mt5_ticket"] == 2999
    assert pos_after["meta"]["mt5_position_identifier"] == 5001

    # Closing must target updated ticket 2999 and read deals by position=5001
    close_res = broker.close_position(
        position_id=pos_id,
        exit_price=1.10000,
        exit_reason="MANUAL",
        now_utc=now + timedelta(minutes=5),
    )
    assert close_res["pnl_usd"] == pytest.approx(42.0)  # +45.0 profit - 1.5 in comm - 1.5 out comm
    close_send = fake_mt5.order_send_calls[-1]
    assert close_send["position"] == 2999


def test_pending_limit_fill_and_reconcile_uses_documented_history_deals_contract(make_broker):
    """
    T04 (X-2):
    - Pending limit order executes on server into a position whose ticket != order_ticket.
    - reconcile_state() must NOT pass `order=` to history_deals_get (StrictContractMT5 would raise TypeError).
    - Position is imported with both mt5_ticket and mt5_position_identifier.
    """
    broker, fake_mt5, db = make_broker()
    now = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)

    limit_res = broker.place_limit_order(
        ticker="EURUSD=X",
        symbol="EUR/USD",
        direction="LONG",
        limit_price=1.09800,
        stop_loss=1.09300,
        take_profit=1.10800,
        lot_size=0.20,
        risk_amount=100.0,
        risk_pips=50.0,
        spread_pips=2.0,
        expires_at_utc=now + timedelta(hours=4),
        now_utc=now,
    )
    ord_ticket = limit_res["meta"]["mt5_order_ticket"]
    assert ord_ticket == 1001

    # Simulate server filling the limit order into a position with DIFFERENT ticket (2055) and identifier (5055)
    fake_mt5.orders.pop(ord_ticket)
    fake_mt5.positions[2055] = SimpleNamespace(
        ticket=2055,
        identifier=5055,
        symbol="EURUSD",
        type=fake_mt5.POSITION_TYPE_BUY,
        volume=0.20,
        price_open=1.09800,
        sl=1.09300,
        tp=1.10800,
        magic=broker.magic_number,
    )
    fake_mt5.deals.append(
        SimpleNamespace(
            ticket=3055,
            order=ord_ticket,
            position_id=5055,
            entry=fake_mt5.DEAL_ENTRY_IN,
            price=1.09800,
            profit=0.0,
            commission=-1.0,
            swap=0.0,
            reason=0,
            time=int((now + timedelta(minutes=2)).timestamp()),
        )
    )

    events = broker.reconcile_state(now_utc=now + timedelta(minutes=3))
    assert any(e.get("type") == "ORDER_FILLED" for e in events)
    open_pos = db.get_open_positions()
    assert len(open_pos) == 1
    assert open_pos[0]["meta"]["mt5_ticket"] == 2055
    assert open_pos[0]["meta"]["mt5_position_identifier"] == 5055
    assert open_pos[0]["risk_amount"] == pytest.approx(100.0)


def test_pending_limit_filled_and_closed_between_ticks_without_order_kwarg(make_broker):
    """
    T04 (X-2):
    - Pending limit order fills and closes on server between two reconcile ticks.
    - Must resolve deals via documented history_deals_get contract (no `order=` kwarg).
    """
    broker, fake_mt5, db = make_broker()
    now = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)

    limit_res = broker.place_limit_order(
        ticker="EURUSD=X",
        symbol="EUR/USD",
        direction="LONG",
        limit_price=1.09800,
        stop_loss=1.09300,
        take_profit=1.10800,
        lot_size=0.20,
        risk_amount=100.0,
        risk_pips=50.0,
        spread_pips=2.0,
        expires_at_utc=now + timedelta(hours=4),
        now_utc=now,
    )
    ord_ticket = limit_res["meta"]["mt5_order_ticket"]
    fake_mt5.orders.pop(ord_ticket)

    fake_mt5.deals.extend([
        SimpleNamespace(
            ticket=3071,
            order=ord_ticket,
            position_id=5071,
            entry=fake_mt5.DEAL_ENTRY_IN,
            price=1.09800,
            profit=0.0,
            commission=-1.0,
            swap=0.0,
            reason=0,
            time=int((now + timedelta(minutes=1)).timestamp()),
        ),
        SimpleNamespace(
            ticket=3072,
            order=1099,
            position_id=5071,
            entry=fake_mt5.DEAL_ENTRY_OUT,
            price=1.10800,
            profit=200.0,
            commission=-1.0,
            swap=0.0,
            reason=fake_mt5.DEAL_REASON_TP,
            time=int((now + timedelta(minutes=2)).timestamp()),
        ),
    ])

    events = broker.reconcile_state(now_utc=now + timedelta(minutes=3))
    assert any(e.get("type") == "POSITION_CLOSED" for e in events)
    closed = db.get_closed_positions()
    assert len(closed) == 1
    assert closed[0]["pnl_usd"] == pytest.approx(198.0)


def test_close_position_without_mt5_ticket_does_not_silently_close_in_db(make_broker):
    """
    T04:
    - When a DB position lacks mt5_ticket (and mt5_position_identifier) and cannot be matched on server,
      close_position() must raise an error and leave the position OPEN in SQLite.
    - When it CAN be uniquely matched on server by symbol+magic+direction (or identifier),
      close_position() must send the MT5 close order for that server ticket before closing in SQLite.
    """
    broker, fake_mt5, db = make_broker()
    now = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)

    # Case 1: Missing mt5_ticket and NO matching server position -> must raise, stay OPEN
    pos_id_unmatched = db.create_position(
        order_id=None,
        ticker="EURUSD=X",
        symbol="EUR/USD",
        direction="LONG",
        entry_price=1.10000,
        initial_sl=1.09500,
        current_sl=1.09500,
        take_profit=1.11000,
        lot_size=0.20,
        risk_amount=100.0,
        risk_pips=50.0,
        opened_at_utc=now,
        meta={"broker_symbol": "EURUSD"},  # NO mt5_ticket, NO mt5_position_identifier
    )
    with pytest.raises(RuntimeError):
        broker.close_position(
            position_id=pos_id_unmatched,
            exit_price=1.10000,
            exit_reason="MANUAL",
            now_utc=now + timedelta(minutes=1),
        )
    still_open = db.get_position(pos_id_unmatched)
    assert still_open is not None
    assert still_open["status"] == "OPEN"
    assert len(fake_mt5.order_send_calls) == 0

    # Case 2: Missing mt5_ticket, but unique live server position matches symbol + direction + magic
    fake_mt5.positions[2888] = SimpleNamespace(
        ticket=2888,
        identifier=5888,
        symbol="EURUSD",
        type=fake_mt5.POSITION_TYPE_BUY,
        volume=0.20,
        price_open=1.10000,
        sl=1.09500,
        tp=1.11000,
        magic=broker.magic_number,
    )
    close_res = broker.close_position(
        position_id=pos_id_unmatched,
        exit_price=1.10000,
        exit_reason="MANUAL",
        now_utc=now + timedelta(minutes=2),
    )
    assert len(fake_mt5.order_send_calls) == 1
    assert fake_mt5.order_send_calls[0]["position"] == 2888
    assert close_res["status"] == "CLOSED"


def test_legacy_sqlite_position_without_identifier_fallback(make_broker):
    """
    T04 backward compatibility:
    - Legacy SQLite record has only mt5_ticket=5111 (no mt5_position_identifier).
    - Server position has identifier=5111 and changed ticket=5999.
    - reconcile_state() must match by identifier fallback, keep position OPEN, preserve risk_amount,
      and update meta with new mt5_ticket=5999 and mt5_position_identifier=5111.
    """
    broker, fake_mt5, db = make_broker()
    now = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)

    pos_id = db.create_position(
        order_id=None,
        ticker="EURUSD=X",
        symbol="EUR/USD",
        direction="LONG",
        entry_price=1.10000,
        initial_sl=1.09500,
        current_sl=1.09500,
        take_profit=1.11000,
        lot_size=0.20,
        risk_amount=150.0,
        risk_pips=50.0,
        opened_at_utc=now,
        meta={"mt5_ticket": 5111, "broker_symbol": "EURUSD"},
    )
    fake_mt5.positions[5999] = SimpleNamespace(
        ticket=5999,
        identifier=5111,
        symbol="EURUSD",
        type=fake_mt5.POSITION_TYPE_BUY,
        volume=0.20,
        price_open=1.10000,
        sl=1.09500,
        tp=1.11000,
        magic=broker.magic_number,
    )

    events = broker.reconcile_state(now_utc=now + timedelta(minutes=1))
    assert not any(e.get("type") == "POSITION_CLOSED" for e in events)
    open_positions = db.get_open_positions()
    assert len(open_positions) == 1
    assert open_positions[0]["id"] == pos_id
    assert open_positions[0]["risk_amount"] == pytest.approx(150.0)
    assert open_positions[0]["meta"]["mt5_ticket"] == 5999
    assert open_positions[0]["meta"]["mt5_position_identifier"] == 5111
