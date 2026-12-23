from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

import mt5_broker
from mt5_broker import MT5Broker
from risk_manager import RiskManager
from storage import TradeDatabase
from trade_manager import TradeManager


class FlakyIPCMT5:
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
        self.login = 888001
        self.server = "FlakyDemo-1"
        self.trade_mode = self.ACCOUNT_TRADE_MODE_DEMO
        self.balance = balance
        self.equity = balance
        self.connected = True
        self.trade_allowed = True

        self.positions_mode: str = "ok"  # "ok", "none", "raise"
        self.orders_mode: str = "ok"     # "ok", "none", "raise"

        self.positions: Dict[int, SimpleNamespace] = {}
        self.orders: Dict[int, SimpleNamespace] = {}
        self.deals: List[SimpleNamespace] = []
        self.order_send_calls: List[Dict[str, Any]] = []
        self._next_id = 4001

    def initialize(self, **kwargs: Any) -> bool:
        return True

    def shutdown(self) -> None:
        pass

    def last_error(self):
        return (-10001, "IPC timeout")

    def terminal_info(self) -> SimpleNamespace:
        return SimpleNamespace(connected=self.connected, trade_allowed=self.trade_allowed)

    def account_info(self) -> SimpleNamespace:
        return SimpleNamespace(
            login=self.login,
            server=self.server,
            company="FlakyBroker",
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
            filling_mode=2,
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

    def positions_get(self, ticket: Optional[int] = None, symbol: Optional[str] = None):
        if ticket is None and symbol is None:
            if self.positions_mode == "none":
                return None
            if self.positions_mode == "raise":
                raise RuntimeError("IPC connection dropped on positions_get")
        if ticket is not None:
            pos = self.positions.get(int(ticket))
            return (pos,) if pos is not None else ()
        res = list(self.positions.values())
        if symbol is not None:
            res = [p for p in res if p.symbol == symbol]
        return tuple(res)

    def orders_get(self, ticket: Optional[int] = None, symbol: Optional[str] = None):
        if ticket is None and symbol is None:
            if self.orders_mode == "none":
                return None
            if self.orders_mode == "raise":
                raise RuntimeError("IPC connection dropped on orders_get")
        if ticket is not None:
            ord_obj = self.orders.get(int(ticket))
            return (ord_obj,) if ord_obj is not None else ()
        res = list(self.orders.values())
        if symbol is not None:
            res = [o for o in res if o.symbol == symbol]
        return tuple(res)

    def history_deals_get(self, *args: Any, ticket: Optional[int] = None, position: Optional[int] = None):
        if ticket is not None:
            return tuple(d for d in self.deals if int(d.order) == int(ticket))
        if position is not None:
            return tuple(d for d in self.deals if int(d.position_id) == int(position))
        return ()

    def order_send(self, request: Dict[str, Any]) -> SimpleNamespace:
        self.order_send_calls.append(dict(request))
        action = request.get("action")
        if action == self.TRADE_ACTION_DEAL and "position" not in request:
            tid = self._next_id
            self._next_id += 1
            self.positions[tid] = SimpleNamespace(
                ticket=tid,
                identifier=tid,
                symbol=request["symbol"],
                type=self.POSITION_TYPE_BUY if request["type"] == self.ORDER_TYPE_BUY else self.POSITION_TYPE_SELL,
                volume=float(request["volume"]),
                price_open=float(request["price"]),
                sl=float(request.get("sl") or 0.0),
                tp=float(request.get("tp") or 0.0),
                magic=int(request.get("magic") or 0),
            )
            return SimpleNamespace(
                retcode=self.TRADE_RETCODE_DONE,
                order=tid,
                deal=tid,
                price=float(request["price"]),
                volume=float(request["volume"]),
                comment="OK",
            )
        if action == self.TRADE_ACTION_DEAL and "position" in request:
            pos_ticket = int(request["position"])
            self.positions.pop(pos_ticket, None)
            return SimpleNamespace(
                retcode=self.TRADE_RETCODE_DONE,
                order=pos_ticket,
                deal=pos_ticket,
                price=float(request["price"]),
                volume=float(request["volume"]),
                comment="Closed",
            )
        if action == self.TRADE_ACTION_PENDING:
            oid = self._next_id
            self._next_id += 1
            self.orders[oid] = SimpleNamespace(
                ticket=oid,
                symbol=request["symbol"],
                type=request["type"],
                volume_current=float(request["volume"]),
                price_open=float(request["price"]),
                sl=float(request.get("sl") or 0.0),
                tp=float(request.get("tp") or 0.0),
                magic=int(request.get("magic") or 0),
            )
            return SimpleNamespace(
                retcode=self.TRADE_RETCODE_DONE,
                order=oid,
                deal=0,
                price=float(request["price"]),
                volume=float(request["volume"]),
                comment="Limit OK",
            )
        return SimpleNamespace(retcode=self.TRADE_RETCODE_INVALID_FILL, comment="Unexpected")


def _sample_market_signal() -> Dict[str, Any]:
    return {
        "ticker": "EURUSD=X",
        "symbol": "EUR/USD",
        "action": "LONG",
        "entry_price": 1.10020,
        "stop_loss": 1.09520,
        "take_profit": 1.11020,
        "confidence_score": 85.0,
        "risk_reward_ratio": 2.0,
        "spread_pips": 2.0,
    }


def _sample_limit_signal() -> Dict[str, Any]:
    return {
        "ticker": "EURUSD=X",
        "symbol": "EUR/USD",
        "action": "WAIT_PULLBACK",
        "entry_price": 1.10020,
        "pullback_entry": 1.09800,
        "stop_loss": 1.09300,
        "take_profit": 1.10800,
        "confidence_score": 85.0,
        "risk_reward_ratio": 2.0,
        "spread_pips": 2.0,
    }


@pytest.fixture
def make_env(monkeypatch, tmp_path):
    def _factory():
        fake_mt5 = FlakyIPCMT5()
        monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake_mt5)
        monkeypatch.setattr(mt5_broker.DataProvider, "detect_mt5_server_utc_offset_hours", lambda self, mt5: 0.0)
        db = TradeDatabase(db_path=str(tmp_path / "t05.db"), initial_balance=10000.0)
        broker = MT5Broker(db=db, magic_number=20261209)
        rm = RiskManager()
        tm = TradeManager(broker=broker, risk_manager=rm)
        return tm, broker, fake_mt5, db

    return _factory


def test_reconcile_ipc_failure_blocks_entry(make_env, monkeypatch):
    """
    T05 (X-3):
    - When positions_get() or orders_get() returns None or raises an exception,
      reconcile_state() marks last_reconcile_ok=False and TradeManager.process_ai_signals()
      strictly blocks new entries (0 calls to place_market_order / place_limit_order).
    - Once reconciliation succeeds again, entries are automatically unblocked.
    """
    tm, broker, fake_mt5, db = make_env()
    now = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)

    market_calls: List[Any] = []
    limit_calls: List[Any] = []
    orig_market = broker.place_market_order
    orig_limit = broker.place_limit_order

    def spy_market(*args, **kwargs):
        market_calls.append((args, kwargs))
        return orig_market(*args, **kwargs)

    def spy_limit(*args, **kwargs):
        limit_calls.append((args, kwargs))
        return orig_limit(*args, **kwargs)

    monkeypatch.setattr(broker, "place_market_order", spy_market)
    monkeypatch.setattr(broker, "place_limit_order", spy_limit)

    # 1. positions_get() returns None -> blocked
    fake_mt5.positions_mode = "none"
    fake_mt5.orders_mode = "ok"
    ev1 = tm.process_ai_signals([_sample_market_signal(), _sample_limit_signal()], now_utc=now)
    assert broker.last_reconcile_ok is False
    assert len(market_calls) == 0
    assert len(limit_calls) == 0
    assert any("RECONCILE" in str(e.get("type", "")) or "BLOCK" in str(e.get("type", "")) for e in ev1)

    # 2. orders_get() returns None -> blocked
    fake_mt5.positions_mode = "ok"
    fake_mt5.orders_mode = "none"
    tm.process_ai_signals([_sample_market_signal()], now_utc=now + timedelta(minutes=1))
    assert broker.last_reconcile_ok is False
    assert len(market_calls) == 0
    assert len(limit_calls) == 0

    # 3. positions_get() raises exception -> blocked
    fake_mt5.positions_mode = "raise"
    fake_mt5.orders_mode = "ok"
    tm.process_ai_signals([_sample_market_signal()], now_utc=now + timedelta(minutes=2))
    assert broker.last_reconcile_ok is False
    assert len(market_calls) == 0
    assert len(limit_calls) == 0

    # 4. orders_get() raises exception -> blocked
    fake_mt5.positions_mode = "ok"
    fake_mt5.orders_mode = "raise"
    tm.process_ai_signals([_sample_limit_signal()], now_utc=now + timedelta(minutes=3))
    assert broker.last_reconcile_ok is False
    assert len(market_calls) == 0
    assert len(limit_calls) == 0

    # 5. Recovery: IPC healthy again -> reconciliation succeeds and new entry is allowed
    fake_mt5.positions_mode = "ok"
    fake_mt5.orders_mode = "ok"
    ev5 = tm.process_ai_signals([_sample_market_signal()], now_utc=now + timedelta(minutes=4))
    assert broker.last_reconcile_ok is True
    assert len(market_calls) == 1
    assert any(e.get("type") == "ORDER_FILLED" for e in ev5)
    assert len(db.get_open_positions()) == 1


def test_reconcile_failure_keeps_emergency_close_all_available(make_env):
    """
    T05:
    - Even when reconcile_state fails (e.g. orders_get() returns None),
      emergency_close_all() must still be able to close existing open positions.
    """
    tm, broker, fake_mt5, db = make_env()
    now = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)

    # First open a valid position while IPC is healthy
    tm.process_ai_signals([_sample_market_signal()], now_utc=now)
    assert len(db.get_open_positions()) == 1

    # Now break orders_get() during reconcile, while ticket-based position close still works
    fake_mt5.orders_mode = "none"
    ev = tm.emergency_close_all(now_utc=now + timedelta(minutes=1))
    assert broker.last_reconcile_ok is False
    assert any(e.get("type") == "POSITION_CLOSED" for e in ev)
    assert len(db.get_open_positions()) == 0
