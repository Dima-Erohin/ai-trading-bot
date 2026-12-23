from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

import mt5_broker
from mt5_broker import MT5Broker
from risk_manager import RiskManager
from storage import TradeDatabase
from trade_manager import TradeManager


class ExposureSyncMT5:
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

    _SYMBOLS = {
        "EURUSD": {"digits": 5, "point": 0.00001, "tick_size": 0.00001, "tick_value": 1.0, "bid": 1.10000, "ask": 1.10020},
        "GBPUSD": {"digits": 5, "point": 0.00001, "tick_size": 0.00001, "tick_value": 1.0, "bid": 1.25000, "ask": 1.25020},
        "AUDJPY": {"digits": 3, "point": 0.001, "tick_size": 0.001, "tick_value": 0.65, "bid": 100.000, "ask": 100.020},
        "NZDCAD": {"digits": 5, "point": 0.00001, "tick_size": 0.00001, "tick_value": 0.72, "bid": 0.82000, "ask": 0.82020},
    }

    def __init__(self, balance: float = 10000.0) -> None:
        self.login = 999001
        self.server = "ExposureDemo-1"
        self.trade_mode = self.ACCOUNT_TRADE_MODE_DEMO
        self.balance = balance
        self.equity = balance
        self.connected = True
        self.trade_allowed = True

        self.positions: Dict[int, SimpleNamespace] = {}
        self.orders: Dict[int, SimpleNamespace] = {}
        self.deals: List[SimpleNamespace] = []
        self.order_send_calls: List[Dict[str, Any]] = []
        self._next_id = 6001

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
            company="ExposureBroker",
            currency="USD",
            balance=self.balance,
            equity=self.equity,
            margin_free=self.balance,
            leverage=100,
            trade_mode=self.trade_mode,
        )

    def symbols_get(self):
        return [SimpleNamespace(name=s) for s in self._SYMBOLS]

    def symbol_info(self, symbol: str) -> Optional[SimpleNamespace]:
        spec = self._SYMBOLS.get(symbol)
        if spec is None:
            return None
        return SimpleNamespace(
            name=symbol,
            digits=spec["digits"],
            point=spec["point"],
            trade_tick_size=spec["tick_size"],
            trade_tick_value=spec["tick_value"],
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
        return symbol in self._SYMBOLS

    def symbol_info_tick(self, symbol: str) -> Optional[SimpleNamespace]:
        spec = self._SYMBOLS.get(symbol)
        if spec is None:
            return None
        return SimpleNamespace(
            bid=spec["bid"],
            ask=spec["ask"],
            time=int(datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc).timestamp()),
        )

    def order_calc_margin(self, action: int, symbol: str, volume: float, price: float) -> float:
        return 100.0 * float(volume)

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

    def history_deals_get(self, *args: Any, ticket: Optional[int] = None, position: Optional[int] = None):
        if ticket is not None:
            return tuple(d for d in self.deals if int(d.order) == int(ticket))
        if position is not None:
            return tuple(d for d in self.deals if int(d.position_id) == int(position))
        return ()

    def order_send(self, request: Dict[str, Any]) -> SimpleNamespace:
        self.order_send_calls.append(dict(request))
        action = request.get("action")
        if action == self.TRADE_ACTION_REMOVE:
            oid = int(request["order"])
            self.orders.pop(oid, None)
            return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, order=oid, comment="Removed")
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
        return SimpleNamespace(retcode=self.TRADE_RETCODE_INVALID_FILL, comment="Unexpected")


@pytest.fixture
def make_env(monkeypatch, tmp_path):
    def _factory():
        fake_mt5 = ExposureSyncMT5()
        monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake_mt5)
        monkeypatch.setattr(mt5_broker.DataProvider, "detect_mt5_server_utc_offset_hours", lambda self, mt5: 0.0)
        db = TradeDatabase(db_path=str(tmp_path / "t06.db"), initial_balance=10000.0)
        broker = MT5Broker(db=db, magic_number=20261209)
        rm = RiskManager(max_open_positions=5, daily_max_loss_pct=5.0, max_total_open_risk_pct=5.0)
        tm = TradeManager(broker=broker, risk_manager=rm)
        return tm, broker, fake_mt5, db

    return _factory


def test_orphan_pending_and_missing_sl(make_env):
    """
    T06 (P2-3 + X-4):
    1. Server LIMIT order with our magic missing from SQLite -> imported as PENDING (other magic ignored).
    2. Live OPEN position whose volume (1.0 -> 0.4), sl, and tp changed on server -> synced into SQLite.
    3. Orphan OPEN position with sl=0 on server -> SQLite does NOT store fabricated 1% SL / 2% TP,
       marks position unprotected/unknown risk, and blocks new entries on another instrument.
    """
    tm, broker, fake_mt5, db = make_env()
    now = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)

    # --- Part 1: Server orphan LIMIT order with our magic (plus foreign magic order to ignore) ---
    fake_mt5.orders[7001] = SimpleNamespace(
        ticket=7001,
        symbol="GBPUSD",
        type=fake_mt5.ORDER_TYPE_BUY_LIMIT,
        volume_current=0.10,
        volume_initial=0.10,
        price_open=1.24500,
        sl=1.24000,
        tp=1.25500,
        magic=broker.magic_number,
        time_expiration=int((now + timedelta(hours=3)).timestamp()),
    )
    fake_mt5.orders[7999] = SimpleNamespace(
        ticket=7999,
        symbol="AUDJPY",
        type=fake_mt5.ORDER_TYPE_SELL_LIMIT,
        volume_current=0.10,
        volume_initial=0.10,
        price_open=101.000,
        sl=101.500,
        tp=100.000,
        magic=111111,  # foreign EA — must NOT be imported
        time_expiration=0,
    )

    # --- Part 2: Existing OPEN position in SQLite with volume=1.0, sl=1.09500, tp=1.11000 ---
    pos_id = db.create_position(
        order_id=None,
        ticker="EURUSD=X",
        symbol="EUR/USD",
        direction="LONG",
        entry_price=1.10000,
        initial_sl=1.09500,
        current_sl=1.09500,
        take_profit=1.11000,
        lot_size=1.0,
        risk_amount=100.0,
        risk_pips=50.0,
        opened_at_utc=now,
        meta={"mt5_ticket": 8001, "mt5_position_identifier": 8001, "broker_symbol": "EURUSD"},
    )
    # On server, volume dropped 1.0 -> 0.4, SL moved to 1.10050, TP moved to 1.11500
    fake_mt5.positions[8001] = SimpleNamespace(
        ticket=8001,
        identifier=8001,
        symbol="EURUSD",
        type=fake_mt5.POSITION_TYPE_BUY,
        volume=0.4,
        price_open=1.10000,
        sl=1.10050,
        tp=1.11500,
        magic=broker.magic_number,
    )

    # --- Part 3: Orphan OPEN position on server with sl=0 (and tp=0) ---
    fake_mt5.positions[8002] = SimpleNamespace(
        ticket=8002,
        identifier=8002,
        symbol="AUDJPY",
        type=fake_mt5.POSITION_TYPE_BUY,
        volume=0.20,
        price_open=100.000,
        sl=0.0,
        tp=0.0,
        magic=broker.magic_number,
    )

    broker.reconcile_state(now_utc=now + timedelta(minutes=1))

    # Assert Part 1: orphan LIMIT order imported as PENDING (and foreign magic ignored)
    pending = db.get_pending_orders()
    assert len(pending) == 1
    assert pending[0]["meta"]["mt5_order_ticket"] == 7001
    assert pending[0]["status"] == "PENDING"
    assert pending[0]["direction"] == "LONG"
    assert pending[0]["lot_size"] == pytest.approx(0.10)
    assert pending[0]["stop_loss"] == pytest.approx(1.24000)
    assert pending[0]["risk_amount"] > 0.0  # 50 pips * $1/pip * 0.10 = $50.0

    # Assert Part 2: existing OPEN position synced volume, sl, tp from server
    synced_pos = db.get_position(pos_id)
    assert synced_pos is not None
    assert synced_pos["lot_size"] == pytest.approx(0.4)
    assert synced_pos["current_sl"] == pytest.approx(1.10050)
    assert synced_pos["take_profit"] == pytest.approx(1.11500)

    # Assert Part 3: orphan OPEN position with sl=0 has NO fabricated 1% SL / 2% TP
    open_positions = db.get_open_positions()
    orphan_list = [p for p in open_positions if p["meta"].get("mt5_ticket") == 8002]
    assert len(orphan_list) == 1
    orphan = orphan_list[0]
    assert orphan["initial_sl"] == 0.0
    assert orphan["current_sl"] == 0.0
    assert orphan["take_profit"] == 0.0
    assert orphan["meta"].get("missing_sl") is True or orphan["meta"].get("unprotected") is True
    assert orphan["meta"].get("unknown_risk") is True

    # Assert Part 3b: New entry on a completely UNRELATED instrument (NZDCAD) is strictly BLOCKED
    new_signal = {
        "ticker": "NZDCAD=X",
        "symbol": "NZD/CAD",
        "action": "LONG",
        "entry_price": 0.82020,
        "stop_loss": 0.81520,
        "take_profit": 0.83020,
        "confidence_score": 90.0,
        "risk_reward_ratio": 2.0,
        "spread_pips": 2.0,
    }
    calls_before = len(fake_mt5.order_send_calls)
    events = tm.process_ai_signals([new_signal], now_utc=now + timedelta(minutes=2))
    assert len(fake_mt5.order_send_calls) == calls_before
    assert any(e.get("type") == "SIGNAL_REJECTED_RISK" for e in events)
    assert not any(e.get("type") == "ORDER_FILLED" for e in events)

    # Assert recovery: Once the unprotected orphan gets a real server SL (99.500), entry is unblocked!
    fake_mt5.positions[8002].sl = 99.500
    events_after_sl = tm.process_ai_signals([new_signal], now_utc=now + timedelta(minutes=3))
    assert any(e.get("type") == "ORDER_FILLED" for e in events_after_sl)
    assert len(fake_mt5.order_send_calls) == calls_before + 1


def test_emergency_close_all_cancels_recovered_orphan_limit(make_env):
    """
    T06 (P2-3):
    - Recovered orphan server LIMIT order is visible to /close_all (emergency_close_all)
      and gets cancelled on MT5 server.
    """
    tm, broker, fake_mt5, db = make_env()
    now = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)

    fake_mt5.orders[7123] = SimpleNamespace(
        ticket=7123,
        symbol="GBPUSD",
        type=fake_mt5.ORDER_TYPE_BUY_LIMIT,
        volume_current=0.10,
        volume_initial=0.10,
        price_open=1.24500,
        sl=1.24000,
        tp=1.25500,
        magic=broker.magic_number,
        time_expiration=0,
    )

    events = tm.emergency_close_all(now_utc=now)
    assert any(e.get("type") == "ORDER_CANCELLED" for e in events)
    assert 7123 not in fake_mt5.orders
    assert len(db.get_pending_orders()) == 0
