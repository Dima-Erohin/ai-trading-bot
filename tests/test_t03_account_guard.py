import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

import pytest

import mt5_broker
import scheduler
from mt5_broker import MT5Broker
from scheduler import AccountProfile, AutonomousRunner
from storage import TradeDatabase


class FakeGuardMT5:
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

    DEAL_REASON_SL = 4
    DEAL_REASON_TP = 5
    DEAL_REASON_SO = 6

    def __init__(
        self,
        login: int = 123456,
        server: str = "Demo-1",
        trade_mode: int = ACCOUNT_TRADE_MODE_DEMO,
        balance: float = 10000.0,
        on_initialize: Optional[Callable[[Dict[str, Any]], bool]] = None,
        on_symbol_info: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.login = login
        self.server = server
        self.trade_mode = trade_mode
        self.balance = balance
        self.equity = balance
        self.connected = True
        self.trade_allowed = True

        self._on_initialize = on_initialize
        self._on_symbol_info = on_symbol_info

        self.init_calls: List[Dict[str, Any]] = []
        self.shutdown_calls: int = 0
        self.order_send_calls: List[Dict[str, Any]] = []
        self._next_ticket = 2001
        self._positions: Dict[int, SimpleNamespace] = {}
        self._orders: Dict[int, SimpleNamespace] = {}
        self._deals: Dict[int, SimpleNamespace] = {}

    def initialize(self, **kwargs: Any) -> bool:
        self.init_calls.append(dict(kwargs))
        if self._on_initialize is not None:
            return bool(self._on_initialize(kwargs))
        return True

    def shutdown(self) -> None:
        self.shutdown_calls += 1

    def last_error(self):
        return (1, "Success")

    def terminal_info(self) -> SimpleNamespace:
        return SimpleNamespace(connected=self.connected, trade_allowed=self.trade_allowed)

    def account_info(self) -> SimpleNamespace:
        return SimpleNamespace(
            login=self.login,
            server=self.server,
            company="FakeBroker",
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
        if self._on_symbol_info is not None:
            self._on_symbol_info(symbol)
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
            filling_mode=1,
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
        ticket = self._next_ticket
        self._next_ticket += 1
        req_action = request.get("action")
        req_price = float(request.get("price", 1.10010))
        req_vol = float(request.get("volume", 0.1))

        if req_action == self.TRADE_ACTION_REMOVE:
            ord_ticket = int(request["order"])
            self._orders.pop(ord_ticket, None)
            return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, order=ord_ticket, comment="Removed")

        if req_action == self.TRADE_ACTION_SLTP:
            pos_ticket = int(request["position"])
            if pos_ticket in self._positions:
                self._positions[pos_ticket].sl = float(request["sl"])
                self._positions[pos_ticket].tp = float(request["tp"])
            return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, order=pos_ticket, comment="Modified")

        if req_action == self.TRADE_ACTION_DEAL and "position" in request:
            pos_ticket = int(request["position"])
            self._positions.pop(pos_ticket, None)
            deal = SimpleNamespace(
                ticket=ticket,
                position_id=pos_ticket,
                entry=1,
                price=req_price,
                profit=15.0,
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
                magic=int(request.get("magic", 0)),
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
                comment="Opened",
            )

        if req_action == self.TRADE_ACTION_PENDING:
            self._orders[ticket] = SimpleNamespace(
                ticket=ticket,
                symbol=request["symbol"],
                type=request["type"],
                volume_current=req_vol,
                price_open=req_price,
                magic=int(request.get("magic", 0)),
            )
            return SimpleNamespace(
                retcode=self.TRADE_RETCODE_DONE,
                order=ticket,
                deal=0,
                price=req_price,
                volume=req_vol,
                comment="Pending",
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

    def history_deals_get(
        self,
        ticket: Optional[int] = None,
        position: Optional[int] = None,
        order: Optional[int] = None,
    ):
        if ticket is not None:
            deal = self._deals.get(int(ticket))
            return (deal,) if deal is not None else ()
        if position is not None:
            return tuple(d for d in self._deals.values() if d.position_id == int(position))
        return ()


@pytest.fixture(autouse=True)
def clean_mt5_env(monkeypatch):
    for key in (
        "ALLOW_LIVE_TRADING",
        "DUAL_DEMO_MODE",
        "MT5_LOGIN",
        "MT5_PASSWORD",
        "MT5_SERVER",
        "MT5_BRIDGE_HOST",
        "MT5_BRIDGE_PORT",
    ):
        monkeypatch.delenv(key, raising=False)


def _assert_all_ops_blocked(
    broker: MT5Broker,
    fake: FakeGuardMT5,
    db: TradeDatabase,
    pos_id: int,
    order_id: int,
    now: datetime,
    expected_balance: float,
) -> None:
    fake.order_send_calls.clear()

    with pytest.raises(RuntimeError):
        broker.place_market_order(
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

    with pytest.raises(RuntimeError):
        broker.place_limit_order(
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

    with pytest.raises(RuntimeError):
        broker.modify_position_sl(position_id=pos_id, new_sl=1.10010, breakeven_moved=True)

    with pytest.raises(RuntimeError):
        broker.cancel_order(order_id=order_id, reason="TEST_CANCEL", now_utc=now)

    with pytest.raises(RuntimeError):
        broker.close_position(position_id=pos_id, exit_price=1.10000, exit_reason="MANUAL", now_utc=now)

    with pytest.raises(RuntimeError):
        broker.reconcile_state(now_utc=now)

    with pytest.raises(RuntimeError):
        broker.get_account_info()

    assert len(fake.order_send_calls) == 0
    assert db.get_account_state()["balance"] == pytest.approx(expected_balance)


def test_account_switch_blocks_trading(monkeypatch):
    fake = FakeGuardMT5(
        login=123456,
        server="Demo-1",
        trade_mode=FakeGuardMT5.ACCOUNT_TRADE_MODE_DEMO,
        balance=10000.0,
    )
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake)
    db = TradeDatabase(":memory:")
    broker = MT5Broker(db=db, allow_live=False)

    now = datetime(2026, 12, 23, 12, 0, 0, tzinfo=timezone.utc)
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
    pos_id = market_res["position_id"]
    order_id = limit_res["order_id"]

    # Case (a): trade_mode changes DEMO -> REAL (same login & server)
    fake.trade_mode = FakeGuardMT5.ACCOUNT_TRADE_MODE_REAL
    fake.balance = 999999.0
    _assert_all_ops_blocked(broker, fake, db, pos_id, order_id, now, expected_balance=10000.0)

    # Case (b): login changes 123456 -> 654321 (still DEMO, same server)
    fake.trade_mode = FakeGuardMT5.ACCOUNT_TRADE_MODE_DEMO
    fake.login = 654321
    fake.balance = 888888.0
    _assert_all_ops_blocked(broker, fake, db, pos_id, order_id, now, expected_balance=10000.0)

    # Case (c): server changes "Demo-1" -> "Demo-2" (still DEMO, same login)
    fake.login = 123456
    fake.server = "Demo-2"
    fake.balance = 777777.0
    _assert_all_ops_blocked(broker, fake, db, pos_id, order_id, now, expected_balance=10000.0)


def test_mid_operation_toctou_switch_before_order_send(monkeypatch):
    switch_armed = {"active": False}
    fake_holder: Dict[str, FakeGuardMT5] = {}

    def _on_symbol_info(sym: str) -> None:
        if switch_armed["active"]:
            # Simulate account switching right after _ensure_connected() passed
            fake_holder["fake"].trade_mode = FakeGuardMT5.ACCOUNT_TRADE_MODE_REAL
            fake_holder["fake"].login = 999999

    fake = FakeGuardMT5(
        login=123456,
        server="Demo-1",
        trade_mode=FakeGuardMT5.ACCOUNT_TRADE_MODE_DEMO,
        on_symbol_info=_on_symbol_info,
    )
    fake_holder["fake"] = fake
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake)
    db = TradeDatabase(":memory:")
    broker = MT5Broker(db=db, allow_live=False)

    # Arm switch to fire inside symbol_info(), after _ensure_connected() succeeded
    switch_armed["active"] = True
    now = datetime(2026, 12, 23, 12, 0, 0, tzinfo=timezone.utc)
    with pytest.raises(RuntimeError):
        broker.place_market_order(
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
    assert len(fake.order_send_calls) == 0


def test_sqlite_db_rejects_different_account_on_reconnect(monkeypatch, tmp_path):
    db_file = tmp_path / "mt5_bound.db"
    fake = FakeGuardMT5(
        login=123456,
        server="Demo-1",
        trade_mode=FakeGuardMT5.ACCOUNT_TRADE_MODE_DEMO,
        balance=10000.0,
    )
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake)

    db1 = TradeDatabase(str(db_file))
    broker1 = MT5Broker(db=db1, allow_live=False)
    bound_raw = db1.get_state("mt5_bound_account")
    assert bound_raw is not None
    assert json.loads(bound_raw) == {
        "login": 123456,
        "server": "Demo-1",
        "trade_mode": FakeGuardMT5.ACCOUNT_TRADE_MODE_DEMO,
    }
    broker1.disconnect()
    db1.close()

    # Different login -> rejected + shutdown called
    fake_diff_login = FakeGuardMT5(
        login=654321,
        server="Demo-1",
        trade_mode=FakeGuardMT5.ACCOUNT_TRADE_MODE_DEMO,
        balance=55555.0,
    )
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake_diff_login)
    db2 = TradeDatabase(str(db_file))
    with pytest.raises(RuntimeError):
        MT5Broker(db=db2, allow_live=False)
    assert fake_diff_login.shutdown_calls == 1
    assert db2.get_account_state()["balance"] == pytest.approx(10000.0)
    db2.close()

    # Different server -> rejected + shutdown called
    fake_diff_server = FakeGuardMT5(
        login=123456,
        server="Demo-2",
        trade_mode=FakeGuardMT5.ACCOUNT_TRADE_MODE_DEMO,
        balance=55555.0,
    )
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake_diff_server)
    db3 = TradeDatabase(str(db_file))
    with pytest.raises(RuntimeError):
        MT5Broker(db=db3, allow_live=False)
    assert fake_diff_server.shutdown_calls == 1
    db3.close()

    # Different trade_mode (DEMO -> REAL even with both live keys enabled) -> rejected!
    monkeypatch.setenv("ALLOW_LIVE_TRADING", "1")
    fake_diff_mode = FakeGuardMT5(
        login=123456,
        server="Demo-1",
        trade_mode=FakeGuardMT5.ACCOUNT_TRADE_MODE_REAL,
        balance=55555.0,
    )
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake_diff_mode)
    db4 = TradeDatabase(str(db_file))
    with pytest.raises(RuntimeError):
        MT5Broker(db=db4, allow_live=True)
    assert fake_diff_mode.shutdown_calls == 1
    db4.close()

    # Exact same (login, server, trade_mode) -> succeeds
    monkeypatch.delenv("ALLOW_LIVE_TRADING", raising=False)
    fake_same = FakeGuardMT5(
        login=123456,
        server="Demo-1",
        trade_mode=FakeGuardMT5.ACCOUNT_TRADE_MODE_DEMO,
        balance=10250.0,
    )
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake_same)
    db5 = TradeDatabase(str(db_file))
    broker5 = MT5Broker(db=db5, allow_live=False)
    assert broker5.get_account_info()["balance"] == pytest.approx(10250.0)
    broker5.disconnect()
    db5.close()


def test_explicit_login_server_mismatch_on_connect(monkeypatch):
    # Mismatched login
    fake_login = FakeGuardMT5(login=222222, server="ExpectedSrv")
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake_login)
    db1 = TradeDatabase(":memory:")
    with pytest.raises(RuntimeError):
        MT5Broker(db=db1, login=111111, server="ExpectedSrv", allow_live=False)
    assert fake_login.shutdown_calls == 1
    assert db1.get_state("mt5_bound_account") is None

    # Mismatched server
    fake_server = FakeGuardMT5(login=111111, server="OtherSrv")
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake_server)
    db2 = TradeDatabase(":memory:")
    with pytest.raises(RuntimeError):
        MT5Broker(db=db2, login=111111, server="ExpectedSrv", allow_live=False)
    assert fake_server.shutdown_calls == 1
    assert db2.get_state("mt5_bound_account") is None

    # Invalid empty server / zero login from terminal
    fake_invalid = FakeGuardMT5(login=0, server="   ")
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake_invalid)
    db3 = TradeDatabase(":memory:")
    with pytest.raises(RuntimeError):
        MT5Broker(db=db3, allow_live=False)
    assert fake_invalid.shutdown_calls == 1


def test_two_key_live_guard(monkeypatch):
    fake_real = FakeGuardMT5(
        login=700001,
        server="Live-Srv",
        trade_mode=FakeGuardMT5.ACCOUNT_TRADE_MODE_REAL,
        balance=5000.0,
    )
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake_real)

    # 1. allow_live=True with ALLOW_LIVE_TRADING unset or != "1" -> RuntimeError in BOTH AutonomousRunner and MT5Broker
    for bad_val in (None, "", "0", "true", "yes", "2"):
        if bad_val is None:
            monkeypatch.delenv("ALLOW_LIVE_TRADING", raising=False)
        else:
            monkeypatch.setenv("ALLOW_LIVE_TRADING", bad_val)

        with pytest.raises(RuntimeError):
            AutonomousRunner(broker_type="mt5", allow_live=True)

        with pytest.raises(RuntimeError):
            MT5Broker(db=TradeDatabase(":memory:"), allow_live=True)

    # 2. allow_live=False with ALLOW_LIVE_TRADING=1 -> STILL blocks REAL and CONTEST accounts
    monkeypatch.setenv("ALLOW_LIVE_TRADING", "1")
    fake_real_2 = FakeGuardMT5(
        login=700001,
        server="Live-Srv",
        trade_mode=FakeGuardMT5.ACCOUNT_TRADE_MODE_REAL,
    )
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake_real_2)
    with pytest.raises(RuntimeError):
        MT5Broker(db=TradeDatabase(":memory:"), allow_live=False)
    assert fake_real_2.shutdown_calls == 1

    fake_contest = FakeGuardMT5(
        login=700002,
        server="Contest-Srv",
        trade_mode=FakeGuardMT5.ACCOUNT_TRADE_MODE_CONTEST,
    )
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake_contest)
    with pytest.raises(RuntimeError):
        MT5Broker(db=TradeDatabase(":memory:"), allow_live=False)
    assert fake_contest.shutdown_calls == 1

    # 3. allow_live=True + ALLOW_LIVE_TRADING=1 (single account, non-dual-demo) -> allows REAL and binds SQLite
    monkeypatch.setenv("ALLOW_LIVE_TRADING", "1")
    fake_real_ok = FakeGuardMT5(
        login=700001,
        server="Live-Srv",
        trade_mode=FakeGuardMT5.ACCOUNT_TRADE_MODE_REAL,
        balance=5000.0,
    )
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake_real_ok)
    runner = AutonomousRunner(broker_type="mt5", allow_live=True)
    assert runner.allow_live is True
    runner.close()

    db_live = TradeDatabase(":memory:")
    broker_live = MT5Broker(db=db_live, allow_live=True)
    bound = json.loads(db_live.get_state("mt5_bound_account") or "{}")
    assert bound == {
        "login": 700001,
        "server": "Live-Srv",
        "trade_mode": FakeGuardMT5.ACCOUNT_TRADE_MODE_REAL,
    }
    broker_live.disconnect()


def test_dual_demo_unconditionally_blocks_live(monkeypatch):
    # Even with ALLOW_LIVE_TRADING=1, Dual-Demo MUST refuse allow_live=True everywhere
    monkeypatch.setenv("ALLOW_LIVE_TRADING", "1")

    with pytest.raises((ValueError, RuntimeError)):
        AutonomousRunner(broker_type="mt5", dual_demo=True, allow_live=True)

    profiles = [
        AccountProfile(name="p1", label="P1", db_path=":memory:"),
        AccountProfile(name="p2", label="P2", db_path=":memory:"),
    ]
    with pytest.raises((ValueError, RuntimeError)):
        AutonomousRunner(broker_type="mt5", dual_demo=False, account_profiles=profiles, allow_live=True)

    with pytest.raises((ValueError, RuntimeError)):
        scheduler.main(["--broker", "mt5", "--dual-demo", "--allow-live", "--once-tick"])

    monkeypatch.setenv("DUAL_DEMO_MODE", "1")
    with pytest.raises((ValueError, RuntimeError)):
        AutonomousRunner(broker_type="mt5", allow_live=True)

    fake_demo = FakeGuardMT5(login=1001, server="Demo-A", trade_mode=FakeGuardMT5.ACCOUNT_TRADE_MODE_DEMO)
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake_demo)
    with pytest.raises(RuntimeError):
        MT5Broker(db=TradeDatabase(":memory:"), allow_live=True)


def test_dual_demo_env_does_not_fallback_to_single_mt5_credentials(monkeypatch):
    monkeypatch.setenv("DUAL_DEMO_MODE", "1")
    monkeypatch.setenv("MT5_LOGIN", "777777")
    monkeypatch.setenv("MT5_PASSWORD", "single_secret")
    monkeypatch.setenv("MT5_SERVER", "SingleAccountSrv")

    fake_demo = FakeGuardMT5(
        login=1001,
        server="Demo-A",
        trade_mode=FakeGuardMT5.ACCOUNT_TRADE_MODE_DEMO,
    )
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake_demo)

    broker = MT5Broker(
        db=TradeDatabase(":memory:"),
        bridge_host="mt5-wine-1pct",
        bridge_port=18812,
        allow_live=False,
    )
    assert broker.login is None
    assert broker.password is None
    assert broker.server is None
    assert fake_demo.init_calls == [{}]
    broker.disconnect()


def test_reconnect_with_explicit_credentials_after_account_switch(monkeypatch):
    # Case 1: explicit creds configured, but initialize() fails to switch back -> RuntimeError
    fake_stuck = FakeGuardMT5(login=123456, server="Demo-1", trade_mode=FakeGuardMT5.ACCOUNT_TRADE_MODE_DEMO)
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake_stuck)
    broker_stuck = MT5Broker(
        db=TradeDatabase(":memory:"),
        login=123456,
        password="pw",
        server="Demo-1",
        allow_live=False,
    )
    fake_stuck.login = 999999
    with pytest.raises(RuntimeError):
        broker_stuck.get_account_info()
    assert fake_stuck.shutdown_calls >= 1

    # Case 2: explicit creds configured, and initialize(login=..., password=..., server=...) restores bound account
    holder: Dict[str, FakeGuardMT5] = {}

    def _restore_on_init(kwargs: Dict[str, Any]) -> bool:
        if kwargs.get("login") == 123456 and kwargs.get("server") == "Demo-1":
            holder["fake"].login = 123456
            holder["fake"].server = "Demo-1"
            holder["fake"].trade_mode = FakeGuardMT5.ACCOUNT_TRADE_MODE_DEMO
        return True

    fake_rec = FakeGuardMT5(
        login=123456,
        server="Demo-1",
        trade_mode=FakeGuardMT5.ACCOUNT_TRADE_MODE_DEMO,
        on_initialize=_restore_on_init,
    )
    holder["fake"] = fake_rec
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake_rec)
    broker_rec = MT5Broker(
        db=TradeDatabase(":memory:"),
        login=123456,
        password="pw",
        server="Demo-1",
        allow_live=False,
    )
    fake_rec.login = 999999
    acc_info = broker_rec.get_account_info()
    assert acc_info["login"] == 123456
    assert acc_info["server"] == "Demo-1"
    broker_rec.disconnect()
