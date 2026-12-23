import sqlite3
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

import mt5_broker
from mt5_broker import MT5Broker
from risk_manager import RiskManager
from storage import TradeDatabase


class FakeMT5DelayedHistory:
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

    def __init__(self):
        self.balance = 10000.0
        self.positions = [
            SimpleNamespace(
                ticket=8101,
                identifier=9101,
                magic=20261209,
                symbol="EURUSD",
                type=self.POSITION_TYPE_BUY,
                volume=0.20,
                price_open=1.1000,
                sl=1.0950,
                tp=1.1150,
            )
        ]
        self.deals = []
        self.history_calls = []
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
            login=654321,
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

    def orders_get(self, **kwargs):
        return ()

    def positions_get(self, **kwargs):
        return tuple(self.positions)

    def history_deals_get(self, *args, **kwargs):
        self.history_calls.append((args, kwargs))
        pos_id = kwargs.get("position")
        if pos_id is not None:
            return tuple(d for d in self.deals if int(getattr(d, "position_id", 0)) == int(pos_id))
        return tuple(self.deals)


def test_delayed_history_does_not_create_fake_loss(tmp_path, monkeypatch):
    fake_mt5 = FakeMT5DelayedHistory()
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kw: fake_mt5)
    monkeypatch.setattr(mt5_broker, "is_mt5_bridge_mode", lambda **kw: False)

    db = TradeDatabase(tmp_path / "t08_delayed.db", initial_balance=10000.0)
    t0 = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)
    pos_id = db.create_position(
        order_id=None,
        ticker="EURUSD=X",
        symbol="EUR/USD",
        direction="LONG",
        entry_price=1.1000,
        initial_sl=1.0950,
        current_sl=1.0950,
        take_profit=1.1150,
        lot_size=0.20,
        risk_amount=100.0,
        risk_pips=50.0,
        spread_pips=1.0,
        opened_at_utc=t0,
        meta={
            "mt5_ticket": 8101,
            "mt5_position_identifier": 9101,
            "broker_symbol": "EURUSD",
        },
    )

    broker = MT5Broker(db=db, login=654321, server="Demo-Server", magic_number=20261209)
    # While position is still live, reconcile_state must NOT pull history
    assert fake_mt5.history_calls == []

    # 1. Position disappears from MT5 server, history is still empty (terminal lag)
    fake_mt5.positions = []
    t1 = t0 + timedelta(minutes=15)
    events1 = broker.reconcile_state(now_utc=t1)

    pos1 = db.get_position(pos_id)
    acc1 = db.get_account_state()
    assert pos1 is not None
    assert pos1["status"] == "CLOSED_PENDING_HISTORY"
    assert pos1["exit_price"] is None
    assert pos1["pnl_r"] is None
    assert pos1["pnl_usd"] is None
    assert acc1["daily_pnl"] == pytest.approx(0.0, abs=1e-6)
    assert acc1["consecutive_losses"] == 0
    assert db.get_open_positions() == []
    assert db.get_performance_stats()["total_trades"] == 0
    assert all(e.get("type") != "POSITION_CLOSED" for e in events1)

    # RiskManager must NOT treat CLOSED_PENDING_HISTORY as open exposure
    rm = RiskManager(max_open_positions=1, max_per_currency=1)
    approval = rm.evaluate_trade_approval(
        ticker="EURUSD=X",
        entry_price=1.1000,
        sl_pips=50.0,
        account_state=acc1,
        open_positions=[pos1],
        pending_orders=[],
    )
    assert approval["approved"] is True

    # 2. On next reconcile_state(), the real TP closing deal (+3.0R / +$300) appears in history
    fake_mt5.balance = 10300.0
    fake_mt5.deals = [
        SimpleNamespace(
            ticket=99001,
            order=8101,
            position_id=9101,
            entry=0,  # DEAL_ENTRY_IN
            price=1.1000,
            volume=0.20,
            profit=0.0,
            commission=0.0,
            swap=0.0,
            reason=0,
        ),
        SimpleNamespace(
            ticket=99002,
            order=8102,
            position_id=9101,
            entry=1,  # DEAL_ENTRY_OUT
            price=1.1150,
            volume=0.20,
            profit=300.0,
            commission=0.0,
            swap=0.0,
            reason=fake_mt5.DEAL_REASON_TP,
        ),
    ]
    t2 = t1 + timedelta(minutes=1)
    events2 = broker.reconcile_state(now_utc=t2)

    pos2 = db.get_position(pos_id)
    acc2 = db.get_account_state()
    assert pos2 is not None
    assert pos2["status"] == "CLOSED"
    assert pos2["exit_reason"] == "TP"
    assert pos2["exit_price"] == pytest.approx(1.1150, abs=1e-6)
    assert pos2["pnl_usd"] == pytest.approx(300.0, abs=1e-2)
    assert pos2["pnl_r"] == pytest.approx(3.0, abs=1e-4)
    assert acc2["daily_pnl"] == pytest.approx(300.0, abs=1e-2)
    assert acc2["consecutive_losses"] == 0
    assert any(e.get("type") == "POSITION_CLOSED" for e in events2)
    assert db.get_pending_history_positions() == []


def test_existing_db_migration_allows_pending_history(tmp_path):
    db_path = tmp_path / "legacy_v2.db"

    # Create a real legacy SQLite database with the OLD CHECK (status IN ('OPEN', 'CLOSED'))
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        PRAGMA foreign_keys = ON;
        CREATE TABLE account_state (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            balance REAL NOT NULL,
            initial_balance REAL NOT NULL,
            daily_start_balance REAL NOT NULL,
            daily_pnl REAL NOT NULL DEFAULT 0.0,
            daily_date_utc TEXT NOT NULL,
            consecutive_losses INTEGER NOT NULL DEFAULT 0,
            is_paused INTEGER NOT NULL DEFAULT 0,
            pause_reason TEXT,
            updated_at_utc TEXT NOT NULL
        );
        INSERT INTO account_state VALUES (
            1, 10250.0, 10000.0, 10000.0, 250.0, '2026-12-22', 0, 0, NULL, '2026-12-22T10:00:00.000000+00:00'
        );

        CREATE TABLE orders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL,
            symbol TEXT NOT NULL,
            direction TEXT NOT NULL CHECK (direction IN ('LONG', 'SHORT')),
            order_type TEXT NOT NULL CHECK (order_type IN ('MARKET', 'LIMIT')),
            status TEXT NOT NULL CHECK (status IN ('PENDING', 'FILLED', 'CANCELLED', 'EXPIRED')),
            entry_price REAL NOT NULL,
            stop_loss REAL NOT NULL,
            take_profit REAL NOT NULL,
            lot_size REAL NOT NULL,
            risk_amount REAL NOT NULL,
            risk_pips REAL NOT NULL,
            spread_pips REAL NOT NULL DEFAULT 0.0,
            created_at_utc TEXT NOT NULL,
            expires_at_utc TEXT,
            filled_at_utc TEXT,
            cancel_reason TEXT,
            meta_json TEXT
        );
        INSERT INTO orders (
            id, ticker, symbol, direction, order_type, status,
            entry_price, stop_loss, take_profit, lot_size, risk_amount, risk_pips, spread_pips,
            created_at_utc, filled_at_utc, meta_json
        ) VALUES (
            10, 'EURUSD=X', 'EUR/USD', 'LONG', 'MARKET', 'FILLED',
            1.1000, 1.0950, 1.1150, 0.20, 100.0, 50.0, 1.0,
            '2026-12-22T09:00:00.000000+00:00', '2026-12-22T09:00:00.000000+00:00', '{"mt5_order": 1001}'
        );

        CREATE TABLE positions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            order_id INTEGER REFERENCES orders(id),
            ticker TEXT NOT NULL,
            symbol TEXT NOT NULL,
            direction TEXT NOT NULL CHECK (direction IN ('LONG', 'SHORT')),
            status TEXT NOT NULL CHECK (status IN ('OPEN', 'CLOSED')),
            entry_price REAL NOT NULL,
            initial_sl REAL NOT NULL,
            current_sl REAL NOT NULL,
            take_profit REAL NOT NULL,
            lot_size REAL NOT NULL,
            risk_amount REAL NOT NULL,
            risk_pips REAL NOT NULL,
            spread_pips REAL NOT NULL DEFAULT 0.0,
            breakeven_moved INTEGER NOT NULL DEFAULT 0,
            opened_at_utc TEXT NOT NULL,
            closed_at_utc TEXT,
            exit_price REAL,
            exit_reason TEXT,
            pnl_pips REAL,
            pnl_r REAL,
            pnl_usd REAL,
            meta_json TEXT
        );
        CREATE INDEX idx_positions_status ON positions(status);
        CREATE INDEX idx_positions_ticker ON positions(ticker);
        CREATE INDEX idx_positions_closed_at ON positions(closed_at_utc);
        CREATE UNIQUE INDEX idx_positions_order_id_unique ON positions(order_id) WHERE order_id IS NOT NULL;

        INSERT INTO positions (
            id, order_id, ticker, symbol, direction, status,
            entry_price, initial_sl, current_sl, take_profit,
            lot_size, risk_amount, risk_pips, spread_pips, breakeven_moved,
            opened_at_utc, closed_at_utc, exit_price, exit_reason, pnl_pips, pnl_r, pnl_usd, meta_json
        ) VALUES
        (
            5, 10, 'EURUSD=X', 'EUR/USD', 'LONG', 'OPEN',
            1.1000, 1.0950, 1.0950, 1.1150,
            0.20, 100.0, 50.0, 1.0, 0,
            '2026-12-22T09:00:00.000000+00:00', NULL, NULL, NULL, NULL, NULL, NULL, '{"mt5_ticket": 555}'
        ),
        (
            6, NULL, 'GBPUSD=X', 'GBP/USD', 'SHORT', 'CLOSED',
            1.2700, 1.2750, 1.2750, 1.2550,
            0.20, 100.0, 50.0, 1.0, 0,
            '2026-12-21T09:00:00.000000+00:00', '2026-12-21T15:00:00.000000+00:00',
            1.2550, 'TP', 150.0, 2.5, 250.0, '{"mt5_ticket": 666}'
        );
        PRAGMA user_version = 2;
        """
    )
    conn.commit()
    conn.close()

    # Initializing TradeDatabase must migrate positions table without data loss
    db = TradeDatabase(db_path, initial_balance=10000.0)
    try:
        open_pos = db.get_position(5)
        closed_pos = db.get_position(6)
        assert open_pos is not None and open_pos["status"] == "OPEN" and open_pos["order_id"] == 10
        assert open_pos["meta"] == {"mt5_ticket": 555}
        assert closed_pos is not None and closed_pos["status"] == "CLOSED" and closed_pos["pnl_usd"] == pytest.approx(250.0)

        # Must allow transitioning position to CLOSED_PENDING_HISTORY without sqlite3.IntegrityError
        ok = db.mark_position_pending_history(5, meta={"mt5_ticket": 555, "pending_history_checks": 1})
        assert ok is True
        pending_pos = db.get_position(5)
        assert pending_pos is not None
        assert pending_pos["status"] == "CLOSED_PENDING_HISTORY"
        assert pending_pos["exit_price"] is None
        assert pending_pos["pnl_usd"] is None
        assert len(db.get_pending_history_positions()) == 1
        assert db.get_open_positions() == []
    finally:
        db.close()

    # Second initialization on already-migrated DB must be idempotent and preserve all data
    db2 = TradeDatabase(db_path, initial_balance=10000.0)
    try:
        assert db2.get_position(5)["status"] == "CLOSED_PENDING_HISTORY"
        assert db2.get_position(6)["status"] == "CLOSED"
        assert db2.get_account_state()["balance"] == pytest.approx(10250.0)
        # Ensure new position inserts get autoincrement ID > 6
        new_id = db2.create_position(
            order_id=None,
            ticker="USDJPY=X",
            symbol="USD/JPY",
            direction="LONG",
            entry_price=155.0,
            initial_sl=154.0,
            take_profit=158.0,
            lot_size=0.1,
            risk_amount=100.0,
            risk_pips=100.0,
        )
        assert new_id > 6
    finally:
        db2.close()
