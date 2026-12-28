"""
TDD suite for Stage 1 (SQLite reporting + atomic live_state.json) and
Stage 2 (Telegram commands, bridge degradation alerts, daily summary, Dead Man's Switch).
"""

import json
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
import requests

import scheduler
from broker import PaperBroker
from scheduler import AccountProfile, AutonomousRunner
from storage import TradeDatabase
from telegram_bot import TelegramController


# ---------------------------------------------------------------------------
# 1. SQLite WAL, busy_timeout, safe migration & full trade history fields
# ---------------------------------------------------------------------------

def test_sqlite_wal_busy_timeout_and_safe_legacy_migration(tmp_path):
    db_path = tmp_path / "legacy_v3.db"

    # Build a legacy v3 DB without new columns (account_profile, broker_symbol, commission, swap, slippage_pips)
    # and without equity_snapshots / scan_runs tables.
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
            1, 10150.0, 10000.0, 10000.0, 150.0, '2026-12-25', 0, 0, NULL, '2026-12-25T10:00:00.000000+00:00'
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

        CREATE TABLE positions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            order_id INTEGER REFERENCES orders(id),
            ticker TEXT NOT NULL,
            symbol TEXT NOT NULL,
            direction TEXT NOT NULL CHECK (direction IN ('LONG', 'SHORT')),
            status TEXT NOT NULL CHECK (status IN ('OPEN', 'CLOSED', 'CLOSED_PENDING_HISTORY')),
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

        INSERT INTO positions (
            id, order_id, ticker, symbol, direction, status,
            entry_price, initial_sl, current_sl, take_profit,
            lot_size, risk_amount, risk_pips, spread_pips, breakeven_moved,
            opened_at_utc, closed_at_utc, exit_price, exit_reason, pnl_pips, pnl_r, pnl_usd, meta_json
        ) VALUES (
            7, NULL, 'EURUSD=X', 'EUR/USD', 'LONG', 'CLOSED',
            1.1000, 1.0950, 1.0950, 1.1150,
            0.20, 100.0, 50.0, 1.2, 0,
            '2026-12-25T08:00:00.000000+00:00', '2026-12-25T11:00:00.000000+00:00',
            1.1075, 'TP', 75.0, 1.5, 150.0, '{"broker_symbol": "EURUSDm", "slippage_pips": -0.3}'
        );
        PRAGMA user_version = 3;
        """
    )
    conn.commit()
    conn.close()

    db = TradeDatabase(db_path, initial_balance=10000.0, account_profile="demo_1pct")
    try:
        # WAL and busy_timeout=5000 checks
        jm = db._conn.execute("PRAGMA journal_mode;").fetchone()[0]
        bt = db._conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        assert str(jm).lower() == "wal"
        assert int(bt) == 5000

        # Legacy row preserved without data loss
        legacy = db.get_position(7)
        assert legacy is not None
        assert legacy["status"] == "CLOSED"
        assert legacy["pnl_usd"] == pytest.approx(150.0)
        assert legacy["broker_symbol"] == "EURUSDm"
        assert legacy["close_reason"] == "TP"

        # New columns exist on positions table
        col_names = {
            str(r["name"]) for r in db._conn.execute("PRAGMA table_info(positions)").fetchall()
        }
        for required_col in ("account_profile", "broker_symbol", "commission", "swap", "slippage_pips"):
            assert required_col in col_names

        # New position & close records all required trade history fields
        t_open = datetime(2026, 12, 26, 6, 0, 0, tzinfo=timezone.utc)
        t_close = datetime(2026, 12, 26, 9, 30, 0, tzinfo=timezone.utc)
        pid = db.create_position(
            order_id=None,
            ticker="XAUUSD",
            symbol="XAU/USD",
            direction="SHORT",
            entry_price=2650.0,
            initial_sl=2660.0,
            take_profit=2620.0,
            lot_size=0.10,
            risk_amount=100.0,
            risk_pips=100.0,
            spread_pips=2.1,
            opened_at_utc=t_open,
            broker_symbol="XAUUSD.m",
            slippage_pips=-0.4,
            meta={"broker_symbol": "XAUUSD.m", "slippage_pips": -0.4},
        )
        ok = db.close_position(
            pos_id=pid,
            exit_price=2630.0,
            exit_reason="TP",
            pnl_pips=200.0,
            pnl_r=1.94,
            pnl_usd=194.0,
            commission=-4.5,
            swap=-1.5,
            closed_at_utc=t_close,
        )
        assert ok is True
        closed = db.get_position(pid)
        assert closed is not None
        assert closed["account_profile"] == "demo_1pct"
        assert closed["ticker"] == "XAUUSD"
        assert closed["broker_symbol"] == "XAUUSD.m"
        assert closed["direction"] == "SHORT"
        assert closed["lot_size"] == pytest.approx(0.10)
        assert closed["entry_price"] == pytest.approx(2650.0)
        assert closed["exit_price"] == pytest.approx(2630.0)
        assert closed["initial_sl"] == pytest.approx(2660.0)
        assert closed["take_profit"] == pytest.approx(2620.0)
        assert closed["pnl_usd"] == pytest.approx(194.0)
        assert closed["pnl_r"] == pytest.approx(1.94)
        assert closed["commission"] == pytest.approx(-4.5)
        assert closed["swap"] == pytest.approx(-1.5)
        assert closed["spread_pips"] == pytest.approx(2.1)
        assert closed["slippage_pips"] == pytest.approx(-0.4)
        assert closed["exit_reason"] == "TP"
        assert closed["close_reason"] == "TP"
    finally:
        db.close()

    # Re-opening migrated DB must remain idempotent
    db2 = TradeDatabase(db_path, initial_balance=10000.0, account_profile="demo_1pct")
    try:
        assert len(db2.get_closed_positions(limit=10)) == 2
    finally:
        db2.close()


# ---------------------------------------------------------------------------
# 2. equity_snapshots and scan_runs CRUD + scheduler recording
# ---------------------------------------------------------------------------

def test_equity_snapshots_and_scan_runs_crud(tmp_path):
    db = TradeDatabase(tmp_path / "metrics.db", initial_balance=10000.0)
    try:
        t0 = datetime(2026, 12, 26, 6, 0, 0, tzinfo=timezone.utc)
        t1 = t0 + timedelta(minutes=15)
        t2 = t1 + timedelta(minutes=15)

        s1 = db.record_equity_snapshot(
            balance=10000.0,
            equity=10120.0,
            floating_pnl=120.0,
            margin_free=9500.0,
            open_positions_count=1,
            timestamp_utc=t0,
        )
        s2 = db.record_equity_snapshot(
            balance=10000.0,
            equity=9800.0,
            floating_pnl=-200.0,
            margin_free=9100.0,
            open_positions_count=2,
            timestamp_utc=t1,
        )
        s3 = db.record_equity_snapshot(
            balance=10200.0,
            equity=10200.0,
            floating_pnl=0.0,
            margin_free=10200.0,
            open_positions_count=0,
            timestamp_utc=t2,
        )
        assert s1 < s2 < s3

        snaps = db.get_equity_snapshots(limit=10)
        assert len(snaps) == 3
        assert snaps[0]["equity"] == pytest.approx(10120.0)
        assert snaps[1]["floating_pnl"] == pytest.approx(-200.0)
        assert snaps[2]["open_positions_count"] == 0

        latest = db.get_latest_equity_snapshot()
        assert latest is not None
        assert latest["id"] == s3

        # scan_runs CRUD: ok, error, skipped
        r_ok = db.record_scan_run(
            source="modal",
            status="ok",
            duration_sec=11.4,
            symbols_loaded=55,
            candidates_total=6,
            candidates_passed=2,
            orders_opened=1,
            details={"gpu": "L4", "slot": "2026-12-26 06"},
            timestamp_utc=t0,
        )
        r_err = db.record_scan_run(
            source="modal",
            status="error",
            duration_sec=145.0,
            symbols_loaded=55,
            candidates_total=0,
            candidates_passed=0,
            orders_opened=0,
            error_message="Modal ReadTimeout (>145s)",
            timestamp_utc=t1,
        )
        r_skip = db.record_scan_run(
            source="local",
            status="skipped",
            duration_sec=0.02,
            error_message="WEEKEND_BLOCKED",
            timestamp_utc=t2,
        )
        assert r_ok < r_err < r_skip

        runs = db.get_scan_runs(limit=10)
        assert len(runs) == 3
        assert runs[0]["status"] == "skipped"
        assert runs[1]["status"] == "error"
        assert runs[1]["error_message"] == "Modal ReadTimeout (>145s)"
        assert runs[2]["status"] == "ok"
        assert runs[2]["symbols_loaded"] == 55
        assert runs[2]["details"]["gpu"] == "L4"

        latest_run = db.get_latest_scan_run()
        assert latest_run is not None
        assert latest_run["id"] == r_skip
    finally:
        db.close()


def test_scheduler_records_scan_runs_and_equity_snapshots_periodic_and_on_trade(tmp_path, monkeypatch):
    hb_path = tmp_path / "reports" / ".heartbeat"
    ls_path = tmp_path / "reports" / ".live_state.json"
    monkeypatch.setenv("TRADER_HEARTBEAT_PATH", str(hb_path))
    monkeypatch.setenv("TRADER_LIVE_STATE_PATH", str(ls_path))
    monkeypatch.setenv("EQUITY_SNAPSHOT_INTERVAL_MIN", "15")

    db = TradeDatabase(tmp_path / "demo_1pct.db", initial_balance=10000.0, account_profile="demo_1pct")
    broker = PaperBroker(db=db, quote_provider=lambda syms: {s: {"bid": 1.1000, "ask": 1.1001} for s in syms})

    class _StubTM:
        def __init__(self, events_queue):
            self.broker = broker
            self._queue = events_queue

        def tick(self):
            return self._queue.pop(0) if self._queue else []

        def process_ai_signals(self, signals):
            return [{"type": "ORDER_FILLED", "symbol": "EUR/USD", "ticker": "EURUSD=X", "data": {}}]

    events_queue: List[List[Dict[str, Any]]] = [
        [],
        [],
        [{"type": "POSITION_CLOSED", "symbol": "EUR/USD", "ticker": "EURUSD=X", "data": {"pnl_usd": 120.0, "pnl_r": 1.2}}],
    ]
    runner = AutonomousRunner(
        broker_type="paper",
        dual_demo=False,
        modal_endpoint_url="https://modal.example.test/scan",
        db_path=str(tmp_path / "demo_1pct.db"),
    )
    runner._account_runtimes = [
        {
            "name": "demo_1pct",
            "label": "DEMO 1%",
            "risk_pct": 1.0,
            "profile": AccountProfile(name="demo_1pct", label="DEMO 1%", server="Paper-Demo"),
            "db": db,
            "broker": broker,
            "risk_manager": None,
            "trade_manager": _StubTM(events_queue),
            "status": "available",
            "available": True,
            "last_error": None,
            "last_tick_utc": None,
        }
    ]
    runner._refresh_primary_refs()
    runner._telegram = SimpleNamespace(
        send_event_alert=lambda *a, **kw: True,
        send_error_alert=lambda *a, **kw: True,
        send_message=lambda *a, **kw: True,
        stop_polling=lambda: None,
    )

    try:
        # Tick 1: first snapshot recorded immediately
        runner.run_tick()
        assert len(db.get_equity_snapshots()) == 1

        # Tick 2 (<15m later, no trade events): no duplicate snapshot
        runner.run_tick()
        assert len(db.get_equity_snapshots()) == 1

        # Tick 3 (POSITION_CLOSED event): forced immediate snapshot!
        runner.run_tick()
        assert len(db.get_equity_snapshots()) == 2

        # Manual/scheduled scan_runs logging: success
        monkeypatch.setattr(
            runner,
            "fetch_ai_signals",
            lambda force_scan=False: {
                "signals": [{"symbol": "EUR/USD", "action": "LONG"}, {"symbol": "GBP/USD", "action": "HOLD"}],
                "scanned_pairs_count": 55,
                "actionable_signals_count": 1,
                "waiting_signals_count": 0,
                "elapsed_seconds": 8.5,
                "gpu": "L4",
            },
        )
        runner.run_scan(force_scan=True)
        runs = db.get_scan_runs(limit=5)
        assert len(runs) == 1
        assert runs[0]["source"] == "modal"
        assert runs[0]["status"] == "ok"
        assert runs[0]["symbols_loaded"] == 55
        assert runs[0]["candidates_total"] == 2
        assert runs[0]["candidates_passed"] == 1
        assert runs[0]["orders_opened"] == 1
        # ORDER_FILLED during scan also forces an equity snapshot
        assert len(db.get_equity_snapshots()) == 3

        # Scan failure logged with status='error' and re-raised
        def _boom(force_scan=False):
            raise RuntimeError("Modal HTTP 503")

        monkeypatch.setattr(runner, "fetch_ai_signals", _boom)
        with pytest.raises(RuntimeError, match="Modal HTTP 503"):
            runner.run_scan(force_scan=True)

        runs2 = db.get_scan_runs(limit=5)
        assert len(runs2) == 2
        assert runs2[0]["status"] == "error"
        assert "Modal HTTP 503" in (runs2[0]["error_message"] or "")
    finally:
        runner.close()


# ---------------------------------------------------------------------------
# 3. Atomic reports/.live_state.json contract & RPyC safety on degraded bridge
# ---------------------------------------------------------------------------

def test_live_state_json_contract_atomicity_and_no_rpyc_spam_when_degraded(tmp_path, monkeypatch):
    hb_path = tmp_path / "reports" / ".heartbeat"
    ls_path = tmp_path / "reports" / ".live_state.json"
    monkeypatch.setenv("TRADER_HEARTBEAT_PATH", str(hb_path))
    monkeypatch.setenv("TRADER_LIVE_STATE_PATH", str(ls_path))

    db1 = TradeDatabase(tmp_path / "demo_1pct.db", initial_balance=10000.0, account_profile="demo_1pct")
    db2 = TradeDatabase(tmp_path / "demo_2pct.db", initial_balance=10000.0, account_profile="demo_2pct")

    t_open = datetime(2026, 12, 26, 8, 0, 0, tzinfo=timezone.utc)
    pos1_id = db1.create_position(
        order_id=None,
        ticker="EURUSD=X",
        symbol="EUR/USD",
        direction="LONG",
        entry_price=1.1000,
        initial_sl=1.0950,
        take_profit=1.1150,
        lot_size=0.20,
        risk_amount=100.0,
        risk_pips=50.0,
        spread_pips=1.0,
        opened_at_utc=t_open,
        broker_symbol="EURUSDm",
        meta={"mt5_ticket": 55001, "broker_symbol": "EURUSDm"},
    )

    class _HealthyBroker:
        def __init__(self):
            self._connected = True
            self.rpyc_calls = 0

        def get_cached_account_info(self):
            return {
                "balance": 10000.0,
                "equity": 10080.0,
                "floating_pnl": 80.0,
                "margin_free": 9600.0,
                "server": "ICMarkets-Demo01",
            }

        def get_cached_live_positions(self):
            return {
                55001: {
                    "ticket": 55001,
                    "current_price": 1.1040,
                    "floating_pnl_usd": 80.0,
                    "swap": -0.5,
                    "commission": -1.4,
                    "broker_symbol": "EURUSDm",
                }
            }

        def get_account_info(self):
            self.rpyc_calls += 1
            return self.get_cached_account_info()

        def get_open_positions(self):
            self.rpyc_calls += 1
            return db1.get_open_positions()

    class _DeadBroker:
        def __init__(self):
            self._connected = False
            self.rpyc_calls = 0

        def get_account_info(self):
            self.rpyc_calls += 1
            raise RuntimeError("RPyC must NOT be called when bridge is degraded!")

        def get_open_positions(self):
            self.rpyc_calls += 1
            raise RuntimeError("RPyC must NOT be called when bridge is degraded!")

    b1 = _HealthyBroker()
    b2 = _DeadBroker()

    class _FakeTM:
        def __init__(self, should_fail: bool = False):
            self._should_fail = should_fail

        def tick(self):
            if self._should_fail:
                raise RuntimeError("RPyC EOFError")
            return []

    runner = AutonomousRunner(
        broker_type="mt5",
        dual_demo=True,
        modal_endpoint_url="https://modal.example.test/scan",
        tick_interval_sec=10,
    )
    runner._account_runtimes = [
        {
            "name": "demo_1pct",
            "label": "DEMO 1%",
            "risk_pct": 1.0,
            "profile": AccountProfile(name="demo_1pct", label="DEMO 1%", server="ICMarkets-Demo01"),
            "db": db1,
            "broker": b1,
            "risk_manager": None,
            "trade_manager": _FakeTM(should_fail=False),
            "status": "available",
            "available": True,
            "last_error": None,
            "last_tick_utc": None,
        },
        {
            "name": "demo_2pct",
            "label": "DEMO 2%",
            "risk_pct": 2.0,
            "profile": AccountProfile(name="demo_2pct", label="DEMO 2%", server="ICMarkets-Demo02"),
            "db": db2,
            "broker": b2,
            "risk_manager": None,
            "trade_manager": _FakeTM(should_fail=True),
            "status": "available",
            "available": True,
            "last_error": None,
            "last_tick_utc": None,
        },
    ]
    runner._refresh_primary_refs()
    runner._telegram = SimpleNamespace(
        send_event_alert=lambda *a, **kw: True,
        send_error_alert=lambda *a, **kw: True,
        send_message=lambda *a, **kw: True,
        stop_polling=lambda: None,
    )

    try:
        runner.run_tick()

        assert ls_path.exists()
        # No stray temp files left behind (atomic replace)
        stray_tmps = list(ls_path.parent.glob(".live_state.json.tmp.*"))
        assert stray_tmps == []

        # Degraded broker must NOT have been called over RPyC!
        assert b2.rpyc_calls == 0
        # Healthy broker used cache without redundant RPyC calls!
        assert b1.rpyc_calls == 0

        data = json.loads(ls_path.read_text(encoding="utf-8"))
        assert "updated_at_utc" in data
        assert data["broker_type"] == "mt5"
        assert data["api_target"] == "modal"
        assert "last_scan" in data
        assert set(data["accounts"].keys()) == {"demo_1pct", "demo_2pct"}

        a1 = data["accounts"]["demo_1pct"]
        assert a1["label"] == "DEMO 1%"
        assert a1["server"] == "ICMarkets-Demo01"
        assert a1["status"] == "ok"
        assert a1["mt5_connected"] is True
        assert a1["balance"] == pytest.approx(10000.0)
        assert a1["equity"] == pytest.approx(10080.0)
        assert a1["floating_pnl"] == pytest.approx(80.0)
        assert a1["margin_free"] == pytest.approx(9600.0)
        assert len(a1["open_positions"]) == 1

        p = a1["open_positions"][0]
        assert p["position_id"] == pos1_id
        assert p["ticket"] == 55001
        assert p["symbol"] == "EUR/USD"
        assert p["broker_symbol"] == "EURUSDm"
        assert p["direction"] == "LONG"
        assert p["volume"] == pytest.approx(0.20)
        assert p["entry_price"] == pytest.approx(1.1000)
        assert p["current_price"] == pytest.approx(1.1040)
        assert p["sl"] == pytest.approx(1.0950)
        assert p["tp"] == pytest.approx(1.1150)
        assert p["floating_pnl_usd"] == pytest.approx(80.0)
        assert p["floating_pnl_r"] == pytest.approx(0.8)
        assert p["swap"] == pytest.approx(-0.5)
        assert p["commission"] == pytest.approx(-1.4)
        assert p["opened_at_utc"] is not None

        a2 = data["accounts"]["demo_2pct"]
        assert a2["status"] in ("degraded", "error")
        assert a2["mt5_connected"] is False
        assert a2["last_error"] is not None
        assert a2["open_positions"] == []
    finally:
        runner.close()

    # Check .gitignore includes reports/.live_state.json
    gitignore_text = Path(".gitignore").read_text(encoding="utf-8")
    assert "reports/.live_state.json" in gitignore_text


# ---------------------------------------------------------------------------
# 4. Bridge degradation alerts with debounce (anti-spam)
# ---------------------------------------------------------------------------

def test_bridge_status_transition_alerts_debounce(tmp_path, monkeypatch):
    hb_path = tmp_path / "reports" / ".heartbeat"
    ls_path = tmp_path / "reports" / ".live_state.json"
    monkeypatch.setenv("TRADER_HEARTBEAT_PATH", str(hb_path))
    monkeypatch.setenv("TRADER_LIVE_STATE_PATH", str(ls_path))

    db1 = TradeDatabase(tmp_path / "d1.db", initial_balance=10000.0, account_profile="demo_1pct")
    db2 = TradeDatabase(tmp_path / "d2.db", initial_balance=10000.0, account_profile="demo_2pct")

    sent_messages: List[str] = []

    class _ToggleBroker:
        def __init__(self, connected: bool = True):
            self._connected = connected

    class _NoOpTM:
        def tick(self):
            return []

    b1 = _ToggleBroker(connected=True)
    b2 = _ToggleBroker(connected=True)

    runner = AutonomousRunner(broker_type="mt5", dual_demo=True, tick_interval_sec=10)
    runner._account_runtimes = [
        {
            "name": "demo_1pct",
            "label": "DEMO 1%",
            "risk_pct": 1.0,
            "profile": AccountProfile(name="demo_1pct", label="DEMO 1%"),
            "db": db1,
            "broker": b1,
            "risk_manager": None,
            "trade_manager": _NoOpTM(),
            "status": "available",
            "available": True,
            "last_error": None,
            "last_tick_utc": None,
        },
        {
            "name": "demo_2pct",
            "label": "DEMO 2%",
            "risk_pct": 2.0,
            "profile": AccountProfile(name="demo_2pct", label="DEMO 2%"),
            "db": db2,
            "broker": b2,
            "risk_manager": None,
            "trade_manager": _NoOpTM(),
            "status": "available",
            "available": True,
            "last_error": None,
            "last_tick_utc": None,
        },
    ]
    runner._refresh_primary_refs()
    runner._telegram = SimpleNamespace(
        send_event_alert=lambda *a, **kw: True,
        send_error_alert=lambda *a, **kw: True,
        send_message=lambda msg, **kw: (sent_messages.append(msg) or True),
        stop_polling=lambda: None,
    )

    try:
        # Tick 1: both healthy -> 0 alerts
        runner.run_tick()
        assert len(sent_messages) == 0

        # Tick 2: bridge 1 drops -> exactly 1 degradation alert
        b1._connected = False
        runner.run_tick()
        assert len(sent_messages) == 1
        assert "DEMO 1%" in sent_messages[0]
        assert "degraded" in sent_messages[0].lower() or "отвал" in sent_messages[0].lower() or "недоступ" in sent_messages[0].lower()

        # Tick 3 & 4: bridge 1 stays down -> 0 spam alerts!
        runner.run_tick()
        runner.run_tick()
        assert len(sent_messages) == 1

        # Tick 5: bridge 1 recovers -> exactly 1 recovery alert
        b1._connected = True
        runner.run_tick()
        assert len(sent_messages) == 2
        assert "DEMO 1%" in sent_messages[1]
        assert "ok" in sent_messages[1].lower() or "восстанов" in sent_messages[1].lower()

        # Tick 6: bridge 1 stays healthy -> 0 further alerts
        runner.run_tick()
        assert len(sent_messages) == 2

        # Outage incident was persisted in db1 events_log for daily summary
        degraded_events = db1.get_events(event_type="BRIDGE_DEGRADED")
        assert len(degraded_events) == 1
    finally:
        runner.close()


# ---------------------------------------------------------------------------
# 5. Daily Summary Report (once per UTC day, persisted across restarts)
# ---------------------------------------------------------------------------

def test_daily_report_sent_once_per_utc_day_and_survives_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("DAILY_REPORT_UTC_HOUR", "21")

    db1_path = tmp_path / "demo_1pct.db"
    db2_path = tmp_path / "demo_2pct.db"
    db1 = TradeDatabase(db1_path, initial_balance=10000.0, account_profile="demo_1pct")
    db2 = TradeDatabase(db2_path, initial_balance=10000.0, account_profile="demo_2pct")

    day_open = datetime(2026, 12, 26, 8, 0, 0, tzinfo=timezone.utc)
    day_close = datetime(2026, 12, 26, 14, 0, 0, tzinfo=timezone.utc)

    # Closed trade today on demo_1pct (+$150 / +1.5R) + 1 overnight open position + 1 bridge outage
    p1 = db1.create_position(
        order_id=None, ticker="EURUSD=X", symbol="EUR/USD", direction="LONG",
        entry_price=1.1000, initial_sl=1.0950, take_profit=1.1150,
        lot_size=0.20, risk_amount=100.0, risk_pips=50.0, opened_at_utc=day_open,
    )
    db1.close_position(p1, exit_price=1.1075, exit_reason="TP", pnl_pips=75.0, pnl_r=1.5, pnl_usd=150.0, closed_at_utc=day_close)
    db1.create_position(
        order_id=None, ticker="USDJPY=X", symbol="USD/JPY", direction="SHORT",
        entry_price=155.0, initial_sl=156.0, take_profit=152.0,
        lot_size=0.10, risk_amount=100.0, risk_pips=100.0, opened_at_utc=day_close,
    )
    db1.log_event("BRIDGE_DEGRADED", "Bridge dropped", timestamp_utc=day_close)

    # Closed trade today on demo_2pct (+$300 / +1.5R)
    p2 = db2.create_position(
        order_id=None, ticker="EURUSD=X", symbol="EUR/USD", direction="LONG",
        entry_price=1.1000, initial_sl=1.0950, take_profit=1.1150,
        lot_size=0.40, risk_amount=200.0, risk_pips=50.0, opened_at_utc=day_open,
    )
    db2.close_position(p2, exit_price=1.1075, exit_reason="TP", pnl_pips=75.0, pnl_r=1.5, pnl_usd=300.0, closed_at_utc=day_close)

    def _make_runner(d1, d2, sent_buf):
        r = AutonomousRunner(broker_type="paper", dual_demo=True)
        r._account_runtimes = [
            {
                "name": "demo_1pct", "label": "DEMO 1%", "risk_pct": 1.0,
                "profile": AccountProfile(name="demo_1pct", label="DEMO 1%"),
                "db": d1, "broker": PaperBroker(db=d1), "risk_manager": None, "trade_manager": None,
                "status": "available", "available": True, "last_error": None, "last_tick_utc": None,
            },
            {
                "name": "demo_2pct", "label": "DEMO 2%", "risk_pct": 2.0,
                "profile": AccountProfile(name="demo_2pct", label="DEMO 2%"),
                "db": d2, "broker": PaperBroker(db=d2), "risk_manager": None, "trade_manager": None,
                "status": "available", "available": True, "last_error": None, "last_tick_utc": None,
            },
        ]
        r._refresh_primary_refs()
        r._telegram = SimpleNamespace(
            send_message=lambda msg, **kw: (sent_buf.append(msg) or True),
            stop_polling=lambda: None,
        )
        return r

    sent: List[str] = []
    r1 = _make_runner(db1, db2, sent)
    try:
        # Before 21:00 UTC -> must NOT send
        t_before = datetime(2026, 12, 26, 20, 59, 0, tzinfo=timezone.utc)
        assert r1.maybe_send_daily_report(now_utc=t_before) is False
        assert len(sent) == 0

        # At 21:05 UTC -> sends once with both accounts, PnL, overnight positions, outage count
        t_after = datetime(2026, 12, 26, 21, 5, 0, tzinfo=timezone.utc)
        assert r1.maybe_send_daily_report(now_utc=t_after) is True
        assert len(sent) == 1
        msg = sent[0]
        assert "DEMO 1%" in msg and "DEMO 2%" in msg
        assert "+150.00" in msg and "+300.00" in msg
        assert "+1.50R" in msg
        assert "USD/JPY" in msg
        assert "1" in msg  # bridge incident count

        # Same day again -> must NOT duplicate
        assert r1.maybe_send_daily_report(now_utc=t_after + timedelta(minutes=10)) is False
        assert len(sent) == 1
    finally:
        r1.close()

    # Simulate container restart (fresh runner & re-opened DBs) on the same UTC day -> NO duplicate!
    db1_re = TradeDatabase(db1_path, initial_balance=10000.0, account_profile="demo_1pct")
    db2_re = TradeDatabase(db2_path, initial_balance=10000.0, account_profile="demo_2pct")
    r2 = _make_runner(db1_re, db2_re, sent)
    try:
        assert r2.maybe_send_daily_report(now_utc=datetime(2026, 12, 26, 22, 0, 0, tzinfo=timezone.utc)) is False
        assert len(sent) == 1

        # Next UTC day at 21:01 -> sends again!
        assert r2.maybe_send_daily_report(now_utc=datetime(2026, 12, 27, 21, 1, 0, tzinfo=timezone.utc)) is True
        assert len(sent) == 2
    finally:
        r2.close()


# ---------------------------------------------------------------------------
# 6. Telegram commands: /status, /positions, /history, /stats, /help, /start,
#    DASHBOARD_URL WebApp button, and enriched trade alerts
# ---------------------------------------------------------------------------

def test_telegram_commands_formatting_empty_and_populated_and_dashboard_button(tmp_path, monkeypatch):
    monkeypatch.setenv("DASHBOARD_URL", "https://miniapp.kronos.test/dashboard")

    db1 = TradeDatabase(tmp_path / "tg_1pct.db", initial_balance=10000.0, account_profile="demo_1pct")
    db2 = TradeDatabase(tmp_path / "tg_2pct.db", initial_balance=10000.0, account_profile="demo_2pct")

    b1 = PaperBroker(db=db1, quote_provider=lambda syms: {"EURUSD=X": {"bid": 1.1050, "ask": 1.1052}})
    b2 = PaperBroker(db=db2, quote_provider=lambda syms: {"EURUSD=X": {"bid": 1.1050, "ask": 1.1052}})

    class _MiniTM:
        def __init__(self, broker):
            self.broker = broker

        def get_status(self):
            info = self.broker.get_account_info()
            info["open_positions_count"] = len(self.broker.get_open_positions())
            info["pending_orders_count"] = len(self.broker.get_pending_orders())
            return info

    now_iso = datetime.now(timezone.utc).isoformat()
    accounts = [
        {
            "name": "demo_1pct",
            "label": "DEMO 1%",
            "risk_pct": 1.0,
            "db": db1,
            "broker": b1,
            "trade_manager": _MiniTM(b1),
            "status": "available",
            "tick_status": "ok",
            "last_tick_utc": now_iso,
        },
        {
            "name": "demo_2pct",
            "label": "DEMO 2%",
            "risk_pct": 2.0,
            "db": db2,
            "broker": b2,
            "trade_manager": _MiniTM(b2),
            "status": "degraded",
            "tick_status": "degraded",
            "last_tick_utc": now_iso,
            "last_error": "RPyC down",
        },
    ]

    tg = TelegramController(
        bot_token="12345:TEST_TOKEN",
        chat_id="999888",
        accounts=accounts,
        get_next_scan_fn=lambda: datetime(2026, 12, 27, 0, 0, 15, tzinfo=timezone.utc),
    )

    try:
        # Auth check: unauthorized chat gets invite-only refusal without leaking trading data
        unauth_reply = tg.handle_command("/status", chat_id="111111", enforce_auth=True)
        assert unauth_reply is not None
        assert "приглашен" in unauth_reply.lower()
        assert "DEMO 1%" not in unauth_reply and "Баланс" not in unauth_reply

        # Empty state checks
        pos_empty = tg.handle_command("/positions", chat_id="999888")
        assert pos_empty is not None and "нет" in pos_empty.lower()

        hist_empty = tg.handle_command("/history", chat_id="999888")
        assert hist_empty is not None and ("нет" in hist_empty.lower() or "пуст" in hist_empty.lower())

        stats_empty = tg.handle_command("/stats", chat_id="999888")
        assert stats_empty is not None and "DEMO 1%" in stats_empty and "DEMO 2%" in stats_empty

        # /help lists /history and core commands
        help_txt = tg.handle_command("/help", chat_id="999888")
        assert help_txt is not None
        for cmd in ("/status", "/positions", "/history", "/stats", "/help"):
            assert cmd in help_txt

        # WebApp inline keyboard attached to /status and /start when DASHBOARD_URL is set
        markup_status = tg.get_command_reply_markup("/status")
        markup_start = tg.get_command_reply_markup("/start")
        markup_stats = tg.get_command_reply_markup("/stats")
        assert markup_status is not None
        assert markup_start is not None
        assert markup_stats is None
        btn = markup_status["inline_keyboard"][0][0]
        assert "Открыть дашборд" in btn["text"]
        assert btn["web_app"]["url"] == "https://miniapp.kronos.test/dashboard"

        # Populate DBs: scan_run, equity snapshots, open position, and closed trades
        t0 = datetime(2026, 12, 26, 6, 0, 0, tzinfo=timezone.utc)
        db1.record_scan_run(source="modal", status="ok", duration_sec=9.2, symbols_loaded=55, candidates_total=6, candidates_passed=2, orders_opened=1, timestamp_utc=t0)
        db1.record_equity_snapshot(balance=10000.0, equity=10200.0, floating_pnl=200.0, margin_free=9500.0, open_positions_count=1, timestamp_utc=t0)
        db1.record_equity_snapshot(balance=10000.0, equity=9894.0, floating_pnl=-106.0, margin_free=9300.0, open_positions_count=1, timestamp_utc=t0 + timedelta(minutes=15))

        # Open position on demo_1pct (entry 1.1000, SL 1.0950 -> risk=50p/$100; bid=1.1050 -> +$100 / +1.0R)
        db1.create_position(
            order_id=None, ticker="EURUSD=X", symbol="EUR/USD", direction="LONG",
            entry_price=1.1000, initial_sl=1.0950, take_profit=1.1150,
            lot_size=0.20, risk_amount=100.0, risk_pips=50.0, spread_pips=1.2,
            opened_at_utc=t0, broker_symbol="EURUSDm",
        )

        # Closed trades on demo_1pct (1 win, 1 loss) and demo_2pct (1 win)
        c1 = db1.create_position(
            order_id=None, ticker="GBPUSD=X", symbol="GBP/USD", direction="LONG",
            entry_price=1.2500, initial_sl=1.2450, take_profit=1.2650,
            lot_size=0.20, risk_amount=100.0, risk_pips=50.0, spread_pips=1.5,
            slippage_pips=-0.2, opened_at_utc=t0 - timedelta(hours=5),
        )
        db1.close_position(c1, exit_price=1.2600, exit_reason="TP", pnl_pips=100.0, pnl_r=2.0, pnl_usd=200.0, commission=-2.0, swap=-0.5, closed_at_utc=t0 - timedelta(hours=2))

        c2 = db1.create_position(
            order_id=None, ticker="USDJPY=X", symbol="USD/JPY", direction="SHORT",
            entry_price=155.00, initial_sl=155.50, take_profit=153.50,
            lot_size=0.15, risk_amount=100.0, risk_pips=50.0, spread_pips=1.1,
            slippage_pips=-0.4, opened_at_utc=t0 - timedelta(hours=4),
        )
        db1.close_position(c2, exit_price=155.50, exit_reason="SL", pnl_pips=-50.0, pnl_r=-1.0, pnl_usd=-100.0, commission=-1.5, swap=0.0, closed_at_utc=t0 - timedelta(hours=1))

        c3 = db2.create_position(
            order_id=None, ticker="GBPUSD=X", symbol="GBP/USD", direction="LONG",
            entry_price=1.2500, initial_sl=1.2450, take_profit=1.2650,
            lot_size=0.40, risk_amount=200.0, risk_pips=50.0, spread_pips=1.5,
            slippage_pips=-0.3, opened_at_utc=t0 - timedelta(hours=5),
        )
        db2.close_position(c3, exit_price=1.2600, exit_reason="TP", pnl_pips=100.0, pnl_r=2.0, pnl_usd=400.0, commission=-4.0, swap=-1.0, closed_at_utc=t0 - timedelta(hours=2))

        # /status shows both bridges (ok / degraded), balance, equity, floating PnL, last scan status
        status_txt = tg.handle_command("/status", chat_id="999888")
        assert status_txt is not None
        assert "DEMO 1%" in status_txt and "DEMO 2%" in status_txt
        assert "ok" in status_txt.lower() and "degraded" in status_txt.lower()
        assert "modal" in status_txt.lower() or "скан" in status_txt.lower()

        # /positions shows entry -> current price, SL/TP, floating PnL in $ and R
        pos_txt = tg.handle_command("/positions", chat_id="999888")
        assert pos_txt is not None
        assert "EUR/USD" in pos_txt
        assert "1.10000" in pos_txt and "1.10500" in pos_txt
        assert "+100.00" in pos_txt and "+1.00R" in pos_txt

        # /history 2 limits output to 2 trades, shows $, R, reason, and summary total
        hist_txt = tg.handle_command("/history 2", chat_id="999888")
        assert hist_txt is not None
        assert "USD/JPY" in hist_txt
        assert "GBP/USD" in hist_txt
        assert "SL" in hist_txt and "TP" in hist_txt
        assert "Итого" in hist_txt

        # /stats compares DEMO 1% vs DEMO 2%, includes WR, PF, Total R, USD, Max DD, spread/slippage
        stats_txt = tg.handle_command("/stats", chat_id="999888")
        assert stats_txt is not None
        assert "DEMO 1%" in stats_txt and "DEMO 2%" in stats_txt
        assert "50.0%" in stats_txt  # demo_1pct winrate
        assert "100.0%" in stats_txt  # demo_2pct winrate
        assert "2.00" in stats_txt  # demo_1pct PF
        assert "спред" in stats_txt.lower() or "spread" in stats_txt.lower()
        assert "проскальз" in stats_txt.lower() or "slippage" in stats_txt.lower()

        # Trade close alert includes account label, symbol, $, R, commission/swap, close reason
        captured_payloads: List[Dict[str, Any]] = []

        class _FakeResp:
            ok = True
            status_code = 200
            text = '{"ok": true}'

        def _fake_post(url, json=None, timeout=None):
            captured_payloads.append(json)
            return _FakeResp()

        monkeypatch.setattr(tg._send_session, "post", _fake_post)
        tg.send_event_alert(
            {
                "type": "POSITION_CLOSED",
                "symbol": "EUR/USD",
                "direction": "LONG",
                "data": {
                    "exit_price": 1.1100,
                    "pnl_usd": 195.5,
                    "pnl_r": 1.96,
                    "commission": -3.5,
                    "swap": -1.0,
                    "exit_reason": "TP",
                },
            },
            account_label="DEMO 1%",
        )
        assert len(captured_payloads) == 1
        sent_text = captured_payloads[0]["text"]
        assert "[DEMO 1%]" in sent_text
        assert "EUR/USD" in sent_text
        assert "+195.50" in sent_text
        assert "+1.96R" in sent_text
        assert "-3.50" in sent_text
        assert "-1.00" in sent_text
        assert "TP" in sent_text
    finally:
        db1.close()
        db2.close()


# ---------------------------------------------------------------------------
# 7. External Dead Man's Switch (HEALTHCHECKS_PING_URL)
# ---------------------------------------------------------------------------

def test_healthchecks_dead_mans_switch_ping_behavior(tmp_path, monkeypatch):
    hb_path = tmp_path / "reports" / ".heartbeat"
    hb_path.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TRADER_HEARTBEAT_PATH", str(hb_path))
    monkeypatch.setenv("HEALTHCHECKS_PING_URL", "https://hc-ping.com/test-uuid-1234")

    ping_calls: List[Dict[str, Any]] = []

    class _FakeResp:
        ok = True
        status_code = 200

    def _fake_get(url, timeout=None):
        ping_calls.append({"url": url, "timeout": timeout})
        return _FakeResp()

    runner = AutonomousRunner(broker_type="paper", dual_demo=False)
    runner.heartbeat_path = str(hb_path)
    monkeypatch.setattr(requests, "get", _fake_get)

    try:
        # 1. Heartbeat missing (unhealthy) -> NO ping
        assert runner.maybe_ping_healthchecks(now_monotonic=1000.0, blocking=True) is False
        assert len(ping_calls) == 0

        # 2. Write healthy heartbeat -> ping fires with timeout=5.0
        now = datetime.now(timezone.utc)
        hb_payload = {
            "updated_at_utc": now.isoformat(),
            "pid": 1234,
            "broker_type": "mt5",
            "accounts": {
                "demo_1pct": {
                    "label": "DEMO 1%",
                    "last_tick_utc": now.isoformat(),
                    "status": "ok",
                    "mt5_connected": True,
                    "last_error": None,
                }
            },
        }
        hb_path.write_text(json.dumps(hb_payload), encoding="utf-8")

        assert runner.maybe_ping_healthchecks(now_monotonic=1000.0, now_utc=now, blocking=True) is True
        assert len(ping_calls) == 1
        assert ping_calls[0]["url"] == "https://hc-ping.com/test-uuid-1234"
        assert ping_calls[0]["timeout"] == pytest.approx(5.0)

        # 3. Within 300s cooldown -> NO duplicate ping
        assert runner.maybe_ping_healthchecks(now_monotonic=1200.0, now_utc=now, blocking=True) is False
        assert len(ping_calls) == 1

        # 4. After 300s, even if network times out -> logs WARNING, returns False, does NOT raise!
        def _timeout_get(url, timeout=None):
            raise requests.Timeout("connect timed out")

        monkeypatch.setattr(requests, "get", _timeout_get)
        assert runner.maybe_ping_healthchecks(now_monotonic=1305.0, now_utc=now, blocking=True) is False

        # 5. Disabled when HEALTHCHECKS_PING_URL is empty
        runner.healthchecks_ping_url = None
        assert runner.maybe_ping_healthchecks(now_monotonic=2000.0, now_utc=now, blocking=True) is False
    finally:
        runner.close()


def test_mt5_broker_persists_commission_swap_and_caches_account_metrics(tmp_path, monkeypatch):
    import mt5_broker
    from mt5_broker import MT5Broker

    class _FakeMT5Deals:
        ACCOUNT_TRADE_MODE_DEMO = 0
        ACCOUNT_TRADE_MODE_CONTEST = 1
        ACCOUNT_TRADE_MODE_REAL = 2
        SYMBOL_TRADE_MODE_DISABLED = 0
        SYMBOL_TRADE_MODE_FULL = 4
        POSITION_TYPE_BUY = 0
        POSITION_TYPE_SELL = 1
        DEAL_REASON_SL = 4
        DEAL_REASON_TP = 5
        DEAL_REASON_SO = 6

        def __init__(self):
            self.positions = []
            self.deals = [
                SimpleNamespace(
                    ticket=1001, order=501, position_id=9001, entry=0,
                    price=1.1000, volume=0.20, profit=0.0, commission=-1.4, swap=0.0, reason=0,
                ),
                SimpleNamespace(
                    ticket=1002, order=502, position_id=9001, entry=1,
                    price=1.1100, volume=0.20, profit=200.0, commission=-1.4, swap=-0.85, reason=5,
                ),
            ]

        def initialize(self, **kw):
            return True

        def shutdown(self):
            return True

        def last_error(self):
            return (0, "OK")

        def terminal_info(self):
            return SimpleNamespace(connected=True, trade_allowed=True)

        def account_info(self):
            return SimpleNamespace(
                login=123456, server="Demo-Srv", company="Demo", currency="USD",
                balance=10196.35, equity=10250.0, margin_free=9700.0, leverage=100,
                trade_mode=self.ACCOUNT_TRADE_MODE_DEMO,
            )

        def symbols_get(self):
            return []

        def positions_get(self, **kw):
            return tuple(self.positions)

        def orders_get(self, **kw):
            return ()

        def history_deals_get(self, *args, **kwargs):
            return tuple(self.deals)

    fake_mt5 = _FakeMT5Deals()
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kw: fake_mt5)
    monkeypatch.setattr(mt5_broker, "is_mt5_bridge_mode", lambda **kw: False)

    db = TradeDatabase(tmp_path / "mt5_comm.db", initial_balance=10000.0, account_profile="demo_1pct")
    t0 = datetime(2026, 12, 26, 6, 0, 0, tzinfo=timezone.utc)
    pid = db.create_position(
        order_id=None, ticker="EURUSD=X", symbol="EUR/USD", direction="LONG",
        entry_price=1.1000, initial_sl=1.0950, take_profit=1.1100,
        lot_size=0.20, risk_amount=100.0, risk_pips=50.0, spread_pips=1.1,
        opened_at_utc=t0, broker_symbol="EURUSDm", slippage_pips=-0.25,
        meta={"mt5_ticket": 9001, "mt5_position_identifier": 9001, "broker_symbol": "EURUSDm", "slippage_pips": -0.25},
    )

    broker = MT5Broker(db=db, login=123456, server="Demo-Srv", magic_number=20261209)
    try:
        # reconcile_state ran on connect() and finalized the closed position with commission & swap
        pos = db.get_position(pid)
        assert pos is not None
        assert pos["status"] == "CLOSED"
        assert pos["account_profile"] == "demo_1pct"
        assert pos["broker_symbol"] == "EURUSDm"
        assert pos["commission"] == pytest.approx(-2.8)
        assert pos["swap"] == pytest.approx(-0.85)
        assert pos["slippage_pips"] == pytest.approx(-0.25)
        assert pos["pnl_usd"] == pytest.approx(196.35)
        assert pos["exit_reason"] == "TP"

        # get_account_info populates margin_free, floating_pnl and in-memory cache
        info = broker.get_account_info()
        assert info["margin_free"] == pytest.approx(9700.0)
        assert info["floating_pnl"] == pytest.approx(53.65)
        cached = broker.get_cached_account_info()
        assert cached is not None
        assert cached["margin_free"] == pytest.approx(9700.0)
        assert cached["floating_pnl"] == pytest.approx(53.65)
    finally:
        db.close()


def test_single_demo_telegram_history_clamping_and_send_message_reply_markup(tmp_path, monkeypatch):
    db = TradeDatabase(tmp_path / "single.db", initial_balance=10000.0, account_profile="primary")
    t0 = datetime(2026, 12, 26, 0, 0, 0, tzinfo=timezone.utc)
    for i in range(35):
        pid = db.create_position(
            order_id=None, ticker="EURUSD=X", symbol="EUR/USD", direction="LONG",
            entry_price=1.1000, initial_sl=1.0950, take_profit=1.1150,
            lot_size=0.10, risk_amount=100.0, risk_pips=50.0,
            opened_at_utc=t0 + timedelta(minutes=i),
        )
        db.close_position(
            pid, exit_price=1.1050, exit_reason="TP", pnl_pips=50.0, pnl_r=1.0, pnl_usd=100.0,
            closed_at_utc=t0 + timedelta(minutes=i + 1),
        )

    tg = TelegramController(
        bot_token="12345:TOK",
        chat_id="777",
        db=db,
        dashboard_url="https://dash.example.com",
    )
    try:
        # Default /history shows 10 trades
        h_def = tg.handle_command("/history", chat_id="777")
        assert h_def is not None and "последние 10" in h_def and "Итого (10):" in h_def

        # /history 99 is clamped to max 30 trades
        h_max = tg.handle_command("/history 99", chat_id="777")
        assert h_max is not None and "последние 30" in h_max and "Итого (30):" in h_max

        # Single-Demo /status and /stats render cleanly
        s_txt = tg.handle_command("/status", chat_id="777")
        assert s_txt is not None and "Баланс" in s_txt
        st_txt = tg.handle_command("/stats", chat_id="777")
        assert st_txt is not None and "35" in st_txt

        # send_message forwards reply_markup in JSON payload
        sent_payloads: List[Dict[str, Any]] = []

        class _OkResp:
            ok = True
            status_code = 200
            text = '{"ok": true}'

        monkeypatch.setattr(tg._send_session, "post", lambda url, json=None, timeout=None: (sent_payloads.append(json) or _OkResp()))
        markup = tg.get_command_reply_markup("/start")
        assert tg.send_message("Welcome", reply_markup=markup) is True
        assert len(sent_payloads) == 1
        assert sent_payloads[0]["reply_markup"]["inline_keyboard"][0][0]["web_app"]["url"] == "https://dash.example.com"
    finally:
        db.close()


def test_healthchecks_non_blocking_async_ping(tmp_path, monkeypatch):
    hb_path = tmp_path / "reports" / ".heartbeat"
    hb_path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    hb_path.write_text(
        json.dumps(
            {
                "updated_at_utc": now.isoformat(),
                "pid": 1,
                "broker_type": "mt5",
                "accounts": {
                    "demo_1pct": {
                        "label": "DEMO 1%",
                        "last_tick_utc": now.isoformat(),
                        "status": "ok",
                        "mt5_connected": True,
                        "last_error": None,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("TRADER_HEARTBEAT_PATH", str(hb_path))
    monkeypatch.setenv("HEALTHCHECKS_PING_URL", "https://hc-ping.com/async-uuid")

    done_ev = threading.Event()

    def _fake_async_get(url, timeout=None):
        done_ev.set()
        return SimpleNamespace(ok=True, status_code=200)

    monkeypatch.setattr(requests, "get", _fake_async_get)
    runner = AutonomousRunner(broker_type="paper", dual_demo=False)
    runner.heartbeat_path = str(hb_path)
    try:
        assert runner.maybe_ping_healthchecks(now_monotonic=500.0, now_utc=now, blocking=False) is True
        assert done_ev.wait(timeout=2.0) is True
    finally:
        runner.close()


# ---------------------------------------------------------------------------
# 10. Telegram setMyCommands menu registration on startup
# ---------------------------------------------------------------------------

def test_telegram_register_commands_payload_and_logging(tmp_path, monkeypatch, caplog):
    import logging
    import re
    from telegram_bot import BOT_COMMANDS
    from user_store import DEFAULT_BOT_COMMANDS

    expected_names = [
        "status",
        "positions",
        "history",
        "stats",
        "health",
        "pause",
        "resume",
        "close_all",
        "help",
    ]
    assert [c["command"] for c in BOT_COMMANDS] == expected_names
    assert TelegramController.BOT_COMMANDS == BOT_COMMANDS

    for item in BOT_COMMANDS:
        cmd = item["command"]
        desc = item["description"]
        assert not cmd.startswith("/")
        assert re.fullmatch(r"[a-z0-9_]{1,32}", cmd)
        assert isinstance(desc, str) and 1 <= len(desc.strip()) <= 256

    tg = TelegramController(
        bot_token="12345:SECRET_TOK",
        chat_id="777",
        users_db_path=tmp_path / "users.db",
    )
    calls: List[Dict[str, Any]] = []

    class _OkResp:
        ok = True
        status_code = 200
        text = '{"ok": true, "result": true}'

        def json(self):
            return {"ok": True, "result": True}

    def _fake_post(url, json=None, timeout=None):
        calls.append({"url": url, "json": json, "timeout": timeout})
        return _OkResp()

    monkeypatch.setattr(tg._send_session, "post", _fake_post)

    with caplog.at_level(logging.INFO, logger="TelegramController"):
        ok = tg.register_commands()

    assert ok is True
    # 1st call: minimal global default scope (start, help); 2nd call: BotCommandScopeChat for super_admin 777
    assert len(calls) == 2
    assert calls[0]["url"].endswith("/setMyCommands")
    assert calls[0]["json"]["commands"] == list(DEFAULT_BOT_COMMANDS)
    assert calls[1]["url"].endswith("/setMyCommands")
    assert calls[1]["json"]["scope"] == {"type": "chat", "chat_id": 777}
    assert "promote" in [c["command"] for c in calls[1]["json"]["commands"]]
    assert f"Telegram bot commands registered ({len(DEFAULT_BOT_COMMANDS)} default commands)" in caplog.text

    # No-op when bot_token is absent
    tg_disabled = TelegramController(bot_token="", chat_id="", users_db_path=tmp_path / "disabled_users.db")
    monkeypatch.setattr(
        tg_disabled._send_session,
        "post",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("HTTP should not be called without token")),
    )
    assert tg_disabled.register_commands() is False


def test_telegram_set_my_commands_network_error_does_not_interrupt_polling(tmp_path, monkeypatch, caplog):
    import logging

    tg = TelegramController(
        bot_token="99999:SUPER_SECRET_TOKEN",
        chat_id="777",
        poll_timeout=1,
        poll_interval=0.05,
        users_db_path=tmp_path / "poll_users.db",
    )
    set_cmd_called = threading.Event()
    get_updates_called = threading.Event()

    def _failing_post(url, json=None, timeout=None):
        if url.endswith("/setMyCommands"):
            set_cmd_called.set()
            raise requests.ConnectionError(f"Connection refused to {url}")
        return SimpleNamespace(ok=True, status_code=200, text='{"ok": true}', json=lambda: {"ok": True})

    def _fake_get(url, params=None, timeout=None):
        if url.endswith("/getUpdates"):
            # Skip startup flush (offset=-1) and observe live polling call
            if params and params.get("offset") != -1:
                get_updates_called.set()
                tg._stop_event.set()
        return SimpleNamespace(ok=True, status_code=200, text='{"ok": true, "result": []}', json=lambda: {"ok": True, "result": []})

    monkeypatch.setattr(tg._send_session, "post", _failing_post)
    monkeypatch.setattr(
        requests,
        "Session",
        lambda: SimpleNamespace(get=_fake_get, close=lambda: None),
    )

    try:
        with caplog.at_level(logging.WARNING, logger="TelegramController"):
            started = tg.start_polling()
            assert started is True
            assert set_cmd_called.wait(timeout=3.0) is True
            assert get_updates_called.wait(timeout=3.0) is True
    finally:
        tg.stop_polling(join_timeout=3.0)

    assert "setMyCommands" in caplog.text
    assert "SUPER_SECRET_TOKEN" not in caplog.text


# ---------------------------------------------------------------------------
# 8. Adaptive Live Telemetry (OPEN vs IDLE vs WEEKEND), Atomicity & RPyC Safety
# ---------------------------------------------------------------------------

def test_adaptive_live_telemetry_interval_open_idle_and_weekend(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVE_TELEMETRY_OPEN_SEC", "4.0")
    monkeypatch.setenv("LIVE_TELEMETRY_IDLE_SEC", "20.0")

    db1 = TradeDatabase(tmp_path / "tel_1pct.db", initial_balance=10000.0, account_profile="demo_1pct")
    db2 = TradeDatabase(tmp_path / "tel_2pct.db", initial_balance=10000.0, account_profile="demo_2pct")

    runner = AutonomousRunner(broker_type="paper", dual_demo=True, tick_interval_sec=60)
    runner._account_runtimes = [
        {
            "name": "demo_1pct",
            "label": "DEMO 1%",
            "risk_pct": 1.0,
            "profile": AccountProfile(name="demo_1pct", label="DEMO 1%"),
            "db": db1,
            "broker": None,
            "risk_manager": None,
            "trade_manager": None,
            "status": "available",
            "available": True,
            "last_error": None,
            "last_tick_utc": None,
        },
        {
            "name": "demo_2pct",
            "label": "DEMO 2%",
            "risk_pct": 2.0,
            "profile": AccountProfile(name="demo_2pct", label="DEMO 2%"),
            "db": db2,
            "broker": None,
            "risk_manager": None,
            "trade_manager": None,
            "status": "available",
            "available": True,
            "last_error": None,
            "last_tick_utc": None,
        },
    ]

    weekday_open = datetime(2026, 12, 23, 10, 0, 0, tzinfo=timezone.utc)  # Wednesday
    weekend_sat = datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc)   # Saturday

    try:
        # 1. Idle weekday (no open positions, no pending orders) -> 20s
        assert runner.get_live_telemetry_interval_sec(now_utc=weekday_open) == pytest.approx(20.0)

        # 2. Pending LIMIT order on any profile -> 4s
        oid = db2.create_order(
            ticker="EURUSD=X",
            symbol="EUR/USD",
            direction="LONG",
            order_type="LIMIT",
            status="PENDING",
            entry_price=1.0800,
            stop_loss=1.0750,
            take_profit=1.0950,
            lot_size=0.20,
            risk_amount=200.0,
            risk_pips=50.0,
            spread_pips=0.8,
            created_at_utc=weekday_open,
        )
        assert runner.get_live_telemetry_interval_sec(now_utc=weekday_open) == pytest.approx(4.0)

        # Cancel pending order -> back to idle 20s
        db2.update_order_status(oid, "CANCELLED", cancel_reason="TEST")
        assert runner.get_live_telemetry_interval_sec(now_utc=weekday_open) == pytest.approx(20.0)

        # 3. Open position on demo_1pct -> 4s
        db1.create_position(
            order_id=None,
            ticker="XAUUSD",
            symbol="XAU/USD",
            direction="LONG",
            entry_price=2650.0,
            initial_sl=2640.0,
            take_profit=2680.0,
            lot_size=0.10,
            risk_amount=100.0,
            risk_pips=100.0,
            spread_pips=2.0,
            opened_at_utc=weekday_open,
        )
        assert runner.get_live_telemetry_interval_sec(now_utc=weekday_open) == pytest.approx(4.0)

        # 4. WEEKEND -> disabled (None), even when overnight position exists
        assert runner.get_live_telemetry_interval_sec(now_utc=weekend_sat) is None
    finally:
        runner.close()


def test_fast_live_telemetry_atomic_write_rpyc_resilience_and_lock_safety(tmp_path, monkeypatch):
    import logging
    from mt5_broker import MT5Broker

    ls_path = tmp_path / "reports" / ".live_state.json"
    monkeypatch.setenv("TRADER_LIVE_STATE_PATH", str(ls_path))

    db = TradeDatabase(tmp_path / "fast_tel.db", initial_balance=10000.0, account_profile="demo_1pct")
    t0 = datetime(2026, 12, 23, 8, 0, 0, tzinfo=timezone.utc)
    db.create_position(
        order_id=None,
        ticker="EURUSD=X",
        symbol="EUR/USD",
        direction="LONG",
        entry_price=1.1000,
        initial_sl=1.0950,
        take_profit=1.1150,
        lot_size=0.20,
        risk_amount=100.0,
        risk_pips=50.0,
        spread_pips=1.0,
        opened_at_utc=t0,
        broker_symbol="EURUSDm",
        meta={"mt5_ticket": 77001, "broker_symbol": "EURUSDm"},
    )

    # Construct a lightweight MT5Broker instance without live MT5 terminal (bypassing connect)
    broker = MT5Broker.__new__(MT5Broker)
    broker._ipc_lock = threading.RLock()
    broker._connected = True
    broker._bound_account = (12345, "Demo-Server", 0)
    broker.magic_number = 20261201
    broker.server = "Demo-Server"
    broker.db = db
    broker._cached_account_info = {
        "balance": 10000.0,
        "equity": 10000.0,
        "floating_pnl": 0.0,
        "margin_free": 9800.0,
        "server": "Demo-Server",
    }
    broker._cached_live_positions = {}

    # Fail if fast telemetry ever attempts to write to SQLite
    monkeypatch.setattr(
        db,
        "update_account_state",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Fast telemetry MUST NOT write to SQLite")),
    )

    state = {"fail": False, "equity": 10065.5, "price": 1.1033, "profit": 65.5}

    class _FakeMT5:
        def account_info(self):
            if state["fail"]:
                raise EOFError("RPyC stream closed transiently")
            return SimpleNamespace(
                login=12345,
                server="Demo-Server",
                balance=10000.0,
                equity=state["equity"],
                margin_free=9750.0,
                currency="USD",
            )

        def positions_get(self):
            if state["fail"]:
                raise EOFError("RPyC stream closed transiently")
            return (
                SimpleNamespace(
                    ticket=77001,
                    identifier=77001,
                    magic=20261201,
                    symbol="EURUSDm",
                    price_current=state["price"],
                    profit=state["profit"],
                    swap=-0.5,
                    commission=-1.0,
                ),
            )

    broker._mt5 = _FakeMT5()
    tg_alerts: List[Any] = []

    runner = AutonomousRunner(broker_type="mt5", dual_demo=False, tick_interval_sec=60)
    runner._account_runtimes = [
        {
            "name": "demo_1pct",
            "label": "DEMO 1%",
            "risk_pct": 1.0,
            "profile": AccountProfile(name="demo_1pct", label="DEMO 1%", server="Demo-Server"),
            "db": db,
            "broker": broker,
            "risk_manager": None,
            "trade_manager": SimpleNamespace(),
            "status": "available",
            "available": True,
            "tick_status": "ok",
            "last_error": None,
            "last_tick_utc": t0.isoformat(),
        }
    ]
    runner._refresh_primary_refs()
    runner._telegram = SimpleNamespace(
        send_error_alert=lambda *a, **kw: tg_alerts.append((a, kw)),
        send_message=lambda *a, **kw: tg_alerts.append((a, kw)),
        stop_polling=lambda: None,
    )

    try:
        # 1. Successful fast refresh -> updates cache & writes atomic .live_state.json without SQLite writes
        t1 = t0 + timedelta(seconds=4)
        assert runner.refresh_live_telemetry(now_utc=t1) is True
        assert ls_path.is_file()
        assert list(ls_path.parent.glob(".live_state.json.tmp.*")) == []

        data = json.loads(ls_path.read_text(encoding="utf-8"))
        assert data["updated_at_utc"] == t1.isoformat()
        acc = data["accounts"]["demo_1pct"]
        assert acc["equity"] == pytest.approx(10065.5)
        assert acc["floating_pnl"] == pytest.approx(65.5)
        assert len(acc["open_positions"]) == 1
        assert acc["open_positions"][0]["current_price"] == pytest.approx(1.1033)
        assert acc["open_positions"][0]["floating_pnl_usd"] == pytest.approx(65.0)  # profit 65.5 + swap -0.5

        # 2. Transient RPyC error -> logged softly, no crash, no Telegram spam, cached state preserved
        state["fail"] = True
        t2 = t1 + timedelta(seconds=4)
        assert runner.refresh_live_telemetry(now_utc=t2) is True
        assert broker._connected is True
        assert runner._account_runtimes[0]["tick_status"] == "ok"
        assert runner._account_runtimes[0]["last_error"] is None
        assert tg_alerts == []
        data2 = json.loads(ls_path.read_text(encoding="utf-8"))
        assert data2["accounts"]["demo_1pct"]["equity"] == pytest.approx(10065.5)

        # 3. Race protection: skipped completely while AI-Scan lock is held
        state["fail"] = False
        state["equity"] = 10200.0
        with runner._scan_lock:
            assert runner.refresh_live_telemetry(now_utc=t2 + timedelta(seconds=4)) is False
        # Cache was NOT touched during AI-Scan
        assert broker.get_cached_account_info()["equity"] == pytest.approx(10065.5)

        # 4. Race protection: skipped for account when its tick_lock is busy
        acc_lock = runner._get_account_tick_lock(runner._account_runtimes[0])
        with acc_lock:
            assert runner.refresh_live_telemetry(now_utc=t2 + timedelta(seconds=8)) is True
        assert broker.get_cached_account_info()["equity"] == pytest.approx(10065.5)
    finally:
        runner.close()
