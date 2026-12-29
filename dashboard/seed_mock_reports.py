"""
Autonomous realistic mock-data generator for local UI development & testing.

Writes ONLY to `dashboard/mock_reports/` (or explicit --output-dir) and NEVER touches `./reports`.
Creates:
- mt5_demo_1pct.db  (Pepperstone-Demo, 1% risk)
- mt5_demo_2pct.db  (FxPro-MT5 Demo, 2% risk)
  with exact storage.py schema (user_version=4, journal_mode=WAL)
- .heartbeat
- .live_state.json
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MOCK_DIR = Path(__file__).resolve().parent / "mock_reports"
FORBIDDEN_LIVE_REPORTS_DIR = (REPO_ROOT / "reports").resolve()

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
PRAGMA busy_timeout = 5000;
PRAGMA journal_mode = WAL;
PRAGMA synchronous = FULL;

CREATE TABLE IF NOT EXISTS account_state (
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

CREATE TABLE IF NOT EXISTS orders (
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

CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(status);
CREATE INDEX IF NOT EXISTS idx_orders_ticker ON orders(ticker);

CREATE TABLE IF NOT EXISTS positions (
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
    meta_json TEXT,
    account_profile TEXT,
    broker_symbol TEXT,
    commission REAL NOT NULL DEFAULT 0.0,
    swap REAL NOT NULL DEFAULT 0.0,
    slippage_pips REAL NOT NULL DEFAULT 0.0
);

CREATE INDEX IF NOT EXISTS idx_positions_status ON positions(status);
CREATE INDEX IF NOT EXISTS idx_positions_ticker ON positions(ticker);
CREATE INDEX IF NOT EXISTS idx_positions_closed_at ON positions(closed_at_utc);
CREATE UNIQUE INDEX IF NOT EXISTS idx_positions_order_id_unique ON positions(order_id) WHERE order_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS events_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp_utc TEXT NOT NULL,
    event_type TEXT NOT NULL,
    ticker TEXT,
    message TEXT NOT NULL,
    payload_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events_log(timestamp_utc);
CREATE INDEX IF NOT EXISTS idx_events_type ON events_log(event_type);

CREATE TABLE IF NOT EXISTS bot_state (
    key TEXT PRIMARY KEY,
    value TEXT,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS order_intents (
    intent_id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL CHECK (direction IN ('LONG', 'SHORT')),
    order_kind TEXT NOT NULL CHECK (order_kind IN ('MARKET', 'LIMIT')),
    status TEXT NOT NULL CHECK (status IN ('PREPARED', 'SUBMITTED', 'CONFIRMED', 'UNKNOWN', 'RECONCILED', 'FAILED')),
    reserved_risk REAL NOT NULL DEFAULT 0.0,
    comment TEXT,
    mt5_order_ticket INTEGER,
    mt5_position_identifier INTEGER,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    meta TEXT
);

CREATE INDEX IF NOT EXISTS idx_order_intents_status ON order_intents(status);
CREATE INDEX IF NOT EXISTS idx_order_intents_symbol ON order_intents(symbol);

CREATE TABLE IF NOT EXISTS signal_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp_utc TEXT NOT NULL,
    ticker TEXT NOT NULL,
    symbol TEXT NOT NULL,
    rank INTEGER,
    action TEXT NOT NULL,
    direction TEXT,
    confidence_score REAL,
    rrr REAL,
    decision TEXT NOT NULL CHECK (decision IN ('ACCEPTED', 'REJECTED')),
    rejection_reason TEXT,
    details_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_signal_audit_timestamp ON signal_audit(timestamp_utc);
CREATE INDEX IF NOT EXISTS idx_signal_audit_symbol ON signal_audit(symbol);
CREATE INDEX IF NOT EXISTS idx_signal_audit_decision ON signal_audit(decision);

CREATE TABLE IF NOT EXISTS equity_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp_utc TEXT NOT NULL,
    balance REAL NOT NULL,
    equity REAL NOT NULL,
    floating_pnl REAL NOT NULL DEFAULT 0.0,
    margin_free REAL,
    open_positions_count INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_equity_snapshots_timestamp ON equity_snapshots(timestamp_utc);

CREATE TABLE IF NOT EXISTS scan_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp_utc TEXT NOT NULL,
    source TEXT NOT NULL,
    status TEXT NOT NULL,
    duration_sec REAL,
    symbols_loaded INTEGER NOT NULL DEFAULT 0,
    candidates_total INTEGER NOT NULL DEFAULT 0,
    candidates_passed INTEGER NOT NULL DEFAULT 0,
    orders_opened INTEGER NOT NULL DEFAULT 0,
    error_message TEXT,
    details_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_scan_runs_timestamp ON scan_runs(timestamp_utc);
CREATE INDEX IF NOT EXISTS idx_scan_runs_status ON scan_runs(status);

PRAGMA user_version = 4;
"""

# (ticker, canonical_symbol, pepperstone_sym, fxpro_sym, base_price, pip_size, typical_sl_pips, spread_pips)
INSTRUMENTS: List[Tuple[str, str, str, str, float, float, float, float]] = [
    ("EURUSD=X", "EURUSD", "EURUSD", "EURUSD", 1.0840, 0.0001, 28.0, 0.7),
    ("GBPUSD=X", "GBPUSD", "GBPUSD", "GBPUSD", 1.2680, 0.0001, 35.0, 1.0),
    ("USDJPY=X", "USDJPY", "USDJPY", "USDJPY", 153.40, 0.01, 42.0, 0.9),
    ("XAUUSD", "XAUUSD", "XAUUSD", "GOLD", 2642.0, 0.10, 110.0, 2.2),
    ("DE40", "GER40", "GER40", "#Germany40", 19850.0, 1.0, 65.0, 1.6),
    ("USTEC", "NAS100", "NAS100", "#USNDAQ100", 21240.0, 1.0, 95.0, 1.9),
    ("US500", "US500", "US500", "#US500", 5980.0, 1.0, 26.0, 0.8),
    ("AUDUSD=X", "AUDUSD", "AUDUSD", "AUDUSD", 0.6540, 0.0001, 25.0, 0.9),
    ("USDCHF=X", "USDCHF", "USDCHF", "USDCHF", 0.8820, 0.0001, 26.0, 1.1),
]

PROFILES: List[Dict[str, Any]] = [
    {
        "name": "demo_1pct",
        "label": "DEMO 1%",
        "db_name": "mt5_demo_1pct.db",
        "server": "Pepperstone-Demo",
        "risk_pct": 1.0,
        "initial_balance": 10000.0,
        "broker_sym_idx": 2,
        "spread_mult": 0.95,
        "commission_per_lot": -7.0,
        "ticket_base": 51000000,
    },
    {
        "name": "demo_2pct",
        "label": "DEMO 2%",
        "db_name": "mt5_demo_2pct.db",
        "server": "FxPro-MT5 Demo",
        "risk_pct": 2.0,
        "initial_balance": 10000.0,
        "broker_sym_idx": 3,
        "spread_mult": 1.15,
        "commission_per_lot": -5.5,
        "ticket_base": 62000000,
    },
]


def _fmt_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _generate_shared_trade_blueprint(
    now_utc: datetime,
    rng: random.Random,
    num_trades: int = 28,
) -> List[Dict[str, Any]]:
    """Generate a shared sequence of 28 realistic signals over the past 21 days."""
    blueprint: List[Dict[str, Any]] = []
    start_dt = now_utc - timedelta(days=20, hours=18)
    total_hours = 20.4 * 24.0
    step_hours = total_hours / max(1, num_trades)

    # Outcome mix: ~57% TP/win, ~32% SL/loss, ~11% BE/TIME_EXIT/REVERSAL
    outcomes = (
        [("TP", 2.15), ("TP", 1.95), ("TP", 2.40), ("TP", 1.85), ("SL", -1.0), ("SL", -1.0), ("BREAKEVEN", 0.05), ("TIME_EXIT", 0.65), ("REVERSAL_CLOSE", 0.90), ("SL", -1.0)]
    )

    for idx in range(num_trades):
        inst = INSTRUMENTS[idx % len(INSTRUMENTS)]
        if idx >= len(INSTRUMENTS):
            inst = rng.choice(INSTRUMENTS)
        opened = start_dt + timedelta(hours=idx * step_hours + rng.uniform(0.2, 4.5))
        # Avoid Saturday/Sunday opens
        if opened.weekday() == 5:
            opened += timedelta(days=2)
        elif opened.weekday() == 6:
            opened += timedelta(days=1)
        if opened >= now_utc - timedelta(hours=4):
            opened = now_utc - timedelta(hours=rng.uniform(4.5, 14.0))

        hold_hours = rng.uniform(2.0, 15.5)
        closed = min(now_utc - timedelta(minutes=25), opened + timedelta(hours=hold_hours))
        direction = rng.choice(["LONG", "SHORT"])
        reason, base_r = outcomes[idx % len(outcomes)]
        r_mult = round(base_r + rng.uniform(-0.18, 0.22), 2)
        if reason == "SL":
            r_mult = round(rng.uniform(-1.05, -0.95), 2)
        elif reason == "BREAKEVEN":
            r_mult = round(rng.uniform(-0.02, 0.08), 2)

        price_jitter = rng.uniform(-0.012, 0.012)
        entry = round(inst[4] * (1.0 + price_jitter), 5 if inst[5] < 0.01 else 2)
        sl_pips = round(inst[6] * rng.uniform(0.85, 1.25), 1)
        tp_pips = round(sl_pips * rng.uniform(1.9, 2.8), 1)
        sign = 1.0 if direction == "LONG" else -1.0
        dec = 5 if inst[5] < 0.01 else 2
        sl_px = round(entry - sign * sl_pips * inst[5], dec)
        tp_px = round(entry + sign * tp_pips * inst[5], dec)
        exit_px = round(entry + sign * (r_mult * sl_pips) * inst[5], dec)

        blueprint.append({
            "idx": idx,
            "inst": inst,
            "direction": direction,
            "opened_at": opened,
            "closed_at": closed,
            "entry_price": entry,
            "sl": sl_px,
            "tp": tp_px,
            "exit_price": exit_px,
            "sl_pips": sl_pips,
            "pnl_pips": round(r_mult * sl_pips, 1),
            "r_mult": r_mult,
            "exit_reason": reason,
            "be_moved": 1 if (reason in ("BREAKEVEN", "TP") or r_mult >= 1.0) else 0,
            "order_type": "LIMIT" if idx % 3 == 0 else "MARKET",
        })

    blueprint.sort(key=lambda b: b["closed_at"])
    return blueprint


def _seed_single_account(
    *,
    output_dir: Path,
    profile: Dict[str, Any],
    blueprint: List[Dict[str, Any]],
    open_blueprints: List[Dict[str, Any]],
    now_utc: datetime,
    rng: random.Random,
) -> Tuple[Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]]]:
    db_path = output_dir / profile["db_name"]
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(f"{db_path}{suffix}")
        if candidate.exists():
            candidate.unlink()

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(SCHEMA_SQL)

        balance = float(profile["initial_balance"])
        risk_pct = float(profile["risk_pct"])
        broker_sym_idx = int(profile["broker_sym_idx"])
        spread_mult = float(profile["spread_mult"])
        comm_per_lot = float(profile["commission_per_lot"])
        ticket_base = int(profile["ticket_base"])

        closed_events_timeline: List[Tuple[datetime, float]] = []
        consecutive_losses = 0
        today_str = now_utc.strftime("%Y-%m-%d")
        daily_pnl = 0.0

        for item in blueprint:
            inst = item["inst"]
            ticker, canonical_sym = inst[0], inst[1]
            broker_sym = inst[broker_sym_idx]
            risk_amount = round(balance * (risk_pct / 100.0), 2)
            # Slightly different fill/slippage/spread per broker
            spread_pips = round(inst[7] * spread_mult * rng.uniform(0.85, 1.25), 2)
            slippage_pips = round(rng.uniform(-0.35, 0.45), 2)
            lot_size = round(max(0.01, risk_amount / max(10.0, item["sl_pips"] * 10.0)), 2)
            commission = round(comm_per_lot * lot_size, 2)
            swap = round(rng.uniform(-3.2, 0.8) if (item["closed_at"] - item["opened_at"]).total_seconds() > 28800 else 0.0, 2)
            broker_r = round(item["r_mult"] + rng.uniform(-0.04, 0.04), 3)
            pnl_usd = round(risk_amount * broker_r + commission + swap, 2)
            pnl_r = round(pnl_usd / risk_amount, 4) if risk_amount > 0 else 0.0

            balance = round(balance + pnl_usd, 2)
            closed_events_timeline.append((item["closed_at"], balance))

            if pnl_r < 0:
                consecutive_losses += 1
            elif pnl_r > 0:
                consecutive_losses = 0

            if item["closed_at"].strftime("%Y-%m-%d") == today_str:
                daily_pnl = round(daily_pnl + pnl_usd, 2)

            ticket = ticket_base + 100 + item["idx"]
            meta = json.dumps({
                "account_profile": profile["name"],
                "broker_symbol": broker_sym,
                "mt5_ticket": ticket,
                "mt5_position_identifier": ticket,
                "slippage_pips": slippage_pips,
                "planned_risk_usd": risk_amount,
            })

            cur = conn.execute(
                """
                INSERT INTO orders (
                    ticker, symbol, direction, order_type, status,
                    entry_price, stop_loss, take_profit, lot_size,
                    risk_amount, risk_pips, spread_pips,
                    created_at_utc, expires_at_utc, filled_at_utc, cancel_reason, meta_json
                ) VALUES (?, ?, ?, ?, 'FILLED', ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, NULL, ?)
                """,
                (
                    ticker, canonical_sym, item["direction"], item["order_type"],
                    item["entry_price"], item["sl"], item["tp"], lot_size,
                    risk_amount, item["sl_pips"], spread_pips,
                    _fmt_iso(item["opened_at"] - timedelta(minutes=12)),
                    _fmt_iso(item["opened_at"]),
                    meta,
                ),
            )
            order_id = int(cur.lastrowid)

            conn.execute(
                """
                INSERT INTO positions (
                    order_id, ticker, symbol, direction, status,
                    entry_price, initial_sl, current_sl, take_profit,
                    lot_size, risk_amount, risk_pips, spread_pips, breakeven_moved,
                    opened_at_utc, closed_at_utc, exit_price, exit_reason,
                    pnl_pips, pnl_r, pnl_usd, meta_json,
                    account_profile, broker_symbol, commission, swap, slippage_pips
                ) VALUES (?, ?, ?, ?, 'CLOSED', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order_id, ticker, canonical_sym, item["direction"],
                    item["entry_price"], item["sl"],
                    item["entry_price"] if item["be_moved"] else item["sl"],
                    item["tp"], lot_size, risk_amount, item["sl_pips"], spread_pips,
                    item["be_moved"], _fmt_iso(item["opened_at"]), _fmt_iso(item["closed_at"]),
                    item["exit_price"], item["exit_reason"], item["pnl_pips"],
                    pnl_r, pnl_usd, meta,
                    profile["name"], broker_sym, commission, swap, slippage_pips,
                ),
            )

            # Log lifecycle events for recent trades
            if item["idx"] >= len(blueprint) - 10:
                conn.execute(
                    """
                    INSERT INTO events_log (timestamp_utc, event_type, ticker, message, payload_json)
                    VALUES (?, 'ORDER_FILLED', ?, ?, ?)
                    """,
                    (
                        _fmt_iso(item["opened_at"]),
                        canonical_sym,
                        f"[{profile['label']}] Filled {canonical_sym} {item['direction']} {lot_size:.2f} lot @ {item['entry_price']}",
                        json.dumps({"symbol": canonical_sym, "direction": item["direction"], "lot_size": lot_size}),
                    ),
                )
                if item["be_moved"]:
                    conn.execute(
                        """
                        INSERT INTO events_log (timestamp_utc, event_type, ticker, message, payload_json)
                        VALUES (?, 'BREAKEVEN_MOVED', ?, ?, ?)
                        """,
                        (
                            _fmt_iso(item["opened_at"] + (item["closed_at"] - item["opened_at"]) / 2),
                            canonical_sym,
                            f"[{profile['label']}] Moved SL to BE (+1.0R) on {canonical_sym}",
                            json.dumps({"symbol": canonical_sym, "new_sl": item["entry_price"]}),
                        ),
                    )
                conn.execute(
                    """
                    INSERT INTO events_log (timestamp_utc, event_type, ticker, message, payload_json)
                    VALUES (?, 'POSITION_CLOSED', ?, ?, ?)
                    """,
                    (
                        _fmt_iso(item["closed_at"]),
                        canonical_sym,
                        f"[{profile['label']}] Closed {canonical_sym} ({item['exit_reason']}): {pnl_usd:+.2f}$ ({pnl_r:+.2f}R)",
                        json.dumps({"symbol": canonical_sym, "pnl_usd": pnl_usd, "pnl_r": pnl_r, "reason": item["exit_reason"]}),
                    ),
                )

        # Bridge outage & recovery events
        outage_at = now_utc - timedelta(days=2, hours=5, minutes=14)
        recovered_at = outage_at + timedelta(minutes=4, seconds=38)
        conn.execute(
            """
            INSERT INTO events_log (timestamp_utc, event_type, ticker, message, payload_json)
            VALUES (?, 'BRIDGE_DEGRADED', NULL, ?, ?)
            """,
            (
                _fmt_iso(outage_at),
                f"[{profile['label']}] Переход ok -> degraded: RPyC bridge timeout (>20.0s)",
                json.dumps({"status": "degraded", "mt5_connected": False, "error": "RPyC bridge timeout (>20.0s)"}),
            ),
        )
        conn.execute(
            """
            INSERT INTO events_log (timestamp_utc, event_type, ticker, message, payload_json)
            VALUES (?, 'BRIDGE_RECOVERED', NULL, ?, ?)
            """,
            (
                _fmt_iso(recovered_at),
                f"[{profile['label']}] Переход degraded -> ok",
                json.dumps({"status": "ok", "mt5_connected": True}),
            ),
        )

        # Open positions (2-3 realistic active positions)
        open_positions_live: List[Dict[str, Any]] = []
        total_floating = 0.0
        for o_idx, ob in enumerate(open_blueprints):
            inst = ob["inst"]
            ticker, canonical_sym = inst[0], inst[1]
            broker_sym = inst[broker_sym_idx]
            risk_amount = round(balance * (risk_pct / 100.0), 2)
            lot_size = round(max(0.01, risk_amount / max(10.0, ob["sl_pips"] * 10.0)), 2)
            spread_pips = round(inst[7] * spread_mult, 2)
            commission = round(comm_per_lot * lot_size, 2)
            swap = round(ob["swap_base"] * (risk_pct / 1.0), 2)
            fpnl_usd = round(risk_amount * ob["floating_r"] + commission + swap, 2)
            fpnl_r = round(fpnl_usd / risk_amount, 4) if risk_amount > 0 else 0.0
            total_floating = round(total_floating + fpnl_usd, 2)
            ticket = ticket_base + 900 + o_idx
            opened_iso = _fmt_iso(ob["opened_at"])
            meta = json.dumps({
                "account_profile": profile["name"],
                "broker_symbol": broker_sym,
                "mt5_ticket": ticket,
                "mt5_position_identifier": ticket,
            })

            cur = conn.execute(
                """
                INSERT INTO positions (
                    order_id, ticker, symbol, direction, status,
                    entry_price, initial_sl, current_sl, take_profit,
                    lot_size, risk_amount, risk_pips, spread_pips, breakeven_moved,
                    opened_at_utc, meta_json, account_profile, broker_symbol,
                    commission, swap, slippage_pips
                ) VALUES (NULL, ?, ?, ?, 'OPEN', ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, 0.0)
                """,
                (
                    ticker, canonical_sym, ob["direction"],
                    ob["entry_price"], ob["sl"], ob["sl"], ob["tp"],
                    lot_size, risk_amount, ob["sl_pips"], spread_pips,
                    opened_iso, meta, profile["name"], broker_sym,
                    commission, swap,
                ),
            )
            pos_id = int(cur.lastrowid)
            open_positions_live.append({
                "position_id": pos_id,
                "ticket": ticket,
                "symbol": canonical_sym,
                "broker_symbol": broker_sym,
                "direction": ob["direction"],
                "volume": lot_size,
                "entry_price": ob["entry_price"],
                "current_price": ob["current_price"],
                "sl": ob["sl"],
                "tp": ob["tp"],
                "floating_pnl_usd": fpnl_usd,
                "floating_pnl_r": fpnl_r,
                "swap": swap,
                "commission": commission,
                "opened_at_utc": opened_iso,
            })

        # Account state singleton
        equity = round(balance + total_floating, 2)
        margin_free = round(max(1000.0, equity - len(open_positions_live) * 340.0 * risk_pct), 2)
        conn.execute(
            """
            INSERT INTO account_state (
                id, balance, initial_balance, daily_start_balance,
                daily_pnl, daily_date_utc, consecutive_losses,
                is_paused, pause_reason, updated_at_utc
            ) VALUES (1, ?, ?, ?, ?, ?, ?, 0, NULL, ?)
            """,
            (
                balance,
                float(profile["initial_balance"]),
                round(balance - daily_pnl, 2),
                daily_pnl,
                today_str,
                consecutive_losses,
                _fmt_iso(now_utc),
            ),
        )

        # Equity snapshots every 4 hours over 21 days (127 points)
        snap_start = now_utc - timedelta(days=21)
        total_points = 21 * 6 + 1  # 127 points (4h step)
        cur_bal = float(profile["initial_balance"])
        c_idx = 0
        for p_idx in range(total_points):
            snap_ts = snap_start + timedelta(hours=p_idx * 4)
            if snap_ts > now_utc:
                snap_ts = now_utc
            while c_idx < len(closed_events_timeline) and closed_events_timeline[c_idx][0] <= snap_ts:
                cur_bal = closed_events_timeline[c_idx][1]
                c_idx += 1

            if p_idx == total_points - 1:
                snap_bal = balance
                snap_fpnl = total_floating
                snap_eq = equity
                snap_mfree = margin_free
                snap_open = len(open_positions_live)
            else:
                snap_open = rng.choice([0, 1, 1, 2])
                snap_fpnl = round(rng.uniform(-90.0, 130.0) * risk_pct, 2) if snap_open > 0 else 0.0
                snap_bal = round(cur_bal, 2)
                snap_eq = round(snap_bal + snap_fpnl, 2)
                snap_mfree = round(max(1000.0, snap_eq - snap_open * 320.0 * risk_pct), 2)

            conn.execute(
                """
                INSERT INTO equity_snapshots (
                    timestamp_utc, balance, equity, floating_pnl, margin_free, open_positions_count
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (_fmt_iso(snap_ts), snap_bal, snap_eq, snap_fpnl, snap_mfree, snap_open),
            )

        # Scan runs history (00:00, 06:00, 08:00 UTC on weekdays over 21 days)
        last_scan_summary: Optional[Dict[str, Any]] = None
        base_day = (now_utc - timedelta(days=21)).replace(hour=0, minute=0, second=15, microsecond=0)
        for day_off in range(22):
            day_dt = base_day + timedelta(days=day_off)
            if day_dt.weekday() >= 5:
                continue
            for scan_h in (0, 6, 8):
                scan_ts = day_dt.replace(hour=scan_h, minute=0, second=15)
                if scan_ts > now_utc:
                    continue
                is_error = (day_off == 14 and scan_h == 6)
                is_skipped = (day_off == 9 and scan_h == 0)
                if is_error:
                    st = "error"
                    dur = round(rng.uniform(14.5, 16.0), 2)
                    c_tot, c_pass, opened = 0, 0, 0
                    err_msg = "Modal HTTP 503: cold-start timeout"
                elif is_skipped:
                    st = "skipped"
                    dur = 0.12
                    c_tot, c_pass, opened = 0, 0, 0
                    err_msg = "Rollover/holiday filter active"
                else:
                    st = "ok"
                    dur = round(rng.uniform(14.2, 24.8), 2)
                    c_tot = 6
                    c_pass = rng.choice([0, 1, 1, 2])
                    opened = min(c_pass, rng.choice([0, 1, 1]))
                    err_msg = None

                details_payload: Dict[str, Any] = {"gpu": "NVIDIA L4", "rank_cap": 6}
                if st == "ok" and day_off >= 19:
                    details_payload.update({
                        "feed_group": f"{profile['server']}|mt5|UTC",
                        "data_source": "mt5_live",
                        "live_spreads_count": 45 if profile["name"] == "demo_1pct" else 43,
                        "screener": {
                            "total_loaded": 49,
                            "low_vol_filtered": 42,
                            "analyzed_count": 6,
                        },
                        "top_candidates": [
                            {
                                "rank": 1,
                                "symbol": "XAU/USD",
                                "direction": "SHORT",
                                "verdict": "ACTIONABLE" if c_pass > 0 else "REJECTED",
                                "reject_reason": None if c_pass > 0 else "ADX_TOO_HIGH",
                                "confidence": 78.4,
                                "adx_1h": 24.6 if c_pass > 0 else 34.2,
                                "r2": 0.812 if c_pass > 0 else None,
                                "spread_pips": 2.1,
                                "spread_source": "live",
                            },
                            {
                                "rank": 2,
                                "symbol": "EUR/USD",
                                "direction": "LONG",
                                "verdict": "WAITING",
                                "reject_reason": None,
                                "confidence": 73.1,
                                "adx_1h": 21.8,
                                "r2": 0.744,
                                "spread_pips": 0.7,
                                "spread_source": "live",
                            },
                            {
                                "rank": 3,
                                "symbol": "XPT/USD",
                                "direction": "LONG",
                                "verdict": "REJECTED",
                                "reject_reason": "ADX_TOO_HIGH",
                                "confidence": 0.0,
                                "adx_1h": 34.2,
                                "r2": None,
                                "spread_pips": 25.0,
                                "spread_source": "static",
                            },
                            {
                                "rank": 4,
                                "symbol": "GBP/USD",
                                "direction": "SHORT",
                                "verdict": "REJECTED",
                                "reject_reason": "LOW_R2",
                                "confidence": 52.0,
                                "adx_1h": 19.4,
                                "r2": 0.371,
                                "spread_pips": 1.1,
                                "spread_source": "live",
                            },
                            {
                                "rank": 5,
                                "symbol": "USD/JPY",
                                "direction": "LONG",
                                "verdict": "REJECTED",
                                "reject_reason": "MODEL_DISAGREEMENT",
                                "confidence": 44.5,
                                "adx_1h": 22.1,
                                "r2": 0.685,
                                "spread_pips": 0.9,
                                "spread_source": "live",
                            },
                            {
                                "rank": 6,
                                "symbol": "GER40",
                                "direction": "LONG",
                                "verdict": "REJECTED",
                                "reject_reason": "SPREAD_TO_SL_TOO_HIGH",
                                "confidence": 66.2,
                                "adx_1h": 25.0,
                                "r2": 0.71,
                                "spread_pips": 1.8,
                                "spread_source": "live",
                            },
                        ],
                    })

                conn.execute(
                    """
                    INSERT INTO scan_runs (
                        timestamp_utc, source, status, duration_sec,
                        symbols_loaded, candidates_total, candidates_passed,
                        orders_opened, error_message, details_json
                    ) VALUES (?, 'modal', ?, ?, 55, ?, ?, ?, ?, ?)
                    """,
                    (
                        _fmt_iso(scan_ts), st, dur, c_tot, c_pass, opened, err_msg,
                        json.dumps(details_payload),
                    ),
                )
                last_scan_summary = {
                    "timestamp_utc": _fmt_iso(scan_ts),
                    "source": "modal",
                    "status": st,
                    "duration_sec": dur,
                    "symbols_loaded": 55,
                    "candidates_total": c_tot,
                    "candidates_passed": c_pass,
                    "orders_opened": opened,
                    "error_message": err_msg,
                }

        conn.commit()
    finally:
        conn.close()

    tick_iso = _fmt_iso(now_utc - timedelta(seconds=12))
    hb_entry = {
        "label": profile["label"],
        "last_tick_utc": tick_iso,
        "status": "ok",
        "mt5_connected": True,
        "last_error": None,
    }
    live_entry = {
        "label": profile["label"],
        "server": profile["server"],
        "status": "ok",
        "mt5_connected": True,
        "last_error": None,
        "last_tick_utc": tick_iso,
        "balance": balance,
        "equity": equity,
        "floating_pnl": total_floating,
        "margin_free": margin_free,
        "open_positions": open_positions_live,
    }
    return hb_entry, live_entry, last_scan_summary


def seed_mock_reports(
    output_dir: Union[str, Path] = DEFAULT_MOCK_DIR,
    seed: int = 20261226,
    now_utc: Optional[datetime] = None,
) -> Path:
    """
    Generate realistic mock reports (2 Dual-Demo SQLite DBs + .heartbeat + .live_state.json).
    Refuses to write to `<repo_root>/reports`.
    """
    target = Path(output_dir).resolve()
    if target == FORBIDDEN_LIVE_REPORTS_DIR:
        raise ValueError(
            f"Refusing to write mock data into live reports directory: {target}"
        )
    target.mkdir(parents=True, exist_ok=True)

    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    else:
        now = now.astimezone(timezone.utc)

    rng = random.Random(seed)
    blueprint = _generate_shared_trade_blueprint(now_utc=now, rng=rng, num_trades=28)

    # 3 realistic open positions with live floating PnL ($ and R)
    open_blueprints = [
        {
            "inst": INSTRUMENTS[0],  # EURUSD
            "direction": "LONG",
            "entry_price": 1.08420,
            "current_price": 1.08615,
            "sl": 1.08140,
            "tp": 1.09050,
            "sl_pips": 28.0,
            "floating_r": 0.70,
            "swap_base": -0.60,
            "opened_at": now - timedelta(hours=3, minutes=40),
        },
        {
            "inst": INSTRUMENTS[3],  # XAUUSD / GOLD
            "direction": "SHORT",
            "entry_price": 2648.50,
            "current_price": 2641.20,
            "sl": 2659.50,
            "tp": 2624.00,
            "sl_pips": 110.0,
            "floating_r": 0.66,
            "swap_base": -1.40,
            "opened_at": now - timedelta(hours=5, minutes=15),
        },
        {
            "inst": INSTRUMENTS[5],  # NAS100 / #USNDAQ100
            "direction": "LONG",
            "entry_price": 21285.00,
            "current_price": 21258.50,
            "sl": 21190.00,
            "tp": 21495.00,
            "sl_pips": 95.0,
            "floating_r": -0.28,
            "swap_base": -1.10,
            "opened_at": now - timedelta(hours=1, minutes=50),
        },
    ]

    hb_accounts: Dict[str, Any] = {}
    live_accounts: Dict[str, Any] = {}
    last_scan: Optional[Dict[str, Any]] = None

    for prof in PROFILES:
        hb_entry, live_entry, scan_summary = _seed_single_account(
            output_dir=target,
            profile=prof,
            blueprint=blueprint,
            open_blueprints=open_blueprints,
            now_utc=now,
            rng=rng,
        )
        hb_accounts[prof["name"]] = hb_entry
        live_accounts[prof["name"]] = live_entry
        if scan_summary is not None:
            last_scan = scan_summary

    hb_payload = {
        "updated_at_utc": _fmt_iso(now - timedelta(seconds=8)),
        "pid": 4242,
        "broker_type": "mt5",
        "accounts": hb_accounts,
    }
    live_payload = {
        "updated_at_utc": _fmt_iso(now - timedelta(seconds=8)),
        "broker_type": "mt5",
        "api_target": "modal",
        "last_scan": last_scan,
        "accounts": live_accounts,
    }

    (target / ".heartbeat").write_text(
        json.dumps(hb_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (target / ".live_state.json").write_text(
        json.dumps(live_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return target


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate realistic mock Dual-Demo reports for Kronos Dashboard UI development."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_MOCK_DIR,
        help="Destination folder (default: dashboard/mock_reports, never ./reports).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261226,
        help="Deterministic random seed.",
    )
    args = parser.parse_args()
    out = seed_mock_reports(output_dir=args.output_dir, seed=args.seed)
    print(f"[seed_mock_reports] Mock reports generated in: {out}")


if __name__ == "__main__":
    main()
