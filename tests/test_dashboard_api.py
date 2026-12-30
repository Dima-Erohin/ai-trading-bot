"""
TDD suite for Stage 3: Read-only FastAPI Dashboard & Telegram Mini App API.

Covers:
- Telegram WebApp initData HMAC-SHA256 verification (valid, bad signature, expired, unauthorized user, dev mode)
- Public /api/health endpoint
- All 6 protected endpoints (/api/overview, /api/positions, /api/history, /api/stats, /api/equity, /api/events)
- Mock data generator (dashboard/seed_mock_reports.py)
- Strict read-only SQLite access and empty-start resilience (no 500s, no writes to REPORTS_DIR)
"""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Optional
from urllib.parse import urlencode

import pytest
from fastapi.testclient import TestClient

from dashboard.api import create_app
from dashboard.data_reader import open_readonly_connection
from dashboard.seed_mock_reports import seed_mock_reports

BOT_TOKEN = "123456789:TEST_TELEGRAM_BOT_SECRET_TOKEN_XYZ"
ALLOWED_USER_ID = 555001122
OTHER_USER_ID = 999888777


def build_telegram_init_data(
    bot_token: str = BOT_TOKEN,
    user_id: int = ALLOWED_USER_ID,
    username: str = "kronos_owner",
    auth_date: Optional[int] = None,
    tamper_hash: bool = False,
) -> str:
    """Build a valid (or intentionally tampered) Telegram WebApp initData query string."""
    ts = int(time.time()) if auth_date is None else int(auth_date)
    user_json = json.dumps(
        {
            "id": user_id,
            "first_name": "Kronos",
            "username": username,
            "language_code": "ru",
        },
        separators=(",", ":"),
    )
    params: Dict[str, str] = {
        "auth_date": str(ts),
        "query_id": "AAHdF6IQAAAAAN0XohDhrOrc",
        "user": user_json,
    }
    data_check_string = "\n".join(f"{k}={v}" for k, v in sorted(params.items()))
    secret_key = hmac.new(b"WebAppData", bot_token.encode("utf-8"), hashlib.sha256).digest()
    sig = hmac.new(secret_key, data_check_string.encode("utf-8"), hashlib.sha256).hexdigest()
    if tamper_hash:
        sig = ("0" if sig[0] != "0" else "1") + sig[1:]
    params["hash"] = sig
    return urlencode(params)


@pytest.fixture()
def seeded_reports_dir(tmp_path: Path) -> Path:
    target = tmp_path / "mock_reports"
    seed_mock_reports(output_dir=target, seed=42)
    return target


@pytest.fixture()
def auth_client(seeded_reports_dir: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("REPORTS_DIR", str(seeded_reports_dir))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", BOT_TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", str(ALLOWED_USER_ID))
    monkeypatch.setenv("TELEGRAM_ALLOWED_USER_IDS", "")
    monkeypatch.setenv("DASHBOARD_DEV_MODE", "0")
    app = create_app(reports_dir=seeded_reports_dir)
    return TestClient(app)


@pytest.fixture()
def dev_client(seeded_reports_dir: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("REPORTS_DIR", str(seeded_reports_dir))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "")
    monkeypatch.setenv("TELEGRAM_ALLOWED_USER_IDS", "")
    monkeypatch.setenv("DASHBOARD_DEV_MODE", "1")
    app = create_app(reports_dir=seeded_reports_dir)
    return TestClient(app)


# ---------------------------------------------------------------------------
# 1. Health & Telegram WebApp Auth
# ---------------------------------------------------------------------------

def test_health_endpoint_is_public_and_minimal(auth_client: TestClient):
    resp = auth_client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_auth_rejects_missing_init_data_when_dev_mode_off(auth_client: TestClient):
    resp = auth_client.get("/api/overview")
    assert resp.status_code == 401


def test_auth_accepts_valid_telegram_init_data(auth_client: TestClient):
    init_data = build_telegram_init_data()
    resp = auth_client.get("/api/overview", headers={"X-Telegram-Init-Data": init_data})
    assert resp.status_code == 200
    assert resp.json()["service_status"] in ("online", "degraded", "offline")


def test_auth_accepts_user_from_allowed_user_ids_env(
    seeded_reports_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("REPORTS_DIR", str(seeded_reports_dir))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", BOT_TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "-1001234567890")
    monkeypatch.setenv("TELEGRAM_ALLOWED_USER_IDS", f"111222,{ALLOWED_USER_ID}")
    monkeypatch.setenv("DASHBOARD_DEV_MODE", "0")
    client = TestClient(create_app(reports_dir=seeded_reports_dir))

    init_data = build_telegram_init_data(user_id=ALLOWED_USER_ID)
    resp = client.get("/api/overview", headers={"X-Telegram-Init-Data": init_data})
    assert resp.status_code == 200


def test_auth_rejects_tampered_signature(auth_client: TestClient):
    init_data = build_telegram_init_data(tamper_hash=True)
    resp = auth_client.get("/api/overview", headers={"X-Telegram-Init-Data": init_data})
    assert resp.status_code == 401
    assert BOT_TOKEN not in resp.text


def test_auth_rejects_expired_auth_date(auth_client: TestClient):
    expired_ts = int(time.time()) - (25 * 3600)
    init_data = build_telegram_init_data(auth_date=expired_ts)
    resp = auth_client.get("/api/overview", headers={"X-Telegram-Init-Data": init_data})
    assert resp.status_code == 401


def test_auth_rejects_unauthorized_user_id(auth_client: TestClient):
    init_data = build_telegram_init_data(user_id=OTHER_USER_ID)
    resp = auth_client.get("/api/overview", headers={"X-Telegram-Init-Data": init_data})
    assert resp.status_code == 403


def test_auth_dev_mode_allows_requests_without_init_data(dev_client: TestClient):
    resp = dev_client.get("/api/overview")
    assert resp.status_code == 200
    assert resp.json()["service_status"] == "online"


# ---------------------------------------------------------------------------
# 2. All 6 API Endpoints on Seeded Mock Reports
# ---------------------------------------------------------------------------

def test_overview_endpoint_returns_dual_demo_summary_and_totals(dev_client: TestClient):
    resp = dev_client.get("/api/overview")
    assert resp.status_code == 200
    data = resp.json()

    assert data["service_status"] == "online"
    assert isinstance(data["heartbeat_age_sec"], (int, float))
    assert data["heartbeat_age_sec"] < 60.0
    assert data["api_target"] == "modal"
    assert isinstance(data["last_scan"], dict)
    assert data["last_scan"]["status"] == "ok"

    accounts = {a["account"]: a for a in data["accounts"]}
    assert set(accounts.keys()) == {"demo_1pct", "demo_2pct"}
    assert accounts["demo_1pct"]["server"] == "Pepperstone-Demo"
    assert accounts["demo_2pct"]["server"] == "FxPro-MT5 Demo"
    for acc in accounts.values():
        assert acc["mt5_connected"] is True
        assert acc["status"] == "ok"
        assert isinstance(acc["balance"], (int, float))
        assert isinstance(acc["equity"], (int, float))
        assert isinstance(acc["floating_pnl"], (int, float))
        assert isinstance(acc["margin_free"], (int, float))
        assert isinstance(acc["open_positions_count"], int)

    totals = data["totals"]
    assert totals["balance"] == pytest.approx(
        accounts["demo_1pct"]["balance"] + accounts["demo_2pct"]["balance"], abs=0.05
    )
    assert totals["equity"] == pytest.approx(
        accounts["demo_1pct"]["equity"] + accounts["demo_2pct"]["equity"], abs=0.05
    )
    assert totals["open_positions_count"] == (
        accounts["demo_1pct"]["open_positions_count"] + accounts["demo_2pct"]["open_positions_count"]
    )


def test_overview_service_status_degraded_and_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    reports = tmp_path / "status_reports"
    seed_mock_reports(output_dir=reports, seed=7)
    monkeypatch.setenv("DASHBOARD_DEV_MODE", "1")
    client = TestClient(create_app(reports_dir=reports))

    # Simulate one account degraded
    hb_path = reports / ".heartbeat"
    hb = json.loads(hb_path.read_text(encoding="utf-8"))
    hb["accounts"]["demo_2pct"]["status"] = "degraded"
    hb["accounts"]["demo_2pct"]["mt5_connected"] = False
    hb_path.write_text(json.dumps(hb), encoding="utf-8")

    ls_path = reports / ".live_state.json"
    ls = json.loads(ls_path.read_text(encoding="utf-8"))
    ls["accounts"]["demo_2pct"]["status"] = "degraded"
    ls["accounts"]["demo_2pct"]["mt5_connected"] = False
    ls_path.write_text(json.dumps(ls), encoding="utf-8")

    resp = client.get("/api/overview")
    assert resp.status_code == 200
    assert resp.json()["service_status"] == "degraded"

    # Simulate stale heartbeat (> 180s) -> offline
    stale_ts = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
    hb["updated_at_utc"] = stale_ts
    hb_path.write_text(json.dumps(hb), encoding="utf-8")
    resp2 = client.get("/api/overview")
    assert resp2.status_code == 200
    assert resp2.json()["service_status"] == "offline"
    assert resp2.json()["heartbeat_age_sec"] >= 500.0


def test_positions_endpoint_filters_by_account(dev_client: TestClient):
    all_resp = dev_client.get("/api/positions?account=all")
    assert all_resp.status_code == 200
    all_data = all_resp.json()
    assert all_data["count"] == len(all_data["positions"])
    assert all_data["count"] >= 2

    required_fields = {
        "account",
        "symbol",
        "broker_symbol",
        "direction",
        "volume",
        "entry_price",
        "current_price",
        "sl",
        "tp",
        "floating_pnl_usd",
        "floating_pnl_r",
        "opened_at_utc",
    }
    for pos in all_data["positions"]:
        assert required_fields.issubset(pos.keys())

    p1 = dev_client.get("/api/positions?account=demo_1pct").json()
    p2 = dev_client.get("/api/positions?account=demo_2pct").json()
    assert all(p["account"] == "demo_1pct" for p in p1["positions"])
    assert all(p["account"] == "demo_2pct" for p in p2["positions"])
    assert p1["count"] + p2["count"] == all_data["count"]


def test_history_endpoint_filters_and_paginates(dev_client: TestClient):
    resp = dev_client.get("/api/history?account=all&result=all&limit=10&offset=0")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] >= 50  # ~25-30 closed trades per account x 2
    assert len(data["trades"]) == 10
    assert data["limit"] == 10
    assert data["offset"] == 0

    required_fields = {
        "account",
        "symbol",
        "broker_symbol",
        "direction",
        "volume",
        "entry_price",
        "exit_price",
        "pnl_usd",
        "pnl_r",
        "commission",
        "swap",
        "spread_pips",
        "slippage_pips",
        "close_reason",
        "opened_at_utc",
        "closed_at_utc",
    }
    for tr in data["trades"]:
        assert required_fields.issubset(tr.keys())

    # Pagination returns distinct second page in reverse chronological order
    page2 = dev_client.get("/api/history?account=all&result=all&limit=10&offset=10").json()
    assert len(page2["trades"]) == 10
    assert page2["trades"][0]["closed_at_utc"] <= data["trades"][-1]["closed_at_utc"]

    # Win / Loss filters
    wins = dev_client.get("/api/history?account=demo_1pct&result=win&limit=100&offset=0").json()
    losses = dev_client.get("/api/history?account=demo_1pct&result=loss&limit=100&offset=0").json()
    assert wins["total"] > 0
    assert losses["total"] > 0
    assert all(t["account"] == "demo_1pct" and t["pnl_r"] > 0 for t in wins["trades"])
    assert all(t["account"] == "demo_1pct" and t["pnl_r"] < 0 for t in losses["trades"])


def test_stats_endpoint_metrics_per_account_and_combined(dev_client: TestClient):
    resp = dev_client.get("/api/stats?account=all")
    assert resp.status_code == 200
    data = resp.json()

    required_metrics = {
        "trades_count",
        "winrate",
        "total_r",
        "total_usd",
        "profit_factor",
        "max_drawdown_pct",
        "max_drawdown_usd",
        "avg_spread_pips",
        "avg_slippage_pips",
        "total_commission",
        "total_swap",
    }
    assert required_metrics.issubset(data["summary"].keys())
    assert set(data["accounts"].keys()) == {"demo_1pct", "demo_2pct"}
    for acc_stats in data["accounts"].values():
        assert required_metrics.issubset(acc_stats.keys())
        assert acc_stats["trades_count"] >= 25
        assert 0.0 <= acc_stats["winrate"] <= 100.0
        assert acc_stats["profit_factor"] is None or acc_stats["profit_factor"] >= 0.0

    assert data["summary"]["trades_count"] == (
        data["accounts"]["demo_1pct"]["trades_count"] + data["accounts"]["demo_2pct"]["trades_count"]
    )

    # Single account filter
    s1 = dev_client.get("/api/stats?account=demo_1pct").json()
    assert set(s1["accounts"].keys()) == {"demo_1pct"}
    assert s1["summary"]["trades_count"] == s1["accounts"]["demo_1pct"]["trades_count"]


def test_equity_endpoint_time_series_and_days_filter(dev_client: TestClient):
    eq30 = dev_client.get("/api/equity?account=all&days=30").json()
    assert set(eq30["series"].keys()) == {"demo_1pct", "demo_2pct"}
    # 21 days at 4h cadence -> ~126 points per account
    assert len(eq30["series"]["demo_1pct"]) >= 100
    assert len(eq30["series"]["demo_2pct"]) >= 100
    assert len(eq30["combined"]) >= 100

    # Chronological order check
    ts_list = [pt["timestamp_utc"] for pt in eq30["series"]["demo_1pct"]]
    assert ts_list == sorted(ts_list)

    # Shorter days window returns fewer points
    eq7 = dev_client.get("/api/equity?account=demo_1pct&days=7").json()
    assert set(eq7["series"].keys()) == {"demo_1pct"}
    assert 30 <= len(eq7["series"]["demo_1pct"]) < len(eq30["series"]["demo_1pct"])


def test_events_endpoint_merges_scans_and_events_chronologically(dev_client: TestClient):
    resp = dev_client.get("/api/events?account=all&limit=50")
    assert resp.status_code == 200
    data = resp.json()
    events = data["events"]
    assert data["count"] == len(events)
    assert len(events) > 10
    assert len(events) <= 50

    kinds = {e["kind"] for e in events}
    assert kinds == {"event", "scan"}

    event_types = {e["event_type"] for e in events}
    assert "BRIDGE_DEGRADED" in event_types
    assert "BRIDGE_RECOVERED" in event_types

    # Reverse chronological order
    timestamps = [e["timestamp_utc"] for e in events]
    assert timestamps == sorted(timestamps, reverse=True)

    # Account filter
    ev1 = dev_client.get("/api/events?account=demo_1pct&limit=20").json()
    assert all(e["account"] == "demo_1pct" for e in ev1["events"])
    assert len(ev1["events"]) <= 20


# ---------------------------------------------------------------------------
# 3. Strict Read-Only & Empty-Start Resilience
# ---------------------------------------------------------------------------

def test_sqlite_connection_is_strictly_read_only(seeded_reports_dir: Path):
    db_path = seeded_reports_dir / "mt5_demo_1pct.db"
    conn = open_readonly_connection(db_path)
    try:
        # Reading works
        row = conn.execute("SELECT COUNT(*) FROM positions").fetchone()
        assert int(row[0]) > 0
        # Any write attempt MUST fail
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("CREATE TABLE forbidden_write (id INTEGER)")
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM events_log")
    finally:
        conn.close()


def test_empty_reports_dir_returns_200_without_creating_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    empty_dir = tmp_path / "empty_reports"
    empty_dir.mkdir()
    monkeypatch.setenv("DASHBOARD_DEV_MODE", "1")
    client = TestClient(create_app(reports_dir=empty_dir))

    endpoints = [
        "/api/health",
        "/api/overview",
        "/api/positions?account=all",
        "/api/history?account=all&result=all&limit=50&offset=0",
        "/api/stats?account=all",
        "/api/equity?account=all&days=30",
        "/api/events?account=all&limit=50",
    ]
    for url in endpoints:
        resp = client.get(url)
        assert resp.status_code == 200, f"{url} returned {resp.status_code}: {resp.text}"

    ov = client.get("/api/overview").json()
    assert ov["service_status"] == "offline"
    assert ov["accounts"] == []
    assert ov["heartbeat_age_sec"] is None

    # No files were created in empty_reports
    assert list(empty_dir.iterdir()) == []


def test_single_demo_db_discovery_works(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Ensure single-demo mt5_demo_trades.db is also discovered without errors."""
    from storage import TradeDatabase

    single_dir = tmp_path / "single_reports"
    single_dir.mkdir()
    db = TradeDatabase(single_dir / "mt5_demo_trades.db", initial_balance=10000.0, account_profile="primary")
    try:
        t0 = datetime.now(timezone.utc) - timedelta(hours=4)
        pid = db.create_position(
            order_id=None,
            ticker="EURUSD=X",
            symbol="EUR/USD",
            direction="LONG",
            entry_price=1.0850,
            initial_sl=1.0800,
            take_profit=1.0950,
            lot_size=0.20,
            risk_amount=100.0,
            risk_pips=50.0,
            spread_pips=0.8,
            opened_at_utc=t0,
            broker_symbol="EURUSD",
            slippage_pips=0.1,
        )
        db.close_position(
            pos_id=pid,
            exit_price=1.0950,
            exit_reason="TP",
            pnl_pips=100.0,
            pnl_r=2.0,
            pnl_usd=196.0,
            commission=-3.5,
            swap=-0.5,
            closed_at_utc=t0 + timedelta(hours=3),
        )
        db.record_equity_snapshot(balance=10196.0, equity=10196.0, floating_pnl=0.0, margin_free=10196.0)
    finally:
        db.close()

    monkeypatch.setenv("DASHBOARD_DEV_MODE", "1")
    client = TestClient(create_app(reports_dir=single_dir))

    hist = client.get("/api/history?account=all").json()
    assert hist["total"] == 1
    assert hist["trades"][0]["symbol"] == "EUR/USD"
    assert hist["trades"][0]["broker_symbol"] == "EURUSD"

    stats = client.get("/api/stats?account=all").json()
    assert stats["summary"]["trades_count"] == 1
    assert stats["summary"]["winrate"] == pytest.approx(100.0)


def test_seed_mock_reports_refuses_live_reports_dir():
    live_reports = Path(__file__).resolve().parent.parent / "reports"
    with pytest.raises(ValueError, match="Refusing to write mock data"):
        seed_mock_reports(output_dir=live_reports)


def test_spa_static_serving_and_api_404_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    dist_dir = tmp_path / "dist"
    assets_dir = dist_dir / "assets"
    assets_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text("<!doctype html><html><body>Kronos SPA</body></html>", encoding="utf-8")
    (assets_dir / "app.js").write_text("console.log('ok');", encoding="utf-8")

    empty_reports = tmp_path / "reports"
    empty_reports.mkdir()
    monkeypatch.setenv("DASHBOARD_DEV_MODE", "1")
    client = TestClient(create_app(reports_dir=empty_reports, static_dir=dist_dir))

    root = client.get("/")
    assert root.status_code == 200
    assert "Kronos SPA" in root.text

    spa_route = client.get("/history")
    assert spa_route.status_code == 200
    assert "Kronos SPA" in spa_route.text

    asset = client.get("/assets/app.js")
    assert asset.status_code == 200
    assert "console.log('ok');" in asset.text

    missing_api = client.get("/api/does-not-exist")
    assert missing_api.status_code == 404


# ---------------------------------------------------------------------------
# 4. Real-Time WebSocket Streaming (WS /api/ws)
# ---------------------------------------------------------------------------

def test_ws_rejects_unauthorized_when_dev_mode_off(
    seeded_reports_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    from starlette.websockets import WebSocketDisconnect

    monkeypatch.setenv("REPORTS_DIR", str(seeded_reports_dir))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", BOT_TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", str(ALLOWED_USER_ID))
    monkeypatch.setenv("TELEGRAM_ALLOWED_USER_IDS", "")
    monkeypatch.setenv("DASHBOARD_DEV_MODE", "0")
    client = TestClient(create_app(reports_dir=seeded_reports_dir, ws_poll_interval_sec=0.05))

    # 1. Missing / empty init_data
    with client.websocket_connect("/api/ws") as ws:
        ws.send_json({"type": "auth", "init_data": "", "account": "all"})
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_json()
        assert exc_info.value.code == 4001

    # 2. Tampered signature
    with client.websocket_connect("/api/ws") as ws:
        ws.send_json({
            "type": "auth",
            "init_data": build_telegram_init_data(tamper_hash=True),
            "account": "all",
        })
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_json()
        assert exc_info.value.code == 4001

    # 3. Expired auth_date
    with client.websocket_connect("/api/ws") as ws:
        ws.send_json({
            "type": "auth",
            "init_data": build_telegram_init_data(auth_date=int(time.time()) - 30 * 3600),
            "account": "all",
        })
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_json()
        assert exc_info.value.code == 4001

    # 4. Unauthorized Telegram user ID
    with client.websocket_connect("/api/ws") as ws:
        ws.send_json({
            "type": "auth",
            "init_data": build_telegram_init_data(user_id=OTHER_USER_ID),
            "account": "all",
        })
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_json()
        assert exc_info.value.code == 4001

    # 5. Wrong first message type (must be "auth")
    with client.websocket_connect("/api/ws") as ws:
        ws.send_json({"type": "ping"})
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_json()
        assert exc_info.value.code == 4001


def test_ws_auth_snapshot_subscribe_refresh_and_ping(
    seeded_reports_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("REPORTS_DIR", str(seeded_reports_dir))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", BOT_TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", str(ALLOWED_USER_ID))
    monkeypatch.setenv("TELEGRAM_ALLOWED_USER_IDS", "")
    monkeypatch.setenv("DASHBOARD_DEV_MODE", "0")
    client = TestClient(create_app(reports_dir=seeded_reports_dir, ws_poll_interval_sec=0.05))

    valid_init = build_telegram_init_data()
    with client.websocket_connect("/api/ws") as ws:
        ws.send_json({"type": "auth", "init_data": valid_init, "account": "all"})
        snap = ws.receive_json()
        assert snap["type"] == "snapshot"
        assert snap["account"] == "all"
        assert isinstance(snap["server_time"], str)
        assert set(snap["data"].keys()) == {"overview", "positions", "equity", "history", "stats", "events"}
        assert snap["data"]["overview"]["service_status"] == "online"
        assert len(snap["data"]["history"]["trades"]) <= 50
        assert len(snap["data"]["events"]["events"]) <= 50

        # Subscribe to a single account -> immediate filtered snapshot
        ws.send_json({"type": "subscribe", "account": "demo_1pct"})
        sub_snap = ws.receive_json()
        assert sub_snap["type"] == "snapshot"
        assert sub_snap["account"] == "demo_1pct"
        assert sub_snap["data"]["positions"]["account"] == "demo_1pct"
        assert all(p["account"] == "demo_1pct" for p in sub_snap["data"]["positions"]["positions"])
        assert set(sub_snap["data"]["stats"]["accounts"].keys()) == {"demo_1pct"}

        # Forced refresh -> immediate fresh snapshot
        ws.send_json({"type": "refresh"})
        ref_snap = ws.receive_json()
        assert ref_snap["type"] == "snapshot"
        assert ref_snap["account"] == "demo_1pct"

        # Client ping -> pong
        ws.send_json({"type": "ping"})
        pong = ws.receive_json()
        assert pong["type"] == "pong"
        assert isinstance(pong["server_time"], str)


def test_ws_pushes_live_event_on_atomic_live_state_update(
    seeded_reports_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    import os

    monkeypatch.setenv("REPORTS_DIR", str(seeded_reports_dir))
    monkeypatch.setenv("DASHBOARD_DEV_MODE", "1")
    client = TestClient(create_app(reports_dir=seeded_reports_dir, ws_poll_interval_sec=0.05))

    ls_path = seeded_reports_dir / ".live_state.json"

    with client.websocket_connect("/api/ws") as ws:
        ws.send_json({"type": "auth", "init_data": "", "account": "all"})
        snap = ws.receive_json()
        assert snap["type"] == "snapshot"
        old_eq = snap["data"]["overview"]["totals"]["equity"]

        # Atomically replace .live_state.json (temp file + os.replace)
        live_obj = json.loads(ls_path.read_text(encoding="utf-8"))
        live_obj["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        live_obj["accounts"]["demo_1pct"]["equity"] = round(
            float(live_obj["accounts"]["demo_1pct"]["equity"]) + 123.45, 2
        )
        live_obj["accounts"]["demo_1pct"]["floating_pnl"] = round(
            float(live_obj["accounts"]["demo_1pct"]["floating_pnl"]) + 123.45, 2
        )
        tmp_ls = seeded_reports_dir / ".live_state.json.tmp.ws_test"
        tmp_ls.write_text(json.dumps(live_obj, indent=2), encoding="utf-8")
        os.replace(tmp_ls, ls_path)

        pushed = ws.receive_json()
        assert pushed["type"] == "live"
        assert pushed["account"] == "all"
        assert set(pushed["data"].keys()) == {"overview", "positions"}
        assert pushed["data"]["overview"]["totals"]["equity"] == pytest.approx(old_eq + 123.45, abs=0.05)


def test_ws_pushes_db_update_on_sqlite_write(
    seeded_reports_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    from storage import TradeDatabase

    monkeypatch.setenv("REPORTS_DIR", str(seeded_reports_dir))
    monkeypatch.setenv("DASHBOARD_DEV_MODE", "1")
    client = TestClient(create_app(reports_dir=seeded_reports_dir, ws_poll_interval_sec=0.05))

    with client.websocket_connect("/api/ws") as ws:
        ws.send_json({"type": "auth", "init_data": "", "account": "demo_1pct"})
        snap = ws.receive_json()
        assert snap["type"] == "snapshot"
        old_events_count = snap["data"]["events"]["count"]

        db = TradeDatabase(seeded_reports_dir / "mt5_demo_1pct.db", initial_balance=10000.0, account_profile="demo_1pct")
        try:
            db.log_event("WS_TEST_EVENT", "Triggered realtime db_update")
        finally:
            db.close()

        pushed = ws.receive_json()
        assert pushed["type"] == "db_update"
        assert pushed["account"] == "demo_1pct"
        assert set(pushed["data"].keys()) == {"overview", "positions", "equity", "history", "stats", "events"}
        event_types = [e["event_type"] for e in pushed["data"]["events"]["events"]]
        assert "WS_TEST_EVENT" in event_types
        assert pushed["data"]["events"]["count"] >= old_events_count


# ---------------------------------------------------------------------------
# 5. Multi-User RBAC, Server-Side Tech Sanitization & Access API
# ---------------------------------------------------------------------------

def test_rbac_me_events_403_and_overview_sanitization_for_viewer(
    seeded_reports_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    from user_store import UserStore

    viewer_id = 333001122
    monkeypatch.setenv("REPORTS_DIR", str(seeded_reports_dir))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", BOT_TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", str(ALLOWED_USER_ID))
    monkeypatch.setenv("TELEGRAM_ALLOWED_USER_IDS", "")
    monkeypatch.setenv("TELEGRAM_BOT_USERNAME", "kronos_bot")
    monkeypatch.setenv("DASHBOARD_DEV_MODE", "0")

    store = UserStore(reports_dir=seeded_reports_dir, auto_seed_env=True)
    inv = store.create_invite(ALLOWED_USER_ID)
    assert store.redeem_invite(inv["token"], viewer_id, username="friend", first_name="Friend")["status"] == "redeemed"

    # Inject a visible last_error into .heartbeat to confirm server strips it for viewers
    hb_path = seeded_reports_dir / ".heartbeat"
    hb = json.loads(hb_path.read_text(encoding="utf-8"))
    hb["accounts"]["demo_1pct"]["last_error"] = "RPyC EOFError on 18812"
    hb_path.write_text(json.dumps(hb), encoding="utf-8")

    client = TestClient(create_app(reports_dir=seeded_reports_dir, ws_poll_interval_sec=0.05))
    sa_headers = {"X-Telegram-Init-Data": build_telegram_init_data(user_id=ALLOWED_USER_ID, username="owner")}
    viewer_headers = {"X-Telegram-Init-Data": build_telegram_init_data(user_id=viewer_id, username="friend_new")}

    # 1. /api/me reflects roles and updates username/last_seen_at
    me_sa = client.get("/api/me", headers=sa_headers)
    assert me_sa.status_code == 200
    assert me_sa.json()["role"] == "super_admin"
    assert me_sa.json()["permissions"]["can_manage_admins"] is True

    me_v = client.get("/api/me", headers=viewer_headers)
    assert me_v.status_code == 200
    assert me_v.json()["role"] == "viewer"
    assert me_v.json()["username"] == "friend_new"
    assert me_v.json()["permissions"]["can_view_tech"] is False
    assert me_v.json()["permissions"]["can_view_account"] is False
    assert store.get_user(viewer_id)["last_seen_at"] is not None

    # 2. /api/events -> 403 for viewer, 200 for super_admin
    assert client.get("/api/events", headers=viewer_headers).status_code == 403
    assert client.get("/api/events", headers=sa_headers).status_code == 200

    # 3. /api/overview -> sanitized for viewer (tech AND account fields nulled when can_view_account=False)
    ov_v = client.get("/api/overview", headers=viewer_headers).json()
    assert ov_v["api_target"] is None
    assert ov_v["broker_type"] is None
    assert ov_v["heartbeat_age_sec"] is None
    assert ov_v["last_scan"] is None
    assert ov_v["totals"]["balance"] is None
    assert ov_v["totals"]["equity"] is None
    assert ov_v["totals"]["floating_pnl"] is None
    assert ov_v["totals"]["margin_free"] is None
    for acc in ov_v["accounts"]:
        assert acc["last_error"] is None
        assert acc["last_tick_utc"] is None
        assert acc["server"] is None
        assert acc["balance"] is None
        assert acc["equity"] is None
        assert acc["floating_pnl"] is None
        assert acc["margin_free"] is None

    # Super admin still sees full tech and account fields
    ov_sa = client.get("/api/overview", headers=sa_headers).json()
    assert ov_sa["api_target"] == "modal"
    assert ov_sa["last_scan"] is not None
    assert ov_sa["totals"]["equity"] > 0
    assert any(a["last_error"] == "RPyC EOFError on 18812" for a in ov_sa["accounts"])

    # 4. WebSocket snapshot for viewer includes `me`, empty events, and sanitized overview
    with client.websocket_connect("/api/ws") as ws:
        ws.send_json({
            "type": "auth",
            "init_data": build_telegram_init_data(user_id=viewer_id, username="friend_new"),
            "account": "all",
        })
        snap = ws.receive_json()
        assert snap["type"] == "snapshot"
        assert snap["me"]["role"] == "viewer"
        assert snap["me"]["permissions"]["can_view_tech"] is False
        assert snap["me"]["permissions"]["can_view_account"] is False
        assert snap["data"]["events"]["events"] == []
        assert snap["data"]["events"]["count"] == 0
        assert snap["data"]["overview"]["api_target"] is None
        assert snap["data"]["overview"]["last_scan"] is None
        assert snap["data"]["overview"]["totals"]["equity"] is None
        assert snap["data"]["equity"]["series"] == {}
        assert snap["data"]["equity"]["combined"] == []


def test_rbac_access_endpoints_and_ws_4003_on_user_removal(
    seeded_reports_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    import httpx
    from starlette.websockets import WebSocketDisconnect
    from user_store import UserStore

    admin_id = 444001122
    viewer_id = 444001133
    monkeypatch.setenv("REPORTS_DIR", str(seeded_reports_dir))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", BOT_TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", str(ALLOWED_USER_ID))
    monkeypatch.setenv("TELEGRAM_ALLOWED_USER_IDS", "")
    monkeypatch.setenv("TELEGRAM_BOT_USERNAME", "kronos_bot")
    monkeypatch.setenv("DASHBOARD_DEV_MODE", "0")

    class _FastNoNetAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, **kwargs):
            if url.endswith("/getMe"):
                return httpx.Response(200, json={"ok": True, "result": {"username": "kronos_bot"}})
            return httpx.Response(200, json={"ok": True, "result": {}})

        async def post(self, url, json=None, **kwargs):
            if url.endswith("/savePreparedInlineMessage"):
                return httpx.Response(200, json={"ok": True, "result": {"id": "prep_mock_id"}})
            return httpx.Response(200, json={"ok": True, "result": True})

    monkeypatch.setattr("dashboard.api.httpx.AsyncClient", _FastNoNetAsyncClient)

    store = UserStore(reports_dir=seeded_reports_dir, auto_seed_env=True)
    for uid, uname in ((admin_id, "adm"), (viewer_id, "usr")):
        inv = store.create_invite(ALLOWED_USER_ID)
        store.redeem_invite(inv["token"], uid, username=uname)

    client = TestClient(create_app(reports_dir=seeded_reports_dir, ws_poll_interval_sec=0.05))
    sa_headers = {"X-Telegram-Init-Data": build_telegram_init_data(user_id=ALLOWED_USER_ID)}
    adm_headers = {"X-Telegram-Init-Data": build_telegram_init_data(user_id=admin_id)}
    viewer_headers = {"X-Telegram-Init-Data": build_telegram_init_data(user_id=viewer_id)}

    # Plain viewer gets 403 on access management endpoints
    assert client.get("/api/access/summary", headers=viewer_headers).status_code == 403
    assert client.post("/api/access/invites", headers=viewer_headers).status_code == 403

    # Super admin promotes admin_id -> admin
    r_prom = client.patch(f"/api/access/users/{admin_id}/role", json={"role": "admin"}, headers=sa_headers)
    assert r_prom.status_code == 200
    assert r_prom.json()["user"]["role"] == "admin"

    # Admin CANNOT promote/demote or touch super_admin
    assert client.patch(f"/api/access/users/{viewer_id}/role", json={"role": "admin"}, headers=adm_headers).status_code == 403
    assert client.delete(f"/api/access/users/{ALLOWED_USER_ID}", headers=adm_headers).status_code == 403

    # Admin creates and revokes an invite
    r_inv = client.post("/api/access/invites", headers=adm_headers)
    assert r_inv.status_code == 200
    inv_body = r_inv.json()
    assert inv_body["url"].startswith("https://t.me/kronos_bot?start=inv_")
    assert inv_body["share_text"] == "Приглашаю в дашборд Qweser — перейди по ссылке выше и нажми Start"
    assert not inv_body["share_text"].endswith(":")
    assert client.delete(f"/api/access/invites/{inv_body['token']}", headers=adm_headers).status_code == 200

    # Admin toggles can_view_tech flag on viewer -> viewer can now access /api/events
    r_flag = client.patch(
        f"/api/access/users/{viewer_id}/flags",
        json={"flag": "can_view_tech", "enabled": True},
        headers=adm_headers,
    )
    assert r_flag.status_code == 200
    assert r_flag.json()["user"]["permissions"]["can_view_tech"] is True
    assert client.get("/api/events", headers=viewer_headers).status_code == 200

    # Viewer connects over WS -> admin deletes viewer -> WS closes immediately with 4003!
    with client.websocket_connect("/api/ws") as ws:
        ws.send_json({
            "type": "auth",
            "init_data": build_telegram_init_data(user_id=viewer_id),
            "account": "all",
        })
        snap = ws.receive_json()
        assert snap["type"] == "snapshot"
        assert snap["me"]["permissions"]["can_view_tech"] is True

        # Admin removes viewer while WS is open
        r_del = client.delete(f"/api/access/users/{viewer_id}", headers=adm_headers)
        assert r_del.status_code == 200
        assert r_del.json()["status"] == "removed"

        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_json()
        assert exc_info.value.code == 4003

    # Subsequent REST request by removed viewer gets 403
    assert client.get("/api/overview", headers=viewer_headers).status_code == 403


def test_create_invite_prepared_inline_message_success_and_error_fallback(
    seeded_reports_dir: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    import logging
    import httpx
    from user_store import UserStore

    monkeypatch.setenv("REPORTS_DIR", str(seeded_reports_dir))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", BOT_TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", str(ALLOWED_USER_ID))
    monkeypatch.setenv("TELEGRAM_ALLOWED_USER_IDS", "")
    monkeypatch.setenv("TELEGRAM_BOT_USERNAME", "kronos_bot")
    monkeypatch.setenv("DASHBOARD_DEV_MODE", "0")

    UserStore(reports_dir=seeded_reports_dir, auto_seed_env=True)
    client = TestClient(create_app(reports_dir=seeded_reports_dir))
    sa_headers = {"X-Telegram-Init-Data": build_telegram_init_data(user_id=ALLOWED_USER_ID)}

    captured: list = []
    mode = {"behavior": "ok"}

    class _MockAsyncClient:
        def __init__(self, *args, **kwargs):
            self.timeout = kwargs.get("timeout")

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, json=None, **kwargs):
            captured.append({"url": url, "json": json, "timeout": self.timeout})
            if mode["behavior"] == "ok":
                return httpx.Response(
                    200,
                    json={"ok": True, "result": {"id": "prep_msg_abc123", "expiration_date": 1999999999}},
                )
            if mode["behavior"] == "inline_disabled":
                return httpx.Response(
                    400,
                    json={"ok": False, "error_code": 400, "description": "Bad Request: BOT_INLINE_DISABLED"},
                )
            return httpx.Response(500, text=f"Internal Server Error at {url}")

    monkeypatch.setattr("dashboard.api.httpx.AsyncClient", _MockAsyncClient)

    # 1. Success path: returns prepared_message_id with hyperlinked Start and user-chat-only settings
    resp_ok = client.post("/api/access/invites", headers=sa_headers)
    assert resp_ok.status_code == 200
    body_ok = resp_ok.json()
    assert body_ok["prepared_message_id"] == "prep_msg_abc123"
    assert body_ok["url"] == f"https://t.me/kronos_bot?start=inv_{body_ok['token']}"

    assert len(captured) == 1
    req = captured[0]
    assert req["url"].endswith("/savePreparedInlineMessage")
    assert req["timeout"] == pytest.approx(8.0)
    payload = req["json"]
    assert payload["user_id"] == ALLOWED_USER_ID
    assert payload["allow_user_chats"] is True
    assert payload["allow_group_chats"] is False
    res_obj = payload["result"]
    assert res_obj["type"] == "article"
    assert res_obj["id"] == body_ok["token"]
    assert res_obj["title"] == "Приглашение в Qweser"
    assert "reply_markup" not in res_obj
    assert res_obj["input_message_content"]["parse_mode"] == "HTML"
    assert res_obj["input_message_content"]["link_preview_options"] == {"is_disabled": True}
    expected_msg = (
        f'Приглашаю в дашборд <b>Qweser</b> — нажми <a href="{body_ok["url"]}">Start</a> '
        "(ссылка действует 24 часа)."
    )
    assert res_obj["input_message_content"]["message_text"] == expected_msg

    # 2. Telegram 400 BOT_INLINE_DISABLED -> still returns 200 with prepared_message_id=None and logs WARNING
    mode["behavior"] = "inline_disabled"
    with caplog.at_level(logging.WARNING, logger="KronosDashboardAPI"):
        resp_dis = client.post("/api/access/invites", headers=sa_headers)
    assert resp_dis.status_code == 200
    assert resp_dis.json()["prepared_message_id"] is None
    assert resp_dis.json()["token"]
    assert "BOT_INLINE_DISABLED" in caplog.text
    assert BOT_TOKEN not in caplog.text

    # 3. Telegram HTTP 500 -> still returns 200 with prepared_message_id=None and redacts bot token in WARNING
    caplog.clear()
    mode["behavior"] = "http_500"
    with caplog.at_level(logging.WARNING, logger="KronosDashboardAPI"):
        resp_500 = client.post("/api/access/invites", headers=sa_headers)
    assert resp_500.status_code == 200
    assert resp_500.json()["prepared_message_id"] is None
    assert "HTTP 500" in caplog.text
    assert BOT_TOKEN not in caplog.text


def test_prepare_invite_share_endpoint_validation_permissions_and_errors(
    seeded_reports_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    import httpx
    from user_store import UserStore

    viewer_inviter_id = 666001122
    viewer_other_id = 666001133
    redeemer_id = 666001144

    monkeypatch.setenv("REPORTS_DIR", str(seeded_reports_dir))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", BOT_TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", str(ALLOWED_USER_ID))
    monkeypatch.setenv("TELEGRAM_ALLOWED_USER_IDS", "")
    monkeypatch.setenv("TELEGRAM_BOT_USERNAME", "kronos_bot")
    monkeypatch.setenv("DASHBOARD_DEV_MODE", "0")

    store = UserStore(reports_dir=seeded_reports_dir, auto_seed_env=True)
    for uid in (viewer_inviter_id, viewer_other_id):
        seed_inv = store.create_invite(ALLOWED_USER_ID)
        store.redeem_invite(seed_inv["token"], uid)
        store.set_user_flag(ALLOWED_USER_ID, uid, "can_invite", True)

    client = TestClient(create_app(reports_dir=seeded_reports_dir))
    sa_headers = {"X-Telegram-Init-Data": build_telegram_init_data(user_id=ALLOWED_USER_ID)}
    inviter_headers = {"X-Telegram-Init-Data": build_telegram_init_data(user_id=viewer_inviter_id)}
    other_headers = {"X-Telegram-Init-Data": build_telegram_init_data(user_id=viewer_other_id)}

    mode = {"behavior": "ok", "seq": 0}

    class _MockAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, json=None, **kwargs):
            mode["seq"] += 1
            if mode["behavior"] == "ok":
                return httpx.Response(200, json={"ok": True, "result": {"id": f"fresh_id_{mode['seq']}"}})
            if mode["behavior"] == "inline_disabled":
                return httpx.Response(400, json={"ok": False, "description": "Bad Request: BOT_INLINE_DISABLED"})
            return httpx.Response(500, text="Telegram 500")

    monkeypatch.setattr("dashboard.api.httpx.AsyncClient", _MockAsyncClient)

    # Create active invite as viewer_inviter
    active_inv = store.create_invite(viewer_inviter_id, ttl_hours=24)
    token = active_inv["token"]

    # 1. Creator can prepare fresh ID repeatedly
    r1 = client.post(f"/api/access/invites/{token}/prepare", headers=inviter_headers)
    r2 = client.post(f"/api/access/invites/{token}/prepare", headers=inviter_headers)
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json()["prepared_message_id"] != r2.json()["prepared_message_id"]

    # 2. Admin / super_admin can prepare another user's invite
    r_sa = client.post(f"/api/access/invites/{token}/prepare", headers=sa_headers)
    assert r_sa.status_code == 200 and r_sa.json()["prepared_message_id"].startswith("fresh_id_")

    # 3. Another non-admin viewer CANNOT prepare someone else's invite -> 403
    r_other = client.post(f"/api/access/invites/{token}/prepare", headers=other_headers)
    assert r_other.status_code == 403

    # 4. Unknown token -> 404
    assert client.post("/api/access/invites/nonexistent_tok/prepare", headers=sa_headers).status_code == 404

    # 5. Telegram API error -> 502 with clear message and no bot token leak
    mode["behavior"] = "inline_disabled"
    r_502 = client.post(f"/api/access/invites/{token}/prepare", headers=inviter_headers)
    assert r_502.status_code == 502
    assert "Inline Mode" in r_502.json()["detail"]
    assert BOT_TOKEN not in r_502.text

    mode["behavior"] = "ok"

    # 6. Expired invite -> 400
    expired_inv = store.create_invite(
        ALLOWED_USER_ID,
        ttl_hours=1,
        now_utc=datetime.now(timezone.utc) - timedelta(hours=5),
    )
    assert client.post(f"/api/access/invites/{expired_inv['token']}/prepare", headers=sa_headers).status_code == 400

    # 7. Used invite -> 400
    store.redeem_invite(token, redeemer_id)
    assert client.post(f"/api/access/invites/{token}/prepare", headers=sa_headers).status_code == 400

    # 8. Revoked invite -> 400
    rev_inv = store.create_invite(ALLOWED_USER_ID)
    store.revoke_invite(ALLOWED_USER_ID, rev_inv["token"])
    assert client.post(f"/api/access/invites/{rev_inv['token']}/prepare", headers=sa_headers).status_code == 400


# ---------------------------------------------------------------------------
# 6. Scan Details (top-6 rejection summary) & RBAC Isolation
# ---------------------------------------------------------------------------

def _make_sample_scan_details_json(num_candidates: int = 8) -> str:
    candidates = [
        {
            "rank": 1,
            "symbol": "XAU/USD",
            "direction": "SHORT",
            "verdict": "ACTIONABLE",
            "reject_reason": None,
            "confidence": 79.2,
            "adx_1h": 23.4,
            "r2": 0.82,
            "spread_pips": 1.9,
            "spread_source": "live",
        },
        {
            "rank": 2,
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
            "rank": 3,
            "symbol": "EUR/USD",
            "direction": "LONG",
            "verdict": "WAITING",
            "reject_reason": None,
            "confidence": 71.5,
            "adx_1h": 20.1,
            "r2": 0.74,
            "spread_pips": 0.8,
            "spread_source": "live",
        },
        {
            "rank": 4,
            "symbol": "GBP/USD",
            "direction": "SHORT",
            "verdict": "REJECTED",
            "reject_reason": "LOW_R2",
            "confidence": 51.0,
            "adx_1h": 18.7,
            "r2": 0.37,
            "spread_pips": 1.2,
            "spread_source": "live",
        },
        {
            "rank": 5,
            "symbol": "USD/JPY",
            "direction": "LONG",
            "verdict": "REJECTED",
            "reject_reason": "MODEL_DISAGREEMENT",
            "confidence": 42.0,
            "adx_1h": 22.0,
            "r2": 0.69,
            "spread_pips": 1.0,
            "spread_source": "live",
        },
        {
            "rank": 6,
            "symbol": "GER40",
            "direction": "LONG",
            "verdict": "REJECTED",
            "reject_reason": "SPREAD_TOO_HIGH",
            "confidence": 65.0,
            "adx_1h": 25.5,
            "r2": 0.71,
            "spread_pips": 2.4,
            "spread_source": "live",
        },
    ]
    for extra_rank in range(7, num_candidates + 1):
        candidates.append({
            "rank": extra_rank,
            "symbol": f"EXTRA{extra_rank}",
            "direction": "SHORT",
            "verdict": "REJECTED",
            "reject_reason": "LOW_RR",
            "confidence": 40.0,
            "adx_1h": 21.0,
            "r2": 0.66,
            "spread_pips": 1.5,
            "spread_source": "live",
        })
    return json.dumps({
        "feed_group": "Pepperstone-Demo|mt5|UTC",
        "data_source": "mt5_live",
        "live_spreads_count": 45,
        "screener": {
            "total_loaded": 49,
            "low_vol_filtered": 42,
            "analyzed_count": 6,
        },
        "top_candidates": candidates,
    })


def test_scan_details_exposed_for_can_view_tech_in_rest_and_ws_and_capped_at_6(
    seeded_reports_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    from storage import TradeDatabase
    from user_store import UserStore

    viewer_id = 777001122
    monkeypatch.setenv("REPORTS_DIR", str(seeded_reports_dir))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", BOT_TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", str(ALLOWED_USER_ID))
    monkeypatch.setenv("TELEGRAM_ALLOWED_USER_IDS", "")
    monkeypatch.setenv("DASHBOARD_DEV_MODE", "0")

    store = UserStore(reports_dir=seeded_reports_dir, auto_seed_env=True)
    inv = store.create_invite(ALLOWED_USER_ID)
    store.redeem_invite(inv["token"], viewer_id, username="plain_viewer")

    # Insert a fresh scan_run with 8 candidates to verify cap at 6
    db = TradeDatabase(
        seeded_reports_dir / "mt5_demo_1pct.db",
        initial_balance=10000.0,
        account_profile="demo_1pct",
    )
    try:
        db.record_scan_run(
            source="modal",
            status="ok",
            duration_sec=12.4,
            symbols_loaded=49,
            candidates_total=6,
            candidates_passed=2,
            orders_opened=1,
            details=json.loads(_make_sample_scan_details_json(num_candidates=8)),
            timestamp_utc=datetime.now(timezone.utc) + timedelta(seconds=5),
        )
    finally:
        db.close()

    client = TestClient(create_app(reports_dir=seeded_reports_dir, ws_poll_interval_sec=0.05))
    sa_headers = {"X-Telegram-Init-Data": build_telegram_init_data(user_id=ALLOWED_USER_ID)}
    viewer_headers = {"X-Telegram-Init-Data": build_telegram_init_data(user_id=viewer_id)}

    # 1. REST GET /api/events for can_view_tech=True -> parsed scan_details with <= 6 candidates
    resp_sa = client.get("/api/events?account=demo_1pct&limit=20", headers=sa_headers)
    assert resp_sa.status_code == 200
    scan_events = [e for e in resp_sa.json()["events"] if e["kind"] == "scan"]
    assert scan_events
    latest_scan = scan_events[0]
    sd = latest_scan["scan_details"]
    assert sd is not None
    assert sd["feed_group"] == "Pepperstone-Demo|mt5|UTC"
    assert sd["data_source"] == "mt5_live"
    assert sd["live_spreads_count"] == 45
    assert sd["screener"] == {
        "total_loaded": 49,
        "low_vol_filtered": 42,
        "analyzed_count": 6,
    }
    assert len(sd["top_candidates"]) == 6
    assert [c["rank"] for c in sd["top_candidates"]] == [1, 2, 3, 4, 5, 6]
    assert sd["top_candidates"][1]["symbol"] == "XPT/USD"
    assert sd["top_candidates"][1]["reject_reason"] == "ADX_TOO_HIGH"
    assert sd["top_candidates"][1]["adx_1h"] == pytest.approx(34.2)
    assert sd["top_candidates"][1]["spread_source"] == "static"

    # 2. REST GET /api/events for viewer without can_view_tech -> 403, zero leaks
    resp_v = client.get("/api/events?account=demo_1pct&limit=20", headers=viewer_headers)
    assert resp_v.status_code == 403
    for secret_key in ("scan_details", "top_candidates", "feed_group", "live_spreads_count", "XPT/USD"):
        assert secret_key not in resp_v.text

    # 3. WS snapshot + db_update for can_view_tech=True receives scan_details
    with client.websocket_connect("/api/ws") as ws_sa:
        ws_sa.send_json({
            "type": "auth",
            "init_data": build_telegram_init_data(user_id=ALLOWED_USER_ID),
            "account": "demo_1pct",
        })
        snap_sa = ws_sa.receive_json()
        assert snap_sa["type"] == "snapshot"
        sa_scans = [e for e in snap_sa["data"]["events"]["events"] if e["kind"] == "scan"]
        assert sa_scans[0]["scan_details"]["live_spreads_count"] == 45
        assert len(sa_scans[0]["scan_details"]["top_candidates"]) == 6

        # Trigger db_update with a new scan_run
        db2 = TradeDatabase(
            seeded_reports_dir / "mt5_demo_1pct.db",
            initial_balance=10000.0,
            account_profile="demo_1pct",
        )
        try:
            db2.record_scan_run(
                source="modal",
                status="ok",
                duration_sec=9.8,
                symbols_loaded=49,
                candidates_total=6,
                candidates_passed=1,
                orders_opened=0,
                details=json.loads(_make_sample_scan_details_json(num_candidates=7)),
                timestamp_utc=datetime.now(timezone.utc) + timedelta(seconds=15),
            )
        finally:
            db2.close()

        upd_sa = ws_sa.receive_json()
        assert upd_sa["type"] == "db_update"
        upd_scans = [e for e in upd_sa["data"]["events"]["events"] if e["kind"] == "scan"]
        assert upd_scans[0]["scan_details"]["feed_group"] == "Pepperstone-Demo|mt5|UTC"
        assert len(upd_scans[0]["scan_details"]["top_candidates"]) == 6

    # 4. WS snapshot + db_update for viewer without can_view_tech -> events: [], zero leaks
    with client.websocket_connect("/api/ws") as ws_v:
        ws_v.send_json({
            "type": "auth",
            "init_data": build_telegram_init_data(user_id=viewer_id),
            "account": "demo_1pct",
        })
        snap_v = ws_v.receive_json()
        assert snap_v["type"] == "snapshot"
        assert snap_v["data"]["events"] == {"account": "demo_1pct", "count": 0, "events": []}
        snap_v_dump = json.dumps(snap_v)
        for leak_marker in ("scan_details", "top_candidates", "feed_group", "live_spreads_count", "screener"):
            assert leak_marker not in snap_v_dump

        db3 = TradeDatabase(
            seeded_reports_dir / "mt5_demo_1pct.db",
            initial_balance=10000.0,
            account_profile="demo_1pct",
        )
        try:
            db3.record_scan_run(
                source="modal",
                status="ok",
                duration_sec=10.1,
                symbols_loaded=49,
                candidates_total=6,
                candidates_passed=0,
                orders_opened=0,
                details=json.loads(_make_sample_scan_details_json(num_candidates=6)),
                timestamp_utc=datetime.now(timezone.utc) + timedelta(seconds=25),
            )
        finally:
            db3.close()

        upd_v = ws_v.receive_json()
        assert upd_v["type"] == "db_update"
        assert upd_v["data"]["events"] == {"account": "demo_1pct", "count": 0, "events": []}
        upd_v_dump = json.dumps(upd_v)
        for leak_marker in ("scan_details", "top_candidates", "feed_group", "live_spreads_count", "screener"):
            assert leak_marker not in upd_v_dump


def test_data_reader_scan_details_resilience_legacy_null_and_broken_json(tmp_path: Path):
    from dashboard.data_reader import DashboardDataReader

    # 1. Legacy DB where `scan_runs` table does NOT have `details_json` column at all
    legacy_dir = tmp_path / "legacy_reports"
    legacy_dir.mkdir()
    legacy_db = legacy_dir / "mt5_demo_1pct.db"
    conn = sqlite3.connect(str(legacy_db))
    try:
        conn.executescript(
            """
            CREATE TABLE scan_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                source TEXT NOT NULL,
                status TEXT NOT NULL,
                duration_sec REAL,
                symbols_loaded INTEGER NOT NULL DEFAULT 0,
                candidates_total INTEGER NOT NULL DEFAULT 0,
                candidates_passed INTEGER NOT NULL DEFAULT 0,
                orders_opened INTEGER NOT NULL DEFAULT 0,
                error_message TEXT
            );
            INSERT INTO scan_runs (
                timestamp_utc, source, status, duration_sec,
                symbols_loaded, candidates_total, candidates_passed, orders_opened
            ) VALUES ('2026-12-28T06:00:15+00:00', 'modal', 'ok', 11.2, 50, 6, 1, 1);
            """
        )
        conn.commit()
    finally:
        conn.close()

    legacy_events = DashboardDataReader(legacy_dir).get_events(account="demo_1pct", limit=10)["events"]
    assert len(legacy_events) == 1
    assert legacy_events[0]["kind"] == "scan"
    assert legacy_events[0]["scan_details"] is None

    # 2. Modern DB with NULL, empty string, broken JSON, non-dict JSON, and legacy-meta-only JSON
    mixed_dir = tmp_path / "mixed_reports"
    mixed_dir.mkdir()
    mixed_db = mixed_dir / "mt5_demo_1pct.db"
    conn2 = sqlite3.connect(str(mixed_db))
    try:
        conn2.executescript(
            """
            CREATE TABLE scan_runs (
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
            """
        )
        rows = [
            ("2026-12-28T00:00:15+00:00", None),
            ("2026-12-28T02:00:15+00:00", ""),
            ("2026-12-28T04:00:15+00:00", "{broken"),
            ("2026-12-28T06:00:15+00:00", "[1, 2, 3]"),
            ("2026-12-28T08:00:15+00:00", json.dumps({"gpu": "NVIDIA L4", "rank_cap": 6})),
            ("2026-12-28T10:00:15+00:00", _make_sample_scan_details_json(num_candidates=8)),
        ]
        for ts, raw_json in rows:
            conn2.execute(
                """
                INSERT INTO scan_runs (
                    timestamp_utc, source, status, duration_sec,
                    symbols_loaded, candidates_total, candidates_passed, orders_opened, details_json
                ) VALUES (?, 'modal', 'ok', 10.0, 49, 6, 0, 0, ?)
                """,
                (ts, raw_json),
            )
        conn2.commit()
    finally:
        conn2.close()

    mixed_events = DashboardDataReader(mixed_dir).get_events(account="demo_1pct", limit=20)["events"]
    assert len(mixed_events) == 6
    # Newest (10:00) has normalized scan_details with 6 capped candidates
    assert mixed_events[0]["scan_details"] is not None
    assert len(mixed_events[0]["scan_details"]["top_candidates"]) == 6
    # All older NULL / empty / broken / non-dict / gpu-only rows safely produce scan_details=None
    for ev in mixed_events[1:]:
        assert ev["scan_details"] is None


# ---------------------------------------------------------------------------
# 7. Granular `can_view_account` Server-Side Sanitization (REST + WS Live Sync)
# ---------------------------------------------------------------------------

def test_rbac_can_view_account_rest_and_ws_isolation_and_live_upgrade(
    seeded_reports_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    import os
    import httpx
    from storage import TradeDatabase
    from user_store import UserStore

    viewer_id = 888001122
    monkeypatch.setenv("REPORTS_DIR", str(seeded_reports_dir))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", BOT_TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", str(ALLOWED_USER_ID))
    monkeypatch.setenv("TELEGRAM_ALLOWED_USER_IDS", "")
    monkeypatch.setenv("TELEGRAM_BOT_USERNAME", "kronos_bot")
    monkeypatch.setenv("DASHBOARD_DEV_MODE", "0")

    class _NoNetAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, json=None, **kwargs):
            return httpx.Response(200, json={"ok": True, "result": True})

        async def get(self, url, **kwargs):
            return httpx.Response(200, json={"ok": True, "result": {"username": "kronos_bot"}})

    monkeypatch.setattr("dashboard.api.httpx.AsyncClient", _NoNetAsyncClient)

    store = UserStore(reports_dir=seeded_reports_dir, auto_seed_env=True)
    inv = store.create_invite(ALLOWED_USER_ID)
    store.redeem_invite(inv["token"], viewer_id, username="signal_viewer", first_name="SigViewer")

    client = TestClient(create_app(reports_dir=seeded_reports_dir, ws_poll_interval_sec=0.05))
    sa_headers = {"X-Telegram-Init-Data": build_telegram_init_data(user_id=ALLOWED_USER_ID)}
    v_headers = {"X-Telegram-Init-Data": build_telegram_init_data(user_id=viewer_id, username="signal_viewer")}

    # Capture real sensitive values visible to super_admin
    sa_overview = client.get("/api/overview", headers=sa_headers).json()
    real_acc1_balance = sa_overview["accounts"][0]["balance"]
    real_total_equity = sa_overview["totals"]["equity"]
    assert real_acc1_balance > 0 and real_total_equity > 0

    sa_hist = client.get("/api/history?account=all&limit=5", headers=sa_headers).json()
    real_pnl_usd = sa_hist["trades"][0]["pnl_usd"]

    # GET /api/access/users returns can_view_account for admin, 403 for viewer
    assert client.get("/api/access/users", headers=v_headers).status_code == 403
    users_resp = client.get("/api/access/users", headers=sa_headers)
    assert users_resp.status_code == 200
    v_rec = next(u for u in users_resp.json()["users"] if u["user_id"] == viewer_id)
    assert v_rec["can_view_account"] is False
    assert v_rec["permissions"]["can_view_account"] is False

    # 1. REST endpoints for viewer with can_view_account=False: ZERO $, balances, equity, lots, commissions
    v_ov = client.get("/api/overview", headers=v_headers).json()
    v_eq = client.get("/api/equity?account=all&days=30", headers=v_headers).json()
    v_pos = client.get("/api/positions?account=all", headers=v_headers).json()
    v_hist = client.get("/api/history?account=all&limit=20", headers=v_headers).json()
    v_stats = client.get("/api/stats?account=all", headers=v_headers).json()
    assert client.get("/api/events", headers=v_headers).status_code == 403

    assert v_ov["totals"]["balance"] is None
    assert v_ov["totals"]["equity"] is None
    assert v_ov["totals"]["floating_pnl"] is None
    assert v_ov["totals"]["margin_free"] is None
    assert v_eq["series"] == {} and v_eq["combined"] == []

    assert v_pos["count"] > 0
    for p in v_pos["positions"]:
        assert p["volume"] is None
        assert p["floating_pnl_usd"] is None
        assert p["swap"] is None
        assert p["commission"] is None
        assert p["ticket"] is None
        assert p["position_id"] is None
        assert p["entry_price"] is not None
        assert p["sl"] is not None and p["tp"] is not None

    assert len(v_hist["trades"]) > 0
    for tr in v_hist["trades"]:
        assert tr["volume"] is None
        assert tr["pnl_usd"] is None
        assert tr["commission"] is None
        assert tr["swap"] is None
        assert tr["spread_pips"] is None
        assert tr["slippage_pips"] is None
        assert tr["pnl_r"] is not None
        assert tr["close_reason"] in ("Тейк-профит", "Стоп-лосс", "Безубыток", "Закрыта ботом", "Закрыта сервером")

    assert v_stats["accounts"] == {}
    assert v_stats["summary"]["total_usd"] is None
    assert v_stats["summary"]["max_drawdown_usd"] is None
    assert v_stats["summary"]["max_drawdown_pct"] is None
    assert v_stats["summary"]["total_commission"] is None
    assert v_stats["summary"]["total_swap"] is None
    assert v_stats["summary"]["trades_count"] > 0
    assert v_stats["summary"]["winrate"] >= 0.0

    combined_rest_dump = json.dumps([v_ov, v_eq, v_pos, v_hist, v_stats])
    assert str(real_acc1_balance) not in combined_rest_dump
    assert str(real_total_equity) not in combined_rest_dump
    assert "Pepperstone" not in combined_rest_dump
    assert "FxPro" not in combined_rest_dump
    if abs(real_pnl_usd) > 5.0:
        assert str(real_pnl_usd) not in combined_rest_dump

    # 2. WS snapshot, live, db_update for viewer with can_view_account=False -> ZERO monetary leaks,
    #    followed by live PATCH flag upgrade -> instant WS snapshot with balances & equity!
    ls_path = seeded_reports_dir / ".live_state.json"
    with client.websocket_connect("/api/ws") as ws:
        ws.send_json({
            "type": "auth",
            "init_data": build_telegram_init_data(user_id=viewer_id, username="signal_viewer"),
            "account": "all",
        })
        snap = ws.receive_json()
        assert snap["type"] == "snapshot"
        assert snap["me"]["permissions"]["can_view_account"] is False
        assert snap["data"]["overview"]["totals"]["equity"] is None
        assert snap["data"]["equity"]["combined"] == []
        assert snap["data"]["stats"]["summary"]["total_usd"] is None
        assert all(p["floating_pnl_usd"] is None and p["volume"] is None for p in snap["data"]["positions"]["positions"])
        assert str(real_total_equity) not in json.dumps(snap)

        # Trigger live update via atomic replace of .live_state.json
        live_obj = json.loads(ls_path.read_text(encoding="utf-8"))
        sentinel_equity = 98765.43
        live_obj["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        live_obj["accounts"]["demo_1pct"]["equity"] = sentinel_equity
        tmp_ls = seeded_reports_dir / ".live_state.json.tmp.rbac_acc"
        tmp_ls.write_text(json.dumps(live_obj), encoding="utf-8")
        os.replace(tmp_ls, ls_path)

        live_msg = ws.receive_json()
        assert live_msg["type"] == "live"
        assert live_msg["data"]["overview"]["totals"]["equity"] is None
        assert str(sentinel_equity) not in json.dumps(live_msg)

        # Trigger db_update via SQLite write
        db = TradeDatabase(seeded_reports_dir / "mt5_demo_1pct.db", initial_balance=10000.0, account_profile="demo_1pct")
        try:
            db.log_event("ACCOUNT_ISOLATION_CHECK", "Testing db_update sanitization")
        finally:
            db.close()

        db_msg = ws.receive_json()
        assert db_msg["type"] == "db_update"
        assert db_msg["data"]["overview"]["totals"]["equity"] is None
        assert db_msg["data"]["stats"]["summary"]["total_usd"] is None
        assert db_msg["data"]["events"]["events"] == []
        assert str(sentinel_equity) not in json.dumps(db_msg)

        # Now admin grants can_view_account=True via PATCH -> viewer receives instant upgraded WS snapshot!
        patch_res = client.patch(
            f"/api/access/users/{viewer_id}/flags",
            json={"flag": "can_view_account", "enabled": True},
            headers=sa_headers,
        )
        assert patch_res.status_code == 200
        assert patch_res.json()["user"]["permissions"]["can_view_account"] is True
        assert patch_res.json()["user"]["permissions"]["can_view_tech"] is False

        upgraded_snap = ws.receive_json()
        assert upgraded_snap["type"] == "snapshot"
        assert upgraded_snap["me"]["permissions"]["can_view_account"] is True
        assert upgraded_snap["me"]["permissions"]["can_view_tech"] is False
        assert upgraded_snap["data"]["overview"]["totals"]["equity"] is not None
        assert upgraded_snap["data"]["overview"]["totals"]["equity"] > 0
        assert len(upgraded_snap["data"]["equity"]["combined"]) > 0
        assert upgraded_snap["data"]["stats"]["summary"]["total_usd"] is not None
        # Tech isolation STILL enforced!
        assert upgraded_snap["data"]["events"]["events"] == []
        assert upgraded_snap["data"]["overview"]["api_target"] is None
        assert "Pepperstone" not in json.dumps(upgraded_snap)
        assert "FxPro" not in json.dumps(upgraded_snap)

    # REST endpoints for upgraded viewer now return full financials, while /api/events stays 403!
    assert client.get("/api/events", headers=v_headers).status_code == 403
    v_ov_up = client.get("/api/overview", headers=v_headers).json()
    assert v_ov_up["totals"]["equity"] > 0
    assert all(a["server"] is None for a in v_ov_up["accounts"])
    v_eq_up = client.get("/api/equity?account=all&days=30", headers=v_headers).json()
    assert len(v_eq_up["combined"]) > 0
    v_stats_up = client.get("/api/stats?account=all", headers=v_headers).json()
    assert v_stats_up["summary"]["total_usd"] is not None




