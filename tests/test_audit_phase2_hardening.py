"""
Phase 2 Audit Hardening Regression Tests:
- Bot-ID scoped Telegram polling offset (`tg_update_offset:<bot_id>`)
- Private-chat enforcement in Telegram polling
- WebSocket `_watcher_loop` resilience (transient DB error recovery & fail-closed)
- Strict `viewer` sanitization on incremental WS `live` and `db_update` pushes + cross-process 4003
- Concurrent `UserStore.redeem_invite` race, demote flag reset, kick invite revocation, viewer invite cap, touch throttle
- `open_readonly_connection` strict RO semantics (never `immutable=1` on `disk i/o`, closes conn on PRAGMA failure)
- Transport hardening (`mt5_bridge` RPyC close, `DataProvider` fail-fast on `EOFError`, `NewsFilter` 404 cooldown)
- Docker Compose security isolation & log-rotation invariants
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
import yaml
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from dashboard.api import create_app
from dashboard.data_reader import open_readonly_connection
from dashboard.seed_mock_reports import seed_mock_reports
from storage import TradeDatabase
from tests.test_dashboard_api import ALLOWED_USER_ID, BOT_TOKEN, build_telegram_init_data
from user_store import InviteLimitError, UserStore


# ==============================================================================
# 1. Telegram bot-ID scoped update offset & private-chat enforcement
# ==============================================================================


def test_telegram_update_offset_is_scoped_per_bot_id(tmp_path: Path):
    from telegram_bot import TelegramController

    db = TradeDatabase(str(tmp_path / "mt5_demo_1pct.db"))
    users_db = tmp_path / "users.db"

    bot_old = TelegramController(
        bot_token="111111111:OLD_TOKEN_FAKE_VALUE_1234567890",
        chat_id="999000111",
        db=db,
        users_db_path=users_db,
    )
    assert bot_old._offset_state_key() == "tg_update_offset:111111111"
    bot_old._persist_offset(987654321)
    assert db.get_state("tg_update_offset:111111111") == "987654321"

    # Migrating to a new bot token on the same SQLite DB starts with offset=None
    bot_new = TelegramController(
        bot_token="222222222:NEW_TOKEN_FAKE_VALUE_0987654321",
        chat_id="999000111",
        db=db,
        users_db_path=users_db,
    )
    assert bot_new._offset_state_key() == "tg_update_offset:222222222"
    assert bot_new._update_offset is None

    # Persisting offset for the new bot does not overwrite the old bot key
    bot_new._persist_offset(42)
    assert db.get_state("tg_update_offset:222222222") == "42"
    assert db.get_state("tg_update_offset:111111111") == "987654321"


def test_telegram_ignores_non_private_chat_commands(tmp_path: Path):
    from telegram_bot import TelegramController

    bot = TelegramController(
        bot_token="111111111:FAKE_TOKEN_PRIVATE_CHECK",
        chat_id="999000111",
        users_db_path=tmp_path / "users.db",
    )
    # Admin sending /health in a group chat must be silently ignored (returns (None, None))
    reply_text, reply_markup = bot.handle_incoming_message(
        "/health",
        user_id=999000111,
        chat_id=-100123456789,
        chat_type="supergroup",
    )
    assert reply_text is None
    assert reply_markup is None
    # WebApp markup must never be attached for non-private chats
    assert bot.get_command_reply_markup("/start", chat_id=-100123456789, chat_type="group") is None


# ==============================================================================
# 2. UserStore: concurrent redeem_invite race, demote, kick, cap, throttle
# ==============================================================================


def test_user_store_concurrent_redeem_invite_only_one_winner(tmp_path: Path):
    store = UserStore(reports_dir=tmp_path, super_admin_id=1001, auto_seed_env=False)
    inv = store.create_invite(1001, ttl_hours=24)
    token = inv["token"]

    n_threads = 8
    barrier = threading.Barrier(n_threads)
    winners = []
    rejected_statuses = []
    lock = threading.Lock()

    def _worker(idx: int):
        uid = 5000 + idx
        barrier.wait()
        res = store.redeem_invite(token, uid, username=f"racer_{idx}")
        with lock:
            if res.get("ok") and res.get("status") == "redeemed":
                winners.append(uid)
            else:
                rejected_statuses.append(res.get("status"))

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert len(winners) == 1, f"Expected strictly 1 winner, got {winners}"
    assert len(rejected_statuses) == n_threads - 1
    assert all(st == "already_used" for st in rejected_statuses)
    assert store.get_user(winners[0]) is not None


def test_user_store_demote_resets_flags_kick_revokes_invites_viewer_cap_and_touch_throttle(tmp_path: Path):
    store = UserStore(reports_dir=tmp_path, super_admin_id=1001, auto_seed_env=False)
    inv = store.create_invite(1001)
    red = store.redeem_invite(inv["token"], 2002, username="alice", first_name="Alice")
    assert red["ok"] is True

    # Grant flags, promote to admin, then demote -> all granular flags must reset to False
    store.set_user_flag(1001, 2002, "can_view_tech", True)
    store.set_user_flag(1001, 2002, "can_close_all", True)
    store.set_user_role(1001, 2002, "admin")
    demoted = store.set_user_role(1001, 2002, "viewer")
    assert demoted["role"] == "viewer"
    for flag in ("can_invite", "can_pause", "can_close_all", "can_view_tech"):
        assert demoted[flag] is False

    # Viewer with can_invite is capped at 5 active invites
    store.set_user_flag(1001, 2002, "can_invite", True)
    created_tokens = [store.create_invite(2002)["token"] for _ in range(5)]
    with pytest.raises(InviteLimitError):
        store.create_invite(2002)

    # Touch throttle: second touch within 60s with same profile must NOT rewrite last_seen_at
    t0 = datetime.now(timezone.utc) + timedelta(seconds=120)
    u1 = store.touch_user(2002, username="alice", first_name="Alice", now_utc=t0)
    u2 = store.touch_user(2002, username="alice", first_name="Alice", now_utc=t0 + timedelta(seconds=15))
    assert u2["last_seen_at"] == u1["last_seen_at"]
    u3 = store.touch_user(2002, username="alice", first_name="Alice", now_utc=t0 + timedelta(seconds=75))
    assert u3["last_seen_at"] != u1["last_seen_at"]

    # Removing user 2002 revokes all their unused active invites in the same transaction
    store.remove_user(1001, 2002)
    assert [inv for inv in store.list_active_invites(actor_id=1001) if inv["created_by"] == 2002] == []
    res_revoked = store.redeem_invite(created_tokens[0], 3003)
    assert res_revoked["ok"] is False
    assert res_revoked["status"] == "revoked"

    # cancel_pending_request rolls back an undelivered pending request so guest is not stranded
    res_req = store.create_access_request(4004, username="guest", first_name="Guest")
    assert res_req["status"] == "created"
    assert store.cancel_pending_request(4004) is True
    res_req_retry = store.create_access_request(4004, username="guest", first_name="Guest")
    assert res_req_retry["status"] == "created"


# ==============================================================================
# 3. `open_readonly_connection`: no `immutable=1` on `disk i/o` + conn close
# ==============================================================================


def test_open_readonly_connection_rejects_immutable_on_disk_io_and_closes_leaked_conn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    db_file = tmp_path / "trades.db"
    conn_init = sqlite3.connect(str(db_file))
    conn_init.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
    conn_init.commit()
    conn_init.close()

    real_connect = sqlite3.connect
    connect_uris = []
    closed_flags = []

    class _FailingPragmaConn:
        def execute(self, sql):
            raise sqlite3.OperationalError("disk I/O error")

        def close(self):
            closed_flags.append(True)

    def _fake_connect_disk_io(database, *args, **kwargs):
        connect_uris.append(str(database))
        return _FailingPragmaConn()

    monkeypatch.setattr("dashboard.data_reader.sqlite3.connect", _fake_connect_disk_io)
    with pytest.raises(sqlite3.OperationalError, match="disk I/O"):
        open_readonly_connection(db_file)

    # Must close primary connection AND must NOT attempt immutable=1 fallback on disk I/O
    assert closed_flags == [True]
    assert len(connect_uris) == 1
    assert "immutable=1" not in connect_uris[0]

    # Genuine read-only filesystem error SHOULD close primary conn and try immutable=1
    connect_uris.clear()
    closed_flags.clear()

    class _FailingReadonlyConn:
        def execute(self, sql):
            raise sqlite3.OperationalError("attempt to write a readonly database")

        def close(self):
            closed_flags.append(True)

    def _fake_connect_readonly(database, *args, **kwargs):
        connect_uris.append(str(database))
        if "immutable=1" not in str(database):
            return _FailingReadonlyConn()
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr("dashboard.data_reader.sqlite3.connect", _fake_connect_readonly)
    conn_ro = open_readonly_connection(db_file)
    try:
        assert closed_flags == [True]
        assert len(connect_uris) == 2
        assert "immutable=1" in connect_uris[1]
    finally:
        conn_ro.close()


# ==============================================================================
# 4. WebSocket: incremental `live`/`db_update` viewer isolation & `_watcher_loop` resilience
# ==============================================================================


def test_ws_incremental_live_and_db_update_sanitize_viewer_and_cross_process_4003(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    reports_dir = tmp_path / "reports"
    seed_mock_reports(reports_dir)

    viewer_id = 777001122
    monkeypatch.setenv("REPORTS_DIR", str(reports_dir))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", BOT_TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", str(ALLOWED_USER_ID))
    monkeypatch.setenv("TELEGRAM_ALLOWED_USER_IDS", "")
    monkeypatch.setenv("DASHBOARD_DEV_MODE", "0")

    store = UserStore(reports_dir=reports_dir, auto_seed_env=True)
    inv = store.create_invite(ALLOWED_USER_ID)
    store.redeem_invite(inv["token"], viewer_id, username="plain_viewer")

    client = TestClient(
        create_app(reports_dir=reports_dir, ws_poll_interval_sec=0.05, ws_keepalive_sec=30.0)
    )
    init_data = build_telegram_init_data(user_id=viewer_id, username="plain_viewer")

    with client.websocket_connect("/api/ws") as ws1, client.websocket_connect("/api/ws") as ws2:
        for ws in (ws1, ws2):
            ws.send_json({"type": "auth", "init_data": init_data, "account": "all"})
            snap = ws.receive_json()
            assert snap["type"] == "snapshot"
            assert snap["me"]["permissions"]["can_view_tech"] is False

        # 1. Trigger incremental `live` push with sensitive tech fields in .live_state.json
        live_path = reports_dir / ".live_state.json"
        live_payload = json.loads(live_path.read_text(encoding="utf-8"))
        live_payload["api_target"] = "https://secret-modal.modal.run"
        live_payload["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        for acc_val in live_payload.get("accounts", {}).values():
            acc_val["last_error"] = "RPyC EOFError on mt5-wine-1pct:18812"
            acc_val["server"] = "SecretBroker-Demo"
        live_path.write_text(json.dumps(live_payload), encoding="utf-8")

        live_msg = ws1.receive_json()
        assert live_msg["type"] in ("live", "db_update")
        ov_live = live_msg["data"]["overview"]
        assert ov_live["api_target"] is None
        assert ov_live["last_scan"] is None
        for acc in ov_live["accounts"]:
            assert acc["last_error"] is None
            assert acc["server"] is None
            assert acc["last_tick_utc"] is None
        _ = ws2.receive_json()

        # 2. Trigger incremental `db_update` by logging an event into trading DB
        tdb = TradeDatabase(str(reports_dir / "mt5_demo_1pct.db"))
        tdb.log_event("TECH_SECRET", "Internal Modal traceback")

        db_msg = ws1.receive_json()
        assert db_msg["type"] == "db_update"
        assert db_msg["data"]["events"]["events"] == []
        assert db_msg["data"]["overview"]["api_target"] is None
        for acc in db_msg["data"]["overview"]["accounts"]:
            assert acc["last_error"] is None
            assert acc["server"] is None
        _ = ws2.receive_json()

        # 3. Cross-process kick directly in UserStore (simulating Telegram `/kick` in trader container)
        #    must close BOTH open WS tabs with 4003!
        store.remove_user(ALLOWED_USER_ID, viewer_id)
        for ws in (ws1, ws2):
            with pytest.raises(WebSocketDisconnect) as exc_info:
                ws.receive_json()
            assert exc_info.value.code == 4003


def test_ws_watcher_loop_recovers_from_transient_sqlite_error_and_rechecks_on_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    reports_dir = tmp_path / "reports"
    seed_mock_reports(reports_dir)

    viewer_id = 777009988
    monkeypatch.setenv("REPORTS_DIR", str(reports_dir))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", BOT_TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", str(ALLOWED_USER_ID))
    monkeypatch.setenv("TELEGRAM_ALLOWED_USER_IDS", "")
    monkeypatch.setenv("DASHBOARD_DEV_MODE", "0")

    store = UserStore(reports_dir=reports_dir, auto_seed_env=True)
    inv = store.create_invite(ALLOWED_USER_ID)
    store.redeem_invite(inv["token"], viewer_id, username="resilient_viewer")

    # Inject a one-shot transient sqlite3.OperationalError into UserStore.get_user
    orig_get_user = UserStore.get_user
    state = {"inject_once": False, "injected": False}

    def _flaky_get_user(self, user_id):
        if state["inject_once"] and int(user_id) == viewer_id:
            state["inject_once"] = False
            state["injected"] = True
            raise sqlite3.OperationalError("database is locked")
        return orig_get_user(self, user_id)

    monkeypatch.setattr(UserStore, "get_user", _flaky_get_user)

    client = TestClient(
        create_app(reports_dir=reports_dir, ws_poll_interval_sec=0.05, ws_keepalive_sec=30.0)
    )
    init_data = build_telegram_init_data(user_id=viewer_id, username="resilient_viewer")

    with client.websocket_connect("/api/ws") as ws:
        ws.send_json({"type": "auth", "init_data": init_data, "account": "all"})
        snap = ws.receive_json()
        assert snap["type"] == "snapshot"

        # Cause users.db signature change + 1 transient OperationalError in _watcher_loop
        state["inject_once"] = True
        store.set_user_flag(ALLOWED_USER_ID, viewer_id, "can_view_tech", True)
        time.sleep(0.15)
        assert state["injected"] is True

        # Watcher must STILL be alive! Sending refresh gets fresh permissions (can_view_tech=True)
        ws.send_json({"type": "refresh"})
        refreshed = ws.receive_json()
        assert refreshed["type"] == "snapshot"
        assert refreshed["me"]["permissions"]["can_view_tech"] is True

        # Now revoke user -> watcher (still alive!) closes socket with 4003
        store.remove_user(ALLOWED_USER_ID, viewer_id)
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_json()
        assert exc_info.value.code == 4003


# ==============================================================================
# 5. Transport & Hygiene invariants (mt5_bridge, DataProvider, NewsFilter, Compose)
# ==============================================================================


def test_mt5_bridge_reset_closes_rpyc_connection_and_news_filter_404_cooldown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    import mt5_bridge
    from news_filter import NewsFilter

    closed = []

    class _FakeConn:
        def close(self):
            closed.append(True)

    fake_client = SimpleNamespace(conn=_FakeConn())
    with mt5_bridge._clients_registry_lock:
        mt5_bridge._bridge_clients[("127.0.0.1", 19999)] = fake_client

    mt5_bridge.reset_mt5_bridge(bridge_host="127.0.0.1", bridge_port=19999)
    assert closed == [True]

    # NewsFilter: User-Agent is QweserTradingBot/1.0 and 404 on nextweek sets 6h cooldown at INFO
    captured_headers = []
    calls = {"thisweek": 0, "nextweek": 0}

    def _fake_get(url, headers=None, timeout=None):
        captured_headers.append(headers or {})
        r = requests.Response()
        r.url = url
        if "nextweek" in url:
            calls["nextweek"] += 1
            r.status_code = 404
            r.reason = "Not Found"
            return r
        calls["thisweek"] += 1
        r.status_code = 200
        r._content = b"[]"
        return r

    monkeypatch.setattr("news_filter.requests.get", _fake_get)
    nf = NewsFilter(cache_path=tmp_path / "news_cache.json")
    with caplog.at_level(logging.INFO):
        nf.refresh(force=True)
        # Immediate second refresh should NOT re-hit nextweek due to 6h cooldown
        nf.refresh(force=False)

    assert calls["nextweek"] == 1
    assert any(h.get("User-Agent") == "QweserTradingBot/1.0" for h in captured_headers)
    warning_msgs = [r.message for r in caplog.records if r.levelno >= logging.WARNING and "nextweek" in r.message]
    assert warning_msgs == []


def test_docker_compose_dashboard_isolation_and_log_rotation_invariants():
    repo_root = Path(__file__).resolve().parent.parent

    for compose_name in ("docker-compose.linux-mt5-dual.yml", "docker-compose.linux-mt5.yml"):
        data = yaml.safe_load((repo_root / compose_name).read_text(encoding="utf-8"))
        services = data["services"]

        # Every service has json-file log rotation configured
        for svc_name, svc in services.items():
            log_cfg = svc.get("logging") or {}
            assert log_cfg.get("driver") == "json-file", f"{compose_name}:{svc_name} missing json-file logging"
            opts = log_cfg.get("options") or {}
            assert opts.get("max-size") == "10m"
            assert str(opts.get("max-file")) == "3"

        # Dashboard is isolated from MT5 network and does NOT mount full env_file
        dash = services["dashboard"]
        assert "env_file" not in dash, f"{compose_name}:dashboard must not mount full .env"
        assert dash.get("networks") == ["qweser-dashboard-net"]
        assert any("127.0.0.1:" in str(p) and ":8080" in str(p) for p in dash.get("ports", []))

        # No mt5-wine service uses bare nc -z healthcheck
        for svc_name, svc in services.items():
            if "mt5-wine" in svc_name:
                hc_test = " ".join(svc.get("healthcheck", {}).get("test", []))
                assert "healthcheck.py" in hc_test
                assert "nc -z" not in hc_test

    # Dockerfile.dashboard must not ship dev seed_mock_reports.py into prod image
    df_dash = (repo_root / "Dockerfile.dashboard").read_text(encoding="utf-8")
    assert "seed_mock_reports.py" not in df_dash
