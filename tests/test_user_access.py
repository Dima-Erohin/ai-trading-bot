"""
Comprehensive TDD suite for Kronos Multi-User RBAC, Invite Links, Granular Flags,
and Viewer Technical Information Isolation (`user_store.py` + `telegram_bot.py`).
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from broker import PaperBroker
from storage import TradeDatabase
from telegram_bot import TelegramController
from user_store import (
    DEFAULT_BOT_COMMANDS,
    ROLE_ADMIN,
    ROLE_SUPER_ADMIN,
    ROLE_VIEWER,
    InviteError,
    NotFoundError,
    PermissionDeniedError,
    UserStore,
    build_telegram_commands_for_user,
    get_effective_permissions,
)

SUPER_ADMIN_ID = 100001
ADMIN_ID = 200002
ADMIN_2_ID = 200003
VIEWER_ID = 300003
VIEWER_2_ID = 300004
STRANGER_ID = 999999


# ---------------------------------------------------------------------------
# 1. UserStore: Schema, WAL, Auto-Seeding, Invite Lifecycle & RBAC Matrix
# ---------------------------------------------------------------------------

def test_user_store_wal_busy_timeout_and_auto_seed_super_admin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TELEGRAM_CHAT_ID", str(SUPER_ADMIN_ID))
    db_path = tmp_path / "users.db"
    store = UserStore(db_path=db_path)

    conn = sqlite3.connect(str(db_path))
    try:
        jm = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(jm).lower() == "wal"
    finally:
        conn.close()

    with store._connect() as c:
        assert int(c.execute("PRAGMA busy_timeout;").fetchone()[0]) == 5000

    sa = store.get_user(SUPER_ADMIN_ID)
    assert sa is not None
    assert sa["role"] == ROLE_SUPER_ADMIN
    assert sa["permissions"] == {
        "can_invite": True,
        "can_pause": True,
        "can_close_all": True,
        "can_view_tech": True,
        "can_manage_users": True,
        "can_manage_admins": True,
    }


def test_user_store_invite_lifecycle_redeem_reuse_expired_revoked_and_existing_user(tmp_path: Path):
    store = UserStore(db_path=tmp_path / "users.db", super_admin_id=SUPER_ADMIN_ID, auto_seed_env=False)
    t0 = datetime(2026, 12, 28, 10, 0, 0, tzinfo=timezone.utc)

    # 1. Create invite (24h TTL)
    inv = store.create_invite(SUPER_ADMIN_ID, ttl_hours=24, now_utc=t0)
    assert len(inv["token"]) >= 16
    assert inv["created_by"] == SUPER_ADMIN_ID
    assert inv["used_by"] is None
    assert inv["revoked"] is False

    # 2. Redeem by new user -> creates viewer with all flags False
    res = store.redeem_invite(
        token=inv["token"],
        user_id=VIEWER_ID,
        username="friend_one",
        first_name="Alex",
        now_utc=t0 + timedelta(hours=1),
    )
    assert res["ok"] is True
    assert res["status"] == "redeemed"
    viewer = res["user"]
    assert viewer["user_id"] == VIEWER_ID
    assert viewer["role"] == ROLE_VIEWER
    assert viewer["username"] == "friend_one"
    assert viewer["first_name"] == "Alex"
    assert viewer["invited_by"] == SUPER_ADMIN_ID
    assert viewer["permissions"] == {
        "can_invite": False,
        "can_pause": False,
        "can_close_all": False,
        "can_view_tech": False,
        "can_manage_users": False,
        "can_manage_admins": False,
    }

    # 3. Reuse of already-used token by another stranger -> rejected
    reuse = store.redeem_invite(
        token=inv["token"],
        user_id=VIEWER_2_ID,
        username="stranger2",
        first_name="Bob",
        now_utc=t0 + timedelta(hours=2),
    )
    assert reuse["ok"] is False
    assert reuse["status"] == "already_used"
    assert store.get_user(VIEWER_2_ID) is None

    # 4. Already-registered user clicking a fresh valid invite -> does NOT consume token!
    inv2 = store.create_invite(SUPER_ADMIN_ID, ttl_hours=24, now_utc=t0)
    already = store.redeem_invite(
        token=inv2["token"],
        user_id=VIEWER_ID,
        username="friend_one_upd",
        first_name="Alex",
        now_utc=t0 + timedelta(hours=2),
    )
    assert already["ok"] is True
    assert already["status"] == "already_registered"
    assert store.get_invite(inv2["token"])["used_by"] is None

    # 5. Revoked invite -> rejected
    store.revoke_invite(SUPER_ADMIN_ID, inv2["token"])
    revoked_res = store.redeem_invite(
        token=inv2["token"],
        user_id=VIEWER_2_ID,
        now_utc=t0 + timedelta(hours=3),
    )
    assert revoked_res["ok"] is False
    assert revoked_res["status"] == "revoked"

    # 6. Expired invite -> rejected
    inv3 = store.create_invite(SUPER_ADMIN_ID, ttl_hours=2, now_utc=t0)
    expired_res = store.redeem_invite(
        token=inv3["token"],
        user_id=VIEWER_2_ID,
        now_utc=t0 + timedelta(hours=3),
    )
    assert expired_res["ok"] is False
    assert expired_res["status"] == "expired"

    # 7. Non-existent token -> rejected
    missing_res = store.redeem_invite(token="does-not-exist", user_id=VIEWER_2_ID, now_utc=t0)
    assert missing_res["ok"] is False
    assert missing_res["status"] == "not_found"

    # 8. Viewer without can_invite cannot create invites
    with pytest.raises(PermissionDeniedError):
        store.create_invite(VIEWER_ID)


def test_user_store_rbac_hierarchy_and_super_admin_immutability(tmp_path: Path):
    store = UserStore(db_path=tmp_path / "users.db", super_admin_id=SUPER_ADMIN_ID, auto_seed_env=False)

    # Onboard 3 viewers
    for uid, uname in ((ADMIN_ID, "adm1"), (ADMIN_2_ID, "adm2"), (VIEWER_ID, "usr1")):
        inv = store.create_invite(SUPER_ADMIN_ID)
        assert store.redeem_invite(inv["token"], uid, username=uname)["status"] == "redeemed"

    # Only super_admin can promote to admin
    with pytest.raises(PermissionDeniedError):
        store.set_user_role(VIEWER_ID, ADMIN_ID, ROLE_ADMIN)

    adm1 = store.set_user_role(SUPER_ADMIN_ID, ADMIN_ID, ROLE_ADMIN)
    adm2 = store.set_user_role(SUPER_ADMIN_ID, ADMIN_2_ID, ROLE_ADMIN)
    assert adm1["role"] == ROLE_ADMIN
    assert adm1["permissions"] == {
        "can_invite": True,
        "can_pause": True,
        "can_close_all": True,
        "can_view_tech": True,
        "can_manage_users": True,
        "can_manage_admins": False,
    }
    assert adm2["role"] == ROLE_ADMIN

    # Admin CAN toggle granular flags on viewer
    updated_v = store.set_user_flag(ADMIN_ID, VIEWER_ID, "can_invite", True)
    assert updated_v["permissions"]["can_invite"] is True
    assert updated_v["permissions"]["can_view_tech"] is False
    assert updated_v["permissions"]["can_manage_users"] is False

    # Viewer WITH can_invite can now create & revoke their own invite, but NOT revoke admin's invite
    v_inv = store.create_invite(VIEWER_ID)
    a_inv = store.create_invite(ADMIN_ID)
    with pytest.raises(PermissionDeniedError):
        store.revoke_invite(VIEWER_ID, a_inv["token"])
    assert store.revoke_invite(VIEWER_ID, v_inv["token"])["revoked"] is True

    # Admin CANNOT modify flags of another admin or super_admin
    with pytest.raises(PermissionDeniedError):
        store.set_user_flag(ADMIN_ID, ADMIN_2_ID, "can_view_tech", False)
    with pytest.raises(PermissionDeniedError):
        store.set_user_flag(ADMIN_ID, SUPER_ADMIN_ID, "can_view_tech", False)

    # Even super_admin CANNOT modify flags of admin or super_admin
    with pytest.raises(PermissionDeniedError):
        store.set_user_flag(SUPER_ADMIN_ID, ADMIN_ID, "can_pause", False)
    with pytest.raises(PermissionDeniedError):
        store.set_user_flag(SUPER_ADMIN_ID, SUPER_ADMIN_ID, "can_pause", False)

    # Admin CANNOT promote/demote anyone
    with pytest.raises(PermissionDeniedError):
        store.set_user_role(ADMIN_ID, VIEWER_ID, ROLE_ADMIN)
    with pytest.raises(PermissionDeniedError):
        store.set_user_role(ADMIN_ID, ADMIN_2_ID, ROLE_VIEWER)

    # Super admin CANNOT be demoted or removed by anyone
    with pytest.raises(PermissionDeniedError):
        store.set_user_role(SUPER_ADMIN_ID, SUPER_ADMIN_ID, ROLE_VIEWER)
    with pytest.raises(PermissionDeniedError):
        store.remove_user(ADMIN_ID, SUPER_ADMIN_ID)
    with pytest.raises(PermissionDeniedError):
        store.remove_user(SUPER_ADMIN_ID, SUPER_ADMIN_ID)

    # Admin CANNOT remove another admin, CAN remove viewer
    with pytest.raises(PermissionDeniedError):
        store.remove_user(ADMIN_ID, ADMIN_2_ID)
    removed_v = store.remove_user(ADMIN_ID, VIEWER_ID)
    assert removed_v["user_id"] == VIEWER_ID
    assert store.get_user(VIEWER_ID) is None

    # Super admin CAN demote and remove admin
    demoted = store.set_user_role(SUPER_ADMIN_ID, ADMIN_2_ID, ROLE_VIEWER)
    assert demoted["role"] == ROLE_VIEWER
    assert demoted["permissions"]["can_view_tech"] is False  # stored flags remained 0
    removed_a = store.remove_user(SUPER_ADMIN_ID, ADMIN_ID)
    assert removed_a["user_id"] == ADMIN_ID
    assert store.get_user(ADMIN_ID) is None

    # Removing missing user raises NotFoundError
    with pytest.raises(NotFoundError):
        store.remove_user(SUPER_ADMIN_ID, 777777)


# ---------------------------------------------------------------------------
# 2. TelegramController: Invites, RBAC Commands, Tech Isolation & Menus
# ---------------------------------------------------------------------------

def _make_telegram_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db = TradeDatabase(tmp_path / "mt5_demo_1pct.db", initial_balance=10000.0, account_profile="demo_1pct")
    broker = PaperBroker(db=db, quote_provider=lambda syms: {"EURUSD=X": {"bid": 1.1050, "ask": 1.1052}})
    store = UserStore(db_path=tmp_path / "users.db", super_admin_id=SUPER_ADMIN_ID, auto_seed_env=False)

    paused_state = {"paused": False, "closed_all": False}

    class _MiniTM:
        def __init__(self):
            self.broker = broker

        def get_status(self):
            return {
                "balance": 10000.0,
                "equity": 10125.0,
                "daily_pnl": 125.0,
                "paused": paused_state["paused"],
                "kill_switch": False,
                "open_positions_count": 1,
                "pending_orders_count": 0,
            }

        def pause(self, reason=""):
            paused_state["paused"] = True

        def resume(self, reset_daily_counters=False):
            paused_state["paused"] = False

        def emergency_close_all(self):
            paused_state["closed_all"] = True
            paused_state["paused"] = True
            return {"closed_positions": 1, "cancelled_orders": 0, "errors": 0}

    tg = TelegramController(
        bot_token="12345:TEST_SECRET_TOKEN",
        chat_id=str(SUPER_ADMIN_ID),
        db=db,
        trade_manager=_MiniTM(),
        user_store=store,
        dashboard_url="https://dash.kronos.test",
        bot_username="kronos_test_bot",
        get_next_scan_fn=lambda: datetime(2026, 12, 29, 0, 0, 15, tzinfo=timezone.utc),
        get_health_fn=lambda: {
            "broker_type": "mt5",
            "ai_mode": "Modal L4 (https://modal.secret.endpoint/scan)",
            "uptime_minutes": 120,
            "scan_hours_utc": [0, 6, 8],
            "last_scan_slot": "2026-12-28 08",
            "last_tick_ok_utc": "2026-12-28 10:00:00 UTC",
            "last_scan_ok_utc": "2026-12-28 08:00:25 UTC",
            "last_error": "RPyC EOFError on bridge 18812",
        },
        get_live_state_fn=lambda: {
            "accounts": {
                "demo_1pct": {
                    "status": "degraded",
                    "balance": 10000.0,
                    "equity": 10125.0,
                    "floating_pnl": 125.0,
                    "last_tick_utc": datetime.now(timezone.utc).isoformat(),
                    "open_positions": [{"symbol": "EUR/USD"}],
                }
            },
            "last_scan": {
                "timestamp_utc": "2026-12-28T08:00:25+00:00",
                "source": "modal",
                "status": "ok",
                "orders_opened": 1,
            },
        },
    )

    api_calls: List[Dict[str, Any]] = []

    class _OkResp:
        ok = True
        status_code = 200
        text = '{"ok": true}'

        def json(self):
            return {"ok": True, "result": {"username": "kronos_test_bot"}}

    def _fake_post(url, json=None, timeout=None):
        api_calls.append({"method": url.rsplit("/", 1)[-1], "json": json})
        return _OkResp()

    def _fake_get(url, timeout=None):
        api_calls.append({"method": url.rsplit("/", 1)[-1], "json": None})
        return _OkResp()

    monkeypatch.setattr(tg._send_session, "post", _fake_post)
    monkeypatch.setattr(tg._send_session, "get", _fake_get)
    return tg, store, db, api_calls, paused_state


def test_telegram_stranger_blocked_and_invite_onboarding_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tg, store, db, api_calls, _ = _make_telegram_fixture(tmp_path, monkeypatch)
    try:
        # 1. Stranger sending command or plain text gets invite-only refusal
        r_cmd, markup_cmd = tg.handle_incoming_message("/status", chat_id=STRANGER_ID, user_id=STRANGER_ID)
        assert r_cmd is not None and "приглашен" in r_cmd.lower()
        assert "10,000" not in r_cmd and "Modal" not in r_cmd
        assert markup_cmd is None

        r_txt, _ = tg.handle_incoming_message("привет бот", chat_id=STRANGER_ID, user_id=STRANGER_ID)
        assert r_txt is not None and "приглашен" in r_txt.lower()

        # 2. Super admin creates invite via /invite
        inv_reply = tg.handle_command("/invite", chat_id=SUPER_ADMIN_ID, user_id=SUPER_ADMIN_ID)
        assert inv_reply is not None
        assert "https://t.me/kronos_test_bot?start=inv_" in inv_reply
        token = inv_reply.split("start=inv_")[1].split("<")[0].strip()

        api_calls.clear()

        # 3. Stranger joins via /start inv_<token>
        welcome, welcome_markup = tg.handle_incoming_message(
            f"/start inv_{token}",
            chat_id=VIEWER_ID,
            user_id=VIEWER_ID,
            username="new_friend",
            first_name="Ivan",
        )
        assert welcome is not None
        assert "добро пожаловать" in welcome.lower()
        assert "modal" not in welcome.lower() and "rpyc" not in welcome.lower()
        assert welcome_markup is not None
        assert welcome_markup["inline_keyboard"][0][0]["web_app"]["url"] == "https://dash.kronos.test"

        # Personal BotCommandScopeChat menu synced for viewer (only 5 viewer commands!)
        cmd_calls = [c for c in api_calls if c["method"] == "setMyCommands"]
        assert len(cmd_calls) == 1
        assert cmd_calls[0]["json"]["scope"] == {"type": "chat", "chat_id": VIEWER_ID}
        viewer_cmds = [c["command"] for c in cmd_calls[0]["json"]["commands"]]
        assert viewer_cmds == ["status", "positions", "history", "stats", "help"]

        # Super admin received notification that Ivan (@new_friend) joined as viewer
        notify_calls = [c for c in api_calls if c["method"] == "sendMessage" and str(c["json"]["chat_id"]) == str(SUPER_ADMIN_ID)]
        assert len(notify_calls) == 1
        assert "Ivan" in notify_calls[0]["json"]["text"]
        assert "@new_friend" in notify_calls[0]["json"]["text"]
        assert "viewer" in notify_calls[0]["json"]["text"]
    finally:
        db.close()


def test_telegram_viewer_clean_status_help_and_command_permission_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    tg, store, db, api_calls, paused_state = _make_telegram_fixture(tmp_path, monkeypatch)
    try:
        inv = store.create_invite(SUPER_ADMIN_ID)
        store.redeem_invite(inv["token"], VIEWER_ID, username="viewer1", first_name="Max")

        # 1. Clean /status for viewer: NO modal, NO tick, NO bridge/degraded, NO RPyC/errors
        v_status = tg.handle_command("/status", chat_id=VIEWER_ID, user_id=VIEWER_ID)
        assert v_status is not None
        assert "10,000.00" in v_status
        assert "10,125.00" in v_status
        assert "+125.00" in v_status
        assert "Торговля активна" in v_status
        for forbidden in ("modal", "тик", "tick", "мост", "degraded", "rpyc", "eof", "http"):
            assert forbidden not in v_status.lower()

        # 2. Super admin /status DOES include tech details
        sa_status = tg.handle_command("/status", chat_id=SUPER_ADMIN_ID, user_id=SUPER_ADMIN_ID)
        assert sa_status is not None
        assert "degraded" in sa_status.lower()
        assert "modal" in sa_status.lower()

        # 3. Viewer /help shows ONLY permitted commands
        v_help = tg.handle_command("/help", chat_id=VIEWER_ID, user_id=VIEWER_ID)
        assert v_help is not None
        for allowed_cmd in ("/status", "/positions", "/history", "/stats", "/help"):
            assert allowed_cmd in v_help
        for blocked_cmd in ("/health", "/pause", "/resume", "/close_all", "/invite", "/users", "/flag", "/kick", "/promote", "/demote"):
            assert blocked_cmd not in v_help

        # 4. Viewer blocked from protected commands
        for cmd in (
            "/health",
            "/pause",
            "/resume",
            "/close_all",
            "/invite",
            "/users",
            f"/flag {VIEWER_ID} can_pause on",
            f"/kick {SUPER_ADMIN_ID}",
            f"/promote {VIEWER_ID}",
            f"/demote {SUPER_ADMIN_ID}",
        ):
            reply = tg.handle_command(cmd, chat_id=VIEWER_ID, user_id=VIEWER_ID)
            assert reply is not None
            assert "недостаточно прав" in reply.lower(), f"{cmd} should be denied, got: {reply}"
        assert paused_state["paused"] is False
        assert paused_state["closed_all"] is False

        # 5. Super admin grants can_pause via /flag -> viewer menu updated & /pause works
        api_calls.clear()
        flag_res = tg.handle_command(
            f"/flag {VIEWER_ID} can_pause on",
            chat_id=SUPER_ADMIN_ID,
            user_id=SUPER_ADMIN_ID,
        )
        assert flag_res is not None and "включён" in flag_res.lower()
        assert any(
            c["method"] == "setMyCommands"
            and c["json"]["scope"] == {"type": "chat", "chat_id": VIEWER_ID}
            and "pause" in [x["command"] for x in c["json"]["commands"]]
            for c in api_calls
        )
        pause_res = tg.handle_command("/pause", chat_id=VIEWER_ID, user_id=VIEWER_ID)
        assert pause_res is not None and "паузу" in pause_res.lower()
        assert paused_state["paused"] is True

        # Now viewer /status shows "На паузе" cleanly
        v_status_paused = tg.handle_command("/status", chat_id=VIEWER_ID, user_id=VIEWER_ID)
        assert v_status_paused is not None and "На паузе" in v_status_paused

        # 6. /promote and /demote work ONLY for super_admin
        prom = tg.handle_command(f"/promote {VIEWER_ID}", chat_id=SUPER_ADMIN_ID, user_id=SUPER_ADMIN_ID)
        assert prom is not None and "admin" in prom.lower()
        assert store.get_user(VIEWER_ID)["role"] == ROLE_ADMIN

        # Admin can run /health and /users, but NOT /promote or /demote
        assert "Диагностика" in (tg.handle_command("/health", chat_id=VIEWER_ID, user_id=VIEWER_ID) or "")
        assert "Пользователи" in (tg.handle_command("/users", chat_id=VIEWER_ID, user_id=VIEWER_ID) or "")
        assert "недостаточно прав" in (tg.handle_command(f"/demote {SUPER_ADMIN_ID}", chat_id=VIEWER_ID, user_id=VIEWER_ID) or "").lower()

        # Super admin demotes and kicks viewer -> deleteMyCommands called & notice sent
        dem = tg.handle_command(f"/demote {VIEWER_ID}", chat_id=SUPER_ADMIN_ID, user_id=SUPER_ADMIN_ID)
        assert dem is not None and "сняты" in dem.lower()
        api_calls.clear()
        kick = tg.handle_command(f"/kick {VIEWER_ID}", chat_id=SUPER_ADMIN_ID, user_id=SUPER_ADMIN_ID)
        assert kick is not None and "удалён" in kick.lower()
        assert store.get_user(VIEWER_ID) is None
        assert any(
            c["method"] == "deleteMyCommands"
            and c["json"]["scope"] == {"type": "chat", "chat_id": VIEWER_ID}
            for c in api_calls
        )
        assert any(
            c["method"] == "sendMessage"
            and str(c["json"]["chat_id"]) == str(VIEWER_ID)
            and "закрыт" in c["json"]["text"].lower()
            for c in api_calls
        )
    finally:
        db.close()


def test_telegram_tech_broadcasts_never_sent_to_plain_viewer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    tg, store, db, api_calls, _ = _make_telegram_fixture(tmp_path, monkeypatch)
    try:
        # Onboard plain viewer (can_view_tech=False) and viewer2 with can_view_tech=True
        inv1 = store.create_invite(SUPER_ADMIN_ID)
        store.redeem_invite(inv1["token"], VIEWER_ID, username="plain_viewer")
        inv2 = store.create_invite(SUPER_ADMIN_ID)
        store.redeem_invite(inv2["token"], VIEWER_2_ID, username="tech_viewer")
        store.set_user_flag(SUPER_ADMIN_ID, VIEWER_2_ID, "can_view_tech", True)

        api_calls.clear()

        # Startup/bridge tech message & error alert
        tg.send_tech_message("🚀 Kronos started Modal L4 https://modal.example tick=60s")
        tg.send_error_alert(component="AI-Scan", error="RPyC timeout", cooldown_sec=0.0)
        tg.send_event_alert({"type": "ORDER_ERROR", "symbol": "EUR/USD", "reason": "10018"})

        sent_chats = {str(c["json"]["chat_id"]) for c in api_calls if c["method"] == "sendMessage"}
        assert str(SUPER_ADMIN_ID) in sent_chats
        assert str(VIEWER_2_ID) in sent_chats
        assert str(VIEWER_ID) not in sent_chats
    finally:
        db.close()
