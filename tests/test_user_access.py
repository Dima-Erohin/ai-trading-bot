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
        "can_view_account": True,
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
        "can_view_account": False,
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
        "can_view_account": True,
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
        assert viewer_cmds == ["start", "status", "positions", "history", "stats", "help"]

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

        # 1. Clean /status for viewer with default can_view_account=False:
        #    signal-only mode (NO balances/$, NO lots, NO modal/tick/bridge/rpyc)
        v_status_sig = tg.handle_command("/status", chat_id=VIEWER_ID, user_id=VIEWER_ID)
        assert v_status_sig is not None
        assert "Активен" in v_status_sig
        assert "$" not in v_status_sig
        assert "10,000" not in v_status_sig
        assert "10,125" not in v_status_sig
        for forbidden in ("modal", "тик", "tick", "мост", "degraded", "rpyc", "eof", "http"):
            assert forbidden not in v_status_sig.lower()

        # Grant can_view_account via alias `account` -> viewer sees clean account summary, still NO tech details
        flag_acc_res = tg.handle_command(
            f"/flag {VIEWER_ID} account on",
            chat_id=SUPER_ADMIN_ID,
            user_id=SUPER_ADMIN_ID,
        )
        assert flag_acc_res is not None and "can_view_account" in flag_acc_res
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
        for allowed_cmd in ("/start", "/status", "/positions", "/history", "/stats", "/help"):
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


# ---------------------------------------------------------------------------
# 3. /start Welcome Flow & Access Requests with Anti-Spam Cooldown / 24h Block
# ---------------------------------------------------------------------------

def test_user_store_access_requests_cooldown_block_reset_and_invite_cleanup(tmp_path: Path):
    store = UserStore(db_path=tmp_path / "users.db", super_admin_id=SUPER_ADMIN_ID, auto_seed_env=False)
    inv_adm = store.create_invite(SUPER_ADMIN_ID)
    store.redeem_invite(inv_adm["token"], ADMIN_ID, username="admin_one", first_name="Admin")
    store.set_user_role(SUPER_ADMIN_ID, ADMIN_ID, ROLE_ADMIN)

    guest_id = 505001
    t0 = datetime(2026, 12, 28, 12, 0, 0, tzinfo=timezone.utc)

    # Already registered user -> already_member
    assert store.create_access_request(SUPER_ADMIN_ID, now_utc=t0)["status"] == "already_member"

    # Attempt 1: created, rejection_count=0, no block button
    r1 = store.create_access_request(guest_id, username="guest1", first_name="Guest", now_utc=t0)
    assert r1["ok"] is True
    assert r1["status"] == "created"
    assert r1["rejection_count"] == 0
    assert r1["attempt_number"] == 1
    assert r1["show_block_button"] is False

    # Duplicate while pending -> already_pending
    r1_dup = store.create_access_request(guest_id, now_utc=t0 + timedelta(seconds=10))
    assert r1_dup["ok"] is False
    assert r1_dup["status"] == "already_pending"

    # Reject #1 -> 60s cooldown
    rej1 = store.reject_access_request(ADMIN_ID, guest_id, cooldown_sec=60, now_utc=t0 + timedelta(seconds=15))
    assert rej1["ok"] is True
    assert rej1["rejection_count"] == 1

    # Inside 60s cooldown -> cooldown with retry_after_sec
    cd = store.create_access_request(guest_id, now_utc=t0 + timedelta(seconds=45))
    assert cd["ok"] is False
    assert cd["status"] == "cooldown"
    assert 25 <= cd["retry_after_sec"] <= 35

    # Attempt 2 after 60s -> created, rejection_count=1, still no block button
    t2 = t0 + timedelta(seconds=80)
    r2 = store.create_access_request(guest_id, now_utc=t2)
    assert r2["ok"] is True
    assert r2["rejection_count"] == 1
    assert r2["attempt_number"] == 2
    assert r2["show_block_button"] is False

    rej2 = store.reject_access_request(ADMIN_ID, guest_id, cooldown_sec=60, now_utc=t2 + timedelta(seconds=5))
    assert rej2["rejection_count"] == 2

    # Attempt 3 after 60s -> show_block_button is True!
    t3 = t2 + timedelta(seconds=70)
    r3 = store.create_access_request(guest_id, now_utc=t3)
    assert r3["ok"] is True
    assert r3["rejection_count"] == 2
    assert r3["attempt_number"] == 3
    assert r3["show_block_button"] is True

    # Block for 24h
    blk = store.block_access_request(SUPER_ADMIN_ID, guest_id, block_hours=24, now_utc=t3 + timedelta(seconds=5))
    assert blk["ok"] is True
    assert blk["status"] == "blocked"

    # Attempt during 24h block -> blocked
    during_blk = store.create_access_request(guest_id, now_utc=t3 + timedelta(hours=12))
    assert during_blk["ok"] is False
    assert during_blk["status"] == "blocked"
    assert during_blk["retry_after_sec"] > 3600

    # After 24h block expires -> counters reset cleanly (rejection_count=0, no block button)
    t_after_blk = t3 + timedelta(hours=25)
    r_reset = store.create_access_request(guest_id, now_utc=t_after_blk)
    assert r_reset["ok"] is True
    assert r_reset["rejection_count"] == 0
    assert r_reset["attempt_number"] == 1
    assert r_reset["show_block_button"] is False

    # Redeeming an invite clears the pending access_request to approved
    inv_guest = store.create_invite(SUPER_ADMIN_ID, now_utc=t_after_blk)
    redeemed = store.redeem_invite(inv_guest["token"], guest_id, username="guest1", now_utc=t_after_blk)
    assert redeemed["status"] == "redeemed"
    req_after_inv = store.get_access_request(guest_id)
    assert req_after_inv is not None
    assert req_after_inv["status"] == "approved"
    assert req_after_inv["rejection_count"] == 0


def test_telegram_start_welcome_for_authorized_guest_and_invite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    tg, store, db, api_calls, _ = _make_telegram_fixture(tmp_path, monkeypatch)
    try:
        # 1. Authorized super_admin /start -> concise product welcome + /help + WebApp button + command sync
        api_calls.clear()
        sa_reply, sa_markup = tg.handle_incoming_message("/start", chat_id=SUPER_ADMIN_ID, user_id=SUPER_ADMIN_ID)
        assert sa_reply is not None
        assert "Qweser" in sa_reply
        assert "/help" in sa_reply
        assert "/promote" not in sa_reply and "/positions" not in sa_reply
        for forbidden in ("modal", "rpyc", "mt5", "tick", "тик:"):
            assert forbidden not in sa_reply.lower()
        assert sa_markup is not None
        assert sa_markup["inline_keyboard"][0][0]["web_app"]["url"] == "https://dash.kronos.test"

        sa_cmd_calls = [c for c in api_calls if c["method"] == "setMyCommands"]
        assert len(sa_cmd_calls) == 1
        assert sa_cmd_calls[0]["json"]["scope"] == {"type": "chat", "chat_id": SUPER_ADMIN_ID}
        assert "promote" in [c["command"] for c in sa_cmd_calls[0]["json"]["commands"]]

        # 2. Unauthorized guest /start -> welcome + access notice + req_access inline button (no setMyCommands)
        api_calls.clear()
        guest_reply, guest_markup = tg.handle_incoming_message("/start", chat_id=STRANGER_ID, user_id=STRANGER_ID)
        assert guest_reply is not None
        assert "Qweser" in guest_reply
        assert "доступа" in guest_reply.lower()
        for forbidden in ("modal", "rpyc", "mt5", "tick", "тик:"):
            assert forbidden not in guest_reply.lower()
        assert guest_markup == {
            "inline_keyboard": [[{"text": "🔑 Запросить доступ", "callback_data": "req_access"}]]
        }
        assert not any(c["method"] == "setMyCommands" for c in api_calls)

        # 3. /start inv_<token> still activates invite immediately
        inv = store.create_invite(SUPER_ADMIN_ID)
        inv_reply, inv_markup = tg.handle_incoming_message(
            f"/start inv_{inv['token']}",
            chat_id=VIEWER_ID,
            user_id=VIEWER_ID,
            username="inv_user",
            first_name="InvUser",
        )
        assert inv_reply is not None and "добро пожаловать" in inv_reply.lower()
        assert inv_markup is not None and inv_markup["inline_keyboard"][0][0]["web_app"]["url"] == "https://dash.kronos.test"
        assert store.get_user(VIEWER_ID)["role"] == ROLE_VIEWER

        # 4. Existing viewer sends plain /start -> sync_user_commands restores their exact viewer menu
        api_calls.clear()
        v_reply, v_markup = tg.handle_incoming_message("/start", chat_id=VIEWER_ID, user_id=VIEWER_ID)
        assert v_reply is not None and "Qweser" in v_reply
        assert v_markup is not None and v_markup["inline_keyboard"][0][0]["web_app"]["url"] == "https://dash.kronos.test"
        v_cmd_calls = [c for c in api_calls if c["method"] == "setMyCommands"]
        assert len(v_cmd_calls) == 1
        assert v_cmd_calls[0]["json"]["scope"] == {"type": "chat", "chat_id": VIEWER_ID}
        assert [c["command"] for c in v_cmd_calls[0]["json"]["commands"]] == [
            "start",
            "status",
            "positions",
            "history",
            "stats",
            "help",
        ]

        # 5. Best-effort guarantee: network/API failure in sync_user_commands never breaks /start
        def _failing_post(url, json=None, timeout=None):
            raise RuntimeError("telegram network down")

        monkeypatch.setattr(tg._send_session, "post", _failing_post)
        res_reply, res_markup = tg.handle_incoming_message("/start", chat_id=VIEWER_ID, user_id=VIEWER_ID)
        assert res_reply is not None and "Qweser" in res_reply
        assert res_markup is not None and res_markup["inline_keyboard"][0][0]["web_app"]["url"] == "https://dash.kronos.test"
    finally:
        db.close()


def test_telegram_access_request_callback_flow_antispam_block_and_race_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    tg, store, db, api_calls, _ = _make_telegram_fixture(tmp_path, monkeypatch)
    msg_id_seq = {"n": 100}

    class _SeqResp:
        ok = True
        status_code = 200
        text = '{"ok": true}'

        def __init__(self, mid: int):
            self._mid = mid

        def json(self):
            return {"ok": True, "result": {"message_id": self._mid, "username": "kronos_test_bot"}}

    def _seq_post(url, json=None, timeout=None):
        method = url.rsplit("/", 1)[-1]
        msg_id_seq["n"] += 1
        api_calls.append({"method": method, "json": json, "returned_msg_id": msg_id_seq["n"]})
        return _SeqResp(msg_id_seq["n"])

    monkeypatch.setattr(tg._send_session, "post", _seq_post)

    try:
        # Setup: super_admin (SUPER_ADMIN_ID), admin (ADMIN_ID), and plain viewer (VIEWER_ID)
        for uid, uname in ((ADMIN_ID, "adm_two"), (VIEWER_ID, "just_viewer")):
            inv = store.create_invite(SUPER_ADMIN_ID)
            store.redeem_invite(inv["token"], uid, username=uname, first_name=uname)
        store.set_user_role(SUPER_ADMIN_ID, ADMIN_ID, ROLE_ADMIN)

        guest_spam = 777001
        guest_ok = 777002

        def _cb(cb_id: str, uid: int, data: str, username: str = "guest", first_name: str = "Guest", msg_id: int = 1):
            return {
                "id": cb_id,
                "from": {"id": uid, "username": username, "first_name": first_name},
                "message": {"chat": {"id": uid}, "message_id": msg_id},
                "data": data,
            }

        # 1. Guest sends 1st request -> sent to BOTH super_admin and admin with 2 buttons (NO block button)
        api_calls.clear()
        tg._handle_callback_query(_cb("cb1", guest_spam, "req_access", username="spammer", first_name="Spam"))
        admin_sends = [
            c for c in api_calls
            if c["method"] == "sendMessage" and str(c["json"]["chat_id"]) in (str(SUPER_ADMIN_ID), str(ADMIN_ID))
        ]
        assert len(admin_sends) == 2
        for card in admin_sends:
            kb = card["json"]["reply_markup"]["inline_keyboard"]
            assert len(kb) == 1  # only approve & reject, no block row!
            assert [b["callback_data"] for b in kb[0]] == [f"req_approve:{guest_spam}", f"req_reject:{guest_spam}"]

        # Duplicate click while pending -> answerCallbackQuery only, NO duplicate admin sends
        api_calls.clear()
        tg._handle_callback_query(_cb("cb1_dup", guest_spam, "req_access", username="spammer", first_name="Spam"))
        assert not any(c["method"] == "sendMessage" for c in api_calls)
        assert any(c["method"] == "answerCallbackQuery" and "уже отправлен" in c["json"]["text"].lower() for c in api_calls)

        # Non-admin viewer CANNOT approve/reject/block
        api_calls.clear()
        tg._handle_callback_query(_cb("cb_bad", VIEWER_ID, f"req_approve:{guest_spam}", username="just_viewer"))
        assert any(
            c["method"] == "answerCallbackQuery" and c["json"].get("show_alert") is True
            for c in api_calls
        )
        assert store.get_user(guest_spam) is None
        assert store.get_access_request(guest_spam)["status"] == "pending"

        # 2. Admin rejects attempt #1 -> edits BOTH admin cards, sends guest retry button, sets 60s cooldown
        api_calls.clear()
        tg._handle_callback_query(_cb("cb_rej1", ADMIN_ID, f"req_reject:{guest_spam}", username="adm_two"))
        edits = [c for c in api_calls if c["method"] == "editMessageText"]
        assert {str(e["json"]["chat_id"]) for e in edits} == {str(SUPER_ADMIN_ID), str(ADMIN_ID)}
        assert all(e["json"]["reply_markup"] == {"inline_keyboard": []} for e in edits)
        guest_notice = next(
            c for c in api_calls if c["method"] == "sendMessage" and str(c["json"]["chat_id"]) == str(guest_spam)
        )
        assert "1 минуту" in guest_notice["json"]["text"]
        assert guest_notice["json"]["reply_markup"]["inline_keyboard"][0][0]["callback_data"] == "req_access"

        # Guest clicking immediately inside 60s cooldown -> alert with remaining seconds, no admin spam
        api_calls.clear()
        tg._handle_callback_query(_cb("cb_cd", guest_spam, "req_access", username="spammer"))
        assert not any(c["method"] == "sendMessage" for c in api_calls)
        cd_ans = next(c for c in api_calls if c["method"] == "answerCallbackQuery")
        assert cd_ans["json"].get("show_alert") is True
        assert "сек" in cd_ans["json"]["text"]

        # Expire cooldown -> Attempt #2 -> Reject #2 -> Expire cooldown -> Attempt #3 (shows Block 24h button!)
        with store._connect() as conn:
            conn.execute("UPDATE access_requests SET cooldown_until = '2020-01-01T00:00:00+00:00' WHERE user_id = ?", (guest_spam,))
        tg._handle_callback_query(_cb("cb2", guest_spam, "req_access", username="spammer", first_name="Spam"))
        tg._handle_callback_query(_cb("cb_rej2", ADMIN_ID, f"req_reject:{guest_spam}", username="adm_two"))
        with store._connect() as conn:
            conn.execute("UPDATE access_requests SET cooldown_until = '2020-01-01T00:00:00+00:00' WHERE user_id = ?", (guest_spam,))

        api_calls.clear()
        tg._handle_callback_query(_cb("cb3", guest_spam, "req_access", username="spammer", first_name="Spam"))
        admin_sends_3 = [
            c for c in api_calls
            if c["method"] == "sendMessage" and str(c["json"]["chat_id"]) in (str(SUPER_ADMIN_ID), str(ADMIN_ID))
        ]
        assert len(admin_sends_3) == 2
        for card in admin_sends_3:
            assert "Попытка #3" in card["json"]["text"]
            kb = card["json"]["reply_markup"]["inline_keyboard"]
            assert len(kb) == 2
            assert kb[1][0]["callback_data"] == f"req_block:{guest_spam}"

        # 3. Super admin clicks Block 24h -> guest blocked, no button in guest notice, subsequent click blocked
        sa_card_3 = next(c for c in admin_sends_3 if str(c["json"]["chat_id"]) == str(SUPER_ADMIN_ID))
        api_calls.clear()
        tg._handle_callback_query(
            _cb("cb_blk", SUPER_ADMIN_ID, f"req_block:{guest_spam}", username="owner", msg_id=sa_card_3["returned_msg_id"])
        )
        assert len([c for c in api_calls if c["method"] == "editMessageText"]) == 2
        guest_blk_msg = next(
            c for c in api_calls if c["method"] == "sendMessage" and str(c["json"]["chat_id"]) == str(guest_spam)
        )
        assert "24 часа" in guest_blk_msg["json"]["text"]
        assert "reply_markup" not in guest_blk_msg["json"]

        api_calls.clear()
        tg._handle_callback_query(_cb("cb_blk_try", guest_spam, "req_access", username="spammer"))
        blk_ans = next(c for c in api_calls if c["method"] == "answerCallbackQuery")
        assert blk_ans["json"].get("show_alert") is True
        assert "заблокирован" in blk_ans["json"]["text"].lower()

        # 4. Approval flow & multi-admin race protection for guest_ok
        api_calls.clear()
        tg._handle_callback_query(_cb("cb_ok_req", guest_ok, "req_access", username="goodfriend", first_name="Good"))
        admin2_card = next(
            c for c in api_calls if c["method"] == "sendMessage" and str(c["json"]["chat_id"]) == str(ADMIN_ID)
        )

        # Super admin approves first
        api_calls.clear()
        tg._handle_callback_query(_cb("cb_ok_app", SUPER_ADMIN_ID, f"req_approve:{guest_ok}", username="owner"))
        approved_user = store.get_user(guest_ok)
        assert approved_user is not None and approved_user["role"] == ROLE_VIEWER
        assert approved_user["permissions"]["can_view_tech"] is False
        # sync_user_commands called for guest_ok
        assert any(
            c["method"] == "setMyCommands" and c["json"]["scope"] == {"type": "chat", "chat_id": guest_ok}
            for c in api_calls
        )
        # Both admin cards edited cleanly without buttons
        assert {str(c["json"]["chat_id"]) for c in api_calls if c["method"] == "editMessageText"} == {
            str(SUPER_ADMIN_ID),
            str(ADMIN_ID),
        }
        # Guest received clean approval message with Mini App button
        ok_msg = next(
            c for c in api_calls if c["method"] == "sendMessage" and str(c["json"]["chat_id"]) == str(guest_ok)
        )
        assert "одобрен" in ok_msg["json"]["text"].lower()
        assert ok_msg["json"]["reply_markup"]["inline_keyboard"][0][0]["web_app"]["url"] == "https://dash.kronos.test"

        # Second admin clicks stale approve button -> already_resolved safely
        api_calls.clear()
        tg._handle_callback_query(
            _cb("cb_ok_stale", ADMIN_ID, f"req_approve:{guest_ok}", username="adm_two", msg_id=admin2_card["returned_msg_id"])
        )
        stale_ans = next(c for c in api_calls if c["method"] == "answerCallbackQuery")
        assert "уже обработана" in stale_ans["json"]["text"].lower()
        assert any(
            c["method"] == "editMessageText" and c["json"]["reply_markup"] == {"inline_keyboard": []}
            for c in api_calls
        )
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 4. `can_view_account` Migration, Flag Management & Dual-Mode Viewer Signals
# ---------------------------------------------------------------------------

def test_user_store_migration_adds_can_view_account_and_demote_resets(tmp_path: Path):
    db_path = tmp_path / "legacy_users.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            f"""
            CREATE TABLE users (
                user_id INTEGER PRIMARY KEY,
                username TEXT,
                first_name TEXT,
                role TEXT NOT NULL CHECK (role IN ('super_admin', 'admin', 'viewer')),
                can_invite INTEGER NOT NULL DEFAULT 0,
                can_pause INTEGER NOT NULL DEFAULT 0,
                can_close_all INTEGER NOT NULL DEFAULT 0,
                can_view_tech INTEGER NOT NULL DEFAULT 0,
                invited_by INTEGER,
                created_at TEXT NOT NULL,
                last_seen_at TEXT
            );
            INSERT INTO users (user_id, username, first_name, role, can_invite, can_pause, can_close_all, can_view_tech, created_at)
            VALUES
                ({SUPER_ADMIN_ID}, 'owner', 'Owner', 'super_admin', 1, 1, 1, 1, '2026-12-01T00:00:00+00:00'),
                ({ADMIN_ID}, 'adm', 'Admin', 'admin', 0, 0, 0, 0, '2026-12-02T00:00:00+00:00'),
                ({VIEWER_ID}, 'viewer_old', 'Viewer', 'viewer', 0, 0, 0, 0, '2026-12-03T00:00:00+00:00');
            """
        )
        conn.commit()
    finally:
        conn.close()

    store = UserStore(db_path=db_path, auto_seed_env=False)
    # Re-opening must be idempotent
    store = UserStore(db_path=db_path, auto_seed_env=False)

    with store._connect() as c:
        cols = {str(r["name"]) for r in c.execute("PRAGMA table_info(users);").fetchall()}
        assert "can_view_account" in cols

    sa = store.get_user(SUPER_ADMIN_ID)
    adm = store.get_user(ADMIN_ID)
    viewer = store.get_user(VIEWER_ID)
    assert sa is not None and sa["permissions"]["can_view_account"] is True
    assert adm is not None and adm["permissions"]["can_view_account"] is True
    assert viewer is not None and viewer["can_view_account"] is False
    assert viewer["permissions"]["can_view_account"] is False

    # update_user_flags & set_user_flag work for can_view_account
    upd = store.update_user_flags(ADMIN_ID, VIEWER_ID, {"can_view_account": True})
    assert upd["can_view_account"] is True
    assert upd["permissions"]["can_view_account"] is True
    assert upd["permissions"]["can_view_tech"] is False

    # Promote -> demote resets can_view_account to False
    store.set_user_role(SUPER_ADMIN_ID, VIEWER_ID, ROLE_ADMIN)
    demoted = store.set_user_role(SUPER_ADMIN_ID, VIEWER_ID, ROLE_VIEWER)
    assert demoted["can_view_account"] is False
    assert demoted["permissions"]["can_view_account"] is False


def test_telegram_viewer_trade_signals_dual_mode_dedup_and_403_resilience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    tg, store, db, _, _ = _make_telegram_fixture(tmp_path, monkeypatch)
    viewer_blocked_id = 300005
    try:
        # Setup: super_admin, admin (can_view_tech=True),
        # viewer1 (signals only, can_view_account=False),
        # viewer2 (signals + account, can_view_account=True),
        # viewer_blocked (signals only, returns HTTP 403 Forbidden)
        for uid, uname in (
            (ADMIN_ID, "adm_tech"),
            (VIEWER_ID, "sig_only"),
            (VIEWER_2_ID, "sig_plus_acc"),
            (viewer_blocked_id, "blocked_user"),
        ):
            inv = store.create_invite(SUPER_ADMIN_ID)
            store.redeem_invite(inv["token"], uid, username=uname)
        store.set_user_role(SUPER_ADMIN_ID, ADMIN_ID, ROLE_ADMIN)
        store.set_user_flag(SUPER_ADMIN_ID, VIEWER_2_ID, "can_view_account", True)

        # Verify /users and /help mention account / can_view_account for admins
        users_out = tg.handle_command("/users", chat_id=SUPER_ADMIN_ID, user_id=SUPER_ADMIN_ID)
        assert users_out is not None and "account" in users_out
        help_out = tg.handle_command("/help", chat_id=SUPER_ADMIN_ID, user_id=SUPER_ADMIN_ID)
        assert help_out is not None and "can_view_account" in help_out

        sent_log: List[Dict[str, Any]] = []

        class _MockResp:
            def __init__(self, status_code: int, text: str):
                self.status_code = status_code
                self.ok = 200 <= status_code < 300
                self.text = text

            def json(self):
                return {"ok": self.ok, "result": {"message_id": 1}}

        def _fake_post(url, json=None, timeout=None):
            method = url.rsplit("/", 1)[-1]
            cid = str((json or {}).get("chat_id", ""))
            if method == "sendMessage" and cid == str(viewer_blocked_id):
                return _MockResp(403, '{"ok":false,"description":"Forbidden: bot was blocked by the user"}')
            sent_log.append({"method": method, "chat_id": cid, "text": (json or {}).get("text", "")})
            return _MockResp(200, '{"ok":true,"result":{"message_id":1}}')

        monkeypatch.setattr(tg._send_session, "post", _fake_post)

        # 1. Trade OPEN across two demo accounts (Pepperstone DEMO 1% + FxPro DEMO 2%) + repeated MT5 SYNC
        tg.broadcast_viewer_trade_open(
            symbol="GBPUSD=X",
            direction="LONG",
            entry_price=1.27288,
            stop_loss=1.27189,
            take_profit=1.27619,
            account_label="DEMO 1% Pepperstone",
            equity_usd=10210.40,
            dedup_key="demo_1pct:pos:10",
        )
        tg.broadcast_viewer_trade_open(
            symbol="GBP/USD",
            direction="LONG",
            entry_price=1.27288,
            stop_loss=1.27189,
            take_profit=1.27619,
            account_label="DEMO 2% FxPro",
            equity_usd=20420.80,
            dedup_key="demo_2pct:pos:20",
        )
        # Repeat same account (simulating MT5 SYNC duplicate)
        tg.broadcast_viewer_trade_open(
            symbol="GBP/USD",
            direction="LONG",
            entry_price=1.27288,
            stop_loss=1.27189,
            take_profit=1.27619,
            account_label="DEMO 1% Pepperstone",
            equity_usd=10210.40,
            dedup_key="demo_1pct:pos:10",
        )

        # Admins MUST NOT receive viewer signal broadcasts
        assert not any(m["chat_id"] in (str(SUPER_ADMIN_ID), str(ADMIN_ID)) for m in sent_log)

        # Signals-only viewer receives EXACTLY 1 deduplicated open message (403 on blocked user didn't break delivery!)
        v1_opens = [m["text"] for m in sent_log if m["chat_id"] == str(VIEWER_ID)]
        assert len(v1_opens) == 1
        open_sig = v1_opens[0]
        assert "Сигнал Qweser" in open_sig
        assert "GBP/USD" in open_sig and "LONG" in open_sig
        assert "1.27288" in open_sig and "1.27189" in open_sig and "1.27619" in open_sig
        assert "1 : 3.3" in open_sig
        for forbidden in ("$", "lot", "pepperstone", "fxpro", "ticket", "mt5 sync", "intent", "pos_id"):
            assert forbidden not in open_sig.lower()

        # Account-enabled viewer receives 2 messages (Счёт 1% and Счёт 2%), zero broker/ticket/lot leaks
        v2_opens = [m["text"] for m in sent_log if m["chat_id"] == str(VIEWER_2_ID)]
        assert len(v2_opens) == 2
        assert any("Счёт 1%" in m and "$10,210.40" in m for m in v2_opens)
        assert any("Счёт 2%" in m and "$20,420.80" in m for m in v2_opens)
        for m in v2_opens:
            for forbidden in ("pepperstone", "fxpro", "ticket", "mt5 sync", "intent", "lot"):
                assert forbidden not in m.lower()

        sent_log.clear()

        # 2. Trade CLOSE across both demo accounts
        tg.broadcast_viewer_trade_close(
            symbol="GBP/USD",
            direction="LONG",
            close_price=1.27619,
            r_multiple=2.50,
            pips=33.1,
            pnl_usd=210.40,
            equity_usd=10210.40,
            close_reason="TP",
            account_label="DEMO 1% Pepperstone",
            dedup_key="demo_1pct:pos:10",
        )
        tg.broadcast_viewer_trade_close(
            symbol="GBP/USD",
            direction="LONG",
            close_price=1.27619,
            r_multiple=2.50,
            pips=33.1,
            pnl_usd=420.80,
            equity_usd=20420.80,
            close_reason="[MT5 SYNC] TP",
            account_label="DEMO 2% FxPro",
            dedup_key="demo_2pct:pos:20",
        )

        # Admins receive 0 viewer close cards
        assert not any(m["chat_id"] in (str(SUPER_ADMIN_ID), str(ADMIN_ID)) for m in sent_log)

        # Signals-only viewer receives 1 deduplicated close card with ONLY R and pips (zero $)
        v1_closes = [m["text"] for m in sent_log if m["chat_id"] == str(VIEWER_ID)]
        assert len(v1_closes) == 1
        close_sig = v1_closes[0]
        assert "Сделка закрыта" in close_sig
        assert "GBP/USD" in close_sig and "LONG" in close_sig
        assert "1.27619" in close_sig and "Тейк-профит" in close_sig
        assert "+2.50R" in close_sig and "+33.1 п." in close_sig
        for forbidden in ("$", "210.40", "10,210", "комисс", "своп", "pepperstone", "fxpro", "ticket", "mt5 sync"):
            assert forbidden not in close_sig.lower()

        # Account-enabled viewer receives 2 per-account close cards with $ PnL and equity, still zero tech/broker
        v2_closes = [m["text"] for m in sent_log if m["chat_id"] == str(VIEWER_2_ID)]
        assert len(v2_closes) == 2
        assert any("Счёт 1%" in m and "+$210.40" in m and "$10,210.40" in m and "Тейк-профит" in m for m in v2_closes)
        assert any("Счёт 2%" in m and "+$420.80" in m and "$20,420.80" in m and "Тейк-профит" in m for m in v2_closes)
        for m in v2_closes:
            for forbidden in ("pepperstone", "fxpro", "ticket", "mt5 sync", "intent", "комисс", "своп"):
                assert forbidden not in m.lower()
    finally:
        db.close()
