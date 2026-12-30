"""Telegram WebApp HMAC-SHA256 multi-user RBAC authentication for Kronos Dashboard API."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Set, Union
from urllib.parse import parse_qsl

from fastapi import Header, HTTPException

from user_store import (
    ROLE_SUPER_ADMIN,
    UserStore,
    get_effective_permissions,
    parse_telegram_id,
)

DEFAULT_AUTH_MAX_AGE_SEC = 86400  # 24 hours
MAX_FUTURE_SKEW_SEC = 300         # 5 minutes clock skew allowance


def is_dev_mode() -> bool:
    """Return True only when DASHBOARD_DEV_MODE is explicitly enabled (default strictly 0)."""
    return os.getenv("DASHBOARD_DEV_MODE", "0").strip().lower() in ("1", "true", "yes")


def get_allowed_user_ids_from_env() -> Set[str]:
    """Legacy helper returning TELEGRAM_ALLOWED_USER_IDS and TELEGRAM_CHAT_ID tokens."""
    allowed: Set[str] = set()
    raw_users = os.getenv("TELEGRAM_ALLOWED_USER_IDS", "").strip()
    for token in raw_users.split(","):
        cleaned = token.strip()
        if cleaned:
            allowed.add(cleaned)

    raw_chat = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    for token in raw_chat.split(","):
        cleaned = token.strip()
        if cleaned:
            allowed.add(cleaned)
    return allowed


def _dev_super_admin_payload() -> Dict[str, Any]:
    chat_int = parse_telegram_id(os.getenv("TELEGRAM_CHAT_ID", "").strip().split(",")[0])
    dev_uid = chat_int if (chat_int is not None and chat_int > 0) else 1
    return {
        "id": dev_uid,
        "user_id": dev_uid,
        "username": "dev",
        "first_name": "Developer",
        "role": ROLE_SUPER_ADMIN,
        "permissions": get_effective_permissions({"role": ROLE_SUPER_ADMIN}),
        "auth_date": int(time.time()),
        "dev_mode": True,
    }


def verify_telegram_init_data_signature(
    init_data: str,
    bot_token: str,
    max_age_sec: int = DEFAULT_AUTH_MAX_AGE_SEC,
    now_ts: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Validate Telegram WebApp initData per official HMAC-SHA256 specification:
      secret_key = HMAC_SHA256(key=b"WebAppData", msg=bot_token)
      hash       = HMAC_SHA256(key=secret_key, msg=sorted_kv_joined_by_newline).hexdigest()

    Raises HTTPException(401) for invalid/missing/expired initData.
    Returns parsed user payload `{id, username, first_name, auth_date}`.
    """
    raw = (init_data or "").strip()
    if not raw:
        raise HTTPException(status_code=401, detail="Missing Telegram initData header")

    token = (bot_token or "").strip()
    if not token:
        raise HTTPException(status_code=401, detail="Telegram authentication is not configured")

    try:
        pairs = parse_qsl(raw, keep_blank_values=True, strict_parsing=False)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail="Malformed Telegram initData") from exc

    if not pairs:
        raise HTTPException(status_code=401, detail="Empty Telegram initData")

    received_hash = ""
    filtered_pairs = []
    params_map: Dict[str, str] = {}
    for k, v in pairs:
        if k == "hash":
            received_hash = v.strip().lower()
        else:
            filtered_pairs.append((k, v))
            params_map[k] = v

    if not received_hash or not filtered_pairs:
        raise HTTPException(status_code=401, detail="Missing Telegram signature")

    filtered_pairs.sort(key=lambda item: item[0])
    data_check_string = "\n".join(f"{k}={v}" for k, v in filtered_pairs)

    secret_key = hmac.new(b"WebAppData", token.encode("utf-8"), hashlib.sha256).digest()
    expected_hash = hmac.new(
        secret_key,
        data_check_string.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()

    if not hmac.compare_digest(expected_hash, received_hash):
        raise HTTPException(status_code=401, detail="Invalid Telegram signature")

    raw_auth_date = params_map.get("auth_date", "").strip()
    try:
        auth_date = int(raw_auth_date)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=401, detail="Invalid auth_date in Telegram initData") from exc

    now = int(time.time()) if now_ts is None else int(now_ts)
    age = now - auth_date
    if age > int(max_age_sec) or auth_date > now + MAX_FUTURE_SKEW_SEC:
        raise HTTPException(status_code=401, detail="Expired Telegram initData")

    raw_user = params_map.get("user", "").strip()
    if not raw_user:
        raise HTTPException(status_code=401, detail="Missing user payload in Telegram initData")

    try:
        user_obj = json.loads(raw_user)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail="Invalid user JSON in Telegram initData") from exc

    if not isinstance(user_obj, dict) or user_obj.get("id") is None:
        raise HTTPException(status_code=401, detail="Missing user.id in Telegram initData")

    uid = parse_telegram_id(user_obj["id"])
    if uid is None:
        raise HTTPException(status_code=401, detail="Invalid user.id in Telegram initData")

    return {
        "id": uid,
        "username": user_obj.get("username"),
        "first_name": user_obj.get("first_name"),
        "auth_date": auth_date,
    }


def verify_telegram_init_data(
    init_data: str,
    bot_token: str,
    allowed_user_ids: Set[str],
    max_age_sec: int = DEFAULT_AUTH_MAX_AGE_SEC,
    now_ts: Optional[int] = None,
) -> Dict[str, Any]:
    """Legacy signature+allowlist verifier retained for direct unit tests."""
    parsed = verify_telegram_init_data_signature(
        init_data=init_data,
        bot_token=bot_token,
        max_age_sec=max_age_sec,
        now_ts=now_ts,
    )
    user_id_str = str(parsed["id"]).strip()
    if not allowed_user_ids or user_id_str not in allowed_user_ids:
        raise HTTPException(status_code=403, detail="Telegram user is not authorized")
    return {
        **parsed,
        "user_id": parsed["id"],
        "dev_mode": False,
    }


def build_me_payload(user: Dict[str, Any]) -> Dict[str, Any]:
    """Compact public user profile + effective permissions returned by /api/me and WS snapshot."""
    uid = int(user.get("user_id", user.get("id", 0)))
    perms = user.get("permissions")
    if not isinstance(perms, dict):
        perms = get_effective_permissions(user)
    return {
        "user_id": uid,
        "username": user.get("username"),
        "first_name": user.get("first_name"),
        "role": str(user.get("role") or "viewer"),
        "permissions": {
            "can_invite": bool(perms.get("can_invite", False)),
            "can_pause": bool(perms.get("can_pause", False)),
            "can_close_all": bool(perms.get("can_close_all", False)),
            "can_view_tech": bool(perms.get("can_view_tech", False)),
            "can_view_account": bool(perms.get("can_view_account", False)),
            "can_manage_users": bool(perms.get("can_manage_users", False)),
            "can_manage_admins": bool(perms.get("can_manage_admins", False)),
        },
    }


def authenticate_dashboard_init_data(
    init_data: Optional[str],
    user_store: Optional[UserStore] = None,
    reports_dir: Optional[Union[str, Path]] = None,
    touch: bool = True,
) -> Dict[str, Any]:
    """
    Validate Telegram Mini App initData against `reports/users.db` (with explicit dev-mode bypass).
    - Missing/bad/expired HMAC signature -> 401
    - Valid signature but user_id not present in `users.db` -> 403
    - Valid registered user -> updates username/first_name/last_seen_at (throttled in UserStore) and returns full RBAC context.
    """
    if is_dev_mode() and not (init_data or "").strip():
        return _dev_super_admin_payload()

    bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    max_age = int(os.getenv("DASHBOARD_AUTH_MAX_AGE_SEC", str(DEFAULT_AUTH_MAX_AGE_SEC)) or DEFAULT_AUTH_MAX_AGE_SEC)
    parsed = verify_telegram_init_data_signature(
        init_data=init_data or "",
        bot_token=bot_token,
        max_age_sec=max_age,
    )

    store = user_store if user_store is not None else UserStore(reports_dir=reports_dir, auto_seed_env=True)
    if touch:
        record = store.touch_user(
            user_id=parsed["id"],
            username=parsed.get("username"),
            first_name=parsed.get("first_name"),
        )
    else:
        record = store.get_user(parsed["id"])
    if record is None:
        raise HTTPException(status_code=403, detail="Telegram user is not authorized")

    return {
        "id": record["user_id"],
        "user_id": record["user_id"],
        "username": record.get("username"),
        "first_name": record.get("first_name"),
        "role": record["role"],
        "permissions": record["permissions"],
        "auth_date": parsed["auth_date"],
        "dev_mode": False,
    }


def require_dashboard_auth(
    x_telegram_init_data: Optional[str] = Header(default=None, alias="X-Telegram-Init-Data"),
) -> Dict[str, Any]:
    """FastAPI dependency enforcing Telegram Mini App multi-user auth."""
    return authenticate_dashboard_init_data(x_telegram_init_data)
