"""Telegram WebApp HMAC-SHA256 authentication for Kronos Dashboard API."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from typing import Any, Dict, Optional, Set
from urllib.parse import parse_qsl

from fastapi import Header, HTTPException

DEFAULT_AUTH_MAX_AGE_SEC = 86400  # 24 hours
MAX_FUTURE_SKEW_SEC = 300         # 5 minutes clock skew allowance


def is_dev_mode() -> bool:
    """Return True only when DASHBOARD_DEV_MODE is explicitly enabled (default strictly 0)."""
    return os.getenv("DASHBOARD_DEV_MODE", "0").strip().lower() in ("1", "true", "yes")


def get_allowed_user_ids_from_env() -> Set[str]:
    """Collect allowed Telegram user IDs from TELEGRAM_ALLOWED_USER_IDS and TELEGRAM_CHAT_ID."""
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


def verify_telegram_init_data(
    init_data: str,
    bot_token: str,
    allowed_user_ids: Set[str],
    max_age_sec: int = DEFAULT_AUTH_MAX_AGE_SEC,
    now_ts: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Validate Telegram WebApp initData per official HMAC-SHA256 specification:
      secret_key = HMAC_SHA256(key=b"WebAppData", msg=bot_token)
      hash       = HMAC_SHA256(key=secret_key, msg=sorted_kv_joined_by_newline).hexdigest()

    Raises HTTPException(401) for invalid/missing/expired initData and
    HTTPException(403) when user.id is not in allowed_user_ids.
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

    user_id_str = str(user_obj["id"]).strip()
    if not allowed_user_ids or user_id_str not in allowed_user_ids:
        raise HTTPException(status_code=403, detail="Telegram user is not authorized")

    return {
        "id": user_obj["id"],
        "username": user_obj.get("username"),
        "first_name": user_obj.get("first_name"),
        "auth_date": auth_date,
        "dev_mode": False,
    }


def authenticate_dashboard_init_data(init_data: Optional[str]) -> Dict[str, Any]:
    """Validate Telegram Mini App initData for REST or WebSocket auth (with explicit dev-mode bypass)."""
    if is_dev_mode() and not (init_data or "").strip():
        return {
            "id": 0,
            "username": "dev",
            "first_name": "Developer",
            "auth_date": int(time.time()),
            "dev_mode": True,
        }

    bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    allowed_ids = get_allowed_user_ids_from_env()
    max_age = int(os.getenv("DASHBOARD_AUTH_MAX_AGE_SEC", str(DEFAULT_AUTH_MAX_AGE_SEC)) or DEFAULT_AUTH_MAX_AGE_SEC)
    return verify_telegram_init_data(
        init_data=init_data or "",
        bot_token=bot_token,
        allowed_user_ids=allowed_ids,
        max_age_sec=max_age,
    )


def require_dashboard_auth(
    x_telegram_init_data: Optional[str] = Header(default=None, alias="X-Telegram-Init-Data"),
) -> Dict[str, Any]:
    """FastAPI dependency enforcing Telegram Mini App auth (with explicit dev-mode bypass)."""
    return authenticate_dashboard_init_data(x_telegram_init_data)
