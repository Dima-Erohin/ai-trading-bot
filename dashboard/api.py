"""
Qweser Dashboard & Telegram Mini App FastAPI server.

Serves:
- Public GET /api/health
- Telegram WebApp-authenticated read-only trading endpoints under /api/*
  with strict server-side sanitization when `can_view_tech=False`
- RBAC Access Management REST endpoints under /api/me and /api/access/*
  backed by separate SQLite DB `reports/users.db` (trading DBs stay strictly read-only)
- Real-time authenticated WebSocket stream at WS /api/ws with instant permission
  sync and immediate 4003 disconnect on access revocation
- Optional built React SPA static files from dashboard/web/dist
"""

import asyncio
import copy
import html
import logging
import os
import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, List, Optional, Set, Tuple, Union

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from dashboard.auth import (
    authenticate_dashboard_init_data,
    build_me_payload,
    is_dev_mode,
)
from dashboard.data_reader import DashboardDataReader
from user_store import (
    AccessError,
    InviteError,
    InviteLimitError,
    NotFoundError,
    PermissionDeniedError,
    UserStore,
    build_telegram_commands_for_user,
)

logger = logging.getLogger("KronosDashboardAPI")

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_STATIC_DIR = PACKAGE_DIR / "web" / "dist"

WS_AUTH_TIMEOUT_SEC = 5.0
WS_POLL_INTERVAL_SEC = 0.5
WS_KEEPALIVE_INTERVAL_SEC = 25.0
WS_SEND_TIMEOUT_SEC = 5.0
WS_CLOSE_TIMEOUT_SEC = 5.0
WS_WATCHER_MAX_CONSECUTIVE_ERRORS = 5
WS_CLOSE_UNAUTHORIZED = 4001
WS_CLOSE_ACCESS_REVOKED = 4003

INVITE_SHARE_TEXT = "Приглашаю в дашборд Qweser — перейди по ссылке выше и нажми Start"


class _WsSessionHandle:
    """Hashable handle for an active WebSocket connection in the per-user registry."""

    def __init__(
        self,
        refresh: Callable[[Dict[str, Any]], Coroutine[Any, Any, None]],
        revoke: Callable[[], Coroutine[Any, Any, None]],
    ) -> None:
        self.refresh = refresh
        self.revoke = revoke


class UpdateFlagRequest(BaseModel):
    flag: str
    enabled: bool


class UpdateRoleRequest(BaseModel):
    role: str


def _server_time_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_reports_dir(override: Optional[Union[str, Path]] = None) -> Path:
    if override is not None:
        return Path(override)
    raw = os.getenv("REPORTS_DIR", "./reports").strip() or "./reports"
    return Path(raw)


def _resolve_static_dir(override: Optional[Union[str, Path]] = None) -> Path:
    if override is not None:
        return Path(override)
    raw = os.getenv("DASHBOARD_STATIC_DIR", "").strip()
    if raw:
        return Path(raw)
    return DEFAULT_STATIC_DIR


def _normalize_ws_account(raw: Any) -> str:
    if raw is None:
        return "all"
    cleaned = str(raw).strip()
    return cleaned if cleaned else "all"


def _normalize_ws_history_result(raw: Any) -> str:
    val = str(raw or "all").strip().lower()
    return val if val in ("all", "win", "loss") else "all"


def _clamp_ws_int(raw: Any, default: int, lo: int, hi: int) -> int:
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, val))


def _stat_file_signature(path: Path) -> Tuple[str, Optional[int], Optional[int], Optional[int]]:
    try:
        st = os.stat(path)
        return (path.name, int(st.st_mtime_ns), int(st.st_size), int(st.st_ino))
    except OSError:
        return (path.name, None, None, None)


def _stat_reports_signatures(
    reports_dir: Path,
) -> Tuple[Tuple[Any, ...], Tuple[Any, ...], Tuple[Any, ...]]:
    """
    Collect lightweight (mtime_ns, size, ino) file signatures for real-time WS pushing:
    - live_sig: .live_state.json and .heartbeat
    - db_sig: trading *.db and *.db-wal SQLite files (excluding users.db)
    - users_sig: users.db and users.db-wal (for instant cross-process RBAC sync)
    Strictly read-only (never creates directories or files).
    """
    live_sig = (
        _stat_file_signature(reports_dir / ".live_state.json"),
        _stat_file_signature(reports_dir / ".heartbeat"),
    )
    users_sig = (
        _stat_file_signature(reports_dir / "users.db"),
        _stat_file_signature(reports_dir / "users.db-wal"),
    )

    db_entries = []
    if reports_dir.is_dir():
        try:
            with os.scandir(reports_dir) as it:
                for entry in it:
                    name = entry.name
                    if name in ("users.db", "users.db-wal", "users.db-shm"):
                        continue
                    if name.endswith(".db") or name.endswith(".db-wal"):
                        try:
                            st = entry.stat(follow_symlinks=True)
                            db_entries.append((name, int(st.st_mtime_ns), int(st.st_size), int(st.st_ino)))
                        except OSError:
                            continue
        except OSError:
            pass
    db_entries.sort(key=lambda item: item[0])
    return live_sig, tuple(db_entries), users_sig


_API_BROKER_NAME_RE = re.compile(
    r"\b(pepperstone|fxpro|ic\s*markets|icmarkets|exness|metaquotes|mt5|demo|live|real|server|ecn|raw)\b",
    re.IGNORECASE,
)


def _normalize_signal_symbol(raw_symbol: Any) -> Tuple[str, str]:
    s = str(raw_symbol or "").strip().upper()
    if s.endswith("=X"):
        s = s[:-2]
    if "/" not in s and len(s) == 6 and s.isalpha():
        display = f"{s[:3]}/{s[3:]}"
    else:
        display = s or "?"
    norm_key = re.sub(r"[^A-Z0-9]", "", display)
    return display, norm_key


def _clean_account_label_for_viewer(raw_label: Optional[str]) -> str:
    if not raw_label or not str(raw_label).strip():
        return "Основной счёт"
    text = str(raw_label).strip()
    m_pct = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|pct\b)", text, re.IGNORECASE)
    if m_pct:
        return f"Счёт {m_pct.group(1)}%"
    cleaned = _API_BROKER_NAME_RE.sub("", text)
    cleaned = re.sub(r"[\[\]()\-_|/]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or "Основной счёт"


def _humanize_close_reason(raw_reason: Optional[str]) -> str:
    r = str(raw_reason or "").strip().upper()
    r = re.sub(r"\[[^\]]*\]", "", r).strip()
    if not r or r in ("CLOSED", "SERVER_CLOSED", "MT5_SERVER_CLOSED", "SERVER"):
        return "Закрыта сервером"
    if "BREAKEVEN" in r or r in ("BE", "BE_SL", "SL_BE"):
        return "Безубыток"
    if r == "TP" or "TAKE_PROFIT" in r or r.startswith("TP_") or r.endswith("_TP"):
        return "Тейк-профит"
    if r in ("SL", "STOP_LOSS", "STOP_OUT") or r.startswith("SL_") or r.endswith("_SL"):
        return "Стоп-лосс"
    if any(
        tok in r
        for tok in ("TIME_EXIT", "REVERSAL", "MANUAL", "EMERGENCY", "CLOSE_ALL", "KILL_SWITCH", "BOT")
    ):
        return "Закрыта ботом"
    return "Закрыта сервером"


def _estimate_pips(symbol: str, direction: str, entry_price: Any, other_price: Any) -> Optional[float]:
    if entry_price is None or other_price is None:
        return None
    try:
        ep = float(entry_price)
        op = float(other_price)
        if ep <= 0.0 or op <= 0.0:
            return None
    except (TypeError, ValueError):
        return None

    sym = str(symbol or "").upper()
    if any(k in sym for k in ("US500", "US30", "US100", "NAS100", "GER40", "DE40", "UK100", "JP225", "FRA40", "EU50", "AUS200", "HK50", "SPX", "NDX", "DJI", "DAX")):
        pip = 1.0
    elif any(k in sym for k in ("XAU", "GOLD", "XPT", "XPD")):
        pip = 0.1
    elif any(k in sym for k in ("XAG", "SILVER")):
        pip = 0.01
    elif "JPY" in sym:
        pip = 0.01
    elif ep >= 500.0:
        pip = 1.0
    elif ep >= 20.0:
        pip = 0.01
    else:
        pip = 0.0001

    diff = (op - ep) if str(direction or "").upper() in ("LONG", "BUY") else (ep - op)
    return round(diff / pip, 1)


def _dedup_signal_trades(trades: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    deduped: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str, str]] = set()
    for tr in trades:
        if not isinstance(tr, dict):
            continue
        _, norm_sym = _normalize_signal_symbol(tr.get("symbol"))
        ndir = str(tr.get("direction") or "").upper()
        ts_bucket = str(tr.get("closed_at_utc") or "")[:15]
        key = (norm_sym, ndir, ts_bucket)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(tr)
    return deduped


def sanitize_overview_for_user(
    overview: Dict[str, Any],
    can_view_tech: bool,
    can_view_account: bool = True,
    dedup_open_count: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Server-side RBAC sanitizer for /api/overview and WS overview payloads:
    - `can_view_tech=False`: strips infra/bridge/broker metadata
    - `can_view_account=False`: nulls ALL balance, equity, margin, floating/daily PnL fields
    """
    if can_view_tech and can_view_account:
        return overview

    clean = copy.deepcopy(overview)
    if not can_view_tech:
        raw_service = str(clean.get("service_status") or "offline").lower()
        clean["service_status"] = "online" if raw_service in ("online", "degraded") else "offline"
        clean["heartbeat_age_sec"] = None
        clean["broker_type"] = None
        clean["api_target"] = None
        clean["last_scan"] = None

    sanitized_accounts = []
    for acc in clean.get("accounts") or []:
        if not isinstance(acc, dict):
            continue
        if not can_view_tech:
            is_connected = bool(acc.get("mt5_connected", False)) and str(acc.get("status") or "").lower() == "ok"
            entry = {
                "account": acc.get("account"),
                "label": _clean_account_label_for_viewer(acc.get("label")),
                "server": None,
                "status": "ok" if is_connected else "offline",
                "mt5_connected": is_connected,
                "last_tick_utc": None,
                "last_error": None,
                "balance": acc.get("balance", 0.0),
                "equity": acc.get("equity", 0.0),
                "floating_pnl": acc.get("floating_pnl", 0.0),
                "margin_free": acc.get("margin_free"),
                "open_positions_count": acc.get("open_positions_count", 0),
            }
        else:
            entry = dict(acc)

        if not can_view_account:
            entry["server"] = None
            entry["balance"] = None
            entry["equity"] = None
            entry["floating_pnl"] = None
            entry["margin_free"] = None
            for extra_money_key in (
                "initial_balance",
                "free_margin",
                "margin",
                "margin_level",
                "floating_pnl_usd",
                "realized_pnl",
                "pnl_usd",
                "total_pnl_usd",
                "daily_pnl_usd",
                "commission",
                "swap",
                "drawdown_usd",
            ):
                if extra_money_key in entry:
                    entry[extra_money_key] = None
        sanitized_accounts.append(entry)
    clean["accounts"] = sanitized_accounts

    if not can_view_account:
        totals = clean.get("totals") if isinstance(clean.get("totals"), dict) else {}
        open_cnt = dedup_open_count if dedup_open_count is not None else int(totals.get("open_positions_count") or 0)
        clean["totals"] = {
            "balance": None,
            "equity": None,
            "floating_pnl": None,
            "margin_free": None,
            "open_positions_count": open_cnt,
        }
    return clean


def sanitize_positions_for_user(
    payload: Dict[str, Any],
    can_view_tech: bool,
    can_view_account: bool,
) -> Dict[str, Any]:
    """Server-side RBAC sanitizer for /api/positions and WS positions."""
    if can_view_tech and can_view_account:
        return payload

    clean = copy.deepcopy(payload)
    raw_positions = clean.get("positions") or []
    out_positions: List[Dict[str, Any]] = []
    seen_signals: Set[Tuple[str, str]] = set()

    for pos in raw_positions:
        if not isinstance(pos, dict):
            continue
        disp_sym, norm_sym = _normalize_signal_symbol(pos.get("symbol"))
        ndir = str(pos.get("direction") or "").upper()
        pips = _estimate_pips(disp_sym, ndir, pos.get("entry_price"), pos.get("current_price"))

        if not can_view_account:
            sig_key = (norm_sym, ndir)
            if sig_key in seen_signals:
                continue
            seen_signals.add(sig_key)
            out_positions.append({
                "account": "signals",
                "account_label": "Qweser",
                "position_id": None,
                "ticket": None,
                "symbol": disp_sym,
                "broker_symbol": disp_sym,
                "direction": ndir,
                "volume": None,
                "entry_price": pos.get("entry_price"),
                "current_price": pos.get("current_price"),
                "sl": pos.get("sl"),
                "tp": pos.get("tp"),
                "floating_pnl_usd": None,
                "floating_pnl_r": pos.get("floating_pnl_r"),
                "pips": pips,
                "swap": None,
                "commission": None,
                "opened_at_utc": pos.get("opened_at_utc"),
            })
        else:
            # can_view_account=True, can_view_tech=False: keep financial metrics, strip tech IDs/broker
            item = dict(pos)
            item["position_id"] = None
            item["ticket"] = None
            item["symbol"] = disp_sym
            item["broker_symbol"] = disp_sym
            item["account_label"] = _clean_account_label_for_viewer(pos.get("account_label"))
            item["pips"] = pips
            out_positions.append(item)

    clean["positions"] = out_positions
    clean["count"] = len(out_positions)
    if not can_view_account:
        clean["account"] = "all"
    return clean


def sanitize_history_for_user(
    reader: DashboardDataReader,
    account: str,
    result: str,
    limit: int,
    offset: int,
    can_view_tech: bool,
    can_view_account: bool,
) -> Dict[str, Any]:
    """Server-side RBAC sanitizer for /api/history and WS history."""
    if can_view_tech and can_view_account:
        return reader.get_history(account=account, result=result, limit=limit, offset=offset)

    if not can_view_account:
        raw_all = reader.get_history(account="all", result=result, limit=500, offset=0)
        deduped = _dedup_signal_trades(raw_all.get("trades") or [])
        total = len(deduped)
        page = deduped[offset : offset + limit]
        clean_trades: List[Dict[str, Any]] = []
        for tr in page:
            disp_sym, _ = _normalize_signal_symbol(tr.get("symbol"))
            ndir = str(tr.get("direction") or "").upper()
            pips_val = tr.get("pips")
            if pips_val is None:
                pips_val = _estimate_pips(disp_sym, ndir, tr.get("entry_price"), tr.get("exit_price"))
            clean_trades.append({
                "id": tr.get("id"),
                "account": "signals",
                "account_label": "Qweser",
                "symbol": disp_sym,
                "broker_symbol": disp_sym,
                "direction": ndir,
                "volume": None,
                "entry_price": tr.get("entry_price"),
                "exit_price": tr.get("exit_price"),
                "sl": tr.get("sl"),
                "tp": tr.get("tp"),
                "pnl_usd": None,
                "pnl_r": tr.get("pnl_r"),
                "pips": pips_val,
                "commission": None,
                "swap": None,
                "spread_pips": None,
                "slippage_pips": None,
                "close_reason": _humanize_close_reason(tr.get("close_reason")),
                "opened_at_utc": tr.get("opened_at_utc"),
                "closed_at_utc": tr.get("closed_at_utc"),
            })
        return {
            "account": "all",
            "result": raw_all.get("result", result),
            "total": total,
            "limit": limit,
            "offset": offset,
            "trades": clean_trades,
        }

    # can_view_account=True, can_view_tech=False: keep all financials, strip broker & tech exit codes
    raw = reader.get_history(account=account, result=result, limit=limit, offset=offset)
    clean_trades = []
    for tr in raw.get("trades") or []:
        if not isinstance(tr, dict):
            continue
        disp_sym, _ = _normalize_signal_symbol(tr.get("symbol"))
        item = dict(tr)
        item["symbol"] = disp_sym
        item["broker_symbol"] = disp_sym
        item["account_label"] = _clean_account_label_for_viewer(tr.get("account_label"))
        item["close_reason"] = _humanize_close_reason(tr.get("close_reason"))
        if item.get("pips") is None:
            item["pips"] = _estimate_pips(disp_sym, str(tr.get("direction") or ""), tr.get("entry_price"), tr.get("exit_price"))
        clean_trades.append(item)
    raw["trades"] = clean_trades
    return raw


def sanitize_stats_for_user(
    reader: DashboardDataReader,
    account: str,
    can_view_tech: bool,
    can_view_account: bool,
) -> Dict[str, Any]:
    """Server-side RBAC sanitizer for /api/stats and WS stats."""
    if can_view_account:
        stats = reader.get_stats(account=account)
        if not can_view_tech and isinstance(stats.get("accounts"), dict):
            clean = copy.deepcopy(stats)
            for acc_st in clean["accounts"].values():
                if isinstance(acc_st, dict) and "label" in acc_st:
                    acc_st["label"] = _clean_account_label_for_viewer(acc_st.get("label"))
            return clean
        return stats

    # Signal-only stats (deduplicated across accounts, ZERO $, ZERO commissions/swaps/spreads)
    raw_all = reader.get_history(account="all", result="all", limit=500, offset=0)
    deduped = _dedup_signal_trades(raw_all.get("trades") or [])
    chrono = sorted(
        deduped,
        key=lambda t: (str(t.get("closed_at_utc") or ""), int(t.get("id") or 0)),
    )
    trades_count = len(chrono)
    r_vals = [float(t.get("pnl_r") or 0.0) for t in chrono]
    wins = sum(1 for r in r_vals if r > 0.0)
    losses = sum(1 for r in r_vals if r < 0.0)
    breakevens = trades_count - wins - losses
    winrate = round((wins / trades_count) * 100.0, 2) if trades_count > 0 else 0.0
    total_r = round(sum(r_vals), 4)
    avg_r = round(total_r / trades_count, 4) if trades_count > 0 else None

    gross_profit_r = sum(r for r in r_vals if r > 0.0)
    gross_loss_r = abs(sum(r for r in r_vals if r < 0.0))
    if gross_loss_r > 1e-12:
        profit_factor: Optional[float] = round(gross_profit_r / gross_loss_r, 4)
    elif gross_profit_r > 0.0:
        profit_factor = None
    else:
        profit_factor = 0.0

    cum_r = 0.0
    peak_r = 0.0
    max_dd_r = 0.0
    for r in r_vals:
        cum_r += r
        if cum_r > peak_r:
            peak_r = cum_r
        dd = peak_r - cum_r
        if dd > max_dd_r:
            max_dd_r = dd

    # Non-monetary direction breakdown (R only)
    by_direction: Dict[str, Dict[str, Any]] = {}
    for side in ("LONG", "SHORT"):
        side_rs = [float(t.get("pnl_r") or 0.0) for t in chrono if str(t.get("direction") or "").upper() == side]
        if side_rs:
            s_wins = sum(1 for r in side_rs if r > 0.0)
            by_direction[side] = {
                "trades_count": len(side_rs),
                "wins": s_wins,
                "winrate": round((s_wins / len(side_rs)) * 100.0, 1),
                "total_r": round(sum(side_rs), 2),
            }

    return {
        "account": "all",
        "summary": {
            "trades_count": trades_count,
            "wins": wins,
            "losses": losses,
            "breakevens": breakevens,
            "winrate": winrate,
            "total_r": total_r,
            "avg_r": avg_r,
            "total_usd": None,
            "profit_factor": profit_factor,
            "max_drawdown_r": round(max_dd_r, 4),
            "max_drawdown_pct": None,
            "max_drawdown_usd": None,
            "avg_spread_pips": None,
            "avg_slippage_pips": None,
            "total_commission": None,
            "total_swap": None,
            "by_direction": by_direction,
        },
        "accounts": {},
    }


def sanitize_equity_for_user(
    equity_payload: Dict[str, Any],
    can_view_account: bool,
) -> Dict[str, Any]:
    """Server-side RBAC sanitizer for /api/equity and WS equity: empty series when account access is off."""
    if can_view_account:
        return equity_payload
    return {
        "account": "all",
        "days": int(equity_payload.get("days") or 30),
        "series": {},
        "combined": [],
    }


def _build_ws_full_data(
    reader: DashboardDataReader,
    sub_state: Dict[str, Any],
    can_view_tech: bool,
    can_view_account: bool = True,
) -> Dict[str, Any]:
    acc = sub_state["account"] if can_view_account else "all"
    positions = sanitize_positions_for_user(
        reader.get_positions(account=acc),
        can_view_tech=can_view_tech,
        can_view_account=can_view_account,
    )
    overview = sanitize_overview_for_user(
        reader.get_overview(),
        can_view_tech=can_view_tech,
        can_view_account=can_view_account,
        dedup_open_count=positions["count"] if not can_view_account else None,
    )
    equity = sanitize_equity_for_user(
        reader.get_equity(account=acc, days=sub_state["equity_days"])
        if can_view_account
        else {"account": "all", "days": sub_state["equity_days"], "series": {}, "combined": []},
        can_view_account=can_view_account,
    )
    history = sanitize_history_for_user(
        reader=reader,
        account=acc,
        result=sub_state["history_result"],
        limit=sub_state["history_limit"],
        offset=sub_state["history_offset"],
        can_view_tech=can_view_tech,
        can_view_account=can_view_account,
    )
    stats = sanitize_stats_for_user(
        reader=reader,
        account=acc,
        can_view_tech=can_view_tech,
        can_view_account=can_view_account,
    )
    if can_view_tech:
        events = reader.get_events(account=acc, limit=sub_state["events_limit"])
    else:
        events = {"account": sub_state["account"], "count": 0, "events": []}
    return {
        "overview": overview,
        "positions": positions,
        "equity": equity,
        "history": history,
        "stats": stats,
        "events": events,
    }


def _build_ws_live_data(
    reader: DashboardDataReader,
    sub_state: Dict[str, Any],
    can_view_tech: bool,
    can_view_account: bool = True,
) -> Dict[str, Any]:
    acc = sub_state["account"] if can_view_account else "all"
    positions = sanitize_positions_for_user(
        reader.get_positions(account=acc),
        can_view_tech=can_view_tech,
        can_view_account=can_view_account,
    )
    overview = sanitize_overview_for_user(
        reader.get_overview(),
        can_view_tech=can_view_tech,
        can_view_account=can_view_account,
        dedup_open_count=positions["count"] if not can_view_account else None,
    )
    return {
        "overview": overview,
        "positions": positions,
    }


async def _safe_ws_close(websocket: WebSocket, code: int = WS_CLOSE_UNAUTHORIZED, reason: str = "Unauthorized") -> None:
    try:
        await asyncio.wait_for(
            websocket.close(code=code, reason=reason),
            timeout=WS_CLOSE_TIMEOUT_SEC,
        )
    except Exception:
        pass


def _mask_token(exc: Any, token: str) -> str:
    text = str(exc)
    if token:
        text = text.replace(token, "<REDACTED_TOKEN>")
    return text


class _TelegramBridgeHelper:
    """Best-effort async Telegram Bot API helper used after RBAC mutations from Dashboard."""

    def __init__(self) -> None:
        self._cached_bot_username: Optional[str] = None
        self._cached_for_token: Optional[str] = None

    @staticmethod
    def _mask_token(exc: Any, token: str) -> str:
        return _mask_token(exc, token)

    def _bot_token(self) -> str:
        return os.getenv("TELEGRAM_BOT_TOKEN", "").strip()

    async def get_bot_username(self) -> Optional[str]:
        token = self._bot_token()
        env_uname = os.getenv("TELEGRAM_BOT_USERNAME", "").strip().lstrip("@") or None
        if token:
            if self._cached_bot_username and self._cached_for_token == token:
                return self._cached_bot_username
            url = f"https://api.telegram.org/bot{token}/getMe"
            try:
                async with httpx.AsyncClient(timeout=3.0) as client:
                    resp = await client.get(url)
                if resp.is_success:
                    data = resp.json()
                    uname = ((data.get("result") or {}).get("username") or "").strip().lstrip("@")
                    if uname:
                        self._cached_bot_username = uname
                        self._cached_for_token = token
                        return uname
                else:
                    logger.warning(
                        "Dashboard Telegram getMe failed (HTTP %s): %s",
                        resp.status_code,
                        self._mask_token(resp.text[:200], token),
                    )
            except Exception as exc:
                logger.debug("Dashboard Telegram getMe skipped: %s", self._mask_token(exc, token))
        return env_uname

    async def sync_user_commands(self, user: Dict[str, Any]) -> None:
        token = self._bot_token()
        if not token:
            return
        uid = int(user["user_id"])
        commands = build_telegram_commands_for_user(user)
        url = f"https://api.telegram.org/bot{token}/setMyCommands"
        payload = {
            "commands": commands,
            "scope": {"type": "chat", "chat_id": uid},
        }
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.post(url, json=payload)
            if not resp.is_success:
                logger.warning(
                    "Dashboard Telegram setMyCommands(chat=%s) failed (HTTP %s): %s",
                    uid,
                    resp.status_code,
                    self._mask_token(resp.text[:200], token),
                )
        except Exception as exc:
            logger.warning(
                "Dashboard Telegram setMyCommands(chat=%s) error: %s",
                uid,
                self._mask_token(exc, token),
            )

    async def delete_user_commands(self, user_id: int) -> None:
        token = self._bot_token()
        if not token:
            return
        url = f"https://api.telegram.org/bot{token}/deleteMyCommands"
        payload = {"scope": {"type": "chat", "chat_id": int(user_id)}}
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.post(url, json=payload)
            if not resp.is_success:
                logger.warning(
                    "Dashboard Telegram deleteMyCommands(chat=%s) failed (HTTP %s): %s",
                    user_id,
                    resp.status_code,
                    self._mask_token(resp.text[:200], token),
                )
        except Exception as exc:
            logger.warning(
                "Dashboard Telegram deleteMyCommands(chat=%s) error: %s",
                user_id,
                self._mask_token(exc, token),
            )

    async def send_notice(self, user_id: int, text: str) -> None:
        token = self._bot_token()
        if not token:
            return
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        payload = {
            "chat_id": int(user_id),
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.post(url, json=payload)
            if not resp.is_success:
                logger.warning(
                    "Dashboard Telegram sendMessage(chat=%s) failed (HTTP %s): %s",
                    user_id,
                    resp.status_code,
                    self._mask_token(resp.text[:200], token),
                )
        except Exception as exc:
            logger.warning(
                "Dashboard Telegram sendMessage(chat=%s) error: %s",
                user_id,
                self._mask_token(exc, token),
            )

    async def save_prepared_invite_message_detailed(
        self,
        user_id: int,
        invite_token: str,
        invite_url: str,
    ) -> Tuple[Optional[str], Optional[str]]:
        """
        Prepare a native Telegram Mini App shareable inline message via Bot API
        `savePreparedInlineMessage` (timeout 8s, user chats only, hyperlinked Start).
        Returns `(prepared_message_id, user_facing_error_detail)`.
        """
        token = self._bot_token()
        if not token:
            return None, "Telegram-бот не настроен на сервере."
        if not invite_url.startswith("https://") or int(user_id) <= 0:
            return None, "Некорректная ссылка или пользователь для подготовки отправки."

        escaped_url = html.escape(invite_url, quote=True)
        url = f"https://api.telegram.org/bot{token}/savePreparedInlineMessage"
        payload = {
            "user_id": int(user_id),
            "allow_user_chats": True,
            "allow_group_chats": False,
            "result": {
                "type": "article",
                "id": str(invite_token),
                "title": "Приглашение в Qweser",
                "input_message_content": {
                    "message_text": (
                        f'Приглашаю в дашборд <b>Qweser</b> — нажми <a href="{escaped_url}">Start</a> '
                        f"(ссылка действует 24 часа)."
                    ),
                    "parse_mode": "HTML",
                    "link_preview_options": {"is_disabled": True},
                },
            },
        }
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.post(url, json=payload)
            try:
                data = resp.json()
            except ValueError:
                data = None

            if resp.is_success and isinstance(data, dict) and data.get("ok") is True:
                result_obj = data.get("result")
                if isinstance(result_obj, dict) and result_obj.get("id"):
                    return str(result_obj["id"]), None

            raw_desc = (
                data.get("description")
                if isinstance(data, dict) and data.get("description")
                else resp.text[:200]
            )
            safe_desc = self._mask_token(raw_desc, token)
            logger.warning(
                "Telegram savePreparedInlineMessage failed (HTTP %s): %s",
                resp.status_code,
                safe_desc,
            )
            if "BOT_INLINE_DISABLED" in safe_desc.upper():
                return (
                    None,
                    "В боте отключён Inline Mode (@BotFather → Bot Settings → Inline Mode). Скопируйте ссылку вручную.",
                )
            return None, "Telegram временно не смог подготовить сообщение. Скопируйте ссылку кнопкой рядом."
        except Exception as exc:
            safe_err = self._mask_token(exc, token)
            logger.warning("Telegram savePreparedInlineMessage error: %s", safe_err)
            return None, "Не удалось связаться с Telegram для отправки. Скопируйте ссылку кнопкой рядом."

    async def save_prepared_invite_message(
        self,
        user_id: int,
        invite_token: str,
        invite_url: str,
    ) -> Optional[str]:
        prepared_id, _ = await self.save_prepared_invite_message_detailed(
            user_id=user_id,
            invite_token=invite_token,
            invite_url=invite_url,
        )
        return prepared_id


def _format_invite_response(
    inv: Dict[str, Any],
    bot_username: Optional[str],
    prepared_message_id: Optional[str] = None,
) -> Dict[str, Any]:
    token = inv["token"]
    url = f"https://t.me/{bot_username}?start=inv_{token}" if bot_username else f"/start inv_{token}"
    return {
        "token": token,
        "url": url,
        "share_text": INVITE_SHARE_TEXT,
        "prepared_message_id": prepared_message_id,
        "created_by": inv["created_by"],
        "creator_username": inv.get("creator_username"),
        "creator_first_name": inv.get("creator_first_name"),
        "created_at": inv["created_at"],
        "expires_at": inv["expires_at"],
    }


def create_app(
    reports_dir: Optional[Union[str, Path]] = None,
    static_dir: Optional[Union[str, Path]] = None,
    ws_poll_interval_sec: float = WS_POLL_INTERVAL_SEC,
    ws_keepalive_sec: float = WS_KEEPALIVE_INTERVAL_SEC,
    ws_auth_timeout_sec: float = WS_AUTH_TIMEOUT_SEC,
) -> FastAPI:
    app = FastAPI(
        title="Qweser Trading Dashboard API",
        version="2.0.0",
        docs_url="/api/docs" if is_dev_mode() else None,
        redoc_url=None,
        openapi_url="/api/openapi.json" if is_dev_mode() else None,
    )

    if is_dev_mode():
        app.add_middleware(
            CORSMiddleware,
            allow_origins=[
                "http://127.0.0.1:5173",
                "http://localhost:5173",
                "http://127.0.0.1:8080",
                "http://localhost:8080",
            ],
            allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=["*"],
        )

    tg_bridge = _TelegramBridgeHelper()
    user_store_holder: Dict[str, Optional[UserStore]] = {"store": None}

    # Active WS handles indexed by user_id
    ws_registry: Dict[int, Set[_WsSessionHandle]] = {}

    def _get_reader() -> DashboardDataReader:
        return DashboardDataReader(_resolve_reports_dir(reports_dir))

    def _get_user_store() -> UserStore:
        store = user_store_holder["store"]
        if store is None:
            store = UserStore(reports_dir=_resolve_reports_dir(reports_dir), auto_seed_env=True)
            user_store_holder["store"] = store
        return store

    def _ensure_dev_actor_in_store(user: Dict[str, Any]) -> UserStore:
        store = _get_user_store()
        if user.get("dev_mode"):
            store.ensure_super_admin(
                user["user_id"],
                username=user.get("username") or "dev",
                first_name=user.get("first_name") or "Developer",
            )
        return store

    def _auth_dep(
        x_telegram_init_data: Optional[str] = Header(default=None, alias="X-Telegram-Init-Data"),
    ) -> Dict[str, Any]:
        # Avoid eagerly creating reports/users.db in dev mode for pure read-only endpoints
        if is_dev_mode() and not (x_telegram_init_data or "").strip():
            return authenticate_dashboard_init_data(None)
        return authenticate_dashboard_init_data(
            x_telegram_init_data,
            user_store=_get_user_store(),
            reports_dir=_resolve_reports_dir(reports_dir),
        )

    async def _push_ws_permission_refresh(target_user_id: int, updated_user: Dict[str, Any]) -> None:
        handles = list(ws_registry.get(int(target_user_id), ()))
        if not handles:
            return
        await asyncio.gather(
            *(asyncio.wait_for(h.refresh(updated_user), timeout=WS_SEND_TIMEOUT_SEC) for h in handles),
            return_exceptions=True,
        )

    async def _close_ws_for_revoked_user(target_user_id: int) -> None:
        handles = list(ws_registry.get(int(target_user_id), ()))
        if not handles:
            return
        await asyncio.gather(
            *(asyncio.wait_for(h.revoke(), timeout=WS_CLOSE_TIMEOUT_SEC) for h in handles),
            return_exceptions=True,
        )

    def _map_access_error(exc: Exception) -> HTTPException:
        if isinstance(exc, PermissionDeniedError):
            return HTTPException(status_code=403, detail=str(exc))
        if isinstance(exc, NotFoundError):
            return HTTPException(status_code=404, detail=str(exc))
        if isinstance(exc, InviteLimitError):
            return HTTPException(status_code=429, detail=str(exc))
        if isinstance(exc, (InviteError, AccessError, ValueError)):
            return HTTPException(status_code=400, detail=str(exc))
        return HTTPException(status_code=500, detail="Internal access error")

    # Eagerly initialize users.db at startup in production (non-dev) mode so `reports/users.db`
    # always exists with seeded super_admin right when container starts.
    if not is_dev_mode():
        try:
            _get_user_store()
        except Exception as exc:
            logger.warning("Could not initialize users.db at startup: %s", exc)

    # ------------------------------------------------------------------
    # Public & Core Trading Endpoints
    # ------------------------------------------------------------------

    @app.get("/api/health")
    def health() -> Dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/me")
    def me(
        user: Dict[str, Any] = Depends(_auth_dep),
    ) -> Dict[str, Any]:
        return build_me_payload(user)

    @app.get("/api/overview")
    def overview(
        user: Dict[str, Any] = Depends(_auth_dep),
    ) -> Dict[str, Any]:
        can_view_tech = bool(user["permissions"].get("can_view_tech", False))
        can_view_account = bool(user["permissions"].get("can_view_account", False))
        reader = _get_reader()
        dedup_cnt: Optional[int] = None
        if not can_view_account:
            dedup_pos = sanitize_positions_for_user(
                reader.get_positions(account="all"),
                can_view_tech=can_view_tech,
                can_view_account=False,
            )
            dedup_cnt = dedup_pos["count"]
        return sanitize_overview_for_user(
            reader.get_overview(),
            can_view_tech=can_view_tech,
            can_view_account=can_view_account,
            dedup_open_count=dedup_cnt,
        )

    @app.get("/api/positions")
    def positions(
        account: str = Query(default="all"),
        user: Dict[str, Any] = Depends(_auth_dep),
    ) -> Dict[str, Any]:
        can_view_tech = bool(user["permissions"].get("can_view_tech", False))
        can_view_account = bool(user["permissions"].get("can_view_account", False))
        eff_acc = account if can_view_account else "all"
        return sanitize_positions_for_user(
            _get_reader().get_positions(account=eff_acc),
            can_view_tech=can_view_tech,
            can_view_account=can_view_account,
        )

    @app.get("/api/history")
    def history(
        account: str = Query(default="all"),
        result: str = Query(default="all", pattern="^(all|win|loss)$"),
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        user: Dict[str, Any] = Depends(_auth_dep),
    ) -> Dict[str, Any]:
        can_view_tech = bool(user["permissions"].get("can_view_tech", False))
        can_view_account = bool(user["permissions"].get("can_view_account", False))
        return sanitize_history_for_user(
            reader=_get_reader(),
            account=account,
            result=result,
            limit=limit,
            offset=offset,
            can_view_tech=can_view_tech,
            can_view_account=can_view_account,
        )

    @app.get("/api/stats")
    def stats(
        account: str = Query(default="all"),
        user: Dict[str, Any] = Depends(_auth_dep),
    ) -> Dict[str, Any]:
        can_view_tech = bool(user["permissions"].get("can_view_tech", False))
        can_view_account = bool(user["permissions"].get("can_view_account", False))
        return sanitize_stats_for_user(
            reader=_get_reader(),
            account=account,
            can_view_tech=can_view_tech,
            can_view_account=can_view_account,
        )

    @app.get("/api/equity")
    def equity(
        account: str = Query(default="all"),
        days: int = Query(default=30, ge=1, le=365),
        user: Dict[str, Any] = Depends(_auth_dep),
    ) -> Dict[str, Any]:
        can_view_account = bool(user["permissions"].get("can_view_account", False))
        if not can_view_account:
            return sanitize_equity_for_user({"account": "all", "days": days}, can_view_account=False)
        return _get_reader().get_equity(account=account, days=days)

    @app.get("/api/events")
    def events(
        account: str = Query(default="all"),
        limit: int = Query(default=50, ge=1, le=300),
        user: Dict[str, Any] = Depends(_auth_dep),
    ) -> Dict[str, Any]:
        if not bool(user["permissions"].get("can_view_tech", False)):
            raise HTTPException(status_code=403, detail="Insufficient permissions to view technical events")
        return _get_reader().get_events(account=account, limit=limit)

    # ------------------------------------------------------------------
    # Multi-User RBAC & Invite Management Endpoints
    # ------------------------------------------------------------------

    @app.get("/api/access/summary")
    async def access_summary(
        user: Dict[str, Any] = Depends(_auth_dep),
    ) -> Dict[str, Any]:
        perms = user["permissions"]
        if not perms.get("can_invite") and not perms.get("can_manage_users"):
            raise HTTPException(status_code=403, detail="Insufficient permissions for access management")

        store = await asyncio.to_thread(_ensure_dev_actor_in_store, user)
        bot_uname = await tg_bridge.get_bot_username() if perms.get("can_invite") else None
        raw_invites = (
            await asyncio.to_thread(store.list_active_invites, actor_id=user["user_id"])
            if perms.get("can_invite")
            else []
        )
        invites_out = [_format_invite_response(inv, bot_uname) for inv in raw_invites]
        users_out = await asyncio.to_thread(store.list_users) if perms.get("can_manage_users") else []

        return {
            "me": build_me_payload(user),
            "invites": invites_out,
            "users": users_out,
        }

    @app.get("/api/access/users")
    async def list_access_users(
        user: Dict[str, Any] = Depends(_auth_dep),
    ) -> Dict[str, Any]:
        if not user["permissions"].get("can_manage_users"):
            raise HTTPException(status_code=403, detail="Insufficient permissions to list users")
        store = await asyncio.to_thread(_ensure_dev_actor_in_store, user)
        users_out = await asyncio.to_thread(store.list_users)
        return {"users": users_out}

    @app.post("/api/access/invites")
    async def create_access_invite(
        user: Dict[str, Any] = Depends(_auth_dep),
    ) -> Dict[str, Any]:
        if not user["permissions"].get("can_invite"):
            raise HTTPException(status_code=403, detail="Insufficient permissions to create invites")

        store = await asyncio.to_thread(_ensure_dev_actor_in_store, user)
        try:
            inv = await asyncio.to_thread(store.create_invite, user["user_id"], ttl_hours=24.0)
        except Exception as exc:
            raise _map_access_error(exc) from exc

        bot_uname = await tg_bridge.get_bot_username()
        invite_url = (
            f"https://t.me/{bot_uname}?start=inv_{inv['token']}"
            if bot_uname
            else f"/start inv_{inv['token']}"
        )
        prepared_message_id = await tg_bridge.save_prepared_invite_message(
            user_id=user["user_id"],
            invite_token=inv["token"],
            invite_url=invite_url,
        )
        return _format_invite_response(inv, bot_uname, prepared_message_id=prepared_message_id)

    @app.post("/api/access/invites/{token}/prepare")
    async def prepare_access_invite_share(
        token: str,
        user: Dict[str, Any] = Depends(_auth_dep),
    ) -> Dict[str, str]:
        if not user["permissions"].get("can_invite"):
            raise HTTPException(status_code=403, detail="Insufficient permissions to share invites")

        store = await asyncio.to_thread(_ensure_dev_actor_in_store, user)
        inv = await asyncio.to_thread(store.get_invite, token)
        if inv is None:
            raise HTTPException(status_code=404, detail="Приглашение не найдено")

        if inv["created_by"] != user["user_id"] and not user["permissions"].get("can_manage_users"):
            raise HTTPException(status_code=403, detail="Недостаточно прав для отправки этого приглашения")

        if inv["revoked"]:
            raise HTTPException(status_code=400, detail="Приглашение было отозвано")
        if inv["used_by"] is not None:
            raise HTTPException(status_code=400, detail="Приглашение уже использовано")

        raw_exp = str(inv.get("expires_at") or "").strip()
        if raw_exp.endswith("Z"):
            raw_exp = raw_exp[:-1] + "+00:00"
        try:
            exp_dt = datetime.fromisoformat(raw_exp)
            if exp_dt.tzinfo is None:
                exp_dt = exp_dt.replace(tzinfo=timezone.utc)
            else:
                exp_dt = exp_dt.astimezone(timezone.utc)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Некорректный срок действия приглашения") from exc

        if exp_dt <= datetime.now(timezone.utc):
            raise HTTPException(status_code=400, detail="Срок действия приглашения истёк")

        bot_uname = await tg_bridge.get_bot_username()
        if not bot_uname:
            raise HTTPException(
                status_code=502,
                detail="Не удалось определить username Telegram-бота. Скопируйте ссылку кнопкой рядом.",
            )

        invite_url = f"https://t.me/{bot_uname}?start=inv_{inv['token']}"
        prepared_id, err_detail = await tg_bridge.save_prepared_invite_message_detailed(
            user_id=user["user_id"],
            invite_token=inv["token"],
            invite_url=invite_url,
        )
        if not prepared_id:
            raise HTTPException(
                status_code=502,
                detail=err_detail or "Не удалось подготовить сообщение в Telegram. Скопируйте ссылку кнопкой рядом.",
            )
        return {"prepared_message_id": prepared_id}

    @app.delete("/api/access/invites/{token}")
    async def revoke_access_invite(
        token: str,
        user: Dict[str, Any] = Depends(_auth_dep),
    ) -> Dict[str, Any]:
        store = await asyncio.to_thread(_ensure_dev_actor_in_store, user)
        try:
            inv = await asyncio.to_thread(store.revoke_invite, user["user_id"], token)
        except Exception as exc:
            raise _map_access_error(exc) from exc
        return {"status": "revoked", "token": inv["token"]}

    @app.patch("/api/access/users/{target_user_id}/flags")
    async def update_user_flag(
        target_user_id: int,
        body: UpdateFlagRequest,
        user: Dict[str, Any] = Depends(_auth_dep),
    ) -> Dict[str, Any]:
        if not user["permissions"].get("can_manage_users"):
            raise HTTPException(status_code=403, detail="Insufficient permissions to manage user flags")

        store = await asyncio.to_thread(_ensure_dev_actor_in_store, user)
        try:
            updated = await asyncio.to_thread(
                store.set_user_flag, user["user_id"], target_user_id, body.flag, body.enabled
            )
        except Exception as exc:
            raise _map_access_error(exc) from exc

        await tg_bridge.sync_user_commands(updated)
        await _push_ws_permission_refresh(target_user_id, updated)
        return {"user": updated}

    @app.patch("/api/access/users/{target_user_id}/role")
    async def update_user_role(
        target_user_id: int,
        body: UpdateRoleRequest,
        user: Dict[str, Any] = Depends(_auth_dep),
    ) -> Dict[str, Any]:
        if not user["permissions"].get("can_manage_admins"):
            raise HTTPException(status_code=403, detail="Only super_admin can change user roles")

        store = await asyncio.to_thread(_ensure_dev_actor_in_store, user)
        try:
            updated = await asyncio.to_thread(
                store.set_user_role, user["user_id"], target_user_id, body.role
            )
        except Exception as exc:
            raise _map_access_error(exc) from exc

        await tg_bridge.sync_user_commands(updated)
        await _push_ws_permission_refresh(target_user_id, updated)
        return {"user": updated}

    @app.delete("/api/access/users/{target_user_id}")
    async def delete_access_user(
        target_user_id: int,
        user: Dict[str, Any] = Depends(_auth_dep),
    ) -> Dict[str, Any]:
        if not user["permissions"].get("can_manage_users"):
            raise HTTPException(status_code=403, detail="Insufficient permissions to remove users")

        store = await asyncio.to_thread(_ensure_dev_actor_in_store, user)
        try:
            removed = await asyncio.to_thread(store.remove_user, user["user_id"], target_user_id)
        except Exception as exc:
            raise _map_access_error(exc) from exc

        await tg_bridge.delete_user_commands(target_user_id)
        await tg_bridge.send_notice(target_user_id, "🔒 Ваш доступ к боту Qweser закрыт.")
        await _close_ws_for_revoked_user(target_user_id)
        return {"status": "removed", "user_id": removed["user_id"]}

    # ------------------------------------------------------------------
    # Real-Time WebSocket Stream
    # ------------------------------------------------------------------

    @app.websocket("/api/ws")
    async def websocket_stream(websocket: WebSocket) -> None:
        await websocket.accept()

        # 1. First-message JSON auth handshake (never read initData from query string)
        try:
            auth_msg = await asyncio.wait_for(
                websocket.receive_json(),
                timeout=max(0.1, float(ws_auth_timeout_sec)),
            )
        except (asyncio.TimeoutError, WebSocketDisconnect, ValueError, RuntimeError):
            await _safe_ws_close(websocket, code=WS_CLOSE_UNAUTHORIZED, reason="Unauthorized")
            return

        if not isinstance(auth_msg, dict) or str(auth_msg.get("type") or "").strip().lower() != "auth":
            await _safe_ws_close(websocket, code=WS_CLOSE_UNAUTHORIZED, reason="Unauthorized")
            return

        raw_init = auth_msg.get("init_data")
        init_data_str = raw_init if isinstance(raw_init, str) else ""
        try:
            if is_dev_mode() and not init_data_str.strip():
                auth_user = await asyncio.to_thread(authenticate_dashboard_init_data, None)
            else:
                store = await asyncio.to_thread(_get_user_store)
                auth_user = await asyncio.to_thread(
                    authenticate_dashboard_init_data,
                    init_data_str,
                    user_store=store,
                    reports_dir=_resolve_reports_dir(reports_dir),
                )
        except HTTPException:
            await _safe_ws_close(websocket, code=WS_CLOSE_UNAUTHORIZED, reason="Unauthorized")
            return

        user_state: Dict[str, Any] = {
            "user_id": int(auth_user["user_id"]),
            "dev_mode": bool(auth_user.get("dev_mode", False)),
            "me": build_me_payload(auth_user),
            "revoked": False,
        }

        sub_state: Dict[str, Any] = {
            "account": _normalize_ws_account(auth_msg.get("account")),
            "equity_days": _clamp_ws_int(auth_msg.get("equity_days"), 30, 1, 365),
            "history_result": _normalize_ws_history_result(auth_msg.get("history_result")),
            "history_limit": _clamp_ws_int(auth_msg.get("history_limit"), 50, 1, 500),
            "history_offset": _clamp_ws_int(auth_msg.get("history_offset"), 0, 0, 100000),
            "events_limit": _clamp_ws_int(auth_msg.get("events_limit"), 50, 1, 300),
        }

        def _apply_optional_filters(msg: Dict[str, Any]) -> None:
            if "account" in msg:
                sub_state["account"] = _normalize_ws_account(msg.get("account"))
            if "equity_days" in msg:
                sub_state["equity_days"] = _clamp_ws_int(msg.get("equity_days"), sub_state["equity_days"], 1, 365)
            if "history_result" in msg:
                sub_state["history_result"] = _normalize_ws_history_result(msg.get("history_result"))
            if "history_limit" in msg:
                sub_state["history_limit"] = _clamp_ws_int(msg.get("history_limit"), sub_state["history_limit"], 1, 500)
            if "history_offset" in msg:
                sub_state["history_offset"] = _clamp_ws_int(msg.get("history_offset"), sub_state["history_offset"], 0, 100000)
            if "events_limit" in msg:
                sub_state["events_limit"] = _clamp_ws_int(msg.get("events_limit"), sub_state["events_limit"], 1, 300)

        resolved_reports = _resolve_reports_dir(reports_dir)
        send_lock = asyncio.Lock()
        sig_state: Dict[str, Any] = {"live": None, "db": None, "users": None}
        activity_state: Dict[str, float] = {"last": time.monotonic()}
        poll_interval = max(0.05, float(ws_poll_interval_sec))
        keepalive_interval = max(1.0, float(ws_keepalive_sec))
        activity_deadline = max(keepalive_interval * 2.5, 5.0)

        async def _send_json_safe(payload: Dict[str, Any]) -> None:
            async with send_lock:
                await asyncio.wait_for(
                    websocket.send_json(payload),
                    timeout=WS_SEND_TIMEOUT_SEC,
                )

        async def _send_full_snapshot(msg_type: str = "snapshot") -> None:
            if user_state["revoked"]:
                return
            snap_cfg = dict(sub_state)
            me_snap = dict(user_state["me"])
            can_view_tech = bool(me_snap["permissions"].get("can_view_tech", False))
            can_view_account = bool(me_snap["permissions"].get("can_view_account", False))
            live_sig_before, _, users_sig_before = await asyncio.to_thread(_stat_reports_signatures, resolved_reports)
            data = await asyncio.to_thread(
                _build_ws_full_data,
                DashboardDataReader(resolved_reports),
                snap_cfg,
                can_view_tech,
                can_view_account,
            )
            _, db_sig_after, _ = await asyncio.to_thread(_stat_reports_signatures, resolved_reports)
            sig_state["live"] = live_sig_before
            sig_state["db"] = db_sig_after
            sig_state["users"] = users_sig_before
            await _send_json_safe({
                "type": msg_type,
                "account": snap_cfg["account"],
                "server_time": _server_time_iso(),
                "me": me_snap,
                "data": data,
            })

        async def _handle_permission_refresh(updated_user: Dict[str, Any]) -> None:
            user_state["me"] = build_me_payload(updated_user)
            await _send_full_snapshot("snapshot")

        async def _handle_revoke() -> None:
            user_state["revoked"] = True
            await _safe_ws_close(websocket, code=WS_CLOSE_ACCESS_REVOKED, reason="Access revoked")

        ws_handle = _WsSessionHandle(
            refresh=_handle_permission_refresh,
            revoke=_handle_revoke,
        )
        uid = user_state["user_id"]
        ws_registry.setdefault(uid, set()).add(ws_handle)

        # 2. Send initial full snapshot right after successful auth
        try:
            await _send_full_snapshot("snapshot")
        except (WebSocketDisconnect, RuntimeError, ConnectionResetError, asyncio.TimeoutError):
            handles = ws_registry.get(uid)
            if handles is not None:
                handles.discard(ws_handle)
                if not handles:
                    ws_registry.pop(uid, None)
            return

        # 3. Background watcher for real-time trading updates + cross-process RBAC sync + keepalive
        async def _watcher_loop() -> None:
            last_ping_at = time.monotonic()
            consecutive_errors = 0
            while not user_state["revoked"]:
                try:
                    await asyncio.sleep(poll_interval)
                    if user_state["revoked"]:
                        return

                    now_m = time.monotonic()
                    if (now_m - activity_state["last"]) >= activity_deadline:
                        logger.warning(
                            "Closing stale WebSocket for user %s (no client activity for %.1fs)",
                            uid,
                            now_m - activity_state["last"],
                        )
                        user_state["revoked"] = True
                        await _safe_ws_close(websocket, code=1001, reason="Keepalive timeout")
                        return

                    cur_live, cur_db, cur_users = await asyncio.to_thread(_stat_reports_signatures, resolved_reports)

                    # Detect cross-process user/role/kick changes in reports/users.db
                    if not user_state["dev_mode"] and cur_users != sig_state["users"]:
                        sig_state["users"] = cur_users
                        fresh_user = await asyncio.to_thread(_get_user_store().get_user, uid)
                        if fresh_user is None:
                            await _handle_revoke()
                            return
                        new_me = build_me_payload(fresh_user)
                        if new_me["role"] != user_state["me"]["role"] or new_me["permissions"] != user_state["me"]["permissions"]:
                            user_state["me"] = new_me
                            await _send_full_snapshot("snapshot")
                            consecutive_errors = 0
                            continue

                    snap_cfg = dict(sub_state)
                    can_view_tech = bool(user_state["me"]["permissions"].get("can_view_tech", False))
                    can_view_account = bool(user_state["me"]["permissions"].get("can_view_account", False))

                    if cur_db != sig_state["db"]:
                        data = await asyncio.to_thread(
                            _build_ws_full_data,
                            DashboardDataReader(resolved_reports),
                            snap_cfg,
                            can_view_tech,
                            can_view_account,
                        )
                        _, db_sig_after, _ = await asyncio.to_thread(_stat_reports_signatures, resolved_reports)
                        sig_state["db"] = db_sig_after
                        sig_state["live"] = cur_live
                        await _send_json_safe({
                            "type": "db_update",
                            "account": snap_cfg["account"],
                            "server_time": _server_time_iso(),
                            "me": dict(user_state["me"]),
                            "data": data,
                        })
                    elif cur_live != sig_state["live"]:
                        sig_state["live"] = cur_live
                        data = await asyncio.to_thread(
                            _build_ws_live_data,
                            DashboardDataReader(resolved_reports),
                            snap_cfg,
                            can_view_tech,
                            can_view_account,
                        )
                        await _send_json_safe({
                            "type": "live",
                            "account": snap_cfg["account"],
                            "server_time": _server_time_iso(),
                            "data": data,
                        })

                    now_m = time.monotonic()
                    if (now_m - last_ping_at) >= keepalive_interval:
                        last_ping_at = now_m
                        await _send_json_safe({
                            "type": "ping",
                            "server_time": _server_time_iso(),
                        })

                    consecutive_errors = 0
                except asyncio.CancelledError:
                    raise
                except (WebSocketDisconnect, RuntimeError, ConnectionResetError, asyncio.TimeoutError):
                    return
                except (sqlite3.Error, OSError, Exception) as exc:
                    consecutive_errors += 1
                    logger.warning(
                        "WebSocket watcher error for user %s (%d/%d): %s",
                        uid,
                        consecutive_errors,
                        WS_WATCHER_MAX_CONSECUTIVE_ERRORS,
                        exc,
                    )
                    if consecutive_errors >= WS_WATCHER_MAX_CONSECUTIVE_ERRORS:
                        logger.error(
                            "WebSocket watcher failed closed for user %s after %d consecutive errors",
                            uid,
                            consecutive_errors,
                        )
                        await _handle_revoke()
                        return

        watcher_task = asyncio.create_task(_watcher_loop())
        try:
            while not user_state["revoked"] and not watcher_task.done():
                try:
                    msg = await websocket.receive_json()
                except ValueError:
                    continue
                if user_state["revoked"] or watcher_task.done():
                    break
                if not isinstance(msg, dict):
                    continue
                activity_state["last"] = time.monotonic()
                msg_type = str(msg.get("type") or "").strip().lower()
                if msg_type in ("subscribe", "refresh"):
                    if not user_state["dev_mode"]:
                        fresh_user = await asyncio.to_thread(_get_user_store().get_user, uid)
                        if fresh_user is None:
                            await _handle_revoke()
                            break
                        user_state["me"] = build_me_payload(fresh_user)
                    _apply_optional_filters(msg)
                    await _send_full_snapshot("snapshot")
                elif msg_type == "ping":
                    await _send_json_safe({
                        "type": "pong",
                        "server_time": _server_time_iso(),
                    })
                elif msg_type == "pong":
                    continue
        except (WebSocketDisconnect, RuntimeError, ConnectionResetError, asyncio.TimeoutError):
            pass
        finally:
            ws_registry.get(uid, set()).discard(ws_handle)
            if uid in ws_registry and not ws_registry[uid]:
                ws_registry.pop(uid, None)
            watcher_task.cancel()
            try:
                await watcher_task
            except (asyncio.CancelledError, Exception):
                pass

    # Mount built React SPA when dist/ exists
    resolved_static = _resolve_static_dir(static_dir).resolve()
    index_html = resolved_static / "index.html"
    if resolved_static.is_dir() and index_html.is_file():
        assets_dir = resolved_static / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa_fallback(full_path: str) -> FileResponse:
            cleaned = (full_path or "").lstrip("/")
            if cleaned == "api" or cleaned.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found")
            if cleaned:
                candidate = (resolved_static / cleaned).resolve()
                try:
                    if candidate.is_relative_to(resolved_static) and candidate.is_file():
                        return FileResponse(str(candidate))
                except ValueError:
                    pass
            return FileResponse(str(index_html))

    return app


app = create_app()
