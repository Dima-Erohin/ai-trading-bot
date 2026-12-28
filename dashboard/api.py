"""
Kronos Read-Only Dashboard & Telegram Mini App FastAPI server.

Serves:
- Public GET /api/health
- Telegram WebApp-authenticated read-only REST endpoints under /api/*
- Real-time authenticated WebSocket stream at WS /api/ws
- Optional built React SPA static files from dashboard/web/dist
"""

import asyncio
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from fastapi import Depends, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from dashboard.auth import (
    authenticate_dashboard_init_data,
    is_dev_mode,
    require_dashboard_auth,
)
from dashboard.data_reader import DashboardDataReader

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_STATIC_DIR = PACKAGE_DIR / "web" / "dist"

WS_AUTH_TIMEOUT_SEC = 5.0
WS_POLL_INTERVAL_SEC = 0.5
WS_KEEPALIVE_INTERVAL_SEC = 25.0
WS_CLOSE_UNAUTHORIZED = 4001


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


def _stat_reports_signatures(reports_dir: Path) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:
    """
    Collect lightweight (mtime_ns, size, ino) file signatures for two-tier WS pushing:
    - live_sig: .live_state.json and .heartbeat
    - db_sig: *.db and *.db-wal SQLite files
    Strictly read-only (never creates directories or files).
    """
    live_sig = (
        _stat_file_signature(reports_dir / ".live_state.json"),
        _stat_file_signature(reports_dir / ".heartbeat"),
    )

    db_entries = []
    if reports_dir.is_dir():
        try:
            with os.scandir(reports_dir) as it:
                for entry in it:
                    name = entry.name
                    if name.endswith(".db") or name.endswith(".db-wal"):
                        try:
                            st = entry.stat(follow_symlinks=True)
                            db_entries.append((name, int(st.st_mtime_ns), int(st.st_size), int(st.st_ino)))
                        except OSError:
                            continue
        except OSError:
            pass
    db_entries.sort(key=lambda item: item[0])
    return live_sig, tuple(db_entries)


def _build_ws_full_data(reader: DashboardDataReader, sub_state: Dict[str, Any]) -> Dict[str, Any]:
    acc = sub_state["account"]
    return {
        "overview": reader.get_overview(),
        "positions": reader.get_positions(account=acc),
        "equity": reader.get_equity(account=acc, days=sub_state["equity_days"]),
        "history": reader.get_history(
            account=acc,
            result=sub_state["history_result"],
            limit=sub_state["history_limit"],
            offset=sub_state["history_offset"],
        ),
        "stats": reader.get_stats(account=acc),
        "events": reader.get_events(account=acc, limit=sub_state["events_limit"]),
    }


def _build_ws_live_data(reader: DashboardDataReader, sub_state: Dict[str, Any]) -> Dict[str, Any]:
    acc = sub_state["account"]
    return {
        "overview": reader.get_overview(),
        "positions": reader.get_positions(account=acc),
    }


async def _safe_ws_close(websocket: WebSocket, code: int = WS_CLOSE_UNAUTHORIZED, reason: str = "Unauthorized") -> None:
    try:
        await websocket.close(code=code, reason=reason)
    except Exception:
        pass


def create_app(
    reports_dir: Optional[Union[str, Path]] = None,
    static_dir: Optional[Union[str, Path]] = None,
    ws_poll_interval_sec: float = WS_POLL_INTERVAL_SEC,
    ws_keepalive_sec: float = WS_KEEPALIVE_INTERVAL_SEC,
    ws_auth_timeout_sec: float = WS_AUTH_TIMEOUT_SEC,
) -> FastAPI:
    app = FastAPI(
        title="Kronos Trading Dashboard API",
        version="1.1.0",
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
            allow_methods=["GET"],
            allow_headers=["*"],
        )

    def _get_reader() -> DashboardDataReader:
        return DashboardDataReader(_resolve_reports_dir(reports_dir))

    @app.get("/api/health")
    def health() -> Dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/overview")
    def overview(
        _user: Dict[str, Any] = Depends(require_dashboard_auth),
    ) -> Dict[str, Any]:
        return _get_reader().get_overview()

    @app.get("/api/positions")
    def positions(
        account: str = Query(default="all"),
        _user: Dict[str, Any] = Depends(require_dashboard_auth),
    ) -> Dict[str, Any]:
        return _get_reader().get_positions(account=account)

    @app.get("/api/history")
    def history(
        account: str = Query(default="all"),
        result: str = Query(default="all", pattern="^(all|win|loss)$"),
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        _user: Dict[str, Any] = Depends(require_dashboard_auth),
    ) -> Dict[str, Any]:
        return _get_reader().get_history(
            account=account,
            result=result,
            limit=limit,
            offset=offset,
        )

    @app.get("/api/stats")
    def stats(
        account: str = Query(default="all"),
        _user: Dict[str, Any] = Depends(require_dashboard_auth),
    ) -> Dict[str, Any]:
        return _get_reader().get_stats(account=account)

    @app.get("/api/equity")
    def equity(
        account: str = Query(default="all"),
        days: int = Query(default=30, ge=1, le=365),
        _user: Dict[str, Any] = Depends(require_dashboard_auth),
    ) -> Dict[str, Any]:
        return _get_reader().get_equity(account=account, days=days)

    @app.get("/api/events")
    def events(
        account: str = Query(default="all"),
        limit: int = Query(default=50, ge=1, le=300),
        _user: Dict[str, Any] = Depends(require_dashboard_auth),
    ) -> Dict[str, Any]:
        return _get_reader().get_events(account=account, limit=limit)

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
            authenticate_dashboard_init_data(init_data_str)
        except HTTPException:
            await _safe_ws_close(websocket, code=WS_CLOSE_UNAUTHORIZED, reason="Unauthorized")
            return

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
        sig_state: Dict[str, Any] = {"live": None, "db": None}
        poll_interval = max(0.05, float(ws_poll_interval_sec))
        keepalive_interval = max(1.0, float(ws_keepalive_sec))

        async def _send_json_safe(payload: Dict[str, Any]) -> None:
            async with send_lock:
                await websocket.send_json(payload)

        async def _send_full_snapshot(msg_type: str = "snapshot") -> None:
            snap_cfg = dict(sub_state)
            live_sig_before, _ = await asyncio.to_thread(_stat_reports_signatures, resolved_reports)
            data = await asyncio.to_thread(_build_ws_full_data, DashboardDataReader(resolved_reports), snap_cfg)
            # Capture db_sig AFTER reading SQLite so WAL read-open side effects never cause a phantom db_update
            _, db_sig_after = await asyncio.to_thread(_stat_reports_signatures, resolved_reports)
            sig_state["live"] = live_sig_before
            sig_state["db"] = db_sig_after
            await _send_json_safe({
                "type": msg_type,
                "account": snap_cfg["account"],
                "server_time": _server_time_iso(),
                "data": data,
            })

        # 2. Send initial full snapshot right after successful auth
        try:
            await _send_full_snapshot("snapshot")
        except (WebSocketDisconnect, RuntimeError, ConnectionResetError):
            return

        # 3. Background watcher for two-level real-time pushes + keepalive ping
        async def _watcher_loop() -> None:
            last_ping_at = time.monotonic()
            while True:
                await asyncio.sleep(poll_interval)
                cur_live, cur_db = await asyncio.to_thread(_stat_reports_signatures, resolved_reports)
                snap_cfg = dict(sub_state)
                if cur_db != sig_state["db"]:
                    data = await asyncio.to_thread(
                        _build_ws_full_data,
                        DashboardDataReader(resolved_reports),
                        snap_cfg,
                    )
                    _, db_sig_after = await asyncio.to_thread(_stat_reports_signatures, resolved_reports)
                    sig_state["db"] = db_sig_after
                    sig_state["live"] = cur_live
                    await _send_json_safe({
                        "type": "db_update",
                        "account": snap_cfg["account"],
                        "server_time": _server_time_iso(),
                        "data": data,
                    })
                elif cur_live != sig_state["live"]:
                    sig_state["live"] = cur_live
                    data = await asyncio.to_thread(
                        _build_ws_live_data,
                        DashboardDataReader(resolved_reports),
                        snap_cfg,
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

        watcher_task = asyncio.create_task(_watcher_loop())
        try:
            while True:
                try:
                    msg = await websocket.receive_json()
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue
                msg_type = str(msg.get("type") or "").strip().lower()
                if msg_type == "subscribe":
                    _apply_optional_filters(msg)
                    await _send_full_snapshot("snapshot")
                elif msg_type == "refresh":
                    _apply_optional_filters(msg)
                    await _send_full_snapshot("snapshot")
                elif msg_type == "ping":
                    await _send_json_safe({
                        "type": "pong",
                        "server_time": _server_time_iso(),
                    })
                elif msg_type == "pong":
                    continue
        except (WebSocketDisconnect, RuntimeError, ConnectionResetError):
            pass
        finally:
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
