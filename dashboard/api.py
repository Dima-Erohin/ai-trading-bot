"""
Kronos Read-Only Dashboard & Telegram Mini App FastAPI server.

Serves:
- Public GET /api/health
- Telegram WebApp-authenticated read-only endpoints under /api/*
- Optional built React SPA static files from dashboard/web/dist
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from dashboard.auth import is_dev_mode, require_dashboard_auth
from dashboard.data_reader import DashboardDataReader

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_STATIC_DIR = PACKAGE_DIR / "web" / "dist"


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


def create_app(
    reports_dir: Optional[Union[str, Path]] = None,
    static_dir: Optional[Union[str, Path]] = None,
) -> FastAPI:
    app = FastAPI(
        title="Kronos Trading Dashboard API",
        version="1.0.0",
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
