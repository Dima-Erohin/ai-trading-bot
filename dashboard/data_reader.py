"""
Strictly read-only reader for Kronos Stage 1 & Stage 2 trader artifacts:
- .heartbeat
- .live_state.json
- mt5_demo_*.db and mt5_*.db SQLite databases (opened strictly with ?mode=ro URI)

Never creates directories or writes any files into REPORTS_DIR.
"""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

HEARTBEAT_STALE_SEC = 180.0


def open_readonly_connection(db_path: Union[str, Path], timeout: float = 5.0) -> sqlite3.Connection:
    """
    Open a SQLite database strictly in read-only URI mode (`mode=ro`).
    Also enforces `PRAGMA query_only = ON`.
    Falls back to `mode=ro&immutable=1` ONLY when reading a WAL DB on a read-only
    mount where SQLite cannot create a missing -shm file.
    """
    resolved = Path(db_path).resolve()
    uri = f"{resolved.as_uri()}?mode=ro"
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=timeout, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON;")
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1;").fetchone()
        return conn
    except sqlite3.OperationalError as exc:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            conn = None
        msg = str(exc).lower()
        is_ro_fs = (
            "readonly" in msg
            or "read-only" in msg
            or "attempt to write a readonly database" in msg
            or "erofs" in msg
        )
        if is_ro_fs:
            imm_uri = f"{resolved.as_uri()}?mode=ro&immutable=1"
            imm_conn: Optional[sqlite3.Connection] = None
            try:
                imm_conn = sqlite3.connect(imm_uri, uri=True, timeout=timeout, check_same_thread=False)
                imm_conn.row_factory = sqlite3.Row
                imm_conn.execute("PRAGMA query_only = ON;")
                imm_conn.execute("SELECT 1 FROM sqlite_master LIMIT 1;").fetchone()
                return imm_conn
            except Exception:
                if imm_conn is not None:
                    try:
                        imm_conn.close()
                    except Exception:
                        pass
                raise
        raise
    except Exception:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        raise


def _parse_iso_utc(raw: Any) -> Optional[datetime]:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None:
            return default
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_opt_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _safe_opt_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    try:
        if isinstance(val, int):
            return val
        f = float(val)
        return int(f) if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _safe_opt_str(val: Any) -> Optional[str]:
    if val is None or isinstance(val, (bool, dict, list)):
        return None
    text = str(val).strip()
    return text if text else None


def _safe_json_loads(raw: Any) -> Optional[Any]:
    if not raw or not isinstance(raw, str):
        return None
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return None


def _parse_scan_details(raw: Any) -> Optional[Dict[str, Any]]:
    """
    Safely parse and normalize `scan_runs.details_json` into a compact `scan_details`
    structure for technical users (`can_view_tech=True`).
    Returns None on NULL, empty string, malformed JSON, non-dict payloads, or legacy
    records without diagnostic summary fields.
    """
    parsed = _safe_json_loads(raw)
    if not isinstance(parsed, dict):
        return None

    feed_group = _safe_opt_str(parsed.get("feed_group"))
    data_source = _safe_opt_str(parsed.get("data_source"))
    live_spreads_count = _safe_opt_int(parsed.get("live_spreads_count"))

    screener_out: Optional[Dict[str, Optional[int]]] = None
    raw_screener = parsed.get("screener")
    if isinstance(raw_screener, dict):
        scr_norm = {
            "total_loaded": _safe_opt_int(raw_screener.get("total_loaded")),
            "low_vol_filtered": _safe_opt_int(raw_screener.get("low_vol_filtered")),
            "analyzed_count": _safe_opt_int(raw_screener.get("analyzed_count")),
        }
        if any(v is not None for v in scr_norm.values()):
            screener_out = scr_norm

    top_candidates_out: List[Dict[str, Any]] = []
    raw_candidates = parsed.get("top_candidates")
    if isinstance(raw_candidates, list):
        for pos, item in enumerate(raw_candidates, 1):
            if len(top_candidates_out) >= 6:
                break
            if not isinstance(item, dict):
                continue
            rank_val = _safe_opt_int(item.get("rank"))
            if rank_val is None or rank_val <= 0:
                rank_val = pos
            symbol = _safe_opt_str(item.get("symbol")) or _safe_opt_str(item.get("ticker")) or ""
            raw_dir = (_safe_opt_str(item.get("direction")) or "NEUTRAL").upper()
            direction = raw_dir if raw_dir in ("LONG", "SHORT", "NEUTRAL") else "NEUTRAL"
            raw_verdict = (_safe_opt_str(item.get("verdict")) or "NEUTRAL").upper()
            verdict = (
                raw_verdict
                if raw_verdict in ("ACTIONABLE", "WAITING", "REJECTED", "NEUTRAL")
                else "NEUTRAL"
            )
            reject_reason = _safe_opt_str(item.get("reject_reason"))
            raw_spread_src = (_safe_opt_str(item.get("spread_source")) or "").lower()
            spread_source = raw_spread_src if raw_spread_src in ("live", "static") else None

            top_candidates_out.append({
                "rank": rank_val,
                "symbol": symbol,
                "direction": direction,
                "verdict": verdict,
                "reject_reason": reject_reason,
                "confidence": _safe_opt_float(item.get("confidence")),
                "adx_1h": _safe_opt_float(item.get("adx_1h")),
                "r2": _safe_opt_float(item.get("r2")),
                "spread_pips": _safe_opt_float(item.get("spread_pips")),
                "spread_source": spread_source,
            })

    if (
        feed_group is None
        and data_source is None
        and live_spreads_count is None
        and screener_out is None
        and not top_candidates_out
    ):
        return None

    return {
        "feed_group": feed_group,
        "data_source": data_source,
        "live_spreads_count": live_spreads_count,
        "screener": screener_out,
        "top_candidates": top_candidates_out,
    }


def _safe_read_json_file(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _default_account_label(account_key: str) -> str:
    low = account_key.lower()
    if low == "demo_1pct":
        return "DEMO 1%"
    if low == "demo_2pct":
        return "DEMO 2%"
    if low == "primary":
        return "DEMO"
    return account_key.replace("_", " ").upper()


def _infer_account_key_from_db(
    db_path: Path,
    live_accounts: Dict[str, Any],
) -> str:
    stem = db_path.stem.strip()
    if stem.startswith("mt5_demo_") and stem != "mt5_demo_trades":
        return "demo_" + stem[len("mt5_demo_"):]

    # Single-demo / live DB (e.g. mt5_demo_trades.db or mt5_live_trades.db)
    # Try matching account_profile stored in positions or single live_state account.
    try:
        conn = open_readonly_connection(db_path)
        try:
            cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(positions)").fetchall()
            }
            if "account_profile" in cols:
                row = conn.execute(
                    "SELECT account_profile FROM positions "
                    "WHERE account_profile IS NOT NULL AND TRIM(account_profile) != '' "
                    "ORDER BY id DESC LIMIT 1"
                ).fetchone()
                if row and row["account_profile"]:
                    return str(row["account_profile"]).strip()
        finally:
            conn.close()
    except sqlite3.Error:
        pass

    if len(live_accounts) == 1:
        return next(iter(live_accounts.keys()))

    if stem.startswith("mt5_"):
        return stem[len("mt5_"):]
    return stem


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    try:
        return {
            str(r["name"])
            for r in conn.execute(f"PRAGMA table_info({table_name})").fetchall()
        }
    except sqlite3.Error:
        return set()


def _compute_stats_from_trades_and_equity(
    trades: List[Dict[str, Any]],
    equity_points: List[float],
    initial_balance: float = 10000.0,
) -> Dict[str, Any]:
    """Compute standardized performance metrics matching storage.py semantics (JSON-safe)."""
    max_dd_pct = 0.0
    max_dd_usd = 0.0
    if len(equity_points) >= 2:
        peak_eq = equity_points[0]
        for eq_val in equity_points:
            if eq_val > peak_eq:
                peak_eq = eq_val
            if peak_eq > 0.0:
                dd_u = peak_eq - eq_val
                dd_p = (dd_u / peak_eq) * 100.0
                if dd_u > max_dd_usd:
                    max_dd_usd = dd_u
                if dd_p > max_dd_pct:
                    max_dd_pct = dd_p

    trades_count = len(trades)
    if trades_count == 0:
        return {
            "trades_count": 0,
            "wins": 0,
            "losses": 0,
            "breakevens": 0,
            "winrate": 0.0,
            "total_r": 0.0,
            "total_usd": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_r": 0.0,
            "max_drawdown_pct": round(max_dd_pct, 2),
            "max_drawdown_usd": round(max_dd_usd, 2),
            "avg_spread_pips": 0.0,
            "avg_slippage_pips": 0.0,
            "total_commission": 0.0,
            "total_swap": 0.0,
        }

    r_vals = [_safe_float(t.get("pnl_r")) for t in trades]
    usd_vals = [_safe_float(t.get("pnl_usd")) for t in trades]
    spread_vals = [_safe_float(t.get("spread_pips")) for t in trades]
    slip_vals = [_safe_float(t.get("slippage_pips")) for t in trades]
    comm_vals = [_safe_float(t.get("commission")) for t in trades]
    swap_vals = [_safe_float(t.get("swap")) for t in trades]

    wins = sum(1 for r, u in zip(r_vals, usd_vals) if r > 0.0 or (r == 0.0 and u > 0.0))
    losses = sum(1 for r, u in zip(r_vals, usd_vals) if r < 0.0 or (r == 0.0 and u < 0.0))
    breakevens = trades_count - wins - losses
    winrate = round((wins / trades_count) * 100.0, 2)

    gross_profit_r = sum(r for r in r_vals if r > 0.0)
    gross_loss_r = abs(sum(r for r in r_vals if r < 0.0))
    profit_factor: Optional[float]
    if gross_loss_r > 1e-12:
        profit_factor = round(gross_profit_r / gross_loss_r, 4)
    elif gross_profit_r > 0.0:
        profit_factor = None  # Infinite (JSON-safe null; UI displays "∞")
    else:
        gross_profit_u = sum(u for u in usd_vals if u > 0.0)
        gross_loss_u = abs(sum(u for u in usd_vals if u < 0.0))
        if gross_loss_u > 1e-12:
            profit_factor = round(gross_profit_u / gross_loss_u, 4)
        elif gross_profit_u > 0.0:
            profit_factor = None
        else:
            profit_factor = 0.0

    # Max DD in R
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

    # Fallback USD/% drawdown from cumulative trade curve when < 2 equity snapshots
    if len(equity_points) < 2:
        cur_eq = initial_balance
        peak_eq = initial_balance
        for u in usd_vals:
            cur_eq += u
            if cur_eq > peak_eq:
                peak_eq = cur_eq
            if peak_eq > 0.0:
                dd_u = peak_eq - cur_eq
                dd_p = (dd_u / peak_eq) * 100.0
                if dd_u > max_dd_usd:
                    max_dd_usd = dd_u
                if dd_p > max_dd_pct:
                    max_dd_pct = dd_p

    return {
        "trades_count": trades_count,
        "wins": wins,
        "losses": losses,
        "breakevens": breakevens,
        "winrate": winrate,
        "total_r": round(sum(r_vals), 4),
        "total_usd": round(sum(usd_vals), 2),
        "profit_factor": profit_factor,
        "max_drawdown_r": round(max_dd_r, 4),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "max_drawdown_usd": round(max_dd_usd, 2),
        "avg_spread_pips": round(sum(spread_vals) / trades_count, 2),
        "avg_slippage_pips": round(sum(slip_vals) / trades_count, 2),
        "total_commission": round(sum(comm_vals), 2),
        "total_swap": round(sum(swap_vals), 2),
    }


def _classify_event_severity(event_type: str, status: Optional[str] = None) -> str:
    ev = (event_type or "").upper()
    st = (status or "").lower()
    if st == "error" or any(k in ev for k in ("ERROR", "FAIL", "KILL_SWITCH")):
        return "error"
    if st == "skipped" or any(k in ev for k in ("DEGRADED", "WARN", "CANCELLED", "EXPIRED")):
        return "warning"
    if st == "ok" or any(k in ev for k in ("RECOVERED", "FILLED", "BREAKEVEN", "CLOSED", "SCAN_OK")):
        return "success"
    return "info"


class DashboardDataReader:
    """Read-only facade over REPORTS_DIR (.heartbeat, .live_state.json, SQLite DBs)."""

    def __init__(self, reports_dir: Union[str, Path]) -> None:
        self.reports_dir = Path(reports_dir)

    def read_heartbeat(self) -> Optional[Dict[str, Any]]:
        return _safe_read_json_file(self.reports_dir / ".heartbeat")

    def read_live_state(self) -> Optional[Dict[str, Any]]:
        return _safe_read_json_file(self.reports_dir / ".live_state.json")

    def discover_databases(self) -> Dict[str, Path]:
        """Discover mt5_demo_*.db and mt5_*.db in reports_dir without creating anything."""
        if not self.reports_dir.is_dir():
            return {}
        live_state = self.read_live_state() or {}
        live_accounts = live_state.get("accounts") if isinstance(live_state.get("accounts"), dict) else {}

        candidates: List[Path] = []
        seen: set[Path] = set()
        for pattern in ("mt5_demo_*.db", "mt5_*.db"):
            for p in sorted(self.reports_dir.glob(pattern)):
                if p.is_file() and p not in seen:
                    seen.add(p)
                    candidates.append(p)

        discovered: Dict[str, Path] = {}
        for p in candidates:
            key = _infer_account_key_from_db(p, live_accounts)
            if key not in discovered:
                discovered[key] = p
        return discovered

    def _account_labels(self) -> Dict[str, str]:
        labels: Dict[str, str] = {}
        live = self.read_live_state() or {}
        hb = self.read_heartbeat() or {}
        for src in (hb, live):
            accs = src.get("accounts")
            if isinstance(accs, dict):
                for key, entry in accs.items():
                    if isinstance(entry, dict) and entry.get("label"):
                        labels[str(key)] = str(entry["label"])
        return labels

    def _select_databases(self, account: str) -> Dict[str, Path]:
        dbs = self.discover_databases()
        acc = (account or "all").strip()
        if not acc or acc.lower() == "all":
            return dbs
        if acc in dbs:
            return {acc: dbs[acc]}
        return {}

    def _read_db_account_fallback(self, db_path: Path) -> Tuple[Optional[float], int]:
        """Read balance & open position count from SQLite if .live_state.json is unavailable."""
        try:
            conn = open_readonly_connection(db_path)
            try:
                bal: Optional[float] = None
                open_cnt = 0
                if _table_exists(conn, "account_state"):
                    row = conn.execute("SELECT balance FROM account_state WHERE id = 1").fetchone()
                    if row is not None:
                        bal = _safe_opt_float(row["balance"])
                if _table_exists(conn, "positions"):
                    row = conn.execute(
                        "SELECT COUNT(*) AS cnt FROM positions WHERE status = 'OPEN'"
                    ).fetchone()
                    if row is not None:
                        open_cnt = int(row["cnt"] or 0)
                return bal, open_cnt
            finally:
                conn.close()
        except sqlite3.Error:
            return None, 0

    def _read_latest_scan_from_dbs(self, dbs: Dict[str, Path]) -> Optional[Dict[str, Any]]:
        latest: Optional[Dict[str, Any]] = None
        for db_path in dbs.values():
            try:
                conn = open_readonly_connection(db_path)
                try:
                    if not _table_exists(conn, "scan_runs"):
                        continue
                    row = conn.execute(
                        "SELECT * FROM scan_runs ORDER BY timestamp_utc DESC, id DESC LIMIT 1"
                    ).fetchone()
                    if row is None:
                        continue
                    d = dict(row)
                    if latest is None or str(d.get("timestamp_utc") or "") > str(latest.get("timestamp_utc") or ""):
                        latest = {
                            "timestamp_utc": d.get("timestamp_utc"),
                            "source": d.get("source"),
                            "status": d.get("status"),
                            "duration_sec": _safe_opt_float(d.get("duration_sec")),
                            "symbols_loaded": int(d.get("symbols_loaded") or 0),
                            "candidates_total": int(d.get("candidates_total") or 0),
                            "candidates_passed": int(d.get("candidates_passed") or 0),
                            "orders_opened": int(d.get("orders_opened") or 0),
                            "error_message": d.get("error_message"),
                        }
                finally:
                    conn.close()
            except sqlite3.Error:
                continue
        return latest

    # ------------------------------------------------------------------
    # Endpoint 1: /api/overview
    # ------------------------------------------------------------------

    def get_overview(self, now_utc: Optional[datetime] = None) -> Dict[str, Any]:
        now = now_utc or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        else:
            now = now.astimezone(timezone.utc)

        hb = self.read_heartbeat()
        live = self.read_live_state()
        dbs = self.discover_databases()

        hb_updated = _parse_iso_utc((hb or {}).get("updated_at_utc"))
        heartbeat_age_sec: Optional[float] = None
        if hb_updated is not None:
            heartbeat_age_sec = round(max(0.0, (now - hb_updated).total_seconds()), 2)

        hb_accounts = (hb or {}).get("accounts") if isinstance((hb or {}).get("accounts"), dict) else {}
        live_accounts = (live or {}).get("accounts") if isinstance((live or {}).get("accounts"), dict) else {}

        all_keys: List[str] = []
        for source_map in (live_accounts, hb_accounts, dbs):
            for k in source_map.keys():
                ks = str(k)
                if ks not in all_keys:
                    all_keys.append(ks)

        accounts_out: List[Dict[str, Any]] = []
        total_balance = 0.0
        total_equity = 0.0
        total_floating = 0.0
        total_margin_free = 0.0
        has_any_margin = False
        total_open_pos = 0

        for key in all_keys:
            le = live_accounts.get(key) if isinstance(live_accounts.get(key), dict) else {}
            he = hb_accounts.get(key) if isinstance(hb_accounts.get(key), dict) else {}

            balance = _safe_opt_float(le.get("balance"))
            equity = _safe_opt_float(le.get("equity"))
            floating_pnl = _safe_opt_float(le.get("floating_pnl"))
            margin_free = _safe_opt_float(le.get("margin_free"))
            open_positions = le.get("open_positions")
            open_cnt = len(open_positions) if isinstance(open_positions, list) else None

            if (balance is None or open_cnt is None) and key in dbs:
                db_bal, db_open = self._read_db_account_fallback(dbs[key])
                if balance is None:
                    balance = db_bal
                if open_cnt is None:
                    open_cnt = db_open

            bal_val = round(balance, 2) if balance is not None else 0.0
            eq_val = round(equity, 2) if equity is not None else bal_val
            fpnl_val = (
                round(floating_pnl, 2)
                if floating_pnl is not None
                else round(eq_val - bal_val, 2)
            )
            open_cnt_val = int(open_cnt or 0)

            mt5_connected = bool(
                he.get("mt5_connected")
                if "mt5_connected" in he
                else le.get("mt5_connected", False)
            )
            raw_status = str(
                he.get("status")
                or le.get("status")
                or ("ok" if mt5_connected else "offline")
            ).strip().lower()
            if heartbeat_age_sec is None or heartbeat_age_sec > HEARTBEAT_STALE_SEC:
                acc_status = "offline"
                mt5_connected = False
            else:
                acc_status = raw_status

            total_balance += bal_val
            total_equity += eq_val
            total_floating += fpnl_val
            if margin_free is not None:
                total_margin_free += margin_free
                has_any_margin = True
            total_open_pos += open_cnt_val

            accounts_out.append({
                "account": key,
                "label": str(le.get("label") or he.get("label") or _default_account_label(key)),
                "server": le.get("server"),
                "status": acc_status,
                "mt5_connected": mt5_connected,
                "last_tick_utc": he.get("last_tick_utc") or le.get("last_tick_utc"),
                "last_error": he.get("last_error") or le.get("last_error"),
                "balance": bal_val,
                "equity": eq_val,
                "floating_pnl": fpnl_val,
                "margin_free": round(margin_free, 2) if margin_free is not None else None,
                "open_positions_count": open_cnt_val,
            })

        # Determine overall service_status: online / degraded / offline
        stale = heartbeat_age_sec is None or heartbeat_age_sec > HEARTBEAT_STALE_SEC
        if stale or not accounts_out:
            service_status = "offline"
        else:
            ok_count = sum(
                1 for a in accounts_out if a["mt5_connected"] and a["status"] == "ok"
            )
            alive_count = sum(
                1 for a in accounts_out if a["mt5_connected"] and a["status"] != "error"
            )
            if ok_count == len(accounts_out):
                service_status = "online"
            elif alive_count > 0:
                service_status = "degraded"
            else:
                service_status = "offline"

        last_scan = (live or {}).get("last_scan")
        if not isinstance(last_scan, dict):
            last_scan = self._read_latest_scan_from_dbs(dbs)

        return {
            "service_status": service_status,
            "heartbeat_age_sec": heartbeat_age_sec,
            "updated_at_utc": (live or {}).get("updated_at_utc") or (hb or {}).get("updated_at_utc"),
            "broker_type": (live or {}).get("broker_type") or (hb or {}).get("broker_type"),
            "api_target": (live or {}).get("api_target"),
            "last_scan": last_scan,
            "accounts": accounts_out,
            "totals": {
                "balance": round(total_balance, 2),
                "equity": round(total_equity, 2),
                "floating_pnl": round(total_floating, 2),
                "margin_free": round(total_margin_free, 2) if has_any_margin else None,
                "open_positions_count": total_open_pos,
            },
        }

    # ------------------------------------------------------------------
    # Endpoint 2: /api/positions
    # ------------------------------------------------------------------

    def get_positions(self, account: str = "all") -> Dict[str, Any]:
        live = self.read_live_state() or {}
        live_accounts = live.get("accounts") if isinstance(live.get("accounts"), dict) else {}
        acc_filter = (account or "all").strip()

        positions_out: List[Dict[str, Any]] = []
        for acc_key, entry in live_accounts.items():
            if acc_filter.lower() != "all" and acc_key != acc_filter:
                continue
            if not isinstance(entry, dict):
                continue
            label = str(entry.get("label") or _default_account_label(acc_key))
            raw_list = entry.get("open_positions")
            if not isinstance(raw_list, list):
                continue
            for pos in raw_list:
                if not isinstance(pos, dict):
                    continue
                positions_out.append({
                    "account": acc_key,
                    "account_label": label,
                    "position_id": pos.get("position_id"),
                    "ticket": pos.get("ticket"),
                    "symbol": str(pos.get("symbol") or ""),
                    "broker_symbol": str(pos.get("broker_symbol") or pos.get("symbol") or ""),
                    "direction": str(pos.get("direction") or "").upper(),
                    "volume": round(_safe_float(pos.get("volume")), 4),
                    "entry_price": _safe_float(pos.get("entry_price")),
                    "current_price": _safe_opt_float(pos.get("current_price")),
                    "sl": _safe_float(pos.get("sl")),
                    "tp": _safe_float(pos.get("tp")),
                    "floating_pnl_usd": _safe_opt_float(pos.get("floating_pnl_usd")),
                    "floating_pnl_r": _safe_opt_float(pos.get("floating_pnl_r")),
                    "swap": round(_safe_float(pos.get("swap")), 2),
                    "commission": round(_safe_float(pos.get("commission")), 2),
                    "opened_at_utc": pos.get("opened_at_utc"),
                })

        positions_out.sort(key=lambda p: str(p.get("opened_at_utc") or ""), reverse=True)
        return {
            "account": acc_filter,
            "updated_at_utc": live.get("updated_at_utc"),
            "count": len(positions_out),
            "positions": positions_out,
        }

    # ------------------------------------------------------------------
    # Internal helper: read closed trades from a single DB
    # ------------------------------------------------------------------

    def _read_closed_trades_from_db(
        self,
        account_key: str,
        account_label: str,
        db_path: Path,
    ) -> List[Dict[str, Any]]:
        try:
            conn = open_readonly_connection(db_path)
            try:
                if not _table_exists(conn, "positions"):
                    return []
                cols = _table_columns(conn, "positions")
                rows = conn.execute(
                    """
                    SELECT * FROM positions
                    WHERE status = 'CLOSED'
                    ORDER BY closed_at_utc DESC, id DESC
                    """
                ).fetchall()
                trades: List[Dict[str, Any]] = []
                for r in rows:
                    d = dict(r)
                    meta = _safe_json_loads(d.get("meta_json"))
                    meta_dict = meta if isinstance(meta, dict) else {}

                    broker_sym = (
                        (d.get("broker_symbol") if "broker_symbol" in cols else None)
                        or meta_dict.get("broker_symbol")
                        or d.get("ticker")
                        or d.get("symbol")
                        or ""
                    )
                    raw_slip = d.get("slippage_pips") if "slippage_pips" in cols else None
                    if raw_slip is None or (_safe_float(raw_slip) == 0.0 and meta_dict.get("slippage_pips") is not None):
                        slippage = _safe_float(meta_dict.get("slippage_pips"), 0.0)
                    else:
                        slippage = _safe_float(raw_slip, 0.0)

                    trades.append({
                        "id": int(d.get("id") or 0),
                        "account": account_key,
                        "account_label": account_label,
                        "symbol": str(d.get("symbol") or d.get("ticker") or ""),
                        "broker_symbol": str(broker_sym),
                        "direction": str(d.get("direction") or "").upper(),
                        "volume": round(_safe_float(d.get("lot_size")), 4),
                        "entry_price": _safe_float(d.get("entry_price")),
                        "exit_price": _safe_opt_float(d.get("exit_price")),
                        "sl": _safe_opt_float(d.get("current_sl") if d.get("current_sl") is not None else d.get("initial_sl")),
                        "tp": _safe_opt_float(d.get("take_profit")),
                        "pnl_usd": round(_safe_float(d.get("pnl_usd")), 2),
                        "pnl_r": round(_safe_float(d.get("pnl_r")), 4),
                        "pips": _safe_opt_float(d.get("pnl_pips")),
                        "commission": round(_safe_float(d.get("commission") if "commission" in cols else 0.0), 2),
                        "swap": round(_safe_float(d.get("swap") if "swap" in cols else 0.0), 2),
                        "spread_pips": round(_safe_float(d.get("spread_pips")), 2),
                        "slippage_pips": round(slippage, 2),
                        "close_reason": str(d.get("exit_reason") or "CLOSED"),
                        "opened_at_utc": d.get("opened_at_utc"),
                        "closed_at_utc": d.get("closed_at_utc"),
                    })
                return trades
            finally:
                conn.close()
        except sqlite3.Error:
            return []

    # ------------------------------------------------------------------
    # Endpoint 3: /api/history
    # ------------------------------------------------------------------

    def get_history(
        self,
        account: str = "all",
        result: str = "all",
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any]:
        acc_filter = (account or "all").strip()
        res_filter = (result or "all").strip().lower()
        lim = max(1, min(500, int(limit)))
        off = max(0, int(offset))

        labels = self._account_labels()
        selected_dbs = self._select_databases(acc_filter)

        all_trades: List[Dict[str, Any]] = []
        for acc_key, db_path in selected_dbs.items():
            label = labels.get(acc_key) or _default_account_label(acc_key)
            all_trades.extend(self._read_closed_trades_from_db(acc_key, label, db_path))

        if res_filter == "win":
            all_trades = [
                t for t in all_trades
                if t["pnl_r"] > 0.0 or (t["pnl_r"] == 0.0 and t["pnl_usd"] > 0.0)
            ]
        elif res_filter == "loss":
            all_trades = [
                t for t in all_trades
                if t["pnl_r"] < 0.0 or (t["pnl_r"] == 0.0 and t["pnl_usd"] < 0.0)
            ]

        all_trades.sort(
            key=lambda t: (str(t.get("closed_at_utc") or ""), int(t.get("id") or 0)),
            reverse=True,
        )
        total = len(all_trades)
        page = all_trades[off : off + lim]

        return {
            "account": acc_filter,
            "result": res_filter,
            "total": total,
            "limit": lim,
            "offset": off,
            "trades": page,
        }

    # ------------------------------------------------------------------
    # Endpoint 4: /api/stats
    # ------------------------------------------------------------------

    def _read_equity_and_initial_balance(self, db_path: Path) -> Tuple[List[Tuple[str, float]], float]:
        try:
            conn = open_readonly_connection(db_path)
            try:
                initial_bal = 10000.0
                if _table_exists(conn, "account_state"):
                    row = conn.execute("SELECT initial_balance FROM account_state WHERE id = 1").fetchone()
                    if row is not None and row["initial_balance"] is not None:
                        initial_bal = _safe_float(row["initial_balance"], 10000.0)
                points: List[Tuple[str, float]] = []
                if _table_exists(conn, "equity_snapshots"):
                    rows = conn.execute(
                        "SELECT timestamp_utc, equity FROM equity_snapshots ORDER BY timestamp_utc ASC, id ASC"
                    ).fetchall()
                    points = [(str(r["timestamp_utc"]), _safe_float(r["equity"])) for r in rows]
                return points, initial_bal
            finally:
                conn.close()
        except sqlite3.Error:
            return [], 10000.0

    def get_stats(self, account: str = "all") -> Dict[str, Any]:
        acc_filter = (account or "all").strip()
        labels = self._account_labels()
        selected_dbs = self._select_databases(acc_filter)

        per_account: Dict[str, Dict[str, Any]] = {}
        combined_trades: List[Dict[str, Any]] = []
        eq_series_by_acc: Dict[str, List[Tuple[str, float]]] = {}
        initial_bal_sum = 0.0

        for acc_key, db_path in selected_dbs.items():
            label = labels.get(acc_key) or _default_account_label(acc_key)
            trades = self._read_closed_trades_from_db(acc_key, label, db_path)
            trades_chrono = sorted(
                trades,
                key=lambda t: (str(t.get("closed_at_utc") or ""), int(t.get("id") or 0)),
            )
            eq_pts, init_bal = self._read_equity_and_initial_balance(db_path)
            initial_bal_sum += init_bal
            eq_series_by_acc[acc_key] = eq_pts

            acc_stats = _compute_stats_from_trades_and_equity(
                trades=trades_chrono,
                equity_points=[eq for _, eq in eq_pts],
                initial_balance=init_bal,
            )
            acc_stats["label"] = label
            per_account[acc_key] = acc_stats
            combined_trades.extend(trades_chrono)

        combined_trades.sort(
            key=lambda t: (str(t.get("closed_at_utc") or ""), int(t.get("id") or 0))
        )

        # Build aligned combined equity series for portfolio-level Max DD
        combined_eq_points: List[float] = []
        if len(per_account) == 1:
            only_key = next(iter(per_account.keys()))
            combined_eq_points = [eq for _, eq in eq_series_by_acc.get(only_key, [])]
        elif len(per_account) > 1:
            all_ts = sorted({ts for pts in eq_series_by_acc.values() for ts, _ in pts})
            if all_ts:
                by_acc_maps = {k: dict(pts) for k, pts in eq_series_by_acc.items()}
                last_seen: Dict[str, Optional[float]] = {k: None for k in eq_series_by_acc}
                for ts in all_ts:
                    for k, m in by_acc_maps.items():
                        if ts in m:
                            last_seen[k] = m[ts]
                    if all(v is not None for v in last_seen.values()):
                        combined_eq_points.append(sum(float(v) for v in last_seen.values() if v is not None))

        summary = _compute_stats_from_trades_and_equity(
            trades=combined_trades,
            equity_points=combined_eq_points,
            initial_balance=initial_bal_sum if initial_bal_sum > 0 else 10000.0,
        )

        return {
            "account": acc_filter,
            "summary": summary,
            "accounts": per_account,
        }

    # ------------------------------------------------------------------
    # Endpoint 5: /api/equity
    # ------------------------------------------------------------------

    def get_equity(
        self,
        account: str = "all",
        days: int = 30,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        acc_filter = (account or "all").strip()
        days_clamped = max(1, min(365, int(days)))
        now = now_utc or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        else:
            now = now.astimezone(timezone.utc)
        since_iso = (now - timedelta(days=days_clamped)).isoformat(timespec="microseconds")

        selected_dbs = self._select_databases(acc_filter)
        series: Dict[str, List[Dict[str, Any]]] = {}

        for acc_key, db_path in selected_dbs.items():
            pts: List[Dict[str, Any]] = []
            try:
                conn = open_readonly_connection(db_path)
                try:
                    if _table_exists(conn, "equity_snapshots"):
                        rows = conn.execute(
                            """
                            SELECT timestamp_utc, balance, equity, floating_pnl, margin_free, open_positions_count
                            FROM equity_snapshots
                            WHERE timestamp_utc >= ?
                            ORDER BY timestamp_utc ASC, id ASC
                            """,
                            (since_iso,),
                        ).fetchall()
                        for r in rows:
                            pts.append({
                                "timestamp_utc": str(r["timestamp_utc"]),
                                "balance": round(_safe_float(r["balance"]), 2),
                                "equity": round(_safe_float(r["equity"]), 2),
                                "floating_pnl": round(_safe_float(r["floating_pnl"]), 2),
                                "margin_free": _safe_opt_float(r["margin_free"]),
                                "open_positions_count": int(r["open_positions_count"] or 0),
                            })
                finally:
                    conn.close()
            except sqlite3.Error:
                pts = []
            series[acc_key] = pts

        # Build timestamp-aligned combined array for multi-line Recharts
        all_timestamps = sorted({pt["timestamp_utc"] for pts in series.values() for pt in pts})
        lookup = {k: {pt["timestamp_utc"]: pt for pt in pts} for k, pts in series.items()}
        last_vals: Dict[str, Optional[float]] = {k: None for k in series}
        combined: List[Dict[str, Any]] = []

        for ts in all_timestamps:
            row_out: Dict[str, Any] = {"timestamp_utc": ts}
            total_eq = 0.0
            has_any = False
            for k in series:
                pt = lookup[k].get(ts)
                if pt is not None:
                    last_vals[k] = pt["equity"]
                if last_vals[k] is not None:
                    row_out[k] = last_vals[k]
                    total_eq += float(last_vals[k])
                    has_any = True
            if has_any:
                row_out["total_equity"] = round(total_eq, 2)
                combined.append(row_out)

        return {
            "account": acc_filter,
            "days": days_clamped,
            "series": series,
            "combined": combined,
        }

    # ------------------------------------------------------------------
    # Endpoint 6: /api/events
    # ------------------------------------------------------------------

    def get_events(self, account: str = "all", limit: int = 50) -> Dict[str, Any]:
        acc_filter = (account or "all").strip()
        lim = max(1, min(300, int(limit)))
        labels = self._account_labels()
        selected_dbs = self._select_databases(acc_filter)

        items: List[Dict[str, Any]] = []
        for acc_key, db_path in selected_dbs.items():
            label = labels.get(acc_key) or _default_account_label(acc_key)
            try:
                conn = open_readonly_connection(db_path)
                try:
                    if _table_exists(conn, "events_log"):
                        ev_rows = conn.execute(
                            """
                            SELECT id, timestamp_utc, event_type, ticker, message, payload_json
                            FROM events_log
                            ORDER BY timestamp_utc DESC, id DESC
                            LIMIT ?
                            """,
                            (lim,),
                        ).fetchall()
                        for r in ev_rows:
                            ev_type = str(r["event_type"] or "EVENT")
                            items.append({
                                "id": f"{acc_key}:event:{r['id']}",
                                "kind": "event",
                                "account": acc_key,
                                "account_label": label,
                                "timestamp_utc": str(r["timestamp_utc"] or ""),
                                "event_type": ev_type,
                                "severity": _classify_event_severity(ev_type),
                                "symbol": r["ticker"],
                                "message": str(r["message"] or ""),
                                "details": _safe_json_loads(r["payload_json"]),
                            })

                    if _table_exists(conn, "scan_runs"):
                        scan_cols = _table_columns(conn, "scan_runs")
                        has_details_json = "details_json" in scan_cols
                        details_col_sql = ", details_json" if has_details_json else ""
                        sc_rows = conn.execute(
                            f"""
                            SELECT id, timestamp_utc, source, status, duration_sec,
                                   symbols_loaded, candidates_total, candidates_passed,
                                   orders_opened, error_message{details_col_sql}
                            FROM scan_runs
                            ORDER BY timestamp_utc DESC, id DESC
                            LIMIT ?
                            """,
                            (lim,),
                        ).fetchall()
                        for r in sc_rows:
                            st = str(r["status"] or "ok").lower()
                            src = str(r["source"] or "modal").upper()
                            dur = _safe_opt_float(r["duration_sec"])
                            dur_str = f" ({dur:.1f}s)" if dur is not None else ""
                            err = r["error_message"]
                            raw_details = r["details_json"] if has_details_json else None
                            scan_details = _parse_scan_details(raw_details)
                            if st == "error" and err:
                                msg = f"{src} scan ERROR{dur_str}: {err}"
                            elif st == "skipped":
                                msg = f"{src} scan SKIPPED{dur_str}: {err or 'outside tradable session'}"
                            else:
                                msg = (
                                    f"{src} scan OK{dur_str}: "
                                    f"{int(r['symbols_loaded'] or 0)} sym, "
                                    f"{int(r['candidates_total'] or 0)} cand, "
                                    f"{int(r['candidates_passed'] or 0)} passed, "
                                    f"{int(r['orders_opened'] or 0)} opened"
                                )
                            ev_type = f"SCAN_{st.upper()}"
                            items.append({
                                "id": f"{acc_key}:scan:{r['id']}",
                                "kind": "scan",
                                "account": acc_key,
                                "account_label": label,
                                "timestamp_utc": str(r["timestamp_utc"] or ""),
                                "event_type": ev_type,
                                "severity": _classify_event_severity(ev_type, status=st),
                                "symbol": None,
                                "message": msg,
                                "details": {
                                    "source": r["source"],
                                    "status": st,
                                    "duration_sec": dur,
                                    "symbols_loaded": int(r["symbols_loaded"] or 0),
                                    "candidates_total": int(r["candidates_total"] or 0),
                                    "candidates_passed": int(r["candidates_passed"] or 0),
                                    "orders_opened": int(r["orders_opened"] or 0),
                                    "error_message": err,
                                    "meta": _safe_json_loads(raw_details),
                                },
                                "scan_details": scan_details,
                            })
                finally:
                    conn.close()
            except sqlite3.Error:
                continue

        items.sort(key=lambda e: (str(e.get("timestamp_utc") or ""), str(e.get("id") or "")), reverse=True)
        sliced = items[:lim]
        return {
            "account": acc_filter,
            "count": len(sliced),
            "events": sliced,
        }
