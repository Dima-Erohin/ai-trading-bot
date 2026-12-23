"""
TDD regression tests for final cross-review seam defects S1–S5:
- S1: mt5linux==0.1.9 isolated with --no-deps (no pip ResolutionImpossible with rpyc==5.3.1/numpy/requests)
- S2: MT5Broker & PaperBroker propagate live/cached unrealized_pnl to RiskManager (T13)
- S3: DataProvider uses per-endpoint _ipc_lock matching MT5Broker (T17)
- S4: TradeManager retries Kill-Switch PENDING cancellation after 10018 MARKET_CLOSED / IPC failure (T14 + T24)
- S5: NewsFilter propagates backoff / Retry-After from thisweek to nextweek (T23)
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
import re
import threading
import time

import pytest
import requests

import config
from broker import PaperBroker
from data_provider import DataProvider
from mt5_bridge import get_mt5_lock
from mt5_broker import MT5Broker
from news_filter import FF_CALENDAR_URL, FF_NEXTWEEK_URL, NewsFilter
from risk_manager import RiskManager
from storage import TradeDatabase
from trade_manager import TradeManager


REPO_ROOT = Path(__file__).resolve().parent.parent


def _join_shell_continuations(text: str) -> List[str]:
    """Склеивает многострочные команды с обратным слешем `\\` в логические строки."""
    logical_lines: List[str] = []
    buf = ""
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            if buf:
                logical_lines.append(buf)
                buf = ""
            continue
        if stripped.endswith("\\"):
            buf += " " + stripped[:-1].strip()
        else:
            buf += " " + stripped
            logical_lines.append(buf.strip())
            buf = ""
    if buf:
        logical_lines.append(buf.strip())
    return logical_lines


def _split_pip_commands(logical_lines: List[str]) -> List[str]:
    """Извлекает отдельные вызовы `pip install ...` (разбивая цепочки && / ;)."""
    cmds: List[str] = []
    for line in logical_lines:
        for segment in re.split(r"&&|;", line):
            seg = segment.strip()
            if "pip install" in seg:
                cmds.append(seg)
    return cmds


# ==============================================================================
# S1: pip ResolutionImpossible for mt5linux==0.1.9
# ==============================================================================
def test_s1_mt5linux_isolated_with_no_deps_in_docker_and_requirements() -> None:
    # 1. Dockerfile.trader
    df_trader = (REPO_ROOT / "Dockerfile.trader").read_text(encoding="utf-8")
    trader_pip_cmds = _split_pip_commands(_join_shell_continuations(df_trader))
    mt5linux_cmds = [c for c in trader_pip_cmds if "mt5linux==0.1.9" in c]
    assert mt5linux_cmds, "Dockerfile.trader must install mt5linux==0.1.9"
    for cmd in mt5linux_cmds:
        assert "--no-deps" in cmd, f"Dockerfile.trader must pass --no-deps for mt5linux==0.1.9: {cmd}"
        assert "rpyc==5.3.1" not in cmd, f"Dockerfile.trader must not mix mt5linux==0.1.9 and rpyc==5.3.1: {cmd}"
        assert "numpy" not in cmd, f"Dockerfile.trader must not mix mt5linux==0.1.9 and numpy: {cmd}"
        assert "requests" not in cmd, f"Dockerfile.trader must not mix mt5linux==0.1.9 and requests: {cmd}"

    rpyc_cmds = [c for c in trader_pip_cmds if "rpyc==5.3.1" in c]
    assert rpyc_cmds, "Dockerfile.trader must install rpyc==5.3.1"
    for cmd in rpyc_cmds:
        assert "mt5linux" not in cmd, f"Dockerfile.trader mixes rpyc==5.3.1 with mt5linux: {cmd}"

    # 2. docker/mt5-wine/Dockerfile
    df_wine = (REPO_ROOT / "docker" / "mt5-wine" / "Dockerfile").read_text(encoding="utf-8")
    for line in df_wine.splitlines():
        if "rpyc==5.3.1" in line or "numpy==1.26.4" in line:
            assert "mt5linux==0.1.9" not in line, (
                f"docker/mt5-wine/Dockerfile must not group mt5linux==0.1.9 with rpyc==5.3.1/numpy==1.26.4: {line}"
            )

    # 3. docker/mt5-wine/entrypoint.sh (strict LF + separate --no-deps pip install)
    entrypoint_path = REPO_ROOT / "docker" / "mt5-wine" / "entrypoint.sh"
    raw_bytes = entrypoint_path.read_bytes()
    assert b"\r\n" not in raw_bytes, "docker/mt5-wine/entrypoint.sh must strictly use LF line endings"
    entrypoint_text = raw_bytes.decode("utf-8")
    ep_pip_cmds = _split_pip_commands(_join_shell_continuations(entrypoint_text))
    ep_main = [c for c in ep_pip_cmds if "MetaTrader5==5.0.45" in c]
    assert ep_main, "entrypoint.sh must install MetaTrader5==5.0.45"
    for cmd in ep_main:
        assert "rpyc==5.3.1" in cmd and "numpy==1.26.4" in cmd
        assert "mt5linux" not in cmd, f"entrypoint.sh must not install mt5linux in same command as rpyc/numpy: {cmd}"
    ep_mt5linux = [c for c in ep_pip_cmds if "mt5linux==0.1.9" in c]
    assert ep_mt5linux, "entrypoint.sh must install mt5linux==0.1.9 separately"
    for cmd in ep_mt5linux:
        assert "--no-deps" in cmd, f"entrypoint.sh must use --no-deps for mt5linux==0.1.9: {cmd}"
        assert "rpyc==5.3.1" not in cmd and "numpy==1.26.4" not in cmd

    # 4. requirements.txt: mt5linux==0.1.9 must not be a plain requirement line next to rpyc/numpy/requests
    req_text = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    has_no_deps_hint = False
    for raw_line in req_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        # Active uncommented line must never install mt5linux
        if not stripped.startswith("#"):
            assert "mt5linux" not in stripped.lower(), (
                f"requirements.txt must not actively install mt5linux (ResolutionImpossible): {stripped}"
            )
        else:
            # Even commented optional specs must not look like a plain `# mt5linux==0.1.9` req line without --no-deps
            if re.match(r"^#\s*mt5linux\b", stripped, re.IGNORECASE):
                pytest.fail(
                    f"requirements.txt has commented requirement line for mt5linux without --no-deps: {stripped}"
                )
            if "pip install" in stripped and "--no-deps" in stripped and "mt5linux==0.1.9" in stripped:
                has_no_deps_hint = True
    assert has_no_deps_hint, (
        "requirements.txt should explicitly document separate `pip install --no-deps mt5linux==0.1.9`"
    )


# ==============================================================================
# S2: Propagate real unrealized_pnl from MT5Broker & PaperBroker to RiskManager
# ==============================================================================
class _FakeMT5ForS2:
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_CONTEST = 1
    ACCOUNT_TRADE_MODE_REAL = 2
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    SYMBOL_TRADE_MODE_FULL = 4
    SYMBOL_TRADE_MODE_DISABLED = 0

    def __init__(self, balance: float, equity: float, live_positions: Optional[List[Any]] = None) -> None:
        self._balance = balance
        self._equity = equity
        self._positions = list(live_positions or [])
        self.fail_positions_get = False

    def initialize(self, *args: Any, **kwargs: Any) -> bool:
        return True

    def login(self, *args: Any, **kwargs: Any) -> bool:
        return True

    def terminal_info(self) -> Any:
        return SimpleNamespace(connected=True, trade_allowed=True)

    def account_info(self) -> Any:
        return SimpleNamespace(
            login=123456,
            server="Demo-Server",
            trade_mode=self.ACCOUNT_TRADE_MODE_DEMO,
            balance=self._balance,
            equity=self._equity,
            margin_free=self._equity,
            currency="USD",
            leverage=100,
            company="Demo Broker",
        )

    def shutdown(self) -> bool:
        return True

    def symbols_get(self) -> List[Any]:
        return [
            SimpleNamespace(name="EURUSD", visible=True, trade_mode=self.SYMBOL_TRADE_MODE_FULL),
            SimpleNamespace(name="AUDNZD", visible=True, trade_mode=self.SYMBOL_TRADE_MODE_FULL),
        ]

    def symbol_info(self, symbol: str) -> Any:
        return SimpleNamespace(
            name=symbol,
            visible=True,
            trade_mode=self.SYMBOL_TRADE_MODE_FULL,
            trade_tick_value=1.0,
            trade_tick_value_loss=1.0,
            trade_tick_size=0.00001,
            point=0.00001,
            digits=5,
            volume_min=0.01,
            volume_max=100.0,
            volume_step=0.01,
            trade_contract_size=100000.0,
            filling_mode=2,
        )

    def symbol_select(self, symbol: str, enable: bool = True) -> bool:
        return True

    def symbol_info_tick(self, symbol: str) -> Any:
        if symbol == "EURUSD":
            return SimpleNamespace(bid=1.1050, ask=1.1051, time=int(time.time()))
        return SimpleNamespace(bid=1.0800, ask=1.0801, time=int(time.time()))

    def positions_get(self, *args: Any, **kwargs: Any) -> Any:
        if self.fail_positions_get:
            return None
        return tuple(self._positions)

    def orders_get(self, *args: Any, **kwargs: Any) -> tuple:
        return ()

    def history_deals_get(self, *args: Any, **kwargs: Any) -> tuple:
        return ()

    def order_calc_profit(self, action: int, symbol: str, volume: float, price_open: float, price_close: float) -> float:
        # 1 standard lot = $10/pip (0.0001) -> $100,000 per 1.0 price move
        diff = (price_close - price_open) if action == self.ORDER_TYPE_BUY else (price_open - price_close)
        return diff * 100000.0 * volume

    def last_error(self) -> Tuple[int, str]:
        return (1, "OK")


def _build_mt5_broker_s2(
    monkeypatch: pytest.MonkeyPatch,
    balance: float,
    equity: float,
    live_profit: float,
    live_swap: float = 0.0,
) -> Tuple[MT5Broker, _FakeMT5ForS2, TradeDatabase]:
    now = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)
    db = TradeDatabase(db_path=":memory:", initial_balance=10000.0)
    db.update_account_state(
        balance=balance,
        daily_start_balance=10000.0,
        daily_date_utc="2026-12-23",
    )
    order_id = db.create_order(
        ticker="EURUSD=X",
        symbol="EUR/USD",
        direction="LONG",
        order_type="MARKET",
        status="FILLED",
        entry_price=1.1000,
        stop_loss=1.0950,
        take_profit=1.1150,
        lot_size=0.20,
        risk_amount=100.0,
        risk_pips=50.0,
        spread_pips=1.0,
        created_at_utc=now,
        filled_at_utc=now,
        meta={"mt5_ticket": 7001, "mt5_position_identifier": 7001, "broker_symbol": "EURUSD"},
    )
    db.create_position(
        order_id=order_id,
        ticker="EURUSD=X",
        symbol="EUR/USD",
        direction="LONG",
        entry_price=1.1000,
        initial_sl=1.0950,
        current_sl=1.0950,
        take_profit=1.1150,
        lot_size=0.20,
        risk_amount=100.0,
        risk_pips=50.0,
        spread_pips=1.0,
        opened_at_utc=now,
        meta={"mt5_ticket": 7001, "mt5_position_identifier": 7001, "broker_symbol": "EURUSD"},
    )

    live_pos = SimpleNamespace(
        ticket=7001,
        identifier=7001,
        magic=20261209,
        symbol="EURUSD",
        type=0,
        volume=0.20,
        price_open=1.1000,
        sl=1.0950,
        tp=1.1150,
        profit=live_profit,
        swap=live_swap,
    )
    fake_mt5 = _FakeMT5ForS2(balance=balance, equity=equity, live_positions=[live_pos])
    monkeypatch.setattr("mt5_broker.get_mt5_module", lambda **kwargs: fake_mt5)

    broker = MT5Broker(
        db=db,
        login=123456,
        password="secret",
        server="Demo-Server",
        magic_number=20261209,
    )
    # Гарантируем точный daily_start_balance=$10,000 для сценария T13 после connect()
    db.update_account_state(
        balance=balance,
        daily_start_balance=10000.0,
        daily_pnl=round(balance - 10000.0, 2),
        daily_date_utc="2026-12-23",
    )
    return broker, fake_mt5, db


def test_s2_mt5_broker_propagates_unrealized_pnl_to_risk_manager(monkeypatch: pytest.MonkeyPatch) -> None:
    rm = RiskManager(
        risk_per_trade_pct=1.0,
        daily_max_loss_pct=2.0,
        max_total_open_risk_pct=5.0,
        max_open_positions=5,
    )

    # Case 1: start=$10,000, limit -2% ($200), balance=$9,900, Pos #1 (risk=$100) has +$100 floating profit (equity=$10,000).
    # True downside to SL for Pos #1 is $200, leaving $0 daily budget -> Pos #2 ($100) MUST be REJECTED.
    broker1, fake_mt5_1, _ = _build_mt5_broker_s2(
        monkeypatch, balance=9900.0, equity=10000.0, live_profit=100.0, live_swap=0.0
    )
    broker1.reconcile_state(now_utc=datetime(2026, 12, 23, 12, 5, tzinfo=timezone.utc))
    open_pos_1 = broker1.get_open_positions()
    assert len(open_pos_1) == 1
    assert open_pos_1[0].get("unrealized_pnl") == pytest.approx(100.0)

    acc_1 = broker1.get_account_info()
    res_1 = rm.evaluate_trade_approval(
        ticker="AUDNZD=X",
        entry_price=1.0800,
        sl_pips=50.0,
        account_state=acc_1,
        open_positions=open_pos_1,
        pending_orders=[],
        risk_pct=1.0,
        direction="LONG",
        sl_price=1.0750,
        broker=broker1,
    )
    assert res_1["approved"] is False, f"Expected rejection when floating profit increases downside to SL: {res_1}"

    # Fallback check: when positions_get temporarily returns None (IPC glitch), cached unrealized_pnl still persists
    fake_mt5_1.fail_positions_get = True
    open_pos_1_cached = broker1.get_open_positions()
    assert open_pos_1_cached[0].get("unrealized_pnl") == pytest.approx(100.0)

    # Case 2: start=$10,000, limit -2% ($200), balance=$10,000, Pos #1 (risk=$100) has -$5.0 floating loss (equity=$9,995).
    # Cushion=$195, remaining downside for Pos #1 = $95 -> remaining budget = $100 -> Pos #2 ($100) MUST be APPROVED.
    broker2, _, _ = _build_mt5_broker_s2(
        monkeypatch, balance=10000.0, equity=9995.0, live_profit=-5.0, live_swap=0.0
    )
    broker2.reconcile_state(now_utc=datetime(2026, 12, 23, 12, 5, tzinfo=timezone.utc))
    open_pos_2 = broker2.get_open_positions()
    assert len(open_pos_2) == 1
    assert open_pos_2[0].get("unrealized_pnl") == pytest.approx(-5.0)

    acc_2 = broker2.get_account_info()
    res_2 = rm.evaluate_trade_approval(
        ticker="AUDNZD=X",
        entry_price=1.0800,
        sl_pips=50.0,
        account_state=acc_2,
        open_positions=open_pos_2,
        pending_orders=[],
        risk_pct=1.0,
        direction="LONG",
        sl_price=1.0750,
        broker=broker2,
    )
    assert res_2["approved"] is True, f"Expected approval without double-counting floating loss: {res_2}"


def test_s2_paper_broker_propagates_unrealized_pnl_to_risk_manager() -> None:
    now = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)
    db = TradeDatabase(db_path=":memory:", initial_balance=10000.0)
    db.update_account_state(
        balance=9900.0,
        daily_start_balance=10000.0,
        daily_date_utc="2026-12-23",
    )
    # Pos #1 LONG EURUSD @ 1.1000, SL 1.0950 (50 pips = $100 risk). Bid=1.1050 -> +50 pips -> +$100 unrealized_pnl.
    quotes = {
        "EURUSD=X": {"bid": 1.1050, "ask": 1.1051, "mid": 1.10505},
        "AUDNZD=X": {"bid": 1.0800, "ask": 1.0801, "mid": 1.08005},
    }
    broker = PaperBroker(db=db, quote_provider=lambda tickers: {t: quotes[t] for t in tickers if t in quotes})
    broker.place_market_order(
        ticker="EURUSD=X",
        symbol="EUR/USD",
        direction="LONG",
        entry_price=1.1000,
        stop_loss=1.0950,
        take_profit=1.1150,
        lot_size=0.20,
        risk_amount=100.0,
        risk_pips=50.0,
        spread_pips=1.0,
        now_utc=now,
    )
    open_pos = broker.get_open_positions()
    assert len(open_pos) == 1
    assert open_pos[0].get("unrealized_pnl") == pytest.approx(100.0)

    rm = RiskManager(
        risk_per_trade_pct=1.0,
        daily_max_loss_pct=2.0,
        max_total_open_risk_pct=5.0,
    )
    res = rm.evaluate_trade_approval(
        ticker="AUDNZD=X",
        entry_price=1.0800,
        sl_pips=50.0,
        account_state=broker.get_account_info(),
        open_positions=open_pos,
        pending_orders=[],
        risk_pct=1.0,
        usd_rates={"NZDUSD=X": 0.60},
    )
    assert res["approved"] is False


# ==============================================================================
# S3: DataProvider per-endpoint _ipc_lock (T17)
# ==============================================================================
def test_s3_data_provider_uses_per_endpoint_ipc_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MT5_BRIDGE_HOST", raising=False)
    monkeypatch.delenv("MT5_BRIDGE_PORT", raising=False)

    lock1 = get_mt5_lock(bridge_host="mt5-host-1", bridge_port=18812)
    lock2 = get_mt5_lock(bridge_host="mt5-host-2", bridge_port=18812)

    broker1 = SimpleNamespace(_ipc_lock=lock1, _server_utc_offset_hours=None)
    broker2 = SimpleNamespace(_ipc_lock=lock2, _server_utc_offset_hours=None)

    dp1 = DataProvider(source="mt5", mt5_broker=broker1, mt5_bridge_host="mt5-host-1", mt5_bridge_port=18812)
    dp2 = DataProvider(source="mt5", mt5_broker=broker2, mt5_bridge_host="mt5-host-2", mt5_bridge_port=18812)
    dp_native = DataProvider(source="mt5")

    assert getattr(dp1, "_ipc_lock", None) is lock1
    assert getattr(dp2, "_ipc_lock", None) is lock2
    assert dp1._ipc_lock is not dp2._ipc_lock
    assert dp1._ipc_lock is not config.MT5_IPC_LOCK
    assert dp2._ipc_lock is not config.MT5_IPC_LOCK
    assert getattr(dp_native, "_ipc_lock", None) is config.MT5_IPC_LOCK

    # Holding host1's lock AND global config.MT5_IPC_LOCK must NOT block dp2's detect_mt5_server_utc_offset_hours!
    now_epoch = int(time.time())
    fake_mt5_2 = SimpleNamespace(
        symbol_info_tick=lambda sym: SimpleNamespace(time=now_epoch + 7200, bid=1.10, ask=1.1001),
    )

    dp2_done = threading.Event()
    dp2_result: List[float] = []
    dp2_error: List[Exception] = []

    def _run_dp2() -> None:
        try:
            off = dp2.detect_mt5_server_utc_offset_hours(fake_mt5_2, probe_symbol="EURUSD")
            dp2_result.append(off)
        except Exception as exc:
            dp2_error.append(exc)
        finally:
            dp2_done.set()

    with dp1._ipc_lock, config.MT5_IPC_LOCK:
        th = threading.Thread(target=_run_dp2)
        th.start()
        completed = dp2_done.wait(timeout=2.0)
        th.join(timeout=2.0)

    assert completed is True, "dp2 was blocked while host1 lock / config.MT5_IPC_LOCK was held!"
    assert not dp2_error, f"dp2 raised unexpected error: {dp2_error}"
    assert dp2_result == [pytest.approx(2.0)]


# ==============================================================================
# S4: Kill-Switch retries PENDING cancellation after 10018 MARKET_CLOSED / IPC failure
# ==============================================================================
class _FakeMarketClosedBroker:
    manages_limit_orders_on_server = True
    manages_sl_tp_on_server = True

    def __init__(self, db: TradeDatabase, live_balance: float = 10000.0, live_equity: float = 9550.0) -> None:
        self.db = db
        self.live_balance = live_balance
        self.live_equity = live_equity
        self.market_open = False
        self.fail_ipc_once = False
        self.last_cancel_retcode: Optional[int] = None
        self.cancel_attempts: List[Tuple[int, str, Any]] = []

    def get_account_info(self) -> Dict[str, Any]:
        state = self.db.get_account_state()
        state["balance"] = self.live_balance
        state["equity"] = self.live_equity
        return state

    def get_open_positions(self) -> List[Dict[str, Any]]:
        return self.db.get_open_positions()

    def get_pending_orders(self) -> List[Dict[str, Any]]:
        return self.db.get_pending_orders()

    def get_quotes(self, tickers: List[str]) -> Dict[str, Dict[str, Any]]:
        quote_table = {
            "DE40": {"bid": 22050.0, "ask": 22052.0, "mid": 22051.0},
            "SWI20": {"bid": 12050.0, "ask": 12052.0, "mid": 12051.0},
            "EURUSD=X": {"bid": 1.0960, "ask": 1.0961, "mid": 1.09605},
        }
        return {t: quote_table.get(t, {"bid": 1.0960, "ask": 1.0961, "mid": 1.09605}) for t in tickers}

    def cancel_order(self, order_id: int, reason: str, now_utc: Any = None) -> bool:
        self.cancel_attempts.append((order_id, reason, now_utc))
        if self.fail_ipc_once:
            self.fail_ipc_once = False
            self.last_cancel_retcode = None
            raise RuntimeError("Transient MT5 IPC disconnect")
        if not self.market_open:
            self.last_cancel_retcode = 10018
            return False
        self.last_cancel_retcode = 10009
        return self.db.update_order_status(order_id, status="CANCELLED", cancel_reason=reason) is not None


def test_s4_kill_switch_retries_pending_cancel_after_market_closed_and_preserves_manual_pause() -> None:
    # 1. Kill-Switch during 10018 MARKET_CLOSED -> deferred -> retried and cancelled when market opens
    t_open_window = datetime(2026, 12, 23, 10, 0, tzinfo=timezone.utc)  # Wednesday 10:00 UTC (DE40 open schedule)
    db = TradeDatabase(db_path=":memory:", initial_balance=10000.0)
    db.update_account_state(
        balance=10000.0,
        daily_start_balance=10000.0,
        daily_date_utc="2026-12-23",
    )
    oid = db.create_order(
        ticker="DE40",
        symbol="DE40",
        direction="LONG",
        order_type="LIMIT",
        status="PENDING",
        entry_price=22000.0,
        stop_loss=21900.0,
        take_profit=22250.0,
        lot_size=0.10,
        risk_amount=100.0,
        risk_pips=100.0,
        spread_pips=1.5,
        created_at_utc=t_open_window - timedelta(minutes=30),
        expires_at_utc=t_open_window + timedelta(hours=8),
        meta={"mt5_order_ticket": 9001},
    )

    broker = _FakeMarketClosedBroker(db=db, live_balance=10000.0, live_equity=9550.0)
    broker.market_open = False  # Broker returns 10018 MARKET_CLOSED
    rm = RiskManager(risk_per_trade_pct=1.0, daily_max_loss_pct=4.0)
    tm = TradeManager(broker=broker, risk_manager=rm, market_closed_retry_cooldown_sec=300.0)

    # Tick 1: Kill-Switch activates, cancel returns 10018 MARKET_CLOSED -> order remains PENDING, account paused
    ev1 = tm.tick(now_utc=t_open_window)
    assert db.get_account_state()["is_paused"] is True
    assert any(e["type"] == "KILL_SWITCH" for e in ev1)
    assert len(db.get_pending_orders()) == 1
    assert len(broker.cancel_attempts) == 1

    # Tick 2 (within 300s cooldown, +60s): must respect MARKET_CLOSED cooldown and NOT spam cancel_order
    tm.tick(now_utc=t_open_window + timedelta(seconds=60))
    assert len(broker.cancel_attempts) == 1
    assert len(db.get_pending_orders()) == 1

    # Tick 3 (after cooldown + market open, +360s): must retry cancel_order and reach 0 PENDING
    broker.market_open = True
    ev3 = tm.tick(now_utc=t_open_window + timedelta(seconds=360))
    assert any(
        e["type"] == "ORDER_CANCELLED"
        and e["data"].get("order_id") == oid
        and e["data"].get("reason") == "KILL_SWITCH"
        for e in ev3
    )
    assert db.get_pending_orders() == []

    # 2. Kill-Switch during scheduled index nightly break (SWI20 closed at 22:30 UTC) -> opens at 09:00 UTC -> cancelled
    t_closed_sched = datetime(2026, 12, 22, 22, 30, tzinfo=timezone.utc)
    t_open_sched = datetime(2026, 12, 23, 9, 0, tzinfo=timezone.utc)
    db_sched = TradeDatabase(db_path=":memory:", initial_balance=10000.0)
    db_sched.update_account_state(
        balance=10000.0,
        daily_start_balance=10000.0,
        daily_date_utc="2026-12-22",
    )
    oid_sched = db_sched.create_order(
        ticker="SWI20",
        symbol="SWI20",
        direction="LONG",
        order_type="LIMIT",
        status="PENDING",
        entry_price=12000.0,
        stop_loss=11900.0,
        take_profit=12250.0,
        lot_size=0.10,
        risk_amount=100.0,
        risk_pips=100.0,
        spread_pips=1.5,
        created_at_utc=t_closed_sched - timedelta(hours=2),
        expires_at_utc=t_open_sched + timedelta(hours=8),
        meta={"mt5_order_ticket": 9002},
    )
    broker_sched = _FakeMarketClosedBroker(db=db_sched, live_balance=10000.0, live_equity=9550.0)
    broker_sched.market_open = True
    tm_sched = TradeManager(broker=broker_sched, risk_manager=rm)

    ev_night = tm_sched.tick(now_utc=t_closed_sched)
    assert db_sched.get_account_state()["is_paused"] is True
    assert any(e["type"] == "KILL_SWITCH" for e in ev_night)
    # Schedule is closed for SWI20 at 22:30 UTC -> cancel deferred, 0 attempts into closed market
    assert len(broker_sched.cancel_attempts) == 0
    assert len(db_sched.get_pending_orders()) == 1

    # Next day when SWI20 opens (09:00 UTC) -> tick() cancels it!
    # Keep daily_date_utc aligned so daily reset does not clear pause for this check
    db_sched.update_account_state(daily_date_utc="2026-12-23")
    ev_morning = tm_sched.tick(now_utc=t_open_sched)
    assert any(e["type"] == "ORDER_CANCELLED" and e["data"].get("order_id") == oid_sched for e in ev_morning)
    assert db_sched.get_pending_orders() == []

    # 2b. Transient IPC error on first Kill-Switch cancel -> retried and cancelled on next tick
    db_ipc = TradeDatabase(db_path=":memory:", initial_balance=10000.0)
    db_ipc.update_account_state(
        balance=10000.0,
        daily_start_balance=10000.0,
        daily_date_utc="2026-12-23",
    )
    oid_ipc = db_ipc.create_order(
        ticker="EURUSD=X",
        symbol="EUR/USD",
        direction="LONG",
        order_type="LIMIT",
        status="PENDING",
        entry_price=1.0950,
        stop_loss=1.0900,
        take_profit=1.1050,
        lot_size=0.20,
        risk_amount=100.0,
        risk_pips=50.0,
        spread_pips=1.0,
        created_at_utc=t_open_window,
        expires_at_utc=t_open_window + timedelta(hours=8),
        meta={"mt5_order_ticket": 9004},
    )
    broker_ipc = _FakeMarketClosedBroker(db=db_ipc, live_balance=10000.0, live_equity=9550.0)
    broker_ipc.market_open = True
    broker_ipc.fail_ipc_once = True
    tm_ipc = TradeManager(broker=broker_ipc, risk_manager=rm)

    ev_ipc_1 = tm_ipc.tick(now_utc=t_open_window)
    assert db_ipc.get_account_state()["is_paused"] is True
    assert any(e["type"] == "ORDER_ERROR" and e["data"].get("order_id") == oid_ipc for e in ev_ipc_1)
    assert len(db_ipc.get_pending_orders()) == 1

    ev_ipc_2 = tm_ipc.tick(now_utc=t_open_window + timedelta(minutes=1))
    assert any(e["type"] == "ORDER_CANCELLED" and e["data"].get("order_id") == oid_ipc for e in ev_ipc_2)
    assert db_ipc.get_pending_orders() == []

    # 3. Manual /pause without Kill-Switch MUST NOT cancel PENDING orders
    db_man = TradeDatabase(db_path=":memory:", initial_balance=10000.0)
    db_man.update_account_state(
        balance=10000.0,
        daily_start_balance=10000.0,
        daily_date_utc="2026-12-23",
    )
    db_man.create_order(
        ticker="EURUSD=X",
        symbol="EUR/USD",
        direction="LONG",
        order_type="LIMIT",
        status="PENDING",
        entry_price=1.0950,
        stop_loss=1.0900,
        take_profit=1.1050,
        lot_size=0.20,
        risk_amount=100.0,
        risk_pips=50.0,
        spread_pips=1.0,
        created_at_utc=t_open_window,
        expires_at_utc=t_open_window + timedelta(hours=8),
        meta={"mt5_order_ticket": 9003},
    )
    broker_man = _FakeMarketClosedBroker(db=db_man, live_balance=10000.0, live_equity=10000.0)
    broker_man.market_open = True
    tm_man = TradeManager(broker=broker_man, risk_manager=rm)
    tm_man.pause("MANUAL: Пауза пользователем")
    tm_man.tick(now_utc=t_open_window + timedelta(minutes=5))
    assert len(db_man.get_pending_orders()) == 1
    assert broker_man.cancel_attempts == []


# ==============================================================================
# S5: NewsFilter propagates backoff & Retry-After from thisweek to nextweek
# ==============================================================================
class _FakeHTTPResp:
    def __init__(self, status_code: int, payload: Any = None, headers: Optional[Dict[str, str]] = None):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            err = requests.HTTPError(f"HTTP {self.status_code}")
            err.response = self
            raise err

    def json(self) -> Any:
        return self._payload


def test_s5_news_filter_propagates_429_retry_after_and_network_backoff_to_nextweek(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime(2026, 5, 12, 10, 0, tzinfo=timezone.utc)

    # Case 1: HTTP 429 with Retry-After: 120 on thisweek during _prefetch_news_calendar()
    calls_429: List[str] = []

    def fake_get_429(url: str, headers: Optional[Dict[str, str]] = None, timeout: float = 8.0) -> _FakeHTTPResp:
        calls_429.append(url)
        if url == FF_CALENDAR_URL:
            return _FakeHTTPResp(429, payload=None, headers={"Retry-After": "120"})
        return _FakeHTTPResp(200, payload=[])

    monkeypatch.setattr("news_filter.requests.get", fake_get_429)

    nf_429 = NewsFilter(
        cache_path=tmp_path / "cache_429.json",
        overrides_path=tmp_path / "no_overrides.json",
        fail_closed_on_error=True,
    )
    db1 = TradeDatabase(db_path=":memory:", initial_balance=10000.0)
    tm1 = TradeManager(broker=PaperBroker(db=db1), risk_manager=RiskManager(), news_filter=nf_429)

    # Prefetch runs outside TradeManager._lock and hits 429 on thisweek
    tm1._prefetch_news_calendar(now)
    assert calls_429 == [FF_CALENDAR_URL]

    # Immediately inside TradeManager._lock: is_currency_blocked_by_news MUST make 0 HTTP calls to FF_NEXTWEEK_URL
    with tm1._lock:
        nf_429.is_currency_blocked_by_news("EURUSD=X", now_utc=now)
        nf_429.is_currency_blocked_by_news("EURUSD=X", now_utc=now + timedelta(seconds=60))

    assert [u for u in calls_429 if u == FF_NEXTWEEK_URL] == [], (
        f"Unexpected HTTP call to FF_NEXTWEEK_URL during Retry-After backoff: {calls_429}"
    )
    assert len(calls_429) == 1

    # After Retry-After (125s > 120s), fetch resumes
    nf_429.refresh(now_utc=now + timedelta(seconds=125))
    assert len(calls_429) == 2

    # Case 2: Network exception on thisweek during _prefetch_news_calendar()
    calls_net: List[str] = []

    def fake_get_net_err(url: str, headers: Optional[Dict[str, str]] = None, timeout: float = 8.0) -> _FakeHTTPResp:
        calls_net.append(url)
        if url == FF_CALENDAR_URL:
            raise requests.ConnectionError("DNS resolution timeout")
        return _FakeHTTPResp(200, payload=[])

    monkeypatch.setattr("news_filter.requests.get", fake_get_net_err)

    nf_net = NewsFilter(
        cache_path=tmp_path / "cache_net.json",
        overrides_path=tmp_path / "no_overrides.json",
        fail_closed_on_error=True,
    )
    db2 = TradeDatabase(db_path=":memory:", initial_balance=10000.0)
    tm2 = TradeManager(broker=PaperBroker(db=db2), risk_manager=RiskManager(), news_filter=nf_net)

    tm2._prefetch_news_calendar(now)
    assert calls_net == [FF_CALENDAR_URL]

    with tm2._lock:
        nf_net.is_currency_blocked_by_news("EURUSD=X", now_utc=now)
        nf_net.is_currency_blocked_by_news("EURUSD=X", now_utc=now + timedelta(seconds=120))

    assert [u for u in calls_net if u == FF_NEXTWEEK_URL] == [], (
        f"Unexpected HTTP call to FF_NEXTWEEK_URL during network backoff: {calls_net}"
    )
    assert len(calls_net) == 1
