"""
T16 (P1-4): Daily reset at 00:00 UTC must use a fresh broker account snapshot.

Policy (must NOT be changed):
- Daily loss limit base remains Balance at 00:00 UTC (NOT equity, NOT max(balance, equity)).

Requirements:
- Before resetting daily counters on UTC date rollover in tick() / process_ai_signals(),
  TradeManager must fetch a fresh account snapshot via broker.get_account_info(), update
  balance, and pass that fresh balance to reset_daily_counters_if_new_day(...).
- If broker.get_account_info() fails (raises / returns None / invalid balance) at day
  rollover, TradeManager must NOT freeze the stale SQLite balance as the new day's base
  and MUST block new entries until a fresh snapshot succeeds.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pytest

from risk_manager import RiskManager
from storage import TradeDatabase
from trade_manager import TradeManager


class _FakeSnapshotBroker:
    def __init__(
        self,
        db: TradeDatabase,
        live_balance: float,
        live_equity: Optional[float] = None,
        fail_account_info: Optional[Exception] = None,
        return_raw_info: Any = "__DEFAULT__",
    ) -> None:
        self.db = db
        self.live_balance = live_balance
        self.live_equity = live_balance if live_equity is None else live_equity
        self.fail_account_info = fail_account_info
        self.return_raw_info = return_raw_info
        self.account_info_calls: int = 0
        self.market_orders_placed: List[Dict[str, Any]] = []

    def get_account_info(self) -> Any:
        self.account_info_calls += 1
        if self.fail_account_info is not None:
            raise self.fail_account_info
        if self.return_raw_info != "__DEFAULT__":
            return self.return_raw_info
        state = self.db.get_account_state()
        self.db.update_account_state(balance=self.live_balance)
        state["balance"] = self.live_balance
        state["equity"] = self.live_equity
        return state

    def get_open_positions(self) -> List[Dict[str, Any]]:
        return self.db.get_open_positions()

    def get_pending_orders(self) -> List[Dict[str, Any]]:
        return self.db.get_pending_orders()

    def get_quotes(self, tickers: List[str]) -> Dict[str, Dict[str, Any]]:
        return {}

    def place_market_order(self, **kwargs: Any) -> Dict[str, Any]:
        self.market_orders_placed.append(kwargs)
        return {"id": 1, "success": True, **kwargs}


def _sample_signal() -> Dict[str, Any]:
    return {
        "ticker": "EURUSD=X",
        "symbol": "EUR/USD",
        "action": "LONG",
        "entry_price": 1.1000,
        "stop_loss": 1.0980,
        "take_profit": 1.1040,
        "confidence_score": 85.0,
        "risk_pips": 20.0,
        "spread_pips": 1.0,
    }


def test_daily_reset_uses_fresh_account_snapshot() -> None:
    """
    SQLite has stale balance=10000 for 2026-12-22.
    Live broker has balance=9640 (and equity=9900 to also verify Balance-at-00:00 policy).
    On UTC rollover to 2026-12-23, daily_start_balance must become 9640 (NOT 10000 and NOT 9900).
    """
    # Case A: tick() on UTC day rollover
    db_tick = TradeDatabase(db_path=":memory:", initial_balance=10000.0)
    db_tick.update_account_state(
        balance=10000.0,
        daily_start_balance=10000.0,
        daily_pnl=-100.0,
        daily_date_utc="2026-12-22",
        consecutive_losses=2,
    )
    broker_tick = _FakeSnapshotBroker(db=db_tick, live_balance=9640.0, live_equity=9900.0)
    rm = RiskManager(risk_per_trade_pct=1.0, daily_max_loss_pct=4.0, max_total_open_risk_pct=4.0)
    tm_tick = TradeManager(broker=broker_tick, risk_manager=rm)

    new_day = datetime(2026, 12, 23, 0, 1, tzinfo=timezone.utc)
    tm_tick.tick(now_utc=new_day)

    state_tick = db_tick.get_account_state()
    assert state_tick["daily_date_utc"] == "2026-12-23"
    assert state_tick["balance"] == pytest.approx(9640.0)
    assert state_tick["daily_start_balance"] == pytest.approx(9640.0)
    assert state_tick["daily_pnl"] == pytest.approx(0.0)
    assert state_tick["consecutive_losses"] == 0

    # Case B: process_ai_signals() on UTC day rollover
    db_sig = TradeDatabase(db_path=":memory:", initial_balance=10000.0)
    db_sig.update_account_state(
        balance=10000.0,
        daily_start_balance=10000.0,
        daily_pnl=-200.0,
        daily_date_utc="2026-12-22",
        consecutive_losses=1,
    )
    broker_sig = _FakeSnapshotBroker(db=db_sig, live_balance=9640.0, live_equity=9640.0)
    tm_sig = TradeManager(broker=broker_sig, risk_manager=rm)

    tm_sig.process_ai_signals([_sample_signal()], now_utc=new_day)
    state_sig = db_sig.get_account_state()
    assert state_sig["daily_date_utc"] == "2026-12-23"
    assert state_sig["balance"] == pytest.approx(9640.0)
    assert state_sig["daily_start_balance"] == pytest.approx(9640.0)
    assert len(broker_sig.market_orders_placed) == 1


@pytest.mark.parametrize(
    "fail_exc,raw_info",
    [
        (RuntimeError("MT5 IPC timeout"), "__DEFAULT__"),
        (None, None),
        (None, {"balance": 0.0, "equity": 0.0}),
        (None, {"balance": float("nan"), "equity": 9640.0}),
    ],
)
def test_daily_reset_failure_does_not_freeze_stale_balance_and_blocks_entry(
    fail_exc: Optional[Exception],
    raw_info: Any,
) -> None:
    """
    If get_account_info() fails or returns invalid balance at UTC day rollover:
    - daily_date_utc and daily_start_balance MUST NOT be updated with stale SQLite balance.
    - New entries MUST be blocked.
    - Once get_account_info() recovers with fresh balance=9640, daily_start_balance is set to 9640.
    """
    db = TradeDatabase(db_path=":memory:", initial_balance=10000.0)
    db.update_account_state(
        balance=10000.0,
        daily_start_balance=10000.0,
        daily_pnl=-360.0,
        daily_date_utc="2026-12-22",
    )
    broker = _FakeSnapshotBroker(
        db=db,
        live_balance=9640.0,
        live_equity=9640.0,
        fail_account_info=fail_exc,
        return_raw_info=raw_info,
    )
    rm = RiskManager(risk_per_trade_pct=1.0, daily_max_loss_pct=4.0, max_total_open_risk_pct=4.0)
    tm = TradeManager(broker=broker, risk_manager=rm)

    new_day = datetime(2026, 12, 23, 0, 2, tzinfo=timezone.utc)
    events_fail = tm.process_ai_signals([_sample_signal()], now_utc=new_day)

    state_after_fail = db.get_account_state()
    assert state_after_fail["daily_date_utc"] == "2026-12-22", (
        "Must NOT advance daily_date_utc when fresh snapshot failed"
    )
    assert state_after_fail["daily_start_balance"] == pytest.approx(10000.0)
    assert broker.market_orders_placed == [], "New entry MUST be blocked when daily reset snapshot fails"
    assert len(events_fail) > 0

    # Recovery: broker returns fresh snapshot balance=9640
    broker.fail_account_info = None
    broker.return_raw_info = "__DEFAULT__"
    tm.process_ai_signals([_sample_signal()], now_utc=new_day)

    state_after_ok = db.get_account_state()
    assert state_after_ok["daily_date_utc"] == "2026-12-23"
    assert state_after_ok["daily_start_balance"] == pytest.approx(9640.0)
    assert len(broker.market_orders_placed) == 1
