"""
T14 (X-5): Kill-Switch must cancel all active server PENDING limit orders,
and TradeManager.resume() / Telegram /resume must preserve daily risk counters by default.
"""

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import pytest

from risk_manager import RiskManager
from storage import TradeDatabase
from telegram_bot import TelegramController
from trade_manager import TradeManager


class _FakeLimitBroker:
    manages_limit_orders_on_server = True
    manages_sl_tp_on_server = True

    def __init__(
        self,
        db: TradeDatabase,
        live_balance: float = 10000.0,
        live_equity: float = 9550.0,
        cancel_behavior: Optional[Dict[int, Any]] = None,
    ) -> None:
        self.db = db
        self.live_balance = live_balance
        self.live_equity = live_equity
        self.cancel_behavior = cancel_behavior or {}
        self.cancel_calls: List[Tuple[int, str]] = []
        self.market_orders_placed: List[Dict[str, Any]] = []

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
        return {t: {"bid": 1.0960, "ask": 1.0961, "mid": 1.09605} for t in tickers}

    def cancel_order(self, order_id: int, reason: str, now_utc: Any = None) -> bool:
        self.cancel_calls.append((order_id, reason))
        behavior = self.cancel_behavior.get(order_id)
        if isinstance(behavior, Exception):
            raise behavior
        if behavior == "FALSE_PENDING":
            return False
        if behavior == "FILLED_RACE":
            self.db.update_order_status(order_id, status="FILLED", filled_at_utc=now_utc)
            return False
        return self.db.update_order_status(order_id, status="CANCELLED", cancel_reason=reason) is not None

    def place_market_order(self, **kwargs: Any) -> Dict[str, Any]:
        self.market_orders_placed.append(kwargs)
        return {"id": 99, "success": True, **kwargs}


def _seed_pending_order(
    db: TradeDatabase,
    now: datetime,
    ticker: str = "EURUSD=X",
    symbol: str = "EUR/USD",
) -> int:
    return db.create_order(
        ticker=ticker,
        symbol=symbol,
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
        created_at_utc=now,
        expires_at_utc=now + timedelta(hours=4),
        meta={"mt5_order_ticket": 5001},
    )


def test_kill_switch_cancels_pending_orders() -> None:
    """
    With Equity drawdown -4.5% (daily limit 4.0%) and an active PENDING limit order:
    - tick() triggers Kill-Switch (is_paused=True), calls cancel_order(), leaves 0 PENDING orders.
    - process_ai_signals() also triggers Kill-Switch, cancels PENDING orders, and blocks new entries.
    """
    now = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)

    # 1. Via tick()
    db1 = TradeDatabase(db_path=":memory:", initial_balance=10000.0)
    db1.update_account_state(
        balance=10000.0,
        daily_start_balance=10000.0,
        daily_date_utc="2026-12-23",
    )
    order_id_1 = _seed_pending_order(db1, now)
    broker1 = _FakeLimitBroker(db=db1, live_balance=10000.0, live_equity=9550.0)
    rm = RiskManager(risk_per_trade_pct=1.0, daily_max_loss_pct=4.0, max_total_open_risk_pct=4.0)
    tm1 = TradeManager(broker=broker1, risk_manager=rm)

    events1 = tm1.tick(now_utc=now + timedelta(minutes=5))

    acc1 = db1.get_account_state()
    assert acc1["is_paused"] is True
    assert any(e["type"] == "KILL_SWITCH" for e in events1)
    assert any(
        e["type"] == "ORDER_CANCELLED"
        and e["data"].get("order_id") == order_id_1
        and e["data"].get("reason") == "KILL_SWITCH"
        for e in events1
    )
    assert len(broker1.cancel_calls) == 1
    assert broker1.cancel_calls[0] == (order_id_1, "KILL_SWITCH")
    assert db1.get_pending_orders() == []

    # 2. Via process_ai_signals()
    db2 = TradeDatabase(db_path=":memory:", initial_balance=10000.0)
    db2.update_account_state(
        balance=10000.0,
        daily_start_balance=10000.0,
        daily_date_utc="2026-12-23",
    )
    order_id_2 = _seed_pending_order(db2, now)
    broker2 = _FakeLimitBroker(db=db2, live_balance=10000.0, live_equity=9550.0)
    tm2 = TradeManager(broker=broker2, risk_manager=rm)

    signal = {
        "ticker": "GBPUSD=X",
        "symbol": "GBP/USD",
        "action": "LONG",
        "entry_price": 1.2500,
        "stop_loss": 1.2450,
        "take_profit": 1.2600,
        "confidence_score": 85.0,
        "risk_pips": 50.0,
        "spread_pips": 1.0,
    }
    events2 = tm2.process_ai_signals([signal], now_utc=now + timedelta(minutes=5))

    acc2 = db2.get_account_state()
    assert acc2["is_paused"] is True
    assert any(e["type"] == "KILL_SWITCH" for e in events2)
    assert any(e["type"] == "ORDER_CANCELLED" and e["data"].get("order_id") == order_id_2 for e in events2)
    assert db2.get_pending_orders() == []
    assert broker2.market_orders_placed == []


def test_kill_switch_cancel_isolates_errors_and_logs_order_error() -> None:
    """
    If cancelling one PENDING order raises an error or returns False (e.g. filled in race),
    Kill-Switch must isolate the failure, emit ORDER_ERROR, and still cancel remaining PENDING orders.
    """
    now = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)
    db = TradeDatabase(db_path=":memory:", initial_balance=10000.0)
    db.update_account_state(
        balance=10000.0,
        daily_start_balance=10000.0,
        daily_date_utc="2026-12-23",
    )
    oid_err = _seed_pending_order(db, now, ticker="EURUSD=X", symbol="EUR/USD")
    oid_filled = _seed_pending_order(db, now, ticker="USDJPY=X", symbol="USD/JPY")
    oid_ok = _seed_pending_order(db, now, ticker="GBPCHF=X", symbol="GBP/CHF")

    broker = _FakeLimitBroker(
        db=db,
        live_balance=10000.0,
        live_equity=9550.0,
        cancel_behavior={
            oid_err: RuntimeError("MT5 cancel timeout"),
            oid_filled: "FILLED_RACE",
        },
    )
    rm = RiskManager(risk_per_trade_pct=1.0, daily_max_loss_pct=4.0)
    tm = TradeManager(broker=broker, risk_manager=rm)

    events = tm.tick(now_utc=now + timedelta(minutes=5))

    assert db.get_account_state()["is_paused"] is True
    assert any(e["type"] == "KILL_SWITCH" for e in events)
    assert any(e["type"] == "ORDER_CANCELLED" and e["data"].get("order_id") == oid_ok for e in events)
    order_errors = [e for e in events if e["type"] == "ORDER_ERROR"]
    error_ids = {e["data"].get("order_id") for e in order_errors}
    assert oid_err in error_ids
    assert oid_filled in error_ids
    # oid_ok was cancelled despite prior errors
    assert db.get_order(oid_ok)["status"] == "CANCELLED"


def test_resume_preserves_daily_risk_counters_by_default() -> None:
    """
    TradeManager.resume() by default unpauses WITHOUT resetting daily_start_balance,
    daily_pnl, or consecutive_losses. Explicit reset_daily_counters=True resets them.
    TelegramBot._cmd_resume('') also preserves daily counters by default.
    """
    db = TradeDatabase(db_path=":memory:", initial_balance=10000.0)
    db.update_account_state(
        balance=9550.0,
        daily_start_balance=10000.0,
        daily_pnl=-450.0,
        daily_date_utc="2026-12-23",
        consecutive_losses=3,
        is_paused=True,
        pause_reason="Kill-Switch: дневная просадка -4.50%",
    )
    broker = _FakeLimitBroker(db=db, live_balance=9550.0, live_equity=9550.0)
    rm = RiskManager(risk_per_trade_pct=1.0, daily_max_loss_pct=4.0, max_consecutive_losses=3)
    tm = TradeManager(broker=broker, risk_manager=rm)

    # 1. Default resume() preserves all daily risk counters
    tm.resume()
    state = db.get_account_state()
    assert state["is_paused"] is False
    assert state["pause_reason"] is None
    assert state["daily_start_balance"] == pytest.approx(10000.0)
    assert state["daily_pnl"] == pytest.approx(-450.0)
    assert state["consecutive_losses"] == 3

    # 2. Telegram /resume without explicit reset flag also preserves counters
    tm.pause("MANUAL: Проверка")
    tg = TelegramController(bot_token="test", chat_id="1", trade_manager=tm, db=db)
    tg._cmd_resume("")
    state_tg = db.get_account_state()
    assert state_tg["is_paused"] is False
    assert state_tg["daily_start_balance"] == pytest.approx(10000.0)
    assert state_tg["daily_pnl"] == pytest.approx(-450.0)
    assert state_tg["consecutive_losses"] == 3

    # 3. Explicit resume(reset_daily_counters=True) resets counters & sets new daily base to current balance
    tm.pause("MANUAL: Сброс лимитов")
    tm.resume(reset_daily_counters=True)
    state_reset = db.get_account_state()
    assert state_reset["is_paused"] is False
    assert state_reset["pause_reason"] is None
    assert state_reset["daily_pnl"] == pytest.approx(0.0)
    assert state_reset["consecutive_losses"] == 0
    assert state_reset["daily_start_balance"] == pytest.approx(9550.0)
