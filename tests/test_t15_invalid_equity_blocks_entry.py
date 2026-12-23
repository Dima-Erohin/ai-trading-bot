"""
T15 (X-6): Zero, negative, missing, or non-finite Equity must work fail-closed.

Requirements:
- If equity is passed and equity <= 0 (0.0 or negative), check_kill_switch MUST
  immediately return (True, reason mentioning equity <= 0) and block all new entries.
- If equity is missing (None) or non-finite (NaN, Inf, -Inf), RiskManager MUST NOT
  silently substitute balance as valid equity to approve trades (fail-closed).
- TradeManager.process_ai_signals() must also block new entries on any invalid/missing equity.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List

import pytest

from risk_manager import RiskManager
from trade_manager import TradeManager


class _StubBroker:
    def __init__(self, account_info: Dict[str, Any]) -> None:
        self._account_info = account_info
        self.market_orders_placed: List[Dict[str, Any]] = []
        self.limit_orders_placed: List[Dict[str, Any]] = []

    def get_account_info(self) -> Dict[str, Any]:
        return dict(self._account_info)

    def get_open_positions(self) -> List[Dict[str, Any]]:
        return []

    def get_pending_orders(self) -> List[Dict[str, Any]]:
        return []

    def place_market_order(self, **kwargs: Any) -> Dict[str, Any]:
        self.market_orders_placed.append(kwargs)
        return {"id": 1, "success": True, **kwargs}

    def place_limit_order(self, **kwargs: Any) -> Dict[str, Any]:
        self.limit_orders_placed.append(kwargs)
        return {"id": 1, "success": True, **kwargs}


def test_zero_negative_missing_equity_blocks_entry() -> None:
    """
    Verify equity = 0.0, -50.0, None, NaN, +Inf, -Inf:
    - In all cases evaluate_trade_approval rejects new entries (fail-closed).
    - For 0.0 and -50.0 check_kill_switch returns True with reason mentioning equity <= 0.
    """
    rm = RiskManager(
        risk_per_trade_pct=1.0,
        daily_max_loss_pct=4.0,
        max_total_open_risk_pct=4.0,
    )

    # 1. equity <= 0 -> immediate Kill-Switch + entry rejected
    for bad_eq in (0.0, -50.0):
        state = {
            "balance": 10000.0,
            "daily_start_balance": 10000.0,
            "daily_pnl": 0.0,
            "consecutive_losses": 0,
            "is_paused": False,
            "equity": bad_eq,
        }
        blocked, reason = rm.check_kill_switch(state)
        assert blocked is True, f"check_kill_switch must return True for equity={bad_eq}"
        assert "equity <= 0" in reason.lower(), f"Expected 'equity <= 0' in reason, got: {reason!r}"

        approval = rm.evaluate_trade_approval(
            ticker="EURUSD=X",
            entry_price=1.1000,
            sl_pips=20.0,
            account_state=state,
            open_positions=[],
            pending_orders=[],
        )
        assert approval["approved"] is False, f"Entry must be blocked for equity={bad_eq}"
        assert approval["lot_size"] == 0.0

    # 2. equity is None / NaN / Inf / -Inf -> fail-closed (no silent fallback to balance)
    for invalid_eq in (None, float("nan"), float("inf"), float("-inf")):
        state = {
            "balance": 10000.0,
            "daily_start_balance": 10000.0,
            "daily_pnl": 0.0,
            "consecutive_losses": 0,
            "is_paused": False,
            "equity": invalid_eq,
        }
        approval = rm.evaluate_trade_approval(
            ticker="EURUSD=X",
            entry_price=1.1000,
            sl_pips=20.0,
            account_state=state,
            open_positions=[],
            pending_orders=[],
        )
        assert approval["approved"] is False, f"Entry must be blocked fail-closed for equity={invalid_eq!r}"
        assert approval["lot_size"] == 0.0


def test_zero_negative_equity_kill_switch_without_daily_start_balance() -> None:
    """Even if daily_start_balance is absent, equity <= 0 must still trigger Kill-Switch."""
    rm = RiskManager(risk_per_trade_pct=1.0, daily_max_loss_pct=4.0)

    for bad_eq in (0.0, -0.01, -500.0):
        blocked, reason = rm.check_kill_switch({"balance": 10000.0, "equity": bad_eq})
        assert blocked is True
        assert "equity <= 0" in reason.lower()


@pytest.mark.parametrize(
    "account_info",
    [
        {"balance": 10000.0, "daily_start_balance": 10000.0, "equity": 0.0},
        {"balance": 10000.0, "daily_start_balance": 10000.0, "equity": -50.0},
        {"balance": 10000.0, "daily_start_balance": 10000.0, "equity": None},
        {"balance": 10000.0, "daily_start_balance": 10000.0, "equity": float("nan")},
        {"balance": 10000.0, "daily_start_balance": 10000.0, "equity": float("inf")},
        {"balance": 10000.0, "daily_start_balance": 10000.0},  # missing equity key from broker
    ],
)
def test_trade_manager_blocks_entry_on_invalid_or_missing_equity(account_info: Dict[str, Any]) -> None:
    """TradeManager.process_ai_signals must reject entries when broker snapshot has invalid/missing equity."""
    broker = _StubBroker(account_info)
    rm = RiskManager(risk_per_trade_pct=1.0, daily_max_loss_pct=4.0, max_total_open_risk_pct=4.0)
    tm = TradeManager(broker=broker, risk_manager=rm)

    signal = {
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
    events = tm.process_ai_signals(
        [signal],
        now_utc=datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc),
    )
    assert broker.market_orders_placed == []
    assert any(e["type"] == "SIGNAL_REJECTED_RISK" for e in events)
