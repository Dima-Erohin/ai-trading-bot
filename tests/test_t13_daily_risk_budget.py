"""
T13 (P0-5): Remaining daily risk budget check without double-counting floating PnL.

Formula:
- equity_floor = daily_start_balance - daily_start_balance * (daily_max_loss_pct / 100.0)
- available_cushion = max(0.0, current_equity - equity_floor)
- remaining_open_downside:
    - if unrealized_pnl is known: max(0.0, position_risk_amount + unrealized_pnl)
    - if unrealized_pnl is unavailable: conservatively position_risk_amount
- remaining_daily_budget = (
      available_cushion
      - remaining_open_downside
      - pending_orders_risk
      - active_intents_reserved_risk
  )
- Require new_risk <= remaining_daily_budget in parallel with max_total_open_risk_pct.
"""

import pytest

from risk_manager import RiskManager


def test_remaining_daily_budget_40_rejects_192() -> None:
    """
    daily_start_balance = 10000, balance = 9640, equity = 9640, daily_max_loss_pct = 4.0
    -> equity_floor = 9600, remaining daily budget = $40.
    A new trade on US500 / DE40 risking $192.80 (2% of 9640) must be rejected,
    even though max_total_open_risk_pct = 6.0 would allow it.
    """
    rm = RiskManager(
        risk_per_trade_pct=2.0,
        daily_max_loss_pct=4.0,
        max_total_open_risk_pct=6.0,
        max_open_positions=5,
        max_per_currency=3,
    )
    account_state = {
        "balance": 9640.0,
        "equity": 9640.0,
        "daily_start_balance": 10000.0,
        "daily_pnl": -360.0,
        "consecutive_losses": 1,
        "is_paused": False,
    }
    # US500 with pip_size=1.0, tick_size=1.0, tick_value=1.0 -> $1/pip per 1.0 lot;
    # sl_pips=20.0 -> 2% of 9640 = $192.80 -> lot = floor(192.80 / 20, 0.01) = 9.64 -> exact risk $192.80
    us500_specs = {
        "tick_size": 1.0,
        "tick_value": 1.0,
        "contract_size": 1.0,
        "volume_min": 0.01,
        "volume_max": 50.0,
        "volume_step": 0.01,
    }

    rejected = rm.evaluate_trade_approval(
        ticker="US500",
        entry_price=5800.0,
        sl_pips=20.0,
        account_state=account_state,
        open_positions=[],
        pending_orders=[],
        symbol_specs=us500_specs,
    )
    assert rejected["approved"] is False
    assert rejected["lot_size"] == 0.0

    # DE40 also rejected under the same remaining $40 budget
    de40_specs = dict(us500_specs)
    rejected_de40 = rm.evaluate_trade_approval(
        ticker="DE40",
        entry_price=20000.0,
        sl_pips=20.0,
        account_state=account_state,
        open_positions=[],
        pending_orders=[],
        symbol_specs=de40_specs,
    )
    assert rejected_de40["approved"] is False

    # A trade risking <= $40 (e.g. 0.35% of 9640 = $33.74 -> floor 1.68 lots * $20 = $33.60 <= $40) is approved
    approved_small = rm.evaluate_trade_approval(
        ticker="US500",
        entry_price=5800.0,
        sl_pips=20.0,
        account_state=account_state,
        open_positions=[],
        pending_orders=[],
        risk_pct=0.35,
        symbol_specs=us500_specs,
    )
    assert approved_small["approved"] is True
    assert approved_small["risk_amount"] <= 40.0


def test_no_double_counting_floating_loss_in_daily_budget() -> None:
    """
    daily_start_balance = 10000, daily_max_loss_pct = 4.0 ($400 limit, floor = 9600).
    1 open position with initial risk = $200 currently at floating PnL = -$150:
    - equity = 9850 -> available_cushion = 9850 - 9600 = $250
    - remaining_open_downside = max(0, 200 + (-150)) = $50 (NOT $200!)
    - remaining_daily_budget = 250 - 50 = $200
    New trade risking $100 (within max_total_open_risk) MUST be approved;
    new trade risking $210 MUST be rejected.
    """
    rm = RiskManager(
        risk_per_trade_pct=1.0,
        daily_max_loss_pct=4.0,
        max_total_open_risk_pct=5.0,  # $500 open-risk cap
        max_open_positions=5,
        max_per_currency=2,
        commission_enabled=False,
    )
    account_state = {
        "balance": 10000.0,
        "equity": 9850.0,
        "daily_start_balance": 10000.0,
        "daily_pnl": 0.0,
        "consecutive_losses": 0,
        "is_paused": False,
    }
    open_positions = [
        {
            "id": 1,
            "ticker": "EURUSD=X",
            "symbol": "EUR/USD",
            "status": "OPEN",
            "current_sl": 1.0950,
            "risk_amount": 200.0,
            "unrealized_pnl": -150.0,
        }
    ]

    # Candidate with risk = $100 (1.0% of 10000, AUDNZD/GBPCHF uncorrelated with EUR/USD)
    # Using exact $10/pip per lot on GBPUSD with max_per_currency=2 -> 0.50 lot * 20p = $100
    usd_specs = {
        "tick_size": 0.0001,
        "tick_value": 10.0,
        "contract_size": 100000.0,
        "volume_min": 0.01,
        "volume_max": 50.0,
        "volume_step": 0.01,
    }
    res_100 = rm.evaluate_trade_approval(
        ticker="GBPCHF=X",
        entry_price=1.1200,
        sl_pips=20.0,
        account_state=account_state,
        open_positions=open_positions,
        pending_orders=[],
        risk_pct=1.0,
        symbol_specs=usd_specs,
    )
    assert res_100["approved"] is True
    assert res_100["risk_amount"] == pytest.approx(100.0)

    # Candidate with risk = $210 (2.1% of 10000 -> 1.05 lots * $200 = $210 > $200 remaining budget,
    # even though existing $200 + $210 = $410 <= $500 max_total_open_risk)
    res_210 = rm.evaluate_trade_approval(
        ticker="GBPCHF=X",
        entry_price=1.1200,
        sl_pips=20.0,
        account_state=account_state,
        open_positions=open_positions,
        pending_orders=[],
        risk_pct=2.1,
        symbol_specs=usd_specs,
    )
    assert res_210["approved"] is False
    assert res_210["lot_size"] == 0.0


def test_winning_position_missing_upnl_and_pending_orders_budget() -> None:
    """
    1) Open position in profit (+$100, initial risk $200, equity=10100, floor=9600):
       cushion = 500, remaining_open_downside = 200 + 100 = 300 -> budget = 200.
       $200 approved, $210 rejected.
    2) Open position WITHOUT unrealized_pnl (conservative fallback = full risk_amount $200):
       equity=9850, floor=9600 -> cushion=250, downside=200 -> budget=50 -> $100 rejected.
    3) Pending order risk ($250) reduces remaining daily budget ($400 - $250 = $150):
       $160 rejected, $150 approved.
    """
    rm = RiskManager(
        risk_per_trade_pct=1.0,
        daily_max_loss_pct=4.0,
        max_total_open_risk_pct=6.0,
        max_open_positions=5,
        max_per_currency=2,
    )
    specs = {
        "tick_size": 0.0001,
        "tick_value": 10.0,
        "contract_size": 100000.0,
        "volume_min": 0.01,
        "volume_max": 50.0,
        "volume_step": 0.01,
    }

    # 1. Winning open position (+$100)
    win_state = {
        "balance": 10000.0,
        "equity": 10100.0,
        "daily_start_balance": 10000.0,
        "daily_pnl": 0.0,
    }
    win_open = [
        {
            "id": 1,
            "ticker": "EURUSD=X",
            "status": "OPEN",
            "current_sl": 1.0950,
            "risk_amount": 200.0,
            "unrealized_pnl": 100.0,
        }
    ]
    assert (
        rm.evaluate_trade_approval(
            ticker="GBPCHF=X",
            entry_price=1.1200,
            sl_pips=20.0,
            account_state=win_state,
            open_positions=win_open,
            pending_orders=[],
            risk_pct=2.0,  # $200
            symbol_specs=specs,
        )["approved"]
        is True
    )
    assert (
        rm.evaluate_trade_approval(
            ticker="GBPCHF=X",
            entry_price=1.1200,
            sl_pips=20.0,
            account_state=win_state,
            open_positions=win_open,
            pending_orders=[],
            risk_pct=2.1,  # $210 > $200
            symbol_specs=specs,
        )["approved"]
        is False
    )

    # 2. Missing unrealized_pnl -> conservative fallback to full risk_amount ($200)
    no_upnl_state = {
        "balance": 10000.0,
        "equity": 9850.0,
        "daily_start_balance": 10000.0,
        "daily_pnl": 0.0,
    }
    no_upnl_open = [
        {
            "id": 2,
            "ticker": "EURUSD=X",
            "status": "OPEN",
            "current_sl": 1.0950,
            "risk_amount": 200.0,
        }
    ]
    assert (
        rm.evaluate_trade_approval(
            ticker="GBPCHF=X",
            entry_price=1.1200,
            sl_pips=20.0,
            account_state=no_upnl_state,
            open_positions=no_upnl_open,
            pending_orders=[],
            risk_pct=1.0,  # $100 > $50 conservative budget
            symbol_specs=specs,
        )["approved"]
        is False
    )

    # 3. Pending order subtracts full risk_amount ($250) from $400 cushion -> $150 left
    pend_state = {
        "balance": 10000.0,
        "equity": 10000.0,
        "daily_start_balance": 10000.0,
        "daily_pnl": 0.0,
    }
    pending = [
        {
            "id": 3,
            "ticker": "EURUSD=X",
            "status": "PENDING",
            "stop_loss": 1.0950,
            "risk_amount": 250.0,
        }
    ]
    assert (
        rm.evaluate_trade_approval(
            ticker="GBPCHF=X",
            entry_price=1.1200,
            sl_pips=20.0,
            account_state=pend_state,
            open_positions=[],
            pending_orders=pending,
            risk_pct=1.6,  # $160 > $150
            symbol_specs=specs,
        )["approved"]
        is False
    )
    assert (
        rm.evaluate_trade_approval(
            ticker="GBPCHF=X",
            entry_price=1.1200,
            sl_pips=20.0,
            account_state=pend_state,
            open_positions=[],
            pending_orders=pending,
            risk_pct=1.5,  # $150 <= $150
            symbol_specs=specs,
        )["approved"]
        is True
    )
