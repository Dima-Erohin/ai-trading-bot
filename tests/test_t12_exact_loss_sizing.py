import math
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

import pytest

import mt5_broker
from broker import PaperBroker
from risk_manager import RiskManager
from storage import TradeDatabase
from trade_manager import TradeManager


class FakeMT5ExactLoss:
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_CONTEST = 1
    ACCOUNT_TRADE_MODE_REAL = 2

    SYMBOL_TRADE_MODE_DISABLED = 0
    SYMBOL_TRADE_MODE_FULL = 4

    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    ORDER_TYPE_BUY_LIMIT = 2
    ORDER_TYPE_SELL_LIMIT = 3

    POSITION_TYPE_BUY = 0
    POSITION_TYPE_SELL = 1

    ORDER_FILLING_FOK = 0
    ORDER_FILLING_IOC = 1
    ORDER_FILLING_RETURN = 2
    ORDER_TIME_GTC = 0
    ORDER_TIME_SPECIFIED = 2
    SYMBOL_EXPIRATION_SPECIFIED = 4

    TRADE_ACTION_DEAL = 1
    TRADE_ACTION_PENDING = 5
    TRADE_ACTION_SLTP = 6
    TRADE_ACTION_REMOVE = 8

    TRADE_RETCODE_PLACED = 10008
    TRADE_RETCODE_DONE = 10009
    TRADE_RETCODE_DONE_PARTIAL = 10010
    TRADE_RETCODE_INVALID_FILL = 10030
    TRADE_RETCODE_INVALID_ORDER = 10013

    def __init__(
        self,
        account_currency: str = "USD",
        balance: float = 10000.0,
        symbols: Optional[Dict[str, Dict[str, Any]]] = None,
        profit_fn: Optional[Callable[[int, str, float, float, float], Optional[float]]] = None,
    ) -> None:
        self.account_currency = account_currency
        self.balance = balance
        self.symbols = symbols or {
            "EURUSD": {
                "digits": 5,
                "point": 0.00001,
                "tick_size": 0.00001,
                "tick_value": 1.0,
                "tick_value_loss": 1.0,
                "contract_size": 100000.0,
                "volume_min": 0.01,
                "volume_max": 50.0,
                "volume_step": 0.01,
                "bid": 1.10000,
                "ask": 1.10010,
            },
            "XAUUSD": {
                "digits": 2,
                "point": 0.01,
                "tick_size": 0.01,
                "tick_value": 1.0,
                "tick_value_loss": 1.0,
                "contract_size": 100.0,
                "volume_min": 0.01,
                "volume_max": 50.0,
                "volume_step": 0.01,
                "bid": 2650.00,
                "ask": 2650.20,
            },
            "DE40": {
                "digits": 1,
                "point": 0.1,
                "tick_size": 0.1,
                "tick_value": 0.0,  # Cold Market Watch on CFD index
                "tick_value_loss": 0.0,
                "contract_size": 1.0,
                "volume_min": 0.10,
                "volume_max": 50.0,
                "volume_step": 0.10,
                "bid": 20000.0,
                "ask": 20001.0,
            },
            "USDJPY": {
                "digits": 3,
                "point": 0.001,
                "tick_size": 0.001,
                "tick_value": 0.0,
                "tick_value_loss": 0.0,
                "contract_size": 100000.0,
                "volume_min": 0.01,
                "volume_max": 50.0,
                "volume_step": 0.01,
                "bid": 150.000,
                "ask": 150.010,
            },
        }
        self._profit_fn = profit_fn
        self.calc_profit_calls: List[tuple] = []
        self.order_send_calls: List[Dict[str, Any]] = []

    def initialize(self, **kwargs: Any) -> bool:
        return True

    def shutdown(self) -> None:
        pass

    def last_error(self) -> tuple:
        return (0, "OK")

    def terminal_info(self) -> SimpleNamespace:
        return SimpleNamespace(connected=True, trade_allowed=True)

    def account_info(self) -> SimpleNamespace:
        return SimpleNamespace(
            login=555001,
            server="Demo-Server",
            company="TestBroker",
            currency=self.account_currency,
            balance=self.balance,
            equity=self.balance,
            margin_free=self.balance * 10.0,
            leverage=100,
            trade_mode=self.ACCOUNT_TRADE_MODE_DEMO,
        )

    def symbols_get(self) -> List[SimpleNamespace]:
        return [SimpleNamespace(name=name) for name in self.symbols]

    def symbol_select(self, name: str, enable: bool) -> bool:
        return name in self.symbols

    def symbol_info(self, name: str) -> Optional[SimpleNamespace]:
        spec = self.symbols.get(name)
        if spec is None:
            return None
        return SimpleNamespace(
            name=name,
            digits=spec["digits"],
            point=spec["point"],
            trade_tick_size=spec["tick_size"],
            trade_tick_value=spec["tick_value"],
            trade_tick_value_loss=spec.get("tick_value_loss", 0.0),
            trade_contract_size=spec["contract_size"],
            volume_min=spec["volume_min"],
            volume_max=spec["volume_max"],
            volume_step=spec["volume_step"],
            filling_mode=2,
            trade_mode=self.SYMBOL_TRADE_MODE_FULL,
            trade_stops_level=0,
            trade_freeze_level=0,
            expiration_mode=self.SYMBOL_EXPIRATION_SPECIFIED,
        )

    def symbol_info_tick(self, name: str) -> Optional[SimpleNamespace]:
        spec = self.symbols.get(name)
        if spec is None:
            return None
        return SimpleNamespace(bid=spec["bid"], ask=spec["ask"], time=int(time.time()))

    def order_calc_margin(self, order_type: int, symbol: str, volume: float, price: float) -> float:
        return 10.0 * volume

    def order_calc_profit(
        self,
        action: int,
        symbol: str,
        volume: float,
        price_open: float,
        price_close: float,
    ) -> Optional[float]:
        self.calc_profit_calls.append((action, symbol, volume, price_open, price_close))
        if self._profit_fn is not None:
            return self._profit_fn(action, symbol, volume, price_open, price_close)
        return None

    def positions_get(self, **kwargs: Any) -> tuple:
        return ()

    def orders_get(self, **kwargs: Any) -> tuple:
        return ()

    def history_deals_get(self, *args: Any, **kwargs: Any) -> tuple:
        return ()

    def order_send(self, request: Dict[str, Any]) -> SimpleNamespace:
        self.order_send_calls.append(dict(request))
        return SimpleNamespace(
            retcode=self.TRADE_RETCODE_DONE,
            order=90001,
            deal=90002,
            price=request["price"],
            volume=request["volume"],
            comment="Done",
        )


def _make_broker(monkeypatch: pytest.MonkeyPatch, fake_mt5: FakeMT5ExactLoss) -> mt5_broker.MT5Broker:
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake_mt5)
    monkeypatch.setattr(mt5_broker, "is_mt5_bridge_mode", lambda **kwargs: False)
    db = TradeDatabase(db_path=":memory:", initial_balance=fake_mt5.balance)
    return mt5_broker.MT5Broker(db=db, allow_live=False, dual_demo=False)


def test_exact_loss_sizing_and_invalid_specs(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    T12:
    1) Exact loss sizing via MT5 order_calc_profit for Forex (EURUSD), Metal (XAUUSD),
       CFD Index (DE40 with trade_tick_value==0), and non-USD deposit currency (EUR account).
       Lot is floored strictly down to volume_step and re-verified so actual loss <= target risk.
    2) When order_calc_profit returns None/0/NaN/+positive and trade_tick_value==0 in MT5 mode,
       entry is rejected and _APPROX_USD_RATES is NOT used.
    """
    # --- Part 1A: USD account — Forex (EURUSD), Metal (XAUUSD), Index (DE40 with tick_value=0) ---
    def usd_profit(action: int, sym: str, vol: float, open_px: float, close_px: float) -> Optional[float]:
        sign = 1.0 if action == FakeMT5ExactLoss.ORDER_TYPE_BUY else -1.0
        diff = (close_px - open_px) * sign
        if sym == "EURUSD":
            # $100,000 per 1.0 price move per lot
            return diff * 100000.0 * vol
        if sym == "XAUUSD":
            # 100 oz per lot -> $100 per $1 move per lot
            return diff * 100.0 * vol
        if sym == "DE40":
            # EUR-quoted DAX converted to USD at 1.12 EUR/USD (NOT _APPROX_USD_RATES 1.08)
            return diff * 1.0 * 1.12 * vol
        return None

    fake_usd = FakeMT5ExactLoss(account_currency="USD", balance=10000.0, profit_fn=usd_profit)
    broker_usd = _make_broker(monkeypatch, fake_usd)
    rm = RiskManager(risk_per_trade_pct=1.0, max_total_open_risk_pct=5.0, commission_enabled=False)
    target_risk = 100.0  # 1% of 10,000

    # 1) Forex EURUSD LONG: entry=1.10010, sl=1.09777 -> diff=-0.00233 -> loss_per_lot=$233
    # raw_lots = 100 / 233 = 0.42918... -> floor to 0.42 lots -> actual loss = 97.86 <= 100.0
    loss_eur = broker_usd.calc_exact_loss_per_lot("EURUSD=X", "LONG", 1.10010, 1.09777)
    assert loss_eur is not None and math.isclose(loss_eur, 233.0, rel_tol=1e-6)

    sizing_eur = rm.calculate_position_size(
        balance=10000.0,
        ticker="EURUSD=X",
        entry_price=1.10010,
        sl_pips=23.3,
        symbol_specs=broker_usd.get_symbol_risk_specs("EURUSD=X"),
        direction="LONG",
        sl_price=1.09777,
        broker=broker_usd,
    )
    assert sizing_eur["lot_size"] == pytest.approx(0.42)
    assert sizing_eur["risk_amount"] <= target_risk
    assert sizing_eur["risk_amount"] == pytest.approx(97.86, abs=0.01)
    # Verify order_calc_profit was called both for 1.0 lot and re-verified for final lot 0.42
    eur_vols = [c[2] for c in fake_usd.calc_profit_calls if c[1] == "EURUSD"]
    assert 1.0 in eur_vols and any(math.isclose(v, 0.42, abs_tol=1e-9) for v in eur_vols)

    # 2) Forex EURUSD SHORT: verify ORDER_TYPE_SELL is used
    fake_usd.calc_profit_calls.clear()
    loss_eur_short = broker_usd.calc_exact_loss_per_lot("EURUSD=X", "SHORT", 1.10000, 1.10250)
    assert loss_eur_short is not None and math.isclose(loss_eur_short, 250.0, rel_tol=1e-6)
    assert fake_usd.calc_profit_calls[-1][0] == FakeMT5ExactLoss.ORDER_TYPE_SELL

    # 3) Metal XAUUSD LONG: entry=2650.20, sl=2643.50 -> diff=-6.70 -> loss_per_lot=$670
    # raw_lots = 100 / 670 = 0.14925... -> floor to 0.14 lots -> actual loss = 93.80 <= 100.0
    sizing_xau = rm.calculate_position_size(
        balance=10000.0,
        ticker="XAUUSD",
        entry_price=2650.20,
        sl_pips=67.0,
        symbol_specs=broker_usd.get_symbol_risk_specs("XAUUSD"),
        direction="LONG",
        sl_price=2643.50,
        broker=broker_usd,
    )
    assert sizing_xau["lot_size"] == pytest.approx(0.14)
    assert sizing_xau["risk_amount"] == pytest.approx(93.80, abs=0.01)
    assert sizing_xau["risk_amount"] <= target_risk

    # 4) Index DE40 (cold Market Watch: trade_tick_value==0, volume_step=0.10):
    # entry=20001.0, sl=19961.0 -> diff=-40.0 -> loss_per_lot = 40 * 1.12 = $44.80
    # raw_lots = 100 / 44.80 = 2.2321... -> floor to 2.20 lots -> actual loss = 2.20 * 44.80 = $98.56 <= 100.0
    sizing_de40 = rm.calculate_position_size(
        balance=10000.0,
        ticker="DE40",
        entry_price=20001.0,
        sl_pips=40.0,
        symbol_specs=broker_usd.get_symbol_risk_specs("DE40"),
        direction="LONG",
        sl_price=19961.0,
        broker=broker_usd,
    )
    assert sizing_de40["lot_size"] == pytest.approx(2.20)
    assert sizing_de40["risk_amount"] == pytest.approx(98.56, abs=0.01)
    assert sizing_de40["risk_amount"] <= target_risk

    # --- Part 1B: Non-USD deposit currency (EUR account, balance=10,000 EUR, target risk=100 EUR) ---
    # USDJPY SHORT on EUR account: entry=150.000, sl=150.500 (50 pips)
    # 1 lot move of 0.50 JPY = 50,000 JPY; at EURJPY=162.50 -> loss = 50000 / 162.50 = 307.6923 EUR per lot
    # raw_lots = 100 / 307.6923 = 0.325 -> floor to 0.32 lots -> actual loss = 98.46 EUR <= 100.0 EUR
    def eur_account_profit(action: int, sym: str, vol: float, open_px: float, close_px: float) -> Optional[float]:
        sign = 1.0 if action == FakeMT5ExactLoss.ORDER_TYPE_BUY else -1.0
        diff = (close_px - open_px) * sign
        if sym == "USDJPY":
            return (diff * 100000.0 / 162.50) * vol
        return None

    fake_eur = FakeMT5ExactLoss(account_currency="EUR", balance=10000.0, profit_fn=eur_account_profit)
    broker_eur = _make_broker(monkeypatch, fake_eur)
    sizing_jpy_eur = rm.calculate_position_size(
        balance=10000.0,
        ticker="USDJPY=X",
        entry_price=150.000,
        sl_pips=50.0,
        symbol_specs=broker_eur.get_symbol_risk_specs("USDJPY=X"),
        direction="SHORT",
        sl_price=150.500,
        broker=broker_eur,
    )
    assert sizing_jpy_eur["lot_size"] == pytest.approx(0.32)
    assert sizing_jpy_eur["risk_amount"] == pytest.approx(98.46, abs=0.02)
    assert sizing_jpy_eur["risk_amount"] <= 100.0

    # --- Part 2: Invalid specs in MT5 mode (order_calc_profit -> None/0/NaN/+positive AND tick_value==0) ---
    for bad_ret in (None, 0.0, float("nan"), 25.0):
        fake_bad = FakeMT5ExactLoss(
            account_currency="USD",
            balance=10000.0,
            profit_fn=lambda a, s, v, o, c, r=bad_ret: r,
        )
        broker_bad = _make_broker(monkeypatch, fake_bad)

        assert broker_bad.calc_exact_loss_per_lot("DE40", "LONG", 20001.0, 19961.0) is None

        # Direct RiskManager call must raise ValueError (NOT fall back to _APPROX_USD_RATES)
        with pytest.raises(ValueError):
            rm.calculate_position_size(
                balance=10000.0,
                ticker="DE40",
                entry_price=20001.0,
                sl_pips=40.0,
                symbol_specs=broker_bad.get_symbol_risk_specs("DE40"),
                direction="LONG",
                sl_price=19961.0,
                broker=broker_bad,
            )

        # evaluate_trade_approval must reject cleanly
        approval = rm.evaluate_trade_approval(
            ticker="DE40",
            entry_price=20001.0,
            sl_pips=40.0,
            account_state=broker_bad.get_account_info(),
            open_positions=[],
            pending_orders=[],
            symbol_specs=broker_bad.get_symbol_risk_specs("DE40"),
            direction="LONG",
            sl_price=19961.0,
            broker=broker_bad,
        )
        assert approval["approved"] is False
        assert approval["lot_size"] == 0.0

        # TradeManager end-to-end must reject and never call order_send
        tm = TradeManager(broker=broker_bad, risk_manager=rm)
        events = tm.process_ai_signals(
            [
                {
                    "ticker": "DE40",
                    "symbol": "DE40",
                    "action": "LONG",
                    "entry_price": 20001.0,
                    "stop_loss": 19961.0,
                    "take_profit": 20081.0,
                    "confidence_score": 85.0,
                    "risk_pips": 40.0,
                    "spread_pips": 1.0,
                }
            ],
            now_utc=datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc),
        )
        assert any(e["type"] == "SIGNAL_REJECTED_RISK" for e in events)
        assert len(fake_bad.order_send_calls) == 0


def test_t12_fallback_and_paper_broker_compatibility(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    1) When order_calc_profit returns None, MT5Broker may fall back ONLY to valid server
       trade_tick_value_loss / trade_tick_value > 0 with known account currency.
    2) If account currency is empty/unknown, fallback is forbidden -> rejected.
    3) PaperBroker (non-MT5) continues to work with _APPROX_USD_RATES.
    """
    # Valid server trade_tick_value_loss fallback when order_calc_profit -> None
    fake_fb = FakeMT5ExactLoss(
        account_currency="USD",
        balance=10000.0,
        symbols={
            "EURUSD": {
                "digits": 5,
                "point": 0.00001,
                "tick_size": 0.00001,
                "tick_value": 1.0,
                "tick_value_loss": 1.05,  # preferred over trade_tick_value
                "contract_size": 100000.0,
                "volume_min": 0.01,
                "volume_max": 50.0,
                "volume_step": 0.01,
                "bid": 1.10000,
                "ask": 1.10010,
            }
        },
        profit_fn=lambda *args: None,
    )
    broker_fb = _make_broker(monkeypatch, fake_fb)
    # 200 ticks * 1.05 = 210.0 per lot
    loss_fb = broker_fb.calc_exact_loss_per_lot("EURUSD=X", "LONG", 1.10010, 1.09810)
    assert loss_fb is not None and math.isclose(loss_fb, 210.0, rel_tol=1e-6)

    # Unknown account currency -> fallback forbidden -> None
    fake_no_ccy = FakeMT5ExactLoss(
        account_currency="",
        balance=10000.0,
        symbols=fake_fb.symbols,
        profit_fn=lambda *args: None,
    )
    broker_no_ccy = _make_broker(monkeypatch, fake_no_ccy)
    assert broker_no_ccy.calc_exact_loss_per_lot("EURUSD=X", "LONG", 1.10010, 1.09810) is None

    # PaperBroker compatibility (no MT5)
    paper_db = TradeDatabase(db_path=":memory:", initial_balance=10000.0)
    paper = PaperBroker(db=paper_db)
    rm = RiskManager(risk_per_trade_pct=1.0, max_total_open_risk_pct=5.0, commission_enabled=False)
    paper_approval = rm.evaluate_trade_approval(
        ticker="EURUSD=X",
        entry_price=1.10000,
        sl_pips=20.0,
        account_state=paper.get_account_info(),
        open_positions=[],
        pending_orders=[],
        direction="LONG",
        sl_price=1.09800,
        broker=paper,
    )
    assert paper_approval["approved"] is True
    assert paper_approval["lot_size"] == pytest.approx(0.50)
    assert paper_approval["risk_amount"] == pytest.approx(100.0)
