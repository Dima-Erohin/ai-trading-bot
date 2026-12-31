import time
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

import pytest

import mt5_broker
from risk_manager import RiskManager
from storage import TradeDatabase
from trade_manager import TradeManager


class FakeMT5LiveRevalidation:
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

    TRADE_RETCODE_REQUOTE = 10004
    TRADE_RETCODE_PLACED = 10008
    TRADE_RETCODE_DONE = 10009
    TRADE_RETCODE_DONE_PARTIAL = 10010
    TRADE_RETCODE_INVALID_ORDER = 10013
    TRADE_RETCODE_PRICE_CHANGED = 10020
    TRADE_RETCODE_INVALID_FILL = 10030

    def __init__(
        self,
        ticks_seq: Optional[List[SimpleNamespace]] = None,
        stops_level: int = 0,
        freeze_level: int = 0,
        volume_min: float = 0.01,
        volume_step: float = 0.01,
        send_handler: Optional[Callable[[Dict[str, Any], int], SimpleNamespace]] = None,
    ) -> None:
        self.stops_level = stops_level
        self.freeze_level = freeze_level
        self.volume_min = volume_min
        self.volume_step = volume_step
        self._ticks_seq = list(ticks_seq or [])
        self._tick_idx = 0
        self._send_handler = send_handler
        self.order_send_calls: List[Dict[str, Any]] = []
        self._positions: List[SimpleNamespace] = []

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
            login=555011,
            server="Demo-Server",
            company="TestBroker",
            currency="USD",
            balance=10000.0,
            equity=10000.0,
            margin_free=50000.0,
            leverage=100,
            trade_mode=self.ACCOUNT_TRADE_MODE_DEMO,
        )

    def symbols_get(self) -> List[SimpleNamespace]:
        return [SimpleNamespace(name="EURUSD")]

    def symbol_select(self, name: str, enable: bool) -> bool:
        return name == "EURUSD"

    def symbol_info(self, name: str) -> Optional[SimpleNamespace]:
        if name != "EURUSD":
            return None
        return SimpleNamespace(
            name="EURUSD",
            digits=5,
            point=0.00001,
            trade_tick_size=0.00001,
            trade_tick_value=1.0,
            trade_tick_value_loss=1.0,
            trade_contract_size=100000.0,
            volume_min=self.volume_min,
            volume_max=50.0,
            volume_step=self.volume_step,
            filling_mode=2,
            trade_mode=self.SYMBOL_TRADE_MODE_FULL,
            trade_stops_level=self.stops_level,
            trade_freeze_level=self.freeze_level,
            expiration_mode=self.SYMBOL_EXPIRATION_SPECIFIED,
        )

    def symbol_info_tick(self, name: str) -> Optional[SimpleNamespace]:
        if name != "EURUSD":
            return None
        if not self._ticks_seq:
            return SimpleNamespace(bid=1.10000, ask=1.10010, time=int(time.time()))
        idx = min(self._tick_idx, len(self._ticks_seq) - 1)
        tick = self._ticks_seq[idx]
        self._tick_idx += 1
        return tick

    def order_calc_margin(self, order_type: int, symbol: str, volume: float, price: float) -> float:
        return 10.0 * volume

    def order_calc_profit(
        self,
        action: int,
        symbol: str,
        volume: float,
        price_open: float,
        price_close: float,
    ) -> float:
        sign = 1.0 if action == self.ORDER_TYPE_BUY else -1.0
        return (price_close - price_open) * sign * 100000.0 * volume

    def positions_get(self, **kwargs: Any) -> tuple:
        return tuple(self._positions)

    def orders_get(self, **kwargs: Any) -> tuple:
        return ()

    def history_deals_get(self, *args: Any, **kwargs: Any) -> tuple:
        return ()

    def order_send(self, request: Dict[str, Any]) -> SimpleNamespace:
        attempt_idx = len(self.order_send_calls)
        self.order_send_calls.append(dict(request))
        if self._send_handler is not None:
            res = self._send_handler(request, attempt_idx)
            if res.retcode == self.TRADE_RETCODE_DONE:
                pos_type = (
                    self.POSITION_TYPE_BUY
                    if request["type"] == self.ORDER_TYPE_BUY
                    else self.POSITION_TYPE_SELL
                )
                self._positions.append(
                    SimpleNamespace(
                        ticket=res.order,
                        identifier=res.order,
                        symbol=request["symbol"],
                        type=pos_type,
                        volume=res.volume,
                        price_open=res.price,
                        sl=request["sl"],
                        tp=request["tp"],
                        magic=request["magic"],
                        comment=request.get("comment", ""),
                    )
                )
            return res
        return SimpleNamespace(
            retcode=self.TRADE_RETCODE_DONE,
            order=77001,
            deal=77002,
            price=request["price"],
            volume=request["volume"],
            comment="Done",
        )


def _make_broker(monkeypatch: pytest.MonkeyPatch, fake_mt5: FakeMT5LiveRevalidation) -> mt5_broker.MT5Broker:
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake_mt5)
    monkeypatch.setattr(mt5_broker, "is_mt5_bridge_mode", lambda **kwargs: False)
    monkeypatch.setattr(mt5_broker.time, "sleep", lambda _s: None)
    # T11 тестирует урезание лота при экстремальном скачке цены +1.30x SL на ретрае после 10020 PRICE_CHANGED;
    # отключаем drift-гейт локально (сам drift-гейт покрыт отдельными тестами в test_broker_feed_grouping.py).
    monkeypatch.setattr(mt5_broker.config, "MAX_ENTRY_DRIFT_SL_RATIO", 0.0)
    db = TradeDatabase(db_path=":memory:", initial_balance=10000.0)
    return mt5_broker.MT5Broker(
        db=db, allow_live=False, dual_demo=False, max_order_retries=3, commission_enabled=False
    )


def test_price_refresh_revalidates_risk_and_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    T11:
    1) SHORT market order with widened spread where SL > Bid, yet SL <= Ask (or SL - Ask < stops_level)
       -> rejected BEFORE order_send().
    2) LONG market order where Bid - SL < stops_level (even though Ask - SL >= stops_level)
       -> rejected BEFORE order_send().
    3) Retry after 10020 PRICE_CHANGED where price moved so original lot risk jumps from $100 to $230:
       - Volume is resized down to <= $100 (never sent with original $230 lot).
       - SQLite positions, orders, and order_intents store actual executed lot_size, fill_price, and actual risk_amount.
    """
    now_ts = int(time.time())
    now_utc = datetime(2026, 12, 23, 14, 0, tzinfo=timezone.utc)

    # --- Case 1A: SHORT market order where SL > Bid (1.10050 > 1.10000), but SL <= Ask (1.10050 <= 1.10080) ---
    fake_short_spread = FakeMT5LiveRevalidation(
        ticks_seq=[
            # connect() does 1 tick for offset detection, then place_market_order fetches tick
            SimpleNamespace(bid=1.10000, ask=1.10080, time=now_ts),
        ],
        stops_level=0,
    )
    broker_short = _make_broker(monkeypatch, fake_short_spread)
    with pytest.raises((ValueError, RuntimeError)):
        broker_short.place_market_order(
            ticker="EURUSD=X",
            symbol="EUR/USD",
            direction="SHORT",
            entry_price=1.10000,
            stop_loss=1.10050,  # > Bid(1.10000) but <= Ask(1.10080)!
            take_profit=1.09500,
            lot_size=0.20,
            risk_amount=100.0,
            risk_pips=5.0,
            spread_pips=8.0,
            now_utc=now_utc,
        )
    assert len(fake_short_spread.order_send_calls) == 0

    # --- Case 1B: SHORT market order where SL > Ask, but SL - Ask < trade_stops_level ---
    # Bid=1.10000, Ask=1.10040, stops_level=30 points (0.00030).
    # SL=1.10060: SL - Bid = 0.00060 (>= 30pt, old buggy check would PASS!),
    #             SL - Ask = 0.00020 (< 30pt, MQL5 requires rejection!)
    fake_short_stops = FakeMT5LiveRevalidation(
        ticks_seq=[SimpleNamespace(bid=1.10000, ask=1.10040, time=now_ts)],
        stops_level=30,
    )
    broker_short_stops = _make_broker(monkeypatch, fake_short_stops)
    with pytest.raises((ValueError, RuntimeError)):
        broker_short_stops.place_market_order(
            ticker="EURUSD=X",
            symbol="EUR/USD",
            direction="SHORT",
            entry_price=1.10000,
            stop_loss=1.10060,
            take_profit=1.09500,
            lot_size=0.20,
            risk_amount=100.0,
            risk_pips=6.0,
            spread_pips=4.0,
            now_utc=now_utc,
        )
    assert len(fake_short_stops.order_send_calls) == 0

    # --- Case 2: LONG market order where Bid - SL < stops_level (even though Ask - SL >= stops_level) ---
    # Bid=1.10000, Ask=1.10040, stops_level=30 points (0.00030).
    # SL=1.09980: Ask - SL = 0.00060 (>= 30pt, old buggy check would PASS!),
    #             Bid - SL = 0.00020 (< 30pt, MQL5 requires rejection!)
    fake_long_stops = FakeMT5LiveRevalidation(
        ticks_seq=[SimpleNamespace(bid=1.10000, ask=1.10040, time=now_ts)],
        stops_level=30,
    )
    broker_long_stops = _make_broker(monkeypatch, fake_long_stops)
    with pytest.raises((ValueError, RuntimeError)):
        broker_long_stops.place_market_order(
            ticker="EURUSD=X",
            symbol="EUR/USD",
            direction="LONG",
            entry_price=1.10040,
            stop_loss=1.09980,
            take_profit=1.10600,
            lot_size=0.20,
            risk_amount=100.0,
            risk_pips=6.0,
            spread_pips=4.0,
            now_utc=now_utc,
        )
    assert len(fake_long_stops.order_send_calls) == 0

    # --- Case 3: Retry after 10020 PRICE_CHANGED where risk jumps $100 -> $230 ---
    # Attempt 1: Ask=1.10010, SL=1.09810 (20p -> $200/lot), lot=0.50 -> risk=$100 -> returns 10020 PRICE_CHANGED.
    # Attempt 2: Ask=1.10270, Bid=1.10260, SL=1.09810 (46p -> $460/lot -> 0.50 lot would risk $230!).
    # Must resize lot DOWN to floor(100 / 460, 0.01) = 0.21 lot (actual risk = $96.60 <= $100.00).
    def retry_handler(req: Dict[str, Any], attempt_idx: int) -> SimpleNamespace:
        if attempt_idx == 0:
            return SimpleNamespace(
                retcode=FakeMT5LiveRevalidation.TRADE_RETCODE_PRICE_CHANGED,
                order=0,
                deal=0,
                price=0.0,
                volume=0.0,
                comment="Price changed",
            )
        return SimpleNamespace(
            retcode=FakeMT5LiveRevalidation.TRADE_RETCODE_DONE,
            order=88001,
            deal=88002,
            price=req["price"],
            volume=req["volume"],
            comment="Done",
        )

    fake_retry = FakeMT5LiveRevalidation(
        ticks_seq=[
            SimpleNamespace(bid=1.10000, ask=1.10010, time=now_ts),  # connect() offset check
            SimpleNamespace(bid=1.10000, ask=1.10010, time=now_ts),  # place_market_order attempt 0
            SimpleNamespace(bid=1.10260, ask=1.10270, time=now_ts),  # retry attempt 1 (+26 pips drift)
        ],
        send_handler=retry_handler,
    )
    broker_retry = _make_broker(monkeypatch, fake_retry)

    res = broker_retry.place_market_order(
        ticker="EURUSD=X",
        symbol="EUR/USD",
        direction="LONG",
        entry_price=1.10010,
        stop_loss=1.09810,
        take_profit=1.10610,
        lot_size=0.50,
        risk_amount=100.0,
        risk_pips=20.0,
        spread_pips=1.0,
        now_utc=now_utc,
    )

    assert len(fake_retry.order_send_calls) == 2
    # Attempt 1 sent original 0.50 lot at 1.10010
    assert fake_retry.order_send_calls[0]["volume"] == pytest.approx(0.50)
    assert fake_retry.order_send_calls[0]["price"] == pytest.approx(1.10010)
    # Attempt 2 MUST NOT send 0.50 lot ($230 risk); must resize down to 0.21 lot ($96.60 <= $100)
    assert fake_retry.order_send_calls[1]["price"] == pytest.approx(1.10270)
    assert fake_retry.order_send_calls[1]["volume"] == pytest.approx(0.21)

    # Verify SQLite records store ACTUAL executed lot, entry_price, and recalculated risk_amount
    pos_row = broker_retry.db.get_position(res["position_id"])
    assert pos_row is not None
    assert pos_row["lot_size"] == pytest.approx(0.21)
    assert pos_row["entry_price"] == pytest.approx(1.10270)
    assert pos_row["risk_amount"] == pytest.approx(96.60, abs=0.01)
    assert pos_row["risk_amount"] <= 100.0

    ord_row = broker_retry.db.get_order(res["order_id"])
    assert ord_row is not None
    assert ord_row["lot_size"] == pytest.approx(0.21)
    assert ord_row["entry_price"] == pytest.approx(1.10270)
    assert ord_row["risk_amount"] == pytest.approx(96.60, abs=0.01)

    # Verify order_intent from T09 reflects CONFIRMED status and updated actual risk
    intents = broker_retry.db.get_order_intents()
    assert len(intents) == 1
    assert intents[0]["status"] == "CONFIRMED"
    assert intents[0]["reserved_risk"] == pytest.approx(96.60, abs=0.01)


def test_t11_retry_rejection_marks_intent_failed_without_resend(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    When retry after 10020 PRICE_CHANGED cannot fit within budget (even at volume_min)
    or violates live Bid/Ask stop geometry:
    - Order is rejected BEFORE calling order_send() a second time.
    - order_intent transitions cleanly to FAILED (not stuck in SUBMITTED or UNKNOWN).
    - No position is created in SQLite.
    """
    now_ts = int(time.time())
    now_utc = datetime(2026, 12, 23, 14, 5, tzinfo=timezone.utc)

    def requote_once(req: Dict[str, Any], attempt_idx: int) -> SimpleNamespace:
        return SimpleNamespace(
            retcode=FakeMT5LiveRevalidation.TRADE_RETCODE_PRICE_CHANGED,
            order=0,
            deal=0,
            price=0.0,
            volume=0.0,
            comment="Price changed",
        )

    # Subcase A: volume_min=0.30, budget=$100; on retry loss_per_lot=$460 -> min risk $138 > $100 -> REJECT!
    fake_unfit = FakeMT5LiveRevalidation(
        ticks_seq=[
            SimpleNamespace(bid=1.10000, ask=1.10010, time=now_ts),  # connect()
            SimpleNamespace(bid=1.10000, ask=1.10010, time=now_ts),  # attempt 0: 20p * 0.50 = $100
            SimpleNamespace(bid=1.10260, ask=1.10270, time=now_ts),  # attempt 1: 46p * 0.30(vmin) = $138 > $100
        ],
        volume_min=0.30,
        volume_step=0.01,
        send_handler=requote_once,
    )
    broker_unfit = _make_broker(monkeypatch, fake_unfit)

    with pytest.raises(RuntimeError):
        broker_unfit.place_market_order(
            ticker="EURUSD=X",
            symbol="EUR/USD",
            direction="LONG",
            entry_price=1.10010,
            stop_loss=1.09810,
            take_profit=1.10610,
            lot_size=0.50,
            risk_amount=100.0,
            risk_pips=20.0,
            spread_pips=1.0,
            now_utc=now_utc,
        )

    # Only the initial attempt was sent; retry was aborted BEFORE order_send
    assert len(fake_unfit.order_send_calls) == 1
    assert broker_unfit.db.get_open_positions() == []
    assert broker_unfit.db.get_active_order_intents() == []
    intents = broker_unfit.db.get_order_intents()
    assert len(intents) == 1
    assert intents[0]["status"] == "FAILED"

    # Subcase B: SHORT retry where spread widens so SL <= Ask -> aborted BEFORE 2nd order_send, intent FAILED
    fake_bad_stops = FakeMT5LiveRevalidation(
        ticks_seq=[
            SimpleNamespace(bid=1.10000, ask=1.10010, time=now_ts),  # connect()
            SimpleNamespace(bid=1.10000, ask=1.10010, time=now_ts),  # attempt 0: valid SHORT (SL=1.10200 > Ask=1.10010)
            SimpleNamespace(bid=1.10180, ask=1.10210, time=now_ts),  # attempt 1: SL(1.10200) <= Ask(1.10210) -> INVALID!
        ],
        send_handler=requote_once,
    )
    broker_bad_stops = _make_broker(monkeypatch, fake_bad_stops)

    with pytest.raises(RuntimeError):
        broker_bad_stops.place_market_order(
            ticker="EURUSD=X",
            symbol="EUR/USD",
            direction="SHORT",
            entry_price=1.10000,
            stop_loss=1.10200,
            take_profit=1.09400,
            lot_size=0.50,
            risk_amount=100.0,
            risk_pips=20.0,
            spread_pips=1.0,
            now_utc=now_utc,
        )

    assert len(fake_bad_stops.order_send_calls) == 1
    assert broker_bad_stops.db.get_open_positions() == []
    assert broker_bad_stops.db.get_active_order_intents() == []
    intents_b = broker_bad_stops.db.get_order_intents()
    assert len(intents_b) == 1
    assert intents_b[0]["status"] == "FAILED"


def test_t11_trade_manager_records_actual_risk_and_lot(monkeypatch: pytest.MonkeyPatch) -> None:
    """TradeManager ORDER_FILLED event must report actual executed lot_size and risk_amount after retry downsize."""
    now_ts = int(time.time())
    now_utc = datetime(2026, 12, 23, 14, 10, tzinfo=timezone.utc)

    def retry_handler(req: Dict[str, Any], attempt_idx: int) -> SimpleNamespace:
        if attempt_idx == 0:
            return SimpleNamespace(
                retcode=FakeMT5LiveRevalidation.TRADE_RETCODE_PRICE_CHANGED,
                order=0,
                deal=0,
                price=0.0,
                volume=0.0,
                comment="Price changed",
            )
        return SimpleNamespace(
            retcode=FakeMT5LiveRevalidation.TRADE_RETCODE_DONE,
            order=88010,
            deal=88011,
            price=req["price"],
            volume=req["volume"],
            comment="Done",
        )

    fake_tm = FakeMT5LiveRevalidation(
        ticks_seq=[
            SimpleNamespace(bid=1.10000, ask=1.10010, time=now_ts),  # connect()
            SimpleNamespace(bid=1.10000, ask=1.10010, time=now_ts),  # place_market_order attempt 0
            SimpleNamespace(bid=1.10260, ask=1.10270, time=now_ts),  # retry attempt 1
        ],
        send_handler=retry_handler,
    )
    broker = _make_broker(monkeypatch, fake_tm)
    rm = RiskManager(risk_per_trade_pct=1.0, max_total_open_risk_pct=5.0, commission_enabled=False)
    tm = TradeManager(broker=broker, risk_manager=rm)

    events = tm.process_ai_signals(
        [
            {
                "ticker": "EURUSD=X",
                "symbol": "EUR/USD",
                "action": "LONG",
                "entry_price": 1.10010,
                "stop_loss": 1.09810,
                "take_profit": 1.10610,
                "confidence_score": 85.0,
                "risk_pips": 20.0,
                "spread_pips": 1.0,
            }
        ],
        now_utc=now_utc,
    )
    filled = [e for e in events if e["type"] == "ORDER_FILLED"]
    assert len(filled) == 1
    assert filled[0]["data"]["lot_size"] == pytest.approx(0.21)
    assert filled[0]["data"]["risk_amount"] == pytest.approx(96.60, abs=0.01)
    assert filled[0]["data"]["entry_price"] == pytest.approx(1.10270)
