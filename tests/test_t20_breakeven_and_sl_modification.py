from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import mt5_broker as mt5_broker_mod
from mt5_broker import MT5Broker
from risk_manager import RiskManager
from storage import TradeDatabase
from trade_manager import TradeManager


class _FakeMT5:
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_CONTEST = 1
    ACCOUNT_TRADE_MODE_REAL = 2
    SYMBOL_TRADE_MODE_DISABLED = 0
    SYMBOL_TRADE_MODE_FULL = 4
    TRADE_ACTION_SLTP = 6
    TRADE_RETCODE_DONE = 10009
    TIMEFRAME_H1 = 16385

    def __init__(self, *, bid: float, ask: float, stops_level: int = 10, freeze_level: int = 0, tick_size: float = 0.00005, point: float = 0.00001, digits: int = 5):
        self.bid = bid
        self.ask = ask
        self.stops_level = stops_level
        self.freeze_level = freeze_level
        self.tick_size = tick_size
        self.point = point
        self.digits = digits
        self.order_send_calls = []
        self.live_positions = []
        self._acc = SimpleNamespace(
            login=123456,
            server="Demo-Server",
            company="TestBroker",
            currency="USD",
            balance=10000.0,
            equity=10000.0,
            leverage=100,
            trade_mode=self.ACCOUNT_TRADE_MODE_DEMO,
        )
        self._term = SimpleNamespace(connected=True, trade_allowed=True)

    def initialize(self, **kwargs):
        return True

    def shutdown(self):
        return True

    def last_error(self):
        return (0, "OK")

    def terminal_info(self):
        return self._term

    def account_info(self):
        return self._acc

    def symbols_get(self):
        return [SimpleNamespace(name="EURUSD")]

    def symbol_select(self, sym, enable):
        return True

    def symbol_info(self, sym):
        return SimpleNamespace(
            name=sym,
            digits=self.digits,
            point=self.point,
            trade_tick_size=self.tick_size,
            trade_stops_level=self.stops_level,
            trade_freeze_level=self.freeze_level,
            trade_mode=self.SYMBOL_TRADE_MODE_FULL,
            visible=True,
        )

    def symbol_info_tick(self, sym):
        return SimpleNamespace(
            bid=self.bid,
            ask=self.ask,
            time=int(datetime.now(timezone.utc).timestamp()),
        )

    def positions_get(self, **kwargs):
        return list(self.live_positions)

    def orders_get(self, **kwargs):
        return []

    def history_deals_get(self, *args, **kwargs):
        return []

    def history_orders_get(self, *args, **kwargs):
        return []

    def order_send(self, req):
        self.order_send_calls.append(dict(req))
        return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, comment="Done")


def _build_mt5_broker(tmp_path, monkeypatch, fake_mt5: _FakeMT5) -> MT5Broker:
    monkeypatch.setattr(mt5_broker_mod, "get_mt5_module", lambda **kw: fake_mt5)
    monkeypatch.setattr(mt5_broker_mod, "is_mt5_bridge_mode", lambda **kw: False)
    db = TradeDatabase(tmp_path / "t20.db")
    broker = MT5Broker(db=db, login=123456, password="pw", server="Demo-Server", allow_live=False)
    return broker


def _insert_open_position(
    db: TradeDatabase,
    *,
    direction: str,
    entry_price: float,
    initial_sl: float,
    take_profit: float,
    ticket: int = 7001,
) -> int:
    now = datetime(2026, 6, 10, 10, 0, tzinfo=timezone.utc)
    meta = {
        "mt5_ticket": ticket,
        "mt5_position_identifier": ticket,
        "broker_symbol": "EURUSD",
    }
    order_id = db.create_order(
        ticker="EURUSD=X",
        symbol="EUR/USD",
        direction=direction,
        order_type="MARKET",
        status="FILLED",
        entry_price=entry_price,
        stop_loss=initial_sl,
        take_profit=take_profit,
        lot_size=0.10,
        risk_amount=100.0,
        risk_pips=20.0,
        spread_pips=2.0,
        created_at_utc=now,
        filled_at_utc=now,
        meta=meta,
    )
    return db.create_position(
        order_id=order_id,
        ticker="EURUSD=X",
        symbol="EUR/USD",
        direction=direction,
        entry_price=entry_price,
        initial_sl=initial_sl,
        current_sl=initial_sl,
        take_profit=take_profit,
        lot_size=0.10,
        risk_amount=100.0,
        risk_pips=20.0,
        spread_pips=2.0,
        opened_at_utc=now,
        meta=meta,
    )


def test_breakeven_formula_rollover_and_stops_validation(tmp_path, monkeypatch):
    """
    T20:
    1. При достижении +1.0R вне ролловера BE ставит SL == entry_price (без лишнего ± spread).
    2. В окне ролловера (allow_client_triggers == False) BE НЕ переносится.
    3. modify_position_sl() при нарушении stops_level / freeze_level или неверной стороне
       относительно Bid (LONG) / Ask (SHORT) отклоняет запрос до order_send() (0 вызовов).
    """
    # --- 1. Вне ролловера: BE = exact entry_price (без ± spread_price) ---
    mock_broker = MagicMock()
    mock_broker.manages_sl_tp_on_server = True
    mock_broker.manages_limit_orders_on_server = True
    mock_broker.db = None
    mock_broker.get_pending_orders.return_value = []
    mock_broker.get_account_info.return_value = {"balance": 10000.0, "equity": 10000.0, "is_paused": False}
    mock_broker.modify_position_sl.return_value = True

    long_pos = {
        "id": 1,
        "ticker": "EURUSD=X",
        "symbol": "EUR/USD",
        "direction": "LONG",
        "entry_price": 1.10000,
        "initial_sl": 1.09800,   # 1R = 0.00200
        "current_sl": 1.09800,
        "take_profit": 1.10500,
        "breakeven_moved": False,
        "spread_pips": 2.0,      # старая формула добавила бы +0.00020 -> 1.10020
        "opened_at_utc": "2026-06-10T08:00:00+00:00",
    }
    short_pos = {
        "id": 2,
        "ticker": "GBPUSD=X",
        "symbol": "GBP/USD",
        "direction": "SHORT",
        "entry_price": 1.25000,
        "initial_sl": 1.25200,   # 1R = 0.00200
        "current_sl": 1.25200,
        "take_profit": 1.24500,
        "breakeven_moved": False,
        "spread_pips": 2.5,      # старая формула вычла бы -0.00025 -> 1.24975
        "opened_at_utc": "2026-06-10T08:00:00+00:00",
    }
    mock_broker.get_open_positions.return_value = [long_pos, short_pos]
    mock_broker.get_quotes.return_value = {
        "EURUSD=X": {"bid": 1.10210, "ask": 1.10225, "mid": 1.102175},  # +1.05R
        "GBPUSD=X": {"bid": 1.24775, "ask": 1.24790, "mid": 1.247825},  # +1.05R
    }

    tm = TradeManager(broker=mock_broker, risk_manager=RiskManager())
    london_now = datetime(2026, 6, 10, 10, 0, tzinfo=timezone.utc)
    events = tm.tick(now_utc=london_now)

    be_events = [e for e in events if e["type"] == "BREAKEVEN_MOVED"]
    assert len(be_events) == 2
    assert mock_broker.modify_position_sl.call_count == 2
    call_map = {call.args[0]: call.args[1] for call in mock_broker.modify_position_sl.call_args_list}
    assert call_map[1] == pytest.approx(1.10000, abs=1e-9)
    assert call_map[2] == pytest.approx(1.25000, abs=1e-9)

    # --- 2. В окне ролловера (21:30 UTC -> allow_client_triggers == False): BE НЕ переносится ---
    mock_broker.modify_position_sl.reset_mock()
    rollover_now = datetime(2026, 6, 10, 21, 30, tzinfo=timezone.utc)
    rollover_events = tm.tick(now_utc=rollover_now)
    assert [e for e in rollover_events if e["type"] == "BREAKEVEN_MOVED"] == []
    assert mock_broker.modify_position_sl.call_count == 0

    # --- 3. MT5Broker.modify_position_sl() валидация stops_level / freeze_level / стороны / tick_size ---
    # LONG: Bid=1.10030, Ask=1.10040, stops_level=30 (0.00030), freeze_level=50 (0.00050) -> min_dist=0.00050
    fake_mt5 = _FakeMT5(
        bid=1.10030,
        ask=1.10040,
        stops_level=30,
        freeze_level=50,
        tick_size=0.00005,
        point=0.00001,
        digits=5,
    )
    broker = _build_mt5_broker(tmp_path, monkeypatch, fake_mt5)
    long_id = _insert_open_position(
        broker.db,
        direction="LONG",
        entry_price=1.10000,
        initial_sl=1.09800,
        take_profit=1.10500,
        ticket=7001,
    )
    short_id = _insert_open_position(
        broker.db,
        direction="SHORT",
        entry_price=1.10100,
        initial_sl=1.10300,
        take_profit=1.09600,
        ticket=7002,
    )
    fake_mt5.live_positions = [
        SimpleNamespace(ticket=7001, identifier=7001, symbol="EURUSD", magic=broker.magic_number, volume=0.10, tp=1.10500),
        SimpleNamespace(ticket=7002, identifier=7002, symbol="EURUSD", magic=broker.magic_number, volume=0.10, tp=1.09600),
    ]

    # 3a. LONG: нарушение freeze_level (Bid - SL = 0.00030 < 0.00050) -> отказ ДО order_send
    assert broker.modify_position_sl(long_id, 1.10000, breakeven_moved=True) is False
    assert len(fake_mt5.order_send_calls) == 0
    assert bool(broker.db.get_position(long_id)["breakeven_moved"]) is False

    # 3b. LONG: неверная сторона (SL >= Bid) -> отказ ДО order_send
    assert broker.modify_position_sl(long_id, 1.10035, breakeven_moved=True) is False
    assert len(fake_mt5.order_send_calls) == 0
    assert bool(broker.db.get_position(long_id)["breakeven_moved"]) is False

    # 3c. SHORT: нарушение freeze_level (SL - Ask = 0.00030 < 0.00050) -> отказ ДО order_send
    assert broker.modify_position_sl(short_id, 1.10070, breakeven_moved=True) is False
    assert len(fake_mt5.order_send_calls) == 0
    assert bool(broker.db.get_position(short_id)["breakeven_moved"]) is False

    # 3d. SHORT: неверная сторона (SL <= Ask) -> отказ ДО order_send
    assert broker.modify_position_sl(short_id, 1.10020, breakeven_moved=True) is False
    assert len(fake_mt5.order_send_calls) == 0
    assert bool(broker.db.get_position(short_id)["breakeven_moved"]) is False

    # 3e. Валидный LONG с округлением к tick_size=0.00005 и сохранением TP
    fake_mt5.bid = 1.10100
    fake_mt5.ask = 1.10110
    assert broker.modify_position_sl(long_id, 1.10003, breakeven_moved=True) is True
    assert len(fake_mt5.order_send_calls) == 1
    sent_long = fake_mt5.order_send_calls[0]
    assert sent_long["sl"] == pytest.approx(1.10005, abs=1e-9)
    assert sent_long["tp"] == pytest.approx(1.10500, abs=1e-9)
    assert bool(broker.db.get_position(long_id)["breakeven_moved"]) is True

    # 3f. Валидный SHORT с округлением к tick_size=0.00005 и сохранением TP
    fake_mt5.bid = 1.10000
    fake_mt5.ask = 1.10010
    assert broker.modify_position_sl(short_id, 1.10102, breakeven_moved=True) is True
    assert len(fake_mt5.order_send_calls) == 2
    sent_short = fake_mt5.order_send_calls[1]
    assert sent_short["sl"] == pytest.approx(1.10100, abs=1e-9)
    assert sent_short["tp"] == pytest.approx(1.09600, abs=1e-9)
    assert bool(broker.db.get_position(short_id)["breakeven_moved"]) is True
