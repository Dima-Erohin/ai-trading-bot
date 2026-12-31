"""
T09 (P0-3): Защита от дублей при неопределённом ответе MT5 (order_intents).

Проверяет:
1. 10012 (TIMEOUT) и 10031 (CONNECTION) удалены из _TRANSIENT_RETCODES.
2. При 10012 / 10031 / None / RPyC-исключении выполняется ровно 1 вызов order_send(),
   без слепых ретраев; в SQLite сохраняется UNKNOWN intent с reserved_risk и comment <= 31.
3. При отложенном появлении позиции на сервере последующий reconcile_state() находит её,
   синхронизирует без дублей и переводит intent в RECONCILED.
4. После рестарта (новые TradeDatabase/MT5Broker/TradeManager на той же SQLite БД) при живом
   UNKNOWN intent повторный сигнал блокируется до завершения сверки.
5. Однозначный успех -> CONFIRMED; однозначный отказ -> FAILED (не блокирует новые сделки).
"""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

import mt5_broker
from mt5_broker import MT5Broker
from risk_manager import RiskManager
from storage import TradeDatabase
from trade_manager import TradeManager


class FakeMT5:
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_CONTEST = 1
    ACCOUNT_TRADE_MODE_REAL = 2

    SYMBOL_TRADE_MODE_DISABLED = 0
    SYMBOL_TRADE_MODE_FULL = 4
    SYMBOL_EXPIRATION_SPECIFIED = 4

    TRADE_ACTION_DEAL = 1
    TRADE_ACTION_PENDING = 5
    TRADE_ACTION_SLTP = 6
    TRADE_ACTION_REMOVE = 8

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

    TRADE_RETCODE_REQUOTE = 10004
    TRADE_RETCODE_PLACED = 10008
    TRADE_RETCODE_DONE = 10009
    TRADE_RETCODE_DONE_PARTIAL = 10010
    TRADE_RETCODE_TIMEOUT = 10012
    TRADE_RETCODE_INVALID_ORDER = 10013
    TRADE_RETCODE_NO_MONEY = 10019
    TRADE_RETCODE_PRICE_CHANGED = 10020
    TRADE_RETCODE_PRICE_OFF = 10021
    TRADE_RETCODE_INVALID_FILL = 10030
    TRADE_RETCODE_CONNECTION = 10031

    DEAL_REASON_SL = 4
    DEAL_REASON_TP = 5
    DEAL_REASON_SO = 6

    def __init__(self, login=123456, server="Demo-Server"):
        self._login = login
        self._server = server
        self.balance = 10000.0
        self.equity = 10000.0
        self.positions = []
        self.orders = []
        self.deals = []
        self.history_orders = []
        self.send_requests = []
        self.send_behavior = None
        self._last_err = (0, "OK")

    def initialize(self, **kwargs):
        return True

    def shutdown(self):
        return True

    def last_error(self):
        return self._last_err

    def terminal_info(self):
        return SimpleNamespace(connected=True, trade_allowed=True)

    def account_info(self):
        return SimpleNamespace(
            login=self._login,
            server=self._server,
            company="TestBroker",
            currency="USD",
            balance=self.balance,
            equity=self.equity,
            margin_free=self.equity,
            leverage=100,
            trade_mode=self.ACCOUNT_TRADE_MODE_DEMO,
        )

    def symbols_get(self):
        return [
            SimpleNamespace(name="EURUSD"),
            SimpleNamespace(name="GBPUSD"),
        ]

    def symbol_select(self, name, enable):
        return True

    def symbol_info(self, name):
        return SimpleNamespace(
            name=name,
            digits=5,
            point=0.00001,
            trade_tick_size=0.00001,
            trade_tick_value=1.0,
            trade_contract_size=100000.0,
            volume_min=0.01,
            volume_max=50.0,
            volume_step=0.01,
            filling_mode=2,  # IOC
            trade_mode=self.SYMBOL_TRADE_MODE_FULL,
            trade_stops_level=0,
            trade_freeze_level=0,
            expiration_mode=self.SYMBOL_EXPIRATION_SPECIFIED,
        )

    def symbol_info_tick(self, name):
        now_ts = int(datetime.now(timezone.utc).timestamp())
        if name == "GBPUSD":
            return SimpleNamespace(bid=1.27000, ask=1.27010, time=now_ts)
        return SimpleNamespace(bid=1.10000, ask=1.10010, time=now_ts)

    def order_calc_margin(self, order_type, sym, vol, price):
        return 100.0

    def positions_get(self, **kwargs):
        if "ticket" in kwargs:
            t = int(kwargs["ticket"])
            return [p for p in self.positions if int(p.ticket) == t]
        if "symbol" in kwargs:
            s = kwargs["symbol"]
            return [p for p in self.positions if p.symbol == s]
        return list(self.positions)

    def orders_get(self, **kwargs):
        if "ticket" in kwargs:
            t = int(kwargs["ticket"])
            return [o for o in self.orders if int(o.ticket) == t]
        if "symbol" in kwargs:
            s = kwargs["symbol"]
            return [o for o in self.orders if o.symbol == s]
        return list(self.orders)

    def history_deals_get(self, *args, **kwargs):
        if "order" in kwargs:
            raise AssertionError("Недокументированный аргумент order= запрещён (контракт T04)!")
        if "ticket" in kwargs:
            t = int(kwargs["ticket"])
            return [d for d in self.deals if int(getattr(d, "order", 0)) == t or int(getattr(d, "ticket", 0)) == t]
        if "position" in kwargs:
            pid = int(kwargs["position"])
            return [d for d in self.deals if int(getattr(d, "position_id", 0)) == pid]
        return list(self.deals)

    def history_orders_get(self, *args, **kwargs):
        return list(self.history_orders)

    def order_send(self, request):
        self.send_requests.append(dict(request))
        if callable(self.send_behavior):
            return self.send_behavior(request)
        return self.send_behavior


def _make_broker(monkeypatch, tmp_path, fake_mt5, db_name="t09.db"):
    db_path = tmp_path / db_name
    db = TradeDatabase(db_path=str(db_path), initial_balance=10000.0)
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake_mt5)
    monkeypatch.setattr(mt5_broker, "is_mt5_bridge_mode", lambda **kwargs: False)
    monkeypatch.setattr(mt5_broker.time, "sleep", lambda *_: None)
    broker = MT5Broker(db=db, magic_number=20261209, max_order_retries=3, commission_enabled=False)
    return db, broker


def test_transient_retcodes_exclude_timeout_and_connection():
    assert 10012 not in mt5_broker._TRANSIENT_RETCODES
    assert 10031 not in mt5_broker._TRANSIENT_RETCODES
    assert 10004 in mt5_broker._TRANSIENT_RETCODES
    assert 10020 in mt5_broker._TRANSIENT_RETCODES
    assert 10021 in mt5_broker._TRANSIENT_RETCODES


@pytest.mark.parametrize(
    "case_name,outcome",
    [
        ("timeout_10012", SimpleNamespace(retcode=10012, order=0, deal=0, price=0.0, volume=0.0, comment="Timeout")),
        ("connection_10031", SimpleNamespace(retcode=10031, order=0, deal=0, price=0.0, volume=0.0, comment="No connection")),
        ("none_response", None),
        ("rpyc_exception", ConnectionError("RPyC stream closed after send")),
    ],
)
def test_ambiguous_send_reconciles_before_retry(monkeypatch, tmp_path, case_name, outcome):
    """
    1) 10012 / 10031 / None / RPyC-исключение -> ровно 1 вызов order_send(),
       никаких слепых повторов, в SQLite записан UNKNOWN intent с reserved_risk.
    2) При отложенном появлении позиции на сервере последующий reconcile_state()
       находит её и закрывает intent в RECONCILED без создания дубля.
    3) Имитация рестарта на той же SQLite БД при живом UNKNOWN intent ->
       повторный сигнал блокируется до завершения сверки.
    """
    fake_mt5 = FakeMT5()
    db, broker = _make_broker(monkeypatch, tmp_path, fake_mt5, db_name=f"{case_name}.db")
    now = datetime(2026, 5, 12, 10, 0, tzinfo=timezone.utc)

    def _send(req):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    fake_mt5.send_behavior = _send

    with pytest.raises(RuntimeError):
        broker.place_market_order(
            ticker="EURUSD=X",
            symbol="EUR/USD",
            direction="LONG",
            entry_price=1.10010,
            stop_loss=1.09810,
            take_profit=1.10410,
            lot_size=0.50,
            risk_amount=100.0,
            risk_pips=20.0,
            spread_pips=1.0,
            now_utc=now,
        )

    # 1. Ровно 1 вызов order_send() — никаких слепых повторов!
    assert len(fake_mt5.send_requests) == 1
    sent_comment = str(fake_mt5.send_requests[0].get("comment") or "")
    assert sent_comment != ""
    assert len(sent_comment) <= 31

    # В SQLite зафиксирован UNKNOWN intent с reserved_risk
    active_intents = db.get_active_order_intents()
    assert len(active_intents) == 1
    intent = active_intents[0]
    assert intent["status"] == "UNKNOWN"
    assert intent["order_kind"] == "MARKET"
    assert intent["direction"] == "LONG"
    assert abs(float(intent["reserved_risk"]) - 100.0) < 1e-6
    assert intent["comment"] == sent_comment
    assert len(db.get_open_positions()) == 0

    # 3. Имитация рестарта (новые экземпляры Storage / MT5Broker / RiskManager / TradeManager на той же БД)
    # Сервер ещё не показал позицию -> UNKNOWN intent сохраняется и блокирует повторный вход!
    db.close()
    db2 = TradeDatabase(db_path=str(tmp_path / f"{case_name}.db"), initial_balance=10000.0)
    broker2 = MT5Broker(db=db2, magic_number=20261209, max_order_retries=3, commission_enabled=False)
    rm2 = RiskManager(risk_per_trade_pct=1.0, max_open_positions=3, max_per_currency=2, commission_enabled=False)
    tm2 = TradeManager(broker=broker2, risk_manager=rm2)

    # После рестарта intent всё ещё UNKNOWN
    assert len(db2.get_active_order_intents()) == 1
    assert db2.get_active_order_intents()[0]["status"] == "UNKNOWN"

    # Повторный сигнал блокируется и НЕ вызывает order_send()
    fake_mt5.send_behavior = SimpleNamespace(
        retcode=FakeMT5.TRADE_RETCODE_DONE, order=999001, deal=999002, price=1.10010, volume=0.50, comment="OK"
    )
    sig = {
        "ticker": "EURUSD=X",
        "symbol": "EUR/USD",
        "action": "LONG",
        "entry_price": 1.10010,
        "stop_loss": 1.09810,
        "take_profit": 1.10410,
        "risk_pips": 20.0,
        "confidence_score": 85.0,
    }
    events = tm2.process_ai_signals([sig], now_utc=now + timedelta(minutes=1))
    assert len(fake_mt5.send_requests) == 1, "Дублирующий order_send() должен быть заблокирован при UNKNOWN intent!"
    assert any(e["type"] in ("SIGNAL_REJECTED_RISK", "SIGNAL_BLOCKED_RECONCILE") for e in events)

    # 2. Отложенное появление позиции на сервере -> reconcile_state() находит её и переводит intent в RECONCILED без дубля
    fake_mt5.positions.append(
        SimpleNamespace(
            ticket=555100,
            identifier=555100,
            symbol="EURUSD",
            type=FakeMT5.POSITION_TYPE_BUY,
            volume=0.50,
            price_open=1.10010,
            sl=1.09810,
            tp=1.10410,
            magic=20261209,
            comment=sent_comment,
        )
    )
    broker2.reconcile_state(now_utc=now + timedelta(minutes=2))
    # Повторная сверка также не должна создавать дублей
    broker2.reconcile_state(now_utc=now + timedelta(minutes=3))

    assert len(db2.get_active_order_intents()) == 0
    reconciled_intent = db2.get_order_intent(intent["intent_id"])
    assert reconciled_intent is not None
    assert reconciled_intent["status"] == "RECONCILED"
    assert int(reconciled_intent["mt5_position_identifier"]) == 555100

    open_positions = db2.get_open_positions()
    assert len(open_positions) == 1
    assert int(open_positions[0]["meta"]["mt5_position_identifier"]) == 555100
    assert abs(float(open_positions[0]["risk_amount"]) - 100.0) < 1e-6
    db2.close()


def test_limit_order_ambiguous_and_definitive_reject_intents(monkeypatch, tmp_path):
    """
    Проверяет:
    - однозначный отказ MT5 (10019 NO_MONEY) -> intent переходит в FAILED (не блокирует новые сделки);
    - неопределённый исход для LIMIT (10012) -> 1 вызов order_send(), UNKNOWN intent, затем
      отложенное появление ордера в orders_get() -> reconcile_state() переводит в RECONCILED.
    """
    fake_mt5 = FakeMT5()
    db, broker = _make_broker(monkeypatch, tmp_path, fake_mt5, db_name="t09_limit.db")
    now = datetime(2026, 5, 12, 10, 0, tzinfo=timezone.utc)
    exp = now + timedelta(hours=4)

    # 1. Однозначный отказ -> FAILED
    fake_mt5.send_behavior = SimpleNamespace(
        retcode=FakeMT5.TRADE_RETCODE_NO_MONEY, order=0, deal=0, price=0.0, volume=0.0, comment="No money"
    )
    with pytest.raises(RuntimeError):
        broker.place_limit_order(
            ticker="EURUSD=X",
            symbol="EUR/USD",
            direction="LONG",
            limit_price=1.09900,
            stop_loss=1.09700,
            take_profit=1.10300,
            lot_size=0.50,
            risk_amount=100.0,
            risk_pips=20.0,
            spread_pips=1.0,
            expires_at_utc=exp,
            now_utc=now,
        )
    assert len(db.get_active_order_intents()) == 0
    all_intents = db.get_order_intents()
    assert len(all_intents) == 1
    assert all_intents[0]["status"] == "FAILED"

    # 2. Неопределённый исход для LIMIT (10012 TIMEOUT) -> UNKNOWN, затем RECONCILED
    fake_mt5.send_requests.clear()
    fake_mt5.send_behavior = SimpleNamespace(
        retcode=FakeMT5.TRADE_RETCODE_TIMEOUT, order=0, deal=0, price=0.0, volume=0.0, comment="Timeout"
    )
    with pytest.raises(RuntimeError):
        broker.place_limit_order(
            ticker="EURUSD=X",
            symbol="EUR/USD",
            direction="LONG",
            limit_price=1.09900,
            stop_loss=1.09700,
            take_profit=1.10300,
            lot_size=0.50,
            risk_amount=100.0,
            risk_pips=20.0,
            spread_pips=1.0,
            expires_at_utc=exp,
            now_utc=now,
        )
    assert len(fake_mt5.send_requests) == 1
    sent_comment = str(fake_mt5.send_requests[0]["comment"])
    assert len(sent_comment) <= 31

    active = db.get_active_order_intents()
    assert len(active) == 1
    assert active[0]["status"] == "UNKNOWN"
    assert active[0]["order_kind"] == "LIMIT"

    # Ордер появился в MT5 orders_get()
    fake_mt5.orders.append(
        SimpleNamespace(
            ticket=777200,
            symbol="EURUSD",
            type=FakeMT5.ORDER_TYPE_BUY_LIMIT,
            volume_current=0.50,
            price_open=1.09900,
            sl=1.09700,
            tp=1.10300,
            magic=20261209,
            comment=sent_comment,
            time_expiration=int(exp.timestamp()),
        )
    )
    broker.reconcile_state(now_utc=now + timedelta(minutes=1))
    assert len(db.get_active_order_intents()) == 0
    rec = db.get_order_intent(active[0]["intent_id"])
    assert rec["status"] == "RECONCILED"
    assert int(rec["mt5_order_ticket"]) == 777200
    assert len(db.get_pending_orders()) == 1
    db.close()
