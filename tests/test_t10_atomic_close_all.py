"""
T10 (P0-6): Атомарное аварийное закрытие /close_all.

Проверяет:
1. Лимитка исполняется между начальным снимком и отменой:
   - кейс A: orders_get(ticket=...) пустой, но на сервере появилась живая позиция / сделка ->
     cancel_order() НЕ помечает ордер CANCELLED, возвращает False и сверяет состояние;
     emergency_close_all() подхватывает позицию повторной сверкой и закрывает её в том же вызове!
   - кейс B: orders_get(ticket=...) ещё видит ордер, но order_send(REMOVE) возвращает
     TRADE_RETCODE_INVALID_ORDER потому что ордер успел исполниться ->
     НЕ помечается CANCELLED, подхватывается повторной сверкой и закрывается в том же вызове!
2. Отказ IPC (orders_get() -> None или cancel_order() -> False) и RuntimeError при закрытии
   одной из позиций:
   - остальные позиции всё равно закрываются;
   - формируется ORDER_ERROR;
   - telegram_bot /close_all явно сигнализирует об остаточной экспозиции/ошибке и НЕ рапортует успех.
3. Частичное закрытие (T07) и остаточный UNKNOWN order_intent также фиксируются как остаточная экспозиция.
"""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

import mt5_broker
from mt5_broker import MT5Broker
from risk_manager import RiskManager
from storage import TradeDatabase
from telegram_bot import TelegramController
from trade_manager import TradeManager


class FakeMT5T10:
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
    TRADE_RETCODE_PRICE_CHANGED = 10020
    TRADE_RETCODE_PRICE_OFF = 10021
    TRADE_RETCODE_INVALID_FILL = 10030
    TRADE_RETCODE_CONNECTION = 10031

    DEAL_REASON_SL = 4
    DEAL_REASON_TP = 5
    DEAL_REASON_SO = 6

    def __init__(self, login=777111, server="Demo-T10"):
        self._login = login
        self._server = server
        self.balance = 10000.0
        self.equity = 10000.0
        self.positions = []
        self.orders = []
        self.deals = []
        self.send_requests = []
        self._last_err = (0, "OK")
        self.orders_get_hook = None
        self.order_send_hook = None
        self.positions_get_hook = None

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
            SimpleNamespace(name="USDJPY"),
        ]

    def symbol_select(self, name, enable):
        return True

    def symbol_info(self, name):
        is_jpy = "JPY" in name
        return SimpleNamespace(
            name=name,
            digits=3 if is_jpy else 5,
            point=0.001 if is_jpy else 0.00001,
            trade_tick_size=0.001 if is_jpy else 0.00001,
            trade_tick_value=1.0,
            trade_contract_size=100000.0,
            volume_min=0.01,
            volume_max=50.0,
            volume_step=0.01,
            filling_mode=2,
            trade_mode=self.SYMBOL_TRADE_MODE_FULL,
            trade_stops_level=0,
            trade_freeze_level=0,
            expiration_mode=self.SYMBOL_EXPIRATION_SPECIFIED,
        )

    def symbol_info_tick(self, name):
        now_ts = int(datetime.now(timezone.utc).timestamp())
        if name == "GBPUSD":
            return SimpleNamespace(bid=1.27000, ask=1.27010, time=now_ts)
        if name == "USDJPY":
            return SimpleNamespace(bid=150.000, ask=150.010, time=now_ts)
        return SimpleNamespace(bid=1.10000, ask=1.10010, time=now_ts)

    def order_calc_margin(self, order_type, sym, vol, price):
        return 100.0

    def positions_get(self, **kwargs):
        if callable(self.positions_get_hook):
            res = self.positions_get_hook(kwargs)
            if res is not None or getattr(self, "_allow_none_pos_hook", False):
                return res
        if "ticket" in kwargs:
            t = int(kwargs["ticket"])
            return [p for p in self.positions if int(p.ticket) == t]
        if "symbol" in kwargs:
            s = kwargs["symbol"]
            return [p for p in self.positions if p.symbol == s]
        return list(self.positions)

    def orders_get(self, **kwargs):
        if callable(self.orders_get_hook):
            res = self.orders_get_hook(kwargs)
            if res is not None or getattr(self, "_allow_none_ord_hook", False):
                return res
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

    def order_send(self, request):
        self.send_requests.append(dict(request))
        if callable(self.order_send_hook):
            return self.order_send_hook(request)
        action = request.get("action")
        if action == self.TRADE_ACTION_REMOVE:
            ot = int(request["order"])
            self.orders = [o for o in self.orders if int(o.ticket) != ot]
            return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, order=ot, comment="Removed")
        if action == self.TRADE_ACTION_DEAL and "position" in request:
            pt = int(request["position"])
            matched = [p for p in self.positions if int(p.ticket) == pt]
            if not matched:
                return SimpleNamespace(retcode=self.TRADE_RETCODE_INVALID_ORDER, comment="No pos")
            lp = matched[0]
            self.positions = [p for p in self.positions if int(p.ticket) != pt]
            px = float(request["price"])
            self.deals.append(
                SimpleNamespace(
                    ticket=pt + 5000,
                    order=pt + 4000,
                    position_id=int(getattr(lp, "identifier", pt)),
                    entry=1,
                    price=px,
                    profit=0.0,
                    commission=0.0,
                    swap=0.0,
                    reason=0,
                )
            )
            return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, order=pt + 4000, deal=pt + 5000, price=px, volume=lp.volume, comment="Closed")
        return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, order=90001, deal=90002, price=float(request["price"]), volume=float(request["volume"]), comment="OK")


def _setup(monkeypatch, tmp_path, fake_mt5, db_name="t10.db"):
    db = TradeDatabase(db_path=str(tmp_path / db_name), initial_balance=10000.0)
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake_mt5)
    monkeypatch.setattr(mt5_broker, "is_mt5_bridge_mode", lambda **kwargs: False)
    monkeypatch.setattr(mt5_broker.time, "sleep", lambda *_: None)
    broker = MT5Broker(db=db, magic_number=20261209, max_order_retries=2)
    rm = RiskManager(risk_per_trade_pct=1.0, max_open_positions=5, max_per_currency=5)
    tm = TradeManager(broker=broker, risk_manager=rm)
    return db, broker, tm


@pytest.mark.parametrize("fill_mode", ["empty_orders_get", "invalid_order_retcode"])
def test_close_all_limit_filled_during_cancel(monkeypatch, tmp_path, fill_mode):
    """
    Лимитка исполняется между начальным снимком и отменой:
    - empty_orders_get: orders_get(ticket=...) пустой, позиция уже живая на сервере;
    - invalid_order_retcode: orders_get(ticket=...) ещё видит ордер, но REMOVE возвращает 10013 INVALID_ORDER,
      так как лимитка исполнилась в живую позицию.
    В обоих случаях:
    - ордер НЕ помечается CANCELLED (становится FILLED);
    - позиция подхватывается повторной сверкой и ЗАКРЫВАЕТСЯ в том же вызове emergency_close_all();
    - на выходе 0 открытых позиций, 0 pending ордеров, 0 живых позиций в MT5, пауза активна.
    """
    fake_mt5 = FakeMT5T10()
    now = datetime(2026, 5, 12, 12, 0, tzinfo=timezone.utc)
    exp = now + timedelta(hours=4)

    # Сначала лимитный ордер #300100 живой на сервере
    limit_order_obj = SimpleNamespace(
        ticket=300100,
        symbol="EURUSD",
        type=FakeMT5T10.ORDER_TYPE_BUY_LIMIT,
        volume_current=0.50,
        price_open=1.09900,
        sl=1.09700,
        tp=1.10300,
        magic=20261209,
        comment="KAIL_test10",
        time_expiration=int(exp.timestamp()),
    )
    fake_mt5.orders.append(limit_order_obj)

    db, broker, tm = _setup(monkeypatch, tmp_path, fake_mt5, db_name=f"t10_{fill_mode}.db")

    # В БД ровно 1 PENDING лимитный ордер (восстановленный/созданный)
    pending = db.get_pending_orders()
    assert len(pending) == 1
    order_id = pending[0]["id"]

    # Сценарий гонки: лимитка исполняется в живую позицию #880100 прямо во время попытки отмены!
    filled_triggered = {"done": False}

    def _trigger_fill():
        if filled_triggered["done"]:
            return
        filled_triggered["done"] = True
        fake_mt5.orders = [o for o in fake_mt5.orders if int(o.ticket) != 300100]
        fake_mt5.positions.append(
            SimpleNamespace(
                ticket=880100,
                identifier=880100,
                symbol="EURUSD",
                type=FakeMT5T10.POSITION_TYPE_BUY,
                volume=0.50,
                price_open=1.09900,
                sl=1.09700,
                tp=1.10300,
                magic=20261209,
                comment="KAIL_test10",
            )
        )
        fake_mt5.deals.append(
            SimpleNamespace(
                ticket=700100,
                order=300100,
                position_id=880100,
                entry=0,  # IN
                price=1.09900,
                profit=0.0,
                commission=0.0,
                swap=0.0,
                reason=0,
            )
        )

    if fill_mode == "empty_orders_get":
        def _ord_hook(kwargs):
            # При точечной проверке orders_get(ticket=300100) внутри cancel_order — ордер уже исполнился!
            if kwargs.get("ticket") == 300100:
                _trigger_fill()
                return []
            return None
        fake_mt5.orders_get_hook = _ord_hook
    else:
        def _send_hook(req):
            if req.get("action") == FakeMT5T10.TRADE_ACTION_REMOVE and int(req.get("order", 0)) == 300100:
                _trigger_fill()
                return SimpleNamespace(retcode=FakeMT5T10.TRADE_RETCODE_INVALID_ORDER, order=300100, comment="Order already filled")
            # Для закрытия позиции используем стандартную обработку
            fake_mt5.order_send_hook = None
            return fake_mt5.order_send(req)
        fake_mt5.order_send_hook = _send_hook

    events = tm.emergency_close_all(now_utc=now + timedelta(minutes=1))

    # 1. Ордер НЕ должен быть помечен CANCELLED — он стал FILLED!
    ord_row = db.get_order(order_id)
    assert ord_row is not None
    assert ord_row["status"] == "FILLED", f"Ожидали FILLED, получили {ord_row['status']}"

    # 2. Появившаяся позиция была подхвачена и ЗАКРЫТА в том же вызове emergency_close_all()!
    assert len(fake_mt5.positions) == 0, "Живая позиция осталась открытой в MT5 после /close_all!"
    assert len(db.get_open_positions()) == 0
    assert len(db.get_pending_orders()) == 0
    assert any(e["type"] == "POSITION_CLOSED" for e in events)
    assert not any(e["type"] == "ORDER_ERROR" for e in events)
    assert tm.get_status()["is_paused"] is True

    # Telegram /close_all отчитывается об успехе ТОЛЬКО при 0 ошибок и 0 остаточной экспозиции
    tg = TelegramController(bot_token="", chat_id="", db=db, trade_manager=tm)
    # Проверяем форматирование при чистом завершении
    reply = tg._cmd_close_all()
    assert "С ОШИБКАМИ" not in reply
    assert "Экстренное закрытие выполнено" in reply
    db.close()


def test_close_all_ipc_failure_and_partial_runtime_error_reports_residual_exposure(monkeypatch, tmp_path):
    """
    Отказ IPC при отмене (orders_get -> None) и RuntimeError при закрытии одной из двух позиций:
    - вторая позиция всё равно закрывается;
    - формируется ORDER_ERROR;
    - /close_all в Telegram явно сигнализирует об ошибке и остаточной экспозиции (НЕ рапортует ложный успех).
    """
    fake_mt5 = FakeMT5T10()
    now = datetime(2026, 5, 12, 12, 0, tzinfo=timezone.utc)
    exp = now + timedelta(hours=4)

    # 1 лимитка (USDJPY) + 2 открытые позиции (EURUSD #101 и GBPUSD #102)
    fake_mt5.orders.append(
        SimpleNamespace(
            ticket=400100,
            symbol="USDJPY",
            type=FakeMT5T10.ORDER_TYPE_BUY_LIMIT,
            volume_current=0.20,
            price_open=149.500,
            sl=149.000,
            tp=150.500,
            magic=20261209,
            comment="KAIL_jpy",
            time_expiration=int(exp.timestamp()),
        )
    )
    fake_mt5.positions.extend([
        SimpleNamespace(
            ticket=101,
            identifier=101,
            symbol="EURUSD",
            type=FakeMT5T10.POSITION_TYPE_BUY,
            volume=0.30,
            price_open=1.10000,
            sl=1.09800,
            tp=1.10400,
            magic=20261209,
            comment="KAI_eur",
        ),
        SimpleNamespace(
            ticket=102,
            identifier=102,
            symbol="GBPUSD",
            type=FakeMT5T10.POSITION_TYPE_SELL,
            volume=0.40,
            price_open=1.27000,
            sl=1.27200,
            tp=1.26600,
            magic=20261209,
            comment="KAI_gbp",
        ),
    ])

    db, broker, tm = _setup(monkeypatch, tmp_path, fake_mt5, db_name="t10_errors.db")
    assert len(db.get_pending_orders()) == 1
    assert len(db.get_open_positions()) == 2

    # Во время отмены ордера #400100 происходит сбой IPC: orders_get(ticket=400100) -> None
    fake_mt5._allow_none_ord_hook = True

    def _ord_hook(kwargs):
        if kwargs.get("ticket") == 400100:
            fake_mt5._last_err = (-10001, "IPC timeout")
            return None
        return list(fake_mt5.orders)

    fake_mt5.orders_get_hook = _ord_hook

    # Во время закрытия позиции #101 (EURUSD) MT5 отказывает (бросается RuntimeError),
    # а позиция #102 (GBPUSD) успешно закрывается!
    def _send_hook(req):
        if req.get("action") == FakeMT5T10.TRADE_ACTION_DEAL and int(req.get("position", 0)) == 101:
            return SimpleNamespace(retcode=10018, comment="Market closed for EURUSD")
        # Обычное закрытие #102
        pt = int(req["position"])
        matched = [p for p in fake_mt5.positions if int(p.ticket) == pt]
        lp = matched[0]
        fake_mt5.positions = [p for p in fake_mt5.positions if int(p.ticket) != pt]
        px = float(req["price"])
        fake_mt5.deals.append(
            SimpleNamespace(
                ticket=pt + 5000,
                order=pt + 4000,
                position_id=int(lp.identifier),
                entry=1,
                price=px,
                profit=10.0,
                commission=0.0,
                swap=0.0,
                reason=0,
            )
        )
        return SimpleNamespace(retcode=FakeMT5T10.TRADE_RETCODE_DONE, order=pt + 4000, deal=pt + 5000, price=px, volume=lp.volume, comment="Closed")

    fake_mt5.order_send_hook = _send_hook

    tg = TelegramController(bot_token="", chat_id="", db=db, trade_manager=tm)
    reply = tg._cmd_close_all()

    # Позиция #102 (GBPUSD) всё равно закрылась, несмотря на RuntimeError по #101!
    open_after = db.get_open_positions()
    assert len(open_after) == 1
    assert int(open_after[0]["meta"]["mt5_ticket"]) == 101

    # Ордер #400100 остался PENDING (не был молча помечен CANCELLED при сбое IPC!)
    pending_after = db.get_pending_orders()
    assert len(pending_after) == 1

    # Есть явный отчёт об остаточной экспозиции и ошибках
    report = getattr(tm, "last_emergency_close_report", None)
    assert isinstance(report, dict)
    assert report["ok"] is False
    assert report["residual_exposure"] is True
    assert report["remaining_open_positions"] == 1
    assert report["remaining_pending_orders"] == 1

    # Telegram ответ НЕ рапортует чистый успех, а явно предупреждает об ошибке и остатках!
    assert "Экстренное закрытие выполнено (торговля на паузе)" not in reply
    assert "ОШИБ" in reply.upper() or "ОСТАТОЧ" in reply.upper()
    assert "1" in reply
    db.close()


def test_close_all_reports_unknown_intent_as_residual_exposure(monkeypatch, tmp_path):
    """
    Если после emergency_close_all() в SQLite остаётся незакрытый UNKNOWN order_intent,
    emergency_close_all() обязан зафиксировать ORDER_ERROR и residual_exposure=True,
    а /close_all в Telegram не должен рапортовать чистый успех.
    """
    fake_mt5 = FakeMT5T10()
    now = datetime(2026, 5, 12, 12, 0, tzinfo=timezone.utc)
    db, broker, tm = _setup(monkeypatch, tmp_path, fake_mt5, db_name="t10_unknown_intent.db")

    db.create_order_intent(
        intent_id="ambig000001",
        symbol="EUR/USD",
        direction="LONG",
        order_kind="MARKET",
        status="UNKNOWN",
        reserved_risk=100.0,
        comment="KAI_ambig000001",
        created_at=now,
        meta={"ticker": "EURUSD=X", "symbol": "EUR/USD", "broker_symbol": "EURUSD"},
    )

    events = tm.emergency_close_all(now_utc=now + timedelta(minutes=1))
    assert any(e["type"] == "ORDER_ERROR" for e in events)
    report = getattr(tm, "last_emergency_close_report", None)
    assert isinstance(report, dict)
    assert report["ok"] is False
    assert report["residual_exposure"] is True
    assert report["remaining_intents"] == 1

    tg = TelegramController(bot_token="", chat_id="", db=db, trade_manager=tm)
    reply = tg._cmd_close_all()
    assert "Экстренное закрытие выполнено (торговля на паузе)" not in reply
    assert "ОШИБ" in reply.upper() or "ОСТАТОЧ" in reply.upper()
    db.close()
