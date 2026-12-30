"""
Регрессионные тесты совместимости `mt5linux==0.1.9` + RPyC (`import datetime`)
и защиты пост-исполнения `place_market_order()` от ложных `ORDER ERROR`:
1. `mt5_bridge.get_mt5_module()` выполняет `conn.execute("import datetime")`
   при первом подключении и повторно после `reset_mt5_bridge()`, а при отсутствии
   атрибута логирует WARNING (best-effort, без падения).
2. `MT5Broker.place_market_order()` при успешном `order_send` (`DONE`) и сбое
   пост-филла (`_get_deals_for_order` -> `NameError("name 'datetime' is not defined")`
   или сбое `_resolve_position_identity_from_result`) НЕ падает в `ORDER ERROR`,
   регистрирует позицию со статусом FILLED по `result.price`/`result.order`,
   возвращает событие `ORDER_FILLED` и корректно учитывается в `orders_opened`.
3. `MT5Broker._history_deals_get_range()` передаёт серверные Unix-timestamp
   с учётом смещения сервера (`UTC+2`, без сдвига на 2ч), не падает на
   `mt5linux`-подобном `eval` без `datetime` и корректно делает фолбэк на
   серверные `datetime` после предзагрузки `import datetime` через `mt5_bridge`.
"""

from __future__ import annotations

import logging
import sys
import types
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

import mt5_bridge
import mt5_broker
from mt5_broker import MT5Broker
from risk_manager import RiskManager
from storage import TradeDatabase
from trade_manager import TradeManager


# ---------------------------------------------------------------------------
# 1. mt5_bridge: execute("import datetime") on first connect & after reset
# ---------------------------------------------------------------------------


def test_mt5_bridge_imports_datetime_on_connect_and_after_reset(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    monkeypatch.delenv("MT5_BRIDGE_HOST", raising=False)
    monkeypatch.delenv("MT5_BRIDGE_PORT", raising=False)

    created: List[Any] = []

    class _FakeRPyCConn:
        def __init__(self) -> None:
            self._config: Dict[str, Any] = {}
            self.executed: List[str] = []
            self.closed: bool = False

        def execute(self, cmd: str) -> None:
            self.executed.append(cmd)

        def close(self) -> None:
            self.closed = True

    class _FakeRemoteMT5:
        def __init__(self, host: str = "localhost", port: int = 18812) -> None:
            self.host = host
            self.port = port
            # Exact mangled attribute name used by mt5linux==0.1.9 (self.__conn)
            self._MetaTrader5__conn = _FakeRPyCConn()
            created.append(self)

    fake_pkg = types.ModuleType("mt5linux")
    fake_pkg.MetaTrader5 = _FakeRemoteMT5
    monkeypatch.setitem(sys.modules, "mt5linux", fake_pkg)

    mt5_bridge.reset_mt5_bridge()
    try:
        client1 = mt5_bridge.get_mt5_module(bridge_host="mt5-wine-1pct", bridge_port=18812)
        assert len(created) == 1
        assert client1._MetaTrader5__conn.executed == ["import datetime"]

        # Cached client must not re-connect or re-execute unnecessarily
        client1_again = mt5_bridge.get_mt5_module(bridge_host="mt5-wine-1pct", bridge_port=18812)
        assert client1_again is client1
        assert len(created) == 1
        assert client1._MetaTrader5__conn.executed == ["import datetime"]

        # After reset_mt5_bridge(), old connection is closed and new one imports datetime again
        mt5_bridge.reset_mt5_bridge(bridge_host="mt5-wine-1pct", bridge_port=18812)
        assert client1._MetaTrader5__conn.closed is True

        client2 = mt5_bridge.get_mt5_module(bridge_host="mt5-wine-1pct", bridge_port=18812)
        assert client2 is not client1
        assert len(created) == 2
        assert client2._MetaTrader5__conn.executed == ["import datetime"]
    finally:
        mt5_bridge.reset_mt5_bridge()

    # Best-effort WARNING if client lacks RPyC connection / execute()
    class _NoConnRemoteMT5:
        def __init__(self, host: str = "localhost", port: int = 18812) -> None:
            self.host = host
            self.port = port

    fake_pkg.MetaTrader5 = _NoConnRemoteMT5
    mt5_bridge.reset_mt5_bridge()
    try:
        with caplog.at_level(logging.WARNING, logger="MT5Bridge"):
            client3 = mt5_bridge.get_mt5_module(bridge_host="mt5-wine-noconn", bridge_port=18812)
        assert isinstance(client3, _NoConnRemoteMT5)
        assert any("import datetime" in rec.message for rec in caplog.records)
    finally:
        mt5_bridge.reset_mt5_bridge()


# ---------------------------------------------------------------------------
# 2. place_market_order() post-fill NameError guard (no false ORDER ERROR)
# ---------------------------------------------------------------------------


class _PostFillTestMT5:
    TRADE_ACTION_DEAL = 1
    TRADE_ACTION_PENDING = 5
    TRADE_ACTION_SLTP = 6
    TRADE_ACTION_REMOVE = 8

    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    ORDER_TYPE_BUY_LIMIT = 2
    ORDER_TYPE_SELL_LIMIT = 3

    ORDER_FILLING_FOK = 0
    ORDER_FILLING_IOC = 1
    ORDER_FILLING_RETURN = 2
    SYMBOL_FILLING_FOK = 1
    SYMBOL_FILLING_IOC = 2

    ORDER_TIME_GTC = 0
    ORDER_TIME_SPECIFIED = 2
    SYMBOL_EXPIRATION_SPECIFIED = 4

    POSITION_TYPE_BUY = 0
    POSITION_TYPE_SELL = 1

    TRADE_RETCODE_DONE = 10009
    TRADE_RETCODE_DONE_PARTIAL = 10010
    TRADE_RETCODE_PLACED = 10008

    ACCOUNT_TRADE_MODE_DEMO = 0

    def __init__(self, order_ticket: int = 457241158, deal_ticket: int = 353695696, fill_price: float = 1.25120) -> None:
        self._order_ticket = order_ticket
        self._deal_ticket = deal_ticket
        self._fill_price = fill_price
        self.live_positions: List[Any] = []
        self.order_send_calls: int = 0

    def initialize(self, *args: Any, **kwargs: Any) -> bool:
        return True

    def shutdown(self) -> None:
        pass

    def last_error(self):
        return (0, "OK")

    def terminal_info(self):
        return SimpleNamespace(connected=True, trade_allowed=True)

    def account_info(self):
        return SimpleNamespace(
            login=62614933,
            server="Pepperstone-Demo",
            trade_mode=self.ACCOUNT_TRADE_MODE_DEMO,
            balance=10000.0,
            equity=10000.0,
            margin_free=9500.0,
            currency="USD",
            leverage=100,
            company="Pepperstone",
        )

    def symbols_get(self):
        return (SimpleNamespace(name="GBPUSD", visible=True, trade_mode=4),)

    def symbol_select(self, symbol: str, enable: bool = True) -> bool:
        return True

    def symbol_info(self, symbol: str):
        return SimpleNamespace(
            name=symbol,
            visible=True,
            digits=5,
            point=0.00001,
            trade_tick_size=0.00001,
            trade_tick_value=1.0,
            trade_tick_value_profit=1.0,
            trade_tick_value_loss=1.0,
            trade_contract_size=100000.0,
            volume_min=0.01,
            volume_max=100.0,
            volume_step=0.01,
            filling_mode=self.SYMBOL_FILLING_IOC,
            trade_stops_level=5,
            trade_freeze_level=0,
            expiration_mode=self.SYMBOL_EXPIRATION_SPECIFIED,
            trade_mode=4,
            currency_profit="USD",
            currency_base="GBP",
            currency_margin="GBP",
        )

    def symbol_info_tick(self, symbol: str):
        return SimpleNamespace(bid=1.25100, ask=1.25115, time=1798622000)

    def order_calc_margin(self, order_type: int, symbol: str, volume: float, price: float) -> float:
        return float(volume) * 1000.0

    def order_calc_profit(self, order_type: int, symbol: str, volume: float, price_open: float, price_close: float) -> float:
        sign = 1.0 if order_type == self.ORDER_TYPE_BUY else -1.0
        return sign * (float(price_close) - float(price_open)) * 100000.0 * float(volume)

    def order_send(self, request: Dict[str, Any]):
        self.order_send_calls += 1
        return SimpleNamespace(
            retcode=self.TRADE_RETCODE_DONE,
            order=self._order_ticket,
            deal=self._deal_ticket,
            price=self._fill_price,
            volume=float(request["volume"]),
            comment="Request executed",
        )

    def positions_get(self, *args: Any, **kwargs: Any):
        return tuple(self.live_positions)

    def orders_get(self, *args: Any, **kwargs: Any):
        return ()

    def history_deals_get(self, *args: Any, **kwargs: Any):
        return ()


@pytest.mark.parametrize("fail_target", ["_get_deals_for_order", "_resolve_position_identity_from_result"])
def test_place_market_order_postfill_nameerror_registers_filled_without_order_error(
    fail_target: str,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    fake_mt5 = _PostFillTestMT5(order_ticket=457241158, deal_ticket=353695696, fill_price=1.25120)
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake_mt5)
    monkeypatch.setattr(mt5_broker, "is_mt5_bridge_mode", lambda **kwargs: False)
    monkeypatch.setattr(
        mt5_broker.DataProvider,
        "detect_mt5_server_utc_offset_hours",
        lambda self, mt5, **kw: 2.0,
    )

    monkeypatch.delenv("MT5_LOGIN", raising=False)
    monkeypatch.delenv("MT5_PASSWORD", raising=False)
    monkeypatch.delenv("MT5_SERVER", raising=False)
    monkeypatch.delenv("MT5_TERMINAL_PATH", raising=False)
    monkeypatch.delenv("MT5_BRIDGE_HOST", raising=False)

    db = TradeDatabase(db_path=str(tmp_path / f"postfill_{fail_target}.db"), initial_balance=10000.0)
    try:
        broker = MT5Broker(
            db=db,
            login=62614933,
            password="demo-password",
            server="Pepperstone-Demo",
            magic_number=20261209,
        )

        def _boom(*args: Any, **kwargs: Any):
            raise NameError("name 'datetime' is not defined")

        monkeypatch.setattr(broker, fail_target, _boom)

        rm = RiskManager(
            risk_per_trade_pct=1.0,
            max_open_positions=3,
            max_total_open_risk_pct=2.0,
            max_consecutive_losses=3,
            max_per_currency=1,
        )
        tm = TradeManager(broker=broker, risk_manager=rm)
        now = datetime(2026, 12, 30, 8, 0, 15, tzinfo=timezone.utc)
        signal = {
            "ticker": "GBPUSD=X",
            "symbol": "GBPUSD",
            "action": "LONG",
            "direction": "LONG",
            "entry_price": 1.25115,
            "stop_loss": 1.24615,
            "take_profit": 1.26115,
            "atr_1h": 0.00600,
            "adx_1h": 20.0,
            "spread_pips": 1.5,
            "screener_rank": 1,
            "confidence_score": 85.0,
            "directional_consensus": 0.90,
            "r2": 0.80,
            "rrr": 2.0,
            "reason": "Test market fill",
        }

        with caplog.at_level(logging.WARNING):
            events = tm.process_ai_signals([signal], now_utc=now)

        assert fake_mt5.order_send_calls == 1
        event_types = [e["type"] for e in events]
        assert "ORDER_ERROR" not in event_types
        assert "ORDER_FILLED" in event_types

        # Position & order are immediately persisted as FILLED / OPEN with result.price & result.order
        open_positions = db.get_open_positions()
        assert len(open_positions) == 1
        pos = open_positions[0]
        assert pos["status"] == "OPEN"
        assert pos["entry_price"] == pytest.approx(1.25120)
        assert int(pos["meta"]["mt5_ticket"]) == 457241158
        assert int(pos["meta"]["mt5_order"]) == 457241158
        assert int(pos["meta"]["mt5_deal"]) == 353695696

        # Warning was logged instead of failing the order
        assert any("datetime" in rec.message for rec in caplog.records)

        # Scheduler's orders_opened counter counts ORDER_FILLED and records scan_runs.orders_opened=1
        opened_cnt = sum(
            1 for e in events if str(e.get("type", "")).upper() in {"ORDER_PLACED", "ORDER_FILLED"}
        )
        assert opened_cnt == 1
        db.record_scan_run(
            source="modal",
            status="ok",
            orders_opened=opened_cnt,
            timestamp_utc=now,
        )
        latest_scan = db.get_latest_scan_run()
        assert latest_scan is not None
        assert int(latest_scan["orders_opened"]) == 1
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 3. _history_deals_get_range(): server UTC+2 offset alignment & RPyC eval safety
# ---------------------------------------------------------------------------


def test_history_deals_get_range_server_offset_and_rpyc_eval_safety(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
):
    """
    Проверяет:
    1) При серверном смещении UTC+2 окно [utc_from, utc_to] сдвигается в серверное время
       (int(utc_ts) + 7200), чтобы узкое окно находило сделку без 2-часового сдвига.
    2) Даже если RPyC `eval` namespace НЕ содержит `datetime`, `int`-вызов работает без NameError.
    3) Если бэкэнд/мок отвергает `int` (`TypeError`) и требует `datetime`, происходит фолбэк
       на серверные `datetime` (также со сдвигом +2ч), и после `mt5_bridge` (`import datetime`)
       RPyC `eval` отрабатывает чисто.
    """
    # Deal happened at 2026-12-30 07:13:58 UTC => MT5 server time (UTC+2) = 09:13:58
    deal_utc = datetime(2026, 12, 30, 7, 13, 58, tzinfo=timezone.utc)
    server_offset_sec = 2 * 3600
    deal_server_epoch = int(deal_utc.timestamp()) + server_offset_sec

    sample_deal = SimpleNamespace(
        ticket=353695696,
        order=457241158,
        position_id=457241158,
        time=deal_server_epoch,
        symbol="GBPUSD",
        price=1.25120,
        profit=0.0,
        commission=0.0,
        swap=0.0,
    )

    class _ServerMT5:
        def __init__(self, require_datetime: bool = False) -> None:
            self.require_datetime = require_datetime
            self.seen_args: List[tuple] = []

        def history_deals_get(self, *args: Any, **kwargs: Any):
            self.seen_args.append(args)
            if len(args) != 2:
                return ()
            a_from, a_to = args
            if self.require_datetime:
                if not (isinstance(a_from, datetime) and isinstance(a_to, datetime)):
                    raise TypeError("datetime required")
                # Simulates Wine server in UTC converting naive server-time datetime -> epoch
                ts_from = int(a_from.replace(tzinfo=timezone.utc).timestamp())
                ts_to = int(a_to.replace(tzinfo=timezone.utc).timestamp())
            else:
                ts_from = int(a_from)
                ts_to = int(a_to)
            if ts_from <= sample_deal.time <= ts_to:
                return (sample_deal,)
            return ()

    class _Mt5LinuxEvalProxy:
        """Эмулирует точное поведение `mt5linux==0.1.9`: eval(f'mt5.history_deals_get(*{args},**{kwargs})')."""

        def __init__(self, target_mt5: Any) -> None:
            self._ns: Dict[str, Any] = {"mt5": target_mt5}

            class _Conn:
                def __init__(self, ns: Dict[str, Any]) -> None:
                    self._ns = ns
                    self._config: Dict[str, Any] = {}

                def execute(self, cmd: str) -> None:
                    exec(cmd, self._ns)

                def eval(self, expr: str) -> Any:
                    return eval(expr, self._ns)

            self._MetaTrader5__conn = _Conn(self._ns)

        def history_deals_get(self, *args: Any, **kwargs: Any):
            code = f"mt5.history_deals_get(*{args},**{kwargs})"
            return self._MetaTrader5__conn.eval(code)

    # Case A: int timestamps work WITHOUT `import datetime` in RPyC namespace & match tight +-60s UTC window
    srv_int = _ServerMT5(require_datetime=False)
    proxy_int = _Mt5LinuxEvalProxy(srv_int)

    monkeypatch.delenv("MT5_LOGIN", raising=False)
    monkeypatch.delenv("MT5_PASSWORD", raising=False)
    monkeypatch.delenv("MT5_SERVER", raising=False)
    monkeypatch.delenv("MT5_TERMINAL_PATH", raising=False)
    monkeypatch.delenv("MT5_BRIDGE_HOST", raising=False)

    base_mt5 = _PostFillTestMT5()
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: base_mt5)
    monkeypatch.setattr(mt5_broker, "is_mt5_bridge_mode", lambda **kwargs: False)
    monkeypatch.setattr(
        mt5_broker.DataProvider,
        "detect_mt5_server_utc_offset_hours",
        lambda self, mt5, **kw: 2.0,
    )

    db = TradeDatabase(db_path=str(tmp_path / "deals_range.db"), initial_balance=10000.0)
    try:
        broker = MT5Broker(
            db=db,
            login=62614933,
            password="demo-password",
            server="Pepperstone-Demo",
            magic_number=20261209,
        )
        broker._mt5 = proxy_int

        # Tight +-60s window around deal_utc (would MISS deal if 2h server offset were not applied!)
        res = broker._history_deals_get_range(
            deal_utc - timedelta(seconds=60),
            deal_utc + timedelta(seconds=60),
        )
        assert len(res) == 1
        assert res[0].ticket == 353695696
        assert srv_int.seen_args == [(deal_server_epoch - 60, deal_server_epoch + 60)]

        # Case B: backend requiring datetime falls back to server-aligned naive datetime;
        # after mt5_bridge._bootstrap_rpyc_namespace(), RPyC eval succeeds without NameError!
        srv_dt = _ServerMT5(require_datetime=True)
        proxy_dt = _Mt5LinuxEvalProxy(srv_dt)
        assert mt5_bridge._bootstrap_rpyc_namespace(proxy_dt) is True
        broker._mt5 = proxy_dt

        res_dt = broker._history_deals_get_range(
            deal_utc - timedelta(seconds=60),
            deal_utc + timedelta(seconds=60),
        )
        assert len(res_dt) == 1
        assert res_dt[0].ticket == 353695696
        # Second call was the datetime fallback shifted by +2h
        dt_from_arg, dt_to_arg = srv_dt.seen_args[-1]
        assert isinstance(dt_from_arg, datetime) and dt_from_arg.tzinfo is None
        assert dt_from_arg == datetime(2026, 12, 30, 9, 12, 58)
        assert dt_to_arg == datetime(2026, 12, 30, 9, 14, 58)
    finally:
        db.close()
