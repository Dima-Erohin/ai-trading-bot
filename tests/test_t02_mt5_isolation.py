import importlib.util
import sys
import time
import types
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import pytest

if "yfinance" not in sys.modules and importlib.util.find_spec("yfinance") is None:
    sys.modules["yfinance"] = types.ModuleType("yfinance")

import config
import mt5_bridge
import mt5_broker
from mt5_broker import MT5Broker
from storage import TradeDatabase


class FakeBridgeMT5:
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_REAL = 2
    SYMBOL_TRADE_MODE_DISABLED = 0
    SYMBOL_TRADE_MODE_FULL = 4
    SYMBOL_EXPIRATION_SPECIFIED = 4
    TRADE_RETCODE_DONE = 10009
    TRADE_RETCODE_DONE_PARTIAL = 10010
    TRADE_RETCODE_INVALID_FILL = 10030
    DEAL_REASON_SL = 4
    DEAL_REASON_TP = 5
    DEAL_REASON_SO = 6
    TIMEFRAME_H1 = 16385

    def __init__(
        self,
        symbols: List[str],
        utc_offset_hours: int,
        login: int,
        server: str = "DemoServer",
    ) -> None:
        self._symbols = list(symbols)
        self._utc_offset_hours = utc_offset_hours
        self._login = login
        self._server = server
        self.init_calls: List[Dict[str, Any]] = []
        self.shutdown_calls: int = 0

    def initialize(self, **kwargs: Any) -> bool:
        self.init_calls.append(dict(kwargs))
        return True

    def shutdown(self) -> None:
        self.shutdown_calls += 1

    def last_error(self) -> Tuple[int, str]:
        return (1, "Success")

    def terminal_info(self) -> SimpleNamespace:
        return SimpleNamespace(connected=True, trade_allowed=True)

    def account_info(self) -> SimpleNamespace:
        return SimpleNamespace(
            login=self._login,
            server=self._server,
            company="FakeBroker",
            currency="USD",
            balance=10000.0,
            equity=10000.0,
            margin_free=10000.0,
            leverage=100,
            trade_mode=self.ACCOUNT_TRADE_MODE_DEMO,
        )

    def symbols_get(self):
        return [SimpleNamespace(name=s) for s in self._symbols]

    def symbol_info(self, symbol: str) -> Optional[SimpleNamespace]:
        if symbol not in self._symbols:
            return None
        return SimpleNamespace(
            name=symbol,
            digits=5,
            point=0.00001,
            trade_tick_size=0.00001,
            trade_tick_value=1.0,
            trade_contract_size=100000.0,
            volume_min=0.01,
            volume_max=100.0,
            volume_step=0.01,
            trade_stops_level=0,
            trade_freeze_level=0,
            trade_mode=self.SYMBOL_TRADE_MODE_FULL,
            expiration_mode=self.SYMBOL_EXPIRATION_SPECIFIED,
            filling_mode=1,
        )

    def symbol_select(self, symbol: str, enable: bool) -> bool:
        return symbol in self._symbols

    def symbol_info_tick(self, symbol: str) -> Optional[SimpleNamespace]:
        if symbol not in self._symbols:
            return None
        shifted_ts = int(time.time()) + self._utc_offset_hours * 3600
        return SimpleNamespace(bid=1.10000, ask=1.10010, time=shifted_ts)

    def positions_get(self, ticket: Optional[int] = None, symbol: Optional[str] = None):
        return ()

    def orders_get(self, ticket: Optional[int] = None, symbol: Optional[str] = None):
        return ()

    def history_deals_get(self, ticket: Optional[int] = None, position: Optional[int] = None):
        return ()

    def copy_rates_from_pos(self, symbol: str, timeframe: int, start_pos: int, count: int):
        return None


def test_dual_bridge_without_global_mt5(monkeypatch):
    monkeypatch.setattr(config, "MT5_SERVER_UTC_OFFSET_HOURS", None)
    monkeypatch.delenv("MT5_BRIDGE_HOST", raising=False)
    monkeypatch.delenv("MT5_BRIDGE_PORT", raising=False)

    # Simulate Linux Dual-Demo environment where no global mt5 module exists
    if hasattr(mt5_broker, "mt5"):
        monkeypatch.setattr(mt5_broker, "mt5", None)

    bridge_1 = FakeBridgeMT5(
        symbols=["EURUSD.a", "XAUUSD.a"],
        utc_offset_hours=2,
        login=1001,
        server="DemoServer-A",
    )
    bridge_2 = FakeBridgeMT5(
        symbols=["EURUSD.b", "US500.b"],
        utc_offset_hours=3,
        login=2002,
        server="DemoServer-B",
    )
    routes = {
        ("mt5-wine-1pct", 18812): bridge_1,
        ("mt5-wine-2pct", 18812): bridge_2,
    }

    def fake_get_mt5_module(bridge_host: Optional[str] = None, bridge_port: Optional[int] = None):
        if not bridge_host:
            raise RuntimeError("Native MetaTrader5 not installed on Linux")
        key = (bridge_host, int(bridge_port or 18812))
        if key not in routes:
            raise RuntimeError(f"Unknown bridge endpoint: {key}")
        return routes[key]

    monkeypatch.setattr(mt5_broker, "get_mt5_module", fake_get_mt5_module)
    monkeypatch.setattr(mt5_bridge, "get_mt5_module", fake_get_mt5_module)

    broker_1 = MT5Broker(
        db=TradeDatabase(":memory:"),
        bridge_host="mt5-wine-1pct",
        bridge_port=18812,
    )
    broker_2 = MT5Broker(
        db=TradeDatabase(":memory:"),
        bridge_host="mt5-wine-2pct",
        bridge_port=18812,
    )

    assert not hasattr(mt5_broker, "mt5")

    assert broker_1.resolve_symbol("EURUSD=X") == "EURUSD.a"
    assert broker_1.resolve_symbol("US500") is None
    assert broker_1._server_utc_offset_hours == 2.0

    assert broker_2.resolve_symbol("EURUSD=X") == "EURUSD.b"
    assert broker_2.resolve_symbol("US500") == "US500.b"
    assert broker_2._server_utc_offset_hours == 3.0

    broker_1.disconnect()
    assert bridge_1.shutdown_calls == 1
    assert bridge_2.shutdown_calls == 0

    broker_2.disconnect()
    assert bridge_1.shutdown_calls == 1
    assert bridge_2.shutdown_calls == 1


def test_single_linux_bridge_via_env(monkeypatch):
    monkeypatch.setattr(config, "MT5_SERVER_UTC_OFFSET_HOURS", None)
    monkeypatch.setenv("MT5_BRIDGE_HOST", "mt5-wine")
    monkeypatch.delenv("MT5_BRIDGE_PORT", raising=False)

    if hasattr(mt5_broker, "mt5"):
        monkeypatch.setattr(mt5_broker, "mt5", None)

    bridge = FakeBridgeMT5(
        symbols=["EURUSD"],
        utc_offset_hours=2,
        login=3003,
        server="SingleBridgeDemo",
    )
    calls: List[Tuple[Optional[str], Optional[int]]] = []

    def fake_get_mt5_module(bridge_host: Optional[str] = None, bridge_port: Optional[int] = None):
        calls.append((bridge_host, bridge_port))
        return bridge

    monkeypatch.setattr(mt5_broker, "get_mt5_module", fake_get_mt5_module)
    monkeypatch.setattr(mt5_bridge, "get_mt5_module", fake_get_mt5_module)

    broker = MT5Broker(db=TradeDatabase(":memory:"), bridge_host=None)

    assert calls == [(None, None)]
    assert broker._mt5 is bridge
    assert bridge.init_calls == [{}]
    assert broker.resolve_symbol("EURUSD=X") == "EURUSD"
    assert broker._server_utc_offset_hours == 2.0

    broker.disconnect()
    assert bridge.shutdown_calls == 1


def test_native_windows_mode_passes_terminal_path(monkeypatch):
    monkeypatch.setattr(config, "MT5_SERVER_UTC_OFFSET_HOURS", None)
    monkeypatch.delenv("MT5_BRIDGE_HOST", raising=False)
    monkeypatch.delenv("MT5_BRIDGE_PORT", raising=False)

    if hasattr(mt5_broker, "mt5"):
        monkeypatch.setattr(mt5_broker, "mt5", None)

    native = FakeBridgeMT5(
        symbols=["EURUSD"],
        utc_offset_hours=2,
        login=4004,
        server="NativeWinDemo",
    )
    calls: List[Tuple[Optional[str], Optional[int]]] = []

    def fake_get_mt5_module(bridge_host: Optional[str] = None, bridge_port: Optional[int] = None):
        calls.append((bridge_host, bridge_port))
        return native

    monkeypatch.setattr(mt5_broker, "get_mt5_module", fake_get_mt5_module)
    monkeypatch.setattr(mt5_bridge, "get_mt5_module", fake_get_mt5_module)

    terminal_path = r"C:\MT5\terminal64.exe"
    broker = MT5Broker(
        db=TradeDatabase(":memory:"),
        bridge_host=None,
        terminal_path=terminal_path,
    )

    assert calls == [(None, None)]
    assert broker._mt5 is native
    assert native.init_calls == [{"path": terminal_path}]
    assert broker.resolve_symbol("EURUSD=X") == "EURUSD"
    assert broker._server_utc_offset_hours == 2.0

    broker.disconnect()
    assert native.shutdown_calls == 1
