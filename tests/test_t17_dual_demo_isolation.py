"""
T17 (P2-2): Изоляция IPC-блокировок и исполнителей сопровождения двух счетов Dual-Demo.
- get_mt5_lock(bridge_host, bridge_port): отдельный RLock на каждый (host, port),
  единый RLock для нативного Windows MT5 (без bridge_host).
- MT5Broker использует собственный self._ipc_lock вместо глобального config.MT5_IPC_LOCK.
- RPyC-клиент получает явный таймаут из MT5_BRIDGE_TIMEOUT_SEC.
- В scheduler.py тики Dual-Demo идут параллельно с защитой от наложения (per-account lock).
- В telegram_bot.py /close_all закрывает счета параллельно с изолированным таймаутом/ошибками.
"""

import sys
import threading
import time
import types
from types import SimpleNamespace

import config
import mt5_bridge
from mt5_broker import MT5Broker
from scheduler import AccountProfile, AutonomousRunner
from storage import TradeDatabase
from telegram_bot import TelegramController


class _FakeMT5:
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_CONTEST = 1
    ACCOUNT_TRADE_MODE_REAL = 2

    def __init__(self, login: int, server: str = "Demo-Server"):
        self._login = login
        self._server = server
        self._conn = SimpleNamespace(_config={"sync_request_timeout": 300})

    def initialize(self, *args, **kwargs):
        return True

    def login(self, *args, **kwargs):
        return True

    def shutdown(self):
        return True

    def last_error(self):
        return (0, "OK")

    def terminal_info(self):
        return SimpleNamespace(connected=True, trade_allowed=True)

    def account_info(self):
        return SimpleNamespace(
            login=self._login,
            server=self._server,
            trade_mode=self.ACCOUNT_TRADE_MODE_DEMO,
            balance=10000.0,
            equity=10000.0,
            margin_free=10000.0,
            currency="USD",
            leverage=100,
            company="DemoBroker",
        )

    def symbols_get(self):
        return []

    def positions_get(self, *args, **kwargs):
        return ()

    def orders_get(self, *args, **kwargs):
        return ()


def test_per_endpoint_locks_and_independent_ticks(tmp_path, monkeypatch):
    # 1. Проверяем реестр замков и self._ipc_lock у MT5Broker
    monkeypatch.delenv("MT5_BRIDGE_HOST", raising=False)
    monkeypatch.delenv("MT5_BRIDGE_PORT", raising=False)
    monkeypatch.setenv("MT5_BRIDGE_TIMEOUT_SEC", "17")
    monkeypatch.setenv("TRADER_HEARTBEAT_PATH", str(tmp_path / "t17.heartbeat"))

    # Подменяем mt5linux и MetaTrader5 на фейковые модули
    created_clients = {}

    class _FakeRemoteMT5(_FakeMT5):
        def __init__(self, host="localhost", port=18812):
            super().__init__(login=1001 if "1pct" in host else 1002, server=f"{host}-Srv")
            self.host = host
            self.port = port
            created_clients[(host, int(port))] = self

    fake_mt5linux = types.ModuleType("mt5linux")
    fake_mt5linux.MetaTrader5 = _FakeRemoteMT5
    monkeypatch.setitem(sys.modules, "mt5linux", fake_mt5linux)

    native_mt5 = _FakeMT5(login=9001, server="Native-Demo")
    monkeypatch.setitem(sys.modules, "MetaTrader5", native_mt5)
    mt5_bridge.reset_mt5_bridge()

    lock_a = mt5_bridge.get_mt5_lock("mt5-wine-1pct", 18812)
    lock_a_same = mt5_bridge.get_mt5_lock("mt5-wine-1pct", 18812)
    lock_b = mt5_bridge.get_mt5_lock("mt5-wine-2pct", 18812)
    lock_native_1 = mt5_bridge.get_mt5_lock(None, None)
    lock_native_2 = mt5_bridge.get_mt5_lock("", None)

    assert lock_a is lock_a_same
    assert lock_a is not lock_b
    assert lock_native_1 is lock_native_2
    assert lock_native_1 is config.MT5_IPC_LOCK
    assert lock_a is not config.MT5_IPC_LOCK

    db1 = TradeDatabase(str(tmp_path / "b1.db"))
    db2 = TradeDatabase(str(tmp_path / "b2.db"))
    db_n1 = TradeDatabase(str(tmp_path / "n1.db"))
    db_n2 = TradeDatabase(str(tmp_path / "n2.db"))
    try:
        b1 = MT5Broker(db=db1, bridge_host="mt5-wine-1pct", bridge_port=18812, dual_demo=True)
        b2 = MT5Broker(db=db2, bridge_host="mt5-wine-2pct", bridge_port=18812, dual_demo=True)
        bn1 = MT5Broker(db=db_n1, bridge_host=None, bridge_port=None, dual_demo=False)
        bn2 = MT5Broker(db=db_n2, bridge_host=None, bridge_port=None, dual_demo=False)

        assert b1._ipc_lock is lock_a
        assert b2._ipc_lock is lock_b
        assert b1._ipc_lock is not b2._ipc_lock
        assert bn1._ipc_lock is bn2._ipc_lock
        assert bn1._ipc_lock is config.MT5_IPC_LOCK

        # Проверяем, что таймаут RPyC применён к клиентам моста
        assert created_clients[("mt5-wine-1pct", 18812)]._conn._config["sync_request_timeout"] == 17.0
        assert created_clients[("mt5-wine-2pct", 18812)]._conn._config["sync_request_timeout"] == 17.0
    finally:
        db1.close()
        db2.close()
        db_n1.close()
        db_n2.close()
        mt5_bridge.reset_mt5_bridge()

    # 2. Проверяем независимые параллельные тики + non-overlapping защиту в AutonomousRunner
    acc1_started = threading.Event()
    release_acc1 = threading.Event()
    acc1_calls = 0
    acc2_calls = 0
    calls_lock = threading.Lock()

    class _HangingTM:
        def tick(self):
            nonlocal acc1_calls
            with calls_lock:
                acc1_calls += 1
            acc1_started.set()
            release_acc1.wait(timeout=5.0)
            return [{"type": "TICK_ACC1"}]

        def emergency_close_all(self):
            release_acc1.wait(timeout=5.0)
            return {"closed_positions": 1, "cancelled_orders": 0, "errors": 0}

    class _FastTM:
        def tick(self):
            nonlocal acc2_calls
            with calls_lock:
                acc2_calls += 1
            return [{"type": "TICK_ACC2"}]

        def emergency_close_all(self):
            return {"closed_positions": 2, "cancelled_orders": 1, "errors": 0}

    tm1 = _HangingTM()
    tm2 = _FastTM()

    runner = AutonomousRunner(broker_type="paper", dual_demo=True, tick_interval_sec=10)
    runner.tick_wait_timeout_sec = 0.25
    runner._account_runtimes = [
        {
            "name": "demo_1pct",
            "label": "DEMO 1%",
            "risk_pct": 1.0,
            "profile": AccountProfile(name="demo_1pct", label="DEMO 1%"),
            "db": None,
            "broker": None,
            "risk_manager": None,
            "trade_manager": tm1,
        },
        {
            "name": "demo_2pct",
            "label": "DEMO 2%",
            "risk_pct": 2.0,
            "profile": AccountProfile(name="demo_2pct", label="DEMO 2%"),
            "db": None,
            "broker": None,
            "risk_manager": None,
            "trade_manager": tm2,
        },
    ]
    runner._telegram = SimpleNamespace(
        send_event_alert=lambda *a, **kw: True,
        send_error_alert=lambda *a, **kw: True,
        stop_polling=lambda: None,
    )

    try:
        t0 = time.monotonic()
        events_1 = runner.run_tick()
        elapsed_1 = time.monotonic() - t0

        assert acc1_started.is_set()
        assert elapsed_1 < 1.5, f"run_tick blocked too long on hanging acc1: {elapsed_1:.2f}s"
        assert any(e.get("type") == "TICK_ACC2" for e in events_1)
        assert acc2_calls == 1
        assert acc1_calls == 1

        # Повторный тик пока acc1 всё ещё висит: acc1 должен быть пропущен без наложения, acc2 выполнен снова
        t1 = time.monotonic()
        events_2 = runner.run_tick()
        elapsed_2 = time.monotonic() - t1

        assert elapsed_2 < 1.5
        assert any(e.get("type") == "TICK_ACC2" for e in events_2)
        assert acc2_calls == 2
        assert acc1_calls == 1, f"acc1 overlapped while still running: acc1_calls={acc1_calls}"

        # 3. Проверяем параллельный /close_all в TelegramController при зависшем первом счёте
        tg = TelegramController(
            bot_token="",
            chat_id="",
            accounts=[
                {"name": "demo_1pct", "label": "DEMO 1%", "trade_manager": tm1},
                {"name": "demo_2pct", "label": "DEMO 2%", "trade_manager": tm2},
            ],
        )
        tg.close_all_timeout_sec = 0.25

        tc0 = time.monotonic()
        reply = tg._cmd_close_all("")
        close_elapsed = time.monotonic() - tc0

        assert close_elapsed < 1.5, f"/close_all blocked too long on hanging acc1: {close_elapsed:.2f}s"
        assert "DEMO 2%" in reply
        assert "Закрыто позиций: <b>2</b>" in reply
        assert "DEMO 1%" in reply
        assert "Таймаут" in reply or "таймаут" in reply.lower()
    finally:
        release_acc1.set()
        runner.close()
