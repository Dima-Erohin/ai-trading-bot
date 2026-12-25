"""
T19 (P3-1): Реальный Heartbeat каждого счёта и проверка соединения MT5 (healthchecks).
1. После run_tick() атомарно создаётся валидный JSON heartbeat с таймстемпами и статусами обоих счетов (mt5_connected).
2. check_trader_heartbeat():
   - True для свежего heartbeat со здоровым счётом;
   - False для протухшего (> 180с) или отсутствующего файла;
   - False когда все счета mt5_connected=False;
   - True (degraded-живой), если хотя бы один счёт в Dual-Demo подключён и тикает.
3. Dockerfile.trader использует check_trader_heartbeat, а mt5-wine healthcheck проверяет
   живой RPyC-ответ (terminal_info().connected и account_info().login > 0) с коротким таймаутом 5с.
"""

from datetime import datetime, timedelta, timezone
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import scheduler
from scheduler import AccountProfile, AutonomousRunner


def _load_mt5_healthcheck_module():
    hc_path = Path("docker/mt5-wine/healthcheck.py")
    assert hc_path.exists(), f"Missing {hc_path}"
    spec = importlib.util.spec_from_file_location("mt5_wine_healthcheck", str(hc_path))
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_heartbeat_written_per_account_and_detects_stale_or_disconnected(tmp_path, monkeypatch):
    hb_path = tmp_path / "reports" / ".heartbeat"
    monkeypatch.setenv("TRADER_HEARTBEAT_PATH", str(hb_path))

    class _FakeBroker:
        def __init__(self, connected: bool):
            self._connected = connected

    class _FakeTM:
        def __init__(self, should_fail: bool = False):
            self._should_fail = should_fail

        def tick(self):
            if self._should_fail:
                raise RuntimeError("MT5 disconnected")
            return []

    runner = AutonomousRunner(broker_type="mt5", dual_demo=True, tick_interval_sec=10)
    runner._account_runtimes = [
        {
            "name": "demo_1pct",
            "label": "DEMO 1%",
            "risk_pct": 1.0,
            "profile": AccountProfile(name="demo_1pct", label="DEMO 1%"),
            "db": None,
            "broker": _FakeBroker(connected=True),
            "risk_manager": None,
            "trade_manager": _FakeTM(should_fail=False),
            "status": "available",
            "available": True,
            "last_error": None,
        },
        {
            "name": "demo_2pct",
            "label": "DEMO 2%",
            "risk_pct": 2.0,
            "profile": AccountProfile(name="demo_2pct", label="DEMO 2%"),
            "db": None,
            "broker": _FakeBroker(connected=True),
            "risk_manager": None,
            "trade_manager": _FakeTM(should_fail=False),
            "status": "available",
            "available": True,
            "last_error": None,
        },
    ]
    runner._telegram = SimpleNamespace(
        send_event_alert=lambda *a, **kw: True,
        send_error_alert=lambda *a, **kw: True,
        stop_polling=lambda: None,
    )

    try:
        # До первого тика файла нет -> unhealthy
        assert scheduler.check_trader_heartbeat(str(hb_path), max_age_sec=180) is False

        # 1. После run_tick() пишется валидный JSON heartbeat с обоими счетами
        runner.run_tick()
        assert hb_path.exists()
        payload = json.loads(hb_path.read_text(encoding="utf-8"))
        assert "updated_at_utc" in payload
        assert isinstance(payload.get("pid"), int) and payload["pid"] > 0
        accounts = payload.get("accounts", {})
        assert set(accounts.keys()) == {"demo_1pct", "demo_2pct"}
        for name in ("demo_1pct", "demo_2pct"):
            entry = accounts[name]
            assert entry["mt5_connected"] is True
            assert entry["status"] == "ok"
            assert entry["last_tick_utc"] is not None
            assert entry["last_error"] is None

        # 2a. Свежий heartbeat со здоровыми счетами -> True
        assert scheduler.check_trader_heartbeat(str(hb_path), max_age_sec=180) is True

        # 2b. Протухший heartbeat (> 180s) -> False
        stale_ts = (datetime.now(timezone.utc) - timedelta(seconds=240)).isoformat()
        stale_payload = dict(payload)
        stale_payload["updated_at_utc"] = stale_ts
        hb_path.write_text(json.dumps(stale_payload), encoding="utf-8")
        assert scheduler.check_trader_heartbeat(str(hb_path), max_age_sec=180) is False

        # 2c. Все счета mt5_connected=False -> False
        fresh_ts = datetime.now(timezone.utc).isoformat()
        all_down_payload = {
            "updated_at_utc": fresh_ts,
            "pid": payload["pid"],
            "accounts": {
                "demo_1pct": {
                    "last_tick_utc": fresh_ts,
                    "status": "degraded",
                    "mt5_connected": False,
                    "last_error": "RPyC down",
                },
                "demo_2pct": {
                    "last_tick_utc": fresh_ts,
                    "status": "error",
                    "mt5_connected": False,
                    "last_error": "RPyC down",
                },
            },
        }
        hb_path.write_text(json.dumps(all_down_payload), encoding="utf-8")
        assert scheduler.check_trader_heartbeat(str(hb_path), max_age_sec=180) is False

        # 2d. Degraded-живой Dual-Demo (один счёт отключён, второй подключён и тикает) -> True
        runner._account_runtimes[0]["broker"]._connected = False
        runner._account_runtimes[0]["trade_manager"] = _FakeTM(should_fail=True)
        runner.run_tick()

        degraded_payload = json.loads(hb_path.read_text(encoding="utf-8"))
        assert degraded_payload["accounts"]["demo_1pct"]["mt5_connected"] is False
        assert degraded_payload["accounts"]["demo_1pct"]["status"] in ("degraded", "error")
        assert degraded_payload["accounts"]["demo_2pct"]["mt5_connected"] is True
        assert degraded_payload["accounts"]["demo_2pct"]["status"] == "ok"
        assert scheduler.check_trader_heartbeat(str(hb_path), max_age_sec=180) is True
    finally:
        runner.close()

    # 3. Проверяем Dockerfile.trader, docker-compose.linux-mt5-dual.yml и mt5-wine healthcheck
    dockerfile_trader = Path("Dockerfile.trader").read_text(encoding="utf-8")
    assert "check_trader_heartbeat" in dockerfile_trader
    assert "os.path.isdir('/app/reports')" not in dockerfile_trader

    compose_text = Path("docker-compose.linux-mt5-dual.yml").read_text(encoding="utf-8")
    assert "healthcheck.py" in compose_text
    assert "nc -z 127.0.0.1 18812" not in compose_text

    hc_mod = _load_mt5_healthcheck_module()

    class _FakeConn:
        def __init__(self, connected: bool, login: int):
            self.closed = False
            self.modules = SimpleNamespace(
                MetaTrader5=SimpleNamespace(
                    terminal_info=lambda: SimpleNamespace(connected=connected),
                    account_info=lambda: SimpleNamespace(login=login),
                )
            )

        def close(self):
            self.closed = True

    # Здоровый RPyC-терминал (connected=True, login>0) -> True
    conn_ok = _FakeConn(connected=True, login=123456)
    assert hc_mod.check_mt5_rpyc_health(
        host="127.0.0.1",
        port=18812,
        timeout_sec=5.0,
        _connector=lambda h, p, t: conn_ok,
    ) is True
    assert conn_ok.closed is True

    # Разлогиненный терминал (login=0) -> False
    conn_no_login = _FakeConn(connected=True, login=0)
    assert hc_mod.check_mt5_rpyc_health(
        host="127.0.0.1",
        port=18812,
        timeout_sec=5.0,
        _connector=lambda h, p, t: conn_no_login,
    ) is False
    assert conn_no_login.closed is True

    # Потеряна связь с брокером (connected=False) -> False
    conn_disc = _FakeConn(connected=False, login=123456)
    assert hc_mod.check_mt5_rpyc_health(
        host="127.0.0.1",
        port=18812,
        timeout_sec=5.0,
        _connector=lambda h, p, t: conn_disc,
    ) is False
    assert conn_disc.closed is True

    # Таймаут / сетевая ошибка -> False
    def _boom(h, p, t):
        raise TimeoutError("timed out")

    assert hc_mod.check_mt5_rpyc_health(
        host="127.0.0.1",
        port=18812,
        timeout_sec=5.0,
        _connector=_boom,
    ) is False


def test_ensure_connected_bridge_drop_marks_disconnected_and_degrades_heartbeat(tmp_path, monkeypatch):
    """
    Регрессия Smoke 4 (T19): при обрыве Wine-моста terminal_info() кидает EOFError,
    а последующий get_mt5_module() кидает socket.gaierror ([Errno -5]).
    MT5Broker._ensure_connected() обязан сбросить _connected=False и _mt5=None ДО get_mt5_module(),
    иначе TradeManager.tick() проглатывает warning, а .heartbeat ложно держит mt5_connected=True.
    """
    import pytest
    import mt5_broker
    from mt5_broker import MT5Broker
    from storage import TradeDatabase

    hb_path = tmp_path / "reports" / ".heartbeat"
    monkeypatch.setenv("TRADER_HEARTBEAT_PATH", str(hb_path))

    class _DeadProxy:
        def terminal_info(self):
            raise EOFError("stream has been closed")

        def account_info(self):
            raise EOFError("stream has been closed")

    def _make_connected_broker(db_name: str, host: str) -> MT5Broker:
        db = TradeDatabase(str(tmp_path / db_name))
        broker = object.__new__(MT5Broker)
        broker.db = db
        broker.bridge_host = host
        broker.bridge_port = 18812
        broker.allow_live = False
        broker.dual_demo = True
        broker.login = None
        broker.password = None
        broker.server = None
        broker._bound_account = None
        broker._ipc_lock = mt5_broker.get_mt5_lock(host, 18812)
        broker._mt5 = _DeadProxy()
        broker._connected = True
        return broker

    b1 = _make_connected_broker("demo1.db", "mt5-wine-1pct")
    b2 = _make_connected_broker("demo2.db", "mt5-wine-2pct")

    monkeypatch.setattr(mt5_broker, "reset_mt5_bridge", lambda **kw: None)

    def _fail_get_mt5_module(bridge_host=None, bridge_port=None):
        raise OSError("[Errno -5] No address associated with hostname")

    monkeypatch.setattr(mt5_broker, "get_mt5_module", _fail_get_mt5_module)

    # 1. Прямой вызов _ensure_connected() на упавшем мосту обязан сбросить _connected и _mt5
    with pytest.raises(OSError):
        b1._ensure_connected()
    assert b1._connected is False
    assert b1._mt5 is None

    # 2. В Dual-Demo TradeManager.tick() перехватывает сетевой warning, но heartbeat видит degraded/False
    class _GracefulTM:
        def __init__(self, broker: MT5Broker, fail_bridge: bool):
            self._broker = broker
            self._fail_bridge = fail_bridge

        def tick(self):
            if self._fail_bridge:
                try:
                    self._broker._ensure_connected()
                except Exception:
                    pass
            return []

    b1._connected = True
    b1._mt5 = _DeadProxy()
    b2._connected = True

    runner = AutonomousRunner(broker_type="mt5", dual_demo=True, tick_interval_sec=10)
    runner._account_runtimes = [
        {
            "name": "demo_1pct",
            "label": "DEMO 1%",
            "risk_pct": 1.0,
            "profile": AccountProfile(name="demo_1pct", label="DEMO 1%"),
            "db": b1.db,
            "broker": b1,
            "risk_manager": None,
            "trade_manager": _GracefulTM(b1, fail_bridge=True),
            "status": "available",
            "available": True,
            "last_error": None,
        },
        {
            "name": "demo_2pct",
            "label": "DEMO 2%",
            "risk_pct": 2.0,
            "profile": AccountProfile(name="demo_2pct", label="DEMO 2%"),
            "db": b2.db,
            "broker": b2,
            "risk_manager": None,
            "trade_manager": _GracefulTM(b2, fail_bridge=False),
            "status": "available",
            "available": True,
            "last_error": None,
        },
    ]
    runner._telegram = SimpleNamespace(
        send_event_alert=lambda *a, **kw: True,
        send_error_alert=lambda *a, **kw: True,
        stop_polling=lambda: None,
    )

    try:
        # Упал только 1-й мост -> demo_1pct=degraded/False, demo_2pct=ok/True, heartbeat=True
        runner.run_tick()
        hb1 = json.loads(hb_path.read_text(encoding="utf-8"))
        assert hb1["accounts"]["demo_1pct"]["mt5_connected"] is False
        assert hb1["accounts"]["demo_1pct"]["status"] == "degraded"
        assert hb1["accounts"]["demo_2pct"]["mt5_connected"] is True
        assert hb1["accounts"]["demo_2pct"]["status"] == "ok"
        assert scheduler.check_trader_heartbeat(str(hb_path), max_age_sec=180) is True

        # Упали оба моста -> оба degraded/False, check_trader_heartbeat()=False
        runner._account_runtimes[1]["trade_manager"] = _GracefulTM(b2, fail_bridge=True)
        runner.run_tick()
        hb2 = json.loads(hb_path.read_text(encoding="utf-8"))
        assert hb2["accounts"]["demo_1pct"]["mt5_connected"] is False
        assert hb2["accounts"]["demo_1pct"]["status"] == "degraded"
        assert hb2["accounts"]["demo_2pct"]["mt5_connected"] is False
        assert hb2["accounts"]["demo_2pct"]["status"] == "degraded"
        assert scheduler.check_trader_heartbeat(str(hb_path), max_age_sec=180) is False
    finally:
        runner.close()
