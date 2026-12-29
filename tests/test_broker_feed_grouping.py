"""
Комплексные тесты группировки AI-сканов по брокерскому фиду (`GROUP_SCANS_BY_BROKER`)
и защиты от импульсного дрейфа цены входа (`MAX_ENTRY_DRIFT_SL_RATIO`).

Покрытые сценарии:
1. MT5Broker.get_feed_group_key(): кэширование acc.company, нормализация server/mode/tz,
   fallback без подключения и строго 0 RPyC-вызовов.
2. Одинаковый брокер (2 профиля на одном server/mode/tz): ровно 1 сбор OHLCV и 1 вызов Modal,
   сигналы уходят в оба профиля.
3. Разные брокеры (Pepperstone-Demo vs FxPro-MT5 Demo): параллельный сбор OHLCV с обоих мостов,
   2 последовательных вызова Modal без перекрытия, каждый профиль получает только свои сигналы
   и свои метрики в scan_runs; .live_state.json сохраняет обратную совместимость + feed_group.
4. Изоляция failover: при падении Pepperstone-Demo его профиль НЕ получает свечи FxPro-MT5 Demo;
   failover работает только между профилями внутри одной feed-группы.
5. Частичный сбой и ретрай без дублей: Group 1 успешна, Group 2 падает на Modal -> last_scan_slot
   записан только в БД Group 1; повторный run_scan() для того же слота пропускает Group 1 (0 вызовов)
   и допрогоняет только Group 2.
6. GROUP_SCANS_BY_BROKER=0: все профили объединяются в одну группу 'shared' (1 общий прогон).
7. Entry price drift guard (MAX_ENTRY_DRIFT_SL_RATIO): пропуск при малом/граничном дрейфе,
   отказ entry_price_drift_exceeded с WARNING при превышении 0.35*SL (LONG и SHORT),
   отключение при 0 и обратная совместимость при signal_entry_price=None.
"""

from __future__ import annotations

import gzip
import json
import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

import pandas as pd
import pytest

import config
import mt5_broker
from scheduler import AccountProfile, AutonomousRunner
from storage import TradeDatabase


def _make_sample_df(rows: int = 24, base_price: float = 1.1000) -> pd.DataFrame:
    now = datetime(2026, 12, 29, 6, 0, tzinfo=timezone.utc).replace(tzinfo=None)
    times = [now - timedelta(hours=rows - i) for i in range(rows)]
    return pd.DataFrame(
        {
            "timestamps": times,
            "open": [base_price + i * 0.0001 for i in range(rows)],
            "high": [base_price + i * 0.0001 + 0.0005 for i in range(rows)],
            "low": [base_price + i * 0.0001 - 0.0005 for i in range(rows)],
            "close": [base_price + i * 0.0001 + 0.0002 for i in range(rows)],
        }
    )


class _StubBroker:
    """Лёгкий брокер-стаб с реальной логикой get_feed_group_key (без RPyC)."""

    def __init__(
        self,
        server: str,
        trade_mode: int = 0,
        utc_offset: Optional[float] = 2.0,
        connected: bool = True,
    ) -> None:
        self.server = server
        self._connected = connected
        self._bound_account = (100001, server, trade_mode)
        self._server_utc_offset_hours = utc_offset
        self._account_company = f"{server} Ltd"
        self.rpyc_calls = 0

    def get_feed_group_key(self, default_server: str = "") -> str:
        norm_srv = (self._bound_account[1] or self.server or default_server).strip().lower()
        mode = int(self._bound_account[2])
        tz = str(int(self._server_utc_offset_hours)) if self._server_utc_offset_hours is not None else (
            default_server.strip().lower() or "unknown"
        )
        return f"{norm_srv}|mode={mode}|tz={tz}"

    def get_cached_account_info(self) -> Dict[str, Any]:
        return {
            "balance": 10000.0,
            "equity": 10000.0,
            "floating_pnl": 0.0,
            "margin_free": 10000.0,
            "server": self.server,
        }

    def get_cached_live_positions(self) -> Dict[int, Dict[str, Any]]:
        return {}


class _StubTradeManager:
    def __init__(self, name: str, open_on_signal: bool = True) -> None:
        self.name = name
        self.open_on_signal = open_on_signal
        self.received_batches: List[List[Dict[str, Any]]] = []
        self._lock = threading.Lock()

    def process_ai_signals(self, signals: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        with self._lock:
            self.received_batches.append(list(signals))
        events: List[Dict[str, Any]] = []
        if self.open_on_signal:
            for sig in signals:
                if str(sig.get("action", "")).upper() in ("LONG", "SHORT"):
                    events.append(
                        {
                            "type": "ORDER_FILLED",
                            "ticker": sig.get("ticker", "EURUSD=X"),
                            "symbol": sig.get("symbol", "EUR/USD"),
                            "data": {"broker_tag": sig.get("broker_tag"), "profile": self.name},
                        }
                    )
        return events


def _make_runtime(
    tmp_path,
    *,
    name: str,
    label: str,
    server: str,
    dp: Any,
    trade_mode: int = 0,
    utc_offset: Optional[float] = 2.0,
    feed_group: Optional[str] = None,
    open_on_signal: bool = True,
) -> Dict[str, Any]:
    db = TradeDatabase(tmp_path / f"{name}.db", initial_balance=10000.0, account_profile=name)
    broker = _StubBroker(server=server, trade_mode=trade_mode, utc_offset=utc_offset)
    tm = _StubTradeManager(name=name, open_on_signal=open_on_signal)
    prof = AccountProfile(
        name=name,
        label=label,
        db_path=str(tmp_path / f"{name}.db"),
        server=server,
        feed_group=feed_group,
    )
    return {
        "name": name,
        "label": label,
        "risk_pct": 1.0,
        "profile": prof,
        "db": db,
        "broker": broker,
        "risk_manager": None,
        "trade_manager": tm,
        "status": "available",
        "available": True,
        "last_error": None,
        "last_tick_utc": None,
        "data_provider": dp,
    }


def _make_runner(tmp_path, monkeypatch, runtimes: List[Dict[str, Any]]) -> AutonomousRunner:
    monkeypatch.setenv("TRADER_HEARTBEAT_PATH", str(tmp_path / ".heartbeat"))
    monkeypatch.setenv("TRADER_LIVE_STATE_PATH", str(tmp_path / ".live_state.json"))
    runner = AutonomousRunner(
        broker_type="mt5",
        dual_demo=(len(runtimes) > 1),
        modal_endpoint_url="https://modal.example.test/scan",
        num_pairs=2,
    )
    runner._account_runtimes = list(runtimes)
    runner._refresh_primary_refs()
    runner._telegram = SimpleNamespace(
        send_event_alert=lambda *a, **kw: True,
        send_error_alert=lambda *a, **kw: True,
        send_tech_message=lambda *a, **kw: True,
        send_message=lambda *a, **kw: True,
        stop_polling=lambda: None,
    )
    return runner


# ==============================================================================
# 1. MT5Broker.get_feed_group_key() — cached company, deterministic key, 0 RPyC
# ==============================================================================

def test_mt5_broker_feed_group_key_is_readonly_and_caches_company(monkeypatch: pytest.MonkeyPatch) -> None:
    now_ts = int(time.time())
    rpyc_blocked = {"block": False}

    class _FakeMT5:
        ACCOUNT_TRADE_MODE_DEMO = 0
        ACCOUNT_TRADE_MODE_CONTEST = 1
        ACCOUNT_TRADE_MODE_REAL = 2

        def initialize(self, **kwargs: Any) -> bool:
            return True

        def shutdown(self) -> None:
            pass

        def last_error(self) -> tuple:
            return (0, "OK")

        def terminal_info(self) -> SimpleNamespace:
            if rpyc_blocked["block"]:
                raise AssertionError("get_feed_group_key must NOT call terminal_info over RPyC")
            return SimpleNamespace(connected=True, trade_allowed=True)

        def account_info(self) -> SimpleNamespace:
            if rpyc_blocked["block"]:
                raise AssertionError("get_feed_group_key must NOT call account_info over RPyC")
            return SimpleNamespace(
                login=50101,
                server="  Pepperstone-Demo  ",
                company="Pepperstone Group Limited",
                currency="USD",
                balance=10000.0,
                equity=10000.0,
                margin_free=10000.0,
                leverage=100,
                trade_mode=self.ACCOUNT_TRADE_MODE_DEMO,
            )

        def symbols_get(self) -> list:
            return [SimpleNamespace(name="EURUSD", visible=True, trade_mode=4)]

        def symbol_select(self, sym: str, enable: bool = True) -> bool:
            return sym == "EURUSD"

        def symbol_info(self, sym: str) -> Optional[SimpleNamespace]:
            if sym != "EURUSD":
                return None
            return SimpleNamespace(name="EURUSD", visible=True, trade_mode=4)

        def symbol_info_tick(self, sym: str) -> SimpleNamespace:
            if rpyc_blocked["block"]:
                raise AssertionError("get_feed_group_key must NOT call symbol_info_tick over RPyC")
            # +2h server offset
            return SimpleNamespace(bid=1.1000, ask=1.1001, time=now_ts + 7200)

        def positions_get(self, **kwargs: Any) -> tuple:
            return ()

        def orders_get(self, **kwargs: Any) -> tuple:
            return ()

        def history_deals_get(self, *args: Any, **kwargs: Any) -> tuple:
            return ()

    fake = _FakeMT5()
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake)
    monkeypatch.setattr(mt5_broker, "is_mt5_bridge_mode", lambda **kwargs: False)

    db = TradeDatabase(":memory:", initial_balance=10000.0)
    broker = mt5_broker.MT5Broker(db=db, allow_live=False)
    try:
        assert broker._account_company == "Pepperstone Group Limited"
        # Lock out all RPyC methods and verify get_feed_group_key does zero RPyC calls
        rpyc_blocked["block"] = True
        assert broker.get_feed_group_key(default_server="Fallback-Demo") == "pepperstone-demo|mode=0|tz=2"

        # Unconnected/uninitialized offset falls back deterministically to default_server
        broker._bound_account = None
        broker._cached_account_info = None
        broker.server = None
        broker._server_utc_offset_hours = None
        assert broker.get_feed_group_key(default_server="FxPro-MT5 Demo") == "fxpro-mt5 demo|mode=0|tz=fxpro-mt5 demo"

        # Explicit profile.feed_group takes precedence over broker.get_feed_group_key()
        runner = AutonomousRunner(broker_type="mt5", dual_demo=False)
        try:
            rt_explicit = {
                "name": "demo_explicit",
                "profile": AccountProfile(name="demo_explicit", label="E", server="FxPro-MT5 Demo", feed_group="Custom-Feed-A"),
                "broker": broker,
            }
            assert runner._resolve_runtime_feed_group(rt_explicit) == "custom-feed-a"
        finally:
            runner.close()
    finally:
        db.close()


# ==============================================================================
# 2. Same broker (2 profiles on identical server/mode/tz) -> 1 OHLCV + 1 Modal
# ==============================================================================

def test_same_broker_profiles_share_single_ohlcv_and_single_modal_call(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "GROUP_SCANS_BY_BROKER", True)

    dp_calls = {"p1": [], "p2": []}

    class _CountingDP:
        source = "mt5"

        def __init__(self, key: str, base_price: float) -> None:
            self._key = key
            self._df = _make_sample_df(base_price=base_price)

        def fetch_ohlcv(self, symbols, timeframe, lookback, **kwargs):
            dp_calls[self._key].append(timeframe)
            return {s: self._df for s in symbols}

    rt1 = _make_runtime(
        tmp_path, name="demo_1pct", label="DEMO 1%", server="Pepperstone-Demo", dp=_CountingDP("p1", 1.1000)
    )
    rt2 = _make_runtime(
        tmp_path, name="demo_2pct", label="DEMO 2%", server="pepperstone-demo ", dp=_CountingDP("p2", 1.1000)
    )
    runner = _make_runner(tmp_path, monkeypatch, [rt1, rt2])

    modal_calls: List[Dict[str, Any]] = []

    class _FakeResp:
        ok = True
        status_code = 200
        text = "{}"

        def json(self) -> Dict[str, Any]:
            return {
                "signals": [{"ticker": "EURUSD=X", "symbol": "EUR/USD", "action": "LONG", "broker_tag": "pep"}],
                "scanned_pairs_count": 2,
                "actionable_signals_count": 1,
                "waiting_signals_count": 0,
                "gpu": "L4",
                "elapsed_seconds": 4.2,
            }

    def _fake_post(url, data=None, headers=None, timeout=None):
        payload = json.loads(gzip.decompress(data).decode("utf-8"))
        modal_calls.append(payload)
        return _FakeResp()

    monkeypatch.setattr(runner._http, "post", _fake_post)

    try:
        res = runner.run_scan(force_scan=True, slot_key="2026-12-29 06")
        assert res["partial_failure"] is False
        assert res["completed_groups"] == ["pepperstone-demo|mode=0|tz=2"]
        # Exactly ONE OHLCV pair (1h+15m on p1; 0 on p2) and ONE Modal POST!
        assert dp_calls["p1"] == ["1h", "15m"]
        assert dp_calls["p2"] == []
        assert len(modal_calls) == 1

        # Both profiles received identical signals
        assert len(rt1["trade_manager"].received_batches) == 1
        assert len(rt2["trade_manager"].received_batches) == 1
        assert rt1["trade_manager"].received_batches[0] == rt2["trade_manager"].received_batches[0]

        # Both DBs recorded scan_runs and last_scan_slot
        for rt in (rt1, rt2):
            assert rt["db"].get_state("last_scan_slot") == "2026-12-29 06"
            runs = rt["db"].get_scan_runs(limit=5)
            assert len(runs) == 1
            assert runs[0]["status"] == "ok"
            assert runs[0]["details"]["feed_group"] == "pepperstone-demo|mode=0|tz=2"
            assert runs[0]["orders_opened"] == 1
    finally:
        runner.close()


# ==============================================================================
# 3. Different brokers: parallel OHLCV prefetch + 2 sequential Modal calls
# ==============================================================================

def test_different_brokers_prefetch_ohlcv_in_parallel_and_call_modal_sequentially(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(config, "GROUP_SCANS_BY_BROKER", True)

    # Barrier(2) inside 1h fetch_ohlcv PROVES both broker bridges execute in parallel!
    ohlcv_barrier = threading.Barrier(2, timeout=3.0)
    dp_calls = {"pep": [], "fxpro": []}

    class _ParallelBrokerDP:
        source = "mt5"

        def __init__(self, tag: str, base_price: float, symbol_subset: List[str]) -> None:
            self._tag = tag
            self._base_price = base_price
            self._subset = symbol_subset

        def fetch_ohlcv(self, symbols, timeframe, lookback, **kwargs):
            dp_calls[self._tag].append(timeframe)
            if timeframe == "1h":
                ohlcv_barrier.wait()
            return {s: _make_sample_df(base_price=self._base_price) for s in self._subset}

    rt_pep = _make_runtime(
        tmp_path,
        name="demo_1pct",
        label="DEMO 1%",
        server="Pepperstone-Demo",
        dp=_ParallelBrokerDP("pep", base_price=1.1000, symbol_subset=["EURUSD=X", "GBPUSD=X"]),
    )
    rt_fxpro = _make_runtime(
        tmp_path,
        name="demo_2pct",
        label="DEMO 2%",
        server="FxPro-MT5 Demo",
        dp=_ParallelBrokerDP("fxpro", base_price=1.5000, symbol_subset=["EURUSD=X"]),
    )
    runner = _make_runner(tmp_path, monkeypatch, [rt_pep, rt_fxpro])

    modal_lock = threading.Lock()
    modal_state = {"in_flight": 0, "max_concurrent": 0, "calls": []}

    def _fake_post(url, data=None, headers=None, timeout=None):
        with modal_lock:
            modal_state["in_flight"] += 1
            modal_state["max_concurrent"] = max(modal_state["max_concurrent"], modal_state["in_flight"])
        try:
            # Small sleep to catch any accidental concurrent overlap
            time.sleep(0.05)
            payload = json.loads(gzip.decompress(data).decode("utf-8"))
            eur_open = payload["ohlcv_1h"]["EURUSD=X"]["o"][0]
            is_pep = eur_open < 1.3
            with modal_lock:
                modal_state["calls"].append("pep" if is_pep else "fxpro")
            if is_pep:
                resp_body = {
                    "signals": [{"ticker": "EURUSD=X", "symbol": "EUR/USD", "action": "LONG", "broker_tag": "pepperstone"}],
                    "scanned_pairs_count": 2,
                    "actionable_signals_count": 1,
                    "waiting_signals_count": 0,
                    "gpu": "L4",
                }
            else:
                resp_body = {
                    "signals": [{"ticker": "EURUSD=X", "symbol": "EUR/USD", "action": "HOLD", "broker_tag": "fxpro"}],
                    "scanned_pairs_count": 1,
                    "actionable_signals_count": 0,
                    "waiting_signals_count": 0,
                    "gpu": "L4",
                }
            return SimpleNamespace(ok=True, status_code=200, text="{}", json=lambda: resp_body)
        finally:
            with modal_lock:
                modal_state["in_flight"] -= 1

    monkeypatch.setattr(runner._http, "post", _fake_post)

    try:
        with caplog.at_level(logging.INFO, logger="AutonomousScheduler"):
            res = runner.run_scan(force_scan=True, slot_key="2026-12-29 06")

        assert res["partial_failure"] is False
        assert dp_calls["pep"] == ["1h", "15m"]
        assert dp_calls["fxpro"] == ["1h", "15m"]

        # Modal MUST be called twice sequentially (zero overlap)
        assert modal_state["calls"] == ["pep", "fxpro"]
        assert modal_state["max_concurrent"] == 1

        # Each profile received ONLY its own broker's signals
        assert len(rt_pep["trade_manager"].received_batches) == 1
        assert rt_pep["trade_manager"].received_batches[0][0]["broker_tag"] == "pepperstone"
        assert len(rt_fxpro["trade_manager"].received_batches) == 1
        assert rt_fxpro["trade_manager"].received_batches[0][0]["broker_tag"] == "fxpro"

        # Each DB has its own isolated scan_runs metrics & feed_group
        pep_runs = rt_pep["db"].get_scan_runs(limit=5)
        fx_runs = rt_fxpro["db"].get_scan_runs(limit=5)
        assert len(pep_runs) == 1 and len(fx_runs) == 1
        assert pep_runs[0]["symbols_loaded"] == 2
        assert pep_runs[0]["candidates_passed"] == 1
        assert pep_runs[0]["orders_opened"] == 1
        assert pep_runs[0]["details"]["feed_group"] == "pepperstone-demo|mode=0|tz=2"
        assert pep_runs[0]["details"]["data_source"] == "DEMO 1%"

        assert fx_runs[0]["symbols_loaded"] == 1
        assert fx_runs[0]["candidates_passed"] == 0
        assert fx_runs[0]["orders_opened"] == 0
        assert fx_runs[0]["details"]["feed_group"] == "fxpro-mt5 demo|mode=0|tz=2"
        assert fx_runs[0]["details"]["data_source"] == "DEMO 2%"

        # Structured log summaries contain both groups
        log_text = "\n".join(r.message for r in caplog.records)
        assert "[Scan][group=pepperstone-demo|mode=0|tz=2]" in log_text
        assert "[Scan][group=fxpro-mt5 demo|mode=0|tz=2]" in log_text

        # .live_state.json retains full backward compatibility + feed_group per account
        ls_data = json.loads((tmp_path / ".live_state.json").read_text(encoding="utf-8"))
        assert ls_data["last_scan"]["status"] == "ok"
        assert ls_data["accounts"]["demo_1pct"]["feed_group"] == "pepperstone-demo|mode=0|tz=2"
        assert ls_data["accounts"]["demo_2pct"]["feed_group"] == "fxpro-mt5 demo|mode=0|tz=2"
    finally:
        runner.close()


# ==============================================================================
# 4. Isolated failover: NO cross-broker fallback; YES same-group fallback
# ==============================================================================

def test_failover_is_strictly_isolated_within_feed_group(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "GROUP_SCANS_BY_BROKER", True)

    # --- Case A: Pepperstone fails -> MUST NOT borrow candles from FxPro ---
    fxpro_calls = {"count": 0}

    class _FailingDP:
        source = "mt5"

        def fetch_ohlcv(self, symbols, timeframe, lookback, **kwargs):
            raise RuntimeError("Pepperstone RPyC down")

    class _FxProDP:
        source = "mt5"

        def fetch_ohlcv(self, symbols, timeframe, lookback, **kwargs):
            fxpro_calls["count"] += 1
            return {s: _make_sample_df(base_price=1.5000) for s in symbols}

    rt_pep = _make_runtime(tmp_path, name="demo_1pct", label="DEMO 1%", server="Pepperstone-Demo", dp=_FailingDP())
    rt_fx = _make_runtime(tmp_path, name="demo_2pct", label="DEMO 2%", server="FxPro-MT5 Demo", dp=_FxProDP())
    runner_a = _make_runner(tmp_path, monkeypatch, [rt_pep, rt_fx])

    modal_calls_a = {"count": 0}

    def _fake_post_a(url, data=None, headers=None, timeout=None):
        modal_calls_a["count"] += 1
        return SimpleNamespace(
            ok=True,
            status_code=200,
            text="{}",
            json=lambda: {
                "signals": [{"ticker": "EURUSD=X", "symbol": "EUR/USD", "action": "SHORT", "broker_tag": "fxpro"}],
                "scanned_pairs_count": 2,
                "actionable_signals_count": 1,
                "waiting_signals_count": 0,
                "gpu": "L4",
            },
        )

    monkeypatch.setattr(runner_a._http, "post", _fake_post_a)

    try:
        res_a = runner_a.run_scan(force_scan=True, slot_key="2026-12-29 06")
        assert res_a["partial_failure"] is True
        assert "pepperstone-demo|mode=0|tz=2" in res_a["failed_groups"]
        assert res_a["completed_groups"] == ["fxpro-mt5 demo|mode=0|tz=2"]
        # FxPro called only for itself (1h + 15m = 2 calls), NOT for Pepperstone!
        assert fxpro_calls["count"] == 2
        assert modal_calls_a["count"] == 1
        # Pepperstone got ZERO signals, error recorded in its DB, slot NOT persisted
        assert rt_pep["trade_manager"].received_batches == []
        assert rt_pep["db"].get_state("last_scan_slot") is None
        assert rt_pep["db"].get_scan_runs(limit=5)[0]["status"] == "error"
        # FxPro succeeded normally
        assert len(rt_fx["trade_manager"].received_batches) == 1
        assert rt_fx["db"].get_state("last_scan_slot") == "2026-12-29 06"
        assert rt_fx["db"].get_scan_runs(limit=5)[0]["status"] == "ok"
    finally:
        runner_a.close()

    # --- Case B: Same feed_group has 2 profiles -> failover DOES work within group ---
    pep_backup_calls = {"count": 0}

    class _PepBackupDP:
        source = "mt5"

        def fetch_ohlcv(self, symbols, timeframe, lookback, **kwargs):
            pep_backup_calls["count"] += 1
            return {s: _make_sample_df(base_price=1.1000) for s in symbols}

    sub_dir = tmp_path / "same_group"
    sub_dir.mkdir()
    rt_p1 = _make_runtime(sub_dir, name="pep_1", label="PEP 1%", server="Pepperstone-Demo", dp=_FailingDP())
    rt_p2 = _make_runtime(sub_dir, name="pep_2", label="PEP 2%", server="Pepperstone-Demo", dp=_PepBackupDP())
    runner_b = _make_runner(sub_dir, monkeypatch, [rt_p1, rt_p2])
    monkeypatch.setattr(runner_b._http, "post", _fake_post_a)

    try:
        res_b = runner_b.run_scan(force_scan=True, slot_key="2026-12-29 06")
        assert res_b["partial_failure"] is False
        assert pep_backup_calls["count"] == 2  # 1h + 15m served by pep_2 within same group
        assert runner_b._active_data_runtime_by_group.get("pepperstone-demo|mode=0|tz=2") == "pep_2"
        assert len(rt_p1["trade_manager"].received_batches) == 1
        assert len(rt_p2["trade_manager"].received_batches) == 1
    finally:
        runner_b.close()


# ==============================================================================
# 5. Partial Modal failure & per-group retry without duplicates
# ==============================================================================

def test_partial_modal_failure_and_retry_skips_completed_group_without_duplicates(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "GROUP_SCANS_BY_BROKER", True)

    ohlcv_counts = {"pep": 0, "fxpro": 0}

    class _SimpleDP:
        source = "mt5"

        def __init__(self, tag: str, base_price: float) -> None:
            self._tag = tag
            self._base_price = base_price

        def fetch_ohlcv(self, symbols, timeframe, lookback, **kwargs):
            ohlcv_counts[self._tag] += 1
            return {s: _make_sample_df(base_price=self._base_price) for s in symbols}

    rt_pep = _make_runtime(tmp_path, name="demo_1pct", label="DEMO 1%", server="Pepperstone-Demo", dp=_SimpleDP("pep", 1.1000))
    rt_fx = _make_runtime(tmp_path, name="demo_2pct", label="DEMO 2%", server="FxPro-MT5 Demo", dp=_SimpleDP("fxpro", 1.5000))
    runner = _make_runner(tmp_path, monkeypatch, [rt_pep, rt_fx])

    fail_fxpro = {"flag": True}
    modal_history: List[str] = []

    def _fake_post(url, data=None, headers=None, timeout=None):
        payload = json.loads(gzip.decompress(data).decode("utf-8"))
        eur_open = payload["ohlcv_1h"]["EURUSD=X"]["o"][0]
        who = "pep" if eur_open < 1.3 else "fxpro"
        modal_history.append(who)
        if who == "fxpro" and fail_fxpro["flag"]:
            return SimpleNamespace(ok=False, status_code=500, text="Internal GPU OOM", json=lambda: {})
        return SimpleNamespace(
            ok=True,
            status_code=200,
            text="{}",
            json=lambda: {
                "signals": [{"ticker": "EURUSD=X", "symbol": "EUR/USD", "action": "LONG", "broker_tag": who}],
                "scanned_pairs_count": 2,
                "actionable_signals_count": 1,
                "waiting_signals_count": 0,
                "gpu": "L4",
            },
        )

    monkeypatch.setattr(runner._http, "post", _fake_post)

    try:
        slot = "2026-12-29 08"
        # --- Attempt 1: Group 1 succeeds, Group 2 fails on Modal ---
        r1 = runner.run_scan(force_scan=False, slot_key=slot)
        assert r1["partial_failure"] is True
        assert r1["completed_groups"] == ["pepperstone-demo|mode=0|tz=2"]
        assert "fxpro-mt5 demo|mode=0|tz=2" in r1["failed_groups"]

        # Slot persisted ONLY in Group 1's DB; scheduler NOT marked completed yet
        assert rt_pep["db"].get_state("last_scan_slot") == slot
        assert rt_fx["db"].get_state("last_scan_slot") is None
        assert runner.scheduler.last_scan_slot != slot
        assert len(rt_pep["trade_manager"].received_batches) == 1
        assert len(rt_fx["trade_manager"].received_batches) == 0

        # --- Attempt 2 (retry same slot after Modal recovers): ONLY Group 2 runs! ---
        fail_fxpro["flag"] = False
        pep_ohlcv_before = ohlcv_counts["pep"]
        r2 = runner.run_scan(force_scan=False, slot_key=slot)
        assert r2["partial_failure"] is False
        assert r2["completed_groups"] == ["fxpro-mt5 demo|mode=0|tz=2"]
        assert r2["failed_groups"] == {}

        # Group 1 had ZERO extra OHLCV calls, ZERO extra Modal calls, ZERO duplicate dispatches!
        assert ohlcv_counts["pep"] == pep_ohlcv_before
        assert modal_history == ["pep", "fxpro", "fxpro"]
        assert len(rt_pep["trade_manager"].received_batches) == 1
        assert len(rt_fx["trade_manager"].received_batches) == 1

        # Now both DBs and scheduler have the slot marked completed
        assert rt_fx["db"].get_state("last_scan_slot") == slot
        assert runner.scheduler.last_scan_slot == slot

        # --- Attempt 3 (same slot again): complete no-op ---
        r3 = runner.run_scan(force_scan=False, slot_key=slot)
        assert r3["completed_groups"] == []
        assert modal_history == ["pep", "fxpro", "fxpro"]
    finally:
        runner.close()


# ==============================================================================
# 6. GROUP_SCANS_BY_BROKER=0 restores legacy single shared scan
# ==============================================================================

def test_group_scans_by_broker_disabled_uses_single_shared_scan(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "GROUP_SCANS_BY_BROKER", False)

    dp_calls = {"pep": 0, "fxpro": 0}

    class _DP:
        source = "mt5"

        def __init__(self, tag: str) -> None:
            self._tag = tag

        def fetch_ohlcv(self, symbols, timeframe, lookback, **kwargs):
            dp_calls[self._tag] += 1
            return {s: _make_sample_df(base_price=1.1000) for s in symbols}

    rt_pep = _make_runtime(
        tmp_path, name="demo_1pct", label="DEMO 1%", server="Pepperstone-Demo", dp=_DP("pep"), feed_group="custom_a"
    )
    rt_fx = _make_runtime(
        tmp_path, name="demo_2pct", label="DEMO 2%", server="FxPro-MT5 Demo", dp=_DP("fxpro"), feed_group="custom_b"
    )
    runner = _make_runner(tmp_path, monkeypatch, [rt_pep, rt_fx])

    modal_calls = {"count": 0}

    def _fake_post(url, data=None, headers=None, timeout=None):
        modal_calls["count"] += 1
        return SimpleNamespace(
            ok=True,
            status_code=200,
            text="{}",
            json=lambda: {
                "signals": [{"ticker": "EURUSD=X", "symbol": "EUR/USD", "action": "LONG"}],
                "scanned_pairs_count": 2,
                "actionable_signals_count": 1,
                "waiting_signals_count": 0,
                "gpu": "L4",
            },
        )

    monkeypatch.setattr(runner._http, "post", _fake_post)

    try:
        res = runner.run_scan(force_scan=True)
        assert res["completed_groups"] == ["shared"]
        assert modal_calls["count"] == 1
        assert dp_calls["pep"] == 2  # 1h + 15m
        assert dp_calls["fxpro"] == 0
        assert len(rt_pep["trade_manager"].received_batches) == 1
        assert len(rt_fx["trade_manager"].received_batches) == 1
    finally:
        runner.close()


# ==============================================================================
# 7. Entry price drift guard (MAX_ENTRY_DRIFT_SL_RATIO) in MT5Broker
# ==============================================================================

class _FakeMT5Drift:
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_CONTEST = 1
    ACCOUNT_TRADE_MODE_REAL = 2
    SYMBOL_TRADE_MODE_DISABLED = 0
    SYMBOL_TRADE_MODE_FULL = 4
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    POSITION_TYPE_BUY = 0
    POSITION_TYPE_SELL = 1
    ORDER_FILLING_FOK = 0
    ORDER_FILLING_IOC = 1
    ORDER_FILLING_RETURN = 2
    ORDER_TIME_GTC = 0
    TRADE_ACTION_DEAL = 1
    TRADE_RETCODE_DONE = 10009
    TRADE_RETCODE_DONE_PARTIAL = 10010

    def __init__(self, bid: float, ask: float) -> None:
        self.bid = bid
        self.ask = ask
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
            login=999001,
            server="Pepperstone-Demo",
            company="Pepperstone",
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
            volume_min=0.01,
            volume_max=50.0,
            volume_step=0.01,
            filling_mode=2,
            trade_mode=self.SYMBOL_TRADE_MODE_FULL,
            trade_stops_level=0,
            trade_freeze_level=0,
        )

    def symbol_info_tick(self, name: str) -> SimpleNamespace:
        return SimpleNamespace(bid=self.bid, ask=self.ask, time=int(time.time()))

    def order_calc_margin(self, order_type: int, symbol: str, volume: float, price: float) -> float:
        return 10.0 * volume

    def order_calc_profit(self, action: int, symbol: str, volume: float, price_open: float, price_close: float) -> float:
        sign = 1.0 if action == self.ORDER_TYPE_BUY else -1.0
        return (price_close - price_open) * sign * 100000.0 * volume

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
            order=91001,
            deal=91002,
            price=request["price"],
            volume=request["volume"],
            comment="Done",
        )


def _make_drift_broker(monkeypatch: pytest.MonkeyPatch, bid: float, ask: float):
    fake = _FakeMT5Drift(bid=bid, ask=ask)
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake)
    monkeypatch.setattr(mt5_broker, "is_mt5_bridge_mode", lambda **kwargs: False)
    db = TradeDatabase(":memory:", initial_balance=10000.0)
    broker = mt5_broker.MT5Broker(db=db, allow_live=False)
    return broker, fake, db


def test_entry_price_drift_guard_allows_small_and_rejects_excessive_drift(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(config, "MAX_ENTRY_DRIFT_SL_RATIO", 0.35)
    now_utc = datetime(2026, 12, 29, 8, 0, 15, tzinfo=timezone.utc)

    # 1. Small drift (4p on 20p SL = 0.20 <= 0.35) -> PASS
    b_ok, fake_ok, db_ok = _make_drift_broker(monkeypatch, bid=1.10030, ask=1.10040)
    try:
        res = b_ok.place_market_order(
            ticker="EURUSD=X",
            symbol="EUR/USD",
            direction="LONG",
            entry_price=1.10000,
            stop_loss=1.09800,  # sl_dist = 20p
            take_profit=1.10600,
            lot_size=0.40,
            risk_amount=100.0,
            risk_pips=20.0,
            spread_pips=1.0,
            now_utc=now_utc,
        )
        assert res["position_id"] > 0
        assert len(fake_ok.order_send_calls) == 1
    finally:
        db_ok.close()

    # 2. Excessive LONG drift (8p on 20p SL = 0.40 > 0.35) -> REJECTED before order_send with WARNING
    b_rej, fake_rej, db_rej = _make_drift_broker(monkeypatch, bid=1.10070, ask=1.10080)
    try:
        with caplog.at_level(logging.WARNING, logger="MT5Broker"):
            with pytest.raises(RuntimeError, match="entry_price_drift_exceeded"):
                b_rej.place_market_order(
                    ticker="EURUSD=X",
                    symbol="EUR/USD",
                    direction="LONG",
                    entry_price=1.10000,
                    stop_loss=1.09800,  # sl_dist = 20p, exec = 1.10080 -> drift = 8p -> 0.40 > 0.35
                    take_profit=1.10600,
                    lot_size=0.40,
                    risk_amount=100.0,
                    risk_pips=20.0,
                    spread_pips=1.0,
                    now_utc=now_utc,
                )
        assert len(fake_rej.order_send_calls) == 0
        assert db_rej.get_open_positions() == []
        intents = db_rej.get_order_intents()
        assert len(intents) == 1 and intents[0]["status"] == "FAILED"
        assert any("entry_price_drift_exceeded" in r.message and "0.4000" in r.message for r in caplog.records)
    finally:
        db_rej.close()

    # 3. Excessive SHORT drift (8p on 20p SL = 0.40 > 0.35) -> REJECTED before order_send
    b_short, fake_short, db_short = _make_drift_broker(monkeypatch, bid=1.09920, ask=1.09930)
    try:
        with pytest.raises(RuntimeError, match="entry_price_drift_exceeded"):
            b_short.place_market_order(
                ticker="EURUSD=X",
                symbol="EUR/USD",
                direction="SHORT",
                entry_price=1.10000,
                stop_loss=1.10200,  # sl_dist = 20p, exec(bid) = 1.09920 -> drift = 8p -> 0.40 > 0.35
                take_profit=1.09400,
                lot_size=0.40,
                risk_amount=100.0,
                risk_pips=20.0,
                spread_pips=1.0,
                now_utc=now_utc,
            )
        assert len(fake_short.order_send_calls) == 0
    finally:
        db_short.close()

    # 4. Guard disabled when MAX_ENTRY_DRIFT_SL_RATIO == 0
    monkeypatch.setattr(config, "MAX_ENTRY_DRIFT_SL_RATIO", 0.0)
    b_off, fake_off, db_off = _make_drift_broker(monkeypatch, bid=1.10110, ask=1.10120)
    try:
        res_off = b_off.place_market_order(
            ticker="EURUSD=X",
            symbol="EUR/USD",
            direction="LONG",
            entry_price=1.10000,
            stop_loss=1.09800,  # drift = 12p = 0.60x SL, allowed because guard is 0
            take_profit=1.10600,
            lot_size=0.30,
            risk_amount=100.0,
            risk_pips=20.0,
            spread_pips=1.0,
            now_utc=now_utc,
        )
        assert res_off["position_id"] > 0
        assert len(fake_off.order_send_calls) == 1
    finally:
        db_off.close()

    # 5. Backwards compatibility: direct call without signal_entry_price does not fail
    monkeypatch.setattr(config, "MAX_ENTRY_DRIFT_SL_RATIO", 0.35)
    b_compat, fake_compat, db_compat = _make_drift_broker(monkeypatch, bid=1.10110, ask=1.10120)
    try:
        sym_info = fake_compat.symbol_info("EURUSD")
        exec_px, vol, risk_amt, bid, ask = b_compat._revalidate_market_attempt_locked(
            sym="EURUSD",
            sym_info=sym_info,
            order_type=fake_compat.ORDER_TYPE_BUY,
            direction="LONG",
            sl_price=1.09800,
            tp_price=1.10800,
            max_vol=0.20,
            risk_budget=100.0,
        )
        assert exec_px == pytest.approx(1.10120)
        assert vol > 0.0 and risk_amt > 0.0
    finally:
        db_compat.close()
