"""
T18 (P2-2): Независимая инициализация профилей и контролируемый failover источника данных.
1. При отказе connect() первого профиля на старте второй профиль успешно инициализируется и работает,
   процесс не падает; статус первого профиля = degraded, и на последующих циклах есть попытка переинициализации.
2. При отказе первого брокера во время AI-скана источник данных автоматически переключается
   на второй активный брокер и возвращает котировки.
3. docker-compose.linux-mt5-dual.yml не блокирует старт autonomous-trader при временной неготовности одного моста.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
import sys
import types

import pandas as pd

import mt5_bridge
import scheduler
from scheduler import AccountProfile, AutonomousRunner


def _make_sample_df(rows: int = 30, base_price: float = 1.1000) -> pd.DataFrame:
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None)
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


def test_profile_init_isolation_and_data_provider_failover(tmp_path, monkeypatch):
    monkeypatch.delenv("MT5_BRIDGE_HOST", raising=False)
    monkeypatch.delenv("MT5_BRIDGE_PORT", raising=False)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)

    # 1. Изоляция старта профилей: первый профиль падает при connect(), второй поднимается и работает
    fail_first_connect = {"should_fail": True}
    connect_attempts = {"mt5-wine-1pct": 0, "mt5-wine-2pct": 0}

    class _MockMT5:
        ACCOUNT_TRADE_MODE_DEMO = 0
        ACCOUNT_TRADE_MODE_CONTEST = 1
        ACCOUNT_TRADE_MODE_REAL = 2

        def __init__(self, host="localhost", port=18812):
            self.host = host
            self.port = int(port)
            self._login = 1111 if "1pct" in host else 2222

        def initialize(self, *args, **kwargs):
            connect_attempts[self.host] = connect_attempts.get(self.host, 0) + 1
            if "1pct" in self.host and fail_first_connect["should_fail"]:
                return False
            return True

        def shutdown(self):
            return True

        def last_error(self):
            return (-10001, "Bridge unavailable")

        def terminal_info(self):
            return SimpleNamespace(connected=True, trade_allowed=True)

        def account_info(self):
            return SimpleNamespace(
                login=self._login,
                server=f"{self.host}-Demo",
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

    fake_mt5linux = types.ModuleType("mt5linux")
    fake_mt5linux.MetaTrader5 = _MockMT5
    monkeypatch.setitem(sys.modules, "mt5linux", fake_mt5linux)
    mt5_bridge.reset_mt5_bridge()

    p1 = AccountProfile(
        name="demo_1pct",
        label="DEMO 1%",
        risk_per_trade_pct=1.0,
        max_total_open_risk_pct=2.0,
        daily_max_loss_pct=2.0,
        db_path=str(tmp_path / "demo_1pct.db"),
        bridge_host="mt5-wine-1pct",
        bridge_port=18812,
        magic_number=20261201,
    )
    p2 = AccountProfile(
        name="demo_2pct",
        label="DEMO 2%",
        risk_per_trade_pct=2.0,
        max_total_open_risk_pct=4.0,
        daily_max_loss_pct=4.0,
        db_path=str(tmp_path / "demo_2pct.db"),
        bridge_host="mt5-wine-2pct",
        bridge_port=18812,
        magic_number=20261202,
    )

    runner = AutonomousRunner(
        broker_type="mt5",
        dual_demo=True,
        account_profiles=[p1, p2],
        modal_endpoint_url="https://modal.example.test/scan",
        num_pairs=2,
    )
    runner.profile_reinit_cooldown_sec = 0.0

    try:
        # _ensure_components не должен падать из-за отказа первого профиля
        runner._ensure_components()

        assert len(runner._account_runtimes) == 2
        rt1, rt2 = runner._account_runtimes[0], runner._account_runtimes[1]

        assert rt1["status"] == "degraded"
        assert rt1["broker"] is None
        assert rt1["last_error"]
        assert rt2["status"] == "available"
        assert rt2["broker"] is not None
        assert rt2["trade_manager"] is not None

        # Первичные ссылки должны указывать на живой второй профиль, а не None
        assert runner._broker is rt2["broker"]
        assert runner._trade_manager is rt2["trade_manager"]

        # При восстановлении первого моста следующий цикл успешно переинициализирует профиль #1
        fail_first_connect["should_fail"] = False
        mt5_bridge.reset_mt5_bridge("mt5-wine-1pct", 18812)
        runner._retry_degraded_profiles()

        assert rt1["status"] == "available"
        assert rt1["broker"] is not None
        assert rt1["trade_manager"] is not None
        assert rt1["last_error"] is None

        # 2. Failover источника данных при отказе первого брокера во время AI-скана
        sample_df = _make_sample_df(30)
        dp1_calls = []
        dp2_calls = []

        class _FailingDP:
            source = "mt5"

            def fetch_ohlcv(self, symbols, timeframe, lookback, **kwargs):
                dp1_calls.append(timeframe)
                raise RuntimeError("RPyC timeout on mt5-wine-1pct")

        class _HealthyDP:
            source = "mt5"

            def fetch_ohlcv(self, symbols, timeframe, lookback, **kwargs):
                dp2_calls.append(timeframe)
                return {"EURUSD=X": sample_df}

        rt1["data_provider"] = _FailingDP()
        rt2["data_provider"] = _HealthyDP()
        runner._data_provider = None

        # Подменяем HTTP-вызов к Modal, чтобы проверить, что свечи дошли с резервного брокера #2
        captured = {}

        class _FakeResp:
            ok = True
            status_code = 200
            text = "{}"

            def json(self):
                return {"signals": [], "gpu": "L4", "actionable_signals_count": 0, "waiting_signals_count": 0}

        def _fake_post(url, data=None, headers=None, timeout=None):
            captured["url"] = url
            captured["bytes"] = len(data or b"")
            return _FakeResp()

        monkeypatch.setattr(runner._http, "post", _fake_post)

        res = runner._fetch_signals_from_modal(force_scan=True)
        assert isinstance(res, dict)
        assert "1h" in dp1_calls, "Primary broker #1 should have been tried first"
        assert "1h" in dp2_calls and "15m" in dp2_calls, "Backup broker #2 should serve data after failover"
        assert captured.get("bytes", 0) > 0

        # 3. Проверяем docker-compose.linux-mt5-dual.yml: старт autonomous-trader не заблокирован жестким service_healthy
        compose_text = Path("docker-compose.linux-mt5-dual.yml").read_text(encoding="utf-8")
        assert "condition: service_healthy" not in compose_text
    finally:
        runner.close()
        mt5_bridge.reset_mt5_bridge()
