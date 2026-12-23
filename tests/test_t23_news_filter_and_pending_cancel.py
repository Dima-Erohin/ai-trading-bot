from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import threading
from unittest.mock import MagicMock

import pytest

import config
from broker import PaperBroker
from news_filter import NewsFilter
from risk_manager import RiskManager
from storage import TradeDatabase
from trade_manager import TradeManager


class _FakeResponse:
    def __init__(self, status_code: int, payload: Any = None, headers: Optional[Dict[str, str]] = None):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            import requests

            err = requests.HTTPError(f"HTTP {self.status_code}")
            err.response = self
            raise err

    def json(self) -> Any:
        return self._payload


def test_news_filter_usd_indices_calendar_status_and_pending_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # ------------------------------------------------------------------
    # 1. DE40 / JPN225 блокируются перед US High-Impact при включённой
    #    опции NEWS_INCLUDE_USD_FOR_GLOBAL_INDICES и не блокируются при выключенной
    # ------------------------------------------------------------------
    assert hasattr(config, "NEWS_INCLUDE_USD_FOR_GLOBAL_INDICES")
    assert config.NEWS_INCLUDE_USD_FOR_GLOBAL_INDICES is True

    now_tue = datetime(2026, 5, 12, 11, 0, tzinfo=timezone.utc)
    us_cpi_event = {
        "title": "CPI m/m",
        "country": "USD",
        "date": "2026-05-12T12:30:00Z",
        "impact": "High",
    }

    nf_enabled = NewsFilter(events=[us_cpi_event], cache_path=tmp_path / "c1.json")
    blocked_de40, reason_de40 = nf_enabled.is_currency_blocked_by_news("DE40", now_utc=now_tue)
    blocked_jpn, reason_jpn = nf_enabled.is_currency_blocked_by_news("JPN225", now_utc=now_tue)
    assert blocked_de40 is True, f"DE40 должен блокироваться перед US CPI, reason={reason_de40!r}"
    assert "USD" in reason_de40
    assert blocked_jpn is True, f"JPN225 должен блокироваться перед US CPI, reason={reason_jpn!r}"
    assert "USD" in reason_jpn

    monkeypatch.setattr(config, "NEWS_INCLUDE_USD_FOR_GLOBAL_INDICES", False)
    nf_disabled = NewsFilter(events=[us_cpi_event], cache_path=tmp_path / "c2.json")
    blocked_de40_off, _ = nf_disabled.is_currency_blocked_by_news("DE40", now_utc=now_tue)
    blocked_jpn_off, _ = nf_disabled.is_currency_blocked_by_news("JPN225", now_utc=now_tue)
    assert blocked_de40_off is False
    assert blocked_jpn_off is False
    monkeypatch.setattr(config, "NEWS_INCLUDE_USD_FOR_GLOBAL_INDICES", True)

    # ------------------------------------------------------------------
    # 2. HTTP 429 с Retry-After на nextweek: nextweek помечается
    #    деградировавшим/не свежим, thisweek сохраняет свежий статус,
    #    и нет блокирующего time.sleep()
    # ------------------------------------------------------------------
    calls: List[str] = []
    thisweek_events = [
        {
            "title": "German ZEW",
            "country": "EUR",
            "date": "2026-05-12T09:00:00Z",
            "impact": "High",
        }
    ]

    def fake_get(url: str, headers: Optional[Dict[str, str]] = None, timeout: float = 8.0) -> _FakeResponse:
        calls.append(url)
        if "nextweek" in url:
            return _FakeResponse(429, payload=None, headers={"Retry-After": "180"})
        return _FakeResponse(200, payload=thisweek_events)

    sleep_called: List[float] = []
    monkeypatch.setattr("news_filter.requests.get", fake_get)
    monkeypatch.setattr("time.sleep", lambda s: sleep_called.append(s))

    nf_net = NewsFilter(
        cache_path=tmp_path / "net_cache.json",
        overrides_path=tmp_path / "no_overrides.json",
        fail_closed_on_error=True,
    )
    t_tue = datetime(2026, 5, 12, 14, 0, tzinfo=timezone.utc)
    loaded = nf_net.refresh(now_utc=t_tue)
    assert len(loaded) == 1
    assert sleep_called == [], "Обработка HTTP 429 не должна вызывать блокирующий time.sleep"

    status = nf_net.get_calendar_status(now_utc=t_tue)
    assert status["thisweek"]["ok"] is True
    assert status["thisweek"]["fresh"] is True
    assert status["thisweek"]["degraded"] is False
    assert status["nextweek"]["ok"] is False
    assert status["nextweek"]["fresh"] is False
    assert status["nextweek"]["degraded"] is True
    assert status["nextweek"]["retry_after_until"] is not None

    # Повторный вызов до истечения Retry-After (через 60с < 180с) не дёргает сеть
    calls_before = len(calls)
    nf_net.refresh(now_utc=t_tue + timedelta(seconds=60))
    assert len(calls) == calls_before, "До истечения Retry-After не должно быть повторного сетевого запроса"

    # После истечения Retry-After (через 185с > 180с) выполняется отложенный повтор только для nextweek
    nf_net.refresh(now_utc=t_tue + timedelta(seconds=185))
    assert len(calls) == calls_before + 1
    assert "nextweek" in calls[-1]

    # В пятницу при деградировавшем nextweek fail-closed должен блокировать торговлю
    t_fri = datetime(2026, 5, 15, 14, 0, tzinfo=timezone.utc)
    nf_fri = NewsFilter(
        cache_path=tmp_path / "fri_cache.json",
        overrides_path=tmp_path / "no_overrides.json",
        fail_closed_on_error=True,
    )
    fri_blocked, fri_reason = nf_fri.is_currency_blocked_by_news("EURUSD=X", now_utc=t_fri)
    assert fri_blocked is True, "В пятницу при ошибке загрузки nextweek должен срабатывать fail-closed"
    assert "nextweek" in fri_reason.lower() or "следующей недели" in fri_reason.lower()

    # ------------------------------------------------------------------
    # 3. Активный PENDING-ордер на тике сопровождения при наступлении
    #    новостного окна отменяется с причиной NEWS_APPROACHING
    # ------------------------------------------------------------------
    db = TradeDatabase(db_path=tmp_path / "paper_t23.db", initial_balance=10000.0)
    broker = PaperBroker(db=db)
    t_place = datetime(2026, 5, 12, 8, 0, tzinfo=timezone.utc)
    order = broker.place_limit_order(
        ticker="DE40",
        symbol="DE40",
        direction="LONG",
        limit_price=22000.0,
        stop_loss=21900.0,
        take_profit=22250.0,
        lot_size=0.1,
        risk_amount=100.0,
        risk_pips=100.0,
        spread_pips=1.5,
        expires_at_utc=t_place + timedelta(hours=8),
        now_utc=t_place,
        meta={"signal_market_price": 22040.0},
    )
    order_id = order.get("id") or order["order_id"]

    # Мокаем котировки так, чтобы цена не касалась лимитки и не ушла на 50% к TP
    monkeypatch.setattr(
        broker,
        "get_quotes",
        lambda tickers: {
            "DE40": {
                "bid": 22030.0,
                "ask": 22031.5,
                "mid": 22030.75,
                "high": 22035.0,
                "low": 22025.0,
            }
        },
    )

    cancel_spy = MagicMock(wraps=broker.cancel_order)
    monkeypatch.setattr(broker, "cancel_order", cancel_spy)

    tm = TradeManager(
        broker=broker,
        risk_manager=RiskManager(),
        news_filter=nf_enabled,
        limit_order_ttl_hours=8.0,
        news_before_hours=3.0,
        news_after_hours=1.0,
    )

    # В 08:30 UTC (за 4ч до US CPI в 12:30 UTC) ордер ещё не в окне новостей
    ev_before = tm.tick(now_utc=datetime(2026, 5, 12, 8, 30, tzinfo=timezone.utc))
    assert not any(e["type"] == "ORDER_CANCELLED" for e in ev_before)
    assert len(broker.get_pending_orders()) == 1

    # В 10:00 UTC (за 2.5ч до US CPI в 12:30 UTC) инструмент вошёл в 3-часовое окно -> отмена NEWS_APPROACHING
    t_news_window = datetime(2026, 5, 12, 10, 0, tzinfo=timezone.utc)
    ev_news = tm.tick(now_utc=t_news_window)
    cancelled_events = [e for e in ev_news if e["type"] == "ORDER_CANCELLED"]
    assert len(cancelled_events) == 1
    assert cancelled_events[0]["data"]["reason"] == "NEWS_APPROACHING"
    assert cancelled_events[0]["data"]["order_id"] == order_id
    cancel_spy.assert_called_once_with(order_id, "NEWS_APPROACHING", now_utc=t_news_window)
    assert len(broker.get_pending_orders()) == 0

    # Проверка защиты при сбое IPC / гонке исполнения (cancel_order возвращает False):
    # не эмитит ORDER_CANCELLED и не исполняет ордер в новостное окно
    order2 = broker.place_limit_order(
        ticker="JPN225",
        symbol="JPN225",
        direction="LONG",
        limit_price=38000.0,
        stop_loss=37800.0,
        take_profit=38500.0,
        lot_size=0.1,
        risk_amount=100.0,
        risk_pips=200.0,
        spread_pips=5.0,
        expires_at_utc=t_place + timedelta(hours=8),
        now_utc=t_place,
        meta={"signal_market_price": 38050.0},
    )
    monkeypatch.setattr(
        broker,
        "get_quotes",
        lambda tickers: {
            "JPN225": {"bid": 37990.0, "ask": 37995.0, "mid": 37992.5, "high": 38010.0, "low": 37980.0}
        },
    )
    monkeypatch.setattr(broker, "cancel_order", lambda *args, **kwargs: False)
    ev_ipc_fail = tm.tick(now_utc=t_news_window)
    assert not any(e["type"] in ("ORDER_CANCELLED", "ORDER_FILLED") for e in ev_ipc_fail)
    assert len(broker.get_pending_orders()) == 1
    assert len(broker.get_open_positions()) == 0


def test_news_filter_refresh_does_not_hold_trade_manager_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Сетевой запрос обновления календаря на tick() не должен удерживать TradeManager._lock."""
    db = TradeDatabase(db_path=tmp_path / "paper_lock.db", initial_balance=10000.0)
    broker = PaperBroker(db=db)
    monkeypatch.setattr(broker, "get_quotes", lambda tickers: {})

    nf = NewsFilter(
        cache_path=tmp_path / "lock_cache.json",
        overrides_path=tmp_path / "no_overrides.json",
    )
    tm = TradeManager(broker=broker, risk_manager=RiskManager(), news_filter=nf)

    lock_was_free_during_http: List[bool] = []

    def fake_get(url: str, headers: Optional[Dict[str, str]] = None, timeout: float = 8.0) -> _FakeResponse:
        # Проверяем с другого потока, свободен ли tm._lock во время сетевого вызова
        result: List[bool] = []

        def probe() -> None:
            acquired = tm._lock.acquire(blocking=False)
            if acquired:
                tm._lock.release()
            result.append(acquired)

        th = threading.Thread(target=probe)
        th.start()
        th.join(timeout=2.0)
        lock_was_free_during_http.append(bool(result and result[0]))
        return _FakeResponse(200, payload=[])

    monkeypatch.setattr("news_filter.requests.get", fake_get)

    tm.tick(now_utc=datetime(2026, 5, 12, 10, 0, tzinfo=timezone.utc))
    assert lock_was_free_during_http, "Ожидался хотя бы один сетевой запрос календаря"
    assert all(lock_was_free_during_http), "TradeManager._lock не должен удерживаться во время HTTP-запроса календаря"
