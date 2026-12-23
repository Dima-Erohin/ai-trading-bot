import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd

import config
import data_provider as dp_mod
import mt5_broker as mt5_broker_mod
from data_provider import DataProvider
from mt5_broker import MT5Broker
from storage import TradeDatabase


def _make_rates(end_utc: datetime, count: int, step_sec: int) -> np.ndarray:
    dtype = np.dtype([
        ("time", "<i8"),
        ("open", "<f8"),
        ("high", "<f8"),
        ("low", "<f8"),
        ("close", "<f8"),
    ])
    arr = np.zeros(count, dtype=dtype)
    end_epoch = int(end_utc.timestamp())
    for i in range(count):
        ts = end_epoch - (count - 1 - i) * step_sec
        arr[i]["time"] = ts
        arr[i]["open"] = 1.1000
        arr[i]["high"] = 1.1020
        arr[i]["low"] = 1.0990
        arr[i]["close"] = 1.1010
    return arr


class _FakeColdMarketWatchMT5:
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_CONTEST = 1
    ACCOUNT_TRADE_MODE_REAL = 2
    SYMBOL_TRADE_MODE_DISABLED = 0
    SYMBOL_TRADE_MODE_FULL = 4
    TIMEFRAME_M5 = 5
    TIMEFRAME_M15 = 15
    TIMEFRAME_M30 = 30
    TIMEFRAME_H1 = 16385
    TIMEFRAME_H4 = 16388
    TIMEFRAME_D1 = 16408

    def __init__(self, now_utc: datetime):
        self.now_utc = now_utc
        self.visible = {
            "EURUSD": False,   # изначально НЕ в Market Watch
            "GBPUSD": False,   # изначально НЕ в Market Watch
            "XAUUSD": False,   # сломанный/недоступный при select для теста устойчивости connect()
        }
        self.selected_calls = []
        self.h1_attempts = {"EURUSD": 0, "GBPUSD": 0}
        self._acc = SimpleNamespace(
            login=654321,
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
        return [SimpleNamespace(name=n) for n in self.visible.keys()]

    def symbol_info(self, sym):
        if sym not in self.visible:
            return None
        return SimpleNamespace(
            name=sym,
            trade_mode=self.SYMBOL_TRADE_MODE_FULL,
            visible=self.visible[sym],
            digits=5,
            point=0.00001,
        )

    def symbol_select(self, sym, enable):
        self.selected_calls.append(sym)
        if sym == "XAUUSD":
            raise RuntimeError("transient select error for XAUUSD")
        if sym in self.visible:
            self.visible[sym] = bool(enable)
            return True
        return False

    def symbol_info_tick(self, sym):
        return SimpleNamespace(bid=1.1000, ask=1.1001, time=int(self.now_utc.timestamp()))

    def copy_rates_from_pos(self, sym, timeframe, start_pos, count):
        fresh_end_h1 = self.now_utc.replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
        fresh_end_m15 = self.now_utc.replace(minute=0, second=0, microsecond=0) - timedelta(minutes=15)
        stale_end_h1 = fresh_end_h1 - timedelta(days=5)  # обрыв H1 на 5 дней раньше M15!

        if timeframe == self.TIMEFRAME_M15:
            return _make_rates(fresh_end_m15, count, 900)

        if timeframe == self.TIMEFRAME_H1:
            self.h1_attempts[sym] = self.h1_attempts.get(sym, 0) + 1
            attempt = self.h1_attempts[sym]
            if sym == "EURUSD":
                # 1-я попытка (и возможный warmup-опрос): оборванный H1; после ретрая докачивается!
                if attempt <= 1:
                    return _make_rates(stale_end_h1, count, 3600)
                return _make_rates(fresh_end_h1, count, 3600)
            if sym == "GBPUSD":
                # Остаётся оборванным на всех попытках!
                return _make_rates(stale_end_h1, count, 3600)

        return _make_rates(fresh_end_h1, count, 3600)

    def positions_get(self, **kwargs):
        return []

    def orders_get(self, **kwargs):
        return []

    def history_deals_get(self, *args, **kwargs):
        return []

    def history_orders_get(self, *args, **kwargs):
        return []


def test_newly_selected_tracked_and_stale_h1_retried(tmp_path, monkeypatch, caplog):
    """
    T22:
    1. Невидимый ранее символ (visible=False до _resolve_mt5_symbol) корректно определяется
       как newly_selected (а не теряется после symbol_select внутри _resolve_mt5_symbol).
    2. Если на первой попытке H1 оборван (отстаёт от M15 на несколько дней), а на второй
       докачался — провайдер успешно делает ретрай и возвращает полные согласованные данные.
    3. Если H1 остаётся оборванным после всех ретраев — инструмент отклоняется / помечается
       неполным с логированием WARNING и не проходит дальше с устаревшим H1.
    4. MT5Broker.connect() безопасно предподписывает активную вселенную в Market Watch
       без падения при сбое отдельного символа.
    """
    monkeypatch.delenv("MT5_SERVER_UTC_OFFSET_HOURS", raising=False)
    monkeypatch.setattr(config, "MT5_SERVER_UTC_OFFSET_HOURS", 0.0)
    monkeypatch.setattr(dp_mod.time, "sleep", lambda _s: None)

    now_utc = datetime(2026, 6, 10, 12, 30, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(dp_mod.time, "time", lambda: now_utc.timestamp())

    fake_mt5 = _FakeColdMarketWatchMT5(now_utc)
    dp = DataProvider(source="mt5")
    monkeypatch.setattr(dp, "_ensure_mt5_ready", lambda: fake_mt5)

    # Проверяем, что оба символа до вызова реально invisible
    assert fake_mt5.visible["EURUSD"] is False
    assert fake_mt5.visible["GBPUSD"] is False

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="DataProvider"):
        data_1h, data_15m = dp.fetch_aligned_ohlcv(
            ["EURUSD=X", "GBPUSD=X"],
            macro_lookback=20,
            micro_lookback=20,
            drop_incomplete_bar=True,
            max_trading_lag_hours=4.0,
            max_retries=3,
            retry_delay_sec=0.0,
        )

    # 1. Холодный Market Watch: оба ранее невидимых символа учтены как newly_selected
    assert dp._last_newly_selected_count >= 2
    assert "EURUSD" in dp._last_newly_selected_symbols
    assert "GBPUSD" in dp._last_newly_selected_symbols

    # 2. EURUSD: после ретрая H1 докачался и согласован с M15
    assert fake_mt5.h1_attempts["EURUSD"] >= 2
    assert "EURUSD=X" in data_1h
    assert "EURUSD=X" in data_15m
    assert len(data_1h["EURUSD=X"]) == 20
    assert len(data_15m["EURUSD=X"]) == 20
    lag_eur = abs(
        (pd.Timestamp(data_15m["EURUSD=X"]["timestamps"].iloc[-1])
         - pd.Timestamp(data_1h["EURUSD=X"]["timestamps"].iloc[-1])).total_seconds()
    ) / 3600.0
    assert lag_eur <= 2.0

    # 3. GBPUSD: H1 остался оборванным после всех ретраев -> отклонён и залогирован WARNING
    assert fake_mt5.h1_attempts["GBPUSD"] >= 2
    assert "GBPUSD=X" not in data_1h
    assert "GBPUSD=X" not in data_15m
    assert "GBPUSD=X" in dp._last_incomplete_symbols
    assert any("GBPUSD" in rec.message for rec in caplog.records)

    # 4. MT5Broker.connect() предподписывает доступные символы активной вселенной, не падая на XAUUSD
    fake_mt5_conn = _FakeColdMarketWatchMT5(now_utc)
    monkeypatch.setattr(mt5_broker_mod, "get_mt5_module", lambda **kw: fake_mt5_conn)
    monkeypatch.setattr(mt5_broker_mod, "is_mt5_bridge_mode", lambda **kw: False)
    db = TradeDatabase(tmp_path / "t22_connect.db")
    broker = MT5Broker(db=db, login=654321, password="pw", server="Demo-Server", allow_live=False)
    assert broker._connected is True
    assert fake_mt5_conn.visible["EURUSD"] is True
    assert fake_mt5_conn.visible["GBPUSD"] is True
    assert "EURUSD" in fake_mt5_conn.selected_calls
    assert "GBPUSD" in fake_mt5_conn.selected_calls
