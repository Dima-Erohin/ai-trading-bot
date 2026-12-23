import logging
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import config
import data_provider as dp_mod
from data_provider import DataProvider


class _FakeShiftMT5:
    TIMEFRAME_M5 = 5
    TIMEFRAME_M15 = 15
    TIMEFRAME_M30 = 30
    TIMEFRAME_H1 = 16385
    TIMEFRAME_H4 = 16388
    TIMEFRAME_D1 = 16408
    SYMBOL_TRADE_MODE_DISABLED = 0
    SYMBOL_TRADE_MODE_FULL = 4

    def __init__(self, clock_box, offset_hours_box):
        self.clock_box = clock_box
        self.offset_hours_box = offset_hours_box
        self.tick_calls = 0
        self.return_none_tick = False

    def terminal_info(self):
        return SimpleNamespace(connected=True, trade_allowed=True)

    def initialize(self, **kwargs):
        return True

    def symbols_get(self):
        return [SimpleNamespace(name="EURUSD")]

    def symbol_info(self, sym):
        return SimpleNamespace(
            name=sym,
            trade_mode=self.SYMBOL_TRADE_MODE_FULL,
            visible=True,
        )

    def symbol_select(self, sym, enable):
        return True

    def symbol_info_tick(self, sym):
        self.tick_calls += 1
        if self.return_none_tick:
            return None
        srv_epoch = int(self.clock_box["now"] + self.offset_hours_box["offset"] * 3600)
        return SimpleNamespace(bid=1.1000, ask=1.1001, time=srv_epoch)

    def copy_rates_from_pos(self, sym, timeframe, start_pos, count):
        # Генерируем бары, заканчивающиеся ТЕКУЩИМ незакрытым H1-баром в серверном времени.
        # Например, если now_utc = 10:30 UTC и offset = +2h, то текущий незакрытый H1-бар
        # открылся в 10:00 UTC -> серверная метка 12:00.
        # При устаревшем оффсете +3h он был бы ошибочно декодирован как 09:00 UTC (якобы закрыт!).
        now_utc_sec = int(self.clock_box["now"])
        cur_hour_utc = (now_utc_sec // 3600) * 3600
        srv_offset_sec = int(round(self.offset_hours_box["offset"] * 3600))
        dtype = np.dtype([
            ("time", "<i8"),
            ("open", "<f8"),
            ("high", "<f8"),
            ("low", "<f8"),
            ("close", "<f8"),
        ])
        arr = np.zeros(count, dtype=dtype)
        for i in range(count):
            bar_utc = cur_hour_utc - (count - 1 - i) * 3600
            arr[i]["time"] = bar_utc + srv_offset_sec
            arr[i]["open"] = 1.1000
            arr[i]["high"] = 1.1020
            arr[i]["low"] = 1.0990
            arr[i]["close"] = 1.1010
        return arr


def test_utc_offset_cache_ttl_detects_shift(monkeypatch, caplog):
    """
    T21:
    1. В пределах TTL (< 15 мин) оффсет берётся из кэша без лишних опросов.
    2. После истечения TTL при сдвиге времени сервера UTC+3 -> UTC+2 оффсет
       автоматически обновляется до +2, синхронизируется с MT5Broker,
       логируется предупреждение и незакрытый текущий H1 бар отсекается.
    3. При временном None-тике на обновлении TTL сохраняется последний валидный оффсет.
    4. При заданном MT5_SERVER_UTC_OFFSET_HOURS используется явный override.
    """
    monkeypatch.delenv("MT5_SERVER_UTC_OFFSET_HOURS", raising=False)
    monkeypatch.setattr(config, "MT5_SERVER_UTC_OFFSET_HOURS", None)

    base_utc = datetime(2026, 10, 25, 10, 30, 0, tzinfo=timezone.utc).timestamp()
    clock_box = {"now": base_utc}
    offset_box = {"offset": 3.0}
    monkeypatch.setattr(dp_mod.time, "time", lambda: clock_box["now"])

    fake_mt5 = _FakeShiftMT5(clock_box, offset_box)
    fake_broker = SimpleNamespace(_server_utc_offset_hours=None)
    dp = DataProvider(source="mt5", mt5_broker=fake_broker, utc_offset_ttl_sec=900.0)
    monkeypatch.setattr(dp, "_ensure_mt5_ready", lambda: fake_mt5)

    # 1. Начальное определение: UTC+3
    off1 = dp.detect_mt5_server_utc_offset_hours(fake_mt5, probe_symbol="EURUSD")
    assert off1 == 3.0
    assert fake_broker._server_utc_offset_hours == 3.0
    assert fake_mt5.tick_calls == 1

    # В пределах TTL (+10 минут < 15 минут): опрос тика НЕ выполняется
    clock_box["now"] = base_utc + 600.0
    offset_box["offset"] = 2.0  # сервер уже сдвинулся, но TTL ещё не истёк
    off2 = dp.detect_mt5_server_utc_offset_hours(fake_mt5, probe_symbol="EURUSD")
    assert off2 == 3.0
    assert fake_mt5.tick_calls == 1

    # 2. После истечения TTL (+15 мин 1 сек): автообновление до +2.0 + WARNING + отсечение незакрытого H1 бара
    clock_box["now"] = base_utc + 901.0  # 10:45:01 UTC (текущий бар 10:00 UTC ещё НЕ закрыт!)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="DataProvider"):
        data = dp.fetch_ohlcv(["EURUSD=X"], timeframe="1h", lookback=10, drop_incomplete_bar=True)

    assert dp._mt5_utc_offset_hours == 2.0
    assert fake_broker._server_utc_offset_hours == 2.0
    assert fake_mt5.tick_calls == 2
    assert any("UTC offset changed" in rec.message for rec in caplog.records)

    assert "EURUSD=X" in data
    df = data["EURUSD=X"]
    assert len(df) == 10
    last_bar_ts = pd.Timestamp(df["timestamps"].iloc[-1])
    # Текущее время 10:45:01 UTC -> последний ЗАКРЫТЫЙ H1 бар обязан быть 09:00 UTC, не 10:00 UTC!
    assert last_bar_ts == pd.Timestamp("2026-10-25 09:00:00")

    # 3. Временный сбой тика при истечении TTL: сохраняем последнее валидное значение (+2.0), ретраим на следующем вызове
    clock_box["now"] = base_utc + 2000.0
    fake_mt5.return_none_tick = True
    off_fallback = dp.detect_mt5_server_utc_offset_hours(fake_mt5, probe_symbol="EURUSD")
    assert off_fallback == 2.0
    assert dp._mt5_utc_offset_hours == 2.0
    assert fake_broker._server_utc_offset_hours == 2.0

    # Тик восстановился — следующий вызов сразу пересчитывает (не ждёт ещё 15 мин)
    fake_mt5.return_none_tick = False
    offset_box["offset"] = 1.0
    off_recovered = dp.detect_mt5_server_utc_offset_hours(fake_mt5, probe_symbol="EURUSD")
    assert off_recovered == 1.0
    assert fake_broker._server_utc_offset_hours == 1.0

    # 4. Явный env override MT5_SERVER_UTC_OFFSET_HOURS перекрывает кэш и автоопределение
    monkeypatch.setenv("MT5_SERVER_UTC_OFFSET_HOURS", "4")
    off_override = dp.detect_mt5_server_utc_offset_hours(fake_mt5, probe_symbol="EURUSD")
    assert off_override == 4.0
