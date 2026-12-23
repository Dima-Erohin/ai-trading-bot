import importlib
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pandas as pd
import pytest

from broker import PaperBroker
from market_regime import compute_trading_hours_between
from mt5_broker import MT5Broker
from risk_manager import RiskManager
from storage import TradeDatabase
from trade_manager import TradeManager


def _load_analyzer(monkeypatch: pytest.MonkeyPatch) -> Any:
    if "analyzer" in sys.modules:
        return sys.modules["analyzer"].Analyzer
    try:
        import torch  # noqa: F401
    except ImportError:
        fake_torch = ModuleType("torch")
        fake_model = ModuleType("model")
        fake_model.Kronos = object  # type: ignore[attr-defined]
        fake_model.KronosTokenizer = object  # type: ignore[attr-defined]
        fake_model.KronosPredictor = object  # type: ignore[attr-defined]
        fake_ensemble = ModuleType("ensemble")
        fake_ensemble.predict_ensemble = lambda *a, **kw: None  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "model", fake_model)
        monkeypatch.setitem(sys.modules, "ensemble", fake_ensemble)
    mod = importlib.import_module("analyzer")
    return mod.Analyzer


def _build_hourly_df(day_specs: List[tuple]) -> pd.DataFrame:
    """
    Строит синтетический 1h DataFrame по списку кортежей:
    (date_str 'YYYY-MM-DD', start_hour_utc, n_bars, base_price, bar_range)
    """
    rows: List[Dict[str, Any]] = []
    for date_str, start_h, n_bars, base_px, day_range in day_specs:
        base_dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc) + timedelta(hours=start_h)
        for i in range(n_bars):
            ts = base_dt + timedelta(hours=i)
            low = base_px if i == 0 else base_px + day_range * 0.2
            high = base_px + day_range if i == n_bars - 1 else base_px + day_range * 0.8
            rows.append(
                {
                    "timestamps": ts,
                    "open": base_px + day_range * 0.4,
                    "high": high,
                    "low": low,
                    "close": base_px + day_range * 0.5,
                    "volume": 100.0,
                }
            )
    return pd.DataFrame(rows)


def _make_fake_mt5_for_close(retcode_seq: List[int]) -> SimpleNamespace:
    calls = {"order_send": 0}

    def order_send(req: Dict[str, Any]) -> SimpleNamespace:
        idx = min(calls["order_send"], len(retcode_seq) - 1)
        calls["order_send"] += 1
        code = retcode_seq[idx]
        return SimpleNamespace(
            retcode=code,
            price=float(req.get("price", 1500.0)),
            volume=float(req.get("volume", 0.1)),
            comment="Market closed" if code == 10018 else "Done",
            order=90001,
            deal=90002,
        )

    sym_info = SimpleNamespace(
        name="CA60",
        point=0.1,
        digits=1,
        trade_tick_size=0.1,
        trade_tick_value=1.0,
        volume_min=0.01,
        volume_max=100.0,
        volume_step=0.01,
        filling_mode=1,
        trade_mode=4,
        visible=True,
    )
    tick = SimpleNamespace(bid=1510.0, ask=1511.5, last=1510.0, time=int(datetime(2026, 5, 13, 15, 0, tzinfo=timezone.utc).timestamp()))
    acc = SimpleNamespace(
        login=123456,
        server="Demo-Server",
        trade_mode=0,
        balance=10000.0,
        equity=10000.0,
        margin=0.0,
        margin_free=10000.0,
        currency="USD",
    )
    live_pos = SimpleNamespace(
        ticket=777001,
        identifier=777001,
        symbol="CA60",
        type=0,  # BUY
        volume=0.1,
        price_open=1500.0,
        sl=1480.0,
        tp=1540.0,
        magic=20261209,
        profit=10.0,
        swap=0.0,
        comment="Kronos",
    )

    state = {"closed": False}

    def positions_get(**kwargs: Any) -> tuple:
        if state["closed"]:
            return ()
        return (live_pos,)

    def order_send_wrapped(req: Dict[str, Any]) -> SimpleNamespace:
        res = order_send(req)
        if res.retcode == 10009:
            state["closed"] = True
        return res

    mt5 = SimpleNamespace(
        ACCOUNT_TRADE_MODE_DEMO=0,
        ACCOUNT_TRADE_MODE_CONTEST=1,
        ACCOUNT_TRADE_MODE_REAL=2,
        SYMBOL_TRADE_MODE_DISABLED=0,
        SYMBOL_TRADE_MODE_CLOSEONLY=3,
        SYMBOL_TRADE_MODE_FULL=4,
        TRADE_ACTION_DEAL=1,
        TRADE_ACTION_PENDING=5,
        TRADE_ACTION_SLTP=6,
        TRADE_ACTION_REMOVE=8,
        ORDER_TYPE_BUY=0,
        ORDER_TYPE_SELL=1,
        ORDER_TIME_GTC=0,
        ORDER_FILLING_FOK=0,
        ORDER_FILLING_IOC=1,
        ORDER_FILLING_RETURN=2,
        TRADE_RETCODE_DONE=10009,
        TRADE_RETCODE_DONE_PARTIAL=10010,
        TRADE_RETCODE_PLACED=10008,
        TRADE_RETCODE_INVALID_FILL=10030,
        TRADE_RETCODE_INVALID_ORDER=10013,
        TRADE_RETCODE_MARKET_CLOSED=10018,
        initialize=lambda *a, **kw: True,
        terminal_info=lambda: SimpleNamespace(connected=True, trade_allowed=True),
        account_info=lambda: acc,
        symbols_get=lambda: (sym_info,),
        symbol_info=lambda s: sym_info if s == "CA60" else None,
        symbol_select=lambda s, v: True,
        symbol_info_tick=lambda s: tick,
        positions_get=positions_get,
        orders_get=lambda **kw: (),
        history_deals_get=lambda *a, **kw: (),
        order_send=order_send_wrapped,
        last_error=lambda: (0, "OK"),
        _calls=calls,
    )
    return mt5


def test_adaptive_adr_and_closed_session_time_exit_deferral(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Analyzer = _load_analyzer(monkeypatch)
    # ------------------------------------------------------------------
    # 1. Адаптивный _compute_adr():
    #    - CA60 (6–8 баров/сутки) -> ADR > 0
    #    - SWI20 (10 баров/сутки) -> ADR > 0
    #    - 24ч Forex с короткими воскресными днями (2–3 бара) -> воскресные
    #      куски отфильтровываются и не занижают ADR
    # ------------------------------------------------------------------
    ca60_days = [
        (f"2026-05-{day:02d}", 14, 7, 1500.0, 18.0) for day in range(4, 15)
    ] + [("2026-05-15", 14, 3, 1500.0, 4.0)]  # последний неполный день
    df_ca60 = _build_hourly_df(ca60_days)
    adr_ca60 = Analyzer._compute_adr(df_ca60, days=10)
    assert adr_ca60 == pytest.approx(18.0, rel=1e-3), f"CA60 ADR должен быть > 0 (~18.0), получено {adr_ca60}"

    swi20_days = [
        (f"2026-05-{day:02d}", 8, 10, 12000.0, 110.0) for day in range(4, 15)
    ] + [("2026-05-15", 8, 4, 12000.0, 30.0)]
    df_swi20 = _build_hourly_df(swi20_days)
    adr_swi20 = Analyzer._compute_adr(df_swi20, days=10)
    assert adr_swi20 == pytest.approx(110.0, rel=1e-3), f"SWI20 ADR должен быть > 0 (~110.0), получено {adr_swi20}"

    fx_days = [
        ("2026-05-03", 21, 3, 1.1000, 0.0008),  # короткий воскресный день (3 бара)
        ("2026-05-04", 0, 24, 1.1000, 0.0100),
        ("2026-05-05", 0, 24, 1.1000, 0.0100),
        ("2026-05-06", 0, 24, 1.1000, 0.0100),
        ("2026-05-07", 0, 24, 1.1000, 0.0100),
        ("2026-05-08", 0, 22, 1.1000, 0.0100),
        ("2026-05-10", 22, 2, 1.1000, 0.0005),  # короткий воскресный день (2 бара)
        ("2026-05-11", 0, 24, 1.1000, 0.0100),
        ("2026-05-12", 0, 24, 1.1000, 0.0100),
        ("2026-05-13", 0, 24, 1.1000, 0.0100),
        ("2026-05-14", 0, 24, 1.1000, 0.0100),
        ("2026-05-15", 0, 10, 1.1000, 0.0040),  # текущий незавершённый день
    ]
    df_fx = _build_hourly_df(fx_days)
    adr_fx = Analyzer._compute_adr(df_fx, days=10)
    assert adr_fx == pytest.approx(0.0100, rel=1e-3), (
        f"Короткие воскресные дни (2-3 бара) не должны занижать 24ч Forex ADR (ожидалось 0.0100, получено {adr_fx})"
    )

    # ------------------------------------------------------------------
    # 2a. Сессии не-круглосуточных индексов и отложенный TIME_EXIT на SWI20
    #     в ночной перерыв (без ORDER_ERROR и без вызовов close_position)
    # ------------------------------------------------------------------
    from market_regime import is_instrument_session_open

    t_swi_open = datetime(2026, 5, 12, 10, 0, tzinfo=timezone.utc)   # вторник 10:00 UTC -> открыто
    t_swi_night = datetime(2026, 5, 12, 23, 30, tzinfo=timezone.utc) # вторник 23:30 UTC -> ночной перерыв
    t_swi_next_open = datetime(2026, 5, 13, 8, 30, tzinfo=timezone.utc)  # среда 08:30 UTC -> открыто

    assert is_instrument_session_open("SWI20", t_swi_open) is True
    assert is_instrument_session_open("SWI20", t_swi_night) is False
    assert is_instrument_session_open("CA60", datetime(2026, 5, 12, 15, 0, tzinfo=timezone.utc)) is True
    assert is_instrument_session_open("CA60", datetime(2026, 5, 12, 3, 0, tzinfo=timezone.utc)) is False

    # compute_trading_hours_between с ticker='CA60' исключает ночной клиринг
    ca60_hours = compute_trading_hours_between(
        datetime(2026, 5, 11, 14, 0, tzinfo=timezone.utc),
        datetime(2026, 5, 12, 15, 0, tzinfo=timezone.utc),
        ticker="CA60",
    )
    assert 6.0 <= ca60_hours <= 8.5, f"Ожидалось ~7.5 торговых часов CA60 (без ночной паузы), получено {ca60_hours}"

    db_paper = TradeDatabase(db_path=tmp_path / "paper_t24.db", initial_balance=10000.0)
    broker_paper = PaperBroker(db=db_paper)
    broker_paper.place_market_order(
        ticker="SWI20",
        symbol="SWI20",
        direction="LONG",
        entry_price=12000.0,
        stop_loss=11850.0,
        take_profit=12300.0,
        lot_size=0.1,
        risk_amount=100.0,
        risk_pips=150.0,
        spread_pips=3.0,
        now_utc=datetime(2026, 5, 12, 8, 0, tzinfo=timezone.utc),
    )
    monkeypatch.setattr(
        broker_paper,
        "get_quotes",
        lambda tickers: {
            "SWI20": {"bid": 12050.0, "ask": 12053.0, "mid": 12051.5, "high": 12060.0, "low": 12040.0}
        },
    )
    close_spy = MagicMock(wraps=broker_paper.close_position)
    monkeypatch.setattr(broker_paper, "close_position", close_spy)

    tm_paper = TradeManager(
        broker=broker_paper,
        risk_manager=RiskManager(),
        max_hold_hours=8.0,  # к 23:30 UTC прошло 12 торговых часов SWI20 (>= 8ч)
    )

    # Ночные тики (23:30 UTC и 02:00 UTC): рынок SWI20 закрыт -> TIME_EXIT отложен, без вызовов close_position и ORDER_ERROR
    for night_t in (
        t_swi_night,
        datetime(2026, 5, 13, 2, 0, tzinfo=timezone.utc),
        datetime(2026, 5, 13, 5, 0, tzinfo=timezone.utc),
    ):
        ev_night = tm_paper.tick(now_utc=night_t)
        assert not any(e["type"] == "ORDER_ERROR" for e in ev_night), f"Не должно быть ORDER_ERROR ночью: {ev_night}"
        assert not any(e["type"] == "POSITION_CLOSED" for e in ev_night)
    assert close_spy.call_count == 0
    assert len(broker_paper.get_open_positions()) == 1

    # При открытии сессии SWI20 в 08:30 UTC позиция корректно закрывается по TIME_EXIT
    ev_open = tm_paper.tick(now_utc=t_swi_next_open)
    closed_evs = [e for e in ev_open if e["type"] == "POSITION_CLOSED"]
    assert len(closed_evs) == 1
    assert closed_evs[0]["data"]["exit_reason"] == "TIME_EXIT"
    assert close_spy.call_count == 1
    assert len(broker_paper.get_open_positions()) == 0

    # ------------------------------------------------------------------
    # 2b. Обработка 10018 MARKET_CLOSED в MT5Broker + TradeManager cooldown:
    #     нет ORDER_ERROR, нет повторных order_send на каждом тике до
    #     истечения cooldown, затем корректное закрытие при открытии рынка
    # ------------------------------------------------------------------
    fake_mt5 = _make_fake_mt5_for_close(retcode_seq=[10018, 10009])
    db_mt5 = TradeDatabase(db_path=tmp_path / "mt5_t24.db", initial_balance=10000.0)
    db_mt5.create_position(
        order_id=None,
        ticker="CA60",
        symbol="CA60",
        direction="LONG",
        entry_price=1500.0,
        initial_sl=1480.0,
        take_profit=1540.0,
        lot_size=0.1,
        risk_amount=100.0,
        risk_pips=20.0,
        spread_pips=1.5,
        opened_at_utc=datetime(2026, 5, 11, 14, 0, tzinfo=timezone.utc),
        meta={"mt5_ticket": 777001, "mt5_position_identifier": 777001, "broker_symbol": "CA60"},
    )

    monkeypatch.setattr("mt5_broker.get_mt5_module", lambda **kw: fake_mt5)
    monkeypatch.setattr(MT5Broker, "connect", lambda self: True)
    mt5_broker = MT5Broker(db=db_mt5, allow_live=False)
    monkeypatch.setattr(mt5_broker, "_mt5", fake_mt5)
    monkeypatch.setattr(mt5_broker, "_connected", True)
    monkeypatch.setattr(mt5_broker, "_bound_account", (123456, "Demo-Server", 0))
    monkeypatch.setattr(mt5_broker, "_symbol_map", {"CA60": "CA60"})
    monkeypatch.setattr(mt5_broker, "reconcile_state", lambda now_utc=None: [])
    monkeypatch.setattr(
        mt5_broker,
        "get_quotes",
        lambda tickers: {
            "CA60": {"bid": 1510.0, "ask": 1511.5, "mid": 1510.75, "high": 1512.0, "low": 1508.0}
        },
    )

    tm_mt5 = TradeManager(
        broker=mt5_broker,
        risk_manager=RiskManager(),
        max_hold_hours=6.0,
    )

    # Тик в 15:00 UTC (дневная сессия CA60 открыта по расписанию, но брокер вернул 10018 MARKET_CLOSED)
    t_1500 = datetime(2026, 5, 13, 15, 0, tzinfo=timezone.utc)
    ev_10018 = tm_mt5.tick(now_utc=t_1500)
    assert not any(e["type"] == "ORDER_ERROR" for e in ev_10018), f"10018 не должен порождать ORDER_ERROR: {ev_10018}"
    assert fake_mt5._calls["order_send"] == 1
    assert len(mt5_broker.get_open_positions()) == 1

    # Следующие тики в пределах cooldown (+1 мин, +2 мин) НЕ дёргают order_send повторно и НЕ спамят ORDER_ERROR
    for dt_cd in (t_1500 + timedelta(minutes=1), t_1500 + timedelta(minutes=2)):
        ev_cd = tm_mt5.tick(now_utc=dt_cd)
        assert not any(e["type"] == "ORDER_ERROR" for e in ev_cd)
        assert not any(e["type"] == "POSITION_CLOSED" for e in ev_cd)
    assert fake_mt5._calls["order_send"] == 1, "В пределах cooldown не должно быть повторных order_send"

    # После истечения cooldown (+6 мин) рынок открыт -> order_send возвращает 10009 DONE -> позиция закрыта
    ev_after = tm_mt5.tick(now_utc=t_1500 + timedelta(minutes=6))
    assert not any(e["type"] == "ORDER_ERROR" for e in ev_after)
    closed_mt5 = [e for e in ev_after if e["type"] == "POSITION_CLOSED"]
    assert len(closed_mt5) == 1
    assert closed_mt5[0]["data"]["exit_reason"] == "TIME_EXIT"
    assert fake_mt5._calls["order_send"] == 2
    assert len(mt5_broker.get_open_positions()) == 0

    # ------------------------------------------------------------------
    # 2c. Отложенная отмена EXPIRED_TTL на закрытой ночной сессии CA60
    # ------------------------------------------------------------------
    db_ttl = TradeDatabase(db_path=tmp_path / "ttl_t24.db", initial_balance=10000.0)
    broker_ttl = PaperBroker(db=db_ttl)
    broker_ttl.place_limit_order(
        ticker="CA60",
        symbol="CA60",
        direction="LONG",
        limit_price=1490.0,
        stop_loss=1470.0,
        take_profit=1530.0,
        lot_size=0.1,
        risk_amount=100.0,
        risk_pips=20.0,
        spread_pips=1.5,
        expires_at_utc=datetime(2026, 5, 12, 18, 0, tzinfo=timezone.utc),
        now_utc=datetime(2026, 5, 12, 14, 0, tzinfo=timezone.utc),
        meta={"signal_market_price": 1495.0},
    )
    monkeypatch.setattr(
        broker_ttl,
        "get_quotes",
        lambda tickers: {
            "CA60": {"bid": 1496.0, "ask": 1497.5, "mid": 1496.75, "high": 1498.0, "low": 1495.0}
        },
    )
    cancel_spy = MagicMock(wraps=broker_ttl.cancel_order)
    monkeypatch.setattr(broker_ttl, "cancel_order", cancel_spy)
    tm_ttl = TradeManager(broker=broker_ttl, risk_manager=RiskManager(), limit_order_ttl_hours=4.0)

    # Ночью в 02:00 UTC TTL уже истёк (14:00..20:00 = 6ч >= 4ч), но рынок CA60 закрыт -> отмена отложена
    ev_ttl_night = tm_ttl.tick(now_utc=datetime(2026, 5, 13, 2, 0, tzinfo=timezone.utc))
    assert not any(e["type"] in ("ORDER_ERROR", "ORDER_CANCELLED") for e in ev_ttl_night)
    assert cancel_spy.call_count == 0
    assert len(broker_ttl.get_pending_orders()) == 1

    # При открытии сессии CA60 в 14:00 UTC лимитка корректно отменяется по EXPIRED_TTL
    ev_ttl_open = tm_ttl.tick(now_utc=datetime(2026, 5, 13, 14, 0, tzinfo=timezone.utc))
    assert any(e["type"] == "ORDER_CANCELLED" and e["data"]["reason"] == "EXPIRED_TTL" for e in ev_ttl_open)
    assert cancel_spy.call_count == 1
    assert len(broker_ttl.get_pending_orders()) == 0
