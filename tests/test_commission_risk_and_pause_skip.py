import logging
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pandas as pd
import pytest

import config
import market_regime
import mt5_broker
import scheduler
from risk_manager import RiskManager
from scheduler import AccountProfile, AutonomousRunner
from storage import TradeDatabase


# ---------------------------------------------------------------------------
# 1. Asset-class commission lookup tests
# ---------------------------------------------------------------------------


def test_commission_per_lot_by_asset_class(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "COMMISSION_PER_LOT_FX_USD", 7.0)
    monkeypatch.setattr(config, "COMMISSION_PER_LOT_METAL_USD", 7.0)
    monkeypatch.setattr(config, "COMMISSION_PER_LOT_INDEX_USD", 0.0)

    # FX (Majors, Exotics, Crosses + broker suffixes) -> $7.0/lot
    assert config.get_round_trip_commission_per_lot_usd("EURUSD") == pytest.approx(7.0)
    assert config.get_round_trip_commission_per_lot_usd("EURUSD=X") == pytest.approx(7.0)
    assert config.get_round_trip_commission_per_lot_usd("NZDUSD") == pytest.approx(7.0)
    assert config.get_round_trip_commission_per_lot_usd("NZDUSD.r") == pytest.approx(7.0)
    assert config.get_round_trip_commission_per_lot_usd("USDSEK=X") == pytest.approx(7.0)
    assert config.get_round_trip_commission_per_lot_usd("EURGBP=X") == pytest.approx(7.0)

    # Metals -> $7.0/lot
    assert config.get_round_trip_commission_per_lot_usd("XAUUSD") == pytest.approx(7.0)
    assert config.get_round_trip_commission_per_lot_usd("GOLD") == pytest.approx(7.0)
    assert config.get_round_trip_commission_per_lot_usd("XAGUSD") == pytest.approx(7.0)

    # Indices -> $0.0/lot
    assert config.get_round_trip_commission_per_lot_usd("US500") == pytest.approx(0.0)
    assert config.get_round_trip_commission_per_lot_usd("#USSPX500") == pytest.approx(0.0)
    assert config.get_round_trip_commission_per_lot_usd("DE40") == pytest.approx(0.0)
    assert config.get_round_trip_commission_per_lot_usd("GER40") == pytest.approx(0.0)

    # Profile-level disable -> $0.0/lot
    assert config.get_round_trip_commission_per_lot_usd("EURUSD", enabled=False) == pytest.approx(0.0)
    assert config.get_round_trip_commission_per_lot_usd("XAUUSD", enabled=False) == pytest.approx(0.0)

    # Negative / zero / empty / unknown class -> $0.0/lot
    assert config.get_round_trip_commission_per_lot_usd("") == pytest.approx(0.0)
    monkeypatch.setattr(config, "COMMISSION_PER_LOT_FX_USD", -5.0)
    assert config.get_round_trip_commission_per_lot_usd("EURUSD") == pytest.approx(0.0)
    monkeypatch.setattr(config, "COMMISSION_PER_LOT_FX_USD", 0.0)
    assert config.get_round_trip_commission_per_lot_usd("NZDUSD") == pytest.approx(0.0)

    monkeypatch.setattr(market_regime, "classify_asset_class", lambda _sym: "UNKNOWN_CLASS")
    assert config.get_round_trip_commission_per_lot_usd("CUSTOM") == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 2. Sizing & MT5 pre-send revalidation with commission (31.12 NZD/USD case)
# ---------------------------------------------------------------------------


class _FakeMT5Commission:
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_CONTEST = 1
    ACCOUNT_TRADE_MODE_REAL = 2

    SYMBOL_TRADE_MODE_DISABLED = 0
    SYMBOL_TRADE_MODE_FULL = 4

    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    ORDER_TYPE_BUY_LIMIT = 2
    ORDER_TYPE_SELL_LIMIT = 3

    POSITION_TYPE_BUY = 0
    POSITION_TYPE_SELL = 1

    ORDER_FILLING_FOK = 0
    ORDER_FILLING_IOC = 1
    ORDER_FILLING_RETURN = 2
    ORDER_TIME_GTC = 0
    ORDER_TIME_SPECIFIED = 2
    SYMBOL_EXPIRATION_SPECIFIED = 4

    TRADE_ACTION_DEAL = 1
    TRADE_ACTION_PENDING = 5
    TRADE_ACTION_SLTP = 6
    TRADE_ACTION_REMOVE = 8

    TRADE_RETCODE_PLACED = 10008
    TRADE_RETCODE_DONE = 10009
    TRADE_RETCODE_DONE_PARTIAL = 10010
    TRADE_RETCODE_INVALID_FILL = 10030
    TRADE_RETCODE_INVALID_ORDER = 10013

    def __init__(self, balance: float = 9970.50, symbols: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
        self.balance = balance
        self.symbols = symbols or {
            "NZDUSD": {
                "digits": 5,
                "point": 0.00001,
                "tick_size": 0.00001,
                "tick_value": 1.0,
                "tick_value_loss": 1.0,
                "contract_size": 100000.0,
                "volume_min": 0.01,
                "volume_max": 50.0,
                "volume_step": 0.01,
                "bid": 0.56495,
                "ask": 0.56500,
                "multiplier": 100000.0,
            },
            "US500": {
                "digits": 2,
                "point": 0.01,
                "tick_size": 0.01,
                "tick_value": 0.01,
                "tick_value_loss": 0.01,
                "contract_size": 1.0,
                "volume_min": 0.10,
                "volume_max": 50.0,
                "volume_step": 0.10,
                "bid": 5999.50,
                "ask": 6000.00,
                "multiplier": 1.0,
            },
        }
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
            login=666001,
            server="FxPro-MT5 Demo",
            company="FxPro",
            currency="USD",
            balance=self.balance,
            equity=self.balance,
            margin_free=self.balance * 20.0,
            leverage=100,
            trade_mode=self.ACCOUNT_TRADE_MODE_DEMO,
        )

    def symbols_get(self) -> List[SimpleNamespace]:
        return [SimpleNamespace(name=name) for name in self.symbols]

    def symbol_select(self, name: str, enable: bool) -> bool:
        return name in self.symbols

    def symbol_info(self, name: str) -> Optional[SimpleNamespace]:
        spec = self.symbols.get(name)
        if spec is None:
            return None
        return SimpleNamespace(
            name=name,
            digits=spec["digits"],
            point=spec["point"],
            trade_tick_size=spec["tick_size"],
            trade_tick_value=spec["tick_value"],
            trade_tick_value_loss=spec["tick_value_loss"],
            trade_contract_size=spec["contract_size"],
            volume_min=spec["volume_min"],
            volume_max=spec["volume_max"],
            volume_step=spec["volume_step"],
            filling_mode=2,
            trade_mode=self.SYMBOL_TRADE_MODE_FULL,
            trade_stops_level=0,
            trade_freeze_level=0,
            expiration_mode=self.SYMBOL_EXPIRATION_SPECIFIED,
        )

    def symbol_info_tick(self, name: str) -> Optional[SimpleNamespace]:
        spec = self.symbols.get(name)
        if spec is None:
            return None
        return SimpleNamespace(bid=spec["bid"], ask=spec["ask"], time=int(time.time()))

    def order_calc_margin(self, order_type: int, symbol: str, volume: float, price: float) -> float:
        return 10.0 * volume

    def order_calc_profit(
        self,
        action: int,
        symbol: str,
        volume: float,
        price_open: float,
        price_close: float,
    ) -> Optional[float]:
        spec = self.symbols.get(symbol)
        if spec is None:
            return None
        sign = 1.0 if action == self.ORDER_TYPE_BUY else -1.0
        return (price_close - price_open) * sign * spec["multiplier"] * volume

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


def _make_mt5_broker(
    monkeypatch: pytest.MonkeyPatch,
    fake_mt5: _FakeMT5Commission,
    commission_enabled: bool = True,
) -> mt5_broker.MT5Broker:
    monkeypatch.setattr(mt5_broker, "get_mt5_module", lambda **kwargs: fake_mt5)
    monkeypatch.setattr(mt5_broker, "is_mt5_bridge_mode", lambda **kwargs: False)
    db = TradeDatabase(db_path=":memory:", initial_balance=fake_mt5.balance)
    return mt5_broker.MT5Broker(
        db=db,
        allow_live=False,
        dual_demo=False,
        commission_enabled=commission_enabled,
    )


def test_nzdusd_case_risk_manager_and_mt5_revalidation_include_commission(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    Кейс 31.12 NZD/USD:
    - Бюджет риска 2% = $199.41 (balance = $9,970.50), SL = 7.3p ($73/лот), comm = $7/лот -> $80/лот.
    - RiskManager и MT5Broker._revalidate_market_attempt_locked() выдают 2.49 лота
      ($181.77 + $17.43 = $199.20 <= $199.41), а НЕ 2.73 лота ($218.41).
    - На US500 (индекс) комиссия $0 и объём не режется.
    """
    monkeypatch.setattr(config, "COMMISSION_PER_LOT_FX_USD", 7.0)
    monkeypatch.setattr(config, "COMMISSION_PER_LOT_METAL_USD", 7.0)
    monkeypatch.setattr(config, "COMMISSION_PER_LOT_INDEX_USD", 0.0)

    fake_mt5 = _FakeMT5Commission(balance=9970.50)
    broker = _make_mt5_broker(monkeypatch, fake_mt5, commission_enabled=True)
    rm = RiskManager(risk_per_trade_pct=2.0, max_total_open_risk_pct=4.0, commission_enabled=True)

    # 1. RiskManager (exact MT5 branch): NZDUSD LONG, entry=0.56500, SL=0.56427 (7.3p -> $73/lot + $7 comm = $80/lot)
    sizing_mt5 = rm.calculate_position_size(
        balance=9970.50,
        ticker="NZDUSD=X",
        entry_price=0.56500,
        sl_pips=7.3,
        symbol_specs=broker.get_symbol_risk_specs("NZDUSD=X"),
        direction="LONG",
        sl_price=0.56427,
        broker=broker,
    )
    assert sizing_mt5["lot_size"] == pytest.approx(2.49)
    assert sizing_mt5["lot_size"] <= 2.49
    assert sizing_mt5["estimated_commission"] == pytest.approx(17.43, abs=0.01)
    assert sizing_mt5["risk_amount"] == pytest.approx(199.20, abs=0.01)
    assert sizing_mt5["risk_amount"] <= 199.41

    # 2. RiskManager (non-MT5 branch): exact same 2.49 lots & $199.20 <= $199.41
    sizing_paper = rm.calculate_position_size(
        balance=9970.50,
        ticker="NZDUSD=X",
        entry_price=0.56500,
        sl_pips=7.3,
    )
    assert sizing_paper["lot_size"] == pytest.approx(2.49)
    assert sizing_paper["risk_amount"] == pytest.approx(199.20, abs=0.01)
    assert sizing_paper["risk_amount"] <= 199.41

    # 3. MT5Broker._revalidate_market_attempt_locked() with oversized 2.73 lots scales down to 2.49
    sym_info = fake_mt5.symbol_info("NZDUSD")
    with caplog.at_level(logging.INFO, logger="MT5Broker"):
        exec_px, vol, actual_risk, bid, ask = broker._revalidate_market_attempt_locked(
            sym="NZDUSD",
            sym_info=sym_info,
            order_type=fake_mt5.ORDER_TYPE_BUY,
            direction="LONG",
            sl_price=0.56427,
            tp_price=0.56700,
            max_vol=2.73,
            risk_budget=199.41,
            signal_entry_price=0.56500,
        )
    assert exec_px == pytest.approx(0.56500)
    assert vol == pytest.approx(2.49)
    assert actual_risk == pytest.approx(199.20, abs=0.01)
    assert actual_risk <= 199.41
    assert any("est_comm=$17.43" in rec.message and "price_loss=$181.77" in rec.message for rec in caplog.records)

    # 4. MT5Broker.place_market_order() stores actual_risk_usd including commission (consistent R-multiple)
    now = datetime(2026, 12, 31, 6, 1, tzinfo=timezone.utc)
    res_mkt = broker.place_market_order(
        ticker="NZDUSD=X",
        symbol="NZD/USD",
        direction="LONG",
        entry_price=0.56500,
        stop_loss=0.56427,
        take_profit=0.56700,
        lot_size=2.73,
        risk_amount=199.41,
        risk_pips=7.3,
        spread_pips=0.5,
        now_utc=now,
    )
    assert res_mkt["lot_size"] == pytest.approx(2.49)
    assert res_mkt["risk_amount"] == pytest.approx(199.20, abs=0.01)
    pos_row = broker.db.get_position(res_mkt["position_id"])
    assert pos_row is not None
    assert pos_row["meta"]["actual_risk_usd"] == pytest.approx(199.20, abs=0.01)
    assert pos_row["meta"]["estimated_commission_usd"] == pytest.approx(17.43, abs=0.01)

    # 5. MT5Broker.place_limit_order() (WAIT_PULLBACK) also enforces price_loss + comm <= budget
    res_lim = broker.place_limit_order(
        ticker="NZDUSD=X",
        symbol="NZD/USD",
        direction="LONG",
        limit_price=0.56480,
        stop_loss=0.56407,  # 7.3p SL -> $73/lot + $7/lot = $80/lot
        take_profit=0.56680,
        lot_size=2.73,
        risk_amount=199.41,
        risk_pips=7.3,
        spread_pips=0.5,
        expires_at_utc=now + timedelta(hours=4),
        now_utc=now,
    )
    assert res_lim["lot_size"] == pytest.approx(2.49)
    assert res_lim["risk_amount"] == pytest.approx(199.20, abs=0.01)
    assert fake_mt5.order_send_calls[-1]["volume"] == pytest.approx(2.49)

    # 6. Index US500: commission = $0.0/lot -> volume identical with and without commission_enabled
    rm_nocomm = RiskManager(risk_per_trade_pct=2.0, max_total_open_risk_pct=4.0, commission_enabled=False)
    us500_specs = broker.get_symbol_risk_specs("US500")
    sizing_idx_on = rm.calculate_position_size(
        balance=10000.0,
        ticker="US500",
        entry_price=6000.00,
        sl_pips=50.0,
        symbol_specs=us500_specs,
        direction="LONG",
        sl_price=5950.00,
        broker=broker,
    )
    sizing_idx_off = rm_nocomm.calculate_position_size(
        balance=10000.0,
        ticker="US500",
        entry_price=6000.00,
        sl_pips=50.0,
        symbol_specs=us500_specs,
        direction="LONG",
        sl_price=5950.00,
        broker=broker,
    )
    assert sizing_idx_on["lot_size"] == pytest.approx(4.0)
    assert sizing_idx_on["lot_size"] == sizing_idx_off["lot_size"]
    assert sizing_idx_on["risk_amount"] == sizing_idx_off["risk_amount"]
    assert sizing_idx_on["estimated_commission"] == pytest.approx(0.0)


def test_no_round_up_above_volume_min_when_commission_pushes_below_min(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Если после учёта комиссии расчётный объём оказывается меньше volume_min —
    сделка отклоняется (без округления вверх сверх бюджета риска).
    """
    monkeypatch.setattr(config, "COMMISSION_PER_LOT_FX_USD", 7.0)

    # Balance=$1,000, risk=1% -> budget=$10.00.
    # EURUSD SL=99.5p -> price_loss_per_lot=$995.0, comm_per_lot=$7.0 -> total=$1,002.0/lot.
    # Without commission: 10.0 / 995.0 = 0.01005 >= 0.01 (would pass).
    # With commission:    10.0 / 1002.0 = 0.00998 < 0.01 -> MUST REJECT (0.01 lot would cost $10.02 > $10.00)!
    fake_mt5 = _FakeMT5Commission(
        balance=1000.0,
        symbols={
            "EURUSD": {
                "digits": 5,
                "point": 0.00001,
                "tick_size": 0.00001,
                "tick_value": 1.0,
                "tick_value_loss": 1.0,
                "contract_size": 100000.0,
                "volume_min": 0.01,
                "volume_max": 50.0,
                "volume_step": 0.01,
                "bid": 1.10000,
                "ask": 1.10010,
                "multiplier": 100000.0,
            }
        },
    )
    broker = _make_mt5_broker(monkeypatch, fake_mt5, commission_enabled=True)
    rm_on = RiskManager(risk_per_trade_pct=1.0, max_total_open_risk_pct=2.0, commission_enabled=True)
    rm_off = RiskManager(risk_per_trade_pct=1.0, max_total_open_risk_pct=2.0, commission_enabled=False)

    # Sanity check: without commission, 0.01 lot fits ($9.95 <= $10.00)
    ok_nocomm = rm_off.calculate_position_size(
        balance=1000.0,
        ticker="EURUSD=X",
        entry_price=1.10010,
        sl_pips=99.5,
        symbol_specs=broker.get_symbol_risk_specs("EURUSD=X"),
        direction="LONG",
        sl_price=1.09015,
        broker=broker,
    )
    assert ok_nocomm["lot_size"] == pytest.approx(0.01)

    # With commission (MT5 exact branch): must reject with ValueError
    with pytest.raises(ValueError):
        rm_on.calculate_position_size(
            balance=1000.0,
            ticker="EURUSD=X",
            entry_price=1.10010,
            sl_pips=99.5,
            symbol_specs=broker.get_symbol_risk_specs("EURUSD=X"),
            direction="LONG",
            sl_price=1.09015,
            broker=broker,
        )

    # With commission (non-MT5 branch): must also reject (never round up to volume_min over budget)
    with pytest.raises(ValueError):
        rm_on.calculate_position_size(
            balance=1000.0,
            ticker="EURUSD=X",
            entry_price=1.10010,
            sl_pips=99.5,
        )

    # evaluate_trade_approval rejects cleanly
    approval = rm_on.evaluate_trade_approval(
        ticker="EURUSD=X",
        entry_price=1.10010,
        sl_pips=99.5,
        account_state=broker.get_account_info(),
        open_positions=[],
        pending_orders=[],
        symbol_specs=broker.get_symbol_risk_specs("EURUSD=X"),
        direction="LONG",
        sl_price=1.09015,
        broker=broker,
    )
    assert approval["approved"] is False
    assert approval["lot_size"] == 0.0

    # MT5Broker._revalidate_market_attempt_locked rejects BEFORE order_send
    with pytest.raises(mt5_broker._OrderPrecheckRejected):
        broker._revalidate_market_attempt_locked(
            sym="EURUSD",
            sym_info=fake_mt5.symbol_info("EURUSD"),
            order_type=fake_mt5.ORDER_TYPE_BUY,
            direction="LONG",
            sl_price=1.09015,
            tp_price=1.12000,
            max_vol=0.01,
            risk_budget=10.00,
            signal_entry_price=1.10010,
        )
    assert len(fake_mt5.order_send_calls) == 0


# ---------------------------------------------------------------------------
# 3. Skip OHLCV & Modal GPU in run_scan() when profiles are on /pause
# ---------------------------------------------------------------------------


def _sample_df(n: int = 10) -> pd.DataFrame:
    ts = pd.date_range("2026-12-31 00:00:00+00:00", periods=n, freq="h")
    return pd.DataFrame({
        "timestamps": ts,
        "open": [1.1000] * n,
        "high": [1.1010] * n,
        "low": [1.0990] * n,
        "close": [1.1005] * n,
    })


class _StubBroker:
    def __init__(self, server: str) -> None:
        self.server = server
        self._connected = True
        self.spread_calls: List[List[str]] = []

    def get_feed_group_key(self, default_server: str = "") -> str:
        srv = (self.server or default_server or "unknown").strip().lower()
        return f"{srv}|mode=0|tz=2"

    def collect_live_spreads_pips(self, symbols: List[str]) -> Dict[str, float]:
        self.spread_calls.append(list(symbols))
        return {str(s): 0.8 for s in symbols}


class _StubDataProvider:
    def __init__(self, source_name: str) -> None:
        self.source = source_name
        self.calls: List[tuple] = []

    def fetch_ohlcv(
        self,
        symbols: List[str],
        timeframe: str,
        lookback: int,
        drop_incomplete_bar: bool = True,
        enforce_freshness: bool = True,
    ) -> Dict[str, pd.DataFrame]:
        self.calls.append((timeframe, len(symbols)))
        return {"EURUSD=X": _sample_df()}


class _StubTradeManager:
    def __init__(self, db: TradeDatabase, paused: bool = False) -> None:
        self.db = db
        self._manual_paused = paused
        self.processed_batches: List[List[Dict[str, Any]]] = []
        if paused:
            db.update_account_state(is_paused=True, pause_reason="MANUAL: Пауза")

    def pause(self) -> None:
        self._manual_paused = True
        self.db.update_account_state(is_paused=True, pause_reason="MANUAL: Пауза")

    def resume(self) -> None:
        self._manual_paused = False
        self.db.update_account_state(is_paused=False, pause_reason=None)

    def process_ai_signals(self, signals: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        self.processed_batches.append(list(signals))
        return []


def _make_dual_runner_for_pause_test(
    tmp_path: Any,
    *,
    p1_paused: bool,
    p2_paused: bool,
    same_feed_group: bool = False,
) -> Dict[str, Any]:
    db1 = TradeDatabase(db_path=str(tmp_path / "demo_1pct.db"), initial_balance=10000.0)
    db2 = TradeDatabase(db_path=str(tmp_path / "demo_2pct.db"), initial_balance=10000.0)

    srv1 = "Pepperstone-Demo"
    srv2 = "Pepperstone-Demo" if same_feed_group else "FxPro-MT5 Demo"

    prof1 = AccountProfile(
        name="demo_1pct",
        label="DEMO 1%",
        risk_per_trade_pct=1.0,
        server=srv1,
        db_path=str(tmp_path / "demo_1pct.db"),
    )
    prof2 = AccountProfile(
        name="demo_2pct",
        label="DEMO 2%",
        risk_per_trade_pct=2.0,
        server=srv2,
        db_path=str(tmp_path / "demo_2pct.db"),
    )

    b1 = _StubBroker(srv1)
    b2 = _StubBroker(srv2)
    dp1 = _StubDataProvider("pepperstone")
    dp2 = _StubDataProvider("pepperstone" if same_feed_group else "fxpro")
    tm1 = _StubTradeManager(db1, paused=p1_paused)
    tm2 = _StubTradeManager(db2, paused=p2_paused)

    runner = AutonomousRunner(
        num_pairs=5,
        top_n=3,
        broker_type="mt5",
        modal_endpoint_url="https://example-scan.modal.run",
        dual_demo=True,
        account_profiles=[prof1, prof2],
    )
    runner._account_runtimes = [
        {
            "name": "demo_1pct",
            "label": "DEMO 1%",
            "risk_pct": 1.0,
            "profile": prof1,
            "db": db1,
            "broker": b1,
            "risk_manager": RiskManager(risk_per_trade_pct=1.0),
            "trade_manager": tm1,
            "status": "available",
            "available": True,
            "last_error": None,
            "last_tick_utc": None,
            "data_provider": dp1,
        },
        {
            "name": "demo_2pct",
            "label": "DEMO 2%",
            "risk_pct": 2.0,
            "profile": prof2,
            "db": db2,
            "broker": b2,
            "risk_manager": RiskManager(risk_per_trade_pct=2.0),
            "trade_manager": tm2,
            "status": "available",
            "available": True,
            "last_error": None,
            "last_tick_utc": None,
            "data_provider": dp2,
        },
    ]
    runner._telegram = SimpleNamespace(send_error_alert=lambda **kwargs: None, send_tech_message=lambda *a, **k: True)
    runner.live_state_path = str(tmp_path / ".live_state.json")
    runner.heartbeat_path = str(tmp_path / ".heartbeat")

    modal_calls: List[str] = []

    def _fake_post_modal(
        pairs_1h: Dict[str, pd.DataFrame],
        pairs_15m: Dict[str, pd.DataFrame],
        force_scan: bool = False,
        group_key: Optional[str] = None,
        spread_pips_map: Optional[Dict[str, float]] = None,
    ):
        modal_calls.append(str(group_key or ""))
        return (
            {
                "signals": [{"ticker": "EURUSD=X", "action": "LONG"}],
                "scanned_pairs_count": len(pairs_1h),
                "actionable_signals_count": 1,
                "waiting_signals_count": 0,
                "gpu": "L4",
            },
            0.25,
        )

    runner._post_modal_ohlcv = _fake_post_modal  # type: ignore[method-assign]
    return {
        "runner": runner,
        "db1": db1,
        "db2": db2,
        "b1": b1,
        "b2": b2,
        "dp1": dp1,
        "dp2": dp2,
        "tm1": tm1,
        "tm2": tm2,
        "modal_calls": modal_calls,
    }


def test_run_scan_skips_ohlcv_and_modal_when_all_profiles_paused_and_resumes_in_same_slot(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(config, "GROUP_SCANS_BY_BROKER", True)
    ctx = _make_dual_runner_for_pause_test(tmp_path, p1_paused=True, p2_paused=True)
    runner: AutonomousRunner = ctx["runner"]
    slot = "2026-12-31 06"

    with caplog.at_level(logging.INFO, logger="AutonomousScheduler"):
        r1 = runner.run_scan(force_scan=False, slot_key=slot)
        r2 = runner.run_scan(force_scan=False, slot_key=slot)
        r3 = runner.run_scan(force_scan=False, slot_key=slot)

    assert r1["skipped_paused"] is True
    assert r2["skipped_paused"] is True
    assert r3["skipped_paused"] is True

    # 0 OHLCV calls, 0 live spread calls, 0 Modal calls
    assert len(ctx["dp1"].calls) == 0
    assert len(ctx["dp2"].calls) == 0
    assert len(ctx["b1"].spread_calls) == 0
    assert len(ctx["b2"].spread_calls) == 0
    assert len(ctx["modal_calls"]) == 0

    # last_scan_slot NOT persisted and scan_runs NOT polluted
    assert ctx["db1"].get_state("last_scan_slot") is None
    assert ctx["db2"].get_state("last_scan_slot") is None
    assert runner.scheduler.last_scan_slot is None
    assert ctx["db1"].get_latest_scan_run() is None
    assert ctx["db2"].get_latest_scan_run() is None

    # Exactly 1 informative anti-spam log line across 3 calls in the same slot
    skip_logs = [
        rec.message for rec in caplog.records
        if "all active profiles are paused" in rec.message and slot in rec.message
    ]
    assert len(skip_logs) == 1
    assert "demo_1pct" in skip_logs[0] and "demo_2pct" in skip_logs[0]
    assert "0 OHLCV, 0 Modal calls" in skip_logs[0]

    # After /resume within the SAME 10-minute slot, scan runs normally for both profiles
    ctx["tm1"].resume()
    ctx["tm2"].resume()
    r4 = runner.run_scan(force_scan=False, slot_key=slot)
    assert r4.get("skipped_paused") is not True
    assert len(ctx["dp1"].calls) == 2  # 1h + 15m
    assert len(ctx["dp2"].calls) == 2  # 1h + 15m
    assert len(ctx["b1"].spread_calls) == 1
    assert len(ctx["b2"].spread_calls) == 1
    assert len(ctx["modal_calls"]) == 2
    assert ctx["db1"].get_state("last_scan_slot") == slot
    assert ctx["db2"].get_state("last_scan_slot") == slot
    assert runner.scheduler.last_scan_slot == slot


def test_run_scan_mixed_pause_different_feed_groups_calls_modal_once_only_for_active(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    demo_1pct (Pepperstone) на /pause, demo_2pct (FxPro) активен:
    - OHLCV, collect_live_spreads_pips и Modal вызываются ровно 1 раз (только для demo_2pct / FxPro).
    - На следующем вызове в том же слоте (demo_2pct уже отработал, остался только паузный demo_1pct)
      делается 0 вызовов OHLCV и 0 вызовов Modal.
    """
    monkeypatch.setattr(config, "GROUP_SCANS_BY_BROKER", True)
    ctx = _make_dual_runner_for_pause_test(tmp_path, p1_paused=True, p2_paused=False, same_feed_group=False)
    runner: AutonomousRunner = ctx["runner"]
    slot = "2026-12-31 08"

    res1 = runner.run_scan(force_scan=False, slot_key=slot)
    assert len(ctx["dp1"].calls) == 0
    assert len(ctx["b1"].spread_calls) == 0
    assert len(ctx["dp2"].calls) == 2  # 1h + 15m for FxPro
    assert len(ctx["b2"].spread_calls) == 1
    assert len(ctx["modal_calls"]) == 1
    assert "fxpro" in ctx["modal_calls"][0]
    assert len(ctx["tm1"].processed_batches) == 0
    assert len(ctx["tm2"].processed_batches) == 1
    assert ctx["db1"].get_state("last_scan_slot") is None
    assert ctx["db2"].get_state("last_scan_slot") == slot
    assert len(res1["completed_groups"]) == 1

    # Second call in the same slot: only demo_1pct is pending, and it's paused -> 0 new calls
    res2 = runner.run_scan(force_scan=False, slot_key=slot)
    assert res2["skipped_paused"] is True
    assert len(ctx["dp1"].calls) == 0
    assert len(ctx["dp2"].calls) == 2
    assert len(ctx["modal_calls"]) == 1


def test_run_scan_mixed_pause_same_feed_group_dispatches_only_to_active(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Внутри одной общей feed_group один профиль на паузе (demo_1pct), второй активен (demo_2pct):
    группа сканируется 1 раз, в process_ai_signals и last_scan_slot попадает только активный профиль.
    """
    monkeypatch.setattr(config, "GROUP_SCANS_BY_BROKER", True)
    ctx = _make_dual_runner_for_pause_test(tmp_path, p1_paused=True, p2_paused=False, same_feed_group=True)
    runner: AutonomousRunner = ctx["runner"]
    slot = "2026-12-31 08"

    runner.run_scan(force_scan=False, slot_key=slot)
    assert len(ctx["modal_calls"]) == 1
    assert len(ctx["tm1"].processed_batches) == 0
    assert len(ctx["tm2"].processed_batches) == 1
    assert ctx["db1"].get_state("last_scan_slot") is None
    assert ctx["db2"].get_state("last_scan_slot") == slot
