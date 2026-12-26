"""
TDD-тесты единой таблицы брокерских алиасов (Pepperstone + FxPro):
1. Прямой резолв всех 20 алиасов в MT5Broker и DataProvider (без дублирования словарей).
2. Защита от опасных тикеров (GOLDoz/GOLDgr/GOLD365, SILVER365, NDX365, фьючерсы *_H27,
   форварды/перпы *-F/*-PERP и отключённые символы с trade_mode=0).
3. Обратная нормализация (strip_broker_suffix -> classify_asset_class, get_pip_size,
   SPREAD_PIPS, торговые сессии и MT5Broker.reconcile_state()).
"""

from datetime import datetime, timezone
import threading
from types import SimpleNamespace

import pytest

import market_regime
from data_provider import DataProvider
from mt5_broker import MT5Broker
from storage import TradeDatabase


EXPECTED_ALIAS_SPECS = {
    # Индексы (14)
    "USTEC": ("NAS100", "#USNDAQ100"),
    "DE40": ("GER40", "#Germany40"),
    "ESP35": ("SPA35", "#Spain35"),
    "US500": ("#USSPX500",),
    "US30": ("#US30",),
    "US2000": ("#US2000",),
    "UK100": ("#UK100",),
    "EUSTX50": ("#Euro50",),
    "FRA40": ("#France40",),
    "JPN225": ("#Japan225",),
    "HK50": ("#HongKong50",),
    "AUS200": ("#AUS200",),
    "SWI20": ("#Swiss20",),
    "NETH25": ("#Holland25",),
    # Металлы (6)
    "XAUUSD": ("GOLD",),
    "XAUEUR": ("GOLDEURO",),
    "XAGUSD": ("SILVER",),
    "XAGEUR": ("SILVEREURO",),
    "XPTUSD": ("PLATINUM",),
    "XPDUSD": ("PALLADIUM",),
}


class _FakeMT5:
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_CONTEST = 1
    ACCOUNT_TRADE_MODE_REAL = 2
    SYMBOL_TRADE_MODE_DISABLED = 0
    SYMBOL_TRADE_MODE_LONGONLY = 1
    SYMBOL_TRADE_MODE_SHORTONLY = 2
    SYMBOL_TRADE_MODE_CLOSEONLY = 3
    SYMBOL_TRADE_MODE_FULL = 4
    POSITION_TYPE_BUY = 0
    POSITION_TYPE_SELL = 1
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    ORDER_TYPE_BUY_LIMIT = 2
    ORDER_TYPE_SELL_LIMIT = 3
    ORDER_TYPE_BUY_STOP = 4
    ORDER_TYPE_SELL_STOP = 5
    ORDER_TYPE_BUY_STOP_LIMIT = 6
    ORDER_TYPE_SELL_STOP_LIMIT = 7

    def __init__(self, symbols_spec, login=61660044, server="Test-Demo", positions=None):
        """
        symbols_spec: list of (name, trade_mode) tuples
        """
        self._symbols = {}
        for name, mode in symbols_spec:
            self._symbols[name] = SimpleNamespace(
                name=name,
                trade_mode=int(mode),
                visible=True,
                digits=2,
                point=0.01,
                trade_tick_size=0.01,
                trade_tick_value=1.0,
                trade_tick_value_loss=1.0,
                trade_contract_size=100.0,
                volume_min=0.01,
                volume_max=100.0,
                volume_step=0.01,
            )
        self._login = login
        self._server = server
        self._positions = list(positions or [])
        self._orders = []
        self.selected = []

    def initialize(self, **kwargs):
        return True

    def shutdown(self):
        return True

    def last_error(self):
        return (1, "Success")

    def terminal_info(self):
        return SimpleNamespace(connected=True, trade_allowed=True)

    def account_info(self):
        return SimpleNamespace(
            login=self._login,
            server=self._server,
            trade_mode=self.ACCOUNT_TRADE_MODE_DEMO,
            currency="USD",
            balance=10000.0,
            equity=10000.0,
            leverage=200,
            company="Test Broker",
        )

    def symbols_get(self):
        return list(self._symbols.values())

    def symbol_info(self, name):
        return self._symbols.get(name)

    def symbol_select(self, name, enable=True):
        if name in self._symbols:
            self._symbols[name].visible = bool(enable)
            self.selected.append(name)
            return True
        return False

    def symbol_info_tick(self, name):
        if name in self._symbols:
            return SimpleNamespace(bid=100.0, ask=100.1, time=int(datetime.now(timezone.utc).timestamp()))
        return None

    def positions_get(self):
        return list(self._positions)

    def orders_get(self):
        return list(self._orders)

    def history_deals_get(self, *args, **kwargs):
        return []

    def history_orders_get(self, *args, **kwargs):
        return []

    def order_calc_profit(self, order_type, symbol, volume, price_open, price_close):
        diff = (price_close - price_open) if order_type == self.ORDER_TYPE_BUY else (price_open - price_close)
        return float(diff * 100.0 * volume)


def _make_broker(fake_mt5, tmp_path):
    db = TradeDatabase(str(tmp_path / "alias_test.db"))
    broker = object.__new__(MT5Broker)
    broker.db = db
    broker.bridge_host = "mock-bridge"
    broker.bridge_port = 18812
    broker.allow_live = False
    broker.dual_demo = True
    broker.login = fake_mt5._login
    broker.password = None
    broker.server = fake_mt5._server
    broker.magic_number = 20261201
    broker._ipc_lock = threading.RLock()
    broker._mt5 = fake_mt5
    broker._symbol_map = {}
    broker._all_broker_symbols = []
    broker._connected = True
    broker._bound_account = (fake_mt5._login, fake_mt5._server, fake_mt5.ACCOUNT_TRADE_MODE_DEMO)
    broker._server_utc_offset_hours = 0.0
    broker.last_reconcile_ok = True
    broker.last_reconcile_error = None
    broker.last_cancel_retcode = None
    broker._cached_unrealized_pnl_by_pos_id = {}
    broker._cached_unrealized_pnl_by_ident = {}
    broker._cached_unrealized_pnl_by_ticket = {}
    broker._build_symbol_cache()
    return broker


def _make_standalone_data_provider():
    return DataProvider(source="mt5", mt5_broker=None)


def test_single_source_of_truth_aliases_definition():
    assert hasattr(market_regime, "BROKER_SYMBOL_ALIASES")
    assert hasattr(market_regime, "BROKER_ALIAS_TO_CANONICAL")
    for canon, expected_aliases in EXPECTED_ALIAS_SPECS.items():
        assert canon in market_regime.BROKER_SYMBOL_ALIASES
        assert tuple(market_regime.BROKER_SYMBOL_ALIASES[canon]) == expected_aliases
        for alias in expected_aliases:
            assert market_regime.BROKER_ALIAS_TO_CANONICAL[alias.upper()] == canon


def test_resolve_all_pepperstone_and_fxpro_aliases_in_broker_and_data_provider(tmp_path):
    # 1. Pepperstone mock catalog
    pepper_syms = [
        ("EURUSD", 4),
        ("XAUUSD", 4),
        ("USDHKD", 0),  # SYMBOL_TRADE_MODE_DISABLED — не должен резолвиться
        ("NAS100", 4),
        ("NAS100-F", 4),
        ("NAS100-PERP", 4),
        ("GER40", 4),
        ("GER40-F", 4),
        ("SPA35", 4),
        ("US500", 4),
        ("GOLD-PERP", 4),
    ]
    pepper_mt5 = _FakeMT5(pepper_syms, login=61660044, server="Pepperstone-Demo")
    pepper_broker = _make_broker(pepper_mt5, tmp_path / "pepper")
    pepper_dp = _make_standalone_data_provider()

    pepper_expected = {
        "EURUSD=X": "EURUSD",
        "XAUUSD": "XAUUSD",
        "USTEC": "NAS100",
        "DE40": "GER40",
        "ESP35": "SPA35",
        "US500": "US500",
        "USDHKD=X": None,
    }
    for canonical, expected in pepper_expected.items():
        assert pepper_broker.resolve_symbol(canonical) == expected
        assert pepper_dp._resolve_mt5_symbol(pepper_mt5, canonical) == expected

    # 2. FxPro mock catalog (все 20 алиасов + опасные шумовые символы)
    fxpro_syms = [
        ("EURUSD", 4),
        ("GOLD365", 4),
        ("GOLDgr", 4),
        ("GOLDoz", 4),
        ("GOLD", 4),
        ("GOLDEURO", 4),
        ("SILVER365", 4),
        ("SILVER", 4),
        ("SILVEREURO", 4),
        ("PLATINUM", 4),
        ("PALLADIUM", 4),
        ("#US500_H27", 4),
        ("#USSPX500", 4),
        ("NDX365", 4),
        ("#US100_H27", 4),
        ("#USNDAQ100", 4),
        ("#DJ30_H27", 4),
        ("#US30", 4),
        ("#US2000_H27", 4),
        ("#US2000", 4),
        ("#GER40_H27", 4),
        ("#Germany40", 4),
        ("#UK100_H27", 4),
        ("#UK100", 4),
        ("#EUR50_H27", 4),
        ("#Euro50", 4),
        ("#FRA40_H27", 4),
        ("#France40", 4),
        ("#Spain35", 4),
        ("#JP225_H27", 4),
        ("#Japan225", 4),
        ("#HongKong50", 4),
        ("#AUS200", 4),
        ("#SWI20_H27", 4),
        ("#Swiss20", 4),
        ("#Holland25", 4),
    ]
    fxpro_mt5 = _FakeMT5(fxpro_syms, login=592479557, server="FxPro-MT5 Demo")
    fxpro_broker = _make_broker(fxpro_mt5, tmp_path / "fxpro")
    fxpro_dp = _make_standalone_data_provider()

    fxpro_expected = {
        "EURUSD=X": "EURUSD",
        "XAUUSD": "GOLD",
        "XAUEUR": "GOLDEURO",
        "XAGUSD": "SILVER",
        "XAGEUR": "SILVEREURO",
        "XPTUSD": "PLATINUM",
        "XPDUSD": "PALLADIUM",
        "US500": "#USSPX500",
        "USTEC": "#USNDAQ100",
        "US30": "#US30",
        "US2000": "#US2000",
        "DE40": "#Germany40",
        "UK100": "#UK100",
        "EUSTX50": "#Euro50",
        "FRA40": "#France40",
        "ESP35": "#Spain35",
        "JPN225": "#Japan225",
        "HK50": "#HongKong50",
        "AUS200": "#AUS200",
        "SWI20": "#Swiss20",
        "NETH25": "#Holland25",
    }
    for canonical, expected in fxpro_expected.items():
        assert fxpro_broker.resolve_symbol(canonical) == expected
        assert fxpro_dp._resolve_mt5_symbol(fxpro_mt5, canonical) == expected


def test_dangerous_and_disabled_tickers_are_never_matched(tmp_path):
    # Каталог ТОЛЬКО из опасных / фьючерсных / выходных / отключённых символов (без целевых спотов)
    dangerous_syms = [
        ("GOLDoz", 4),
        ("GOLDgr", 4),
        ("GOLD365", 4),
        ("GOLD-PERP", 4),
        ("SILVER365", 4),
        ("SILVER-PERP", 4),
        ("NDX365", 4),
        ("#US100_H27", 4),
        ("NAS100-F", 4),
        ("NAS100-PERP", 4),
        ("#GER40_H27", 4),
        ("GER40-F", 4),
        ("#US500_H27", 4),
        ("USDHKD", 0),       # отключённый Forex
        ("GOLD", 0),         # отключённый алиас
        ("#Germany40", 0),   # отключённый алиас
    ]
    fake_mt5 = _FakeMT5(dangerous_syms)
    broker = _make_broker(fake_mt5, tmp_path)
    dp = _make_standalone_data_provider()

    for canonical in ("XAUUSD", "XAGUSD", "USTEC", "DE40", "US500", "USDHKD=X"):
        assert broker.resolve_symbol(canonical) is None, f"MT5Broker falsely matched {canonical}"
        assert dp._resolve_mt5_symbol(fake_mt5, canonical) is None, f"DataProvider falsely matched {canonical}"


def test_canonical_exact_match_has_priority_and_disabled_canonical_falls_back_to_alias(tmp_path):
    syms = [
        ("XAUUSD", 4),
        ("GOLD", 4),
        ("DE40", 0),        # канонический отключён -> должен взять GER40
        ("GER40", 4),
        ("USTEC", 0),       # канонический отключён, первый алиас отключён -> должен взять #USNDAQ100
        ("NAS100", 0),
        ("#USNDAQ100", 4),
    ]
    fake_mt5 = _FakeMT5(syms)
    broker = _make_broker(fake_mt5, tmp_path)
    dp = _make_standalone_data_provider()

    assert broker.resolve_symbol("XAUUSD") == "XAUUSD"
    assert dp._resolve_mt5_symbol(fake_mt5, "XAUUSD") == "XAUUSD"

    assert broker.resolve_symbol("DE40") == "GER40"
    assert dp._resolve_mt5_symbol(fake_mt5, "DE40") == "GER40"

    assert broker.resolve_symbol("USTEC") == "#USNDAQ100"
    assert dp._resolve_mt5_symbol(fake_mt5, "USTEC") == "#USNDAQ100"


def test_reverse_normalization_asset_class_pip_size_spreads_and_sessions():
    # 1. Все 20 алиасов + суффиксы (.a / .r) -> канонический тикер
    cases = [
        ("GOLD", "XAUUSD", "METAL", 0.1),
        ("GOLD.a", "XAUUSD", "METAL", 0.1),
        ("gold", "XAUUSD", "METAL", 0.1),
        ("GOLDEURO", "XAUEUR", "METAL", 0.1),
        ("SILVER", "XAGUSD", "METAL", 0.01),
        ("SILVER.r", "XAGUSD", "METAL", 0.01),
        ("SILVEREURO", "XAGEUR", "METAL", 0.01),
        ("PLATINUM", "XPTUSD", "METAL", 0.1),
        ("PALLADIUM", "XPDUSD", "METAL", 0.1),
        ("NAS100", "USTEC", "INDEX", 1.0),
        ("#USNDAQ100", "USTEC", "INDEX", 1.0),
        ("GER40", "DE40", "INDEX", 1.0),
        ("GER40.r", "DE40", "INDEX", 1.0),
        ("#Germany40", "DE40", "INDEX", 1.0),
        ("#Germany40.r", "DE40", "INDEX", 1.0),
        ("SPA35", "ESP35", "INDEX", 1.0),
        ("#Spain35", "ESP35", "INDEX", 1.0),
        ("#USSPX500", "US500", "INDEX", 1.0),
        ("#US30", "US30", "INDEX", 1.0),
        ("#US2000", "US2000", "INDEX", 1.0),
        ("#UK100", "UK100", "INDEX", 1.0),
        ("#Euro50", "EUSTX50", "INDEX", 1.0),
        ("#France40", "FRA40", "INDEX", 1.0),
        ("#Japan225", "JPN225", "INDEX", 1.0),
        ("#HongKong50", "HK50", "INDEX", 1.0),
        ("#AUS200", "AUS200", "INDEX", 1.0),
        ("#Swiss20", "SWI20", "INDEX", 1.0),
        ("#Holland25", "NETH25", "INDEX", 1.0),
    ]
    for raw, canon, expected_class, expected_pip in cases:
        assert market_regime.strip_broker_suffix(raw) == canon, f"strip_broker_suffix({raw!r})"
        assert market_regime.classify_asset_class(raw) == expected_class, f"classify_asset_class({raw!r})"
        assert DataProvider.get_pip_size(raw) == expected_pip, f"get_pip_size({raw!r})"
        assert market_regime.get_spread_pips(raw) == market_regime.get_spread_pips(canon)

    # 2. Опасные не-спотовые тикеры НЕ должны ложно нормализоваться в спотовый канон
    assert market_regime.strip_broker_suffix("GOLDoz") != "XAUUSD"
    assert market_regime.strip_broker_suffix("GOLDgr") != "XAUUSD"
    assert market_regime.strip_broker_suffix("GOLD365") != "XAUUSD"
    assert market_regime.strip_broker_suffix("SILVER365") != "XAGUSD"
    assert market_regime.strip_broker_suffix("NDX365") != "USTEC"
    assert market_regime.strip_broker_suffix("#US100_H27") != "USTEC"
    assert market_regime.strip_broker_suffix("#GER40_H27") != "DE40"

    # 3. Торговые сессии для не-круглосуточных индексов (ESP35, SWI20, NETH25) работают через брокерские алиасы
    # Зима (декабрь): EU сессия 08:00-20:00 (ESP35) / 08:00-21:00 (SWI20, NETH25) UTC
    open_dt = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)   # среда 12:00 UTC -> открыто
    closed_dt = datetime(2026, 12, 16, 3, 0, tzinfo=timezone.utc)  # среда 03:00 UTC -> закрыто
    for broker_sym in ("SPA35", "#Spain35", "#Swiss20", "#Holland25"):
        assert market_regime.is_instrument_session_open(broker_sym, open_dt) is True
        assert market_regime.is_instrument_session_open(broker_sym, closed_dt) is False


def test_reconcile_state_matches_and_recovers_aliased_broker_positions(tmp_path):
    now = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    open_ts = int(now.timestamp()) - 3600

    # Живые позиции на FxPro с брокерскими именами GOLD и #Germany40
    live_pos_gold = SimpleNamespace(
        ticket=9001,
        identifier=9001,
        magic=20261201,
        symbol="GOLD",
        type=0,  # BUY
        volume=0.10,
        price_open=3638.0,
        price_current=3640.0,
        sl=3630.0,
        tp=3660.0,
        profit=20.0,
        swap=0.0,
        commission=0.0,
        time=open_ts,
    )
    live_pos_ger = SimpleNamespace(
        ticket=9002,
        identifier=9002,
        magic=20261201,
        symbol="#Germany40",
        type=1,  # SELL
        volume=0.50,
        price_open=26400.0,
        price_current=26390.0,
        sl=26450.0,
        tp=26250.0,
        profit=5.0,
        swap=0.0,
        commission=0.0,
        time=open_ts,
    )

    fake_mt5 = _FakeMT5(
        [("GOLD", 4), ("#Germany40", 4)],
        login=592479557,
        server="FxPro-MT5 Demo",
        positions=[live_pos_gold, live_pos_ger],
    )
    broker = _make_broker(fake_mt5, tmp_path)

    # 1. XAUUSD уже есть в БД как OPEN с тикетом 9001 -> не должен дублироваться или закрываться
    broker.db.create_position(
        order_id=None,
        ticker="XAUUSD",
        symbol="XAU/USD",
        direction="LONG",
        entry_price=3638.0,
        initial_sl=3630.0,
        take_profit=3660.0,
        lot_size=0.10,
        risk_amount=80.0,
        risk_pips=80.0,
        status="OPEN",
        meta={"mt5_ticket": 9001, "mt5_position_identifier": 9001, "broker_symbol": "GOLD"},
    )

    # 2. #Germany40 отсутствует в БД -> должен восстановиться как сиротская позиция с каноническим DE40
    broker.reconcile_state(now_utc=now)
    assert broker.last_reconcile_ok is True

    open_positions = broker.db.get_open_positions()
    by_ticker = {p["ticker"]: p for p in open_positions}
    assert set(by_ticker.keys()) == {"XAUUSD", "DE40"}
    assert len(open_positions) == 2
    assert by_ticker["DE40"]["direction"] == "SHORT"
    assert by_ticker["DE40"]["risk_pips"] == pytest.approx(50.0, abs=0.1)
    assert (by_ticker["DE40"].get("meta") or {}).get("recovered_orphan") is True
    assert (by_ticker["DE40"].get("meta") or {}).get("broker_symbol") == "#Germany40"
