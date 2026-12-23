import contextlib
import importlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
import export_mt5_history as exporter


def _load_gpu_backtest(monkeypatch: pytest.MonkeyPatch) -> Any:
    try:
        import torch  # type: ignore
        if not hasattr(torch, "no_grad"):
            monkeypatch.setattr(torch, "no_grad", contextlib.nullcontext, raising=False)
    except ImportError:
        fake_torch = ModuleType("torch")
        fake_torch.no_grad = contextlib.nullcontext  # type: ignore[attr-defined]
        fake_model = ModuleType("model")
        fake_model.Kronos = object  # type: ignore[attr-defined]
        fake_model.KronosTokenizer = object  # type: ignore[attr-defined]
        fake_model.KronosPredictor = object  # type: ignore[attr-defined]
        fake_ensemble = ModuleType("ensemble")
        fake_ensemble.predict_ensemble = lambda *a, **kw: None  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "model", fake_model)
        monkeypatch.setitem(sys.modules, "ensemble", fake_ensemble)
    return importlib.import_module("gpu_backtest")


def _make_mt5_rates(
    start_dt_utc: datetime,
    n_bars: int,
    step_minutes: int,
    base_price: float,
    spread_points: int,
) -> np.ndarray:
    dtype = np.dtype(
        [
            ("time", np.int64),
            ("open", np.float64),
            ("high", np.float64),
            ("low", np.float64),
            ("close", np.float64),
            ("tick_volume", np.int64),
            ("spread", np.int32),
            ("real_volume", np.int64),
        ]
    )
    arr = np.zeros(n_bars, dtype=dtype)
    for i in range(n_bars):
        ts = int((start_dt_utc + timedelta(minutes=i * step_minutes)).timestamp())
        px = base_price + i * 0.0001
        arr[i] = (ts, px, px + 0.0020, px - 0.0020, px + 0.0005, 100, spread_points, 0)
    return arr


def test_exporter_preserves_raw_spread_and_backtest_uses_actual_costs(monkeypatch, tmp_path):
    """
    T26:
    1. Экспортер сохраняет колонку spread в CSV (1h и 15m) и записывает реальный
       EURTRY (187.5p) и DE40 (0.7p) с point, tick_size и spread_source в манифест
       без подмены на табличные значения.
    2. gpu_backtest.py не режет EURTRY 187.5p до 90.0p и не завышает DE40 0.7p до 1.5p;
       при наличии побарной колонки spread в CSV использует спред конкретного бара,
       а commission_r / swap_r_per_day точно отражаются в итоговом pnl_r.
    """
    gpu_backtest = _load_gpu_backtest(monkeypatch)

    # ------------------------------------------------------------------
    # Часть 1: export_mt5_history.py с фейковым MetaTrader5
    # ------------------------------------------------------------------
    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    n_1h = config.MACRO_LOOKBACK + 60
    n_15m = n_1h * 4
    start_1h = now_utc - timedelta(hours=n_1h + 2)
    start_15m = now_utc - timedelta(minutes=n_15m * 15 + 120)

    # EURTRY: pip_size=0.0001, point=0.00001, spread=1875 pts -> 187.5p
    # DE40:   pip_size=1.0,    point=0.1,     spread=7 pts    -> 0.7p
    sym_infos = {
        "EURTRY": SimpleNamespace(
            name="EURTRY", visible=True, trade_mode=4, digits=5,
            point=0.00001, trade_tick_size=0.00001, spread=1875,
        ),
        "DE40": SimpleNamespace(
            name="DE40", visible=True, trade_mode=4, digits=1,
            point=0.1, trade_tick_size=0.1, spread=7,
        ),
    }
    rates_map = {
        ("EURTRY", 16385): _make_mt5_rates(start_1h, n_1h, 60, 38.0, spread_points=1875),
        ("EURTRY", 15): _make_mt5_rates(start_15m, n_15m, 15, 38.0, spread_points=1875),
        ("DE40", 16385): _make_mt5_rates(start_1h, n_1h, 60, 22000.0, spread_points=7),
        ("DE40", 15): _make_mt5_rates(start_15m, n_15m, 15, 22000.0, spread_points=7),
    }

    fake_mt5 = ModuleType("MetaTrader5")
    fake_mt5.TIMEFRAME_H1 = 16385  # type: ignore[attr-defined]
    fake_mt5.TIMEFRAME_M15 = 15  # type: ignore[attr-defined]
    fake_mt5.SYMBOL_TRADE_MODE_DISABLED = 0  # type: ignore[attr-defined]
    fake_mt5.initialize = lambda path=None: True  # type: ignore[attr-defined]
    fake_mt5.shutdown = lambda: None  # type: ignore[attr-defined]
    fake_mt5.last_error = lambda: (0, "OK")  # type: ignore[attr-defined]
    fake_mt5.symbols_get = lambda: list(sym_infos.values())  # type: ignore[attr-defined]
    fake_mt5.symbol_info = lambda s: sym_infos.get(s)  # type: ignore[attr-defined]
    fake_mt5.symbol_select = lambda s, enable: True  # type: ignore[attr-defined]
    fake_mt5.copy_rates_range = lambda s, tf, d1, d2: rates_map[(s, tf)]  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "MetaTrader5", fake_mt5)

    out_dir = tmp_path / "mt5_export"
    manifest = exporter.export_history(
        out_dir=out_dir,
        months=2,
        symbols=["EURTRY", "DE40"],
        utc_offset_hours=0.0,
    )

    by_sym = {x["symbol"]: x for x in manifest["instruments"]}
    assert set(by_sym.keys()) == {"EURTRY", "DE40"}

    # Проверяем, что манифест сохранил сырые спреды и метаданные без подмены на табличные значения
    eurtry_meta = by_sym["EURTRY"]
    assert eurtry_meta["raw_spread_pips"] == pytest.approx(187.5, abs=1e-3)
    assert eurtry_meta["spread_pips"] == pytest.approx(187.5, abs=1e-3)
    assert eurtry_meta["point"] == pytest.approx(0.00001, abs=1e-9)
    assert eurtry_meta["tick_size"] == pytest.approx(0.00001, abs=1e-9)
    assert eurtry_meta["spread_source"] == "mt5_rates_median"

    de40_meta = by_sym["DE40"]
    assert de40_meta["raw_spread_pips"] == pytest.approx(0.7, abs=1e-3)
    assert de40_meta["spread_pips"] == pytest.approx(0.7, abs=1e-3)
    assert de40_meta["point"] == pytest.approx(0.1, abs=1e-9)
    assert de40_meta["tick_size"] == pytest.approx(0.1, abs=1e-9)
    assert de40_meta["spread_source"] == "mt5_rates_median"

    # Проверяем, что колонка spread сохранена в CSV (1h и 15m)
    eurtry_1h_csv = pd.read_csv(out_dir / "1h" / "EURTRY.csv")
    eurtry_15m_csv = pd.read_csv(out_dir / "15m" / "EURTRY.csv")
    assert "spread" in eurtry_1h_csv.columns
    assert "spread" in eurtry_15m_csv.columns
    assert float(eurtry_15m_csv["spread"].median()) == pytest.approx(1875.0, abs=1e-3)

    # Проверяем, что load_history_dataset читает и новые CSV (со spread), и старые (без spread)
    d1, d15, loaded_meta = gpu_backtest.load_history_dataset(out_dir)
    assert "spread" in d15["EURTRY"].columns
    assert loaded_meta["EURTRY"]["raw_spread_pips"] == pytest.approx(187.5, abs=1e-3)

    # ------------------------------------------------------------------
    # Часть 2: gpu_backtest.py не режет EURTRY 187.5p и не завышает DE40 0.7p,
    # использует побарный spread, а commission_r и swap_r_per_day точно входят в pnl_r
    # ------------------------------------------------------------------
    assert gpu_backtest.resolve_instrument_spread_pips("EURTRY", eurtry_meta) == pytest.approx(187.5, abs=1e-3)
    assert gpu_backtest.resolve_instrument_spread_pips("DE40", de40_meta) == pytest.approx(0.7, abs=1e-3)
    # Откат на табличный спред только если фактический отсутствует или <= 0
    assert gpu_backtest.resolve_instrument_spread_pips("DE40", {"symbol": "DE40", "spread_pips": 0.0}) > 0.7

    # Проверка побарного спреда на момент бара + commission_r + swap_r_per_day через границу суток
    # Market LONG EURUSD:
    # Бар 0 (2026-03-02 23:45 UTC): open=1.10000, spread=200 pts * point(0.00001) = 0.0020 (20p!),
    #   entry_exec = 1.10000 + 0.0020 = 1.10200 (вместо 1.10010 при табличном спреде 1p!)
    #   ref_entry=1.10000, SL=1.09000 -> planned_risk = 0.01000 (100p)
    #   TP=1.11200 -> при достижении TP на Баре 1 (2026-03-03 00:00 UTC, следующий день -> 1 overnight day!):
    #   pnl_price = 1.11200 - 1.10200 = 0.01000 -> gross_pnl_r = +1.0000R
    #   commission_r = 0.03, swap_r_per_day = 0.02 * 1 day = 0.02 -> итоговый pnl_r = 1.00 - 0.03 - 0.02 = 0.95R
    dec_time = datetime(2026, 3, 2, 23, 45, tzinfo=timezone.utc)
    future_15m = pd.DataFrame(
        {
            "timestamps": [
                pd.Timestamp("2026-03-02 23:45:00"),
                pd.Timestamp("2026-03-03 00:00:00"),
            ],
            "open": [1.10000, 1.10400],
            "high": [1.10450, 1.11300],
            "low": [1.09900, 1.10300],
            "close": [1.10400, 1.11250],
            "spread": [200, 10],  # 20.0p на баре входа, 1.0p на следующем баре
        }
    )
    sig = {
        "ticker": "EURUSD=X",
        "symbol": "EUR/USD",
        "action": "LONG",
        "entry_price": 1.10000,
        "stop_loss": 1.09000,
        "take_profit": 1.11200,
    }
    tr = gpu_backtest.simulate_signal_on_future(
        signal=sig,
        future_15m=future_15m,
        decision_time_utc=dec_time,
        spread_pips=1.0,  # fallback, но должен быть взят побарный spread=200*0.00001=20p!
        slippage_pips=0.0,
        commission_r=0.03,
        swap_r_per_day=0.02,
        point=0.00001,
    )
    assert tr is not None
    assert tr["exit_reason"] == "TP"
    assert tr["entry_price"] == pytest.approx(1.10200, abs=1e-5)
    assert tr["spread_pips"] == pytest.approx(20.0, abs=1e-3)
    assert tr["overnight_days"] == 1
    assert tr["pnl_r"] == pytest.approx(0.95, abs=1e-4)
