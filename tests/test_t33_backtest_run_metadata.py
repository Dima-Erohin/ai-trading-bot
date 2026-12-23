import contextlib
import importlib
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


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


def test_build_run_metadata_includes_weights_dataset_hash_and_all_params(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    gpu_backtest = _load_gpu_backtest(monkeypatch)
    # Подготовка минимального датасета для dataset_hash
    data_dir = tmp_path / "data_history"
    (data_dir / "1h").mkdir(parents=True)
    (data_dir / "15m").mkdir(parents=True)
    (data_dir / "universe_manifest.json").write_text(json.dumps({"version": 1}), encoding="utf-8")
    (data_dir / "1h" / "EURUSD.csv").write_text("timestamps,open,high,low,close\n", encoding="utf-8")
    (data_dir / "15m" / "EURUSD.csv").write_text("timestamps,open,high,low,close\n", encoding="utf-8")

    # Локальные файлы весов Kronos-small и Kronos-base
    weights_dir = tmp_path / "weights_test"
    small_dir = weights_dir / "Kronos-small"
    base_file = weights_dir / "kronos_base.safetensors"
    small_dir.mkdir(parents=True)
    (small_dir / "model.safetensors").write_bytes(b"small-weights-v1")
    base_file.write_bytes(b"base-weights-v1")

    dataset_hash = gpu_backtest.compute_dataset_hash(data_dir)
    run_sig = gpu_backtest.compute_run_signature(
        top_pct=0.25,
        scan_hours=[0, 6, 8],
        start_date="2026-01-01",
        end_date="2026-06-01",
        weights_dir=weights_dir,
        disable_breakeven=False,
        unconstrained=False,
        server_utc_offset_hours=0.0,
        exclude_classes=["FOREX_CROSS"],
        slippage_pips=0.35,
        commission_r=0.02,
        swap_r_per_day=0.01,
        breakeven_trigger_r=1.0,
        dataset_hash=dataset_hash,
        enable_open_risk=True,
        enable_equity_kill_switch=True,
        enable_reversal=True,
        enable_news_filter=True,
    )

    meta_local = gpu_backtest.build_run_metadata(
        dataset_hash=dataset_hash,
        run_sig=run_sig,
        small_model_path=small_dir,
        base_model_path=base_file,
        tokenizer_path="NeoQuasar/Kronos-Tokenizer-base",
        commission_r=0.02,
        swap_r_per_day=0.01,
        slippage_pips=0.35,
        breakeven_trigger_r=1.0,
        enable_open_risk=True,
        enable_equity_kill_switch=True,
        enable_reversal=True,
        enable_news_filter=True,
        risk_per_trade_pct=1.0,
        max_total_open_risk_pct=3.0,
        daily_max_loss_pct=2.0,
        scan_hours_utc=[0, 6, 8],
        started_at_utc="2026-02-10T06:00:00+00:00",
    )

    assert meta_local["git_commit"] and isinstance(meta_local["git_commit"], str)
    assert meta_local["dataset_hash"] == dataset_hash
    assert meta_local["run_sig"] == run_sig
    assert meta_local["started_at_utc"] == "2026-02-10T06:00:00+00:00"

    mw = meta_local["model_weights"]
    assert mw["kronos_small"]["sha256"] and len(mw["kronos_small"]["sha256"]) == 64
    assert mw["kronos_base"]["sha256"] and len(mw["kronos_base"]["sha256"]) == 64
    assert str(small_dir) in mw["kronos_small"]["path"]
    assert str(base_file) in mw["kronos_base"]["path"]

    # Изменение байтов локального файла весов должно менять sha256
    base_file.write_bytes(b"base-weights-v2")
    meta_local_v2 = gpu_backtest.build_run_metadata(
        dataset_hash=dataset_hash,
        run_sig=run_sig,
        small_model_path=small_dir,
        base_model_path=base_file,
    )
    assert meta_local_v2["model_weights"]["kronos_base"]["sha256"] != mw["kronos_base"]["sha256"]

    # Проверка всех ключевых параметров стратегии и паритета T30
    params = meta_local["params"]
    assert params["commission_r"] == pytest.approx(0.02)
    assert params["swap_r_per_day"] == pytest.approx(0.01)
    assert params["slippage_pips"] == pytest.approx(0.35)
    assert params["breakeven_trigger_r"] == pytest.approx(1.0)
    assert params["enable_open_risk"] is True
    assert params["enable_equity_kill_switch"] is True
    assert params["enable_reversal"] is True
    assert params["enable_news_filter"] is True
    assert params["risk_per_trade_pct"] == pytest.approx(1.0)
    assert params["max_total_open_risk_pct"] == pytest.approx(3.0)
    assert params["daily_max_loss_pct"] == pytest.approx(2.0)
    assert params["scan_hours_utc"] == [0, 6, 8]
    assert params["started_at_utc"] == "2026-02-10T06:00:00+00:00"

    # Строковые идентификаторы моделей (без локального файла)
    meta_remote = gpu_backtest.build_run_metadata(
        dataset_hash=dataset_hash,
        run_sig=run_sig,
        small_model_path="NeoQuasar/Kronos-small",
        base_model_path="NeoQuasar/Kronos-base@rev-2026",
    )
    mw_rem = meta_remote["model_weights"]
    assert mw_rem["kronos_small"]["identifier"] == "NeoQuasar/Kronos-small"
    assert mw_rem["kronos_small"]["sha256"] is None
    assert mw_rem["kronos_base"]["identifier"] == "NeoQuasar/Kronos-base@rev-2026"
    assert mw_rem["kronos_base"]["revision"] == "rev-2026"
    assert mw_rem["kronos_base"]["sha256"] is None
