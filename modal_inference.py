"""
Modal.com Serverless GPU Inference Service (NVIDIA L4) для Kronos AI Trading Bot.

Архитектура нулевого простоя (Zero-Idle, ~$0.60/мес при 3 сканах в день — в рамках free tier $30/мес):
- GPU: NVIDIA L4 (24 GB VRAM) — полный скан 55 пар занимает ~6–10 сек.
- Жёсткая защита от сжигания квоты:
    * min_containers=0, max_containers=1
    * scaledown_window=15   (контейнер гасится через 15с после ответа)
    * timeout=140           (принудительный килл < 150с шлюзового таймаута Modal)
    * Авторизация по X-API-Key / Bearer из modal.Secret("kronos-api-secret")
- Веса `weights_finetuned/` хранятся постоянно в modal.Volume("kronos-finetuned-weights").

Первичное развёртывание с ПК (один раз):
    pip install modal
    modal setup
    modal volume create kronos-finetuned-weights
    modal volume put kronos-finetuned-weights weights_finetuned/Kronos-Tokenizer-base /Kronos-Tokenizer-base
    modal volume put kronos-finetuned-weights weights_finetuned/Kronos-small /Kronos-small
    modal volume put kronos-finetuned-weights weights_finetuned/Kronos-base /Kronos-base
    modal secret create kronos-api-secret KRONOS_API_KEY=<ваш_случайный_секретный_ключ>
    modal deploy modal_inference.py
"""

import gzip
import hmac
import json
import logging
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import modal

try:
    from fastapi import Request
except ImportError:  # pragma: no cover - local env without fastapi
    Request = Any  # type: ignore

APP_NAME = "kronos-trading-inference"
WEIGHTS_VOLUME_NAME = "kronos-finetuned-weights"
API_SECRET_NAME = "kronos-api-secret"
REMOTE_APP_DIR = "/app"
REMOTE_WEIGHTS_DIR = "/weights"

# Локальные файлы проекта, необходимые внутри GPU-контейнера инференса
_BASE_DIR = Path(__file__).resolve().parent
_PY_FILES = (
    "config.py",
    "market_regime.py",
    "data_provider.py",
    "ensemble.py",
    "metrics.py",
    "screener.py",
    "analyzer.py",
    "utils.py",
)

volume = modal.Volume.from_name(WEIGHTS_VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.4.0",
        "numpy>=2.0.0,<3.0.0",
        "pandas>=2.2.0,<4.0.0",
        "einops>=0.8.0",
        "safetensors>=0.4.5",
        "huggingface-hub>=0.26.0",
        "fastapi[standard]>=0.115.0",
        "pydantic>=2.9.0",
        "requests>=2.32.0",
        "yfinance>=0.2.50",
    )
    .env({
        "KRONOS_WEIGHTS_DIR": REMOTE_WEIGHTS_DIR,
        "TZ": "UTC",
        "PYTHONUNBUFFERED": "1",
    })
)

# Прикрепляем только код инференса (без .env, .venv, data_history, weights, reports)
for _fname in _PY_FILES:
    _src = _BASE_DIR / _fname
    if _src.is_file():
        image = image.add_local_file(str(_src), remote_path=f"{REMOTE_APP_DIR}/{_fname}")

if (_BASE_DIR / "Kronos").is_dir():
    image = image.add_local_dir(str(_BASE_DIR / "Kronos"), remote_path=f"{REMOTE_APP_DIR}/Kronos")

app = modal.App(APP_NAME)


def _deserialize_ohlcv_map(raw_map: Dict[str, Any]) -> Dict[str, Any]:
    """
    Восстанавливает Dict[ticker, pd.DataFrame] из компактного JSON-формата:
      - Формат A (компактный): {"EURUSD=X": {"t": [epoch_s, ...], "o": [...], "h": [...], "l": [...], "c": [...]}}
      - Формат B (строчный):   {"EURUSD=X": [{"timestamps": "...", "open": ..., "high": ..., "low": ..., "close": ...}, ...]}
    """
    import numpy as np
    import pandas as pd

    out: Dict[str, pd.DataFrame] = {}
    if not isinstance(raw_map, dict):
        return out

    for ticker, payload in raw_map.items():
        if isinstance(payload, dict) and "t" in payload:
            ts = pd.to_datetime(payload["t"], unit="s", utc=True).tz_localize(None)
            df = pd.DataFrame({
                "timestamps": ts,
                "open": np.asarray(payload["o"], dtype=np.float64),
                "high": np.asarray(payload["h"], dtype=np.float64),
                "low": np.asarray(payload["l"], dtype=np.float64),
                "close": np.asarray(payload["c"], dtype=np.float64),
                "volume": 0.0,
                "amount": 0.0,
            })
        elif isinstance(payload, list) and payload:
            df = pd.DataFrame(payload)
            df["timestamps"] = pd.to_datetime(df["timestamps"], utc=True).dt.tz_localize(None)
            for col in ("open", "high", "low", "close"):
                df[col] = df[col].astype(np.float64)
            df["volume"] = 0.0
            df["amount"] = 0.0
        else:
            continue

        df = df.dropna(subset=["timestamps", "open", "high", "low", "close"])
        df = df.sort_values("timestamps").drop_duplicates(subset=["timestamps"], keep="last").reset_index(drop=True)
        if not df.empty:
            out[str(ticker)] = df
    return out


def _parse_spread_pips_map(raw_map: Any) -> Optional[Dict[str, float]]:
    """
    Валидирует опциональный словарь живых спредов брокера (в пипсах).
    Отбрасывает нечисловые, NaN/Inf и <= 0 значения (для них Analyzer откатится на SPREAD_PIPS).
    """
    if not isinstance(raw_map, dict):
        return None
    cleaned: Dict[str, float] = {}
    for k, v in raw_map.items():
        if v is None or isinstance(v, bool):
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv) and fv > 0.0:
            cleaned[str(k)] = round(fv, 4)
    return cleaned if cleaned else None


def _verify_api_key(request_headers: Any) -> Optional[str]:
    """Возвращает текст ошибки (401/503), если X-API-Key невалиден, иначе None."""
    expected = os.getenv("KRONOS_API_KEY", "").strip()
    if not expected:
        return "Server misconfigured: KRONOS_API_KEY secret is not set"

    provided = (request_headers.get("x-api-key") or "").strip()
    if not provided:
        auth = (request_headers.get("authorization") or "").strip()
        if auth.lower().startswith("bearer "):
            provided = auth[7:].strip()

    if not provided or not hmac.compare_digest(provided, expected):
        return "Unauthorized: invalid or missing API key"
    return None


_DEFAULT_MODAL_GPUS = ("L4", "A10", "T4", "L40S")
_RAW_MODAL_GPU = os.getenv("MODAL_GPU", ",".join(_DEFAULT_MODAL_GPUS)).strip()
_PARSED_GPUS = [g.strip() for g in _RAW_MODAL_GPU.split(",") if g.strip()]
_MODAL_GPU: Any = (
    _PARSED_GPUS[0]
    if len(_PARSED_GPUS) == 1
    else (_PARSED_GPUS or list(_DEFAULT_MODAL_GPUS))
)


@app.cls(
    image=image,
    gpu=_MODAL_GPU,
    volumes={REMOTE_WEIGHTS_DIR: volume},
    secrets=[modal.Secret.from_name(API_SECRET_NAME)],
    min_containers=0,
    max_containers=1,
    scaledown_window=15,  # Быстро гасим GPU через 15с после ответа — защита квоты
    timeout=140,          # Жёсткий килл < 150с шлюзового таймаута Modal
)
@modal.concurrent(max_inputs=1)
class KronosInferenceService:
    @modal.enter()
    def load_models(self) -> None:
        if REMOTE_APP_DIR not in sys.path:
            sys.path.insert(0, REMOTE_APP_DIR)

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )
        self.logger = logging.getLogger("ModalKronosL4")

        import torch
        import config
        from screener import Screener
        from analyzer import Analyzer

        t0 = time.time()
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

        # Убеждаемся, что все 3 подкаталога весов смонтированы в Volume
        for sub in ("Kronos-Tokenizer-base", "Kronos-small", "Kronos-base"):
            p = Path(REMOTE_WEIGHTS_DIR) / sub
            if not p.is_dir():
                raise RuntimeError(
                    f"В Modal Volume '{WEIGHTS_VOLUME_NAME}' отсутствует папка {p}. "
                    f"Загрузите веса командой: modal volume put {WEIGHTS_VOLUME_NAME} weights_finetuned/{sub} /{sub}"
                )

        self.logger.info(
            "Загрузка дообученных весов Kronos из %s на %s (%s)...",
            REMOTE_WEIGHTS_DIR,
            self.device,
            self.gpu_name,
        )
        self.screener = Screener(device=self.device)
        self.analyzer = Analyzer(device=self.device, tokenizer=self.screener.tokenizer)
        self.logger.info("Модели готовы за %.2fs (KRONOS_WEIGHTS_DIR=%s).", time.time() - t0, config.SMALL_MODEL_PATH)

    @modal.fastapi_endpoint(method="POST", docs=False)
    async def scan(self, request: Request) -> Any:
        """
        Основной async HTTP POST эндпоинт для CPU-хоста:
        - Поддерживает `Content-Encoding: gzip` (сжатый OHLCV ~400 КБ вместо ~3 МБ).
        - Обязательный заголовок `X-API-Key` (или `Authorization: Bearer`).
        - Возвращает готовые сигналы Kronos v2 за ~6–10 секунд на NVIDIA L4.
        """
        from fastapi import Response
        import torch
        import config
        from analyzer import build_candidates_summary
        from market_regime import is_tradable_session
        from utils import sanitize_for_json

        auth_err = _verify_api_key(request.headers)
        if auth_err is not None:
            status_code = 503 if "misconfigured" in auth_err else 401
            return Response(
                content=json.dumps({"error": auth_err}),
                status_code=status_code,
                media_type="application/json",
            )

        t_start = time.time()
        now_utc = datetime.now(timezone.utc)

        try:
            raw_body = await request.body()
            if (request.headers.get("content-encoding") or "").strip().lower() == "gzip":
                raw_body = gzip.decompress(raw_body)
            body = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            return Response(
                content=json.dumps({"error": f"Invalid JSON/gzip payload: {exc}"}),
                status_code=400,
                media_type="application/json",
            )

        force_scan = bool(body.get("force_scan", False))
        top_pct = float(body.get("top_pct", 0.25))
        top_n_override = body.get("top_n")

        tradable, session_name, session_reason = is_tradable_session(
            now_utc,
            block_weekend=config.BLOCK_WEEKEND,
            block_rollover=config.BLOCK_ROLLOVER,
        )
        if not tradable and not force_scan:
            return sanitize_for_json({
                "market": "FOREX_MTF",
                "market_session": session_name,
                "tradable_session": False,
                "timestamp": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
                "elapsed_seconds": round(time.time() - t_start, 2),
                "gpu": self.gpu_name,
                "scanned_pairs_count": 0,
                "top_candidates_count": 0,
                "actionable_signals_count": 0,
                "waiting_signals_count": 0,
                "signals": [],
                "candidates_summary": [],
                "screener_stats": {
                    "total_loaded": 0,
                    "low_vol_filtered": 0,
                    "analyzed_count": 0,
                },
                "reason": session_reason,
            })

        pairs_1h = _deserialize_ohlcv_map(body.get("ohlcv_1h", {}))
        pairs_15m = _deserialize_ohlcv_map(body.get("ohlcv_15m", {}))
        spread_pips_map: Optional[Dict[str, float]] = _parse_spread_pips_map(body.get("spread_pips_map"))

        if not pairs_1h:
            return Response(
                content=json.dumps({"error": "Empty ohlcv_1h map in request"}),
                status_code=400,
                media_type="application/json",
            )

        if top_n_override is not None:
            top_n = max(1, min(int(top_n_override), len(pairs_1h)))
        else:
            top_n = max(1, int(round(len(pairs_1h) * max(0.05, min(top_pct, 1.0)))))
        max_rank = int(getattr(config, "MAX_SCREENER_RANK", 6))
        if max_rank > 0:
            top_n = min(top_n, max_rank)

        use_bf16 = self.device.startswith("cuda") and torch.cuda.is_bf16_supported()
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else _nullcontext()

        try:
            with amp_ctx:
                top_candidates = self.screener.screen_pairs(pairs_1h, top_n=top_n)
                if top_candidates:
                    # Оставляем только кандидатов, по которым пришли 15m данные
                    valid_cands = [c for c in top_candidates if c["ticker"] in pairs_15m]
                    final_signals = self.analyzer.analyze_candidates(
                        top_candidates=valid_cands,
                        pairs_data_1h=pairs_1h,
                        pairs_data_5m=pairs_15m,
                        spread_pips_map=spread_pips_map,
                    )
                else:
                    final_signals = []
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        actionable = [s for s in final_signals if s.get("action") in ("LONG", "SHORT")]
        waiting = [s for s in final_signals if s.get("action") == "WAIT_PULLBACK"]
        elapsed = round(time.time() - t_start, 2)
        candidates_summary = build_candidates_summary(
            final_signals,
            max_items=max_rank if max_rank > 0 else 6,
        )
        raw_screen_stats = getattr(self.screener, "last_screen_stats", None)
        screener_stats: Dict[str, Any] = (
            dict(raw_screen_stats) if isinstance(raw_screen_stats, dict) else {}
        )
        screener_stats.setdefault("total_loaded", len(pairs_1h))
        screener_stats.setdefault("low_vol_filtered", 0)
        screener_stats["analyzed_count"] = len(final_signals)

        self.logger.info(
            "Modal L4 scan done in %.2fs | 1h=%d | live_spreads=%d | cands=%d | actionable=%d | waiting=%d",
            elapsed,
            len(pairs_1h),
            len(spread_pips_map) if spread_pips_map else 0,
            len(top_candidates),
            len(actionable),
            len(waiting),
        )

        return sanitize_for_json({
            "market": "FOREX_MTF",
            "market_session": session_name,
            "tradable_session": tradable,
            "timestamp": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
            "elapsed_seconds": elapsed,
            "gpu": self.gpu_name,
            "scanned_pairs_count": len(pairs_1h),
            "top_candidates_count": len(top_candidates),
            "actionable_signals_count": len(actionable),
            "waiting_signals_count": len(waiting),
            "signals": final_signals,
            "candidates_summary": candidates_summary,
            "screener_stats": screener_stats,
        })


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False
