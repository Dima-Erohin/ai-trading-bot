import asyncio
import hmac
import os
import html
import time
import argparse
import logging
import threading
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
from contextlib import asynccontextmanager

from fastapi import Body, Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator
import uvicorn

import config
from utils import sanitize_for_json
from data_provider import DataProvider
from market_regime import is_tradable_session
from screener import Screener
from analyzer import Analyzer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("KronosForexAPI")

data_provider: Optional[DataProvider] = None
screener: Optional[Screener] = None
analyzer: Optional[Analyzer] = None
_scan_lock = threading.Lock()


def _verify_api_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None),
) -> None:
    """Если задан env KRONOS_API_KEY, требует заголовок X-API-Key или Authorization: Bearer <key>."""
    expected = os.getenv("KRONOS_API_KEY", "").strip()
    if not expected:
        return
    provided = (x_api_key or "").strip()
    if not provided and authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Неверный или отсутствующий API-ключ")


def _load_models_sync() -> None:
    global data_provider, screener, analyzer
    data_provider = DataProvider()
    screener = Screener()
    analyzer = Analyzer(tokenizer=screener.tokenizer)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Загрузка моделей Kronos для рынка Forex...")
    await asyncio.to_thread(_load_models_sync)
    logger.info(f"Модели Kronos готовы к ансамблевому анализу ({config.MACRO_TIMEFRAME} -> {config.MICRO_TIMEFRAME}).")
    yield
    logger.info("Остановка сервера Kronos API.")


app = FastAPI(
    title="Kronos Forex AI Multi-Timeframe Trading Bot API",
    description=f"REST API для каскадной торговли на рынке Forex ({config.MACRO_TIMEFRAME} макро-ансамбль + {config.MICRO_TIMEFRAME} микро-снайпер)",
    version="2.3.0",
    lifespan=lifespan
)


class ScanRequest(BaseModel):
    num_pairs: int = Field(default=config.NUM_PAIRS_SCAN, ge=1, le=len(config.FOREX_PAIRS))
    top_n: int = Field(default=config.TOP_CANDIDATES_COUNT, ge=1, le=len(config.FOREX_PAIRS))
    force_scan: bool = Field(default=False, description="Игнорировать фильтр торговых сессий (выходные/ролловер)")

    @model_validator(mode="after")
    def validate_top_n(self):
        if self.top_n > self.num_pairs:
            raise ValueError("top_n не может превышать num_pairs")
        return self


def format_forex_telegram_message(
    signals: List[Dict[str, Any]],
    scan_time: str,
    scanned_count: int,
    session_name: Optional[str] = None,
    session_note: Optional[str] = None,
) -> str:
    """
    Генерация отформатированного и HTML-экранированного Telegram сообщения для Forex сделок.
    """
    actionable = [s for s in signals if s.get("action") in ("LONG", "SHORT")]
    waiting = [s for s in signals if s.get("action") == "WAIT_PULLBACK"]

    safe_scan_time = html.escape(str(scan_time))
    session_line = f" | Сессия: <b>{html.escape(session_name)}</b>" if session_name else ""
    msg_lines = [
        f"🤖 <b>Kronos Forex AI Trading Signals ({config.MACRO_TIMEFRAME} ➔ {config.MICRO_TIMEFRAME} Каскад)</b>",
        f"📅 <i>{safe_scan_time}</i>{session_line}",
        f"📊 Сканировано пар: <b>{scanned_count}</b> | Активных точек входа: <b>{len(actionable)}</b>",
        ""
    ]

    if session_note:
        msg_lines.append(f"⏸ <b>{html.escape(session_note)}</b>")
        return "\n".join(msg_lines)

    if not actionable and not waiting:
        msg_lines.append("⏸ <b>Качественных точек входа сейчас не обнаружено.</b>")
        msg_lines.append("<i>Рынок в боковике, модели расходятся или не пройдены фильтры консенсуса / MAE / R:R.</i>")
        if signals:
            msg_lines.append(f"\n<b>Кандидаты (ТОП-{len(signals)}):</b>")
            for s in signals:
                sym = html.escape(str(s.get("symbol", "")))
                act = html.escape(str(s.get("action", "NEUTRAL")))
                reason = html.escape(str(s.get("reason", "")))
                macro_p = float(s.get("macro_expected_pips", 0.0) or 0.0)
                msg_lines.append(f"• <b>{sym}</b>: {act} ({macro_p:+.1f} p) — {reason}")
        return "\n".join(msg_lines)

    # 1. Секция боевых сигналов на немедленный вход
    if actionable:
        msg_lines.append(f"⚡ <b>ПОДТВЕРЖДЕННЫЕ ТОЧКИ ВХОДА (СНАЙПЕР {config.MICRO_TIMEFRAME.upper()}):</b>")
        for s in actionable:
            act = str(s.get("action", ""))
            icon = "🟢" if act == "LONG" else "🔴"
            sym_raw = str(s.get("symbol", ""))
            sym = html.escape(sym_raw)
            decimals = DataProvider.get_price_decimals(sym_raw)
            entry = float(s.get("entry_price") or 0.0)
            tp = float(s.get("take_profit") or 0.0)
            sl = float(s.get("stop_loss") or 0.0)
            rew_pips = float(s.get("reward_pips") or 0.0)
            risk_pips = float(s.get("risk_pips") or 0.0)
            rrr = float(s.get("risk_reward_ratio") or 0.0)
            conf = float(s.get("confidence_score") or 0.0)
            cons = float(s.get("directional_consensus") or 0.0) * 100.0
            spread = float(s.get("spread_pips") or 0.0)
            reason = html.escape(str(s.get("reason", "")))

            msg_lines.append(f"{icon} <b>{html.escape(act)} — {sym}</b>")
            msg_lines.append(f"💰 Вход: <code>{entry:.{decimals}f}</code> (спред ~{spread:.1f}p)")
            msg_lines.append(f"🎯 Take-Profit (1h цель): <code>{tp:.{decimals}f}</code> (<b>+{rew_pips:.1f} pips</b>)")
            msg_lines.append(f"🛑 Stop-Loss ({config.MICRO_TIMEFRAME}): <code>{sl:.{decimals}f}</code> (<b>-{risk_pips:.1f} pips</b>)")
            msg_lines.append(f"⚖️ R:R (с учётом спреда): <b>1:{rrr:.1f}</b> | 🔥 Уверенность: <b>{conf:.0f}%</b> | Консенсус: <b>{cons:.0f}%</b>")
            msg_lines.append(f"📝 <i>{reason}</i>")
            msg_lines.append("")

    # 2. Секция сетапов в ожидании отката
    if waiting:
        msg_lines.append("⏳ <b>ОЖИДАНИЕ ЗАВЕРШЕНИЯ МИКРО-ОТКАТА (WAIT_PULLBACK):</b>")
        for s in waiting:
            sym_raw = str(s.get("symbol", ""))
            sym = html.escape(sym_raw)
            decimals = DataProvider.get_price_decimals(sym_raw)
            entry = float(s.get("entry_price") or 0.0)
            macro_p = float(s.get("macro_expected_pips") or 0.0)
            reason = html.escape(str(s.get("reason", "")))
            msg_lines.append(f"🟡 <b>{sym}</b>: Текущая цена <code>{entry:.{decimals}f}</code> | {config.MACRO_PRED_LEN}h тренд: <b>{macro_p:+.1f} pips</b>")
            msg_lines.append(f"   <i>{reason}</i>")
            msg_lines.append("")

    msg_lines.append("⚠️ <i>Forex Risk Disclaimer: Торгуйте с соблюдением мани-менеджмента (риск на сделку 1-2%).</i>")
    return "\n".join(msg_lines)


@app.get("/health")
def health_check():
    is_ready = screener is not None and analyzer is not None
    now_utc = datetime.now(timezone.utc)
    tradable, session_name, _ = is_tradable_session(
        now_utc=now_utc,
        block_weekend=config.BLOCK_WEEKEND,
        block_rollover=config.BLOCK_ROLLOVER,
    )
    payload = {
        "status": "ok" if is_ready else "initializing",
        "market": "FOREX",
        "market_session": session_name,
        "tradable_session": tradable,
        "models_loaded": is_ready,
        "scan_in_progress": _scan_lock.locked(),
        "device": screener.device if screener else None,
        "cascade": f"{config.MACRO_TIMEFRAME} (Macro {config.MACRO_LOOKBACK}->{config.MACRO_PRED_LEN} Ensemble) + {config.MICRO_TIMEFRAME} (Micro {config.MICRO_LOOKBACK}->{config.MICRO_PRED_LEN} OHLC Sniper)",
        "timestamp": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC")
    }
    if not is_ready:
        return JSONResponse(status_code=503, content=payload)
    return payload


@app.get("/api/pairs")
def get_forex_pairs(
    limit: int = Query(default=len(config.FOREX_PAIRS), ge=1, le=len(config.FOREX_PAIRS))
):
    """Получение списка доступных валютных пар Forex (по умолчанию все 50)."""
    if not data_provider:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")
    pairs = data_provider.get_forex_pairs_list(limit=limit)
    display_pairs = [DataProvider.get_display_symbol(p) for p in pairs]
    return {
        "count": len(pairs),
        "tickers": pairs,
        "display_symbols": display_pairs
    }


@app.post("/api/scan", dependencies=[Depends(_verify_api_key)])
def run_forex_scan(req: ScanRequest = Body(default_factory=ScanRequest)):
    """
    Полный сквозной каскадный скан с проверкой торговой сессии, ансамблем Kronos и микро OHLC-снайпером.
    """
    if not data_provider or not screener or not analyzer:
        raise HTTPException(status_code=503, detail="Модели еще не загружены")

    if not _scan_lock.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="Скан уже выполняется, повторите запрос позже")

    try:
        scan_req = req
        start_time = time.time()
        now_utc = datetime.now(timezone.utc)
        scan_time = now_utc.strftime("%Y-%m-%d %H:%M:%S UTC")

        tradable, session_name, session_reason = is_tradable_session(
            now_utc=now_utc,
            block_weekend=config.BLOCK_WEEKEND,
            block_rollover=config.BLOCK_ROLLOVER,
        )
        if not tradable and not scan_req.force_scan:
            logger.info(f"Скан пропущен по фильтру сессий ({session_name}): {session_reason}")
            telegram_text = format_forex_telegram_message(
                signals=[],
                scan_time=scan_time,
                scanned_count=0,
                session_name=session_name,
                session_note=session_reason,
            )
            return sanitize_for_json({
                "market": "FOREX",
                "market_session": session_name,
                "tradable_session": False,
                "session_reason": session_reason,
                "timestamp": scan_time,
                "elapsed_seconds": round(time.time() - start_time, 2),
                "scanned_pairs_count": 0,
                "top_candidates_count": 0,
                "actionable_signals_count": 0,
                "waiting_signals_count": 0,
                "signals": [],
                "telegram_message": telegram_text
            })

        logger.info(
            f"Получен API запрос на каскадный анализ {scan_req.num_pairs} Forex пар "
            f"(ТОП-{scan_req.top_n}, сессия {session_name})..."
        )

        # 1. Загрузка макро-данных (с контролем свежести, если не force_scan)
        symbols = data_provider.get_forex_pairs_list(limit=scan_req.num_pairs)
        pairs_data_1h = data_provider.fetch_ohlcv(
            symbols=symbols,
            timeframe=config.MACRO_TIMEFRAME,
            lookback=config.MACRO_LOOKBACK,
            drop_incomplete_bar=config.DROP_INCOMPLETE_BAR,
            enforce_freshness=(not scan_req.force_scan),
        )

        if not pairs_data_1h:
            raise HTTPException(
                status_code=502,
                detail=f"Не удалось загрузить актуальные {config.MACRO_TIMEFRAME} данные (источник: {data_provider.source})",
            )

        # 2. Этап 1: Ансамблевый скрининг
        top_candidates = screener.screen_pairs(pairs_data_1h=pairs_data_1h, top_n=scan_req.top_n)
        if not top_candidates:
            raise HTTPException(status_code=500, detail="Ошибка на этапе скрининга 1h")

        # 3. Загрузка микро-свечей
        top_tickers = [c["ticker"] for c in top_candidates]
        pairs_data_5m = data_provider.fetch_ohlcv(
            symbols=top_tickers,
            timeframe=config.MICRO_TIMEFRAME,
            lookback=config.MICRO_LOOKBACK,
            drop_incomplete_bar=config.DROP_INCOMPLETE_BAR,
            enforce_freshness=(not scan_req.force_scan),
        )
        if not pairs_data_5m:
            raise HTTPException(
                status_code=502,
                detail=f"Не удалось загрузить актуальные {config.MICRO_TIMEFRAME} данные для кандидатов",
            )

        # 4. Этап 2 и 3: Ансамблевый анализ Kronos-base
        signals = analyzer.analyze_candidates(
            top_candidates=top_candidates,
            pairs_data_1h=pairs_data_1h,
            pairs_data_5m=pairs_data_5m
        )

        # Санитайзинг ДО форматирования сообщений (исключает NaN/Inf в тексте)
        clean_signals = sanitize_for_json(signals)
        elapsed_sec = round(time.time() - start_time, 2)
        actionable = [s for s in clean_signals if s["action"] in ("LONG", "SHORT")]
        waiting = [s for s in clean_signals if s["action"] == "WAIT_PULLBACK"]
        telegram_text = format_forex_telegram_message(
            signals=clean_signals,
            scan_time=scan_time,
            scanned_count=len(pairs_data_1h),
            session_name=session_name,
        )

        response_payload = {
            "market": "FOREX",
            "market_session": session_name,
            "tradable_session": tradable,
            "timestamp": scan_time,
            "elapsed_seconds": elapsed_sec,
            "scanned_pairs_count": len(pairs_data_1h),
            "top_candidates_count": len(top_candidates),
            "actionable_signals_count": len(actionable),
            "waiting_signals_count": len(waiting),
            "signals": clean_signals,
            "telegram_message": telegram_text
        }
        return sanitize_for_json(response_payload)
    finally:
        _scan_lock.release()


def start_server(host: str = "127.0.0.1", port: int = 8000):
    logger.info(f"Запуск Kronos Forex Uvicorn сервера на {host}:{port}...")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kronos Forex AI REST API Server")
    parser.add_argument("--host", type=str, default=os.getenv("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    args = parser.parse_args()
    start_server(host=args.host, port=args.port)
