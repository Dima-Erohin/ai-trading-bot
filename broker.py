import logging
import math
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Union

from data_provider import DataProvider
from market_regime import _normalize_ticker, get_spread_price
from storage import TradeDatabase

logger = logging.getLogger("Broker")

QuoteProvider = Callable[[List[str]], Dict[str, Dict[str, float]]]


def _get_pip_size(ticker: str, symbol: Optional[str] = None) -> float:
    """Возвращает корректный размер 1 пипса/пункта для Forex, металлов и индексов."""
    return DataProvider.get_pip_size(ticker or symbol or "")


def _validate_positive_finite(value: float, name: str) -> float:
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0 (got {value})")
    return val


def _validate_non_negative_finite(value: float, name: str) -> float:
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0 (got {value})")
    return val


def _validate_order_levels(
    direction: str,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
) -> str:
    norm_dir = str(direction or "").strip().upper()
    if norm_dir not in ("LONG", "SHORT"):
        raise ValueError(f"Invalid direction '{direction}'; expected 'LONG' or 'SHORT'")

    if norm_dir == "LONG":
        if stop_loss >= entry_price:
            raise ValueError(f"LONG stop_loss ({stop_loss}) must be below entry_price ({entry_price})")
        if take_profit <= entry_price:
            raise ValueError(f"LONG take_profit ({take_profit}) must be above entry_price ({entry_price})")
    else:
        if stop_loss <= entry_price:
            raise ValueError(f"SHORT stop_loss ({stop_loss}) must be above entry_price ({entry_price})")
        if take_profit >= entry_price:
            raise ValueError(f"SHORT take_profit ({take_profit}) must be below entry_price ({entry_price})")
    return norm_dir


class BaseBroker(ABC):
    """Абстрактный интерфейс торгового брокера (Paper / Demo / Live)."""

    # Переопределяется в MT5Broker: серверные лимитки и SL/TP исполняются самим сервером брокера
    manages_limit_orders_on_server: bool = False
    manages_sl_tp_on_server: bool = False

    def reconcile_state(self, now_utc: Optional[Union[datetime, str]] = None) -> List[Dict[str, Any]]:
        """Синхронизирует локальную БД с реальным состоянием брокера (для Paper — no-op)."""
        return []

    def get_symbol_risk_specs(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Возвращает спецификацию инструмента (tick_value, tick_size, volume_min/step) от брокера."""
        return None

    @abstractmethod
    def get_account_info(self) -> Dict[str, Any]:
        """Возвращает текущую информацию о торговом счете."""

    @abstractmethod
    def get_quotes(self, tickers: List[str]) -> Dict[str, Dict[str, float]]:
        """
        Возвращает текущие котировки для списка тикеров:
        {ticker: {"bid": ..., "ask": ..., "mid": ..., "high": ..., "low": ...}}.
        """

    @abstractmethod
    def place_market_order(
        self,
        ticker: str,
        symbol: str,
        direction: str,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        lot_size: float,
        risk_amount: float,
        risk_pips: float,
        spread_pips: float,
        now_utc: Optional[Union[datetime, str]] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Исполняет рыночный ордер и открывает позицию."""

    @abstractmethod
    def place_limit_order(
        self,
        ticker: str,
        symbol: str,
        direction: str,
        limit_price: float,
        stop_loss: float,
        take_profit: float,
        lot_size: float,
        risk_amount: float,
        risk_pips: float,
        spread_pips: float,
        expires_at_utc: Union[datetime, str],
        now_utc: Optional[Union[datetime, str]] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Выставляет отложенный лимитный ордер со сроком действия."""

    @abstractmethod
    def cancel_order(
        self,
        order_id: int,
        reason: str,
        now_utc: Optional[Union[datetime, str]] = None,
    ) -> bool:
        """Отменяет ожидающий ордер."""

    @abstractmethod
    def modify_position_sl(
        self,
        position_id: int,
        new_sl: float,
        breakeven_moved: bool = True,
    ) -> bool:
        """Изменяет Stop-Loss открытой позиции."""

    @abstractmethod
    def close_position(
        self,
        position_id: int,
        exit_price: float,
        exit_reason: str,
        now_utc: Optional[Union[datetime, str]] = None,
    ) -> Dict[str, Any]:
        """Закрывает открытую позицию и возвращает результат сделки."""

    @abstractmethod
    def get_open_positions(self) -> List[Dict[str, Any]]:
        """Возвращает список открытых позиций."""

    @abstractmethod
    def get_pending_orders(self) -> List[Dict[str, Any]]:
        """Возвращает список ожидающих (PENDING) ордеров."""


class PaperBroker(BaseBroker):
    """
    Симулятор брокера (Paper Trading) поверх SQLite TradeDatabase.
    Поддерживает инъекцию quote_provider для детерминированных тестов
    и быстрый fallback через yfinance (1m/5m) + market_regime.get_spread_price.
    """

    def __init__(
        self,
        db: Optional[TradeDatabase] = None,
        quote_provider: Optional[QuoteProvider] = None,
    ) -> None:
        self._db = db if db is not None else TradeDatabase()
        self._quote_provider = quote_provider
        self._last_quotes: Dict[str, Dict[str, float]] = {}

    @property
    def db(self) -> TradeDatabase:
        return self._db

    @staticmethod
    def _compute_position_unrealized_pnl(
        pos: Dict[str, Any],
        quote: Optional[Dict[str, Any]],
    ) -> Optional[float]:
        if not quote:
            return None
        try:
            is_long = str(pos["direction"]).upper() == "LONG"
            mark_px = float(quote["bid"] if is_long else quote["ask"])
            entry_px = float(pos["entry_price"])
            initial_risk = abs(entry_px - float(pos["initial_sl"]))
            if not (math.isfinite(mark_px) and math.isfinite(entry_px) and math.isfinite(initial_risk)):
                return None
            if initial_risk <= 1e-12:
                return None
            diff = (mark_px - entry_px) if is_long else (entry_px - mark_px)
            risk_amt = float(pos.get("risk_amount") or 0.0)
            upnl = (diff / initial_risk) * risk_amt
            return round(upnl, 2) if math.isfinite(upnl) else None
        except Exception:
            return None

    def get_account_info(self) -> Dict[str, Any]:
        state = self._db.get_account_state()
        balance = float(state.get("balance", 0.0))
        open_positions = self._db.get_open_positions()
        floating_pnl = 0.0
        if open_positions and self._quote_provider is not None:
            try:
                tickers = list(dict.fromkeys(str(p["ticker"]) for p in open_positions if p.get("ticker")))
                quotes = self.get_quotes(tickers) if tickers else {}
                for pos in open_positions:
                    q = quotes.get(pos["ticker"])
                    if not q:
                        continue
                    is_long = str(pos["direction"]).upper() == "LONG"
                    mark_px = float(q["bid"] if is_long else q["ask"])
                    entry_px = float(pos["entry_price"])
                    initial_risk = abs(entry_px - float(pos["initial_sl"]))
                    if initial_risk > 1e-12:
                        diff = (mark_px - entry_px) if is_long else (entry_px - mark_px)
                        floating_pnl += (diff / initial_risk) * float(pos.get("risk_amount") or 0.0)
            except Exception:
                pass
        state["equity"] = round(balance + floating_pnl, 2)
        state["floating_pnl"] = round(floating_pnl, 2)
        state["margin_free"] = state["equity"]
        return state

    @staticmethod
    def _extract_latest_bar(raw_data: Any, yf_ticker: str, single_ticker: bool) -> Optional[Dict[str, float]]:
        import numpy as np
        import pandas as pd

        if raw_data is None or raw_data.empty:
            return None

        is_multi = isinstance(raw_data.columns, pd.MultiIndex)
        if is_multi:
            lvl0 = raw_data.columns.get_level_values(0)
            lvl1 = raw_data.columns.get_level_values(1)
            if yf_ticker in lvl0:
                df = raw_data[yf_ticker].copy()
            elif yf_ticker in lvl1:
                df = raw_data.xs(yf_ticker, axis=1, level=1).copy()
            else:
                return None
        elif single_ticker:
            df = raw_data.copy()
        else:
            return None

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [
                str(c[-1] if str(c[-1]).lower() in ("open", "high", "low", "close", "volume") else c[0]).lower()
                for c in df.columns
            ]
        else:
            df.columns = [str(c).lower() for c in df.columns]

        required = ["high", "low", "close"]
        if not all(col in df.columns for col in required):
            return None

        df = df[required].copy()
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(subset=required, inplace=True)
        df = df[(df[required] > 0).all(axis=1)]
        if df.empty:
            return None

        last = df.iloc[-1]
        mid = float(last["close"])
        high = max(float(last["high"]), mid)
        low = min(float(last["low"]), mid)
        bar_ts_iso: Optional[str] = None
        try:
            bar_ts_iso = pd.to_datetime(df.index[-1], utc=True).isoformat()
        except Exception:
            bar_ts_iso = None
        return {"mid": mid, "high": high, "low": low, "bar_timestamp_utc": bar_ts_iso}

    def _download_yfinance_bars(self, yf_tickers: List[str], period: str, interval: str) -> Dict[str, Dict[str, float]]:
        try:
            import yfinance as yf
        except ImportError as exc:
            raise RuntimeError(
                "yfinance is not installed and no custom quote_provider was provided"
            ) from exc

        if not yf_tickers:
            return {}

        try:
            raw_data = yf.download(
                tickers=yf_tickers,
                period=period,
                interval=interval,
                progress=False,
                group_by="ticker",
                auto_adjust=False,
            )
        except Exception as exc:
            logger.warning(f"yfinance {interval} quote download failed for {yf_tickers}: {exc}")
            return {}

        extracted: Dict[str, Dict[str, float]] = {}
        single = len(yf_tickers) == 1
        for yf_t in yf_tickers:
            bar = self._extract_latest_bar(raw_data, yf_t, single_ticker=single)
            if bar is not None:
                extracted[yf_t] = bar
        return extracted

    def _default_yfinance_quotes(self, tickers: List[str]) -> Dict[str, Dict[str, float]]:
        if not tickers:
            return {}

        ticker_map = {t: _normalize_ticker(t) for t in tickers}
        unique_yf = list(dict.fromkeys(ticker_map.values()))

        bars_by_yf = self._download_yfinance_bars(unique_yf, period="1d", interval="1m")
        missing_yf = [t for t in unique_yf if t not in bars_by_yf]
        if missing_yf:
            fallback_5m = self._download_yfinance_bars(missing_yf, period="5d", interval="5m")
            bars_by_yf.update(fallback_5m)

        quotes: Dict[str, Dict[str, float]] = {}
        for orig_ticker, yf_ticker in ticker_map.items():
            bar = bars_by_yf.get(yf_ticker)
            if bar is None:
                continue
            mid = float(bar["mid"])
            pip_size = _get_pip_size(orig_ticker)
            spread_price = get_spread_price(yf_ticker, pip_size)
            half_spread = spread_price / 2.0
            bid = mid - half_spread
            ask = mid + half_spread
            quotes[orig_ticker] = {
                "bid": float(bid),
                "ask": float(ask),
                "mid": float(mid),
                "high": max(float(bar["high"]), mid),
                "low": min(float(bar["low"]), mid),
                "bar_timestamp_utc": bar.get("bar_timestamp_utc"),
            }
        return quotes

    @staticmethod
    def _normalize_quote(ticker: str, raw_q: Dict[str, Any]) -> Dict[str, float]:
        if not isinstance(raw_q, dict):
            raise ValueError(f"Invalid quote payload for {ticker}: expected dict")

        has_bid = raw_q.get("bid") is not None
        has_ask = raw_q.get("ask") is not None
        has_mid = raw_q.get("mid") is not None

        if has_bid and has_ask:
            bid = float(raw_q["bid"])
            ask = float(raw_q["ask"])
            mid = float(raw_q["mid"]) if has_mid else (bid + ask) / 2.0
        elif has_mid or raw_q.get("close") is not None or raw_q.get("price") is not None:
            mid = float(raw_q["mid"] if has_mid else raw_q.get("close", raw_q.get("price")))
            spread_price = get_spread_price(ticker, _get_pip_size(ticker))
            half_spread = spread_price / 2.0
            bid = float(raw_q["bid"]) if has_bid else mid - half_spread
            ask = float(raw_q["ask"]) if has_ask else mid + half_spread
        else:
            raise ValueError(f"Quote for {ticker} missing bid/ask or mid price: {raw_q}")

        if bid > ask:
            bid, ask = ask, bid

        high = float(raw_q["high"]) if raw_q.get("high") is not None else max(mid, ask)
        low = float(raw_q["low"]) if raw_q.get("low") is not None else min(mid, bid)

        for key, val in (("bid", bid), ("ask", ask), ("mid", mid), ("high", high), ("low", low)):
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"Invalid quote field {key}={val} for {ticker}")

        return {
            "bid": bid,
            "ask": ask,
            "mid": mid,
            "high": high,
            "low": low,
        }

    def get_quotes(self, tickers: List[str]) -> Dict[str, Dict[str, float]]:
        if not tickers:
            return {}
        raw_quotes = (
            self._quote_provider(list(tickers))
            if self._quote_provider is not None
            else self._default_yfinance_quotes(list(tickers))
        )
        normalized: Dict[str, Dict[str, float]] = {}
        for ticker in tickers:
            if ticker in raw_quotes and raw_quotes[ticker] is not None:
                normalized[ticker] = self._normalize_quote(ticker, raw_quotes[ticker])
        if normalized:
            self._last_quotes.update(normalized)
        return normalized

    def place_market_order(
        self,
        ticker: str,
        symbol: str,
        direction: str,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        lot_size: float,
        risk_amount: float,
        risk_pips: float,
        spread_pips: float,
        now_utc: Optional[Union[datetime, str]] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        entry_px = _validate_positive_finite(entry_price, "entry_price")
        sl_px = _validate_positive_finite(stop_loss, "stop_loss")
        tp_px = _validate_positive_finite(take_profit, "take_profit")
        lots = _validate_positive_finite(lot_size, "lot_size")
        risk_usd = _validate_non_negative_finite(risk_amount, "risk_amount")
        risk_p = _validate_positive_finite(risk_pips, "risk_pips")
        spread_p = _validate_non_negative_finite(spread_pips, "spread_pips")
        norm_dir = _validate_order_levels(direction, entry_px, sl_px, tp_px)

        with self._db.transaction():
            order_id = self._db.create_order(
                ticker=ticker,
                symbol=symbol,
                direction=norm_dir,
                order_type="MARKET",
                status="FILLED",
                entry_price=entry_px,
                stop_loss=sl_px,
                take_profit=tp_px,
                lot_size=lots,
                risk_amount=risk_usd,
                risk_pips=risk_p,
                spread_pips=spread_p,
                created_at_utc=now_utc,
                filled_at_utc=now_utc if now_utc is not None else None,
                meta=meta,
            )
            position_id = self._db.create_position(
                order_id=order_id,
                ticker=ticker,
                symbol=symbol,
                direction=norm_dir,
                entry_price=entry_px,
                initial_sl=sl_px,
                take_profit=tp_px,
                lot_size=lots,
                risk_amount=risk_usd,
                risk_pips=risk_p,
                spread_pips=spread_p,
                current_sl=sl_px,
                status="OPEN",
                breakeven_moved=False,
                opened_at_utc=now_utc,
                meta=meta,
            )
            self._db.log_event(
                event_type="ORDER_FILLED",
                message=f"Market {norm_dir} {symbol} @ {entry_px} (lots={lots}, SL={sl_px}, TP={tp_px})",
                ticker=ticker,
                payload={
                    "order_id": order_id,
                    "position_id": position_id,
                    "direction": norm_dir,
                    "entry_price": entry_px,
                    "stop_loss": sl_px,
                    "take_profit": tp_px,
                    "lot_size": lots,
                    "risk_amount": risk_usd,
                    "risk_pips": risk_p,
                },
                timestamp_utc=now_utc,
            )
            order = self._db.get_order(order_id)
            position = self._db.get_position(position_id)

        return {
            "order_id": order_id,
            "position_id": position_id,
            "status": "FILLED",
            "ticker": ticker,
            "symbol": symbol,
            "direction": norm_dir,
            "order_type": "MARKET",
            "entry_price": entry_px,
            "stop_loss": sl_px,
            "take_profit": tp_px,
            "lot_size": lots,
            "risk_amount": risk_usd,
            "risk_pips": risk_p,
            "spread_pips": spread_p,
            "order": order,
            "position": position,
        }

    def place_limit_order(
        self,
        ticker: str,
        symbol: str,
        direction: str,
        limit_price: float,
        stop_loss: float,
        take_profit: float,
        lot_size: float,
        risk_amount: float,
        risk_pips: float,
        spread_pips: float,
        expires_at_utc: Union[datetime, str],
        now_utc: Optional[Union[datetime, str]] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        limit_px = _validate_positive_finite(limit_price, "limit_price")
        sl_px = _validate_positive_finite(stop_loss, "stop_loss")
        tp_px = _validate_positive_finite(take_profit, "take_profit")
        lots = _validate_positive_finite(lot_size, "lot_size")
        risk_usd = _validate_non_negative_finite(risk_amount, "risk_amount")
        risk_p = _validate_positive_finite(risk_pips, "risk_pips")
        spread_p = _validate_non_negative_finite(spread_pips, "spread_pips")
        norm_dir = _validate_order_levels(direction, limit_px, sl_px, tp_px)

        pip_size = _get_pip_size(ticker, symbol)
        spread_price = spread_p * pip_size
        if norm_dir == "SHORT" and (sl_px - limit_px) <= spread_price + 1e-12:
            raise ValueError(
                f"SHORT LIMIT stop_loss ({sl_px}) - limit_price ({limit_px}) must exceed spread ({spread_price:.6f})"
            )
        if pip_size > 0.0:
            exact_risk_p = round(abs(limit_px - sl_px) / pip_size, 2)
            if exact_risk_p > 0.0:
                risk_p = exact_risk_p

        if expires_at_utc is None:
            raise ValueError("expires_at_utc is required for LIMIT orders")

        with self._db.transaction():
            order_id = self._db.create_order(
                ticker=ticker,
                symbol=symbol,
                direction=norm_dir,
                order_type="LIMIT",
                status="PENDING",
                entry_price=limit_px,
                stop_loss=sl_px,
                take_profit=tp_px,
                lot_size=lots,
                risk_amount=risk_usd,
                risk_pips=risk_p,
                spread_pips=spread_p,
                created_at_utc=now_utc,
                expires_at_utc=expires_at_utc,
                meta=meta,
            )
            order = self._db.get_order(order_id)
            self._db.log_event(
                event_type="ORDER_PLACED",
                message=f"Limit {norm_dir} {symbol} @ {limit_px} (lots={lots}, SL={sl_px}, TP={tp_px})",
                ticker=ticker,
                payload={
                    "order_id": order_id,
                    "direction": norm_dir,
                    "limit_price": limit_px,
                    "stop_loss": sl_px,
                    "take_profit": tp_px,
                    "lot_size": lots,
                    "risk_amount": risk_usd,
                    "risk_pips": risk_p,
                    "expires_at_utc": order["expires_at_utc"] if order else None,
                },
                timestamp_utc=now_utc,
            )

        return {
            "order_id": order_id,
            "status": "PENDING",
            "ticker": ticker,
            "symbol": symbol,
            "direction": norm_dir,
            "order_type": "LIMIT",
            "entry_price": limit_px,
            "stop_loss": sl_px,
            "take_profit": tp_px,
            "lot_size": lots,
            "risk_amount": risk_usd,
            "risk_pips": risk_p,
            "spread_pips": spread_p,
            "expires_at_utc": order["expires_at_utc"] if order else None,
            "order": order,
        }

    def fill_limit_order(
        self,
        order_id: int,
        fill_price: Optional[float] = None,
        now_utc: Optional[Union[datetime, str]] = None,
    ) -> Dict[str, Any]:
        """Активирует ожидающий LIMIT ордер и создает открытую позицию."""
        with self._db.transaction():
            order = self._db.get_order(order_id)
            if order is None:
                raise ValueError(f"Order {order_id} not found")
            if order["order_type"] != "LIMIT":
                raise ValueError(f"Order {order_id} is {order['order_type']}, expected LIMIT")
            if order["status"] != "PENDING":
                raise ValueError(f"Order {order_id} is {order['status']}, expected PENDING")

            actual_entry = (
                _validate_positive_finite(fill_price, "fill_price")
                if fill_price is not None
                else float(order["entry_price"])
            )
            _validate_order_levels(
                order["direction"],
                actual_entry,
                float(order["stop_loss"]),
                float(order["take_profit"]),
            )

            self._db.update_order_status(
                order_id=order_id,
                status="FILLED",
                filled_at_utc=now_utc if now_utc is not None else None,
                entry_price=actual_entry,
            )
            position_id = self._db.create_position(
                order_id=order_id,
                ticker=order["ticker"],
                symbol=order["symbol"],
                direction=order["direction"],
                entry_price=actual_entry,
                initial_sl=float(order["stop_loss"]),
                take_profit=float(order["take_profit"]),
                lot_size=float(order["lot_size"]),
                risk_amount=float(order["risk_amount"]),
                risk_pips=float(order["risk_pips"]),
                spread_pips=float(order["spread_pips"]),
                current_sl=float(order["stop_loss"]),
                status="OPEN",
                breakeven_moved=False,
                opened_at_utc=now_utc,
                meta=order.get("meta"),
                meta_json=order.get("meta_json"),
            )
            self._db.log_event(
                event_type="LIMIT_FILLED",
                message=f"Limit #{order_id} {order['direction']} {order['symbol']} filled @ {actual_entry}",
                ticker=order["ticker"],
                payload={"order_id": order_id, "position_id": position_id, "fill_price": actual_entry},
                timestamp_utc=now_utc,
            )
            updated_order = self._db.get_order(order_id)
            position = self._db.get_position(position_id)

        return {
            "order_id": order_id,
            "position_id": position_id,
            "status": "FILLED",
            "entry_price": actual_entry,
            "order": updated_order,
            "position": position,
        }

    def cancel_order(
        self,
        order_id: int,
        reason: str,
        now_utc: Optional[Union[datetime, str]] = None,
    ) -> bool:
        with self._db.transaction():
            order = self._db.get_order(order_id)
            if order is None or order["status"] != "PENDING":
                return False

            updated = self._db.update_order_status(
                order_id=order_id,
                status="CANCELLED",
                cancel_reason=reason,
            )
            if updated:
                self._db.log_event(
                    event_type="ORDER_CANCELLED",
                    message=f"Order #{order_id} ({order['symbol']}) cancelled: {reason}",
                    ticker=order["ticker"],
                    payload={"order_id": order_id, "reason": reason},
                    timestamp_utc=now_utc,
                )
            return updated

    def expire_order(
        self,
        order_id: int,
        reason: str = "TTL_EXPIRED",
        now_utc: Optional[Union[datetime, str]] = None,
    ) -> bool:
        """Переводит просроченный PENDING ордер в статус EXPIRED."""
        with self._db.transaction():
            order = self._db.get_order(order_id)
            if order is None or order["status"] != "PENDING":
                return False

            updated = self._db.update_order_status(
                order_id=order_id,
                status="EXPIRED",
                cancel_reason=reason,
            )
            if updated:
                self._db.log_event(
                    event_type="ORDER_EXPIRED",
                    message=f"Order #{order_id} ({order['symbol']}) expired: {reason}",
                    ticker=order["ticker"],
                    payload={"order_id": order_id, "reason": reason},
                    timestamp_utc=now_utc,
                )
            return updated

    def modify_position_sl(
        self,
        position_id: int,
        new_sl: float,
        breakeven_moved: bool = True,
    ) -> bool:
        sl_px = _validate_positive_finite(new_sl, "new_sl")
        with self._db.transaction():
            pos = self._db.get_position(position_id)
            if pos is None or pos["status"] != "OPEN":
                return False

            old_sl = float(pos["current_sl"])
            updated = self._db.update_position_sl(
                pos_id=position_id,
                new_sl=sl_px,
                breakeven_moved=breakeven_moved,
            )
            if updated:
                self._db.log_event(
                    event_type="SL_MODIFIED",
                    message=(
                        f"Position #{position_id} ({pos['symbol']}) SL moved "
                        f"{old_sl} -> {sl_px} (breakeven={bool(breakeven_moved)})"
                    ),
                    ticker=pos["ticker"],
                    payload={
                        "position_id": position_id,
                        "old_sl": old_sl,
                        "new_sl": sl_px,
                        "breakeven_moved": bool(breakeven_moved),
                    },
                )
            return updated

    def close_position(
        self,
        position_id: int,
        exit_price: float,
        exit_reason: str,
        now_utc: Optional[Union[datetime, str]] = None,
    ) -> Dict[str, Any]:
        exit_px = _validate_positive_finite(exit_price, "exit_price")

        with self._db.transaction():
            pos = self._db.get_position(position_id)
            if pos is None:
                raise ValueError(f"Position {position_id} not found")
            if pos["status"] != "OPEN":
                raise ValueError(f"Position {position_id} is already {pos['status']}")

            pip_size = _get_pip_size(pos["ticker"], pos["symbol"])
            entry_px = float(pos["entry_price"])
            if pos["direction"] == "LONG":
                price_diff = exit_px - entry_px
            else:
                price_diff = entry_px - exit_px

            raw_pnl_pips = price_diff / pip_size
            pnl_pips = round(raw_pnl_pips, 2)

            risk_pips = float(pos["risk_pips"])
            initial_risk_price = abs(entry_px - float(pos["initial_sl"]))
            # Используем реальную дистанцию до initial_sl (1.0R при срабатывании SL), чтобы спред не искажал R-кратность
            if initial_risk_price > 1e-12:
                pnl_r = round(price_diff / initial_risk_price, 4)
            elif risk_pips > 0.0:
                pnl_r = round(raw_pnl_pips / risk_pips, 4)
            else:
                pnl_r = 0.0

            risk_amount = float(pos["risk_amount"])
            pnl_usd = round(pnl_r * risk_amount, 2)

            closed_ok = self._db.close_position(
                pos_id=position_id,
                exit_price=exit_px,
                exit_reason=exit_reason,
                pnl_pips=pnl_pips,
                pnl_r=pnl_r,
                pnl_usd=pnl_usd,
                commission=0.0,
                swap=0.0,
                closed_at_utc=now_utc,
            )
            if not closed_ok:
                raise RuntimeError(f"Failed to close position {position_id}")

            state = self._db.get_account_state()
            new_balance = round(float(state["balance"]) + pnl_usd, 2)
            new_daily_pnl = round(float(state["daily_pnl"]) + pnl_usd, 2)
            prev_losses = int(state["consecutive_losses"])

            if pnl_r < 0.0 or (pnl_r == 0.0 and pnl_usd < 0.0):
                new_losses = prev_losses + 1
            elif pnl_r > 0.0 or pnl_usd > 0.0:
                new_losses = 0
            else:
                new_losses = prev_losses

            updated_account = self._db.update_account_state(
                balance=new_balance,
                daily_pnl=new_daily_pnl,
                consecutive_losses=new_losses,
                updated_at_utc=now_utc,
            )
            closed_pos = self._db.get_position(position_id)

            self._db.log_event(
                event_type="POSITION_CLOSED",
                message=(
                    f"Position #{position_id} ({pos['symbol']}) closed by {exit_reason} @ {exit_px}: "
                    f"{pnl_pips:+.2f}p ({pnl_r:+.2f}R / ${pnl_usd:+.2f})"
                ),
                ticker=pos["ticker"],
                payload={
                    "position_id": position_id,
                    "exit_price": exit_px,
                    "exit_reason": exit_reason,
                    "pnl_pips": pnl_pips,
                    "pnl_r": pnl_r,
                    "pnl_usd": pnl_usd,
                    "balance": updated_account["balance"],
                    "daily_pnl": updated_account["daily_pnl"],
                    "consecutive_losses": updated_account["consecutive_losses"],
                },
                timestamp_utc=now_utc,
            )

        return {
            "position_id": position_id,
            "ticker": pos["ticker"],
            "symbol": pos["symbol"],
            "direction": pos["direction"],
            "status": "CLOSED",
            "entry_price": entry_px,
            "exit_price": exit_px,
            "exit_reason": exit_reason,
            "pnl_pips": pnl_pips,
            "pnl_r": pnl_r,
            "pnl_usd": pnl_usd,
            "commission": 0.0,
            "swap": 0.0,
            "closed_at_utc": closed_pos["closed_at_utc"] if closed_pos else None,
            "balance": updated_account["balance"],
            "daily_pnl": updated_account["daily_pnl"],
            "consecutive_losses": updated_account["consecutive_losses"],
            "position": closed_pos,
            "account": updated_account,
        }

    def get_open_positions(self) -> List[Dict[str, Any]]:
        positions = self._db.get_open_positions()
        if not positions:
            return []
        quotes: Dict[str, Dict[str, float]] = dict(self._last_quotes)
        if self._quote_provider is not None:
            try:
                tickers = list(dict.fromkeys(str(p["ticker"]) for p in positions if p.get("ticker")))
                if tickers:
                    quotes.update(self.get_quotes(tickers))
            except Exception:
                pass
        enriched: List[Dict[str, Any]] = []
        for pos in positions:
            item = dict(pos)
            q = quotes.get(str(item.get("ticker", "")))
            upnl = self._compute_position_unrealized_pnl(item, q)
            if upnl is not None:
                item["unrealized_pnl"] = upnl
            if q:
                is_long = str(item.get("direction", "")).upper() == "LONG"
                cur_px = q.get("bid") if is_long else q.get("ask")
                if cur_px is not None:
                    item["current_price"] = float(cur_px)
            enriched.append(item)
        return enriched

    def get_pending_orders(self) -> List[Dict[str, Any]]:
        return self._db.get_pending_orders()
