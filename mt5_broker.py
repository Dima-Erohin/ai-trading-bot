import logging
import math
import os
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional, Tuple

import config
from broker import BaseBroker
from storage import TradeDatabase

logger = logging.getLogger("MT5Broker")

try:
    import MetaTrader5 as mt5
except ImportError:  # pragma: no cover - non-Windows or missing package
    mt5 = None  # type: ignore


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_ticker_base(ticker: str) -> str:
    return ticker.strip().upper().replace("=X", "").replace("/", "")


def _pip_size(ticker: str) -> float:
    return 0.01 if "JPY" in ticker.upper() else 0.0001


class MT5Broker(BaseBroker):
    """
    Боевой/Demo брокерский адаптер для MetaTrader 5 (Windows).

    Особенности безопасности и надежности:
    - По умолчанию разрешает подключение ТОЛЬКО к Demo-счету (ACCOUNT_TRADE_MODE_DEMO).
      Для реального счета требуется явный флаг allow_live=True (--allow-live).
    - Автоматически находит символы брокера с любыми суффиксами (EURUSD, EURUSD.m, EURUSDm и т.д.).
    - Выставляет серверные SL/TP, лимитные ордера с TTL и переносит SL в безубыток на сервере брокера.
    - Синхронизирует локальную SQLite БД (TradeDatabase) с фактическими позициями/сделками MT5.
    """

    def __init__(
        self,
        db: TradeDatabase,
        terminal_path: Optional[str] = None,
        login: Optional[int] = None,
        password: Optional[str] = None,
        server: Optional[str] = None,
        magic_number: Optional[int] = None,
        allow_live: bool = False,
        deviation: int = 20,
    ):
        if mt5 is None:
            raise RuntimeError(
                "Пакет MetaTrader5 не установлен. Установите его в Windows Python 3.11/3.12: "
                "pip install MetaTrader5"
            )

        self.db = db
        self.terminal_path = terminal_path or os.getenv("MT5_TERMINAL_PATH") or getattr(config, "MT5_TERMINAL_PATH", None)
        self.magic_number = int(magic_number if magic_number is not None else getattr(config, "MT5_MAGIC_NUMBER", 20261209))
        self.allow_live = bool(allow_live)
        self.deviation = int(deviation)

        env_login = os.getenv("MT5_LOGIN")
        self.login = login if login is not None else (int(env_login) if env_login else None)
        self.password = password or os.getenv("MT5_PASSWORD") or None
        self.server = server or os.getenv("MT5_SERVER") or None

        self._symbol_map: Dict[str, str] = {}
        self._connected = False
        self.connect()

    def connect(self) -> Dict[str, Any]:
        """Инициализирует подключение к терминалу MT5 и проверяет Demo-режим."""
        init_kwargs: Dict[str, Any] = {}
        if self.terminal_path:
            init_kwargs["path"] = self.terminal_path
        if self.login and self.password and self.server:
            init_kwargs["login"] = self.login
            init_kwargs["password"] = self.password
            init_kwargs["server"] = self.server

        if not mt5.initialize(**init_kwargs):
            err = mt5.last_error()
            raise RuntimeError(
                f"Не удалось подключиться к MetaTrader 5 (path={self.terminal_path}): {err}. "
                "Убедитесь, что терминал MT5 установлен и выполнен вход в торговый счет."
            )

        acc = mt5.account_info()
        if acc is None:
            err = mt5.last_error()
            mt5.shutdown()
            raise RuntimeError(f"MT5 запущен, но account_info() вернул None (выполните вход в счет): {err}")

        is_demo = acc.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO
        if not is_demo and not self.allow_live:
            mode_name = "REAL" if acc.trade_mode == mt5.ACCOUNT_TRADE_MODE_REAL else str(acc.trade_mode)
            mt5.shutdown()
            raise RuntimeError(
                f"ЗАЩИТА: MT5 подключен к счету режима {mode_name} (login={acc.login}, server={acc.server}). "
                "По умолчанию разрешен только DEMO-счет. Для реального счета передайте --allow-live."
            )

        term = mt5.terminal_info()
        if term is not None and not term.trade_allowed:
            logger.warning(
                "В терминале MT5 отключена 'Алгоритмическая торговля' (trade_allowed=False). "
                "Котировки и чтение счета работают, но выставление ордеров будет отклонено до включения кнопки Algo Trading."
            )

        self._connected = True
        self._build_symbol_cache()

        # Синхронизируем баланс в локальной БД с реальным балансом счета MT5
        self.db.reset_daily_counters_if_new_day(_utc_now())
        state = self.db.get_account_state()
        updates: Dict[str, Any] = {"balance": float(acc.balance)}
        if abs(float(state.get("daily_start_balance", 0.0)) - float(state.get("initial_balance", 0.0))) < 1e-6 and float(state.get("daily_pnl", 0.0)) == 0.0:
            updates["daily_start_balance"] = float(acc.balance)
        self.db.update_account_state(**updates)

        logger.info(
            f"[MT5Broker] Подключено к MT5: login={acc.login} | server={acc.server} | "
            f"mode={'DEMO' if is_demo else 'LIVE'} | balance={acc.balance:.2f} {acc.currency} | "
            f"leverage=1:{acc.leverage} | trade_allowed={bool(term.trade_allowed) if term else False}"
        )
        return {
            "login": acc.login,
            "server": acc.server,
            "company": acc.company,
            "currency": acc.currency,
            "balance": float(acc.balance),
            "equity": float(acc.equity),
            "leverage": int(acc.leverage),
            "is_demo": is_demo,
            "trade_allowed": bool(term.trade_allowed) if term else False,
            "symbols_count": len(self._symbol_map),
        }

    def disconnect(self) -> None:
        if self._connected and mt5 is not None:
            mt5.shutdown()
            self._connected = False

    def _build_symbol_cache(self) -> None:
        symbols = mt5.symbols_get()
        if not symbols:
            return
        names = [s.name for s in symbols]
        self._all_broker_symbols = names
        self._symbol_map = {}

    def resolve_symbol(self, ticker: str) -> Optional[str]:
        """Сопоставляет тикер Yahoo ('EURUSD=X' / 'EUR/USD') с реальным символом брокера MT5."""
        base = _normalize_ticker_base(ticker)
        if base in self._symbol_map:
            return self._symbol_map[base]

        all_syms = getattr(self, "_all_broker_symbols", [])
        # 1. Точное совпадение (EURUSD)
        for name in all_syms:
            if name.upper() == base:
                mt5.symbol_select(name, True)
                self._symbol_map[base] = name
                return name
        # 2. Совпадение с суффиксом брокера (EURUSD.m, EURUSDm, EURUSD_raw, EURUSD+)
        candidates = [name for name in all_syms if name.upper().startswith(base) and len(name) <= len(base) + 6]
        if candidates:
            candidates.sort(key=len)
            chosen = candidates[0]
            mt5.symbol_select(chosen, True)
            self._symbol_map[base] = chosen
            return chosen
        return None

    @staticmethod
    def _pick_filling_mode(sym_info: Any) -> int:
        # Bitmask in MT5 symbol_info.filling_mode: 1 = FOK, 2 = IOC
        filling = getattr(sym_info, "filling_mode", 0)
        if filling & 1:
            return mt5.ORDER_FILLING_FOK
        if filling & 2:
            return mt5.ORDER_FILLING_IOC
        return mt5.ORDER_FILLING_RETURN

    @staticmethod
    def _normalize_volume(sym_info: Any, lot_size: float) -> float:
        vmin = float(getattr(sym_info, "volume_min", 0.01) or 0.01)
        vmax = float(getattr(sym_info, "volume_max", 100.0) or 100.0)
        vstep = float(getattr(sym_info, "volume_step", 0.01) or 0.01)
        clamped = max(vmin, min(float(lot_size), vmax))
        steps = round((clamped - vmin) / vstep)
        vol = vmin + steps * vstep
        decimals = max(0, len(f"{vstep:.8f}".rstrip("0").split(".")[-1]))
        return round(max(vmin, min(vol, vmax)), decimals)

    def get_account_info(self) -> Dict[str, Any]:
        acc = mt5.account_info()
        state = self.db.get_account_state()
        if acc is not None:
            balance = float(acc.balance)
            equity = float(acc.equity)
            self.db.update_account_state(balance=balance)
            state["balance"] = balance
            state["equity"] = equity
            state["currency"] = acc.currency
            state["login"] = acc.login
            state["server"] = acc.server
            state["is_demo"] = (acc.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO)
        return state

    def get_quotes(self, tickers: List[str]) -> Dict[str, Dict[str, float]]:
        quotes: Dict[str, Dict[str, float]] = {}
        for ticker in tickers:
            sym = self.resolve_symbol(ticker)
            if not sym:
                logger.warning(f"[MT5Broker] Символ {ticker} не найден у брокера MT5.")
                continue
            tick = mt5.symbol_info_tick(sym)
            if tick is None or tick.bid <= 0 or tick.ask <= 0:
                continue
            bid = float(tick.bid)
            ask = float(tick.ask)
            mid = (bid + ask) / 2.0
            high, low = ask, bid
            rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M1, 0, 1)
            if rates is not None and len(rates) > 0:
                high = max(high, float(rates[0]["high"]))
                low = min(low, float(rates[0]["low"]))
            spread_pips = round((ask - bid) / _pip_size(ticker), 2)
            quotes[ticker] = {
                "broker_symbol": sym,
                "bid": bid,
                "ask": ask,
                "mid": mid,
                "high": high,
                "low": low,
                "spread_pips": spread_pips,
            }
        return quotes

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
        now_utc: Optional[datetime] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        now = now_utc or _utc_now()
        sym = self.resolve_symbol(ticker)
        if not sym:
            raise RuntimeError(f"Символ {ticker} не найден в MT5")

        sym_info = mt5.symbol_info(sym)
        tick = mt5.symbol_info_tick(sym)
        if sym_info is None or tick is None:
            raise RuntimeError(f"Нет котировки MT5 для {sym}")

        digits = int(sym_info.digits)
        vol = self._normalize_volume(sym_info, lot_size)
        is_long = direction.upper() == "LONG"
        order_type = mt5.ORDER_TYPE_BUY if is_long else mt5.ORDER_TYPE_SELL
        exec_price = float(tick.ask if is_long else tick.bid)
        sl_price = round(float(stop_loss), digits)
        tp_price = round(float(take_profit), digits)

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": sym,
            "volume": vol,
            "type": order_type,
            "price": exec_price,
            "sl": sl_price,
            "tp": tp_price,
            "deviation": self.deviation,
            "magic": self.magic_number,
            "comment": "KronosAI",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._pick_filling_mode(sym_info),
        }

        result = mt5.order_send(request)
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            code = getattr(result, "retcode", None)
            comment = getattr(result, "comment", mt5.last_error())
            raise RuntimeError(f"MT5 market order отклонен для {sym}: retcode={code}, comment={comment}")

        fill_price = float(result.price) if result.price > 0 else exec_price
        mt5_ticket = int(result.order)
        full_meta = dict(meta or {})
        full_meta.update({"mt5_ticket": mt5_ticket, "broker_symbol": sym})

        order_id = self.db.create_order(
            ticker=ticker,
            symbol=symbol,
            direction=direction.upper(),
            order_type="MARKET",
            status="FILLED",
            entry_price=fill_price,
            stop_loss=sl_price,
            take_profit=tp_price,
            lot_size=vol,
            risk_amount=risk_amount,
            risk_pips=risk_pips,
            spread_pips=spread_pips,
            created_at_utc=now,
            filled_at_utc=now,
            meta=full_meta,
        )
        pos_id = self.db.create_position(
            order_id=order_id,
            ticker=ticker,
            symbol=symbol,
            direction=direction.upper(),
            entry_price=fill_price,
            initial_sl=sl_price,
            current_sl=sl_price,
            take_profit=tp_price,
            lot_size=vol,
            risk_amount=risk_amount,
            risk_pips=risk_pips,
            spread_pips=spread_pips,
            opened_at_utc=now,
            meta=full_meta,
        )
        logger.info(
            f"[MT5Broker] Открыт {direction} {sym} (ticket={mt5_ticket}, pos_id={pos_id}) "
            f"@ {fill_price:.{digits}f} | SL={sl_price:.{digits}f} | TP={tp_price:.{digits}f} | vol={vol}"
        )
        return self.db.get_position(pos_id)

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
        expires_at_utc: datetime,
        now_utc: Optional[datetime] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        now = now_utc or _utc_now()
        sym = self.resolve_symbol(ticker)
        if not sym:
            raise RuntimeError(f"Символ {ticker} не найден в MT5")

        sym_info = mt5.symbol_info(sym)
        if sym_info is None:
            raise RuntimeError(f"Нет symbol_info MT5 для {sym}")

        digits = int(sym_info.digits)
        vol = self._normalize_volume(sym_info, lot_size)
        is_long = direction.upper() == "LONG"
        order_type = mt5.ORDER_TYPE_BUY_LIMIT if is_long else mt5.ORDER_TYPE_SELL_LIMIT
        lim_price = round(float(limit_price), digits)
        sl_price = round(float(stop_loss), digits)
        tp_price = round(float(take_profit), digits)

        request = {
            "action": mt5.TRADE_ACTION_PENDING,
            "symbol": sym,
            "volume": vol,
            "type": order_type,
            "price": lim_price,
            "sl": sl_price,
            "tp": tp_price,
            "magic": self.magic_number,
            "comment": "KronosAI_Limit",
            "type_time": mt5.ORDER_TIME_SPECIFIED,
            "expiration": int(expires_at_utc.timestamp()),
            "type_filling": self._pick_filling_mode(sym_info),
        }

        result = mt5.order_send(request)
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            code = getattr(result, "retcode", None)
            comment = getattr(result, "comment", mt5.last_error())
            raise RuntimeError(f"MT5 limit order отклонен для {sym}: retcode={code}, comment={comment}")

        mt5_order_ticket = int(result.order)
        full_meta = dict(meta or {})
        full_meta.update({"mt5_order_ticket": mt5_order_ticket, "broker_symbol": sym})

        order_id = self.db.create_order(
            ticker=ticker,
            symbol=symbol,
            direction=direction.upper(),
            order_type="LIMIT",
            status="PENDING",
            entry_price=lim_price,
            stop_loss=sl_price,
            take_profit=tp_price,
            lot_size=vol,
            risk_amount=risk_amount,
            risk_pips=risk_pips,
            spread_pips=spread_pips,
            created_at_utc=now,
            expires_at_utc=expires_at_utc,
            meta=full_meta,
        )
        logger.info(
            f"[MT5Broker] Выставлен {direction} LIMIT {sym} (ticket={mt5_order_ticket}, order_id={order_id}) "
            f"@ {lim_price:.{digits}f} | SL={sl_price:.{digits}f} | TP={tp_price:.{digits}f}"
        )
        return self.db.get_order(order_id)

    def cancel_order(self, order_id: int, reason: str, now_utc: Optional[datetime] = None) -> bool:
        order = self.db.get_order(order_id)
        if not order:
            return False
        meta = order.get("meta") or {}
        mt5_ticket = meta.get("mt5_order_ticket")
        if mt5_ticket:
            req = {"action": mt5.TRADE_ACTION_REMOVE, "order": int(mt5_ticket)}
            res = mt5.order_send(req)
            if res is None or res.retcode not in (mt5.TRADE_RETCODE_DONE, mt5.TRADE_RETCODE_INVALID_ORDER):
                logger.warning(f"[MT5Broker] Ошибка отмены ордера MT5 #{mt5_ticket}: {getattr(res, 'comment', mt5.last_error())}")
        status = "EXPIRED" if "EXPIRED" in reason.upper() else "CANCELLED"
        return self.db.update_order_status(order_id, status=status, cancel_reason=reason)

    def modify_position_sl(self, position_id: int, new_sl: float, breakeven_moved: bool = True) -> bool:
        pos = self.db.get_position(position_id)
        if not pos or pos.get("status") != "OPEN":
            return False
        meta = pos.get("meta") or {}
        mt5_ticket = meta.get("mt5_ticket")
        sym = meta.get("broker_symbol") or self.resolve_symbol(pos["ticker"])
        if not mt5_ticket or not sym:
            return False
        sym_info = mt5.symbol_info(sym)
        digits = int(sym_info.digits) if sym_info else 5
        sl_val = round(float(new_sl), digits)
        tp_val = round(float(pos["take_profit"]), digits)

        req = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": int(mt5_ticket),
            "symbol": sym,
            "sl": sl_val,
            "tp": tp_val,
        }
        res = mt5.order_send(req)
        if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
            logger.warning(f"[MT5Broker] Не удалось изменить SL позиции MT5 #{mt5_ticket}: {getattr(res, 'comment', mt5.last_error())}")
            return False
        return self.db.update_position_sl(position_id, new_sl=sl_val, breakeven_moved=breakeven_moved)

    def close_position(
        self,
        position_id: int,
        exit_price: float,
        exit_reason: str,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        now = now_utc or _utc_now()
        pos = self.db.get_position(position_id)
        if not pos or pos.get("status") != "OPEN":
            return pos or {}

        meta = pos.get("meta") or {}
        mt5_ticket = meta.get("mt5_ticket")
        sym = meta.get("broker_symbol") or self.resolve_symbol(pos["ticker"])

        actual_exit = float(exit_price)
        if mt5_ticket and sym:
            # Проверяем, открыта ли еще позиция на сервере MT5 (могла уже закрыться по SL/TP)
            live_positions = mt5.positions_get(ticket=int(mt5_ticket))
            if live_positions:
                lp = live_positions[0]
                sym_info = mt5.symbol_info(sym)
                tick = mt5.symbol_info_tick(sym)
                is_long = pos["direction"].upper() == "LONG"
                close_type = mt5.ORDER_TYPE_SELL if is_long else mt5.ORDER_TYPE_BUY
                close_px = float(tick.bid if is_long else tick.ask) if tick else actual_exit
                req = {
                    "action": mt5.TRADE_ACTION_DEAL,
                    "position": int(mt5_ticket),
                    "symbol": sym,
                    "volume": float(lp.volume),
                    "type": close_type,
                    "price": close_px,
                    "deviation": self.deviation,
                    "magic": self.magic_number,
                    "comment": f"Kronos_{exit_reason}",
                    "type_time": mt5.ORDER_TIME_GTC,
                    "type_filling": self._pick_filling_mode(sym_info) if sym_info else mt5.ORDER_FILLING_IOC,
                }
                res = mt5.order_send(req)
                if res is not None and res.retcode == mt5.TRADE_RETCODE_DONE and res.price > 0:
                    actual_exit = float(res.price)

        entry = float(pos["entry_price"])
        is_long = pos["direction"].upper() == "LONG"
        diff = (actual_exit - entry) if is_long else (entry - actual_exit)
        pip = _pip_size(pos["ticker"])
        pnl_pips = round(diff / pip, 2)
        risk_pips = max(float(pos.get("risk_pips") or 1.0), 1e-6)
        pnl_r = round(pnl_pips / risk_pips, 4)
        pnl_usd = round(pnl_r * float(pos.get("risk_amount") or 0.0), 2)

        self.db.close_position(
            pos_id=position_id,
            exit_price=actual_exit,
            exit_reason=exit_reason,
            pnl_pips=pnl_pips,
            pnl_r=pnl_r,
            pnl_usd=pnl_usd,
            closed_at_utc=now,
        )
        # Обновляем баланс и счетчики из реального MT5 счета
        acc = mt5.account_info()
        state = self.db.get_account_state()
        new_bal = float(acc.balance) if acc is not None else float(state["balance"]) + pnl_usd
        new_daily_pnl = float(state["daily_pnl"]) + pnl_usd
        consec = 0 if pnl_usd > 0 else (int(state["consecutive_losses"]) + 1 if pnl_usd < 0 else int(state["consecutive_losses"]))
        self.db.update_account_state(balance=new_bal, daily_pnl=new_daily_pnl, consecutive_losses=consec)
        return self.db.get_position(position_id)

    def get_open_positions(self) -> List[Dict[str, Any]]:
        return self.db.get_open_positions()

    def get_pending_orders(self) -> List[Dict[str, Any]]:
        return self.db.get_pending_orders()
