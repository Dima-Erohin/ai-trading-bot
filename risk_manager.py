import logging
from typing import Any, Dict, List, Optional, Tuple

import config

try:
    from data_provider import DataProvider as _DataProvider
except ImportError:
    _DataProvider = None

logger = logging.getLogger("RiskManager")

# Ориентировочные курсы базовых валют к USD для аппроксимации стоимости пипса по кросс-парам,
# когда в calculate_position_size передана только котировка самой пары без внешних курсов.
_APPROX_USD_RATES: Dict[str, float] = {
    "USD": 1.0,
    "EUR": 1.08,
    "GBP": 1.27,
    "CHF": 1.13,
    "AUD": 0.65,
    "NZD": 0.60,
    "CAD": 0.72,
    "JPY": 0.0067,
    "SGD": 0.74,
    "HKD": 0.128,
    "CNH": 0.14,
    "CNY": 0.14,
    "PLN": 0.25,
    "SEK": 0.095,
    "NOK": 0.095,
    "MXN": 0.05,
    "ZAR": 0.055,
    "TRY": 0.028,
}

_CLOSED_STATUSES = frozenset({"CLOSED", "CANCELLED", "CANCELED", "EXPIRED", "REJECTED"})


class RiskManager:
    """
    Менеджер риска и капитала для 24/7 автономной торговли на рынке Forex:
    - расчет размера лота под фиксированный % риска на сделку;
    - контроль корреляции валют (не более max_per_currency на одну валюту);
    - ограничение максимального числа открытых позиций и отложенных ордеров;
    - дневной Kill-Switch (просадка за день, серия убытков подряд, ручная пауза).
    """

    STANDARD_LOT_UNITS: float = 100_000.0
    MIN_LOT_SIZE: float = 0.01
    MAX_LOT_SIZE: float = 50.0

    def __init__(
        self,
        risk_per_trade_pct: Optional[float] = None,
        max_open_positions: Optional[int] = None,
        daily_max_loss_pct: Optional[float] = None,
        max_consecutive_losses: Optional[int] = None,
        max_per_currency: Optional[int] = None,
    ):
        self.risk_per_trade_pct: float = float(
            getattr(config, "RISK_PER_TRADE_PCT", 1.0)
            if risk_per_trade_pct is None
            else risk_per_trade_pct
        )
        self.max_open_positions: int = int(
            getattr(config, "MAX_OPEN_POSITIONS", 3)
            if max_open_positions is None
            else max_open_positions
        )
        self.daily_max_loss_pct: float = float(
            getattr(config, "DAILY_MAX_LOSS_PCT", 2.0)
            if daily_max_loss_pct is None
            else daily_max_loss_pct
        )
        self.max_consecutive_losses: int = int(
            getattr(config, "MAX_CONSECUTIVE_LOSSES", 3)
            if max_consecutive_losses is None
            else max_consecutive_losses
        )
        self.max_per_currency: int = int(
            getattr(config, "MAX_PER_CURRENCY", 1)
            if max_per_currency is None
            else max_per_currency
        )

    @staticmethod
    def extract_currencies(ticker: str) -> Tuple[str, str]:
        """
        Извлекает базовую и котируемую валюты из тикера Forex.
        Примеры: 'EURUSD=X' -> ('EUR', 'USD'), 'EUR/USD' -> ('EUR', 'USD'), 'USDJPY=X' -> ('USD', 'JPY').
        """
        if not ticker or not isinstance(ticker, str):
            raise ValueError(f"Некорректный тикер: {ticker!r}")

        clean = ticker.strip().upper()
        if clean.endswith("=X"):
            clean = clean[:-2]
        for sep in ("/", "-", "_", " "):
            clean = clean.replace(sep, "")

        if len(clean) == 6 and clean.isalpha():
            return clean[:3], clean[3:]

        raise ValueError(f"Не удалось извлечь пару валют из тикера: {ticker!r}")

    @staticmethod
    def _extract_item_ticker(item: Dict[str, Any]) -> str:
        """Извлекает тикер из словаря открытой позиции или отложенного ордера."""
        return str(item.get("ticker") or item.get("symbol") or item.get("pair") or "").strip()

    @staticmethod
    def _is_active_entry(item: Dict[str, Any], is_pending: bool = False) -> bool:
        """Проверяет, что запись позиции/ордера относится к активным."""
        if not isinstance(item, dict):
            return False
        status = str(item.get("status", "")).strip().upper()
        if not status:
            return True
        if is_pending and status == "FILLED":
            return False
        return status not in _CLOSED_STATUSES

    @staticmethod
    def _get_pip_size(ticker: str) -> float:
        """Возвращает размер 1 пипса (0.01 для JPY-пар, 0.0001 для остальных)."""
        if _DataProvider is not None:
            return _DataProvider.get_pip_size(ticker)
        return 0.01 if "JPY" in ticker.upper() else 0.0001

    def _estimate_pip_value_per_lot(
        self,
        base: str,
        quote: str,
        ticker: str,
        entry_price: float,
        usd_rates: Optional[Dict[str, float]] = None,
    ) -> float:
        """
        Оценивает стоимость 1 пипса в USD для 1.00 стандартного лота (100 000 ед. базовой валюты).
        """
        pip_size = self._get_pip_size(ticker)

        # Котируемая валюта USD (EURUSD, GBPUSD, AUDUSD, NZDUSD): 100_000 * 0.0001 = $10/пипс
        if quote == "USD":
            return self.STANDARD_LOT_UNITS * pip_size

        # Базовая валюта USD (USDJPY, USDCHF, USDCAD, ...): (pip_size / entry_price) * 100_000
        if base == "USD":
            return (pip_size / entry_price) * self.STANDARD_LOT_UNITS

        # Если переданы точные курсы валют к USD
        if usd_rates:
            if quote in usd_rates and usd_rates[quote] > 0:
                return self.STANDARD_LOT_UNITS * pip_size * float(usd_rates[quote])
            if base in usd_rates and usd_rates[base] > 0:
                return float(usd_rates[base]) * (pip_size / entry_price) * self.STANDARD_LOT_UNITS

        # Кросс-пары: используем цену входа и ориентировочный USD-курс базовой валюты
        base_usd = _APPROX_USD_RATES.get(base, 1.0)
        return base_usd * (pip_size / entry_price) * self.STANDARD_LOT_UNITS

    def calculate_position_size(
        self,
        balance: float,
        ticker: str,
        entry_price: float,
        sl_pips: float,
        risk_pct: Optional[float] = None,
        usd_rates: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Рассчитывает объем позиции в лотах под фиксированный процент риска от баланса.
        """
        eff_risk_pct = self.risk_per_trade_pct if risk_pct is None else float(risk_pct)
        if balance <= 0:
            raise ValueError(f"Баланс должен быть > 0, получено: {balance}")
        if entry_price <= 0:
            raise ValueError(f"Цена входа должна быть > 0, получено: {entry_price}")
        if sl_pips <= 0:
            raise ValueError(f"Stop-Loss в пипсах должен быть > 0, получено: {sl_pips}")
        if eff_risk_pct <= 0:
            raise ValueError(f"Процент риска должен быть > 0, получено: {eff_risk_pct}")

        base, quote = self.extract_currencies(ticker)
        risk_amount = float(balance) * (eff_risk_pct / 100.0)
        pip_value_per_lot = self._estimate_pip_value_per_lot(
            base=base,
            quote=quote,
            ticker=ticker,
            entry_price=float(entry_price),
            usd_rates=usd_rates,
        )

        raw_lots = risk_amount / (float(sl_pips) * pip_value_per_lot)
        lot_size = round(max(self.MIN_LOT_SIZE, min(raw_lots, self.MAX_LOT_SIZE)), 2)

        return {
            "lot_size": lot_size,
            "risk_amount": round(risk_amount, 2),
            "pip_value_per_lot": round(pip_value_per_lot, 4),
        }

    def check_currency_correlation(
        self,
        ticker: str,
        open_positions: Optional[List[Dict[str, Any]]],
        pending_orders: Optional[List[Dict[str, Any]]],
    ) -> Tuple[bool, str]:
        """
        Проверяет экспозицию по отдельным валютам среди открытых позиций и отложенных ордеров.
        Возвращает (allowed: bool, reason: str): False если по базовой или котируемой валюте
        уже достигнут лимит max_per_currency.
        """
        base, quote = self.extract_currencies(ticker)
        currency_counts: Dict[str, int] = {}

        entries: List[Tuple[Dict[str, Any], bool]] = [
            *((pos, False) for pos in (open_positions or [])),
            *((order, True) for order in (pending_orders or [])),
        ]

        for item, is_pending in entries:
            if not self._is_active_entry(item, is_pending=is_pending):
                continue
            item_ticker = self._extract_item_ticker(item)
            if not item_ticker:
                continue
            try:
                item_base, item_quote = self.extract_currencies(item_ticker)
            except ValueError:
                logger.warning(f"Пропуск некорректного тикера в списке экспозиции: {item_ticker!r}")
                continue
            currency_counts[item_base] = currency_counts.get(item_base, 0) + 1
            if item_quote != item_base:
                currency_counts[item_quote] = currency_counts.get(item_quote, 0) + 1

        for ccy in (base, quote):
            current = currency_counts.get(ccy, 0)
            if current >= self.max_per_currency:
                return (
                    False,
                    f"Анти-корреляция: по валюте {ccy} уже открыто/ожидает {current} "
                    f"(лимит {self.max_per_currency})",
                )

        return True, ""

    def check_kill_switch(self, account_state: Optional[Dict[str, Any]]) -> Tuple[bool, str]:
        """
        Проверяет условия экстренной остановки торговли (Kill-Switch).
        Возвращает (blocked: bool, reason: str).
        """
        state = account_state or {}

        if bool(state.get("is_paused", False)):
            return True, "Kill-Switch: торговля поставлена на паузу (is_paused=True)"

        consecutive_losses = int(state.get("consecutive_losses", 0) or 0)
        if consecutive_losses >= self.max_consecutive_losses:
            return (
                True,
                f"Kill-Switch: {consecutive_losses} убыточных сделок подряд "
                f"(лимит {self.max_consecutive_losses})",
            )

        daily_start_balance = state.get("daily_start_balance")
        if daily_start_balance is not None and float(daily_start_balance) > 0:
            start_bal = float(daily_start_balance)
            current_equity = state.get("equity")
            if current_equity is None:
                current_equity = state.get("balance")

            if current_equity is not None:
                drawdown_pct = ((float(current_equity) - start_bal) / start_bal) * 100.0
            elif state.get("daily_pnl") is not None:
                drawdown_pct = (float(state["daily_pnl"]) / start_bal) * 100.0
            else:
                drawdown_pct = 0.0

            if drawdown_pct <= -self.daily_max_loss_pct + 1e-9:
                return (
                    True,
                    f"Kill-Switch: дневная просадка {drawdown_pct:.2f}% "
                    f"(лимит -{self.daily_max_loss_pct:.2f}%)",
                )

        return False, ""

    def evaluate_trade_approval(
        self,
        ticker: str,
        entry_price: float,
        sl_pips: float,
        account_state: Optional[Dict[str, Any]],
        open_positions: Optional[List[Dict[str, Any]]],
        pending_orders: Optional[List[Dict[str, Any]]],
        risk_pct: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Комплексная проверка допуска новой сделки:
        1) Kill-Switch
        2) Валидация параметров и баланса
        3) Дубликат тикера среди открытых/отложенных
        4) Лимит max_open_positions (open + pending)
        5) Анти-корреляция валют
        6) Расчет размера позиции
        """
        def _reject(reason: str) -> Dict[str, Any]:
            return {
                "approved": False,
                "reason": reason,
                "lot_size": 0.0,
                "risk_amount": 0.0,
            }

        blocked, ks_reason = self.check_kill_switch(account_state)
        if blocked:
            return _reject(ks_reason)

        try:
            cand_pair = self.extract_currencies(ticker)
        except ValueError as exc:
            return _reject(str(exc))

        state = account_state or {}
        raw_balance = state.get("balance")
        if raw_balance is None:
            raw_balance = state.get("equity")
        if raw_balance is None:
            raw_balance = state.get("daily_start_balance")

        if raw_balance is None or float(raw_balance) <= 0:
            return _reject("Некорректный или нулевой баланс счета")

        if entry_price <= 0 or sl_pips <= 0:
            return _reject("Цена входа и Stop-Loss (в пипсах) должны быть > 0")

        active_open = [
            p for p in (open_positions or []) if self._is_active_entry(p, is_pending=False)
        ]
        active_pending = [
            o for o in (pending_orders or []) if self._is_active_entry(o, is_pending=True)
        ]

        # Проверка на дубликат тикера
        for item in active_open + active_pending:
            item_ticker = self._extract_item_ticker(item)
            if not item_ticker:
                continue
            try:
                if self.extract_currencies(item_ticker) == cand_pair:
                    return _reject(
                        f"Дубликат тикера: по паре {cand_pair[0]}/{cand_pair[1]} уже есть активная сделка или ордер"
                    )
            except ValueError:
                continue

        # Проверка лимита одновременных позиций (открытые + отложенные)
        total_exposure_count = len(active_open) + len(active_pending)
        if total_exposure_count >= self.max_open_positions:
            return _reject(
                f"Достигнут лимит открытых/отложенных позиций: "
                f"{total_exposure_count} >= {self.max_open_positions}"
            )

        # Проверка анти-корреляции валют
        corr_ok, corr_reason = self.check_currency_correlation(ticker, active_open, active_pending)
        if not corr_ok:
            return _reject(corr_reason)

        # Расчет лота
        try:
            sizing = self.calculate_position_size(
                balance=float(raw_balance),
                ticker=ticker,
                entry_price=float(entry_price),
                sl_pips=float(sl_pips),
                risk_pct=risk_pct,
            )
        except ValueError as exc:
            return _reject(str(exc))

        return {
            "approved": True,
            "reason": "Сделка одобрена риск-менеджером",
            "lot_size": sizing["lot_size"],
            "risk_amount": sizing["risk_amount"],
        }
