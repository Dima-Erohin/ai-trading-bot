import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import config
from config import get_round_trip_commission_per_lot_usd
from market_regime import KNOWN_INDICES, KNOWN_METALS, strip_broker_suffix

try:
    from data_provider import DataProvider as _DataProvider
except ImportError:
    _DataProvider = None

logger = logging.getLogger("RiskManager")

# Ориентировочные курсы базовых валют к USD для аппроксимации стоимости пипса по кросс-парам,
# когда в calculate_position_size не переданы живые курсы или спецификации брокера (MT5).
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

# Стандартные размеры контрактов (единиц базового актива в 1.00 лоте)
_METAL_CONTRACT_UNITS: Dict[str, float] = {
    "XAU": 100.0,    # 100 троицких унций ($10 за пипс 0.1 на XAUUSD)
    "XAG": 5000.0,   # 5000 унций ($50 за пипс 0.01 на XAGUSD)
    "XPT": 100.0,
    "XPD": 100.0,
}

# Базовая валюта котировки/региона для индексов и нефти (для анти-корреляции и оценки стоимости пункта)
_INDEX_HOME_CURRENCY: Dict[str, str] = {
    "US500": "USD", "SPX500": "USD", "SPX": "USD",
    "USTEC": "USD", "NAS100": "USD", "NDX": "USD",
    "US30": "USD", "DOW30": "USD", "DJI": "USD",
    "US2000": "USD", "USOIL": "USD", "UKOIL": "USD",
    "DE40": "EUR", "GER40": "EUR", "DAX": "EUR",
    "EUSTX50": "EUR", "EU50": "EUR", "FRA40": "EUR", "ESP35": "EUR", "IT40": "EUR", "NETH25": "EUR",
    "UK100": "GBP", "FTSE": "GBP",
    "JPN225": "JPY",
    "HK50": "HKD",
    "AUS200": "AUD",
    "CA60": "CAD",
    "SWI20": "CHF",
}

_CLOSED_STATUSES = frozenset({
    "CLOSED",
    "CLOSED_PENDING_HISTORY",
    "CANCELLED",
    "CANCELED",
    "EXPIRED",
    "REJECTED",
})


def _parse_finite_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _is_pos_finite(val: Any) -> bool:
    f = _parse_finite_float(val)
    return f is not None and f > 0.0


def _floor_lot(raw_lots: float, step: float = 0.01) -> float:
    safe_step = step if (math.isfinite(step) and step > 0) else 0.01
    steps = math.floor((raw_lots + 1e-12) / safe_step)
    decimals = max(0, len(f"{safe_step:.8f}".rstrip("0").split(".")[-1]))
    return round(max(0.0, steps * safe_step), decimals)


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
        max_total_open_risk_pct: Optional[float] = None,
        commission_enabled: bool = True,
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
        self.max_total_open_risk_pct: float = float(
            getattr(config, "MAX_TOTAL_OPEN_RISK_PCT", self.daily_max_loss_pct)
            if max_total_open_risk_pct is None
            else max_total_open_risk_pct
        )
        self.min_sl_pips: float = float(getattr(config, "MIN_SL_PIPS", 3.0))
        self.max_lot_risk_overshoot: float = float(getattr(config, "MAX_LOT_RISK_OVERSHOOT", 1.35))
        self.commission_enabled: bool = bool(commission_enabled)

    @staticmethod
    def extract_currencies(ticker: str) -> Tuple[str, str]:
        """
        Извлекает (base, quote) из тикера Forex, металла или индекса, устойчиво к брокерским суффиксам.
        Примеры:
        - 'EURUSD=X' / 'EURUSDm' / 'EURUSD.a' -> ('EUR', 'USD')
        - 'XAUUSD.m' -> ('XAU', 'USD')
        - 'US500.cash' -> ('US500', 'USD'), 'DE40' -> ('DE40', 'EUR')
        """
        if not ticker or not isinstance(ticker, str):
            raise ValueError(f"Некорректный тикер: {ticker!r}")

        clean = strip_broker_suffix(ticker)
        if clean in _INDEX_HOME_CURRENCY:
            return clean, _INDEX_HOME_CURRENCY[clean]
        if clean in KNOWN_INDICES:
            return clean, "USD"
        if len(clean) == 6 and clean.isalpha():
            return clean[:3], clean[3:]

        raise ValueError(f"Не удалось извлечь пару/актив из тикера: {ticker!r}")

    @staticmethod
    def _extract_exposure_buckets(ticker: str) -> Tuple[str, ...]:
        """Возвращает набор валют/факторов риска для анти-корреляции (для XAU* всегда добавляет USD)."""
        base, quote = RiskManager.extract_currencies(ticker)
        buckets = [base]
        if quote != base:
            buckets.append(quote)
        # Кроссы золота/серебра (XAUEUR, XAUGBP) сильно коррелируют с USD
        if base in KNOWN_METALS and "USD" not in buckets:
            buckets.append("USD")
        return tuple(buckets)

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
        symbol_specs: Optional[Dict[str, Any]] = None,
    ) -> float:
        """
        Оценивает стоимость 1 пипса в валюте счёта (по умолчанию USD) для 1.00 стандартного лота.
        При наличии живых спецификаций брокера (MT5 trade_tick_value / trade_tick_size) использует их напрямую.
        """
        pip_size = self._get_pip_size(ticker)

        # 1. Приоритет — точная спецификация брокера (MT5 symbol_info: уже в валюте депозита!)
        if symbol_specs:
            tick_val_loss = symbol_specs.get("tick_value_loss")
            tick_val = tick_val_loss if _is_pos_finite(tick_val_loss) else symbol_specs.get("tick_value")
            tick_sz = symbol_specs.get("tick_size")
            if bool(symbol_specs.get("require_exact_specs", False)):
                acc_ccy = str(symbol_specs.get("account_currency") or "").strip()
                if _is_pos_finite(tick_val) and _is_pos_finite(tick_sz) and acc_ccy:
                    return float(tick_val) * (pip_size / float(tick_sz))
                raise ValueError(
                    f"Невалидные серверные спецификации MT5 для {ticker}: "
                    f"tick_value={tick_val!r}, tick_size={tick_sz!r}, account_currency={acc_ccy!r} "
                    "(откат на _APPROX_USD_RATES в MT5-режиме запрещён)"
                )
            if _is_pos_finite(tick_val) and _is_pos_finite(tick_sz):
                return float(tick_val) * (pip_size / float(tick_sz))

        # Определяем размер контракта по классу актива (Forex 100k, XAU 100oz, XAG 5000oz, Индексы 1)
        if base in _METAL_CONTRACT_UNITS:
            contract_units = _METAL_CONTRACT_UNITS[base]
        elif base in KNOWN_INDICES or base in _INDEX_HOME_CURRENCY:
            contract_units = float((symbol_specs or {}).get("contract_size") or 1.0)
        else:
            contract_units = float((symbol_specs or {}).get("contract_size") or self.STANDARD_LOT_UNITS)

        # 2. Котируемая валюта USD (EURUSD, XAUUSD, US500 и т.д.)
        if quote == "USD":
            return contract_units * pip_size

        # 3. Базовая валюта USD (USDJPY, USDCHF, USDCAD, ...)
        if base == "USD":
            return (pip_size / entry_price) * contract_units

        # 4. Переданные живые курсы валют к USD
        if usd_rates:
            if quote in usd_rates and _is_pos_finite(usd_rates[quote]):
                return contract_units * pip_size * float(usd_rates[quote])
            if base in usd_rates and _is_pos_finite(usd_rates[base]):
                return float(usd_rates[base]) * (pip_size / entry_price) * contract_units

        # 5. Кросс-пары и металлы в не-USD валюте (XAUEUR, EURGBP, GBPJPY):
        # используем курс КОТИРУЕМОЙ валюты к USD (для XAUEUR: 100 * 0.1 * EURUSD ≈ $10.8/пипс, без завышения лота!)
        quote_usd = _APPROX_USD_RATES.get(quote)
        if quote_usd is not None and quote_usd > 0:
            return contract_units * pip_size * quote_usd

        base_usd = _APPROX_USD_RATES.get(base, 1.0)
        return base_usd * (pip_size / entry_price) * contract_units

    def calculate_position_size(
        self,
        balance: float,
        ticker: str,
        entry_price: float,
        sl_pips: float,
        risk_pct: Optional[float] = None,
        usd_rates: Optional[Dict[str, float]] = None,
        symbol_specs: Optional[Dict[str, Any]] = None,
        direction: Optional[str] = None,
        sl_price: Optional[float] = None,
        broker: Optional[Any] = None,
        require_equity: bool = False,
    ) -> Dict[str, Any]:
        """
        Рассчитывает объем позиции в лотах под фиксированный процент риска от баланса.
        В MT5-режиме использует точный расчёт через broker.calc_exact_loss_per_lot / order_calc_profit
        (с повторной проверкой фактического убытка для итогового лота) и запрещает откат на _APPROX_USD_RATES.
        Округляет строго ВНИЗ (floor) к volume_step.
        """
        eff_risk_pct = self.risk_per_trade_pct if risk_pct is None else float(risk_pct)
        if not _is_pos_finite(balance):
            raise ValueError(f"Баланс должен быть конечным числом > 0, получено: {balance}")
        if not _is_pos_finite(entry_price):
            raise ValueError(f"Цена входа должна быть конечным числом > 0, получено: {entry_price}")
        if not _is_pos_finite(sl_pips):
            raise ValueError(f"Stop-Loss в пипсах должен быть конечным числом > 0, получено: {sl_pips}")
        if not _is_pos_finite(eff_risk_pct):
            raise ValueError(f"Процент риска должен быть конечным числом > 0, получено: {eff_risk_pct}")
        if float(sl_pips) < self.min_sl_pips:
            raise ValueError(
                f"Слишком узкий Stop-Loss ({float(sl_pips):.2f}p < минимума {self.min_sl_pips:.2f}p)"
            )

        base, quote = self.extract_currencies(ticker)
        risk_amount = float(balance) * (eff_risk_pct / 100.0)
        specs = symbol_specs or {}
        vol_min = float(specs.get("volume_min") or self.MIN_LOT_SIZE)
        vol_max = min(float(specs.get("volume_max") or self.MAX_LOT_SIZE), self.MAX_LOT_SIZE)
        vol_step = float(specs.get("volume_step") or 0.01)
        safe_step = vol_step if (math.isfinite(vol_step) and vol_step > 0.0) else 0.01
        decimals = max(0, len(f"{safe_step:.8f}".rstrip("0").split(".")[-1]))

        calc_per_lot_fn = getattr(broker, "calc_exact_loss_per_lot", None) if broker is not None else None
        calc_exact_loss_fn = getattr(broker, "calc_exact_loss", None) if broker is not None else None
        strict_mt5_mode = bool(specs.get("require_exact_specs", False)) or callable(calc_per_lot_fn)
        comm_per_lot = config.get_round_trip_commission_per_lot_usd(
            ticker,
            enabled=self.commission_enabled,
        )

        # Ветка T12: точный денежный сайзинг через MT5 order_calc_profit / calc_exact_loss_per_lot
        if callable(calc_per_lot_fn) and direction is not None and _is_pos_finite(sl_price):
            loss_per_lot = calc_per_lot_fn(ticker, str(direction).upper(), float(entry_price), float(sl_price))
            if not _is_pos_finite(loss_per_lot):
                raise ValueError(
                    f"Не удалось достоверно рассчитать денежный риск для {ticker} через MT5 "
                    f"(order_calc_profit / серверные tick_value недоступны или невалидны)"
                )
            price_loss_per_lot_f = float(loss_per_lot)
            total_loss_per_lot_f = price_loss_per_lot_f + comm_per_lot

            def _verify_lot_loss(candidate_lot: float) -> float:
                if callable(calc_exact_loss_fn):
                    verified = calc_exact_loss_fn(
                        ticker,
                        str(direction).upper(),
                        float(entry_price),
                        float(sl_price),
                        candidate_lot,
                    )
                    if not _is_pos_finite(verified):
                        raise ValueError(
                            f"Повторная проверка order_calc_profit для {ticker} ({candidate_lot} lot) вернула невалидное значение"
                        )
                    price_loss = float(verified)
                else:
                    price_loss = candidate_lot * price_loss_per_lot_f
                return price_loss + abs(candidate_lot) * comm_per_lot

            raw_lots = risk_amount / total_loss_per_lot_f
            if raw_lots < vol_min - 1e-12:
                actual_min_risk = _verify_lot_loss(vol_min)
                if actual_min_risk > risk_amount + 1e-9:
                    raise ValueError(
                        f"Минимальный лот {vol_min} превышает целевой бюджет риска "
                        f"({actual_min_risk:.2f} > {risk_amount:.2f}, comm_per_lot={comm_per_lot:.2f})"
                    )
                lot_size = vol_min
                effective_risk_amount = actual_min_risk
            else:
                clamped = min(raw_lots, vol_max)
                steps = math.floor(((clamped - vol_min) + 1e-12) / safe_step)
                lot_size = round(max(vol_min, min(vol_min + max(0, steps) * safe_step, vol_max)), decimals)
                effective_risk_amount = _verify_lot_loss(lot_size)
                # Если повторная проверка order_calc_profit + комиссия дала риск > бюджета — уменьшаем вниз по volume_step
                while effective_risk_amount > risk_amount + 1e-9:
                    next_lot = round(lot_size - safe_step, decimals)
                    if next_lot < vol_min - 1e-12:
                        raise ValueError(
                            f"Фактический риск по order_calc_profit ({effective_risk_amount:.2f}) превышает бюджет "
                            f"({risk_amount:.2f}) даже при минимальном лоте {vol_min}"
                        )
                    lot_size = next_lot
                    effective_risk_amount = _verify_lot_loss(lot_size)

            sl_dist_pips = abs(float(entry_price) - float(sl_price)) / self._get_pip_size(ticker)
            pip_value_per_lot = (price_loss_per_lot_f / sl_dist_pips) if sl_dist_pips > 1e-12 else 0.0
            return {
                "lot_size": lot_size,
                "risk_amount": round(effective_risk_amount, 2),
                "pip_value_per_lot": round(pip_value_per_lot, 4),
                "loss_per_lot": round(total_loss_per_lot_f, 4),
                "commission_per_lot": round(comm_per_lot, 4),
                "estimated_commission": round(lot_size * comm_per_lot, 2),
            }

        if strict_mt5_mode and not symbol_specs:
            raise ValueError(
                f"Отсутствуют достоверные серверные спецификации MT5 для {ticker} "
                "(откат на _APPROX_USD_RATES в MT5-режиме запрещён)"
            )

        pip_value_per_lot = self._estimate_pip_value_per_lot(
            base=base,
            quote=quote,
            ticker=ticker,
            entry_price=float(entry_price),
            usd_rates=usd_rates,
            symbol_specs=symbol_specs,
        )
        if not _is_pos_finite(pip_value_per_lot):
            raise ValueError(f"Некорректная стоимость пипса для {ticker}: {pip_value_per_lot}")

        price_loss_per_lot = float(sl_pips) * pip_value_per_lot
        total_loss_per_lot = price_loss_per_lot + comm_per_lot
        raw_lots = risk_amount / total_loss_per_lot
        if raw_lots < vol_min - 1e-12:
            actual_min_risk = vol_min * total_loss_per_lot
            if actual_min_risk > risk_amount + 1e-9:
                raise ValueError(
                    f"Минимальный лот {vol_min} превышает лимит риска "
                    f"(${actual_min_risk:.2f} > ${risk_amount:.2f}, comm_per_lot=${comm_per_lot:.2f})"
                )
            lot_size = vol_min
            effective_risk_amount = actual_min_risk
        else:
            clamped = min(raw_lots, vol_max)
            steps = math.floor(((clamped - vol_min) + 1e-12) / safe_step)
            lot_size = round(max(vol_min, min(vol_min + max(0, steps) * safe_step, vol_max)), decimals)
            effective_risk_amount = lot_size * total_loss_per_lot
            while effective_risk_amount > risk_amount + 1e-9:
                next_lot = round(lot_size - safe_step, decimals)
                if next_lot < vol_min - 1e-12:
                    raise ValueError(
                        f"Расчётный риск (${effective_risk_amount:.2f}) превышает бюджет "
                        f"(${risk_amount:.2f}) даже при минимальном лоте {vol_min}"
                    )
                lot_size = next_lot
                effective_risk_amount = lot_size * total_loss_per_lot

        return {
            "lot_size": lot_size,
            "risk_amount": round(effective_risk_amount, 2),
            "pip_value_per_lot": round(pip_value_per_lot, 4),
            "commission_per_lot": round(comm_per_lot, 4),
            "estimated_commission": round(lot_size * comm_per_lot, 2),
        }

    def check_currency_correlation(
        self,
        ticker: str,
        open_positions: Optional[List[Dict[str, Any]]],
        pending_orders: Optional[List[Dict[str, Any]]],
    ) -> Tuple[bool, str]:
        """
        Проверяет экспозицию по отдельным валютам/активам среди открытых позиций и отложенных ордеров.
        Возвращает (allowed: bool, reason: str).
        """
        target_buckets = self._extract_exposure_buckets(ticker)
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
                item_buckets = self._extract_exposure_buckets(item_ticker)
            except ValueError:
                logger.warning(f"Неизвестный тикер в списке экспозиции: {item_ticker!r}")
                raw_key = strip_broker_suffix(item_ticker)
                item_buckets = (raw_key,) if raw_key else ()
            for b in item_buckets:
                currency_counts[b] = currency_counts.get(b, 0) + 1

        for ccy in target_buckets:
            current = currency_counts.get(ccy, 0)
            if current >= self.max_per_currency:
                return (
                    False,
                    f"Анти-корреляция: по валюте/активу {ccy} уже открыто/ожидает {current} "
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

        if "equity" in state:
            eq_val = _parse_finite_float(state.get("equity"))
            if eq_val is not None and eq_val <= 0.0:
                return (
                    True,
                    f"Kill-Switch: критическое equity <= 0 ({eq_val:.2f})",
                )

        daily_start_balance = state.get("daily_start_balance")
        if _is_pos_finite(daily_start_balance):
            start_bal = float(daily_start_balance)
            eq_val = _parse_finite_float(state.get("equity")) if "equity" in state else None
            daily_pnl_val = _parse_finite_float(state.get("daily_pnl"))

            if eq_val is not None and eq_val > 0.0:
                drawdown_pct = ((eq_val - start_bal) / start_bal) * 100.0
            elif daily_pnl_val is not None:
                drawdown_pct = (daily_pnl_val / start_bal) * 100.0
            else:
                drawdown_pct = 0.0

            if drawdown_pct <= -self.daily_max_loss_pct + 1e-9:
                return (
                    True,
                    f"Kill-Switch: дневная просадка {drawdown_pct:.2f}% "
                    f"(лимит -{self.daily_max_loss_pct:.2f}%)",
                )

        return False, ""

    @staticmethod
    def _find_unprotected_exposure(
        active_open: List[Dict[str, Any]],
        active_pending: List[Dict[str, Any]],
    ) -> Optional[str]:
        """
        Проверяет наличие незащищённой позиции/ордера (без серверного SL или с неизвестным риском).
        Возвращает описание проблемной экспозиции или None, если вся экспозиция защищена.
        """
        for is_pending, items in ((False, active_open), (True, active_pending)):
            kind = "ордер" if is_pending else "позиция"
            for item in items:
                meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
                label = str(item.get("symbol") or item.get("ticker") or f"#{item.get('id', '?')}")
                if bool(meta.get("unprotected")) or bool(meta.get("missing_sl")):
                    return f"{kind} {label} без серверного SL"
                if bool(meta.get("unknown_risk")):
                    return f"{kind} {label} с неизвестным риском"
                if is_pending:
                    if "stop_loss" in item and not _is_pos_finite(item.get("stop_loss")):
                        return f"{kind} {label} без Stop-Loss (SL<=0)"
                else:
                    if "current_sl" in item and not _is_pos_finite(item.get("current_sl")):
                        return f"{kind} {label} без Stop-Loss (SL<=0)"
                if bool(meta.get("recovered_orphan")) and not _is_pos_finite(item.get("risk_amount")):
                    return f"сиротская {kind} {label} с неизвестным риском"
        return None

    @staticmethod
    def _extract_unrealized_pnl(item: Dict[str, Any]) -> Optional[float]:
        """Извлекает текущий плавающий PnL открытой позиции, если он доступен."""
        for key in ("unrealized_pnl", "floating_pnl", "profit"):
            val = _parse_finite_float(item.get(key))
            if val is not None:
                return val
        meta = item.get("meta")
        if isinstance(meta, dict):
            for key in ("unrealized_pnl", "floating_pnl", "profit"):
                val = _parse_finite_float(meta.get(key))
                if val is not None:
                    return val
        return None

    def evaluate_trade_approval(
        self,
        ticker: str,
        entry_price: float,
        sl_pips: float,
        account_state: Optional[Dict[str, Any]],
        open_positions: Optional[List[Dict[str, Any]]],
        pending_orders: Optional[List[Dict[str, Any]]],
        risk_pct: Optional[float] = None,
        usd_rates: Optional[Dict[str, float]] = None,
        symbol_specs: Optional[Dict[str, Any]] = None,
        active_intents: Optional[List[Dict[str, Any]]] = None,
        direction: Optional[str] = None,
        sl_price: Optional[float] = None,
        broker: Optional[Any] = None,
        require_equity: bool = False,
    ) -> Dict[str, Any]:
        """
        Комплексная проверка допуска новой сделки:
        1) Kill-Switch
        2) Валидация параметров и баланса (с проверкой math.isfinite)
        3) Дубликат тикера среди открытых/отложенных (устойчиво к суффиксам)
        4) Лимит max_open_positions (open + pending)
        5) Анти-корреляция валют и металлов/индексов
        6) Лимит совокупного открытого риска относительно баланса и остатка дневного бюджета
        7) Расчет размера позиции (floor, без молчаливого раздувания volume_min)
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
        cand_norm = strip_broker_suffix(ticker)

        state = account_state or {}
        if "equity" in state or require_equity:
            eq_val = _parse_finite_float(state.get("equity"))
            if eq_val is None or eq_val <= 0.0:
                return _reject(
                    f"Невалидный снимок аккаунта: equity отсутствует или не является "
                    f"конечным положительным числом ({state.get('equity')!r})"
                )

        raw_balance = state.get("balance")
        if raw_balance is None:
            raw_balance = state.get("equity")
        if raw_balance is None:
            raw_balance = state.get("daily_start_balance")

        if not _is_pos_finite(raw_balance):
            return _reject("Некорректный или нулевой баланс счета")
        balance_val = float(raw_balance)

        if not _is_pos_finite(entry_price) or not _is_pos_finite(sl_pips):
            return _reject("Цена входа и Stop-Loss (в пипсах) должны быть конечными числами > 0")

        active_open = [
            p for p in (open_positions or []) if self._is_active_entry(p, is_pending=False)
        ]
        active_pending = [
            o for o in (pending_orders or []) if self._is_active_entry(o, is_pending=True)
        ]

        # Защита P0-3: блокируем новые входы при наличии незавершённых order_intents (SUBMITTED/UNKNOWN)
        unresolved_intents = [
            i for i in (active_intents or [])
            if isinstance(i, dict)
            and str(i.get("status", "")).strip().upper() in ("SUBMITTED", "UNKNOWN")
        ]
        if unresolved_intents:
            reserved_total = sum(
                float(i.get("reserved_risk") or 0.0)
                for i in unresolved_intents
                if _is_pos_finite(i.get("reserved_risk"))
            )
            intent_syms = ", ".join(
                sorted({str(i.get("symbol") or i.get("intent_id") or "?") for i in unresolved_intents})
            )
            return _reject(
                f"Новые входы заблокированы: есть незакрытые order_intents "
                f"({len(unresolved_intents)}: {intent_syms}, reserved_risk=${reserved_total:.2f}) — "
                f"требуется сверка reconcile_state()"
            )

        # Защита X-4: блокируем новые входы при наличии позиции/ордера без серверного SL или с неизвестным риском
        unprotected_desc = self._find_unprotected_exposure(active_open, active_pending)
        if unprotected_desc is not None:
            return _reject(
                f"Новые входы заблокированы: обнаружена незащищённая экспозиция ({unprotected_desc})"
            )

        # Проверка на дубликат тикера (по нормализованному коду без суффикса)
        for item in active_open + active_pending:
            item_ticker = self._extract_item_ticker(item)
            if not item_ticker:
                continue
            item_norm = strip_broker_suffix(item_ticker)
            if item_norm and cand_norm and item_norm == cand_norm:
                return _reject(
                    f"Дубликат тикера: по инструменту {cand_norm} уже есть активная сделка или ордер"
                )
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
                balance=balance_val,
                ticker=ticker,
                entry_price=float(entry_price),
                sl_pips=float(sl_pips),
                risk_pct=risk_pct,
                usd_rates=usd_rates,
                symbol_specs=symbol_specs,
                direction=direction,
                sl_price=sl_price,
                broker=broker,
            )
        except ValueError as exc:
            return _reject(str(exc))

        # Проверка совокупного открытого риска относительно MAX_TOTAL_OPEN_RISK_PCT
        existing_risk = sum(
            float(item.get("risk_amount") or 0.0)
            for item in active_open + active_pending
            if _is_pos_finite(item.get("risk_amount"))
        )
        new_risk_val = float(sizing["risk_amount"])
        max_open_risk_usd = balance_val * (self.max_total_open_risk_pct / 100.0)
        if max_open_risk_usd > 0 and (existing_risk + new_risk_val) > max_open_risk_usd + 1e-6:
            return _reject(
                f"Превышен лимит совокупного открытого риска: "
                f"${existing_risk + new_risk_val:.2f} > ${max_open_risk_usd:.2f} "
                f"({self.max_total_open_risk_pct:.1f}% баланса)"
            )

        # Проверка остатка дневного риск-бюджета без двойного учёта плавающего убытка (T13 / P0-5)
        daily_start_balance = state.get("daily_start_balance")
        if _is_pos_finite(daily_start_balance) and self.daily_max_loss_pct > 0.0:
            start_bal = float(daily_start_balance)
            equity_floor = start_bal - start_bal * (self.daily_max_loss_pct / 100.0)
            eq_parsed = _parse_finite_float(state.get("equity")) if "equity" in state else None
            current_equity = eq_parsed if (eq_parsed is not None and eq_parsed > 0.0) else balance_val
            available_cushion = max(0.0, current_equity - equity_floor)

            remaining_open_downside = 0.0
            for pos in active_open:
                pos_risk = (
                    float(pos.get("risk_amount") or 0.0)
                    if _is_pos_finite(pos.get("risk_amount"))
                    else 0.0
                )
                upnl = self._extract_unrealized_pnl(pos)
                if upnl is not None:
                    remaining_open_downside += max(0.0, pos_risk + upnl)
                else:
                    remaining_open_downside += pos_risk

            pending_orders_risk = sum(
                float(o.get("risk_amount") or 0.0)
                for o in active_pending
                if _is_pos_finite(o.get("risk_amount"))
            )
            active_intents_reserved_risk = sum(
                float(i.get("reserved_risk") or 0.0)
                for i in (active_intents or [])
                if isinstance(i, dict) and _is_pos_finite(i.get("reserved_risk"))
            )
            remaining_daily_budget = (
                available_cushion
                - remaining_open_downside
                - pending_orders_risk
                - active_intents_reserved_risk
            )
            if new_risk_val > remaining_daily_budget + 1e-6:
                return _reject(
                    f"Превышен остаток дневного риск-бюджета: "
                    f"${new_risk_val:.2f} > ${max(0.0, remaining_daily_budget):.2f} "
                    f"(запас дня=${available_cushion:.2f}, "
                    f"остаток риска открытых=${remaining_open_downside:.2f}, "
                    f"отложенных=${pending_orders_risk:.2f})"
                )

        return {
            "approved": True,
            "reason": "Сделка одобрена риск-менеджером",
            "lot_size": sizing["lot_size"],
            "risk_amount": sizing["risk_amount"],
        }
