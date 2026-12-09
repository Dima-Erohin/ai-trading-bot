from datetime import datetime, timezone
from typing import Dict, Optional, Tuple


# Реалистичные розничные/ECN спреды Forex в пипсах для всех 50 пар из config.FOREX_PAIRS
SPREAD_PIPS: Dict[str, float] = {
    # 7 Основных валютных пар (Majors)
    "EURUSD=X": 0.8,
    "GBPUSD=X": 1.1,
    "USDJPY=X": 0.9,
    "USDCHF=X": 1.2,
    "AUDUSD=X": 1.0,
    "USDCAD=X": 1.3,
    "NZDUSD=X": 1.4,

    # 21 Кросс-курсы (Crosses / Minors)
    "EURGBP=X": 1.2,
    "EURJPY=X": 1.4,
    "GBPJPY=X": 2.2,
    "AUDJPY=X": 1.8,
    "EURAUD=X": 2.2,
    "EURCAD=X": 2.2,
    "EURNZD=X": 3.2,
    "EURCHF=X": 1.6,
    "GBPCHF=X": 2.8,
    "GBPAUD=X": 3.0,
    "GBPCAD=X": 2.8,
    "GBPNZD=X": 4.0,
    "AUDCAD=X": 2.2,
    "AUDCHF=X": 2.2,
    "AUDNZD=X": 2.4,
    "CADJPY=X": 2.0,
    "CHFJPY=X": 2.4,
    "CADCHF=X": 2.4,
    "NZDJPY=X": 2.4,
    "NZDCAD=X": 2.8,
    "NZDCHF=X": 2.8,

    # 22 Ликвидные кросс и экзотические пары
    "USDSEK=X": 25.0,
    "USDNOK=X": 25.0,
    "USDSGD=X": 3.5,
    "USDZAR=X": 45.0,
    "USDMXN=X": 25.0,
    "USDTRY=X": 80.0,
    "USDPLN=X": 15.0,
    "USDCNH=X": 12.0,
    "USDHKD=X": 4.0,
    "EURSEK=X": 30.0,
    "EURNOK=X": 30.0,
    "EURPLN=X": 18.0,
    "EURTRY=X": 90.0,
    "EURZAR=X": 55.0,
    "GBPSEK=X": 35.0,
    "GBPNOK=X": 35.0,
    "GBPZAR=X": 65.0,
    "SGDJPY=X": 4.5,
    "ZARJPY=X": 5.0,
    "TRYJPY=X": 6.0,
    "NOKJPY=X": 3.5,
    "SEKJPY=X": 3.5,

    # Металлы (в единицах pip_size: XAU/XPT/XPD=0.1, XAG=0.01)
    "XAUUSD": 2.5,
    "XAUEUR": 3.5,
    "XAUAUD": 4.0,
    "XAUCHF": 3.5,
    "XAUGBP": 4.0,
    "XAGUSD": 2.5,
    "XAGEUR": 3.5,
    "XAGAUD": 4.0,
    "XPTUSD": 6.0,
    "XPDUSD": 12.0,

    # Индексы (в пунктах, pip_size=1.0)
    "US500": 0.6,
    "USTEC": 1.5,
    "US30": 2.0,
    "US2000": 0.8,
    "DE40": 1.5,
    "UK100": 1.2,
    "EUSTX50": 1.5,
    "FRA40": 1.5,
    "ESP35": 4.0,
    "JPN225": 8.0,
    "HK50": 8.0,
    "AUS200": 2.0,
    "CA60": 1.5,
    "SWI20": 3.0,
    "IT40": 8.0,
    "NETH25": 0.5,
}

DEFAULT_STANDARD_SPREAD_PIPS: float = 2.0
DEFAULT_EXOTIC_SPREAD_PIPS: float = 20.0

_G10_CURRENCIES = frozenset({"USD", "EUR", "GBP", "JPY", "CHF", "AUD", "CAD", "NZD"})


def _normalize_ticker(ticker: str) -> str:
    """Нормализует тикер ('EUR/USD', 'EURUSD', 'EURUSD=X', 'XAUUSD', 'US500')."""
    clean = ticker.strip().upper().replace("/", "")
    if clean in SPREAD_PIPS:
        return clean
    if clean.endswith("=X") and clean[:-2] in SPREAD_PIPS:
        return clean[:-2]
    if not clean.endswith("=X") and len(clean) == 6 and clean.isalpha() and not clean.startswith(("XAU", "XAG", "XPT", "XPD")):
        clean = f"{clean}=X"
    return clean


def get_spread_pips(ticker: str) -> float:
    """
    Возвращает ориентировочный спред в пипсах для указанного тикера Forex.
    Для неизвестных G10-пар возвращает 2.0 пипса, для неизвестных экзотик — 20.0 пипсов.
    """
    norm = _normalize_ticker(ticker)
    if norm in SPREAD_PIPS:
        return SPREAD_PIPS[norm]

    pair_code = norm.replace("=X", "")
    if len(pair_code) == 6:
        base, quote = pair_code[:3], pair_code[3:]
        if base in _G10_CURRENCIES and quote in _G10_CURRENCIES:
            return DEFAULT_STANDARD_SPREAD_PIPS
    return DEFAULT_EXOTIC_SPREAD_PIPS


def get_spread_price(ticker: str, pip_size: float) -> float:
    """Возвращает ориентировочный спред в единицах цены (spread_pips * pip_size)."""
    return float(get_spread_pips(ticker)) * float(pip_size)


def _to_utc(now_utc: Optional[datetime] = None) -> datetime:
    """Приводит datetime к tz-aware UTC (naive трактуется как UTC)."""
    if now_utc is None:
        return datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        return now_utc.replace(tzinfo=timezone.utc)
    return now_utc.astimezone(timezone.utc)


def get_market_session(now_utc: Optional[datetime] = None) -> str:
    """
    Определяет текущую торговую сессию Forex по UTC:
    - WEEKEND:  Пт >= 22:00 UTC .. Вс < 22:00 UTC
    - ROLLOVER: 21:00 <= hour < 23:00 UTC в будни (и Вс 22:00–23:00 UTC)
    - ASIAN:    00:00–07:00 UTC (и 23:00–24:00 UTC)
    - LONDON:   07:00–12:00 UTC
    - OVERLAP:  12:00–16:00 UTC (пик ликвидности Лондон + Нью-Йорк)
    - NEW_YORK: 16:00–21:00 UTC
    """
    dt = _to_utc(now_utc)
    wd = dt.weekday()  # Mon=0 .. Fri=4, Sat=5, Sun=6
    hour = dt.hour

    # Выходные: с пятницы 22:00 UTC до воскресенья 22:00 UTC
    if wd == 5 or (wd == 4 and hour >= 22) or (wd == 6 and hour < 22):
        return "WEEKEND"

    # Банковский ролловер: 21:00–23:00 UTC в будни и 22:00–23:00 UTC в воскресенье
    if 21 <= hour < 23:
        return "ROLLOVER"

    if hour >= 23 or hour < 7:
        return "ASIAN"
    if 7 <= hour < 12:
        return "LONDON"
    if 12 <= hour < 16:
        return "OVERLAP"
    return "NEW_YORK"


def is_tradable_session(
    now_utc: Optional[datetime] = None,
    block_weekend: bool = True,
    block_rollover: bool = True,
) -> Tuple[bool, str, str]:
    """
    Проверяет, разрешена ли торговля в текущую сессию.
    Возвращает (allowed, session_name, reason).
    """
    session = get_market_session(now_utc)

    if session == "WEEKEND" and block_weekend:
        return (
            False,
            session,
            "Рынок Forex закрыт на выходные (Пт 22:00 — Вс 22:00 UTC)",
        )

    if session == "ROLLOVER" and block_rollover:
        return (
            False,
            session,
            "Окно банковского ролловера (21:00–23:00 UTC): расширенные спреды и низкая ликвидность",
        )

    return (True, session, f"Торговая сессия {session} активна")
