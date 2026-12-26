import re
from datetime import datetime, timedelta, timezone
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
    "SPX500": 0.6,
    "SPX": 0.6,
    "USTEC": 1.5,
    "NAS100": 1.5,
    "NDX": 1.5,
    "US30": 2.0,
    "DOW30": 2.0,
    "DJI": 2.0,
    "US2000": 0.8,
    "DE40": 1.5,
    "GER40": 1.5,
    "DAX": 1.5,
    "UK100": 1.2,
    "FTSE": 1.2,
    "EUSTX50": 1.5,
    "EU50": 1.5,
    "FRA40": 1.5,
    "ESP35": 4.0,
    "JPN225": 8.0,
    "HK50": 8.0,
    "AUS200": 2.0,
    "CA60": 1.5,
    "SWI20": 3.0,
    "IT40": 8.0,
    "NETH25": 0.5,
    "USOIL": 3.0,
    "UKOIL": 3.0,
}

DEFAULT_STANDARD_SPREAD_PIPS: float = 2.0
DEFAULT_EXOTIC_SPREAD_PIPS: float = 20.0

_G10_CURRENCIES = frozenset({"USD", "EUR", "GBP", "JPY", "CHF", "AUD", "CAD", "NZD"})
KNOWN_CURRENCIES = frozenset({
    "USD", "EUR", "GBP", "JPY", "CHF", "AUD", "CAD", "NZD",
    "SEK", "NOK", "SGD", "ZAR", "MXN", "TRY", "PLN", "CNH", "CNY", "HKD",
    "DKK", "HUF", "CZK", "ILS", "THB", "KRW", "INR", "BRL",
})
KNOWN_METALS = frozenset({"XAU", "XAG", "XPT", "XPD"})
FOREX_MAJORS = frozenset({"EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD", "NZDUSD"})
FOREX_CROSSES = frozenset({
    "EURGBP", "EURJPY", "GBPJPY", "AUDJPY", "EURAUD", "EURCAD", "EURNZD",
    "EURCHF", "GBPCHF", "GBPAUD", "GBPCAD", "GBPNZD", "AUDCAD", "AUDCHF",
    "AUDNZD", "CADJPY", "CHFJPY", "CADCHF", "NZDJPY", "NZDCAD", "NZDCHF",
})
KNOWN_INDICES = frozenset({
    "US500", "SPX500", "SPX", "USTEC", "NAS100", "NDX", "US30", "DOW30", "DJI",
    "US2000", "DE40", "GER40", "DAX", "UK100", "FTSE", "EUSTX50", "EU50",
    "FRA40", "ESP35", "JPN225", "HK50", "AUS200", "CA60", "SWI20", "IT40",
    "NETH25", "USOIL", "UKOIL",
})
_YAHOO_ALIAS_MAP: Dict[str, str] = {
    "GC=F": "XAUUSD",
    "SI=F": "XAGUSD",
    "^GSPC": "US500",
    "^NDX": "USTEC",
    "^DJI": "US30",
    "^GDAXI": "DE40",
    "^FTSE": "UK100",
    "^N225": "JPN225",
    "CL=F": "USOIL",
    "BZ=F": "UKOIL",
}

# Единый источник правды брокерских алиасов (канонический базовый тикер -> кортеж брокерских имён).
# Используется для строгого точного (case-insensitive) резолва в MT5Broker / DataProvider
# и обратной нормализации брокерских символов в канонические тикеры Kronos.
BROKER_SYMBOL_ALIASES: Dict[str, Tuple[str, ...]] = {
    # Индексы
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
    # Металлы
    "XAUUSD": ("GOLD",),
    "XAUEUR": ("GOLDEURO",),
    "XAGUSD": ("SILVER",),
    "XAGEUR": ("SILVEREURO",),
    "XPTUSD": ("PLATINUM",),
    "XPDUSD": ("PALLADIUM",),
}

BROKER_ALIAS_TO_CANONICAL: Dict[str, str] = {
    alias.strip().upper(): canonical
    for canonical, aliases in BROKER_SYMBOL_ALIASES.items()
    for alias in aliases
}

_INDEX_LIST_BY_LEN = sorted(KNOWN_INDICES, key=len, reverse=True)

# Индивидуальные внутридневные торговые сессии (Пн–Пт, UTC) для не-круглосуточных индексов:
# (open_summer_hm, close_summer_hm, open_winter_hm, close_winter_hm, dst_region)
INSTRUMENT_TRADING_SESSIONS_UTC: Dict[
    str, Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int], Tuple[int, int], str]
] = {
    "CA60":   ((13, 30), (20, 0), (14, 30), (21, 0), "US"),   # S&P/TSX 60: 09:30–16:00 ET (6.5ч)
    "SWI20":  ((7, 0),   (20, 0), (8, 0),   (21, 0), "EU"),   # SMI 20: 09:00–22:00 CET/CEST (13ч)
    "ESP35":  ((7, 0),   (19, 0), (8, 0),   (20, 0), "EU"),   # IBEX 35: 09:00–21:00 CET/CEST (12ч)
    "IT40":   ((7, 0),   (20, 0), (8, 0),   (21, 0), "EU"),   # FTSE MIB: 09:00–22:00 CET/CEST (13ч)
    "NETH25": ((7, 0),   (20, 0), (8, 0),   (21, 0), "EU"),   # AEX 25: 09:00–22:00 CET/CEST (13ч)
}


def strip_broker_suffix(ticker: str) -> str:
    """
    Нормализует тикер к чистому базовому каноническому коду без брокерских суффиксов и алиасов:
    'EURUSD=X' -> 'EURUSD', 'EUR/USD' -> 'EURUSD', 'EURUSDm' -> 'EURUSD',
    'EURUSD.1' -> 'EURUSD', 'XAUUSD_raw' -> 'XAUUSD', 'US500.cash' -> 'US500',
    'GOLD' / 'GOLD.a' -> 'XAUUSD', 'NAS100' / '#USNDAQ100' -> 'USTEC',
    'GER40.r' / '#Germany40' -> 'DE40', '#USSPX500' -> 'US500'.
    """
    raw = str(ticker or "").strip().upper()
    if not raw:
        return ""
    if raw in _YAHOO_ALIAS_MAP:
        return _YAHOO_ALIAS_MAP[raw]

    clean = raw.replace("/", "")
    if clean.endswith("=X"):
        clean = clean[:-2]

    # Точное совпадение с брокерским алиасом (GOLD, NAS100, GER40, #Germany40, #USSPX500 и т.д.)
    if clean in BROKER_ALIAS_TO_CANONICAL:
        return BROKER_ALIAS_TO_CANONICAL[clean]

    # Символы с ведущим '#' (например, '#Germany40.r', '#US30.cash'): сохраняем ведущий '#' при отрезании суффикса,
    # чтобы фьючерсы вроде '#GER40_H27' или '#US100_H27' не нормализовались в спотовые каноны.
    if clean.startswith("#"):
        body = clean[1:]
        base_hash = re.split(r"[._\-#+]", body, maxsplit=1)[0]
        if base_hash and f"#{base_hash}" in BROKER_ALIAS_TO_CANONICAL:
            return BROKER_ALIAS_TO_CANONICAL[f"#{base_hash}"]
        return clean

    # Отрезаем разделительные суффиксы брокера: EURUSD.m, EURUSD.1, XAUUSD_raw, US500-cash, EURUSD#
    base = re.split(r"[._\-#+]", clean, maxsplit=1)[0]
    if not base:
        base = clean

    if base in BROKER_ALIAS_TO_CANONICAL:
        return BROKER_ALIAS_TO_CANONICAL[base]

    if base in KNOWN_INDICES:
        return base

    # Проверка на 6-символьную пару Forex/Metal + слитный суффикс (EURUSDm, GBPUSD2, XAUUSDpro)
    if len(base) >= 6:
        head6 = base[:6]
        tail = base[6:]
        c1, c2 = head6[:3], head6[3:]
        if (c1 in KNOWN_CURRENCIES or c1 in KNOWN_METALS) and c2 in KNOWN_CURRENCIES:
            if not tail or (len(tail) <= 6 and (tail.isalnum())):
                return head6

    # Проверка на индекс со слитным суффиксом (US500M, DE40CASH, USTECM, GER40M)
    for idx_name in _INDEX_LIST_BY_LEN:
        if base.startswith(idx_name):
            tail = base[len(idx_name):]
            if not tail or (len(tail) <= 6 and tail.isalpha()):
                return BROKER_ALIAS_TO_CANONICAL.get(idx_name, idx_name)

    return base


def _normalize_ticker(ticker: str) -> str:
    """Нормализует тикер ('EUR/USD', 'EURUSDm', 'EURUSD=X', 'XAUUSD.m', 'US500.cash') к ключу SPREAD_PIPS."""
    base = strip_broker_suffix(ticker)
    if base in SPREAD_PIPS:
        return base
    if f"{base}=X" in SPREAD_PIPS:
        return f"{base}=X"
    if len(base) == 6 and base.isalpha() and base[:3] not in KNOWN_METALS:
        return f"{base}=X"
    return base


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


def _nth_sunday(year: int, month: int, n: int) -> datetime:
    """Возвращает дату n-го воскресенья месяца (UTC 00:00)."""
    first = datetime(year, month, 1, tzinfo=timezone.utc)
    # Monday=0 .. Sunday=6
    days_to_sun = (6 - first.weekday()) % 7
    return first + timedelta(days=days_to_sun + 7 * (n - 1))


def is_us_dst(dt_utc: Optional[datetime] = None) -> bool:
    """
    Точное определение летнего времени США (EDT, UTC-4) без зависимости от системной tzdata:
    начинается во 2-е воскресенье марта в 07:00 UTC (02:00 EST),
    заканчивается в 1-е воскресенье ноября в 06:00 UTC (02:00 EDT).
    """
    dt = _to_utc(dt_utc)
    start_utc = _nth_sunday(dt.year, 3, 2) + timedelta(hours=7)
    end_utc = _nth_sunday(dt.year, 11, 1) + timedelta(hours=6)
    return start_utc <= dt < end_utc


def get_forex_ny_close_hour_utc(dt_utc: Optional[datetime] = None) -> int:
    """Час закрытия Нью-Йорка (17:00 NY) в UTC: 21 в EDT (лето), 22 в EST (зима)."""
    return 21 if is_us_dst(dt_utc) else 22


def is_forex_weekend_closed(dt_utc: Optional[datetime] = None) -> bool:
    """
    Возвращает True, если рынок Forex закрыт на выходные (с учётом US DST):
    - Зима (EST): Пт >= 22:00 UTC .. Вс < 22:00 UTC
    - Лето (EDT): Пт >= 21:00 UTC .. Вс < 21:00 UTC
    """
    dt = _to_utc(dt_utc)
    wd = dt.weekday()  # Mon=0 .. Fri=4, Sat=5, Sun=6
    close_hour = get_forex_ny_close_hour_utc(dt)
    if wd == 5:
        return True
    if wd == 4 and dt.hour >= close_hour:
        return True
    if wd == 6 and dt.hour < close_hour:
        return True
    return False


def _last_sunday(year: int, month: int) -> datetime:
    """Возвращает дату последнего воскресенья месяца (UTC 00:00)."""
    if month == 12:
        next_month = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
    else:
        next_month = datetime(year, month + 1, 1, tzinfo=timezone.utc)
    last_day = next_month - timedelta(days=1)
    days_back = (last_day.weekday() - 6) % 7
    return last_day - timedelta(days=days_back)


def is_eu_dst(dt_utc: Optional[datetime] = None) -> bool:
    """
    Точное определение летнего времени Европы (CEST, UTC+2):
    начинается в последнее воскресенье марта в 01:00 UTC,
    заканчивается в последнее воскресенье октября в 01:00 UTC.
    """
    dt = _to_utc(dt_utc)
    start_utc = _last_sunday(dt.year, 3) + timedelta(hours=1)
    end_utc = _last_sunday(dt.year, 10) + timedelta(hours=1)
    return start_utc <= dt < end_utc


def _get_instrument_session_bounds_utc(
    clean_ticker: str, day_utc: datetime
) -> Optional[Tuple[datetime, datetime]]:
    """Возвращает (open_utc, close_utc) для дня day_utc, если у инструмента есть дневная сессия."""
    spec = INSTRUMENT_TRADING_SESSIONS_UTC.get(clean_ticker)
    if spec is None:
        return None
    if day_utc.weekday() >= 5:
        return None
    open_sum, close_sum, open_win, close_win, region = spec
    ref_noon = day_utc.replace(hour=12, minute=0, second=0, microsecond=0)
    dst_active = is_us_dst(ref_noon) if region == "US" else is_eu_dst(ref_noon)
    open_h, open_m = open_sum if dst_active else open_win
    close_h, close_m = close_sum if dst_active else close_win
    open_dt = day_utc.replace(hour=open_h, minute=open_m, second=0, microsecond=0)
    close_dt = day_utc.replace(hour=close_h, minute=close_m, second=0, microsecond=0)
    return open_dt, close_dt


def is_instrument_session_open(ticker: str, now_utc: Optional[datetime] = None) -> bool:
    """
    Проверяет, открыта ли торговая сессия конкретного инструмента в момент now_utc:
    - для не-круглосуточных индексов (CA60, SWI20, ESP35, IT40, NETH25) учитывает выходные и ночной перерыв;
    - для круглосуточных Forex/металлов/24ч индексов учитывает выходные Forex (с US DST).
    """
    dt = _to_utc(now_utc)
    clean = strip_broker_suffix(ticker)
    if clean in INSTRUMENT_TRADING_SESSIONS_UTC:
        bounds = _get_instrument_session_bounds_utc(clean, dt)
        if bounds is None:
            return False
        open_dt, close_dt = bounds
        return open_dt <= dt < close_dt
    return not is_forex_weekend_closed(dt)


def compute_trading_hours_between(
    start_utc: datetime,
    end_utc: datetime,
    ticker: Optional[str] = None,
) -> float:
    """
    Вычисляет количество ТОРГОВЫХ часов между start_utc и end_utc:
    - если передан ticker из INSTRUMENT_TRADING_SESSIONS_UTC (CA60, SWI20, ESP35, IT40, NETH25),
      учитывает как выходные, так и внутридневные клиринговые/ночные паузы;
    - для остальных инструментов исключает 48-часовые окна выходного закрытия Forex (с учётом US DST).
    """
    s = _to_utc(start_utc)
    e = _to_utc(end_utc)
    if e <= s:
        return 0.0

    clean = strip_broker_suffix(ticker) if ticker else ""
    if clean and clean in INSTRUMENT_TRADING_SESSIONS_UTC:
        open_sec = 0.0
        day_cursor = s.replace(hour=0, minute=0, second=0, microsecond=0)
        end_day = e.replace(hour=0, minute=0, second=0, microsecond=0)
        while day_cursor <= end_day:
            bounds = _get_instrument_session_bounds_utc(clean, day_cursor)
            if bounds is not None:
                ov_start = max(s, bounds[0])
                ov_end = min(e, bounds[1])
                if ov_end > ov_start:
                    open_sec += (ov_end - ov_start).total_seconds()
            day_cursor += timedelta(days=1)
        return max(0.0, open_sec / 3600.0)

    total_sec = (e - s).total_seconds()
    closed_sec = 0.0

    # Идём по пятницам, покрывающим интервал [s - 7d, e]
    monday = (s - timedelta(days=s.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
    fri_date = monday + timedelta(days=4)
    if fri_date > s + timedelta(days=7):
        fri_date -= timedelta(days=7)
    # Также проверим предыдущую пятницу, если s приходится на выходные (Сб/Вс)
    fri_cursor = fri_date - timedelta(days=7)

    while fri_cursor < e:
        close_h = get_forex_ny_close_hour_utc(fri_cursor + timedelta(hours=12))
        fri_close = fri_cursor + timedelta(hours=close_h)
        sun_open = fri_close + timedelta(hours=48)
        ov_start = max(s, fri_close)
        ov_end = min(e, sun_open)
        if ov_end > ov_start:
            closed_sec += (ov_end - ov_start).total_seconds()
        fri_cursor += timedelta(days=7)

    return max(0.0, (total_sec - closed_sec) / 3600.0)


def get_market_session(now_utc: Optional[datetime] = None) -> str:
    """
    Определяет текущую торговую сессию Forex по UTC (с учётом US DST для закрытия NY/ролловера):
    - WEEKEND:  Пт >= NY_close .. Вс < NY_close (21:00 UTC летом / 22:00 UTC зимой)
    - ROLLOVER: [NY_close - 1h .. NY_close + 1h) в будни и [NY_close .. NY_close + 1h) в Вс
    - ASIAN:    после ролловера .. 07:00 UTC
    - LONDON:   07:00–12:00 UTC
    - OVERLAP:  12:00–16:00 UTC (пик ликвидности Лондон + Нью-Йорк)
    - NEW_YORK: 16:00 .. начало ролловера
    """
    dt = _to_utc(now_utc)
    if is_forex_weekend_closed(dt):
        return "WEEKEND"

    hour = dt.hour
    close_h = get_forex_ny_close_hour_utc(dt)  # 21 (EDT) или 22 (EST)
    rollover_start = close_h - 1               # 20 (EDT) или 21 (EST)
    rollover_end = close_h + 1                 # 22 (EDT) или 23 (EST)

    if rollover_start <= hour < rollover_end:
        return "ROLLOVER"

    if hour >= rollover_end or hour < 7:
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
    dt = _to_utc(now_utc)
    session = get_market_session(dt)
    close_h = get_forex_ny_close_hour_utc(dt)

    if session == "WEEKEND" and block_weekend:
        return (
            False,
            session,
            f"Рынок Forex закрыт на выходные (Пт {close_h:02d}:00 — Вс {close_h:02d}:00 UTC)",
        )

    if session == "ROLLOVER" and block_rollover:
        return (
            False,
            session,
            f"Окно банковского ролловера ({close_h - 1:02d}:00–{close_h + 1:02d}:00 UTC): расширенные спреды и низкая ликвидность",
        )

    return (True, session, f"Торговая сессия {session} активна")


def classify_asset_class(symbol: str) -> str:
    """
    Классифицирует тикер в один из классов активов:
    FOREX_MAJOR, FOREX_CROSS, FOREX_EXOTIC, METAL, INDEX.
    """
    clean = strip_broker_suffix(symbol)
    if clean in FOREX_MAJORS:
        return "FOREX_MAJOR"
    if clean in FOREX_CROSSES:
        return "FOREX_CROSS"
    if clean.startswith(("XAU", "XAG", "XPT", "XPD")):
        return "METAL"
    if clean in KNOWN_INDICES or any(ch.isdigit() for ch in clean):
        return "INDEX"
    return "FOREX_EXOTIC"


def compute_vol_percentile_1h(df_1h, period: int = 24) -> float:
    """
    Вычисляет строго каузальный перцентиль текущего Wilder ATR(period) относительно
    всей видимой 1h-истории (0..100). При недостатке баров возвращает 50.0 (нейтрально).
    """
    if df_1h is None or len(df_1h) < max(48, period * 2):
        return 50.0
    import numpy as np
    import pandas as pd

    high = df_1h["high"].astype(np.float64)
    low = df_1h["low"].astype(np.float64)
    close = df_1h["close"].astype(np.float64)
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr_series = tr.ewm(alpha=1.0 / float(period), adjust=False).mean().dropna()
    if len(atr_series) < 48:
        return 50.0
    curr_atr = float(atr_series.iloc[-1])
    if not np.isfinite(curr_atr):
        return 50.0
    return float((atr_series <= curr_atr).mean() * 100.0)
