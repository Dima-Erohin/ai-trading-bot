import math
import os
import threading
from pathlib import Path

# Базовые директории
BASE_DIR = Path(__file__).resolve().parent

# Единый процесс-глобальный замок для потокобезопасного IPC с MetaTrader 5
MT5_IPC_LOCK = threading.RLock()


def _parse_dotenv_value(raw_val: str) -> str:
    """Безопасно парсит значение из .env: учитывает кавычки и inline-комментарии."""
    val = raw_val.strip()
    if not val:
        return ""
    if val[0] in ('"', "'"):
        quote = val[0]
        end_idx = val.find(quote, 1)
        if end_idx != -1:
            return val[1:end_idx]
        return val[1:]
    # Без кавычек: отрезаем inline-комментарий вида "value # comment"
    hash_idx = val.find(" #")
    if hash_idx == -1:
        hash_idx = val.find("\t#")
    if hash_idx != -1:
        val = val[:hash_idx]
    return val.strip()


def _load_dotenv(env_path: Path) -> None:
    """Легкая загрузка переменных окружения из .env без внешних зависимостей."""
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            key, val = line.split("=", 1)
            key = key.strip()
            parsed_val = _parse_dotenv_value(val)
            if key:
                # Перезаписываем только отсутствующие или пустые (например, от docker-compose `${VAR:-}`)
                if not os.environ.get(key):
                    os.environ[key] = parsed_val
    except Exception:
        pass


_load_dotenv(BASE_DIR / ".env")

_ENV_WEIGHTS_DIR = os.getenv("KRONOS_WEIGHTS_DIR", "").strip()
WEIGHTS_DIR = Path(_ENV_WEIGHTS_DIR) if _ENV_WEIGHTS_DIR else (BASE_DIR / "weights")
BASE_WEIGHTS_DIR = BASE_DIR / "weights"
KRONOS_DIR = BASE_DIR / "Kronos"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Источник рыночных котировок: "yfinance" или "mt5" (автоматически "mt5" при --broker mt5)
DATA_SOURCE = os.getenv("DATA_SOURCE", "yfinance").strip().lower()


def _resolve_weight_subdir(subdir: str) -> str:
    candidate = WEIGHTS_DIR / subdir
    if candidate.is_dir():
        return str(candidate)
    return str(BASE_WEIGHTS_DIR / subdir)


# Пути к локальным весам моделей (поддержка KRONOS_WEIGHTS_DIR с фолбэком токенизатора на weights/)
TOKENIZER_PATH = _resolve_weight_subdir("Kronos-Tokenizer-base")
SMALL_MODEL_PATH = _resolve_weight_subdir("Kronos-small")
BASE_MODEL_PATH = _resolve_weight_subdir("Kronos-base")

# 50 валютных пар Forex (Yahoo Finance тикеры: Majors, Minors, Crosses, Liquid Exotics)
FOREX_PAIRS = [
    # 7 Основных валютных пар (Majors)
    "EURUSD=X", "GBPUSD=X", "USDJPY=X", "USDCHF=X", "AUDUSD=X", "USDCAD=X", "NZDUSD=X",
    
    # 21 Кросс-курсы (Crosses / Minors)
    "EURGBP=X", "EURJPY=X", "GBPJPY=X", "AUDJPY=X", "EURAUD=X", "EURCAD=X", "EURNZD=X",
    "EURCHF=X", "GBPCHF=X", "GBPAUD=X", "GBPCAD=X", "GBPNZD=X", "AUDCAD=X", "AUDCHF=X",
    "AUDNZD=X", "CADJPY=X", "CHFJPY=X", "CADCHF=X", "NZDJPY=X", "NZDCAD=X", "NZDCHF=X",
    
    # 22 Ликвидные кросс и экзотические пары
    "USDSEK=X", "USDNOK=X", "USDSGD=X", "USDZAR=X", "USDMXN=X", "USDTRY=X", "USDPLN=X",
    "USDCNH=X", "USDHKD=X", "EURSEK=X", "EURNOK=X", "EURPLN=X", "EURTRY=X", "EURZAR=X",
    "GBPSEK=X", "GBPNOK=X", "GBPZAR=X", "SGDJPY=X", "ZARJPY=X", "TRYJPY=X", "NOKJPY=X", "SEKJPY=X"
]

METALS_UNIVERSE = [
    "XAUUSD", "XAUEUR", "XAUAUD", "XAUCHF", "XAUGBP",
    "XAGUSD", "XAGEUR", "XAGAUD", "XPTUSD", "XPDUSD",
]

INDICES_UNIVERSE = [
    "US500", "USTEC", "US30", "US2000", "DE40", "UK100",
    "EUSTX50", "FRA40", "ESP35", "JPN225", "HK50", "AUS200",
    "CA60", "SWI20", "IT40", "NETH25",
]

FULL_TRADING_UNIVERSE = FOREX_PAIRS + METALS_UNIVERSE + INDICES_UNIVERSE

# Параметры таймфреймов: Intraday каскад 1h -> 15m (классический MTF шаг 4:1)
MACRO_TIMEFRAME = "1h"
MACRO_LOOKBACK = 496       # 496 свечей 1h (~20.7 дней истории)
MACRO_PRED_LEN = 16        # 16 свечей прогноза (16 часов вперед — 1-1.5 торговые сессии)
MAX_CONTEXT_WINDOW = MACRO_LOOKBACK + MACRO_PRED_LEN  # 512 (полное контекстное окно Kronos)

MICRO_TIMEFRAME = "15m"
MICRO_LOOKBACK = 400       # 400 свечей 15m (~4.2 торговых дня структуры)
MICRO_PRED_LEN = 16        # 16 свечей прогноза 15m (следующие 4 часа для снайперского входа)

# Количество пар для скрининга и отбора
NUM_PAIRS_SCAN = 10        # Сканируем 10 валютных пар на 1h младшей моделью
TOP_CANDIDATES_COUNT = 3   # Отбираем топ-3 пары для глубокого анализа старшей моделью

# Торговые пороги для рынка Forex (Intraday 16h + 15m снайпер)
MIN_EXPECTED_RETURN_PCT = 0.14   # Минимальный ожидаемый 16h ход (%) для определения тренда
MIN_MACRO_RETURN_PCT = 0.18      # Минимальный 16h потенциал (%) для подтвержденного сигнала
MIN_SCREENER_ATR_MOVE = 0.45     # Минимальный ход в единицах 16h-волатильности для приоритета в Screener
MIN_CONFIDENCE_SCORE = 60.0      # Минимальный уровень уверенности модели (0 - 100) для LONG/SHORT
MIN_RISK_REWARD_RATIO = 1.8      # Минимально допустимый Risk/Reward (1:1.8) для intraday LONG/SHORT
MAX_RISK_REWARD_RATIO = 3.5      # Верхняя граница реалистичного R:R (1:3.5)

# Автоматическое масштабирование Stop-Loss и Take-Profit под волатильность каждой пары
MIN_SL_ATR_1H_MULT = 0.85        # Минимум 0.85 * ATR_1h (естественная 15m-структура, шире 5m шума)
MAX_SL_ATR_1H_MULT = 1.35        # Максимум 1.35 * ATR_1h (сохраняет рабочий R:R 1:2..1:3.5 на 16h цели)
MAX_TP_ADR_MULT = 0.70           # Intraday TP не превышает 70% среднего дневного хода (10-дн. ADR)
ADR_LOOKBACK_DAYS = 10           # Глубина расчета среднего дневного диапазона (ADR) в днях

# Параметры инференса Kronos и ансамбля сэмплов
TEMPERATURE = 0.5
TOP_P = 0.9
SAMPLE_COUNT = 1
SCREENER_SAMPLE_COUNT = 3
ANALYZER_SAMPLE_COUNT = 5
MIN_SAMPLE_CONSENSUS = 0.70      # Минимальная согласованность сэмплов по направлению (70%)
MAX_IQR_ATR_RATIO = 1.50         # Максимальный разброс IQR прогноза относительно ATR
MAX_MAE_ATR_RATIO = 0.85         # Максимальная ошибка MAE относительно ATR
MIN_MACRO_R2 = 0.65              # Минимальный R^2 линейности макро-траектории (отсекает шумные <0.65)
MIN_VOLATILITY_PERCENTILE = 33.3 # Отсечение мёртвого флэта LOW_VOL (<33.3% перцентиль ATR_1h)
EXCLUDE_ASSET_CLASSES = ("FOREX_CROSS",)  # Исключаем убыточные кроссы Forex (высокий спред + шум)

# Пакет фильтров качества сетапа B-soft + ScreenerRank <= 6 (паритет Live и gpu_backtest.py)
MAX_SCREENER_RANK = 6            # Максимальный ранг Kronos-small, передаваемый в Kronos-base (без добора #7+)
MAX_ADX_1H = 30.0                # Строгий порог перегретого тренда: допускается только adx_1h < MAX_ADX_1H
MAX_SPREAD_TO_SL_RATIO = 0.15    # Максимальный налог спреда: spread_price / sl_dist <= 0.15
MIN_SL_ATR_1H = 0.55             # Нижняя граница коридора стопа к ATR_1h (sl_dist / atr_1h >= 0.55)
MAX_SL_ATR_1H = 1.30             # Верхняя граница коридора стопа к ATR_1h (sl_dist / atr_1h <= 1.30)

# Фильтры рыночного режима и качества данных
BLOCK_WEEKEND = True             # Блокировать торговлю в выходные (Пт 22:00 — Вс 22:00 UTC)
BLOCK_ROLLOVER = True            # Блокировать торговлю в окно ролловера (21:00–23:00 UTC)
DROP_INCOMPLETE_BAR = True       # Отбрасывать незакрытую текущую live-свечу перед прогнозом

# Webhook для уведомлений (n8n / Telegram)
WEBHOOK_URL = os.getenv("TRADING_BOT_WEBHOOK_URL", "")

# ---------------------------------------------------------------------------
# Параметры автономного 24/7 торгового контура (Paper / Demo / Live)
# ---------------------------------------------------------------------------
INITIAL_BALANCE = 10000.0        # Начальный виртуальный баланс для PaperBroker (USD)
RISK_PER_TRADE_PCT = 1.0         # Фиксированный риск на сделку (% от баланса)
MAX_TOTAL_OPEN_RISK_PCT = 2.0    # Макс. совокупный риск открытых позиций (% от баланса)
MAX_OPEN_POSITIONS = 3           # Максимум одновременных позиций и лимиток
MAX_PER_CURRENCY = 1             # Анти-корреляция: не более 1 сделки на одну валюту
DAILY_MAX_LOSS_PCT = 2.0         # Дневной Kill-Switch (% просадки от начала дня)
MAX_CONSECUTIVE_LOSSES = 3       # Kill-Switch по серии стопов подряд
MIN_SL_PIPS = 3.0                # Минимальный допустимый SL (защита от 50-лотового входа на микро-SL)
MAX_LOT_RISK_OVERSHOOT = 1.35    # Макс. допустимое превышение риска из-за volume_min (иначе отказ)

# Round-trip комиссия Raw/Razor-счёта (USD за 1.00 стандартный лот) по классам активов; 0.0 = отключено
_ENV_COMM_FX = os.getenv("COMMISSION_PER_LOT_FX_USD", "").strip()
COMMISSION_PER_LOT_FX_USD = float(_ENV_COMM_FX) if _ENV_COMM_FX else 7.0
_ENV_COMM_METAL = os.getenv("COMMISSION_PER_LOT_METAL_USD", "").strip()
COMMISSION_PER_LOT_METAL_USD = float(_ENV_COMM_METAL) if _ENV_COMM_METAL else 7.0
_ENV_COMM_INDEX = os.getenv("COMMISSION_PER_LOT_INDEX_USD", "").strip()
COMMISSION_PER_LOT_INDEX_USD = float(_ENV_COMM_INDEX) if _ENV_COMM_INDEX else 0.0

LIMIT_ORDER_TTL_HOURS = 4.0      # Срок жизни отложенной лимитки WAIT_PULLBACK (торговые часы)
LIMIT_CANCEL_PROGRESS_PCT = 0.50 # Отмена неисполненной лимитки, если цена прошла >50% к TP
BREAKEVEN_TRIGGER_R = 1.0        # Перевод SL в безубыток при достижении +1.0 R
MAX_HOLD_HOURS = 16.0            # Time-Exit: принудительное закрытие через 16 торговых часов
MARKET_CLOSED_RETRY_COOLDOWN_SEC = 300.0  # Cooldown (сек) при отложенном TIME_EXIT / EXPIRED_TTL на закрытом рынке (10018)
REVERSAL_CONSENSUS_THRESHOLD = 0.80  # Порог консенсуса Kronos-base для закрытия по развороту

# Экономический календарь (блокировка валюты вокруг High-impact новостей)
NEWS_BLOCK_BEFORE_HOURS = 3.0
NEWS_BLOCK_AFTER_HOURS = 1.0
NEWS_FAIL_CLOSED = True          # Fail-closed при недоступном/устаревшем календаре новостей
NEWS_INCLUDE_USD_FOR_GLOBAL_INDICES = True  # Учитывать US High-impact новости (CPI/NFP/FOMC) для глобальных индексов

# Расписание AI-контура (часы UTC, запуск в HH:00:15 UTC)
# Отсечены шумные окна 07:00 (лондонский вынос), 10:00 (обед) и 12-16 (NY/макро-шипы)
AI_SCAN_HOURS_UTC = (0, 6, 8)
TRADE_TICK_INTERVAL_SEC = 60     # Интервал проверки открытых позиций и лимиток (сек)

# MetaTrader 5 (Windows нативно или Linux Docker через mt5-wine RPyC-мост)
MT5_TERMINAL_PATH = os.getenv("MT5_TERMINAL_PATH", r"C:\Programs\MetaTrader5\terminal64.exe").strip()
MT5_BRIDGE_HOST = os.getenv("MT5_BRIDGE_HOST", "").strip()
MT5_BRIDGE_PORT = int(os.getenv("MT5_BRIDGE_PORT", "18812").strip() or "18812")
MT5_BRIDGE_TIMEOUT_SEC = float(os.getenv("MT5_BRIDGE_TIMEOUT_SEC", "45").strip() or "45")
MT5_MAGIC_NUMBER = int(os.getenv("MT5_MAGIC_NUMBER", "20261209"))
_ENV_MT5_UTC_OFFSET = os.getenv("MT5_SERVER_UTC_OFFSET_HOURS", "").strip()
MT5_SERVER_UTC_OFFSET_HOURS = float(_ENV_MT5_UTC_OFFSET) if _ENV_MT5_UTC_OFFSET else None
MT5_UTC_OFFSET_TTL_SEC = float(os.getenv("MT5_UTC_OFFSET_TTL_SEC", "900").strip() or "900")

# Modal.com Serverless GPU (NVIDIA L4) — строгие таймауты против сжигания квоты
MODAL_ENDPOINT_URL = os.getenv("MODAL_ENDPOINT_URL", "").strip().rstrip("/")
MODAL_CONNECT_TIMEOUT_SEC = float(os.getenv("MODAL_CONNECT_TIMEOUT_SEC", "15.0"))
MODAL_READ_TIMEOUT_SEC = float(os.getenv("MODAL_READ_TIMEOUT_SEC", "145.0"))

# Группировка AI-сканов по уникальному брокерскому фиду и защита от импульсного дрейфа входа
_ENV_GROUP_SCANS_BY_BROKER = os.getenv("GROUP_SCANS_BY_BROKER", "1").strip().lower()
GROUP_SCANS_BY_BROKER = _ENV_GROUP_SCANS_BY_BROKER not in ("0", "false", "no", "off")
_ENV_MAX_ENTRY_DRIFT = os.getenv("MAX_ENTRY_DRIFT_SL_RATIO", "").strip()
MAX_ENTRY_DRIFT_SL_RATIO = float(_ENV_MAX_ENTRY_DRIFT) if _ENV_MAX_ENTRY_DRIFT else 0.35

# Отчётность, дашборд и внешний мониторинг (Этапы 1–2)
EQUITY_SNAPSHOT_INTERVAL_MIN = float(os.getenv("EQUITY_SNAPSHOT_INTERVAL_MIN", "15") or "15")
LIVE_TELEMETRY_OPEN_SEC = float(os.getenv("LIVE_TELEMETRY_OPEN_SEC", "4.0") or "4.0")
LIVE_TELEMETRY_IDLE_SEC = float(os.getenv("LIVE_TELEMETRY_IDLE_SEC", "20.0") or "20.0")
DAILY_REPORT_UTC_HOUR = int(os.getenv("DAILY_REPORT_UTC_HOUR", "21") or "21")
DASHBOARD_URL = os.getenv("DASHBOARD_URL", "").strip()
HEALTHCHECKS_PING_URL = os.getenv("HEALTHCHECKS_PING_URL", "").strip()


def get_round_trip_commission_per_lot_usd(symbol: str, enabled: bool = True) -> float:
    """
    Возвращает round-trip комиссию Raw/Razor-счёта (USD за 1.00 стандартный лот) по классу актива:
    - FOREX_MAJOR / FOREX_EXOTIC / FOREX_CROSS -> COMMISSION_PER_LOT_FX_USD
    - METAL -> COMMISSION_PER_LOT_METAL_USD
    - INDEX -> COMMISSION_PER_LOT_INDEX_USD
    - неизвестный класс, пустой тикер, enabled=False или отрицательное значение -> 0.0
    """
    if not enabled or not symbol or not isinstance(symbol, str) or not symbol.strip():
        return 0.0

    from market_regime import classify_asset_class

    asset_class = classify_asset_class(symbol)
    if asset_class in ("FOREX_MAJOR", "FOREX_EXOTIC", "FOREX_CROSS"):
        raw_rate = COMMISSION_PER_LOT_FX_USD
    elif asset_class == "METAL":
        raw_rate = COMMISSION_PER_LOT_METAL_USD
    elif asset_class == "INDEX":
        raw_rate = COMMISSION_PER_LOT_INDEX_USD
    else:
        return 0.0

    try:
        rate = float(raw_rate)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(rate) or rate <= 0.0:
        return 0.0
    return rate


def get_active_trading_universe(include_metals_and_indices: bool = True) -> list:
    """
    Возвращает активный список инструментов с учётом config.EXCLUDE_ASSET_CLASSES.
    Для MT5/Modal v2: 55 инструментов (7 Majors + 22 Exotics + 10 Metals + 16 Indices).
    """
    from market_regime import classify_asset_class

    base_list = FULL_TRADING_UNIVERSE if include_metals_and_indices else FOREX_PAIRS
    excluded = set(EXCLUDE_ASSET_CLASSES)
    if not excluded:
        return list(base_list)
    return [sym for sym in base_list if classify_asset_class(sym) not in excluded]


def get_default_db_path(broker_type: str = "paper", allow_live: bool = False) -> Path:
    """
    Возвращает изолированный путь к SQLite БД для каждого режима брокера,
    чтобы Paper / MT5 Demo / MT5 Live никогда не смешивали балансы и позиции.
    """
    b = (broker_type or "paper").strip().lower()
    if b == "mt5":
        name = "mt5_live_trades.db" if allow_live else "mt5_demo_trades.db"
        return REPORTS_DIR / name
    return REPORTS_DIR / "autonomous_trades.db"
