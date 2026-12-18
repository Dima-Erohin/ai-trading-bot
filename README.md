# Kronos Forex AI Trading Bot (24/7 Autonomous System)

Автономная торговая AI-система для рынка Forex на базе foundation-моделей временных рядов **Kronos** (`Kronos-small` + `Kronos-base`), MTF-каскада **`1h (496 ➔ 16) ➔ 15m (400 ➔ 16)`**, ансамблирования траекторий, фильтра новостей, риск-менеджмента и управления позициями 24/7.

---

## Архитектура

- **Контур 1 — AI-Анализатор** (`screener.py`, `analyzer.py`, `ensemble.py`, `metrics.py`, `market_regime.py`):
  - **1h скрининг (`Kronos-small`, 3 сэмпла):** отбор кандидатов по масштабно-инвариантному скору (`ATR-ход`, $R^2$, `Sharpe`, `MAE`, `IQR`, консенсус сэмплов, штраф за спред).
  - **1h валидация + 15m OHLC-снайпер (`Kronos-base`, 5+3 сэмпла):** проверка консенсуса (`>= 70%`), `MAE/ATR`, `R²`, защита от сноса стопа (`predicted_stop_hit`), адаптивный SL (`0.85–1.35 × ATR_1h`), intraday TP (`<= 70% ADR` и `R:R` в диапазоне `1:1.8 – 1:3.5`) и лимитный `WAIT_PULLBACK`.
  - **Расписание AI-контура (UTC):** `00:00, 06:00, 07:00, 08:00, 10:00, 12:00, 14:00, 16:00` (`HH:00:15 UTC`) с авто-паузой на выходные, ролловер (`21:00–23:00 UTC`) и высокоимпактные новости.
- **Контур 2 — Исполнитель / Trade Manager** (`scheduler.py`, `trade_manager.py`, `risk_manager.py`, `news_filter.py`, `broker.py`, `storage.py`, `telegram_bot.py`):
  - **Риск-менеджмент:** фиксированный риск `1%` на сделку, авторасчёт лота, анти-корреляция валют (`<= 1` позиция на валюту), лимит `3` сделки, дневной Kill-Switch (`-2%` / `3` стопа подряд).
  - **Сопровождение сделок (каждые 60 сек, без AI):** серверные SL/TP, TTL лимиток `4ч` (и отмена при уходе `>50%` к TP), безубыток при `+1.0 R`, `Time-Exit` через `16ч`, защита от разворота.
  - **Хранилище и управление:** SQLite (`reports/trading_bot.db`) + Telegram-команды (`/status`, `/positions`, `/stats`, `/pause`, `/resume`, `/close_all`).

---

## Структура проекта

```text
├── config.py                     # Единая конфигурация таймфреймов, порогов, рисков и расписания
├── utils.py                      # JSON-санитайзинг (numpy / NaN / Inf)
├── data_provider.py              # Загрузка котировок (1h/15m), отсечение живой свечи, даты UTC
├── market_regime.py              # Спреды по 50 парам, классификатор торговых сессий и ролловера
├── ensemble.py                   # Multi-sample ансамблирование (медиана, консенсус, IQR/ATR)
├── metrics.py                    # MAE/MFE, прогнозный Sharpe, 15m OHLC-снайпер, уверенность
├── screener.py                   # Этап 1: ансамблевый 1h скрининг (Kronos-small)
├── analyzer.py                   # Этап 2–3: 1h валидация + 15m снайпер (Kronos-base)
├── storage.py                    # SQLite БД (WAL): баланс, ордера, позиции, статистика
├── broker.py                     # Абстрактный BaseBroker + PaperBroker (готово под MT5/cTrader/OANDA)
├── risk_manager.py               # Лот-сайзинг, анти-корреляция валют, дневной Kill-Switch
├── news_filter.py                # Экономический календарь (ForexFactory + кэш + overrides)
├── trade_manager.py              # Быстрый контур сопровождения сделок (SL/TP, BE, Time-Exit, TTL)
├── scheduler.py                  # 24/7 оркестратор двух контуров (--daemon / --once-scan / --once-tick)
├── telegram_bot.py               # Telegram-алерты и удалённое управление
├── api_server.py                 # FastAPI REST сервер (/health, /api/pairs, /api/scan)
├── bot.py                        # Разовый CLI-сканер (--once --pairs 20 --top 5)
├── backtest.py                   # Walk-forward бэктест и калибровка (--synthetic --calibrate)
├── kronos_trading_workflow.json  # Воркфлоу для n8n (v2)
├── Dockerfile & docker-compose.yml # Продакшен-сборка (kronos-api + autonomous-trader)
├── Kronos/model/                 # Архитектура модели и токенизатора Kronos
└── weights/                      # Локальные веса моделей (Tokenizer, Small, Base)
```

---

## Быстрый старт

### 1. Разовый скан рынка
```bash
python bot.py --once --pairs 20 --top 5
```

### 2. Автономный 24/7 Paper-Trading бот
```bash
# Задайте переменные окружения TELEGRAM_BOT_TOKEN и TELEGRAM_CHAT_ID (опционально)
python scheduler.py --daemon --pairs 20 --top 5
```

### 3. Walk-Forward бэктест и калибровка
```bash
python backtest.py --synthetic --calibrate
```

### 4. Продакшен в Docker (Linux / WSL)
```bash
TELEGRAM_BOT_TOKEN="..." TELEGRAM_CHAT_ID="..." docker compose up -d --build
```


---

## 24/7 Production: Modal.com (NVIDIA L4, Zero-Idle) + Linux VPS (Docker + Wine + Xvfb MT5)

Архитектура разделена на два контура:
- **GPU по требованию (`modal_inference.py`):** просыпается на Modal.com (`NVIDIA L4`) ровно 3 раза в сутки (`00:00`, `06:00`, `08:00 UTC`), прогоняет 55 инструментов v2 за ~6–10 секунд и гасится через **15 секунд** (`scaledown_window=15`, `max_containers=1`, `timeout=140`). Расход ~0.75 GPU-часа/мес (~$0.60/мес, укладывается в бесплатный тир Modal $30/мес).
- **Дешёвый Linux CPU VPS (24/7):** держит headless MetaTrader 5 в контейнере `mt5-wine` (Wine + Xvfb + приватный RPyC-мост `mt5linux`) и лёгкий контейнер `autonomous-trader` (без PyTorch, 60с тик сопровождения + 24/7 Telegram-мониторинг и алерты ошибок).

### Шаг 1. Одноразовый деплой GPU-инференса на Modal.com (с ПК)
```bash
pip install modal
modal setup

# 1. Создаём постоянный Volume и загружаем дообученные веса weights_finetuned/
modal volume create kronos-finetuned-weights
modal volume put kronos-finetuned-weights weights_finetuned/Kronos-Tokenizer-base /Kronos-Tokenizer-base
modal volume put kronos-finetuned-weights weights_finetuned/Kronos-small /Kronos-small
modal volume put kronos-finetuned-weights weights_finetuned/Kronos-base /Kronos-base

# 2. Создаём секрет API-ключа (придумайте случайную длинную строку)
modal secret create kronos-api-secret KRONOS_API_KEY="ЗАМЕНИТЕ_НА_СЛУЧАЙНЫЙ_КЛЮЧ"

# 3. Деплоим endpoint (выведет URL вида https://<user>--kronos-trading-inference-kronosinferenceservice-scan.modal.run)
modal deploy modal_inference.py
```

### Шаг 2. Запуск 24/7 бота на Linux VPS (терминал-only, без GUI)
```bash
git clone https://github.com/Dima-Erohin/ai-trading-bot.git
cd ai-trading-bot
cp .env.example .env
nano .env  # заполните TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, MODAL_ENDPOINT_URL, KRONOS_API_KEY, MT5_LOGIN/PASSWORD/SERVER

docker compose -f docker-compose.linux-mt5.yml up -d --build
docker compose -f docker-compose.linux-mt5.yml logs -f autonomous-trader
```

### Вариант B: Двойной демо-контур (`1%` vs `2%` риска на одном Modal-скане)
Позволяет сравнивать на одном Linux VPS (рекомендуется 4–8 ГБ RAM) два независимых Demo-счёта MT5 с одинаковыми сигналами (1 вызов Modal L4 за слот, 1 общий Telegram-бот с метками `[DEMO 1%]` / `[DEMO 2%]`):
```bash
cp .env.example .env
nano .env  # заполните MT5_*_1PCT, MT5_*_2PCT, MODAL_ENDPOINT_URL, KRONOS_API_KEY, TELEGRAM_*
docker compose -f docker-compose.linux-mt5-dual.yml up -d --build
docker compose -f docker-compose.linux-mt5-dual.yml logs -f autonomous-trader
```
В Telegram команды `/status`, `/positions`, `/stats` показывают оба счёта рядом, а `/pause demo_2pct`, `/resume demo_2pct`, `/close_all demo_2pct` умеют управлять каждым счётом по отдельности (без аргумента — сразу обоими).

### Управление с телефона (Telegram)
- `/status` — баланс, equity, дневной PnL, статус паузы/Kill-Switch, следующий AI-скан
- `/health` — аптайм, режим AI/брокера, время последнего тика и скана, последняя ошибка
- `/positions` — открытые позиции и отложенные лимитки (с точностью котировок по инструменту)
- `/stats` — статистика из SQLite (`WinRate`, `PF`, `Total R`, `Max DD`, `Net PnL`)
- `/pause` / `/resume` — пауза и возобновление (со сбросом Kill-Switch)
- `/close_all` — экстренное закрытие всех позиций, отмена лимиток и постановка на паузу
