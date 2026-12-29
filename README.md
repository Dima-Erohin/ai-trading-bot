# Qweser Multi-Asset AI Trading Bot (24/7 Autonomous System)

Автономная торговая AI-система **Qweser** для рынков **Forex (Majors + Exotics), Metals и Indices** (`55` активных инструментов, `FOREX_CROSS` исключены) на базе дообученных foundation-моделей временных рядов **Kronos** (`Kronos-small` + `Kronos-base`), MTF-каскада **`1h (496 ➔ 16) ➔ 15m (400 ➔ 16)`**, ансамблирования траекторий, фильтра новостей, риск-менеджмента, Telegram Mini App дашборда (WebSocket real-time + RBAC) и управления позициями 24/7.

---

## Архитектура

- **Контур 1 — AI-Анализатор** (`screener.py`, `analyzer.py`, `ensemble.py`, `metrics.py`, `market_regime.py`, `modal_inference.py`):
  - **1h скрининг (`Kronos-small`, 3 сэмпла):** фильтр `FOREX_CROSS` и `LOW_VOL` (`vol_percentile < 33.3%`), ранжирование по масштабно-инвариантному скору (`ATR-ход`, $R^2$, `Sharpe`, `MAE`, `IQR`, консенсус сэмплов, штраф за спред) и передача в тяжёлую модель **строго топ-6 (`MAX_SCREENER_RANK = 6`)**.
  - **1h валидация + 15m OHLC-снайпер (`Kronos-base`, 5+3 сэмпла):** проверка консенсуса (`>= 70%`), `MAE/ATR`, `R² >= 0.65`, защита от сноса стопа (`predicted_stop_hit`), адаптивный SL (`0.85–1.35 × ATR_1h`), intraday TP (`<= 70% ADR`, `R:R` `1:1.8–1:3.5`), лимитный `WAIT_PULLBACK` и пакет гейтов качества **`B-soft + ScreenerRank <= 6`**: `ADX_1h < 30`, `Spread/SL <= 15%`, `SL/ATR_1h ∈ [0.55, 1.30]`.
  - **Расписание AI-контура (UTC):** `00:00, 06:00, 08:00` (`HH:00:15 UTC`) с авто-паузой на выходные, ролловер (`21:00–23:00 UTC`) и высокоимпактные новости.
- **Контур 2 — Исполнитель / Trade Manager** (`scheduler.py`, `trade_manager.py`, `risk_manager.py`, `news_filter.py`, `broker.py`, `mt5_broker.py`, `mt5_bridge.py`, `storage.py`, `user_store.py`, `telegram_bot.py`):
  - **Риск-менеджмент и pre-trade защита:** фиксированный риск `1%` (или `1%` vs `2%` в Dual-Demo режиме), точный лот-сайзинг через `order_calc_profit`, **живой pre-trade гейт `live_spread / SL <= 15%`** и **защита от дрейфа цены входа `MAX_ENTRY_DRIFT_SL_RATIO = 0.35`** в `mt5_broker.py`, анти-корреляция валют (`<= 1` позиция на валюту), лимит `3` сделки (`MAX_TOTAL_OPEN_RISK_PCT = 2%` / `4%`), дневной Kill-Switch (`-2%` / `3` стопа подряд). Подробная спецификация `Balance`/`Equity`, формулы дневного бюджета, `/resume` и Live-защиты: [docs/RISK_SEMANTICS.md](docs/RISK_SEMANTICS.md).
  - **Сопровождение сделок и телеметрия (без AI):** тик каждые `60с` (серверные SL/TP, TTL лимиток `4ч`, отмена при уходе `>50%` к TP, безубыток на `+1.0 R`, `Time-Exit` через `16ч` торгового времени, защита от встречного AI-разворота `consensus >= 0.80`), адаптивная live-телеметрия MT5 (`4с` при открытых позициях / `20с` в простое → `.live_state.json`), `equity_snapshots` каждые `15м`, `.heartbeat`, ежедневная сводка (`21:00 UTC`) и Dead Man's Switch (`HEALTHCHECKS_PING_URL`).
  - **Хранилище и RBAC:** SQLite WAL (`reports/mt5_demo_1pct.db`, `reports/mt5_demo_2pct.db`, `reports/mt5_demo_trades.db`) + отдельная БД пользователей и инвайтов `reports/users.db` (`super_admin` > `admin` > `viewer` + гранулярные флаги `can_invite`, `can_pause`, `can_close_all`, `can_view_tech`).
- **Контур 3 — Read-Only Dashboard & Telegram Mini App** (`dashboard/`, `Dockerfile.dashboard`):
  - FastAPI + WebSocket (`/api/ws`) + React/Vite/Tailwind (`V2 Liquid Glass`) на изолированной Docker-сети `qweser-dashboard-net` за Caddy HTTPS (`https://qweser-trading-bot.duckdns.org`).
  - Торговые SQLite БД читаются строго в режиме `?mode=ro` + `PRAGMA query_only = ON`; аутентификация по Telegram WebApp `initData` (HMAC-SHA256); строгая изоляция технической информации для `viewer` без `can_view_tech` и мгновенный отзыв WebSocket (`4003`) при `/kick`.

---

## Структура проекта

```text
├── AGENTS.md                         # Единая память проекта для ИИ-агентов (архитектура, инварианты, статус)
├── config.py                         # Единая конфигурация таймфреймов, гейтов B-soft+Rank<=6, рисков и расписания
├── utils.py                          # JSON-санитайзинг (numpy / NaN / Inf)
├── data_provider.py                  # Загрузка котировок (MT5 / yfinance, 1h/15m), true UTC, брокерские алиасы
├── market_regime.py                  # Спреды, классы активов (55 активных v2), сессии и ролловер
├── ensemble.py                       # Multi-sample ансамблирование (медиана, консенсус, IQR/ATR)
├── metrics.py                        # MAE/MFE, прогнозный Sharpe, 15m OHLC-снайпер, уверенность
├── screener.py                       # Этап 1: ансамблевый 1h скрининг (Kronos-small)
├── analyzer.py                       # Этап 2–3: 1h валидация + 15m снайпер (Kronos-base)
├── bot.py                            # Локальный CLI-сканер / fallback для scheduler (--once --pairs 20 --top 5)
├── modal_inference.py                # Serverless GPU-инференс на Modal.com (L4 -> A10 -> T4 -> L40S, Zero-Idle)
├── storage.py                        # SQLite БД (WAL): баланс, ордера, позиции, equity_snapshots, статистика
├── user_store.py                     # SQLite RBAC хранилище (reports/users.db): роли, флаги, инвайты, заявки
├── broker.py                         # Абстрактный BaseBroker + PaperBroker
├── mt5_broker.py                     # Исполнение и сопровождение сделок в MetaTrader 5 (Demo-only guard)
├── mt5_bridge.py                     # Мульти-эндпоинт мост MT5 (нативный Windows или RPyC Linux/Wine)
├── risk_manager.py                   # Лот-сайзинг, анти-корреляция валют, дневной Kill-Switch
├── news_filter.py                    # Экономический календарь (ForexFactory + кэш + overrides)
├── trade_manager.py                  # Быстрый контур сопровождения сделок (SL/TP, BE, Time-Exit, TTL)
├── scheduler.py                      # 24/7 оркестратор двух контуров + live-телеметрия 4s/20s (Single & --dual-demo)
├── telegram_bot.py                   # Telegram-алерты, multi-user RBAC, инвайты (shareMessage) и удалённое управление
├── dashboard/                        # Read-Only FastAPI + WebSocket backend и React/Vite V2 Mini App (`dashboard/web/`)
├── export_mt5_history.py             # Выгрузка true-UTC истории 1h+15m из MT5 в data_history/
├── finetune_kronos.py                # Симметричное GPU-дообучение Kronos-small / Kronos-base (zero-leakage)
├── gpu_backtest.py                   # Zero-lookahead GPU Walk-Forward бэктестер (с поддержкой шардинга)
├── Dockerfile.trader                 # Лёгкий Linux-контейнер 24/7 торгового контура (без PyTorch)
├── Dockerfile.dashboard              # Multi-stage контейнер Qweser Dashboard & Telegram Mini App (non-root appuser)
├── docker/mt5-wine/                  # Headless MT5 в Linux (Wine + Xvfb + RPyC mt5linux + healthcheck + servers.dat)
├── docker-compose.linux-mt5.yml      # Стек для 1 MT5 Demo-счёта + Dashboard на Linux VPS
├── docker-compose.linux-mt5-dual.yml # Стек Dual-Demo (1% vs 2% риска + изолированный Dashboard) на Linux VPS
├── docs/RISK_SEMANTICS.md            # Спецификация Balance/Equity, дневного бюджета, Kill-Switch и /resume
├── tests/                            # Набор unit/integration тестов (T01–T35, S1–S5, B-soft + Rank<=6, RBAC, WS)
├── run_autonomous.sh                 # Скрипт запуска scheduler.py --daemon
├── run_gpu_backtest.sh               # Скрипт запуска gpu_backtest.py на GPU-хосте
├── run_gpu_finetune.sh               # Скрипт запуска finetune_kronos.py на GPU-хосте
├── Kronos/model/                     # Архитектура базовой ML-модели и токенизатора Kronos
├── weights/                          # Базовые предобученные веса Kronos (для дообучения с нуля)
└── weights_finetuned/                # Дообученные продакшен-веса (загружены в Modal Volume)
```

---

## Быстрый старт (Linux / WSL)

### 1. Запуск автотестов и разового скана
```bash
python3 -m pytest -q
python3 bot.py --once --pairs 20 --top 5
```

### 2. Автономный 24/7 Paper-Trading бот (локально)
```bash
python3 scheduler.py --daemon --broker paper
```

### 3. GPU-дообучение и каузальный OOS-бэктест на GPU-хосте (Vast.ai)
```bash
# Дообучение (нужна полная годовая выгрузка через export_mt5_history.py)
./run_gpu_finetune.sh --data-dir data_history --out-dir weights_finetuned --model both

# Каузальный OOS-бэктест (портфельный риск-движок включён по умолчанию; --unconstrained отключает его)
./run_gpu_backtest.sh --data-dir data_history_oos --weights-dir weights_finetuned --start-date 2026-10-01 --commission-r 0.05 --swap-r-per-day 0.02
```

---

## 24/7 Production: Modal.com (GPU Fallback, Zero-Idle) + Linux VPS (Docker + Wine MT5 + Qweser Dashboard)

Архитектура разделена на три изолированных контура:
- **GPU по требованию (`modal_inference.py`):** просыпается на Modal.com (цепочка GPU fallback `L4 → A10 → T4 → L40S`, настраивается через `MODAL_GPU`) ровно 3 раза в сутки (`00:00`, `06:00`, `08:00 UTC`), прогоняет 55 инструментов на `Kronos-small` и топ-6 на `Kronos-base` за ~6–10 секунд и гасится через **15 секунд** (`scaledown_window=15`, `max_containers=1`, `timeout=140`). Расход <0.75 GPU-часа/мес (~$0.60/мес, укладывается в бесплатный тир Modal $30/мес).
- **Торговый Linux CPU VPS (24/7):** держит headless MetaTrader 5 в контейнерах `mt5-wine-*` (Wine + Xvfb + приватный RPyC-мост `mt5linux` + предзагруженный `docker/mt5-wine/servers.dat` с брокерскими алиасами Pepperstone/FxPro) и лёгкий контейнер `autonomous-trader` (без PyTorch, 60с тик + 4с/20с live-телеметрия + 24/7 Telegram-бот).
- **Qweser Dashboard & Telegram Mini App (`dashboard`):** отдельный контейнер в изолированной сети `qweser-dashboard-net` (без сетевого доступа к RPyC MT5 и без MT5-паролей в env), публикует только `127.0.0.1:8080` под Caddy HTTPS (`https://qweser-trading-bot.duckdns.org`).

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

### Шаг 2. Запуск 24/7 бота и Dashboard на Linux VPS (терминал-only, без GUI)
```bash
git clone https://github.com/Dima-Erohin/ai-trading-bot.git
cd ai-trading-bot
cp .env.example .env
nano .env  # заполните TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, DASHBOARD_URL, MODAL_ENDPOINT_URL, KRONOS_API_KEY, MT5_*

docker compose -f docker-compose.linux-mt5.yml up -d --build
docker compose -f docker-compose.linux-mt5.yml logs -f autonomous-trader dashboard
```

### Вариант B: Двойной демо-контур (`1%` vs `2%` риска + группировка по фиду `GROUP_SCANS_BY_BROKER=1`)
Позволяет запускать на одном Linux VPS (рекомендуется 4–8 ГБ RAM) два независимых Demo-счёта MT5 с общим Telegram-ботом (`[DEMO 1%]` / `[DEMO 2%]`) и единым Mini App дашбордом. При `GROUP_SCANS_BY_BROKER=1` (по умолчанию) счета на одном сервере брокера делят 1 GPU-прогон Modal, а счета у разных брокеров (например, `Pepperstone-Demo` и `FxPro-MT5 Demo`) параллельно предзагружают собственные 1h/15m свечи (с изолированным failover строго внутри своей feed-группы) и последовательно проходят через уже прогретый GPU-контейнер Modal с независимой фиксацией `scan_runs` и `last_scan_slot`:
```bash
cp .env.example .env
nano .env  # заполните MT5_*_1PCT, MT5_*_2PCT, MODAL_ENDPOINT_URL, KRONOS_API_KEY, TELEGRAM_*, DASHBOARD_URL
docker compose -f docker-compose.linux-mt5-dual.yml up -d --build
docker compose -f docker-compose.linux-mt5-dual.yml logs -f autonomous-trader dashboard
```
Для обновления кода бота и дашборда **без рестарта MT5-контейнеров**:
```bash
docker compose -f docker-compose.linux-mt5-dual.yml up -d --build --no-deps autonomous-trader dashboard
```
В Telegram команды `/status`, `/positions`, `/stats`, `/history` показывают оба счёта рядом, а `/pause demo_2pct`, `/resume demo_2pct`, `/close_all demo_2pct` умеют управлять каждым счётом по отдельности (без аргумента — сразу обоими).

### Управление с телефона (Telegram + Multi-User RBAC)
- **Доступные пользователям (`viewer` и выше):**
  - `/start` — приветствие, кнопка открытия Telegram Mini App, активация инвайт-ссылок `inv_*` или подача заявки на доступ; синхронизация меню команд (`setMyCommands`)
  - `/status` — баланс, equity, дневной PnL, статус паузы/Kill-Switch (для `viewer` без `can_view_tech` техническая телеметрия скрыта)
  - `/positions` — открытые позиции и отложенные лимитки
  - `/stats` — статистика из SQLite (`WinRate`, `PF`, `Total R`, `Max DD`, `Net PnL`)
  - `/history` — последние закрытые сделки
  - `/help` — справка по доступным текущему пользователю командам
- **Операторские и технические (требуют роль `admin`/`super_admin` или соответствующий флаг):**
  - `/health` (`can_view_tech`) — аптайм, режим AI/брокера, статус MT5-мостов, время последнего тика и скана, последняя ошибка
  - `/pause` / `/resume` (`can_pause`) — пауза и снятие паузы; `/resume reset` — со сбросом дневного PnL и серии убытков (подробнее в [docs/RISK_SEMANTICS.md](docs/RISK_SEMANTICS.md))
  - `/close_all` (`can_close_all`) — экстренное закрытие всех позиций, отмена лимиток и постановка на паузу
- **Управление доступом (`reports/users.db`):**
  - `/invite` (`can_invite`) — создание одноразовой инвайт-ссылки (TTL 24ч) и отправка через Telegram `shareMessage`
  - `/users`, `/flag`, `/kick` (`admin` / `super_admin`) — список пользователей, выдача/отзыв флагов (`can_invite`, `can_pause`, `can_close_all`, `can_view_tech`), мгновенное удаление доступа (с закрытием WebSocket `4003`)
  - `/promote`, `/demote` (`super_admin`) — назначение и снятие роли `admin`
