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
