---
summary: Память проекта Qweser Multi-Asset 24/7 Autonomous Trading Bot (ML-ядро Kronos) — архитектура, стратегия, RBAC/Mini App, инфраструктура, инварианты и текущие задачи.
---

# AGENTS.md — Qweser Multi-Asset 24/7 Autonomous Trading Bot

Этот файл — единый контекст проекта для быстрого входа в разработку из любого нового чата.

> **Правило разделения бренда:** пользовательский продукт, UI/Mini App, Telegram-бот, домен (`qweser-trading-bot.duckdns.org`) и документация — **`Qweser`**. Базовые ML-модели (`Kronos-small`, `Kronos-base`, `Kronos/model/`), Modal.com (`kronos-trading-inference`, `kronos-finetuned-weights`, `kronos-api-secret`), имена живых Docker-контейнеров (`kronos-mt5-wine-*`, `kronos-dual-demo-trader`, `kronos-dashboard`) и существующие env-ключи (`KRONOS_API_KEY`, `KRONOS_WEIGHTS_DIR`) остаются **`Kronos`** и не переименовываются.

## 1. Что разрабатывается

Автономная круглосуточная торговая AI-система **Qweser** для рынков **Forex Majors, Forex Exotics, Metals и Indices** (`54–55` активных инструментов; `FOREX_CROSS` исключены) на базе дообученных foundation-моделей временных рядов **Kronos** (`Kronos-small` + `Kronos-base`) с исполнением в **MetaTrader 5**, управлением через **Telegram** (multi-user RBAC) и real-time **Telegram Mini App Dashboard**.

### Трёхконтурная архитектура
1. **Контур 1 — AI-Анализатор (GPU по требованию на Modal.com, fallback `L4 → A10 → T4 → L40S`, Zero-Idle):**
   - Запускается 3 раза в сутки по расписанию: **`00:00`, `06:00`, `08:00 UTC`** (`HH:00:15 UTC`).
   - **Этап 1 (`screener.py`, `Kronos-small`, 1h: 496 → 16 баров, 3 сэмпла):** отфильтровывает `FOREX_CROSS` и `LOW_VOL` (`vol_percentile < 33.3%`), ранжирует инструменты по масштабно-инвариантному скору и передаёт в тяжёлую модель **строго топ-6 (`MAX_SCREENER_RANK = 6`)**.
   - **Этапы 2–3 (`analyzer.py`, `Kronos-base`, 1h: 5 сэмплов + 15m OHLC-снайпер: 3 сэмпла):** проверяет направленный консенсус (`>= 70%`), `R² >= 0.65`, `MAE/ATR`, защиту от выноса стопа (`predicted_stop_hit`), intraday TP (`<= 70% ADR`, `R:R` `1:1.8–1:3.5`), выбор режима входа (`LONG`/`SHORT` с рынка или лимитный `WAIT_PULLBACK`) и пакет фильтров качества **`B-soft + ScreenerRank <= 6`**:
     - `MAX_SCREENER_RANK = 6`
     - `MAX_ADX_1H = 30.0` (строго `adx_1h < 30.0` — отсекаем перегретые тренды)
     - `MAX_SPREAD_TO_SL_RATIO = 0.15` (`spread_price / sl_dist <= 15%`)
     - `SL / ATR_1h ∈ [0.55, 1.30]` (`MIN_SL_ATR_1H = 0.55`, `MAX_SL_ATR_1H = 1.30`)
2. **Контур 2 — Исполнитель и Сопровождение (CPU 24/7, без PyTorch):**
   - Тик каждые `60` секунд (`scheduler.py` + `trade_manager.py`): сопровождает открытые позиции и лимитки **без AI**; адаптивная live-телеметрия MT5 (`4s` при открытых позициях / `20s` в простое → `.live_state.json`), `equity_snapshots` (`15m`), `.heartbeat`, ежедневная сводка (`21:00 UTC`) и Dead Man's Switch (`HEALTHCHECKS_PING_URL`).
   - **Механика сделок:** серверные `SL`/`TP`, TTL лимиток `4ч` (отмена при уходе `>50%` к TP), перевод в безубыток `BE` на **`+1.0R`**, `Time-Exit` через **`16ч`** торгового времени (`MAX_HOLD_HOURS = 16.0`), защита от встречного AI-разворота (`consensus >= 0.80`).
   - **Pre-trade гейт в `mt5_broker.py`:** перед `order_send` обязательно проверяет живой спред MT5 (`live_spread / SL <= 15%`), защиту от импульсного дрейфа цены входа (`MAX_ENTRY_DRIFT_SL_RATIO = 0.35`, `|exec - signal_entry| / |signal_entry - SL| <= 35%`), точный лот-сайзинг через `order_calc_profit` с учётом round-trip комиссии Raw-счёта по классу актива (`COMMISSION_PER_LOT_FX_USD=7.0`, `COMMISSION_PER_LOT_METAL_USD=7.0`, `COMMISSION_PER_LOT_INDEX_USD=0.0`) и защиту Demo-only (`ALLOW_LIVE_TRADING=0`).
   - **Риск-менеджмент (`risk_manager.py`, спецификация в `docs/RISK_SEMANTICS.md`):** риск `1%` (в Dual-Demo: `1%` на счёте 1 и `2%` на счёте 2), `MAX_OPEN_POSITIONS = 3`, `MAX_TOTAL_OPEN_RISK_PCT = 2.0%` (`4.0%` для 2%-счёта), анти-корреляция валют (`<= 1` на валюту), дневной Kill-Switch (`-2%` / `3` стопа подряд), новостной фильтр (`news_filter.py`, ForexFactory).
   - **Dual-Demo режим (`--dual-demo`) и группировка по фиду (`GROUP_SCANS_BY_BROKER=1`):** профили группируются по уникальному брокерскому фиду (`server|mode|tz` или явный `AccountProfile.feed_group`). Профили на `/pause` исключаются из `run_scan()` до Фазы A (0 вызовов OHLCV и Modal GPU для паузных групп/счетов без блокировки `last_scan_slot`). Счета на одном сервере брокера делят 1 GPU-прогон Modal, а разные брокеры (`Pepperstone-Demo` vs `FxPro-MT5 Demo`) параллельно предзагружают собственные 1h/15m свечи (с failover строго внутри своей группы), последовательно отправляют их на прогретый GPU-контейнер Modal и независимо фиксируют `scan_runs` и `last_scan_slot` в своих SQLite БД (`reports/mt5_demo_1pct.db`, `reports/mt5_demo_2pct.db`; для paper — `paper_1pct.db` / `paper_2pct.db`) с общим Telegram-ботом (`[DEMO 1%]` / `[DEMO 2%]`) и RBAC в `reports/users.db`. При `GROUP_SCANS_BY_BROKER=0` все профили возвращаются к 1 общему прогону (`shared`).
3. **Контур 3 — Read-Only Dashboard & Telegram Mini App (`dashboard/`, `Dockerfile.dashboard`):**
   - FastAPI + WebSocket (`/api/ws`) + React/Vite/Tailwind (`V2 Liquid Glass`) в изолированной Docker-сети `qweser-dashboard-net` (без сетевого доступа к `mt5-wine:18812` и без MT5-паролей в env) за Caddy HTTPS (`https://qweser-trading-bot.duckdns.org`).
   - Торговые БД читаются строго `?mode=ro` + `PRAGMA query_only = ON`; доступ защищён HMAC-SHA256 `initData` и RBAC (`reports/users.db`).

---

## 2. Текущее состояние проекта (на 28.12.2026)

- **Активный репозиторий:** `C:\Programming\ai_trading_bot_win` (ветка `main`, origin: `https://github.com/Dima-Erohin/ai-trading-bot.git`). Старую WSL-папку не трогать.
- **Веса моделей (обучены симметрично с нулевой утечкой):**
  - `weights/` — исходные предобученные веса Kronos (хранить нетронутыми для будущих переобучений).
  - `weights_finetuned/` — продакшен-веса (`Train <= 2026-08-13`, `embargo 24h`, `Val 2026-08-15..09-30`, **строгий OOS `>= 2026-10-01`**). Загружены в Modal Volume `kronos-finetuned-weights`.
- **Качество стратегии (`T01–T35` + `S1–S5` + `B-soft + ScreenerRank <= 6` + live MT5 spread/SL gate):**
  - Каузальный реплей на 890 OOS-сигналах под реалистичными издержками (`0.05R/0.02R/0.3p`): `129` сделок, **`PF 1.86`**, **`+50.37R`**, **`Sharpe 3.57`**, **`MaxDD 6.61R`**, оба окна в плюсе (`Val PF 1.59`, `OOS PF 2.03`), без топ-3 символов **`RestPF 1.42 (+20.6R)`**, `p = 0.006`.
- **Production-инфраструктура (развёрнута и работает 24/7):**
  - Modal.com (`workspace: dimaerohin757`, `MODAL_GPU=L4,A10,T4,L40S`, `scaledown_window=15`, секрет `kronos-api-secret`, `MODAL_ENDPOINT_URL` в `.env`).
  - Linux VPS (`docker-compose.linux-mt5-dual.yml`): `kronos-mt5-wine-1pct` (Pepperstone-Demo), `kronos-mt5-wine-2pct` (FxPro-MT5 Demo), `kronos-dual-demo-trader`, `kronos-dashboard` + Caddy HTTPS на `https://qweser-trading-bot.duckdns.org`.
  - Внедрены: отчётность/телеметрия (`4s/20s` live state, `equity_snapshots`, `.heartbeat`), Telegram Mini App V2 + WebSocket, multi-user RBAC (`users.db`, инвайты с `shareMessage`, заявки на доступ, изоляция `viewer`), транспортный hardening и технический аудит (Фаза 2).
- **Текущий фокус:** сбор `2–4` недель живой Dual-Demo телеметрии (`T32`: `planned_risk`, `actual_risk`, фактический spread/slippage) для оценки реального исполнения.

---

## 3. Карта ключевых файлов

| Модуль | Назначение |
| :--- | :--- |
| `config.py` | Все пороги стратегии (`B-soft + Rank <= 6`), риски, телеметрия (`4s/20s`), расписание, пути к весам |
| `screener.py`, `analyzer.py`, `ensemble.py`, `metrics.py` | AI-пайплайн (`Kronos-small` → `Kronos-base` 1h + 15m) |
| `market_regime.py`, `data_provider.py` | Классы активов, брокерские алиасы, сессии, true-UTC загрузка MT5/yfinance, спреды |
| `modal_inference.py` | Serverless FastAPI-эндпоинт для Modal.com (GPU fallback `L4,A10,T4,L40S`) |
| `scheduler.py`, `trade_manager.py`, `risk_manager.py` | 24/7 оркестратор, параллельная диспетчеризация, live-телеметрия, сопровождение сделок и риски |
| `mt5_broker.py`, `mt5_bridge.py`, `broker.py`, `storage.py` | Исполнение MT5 (Windows/RPyC Wine), живой spread/SL гейт, SQLite WAL |
| `user_store.py`, `telegram_bot.py`, `news_filter.py` | Multi-user RBAC (`reports/users.db`), Telegram-управление/инвайты, календарь новостей ForexFactory |
| `dashboard/` (`api.py`, `auth.py`, `data_reader.py`, `seed_mock_reports.py`, `web/`) | Read-Only FastAPI + WebSocket API и React/Vite V2 Telegram Mini App |
| `Dockerfile.trader`, `Dockerfile.dashboard`, `docker/mt5-wine/` (`servers.dat`, `healthcheck.py`) | Production Docker-образы и headless MT5 Wine стек |
| `gpu_backtest.py`, `finetune_kronos.py`, `export_mt5_history.py` | Каузальный GPU-бэктестер (паритет с Live), дообучение, экспорт из MT5 |
| `tests/` | Полный набор unit/integration тестов (`T01–T35`, `S1–S5`, `B-soft + Rank <= 6`, RBAC, WS, reporting) |
| `docs/RISK_SEMANTICS.md` | Спецификация расчёта рисков, `Balance`/`Equity`, Kill-Switch (проверяется тестом `test_t35`) |

---

## 4. Среда тестирования и команды (Linux / WSL приоритет)

- **Целевая среда для локальных тестов и разовых прогонов — Linux / WSL** (максимально близка к продакшен-хостингу; на Windows MT5 используется только для выгрузки свежей истории `export_mt5_history.py`).
- Все Linux-скрипты (`run_autonomous.sh`, `run_gpu_backtest.sh`, `run_gpu_finetune.sh`) и Docker-конфиги (`docker-compose.linux-mt5*.yml`, `Dockerfile.trader`, `Dockerfile.dashboard`, `docker/mt5-wine/`) поддерживаются в актуальном состоянии.
- **История прогонов в `reports/` сохраняется** (`oos_finetuned_v2_merged/`, `oos_20260814_1223/` и будущие отчёты) для отслеживания прогресса системы по этапам.

```bash
# Запуск тестов (Linux / WSL)
python3 -m pytest -q

# Сборка фронтенда Mini App
cd dashboard/web && npm run build

# Разовый локальный тест-скан (без торговли, Linux / WSL)
python3 bot.py --once --pairs 20 --top 5

# Деплой обновлённого AI-контура на Modal.com
python3 -m modal deploy modal_inference.py

# Zero-downtime обновление трейдера и дашборда на VPS (без рестарта MT5)
docker compose -f docker-compose.linux-mt5-dual.yml up -d --build --no-deps autonomous-trader dashboard
```

*(Если запуск временно выполняется из Windows PowerShell — использовать `.\.venv\Scripts\python.exe` или системный `python`.)*

---

## 5. Жёсткие правила и проверенные инварианты (НЕ ЛОМАТЬ)

1. **Безопасность, RBAC и сетевая изоляция:**
   - Никогда не выводить, не логировать и не коммитить секреты из `.env` (`TELEGRAM_BOT_TOKEN`, `KRONOS_API_KEY`, `MT5_PASSWORD*`).
   - По умолчанию всегда держать `ALLOW_LIVE_TRADING=0` (Demo-only guard) и `DASHBOARD_DEV_MODE=0`.
   - Контейнер `dashboard` работает в изолированной сети `qweser-dashboard-net` (без доступа к `kronos-dual-net` / RPyC `mt5-wine:18812`) и получает только минимальный allowlist переменных окружения (без `MT5_PASSWORD*` и `KRONOS_API_KEY`).
   - Торговые БД в `dashboard/data_reader.py` открываются строго `?mode=ro` + `PRAGMA query_only = ON` (каталог `./reports:/app/reports` смонтирован RW только ради `reports/users.db` и WAL `-shm` под UID 1000 `appuser`).
   - `TELEGRAM_CHAT_ID` — несменяемый `super_admin`; `can_view_tech=False` жёстко режется на сервере во всех REST и WS (`snapshot`/`live`/`db_update`) ответах; при отзыве доступа WS закрывается кодом `4003`.
2. **Паритет Live ↔ Backtest ↔ Modal:**
   - Любое изменение фильтров/сигналов в `config.py`, `screener.py`, `analyzer.py`, `market_regime.py`, `data_provider.py` должно сохранять паритет с `gpu_backtest.py` **и требует `modal deploy modal_inference.py`**.
3. **Эмпирически доказанные запреты (не ломать без нового OOS-доказательства):**
   - **Не отключать и не сдвигать `BE @ +1.0R`** (без BE портфель уходит в минус `-9.1R`, сдвиг/ступенчатый BE и partial 50% ухудшают итог).
   - **Не менять порядок отбора `screener_rank`** на сортировку по `confidence_score`, `RRR` или `EV` (все пересортировки провалились на каузальном реплее; `Kronos-small` ранг несёт основную альфу отбора).
   - **Не вырезать целиком `INDEX` или `HIGH_VOL`** (на каузальном реплее при замещении слотов оба фильтра ухудшили результат).
4. **Технические грабли:**
   - **`pandas 3.x` resolution:** `.astype("int64")` возвращает микросекунды (`us`), а не наносекунды (`ns`). Для epoch-секунд всегда использовать `int(t.timestamp())`.
   - **`mt5linux==0.1.9` только через `--no-deps`:** в `Dockerfile.trader`, `docker/mt5-wine/entrypoint.sh` и `requirements.txt` пакет `mt5linux==0.1.9` обязан ставиться отдельным шагом с `--no-deps` поверх закреплённых `rpyc==5.3.1` / `numpy` / `requests` (его устаревшие `requires_dist` ломают общий `pip install` с `ResolutionImpossible`).
   - **Окончания строк `LF` в `docker/mt5-wine/entrypoint.sh`:** скрипт начинается с `#!/usr/bin/env bash` и `set -euo pipefail` — при `CRLF` ломается в Linux/WSL (несмотря на build-time страховку `sed -i 's/\r$//'` в `docker/mt5-wine/Dockerfile`, в репозитории всегда сохранять `LF`).
   - **WineHQ Devel `11.10~bookworm-1` в `docker/mt5-wine/Dockerfile`:** не откатывать на Debian `wine 8.0` или `winehq-stable` (`11.0`), т.к. оба ловят антиотладчик MT5 (`A debugger has been found`).
   - В `modal_inference.py` не добавлять `from __future__ import annotations` (ломает FastAPI `Request` injection).
   - `dashboard/seed_mock_reports.py` используется тестами (`tests/test_dashboard_api.py`) — из репозитория не удалять (но не копировать в `Dockerfile.dashboard`).
   - Не плодить лишние `.md`-отчёты в корне репозитория; для одноразовых скриптов/экспериментов не мусорить в рабочей директории.
   - После любых изменений кода обязательно прогонять `pytest`.
