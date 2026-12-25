---
summary: Память проекта Kronos Multi-Asset 24/7 Autonomous Trading Bot — архитектура, стратегия, инфраструктура, инварианты и текущие задачи.
---

# AGENTS.md — Kronos Multi-Asset 24/7 Autonomous Trading Bot

Этот файл — единый контекст проекта для быстрого входа в разработку из любого нового чата.

## 1. Что разрабатывается

Автономная круглосуточная торговая AI-система для рынков **Forex Majors, Forex Exotics, Metals и Indices** (`54–55` активных инструментов; `FOREX_CROSS` исключены) на базе дообученных foundation-моделей временных рядов **Kronos** (`Kronos-small` + `Kronos-base`) с исполнением в **MetaTrader 5** и управлением через **Telegram**.

### Двухконтурная архитектура
1. **Контур 1 — AI-Анализатор (GPU по требованию на Modal.com, NVIDIA L4, Zero-Idle):**
   - Запускается 3 раза в сутки по расписанию: **`00:00`, `06:00`, `08:00 UTC`** (`HH:00:15 UTC`).
   - **Этап 1 (`screener.py`, `Kronos-small`, 1h: 496 → 16 баров, 3 сэмпла):** отфильтровывает `FOREX_CROSS` и `LOW_VOL` (`vol_percentile < 33.3%`), ранжирует инструменты по масштабно-инвариантному скору и передаёт в тяжёлую модель **строго топ-6 (`MAX_SCREENER_RANK = 6`)**.
   - **Этапы 2–3 (`analyzer.py`, `Kronos-base`, 1h: 5 сэмплов + 15m OHLC-снайпер: 3 сэмпла):** проверяет направленный консенсус (`>= 70%`), `R² >= 0.65`, `MAE/ATR`, защиту от выноса стопа (`predicted_stop_hit`), intraday TP (`<= 70% ADR`, `R:R` `1:1.8–1:3.5`), выбор режима входа (`LONG`/`SHORT` с рынка или лимитный `WAIT_PULLBACK`) и пакет фильтров качества **`B-soft + ScreenerRank <= 6`**:
     - `MAX_SCREENER_RANK = 6`
     - `MAX_ADX_1H = 30.0` (строго `adx_1h < 30.0` — отсекаем перегретые тренды)
     - `MAX_SPREAD_TO_SL_RATIO = 0.15` (`spread_price / sl_dist <= 15%`)
     - `SL / ATR_1h ∈ [0.55, 1.30]` (`MIN_SL_ATR_1H = 0.55`, `MAX_SL_ATR_1H = 1.30`)
2. **Контур 2 — Исполнитель и Сопровождение (CPU 24/7, без PyTorch):**
   - Тик каждые `60` секунд (`scheduler.py` + `trade_manager.py`): сопровождает открытые позиции и лимитки **без AI**.
   - **Механика сделок:** серверные `SL`/`TP`, TTL лимиток `4ч` (отмена при уходе `>50%` к TP), перевод в безубыток `BE` на **`+1.0R`**, `Time-Exit` через **`16ч`** торгового времени (`MAX_HOLD_HOURS = 16.0`), защита от встречного AI-разворота (`consensus >= 0.80`).
   - **Pre-trade гейт в `mt5_broker.py`:** перед `order_send` обязательно проверяет живой спред MT5 (`live_spread / SL <= 15%`), точный лот-сайзинг через `order_calc_profit` и защиту Demo-only (`ALLOW_LIVE_TRADING=0`).
   - **Риск-менеджмент (`risk_manager.py`, спецификация в `docs/RISK_SEMANTICS.md`):** риск `1%` (в Dual-Demo: `1%` на счёте 1 и `2%` на счёте 2), `MAX_OPEN_POSITIONS = 3`, `MAX_TOTAL_OPEN_RISK_PCT = 2.0%` (`4.0%` для 2%-счёта), анти-корреляция валют (`<= 1` на валюту), дневной Kill-Switch (`-2%` / `3` стопа подряд), новостной фильтр (`news_filter.py`, ForexFactory).
   - **Dual-Demo режим (`--dual-demo`):** один вызов Modal L4 раздаёт одинаковые сигналы на 2 изолированных MT5 Demo-счёта (`demo_1pct` / `demo_2pct`: `1%` vs `2%` риска), 2 отдельные SQLite БД (`reports/mt5_demo_1pct.db`, `reports/mt5_demo_2pct.db`; для paper — `paper_1pct.db` / `paper_2pct.db`) и общий Telegram-бот (`[DEMO 1%]` / `[DEMO 2%]`).

---

## 2. Текущее состояние проекта (на 25.12.2026)

- **Активный репозиторий:** `C:\Programming\ai_trading_bot_win` (ветка `main`, origin: `https://github.com/Dima-Erohin/ai-trading-bot.git`). Старую WSL-папку не трогать.
- **Веса моделей (обучены симметрично с нулевой утечкой):**
  - `weights/` — исходные предобученные веса Kronos (хранить нетронутыми для будущих переобучений).
  - `weights_finetuned/` — продакшен-веса (`Train <= 2026-08-13`, `embargo 24h`, `Val 2026-08-15..09-30`, **строгий OOS `>= 2026-10-01`**). Загружены в Modal Volume `kronos-finetuned-weights`.
- **Пройден глубокий торговый аудит (`T01–T35` + `S1–S5`, коммиты `ef6e7c5..b419f58`)** и внедрён пакет **`B-soft + ScreenerRank <= 6` + live MT5 spread/SL gate** (`5470f54`).
  - Честный каузальный OOS-бейзлайн до гейтов (`reports/oos_20260814_1223/`, `2026-08-14..12-23`): `219` сделок, `PF 1.22` (`+22.55R`), но под реалистичными комиссиями (`0.05R/0.02R`) проседал до `PF 1.08 (+8.89R)`.
  - Каузальный реплей внедрённого пакета `B-soft + Rank <= 6` на тех же 890 сигналах под реалистичными издержками (`0.05R/0.02R/0.3p`): `129` сделок, **`PF 1.86`**, **`+50.37R`**, **`Sharpe 3.57`**, **`MaxDD 6.61R`**, оба окна в плюсе (`Val PF 1.59`, `OOS PF 2.03`), без топ-3 символов **`RestPF 1.42 (+20.6R)`**, `p = 0.006`.
- **Инфраструктура:**
  - Modal.com (`workspace: dimaerohin757`, `gpu="L4"`, `scaledown_window=15`, секрет `kronos-api-secret`, `MODAL_ENDPOINT_URL` в `.env`).
  - Headless Linux Docker стек готов: `Dockerfile.trader`, `docker/mt5-wine/`, `docker-compose.linux-mt5.yml`, `docker-compose.linux-mt5-dual.yml`.
- **Актуальные ближайшие шаги:**
  1. **Передеплоить Modal (`modal deploy modal_inference.py`)** — обязательный шаг после коммитов `T01–T35` и `5470f54`, чтобы облачный L4-эндпоинт получил новый код (`config.py`, `screener.py`, `analyzer.py`, `market_regime.py`, `data_provider.py`, `modal_inference.py`).
  2. Запустить **Dual-Demo (`docker-compose.linux-mt5-dual.yml`)** на Linux VPS (`4–8 GB RAM`) и собирать `2–4` недели живой телеметрии (`T32`: `planned_risk`, `actual_risk`, фактический spread/slippage).

---

## 3. Карта ключевых файлов

| Модуль | Назначение |
| :--- | :--- |
| `config.py` | Все пороги стратегии (`B-soft + Rank <= 6`), риски, расписание, пути к весам |
| `screener.py`, `analyzer.py`, `ensemble.py`, `metrics.py` | AI-пайплайн (`Kronos-small` → `Kronos-base` 1h + 15m) |
| `market_regime.py`, `data_provider.py` | Классы активов, сессии, true-UTC загрузка MT5/yfinance, спреды |
| `modal_inference.py` | Serverless FastAPI-эндпоинт для NVIDIA L4 на Modal.com |
| `scheduler.py`, `trade_manager.py`, `risk_manager.py` | 24/7 оркестратор, сопровождение сделок, лимиты риска и корреляции |
| `mt5_broker.py`, `mt5_bridge.py`, `broker.py`, `storage.py` | Исполнение MT5 (Windows/RPyC Wine), живой spread/SL гейт, SQLite WAL |
| `telegram_bot.py`, `news_filter.py` | Telegram-управление 1 или 2 счетами, календарь новостей ForexFactory |
| `gpu_backtest.py`, `finetune_kronos.py`, `export_mt5_history.py` | Каузальный GPU-бэктестер (паритет с Live), дообучение, экспорт из MT5 |
| `tests/` | Полный набор unit/integration тестов (`T01–T35`, `S1–S5`, `B-soft + Rank <= 6`) |
| `docs/RISK_SEMANTICS.md` | Спецификация расчёта рисков, `Balance`/`Equity`, Kill-Switch (проверяется тестом `test_t35`) |

---

## 4. Среда тестирования и команды (Linux / WSL приоритет)

- **Целевая среда для локальных тестов и разовых прогонов — Linux / WSL** (максимально близка к продакшен-хостингу; на Windows MT5 используется только для выгрузки свежей истории `export_mt5_history.py`).
- Все Linux-скрипты (`run_autonomous.sh`, `run_gpu_backtest.sh`, `run_gpu_finetune.sh`) и Docker-конфиги (`docker-compose.linux-mt5*.yml`, `Dockerfile.trader`, `docker/mt5-wine/`) поддерживаются в актуальном состоянии.
- **История прогонов в `reports/` сохраняется** (`oos_finetuned_v2_merged/`, `oos_20260814_1223/` и будущие отчёты) для отслеживания прогресса системы по этапам.

```bash
# Запуск тестов (Linux / WSL)
python3 -m pytest -q

# Разовый локальный тест-скан (без торговли, Linux / WSL)
python3 bot.py --once --pairs 20 --top 5

# Деплой обновлённого AI-контура на Modal.com
python3 -m modal deploy modal_inference.py
```

*(Если запуск временно выполняется из Windows PowerShell — использовать `.\.venv\Scripts\python.exe`.)*

---

## 5. Жёсткие правила и проверенные инварианты (НЕ ЛОМАТЬ)

1. **Безопасность и секреты:**
   - Никогда не выводить, не логировать и не коммитить секреты из `.env` (`TELEGRAM_BOT_TOKEN`, `KRONOS_API_KEY`, `MT5_PASSWORD*`).
   - По умолчанию всегда держать `ALLOW_LIVE_TRADING=0` (Demo-only guard).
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
   - Не плодить лишние `.md`-отчёты в корне репозитория; для одноразовых скриптов/экспериментов не мусорить в рабочей директории.
   - После любых изменений кода обязательно прогонять `pytest`.
