# Семантика риск-менеджмента (`Balance`, `Equity`, дневной лимит, `Kill-Switch`, `/resume` и защита аккаунта)

Документ фиксирует фактическое поведение торгового контура Qweser (на базе ML-моделей Kronos) после внедрения защитных контуров `T01–T35`, `S1–S5` и пакета гейтов `B-soft + ScreenerRank <= 6` (включая живой pre-trade контроль спреда `live_spread / SL <= 15%` в `MT5Broker`).

---

## 1. База дневного лимита (`Balance` на `00:00 UTC`, `T16`)

- **Точка отсчёта дня:** при наступлении нового календарного дня UTC (`00:00 UTC`) `TradeManager._maybe_reset_daily_state()` запрашивает свежий снимок счёта напрямую у брокера (`broker.get_account_info()`).
- **База `daily_start_balance`:** фиксируется строго по свежему значению **`Balance`** на `00:00 UTC` (реализованный баланс счёта, а не плавающий `Equity`), после чего в SQLite сбрасываются `daily_pnl = 0.0` и `consecutive_losses = 0`.
- **Ручная пауза:** автоматическая смена дня UTC не снимает ручную паузу (`MANUAL:`).
- **Режим fail-closed при сбое IPC (`T16`):** если запрос `broker.get_account_info()` при смене дня завершился исключением или вернул невалидный/неположительный баланс (`None`, `NaN`, `<= 0`), система **не фиксирует** устаревший баланс из SQLite и блокирует все новые входы в `process_ai_signals()` (`SIGNAL_BLOCKED_DAILY_RESET`) до успешного получения свежего снимка.

---

## 2. Формула остатка дневного риск-бюджета (`T13`)

Расчёт выполняется в `RiskManager.evaluate_trade_approval()` без двойного учёта плавающего убытка открытых позиций:

```text
equity_floor            = daily_start_balance * (1 - daily_max_loss_pct / 100)
available_cushion       = max(0, current_equity - equity_floor)

remaining_open_downside = sum(
    max(0, pos.risk_amount + pos.unrealized_pnl)   # если unrealized_pnl доступен
    else pos.risk_amount                           # консервативный фолбэк
)

remaining_daily_budget  = available_cushion
                        - remaining_open_downside
                        - pending_orders_risk
                        - active_intents_reserved_risk
```

- Поскольку плавающий PnL открытых позиций уже отражён в `current_equity`, из `available_cushion` вычитается только **остаточный** путь до стопа (`max(0, risk_amount + unrealized_pnl)`), а не полный исходный `risk_amount` повторно.
- Позиции с убытком до `SL` не занижают бюджет дважды; прибыльные открытые позиции в плюсе увеличивают доступный запас до их SL-отката, не завышая `max_total_open_risk_pct` (проверяется отдельным лимитом `existing_risk + new_risk <= balance * max_total_open_risk_pct / 100`).
- Новая сделка одобряется только если `new_risk_usd <= remaining_daily_budget`.

---

## 3. `Kill-Switch`, невалидный `Equity` и отмена `PENDING`-лимиток (`T14`, `T15`)

### Условия срабатывания `RiskManager.check_kill_switch()`
1. Счёт уже на паузе (`is_paused == True`).
2. Достигнут лимит серии убытков: `consecutive_losses >= max_consecutive_losses`.
3. Критический `Equity`: `equity <= 0`.
4. Дневная просадка по `Equity` (или по `daily_pnl`, если `equity` отсутствует):
   `((equity - daily_start_balance) / daily_start_balance) * 100 <= -daily_max_loss_pct`.

### Поведение при `equity <= 0`, `None` или `NaN` (`T15`)
- В `evaluate_trade_approval(..., require_equity=True)` (используется `TradeManager.process_ai_signals()`) невалидное значение `equity` (`None`, `NaN`, `Inf`, `<= 0`) **жёстко отклоняет** новые сделки в режиме fail-closed без тихого фолбэка на `balance`.
- `check_kill_switch()` при `equity <= 0` немедленно активирует `Kill-Switch`.

### Автоматическая отмена `PENDING`-лимиток (`T14`)
- При срабатывании `Kill-Switch` в `TradeManager._maybe_trigger_kill_switch()`:
  1. Счёт немедленно переводится в `is_paused = True` с сохранением причины и события `KILL_SWITCH` в SQLite.
  2. Вызывается `_cancel_pending_orders_on_kill_switch()`, который отменяет все активные `PENDING`-ордера у брокера с причиной `KILL_SWITCH`.
  3. Сбои отмены и гонка с серверным исполнением (`FILLED`) изолированы по каждому ордеру и фиксируются событием `ORDER_ERROR`.

---

## 4. Семантика команд `/resume` и `/resume reset` (`T17`)

| Команда | Вызов в `TradeManager` | Что изменяет | Сброс дневных счётчиков? |
| :--- | :--- | :--- | :--- |
| `/resume` (или `/resume <profile>`) | `resume(reset_daily_counters=False)` | Снимает только `is_paused = False` и очищает `pause_reason`. | **Нет.** `daily_pnl`, `consecutive_losses` и `daily_start_balance` сохраняются. Если дневной лимит всё ещё пробит, защита продолжит блокировать новые входы до `00:00 UTC`. |
| `/resume reset` (также `--reset`, `reset_daily`, `/resume <profile> reset`) | `resume(reset_daily_counters=True)` | Снимает паузу **и** явно обнуляет `daily_pnl = 0.0`, `consecutive_losses = 0`, обновляя `daily_start_balance` на текущий `Balance`. | **Да** (только по явному запросу оператора). |

> **RBAC:** выполнение `/pause` и `/resume` в Telegram требует роли `admin`/`super_admin` или гранулярного флага `can_pause` в `reports/users.db`.

---

## 5. Защита аккаунта и запрет случайной Live-торговли (`T01–T04`)

- **Привязка счёта (`login + server + trade_mode`):**
  - При первом подключении `MT5Broker` сохраняет кортеж `{login, server, trade_mode}` в `bot_state` (`mt5_bound_account`) в SQLite.
  - При каждом повторном подключении и перед каждой торговой операцией `_assert_account_identity()` проверяет совпадение `login`, `server` и `trade_mode`. Любое расхождение или повреждение записи вызывает жёсткую остановку.
- **Двухключевой Live guard (`validate_live_trading_guard`):**
  - Подключение к реальному счёту (`ACCOUNT_TRADE_MODE_REAL`) разрешено **только** при одновременном наличии обоих ключей:
    1. CLI-флаг `--allow-live` (`allow_live=True`);
    2. переменная окружения `ALLOW_LIVE_TRADING=1`.
- **Безусловный запрет Live в `--dual-demo`:**
  - В режиме `--dual-demo` / `DUAL_DEMO_MODE=1` (а также при числе профилей `> 1` в `scheduler.py`) запуск с `allow_live=True` (`--allow-live`) **запрещён всегда**, даже если `ALLOW_LIVE_TRADING=1` установлен в окружении.
