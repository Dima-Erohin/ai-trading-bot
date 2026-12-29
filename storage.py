import json
import logging
import math
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

import config
from utils import sanitize_for_json

logger = logging.getLogger("TradeDatabase")

_UNSET: Any = object()

VALID_DIRECTIONS = frozenset({"LONG", "SHORT"})
VALID_ORDER_TYPES = frozenset({"MARKET", "LIMIT"})
VALID_ORDER_STATUSES = frozenset({"PENDING", "FILLED", "CANCELLED", "EXPIRED"})
VALID_POSITION_STATUSES = frozenset({"OPEN", "CLOSED", "CLOSED_PENDING_HISTORY"})
VALID_INTENT_STATUSES = frozenset({"PREPARED", "SUBMITTED", "CONFIRMED", "UNKNOWN", "RECONCILED", "FAILED"})
ACTIVE_INTENT_STATUSES = frozenset({"SUBMITTED", "UNKNOWN"})


def _to_utc_dt(value: Optional[Union[datetime, str]] = None) -> datetime:
    """Нормализует datetime / ISO-строку / None в tz-aware UTC datetime."""
    if value is None:
        return datetime.now(timezone.utc)
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, str):
        raw = value.strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    raise TypeError(f"Unsupported timestamp type: {type(value).__name__}")


def _format_utc(value: Optional[Union[datetime, str]] = None) -> str:
    """Форматирует UTC-время в единую ISO-8601 строку (с точностью до микросекунд)."""
    return _to_utc_dt(value).isoformat(timespec="microseconds")


def _format_utc_date(value: Optional[Union[datetime, str]] = None) -> str:
    """Возвращает календарную дату UTC в формате YYYY-MM-DD."""
    return _to_utc_dt(value).strftime("%Y-%m-%d")


def _serialize_json_field(data: Optional[Any], raw_json: Optional[str]) -> Optional[str]:
    """Сериализует объект или валидирует готовую JSON-строку."""
    if raw_json is not None:
        if isinstance(raw_json, str):
            return raw_json
        return json.dumps(sanitize_for_json(raw_json), ensure_ascii=False)
    if data is None:
        return None
    if isinstance(data, str):
        return data
    return json.dumps(sanitize_for_json(data), ensure_ascii=False, default=str)


def _deserialize_json_field(raw: Optional[str]) -> Optional[Any]:
    """Безопасно парсит JSON-строку при чтении из БД."""
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return None


def _normalize_direction(direction: str) -> str:
    norm = str(direction or "").strip().upper()
    if norm not in VALID_DIRECTIONS:
        raise ValueError(f"Invalid direction '{direction}'; expected one of {sorted(VALID_DIRECTIONS)}")
    return norm


def _normalize_order_type(order_type: str) -> str:
    norm = str(order_type or "").strip().upper()
    if norm not in VALID_ORDER_TYPES:
        raise ValueError(f"Invalid order_type '{order_type}'; expected one of {sorted(VALID_ORDER_TYPES)}")
    return norm


def _normalize_order_status(status: str) -> str:
    norm = str(status or "").strip().upper()
    if norm not in VALID_ORDER_STATUSES:
        raise ValueError(f"Invalid order status '{status}'; expected one of {sorted(VALID_ORDER_STATUSES)}")
    return norm


def _normalize_position_status(status: str) -> str:
    norm = str(status or "").strip().upper()
    if norm not in VALID_POSITION_STATUSES:
        raise ValueError(
            f"Invalid position status '{status}'; expected one of {sorted(VALID_POSITION_STATUSES)}"
        )
    return norm


def _normalize_intent_status(status: str) -> str:
    norm = str(status or "").strip().upper()
    if norm not in VALID_INTENT_STATUSES:
        raise ValueError(
            f"Invalid intent status '{status}'; expected one of {sorted(VALID_INTENT_STATUSES)}"
        )
    return norm


class TradeDatabase:
    """
    Потокобезопасное SQLite-хранилище (WAL + RLock) для состояния счета,
    ордеров, открытых/закрытых позиций и журнала событий торгового бота.
    """

    DEFAULT_INITIAL_BALANCE = float(getattr(config, "INITIAL_BALANCE", 10000.0))

    def __init__(
        self,
        db_path: Optional[Union[str, Path]] = None,
        initial_balance: float = DEFAULT_INITIAL_BALANCE,
        account_profile: Optional[str] = None,
    ) -> None:
        if db_path is None:
            resolved = config.get_default_db_path("paper")
        else:
            resolved = db_path

        self._raw_db_path = str(resolved)
        self._is_memory = self._raw_db_path == ":memory:" or self._raw_db_path.startswith("file::memory:")
        if not self._is_memory:
            Path(self._raw_db_path).parent.mkdir(parents=True, exist_ok=True)

        self._initial_balance = float(initial_balance)
        if self._initial_balance <= 0.0:
            raise ValueError("initial_balance must be positive")
        self.account_profile: Optional[str] = (
            str(account_profile).strip() if account_profile and str(account_profile).strip() else None
        )

        self._lock = threading.RLock()
        self._tx_depth = 0
        self._conn = sqlite3.connect(
            self._raw_db_path,
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_pragmas_and_schema()

    def _init_pragmas_and_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.execute("PRAGMA busy_timeout = 5000;")
            if not self._is_memory:
                self._conn.execute("PRAGMA journal_mode = WAL;")
                self._conn.execute("PRAGMA synchronous = FULL;")

            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS account_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    balance REAL NOT NULL,
                    initial_balance REAL NOT NULL,
                    daily_start_balance REAL NOT NULL,
                    daily_pnl REAL NOT NULL DEFAULT 0.0,
                    daily_date_utc TEXT NOT NULL,
                    consecutive_losses INTEGER NOT NULL DEFAULT 0,
                    is_paused INTEGER NOT NULL DEFAULT 0,
                    pause_reason TEXT,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    direction TEXT NOT NULL CHECK (direction IN ('LONG', 'SHORT')),
                    order_type TEXT NOT NULL CHECK (order_type IN ('MARKET', 'LIMIT')),
                    status TEXT NOT NULL CHECK (status IN ('PENDING', 'FILLED', 'CANCELLED', 'EXPIRED')),
                    entry_price REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    take_profit REAL NOT NULL,
                    lot_size REAL NOT NULL,
                    risk_amount REAL NOT NULL,
                    risk_pips REAL NOT NULL,
                    spread_pips REAL NOT NULL DEFAULT 0.0,
                    created_at_utc TEXT NOT NULL,
                    expires_at_utc TEXT,
                    filled_at_utc TEXT,
                    cancel_reason TEXT,
                    meta_json TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(status);
                CREATE INDEX IF NOT EXISTS idx_orders_ticker ON orders(ticker);

                CREATE TABLE IF NOT EXISTS positions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    order_id INTEGER REFERENCES orders(id),
                    ticker TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    direction TEXT NOT NULL CHECK (direction IN ('LONG', 'SHORT')),
                    status TEXT NOT NULL CHECK (status IN ('OPEN', 'CLOSED', 'CLOSED_PENDING_HISTORY')),
                    entry_price REAL NOT NULL,
                    initial_sl REAL NOT NULL,
                    current_sl REAL NOT NULL,
                    take_profit REAL NOT NULL,
                    lot_size REAL NOT NULL,
                    risk_amount REAL NOT NULL,
                    risk_pips REAL NOT NULL,
                    spread_pips REAL NOT NULL DEFAULT 0.0,
                    breakeven_moved INTEGER NOT NULL DEFAULT 0,
                    opened_at_utc TEXT NOT NULL,
                    closed_at_utc TEXT,
                    exit_price REAL,
                    exit_reason TEXT,
                    pnl_pips REAL,
                    pnl_r REAL,
                    pnl_usd REAL,
                    meta_json TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_positions_status ON positions(status);
                CREATE INDEX IF NOT EXISTS idx_positions_ticker ON positions(ticker);
                CREATE INDEX IF NOT EXISTS idx_positions_closed_at ON positions(closed_at_utc);

                CREATE TABLE IF NOT EXISTS events_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    ticker TEXT,
                    message TEXT NOT NULL,
                    payload_json TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events_log(timestamp_utc);
                CREATE INDEX IF NOT EXISTS idx_events_type ON events_log(event_type);

                CREATE TABLE IF NOT EXISTS bot_state (
                    key TEXT PRIMARY KEY,
                    value TEXT,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS order_intents (
                    intent_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    direction TEXT NOT NULL CHECK (direction IN ('LONG', 'SHORT')),
                    order_kind TEXT NOT NULL CHECK (order_kind IN ('MARKET', 'LIMIT')),
                    status TEXT NOT NULL CHECK (status IN ('PREPARED', 'SUBMITTED', 'CONFIRMED', 'UNKNOWN', 'RECONCILED', 'FAILED')),
                    reserved_risk REAL NOT NULL DEFAULT 0.0,
                    comment TEXT,
                    mt5_order_ticket INTEGER,
                    mt5_position_identifier INTEGER,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    meta TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_order_intents_status ON order_intents(status);
                CREATE INDEX IF NOT EXISTS idx_order_intents_symbol ON order_intents(symbol);

                CREATE TABLE IF NOT EXISTS signal_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    rank INTEGER,
                    action TEXT NOT NULL,
                    direction TEXT,
                    confidence_score REAL,
                    rrr REAL,
                    decision TEXT NOT NULL CHECK (decision IN ('ACCEPTED', 'REJECTED')),
                    rejection_reason TEXT,
                    details_json TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_signal_audit_timestamp ON signal_audit(timestamp_utc);
                CREATE INDEX IF NOT EXISTS idx_signal_audit_symbol ON signal_audit(symbol);
                CREATE INDEX IF NOT EXISTS idx_signal_audit_decision ON signal_audit(decision);

                CREATE TABLE IF NOT EXISTS equity_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    balance REAL NOT NULL,
                    equity REAL NOT NULL,
                    floating_pnl REAL NOT NULL DEFAULT 0.0,
                    margin_free REAL,
                    open_positions_count INTEGER NOT NULL DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_equity_snapshots_timestamp ON equity_snapshots(timestamp_utc);

                CREATE TABLE IF NOT EXISTS scan_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    source TEXT NOT NULL,
                    status TEXT NOT NULL,
                    duration_sec REAL,
                    symbols_loaded INTEGER NOT NULL DEFAULT 0,
                    candidates_total INTEGER NOT NULL DEFAULT 0,
                    candidates_passed INTEGER NOT NULL DEFAULT 0,
                    orders_opened INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT,
                    details_json TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_scan_runs_timestamp ON scan_runs(timestamp_utc);
                CREATE INDEX IF NOT EXISTS idx_scan_runs_status ON scan_runs(status);
                """
            )
            # Безопасная идемпотентная миграция старых БД для поддержки CLOSED_PENDING_HISTORY
            self._migrate_positions_status_check()
            # Безопасная идемпотентная миграция новых колонок отчётности в positions
            self._migrate_positions_columns()
            # Безопасная идемпотентная миграция колонки details_json в scan_runs
            self._migrate_scan_runs_columns()

            # Защита от дублирования позиции на один order_id (мягкая миграция для старых БД)
            try:
                self._conn.execute(
                    "CREATE UNIQUE INDEX IF NOT EXISTS idx_positions_order_id_unique "
                    "ON positions(order_id) WHERE order_id IS NOT NULL;"
                )
            except sqlite3.IntegrityError:
                logger.warning("В существующей БД обнаружены дублирующиеся positions.order_id; уникальный индекс пропущен.")
            self._conn.execute("PRAGMA user_version = 4;")

            with self.transaction():
                now_iso = _format_utc()
                today_utc = _format_utc_date()
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO account_state (
                        id, balance, initial_balance, daily_start_balance,
                        daily_pnl, daily_date_utc, consecutive_losses,
                        is_paused, pause_reason, updated_at_utc
                    ) VALUES (1, ?, ?, ?, 0.0, ?, 0, 0, NULL, ?)
                    """,
                    (
                        self._initial_balance,
                        self._initial_balance,
                        self._initial_balance,
                        today_utc,
                        now_iso,
                    ),
                )

    def _migrate_positions_status_check(self) -> None:
        """
        Атомарная идемпотентная миграция таблицы positions для существующих БД:
        расширяет CHECK (status IN ('OPEN', 'CLOSED')) до поддержки 'CLOSED_PENDING_HISTORY'
        с полным сохранением строк, колонок и индексов.
        """
        row = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'positions'"
        ).fetchone()
        if row is None:
            return
        ddl = str(row["sql"] or "")
        if "CLOSED_PENDING_HISTORY" in ddl:
            return

        self._conn.execute("PRAGMA foreign_keys = OFF;")
        try:
            with self.transaction():
                existing_cols = [
                    str(r["name"])
                    for r in self._conn.execute("PRAGMA table_info(positions)").fetchall()
                ]
                self._conn.execute(
                    """
                    CREATE TABLE positions_new (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        order_id INTEGER REFERENCES orders(id),
                        ticker TEXT NOT NULL,
                        symbol TEXT NOT NULL,
                        direction TEXT NOT NULL CHECK (direction IN ('LONG', 'SHORT')),
                        status TEXT NOT NULL CHECK (status IN ('OPEN', 'CLOSED', 'CLOSED_PENDING_HISTORY')),
                        entry_price REAL NOT NULL,
                        initial_sl REAL NOT NULL,
                        current_sl REAL NOT NULL,
                        take_profit REAL NOT NULL,
                        lot_size REAL NOT NULL,
                        risk_amount REAL NOT NULL,
                        risk_pips REAL NOT NULL,
                        spread_pips REAL NOT NULL DEFAULT 0.0,
                        breakeven_moved INTEGER NOT NULL DEFAULT 0,
                        opened_at_utc TEXT NOT NULL,
                        closed_at_utc TEXT,
                        exit_price REAL,
                        exit_reason TEXT,
                        pnl_pips REAL,
                        pnl_r REAL,
                        pnl_usd REAL,
                        meta_json TEXT
                    );
                    """
                )
                new_cols = [
                    str(r["name"])
                    for r in self._conn.execute("PRAGMA table_info(positions_new)").fetchall()
                ]
                common_cols = [c for c in new_cols if c in existing_cols]
                cols_sql = ", ".join(common_cols)
                self._conn.execute(
                    f"INSERT INTO positions_new ({cols_sql}) SELECT {cols_sql} FROM positions;"
                )
                self._conn.execute("DROP TABLE positions;")
                self._conn.execute("ALTER TABLE positions_new RENAME TO positions;")
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_positions_status ON positions(status);"
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_positions_ticker ON positions(ticker);"
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_positions_closed_at ON positions(closed_at_utc);"
                )
            logger.info(
                "[TradeDatabase] Мигрирована таблица positions: добавлен статус CLOSED_PENDING_HISTORY."
            )
        finally:
            self._conn.execute("PRAGMA foreign_keys = ON;")

    def _migrate_positions_columns(self) -> None:
        """
        Идемпотентная миграция новых колонок отчётности в positions для существующих БД:
        account_profile, broker_symbol, commission, swap, slippage_pips.
        """
        existing_cols = {
            str(r["name"])
            for r in self._conn.execute("PRAGMA table_info(positions)").fetchall()
        }
        migrations = (
            ("account_profile", "TEXT"),
            ("broker_symbol", "TEXT"),
            ("commission", "REAL NOT NULL DEFAULT 0.0"),
            ("swap", "REAL NOT NULL DEFAULT 0.0"),
            ("slippage_pips", "REAL NOT NULL DEFAULT 0.0"),
        )
        added: List[str] = []
        for col_name, col_ddl in migrations:
            if col_name not in existing_cols:
                self._conn.execute(f"ALTER TABLE positions ADD COLUMN {col_name} {col_ddl};")
                added.append(col_name)
        if added:
            logger.info(
                "[TradeDatabase] Мигрирована таблица positions: добавлены колонки %s.",
                ", ".join(added),
            )

    def _migrate_scan_runs_columns(self) -> None:
        """
        Идемпотентная миграция таблицы scan_runs для существующих БД:
        добавляет details_json TEXT, если колонка отсутствует.
        """
        existing_cols = {
            str(r["name"])
            for r in self._conn.execute("PRAGMA table_info(scan_runs)").fetchall()
        }
        if "details_json" not in existing_cols:
            self._conn.execute("ALTER TABLE scan_runs ADD COLUMN details_json TEXT;")
            logger.info(
                "[TradeDatabase] Мигрирована таблица scan_runs: добавлена колонка details_json."
            )

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """
        Атомарный контекст транзакции с поддержкой вложенных вызовов (SAVEPOINT)
        и блокировкой RLock.
        """
        with self._lock:
            if self._tx_depth == 0:
                self._conn.execute("BEGIN IMMEDIATE")
                self._tx_depth += 1
                try:
                    yield self._conn
                    self._conn.execute("COMMIT")
                except BaseException:
                    try:
                        self._conn.execute("ROLLBACK")
                    except sqlite3.Error:
                        pass
                    raise
                finally:
                    self._tx_depth -= 1
            else:
                sp_name = f"sp_{self._tx_depth}"
                self._conn.execute(f"SAVEPOINT {sp_name}")
                self._tx_depth += 1
                try:
                    yield self._conn
                    self._conn.execute(f"RELEASE SAVEPOINT {sp_name}")
                except BaseException:
                    try:
                        self._conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
                        self._conn.execute(f"RELEASE SAVEPOINT {sp_name}")
                    except sqlite3.Error:
                        pass
                    raise
                finally:
                    self._tx_depth -= 1

    def close(self) -> None:
        """Закрывает соединение с SQLite."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None  # type: ignore[assignment]

    def __enter__(self) -> "TradeDatabase":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Row conversion helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _account_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["is_paused"] = bool(d.get("is_paused", 0))
        d["consecutive_losses"] = int(d.get("consecutive_losses", 0))
        return d

    @staticmethod
    def _order_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["meta"] = _deserialize_json_field(d.get("meta_json"))
        return d

    def _position_row_to_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["breakeven_moved"] = bool(d.get("breakeven_moved", 0))
        meta = _deserialize_json_field(d.get("meta_json"))
        d["meta"] = meta
        meta_dict = meta if isinstance(meta, dict) else {}
        if not d.get("account_profile"):
            d["account_profile"] = meta_dict.get("account_profile") or self.account_profile
        if not d.get("broker_symbol"):
            d["broker_symbol"] = meta_dict.get("broker_symbol") or d.get("ticker")
        d["commission"] = float(d.get("commission") or 0.0)
        d["swap"] = float(d.get("swap") or 0.0)
        raw_slip = d.get("slippage_pips")
        if raw_slip is None or (float(raw_slip) == 0.0 and meta_dict.get("slippage_pips") is not None):
            d["slippage_pips"] = float(meta_dict.get("slippage_pips") or 0.0)
        else:
            d["slippage_pips"] = float(raw_slip)
        d["close_reason"] = d.get("exit_reason")
        return d

    @staticmethod
    def _event_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["payload"] = _deserialize_json_field(d.get("payload_json"))
        return d

    @staticmethod
    def _intent_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["reserved_risk"] = float(d.get("reserved_risk") or 0.0)
        d["meta"] = _deserialize_json_field(d.get("meta"))
        return d

    # ------------------------------------------------------------------
    # Account State
    # ------------------------------------------------------------------

    def get_account_state(self) -> Dict[str, Any]:
        """Возвращает текущее состояние счета (singleton row id=1)."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM account_state WHERE id = 1").fetchone()
            if row is None:
                raise RuntimeError("account_state singleton row is missing")
            return self._account_row_to_dict(row)

    def update_account_state(
        self,
        balance: Any = _UNSET,
        initial_balance: Any = _UNSET,
        daily_start_balance: Any = _UNSET,
        daily_pnl: Any = _UNSET,
        daily_date_utc: Any = _UNSET,
        consecutive_losses: Any = _UNSET,
        is_paused: Any = _UNSET,
        pause_reason: Any = _UNSET,
        updated_at_utc: Any = _UNSET,
    ) -> Dict[str, Any]:
        """Обновляет заданные поля состояния счета и возвращает актуальную запись."""
        updates: List[str] = []
        params: List[Any] = []

        if balance is not _UNSET:
            updates.append("balance = ?")
            params.append(float(balance))
        if initial_balance is not _UNSET:
            updates.append("initial_balance = ?")
            params.append(float(initial_balance))
        if daily_start_balance is not _UNSET:
            updates.append("daily_start_balance = ?")
            params.append(float(daily_start_balance))
        if daily_pnl is not _UNSET:
            updates.append("daily_pnl = ?")
            params.append(float(daily_pnl))
        if daily_date_utc is not _UNSET:
            updates.append("daily_date_utc = ?")
            params.append(str(daily_date_utc))
        if consecutive_losses is not _UNSET:
            updates.append("consecutive_losses = ?")
            params.append(max(0, int(consecutive_losses)))
        if is_paused is not _UNSET:
            updates.append("is_paused = ?")
            params.append(1 if bool(is_paused) else 0)
        if pause_reason is not _UNSET:
            updates.append("pause_reason = ?")
            params.append(None if pause_reason is None else str(pause_reason))

        ts = _format_utc() if updated_at_utc is _UNSET else _format_utc(updated_at_utc)
        updates.append("updated_at_utc = ?")
        params.append(ts)

        sql = f"UPDATE account_state SET {', '.join(updates)} WHERE id = 1"
        with self.transaction():
            self._conn.execute(sql, params)
            return self.get_account_state()

    def reset_daily_counters_if_new_day(
        self,
        now_utc: Optional[Union[datetime, str]] = None,
        fresh_balance: Optional[float] = None,
    ) -> bool:
        """
        Сбрасывает дневной PnL, базовый баланс дня, серию убытков и авто-паузу
        при наступлении нового торгового дня UTC. Возвращает True, если сброс выполнен.
        Если передан fresh_balance, он используется как свежий Balance на 00:00 UTC
        (и одновременно обновляет balance и daily_start_balance).
        """
        target_date = _format_utc_date(now_utc)
        now_iso = _format_utc(now_utc)

        with self.transaction():
            state = self.get_account_state()
            if target_date <= state["daily_date_utc"]:
                return False

            if fresh_balance is not None:
                if isinstance(fresh_balance, bool):
                    raise ValueError(f"Invalid fresh_balance: {fresh_balance!r}")
                base_balance = float(fresh_balance)
                if not math.isfinite(base_balance) or base_balance <= 0.0:
                    raise ValueError(f"Invalid fresh_balance: {fresh_balance!r}")
            else:
                base_balance = float(state["balance"])

            pause_reason = state.get("pause_reason")
            is_manual_pause = bool(
                state.get("is_paused")
                and isinstance(pause_reason, str)
                and pause_reason.strip().upper().startswith("MANUAL")
            )

            next_paused = True if is_manual_pause else False
            next_reason = pause_reason if is_manual_pause else None

            update_kwargs: Dict[str, Any] = {
                "daily_start_balance": base_balance,
                "daily_pnl": 0.0,
                "daily_date_utc": target_date,
                "consecutive_losses": 0,
                "is_paused": next_paused,
                "pause_reason": next_reason,
                "updated_at_utc": now_iso,
            }
            if fresh_balance is not None:
                update_kwargs["balance"] = base_balance

            self.update_account_state(**update_kwargs)
            return True

    # ------------------------------------------------------------------
    # Persistent Key-Value Bot State (last_scan_slot, kill_switch_override, etc.)
    # ------------------------------------------------------------------

    def get_state(self, key: str, default: Optional[str] = None) -> Optional[str]:
        """Возвращает сохранённое значение по ключу из таблицы bot_state."""
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM bot_state WHERE key = ?",
                (str(key),),
            ).fetchone()
            if row is None or row["value"] is None:
                return default
            return str(row["value"])

    def set_state(
        self,
        key: str,
        value: Optional[str],
        now_utc: Optional[Union[datetime, str]] = None,
    ) -> None:
        """Атомарно сохраняет или удаляет значение в таблице bot_state."""
        now_iso = _format_utc(now_utc)
        with self.transaction():
            if value is None:
                self._conn.execute("DELETE FROM bot_state WHERE key = ?", (str(key),))
            else:
                self._conn.execute(
                    """
                    INSERT INTO bot_state (key, value, updated_at_utc)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value = excluded.value,
                        updated_at_utc = excluded.updated_at_utc
                    """,
                    (str(key), str(value), now_iso),
                )

    # ------------------------------------------------------------------
    # Orders CRUD
    # ------------------------------------------------------------------

    def create_order(
        self,
        ticker: str,
        symbol: str,
        direction: str,
        order_type: str,
        status: str,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        lot_size: float,
        risk_amount: float,
        risk_pips: float,
        spread_pips: float = 0.0,
        created_at_utc: Optional[Union[datetime, str]] = None,
        expires_at_utc: Optional[Union[datetime, str]] = None,
        filled_at_utc: Optional[Union[datetime, str]] = None,
        cancel_reason: Optional[str] = None,
        meta: Optional[Any] = None,
        meta_json: Optional[str] = None,
    ) -> int:
        """Создает торговый ордер и возвращает его ID."""
        norm_dir = _normalize_direction(direction)
        norm_type = _normalize_order_type(order_type)
        norm_status = _normalize_order_status(status)

        created_iso = _format_utc(created_at_utc)
        expires_iso = _format_utc(expires_at_utc) if expires_at_utc is not None else None
        filled_iso = _format_utc(filled_at_utc) if filled_at_utc is not None else None
        if norm_status == "FILLED" and filled_iso is None:
            filled_iso = created_iso

        meta_str = _serialize_json_field(meta, meta_json)

        with self.transaction():
            cur = self._conn.execute(
                """
                INSERT INTO orders (
                    ticker, symbol, direction, order_type, status,
                    entry_price, stop_loss, take_profit, lot_size,
                    risk_amount, risk_pips, spread_pips,
                    created_at_utc, expires_at_utc, filled_at_utc,
                    cancel_reason, meta_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(ticker),
                    str(symbol),
                    norm_dir,
                    norm_type,
                    norm_status,
                    float(entry_price),
                    float(stop_loss),
                    float(take_profit),
                    float(lot_size),
                    float(risk_amount),
                    float(risk_pips),
                    float(spread_pips),
                    created_iso,
                    expires_iso,
                    filled_iso,
                    cancel_reason,
                    meta_str,
                ),
            )
            return int(cur.lastrowid)

    def get_order(self, order_id: int) -> Optional[Dict[str, Any]]:
        """Возвращает ордер по ID или None."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM orders WHERE id = ?", (int(order_id),)).fetchone()
            return self._order_row_to_dict(row) if row is not None else None

    def get_pending_orders(self) -> List[Dict[str, Any]]:
        """Возвращает все активные ожидающие ордера (status = 'PENDING')."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM orders WHERE status = 'PENDING' ORDER BY id ASC"
            ).fetchall()
            return [self._order_row_to_dict(r) for r in rows]

    def update_order_status(
        self,
        order_id: int,
        status: str,
        filled_at_utc: Any = _UNSET,
        cancel_reason: Any = _UNSET,
        entry_price: Any = _UNSET,
    ) -> bool:
        """Обновляет статус ордера (и связанные поля исполнения/отмены)."""
        norm_status = _normalize_order_status(status)
        updates = ["status = ?"]
        params: List[Any] = [norm_status]

        if filled_at_utc is not _UNSET:
            updates.append("filled_at_utc = ?")
            params.append(_format_utc(filled_at_utc) if filled_at_utc is not None else None)
        elif norm_status == "FILLED":
            updates.append("filled_at_utc = COALESCE(filled_at_utc, ?)")
            params.append(_format_utc())

        if cancel_reason is not _UNSET:
            updates.append("cancel_reason = ?")
            params.append(None if cancel_reason is None else str(cancel_reason))

        if entry_price is not _UNSET:
            updates.append("entry_price = ?")
            params.append(float(entry_price))

        params.append(int(order_id))
        sql = f"UPDATE orders SET {', '.join(updates)} WHERE id = ?"
        with self.transaction():
            cur = self._conn.execute(sql, params)
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Positions CRUD
    # ------------------------------------------------------------------

    def create_position(
        self,
        order_id: Optional[int],
        ticker: str,
        symbol: str,
        direction: str,
        entry_price: float,
        initial_sl: float,
        take_profit: float,
        lot_size: float,
        risk_amount: float,
        risk_pips: float,
        spread_pips: float = 0.0,
        current_sl: Optional[float] = None,
        status: str = "OPEN",
        breakeven_moved: bool = False,
        opened_at_utc: Optional[Union[datetime, str]] = None,
        meta: Optional[Any] = None,
        meta_json: Optional[str] = None,
        account_profile: Optional[str] = None,
        broker_symbol: Optional[str] = None,
        commission: Optional[float] = None,
        swap: Optional[float] = None,
        slippage_pips: Optional[float] = None,
    ) -> int:
        """Создает торговую позицию и возвращает ее ID."""
        norm_dir = _normalize_direction(direction)
        norm_status = _normalize_position_status(status)
        opened_iso = _format_utc(opened_at_utc)
        sl_curr = float(initial_sl) if current_sl is None else float(current_sl)
        meta_str = _serialize_json_field(meta, meta_json)
        meta_parsed = _deserialize_json_field(meta_str)
        meta_dict = meta_parsed if isinstance(meta_parsed, dict) else {}

        eff_profile = (
            str(account_profile).strip()
            if account_profile and str(account_profile).strip()
            else (meta_dict.get("account_profile") or self.account_profile)
        )
        eff_broker_sym = (
            str(broker_symbol).strip()
            if broker_symbol and str(broker_symbol).strip()
            else str(meta_dict.get("broker_symbol") or ticker)
        )
        eff_commission = float(commission if commission is not None else (meta_dict.get("commission") or 0.0))
        eff_swap = float(swap if swap is not None else (meta_dict.get("swap") or 0.0))
        eff_slippage = float(slippage_pips if slippage_pips is not None else (meta_dict.get("slippage_pips") or 0.0))

        with self.transaction():
            cur = self._conn.execute(
                """
                INSERT INTO positions (
                    order_id, ticker, symbol, direction, status,
                    entry_price, initial_sl, current_sl, take_profit,
                    lot_size, risk_amount, risk_pips, spread_pips,
                    breakeven_moved, opened_at_utc, meta_json,
                    account_profile, broker_symbol, commission, swap, slippage_pips
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    None if order_id is None else int(order_id),
                    str(ticker),
                    str(symbol),
                    norm_dir,
                    norm_status,
                    float(entry_price),
                    float(initial_sl),
                    sl_curr,
                    float(take_profit),
                    float(lot_size),
                    float(risk_amount),
                    float(risk_pips),
                    float(spread_pips),
                    1 if bool(breakeven_moved) else 0,
                    opened_iso,
                    meta_str,
                    eff_profile,
                    eff_broker_sym,
                    eff_commission,
                    eff_swap,
                    eff_slippage,
                ),
            )
            return int(cur.lastrowid)

    def get_position(self, pos_id: int) -> Optional[Dict[str, Any]]:
        """Возвращает позицию по ID или None."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM positions WHERE id = ?", (int(pos_id),)).fetchone()
            return self._position_row_to_dict(row) if row is not None else None

    def get_open_positions(self) -> List[Dict[str, Any]]:
        """Возвращает все открытые позиции (status = 'OPEN')."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM positions WHERE status = 'OPEN' ORDER BY id ASC"
            ).fetchall()
            return [self._position_row_to_dict(r) for r in rows]

    def get_pending_history_positions(self) -> List[Dict[str, Any]]:
        """Возвращает позиции, ожидающие появления закрывающей сделки в истории (status = 'CLOSED_PENDING_HISTORY')."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM positions WHERE status = 'CLOSED_PENDING_HISTORY' ORDER BY id ASC"
            ).fetchall()
            return [self._position_row_to_dict(r) for r in rows]

    def mark_position_pending_history(
        self,
        pos_id: int,
        meta: Optional[Any] = None,
        meta_json: Optional[str] = None,
    ) -> bool:
        """Переводит открытую позицию в CLOSED_PENDING_HISTORY без записи фиктивного exit_price и PnL."""
        with self.transaction():
            if meta is not None or meta_json is not None:
                meta_str = _serialize_json_field(meta, meta_json)
                cur = self._conn.execute(
                    """
                    UPDATE positions
                    SET status = 'CLOSED_PENDING_HISTORY',
                        meta_json = ?
                    WHERE id = ? AND status = 'OPEN'
                    """,
                    (meta_str, int(pos_id)),
                )
            else:
                cur = self._conn.execute(
                    """
                    UPDATE positions
                    SET status = 'CLOSED_PENDING_HISTORY'
                    WHERE id = ? AND status = 'OPEN'
                    """,
                    (int(pos_id),),
                )
            return cur.rowcount > 0

    def get_closed_positions(
        self,
        limit: Optional[int] = 100,
        since_utc: Optional[Union[datetime, str]] = None,
        until_utc: Optional[Union[datetime, str]] = None,
    ) -> List[Dict[str, Any]]:
        """Возвращает закрытые позиции в обратном хронологическом порядке с опциональным фильтром по времени."""
        clauses = ["status = 'CLOSED'"]
        params: List[Any] = []
        if since_utc is not None:
            clauses.append("closed_at_utc >= ?")
            params.append(_format_utc(since_utc))
        if until_utc is not None:
            clauses.append("closed_at_utc <= ?")
            params.append(_format_utc(until_utc))
        where_sql = " AND ".join(clauses)

        with self._lock:
            if limit is None:
                rows = self._conn.execute(
                    f"SELECT * FROM positions WHERE {where_sql} ORDER BY closed_at_utc DESC, id DESC",
                    params,
                ).fetchall()
            elif int(limit) <= 0:
                return []
            else:
                params.append(int(limit))
                rows = self._conn.execute(
                    f"SELECT * FROM positions WHERE {where_sql} ORDER BY closed_at_utc DESC, id DESC LIMIT ?",
                    params,
                ).fetchall()
            return [self._position_row_to_dict(r) for r in rows]

    def update_position_sl(
        self,
        pos_id: int,
        new_sl: float,
        breakeven_moved: bool = True,
    ) -> bool:
        """Модифицирует текущий Stop-Loss открытой позиции."""
        with self.transaction():
            cur = self._conn.execute(
                """
                UPDATE positions
                SET current_sl = ?, breakeven_moved = ?
                WHERE id = ? AND status = 'OPEN'
                """,
                (float(new_sl), 1 if bool(breakeven_moved) else 0, int(pos_id)),
            )
            return cur.rowcount > 0

    def update_position_meta(
        self,
        pos_id: int,
        meta: Optional[Any] = None,
        meta_json: Optional[str] = None,
    ) -> bool:
        """Обновляет meta_json открытой позиции (например, новый mt5_ticket или mt5_position_identifier)."""
        meta_str = _serialize_json_field(meta, meta_json)
        with self.transaction():
            cur = self._conn.execute(
                """
                UPDATE positions
                SET meta_json = ?
                WHERE id = ? AND status IN ('OPEN', 'CLOSED_PENDING_HISTORY')
                """,
                (meta_str, int(pos_id)),
            )
            return cur.rowcount > 0

    def sync_position_from_broker(
        self,
        pos_id: int,
        lot_size: Optional[float] = None,
        current_sl: Optional[float] = None,
        take_profit: Optional[float] = None,
        risk_amount: Optional[float] = None,
        risk_pips: Optional[float] = None,
        meta: Optional[Any] = None,
        meta_json: Optional[str] = None,
    ) -> bool:
        """Атомарно синхронизирует актуальные серверные поля (volume/sl/tp/risk/meta) открытой позиции."""
        fields: List[str] = []
        values: List[Any] = []
        if lot_size is not None:
            fields.append("lot_size = ?")
            values.append(float(lot_size))
        if current_sl is not None:
            fields.append("current_sl = ?")
            values.append(float(current_sl))
        if take_profit is not None:
            fields.append("take_profit = ?")
            values.append(float(take_profit))
        if risk_amount is not None:
            fields.append("risk_amount = ?")
            values.append(float(risk_amount))
        if risk_pips is not None:
            fields.append("risk_pips = ?")
            values.append(float(risk_pips))
        if meta is not None or meta_json is not None:
            fields.append("meta_json = ?")
            values.append(_serialize_json_field(meta, meta_json))
        if not fields:
            return False
        values.append(int(pos_id))
        with self.transaction():
            cur = self._conn.execute(
                f"UPDATE positions SET {', '.join(fields)} WHERE id = ? AND status = 'OPEN'",
                values,
            )
            return cur.rowcount > 0

    def close_position(
        self,
        pos_id: int,
        exit_price: float,
        exit_reason: str,
        pnl_pips: float,
        pnl_r: float,
        pnl_usd: float,
        closed_at_utc: Optional[Union[datetime, str]] = None,
        commission: Optional[float] = None,
        swap: Optional[float] = None,
        slippage_pips: Optional[float] = None,
        broker_symbol: Optional[str] = None,
        account_profile: Optional[str] = None,
    ) -> bool:
        """Закрывает открытую позицию и фиксирует финансовый результат (включая commission/swap/slippage)."""
        closed_iso = _format_utc(closed_at_utc)
        fields = [
            "status = 'CLOSED'",
            "closed_at_utc = ?",
            "exit_price = ?",
            "exit_reason = ?",
            "pnl_pips = ?",
            "pnl_r = ?",
            "pnl_usd = ?",
        ]
        params: List[Any] = [
            closed_iso,
            float(exit_price),
            str(exit_reason),
            float(pnl_pips),
            float(pnl_r),
            float(pnl_usd),
        ]
        if commission is not None:
            fields.append("commission = ?")
            params.append(float(commission))
        if swap is not None:
            fields.append("swap = ?")
            params.append(float(swap))
        if slippage_pips is not None:
            fields.append("slippage_pips = ?")
            params.append(float(slippage_pips))
        if broker_symbol is not None:
            fields.append("broker_symbol = ?")
            params.append(str(broker_symbol))
        if account_profile is not None:
            fields.append("account_profile = ?")
            params.append(str(account_profile))
        params.append(int(pos_id))

        with self.transaction():
            cur = self._conn.execute(
                f"""
                UPDATE positions
                SET {', '.join(fields)}
                WHERE id = ? AND status IN ('OPEN', 'CLOSED_PENDING_HISTORY')
                """,
                params,
            )
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Events Log & Performance Stats
    # ------------------------------------------------------------------

    def log_event(
        self,
        event_type: str,
        message: str,
        ticker: Optional[str] = None,
        payload: Optional[Any] = None,
        payload_json: Optional[str] = None,
        timestamp_utc: Optional[Union[datetime, str]] = None,
    ) -> int:
        """Записывает событие в журнал events_log и возвращает его ID."""
        ts_iso = _format_utc(timestamp_utc)
        payload_str = _serialize_json_field(payload, payload_json)
        with self.transaction():
            cur = self._conn.execute(
                """
                INSERT INTO events_log (timestamp_utc, event_type, ticker, message, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    ts_iso,
                    str(event_type),
                    None if ticker is None else str(ticker),
                    str(message),
                    payload_str,
                ),
            )
            return int(cur.lastrowid)

    def get_events(
        self,
        limit: int = 100,
        event_type: Optional[str] = None,
        ticker: Optional[str] = None,
        since_utc: Optional[Union[datetime, str]] = None,
        until_utc: Optional[Union[datetime, str]] = None,
    ) -> List[Dict[str, Any]]:
        """Возвращает последние записи журнала событий с опциональной фильтрацией."""
        clauses: List[str] = []
        params: List[Any] = []
        if event_type is not None:
            clauses.append("event_type = ?")
            params.append(str(event_type))
        if ticker is not None:
            clauses.append("ticker = ?")
            params.append(str(ticker))
        if since_utc is not None:
            clauses.append("timestamp_utc >= ?")
            params.append(_format_utc(since_utc))
        if until_utc is not None:
            clauses.append("timestamp_utc <= ?")
            params.append(_format_utc(until_utc))

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM events_log {where_sql} ORDER BY id DESC LIMIT ?"
        params.append(max(1, int(limit)))

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [self._event_row_to_dict(r) for r in rows]

    def get_performance_stats(self) -> Dict[str, Any]:
        """
        Вычисляет агрегированную статистику по всем закрытым сделкам в хронологическом порядке:
        total_trades, wins, losses, win_rate_pct, profit_factor, total_r, total_pnl_usd,
        max_drawdown_r, max_drawdown_pct, max_drawdown_usd, avg_spread_pips, avg_slippage_pips,
        total_commission, total_swap.
        """
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT pnl_r, pnl_usd, spread_pips, slippage_pips, commission, swap, meta_json
                FROM positions
                WHERE status = 'CLOSED'
                ORDER BY closed_at_utc ASC, id ASC
                """
            ).fetchall()
            eq_rows = self._conn.execute(
                """
                SELECT equity
                FROM equity_snapshots
                ORDER BY timestamp_utc ASC, id ASC
                """
            ).fetchall()
            acc_row = self._conn.execute(
                "SELECT initial_balance FROM account_state WHERE id = 1"
            ).fetchone()

        initial_bal = float(acc_row["initial_balance"]) if acc_row is not None else self._initial_balance

        # Max DD in % and USD from equity_snapshots (if >= 2 points)
        max_dd_pct = 0.0
        max_dd_usd = 0.0
        if len(eq_rows) >= 2:
            peak_eq = float(eq_rows[0]["equity"] or 0.0)
            for er in eq_rows:
                eq_val = float(er["equity"] or 0.0)
                if eq_val > peak_eq:
                    peak_eq = eq_val
                if peak_eq > 0.0:
                    dd_usd = peak_eq - eq_val
                    dd_pct = (dd_usd / peak_eq) * 100.0
                    if dd_usd > max_dd_usd:
                        max_dd_usd = dd_usd
                    if dd_pct > max_dd_pct:
                        max_dd_pct = dd_pct

        total_trades = len(rows)
        if total_trades == 0:
            return {
                "total_trades": 0,
                "wins": 0,
                "losses": 0,
                "breakevens": 0,
                "win_rate_pct": 0.0,
                "profit_factor": 0.0,
                "total_r": 0.0,
                "total_pnl_usd": 0.0,
                "max_drawdown_r": 0.0,
                "max_drawdown_pct": round(max_dd_pct, 2),
                "max_drawdown_usd": round(max_dd_usd, 2),
                "avg_spread_pips": 0.0,
                "avg_slippage_pips": 0.0,
                "total_commission": 0.0,
                "total_swap": 0.0,
            }

        r_vals = [float(r["pnl_r"] or 0.0) for r in rows]
        usd_vals = [float(r["pnl_usd"] or 0.0) for r in rows]
        spread_vals = [float(r["spread_pips"] or 0.0) for r in rows]
        slip_vals: List[float] = []
        for r in rows:
            raw_slip = r["slippage_pips"]
            if raw_slip is not None and float(raw_slip) != 0.0:
                slip_vals.append(float(raw_slip))
            else:
                meta = _deserialize_json_field(r["meta_json"])
                if isinstance(meta, dict) and meta.get("slippage_pips") is not None:
                    slip_vals.append(float(meta["slippage_pips"]))
                else:
                    slip_vals.append(0.0)
        comm_vals = [float(r["commission"] or 0.0) for r in rows]
        swap_vals = [float(r["swap"] or 0.0) for r in rows]

        wins = sum(1 for r in r_vals if r > 0.0)
        losses = sum(1 for r in r_vals if r < 0.0)
        breakevens = total_trades - wins - losses
        win_rate_pct = round((wins / total_trades) * 100.0, 2)

        gross_profit_r = sum(r for r in r_vals if r > 0.0)
        gross_loss_r = abs(sum(r for r in r_vals if r < 0.0))

        if gross_loss_r > 1e-12:
            profit_factor = round(gross_profit_r / gross_loss_r, 4)
        elif gross_profit_r > 0.0:
            profit_factor = float("inf")
        else:
            gross_profit_usd = sum(u for u in usd_vals if u > 0.0)
            gross_loss_usd = abs(sum(u for u in usd_vals if u < 0.0))
            if gross_loss_usd > 1e-12:
                profit_factor = round(gross_profit_usd / gross_loss_usd, 4)
            elif gross_profit_usd > 0.0:
                profit_factor = float("inf")
            else:
                profit_factor = 0.0

        total_r = round(sum(r_vals), 4)
        total_pnl_usd = round(sum(usd_vals), 2)

        equity_r = 0.0
        peak_r = 0.0
        max_dd_r = 0.0
        for r in r_vals:
            equity_r += r
            if equity_r > peak_r:
                peak_r = equity_r
            dd = peak_r - equity_r
            if dd > max_dd_r:
                max_dd_r = dd

        if len(eq_rows) < 2:
            curve_eq = initial_bal
            curve_peak = initial_bal
            for u in usd_vals:
                curve_eq += u
                if curve_eq > curve_peak:
                    curve_peak = curve_eq
                if curve_peak > 0.0:
                    dd_u = curve_peak - curve_eq
                    dd_p = (dd_u / curve_peak) * 100.0
                    if dd_u > max_dd_usd:
                        max_dd_usd = dd_u
                    if dd_p > max_dd_pct:
                        max_dd_pct = dd_p

        return {
            "total_trades": total_trades,
            "wins": wins,
            "losses": losses,
            "breakevens": breakevens,
            "win_rate_pct": win_rate_pct,
            "profit_factor": profit_factor,
            "total_r": total_r,
            "total_pnl_usd": total_pnl_usd,
            "max_drawdown_r": round(max_dd_r, 4),
            "max_drawdown_pct": round(max_dd_pct, 2),
            "max_drawdown_usd": round(max_dd_usd, 2),
            "avg_spread_pips": round(sum(spread_vals) / total_trades, 2),
            "avg_slippage_pips": round(sum(slip_vals) / total_trades, 2),
            "total_commission": round(sum(comm_vals), 2),
            "total_swap": round(sum(swap_vals), 2),
        }

    # ------------------------------------------------------------------
    # Equity Snapshots (Stage 1: equity curve & drawdown reporting)
    # ------------------------------------------------------------------

    def record_equity_snapshot(
        self,
        balance: float,
        equity: float,
        floating_pnl: Optional[float] = None,
        margin_free: Optional[float] = None,
        open_positions_count: int = 0,
        timestamp_utc: Optional[Union[datetime, str]] = None,
    ) -> int:
        """Сохраняет точку кривой эквити в таблицу equity_snapshots и возвращает её ID."""
        bal = float(balance)
        eq = float(equity)
        fpnl = round(eq - bal, 2) if floating_pnl is None else round(float(floating_pnl), 2)
        mfree = None if margin_free is None else round(float(margin_free), 2)
        ts_iso = _format_utc(timestamp_utc)
        with self.transaction():
            cur = self._conn.execute(
                """
                INSERT INTO equity_snapshots (
                    timestamp_utc, balance, equity, floating_pnl, margin_free, open_positions_count
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (ts_iso, bal, eq, fpnl, mfree, max(0, int(open_positions_count))),
            )
            return int(cur.lastrowid)

    def get_equity_snapshots(
        self,
        limit: Optional[int] = None,
        since_utc: Optional[Union[datetime, str]] = None,
        until_utc: Optional[Union[datetime, str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Возвращает снимки эквити в хронологическом порядке (старые -> новые).
        При задании limit возвращает последние `limit` снимков (также в хронологическом порядке).
        """
        clauses: List[str] = []
        params: List[Any] = []
        if since_utc is not None:
            clauses.append("timestamp_utc >= ?")
            params.append(_format_utc(since_utc))
        if until_utc is not None:
            clauses.append("timestamp_utc <= ?")
            params.append(_format_utc(until_utc))
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self._lock:
            if limit is None:
                rows = self._conn.execute(
                    f"SELECT * FROM equity_snapshots {where_sql} ORDER BY timestamp_utc ASC, id ASC",
                    params,
                ).fetchall()
                return [dict(r) for r in rows]
            if int(limit) <= 0:
                return []
            params.append(int(limit))
            rows = self._conn.execute(
                f"SELECT * FROM equity_snapshots {where_sql} ORDER BY timestamp_utc DESC, id DESC LIMIT ?",
                params,
            ).fetchall()
            return [dict(r) for r in reversed(rows)]

    def get_latest_equity_snapshot(self) -> Optional[Dict[str, Any]]:
        """Возвращает последний снимок из equity_snapshots или None."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM equity_snapshots ORDER BY timestamp_utc DESC, id DESC LIMIT 1"
            ).fetchone()
            return dict(row) if row is not None else None

    # ------------------------------------------------------------------
    # Scan Runs (Stage 1: история плановых и ручных AI-сканов)
    # ------------------------------------------------------------------

    @staticmethod
    def _scan_run_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["details"] = _deserialize_json_field(d.get("details_json"))
        return d

    def record_scan_run(
        self,
        source: str,
        status: str,
        duration_sec: Optional[float] = None,
        symbols_loaded: int = 0,
        candidates_total: int = 0,
        candidates_passed: int = 0,
        orders_opened: int = 0,
        error_message: Optional[str] = None,
        details: Optional[Any] = None,
        details_json: Optional[str] = None,
        timestamp_utc: Optional[Union[datetime, str]] = None,
    ) -> int:
        """Записывает результат планового/ручного AI-скана в scan_runs и возвращает ID."""
        norm_source = str(source or "local").strip().lower()
        norm_status = str(status or "error").strip().lower()
        if norm_status not in ("ok", "error", "skipped"):
            raise ValueError(f"Unsupported scan_runs status: {status}")
        dur = None if duration_sec is None else round(float(duration_sec), 3)
        ts_iso = _format_utc(timestamp_utc)
        details_str = _serialize_json_field(details, details_json)
        with self.transaction():
            cur = self._conn.execute(
                """
                INSERT INTO scan_runs (
                    timestamp_utc, source, status, duration_sec,
                    symbols_loaded, candidates_total, candidates_passed,
                    orders_opened, error_message, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts_iso,
                    norm_source,
                    norm_status,
                    dur,
                    max(0, int(symbols_loaded or 0)),
                    max(0, int(candidates_total or 0)),
                    max(0, int(candidates_passed or 0)),
                    max(0, int(orders_opened or 0)),
                    None if error_message is None else str(error_message)[:1000],
                    details_str,
                ),
            )
            return int(cur.lastrowid)

    def get_scan_runs(
        self,
        limit: int = 50,
        status: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Возвращает последние записи scan_runs (от новых к старым)."""
        clauses: List[str] = []
        params: List[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(str(status).strip().lower())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM scan_runs {where_sql} ORDER BY timestamp_utc DESC, id DESC LIMIT ?"
        params.append(max(1, int(limit)))
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [self._scan_run_row_to_dict(r) for r in rows]

    def get_latest_scan_run(self) -> Optional[Dict[str, Any]]:
        """Возвращает последнюю запись scan_runs или None."""
        rows = self.get_scan_runs(limit=1)
        return rows[0] if rows else None

    # ------------------------------------------------------------------
    # Order Intents (P0-3: idempotency & ambiguous send protection)
    # ------------------------------------------------------------------

    def create_order_intent(
        self,
        intent_id: str,
        symbol: str,
        direction: str,
        order_kind: str,
        status: str = "PREPARED",
        reserved_risk: float = 0.0,
        comment: Optional[str] = None,
        mt5_order_ticket: Optional[int] = None,
        mt5_position_identifier: Optional[int] = None,
        created_at: Optional[Union[datetime, str]] = None,
        meta: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Создаёт запись order_intent перед отправкой ордера в MT5."""
        norm_id = str(intent_id or "").strip()
        if not norm_id:
            raise ValueError("intent_id must be non-empty")
        norm_dir = _normalize_direction(direction)
        norm_kind = _normalize_order_type(order_kind)
        norm_status = _normalize_intent_status(status)
        ts_iso = _format_utc(created_at)
        meta_str = _serialize_json_field(meta, None)

        with self.transaction():
            self._conn.execute(
                """
                INSERT INTO order_intents (
                    intent_id, symbol, direction, order_kind, status,
                    reserved_risk, comment, mt5_order_ticket, mt5_position_identifier,
                    created_at, updated_at, meta
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    norm_id,
                    str(symbol),
                    norm_dir,
                    norm_kind,
                    norm_status,
                    float(reserved_risk),
                    None if comment is None else str(comment)[:31],
                    None if mt5_order_ticket is None else int(mt5_order_ticket),
                    None if mt5_position_identifier is None else int(mt5_position_identifier),
                    ts_iso,
                    ts_iso,
                    meta_str,
                ),
            )
            row = self._conn.execute(
                "SELECT * FROM order_intents WHERE intent_id = ?",
                (norm_id,),
            ).fetchone()
            return self._intent_row_to_dict(row)

    def update_order_intent(
        self,
        intent_id: str,
        status: Any = _UNSET,
        reserved_risk: Any = _UNSET,
        comment: Any = _UNSET,
        mt5_order_ticket: Any = _UNSET,
        mt5_position_identifier: Any = _UNSET,
        updated_at: Optional[Union[datetime, str]] = None,
        meta: Any = _UNSET,
    ) -> bool:
        """Обновляет статус и поля существующего order_intent."""
        fields: List[str] = []
        values: List[Any] = []

        if status is not _UNSET:
            fields.append("status = ?")
            values.append(_normalize_intent_status(status))
        if reserved_risk is not _UNSET:
            fields.append("reserved_risk = ?")
            values.append(float(reserved_risk))
        if comment is not _UNSET:
            fields.append("comment = ?")
            values.append(None if comment is None else str(comment)[:31])
        if mt5_order_ticket is not _UNSET:
            fields.append("mt5_order_ticket = ?")
            values.append(None if mt5_order_ticket is None else int(mt5_order_ticket))
        if mt5_position_identifier is not _UNSET:
            fields.append("mt5_position_identifier = ?")
            values.append(None if mt5_position_identifier is None else int(mt5_position_identifier))
        if meta is not _UNSET:
            fields.append("meta = ?")
            values.append(_serialize_json_field(meta, None))

        if not fields:
            return False

        fields.append("updated_at = ?")
        values.append(_format_utc(updated_at))
        values.append(str(intent_id))

        with self.transaction():
            cur = self._conn.execute(
                f"UPDATE order_intents SET {', '.join(fields)} WHERE intent_id = ?",
                values,
            )
            return cur.rowcount > 0

    def get_order_intent(self, intent_id: str) -> Optional[Dict[str, Any]]:
        """Возвращает order_intent по intent_id или None."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM order_intents WHERE intent_id = ?",
                (str(intent_id),),
            ).fetchone()
            return self._intent_row_to_dict(row) if row is not None else None

    def get_order_intents(
        self,
        statuses: Optional[List[str]] = None,
        symbol: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Возвращает записи order_intents с опциональной фильтрацией по статусам и символу."""
        clauses: List[str] = []
        params: List[Any] = []
        if statuses:
            norm_statuses = [_normalize_intent_status(s) for s in statuses]
            placeholders = ", ".join("?" for _ in norm_statuses)
            clauses.append(f"status IN ({placeholders})")
            params.extend(norm_statuses)
        if symbol is not None:
            clauses.append("symbol = ?")
            params.append(str(symbol))

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM order_intents {where_sql} ORDER BY created_at ASC, intent_id ASC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [self._intent_row_to_dict(r) for r in rows]

    def get_active_order_intents(self, symbol: Optional[str] = None) -> List[Dict[str, Any]]:
        """Возвращает незакрытые order_intents в статусах SUBMITTED или UNKNOWN."""
        return self.get_order_intents(statuses=["SUBMITTED", "UNKNOWN"], symbol=symbol)

    # ------------------------------------------------------------------
    # Signal Audit Log (T31: принятые и отклонённые кандидаты)
    # ------------------------------------------------------------------

    @staticmethod
    def _signal_audit_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["details"] = _deserialize_json_field(d.get("details_json"))
        return d

    def log_signal_audit(
        self,
        *,
        ticker: str,
        symbol: str,
        action: str,
        decision: str,
        rank: Optional[int] = None,
        direction: Optional[str] = None,
        confidence_score: Optional[float] = None,
        rrr: Optional[float] = None,
        rejection_reason: Optional[str] = None,
        details: Optional[Any] = None,
        timestamp_utc: Optional[Union[datetime, str]] = None,
    ) -> int:
        """Сохраняет запись аудита кандидата (ACCEPTED/REJECTED) с причиной отклонения."""
        norm_decision = str(decision or "").strip().upper()
        if norm_decision not in ("ACCEPTED", "REJECTED"):
            raise ValueError(f"Unsupported signal_audit decision: {decision}")
        ts_iso = _format_utc(timestamp_utc)
        details_str = _serialize_json_field(details, None)
        norm_rank = int(rank) if rank is not None else None
        norm_conf = float(confidence_score) if confidence_score is not None else None
        norm_rrr = float(rrr) if rrr is not None else None
        norm_reason = str(rejection_reason).strip() if rejection_reason else None
        with self.transaction():
            cur = self._conn.execute(
                """
                INSERT INTO signal_audit (
                    timestamp_utc, ticker, symbol, rank, action, direction,
                    confidence_score, rrr, decision, rejection_reason, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts_iso,
                    str(ticker),
                    str(symbol),
                    norm_rank,
                    str(action),
                    None if direction is None else str(direction),
                    norm_conf,
                    norm_rrr,
                    norm_decision,
                    norm_reason,
                    details_str,
                ),
            )
            return int(cur.lastrowid)

    def get_signal_audit(
        self,
        limit: int = 100,
        symbol: Optional[str] = None,
        decision: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Возвращает записи аудита кандидатов (от новых к старым) с опциональной фильтрацией."""
        clauses: List[str] = []
        params: List[Any] = []
        if symbol is not None:
            clauses.append("symbol = ?")
            params.append(str(symbol))
        if decision is not None:
            clauses.append("decision = ?")
            params.append(str(decision).strip().upper())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM signal_audit {where_sql} ORDER BY id DESC LIMIT ?"
        params.append(max(1, int(limit)))

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [self._signal_audit_row_to_dict(r) for r in rows]
