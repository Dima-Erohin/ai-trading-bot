"""
Унифицированный адаптер подключения к MetaTrader 5 (поддерживает мульти-аккаунт!):
- На Windows (локально или Windows VPS): использует нативный пакет `MetaTrader5`.
- На Linux VPS / Docker (при заданном `bridge_host` или env `MT5_BRIDGE_HOST`):
  прозрачно подключается по RPyC к одному или нескольким контейнерам `mt5-wine`
  (например, `mt5-wine-1pct:18812` и `mt5-wine-2pct:18812`) с изоляцией замков и клиентов по `(host, port)`.
"""

import inspect
import logging
import os
import socket
import threading
from typing import Any, Dict, List, Optional, Tuple

import config

logger = logging.getLogger("MT5Bridge")

_clients_registry_lock = threading.Lock()
_bridge_clients: Dict[Tuple[str, int], Any] = {}

_locks_registry_lock = threading.Lock()
_endpoint_locks: Dict[Tuple[str, int], threading.RLock] = {}


def _resolve_endpoint(
    bridge_host: Optional[str] = None,
    bridge_port: Optional[int] = None,
) -> Tuple[str, int]:
    host = (bridge_host if bridge_host is not None else os.getenv("MT5_BRIDGE_HOST", "")).strip()
    raw_port = bridge_port if bridge_port is not None else (os.getenv("MT5_BRIDGE_PORT", "18812").strip() or "18812")
    return host, int(raw_port)


def is_mt5_bridge_mode(bridge_host: Optional[str] = None) -> bool:
    host, _ = _resolve_endpoint(bridge_host=bridge_host)
    return bool(host)


def get_bridge_timeout_sec(timeout_sec: Optional[float] = None) -> float:
    """Возвращает сетевой таймаут RPyC-моста MT5 (env MT5_BRIDGE_TIMEOUT_SEC, дефолт 45с)."""
    if timeout_sec is not None:
        return max(1.0, float(timeout_sec))
    raw = os.getenv("MT5_BRIDGE_TIMEOUT_SEC", "").strip()
    if raw:
        try:
            return max(1.0, float(raw))
        except ValueError:
            logger.warning("[MT5Bridge] Некорректный MT5_BRIDGE_TIMEOUT_SEC=%r, используем дефолт.", raw)
    return max(1.0, float(getattr(config, "MT5_BRIDGE_TIMEOUT_SEC", 45.0)))


def get_mt5_lock(
    bridge_host: Optional[str] = None,
    bridge_port: Optional[int] = None,
) -> threading.RLock:
    """
    Возвращает реентерабельный замок IPC для MT5:
    - Для удалённого RPyC-моста (`bridge_host` задан): отдельный `threading.RLock` на каждый `(host, port)`.
    - Для нативного Windows MT5 (без `bridge_host`): единый общий `config.MT5_IPC_LOCK`.
    """
    host, port = _resolve_endpoint(bridge_host, bridge_port)
    if not host:
        return config.MT5_IPC_LOCK
    key = (host, port)
    with _locks_registry_lock:
        lock = _endpoint_locks.get(key)
        if lock is None:
            lock = threading.RLock()
            _endpoint_locks[key] = lock
        return lock


def _apply_rpyc_timeout(client: Any, timeout_sec: float) -> None:
    """Проставляет sync_request_timeout на внутреннем RPyC-соединении клиента mt5linux."""
    for attr in ("conn", "_conn", "_MetaTrader5__conn", "_connection", "connection"):
        conn = getattr(client, attr, None)
        if conn is None:
            continue
        cfg = getattr(conn, "_config", None)
        if isinstance(cfg, dict):
            cfg["sync_request_timeout"] = float(timeout_sec)
    client_cfg = getattr(client, "_config", None)
    if isinstance(client_cfg, dict):
        client_cfg["sync_request_timeout"] = float(timeout_sec)


def _bootstrap_rpyc_namespace(client: Any) -> bool:
    """
    Предзагружает `import datetime` в RPyC-namespace клиента `mt5linux==0.1.9`.

    В `mt5linux==0.1.9` методы вроде `history_deals_get(date_from, date_to)` и
    `history_orders_get(...)` сериализуют аргументы через `eval(f"mt5.xxx(*{args},**{kwargs})")`,
    где `repr(datetime(...))` требует наличия `datetime` в namespace сервера.
    """
    for attr in ("_MetaTrader5__conn", "conn", "_conn", "_connection", "connection"):
        conn = getattr(client, attr, None)
        if conn is None:
            continue
        exec_fn = getattr(conn, "execute", None)
        if callable(exec_fn):
            try:
                exec_fn("import datetime")
                return True
            except Exception as exc:
                logger.warning(
                    "[MT5Bridge] Не удалось выполнить 'import datetime' через %s.execute(): %s",
                    attr,
                    exc,
                )
                return False

    client_exec = getattr(client, "execute", None)
    if callable(client_exec):
        try:
            client_exec("import datetime")
            return True
        except Exception as exc:
            logger.warning(
                "[MT5Bridge] Не удалось выполнить 'import datetime' через client.execute(): %s",
                exc,
            )
            return False

    logger.warning(
        "[MT5Bridge] Не найдено внутреннее RPyC-соединение с execute() у %s — "
        "'import datetime' не выполнен (возможен NameError при вызовах с datetime).",
        type(client).__name__,
    )
    return False


def _close_rpyc_client(client: Any) -> None:
    """Best-effort закрытие внутреннего RPyC-соединения клиента mt5linux без утечки сокетов."""
    if client is None:
        return
    closed_ids: set = set()
    for attr in ("conn", "_conn", "_MetaTrader5__conn", "_connection", "connection"):
        conn = getattr(client, attr, None)
        if conn is None or id(conn) in closed_ids:
            continue
        closed_ids.add(id(conn))
        close_fn = getattr(conn, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass


def _is_real_remote_mt5(remote_cls: Any) -> bool:
    """Определяет настоящий класс mt5linux.MetaTrader5 (чтобы не ломать unit-тесты с фейками)."""
    mod_name = getattr(remote_cls, "__module__", "") or ""
    return mod_name == "mt5linux" or mod_name.startswith("mt5linux.")


def reset_mt5_bridge(
    bridge_host: Optional[str] = None,
    bridge_port: Optional[int] = None,
) -> None:
    """Сбрасывает кэшированное RPyC-подключение для указанного (host, port) или всех мостов."""
    clients_to_close: List[Any] = []
    with _clients_registry_lock:
        if bridge_host is None and bridge_port is None:
            clients_to_close = list(_bridge_clients.values())
            _bridge_clients.clear()
        else:
            key = _resolve_endpoint(bridge_host, bridge_port)
            client = _bridge_clients.pop(key, None)
            if client is not None:
                clients_to_close.append(client)
    for client in clients_to_close:
        _close_rpyc_client(client)


def get_mt5_module(
    bridge_host: Optional[str] = None,
    bridge_port: Optional[int] = None,
) -> Any:
    """
    Возвращает объект с API MetaTrader5:
    - При заданном `bridge_host` (или env `MT5_BRIDGE_HOST`) -> экземпляр `mt5linux.MetaTrader5(host, port)`
    - Иначе -> нативный модуль `MetaTrader5` (Windows)
    """
    host, port = _resolve_endpoint(bridge_host, bridge_port)
    if host:
        key = (host, port)
        ep_lock = get_mt5_lock(host, port)
        with ep_lock:
            with _clients_registry_lock:
                client = _bridge_clients.get(key)
            if client is None:
                try:
                    from mt5linux import MetaTrader5 as RemoteMT5
                except ImportError as exc:
                    raise RuntimeError(
                        "Задан MT5_BRIDGE_HOST, но пакет 'mt5linux' не установлен. "
                        "Установите: pip install mt5linux rpyc"
                    ) from exc
                timeout_sec = get_bridge_timeout_sec()
                logger.info(
                    "[MT5Bridge] Подключение к удалённому MT5 Wine-мосту %s:%d (timeout=%.1fs)...",
                    host,
                    port,
                    timeout_sec,
                )
                if _is_real_remote_mt5(RemoteMT5):
                    probe_timeout = min(float(timeout_sec), 10.0)
                    with socket.create_connection((host, port), timeout=probe_timeout):
                        pass
                kwargs: Dict[str, Any] = {"host": host, "port": port}
                try:
                    sig_params = inspect.signature(RemoteMT5.__init__).parameters
                    if "timeout" in sig_params:
                        kwargs["timeout"] = timeout_sec
                    elif "sync_request_timeout" in sig_params:
                        kwargs["sync_request_timeout"] = timeout_sec
                except (TypeError, ValueError):
                    pass
                client = RemoteMT5(**kwargs)
                _apply_rpyc_timeout(client, timeout_sec)
                _bootstrap_rpyc_namespace(client)
                with _clients_registry_lock:
                    _bridge_clients[key] = client
            return client

    try:
        import MetaTrader5 as native_mt5
        return native_mt5
    except ImportError as exc:
        raise RuntimeError(
            "Пакет MetaTrader5 не установлен. На Windows установите `pip install MetaTrader5`, "
            "а на Linux/Docker задайте MT5_BRIDGE_HOST и установите `mt5linux`."
        ) from exc
