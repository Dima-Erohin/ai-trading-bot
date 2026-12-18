"""
Унифицированный адаптер подключения к MetaTrader 5 (поддерживает мульти-аккаунт!):
- На Windows (локально или Windows VPS): использует нативный пакет `MetaTrader5`.
- На Linux VPS / Docker (при заданном `bridge_host` или env `MT5_BRIDGE_HOST`):
  прозрачно подключается по RPyC к одному или нескольким контейнерам `mt5-wine`
  (например, `mt5-wine-1pct:18812` и `mt5-wine-2pct:18812`) с изоляцией по `(host, port)`.
"""

import logging
import os
from typing import Any, Dict, Optional, Tuple

import config

logger = logging.getLogger("MT5Bridge")

_bridge_clients: Dict[Tuple[str, int], Any] = {}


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


def reset_mt5_bridge(
    bridge_host: Optional[str] = None,
    bridge_port: Optional[int] = None,
) -> None:
    """Сбрасывает кэшированное RPyC-подключение для указанного (host, port) или всех мостов."""
    with config.MT5_IPC_LOCK:
        if bridge_host is None and bridge_port is None:
            _bridge_clients.clear()
            return
        key = _resolve_endpoint(bridge_host, bridge_port)
        _bridge_clients.pop(key, None)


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
        with config.MT5_IPC_LOCK:
            client = _bridge_clients.get(key)
            if client is None:
                try:
                    from mt5linux import MetaTrader5 as RemoteMT5
                except ImportError as exc:
                    raise RuntimeError(
                        "Задан MT5_BRIDGE_HOST, но пакет 'mt5linux' не установлен. "
                        "Установите: pip install mt5linux rpyc"
                    ) from exc
                logger.info("[MT5Bridge] Подключение к удалённому MT5 Wine-мосту %s:%d...", host, port)
                client = RemoteMT5(host=host, port=port)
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
