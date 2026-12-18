"""
Унифицированный адаптер подключения к MetaTrader 5:
- На Windows (локально или Windows VPS): использует нативный пакет `MetaTrader5`.
- На Linux VPS / Docker (при заданном `MT5_BRIDGE_HOST`): прозрачно подключается по RPyC
  к контейнеру `mt5-wine` (Wine + Xvfb + terminal64.exe + mt5linux server).

Оба режима предоставляют 100% идентичный интерфейс (`initialize`, `terminal_info`,
`account_info`, `symbols_get`, `symbol_select`, `copy_rates_from_pos`, `order_send` и т.д.).
"""

import logging
import os
from typing import Any, Optional

import config

logger = logging.getLogger("MT5Bridge")

_bridge_client: Any = None


def is_mt5_bridge_mode() -> bool:
    return bool(os.getenv("MT5_BRIDGE_HOST", "").strip())


def reset_mt5_bridge() -> None:
    """Сбрасывает кэшированное RPyC-подключение при обрыве связи с контейнером mt5-wine."""
    global _bridge_client
    with config.MT5_IPC_LOCK:
        _bridge_client = None


def get_mt5_module() -> Any:
    """
    Возвращает объект с API MetaTrader5:
    - При заданном MT5_BRIDGE_HOST -> экземпляр mt5linux.MetaTrader5(host, port)
    - Иначе -> нативный модуль MetaTrader5 (Windows)
    """
    global _bridge_client
    bridge_host = os.getenv("MT5_BRIDGE_HOST", "").strip()
    if bridge_host:
        bridge_port = int(os.getenv("MT5_BRIDGE_PORT", "18812").strip() or "18812")
        with config.MT5_IPC_LOCK:
            if _bridge_client is None:
                try:
                    from mt5linux import MetaTrader5 as RemoteMT5
                except ImportError as exc:
                    raise RuntimeError(
                        "Задан MT5_BRIDGE_HOST, но пакет 'mt5linux' не установлен. "
                        "Установите: pip install mt5linux rpyc"
                    ) from exc
                logger.info("[MT5Bridge] Подключение к удалённому MT5 Wine-мосту %s:%d...", bridge_host, bridge_port)
                _bridge_client = RemoteMT5(host=bridge_host, port=bridge_port)
            return _bridge_client

    try:
        import MetaTrader5 as native_mt5
        return native_mt5
    except ImportError as exc:
        raise RuntimeError(
            "Пакет MetaTrader5 не установлен. На Windows установите `pip install MetaTrader5`, "
            "а на Linux/Docker задайте MT5_BRIDGE_HOST=mt5-wine и установите `mt5linux`."
        ) from exc
