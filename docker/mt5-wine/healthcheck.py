"""
Реальный healthcheck для контейнера mt5-wine (RPyC + живой подключённый терминал MT5).
Проверяет не только открытый TCP-порт 18812, но и быстрый RPyC-ответ:
- terminal_info().connected == True
- account_info().login > 0
С коротким жёстким таймаутом (по умолчанию 5с), чтобы не подвешивать Docker daemon.
"""

import os
import socket
import sys
from typing import Any, Callable, Optional


def _default_rpyc_connector(host: str, port: int, timeout_sec: float) -> Any:
    import rpyc
    from rpyc.core.stream import SocketStream

    sock = socket.create_connection((host, int(port)), timeout=float(timeout_sec))
    sock.settimeout(float(timeout_sec))
    stream = SocketStream(sock)
    return rpyc.classic.connect_stream(stream)


def check_mt5_rpyc_health(
    host: str = "127.0.0.1",
    port: int = 18812,
    timeout_sec: float = 5.0,
    _connector: Optional[Callable[[str, int, float], Any]] = None,
) -> bool:
    """Возвращает True только при живом RPyC-ответе подключённого и залогиненного терминала MT5."""
    connector = _connector or _default_rpyc_connector
    conn = None
    try:
        conn = connector(host, int(port), float(timeout_sec))
        cfg = getattr(conn, "_config", None)
        if isinstance(cfg, dict):
            cfg["sync_request_timeout"] = float(timeout_sec)

        mt5 = conn.modules.MetaTrader5
        term = mt5.terminal_info()
        if term is None and callable(getattr(mt5, "initialize", None)):
            if mt5.initialize(timeout=3000):
                term = mt5.terminal_info()
        if term is None or not bool(getattr(term, "connected", False)):
            return False

        acc = mt5.account_info()
        login = int(getattr(acc, "login", 0) or 0) if acc is not None else 0
        if login <= 0:
            return False

        return True
    except Exception:
        return False
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def main() -> int:
    host = os.getenv("MT5_HEALTHCHECK_HOST", "127.0.0.1").strip() or "127.0.0.1"
    port = int(os.getenv("MT5_BRIDGE_PORT", "18812").strip() or "18812")
    timeout_sec = float(os.getenv("MT5_HEALTHCHECK_TIMEOUT_SEC", "5.0").strip() or "5.0")
    ok = check_mt5_rpyc_health(host=host, port=port, timeout_sec=timeout_sec)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
