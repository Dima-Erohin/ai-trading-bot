"""
RPyC Classic SlaveService внутри Windows Python (под Wine), 100% совместимый с `mt5linux.MetaTrader5`.
Слушает порт 18812 ТОЛЬКО внутри приватной Docker-сети `kronos-net` (НЕ пробрасывается на хост!).
"""

import os
from rpyc.core.service import SlaveService
from rpyc.utils.server import ThreadedServer


def main() -> None:
    host = os.getenv("MT5_BRIDGE_BIND", "0.0.0.0")
    port = int(os.getenv("MT5_BRIDGE_PORT", "18812"))

    # Проверяем доступность официального пакета MetaTrader5 в Wine Python до открытия порта
    import MetaTrader5  # noqa: F401

    print(f"[mt5-wine] RPyC Classic SlaveService (mt5linux) listening on {host}:{port}", flush=True)
    server = ThreadedServer(
        SlaveService,
        hostname=host,
        port=port,
        protocol_config={
            "allow_public_attrs": True,
            "allow_all_attrs": True,
            "allow_pickle": True,
            "sync_request_timeout": 120,
        },
    )
    server.start()


if __name__ == "__main__":
    main()
