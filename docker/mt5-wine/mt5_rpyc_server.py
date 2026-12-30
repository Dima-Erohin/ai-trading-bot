"""
RPyC Classic SlaveService внутри Windows Python (под Wine), 100% совместимый с `mt5linux.MetaTrader5`.
Слушает порт 18812 ТОЛЬКО внутри приватной Docker-сети `kronos-net` (НЕ пробрасывается на хост!).
"""

import datetime
import os
from rpyc.core.service import SlaveService
from rpyc.utils.server import ThreadedServer


class MT5SlaveService(SlaveService):
    """
    SlaveService с предзагруженным модулем `datetime` в namespace каждой RPyC-сессии.
    Устраняет `NameError: name 'datetime' is not defined` в `mt5linux==0.1.9` при вызовах
    `history_deals_get(date_from, date_to)` и аналогичных методов с `datetime`-аргументами.
    """

    __slots__ = ()

    def on_connect(self, conn):
        super().on_connect(conn)
        self.namespace.setdefault("datetime", datetime)


def main() -> None:
    host = os.getenv("MT5_BRIDGE_BIND", "0.0.0.0")
    port = int(os.getenv("MT5_BRIDGE_PORT", "18812"))

    # Проверяем доступность официального пакета MetaTrader5 в Wine Python до открытия порта
    import MetaTrader5  # noqa: F401

    print(f"[mt5-wine] RPyC Classic SlaveService (mt5linux) listening on {host}:{port}", flush=True)
    server = ThreadedServer(
        MT5SlaveService,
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
