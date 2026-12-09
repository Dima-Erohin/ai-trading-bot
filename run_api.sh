#!/usr/bin/env bash
set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR"

if [ -f ".venv/bin/python" ]; then
    PYTHON_EXEC=".venv/bin/python"
else
    PYTHON_EXEC="python3"
fi

HOST="${1:-0.0.0.0}"
PORT="${2:-8000}"

echo "Запуск Kronos API сервера на $HOST:$PORT..."
exec "$PYTHON_EXEC" api_server.py --host "$HOST" --port "$PORT"
