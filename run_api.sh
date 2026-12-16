#!/usr/bin/env bash
set -euo pipefail

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR"

if [ -x ".venv/bin/python" ]; then
    PYTHON_EXEC=".venv/bin/python"
elif [ -x ".venv/Scripts/python.exe" ]; then
    PYTHON_EXEC=".venv/Scripts/python.exe"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_EXEC="python3"
else
    PYTHON_EXEC="python"
fi

if [ $# -gt 0 ] && [[ "$1" == -* ]]; then
    echo "Запуск Kronos API сервера с параметрами: $*"
    exec "$PYTHON_EXEC" api_server.py "$@"
else
    HOST="${1:-127.0.0.1}"
    PORT="${2:-8000}"
    echo "Запуск Kronos API сервера на $HOST:$PORT..."
    exec "$PYTHON_EXEC" api_server.py --host "$HOST" --port "$PORT"
fi
