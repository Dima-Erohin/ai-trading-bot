#!/usr/bin/env bash
set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR"

if [ -f ".venv/bin/python" ]; then
    PYTHON_EXEC=".venv/bin/python"
else
    PYTHON_EXEC="python3"
fi

echo "Запуск 24/7 автономного торгового бота Kronos Forex AI из $DIR..."
exec "$PYTHON_EXEC" scheduler.py --daemon "$@"
