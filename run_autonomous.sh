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

echo "Запуск 24/7 автономного торгового бота Kronos Forex AI из $DIR..."
exec "$PYTHON_EXEC" scheduler.py --daemon "$@"
