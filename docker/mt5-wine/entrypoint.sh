#!/usr/bin/env bash
set -euo pipefail

export DISPLAY=:99
export WINEDEBUG=-all
export WINEARCH=win64
export WINEPREFIX=/mt5/wineprefix

MT5_DIR="$WINEPREFIX/drive_c/Program Files/MetaTrader 5"
WINE_PY="$WINEPREFIX/drive_c/Python311/python.exe"
TERM_EXE="$MT5_DIR/terminal64.exe"
BRIDGE_PORT="${MT5_BRIDGE_PORT:-18812}"

mkdir -p "$WINEPREFIX"
chown -R "$(id -u):$(id -g)" "$WINEPREFIX" 2>/dev/null || true

echo "[mt5-wine] Запуск виртуального дисплея Xvfb ($DISPLAY)..."
rm -f /tmp/.X99-lock
Xvfb "$DISPLAY" -screen 0 1024x768x16 -ac +extension GLX +render -noreset >/tmp/xvfb.log 2>&1 &
XVFB_PID=$!
sleep 2

# 1. Первичная инициализация Wine prefix и установка Windows Python 3.11 + MetaTrader5 (сохраняется в volume /mt5)
if [ ! -f "$WINE_PY" ]; then
    echo "[mt5-wine] Первый запуск: инициализация Wine prefix (Windows 10)..."
    WINEDLLOVERRIDES="mscoree,mshtml=" wineboot --init
    wineserver -w || true
    WINEDLLOVERRIDES="mscoree,mshtml=" winecfg -v win10
    wineserver -w || true

    echo "[mt5-wine] Установка Windows Python 3.11.9 внутри Wine..."
    wine /opt/installers/python-installer.exe /quiet InstallAllUsers=1 PrependPath=1 TargetDir="C:\\Python311" Include_test=0
    wineserver -w || true

    echo "[mt5-wine] Установка закреплённых версий MetaTrader5 + rpyc + numpy в Wine Python..."
    wine "$WINE_PY" -m pip install --upgrade pip
    wine "$WINE_PY" -m pip install --no-cache-dir MetaTrader5==5.0.45 rpyc==5.3.1 numpy==1.26.4
    wine "$WINE_PY" -m pip install --no-cache-dir --no-deps mt5linux==0.1.9
fi

# 2. Первичная установка MetaTrader 5 (если ещё не установлен в volume /mt5/wineprefix)
if [ ! -f "$TERM_EXE" ]; then
    echo "[mt5-wine] Первый запуск: тихая установка MetaTrader 5..."
    wine /opt/installers/mt5setup.exe /auto &
    INSTALL_PID=$!
    # Ждём появления terminal64.exe (до 180 сек)
    for _ in $(seq 1 90); do
        FOUND=$(find "$WINEPREFIX/drive_c/Program Files" -maxdepth 3 -name "terminal64.exe" 2>/dev/null | head -n 1 || true)
        if [ -n "$FOUND" ]; then
            echo "[mt5-wine] Найден terminal64.exe: $FOUND"
            sleep 5
            if [ "$FOUND" != "$TERM_EXE" ]; then
                mkdir -p "$MT5_DIR"
                SRC_DIR="$(dirname "$FOUND")"
                cp -a "$SRC_DIR/." "$MT5_DIR/"
            fi
            break
        fi
        sleep 2
    done
    kill "$INSTALL_PID" 2>/dev/null || true
    wineserver -k 2>/dev/null || true
    sleep 2
fi

if [ ! -f "$TERM_EXE" ]; then
    echo "[mt5-wine] ОШИБКА: terminal64.exe не найден в $MT5_DIR!" >&2
    exit 1
fi

# 2b. Подсеивание брокерского каталога серверов (servers.dat) — только публичные точки доступа (без accounts.dat!)
if [ -f "/opt/mt5-servers.dat" ]; then
    mkdir -p "$MT5_DIR/Config"
    cp -f "/opt/mt5-servers.dat" "$MT5_DIR/Config/servers.dat"
    echo "[mt5-wine] Скопирован каталог серверов MT5: $MT5_DIR/Config/servers.dat"
fi

# 2c. Очистка устаревших Login=/Server= в Config/common.ini при смене MT5_SERVER (UTF-16LE / UTF-8 safe)
COMMON_INI="$MT5_DIR/Config/common.ini"
if [ -n "${MT5_SERVER:-}" ] && [ -f "$COMMON_INI" ]; then
    python3 - "$COMMON_INI" "${MT5_SERVER}" <<'PY'
import sys
from pathlib import Path

ini_path = Path(sys.argv[1])
target_server = sys.argv[2].strip()
raw = ini_path.read_bytes()
is_utf16 = raw.startswith((b"\xff\xfe", b"\xfe\xff")) or (b"\x00" in raw[:64])
enc = "utf-16" if is_utf16 else "utf-8"
text = raw.decode(enc, errors="replace")
eol = "\r\n" if "\r\n" in text else "\n"
lines = text.splitlines()

existing_server = None
for line in lines:
    stripped = line.strip()
    if stripped.lower().startswith("server="):
        existing_server = stripped.split("=", 1)[1].strip()
        break

if existing_server is not None and existing_server.lower() != target_server.lower():
    cleaned = [
        l for l in lines
        if not l.strip().lower().startswith(("login=", "server="))
    ]
    out_text = eol.join(cleaned) + (eol if text.endswith(("\n", "\r")) else "")
    ini_path.write_bytes(out_text.encode(enc))
    print(f"[mt5-wine] Очищены устаревшие Login/Server ({existing_server!r}) из common.ini перед входом на {target_server!r}")
PY
fi

# 3. Генерация startup.ini с автологином и включённым AlgoTrading (без пробелов в пути — иначе MT5 портит кавычки!)
STARTUP_INI="/mt5/startup.ini"
{
    echo "[Common]"
    if [ -n "${MT5_LOGIN:-}" ]; then echo "Login=${MT5_LOGIN}"; fi
    if [ -n "${MT5_PASSWORD:-}" ]; then echo "Password=${MT5_PASSWORD}"; fi
    if [ -n "${MT5_SERVER:-}" ]; then echo "Server=${MT5_SERVER}"; fi
    echo "KeepPrivate=1"
    echo "NewsEnable=0"
    echo "AutoConfiguration=1"
    echo "[Experts]"
    echo "AllowLiveTrading=1"
    echo "AllowDllImport=0"
    echo "Enabled=1"
} > "$STARTUP_INI"
chmod 600 "$STARTUP_INI"

# 4. Запуск terminal64.exe в headless-режиме /portable из штатного пути внутри Wine prefix
start_terminal() {
    echo "[mt5-wine] Запуск terminal64.exe /portable..."
    wine "C:\\Program Files\\MetaTrader 5\\terminal64.exe" /portable /config:Z:\\mt5\\startup.ini >/tmp/mt5_terminal.log 2>&1 &
    TERM_PID=$!
}

start_terminal
sleep 12

# 5. Фоновый watchdog терминала (перезапускает terminal64.exe при падении)
(
    while true; do
        sleep 30
        if ! pgrep -f "terminal64.exe" >/dev/null 2>&1; then
            echo "[mt5-wine] Watchdog: terminal64.exe не найден — перезапуск..." >&2
            start_terminal
            sleep 10
        fi
    done
) &

# 6. Запуск RPyC Classic SlaveService (совместим с mt5linux) на внутреннем Docker-интерфейсе
echo "[mt5-wine] Старт RPyC моста mt5linux на порту $BRIDGE_PORT..."
export MT5_BRIDGE_PORT="$BRIDGE_PORT"
exec wine "$WINE_PY" /opt/mt5_rpyc_server.py
