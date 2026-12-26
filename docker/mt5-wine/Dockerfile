# Headless MetaTrader 5 (Wine + Xvfb + mt5linux RPyC bridge) для Linux VPS (без GUI)
FROM debian:bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=UTC \
    DISPLAY=:99 \
    WINEDEBUG=-all \
    WINEARCH=win64 \
    WINEPREFIX=/mt5/wineprefix \
    MT5_PIP_SPECS="MetaTrader5==5.0.45 rpyc==5.3.1 numpy==1.26.4" \
    MT5_NO_DEPS_PIP_SPECS="mt5linux==0.1.9"

# Установка WineHQ Devel 11.10 (64+32 bit для MT5 + Python 3.11), Xvfb и базовых утилит без GUI-оболочки.
# Примечание: wine-8.0 (Debian) и wine-11.0 (winehq-stable) триггерят антиотладчик MT5
# ("A debugger has been found running in your system"); ветка winehq-devel >= 11.6 лишена этого бага.
ARG WINE_BRANCH=devel
ARG WINE_VERSION=11.10~bookworm-1
RUN dpkg --add-architecture i386 && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        gnupg \
        xvfb \
        xauth \
        procps \
        netcat-openbsd \
        python3 \
        python3-rpyc \
        cabextract \
        winbind \
    && mkdir -pm755 /etc/apt/keyrings \
    && curl -fsSL "https://dl.winehq.org/wine-builds/winehq.key" | gpg --dearmor -o /etc/apt/keyrings/winehq-archive.key \
    && curl -fsSL "https://dl.winehq.org/wine-builds/debian/dists/bookworm/winehq-bookworm.sources" -o /etc/apt/sources.list.d/winehq-bookworm.sources \
    && apt-get update \
    && apt-get install -y --install-recommends \
        winehq-${WINE_BRANCH}=${WINE_VERSION} \
        wine-${WINE_BRANCH}=${WINE_VERSION} \
        wine-${WINE_BRANCH}-amd64=${WINE_VERSION} \
        wine-${WINE_BRANCH}-i386:i386=${WINE_VERSION} \
    && rm -rf /var/lib/apt/lists/*

# Кэшируем официальные установщики (Windows Python 3.11 + MetaTrader 5) на этапе сборки
RUN mkdir -p /opt/installers /mt5 && \
    curl -fsSL "https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe" -o /opt/installers/python-installer.exe && \
    curl -fsSL "https://download.mql5.com/cdn/web/metaquotes.software.corp/mt5/mt5setup.exe" -o /opt/installers/mt5setup.exe

COPY docker/mt5-wine/mt5_rpyc_server.py /opt/mt5_rpyc_server.py
COPY docker/mt5-wine/healthcheck.py /opt/healthcheck.py
COPY docker/mt5-wine/servers.dat /opt/mt5-servers.dat
COPY docker/mt5-wine/entrypoint.sh /usr/local/bin/mt5-entrypoint.sh
RUN sed -i 's/\r$//' /usr/local/bin/mt5-entrypoint.sh && chmod +x /usr/local/bin/mt5-entrypoint.sh

EXPOSE 18812

VOLUME ["/mt5"]

HEALTHCHECK --interval=20s --timeout=5s --start-period=120s --retries=15 \
    CMD ["python3", "/opt/healthcheck.py"]

ENTRYPOINT ["/usr/local/bin/mt5-entrypoint.sh"]
