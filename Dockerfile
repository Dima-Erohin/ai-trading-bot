FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TZ=UTC

WORKDIR /app

# Minimal OS packages (curl for container healthchecks, ca-certificates for HTTPS)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to keep the image lean, then project requirements
COPY requirements.txt /tmp/requirements.txt
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.0" && \
    pip install -r /tmp/requirements.txt && \
    rm -f /tmp/requirements.txt

# Create unprivileged runtime user
RUN useradd --create-home --shell /bin/bash --uid 1000 appuser

# Copy application source (large weights, .env, .venv, reports are excluded by .dockerignore)
COPY --chown=appuser:appuser . /app

RUN mkdir -p /app/reports /app/weights && \
    chown -R appuser:appuser /app/reports /app/weights && \
    chmod +x /app/run.sh /app/run_api.sh /app/run_autonomous.sh /app/run_gpu_backtest.sh /app/run_gpu_finetune.sh 2>/dev/null || true

USER appuser

EXPOSE 8000

CMD ["python", "api_server.py", "--host", "0.0.0.0", "--port", "8000"]
