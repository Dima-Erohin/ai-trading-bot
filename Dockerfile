FROM python:3.11-slim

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

# Install CPU-only PyTorch first to keep image lean
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch

# Copy Kronos requirements if present and install project dependencies
COPY Kronos/requirements.txt /tmp/kronos_requirements.txt
RUN pip install \
    numpy \
    pandas \
    einops==0.8.1 \
    huggingface_hub==0.33.1 \
    matplotlib==3.9.3 \
    tqdm==4.67.1 \
    safetensors==0.6.2 \
    yfinance \
    requests \
    fastapi \
    "uvicorn[standard]" \
    pydantic \
    scipy

# Copy application source
COPY . /app

RUN mkdir -p /app/reports /app/weights && \
    chmod +x /app/run.sh /app/run_api.sh /app/run_autonomous.sh 2>/dev/null || true

EXPOSE 8000

CMD ["python", "api_server.py", "--host", "0.0.0.0", "--port", "8000"]
