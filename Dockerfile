# CPU-only build — lightweight, no CUDA, no NeMo
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# System dependencies
RUN apt-get update && apt-get install -y \
    python3.10 python3-pip python3-dev \
    ffmpeg \
    git wget curl \
    build-essential \
    ca-certificates \
    libsndfile1 \
    libffi-dev \
    libssl-dev \
    sox \
    libsox-fmt-all \
    && update-ca-certificates \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# numpy first — several deps need it at build time
RUN pip3 install --no-cache-dir numpy==1.26.3

# CPU-only PyTorch + torchaudio
RUN pip3 install --no-cache-dir \
    torch==2.4.1+cpu \
    torchaudio==2.4.1+cpu \
    --index-url https://download.pytorch.org/whl/cpu

# Install requirements (no NeMo clone needed anymore)
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

RUN mkdir -p /app/models /app/uploads

COPY app/ /app/app/

RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=30s --start-period=180s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1", "--timeout-keep-alive", "300"]