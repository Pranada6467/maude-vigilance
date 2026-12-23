# syntax=docker/dockerfile:1.7

# Stage 1: Build React + Vite SPA bundle (`web/dist`)
FROM node:22-slim AS web-builder

WORKDIR /app/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# Stage 2: Python 3.12 + uv + headless Chromium runtime
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    CHROME_BIN=/usr/bin/chromium \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    DATA_DIR=/app/data \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
    HF_HOME=/app/.cache/huggingface \
    HOME=/tmp \
    DEMO_DB_URL=https://github.com/Pranada6467/maude-vigilance/releases/download/v0.1.0-demo-data/revamp.db.gz \
    DEMO_REPORT_BASE_URL=https://github.com/Pranada6467/maude-vigilance/releases/download/v0.1.0-demo-data

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        chromium \
        curl \
        fonts-liberation \
        fonts-dejavu-core \
        gzip \
        libpq5 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.6 /uv /uvx /usr/local/bin/

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/
COPY db/ ./db/
COPY scripts/ ./scripts/
COPY --from=web-builder /app/web/dist ./web/dist

RUN uv sync --frozen --no-dev \
    && mkdir -p /app/data/dossiers /app/data/eval-reports /app/.cache/fastembed /app/.cache/huggingface \
    && uv run --no-sync python -c "from fastembed import TextEmbedding; from fastembed.rerank.cross_encoder import TextCrossEncoder; list(TextEmbedding('BAAI/bge-small-en-v1.5').embed(['warmup'])); list(TextCrossEncoder('jinaai/jina-reranker-v1-tiny-en').rerank('q', ['doc']))" \
    && chmod +x /app/scripts/docker-entrypoint.sh \
    && chmod -R a+rX /app \
    && chmod -R a+rwX /app/data

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=4 \
    CMD curl -fsS "http://127.0.0.1:${API_PORT}/api/health" || exit 1

CMD ["/app/scripts/docker-entrypoint.sh"]
