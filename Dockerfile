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
    DATA_DIR=/app/data

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        chromium \
        curl \
        fonts-liberation \
        fonts-dejavu-core \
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
    && mkdir -p /app/data/dossiers /app/data/eval-reports

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=4 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

CMD ["uv", "run", "--no-sync", "revamp-api"]
