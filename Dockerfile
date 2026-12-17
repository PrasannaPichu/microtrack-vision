# Stage 1: Build React Frontend
FROM node:22-slim AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Stage 2: Python CPU Runtime (non-root)
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MICROTRACK_HOST=0.0.0.0 \
    MICROTRACK_PORT=8000 \
    MICROTRACK_DEVICE=cpu \
    MICROTRACK_DATA_DIR=/app/data \
    MICROTRACK_WEIGHTS_DIR=/app/weights

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 10001 microtrack
WORKDIR /app

COPY pyproject.toml requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock

COPY src/ ./src/
RUN pip install --no-cache-dir -e . --no-deps

COPY --from=frontend-builder /app/frontend/dist ./frontend/dist
RUN mkdir -p /app/data /app/weights && chown -R microtrack:microtrack /app

USER microtrack
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/api/v1/health || exit 1

CMD ["uvicorn", "microtrack.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
