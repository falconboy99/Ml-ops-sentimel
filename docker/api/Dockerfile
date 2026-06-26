# =============================================================================
# MLOps Sentinel — FastAPI Service Dockerfile
# =============================================================================
# Multi-stage build for production-grade container

FROM python:3.11-slim AS builder

WORKDIR /build

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc libpq-dev && \
    rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
COPY README.md .
RUN pip install --no-cache-dir --prefix=/install .

# --- Production stage ---
FROM python:3.11-slim

# Security: non-root user
RUN groupadd -r sentinel && useradd -r -g sentinel -d /app sentinel

# Install runtime deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 curl && \
    rm -rf /var/lib/apt/lists/*

# Copy installed packages
COPY --from=builder /install /usr/local

WORKDIR /app

# Copy application code
COPY src/ ./src/

# Set ownership
RUN chown -R sentinel:sentinel /app

USER sentinel

# Health check
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
