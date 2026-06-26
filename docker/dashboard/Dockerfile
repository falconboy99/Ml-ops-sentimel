# =============================================================================
# MLOps Sentinel — Streamlit Dashboard Dockerfile
# =============================================================================

FROM python:3.11-slim

RUN groupadd -r sentinel && useradd -r -g sentinel -d /app sentinel

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml .
COPY README.md .
RUN pip install --no-cache-dir ".[dashboard]"

COPY dashboard/ ./dashboard/
COPY src/ ./src/

RUN chown -R sentinel:sentinel /app
USER sentinel

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
