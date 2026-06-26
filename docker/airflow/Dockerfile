# =============================================================================
# MLOps Sentinel — Airflow Dockerfile
# =============================================================================

FROM apache/airflow:2.10.0-python3.11

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev gcc && rm -rf /var/lib/apt/lists/*
USER airflow

# Install sentinel dependencies
COPY pyproject.toml /opt/airflow/
COPY README.md /opt/airflow/
RUN pip install --no-cache-dir -e "/opt/airflow/.[dev]" 2>/dev/null || \
    pip install --no-cache-dir scikit-learn pandas numpy evidently mlflow

COPY src/ /opt/airflow/src/
COPY airflow/dags/ /opt/airflow/dags/
COPY airflow/plugins/ /opt/airflow/plugins/
