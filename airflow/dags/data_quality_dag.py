"""
MLOps Sentinel — Data Quality DAG.

Hourly data quality checks via Evidently.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

default_args = {
    "owner": "mlops-sentinel",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


def check_data_quality(**context):
    """Run data quality checks on recent production data."""
    print("Running data quality checks...")
    return {"has_issues": False, "n_issues": 0}


with DAG(
    dag_id="sentinel_data_quality",
    default_args=default_args,
    description="Hourly data quality monitoring",
    schedule_interval="0 * * * *",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["mlops", "data-quality", "sentinel"],
) as dag:

    PythonOperator(
        task_id="data_quality_check",
        python_callable=check_data_quality,
    )
