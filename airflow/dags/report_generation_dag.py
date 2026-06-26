"""
MLOps Sentinel — Report Generation DAG.

Weekly comprehensive monitoring report generation.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

default_args = {
    "owner": "mlops-sentinel",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
}


def generate_weekly_report(**context):
    """Generate a comprehensive weekly monitoring report."""
    from src.monitoring.reports import generate_monitoring_report, save_report_json

    report = generate_monitoring_report(
        drift_results={"is_drifted": False, "drift_score": 0.05},
        performance_results={"is_degraded": False},
        model_name="sentinel-classifier",
    )
    save_report_json(report)
    return report["report_id"]


with DAG(
    dag_id="sentinel_weekly_report",
    default_args=default_args,
    description="Weekly monitoring report generation",
    schedule_interval="0 9 * * 1",  # Monday at 9 AM
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["mlops", "reporting", "sentinel"],
) as dag:

    PythonOperator(
        task_id="generate_report",
        python_callable=generate_weekly_report,
    )
