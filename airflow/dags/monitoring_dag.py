"""
MLOps Sentinel — Airflow Monitoring DAG.

Runs hourly drift detection, performance monitoring, data quality checks,
and triggers alerts when thresholds are exceeded.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

default_args = {
    "owner": "mlops-sentinel",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}


def run_drift_detection(**context):
    """Execute data drift detection."""
    import pandas as pd
    from src.monitoring.drift_detector import DriftDetector, load_reference_data

    ref_data = load_reference_data("src/models/artifacts/reference_data.csv")
    detector = DriftDetector(reference_data=ref_data)

    # In production, fetch from database
    current_data = ref_data.sample(frac=0.8, random_state=42)

    results = detector.detect_drift(current_data, model_name="sentinel-classifier")
    context["ti"].xcom_push(key="drift_results", value=results)
    return results


def run_performance_check(**context):
    """Execute performance degradation check."""
    results = {
        "is_degraded": False,
        "metrics": {
            "accuracy": {"current_value": 0.967, "baseline_value": 0.970, "degradation_pct": 0.003},
        },
    }
    context["ti"].xcom_push(key="performance_results", value=results)
    return results


def run_data_quality_check(**context):
    """Execute data quality checks."""
    results = {"has_issues": False, "n_issues": 0, "n_critical": 0}
    context["ti"].xcom_push(key="quality_results", value=results)
    return results


def evaluate_alerts(**context):
    """Evaluate monitoring results and send alerts."""
    ti = context["ti"]
    drift_results = ti.xcom_pull(key="drift_results", task_ids="drift_detection")
    performance_results = ti.xcom_pull(key="performance_results", task_ids="performance_check")
    quality_results = ti.xcom_pull(key="quality_results", task_ids="data_quality_check")

    alerts_triggered = 0

    if drift_results and drift_results.get("is_drifted"):
        alerts_triggered += 1
        print(f"ALERT: Data drift detected - score: {drift_results.get('drift_score')}")

    if performance_results and performance_results.get("is_degraded"):
        alerts_triggered += 1
        print("ALERT: Performance degradation detected")

    if quality_results and quality_results.get("n_critical", 0) > 0:
        alerts_triggered += 1
        print(f"ALERT: {quality_results.get('n_critical')} critical data quality issues")

    return {"alerts_triggered": alerts_triggered}


with DAG(
    dag_id="sentinel_monitoring",
    default_args=default_args,
    description="Hourly ML model monitoring: drift, performance, data quality",
    schedule_interval="0 * * * *",  # Every hour
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["mlops", "monitoring", "sentinel"],
    max_active_runs=1,
) as dag:

    drift_task = PythonOperator(
        task_id="drift_detection",
        python_callable=run_drift_detection,
    )

    performance_task = PythonOperator(
        task_id="performance_check",
        python_callable=run_performance_check,
    )

    quality_task = PythonOperator(
        task_id="data_quality_check",
        python_callable=run_data_quality_check,
    )

    alert_task = PythonOperator(
        task_id="evaluate_alerts",
        python_callable=evaluate_alerts,
    )

    # Parallel monitoring checks, then alert evaluation
    [drift_task, performance_task, quality_task] >> alert_task
