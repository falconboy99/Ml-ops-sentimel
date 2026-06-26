"""
MLOps Sentinel — Airflow Retraining DAG.

Daily DAG that evaluates retraining triggers and executes
the full retrain → validate → promote pipeline.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator

default_args = {
    "owner": "mlops-sentinel",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
}


def check_retraining_trigger(**context):
    """Evaluate if retraining should be triggered."""
    from src.retraining.trigger import RetrainingTriggerEngine

    trigger = RetrainingTriggerEngine()
    # In production, fetch latest monitoring results from DB
    decision = trigger.should_retrain(
        drift_results={"is_drifted": False, "drift_score": 0.08},
        performance_results={"is_degraded": False},
    )

    if decision["should_retrain"]:
        return "execute_retraining"
    return "skip_retraining"


def execute_retraining(**context):
    """Run the full retraining pipeline."""
    from src.models.train import train_model

    result = train_model()
    context["ti"].xcom_push(key="training_result", value=result)
    return result


def validate_new_model(**context):
    """Validate the retrained model."""
    from src.retraining.validation import RetrainingValidator

    ti = context["ti"]
    training_result = ti.xcom_pull(key="training_result", task_ids="execute_retraining")

    validator = RetrainingValidator()
    validation = validator.validate(
        new_metrics=training_result.get("metrics", {}),
        current_metrics={"accuracy": 0.967, "f1_macro": 0.955},
    )

    context["ti"].xcom_push(key="validation_result", value=validation)
    return validation


def promote_or_discard(**context):
    """Promote new model if validation passed, otherwise discard."""
    ti = context["ti"]
    validation = ti.xcom_pull(key="validation_result", task_ids="validate_model")

    if validation and validation.get("is_valid"):
        print("New model promoted to production!")
        return "promoted"
    else:
        print("New model did not meet quality gates - discarded")
        return "discarded"


def skip_retraining(**context):
    """No retraining needed."""
    print("Retraining not triggered - model performance within thresholds")


with DAG(
    dag_id="sentinel_retraining",
    default_args=default_args,
    description="Automated model retraining pipeline",
    schedule_interval="0 2 * * *",  # Daily at 2 AM
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["mlops", "retraining", "sentinel"],
    max_active_runs=1,
) as dag:

    check_trigger = BranchPythonOperator(
        task_id="check_retraining_trigger",
        python_callable=check_retraining_trigger,
    )

    retrain = PythonOperator(
        task_id="execute_retraining",
        python_callable=execute_retraining,
    )

    validate = PythonOperator(
        task_id="validate_model",
        python_callable=validate_new_model,
    )

    promote = PythonOperator(
        task_id="promote_or_discard",
        python_callable=promote_or_discard,
    )

    skip = PythonOperator(
        task_id="skip_retraining",
        python_callable=skip_retraining,
    )

    check_trigger >> [retrain, skip]
    retrain >> validate >> promote
