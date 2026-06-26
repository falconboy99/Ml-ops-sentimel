-- =============================================================================
-- MLOps Sentinel — Database Initialization
-- =============================================================================
-- Creates additional databases needed by the platform

-- MLflow backend database
CREATE DATABASE mlflow;

-- Airflow metadata database
CREATE DATABASE airflow;

-- Grant privileges
GRANT ALL PRIVILEGES ON DATABASE mlflow TO sentinel;
GRANT ALL PRIVILEGES ON DATABASE airflow TO sentinel;
