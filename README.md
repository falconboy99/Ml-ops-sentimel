# =============================================================================
# 🛡️ MLOps Sentinel
# Production-Grade Real-Time ML Model Monitoring Platform
# =============================================================================

<div align="center">

![MLOps Sentinel](https://img.shields.io/badge/MLOps-Sentinel-667eea?style=for-the-badge&logo=python&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-2.16+-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Kubernetes](https://img.shields.io/badge/K8s-Ready-326CE5?style=for-the-badge&logo=kubernetes&logoColor=white)

**Enterprise-grade platform for deploying, monitoring, and maintaining ML models in production**

[Features](#features) · [Quick Start](#quick-start) · [Architecture](#architecture) · [API Reference](#api-reference) · [Deployment](#deployment)

</div>

---

## Features

| Category | Capabilities |
|----------|-------------|
| 🚀 **Model Serving** | FastAPI with async prediction, batch support, Pydantic validation |
| 📦 **Model Versioning** | MLflow registry, experiment tracking, model promotion |
| 📊 **Drift Detection** | Evidently AI data drift, concept drift, target drift, per-feature analysis |
| 🎯 **Performance** | Accuracy/F1/Precision/Recall tracking, degradation detection |
| 🔍 **Explainability** | SHAP values, feature importance, waterfall plots |
| 🔔 **Alerting** | Slack + Email notifications, configurable rules, cooldown deduplication |
| 📈 **Dashboard** | Interactive Streamlit UI with Plotly charts, dark theme |
| ⏰ **Scheduling** | Apache Airflow DAGs for monitoring and retraining |
| 🔄 **Auto-Retrain** | Drift-triggered retraining with champion-challenger validation |
| 📏 **Metrics** | Prometheus metrics, Grafana dashboards |
| 🐳 **Infrastructure** | Docker Compose (dev), Kubernetes (prod), GitHub Actions CI/CD |
| 🗄️ **Storage** | PostgreSQL with async SQLAlchemy, Alembic migrations |

## Quick Start

### Prerequisites
- Docker & Docker Compose
- Python 3.11+ (for local development)
- Make (optional)

### 1. Clone & Configure

```bash
git clone <repository-url>
cd mlops-sentinel
cp .env.example .env
```

### 2. Start Services

```bash
# Using Make
make up

# Or directly
docker compose up -d --build
```

### 3. Access Services

| Service | URL |
|---------|-----|
| 🚀 FastAPI (Docs) | http://localhost:8000/docs |
| 📊 Streamlit Dashboard | http://localhost:8501 |
| 📦 MLflow UI | http://localhost:5000 |
| 📈 Grafana | http://localhost:3000 |
| ⏰ Airflow | http://localhost:8080 |
| 📏 Prometheus | http://localhost:9090 |

### 4. Train a Model

```bash
make train
# Or: python -m src.models.train
```

### 5. Make a Prediction

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "sepal_length_cm": 5.1,
      "sepal_width_cm": 3.5,
      "petal_length_cm": 1.4,
      "petal_width_cm": 0.2
    },
    "explain": true
  }'
```

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│   Clients   │────▶│   FastAPI    │────▶│   MLflow    │
│ (Dashboard, │     │ Prediction   │     │  Registry   │
│  REST API)  │     │  Service     │     │             │
└─────────────┘     └──────┬───────┘     └─────────────┘
                           │
                    ┌──────┴───────┐
                    │  PostgreSQL  │
                    │  (Logs, DB)  │
                    └──────┬───────┘
                           │
              ┌────────────┼────────────┐
              │            │            │
        ┌─────┴────┐ ┌────┴─────┐ ┌───┴──────┐
        │ Evidently │ │   SHAP   │ │ Alerting │
        │  Drift    │ │ Explain  │ │  Engine  │
        └──────────┘ └──────────┘ └──────────┘
              │
        ┌─────┴──────┐
        │  Airflow   │──▶ Auto-Retrain
        │  (DAGs)    │
        └────────────┘
```

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/predict` | Single prediction |
| POST | `/api/v1/predict/batch` | Batch prediction |
| POST | `/api/v1/predict/{id}/ground-truth` | Submit ground truth |
| GET | `/api/v1/predict/{id}/explain` | SHAP explanation |
| GET | `/api/v1/models` | List models |
| POST | `/api/v1/models/{name}/promote` | Promote model |
| GET | `/api/v1/monitoring/drift` | Drift reports |
| GET | `/api/v1/monitoring/performance` | Performance metrics |
| GET | `/api/v1/alerts` | List alerts |
| PATCH | `/api/v1/alerts/{id}/acknowledge` | Acknowledge alert |
| POST | `/api/v1/retrain/trigger` | Trigger retraining |
| GET | `/health` | Health check |
| GET | `/metrics` | Prometheus metrics |

## Development

```bash
# Install for development
make install

# Run tests
make test

# Lint & format
make lint-fix

# Full CI locally
make ci
```

## Deployment

### Kubernetes
```bash
make deploy
```

### Docker Compose (Production)
```bash
APP_ENV=production docker compose up -d
```

## Testing

```bash
# Unit tests
make test-unit

# Integration tests (requires Docker)
make test-integration

# All tests with coverage
make test
```

## License

MIT License — See [LICENSE](LICENSE) for details.
