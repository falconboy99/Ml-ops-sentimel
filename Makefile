# =============================================================================
# MLOps Sentinel — Makefile
# =============================================================================

.PHONY: help install up down restart logs test lint migrate train clean build deploy

SHELL := /bin/bash
DOCKER_COMPOSE := docker compose
PYTHON := python3

# Colors
BLUE := \033[0;34m
GREEN := \033[0;32m
YELLOW := \033[1;33m
RED := \033[0;31m
NC := \033[0m

help: ## Show this help
	@echo -e "$(BLUE)MLOps Sentinel$(NC) — Available Commands:"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  $(GREEN)%-20s$(NC) %s\n", $$1, $$2}'

# =============================================================================
# Environment
# =============================================================================

install: ## Install dependencies
	pip install -e ".[dev,dashboard]"
	pre-commit install || true

env: ## Create .env from template
	@if [ ! -f .env ]; then \
		cp .env.example .env; \
		echo -e "$(GREEN)Created .env from template$(NC)"; \
	else \
		echo -e "$(YELLOW).env already exists, skipping$(NC)"; \
	fi

# =============================================================================
# Docker
# =============================================================================

up: env ## Start all services
	$(DOCKER_COMPOSE) up -d --build
	@echo -e "$(GREEN)All services started!$(NC)"
	@echo -e "  API:        http://localhost:8000"
	@echo -e "  Dashboard:  http://localhost:8501"
	@echo -e "  MLflow:     http://localhost:5000"
	@echo -e "  Grafana:    http://localhost:3000"
	@echo -e "  Prometheus: http://localhost:9090"
	@echo -e "  Airflow:    http://localhost:8080"

down: ## Stop all services
	$(DOCKER_COMPOSE) down

restart: ## Restart all services
	$(DOCKER_COMPOSE) restart

logs: ## View service logs (usage: make logs SERVICE=api)
	@if [ -z "$(SERVICE)" ]; then \
		$(DOCKER_COMPOSE) logs -f --tail=100; \
	else \
		$(DOCKER_COMPOSE) logs -f --tail=100 $(SERVICE); \
	fi

ps: ## Show service status
	$(DOCKER_COMPOSE) ps

# =============================================================================
# Database
# =============================================================================

migrate: ## Run database migrations
	alembic upgrade head

migrate-create: ## Create new migration (usage: make migrate-create MSG="add_table")
	alembic revision --autogenerate -m "$(MSG)"

migrate-down: ## Rollback last migration
	alembic downgrade -1

# =============================================================================
# ML Model
# =============================================================================

train: ## Train and register model
	$(PYTHON) -m src.models.train

evaluate: ## Evaluate current production model
	$(PYTHON) -m src.models.evaluate

# =============================================================================
# Monitoring
# =============================================================================

monitor: ## Run drift detection manually
	$(PYTHON) -m src.monitoring.drift_detector

report: ## Generate monitoring report
	$(PYTHON) -m src.monitoring.reports

# =============================================================================
# Testing
# =============================================================================

test: ## Run all tests
	pytest tests/ -v --cov=src --cov-report=term-missing

test-unit: ## Run unit tests only
	pytest tests/unit/ -v

test-integration: ## Run integration tests (requires Docker)
	pytest tests/integration/ -v

test-e2e: ## Run end-to-end tests
	pytest tests/e2e/ -v

# =============================================================================
# Code Quality
# =============================================================================

lint: ## Run linter
	ruff check src/ tests/ dashboard/
	ruff format --check src/ tests/ dashboard/

lint-fix: ## Fix lint errors
	ruff check --fix src/ tests/ dashboard/
	ruff format src/ tests/ dashboard/

typecheck: ## Run type checker
	mypy src/ --ignore-missing-imports

ci: lint typecheck test ## Run full CI pipeline locally

# =============================================================================
# Docker Build
# =============================================================================

build: ## Build all Docker images
	docker build -f docker/api/Dockerfile -t mlops-sentinel-api:latest .
	docker build -f docker/dashboard/Dockerfile -t mlops-sentinel-dashboard:latest .
	docker build -f docker/mlflow/Dockerfile -t mlops-sentinel-mlflow:latest .

# =============================================================================
# Kubernetes
# =============================================================================

deploy: ## Deploy to Kubernetes
	kubectl apply -f k8s/namespace.yaml
	kubectl apply -f k8s/secrets/
	kubectl apply -f k8s/postgres/
	kubectl apply -f k8s/mlflow/
	kubectl apply -f k8s/api/
	kubectl apply -f k8s/dashboard/
	kubectl apply -f k8s/prometheus/
	kubectl apply -f k8s/grafana/
	kubectl apply -f k8s/airflow/
	@echo -e "$(GREEN)Deployed to Kubernetes!$(NC)"

undeploy: ## Remove from Kubernetes
	kubectl delete -f k8s/ --recursive --ignore-not-found
	@echo -e "$(YELLOW)Removed from Kubernetes$(NC)"

# =============================================================================
# Cleanup
# =============================================================================

clean: ## Remove build artifacts and caches
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	rm -rf dist/ build/ htmlcov/ .coverage
	@echo -e "$(GREEN)Cleaned!$(NC)"

clean-all: clean down ## Clean everything including Docker volumes
	$(DOCKER_COMPOSE) down -v --remove-orphans
	@echo -e "$(GREEN)All clean!$(NC)"
