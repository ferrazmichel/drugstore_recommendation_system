# Drugstore E-commerce Product Recommendation System

## Overview
A production-ready recommendation system for suggesting relevant pharmaceutical and 
wellness products to customers within a drugstore e-commerce platform. Uses a two-tower 
neural network architecture for candidate generation and a gradient-boosted ranking model 
for final scoring.

## Architecture

```
┌─────────────┐     ┌──────────────────┐     ┌─────────────┐     ┌──────────┐
│  User Event │────▶│ Feature Pipeline │────▶│  Candidate  │────▶│  Ranker  │────▶ Top-K
│   Stream    │     │  (Spark/DBX)     │     │  Generation │     │ (LGBM)   │
└─────────────┘     └──────────────────┘     │ (Two-Tower) │     └──────────┘
                                              └─────────────┘
```

## Components

1. **Feature Pipeline** (`src/features/`): Spark-based feature engineering
2. **Two-Tower Model** (`src/models/two_tower.py`): User & product embedding model
3. **Ranking Model** (`src/models/ranker.py`): LightGBM for final ranking
4. **Serving Layer** (`src/serving/`): FastAPI endpoint for real-time inference
5. **Monitoring** (`src/monitoring/`): Drift detection and metric tracking
6. **Training Pipeline** (`src/training/`): MLflow-tracked training workflow

## Tech Stack
- Python 3.10+
- PyTorch (Two-Tower model)
- LightGBM (Ranking)
- Apache Spark / Databricks (Feature engineering)
- Feast (Feature Store - online/offline feature serving)
- MLflow (Experiment tracking & model registry)
- FastAPI (Model serving)
- BentoML (Optimized model serving with adaptive batching)
- Prometheus + Grafana (Observability - latency, throughput, error rate)
- GitHub Actions (CI/CD - automated tests, build, deploy)
- Docker (Containerization)
- pytest (Testing)
- Locust / k6 (Load & stress testing)

## Quick Start

```bash
pip install -r requirements.txt
python -m src.training.train_two_tower --config configs/two_tower.yaml
python -m src.training.train_ranker --config configs/ranker.yaml
python -m src.serving.app
```

## Project Structure
```
drugstore_recommendation_system/
├── .github/
│   └── workflows/
│       ├── ml_pipeline.yml         # CI/CD: test → build → deploy (canary)
│       └── retrain.yml             # Scheduled model retraining
├── configs/
│   ├── two_tower.yaml
│   └── ranker.yaml
├── src/
│   ├── features/
│   │   ├── __init__.py
│   │   ├── user_features.py
│   │   └── product_features.py
│   ├── feature_store/
│   │   ├── __init__.py
│   │   ├── feature_definitions.py  # Feast entity/feature view definitions
│   │   ├── client.py               # Feature Store client (online + offline)
│   │   └── feature_store.yaml      # Feast project config
│   ├── models/
│   │   ├── __init__.py
│   │   ├── two_tower.py
│   │   └── ranker.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── train_two_tower.py
│   │   └── train_ranker.py
│   ├── serving/
│   │   ├── __init__.py
│   │   ├── app.py                  # FastAPI serving layer
│   │   └── bentoml_service.py      # BentoML optimized serving
│   ├── experimentation/
│   │   ├── __init__.py
│   │   └── ab_testing.py           # A/B testing + Thompson Sampling bandit
│   └── monitoring/
│       ├── __init__.py
│       ├── drift_detector.py       # Feature & prediction drift detection
│       └── metrics.py              # Prometheus metrics + Grafana queries
├── monitoring/
│   ├── prometheus.yml              # Prometheus scrape config
│   └── alerts.yml                  # Alerting rules (latency, errors, etc.)
├── tests/
│   ├── test_features.py
│   ├── test_models.py
│   ├── test_serving.py
│   └── load/
│       ├── locustfile.py           # Locust load tests with SLA validation
│       └── k6_reference.py         # k6 script reference
├── bentofile.yaml                  # BentoML service configuration
├── requirements.txt
└── Dockerfile
```

## Domain-Specific Features

### User Features
- Purchase frequency and recency
- Product category affinity (medications, beauty, hygiene, supplements, etc.)
- Average order value
- Prescription vs OTC preference
- Brand loyalty score
- Seasonal purchase patterns (allergy season, cold/flu season)

### Product Features
- Product category and subcategory
- Price tier
- Popularity score
- Stock availability
- Margin tier
- Prescription requirement flag
- Brand reputation score
- Seasonal relevance

### Cross Features
- Category affinity match
- Price sensitivity match
- Brand preference match
- Complementary product signals (bought shampoo → suggest conditioner)
- Replenishment prediction (recurring purchases)

## MLOps & Production-Readiness

### CI/CD Pipeline (`.github/workflows/`)
- **ml_pipeline.yml**: Lint → Test → Build Docker → Deploy Staging → Canary Production
- **retrain.yml**: Scheduled weekly retraining with quality gate (only deploys if metrics improve)

### Feature Store (Feast)
- Consistent features between training (offline) and serving (online)
- Point-in-time correctness for training data (no data leakage)
- Real-time feature push for streaming updates
- Feature materialization for low-latency serving

### A/B Testing & Experimentation
- Deterministic user assignment (consistent hashing)
- Thompson Sampling multi-armed bandit for dynamic allocation
- Statistical analysis (z-test, t-test, bootstrap CI)
- Sequential testing with alpha-spending for early stopping
- Pre-configured experiments for model versions, UI positions, diversity

### Optimized Model Serving (BentoML)
- Adaptive batching (combines concurrent requests for GPU efficiency)
- TorchScript compilation (removes Python overhead)
- Configurable max_batch_size and max_latency_ms
- Separate runners for user tower and item tower

### Observability (Prometheus + Grafana)
- Request latency histograms (P50, P95, P99)
- Throughput and error rate counters
- Model inference latency (per stage)
- Feature store latency and cache hit rates
- Business metrics (cold-start ratio, diversity)
- Alerting rules for SLA violations

### Load Testing (Locust + k6)
- Realistic traffic simulation (personalized, complementary, replenishment)
- SLA threshold validation in CI/CD
- Burst traffic testing (flash sale simulation)
- P95/P99 latency and error rate assertions
