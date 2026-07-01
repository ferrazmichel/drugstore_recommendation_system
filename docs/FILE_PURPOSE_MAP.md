# File-by-File Purpose Map

This guide explains what each file does in this repository, organized by layer.
Files marked with ✅ are **fully functional and production-active**. Files marked with 📐 are **architectural scaffolding** (present for extensibility but not currently wired into the live system).

---

## 1) Data Generation & Processing

### `data/generate_synthetic_data.py` ✅
- Generates all synthetic data for the FarmaVida drugstore simulation.
- Creates 67 products across 6 categories (medications, beauty, hygiene, supplements, baby, wellness).
- Creates 3 main persona users + 20 background users with realistic profiles.
- Generates 7,130 interactions (views, clicks, purchases, ratings) with temporal patterns.
- Outputs: `products.csv`, `products.json`, `users.json`, `users_frontend.json`, `interactions.csv`.

### `data/build_copurchase.py` ✅
- Builds co-purchase affinity matrix from interaction/order data.
- Analyzes 540+ orders for product co-occurrence using Jaccard-like scoring.
- Adds 30+ manual drugstore combo rules (fralda→lenço, shampoo→condicionador, whey→creatina, etc.).
- Output: `copurchase_matrix.json` (67 products with top-20 associations each).

### `data/products.csv` ✅
- Flat CSV of all 67 products with features for model training.

### `data/products.json` ✅
- Product catalog in JSON format (used by API for serving responses).

### `data/users.json` ✅
- Full user profiles with feature vectors (used by API for model inference).

### `data/users_frontend.json` ✅
- User display data (name, persona, description) for frontend rendering.

### `data/interactions.csv` ✅
- All user-product interactions with timestamps, types, and ratings.

### `data/copurchase_matrix.json` ✅
- Pre-computed product affinity matrix for cart-based recommendations.

---

## 2) Model Training

### `src/training/train_pipeline.py` ✅
- **Production training pipeline** — standalone Two-Tower model training.
- No Spark/Databricks dependency — runs on local machine with PyTorch.
- Builds user features (32-dim) and product features (24-dim) from CSV/JSON data.
- Trains contrastive in-batch softmax loss with temperature=0.05.
- 30 epochs, Adam optimizer (lr=0.001), ReduceLROnPlateau scheduler.
- Logs all metrics to MLflow (local `./mlruns` directory).
- Outputs: `artifacts/two_tower_model.pt`, `artifacts/model_artifacts.pkl`, `artifacts/model_metadata.json`.

### `src/training/retrain_pipeline.py` ✅
- **Automated retraining pipeline** — triggered by drift detection or schedule.
- Uses same Two-Tower architecture as `train_pipeline.py`.
- Reads training data from SQLite (accumulated interactions from simulation).
- Trains new model versions (v1.0.1, v1.0.2, etc.) and registers them in DB.
- Logs training metrics to remote MLflow (Azure Container Apps).
- Saves model artifacts locally in `artifacts/` directory.
- Includes `PairDataset` class for creating (user, item, label) triples from DB data.
- Called by orchestrator when drift is detected or every 14 simulated days.

### `src/training/train_two_tower.py` 📐
- Original Two-Tower training script (Spark-based, demo/scaffolded).
- Contains training loop, evaluation, FAISS index building functions.
- Not used in current production flow — superseded by `train_pipeline.py`.

### `src/training/train_ranker.py` 📐
- LightGBM ranker training script (scaffolded).
- `prepare_ranking_data` returns None — placeholder for future re-ranking stage.

---

## 3) Model Definitions

### `src/models/two_tower.py` ✅
- Neural retrieval model architecture used in production.
- `TwoTowerConfig`: model configuration dataclass.
- `Tower`: generic MLP with BatchNorm, ReLU, Dropout, L2 normalization.
- `TwoTowerModel`: user tower + item tower + contrastive loss.
- `TwoTowerDataset`: PyTorch Dataset for training pairs.
- Used by both `train_pipeline.py` and `recommendation_api.py`.

### `src/models/ranker.py` 📐
- LightGBM ranking model definition.
- Contains `RecommendationRanker` with train/predict/save/load.
- Not active in current serving pipeline.

---

## 4) Production Serving

### `src/serving/recommendation_api.py` ✅
- **Main production API** — FastAPI application serving all endpoints.
- Loads trained model + artifacts + co-purchase matrix on startup.
- Endpoints:
  - `GET /` → serves SPA frontend (index.html)
  - `GET /health` → model status and stats
  - `GET /api/users` → user list for frontend
  - `GET /api/products` → full product catalog
  - `GET /api/products/{id}` → single product detail
  - `POST /api/recommendations` → user-based Two-Tower model recommendations
  - `POST /api/recommendations/cart` → co-purchase based recommendations from cart items
  - `POST /api/recommendations/hybrid` → blended user model (60%) + cart context (40%)
  - `GET /api/recommendations/{user_id}` → simple GET wrapper for user recs
- Serves static files (CSS, JS) from `frontend/static/`.
- Deployed on Azure Container Apps.

### `src/serving/app.py` 📐
- Original FastAPI serving scaffold with placeholder internals.
- Contains architectural patterns (cold-start, complementary, replenishment routes).
- Not used in production — superseded by `recommendation_api.py`.

### `src/serving/bentoml_service.py` 📐
- BentoML-optimized serving variant with adaptive batching.
- Scaffold for alternative deployment via BentoML.

---

## 5) Frontend

### `frontend/index.html` ✅
- Single-page application (SPA) e-commerce frontend for FarmaVida.
- Pages: Home (hero, personas, user recs, popular), Products (grid, filters, search), Detail (product info, co-purchase recs), Cart (items, summary, cart-based recs).
- Navigation without page reload, responsive design.

### `frontend/static/css/style.css` ✅
- Complete e-commerce styling: product cards, cart layout, recommendation sections, badges, responsive grid.

### `frontend/static/js/app.js` ✅
- Frontend logic: cart management, SPA navigation, recommendation API integration.
- 3 recommendation strategies: home (hybrid), browse (hybrid), cart (co-purchase).
- Cart updates trigger recommendation refresh in real-time.

---

## 6) Trained Artifacts

### `artifacts/two_tower_model.pt` ✅
- Saved PyTorch model state dict (33,024 parameters).
- Architecture: user_dim=32, item_dim=24, embedding_dim=64, hidden=[128,64].

### `artifacts/model_artifacts.pkl` ✅
- Pickle with product embeddings, product IDs, user features dict, product catalog.
- Used by API to compute similarity scores without re-running model forward pass for items.

### `artifacts/model_metadata.json` ✅
- Training metadata: version, timestamp, architecture, training stats, feature dimensions.

---

## 7) ML Monitoring & Operations (MLOps)

### `src/orchestrator/main.py` ✅
- **Main MLOps loop** — coordinates the full monitoring lifecycle.
- Runs continuously: each 15-minute cycle simulates 1 day of e-commerce activity.
- Per-cycle steps: simulate → monitor → MLflow log → alerts → retrain (if needed).
- `MLOpsOrchestrator` class with graceful shutdown (SIGINT/SIGTERM handling).
- Checks retrain triggers: drift-based (immediate) or scheduled (every 14 days).
- Deployed as Azure Container App (no ingress, background worker).

### `src/simulation/engine.py` ✅
- **E-commerce simulation engine** — generates realistic daily interactions.
- 50–200 interactions per simulated day, 0–2 new users, persona-weighted product selection.
- Drift scenarios embedded: `seasonal_beauty` (day 15–30), `fitness_trend` (day 25–45), `cold_season_meds` (day 40–60), `new_user_cohort` (day 20+).
- Groups purchases into orders, generates views/clicks/purchases/ratings.
- Writes interactions directly to SQLite database.

### `src/monitoring/monitoring_pipeline.py` ✅
- **Model performance & drift detection pipeline**.
- Metrics: `hit_rate_10`, `ndcg_10`, `coverage`, `diversity`, `conversion_rate`, `avg_rating`, `total_purchases`.
- Drift detectors:
  - `category_drift` — chi-squared test on category distribution vs. reference.
  - `prediction_drift` — PSI (Population Stability Index) on model score distributions.
  - `concept_drift` — monitors conversion rate change over sliding window.
  - `rating_drift` — Kolmogorov-Smirnov test on rating distributions.
- Thresholds: hit_rate warning <0.15 / critical <0.10; PSI warning >0.15 / critical >0.25.
- Writes all metrics and drift scores to `metric_logs` and `drift_logs` tables.

### `src/monitoring/alert_service.py` ✅
- **Alert notification service** — sends emails when thresholds are breached.
- Supports Azure Communication Services (primary) and SMTP fallback.
- HTML-formatted alert emails with links to MLflow dashboard.
- Logs all alerts to `alert_logs` table regardless of delivery status.
- Recipient: configured via `ALERT_EMAIL_TO` env var.

### `src/database/models.py` ✅
- **SQLAlchemy ORM schema** for all monitoring/operational tables.
- Tables: `products`, `users`, `interactions`, `model_versions`, `metric_logs`, `drift_logs`, `alert_logs`, `shadow_scores`.
- Supports both SQLite (default, for Container Apps) and PostgreSQL backends.
- Connection configured via `DATABASE_URL` environment variable.
- Includes `init_db()`, `reset_db()`, `get_db()` helpers.

### `src/database/seed.py` ✅
- **Database seeder** — migrates CSV/JSON data into SQLite/PostgreSQL.
- Seeds: 67 products, 23 users, 7,130 interactions, initial model version (v1.0.0).
- Idempotent: skips if data already exists.
- Run once at orchestrator startup or manually.

---

## 8) Deployment & Infrastructure

### `Dockerfile.prod` ✅
- Production Docker image for the **recommendation API** (python:3.11-slim).
- Installs dependencies, copies src/data/artifacts/frontend/configs.
- Runs uvicorn on port 8000 with health check.

### `Dockerfile.orchestrator` ✅
- Production Docker image for the **MLOps orchestrator** (python:3.11-slim).
- Copies src/data/artifacts/configs. No ingress needed.
- ENV: DATABASE_URL, MLFLOW_TRACKING_URI, CYCLE_INTERVAL_SECONDS, ALERT_EMAIL_TO.
- Entrypoint: `python -m src.orchestrator.main`.

### `Dockerfile.mlflow` ✅
- Custom MLflow server image based on `ghcr.io/mlflow/mlflow:v2.16.2`.
- Installs `psycopg2-binary`, uses SQLite backend (`/mlflow-data/mlflow.db`).
- Serves MLflow UI + API on port 5000.

### `.dockerignore` ✅
- Excludes .git, tests, docs, mlruns, __pycache__ from Docker context.

### `requirements-prod.txt` ✅
- Production dependencies: torch, numpy, pandas, fastapi, uvicorn, pydantic, PyYAML, sqlalchemy, psycopg2-binary, mlflow, scipy, azure-communication-email.

### `requirements.txt`
- Development/full dependencies (includes mlflow, feast, lightgbm, scipy, etc.).

---

## 9) Grafana Dashboards

### `grafana/dashboards/ml_monitoring.json` ✅
- Pre-configured 9-panel Grafana dashboard for ML monitoring:
  - Hit Rate @10 Over Time (timeseries with thresholds)
  - Coverage & Diversity (dual timeseries)
  - Drift Signals (multi-line by feature)
  - Daily Purchases & Conversion (dual axis)
  - Alerts Timeline (table, last 20)
  - Model Versions (table with metrics)
  - Category Distribution (bar chart)
  - Avg Rating Trend (timeseries)
  - Shadow Scoring Results (champion vs challenger)

### `grafana/provisioning/datasources/postgres.yml` ✅
- Grafana datasource config pointing to the monitoring database.

### `grafana/provisioning/dashboards/default.yml` ✅
- Grafana dashboard provisioning config (auto-loads from `/dashboards`).

---

## 10) Configuration

### `configs/two_tower.yaml`
- Hyperparameters for Two-Tower model (dims, dropout, temperature, training settings).

### `configs/ranker.yaml`
- LightGBM ranker hyperparameters (scaffolded).

### `bentofile.yaml` 📐
- BentoML service configuration (not used in current deployment).

---

## 11) Feature Engineering (Spark-based) 📐

### `src/features/user_features.py`
- PySpark user feature builder (activity, affinity, purchase, prescription, loyalty, replenishment).
- Not used in production — features are computed directly in `train_pipeline.py`.

### `src/features/product_features.py`
- PySpark product feature builder (popularity, ratings, catalog, stock, seasonal, complementary).
- Not used in production — features computed in `train_pipeline.py`.

---

## 12) Feature Store 📐

### `src/feature_store/feature_definitions.py`
- Feast entity/source/feature-view definitions.

### `src/feature_store/client.py`
- Feast client wrapper (online/offline lookups, materialization).

### `src/feature_store/feature_store.yaml`
- Feast project configuration.

---

## 13) Legacy Monitoring (Prometheus-based) 📐

### `src/monitoring/metrics.py`
- Prometheus metric definitions and FastAPI middleware.
- Superseded by `monitoring_pipeline.py` for ML-specific monitoring.

### `src/monitoring/drift_detector.py`
- Original drift detection scaffold (KS test, chi-squared).
- Superseded by `monitoring_pipeline.py` with full integration to DB + alerts.

### `monitoring/prometheus.yml`
- Prometheus scrape configuration.

### `monitoring/alerts.yml`
- Alert rules (high latency, error rate, cold-start ratio).

---

## 14) Experimentation 📐

### `src/experimentation/ab_testing.py`
- A/B testing toolkit: user assignment, Thompson Sampling, significance analysis.

---

## 15) Tests

### `tests/test_features.py`
- Unit tests for Spark feature builders.

### `tests/test_models.py`
- Unit tests for Two-Tower and Ranker models.

### `tests/test_serving.py`
- API endpoint tests (uses original `app.py` scaffold).

### `tests/load/locustfile.py`
- Locust load testing scenarios.

### `tests/load/k6_reference.py`
- k6 reference script template.

---

## 16) Documentation

### `docs/FILE_PURPOSE_MAP.md`
- This file — file-by-file purpose reference.

### `docs/FUNCTION_EXECUTION_MASTER_GUIDE.md`
- Function-level execution flow and trigger guide.

### `docs/TECHNICAL_DEEP_DIVE.md`
- Architecture deep-dive for technical discussions.

### `docs/INTERVIEW_PITCH.md`
- Interview presentation guide.

### `README.md`
- Project overview and setup instructions.

---

## Quick Reference: Production Execution Paths

### Offline (one-time data/training)
```
data/generate_synthetic_data.py  →  data/*.csv, data/*.json
data/build_copurchase.py         →  data/copurchase_matrix.json
src/training/train_pipeline.py   →  artifacts/*.pt, *.pkl, *.json  (MLflow tracked)
```

### Online Serving (continuous)
```
src/serving/recommendation_api.py  ←  artifacts/ + data/ + frontend/
Dockerfile.prod                    →  Azure Container Apps (farmavida-api)
```

### MLOps Monitoring Loop (continuous, 15-min cycles)
```
src/orchestrator/main.py  →  coordinates full cycle:
  ├── src/simulation/engine.py          →  generates daily interactions → SQLite
  ├── src/monitoring/monitoring_pipeline.py  →  metrics + drift detection → SQLite
  ├── MLflow remote logging             →  farmavida_daily_monitoring experiment
  ├── src/monitoring/alert_service.py   →  email alerts if thresholds breached
  └── src/training/retrain_pipeline.py  →  auto-retrain on drift → new model version
```

### Azure Infrastructure
```
farmavida-api          →  Recommendation API (external, port 8000)
farmavida-mlflow       →  MLflow server (external, port 5000)
farmavida-grafana      →  Grafana dashboards (external, port 3000)
farmavida-orchestrator →  MLOps worker (no ingress, runs loop)
farmavida-postgres     →  PostgreSQL 16 (internal, TCP port 5432)
```
