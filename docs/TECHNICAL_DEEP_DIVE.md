# Drugstore Recommendation System — Deep-Dive Technical Documentation

> This document explains **every component, tool, and design decision** in the project.
> Use it as a study guide and interview preparation reference.

---

## Table of Contents

1. [System Overview & Architecture](#1-system-overview--architecture)
2. [The Recommendation Pipeline (Step-by-Step)](#2-the-recommendation-pipeline-step-by-step)
3. [Feature Engineering (PySpark)](#3-feature-engineering-pyspark)
4. [Feature Store (Feast)](#4-feature-store-feast)
5. [Two-Tower Model (PyTorch)](#5-two-tower-model-pytorch)
6. [Ranking Model (LightGBM)](#6-ranking-model-lightgbm)
7. [Model Training & Experiment Tracking (MLflow)](#7-model-training--experiment-tracking-mlflow)
8. [Serving Layer — FastAPI](#8-serving-layer--fastapi)
9. [Optimized Serving — BentoML](#9-optimized-serving--bentoml)
10. [A/B Testing & Experimentation](#10-ab-testing--experimentation)
11. [Monitoring & Observability (Prometheus + Grafana)](#11-monitoring--observability-prometheus--grafana)
12. [Drift Detection (Evidently + scipy)](#12-drift-detection-evidently--scipy)
13. [CI/CD Pipeline (GitHub Actions)](#13-cicd-pipeline-github-actions)
14. [Load & Stress Testing (Locust + k6)](#14-load--stress-testing-locust--k6)
15. [Containerization (Docker)](#15-containerization-docker)
16. [Domain-Specific Design Decisions](#16-domain-specific-design-decisions)
17. [MLOps Production System (Active)](#17-mlops-production-system-active)
18. [Azure Deployment Architecture](#18-azure-deployment-architecture)

---

## 1. System Overview & Architecture

### What does this system do?

When a customer opens the drugstore website, the system answers: **"What products should I show this person right now?"** in under 200ms.

### High-level flow

```
Customer visits site
        │
        ▼
┌─────────────────────┐
│  1. FEATURE STORE   │  ← Fetch pre-computed user & product features (Feast)
│     (online store)  │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  2. CANDIDATE GEN   │  ← Two-Tower model generates user embedding
│     (Two-Tower)     │     FAISS searches 100 nearest products in <5ms
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  3. RE-RANKING      │  ← LightGBM scores 100 candidates with richer features
│     (LightGBM)      │     Cross-features, context, business rules
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  4. POST-PROCESSING │  ← Business rules: stock check, prescription filter,
│     (Business Rules)│     category diversity, margin boost
└────────┬────────────┘
         │
         ▼
    Top-10 Products
    shown to user
```

### Why two stages (retrieval + ranking)?

- **Retrieval** (Two-Tower): Fast but approximate. Scans millions of products in milliseconds using ANN (Approximate Nearest Neighbor). Can't use complex features.
- **Ranking** (LightGBM): Slow but precise. Only scores ~100 candidates but uses rich cross-features, context, and business signals.

This is the **industry-standard pattern** used by YouTube, TikTok, Amazon, Netflix, etc.

---

## 2. The Recommendation Pipeline (Step-by-Step)

Here's exactly what happens when a user requests recommendations:

| Step | Component | Latency Target | What happens |
|------|-----------|---------------|--------------|
| 1 | FastAPI receives request | <1ms | Parse JSON, validate with Pydantic |
| 2 | Feature Store lookup | <5ms | Fetch user features from Feast online store (Redis/SQLite) |
| 3 | User Tower forward pass | <5ms | Run user features through neural network → 128-dim embedding |
| 4 | FAISS ANN search | <5ms | Search pre-built index of all product embeddings → 100 candidates |
| 5 | Feature enrichment | <10ms | Join candidates with product features + compute cross-features |
| 6 | LightGBM scoring | <10ms | Score all 100 candidates → ranking scores |
| 7 | Post-processing | <2ms | Filter stock, prescriptions; enforce diversity; sort by score |
| 8 | Return response | <1ms | Serialize top-10 as JSON |
| **Total** | | **<40ms** | |

---

## 3. Feature Engineering (PySpark)

**File:** `src/features/user_features.py`, `src/features/product_features.py`

### What is it?

Feature engineering transforms raw data (purchase logs, clicks, product catalog) into numerical signals that ML models can learn from. We use PySpark because it handles billions of rows across a distributed cluster.

### Why PySpark?

| Alternative | Why not |
|-------------|---------|
| Pandas | Crashes on datasets > RAM. No parallelism. |
| SQL | Hard to express complex window functions and joins. |
| Polars | Good but no native Databricks integration. |
| **PySpark** ✓ | Scales to TB, runs on Databricks, Spark-native transformations. |

### User Features (what we compute per customer)

| Feature | How it's computed | Why it matters |
|---------|-------------------|----------------|
| `user_frequency_30d` | COUNT interactions in last 30 days | Active users get different recommendations than dormant ones |
| `user_recency_days` | Days since last interaction | Fresh users are more engaged |
| `user_activity_score` | Exponentially weighted sum (decay=0.95) | Recent actions matter more than old ones |
| `user_avg_order_value` | AVG(order_total) in 30 days | Price sensitivity indicator |
| `user_prescription_ratio` | % of purchases that are prescription | Medical vs lifestyle shopper segmentation |
| `user_brand_loyalty_score` | Herfindahl index of brand purchases | Concentrated = loyal to brands; spread = open to new brands |
| `user_category_affinity` | Normalized interaction count per category | Shows what categories the user prefers |
| `user_avg_repurchase_cycle_days` | Avg days between repeat purchases | Predicts when user needs to re-buy |

#### What is the Herfindahl Index?

It measures concentration. If a user buys 100% from one brand, HHI = 1.0. If equally spread across 10 brands, HHI = 0.1. Formula: $HHI = \sum_{i=1}^{n} s_i^2$ where $s_i$ is brand share.

### Product Features (what we compute per product)

| Feature | How it's computed | Why it matters |
|---------|-------------------|----------------|
| `product_popularity_score` | log1p(interaction_count) in 30d | Popular products are safer recommendations |
| `product_trending_score` | (recent_7d - previous_7d) / previous_7d | Catches trending products early |
| `product_avg_rating` | Bayesian average (smoothed) | Products with few reviews don't dominate |
| `product_seasonal_relevance` | Monthly sales distribution | Sunscreen scores high in summer, cold meds in winter |
| `complementary_score` | Co-purchase frequency | Shampoo + conditioner bought together → suggest one when other is in cart |

#### What is Bayesian Smoothing for ratings?

A product with 1 review of 5.0 isn't better than a product with 500 reviews averaging 4.5. Bayesian smoothing pulls products with few reviews toward the global average:

$$\text{smoothed\_rating} = \frac{n \cdot \bar{x} + m \cdot \mu}{n + m}$$

Where $n$ = review count, $\bar{x}$ = product average, $m$ = minimum reviews threshold (10), $\mu$ = global average.

---

## 4. Feature Store (Feast)

**Files:** `src/feature_store/feature_definitions.py`, `src/feature_store/client.py`

### What is a Feature Store?

A Feature Store is a centralized system that stores, manages, and serves ML features. It solves the **training-serving skew** problem.

### The Problem it Solves

```
WITHOUT Feature Store:
  Training: features computed in Spark SQL → Pandas → model trains
  Serving:  features re-computed in Python → different logic → DIFFERENT VALUES
  Result:   Model trained on feature X=5.2, but sees X=5.7 in production → bad predictions

WITH Feature Store (Feast):
  Training: Feast.get_historical_features() → exact values at each timestamp
  Serving:  Feast.get_online_features() → same computation, materialized for speed
  Result:   Model sees consistent features everywhere
```

### Key Concepts

| Concept | What it is | In our project |
|---------|-----------|----------------|
| **Entity** | The "thing" features belong to | `customer` (user_id), `product` (product_id) |
| **Feature View** | A group of related features | `customer_activity_features`, `product_features` |
| **Online Store** | Low-latency key-value store | SQLite locally, Redis in production — sub-ms lookups |
| **Offline Store** | Historical feature warehouse | Parquet files locally, Databricks/BigQuery in production |
| **Materialization** | Copying offline → online | Scheduled job pushes latest features to the online store |
| **Point-in-time join** | Join features as they were at event time | Prevents data leakage during training |
| **Push source** | Real-time feature update channel | After purchase event, push updated user features immediately |
| **Feature Service** | Bundle of feature views | `recommendation_features` bundles all views needed for serving |
| **On-demand Feature View** | Computed at request time | Cross-features that depend on both user AND product |

### Why Feast specifically?

| Feature Store | Pros | Cons |
|--------------|------|------|
| Feast ✓ | Open-source, lightweight, Python-native, easy local dev | No built-in transformation engine |
| Tecton | Enterprise-grade, streaming, managed | Expensive, vendor lock-in |
| Databricks Feature Store | Native Databricks integration | Tied to Databricks ecosystem |
| Hopsworks | Full MLOps platform | Heavy, complex setup |

---

## 5. Two-Tower Model (PyTorch)

**File:** `src/models/two_tower.py`

### What is a Two-Tower Model?

Two independent neural networks that learn to map users and products into the **same embedding space**. If a user embedding is "close" to a product embedding, that product is relevant for that user.

### Architecture

```
User Features [N dims]          Product Features [M dims]
        │                               │
        ▼                               ▼
┌───────────────┐               ┌───────────────┐
│  Linear(N→256)│               │  Linear(M→256)│
│  BatchNorm    │               │  BatchNorm    │
│  ReLU         │               │  ReLU         │
│  Dropout(0.2) │               │  Dropout(0.2) │
├───────────────┤               ├───────────────┤
│  Linear(256→128)              │  Linear(256→128)
│  BatchNorm    │               │  BatchNorm    │
│  ReLU         │               │  ReLU         │
│  Dropout(0.2) │               │  Dropout(0.2) │
├───────────────┤               ├───────────────┤
│  Linear(128→128)              │  Linear(128→128)
│  L2 Normalize │               │  L2 Normalize │
└───────┬───────┘               └───────┬───────┘
        │                               │
        ▼                               ▼
  User Embedding                  Product Embedding
     [128 dims]                      [128 dims]
```

### Key Concepts

| Component | What it does | Why |
|-----------|-------------|-----|
| **BatchNorm** | Normalizes layer inputs to zero mean, unit variance | Stabilizes training, allows higher learning rates |
| **ReLU** | Activation function: max(0, x) | Introduces non-linearity (without it, the network is just matrix multiplication) |
| **Dropout(0.2)** | Randomly zeros 20% of neurons during training | Prevents overfitting — forces the network to not rely on any single neuron |
| **L2 Normalize** | Scales embedding to unit length (norm=1) | Enables cosine similarity — dot product = cosine when vectors are normalized |
| **Temperature (0.05)** | Scales similarity scores: sim/temperature | Lower temperature = sharper probability distribution = model is more "confident" |

### Loss Function: In-Batch Softmax Contrastive Loss

For each user-product positive pair in the batch, all other products in the batch serve as negatives. The model learns to push the user embedding closer to their purchased product and away from all other products.

$$\mathcal{L} = -\log \frac{\exp(\text{sim}(u_i, p_i) / \tau)}{\sum_{j=1}^{B} \exp(\text{sim}(u_i, p_j) / \tau)}$$

Where $u_i$ = user embedding, $p_i$ = positive product, $B$ = batch size, $\tau$ = temperature.

### Why not just use collaborative filtering?

| Approach | Pros | Cons |
|----------|------|------|
| Matrix Factorization | Simple, fast | Can't use side features, cold-start problem |
| **Two-Tower** ✓ | Uses features, handles cold-start, pre-computable embeddings | More complex, needs more data |
| Cross-network (DCN) | Best accuracy | Can't pre-compute — too slow for retrieval |

### FAISS ANN Index

After training, we pre-compute embeddings for ALL products and build a FAISS index. At serving time, we compute only the user embedding and search the index.

| Index type | Speed | Accuracy | Memory | When to use |
|-----------|-------|----------|--------|-------------|
| `IndexFlatIP` | Slow (exact) | 100% | High | < 100K products |
| **`IndexIVFFlat`** ✓ | Fast | ~98% | Medium | 100K - 10M products |
| `IndexIVFPQ` | Fastest | ~95% | Low | > 10M products |

We use `IndexIVFFlat` with 256 clusters (`nlist=256`). At query time, it only searches the nearest clusters instead of all products.

---

## 6. Ranking Model (LightGBM)

**File:** `src/models/ranker.py`

### What is LightGBM?

LightGBM is a gradient boosting framework that builds an ensemble of decision trees. Each tree corrects the errors of the previous ones. It's the industry standard for ranking.

### Why LambdaMART (not classification)?

| Approach | Loss function | What it optimizes |
|----------|--------------|-------------------|
| Binary classification | Binary cross-entropy | "Is this product relevant? Yes/No" |
| Regression | MSE | "What's the predicted rating?" |
| **LambdaMART** ✓ | Lambda (pairwise) | "Which product should rank HIGHER?" → optimizes NDCG directly |

LambdaMART learns that getting the order right matters more than predicting exact scores. It directly optimizes NDCG (Normalized Discounted Cumulative Gain), which is the standard ranking metric.

### NDCG — The Ranking Metric

$$NDCG@k = \frac{DCG@k}{IDCG@k} = \frac{\sum_{i=1}^{k} \frac{2^{rel_i} - 1}{\log_2(i+1)}}{\text{ideal DCG}}$$

- Score of 1.0 = perfect ranking
- Penalizes relevant items appearing lower in the list
- We evaluate at k=5, 10, 20 (matching UI carousels)

### Feature Columns (what the ranker sees)

The ranker uses 23 features organized in 5 groups:

| Group | Features | Why |
|-------|----------|-----|
| **Two-Tower** | `two_tower_score` | Baseline relevance from retrieval model |
| **User** | activity, order value, recency, frequency, prescription ratio, brand loyalty | User profile signals |
| **Product** | popularity, rating, price tier, margin, trending, stock, prescription flag | Product quality signals |
| **Cross** | category affinity match, price sensitivity match, brand preference match, complementary, replenishment | User×Product interaction signals |
| **Context** | hour, day, weekend, seasonal relevance, historical CTR, conversion, add-to-cart | When/where/how context |

### Replenishment Score

Drugstore-specific: predicts when a customer needs to re-buy a product based on their purchase cycle.

$$\text{score} = \exp\left(-\frac{1}{2}\left(\frac{d - \mu}{0.3\mu}\right)^2\right)$$

Where $d$ = days since last purchase, $\mu$ = average repurchase cycle. Peaks at 1.0 when $d = \mu$.

---

## 7. Model Training & Experiment Tracking (MLflow)

**Files:** `src/training/train_two_tower.py`, `src/training/train_ranker.py`

### What is MLflow?

MLflow is an open-source platform for managing the ML lifecycle: experiment tracking, model versioning, and deployment.

### What it tracks for us

| What | Where | Why |
|------|-------|-----|
| Hyperparameters | `mlflow.log_params()` | Compare different training runs |
| Metrics per epoch | `mlflow.log_metrics()` | loss, recall@K, NDCG@K over time |
| Model artifacts | `mlflow.pytorch.log_model()` | Versioned model binaries |
| Feature importance | `mlflow.log_artifact()` | Interpretability |
| Training config | Logged as params | Reproducibility |

### Model Registry

MLflow Model Registry manages model lifecycle stages:

```
None → Staging → Production → Archived
```

The retraining pipeline (GitHub Actions) trains a new model, compares metrics against the current production model, and only promotes it if metrics improve.

### Training Pipeline

**Two-Tower:**
1. Load features from Databricks/feature store
2. Create positive pairs (user, product they purchased)
3. Train with in-batch negatives for 50 epochs
4. Early stopping if validation loss doesn't improve for 5 epochs
5. Build FAISS index with final product embeddings
6. Log everything to MLflow

**Ranker:**
1. Generate candidate pairs from Two-Tower scores
2. Join all features (user, product, cross, context)
3. Train LambdaMART with early stopping
4. Evaluate NDCG@5/10/20
5. Log feature importance chart

---

## 8. Serving Layer — FastAPI

**File:** `src/serving/app.py`

### What is FastAPI?

A modern Python web framework for building APIs. It's async, automatically generates OpenAPI docs, and uses Pydantic for data validation.

### Why FastAPI?

| Framework | Speed | Validation | Async | Docs | ML-friendly |
|-----------|-------|-----------|-------|------|-------------|
| Flask | Slow | Manual | No | No | ✓ |
| Django REST | Medium | DRF serializers | Limited | Yes | Partial |
| **FastAPI** ✓ | Fast | Pydantic (automatic) | Yes | Auto-generated | ✓ |

### Endpoints

| Endpoint | Method | Purpose | Latency target |
|----------|--------|---------|---------------|
| `/health` | GET | Load balancer health check | <10ms |
| `/recommendations` | POST | Main personalized recommendations | <200ms |
| `/recommendations/complementary` | POST | "Bought X, also try Y" | <100ms |
| `/recommendations/replenishment` | POST | "Time to re-buy these" | <100ms |
| `/metrics` | GET | Prometheus metrics scraping | <5ms |

### Request/Response validation (Pydantic)

Pydantic validates every request automatically. Invalid data returns a 422 error with details. This prevents malformed requests from reaching model code.

```python
class RecommendationRequest(BaseModel):
    user_id: str                           # Required
    num_recommendations: int = Field(ge=1, le=50)  # 1-50 only
    exclude_prescription: bool = False     # Drugstore-specific filter
    category_filter: Optional[str] = None  # Optional category restriction
```

### Cold-Start Handling

New users with no history get popularity-based recommendations instead of personalized ones. The system detects cold-start by checking if user features exist in the feature store.

---

## 9. Optimized Serving — BentoML

**File:** `src/serving/bentoml_service.py`, `bentofile.yaml`

### What is BentoML?

A framework for serving ML models in production with performance optimizations that plain FastAPI doesn't provide.

### Why BentoML over plain FastAPI?

| Feature | FastAPI | BentoML |
|---------|---------|---------|
| Request handling | One request → one forward pass | Adaptive batching: combines N requests → one forward pass |
| Model optimization | You load PyTorch model directly | TorchScript compilation, ONNX export |
| GPU utilization | Often <30% (small batches) | 80%+ (larger batches from combining requests) |
| Scaling | Manual worker config | Auto-scaling runners with resource allocation |

### Adaptive Batching (the key concept)

Without batching: 50 concurrent users → 50 separate GPU forward passes → GPU underutilized.

With BentoML batching:
```
Request 1 (user_a) ──┐
Request 2 (user_b) ──┼── Batched → Single GPU forward pass (batch_size=50) → Split results
Request 3 (user_c) ──┤
...                   │
Request 50 (user_z) ──┘
```

Configuration:
- `max_batch_size: 64` — Combine up to 64 requests
- `max_latency_ms: 20` — Wait max 20ms for more requests before processing

### TorchScript

BentoML converts the PyTorch model to TorchScript, which:
- Removes Python GIL overhead
- Enables graph-level optimizations (operator fusion)
- Can run in C++ runtime (no Python needed)

---

## 10. A/B Testing & Experimentation

**File:** `src/experimentation/ab_testing.py`

### What is A/B Testing?

Showing different versions of the system to different users and measuring which performs better with statistical rigor.

### Components

#### 1. Experiment Assigner (Deterministic Hashing)

```python
hash = MD5(experiment_id + user_id) → bucket [0, 1)
if bucket < 0.5: variant = "control"
else: variant = "treatment"
```

**Why deterministic?** Same user always sees the same variant. If they refresh the page, they still see the same version. This is critical for valid experiments.

#### 2. Thompson Sampling (Multi-Armed Bandit)

Instead of fixed 50/50 splits, the bandit dynamically allocates more traffic to the winning variant:

| Round | Control wins | Treatment wins | Traffic allocation |
|-------|-------------|----------------|-------------------|
| 1 | 50 | 50 | 50% / 50% |
| 100 | 400 | 600 | 40% / 60% |
| 500 | 1800 | 3200 | 30% / 70% |

Uses Beta distribution: $\text{sample} \sim \text{Beta}(\alpha, \beta)$ where $\alpha$ = successes + 1, $\beta$ = failures + 1.

**When to use bandit vs A/B:**
- A/B test: When you need clean statistical significance (model comparison)
- Bandit: When you want to minimize regret during the experiment (UI layout testing)

#### 3. Statistical Analysis

| Method | When to use | What it tests |
|--------|------------|---------------|
| **Proportions z-test** | Binary metrics (CTR, conversion rate) | Is conversion rate different between A and B? |
| **Welch's t-test** | Continuous metrics (revenue, session length) | Is average revenue different between A and B? |
| **Bootstrap CI** | Any metric, non-parametric | Confidence interval without distribution assumptions |
| **Sequential testing** | When you want to peek at results early | Alpha-spending prevents inflating false positive rate |

#### 4. Sample Size Calculator

Before running an experiment, calculate how many users you need:

$$n = \frac{(z_{\alpha/2} + z_\beta)^2 \cdot (p_1(1-p_1) + p_2(1-p_2))}{(p_2 - p_1)^2}$$

Example: baseline conversion = 3%, MDE = 2% relative lift → need ~25,000 users per variant.

#### Pre-configured Experiments

The project includes three ready-to-run experiments:
1. **Model V2 vs V1** — Tests new Two-Tower model with seasonal features
2. **Replenishment Nudge Position** — Tests where to show "time to re-buy" suggestions
3. **Category Diversity** — Tests different levels of diversity in recommendations

---

## 11. Monitoring & Observability (Prometheus + Grafana)

**File:** `src/monitoring/metrics.py`, `monitoring/prometheus.yml`, `monitoring/alerts.yml`

### What is Prometheus?

A time-series database that scrapes metrics from your service every 15 seconds and stores them. You query it with PromQL.

### What is Grafana?

A visualization platform that connects to Prometheus and shows dashboards with charts, gauges, and alerts.

### How they work together

```
FastAPI app                Prometheus              Grafana
    │                          │                      │
    │ ← GET /metrics (every 15s)                      │
    │──────────────────────────▶│                      │
    │  Returns metric values    │                      │
    │                           │ ← PromQL queries     │
    │                           │──────────────────────▶│
    │                           │  Returns time series  │ → Dashboard
    │                           │                       │ → Alerts (Slack, PagerDuty)
```

### Metrics we track

| Metric | Type | What it measures |
|--------|------|-----------------|
| `recommendation_requests_total` | Counter | Total requests by endpoint and status code |
| `recommendation_request_duration_seconds` | Histogram | Latency distribution (P50, P95, P99) |
| `recommendation_requests_in_progress` | Gauge | Current concurrent requests |
| `model_inference_duration_seconds` | Histogram | Model-only latency (user_tower, ann_search, ranker) |
| `feature_store_fetch_duration_seconds` | Histogram | Feast online store latency |
| `feature_cache_operations_total` | Counter | Cache hit vs miss rate |
| `recommendations_served_total` | Counter | By type (personalized, cold_start, complementary, replenishment) |
| `cold_start_users_total` | Counter | New users without history |
| `recommendation_score_distribution` | Histogram | Distribution of model scores |
| `ann_index_size_items` | Gauge | Number of products in FAISS index |

### Prometheus Metric Types

| Type | Behavior | Example |
|------|----------|---------|
| **Counter** | Only goes up | Total requests, total errors |
| **Gauge** | Goes up and down | Current active connections, queue size |
| **Histogram** | Counts values in buckets | Latency distribution (how many requests < 10ms, < 50ms, etc.) |
| **Summary** | Like histogram but calculates quantiles client-side | P99 latency (less common) |

### Key PromQL Queries (for Grafana dashboards)

| Dashboard panel | PromQL query |
|----------------|--------------|
| Request rate | `rate(recommendation_requests_total[5m])` |
| P99 latency | `histogram_quantile(0.99, rate(recommendation_request_duration_seconds_bucket[5m]))` |
| Error rate | `rate(recommendation_requests_total{status_code=~"5.."}[5m]) / rate(recommendation_requests_total[5m])` |
| Throughput | `sum(rate(recommendation_requests_total[1m]))` |
| Cache hit rate | `rate(feature_cache_operations_total{result="hit"}[5m]) / rate(feature_cache_operations_total[5m])` |

### Alerting Rules

| Alert | Condition | Severity |
|-------|-----------|----------|
| HighP99Latency | P99 > 500ms for 5min | Warning |
| CriticalLatency | P99 > 2s for 2min | Critical |
| HighErrorRate | Error rate > 5% for 3min | Critical |
| LowThroughput | < 1 req/sec for 10min | Warning |
| HighColdStartRatio | > 30% cold-start for 5min | Warning (feature store may be down) |

### The PrometheusMiddleware

The middleware automatically instruments every FastAPI endpoint — you don't need to add timing code to each handler. It wraps every request and records latency + status code.

---

## 12. Drift Detection (Evidently + scipy)

**File:** `src/monitoring/drift_detector.py`

### What is Data Drift?

When the statistical distribution of your input data changes compared to training data. This makes model predictions unreliable.

**Example:** You trained on summer data → users mostly buy sunscreen. In winter, users buy cold medicine. The model's "sunscreen = popular" assumption is now wrong.

### Detection Methods

| Method | For | How it works |
|--------|-----|-------------|
| **KS-test** (Kolmogorov-Smirnov) | Continuous features | Measures max distance between two cumulative distribution functions. p-value < 0.05 = drift |
| **Chi-squared test** | Categorical features | Tests if category distributions differ. Used for product category distribution |
| **Performance monitoring** | Online metrics | Tracks CTR, conversion rate over time. Alert if drops > 10% |

### Catalog Monitor (drugstore-specific)

Drugstore catalogs change frequently (new products, discontinued items, stock-outs). The `CatalogMonitor` detects:
- New products without embeddings → they can't be recommended
- Discontinued products still in the index → wasted candidates
- Coverage below 95% → triggers re-indexing

---

## 13. CI/CD Pipeline (GitHub Actions)

**Files:** `.github/workflows/ml_pipeline.yml`, `.github/workflows/retrain.yml`

### What is CI/CD?

**CI** (Continuous Integration): Automatically test every code change.
**CD** (Continuous Deployment): Automatically deploy code that passes tests.

### Pipeline 1: `ml_pipeline.yml` (on every push/PR)

```
Push to GitHub
      │
      ▼
┌─────────────┐    ┌───────────────────┐    ┌──────────────┐
│  Stage 1:   │───▶│    Stage 2:       │───▶│   Stage 3:   │
│  Test       │    │  Validate (PR)    │    │   Build      │
│  - ruff lint│    │  - Config check   │    │   - Docker   │
│  - mypy     │    │  - Model smoke    │    │   - Push to  │
│  - pytest   │    │    test           │    │     registry │
└─────────────┘    └───────────────────┘    └──────┬───────┘
                                                   │
                                                   ▼
                   ┌───────────────────┐    ┌──────────────┐
                   │    Stage 5:       │◀───│   Stage 4:   │
                   │  Deploy Prod      │    │   Deploy     │
                   │  (manual approve) │    │   Staging    │
                   │  - Canary deploy  │    │   - Smoke    │
                   │  - Monitor 5min   │    │     tests    │
                   │  - Full rollout   │    └──────────────┘
                   └───────────────────┘
```

### Pipeline 2: `retrain.yml` (weekly or manual)

```
Schedule (Sunday 2am) or Manual Trigger
      │
      ▼
  Train Model(s)
      │
      ▼
  Quality Gate: new metrics > old metrics * 0.99?
      │                    │
     YES                  NO
      │                    │
      ▼                    ▼
  Register model      Stop (don't deploy
  to MLflow           a worse model)
      │
      ▼
  Trigger deploy pipeline
```

### Key CI/CD Concepts

| Concept | What it means | Our implementation |
|---------|--------------|-------------------|
| **Canary deployment** | Deploy to 5% of traffic first, monitor, then expand | Stage 5: monitor canary for 5 minutes |
| **Quality gate** | Only deploy if metrics are good enough | Retraining only promotes if recall improves |
| **Environment protection** | Require human approval for production | GitHub environment: `production` needs manual approval |
| **Smoke test** | Quick test that the service responds | Hit `/health` endpoint after deploy |

---

## 14. Load & Stress Testing (Locust + k6)

**File:** `tests/load/locustfile.py`, `tests/load/k6_reference.py`

### What is Load Testing?

Simulating many concurrent users to test how the system behaves under real traffic. Critical for ML services because model inference is expensive.

### Locust vs k6

| Tool | Language | Best for | Our usage |
|------|----------|----------|-----------|
| **Locust** ✓ | Python | Complex scenarios, Python teams | Main load testing tool |
| **k6** | JavaScript | Very high load, CI/CD integration | Reference script for peak load testing |

### Test Scenarios

| Scenario | Traffic % | Simulates |
|----------|-----------|-----------|
| Personalized recommendations | 60% | User browsing homepage |
| Complementary recommendations | 15% | User adding item to cart |
| Replenishment recommendations | 10% | Returning user check |
| Health checks | 15% | Load balancer probes |

### SLA Thresholds (fail/pass criteria)

| Endpoint | P95 latency | P99 latency | Error rate |
|----------|-------------|-------------|------------|
| `/recommendations` | < 200ms | < 500ms | < 1% |
| `/recommendations/complementary` | < 100ms | < 250ms | < 1% |
| `/health` | < 10ms | < 50ms | < 0.1% |

### Burst Testing

The `HighLoadUser` class simulates flash-sale traffic (10x normal load) with 0.1-0.5s between requests instead of the normal 1-5s. This reveals breaking points.

### CI/CD Integration

The `check_sla` listener runs after the test and exits with code 1 if any SLA threshold is violated. This can gate deployments:

```yaml
# In GitHub Actions:
- name: Run load tests
  run: locust -f tests/load/locustfile.py --headless -u 100 -r 10 --run-time 5m
```

---

## 15. Containerization (Docker)

**Files:** `Dockerfile.prod`, `Dockerfile.mlflow`, `Dockerfile.orchestrator`

### What is Docker?

Docker packages the application and all its dependencies into a container that runs identically on any machine.

### Our Dockerfiles

**`Dockerfile.prod`** — Production API server:
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ ./src/
COPY configs/ ./configs/
COPY static/ ./static/
EXPOSE 8000
CMD ["uvicorn", "src.serving.recommendation_api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
```

**`Dockerfile.mlflow`** — MLflow tracking server:
```dockerfile
FROM python:3.11-slim
RUN pip install mlflow==2.16.2
WORKDIR /app
RUN mkdir -p /app/mlruns /app/mlartifacts
EXPOSE 5000
ENTRYPOINT ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", \
            "--backend-store-uri", "sqlite:///app/mlflow.db", \
            "--default-artifact-root", "/app/mlartifacts"]
```

**`Dockerfile.orchestrator`** — Background MLOps worker:
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements-orchestrator.txt .
RUN pip install --no-cache-dir -r requirements-orchestrator.txt
COPY src/ ./src/
COPY data/ ./data/
CMD ["python", "-m", "src.orchestrator.main"]
```

4 Uvicorn workers in the API = 4 parallel request handlers. The orchestrator runs a single process in an infinite loop.

---

## 16. Domain-Specific Design Decisions

### Why this architecture is good for a drugstore

| Drugstore need | How we solve it |
|---------------|-----------------|
| Products go out of stock frequently | `product_stock_level` feature + post-processing filter |
| Prescription vs OTC matters | `product_is_prescription` flag + `exclude_prescription` API filter |
| Customers buy the same products regularly | Replenishment score + dedicated `/replenishment` endpoint |
| Products are often complementary | Co-purchase matrix + `/complementary` endpoint |
| Seasonal demand (allergy, cold/flu) | `product_seasonal_relevance` feature |
| Price sensitivity varies by customer | Price sensitivity match cross-feature |
| Brand loyalty is common in pharma | Herfindahl brand loyalty score |
| Margin optimization for business | `product_margin_tier` as ranker feature |
| New products constantly added | Catalog health monitor + automated re-indexing alerts |

---

*This document covers every component in the project. Use it as a reference for studying and interview preparation.*

---

## 17. MLOps Production System (Active)

**Files:** `src/orchestrator/main.py`, `src/simulation/engine.py`, `src/monitoring/monitoring_pipeline.py`, `src/training/retrain_pipeline.py`, `src/database/models.py`

### What is this?

A **complete, autonomous ML monitoring and retraining system** running in production on Azure. Unlike the scaffolded components in earlier sections (Prometheus, Feast, CI/CD), this system is fully deployed and actively running 24/7.

### How it differs from the scaffolded components

| Aspect | Scaffolded (Sections 11-13) | Active MLOps (This section) |
|--------|---------------------------|----------------------------|
| Status | Code exists, not wired | **Running in production** |
| Monitoring | Prometheus metrics (request-level) | ML metrics (model quality, drift, business) |
| Drift detection | KS-test scaffold | 4 statistical tests running every cycle |
| Retraining | CI/CD conceptual | Automatic, drift-triggered, produces versioned models |
| Where it runs | Nowhere (needs infrastructure) | Azure Container App (background worker) |

### Architecture

```
┌─────────────────────────────────────────────────────────────┐
│               MLOps Orchestrator (15-min cycles)            │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐ │
│  │  Simulation  │───▶│  Monitoring  │───▶│  Retraining  │ │
│  │   Engine     │    │   Pipeline   │    │   Pipeline   │ │
│  │              │    │              │    │   (if drift)  │ │
│  │ 50-200 inter │    │ 4 drift tests│    │              │ │
│  │ per cycle    │    │ 6+ metrics   │    │ 30 epochs    │ │
│  └──────────────┘    └──────────────┘    │ auto-version │ │
│         │                   │             └──────────────┘ │
│         ▼                   ▼                    │         │
│  ┌──────────────────────────────────────────────────────┐ │
│  │              SQLite Database (8 tables)                │ │
│  │  interactions | metrics | drift_logs | model_versions │ │
│  └──────────────────────────────────────────────────────┘ │
│         │                   │                    │         │
│         ▼                   ▼                    ▼         │
│  ┌──────────────────────────────────────────────────────┐ │
│  │              MLflow (Remote Server)                    │ │
│  │  farmavida_daily_monitoring | farmavida_retraining    │ │
│  └──────────────────────────────────────────────────────┘ │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### Simulation Engine — Realistic E-commerce Data Generation

The simulation engine generates realistic interaction patterns that include intentional drift scenarios:

| Drift Scenario | Days Active | What Changes | Why |
|---------------|-------------|--------------|-----|
| `seasonal_beauty` | 15–30 | Beauty products ×3 weight | Tests category distribution shift |
| `fitness_trend` | 25–45 | Supplements ×2.5 weight | Tests gradual concept drift |
| `cold_season_meds` | 40–60 | Medications ×2 weight | Tests prediction distribution change |
| `new_user_cohort` | 20+ | 2–4 extra new users/cycle | Tests user behavior shift |

This is critical because **you can't test drift detection without actual drift**. The scenarios create statistically detectable shifts that the monitoring pipeline must catch.

### Drift Detection — Four Statistical Tests

| Detector | Test | What it monitors | Alert threshold |
|----------|------|------------------|-----------------|
| Category drift | Chi-squared (χ²) | Product category distribution vs. reference | p-value < 0.05 |
| Prediction drift | PSI (Population Stability Index) | Model score distribution | PSI > 0.25 (critical), > 0.15 (warning) |
| Concept drift | Conversion monitoring | 3-day rolling conversion vs. baseline | Drop > 30% |
| Rating drift | KS-test (Kolmogorov-Smirnov) | Rating value distribution | p-value < 0.01 |

**Alert escalation:** When ≥2 detectors fire simultaneously → `retrain_trigger` alert → automatic retraining.

### PSI (Population Stability Index)

$$PSI = \sum_{i=1}^{k} (p_i - q_i) \cdot \ln\left(\frac{p_i}{q_i}\right)$$

Where $p_i$ and $q_i$ are the proportions in bin $i$ for new and reference distributions.

| PSI Value | Interpretation |
|-----------|---------------|
| < 0.10 | No significant change |
| 0.10 – 0.25 | Moderate shift (warning) |
| > 0.25 | Significant shift (action required) |

### Automatic Retraining Pipeline

When triggered (by drift or schedule), the pipeline:

1. **Prepares data** from all accumulated interactions (positive pairs from purchases + high ratings)
2. **Trains a new Two-Tower model** (32-dim user, 24-dim product, 64-dim embedding, [128,64] hidden)
3. **Evaluates** against validation set (hit_rate@10, NDCG@10, coverage)
4. **Versions** the model (v1.0.N+1) and registers in DB
5. **Logs** everything to MLflow (farmavida_retraining experiment)

Model versioning follows semantic: `v1.0.{patch}` where patch auto-increments. Shadow scoring is available for champion/challenger comparison.

### Key Technical Decisions

| Decision | Why |
|----------|-----|
| SQLite over PostgreSQL | Azure Container Apps don't support TCP connectivity between containers reliably |
| 15-min cycles (not real-time) | Batch processing gives stable statistical windows; real-time drift detection is noisy |
| 4 drift tests (not 1) | Different drift types need different tests; ensemble approach reduces false positives |
| Auto-retrain (not manual) | Demonstrates closed-loop MLOps; human-in-the-loop via alert emails |
| Simulation (not real users) | Portfolio project — simulated data allows demonstrating full MLOps without real traffic |

---

## 18. Azure Deployment Architecture

### Container Apps Setup

| Container App | Ingress | Port | Purpose |
|--------------|---------|------|---------|
| `farmavida-api` | External | 8000 | FastAPI + Two-Tower Model + Frontend SPA |
| `farmavida-mlflow` | External | 5000 | MLflow Tracking Server (SQLite backend) |
| `farmavida-grafana` | External | 3000 | Grafana 11.1 with 9 ML monitoring panels |
| `farmavida-postgres` | Internal (TCP) | 5432 | PostgreSQL (available but not actively used) |
| `farmavida-orchestrator` | None | — | Background MLOps worker (15-min cycles) |

### Docker Images (3 Dockerfiles)

| Dockerfile | Image | What it builds |
|-----------|-------|---------------|
| `Dockerfile.prod` | `farmavida-api:v3` | FastAPI production server with model artifacts |
| `Dockerfile.mlflow` | `farmavida-mlflow:v3` | Custom MLflow server with SQLite + proper ENTRYPOINT |
| `Dockerfile.orchestrator` | `farmavida-orchestrator:v2` | MLOps worker with all pipeline dependencies |

### Infrastructure

- **Resource Group:** `rg-farmavida`
- **Container Environment:** `farmavida-env` (East US 2)
- **Container Registry:** `farmavidacr.azurecr.io` (Basic SKU, admin enabled)
- **Grafana Dashboard:** 9 panels (hit_rate, coverage, diversity, drift scores, alerts timeline, model versions, conversion)

### Deployment Commands

```bash
# Build and push API
az acr build --registry farmavidacr --image farmavida-api:v3 --file Dockerfile.prod .

# Build and push MLflow
az acr build --registry farmavidacr --image farmavida-mlflow:v3 --file Dockerfile.mlflow .

# Build and push Orchestrator
az acr build --registry farmavidacr --image farmavida-orchestrator:v2 --file Dockerfile.orchestrator .

# Update container apps
az containerapp update --name farmavida-api --resource-group rg-farmavida \
  --image farmavidacr.azurecr.io/farmavida-api:v3

az containerapp update --name farmavida-orchestrator --resource-group rg-farmavida \
  --image farmavidacr.azurecr.io/farmavida-orchestrator:v2
```

### Production URLs

| Service | URL |
|---------|-----|
| API | https://farmavida-api.politetree-367e02b0.eastus2.azurecontainerapps.io/ |
| MLflow | https://farmavida-mlflow.politetree-367e02b0.eastus2.azurecontainerapps.io/ |
| Grafana | https://farmavida-grafana.politetree-367e02b0.eastus2.azurecontainerapps.io/ |

---

*This document covers every component in the project. Use it as a reference for studying and interview preparation.*
