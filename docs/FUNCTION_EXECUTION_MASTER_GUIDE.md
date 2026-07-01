# Drugstore Recommendation System — Function Execution Master Guide

## Goal of this guide
This document explains, in execution order, how this project runs from data generation through model training to production serving and continuous ML monitoring — covering every function called, where it runs, and what triggers it.

The system operates in **three phases**:
1. **Offline phase** (data gen → training → artifact export)
2. **Online phase** (API serving with real-time inference)
3. **MLOps phase** (continuous monitoring → drift detection → auto-retraining)

---

## 1) Global Trigger Map

### 1.1 Offline pipeline (run once or periodically)
```bash
# Step 1: Generate synthetic data
python data/generate_synthetic_data.py

# Step 2: Build co-purchase matrix
python data/build_copurchase.py

# Step 3: Train Two-Tower model (logs to MLflow)
python src/training/train_pipeline.py
```

### 1.2 Online serving (continuous)
```bash
# Local development
python -m uvicorn src.serving.recommendation_api:app --host 127.0.0.1 --port 8000

# Production (Docker/Azure)
docker build -f Dockerfile.prod -t farmavida-api .
az acr build --registry farmavidacr --image farmavida-api:v3 --file Dockerfile.prod .
az containerapp update --name farmavida-api --resource-group rg-farmavida --image farmavidacr.azurecr.io/farmavida-api:v3
```

### 1.3 MLOps monitoring loop (continuous)
```bash
# Local testing (fast cycles)
DATABASE_URL="sqlite:///data/farmavida_monitoring.db" \
MLFLOW_TRACKING_URI="https://farmavida-mlflow.politetree-367e02b0.eastus2.azurecontainerapps.io" \
CYCLE_INTERVAL_SECONDS=30 \
python -m src.orchestrator.main

# Production (Docker/Azure — 15-min cycles)
az acr build --registry farmavidacr --image farmavida-orchestrator:v2 --file Dockerfile.orchestrator .
az containerapp create --name farmavida-orchestrator ...
```

### 1.4 Database seeding (run once before orchestrator)
```bash
DATABASE_URL="sqlite:///data/farmavida_monitoring.db" python -m src.database.seed
```

### 1.5 Production URLs
```
API:      https://farmavida-api.politetree-367e02b0.eastus2.azurecontainerapps.io/
MLflow:   https://farmavida-mlflow.politetree-367e02b0.eastus2.azurecontainerapps.io/
Grafana:  https://farmavida-grafana.politetree-367e02b0.eastus2.azurecontainerapps.io/  (admin/FarmaVida2026)
```

---

## 2) Data Generation Flow

### File: `data/generate_synthetic_data.py`

**Entry point:** `if __name__ == "__main__"` → `main()`

**Execution order:**
1. `generate_products()` → creates 67 products across 6 categories
   - Each product gets: id, name, category, subcategory, brand, price, avg_rating, review_count, is_prescription
   - Returns list of dicts
2. `generate_users(products)` → creates 23 users (3 main personas + 20 background)
   - Personas: fitness_health, beauty_skincare, family_medications
   - Each user gets: user_id, name, persona, age, gender, description, preferred_categories, feature vector
3. `generate_interactions(users, products)` → creates 7,130 interactions
   - Types: view, click, add_to_cart, purchase, rating
   - Temporal patterns: orders grouped by session, ratings correlate with persona preferences
   - Generates ~1,007 purchases across ~540 orders
4. File outputs:
   - `save_csv(products, "data/products.csv")`
   - `save_json(products, "data/products.json")`
   - `save_json(users_full, "data/users.json")`
   - `save_json(users_display, "data/users_frontend.json")`
   - `save_csv(interactions, "data/interactions.csv")`

**Where it runs:** Local machine (one-time or periodic refresh).

---

## 3) Co-Purchase Matrix Construction

### File: `data/build_copurchase.py`

**Entry point:** `if __name__ == "__main__"` → `main()`

**Execution order:**
1. `load_interactions("data/interactions.csv")` → filters purchases only
2. `build_orders(purchases)` → groups purchases by (user_id, date) into order sessions
3. `compute_copurchase_scores(orders)` → for each product pair in same order:
   - Counts co-occurrences
   - Computes Jaccard-like score: `co_purchases / (purchases_A + purchases_B - co_purchases)`
4. `add_manual_rules()` → injects 30+ domain-specific drugstore associations:
   - Baby: fralda → lenço umedecido, pomada assaduras
   - Fitness: whey → creatina, BCAA, glutamina
   - Beauty: água micelar → removedor maquiagem, sabonete facial
   - Hygiene: shampoo anticaspa → condicionador
5. `build_matrix(scores, products)` → for each product, sorts related products by score, keeps top-20
6. `save_json(matrix, "data/copurchase_matrix.json")`

**Output format:**
```json
{
  "bby_001": [
    {"product_id": "bby_004", "score": 0.1839, "co_purchases": 16},
    {"product_id": "bby_002", "score": 0.1529, "co_purchases": 13},
    ...
  ]
}
```

**Where it runs:** Local machine (after data generation).

---

## 4) Model Training Flow

### File: `src/training/train_pipeline.py`

**Entry point:** `if __name__ == "__main__"` → `main()`

**Execution order:**

### 4.1 Data preparation
1. `load_products("data/products.csv")` → loads product catalog
2. `load_interactions("data/interactions.csv")` → loads all interactions
3. `build_product_features(products)` → 24-dimensional feature vector per product:
   - One-hot category (6 dims)
   - Normalized price (1 dim)
   - Normalized rating (1 dim)
   - Review count bucket (1 dim)
   - Is prescription flag (1 dim)
   - Subcategory embedding (8 dims)
   - Brand popularity (3 dims)
   - Price tier (3 dims)
4. `build_user_features(users, interactions, products)` → 32-dimensional feature vector per user:
   - Activity metrics (total interactions, purchase rate, avg rating given) (3 dims)
   - Category affinity distribution (6 dims)
   - Recency features (days since last interaction per type) (4 dims)
   - Purchase patterns (avg basket size, purchase frequency) (3 dims)
   - Persona one-hot (3 dims)
   - Demographic features (age bucket, gender) (4 dims)
   - Behavioral signals (view-to-purchase ratio, brand diversity, etc.) (9 dims)

### 4.2 Dataset construction
5. `RecommendationDataset(interactions, user_features, product_features)`:
   - Filters to purchases and high-rating interactions as positive pairs
   - `__getitem__(idx)` returns (user_feature_vector, product_feature_vector, label)
   - `__len__()` returns number of positive pairs
6. `train_test_split` → 80/20 split by timestamp
7. `DataLoader(train_dataset, batch_size=256, shuffle=True)`
8. `DataLoader(val_dataset, batch_size=256)`

### 4.3 Model initialization
9. `TwoTowerNet(user_dim=32, item_dim=24, embedding_dim=64, hidden_dims=[128, 64])`
   - `UserTower`: Linear(32→128) → BatchNorm → ReLU → Dropout(0.2) → Linear(128→64) → BatchNorm → ReLU → Dropout(0.2) → Linear(64→64) → L2Norm
   - `ItemTower`: Linear(24→128) → BatchNorm → ReLU → Dropout(0.2) → Linear(128→64) → BatchNorm → ReLU → Dropout(0.2) → Linear(64→64) → L2Norm
10. `torch.optim.Adam(model.parameters(), lr=0.001)`
11. `torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)`

### 4.4 Training loop (30 epochs)
12. `mlflow.set_experiment("farmavida_two_tower")`
13. `mlflow.start_run()`
14. For each epoch:
    - `train_one_epoch(model, train_loader, optimizer)`:
      - For each batch: `model(user_feats, item_feats)` → user_emb, item_emb
      - `contrastive_loss(user_emb, item_emb, temperature=0.05)`:
        - Computes similarity matrix: `user_emb @ item_emb.T / temperature`
        - Labels = diagonal (positive pairs)
        - Loss = `CrossEntropyLoss(similarity_matrix, diagonal_labels)`
      - `loss.backward()` → `optimizer.step()`
      - Returns average epoch loss
    - `evaluate(model, val_loader)`:
      - Same forward pass without gradients
      - Returns average validation loss
    - `scheduler.step(val_loss)`
    - `mlflow.log_metrics({"train_loss": ..., "val_loss": ..., "lr": ...})`
    - Early stopping check (patience=10)

### 4.5 Artifact export
15. `torch.save(model.state_dict(), "artifacts/two_tower_model.pt")`
16. Compute all product embeddings:
    - `model.get_item_embedding(all_product_features)` → (67, 64) matrix
17. `pickle.dump({product_embeddings, product_ids, user_features, products_catalog}, "artifacts/model_artifacts.pkl")`
18. `json.dump(metadata, "artifacts/model_metadata.json")` with:
    - version, timestamp, architecture dims, training stats, best val_loss
19. `mlflow.log_artifacts("artifacts/")`

**Training results (current):**
- 33,024 total parameters
- Best validation loss: 3.8188 (epoch 25)
- Training loss: 3.4421

**Where it runs:** Local machine with MLflow tracking to `./mlruns/`.

---

## 5) Production API Serving Flow

### File: `src/serving/recommendation_api.py`

### 5.1 Application startup

**Trigger:** uvicorn imports module and runs lifespan context manager.

```python
@asynccontextmanager
async def lifespan(app):
    load_artifacts()  # runs on startup
    yield
    # cleanup on shutdown
```

**`load_artifacts()` execution:**
1. Load model: `TwoTowerNet(...)` → `model.load_state_dict(torch.load("artifacts/two_tower_model.pt"))`
2. Load artifacts: `pickle.load("artifacts/model_artifacts.pkl")`
   - Extracts: `product_embeddings` (67×64 numpy array), `product_ids`, `user_features` (dict), `products_catalog`
3. Load co-purchase: `json.load("data/copurchase_matrix.json")` → dict of product associations
4. Load users: `json.load("data/users.json")` → user profiles for response enrichment
5. Load products JSON: `json.load("data/products.json")` → full catalog for responses
6. Set model to eval mode: `model.eval()`
7. Store everything in `AppState` singleton

**Logging on startup:**
```
✓ Model loaded successfully
✓ Loaded 67 product embeddings
✓ Loaded 23 user profiles
✓ Loaded co-purchase matrix for 67 products
✓ Model version: v1.0.0
```

### 5.2 Static file serving

- `GET /` → serves `frontend/index.html`
- `GET /static/{path}` → serves CSS/JS from `frontend/static/`
- Mounted via `app.mount("/static", StaticFiles(directory="frontend/static"))`

### 5.3 Data endpoints

**`GET /api/products`**
- Returns full product catalog as JSON array
- Used by frontend to populate product grid

**`GET /api/products/{product_id}`**
- Returns single product detail
- 404 if not found

**`GET /api/users`**
- Returns user display data (from `users_frontend.json`)
- Used by frontend for persona selection dropdown

### 5.4 Recommendation endpoint: User-based (Two-Tower model)

**`POST /api/recommendations`**

Request body:
```json
{"user_id": "user_ana_beauty", "num_recommendations": 10, "category_filter": null}
```

Execution:
1. Validate user exists in `state.user_features`
2. `user_feat = torch.FloatTensor(state.user_features[user_id]).unsqueeze(0)` → (1, 32)
3. `user_emb = model.get_user_embedding(user_feat)` → (1, 64) normalized embedding
4. `scores = np.dot(state.product_embeddings, user_emb.T).flatten()` → (67,) cosine similarities
5. `sorted_indices = np.argsort(-scores)` → indices by descending score
6. Iterate indices, apply filters (category, exclude), build top-N response
7. Return `RecommendationResponse` with ranked products + scores

### 5.5 Recommendation endpoint: Cart-based (Co-purchase)

**`POST /api/recommendations/cart`**

Request body:
```json
{"cart_product_ids": ["bby_001", "hyg_003"], "user_id": null, "num_recommendations": 8}
```

Execution:
1. For each `cart_pid` in request:
   - Lookup `state.copurchase_matrix[cart_pid]` → list of related products with scores
   - Aggregate scores: `candidate_scores[related_pid] += item["score"]`
   - Skip products already in cart
2. If `user_id` provided (optional blend):
   - Compute user embedding + model scores
   - Blend: `0.7 * copurchase_score + 0.3 * model_score` per candidate
3. Sort by final score descending
4. Return top-N with `"source": "cart_copurchase"`

**Example:** Cart has "Fralda Premium" → recommends Lenço Umedecido (0.18), Pomada Assaduras (0.15), Shampoo Baby (0.11)

### 5.6 Recommendation endpoint: Hybrid (Model + Cart context)

**`POST /api/recommendations/hybrid`**

Request body:
```json
{"user_id": "user_carlos_fitness", "cart_product_ids": ["sup_001"], "exclude_product_ids": [], "num_recommendations": 10, "category_filter": null}
```

Execution:
1. Compute base user model scores (same as 5.4 steps 2-4)
2. Compute cart boost vector (67 dims):
   - For each cart item, lookup co-purchase matrix
   - Add co-purchase scores to corresponding product indices
3. Normalize cart_boost to same scale as model_scores: `cart_boost / max(cart_boost) * max(model_scores)`
4. Blend: `final_scores = 0.6 * model_scores + 0.4 * cart_boost`
5. Exclude cart items + explicitly excluded IDs
6. Sort, filter, return top-N

**Example:** Carlos (fitness) + Whey no carrinho → Ômega 3 (boosted by both model affinity AND co-purchase), Multivitamínico, Melatonina

### 5.7 Simple GET wrapper

**`GET /api/recommendations/{user_id}?n=10&category=beauty`**
- Wraps the POST endpoint for convenience
- Internally creates `RecommendationRequest` and calls `get_recommendations()`

### 5.8 Health check

**`GET /health`**
```json
{"status": "healthy", "model_loaded": true, "model_version": "v1.0.0", "products_indexed": 67, "users_loaded": 23}
```

---

## 6) Frontend Execution Flow

### File: `frontend/static/js/app.js`

### 6.1 Initialization (DOMContentLoaded)
1. `loadUsers()` → `GET /api/users` → populates select dropdown + persona cards
2. `loadProducts()` → `GET /api/products` → stores in `allProducts` array
3. `renderPopular()` → sorts by rating, shows top 10

### 6.2 User selection
- `onUserChange()` → updates `currentUser`, triggers `refreshHomeRecs()` + `refreshBrowseRecs()`
- `selectPersona(uid)` → called from persona card click

### 6.3 Navigation (SPA)
- `navigate(page)` → hides all `.page` divs, shows target, triggers page-specific loaders:
  - `'home'` → `refreshHomeRecs()`
  - `'products'` → `renderProductsGrid()` + `refreshBrowseRecs()`
  - `'detail'` → `openProduct(pid)`
  - `'cart'` → `renderCart()`

### 6.4 Cart management
- `addToCart(pid, qty)` → adds/increments item, updates badge, shows toast, refreshes recs
- `removeFromCart(pid)` → removes item, re-renders cart
- `changeCartQty(pid, delta)` → adjusts quantity
- `updateCartCount()` → updates header badge number

### 6.5 Recommendation loading (API calls)
- `refreshHomeRecs()` → `POST /api/recommendations/hybrid` (user + cart context)
- `refreshBrowseRecs()` → `POST /api/recommendations/hybrid` (user + cart context, 6 items)
- `loadCartRecs()` → `POST /api/recommendations/cart` (cart items only)
- `loadDetailCopurchase(pid)` → `POST /api/recommendations/cart` (single product)
- `loadDetailUserRecs(pid)` → `POST /api/recommendations/hybrid` (exclude current product)

### 6.6 Key behavior: recommendations update in real-time
Every `addToCart()` or `removeFromCart()` triggers:
- `refreshBrowseRecs()` — so browse page shows context-aware suggestions
- `refreshHomeRecs()` — so home page reflects current session intent

---

## 7) Deployment Flow

### 7.1 Docker build
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt
COPY src/ ./src/
COPY data/ ./data/
COPY artifacts/ ./artifacts/
COPY frontend/ ./frontend/
COPY configs/ ./configs/
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["python", "-m", "uvicorn", "src.serving.recommendation_api:app", "--host", "0.0.0.0", "--port", "8000"]
```

### 7.2 Azure Container Apps deployment
1. `az acr build` → builds image in Azure Container Registry (farmavidacr)
2. `az containerapp update` → updates container app revision with new image
3. Container Apps handles: SSL termination, auto-scaling (1-3 replicas), health probes

### 7.3 Infrastructure
- **Registry:** farmavidacr.azurecr.io (Basic SKU)
- **Container App:** farmavida-api (1 CPU, 2GB RAM, external ingress on port 8000)
- **Environment:** farmavida-env (East US 2)
- **Resource Group:** rg-farmavida

---

## 8) MLflow Tracking

### 8.1 Local training tracking
**Where:** Local `./mlruns/` directory (for initial model training).

**What's logged per training run:**
- Parameters: user_dim, item_dim, embedding_dim, hidden_dims, lr, batch_size, epochs, temperature
- Metrics (per epoch): train_loss, val_loss, learning_rate
- Artifacts: model .pt file, model_artifacts.pkl, metadata.json
- Tags: model version, best epoch, total parameters

**View:** `mlflow ui` (opens at http://localhost:5000)

### 8.2 Remote monitoring tracking (Azure)
**Where:** `https://farmavida-mlflow.politetree-367e02b0.eastus2.azurecontainerapps.io/`

**Experiments:**
- `farmavida_daily_monitoring` — daily metrics logged by orchestrator (hit_rate, coverage, drift scores)
- `farmavida_retraining` — retraining runs (train_loss, val_loss, eval metrics per epoch)

**What's logged per monitoring cycle:**
- Metrics: hit_rate_10, coverage, diversity, conversion_rate, total_purchases, avg_rating
- Drift metrics: drift_{feature}_score, drift_{feature}_drifted (0/1)
- Params: sim_day, n_drift_signals, n_drifted

**What's logged per retraining run:**
- Metrics (per epoch): train_loss, val_loss
- Eval metrics: eval_hit_rate_10, eval_ndcg_10, eval_coverage
- Params: sim_day, n_train_samples, architecture details

---

## 9) MLOps Orchestrator Flow

### File: `src/orchestrator/main.py`

**Entry point:** `if __name__ == "__main__"` → `main()` → `MLOpsOrchestrator().run()`

### 9.1 Initialization
1. `_setup_signal_handlers()` → registers SIGINT/SIGTERM for graceful shutdown
2. `_setup_mlflow()` → `mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)`
3. `init_db()` → creates all SQLAlchemy tables if they don't exist

### 9.2 Main loop (runs indefinitely)
```
while self.running:
    _run_cycle()
    sleep(CYCLE_INTERVAL_SECONDS)  # 900s = 15 minutes
```

### 9.3 Per-cycle execution (`_run_cycle()`)

**Step 1: Simulate day**
- Calls `run_simulation_day()` → returns `{sim_day, total_interactions, new_users, orders}`
- Generates 50–200 interactions, 0–2 new users, groups purchases into orders
- Writes all interactions to `interactions` table in SQLite

**Step 2: Run monitoring**
- Calls `run_monitoring(sim_day)` → returns `{metrics, drift_results, alerts}`
- Computes: hit_rate_10, ndcg_10, coverage, diversity, conversion_rate, avg_rating
- Runs drift detectors: category_drift (chi²), prediction_drift (PSI), concept_drift, rating_drift (KS)
- Writes to `metric_logs` and `drift_logs` tables

**Step 3: Log to MLflow**
- `_log_to_mlflow(sim_day, metrics, drift_results)`
- Creates MLflow run named `day_{N}` in `farmavida_daily_monitoring` experiment
- Logs all numeric metrics with `step=sim_day`
- Logs drift scores and drifted flags

**Step 4: Send alerts**
- If any alerts triggered: `send_alert_email(alerts, sim_day)`
- Tries Azure Communication Services first, falls back to SMTP
- Writes to `alert_logs` table regardless of email delivery

**Step 5: Check retraining**
- Triggered if: any alert has `alert_type == "retrain_trigger"` OR `_scheduled_retrain()` is True
- Scheduled retrain: every 14 days since last model, or after 7 days if no model exists
- Calls `run_retraining(sim_day)` → returns `{version, val_loss, hit_rate_10}` or None

**Where it runs:** Azure Container App `farmavida-orchestrator` (no ingress, background worker).

---

## 10) Simulation Engine Flow

### File: `src/simulation/engine.py`

**Entry point:** `run_simulation_day(sim_day=None)` → `SimulationEngine.run()`

### 10.1 Day setup
1. Auto-increments `sim_day` from last interaction in DB (or starts at 1)
2. Determines `n_interactions` = random(50, 200)
3. Determines `n_new_users` = random(0, 2)

### 10.2 Drift scenarios (modify product selection weights)
Active scenarios injected at specific day ranges:
- **seasonal_beauty** (day 15–30): boosts beauty category weight ×3
- **fitness_trend** (day 25–45): boosts supplements ×2.5
- **cold_season_meds** (day 40–60): boosts medications ×2
- **new_user_cohort** (day 20+): adds 2–4 extra new users

### 10.3 Interaction generation
For each interaction:
1. Select user (existing, weighted by activity) or create new user
2. Select product (weighted by category affinity × persona × drift boost)
3. Determine type: view (60%), click (25%), add_to_cart (10%), purchase (4%), rating (1%)
4. If purchase: group into order (shared `order_id` within same user session)
5. Write `Interaction` record to DB with `sim_day`, `timestamp`, `session_id`

### 10.4 New user creation
- Random persona from weighted distribution
- Name from locale-appropriate generator
- Inserted into `users` table with feature vector

**Where it runs:** Called by orchestrator per cycle (inside Container App).

---

## 11) Monitoring Pipeline Flow

### File: `src/monitoring/monitoring_pipeline.py`

**Entry point:** `run_monitoring(sim_day)` → returns `{metrics, drift_results, alerts}`

### 11.1 Metric computation
1. Query today's interactions from DB: `SELECT * FROM interactions WHERE sim_day = ?`
2. Compute recommendation metrics:
   - `hit_rate_10`: fraction of users whose purchased items appear in model's top-10
   - `ndcg_10`: normalized discounted cumulative gain at position 10
   - `coverage`: fraction of catalog recommended (unique products in top-10 across all users)
   - `diversity`: avg intra-list dissimilarity (1 - avg cosine sim between recommended pairs)
3. Compute business metrics:
   - `conversion_rate`: purchases / total_interactions
   - `avg_rating`: mean of today's rating interactions
   - `total_purchases`: count of purchase events
4. Write each metric to `metric_logs` table

### 11.2 Drift detection (runs after day 5 to have baseline)
1. **category_drift** (chi-squared):
   - Compare today's category distribution vs. historical (day 0 reference)
   - Threshold: p-value < 0.05 → drift detected
2. **prediction_drift** (PSI):
   - Compare model score distribution (today vs. reference window)
   - Warning > 0.15, Critical > 0.25
3. **concept_drift** (conversion monitoring):
   - Compare 3-day rolling conversion rate vs. historical baseline
   - Alert if drop > 30%
4. **rating_drift** (KS test):
   - Kolmogorov-Smirnov test on rating distributions
   - Alert if p-value < 0.01

### 11.3 Alert generation
- For each drift signal exceeding threshold → create alert record
- Severity levels: `warning` (soft threshold), `critical` (hard threshold)
- Special alert: "Multiple drift signals (≥2/4). Retraining recommended." → `alert_type = "retrain_trigger"`

**Where it runs:** Called by orchestrator per cycle.

---

## 12) Retraining Pipeline Flow

### File: `src/training/retrain_pipeline.py`

**Entry point:** `run_retraining(sim_day)` → `RetrainingPipeline.retrain()`

### 12.1 Should retrain check
1. `should_retrain()` → checks:
   - Was a retrain_trigger alert fired? → yes
   - Has it been ≥14 days since last model version? → yes (scheduled)
   - Is there enough data (≥100 interactions)? → prerequisite
2. Returns `(should: bool, reason: str)`

### 12.2 Data preparation (`_prepare_data()`)
1. Query all interactions with `sim_day > 0` from DB
2. Query all products and users from DB
3. Build product features (24-dim): `_build_product_features(product)`
   - Category one-hot (6) + price (1) + rating (1) + review_count (1) + is_prescription (1) + padding (14)
4. Build user features (32-dim): `_build_user_features_from_interactions(user)`
   - Persona-based defaults with padding
5. Create positive pairs: all purchases + high-rated interactions (≥4.0)
6. Split 80/20 by order (temporal)
7. Return `PairDataset(train_pairs)`, `PairDataset(val_pairs)`, metadata

### 12.3 Model training (`_train_model()`)
1. Initialize `TwoTowerNet(user_dim=32, item_dim=24, embedding_dim=64, hidden_dims=[128, 64])`
2. Adam optimizer (lr=0.001), ReduceLROnPlateau scheduler (patience=5)
3. Training loop (30 epochs):
   - `model.train()` → forward pass → `model.compute_loss(user_emb, item_emb)` → backward
   - `model.eval()` → validation loss
   - Log train_loss and val_loss per epoch to MLflow
   - Early stopping (patience=10)
4. Returns trained model + training history

### 12.4 Evaluation (`_evaluate_model()`)
1. Compute product embeddings for entire catalog
2. For validation users: get model top-10, check against actual purchases
3. Metrics: eval_hit_rate_10, eval_ndcg_10, eval_coverage

### 12.5 Artifact saving and registration
1. `torch.save(model.state_dict(), "artifacts/model.pt")` → local save
2. Try `mlflow.log_artifact(model_path)` → remote (graceful failure if FS read-only)
3. Generate new version string: `v1.0.{N+1}`
4. Insert `ModelVersion` record in DB (stage="staging", metrics, mlflow_run_id)
5. Return `{version, val_loss, hit_rate_10, ndcg_10, mlflow_run_id}`

**Where it runs:** Called by orchestrator when drift or schedule triggers it.

---

## 13) Database Schema

### File: `src/database/models.py`

**Tables (SQLAlchemy ORM):**

| Table | Key Columns | Purpose |
|-------|-------------|---------|
| `products` | id, name, category, price, avg_rating | Product catalog |
| `users` | user_id, name, persona, feature_vector | User profiles |
| `interactions` | user_id, product_id, interaction_type, sim_day, order_id | All events |
| `model_versions` | version, stage, val_loss, hit_rate_10, mlflow_run_id | Model registry |
| `metric_logs` | sim_day, metric_name, metric_value | Daily performance metrics |
| `drift_logs` | sim_day, drift_type, drift_score, is_drifted | Drift detection results |
| `alert_logs` | sim_day, alert_type, severity, message, email_sent | Alert history |
| `shadow_scores` | sim_day, user_id, champion_hit, challenger_hit | A/B model comparison |

**Indexes:** ix_interactions_sim_day, ix_interactions_user_ts, ix_metrics_day_name, ix_drift_day, ix_shadow_day

---

## 14) Architectural Components (Scaffolded, Not Active)

The following components exist in code for future extensibility but are **not currently wired** into the production flow:

| Component | File | Purpose |
|-----------|------|---------|
| Spark features | `src/features/user_features.py`, `product_features.py` | Batch feature engineering at scale |
| Feast feature store | `src/feature_store/` | Feature serving consistency |
| LightGBM ranker | `src/models/ranker.py`, `src/training/train_ranker.py` | Re-ranking stage after retrieval |
| Prometheus metrics | `src/monitoring/metrics.py` | Request/latency instrumentation |
| Legacy drift detector | `src/monitoring/drift_detector.py` | Original drift scaffold |
| A/B testing | `src/experimentation/ab_testing.py` | Experiment management |
| BentoML serving | `src/serving/bentoml_service.py` | Alternative serving platform |
| CI/CD workflows | `.github/workflows/` | Automated pipeline |

These can be activated as the system scales to handle real data, larger catalogs, and production traffic patterns.

---

## 15) System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                     Azure Container Apps (farmavida-env)                  │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌─────────────────┐    ┌──────────────────┐    ┌──────────────────┐   │
│  │  farmavida-api  │    │ farmavida-mlflow │    │ farmavida-grafana│   │
│  │  (external:8000)│    │ (external:5000)  │    │ (external:3000)  │   │
│  │                 │    │                  │    │                  │   │
│  │  FastAPI +      │    │  MLflow Server   │    │  Grafana 11.1    │   │
│  │  Two-Tower Model│    │  SQLite backend  │    │  9 ML panels     │   │
│  │  Co-purchase    │    │  2 experiments   │    │  PostgreSQL DS   │   │
│  │  Frontend SPA   │    │                  │    │                  │   │
│  └─────────────────┘    └──────────────────┘    └──────────────────┘   │
│                                                                          │
│  ┌──────────────────────────────────────────┐                           │
│  │       farmavida-orchestrator             │                           │
│  │       (no ingress — background worker)    │                           │
│  │                                           │                           │
│  │   Every 15 min (= 1 simulated day):      │                           │
│  │   1. Simulate interactions                │                           │
│  │   2. Compute metrics + drift              │──── logs to ──── MLflow  │
│  │   3. Alert if thresholds breached         │                           │
│  │   4. Retrain if drift detected            │                           │
│  │                                           │                           │
│  │   SQLite: interactions, metrics, alerts   │                           │
│  └──────────────────────────────────────────┘                           │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 10) End-to-End Execution Summary

```
┌─────────────────────────────────────────────────────────────────┐
│                    OFFLINE PIPELINE                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  generate_synthetic_data.py                                       │
│       │                                                           │
│       ├──→ products.csv/json (67 products)                       │
│       ├──→ users.json (23 users)                                 │
│       └──→ interactions.csv (7,130 events)                       │
│                                                                   │
│  build_copurchase.py                                             │
│       │                                                           │
│       └──→ copurchase_matrix.json (67 × top-20 associations)    │
│                                                                   │
│  train_pipeline.py  ──→  MLflow logs                             │
│       │                                                           │
│       ├──→ two_tower_model.pt (33K params)                       │
│       ├──→ model_artifacts.pkl (embeddings + catalog)            │
│       └──→ model_metadata.json (version + stats)                 │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                    ONLINE SERVING                                 │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  recommendation_api.py (FastAPI + uvicorn)                       │
│       │                                                           │
│       ├── Loads: model + artifacts + copurchase + catalog        │
│       │                                                           │
│       ├── POST /api/recommendations        (Two-Tower model)    │
│       ├── POST /api/recommendations/cart   (Co-purchase matrix)  │
│       ├── POST /api/recommendations/hybrid (60% model + 40% cart)│
│       │                                                           │
│       └── Serves: frontend SPA (HTML/CSS/JS)                    │
│                                                                   │
│  Azure Container Apps                                            │
│       └── farmavida-api.politetree-367e02b0.eastus2...          │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                    FRONTEND (SPA)                                 │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  User selects persona → Home shows personalized recs             │
│  User browses products → Browse recs adapt to profile            │
│  User adds to cart → Recs refresh with cart context              │
│  User views cart → Co-purchase suggestions appear                │
│  User views product → Related products + user recs shown         │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘
```
