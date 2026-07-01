"""
Production-ready recommendation API that serves real predictions.
Loads the trained Two-Tower model and serves recommendations via REST API.
"""
import json
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
from pathlib import Path
from contextlib import asynccontextmanager
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DATA_DIR = BASE_DIR / "data"
FRONTEND_DIR = BASE_DIR / "frontend"


# ─────────────────────────────────────────────────────────────────
# Model Definition (must match training)
# ─────────────────────────────────────────────────────────────────

class TwoTowerNet(nn.Module):
    def __init__(self, user_dim=32, item_dim=24, embedding_dim=64, hidden_dims=[128, 64]):
        super().__init__()
        self.embedding_dim = embedding_dim
        user_layers = []
        prev = user_dim
        for h in hidden_dims:
            user_layers.extend([nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.2)])
            prev = h
        user_layers.append(nn.Linear(prev, embedding_dim))
        self.user_tower = nn.Sequential(*user_layers)

        item_layers = []
        prev = item_dim
        for h in hidden_dims:
            item_layers.extend([nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.2)])
            prev = h
        item_layers.append(nn.Linear(prev, embedding_dim))
        self.item_tower = nn.Sequential(*item_layers)
        self.temperature = 0.05

    def get_user_embedding(self, user_features):
        self.eval()
        with torch.no_grad():
            return F.normalize(self.user_tower(user_features), p=2, dim=1)


# ─────────────────────────────────────────────────────────────────
# Request/Response Models
# ─────────────────────────────────────────────────────────────────

class RecommendationRequest(BaseModel):
    user_id: str
    num_recommendations: int = Field(default=10, ge=1, le=50)
    category_filter: Optional[str] = None
    exclude_product_ids: List[str] = Field(default_factory=list)


class RecommendedProduct(BaseModel):
    product_id: str
    name: str
    category: str
    subcategory: str
    price: float
    brand: str
    score: float
    rank: int
    avg_rating: float
    is_prescription: bool


class RecommendationResponse(BaseModel):
    user_id: str
    user_name: str
    persona: str
    recommendations: List[RecommendedProduct]
    model_version: str


# ─────────────────────────────────────────────────────────────────
# Application State
# ─────────────────────────────────────────────────────────────────

class CartRecommendationRequest(BaseModel):
    cart_product_ids: List[str]
    user_id: Optional[str] = None
    num_recommendations: int = Field(default=6, ge=1, le=20)


class HybridRecommendationRequest(BaseModel):
    user_id: str
    cart_product_ids: List[str] = Field(default_factory=list)
    num_recommendations: int = Field(default=10, ge=1, le=50)
    category_filter: Optional[str] = None
    exclude_product_ids: List[str] = Field(default_factory=list)


class AppState:
    model: Optional[TwoTowerNet] = None
    product_ids: List[str] = []
    product_embeddings: Optional[np.ndarray] = None
    product_features: Dict = {}
    user_features: Dict = {}
    products_catalog: Dict = {}
    users_info: Dict = {}
    copurchase_matrix: Dict = {}
    model_version: str = "unknown"


state = AppState()


def load_artifacts():
    """Load trained model and artifacts."""
    logger.info("Loading model artifacts...")

    # Load model
    config = {"user_dim": 32, "item_dim": 24, "embedding_dim": 64, "hidden_dims": [128, 64]}
    model = TwoTowerNet(**config)
    model_path = ARTIFACTS_DIR / "two_tower_model.pt"
    if model_path.exists():
        model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        model.eval()
        state.model = model
        logger.info("  Model loaded successfully")
    else:
        logger.warning(f"  Model not found at {model_path}. Run training first!")
        return

    # Load artifacts
    artifacts_path = ARTIFACTS_DIR / "model_artifacts.pkl"
    if artifacts_path.exists():
        with open(artifacts_path, "rb") as f:
            artifacts = pickle.load(f)
        state.product_ids = artifacts["product_ids"]
        state.product_embeddings = artifacts["product_embeddings"]
        state.product_features = artifacts["product_features"]
        state.user_features = artifacts["user_features"]
        logger.info(f"  Loaded {len(state.product_ids)} product embeddings")
        logger.info(f"  Loaded {len(state.user_features)} user profiles")

    # Load product catalog
    products_path = DATA_DIR / "products.json"
    if products_path.exists():
        with open(products_path) as f:
            products_list = json.load(f)
        state.products_catalog = {p["id"]: p for p in products_list}

    # Load user info
    users_path = DATA_DIR / "users_frontend.json"
    if users_path.exists():
        with open(users_path) as f:
            users_list = json.load(f)
        state.users_info = {u["user_id"]: u for u in users_list}

    # Load metadata
    meta_path = ARTIFACTS_DIR / "model_metadata.json"
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        state.model_version = meta.get("model_version", "v1.0.0")

    # Load co-purchase matrix
    copurchase_path = DATA_DIR / "copurchase_matrix.json"
    if copurchase_path.exists():
        with open(copurchase_path) as f:
            state.copurchase_matrix = json.load(f)
        logger.info(f"  Loaded co-purchase matrix for {len(state.copurchase_matrix)} products")

    logger.info(f"  Model version: {state.model_version}")
    logger.info("✓ All artifacts loaded!")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield
    logger.info("Shutting down recommendation service.")


# ─────────────────────────────────────────────────────────────────
# FastAPI App
# ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Drugstore Recommendation API",
    description="Real-time product recommendations for a drugstore e-commerce",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR / "static")), name="static")


# ─────────────────────────────────────────────────────────────────
# API Endpoints
# ─────────────────────────────────────────────────────────────────

@app.get("/")
async def serve_frontend():
    """Serve the e-commerce frontend."""
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"message": "Drugstore Recommendation API", "docs": "/docs"}


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "model_loaded": state.model is not None,
        "model_version": state.model_version,
        "products_indexed": len(state.product_ids),
        "users_loaded": len(state.user_features),
    }


@app.get("/api/users")
async def list_users():
    """List available demo users."""
    return list(state.users_info.values())


@app.get("/api/products")
async def list_products(category: Optional[str] = None):
    """List products, optionally filtered by category."""
    products = list(state.products_catalog.values())
    if category:
        products = [p for p in products if p["category"] == category]
    return products


@app.get("/api/products/{product_id}")
async def get_product(product_id: str):
    """Get a single product by ID."""
    if product_id not in state.products_catalog:
        raise HTTPException(status_code=404, detail="Product not found")
    return state.products_catalog[product_id]


@app.post("/api/recommendations", response_model=RecommendationResponse)
async def get_recommendations(request: RecommendationRequest):
    """Get personalized recommendations for a user."""
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run training first.")

    if request.user_id not in state.user_features:
        raise HTTPException(status_code=404, detail=f"User '{request.user_id}' not found")

    # Compute user embedding
    user_feat = torch.FloatTensor(state.user_features[request.user_id]).unsqueeze(0)
    user_emb = state.model.get_user_embedding(user_feat).numpy()

    # Compute similarity scores
    scores = np.dot(state.product_embeddings, user_emb.T).flatten()

    # Build recommendations
    sorted_indices = np.argsort(-scores)
    recommendations = []
    rank = 1

    for idx in sorted_indices:
        if rank > request.num_recommendations:
            break

        pid = state.product_ids[idx]

        # Apply filters
        if pid in request.exclude_product_ids:
            continue
        product = state.products_catalog.get(pid)
        if not product:
            continue
        if request.category_filter and product["category"] != request.category_filter:
            continue

        recommendations.append(RecommendedProduct(
            product_id=pid,
            name=product["name"],
            category=product["category"],
            subcategory=product.get("subcategory", ""),
            price=product["price"],
            brand=product["brand"],
            score=round(float(scores[idx]), 4),
            rank=rank,
            avg_rating=product.get("avg_rating", 4.0),
            is_prescription=product.get("is_prescription", False),
        ))
        rank += 1

    user_info = state.users_info.get(request.user_id, {"name": request.user_id, "persona": "unknown"})

    return RecommendationResponse(
        user_id=request.user_id,
        user_name=user_info.get("name", request.user_id),
        persona=user_info.get("persona", "unknown"),
        recommendations=recommendations,
        model_version=state.model_version,
    )


@app.post("/api/recommendations/cart")
async def get_cart_recommendations(request: CartRecommendationRequest):
    """
    Get recommendations based on items currently in the cart.
    Uses co-purchase matrix: "customers who bought X also bought Y".
    """
    if not request.cart_product_ids:
        return {"recommendations": [], "source": "cart_copurchase"}

    # Aggregate co-purchase scores across all cart items
    candidate_scores: Dict[str, float] = {}
    for cart_pid in request.cart_product_ids:
        related = state.copurchase_matrix.get(cart_pid, [])
        for item in related:
            pid = item["product_id"]
            if pid not in request.cart_product_ids:  # Don't recommend items already in cart
                candidate_scores[pid] = candidate_scores.get(pid, 0) + item["score"]

    # If user is provided, blend with user model scores (30% cart, 70% user for cart recs)
    if request.user_id and request.user_id in state.user_features and state.model is not None:
        user_feat = torch.FloatTensor(state.user_features[request.user_id]).unsqueeze(0)
        user_emb = state.model.get_user_embedding(user_feat).numpy()
        model_scores = np.dot(state.product_embeddings, user_emb.T).flatten()
        pid_to_idx = {pid: i for i, pid in enumerate(state.product_ids)}
        for pid in candidate_scores:
            if pid in pid_to_idx:
                model_score = float(model_scores[pid_to_idx[pid]])
                candidate_scores[pid] = 0.7 * candidate_scores[pid] + 0.3 * model_score

    # Sort and build response
    sorted_candidates = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)
    recommendations = []
    for rank, (pid, score) in enumerate(sorted_candidates[:request.num_recommendations], 1):
        product = state.products_catalog.get(pid)
        if not product:
            continue
        recommendations.append({
            "product_id": pid,
            "name": product["name"],
            "category": product["category"],
            "subcategory": product.get("subcategory", ""),
            "price": product["price"],
            "brand": product["brand"],
            "score": round(score, 4),
            "rank": rank,
            "avg_rating": product.get("avg_rating", 4.0),
            "is_prescription": product.get("is_prescription", False),
        })

    return {"recommendations": recommendations, "source": "cart_copurchase"}


@app.post("/api/recommendations/hybrid")
async def get_hybrid_recommendations(request: HybridRecommendationRequest):
    """
    Hybrid recommendations combining user profile + cart context.
    Used while browsing: model recs adjusted by cart contents.
    """
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    if request.user_id not in state.user_features:
        raise HTTPException(status_code=404, detail=f"User '{request.user_id}' not found")

    # Base: user model scores
    user_feat = torch.FloatTensor(state.user_features[request.user_id]).unsqueeze(0)
    user_emb = state.model.get_user_embedding(user_feat).numpy()
    model_scores = np.dot(state.product_embeddings, user_emb.T).flatten()

    # Combine with co-purchase boost from cart items
    cart_boost = np.zeros_like(model_scores)
    if request.cart_product_ids:
        pid_to_idx = {pid: i for i, pid in enumerate(state.product_ids)}
        for cart_pid in request.cart_product_ids:
            related = state.copurchase_matrix.get(cart_pid, [])
            for item in related:
                idx = pid_to_idx.get(item["product_id"])
                if idx is not None:
                    cart_boost[idx] += item["score"]

        # Normalize cart_boost to same scale as model scores
        if cart_boost.max() > 0:
            cart_boost = cart_boost / cart_boost.max() * model_scores.max()

        # Blend: 60% model + 40% cart context
        final_scores = 0.6 * model_scores + 0.4 * cart_boost
    else:
        final_scores = model_scores

    # Exclude items already in cart + explicitly excluded
    exclude_set = set(request.cart_product_ids + request.exclude_product_ids)
    sorted_indices = np.argsort(-final_scores)

    recommendations = []
    rank = 1
    for idx in sorted_indices:
        if rank > request.num_recommendations:
            break
        pid = state.product_ids[idx]
        if pid in exclude_set:
            continue
        product = state.products_catalog.get(pid)
        if not product:
            continue
        if request.category_filter and product["category"] != request.category_filter:
            continue
        recommendations.append(RecommendedProduct(
            product_id=pid,
            name=product["name"],
            category=product["category"],
            subcategory=product.get("subcategory", ""),
            price=product["price"],
            brand=product["brand"],
            score=round(float(final_scores[idx]), 4),
            rank=rank,
            avg_rating=product.get("avg_rating", 4.0),
            is_prescription=product.get("is_prescription", False),
        ))
        rank += 1

    user_info = state.users_info.get(request.user_id, {"name": request.user_id, "persona": "unknown"})
    return RecommendationResponse(
        user_id=request.user_id,
        user_name=user_info.get("name", request.user_id),
        persona=user_info.get("persona", "unknown"),
        recommendations=recommendations,
        model_version=state.model_version,
    )


@app.get("/api/recommendations/{user_id}")
async def get_recommendations_simple(user_id: str, n: int = 10, category: Optional[str] = None):
    """Simple GET endpoint for recommendations."""
    request = RecommendationRequest(
        user_id=user_id,
        num_recommendations=n,
        category_filter=category,
    )
    return await get_recommendations(request)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
