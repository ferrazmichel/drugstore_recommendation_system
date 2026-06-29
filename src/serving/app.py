"""
FastAPI serving layer for the drugstore product recommendation system.

Provides real-time product recommendations by:
1. Computing user embedding via the user tower
2. Retrieving top-K candidates via FAISS ANN index
3. Re-ranking candidates using the LightGBM ranker
4. Applying business rules (stock, prescription, diversity)
"""
import numpy as np
import faiss
import torch
import lightgbm as lgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional
from contextlib import asynccontextmanager
import logging

from src.models.two_tower import TwoTowerModel, TwoTowerConfig

logger = logging.getLogger(__name__)


# --- Request/Response Models ---

class RecommendationRequest(BaseModel):
    user_id: str
    context: Optional[dict] = Field(default=None, description="Contextual signals (time, device, page, etc.)")
    num_recommendations: int = Field(default=10, ge=1, le=50)
    exclude_product_ids: List[str] = Field(default_factory=list)
    category_filter: Optional[str] = Field(default=None, description="Filter by product category")
    exclude_prescription: bool = Field(default=False, description="Exclude prescription-only products")


class RecommendedProduct(BaseModel):
    product_id: str
    product_name: str
    category: str
    score: float
    rank: int
    is_replenishment: bool = False
    is_complementary: bool = False


class RecommendationResponse(BaseModel):
    user_id: str
    recommendations: List[RecommendedProduct]
    model_version: str


# --- Application State ---

class ModelState:
    """Holds loaded models and indices for serving."""
    two_tower_model: Optional[TwoTowerModel] = None
    ranker_model: Optional[lgb.Booster] = None
    ann_index: Optional[faiss.Index] = None
    product_id_mapping: Optional[dict] = None  # index -> product_id
    product_metadata: Optional[dict] = None  # product_id -> {name, category, is_prescription}
    user_features_cache: Optional[dict] = None  # user_id -> features
    product_features_cache: Optional[dict] = None  # product_id -> features
    model_version: str = "unknown"


state = ModelState()


# --- Lifecycle ---

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup, cleanup on shutdown."""
    logger.info("Loading models...")
    _load_models()
    logger.info("Models loaded successfully.")
    yield
    logger.info("Shutting down drugstore recommendation service.")


def _load_models():
    """Load all model artifacts from model registry / disk."""
    # In production, these would be loaded from MLflow Model Registry
    # or a model artifact store (S3, GCS, etc.)

    # state.two_tower_model = mlflow.pytorch.load_model("models:/drugstore_two_tower/Production")
    # state.ranker_model = lgb.Booster(model_file="path/to/ranker.lgb")
    # state.ann_index = faiss.read_index("path/to/product_index.faiss")
    # state.product_id_mapping = load_product_mapping()
    # state.product_metadata = load_product_metadata()
    # state.model_version = "v1.0.0"
    pass


# --- API ---

app = FastAPI(
    title="Drugstore Product Recommendations",
    description="Real-time product recommendation service for drugstore e-commerce",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health_check():
    """Health check endpoint for load balancer."""
    return {"status": "healthy", "model_version": state.model_version}


@app.post("/recommendations", response_model=RecommendationResponse)
async def get_recommendations(request: RecommendationRequest):
    """
    Get personalized product recommendations for a customer.

    Pipeline:
    1. Fetch customer features
    2. Compute user embedding (Two-Tower user tower)
    3. ANN search for top-K candidates
    4. Enrich candidates with features
    5. Re-rank with LightGBM
    6. Apply post-processing (diversity, stock check, prescription filter)
    7. Return top-N results
    """
    try:
        # Step 1: Get user features
        user_features = _get_user_features(request.user_id)
        if user_features is None:
            # Cold-start: return popularity-based recommendations
            return _get_cold_start_recommendations(request)

        # Step 2: Compute user embedding
        user_embedding = _compute_user_embedding(user_features)

        # Step 3: Candidate retrieval via ANN
        candidate_ids, retrieval_scores = _retrieve_candidates(
            user_embedding,
            top_k=100,
            exclude_ids=request.exclude_product_ids,
        )

        # Step 4: Build ranking features
        ranking_features = _build_ranking_features(
            user_features=user_features,
            candidate_ids=candidate_ids,
            retrieval_scores=retrieval_scores,
            context=request.context,
        )

        # Step 5: Re-rank
        ranking_scores = _rerank(ranking_features)

        # Step 6: Post-processing
        final_recommendations = _post_process(
            candidate_ids=candidate_ids,
            scores=ranking_scores,
            num_results=request.num_recommendations,
            category_filter=request.category_filter,
            exclude_prescription=request.exclude_prescription,
        )

        return RecommendationResponse(
            user_id=request.user_id,
            recommendations=final_recommendations,
            model_version=state.model_version,
        )

    except Exception as e:
        logger.error(f"Error generating recommendations for user {request.user_id}: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate recommendations")


@app.post("/recommendations/complementary", response_model=RecommendationResponse)
async def get_complementary_recommendations(
    user_id: str,
    product_id: str,
    num_recommendations: int = 5,
):
    """
    Get complementary product recommendations based on a product in the cart.

    Example: User adds shampoo -> suggest conditioner, hair mask, etc.
    """
    try:
        recommendations = _get_complementary_products(
            user_id=user_id,
            product_id=product_id,
            num_results=num_recommendations,
        )

        return RecommendationResponse(
            user_id=user_id,
            recommendations=recommendations,
            model_version=state.model_version,
        )
    except Exception as e:
        logger.error(f"Error getting complementary recommendations: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate complementary recommendations")


@app.post("/recommendations/replenishment", response_model=RecommendationResponse)
async def get_replenishment_recommendations(user_id: str, num_recommendations: int = 5):
    """
    Get replenishment recommendations for products the user likely needs to re-buy.

    Based on purchase cycle analysis.
    """
    try:
        recommendations = _get_replenishment_products(
            user_id=user_id,
            num_results=num_recommendations,
        )

        return RecommendationResponse(
            user_id=user_id,
            recommendations=recommendations,
            model_version=state.model_version,
        )
    except Exception as e:
        logger.error(f"Error getting replenishment recommendations: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate replenishment recommendations")


# --- Internal Functions ---

def _get_user_features(user_id: str) -> Optional[np.ndarray]:
    """Fetch pre-computed customer features from cache/feature store."""
    if state.user_features_cache and user_id in state.user_features_cache:
        return state.user_features_cache[user_id]
    return None


def _compute_user_embedding(user_features: np.ndarray) -> np.ndarray:
    """Run customer features through the user tower to get embedding."""
    features_tensor = torch.FloatTensor(user_features).unsqueeze(0)
    embedding = state.two_tower_model.get_user_embedding(features_tensor)
    return embedding.numpy().flatten()


def _retrieve_candidates(
    user_embedding: np.ndarray,
    top_k: int = 100,
    exclude_ids: List[str] = None,
) -> tuple:
    """Retrieve top-K product candidates using FAISS ANN index."""
    query = user_embedding.reshape(1, -1).astype(np.float32)
    scores, indices = state.ann_index.search(query, top_k + len(exclude_ids or []))

    # Map indices to product IDs and filter exclusions
    candidate_ids = []
    candidate_scores = []
    for idx, score in zip(indices[0], scores[0]):
        if idx < 0:
            continue
        product_id = state.product_id_mapping.get(idx)
        if product_id and product_id not in (exclude_ids or []):
            candidate_ids.append(product_id)
            candidate_scores.append(float(score))
        if len(candidate_ids) >= top_k:
            break

    return candidate_ids, candidate_scores


def _build_ranking_features(
    user_features: np.ndarray,
    candidate_ids: List[str],
    retrieval_scores: List[float],
    context: Optional[dict],
) -> np.ndarray:
    """Build feature matrix for the ranking model."""
    # In production: join user features, product features, cross features, context
    # Return shape: [num_candidates, num_ranking_features]
    pass


def _rerank(ranking_features: np.ndarray) -> np.ndarray:
    """Score candidates with the LightGBM ranking model."""
    if ranking_features is None:
        return np.array([])
    return state.ranker_model.predict(ranking_features)


def _post_process(
    candidate_ids: List[str],
    scores: np.ndarray,
    num_results: int,
    category_filter: Optional[str] = None,
    exclude_prescription: bool = False,
) -> List[RecommendedProduct]:
    """
    Apply business rules and diversity filters:
    - Remove out-of-stock products
    - Filter by category if requested
    - Exclude prescription products if requested
    - Ensure category diversity (no more than 3 from same category)
    - Apply margin boost for business optimization
    """
    if len(scores) == 0:
        return []

    # Sort by score
    sorted_indices = np.argsort(-scores)

    recommendations = []
    category_counts = {}

    for idx in sorted_indices:
        if len(recommendations) >= num_results:
            break

        product_id = candidate_ids[idx]
        metadata = state.product_metadata.get(product_id, {})

        # Stock check
        if not metadata.get("is_in_stock", True):
            continue

        # Category filter
        category = metadata.get("category", "unknown")
        if category_filter and category != category_filter:
            continue

        # Prescription filter
        if exclude_prescription and metadata.get("is_prescription", False):
            continue

        # Diversity: limit per category
        category_counts[category] = category_counts.get(category, 0) + 1
        if category_counts[category] > 3:
            continue

        recommendations.append(RecommendedProduct(
            product_id=product_id,
            product_name=metadata.get("name", "Unknown Product"),
            category=category,
            score=float(scores[idx]),
            rank=len(recommendations) + 1,
            is_replenishment=metadata.get("is_replenishment", False),
            is_complementary=False,
        ))

    return recommendations


def _get_cold_start_recommendations(request: RecommendationRequest) -> RecommendationResponse:
    """Popularity-based fallback for new users with no interaction history."""
    # Return top popular products, filtered by any request constraints
    return RecommendationResponse(
        user_id=request.user_id,
        recommendations=[],
        model_version=state.model_version,
    )


def _get_complementary_products(
    user_id: str,
    product_id: str,
    num_results: int,
) -> List[RecommendedProduct]:
    """Get products frequently bought with the given product."""
    # In production: lookup co-purchase matrix
    return []


def _get_replenishment_products(
    user_id: str,
    num_results: int,
) -> List[RecommendedProduct]:
    """Get products the user is likely to need to repurchase."""
    # In production: compute replenishment scores for user's purchase history
    return []
