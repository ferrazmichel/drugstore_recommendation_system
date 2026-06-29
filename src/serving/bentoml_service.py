"""
BentoML-based optimized model serving for the Two-Tower recommendation model.

Advantages over plain FastAPI:
- Adaptive batching: Automatically batches concurrent requests for GPU efficiency
- Model runners: Optimized inference with configurable workers
- Built-in model versioning and packaging
- Native support for TorchScript, ONNX, and Triton
- GPU memory management and multi-model serving

This module shows how to serve the Two-Tower model with BentoML
for production-grade latency and throughput.
"""
import numpy as np
import torch
import bentoml
from bentoml.io import JSON, NumpyNdarray
from typing import List, Dict
import faiss
import logging

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# Step 1: Save models to BentoML Model Store
# ─────────────────────────────────────────────────────────────────

def save_two_tower_model(model, model_name: str = "drugstore_two_tower"):
    """
    Save the trained Two-Tower model to BentoML's model store.

    Call this after training:
        save_two_tower_model(trained_model)
    """
    # Save as TorchScript for optimized inference
    # TorchScript removes Python overhead and enables graph optimizations
    scripted_user_tower = torch.jit.script(model.user_tower)
    scripted_item_tower = torch.jit.script(model.item_tower)

    bentoml.torchscript.save_model(
        f"{model_name}_user_tower",
        scripted_user_tower,
        signatures={"__call__": {"batchable": True, "batch_dim": 0}},
    )

    bentoml.torchscript.save_model(
        f"{model_name}_item_tower",
        scripted_item_tower,
        signatures={"__call__": {"batchable": True, "batch_dim": 0}},
    )

    logger.info(f"Saved models: {model_name}_user_tower, {model_name}_item_tower")


# ─────────────────────────────────────────────────────────────────
# Step 2: Define BentoML Runners (optimized model inference)
# ─────────────────────────────────────────────────────────────────

# Runners handle:
# - Adaptive batching (combines multiple requests for efficient GPU use)
# - Resource allocation (CPU/GPU workers)
# - Automatic scaling
user_tower_runner = bentoml.torchscript.get("drugstore_two_tower_user_tower:latest").to_runner()
item_tower_runner = bentoml.torchscript.get("drugstore_two_tower_item_tower:latest").to_runner()


# ─────────────────────────────────────────────────────────────────
# Step 3: Define BentoML Service
# ─────────────────────────────────────────────────────────────────

svc = bentoml.Service(
    "drugstore_recommendation_service",
    runners=[user_tower_runner, item_tower_runner],
)


@svc.api(
    input=JSON(),
    output=JSON(),
    route="/recommendations",
)
async def get_recommendations(request: dict) -> dict:
    """
    Get product recommendations with optimized batching.

    BentoML automatically batches concurrent requests:
    - If 50 users request simultaneously, their features are batched
      into one GPU forward pass instead of 50 separate passes.
    - Configurable max_batch_size and max_latency_ms.
    """
    user_id = request["user_id"]
    num_recommendations = request.get("num_recommendations", 10)

    # Get user features (from feature store or cache)
    user_features = _get_user_features(user_id)
    if user_features is None:
        return {"user_id": user_id, "recommendations": [], "model_version": "cold_start"}

    # Compute user embedding with adaptive batching
    # BentoML batches this call with other concurrent requests automatically
    user_features_tensor = np.array(user_features, dtype=np.float32).reshape(1, -1)
    user_embedding = await user_tower_runner.async_run(user_features_tensor)

    # Retrieve candidates from FAISS index
    candidates = _retrieve_candidates(user_embedding, top_k=100)

    # Score and rank
    recommendations = _rank_candidates(candidates, num_recommendations)

    return {
        "user_id": user_id,
        "recommendations": recommendations,
        "model_version": "bentoml-v1.0",
    }


@svc.api(
    input=NumpyNdarray(dtype="float32", shape=(-1, 128)),
    output=NumpyNdarray(dtype="float32"),
    route="/embeddings/user",
)
async def compute_user_embeddings(features: np.ndarray) -> np.ndarray:
    """
    Batch compute user embeddings.

    Useful for:
    - Offline batch scoring
    - Rebuilding user embedding cache
    - A/B test analytics
    """
    embeddings = await user_tower_runner.async_run(features)
    return embeddings


@svc.api(
    input=NumpyNdarray(dtype="float32", shape=(-1, 128)),
    output=NumpyNdarray(dtype="float32"),
    route="/embeddings/product",
)
async def compute_product_embeddings(features: np.ndarray) -> np.ndarray:
    """
    Batch compute product embeddings.

    Useful for:
    - Building/rebuilding the FAISS ANN index
    - Adding new products to the index
    """
    embeddings = await item_tower_runner.async_run(features)
    return embeddings


@svc.api(input=JSON(), output=JSON(), route="/health")
async def health_check(request: dict) -> dict:
    return {"status": "healthy", "serving": "bentoml"}


# ─────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────

def _get_user_features(user_id: str):
    """Fetch user features from feature store."""
    # In production: Feast online store lookup
    return None


def _retrieve_candidates(user_embedding: np.ndarray, top_k: int = 100):
    """Retrieve candidates from FAISS."""
    # In production: FAISS index search
    return []


def _rank_candidates(candidates: list, num_results: int):
    """Re-rank candidates with LightGBM."""
    # In production: LightGBM scoring
    return candidates[:num_results]
