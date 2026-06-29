"""
Tests for the serving layer.
"""
import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import patch, MagicMock
import numpy as np

from src.serving.app import app, state, RecommendationRequest


@pytest.fixture
def mock_models():
    """Mock all model state for testing."""
    state.model_version = "test-v1.0"
    state.product_id_mapping = {i: f"prod_{i}" for i in range(100)}
    state.product_metadata = {
        f"prod_{i}": {
            "name": f"Product {i}",
            "category": ["medications", "beauty", "hygiene", "supplements"][i % 4],
            "is_prescription": i % 10 == 0,
            "is_in_stock": True,
        }
        for i in range(100)
    }
    state.user_features_cache = {
        "user_123": np.random.randn(32).astype(np.float32),
    }
    yield
    # Cleanup
    state.two_tower_model = None
    state.ranker_model = None


@pytest.mark.asyncio
async def test_health_endpoint():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert data["status"] == "healthy"


@pytest.mark.asyncio
async def test_recommendations_cold_start():
    """Test that cold-start users get a valid response."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/recommendations",
            json={
                "user_id": "new_user_no_history",
                "num_recommendations": 10,
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["user_id"] == "new_user_no_history"
    assert isinstance(data["recommendations"], list)


def test_request_validation():
    """Test request model validation."""
    # Valid request
    req = RecommendationRequest(user_id="u1", num_recommendations=10)
    assert req.user_id == "u1"
    assert req.num_recommendations == 10
    assert req.exclude_prescription is False

    # Invalid: num_recommendations too high
    with pytest.raises(Exception):
        RecommendationRequest(user_id="u1", num_recommendations=100)


def test_request_with_filters():
    """Test request with drugstore-specific filters."""
    req = RecommendationRequest(
        user_id="u1",
        num_recommendations=10,
        category_filter="medications",
        exclude_prescription=True,
        exclude_product_ids=["prod_1", "prod_2"],
    )
    assert req.category_filter == "medications"
    assert req.exclude_prescription is True
    assert len(req.exclude_product_ids) == 2


@pytest.mark.asyncio
async def test_complementary_endpoint():
    """Test complementary product recommendations endpoint exists."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/recommendations/complementary",
            params={
                "user_id": "user_123",
                "product_id": "prod_1",
                "num_recommendations": 5,
            },
        )

    # Should not return 404 (endpoint exists)
    assert response.status_code != 404


@pytest.mark.asyncio
async def test_replenishment_endpoint():
    """Test replenishment recommendations endpoint exists."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/recommendations/replenishment",
            params={
                "user_id": "user_123",
                "num_recommendations": 5,
            },
        )

    # Should not return 404 (endpoint exists)
    assert response.status_code != 404
