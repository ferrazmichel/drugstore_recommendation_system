"""
Tests for ML models.
"""
import pytest
import torch
import numpy as np
import pandas as pd

from src.models.two_tower import TwoTowerModel, TwoTowerConfig
from src.models.ranker import RecommendationRanker, RankerConfig, compute_replenishment_score


class TestTwoTowerModel:
    @pytest.fixture
    def model(self):
        config = TwoTowerConfig(
            user_feature_dim=32,
            item_feature_dim=24,
            embedding_dim=64,
            hidden_layers=[128, 64],
            dropout=0.1,
            temperature=0.05,
        )
        return TwoTowerModel(config)

    def test_forward_shape(self, model):
        batch_size = 16
        user_features = torch.randn(batch_size, 32)
        item_features = torch.randn(batch_size, 24)

        user_emb, item_emb = model(user_features, item_features)

        assert user_emb.shape == (batch_size, 64)
        assert item_emb.shape == (batch_size, 64)

    def test_embeddings_normalized(self, model):
        user_features = torch.randn(8, 32)
        item_features = torch.randn(8, 24)

        user_emb, item_emb = model(user_features, item_features)

        # Check L2 norm is approximately 1
        user_norms = torch.norm(user_emb, p=2, dim=1)
        item_norms = torch.norm(item_emb, p=2, dim=1)

        assert torch.allclose(user_norms, torch.ones(8), atol=1e-5)
        assert torch.allclose(item_norms, torch.ones(8), atol=1e-5)

    def test_loss_computation(self, model):
        user_features = torch.randn(16, 32)
        item_features = torch.randn(16, 24)

        user_emb, item_emb = model(user_features, item_features)
        loss = model.compute_loss(user_emb, item_emb)

        assert loss.item() > 0
        assert loss.requires_grad

    def test_get_user_embedding_no_grad(self, model):
        user_features = torch.randn(4, 32)
        embedding = model.get_user_embedding(user_features)

        assert not embedding.requires_grad
        assert embedding.shape == (4, 64)

    def test_get_item_embedding_no_grad(self, model):
        item_features = torch.randn(4, 24)
        embedding = model.get_item_embedding(item_features)

        assert not embedding.requires_grad
        assert embedding.shape == (4, 64)


class TestRanker:
    def test_ranker_config_defaults(self):
        config = RankerConfig()
        assert config.objective == "lambdarank"
        assert config.ndcg_eval_at == [5, 10, 20]
        assert config.num_leaves == 63

    def test_ranker_feature_columns(self):
        config = RankerConfig()
        ranker = RecommendationRanker(config)

        # Verify drugstore-specific features are present
        assert "replenishment_score" in ranker.FEATURE_COLUMNS
        assert "complementary_score" in ranker.FEATURE_COLUMNS
        assert "product_is_prescription" in ranker.FEATURE_COLUMNS
        assert "product_margin_tier" in ranker.FEATURE_COLUMNS
        assert "seasonal_relevance" in ranker.FEATURE_COLUMNS
        assert "historical_add_to_cart_rate" in ranker.FEATURE_COLUMNS

    def test_predict_raises_without_training(self):
        config = RankerConfig()
        ranker = RecommendationRanker(config)

        with pytest.raises(ValueError, match="Model not trained"):
            ranker.predict(pd.DataFrame())

    def test_save_raises_without_model(self):
        config = RankerConfig()
        ranker = RecommendationRanker(config)

        with pytest.raises(ValueError, match="No model to save"):
            ranker.save("/tmp/test.lgb")


class TestReplenishmentScore:
    def test_no_purchase_history(self):
        history = pd.DataFrame(columns=["product_id", "order_date"])
        score = compute_replenishment_score(history, "prod_1", "2025-06-01")
        assert score == 0.0

    def test_single_purchase(self):
        history = pd.DataFrame({
            "product_id": ["prod_1"],
            "order_date": ["2025-05-01"],
        })
        score = compute_replenishment_score(history, "prod_1", "2025-06-01")
        assert score == 0.0  # Need at least 2 purchases

    def test_replenishment_at_cycle(self):
        # User buys every 30 days, currently at day 30 since last purchase
        history = pd.DataFrame({
            "product_id": ["prod_1", "prod_1", "prod_1"],
            "order_date": ["2025-03-01", "2025-04-01", "2025-05-01"],
        })
        score = compute_replenishment_score(history, "prod_1", "2025-05-31")
        # Should be close to 1.0 since we're at the cycle point
        assert score > 0.7

    def test_replenishment_too_early(self):
        # User buys every 30 days, only 5 days since last purchase
        history = pd.DataFrame({
            "product_id": ["prod_1", "prod_1", "prod_1"],
            "order_date": ["2025-03-01", "2025-04-01", "2025-05-01"],
        })
        score = compute_replenishment_score(history, "prod_1", "2025-05-06")
        # Should be low since it's too early
        assert score < 0.3
