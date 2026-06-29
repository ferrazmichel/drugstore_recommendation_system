"""
Feast Feature Store client for the recommendation serving layer.

Provides a unified interface for fetching features from Feast,
both for online (real-time) and offline (batch training) use cases.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime
import logging

try:
    from feast import FeatureStore
    FEAST_AVAILABLE = True
except ImportError:
    FEAST_AVAILABLE = False

logger = logging.getLogger(__name__)


class FeatureStoreClient:
    """
    Client for interacting with Feast Feature Store.

    Provides:
    - Online feature retrieval for real-time serving
    - Offline feature retrieval for training data generation
    - Feature materialization orchestration
    """

    def __init__(self, repo_path: str = "src/feature_store"):
        if not FEAST_AVAILABLE:
            raise ImportError("Feast is not installed. Run: pip install feast")
        self.store = FeatureStore(repo_path=repo_path)

    def get_online_features_for_user(self, user_id: str) -> Dict[str, np.ndarray]:
        """
        Fetch real-time customer features from Feast online store.

        Used during inference to get up-to-date user features.

        Args:
            user_id: Customer identifier

        Returns:
            Dictionary of feature name -> value
        """
        entity_rows = [{"user_id": user_id}]

        feature_vector = self.store.get_online_features(
            features=[
                "customer_activity_features:user_frequency_30d",
                "customer_activity_features:user_recency_days",
                "customer_activity_features:user_activity_score",
                "customer_activity_features:user_avg_order_value",
                "customer_activity_features:user_prescription_ratio",
                "customer_activity_features:user_brand_loyalty_score",
                "customer_category_affinity:affinity_medications",
                "customer_category_affinity:affinity_beauty",
                "customer_category_affinity:affinity_hygiene",
                "customer_category_affinity:affinity_supplements",
            ],
            entity_rows=entity_rows,
        ).to_dict()

        # Convert to numpy array (remove the list wrapper from Feast)
        return {k: v[0] for k, v in feature_vector.items() if k != "user_id"}

    def get_online_features_for_products(
        self, product_ids: List[str]
    ) -> pd.DataFrame:
        """
        Fetch real-time product features from Feast online store.

        Used during inference to get product features for candidate scoring.

        Args:
            product_ids: List of product identifiers

        Returns:
            DataFrame with product features
        """
        entity_rows = [{"product_id": pid} for pid in product_ids]

        feature_vector = self.store.get_online_features(
            features=[
                "product_features:product_category",
                "product_features:product_popularity_score",
                "product_features:product_avg_rating",
                "product_features:product_price_tier",
                "product_features:product_margin_tier",
                "product_features:product_is_prescription",
                "product_features:product_trending_score",
                "product_features:product_stock_level",
                "product_features:product_is_in_stock",
                "product_features:product_seasonal_relevance",
            ],
            entity_rows=entity_rows,
        )

        return feature_vector.to_df()

    def get_training_data(
        self,
        entity_df: pd.DataFrame,
        feature_service: str = "recommendation_features",
    ) -> pd.DataFrame:
        """
        Get point-in-time correct features for training.

        Uses Feast's offline store to join features as they existed
        at the time of each interaction (prevents data leakage).

        Args:
            entity_df: DataFrame with columns [user_id, product_id, event_timestamp]
            feature_service: Name of the Feast feature service to use

        Returns:
            DataFrame with all training features joined correctly
        """
        training_df = self.store.get_historical_features(
            entity_df=entity_df,
            features=self.store.get_feature_service(feature_service),
        ).to_df()

        logger.info(
            f"Retrieved training data: {len(training_df)} rows, "
            f"{len(training_df.columns)} features"
        )

        return training_df

    def materialize_features(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ):
        """
        Materialize features from offline store to online store.

        This should be run periodically (e.g., via Airflow/GitHub Actions)
        to keep the online store fresh.

        Args:
            start_date: Start of materialization window
            end_date: End of materialization window (default: now)
        """
        if end_date is None:
            end_date = datetime.now()
        if start_date is None:
            from datetime import timedelta
            start_date = end_date - timedelta(days=1)

        logger.info(f"Materializing features from {start_date} to {end_date}")
        self.store.materialize(start_date=start_date, end_date=end_date)
        logger.info("Materialization complete")

    def push_realtime_features(self, user_id: str, features: Dict[str, float]):
        """
        Push real-time feature updates to the online store.

        Used for streaming feature updates (e.g., after a purchase event).

        Args:
            user_id: Customer identifier
            features: Dictionary of feature updates
        """
        from feast.data_source import PushMode

        push_df = pd.DataFrame([{
            "user_id": user_id,
            "feature_timestamp": datetime.now(),
            **features,
        }])

        self.store.push(
            push_source_name="customer_realtime_source",
            df=push_df,
            to=PushMode.ONLINE,
        )
        logger.info(f"Pushed real-time features for user {user_id}")
