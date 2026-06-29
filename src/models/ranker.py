"""
LightGBM-based ranking model for the drugstore recommendation system.

Takes candidates from the Two-Tower model and re-ranks them
using richer features including cross-features, contextual signals,
and drugstore-specific business rules.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from sklearn.model_selection import GroupKFold
import mlflow


@dataclass
class RankerConfig:
    objective: str = "lambdarank"
    metric: str = "ndcg"
    ndcg_eval_at: List[int] = field(default_factory=lambda: [5, 10, 20])
    num_leaves: int = 63
    learning_rate: float = 0.05
    n_estimators: int = 500
    min_child_samples: int = 50
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    early_stopping_rounds: int = 50


class RecommendationRanker:
    """
    LambdaMART ranker for re-ordering drugstore product candidates.

    This model takes the top-K candidates from the Two-Tower retrieval
    and produces a final ranked list considering:
    - Two-tower similarity score
    - User-product cross features
    - Contextual features (time, season)
    - Historical CTR and conversion signals
    - Replenishment and complementary signals
    - Business metrics (margin, stock)
    """

    FEATURE_COLUMNS = [
        # From Two-Tower
        "two_tower_score",
        # User features
        "user_activity_score",
        "user_avg_order_value",
        "user_recency_days",
        "user_frequency_30d",
        "user_prescription_ratio",
        "user_brand_loyalty_score",
        # Product features
        "product_popularity_score",
        "product_avg_rating",
        "product_price_tier",
        "product_margin_tier",
        "product_trending_score",
        "product_stock_level",
        "product_is_prescription",
        # Cross features
        "user_category_affinity_match",
        "price_sensitivity_match",
        "brand_preference_match",
        "complementary_score",
        "replenishment_score",
        # Context features
        "hour_of_day",
        "day_of_week",
        "is_weekend",
        "seasonal_relevance",
        # Historical signals
        "historical_ctr",
        "historical_conversion_rate",
        "historical_add_to_cart_rate",
    ]

    def __init__(self, config: RankerConfig):
        self.config = config
        self.model: Optional[lgb.Booster] = None

    def prepare_training_data(
        self,
        candidates_df: pd.DataFrame,
        labels: np.ndarray,
        query_groups: np.ndarray,
    ) -> lgb.Dataset:
        """
        Prepare LightGBM dataset for ranking.

        Args:
            candidates_df: DataFrame with feature columns
            labels: Relevance labels (0-4 scale: view=1, add_to_cart=2, purchase=3, repeat_purchase=4)
            query_groups: Group sizes for each query (user session)
        """
        features = candidates_df[self.FEATURE_COLUMNS].values
        dataset = lgb.Dataset(
            data=features,
            label=labels,
            group=query_groups,
            feature_name=self.FEATURE_COLUMNS,
        )
        return dataset

    def train(
        self,
        train_df: pd.DataFrame,
        train_labels: np.ndarray,
        train_groups: np.ndarray,
        val_df: pd.DataFrame,
        val_labels: np.ndarray,
        val_groups: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Train the ranking model with MLflow tracking.

        Returns:
            Dictionary with training metrics
        """
        train_set = self.prepare_training_data(train_df, train_labels, train_groups)
        val_set = self.prepare_training_data(val_df, val_labels, val_groups)

        params = {
            "objective": self.config.objective,
            "metric": self.config.metric,
            "ndcg_eval_at": self.config.ndcg_eval_at,
            "num_leaves": self.config.num_leaves,
            "learning_rate": self.config.learning_rate,
            "min_child_samples": self.config.min_child_samples,
            "subsample": self.config.subsample,
            "colsample_bytree": self.config.colsample_bytree,
            "verbose": -1,
        }

        callbacks = [
            lgb.early_stopping(self.config.early_stopping_rounds),
            lgb.log_evaluation(50),
        ]

        self.model = lgb.train(
            params=params,
            train_set=train_set,
            num_boost_round=self.config.n_estimators,
            valid_sets=[val_set],
            valid_names=["validation"],
            callbacks=callbacks,
        )

        # Compute final metrics
        metrics = {
            f"ndcg@{k}": self.model.best_score["validation"][f"ndcg@{k}"]
            for k in self.config.ndcg_eval_at
        }
        metrics["best_iteration"] = self.model.best_iteration

        return metrics

    def predict(self, features_df: pd.DataFrame) -> np.ndarray:
        """
        Score candidates for ranking.

        Args:
            features_df: DataFrame with feature columns

        Returns:
            Array of ranking scores (higher = more relevant)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")

        features = features_df[self.FEATURE_COLUMNS].values
        return self.model.predict(features)

    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance for model interpretability."""
        if self.model is None:
            raise ValueError("Model not trained.")

        importance = pd.DataFrame({
            "feature": self.FEATURE_COLUMNS,
            "importance": self.model.feature_importance(importance_type="gain"),
        }).sort_values("importance", ascending=False)

        return importance

    def save(self, path: str):
        """Save model to disk."""
        if self.model is None:
            raise ValueError("No model to save.")
        self.model.save_model(path)

    def load(self, path: str):
        """Load model from disk."""
        self.model = lgb.Booster(model_file=path)


def build_cross_features(user_df: pd.DataFrame, product_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build interaction/cross features between customer and product.

    These capture the relationship between a specific user-product pair
    which the Two-Tower model alone cannot fully express.
    """
    cross_df = user_df.copy()

    # Category affinity match: how much does customer like this product's category
    cross_df["user_category_affinity_match"] = cross_df.apply(
        lambda row: row.get(f"affinity_{row['product_category']}", 0.0),
        axis=1,
    )

    # Price sensitivity match: compare user's avg order value to product price tier
    cross_df["price_sensitivity_match"] = 1.0 - abs(
        cross_df["user_avg_order_value_normalized"] - cross_df["product_price_tier_normalized"]
    )

    # Brand preference match
    cross_df["brand_preference_match"] = cross_df.apply(
        lambda row: row.get(f"brand_pref_{row['product_brand']}", 0.0),
        axis=1,
    )

    return cross_df


def compute_replenishment_score(
    user_purchase_history: pd.DataFrame,
    product_id: str,
    current_date: str,
) -> float:
    """
    Compute how likely a user needs to replenish a specific product.

    Based on their purchase cycle for this product.
    Returns a score 0-1 where 1 = very likely needs to repurchase now.
    """
    product_purchases = user_purchase_history[
        user_purchase_history["product_id"] == product_id
    ].sort_values("order_date")

    if len(product_purchases) < 2:
        return 0.0

    # Calculate average cycle
    dates = pd.to_datetime(product_purchases["order_date"])
    cycles = dates.diff().dropna().dt.days
    avg_cycle = cycles.mean()

    if avg_cycle <= 0:
        return 0.0

    # Days since last purchase
    last_purchase = dates.max()
    days_since = (pd.Timestamp(current_date) - last_purchase).days

    # Score: peaks at 1.0 when days_since == avg_cycle
    score = np.exp(-0.5 * ((days_since - avg_cycle) / (avg_cycle * 0.3)) ** 2)
    return float(np.clip(score, 0.0, 1.0))
