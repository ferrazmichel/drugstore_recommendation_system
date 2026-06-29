"""
Feast Feature Store integration for the drugstore recommendation system.

This module defines feature views and entity definitions for serving
consistent features between training and inference.

Feast ensures:
- Feature consistency between offline (training) and online (serving)
- Point-in-time correctness (no future data leakage)
- Feature versioning and lineage tracking
- Low-latency online feature retrieval
"""
from datetime import timedelta

from feast import (
    Entity,
    FeatureService,
    FeatureView,
    Field,
    FileSource,
    PushSource,
    RequestSource,
)
from feast.on_demand_feature_view import on_demand_feature_view
from feast.types import Float32, Float64, Int64, String, Bool
import pandas as pd


# ─────────────────────────────────────────────────────────────────
# Entities
# ─────────────────────────────────────────────────────────────────

customer = Entity(
    name="customer",
    join_keys=["user_id"],
    description="A drugstore e-commerce customer",
)

product = Entity(
    name="product",
    join_keys=["product_id"],
    description="A drugstore product (medication, beauty, hygiene, etc.)",
)


# ─────────────────────────────────────────────────────────────────
# Data Sources
# ─────────────────────────────────────────────────────────────────

# Offline sources (batch, used for training)
customer_activity_source = FileSource(
    name="customer_activity_source",
    path="data/customer_activity_features.parquet",
    timestamp_field="feature_timestamp",
)

product_features_source = FileSource(
    name="product_features_source",
    path="data/product_features.parquet",
    timestamp_field="feature_timestamp",
)

# Online source (push-based, for real-time updates)
customer_realtime_source = PushSource(
    name="customer_realtime_source",
    batch_source=customer_activity_source,
)


# ─────────────────────────────────────────────────────────────────
# Feature Views
# ─────────────────────────────────────────────────────────────────

customer_activity_fv = FeatureView(
    name="customer_activity_features",
    entities=[customer],
    ttl=timedelta(hours=24),  # Features are refreshed daily
    schema=[
        Field(name="user_frequency_30d", dtype=Int64),
        Field(name="user_recency_days", dtype=Int64),
        Field(name="user_activity_score", dtype=Float64),
        Field(name="user_avg_order_value", dtype=Float64),
        Field(name="user_total_spend_30d", dtype=Float64),
        Field(name="user_prescription_ratio", dtype=Float64),
        Field(name="user_brand_loyalty_score", dtype=Float64),
        Field(name="user_has_replenishment_pattern", dtype=Bool),
        Field(name="user_avg_repurchase_cycle_days", dtype=Float64),
    ],
    online=True,  # Materialize to online store for real-time serving
    source=customer_activity_source,
    tags={"team": "ml-platform", "domain": "recommendations"},
)

customer_category_affinity_fv = FeatureView(
    name="customer_category_affinity",
    entities=[customer],
    ttl=timedelta(hours=24),
    schema=[
        Field(name="affinity_medications", dtype=Float64),
        Field(name="affinity_beauty", dtype=Float64),
        Field(name="affinity_hygiene", dtype=Float64),
        Field(name="affinity_supplements", dtype=Float64),
        Field(name="affinity_baby_care", dtype=Float64),
        Field(name="affinity_personal_care", dtype=Float64),
        Field(name="affinity_health_devices", dtype=Float64),
    ],
    online=True,
    source=customer_activity_source,
    tags={"team": "ml-platform", "domain": "recommendations"},
)

product_features_fv = FeatureView(
    name="product_features",
    entities=[product],
    ttl=timedelta(hours=6),  # Products change more frequently (stock, price)
    schema=[
        Field(name="product_category", dtype=String),
        Field(name="product_subcategory", dtype=String),
        Field(name="product_popularity_score", dtype=Float64),
        Field(name="product_avg_rating", dtype=Float64),
        Field(name="product_price_tier", dtype=Int64),
        Field(name="product_margin_tier", dtype=Int64),
        Field(name="product_is_prescription", dtype=Bool),
        Field(name="product_trending_score", dtype=Float64),
        Field(name="product_stock_level", dtype=Int64),
        Field(name="product_is_in_stock", dtype=Bool),
        Field(name="product_seasonal_relevance", dtype=Float64),
        Field(name="product_brand_tier", dtype=Int64),
    ],
    online=True,
    source=product_features_source,
    tags={"team": "ml-platform", "domain": "recommendations"},
)


# ─────────────────────────────────────────────────────────────────
# On-Demand Feature Views (computed at request time)
# ─────────────────────────────────────────────────────────────────

request_source = RequestSource(
    name="request_features",
    schema=[
        Field(name="hour_of_day", dtype=Int64),
        Field(name="day_of_week", dtype=Int64),
    ],
)


@on_demand_feature_view(
    sources=[customer_activity_fv, product_features_fv, request_source],
    schema=[
        Field(name="is_weekend", dtype=Bool),
        Field(name="price_sensitivity_match", dtype=Float64),
    ],
)
def on_demand_cross_features(inputs: pd.DataFrame) -> pd.DataFrame:
    """
    Compute cross-features at request time.
    These depend on both user and item and can't be pre-computed.
    """
    df = pd.DataFrame()

    # Weekend flag
    df["is_weekend"] = inputs["day_of_week"].isin([5, 6])

    # Price sensitivity: users with low avg order value prefer budget products
    user_spend_normalized = inputs["user_avg_order_value"] / 200.0  # Normalize to ~[0, 1]
    product_price_normalized = inputs["product_price_tier"] / 3.0
    df["price_sensitivity_match"] = 1.0 - abs(user_spend_normalized - product_price_normalized)

    return df


# ─────────────────────────────────────────────────────────────────
# Feature Services (bundles of features for specific use cases)
# ─────────────────────────────────────────────────────────────────

recommendation_feature_service = FeatureService(
    name="recommendation_features",
    features=[
        customer_activity_fv,
        customer_category_affinity_fv,
        product_features_fv,
        on_demand_cross_features,
    ],
    description="All features needed for the recommendation serving pipeline",
    tags={"team": "ml-platform"},
)
