"""
Tests for feature engineering pipelines.
"""
import pytest
from unittest.mock import MagicMock, patch
from pyspark.sql import SparkSession
from pyspark.sql.types import (
    StructType, StructField, StringType, FloatType, DateType, IntegerType, BooleanType
)
from datetime import date

from src.features.user_features import UserFeatureBuilder
from src.features.product_features import ProductFeatureBuilder


@pytest.fixture(scope="session")
def spark():
    """Create a local SparkSession for testing."""
    return (
        SparkSession.builder
        .master("local[2]")
        .appName("test_features")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )


@pytest.fixture
def sample_interactions(spark):
    """Create sample customer interaction data."""
    schema = StructType([
        StructField("user_id", StringType(), False),
        StructField("product_id", StringType(), False),
        StructField("product_category", StringType(), False),
        StructField("event_date", DateType(), False),
    ])
    data = [
        ("user_1", "prod_1", "medications", date(2025, 5, 1)),
        ("user_1", "prod_2", "medications", date(2025, 5, 5)),
        ("user_1", "prod_3", "beauty", date(2025, 5, 10)),
        ("user_1", "prod_4", "hygiene", date(2025, 5, 12)),
        ("user_2", "prod_1", "medications", date(2025, 5, 2)),
        ("user_2", "prod_5", "supplements", date(2025, 5, 8)),
        ("user_2", "prod_6", "beauty", date(2025, 5, 11)),
    ]
    return spark.createDataFrame(data, schema)


@pytest.fixture
def sample_orders(spark):
    """Create sample order data."""
    schema = StructType([
        StructField("user_id", StringType(), False),
        StructField("order_id", StringType(), False),
        StructField("product_id", StringType(), False),
        StructField("order_total", FloatType(), False),
        StructField("order_date", DateType(), False),
        StructField("is_prescription", BooleanType(), False),
        StructField("brand", StringType(), False),
    ])
    data = [
        ("user_1", "ord_1", "prod_1", 45.90, date(2025, 5, 1), True, "Medley"),
        ("user_1", "ord_2", "prod_2", 32.50, date(2025, 5, 5), False, "Medley"),
        ("user_1", "ord_3", "prod_3", 89.90, date(2025, 5, 10), False, "LOreal"),
        ("user_2", "ord_4", "prod_1", 45.90, date(2025, 5, 2), True, "Medley"),
        ("user_2", "ord_5", "prod_5", 120.00, date(2025, 5, 8), False, "Centrum"),
    ]
    return spark.createDataFrame(data, schema)


@pytest.fixture
def sample_ratings(spark):
    """Create sample product rating data."""
    schema = StructType([
        StructField("product_id", StringType(), False),
        StructField("user_id", StringType(), False),
        StructField("rating", FloatType(), False),
    ])
    data = [
        ("prod_1", "user_1", 4.5),
        ("prod_1", "user_2", 4.0),
        ("prod_1", "user_3", 5.0),
        ("prod_2", "user_1", 3.5),
        ("prod_2", "user_4", 4.0),
        ("prod_3", "user_1", 5.0),
    ]
    return spark.createDataFrame(data, schema)


class TestUserFeatureBuilder:
    def test_build_activity_features(self, spark, sample_interactions):
        builder = UserFeatureBuilder(spark, reference_date="2025-05-15")
        result = builder.build_activity_features(sample_interactions)

        result_df = result.toPandas()
        assert "user_frequency_30d" in result_df.columns
        assert "user_recency_days" in result_df.columns
        assert "user_activity_score" in result_df.columns
        assert len(result_df) == 2  # Two unique users

    def test_build_category_affinity(self, spark, sample_interactions):
        builder = UserFeatureBuilder(spark, reference_date="2025-05-15")
        result = builder.build_category_affinity(sample_interactions)

        result_df = result.toPandas()
        assert "user_id" in result_df.columns
        assert len(result_df) == 2

    def test_build_purchase_features(self, spark, sample_orders):
        builder = UserFeatureBuilder(spark, reference_date="2025-05-15")
        result = builder.build_purchase_features(sample_orders)

        result_df = result.toPandas()
        assert "user_avg_order_value" in result_df.columns
        assert "user_total_spend_30d" in result_df.columns

        user_1 = result_df[result_df["user_id"] == "user_1"]
        expected_avg = (45.90 + 32.50 + 89.90) / 3
        assert abs(user_1["user_avg_order_value"].values[0] - expected_avg) < 0.01

    def test_build_prescription_features(self, spark, sample_orders):
        builder = UserFeatureBuilder(spark, reference_date="2025-05-15")
        result = builder.build_prescription_features(sample_orders)

        result_df = result.toPandas()
        assert "user_prescription_ratio" in result_df.columns

        # user_1 has 1 prescription out of 3 orders
        user_1 = result_df[result_df["user_id"] == "user_1"]
        assert abs(user_1["user_prescription_ratio"].values[0] - 1 / 3) < 0.01

    def test_build_brand_loyalty_features(self, spark, sample_orders):
        builder = UserFeatureBuilder(spark, reference_date="2025-05-15")
        result = builder.build_brand_loyalty_features(sample_orders)

        result_df = result.toPandas()
        assert "user_brand_loyalty_score" in result_df.columns
        # All scores should be between 0 and 1
        assert (result_df["user_brand_loyalty_score"] >= 0).all()
        assert (result_df["user_brand_loyalty_score"] <= 1).all()


class TestProductFeatureBuilder:
    def test_build_popularity_features(self, spark, sample_interactions):
        builder = ProductFeatureBuilder(spark, reference_date="2025-05-15")
        result = builder.build_popularity_features(sample_interactions)

        result_df = result.toPandas()
        assert "product_popularity_score" in result_df.columns
        assert "product_unique_buyers_30d" in result_df.columns

        # prod_1 has interactions from 2 users
        prod_1 = result_df[result_df["product_id"] == "prod_1"]
        assert prod_1["product_unique_buyers_30d"].values[0] == 2

    def test_build_rating_features(self, spark, sample_ratings):
        builder = ProductFeatureBuilder(spark, reference_date="2025-05-15")
        result = builder.build_rating_features(sample_ratings)

        result_df = result.toPandas()
        assert "product_avg_rating" in result_df.columns
        assert "review_count" in result_df.columns

        # prod_1 has 3 reviews
        prod_1 = result_df[result_df["product_id"] == "prod_1"]
        assert prod_1["review_count"].values[0] == 3
