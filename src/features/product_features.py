"""
Product feature engineering pipeline for drugstore e-commerce.
Computes features for pharmaceutical and wellness products.
"""
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window


class ProductFeatureBuilder:
    """Builds product-level features for the drugstore recommendation system."""

    def __init__(self, spark: SparkSession, reference_date: str = None):
        self.spark = spark
        self.reference_date = reference_date

    def build_popularity_features(self, interactions: DataFrame) -> DataFrame:
        """
        Compute product popularity signals.

        Features:
        - product_popularity_score: Log-scaled interaction count (smoothed)
        - product_unique_buyers_30d: Unique customers who bought in 30 days
        - product_trending_score: Recent growth in interactions
        """
        ref_date = F.lit(self.reference_date).cast("date")

        # Overall popularity (log-scaled to reduce skew)
        popularity = (
            interactions
            .filter(F.col("event_date") >= F.date_sub(ref_date, 30))
            .groupBy("product_id")
            .agg(
                F.log1p(F.count("*")).alias("product_popularity_score"),
                F.countDistinct("user_id").alias("product_unique_buyers_30d"),
            )
        )

        # Trending: compare last 7 days vs previous 7 days
        recent = (
            interactions
            .filter(
                (F.col("event_date") >= F.date_sub(ref_date, 7)) &
                (F.col("event_date") <= ref_date)
            )
            .groupBy("product_id")
            .agg(F.count("*").alias("recent_count"))
        )

        previous = (
            interactions
            .filter(
                (F.col("event_date") >= F.date_sub(ref_date, 14)) &
                (F.col("event_date") < F.date_sub(ref_date, 7))
            )
            .groupBy("product_id")
            .agg(F.count("*").alias("previous_count"))
        )

        trending = (
            recent
            .join(previous, on="product_id", how="left")
            .na.fill(1, ["previous_count"])
            .withColumn(
                "product_trending_score",
                (F.col("recent_count") - F.col("previous_count"))
                / (F.col("previous_count") + F.lit(1))
            )
            .select("product_id", "product_trending_score")
        )

        return popularity.join(trending, on="product_id", how="left")

    def build_rating_features(self, ratings: DataFrame) -> DataFrame:
        """
        Compute product rating features with Bayesian smoothing.

        Uses global average as prior to handle products with few ratings.
        """
        global_avg = ratings.agg(F.avg("rating")).collect()[0][0]
        min_reviews = 10  # Minimum reviews for credibility

        return (
            ratings
            .groupBy("product_id")
            .agg(
                F.count("*").alias("review_count"),
                F.avg("rating").alias("raw_avg_rating"),
            )
            .withColumn(
                "product_avg_rating",
                # Bayesian average: (C * m + sum_ratings) / (n + m)
                (F.col("review_count") * F.col("raw_avg_rating") + min_reviews * global_avg)
                / (F.col("review_count") + min_reviews)
            )
            .select("product_id", "product_avg_rating", "review_count")
        )

    def build_catalog_features(self, catalog: DataFrame) -> DataFrame:
        """
        Extract static product catalog features.

        Features:
        - product_category: Main category (medications, beauty, hygiene, etc.)
        - product_subcategory: Subcategory for finer granularity
        - product_price_tier: Price bucket (1=budget, 2=mid, 3=premium)
        - product_margin_tier: Margin bucket for business optimization
        - product_is_prescription: Whether product requires prescription
        - product_brand_tier: Brand reputation level
        """
        return (
            catalog
            .select(
                "product_id",
                "product_category",
                "product_subcategory",
                "price_tier",
                "margin_tier",
                "is_prescription",
                "brand_tier",
            )
            .withColumnRenamed("price_tier", "product_price_tier")
            .withColumnRenamed("margin_tier", "product_margin_tier")
            .withColumnRenamed("is_prescription", "product_is_prescription")
            .withColumnRenamed("brand_tier", "product_brand_tier")
        )

    def build_stock_features(self, inventory: DataFrame) -> DataFrame:
        """
        Compute product stock/availability features.

        Features:
        - product_stock_level: Current stock level (normalized)
        - product_is_in_stock: Binary availability flag
        - product_days_until_stockout: Estimated days until out of stock
        """
        return (
            inventory
            .select(
                "product_id",
                F.col("current_stock").alias("product_stock_level"),
                (F.col("current_stock") > 0).cast("int").alias("product_is_in_stock"),
                F.when(
                    F.col("avg_daily_sales") > 0,
                    F.col("current_stock") / F.col("avg_daily_sales")
                ).otherwise(F.lit(999)).alias("product_days_until_stockout"),
            )
        )

    def build_seasonal_features(self, sales: DataFrame) -> DataFrame:
        """
        Compute seasonal relevance for products.

        Identifies products that peak during certain seasons:
        - Allergy medications in spring
        - Sunscreen in summer
        - Cold/flu meds in winter
        - Vitamins year-round with slight winter peak

        Features:
        - product_seasonal_relevance: How relevant the product is right now (0-1)
        """
        ref_date = F.lit(self.reference_date).cast("date")
        current_month = F.month(ref_date)

        # Calculate monthly sales distribution per product
        monthly_sales = (
            sales
            .withColumn("month", F.month("sale_date"))
            .groupBy("product_id", "month")
            .agg(F.count("*").alias("monthly_count"))
        )

        # Normalize per product to get distribution
        product_total = (
            monthly_sales
            .groupBy("product_id")
            .agg(F.sum("monthly_count").alias("total_sales"))
        )

        seasonal = (
            monthly_sales
            .join(product_total, on="product_id")
            .withColumn(
                "month_share",
                F.col("monthly_count") / F.col("total_sales")
            )
            .filter(F.col("month") == current_month)
            .select("product_id", F.col("month_share").alias("product_seasonal_relevance"))
        )

        return seasonal

    def build_complementary_features(self, order_items: DataFrame) -> DataFrame:
        """
        Compute co-purchase signals between products.

        Products frequently bought together get higher complementary scores.
        Example: shampoo + conditioner, toothbrush + toothpaste.

        Returns:
        - DataFrame with product pairs and their co-purchase strength
        """
        # Self-join on order_id to find co-purchased products
        items_a = order_items.select(
            F.col("order_id"),
            F.col("product_id").alias("product_a"),
        )
        items_b = order_items.select(
            F.col("order_id"),
            F.col("product_id").alias("product_b"),
        )

        co_purchases = (
            items_a
            .join(items_b, on="order_id")
            .filter(F.col("product_a") != F.col("product_b"))
            .groupBy("product_a", "product_b")
            .agg(F.count("*").alias("co_purchase_count"))
        )

        # Normalize by product_a's total appearances
        product_a_counts = (
            order_items
            .groupBy(F.col("product_id").alias("product_a"))
            .agg(F.count("*").alias("total_a"))
        )

        return (
            co_purchases
            .join(product_a_counts, on="product_a")
            .withColumn(
                "complementary_score",
                F.col("co_purchase_count") / F.col("total_a")
            )
            .select("product_a", "product_b", "complementary_score")
        )
