"""
User feature engineering pipeline for drugstore e-commerce.
Processes raw customer interaction and purchase data into ML-ready features using PySpark.
"""
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from datetime import datetime, timedelta


class UserFeatureBuilder:
    """Builds customer-level features for the drugstore recommendation system."""

    def __init__(self, spark: SparkSession, reference_date: str = None):
        self.spark = spark
        self.reference_date = reference_date or datetime.now().strftime("%Y-%m-%d")

    def build_activity_features(self, interactions: DataFrame) -> DataFrame:
        """
        Compute customer activity features from browsing and purchase history.

        Features:
        - user_frequency_30d: Number of interactions in last 30 days
        - user_recency_days: Days since last interaction
        - user_activity_score: Weighted activity score (recent actions weighted higher)
        """
        ref_date = F.lit(self.reference_date).cast("date")

        window_30d = (
            interactions
            .filter(
                F.col("event_date") >= F.date_sub(ref_date, 30)
            )
            .groupBy("user_id")
            .agg(
                F.count("*").alias("user_frequency_30d"),
                F.datediff(ref_date, F.max("event_date")).alias("user_recency_days"),
            )
        )

        # Weighted activity: more recent actions count more
        decay_factor = 0.95
        activity_score = (
            interactions
            .filter(F.col("event_date") >= F.date_sub(ref_date, 90))
            .withColumn(
                "days_ago",
                F.datediff(ref_date, F.col("event_date"))
            )
            .withColumn(
                "weight",
                F.pow(F.lit(decay_factor), F.col("days_ago"))
            )
            .groupBy("user_id")
            .agg(F.sum("weight").alias("user_activity_score"))
        )

        return window_30d.join(activity_score, on="user_id", how="left")

    def build_category_affinity(self, interactions: DataFrame) -> DataFrame:
        """
        Compute customer affinity scores per product category.

        Categories include: medications, beauty, hygiene, supplements,
        baby_care, personal_care, health_devices, etc.

        Returns a user x category matrix with normalized interaction counts.
        """
        category_counts = (
            interactions
            .groupBy("user_id", "product_category")
            .agg(F.count("*").alias("category_count"))
        )

        # Normalize per user
        user_total = (
            category_counts
            .groupBy("user_id")
            .agg(F.sum("category_count").alias("total_count"))
        )

        normalized = (
            category_counts
            .join(user_total, on="user_id")
            .withColumn(
                "category_affinity",
                F.col("category_count") / F.col("total_count")
            )
            .select("user_id", "product_category", "category_affinity")
        )

        # Pivot to get one column per category
        pivoted = (
            normalized
            .groupBy("user_id")
            .pivot("product_category")
            .agg(F.first("category_affinity"))
            .na.fill(0.0)
        )

        return pivoted

    def build_purchase_features(self, orders: DataFrame) -> DataFrame:
        """
        Compute purchase-based customer features.

        Features:
        - user_avg_order_value: Average order value
        - user_total_spend_30d: Total spend in last 30 days
        - user_order_count_30d: Number of orders in 30 days
        """
        ref_date = F.lit(self.reference_date).cast("date")

        return (
            orders
            .filter(F.col("order_date") >= F.date_sub(ref_date, 30))
            .groupBy("user_id")
            .agg(
                F.avg("order_total").alias("user_avg_order_value"),
                F.sum("order_total").alias("user_total_spend_30d"),
                F.count("*").alias("user_order_count_30d"),
            )
        )

    def build_prescription_features(self, orders: DataFrame) -> DataFrame:
        """
        Compute prescription vs OTC purchase ratio.

        Features:
        - user_prescription_ratio: Fraction of purchases that are prescription items
        - user_otc_ratio: Fraction of purchases that are over-the-counter
        """
        ref_date = F.lit(self.reference_date).cast("date")

        order_items = (
            orders
            .filter(F.col("order_date") >= F.date_sub(ref_date, 90))
        )

        return (
            order_items
            .groupBy("user_id")
            .agg(
                F.avg(F.col("is_prescription").cast("int")).alias("user_prescription_ratio"),
                (F.lit(1.0) - F.avg(F.col("is_prescription").cast("int"))).alias("user_otc_ratio"),
            )
        )

    def build_brand_loyalty_features(self, orders: DataFrame) -> DataFrame:
        """
        Compute brand loyalty score.

        A user who repeatedly buys the same brands has high loyalty.
        Features:
        - user_brand_loyalty_score: Herfindahl index of brand purchases (higher = more concentrated)
        """
        ref_date = F.lit(self.reference_date).cast("date")

        brand_counts = (
            orders
            .filter(F.col("order_date") >= F.date_sub(ref_date, 180))
            .groupBy("user_id", "brand")
            .agg(F.count("*").alias("brand_count"))
        )

        user_totals = (
            brand_counts
            .groupBy("user_id")
            .agg(F.sum("brand_count").alias("total_purchases"))
        )

        # Herfindahl index: sum of squared market shares
        loyalty = (
            brand_counts
            .join(user_totals, on="user_id")
            .withColumn("share", F.col("brand_count") / F.col("total_purchases"))
            .withColumn("share_squared", F.pow(F.col("share"), 2))
            .groupBy("user_id")
            .agg(F.sum("share_squared").alias("user_brand_loyalty_score"))
        )

        return loyalty

    def build_replenishment_features(self, orders: DataFrame) -> DataFrame:
        """
        Identify products that customers buy repeatedly (replenishment patterns).

        Features:
        - user_has_replenishment_pattern: Whether user has recurring purchases
        - user_avg_repurchase_cycle_days: Average days between repurchases
        """
        ref_date = F.lit(self.reference_date).cast("date")

        window = Window.partitionBy("user_id", "product_id").orderBy("order_date")

        repeat_purchases = (
            orders
            .filter(F.col("order_date") >= F.date_sub(ref_date, 180))
            .withColumn("prev_order_date", F.lag("order_date").over(window))
            .filter(F.col("prev_order_date").isNotNull())
            .withColumn(
                "days_between",
                F.datediff(F.col("order_date"), F.col("prev_order_date"))
            )
        )

        return (
            repeat_purchases
            .groupBy("user_id")
            .agg(
                F.lit(True).alias("user_has_replenishment_pattern"),
                F.avg("days_between").alias("user_avg_repurchase_cycle_days"),
            )
        )
