"""
Model monitoring: drift detection and performance tracking
for the drugstore product recommendation system.

Monitors:
1. Feature drift (input distribution changes)
2. Prediction drift (score distribution changes)
3. Online metric degradation (CTR, conversion, add-to-cart rate)
4. Catalog drift (new products, discontinued products)
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Optional
from scipy import stats
import logging

logger = logging.getLogger(__name__)


@dataclass
class DriftResult:
    feature_name: str
    statistic: float
    p_value: float
    is_drifted: bool
    drift_type: str  # "feature", "prediction", or "catalog"


class DriftDetector:
    """
    Statistical drift detector for ML model monitoring.

    Uses KS-test for continuous features and chi-squared for categorical.
    Tracks drift over time and triggers alerts when thresholds are exceeded.
    """

    def __init__(self, significance_level: float = 0.05, min_samples: int = 1000):
        self.significance_level = significance_level
        self.min_samples = min_samples
        self.reference_distributions: Dict[str, np.ndarray] = {}

    def set_reference(self, feature_name: str, reference_data: np.ndarray):
        """Set reference distribution (typically from training data)."""
        self.reference_distributions[feature_name] = reference_data

    def detect_drift(
        self,
        feature_name: str,
        current_data: np.ndarray,
    ) -> DriftResult:
        """
        Detect drift using Kolmogorov-Smirnov test.

        Args:
            feature_name: Name of the feature to check
            current_data: Current production data sample

        Returns:
            DriftResult with statistical test results
        """
        if feature_name not in self.reference_distributions:
            raise ValueError(f"No reference distribution for feature: {feature_name}")

        if len(current_data) < self.min_samples:
            logger.warning(
                f"Insufficient samples for {feature_name}: "
                f"{len(current_data)} < {self.min_samples}"
            )
            return DriftResult(
                feature_name=feature_name,
                statistic=0.0,
                p_value=1.0,
                is_drifted=False,
                drift_type="feature",
            )

        reference = self.reference_distributions[feature_name]
        statistic, p_value = stats.ks_2samp(reference, current_data)

        return DriftResult(
            feature_name=feature_name,
            statistic=statistic,
            p_value=p_value,
            is_drifted=p_value < self.significance_level,
            drift_type="feature",
        )

    def detect_all_drift(
        self,
        current_data: Dict[str, np.ndarray],
    ) -> List[DriftResult]:
        """Run drift detection on all monitored features."""
        results = []
        for feature_name, data in current_data.items():
            if feature_name in self.reference_distributions:
                result = self.detect_drift(feature_name, data)
                results.append(result)
                if result.is_drifted:
                    logger.warning(
                        f"DRIFT DETECTED: {feature_name} "
                        f"(KS={result.statistic:.4f}, p={result.p_value:.6f})"
                    )
        return results

    def detect_categorical_drift(
        self,
        feature_name: str,
        reference_counts: Dict[str, int],
        current_counts: Dict[str, int],
    ) -> DriftResult:
        """
        Detect drift in categorical features using chi-squared test.

        Useful for product category distribution shifts.
        """
        all_categories = set(reference_counts.keys()) | set(current_counts.keys())
        ref_values = [reference_counts.get(c, 0) for c in all_categories]
        cur_values = [current_counts.get(c, 0) for c in all_categories]

        # Normalize to proportions
        ref_total = sum(ref_values)
        cur_total = sum(cur_values)

        if ref_total == 0 or cur_total == 0:
            return DriftResult(
                feature_name=feature_name,
                statistic=0.0,
                p_value=1.0,
                is_drifted=False,
                drift_type="catalog",
            )

        ref_expected = [v / ref_total * cur_total for v in ref_values]
        statistic, p_value = stats.chisquare(cur_values, f_exp=ref_expected)

        return DriftResult(
            feature_name=feature_name,
            statistic=statistic,
            p_value=p_value,
            is_drifted=p_value < self.significance_level,
            drift_type="catalog",
        )


class PerformanceMonitor:
    """
    Monitors online model performance metrics for the drugstore recommender.

    Tracks CTR, conversion rate, add-to-cart rate, and revenue per recommendation.
    Detects significant degradation and triggers alerts.
    """

    def __init__(self, window_size: int = 24, alert_threshold: float = 0.1):
        """
        Args:
            window_size: Number of time periods (hours) for moving average
            alert_threshold: Relative drop that triggers an alert (10% = 0.1)
        """
        self.window_size = window_size
        self.alert_threshold = alert_threshold
        self.metric_history: Dict[str, List[float]] = {}

    def record_metric(self, metric_name: str, value: float):
        """Record a metric observation."""
        if metric_name not in self.metric_history:
            self.metric_history[metric_name] = []
        self.metric_history[metric_name].append(value)

    def check_degradation(self, metric_name: str) -> Optional[Dict]:
        """
        Check if a metric has degraded significantly.

        Compares recent window to historical baseline.
        """
        history = self.metric_history.get(metric_name, [])
        if len(history) < self.window_size * 2:
            return None

        recent = np.mean(history[-self.window_size:])
        baseline = np.mean(history[-self.window_size * 2:-self.window_size])

        if baseline == 0:
            return None

        relative_change = (recent - baseline) / baseline

        if relative_change < -self.alert_threshold:
            alert = {
                "metric": metric_name,
                "baseline": baseline,
                "recent": recent,
                "relative_change": relative_change,
                "severity": "critical" if relative_change < -0.2 else "warning",
            }
            logger.warning(f"METRIC DEGRADATION: {alert}")
            return alert

        return None

    def check_all_metrics(self) -> List[Dict]:
        """Check all tracked metrics for degradation."""
        alerts = []
        for metric_name in self.metric_history:
            alert = self.check_degradation(metric_name)
            if alert:
                alerts.append(alert)
        return alerts


class CatalogMonitor:
    """
    Monitors product catalog changes that may affect recommendations.

    Detects:
    - New products without embeddings (cold-start items)
    - Discontinued products still in the index
    - Stock-out patterns
    """

    def __init__(self):
        self.known_product_ids: set = set()
        self.indexed_product_ids: set = set()

    def set_known_products(self, product_ids: set):
        """Set the current active product catalog."""
        self.known_product_ids = product_ids

    def set_indexed_products(self, product_ids: set):
        """Set products that have embeddings in the ANN index."""
        self.indexed_product_ids = product_ids

    def check_catalog_health(self) -> Dict:
        """
        Check for catalog-index mismatches.

        Returns:
            Dict with health metrics and issues
        """
        new_products = self.known_product_ids - self.indexed_product_ids
        stale_products = self.indexed_product_ids - self.known_product_ids

        coverage = (
            len(self.known_product_ids & self.indexed_product_ids)
            / max(len(self.known_product_ids), 1)
        )

        health = {
            "total_catalog_products": len(self.known_product_ids),
            "total_indexed_products": len(self.indexed_product_ids),
            "coverage_ratio": coverage,
            "new_unindexed_products": len(new_products),
            "stale_indexed_products": len(stale_products),
            "needs_reindex": coverage < 0.95 or len(stale_products) > 100,
        }

        if health["needs_reindex"]:
            logger.warning(f"CATALOG HEALTH: Reindex needed. Coverage: {coverage:.2%}")

        return health
