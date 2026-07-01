"""
Monitoring Pipeline for FarmaVida.

Runs after each simulation day to:
1. Calculate model performance metrics (hit rate, NDCG, coverage, diversity)
2. Detect feature/prediction/concept drift
3. Log everything to MLflow and PostgreSQL
4. Trigger alerts when thresholds are breached
"""
import logging
import json
import os
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import numpy as np
from scipy import stats
from sqlalchemy.orm import Session
from sqlalchemy import func

from src.database.models import (
    Interaction, Product, User, MetricLog, DriftLog, AlertLog,
    ModelVersion, SessionLocal
)

logger = logging.getLogger(__name__)

# ── Thresholds ──
ALERT_THRESHOLDS = {
    "hit_rate_10": {"warning": 0.15, "critical": 0.10, "direction": "below"},
    "ndcg_10": {"warning": 0.08, "critical": 0.05, "direction": "below"},
    "coverage": {"warning": 0.30, "critical": 0.20, "direction": "below"},
    "feature_drift_score": {"warning": 0.05, "critical": 0.01, "direction": "below"},  # p-value
    "prediction_drift_psi": {"warning": 0.15, "critical": 0.25, "direction": "above"},
    "avg_rating_drift": {"warning": -0.3, "critical": -0.5, "direction": "below"},
}

# Reference window for drift detection (first N days)
REFERENCE_WINDOW_DAYS = 7
DETECTION_WINDOW_DAYS = 7


class MonitoringPipeline:
    """Calculates metrics and detects drift for a given simulation day."""

    def __init__(self, db: Session, model_scorer=None):
        self.db = db
        self.model_scorer = model_scorer  # Function that scores user-product pairs

    def run(self, sim_day: int) -> Dict:
        """Run full monitoring pipeline for a given day."""
        logger.info(f"Running monitoring for day {sim_day}...")
        results = {
            "sim_day": sim_day,
            "metrics": {},
            "drift_results": [],
            "alerts": [],
        }

        # 1. Calculate model performance metrics
        metrics = self._calculate_performance_metrics(sim_day)
        results["metrics"] = metrics
        self._log_metrics(sim_day, metrics)

        # 2. Detect drift (only after reference window is established)
        if sim_day > REFERENCE_WINDOW_DAYS:
            drift_results = self._detect_drift(sim_day)
            results["drift_results"] = drift_results
            self._log_drift(sim_day, drift_results)

        # 3. Check thresholds and generate alerts
        alerts = self._check_alerts(sim_day, metrics, results.get("drift_results", []))
        results["alerts"] = alerts

        self.db.commit()
        logger.info(
            f"Day {sim_day} monitoring complete: "
            f"{len(metrics)} metrics, {len(results['drift_results'])} drift checks, "
            f"{len(alerts)} alerts"
        )
        return results

    def _calculate_performance_metrics(self, sim_day: int) -> Dict[str, float]:
        """Calculate recommendation model metrics for the day."""
        metrics = {}

        # Get today's purchases (ground truth)
        purchases = self.db.query(Interaction).filter(
            Interaction.sim_day == sim_day,
            Interaction.interaction_type == "purchase"
        ).all()

        if not purchases:
            return {"hit_rate_10": 0.0, "ndcg_10": 0.0, "coverage": 0.0, "diversity": 0.0}

        # Group purchases by user
        user_purchases: Dict[str, List[str]] = {}
        for p in purchases:
            user_purchases.setdefault(p.user_id, []).append(p.product_id)

        # If we have a model scorer, compute actual metrics
        if self.model_scorer:
            hits = 0
            ndcg_scores = []
            all_recommended = set()

            for user_id, bought_products in user_purchases.items():
                # Get top-10 recommendations for this user
                recs = self.model_scorer(user_id, n=10)
                if not recs:
                    continue
                rec_ids = [r["product_id"] for r in recs]
                all_recommended.update(rec_ids)

                # Hit@10: did any purchase appear in top-10?
                hit = any(pid in rec_ids for pid in bought_products)
                if hit:
                    hits += 1

                # NDCG@10
                ndcg = self._compute_ndcg(rec_ids, bought_products, k=10)
                ndcg_scores.append(ndcg)

            n_users = len(user_purchases)
            metrics["hit_rate_10"] = hits / n_users if n_users > 0 else 0.0
            metrics["ndcg_10"] = float(np.mean(ndcg_scores)) if ndcg_scores else 0.0

            # Coverage: fraction of catalog recommended
            total_products = self.db.query(Product).filter(Product.active == True).count()
            metrics["coverage"] = len(all_recommended) / total_products if total_products > 0 else 0.0

            # Diversity: avg category entropy in recommendations
            metrics["diversity"] = self._compute_diversity(all_recommended)
        else:
            # Fallback: estimate from interaction patterns
            metrics["hit_rate_10"] = self._estimate_hit_rate(sim_day)
            metrics["ndcg_10"] = metrics["hit_rate_10"] * 0.6  # rough approximation
            metrics["coverage"] = self._compute_catalog_coverage(sim_day)
            metrics["diversity"] = self._compute_interaction_diversity(sim_day)

        # Additional business metrics
        metrics["total_purchases"] = len(purchases)
        metrics["unique_buyers"] = len(user_purchases)
        metrics["avg_basket_size"] = len(purchases) / len(user_purchases) if user_purchases else 0

        # Average rating today
        ratings = self.db.query(Interaction.rating).filter(
            Interaction.sim_day == sim_day,
            Interaction.interaction_type == "rating",
            Interaction.rating.isnot(None)
        ).all()
        metrics["avg_rating"] = float(np.mean([r[0] for r in ratings])) if ratings else 0.0

        # Conversion rate (purchases / views)
        views = self.db.query(Interaction).filter(
            Interaction.sim_day == sim_day,
            Interaction.interaction_type == "view"
        ).count()
        metrics["conversion_rate"] = len(purchases) / views if views > 0 else 0.0

        return metrics

    def _estimate_hit_rate(self, sim_day: int) -> float:
        """Estimate hit rate from purchase-view overlap patterns."""
        # Get products viewed and purchased today
        views = self.db.query(Interaction.product_id).filter(
            Interaction.sim_day == sim_day,
            Interaction.interaction_type == "view"
        ).distinct().all()
        purchases = self.db.query(Interaction.product_id).filter(
            Interaction.sim_day == sim_day,
            Interaction.interaction_type == "purchase"
        ).distinct().all()

        view_set = set(v[0] for v in views)
        purchase_set = set(p[0] for p in purchases)

        if not purchase_set:
            return 0.0

        # How many purchased products were also in top viewed?
        overlap = purchase_set & view_set
        return len(overlap) / len(purchase_set)

    def _compute_catalog_coverage(self, sim_day: int) -> float:
        """Fraction of catalog that received any interaction today."""
        interacted = self.db.query(Interaction.product_id).filter(
            Interaction.sim_day == sim_day
        ).distinct().count()
        total = self.db.query(Product).filter(Product.active == True).count()
        return interacted / total if total > 0 else 0.0

    def _compute_interaction_diversity(self, sim_day: int) -> float:
        """Category entropy of today's interactions."""
        from sqlalchemy import func as sqlfunc
        cat_counts = self.db.query(
            Product.category, sqlfunc.count(Interaction.id)
        ).join(Product, Interaction.product_id == Product.id).filter(
            Interaction.sim_day == sim_day
        ).group_by(Product.category).all()

        if not cat_counts:
            return 0.0

        counts = np.array([c[1] for c in cat_counts], dtype=float)
        probs = counts / counts.sum()
        entropy = -np.sum(probs * np.log2(probs + 1e-10))
        max_entropy = np.log2(len(cat_counts))
        return float(entropy / max_entropy) if max_entropy > 0 else 0.0

    def _compute_ndcg(self, recommended: List[str], relevant: List[str], k: int) -> float:
        """Compute NDCG@k."""
        dcg = 0.0
        for i, rec in enumerate(recommended[:k]):
            if rec in relevant:
                dcg += 1.0 / np.log2(i + 2)

        # Ideal DCG
        idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
        return dcg / idcg if idcg > 0 else 0.0

    def _compute_diversity(self, recommended_products: set) -> float:
        """Category diversity of recommended products."""
        if not recommended_products:
            return 0.0
        products = self.db.query(Product).filter(Product.id.in_(recommended_products)).all()
        categories = [p.category for p in products]
        if not categories:
            return 0.0
        unique_cats = len(set(categories))
        return unique_cats / 6.0  # 6 total categories

    # ── Drift Detection ──

    def _detect_drift(self, sim_day: int) -> List[Dict]:
        """Detect various types of drift."""
        results = []

        # Feature drift: compare category distribution
        results.append(self._detect_category_drift(sim_day))

        # Prediction drift: compare score distributions (PSI)
        results.append(self._detect_prediction_drift(sim_day))

        # Concept drift: compare conversion patterns
        results.append(self._detect_concept_drift(sim_day))

        # Rating drift
        results.append(self._detect_rating_drift(sim_day))

        return [r for r in results if r is not None]

    def _detect_category_drift(self, sim_day: int) -> Optional[Dict]:
        """Detect shift in category interaction distribution using chi-squared test."""
        # Reference: first N days
        ref_end = min(REFERENCE_WINDOW_DAYS, sim_day - 1)
        ref_cats = self.db.query(
            Product.category, func.count(Interaction.id)
        ).join(Product, Interaction.product_id == Product.id).filter(
            Interaction.sim_day <= ref_end
        ).group_by(Product.category).all()

        # Current window: last N days
        curr_start = max(1, sim_day - DETECTION_WINDOW_DAYS + 1)
        curr_cats = self.db.query(
            Product.category, func.count(Interaction.id)
        ).join(Product, Interaction.product_id == Product.id).filter(
            Interaction.sim_day >= curr_start,
            Interaction.sim_day <= sim_day
        ).group_by(Product.category).all()

        if not ref_cats or not curr_cats:
            return None

        # Align categories
        all_cats = sorted(set(c[0] for c in ref_cats) | set(c[0] for c in curr_cats))
        ref_dict = dict(ref_cats)
        curr_dict = dict(curr_cats)

        ref_counts = np.array([ref_dict.get(c, 0) for c in all_cats], dtype=float)
        curr_counts = np.array([curr_dict.get(c, 0) for c in all_cats], dtype=float)

        # Normalize to same total
        ref_norm = ref_counts / ref_counts.sum() * curr_counts.sum()

        # Chi-squared test
        chi2, p_value = stats.chisquare(curr_counts, f_exp=ref_norm + 1e-10)

        is_drifted = p_value < ALERT_THRESHOLDS["feature_drift_score"]["warning"]

        return {
            "drift_type": "feature_drift",
            "feature_name": "category_distribution",
            "drift_score": float(chi2),
            "p_value": float(p_value),
            "threshold": ALERT_THRESHOLDS["feature_drift_score"]["warning"],
            "is_drifted": is_drifted,
            "details": {
                "reference_dist": {c: float(ref_counts[i] / ref_counts.sum()) for i, c in enumerate(all_cats)},
                "current_dist": {c: float(curr_counts[i] / curr_counts.sum()) for i, c in enumerate(all_cats)},
            }
        }

    def _detect_prediction_drift(self, sim_day: int) -> Optional[Dict]:
        """Detect drift in model prediction distribution using PSI."""
        # Compare conversion rates across categories between reference and current
        ref_end = min(REFERENCE_WINDOW_DAYS, sim_day - 1)
        curr_start = max(1, sim_day - DETECTION_WINDOW_DAYS + 1)

        # Reference conversion by category
        ref_purchases = self._get_category_conversions(1, ref_end)
        curr_purchases = self._get_category_conversions(curr_start, sim_day)

        if not ref_purchases or not curr_purchases:
            return None

        # PSI calculation
        all_cats = sorted(set(ref_purchases.keys()) | set(curr_purchases.keys()))
        ref_total = sum(ref_purchases.values())
        curr_total = sum(curr_purchases.values())

        psi = 0.0
        for cat in all_cats:
            ref_pct = (ref_purchases.get(cat, 0) + 1) / (ref_total + len(all_cats))
            curr_pct = (curr_purchases.get(cat, 0) + 1) / (curr_total + len(all_cats))
            psi += (curr_pct - ref_pct) * np.log(curr_pct / ref_pct)

        is_drifted = psi > ALERT_THRESHOLDS["prediction_drift_psi"]["warning"]

        return {
            "drift_type": "prediction_drift",
            "feature_name": "purchase_distribution_psi",
            "drift_score": float(psi),
            "p_value": None,
            "threshold": ALERT_THRESHOLDS["prediction_drift_psi"]["warning"],
            "is_drifted": is_drifted,
            "details": {"psi": float(psi), "categories_analyzed": len(all_cats)},
        }

    def _detect_concept_drift(self, sim_day: int) -> Optional[Dict]:
        """Detect concept drift via change in conversion rate over time."""
        # Compare overall conversion rate: reference vs current
        ref_end = min(REFERENCE_WINDOW_DAYS, sim_day - 1)
        curr_start = max(1, sim_day - DETECTION_WINDOW_DAYS + 1)

        ref_conv = self._get_conversion_rate(1, ref_end)
        curr_conv = self._get_conversion_rate(curr_start, sim_day)

        if ref_conv is None or curr_conv is None:
            return None

        # Relative change
        if ref_conv > 0:
            relative_change = (curr_conv - ref_conv) / ref_conv
        else:
            relative_change = 0.0

        is_drifted = abs(relative_change) > 0.3  # 30% change

        return {
            "drift_type": "concept_drift",
            "feature_name": "conversion_rate_change",
            "drift_score": float(relative_change),
            "p_value": None,
            "threshold": 0.3,
            "is_drifted": is_drifted,
            "details": {
                "reference_conv_rate": float(ref_conv),
                "current_conv_rate": float(curr_conv),
                "relative_change": float(relative_change),
            },
        }

    def _detect_rating_drift(self, sim_day: int) -> Optional[Dict]:
        """Detect drift in average ratings."""
        ref_end = min(REFERENCE_WINDOW_DAYS, sim_day - 1)
        curr_start = max(1, sim_day - DETECTION_WINDOW_DAYS + 1)

        ref_ratings = self.db.query(Interaction.rating).filter(
            Interaction.sim_day <= ref_end,
            Interaction.interaction_type == "rating",
            Interaction.rating.isnot(None)
        ).all()

        curr_ratings = self.db.query(Interaction.rating).filter(
            Interaction.sim_day >= curr_start,
            Interaction.sim_day <= sim_day,
            Interaction.interaction_type == "rating",
            Interaction.rating.isnot(None)
        ).all()

        if len(ref_ratings) < 5 or len(curr_ratings) < 5:
            return None

        ref_vals = [r[0] for r in ref_ratings]
        curr_vals = [r[0] for r in curr_ratings]

        # KS test
        ks_stat, p_value = stats.ks_2samp(ref_vals, curr_vals)
        mean_diff = np.mean(curr_vals) - np.mean(ref_vals)

        is_drifted = p_value < 0.05 and mean_diff < ALERT_THRESHOLDS["avg_rating_drift"]["warning"]

        return {
            "drift_type": "feature_drift",
            "feature_name": "rating_distribution",
            "drift_score": float(ks_stat),
            "p_value": float(p_value),
            "threshold": 0.05,
            "is_drifted": is_drifted,
            "details": {
                "ref_mean": float(np.mean(ref_vals)),
                "curr_mean": float(np.mean(curr_vals)),
                "mean_diff": float(mean_diff),
                "ks_statistic": float(ks_stat),
            },
        }

    def _get_category_conversions(self, start_day: int, end_day: int) -> Dict[str, int]:
        """Get purchase counts by category for a day range."""
        results = self.db.query(
            Product.category, func.count(Interaction.id)
        ).join(Product, Interaction.product_id == Product.id).filter(
            Interaction.sim_day >= start_day,
            Interaction.sim_day <= end_day,
            Interaction.interaction_type == "purchase"
        ).group_by(Product.category).all()
        return dict(results)

    def _get_conversion_rate(self, start_day: int, end_day: int) -> Optional[float]:
        """Get overall conversion rate for a day range."""
        views = self.db.query(Interaction).filter(
            Interaction.sim_day >= start_day,
            Interaction.sim_day <= end_day,
            Interaction.interaction_type == "view"
        ).count()
        purchases = self.db.query(Interaction).filter(
            Interaction.sim_day >= start_day,
            Interaction.sim_day <= end_day,
            Interaction.interaction_type == "purchase"
        ).count()
        return purchases / views if views > 0 else None

    # ── Logging ──

    def _log_metrics(self, sim_day: int, metrics: Dict[str, float]):
        """Log metrics to database."""
        for name, value in metrics.items():
            self.db.add(MetricLog(
                sim_day=sim_day,
                metric_name=name,
                metric_value=value,
                model_version=self._get_current_model_version(),
            ))

    def _log_drift(self, sim_day: int, drift_results: List[Dict]):
        """Log drift results to database."""
        for result in drift_results:
            self.db.add(DriftLog(
                sim_day=sim_day,
                drift_type=result["drift_type"],
                feature_name=result.get("feature_name"),
                drift_score=result["drift_score"],
                threshold=result["threshold"],
                is_drifted=result["is_drifted"],
                p_value=result.get("p_value"),
                details=result.get("details"),
            ))

    def _check_alerts(self, sim_day: int, metrics: Dict, drift_results: List[Dict]) -> List[Dict]:
        """Check if any thresholds are breached and create alerts."""
        alerts = []

        # Check metric thresholds
        for metric_name, thresholds in ALERT_THRESHOLDS.items():
            if metric_name not in metrics:
                continue
            value = metrics[metric_name]
            direction = thresholds.get("direction", "below")

            severity = None
            if direction == "below":
                if value < thresholds["critical"]:
                    severity = "critical"
                elif value < thresholds["warning"]:
                    severity = "warning"
            else:
                if value > thresholds["critical"]:
                    severity = "critical"
                elif value > thresholds["warning"]:
                    severity = "warning"

            if severity:
                alert = {
                    "alert_type": "performance_alert",
                    "severity": severity,
                    "message": f"[Day {sim_day}] {metric_name} = {value:.4f} breached {severity} threshold ({thresholds[severity]})",
                }
                alerts.append(alert)
                self.db.add(AlertLog(
                    sim_day=sim_day,
                    alert_type=alert["alert_type"],
                    severity=severity,
                    message=alert["message"],
                ))

        # Check drift alerts
        for drift in drift_results:
            if drift["is_drifted"]:
                alert = {
                    "alert_type": "drift_alert",
                    "severity": "warning",
                    "message": (
                        f"[Day {sim_day}] {drift['drift_type']} detected in "
                        f"{drift.get('feature_name', 'unknown')}: "
                        f"score={drift['drift_score']:.4f}, threshold={drift['threshold']}"
                    ),
                }
                alerts.append(alert)
                self.db.add(AlertLog(
                    sim_day=sim_day,
                    alert_type="drift_alert",
                    severity="warning",
                    message=alert["message"],
                ))

        # Check if multiple drifts → retrain trigger
        n_drifted = sum(1 for d in drift_results if d["is_drifted"])
        if n_drifted >= 2:
            alert = {
                "alert_type": "retrain_trigger",
                "severity": "critical",
                "message": f"[Day {sim_day}] Multiple drift signals detected ({n_drifted}/4). Retraining recommended.",
            }
            alerts.append(alert)
            self.db.add(AlertLog(
                sim_day=sim_day,
                alert_type="retrain_trigger",
                severity="critical",
                message=alert["message"],
            ))

        return alerts

    def _get_current_model_version(self) -> str:
        """Get the current production model version."""
        mv = self.db.query(ModelVersion).filter(
            ModelVersion.stage == "production"
        ).order_by(ModelVersion.created_at.desc()).first()
        return mv.version if mv else "v1.0.0"


def run_monitoring(sim_day: int, model_scorer=None) -> Dict:
    """Run monitoring pipeline. Called by orchestrator."""
    db = SessionLocal()
    try:
        pipeline = MonitoringPipeline(db, model_scorer)
        return pipeline.run(sim_day)
    finally:
        db.close()
