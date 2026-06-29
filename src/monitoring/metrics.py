"""
Prometheus metrics and Grafana-ready observability for the recommendation service.

Provides:
- Request latency histograms (P50, P95, P99)
- Throughput counters (requests/sec)
- Error rate tracking
- Model inference latency (separate from total request latency)
- Feature store fetch latency
- Cache hit rates
- Business metrics (recommendations served, cold-start ratio)

These metrics are exported via /metrics endpoint for Prometheus scraping.
"""
import time
from functools import wraps
from typing import Callable

from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    Summary,
    Info,
    generate_latest,
    CONTENT_TYPE_LATEST,
)
from fastapi import FastAPI, Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
import logging

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# Metric Definitions
# ─────────────────────────────────────────────────────────────────

# Request metrics
REQUEST_COUNT = Counter(
    "recommendation_requests_total",
    "Total number of recommendation requests",
    ["endpoint", "method", "status_code"],
)

REQUEST_LATENCY = Histogram(
    "recommendation_request_duration_seconds",
    "Request latency in seconds",
    ["endpoint"],
    buckets=[0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0, 2.5],
)

REQUEST_IN_PROGRESS = Gauge(
    "recommendation_requests_in_progress",
    "Number of requests currently being processed",
    ["endpoint"],
)

# Model inference metrics
MODEL_INFERENCE_LATENCY = Histogram(
    "model_inference_duration_seconds",
    "Model inference latency in seconds",
    ["model", "stage"],  # stage: "user_tower", "ann_search", "ranker"
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5],
)

MODEL_BATCH_SIZE = Histogram(
    "model_inference_batch_size",
    "Batch size for model inference",
    ["model"],
    buckets=[1, 2, 4, 8, 16, 32, 64, 128, 256],
)

# Feature store metrics
FEATURE_STORE_LATENCY = Histogram(
    "feature_store_fetch_duration_seconds",
    "Feature store fetch latency",
    ["feature_view"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25],
)

FEATURE_STORE_ERRORS = Counter(
    "feature_store_errors_total",
    "Feature store errors",
    ["feature_view", "error_type"],
)

CACHE_HIT_RATE = Counter(
    "feature_cache_operations_total",
    "Feature cache operations",
    ["cache_name", "result"],  # result: "hit" or "miss"
)

# Business metrics
RECOMMENDATIONS_SERVED = Counter(
    "recommendations_served_total",
    "Total recommendations served to users",
    ["recommendation_type"],  # type: "personalized", "cold_start", "complementary", "replenishment"
)

COLD_START_USERS = Counter(
    "cold_start_users_total",
    "Number of cold-start users (no history)",
)

RECOMMENDATION_DIVERSITY = Histogram(
    "recommendation_category_diversity",
    "Number of unique categories in recommendation results",
    buckets=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
)

# Model health metrics
MODEL_VERSION_INFO = Info(
    "recommendation_model",
    "Current model version information",
)

PREDICTION_SCORE_DISTRIBUTION = Histogram(
    "recommendation_score_distribution",
    "Distribution of recommendation scores",
    ["model"],
    buckets=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)

ANN_INDEX_SIZE = Gauge(
    "ann_index_size_items",
    "Number of items in the ANN index",
)


# ─────────────────────────────────────────────────────────────────
# Middleware for automatic request tracking
# ─────────────────────────────────────────────────────────────────

class PrometheusMiddleware(BaseHTTPMiddleware):
    """
    FastAPI middleware that automatically tracks request metrics.

    Attach to app:
        app.add_middleware(PrometheusMiddleware)
    """

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        endpoint = request.url.path
        method = request.method

        REQUEST_IN_PROGRESS.labels(endpoint=endpoint).inc()
        start_time = time.perf_counter()

        try:
            response = await call_next(request)
            status_code = response.status_code
        except Exception as e:
            status_code = 500
            raise
        finally:
            duration = time.perf_counter() - start_time
            REQUEST_COUNT.labels(
                endpoint=endpoint,
                method=method,
                status_code=status_code,
            ).inc()
            REQUEST_LATENCY.labels(endpoint=endpoint).observe(duration)
            REQUEST_IN_PROGRESS.labels(endpoint=endpoint).dec()

        return response


# ─────────────────────────────────────────────────────────────────
# Metrics endpoint
# ─────────────────────────────────────────────────────────────────

def add_metrics_endpoint(app: FastAPI):
    """
    Add /metrics endpoint to FastAPI app for Prometheus scraping.

    Usage:
        from src.monitoring.metrics import add_metrics_endpoint, PrometheusMiddleware
        app.add_middleware(PrometheusMiddleware)
        add_metrics_endpoint(app)
    """

    @app.get("/metrics")
    async def metrics():
        return Response(
            content=generate_latest(),
            media_type=CONTENT_TYPE_LATEST,
        )


# ─────────────────────────────────────────────────────────────────
# Instrumentation decorators
# ─────────────────────────────────────────────────────────────────

def track_inference_latency(model_name: str, stage: str):
    """
    Decorator to track model inference latency.

    Usage:
        @track_inference_latency("two_tower", "user_tower")
        def compute_user_embedding(features):
            ...
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            result = func(*args, **kwargs)
            duration = time.perf_counter() - start
            MODEL_INFERENCE_LATENCY.labels(model=model_name, stage=stage).observe(duration)
            return result
        return wrapper
    return decorator


def track_feature_store_latency(feature_view: str):
    """
    Decorator to track feature store fetch latency.

    Usage:
        @track_feature_store_latency("customer_activity_features")
        def get_user_features(user_id):
            ...
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            try:
                result = func(*args, **kwargs)
                FEATURE_STORE_LATENCY.labels(feature_view=feature_view).observe(
                    time.perf_counter() - start
                )
                return result
            except Exception as e:
                FEATURE_STORE_ERRORS.labels(
                    feature_view=feature_view,
                    error_type=type(e).__name__,
                ).inc()
                raise
        return wrapper
    return decorator


# ─────────────────────────────────────────────────────────────────
# Grafana Dashboard JSON (export for import into Grafana)
# ─────────────────────────────────────────────────────────────────

GRAFANA_DASHBOARD_QUERIES = {
    "request_rate": 'rate(recommendation_requests_total[5m])',
    "p99_latency": 'histogram_quantile(0.99, rate(recommendation_request_duration_seconds_bucket[5m]))',
    "p95_latency": 'histogram_quantile(0.95, rate(recommendation_request_duration_seconds_bucket[5m]))',
    "p50_latency": 'histogram_quantile(0.50, rate(recommendation_request_duration_seconds_bucket[5m]))',
    "error_rate": 'rate(recommendation_requests_total{status_code=~"5.."}[5m]) / rate(recommendation_requests_total[5m])',
    "model_inference_p99": 'histogram_quantile(0.99, rate(model_inference_duration_seconds_bucket[5m]))',
    "cold_start_ratio": 'rate(cold_start_users_total[5m]) / rate(recommendation_requests_total[5m])',
    "cache_hit_rate": 'rate(feature_cache_operations_total{result="hit"}[5m]) / rate(feature_cache_operations_total[5m])',
    "throughput": 'sum(rate(recommendation_requests_total[1m]))',
}
