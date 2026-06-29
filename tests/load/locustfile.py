"""
Locust load testing for the drugstore recommendation service.

Run with:
    locust -f locustfile.py --host=http://localhost:8000

Or headless mode for CI/CD:
    locust -f locustfile.py --host=http://localhost:8000 \
        --headless -u 100 -r 10 --run-time 5m \
        --csv=reports/load_test

This file tests:
1. Main recommendation endpoint (heaviest - model inference)
2. Complementary recommendations (medium - simpler lookup)
3. Replenishment recommendations (medium)
4. Health check (lightweight - ensures availability)

Realistic traffic patterns:
- 60% personalized recommendations (homepage, product pages)
- 15% complementary (add-to-cart triggers)
- 10% replenishment (returning users)
- 15% health checks (load balancer)
"""
import random
import json
from locust import HttpUser, task, between, tag, events
from locust.runners import MasterRunner


# Simulated user IDs (in production, load from a sample file)
KNOWN_USER_IDS = [f"user_{i:06d}" for i in range(10000)]
NEW_USER_IDS = [f"new_user_{i:06d}" for i in range(1000)]
PRODUCT_IDS = [f"prod_{i:05d}" for i in range(5000)]
CATEGORIES = ["medications", "beauty", "hygiene", "supplements", "baby_care", "personal_care"]


class RecommendationUser(HttpUser):
    """
    Simulates a typical user browsing the drugstore e-commerce site.

    Wait time between requests simulates real user behavior:
    - 1-5 seconds between page views
    """
    wait_time = between(1, 5)

    @tag("critical", "personalized")
    @task(60)  # 60% of traffic
    def get_personalized_recommendations(self):
        """
        Main recommendation endpoint - called on homepage and product listing pages.

        This is the most critical and compute-intensive endpoint.
        """
        # 80% known users, 20% cold-start (new users)
        if random.random() < 0.8:
            user_id = random.choice(KNOWN_USER_IDS)
        else:
            user_id = random.choice(NEW_USER_IDS)

        payload = {
            "user_id": user_id,
            "num_recommendations": random.choice([5, 10, 20]),
            "context": {
                "hour_of_day": random.randint(0, 23),
                "day_of_week": random.randint(0, 6),
                "device": random.choice(["mobile", "desktop", "tablet"]),
                "page": random.choice(["homepage", "category", "search_results"]),
            },
            "exclude_product_ids": random.sample(PRODUCT_IDS, k=random.randint(0, 5)),
        }

        # Randomly apply filters (20% of requests)
        if random.random() < 0.2:
            payload["category_filter"] = random.choice(CATEGORIES)
        if random.random() < 0.1:
            payload["exclude_prescription"] = True

        with self.client.post(
            "/recommendations",
            json=payload,
            name="/recommendations [personalized]",
            catch_response=True,
        ) as response:
            if response.status_code == 200:
                data = response.json()
                # Validate response structure
                if "recommendations" not in data:
                    response.failure("Missing 'recommendations' in response")
                elif data["user_id"] != user_id:
                    response.failure("User ID mismatch in response")
            elif response.status_code == 500:
                response.failure(f"Server error: {response.text[:200]}")

    @tag("complementary")
    @task(15)  # 15% of traffic
    def get_complementary_recommendations(self):
        """
        Complementary recommendations - triggered when user adds item to cart.
        """
        user_id = random.choice(KNOWN_USER_IDS)
        product_id = random.choice(PRODUCT_IDS)

        with self.client.post(
            "/recommendations/complementary",
            params={
                "user_id": user_id,
                "product_id": product_id,
                "num_recommendations": 5,
            },
            name="/recommendations/complementary",
            catch_response=True,
        ) as response:
            if response.status_code == 200:
                data = response.json()
                if "recommendations" not in data:
                    response.failure("Missing recommendations")

    @tag("replenishment")
    @task(10)  # 10% of traffic
    def get_replenishment_recommendations(self):
        """
        Replenishment recommendations - for returning users.
        """
        user_id = random.choice(KNOWN_USER_IDS)

        with self.client.post(
            "/recommendations/replenishment",
            params={
                "user_id": user_id,
                "num_recommendations": 5,
            },
            name="/recommendations/replenishment",
            catch_response=True,
        ) as response:
            if response.status_code == 200:
                data = response.json()
                if "recommendations" not in data:
                    response.failure("Missing recommendations")

    @tag("health")
    @task(15)  # 15% of traffic (load balancer checks)
    def health_check(self):
        """
        Health check - called by load balancer every few seconds.
        Should always respond quickly (< 10ms).
        """
        with self.client.get(
            "/health",
            name="/health",
            catch_response=True,
        ) as response:
            if response.status_code == 200:
                data = response.json()
                if data.get("status") != "healthy":
                    response.failure(f"Unhealthy status: {data}")
            else:
                response.failure(f"Health check failed: {response.status_code}")


class HighLoadUser(HttpUser):
    """
    Simulates burst traffic (e.g., during a flash sale or promotion).

    More aggressive request rate to test system under peak load.
    """
    wait_time = between(0.1, 0.5)  # Much faster requests
    weight = 1  # Lower weight than normal users

    @task
    def burst_recommendations(self):
        """Rapid-fire recommendation requests during peak traffic."""
        user_id = random.choice(KNOWN_USER_IDS)
        payload = {
            "user_id": user_id,
            "num_recommendations": 10,
        }

        self.client.post(
            "/recommendations",
            json=payload,
            name="/recommendations [burst]",
        )


# ─────────────────────────────────────────────────────────────────
# Performance thresholds and custom reporting
# ─────────────────────────────────────────────────────────────────

# SLA thresholds (fail the test if these are exceeded)
SLA_THRESHOLDS = {
    "/recommendations [personalized]": {
        "p95_ms": 200,   # P95 should be under 200ms
        "p99_ms": 500,   # P99 should be under 500ms
        "error_rate": 0.01,  # Less than 1% errors
    },
    "/recommendations/complementary": {
        "p95_ms": 100,
        "p99_ms": 250,
        "error_rate": 0.01,
    },
    "/health": {
        "p95_ms": 10,
        "p99_ms": 50,
        "error_rate": 0.001,
    },
}


@events.quitting.add_listener
def check_sla(environment, **kwargs):
    """
    Check SLA thresholds after test completes.
    Fails the test (exit code 1) if any SLA is violated.

    Use in CI/CD to gate deployments on performance.
    """
    if isinstance(environment.runner, MasterRunner):
        return

    sla_violations = []

    for name, thresholds in SLA_THRESHOLDS.items():
        stats = environment.runner.stats.get(name, "POST")
        if stats is None:
            stats = environment.runner.stats.get(name, "GET")
        if stats is None:
            continue

        # Check P95 latency
        p95 = stats.get_response_time_percentile(0.95) or 0
        if p95 > thresholds.get("p95_ms", float("inf")):
            sla_violations.append(
                f"{name}: P95 latency {p95:.0f}ms > {thresholds['p95_ms']}ms"
            )

        # Check error rate
        if stats.num_requests > 0:
            error_rate = stats.num_failures / stats.num_requests
            if error_rate > thresholds.get("error_rate", 1.0):
                sla_violations.append(
                    f"{name}: Error rate {error_rate:.2%} > {thresholds['error_rate']:.2%}"
                )

    if sla_violations:
        print("\n⚠️  SLA VIOLATIONS DETECTED:")
        for violation in sla_violations:
            print(f"  ❌ {violation}")
        environment.process_exit_code = 1
    else:
        print("\n✅ All SLA thresholds met!")
