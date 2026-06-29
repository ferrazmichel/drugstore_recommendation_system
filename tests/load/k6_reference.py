"""
k6 load test script alternative (JavaScript-based).

k6 is faster and more resource-efficient than Locust for very high load.
Run with: k6 run tests/load/k6_load_test.js

Install: brew install k6
"""

# This is a reference k6 script - save as k6_load_test.js
K6_SCRIPT = """
import http from 'k6/http';
import { check, sleep } from 'k6';
import { Rate, Trend } from 'k6/metrics';

// Custom metrics
const errorRate = new Rate('errors');
const recommendationLatency = new Trend('recommendation_latency', true);

// Test configuration
export const options = {
  stages: [
    { duration: '1m', target: 50 },    // Ramp up to 50 users
    { duration: '3m', target: 50 },    // Stay at 50
    { duration: '1m', target: 100 },   // Ramp to 100
    { duration: '3m', target: 100 },   // Stay at 100
    { duration: '1m', target: 200 },   // Peak load
    { duration: '2m', target: 200 },   // Hold peak
    { duration: '2m', target: 0 },     // Ramp down
  ],
  thresholds: {
    http_req_duration: ['p(95)<200', 'p(99)<500'],  // SLA
    errors: ['rate<0.01'],                            // <1% errors
    recommendation_latency: ['p(95)<200'],
  },
};

const BASE_URL = __ENV.BASE_URL || 'http://localhost:8000';

export default function () {
  // 60% personalized recommendations
  if (Math.random() < 0.6) {
    const userId = `user_${String(Math.floor(Math.random() * 10000)).padStart(6, '0')}`;
    const payload = JSON.stringify({
      user_id: userId,
      num_recommendations: 10,
      context: {
        hour_of_day: new Date().getHours(),
        day_of_week: new Date().getDay(),
      },
    });

    const res = http.post(`${BASE_URL}/recommendations`, payload, {
      headers: { 'Content-Type': 'application/json' },
    });

    recommendationLatency.add(res.timings.duration);
    
    check(res, {
      'status is 200': (r) => r.status === 200,
      'has recommendations': (r) => JSON.parse(r.body).recommendations !== undefined,
      'latency < 500ms': (r) => r.timings.duration < 500,
    });
    
    errorRate.add(res.status !== 200);
  }
  // 25% health checks
  else if (Math.random() < 0.625) {
    const res = http.get(`${BASE_URL}/health`);
    check(res, {
      'health check OK': (r) => r.status === 200,
      'health latency < 50ms': (r) => r.timings.duration < 50,
    });
  }
  // 15% complementary
  else {
    const userId = `user_${String(Math.floor(Math.random() * 10000)).padStart(6, '0')}`;
    const productId = `prod_${String(Math.floor(Math.random() * 5000)).padStart(5, '0')}`;

    const res = http.post(
      `${BASE_URL}/recommendations/complementary?user_id=${userId}&product_id=${productId}&num_recommendations=5`
    );
    
    check(res, { 'complementary OK': (r) => r.status === 200 });
    errorRate.add(res.status !== 200);
  }

  sleep(Math.random() * 2 + 1);  // 1-3s between requests
}
""";
