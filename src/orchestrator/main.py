"""
Orchestrator for FarmaVida ML Operations.

Runs every 15 minutes (representing 1 simulated day).
Coordinates: simulation → monitoring → alerts → retraining → shadow scoring.

Lifecycle per cycle:
1. Generate new interactions (simulate 1 day)
2. Run monitoring pipeline (metrics + drift detection)
3. Log to MLflow
4. Check alerts → send email if threshold breached
5. If retrain triggered → train new model → start shadow scoring
6. If shadow scoring active → compare and maybe promote
"""
import logging
import time
import os
import json
import signal
import sys
from datetime import datetime
from typing import Optional

import mlflow
from sqlalchemy.orm import Session

from src.database.models import (
    SessionLocal, ModelVersion, AlertLog, init_db
)
from src.simulation.engine import run_simulation_day
from src.monitoring.monitoring_pipeline import run_monitoring
from src.monitoring.alert_service import send_alert_email
from src.training.retrain_pipeline import run_retraining

logger = logging.getLogger(__name__)

# Configuration
CYCLE_INTERVAL_SECONDS = int(os.environ.get("CYCLE_INTERVAL_SECONDS", "900"))  # 15 minutes
MLFLOW_TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI",
    "https://farmavida-mlflow.politetree-367e02b0.eastus2.azurecontainerapps.io"
)


class MLOpsOrchestrator:
    """Main orchestrator that runs the complete ML operations cycle."""

    def __init__(self):
        self.running = True
        self.current_day = 0
        self._setup_signal_handlers()
        self._setup_mlflow()

    def _setup_signal_handlers(self):
        """Handle graceful shutdown."""
        signal.signal(signal.SIGINT, self._handle_shutdown)
        signal.signal(signal.SIGTERM, self._handle_shutdown)

    def _handle_shutdown(self, signum, frame):
        logger.info("Shutdown signal received. Finishing current cycle...")
        self.running = False

    def _setup_mlflow(self):
        """Configure MLflow tracking."""
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    def run(self):
        """Main loop — runs until shutdown signal."""
        logger.info("=" * 60)
        logger.info("FarmaVida MLOps Orchestrator Starting")
        logger.info(f"  Cycle interval: {CYCLE_INTERVAL_SECONDS}s (simulating 1 day per cycle)")
        logger.info(f"  MLflow: {MLFLOW_TRACKING_URI}")
        logger.info("=" * 60)

        # Ensure database schema exists
        init_db()

        while self.running:
            cycle_start = time.time()

            try:
                self._run_cycle()
            except Exception as e:
                logger.error(f"Cycle failed: {e}", exc_info=True)

            # Wait for next cycle
            elapsed = time.time() - cycle_start
            sleep_time = max(0, CYCLE_INTERVAL_SECONDS - elapsed)
            if self.running and sleep_time > 0:
                logger.info(f"Next cycle in {sleep_time:.0f}s...")
                # Sleep in small increments to allow shutdown
                for _ in range(int(sleep_time)):
                    if not self.running:
                        break
                    time.sleep(1)

    def _run_cycle(self):
        """Execute one complete cycle (1 simulated day)."""
        cycle_timestamp = datetime.utcnow()
        logger.info(f"\n{'─' * 50}")
        logger.info(f"CYCLE START - {cycle_timestamp.strftime('%H:%M:%S')}")
        logger.info(f"{'─' * 50}")

        # ── Step 1: Simulate day ──
        logger.info("📊 Step 1: Simulating day...")
        sim_stats = run_simulation_day()
        self.current_day = sim_stats["sim_day"]
        logger.info(
            f"  Day {self.current_day}: {sim_stats['total_interactions']} interactions, "
            f"{sim_stats['new_users']} new users, {sim_stats['orders']} orders"
        )

        # ── Step 2: Run monitoring ──
        logger.info("🔍 Step 2: Running monitoring pipeline...")
        monitoring_results = run_monitoring(self.current_day)
        metrics = monitoring_results.get("metrics", {})
        drift_results = monitoring_results.get("drift_results", [])
        alerts = monitoring_results.get("alerts", [])

        # Log key metrics
        if metrics:
            logger.info(f"  Hit@10: {metrics.get('hit_rate_10', 0):.4f}")
            logger.info(f"  Coverage: {metrics.get('coverage', 0):.4f}")
            logger.info(f"  Conversion: {metrics.get('conversion_rate', 0):.4f}")
            logger.info(f"  Purchases: {metrics.get('total_purchases', 0)}")

        # Log drift status
        drifted = [d for d in drift_results if d.get("is_drifted")]
        if drifted:
            logger.warning(f"  ⚠️ Drift detected in {len(drifted)} signals:")
            for d in drifted:
                logger.warning(f"    - {d['feature_name']}: score={d['drift_score']:.4f}")

        # ── Step 3: Log to MLflow ──
        logger.info("📈 Step 3: Logging to MLflow...")
        self._log_to_mlflow(self.current_day, metrics, drift_results)

        # ── Step 4: Send alerts ──
        if alerts:
            logger.info(f"🚨 Step 4: {len(alerts)} alerts triggered!")
            email_sent = send_alert_email(alerts, self.current_day)
            if email_sent:
                logger.info("  ✉️ Alert email sent to ferrazmichel@gmail.com")
            else:
                logger.info("  📝 Alerts logged (email service not configured)")
        else:
            logger.info("✅ Step 4: No alerts — all metrics within thresholds")

        # ── Step 5: Check retraining ──
        retrain_triggered = any(a.get("alert_type") == "retrain_trigger" for a in alerts)
        if retrain_triggered or self._scheduled_retrain():
            logger.info("🔄 Step 5: Triggering retraining...")
            retrain_result = run_retraining(self.current_day)
            if retrain_result:
                logger.info(
                    f"  New model: {retrain_result['version']} "
                    f"(val_loss={retrain_result['val_loss']:.4f})"
                )
            else:
                logger.info("  Retraining skipped (conditions not met)")
        else:
            logger.info("✅ Step 5: No retraining needed")

        logger.info(f"{'─' * 50}")
        logger.info(f"CYCLE COMPLETE - Day {self.current_day}")
        logger.info(f"{'─' * 50}\n")

    def _scheduled_retrain(self) -> bool:
        """Check if scheduled retraining is due."""
        db = SessionLocal()
        try:
            last = db.query(ModelVersion).order_by(ModelVersion.id.desc()).first()
            if not last:
                return self.current_day >= 7  # First retrain after 7 days of data
            return (self.current_day - (last.trained_on_day or 0)) >= 14
        finally:
            db.close()

    def _log_to_mlflow(self, sim_day: int, metrics: dict, drift_results: list):
        """Log daily metrics to MLflow for continuous monitoring."""
        try:
            mlflow.set_experiment("farmavida_daily_monitoring")

            with mlflow.start_run(run_name=f"day_{sim_day}"):
                # Log all metrics
                for name, value in metrics.items():
                    if isinstance(value, (int, float)):
                        mlflow.log_metric(name, value, step=sim_day)

                # Log drift scores
                for drift in drift_results:
                    prefix = drift.get("feature_name", "unknown").replace(" ", "_")
                    mlflow.log_metric(f"drift_{prefix}_score", drift["drift_score"], step=sim_day)
                    mlflow.log_metric(f"drift_{prefix}_drifted", int(drift["is_drifted"]), step=sim_day)

                # Log params
                mlflow.log_params({
                    "sim_day": sim_day,
                    "n_drift_signals": len(drift_results),
                    "n_drifted": sum(1 for d in drift_results if d["is_drifted"]),
                })
        except Exception as e:
            logger.warning(f"Failed to log to MLflow: {e}")


def main():
    """Entry point for the orchestrator."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    orchestrator = MLOpsOrchestrator()
    orchestrator.run()


if __name__ == "__main__":
    main()
