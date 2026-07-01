"""
Seed the PostgreSQL database with initial data from CSV/JSON files.
Run this once to migrate from static files to database.
"""
import json
import csv
import logging
from datetime import datetime

from src.database.models import (
    Product, User, Interaction, ModelVersion,
    SessionLocal, init_db, engine, Base
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def seed_database():
    """Seed database with all initial data."""
    logger.info("Initializing database schema...")
    Base.metadata.create_all(bind=engine)

    db = SessionLocal()
    try:
        # Check if already seeded
        existing = db.query(Product).count()
        if existing > 0:
            logger.info(f"Database already has {existing} products. Skipping seed.")
            return

        # ── Seed Products ──
        logger.info("Seeding products...")
        with open("data/products.json") as f:
            products_data = json.load(f)

        for p in products_data:
            db.add(Product(
                id=p["id"],
                name=p["name"],
                category=p["category"],
                subcategory=p.get("subcategory"),
                brand=p.get("brand"),
                price=p["price"],
                avg_rating=p.get("avg_rating", 4.0),
                review_count=p.get("review_count", 0),
                is_prescription=p.get("is_prescription", False),
                created_at=datetime.utcnow(),
            ))
        db.commit()
        logger.info(f"  ✓ {len(products_data)} products seeded")

        # ── Seed Users ──
        logger.info("Seeding users...")
        with open("data/users.json") as f:
            users_data = json.load(f)

        for u in users_data:
            db.add(User(
                user_id=u["user_id"],
                name=u["name"],
                persona=u.get("persona"),
                age=u.get("age"),
                gender=u.get("gender"),
                description=u.get("description"),
                preferred_categories=u.get("preferred_categories"),
                feature_vector=u.get("feature_vector"),
                created_at=datetime.utcnow(),
            ))
        db.commit()
        logger.info(f"  ✓ {len(users_data)} users seeded")

        # ── Seed Interactions ──
        logger.info("Seeding interactions...")
        interactions = []
        with open("data/interactions.csv") as f:
            reader = csv.DictReader(f)
            for row in reader:
                interactions.append(Interaction(
                    user_id=row["user_id"],
                    product_id=row["product_id"],
                    interaction_type=row.get("event_type", row.get("interaction_type", "view")),
                    rating=float(row["rating"]) if row.get("rating") else None,
                    timestamp=datetime.fromisoformat(row.get("event_date", row.get("timestamp", ""))) if row.get("event_date") or row.get("timestamp") else datetime.utcnow(),
                    session_id=row.get("session_id"),
                    sim_day=0,  # Day 0 = initial historical data
                    order_id=row.get("order_id"),
                ))

        # Bulk insert in batches
        batch_size = 500
        for i in range(0, len(interactions), batch_size):
            db.bulk_save_objects(interactions[i:i + batch_size])
            db.commit()
        logger.info(f"  ✓ {len(interactions)} interactions seeded")

        # ── Register initial model version ──
        logger.info("Registering initial model version...")
        db.add(ModelVersion(
            version="v1.0.0",
            stage="production",
            trained_on_day=0,
            training_samples=len(interactions),
            val_loss=3.8188,
            hit_rate_10=0.45,
            ndcg_10=0.28,
            metadata_json={
                "architecture": {"user_dim": 32, "item_dim": 24, "embedding_dim": 64},
                "training": {"epochs": 30, "best_epoch": 25},
            },
        ))
        db.commit()
        logger.info("  ✓ Model v1.0.0 registered as production")

        logger.info("\n✅ Database seeded successfully!")
        logger.info(f"   Products: {len(products_data)}")
        logger.info(f"   Users: {len(users_data)}")
        logger.info(f"   Interactions: {len(interactions)}")

    finally:
        db.close()


if __name__ == "__main__":
    seed_database()
