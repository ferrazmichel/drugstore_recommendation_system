"""
Database schema and connection management for FarmaVida.
Uses SQLAlchemy for ORM with PostgreSQL backend.
"""
import os
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    Column, String, Float, Integer, Boolean, DateTime, Text, JSON,
    ForeignKey, Index, create_engine, text
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship
from sqlalchemy.pool import QueuePool

Base = declarative_base()

# ── Connection ──
DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "sqlite:///data/farmavida_monitoring.db"
)

# Adjust engine settings based on backend
if DATABASE_URL.startswith("sqlite"):
    engine = create_engine(
        DATABASE_URL,
        connect_args={"check_same_thread": False},
        pool_pre_ping=True,
    )
else:
    engine = create_engine(
        DATABASE_URL,
        poolclass=QueuePool,
        pool_size=5,
        max_overflow=10,
        pool_timeout=30,
        pool_recycle=1800,
    )
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ── Models ──

class Product(Base):
    __tablename__ = "products"

    id = Column(String(20), primary_key=True)
    name = Column(String(200), nullable=False)
    category = Column(String(50), nullable=False)
    subcategory = Column(String(50))
    brand = Column(String(100))
    price = Column(Float, nullable=False)
    avg_rating = Column(Float, default=4.0)
    review_count = Column(Integer, default=0)
    is_prescription = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    active = Column(Boolean, default=True)

    interactions = relationship("Interaction", back_populates="product")


class User(Base):
    __tablename__ = "users"

    user_id = Column(String(50), primary_key=True)
    name = Column(String(200), nullable=False)
    persona = Column(String(50))
    age = Column(Integer)
    gender = Column(String(10))
    description = Column(Text)
    preferred_categories = Column(JSON)
    feature_vector = Column(JSON)  # 32-dim user features
    created_at = Column(DateTime, default=datetime.utcnow)
    active = Column(Boolean, default=True)

    interactions = relationship("Interaction", back_populates="user")


class Interaction(Base):
    __tablename__ = "interactions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(50), ForeignKey("users.user_id"), nullable=False)
    product_id = Column(String(20), ForeignKey("products.id"), nullable=False)
    interaction_type = Column(String(20), nullable=False)  # view, click, add_to_cart, purchase, rating
    rating = Column(Float, nullable=True)
    timestamp = Column(DateTime, nullable=False)
    session_id = Column(String(50))
    sim_day = Column(Integer, nullable=False)  # Simulation day counter
    order_id = Column(String(50))  # Groups purchases into orders

    user = relationship("User", back_populates="interactions")
    product = relationship("Product", back_populates="interactions")

    __table_args__ = (
        Index("ix_interactions_user_ts", "user_id", "timestamp"),
        Index("ix_interactions_product_ts", "product_id", "timestamp"),
        Index("ix_interactions_sim_day", "sim_day"),
        Index("ix_interactions_type", "interaction_type"),
    )


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    version = Column(String(20), nullable=False, unique=True)
    stage = Column(String(20), default="staging")  # staging, production, shadow, archived
    mlflow_run_id = Column(String(50))
    trained_on_day = Column(Integer)  # sim_day when training happened
    training_samples = Column(Integer)
    val_loss = Column(Float)
    hit_rate_10 = Column(Float)
    ndcg_10 = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)
    promoted_at = Column(DateTime, nullable=True)
    archived_at = Column(DateTime, nullable=True)
    metadata_json = Column(JSON)


class MetricLog(Base):
    __tablename__ = "metric_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    sim_day = Column(Integer, nullable=False)
    metric_name = Column(String(100), nullable=False)
    metric_value = Column(Float, nullable=False)
    model_version = Column(String(20))
    details = Column(JSON)
    recorded_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("ix_metrics_day_name", "sim_day", "metric_name"),
    )


class DriftLog(Base):
    __tablename__ = "drift_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    sim_day = Column(Integer, nullable=False)
    drift_type = Column(String(50), nullable=False)  # feature_drift, prediction_drift, concept_drift
    feature_name = Column(String(100))
    drift_score = Column(Float, nullable=False)
    threshold = Column(Float, nullable=False)
    is_drifted = Column(Boolean, nullable=False)
    p_value = Column(Float)
    details = Column(JSON)
    recorded_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("ix_drift_day", "sim_day"),
    )


class AlertLog(Base):
    __tablename__ = "alert_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    sim_day = Column(Integer, nullable=False)
    alert_type = Column(String(50), nullable=False)  # drift_alert, performance_alert, retrain_trigger
    severity = Column(String(20), nullable=False)  # warning, critical
    message = Column(Text, nullable=False)
    email_sent = Column(Boolean, default=False)
    acknowledged = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class ShadowScore(Base):
    __tablename__ = "shadow_scores"

    id = Column(Integer, primary_key=True, autoincrement=True)
    sim_day = Column(Integer, nullable=False)
    user_id = Column(String(50), nullable=False)
    champion_version = Column(String(20), nullable=False)
    challenger_version = Column(String(20), nullable=False)
    champion_recommendations = Column(JSON)  # list of product_ids
    challenger_recommendations = Column(JSON)
    actual_interactions = Column(JSON)  # what user actually did
    champion_hit = Column(Boolean)
    challenger_hit = Column(Boolean)
    recorded_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("ix_shadow_day", "sim_day"),
    )


# ── Schema creation ──

def init_db():
    """Create all tables."""
    Base.metadata.create_all(bind=engine)


def reset_db():
    """Drop and recreate all tables (use with caution)."""
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)


if __name__ == "__main__":
    print("Initializing database schema...")
    init_db()
    print("Done! All tables created.")
