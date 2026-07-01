"""
Retraining Pipeline for FarmaVida.

Triggered when drift is detected or on schedule.
Features:
- Trains new model on accumulated data
- Registers in MLflow Model Registry
- Shadow scoring comparison (challenger vs champion)
- Automatic promotion if challenger wins
"""
import logging
import pickle
import json
import os
import tempfile
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import mlflow
import mlflow.pytorch
from sqlalchemy.orm import Session
from sqlalchemy import func

from src.database.models import (
    Interaction, Product, User, ModelVersion, ShadowScore,
    SessionLocal
)
from src.training.train_pipeline import TwoTowerNet, RecommendationDataset

logger = logging.getLogger(__name__)

MLFLOW_TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI",
    "https://farmavida-mlflow.politetree-367e02b0.eastus2.azurecontainerapps.io"
)
MODEL_REGISTRY_NAME = "farmavida-two-tower"

# Training hyperparameters
RETRAIN_CONFIG = {
    "user_dim": 32,
    "item_dim": 24,
    "embedding_dim": 64,
    "hidden_dims": [128, 64],
    "lr": 0.001,
    "batch_size": 256,
    "epochs": 30,
    "temperature": 0.05,
    "patience": 10,
    "min_lr": 1e-6,
}

# Shadow scoring config
SHADOW_DAYS = 3  # Run shadow comparison for N simulated days before promoting
PROMOTION_THRESHOLD = 0.05  # Challenger must be 5% better to promote


class RetrainingPipeline:
    """Handles model retraining, evaluation, and promotion."""

    def __init__(self, db: Session, sim_day: int):
        self.db = db
        self.sim_day = sim_day
        self.artifacts_dir = tempfile.mkdtemp(prefix="farmavida_retrain_")

    def should_retrain(self) -> Tuple[bool, str]:
        """Determine if retraining is needed based on alerts and schedule."""
        from src.database.models import AlertLog

        # Check for retrain_trigger alerts in recent days
        recent_triggers = self.db.query(AlertLog).filter(
            AlertLog.alert_type == "retrain_trigger",
            AlertLog.sim_day >= self.sim_day - 3,
            AlertLog.acknowledged == False,
        ).count()

        if recent_triggers > 0:
            return True, "drift_triggered"

        # Scheduled retraining every 14 days
        last_model = self.db.query(ModelVersion).order_by(
            ModelVersion.created_at.desc()
        ).first()
        if last_model:
            days_since_last = self.sim_day - (last_model.trained_on_day or 0)
            if days_since_last >= 14:
                return True, "scheduled"

        # First model if none exists in registry
        if not last_model:
            return True, "initial"

        return False, "not_needed"

    def retrain(self) -> Dict:
        """Execute full retraining pipeline."""
        logger.info(f"Starting retraining on sim_day {self.sim_day}...")

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment("farmavida_retraining")

        with mlflow.start_run(run_name=f"retrain_day_{self.sim_day}") as run:
            # 1. Prepare training data from database
            train_data, val_data, metadata = self._prepare_data()

            mlflow.log_params({
                **RETRAIN_CONFIG,
                "sim_day": self.sim_day,
                "train_samples": len(train_data),
                "val_samples": len(val_data),
                "total_users": metadata["n_users"],
                "total_products": metadata["n_products"],
                "total_interactions": metadata["n_interactions"],
            })

            # 2. Train model
            model, train_history = self._train_model(train_data, val_data)

            # 3. Evaluate
            eval_metrics = self._evaluate_model(model, val_data)
            mlflow.log_metrics(eval_metrics)

            # 4. Generate and save artifacts
            artifacts = self._save_artifacts(model, metadata)

            # 5. Save model locally and try to log artifact to MLflow
            import tempfile
            model_path = os.path.join(self.artifacts_dir, "model.pt")
            torch.save(model.state_dict(), model_path)
            try:
                mlflow.log_artifact(model_path, "model")
            except Exception as e:
                logger.warning(f"Could not log model artifact to MLflow: {e}")
            try:
                mlflow.log_artifacts(self.artifacts_dir, "artifacts")
            except Exception as e:
                logger.warning(f"Could not log artifacts to MLflow: {e}")

            # 6. Determine new version
            new_version = self._get_next_version()

            # 7. Register in database
            model_record = ModelVersion(
                version=new_version,
                stage="staging",
                mlflow_run_id=run.info.run_id,
                trained_on_day=self.sim_day,
                training_samples=len(train_data),
                val_loss=min(train_history["val_losses"]),
                hit_rate_10=eval_metrics.get("eval_hit_rate_10", 0),
                ndcg_10=eval_metrics.get("eval_ndcg_10", 0),
                metadata_json={
                    "config": RETRAIN_CONFIG,
                    "train_history": {
                        "final_train_loss": train_history["train_losses"][-1],
                        "final_val_loss": train_history["val_losses"][-1],
                        "best_epoch": train_history["best_epoch"],
                    },
                },
            )
            self.db.add(model_record)
            self.db.commit()

            logger.info(
                f"Retraining complete: version={new_version}, "
                f"val_loss={model_record.val_loss:.4f}, "
                f"hit@10={eval_metrics.get('eval_hit_rate_10', 0):.4f}"
            )

            return {
                "version": new_version,
                "stage": "staging",
                "mlflow_run_id": run.info.run_id,
                "val_loss": model_record.val_loss,
                "eval_metrics": eval_metrics,
            }

    def _prepare_data(self) -> Tuple[Dataset, Dataset, Dict]:
        """Prepare training data from all accumulated interactions."""
        # Load all products and their features
        products = self.db.query(Product).filter(Product.active == True).all()
        users = self.db.query(User).filter(User.active == True).all()

        # Build product features (24-dim)
        product_features = {}
        for p in products:
            features = self._build_product_features(p)
            product_features[p.id] = features

        # Build user features (32-dim)
        user_features = {}
        for u in users:
            if u.feature_vector:
                user_features[u.user_id] = u.feature_vector
            else:
                user_features[u.user_id] = self._build_user_features_from_interactions(u)

        # Get positive interactions (purchases + high ratings)
        positive_interactions = self.db.query(Interaction).filter(
            Interaction.interaction_type.in_(["purchase", "rating"]),
        ).all()

        # Filter to those with valid features
        pairs = []
        for inter in positive_interactions:
            if inter.user_id in user_features and inter.product_id in product_features:
                if inter.interaction_type == "rating" and inter.rating and inter.rating < 4.0:
                    continue
                pairs.append((
                    user_features[inter.user_id],
                    product_features[inter.product_id],
                    1.0
                ))

        # Split 80/20 by time (use sim_day ordering)
        split_idx = int(len(pairs) * 0.8)
        train_pairs = pairs[:split_idx]
        val_pairs = pairs[split_idx:]

        train_dataset = PairDataset(train_pairs)
        val_dataset = PairDataset(val_pairs)

        metadata = {
            "n_users": len(users),
            "n_products": len(products),
            "n_interactions": len(positive_interactions),
            "product_features": product_features,
            "user_features": user_features,
            "product_ids": [p.id for p in products],
            "products_catalog": {p.id: self._product_to_dict(p) for p in products},
        }

        return train_dataset, val_dataset, metadata

    def _build_product_features(self, product: Product) -> List[float]:
        """Build 24-dim product feature vector."""
        features = []
        # Category one-hot (6)
        cats = ["medications", "beauty", "hygiene", "supplements", "baby", "wellness"]
        features.extend([1.0 if product.category == c else 0.0 for c in cats])
        # Price normalized (1)
        features.append(min(product.price / 100.0, 1.0))
        # Rating normalized (1)
        features.append((product.avg_rating or 4.0) / 5.0)
        # Review count bucket (1)
        features.append(min((product.review_count or 0) / 100.0, 1.0))
        # Is prescription (1)
        features.append(1.0 if product.is_prescription else 0.0)
        # Padding to 24 dims
        features.extend([0.0] * (24 - len(features)))
        return features[:24]

    def _build_user_features_from_interactions(self, user: User) -> List[float]:
        """Build 32-dim features from user's interaction history."""
        # Simple fallback - use persona-based defaults
        features = [0.0] * 32
        persona_map = {"fitness_health": [1, 0, 0], "beauty_skincare": [0, 1, 0], "family_medications": [0, 0, 1]}
        persona_vec = persona_map.get(user.persona, [0.33, 0.33, 0.33])
        features[19:22] = persona_vec
        return features

    def _product_to_dict(self, product: Product) -> Dict:
        return {
            "id": product.id,
            "name": product.name,
            "category": product.category,
            "subcategory": product.subcategory,
            "brand": product.brand,
            "price": product.price,
            "avg_rating": product.avg_rating,
            "is_prescription": product.is_prescription,
        }

    def _train_model(self, train_data: Dataset, val_data: Dataset) -> Tuple[TwoTowerNet, Dict]:
        """Train Two-Tower model."""
        config = RETRAIN_CONFIG
        model = TwoTowerNet(
            user_dim=config["user_dim"],
            item_dim=config["item_dim"],
            embedding_dim=config["embedding_dim"],
            hidden_dims=config["hidden_dims"],
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5, min_lr=config["min_lr"]
        )

        train_loader = DataLoader(train_data, batch_size=config["batch_size"], shuffle=True)
        val_loader = DataLoader(val_data, batch_size=config["batch_size"])

        history = {"train_losses": [], "val_losses": [], "best_epoch": 0}
        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(config["epochs"]):
            # Train
            model.train()
            train_losses = []
            for user_feat, item_feat, _ in train_loader:
                optimizer.zero_grad()
                user_emb, item_emb = model(user_feat, item_feat)
                loss = model.compute_loss(user_emb, item_emb)

                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())

            # Validate
            model.eval()
            val_losses = []
            with torch.no_grad():
                for user_feat, item_feat, _ in val_loader:
                    user_emb, item_emb = model(user_feat, item_feat)
                    loss = model.compute_loss(user_emb, item_emb)
                    val_losses.append(loss.item())

            avg_train = np.mean(train_losses)
            avg_val = np.mean(val_losses) if val_losses else avg_train
            history["train_losses"].append(avg_train)
            history["val_losses"].append(avg_val)

            scheduler.step(avg_val)

            # Log to MLflow
            mlflow.log_metrics({
                "train_loss": avg_train,
                "val_loss": avg_val,
                "lr": optimizer.param_groups[0]["lr"],
            }, step=epoch)

            # Early stopping
            if avg_val < best_val_loss:
                best_val_loss = avg_val
                history["best_epoch"] = epoch
                patience_counter = 0
                # Save best model state
                best_state = model.state_dict().copy()
            else:
                patience_counter += 1
                if patience_counter >= config["patience"]:
                    logger.info(f"Early stopping at epoch {epoch}")
                    break

        # Restore best model
        model.load_state_dict(best_state)
        return model, history

    def _evaluate_model(self, model: TwoTowerNet, val_data: Dataset) -> Dict[str, float]:
        """Evaluate model on validation set."""
        model.eval()
        val_loader = DataLoader(val_data, batch_size=256)

        all_user_embs = []
        all_item_embs = []

        with torch.no_grad():
            for user_feat, item_feat, _ in val_loader:
                user_emb = model.get_user_embedding(user_feat)
                item_emb = model.get_item_embedding(item_feat)
                all_user_embs.append(user_emb)
                all_item_embs.append(item_emb)

        if not all_user_embs:
            return {"eval_hit_rate_10": 0.0, "eval_ndcg_10": 0.0}

        user_embs = torch.cat(all_user_embs).numpy()
        item_embs = torch.cat(all_item_embs).numpy()

        # Compute similarity matrix
        sim_matrix = np.dot(user_embs, item_embs.T)
        n = min(len(user_embs), len(item_embs))

        # Hit@10 and NDCG@10 (positive pairs are on diagonal)
        hits = 0
        ndcg_scores = []
        for i in range(n):
            scores = sim_matrix[i]
            top_k_indices = np.argsort(-scores)[:10]
            if i in top_k_indices:
                hits += 1
                rank = np.where(top_k_indices == i)[0][0]
                ndcg_scores.append(1.0 / np.log2(rank + 2))
            else:
                ndcg_scores.append(0.0)

        return {
            "eval_hit_rate_10": hits / n if n > 0 else 0.0,
            "eval_ndcg_10": float(np.mean(ndcg_scores)) if ndcg_scores else 0.0,
            "eval_samples": n,
        }

    def _save_artifacts(self, model: TwoTowerNet, metadata: Dict) -> Dict:
        """Save model artifacts to disk."""
        # Save model weights
        model_path = os.path.join(self.artifacts_dir, "two_tower_model.pt")
        torch.save(model.state_dict(), model_path)

        # Compute product embeddings
        product_features = metadata["product_features"]
        product_ids = metadata["product_ids"]

        all_features = [product_features[pid] for pid in product_ids]
        features_tensor = torch.FloatTensor(all_features)

        model.eval()
        with torch.no_grad():
            product_embeddings = model.get_item_embedding(features_tensor).numpy()

        # Save artifacts pickle
        artifacts = {
            "product_embeddings": product_embeddings,
            "product_ids": product_ids,
            "user_features": metadata["user_features"],
            "products_catalog": metadata["products_catalog"],
        }
        pkl_path = os.path.join(self.artifacts_dir, "model_artifacts.pkl")
        with open(pkl_path, "wb") as f:
            pickle.dump(artifacts, f)

        # Save metadata
        meta = {
            "version": self._get_next_version(),
            "trained_on_day": self.sim_day,
            "n_products": len(product_ids),
            "n_users": metadata["n_users"],
            "embedding_dim": RETRAIN_CONFIG["embedding_dim"],
            "timestamp": datetime.utcnow().isoformat(),
        }
        meta_path = os.path.join(self.artifacts_dir, "model_metadata.json")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        return {"model_path": model_path, "artifacts_path": pkl_path}

    def _get_next_version(self) -> str:
        """Generate next model version string."""
        last = self.db.query(ModelVersion).order_by(
            ModelVersion.id.desc()
        ).first()
        if not last:
            return "v2.0.0"
        # Parse version and increment
        parts = last.version.replace("v", "").split(".")
        major, minor, patch = int(parts[0]), int(parts[1]), int(parts[2])
        return f"v{major}.{minor}.{patch + 1}"


class ShadowScoringPipeline:
    """Compare champion vs challenger model in shadow mode."""

    def __init__(self, db: Session, champion_model, challenger_model,
                 champion_version: str, challenger_version: str):
        self.db = db
        self.champion = champion_model
        self.challenger = challenger_model
        self.champion_version = champion_version
        self.challenger_version = challenger_version

    def score_day(self, sim_day: int) -> Dict:
        """Run shadow scoring for a day's interactions."""
        # Get users who had purchases today
        purchases = self.db.query(Interaction).filter(
            Interaction.sim_day == sim_day,
            Interaction.interaction_type == "purchase"
        ).all()

        user_purchases: Dict[str, List[str]] = {}
        for p in purchases:
            user_purchases.setdefault(p.user_id, []).append(p.product_id)

        champion_hits = 0
        challenger_hits = 0
        total_users = 0

        for user_id, bought in user_purchases.items():
            user = self.db.query(User).get(user_id)
            if not user or not user.feature_vector:
                continue

            # Get recommendations from both models
            user_feat = torch.FloatTensor(user.feature_vector).unsqueeze(0)

            with torch.no_grad():
                champ_recs = self._get_recs(self.champion, user_feat, n=10)
                chall_recs = self._get_recs(self.challenger, user_feat, n=10)

            champ_hit = any(pid in champ_recs for pid in bought)
            chall_hit = any(pid in chall_recs for pid in bought)

            if champ_hit:
                champion_hits += 1
            if chall_hit:
                challenger_hits += 1
            total_users += 1

            # Log shadow score
            self.db.add(ShadowScore(
                sim_day=sim_day,
                user_id=user_id,
                champion_version=self.champion_version,
                challenger_version=self.challenger_version,
                champion_recommendations=champ_recs,
                challenger_recommendations=chall_recs,
                actual_interactions=bought,
                champion_hit=champ_hit,
                challenger_hit=chall_hit,
            ))

        self.db.commit()

        return {
            "sim_day": sim_day,
            "total_users": total_users,
            "champion_hits": champion_hits,
            "challenger_hits": challenger_hits,
            "champion_hit_rate": champion_hits / total_users if total_users > 0 else 0,
            "challenger_hit_rate": challenger_hits / total_users if total_users > 0 else 0,
        }

    def should_promote(self) -> Tuple[bool, Dict]:
        """Determine if challenger should be promoted based on shadow results."""
        # Get all shadow scores for the challenger
        scores = self.db.query(ShadowScore).filter(
            ShadowScore.challenger_version == self.challenger_version
        ).all()

        if len(scores) < 10:
            return False, {"reason": "insufficient_data", "n_scores": len(scores)}

        champion_hits = sum(1 for s in scores if s.champion_hit)
        challenger_hits = sum(1 for s in scores if s.challenger_hit)
        total = len(scores)

        champ_rate = champion_hits / total
        chall_rate = challenger_hits / total

        improvement = (chall_rate - champ_rate) / champ_rate if champ_rate > 0 else 0

        decision = improvement >= PROMOTION_THRESHOLD
        return decision, {
            "champion_hit_rate": champ_rate,
            "challenger_hit_rate": chall_rate,
            "improvement": improvement,
            "threshold": PROMOTION_THRESHOLD,
            "n_evaluations": total,
            "decision": "promote" if decision else "reject",
        }

    def _get_recs(self, model, user_feat, n=10) -> List[str]:
        """Get top-N product IDs from a model."""
        # This would use the model's product embeddings
        # Simplified - in production this uses the full scoring pipeline
        user_emb = model.get_user_embedding(user_feat).numpy()
        # For now return empty - will be connected to actual embeddings
        return []


class PairDataset(Dataset):
    """Simple dataset for (user_feat, item_feat, label) triples."""

    def __init__(self, pairs: List[Tuple]):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        user_feat, item_feat, label = self.pairs[idx]
        return (
            torch.FloatTensor(user_feat),
            torch.FloatTensor(item_feat),
            torch.FloatTensor([label]),
        )


def run_retraining(sim_day: int) -> Optional[Dict]:
    """Run retraining if needed. Called by orchestrator."""
    db = SessionLocal()
    try:
        pipeline = RetrainingPipeline(db, sim_day)
        should, reason = pipeline.should_retrain()

        if not should:
            logger.info(f"Day {sim_day}: No retraining needed ({reason})")
            return None

        logger.info(f"Day {sim_day}: Triggering retraining (reason: {reason})")
        result = pipeline.retrain()
        result["trigger_reason"] = reason
        return result
    finally:
        db.close()
