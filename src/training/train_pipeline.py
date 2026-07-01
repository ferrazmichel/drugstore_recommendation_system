"""
Standalone training pipeline for the Two-Tower model using synthetic data.
No external dependencies beyond PyTorch and standard libraries.
Designed to run locally or in Azure.
"""
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Dict, List, Tuple
import pickle
import os

# ─────────────────────────────────────────────────────────────────
# Data paths
# ─────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────────
# Feature Engineering (lightweight, no Spark needed)
# ─────────────────────────────────────────────────────────────────

CATEGORY_MAP = {"medications": 0, "beauty": 1, "hygiene": 2, "supplements": 3, "baby": 4, "wellness": 5}
SUBCATEGORY_MAP = {}  # Will be built dynamically
BRAND_MAP = {}  # Will be built dynamically


def build_product_features(products_df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Build product feature vectors from catalog."""
    global SUBCATEGORY_MAP, BRAND_MAP

    # Build mappings
    subcategories = products_df["subcategory"].unique().tolist()
    SUBCATEGORY_MAP = {s: i for i, s in enumerate(subcategories)}
    brands = products_df["brand"].unique().tolist()
    BRAND_MAP = {b: i for i, b in enumerate(brands)}

    product_features = {}
    for _, row in products_df.iterrows():
        features = np.zeros(24, dtype=np.float32)  # 24-dim product feature vector

        # Category one-hot (6 dims)
        cat_idx = CATEGORY_MAP.get(row["category"], 0)
        features[cat_idx] = 1.0

        # Normalized price (1 dim)
        features[6] = row["price"] / 200.0  # Normalize to ~[0,1]

        # Popularity score (1 dim)
        features[7] = row["popularity_score"]

        # Average rating normalized (1 dim)
        features[8] = row["avg_rating"] / 5.0

        # Is prescription (1 dim)
        features[9] = 1.0 if row["is_prescription"] else 0.0

        # Margin tier normalized (1 dim)
        features[10] = row["margin_tier"] / 3.0

        # Subcategory hash (4 dims - embedding-like)
        sub_idx = SUBCATEGORY_MAP.get(row["subcategory"], 0)
        np.random.seed(sub_idx + 100)
        features[11:15] = np.random.randn(4) * 0.5

        # Brand hash (4 dims)
        brand_idx = BRAND_MAP.get(row["brand"], 0)
        np.random.seed(brand_idx + 200)
        features[15:19] = np.random.randn(4) * 0.5

        # Seasonal encoding (4 dims - sin/cos for seasonality)
        seasonal_map = {"none": 0, "summer": 0.25, "winter": 0.5, "spring": 0.75}
        season_val = seasonal_map.get(row.get("seasonal", "none"), 0)
        features[19] = np.sin(2 * np.pi * season_val)
        features[20] = np.cos(2 * np.pi * season_val)

        # Review count normalized (1 dim)
        features[21] = min(row.get("review_count", 0) / 500.0, 1.0)

        # In stock (1 dim)
        features[22] = 1.0 if row.get("in_stock", True) else 0.0

        # Reserved (1 dim)
        features[23] = 0.0

        product_features[row["id"]] = features

    return product_features


def build_user_features(users_data: List[Dict], interactions_df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Build user feature vectors from profile + interaction history."""
    user_features = {}

    for user in users_data:
        uid = user["user_id"]
        features = np.zeros(32, dtype=np.float32)  # 32-dim user feature vector

        # Age normalized (1 dim)
        features[0] = user["age"] / 60.0

        # Gender encoding (1 dim)
        features[1] = 1.0 if user["gender"] == "F" else 0.0

        # Category affinity (6 dims) - from interaction history
        user_interactions = interactions_df[
            (interactions_df["user_id"] == uid) & (interactions_df["event_type"] == "purchase")
        ]
        if len(user_interactions) > 0:
            cat_counts = user_interactions["product_category"].value_counts()
            total = cat_counts.sum()
            for cat, count in cat_counts.items():
                if cat in CATEGORY_MAP:
                    features[2 + CATEGORY_MAP[cat]] = count / total

        # Purchase frequency normalized (1 dim)
        features[8] = 1.0 / max(user["purchase_frequency_days"], 1) * 30  # Normalized to monthly

        # Average order value normalized (1 dim)
        features[9] = user["avg_order_value"] / 200.0

        # Brand loyalty (1 dim)
        features[10] = user["brand_loyalty"]

        # Price sensitivity (1 dim)
        features[11] = user["price_sensitivity"]

        # Interaction intensity features (from history)
        all_user_events = interactions_df[interactions_df["user_id"] == uid]
        views = len(all_user_events[all_user_events["event_type"] == "view"])
        carts = len(all_user_events[all_user_events["event_type"] == "add_to_cart"])
        purchases = len(all_user_events[all_user_events["event_type"] == "purchase"])

        features[12] = min(views / 200.0, 1.0)  # View intensity
        features[13] = min(carts / 50.0, 1.0)  # Cart intensity
        features[14] = min(purchases / 30.0, 1.0)  # Purchase intensity
        features[15] = carts / max(views, 1)  # View-to-cart rate
        features[16] = purchases / max(carts, 1)  # Cart-to-purchase rate

        # Recency features (normalized days since last activity)
        if len(all_user_events) > 0:
            last_event = pd.to_datetime(all_user_events["event_date"]).max()
            max_date = pd.to_datetime(interactions_df["event_date"]).max()
            days_since = (max_date - last_event).days
            features[17] = max(1.0 - days_since / 90.0, 0.0)  # Recency score

        # Average price tier of purchases (1 dim)
        features[18] = user["avg_order_value"] / 160.0  # Rough price tier

        # Remaining dims (19-31) as persona embedding
        persona_seed = hash(user.get("persona", "general")) % 10000
        np.random.seed(persona_seed)
        features[19:32] = np.random.randn(13) * 0.3

        user_features[uid] = features

    return user_features


# ─────────────────────────────────────────────────────────────────
# Dataset for Two-Tower training
# ─────────────────────────────────────────────────────────────────

class RecommendationDataset(Dataset):
    """Dataset of (user, item) positive pairs from purchase interactions."""

    def __init__(self, user_features: Dict[str, np.ndarray], product_features: Dict[str, np.ndarray],
                 interactions: List[Tuple[str, str]]):
        self.user_features = user_features
        self.product_features = product_features
        self.interactions = interactions

    def __len__(self):
        return len(self.interactions)

    def __getitem__(self, idx):
        uid, pid = self.interactions[idx]
        return (
            torch.FloatTensor(self.user_features[uid]),
            torch.FloatTensor(self.product_features[pid]),
        )


# ─────────────────────────────────────────────────────────────────
# Two-Tower Model (simplified for this pipeline)
# ─────────────────────────────────────────────────────────────────

class TwoTowerNet(nn.Module):
    """Two-Tower model for candidate generation."""

    def __init__(self, user_dim=32, item_dim=24, embedding_dim=64, hidden_dims=[128, 64]):
        super().__init__()
        self.embedding_dim = embedding_dim

        # User tower
        user_layers = []
        prev = user_dim
        for h in hidden_dims:
            user_layers.extend([nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.2)])
            prev = h
        user_layers.append(nn.Linear(prev, embedding_dim))
        self.user_tower = nn.Sequential(*user_layers)

        # Item tower
        item_layers = []
        prev = item_dim
        for h in hidden_dims:
            item_layers.extend([nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.2)])
            prev = h
        item_layers.append(nn.Linear(prev, embedding_dim))
        self.item_tower = nn.Sequential(*item_layers)

        self.temperature = 0.05

    def forward(self, user_features, item_features):
        user_emb = F.normalize(self.user_tower(user_features), p=2, dim=1)
        item_emb = F.normalize(self.item_tower(item_features), p=2, dim=1)
        return user_emb, item_emb

    def compute_loss(self, user_emb, item_emb):
        similarity = torch.matmul(user_emb, item_emb.T) / self.temperature
        labels = torch.arange(similarity.size(0), device=similarity.device)
        return F.cross_entropy(similarity, labels)

    def get_user_embedding(self, user_features):
        self.eval()
        with torch.no_grad():
            return F.normalize(self.user_tower(user_features), p=2, dim=1)

    def get_item_embedding(self, item_features):
        self.eval()
        with torch.no_grad():
            return F.normalize(self.item_tower(item_features), p=2, dim=1)


# ─────────────────────────────────────────────────────────────────
# Training Pipeline
# ─────────────────────────────────────────────────────────────────

def train_model():
    print("=" * 60)
    print("DRUGSTORE RECOMMENDATION - TWO-TOWER TRAINING")
    print("=" * 60)

    # Load data
    print("\n[1/6] Loading data...")
    products_df = pd.read_csv(DATA_DIR / "products.csv")
    with open(DATA_DIR / "users.json") as f:
        users_data = json.load(f)
    interactions_df = pd.read_csv(DATA_DIR / "interactions.csv")

    print(f"  Products: {len(products_df)}")
    print(f"  Users: {len(users_data)}")
    print(f"  Interactions: {len(interactions_df)}")

    # Build features
    print("\n[2/6] Building features...")
    product_features = build_product_features(products_df)
    user_features = build_user_features(users_data, interactions_df)
    print(f"  Product feature dim: 24")
    print(f"  User feature dim: 32")

    # Create positive pairs (user, product) from purchases
    print("\n[3/6] Creating training pairs...")
    purchases = interactions_df[interactions_df["event_type"] == "purchase"]
    positive_pairs = list(zip(purchases["user_id"].values, purchases["product_id"].values))

    # Filter valid pairs (user and product must have features)
    valid_pairs = [(u, p) for u, p in positive_pairs if u in user_features and p in product_features]
    print(f"  Total positive pairs: {len(valid_pairs)}")

    # Train/val split (80/20 temporal)
    split_idx = int(len(valid_pairs) * 0.8)
    train_pairs = valid_pairs[:split_idx]
    val_pairs = valid_pairs[split_idx:]

    train_dataset = RecommendationDataset(user_features, product_features, train_pairs)
    val_dataset = RecommendationDataset(user_features, product_features, val_pairs)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, drop_last=True)

    # Initialize model
    print("\n[4/6] Initializing model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TwoTowerNet(user_dim=32, item_dim=24, embedding_dim=64, hidden_dims=[128, 64]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    print(f"  Device: {device}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Training loop
    print("\n[5/6] Training...")
    best_val_loss = float("inf")
    epochs = 30

    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0.0
        for user_feat, item_feat in train_loader:
            user_feat, item_feat = user_feat.to(device), item_feat.to(device)
            optimizer.zero_grad()
            user_emb, item_emb = model(user_feat, item_feat)
            loss = model.compute_loss(user_emb, item_emb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validate
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for user_feat, item_feat in val_loader:
                user_feat, item_feat = user_feat.to(device), item_feat.to(device)
                user_emb, item_emb = model(user_feat, item_feat)
                loss = model.compute_loss(user_emb, item_emb)
                val_loss += loss.item()

        val_loss /= max(len(val_loader), 1)
        scheduler.step(val_loss)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), ARTIFACTS_DIR / "two_tower_model.pt")

    print(f"\n  Best validation loss: {best_val_loss:.4f}")

    # Build product embeddings index
    print("\n[6/6] Building product embedding index...")
    model.load_state_dict(torch.load(ARTIFACTS_DIR / "two_tower_model.pt", weights_only=True))
    model.eval()

    product_ids = list(product_features.keys())
    product_feat_matrix = np.stack([product_features[pid] for pid in product_ids])
    product_feat_tensor = torch.FloatTensor(product_feat_matrix).to(device)

    with torch.no_grad():
        product_embeddings = model.get_item_embedding(product_feat_tensor).cpu().numpy()

    # Save artifacts
    artifacts = {
        "product_ids": product_ids,
        "product_embeddings": product_embeddings,
        "product_features": product_features,
        "user_features": user_features,
        "model_config": {"user_dim": 32, "item_dim": 24, "embedding_dim": 64, "hidden_dims": [128, 64]},
    }
    with open(ARTIFACTS_DIR / "model_artifacts.pkl", "wb") as f:
        pickle.dump(artifacts, f)

    # Save model metadata
    metadata = {
        "model_version": "v1.0.0",
        "trained_at": pd.Timestamp.now().isoformat(),
        "num_products": len(product_ids),
        "num_users": len(user_features),
        "embedding_dim": 64,
        "best_val_loss": float(best_val_loss),
        "epochs_trained": epochs,
    }
    with open(ARTIFACTS_DIR / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n  Saved model to: {ARTIFACTS_DIR / 'two_tower_model.pt'}")
    print(f"  Saved artifacts to: {ARTIFACTS_DIR / 'model_artifacts.pkl'}")
    print(f"  Product embeddings shape: {product_embeddings.shape}")

    # Quick demo: show recommendations for each main user
    print("\n" + "=" * 60)
    print("DEMO: Recommendations for main users")
    print("=" * 60)

    for user in users_data[:3]:
        uid = user["user_id"]
        user_feat = torch.FloatTensor(user_features[uid]).unsqueeze(0).to(device)
        user_emb = model.get_user_embedding(user_feat).cpu().numpy()

        # Cosine similarity with all products
        scores = np.dot(product_embeddings, user_emb.T).flatten()
        top_indices = np.argsort(-scores)[:10]

        print(f"\n  {user['name']} ({user['persona']}):")
        for rank, idx in enumerate(top_indices[:5], 1):
            pid = product_ids[idx]
            product = products_df[products_df["id"] == pid].iloc[0]
            print(f"    {rank}. {product['name']} ({product['category']}) - score: {scores[idx]:.3f}")

    print("\n✓ Training complete!")
    return model, artifacts


if __name__ == "__main__":
    train_model()
