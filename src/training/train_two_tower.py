"""
Two-Tower model training pipeline with MLflow tracking.
Orchestrates data loading, training, evaluation, and model registration
for the drugstore product recommendation system.
"""
import argparse
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import faiss
import mlflow
import mlflow.pytorch
from pathlib import Path
from typing import Dict, Any

from src.models.two_tower import TwoTowerModel, TwoTowerConfig, TwoTowerDataset


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def train_epoch(
    model: TwoTowerModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Train for one epoch, return average loss."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for user_features, item_features in dataloader:
        user_features = user_features.to(device)
        item_features = item_features.to(device)

        optimizer.zero_grad()
        user_emb, item_emb = model(user_features, item_features)
        loss = model.compute_loss(user_emb, item_emb)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


def evaluate(
    model: TwoTowerModel,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate model on validation set."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_user_emb = []
    all_item_emb = []

    with torch.no_grad():
        for user_features, item_features in dataloader:
            user_features = user_features.to(device)
            item_features = item_features.to(device)

            user_emb, item_emb = model(user_features, item_features)
            loss = model.compute_loss(user_emb, item_emb)

            total_loss += loss.item()
            num_batches += 1
            all_user_emb.append(user_emb.cpu())
            all_item_emb.append(item_emb.cpu())

    # Compute recall@K metrics
    all_user_emb = torch.cat(all_user_emb, dim=0).numpy()
    all_item_emb = torch.cat(all_item_emb, dim=0).numpy()

    metrics = {
        "val_loss": total_loss / num_batches,
        "recall@10": _compute_recall_at_k(all_user_emb, all_item_emb, k=10),
        "recall@50": _compute_recall_at_k(all_user_emb, all_item_emb, k=50),
        "recall@100": _compute_recall_at_k(all_user_emb, all_item_emb, k=100),
    }

    return metrics


def _compute_recall_at_k(
    user_embeddings: np.ndarray,
    item_embeddings: np.ndarray,
    k: int,
) -> float:
    """
    Compute Recall@K using FAISS for efficient similarity search.
    Assumes diagonal pairs are positive (user[i] should retrieve item[i]).
    """
    dim = item_embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # Inner product (cosine sim since normalized)
    index.add(item_embeddings.astype(np.float32))

    # Search top-K for each user
    _, indices = index.search(user_embeddings.astype(np.float32), k)

    # Check if true positive (diagonal) is in top-K
    hits = 0
    for i, retrieved in enumerate(indices):
        if i in retrieved:
            hits += 1

    return hits / len(user_embeddings)


def build_ann_index(
    model: TwoTowerModel,
    item_features: torch.Tensor,
    config: Dict[str, Any],
) -> faiss.Index:
    """Build FAISS ANN index for production serving."""
    item_embeddings = model.get_item_embedding(item_features).numpy()
    dim = item_embeddings.shape[1]

    nlist = config["serving"]["ann_nlist"]
    quantizer = faiss.IndexFlatIP(dim)
    index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
    index.train(item_embeddings)
    index.add(item_embeddings)

    return index


def main(config_path: str):
    config = load_config(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Model configuration
    model_config = TwoTowerConfig(
        user_feature_dim=config["model"]["user_embedding_dim"],
        item_feature_dim=config["model"]["item_embedding_dim"],
        embedding_dim=config["model"]["item_embedding_dim"],
        hidden_layers=config["model"]["hidden_layers"],
        dropout=config["model"]["dropout"],
        temperature=config["model"]["temperature"],
    )

    model = TwoTowerModel(model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    # MLflow tracking
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    with mlflow.start_run():
        mlflow.log_params({
            "embedding_dim": model_config.embedding_dim,
            "hidden_layers": str(model_config.hidden_layers),
            "dropout": model_config.dropout,
            "temperature": model_config.temperature,
            "learning_rate": config["training"]["learning_rate"],
            "batch_size": config["training"]["batch_size"],
        })

        # Training loop placeholder
        # In production, data would be loaded from Databricks feature tables
        print(f"Training Two-Tower model on device: {device}")
        print(f"Config: {model_config}")
        print("Data loading from feature store would happen here...")

        # After training, build ANN index for serving
        # index = build_ann_index(model, all_item_features, config)
        # faiss.write_index(index, "artifacts/product_index.faiss")

        # Register model
        # mlflow.pytorch.log_model(model, "two_tower_model")

        print("Training pipeline complete (demo mode).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    main(args.config)
