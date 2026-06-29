"""
Two-Tower Neural Network for candidate generation.

Architecture:
- User Tower: Encodes customer features into a dense embedding
- Product Tower: Encodes product features into a dense embedding
- Training: Contrastive loss (in-batch negatives + hard negatives)
- Serving: Pre-compute product embeddings, use ANN for retrieval
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class TwoTowerConfig:
    user_feature_dim: int
    item_feature_dim: int
    embedding_dim: int = 128
    hidden_layers: List[int] = None
    dropout: float = 0.2
    temperature: float = 0.05

    def __post_init__(self):
        if self.hidden_layers is None:
            self.hidden_layers = [256, 128]


class Tower(nn.Module):
    """Generic tower network that maps input features to an embedding."""

    def __init__(self, input_dim: int, hidden_layers: List[int], output_dim: int, dropout: float):
        super().__init__()
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_layers:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedding = self.network(x)
        # L2 normalize for cosine similarity
        return F.normalize(embedding, p=2, dim=1)


class TwoTowerModel(nn.Module):
    """
    Two-Tower model for drugstore product recommendation candidate generation.

    The model learns separate embeddings for customers and products in a shared
    latent space where similarity indicates relevance.
    """

    def __init__(self, config: TwoTowerConfig):
        super().__init__()
        self.config = config

        self.user_tower = Tower(
            input_dim=config.user_feature_dim,
            hidden_layers=config.hidden_layers,
            output_dim=config.embedding_dim,
            dropout=config.dropout,
        )

        self.item_tower = Tower(
            input_dim=config.item_feature_dim,
            hidden_layers=config.hidden_layers,
            output_dim=config.embedding_dim,
            dropout=config.dropout,
        )

        self.temperature = config.temperature

    def forward(
        self,
        user_features: torch.Tensor,
        item_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute customer and product embeddings.

        Args:
            user_features: [batch_size, user_feature_dim]
            item_features: [batch_size, item_feature_dim]

        Returns:
            Tuple of (user_embeddings, item_embeddings), each [batch_size, embedding_dim]
        """
        user_embeddings = self.user_tower(user_features)
        item_embeddings = self.item_tower(item_features)
        return user_embeddings, item_embeddings

    def compute_loss(
        self,
        user_embeddings: torch.Tensor,
        item_embeddings: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute in-batch softmax contrastive loss.

        Uses all other products in the batch as negatives (in-batch negatives).

        Args:
            user_embeddings: [batch_size, embedding_dim]
            item_embeddings: [batch_size, embedding_dim]
            labels: Optional labels (default: diagonal = positive pairs)

        Returns:
            Scalar loss value
        """
        # Compute similarity matrix: [batch_size, batch_size]
        similarity = torch.matmul(user_embeddings, item_embeddings.T) / self.temperature

        # Labels: diagonal elements are positive pairs
        if labels is None:
            labels = torch.arange(similarity.size(0), device=similarity.device)

        loss = F.cross_entropy(similarity, labels)
        return loss

    def get_user_embedding(self, user_features: torch.Tensor) -> torch.Tensor:
        """Get customer embedding for online serving."""
        self.eval()
        with torch.no_grad():
            return self.user_tower(user_features)

    def get_item_embedding(self, item_features: torch.Tensor) -> torch.Tensor:
        """Get product embedding for offline index building."""
        self.eval()
        with torch.no_grad():
            return self.item_tower(item_features)


class TwoTowerDataset(torch.utils.data.Dataset):
    """Dataset for training the Two-Tower model with positive interactions."""

    def __init__(self, user_features, item_features, interactions):
        """
        Args:
            user_features: Dict mapping user_id -> feature tensor
            item_features: Dict mapping product_id -> feature tensor
            interactions: List of (user_id, product_id) positive pairs
        """
        self.user_features = user_features
        self.item_features = item_features
        self.interactions = interactions

    def __len__(self):
        return len(self.interactions)

    def __getitem__(self, idx):
        user_id, item_id = self.interactions[idx]
        return (
            self.user_features[user_id],
            self.item_features[item_id],
        )
