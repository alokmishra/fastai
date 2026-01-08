"""
Collaborative Filtering module - Recommendation systems
PyTorch equivalent of fastai's collab functionality
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Tuple, Optional


# ============================================================================
# Datasets
# ============================================================================

class CollabDataset(Dataset):
    """Dataset for collaborative filtering"""

    def __init__(
        self,
        users: np.ndarray,
        items: np.ndarray,
        ratings: np.ndarray
    ):
        self.users = torch.tensor(users, dtype=torch.long)
        self.items = torch.tensor(items, dtype=torch.long)
        self.ratings = torch.tensor(ratings, dtype=torch.float32)

    def __len__(self):
        return len(self.ratings)

    def __getitem__(self, idx):
        return self.users[idx], self.items[idx], self.ratings[idx]


def create_collab_dataloaders(
    df,
    user_col: str = 'user',
    item_col: str = 'item',
    rating_col: str = 'rating',
    valid_pct: float = 0.2,
    batch_size: int = 64
) -> Tuple[DataLoader, DataLoader, dict]:
    """
    Create dataloaders for collaborative filtering.

    Returns:
        Tuple of (train_loader, valid_loader, mappings)
    """
    # Create mappings
    unique_users = df[user_col].unique()
    unique_items = df[item_col].unique()

    user2idx = {u: i for i, u in enumerate(unique_users)}
    item2idx = {i: idx for idx, i in enumerate(unique_items)}
    idx2user = {i: u for u, i in user2idx.items()}
    idx2item = {i: item for item, i in item2idx.items()}

    # Encode
    users = np.array([user2idx[u] for u in df[user_col]])
    items = np.array([item2idx[i] for i in df[item_col]])
    ratings = df[rating_col].values.astype(np.float32)

    # Split
    n = len(ratings)
    indices = np.random.permutation(n)
    n_valid = int(n * valid_pct)

    train_idx = indices[n_valid:]
    valid_idx = indices[:n_valid]

    train_dataset = CollabDataset(users[train_idx], items[train_idx], ratings[train_idx])
    valid_dataset = CollabDataset(users[valid_idx], items[valid_idx], ratings[valid_idx])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)

    mappings = {
        'user2idx': user2idx,
        'item2idx': item2idx,
        'idx2user': idx2user,
        'idx2item': idx2item,
        'n_users': len(unique_users),
        'n_items': len(unique_items)
    }

    return train_loader, valid_loader, mappings


# ============================================================================
# Models
# ============================================================================

class DotProductBias(nn.Module):
    """
    Dot product collaborative filtering with bias terms.
    PyTorch equivalent of fastai's collab_learner with use_nn=False.
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        n_factors: int = 50,
        y_range: Tuple[float, float] = None
    ):
        super().__init__()

        self.y_range = y_range

        # User embeddings and bias
        self.user_factors = nn.Embedding(n_users, n_factors)
        self.user_bias = nn.Embedding(n_users, 1)

        # Item embeddings and bias
        self.item_factors = nn.Embedding(n_items, n_factors)
        self.item_bias = nn.Embedding(n_items, 1)

        # Initialize
        nn.init.normal_(self.user_factors.weight, 0, 0.01)
        nn.init.normal_(self.item_factors.weight, 0, 0.01)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        # Dot product
        user_emb = self.user_factors(users)
        item_emb = self.item_factors(items)
        dot = (user_emb * item_emb).sum(dim=1)

        # Add biases
        pred = dot + self.user_bias(users).squeeze() + self.item_bias(items).squeeze()

        # Constrain to range using sigmoid
        if self.y_range:
            pred = torch.sigmoid(pred) * (self.y_range[1] - self.y_range[0]) + self.y_range[0]

        return pred


class NeuralCollabFilter(nn.Module):
    """
    Neural Collaborative Filtering with MLP.
    PyTorch equivalent of fastai's collab_learner with use_nn=True.
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        n_factors: int = 50,
        layers: List[int] = [100, 50],
        dropout: float = 0.2,
        y_range: Tuple[float, float] = None
    ):
        super().__init__()

        self.y_range = y_range

        # Embeddings
        self.user_emb = nn.Embedding(n_users, n_factors)
        self.item_emb = nn.Embedding(n_items, n_factors)

        # MLP
        sizes = [n_factors * 2] + layers + [1]
        self.layers = nn.ModuleList()

        for i in range(len(sizes) - 1):
            self.layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2:
                self.layers.append(nn.ReLU())
                self.layers.append(nn.Dropout(dropout))

        # Initialize embeddings
        nn.init.normal_(self.user_emb.weight, 0, 0.01)
        nn.init.normal_(self.item_emb.weight, 0, 0.01)

    def forward(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        user_emb = self.user_emb(users)
        item_emb = self.item_emb(items)

        x = torch.cat([user_emb, item_emb], dim=1)

        for layer in self.layers:
            x = layer(x)

        pred = x.squeeze()

        if self.y_range:
            pred = torch.sigmoid(pred) * (self.y_range[1] - self.y_range[0]) + self.y_range[0]

        return pred


class HybridCollabFilter(nn.Module):
    """
    Hybrid model combining dot product and neural approaches.
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        n_factors: int = 50,
        layers: List[int] = [64, 32],
        y_range: Tuple[float, float] = None
    ):
        super().__init__()

        self.y_range = y_range

        # GMF embeddings
        self.user_gmf = nn.Embedding(n_users, n_factors)
        self.item_gmf = nn.Embedding(n_items, n_factors)

        # MLP embeddings
        self.user_mlp = nn.Embedding(n_users, n_factors)
        self.item_mlp = nn.Embedding(n_items, n_factors)

        # MLP layers
        sizes = [n_factors * 2] + layers
        self.mlp = nn.Sequential()
        for i in range(len(sizes) - 1):
            self.mlp.add_module(f'linear_{i}', nn.Linear(sizes[i], sizes[i + 1]))
            self.mlp.add_module(f'relu_{i}', nn.ReLU())

        # Final prediction
        self.output = nn.Linear(n_factors + layers[-1], 1)

    def forward(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        # GMF path
        user_gmf = self.user_gmf(users)
        item_gmf = self.item_gmf(items)
        gmf_out = user_gmf * item_gmf

        # MLP path
        user_mlp = self.user_mlp(users)
        item_mlp = self.item_mlp(items)
        mlp_input = torch.cat([user_mlp, item_mlp], dim=1)
        mlp_out = self.mlp(mlp_input)

        # Combine
        combined = torch.cat([gmf_out, mlp_out], dim=1)
        pred = self.output(combined).squeeze()

        if self.y_range:
            pred = torch.sigmoid(pred) * (self.y_range[1] - self.y_range[0]) + self.y_range[0]

        return pred


# ============================================================================
# Training and Inference
# ============================================================================

def collab_learner(
    n_users: int,
    n_items: int,
    n_factors: int = 50,
    y_range: Tuple[float, float] = None,
    use_nn: bool = False,
    layers: List[int] = [100, 50]
) -> nn.Module:
    """
    Create a collaborative filtering model.
    PyTorch equivalent of fastai's collab_learner.
    """
    if use_nn:
        return NeuralCollabFilter(n_users, n_items, n_factors, layers, y_range=y_range)
    else:
        return DotProductBias(n_users, n_items, n_factors, y_range=y_range)


def train_collab(
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    epochs: int = 5,
    lr: float = 5e-3,
    weight_decay: float = 1e-5,
    device: str = None
):
    """Train a collaborative filtering model"""
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    for epoch in range(epochs):
        # Training
        model.train()
        total_loss = 0

        for users, items, ratings in train_loader:
            users, items, ratings = users.to(device), items.to(device), ratings.to(device)

            optimizer.zero_grad()
            pred = model(users, items)
            loss = criterion(pred, ratings)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # Validation
        model.eval()
        val_loss = 0

        with torch.no_grad():
            for users, items, ratings in valid_loader:
                users, items, ratings = users.to(device), items.to(device), ratings.to(device)
                pred = model(users, items)
                val_loss += criterion(pred, ratings).item()

        train_rmse = np.sqrt(total_loss / len(train_loader))
        val_rmse = np.sqrt(val_loss / len(valid_loader))

        print(f"Epoch {epoch + 1}/{epochs}: "
              f"train_rmse={train_rmse:.4f}, valid_rmse={val_rmse:.4f}")


def get_recommendations(
    model: nn.Module,
    user_id: int,
    all_items: List[int],
    top_k: int = 10,
    device: str = None
) -> List[Tuple[int, float]]:
    """
    Get top-k item recommendations for a user.

    Returns:
        List of (item_id, predicted_score) tuples
    """
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    model = model.to(device)

    with torch.no_grad():
        users = torch.full((len(all_items),), user_id, dtype=torch.long).to(device)
        items = torch.tensor(all_items, dtype=torch.long).to(device)

        scores = model(users, items)
        top_indices = scores.argsort(descending=True)[:top_k]

        recommendations = [
            (all_items[i], scores[i].item())
            for i in top_indices.cpu().numpy()
        ]

    return recommendations


def get_similar_items(
    model: nn.Module,
    item_id: int,
    all_items: List[int],
    top_k: int = 10
) -> List[Tuple[int, float]]:
    """
    Get similar items based on embedding similarity.

    Returns:
        List of (item_id, similarity_score) tuples
    """
    model.eval()

    # Get item embeddings
    if hasattr(model, 'item_factors'):
        item_emb = model.item_factors.weight
    elif hasattr(model, 'item_emb'):
        item_emb = model.item_emb.weight
    else:
        raise ValueError("Model doesn't have item embeddings")

    with torch.no_grad():
        target_emb = item_emb[item_id]

        # Compute cosine similarity
        similarities = F.cosine_similarity(
            target_emb.unsqueeze(0),
            item_emb,
            dim=1
        )

        # Exclude the item itself
        similarities[item_id] = -float('inf')

        top_indices = similarities.argsort(descending=True)[:top_k]

        similar = [
            (idx.item(), similarities[idx].item())
            for idx in top_indices
        ]

    return similar
