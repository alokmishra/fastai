"""
Example: Collaborative Filtering with PyTorch
Demonstrates how to build a recommendation system similar to fastai's collab_learner
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from collab import (
    CollabDataset,
    DotProductBias,
    NeuralCollabFilter,
    HybridCollabFilter,
    collab_learner,
    create_collab_dataloaders,
    train_collab,
    get_recommendations,
    get_similar_items
)


def create_sample_ratings(n_users=1000, n_items=500, n_ratings=50000):
    """Create sample ratings data for demonstration"""
    np.random.seed(42)

    # Generate random user-item-rating triplets
    users = np.random.randint(0, n_users, n_ratings)
    items = np.random.randint(0, n_items, n_ratings)

    # Generate ratings with some structure
    # Each user has a preference vector, each item has a feature vector
    user_prefs = np.random.randn(n_users, 5)
    item_features = np.random.randn(n_items, 5)

    # Rating = dot product + noise + bias
    ratings = []
    for u, i in zip(users, items):
        base_rating = np.dot(user_prefs[u], item_features[i])
        rating = np.clip(base_rating + np.random.randn() * 0.5 + 3, 1, 5)
        ratings.append(rating)

    ratings = np.array(ratings)

    return pd.DataFrame({
        'user': users,
        'item': items,
        'rating': ratings
    })


def main():
    # Configuration
    N_FACTORS = 50
    BATCH_SIZE = 256
    EPOCHS = 10
    LR = 5e-3
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"Using device: {DEVICE}")

    # =========================================================================
    # Create Sample Data
    # =========================================================================

    print("Creating sample ratings data...")

    df = create_sample_ratings(n_users=1000, n_items=500, n_ratings=50000)

    print(f"Dataset shape: {df.shape}")
    print(f"Number of users: {df['user'].nunique()}")
    print(f"Number of items: {df['item'].nunique()}")
    print(f"Rating range: {df['rating'].min():.2f} - {df['rating'].max():.2f}")
    print(f"\nSample data:\n{df.head()}")

    # =========================================================================
    # Create DataLoaders
    # =========================================================================

    print("\nCreating dataloaders...")

    train_loader, valid_loader, mappings = create_collab_dataloaders(
        df=df,
        user_col='user',
        item_col='item',
        rating_col='rating',
        valid_pct=0.2,
        batch_size=BATCH_SIZE
    )

    n_users = mappings['n_users']
    n_items = mappings['n_items']

    print(f"Mapped users: {n_users}, Mapped items: {n_items}")

    # =========================================================================
    # Create Model
    # =========================================================================

    print("\nCreating model...")

    y_range = (0.5, 5.5)  # Constrain predictions

    # Option 1: Simple dot product with bias (faster, fewer params)
    model = DotProductBias(
        n_users=n_users,
        n_items=n_items,
        n_factors=N_FACTORS,
        y_range=y_range
    )

    # Option 2: Neural collaborative filtering (more expressive)
    # model = NeuralCollabFilter(
    #     n_users=n_users,
    #     n_items=n_items,
    #     n_factors=N_FACTORS,
    #     layers=[100, 50],
    #     y_range=y_range
    # )

    # Option 3: Hybrid (combines both approaches)
    # model = HybridCollabFilter(
    #     n_users=n_users,
    #     n_items=n_items,
    #     n_factors=N_FACTORS,
    #     layers=[64, 32],
    #     y_range=y_range
    # )

    model = model.to(DEVICE)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # =========================================================================
    # Training
    # =========================================================================

    print("\nStarting training...")

    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)

    for epoch in range(EPOCHS):
        # Training
        model.train()
        total_loss = 0

        for users, items, ratings in train_loader:
            users = users.to(DEVICE)
            items = items.to(DEVICE)
            ratings = ratings.to(DEVICE)

            optimizer.zero_grad()
            predictions = model(users, items)
            loss = criterion(predictions, ratings)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        train_rmse = np.sqrt(total_loss / len(train_loader))

        # Validation
        model.eval()
        val_loss = 0

        with torch.no_grad():
            for users, items, ratings in valid_loader:
                users = users.to(DEVICE)
                items = items.to(DEVICE)
                ratings = ratings.to(DEVICE)

                predictions = model(users, items)
                val_loss += criterion(predictions, ratings).item()

        val_rmse = np.sqrt(val_loss / len(valid_loader))

        print(f"Epoch {epoch + 1}/{EPOCHS}: "
              f"train_rmse={train_rmse:.4f}, val_rmse={val_rmse:.4f}")

    # =========================================================================
    # Get Recommendations
    # =========================================================================

    print("\n" + "=" * 50)
    print("Generating Recommendations")
    print("=" * 50)

    # Get top-10 recommendations for user 0
    user_id = 0
    all_items = list(range(n_items))

    recommendations = get_recommendations(
        model=model,
        user_id=user_id,
        all_items=all_items,
        top_k=10,
        device=DEVICE
    )

    print(f"\nTop 10 recommendations for user {user_id}:")
    for item_id, score in recommendations:
        print(f"  Item {item_id}: predicted rating = {score:.2f}")

    # =========================================================================
    # Find Similar Items
    # =========================================================================

    print("\n" + "=" * 50)
    print("Finding Similar Items")
    print("=" * 50)

    # Find items similar to item 0
    item_id = 0

    similar = get_similar_items(
        model=model,
        item_id=item_id,
        all_items=all_items,
        top_k=10
    )

    print(f"\nItems similar to item {item_id}:")
    for sim_item_id, similarity in similar:
        print(f"  Item {sim_item_id}: similarity = {similarity:.4f}")

    # =========================================================================
    # Using Helper Functions
    # =========================================================================

    print("\n" + "=" * 50)
    print("Alternative: Using collab_learner + train_collab")
    print("=" * 50)

    # Quick setup with collab_learner
    model = collab_learner(
        n_users=n_users,
        n_items=n_items,
        n_factors=50,
        y_range=(0.5, 5.5),
        use_nn=False  # Set to True for neural version
    )

    train_collab(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        epochs=5,
        lr=LR,
        device=DEVICE
    )

    # =========================================================================
    # Analyze Embeddings
    # =========================================================================

    print("\n" + "=" * 50)
    print("Analyzing Embeddings")
    print("=" * 50)

    # Get user and item embeddings
    user_factors = model.user_factors.weight.detach().cpu().numpy()
    item_factors = model.item_factors.weight.detach().cpu().numpy()

    print(f"User embedding shape: {user_factors.shape}")
    print(f"Item embedding shape: {item_factors.shape}")

    # Find users with most extreme preferences
    user_norms = np.linalg.norm(user_factors, axis=1)
    top_users = np.argsort(user_norms)[-5:]
    print(f"\nUsers with strongest preferences: {top_users}")

    # Find most "polarizing" items (high variance in user preferences)
    # These are items that some users love and some hate
    item_biases = model.item_bias.weight.detach().cpu().numpy().flatten()
    extreme_items = np.argsort(np.abs(item_biases))[-5:]
    print(f"Items with extreme biases: {extreme_items}")
    for item in extreme_items:
        print(f"  Item {item}: bias = {item_biases[item]:.4f}")

    print("\nDone!")


if __name__ == '__main__':
    main()
