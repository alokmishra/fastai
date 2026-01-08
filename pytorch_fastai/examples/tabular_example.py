"""
Example: Tabular Data Classification with PyTorch
Demonstrates how to train a tabular model similar to fastai's tabular_learner
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from tabular import (
    TabularPreprocessor,
    TabularDataset,
    TabularModel,
    TabularResidualModel,
    create_tabular_dataloaders,
    tabular_learner,
    train_tabular
)


def create_sample_data(n_samples=1000):
    """Create sample tabular data for demonstration"""
    np.random.seed(42)

    data = {
        # Categorical features
        'category': np.random.choice(['A', 'B', 'C', 'D'], n_samples),
        'color': np.random.choice(['red', 'blue', 'green'], n_samples),
        'size': np.random.choice(['small', 'medium', 'large'], n_samples),

        # Continuous features
        'price': np.random.uniform(10, 1000, n_samples),
        'quantity': np.random.randint(1, 100, n_samples).astype(float),
        'rating': np.random.uniform(1, 5, n_samples),
        'age': np.random.randint(18, 80, n_samples).astype(float),

        # Target (binary classification)
        'purchased': np.random.randint(0, 2, n_samples)
    }

    # Add some missing values
    for col in ['price', 'rating']:
        mask = np.random.random(n_samples) < 0.1
        data[col] = np.where(mask, np.nan, data[col])

    return pd.DataFrame(data)


def main():
    # Configuration
    BATCH_SIZE = 64
    EPOCHS = 10
    LR = 1e-2
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"Using device: {DEVICE}")

    # =========================================================================
    # Create Sample Data
    # =========================================================================

    print("Creating sample data...")

    df = create_sample_data(5000)

    # Define columns
    cat_cols = ['category', 'color', 'size']
    cont_cols = ['price', 'quantity', 'rating', 'age']
    target_col = 'purchased'

    print(f"Dataset shape: {df.shape}")
    print(f"Categorical columns: {cat_cols}")
    print(f"Continuous columns: {cont_cols}")
    print(f"Target: {target_col}")
    print(f"\nSample data:\n{df.head()}")

    # =========================================================================
    # Preprocessing
    # =========================================================================

    print("\nPreprocessing data...")

    # Split data
    train_df = df.sample(frac=0.8, random_state=42)
    valid_df = df.drop(train_df.index)

    print(f"Train: {len(train_df)}, Valid: {len(valid_df)}")

    # Create preprocessor
    preprocessor = TabularPreprocessor(cat_cols, cont_cols, target_col)

    # Fit on training data and transform
    train_cat, train_cont, train_target = preprocessor.fit_transform(train_df)
    valid_cat, valid_cont, valid_target = preprocessor.transform(valid_df)

    print(f"\nEmbedding sizes: {preprocessor.get_embedding_sizes()}")
    print(f"Number of continuous features: {preprocessor.n_cont}")
    print(f"Number of classes: {preprocessor.n_classes}")

    # Create datasets
    train_dataset = TabularDataset(train_cat, train_cont, train_target)
    valid_dataset = TabularDataset(valid_cat, valid_cont, valid_target)

    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # =========================================================================
    # Create Model
    # =========================================================================

    print("\nCreating model...")

    # Option 1: Using tabular_learner helper
    model = tabular_learner(
        preprocessor=preprocessor,
        layers=[200, 100],
        ps=[0.1, 0.1]
    )

    # Option 2: Manual creation with more control
    # model = TabularModel(
    #     emb_sizes=preprocessor.get_embedding_sizes(),
    #     n_cont=preprocessor.n_cont,
    #     out_sz=2,
    #     layers=[200, 100, 50],
    #     emb_drop=0.1,
    #     ps=[0.1, 0.1, 0.1],
    #     use_bn=True
    # )

    # Option 3: Residual model
    # model = TabularResidualModel(
    #     emb_sizes=preprocessor.get_embedding_sizes(),
    #     n_cont=preprocessor.n_cont,
    #     out_sz=2,
    #     hidden_dim=200,
    #     n_blocks=2
    # )

    model = model.to(DEVICE)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # =========================================================================
    # Training
    # =========================================================================

    print("\nStarting training...")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)

    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=LR,
        epochs=EPOCHS,
        steps_per_epoch=len(train_loader)
    )

    best_acc = 0

    for epoch in range(EPOCHS):
        # Training
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for cat, cont, target in train_loader:
            cat, cont, target = cat.to(DEVICE), cont.to(DEVICE), target.to(DEVICE)

            optimizer.zero_grad()
            output = model(cat, cont)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            correct += (output.argmax(1) == target).sum().item()
            total += target.size(0)

        train_loss = total_loss / len(train_loader)
        train_acc = correct / total

        # Validation
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for cat, cont, target in valid_loader:
                cat, cont, target = cat.to(DEVICE), cont.to(DEVICE), target.to(DEVICE)
                output = model(cat, cont)
                loss = criterion(output, target)

                val_loss += loss.item()
                val_correct += (output.argmax(1) == target).sum().item()
                val_total += target.size(0)

        val_loss /= len(valid_loader)
        val_acc = val_correct / val_total

        print(f"Epoch {epoch + 1}/{EPOCHS}: "
              f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
              f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'best_tabular_model.pt')

    print(f"\nBest validation accuracy: {best_acc:.4f}")

    # =========================================================================
    # Inference Example
    # =========================================================================

    print("\n" + "=" * 50)
    print("Inference Example")
    print("=" * 50)

    # Create sample input
    sample_data = pd.DataFrame({
        'category': ['A'],
        'color': ['red'],
        'size': ['medium'],
        'price': [250.0],
        'quantity': [5.0],
        'rating': [4.2],
        'age': [35.0],
        'purchased': [0]  # Dummy, won't be used
    })

    # Transform
    cat_tensor, cont_tensor, _ = preprocessor.transform(sample_data)
    cat_tensor = cat_tensor.to(DEVICE)
    cont_tensor = cont_tensor.to(DEVICE)

    # Predict
    model.eval()
    with torch.no_grad():
        output = model(cat_tensor, cont_tensor)
        probs = torch.softmax(output, dim=1)
        pred = output.argmax(1).item()
        confidence = probs[0, pred].item()

    print(f"\nSample input: {sample_data.iloc[0].to_dict()}")
    print(f"Prediction: {'Will purchase' if pred == 1 else 'Will not purchase'}")
    print(f"Confidence: {confidence:.2%}")

    # =========================================================================
    # Using Helper Functions
    # =========================================================================

    print("\n" + "=" * 50)
    print("Alternative: Using create_tabular_dataloaders + train_tabular")
    print("=" * 50)

    # Quick setup
    train_dl, valid_dl, prep = create_tabular_dataloaders(
        df=df,
        cat_cols=cat_cols,
        cont_cols=cont_cols,
        target_col=target_col,
        valid_pct=0.2,
        batch_size=BATCH_SIZE
    )

    model = tabular_learner(prep, layers=[100, 50])

    train_tabular(
        model=model,
        train_loader=train_dl,
        valid_loader=valid_dl,
        epochs=5,
        lr=LR,
        device=DEVICE
    )

    print("\nDone!")


if __name__ == '__main__':
    main()
