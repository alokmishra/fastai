"""
Example: Image Classification with PyTorch
Demonstrates how to train an image classifier similar to fastai's cnn_learner + fine_tune
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
from torch.optim.lr_scheduler import OneCycleLR
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core import Learner, fine_tune, lr_find
from vision import cnn_learner, get_train_transforms, get_valid_transforms
from callbacks import EarlyStoppingCallback, ModelCheckpointCallback, ProgressCallback
from metrics import Accuracy, accuracy
from losses import LabelSmoothingCrossEntropy


def main():
    # Configuration
    DATA_PATH = "path/to/your/images"  # Update this path
    BATCH_SIZE = 64
    IMAGE_SIZE = 224
    EPOCHS = 5
    MAX_LR = 1e-3
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"Using device: {DEVICE}")

    # =========================================================================
    # Data Loading
    # =========================================================================

    # Transforms
    train_tfms = get_train_transforms(IMAGE_SIZE)
    valid_tfms = get_valid_transforms(IMAGE_SIZE)

    # For this example, we'll use CIFAR-10
    # Replace with your own ImageFolder dataset
    print("Loading CIFAR-10 dataset...")

    train_dataset = datasets.CIFAR10(
        root='./data',
        train=True,
        download=True,
        transform=train_tfms
    )

    test_dataset = datasets.CIFAR10(
        root='./data',
        train=False,
        download=True,
        transform=valid_tfms
    )

    # Split training into train/valid
    train_size = int(0.9 * len(train_dataset))
    valid_size = len(train_dataset) - train_size
    train_subset, valid_subset = random_split(train_dataset, [train_size, valid_size])

    # DataLoaders
    train_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    valid_loader = DataLoader(
        valid_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    print(f"Train: {len(train_subset)}, Valid: {len(valid_subset)}, Test: {len(test_dataset)}")

    # =========================================================================
    # Model Creation
    # =========================================================================

    print("Creating model...")

    # Option 1: Use our cnn_learner helper
    model = cnn_learner(num_classes=10, arch='resnet18', pretrained=True)

    # Option 2: Manual creation
    # model = models.resnet18(weights='IMAGENET1K_V1')
    # model.fc = nn.Linear(model.fc.in_features, 10)

    model = model.to(DEVICE)

    # =========================================================================
    # Training Setup
    # =========================================================================

    # Loss function with label smoothing
    criterion = LabelSmoothingCrossEntropy(smoothing=0.1)
    # criterion = nn.CrossEntropyLoss()  # Alternative

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=0.01)

    # Learning rate scheduler
    scheduler = OneCycleLR(
        optimizer,
        max_lr=MAX_LR,
        epochs=EPOCHS,
        steps_per_epoch=len(train_loader),
        pct_start=0.3,
        anneal_strategy='cos'
    )

    # =========================================================================
    # Training Loop
    # =========================================================================

    print("\nStarting training...")

    best_acc = 0
    history = {'train_loss': [], 'valid_loss': [], 'valid_acc': []}

    for epoch in range(EPOCHS):
        # Training phase
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()

            train_loss += loss.item()
            train_correct += (outputs.argmax(1) == labels).sum().item()
            train_total += labels.size(0)

            if batch_idx % 100 == 0:
                print(f"  Batch {batch_idx}/{len(train_loader)}, "
                      f"Loss: {loss.item():.4f}, "
                      f"LR: {scheduler.get_last_lr()[0]:.6f}")

        # Validation phase
        model.eval()
        valid_loss = 0
        valid_correct = 0
        valid_total = 0

        with torch.no_grad():
            for images, labels in valid_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                loss = criterion(outputs, labels)

                valid_loss += loss.item()
                valid_correct += (outputs.argmax(1) == labels).sum().item()
                valid_total += labels.size(0)

        # Calculate metrics
        train_loss /= len(train_loader)
        valid_loss /= len(valid_loader)
        train_acc = train_correct / train_total
        valid_acc = valid_correct / valid_total

        history['train_loss'].append(train_loss)
        history['valid_loss'].append(valid_loss)
        history['valid_acc'].append(valid_acc)

        print(f"\nEpoch {epoch + 1}/{EPOCHS}:")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"  Valid Loss: {valid_loss:.4f}, Valid Acc: {valid_acc:.4f}")

        # Save best model
        if valid_acc > best_acc:
            best_acc = valid_acc
            torch.save(model.state_dict(), 'best_model.pt')
            print(f"  Saved best model with accuracy: {best_acc:.4f}")

    # =========================================================================
    # Evaluation on Test Set
    # =========================================================================

    print("\nEvaluating on test set...")

    # Load best model
    model.load_state_dict(torch.load('best_model.pt'))
    model.eval()

    test_correct = 0
    test_total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            test_correct += (outputs.argmax(1) == labels).sum().item()
            test_total += labels.size(0)

    test_acc = test_correct / test_total
    print(f"Test Accuracy: {test_acc:.4f}")

    # =========================================================================
    # Using the Learner Class
    # =========================================================================

    print("\n" + "=" * 50)
    print("Alternative: Using the Learner class")
    print("=" * 50)

    # Reset model
    model = cnn_learner(num_classes=10, arch='resnet18', pretrained=True)
    optimizer = optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=0.01)

    # Create Learner
    learner = Learner(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        loss_fn=criterion,
        optimizer=optimizer,
        device=DEVICE
    )

    # Train with 1cycle policy
    learner.fit_one_cycle(epochs=3, max_lr=MAX_LR)

    print("\nDone!")


if __name__ == '__main__':
    main()
