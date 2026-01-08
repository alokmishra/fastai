"""
Example: Text Classification with PyTorch
Demonstrates how to train a text classifier similar to fastai's text_classifier_learner
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from text import (
    Vocabulary,
    TextClassificationDataset,
    TextClassifier,
    SimpleLSTMClassifier,
    text_collate_fn,
    train_text_classifier
)
from losses import FocalLoss
from metrics import Accuracy, F1Score


def main():
    # Configuration
    BATCH_SIZE = 32
    EMBED_DIM = 300
    HIDDEN_DIM = 256
    NUM_LAYERS = 2
    MAX_LEN = 200
    EPOCHS = 5
    LR = 1e-3
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"Using device: {DEVICE}")

    # =========================================================================
    # Sample Data (replace with your own dataset)
    # =========================================================================

    # Example: Simple sentiment dataset
    train_texts = [
        "This movie was absolutely fantastic! I loved every minute of it.",
        "Terrible film. Complete waste of time and money.",
        "Great acting and beautiful cinematography. Highly recommended!",
        "Boring and predictable. The plot was awful.",
        "One of the best movies I've seen this year. Amazing!",
        "Disappointing. Expected much more from this director.",
        "Brilliant performances from the entire cast.",
        "Worst movie ever. Don't waste your time.",
        "A masterpiece of modern cinema.",
        "Mediocre at best. Nothing special about it.",
    ] * 100  # Replicate for more training data

    train_labels = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0] * 100  # 1=positive, 0=negative

    # Split into train/valid
    n_valid = int(0.2 * len(train_texts))
    valid_texts = train_texts[:n_valid]
    valid_labels = train_labels[:n_valid]
    train_texts = train_texts[n_valid:]
    train_labels = train_labels[n_valid:]

    print(f"Train samples: {len(train_texts)}, Valid samples: {len(valid_texts)}")

    # =========================================================================
    # Build Vocabulary
    # =========================================================================

    print("Building vocabulary...")

    vocab = Vocabulary(max_vocab=10000, min_freq=1)
    vocab.build(train_texts)

    print(f"Vocabulary size: {len(vocab)}")

    # =========================================================================
    # Create Datasets and DataLoaders
    # =========================================================================

    train_dataset = TextClassificationDataset(
        train_texts, train_labels, vocab, max_len=MAX_LEN
    )
    valid_dataset = TextClassificationDataset(
        valid_texts, valid_labels, vocab, max_len=MAX_LEN
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=text_collate_fn
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=text_collate_fn
    )

    # =========================================================================
    # Create Model
    # =========================================================================

    print("Creating model...")

    # Option 1: Simple LSTM Classifier
    model = SimpleLSTMClassifier(
        vocab_size=len(vocab),
        num_classes=2,
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        bidirectional=True,
        dropout=0.3
    )

    # Option 2: AWD-LSTM style (more complex)
    # model = TextClassifier(
    #     vocab_size=len(vocab),
    #     num_classes=2,
    #     embed_dim=400,
    #     hidden_dim=1152,
    #     num_layers=3,
    #     dropout=0.4
    # )

    model = model.to(DEVICE)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # =========================================================================
    # Training Setup
    # =========================================================================

    criterion = nn.CrossEntropyLoss()
    # criterion = FocalLoss(alpha=1, gamma=2)  # For imbalanced data

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    # =========================================================================
    # Training Loop
    # =========================================================================

    print("\nStarting training...")

    for epoch in range(EPOCHS):
        # Training
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch_idx, (texts, labels, lengths) in enumerate(train_loader):
            texts, labels = texts.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(texts, lengths)
            loss = criterion(outputs, labels)
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()

            total_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        train_loss = total_loss / len(train_loader)
        train_acc = correct / total

        # Validation
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for texts, labels, lengths in valid_loader:
                texts, labels = texts.to(DEVICE), labels.to(DEVICE)
                outputs = model(texts, lengths)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                val_correct += (outputs.argmax(1) == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= len(valid_loader)
        val_acc = val_correct / val_total

        print(f"Epoch {epoch + 1}/{EPOCHS}: "
              f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
              f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")

    # =========================================================================
    # Inference Example
    # =========================================================================

    print("\n" + "=" * 50)
    print("Inference Examples")
    print("=" * 50)

    test_sentences = [
        "This is an amazing product! I love it!",
        "Terrible experience. Would not recommend.",
        "Pretty good, but could be better.",
        "Absolutely horrible. The worst I've ever seen.",
    ]

    model.eval()
    with torch.no_grad():
        for sentence in test_sentences:
            # Encode
            encoded = vocab.encode(sentence, max_len=MAX_LEN)
            text_tensor = torch.tensor([encoded]).to(DEVICE)
            length = torch.tensor([len(encoded)])

            # Predict
            output = model(text_tensor, length)
            probs = torch.softmax(output, dim=1)
            pred = output.argmax(1).item()
            confidence = probs[0, pred].item()

            sentiment = "Positive" if pred == 1 else "Negative"
            print(f"\nText: {sentence}")
            print(f"Prediction: {sentiment} (confidence: {confidence:.2%})")

    # =========================================================================
    # Using the helper function
    # =========================================================================

    print("\n" + "=" * 50)
    print("Alternative: Using train_text_classifier helper")
    print("=" * 50)

    # Reset model
    model = SimpleLSTMClassifier(
        vocab_size=len(vocab),
        num_classes=2,
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        bidirectional=True,
        dropout=0.3
    )

    train_text_classifier(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        epochs=3,
        lr=LR,
        device=DEVICE
    )

    print("\nDone!")


if __name__ == '__main__':
    main()
