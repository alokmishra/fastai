"""
Core module - Learner class, learning rate finder, freeze/unfreeze utilities
PyTorch equivalent of fastai's core functionality
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR
import matplotlib.pyplot as plt
from typing import List, Optional, Callable, Dict, Any
from tqdm import tqdm


class Learner:
    """
    PyTorch equivalent of fastai's Learner class.
    Wraps model, data, loss, and optimizer into a unified training interface.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader,
        valid_loader,
        loss_fn: nn.Module,
        optimizer: Optional[optim.Optimizer] = None,
        device: str = None,
        callbacks: List = None
    ):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.loss_fn = loss_fn
        self.optimizer = optimizer or optim.AdamW(model.parameters(), lr=1e-3)
        self.callbacks = callbacks or []
        self.scheduler = None

        # Training state
        self.epoch = 0
        self.train_loss = 0
        self.valid_loss = 0
        self.metrics = {}

    def fit(self, epochs: int, lr: float = 1e-3):
        """Basic training loop"""
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

        for epoch in range(epochs):
            self.epoch = epoch
            train_loss = self._train_epoch()
            valid_loss, metrics = self._validate()

            print(f"Epoch {epoch + 1}/{epochs}: "
                  f"train_loss={train_loss:.4f}, valid_loss={valid_loss:.4f}", end="")
            for name, value in metrics.items():
                print(f", {name}={value:.4f}", end="")
            print()

    def fit_one_cycle(self, epochs: int, max_lr: float = 1e-3, pct_start: float = 0.3):
        """
        Training with 1cycle learning rate policy.
        PyTorch equivalent of fastai's fit_one_cycle.
        """
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=max_lr,
            epochs=epochs,
            steps_per_epoch=len(self.train_loader),
            pct_start=pct_start,
            anneal_strategy='cos',
            div_factor=25.0,
            final_div_factor=1e4
        )

        for epoch in range(epochs):
            self.epoch = epoch
            train_loss = self._train_epoch(use_scheduler=True)
            valid_loss, metrics = self._validate()

            print(f"Epoch {epoch + 1}/{epochs}: "
                  f"train_loss={train_loss:.4f}, valid_loss={valid_loss:.4f}", end="")
            for name, value in metrics.items():
                print(f", {name}={value:.4f}", end="")
            print()

    def _train_epoch(self, use_scheduler: bool = False) -> float:
        """Run one training epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch + 1}")
        for batch in pbar:
            loss = self._train_batch(batch)
            total_loss += loss
            num_batches += 1

            if use_scheduler and self.scheduler:
                self.scheduler.step()

            pbar.set_postfix({'loss': f'{loss:.4f}'})

        return total_loss / num_batches

    def _train_batch(self, batch) -> float:
        """Train on a single batch"""
        x, y = self._to_device(batch)

        self.optimizer.zero_grad()
        pred = self.model(x)
        loss = self.loss_fn(pred, y)
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def _validate(self) -> tuple:
        """Run validation"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch in self.valid_loader:
                x, y = self._to_device(batch)
                pred = self.model(x)
                loss = self.loss_fn(pred, y)

                total_loss += loss.item()
                correct += (pred.argmax(dim=1) == y).sum().item()
                total += y.size(0)

        avg_loss = total_loss / len(self.valid_loader)
        accuracy = correct / total if total > 0 else 0

        return avg_loss, {'accuracy': accuracy}

    def _to_device(self, batch):
        """Move batch to device"""
        if isinstance(batch, (list, tuple)):
            return [b.to(self.device) if isinstance(b, torch.Tensor) else b for b in batch]
        return batch.to(self.device)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Make prediction on input"""
        self.model.eval()
        with torch.no_grad():
            x = x.to(self.device)
            return self.model(x)

    def save(self, path: str):
        """Save model state"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epoch': self.epoch,
        }, path)

    def load(self, path: str):
        """Load model state"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epoch = checkpoint.get('epoch', 0)


def lr_find(
    model: nn.Module,
    train_loader,
    loss_fn: nn.Module,
    device: str = None,
    start_lr: float = 1e-7,
    end_lr: float = 10,
    num_iter: int = 100,
    smooth_f: float = 0.05
) -> tuple:
    """
    Learning rate finder.
    PyTorch equivalent of fastai's lr_find.

    Returns:
        Tuple of (learning_rates, losses)
    """
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.train()

    # Save initial state
    initial_state = {k: v.clone() for k, v in model.state_dict().items()}

    optimizer = optim.SGD(model.parameters(), lr=start_lr)
    lr_mult = (end_lr / start_lr) ** (1 / num_iter)

    lrs = []
    losses = []
    best_loss = float('inf')
    avg_loss = 0

    iterator = iter(train_loader)
    for i in range(num_iter):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)

        # Get batch data
        if isinstance(batch, (list, tuple)):
            x, y = batch[0].to(device), batch[1].to(device)
        else:
            x, y = batch.to(device), None

        optimizer.zero_grad()
        pred = model(x)
        loss = loss_fn(pred, y) if y is not None else loss_fn(pred)

        # Smooth the loss
        avg_loss = smooth_f * loss.item() + (1 - smooth_f) * avg_loss if i > 0 else loss.item()
        smoothed_loss = avg_loss / (1 - smooth_f ** (i + 1))

        # Stop if loss explodes
        if smoothed_loss > best_loss * 10:
            break
        if smoothed_loss < best_loss:
            best_loss = smoothed_loss

        loss.backward()
        optimizer.step()

        lrs.append(optimizer.param_groups[0]['lr'])
        losses.append(smoothed_loss)

        # Update learning rate
        for param_group in optimizer.param_groups:
            param_group['lr'] *= lr_mult

    # Restore initial state
    model.load_state_dict(initial_state)

    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(lrs, losses)
    plt.xscale('log')
    plt.xlabel('Learning Rate')
    plt.ylabel('Loss')
    plt.title('Learning Rate Finder')

    # Find suggested lr (steepest descent)
    min_grad_idx = None
    if len(losses) > 10:
        gradients = [(losses[i + 1] - losses[i]) / (lrs[i + 1] - lrs[i])
                     for i in range(len(losses) - 1)]
        min_grad_idx = gradients.index(min(gradients))
        suggested_lr = lrs[min_grad_idx]
        plt.axvline(x=suggested_lr, color='r', linestyle='--',
                    label=f'Suggested LR: {suggested_lr:.2e}')
        plt.legend()

    plt.show()

    return lrs, losses


def freeze(model: nn.Module):
    """Freeze all model parameters"""
    for param in model.parameters():
        param.requires_grad = False


def unfreeze(model: nn.Module):
    """Unfreeze all model parameters"""
    for param in model.parameters():
        param.requires_grad = True


def freeze_to(model: nn.Module, n: int):
    """
    Freeze model up to layer n.
    Layers after n remain trainable.
    """
    children = list(model.children())
    for child in children[:n]:
        for param in child.parameters():
            param.requires_grad = False
    for child in children[n:]:
        for param in child.parameters():
            param.requires_grad = True


def get_layer_groups(model: nn.Module, split_at: Optional[int] = None) -> List[Dict]:
    """
    Split model into parameter groups for discriminative learning rates.

    Args:
        model: The neural network model
        split_at: Index to split layers (default: split into 3 groups)

    Returns:
        List of parameter group dicts for optimizer
    """
    children = list(model.children())
    n = len(children)

    if split_at is None:
        # Default: split into 3 groups
        split_at = [n // 3, 2 * n // 3]
    elif isinstance(split_at, int):
        split_at = [split_at]

    groups = []
    prev = 0
    for s in split_at + [n]:
        params = []
        for child in children[prev:s]:
            params.extend(child.parameters())
        if params:
            groups.append({'params': params})
        prev = s

    return groups


def discriminative_lr(model: nn.Module, base_lr: float, mult: float = 0.1) -> List[Dict]:
    """
    Create parameter groups with discriminative learning rates.
    Earlier layers get smaller learning rates.

    Args:
        model: The model
        base_lr: Learning rate for the last layer group
        mult: Multiplier for each earlier group

    Returns:
        Parameter groups with decreasing learning rates
    """
    groups = get_layer_groups(model)

    for i, group in enumerate(groups):
        # Earlier groups get smaller LRs
        group['lr'] = base_lr * (mult ** (len(groups) - 1 - i))

    return groups


class GradualUnfreezing:
    """
    Utility for gradual unfreezing during training.
    Unfreezes one layer group per epoch.
    """

    def __init__(self, model: nn.Module, n_groups: int = 3):
        self.model = model
        self.children = list(model.children())
        self.n_groups = n_groups
        self.group_size = len(self.children) // n_groups

    def unfreeze_epoch(self, epoch: int):
        """Unfreeze layers for given epoch"""
        # Initially all frozen except last group
        freeze(self.model)

        # Unfreeze from the end based on epoch
        n_unfrozen = min(epoch + 1, self.n_groups)
        start_idx = len(self.children) - (n_unfrozen * self.group_size)

        for child in self.children[start_idx:]:
            for param in child.parameters():
                param.requires_grad = True


def fine_tune(
    learner: Learner,
    epochs: int,
    base_lr: float = 1e-3,
    freeze_epochs: int = 1,
    lr_mult: float = 0.1
):
    """
    Fine-tuning procedure similar to fastai's fine_tune.

    1. Freeze all but last layer, train for freeze_epochs
    2. Unfreeze all, train with discriminative LRs
    """
    # Phase 1: Train only the head
    print("Phase 1: Training head only")
    children = list(learner.model.children())
    freeze_to(learner.model, len(children) - 1)

    # Reset optimizer for unfrozen params only
    trainable_params = [p for p in learner.model.parameters() if p.requires_grad]
    learner.optimizer = optim.AdamW(trainable_params, lr=base_lr)
    learner.fit_one_cycle(freeze_epochs, base_lr)

    # Phase 2: Unfreeze all and train with discriminative LRs
    print("\nPhase 2: Fine-tuning all layers")
    unfreeze(learner.model)

    param_groups = discriminative_lr(learner.model, base_lr, lr_mult)
    learner.optimizer = optim.AdamW(param_groups)
    learner.fit_one_cycle(epochs, base_lr)
