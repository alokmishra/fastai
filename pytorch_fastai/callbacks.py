"""
Callbacks module - Training callbacks and handlers
PyTorch equivalent of fastai's callback system
"""

import torch
import torch.nn as nn
from typing import List, Optional, Dict, Any, Callable
import numpy as np
from pathlib import Path
import json
import time


# ============================================================================
# Base Callback System
# ============================================================================

class Callback:
    """
    Base callback class.
    Override methods to hook into training events.
    """

    order = 0  # Execution order (lower runs first)

    def set_trainer(self, trainer):
        """Called when callback is attached to trainer"""
        self.trainer = trainer

    # Training lifecycle
    def on_fit_start(self): pass
    def on_fit_end(self): pass
    def on_epoch_start(self): pass
    def on_epoch_end(self): pass

    # Batch lifecycle
    def on_batch_start(self): pass
    def on_batch_end(self): pass
    def on_loss_calculated(self): pass
    def on_backward_start(self): pass
    def on_backward_end(self): pass
    def on_step_start(self): pass
    def on_step_end(self): pass

    # Validation
    def on_valid_start(self): pass
    def on_valid_end(self): pass


class CallbackHandler:
    """Manages and executes callbacks"""

    def __init__(self, callbacks: List[Callback] = None):
        self.callbacks = sorted(callbacks or [], key=lambda x: x.order)

    def add(self, callback: Callback):
        """Add a callback"""
        self.callbacks.append(callback)
        self.callbacks.sort(key=lambda x: x.order)

    def remove(self, callback_class):
        """Remove callbacks of a specific type"""
        self.callbacks = [c for c in self.callbacks if not isinstance(c, callback_class)]

    def set_trainer(self, trainer):
        """Attach trainer to all callbacks"""
        for cb in self.callbacks:
            cb.set_trainer(trainer)

    def __call__(self, event_name: str):
        """Fire an event to all callbacks"""
        for cb in self.callbacks:
            method = getattr(cb, event_name, None)
            if method:
                result = method()
                if result is False:  # Callback can cancel by returning False
                    return False
        return True


class CancelFitException(Exception):
    """Raised to cancel training"""
    pass


class CancelEpochException(Exception):
    """Raised to cancel current epoch"""
    pass


class CancelBatchException(Exception):
    """Raised to cancel current batch"""
    pass


# ============================================================================
# Common Callbacks
# ============================================================================

class ProgressCallback(Callback):
    """Display training progress"""

    order = -1  # Run first

    def on_fit_start(self):
        self.start_time = time.time()
        print(f"Training for {self.trainer.epochs} epochs")

    def on_epoch_end(self):
        elapsed = time.time() - self.start_time
        print(f"Epoch {self.trainer.epoch + 1}/{self.trainer.epochs} "
              f"- {elapsed:.1f}s - "
              f"train_loss: {self.trainer.train_loss:.4f} - "
              f"valid_loss: {self.trainer.valid_loss:.4f}")


class EarlyStoppingCallback(Callback):
    """
    Stop training when validation loss stops improving.
    PyTorch equivalent of fastai's EarlyStoppingCallback.
    """

    def __init__(
        self,
        monitor: str = 'valid_loss',
        patience: int = 3,
        min_delta: float = 0.001,
        mode: str = 'min'
    ):
        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_value = float('inf') if mode == 'min' else float('-inf')
        self.best_weights = None

    def on_fit_start(self):
        self.counter = 0
        self.best_value = float('inf') if self.mode == 'min' else float('-inf')

    def on_epoch_end(self):
        current = getattr(self.trainer, self.monitor, self.trainer.valid_loss)

        improved = (
            (self.mode == 'min' and current < self.best_value - self.min_delta) or
            (self.mode == 'max' and current > self.best_value + self.min_delta)
        )

        if improved:
            self.best_value = current
            self.counter = 0
            self.best_weights = {
                k: v.clone() for k, v in self.trainer.model.state_dict().items()
            }
        else:
            self.counter += 1
            if self.counter >= self.patience:
                print(f"Early stopping at epoch {self.trainer.epoch + 1}")
                if self.best_weights:
                    self.trainer.model.load_state_dict(self.best_weights)
                raise CancelFitException()


class ModelCheckpointCallback(Callback):
    """
    Save model when validation improves.
    PyTorch equivalent of fastai's SaveModelCallback.
    """

    def __init__(
        self,
        filepath: str = 'model_best.pt',
        monitor: str = 'valid_loss',
        mode: str = 'min',
        save_best_only: bool = True
    ):
        self.filepath = Path(filepath)
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.best_value = float('inf') if mode == 'min' else float('-inf')

    def on_epoch_end(self):
        current = getattr(self.trainer, self.monitor, self.trainer.valid_loss)

        improved = (
            (self.mode == 'min' and current < self.best_value) or
            (self.mode == 'max' and current > self.best_value)
        )

        if improved or not self.save_best_only:
            if improved:
                self.best_value = current
                print(f"Saving model to {self.filepath} ({self.monitor}: {current:.4f})")

            torch.save({
                'epoch': self.trainer.epoch,
                'model_state_dict': self.trainer.model.state_dict(),
                'optimizer_state_dict': self.trainer.optimizer.state_dict(),
                self.monitor: current
            }, self.filepath)


class GradientClipCallback(Callback):
    """
    Clip gradients during training.
    PyTorch equivalent of fastai's GradientClip.
    """

    order = 10  # Run after backward

    def __init__(self, max_norm: float = 1.0, norm_type: float = 2.0):
        self.max_norm = max_norm
        self.norm_type = norm_type

    def on_backward_end(self):
        torch.nn.utils.clip_grad_norm_(
            self.trainer.model.parameters(),
            self.max_norm,
            self.norm_type
        )


class LRRecorderCallback(Callback):
    """Record learning rates during training"""

    def __init__(self):
        self.lrs = []
        self.losses = []
        self.iterations = []

    def on_fit_start(self):
        self.lrs = []
        self.losses = []
        self.iterations = []
        self.iteration = 0

    def on_batch_end(self):
        lr = self.trainer.optimizer.param_groups[0]['lr']
        self.lrs.append(lr)
        self.losses.append(self.trainer.batch_loss)
        self.iterations.append(self.iteration)
        self.iteration += 1

    def plot(self):
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        ax1.plot(self.iterations, self.lrs)
        ax1.set_xlabel('Iteration')
        ax1.set_ylabel('Learning Rate')
        ax1.set_title('Learning Rate Schedule')

        ax2.plot(self.iterations, self.losses)
        ax2.set_xlabel('Iteration')
        ax2.set_ylabel('Loss')
        ax2.set_title('Training Loss')

        plt.tight_layout()
        plt.show()


class MixedPrecisionCallback(Callback):
    """
    Enable automatic mixed precision training.
    PyTorch equivalent of fastai's MixedPrecision.
    """

    order = -5  # Run early

    def __init__(self):
        self.scaler = torch.cuda.amp.GradScaler()

    def on_fit_start(self):
        self.trainer.use_amp = True
        self.trainer.scaler = self.scaler


class ReduceLROnPlateauCallback(Callback):
    """Reduce learning rate when metric plateaus"""

    def __init__(
        self,
        monitor: str = 'valid_loss',
        factor: float = 0.1,
        patience: int = 2,
        min_lr: float = 1e-7
    ):
        self.monitor = monitor
        self.factor = factor
        self.patience = patience
        self.min_lr = min_lr
        self.counter = 0
        self.best_value = float('inf')

    def on_epoch_end(self):
        current = getattr(self.trainer, self.monitor, self.trainer.valid_loss)

        if current < self.best_value:
            self.best_value = current
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.counter = 0
                for param_group in self.trainer.optimizer.param_groups:
                    old_lr = param_group['lr']
                    new_lr = max(old_lr * self.factor, self.min_lr)
                    param_group['lr'] = new_lr
                    print(f"Reducing LR from {old_lr:.2e} to {new_lr:.2e}")


class WandbCallback(Callback):
    """
    Log metrics to Weights & Biases.
    Requires: pip install wandb
    """

    def __init__(self, project: str, name: str = None, config: dict = None):
        self.project = project
        self.name = name
        self.config = config

    def on_fit_start(self):
        try:
            import wandb
            wandb.init(project=self.project, name=self.name, config=self.config)
            wandb.watch(self.trainer.model)
            self.wandb = wandb
        except ImportError:
            print("wandb not installed. Skipping logging.")
            self.wandb = None

    def on_epoch_end(self):
        if self.wandb:
            self.wandb.log({
                'epoch': self.trainer.epoch,
                'train_loss': self.trainer.train_loss,
                'valid_loss': self.trainer.valid_loss,
                'lr': self.trainer.optimizer.param_groups[0]['lr']
            })

    def on_fit_end(self):
        if self.wandb:
            self.wandb.finish()


class CSVLoggerCallback(Callback):
    """Log metrics to CSV file"""

    def __init__(self, filepath: str = 'training_log.csv'):
        self.filepath = Path(filepath)
        self.logs = []

    def on_fit_start(self):
        self.logs = []

    def on_epoch_end(self):
        log = {
            'epoch': self.trainer.epoch + 1,
            'train_loss': self.trainer.train_loss,
            'valid_loss': self.trainer.valid_loss,
            'lr': self.trainer.optimizer.param_groups[0]['lr']
        }
        self.logs.append(log)

        # Write to file
        import csv
        with open(self.filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=log.keys())
            writer.writeheader()
            writer.writerows(self.logs)


class FreezingCallback(Callback):
    """Gradual unfreezing during training"""

    def __init__(self, freeze_epochs: int = 1):
        self.freeze_epochs = freeze_epochs

    def on_fit_start(self):
        # Freeze all but last layer
        children = list(self.trainer.model.children())
        for child in children[:-1]:
            for param in child.parameters():
                param.requires_grad = False

    def on_epoch_end(self):
        if self.trainer.epoch + 1 == self.freeze_epochs:
            print("Unfreezing all layers")
            for param in self.trainer.model.parameters():
                param.requires_grad = True


# ============================================================================
# Training with Callbacks
# ============================================================================

class Trainer:
    """
    Training loop with callback support.
    Simplified PyTorch equivalent of fastai's Learner.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader,
        valid_loader,
        loss_fn: nn.Module,
        optimizer: torch.optim.Optimizer,
        callbacks: List[Callback] = None,
        device: str = None
    ):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.loss_fn = loss_fn
        self.optimizer = optimizer

        self.callbacks = CallbackHandler(callbacks or [])
        self.callbacks.set_trainer(self)

        # State
        self.epoch = 0
        self.epochs = 0
        self.batch = None
        self.batch_loss = 0
        self.train_loss = 0
        self.valid_loss = 0

        # AMP
        self.use_amp = False
        self.scaler = None

    def fit(self, epochs: int, lr: float = None):
        """Train the model"""
        if lr:
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr

        self.epochs = epochs

        try:
            self.callbacks('on_fit_start')

            for epoch in range(epochs):
                self.epoch = epoch

                try:
                    self.callbacks('on_epoch_start')
                    self._train_epoch()
                    self._validate()
                    self.callbacks('on_epoch_end')

                except CancelEpochException:
                    continue

            self.callbacks('on_fit_end')

        except CancelFitException:
            pass

    def _train_epoch(self):
        """Run one training epoch"""
        self.model.train()
        total_loss = 0
        n_batches = 0

        for batch in self.train_loader:
            self.batch = batch

            try:
                self.callbacks('on_batch_start')

                x, y = self._to_device(batch)

                self.optimizer.zero_grad()
                self.callbacks('on_step_start')

                # Forward pass (with optional AMP)
                if self.use_amp:
                    with torch.cuda.amp.autocast():
                        pred = self.model(x)
                        loss = self.loss_fn(pred, y)
                else:
                    pred = self.model(x)
                    loss = self.loss_fn(pred, y)

                self.batch_loss = loss.item()
                self.callbacks('on_loss_calculated')

                # Backward pass
                self.callbacks('on_backward_start')

                if self.use_amp:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

                self.callbacks('on_backward_end')

                # Optimizer step
                if self.use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

                self.callbacks('on_step_end')
                self.callbacks('on_batch_end')

                total_loss += self.batch_loss
                n_batches += 1

            except CancelBatchException:
                continue

        self.train_loss = total_loss / max(n_batches, 1)

    def _validate(self):
        """Run validation"""
        self.callbacks('on_valid_start')

        self.model.eval()
        total_loss = 0
        n_batches = 0

        with torch.no_grad():
            for batch in self.valid_loader:
                x, y = self._to_device(batch)
                pred = self.model(x)
                loss = self.loss_fn(pred, y)
                total_loss += loss.item()
                n_batches += 1

        self.valid_loss = total_loss / max(n_batches, 1)

        self.callbacks('on_valid_end')

    def _to_device(self, batch):
        """Move batch to device"""
        if isinstance(batch, (list, tuple)):
            x = batch[0].to(self.device)
            y = batch[1].to(self.device)
            return x, y
        return batch.to(self.device), None
