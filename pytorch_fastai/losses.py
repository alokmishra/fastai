"""
Losses module - Custom loss functions
PyTorch equivalent of fastai's loss functions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ============================================================================
# Classification Losses
# ============================================================================

class LabelSmoothingCrossEntropy(nn.Module):
    """
    Cross entropy loss with label smoothing.
    PyTorch equivalent of fastai's LabelSmoothingCrossEntropy.
    """

    def __init__(self, smoothing: float = 0.1, weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.smoothing = smoothing
        self.weight = weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        n_classes = pred.size(-1)
        log_probs = F.log_softmax(pred, dim=-1)

        # Create smoothed targets
        with torch.no_grad():
            targets = torch.zeros_like(log_probs)
            targets.fill_(self.smoothing / (n_classes - 1))
            targets.scatter_(-1, target.unsqueeze(-1), 1.0 - self.smoothing)

        # Apply class weights if provided
        if self.weight is not None:
            targets = targets * self.weight.unsqueeze(0)

        loss = (-targets * log_probs).sum(dim=-1)
        return loss.mean()


class FocalLoss(nn.Module):
    """
    Focal loss for imbalanced classification.
    PyTorch equivalent of fastai's FocalLoss.

    Paper: "Focal Loss for Dense Object Detection"
    """

    def __init__(
        self,
        alpha: float = 1.0,
        gamma: float = 2.0,
        weight: Optional[torch.Tensor] = None,
        reduction: str = 'mean'
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.weight = weight
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(pred, target, weight=self.weight, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class FocalLossMultiLabel(nn.Module):
    """Focal loss for multi-label classification"""

    def __init__(self, alpha: float = 1.0, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce_loss = F.binary_cross_entropy_with_logits(pred, target.float(), reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()


# ============================================================================
# Segmentation Losses
# ============================================================================

class DiceLoss(nn.Module):
    """
    Dice loss for segmentation.
    PyTorch equivalent of fastai's DiceLoss.
    """

    def __init__(self, smooth: float = 1.0, eps: float = 1e-7):
        super().__init__()
        self.smooth = smooth
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Apply softmax if multi-class
        if pred.dim() > 3:
            pred = F.softmax(pred, dim=1)

            # One-hot encode target
            n_classes = pred.size(1)
            target_onehot = torch.zeros_like(pred)
            target_onehot.scatter_(1, target.unsqueeze(1), 1)
            target = target_onehot
        else:
            pred = torch.sigmoid(pred)

        # Flatten
        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)

        intersection = (pred_flat * target_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth + self.eps)
        return 1 - dice.mean()


class IoULoss(nn.Module):
    """Intersection over Union loss for segmentation"""

    def __init__(self, smooth: float = 1.0, eps: float = 1e-7):
        super().__init__()
        self.smooth = smooth
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.sigmoid(pred)

        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)

        intersection = (pred_flat * target_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1) - intersection

        iou = (intersection + self.smooth) / (union + self.smooth + self.eps)
        return 1 - iou.mean()


class TverskyLoss(nn.Module):
    """
    Tversky loss - generalization of Dice loss.
    Useful for imbalanced segmentation.
    """

    def __init__(self, alpha: float = 0.5, beta: float = 0.5, smooth: float = 1.0):
        super().__init__()
        self.alpha = alpha  # Weight for false positives
        self.beta = beta    # Weight for false negatives
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.sigmoid(pred)

        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)

        true_pos = (pred_flat * target_flat).sum(dim=1)
        false_pos = (pred_flat * (1 - target_flat)).sum(dim=1)
        false_neg = ((1 - pred_flat) * target_flat).sum(dim=1)

        tversky = (true_pos + self.smooth) / (
            true_pos + self.alpha * false_pos + self.beta * false_neg + self.smooth
        )
        return 1 - tversky.mean()


class FocalTverskyLoss(nn.Module):
    """Focal Tversky loss for highly imbalanced segmentation"""

    def __init__(self, alpha: float = 0.7, beta: float = 0.3, gamma: float = 0.75):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.sigmoid(pred)

        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)

        true_pos = (pred_flat * target_flat).sum(dim=1)
        false_pos = (pred_flat * (1 - target_flat)).sum(dim=1)
        false_neg = ((1 - pred_flat) * target_flat).sum(dim=1)

        tversky = true_pos / (true_pos + self.alpha * false_pos + self.beta * false_neg + 1e-7)
        focal_tversky = (1 - tversky) ** self.gamma

        return focal_tversky.mean()


class DiceBCELoss(nn.Module):
    """Combined Dice and BCE loss"""

    def __init__(self, dice_weight: float = 0.5, bce_weight: float = 0.5):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.dice = DiceLoss()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        dice_loss = self.dice(pred, target)
        bce_loss = self.bce(pred, target.float())
        return self.dice_weight * dice_loss + self.bce_weight * bce_loss


# ============================================================================
# Regression Losses
# ============================================================================

class HuberLoss(nn.Module):
    """
    Huber loss (smooth L1).
    Less sensitive to outliers than MSE.
    """

    def __init__(self, delta: float = 1.0):
        super().__init__()
        self.delta = delta

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.huber_loss(pred, target, delta=self.delta)


class LogCoshLoss(nn.Module):
    """Log-cosh loss - smooth approximation of L1"""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        return torch.mean(torch.log(torch.cosh(diff)))


class QuantileLoss(nn.Module):
    """Quantile loss for quantile regression"""

    def __init__(self, quantile: float = 0.5):
        super().__init__()
        self.quantile = quantile

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = target - pred
        loss = torch.max(self.quantile * diff, (self.quantile - 1) * diff)
        return loss.mean()


# ============================================================================
# Contrastive Losses
# ============================================================================

class ContrastiveLoss(nn.Module):
    """Contrastive loss for siamese networks"""

    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(
        self,
        embedding1: torch.Tensor,
        embedding2: torch.Tensor,
        label: torch.Tensor
    ) -> torch.Tensor:
        distance = F.pairwise_distance(embedding1, embedding2)
        loss = label * distance.pow(2) + \
               (1 - label) * F.relu(self.margin - distance).pow(2)
        return loss.mean()


class TripletLoss(nn.Module):
    """Triplet loss for metric learning"""

    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor
    ) -> torch.Tensor:
        pos_dist = F.pairwise_distance(anchor, positive)
        neg_dist = F.pairwise_distance(anchor, negative)
        loss = F.relu(pos_dist - neg_dist + self.margin)
        return loss.mean()


class NTXentLoss(nn.Module):
    """NT-Xent loss (SimCLR style contrastive loss)"""

    def __init__(self, temperature: float = 0.5):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        batch_size = z_i.size(0)

        # Normalize
        z_i = F.normalize(z_i, dim=1)
        z_j = F.normalize(z_j, dim=1)

        # Concatenate
        z = torch.cat([z_i, z_j], dim=0)

        # Similarity matrix
        sim = torch.mm(z, z.t()) / self.temperature

        # Mask out self-similarity
        mask = torch.eye(2 * batch_size, device=z.device).bool()
        sim.masked_fill_(mask, float('-inf'))

        # Labels: positive pairs
        labels = torch.cat([
            torch.arange(batch_size, 2 * batch_size),
            torch.arange(batch_size)
        ]).to(z.device)

        return F.cross_entropy(sim, labels)


# ============================================================================
# Combined Losses
# ============================================================================

class CombinedLoss(nn.Module):
    """Combine multiple losses with weights"""

    def __init__(self, losses: list, weights: list = None):
        super().__init__()
        self.losses = nn.ModuleList(losses)
        self.weights = weights or [1.0] * len(losses)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total_loss = 0
        for loss_fn, weight in zip(self.losses, self.weights):
            total_loss += weight * loss_fn(pred, target)
        return total_loss


# ============================================================================
# Loss with Mixup/CutMix Support
# ============================================================================

def mixup_criterion(
    criterion: nn.Module,
    pred: torch.Tensor,
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    lam: float
) -> torch.Tensor:
    """Compute loss for mixup/cutmix training"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


class MixupLoss(nn.Module):
    """Wrapper for loss function to handle mixup"""

    def __init__(self, criterion: nn.Module):
        super().__init__()
        self.criterion = criterion

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        lam: float = 1.0,
        target_b: torch.Tensor = None
    ) -> torch.Tensor:
        if target_b is None or lam == 1.0:
            return self.criterion(pred, target)
        return mixup_criterion(self.criterion, pred, target, target_b, lam)
