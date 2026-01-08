"""
Metrics module - Evaluation metrics
PyTorch equivalent of fastai's metrics
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional, List, Dict
from collections import defaultdict


# ============================================================================
# Base Metric Class
# ============================================================================

class Metric:
    """
    Base class for metrics.
    Accumulates values over batches and computes final result.
    """

    def __init__(self, name: str = None):
        self.name = name or self.__class__.__name__
        self.reset()

    def reset(self):
        """Reset metric state"""
        pass

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        """Update metric with batch"""
        pass

    def compute(self) -> float:
        """Compute final metric value"""
        pass

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        """Compute metric on single batch (stateless)"""
        pass


# ============================================================================
# Classification Metrics
# ============================================================================

class Accuracy(Metric):
    """Classification accuracy"""

    def reset(self):
        self.correct = 0
        self.total = 0

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        pred_class = pred.argmax(dim=-1)
        self.correct += (pred_class == target).sum().item()
        self.total += target.numel()

    def compute(self) -> float:
        return self.correct / self.total if self.total > 0 else 0

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        pred_class = pred.argmax(dim=-1)
        return (pred_class == target).float().mean().item()


class TopKAccuracy(Metric):
    """Top-k classification accuracy"""

    def __init__(self, k: int = 5):
        self.k = k
        super().__init__(f"top{k}_accuracy")

    def reset(self):
        self.correct = 0
        self.total = 0

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        _, top_k = pred.topk(self.k, dim=-1)
        correct = top_k.eq(target.unsqueeze(-1).expand_as(top_k))
        self.correct += correct.any(dim=-1).sum().item()
        self.total += target.size(0)

    def compute(self) -> float:
        return self.correct / self.total if self.total > 0 else 0

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        _, top_k = pred.topk(self.k, dim=-1)
        correct = top_k.eq(target.unsqueeze(-1).expand_as(top_k))
        return correct.any(dim=-1).float().mean().item()


class ErrorRate(Metric):
    """Classification error rate (1 - accuracy)"""

    def reset(self):
        self.correct = 0
        self.total = 0

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        pred_class = pred.argmax(dim=-1)
        self.correct += (pred_class == target).sum().item()
        self.total += target.numel()

    def compute(self) -> float:
        return 1 - (self.correct / self.total) if self.total > 0 else 1

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        pred_class = pred.argmax(dim=-1)
        return 1 - (pred_class == target).float().mean().item()


class Precision(Metric):
    """Precision metric"""

    def __init__(self, average: str = 'macro', num_classes: int = None):
        self.average = average
        self.num_classes = num_classes
        super().__init__()

    def reset(self):
        self.true_positives = defaultdict(int)
        self.predicted_positives = defaultdict(int)

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        pred_class = pred.argmax(dim=-1)

        for p, t in zip(pred_class.view(-1), target.view(-1)):
            p, t = p.item(), t.item()
            self.predicted_positives[p] += 1
            if p == t:
                self.true_positives[p] += 1

    def compute(self) -> float:
        if self.average == 'macro':
            classes = set(self.true_positives.keys()) | set(self.predicted_positives.keys())
            if not classes:
                return 0

            precisions = []
            for c in classes:
                tp = self.true_positives[c]
                pp = self.predicted_positives[c]
                precisions.append(tp / pp if pp > 0 else 0)

            return np.mean(precisions)
        else:
            tp = sum(self.true_positives.values())
            pp = sum(self.predicted_positives.values())
            return tp / pp if pp > 0 else 0


class Recall(Metric):
    """Recall metric"""

    def __init__(self, average: str = 'macro', num_classes: int = None):
        self.average = average
        self.num_classes = num_classes
        super().__init__()

    def reset(self):
        self.true_positives = defaultdict(int)
        self.actual_positives = defaultdict(int)

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        pred_class = pred.argmax(dim=-1)

        for p, t in zip(pred_class.view(-1), target.view(-1)):
            p, t = p.item(), t.item()
            self.actual_positives[t] += 1
            if p == t:
                self.true_positives[t] += 1

    def compute(self) -> float:
        if self.average == 'macro':
            classes = set(self.true_positives.keys()) | set(self.actual_positives.keys())
            if not classes:
                return 0

            recalls = []
            for c in classes:
                tp = self.true_positives[c]
                ap = self.actual_positives[c]
                recalls.append(tp / ap if ap > 0 else 0)

            return np.mean(recalls)
        else:
            tp = sum(self.true_positives.values())
            ap = sum(self.actual_positives.values())
            return tp / ap if ap > 0 else 0


class F1Score(Metric):
    """F1 Score metric"""

    def __init__(self, average: str = 'macro'):
        self.average = average
        self.precision = Precision(average)
        self.recall = Recall(average)
        super().__init__()

    def reset(self):
        self.precision.reset()
        self.recall.reset()

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        self.precision.update(pred, target)
        self.recall.update(pred, target)

    def compute(self) -> float:
        p = self.precision.compute()
        r = self.recall.compute()
        return 2 * p * r / (p + r) if (p + r) > 0 else 0


class MatthewsCorrCoef(Metric):
    """Matthews Correlation Coefficient for binary classification"""

    def reset(self):
        self.tp = 0
        self.tn = 0
        self.fp = 0
        self.fn = 0

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        pred_class = (pred[:, 1] > 0.5).long() if pred.dim() > 1 else (pred > 0.5).long()

        self.tp += ((pred_class == 1) & (target == 1)).sum().item()
        self.tn += ((pred_class == 0) & (target == 0)).sum().item()
        self.fp += ((pred_class == 1) & (target == 0)).sum().item()
        self.fn += ((pred_class == 0) & (target == 1)).sum().item()

    def compute(self) -> float:
        numerator = self.tp * self.tn - self.fp * self.fn
        denominator = np.sqrt(
            (self.tp + self.fp) * (self.tp + self.fn) *
            (self.tn + self.fp) * (self.tn + self.fn)
        )
        return numerator / denominator if denominator > 0 else 0


class AUROC(Metric):
    """Area Under ROC Curve"""

    def reset(self):
        self.predictions = []
        self.targets = []

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        if pred.dim() > 1:
            probs = F.softmax(pred, dim=1)[:, 1]
        else:
            probs = torch.sigmoid(pred)

        self.predictions.extend(probs.cpu().numpy())
        self.targets.extend(target.cpu().numpy())

    def compute(self) -> float:
        from sklearn.metrics import roc_auc_score
        try:
            return roc_auc_score(self.targets, self.predictions)
        except ValueError:
            return 0.5


# ============================================================================
# Regression Metrics
# ============================================================================

class MSE(Metric):
    """Mean Squared Error"""

    def reset(self):
        self.sum_squared_error = 0
        self.count = 0

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        self.sum_squared_error += ((pred - target) ** 2).sum().item()
        self.count += target.numel()

    def compute(self) -> float:
        return self.sum_squared_error / self.count if self.count > 0 else 0

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        return F.mse_loss(pred, target).item()


class RMSE(MSE):
    """Root Mean Squared Error"""

    def compute(self) -> float:
        mse = super().compute()
        return np.sqrt(mse)


class MAE(Metric):
    """Mean Absolute Error"""

    def reset(self):
        self.sum_abs_error = 0
        self.count = 0

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        self.sum_abs_error += (pred - target).abs().sum().item()
        self.count += target.numel()

    def compute(self) -> float:
        return self.sum_abs_error / self.count if self.count > 0 else 0

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        return F.l1_loss(pred, target).item()


class R2Score(Metric):
    """R² (coefficient of determination)"""

    def reset(self):
        self.predictions = []
        self.targets = []

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        self.predictions.extend(pred.view(-1).cpu().numpy())
        self.targets.extend(target.view(-1).cpu().numpy())

    def compute(self) -> float:
        y_true = np.array(self.targets)
        y_pred = np.array(self.predictions)

        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

        return 1 - (ss_res / ss_tot) if ss_tot > 0 else 0


class MAPE(Metric):
    """Mean Absolute Percentage Error"""

    def reset(self):
        self.sum_ape = 0
        self.count = 0

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        mask = target != 0
        if mask.any():
            ape = ((pred[mask] - target[mask]) / target[mask]).abs()
            self.sum_ape += ape.sum().item()
            self.count += mask.sum().item()

    def compute(self) -> float:
        return (self.sum_ape / self.count) * 100 if self.count > 0 else 0


# ============================================================================
# Segmentation Metrics
# ============================================================================

class DiceCoeff(Metric):
    """Dice coefficient for segmentation"""

    def __init__(self, smooth: float = 1.0):
        self.smooth = smooth
        super().__init__()

    def reset(self):
        self.intersection = 0
        self.union = 0

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        pred = (torch.sigmoid(pred) > 0.5).float() if pred.dtype != torch.bool else pred.float()
        target = target.float()

        pred_flat = pred.view(-1)
        target_flat = target.view(-1)

        self.intersection += (pred_flat * target_flat).sum().item()
        self.union += pred_flat.sum().item() + target_flat.sum().item()

    def compute(self) -> float:
        return (2 * self.intersection + self.smooth) / (self.union + self.smooth)


class IoU(Metric):
    """Intersection over Union for segmentation"""

    def reset(self):
        self.intersection = 0
        self.union = 0

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        pred = (torch.sigmoid(pred) > 0.5).float() if pred.dtype != torch.bool else pred.float()
        target = target.float()

        pred_flat = pred.view(-1)
        target_flat = target.view(-1)

        intersection = (pred_flat * target_flat).sum().item()
        union = pred_flat.sum().item() + target_flat.sum().item() - intersection

        self.intersection += intersection
        self.union += union

    def compute(self) -> float:
        return self.intersection / self.union if self.union > 0 else 0


# ============================================================================
# Metric Collection
# ============================================================================

class MetricCollection:
    """Collection of metrics to track during training"""

    def __init__(self, metrics: List[Metric]):
        self.metrics = {m.name: m for m in metrics}

    def reset(self):
        for metric in self.metrics.values():
            metric.reset()

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        for metric in self.metrics.values():
            metric.update(pred, target)

    def compute(self) -> Dict[str, float]:
        return {name: metric.compute() for name, metric in self.metrics.items()}

    def __getitem__(self, name: str) -> Metric:
        return self.metrics[name]


# ============================================================================
# Functional API
# ============================================================================

def accuracy(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute accuracy"""
    pred_class = pred.argmax(dim=-1)
    return (pred_class == target).float().mean().item()


def error_rate(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute error rate"""
    return 1 - accuracy(pred, target)


def top_k_accuracy(pred: torch.Tensor, target: torch.Tensor, k: int = 5) -> float:
    """Compute top-k accuracy"""
    _, top_k = pred.topk(k, dim=-1)
    correct = top_k.eq(target.unsqueeze(-1).expand_as(top_k))
    return correct.any(dim=-1).float().mean().item()


def mse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute MSE"""
    return F.mse_loss(pred, target).item()


def mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute MAE"""
    return F.l1_loss(pred, target).item()


def rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute RMSE"""
    return np.sqrt(mse(pred, target))


def dice(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> float:
    """Compute Dice coefficient"""
    pred = (torch.sigmoid(pred) > 0.5).float()
    target = target.float()

    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()

    return ((2 * intersection + smooth) / (union + smooth)).item()


def iou(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute IoU"""
    pred = (torch.sigmoid(pred) > 0.5).float()
    target = target.float()

    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection

    return (intersection / union).item() if union > 0 else 0
