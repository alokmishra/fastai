"""
Vision module - Image classification, segmentation, object detection
PyTorch equivalent of fastai's vision functionality
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from pathlib import Path
from typing import List, Tuple, Optional, Callable, Union
import numpy as np


# ============================================================================
# Image Classification
# ============================================================================

def cnn_learner(
    num_classes: int,
    arch: str = 'resnet34',
    pretrained: bool = True
) -> nn.Module:
    """
    Create a CNN model for classification.
    PyTorch equivalent of fastai's cnn_learner.

    Args:
        num_classes: Number of output classes
        arch: Architecture name ('resnet18', 'resnet34', 'resnet50', etc.)
        pretrained: Whether to use pretrained weights

    Returns:
        Modified model with new head
    """
    # Get the model
    model_fn = getattr(models, arch)
    weights = 'IMAGENET1K_V1' if pretrained else None
    model = model_fn(weights=weights)

    # Replace the head
    if hasattr(model, 'fc'):
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Dropout(0.25),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
    elif hasattr(model, 'classifier'):
        # For models like VGG, DenseNet
        if isinstance(model.classifier, nn.Sequential):
            in_features = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(in_features, num_classes)
        else:
            in_features = model.classifier.in_features
            model.classifier = nn.Linear(in_features, num_classes)

    return model


class ImageDataset(Dataset):
    """
    Basic image dataset for classification.
    """

    def __init__(
        self,
        image_paths: List[Path],
        labels: List[int],
        transform: Optional[transforms.Compose] = None
    ):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform or self.default_transform()

    def default_transform(self):
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label


def get_image_files(path: Union[str, Path], extensions: List[str] = None) -> List[Path]:
    """
    Get all image files from a directory recursively.
    PyTorch equivalent of fastai's get_image_files.
    """
    path = Path(path)
    extensions = extensions or ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp']

    files = []
    for ext in extensions:
        files.extend(path.glob(f'**/*{ext}'))
        files.extend(path.glob(f'**/*{ext.upper()}'))

    return sorted(files)


def parent_label(path: Path) -> str:
    """Get the parent folder name as label"""
    return path.parent.name


# ============================================================================
# Data Augmentation
# ============================================================================

def get_train_transforms(size: int = 224) -> transforms.Compose:
    """
    Standard training augmentations.
    PyTorch equivalent of fastai's aug_transforms.
    """
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.1),
        transforms.RandomRotation(degrees=10),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.1, 0.1),
            scale=(0.9, 1.1),
            shear=5
        ),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1
        ),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.1)
    ])


def get_valid_transforms(size: int = 224) -> transforms.Compose:
    """Standard validation transforms"""
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


class MixUp:
    """
    MixUp augmentation.
    Mixes two images and their labels.
    """

    def __init__(self, alpha: float = 0.4):
        self.alpha = alpha

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1.0

        batch_size = x.size(0)
        index = torch.randperm(batch_size, device=x.device)

        mixed_x = lam * x + (1 - lam) * x[index]
        y_a, y_b = y, y[index]

        return mixed_x, y_a, y_b, lam


class CutMix:
    """
    CutMix augmentation.
    Cuts and pastes patches between images.
    """

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        lam = np.random.beta(self.alpha, self.alpha)
        batch_size = x.size(0)
        index = torch.randperm(batch_size, device=x.device)

        bbx1, bby1, bbx2, bby2 = self._rand_bbox(x.size(), lam)
        x[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]

        # Adjust lambda based on actual area
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size(-1) * x.size(-2)))
        y_a, y_b = y, y[index]

        return x, y_a, y_b, lam

    def _rand_bbox(self, size, lam):
        W, H = size[2], size[3]
        cut_rat = np.sqrt(1. - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)

        cx = np.random.randint(W)
        cy = np.random.randint(H)

        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)

        return bbx1, bby1, bbx2, bby2


def mixup_criterion(criterion: nn.Module, pred: torch.Tensor,
                    y_a: torch.Tensor, y_b: torch.Tensor, lam: float) -> torch.Tensor:
    """Loss function for MixUp/CutMix"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ============================================================================
# Image Segmentation
# ============================================================================

class UNetBlock(nn.Module):
    """Basic UNet decoder block"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """
    UNet model for semantic segmentation.
    PyTorch equivalent of fastai's unet_learner.
    """

    def __init__(self, num_classes: int, encoder: str = 'resnet34', pretrained: bool = True):
        super().__init__()

        # Load encoder
        encoder_model = getattr(models, encoder)(
            weights='IMAGENET1K_V1' if pretrained else None
        )

        # Encoder layers (ResNet)
        self.encoder1 = nn.Sequential(
            encoder_model.conv1,
            encoder_model.bn1,
            encoder_model.relu
        )  # 64
        self.encoder2 = nn.Sequential(
            encoder_model.maxpool,
            encoder_model.layer1
        )  # 64
        self.encoder3 = encoder_model.layer2  # 128
        self.encoder4 = encoder_model.layer3  # 256
        self.encoder5 = encoder_model.layer4  # 512

        # Decoder
        self.upconv5 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.decoder5 = UNetBlock(512, 256)

        self.upconv4 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.decoder4 = UNetBlock(256, 128)

        self.upconv3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.decoder3 = UNetBlock(128, 64)

        self.upconv2 = nn.ConvTranspose2d(64, 64, 2, stride=2)
        self.decoder2 = UNetBlock(128, 64)

        self.upconv1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.decoder1 = UNetBlock(32, 32)

        # Final conv
        self.final = nn.Conv2d(32, num_classes, 1)

    def forward(self, x):
        # Encoder
        e1 = self.encoder1(x)   # 64, H/2
        e2 = self.encoder2(e1)  # 64, H/4
        e3 = self.encoder3(e2)  # 128, H/8
        e4 = self.encoder4(e3)  # 256, H/16
        e5 = self.encoder5(e4)  # 512, H/32

        # Decoder with skip connections
        d5 = self.upconv5(e5)
        d5 = torch.cat([d5, e4], dim=1)
        d5 = self.decoder5(d5)

        d4 = self.upconv4(d5)
        d4 = torch.cat([d4, e3], dim=1)
        d4 = self.decoder4(d4)

        d3 = self.upconv3(d4)
        d3 = torch.cat([d3, e2], dim=1)
        d3 = self.decoder3(d3)

        d2 = self.upconv2(d3)
        d2 = torch.cat([d2, e1], dim=1)
        d2 = self.decoder2(d2)

        d1 = self.upconv1(d2)
        d1 = self.decoder1(d1)

        return self.final(d1)


class SegmentationDataset(Dataset):
    """Dataset for semantic segmentation"""

    def __init__(
        self,
        image_paths: List[Path],
        mask_paths: List[Path],
        transform: Optional[Callable] = None,
        size: int = 224
    ):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.size = size

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        mask = Image.open(self.mask_paths[idx])

        # Resize
        image = image.resize((self.size, self.size), Image.BILINEAR)
        mask = mask.resize((self.size, self.size), Image.NEAREST)

        # To tensor
        image = transforms.ToTensor()(image)
        image = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])(image)
        mask = torch.from_numpy(np.array(mask)).long()

        return image, mask


# ============================================================================
# Object Detection
# ============================================================================

def get_detection_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    """
    Create Faster R-CNN model for object detection.

    Args:
        num_classes: Number of classes (including background)
        pretrained: Whether to use pretrained backbone
    """
    model = fasterrcnn_resnet50_fpn(
        weights='COCO_V1' if pretrained else None
    )

    # Replace the classifier head
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model


class DetectionDataset(Dataset):
    """Dataset for object detection"""

    def __init__(
        self,
        image_paths: List[Path],
        annotations: List[dict],  # {'boxes': [[x1,y1,x2,y2], ...], 'labels': [1, 2, ...]}
        transform: Optional[Callable] = None
    ):
        self.image_paths = image_paths
        self.annotations = annotations
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        image = transforms.ToTensor()(image)

        boxes = torch.as_tensor(self.annotations[idx]['boxes'], dtype=torch.float32)
        labels = torch.as_tensor(self.annotations[idx]['labels'], dtype=torch.int64)

        target = {
            'boxes': boxes,
            'labels': labels,
        }

        if self.transform:
            image = self.transform(image)

        return image, target


def detection_collate_fn(batch):
    """Custom collate function for detection"""
    return tuple(zip(*batch))


def train_detection_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str
) -> float:
    """Train one epoch for object detection"""
    model.train()
    total_loss = 0

    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        total_loss += losses.item()

    return total_loss / len(loader)


# ============================================================================
# Inference Utilities
# ============================================================================

def predict_image(
    model: nn.Module,
    image_path: Union[str, Path],
    transform: transforms.Compose = None,
    device: str = None
) -> Tuple[int, torch.Tensor]:
    """
    Make prediction on a single image.

    Returns:
        Tuple of (predicted_class, probabilities)
    """
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    transform = transform or get_valid_transforms()

    model.eval()
    model = model.to(device)

    image = Image.open(image_path).convert('RGB')
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        probs = F.softmax(output, dim=1)
        pred_class = output.argmax(dim=1).item()

    return pred_class, probs[0]


def predict_batch(
    model: nn.Module,
    loader: DataLoader,
    device: str = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Make predictions on a dataloader.

    Returns:
        Tuple of (predictions, probabilities)
    """
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    model = model.to(device)

    all_preds = []
    all_probs = []

    with torch.no_grad():
        for batch in loader:
            images = batch[0].to(device)
            output = model(images)
            probs = F.softmax(output, dim=1)
            preds = output.argmax(dim=1)

            all_preds.append(preds.cpu())
            all_probs.append(probs.cpu())

    return torch.cat(all_preds), torch.cat(all_probs)
