# FastAI to PyTorch Conversion Guide

A comprehensive guide to converting fastai code to pure PyTorch.

---

## Table of Contents

1. [Introduction](#chapter-1-introduction)
2. [Core Concepts](#chapter-2-core-concepts)
3. [Vision Module](#chapter-3-vision-module)
4. [Text Module](#chapter-4-text-module)
5. [Tabular Module](#chapter-5-tabular-module)
6. [Collaborative Filtering Module](#chapter-6-collaborative-filtering-module)
7. [Callbacks](#chapter-7-callbacks)
8. [Data Loading](#chapter-8-data-loading)
9. [Optimizers, Losses & Metrics](#chapter-9-optimizers-losses--metrics)
10. [Complete Examples](#chapter-10-complete-examples)

---

# Chapter 1: Introduction

## What is fastai?

fastai is a high-level deep learning library built on top of PyTorch. It provides:
- Simplified APIs for common deep learning tasks
- Best practices baked into defaults
- State-of-the-art techniques with minimal code

## Why Convert to Pure PyTorch?

- **Full control**: Access every aspect of training
- **Deployment**: Simpler deployment without fastai dependency
- **Learning**: Understand what happens under the hood
- **Customization**: Easier to modify for research

## Key Mapping Overview

| fastai | PyTorch Equivalent |
|--------|-------------------|
| `Learner` | Training loop + model + optimizer |
| `DataLoaders` | `torch.utils.data.DataLoader` |
| `DataBlock` | Custom `Dataset` classes |
| `fit_one_cycle` | `OneCycleLR` scheduler |
| `lr_find` | Manual learning rate sweep |
| `fine_tune` | Staged training with frozen layers |

---

# Chapter 2: Core Concepts

## 2.1 The Learner Class

### fastai Learner

```python
from fastai.vision.all import *

learn = cnn_learner(dls, resnet34, metrics=accuracy)
learn.fit_one_cycle(3, 1e-3)
```

### PyTorch Equivalent

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR
from torchvision import models

class Learner:
    def __init__(self, model, train_loader, valid_loader, loss_fn, optimizer, device='cuda'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.device = device
        self.callbacks = []

    def fit_one_cycle(self, epochs, max_lr):
        scheduler = OneCycleLR(
            self.optimizer,
            max_lr=max_lr,
            epochs=epochs,
            steps_per_epoch=len(self.train_loader)
        )

        for epoch in range(epochs):
            # Training
            self.model.train()
            train_loss = 0
            for batch in self.train_loader:
                x, y = batch[0].to(self.device), batch[1].to(self.device)

                self.optimizer.zero_grad()
                pred = self.model(x)
                loss = self.loss_fn(pred, y)
                loss.backward()
                self.optimizer.step()
                scheduler.step()

                train_loss += loss.item()

            # Validation
            self.model.eval()
            valid_loss = 0
            correct = 0
            total = 0
            with torch.no_grad():
                for batch in self.valid_loader:
                    x, y = batch[0].to(self.device), batch[1].to(self.device)
                    pred = self.model(x)
                    valid_loss += self.loss_fn(pred, y).item()
                    correct += (pred.argmax(1) == y).sum().item()
                    total += y.size(0)

            print(f"Epoch {epoch+1}: train_loss={train_loss/len(self.train_loader):.4f}, "
                  f"valid_loss={valid_loss/len(self.valid_loader):.4f}, "
                  f"accuracy={correct/total:.4f}")

# Usage
model = models.resnet34(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, num_classes)

optimizer = optim.Adam(model.parameters())
loss_fn = nn.CrossEntropyLoss()

learner = Learner(model, train_loader, valid_loader, loss_fn, optimizer)
learner.fit_one_cycle(3, 1e-3)
```

## 2.2 Learning Rate Finder

### fastai lr_find

```python
learn.lr_find()
```

### PyTorch Equivalent

```python
def lr_find(model, train_loader, loss_fn, device, start_lr=1e-7, end_lr=10, num_iter=100):
    model.train()
    optimizer = optim.SGD(model.parameters(), lr=start_lr)

    lr_mult = (end_lr / start_lr) ** (1 / num_iter)
    lr = start_lr
    lrs, losses = [], []
    best_loss = float('inf')

    iterator = iter(train_loader)
    for i in range(num_iter):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)

        x, y = batch[0].to(device), batch[1].to(device)

        optimizer.zero_grad()
        pred = model(x)
        loss = loss_fn(pred, y)

        # Stop if loss explodes
        if loss.item() > best_loss * 10:
            break
        best_loss = min(best_loss, loss.item())

        loss.backward()
        optimizer.step()

        lrs.append(lr)
        losses.append(loss.item())

        # Update lr
        lr *= lr_mult
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

    # Plot
    import matplotlib.pyplot as plt
    plt.plot(lrs, losses)
    plt.xscale('log')
    plt.xlabel('Learning Rate')
    plt.ylabel('Loss')
    plt.show()

    return lrs, losses
```

## 2.3 Freeze/Unfreeze for Transfer Learning

### fastai

```python
learn.freeze()
learn.fit_one_cycle(1, 1e-3)
learn.unfreeze()
learn.fit_one_cycle(3, slice(1e-5, 1e-3))
```

### PyTorch Equivalent

```python
def freeze_to(model, n_layers):
    """Freeze all layers up to n_layers"""
    layers = list(model.children())
    for layer in layers[:n_layers]:
        for param in layer.parameters():
            param.requires_grad = False

def unfreeze(model):
    """Unfreeze all layers"""
    for param in model.parameters():
        param.requires_grad = True

def get_layer_groups(model):
    """Get parameter groups with different learning rates"""
    # For ResNet: [early layers, middle layers, head]
    children = list(model.children())
    return [
        {'params': list(children[i].parameters()) for i in range(6)},      # Early
        {'params': list(children[i].parameters()) for i in range(6, 8)},   # Middle
        {'params': model.fc.parameters()},                                   # Head
    ]

# Discriminative learning rates
param_groups = [
    {'params': early_params, 'lr': 1e-5},
    {'params': middle_params, 'lr': 1e-4},
    {'params': head_params, 'lr': 1e-3},
]
optimizer = optim.Adam(param_groups)
```

---

# Chapter 3: Vision Module

## 3.1 Image Classification

### fastai

```python
from fastai.vision.all import *

path = untar_data(URLs.PETS)
dls = ImageDataLoaders.from_folder(path, valid_pct=0.2, item_tfms=Resize(224))
learn = cnn_learner(dls, resnet34, metrics=accuracy)
learn.fine_tune(3)
```

### PyTorch Equivalent

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models

# Data transforms
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])

valid_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])

# Load dataset
full_dataset = datasets.ImageFolder('path/to/data', transform=train_transforms)
train_size = int(0.8 * len(full_dataset))
valid_size = len(full_dataset) - train_size
train_dataset, valid_dataset = random_split(full_dataset, [train_size, valid_size])

# Apply valid transforms to validation set
valid_dataset.dataset.transform = valid_transforms

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=4)
valid_loader = DataLoader(valid_dataset, batch_size=64, shuffle=False, num_workers=4)

# Model
model = models.resnet34(pretrained=True)
num_classes = len(full_dataset.classes)
model.fc = nn.Linear(model.fc.in_features, num_classes)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

# Fine-tuning: freeze backbone first
for param in model.parameters():
    param.requires_grad = False
for param in model.fc.parameters():
    param.requires_grad = True

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=1e-3)

# Train head only
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / len(loader), correct / total

def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / len(loader), correct / total

# Phase 1: Train head
print("Phase 1: Training head only")
for epoch in range(1):
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
    valid_loss, valid_acc = validate(model, valid_loader, criterion, device)
    print(f"Epoch {epoch+1}: train_loss={train_loss:.4f}, valid_acc={valid_acc:.4f}")

# Phase 2: Unfreeze and train all
print("\nPhase 2: Fine-tuning all layers")
for param in model.parameters():
    param.requires_grad = True

optimizer = optim.Adam([
    {'params': list(model.children())[:-1], 'lr': 1e-5},  # Backbone
    {'params': model.fc.parameters(), 'lr': 1e-4}         # Head
])

scheduler = optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=[1e-5, 1e-4], epochs=3, steps_per_epoch=len(train_loader)
)

for epoch in range(3):
    model.train()
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()

    valid_loss, valid_acc = validate(model, valid_loader, criterion, device)
    print(f"Epoch {epoch+1}: valid_loss={valid_loss:.4f}, valid_acc={valid_acc:.4f}")
```

## 3.2 Image Segmentation

### fastai

```python
from fastai.vision.all import *

path = untar_data(URLs.CAMVID_TINY)
codes = np.loadtxt(path/'codes.txt', dtype=str)
dls = SegmentationDataLoaders.from_label_func(
    path, get_image_files(path/"images"),
    label_func=lambda x: path/"labels"/f"{x.stem}_P{x.suffix}",
    codes=codes, bs=8
)
learn = unet_learner(dls, resnet34, metrics=Dice)
learn.fine_tune(8)
```

### PyTorch Equivalent

```python
import torch
import torch.nn as nn
from torchvision import models
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np

class SegmentationDataset(Dataset):
    def __init__(self, image_paths, mask_paths, transform=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        mask = Image.open(self.mask_paths[idx])

        if self.transform:
            image = self.transform(image)
            mask = torch.from_numpy(np.array(mask)).long()

        return image, mask

class UNetDecoder(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.upsample = nn.ConvTranspose2d(in_channels, in_channels // 2, 2, stride=2)

    def forward(self, x, skip):
        x = self.upsample(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, num_classes, encoder='resnet34'):
        super().__init__()

        # Encoder (pretrained ResNet)
        resnet = models.resnet34(pretrained=True)
        self.encoder1 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.encoder2 = nn.Sequential(resnet.maxpool, resnet.layer1)
        self.encoder3 = resnet.layer2
        self.encoder4 = resnet.layer3
        self.encoder5 = resnet.layer4

        # Decoder
        self.decoder4 = UNetDecoder(512, 256)
        self.decoder3 = UNetDecoder(256, 128)
        self.decoder2 = UNetDecoder(128, 64)
        self.decoder1 = UNetDecoder(64, 64)

        # Final conv
        self.final = nn.Conv2d(64, num_classes, 1)

    def forward(self, x):
        # Encoder
        e1 = self.encoder1(x)   # 64
        e2 = self.encoder2(e1)  # 64
        e3 = self.encoder3(e2)  # 128
        e4 = self.encoder4(e3)  # 256
        e5 = self.encoder5(e4)  # 512

        # Decoder with skip connections
        d4 = self.decoder4(e5, e4)
        d3 = self.decoder3(d4, e3)
        d2 = self.decoder2(d3, e2)
        d1 = self.decoder1(d2, e1)

        return self.final(d1)

# Dice Loss
class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.softmax(pred, dim=1)
        target_onehot = torch.zeros_like(pred)
        target_onehot.scatter_(1, target.unsqueeze(1), 1)

        intersection = (pred * target_onehot).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target_onehot.sum(dim=(2, 3))

        dice = (2 * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()

# Training
model = UNet(num_classes=32)
criterion = nn.CrossEntropyLoss()
dice_loss = DiceLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)
```

## 3.3 Object Detection (using built-in torchvision)

### fastai (with IceVision)

```python
# fastai typically uses IceVision for object detection
from icevision.all import *
```

### PyTorch Equivalent

```python
import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

def get_detection_model(num_classes):
    # Load pretrained model
    model = fasterrcnn_resnet50_fpn(pretrained=True)

    # Replace head for custom classes
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model

class DetectionDataset(torch.utils.data.Dataset):
    def __init__(self, images, targets, transforms=None):
        self.images = images
        self.targets = targets
        self.transforms = transforms

    def __getitem__(self, idx):
        image = self.images[idx]
        target = self.targets[idx]  # {'boxes': tensor, 'labels': tensor}

        if self.transforms:
            image = self.transforms(image)

        return image, target

    def __len__(self):
        return len(self.images)

# Training loop for detection
def train_detection(model, data_loader, optimizer, device):
    model.train()
    for images, targets in data_loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

model = get_detection_model(num_classes=10)
optimizer = torch.optim.SGD(model.parameters(), lr=0.005, momentum=0.9, weight_decay=0.0005)
```

## 3.4 Data Augmentation

### fastai

```python
item_tfms = [Resize(224)]
batch_tfms = [*aug_transforms(), Normalize.from_stats(*imagenet_stats)]
```

### PyTorch Equivalent

```python
from torchvision import transforms
import torchvision.transforms.functional as TF
import random

# Basic transforms
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.1),
    transforms.RandomRotation(degrees=10),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.1)  # Cutout equivalent
])

# Advanced: Custom augmentation class
class CustomAugmentation:
    def __init__(self, size=224):
        self.size = size

    def __call__(self, img):
        # Resize
        img = TF.resize(img, (self.size, self.size))

        # Random horizontal flip
        if random.random() > 0.5:
            img = TF.hflip(img)

        # Random rotation
        angle = random.uniform(-10, 10)
        img = TF.rotate(img, angle)

        # Random brightness/contrast
        brightness = random.uniform(0.8, 1.2)
        contrast = random.uniform(0.8, 1.2)
        img = TF.adjust_brightness(img, brightness)
        img = TF.adjust_contrast(img, contrast)

        # To tensor and normalize
        img = TF.to_tensor(img)
        img = TF.normalize(img, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

        return img

# MixUp augmentation
def mixup_data(x, y, alpha=0.4):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size(0)
    index = torch.randperm(batch_size)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]

    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

# CutMix augmentation
def cutmix_data(x, y, alpha=1.0):
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size)

    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(), lam)
    x[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]

    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size(-1) * x.size(-2)))
    y_a, y_b = y, y[index]

    return x, y_a, y_b, lam

def rand_bbox(size, lam):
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
```

---

# Chapter 4: Text Module

## 4.1 Text Classification

### fastai

```python
from fastai.text.all import *

dls = TextDataLoaders.from_folder(path, valid='test')
learn = text_classifier_learner(dls, AWD_LSTM, metrics=accuracy)
learn.fine_tune(4, 1e-2)
```

### PyTorch Equivalent

```python
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from collections import Counter
import re

class Vocabulary:
    def __init__(self, min_freq=2):
        self.min_freq = min_freq
        self.word2idx = {'<pad>': 0, '<unk>': 1, '<bos>': 2, '<eos>': 3}
        self.idx2word = {0: '<pad>', 1: '<unk>', 2: '<bos>', 3: '<eos>'}

    def build(self, texts):
        counter = Counter()
        for text in texts:
            counter.update(self.tokenize(text))

        for word, freq in counter.items():
            if freq >= self.min_freq:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word

    def tokenize(self, text):
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        return text.split()

    def encode(self, text):
        tokens = self.tokenize(text)
        return [self.word2idx.get(t, 1) for t in tokens]

    def __len__(self):
        return len(self.word2idx)

class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=200):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoded = self.vocab.encode(self.texts[idx])[:self.max_len]
        return torch.tensor(encoded), torch.tensor(self.labels[idx])

def collate_fn(batch):
    texts, labels = zip(*batch)
    lengths = [len(t) for t in texts]
    padded = pad_sequence(texts, batch_first=True, padding_value=0)
    return padded, torch.stack(labels), torch.tensor(lengths)

# AWD-LSTM equivalent
class AWDLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=400, hidden_dim=1152, num_layers=3,
                 dropout=0.4, dropouti=0.4, dropouth=0.25, dropoute=0.1):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embed_dropout = nn.Dropout(dropoute)
        self.input_dropout = nn.Dropout(dropouti)

        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers,
            batch_first=True, dropout=dropouth, bidirectional=False
        )
        self.hidden_dropout = nn.Dropout(dropout)

        self.hidden_dim = hidden_dim

    def forward(self, x, lengths):
        embedded = self.embedding(x)
        embedded = self.embed_dropout(embedded)
        embedded = self.input_dropout(embedded)

        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        output, (hidden, cell) = self.lstm(packed)
        output, _ = pad_packed_sequence(output, batch_first=True)

        output = self.hidden_dropout(output)
        return output, hidden

class TextClassifier(nn.Module):
    def __init__(self, vocab_size, num_classes, embed_dim=400, hidden_dim=1152):
        super().__init__()

        self.encoder = AWDLSTM(vocab_size, embed_dim, hidden_dim)

        # Concat pooling (fastai style)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(0.4),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x, lengths):
        output, hidden = self.encoder(x, lengths)

        # Concat pooling: [last_hidden, max_pool, avg_pool]
        last_hidden = hidden[-1]
        max_pool = output.max(dim=1)[0]
        avg_pool = output.sum(dim=1) / lengths.unsqueeze(1).float().to(output.device)

        pooled = torch.cat([last_hidden, max_pool, avg_pool], dim=1)
        return self.classifier(pooled)

# Training
vocab = Vocabulary(min_freq=2)
vocab.build(train_texts)

train_dataset = TextDataset(train_texts, train_labels, vocab)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, collate_fn=collate_fn)

model = TextClassifier(len(vocab), num_classes=2)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
```

## 4.2 Language Model

### fastai

```python
from fastai.text.all import *

dls_lm = TextDataLoaders.from_folder(path, is_lm=True)
learn = language_model_learner(dls_lm, AWD_LSTM)
learn.fit_one_cycle(10, 1e-2)
```

### PyTorch Equivalent

```python
class LanguageModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=400, hidden_dim=1152, num_layers=3):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers,
                           batch_first=True, dropout=0.25)
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(hidden_dim, vocab_size)

        # Tie weights
        self.fc.weight = self.embedding.weight

    def forward(self, x, hidden=None):
        embedded = self.embedding(x)
        output, hidden = self.lstm(embedded, hidden)
        output = self.dropout(output)
        logits = self.fc(output)
        return logits, hidden

    def generate(self, start_tokens, max_len=50, temperature=1.0):
        self.eval()
        tokens = start_tokens.clone()
        hidden = None

        with torch.no_grad():
            for _ in range(max_len):
                logits, hidden = self.forward(tokens[:, -1:], hidden)
                logits = logits[:, -1, :] / temperature
                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, 1)
                tokens = torch.cat([tokens, next_token], dim=1)

        return tokens

# Training loop for language model
def train_lm_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    for batch in loader:
        x, y = batch  # y is x shifted by 1
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        logits, _ = model(x)
        loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.25)

        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)
```

## 4.3 Transformer-based Models (BERT, etc.)

### fastai (with blurr)

```python
from fastai.text.all import *
from blurr.text.data.all import *
from blurr.text.modeling.all import *
```

### PyTorch with HuggingFace

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import Trainer, TrainingArguments
from torch.utils.data import Dataset

class TransformerDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.encodings = tokenizer(texts, truncation=True, padding=True,
                                   max_length=max_length, return_tensors='pt')
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

# Load pretrained model
tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
model = AutoModelForSequenceClassification.from_pretrained(
    'bert-base-uncased', num_labels=2
)

# Create datasets
train_dataset = TransformerDataset(train_texts, train_labels, tokenizer)
valid_dataset = TransformerDataset(valid_texts, valid_labels, tokenizer)

# Training
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=64,
    warmup_steps=500,
    weight_decay=0.01,
    logging_dir='./logs',
    evaluation_strategy='epoch'
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=valid_dataset
)

trainer.train()

# Or manual training loop
def train_transformer(model, train_loader, optimizer, scheduler, device):
    model.train()
    for batch in train_loader:
        optimizer.zero_grad()

        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss

        loss.backward()
        optimizer.step()
        scheduler.step()
```

---

# Chapter 5: Tabular Module

## 5.1 Tabular Classification/Regression

### fastai

```python
from fastai.tabular.all import *

dls = TabularDataLoaders.from_csv(
    path/'adult.csv', path=path, y_names="salary",
    cat_names=['workclass', 'education', 'marital-status'],
    cont_names=['age', 'fnlwgt', 'education-num'],
    procs=[Categorify, FillMissing, Normalize]
)
learn = tabular_learner(dls, metrics=accuracy)
learn.fit_one_cycle(3)
```

### PyTorch Equivalent

```python
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import Dataset, DataLoader

class TabularPreprocessor:
    def __init__(self, cat_cols, cont_cols, target_col):
        self.cat_cols = cat_cols
        self.cont_cols = cont_cols
        self.target_col = target_col
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.target_encoder = LabelEncoder()

    def fit(self, df):
        # Fit categorical encoders
        for col in self.cat_cols:
            le = LabelEncoder()
            # Handle missing values
            df[col] = df[col].fillna('__missing__')
            le.fit(df[col])
            self.label_encoders[col] = le

        # Fit continuous scaler
        cont_data = df[self.cont_cols].fillna(df[self.cont_cols].median())
        self.scaler.fit(cont_data)
        self.cont_medians = df[self.cont_cols].median()

        # Fit target encoder
        self.target_encoder.fit(df[self.target_col])

        return self

    def transform(self, df):
        # Transform categorical
        cat_data = []
        for col in self.cat_cols:
            df[col] = df[col].fillna('__missing__')
            # Handle unseen categories
            df[col] = df[col].apply(
                lambda x: x if x in self.label_encoders[col].classes_ else '__missing__'
            )
            cat_data.append(self.label_encoders[col].transform(df[col]))
        cat_tensor = torch.tensor(np.column_stack(cat_data), dtype=torch.long)

        # Transform continuous
        cont_data = df[self.cont_cols].fillna(self.cont_medians)
        cont_tensor = torch.tensor(self.scaler.transform(cont_data), dtype=torch.float32)

        # Transform target
        target_tensor = torch.tensor(
            self.target_encoder.transform(df[self.target_col]), dtype=torch.long
        )

        return cat_tensor, cont_tensor, target_tensor

class TabularDataset(Dataset):
    def __init__(self, cat_tensor, cont_tensor, target_tensor):
        self.cat = cat_tensor
        self.cont = cont_tensor
        self.target = target_tensor

    def __len__(self):
        return len(self.target)

    def __getitem__(self, idx):
        return self.cat[idx], self.cont[idx], self.target[idx]

class TabularModel(nn.Module):
    def __init__(self, emb_sizes, n_cont, out_sz, layers=[200, 100],
                 emb_drop=0.1, drops=[0.1, 0.1]):
        super().__init__()

        # Embeddings for categorical variables
        self.embeds = nn.ModuleList([
            nn.Embedding(ni, nf) for ni, nf in emb_sizes
        ])
        self.emb_drop = nn.Dropout(emb_drop)

        # Calculate total embedding size
        n_emb = sum(e.embedding_dim for e in self.embeds)

        # Batch norm for continuous
        self.bn_cont = nn.BatchNorm1d(n_cont)

        # Layers
        sizes = [n_emb + n_cont] + layers + [out_sz]
        self.layers = nn.ModuleList()
        for i in range(len(sizes) - 1):
            self.layers.append(nn.Linear(sizes[i], sizes[i+1]))
            if i < len(sizes) - 2:  # No activation/dropout on last layer
                self.layers.append(nn.ReLU())
                self.layers.append(nn.BatchNorm1d(sizes[i+1]))
                self.layers.append(nn.Dropout(drops[min(i, len(drops)-1)]))

    def forward(self, x_cat, x_cont):
        # Embeddings
        embeddings = [e(x_cat[:, i]) for i, e in enumerate(self.embeds)]
        x_emb = torch.cat(embeddings, dim=1)
        x_emb = self.emb_drop(x_emb)

        # Continuous
        x_cont = self.bn_cont(x_cont)

        # Concatenate
        x = torch.cat([x_emb, x_cont], dim=1)

        # Forward through layers
        for layer in self.layers:
            x = layer(x)

        return x

def get_emb_size(n_cat):
    """Rule of thumb for embedding size (from fastai)"""
    return min(600, round(1.6 * n_cat ** 0.56))

# Usage
df = pd.read_csv('data.csv')
cat_cols = ['workclass', 'education', 'marital-status']
cont_cols = ['age', 'fnlwgt', 'education-num']

preprocessor = TabularPreprocessor(cat_cols, cont_cols, 'salary')
preprocessor.fit(df)
cat_tensor, cont_tensor, target_tensor = preprocessor.transform(df)

# Calculate embedding sizes
emb_sizes = [(len(preprocessor.label_encoders[col].classes_),
              get_emb_size(len(preprocessor.label_encoders[col].classes_)))
             for col in cat_cols]

dataset = TabularDataset(cat_tensor, cont_tensor, target_tensor)
loader = DataLoader(dataset, batch_size=64, shuffle=True)

model = TabularModel(
    emb_sizes=emb_sizes,
    n_cont=len(cont_cols),
    out_sz=2,
    layers=[200, 100]
)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-5)

# Training
for epoch in range(3):
    model.train()
    for cat, cont, target in loader:
        optimizer.zero_grad()
        output = model(cat, cont)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
```

## 5.2 Feature Engineering

### fastai Transforms

```python
procs = [Categorify, FillMissing, Normalize]
```

### PyTorch/Sklearn Equivalent

```python
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
import pandas as pd
import numpy as np

class TabularTransforms:
    def __init__(self):
        self.cat_encoders = {}
        self.imputers = {}
        self.scaler = StandardScaler()

    def fit_transform_categorical(self, df, cat_cols):
        """Categorify equivalent"""
        result = pd.DataFrame()
        for col in cat_cols:
            le = LabelEncoder()
            # Add category for missing
            values = df[col].fillna('__NA__').astype(str)
            result[col] = le.fit_transform(values)
            self.cat_encoders[col] = le
        return result

    def fit_transform_continuous(self, df, cont_cols):
        """FillMissing + Normalize equivalent"""
        result = pd.DataFrame()

        # Fill missing
        for col in cont_cols:
            imputer = SimpleImputer(strategy='median')
            values = imputer.fit_transform(df[[col]])
            result[col] = values.flatten()
            # Add indicator column for missing
            result[f'{col}_na'] = df[col].isna().astype(int)
            self.imputers[col] = imputer

        # Normalize
        cont_values = result[[c for c in result.columns if not c.endswith('_na')]]
        normalized = self.scaler.fit_transform(cont_values)
        for i, col in enumerate(cont_cols):
            result[col] = normalized[:, i]

        return result

    def transform(self, df, cat_cols, cont_cols):
        """Transform new data"""
        cat_result = pd.DataFrame()
        for col in cat_cols:
            values = df[col].fillna('__NA__').astype(str)
            # Handle unseen categories
            le = self.cat_encoders[col]
            values = values.apply(lambda x: x if x in le.classes_ else '__NA__')
            cat_result[col] = le.transform(values)

        cont_result = pd.DataFrame()
        for col in cont_cols:
            values = self.imputers[col].transform(df[[col]])
            cont_result[col] = values.flatten()
            cont_result[f'{col}_na'] = df[col].isna().astype(int)

        cont_values = cont_result[[c for c in cont_result.columns if not c.endswith('_na')]]
        normalized = self.scaler.transform(cont_values)
        for i, col in enumerate(cont_cols):
            cont_result[col] = normalized[:, i]

        return cat_result, cont_result
```

---

# Chapter 6: Collaborative Filtering Module

## 6.1 Matrix Factorization

### fastai

```python
from fastai.collab import *

dls = CollabDataLoaders.from_csv(path/'ratings.csv')
learn = collab_learner(dls, n_factors=50, y_range=(0, 5.5))
learn.fit_one_cycle(5, 5e-3)
```

### PyTorch Equivalent

```python
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

class RatingsDataset(Dataset):
    def __init__(self, users, items, ratings):
        self.users = torch.tensor(users, dtype=torch.long)
        self.items = torch.tensor(items, dtype=torch.long)
        self.ratings = torch.tensor(ratings, dtype=torch.float32)

    def __len__(self):
        return len(self.ratings)

    def __getitem__(self, idx):
        return self.users[idx], self.items[idx], self.ratings[idx]

class DotProductModel(nn.Module):
    """Basic dot product collaborative filtering"""
    def __init__(self, n_users, n_items, n_factors=50, y_range=(0, 5)):
        super().__init__()
        self.y_range = y_range

        # User embeddings
        self.user_factors = nn.Embedding(n_users, n_factors)
        self.user_bias = nn.Embedding(n_users, 1)

        # Item embeddings
        self.item_factors = nn.Embedding(n_items, n_factors)
        self.item_bias = nn.Embedding(n_items, 1)

        # Initialize with small random values
        nn.init.normal_(self.user_factors.weight, 0, 0.01)
        nn.init.normal_(self.item_factors.weight, 0, 0.01)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, users, items):
        # Dot product of user and item factors
        dot = (self.user_factors(users) * self.item_factors(items)).sum(dim=1)

        # Add biases
        pred = dot + self.user_bias(users).squeeze() + self.item_bias(items).squeeze()

        # Sigmoid to constrain to y_range
        pred = torch.sigmoid(pred) * (self.y_range[1] - self.y_range[0]) + self.y_range[0]

        return pred

class NeuralCollabFilter(nn.Module):
    """Neural collaborative filtering with MLP"""
    def __init__(self, n_users, n_items, n_factors=50, layers=[100, 50], y_range=(0, 5)):
        super().__init__()
        self.y_range = y_range

        # Embeddings
        self.user_emb = nn.Embedding(n_users, n_factors)
        self.item_emb = nn.Embedding(n_items, n_factors)

        # MLP layers
        sizes = [n_factors * 2] + layers + [1]
        self.layers = nn.ModuleList()
        for i in range(len(sizes) - 1):
            self.layers.append(nn.Linear(sizes[i], sizes[i+1]))
            if i < len(sizes) - 2:
                self.layers.append(nn.ReLU())
                self.layers.append(nn.Dropout(0.2))

    def forward(self, users, items):
        user_emb = self.user_emb(users)
        item_emb = self.item_emb(items)

        x = torch.cat([user_emb, item_emb], dim=1)

        for layer in self.layers:
            x = layer(x)

        pred = torch.sigmoid(x.squeeze()) * (self.y_range[1] - self.y_range[0]) + self.y_range[0]
        return pred

# Training
def train_collab(model, train_loader, optimizer, device, epochs=5):
    criterion = nn.MSELoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for users, items, ratings in train_loader:
            users = users.to(device)
            items = items.to(device)
            ratings = ratings.to(device)

            optimizer.zero_grad()
            pred = model(users, items)
            loss = criterion(pred, ratings)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}: Loss = {total_loss/len(train_loader):.4f}")

# Get recommendations
def get_recommendations(model, user_id, all_items, top_k=10, device='cpu'):
    model.eval()
    with torch.no_grad():
        users = torch.full((len(all_items),), user_id, dtype=torch.long).to(device)
        items = torch.tensor(all_items, dtype=torch.long).to(device)
        scores = model(users, items)
        top_indices = scores.argsort(descending=True)[:top_k]
        return [all_items[i] for i in top_indices.cpu()]
```

---

# Chapter 7: Callbacks

## 7.1 Callback System

### fastai

```python
class MyCallback(Callback):
    def before_fit(self): pass
    def before_epoch(self): pass
    def before_batch(self): pass
    def after_pred(self): pass
    def after_loss(self): pass
    def after_backward(self): pass
    def after_step(self): pass
    def after_batch(self): pass
    def after_epoch(self): pass
    def after_fit(self): pass
```

### PyTorch Equivalent

```python
class Callback:
    """Base callback class"""
    def set_trainer(self, trainer):
        self.trainer = trainer

    def on_fit_start(self): pass
    def on_fit_end(self): pass
    def on_epoch_start(self): pass
    def on_epoch_end(self): pass
    def on_batch_start(self): pass
    def on_batch_end(self): pass
    def on_loss_calculated(self): pass
    def on_backward_end(self): pass
    def on_step_end(self): pass

class CallbackHandler:
    def __init__(self, callbacks):
        self.callbacks = callbacks

    def set_trainer(self, trainer):
        for cb in self.callbacks:
            cb.set_trainer(trainer)

    def __call__(self, event_name):
        for cb in self.callbacks:
            getattr(cb, event_name, lambda: None)()

class Trainer:
    def __init__(self, model, train_loader, valid_loader, loss_fn, optimizer,
                 callbacks=None, device='cuda'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.device = device

        self.callbacks = CallbackHandler(callbacks or [])
        self.callbacks.set_trainer(self)

        # State variables accessible to callbacks
        self.epoch = 0
        self.batch = None
        self.loss = None
        self.pred = None

    def fit(self, epochs):
        self.callbacks('on_fit_start')

        for epoch in range(epochs):
            self.epoch = epoch
            self.callbacks('on_epoch_start')

            # Training
            self.model.train()
            for batch in self.train_loader:
                self.batch = batch
                self.callbacks('on_batch_start')

                x, y = batch[0].to(self.device), batch[1].to(self.device)

                self.optimizer.zero_grad()
                self.pred = self.model(x)
                self.loss = self.loss_fn(self.pred, y)
                self.callbacks('on_loss_calculated')

                self.loss.backward()
                self.callbacks('on_backward_end')

                self.optimizer.step()
                self.callbacks('on_step_end')

                self.callbacks('on_batch_end')

            self.callbacks('on_epoch_end')

        self.callbacks('on_fit_end')
```

## 7.2 Common Callbacks

### Early Stopping

```python
class EarlyStoppingCallback(Callback):
    def __init__(self, patience=3, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.counter = 0
        self.best_weights = None

    def on_epoch_end(self):
        val_loss = self.trainer.validate()

        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_weights = self.trainer.model.state_dict().copy()
        else:
            self.counter += 1
            if self.counter >= self.patience:
                print(f"Early stopping at epoch {self.trainer.epoch}")
                self.trainer.model.load_state_dict(self.best_weights)
                raise StopIteration
```

### Model Checkpoint

```python
class ModelCheckpointCallback(Callback):
    def __init__(self, filepath='model_best.pt', monitor='val_loss'):
        self.filepath = filepath
        self.monitor = monitor
        self.best_value = float('inf')

    def on_epoch_end(self):
        current = self.trainer.validate()

        if current < self.best_value:
            self.best_value = current
            torch.save({
                'epoch': self.trainer.epoch,
                'model_state_dict': self.trainer.model.state_dict(),
                'optimizer_state_dict': self.trainer.optimizer.state_dict(),
                'loss': current,
            }, self.filepath)
            print(f"Model saved to {self.filepath}")
```

### Gradient Clipping

```python
class GradientClipCallback(Callback):
    def __init__(self, max_norm=1.0):
        self.max_norm = max_norm

    def on_backward_end(self):
        torch.nn.utils.clip_grad_norm_(
            self.trainer.model.parameters(),
            self.max_norm
        )
```

### Learning Rate Logging

```python
class LRRecorderCallback(Callback):
    def __init__(self):
        self.lrs = []
        self.losses = []

    def on_batch_end(self):
        lr = self.trainer.optimizer.param_groups[0]['lr']
        self.lrs.append(lr)
        self.losses.append(self.trainer.loss.item())

    def plot(self):
        import matplotlib.pyplot as plt
        plt.plot(self.lrs, self.losses)
        plt.xscale('log')
        plt.xlabel('Learning Rate')
        plt.ylabel('Loss')
        plt.show()
```

### Mixed Precision Training

```python
class MixedPrecisionCallback(Callback):
    def __init__(self):
        self.scaler = torch.cuda.amp.GradScaler()

    def on_fit_start(self):
        # Wrap model forward pass
        self._original_forward = self.trainer.model.forward

    def on_batch_start(self):
        # Forward pass in mixed precision
        pass  # Handled in custom training loop

# Usage with mixed precision
def train_mixed_precision(model, loader, loss_fn, optimizer, device):
    scaler = torch.cuda.amp.GradScaler()

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()

        # Forward pass in float16
        with torch.cuda.amp.autocast():
            pred = model(x)
            loss = loss_fn(pred, y)

        # Backward pass with scaled loss
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
```

---

# Chapter 8: Data Loading

## 8.1 DataBlock API

### fastai

```python
dblock = DataBlock(
    blocks=(ImageBlock, CategoryBlock),
    get_items=get_image_files,
    splitter=RandomSplitter(valid_pct=0.2),
    get_y=parent_label,
    item_tfms=Resize(224),
    batch_tfms=aug_transforms()
)
dls = dblock.dataloaders(path)
```

### PyTorch Equivalent

```python
from torch.utils.data import Dataset, DataLoader, random_split
from pathlib import Path
from PIL import Image
import os

class FlexibleDataset(Dataset):
    """Flexible dataset similar to DataBlock concept"""

    def __init__(self, items, get_x, get_y, transform=None):
        self.items = items
        self.get_x = get_x
        self.get_y = get_y
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        x = self.get_x(item)
        y = self.get_y(item)

        if self.transform:
            x = self.transform(x)

        return x, y

class DataLoaderBuilder:
    """Builder pattern for creating dataloaders (DataBlock equivalent)"""

    def __init__(self):
        self.get_items = None
        self.get_x = lambda x: x
        self.get_y = None
        self.splitter = None
        self.train_transform = None
        self.valid_transform = None

    def set_get_items(self, func):
        self.get_items = func
        return self

    def set_get_x(self, func):
        self.get_x = func
        return self

    def set_get_y(self, func):
        self.get_y = func
        return self

    def set_splitter(self, valid_pct=0.2):
        self.valid_pct = valid_pct
        return self

    def set_transforms(self, train_tfm, valid_tfm):
        self.train_transform = train_tfm
        self.valid_transform = valid_tfm
        return self

    def build(self, source, batch_size=64):
        items = self.get_items(source)

        # Split
        n_valid = int(len(items) * self.valid_pct)
        n_train = len(items) - n_valid

        import random
        random.shuffle(items)
        train_items = items[:n_train]
        valid_items = items[n_train:]

        # Create datasets
        train_ds = FlexibleDataset(
            train_items, self.get_x, self.get_y, self.train_transform
        )
        valid_ds = FlexibleDataset(
            valid_items, self.get_x, self.get_y, self.valid_transform
        )

        # Create dataloaders
        train_dl = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, num_workers=4
        )
        valid_dl = DataLoader(
            valid_ds, batch_size=batch_size, shuffle=False, num_workers=4
        )

        return train_dl, valid_dl

# Usage example (image classification)
def get_image_files(path):
    return list(Path(path).glob('**/*.jpg')) + list(Path(path).glob('**/*.png'))

def parent_label(path):
    return path.parent.name

def load_image(path):
    return Image.open(path).convert('RGB')

builder = DataLoaderBuilder()
train_dl, valid_dl = (builder
    .set_get_items(get_image_files)
    .set_get_x(load_image)
    .set_get_y(parent_label)
    .set_splitter(valid_pct=0.2)
    .set_transforms(train_transforms, valid_transforms)
    .build('path/to/images', batch_size=64))
```

## 8.2 Custom Samplers

```python
from torch.utils.data import Sampler
import numpy as np

class SortedSampler(Sampler):
    """Sort samples by length (useful for NLP)"""

    def __init__(self, data_source, key):
        self.data_source = data_source
        self.key = key
        self.sorted_indices = np.argsort([key(data_source[i]) for i in range(len(data_source))])

    def __iter__(self):
        return iter(self.sorted_indices)

    def __len__(self):
        return len(self.data_source)

class BucketSampler(Sampler):
    """Bucket samples by length for efficient batching"""

    def __init__(self, data_source, key, bucket_size=100, batch_size=32):
        self.data_source = data_source
        self.key = key
        self.bucket_size = bucket_size
        self.batch_size = batch_size

    def __iter__(self):
        indices = list(range(len(self.data_source)))
        np.random.shuffle(indices)

        # Create buckets
        buckets = [indices[i:i+self.bucket_size]
                  for i in range(0, len(indices), self.bucket_size)]

        # Sort within buckets
        for bucket in buckets:
            bucket.sort(key=lambda i: self.key(self.data_source[i]))

        # Yield batches
        for bucket in buckets:
            for i in range(0, len(bucket), self.batch_size):
                yield bucket[i:i+self.batch_size]

    def __len__(self):
        return (len(self.data_source) + self.batch_size - 1) // self.batch_size
```

---

# Chapter 9: Optimizers, Losses & Metrics

## 9.1 Optimizers

### fastai Optimizers

```python
# fit_one_cycle uses AdamW with weight decay
learn.fit_one_cycle(5, 1e-3, wd=0.01)

# Discriminative learning rates
learn.fit_one_cycle(5, slice(1e-5, 1e-3))
```

### PyTorch Equivalent

```python
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR, CosineAnnealingWarmRestarts

# AdamW optimizer
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

# OneCycleLR scheduler
scheduler = OneCycleLR(
    optimizer,
    max_lr=1e-3,
    epochs=5,
    steps_per_epoch=len(train_loader),
    pct_start=0.3,  # Percentage of training for warmup
    anneal_strategy='cos',
    div_factor=25,  # Initial lr = max_lr / div_factor
    final_div_factor=1e4  # Final lr = max_lr / final_div_factor
)

# Discriminative learning rates
def get_optimizer_with_layer_lrs(model, base_lr=1e-3, lr_mult=0.1):
    """Different learning rates for different layers"""
    params = []
    layers = list(model.children())

    for i, layer in enumerate(layers):
        lr = base_lr * (lr_mult ** (len(layers) - 1 - i))
        params.append({'params': layer.parameters(), 'lr': lr})

    return optim.AdamW(params, weight_decay=0.01)

# LARS optimizer (for large batch training)
class LARS(optim.Optimizer):
    def __init__(self, params, lr=1.0, momentum=0.9, weight_decay=0.0001,
                 trust_coefficient=0.001):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay,
                       trust_coefficient=trust_coefficient)
        super().__init__(params, defaults)

    def step(self):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad.data
                if group['weight_decay'] != 0:
                    grad = grad.add(p.data, alpha=group['weight_decay'])

                # LARS scaling
                p_norm = p.data.norm()
                g_norm = grad.norm()

                if p_norm > 0 and g_norm > 0:
                    local_lr = group['trust_coefficient'] * p_norm / g_norm
                else:
                    local_lr = 1.0

                # Momentum
                if 'momentum_buffer' not in self.state[p]:
                    buf = self.state[p]['momentum_buffer'] = torch.clone(grad).detach()
                else:
                    buf = self.state[p]['momentum_buffer']
                    buf.mul_(group['momentum']).add_(grad)

                p.data.add_(buf, alpha=-group['lr'] * local_lr)
```

## 9.2 Loss Functions

### fastai Losses

```python
# Label smoothing cross entropy
LabelSmoothingCrossEntropy()

# Focal loss for imbalanced data
FocalLoss()
```

### PyTorch Equivalent

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred, target):
        n_classes = pred.size(-1)
        log_probs = F.log_softmax(pred, dim=-1)

        # One-hot with smoothing
        targets = torch.zeros_like(log_probs).scatter_(
            -1, target.unsqueeze(-1), 1
        )
        targets = targets * (1 - self.smoothing) + self.smoothing / n_classes

        loss = (-targets * log_probs).sum(dim=-1).mean()
        return loss

class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()

class DiceLoss(nn.Module):
    """For segmentation"""
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.sigmoid(pred)

        pred_flat = pred.view(-1)
        target_flat = target.view(-1)

        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()

        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice

class CombinedLoss(nn.Module):
    """Combine multiple losses"""
    def __init__(self, losses, weights=None):
        super().__init__()
        self.losses = losses
        self.weights = weights or [1.0] * len(losses)

    def forward(self, pred, target):
        total_loss = 0
        for loss_fn, weight in zip(self.losses, self.weights):
            total_loss += weight * loss_fn(pred, target)
        return total_loss
```

## 9.3 Metrics

### fastai Metrics

```python
metrics=[accuracy, error_rate, F1Score(), Precision(), Recall()]
```

### PyTorch Equivalent

```python
import torch
from collections import defaultdict

class MetricTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.correct = 0
        self.total = 0
        self.loss_sum = 0
        self.predictions = []
        self.targets = []

    def update(self, pred, target, loss=None):
        self.predictions.extend(pred.argmax(dim=1).cpu().numpy())
        self.targets.extend(target.cpu().numpy())
        self.correct += (pred.argmax(dim=1) == target).sum().item()
        self.total += target.size(0)
        if loss is not None:
            self.loss_sum += loss.item() * target.size(0)

    def accuracy(self):
        return self.correct / self.total if self.total > 0 else 0

    def error_rate(self):
        return 1 - self.accuracy()

    def average_loss(self):
        return self.loss_sum / self.total if self.total > 0 else 0

    def precision_recall_f1(self, average='macro'):
        from sklearn.metrics import precision_recall_fscore_support
        p, r, f1, _ = precision_recall_fscore_support(
            self.targets, self.predictions, average=average, zero_division=0
        )
        return {'precision': p, 'recall': r, 'f1': f1}

    def confusion_matrix(self):
        from sklearn.metrics import confusion_matrix
        return confusion_matrix(self.targets, self.predictions)

def accuracy(pred, target):
    return (pred.argmax(dim=1) == target).float().mean().item()

def top_k_accuracy(pred, target, k=5):
    _, top_k_pred = pred.topk(k, dim=1)
    correct = top_k_pred.eq(target.view(-1, 1).expand_as(top_k_pred))
    return correct.any(dim=1).float().mean().item()

def mse(pred, target):
    return F.mse_loss(pred, target).item()

def mae(pred, target):
    return F.l1_loss(pred, target).item()

# Using torchmetrics (recommended)
from torchmetrics import Accuracy, Precision, Recall, F1Score

accuracy_metric = Accuracy(task='multiclass', num_classes=10)
precision_metric = Precision(task='multiclass', num_classes=10, average='macro')
recall_metric = Recall(task='multiclass', num_classes=10, average='macro')
f1_metric = F1Score(task='multiclass', num_classes=10, average='macro')

# Update during training
accuracy_metric.update(preds, target)
precision_metric.update(preds, target)

# Compute at epoch end
print(f"Accuracy: {accuracy_metric.compute()}")
print(f"Precision: {precision_metric.compute()}")

# Reset for next epoch
accuracy_metric.reset()
```

---

# Chapter 10: Complete Examples

## 10.1 Complete Image Classification Pipeline

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
from torch.optim.lr_scheduler import OneCycleLR
import matplotlib.pyplot as plt

# Configuration
config = {
    'data_path': 'path/to/images',
    'batch_size': 64,
    'epochs': 10,
    'max_lr': 1e-3,
    'weight_decay': 0.01,
    'image_size': 224,
    'valid_pct': 0.2,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu'
}

# Transforms
train_transforms = transforms.Compose([
    transforms.Resize((config['image_size'], config['image_size'])),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

valid_transforms = transforms.Compose([
    transforms.Resize((config['image_size'], config['image_size'])),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load data
full_dataset = datasets.ImageFolder(config['data_path'])
n_valid = int(len(full_dataset) * config['valid_pct'])
n_train = len(full_dataset) - n_valid

train_dataset, valid_dataset = random_split(full_dataset, [n_train, n_valid])

# Apply transforms
class TransformDataset:
    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        return self.transform(img), label

train_dataset = TransformDataset(train_dataset, train_transforms)
valid_dataset = TransformDataset(valid_dataset, valid_transforms)

train_loader = DataLoader(train_dataset, config['batch_size'], shuffle=True, num_workers=4)
valid_loader = DataLoader(valid_dataset, config['batch_size'], shuffle=False, num_workers=4)

# Model
num_classes = len(full_dataset.classes)
model = models.resnet34(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(config['device'])

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=config['max_lr'],
                        weight_decay=config['weight_decay'])
scheduler = OneCycleLR(optimizer, max_lr=config['max_lr'],
                       epochs=config['epochs'], steps_per_epoch=len(train_loader))

# Training loop
def train_epoch(model, loader, criterion, optimizer, scheduler, device):
    model.train()
    total_loss, correct, total = 0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / len(loader), correct / total

def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / len(loader), correct / total

# Train
history = {'train_loss': [], 'train_acc': [], 'valid_loss': [], 'valid_acc': []}

for epoch in range(config['epochs']):
    train_loss, train_acc = train_epoch(
        model, train_loader, criterion, optimizer, scheduler, config['device']
    )
    valid_loss, valid_acc = validate(model, valid_loader, criterion, config['device'])

    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['valid_loss'].append(valid_loss)
    history['valid_acc'].append(valid_acc)

    print(f"Epoch {epoch+1}/{config['epochs']}: "
          f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
          f"valid_loss={valid_loss:.4f}, valid_acc={valid_acc:.4f}")

# Save model
torch.save(model.state_dict(), 'model.pt')

# Plot training history
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history['train_loss'], label='Train')
axes[0].plot(history['valid_loss'], label='Valid')
axes[0].set_title('Loss')
axes[0].legend()

axes[1].plot(history['train_acc'], label='Train')
axes[1].plot(history['valid_acc'], label='Valid')
axes[1].set_title('Accuracy')
axes[1].legend()
plt.show()
```

## 10.2 Complete Text Classification Pipeline

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from collections import Counter
import re

# Configuration
config = {
    'vocab_size': 30000,
    'embed_dim': 300,
    'hidden_dim': 256,
    'num_layers': 2,
    'num_classes': 2,
    'batch_size': 64,
    'epochs': 5,
    'max_lr': 1e-3,
    'max_len': 200,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu'
}

# Vocabulary
class Vocab:
    def __init__(self, max_size=30000, min_freq=2):
        self.max_size = max_size
        self.min_freq = min_freq
        self.word2idx = {'<pad>': 0, '<unk>': 1}
        self.idx2word = {0: '<pad>', 1: '<unk>'}

    def tokenize(self, text):
        return re.sub(r'[^a-zA-Z\s]', '', text.lower()).split()

    def build(self, texts):
        counter = Counter()
        for text in texts:
            counter.update(self.tokenize(text))

        for word, freq in counter.most_common(self.max_size - 2):
            if freq < self.min_freq:
                break
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word

    def encode(self, text, max_len=None):
        tokens = self.tokenize(text)
        if max_len:
            tokens = tokens[:max_len]
        return [self.word2idx.get(t, 1) for t in tokens]

    def __len__(self):
        return len(self.word2idx)

# Dataset
class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoded = self.vocab.encode(self.texts[idx], self.max_len)
        return torch.tensor(encoded), torch.tensor(self.labels[idx])

def collate_fn(batch):
    texts, labels = zip(*batch)
    lengths = torch.tensor([len(t) for t in texts])
    padded = pad_sequence(texts, batch_first=True, padding_value=0)
    return padded, torch.stack(labels), lengths

# Model
class TextClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, num_classes, dropout=0.3):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers,
                           batch_first=True, dropout=dropout, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x, lengths):
        embedded = self.embedding(x)

        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)

        # Concatenate final forward and backward hidden states
        hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        hidden = self.dropout(hidden)

        return self.fc(hidden)

# Build vocab and create dataloaders
vocab = Vocab(config['vocab_size'])
vocab.build(train_texts)  # Assuming train_texts is your training data

train_dataset = TextDataset(train_texts, train_labels, vocab, config['max_len'])
valid_dataset = TextDataset(valid_texts, valid_labels, vocab, config['max_len'])

train_loader = DataLoader(train_dataset, config['batch_size'], shuffle=True, collate_fn=collate_fn)
valid_loader = DataLoader(valid_dataset, config['batch_size'], shuffle=False, collate_fn=collate_fn)

# Model, loss, optimizer
model = TextClassifier(
    len(vocab), config['embed_dim'], config['hidden_dim'],
    config['num_layers'], config['num_classes']
).to(config['device'])

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=config['max_lr'])
scheduler = optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=config['max_lr'],
    epochs=config['epochs'], steps_per_epoch=len(train_loader)
)

# Training
for epoch in range(config['epochs']):
    model.train()
    total_loss, correct, total = 0, 0, 0

    for texts, labels, lengths in train_loader:
        texts = texts.to(config['device'])
        labels = labels.to(config['device'])

        optimizer.zero_grad()
        outputs = model(texts, lengths)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

    # Validation
    model.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for texts, labels, lengths in valid_loader:
            texts = texts.to(config['device'])
            labels = labels.to(config['device'])
            outputs = model(texts, lengths)
            val_correct += (outputs.argmax(1) == labels).sum().item()
            val_total += labels.size(0)

    print(f"Epoch {epoch+1}: loss={total_loss/len(train_loader):.4f}, "
          f"train_acc={correct/total:.4f}, valid_acc={val_correct/val_total:.4f}")
```

---

# Appendix: Quick Reference

## fastai to PyTorch Cheat Sheet

| fastai | PyTorch |
|--------|---------|
| `cnn_learner(dls, resnet34)` | `models.resnet34(pretrained=True)` |
| `fit_one_cycle(n, lr)` | `OneCycleLR` scheduler |
| `lr_find()` | Manual LR range test |
| `fine_tune(n)` | Freeze → train → unfreeze → train |
| `ImageDataLoaders.from_folder()` | `datasets.ImageFolder` + `DataLoader` |
| `TextDataLoaders.from_folder()` | Custom `Dataset` + tokenizer |
| `TabularDataLoaders.from_csv()` | pandas + sklearn preprocessing |
| `Learner.predict()` | `model.eval()` + `torch.no_grad()` |
| `Learner.export()` | `torch.save(model.state_dict())` |
| `load_learner()` | `model.load_state_dict(torch.load())` |

## Common Import Patterns

```python
# PyTorch core
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split

# Computer vision
from torchvision import datasets, transforms, models

# NLP (with HuggingFace)
from transformers import AutoTokenizer, AutoModel

# Metrics
from torchmetrics import Accuracy, Precision, Recall, F1Score

# Utilities
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
```

---

*This guide covers the main fastai components and their PyTorch equivalents. For specific use cases, refer to the relevant chapter.*
