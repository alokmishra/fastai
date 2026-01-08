"""
Data module - Data loading utilities and DataBlock equivalent
PyTorch equivalent of fastai's data loading functionality
"""

import torch
from torch.utils.data import Dataset, DataLoader, random_split, Sampler
from typing import List, Tuple, Optional, Callable, Any, Union
from pathlib import Path
import numpy as np
import random
from collections import defaultdict


# ============================================================================
# Flexible Dataset (DataBlock equivalent)
# ============================================================================

class FlexibleDataset(Dataset):
    """
    Flexible dataset that can handle any data type.
    Similar to fastai's DataBlock concept.
    """

    def __init__(
        self,
        items: List[Any],
        get_x: Callable,
        get_y: Callable,
        x_transform: Optional[Callable] = None,
        y_transform: Optional[Callable] = None
    ):
        self.items = items
        self.get_x = get_x
        self.get_y = get_y
        self.x_transform = x_transform
        self.y_transform = y_transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]

        x = self.get_x(item)
        y = self.get_y(item)

        if self.x_transform:
            x = self.x_transform(x)
        if self.y_transform:
            y = self.y_transform(y)

        return x, y


class DataBlock:
    """
    DataBlock API for creating dataloaders.
    PyTorch equivalent of fastai's DataBlock.
    """

    def __init__(
        self,
        get_items: Callable = None,
        get_x: Callable = lambda x: x,
        get_y: Callable = None,
        splitter: Callable = None,
        x_transform: Callable = None,
        y_transform: Callable = None,
        train_transform: Callable = None,
        valid_transform: Callable = None
    ):
        self.get_items = get_items
        self.get_x = get_x
        self.get_y = get_y
        self.splitter = splitter or RandomSplitter(valid_pct=0.2)
        self.x_transform = x_transform
        self.y_transform = y_transform
        self.train_transform = train_transform
        self.valid_transform = valid_transform

    def dataloaders(
        self,
        source: Any,
        batch_size: int = 64,
        num_workers: int = 0,
        shuffle_train: bool = True
    ) -> Tuple[DataLoader, DataLoader]:
        """
        Create train and validation dataloaders.

        Returns:
            Tuple of (train_loader, valid_loader)
        """
        # Get all items
        items = self.get_items(source) if self.get_items else list(source)

        # Split
        train_items, valid_items = self.splitter(items)

        # Create datasets
        train_dataset = FlexibleDataset(
            train_items,
            self.get_x,
            self.get_y,
            self.train_transform or self.x_transform,
            self.y_transform
        )

        valid_dataset = FlexibleDataset(
            valid_items,
            self.get_x,
            self.get_y,
            self.valid_transform or self.x_transform,
            self.y_transform
        )

        # Create dataloaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=shuffle_train,
            num_workers=num_workers
        )

        valid_loader = DataLoader(
            valid_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers
        )

        return train_loader, valid_loader


# ============================================================================
# Splitters
# ============================================================================

class RandomSplitter:
    """Random train/valid split"""

    def __init__(self, valid_pct: float = 0.2, seed: int = None):
        self.valid_pct = valid_pct
        self.seed = seed

    def __call__(self, items: List) -> Tuple[List, List]:
        if self.seed is not None:
            random.seed(self.seed)

        items = list(items)
        random.shuffle(items)

        n_valid = int(len(items) * self.valid_pct)
        return items[n_valid:], items[:n_valid]


class IndexSplitter:
    """Split by indices"""

    def __init__(self, valid_idx: List[int]):
        self.valid_idx = set(valid_idx)

    def __call__(self, items: List) -> Tuple[List, List]:
        train = [item for i, item in enumerate(items) if i not in self.valid_idx]
        valid = [item for i, item in enumerate(items) if i in self.valid_idx]
        return train, valid


class FolderSplitter:
    """Split by folder name (for image datasets)"""

    def __init__(self, valid_folder: str = 'valid'):
        self.valid_folder = valid_folder

    def __call__(self, items: List[Path]) -> Tuple[List, List]:
        train = [p for p in items if self.valid_folder not in p.parts]
        valid = [p for p in items if self.valid_folder in p.parts]
        return train, valid


class GrandparentSplitter:
    """Split based on grandparent folder"""

    def __init__(self, train_name: str = 'train', valid_name: str = 'valid'):
        self.train_name = train_name
        self.valid_name = valid_name

    def __call__(self, items: List[Path]) -> Tuple[List, List]:
        train = [p for p in items if p.parent.parent.name == self.train_name]
        valid = [p for p in items if p.parent.parent.name == self.valid_name]
        return train, valid


class ColSplitter:
    """Split based on DataFrame column"""

    def __init__(self, col: str = 'is_valid'):
        self.col = col

    def __call__(self, df) -> Tuple:
        train_mask = ~df[self.col]
        valid_mask = df[self.col]
        return df[train_mask], df[valid_mask]


# ============================================================================
# Samplers
# ============================================================================

class SortedSampler(Sampler):
    """
    Sample in sorted order by key.
    Useful for NLP to minimize padding.
    """

    def __init__(self, data_source: Dataset, key: Callable):
        self.data_source = data_source
        self.key = key
        self.sorted_indices = np.argsort([key(data_source[i]) for i in range(len(data_source))])

    def __iter__(self):
        return iter(self.sorted_indices)

    def __len__(self):
        return len(self.data_source)


class SortishSampler(Sampler):
    """
    Sort-ish sampler for NLP.
    Roughly sorts by length with some randomness.
    """

    def __init__(self, data_source: Dataset, key: Callable, bucket_size: int = 50):
        self.data_source = data_source
        self.key = key
        self.bucket_size = bucket_size

    def __iter__(self):
        indices = list(range(len(self.data_source)))
        random.shuffle(indices)

        # Create buckets
        for i in range(0, len(indices), self.bucket_size):
            bucket = indices[i:i + self.bucket_size]
            bucket.sort(key=lambda idx: self.key(self.data_source[idx]))
            yield from bucket

    def __len__(self):
        return len(self.data_source)


class BalancedSampler(Sampler):
    """
    Balanced sampler for imbalanced classification.
    Ensures equal representation of each class.
    """

    def __init__(self, dataset: Dataset, labels: List[int]):
        self.dataset = dataset
        self.labels = np.array(labels)

        # Group indices by label
        self.indices_by_label = defaultdict(list)
        for idx, label in enumerate(labels):
            self.indices_by_label[label].append(idx)

        self.n_classes = len(self.indices_by_label)
        self.samples_per_class = max(len(v) for v in self.indices_by_label.values())

    def __iter__(self):
        indices = []

        for label in self.indices_by_label:
            label_indices = self.indices_by_label[label].copy()
            # Oversample if needed
            while len(label_indices) < self.samples_per_class:
                label_indices.extend(self.indices_by_label[label])
            indices.extend(label_indices[:self.samples_per_class])

        random.shuffle(indices)
        return iter(indices)

    def __len__(self):
        return self.samples_per_class * self.n_classes


# ============================================================================
# Data Utilities
# ============================================================================

def get_files(
    path: Union[str, Path],
    extensions: List[str] = None,
    recursive: bool = True
) -> List[Path]:
    """Get all files with given extensions from path"""
    path = Path(path)

    if extensions:
        extensions = [e.lower() for e in extensions]

    files = []
    pattern = '**/*' if recursive else '*'

    for p in path.glob(pattern):
        if p.is_file():
            if extensions is None or p.suffix.lower() in extensions:
                files.append(p)

    return sorted(files)


def parent_label(path: Path) -> str:
    """Get parent folder name as label"""
    return path.parent.name


def grandparent_label(path: Path) -> str:
    """Get grandparent folder name as label"""
    return path.parent.parent.name


class LabelEncoder:
    """Encode string labels to integers"""

    def __init__(self):
        self.label2idx = {}
        self.idx2label = {}

    def fit(self, labels: List[str]):
        unique = sorted(set(labels))
        self.label2idx = {l: i for i, l in enumerate(unique)}
        self.idx2label = {i: l for l, i in self.label2idx.items()}
        return self

    def encode(self, label: str) -> int:
        return self.label2idx.get(label, -1)

    def decode(self, idx: int) -> str:
        return self.idx2label.get(idx, '<unknown>')

    def __len__(self):
        return len(self.label2idx)

    @property
    def classes(self):
        return list(self.label2idx.keys())


class DataLoaders:
    """Container for train and validation dataloaders"""

    def __init__(self, train_dl: DataLoader, valid_dl: DataLoader):
        self.train = train_dl
        self.valid = valid_dl

    def __iter__(self):
        return iter([self.train, self.valid])

    @property
    def train_ds(self):
        return self.train.dataset

    @property
    def valid_ds(self):
        return self.valid.dataset


# ============================================================================
# Transform Pipeline
# ============================================================================

class Pipeline:
    """Apply multiple transforms in sequence"""

    def __init__(self, transforms: List[Callable]):
        self.transforms = transforms

    def __call__(self, x):
        for t in self.transforms:
            x = t(x)
        return x

    def add(self, transform: Callable):
        self.transforms.append(transform)
        return self


class Transform:
    """Base class for transforms with encode/decode"""

    def __call__(self, x):
        return self.encode(x)

    def encode(self, x):
        return x

    def decode(self, x):
        return x


class Normalize(Transform):
    """Normalize tensor with mean and std"""

    def __init__(self, mean: List[float], std: List[float]):
        self.mean = torch.tensor(mean).view(-1, 1, 1)
        self.std = torch.tensor(std).view(-1, 1, 1)

    def encode(self, x):
        return (x - self.mean) / self.std

    def decode(self, x):
        return x * self.std + self.mean


class Categorize(Transform):
    """Convert labels to category indices"""

    def __init__(self, vocab: List[str] = None):
        self.vocab = vocab
        self.label_encoder = None

    def setup(self, items: List):
        if self.vocab is None:
            self.label_encoder = LabelEncoder()
            self.label_encoder.fit([str(i) for i in items])
            self.vocab = self.label_encoder.classes

    def encode(self, x):
        if self.label_encoder:
            return self.label_encoder.encode(str(x))
        return self.vocab.index(str(x)) if str(x) in self.vocab else -1

    def decode(self, x):
        return self.vocab[x] if 0 <= x < len(self.vocab) else '<unknown>'


# ============================================================================
# Quick DataLoader Creation
# ============================================================================

def create_dataloaders(
    train_dataset: Dataset,
    valid_dataset: Dataset = None,
    valid_pct: float = 0.2,
    batch_size: int = 64,
    num_workers: int = 0
) -> DataLoaders:
    """
    Quickly create train and validation dataloaders.

    If valid_dataset is None, splits train_dataset.
    """
    if valid_dataset is None:
        n_valid = int(len(train_dataset) * valid_pct)
        n_train = len(train_dataset) - n_valid
        train_dataset, valid_dataset = random_split(train_dataset, [n_train, n_valid])

    train_dl = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    valid_dl = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return DataLoaders(train_dl, valid_dl)
