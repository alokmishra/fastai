"""
Tabular module - Tabular data preprocessing and models
PyTorch equivalent of fastai's tabular functionality
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple, Union
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer


# ============================================================================
# Preprocessing
# ============================================================================

class TabularPreprocessor:
    """
    Preprocessor for tabular data.
    PyTorch equivalent of fastai's TabularPandas with Categorify, FillMissing, Normalize.
    """

    def __init__(
        self,
        cat_cols: List[str],
        cont_cols: List[str],
        target_col: str,
        fill_strategy: str = 'median'
    ):
        self.cat_cols = cat_cols
        self.cont_cols = cont_cols
        self.target_col = target_col
        self.fill_strategy = fill_strategy

        # Encoders/scalers
        self.cat_encoders: Dict[str, LabelEncoder] = {}
        self.cont_imputers: Dict[str, SimpleImputer] = {}
        self.scaler = StandardScaler()
        self.target_encoder = None

        # Metadata
        self.cat_cardinalities: Dict[str, int] = {}
        self.is_fitted = False

    def fit(self, df: pd.DataFrame):
        """Fit the preprocessor on training data"""

        # Fit categorical encoders
        for col in self.cat_cols:
            le = LabelEncoder()
            # Add special category for missing/unknown
            values = df[col].fillna('__NA__').astype(str)
            # Add an extra class for unseen values
            unique_values = list(values.unique()) + ['__UNK__']
            le.fit(unique_values)
            self.cat_encoders[col] = le
            self.cat_cardinalities[col] = len(le.classes_)

        # Fit continuous imputers
        for col in self.cont_cols:
            imputer = SimpleImputer(strategy=self.fill_strategy)
            imputer.fit(df[[col]])
            self.cont_imputers[col] = imputer

        # Fit scaler on imputed continuous data
        cont_data = self._impute_continuous(df)
        self.scaler.fit(cont_data)

        # Fit target encoder if classification
        if self.target_col in df.columns:
            if df[self.target_col].dtype == 'object' or df[self.target_col].nunique() < 50:
                self.target_encoder = LabelEncoder()
                self.target_encoder.fit(df[self.target_col])

        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Transform data to tensors.

        Returns:
            Tuple of (cat_tensor, cont_tensor, target_tensor)
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transform")

        # Transform categorical
        cat_data = []
        for col in self.cat_cols:
            values = df[col].fillna('__NA__').astype(str)
            # Handle unseen categories
            le = self.cat_encoders[col]
            values = values.apply(lambda x: x if x in le.classes_ else '__UNK__')
            cat_data.append(le.transform(values))

        cat_tensor = torch.tensor(np.column_stack(cat_data), dtype=torch.long) if cat_data else None

        # Transform continuous
        cont_data = self._impute_continuous(df)
        cont_scaled = self.scaler.transform(cont_data)
        cont_tensor = torch.tensor(cont_scaled, dtype=torch.float32)

        # Add missing indicators
        missing_indicators = []
        for col in self.cont_cols:
            missing_indicators.append(df[col].isna().astype(int).values)

        if missing_indicators:
            missing_tensor = torch.tensor(
                np.column_stack(missing_indicators), dtype=torch.float32
            )
            cont_tensor = torch.cat([cont_tensor, missing_tensor], dim=1)

        # Transform target
        target_tensor = None
        if self.target_col in df.columns:
            if self.target_encoder:
                target_tensor = torch.tensor(
                    self.target_encoder.transform(df[self.target_col]), dtype=torch.long
                )
            else:
                target_tensor = torch.tensor(
                    df[self.target_col].values, dtype=torch.float32
                )

        return cat_tensor, cont_tensor, target_tensor

    def fit_transform(self, df: pd.DataFrame) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Fit and transform in one step"""
        self.fit(df)
        return self.transform(df)

    def _impute_continuous(self, df: pd.DataFrame) -> np.ndarray:
        """Impute missing values in continuous columns"""
        result = []
        for col in self.cont_cols:
            imputer = self.cont_imputers[col]
            result.append(imputer.transform(df[[col]]).flatten())
        return np.column_stack(result) if result else np.array([])

    def get_embedding_sizes(self) -> List[Tuple[int, int]]:
        """
        Get embedding sizes for categorical variables.
        Uses fastai's rule of thumb: min(600, round(1.6 * n_cat^0.56))
        """
        sizes = []
        for col in self.cat_cols:
            n_cat = self.cat_cardinalities[col]
            emb_size = min(600, round(1.6 * (n_cat ** 0.56)))
            sizes.append((n_cat, emb_size))
        return sizes

    @property
    def n_cont(self) -> int:
        """Number of continuous features (including missing indicators)"""
        return len(self.cont_cols) * 2  # Original + missing indicator

    @property
    def n_classes(self) -> int:
        """Number of target classes"""
        if self.target_encoder:
            return len(self.target_encoder.classes_)
        return 1  # Regression


# ============================================================================
# Dataset
# ============================================================================

class TabularDataset(Dataset):
    """Dataset for tabular data"""

    def __init__(
        self,
        cat_tensor: Optional[torch.Tensor],
        cont_tensor: torch.Tensor,
        target_tensor: Optional[torch.Tensor] = None
    ):
        self.cat = cat_tensor
        self.cont = cont_tensor
        self.target = target_tensor

    def __len__(self):
        return len(self.cont)

    def __getitem__(self, idx):
        cat = self.cat[idx] if self.cat is not None else torch.tensor([])
        cont = self.cont[idx]

        if self.target is not None:
            return cat, cont, self.target[idx]
        return cat, cont


# ============================================================================
# Models
# ============================================================================

class TabularModel(nn.Module):
    """
    Neural network for tabular data.
    PyTorch equivalent of fastai's tabular_learner.
    """

    def __init__(
        self,
        emb_sizes: List[Tuple[int, int]],
        n_cont: int,
        out_sz: int,
        layers: List[int] = [200, 100],
        emb_drop: float = 0.1,
        ps: List[float] = [0.1, 0.1],
        use_bn: bool = True,
        bn_final: bool = False
    ):
        super().__init__()

        self.embeds = nn.ModuleList([
            nn.Embedding(ni, nf) for ni, nf in emb_sizes
        ])
        self.emb_drop = nn.Dropout(emb_drop)

        # Total embedding dimension
        n_emb = sum(e.embedding_dim for e in self.embeds)

        # Batch norm for continuous features
        self.bn_cont = nn.BatchNorm1d(n_cont) if n_cont > 0 else None

        # Build layers
        sizes = [n_emb + n_cont] + layers + [out_sz]
        self.layers = nn.ModuleList()

        for i in range(len(sizes) - 1):
            layer = []
            layer.append(nn.Linear(sizes[i], sizes[i + 1]))

            if i < len(sizes) - 2:  # Not the last layer
                if use_bn:
                    layer.append(nn.BatchNorm1d(sizes[i + 1]))
                layer.append(nn.ReLU(inplace=True))
                layer.append(nn.Dropout(ps[min(i, len(ps) - 1)]))
            elif bn_final:
                layer.append(nn.BatchNorm1d(sizes[i + 1]))

            self.layers.append(nn.Sequential(*layer))

    def forward(self, x_cat: torch.Tensor, x_cont: torch.Tensor) -> torch.Tensor:
        # Embeddings
        if len(self.embeds) > 0 and x_cat.numel() > 0:
            x_emb = [e(x_cat[:, i]) for i, e in enumerate(self.embeds)]
            x_emb = torch.cat(x_emb, dim=1)
            x_emb = self.emb_drop(x_emb)
        else:
            x_emb = None

        # Continuous features
        if self.bn_cont is not None and x_cont.numel() > 0:
            x_cont = self.bn_cont(x_cont)

        # Concatenate
        if x_emb is not None and x_cont.numel() > 0:
            x = torch.cat([x_emb, x_cont], dim=1)
        elif x_emb is not None:
            x = x_emb
        else:
            x = x_cont

        # Forward through layers
        for layer in self.layers:
            x = layer(x)

        return x


class TabularResidualModel(nn.Module):
    """Tabular model with residual connections"""

    def __init__(
        self,
        emb_sizes: List[Tuple[int, int]],
        n_cont: int,
        out_sz: int,
        hidden_dim: int = 200,
        n_blocks: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()

        self.embeds = nn.ModuleList([
            nn.Embedding(ni, nf) for ni, nf in emb_sizes
        ])
        self.emb_drop = nn.Dropout(dropout)

        n_emb = sum(e.embedding_dim for e in self.embeds)
        input_dim = n_emb + n_cont

        self.bn_cont = nn.BatchNorm1d(n_cont) if n_cont > 0 else None
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.input_bn = nn.BatchNorm1d(hidden_dim)

        # Residual blocks
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim)
            )
            for _ in range(n_blocks)
        ])

        self.output = nn.Linear(hidden_dim, out_sz)

    def forward(self, x_cat: torch.Tensor, x_cont: torch.Tensor) -> torch.Tensor:
        # Embeddings
        if len(self.embeds) > 0 and x_cat.numel() > 0:
            x_emb = [e(x_cat[:, i]) for i, e in enumerate(self.embeds)]
            x_emb = torch.cat(x_emb, dim=1)
            x_emb = self.emb_drop(x_emb)
        else:
            x_emb = None

        # Continuous
        if self.bn_cont is not None and x_cont.numel() > 0:
            x_cont = self.bn_cont(x_cont)

        # Concatenate
        if x_emb is not None and x_cont.numel() > 0:
            x = torch.cat([x_emb, x_cont], dim=1)
        elif x_emb is not None:
            x = x_emb
        else:
            x = x_cont

        # Input projection
        x = self.input_proj(x)
        x = self.input_bn(x)
        x = torch.relu(x)

        # Residual blocks
        for block in self.blocks:
            x = torch.relu(x + block(x))

        return self.output(x)


# ============================================================================
# Training Utilities
# ============================================================================

def create_tabular_dataloaders(
    df: pd.DataFrame,
    cat_cols: List[str],
    cont_cols: List[str],
    target_col: str,
    valid_pct: float = 0.2,
    batch_size: int = 64
) -> Tuple[DataLoader, DataLoader, TabularPreprocessor]:
    """
    Create train and validation dataloaders for tabular data.

    Returns:
        Tuple of (train_loader, valid_loader, preprocessor)
    """
    # Split data
    n_valid = int(len(df) * valid_pct)
    indices = np.random.permutation(len(df))
    train_indices = indices[n_valid:]
    valid_indices = indices[:n_valid]

    train_df = df.iloc[train_indices].reset_index(drop=True)
    valid_df = df.iloc[valid_indices].reset_index(drop=True)

    # Preprocess
    preprocessor = TabularPreprocessor(cat_cols, cont_cols, target_col)
    train_cat, train_cont, train_target = preprocessor.fit_transform(train_df)
    valid_cat, valid_cont, valid_target = preprocessor.transform(valid_df)

    # Create datasets
    train_dataset = TabularDataset(train_cat, train_cont, train_target)
    valid_dataset = TabularDataset(valid_cat, valid_cont, valid_target)

    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, valid_loader, preprocessor


def tabular_learner(
    preprocessor: TabularPreprocessor,
    layers: List[int] = [200, 100],
    ps: List[float] = [0.1, 0.1]
) -> TabularModel:
    """
    Create a tabular model.
    PyTorch equivalent of fastai's tabular_learner.
    """
    return TabularModel(
        emb_sizes=preprocessor.get_embedding_sizes(),
        n_cont=preprocessor.n_cont,
        out_sz=preprocessor.n_classes,
        layers=layers,
        ps=ps
    )


def train_tabular(
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    epochs: int = 5,
    lr: float = 1e-2,
    weight_decay: float = 1e-5,
    device: str = None
):
    """Train a tabular model"""
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    # Determine if classification or regression
    sample = next(iter(train_loader))
    is_classification = sample[2].dtype == torch.long

    if is_classification:
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.MSELoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    for epoch in range(epochs):
        # Training
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for cat, cont, target in train_loader:
            cat, cont, target = cat.to(device), cont.to(device), target.to(device)

            optimizer.zero_grad()
            output = model(cat, cont)

            if is_classification:
                loss = criterion(output, target)
                correct += (output.argmax(1) == target).sum().item()
            else:
                loss = criterion(output.squeeze(), target)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total += target.size(0)

        # Validation
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for cat, cont, target in valid_loader:
                cat, cont, target = cat.to(device), cont.to(device), target.to(device)
                output = model(cat, cont)

                if is_classification:
                    val_loss += criterion(output, target).item()
                    val_correct += (output.argmax(1) == target).sum().item()
                else:
                    val_loss += criterion(output.squeeze(), target).item()

                val_total += target.size(0)

        # Print metrics
        if is_classification:
            print(f"Epoch {epoch + 1}/{epochs}: "
                  f"loss={total_loss/len(train_loader):.4f}, "
                  f"train_acc={correct/total:.4f}, "
                  f"valid_acc={val_correct/val_total:.4f}")
        else:
            print(f"Epoch {epoch + 1}/{epochs}: "
                  f"train_loss={total_loss/len(train_loader):.4f}, "
                  f"valid_loss={val_loss/len(valid_loader):.4f}")
