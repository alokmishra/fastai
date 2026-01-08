"""
Text module - Text classification, language models, transformers
PyTorch equivalent of fastai's text functionality
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from collections import Counter
from typing import List, Tuple, Optional, Dict
import re
import numpy as np


# ============================================================================
# Vocabulary and Tokenization
# ============================================================================

class Vocabulary:
    """
    Vocabulary class for text processing.
    PyTorch equivalent of fastai's vocab handling.
    """

    # Special tokens
    PAD = '<pad>'
    UNK = '<unk>'
    BOS = '<bos>'
    EOS = '<eos>'

    def __init__(self, max_vocab: int = 60000, min_freq: int = 2):
        self.max_vocab = max_vocab
        self.min_freq = min_freq

        # Initialize with special tokens
        self.word2idx = {self.PAD: 0, self.UNK: 1, self.BOS: 2, self.EOS: 3}
        self.idx2word = {0: self.PAD, 1: self.UNK, 2: self.BOS, 3: self.EOS}

    def build(self, texts: List[str]):
        """Build vocabulary from texts"""
        counter = Counter()
        for text in texts:
            counter.update(self.tokenize(text))

        # Add most common words
        for word, freq in counter.most_common(self.max_vocab - len(self.word2idx)):
            if freq < self.min_freq:
                break
            if word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word

    def tokenize(self, text: str) -> List[str]:
        """Basic tokenization"""
        # Lowercase
        text = text.lower()
        # Remove special characters but keep apostrophes
        text = re.sub(r"[^a-zA-Z0-9\s']", ' ', text)
        # Split on whitespace
        return text.split()

    def encode(self, text: str, max_len: Optional[int] = None,
               add_special: bool = False) -> List[int]:
        """Encode text to indices"""
        tokens = self.tokenize(text)
        if max_len:
            tokens = tokens[:max_len]

        indices = [self.word2idx.get(t, self.word2idx[self.UNK]) for t in tokens]

        if add_special:
            indices = [self.word2idx[self.BOS]] + indices + [self.word2idx[self.EOS]]

        return indices

    def decode(self, indices: List[int], skip_special: bool = True) -> str:
        """Decode indices to text"""
        special = {self.word2idx[self.PAD], self.word2idx[self.BOS], self.word2idx[self.EOS]}
        words = []
        for idx in indices:
            if skip_special and idx in special:
                continue
            words.append(self.idx2word.get(idx, self.UNK))
        return ' '.join(words)

    def __len__(self):
        return len(self.word2idx)

    @property
    def pad_idx(self):
        return self.word2idx[self.PAD]


# ============================================================================
# Datasets
# ============================================================================

class TextClassificationDataset(Dataset):
    """Dataset for text classification"""

    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        vocab: Vocabulary,
        max_len: int = 200
    ):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoded = self.vocab.encode(self.texts[idx], self.max_len)
        return torch.tensor(encoded, dtype=torch.long), torch.tensor(self.labels[idx])


class LanguageModelDataset(Dataset):
    """Dataset for language modeling"""

    def __init__(
        self,
        texts: List[str],
        vocab: Vocabulary,
        seq_len: int = 70
    ):
        self.vocab = vocab
        self.seq_len = seq_len

        # Concatenate all texts
        all_tokens = []
        for text in texts:
            all_tokens.extend(self.vocab.encode(text, add_special=True))

        self.data = torch.tensor(all_tokens, dtype=torch.long)

    def __len__(self):
        return max(0, len(self.data) - self.seq_len - 1)

    def __getitem__(self, idx):
        x = self.data[idx:idx + self.seq_len]
        y = self.data[idx + 1:idx + self.seq_len + 1]
        return x, y


def text_collate_fn(batch):
    """Collate function for text data with padding"""
    texts, labels = zip(*batch)
    lengths = torch.tensor([len(t) for t in texts])

    # Pad sequences
    padded = pad_sequence(texts, batch_first=True, padding_value=0)

    return padded, torch.stack(labels), lengths


# ============================================================================
# Models
# ============================================================================

class AWDLSTMEncoder(nn.Module):
    """
    AWD-LSTM encoder.
    PyTorch implementation of fastai's AWD-LSTM.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 400,
        hidden_dim: int = 1152,
        num_layers: int = 3,
        dropout: float = 0.4,
        dropouti: float = 0.4,
        dropouth: float = 0.25,
        dropoute: float = 0.1,
        weight_drop: float = 0.5
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Embedding with dropout
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embed_drop = nn.Dropout(dropoute)
        self.input_drop = nn.Dropout(dropouti)

        # LSTM layers
        self.lstms = nn.ModuleList([
            nn.LSTM(
                embed_dim if i == 0 else hidden_dim,
                hidden_dim if i < num_layers - 1 else embed_dim,
                batch_first=True
            )
            for i in range(num_layers)
        ])

        self.hidden_drops = nn.ModuleList([
            nn.Dropout(dropouth) for _ in range(num_layers)
        ])

        self.output_drop = nn.Dropout(dropout)

    def forward(self, x, hidden=None):
        batch_size = x.size(0)

        # Embedding
        embedded = self.embedding(x)
        embedded = self.embed_drop(embedded)
        embedded = self.input_drop(embedded)

        # Initialize hidden state if not provided
        if hidden is None:
            hidden = self.init_hidden(batch_size, x.device)

        # Pass through LSTM layers
        new_hidden = []
        output = embedded

        for i, (lstm, drop) in enumerate(zip(self.lstms, self.hidden_drops)):
            output, h = lstm(output, (hidden[0][i:i+1], hidden[1][i:i+1]))
            output = drop(output)
            new_hidden.append(h)

        output = self.output_drop(output)

        # Combine hidden states
        h_n = torch.cat([h[0] for h in new_hidden], dim=0)
        c_n = torch.cat([h[1] for h in new_hidden], dim=0)

        return output, (h_n, c_n)

    def init_hidden(self, batch_size: int, device):
        h = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        c = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        # Last layer has embed_dim size
        h[-1] = torch.zeros(1, batch_size, self.embed_dim, device=device)
        c[-1] = torch.zeros(1, batch_size, self.embed_dim, device=device)
        return h, c


class TextClassifier(nn.Module):
    """
    Text classifier with AWD-LSTM encoder.
    PyTorch equivalent of fastai's text_classifier_learner.
    """

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 400,
        hidden_dim: int = 1152,
        num_layers: int = 3,
        dropout: float = 0.4
    ):
        super().__init__()

        self.encoder = AWDLSTMEncoder(
            vocab_size, embed_dim, hidden_dim, num_layers, dropout
        )

        # Pooling classifier (concat pooling)
        # [last_hidden, max_pool, avg_pool]
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 3, 50),
            nn.ReLU(),
            nn.BatchNorm1d(50),
            nn.Dropout(dropout),
            nn.Linear(50, num_classes)
        )

    def forward(self, x, lengths=None):
        output, (hidden, _) = self.encoder(x)

        # Concat pooling
        if lengths is not None:
            # Masked pooling
            mask = self._create_mask(x.size(1), lengths, x.device)
            masked_output = output * mask.unsqueeze(-1)

            # Last hidden (from actual sequence end)
            last_idx = (lengths - 1).clamp(min=0)
            last_hidden = output[torch.arange(output.size(0)), last_idx]

            # Max and mean pooling
            masked_output[~mask] = float('-inf')
            max_pool = masked_output.max(dim=1)[0]
            max_pool[max_pool == float('-inf')] = 0

            sum_pool = (output * mask.unsqueeze(-1)).sum(dim=1)
            avg_pool = sum_pool / lengths.unsqueeze(1).float()
        else:
            last_hidden = output[:, -1]
            max_pool = output.max(dim=1)[0]
            avg_pool = output.mean(dim=1)

        # Concatenate
        pooled = torch.cat([last_hidden, max_pool, avg_pool], dim=1)

        return self.classifier(pooled)

    def _create_mask(self, seq_len, lengths, device):
        mask = torch.arange(seq_len, device=device).unsqueeze(0)
        mask = mask < lengths.unsqueeze(1)
        return mask


class LanguageModel(nn.Module):
    """
    Language model for text generation.
    PyTorch equivalent of fastai's language_model_learner.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 400,
        hidden_dim: int = 1152,
        num_layers: int = 3,
        dropout: float = 0.4,
        tie_weights: bool = True
    ):
        super().__init__()

        self.encoder = AWDLSTMEncoder(
            vocab_size, embed_dim, hidden_dim, num_layers, dropout
        )

        self.decoder = nn.Linear(embed_dim, vocab_size)

        # Tie weights
        if tie_weights:
            self.decoder.weight = self.encoder.embedding.weight

    def forward(self, x, hidden=None):
        output, hidden = self.encoder(x, hidden)
        logits = self.decoder(output)
        return logits, hidden

    def generate(
        self,
        start_text: str,
        vocab: Vocabulary,
        max_len: int = 50,
        temperature: float = 1.0,
        device: str = 'cpu'
    ) -> str:
        """Generate text continuation"""
        self.eval()

        # Encode start text
        tokens = vocab.encode(start_text)
        tokens = torch.tensor(tokens, dtype=torch.long).unsqueeze(0).to(device)

        hidden = None
        generated = tokens.tolist()[0]

        with torch.no_grad():
            for _ in range(max_len):
                logits, hidden = self.forward(tokens, hidden)
                logits = logits[:, -1, :] / temperature
                probs = F.softmax(logits, dim=-1)

                next_token = torch.multinomial(probs, 1)
                generated.append(next_token.item())

                # Stop at EOS
                if next_token.item() == vocab.word2idx.get(vocab.EOS, -1):
                    break

                tokens = next_token

        return vocab.decode(generated)


class SimpleLSTMClassifier(nn.Module):
    """Simple LSTM classifier for quick experiments"""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 300,
        hidden_dim: int = 256,
        num_layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.3
    ):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers,
            batch_first=True, dropout=dropout,
            bidirectional=bidirectional
        )
        self.dropout = nn.Dropout(dropout)

        hidden_size = hidden_dim * 2 if bidirectional else hidden_dim
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x, lengths=None):
        embedded = self.embedding(x)

        if lengths is not None:
            packed = pack_padded_sequence(
                embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            _, (hidden, _) = self.lstm(packed)
        else:
            _, (hidden, _) = self.lstm(embedded)

        # Concatenate final forward and backward hidden states
        if self.lstm.bidirectional:
            hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        else:
            hidden = hidden[-1]

        hidden = self.dropout(hidden)
        return self.fc(hidden)


# ============================================================================
# Transformer-based Models (HuggingFace integration)
# ============================================================================

class TransformerClassifier(nn.Module):
    """
    Wrapper for HuggingFace transformers.
    Requires: pip install transformers
    """

    def __init__(
        self,
        model_name: str = 'bert-base-uncased',
        num_classes: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()

        try:
            from transformers import AutoModel
        except ImportError:
            raise ImportError("Please install transformers: pip install transformers")

        self.transformer = AutoModel.from_pretrained(model_name)
        hidden_size = self.transformer.config.hidden_size

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes)
        )

    def forward(self, input_ids, attention_mask=None):
        outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Use [CLS] token representation
        pooled = outputs.last_hidden_state[:, 0]

        return self.classifier(pooled)


class TransformerDataset(Dataset):
    """Dataset for transformer models"""

    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        tokenizer,
        max_length: int = 512
    ):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors='pt'
        )
        self.labels = torch.tensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = self.labels[idx]
        return item


# ============================================================================
# Training Utilities
# ============================================================================

def train_text_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    epochs: int = 5,
    lr: float = 1e-3,
    device: str = None
):
    """Train a text classifier"""
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    for epoch in range(epochs):
        # Training
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch in train_loader:
            texts, labels, lengths = batch
            texts, labels = texts.to(device), labels.to(device)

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

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for batch in valid_loader:
                texts, labels, lengths = batch
                texts, labels = texts.to(device), labels.to(device)
                outputs = model(texts, lengths)
                val_correct += (outputs.argmax(1) == labels).sum().item()
                val_total += labels.size(0)

        print(f"Epoch {epoch + 1}/{epochs}: "
              f"loss={total_loss/len(train_loader):.4f}, "
              f"train_acc={correct/total:.4f}, "
              f"valid_acc={val_correct/val_total:.4f}")
