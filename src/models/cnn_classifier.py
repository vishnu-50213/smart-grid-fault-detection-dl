"""
1D CNN Fault Type Classifier
=============================
Faster inference than LSTM; effective for stationary fault signatures.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import Dict, Optional
from sklearn.metrics import f1_score, accuracy_score


class CNNFaultClassifier(nn.Module):
    """
    1D Convolutional Neural Network for fault classification.

    Input:  (batch, seq_len, input_dim)  → transposed to (batch, input_dim, seq_len)
    Output: (batch, num_classes)
    """

    def __init__(
        self,
        input_dim:   int   = 131,
        seq_len:     int   = 10,
        num_classes: int   = 5,
        dropout:     float = 0.3,
    ):
        super().__init__()

        self.conv_block1 = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, input_dim)
        Returns:
            logits: (batch, num_classes)
        """
        x = x.permute(0, 2, 1)          # → (batch, input_dim, seq_len)
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        return self.classifier(x)


def train_cnn(
    model: CNNFaultClassifier,
    X_train: np.ndarray, y_train: np.ndarray,
    X_val:   np.ndarray, y_val:   np.ndarray,
    epochs:  int   = 50,
    lr:      float = 1e-3,
    batch_size: int = 64,
    device: Optional[str] = None,
) -> Dict[str, list]:
    """Train CNN classifier, return history."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train)),
        batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val)),
        batch_size=batch_size
    )

    history: Dict[str, list] = {"train_loss": [], "val_loss": [], "val_accuracy": []}
    best_val = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(dev), yb.to(dev)
            optimizer.zero_grad()
            logits = model(Xb)
            loss   = F.cross_entropy(logits, yb)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item()

        model.eval()
        val_loss, preds, labels = 0.0, [], []
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb, yb = Xb.to(dev), yb.to(dev)
                logits  = model(Xb)
                val_loss += F.cross_entropy(logits, yb).item()
                preds.extend(logits.argmax(1).cpu().numpy())
                labels.extend(yb.cpu().numpy())

        acc = accuracy_score(labels, preds)
        tr_l  = tr_loss  / len(train_loader)
        val_l = val_loss / len(val_loader)
        history["train_loss"].append(tr_l)
        history["val_loss"].append(val_l)
        history["val_accuracy"].append(acc)

        if val_l < best_val:
            best_val = val_l
            torch.save(model.state_dict(), "/tmp/best_cnn.pt")

        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d}/{epochs} | Loss: {tr_l:.4f} | Val Acc: {acc:.4f}")

    model.load_state_dict(torch.load("/tmp/best_cnn.pt"))
    return history
