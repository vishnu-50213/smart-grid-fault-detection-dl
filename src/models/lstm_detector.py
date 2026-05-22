"""
LSTM-Based Fault Detector
=========================
Bidirectional LSTM with a dual head:
  - Binary detection  (fault / no-fault)
  - 5-class type classification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import Tuple, Dict, Optional
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix


class LSTMFaultDetector(nn.Module):
    """
    Bidirectional LSTM for fault detection and classification.

    Input:  (batch, seq_len, input_dim)
    Output: (detection_logit (batch,1), class_logits (batch,5))
    """

    def __init__(
        self,
        input_dim:   int   = 131,
        hidden_size: int   = 128,
        num_layers:  int   = 2,
        num_classes: int   = 5,
        dropout:     float = 0.3,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.hidden_size   = hidden_size
        self.num_layers    = num_layers
        self.bidirectional = bidirectional
        self.directions    = 2 if bidirectional else 1

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        self.dropout = nn.Dropout(dropout)
        feat_dim = hidden_size * self.directions

        # Detection head (binary)
        self.detect_head = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        # Classification head (5-class)
        self.class_head = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, input_dim)
        Returns:
            detect_logit: (batch, 1)
            class_logits: (batch, num_classes)
        """
        out, _ = self.lstm(x)         # (batch, seq, hidden * dirs)
        feat   = self.dropout(out[:, -1, :])  # last time step
        return self.detect_head(feat), self.class_head(feat)


class LSTMTrainer:
    """Training and evaluation wrapper for LSTMFaultDetector."""

    def __init__(
        self,
        model: LSTMFaultDetector,
        lr: float = 1e-3,
        device: Optional[str] = None,
    ):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, patience=5, factor=0.5
        )

    def _loss(
        self,
        detect_logit: torch.Tensor,
        class_logits: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        binary_y = (y > 0).float()
        det_loss  = F.binary_cross_entropy_with_logits(
            detect_logit.squeeze(1), binary_y
        )
        cls_loss  = F.cross_entropy(class_logits, y)
        return det_loss + cls_loss

    def train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            self.optimizer.zero_grad()
            det, cls = self.model(X_batch)
            loss = self._loss(det, cls, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(loader)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        all_preds, all_labels = [], []
        total_loss = 0.0
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            det, cls = self.model(X_batch)
            loss = self._loss(det, cls, y_batch)
            total_loss += loss.item()
            preds = cls.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y_batch.cpu().numpy())

        acc = accuracy_score(all_labels, all_preds)
        f1  = f1_score(all_labels, all_preds, average="macro", zero_division=0)
        return {
            "loss":     total_loss / len(loader),
            "accuracy": acc,
            "f1_macro": f1,
            "confusion_matrix": confusion_matrix(all_labels, all_preds),
        }

    def fit(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val:   np.ndarray, y_val:   np.ndarray,
        epochs:  int = 50,
        batch_size: int = 64,
        patience:   int = 10,
    ) -> Dict[str, list]:
        """
        Full training loop with early stopping.

        Args:
            X_train: (N, T, D)
            y_train: (N,)
        Returns:
            history dict with train/val loss and accuracy per epoch
        """
        train_ds = TensorDataset(
            torch.FloatTensor(X_train), torch.LongTensor(y_train)
        )
        val_ds = TensorDataset(
            torch.FloatTensor(X_val),   torch.LongTensor(y_val)
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader   = DataLoader(val_ds,   batch_size=batch_size)

        history = {"train_loss": [], "val_loss": [], "val_accuracy": [], "val_f1": []}
        best_val_loss = float("inf")
        no_improve    = 0

        for epoch in range(1, epochs + 1):
            tr_loss = self.train_epoch(train_loader)
            val_met = self.evaluate(val_loader)
            self.scheduler.step(val_met["loss"])

            history["train_loss"].append(tr_loss)
            history["val_loss"].append(val_met["loss"])
            history["val_accuracy"].append(val_met["accuracy"])
            history["val_f1"].append(val_met["f1_macro"])

            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Train Loss: {tr_loss:.4f} | "
                f"Val Loss: {val_met['loss']:.4f} | "
                f"Val Acc: {val_met['accuracy']:.4f} | "
                f"Val F1: {val_met['f1_macro']:.4f}"
            )

            if val_met["loss"] < best_val_loss:
                best_val_loss = val_met["loss"]
                no_improve    = 0
                torch.save(self.model.state_dict(), "/tmp/best_lstm.pt")
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"Early stopping at epoch {epoch}")
                    break

        # Restore best
        self.model.load_state_dict(torch.load("/tmp/best_lstm.pt"))
        return history

    def save(self, path: str) -> None:
        torch.save(self.model.state_dict(), path)

    def load(self, path: str) -> None:
        self.model.load_state_dict(torch.load(path, map_location=self.device))
