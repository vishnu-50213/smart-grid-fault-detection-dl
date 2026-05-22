"""
Graph Neural Network Fault Detector
=====================================
Exploits the topology of the IEEE 33-bus network for spatially-aware
fault detection and localization.

Extension contribution over the baseline paper.
Requires: torch-geometric
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import f1_score, accuracy_score

try:
    from torch_geometric.nn import GCNConv, SAGEConv, global_mean_pool
    from torch_geometric.data import Data, Batch
    HAS_PYG = True
except ImportError:
    HAS_PYG = False
    print("Warning: torch-geometric not installed. GNN model unavailable.")


class GNNFaultDetector(nn.Module):
    """
    Graph Convolutional Network for fault detection on distribution grids.

    Architecture:
        3× GCNConv layers → global mean pool → MLP classifier

    Node features (4):  [vm_pu, va_degree, p_mw, q_mvar]
    Graph-level output: fault type (5 classes)
    """

    def __init__(
        self,
        node_feat_dim: int = 4,
        hidden_dim:    int = 64,
        num_classes:   int = 5,
        dropout:       float = 0.3,
    ):
        super().__init__()
        if not HAS_PYG:
            raise ImportError("torch-geometric required for GNNFaultDetector")

        self.conv1   = GCNConv(node_feat_dim, hidden_dim)
        self.conv2   = GCNConv(hidden_dim, hidden_dim)
        self.conv3   = GCNConv(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.bn1     = nn.BatchNorm1d(hidden_dim)
        self.bn2     = nn.BatchNorm1d(hidden_dim)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, data) -> torch.Tensor:
        """
        Args:
            data: torch_geometric.data.Data or Batch
                  .x           (num_nodes, 4)
                  .edge_index  (2, num_edges)
                  .batch       (num_nodes,) — batch assignment
        Returns:
            logits: (batch_size, num_classes)
        """
        x, edge_index, batch = data.x, data.edge_index, data.batch

        x = F.relu(self.bn1(self.conv1(x, edge_index)))
        x = self.dropout(x)
        x = F.relu(self.bn2(self.conv2(x, edge_index)))
        x = self.dropout(x)
        x = F.relu(self.conv3(x, edge_index))

        x = global_mean_pool(x, batch)   # (batch_size, hidden_dim)
        return self.classifier(x)


def numpy_to_pyg(
    node_feats_list: List[np.ndarray],
    edge_index:      np.ndarray,
    labels:          np.ndarray,
) -> List:
    """
    Convert list of node feature arrays to PyG Data objects.

    Args:
        node_feats_list: list of (33, 4) arrays
        edge_index:      (2, 2E) int array (fixed topology)
        labels:          (N,) int array

    Returns:
        list of torch_geometric.data.Data
    """
    if not HAS_PYG:
        raise ImportError("torch-geometric required")

    ei = torch.tensor(edge_index, dtype=torch.long)
    dataset = []
    for nf, y in zip(node_feats_list, labels):
        data = Data(
            x          = torch.tensor(nf, dtype=torch.float),
            edge_index = ei,
            y          = torch.tensor(int(y), dtype=torch.long),
        )
        dataset.append(data)
    return dataset


def train_gnn(
    model:  GNNFaultDetector,
    train_data: List,
    val_data:   List,
    epochs:     int   = 50,
    lr:         float = 1e-3,
    batch_size: int   = 32,
    device:     Optional[str] = None,
) -> Dict[str, list]:
    """Train the GNN model on PyG Data objects."""
    if not HAS_PYG:
        raise ImportError("torch-geometric required")

    from torch_geometric.loader import DataLoader as PygDataLoader

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_loader = PygDataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader   = PygDataLoader(val_data,   batch_size=batch_size)

    history: Dict[str, list] = {"train_loss": [], "val_accuracy": [], "val_f1": []}
    best_val = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for batch in train_loader:
            batch = batch.to(dev)
            optimizer.zero_grad()
            logits = model(batch)
            loss   = F.cross_entropy(logits, batch.y)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item()

        model.eval()
        preds, labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(dev)
                logits = model(batch)
                preds.extend(logits.argmax(1).cpu().numpy())
                labels.extend(batch.y.cpu().numpy())

        acc = accuracy_score(labels, preds)
        f1  = f1_score(labels, preds, average="macro", zero_division=0)
        history["train_loss"].append(tr_loss / len(train_loader))
        history["val_accuracy"].append(acc)
        history["val_f1"].append(f1)

        if acc > best_val:
            best_val = acc
            torch.save(model.state_dict(), "/tmp/best_gnn.pt")

        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d}/{epochs} | Loss: {tr_loss/len(train_loader):.4f} "
                  f"| Val Acc: {acc:.4f} | Val F1: {f1:.4f}")

    model.load_state_dict(torch.load("/tmp/best_gnn.pt"))
    return history
