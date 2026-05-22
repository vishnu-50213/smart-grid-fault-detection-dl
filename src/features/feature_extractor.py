"""
Feature Extractor for Power System Measurements
================================================
Extracts, normalizes, and windows measurements for fault detection models.
"""

import numpy as np
from collections import deque
from typing import Tuple, Optional
import pandapower as pp

from src.grid.ieee33bus import (
    get_bus_voltages, get_branch_currents,
    get_power_injections, get_node_features, get_edge_features
)


class FeatureExtractor:
    """
    Extracts feature vectors from a pandapower network result.

    Features per time step (131-dim):
        - Bus voltage magnitudes (33)
        - Bus active power injections (33)
        - Bus reactive power injections (33)
        - Branch current loading (32)
    """

    STATE_DIM = 131

    def __init__(self, normalize: str = "zscore"):
        """
        Args:
            normalize: 'zscore' | 'minmax' | 'none'
        """
        self.normalize    = normalize
        self._mean: Optional[np.ndarray] = None
        self._std:  Optional[np.ndarray] = None
        self._min:  Optional[np.ndarray] = None
        self._max:  Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Core extraction
    # ------------------------------------------------------------------

    def extract(self, net: pp.pandapowerNet) -> np.ndarray:
        """Extract raw 131-dim feature vector from network results."""
        vm   = get_bus_voltages(net)           # (33,)
        p, q = get_power_injections(net)       # (33,), (33,)
        il   = get_branch_currents(net)        # (32,)
        return np.concatenate([vm, p, q, il]).astype(np.float32)

    def extract_graph(self, net: pp.pandapowerNet):
        """
        Extract graph-structured features for GNN.

        Returns:
            node_feats: np.ndarray, shape (33, 4)
            edge_index: np.ndarray, shape (2, 2E)
            edge_attr:  np.ndarray, shape (2E, 3)
        """
        node_feats           = get_node_features(net)
        edge_index, edge_attr = get_edge_features(net)
        return node_feats, edge_index, edge_attr

    # ------------------------------------------------------------------
    # Normalization (fit on training set)
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray) -> "FeatureExtractor":
        """
        Fit normalization statistics on training data.

        Args:
            X: shape (N, state_dim) or (N, T, state_dim)
        """
        flat = X.reshape(-1, X.shape[-1])
        if self.normalize == "zscore":
            self._mean = flat.mean(axis=0)
            self._std  = flat.std(axis=0) + 1e-8
        elif self.normalize == "minmax":
            self._min = flat.min(axis=0)
            self._max = flat.max(axis=0) + 1e-8
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply fitted normalization."""
        if self.normalize == "zscore" and self._mean is not None:
            return (X - self._mean) / self._std
        elif self.normalize == "minmax" and self._min is not None:
            return (X - self._min) / (self._max - self._min + 1e-8)
        return X

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    # ------------------------------------------------------------------
    # Sliding window (for real-time streaming)
    # ------------------------------------------------------------------

    def make_windows(self, X: np.ndarray, window_size: int,
                     step: int = 1) -> np.ndarray:
        """
        Create sliding-window sequences from a flat time-series array.

        Args:
            X:           shape (T, state_dim)
            window_size: number of time steps per window
            step:        stride between windows

        Returns:
            shape (num_windows, window_size, state_dim)
        """
        T = X.shape[0]
        indices = range(0, T - window_size + 1, step)
        return np.stack([X[i:i + window_size] for i in indices], axis=0)


class StreamingBuffer:
    """
    Online sliding-window buffer for real-time SCADA streaming data.
    Call push(feature_vec) at each time step; call get_window() to
    retrieve the latest fixed-size window for inference.
    """

    def __init__(self, window_size: int, state_dim: int = 131):
        self.window_size = window_size
        self.state_dim   = state_dim
        self._buffer: deque = deque(
            [np.zeros(state_dim, dtype=np.float32)] * window_size,
            maxlen=window_size
        )

    def push(self, feature_vec: np.ndarray) -> None:
        """Add a new observation to the buffer."""
        assert feature_vec.shape == (self.state_dim,)
        self._buffer.append(feature_vec.copy())

    def get_window(self) -> np.ndarray:
        """Return current window as shape (window_size, state_dim)."""
        return np.stack(list(self._buffer), axis=0)

    def is_full(self) -> bool:
        return len(self._buffer) == self.window_size
