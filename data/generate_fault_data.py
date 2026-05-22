"""
Generate and save the fault detection dataset.
Usage:
    python data/generate_fault_data.py --n_samples 5000 --output_dir data/
"""

import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.grid.fault_simulator import FaultSimulator
from src.features.feature_extractor import FeatureExtractor


def main():
    parser = argparse.ArgumentParser(description="Generate fault detection dataset")
    parser.add_argument("--n_samples",   type=int, default=5000)
    parser.add_argument("--window_size", type=int, default=10)
    parser.add_argument("--output_dir",  type=str, default="data/")
    parser.add_argument("--seed",        type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Generating {args.n_samples} samples (window={args.window_size})...")

    sim = FaultSimulator(seed=args.seed)
    X, y = sim.generate_fault_dataset(
        n_samples=args.n_samples,
        window_size=args.window_size,
    )
    print(f"Dataset shape: X={X.shape}, y={y.shape}")
    print(f"Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

    # Train / val / test split: 80/10/10
    rng  = np.random.default_rng(args.seed)
    idx  = rng.permutation(len(X))
    n    = len(X)
    n_tr = int(0.8 * n)
    n_vl = int(0.1 * n)

    tr_idx  = idx[:n_tr]
    vl_idx  = idx[n_tr:n_tr + n_vl]
    te_idx  = idx[n_tr + n_vl:]

    # Fit normalizer on training data only
    extractor = FeatureExtractor(normalize="zscore")
    extractor.fit(X[tr_idx])
    X_norm = extractor.transform(X)

    np.savez_compressed(
        os.path.join(args.output_dir, "train.npz"),
        X=X_norm[tr_idx], y=y[tr_idx]
    )
    np.savez_compressed(
        os.path.join(args.output_dir, "val.npz"),
        X=X_norm[vl_idx], y=y[vl_idx]
    )
    np.savez_compressed(
        os.path.join(args.output_dir, "test.npz"),
        X=X_norm[te_idx], y=y[te_idx]
    )
    print(f"Saved train/val/test splits to {args.output_dir}")


if __name__ == "__main__":
    main()
