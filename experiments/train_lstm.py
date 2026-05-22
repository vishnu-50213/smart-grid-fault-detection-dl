"""
Train LSTM Fault Detector
Usage:
    python experiments/train_lstm.py --epochs 50 --lr 0.001 --batch_size 64
"""

import argparse, os, sys, json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models.lstm_detector import LSTMFaultDetector, LSTMTrainer
from src.grid.fault_simulator  import FaultSimulator
from src.features.feature_extractor import FeatureExtractor


def load_or_generate(data_dir, n_samples, window_size, seed):
    train_path = os.path.join(data_dir, "train.npz")
    if os.path.exists(train_path):
        tr = np.load(os.path.join(data_dir, "train.npz"))
        vl = np.load(os.path.join(data_dir, "val.npz"))
        te = np.load(os.path.join(data_dir, "test.npz"))
        return tr["X"], tr["y"], vl["X"], vl["y"], te["X"], te["y"]

    sim = FaultSimulator(seed=seed)
    X, y = sim.generate_fault_dataset(n_samples=n_samples, window_size=window_size)
    rng  = np.random.default_rng(seed)
    idx  = rng.permutation(len(X))
    n_tr = int(0.8 * len(X)); n_vl = int(0.1 * len(X))
    ext  = FeatureExtractor("zscore").fit(X[idx[:n_tr]])
    X    = ext.transform(X)
    os.makedirs(data_dir, exist_ok=True)
    for split, sl in [("train", idx[:n_tr]), ("val", idx[n_tr:n_tr+n_vl]),
                      ("test", idx[n_tr+n_vl:])]:
        np.savez_compressed(os.path.join(data_dir, f"{split}.npz"), X=X[sl], y=y[sl])
    tr = np.load(os.path.join(data_dir, "train.npz"))
    vl = np.load(os.path.join(data_dir, "val.npz"))
    te = np.load(os.path.join(data_dir, "test.npz"))
    return tr["X"], tr["y"], vl["X"], vl["y"], te["X"], te["y"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",      type=int,   default=50)
    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--batch_size",  type=int,   default=64)
    p.add_argument("--hidden_size", type=int,   default=128)
    p.add_argument("--num_layers",  type=int,   default=2)
    p.add_argument("--dropout",     type=float, default=0.3)
    p.add_argument("--n_samples",   type=int,   default=5000)
    p.add_argument("--window_size", type=int,   default=10)
    p.add_argument("--data_dir",    type=str,   default="data/")
    p.add_argument("--save_path",   type=str,   default="results/lstm_model.pt")
    p.add_argument("--seed",        type=int,   default=42)
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.save_path) or "results", exist_ok=True)

    print("Loading / generating dataset...")
    X_tr, y_tr, X_vl, y_vl, X_te, y_te = load_or_generate(
        args.data_dir, args.n_samples, args.window_size, args.seed
    )
    print(f"Train: {X_tr.shape}, Val: {X_vl.shape}, Test: {X_te.shape}")

    model   = LSTMFaultDetector(
        input_dim=X_tr.shape[-1],
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )
    trainer = LSTMTrainer(model, lr=args.lr)

    print("Training LSTM...")
    history = trainer.fit(
        X_tr, y_tr, X_vl, y_vl,
        epochs=args.epochs, batch_size=args.batch_size
    )

    from torch.utils.data import DataLoader, TensorDataset
    import torch
    te_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_te), torch.LongTensor(y_te)),
        batch_size=args.batch_size
    )
    metrics = trainer.evaluate(te_loader)
    print(f"\n=== Test Results ===")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1 Macro: {metrics['f1_macro']:.4f}")

    trainer.save(args.save_path)
    with open(args.save_path.replace(".pt", "_metrics.json"), "w") as f:
        json.dump({
            "test_accuracy": metrics["accuracy"],
            "test_f1_macro": metrics["f1_macro"],
            "history": {k: v for k, v in history.items() if k != "confusion_matrix"},
        }, f, indent=2)
    print(f"Model saved to {args.save_path}")


if __name__ == "__main__":
    main()
