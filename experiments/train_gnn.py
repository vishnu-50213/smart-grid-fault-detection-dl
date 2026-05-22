"""
Train GNN Fault Detector
Usage:
    python experiments/train_gnn.py --epochs 50 --lr 0.001
"""

import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",     type=int,   default=50)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--batch_size", type=int,   default=32)
    p.add_argument("--hidden_dim", type=int,   default=64)
    p.add_argument("--dropout",    type=float, default=0.3)
    p.add_argument("--n_samples",  type=int,   default=2000)
    p.add_argument("--save_path",  type=str,   default="results/gnn_model.pt")
    p.add_argument("--seed",       type=int,   default=42)
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.save_path) or "results", exist_ok=True)

    try:
        from torch_geometric.data import Data
    except ImportError:
        print("torch-geometric not installed. Run: pip install torch-geometric")
        return

    from src.grid.fault_simulator   import FaultSimulator, FaultType
    from src.grid.ieee33bus          import build_ieee33bus, run_powerflow, get_node_features, get_edge_index
    from src.models.gnn_detector     import GNNFaultDetector, numpy_to_pyg, train_gnn

    print("Generating graph dataset...")
    sim = FaultSimulator(seed=args.seed)
    net = build_ieee33bus()
    run_powerflow(net)
    base_edge_index = get_edge_index(net)

    node_feats_list, labels = [], []
    per_class = args.n_samples // len(FaultType)

    for ft in FaultType:
        if ft == FaultType.NO_FAULT:
            for _ in range(per_class):
                run_powerflow(net)
                nf = get_node_features(net)
                noise = np.random.default_rng(args.seed).normal(0, 0.001, nf.shape)
                node_feats_list.append((nf + noise).astype(np.float32))
                labels.append(int(ft))
        else:
            buses = list(range(1, 33))
            rng   = np.random.default_rng(args.seed + int(ft))
            count = 0
            while count < per_class:
                bus = int(rng.choice(buses))
                z   = float(rng.uniform(0.01, 2.0))
                sim._reset_network()
                ok  = sim.inject_fault(bus, ft, z)
                if not ok:
                    continue
                nf = get_node_features(sim.net)
                node_feats_list.append(nf)
                labels.append(int(ft))
                count += 1

    labels_np = np.array(labels, dtype=np.int64)
    rng2      = np.random.default_rng(args.seed)
    idx       = rng2.permutation(len(labels_np))
    n_tr      = int(0.8 * len(idx)); n_vl = int(0.1 * len(idx))

    all_data = numpy_to_pyg(node_feats_list, base_edge_index, labels_np)
    train_d  = [all_data[i] for i in idx[:n_tr]]
    val_d    = [all_data[i] for i in idx[n_tr:n_tr+n_vl]]
    test_d   = [all_data[i] for i in idx[n_tr+n_vl:]]

    print(f"Train: {len(train_d)}, Val: {len(val_d)}, Test: {len(test_d)}")

    model   = GNNFaultDetector(node_feat_dim=4, hidden_dim=args.hidden_dim, dropout=args.dropout)
    history = train_gnn(model, train_d, val_d, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size)

    import torch, json
    from torch_geometric.loader import DataLoader as PL
    from sklearn.metrics import accuracy_score, f1_score

    model.eval()
    preds, labs = [], []
    with torch.no_grad():
        for batch in PL(test_d, batch_size=args.batch_size):
            preds.extend(model(batch).argmax(1).numpy())
            labs.extend(batch.y.numpy())

    acc = accuracy_score(labs, preds)
    f1  = f1_score(labs, preds, average="macro", zero_division=0)
    print(f"\n=== Test Results ===\nAccuracy: {acc:.4f} | F1 Macro: {f1:.4f}")

    torch.save(model.state_dict(), args.save_path)
    with open(args.save_path.replace(".pt", "_metrics.json"), "w") as f:
        json.dump({"test_accuracy": acc, "test_f1_macro": f1}, f, indent=2)
    print(f"Model saved to {args.save_path}")


if __name__ == "__main__":
    main()
