"""
Evaluate and compare all trained models.
Usage:
    python experiments/evaluate_models.py
"""

import os, sys, json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

FAULT_NAMES = ["No Fault", "SLG", "Line-to-Line", "3-Phase", "HIF"]


def plot_confusion_matrix(cm, title, save_path):
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=FAULT_NAMES, yticklabels=FAULT_NAMES)
    plt.title(title); plt.ylabel("True"); plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def evaluate_lstm(X_te, y_te, model_path, results_dir):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from src.models.lstm_detector import LSTMFaultDetector, LSTMTrainer

    model   = LSTMFaultDetector(input_dim=X_te.shape[-1])
    trainer = LSTMTrainer(model)
    trainer.load(model_path)
    loader  = DataLoader(
        TensorDataset(torch.FloatTensor(X_te), torch.LongTensor(y_te)),
        batch_size=128
    )
    metrics = trainer.evaluate(loader)
    plot_confusion_matrix(
        metrics["confusion_matrix"], "LSTM Confusion Matrix",
        os.path.join(results_dir, "lstm_confusion.png")
    )
    return metrics


def main():
    results_dir = "results/"
    data_dir    = "data/"
    os.makedirs(results_dir, exist_ok=True)

    te = np.load(os.path.join(data_dir, "test.npz"))
    X_te, y_te = te["X"], te["y"]

    summary = {}

    lstm_path = os.path.join(results_dir, "lstm_model.pt")
    if os.path.exists(lstm_path):
        print("Evaluating LSTM...")
        m = evaluate_lstm(X_te, y_te, lstm_path, results_dir)
        summary["LSTM"] = {"accuracy": m["accuracy"], "f1_macro": m["f1_macro"]}

    print("\n=== Model Comparison ===")
    print(f"{'Model':<12} {'Accuracy':>10} {'F1 Macro':>10}")
    print("-" * 34)
    for name, vals in summary.items():
        print(f"{name:<12} {vals['accuracy']:>10.4f} {vals['f1_macro']:>10.4f}")

    with open(os.path.join(results_dir, "comparison.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to {results_dir}comparison.json")


if __name__ == "__main__":
    main()
