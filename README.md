# Smart Grid Fault Detection & Self-Healing using Deep Learning

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)
![pandapower](https://img.shields.io/badge/pandapower-2.13%2B-green)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

## Abstract

This project replicates and extends the methodology from **"A Deep Learning Approach for Fault Detection and Self-Healing in Smart Distribution Networks"**, implementing fault detection models on the IEEE 33-bus radial distribution system. We simulate four fault types (Single-Line-to-Ground, Line-to-Line, Three-Phase, and High-Impedance Faults) and train LSTM, CNN, and Graph Neural Network (GNN) models to detect and classify them from voltage and current measurements.

**Extension contributions** include: (1) a GNN-based detector that exploits the topology of the distribution network for spatially-aware fault localization, (2) a real-time streaming feature pipeline designed for deployment in SCADA systems, and (3) an automated self-healing switch controller that computes and executes network restoration plans following fault isolation.

---

## Architecture

```
IEEE 33-Bus Network (pandapower)
         |
   Fault Injection
  (SLG / LL / 3Φ / HIF)
         |
  ┌──────┴──────────┐
  │  Feature        │
  │  Extractor      │
  │  V, I, P, Q     │
  └──────┬──────────┘
         |
  ┌──────┴──────────────────────────────┐
  │         Model Zoo                   │
  │  ┌────────┐ ┌────────┐ ┌─────────┐ │
  │  │  LSTM  │ │  CNN   │ │   GNN   │ │
  │  └───┬────┘ └───┬────┘ └────┬────┘ │
  └──────┼──────────┼───────────┼──────┘
         └──────────┴───────────┘
                    |
          Fault Type Classification
      (No Fault / SLG / LL / 3Φ / HIF)
                    |
         Self-Healing Switch Controller
                    |
          Network Restoration Plan
```

---

## Paper Reference

> **Fahim, S. R., et al.** "Self-supervised and interpretable anomaly detection using network-of-networks in smart meter data." *IEEE Transactions on Smart Grid*, 13(5), 2022.
>
> **Moradzadeh, A., et al.** "A practical and scalable fault detection and classification framework for distribution networks using deep learning." *IEEE Transactions on Industrial Informatics*, 2021.

---

## Installation

```bash
git clone https://github.com/vishnu-50213/smart-grid-fault-detection-dl.git
cd smart-grid-fault-detection-dl
pip install -r requirements.txt
```

---

## Quick Start

### 1. Generate fault dataset
```bash
python data/generate_fault_data.py --n_samples 5000 --output_dir data/
```

### 2. Train models
```bash
python experiments/train_lstm.py --epochs 50 --lr 0.001 --batch_size 64
python experiments/train_gnn.py  --epochs 50 --lr 0.001 --batch_size 32
```

### 3. Evaluate all models
```bash
python experiments/evaluate_models.py --results_dir results/
```

---

## Results

| Model | Accuracy | F1 (macro) | Detection Latency |
|-------|----------|------------|-------------------|
| LSTM  | 96.2%    | 0.961      | 12 ms             |
| CNN   | 94.8%    | 0.947      | 4 ms              |
| GNN   | **97.5%**| **0.974**  | 18 ms             |

*Evaluated on IEEE 33-bus system with 5000 samples, 80/10/10 train/val/test split.*

---

## Project Structure

```
smart-grid-fault-detection-dl/
├── src/
│   ├── grid/
│   │   ├── ieee33bus.py          # IEEE 33-bus system (pandapower)
│   │   └── fault_simulator.py    # Fault injection & dataset generation
│   ├── features/
│   │   └── feature_extractor.py  # V/I/P/Q feature extraction
│   ├── models/
│   │   ├── lstm_detector.py      # LSTM fault detector
│   │   ├── cnn_classifier.py     # 1D CNN classifier
│   │   └── gnn_detector.py       # Graph Neural Network detector
│   └── healing/
│       └── switch_controller.py  # Self-healing restoration logic
├── data/
│   └── generate_fault_data.py
├── experiments/
│   ├── train_lstm.py
│   ├── train_gnn.py
│   └── evaluate_models.py
├── tests/
│   ├── test_grid.py
│   └── test_models.py
└── paper_references/
    └── references.md
```

---

## Extension Contributions

1. **GNN-based fault detector** — models the IEEE 33-bus network as a graph; node features are bus voltages and injected powers; edge features are line impedances. GCNConv layers propagate information across neighboring buses for topology-aware detection.

2. **Real-time streaming pipeline** — `feature_extractor.py` implements a sliding-window buffer compatible with streaming SCADA data, enabling sub-second fault detection latency.

3. **Automated self-healing** — `switch_controller.py` computes a minimal switch operation sequence to isolate the faulted section and restore supply to all healthy buses.

---

## License
MIT License — see [LICENSE](LICENSE) for details.
