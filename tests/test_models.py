"""Unit tests for fault detection models."""

import pytest
import torch
import numpy as np
from src.models.lstm_detector  import LSTMFaultDetector
from src.models.cnn_classifier  import CNNFaultClassifier


BATCH, SEQ, DIM = 8, 10, 131


def test_lstm_forward():
    model  = LSTMFaultDetector(input_dim=DIM, hidden_size=64, num_layers=1)
    x      = torch.randn(BATCH, SEQ, DIM)
    det, cls = model(x)
    assert det.shape == (BATCH, 1),  f"Expected ({BATCH}, 1), got {det.shape}"
    assert cls.shape == (BATCH, 5),  f"Expected ({BATCH}, 5), got {cls.shape}"


def test_cnn_forward():
    model  = CNNFaultClassifier(input_dim=DIM, seq_len=SEQ, num_classes=5)
    x      = torch.randn(BATCH, SEQ, DIM)
    logits = model(x)
    assert logits.shape == (BATCH, 5), f"Expected ({BATCH}, 5), got {logits.shape}"


def test_lstm_bidirectional():
    model = LSTMFaultDetector(input_dim=DIM, bidirectional=True)
    x     = torch.randn(BATCH, SEQ, DIM)
    det, cls = model(x)
    assert cls.shape[1] == 5


def test_lstm_no_nan():
    model = LSTMFaultDetector(input_dim=DIM)
    x     = torch.randn(BATCH, SEQ, DIM)
    det, cls = model(x)
    assert not torch.isnan(det).any()
    assert not torch.isnan(cls).any()
