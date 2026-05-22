"""Unit tests for the IEEE 33-bus grid module."""

import pytest
import numpy as np
from src.grid.ieee33bus import (
    build_ieee33bus, run_powerflow, get_bus_voltages,
    get_branch_currents, get_total_loss, get_adjacency_matrix
)


@pytest.fixture
def net():
    n = build_ieee33bus()
    run_powerflow(n)
    return n


def test_bus_count(net):
    assert len(net.bus) == 33, "Should have 33 buses"


def test_line_count(net):
    # 32 main lines + 5 tie switches
    assert len(net.line) == 37


def test_powerflow_converges():
    n = build_ieee33bus()
    converged = run_powerflow(n)
    assert converged, "Power flow should converge on the base case"


def test_voltage_range(net):
    vm = get_bus_voltages(net)
    assert vm.shape == (33,)
    assert vm[0] == pytest.approx(1.0, abs=0.01), "Slack bus should be 1.0 pu"
    assert np.all(vm > 0.85), "All voltages should be above 0.85 pu"
    assert np.all(vm <= 1.05), "All voltages should be at or below 1.05 pu"


def test_power_loss_positive(net):
    loss = get_total_loss(net)
    assert loss > 0, "Total loss must be positive"
    assert loss < 1.0, "Total loss should be less than 1 MW (sanity check)"


def test_adjacency_matrix(net):
    A = get_adjacency_matrix(net)
    assert A.shape == (33, 33)
    assert np.allclose(A, A.T), "Adjacency matrix must be symmetric"
    assert A[0, 1] == 1.0, "Bus 1-2 should be connected"
