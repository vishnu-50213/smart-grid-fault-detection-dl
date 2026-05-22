"""
IEEE 33-Bus Radial Distribution System
======================================
Standard benchmark network used extensively in distribution system research.
Reference: Baran & Wu, "Network reconfiguration in distribution systems for
loss reduction and load balancing", IEEE Trans. Power Delivery, 1989.
"""

import pandapower as pp
import pandapower.networks as pn
import numpy as np
import networkx as nx
from typing import Tuple, Dict


def build_ieee33bus() -> pp.pandapowerNet:
    """
    Build the standard IEEE 33-bus radial distribution network.

    Network parameters:
        - 33 buses, 32 line branches, 5 tie switches (open)
        - Base voltage: 12.66 kV
        - Total load: 3715 kW + 2300 kVAr

    Returns:
        net: pandapower network object
    """
    net = pp.create_empty_network()

    # Create buses (12.66 kV base)
    for i in range(33):
        pp.create_bus(net, vn_kv=12.66, name=f"Bus {i+1}")

    # Slack bus at Bus 1
    pp.create_ext_grid(net, bus=0, vm_pu=1.0, va_degree=0.0, name="Slack")

    # Line data: (from_bus, to_bus, r_ohm_per_km, x_ohm_per_km, length_km)
    line_data = [
        (0, 1,   0.0922, 0.0470, 1.0),
        (1, 2,   0.4930, 0.2511, 1.0),
        (2, 3,   0.3660, 0.1864, 1.0),
        (3, 4,   0.3811, 0.1941, 1.0),
        (4, 5,   0.8190, 0.7070, 1.0),
        (5, 6,   0.1872, 0.6188, 1.0),
        (6, 7,   0.7114, 0.2351, 1.0),
        (7, 8,   1.0300, 0.7400, 1.0),
        (8, 9,   1.0440, 0.7400, 1.0),
        (9, 10,  0.1966, 0.0650, 1.0),
        (10, 11, 0.3744, 0.1238, 1.0),
        (11, 12, 1.4680, 1.1550, 1.0),
        (12, 13, 0.5416, 0.7129, 1.0),
        (13, 14, 0.5910, 0.5260, 1.0),
        (14, 15, 0.7463, 0.5450, 1.0),
        (15, 16, 1.2890, 1.7210, 1.0),
        (16, 17, 0.7320, 0.5740, 1.0),
        (1, 18,  0.1640, 0.1565, 1.0),
        (18, 19, 1.5042, 1.3554, 1.0),
        (19, 20, 0.4095, 0.4784, 1.0),
        (20, 21, 0.7089, 0.9373, 1.0),
        (21, 22, 0.4512, 0.3083, 1.0),
        (2, 23,  0.8980, 0.7091, 1.0),
        (23, 24, 0.8960, 0.7011, 1.0),
        (5, 25,  0.2030, 0.1034, 1.0),
        (25, 26, 0.2842, 0.1447, 1.0),
        (26, 27, 1.0590, 0.9337, 1.0),
        (27, 28, 0.8042, 0.7006, 1.0),
        (28, 29, 0.5075, 0.2585, 1.0),
        (29, 30, 0.9744, 0.9630, 1.0),
        (30, 31, 0.3105, 0.3619, 1.0),
        (31, 32, 0.3410, 0.5302, 1.0),
    ]

    for from_b, to_b, r, x, length in line_data:
        pp.create_line_from_parameters(
            net,
            from_bus=from_b, to_bus=to_b,
            length_km=length,
            r_ohm_per_km=r,
            x_ohm_per_km=x,
            c_nf_per_km=0.0,
            max_i_ka=1.0,
            name=f"Line {from_b+1}-{to_b+1}"
        )

    # Load data: (bus_idx, p_kw, q_kvar)
    load_data = [
        (1, 100, 60), (2, 90, 40), (3, 120, 80), (4, 60, 30),
        (5, 60, 20), (6, 200, 100), (7, 200, 100), (8, 60, 20),
        (9, 60, 20), (10, 45, 30), (11, 60, 35), (12, 60, 35),
        (13, 120, 80), (14, 60, 10), (15, 60, 20), (16, 60, 20),
        (17, 90, 40), (18, 90, 40), (19, 90, 40), (20, 90, 40),
        (21, 90, 40), (22, 90, 50), (23, 420, 200), (24, 420, 200),
        (25, 60, 25), (26, 60, 25), (27, 60, 20), (28, 120, 70),
        (29, 200, 600), (30, 150, 70), (31, 210, 100), (32, 60, 40),
    ]

    for bus_idx, p_kw, q_kvar in load_data:
        pp.create_load(net, bus=bus_idx, p_mw=p_kw / 1000.0, q_mvar=q_kvar / 1000.0)

    # Tie switches (normally open) — for reconfiguration
    tie_switch_data = [
        (32, 7,  "Tie S1"),
        (8,  20, "Tie S2"),
        (11, 20, "Tie S3"),
        (13, 24, "Tie S4"),
        (27, 16, "Tie S5"),
    ]
    for from_b, to_b, name in tie_switch_data:
        pp.create_line_from_parameters(
            net,
            from_bus=from_b, to_bus=to_b,
            length_km=1.0,
            r_ohm_per_km=0.1,
            x_ohm_per_km=0.1,
            c_nf_per_km=0.0,
            max_i_ka=1.0,
            name=name,
            in_service=False   # tie switches normally open
        )

    return net


def run_powerflow(net: pp.pandapowerNet) -> bool:
    """
    Run Newton-Raphson load flow.

    Returns:
        True if converged, False otherwise
    """
    try:
        pp.runpp(net, algorithm="nr", numba=False)
        return True
    except pp.powerflow.LoadflowNotConverged:
        return False


def get_bus_voltages(net: pp.pandapowerNet) -> np.ndarray:
    """Return bus voltage magnitudes (per unit), shape (33,)."""
    return net.res_bus["vm_pu"].values.copy()


def get_branch_currents(net: pp.pandapowerNet) -> np.ndarray:
    """Return branch current loadings (%), shape (32,)."""
    return net.res_line["loading_percent"].values[:32].copy()


def get_power_injections(net: pp.pandapowerNet) -> Tuple[np.ndarray, np.ndarray]:
    """Return active (MW) and reactive (MVAr) power at each bus."""
    p = net.res_bus["p_mw"].values.copy()
    q = net.res_bus["q_mvar"].values.copy()
    return p, q


def get_total_loss(net: pp.pandapowerNet) -> float:
    """Return total active power loss in MW."""
    return net.res_line["pl_mw"].sum()


def get_state_vector(net: pp.pandapowerNet) -> np.ndarray:
    """
    Flatten grid state into a 1D feature vector:
        [vm_pu (33), p_mw (33), q_mvar (33), loading_pct (32)] → shape (131,)
    """
    vm   = net.res_bus["vm_pu"].values
    p    = net.res_bus["p_mw"].values
    q    = net.res_bus["q_mvar"].values
    load = net.res_line["loading_percent"].values[:32]
    return np.concatenate([vm, p, q, load]).astype(np.float32)


def get_adjacency_matrix(net: pp.pandapowerNet) -> np.ndarray:
    """
    Build adjacency matrix for the 33-bus network (in-service lines only).
    Returns shape (33, 33).
    """
    A = np.zeros((33, 33), dtype=np.float32)
    for _, row in net.line[net.line.in_service].iterrows():
        i, j = int(row["from_bus"]), int(row["to_bus"])
        A[i, j] = 1.0
        A[j, i] = 1.0
    return A


def get_node_features(net: pp.pandapowerNet) -> np.ndarray:
    """
    Node feature matrix for GNN, shape (33, 4):
        [vm_pu, va_degree, p_mw, q_mvar]
    """
    vm = net.res_bus["vm_pu"].values
    va = net.res_bus["va_degree"].values
    p  = net.res_bus["p_mw"].values
    q  = net.res_bus["q_mvar"].values
    return np.stack([vm, va, p, q], axis=1).astype(np.float32)


def get_edge_features(net: pp.pandapowerNet) -> Tuple[np.ndarray, np.ndarray]:
    """
    Edge index and edge feature matrix for GNN (in-service lines only).

    Returns:
        edge_index: shape (2, 2*E) — bidirectional edges
        edge_attr:  shape (2*E, 3) — [r_pu, x_pu, loading_pct]
    """
    lines = net.line[net.line.in_service]
    edge_index = []
    edge_attr  = []

    for idx, row in lines.iterrows():
        i, j = int(row["from_bus"]), int(row["to_bus"])
        r = row["r_ohm_per_km"] * row["length_km"]
        x = row["x_ohm_per_km"] * row["length_km"]
        load = net.res_line.loc[idx, "loading_percent"] if idx in net.res_line.index else 0.0
        for src, dst in [(i, j), (j, i)]:
            edge_index.append([src, dst])
            edge_attr.append([r, x, load])

    edge_index = np.array(edge_index, dtype=np.int64).T   # (2, 2E)
    edge_attr  = np.array(edge_attr,  dtype=np.float32)   # (2E, 3)
    return edge_index, edge_attr
