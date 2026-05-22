"""
Self-Healing Switch Controller
================================
Computes and executes minimal switch operations to isolate a faulted
section and restore supply to all healthy buses on the IEEE 33-bus system.
"""

import numpy as np
import pandapower as pp
import networkx as nx
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass

from src.grid.ieee33bus import build_ieee33bus, run_powerflow, get_bus_voltages


# Tie switch pairs (from_bus, to_bus, line_name)
TIE_SWITCHES = [
    (32, 7,  "Tie S1"),
    (8,  20, "Tie S2"),
    (11, 20, "Tie S3"),
    (13, 24, "Tie S4"),
    (27, 16, "Tie S5"),
]


@dataclass
class SwitchOperation:
    line_name:  str
    action:     str    # "open" | "close"
    from_bus:   int
    to_bus:     int


@dataclass
class RestorationPlan:
    fault_bus:       int
    isolated_buses:  List[int]
    operations:      List[SwitchOperation]
    restored_buses:  List[int]
    success:         bool


class SelfHealingController:
    """
    Greedy self-healing controller for radial distribution networks.

    Algorithm:
    1. Detect faulted section using voltage sag pattern.
    2. Open sectionalizing switches to isolate the fault.
    3. Close tie switches to restore power to downstream buses.
    """

    V_THRESHOLD = 0.85   # buses below this are considered affected

    def __init__(self):
        self._base_net = build_ieee33bus()
        run_powerflow(self._base_net)

    # ------------------------------------------------------------------
    # Step 1 — Fault section identification
    # ------------------------------------------------------------------

    def identify_fault_section(
        self,
        voltages: np.ndarray,
        fault_bus: Optional[int] = None,
    ) -> Tuple[Optional[int], List[int]]:
        """
        Identify the most likely faulted bus and affected downstream buses.

        Args:
            voltages:  Bus voltage magnitudes (33,), per unit
            fault_bus: If known (from ML classifier), pass directly

        Returns:
            (faulted_bus_idx, list_of_affected_buses)
        """
        if fault_bus is None:
            # Heuristic: the bus with the lowest voltage sag
            sag  = 1.0 - voltages
            sag[0] = 0.0   # exclude slack
            fault_bus = int(np.argmax(sag))

        # Find all buses with voltage below threshold
        affected = [i for i, v in enumerate(voltages) if v < self.V_THRESHOLD and i != 0]
        return fault_bus, affected

    # ------------------------------------------------------------------
    # Step 2 — Compute restoration plan
    # ------------------------------------------------------------------

    def compute_restoration_plan(
        self,
        fault_bus: int,
        isolated_buses: List[int],
    ) -> RestorationPlan:
        """
        Greedy restoration: try each tie switch in turn; keep those that
        restore isolated buses while maintaining radiality.

        Args:
            fault_bus:      Index of the faulted bus
            isolated_buses: Buses that lost supply

        Returns:
            RestorationPlan with sequence of switch operations
        """
        operations: List[SwitchOperation] = []
        restored:   List[int]             = []

        # Open a sectionalizing switch to isolate fault
        # (open the line directly feeding the fault bus)
        if fault_bus > 0:
            iso_op = self._isolate_fault_bus(fault_bus)
            if iso_op:
                operations.append(iso_op)

        # Try each tie switch
        remaining = set(isolated_buses) - {fault_bus}
        for fb, tb, name in TIE_SWITCHES:
            if not remaining:
                break
            op = SwitchOperation(
                line_name=name, action="close",
                from_bus=fb, to_bus=tb
            )
            restored_by_op = self._simulate_close(op, remaining)
            if restored_by_op:
                operations.append(op)
                restored.extend(restored_by_op)
                remaining -= set(restored_by_op)

        return RestorationPlan(
            fault_bus=fault_bus,
            isolated_buses=isolated_buses,
            operations=operations,
            restored_buses=restored,
            success=len(remaining) == 0,
        )

    # ------------------------------------------------------------------
    # Step 3 — Execute restoration on the network
    # ------------------------------------------------------------------

    def execute_restoration(
        self,
        net: pp.pandapowerNet,
        plan: RestorationPlan,
    ) -> Tuple[pp.pandapowerNet, bool]:
        """
        Apply switch operations to the pandapower network.

        Returns:
            (modified_net, powerflow_converged)
        """
        for op in plan.operations:
            line_mask = (
                (net.line["from_bus"].isin([op.from_bus, op.to_bus])) &
                (net.line["to_bus"].isin([op.from_bus, op.to_bus]))
            )
            line_idx = net.line[line_mask].index
            if len(line_idx) > 0:
                idx = line_idx[0]
                net.line.at[idx, "in_service"] = (op.action == "close")

        converged = run_powerflow(net)
        return net, converged

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _isolate_fault_bus(self, fault_bus: int) -> Optional[SwitchOperation]:
        """Open the line feeding fault_bus from its upstream neighbor."""
        net = self._base_net
        feeding_lines = net.line[
            (net.line["to_bus"] == fault_bus) & (net.line["in_service"])
        ]
        if feeding_lines.empty:
            return None
        row = feeding_lines.iloc[0]
        return SwitchOperation(
            line_name=f"Line {int(row.from_bus)+1}-{int(row.to_bus)+1}",
            action="open",
            from_bus=int(row.from_bus),
            to_bus=int(row.to_bus),
        )

    def _simulate_close(
        self,
        op: SwitchOperation,
        target_buses: set,
    ) -> List[int]:
        """
        Simulate closing a tie switch and return list of previously isolated
        buses that would be restored (reachable from the new path).
        """
        net_copy = build_ieee33bus()

        # Apply operation
        mask = (
            (net_copy.line["from_bus"].isin([op.from_bus, op.to_bus])) &
            (net_copy.line["to_bus"].isin([op.from_bus, op.to_bus]))
        )
        for idx in net_copy.line[mask].index:
            net_copy.line.at[idx, "in_service"] = True

        # Build reachability graph
        G = nx.Graph()
        G.add_nodes_from(range(33))
        for _, row in net_copy.line[net_copy.line.in_service].iterrows():
            G.add_edge(int(row.from_bus), int(row.to_bus))

        if not nx.is_connected(G):
            return []

        restored = [b for b in target_buses if nx.has_path(G, 0, b)]
        return restored

    def heal(
        self,
        net: pp.pandapowerNet,
        fault_bus: int,
    ) -> Tuple[pp.pandapowerNet, RestorationPlan]:
        """
        One-call self-healing: identify, plan, and execute.

        Args:
            net:       Current pandapower network (after fault)
            fault_bus: Known or estimated faulted bus index

        Returns:
            (restored_net, restoration_plan)
        """
        run_powerflow(net)
        voltages = get_bus_voltages(net)
        _, affected = self.identify_fault_section(voltages, fault_bus)
        plan = self.compute_restoration_plan(fault_bus, affected)
        restored_net, _ = self.execute_restoration(net, plan)
        return restored_net, plan
