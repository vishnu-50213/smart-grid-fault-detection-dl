"""
Fault Simulator for IEEE 33-Bus Distribution Network
=====================================================
Supports: Single-Line-to-Ground (SLG), Line-to-Line (LL),
          Three-Phase (3PH), and High-Impedance Fault (HIF).
"""

import numpy as np
import pandapower as pp
from typing import Dict, List, Tuple, Optional
from enum import IntEnum

from src.grid.ieee33bus import build_ieee33bus, run_powerflow, get_state_vector


class FaultType(IntEnum):
    NO_FAULT   = 0
    SLG        = 1   # Single-Line-to-Ground
    LL         = 2   # Line-to-Line
    THREE_PHASE = 3  # Balanced 3-phase fault
    HIF        = 4   # High-Impedance Fault


FAULT_NAMES = {
    FaultType.NO_FAULT:    "No Fault",
    FaultType.SLG:         "Single-Line-to-Ground",
    FaultType.LL:          "Line-to-Line",
    FaultType.THREE_PHASE: "Three-Phase",
    FaultType.HIF:         "High-Impedance Fault",
}


class FaultSimulator:
    """
    Simulates electrical faults on the IEEE 33-bus system by adding
    fault impedance loads or short-circuit shunts to target buses.
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.net = build_ieee33bus()
        self._fault_load_idx: Optional[int] = None
        self._active_fault: Optional[FaultType] = None
        self._fault_bus: Optional[int] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def inject_fault(
        self,
        bus_id: int,
        fault_type: FaultType,
        fault_impedance_ohm: float = 0.01,
    ) -> bool:
        """
        Inject a fault at bus_id.

        Args:
            bus_id:              Target bus index (1-32, bus 0 is slack)
            fault_type:          FaultType enum value
            fault_impedance_ohm: Fault path resistance in ohms

        Returns:
            True if power flow converged after fault injection.
        """
        self.clear_fault()

        vn_kv   = self.net.bus.at[bus_id, "vn_kv"]
        z_base  = (vn_kv ** 2) / 100.0          # base impedance (100 MVA)
        z_pu    = fault_impedance_ohm / z_base

        if fault_type == FaultType.SLG:
            # Single phase: 1/3 of total short-circuit power
            p_fault = (vn_kv ** 2) / (3.0 * fault_impedance_ohm + 1e-9) / 1e6  # MW
            q_fault = 0.0

        elif fault_type == FaultType.LL:
            # Two-phase fault: sqrt(3)/2 × SLG power
            p_fault = (np.sqrt(3) / 2) * (vn_kv ** 2) / (fault_impedance_ohm + 1e-9) / 1e6
            q_fault = 0.0

        elif fault_type == FaultType.THREE_PHASE:
            # Balanced 3-phase: full short circuit
            p_fault = (vn_kv ** 2) / (fault_impedance_ohm + 1e-9) / 1e6
            q_fault = p_fault * 0.1  # small reactive component

        elif fault_type == FaultType.HIF:
            # High-impedance: small current, difficult to detect
            z_hif   = max(fault_impedance_ohm, 50.0)   # HIF ≥ 50 Ω
            p_fault = (vn_kv ** 2) / (z_hif * 1e6)
            q_fault = 0.0

        else:
            return run_powerflow(self.net)

        # Clamp to reasonable values
        p_fault = min(p_fault, 5.0)

        self._fault_load_idx = pp.create_load(
            self.net, bus=bus_id,
            p_mw=p_fault, q_mvar=q_fault,
            name=f"Fault@Bus{bus_id}_{fault_type.name}"
        )
        self._active_fault = fault_type
        self._fault_bus    = bus_id

        return run_powerflow(self.net)

    def clear_fault(self) -> None:
        """Remove active fault and re-run power flow."""
        if self._fault_load_idx is not None:
            self.net.load.drop(index=self._fault_load_idx, inplace=True)
            self._fault_load_idx = None
            self._active_fault   = None
            self._fault_bus      = None
            run_powerflow(self.net)

    def generate_fault_dataset(
        self,
        n_samples: int = 5000,
        window_size: int = 10,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate a labeled dataset of pre-fault and fault measurements.

        Each sample = window_size consecutive state vectors stacked.
        Labels are FaultType integer values.

        Args:
            n_samples:   Total number of samples (all classes combined)
            window_size: Time steps per sample (for LSTM input)

        Returns:
            X: shape (n_samples, window_size, state_dim)
            y: shape (n_samples,)  integer labels
        """
        n_classes    = len(FaultType)
        per_class    = n_samples // n_classes
        fault_types  = list(FaultType)
        # Faultable buses (exclude slack bus 0)
        buses        = list(range(1, 33))

        X_list: List[np.ndarray] = []
        y_list: List[int]        = []

        # --- No-fault samples ---
        self._reset_network()
        ok = run_powerflow(self.net)
        if ok:
            base_state = get_state_vector(self.net)
            for _ in range(per_class):
                noise = self.rng.normal(0, 0.001, (window_size, len(base_state)))
                X_list.append(
                    np.tile(base_state, (window_size, 1)).astype(np.float32) + noise
                )
                y_list.append(int(FaultType.NO_FAULT))

        # --- Fault samples ---
        for ft in fault_types[1:]:  # skip NO_FAULT
            count = 0
            attempts = 0
            while count < per_class and attempts < per_class * 3:
                attempts += 1
                bus_id = int(self.rng.choice(buses))
                z_ohm  = float(self.rng.uniform(0.001, 2.0)) if ft != FaultType.HIF \
                         else float(self.rng.uniform(50.0, 200.0))

                self._reset_network()
                converged = self.inject_fault(bus_id, ft, z_ohm)
                if not converged:
                    continue

                fault_state = get_state_vector(self.net)
                self._reset_network()
                ok = run_powerflow(self.net)
                if not ok:
                    continue
                pre_state = get_state_vector(self.net)

                # Build window: first half pre-fault, second half fault
                half = window_size // 2
                window = np.vstack([
                    np.tile(pre_state,   (half, 1)),
                    np.tile(fault_state, (window_size - half, 1)),
                ]).astype(np.float32)
                noise = self.rng.normal(0, 0.002, window.shape)
                X_list.append(window + noise)
                y_list.append(int(ft))
                count += 1

        X = np.stack(X_list, axis=0)   # (n_samples, window_size, state_dim)
        y = np.array(y_list, dtype=np.int64)
        return X, y

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _reset_network(self) -> None:
        """Rebuild network from scratch to clear any fault state."""
        self.net = build_ieee33bus()
        self._fault_load_idx = None
        self._active_fault   = None
        self._fault_bus      = None
