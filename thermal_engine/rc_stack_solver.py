"""
rc_stack_solver.py — 1D and 3D RC Thermal Network Solvers for HBM Stacks
========================================================================
Implements cycle/epoch-accurate thermal solvers for High Bandwidth Memory (HBM)
using compact resistance-capacitance (RC) networks solved via unconditionally
stable Backward-Euler integration.

Solvers Included:
-----------------
1. RCStackSolver1D:
   Vertical 1D thermal chain with 8 DRAM layers + Base Logic Die + Heatsink.
2. RCStackSolver3D:
   Full 3D thermal mesh with 8 DRAM layers x 4 Bank Groups (32 nodes) +
   Base Logic Die (4 quadrants) = 36 nodes total.
   Models vertical conduction through TSVs/microbumps and lateral heat spreading
   across adjacent bank groups within each silicon die.

Mathematical Formulation:
-------------------------
The thermal dynamic equation is:
    C * (dT / dt) = -G * (T - T_amb) + P(t)

Discretized using implicit Backward-Euler with epoch step dt:
    (C / dt + G) * T^{t+1} = (C / dt) * T^t + G * T_amb + P^{t+1}

Analytical Steady-State:
    T_ss = T_amb + G^{-1} * P

EEL 6938 — HBM Thermal Scheduler
Michael Castiglia & Gabriel Martin | Fall 2026 | UCF
"""

import numpy as np
from typing import List, Union, Optional, Tuple, Dict


class RCStackSolver1D:
    """
    1D Vertical RC Thermal Network Solver for an 8-layer HBM stack + Base Logic Die.
    """

    def __init__(
        self,
        num_dram_layers: int = 8,
        r_th_layer: float = 0.5,    # K/W between adjacent DRAM layers
        c_th_layer: float = 0.2,    # J/K per DRAM layer
        r_th_base: float = 0.5,     # K/W between Base Die and DRAM Layer 0
        c_th_base: float = 0.2,     # J/K for Base Die
        r_th_sink: float = 0.5,     # K/W from top DRAM Layer to heatsink
        t_amb: float = 25.0,        # Ambient / Heatsink temperature (°C)
        dt: float = 0.001,          # Epoch time step in seconds (1 ms default)
    ):
        self.num_dram_layers = num_dram_layers
        self.total_nodes = 1 + num_dram_layers  # Node 0 = Base Die, Nodes 1..8 = DRAM 0..7

        self.r_th_layer = r_th_layer
        self.c_th_layer = c_th_layer
        self.r_th_base = r_th_base
        self.c_th_base = c_th_base
        self.r_th_sink = r_th_sink
        self.t_amb = t_amb
        self.dt = dt

        self._build_matrices()
        self.T = np.full(self.total_nodes, self.t_amb, dtype=np.float64)

    def _build_matrices(self):
        N = self.total_nodes
        self.G = np.zeros((N, N), dtype=np.float64)

        # 1. Base Die (node 0) <-> DRAM Layer 0 (node 1)
        g_base = 1.0 / self.r_th_base
        self.G[0, 0] += g_base
        self.G[0, 1] -= g_base
        self.G[1, 0] -= g_base
        self.G[1, 1] += g_base

        # 2. Adjacent DRAM Layers (node i <-> node i+1)
        g_layer = 1.0 / self.r_th_layer
        for i in range(1, self.num_dram_layers):
            u, v = i, i + 1
            self.G[u, u] += g_layer
            self.G[u, v] -= g_layer
            self.G[v, u] -= g_layer
            self.G[v, v] += g_layer

        # 3. Top DRAM Layer (node N-1) <-> Heatsink
        g_sink = 1.0 / self.r_th_sink
        self.G[N - 1, N - 1] += g_sink

        self.C = np.full(N, self.c_th_layer, dtype=np.float64)
        self.C[0] = self.c_th_base

        self.A = np.diag(self.C) / self.dt + self.G
        self.A_inv = np.linalg.inv(self.A)

    def get_resistance_to_sink(self, layer_id: int) -> float:
        if not (0 <= layer_id < self.num_dram_layers):
            raise ValueError(f"layer_id must be in 0..{self.num_dram_layers-1}, got {layer_id}")
        layers_above = (self.num_dram_layers - 1) - layer_id
        return self.r_th_sink + layers_above * self.r_th_layer

    def reset(self, initial_temp: Optional[float] = None):
        temp = self.t_amb if initial_temp is None else initial_temp
        self.T.fill(temp)

    def step(
        self,
        power_per_layer: Union[List[float], np.ndarray],
        base_power: float = 0.0,
    ) -> List[float]:
        power_arr = np.asarray(power_per_layer, dtype=np.float64)
        P = np.zeros(self.total_nodes, dtype=np.float64)

        if len(power_arr) == self.num_dram_layers:
            P[0] = base_power
            P[1:] = power_arr
        elif len(power_arr) == self.total_nodes:
            P[:] = power_arr
        else:
            raise ValueError(
                f"Expected power vector of length {self.num_dram_layers} or {self.total_nodes}, "
                f"got {len(power_arr)}"
            )

        theta_current = self.T - self.t_amb
        rhs = (self.C / self.dt) * theta_current + P
        theta_next = self.A_inv @ rhs

        self.T = self.t_amb + theta_next
        return self.get_layer_temperatures()

    def get_layer_temperatures(self) -> List[float]:
        return self.T[1:].tolist()

    def get_base_temperature(self) -> float:
        return float(self.T[0])

    def get_all_temperatures(self) -> np.ndarray:
        return self.T.copy()

    def compute_steady_state(
        self,
        power_per_layer: Union[List[float], np.ndarray],
        base_power: float = 0.0,
    ) -> np.ndarray:
        power_arr = np.asarray(power_per_layer, dtype=np.float64)
        P = np.zeros(self.total_nodes, dtype=np.float64)
        if len(power_arr) == self.num_dram_layers:
            P[0] = base_power
            P[1:] = power_arr
        elif len(power_arr) == self.total_nodes:
            P[:] = power_arr

        theta_ss = np.linalg.solve(self.G, P)
        return self.t_amb + theta_ss


class RCStackSolver3D:
    """
    3D RC Thermal Network Solver for an 8-layer HBM stack.
    Mesh: 9 vertical levels (1 Base Logic Die + 8 DRAM Layers) x 4 Bank Groups = 36 nodes.
    Models vertical conduction through TSVs/microbumps and lateral heat spreading.
    """

    def __init__(
        self,
        num_dram_layers: int = 8,
        num_bgs: int = 4,
        r_th_layer_1d: float = 0.5,    # 1D layer resistance (K/W)
        c_th_layer_1d: float = 0.2,    # 1D layer capacitance (J/K)
        r_th_sink_1d: float = 0.5,     # 1D heatsink resistance (K/W)
        r_th_lat: float = 2.0,         # Lateral thermal resistance between adjacent BGs (K/W)
        t_amb: float = 25.0,           # Ambient temperature (°C)
        dt: float = 0.001,             # Epoch time step in seconds (1 ms default)
    ):
        self.num_dram_layers = num_dram_layers
        self.num_bgs = num_bgs
        self.num_levels = 1 + num_dram_layers  # Level 0 = Base Die, Levels 1..8 = DRAM Layers 0..7
        self.total_nodes = self.num_levels * self.num_bgs  # 36 nodes

        self.r_th_lat = r_th_lat
        self.t_amb = t_amb
        self.dt = dt

        # Scaled vertical resistances & capacitances for each quadrant
        self.r_vert = r_th_layer_1d * self.num_bgs  # 2.0 K/W per bank-group column
        self.r_sink = r_th_sink_1d * self.num_bgs    # 2.0 K/W per top bank group to sink
        self.c_node = c_th_layer_1d / self.num_bgs   # 0.05 J/K per node

        # 2x2 lateral planar adjacency:
        # BG 0 - BG 1
        #   |      |
        # BG 2 - BG 3
        self.neighbors: Dict[int, List[int]] = {
            0: [1, 2],
            1: [0, 3],
            2: [0, 3],
            3: [1, 2],
        }

        self._build_matrices()
        self.T = np.full(self.total_nodes, self.t_amb, dtype=np.float64)

    def node_id(self, level: int, bg: int) -> int:
        """Map (level, bankgroup) to a 1D linear node index [0..35]."""
        return level * self.num_bgs + bg

    def _build_matrices(self):
        N = self.total_nodes
        self.G = np.zeros((N, N), dtype=np.float64)

        g_lat = 1.0 / self.r_th_lat
        g_vert = 1.0 / self.r_vert
        g_sink = 1.0 / self.r_sink

        # 1. Lateral conductances within each vertical level
        for lvl in range(self.num_levels):
            for bg in range(self.num_bgs):
                u = self.node_id(lvl, bg)
                for nbr in self.neighbors[bg]:
                    if nbr > bg:  # avoid double counting symmetric resistor
                        v = self.node_id(lvl, nbr)
                        self.G[u, u] += g_lat
                        self.G[u, v] -= g_lat
                        self.G[v, u] -= g_lat
                        self.G[v, v] += g_lat

        # 2. Vertical conductances between adjacent levels
        for lvl in range(self.num_levels - 1):
            for bg in range(self.num_bgs):
                u = self.node_id(lvl, bg)
                v = self.node_id(lvl + 1, bg)
                self.G[u, u] += g_vert
                self.G[u, v] -= g_vert
                self.G[v, u] -= g_vert
                self.G[v, v] += g_vert

        # 3. Top level (DRAM Layer 7, level 8) connected to heatsink boundary
        top_lvl = self.num_levels - 1
        for bg in range(self.num_bgs):
            u = self.node_id(top_lvl, bg)
            self.G[u, u] += g_sink

        # Capacitance vector
        self.C = np.full(N, self.c_node, dtype=np.float64)

        # Precompute Backward-Euler stepping matrix
        self.A = np.diag(self.C) / self.dt + self.G
        self.A_inv = np.linalg.inv(self.A)

    def reset(self, initial_temp: Optional[float] = None):
        temp = self.t_amb if initial_temp is None else initial_temp
        self.T.fill(temp)

    def step(
        self,
        power_map: Union[List[float], np.ndarray],
        base_power: float = 0.0,
        dt: Optional[float] = None,
    ) -> np.ndarray:
        """
        Advance 3D thermal state by dt using implicit Backward-Euler.

        Parameters:
        -----------
        power_map: Power distribution. Can be:
            - 2D array of shape (8, 4): power in Watts for each (layer, bg).
            - 1D array of shape (8,): power in Watts per layer (distributed evenly across 4 BGs).
            - 1D array of shape (36,): full node power vector [P_base_bg0..3, P_l0_bg0..3, ...].
        base_power: Power in Watts for the base logic die (distributed across 4 quadrants).
        dt: Measured duration in seconds for this step, including partial final epochs.

        Returns:
        --------
        2D numpy array of shape (8, 4) of DRAM layer temperatures in °C.
        """
        if dt is not None and dt != self.dt:
            if not np.isfinite(dt) or dt <= 0:
                raise ValueError("Thermal step duration must be finite and positive")
            self.dt = dt
            self._build_matrices()
        power_arr = np.asarray(power_map, dtype=np.float64)
        P = np.zeros(self.total_nodes, dtype=np.float64)

        if power_arr.ndim == 2 and power_arr.shape == (self.num_dram_layers, self.num_bgs):
            for bg in range(self.num_bgs):
                P[self.node_id(0, bg)] = base_power / self.num_bgs
            for l in range(self.num_dram_layers):
                for bg in range(self.num_bgs):
                    P[self.node_id(1 + l, bg)] = power_arr[l, bg]

        elif power_arr.ndim == 1 and len(power_arr) == self.num_dram_layers:
            for bg in range(self.num_bgs):
                P[self.node_id(0, bg)] = base_power / self.num_bgs
            for l in range(self.num_dram_layers):
                for bg in range(self.num_bgs):
                    P[self.node_id(1 + l, bg)] = power_arr[l] / self.num_bgs

        elif power_arr.ndim == 1 and len(power_arr) == self.total_nodes:
            P[:] = power_arr
        else:
            raise ValueError(
                f"Unexpected power_map shape: {power_arr.shape}. "
                f"Expected (8, 4), (8,), or ({self.total_nodes},)"
            )

        theta_current = self.T - self.t_amb
        rhs = (self.C / self.dt) * theta_current + P
        theta_next = self.A_inv @ rhs

        self.T = self.t_amb + theta_next
        return self.get_dram_mesh()

    def get_dram_mesh(self) -> np.ndarray:
        """Return (8, 4) array of temperatures (°C) for all DRAM layers and bank groups."""
        dram_temps = np.zeros((self.num_dram_layers, self.num_bgs), dtype=np.float64)
        for l in range(self.num_dram_layers):
            for bg in range(self.num_bgs):
                dram_temps[l, bg] = self.T[self.node_id(1 + l, bg)]
        return dram_temps

    def get_layer_max_temperatures(self) -> List[float]:
        """Return maximum temperature (°C) for each of the 8 DRAM layers."""
        dram_mesh = self.get_dram_mesh()
        return np.max(dram_mesh, axis=1).tolist()

    def get_layer_avg_temperatures(self) -> List[float]:
        """Return average temperature (°C) for each of the 8 DRAM layers."""
        dram_mesh = self.get_dram_mesh()
        return np.mean(dram_mesh, axis=1).tolist()

    def get_hotspot_info(self) -> Tuple[int, int, float]:
        """
        Identify the peak junction hotspot across the 3D stack.
        Returns: (layer_id, bankgroup_id, peak_temperature_C)
        """
        dram_mesh = self.get_dram_mesh()
        idx = np.unravel_index(np.argmax(dram_mesh), dram_mesh.shape)
        layer_id, bg_id = int(idx[0]), int(idx[1])
        return layer_id, bg_id, float(dram_mesh[layer_id, bg_id])

    def compute_steady_state(
        self,
        power_map: Union[List[float], np.ndarray],
        base_power: float = 0.0,
    ) -> np.ndarray:
        """Analytical solution of the 3D steady-state temperature profile."""
        power_arr = np.asarray(power_map, dtype=np.float64)
        P = np.zeros(self.total_nodes, dtype=np.float64)

        if power_arr.ndim == 2 and power_arr.shape == (self.num_dram_layers, self.num_bgs):
            for bg in range(self.num_bgs):
                P[self.node_id(0, bg)] = base_power / self.num_bgs
            for l in range(self.num_dram_layers):
                for bg in range(self.num_bgs):
                    P[self.node_id(1 + l, bg)] = power_arr[l, bg]
        elif power_arr.ndim == 1 and len(power_arr) == self.num_dram_layers:
            for bg in range(self.num_bgs):
                P[self.node_id(0, bg)] = base_power / self.num_bgs
            for l in range(self.num_dram_layers):
                for bg in range(self.num_bgs):
                    P[self.node_id(1 + l, bg)] = power_arr[l] / self.num_bgs
        elif power_arr.ndim == 1 and len(power_arr) == self.total_nodes:
            P[:] = power_arr

        theta_ss = np.linalg.solve(self.G, P)
        T_full = self.t_amb + theta_ss

        dram_mesh = np.zeros((self.num_dram_layers, self.num_bgs), dtype=np.float64)
        for l in range(self.num_dram_layers):
            for bg in range(self.num_bgs):
                dram_mesh[l, bg] = T_full[self.node_id(1 + l, bg)]
        return dram_mesh


# Default alias pointing to the enhanced 3D solver
RCStackSolver = RCStackSolver3D


# ── Unit Test & Validation ─────────────────────────────────────────────

def validate_3d_solver() -> Tuple[bool, str]:
    """
    Validate 3D RC Thermal Solver:
    1. Uniform Power Collapse Test:
       Uniform power must collapse exactly to the validated 1D model (4.00 K rise).
    2. Hotspot & Lateral Heat Spreading Test:
       Concentrated power at Layer 4, BG 0 must create a hotspot with heat
       spreading laterally to BG 1, BG 2, and BG 3.
    """
    solver3d = RCStackSolver3D(
        num_dram_layers=8,
        num_bgs=4,
        r_th_layer_1d=0.5,
        c_th_layer_1d=0.2,
        r_th_sink_1d=0.5,
        r_th_lat=2.0,
        t_amb=25.0,
        dt=0.001,
    )

    # Test 1: Uniform 2W at Layer 4 (0.5 W per BG)
    p_uniform = np.zeros((8, 4))
    p_uniform[4, :] = 0.5
    ss_uniform = solver3d.compute_steady_state(p_uniform)
    max_rise_uni = np.max(ss_uniform[4, :]) - solver3d.t_amb
    min_rise_uni = np.min(ss_uniform[4, :]) - solver3d.t_amb
    test1_pass = np.isclose(max_rise_uni, 4.0, atol=1e-5) and np.isclose(min_rise_uni, 4.0, atol=1e-5)

    # Test 2: Hotspot: 2W in BG 0 of Layer 4
    p_hotspot = np.zeros((8, 4))
    p_hotspot[4, 0] = 2.0
    ss_hot = solver3d.compute_steady_state(p_hotspot)

    bg0_t = ss_hot[4, 0]
    bg1_t = ss_hot[4, 1]
    bg2_t = ss_hot[4, 2]
    bg3_t = ss_hot[4, 3]

    # Lateral spreading assertions:
    # Hotspot node (BG 0) is hottest
    # Direct neighbors (BG 1 and BG 2) receive equal heat
    # Diagonal neighbor (BG 3) receives indirect heat
    test2_pass = (
        (bg0_t > bg1_t)
        and np.isclose(bg1_t, bg2_t, atol=1e-6)
        and (bg1_t > bg3_t)
        and (bg3_t > solver3d.t_amb)
    )

    all_passed = bool(test1_pass and test2_pass)

    report_lines = [
        "=" * 65,
        "  RCStackSolver3D — Validation Suite",
        "=" * 65,
        "  Test 1: Uniform 2.0 W at Layer 4 (1D Equivalence Collapse):",
        f"    Expected Layer 4 Rise:   4.0000 K",
        f"    Computed Layer 4 Rise:   {max_rise_uni:.4f} K",
        f"    Result:                  {'✓ PASS' if test1_pass else '✗ FAIL'}",
        "  ───────────────────────────────────────────────────────────────",
        "  Test 2: Hotspot 2.0 W at Layer 4, Bank Group 0 (Lateral Spreading):",
        f"    Hotspot (BG 0) Temp:     {bg0_t:.2f} °C (Rise: {bg0_t - solver3d.t_amb:.2f} K)",
        f"    Adjacent (BG 1) Temp:    {bg1_t:.2f} °C (Rise: {bg1_t - solver3d.t_amb:.2f} K)",
        f"    Adjacent (BG 2) Temp:    {bg2_t:.2f} °C (Rise: {bg2_t - solver3d.t_amb:.2f} K)",
        f"    Diagonal (BG 3) Temp:    {bg3_t:.2f} °C (Rise: {bg3_t - solver3d.t_amb:.2f} K)",
        f"    Result:                  {'✓ PASS' if test2_pass else '✗ FAIL'}",
        "=" * 65,
        f"  Overall Validation:        {'✓ ALL TESTS PASSED' if all_passed else '✗ FAILED'}",
        "=" * 65,
    ]
    return all_passed, "\n".join(report_lines)


if __name__ == "__main__":
    passed, report = validate_3d_solver()
    print(report)
