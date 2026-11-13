"""
hbm4_fb_spec.py — Folded Banks (FB-HBM) DRAM Specification for HBM4
=====================================================================
Implements the 3D Folded Banks (FB-HBM) architecture based on:
Adhinarayanan et al., "Folded Banks: 3D-Stacked HBM Design for Fine-Grained
Random-Access Bandwidth", ISCA 2025 (Table 1, FB-HBM & Iso-HBM4).

Key Architectural Characteristics of Folded Banks:
---------------------------------------------------
1. Vertical Bank Subarray Folding:
   In traditional planar HBM, all subarrays of a bank reside on a single DRAM layer.
   In Folded Banks (FB-HBM), subarrays of a bank are distributed ("folded") vertically
   across multiple DRAM layers in the 3D stack via fine-pitch TSVs and hybrid bonding.

2. Fine-Grained Activation (64B/32B MAT Granularity):
   Instead of activating a 1KB/2KB row across all bitlines, an access activates only
   a single 64B memory array tile (MAT) on the target layer.
   - Dynamic Activation Energy: E_ACT_FB = 435 pJ (0.30 * nominal 1450 pJ)
   - Transfer size: 64B atom.

3. Core Timing Reductions (ISCA '25 Table 1):
   - tFAW: 16 ns (32 CK cycles vs. 60 CK nominal HBM4, -47% latency)
   - tRRDS / tRRDL: 2 ns (4 CK cycles vs. 6/10 CK nominal HBM4)
   - tCCDL: 2 ns (4 CK cycles vs. 10 CK nominal HBM4)
   - tRCDRD / tRP / tCL: 16 ns (32 CK cycles)
   - tRAS: 29 ns (58 CK cycles)

4. Base Logic Die Offloading:
   Command, control, and global sense amplifiers are offloaded to the base logic die,
   introducing a nominal base die dissipation P_base ≈ 0.35 W.

EEL 6938 — HBM Thermal Scheduler
Michael Castiglia & Gabriel Martin | Fall 2026 | UCF
"""

import sys
import os
from typing import Dict, Any, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAMULATOR_ROOT = os.path.join(PROJECT_ROOT, "submodules", "ramulator2")
RAMULATOR_PYTHON = os.path.join(RAMULATOR_ROOT, "python")

if RAMULATOR_ROOT not in sys.path:
    sys.path.insert(0, RAMULATOR_ROOT)
if RAMULATOR_PYTHON not in sys.path:
    sys.path.insert(0, RAMULATOR_PYTHON)

import ramulator
from ramulator.dram.hbm4 import HBM4


class HBM4FoldedBanks(HBM4):
    """
    HBM4 DRAM standard extension with 3D Folded Banks (FB-HBM).
    Subarrays are distributed vertically across DRAM layers and activated at 64B granularity.
    """
    name = "HBM4"

    # Energy scaling factors
    E_ACT_NOMINAL_PJ = 1450.0
    E_ACT_SCALE = 0.30       # 64B MAT activation consumes ~30% of full-row activation
    E_ACT_FB_PJ = 435.0      # 1450 * 0.30

    # Base Logic Die power offload (W)
    P_BASE_DIE_W = 0.35

    # Timing parameters from ISCA '25 Table 1 (at tCK = 500 ps / 2.0 GHz)
    timing_presets = {
        "HBM4_8000Mbps_folded_banks": {
            **HBM4.timing_presets["HBM4_8000Mbps"],
            "nRCDRD": 32,   # 16 ns
            "nRP": 32,      # 16 ns
            "nRAS": 58,     # 29 ns
            "nCL": 32,      # 16 ns
            "nFAW": 32,     # 16 ns (32 CK / 64 ticks, vs 60 CK nominal)
            "nRRDS": 4,     # 2 ns (4 CK / 8 ticks, vs 6 CK nominal)
            "nRRDL": 4,     # 2 ns (4 CK / 8 ticks, vs 10 CK nominal)
            "nCCDL": 4,     # 2 ns (4 CK / 8 ticks, vs 10 CK nominal)
        },
        "HBM4_8000Mbps_folded_banks_baseline": HBM4.timing_presets["HBM4_8000Mbps_folded_banks_baseline"],
    }

    def __init__(
        self,
        org_preset: str = "HBM4_32Gb_8Hi",
        timing_preset: str = "HBM4_8000Mbps_folded_banks",
        num_layers: int = 8,
        **kwargs
    ):
        super().__init__(org_preset=org_preset, timing_preset=timing_preset, **kwargs)
        self.num_layers = num_layers
        self.is_folded_banks = True

    @classmethod
    def get_activation_energy_pJ(cls, nominal_energy_pJ: float = 1450.0) -> float:
        """Return dynamic energy in pJ for a 64B Folded Bank activation."""
        return nominal_energy_pJ * cls.E_ACT_SCALE

    @staticmethod
    def map_folded_layer(sid: int, bank: int, row: int, num_layers: int = 8) -> int:
        """
        Map address coordinates to physical vertical DRAM layer in a Folded Bank architecture.
        In FB-HBM, the rows of each bank are partitioned into subarrays (MATs) across the 8 layers:
        Subarray index = (row // 2048) % num_layers.
        The physical layer is determined by the subarray vertical placement.
        """
        subarray_idx = (row // 2048) % num_layers
        # Vertical folding distributes bank rows across stack layers
        folded_layer = (sid * 4 + bank + subarray_idx) % num_layers
        return folded_layer


def verify_folded_banks_timing():
    """Verify Folded Banks timing constraints using Ramulator controller harness."""
    import tests.controller_scheduling.harness as cs

    print("Verifying HBM4 Folded Banks (FB-HBM) Timing Constraints...")
    stock_dram = HBM4(org_preset="HBM4_32Gb_8Hi", timing_preset="HBM4_8000Mbps")
    stock_dut = cs.ControllerUnderTest.make_hbm34(stock_dram)

    fb_dram = HBM4FoldedBanks(org_preset="HBM4_32Gb_8Hi", timing_preset="HBM4_8000Mbps_folded_banks")
    fb_dut = cs.ControllerUnderTest.make_hbm34(fb_dram)

    # Issue 5 ACT commands to different banks
    for i in range(5):
        addr = stock_dut.addr_vec(PseudoChannel=0, Sid=i // 4, BankGroup=i % 2, Bank=(i * 2) % 8, Row=100 + i, Column=0)
        stock_dut.priority_send("ACT", addr)
        fb_dut.priority_send("ACT", addr)

    stock_history = stock_dut.run_until_idle(max_ticks=200)
    fb_history = fb_dut.run_until_idle(max_ticks=200)

    stock_acts = [c for c in stock_history if c.command == "ACT"]
    fb_acts = [c for c in fb_history if c.command == "ACT"]

    stock_faw = stock_acts[4].clk - stock_acts[0].clk
    fb_faw = fb_acts[4].clk - fb_acts[0].clk

    print(f"  Stock HBM4 tFAW:        {stock_faw} ticks (nFAW={stock_dut.timings['nFAW']})")
    print(f"  Folded Banks FB-HBM tFAW: {fb_faw} ticks (nFAW={fb_dut.timings['nFAW']})")

    assert stock_faw == 60, f"Expected 60 ticks for stock, got {stock_faw}"
    assert fb_faw == 64, f"Expected 64 ticks for FB-HBM, got {fb_faw}"
    print("Folded Banks timing verification PASSED!\n")


if __name__ == "__main__":
    verify_folded_banks_timing()
