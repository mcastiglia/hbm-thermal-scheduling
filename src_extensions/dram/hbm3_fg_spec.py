"""
hbm3_fg_spec.py — Fine-Grained Activation (ACT_FG) DRAM Specification
======================================================================
Implements Pillar 1 of the closed-loop HBM thermal scheduler architecture:
Sub-row activation with relaxed timing constraints (tFAW_FG = 0.75 * tFAW)
and reduced dynamic activation energy (E_ACT_FG = 0.40 * E_ACT).

Architecture:
-------------
- Standard HBM3 activates an entire 1KB row per bank, charging all bitlines
  and consuming ~1713 pJ per activation.
- Under fine-grained activation (ACT_FG), each 1KB row is segmented into 4 x 256B
  sub-rows. Only the targeted sub-row's local sense amplifiers are energized.
- Benefits:
  1. 60% reduction in dynamic activation energy (E_ACT_FG = 685.32 pJ).
  2. 25% tighter Four-Activation Window: tFAW_FG = 18 CK (36 half-CK ticks)
     vs standard tFAW = 24 CK (48 ticks).
  3. Reduced row-to-row activation delay: tRRDS_FG = 3 CK (6 ticks),
     tRRDL_FG = 4 CK (8 ticks).

EEL 6938 — HBM Thermal Scheduler
Michael Castiglia & Gabriel Martin | Fall 2026 | UCF
"""

import sys
import os
import math
from typing import Dict, Any, Tuple

# Ensure Ramulator packages are in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAMULATOR_ROOT = os.path.join(PROJECT_ROOT, "submodules", "ramulator2")
RAMULATOR_PYTHON = os.path.join(RAMULATOR_ROOT, "python")

if RAMULATOR_ROOT not in sys.path:
    sys.path.insert(0, RAMULATOR_ROOT)
if RAMULATOR_PYTHON not in sys.path:
    sys.path.insert(0, RAMULATOR_PYTHON)

import ramulator
from ramulator.dram.hbm3 import HBM3


class HBM3FineGrained(HBM3):
    """
    HBM3 DRAM standard extension with Fine-Grained Activation (ACT_FG).
    
    Subclasses stock ramulator.dram.HBM3 while dynamically overriding timing
    presets and constraints to reflect sub-row activation physics without
    modifying the underlying Ramulator submodule git repository.
    """
    # Keep standard name 'HBM3' so the C++ DRAMSpec factory creates the correct device
    name = "HBM3"

    # Scaling factors for Fine-Grained Activation (Pillar 1)
    FAW_SCALE = 0.75       # tFAW_FG = 0.75 * tFAW (18 CK vs 24 CK)
    RRDS_SCALE = 0.75      # tRRDS_FG = 0.75 * tRRDS (3 CK vs 4 CK)
    RRDL_SCALE = 0.80      # tRRDL_FG = 0.80 * tRRDL (4 CK vs 5 CK)
    E_ACT_SCALE = 0.40     # 60% activation energy reduction (256B vs 1KB row)

    # Sub-row organization
    ROW_SIZE_BYTES = 1024
    SUBROW_SIZE_BYTES = 256
    SUBROWS_PER_ROW = 4

    timing_presets = {
        "HBM3_6400Mbps": dict(
            HBM3.timing_presets["HBM3_6400Mbps"],
            nFAW=int(24 * 0.75),    # 18 CK cycles (36 ticks)
            nRRDS=int(4 * 0.75),   # 3 CK cycles (6 ticks)
            nRRDL=int(5 * 0.80),   # 4 CK cycles (8 ticks)
        ),
    }

    def __init__(self, org_preset: str = "HBM3_8Gb_8hi", timing_preset: str = "HBM3_6400Mbps", **kwargs):
        super().__init__(org_preset=org_preset, timing_preset=timing_preset, **kwargs)
        self.fine_grained = True

    @classmethod
    def get_subrow_index(cls, column_addr: int) -> int:
        """
        Determine which of the 4 sub-rows (0..3) a column address falls into.
        Each column transfer is 32 bytes (BL8 x 32-bit pseudo-channel).
        """
        byte_offset = (column_addr * 32) % cls.ROW_SIZE_BYTES
        return byte_offset // cls.SUBROW_SIZE_BYTES

    @classmethod
    def get_activation_energy_pJ(cls, nominal_energy_pJ: float = 1713.3) -> float:
        """Return the fine-grained activation energy (pJ)."""
        return nominal_energy_pJ * cls.E_ACT_SCALE


def verify_timing_constraints() -> bool:
    """
    Self-test unit test:
    Verify that HBM3FineGrained correctly enforces tFAW_FG = 36 ticks
    vs stock HBM3 tFAW = 48 ticks on 5 back-to-back activations.
    """
    import tests.controller_scheduling.harness as cs

    print("Running Fine-Grained HBM3 Timing Verification Test...")

    # 1. Stock HBM3
    stock_dram = HBM3(org_preset="HBM3_8Gb_8hi", timing_preset="HBM3_6400Mbps")
    stock_dut = cs.ControllerUnderTest.make_hbm34(stock_dram)
    for i in range(5):
        addr = stock_dut.addr_vec(PseudoChannel=0, Sid=i // 4, BankGroup=i % 4, Bank=(i * 2) % 4, Row=100 + i, Column=0)
        stock_dut.priority_send("ACT", addr)
    stock_history = stock_dut.run_until_idle(max_ticks=200)
    stock_acts = [cmd for cmd in stock_history if cmd.command == "ACT"]
    stock_faw_ticks = stock_acts[4].clk - stock_acts[0].clk

    # 2. Fine-Grained HBM3
    fg_dram = HBM3FineGrained(org_preset="HBM3_8Gb_8hi", timing_preset="HBM3_6400Mbps")
    fg_dut = cs.ControllerUnderTest.make_hbm34(fg_dram)
    for i in range(5):
        addr = fg_dut.addr_vec(PseudoChannel=0, Sid=i // 4, BankGroup=i % 4, Bank=(i * 2) % 4, Row=100 + i, Column=0)
        fg_dut.priority_send("ACT", addr)
    fg_history = fg_dut.run_until_idle(max_ticks=200)
    fg_acts = [cmd for cmd in fg_history if cmd.command == "ACT"]
    fg_faw_ticks = fg_acts[4].clk - fg_acts[0].clk

    print(f"  Stock tFAW delta:        {stock_faw_ticks} ticks (nominal: {stock_dut.timings['nFAW']})")
    print(f"  Fine-Grained tFAW delta: {fg_faw_ticks} ticks (nominal: {fg_dut.timings['nFAW']})")

    assert stock_faw_ticks == 48, f"Expected 48 ticks, got {stock_faw_ticks}"
    assert fg_faw_ticks == 36, f"Expected 36 ticks, got {fg_faw_ticks}"
    assert fg_faw_ticks < stock_faw_ticks, "Fine-Grained tFAW must be strictly shorter than stock"

    # Energy verification
    nominal_e = 1713.3
    fg_e = HBM3FineGrained.get_activation_energy_pJ(nominal_e)
    assert abs(fg_e - 685.32) < 1e-2, f"Expected 685.32 pJ, got {fg_e}"

    print(f"  Nominal E_ACT:           {nominal_e:.1f} pJ")
    print(f"  Fine-Grained E_ACT:      {fg_e:.2f} pJ (-60.0%)")
    print("ALL FINE-GRAINED SPEC VERIFICATION CHECKS PASSED!\n")
    return True


if __name__ == "__main__":
    verify_timing_constraints()
