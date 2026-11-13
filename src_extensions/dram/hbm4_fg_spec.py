"""
hbm4_fg_spec.py — Fine-Grained Activation (ACT_FG) DRAM Spec for HBM4
======================================================================
Extends HBM4 DRAM specification with Fine-Grained Activation (ACT_FG):
- Standard HBM4: 8000 Mbps, 0.500 ns clock (2.0 GHz controller), 8-Hi stack
  tFAW = 30 CK (60 ticks), tRRDS = 5 CK (10 ticks), tRRDL = 7 CK (14 ticks).
- Fine-Grained HBM4 (Pillar 1):
  tFAW_FG = 22 CK (44 ticks, -27% latency constraint)
  tRRDS_FG = 3 CK (6 ticks)
  tRRDL_FG = 5 CK (10 ticks)
  Activation energy reduced by 60% (E_ACT_FG = 0.40 * E_ACT) for 256B sub-row.

EEL 6938 — HBM Thermal Scheduler
Michael Castiglia & Gabriel Martin | Fall 2026 | UCF
"""

import sys
import os
from typing import Dict, Any

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAMULATOR_ROOT = os.path.join(PROJECT_ROOT, "submodules", "ramulator2")
RAMULATOR_PYTHON = os.path.join(RAMULATOR_ROOT, "python")

if RAMULATOR_ROOT not in sys.path:
    sys.path.insert(0, RAMULATOR_ROOT)
if RAMULATOR_PYTHON not in sys.path:
    sys.path.insert(0, RAMULATOR_PYTHON)

import ramulator
from ramulator.dram.hbm4 import HBM4


class HBM4FineGrained(HBM4):
    """
    HBM4 DRAM standard extension with Fine-Grained Activation (ACT_FG).
    """
    name = "HBM4"

    FAW_SCALE = 0.75
    RRDS_SCALE = 0.75
    RRDL_SCALE = 0.75
    E_ACT_SCALE = 0.40

    ROW_SIZE_BYTES = 1024
    SUBROW_SIZE_BYTES = 256
    SUBROWS_PER_ROW = 4

    timing_presets = {
        "HBM4_8000Mbps": dict(
            HBM4.timing_presets["HBM4_8000Mbps"],
            nFAW=int(30 * 0.75),    # 22 CK cycles (44 half-CK ticks)
            nRRDS=int(5 * 0.75),   # 3 CK cycles (6 ticks)
            nRRDL=int(7 * 0.75),   # 5 CK cycles (10 ticks)
        ),
        "HBM4_16000Mbps": dict(
            HBM4.timing_presets["HBM4_16000Mbps"],
            nFAW=int(60 * 0.75),   # 45 CK cycles (90 ticks)
            nRRDS=int(10 * 0.75),  # 7 CK cycles (14 ticks)
            nRRDL=int(14 * 0.75),  # 10 CK cycles (20 ticks)
        ),
    }

    def __init__(self, org_preset: str = "HBM4_32Gb_8Hi", timing_preset: str = "HBM4_8000Mbps", **kwargs):
        super().__init__(org_preset=org_preset, timing_preset=timing_preset, **kwargs)
        self.fine_grained = True

    @classmethod
    def get_activation_energy_pJ(cls, nominal_energy_pJ: float = 1450.0) -> float:
        return nominal_energy_pJ * cls.E_ACT_SCALE


def verify_hbm4_timing() -> bool:
    import tests.controller_scheduling.harness as cs

    print("Verifying HBM4 Fine-Grained Timing Constraints...")
    stock_dram = HBM4(org_preset="HBM4_32Gb_8Hi", timing_preset="HBM4_8000Mbps")
    stock_dut = cs.ControllerUnderTest.make_hbm34(stock_dram)

    fg_dram = HBM4FineGrained(org_preset="HBM4_32Gb_8Hi", timing_preset="HBM4_8000Mbps")
    fg_dut = cs.ControllerUnderTest.make_hbm34(fg_dram)

    for i in range(5):
        addr = stock_dut.addr_vec(PseudoChannel=0, Sid=i // 4, BankGroup=i % 2, Bank=(i * 2) % 8, Row=200 + i, Column=0)
        stock_dut.priority_send("ACT", addr)
        fg_dut.priority_send("ACT", addr)

    stock_history = stock_dut.run_until_idle(max_ticks=200)
    fg_history = fg_dut.run_until_idle(max_ticks=200)

    stock_acts = [c for c in stock_history if c.command == "ACT"]
    fg_acts = [c for c in fg_history if c.command == "ACT"]

    stock_delta = stock_acts[4].clk - stock_acts[0].clk
    fg_delta = fg_acts[4].clk - fg_acts[0].clk

    print(f"  Stock HBM4 tFAW delta: {stock_delta} ticks (nominal: {stock_dut.timings['nFAW']})")
    print(f"  FG HBM4 tFAW delta:    {fg_delta} ticks (nominal: {fg_dut.timings['nFAW']})")

    assert stock_delta == 60, f"Expected 60 ticks, got {stock_delta}"
    assert fg_delta == 44, f"Expected 44 ticks, got {fg_delta}"
    assert fg_delta < stock_delta, "Fine-Grained HBM4 tFAW must be shorter than stock"

    print("HBM4 FINE-GRAINED VERIFICATION PASSED!\n")
    return True


if __name__ == "__main__":
    verify_hbm4_timing()
