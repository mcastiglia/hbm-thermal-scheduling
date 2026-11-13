#!/usr/bin/env python3
"""
run_simulation.py — Epoch-based Closed-Loop / Open-Loop Simulation Driver
========================================================================
Orchestrates cycle-accurate HBM simulation, power evaluation with Ayna,
3D RC thermal solver integration, and closed-loop thermal scheduler feedback.

Closed-Loop Sequence (Pillar 3):
--------------------------------
    for epoch in range(N_EPOCHS):
        sim.run_cycles(EPOCH_CYCLES)
        power_per_layer = ayna.get_layer_power()
        temps = rc_solver.step(power_per_layer)
        if thermal_feedback:
            for layer_id, T in enumerate(temps):
                ctrl.set_layer_trefi(layer_id, trefi_policy(T))
            addr_mapper.update_remap_table(rc_solver.get_dram_mesh())
        ayna.reset_epoch_counters()

Outputs:
--------
Per-epoch, per-layer power, temperature, and command counts written to CSV:
    config, trace, epoch, layer, power_W, temp_C, num_act, num_rd, num_wr, num_ref

EEL 6938 — HBM Thermal Scheduler
Michael Castiglia & Gabriel Martin | Fall 2026 | UCF
"""

import sys
import os
import argparse
import csv
import time
import yaml
import numpy as np
from typing import List, Dict, Any, Tuple, Optional

# Add submodules and project root to Python search path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAMULATOR_ROOT = os.path.join(PROJECT_ROOT, "submodules", "ramulator2")
RAMULATOR_PYTHON = os.path.join(RAMULATOR_ROOT, "python")

sys.path.insert(0, RAMULATOR_PYTHON)
sys.path.insert(0, RAMULATOR_ROOT)
sys.path.insert(0, PROJECT_ROOT)

import ramulator
import ramulator.power
import tests.controller_scheduling.harness as cs
from thermal_engine.rc_stack_solver import RCStackSolver3D, RCStackSolver1D
from src_extensions.controller.thermal_hbm34 import (
    ThermalAwareController,
    ThermalRefreshPolicy,
)
from src_extensions.addr_mapper.tpamap_hbm import ThermallyProtectedAddressMapper
from src_extensions.dram.hbm3_fg_spec import HBM3FineGrained
from src_extensions.dram.hbm4_fg_spec import HBM4FineGrained
from src_extensions.dram.hbm4_fb_spec import HBM4FoldedBanks
from ramulator.dram.hbm4 import HBM4
from ramulator.dram.hbm3 import HBM3


class HBM3Simulation:
    """
    Simulation wrapper around Ramulator 2.1 HBM3/HBM4 memory controller.
    Streams memory requests from trace files, applies address remapping,
    and executes cycle ticks.
    """

    def __init__(
        self,
        trace_path: str,
        standard: str = "HBM4",
        org_preset: str = "HBM4_32Gb_8Hi",
        timing_preset: str = "HBM4_8000Mbps",
        addr_mapper: Optional[ThermallyProtectedAddressMapper] = None,
        thermal_ctrl: Optional[ThermalAwareController] = None,
        fine_grained_act: bool = False,
        folded_banks: bool = False,
    ):
        self.trace_path = trace_path
        self.standard = standard.upper()
        self.is_hbm4 = (self.standard == "HBM4")
        self.org_preset = org_preset
        self.timing_preset = timing_preset
        self.addr_mapper = addr_mapper
        self.thermal_ctrl = thermal_ctrl
        self.fine_grained_act = fine_grained_act
        self.folded_banks = folded_banks

        self.num_layers = 8
        self.num_bgs = 4

        # Epoch command counters per layer (8 layers)
        self.epoch_act = [0] * self.num_layers
        self.epoch_rd = [0] * self.num_layers
        self.epoch_wr = [0] * self.num_layers
        self.epoch_ref = [0] * self.num_layers

        # Instantiate DRAM spec (Stock vs Fine-Grained ACT_FG vs Folded Banks FB-HBM)
        if self.is_hbm4:
            if self.folded_banks:
                self.dram = HBM4FoldedBanks(
                    org_preset=org_preset,
                    timing_preset=timing_preset,
                )
            elif self.fine_grained_act:
                self.dram = HBM4FineGrained(
                    org_preset=org_preset,
                    timing_preset=timing_preset,
                )
            else:
                self.dram = HBM4(
                    org_preset=org_preset,
                    timing_preset=timing_preset,
                )
        else:
            if self.fine_grained_act:
                self.dram = HBM3FineGrained(
                    org_preset=org_preset,
                    timing_preset=timing_preset,
                )
            else:
                self.dram = HBM3(
                    org_preset=org_preset,
                    timing_preset=timing_preset,
                )

        # Wire up Ayna power model plugin
        self.ayna_plugin = ramulator.controller_plugin.Ayna(
            power=ramulator.power.ayna_power()
        )

        # Instantiate Controller Under Test
        self.dut = cs.ControllerUnderTest.make_hbm34(
            self.dram,
            refresh_manager=ramulator.refresh_manager.AllBank(),
            row_policy=ramulator.row_policy.Open(),
            addr_mapper=ramulator.addr_mapper.PassThroughAddrMapper(),
            controller_plugins=[self.ayna_plugin],
        )

        # Trace loading and request streaming state
        self.requests: List[Tuple[str, List[int], int, int]] = []
        self._load_trace(trace_path)
        self.req_ptr = 0
        self.total_trace_reqs = len(self.requests)

        self.current_cycle = 0

    def _load_trace(self, path: str):
        """Preload trace requests into memory."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Trace file not found: {path}")

        print(f"[trace] Loading trace: {path} (DRAM: {self.standard}) ...")
        t0 = time.time()
        with open(path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 2:
                    continue
                op = "Read" if parts[0] == "R" else "Write"
                ch, pc, sid, bg, bk, row, col = map(int, parts[1].split(","))

                # Native HBM4 vs Folded Banks vs HBM3 topology mapping
                if self.is_hbm4:
                    hbm_bg = bg % 2
                    hbm_bk = bk % 8
                    bg_quadrant = hbm_bg * 2 + (hbm_bk // 4)  # 4 thermal quadrants (0..3)
                    if self.folded_banks:
                        flat_bank = hbm_bg * 8 + hbm_bk
                        layer = HBM4FoldedBanks.map_folded_layer(sid, flat_bank, row, self.num_layers)
                    else:
                        layer = (sid * 4 + bg_quadrant) % self.num_layers
                else:
                    hbm_bg = bg % 4
                    hbm_bk = bk % 4
                    bg_quadrant = hbm_bg
                    layer = (sid * 4 + bg_quadrant) % self.num_layers

                # Build address vector
                addr = self.dut.addr_vec(
                    Channel=ch,
                    PseudoChannel=pc,
                    Sid=sid,
                    BankGroup=hbm_bg,
                    Bank=hbm_bk,
                    Row=row,
                    Column=col,
                )
                self.requests.append((op, addr, layer, bg_quadrant))

        t1 = time.time()
        print(f"[trace] Loaded {len(self.requests):,} requests in {t1 - t0:.2f} s")

    def run_cycles(self, cycles: int):
        """
        Advance the simulation by the specified number of controller clock cycles.
        Pushes pending requests into the controller queue and monitors command dispatch.
        """
        end_cycle = self.current_cycle + cycles

        while self.current_cycle < end_cycle:
            # 1. Advance thermal controller cycle timers (per-layer refresh)
            if self.thermal_ctrl is not None:
                due_refreshes = self.thermal_ctrl.tick_cycle()
                for l in due_refreshes:
                    self.epoch_ref[l] += 1

            # 2. Try to enqueue next request from trace
            if self.req_ptr < self.total_trace_reqs:
                op, addr, layer, bg = self.requests[self.req_ptr]

                # Apply TPAMAP dynamic bank remapping if active
                if self.addr_mapper is not None and self.addr_mapper.active_remaps_count > 0:
                    dst_layer, dst_bg = self.addr_mapper.remap(layer, bg)
                    if (dst_layer, dst_bg) != (layer, bg):
                        new_addr = list(addr)
                        new_addr[2] = dst_layer // 4  # Sid (0 or 1)
                        if self.is_hbm4:
                            orig_bk = addr[4]
                            new_addr[3] = dst_bg // 2                       # BankGroup (0 or 1 in HBM4)
                            new_addr[4] = (dst_bg % 2) * 4 + (orig_bk % 4)  # Bank (0..7 in HBM4)
                        else:
                            new_addr[3] = dst_bg                            # BankGroup (0..3 in HBM3)
                        addr = new_addr

                try:
                    self.dut.send_request(op, addr)
                    self.req_ptr += 1
                except RuntimeError:
                    # Request buffer currently full; retry next cycle
                    pass
            else:
                self.req_ptr = 0

            # 3. Advance controller by one cycle tick
            issued_commands = self.dut.tick()
            self.current_cycle += 1

            # 4. Track issued commands per DRAM layer
            for cmd in issued_commands:
                if len(cmd.addr_vec) >= 4:
                    sid = cmd.addr_vec[2]
                    bg = cmd.addr_vec[3]
                    bk = cmd.addr_vec[4]
                    if sid != -1 and bg != -1:
                        if self.is_hbm4:
                            flat_bank = bg * 8 + (bk if bk != -1 else 0)
                            if self.folded_banks:
                                row = cmd.addr_vec[5] if len(cmd.addr_vec) >= 6 and cmd.addr_vec[5] != -1 else 0
                                layer = HBM4FoldedBanks.map_folded_layer(sid, flat_bank, row, self.num_layers)
                            else:
                                layer = (sid * 4 + (flat_bank // 4)) % self.num_layers
                        else:
                            layer = (sid * 4 + bg) % self.num_layers
                        c_name = cmd.command
                        if c_name == "ACT":
                            self.epoch_act[layer] += 1
                        elif c_name in ("RD", "RDA"):
                            self.epoch_rd[layer] += 1
                        elif c_name in ("WR", "WRA"):
                            self.epoch_wr[layer] += 1
                        elif c_name in ("REFab", "REFpb"):
                            self.epoch_ref[layer] += 1

    def reset_epoch_counters(self):
        """Reset per-layer command counters for the next epoch window."""
        self.epoch_act = [0] * self.num_layers
        self.epoch_rd = [0] * self.num_layers
        self.epoch_wr = [0] * self.num_layers
        self.epoch_ref = [0] * self.num_layers


# Alias for HBM3/HBM4
HBMSimulation = HBM3Simulation


class AynaEpochPowerModel:
    """
    Computes per-layer power consumption over each simulation epoch based
    on Ayna's empirical characterization for HBM3 / HBM4.
    """

    def __init__(self, sim: HBM3Simulation, stack_channels: int = 8):
        self.sim = sim
        self.stack_channels = stack_channels

        is_hbm4 = getattr(sim, "is_hbm4", True)
        is_fg = getattr(sim, "fine_grained_act", False)
        is_fb = getattr(sim, "folded_banks", False)

        if is_hbm4:
            # HBM4 parameters (8000 Mbps, 0.500 ns clock)
            self.t_ck_ns = 0.500
            base_act = 1450.0
            if is_fb:
                self.E_ACT_pJ = base_act * HBM4FoldedBanks.E_ACT_SCALE
                self.base_power_W = HBM4FoldedBanks.P_BASE_DIE_W
            elif is_fg:
                self.E_ACT_pJ = base_act * HBM4FineGrained.E_ACT_SCALE
                self.base_power_W = 0.0
            else:
                self.E_ACT_pJ = base_act
                self.base_power_W = 0.0
            self.E_RD_pJ = 920.0
            self.E_WR_pJ = 610.0
            self.E_REF_pJ = 2800.0
            self.P_BG_PER_LAYER_W = (0.175 / 8.0) * self.stack_channels
        else:
            self.base_power_W = 0.0
            # HBM3 parameters (6400 Mbps, 0.625 ns clock)
            self.t_ck_ns = 0.625
            base_act = 1713.3
            self.E_ACT_pJ = base_act * (HBM3FineGrained.E_ACT_SCALE if is_fg else 1.0)
            self.E_RD_pJ = 1088.0
            self.E_WR_pJ = 707.5
            self.E_REF_pJ = 3262.3
            self.P_BG_PER_LAYER_W = (0.15664 / 8.0) * self.stack_channels

    def get_layer_power(
        self,
        epoch_cycles: int = 50000,
        t_ck_ns: Optional[float] = None,
        epoch_duration_s: Optional[float] = None,
    ) -> List[float]:
        """
        Calculate active average power in Watts for each of the 8 DRAM layers.
        Uses active cycle duration (epoch_cycles * t_ck) to accurately reflect
        the dynamic power during memory execution.
        """
        actual_t_ck = t_ck_ns if t_ck_ns is not None else self.t_ck_ns
        active_time_s = (
            epoch_duration_s
            if epoch_duration_s is not None
            else (epoch_cycles * actual_t_ck * 1e-9)
        )
        power_per_layer = []

        for l in range(self.sim.num_layers):
            n_act = self.sim.epoch_act[l]
            n_rd = self.sim.epoch_rd[l]
            n_wr = self.sim.epoch_wr[l]
            n_ref = self.sim.epoch_ref[l]

            e_dyn_channel_pJ = (
                n_act * self.E_ACT_pJ
                + n_rd * self.E_RD_pJ
                + n_wr * self.E_WR_pJ
                + n_ref * self.E_REF_pJ
            )

            e_dyn_stack_J = (e_dyn_channel_pJ * 1e-12) * self.stack_channels
            p_dyn_W = e_dyn_stack_J / active_time_s if active_time_s > 0 else 0.0
            p_total_layer_W = p_dyn_W + self.P_BG_PER_LAYER_W
            power_per_layer.append(p_total_layer_W)

        return power_per_layer

    def reset_epoch_counters(self):
        """Clear epoch command counters in the simulation."""
        self.sim.reset_epoch_counters()


def run_simulation(
    config_path: str,
    trace_override: Optional[str] = None,
    epochs_override: Optional[int] = None,
    epoch_cycles_override: Optional[int] = None,
    output_csv_override: Optional[str] = None,
):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    config_name = cfg.get("name", "config0_baseline")
    trace_file = trace_override or cfg["simulation"].get("trace", "traces/stream.trace")
    num_epochs = epochs_override or cfg["simulation"].get("num_epochs", 100)
    epoch_cycles = epoch_cycles_override or cfg["simulation"].get("epoch_cycles", 50000)
    output_csv = output_csv_override or cfg["simulation"].get(
        "output_csv", f"results/{config_name}_results.csv"
    )

    dram_cfg = cfg.get("dram", {})
    standard = dram_cfg.get("standard", "HBM4").upper()
    fine_grained_act = dram_cfg.get("fine_grained_act", False)
    folded_banks = dram_cfg.get("folded_banks", False)
    policy_cfg = cfg.get("policy", {})
    thermal_feedback_enabled = policy_cfg.get("thermal_feedback", False)
    trefi_scaling_enabled = policy_cfg.get("trefi_scaling", False)
    tpamap_enabled = policy_cfg.get("tpamap_remap", False)

    if not os.path.isabs(trace_file):
        trace_file = os.path.join(PROJECT_ROOT, trace_file)

    if not os.path.isabs(output_csv):
        output_csv = os.path.join(PROJECT_ROOT, output_csv)

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    default_org = "HBM4_32Gb_8Hi" if standard == "HBM4" else "HBM3_8Gb_8hi"
    default_timing = "HBM4_8000Mbps_folded_banks" if folded_banks else ("HBM4_8000Mbps" if standard == "HBM4" else "HBM3_6400Mbps")

    print("=" * 65)
    print("  HBM Thermal Scheduler — Simulation Run")
    print("=" * 65)
    print(f"  Configuration:    {config_name}")
    print(f"  DRAM Standard:    {standard}")
    print(f"  Folded Banks (FB):{'ENABLED (3D Subarray Folding + 64B MAT)' if folded_banks else 'DISABLED'}")
    print(f"  Fine-Grained ACT: {'ENABLED (ACT_FG: 256B sub-row)' if fine_grained_act else 'DISABLED (Stock: 1KB row)'}")
    print(f"  Thermal Feedback: {'ENABLED (Closed-Loop)' if thermal_feedback_enabled else 'DISABLED (Open-Loop)'}")
    print(f"  Trace File:       {os.path.basename(trace_file)}")
    print(f"  Total Epochs:     {num_epochs:,}")
    print(f"  Epoch Cycles:     {epoch_cycles:,} cycles")
    print(f"  Results CSV:      {output_csv}")
    print("=" * 65)

    # 1. Initialize optional thermal controller & address mapper for closed loop
    thermal_ctrl = (ThermalAwareController(
            num_layers=8,
            threshold_warm_C=policy_cfg.get("threshold_warm_C", 70.0),
            threshold_hot_C=policy_cfg.get("threshold_hot_C", 80.0),
        )
        if trefi_scaling_enabled
        else None
    )

    addr_mapper = (
        ThermallyProtectedAddressMapper(
            num_layers=8,
            num_bgs=4,
            hotspot_threshold_C=policy_cfg.get("threshold_warm_C", 70.0),
            destination_max_C=policy_cfg.get(
                "remap_destination_max_C", 75.0
            ),
            min_cooling_delta_C=policy_cfg.get(
                "remap_min_cooling_delta_C", 3.0
            ),
        )
        if tpamap_enabled
        else None
    )

    # 2. Initialize Simulator & Power Model
    sim = HBM3Simulation(
        trace_path=trace_file,
        standard=standard,
        org_preset=dram_cfg.get("org_preset", default_org),
        timing_preset=dram_cfg.get("timing_preset", default_timing),
        addr_mapper=addr_mapper,
        thermal_ctrl=thermal_ctrl,
        fine_grained_act=fine_grained_act,
        folded_banks=folded_banks,
    )
    ayna = AynaEpochPowerModel(sim, stack_channels=8)

    th_cfg = cfg.get("thermal", {})
    epoch_dt = th_cfg.get("dt", 0.05)
    rc_solver = RCStackSolver3D(
        num_dram_layers=th_cfg.get("num_dram_layers", 8),
        num_bgs=th_cfg.get("num_bgs", 4),
        r_th_layer_1d=th_cfg.get("r_th_layer", 0.5),
        c_th_layer_1d=th_cfg.get("c_th_layer", 0.2),
        r_th_sink_1d=th_cfg.get("r_th_sink", 0.5),
        r_th_lat=th_cfg.get("r_th_lat", 2.0),
        t_amb=th_cfg.get("t_amb", 65.0),
        dt=epoch_dt,
    )

    trace_name = os.path.basename(trace_file)

    csv_file = open(output_csv, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(
        [
            "config",
            "trace",
            "epoch",
            "layer",
            "power_W",
            "temp_C",
            "num_act",
            "num_rd",
            "num_wr",
            "num_ref",
            "remapped_accesses",
        ]
    )

    max_temp_overall = 0.0
    start_time = time.time()

    print("\nRunning simulation epochs...")
    # ── Closed-Loop / Open-Loop Epoch Execution Loop ─────────────────
    for epoch in range(num_epochs):
        remaps_before = (
            addr_mapper.total_remapped_accesses
            if addr_mapper is not None
            else 0
        )

        # 1. Run simulation for the epoch duration
        sim.run_cycles(epoch_cycles)

        remaps_after = (
            addr_mapper.total_remapped_accesses
            if addr_mapper is not None
            else 0
        )

        epoch_remapped_accesses = remaps_after - remaps_before

        # 2. Extract per-layer power from Ayna (based on active cycle duration)
        power_per_layer = ayna.get_layer_power(epoch_cycles=epoch_cycles)

        # 3. Step 3D RC thermal network (with base logic die power offload)
        rc_solver.step(power_per_layer, base_power=getattr(ayna, "base_power_W", 0.0))
        layer_max_temps = rc_solver.get_layer_max_temperatures()
        mesh_temps = rc_solver.get_dram_mesh()

        # 4. Closed-Loop Thermal Feedback Write-Back
        if thermal_feedback_enabled:
            # Adjust per-layer refresh rate (nREFI scaling)
            if thermal_ctrl is not None:
                thermal_ctrl.update_temperatures(layer_max_temps)

            # Update TPAMAP hot-bank address remapping table
            if addr_mapper is not None:
                addr_mapper.update_remap_table(mesh_temps)
                stats = addr_mapper.get_remap_statistics()

                print(
                    f"  [TPAMAP epoch {epoch}] "
                    f"rules={stats['active_rules']} "
                    f"unique_dst={stats['unique_destinations']} "
                    f"collisions={stats['destination_collisions']} "
                    f"self_maps={stats['self_mappings']} "
                    f"into_sources={stats['mapping_into_source']}"
                )
                
        # 5. Record telemetry to CSV
        for layer_id in range(sim.num_layers):
            csv_writer.writerow(
                [
                    config_name,
                    trace_name,
                    epoch,
                    layer_id,
                    f"{power_per_layer[layer_id]:.5f}",
                    f"{layer_max_temps[layer_id]:.3f}",
                    sim.epoch_act[layer_id],
                    sim.epoch_rd[layer_id],
                    sim.epoch_wr[layer_id],
                    sim.epoch_ref[layer_id],
                    epoch_remapped_accesses,
                ]
            )

        peak_t_epoch = max(layer_max_temps)
        if peak_t_epoch > max_temp_overall:
            max_temp_overall = peak_t_epoch

        # Progress reporting
        if (epoch + 1) % max(1, num_epochs // 10) == 0 or epoch == num_epochs - 1:
            avg_power = sum(power_per_layer)
            remap_info = (
                f" | Remaps: {addr_mapper.total_remapped_accesses}"
                if addr_mapper is not None
                else ""
            )
            print(
                f"  [Epoch {epoch+1:4d}/{num_epochs}]  "
                f"Cycle: {sim.current_cycle:8,}  |  "
                f"Peak Temp: {peak_t_epoch:5.2f} °C  |  "
                f"Stack Power: {avg_power:5.2f} W{remap_info}"
            )

        # 6. Reset epoch accumulators
        ayna.reset_epoch_counters()

    csv_file.close()
    elapsed = time.time() - start_time

    print("\n" + "=" * 65)
    print("  Simulation Completed Successfully")
    print("=" * 65)
    print(f"  Total Simulated Cycles: {sim.current_cycle:,}")
    print(f"  Wall-Clock Elapsed:     {elapsed:.2f} s ({num_epochs / elapsed:.1f} epochs/s)")
    print(f"  Peak Junction Temp:     {max_temp_overall:.2f} °C")
    print(f"  Results Saved To:       {output_csv}")
    print("=" * 65 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Run HBM Thermal Scheduler simulation with Ramulator 2.1 & Ayna"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config0_baseline.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--trace",
        type=str,
        default=None,
        help="Override trace file (e.g. traces/stream.trace)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of simulation epochs",
    )
    parser.add_argument(
        "--epoch-cycles",
        type=int,
        default=None,
        help="Override cycles per epoch",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=None,
        help="Override output results CSV file",
    )

    args = parser.parse_args()

    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = os.path.join(PROJECT_ROOT, config_path)

    run_simulation(
        config_path=config_path,
        trace_override=args.trace,
        epochs_override=args.epochs,
        epoch_cycles_override=args.epoch_cycles,
        output_csv_override=args.output_csv,
    )


if __name__ == "__main__":
    main()
