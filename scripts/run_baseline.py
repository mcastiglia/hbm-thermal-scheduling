#!/usr/bin/env python3
"""
Run the stock HBM4 (or HBM3) baseline simulation with Ayna power model.
Prints per-channel ACT/RD/WR counts and power stats.

Default Target: HBM4 (HBM4_32Gb_8Hi, HBM4_8000Mbps)

EEL 6938 — HBM Thermal Scheduler
Michael Castiglia & Gabriel Martin | Fall 2026 | UCF
"""

import sys
import os
import random
import argparse

# Point Python at Ramulator 2.1's Python package
RAMULATOR_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "submodules", "ramulator2")
RAMULATOR_PATH = os.path.join(RAMULATOR_ROOT, "python")
sys.path.insert(0, RAMULATOR_PATH)
sys.path.insert(0, RAMULATOR_ROOT)

import ramulator
import ramulator.power

# ── Simulation parameters ──────────────────────────────────────────────
SEED          = 42
N_REQUESTS    = 50_000      # memory requests in the trace
TAIL_TICKS    = 50_000      # extra ticks after last request drains the queue
TRACE_PATH    = "/tmp/hbm4_stream_baseline.trace"
READ_FRACTION = 0.75        # 75% reads, 25% writes (STREAM-like)


def generate_stream_trace(path, n_requests, standard="HBM4", seed=SEED):
    """
    Generate a STREAM-like sequential read/write trace matching DRAM topology.
    HBM4_32Gb_8Hi: 1 channel, 2 pc, 2 sid, 2 bg, 8 bank, 16384 rows, 256 cols
    """
    rng = random.Random(seed)
    is_hbm4 = (standard.upper() == "HBM4")
    num_bg = 2 if is_hbm4 else 4
    num_bk = 8 if is_hbm4 else 4
    num_rows = 16384 if is_hbm4 else 8192

    with open(path, "w") as f:
        for i in range(n_requests):
            rw  = "R" if rng.random() < READ_FRACTION else "W"
            bg  = i % num_bg
            bk  = (i // num_bg) % num_bk
            row = (i // (num_bg * num_bk)) % num_rows
            col = i % 256
            pc  = i % 2
            sid = (i // 2) % 2
            f.write(f"{rw} 0,{pc},{sid},{bg},{bk},{row},{col}\n")
    print(f"[trace] Generated {n_requests} requests for {standard} -> {path}")


def build_controller(dram):
    """Wire up HBM34 controller with Ayna power plugin."""
    ayna = ramulator.controller_plugin.Ayna(
        power=ramulator.power.ayna_power()
    )
    ctrl = ramulator.controller.HBM34(
        dram=dram,
        scheduler=ramulator.scheduler.FRFCFS(),
        refresh_manager=ramulator.refresh_manager.AllBank(),
        row_policy=ramulator.row_policy.Open(),
        addr_mapper=ramulator.addr_mapper.PassThroughAddrMapper(),
        controller_plugins=[ayna],
    )
    return ctrl


def print_stats(stats, standard="HBM4"):
    """Print per-channel command counts and Ayna power summary."""
    mem_stats = stats.get("memory_system", stats)
    ctrl_stats = mem_stats.get("controller", {})

    if isinstance(ctrl_stats, dict):
        ctrl_stats = [ctrl_stats]

    print("\n" + "="*60)
    print(f"  {standard} Baseline Simulation Results")
    print("="*60)

    for ch in ctrl_stats:
        ch_id = ch.get("id", "Channel 0")
        print(f"\n── {ch_id} ──────────────────────────────")
        print(f"  Cycles:              {ch.get('cycles', 'N/A'):>12}")
        print(f"  Read  requests:      {ch.get('num_read_reqs_served', 'N/A'):>12}")
        print(f"  Write requests:      {ch.get('num_write_reqs_served', 'N/A'):>12}")
        print(f"  Row hits:            {ch.get('row_hits', 'N/A'):>12}")
        print(f"  Row misses:          {ch.get('row_misses', 'N/A'):>12}")
        print(f"  Row conflicts:       {ch.get('row_conflicts', 'N/A'):>12}")
        print(f"  Avg read latency:    {ch.get('avg_read_latency', 0):.1f} cycles")

        plugins = ch.get("controller_plugin", [])
        if isinstance(plugins, dict):
            plugins = [plugins]
        for plugin in plugins:
            if plugin.get("impl") == "Ayna":
                print(f"\n  ── Ayna Power ──────────────────────")
                print(f"  Total energy:        {plugin.get('E_total', 0):>12.1f} pJ")
                print(f"  Avg power:           {plugin.get('avg_power_mW', 0):>12.1f} mW")
                print(f"  E_act:               {plugin.get('E_act', 0):>12.1f} pJ")
                print(f"  E_RD:                {plugin.get('E_RD', 0):>12.1f} pJ")
                print(f"  E_WR:                {plugin.get('E_WR', 0):>12.1f} pJ")
                print(f"  E_ref_AB:            {plugin.get('E_ref_AB', 0):>12.1f} pJ")
                print(f"  E_bg_act:            {plugin.get('E_bg_act', 0):>12.1f} pJ")

                domain_e = plugin.get("domain_E_total", [])
                if domain_e:
                    print(f"\n  ── Per-Pseudo-Channel Energy ────────")
                    for pc_id, e in enumerate(domain_e):
                        print(f"  PseudoChannel {pc_id}:     {e:>12.1f} pJ")

    channels = ramulator.power.summarize(stats)
    if channels:
        print(f"\n── Power Summary (ramulator.power.summarize) ──────────")
        for ch in channels:
            print(f"  {ch.channel}:")
            print(f"    Total energy:      {ch.energy_pJ:>12.1f} pJ")
            print(f"    Avg power:         {ch.avg_power_mW:>12.1f} mW")
            print(f"    pJ/bit:            {ch.pJ_per_bit:>12.3f}")
            print(f"    Bytes transferred: {ch.bytes_transferred:>12}")

    print("\n" + "="*60)
    print(f"  ✓ SUCCESS — {standard} baseline simulation complete")
    print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Run stock baseline simulation.")
    parser.add_argument("--standard", type=str, default="HBM4", choices=["HBM4", "HBM3"], help="DRAM standard (default: HBM4)")
    args = parser.parse_args()

    standard = args.standard.upper()
    if standard == "HBM4":
        org_preset = "HBM4_32Gb_8Hi"
        timing_preset = "HBM4_8000Mbps"
        dram_factory = ramulator.dram.HBM4
    else:
        org_preset = "HBM3_8Gb_8hi"
        timing_preset = "HBM3_6400Mbps"
        dram_factory = ramulator.dram.HBM3

    print(f"[ramulator] Using: {RAMULATOR_PATH}")
    print(f"[dram]      Standard: {standard} | Org: {org_preset} | Timing: {timing_preset}")

    # 1. Generate trace
    generate_stream_trace(TRACE_PATH, N_REQUESTS, standard=standard)

    # 2. Build DRAM spec
    dram = dram_factory(org_preset=org_preset, timing_preset=timing_preset)

    # 3. Build controller + Ayna
    ctrl = build_controller(dram)

    # 4. Build memory system
    mem = ramulator.memory_system.GenericDRAM(
        clock_ratio=1,
        controllers=[ctrl],
        channel_mapper=ramulator.channel_mapper.PassThroughChannelMapper(),
    )

    # 5. Build frontend (ReadWriteTrace)
    frontend = ramulator.frontend.ReadWriteTrace(
        clock_ratio=1,
        path=TRACE_PATH,
    )

    # 6. Run simulation
    print(f"[sim] Running {N_REQUESTS:,} requests + {TAIL_TICKS:,} tail ticks …")
    sim = ramulator.Simulation(frontend, mem)
    sim.run()
    sim.finalize()

    # 7. Print results
    print_stats(sim.stats, standard=standard)


if __name__ == "__main__":
    main()
