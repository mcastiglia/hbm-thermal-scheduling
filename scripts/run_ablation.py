"""
run_ablation.py — Full Architectural Ablation Suite for HBM Thermal Scheduler
=============================================================================
Sweeps 6 architectural configurations across 3 workload traces in parallel or serial:
  Configurations:
    1. config0_baseline       — Standard HBM4 open-loop baseline
    2. config1_pillar1_fg     — Fine-Grained ACT_FG (sub-row activation)
    3. config3_pillar3_therm   — Closed-Loop Thermal Scheduler (nREFI + CKE + TPAMAP)
    4. config4_full_synergy   — Fine-Grained + Thermal Synergy
    5. config5_folded_banks   — 3D Folded Banks (FB-HBM ISCA 2025, 64B MAT, open-loop)
    6. config6_fb_synergy     — Folded Banks + Closed-Loop Thermal Synergy

  Workload Traces:
    1. stream.trace           — High spatial locality, sequential streaming
    2. gups.trace             — HPC RandomAccess, zero row locality, high bank collision
    3. llm_kvcache.trace      — Write-heavy attention KV-cache append

  Total runs: 6 configs x 3 traces = 18 simulation experiments.
  Multiprocessing: Fully parallelized across CPU cores using fork multiprocessing.

EEL 6938 — Advanced Memory Architecture
Michael Castiglia & Gabriel Martin | Fall 2026 | UCF
"""

import os
import sys
import argparse
import time
import csv
import multiprocessing as mp
from contextlib import nullcontext
from tempfile import TemporaryDirectory
from typing import List, Dict, Tuple, Optional, Any

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from scripts.run_simulation import run_simulation


CONFIGS = [
    ("config0_baseline", os.path.join(PROJECT_ROOT, "configs", "config0_baseline.yaml")),
    ("config1_pillar1_fg", os.path.join(PROJECT_ROOT, "configs", "config1_pillar1_fg.yaml")),
    ("config3_pillar3_therm", os.path.join(PROJECT_ROOT, "configs", "config3_pillar3_therm.yaml")),
    ("config4_full_synergy", os.path.join(PROJECT_ROOT, "configs", "config4_full_synergy.yaml")),
    ("config5_folded_banks", os.path.join(PROJECT_ROOT, "configs", "config5_folded_banks.yaml")),
    ("config6_fb_synergy", os.path.join(PROJECT_ROOT, "configs", "config6_fb_synergy.yaml")),
]

TRACES = [
    ("stream.trace", os.path.join(PROJECT_ROOT, "traces", "stream.trace")),
    ("gups.trace", os.path.join(PROJECT_ROOT, "traces", "gups.trace")),
    ("llm_kvcache.trace", os.path.join(PROJECT_ROOT, "traces", "llm_kvcache.trace")),
]


def _simulation_worker(task: Dict[str, Any]) -> Tuple[str, bool, float, str]:
    """Execute a single simulation experiment in an isolated child process."""
    cfg_name = task["cfg_name"]
    cfg_path = task["cfg_path"]
    trace_name = task["trace_name"]
    trace_path = task["trace_path"]
    epochs = task["epochs"]
    epoch_cycles = task["epoch_cycles"]
    out_csv = task["out_csv"]

    t0 = time.time()
    try:
        run_simulation(
            config_path=cfg_path,
            trace_override=trace_path,
            epochs_override=epochs,
            epoch_cycles_override=epoch_cycles,
            output_csv_override=out_csv,
        )
        elapsed = time.time() - t0
        return (f"{cfg_name} on {trace_name}", True, elapsed, out_csv)
    except Exception as e:
        elapsed = time.time() - t0
        return (f"{cfg_name} on {trace_name}", False, elapsed, str(e))


def run_full_ablation(
    epochs: int = 50,
    epoch_cycles: int = 50000,
    output_csv: str = "results/ablation_results.csv",
    config_filter: Optional[List[str]] = None,
    append: bool = False,
    jobs: int = 1,
):
    if not os.path.isabs(output_csv):
        output_csv = os.path.join(PROJECT_ROOT, output_csv)

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    active_configs = [c for c in CONFIGS if config_filter is None or c[0] in config_filter]
    total_runs = len(active_configs) * len(TRACES)
    actual_jobs = min(jobs, total_runs)

    print("=" * 70)
    print("  HBM ARCHITECTURE SIMULATION — ABLATION SWEEP")
    print("=" * 70)
    print(f"  Configs:      {len(active_configs)} {[c[0] for c in active_configs]}")
    print(f"  Traces:       {len(TRACES)} {[t[0] for t in TRACES]}")
    print(f"  Total Runs:   {total_runs}")
    print(f"  Parallel Jobs:{actual_jobs} worker processes (Multithreaded / Multiprocess)")
    print(f"  Epochs / Run: {epochs}")
    print(f"  Cycles/Epoch: {epoch_cycles:,}")
    print(f"  Output CSV:   {output_csv} ({'APPEND' if append else 'OVERWRITE'})")
    print("=" * 70)

    t0_all = time.time()
    with TemporaryDirectory(prefix="hbm-ablation-") as temp_dir:
        tasks: List[Dict[str, Any]] = []
        for cfg_name, cfg_path in active_configs:
            for trace_name, trace_path in TRACES:
                tasks.append({
                    "cfg_name": cfg_name,
                    "cfg_path": cfg_path,
                    "trace_name": trace_name,
                    "trace_path": trace_path,
                    "epochs": epochs,
                    "epoch_cycles": epoch_cycles,
                    "out_csv": os.path.join(temp_dir, f"{cfg_name}_{trace_name}.csv"),
                })

        if actual_jobs > 1:
            print(f"\nLaunching {total_runs} simulation tasks across {actual_jobs} worker processes...")
            pool_context = mp.get_context("fork").Pool(processes=actual_jobs)
        else:
            pool_context = nullcontext()

        failed_runs = 0
        with pool_context as pool:
            outcomes = pool.imap_unordered(_simulation_worker, tasks) if pool else map(_simulation_worker, tasks)
            for completed_count, (name, ok, elapsed, res) in enumerate(outcomes, 1):
                if ok:
                    print(f"  [{completed_count:2d}/{total_runs}] ✓ Completed {name} in {elapsed:.1f} s")
                else:
                    print(f"  [{completed_count:2d}/{total_runs}] ✗ FAILED {name}: {res}")
                    failed_runs += 1

        if failed_runs:
            raise RuntimeError(f"{failed_runs} of {total_runs} ablation simulations failed")

        print("\nConsolidating results into master ablation CSV...")
        mode = "a" if append else "w"
        header_written = append and os.path.exists(output_csv)
        total_records = 0

        with open(output_csv, mode, newline="") as master_f:
            master_writer = csv.writer(master_f)
            for task in tasks:
                with open(task["out_csv"], newline="") as tf:
                    reader = csv.reader(tf)
                    header = next(reader)
                    if not header_written:
                        master_writer.writerow(header)
                        header_written = True

                    for row in reader:
                        master_writer.writerow(row)
                        total_records += 1

    total_time = time.time() - t0_all
    print("=" * 70)
    print(f"  Ablation Suite Completed in {total_time:.2f} s ({total_runs / total_time:.2f} runs/s)")
    print(f"  Master Results Saved: {output_csv} ({total_records:,} rows)")
    print("=" * 70)


def main():
    default_jobs = min(os.cpu_count() or 4, 16)
    parser = argparse.ArgumentParser(
        description="Run parallel/multithreaded ablation sweep across configurations and traces."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of epochs per simulation run (default: 50)",
    )
    parser.add_argument(
        "--epoch-cycles",
        type=int,
        default=50000,
        help="Cycles per epoch (default: 50000)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/ablation_results.csv",
        help="Consolidated CSV path (default: results/ablation_results.csv)",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=None,
        help="Subset of config names to run (e.g. config0_baseline config5_folded_banks)",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to output CSV rather than overwrite",
    )
    parser.add_argument(
        "-j", "--jobs",
        type=int,
        default=default_jobs,
        help=f"Number of parallel worker processes to use (default: {default_jobs} on this system)",
    )
    args = parser.parse_args()
    if args.configs:
        unknown_configs = set(args.configs) - {name for name, _ in CONFIGS}
        if unknown_configs:
            parser.error(f"unknown configs: {', '.join(sorted(unknown_configs))}")

    run_full_ablation(
        epochs=args.epochs,
        epoch_cycles=args.epoch_cycles,
        output_csv=args.output,
        config_filter=args.configs,
        append=args.append,
        jobs=args.jobs,
    )


if __name__ == "__main__":
    main()
