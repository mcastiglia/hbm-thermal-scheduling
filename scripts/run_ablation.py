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
    temp_files: List[str] = []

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

    tasks: List[Dict[str, Any]] = []
    for cfg_name, cfg_path in active_configs:
        for trace_name, trace_path in TRACES:
            run_out_csv = os.path.join(
                PROJECT_ROOT, "results", f"tmp_{cfg_name}_{trace_name}.csv"
            )
            temp_files.append(run_out_csv)
            tasks.append({
                "cfg_name": cfg_name,
                "cfg_path": cfg_path,
                "trace_name": trace_name,
                "trace_path": trace_path,
                "epochs": epochs,
                "epoch_cycles": epoch_cycles,
                "out_csv": run_out_csv,
            })

    t0_all = time.time()

    if actual_jobs > 1:
        print(f"\nLaunching {total_runs} simulation tasks across {actual_jobs} worker processes...")
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=actual_jobs) as pool:
            completed_count = 0
            for name, ok, elapsed, res in pool.imap_unordered(_simulation_worker, tasks):
                completed_count += 1
                if ok:
                    print(f"  [{completed_count:2d}/{total_runs}] ✓ Completed {name} in {elapsed:.1f} s")
                else:
                    print(f"  [{completed_count:2d}/{total_runs}] ✗ FAILED {name}: {res}")
    else:
        # Serial fallback
        for idx, task in enumerate(tasks, 1):
            print(f"\n[{idx}/{total_runs}] Running {task['cfg_name']} on {task['trace_name']} ...")
            _simulation_worker(task)

    # Consolidate individual CSV runs into master ablation_results.csv
    print("\nConsolidating results into master ablation CSV...")
    file_exists = os.path.exists(output_csv) and append
    mode = "a" if append else "w"
    header_written = file_exists
    total_records = 0

    with open(output_csv, mode, newline="") as master_f:
        master_writer = csv.writer(master_f)

        for tmp_file in temp_files:
            if not os.path.exists(tmp_file):
                continue
            with open(tmp_file, "r") as tf:
                reader = csv.reader(tf)
                header = next(reader, None)
                if not header_written and header:
                    master_writer.writerow(header)
                    header_written = True

                for row in reader:
                    master_writer.writerow(row)
                    total_records += 1

            # Clean up temporary individual CSV
            try:
                os.remove(tmp_file)
            except OSError:
                pass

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
