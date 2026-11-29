"""Run the six-configuration Ramulator ablation matrix."""

import os
import sys
import argparse
import time
import csv
import json
from pathlib import Path
import multiprocessing as mp
from contextlib import nullcontext
from tempfile import TemporaryDirectory
from typing import List, Dict, Tuple, Optional, Any

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from scripts.run_simulation import (
    CSV_COLUMNS, LEGACY_EPOCHS, POWER_SCHEMAS, add_workload_arguments, run_simulation,
    workload_overrides, write_json,
)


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
            config_overrides=task["overrides"],
        )
        elapsed = time.time() - t0
        return (f"{cfg_name} on {trace_name}", True, elapsed, out_csv)
    except Exception as e:
        elapsed = time.time() - t0
        return (f"{cfg_name} on {trace_name}", False, elapsed, str(e))


def run_full_ablation(
    epochs: Optional[int] = None,
    epoch_cycles: int = 50000,
    output_csv: Optional[str] = None,
    config_filter: Optional[List[str]] = None,
    append: bool = False,
    jobs: int = 1,
    overrides=None,
    trace_paths=None,
):
    overrides = overrides or {}
    power = overrides.get("power", {})
    model = power.get("model", "ayna")
    schema = POWER_SCHEMAS[model]
    overrides = {**overrides, "power": {**power, "model": model}}
    if epochs is None:
        epochs = LEGACY_EPOCHS if model == "legacy" else 50
    if output_csv is None:
        output_csv = f"results/ablation_{model}.csv"
    if not os.path.isabs(output_csv):
        output_csv = os.path.join(PROJECT_ROOT, output_csv)

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    active_configs = [c for c in CONFIGS if config_filter is None or c[0] in config_filter]
    active_traces = TRACES if trace_paths is None else [(Path(path).name, path) for path in trace_paths]
    if len({name for name, _ in active_traces}) != len(active_traces):
        raise ValueError("Choose distinct trace basenames")
    total_runs = len(active_configs) * len(active_traces)
    if jobs < 1 or total_runs < 1:
        raise ValueError("Choose at least one worker and one configuration/trace pair")
    actual_jobs = min(jobs, total_runs)

    print("=" * 70)
    print("  HBM ARCHITECTURE SIMULATION — ABLATION SWEEP")
    print("=" * 70)
    print(f"  Configs:      {len(active_configs)} {[c[0] for c in active_configs]}")
    print(f"  Traces:       {len(active_traces)} {[t[0] for t in active_traces]}")
    print(f"  Total Runs:   {total_runs}")
    print(f"  Parallel Jobs:{actual_jobs} worker processes (Multithreaded / Multiprocess)")
    print(f"  Power model:  {model}")
    print(f"  Epochs / Run: {epochs}")
    print(f"  Cycles/Epoch: {epoch_cycles:,}")
    print(f"  Output CSV:   {output_csv} ({'APPEND' if append else 'OVERWRITE'})")
    print("=" * 70)

    t0_all = time.time()
    with TemporaryDirectory(prefix=".hbm-ablation-", dir=os.path.dirname(output_csv)) as temp_dir:
        tasks: List[Dict[str, Any]] = []
        for cfg_name, cfg_path in active_configs:
            for trace_name, trace_path in active_traces:
                tasks.append({
                    "cfg_name": cfg_name,
                    "cfg_path": cfg_path,
                    "trace_name": trace_name,
                    "trace_path": trace_path,
                    "epochs": epochs,
                    "epoch_cycles": epoch_cycles,
                    "overrides": overrides,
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

        output = Path(output_csv)
        sidecar = output.with_suffix(".manifest.json")
        staged = Path(temp_dir) / "combined.csv"
        staged_sidecar = Path(temp_dir) / "combined.json"
        runs = []
        total_records = 0
        with staged.open("w", newline="") as master:
            writer = csv.writer(master)
            writer.writerow(CSV_COLUMNS)
            if append and output.exists():
                previous = json.loads(sidecar.read_text())
                if previous["schema"] != schema:
                    raise ValueError("Append requires results from the same power model")
                runs += previous["runs"]
                with output.open(newline="") as source:
                    reader = csv.reader(source)
                    if tuple(next(reader)) != CSV_COLUMNS:
                        raise ValueError("Append requires an existing native-format ablation")
                    writer.writerows(reader)
            pairs = {(run["config"], run["trace"]) for run in runs}
            for task in tasks:
                part = Path(task["out_csv"])
                run = json.loads(part.with_suffix(".manifest.json").read_text())
                pair = run["config"], run["trace"]
                if pair in pairs:
                    raise ValueError(f"Duplicate config and trace {pair}. Use a separate output for repeated seeds.")
                pairs.add(pair)
                runs.append(run)
                with part.open(newline="") as source:
                    reader = csv.reader(source)
                    if tuple(next(reader)) != CSV_COLUMNS:
                        raise ValueError(f"Invalid result header in {part}")
                    rows = list(reader)
                    seen = {(int(row[2]), int(row[3])) for row in rows if tuple(row[:2]) == pair}
                    expected = {(epoch, layer) for epoch in range(run["epochs"]) for layer in range(8)}
                    if seen != expected or len(rows) != len(expected):
                        raise ValueError(f"Incomplete or duplicate epoch/layer data for {pair}")
                    writer.writerows(rows)
                    total_records += len(rows)
        write_json(staged_sidecar, {"schema": schema, "power_model": model, "runs": runs})
        os.replace(staged, output)
        os.replace(staged_sidecar, sidecar)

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
        help=f"Maximum epochs per run (Ayna: 50, legacy: {LEGACY_EPOCHS})",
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
        help="Consolidated CSV path (default: results/ablation_<power-model>.csv)",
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
    parser.add_argument("--traces", nargs="+", help="Override the workload trace paths")
    add_workload_arguments(parser)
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
        overrides=workload_overrides(args),
        trace_paths=args.traces,
    )


if __name__ == "__main__":
    main()
