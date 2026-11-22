# HBM Thermal Scheduler

A trace-driven HBM4 architecture study for EEL 6938 at the University of Central Florida. Michael Castiglia and Gabriel Martin.

The simulator combines Ramulator 2.1 command timing, its built-in Ayna integration from HBM-Power, and a spatial RC thermal model. The main experiment compares stock HBM4, a fine-grained ACT projection, and a Folded Banks projection under fixed and temperature-aware scheduling. The temperature-aware scheduler keeps request addresses stable. Adaptive all-bank refresh is a separately controlled experiment.

## Build

Use Linux with Git, CMake 3.22+, a C++20 compiler, and Python 3.11+ with `venv`. On a cluster, load those tools using the site's environment modules and run setup on a node where builds and dependency downloads are allowed.

```bash
sh scripts/setup_slurm.sh
sbatch scripts/run_thermal_study.slurm --smoke
sbatch scripts/run_thermal_study.slurm
```

Setup initializes the pinned submodules, installs NumPy and PyYAML in `build/venv`, builds Ramulator from a project-owned source copy, and builds the epoch driver and standalone HBM-Power runner. It then checks the live simulator against standalone HBM-Power. The batch files automatically use `build/venv/bin/python` when available, and the thermal-study preset generates its own traces. For interactive commands, activate the environment with `. build/venv/bin/activate`.

Setup checks versioned Python executables if `python3` is too old and tests the compiler for the C++20 features Ramulator uses. If your cluster defaults to an older GCC, use `module avail gcc` to find a recent version, load it, and run `CC=gcc CXX=g++ PYTHON=python3.12 sh scripts/setup_slurm.sh`. Setup keeps separate build directories for different compilers. Set `BUILD_JOBS` to control parallelism and keep the compiler module loaded when submitting jobs that need its runtime libraries.

## Run the experiments

```bash
# Reproducible workload set. Add --controls for balanced and moving-hotspot traces.
python3 scripts/gen_traces.py --seed 1

# Default sustained-load matrix, 6 configurations × 3 workloads
python3 scripts/run_ablation.py --jobs 6
python3 scripts/plot_results.py

# Matched-work stress case with the same initial hotspot in every configuration
python3 scripts/run_ablation.py --mode fixed-work --request-limit 20000 \
  --epochs 100 --epoch-cycles 10000 --hotspot-temp 85 \
  --output results/ablation_ayna_hotspot.csv --jobs 6
python3 scripts/plot_results.py results/ablation_ayna_hotspot.csv --output-dir results/hotspot

# Batch submission from the repository root
sbatch scripts/run_ablation.slurm --mode fixed-work --request-limit 20000 \
  --epochs 100 --epoch-cycles 10000 --hotspot-temp 85
```

The default matrix writes `results/ablation_ayna.csv` and `results/ablation_ayna.manifest.json`. The report reads both files. Use its metric selector to compare temperature, policy deltas, Ayna power components, and completed bandwidth. Hover for rounded readouts, drag to zoom, and open the heatmap to select a configuration and epoch. The CSV retains the full values. Pass `--replicates` with additional ablation CSVs to show ranges across independently generated traces.

The default run repeats each trace up to a common tick budget. Fixed-work mode replays a finite prefix and drains accepted requests before calculating EDP. In that mode, `--epochs` is a limit and an incomplete run fails. A 50,000-tick epoch at the supplied HBM4 preset is 12.5 µs. For deliberate feedback tests at short timescales, use matched initial hotspot conditions with `--hotspot-temp`. Treat long-run temperature claims as a separate experiment with a justified warm-up or initial state.

| Organization | Fixed scheduler | Temperature-aware scheduler |
| --- | --- | --- |
| Stock HBM4 | `config0_baseline` | `config3_pillar3_therm` |
| Fine-grained ACT projection | `config1_pillar1_fg` | `config4_full_synergy` |
| Folded Banks projection | `config5_folded_banks` | `config6_fb_synergy` |

Use `--adaptive-refresh` to enable 1×/2×/4× all-bank refresh, `--arrival-interval` to vary offered load, and `--traces` to supply a generated workload set to the ablation runner. The generator and simulator both accept `--channels`. Use `--activation-scale`, `--stock-timing`, `--stock-placement`, and `--base-die-power` to isolate the variant assumptions. A YAML `power.data_pattern` mapping accepts Ayna's built-in `dq_rate`, `tsv_rate`, and `bg_rate` parameters.

### Replay a run with standalone HBM-Power

```bash
python3 scripts/run_simulation.py --config configs/config0_baseline.yaml \
  --trace traces/stream.trace --epochs 2 --command-trace results/stock.commands \
  --output-csv results/stock_ayna.csv
python3 scripts/validate_architecture.py --runner build/hbm-power/bin/HBM3_runner \
  --manifest results/stock_ayna.manifest.json --command-trace results/stock.commands \
  --export-dir results/stock_replay
```

The replay uses Ramulator's exported timing, electrical settings, and completed command timestamps to compare per-pseudo-channel energy. The HBM4 electrical profiles and projected organizations are simulation assumptions. See the [system architecture](system-architecture.md) for placement, scope, and metric definitions.
