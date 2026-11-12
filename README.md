# HBM Thermal Scheduler

A proof-of-concept closed-loop thermal-aware memory scheduler for High Bandwidth Memory (HBM3/HBM4) stacks.

**Michael Castiglia & Gabriel Martin**
EEL 6938 ST: Advanced Memory Architecture — Fall 2026
University of Central Florida

---

## Overview

This project implements a closed-loop thermal feedback controller for HBM memory stacks. At each 1 ms simulation epoch, per-layer power is read from the [Ayna](https://github.com/CMU-SAFARI/HBM-Power) power model (built into Ramulator 2.1), fed into a compact 3D RC thermal solver, and used to dynamically adjust per-layer refresh rates (`nREFI`), CKE gating, and hot-bank address remapping to reduce peak junction temperature and energy-delay product.

Three techniques are evaluated in isolation and in combination:

- **Pillar 1 — Fine-Grained Activation (`ACT_FG`):** A new HBM command defined via Ramulator 2.1's Python codegen that relaxes `tFAW` and `tRRD` for sub-row 256B activations.
- **Pillar 3 — Thermal Refresh & CKE Gating:** Per-layer `nREFI` scaling driven by live temperature feedback (1×/2×/4× at 70°C/80°C thresholds) and aggressive clock-enable power-down.
- **Pillar 3 (cont.) — Hot-Bank Remapping:** XOR-based address remapping that migrates requests away from thermally stressed banks to cooler layers.

## Dependencies

- [Ramulator 2.1](https://github.com/CMU-SAFARI/ramulator2) (includes Ayna HBM power model)
- Python ≥ 3.10
- NumPy, PyYAML, Matplotlib

## Build

```bash
git clone --recurse-submodules https://github.com/mcastiglia/hbm-thermal-scheduling
cd hbm-thermal-scheduler

# Build Ramulator 2.1
cd extern/ramulator2 && mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release && make -j$(nproc)
cd ../../..

# Install Python dependencies
pip install -r requirements.txt
```

## Run

```bash
# Single config
python scripts/run_simulation.py --config configs/config4_full_synergy.yaml --trace traces/stream.trace

# Full ablation sweep (all configs × all traces)
python scripts/run_ablation.py

# Plot results
python scripts/plot_results.py
```

## Configs

| Config | Description |
|--------|-------------|
| `config0_baseline.yaml` | Stock HBM3, uniform refresh, no thermal feedback |
| `config1_pillar1_fg.yaml` | Fine-grained ACT_FG activation only |
| `config3_pillar3_therm.yaml` | Thermal refresh + CKE gating + hot-bank remap |
| `config4_full_synergy.yaml` | Pillars 1 + 3 combined, full closed-loop |

## Repository Structure

```
hbm-thermal-scheduler/
├── extern/ramulator2/          # Ramulator 2.1 submodule (includes Ayna)
├── src_extensions/
│   ├── dram/hbm3_fg_spec.py    # ACT_FG command definition (Python codegen)
│   ├── controller/thermal_hbm34.py  # Thermal refresh manager (Python subclass)
│   └── addr_mapper/tpamap_hbm.cpp   # XOR hot-bank remap extension
├── thermal_engine/
│   ├── rc_stack_solver.py      # 8-layer × 4-BG 3D RC thermal mesh solver
│   └── micron_baseline.py      # TN-41-01 IDD analytical baseline
├── configs/                    # YAML simulation configs
├── traces/                     # STREAM, GUPS, LLM KV-cache traces
└── scripts/
    ├── run_simulation.py       # Epoch driver (sim → Ayna → RC solver → feedback)
    ├── run_ablation.py         # Sweeps all configs × traces
    └── plot_results.py         # Generates power, temperature, and EDP plots
```

## References

- Ramulator 2.1: [CMU-SAFARI/ramulator2](https://github.com/CMU-SAFARI/ramulator2)
- Ayna: [CMU-SAFARI/HBM-Power](https://github.com/CMU-SAFARI/HBM-Power) — F. Yaglikci et al., *"Ayna: An Accurate HBM Power Model"*, MICRO 2025
- Micron TN-41-01: *HBM Power Estimation*
