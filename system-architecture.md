Building your graduate memory architecture project on **Ramulator 2.1** (`CMU-SAFARI/ramulator2`) with its built-in **Ayna power model** (`CMU-SAFARI/HBM-Power`) provides a modern, cycle-accurate foundation. Ramulator 2.1 natively supports HBM2, HBM3, and HBM4 (including parallel row/column command issue over separate command buses), composable C++20 lambda filtering predicates in the memory controller, and a two-way Python/C++ code generation framework that eliminates manual C++ boilerplate when authoring new DRAM commands or timing constraints. Critically, **Ayna ships as a first-class controller plugin inside Ramulator 2.1**, providing per-layer, per-bank-group power directly from internal command lifecycle hooks — capturing `BGBUS`, `TSV`, and `DQ` bit-toggling power from empirical characterization of 36 real HBM2 stacks with no external file I/O.

Below is the complete software architecture, directory structure, and implementation plan to execute this project within a single semester.

---

### 1. Overall System Architecture & Closed-Loop Dataflow

The system is orchestrated entirely from a single **Python epoch loop** using Ramulator 2.1's `sim.run_cycles(N)` / `sim.stats` API. Because Ayna is a registered controller plugin, power is computed internally on every issued DRAM command — there is no inter-process communication, no intermediate CSV files, and no separate bridge process.

The simulation advances in epochs of $N = 1\text{ ms}$ (1,000,000 cycles at 1 GHz). At each epoch boundary, Python:

1. Calls `ayna.get_layer_power()` — returns per-layer $P_{\text{layer}}(t)$ already accumulated by Ayna's `on_issue()` hook inside the controller.
2. Steps the **Compact 3D-RC Thermal Solver** (`rc_stack_solver.py`) using the backward-Euler method to produce the updated temperature vector $T_{\text{layer}}(t + \Delta t)$.
3. Writes the new thermal decisions — adjusted `nREFI`, `CKE` gating threshold — back into the live controller object in the same Python process.
4. Resets Ayna's epoch accumulators and repeats.

**Component Descriptions:**

* **Frontend & Trace-Driven Input:** Ramulator 2.1's trace frontend reads memory request traces for STREAM (bandwidth-bound), GUPS (latency-bound, irregular access), and an LLM KV-cache workload (write-heavy, high locality). Data payloads drive Ayna's toggle tracking internally.

* **Cycle-Level Memory System (`Ramulator 2.1`):**
  * **DRAM Spec (`hbm3_fg_spec.py` / `hbm4_fg_spec.py`):** Uses Ramulator 2.1's Python-to-C++ specification generator to add a Fine-Grained Activate command (`ACT_FG`) with reduced `tFAW_FG = 0.75 × tFAW` and `tRRD_FG` constraints (Pillar 1). No manual C++ required.
  * **Controller (`HBM34` + Thermal Refresh Manager):** A Python subclass of Ramulator 2.1's built-in `HBM34` controller overrides the refresh manager to implement per-layer `nREFI` scaling (`T < 70°C` → 1×, `70–80°C` → 2×, `> 80°C` → 4×) and `CKE` power-down gating. The override is a pure Python class — no C++ plugin.
  * **Address Mapper (`tpamap_hbm.cpp`):** Extends Ramulator 2.1's existing HBM address decoder with a single XOR remap path: when a bank exceeds the thermal threshold, requests to that bank are remapped to the coolest available bank on a lower-temperature layer.

* **Ayna Power Model (built-in plugin):**
  * Registered as a plugin at controller construction time (`plugins=[ayna]`).
  * Accumulates per-layer, per-bank-group command energy via `on_issue()` on every `ACT`, `ACT_FG`, `PRE`, `RD`, `WR`, `REF`, and `CKE_LO` event.
  * Tracks `DQ`, `TSV`, and `BGBUS` toggle rates ($\alpha_{\text{DQ}}, \alpha_{\text{TSV}}, \alpha_{\text{BGBUS}}$) internally — no external toggle computation needed.
  * Exposes `get_layer_power()` and `reset_epoch_counters()` to the Python epoch loop.

* **Compact 3D-RC Thermal Solver (`rc_stack_solver.py`):**
  * Models the 8-layer HBM stack + base logic die as a 3D node mesh: 8 layers × 4 bank groups per layer, plus a heat-sink boundary condition at the top.
  * Backward-Euler integration (unconditionally stable) with $\Delta t = 1\text{ ms}$ thermal epoch.
  * Outputs temperature at every node; the Python loop reads the per-layer maximum to drive `nREFI` and remap decisions.

* **Micron Baseline (`micron_baseline.py`):** Implements the TN-41-01 analytical `IDD`-based power equations as a comparison reference. Run in parallel against Ayna output on `config0_baseline` to validate Ayna calibration.

---

### 2. Closed-Loop Epoch Driver (Core Logic)

The entire orchestration fits in `run_simulation.py`, the central script that replaces all inter-process bridging:

```python
import ramulator

EPOCH_CYCLES = 1_000_000          # 1 ms thermal epoch @ 1 GHz
N_EPOCHS     = 2_000              # 2 s simulated time

hbm3   = ramulator.dram.HBM3(org_preset="HBM3_8Gb_8Hi",
                               timing_preset="HBM3_4Gbps")

ayna   = ramulator.power.AynaHBMPower(hbm_config=hbm3,
                                       track_toggle_rates=True)

ctrl   = ThermalAwareHBM34(dram=hbm3,          # Python subclass — see below
                            plugins=[ayna],
                            rc_solver=rc_stack_solver.RCStackSolver())

sim    = ramulator.Simulation(frontend, mem)

for epoch in range(N_EPOCHS):
    sim.run_cycles(EPOCH_CYCLES)

    power_per_layer = ayna.get_layer_power()          # [W] per layer
    temps           = ctrl.rc_solver.step(power_per_layer)  # [°C] per layer

    for layer_id, T in enumerate(temps):
        ctrl.set_layer_trefi(layer_id, trefi_policy(T))

    ayna.reset_epoch_counters()
```

`ThermalAwareHBM34` is a Python subclass of `ramulator.controller.HBM34` that adds `set_layer_trefi()` and holds a reference to the RC solver — no C++ code is modified.

---

### 3. Repository & Codebase Structure

```text
hbm-thermal-scheduler/
├── extern/
│   └── ramulator2/                  # CMU-SAFARI Ramulator 2.1 (includes Ayna)
├── src_extensions/
│   ├── dram/
│   │   └── hbm3_fg_spec.py          # Pillar 1: ACT_FG command + relaxed tFAW/tRRD via Python codegen
│   ├── controller/
│   │   └── thermal_hbm34.py         # Pillar 3: Python subclass — per-layer nREFI + CKE gating
│   └── addr_mapper/
│       └── tpamap_hbm.cpp           # Pillar 3: XOR hot-bank remap extension (minimal C++)
├── thermal_engine/
│   ├── rc_stack_solver.py           # 8-layer × 4-BG 3D RC mesh, backward-Euler solver
│   └── micron_baseline.py           # TN-41-01 IDD analytical model (validation reference)
├── configs/
│   ├── config0_baseline.yaml        # Stock HBM3 + uniform stack refresh, Ayna enabled
│   ├── config1_pillar1_fg.yaml      # ACT_FG fine-grained activation only
│   ├── config3_pillar3_therm.yaml   # Thermal refresh + CKE gating + hot-bank remap
│   └── config4_full_synergy.yaml    # Pillars 1 + 3 combined, closed-loop thermal feedback
├── traces/
│   ├── stream.trace                 # Bandwidth-bound (uniform access)
│   ├── gups.trace                   # Latency-bound (irregular random access)
│   └── llm_kvcache.trace            # Write-heavy, high-locality (LLM inference)
└── scripts/
    ├── run_simulation.py            # Epoch driver: sim.run_cycles → Ayna → RC solver → feedback
    ├── run_ablation.py              # Sweeps all configs × all traces, writes results CSV
    └── plot_results.py              # Power breakdown bars, Tj trajectories, EDP delta table
```

---

### 4. What Is and Is Not Custom Code

| Component | Source | Lines of New Code |
|-----------|--------|-------------------|
| `hbm3_fg_spec.py` — ACT_FG command | Custom (Python codegen) | ~80 |
| `thermal_hbm34.py` — refresh manager override | Custom (Python subclass) | ~120 |
| `tpamap_hbm.cpp` — XOR bank remap | Custom (C++ extension, minimal) | ~100 |
| `rc_stack_solver.py` — 3D RC thermal mesh | Custom (pure Python + NumPy) | ~200 |
| `micron_baseline.py` — IDD analytical model | Custom (pure Python) | ~80 |
| `run_simulation.py` — epoch orchestration | Custom (pure Python) | ~100 |
| Ayna power model | **Built into Ramulator 2.1** | 0 |
| Epoch stat collection | **`sim.stats` dict in Ramulator 2.1** | 0 |
| IPC / bridge layer | **Not needed** | 0 |

**Total estimated new code: ~680 lines** across Python and minimal C++.

---

### 5. Evaluation Configurations

| Config | ACT_FG | Thermal nREFI | Hot-Bank Remap | CKE Gating |
|--------|--------|--------------|----------------|------------|
| `config0_baseline` | — | — | — | — |
| `config1_pillar1_fg` | ✓ | — | — | — |
| `config3_pillar3_therm` | — | ✓ | ✓ | ✓ |
| `config4_full_synergy` | ✓ | ✓ | ✓ | ✓ |

Each config is run against all three traces (STREAM, GUPS, LLM KV-cache). Key metrics collected per run:

* Peak junction temperature $T_{j,\text{peak}}$ across all layers and epochs
* Mean per-epoch power $\bar{P}_{\text{layer}}$ from Ayna
* Energy-Delay Product (EDP) relative to `config0_baseline`
* Useful bandwidth retention (RD+WR commands as a fraction of total commands)
