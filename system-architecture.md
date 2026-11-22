# HBM thermal scheduler system architecture

The system evaluates how a temperature-aware demand scheduler interacts with activation energy, DRAM timing, and physical heat placement in HBM. Ramulator 2.1 and HBM-Power provide command timing and energy. Project-owned code supplies finite trace replay, epoch-to-epoch feedback, and a thermal mesh.

## Simulation dataflow

```mermaid
flowchart LR
    T[Request trace] --> R[Ramulator HBM34 controllers]
    R --> A[Built-in Ayna plugin]
    R --> H[Issued command and bank residency telemetry]
    R --> C[Request completion accounting]
    A --> E[Live cumulative energy snapshots]
    E --> M[8 by 4 spatial power allocation]
    H --> M
    M --> RC[Backward-Euler thermal solver]
    RC --> P[Temperature-aware demand scheduling and optional refresh]
    P --> R
    E --> O[CSV, JSON manifest, interactive report]
    C --> O
    RC --> O
```

`src_extensions/native/epoch_driver.cpp` links the pinned Ramulator shared library and registers the scheduler, refresh manager, and telemetry observer through Ramulator's component factory. It builds the existing External frontend, GenericDRAM memory system, HBM34 controller, open-page policy, pass-through address mapping, and Ayna plugin. The project trace driver supplies full DRAM address vectors to the memory system and advances it by actual controller ticks. Python calls this driver through a small C interface. Each channel has real controller and Ayna state.

The driver computes arrival time from the request index and configured offered interval. A full queue delays acceptance and preserves the original arrival timestamp. A request keeps its address for its whole lifetime. Requests that conflict with an outstanding write, and writes that conflict with outstanding reads to the same address, wait at the trace head. Reads complete through Ramulator's callback. The driver schedules write completion at the write issue tick plus resolved `nCWL + nBL` and counts each transaction once. This dependency policy also makes same-address GUPS read/write pairs well defined. Reported latency includes acceptance backpressure as well as queued and device time.

## Power and thermal model

At each epoch boundary, Ramulator updates Ayna's native cumulative statistics without finalizing the simulation. Python differences consecutive snapshots using `ramulator.power.summarize()`. Each window preserves prior open-bank state and pending Ayna events. The channel breakdown contains activation, precharge, read and write transfers, all-bank refresh, and active and idle background energy. Auto-precharge accounting follows Ayna's convention for its reported total. The run rejects any new unmodeled command in the scored matrix.

The HBM4 timing preset resolves a 250 ps controller half-clock tick. A 50,000-tick epoch lasts 12.5 µs. The same duration determines average power, request throughput, and the RC step. A drained fixed-work trace can end in a partial epoch. The RC solver advances that epoch by its actual duration.

Ayna supplies energy per pseudo-channel and a component breakdown per channel. The telemetry observer provides the relative spatial footprints of commands and bank residency. The allocator uses those footprints to distribute each exact pseudo-channel energy total over the eight DRAM layers and four quadrants, including the appropriate bank coverage for wildcard refresh and precharge. Spatial weights can differ from Ayna's internal event placement at an epoch boundary. The node energies still reconcile to channel totals. The Folded Banks base-die term is a separate 0.35 W input by default, distributed over four base-die nodes and included once in the run energy.

The stock and fine-grained variants use the same thermal layout. The Folded Banks variant additionally maps rows to eight modeled folds. Both variants retain the standard command set and use resolved timing presets. The project calibrates Ayna's IDD0 with a single-ACT microbenchmark to reach the configured energy-per-activation target relative to stock. The timing, energy calibration, placement, and base-die terms can be isolated. Native Ayna's data-toggle knobs model the requested statistical activity. Synthetic traces do not supply per-request data values.

Use Ramulator's `CmdTraceRecorder` and the built-in `ayna_config()` and `ayna_trace()` exporters to compare the integrated results with standalone HBM-Power `HBM3_runner`. The replay includes the end tick for every pseudo-channel, even an idle one. Equivalence tests track backend consistency. HBM4 parameter accuracy is a separate question from runner agreement.

## Policies and experiment matrix

The default matrix pairs each organization with either built-in FR-FCFS or the thermal scheduler under fixed all-bank refresh. The project scheduler first gets the built-in FR-FCFS choice. When the selected demand request targets a warm or hot region, it may choose a timing-ready request in the same row-hit class from a cooler band. Maintenance priority stays in the HBM34 controller. An age override restores the baseline choice after the configured wait. Defaults are 70 °C and 80 °C, with 0.5 °C hysteresis and a 512-tick age override.

Adaptive refresh is a separate option. The refresh manager traverses Ramulator's physical pseudo-channel scopes and selects each interval from the hottest modeled quadrant in that scope. It enqueues ordinary `REFab` commands into Ramulator's priority queue and tracks due, queued, and issued events. The controller enforces the normal readiness and refresh timing rules. Per-bank refresh, CKE states, and true sub-row commands require additional energy coverage. The earlier TPAMAP address-rewrite prototype is retained for historical reference. The evaluated policy preserves logical and physical addresses.

The default traces are STREAM-style, random-update, and synthetic KV-cache. The generator can produce balanced and moving-hotspot controls, seeded replicates, and address striping across real channels. Sustained mode uses a common duration and reports work completed during that window. Fixed-work mode requires completion of the same measured requests and drains their data transfers. It is the basis for EDP, defined as total energy times measured makespan.

## Outputs and validation

The run CSV contains one row per layer per epoch, including four quadrant temperatures and powers. Shared columns contain the epoch duration, completed bytes, and power components. Global totals are counted once per epoch. Fractional layer refresh counts are spatial shares of an issued command. The manifest preserves revisions, trace hashes and seed metadata when available, initial conditions, resolved timing and Ayna settings, per-channel command and refresh summaries, runtime, energy, and completion metrics.

The interactive report offers peak temperature, matched-time policy deltas, Ayna power breakdown, completed bandwidth, and an epoch-selectable region heatmap. It marks recorded workload phase and refresh interval changes. Policy comparisons require matching trace identity, workload mode, offered rate, and thermal initial state. Fixed-work runs can differ in makespan, and their temperature deltas are only plotted at common sample times.

`scripts/validate_architecture.py` exercises completion and drain, default scheduling order, cool-bank preference, hot-only progress, adaptive refresh coverage, RC energy balance and timestep convergence, and live-to-standalone Ayna equivalence. See the [README](README.md) for build, replay, and Slurm commands.
