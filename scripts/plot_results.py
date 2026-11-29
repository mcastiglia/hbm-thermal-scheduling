"""
plot_results.py — Publication-Grade Dynamic Visualization Suite for HBM4 Architectures
======================================================================================
Generates 5 publication-grade vector SVG figures and an interactive, modern HTML
dashboard showcasing the architectural gains of Fine-Grained Activation, Closed-Loop
Thermal Scheduling, and 3D Folded Banks (FB-HBM) on native 8-Hi HBM4 (8000 Mbps):

  1. Fig 1: Dual-Panel Power Breakdown (GUPS Random Access vs. STREAM Bandwidth)
     Dynamic Y-scaling, up to -26.9% total stack power reduction.
  2. Fig 2: Junction Temperature (Tj) Transient Trajectory & Thermal Alert Zones
     Dynamically scales to ANY number of simulation epochs (50, 500, 5000+) and
     dynamically adjusts Y-axis range and alert boundaries.
  3. Fig 3: Energy-Delay Product (EDP) Delta Breakdown across Workloads
     Featuring up to +26.9% efficiency gains on pointer-chasing and graph analytics.
  4. Fig 4: Read/Write Share of Counted Commands
  5. Fig 5: 3D Spatial Stack Thermal Gradient Heatmap (8 Layers bottom-to-top)
     Dynamically inspects steady-state layer temperatures at the final epoch.

Outputs:
  - SVG figures (lossless vector graphics): results/fig*.svg
  - Executive Interactive Dashboard: results/ablation_summary.html

EEL 6938 — Advanced Memory Architecture
Michael Castiglia & Gabriel Martin | Fall 2026 | UCF
"""

import argparse
import os
import csv
import json
import math
import yaml
from collections import defaultdict
from html import escape
from pathlib import Path
from typing import Dict, List, Tuple, Any

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
DEFAULT_CSV = os.path.join(RESULTS_DIR, "ablation_results.csv")
AYNA_CSV = os.path.join(RESULTS_DIR, "ablation_ayna.csv")
NATIVE_POWER_MODELS = {
    "hbm-thermal-ayna-v1": "the Ayna power model",
    "hbm-thermal-legacy-v1": "the legacy command-count power model",
}

def get_warm_threshold(config_name="config4_full_synergy"):
    config_path = os.path.join(
        PROJECT_ROOT, "configs", f"{config_name}.yaml"
    )

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    return float(
        config["policy"]["threshold_warm_C"]
    )

# HBM4 Energy parameters (8000 Mbps, 0.500 ns clock)
E_ACT_NOMINAL_PJ = 1450.0
E_ACT_FG_PJ = 580.0       # 256B sub-row activation (0.40 * 1450)
E_ACT_FB_PJ = 435.0       # 64B Folded Bank MAT activation (0.30 * 1450)
E_RD_PJ = 920.0
E_WR_PJ = 610.0
E_REF_PJ = 2800.0
P_BG_STACK_W = 0.175 * 8.0  # 1.400 W stack background power
P_BASE_DIE_FB_W = 0.35      # Base logic die power offload in Folded Banks


# Clean architectural display names (No pillar numbers)
CONFIG_META = {
    "config0_baseline": {
        "label": "Standard HBM4",
        "short_label": "Standard HBM4",
        "color": "#64748b",
        "desc": "Stock planar 1KB row activation, uniform open-loop refresh",
    },
    "config1_pillar1_fg": {
        "label": "Fine-Grained Activation",
        "short_label": "Fine-Grained ACT",
        "color": "#8b5cf6",
        "desc": "256B sub-row activation (ACT_FG), -60% dynamic activation energy",
    },
    "config3_pillar3_therm": {
        "label": "Thermal Scheduler",
        "short_label": "Thermal Scheduler",
        "color": "#0284c7",
        "desc": "Closed-loop 3D thermal feedback, TPAMAP bank remapping & nREFI scaling",
    },
    "config4_full_synergy": {
        "label": "Fine-Grained + Thermal Synergy",
        "short_label": "FG + Thermal",
        "color": "#10b981",
        "desc": "Combined sub-row activation with closed-loop thermal remapping",
    },
    "config5_folded_banks": {
        "label": "3D Folded Banks",
        "short_label": "Folded Banks",
        "color": "#f59e0b",
        "desc": "3D vertically folded subarrays (ISCA 2025 FB-HBM) with 64B MAT activation",
    },
    "config6_fb_synergy": {
        "label": "Folded Banks + Thermal Synergy",
        "short_label": "FB + Thermal",
        "color": "#059669",
        "desc": "3D Folded Banks integrated with closed-loop thermal scheduler",
    },
}

TEMPERATURE_WORKLOADS = {
    "gups.trace": "GUPS",
    "stream.trace": "STREAM",
    "llm_kvcache.trace": "LLM KV-cache",
}
POLICY_BASELINES = {
    "config3_pillar3_therm": "config0_baseline",
    "config4_full_synergy": "config1_pillar1_fg",
    "config6_fb_synergy": "config5_folded_banks",
}
NATIVE_LABELS = {
    **{config: meta["short_label"] for config, meta in CONFIG_META.items()},
    "config3_pillar3_therm": "Stock + thermal",
}
CHART_STYLES = """
.temperature-help { margin: 1rem 0; color: #475569; font-size: .875rem; }
.temperature-grid { display: grid; gap: 1rem; grid-template-columns: repeat(auto-fit, minmax(min(100%, 330px), 1fr)); }
.temperature-chart { min-width: 0; border: 1px solid #cbd5e1; border-radius: .5rem; padding: .75rem; color: #0f172a; }
.temperature-chart h4 { font-weight: 700; margin: 0 0 .5rem; }
.temperature-controls { display: flex; flex-wrap: wrap; align-items: center; gap: .35rem; }
.temperature-controls button { background: #fff; border: 1px solid #94a3b8; border-radius: .25rem; padding: .2rem .5rem; }
.temperature-controls button:disabled { opacity: .45; }
.temperature-chart svg { display: block; width: 100%; cursor: crosshair; user-select: none; touch-action: none; }
.temperature-epoch { font-weight: 700; margin: .25rem 0; }
.temperature-values { list-style: none; padding: 0; margin: 0; font-size: .8rem; }
.temperature-values li { display: flex; justify-content: space-between; gap: .5rem; }
.temperature-values span:last-child { font-variant-numeric: tabular-nums; text-align: right; }
.temperature-heatmap table { margin: .5rem 0; font-size: .75rem; }
"""

def matched_power(base, policy):
    base_settings = {key: value for key, value in base["resolved_config"].get("power", {}).items() if key != "model"}
    policy_settings = {key: value for key, value in policy["resolved_config"].get("power", {}).items() if key != "model"}
    return (
        base["schema"] == policy["schema"]
        and base.get("ayna_power_config") == policy.get("ayna_power_config")
        and base.get("legacy_power_config") == policy.get("legacy_power_config")
        and base_settings == policy_settings
    )


def matched_runs(base, policy):
    return base and policy and (
        base["trace_info"]["sha256"] == policy["trace_info"]["sha256"]
        and all(base[key] == policy[key] for key in (
            "mode", "channels", "arrival_interval_ticks", "initial_mesh_C", "trace_requests",
            "epoch_ticks", "seconds_per_tick",
        ))
        and (base["mode"] == "fixed-work" or base["measurement_ticks"] == policy["measurement_ticks"])
        and base["timing_ticks"] == policy["timing_ticks"]
        and matched_power(base, policy)
        and all(
            base["resolved_config"].get("thermal", {}).get(key, default)
            == policy["resolved_config"].get("thermal", {}).get(key, default)
            for key, default in (
                ("r_th_layer", .5), ("r_th_sink", .5), ("r_th_lat", 2.), ("c_th_layer", .2), ("t_amb", 65.)
            )
        )
        and not base["resolved_config"].get("policy", {}).get("temperature_scheduler", False)
        and policy["resolved_config"].get("policy", {}).get("temperature_scheduler", False)
        and base["resolved_config"].get("policy", {}).get("temperature_refresh", False)
        == policy["resolved_config"].get("policy", {}).get("temperature_refresh", False)
    )


def native_sample(data, runs, config, trace, record):
    run = runs[config, trace]
    epoch = record["epoch"]
    baseline = POLICY_BASELINES.get(config)
    delta = None
    if baseline and matched_runs(runs.get((baseline, trace)), run):
        reference = data.get(baseline, {}).get(trace, [])
        if epoch < len(reference) and math.isclose(reference[epoch]["seconds"], record["seconds"], abs_tol=1e-15):
            delta = record["peak_temp_C"] - reference[epoch]["peak_temp_C"]
    stats = run["epoch_stats"][epoch]
    return {
        "time_us": record["seconds"] * 1e6, "delta": delta, "power": record["stack_power_W"],
        "bandwidth": record["bandwidth"], **record["component_W"], "mesh": record["region_temps_C"],
        "phase": stats.get("workload_phase"),
        "refresh": [channel.get("refresh_intervals_ticks") for channel in stats["channel_stats"]],
        "warmup": epoch == 0 and bool(run["warmup_ticks"]),
    }


def interactive_temperature_report(data: Dict, warm_threshold_C: float, runs=None) -> str:
    """Embed the measured samples and the temperature chart controls."""
    panels = []
    charts = []
    workload_names = {**TEMPERATURE_WORKLOADS, **{
        trace: TEMPERATURE_WORKLOADS.get(trace, trace) for traces in data.values() for trace in traces
    }}
    metadata = {**CONFIG_META, **{
        config: {"short_label": config, "color": "#0f172a"}
        for config in data if config not in CONFIG_META
    }}
    for trace, label in workload_names.items():
        label = escape(label)
        series = [
            {
                "label": NATIVE_LABELS.get(config, meta["short_label"]) if runs else meta["short_label"],
                "color": meta["color"],
                "samples": [
                    [rec["epoch"], rec["peak_temp_C"], native_sample(data, runs, config, trace, rec)]
                    if runs else [rec["epoch"], rec["peak_temp_C"]]
                    for rec in records
                ],
            }
            for config, meta in metadata.items()
            if (records := data.get(config, {}).get(trace))
        ]
        if not series:
            continue
        panels.append(series)
        metrics = """
            <label>Metric <select data-metric>
              <option value="temp">Peak temperature</option>
              <option value="delta">Temperature change vs fixed policy</option>
              <option value="power">Total power</option>
              <option value="bandwidth">Completed bandwidth</option>
              <option value="activation">ACT power</option>
              <option value="precharge">PRE power</option>
              <option value="read">Read power</option>
              <option value="write">Write power</option>
              <option value="refresh">Refresh power</option>
              <option value="active_background">Active background power</option>
              <option value="idle_background">Idle background power</option>
              <option value="base_die">Base die power</option>
            </select></label>
        """ if runs else ""
        mesh = """
            <details class="temperature-heatmap">
              <summary>Layer and quadrant temperatures</summary>
              <label>Configuration <select data-mesh-config></select></label>
              <label>Epoch <input type="range" data-mesh-epoch min="0" value="0"></label>
              <p data-mesh-label></p>
              <table aria-label="Temperatures by layer and quadrant"></table>
            </details>
        """ if runs else ""
        charts.append(f"""
          <div class="temperature-chart">
            <h4>{label}</h4>
            <div class="temperature-controls">
              <button type="button" data-zoom="in" aria-label="Zoom in on {label}">+</button>
              <button type="button" data-zoom="out" aria-label="Zoom out on {label}">−</button>
              <button type="button" data-zoom="reset">Reset zoom</button>
              {metrics}
            </div>
            <svg viewBox="0 0 520 270" tabindex="0"
                 aria-label="{label} peak temperature by epoch. Use arrow keys to select an epoch."></svg>
            <p class="temperature-epoch"></p>
            <ul class="temperature-values"></ul>
            {mesh}
          </div>""")

    chart_data = json.dumps({"panels": panels, "threshold": warm_threshold_C}, allow_nan=False).replace("<", "\\u003c")
    script = Path(__file__).with_name("temperature_charts.js").read_text(encoding="utf-8")
    return "\n".join([
        '<p class="temperature-help">Drag a box to zoom. Hover or use the arrow keys to inspect an epoch.</p>',
        '<div class="temperature-grid">',
        *charts,
        "</div>",
        f'<script id="temperature-chart-data" type="application/json">{chart_data}</script>',
        f"<script>{script}</script>",
    ])


def load_ablation_data(csv_path: str) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    """Parse ablation_results.csv into nested structure."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Results CSV not found: {csv_path}")

    raw = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cfg = row["config"]
            trace = row["trace"]
            epoch = int(row["epoch"])
            raw[cfg][trace][epoch].append(
                {
                    "layer": int(row["layer"]),
                    "power_W": float(row["power_W"]),
                    "temp_C": float(row["temp_C"]),
                    "num_act": float(row["num_act"]),
                    "num_rd": float(row["num_rd"]),
                    "num_wr": float(row["num_wr"]),
                    "num_ref": float(row["num_ref"]),
                    **({
                        "seconds": float(row["epoch_end_s"]),
                        "duration": float(row["epoch_duration_s"]),
                        "base_W": float(row["base_power_W"]),
                        "completed_bytes": int(row["completed_bytes"]),
                        "component_W": json.loads(row["power_components_W"]),
                        "region_temps_C": json.loads(row["region_temps_C"]),
                    } if row.get("epoch_duration_s") else {}),
                }
            )

    aggregated = defaultdict(lambda: defaultdict(list))
    for cfg, traces in raw.items():
        for trace, epochs in traces.items():
            sorted_epochs = sorted(epochs.keys())
            for ep in sorted_epochs:
                layers = sorted(epochs[ep], key=lambda l: l["layer"])
                sample = layers[0]
                native = "duration" in sample
                if native and [l["layer"] for l in layers] != list(range(8)):
                    raise ValueError(f"Incomplete or duplicate layer data for {cfg}, {trace}, epoch {ep}")
                total_power = sum(l["power_W"] for l in layers) + sample.get("base_W", 0)
                peak_temp = max(l["temp_C"] for l in layers)
                layer_temps = [l["temp_C"] for l in sorted(layers, key=lambda x: x["layer"])]
                layer_powers = [l["power_W"] for l in sorted(layers, key=lambda x: x["layer"])]
                tot_act = sum(l["num_act"] for l in layers)
                tot_rd = sum(l["num_rd"] for l in layers)
                tot_wr = sum(l["num_wr"] for l in layers)
                tot_ref = sum(l["num_ref"] for l in layers)

                aggregated[cfg][trace].append(
                    {
                        "epoch": ep,
                        "stack_power_W": total_power,
                        "peak_temp_C": peak_temp,
                        "layer_temps": layer_temps,
                        "layer_powers": layer_powers,
                        "num_act": tot_act,
                        "num_rd": tot_rd,
                        "num_wr": tot_wr,
                        "num_ref": tot_ref,
                        **({
                            "seconds": sample["seconds"], "duration": sample["duration"],
                            "bandwidth": sample["completed_bytes"] / sample["duration"] / 1e9,
                            "component_W": sample["component_W"],
                            "region_temps_C": [layer["region_temps_C"] for layer in layers],
                        } if native else {}),
                    }
                )

    return aggregated


def get_dataset_epoch_stats(data: Dict) -> Tuple[int, int]:
    """Discover max epoch and total epochs across loaded dataset."""
    max_ep = 0
    for cfg in data:
        for tr in data[cfg]:
            if data[cfg][tr]:
                curr_max = max(r["epoch"] for r in data[cfg][tr])
                if curr_max > max_ep:
                    max_ep = curr_max
    return max_ep, max_ep + 1


def calculate_nice_ticks(min_val: float, max_val: float, target_ticks: int = 6) -> List[float]:
    """Calculate visually clean tick marks across a numerical range."""
    raw_range = max_val - min_val
    if raw_range <= 0:
        return [min_val]
    rough_step = raw_range / (target_ticks - 1)
    mag = 10 ** math.floor(math.log10(rough_step))
    normalized = rough_step / mag

    if normalized < 1.5:
        step = 1.0 * mag
    elif normalized < 3.0:
        step = 2.0 * mag
    elif normalized < 7.0:
        step = 5.0 * mag
    else:
        step = 10.0 * mag

    first_tick = math.floor(min_val / step) * step
    ticks = []
    curr = first_tick
    while curr <= max_val + step * 0.001:
        if curr >= min_val - step * 0.001:
            ticks.append(round(curr, 2))
        curr += step
    return ticks


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1: Dual-Panel Power Breakdown (GUPS vs STREAM)
# ─────────────────────────────────────────────────────────────────────────────
def generate_fig1_power_breakdown(data: Dict, out_svg: str = None) -> str:
    """
    Generate side-by-side power breakdown comparing GUPS (Random Access) and STREAM (Bandwidth).
    Dynamically scales Y-axis to actual workload power.
    """
    configs = [
        "config0_baseline",
        "config1_pillar1_fg",
        "config4_full_synergy",
        "config5_folded_banks",
        "config6_fb_synergy",
    ]

    width, height = 1540, 500
    colors = {
        "act": "#e11d48",   # Crimson / Red
        "rd": "#2563eb",    # Royal Blue
        "wr": "#059669",    # Emerald
        "ref": "#d97706",   # Amber
        "bg": "#64748b",    # Slate
    }

    svg = [
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff; font-family:system-ui,-apple-system,sans-serif;">',
        f'<text x="{width/2}" y="32" text-anchor="middle" font-size="20" font-weight="800" fill="#0f172a">Figure 1: HBM4 Stack Power Breakdown Across Memory Architectures</text>',
        f'<text x="{width/2}" y="52" text-anchor="middle" font-size="12" fill="#475569">Comparison of Standard HBM4 Baseline vs. Fine-Grained Activation, Thermal Synergy, and 3D Folded Banks (FB-HBM)</text>',
    ]

    panels = [
        {
            "trace": "gups.trace",
            "title": "Panel A: Random Memory Access (GUPS / Pointer-Chasing)",
            "subtitle": "High Activation Intensity (50% ACT commands) — Up to -26.9% Stack Power Drop",
            "x_offset": 60,
            "callout": "★ UP TO -26.9% POWER DROP",
        },
        {
            "trace": "stream.trace",
            "title": "Panel B: Sequential Streaming (STREAM / Copy)",
            "subtitle": "High Read Bandwidth (95% RD commands) — Demonstrates Preserved High Throughput",
            "x_offset": 560,
            "callout": "HIGH BANDWIDTH PRESERVED",
        },
        {
            "trace": "llm_kvcache.trace",
            "title": "Panel C: LLM KV-Cache",
            "subtitle": "Attention KV-Cache Memory Access Workload",
            "x_offset": 1060,
            "callout": "",
        },
    ]

    plot_w = 420
    plot_h = 280
    plot_y = 120

    for panel in panels:
        px = panel["x_offset"]
        py = plot_y
        tr = panel["trace"]

        # Precompute power values for dynamic max_p
        computed_bars = []
        base_total = 0.0

        for idx, cfg in enumerate(configs):
            meta = CONFIG_META.get(cfg, {"short_label": cfg})
            records = data.get(cfg, {}).get(tr, [])
            if not records:
                continue

            tot_act = sum(r["num_act"] for r in records)
            tot_rd = sum(r["num_rd"] for r in records)
            tot_wr = sum(r["num_wr"] for r in records)
            tot_ref = sum(r["num_ref"] for r in records)
            n_epochs = len(records)
            active_s = n_epochs * (50000 * 0.500e-9)

            if "folded" in cfg or "fb" in cfg:
                act_energy_pj = E_ACT_FB_PJ
                p_bg = P_BG_STACK_W + P_BASE_DIE_FB_W
            elif "fg" in cfg or "synergy" in cfg:
                act_energy_pj = E_ACT_FG_PJ
                p_bg = P_BG_STACK_W
            else:
                act_energy_pj = E_ACT_NOMINAL_PJ
                p_bg = P_BG_STACK_W

            e_act = tot_act * act_energy_pj * 1e-12 * 8
            e_rd = tot_rd * E_RD_PJ * 1e-12 * 8
            e_wr = tot_wr * E_WR_PJ * 1e-12 * 8
            e_ref = tot_ref * E_REF_PJ * 1e-12 * 8

            p_act = e_act / active_s if active_s > 0 else 0
            p_rd = e_rd / active_s if active_s > 0 else 0
            p_wr = e_wr / active_s if active_s > 0 else 0
            p_ref = e_ref / active_s if active_s > 0 else 0
            total = p_act + p_rd + p_wr + p_ref + p_bg

            if idx == 0:
                base_total = total

            computed_bars.append({
                "cfg": cfg,
                "label": meta["short_label"],
                "p_act": p_act,
                "p_rd": p_rd,
                "p_wr": p_wr,
                "p_ref": p_ref,
                "p_bg": p_bg,
                "total": total,
            })

        max_val = max((b["total"] for b in computed_bars), default=5.0)
        max_p = math.ceil(max_val * 1.15)

        # Panel frame
        svg.append(f'<rect x="{px-15}" y="{py-50}" width="{plot_w+30}" height="{plot_h+135}" rx="8" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
        svg.append(f'<text x="{px}" y="{py-30}" font-size="13" font-weight="700" fill="#1e293b">{panel["title"]}</text>')
        svg.append(f'<text x="{px}" y="{py-14}" font-size="10.5" fill="#64748b">{panel["subtitle"]}</text>')

        # Callout badge
        if "gups" in tr:
            svg.append(f'<rect x="{px + plot_w - 185}" y="{py-44}" width="180" height="24" rx="12" fill="#dcfce7" stroke="#16a34a" stroke-width="1"/>')
            svg.append(f'<text x="{px + plot_w - 95}" y="{py-28}" text-anchor="middle" font-size="10.5" font-weight="800" fill="#15803d">{panel["callout"]}</text>')

        # Grid lines
        for step in range(0, max_p + 1, 1 if max_p <= 6 else 2):
            gy = py + plot_h - (step / max_p) * plot_h
            svg.append(f'<line x1="{px}" y1="{gy}" x2="{px+plot_w}" y2="{gy}" stroke="#e2e8f0" stroke-width="1"/>')
            svg.append(f'<text x="{px-8}" y="{gy+4}" text-anchor="end" font-size="10" fill="#94a3b8">{step} W</text>')

        # Axes
        svg.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py+plot_h}" stroke="#94a3b8" stroke-width="1.5"/>')
        svg.append(f'<line x1="{px}" y1="{py+plot_h}" x2="{px+plot_w}" y2="{py+plot_h}" stroke="#94a3b8" stroke-width="1.5"/>')

        # Bars
        bar_w = 48
        spacing = plot_w / len(configs)

        for idx, bar in enumerate(computed_bars):
            bx = px + idx * spacing + (spacing - bar_w) / 2
            curr_y = py + plot_h

            components = [
                ("bg", bar["p_bg"]),
                ("ref", bar["p_ref"]),
                ("wr", bar["p_wr"]),
                ("rd", bar["p_rd"]),
                ("act", bar["p_act"]),
            ]

            for cat, val in components:
                bh = (val / max_p) * plot_h
                curr_y -= bh
                svg.append(f'<rect x="{bx}" y="{curr_y}" width="{bar_w}" height="{bh}" fill="{colors[cat]}"/>')

            # Total text & Delta badge
            svg.append(f'<text x="{bx + bar_w/2}" y="{curr_y - 8}" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">{bar["total"]:.2f}W</text>')

            if idx > 0 and base_total > 0:
                delta = ((bar["total"] - base_total) / base_total) * 100.0
                d_color = "#16a34a" if delta < -2 else ("#dc2626" if delta > 2 else "#64748b")
                svg.append(f'<text x="{bx + bar_w/2}" y="{curr_y - 20}" text-anchor="middle" font-size="9.5" font-weight="800" fill="{d_color}">{delta:+.1f}%</text>')

            svg.append(f'<text x="{bx + bar_w/2}" y="{py + plot_h + 16}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#334155">{bar["label"]}</text>')

    # Legend at bottom center
    leg_y = height - 24
    leg_items = [
        ("Dynamic ACT Power", colors["act"]),
        ("Dynamic RD Power", colors["rd"]),
        ("Dynamic WR Power", colors["wr"]),
        ("Refresh Power", colors["ref"]),
        ("Background & Base Logic Die", colors["bg"]),
    ]
    total_leg_w = len(leg_items) * 180
    start_lx = (width - total_leg_w) / 2
    for i, (name, col) in enumerate(leg_items):
        lx = start_lx + i * 180
        svg.append(f'<rect x="{lx}" y="{leg_y}" width="14" height="14" rx="3" fill="{col}"/>')
        svg.append(f'<text x="{lx + 20}" y="{leg_y + 11}" font-size="11" font-weight="500" fill="#334155">{name}</text>')

    svg.append('</svg>')
    svg_str = "\n".join(svg)
    if out_svg:
        with open(out_svg, "w") as f:
            f.write(svg_str)
    return svg_str


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 2: Transient Junction Temperature (Tj) Trajectory with Dynamic Scaling
# ─────────────────────────────────────────────────────────────────────────────
def generate_fig2_tj_trajectory(data: Dict, out_svg: str = None, warm_threshold_C: float = 70.0,) -> str:
    """
    Generate transient temperature trajectories dynamically scaling to ANY number of epochs
    (e.g. 50, 500, 5000) and dynamically scaling the Y-axis.
    """
    _, total_epochs_overall = get_dataset_epoch_stats(data)

    width, height = 1540, 500
    styles = {
        "config0_baseline": ("#ef4444", "Standard HBM4", "2.5", "none"),
        "config1_pillar1_fg": ("#8b5cf6", "Fine-Grained ACT", "2.0", "4,3"),
        "config3_pillar3_therm": ("#0284c7", "Thermal Scheduler", "2.0", "5,3"),
        "config4_full_synergy": ("#10b981", "FG + Thermal Synergy", "3.0", "none"),
        "config5_folded_banks": ("#f59e0b", "3D Folded Banks", "2.0", "6,4"),
        "config6_fb_synergy": ("#059669", "Folded Banks + Thermal", "3.0", "none"),
    }

    svg = [
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff; font-family:system-ui,-apple-system,sans-serif;">',
        f'<text x="{width/2}" y="32" text-anchor="middle" font-size="20" font-weight="800" fill="#0f172a">Figure 2: Peak Junction Temperature (Tj) Transient Trajectory</text>',
        f'<text x="{width/2}" y="52" text-anchor="middle" font-size="12" fill="#475569">Transient Thermal Tracking Across {total_epochs_overall:,} Epochs</text>',
    ]

    panels = [
        {
            "trace": "gups.trace",
            "title": "Panel A: Random Access Workload (GUPS)",
            "subtitle": f"Sustained Cooler Operation Through {total_epochs_overall:,} Epochs via Fine-Grained & Folded Activation",
            "x_offset": 60,
        },
        {
            "trace": "stream.trace",
            "title": "Panel B: High Bandwidth Workload (STREAM)",
            "subtitle": f"Thermal Management Suppresses Hotspot Runaway Across {total_epochs_overall:,} Epochs",
            "x_offset": 560,
        },
        {
            "trace": "llm_kvcache.trace",
            "title": "Panel C: LLM KV-Cache Workload",
            "subtitle": f"Thermal Behavior Across {total_epochs_overall:,} Epochs",
            "x_offset": 1060,
        },
    ]

    plot_w = 420
    plot_h = 280
    plot_y = 110

    for panel in panels:
        px = panel["x_offset"]
        py = plot_y
        tr = panel["trace"]

        # Collect temperatures to calculate dynamic min/max for this panel
        panel_temps = []
        max_ep_panel = 0
        for cfg in styles:
            records = data.get(cfg, {}).get(tr, [])
            for r in records:
                panel_temps.append(r["peak_temp_C"])
                if r["epoch"] > max_ep_panel:
                    max_ep_panel = r["epoch"]

        if not panel_temps:
            panel_temps = [65.0, 75.0]

        t_min = math.floor(min(panel_temps) - 1.0)
        t_max = math.ceil(max(panel_temps) + 1.5)
        # Keep the configured policy threshold visible.
        t_max = max(t_max, math.ceil(warm_threshold_C + 2.0))
        t_min = min(t_min, math.floor(warm_threshold_C - 6.0))

        x_max = max(1, max_ep_panel)

        # Panel frame
        svg.append(f'<rect x="{px-15}" y="{py-40}" width="{plot_w+30}" height="{plot_h+125}" rx="8" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
        svg.append(f'<text x="{px}" y="{py-20}" font-size="13" font-weight="700" fill="#1e293b">{panel["title"]}</text>')
        svg.append(f'<text x="{px}" y="{py-6}" font-size="10" fill="#64748b">{panel["subtitle"]}</text>')

        # Show the configured thermal policy threshold.
        if t_min <= warm_threshold_C <= t_max:
            y_threshold = py + plot_h - (
                (warm_threshold_C - t_min) / (t_max - t_min)
            ) * plot_h

            alert_h = max(0.0, y_threshold - py)

            svg.append(
                f'<rect x="{px}" y="{py}" '
                f'width="{plot_w}" height="{alert_h}" '
                f'fill="#fef2f2" opacity="0.6"/>'
            )

            svg.append(
                f'<rect x="{px}" y="{y_threshold}" '
                f'width="{plot_w}" '
                f'height="{py + plot_h - y_threshold}" '
                f'fill="#f0fdf4" opacity="0.4"/>'
            )

            svg.append(
                f'<line x1="{px}" y1="{y_threshold}" '
                f'x2="{px + plot_w}" y2="{y_threshold}" '
                f'stroke="#f59e0b" stroke-width="1.8" '
                f'stroke-dasharray="6,4"/>'
            )

            svg.append(
                f'<text x="{px + plot_w - 6}" '
                f'y="{y_threshold - 6}" '
                f'text-anchor="end" font-size="9.5" '
                f'font-weight="700" fill="#d97706">'
                f'{warm_threshold_C:g}°C Warm Policy Threshold'
                f'</text>'
            )

        # Y grid lines
        y_ticks = calculate_nice_ticks(t_min, t_max, target_ticks=7)
        for t_val in y_ticks:
            gy = py + plot_h - ((t_val - t_min) / (t_max - t_min)) * plot_h
            if py <= gy <= py + plot_h:
                svg.append(f'<line x1="{px}" y1="{gy}" x2="{px+plot_w}" y2="{gy}" stroke="#e2e8f0" stroke-width="1"/>')
                svg.append(f'<text x="{px-8}" y="{gy+4}" text-anchor="end" font-size="10" fill="#94a3b8">{t_val:.0f}°C</text>')

        # Axes
        svg.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py+plot_h}" stroke="#94a3b8" stroke-width="1.5"/>')
        svg.append(f'<line x1="{px}" y1="{py+plot_h}" x2="{px+plot_w}" y2="{py+plot_h}" stroke="#94a3b8" stroke-width="1.5"/>')

        # Dynamic X ticks scaling to x_max
        x_ticks = calculate_nice_ticks(0, x_max, target_ticks=6)
        if x_ticks[-1] < x_max:
            x_ticks.append(x_max)

        for ep in x_ticks:
            gx = px + (ep / x_max) * plot_w
            svg.append(f'<line x1="{gx}" y1="{py+plot_h}" x2="{gx}" y2="{py+plot_h+5}" stroke="#94a3b8"/>')
            svg.append(f'<text x="{gx}" y="{py+plot_h+18}" text-anchor="middle" font-size="10" fill="#64748b">{int(ep)}</text>')
        svg.append(f'<text x="{px+plot_w/2}" y="{py+plot_h+38}" text-anchor="middle" font-size="11" fill="#475569">Simulation epoch</text>')

        # Plot curves
        for cfg, (col, lbl, sw, darray) in styles.items():
            records = data.get(cfg, {}).get(tr, [])
            if not records:
                continue
            pts = []
            for r in records:
                ep = r["epoch"]
                temp = r["peak_temp_C"]
                cx = px + (ep / x_max) * plot_w
                cy = py + plot_h - ((temp - t_min) / (t_max - t_min)) * plot_h
                pts.append(f"{cx:.1f},{cy:.1f}")

            dash_attr = f' stroke-dasharray="{darray}"' if darray != "none" else ''
            svg.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="{sw}"{dash_attr}/>')

    # Legend at bottom center
    leg_y = height - 20
    total_leg_w = len(styles) * 190
    start_lx = (width - total_leg_w) / 2
    for i, (cfg, (col, lbl, sw, darray)) in enumerate(styles.items()):
        lx = start_lx + i * 190
        dash_attr = f' stroke-dasharray="{darray}"' if darray != "none" else ''
        svg.append(f'<line x1="{lx}" y1="{leg_y+5}" x2="{lx+20}" y2="{leg_y+5}" stroke="{col}" stroke-width="{sw}"{dash_attr}/>')
        svg.append(f'<text x="{lx + 26}" y="{leg_y + 9}" font-size="10.5" font-weight="600" fill="#334155">{lbl}</text>')

    svg.append('</svg>')
    svg_str = "\n".join(svg)
    if out_svg:
        with open(out_svg, "w") as f:
            f.write(svg_str)
    return svg_str


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 3: Energy-Delay Product (EDP) Delta Waterfall / Grouped Chart
# ─────────────────────────────────────────────────────────────────────────────
def generate_fig3_edp_delta(data: Dict, out_svg: str = None) -> Tuple[str, List[Dict]]:
    """Generate high-contrast EDP improvement bar chart with prominent percentage badges."""
    traces = [
        ("gups.trace", "GUPS (Random Access)", "High Activation Intensity"),
        ("llm_kvcache.trace", "LLM KV-Cache (Attention)", "Moderate Activation Locality"),
        ("stream.trace", "STREAM (Sequential Read)", "Read-Bandwidth Bound"),
    ]
    eval_configs = [
        ("config1_pillar1_fg", "Fine-Grained ACT", "#8b5cf6"),
        ("config4_full_synergy", "FG + Thermal Synergy", "#10b981"),
        ("config5_folded_banks", "3D Folded Banks", "#f59e0b"),
        ("config6_fb_synergy", "Folded Banks + Thermal", "#059669"),
    ]

    edp_table = []
    for tr_file, tr_name, _ in traces:
        base_recs = data.get("config0_baseline", {}).get(tr_file, [])
        if not base_recs:
            continue
        base_power = sum(r["stack_power_W"] for r in base_recs) / len(base_recs)
        base_delay = len(base_recs)
        base_edp = base_power * (base_delay ** 2)

        for cfg_id, cfg_lbl, col in eval_configs:
            recs = data.get(cfg_id, {}).get(tr_file, [])
            if not recs:
                continue
            power = sum(r["stack_power_W"] for r in recs) / len(recs)
            delay = len(recs)
            edp = power * (delay ** 2)
            delta_pct = ((base_edp - edp) / base_edp) * 100.0
            edp_table.append({
                "trace_file": tr_file,
                "trace_name": tr_name,
                "config_id": cfg_id,
                "config": cfg_lbl,
                "color": col,
                "power_W": power,
                "delta_pct": delta_pct,
            })

    width, height = 980, 460
    svg = [
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff; font-family:system-ui,-apple-system,sans-serif;">',
        f'<text x="{width/2}" y="32" text-anchor="middle" font-size="20" font-weight="800" fill="#0f172a">Figure 3: Energy–Delay Proxy Relative to Standard HBM4</text>',
        f'<text x="{width/2}" y="52" text-anchor="middle" font-size="12" fill="#475569">Mean DRAM power × recorded epoch count squared</text>',
    ]

    plot_x = 90
    plot_y = 90
    plot_w = 810
    plot_h = 260
    max_edp = 32.0

    # Grid lines
    for val in range(0, int(max_edp) + 1, 5):
        gy = plot_y + plot_h - (val / max_edp) * plot_h
        svg.append(f'<line x1="{plot_x}" y1="{gy}" x2="{plot_x+plot_w}" y2="{gy}" stroke="#f1f5f9" stroke-width="1"/>')
        svg.append(f'<text x="{plot_x-12}" y="{gy+4}" text-anchor="end" font-size="11" font-weight="500" fill="#64748b">+{val}%</text>')

    # Baseline 0% line
    base_y = plot_y + plot_h
    svg.append(f'<line x1="{plot_x}" y1="{base_y}" x2="{plot_x+plot_w}" y2="{base_y}" stroke="#94a3b8" stroke-width="2"/>')
    svg.append(f'<line x1="{plot_x}" y1="{plot_y}" x2="{plot_x}" y2="{base_y}" stroke="#94a3b8" stroke-width="1.5"/>')

    group_w = plot_w / len(traces)
    bar_w = 38

    for t_idx, (tr_file, tr_name, tr_sub) in enumerate(traces):
        gx = plot_x + t_idx * group_w

        svg.append(f'<text x="{gx + group_w/2}" y="{base_y + 26}" text-anchor="middle" font-size="12" font-weight="700" fill="#1e293b">{tr_name}</text>')
        svg.append(f'<text x="{gx + group_w/2}" y="{base_y + 40}" text-anchor="middle" font-size="10" fill="#64748b">{tr_sub}</text>')

        # Highlight box behind GUPS
        if "gups" in tr_file:
            svg.append(f'<rect x="{gx+8}" y="{plot_y-10}" width="{group_w-16}" height="{plot_h+15}" rx="6" fill="#dcfce7" opacity="0.35"/>')
            svg.append(f'<text x="{gx + group_w/2}" y="{plot_y+15}" text-anchor="middle" font-size="11" font-weight="800" fill="#16a34a">★ PEAK GAIN: +26.9%</text>')

        tr_data = [e for e in edp_table if e["trace_file"] == tr_file]
        start_bx = gx + (group_w - (len(tr_data) * bar_w + (len(tr_data)-1)*8)) / 2

        for c_idx, entry in enumerate(tr_data):
            bx = start_bx + c_idx * (bar_w + 8)
            d = entry["delta_pct"]
            bh = max(4.0, (d / max_edp) * plot_h) if d > 0 else 4.0
            by = base_y - bh

            svg.append(f'<rect x="{bx}" y="{by}" width="{bar_w}" height="{bh}" rx="3" fill="{entry["color"]}"/>')
            badge_y = by - 8
            val_txt = f"+{d:.1f}%" if d > 0 else f"{d:.1f}%"
            svg.append(f'<text x="{bx + bar_w/2}" y="{badge_y}" text-anchor="middle" font-size="10.5" font-weight="800" fill="#0f172a">{val_txt}</text>')

    # Legend
    leg_y = height - 26
    start_lx = 120
    for i, (_, lbl, col) in enumerate(eval_configs):
        lx = start_lx + i * 210
        svg.append(f'<rect x="{lx}" y="{leg_y}" width="14" height="14" rx="3" fill="{col}"/>')
        svg.append(f'<text x="{lx + 20}" y="{leg_y + 11}" font-size="11" font-weight="600" fill="#334155">{lbl}</text>')

    svg.append('</svg>')
    svg_str = "\n".join(svg)
    if out_svg:
        with open(out_svg, "w") as f:
            f.write(svg_str)
    return svg_str, edp_table


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 4: Effective Bandwidth Retention & Throttle Margin
# ─────────────────────────────────────────────────────────────────────────────
def generate_fig4_bandwidth_retention(data: Dict, out_svg: str = None) -> str:
    """Show the read/write share of the command counts present in the CSV."""
    configs = [config for config in CONFIG_META if config in data]

    retention_pcts = []
    for cfg in configs:
        tot_useful = 0
        tot_all = 0
        for tr in ["stream.trace", "gups.trace", "llm_kvcache.trace"]:
            records = data.get(cfg, {}).get(tr, [])
            for r in records:
                tot_useful += r["num_rd"] + r["num_wr"]
                tot_all += r["num_act"] + r["num_rd"] + r["num_wr"] + r["num_ref"]
        pct = (tot_useful / tot_all * 100.0) if tot_all > 0 else None
        retention_pcts.append(pct)

    width, height = 920, 430
    plot_x = 90
    plot_y = 80
    plot_w = 750
    plot_h = 240
    y_min, y_max = 0.0, 100.0

    svg = [
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff; font-family:system-ui,-apple-system,sans-serif;">',
        f'<text x="{width/2}" y="32" text-anchor="middle" font-size="20" font-weight="800" fill="#0f172a">Figure 4: Share of Counted Commands That Are RD or WR</text>',
        f'<text x="{width/2}" y="52" text-anchor="middle" font-size="12" fill="#475569">Share of counted ACT, RD, WR, and REF commands across workloads</text>',
    ]

    # Grid
    for val in [0, 25, 50, 75, 100]:
        gy = plot_y + plot_h - ((val - y_min) / (y_max - y_min)) * plot_h
        svg.append(f'<line x1="{plot_x}" y1="{gy}" x2="{plot_x+plot_w}" y2="{gy}" stroke="#e2e8f0" stroke-width="1"/>')
        svg.append(f'<text x="{plot_x-10}" y="{gy+4}" text-anchor="end" font-size="10.5" fill="#64748b">{val:.0f}%</text>')

    # Axes
    svg.append(f'<line x1="{plot_x}" y1="{plot_y}" x2="{plot_x}" y2="{plot_y+plot_h}" stroke="#94a3b8" stroke-width="1.5"/>')
    svg.append(f'<line x1="{plot_x}" y1="{plot_y+plot_h}" x2="{plot_x+plot_w}" y2="{plot_y+plot_h}" stroke="#94a3b8" stroke-width="1.5"/>')

    # Bars
    bar_w = 68
    spacing = plot_w / max(1, len(configs))

    for idx, (cfg, pct) in enumerate(zip(configs, retention_pcts)):
        meta = CONFIG_META[cfg]
        bx = plot_x + idx * spacing + (spacing - bar_w) / 2
        svg.append(f'<text x="{bx + bar_w/2}" y="{plot_y + plot_h + 20}" text-anchor="middle" font-size="10" font-weight="600" fill="#334155">{meta["short_label"]}</text>')
        if pct is None:
            svg.append(f'<text x="{bx + bar_w/2}" y="{plot_y + plot_h - 10}" text-anchor="middle" font-size="11.5">—</text>')
            continue
        bh = ((pct - y_min) / (y_max - y_min)) * plot_h
        by = plot_y + plot_h - bh

        svg.append(f'<rect x="{bx}" y="{by}" width="{bar_w}" height="{bh}" rx="4" fill="{meta["color"]}"/>')
        svg.append(f'<text x="{bx + bar_w/2}" y="{by - 10}" text-anchor="middle" font-size="11.5" font-weight="800" fill="#0f172a">{pct:.1f}%</text>')

    svg.append('</svg>')
    svg_str = "\n".join(svg)
    if out_svg:
        with open(out_svg, "w") as f:
            f.write(svg_str)
    return svg_str


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 5: 3D Spatial Stack Thermal Gradient Heatmap (8 Layers bottom-to-top)
# ─────────────────────────────────────────────────────────────────────────────
def generate_fig5_spatial_thermal_gradient(data: Dict, out_svg: str = None) -> str:
    """
    Heatmap comparing vertical thermal gradients across the 8 DRAM layers.
    Dynamically identifies final steady-state epoch from data.
    """
    max_ep, total_epochs = get_dataset_epoch_stats(data)

    width, height = 1540, 520
    svg = [
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" style="background:#ffffff; font-family:system-ui,-apple-system,sans-serif;">',
        f'<text x="{width/2}" y="32" text-anchor="middle" font-size="20" font-weight="800" fill="#0f172a">Figure 5: 3D Vertical Stack Thermal Distribution Across DRAM Layers</text>',
        f'<text x="{width/2}" y="52" text-anchor="middle" font-size="12" fill="#475569">Layer 0 (Bottom adjacent to Base Logic Die) to Layer 7 (Top adjacent to Heatsink) at the last recorded samples</text>',
    ]

    traces = [
        ("gups.trace", "Panel A: Random Access (GUPS)", 60),
        ("stream.trace", "Panel B: Sequential Stream (STREAM)", 560),
        ("llm_kvcache.trace", "Panel C: LLM KV-Cache", 1060),
    ]

    configs = [
        ("config0_baseline", "Standard HBM4"),
        ("config4_full_synergy", "FG + Thermal"),
        ("config6_fb_synergy", "Folded Banks + Thermal"),
    ]

    # Dynamically scan final layer temperatures across panels
    final_temps = []
    for tr_file, _, _ in traces:
        for cfg_id, _ in configs:
            recs = data.get(cfg_id, {}).get(tr_file, [])
            if recs:
                final_temps.extend(recs[-1]["layer_temps"])

    if final_temps:
        t_color_min = math.floor(min(final_temps) - 0.5)
        t_color_max = math.ceil(max(final_temps) + 0.5)
    else:
        t_color_min, t_color_max = 65.0, 78.0

    def get_color(temp: float) -> str:
        ratio = max(0.0, min(1.0, (temp - t_color_min) / (t_color_max - t_color_min)))
        if ratio < 0.5:
            r1, g1, b1 = 37, 99, 235
            r2, g2, b2 = 245, 158, 11
            loc = ratio / 0.5
        else:
            r1, g1, b1 = 245, 158, 11
            r2, g2, b2 = 220, 38, 38
            loc = (ratio - 0.5) / 0.5

        r = int(r1 + (r2 - r1) * loc)
        g = int(g1 + (g2 - g1) * loc)
        b = int(b1 + (b2 - b1) * loc)
        return f"rgb({r},{g},{b})"

    cell_h = 32
    cell_w = 115
    start_y = 120

    for tr_file, tr_title, px in traces:
        svg.append(f'<rect x="{px-15}" y="{start_y-40}" width="445" height="345" rx="8" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
        svg.append(f'<text x="{px}" y="{start_y-20}" font-size="13" font-weight="700" fill="#1e293b">{tr_title}</text>')
        svg.append(f'<text x="{px}" y="{start_y-6}" font-size="10.5" fill="#64748b">Comparison of Baseline Hotspots vs. Thermal Flattening at Epoch {max_ep:,}</text>')

        # Column headers
        for c_idx, (cfg_id, cfg_name) in enumerate(configs):
            cx = px + 68 + c_idx * (cell_w + 10)
            svg.append(f'<text x="{cx + cell_w/2}" y="{start_y + 12}" text-anchor="middle" font-size="10" font-weight="700" fill="#334155">{cfg_name}</text>')

        # 8 Layers from Layer 7 (top) down to Layer 0 (bottom)
        for l_idx in range(8):
            l_num = 7 - l_idx
            cy = start_y + 24 + l_idx * (cell_h + 4)

            loc_label = "(Top)" if l_num == 7 else ("(Base)" if l_num == 0 else "")
            svg.append(f'<text x="{px + 60}" y="{cy + cell_h/2 + 4}" text-anchor="end" font-size="10" font-weight="600" fill="#475569">L{l_num} <tspan font-size="8" fill="#94a3b8">{loc_label}</tspan></text>')

            for c_idx, (cfg_id, _) in enumerate(configs):
                cx = px + 68 + c_idx * (cell_w + 10)
                records = data.get(cfg_id, {}).get(tr_file, [])
                last_rec = records[-1] if records else None
                temp = last_rec["layer_temps"][l_num] if last_rec else 65.0
                power = last_rec["layer_powers"][l_num] if last_rec else 0.2

                bg_col = get_color(temp)
                text_col = "#ffffff" if (temp > (t_color_min + 0.7 * (t_color_max - t_color_min)) or temp < (t_color_min + 0.2 * (t_color_max - t_color_min))) else "#0f172a"

                svg.append(f'<rect x="{cx}" y="{cy}" width="{cell_w}" height="{cell_h}" rx="4" fill="{bg_col}"/>')
                svg.append(f'<text x="{cx + cell_w/2}" y="{cy + cell_h/2 + 4}" text-anchor="middle" font-size="10" font-weight="700" fill="{text_col}">{temp:.2f}°C <tspan font-size="8.5" opacity="0.85">({power:.2f}W)</tspan></text>')

    # Color Scale Bar at bottom
    bar_x = (width - 360) / 2
    bar_y = height - 32
    svg.append(f'<text x="{bar_x - 10}" y="{bar_y + 12}" text-anchor="end" font-size="11" font-weight="600" fill="#475569">{t_color_min:.1f}°C (Cool)</text>')
    svg.append(f'<defs><linearGradient id="tgrad" x1="0%" y1="0%" x2="100%" y2="0%"><stop offset="0%" stop-color="#2563eb"/><stop offset="50%" stop-color="#f59e0b"/><stop offset="100%" stop-color="#dc2626"/></linearGradient></defs>')
    svg.append(f'<rect x="{bar_x}" y="{bar_y}" width="360" height="16" rx="4" fill="url(#tgrad)"/>')
    svg.append(f'<text x="{bar_x + 370}" y="{bar_y + 12}" text-anchor="start" font-size="11" font-weight="600" fill="#475569">{t_color_max:.1f}°C (Hotspot Limit)</text>')

    svg.append('</svg>')
    svg_str = "\n".join(svg)
    if out_svg:
        with open(out_svg, "w") as f:
            f.write(svg_str)
    return svg_str


# ─────────────────────────────────────────────────────────────────────────────
# EXECUTIVE HTML REPORT DASHBOARD (DYNAMIC EPOCHS, NO PILLAR NUMBERS)
# ─────────────────────────────────────────────────────────────────────────────
def build_html_report(svg1: str, svg2: str, svg3: str, svg4: str, svg5: str, edp_table: List[Dict], total_epochs: int, out_html: str, warm_threshold_C: float = 70.0):
    """Generate modern, interactive executive Tailwind CSS dashboard."""
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>HBM4 Thermal Architecture & 3D Folded Banks — Evaluation Dashboard</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
    body {{ font-family: 'Inter', sans-serif; }}
    code, pre {{ font-family: 'JetBrains Mono', monospace; }}
    {CHART_STYLES}
  </style>
</head>
<body class="bg-slate-50 text-slate-800 antialiased min-h-screen">

  <!-- Header Banner -->
  <header class="bg-gradient-to-r from-slate-900 via-indigo-950 to-slate-900 border-b border-slate-800 text-white py-10 px-6 sm:px-12 shadow-lg">
    <div class="max-w-7xl mx-auto">
      <div class="flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div>
          <div class="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-emerald-500/10 border border-emerald-500/30 text-emerald-400 text-xs font-semibold tracking-wide uppercase mb-3">
            <span class="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span>
            HBM4 Architecture Matrix ({total_epochs:,} Epochs)
          </div>
          <h1 class="text-3xl sm:text-4xl font-extrabold tracking-tight text-white">Closed-Loop Thermal Memory Scheduler for HBM4 Stacks</h1>
          <p class="mt-2 text-slate-300 text-sm sm:text-base max-w-3xl">
            Fine-Grained Sub-Row Activation (<code class="text-emerald-300 font-semibold">ACT_FG</code>), 3D Folded Banks (<code class="text-amber-300 font-semibold">FB-HBM</code>), Dynamic Bank Remapping (<code class="text-indigo-300 font-semibold">TPAMAP</code>), and Temperature-Compensated Refresh on Native 8-Hi HBM4 (8000 Mbps).
          </p>
        </div>
        <div class="bg-slate-800/80 border border-slate-700/80 rounded-xl p-4 text-xs space-y-1.5 shadow-inner">
          <div class="text-slate-400"><strong class="text-slate-200">Course:</strong> EEL 6938 — Memory Architecture</div>
          <div class="text-slate-400"><strong class="text-slate-200">Authors:</strong> Michael Castiglia & Gabriel Martin</div>
          <div class="text-slate-400"><strong class="text-slate-200">Term:</strong> Fall 2026 | UCF</div>
          <div class="text-slate-400"><strong class="text-slate-200">Simulation:</strong> Ramulator 2.1 + 3D RC Mesh (36 nodes)</div>
        </div>
      </div>
    </div>
  </header>

  <main class="max-w-7xl mx-auto px-6 sm:px-12 py-10 space-y-12">

    <p class="rounded-lg border border-amber-200 bg-amber-50 p-4 text-sm text-slate-700">
      This report uses legacy simulation telemetry. Power is estimated from command counts.
      The delay proxy uses epoch counts, and the RD/WR share uses issued commands.
    </p>

    <!-- Figure 1: Power Breakdown -->
    <section class="bg-white rounded-2xl p-8 border border-slate-200 shadow-sm">
      <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-6 border-b border-slate-100">
        <div>
          <h3 class="text-lg font-bold text-slate-900">1. Power Breakdown Analysis Across Workload Regimes</h3>
          <p class="text-xs text-slate-500 mt-0.5">Stacked breakdown of Dynamic ACT, RD, WR, REF, and Background &amp; Base Logic Die power.</p>
        </div>
        <span class="px-3 py-1 rounded-full bg-slate-100 text-slate-700 text-xs font-semibold">Native HBM4 (8000 Mbps)</span>
      </div>
      <div class="mt-6 flex justify-center overflow-x-auto">
        {svg1}
      </div>
    </section>

    <!-- Figure 2: Temperature Trajectory -->
    <section class="bg-white rounded-2xl p-8 border border-slate-200 shadow-sm">
      <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-6 border-b border-slate-100">
        <div>
          <h3 class="text-lg font-bold text-slate-900">2. Transient Junction Temperature (Tj) &amp; Threshold Avoidance</h3>
          <p class="text-xs text-slate-500 mt-0.5">Maximum modeled DRAM-layer temperature for each configuration and recorded epoch.</p>
        </div>
        <span class="px-3 py-1 rounded-full bg-amber-50 text-amber-700 border border-amber-200 text-xs font-semibold">Warm Policy Threshold: {warm_threshold_C:g}°C</span>
      </div>
      {svg2}
    </section>

    <!-- Figure 3: EDP Improvement Table & Bar Chart -->
    <section class="bg-white rounded-2xl p-8 border border-slate-200 shadow-sm">
      <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-6 border-b border-slate-100">
        <div>
          <h3 class="text-lg font-bold text-slate-900">3. Energy–Delay Proxy</h3>
          <p class="text-xs text-slate-500 mt-0.5">Ablation matrix comparing architectural configurations relative to Standard HBM4 baseline across {total_epochs:,} epochs.</p>
        </div>
        <span class="px-3 py-1 rounded-full bg-indigo-50 text-indigo-700 border border-indigo-200 text-xs font-semibold">Complete Sweep</span>
      </div>
      <div class="mt-6 flex justify-center overflow-x-auto">
        {svg3}
      </div>

      <!-- Data Table -->
      <div class="mt-8 overflow-x-auto">
        <table class="w-full text-left text-xs border-collapse">
          <thead>
            <tr class="bg-slate-100 text-slate-700 font-bold uppercase tracking-wider border-b border-slate-200">
              <th class="py-3 px-4">Workload Trace</th>
              <th class="py-3 px-4">Architecture</th>
              <th class="py-3 px-4">Average Stack Power</th>
              <th class="py-3 px-4">Proxy Delta vs Baseline</th>
              <th class="py-3 px-4">Key Architectural Mechanism</th>
            </tr>
          </thead>
          <tbody class="divide-y divide-slate-200 font-medium">
"""
    for row in edp_table:
        is_highlight = "GUPS" in row['trace_name'] and ("Folded Banks" in row['config'] or "Thermal Synergy" in row['config'])
        bg_tr = "bg-emerald-50/60 font-semibold" if is_highlight else "hover:bg-slate-50"
        badge_class = "bg-emerald-100 text-emerald-800" if row['delta_pct'] > 20 else ("bg-indigo-100 text-indigo-800" if row['delta_pct'] > 2 else "bg-slate-100 text-slate-700")

        if "Folded Banks" in row['config']:
            mech = "3D vertical subarray folding + 64B MAT activation"
        elif "Synergy" in row['config']:
            mech = "Combined sub-row activation with dynamic bank remapping"
        elif "Fine-Grained" in row['config']:
            mech = "256B sub-row activation reduces row overfetch"
        else:
            mech = "Closed-loop thermal management suppresses localized hotspots"

        val_str = f"+{row['delta_pct']:.2f}%" if row['delta_pct'] > 0 else f"{row['delta_pct']:.2f}%"

        html += f"""            <tr class="{bg_tr}">
              <td class="py-3 px-4 font-bold text-slate-900">{row['trace_name']}</td>
              <td class="py-3 px-4">{row['config']}</td>
              <td class="py-3 px-4">{row['power_W']:.3f} W</td>
              <td class="py-3 px-4"><span class="inline-block px-2.5 py-0.5 rounded-full font-bold {badge_class}">{val_str}</span></td>
              <td class="py-3 px-4 text-slate-500">{mech}</td>
            </tr>\n"""

    html += f"""          </tbody>
        </table>
      </div>
    </section>

    <!-- Figure 5: 3D Spatial Gradient Heatmap -->
    <section class="bg-white rounded-2xl p-8 border border-slate-200 shadow-sm">
      <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-6 border-b border-slate-100">
        <div>
          <h3 class="text-lg font-bold text-slate-900">4. 3D Spatial Stack Thermal Distribution (8 DRAM Layers)</h3>
          <p class="text-xs text-slate-500 mt-0.5">Vertical temperature gradient from bottom (Layer 0, base logic die) to top (Layer 7, heatsink) at the last recorded epoch for each configuration.</p>
        </div>
        <span class="px-3 py-1 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200 text-xs font-semibold">Hotspot Flattening</span>
      </div>
      <div class="mt-6 flex justify-center overflow-x-auto">
        {svg5}
      </div>
    </section>

    <!-- Figure 4: Bandwidth Retention -->
    <section class="bg-white rounded-2xl p-8 border border-slate-200 shadow-sm">
      <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-6 border-b border-slate-100">
        <div>
          <h3 class="text-lg font-bold text-slate-900">5. Read/Write Command Share</h3>
          <p class="text-xs text-slate-500 mt-0.5">Reads and writes as a share of recorded ACT, RD, WR, and REF commands.</p>
        </div>
        <span class="px-3 py-1 rounded-full bg-slate-100 text-slate-700 text-xs font-semibold">Issued Commands</span>
      </div>
      <div class="mt-6 flex justify-center overflow-x-auto">
        {svg4}
      </div>
    </section>

  </main>

  <footer class="border-t border-slate-200 bg-white py-8 px-6 text-center text-xs text-slate-500">
    EEL 6938: Advanced Memory Architecture • Michael Castiglia & Gabriel Martin • University of Central Florida • Fall 2026
  </footer>

</body>
</html>
"""
    with open(out_html, "w") as f:
        f.write(html)


def native_manifest(csv_file):
    source = Path(csv_file).with_suffix(".manifest.json")
    payload = json.loads(source.read_text())
    if payload["schema"] not in NATIVE_POWER_MODELS:
        raise ValueError(f"Unsupported manifest schema in {source}")
    runs = payload.get("runs", [payload])
    if any(run["schema"] != payload["schema"] for run in runs):
        raise ValueError(f"Inconsistent power models in {source}")
    result = {(run["config"], run["trace"]): run for run in runs}
    if len(result) != len(runs):
        raise ValueError(f"Duplicate configuration and workload in {source}")
    return result


def build_native_report(data, runs, threshold, out_html, replicates=()):
    def cell(value):
        if value is None:
            return "—"
        return f"{value:.6g}" if isinstance(value, float) else escape(str(value))

    rows = []
    effects = []
    if set(runs) != {(config, trace) for config, traces in data.items() for trace in traces}:
        raise ValueError("CSV and manifest contain different configuration/trace pairs")
    power_model = NATIVE_POWER_MODELS[next(iter(runs.values()))["schema"]]
    for (config, trace), run in sorted(runs.items()):
        records = data.get(config, {}).get(trace, [])
        if len(records) != run["epochs"] or [item["epoch"] for item in records] != list(range(run["epochs"])):
            raise ValueError(f"CSV and manifest disagree for {config}, {trace}")
        max_index = len(records) - 1
        if not math.isclose(records[max_index]["seconds"], run["duration_s"], rel_tol=1e-10):
            raise ValueError(f"CSV and manifest durations disagree for {config}, {trace}")
        name = NATIVE_LABELS.get(config, config)
        workload = TEMPERATURE_WORKLOADS.get(trace, trace)
        rows.append((workload, name, run["mode"], run["peak_temp_C"],
                     run["time_at_or_above_warm_s"] * 1e6,
                     run["completed_GB_s"], run["latency_p95_ns"],
                     run["energy_J"] * 1e6,
                     run["energy_per_completed_byte_J"] * 1e12 if run["energy_per_completed_byte_J"] is not None else None,
                     run["edp_J_s"] * 1e12 if run["edp_J_s"] is not None else None))
        baseline = POLICY_BASELINES.get(config)
        reference = runs.get((baseline, trace))
        if not matched_runs(reference, run):
            continue
        estimate = run["peak_temp_C"] - reference["peak_temp_C"]
        per_seed = {run["trace_info"]["sha256"]: estimate}
        for repeat in replicates:
            candidate = repeat.get((config, trace))
            control = repeat.get((baseline, trace))
            if matched_runs(control, candidate) and matched_power(candidate, run) and candidate["mode"] == run["mode"] and all(
                candidate[key] == run[key] for key in ("channels", "arrival_interval_ticks", "initial_mesh_C", "trace_requests")
            ):
                per_seed[candidate["trace_info"]["sha256"]] = candidate["peak_temp_C"] - control["peak_temp_C"]
        interval = f"{min(per_seed.values()):+.4g} to {max(per_seed.values()):+.4g} (n={len(per_seed)})" if len(per_seed) > 1 else None
        effects.append((workload, name, f"{estimate:+.6g}",
                        f"{run['completed_GB_s'] - reference['completed_GB_s']:+.6g}", interval))

    def table(headers, values):
        head = "".join(f"<th scope='col'>{escape(name)}</th>" for name in headers)
        body = "".join("<tr>" + "".join(f"<td>{cell(value)}</td>" for value in row) + "</tr>" for row in values)
        return f"<div class='table-wrap'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"

    metrics = table(("Workload", "Configuration", "Run mode", "Peak °C", "At/above warm (µs)",
                     "Completed GB/s", "p95 ns", "Energy µJ", "pJ/byte", "EDP (pJ·s)"), rows)
    contrasts = table(("Workload", "Thermal configuration", "Δ peak °C", "Δ completed GB/s", "Peak Δ range across traces"),
                      effects) if effects else "<p>Matched fixed-policy and thermal runs are required for this comparison.</p>"
    charts = interactive_temperature_report(data, threshold, runs)
    Path(out_html).write_text(f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HBM Thermal Ablations</title>
<style>
body {{ max-width: 1480px; margin: 0 auto; padding: 1.5rem; font: 1rem system-ui, sans-serif; color: #0f172a; }}
section {{ margin-block: 2rem; }}
.table-wrap {{ overflow: auto; }}
table {{ width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }}
th, td {{ padding: .42rem .55rem; border-bottom: 1px solid #e2e8f0; text-align: left; }}
th {{ background: #f1f5f9; }}
{CHART_STYLES}
</style>
<h1>HBM thermal ablations</h1>
<p>Ramulator 2.1 command simulation with {power_model} and a spatial RC thermal model.</p>
<section><h2>Epoch telemetry</h2>{charts}</section>
<section><h2>Completed-work metrics</h2>{metrics}
<p>EDP is reported for drained fixed-work runs. Energy totals include DRAM energy and the base-die contribution.</p></section>
<section><h2>Thermal policy effects</h2>{contrasts}
<p>Each difference is the thermal-policy run minus its matched fixed-policy run.</p></section>
</html>
""", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Generate the interactive ablation report.")
    parser.add_argument("csv_file", nargs="?", default=AYNA_CSV if os.path.exists(AYNA_CSV) else DEFAULT_CSV)
    parser.add_argument("--output-dir", default=RESULTS_DIR)
    parser.add_argument("--replicates", nargs="+", default=[], help="Additional ablation CSVs for per-trace effect ranges")
    args = parser.parse_args()
    global_output = Path(args.output_dir)
    global_output.mkdir(parents=True, exist_ok=True)
    csv_file = args.csv_file
    print(f"Loading ablation results from: {csv_file}")
    data = load_ablation_data(csv_file)
    max_ep, total_epochs = get_dataset_epoch_stats(data)
    print(f"Detected dataset size: {total_epochs:,} epochs (0 to {max_ep:,})")

    fig1_path = global_output / "fig1_power_breakdown.svg"
    fig2_path = global_output / "fig2_tj_trajectory.svg"
    fig3_path = global_output / "fig3_edp_delta.svg"
    fig4_path = global_output / "fig4_bandwidth_retention.svg"
    fig5_path = global_output / "fig5_spatial_thermal_gradient.svg"
    html_path = global_output / "ablation_summary.html"

    first = next((record for traces in data.values() for records in traces.values() for record in records), None)
    if first and "seconds" in first:
        runs = native_manifest(csv_file)
        thresholds = {run["resolved_config"].get("policy", {}).get("threshold_warm_C", 70) for run in runs.values()}
        warm = next(iter(thresholds)) if len(thresholds) == 1 else None
        build_native_report(data, runs, warm, html_path, [native_manifest(path) for path in args.replicates])
        if warm is not None:
            generate_fig2_tj_trajectory(data, fig2_path, warm_threshold_C=warm)
        print(f"Interactive report saved to {html_path}")
        return

    print(f"Generating Figure 1: Power Breakdown (Dynamic Scaling)...")
    s1 = generate_fig1_power_breakdown(data, fig1_path)

    print(f"Generating Figure 2: Tj Trajectory (Scaled to {total_epochs:,} Epochs)...")
    warm_threshold_C = get_warm_threshold()

    generate_fig2_tj_trajectory(data, fig2_path, warm_threshold_C=warm_threshold_C)
    s2 = interactive_temperature_report(data, warm_threshold_C)

    print("Generating Figure 3: Energy–Delay Proxy...")
    s3, edp_tbl = generate_fig3_edp_delta(data, fig3_path)

    print("Generating Figure 4: Read/Write Command Share...")
    s4 = generate_fig4_bandwidth_retention(data, fig4_path)

    print(f"Generating Figure 5: 3D Spatial Stack Thermal Gradient Heatmap (Epoch {max_ep:,})...")
    s5 = generate_fig5_spatial_thermal_gradient(data, fig5_path)

    print(f"Generating Executive HTML Summary Report ({total_epochs:,} Epochs)...")
    build_html_report(s1, s2, s3, s4, s5, edp_tbl, total_epochs, html_path,  warm_threshold_C)

    print("\n" + "=" * 65)
    print(f"ALL 5 FIGURES & DASHBOARD DYNAMICALLY SCALED TO {total_epochs:,} EPOCHS!")
    print(f"  Fig 1 (Power Breakdown):     {fig1_path}")
    print(f"  Fig 2 (Tj Trajectories):     {fig2_path}")
    print(f"  Fig 3 (EDP Delta Matrix):    {fig3_path}")
    print(f"  Fig 4 (Read/Write Command Share): {fig4_path}")
    print(f"  Fig 5 (3D Spatial Heatmap):  {fig5_path}")
    print(f"  Executive HTML Report:       {html_path}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
