"""Run a live Ramulator epoch loop and export power and thermal telemetry."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from functools import lru_cache
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAMULATOR_ROOT = PROJECT_ROOT / "submodules/ramulator2"
sys.path[:0] = [str(PROJECT_ROOT), str(RAMULATOR_ROOT / "python")]

import ramulator
import ramulator.power
from src_extensions.dram.hbm3_fg_spec import HBM3FineGrained
from src_extensions.dram.hbm4_fg_spec import HBM4FineGrained
from src_extensions.dram.hbm4_fb_spec import HBM4FoldedBanks
from src_extensions.native.driver import EpochDriver
from thermal_engine.rc_stack_solver import RCStackSolver3D

ENERGY_COMPONENTS = {
    "activation": ("E_act",),
    "precharge": ("E_pre",),
    "read": ("E_RD", "E_RDA"),
    "write": ("E_WR", "E_WRA"),
    "refresh": ("E_ref_AB",),
    "active_background": ("E_bg_act",),
    "idle_background": ("E_bg_pre",),
}
ENERGY_NAMES = (*ENERGY_COMPONENTS, "base_die")
POWER_SCHEMAS = {"ayna": "hbm-thermal-ayna-v1", "legacy": "hbm-thermal-legacy-v1"}
LEGACY_EPOCHS = 10
# Historical ablation coefficients (ACT, RD, WR, REF in pJ; standby W per channel).
LEGACY_COEFFICIENTS = {
    "HBM3": (1713.3, 1088.0, 707.5, 3262.3, 0.15664),
    "HBM4": (1450.0, 920.0, 610.0, 2800.0, 0.175),
}
CSV_COLUMNS = (
    "config", "trace", "epoch", "layer", "power_W", "temp_C",
    "num_act", "num_rd", "num_wr", "num_ref", "remapped_accesses",
    "epoch_end_tick", "epoch_end_s", "epoch_duration_s", "base_power_W",
    "completed_bytes", "accepted_requests", "completed_reads", "completed_writes",
    "power_components_W", "region_temps_C", "region_power_W", "warm_threshold_C",
)


def project_path(path):
    return PROJECT_ROOT / Path(path)


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@lru_cache(maxsize=None)
def revision(path):
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


@lru_cache(maxsize=1)
def implementation_digest():
    paths = [PROJECT_ROOT / "CMakeLists.txt"]
    for directory in ("scripts", "src_extensions", "thermal_engine"):
        paths.extend(path for path in (PROJECT_ROOT / directory).rglob("*")
                     if path.suffix in {".cpp", ".py"})
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(PROJECT_ROOT)).encode() + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def controllers(snapshot):
    ctrls = snapshot["stats"]["controller"]
    return ctrls if isinstance(ctrls, list) else [ctrls]


def ayna_stats(controller):
    return next(plugin for plugin in controller["controller_plugin"] if plugin["impl"] == "Ayna")


def make_dram(cfg):
    standard = cfg.get("standard", "HBM4").upper()
    fg, fb = cfg.get("fine_grained_act", False), cfg.get("folded_banks", False)
    if standard not in ("HBM3", "HBM4") or (fg and fb) or (fb and standard != "HBM4"):
        raise ValueError("Choose stock or fine-grained HBM3/HBM4, or Folded Banks HBM4")
    stock_class = getattr(ramulator.dram, standard)
    default_org = "HBM4_32Gb_8Hi" if standard == "HBM4" else "HBM3_8Gb_8hi"
    stock_timing = "HBM4_8000Mbps" if standard == "HBM4" else "HBM3_6400Mbps"
    timing = cfg.get("timing_preset", "HBM4_8000Mbps_folded_banks" if fb else stock_timing)
    org = cfg.get("org_preset", default_org)
    if fb:
        variant_class = HBM4FoldedBanks
        default_scale = HBM4FoldedBanks.E_ACT_SCALE
    elif fg:
        variant_class = HBM4FineGrained if standard == "HBM4" else HBM3FineGrained
        default_scale = variant_class.E_ACT_SCALE
    else:
        variant_class = stock_class
        default_scale = 1.0

    default_stock_timing = timing if timing in stock_class.timing_presets and not fb else stock_timing
    stock = stock_class(org_preset=org, timing_preset=cfg.get("reference_timing_preset", default_stock_timing))
    variant = stock if cfg.get("stock_timing", False) else variant_class(org_preset=org, timing_preset=timing)
    scale = float(cfg.get("activation_energy_scale", default_scale))
    if not 0 < scale <= 2:
        raise ValueError("activation_energy_scale must lie in (0, 2]")
    return stock, variant, scale


def native_config(dram, power, policy, folded, channels, record_path=None, *, closed_page=False):
    plugins = [ramulator.controller_plugin.Ayna(power=power)] if power is not None else []
    if record_path is not None:
        plugins.append(ramulator.controller_plugin.CmdTraceRecorder(path=str(record_path)))
    controller = ramulator.controller.HBM34(
        dram=dram, addr_mapper=ramulator.addr_mapper.PassThroughAddrMapper(),
        scheduler=ramulator.scheduler.FRFCFS(), refresh_manager=ramulator.refresh_manager.AllBank(),
        row_policy=(ramulator.row_policy.ClosedCAP(cap=1) if closed_page else ramulator.row_policy.Open()),
        controller_plugins=plugins,
    )
    memory = ramulator.memory_system.GenericDRAM(
        clock_ratio=1, controllers=[controller] * channels,
        channel_mapper=ramulator.channel_mapper.PassThroughChannelMapper(),
    ).to_config()
    for ctrl in memory["controllers"]:
        ctrl["controller_plugins"].append({"impl": "EpochTelemetry", "track_bank_activity": power is not None})
        if policy.get("temperature_scheduler", False):
            ctrl["scheduler"] = {"impl": "ThermalFRFCFS"}
        if policy.get("temperature_refresh", False):
            ctrl["refresh_manager"] = {"impl": "ThermalAllBank"}
    return {
        "frontend": {"impl": "External", "clock_ratio": 1}, "memory_system": memory,
        "folded": folded, "tpamap": policy.get("tpamap_remap", False),
        "throttle": policy.get("thermal_throttle", False),
        "warm": policy.get("threshold_warm_C", 70.0),
        "hot": policy.get("threshold_hot_C", 80.0),
        "hysteresis": policy.get("hysteresis_C", 0.5), "max_wait": policy.get("max_wait_ticks", 512),
    }


def resolved_timing(dram):
    return dict(zip(dram.timing_params, dram.to_config()["timing"]))


def calibrate_activation(stock, variant, power, scale):
    """Set Ayna IDD0 using its response to a single native ACT on each timing preset."""
    if scale == 1.0 and resolved_timing(stock) == resolved_timing(variant):
        return power, None
    if "iDD0" in power["overrides"]:
        raise ValueError("Set activation_energy_scale or an iDD0 override, rather than both")

    with TemporaryDirectory(prefix="hbm-act-") as tmp:
        trace = Path(tmp) / "one.trace"
        trace.write_text("R 0,0,0,0,0,0,0\n", encoding="ascii")

        def sample(dram, settings):
            config = native_config(dram, settings, {}, False, 1)
            with EpochDriver(config, trace) as sim:
                snapshot = sim.advance(50_000)
            if snapshot["channels"][0]["counts"].get("ACT") != 1 or not snapshot["done"]:
                raise RuntimeError("Ayna calibration requires one completed read and one ACT")
            return ayna_stats(controllers(snapshot)[0])

        reference = sample(stock, power)
        raw = sample(variant, power)
        t = resolved_timing(variant)
        target = scale * reference["E_act"]
        # IDD0 enters Ayna's ACT equation linearly. Its other components keep
        # their own currents and the variant keeps its actual device timings.
        slope_pJ_per_mA = raw["vDD"] * (t["nRAS"] + t["nRP"]) * t["tCK_ps"] / 1000
        current = raw["iDD0"] + (target - raw["E_act"]) / slope_pJ_per_mA
        if current <= 0:
            raise ValueError("Requested activation energy yields a non-positive IDD0")
        calibrated = {**power, "overrides": {**power["overrides"], "iDD0": current}}
        check = sample(variant, calibrated)
        if not np.isclose(check["E_act"], target, rtol=1e-6, atol=1e-5):
            raise RuntimeError("Ayna ACT calibration did not reach the requested energy")
        unaffected = ("E_pre", "E_RD", "E_WR", "E_bg_act", "E_bg_pre", "E_ref_AB")
        if any(not np.isclose(check[key], raw[key], rtol=1e-6, atol=1e-5) for key in unaffected):
            raise RuntimeError("Ayna IDD0 calibration changed energy outside the ACT component")
        return calibrated, {
            "stock_ACT_pJ": reference["E_act"], "target_ACT_pJ": target,
            "measured_ACT_pJ": check["E_act"], "iDD0_mA": current,
        }


def legacy_power_config(standard, scale):
    act, read, write, refresh, background = LEGACY_COEFFICIENTS[standard]
    return {
        "command_energy_pJ": {"activation": act * scale, "read": read, "write": write, "refresh": refresh},
        "background_W_per_channel": background,
    }


def allocate_power(snapshot, previous, elapsed, base_power, legacy=None):
    """Attribute energy to the thermal mesh using each channel's physical footprints."""
    component_pJ = dict.fromkeys(ENERGY_COMPONENTS, 0.0)
    mesh_pJ = np.zeros(32)
    commands = np.zeros((7, 32))
    if legacy is None:
        channel_power = zip(ramulator.power.summarize(snapshot["stats"]),
                            ramulator.power.summarize(previous["stats"]), strict=True)
    else:
        channel_power = [(None, None)] * len(snapshot["channels"])
        command_energy = legacy["command_energy_pJ"]
        legacy_rates = np.array([command_energy.get(key, 0.0) for key in ENERGY_COMPONENTS])
        background_pJ = legacy["background_W_per_channel"] * elapsed * 1e12

    channel_epochs = []
    for (current, prior), channel, ctrl, prev_ctrl in zip(
        channel_power, snapshot["channels"], controllers(snapshot), controllers(previous), strict=True
    ):
        weights = np.array(channel["weights"])
        commands += weights.sum(axis=0)
        if legacy is None:
            raw, prior_raw = ayna_stats(ctrl), ayna_stats(prev_ctrl)
            unmodelled = raw["unmodelled_commands"]
            if unmodelled != prior_raw["unmodelled_commands"]:
                raise RuntimeError(f"{current.channel} issued commands without Ayna coverage: {channel['counts']}")
            domains = np.array(current.domain_energy_pJ) - np.array(prior.domain_energy_pJ)
            components = np.array([
                sum(current.breakdown_pJ[key] - prior.breakdown_pJ[key] for key in keys)
                for keys in ENERGY_COMPONENTS.values()
            ])
            total = current.energy_pJ - prior.energy_pJ
            if not (np.isclose(domains.sum(), total, rtol=1e-9, atol=1e-5) and
                    np.isclose(components.sum(), total, rtol=1e-9, atol=1e-5)):
                raise RuntimeError(f"Ayna component and domain energies do not reconcile for {current.channel}")
            # Preserve domain energy when the issue and energy land in adjacent epochs.
            totals_by_component = weights.sum(axis=(0, 2))
            coefficients = np.divide(
                np.maximum(components, 0), totals_by_component,
                out=np.zeros_like(components), where=totals_by_component != 0,
            )
            for domain_weight, energy in zip(weights, domains, strict=True):
                footprint = coefficients @ domain_weight
                if not footprint.sum():
                    footprint = domain_weight[-1]
                mesh_pJ += energy * footprint / footprint.sum()
        else:
            unmodelled = None
            cell_energy = weights * legacy_rates[None, :, None]
            standby = weights[:, -1]
            cell_energy[:, -1] = standby * (background_pJ / standby.sum())
            mesh_pJ += cell_energy.sum(axis=(0, 1))
            components = cell_energy.sum(axis=(0, 2))
            domains = cell_energy.sum(axis=(1, 2))
            total = float(domains.sum())
        for key, value in zip(component_pJ, components, strict=True):
            component_pJ[key] += float(value)

        refresh, old_refresh = ctrl["refresh_manager"], prev_ctrl["refresh_manager"]
        channel_epochs.append({
            "channel": ctrl.get("id", "Channel 0"), "energy_pJ": total, "domain_energy_pJ": domains.tolist(),
            "commands": channel["counts"], "unmodelled_commands": unmodelled,
            "refresh_due": (int(refresh["refresh_due"]) - int(old_refresh["refresh_due"])
                            if "refresh_due" in refresh else None),
            "refresh_enqueued": (int(refresh["refresh_enqueued"]) - int(old_refresh["refresh_enqueued"])
                                 if "refresh_enqueued" in refresh else None),
            "refresh_issued": channel["counts"].get("REFab", 0),
            "refresh_intervals_ticks": [int(ticks) for ticks in refresh["refresh_intervals_ticks"]]
            if "refresh_intervals_ticks" in refresh else None,
        })

    if not np.isclose(mesh_pJ.sum(), sum(component_pJ.values()), rtol=1e-9, atol=1e-5):
        raise RuntimeError("Thermal allocation does not conserve DRAM energy")
    component_W = {key: value * 1e-12 / elapsed for key, value in component_pJ.items()}
    component_W["base_die"] = base_power
    return mesh_pJ.reshape(8, 4) * 1e-12 / elapsed, commands.reshape(7, 8, 4), component_W, channel_epochs


def percentile_ticks(histogram, percentile):
    total = sum(histogram.values())
    if not total:
        return None
    rank = max(1, int(np.ceil(total * percentile / 100)))
    for ticks, count in sorted(histogram.items()):
        rank -= count
        if rank <= 0:
            return ticks


def workload_phase(trace_info, last_request, trace_requests):
    if last_request < 0:
        return None
    index = last_request % trace_requests
    for phase in trace_info.get("generator", {}).get("phases", ()):
        if index < phase["requests"]:
            return phase["name"]
        index -= phase["requests"]
    return None


def run_simulation(
    config_path, trace_override=None, epochs_override=None, epoch_cycles_override=None,
    output_csv_override=None, *, config_overrides=None, command_trace=None,
):
    config_path = project_path(config_path)
    cfg = yaml.safe_load(config_path.read_text())
    for section, overrides in (config_overrides or {}).items():
        cfg.setdefault(section, {}).update(overrides)
    sim_cfg = cfg["simulation"]
    trace = project_path(trace_override or sim_cfg["trace"])
    power_cfg = cfg.get("power", {})
    model = power_cfg.get("model", "ayna")
    if model not in POWER_SCHEMAS:
        raise ValueError(f"Unknown power model: {model}")
    output = project_path(output_csv_override or sim_cfg["output_csv"])
    if model == "legacy" and output_csv_override is None:
        output = output.with_stem(f"{output.stem}_legacy")
    output.parent.mkdir(parents=True, exist_ok=True)
    if command_trace is not None:
        command_trace = project_path(command_trace)
        command_trace.parent.mkdir(parents=True, exist_ok=True)
    default_epochs = LEGACY_EPOCHS if model == "legacy" else sim_cfg.get("num_epochs", 50)
    epoch_count = epochs_override if epochs_override is not None else default_epochs
    epoch_ticks = epoch_cycles_override if epoch_cycles_override is not None else sim_cfg.get("epoch_cycles", 50_000)
    mode = sim_cfg.get("mode", "sustained")
    channels = sim_cfg.get("channels", 1)
    stack_channels = int(sim_cfg.get("stack_channels", channels))
    interval = sim_cfg.get("arrival_interval_ticks", 1)
    limit = sim_cfg.get("request_limit", 0)
    thermal_scale = float(sim_cfg.get("thermal_scale", 1.0))
    if mode not in ("fixed-work", "sustained") or min(epoch_count, epoch_ticks, channels, stack_channels, interval) < 1 or limit < 0 or thermal_scale < 1.0 or not np.isfinite(thermal_scale):
        raise ValueError("Use positive epoch/count/channel/arrival settings, thermal_scale >= 1, and a nonnegative request limit")
    power_scale = stack_channels / channels
    dram_cfg = cfg["dram"]
    stock, dram, energy_scale = make_dram(dram_cfg)
    folded = dram_cfg.get("folded_banks", False)
    folded_placement = folded and not dram_cfg.get("stock_placement", False)
    base_power = float(power_cfg.get("base_die_W", HBM4FoldedBanks.P_BASE_DIE_W if folded else 0.0))
    if not np.isfinite(base_power) or base_power < 0:
        raise ValueError("base_die_W must be finite and nonnegative")
    power = legacy = calibration = None
    if model == "ayna":
        pattern = ramulator.power.DataPattern(**power_cfg["data_pattern"]) if "data_pattern" in power_cfg else None
        power = ramulator.power.ayna_power(data_pattern=pattern, **power_cfg.get("overrides", {}))
        power, calibration = calibrate_activation(stock, dram, power, energy_scale)
    else:
        # A CLI model switch can reuse configurations containing Ayna settings.
        power_cfg.pop("data_pattern", None)
        power_cfg.pop("overrides", None)
        legacy = legacy_power_config(dram_cfg.get("standard", "HBM4").upper(), energy_scale)
    policy = cfg.get("policy", {})
    config = native_config(dram, power, policy, folded_placement, channels, command_trace)
    record_latency = sim_cfg.get("record_latency", True)
    config["record_latency"] = record_latency
    timing = resolved_timing(dram)
    seconds_per_tick = timing["tCK_ps"] * 1e-12
    epoch_seconds = epoch_ticks * seconds_per_tick
    thermal = cfg.get("thermal", {})
    if (thermal.get("num_dram_layers", 8), thermal.get("num_bgs", 4)) != (8, 4):
        raise ValueError("The native physical mapping uses eight layers and four quadrants")
    solver = RCStackSolver3D(
        r_th_layer_1d=thermal.get("r_th_layer", 0.5), c_th_layer_1d=thermal.get("c_th_layer", 0.2),
        r_th_sink_1d=thermal.get("r_th_sink", 0.5), r_th_lat=thermal.get("r_th_lat", 2.0),
        t_amb=thermal.get("t_amb", 65.0), dt=epoch_seconds * thermal_scale,
    )
    initial = np.broadcast_to(np.asarray(thermal.get("initial_temp_C", solver.t_amb), dtype=float), (8, 4)).copy()
    if "initial_hotspot_C" in thermal:
        initial[0, 0] = thermal["initial_hotspot_C"]
    solver.T[4:] = initial.ravel()

    run_name = cfg["name"]
    latency_hist = Counter()
    epoch_stats = []
    peak = float(initial.max())
    above_threshold = 0.0
    thermal_time_s = 0.0
    ramulator_energy_J = 0.0
    powers_J = dict.fromkeys(ENERGY_NAMES, 0.0)
    with trace.open("rb") as source:
        trace_info = {"path": str(trace), "sha256": hashlib.file_digest(source, "sha256").hexdigest()}
    trace_metadata = trace.with_suffix(".meta.json")
    if trace_metadata.exists():
        trace_info["generator"] = json.loads(trace_metadata.read_text())
    print(f"{run_name} / {trace.name}: {model}, {mode}, {epoch_count} epochs of "
          f"{epoch_ticks} ticks ({epoch_seconds:g} s each), {channels} channel(s)")

    with TemporaryDirectory(prefix=".hbm-", dir=output.parent) as temp:
        tmp_csv = Path(temp) / output.name
        with EpochDriver(config, trace, repeat=mode == "sustained", interval=interval, limit=limit) as sim, \
                tmp_csv.open("w", newline="") as result:
            sim.temperatures(initial)
            previous = sim.advance(0)
            writer = csv.DictWriter(result, CSV_COLUMNS)
            writer.writeheader()
            for epoch in range(epoch_count):
                current = sim.advance(epoch_ticks)
                elapsed_ticks = current["tick"] - previous["tick"]
                elapsed = elapsed_ticks * seconds_per_tick
                thermal_elapsed = elapsed * thermal_scale
                thermal_time_s += thermal_elapsed
                mesh_W, command_weights, component_W, channel_epochs = allocate_power(
                    current, previous, elapsed, base_power, legacy,
                )
                if power_scale != 1.0:
                    mesh_W = mesh_W * power_scale
                    component_W = {k: (v if k == "base_die" else v * power_scale) for k, v in component_W.items()}
                temps = solver.step(mesh_W, base_power=base_power, dt=thermal_elapsed).copy()
                next_temp = float(temps.max())
                peak = max(peak, next_temp)
                if next_temp >= config["warm"]:
                    above_threshold += thermal_elapsed
                sim.temperatures(temps)
                for component, power_W in component_W.items():
                    powers_J[component] += power_W * thermal_elapsed
                    ramulator_energy_J += power_W * elapsed
                reads, writes = (current[key] - previous[key] for key in ("reads", "writes"))
                common = {
                    "config": run_name, "trace": trace.name, "epoch": epoch,
                    "remapped_accesses": current.get("remapped_accesses", 0),
                    "epoch_end_tick": current["tick"], "epoch_end_s": thermal_time_s,
                    "epoch_duration_s": thermal_elapsed, "base_power_W": base_power,
                    "completed_bytes": (reads + writes) * current["tx_bytes"],
                    "accepted_requests": current["accepted"] - previous["accepted"],
                    "completed_reads": reads, "completed_writes": writes,
                    "power_components_W": json.dumps(component_W, separators=(",", ":")),
                    "warm_threshold_C": config["warm"],
                }
                epoch_stats.append({
                    "epoch": epoch, "end_tick": current["tick"], "channel_stats": channel_epochs,
                    "workload_phase": workload_phase(trace_info, current["accepted"] - 1, current["trace_requests"]),
                })
                for layer in range(8):
                    writer.writerow({
                        **common, "layer": layer, "power_W": mesh_W[layer].sum(), "temp_C": temps[layer].max(),
                        "num_act": command_weights[0, layer].sum(), "num_rd": command_weights[2, layer].sum(),
                        "num_wr": command_weights[3, layer].sum(), "num_ref": command_weights[4, layer].sum(),
                        "region_temps_C": json.dumps(temps[layer].tolist(), separators=(",", ":")),
                        "region_power_W": json.dumps(mesh_W[layer].tolist(), separators=(",", ":")),
                    })
                previous = current
                if current["done"]:
                    break
            if mode == "fixed-work" and not current["done"]:
                raise RuntimeError(f"Fixed-work replay did not finish and drain within {epoch_count} epochs")
            lat_summary = sim.latency_summary() if record_latency else None
        completed = current["reads"] + current["writes"]
        if record_latency and lat_summary["count"] != completed:
            raise RuntimeError("Completion histogram does not match completion counters")
        completed_bytes = completed * current["tx_bytes"]
        ramulator_duration = current["tick"] * seconds_per_tick
        duration = thermal_time_s
        energy_J = sum(powers_J.values())
        manifest = {
            "schema": POWER_SCHEMAS[model], "power_model": model,
            "config": run_name, "trace": trace.name, "trace_info": trace_info,
            "revisions": {"project": revision(PROJECT_ROOT), "ramulator": revision(RAMULATOR_ROOT),
                          "hbm_power": revision(PROJECT_ROOT / "submodules/HBM-Power")},
            "implementation_sha256": implementation_digest(),
            "resolved_config": cfg, "timing_ticks": timing, "seconds_per_tick": seconds_per_tick,
            "mode": mode, "channels": channels, "arrival_interval_ticks": interval,
            "thermal_scale": thermal_scale,
            "latency_recorded": record_latency,
            "initial_mesh_C": initial.tolist(), "warmup_ticks": 0,
            "epochs": len(epoch_stats), "epoch_ticks": epoch_ticks, "measurement_ticks": current["tick"],
            "duration_s": duration, "ramulator_duration_s": ramulator_duration,
            "energy_J": energy_J, "energy_components_J": powers_J,
            "peak_temp_C": peak, "time_at_or_above_warm_s": above_threshold,
            "trace_requests": current["trace_requests"], "accepted_requests": current["accepted"],
            "completed_reads": current["reads"], "completed_writes": current["writes"],
            "outstanding_requests": current["outstanding"], "completed_bytes": completed_bytes,
            "completed_GB_s": completed_bytes / ramulator_duration / 1e9,
            "energy_per_completed_byte_J": ramulator_energy_J / completed_bytes if completed_bytes else None,
            "latency_median_ns": None, "latency_p95_ns": None,
            "edp_J_s": ramulator_energy_J * ramulator_duration if mode == "fixed-work" else None,
            "epoch_stats": epoch_stats,
        }
        if legacy is None:
            manifest.update(
                activation_calibration=calibration, ayna_power_config=power,
                ayna_electrical={key: value for key, value in ayna_stats(controllers(current)[0]).items()
                                 if key.startswith("iDD") or key in ("vDD", "vDDQ")},
            )
        else:
            manifest["legacy_power_config"] = legacy
        if lat_summary is not None:
            for label, key in (("latency_median_ns", "p50_ticks"), ("latency_p95_ns", "p95_ticks")):
                ticks = lat_summary[key]
                manifest[label] = ticks * seconds_per_tick * 1e9 if ticks is not None else None
        sidecar = output.with_suffix(".manifest.json")
        staged_sidecar = Path(temp) / sidecar.name
        write_json(staged_sidecar, manifest)
        os.replace(tmp_csv, output)
        os.replace(staged_sidecar, sidecar)
    print(f"{output}: {completed:,} requests completed, {manifest['completed_GB_s']:.3f} GB/s, peak {peak:.4f} °C")
    return manifest


def add_workload_arguments(parser):
    parser.add_argument("--mode", choices=("sustained", "fixed-work"))
    parser.add_argument("--power-model", choices=tuple(POWER_SCHEMAS),
                        help="Use live Ayna power or the historical command-count model (legacy)")
    parser.add_argument("--no-latency", dest="record_latency", action="store_false", default=None,
                        help="Skip per-request latency statistics to reduce memory and runtime")
    parser.add_argument("--channels", type=int, help="Number of instantiated HBM channels")
    parser.add_argument("--stack-channels", type=int,
                        help="Scale single/few-channel power to represent an N-channel HBM stack (e.g., 8)")
    parser.add_argument("--request-limit", type=int, help="Use at most this many requests per trace")
    parser.add_argument("--arrival-interval", type=int, help="Offered ticks between requests")
    parser.add_argument("--thermal-scale", type=float,
                        help="Thermal-to-DRAM time-scale multiplier (>= 1) for multirate steady-state studies")
    parser.add_argument("--hotspot-temp", type=float, help="Initial temperature in layer 0, quadrant 0")
    parser.add_argument("--adaptive-refresh", action="store_true", default=None)
    parser.add_argument("--temperature-scheduler", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--activation-scale", type=float)
    parser.add_argument("--stock-timing", action="store_true", default=None)
    parser.add_argument("--stock-placement", action="store_true", default=None)
    parser.add_argument("--base-die-power", type=float)


def workload_overrides(args):
    candidates = {
        "simulation": {"mode": args.mode, "channels": args.channels, "stack_channels": args.stack_channels,
                       "request_limit": args.request_limit,
                       "arrival_interval_ticks": args.arrival_interval,
                       "thermal_scale": args.thermal_scale,
                       "record_latency": args.record_latency},
        "thermal": {"initial_hotspot_C": args.hotspot_temp},
        "policy": {"temperature_refresh": args.adaptive_refresh,
                   "temperature_scheduler": args.temperature_scheduler},
        "dram": {"activation_energy_scale": args.activation_scale, "stock_timing": args.stock_timing,
                 "stock_placement": args.stock_placement},
        "power": {"base_die_W": args.base_die_power, "model": args.power_model},
    }
    return {section: {key: value for key, value in settings.items() if value is not None}
            for section, settings in candidates.items() if any(value is not None for value in settings.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--trace")
    parser.add_argument("--epochs", type=int, help=f"Maximum epochs (legacy default: {LEGACY_EPOCHS})")
    parser.add_argument("--epoch-cycles", type=int, help="Controller ticks per epoch")
    parser.add_argument("--output-csv")
    parser.add_argument("--command-trace", help="Prefix for recording issued commands to CSV")
    add_workload_arguments(parser)
    args = parser.parse_args()
    run_simulation(
        args.config, args.trace, args.epochs, args.epoch_cycles, args.output_csv,
        config_overrides=workload_overrides(args), command_trace=args.command_trace,
    )


if __name__ == "__main__":
    main()
