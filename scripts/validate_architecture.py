"""Validate request drain, scheduler order, refresh, RC integration, and Ayna replay."""

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_simulation import (
    POWER_SCHEMAS, PROJECT_ROOT, ayna_stats, calibrate_activation, controllers, make_dram, native_config,
    ramulator, resolved_timing, write_json,
)
from src_extensions.native.driver import EpochDriver
from thermal_engine.rc_stack_solver import RCStackSolver3D, validate_3d_solver


def capture(directory, name, dram, power, trace, *, mesh=None, policy=None, repeat=False,
            ticks=40_000, closed_page=False):
    commands = directory / f"{name}.commands"
    cfg = native_config(dram, power, policy or {}, False, 1, commands, closed_page=closed_page)
    with EpochDriver(cfg, trace, repeat=repeat) as driver:
        if mesh is not None:
            driver.temperatures(mesh)
        half = driver.advance(ticks // 2)
        full = driver.advance(ticks - ticks // 2)
    file = Path(f"{commands}.ch0")
    with file.open(newline="") as source:
        issued = list(csv.DictReader(source))
    return half, full, file, issued


def replay(runner, directory, dram, power, electrical, expected, command_file, end_tick, channel=0):
    directory.mkdir(parents=True, exist_ok=True)
    # Stats serialize the resolved electrical values to six decimal places.
    # Replay the exact user/calibration overrides that the plugin received.
    settings = ramulator.power.ayna_config(dram, power, {**electrical, **power["overrides"]})
    paths = {}
    for name, value in settings.items():
        if value is not None:
            paths[name] = directory / f"{name}.json"
            write_json(paths[name], value)
    trace = directory / "ayna.csv"
    trace.write_text(ramulator.power.ayna_trace(command_file, dram, end_tick, channel_id=channel))
    arguments = [runner, paths["organization"], paths["timing"], paths["power"], trace]
    if "variation" in paths:
        arguments.append(paths["variation"])
    process = subprocess.run(arguments, check=True, text=True, capture_output=True)
    reported = {
        int(domain): float(energy) for domain, energy in re.findall(
            rf"Channel\s+{channel}\s+PCh\s+(\d+)\s*:\s*\d+\s+cmds,\s*energy\s*=\s*([\d.eE+-]+)\s*pJ",
            process.stdout,
        )
    }
    assert sorted(reported) == list(range(len(expected))), process.stdout
    np.testing.assert_allclose([reported[i] for i in range(len(expected))], expected, atol=0.001, rtol=1e-10)


def verify(directory, runner):
    passed, message = validate_3d_solver()
    assert passed, message
    power = np.zeros((8, 4))
    power[0, 0] = 2.0
    dt = 1e-4
    rc = RCStackSolver3D(dt=dt)
    old = rc.T.copy()
    rc.step(power, base_power=0.35)
    stored = (rc.C * (rc.T - old)).sum()
    conducted = dt * (rc.G @ (rc.T - rc.t_amb)).sum()
    assert np.isclose(stored + conducted, dt * 2.35, atol=1e-12)
    coarse = rc.T.copy()
    rc.reset()
    rc.step(power, base_power=0.35, dt=dt / 2)
    rc.step(power, base_power=0.35)
    finer = rc.T.copy()
    rc.reset()
    for _ in range(4):
        rc.step(power, base_power=0.35, dt=dt / 4)
    assert np.linalg.norm(finer - rc.T) < np.linalg.norm(coarse - rc.T)

    trace = directory / "validation.trace"
    requests = [
        (("R", 0, 0, 0, 0), ("W", 0, 0, 0, 0), ("R", 0, 0, 0, 0)),
        (("R", 0, 1, 4, 2), ("W", 1, 0, 5, 3), ("R", 1, 1, 4, 10)),
    ]
    trace.write_text("".join(
        f"{op} 0,{pc},{sid},{bank // 4},{bank},{row},0\n"
        for group in requests for op, pc, sid, bank, row in group
    ))

    for config in ("config0_baseline", "config1_pillar1_fg", "config5_folded_banks"):
        dram_settings = yaml.safe_load((PROJECT_ROOT / f"configs/{config}.yaml").read_text())["dram"]
        stock, dram, scale = make_dram(dram_settings)
        power_config, calibration = calibrate_activation(stock, dram, ramulator.power.ayna_power(), scale)
        half, full, commands, issued = capture(
            directory, config, dram, power_config, trace, repeat=True, closed_page=True,
        )
        for snapshot in (half, full):
            power_stats = ayna_stats(controllers(snapshot)[0])
            assert power_stats["cycles"] == snapshot["tick"]
            assert power_stats["unmodelled_commands"] == 0
            assert abs(sum(power_stats["domain_E_total"]) - power_stats["E_total"]) < 1e-4
        assert ayna_stats(controllers(full)[0])["E_total"] > ayna_stats(controllers(half)[0])["E_total"]
        assert {"ACT", "REFab"}.issubset({row["command"] for row in issued})
        if calibration:
            assert np.isclose(calibration["measured_ACT_pJ"], calibration["stock_ACT_pJ"] * scale)
        if runner:
            plugin = ayna_stats(controllers(full)[0])
            replay(runner, directory, dram, power_config, plugin,
                   plugin["domain_E_total"], commands, full["tick"])
        print(f"{config}: live Ayna windows and command coverage verified" + (" against HBM3_runner" if runner else ""))

    _, dram, _ = make_dram({})
    power_config = ramulator.power.ayna_power()
    _, done, _, _ = capture(directory, "drained", dram, power_config, trace)
    assert done["done"] and done["accepted"] == 6 and done["reads"] == 4 and done["writes"] == 2
    assert done["outstanding"] == 0
    _, _, _, baseline = capture(directory, "baseline", dram, power_config, trace)
    _, _, _, cool = capture(
        directory, "all-cool", dram, power_config, trace,
        mesh=np.full((8, 4), 65.), policy={"temperature_scheduler": True},
    )
    assert baseline == cool, "The all-cool scheduler must reproduce baseline ordering"
    contrast = directory / "two-regions.trace"
    contrast.write_text("".join(
        f"R 0,0,0,0,{bank},{row},0\n" for row, bank in enumerate((0, 0, 1, 4))
    ))
    mesh = np.full((8, 4), 65.)
    mesh[0, 0] = 85.
    _, _, _, stock_order = capture(directory, "hot-stock", dram, power_config, contrast, ticks=1000)
    _, chosen, _, thermal_order = capture(
        directory, "hot-thermal", dram, power_config, contrast, ticks=1000,
        mesh=mesh, policy={"temperature_scheduler": True},
    )
    assert chosen["done"] and chosen["reads"] == 4
    assert stock_order[1]["command"] == thermal_order[1]["command"] == "ACT"
    assert stock_order[1]["Bank"] == "1" and thermal_order[1]["Bank"] == "4"
    nominal = resolved_timing(dram)["nREFI"]
    for multiplier, temperature in [(1, 65.), (2, 73.), (4, 85.)]:
        _, snapshot, _, commands = capture(
            directory, f"refresh-{multiplier}", dram, power_config, trace,
            mesh=np.full((8, 4), temperature), policy={"temperature_refresh": True}, repeat=True,
        )
        refresh = controllers(snapshot)[0]["refresh_manager"]
        assert list(map(int, refresh["refresh_intervals_ticks"])) == [nominal // multiplier] * 2
        issued = [row for row in commands if row["command"] == "REFab"]
        enqueued, due = int(refresh["refresh_enqueued"]), int(refresh["refresh_due"])
        assert enqueued <= due <= enqueued + 2 and enqueued - 2 <= len(issued) <= enqueued
        assert len(issued) >= 2 * max(snapshot["tick"] // (nominal // multiplier) - 1, 1)
        assert {row["PseudoChannel"] for row in issued} == {"0", "1"}
        assert ayna_stats(controllers(snapshot)[0])["E_ref_AB"] > 0
    _, hot, _, _ = capture(
        directory, "all-hot", dram, power_config, trace,
        mesh=np.full((8, 4), 85.), policy={"temperature_scheduler": True},
    )
    assert hot["done"] and hot["accepted"] == hot["reads"] + hot["writes"] == 6
    print("Verified RC energy balance and convergence, fixed-work drain, cold ordering, "
          "cool-bank preference, hot forward progress, and 1×/2×/4× issued refresh.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, help="Path to standalone HBM3_runner")
    parser.add_argument("--manifest", type=Path, help="Replay a single simulation manifest")
    parser.add_argument("--command-trace", type=Path, help="Recorder prefix used for that simulation")
    parser.add_argument("--export-dir", type=Path, help="Keep standalone Ayna inputs when replaying a manifest")
    args = parser.parse_args()
    if args.manifest and not (args.runner and args.command_trace):
        parser.error("--manifest requires --runner and --command-trace")
    with TemporaryDirectory(prefix="hbm-validate-") as tmp:
        runner = args.runner.resolve() if args.runner else None
        if args.manifest:
            run = json.loads(args.manifest.read_text())
            if run["schema"] != POWER_SCHEMAS["ayna"] or "ayna_power_config" not in run:
                parser.error("--manifest requires a single Ayna run for standalone replay")
            _, dram, _ = make_dram(run["resolved_config"]["dram"])
            directory = args.export_dir or Path(tmp)
            for channel in range(run["channels"]):
                expected = np.sum([row["channel_stats"][channel]["domain_energy_pJ"]
                                   for row in run["epoch_stats"]], axis=0)
                replay(runner, directory / f"channel-{channel}", dram, run["ayna_power_config"],
                       run["ayna_electrical"], expected, Path(f"{args.command_trace}.ch{channel}"),
                       run["measurement_ticks"], channel)
            print(f"Standalone replay matches Ayna for {run['channels']} channel(s)")
        else:
            verify(Path(tmp), runner)


if __name__ == "__main__":
    main()
