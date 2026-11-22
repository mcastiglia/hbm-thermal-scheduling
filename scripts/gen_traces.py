#!/usr/bin/env python3
"""
Synthetic trace generator for HBM Thermal Scheduler project.
Generates three traces matching the Ramulator 2.1 ReadWriteTrace format:
  R/W channel,pc,sid,bg,bank,row,col

Target DRAM: HBM4_32Gb_8Hi (Native HBM4)
  channel:        1  (always 0 — single-stack controller)
  pseudochannel:  2  (0–1)
  sid:            2  (0–1)
  bankgroup:      2  (0–1)
  bank:           8  (0–7)
  row:        16384  (0–16383)
  column:       256  (0–255)

EEL 6938 — HBM Thermal Scheduler
Michael Castiglia & Gabriel Martin | Fall 2026 | UCF
"""

import os
import json
import sys
import random
import argparse
from pathlib import Path

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "traces")
N_REQUESTS = 500_000       # requests per trace

# HBM4_32Gb_8Hi topology defaults
CH   = 0        # single channel
PC   = 2        # pseudo-channels
SID  = 2        # stack IDs
BG   = 2        # bank groups (0–1 in HBM4)
BK   = 8        # banks per bank group (0–7 in HBM4)
ROWS = 16384    # rows (16k in HBM4)
COLS = 256      # columns

os.makedirs(OUT_DIR, exist_ok=True)


# ── 1. STREAM trace ────────────────────────────────────────────────────
def gen_stream(path, n=N_REQUESTS, seed=1):
    """
    Sequential stride across pseudo-channels and bank groups, 75% reads / 25% writes.
    Keeps rows open across consecutive accesses to model streaming bandwidth.
    """
    rng = random.Random(seed)
    with open(path, "w") as f:
        for i in range(n):
            rw  = "R" if rng.random() < 0.75 else "W"
            pc  = i % PC
            sid = (i // PC) % SID
            bg  = (i // (PC * SID)) % BG
            bk  = (i // (PC * SID * BG)) % BK
            # Keep the same row for COLS consecutive accesses
            row = (i // (PC * SID * BG * BK * COLS)) % ROWS
            col = i % COLS
            f.write(f"{rw} {CH},{pc},{sid},{bg},{bk},{row},{col}\n")
    print(f"[stream]      {n:>7,} requests → {path}")


# ── 2. GUPS trace ─────────────────────────────────────────────────────
def gups_addr(rng, hot=True, hot_quadrant=0):
    """Generate a GUPS-style pseudo-random HBM4 address."""
    if hot:
        # Hot 10%: concentrated in BankGroup 0, random banks, low rows (thermal hotspot)
        pc  = rng.randint(0, PC - 1)
        sid = rng.randint(0, SID - 1)
        bg  = hot_quadrant // 2
        bk  = (hot_quadrant % 2) * (BK // 2) + rng.randrange(BK // 2)
        row = rng.randint(0, ROWS // 4)   # low quarter of rows
        col = rng.randint(0, COLS - 1)
    else:
        pc  = rng.randint(0, PC - 1)
        sid = rng.randint(0, SID - 1)
        bg  = rng.randint(0, BG - 1)
        bk  = rng.randint(0, BK - 1)
        row = rng.randint(0, ROWS - 1)
        col = rng.randint(0, COLS - 1)
    return pc, sid, bg, bk, row, col


def gen_gups(path, n=N_REQUESTS, seed=2, hot_fraction=0.90, moving=False):
    """Generate random same-address read/write updates with a configurable hotspot."""
    rng = random.Random(seed)
    change_at = (n // 4) * 2
    with open(path, "w") as f:
        for index in range(0, n, 2):
            quadrant = 3 if moving and index >= change_at else 0
            addr = gups_addr(rng, rng.random() < hot_fraction, quadrant)
            addr_text = ",".join(str(part) for part in (CH, *addr))
            f.write(f"R {addr_text}\n")
            if index + 1 < n:
                f.write(f"W {addr_text}\n")
    print(f"[random]      {n:>7,} requests → {path}")


# ── 3. LLM KV-cache trace ─────────────────────────────────────────────
PREFILL_TOKENS = 2048
DECODE_STEPS   = 128
KV_ROW_MAX     = 1024

def gen_llm_kvcache(path, n=N_REQUESTS, seed=3):
    """Alternating prefill (write-heavy) / decode (read-heavy) LLM attention pattern."""
    rng = random.Random(seed)
    with open(path, "w") as f:
        written  = 0
        kv_ptr   = 0
        phase    = "prefill"
        phase_i  = 0

        while written < n:
            if phase == "prefill":
                rw  = "W" if rng.random() < 0.80 else "R"
                flat = kv_ptr
                col  = flat % COLS;             flat //= COLS
                row  = flat % KV_ROW_MAX;       flat //= KV_ROW_MAX
                bk   = flat % BK;               flat //= BK
                bg   = flat % BG;               flat //= BG
                pc   = flat % PC;               flat //= PC
                sid  = flat % SID
                f.write(f"{rw} {CH},{pc},{sid},{bg},{bk},{row},{col}\n")
                kv_ptr  = (kv_ptr + 1) % (PREFILL_TOKENS * COLS)
                phase_i += 1
                if phase_i >= PREFILL_TOKENS:
                    phase   = "decode"
                    phase_i = 0
            else:  # decode
                rw  = "R" if rng.random() < 0.95 else "W"
                step_col = phase_i % COLS
                step_row = (phase_i // COLS) % KV_ROW_MAX
                bg  = (phase_i // (COLS * KV_ROW_MAX * BK)) % BG
                bk  = (phase_i // (COLS * KV_ROW_MAX)) % BK
                row = step_row
                col = step_col
                pc  = phase_i % PC
                sid = (phase_i // PC) % SID
                f.write(f"{rw} {CH},{pc},{sid},{bg},{bk},{row},{col}\n")
                phase_i += 1
                if phase_i >= DECODE_STEPS * COLS:
                    phase   = "prefill"
                    phase_i = 0

            written += 1

    print(f"[llm_kvcache] {n:>7,} requests → {path}")


def validate(path, label):
    reads = writes = 0
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if parts[0] == "R":
                reads += 1
            elif parts[0] == "W":
                writes += 1
    total = reads + writes
    print(f"  {label}: {reads:,} R ({100*reads//total}%)  {writes:,} W ({100*writes//total}%)  total {total:,}")


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic memory traces for HBM4/HBM3.")
    parser.add_argument("--count", type=int, default=N_REQUESTS, help=f"Requests per trace (default: {N_REQUESTS})")
    parser.add_argument("--outdir", type=str, default=OUT_DIR, help=f"Output directory (default: {OUT_DIR})")
    parser.add_argument("--seed", type=int, default=1, help="Base seed for the trace set")
    parser.add_argument("--hot-fraction", type=float, default=0.9, help="Random updates sent to the hot quadrant")
    parser.add_argument("--controls", action="store_true", help="Also generate balanced and moving-hotspot traces")
    parser.add_argument("--channels", type=int, default=1, help="Deterministically stripe physical addresses across channels")
    args = parser.parse_args()
    if min(args.count, args.channels) < 1 or not 0 <= args.hot_fraction <= 1:
        parser.error("--count and --channels must be positive, and --hot-fraction must be between 0 and 1")

    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)
    workloads = [
        ("stream", gen_stream, args.seed, {}),
        ("gups", gen_gups, args.seed + 1, {"hot_fraction": args.hot_fraction}),
        ("llm_kvcache", gen_llm_kvcache, args.seed + 2, {}),
    ]
    if args.controls:
        workloads.extend([
            ("balanced", gen_gups, args.seed + 1, {"hot_fraction": 0}),
            ("moving_hotspot", gen_gups, args.seed + 1, {"hot_fraction": args.hot_fraction, "moving": True}),
        ])
    for name, generate, seed, settings in workloads:
        trace = out_dir / f"{name}.trace"
        generate(trace, n=args.count, seed=seed, **settings)
        if args.channels > 1:
            staged = trace.with_suffix(".striped")
            with trace.open() as source, staged.open("w") as target:
                for line in source:
                    prefix, address = line.split(",", 1)
                    fields = [int(field) for field in address.split(",")]
                    channel = sum(field * prime for field, prime in zip(fields, (17, 31, 13, 23, 11, 7))) % args.channels
                    target.write(f"{prefix.split()[0]} {channel},{address}")
            staged.replace(trace)
        metadata = {"workload": name, "seed": seed, "requests": args.count,
                    "channels": args.channels, **settings}
        if name == "llm_kvcache":
            metadata["phases"] = [
                {"name": "Prefill", "requests": PREFILL_TOKENS},
                {"name": "Decode", "requests": DECODE_STEPS * COLS},
            ]
        elif name == "moving_hotspot" and args.count >= 4:
            metadata["phases"] = [
                {"name": "Hot quadrant 0", "requests": (args.count // 4) * 2},
                {"name": "Hot quadrant 3", "requests": args.count - (args.count // 4) * 2},
            ]
        trace.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
        validate(trace, name)

    print("\nHBM4 trace generation complete.")


if __name__ == "__main__":
    main()
