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
import sys
import random
import argparse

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
def gups_addr(rng, hot=True):
    """Generate a GUPS-style pseudo-random HBM4 address."""
    if hot:
        # Hot 10%: concentrated in BankGroup 0, random banks, low rows (thermal hotspot)
        pc  = rng.randint(0, PC - 1)
        sid = rng.randint(0, SID - 1)
        bg  = 0                           # concentrated in BG 0
        bk  = rng.randint(0, BK // 2 - 1) # banks 0..3 (hot quadrant)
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


def gen_gups(path, n=N_REQUESTS, seed=2):
    """Random access, 90/10 hotspot, alternating R->W update pattern."""
    rng = random.Random(seed)
    with open(path, "w") as f:
        for i in range(n):
            hot  = rng.random() < 0.90
            pc, sid, bg, bk, row, col = gups_addr(rng, hot)
            rw = "R" if i % 2 == 0 else "W"
            f.write(f"{rw} {CH},{pc},{sid},{bg},{bk},{row},{col}\n")
    print(f"[gups]        {n:>7,} requests → {path}")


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
    args = parser.parse_args()

    out_dir = args.outdir
    os.makedirs(out_dir, exist_ok=True)

    print(f"Generating HBM4 synthetic traces in {out_dir}/ (HBM4_32Gb_8Hi: 2 BG x 8 BK x 16k rows)\n")

    stream_path   = os.path.join(out_dir, "stream.trace")
    gups_path     = os.path.join(out_dir, "gups.trace")
    kvcache_path  = os.path.join(out_dir, "llm_kvcache.trace")

    gen_stream(stream_path, n=args.count)
    gen_gups(gups_path, n=args.count)
    gen_llm_kvcache(kvcache_path, n=args.count)

    print("\nR/W split validation:")
    validate(stream_path,  "stream.trace     ")
    validate(gups_path,    "gups.trace       ")
    validate(kvcache_path, "llm_kvcache.trace")
    print("\nHBM4 trace generation complete.")


if __name__ == "__main__":
    main()
