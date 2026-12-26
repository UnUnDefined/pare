#!/usr/bin/env python3
"""Unified reproduction runner for all 3 SAT synthesis prototypes + P-core Clang 23 benchmark.

Usage (gated by evis_slot.py):
  /home/micah/envs/simd-bridge/bin/python3 -B tools/evis_slot.py --slots 2 -- \
      /home/micah/envs/simd-bridge/bin/python3 -B tools/evis_synth/run_experiments.py --out /tmp/sat_synth_results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

TOOLS_DIR = str(Path(__file__).resolve().parents[1])
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from evis_synth.ackermann_abduce import run_abduction_benchmark
from evis_synth.corpus_audit import run_corpus_audit
from evis_synth.exotic_isa_cegis import run_all_benchmarks
from evis_synth.pcore_bench import run_pcore_microbenchmark


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="", help="Optional JSON output path")
    ap.add_argument("--abduce-max", type=int, default=10, help="Max real Dev-84 contracts for Prototype 2")
    ap.add_argument("--no-z3", action="store_true", help="Skip Z3 timing column in Prototype 1")
    args = ap.parse_args()

    t0 = time.monotonic()
    print("=== [1/4] Running Prototype 1: Exotic x86-64 ISA CEGIS (GFNI + BMI2/PCLMUL + VPSHUFB) ===", flush=True)
    p1 = run_all_benchmarks(include_z3=not args.no_z3)
    print(f"    GFNI={len(p1['gfni'])}, BMI2/PCLMUL={len(p1['bmi2'])}, VPSHUFB={len(p1['charset'])}", flush=True)

    print("=== [2/4] Running Prototype 1 P-Core Microbenchmark (Clang 23.1.0 -O3 -march=native) ===", flush=True)
    p1_bench = run_pcore_microbenchmark()
    print(f"    Measured {len(p1_bench['benchmarks'])} hardware kernels on i9-14900K", flush=True)

    print("=== [3/4] Running Prototype 2: Bounded-Memory Ackermannization + Incremental Abduction ===", flush=True)
    p2 = run_abduction_benchmark(max_results=args.abduce_max)
    print(
        f"    Evaluated={p2['evaluated']}, Abduced={p2['abduced_guards']}, "
        f"NewBeyondVersions={p2['new_beyond_versions_py']}",
        flush=True,
    )

    print("=== [4/4] Running Prototype 3: Open Corpus Audit (Dev-84 + Val-Fresh v3 + pare-bv-sat) ===", flush=True)
    p3 = run_corpus_audit()
    print(
        f"    Dev-84 loops={p3['dev84']['counts'].get('total_complete_loops', 0)}, "
        f"Val-Fresh v3={p3['val_fresh_v3']['total_workloads']}",
        flush=True,
    )

    payload = {
        "total_wall_s": round(time.monotonic() - t0, 2),
        "proto1_synth": p1,
        "proto1_pcore_bench": p1_bench,
        "proto2_abduce": p2,
        "proto3_audit": p3,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote results to {args.out}", flush=True)
    else:
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
