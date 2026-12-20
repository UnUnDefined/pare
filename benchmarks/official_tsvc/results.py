"""Summarize checked pairs. stdout is reserved for the primary RESULT rows."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median, quantiles

from audit import BUILD, CONTROLS, HITS, PROBE, require


def cases():
    regimes = {
        "s311_clamped_reduction": [10, 100],
        "s315_min_reduction": [10, 100],
        "s3110_find_first_ge": [10, 100],
        "s_fusion_map_reduce": [1, 10, 50, 100],
    }
    for name in [*HITS, *sorted(CONTROLS), *PROBE]:
        sizes = [32_000, 1_048_576]
        if name.startswith("s_fusion_"):
            sizes.append(8_388_608)
        for pct in regimes.get(name, [100]):
            bench = f"{name}_{pct}pct" if name in regimes else name
            for n in sizes:
                yield (bench, n), (name, pct)


def bytes_per_word(name):
    # Logical payload only. Exclude eliminated dead reads and temporaries.
    if name in ("s111_prefix_sum", "s_work_elim_reconcile", "s_work_elim_double_xor"):
        return 8
    if name in ("s_fusion_3pass_pipeline", "s_work_elim_blend", "s000_control_saxpy", "saxpy_direct"):
        return 12
    return 4


def summarize(path, vector):
    samples = defaultdict(list)
    with path.open() as data:
        for row in csv.DictReader(data, delimiter="\t"):
            key = row["bench"], int(row["size"])
            i = len(samples[key])
            require(int(row["pair"]) == i, f"missing pair for {key}")
            require(row["phase"] == ("warmup" if i < 8 else "measure"), key)
            require(row["first"] == ("native" if i % 2 == 0 else "pare"), key)
            sample = int(row["native_ns"]), int(row["pare_ns"])
            require(min(sample) > 0, f"timer resolution for {key}")
            samples[key].append(sample)
    require(samples.keys() == dict(cases()).keys(), "unexpected cases or sizes")
    for (bench, n), (name, pct) in cases():
        pairs = samples[bench, n]
        require(len(pairs) == 68, f"pair count for {bench}, {n}")
        measured = pairs[8:]
        rust, pare = map(median, zip(*measured))
        speedup = rust / pare
        q1, _, q3 = quantiles([a / b for a, b in measured], method="inclusive")
        volume = n * bytes_per_word(name)
        yield dict(bench=bench, name=name, size=n, pct=pct, native_ns=rust, pare_ns=pare,
                   speedup=speedup, native_gbs=volume / rust, pare_gbs=volume / pare,
                   q1=q1, q3=q3, llvm_vec=vector[name])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", choices=["initial", "pilot"], help="read archived pairs")
    args = parser.parse_args()
    folder = Path("initial") if args.replay else BUILD
    filename = "pilot_pairs.tsv" if args.replay == "pilot" else "pairs.tsv"
    rows = list(summarize(folder / filename, json.loads((folder / "vec.json").read_text())))
    if not args.replay:
        (BUILD / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    print("All pairs passed. Medians in ns, effective GB/s, paired speedup quartiles.", file=sys.stderr)
    print(f"{'bench':<33} {'size':>8} {'native':>12} {'pare':>12} {'ratio':>9} "
          f"{'GB/s N':>10} {'GB/s P':>10}  [Q1, Q3]   LLVM", file=sys.stderr)
    for r in rows:
        b, n = r["bench"], r["size"]
        a, p, ratio = r["native_ns"], r["pare_ns"], r["speedup"]
        ga, gp, vec = r["native_gbs"], r["pare_gbs"], r["llvm_vec"]
        print(f"{b:<33} {n:8} {a:12.1f} {p:12.1f} {ratio:8.3f}x {ga:10.2f} {gp:10.2f}"
              f"  [{r['q1']:.2f}, {r['q3']:.2f}]  {vec}", file=sys.stderr)
        if b not in PROBE:
            print(f"RESULT\tTSVC\t{b}\t{n}\t{a/1000:.4f}\t{p/1000:.4f}\t{ratio:.6f}"
                  f"\t{ga:.4f}\t{gp:.4f}\t{vec}")
    scored = [r for r in rows if r["name"] not in PROBE]
    full = [r for r in scored if r["pct"] == 100]
    for label, group in (("all", scored), ("full scans", full)):
        gm = geometric_mean(r["speedup"] for r in group)
        print(f"TSVC geometric mean ({label}, {len(group)} rows, including both controls,"
              f" excluding saxpy_direct): {gm:.4f}x", file=sys.stderr)


if __name__ == "__main__":
    main()
