"""Recompute the summary from the initial or latest raw paired observations."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from pathlib import Path
from statistics import median

if not __debug__:
    raise RuntimeError("audit requires Python assertions")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--initial", action="store_true", help="read the frozen CPU 8 run")
args = parser.parse_args()
prefix = "initial_" if args.initial else ".build/"

if not args.initial:
    for file, digest in [
        ("input.fasta", "e3600e481ef68b6cd9ac155f93f40ff06a4094128f62895eb37b28ebad7cab72"),
        ("revcomp.fasta", "20e415fd7728fc8f1bf18fa27513f31b408f937c0e044d50e8bc97e235b9d204"),
    ]:
        assert sha256(Path(prefix + file).read_bytes()).hexdigest() == digest, file

pairs = defaultdict(list)
with open(prefix + "samples.tsv") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        i = int(r["round"])
        assert r["first"] == ("native" if i % 2 else "pare")
        rows = pairs[r["bench"]]
        assert i == len(rows) + 1
        rows.append(tuple(int(r[s + "_ns"]) / int(r[s + "_calls"]) for s in ("native", "pare")))

assert len(pairs) == 10
print(f"{'benchmark':36} {'speedup':>12} {'paired min':>12} {'paired max':>12} {'wins':>6}")
with open(prefix + "results.tsv") as f:
    for kind, track, name, size, nm, pm, ratio, ng, pg, notes in csv.reader(f, delimiter="\t"):
        assert (kind, track) == ("RESULT", "clbg") and notes
        rows = pairs.pop(name)
        assert len(rows) == 10
        n, p = map(median, zip(*rows))
        assert abs(float(nm) - n / 1e6) <= 5.01e-13, name
        assert abs(float(pm) - p / 1e6) <= 5.01e-13, name
        assert abs(float(ratio) - n / p) <= 5.01e-7, name
        assert abs(float(ng) - int(size) / n) <= 5.01e-7, name
        assert abs(float(pg) - int(size) / p) <= 5.01e-7, name
        ratios = [a / b for a, b in rows]
        wins = sum(x > 1 for x in ratios)
        print(f"{name:36} {n/p:12.4f} {min(ratios):12.4f} {max(ratios):12.4f} {wins:3}/10")
assert not pairs, "missing results"
