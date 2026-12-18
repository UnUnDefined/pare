#!/usr/bin/env python3
"""Summarize paired batches from measure.sh. Screens sizes, never edits Rust."""

import csv
import statistics
import sys
from pathlib import Path


def samples(filename):
    groups = {}
    with filename.open() as stream:
        for row in csv.DictReader(stream):
            n = int(row["elements"])
            group = groups.setdefault(n, [])
            if int(row["pair"]) != len(group)+1 or row["first"] != ("reference", "candidate")[len(group)%2]:
                raise ValueError(f"{n}: unexpected ordering")
            reps = int(row["repetitions"])
            a, b = int(row["reference_batch_ns"]), int(row["candidate_batch_ns"])
            if min(reps, a, b) <= 0 or (group and group[0][0] != reps):
                raise ValueError(f"{n}: invalid batch")
            group.append((reps, a/b))
    if not groups or any(len(group) != 12 for group in groups.values()):
        raise ValueError("expected 12 paired samples per size")
    return {n: (statistics.median(r for _, r in g), sum(r > 1 for _, r in g))
            for n, g in groups.items()}


def main(folder):
    generic = samples(folder / "generic-pairs.csv")
    native = samples(folder / "native-pairs.csv")
    if generic.keys() != native.keys():
        raise ValueError("size sets differ")
    print("| u32 elements | vs default | vs native | Wins vs native | Follow up |")
    print("| ---: | ---: | ---: | ---: | :--- |")
    for n, (ratio, wins) in native.items():
        decision = "repeat" if n > 0 and ratio >= 1.10 and wins >= 10 else "—"
        print(f"| {n:,} | {generic[n][0]:.2f}× | {ratio:.2f}× | {wins}/12 | {decision} |")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "target/measurement"))
