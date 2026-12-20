"""Produce the machine-readable table on stdout and a Markdown summary."""
import csv
from pathlib import Path
from statistics import median

TARGET = Path("target")
GROUPS = {}
PARE = {"revcomp": "pare_alloc", "utf8": "pare+std"}
CONTEXT = {"memchr3_only", "pare_reuse"}
ORDER = ("lines", "histogram", "first", "index2", "index4", "ascii", "is_ascii",
         "utf8", "upper", "revcomp", "json_lines", "csv", "json")


def read():
    with (TARGET / "samples.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = row["task"], row["input"], int(row["bytes"])
            variants = GROUPS.setdefault(key, {})
            result, times = variants.setdefault(row["implementation"], (row["result"], []))
            if result != row["result"] or int(row["round"]) != len(times)+1 or int(row["ns"]) <= 0:
                raise ValueError(f"inconsistent samples for {key}")
            times.append(int(row["ns"]))
    if {key[0] for key in GROUPS} != set(ORDER):
        raise ValueError("missing or unexpected benchmark groups")


def compare(ref, times):
    ratio = median(times) / median(ref)
    wins = sum(a < b for a, b in zip(ref, times, strict=True))
    if 0.95 <= ratio <= 1.05:
        label = "tie"
    elif ratio > 1.05 and wins >= 11:
        label = "win"
    elif ratio < 0.95 and wins <= 4:
        label = "loss"
    else:
        label = "mixed"
    return ratio, wins, label


def summarize():
    print("task\tinput\tbytes\timplementation\tresult\tmedian_ns\tgb_s\tpare_ratio\t"
          "pare_faster_rounds\tpare_outcome\tsample_ns_in_round_order")
    main = ["## Throughput by workload", "",
            "All speeds are decimal GB/s of original input. Parentheses give Pare speed "
            "divided by the listed speed. Wins and losses are from Pare’s perspective. "
            "A tie means within 5%. A larger gap needs 11 of 15 rounds in the same "
            "direction, otherwise it is mixed. These are descriptive labels.", "",
            "| Task | Input | MiB | B/hit | Pare | Other implementations |",
            "|---|---|---:|---:|---:|---|"]
    parsers = ["## Production parser controls", "",
               "| Input | Implementation | Result | Median ms | GB/s |",
               "|---|---|---|---:|---:|"]
    for task, inp, size in sorted(GROUPS, key=lambda k: (ORDER.index(k[0]), *k[1:])):
        variants = GROUPS[task, inp, size]
        primary = PARE.get(task, "pare")
        reference = task not in ("csv", "json")
        if reference:
            value, ref = variants[primary]
        others = []
        for name, (result, times) in sorted(variants.items()):
            if len(times) != 15 or (name != "memchr3_only" and reference and result != value):
                raise ValueError(f"incomplete or inconsistent group {task} {inp} {size}")
            ns = median(times)
            speed = size / ns
            ratio = wins = ""
            label = "context"
            if not reference:
                parsers.append(f"| {inp} | {name} | {result} | {ns/1e6:.3f} | {speed:.3f} |")
            elif name == primary:
                label = "reference"
            elif name in CONTEXT:
                others.append(f"{name} {speed:.2f} (context)")
            else:
                speedup, wins, label = compare(ref, times)
                ratio = f"{speedup:.4f}"
                others.append(f"{name} {speed:.2f} ({speedup:.2f}× {label})")
            print(task, inp, size, name, result, ns, f"{speed:.4f}", ratio, wins,
                  label, ",".join(map(str, times)), sep="\t")
        if reference:
            density = f"{size/int(value):.2f}" if task.startswith("index") else "—"
            main.append(f"| {task} | {inp} | {size/2**20:g} | {density} | "
                        f"{size/median(ref):.2f} | {' · '.join(others)} |")
    main += ["", "The UTF-8 column uses Pare with a standard-library fallback. "
             "Reverse complement includes allocation. The three-byte reference omits LF. "
             "The buffer-reuse reference excludes allocation.", ""]
    (TARGET / "summary.md").write_text("\n".join(main + parsers) + "\n")


if __name__ == "__main__":
    read()
    summarize()
