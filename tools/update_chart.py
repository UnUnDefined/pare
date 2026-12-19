#!/usr/bin/env python3
"""Compare single-call and four-update experiments with separate Rust baselines."""

import argparse
import csv
from collections import defaultdict
from html import escape
import math
from pathlib import Path
from statistics import median

from compact_chart import case, drawing_tools, load, webpage
from synth_chart import colors, INK, MUTED, COLUMNS
from optimize import passes, summarize

SINGLE = {
    "rattle_scheduled": "Rattle AVX2",
    "compact": "Rust intrinsics",
    "specialized": "Specialized",
}
FOUR = {"rust_fused": "Fused Rust", "fused": "Generated fusion"}
TITLE = "Speedup over native Rust by array length"


def checked(directory, modes, baseline, parent=None):
    rows, meta = load(directory, modes)
    if (
        meta.get("baseline") != baseline
        or meta.get("quick")
        or meta.get("errors")
        or any(r["pairs"] != 12 or not r["matched"] for r in rows)
    ):
        raise ValueError("Expected a complete original-source run with 12 timing pairs")
    if parent and any(
        meta[k] != parent[k]
        for k in ("cpu", "rustc", "flags", "affinity", "sizes", "layouts")
    ):
        raise ValueError("Different timing configurations")
    return rows, meta


def head_to_head(four, kernels, batch):
    """Pair the two choice times from the same round, with Rust as numerator.

    Both modes share the same worker, buffers, inputs and repetition count.
    Cross-check both original scores so a sweep cannot mix up kernel IDs.
    """
    indexed = {(case(row), row["mode"]): row for row in batch}
    scores = []
    for i, kernel in enumerate(kernels, 1):
        if kernel["directory"] != f"kernel-{i:02}":
            raise ValueError("Unexpected kernel directory")
        by_key = defaultdict(dict)
        with (four / kernel["directory"] / "holdout.csv").open(newline="") as source:
            for row in csv.DictReader(source):
                mode = row["operation"]
                if mode not in FOUR:
                    continue
                key = (
                    kernel["function"],
                    int(row["elements"]),
                    row["src_mod64"],
                    row["dst_mod64"],
                )
                slot = (mode, int(row["pair"]))
                values = tuple(int(row[k]) for k in ("reps", "native_ns", "choice_ns"))
                if slot in by_key[key] or min(values) <= 0:
                    raise ValueError("Bad paired timing")
                by_key[key][slot] = values
        for key, values in by_key.items():
            if set(values) != {(m, i) for i in range(12) for m in FOUR}:
                raise ValueError("Incomplete paired timing")
            for mode in FOUR:
                ratio, wins = summarize([values[mode, i][1:] for i in range(12)])
                row = indexed[key, mode]
                if f"{ratio:.6f}" != row["speedup"] or row["wins"] != wins:
                    raise ValueError("Raw timings differ from four-update summary")
            pairs = []
            for i in range(12):
                reps, _, rust = values["rust_fused", i]
                other, _, generated = values["fused", i]
                if reps != other:
                    raise ValueError("Repetition counts differ")
                pairs.append((rust, generated))
            score = summarize(pairs)
            won = key[1] and passes(score, 12, 1.1)
            scores.append(
                dict(
                    indexed[key, "fused"],
                    mode="vs_fused_rust",
                    speedup=f"{score[0]:.6f}",
                    wins=score[1],
                    outcome="win" if won else "unconfirmed",
                )
            )
    if len(scores) * 2 != len(batch) or len({case(r) for r in scores}) != len(scores):
        raise ValueError("Incomplete paired coverage")
    return scores


def comparison(single, four, dense):
    short = dict(SINGLE)
    if not dense:
        short["dispatch"] = "Auto dispatch"
    rows, meta = checked(single, short, "original Rust")
    parent = meta
    if dense:
        other, parent = checked(dense, ["specialized"], "original Rust", meta)
        rows.extend({**r, "mode": "dense"} for r in other)
        short.update(specialized="Original lengths", dense="Retuned lengths")
    batch, _ = checked(four, FOUR, "four original Rust calls", meta)
    rows.extend(batch)
    rows.extend(head_to_head(four, parent["kernels"], batch))
    modes = short | FOUR | {"vs_fused_rust": "Fusion vs. fused Rust"}
    cases = {case(r) for r in rows}
    if len(rows) != len(cases) * len(modes):
        raise ValueError("Incomplete coverage across experiments")
    return rows, meta, modes


def render(single, four, dense=None, outdir=None):
    outdir = outdir or single
    outdir.mkdir(exist_ok=True, parents=True)
    rows, meta, modes = comparison(single, four, dense)
    sizes = sorted({r["elements"] for r in rows})
    groups = {(m, n): [] for m in modes for n in [None, *sizes]}
    for r in rows:
        for n in [None, r["elements"]]:
            groups[r["mode"], n].append(r)

    def speed(row):
        return float(row["speedup"])

    def stats(group):
        return (
            median(map(speed, group)),
            sum(r["outcome"] == "win" for r in group),
            len(group),
            sum(speed(r) < 1 for r in group),
        )

    direct = groups["vs_fused_rust", None]
    with (outdir / "head_to_head.csv").open("w", newline="") as output:
        writer = csv.DictWriter(
            output, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(direct)
    with (outdir / "comparison.csv").open("w", newline="") as output:
        table = csv.writer(output, lineterminator="\n")
        table.writerow(
            [
                "elements",
                "baseline",
                "mode",
                "median_speedup",
                "wins",
                "cases",
                "below_parity",
            ]
        )
        for (mode, n), group in groups.items():
            ratio, wins, total, losses = stats(group)
            table.writerow(
                [
                    "all" if n is None else n,
                    "four calls"
                    if mode in FOUR
                    else "fused Rust"
                    if mode == "vs_fused_rust"
                    else "one call",
                    mode,
                    f"{ratio:.6f}",
                    wins,
                    total,
                    losses,
                ]
            )
    step = 47
    bottom = 217 + step * len(sizes)
    height = bottom + 220
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1741" height="{height}" viewBox="0 0 1741 {height}" font-family="DejaVu Sans, sans-serif" role="img" aria-labelledby="title desc">',
        f'<title id="title">{TITLE}</title>',
        '<desc id="desc">Each cell shows median speedup and wins. Rust baselines differ between the three groups. Teal means faster and orange means slower.</desc>',
        '<rect width="100%" height="100%" fill="#fff"/>',
    ]
    text, rect = drawing_tools(out)
    left = 40
    text(
        left,
        37,
        "SIMD BRIDGE    /    LENGTH SWEEP"
        if dense
        else "SIMD BRIDGE    /    HOLDOUT RESULTS",
        16,
        "#066861",
        True,
    )
    text(
        1701,
        37,
        f"{len(direct):,} cases per column    ·    {len(sizes)} lengths    ·    {len({r['function'] for r in rows})} functions    ·    {len({(r['src_mod64'], r['dst_mod64']) for r in rows})} layouts",
        16,
        MUTED,
        True,
        "end",
    )
    text(left, 88, TITLE, 39, INK, True)
    host = "    ·    ".join(
        (
            meta["cpu"],
            " ".join(meta["rustc"].split()[:2]),
            meta["flags"],
            "Higher is faster",
        )
    )
    text(left, 122, host, 18, MUTED)
    text(left, 196, "u32 elements", 18, MUTED, True)
    for x, w, bg, fg, label in [
        (
            208,
            824,
            "#e6eff4",
            "#1c495f",
            "ONE UPDATE    /    vs. one original Rust call",
        ),
        (1054, 418, "#e0f2ed", "#075f5b", "FOUR UPDATES    /    vs. four Rust calls"),
        (1494, 207, "#eeeaf4", "#664c8d", "FOUR UPDATES"),
    ]:
        rect(x, 143, w, 34, bg, 5)
        text(x + w / 2, 166, label, 16, fg, True, "middle")

    def cell(mode, n, x, y, width):
        ratio, wins, total, _ = stats(groups[mode, n])
        # Logarithmic scales share parity, with more headroom for fusion.
        bg, fg = colors(ratio ** (math.log(1.5, 4) if mode in FOUR else 1))
        size = f' data-size="{n}"' if n is not None else ""
        out.append(
            f'<g data-mode="{mode}" data-matched="yes"{size}><title>{escape(modes[mode])} · {ratio:.3f}× · {wins}/{total} wins</title>'
        )
        rect(x, y, width, step - 4, bg, 5)
        text(x + 12, y + 29, f"{ratio:.3f}×", 21, fg, True)
        text(x + width - 10, y + 28, f"{wins}/{total}", 16, fg, False, "end")
        out.append("</g>")

    for i, n in enumerate([*sizes, None]):
        y = 217 + i * step
        if n is None:
            rect(27, y + 5, 1687, 64, "#e8eef1", 7)
            y += 15
        text(left, y + 29, f"{n:,}" if n is not None else "All cases", 21, INK, True)
        for j, mode in enumerate(modes):
            x, w = (208 + j * 207, 203) if j < 4 else (1054 + (j - 4) * 211, 207)
            if mode == "vs_fused_rust":
                x = 1494
            if not i:
                text(
                    x + w / 2,
                    203,
                    modes[mode],
                    16 if mode == "vs_fused_rust" else 18,
                    INK,
                    True,
                    "middle",
                )
            cell(mode, n, x, y, w)
    text(left, bottom + 106, "How to read the cells", 20, INK, True)
    text(
        left,
        bottom + 135,
        "Each cell gives median speedup and wins / cases. A win requires at least 1.10× and a faster time in at least 10 of 12 pairs.",
        18,
        MUTED,
    )
    text(
        left,
        bottom + 162,
        "Teal is faster than Rust. Orange is slower. Color intensity peaks at 4× for the two columns comparing against four calls and at 1.5× elsewhere.",
        18,
        MUTED,
    )
    text(
        left,
        bottom + 192,
        f"The last column compares both one-pass implementations in the same timing rounds. Generated fusion was faster in {sum(speed(r) > 1 for r in direct)} of {len(direct)} cases.",
        18,
        INK,
        True,
    )
    out.append("</svg>")
    svg = "\n".join(out)
    (outdir / "comparison.svg").write_text(svg + "\n")
    explanation = "One-update ratios use a single original Rust call. Fused Rust and Generated fusion use four separate Rust calls as the baseline. The final column divides fused Rust time by generated fusion time in the same round."
    if dense:
        explanation += " The original build is unchanged. The retuned build specializes the sweep lengths separately."
    html = webpage(rows, svg, modes, TITLE).replace(
        "Speedup divides native Rust time by kernel time.", explanation
    )
    (outdir / "comparison.html").write_text(html + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("single", type=Path)
    parser.add_argument("four", type=Path)
    parser.add_argument(
        "--dense", type=Path, help="include retuned worker in length sweep"
    )
    parser.add_argument(
        "--out", type=Path, help="output directory, defaults to the single run"
    )
    args = parser.parse_args()
    render(args.single, args.four, args.dense, args.out)
