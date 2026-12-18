#!/usr/bin/env python3
"""Report how the AVX2 schedule and small-array path changed performance."""

import argparse
import csv
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import median

from compact_chart import case, drawing_tools, load, webpage
from synth_chart import INK, MUTED, SIDE, WIDTH, colors, speed_label
from synth_codegen import TINY_LIMIT

MODES = {
    "rattle_compact": "Compact Rattle",
    "rattle_scheduled": "Scheduled Rattle",
    "hybrid": "Hybrid",
    "compact": "Rust intrinsics",
}
COMPARE = ("rattle_scheduled", "hybrid")
TITLE = "AVX2 scheduling and short arrays"


def aggregate(rows):
    """Aggregate identical cases only. Compute relative changes before pooling."""
    groups = defaultdict(list)
    cases = defaultdict(dict)
    for row in rows:
        if row["matched"]:
            cases[case(row)][row["mode"]] = row
    for (_, size, _, _), measurements in cases.items():
        groups[size].append(measurements)

    def pool(size, items):
        result = {"elements": size, "cases": len(items)}
        for mode in MODES:
            result[mode + "_median"] = median(float(c[mode]["speedup"]) for c in items)
            result[mode + "_wins"] = sum(c[mode]["outcome"] == "win" for c in items)
        for mode in COMPARE:
            # Each candidate is timed against Rust in its own reference pairs.
            # These normalized ratios compare matched cases, not timing batches.
            result[mode + "_vs_rattle_compact"] = median(
                float(c[mode]["speedup"]) / float(c["rattle_compact"]["speedup"])
                for c in items
            )
        return result

    return [pool(n, groups[n]) for n in sorted(groups)] + [pool("all", cases.values())]


def draw(rows, meta, summary):
    cutoff = int(meta.get("tiny_limit", TINY_LIMIT))
    total = summary[-1]["cases"]
    partial = any(not r["matched"] for r in rows) or meta.get("errors")
    subtitle = f"Median speedup over {meta.get('baseline', 'native Rust')} in {total:,} matched cases per mode. Higher is faster."
    if meta.get("quick"):
        subtitle = "Smoke test only. " + subtitle
    host = "    ·    ".join(
        filter(
            None,
            [
                meta.get("cpu"),
                " ".join(meta.get("rustc", "").split()[:2]),
                meta.get("flags"),
            ],
        )
    )
    height = 404 + len(summary) * 43
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}" '
        'font-family="DejaVu Sans, sans-serif" role="img" aria-labelledby="title desc">',
        f'<title id="title">{TITLE}</title><desc id="desc">{escape(subtitle)} '
        "Teal indicates faster and orange indicates slower. Array lengths run down the left side.</desc>",
        '<rect width="100%" height="100%" fill="#fff"/>',
    ]
    text, rect = drawing_tools(out)
    right = WIDTH - SIDE
    text(SIDE, 35, "SIMD BRIDGE    /    HOLDOUT RESULTS", 16, "#086966", True)
    if partial:
        text(470, 35, "PARTIAL COVERAGE", 16, "#a4410f", True)
    text(SIDE, 84, TITLE, 40, INK, True)
    text(SIDE, 120, subtitle, 19, MUTED)
    text(
        SIDE, 151, host[:137] or "Native Rust time divided by candidate time", 16, MUTED
    )
    key = right - 394
    text(key, 35, "Slower", 16, MUTED, True)
    text(right, 35, "Faster", 16, MUTED, True, "end")
    for i in range(21):
        rect(key + i * 19, 47, 15, 20, colors(1.5 ** ((i - 10) / 10))[0], 3)
    for x, label, anchor in [
        (key, "≤0.67×", "start"),
        (key + 197, "1.00×", "middle"),
        (right, "≥1.50×", "end"),
    ]:
        text(x, 92, label, 16, MUTED, True, anchor)

    def column(i):
        return 175 + 234 * i

    def delta(i):
        return 1215 + 169 * i

    rect(SIDE, 172, right - SIDE, 1, "#c6d7dd")
    text(SIDE, 202, "Length", 20, INK, True)
    text(SIDE, 229, "u32 elements", 16, MUTED, True)
    for i, name in enumerate(MODES.values()):
        x = column(i)
        text(x + 109, 202, name, 20, INK, True, "middle")
        text(x + 54, 229, "Speedup", 16, MUTED, True, "middle")
        text(x + 164, 229, "Wins", 16, MUTED, True, "middle")
    text(1300, 202, "Change vs. compact Rattle", 20, INK, True, "middle")
    for i, mode in enumerate(COMPARE):
        text(delta(i), 229, MODES[mode].split()[0], 16, MUTED, True, "middle")
    y = 241
    for j, stats in enumerate(summary):
        n, cases = stats["elements"], stats["cases"]
        pooled = n == "all"
        if pooled:
            y += 13
            rect(SIDE - 14, y - 8, right - SIDE + 28, 54, "#e7f1f2", 7)
        elif j and summary[j - 1]["elements"] < cutoff <= n:
            rect(SIDE, y + 1, right - SIDE, 1, "#c6d7dd")
            y += 8
        text(SIDE, y + 25, "All lengths" if pooled else f"{n:,}", 19, INK, pooled)
        for i, (mode, label) in enumerate(MODES.items()):
            x = column(i)
            speed = stats[mode + "_median"]
            wins = stats[mode + "_wins"]
            bg, fg = colors(speed)
            value = f"{speed:.3f}×" if 0.001 <= speed < 10 else speed_label(speed)
            selector = "" if pooled else f' data-size="{n}"'
            detail = f"{label} · {speed:.4f}× · {wins:,} of {cases:,} wins"
            out.append(
                f'<g data-mode="{mode}" data-matched="yes"{selector}><title>{escape(detail)}</title>'
            )
            rect(x, y, 108, 38, bg, 4)
            text(x + 54, y + 26, value, 20, fg, True, "middle")
            count = f"{wins:,} / {cases:,}"
            text(
                x + 164,
                y + 25,
                count,
                min(17, int(145 / len(count))),
                INK if pooled else MUTED,
                pooled,
                "middle",
            )
            out.append("</g>")
        for i, mode in enumerate(COMPARE):
            change = stats[mode + "_vs_rattle_compact"] - 1
            color = (
                MUTED
                if abs(change) < 0.0005
                else ("#086966" if change > 0 else "#a4410f")
            )
            label = (
                "0.0%" if abs(change) < 0.0005 else f"{change:+.1%}".replace("-", "−")
            )
            text(delta(i), y + 25, label, 19, color, True, "middle")
        y += 43

    pairs = {r["pairs"] for r in rows if r["matched"]}
    gate = "5/6 of pairs"
    if len(pairs) == 1:
        count = pairs.pop()
        gate = f"{(5 * count + 5) // 6} of {count} pairs"
    notes = [
        f"Hybrid uses inline Rust below {cutoff} elements, then scheduled Rattle on AVX2. AnTT checks the assembly model and encoding only.",
        f"Wins require a nonempty array, ≥1.10× speedup and faster batches in at least {gate}. Each case combines one function, length and memory layout.",
        "Changes show the median percentage difference in speedup from compact Rattle. Each case has equal weight.",
    ]
    for i, note in enumerate(notes):
        text(SIDE, y + 37 + 28 * i, note, 17, MUTED)
    out.append("</svg>")
    return "\n".join(out)


def render(directory):
    rows, meta = load(directory, MODES)
    summary = aggregate(rows)
    svg = draw(rows, meta, summary)
    (directory / "comparison.svg").write_text(svg + "\n", encoding="utf-8")
    (directory / "comparison.html").write_text(
        webpage(rows, svg, MODES, TITLE) + "\n", encoding="utf-8"
    )
    with (directory / "comparison.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(summary[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    try:
        render(parser.parse_args().directory)
    except (OSError, ValueError) as error:
        parser.error(str(error))
