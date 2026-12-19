#!/usr/bin/env python3
"""Draw a held-out SIMD comparison and a self-contained, filterable report."""

import argparse
import csv
import json
import math
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import median
from string import Template

from synth_codegen import TINY_LIMIT

MODES = {
    "dispatch": ("Automatic dispatch", "Includes the lookup and any Rust fallbacks."),
    "cached": (
        "Cached dispatch",
        "Tuned separately with the lookup done once before timing.",
    ),
    "best_simd": (
        "Training leader",
        "Fastest training candidate, even where all candidates lost.",
    ),
    "rattle": (
        "Original Rattle",
        "Direct calls to the original Rattle loop.",
    ),
    "rattle_compact": (
        "Compact Rattle",
        "Direct calls to the compact Rattle loop.",
    ),
    "rattle_scheduled": (
        "Scheduled Rattle",
        "Direct calls to the rescheduled AVX2 assembly.",
    ),
    "hybrid": (
        "Hybrid",
        "Inline Rust below {cutoff} elements, then scheduled Rattle on AVX2.",
    ),
    "specialized": (
        "Specialized",
        "Fixed lengths for short calls and aligned AVX2 stores for long slices.",
    ),
    "peeled": (
        "Aligned Rattle",
        "Rust aligns the output, then calls the scheduled kernel.",
    ),
    "compact": (
        "Compact Rust SIMD",
        "Direct Rust intrinsics for comparison with the compact Rattle loop.",
    ),
}
COLUMNS = (
    "function",
    "elements",
    "src_mod64",
    "dst_mod64",
    "mode",
    "operation",
    "speedup",
    "wins",
    "pairs",
    "outcome",
    "evidence",
)
INK, MUTED = "#122e3a", "#425e6a"
WIDTH, SIDE = 1512, 40
ROW = 41
# The neutral point is 1. Heatmap hues are symmetric in log speedup.
COLORS = ("#ab4513", "#f5b574", "#edf1f3", "#72cbc0", "#00635f")


def read_rows(directory):
    with (directory / "summary.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(COLUMNS).issubset(reader.fieldnames or ()):
            raise ValueError("Expected a SIMD synthesis summary.csv")
        rows = list(reader)
    if not rows:
        raise ValueError("No measurements in summary.csv")
    for row in rows:
        for field in ("elements", "wins", "pairs"):
            row[field] = int(row[field])
        if (
            row["mode"] not in MODES
            or row["elements"] < 0
            or row["pairs"] <= 0
            or not 0 <= row["wins"] <= row["pairs"]
            or not math.isfinite(float(row["speedup"]))
            or float(row["speedup"]) <= 0
        ):
            raise ValueError(f"Invalid measurement for {row['function']}")
    return rows


def colors(speed):
    if speed is None:
        return "#ffffff", "#7a8b95"
    x = min(4.0, max(0.0, 2 + 2 * math.log(speed, 1.5)))
    i = min(3, int(x))
    a, b = COLORS[i : i + 2]
    rgb = [
        round(int(a[k : k + 2], 16) * (1 - (x - i)) + int(b[k : k + 2], 16) * (x - i))
        for k in (1, 3, 5)
    ]
    # Pick the more legible foreground using relative luminance.
    luminance = sum(
        w * ((channel / 255 + 0.055) / 1.055) ** 2.4
        for channel, w in zip(rgb, (0.2126, 0.7152, 0.0722))
    )
    return "#%02x%02x%02x" % tuple(rgb), "#07191d" if luminance > 0.20 else "#ffffff"


def short(value, n):
    return value if len(value) <= n else "…" + value[-n + 1 :]


def label_size(n):
    if n >= 1 << 20 and n % (1 << 20) == 0:
        return f"{n >> 20} Mi"
    if n >= 1 << 13 and n % 1024 == 0:
        return f"{n >> 10} Ki"
    return f"{n:,}"


def speed_label(speed):
    if speed is None:
        return "—"
    if speed < 0.005:
        return "<0.01×"
    if speed >= 100:
        return f"{speed:.0f}×"
    return f"{speed:.2f}×"


def svg_chart(rows, meta):
    """Group ratios after timing. Each measured layout has equal weight."""
    groups = defaultdict(list)
    panel_rows = defaultdict(list)
    functions = list(dict.fromkeys(r["function"] for r in rows))
    sizes = sorted({row["elements"] for row in rows})
    for row in rows:
        groups[row["mode"], row["function"], row["elements"]].append(row)
        panel_rows[row["mode"]].append(row)
    panels = [mode for mode in MODES if panel_rows[mode]]
    # Split wide runs into balanced panels, avoiding single-column spillovers.
    per_line = math.ceil(len(sizes) / math.ceil(len(sizes) / 14))
    chunks = [sizes[i : i + per_line] for i in range(0, len(sizes), per_line)]
    head = 197
    height = head + len(panels) * len(chunks) * (89 + ROW * len(functions) + 25) + 86
    label_width = max(207, min(310, max(len(name) for name in functions) * 11.1 + 20))
    left = SIDE + int(label_width)
    right = WIDTH - SIDE
    baseline = meta.get("baseline", "native Rust")
    title = "SIMD throughput vs. native Rust"
    subtitle = (
        f"Median speedup over {baseline} across measured alignments. Higher is faster."
    )
    if meta.get("quick"):
        title = "SIMD smoke test vs. native Rust"
        subtitle = f"Short timing batches against {baseline}. Use a full run for performance decisions."
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
        f'viewBox="0 0 {WIDTH} {height}" font-family="DejaVu Sans, sans-serif" role="img" '
        f'aria-labelledby="chartTitle chartDesc"><title id="chartTitle">{title}</title>'
        f'<desc id="chartDesc">{escape(subtitle)} Orange means slower and teal means faster. '
        "A dash means no measurement.</desc>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]

    def text(x, y, value, px=18, color=INK, bold=False, anchor="start", mono=False):
        face = ' font-family="DejaVu Sans Mono, monospace"' if mono else ""
        out.append(
            f'<text x="{x:.1f}" y="{y}" font-size="{px}" fill="{color}"{face} '
            f'text-anchor="{anchor}" font-weight="{700 if bold else 400}">{escape(str(value))}</text>'
        )

    def rect(x, y, width, height, color, radius=0):
        out.append(
            f'<rect x="{x:.1f}" y="{y}" width="{width:.1f}" height="{height}" '
            f'rx="{radius}" fill="{color}"/>'
        )

    text(SIDE, 38, "SIMD BRIDGE    /    HOLDOUT RESULTS", 16, "#08736e", True)
    if meta.get("errors"):
        text(
            470,
            38,
            f"PARTIAL  /  {len(meta['errors'])} rejected during generation",
            16,
            "#a4410f",
            True,
        )
    text(SIDE, 92, title, 42, INK, True)
    text(SIDE, 132, subtitle, 20, MUTED)
    rust = meta.get("rustc", "").splitlines()
    info = "   ·   ".join(
        filter(
            None,
            [
                meta.get("cpu"),
                " ".join(rust[0].split()[:2]) if rust else "",
                meta.get("flags"),
            ],
        )
    )
    text(
        SIDE,
        165,
        info[:136] or "Speedup = native Rust time ÷ candidate time",
        16,
        MUTED,
    )
    key = right - 414
    text(key, 39, "Slower", 16, MUTED, True)
    text(right, 39, "Faster", 16, MUTED, True, "end")
    for j in range(21):
        rect(key + j * 20, 55, 16, 21, colors(1.5 ** ((j - 10) / 10))[0], 3)
    text(key, 102, "≤0.67×", 16, MUTED)
    text(key + 208, 102, "1.00×", 16, INK, True, "middle")
    text(right, 102, "≥1.50×", 16, MUTED, False, "end")
    rect(SIDE, head - 10, right - SIDE, 1, "#cfdbdf")
    top = head
    for mode in panels:
        for chunk in chunks:
            title, description = MODES[mode]
            if mode == "compact" and "rattle_compact" not in panels:
                description = "Direct calls to the compact Rust intrinsics."
            text(SIDE, top + 28, title, 25, INK, True)
            text(
                SIDE + 350,
                top + 27,
                description.format(cutoff=int(meta.get("tiny_limit", TINY_LIMIT))),
                17,
                MUTED,
            )
            subset = [r for r in panel_rows[mode] if r["elements"] in chunk]
            wins = sum(r["outcome"] == "win" for r in subset)
            text(
                right,
                top + 27,
                f"{wins:,} / {len(subset):,} wins",
                19,
                INK,
                True,
                "end",
            )
            text(SIDE, top + 69, "u32 elements", 17, MUTED, True)
            step = (right - left) / len(chunk)
            for i, n in enumerate(chunk):
                size = label_size(n)
                text(
                    left + step * (i + 0.5),
                    top + 69,
                    size,
                    min(17, int(step / (0.7 * len(size)))),
                    MUTED,
                    True,
                    "middle",
                )
            y = top + 84
            for name in functions:
                text(
                    SIDE,
                    y + 24,
                    short(name, int((label_width - 9) / 10.9)),
                    18,
                    INK,
                    False,
                    "start",
                    True,
                )
                for col, n in enumerate(chunk):
                    cells = groups[mode, name, n]
                    speed = (
                        median(float(r["speedup"]) for r in cells) if cells else None
                    )
                    bg, fg = colors(speed)
                    value = speed_label(speed)
                    x = left + col * step
                    if cells:
                        note = f"{name} · {n:,} elements · {value} over {len(cells)} layouts"
                        out.append(
                            f'<g data-mode="{mode}" data-fn="{escape(name)}" data-size="{n}">'
                            f"<title>{escape(note)}</title>"
                        )
                    rect(x + 2, y, step - 4, ROW - 4, bg, 4)
                    text(x + step / 2, y + 25, value, 19, fg, True, "middle")
                    if cells:
                        out.append("</g>")
                y += ROW
            top += 89 + len(functions) * ROW + 25
    rect(SIDE, top - 5, right - SIDE, 1, "#cfdbdf")
    pairs = {r["pairs"] for r in rows}
    gate = "5/6 of pairs"
    if len(pairs) == 1:
        n = pairs.pop()
        gate = f"{(5 * n + 5) // 6} of {n} pairs"
    text(
        SIDE,
        top + 28,
        f"Cells show the median over alignments. A win requires ≥1.10× on one layout and a faster batch in at least {gate}.",
        17,
        MUTED,
    )
    notes = "Rust fallbacks and empty inputs cannot win. A dash means no measurement."
    if any("i" in label_size(n) for n in sizes):
        notes += "   Ki = 1,024.   Mi = 1,048,576."
    text(SIDE, top + 56, notes, 17, MUTED)
    out.append("</svg>")
    return "\n".join(out)


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SIMD Bridge | Holdout results</title>
<style>
*{box-sizing:border-box} body{margin:0;background:#f5f8fa;color:#122e3a;font:16px/1.5 system-ui,sans-serif}
main{max-width:1512px;margin:auto;background:white} figure{overflow:auto;margin:0}
svg{display:block;width:100%;height:auto;min-width:1050px} g[data-mode]{cursor:pointer}
g[data-mode]:hover rect,g.selected rect{stroke:#122e3a;stroke-width:3}
section{padding:1.5em 2.6% 3em;border-top:1px solid #cfdbdf}
h1{margin:0;font-size:1.65em} p{margin:.35em 0 1.3em;color:#425e6a}
form{display:flex;align-items:end;flex-wrap:wrap;gap:1em;margin:1.2em 0}
label{font-size:.9em;font-weight:600;flex:1} select,button{display:block;margin-top:.35em;border-radius:5px;
border:1px solid #849da7;padding:.56em;background:white;color:inherit;font:inherit;width:100%;min-width:9em;max-width:22em}
button{width:auto;background:#075f5b;color:white;cursor:pointer;font-size:.9em;font-weight:600}
output{display:block;margin-bottom:1em;font-weight:600} .table{overflow:auto;max-height:74vh}
table{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:.9em;width:100%}
th{position:sticky;top:0;background:#122e3a;color:white} th,td{padding:.6em .8em;text-align:left;white-space:nowrap}
td{border-bottom:1px solid #dce6ea} th.num,td.num{text-align:right} tr:hover{background:#eef5f5}
td.ratio{font-weight:700} code{font-size:.95em} @media print{figure,.table{overflow:visible;max-height:none}form{display:none}svg{min-width:0}}
</style>
<main><figure>$CHART</figure>
<section id="details"><h1>Individual measurements</h1>
<p>Select a colored cell to see each measured alignment, or use the filters below. Offsets are byte addresses modulo 64, source first.
The ratio divides native Rust time by candidate time. Paired wins count faster batches.</p>
<form>$FILTERS<button type="reset">Clear filters</button></form>
<output aria-live="polite"></output>
<div class="table"><table><thead><tr><th>Function</th><th class="num">Elements</th><th>Offsets</th><th>Mode</th>
<th>Kernel</th><th class="num">Speedup</th><th class="num">Paired wins</th><th>Outcome</th><th>Evidence</th></tr></thead>
<tbody>$TABLE_ROWS</tbody></table></div></section></main>
<script>
const form=document.querySelector("form"), filters=[...form.querySelectorAll("select")];
const rows=[...document.querySelectorAll("tbody tr")], cells=[...document.querySelectorAll("g[data-mode]")];
function refresh(){
  const active=filters.filter(select=>select.value);
  let count=0,wins=0;
  for(const row of rows) {
    row.hidden=active.some(select=>row.dataset[select.name]!==select.value);
    if(!row.hidden) {count++; if(row.dataset.outcome==="win") wins++;}
  }
  for(const cell of cells) cell.classList.toggle("selected",active.length===3&&active.every(s=>cell.dataset[s.name]===s.value));
  document.querySelector("output").textContent=count+" of "+rows.length+" measurements shown · "+wins+" wins";
  document.querySelector(".table").scrollTop=0;
}
form.addEventListener("change",refresh);
form.addEventListener("reset",()=>requestAnimationFrame(refresh));
for(const cell of cells) cell.addEventListener("click",()=>{
  for(const select of filters) select.value=cell.dataset[select.name]||"";
  refresh(); document.querySelector("#details").scrollIntoView();
});
refresh();
</script></html>"""


def webpage(rows, svg):
    controls = []
    fields = [
        ("fn", "Function"),
        ("size", "Elements"),
        ("mode", "Mode"),
        ("layout", "Offsets"),
        ("kernel", "Kernel"),
        ("outcome", "Outcome"),
    ]
    table = []
    options = defaultdict(dict)
    for r in rows:
        layout = f"{r['src_mod64']}:{r['dst_mod64']}"
        data = dict(
            fn=r["function"],
            size=str(r["elements"]),
            mode=r["mode"],
            kernel=r["operation"],
            outcome=r["outcome"],
            layout=layout,
        )
        for field, key in data.items():
            options[field][key] = MODES[key][0] if field == "mode" else key
        attrs = " ".join(f'data-{k}="{escape(v)}"' for k, v in data.items())
        fill, fg = colors(float(r["speedup"]))
        table.append(
            f"<tr {attrs}><td><code>{escape(r['function'])}</code></td>"
            f'<td class="num">{r["elements"]:,}</td><td>{escape(layout)}</td>'
            f"<td>{MODES[r['mode']][0]}</td><td><code>{escape(r['operation'])}</code></td>"
            f'<td class="num ratio" style="background:{fill};color:{fg}">{escape(r["speedup"])}×</td>'
            f'<td class="num">{r["wins"]} / {r["pairs"]}</td><td>{escape(r["outcome"])}</td>'
            f"<td>{escape(r['evidence'])}</td></tr>"
        )
    for key, label in fields:
        controls.append(
            f'<label>{label}<select name="{key}"><option value="">All</option>'
        )
        for value in sorted(options[key], key=int if key == "size" else str):
            controls.append(
                f'<option value="{escape(value)}">{escape(options[key][value])}</option>'
            )
        controls.append("</select></label>")
    return Template(PAGE).substitute(
        CHART=svg, FILTERS="".join(controls), TABLE_ROWS="\n".join(table)
    )


def render(directory):
    rows = read_rows(directory)
    path = directory / "run.json"
    meta = json.loads(path.read_text()) if path.is_file() else {}
    chart = svg_chart(rows, meta)
    (directory / "performance.svg").write_text(chart + "\n", encoding="utf-8")
    (directory / "performance.html").write_text(
        webpage(rows, chart) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    try:
        render(parser.parse_args().directory)
    except (OSError, ValueError) as error:
        parser.error(str(error))
