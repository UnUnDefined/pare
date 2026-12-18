#!/usr/bin/env python3
"""Compare direct calls to both Rattle kernels and the Rust compact kernel."""

import argparse
import csv
from collections import defaultdict
from html import escape
import json
import math
from pathlib import Path
from statistics import median
from string import Template

from synth_chart import COLUMNS, INK, MUTED, colors, label_size, short, speed_label

MODES = {
    "rattle": "Original Rattle",
    "rattle_compact": "Compact Rattle",
    "compact": "Compact Rust",
}


def case(row):
    return row["function"], row["elements"], row["src_mod64"], row["dst_mod64"]


def load(directory, modes=MODES):
    """Keep every relevant measurement and identify comparable cases."""
    by_mode = {mode: set() for mode in modes}
    rows = []
    with (directory / "summary.csv").open(encoding="utf8", newline="") as source:
        reader = csv.DictReader(source)
        if not set(COLUMNS).issubset(reader.fieldnames or ()):
            raise ValueError("Expected a SIMD synthesis summary.csv")
        for row in reader:
            mode = row["mode"]
            if mode not in modes:
                continue
            for name in ("elements", "wins", "pairs"):
                row[name] = int(row[name])
            ratio = float(row["speedup"])
            if (
                not math.isfinite(ratio)
                or ratio <= 0
                or row["elements"] < 0
                or row["pairs"] <= 0
                or not 0 <= row["wins"] <= row["pairs"]
            ):
                raise ValueError(f"Invalid measurement in {mode} for {case(row)}")
            if case(row) in by_mode[mode]:
                raise ValueError(f"Duplicate measurement in {mode} for {case(row)}")
            by_mode[mode].add(case(row))
            rows.append(row)
    common = set.intersection(*by_mode.values())
    if not common:
        raise ValueError("No matching cases for " + ", ".join(modes))
    for row in rows:
        row["matched"] = case(row) in common
    path = directory / "run.json"
    meta = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
    return rows, meta


def drawing_tools(out):
    def text(x, y, value, size=18, color=INK, bold=False, anchor="start", mono=False):
        face = ' font-family="DejaVu Sans Mono, monospace"' if mono else ""
        out.append(
            f'<text x="{x:g}" y="{y}" fill="{color}" font-weight="{700 if bold else 400}"'
            f' font-size="{size}" text-anchor="{anchor}"{face}>{escape(value)}</text>'
        )

    def rect(x, y, w, h, color, r=0):
        out.append(
            f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{color}" rx="{r}"/>'
        )

    return text, rect


def draw(rows, meta):
    """Render common-case summaries above the unabridged per-function panels."""
    groups = defaultdict(list)
    functions = list(dict.fromkeys(row["function"] for row in rows))
    sizes = sorted({row["elements"] for row in rows})
    for row in rows:
        m, f, n = row["mode"], row["function"], row["elements"]
        groups[m, f, n].append(row)
        if row["matched"]:
            groups[m, None, n].append(row)
    # Keep long sweeps readable and avoid a very short final row.
    width = math.ceil(len(sizes) / math.ceil(len(sizes) / 14))
    step = 38
    band = 59
    header = 177
    height = (
        header
        + math.ceil(len(sizes) / width) * (4 * band + step * (3 + 3 * len(functions)))
        + 93
    )
    left = 40
    end = 1472
    x0 = left + max(240, min(320, round(max(map(len, functions)) * 11.3 + 22)))
    x1 = end - 121
    partial = not all(r["matched"] for r in rows)
    title = "Compact SIMD vs. native Rust"
    subtitle = f"Speedup over {meta.get('baseline', 'native Rust')} by array length in u32 elements. Higher is faster."
    if meta.get("quick"):
        subtitle = "Smoke test only. " + subtitle
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1512" height="{height}" viewBox="0 0 1512 {height}" '
        'font-family="DejaVu Sans, sans-serif" role="img" aria-labelledby="ctitle cdesc">',
        f'<title id="ctitle">{title}</title><desc id="cdesc">{escape(subtitle)} '
        "Teal means faster and orange means slower. Columns are array lengths.</desc>",
        '<rect width="100%" height="100%" fill="#fff"/>',
    ]

    text, rect = drawing_tools(out)

    text(left, 34, "SIMD BRIDGE    /    HOLDOUT RESULTS", 16, "#086966", True)
    if partial or meta.get("errors"):
        text(460, 34, "PARTIAL COVERAGE", 16, "#a4410f", True)
    text(left, 83, title, 40, INK, True)
    text(left, 118, subtitle, 19, MUTED)
    rustc = meta.get("rustc", "").split()
    host = "    ·    ".join(
        filter(None, [meta.get("cpu"), " ".join(rustc[:2]), meta.get("flags")])
    )
    text(
        left, 149, host[:137] or "Native Rust time divided by candidate time", 16, MUTED
    )
    legend = end - 394
    text(legend, 34, "Slower", 16, MUTED, True)
    text(end, 34, "Faster", 16, MUTED, True, "end")
    for i in range(21):
        rect(legend + i * 19, 46, 15, 20, colors(1.5 ** ((i - 10) / 10))[0], 3)
    for dx, value, anchor in [
        (0, "≤0.67×", "start"),
        (197, "1.00×", "middle"),
        (394, "≥1.50×", "end"),
    ]:
        text(legend + dx, 91, value, 16, MUTED, True, anchor)

    top = header
    for start in range(0, len(sizes), width):
        chunk = sizes[start : start + width]
        stride = (x1 - x0) / len(chunk)
        for mode in (None, *MODES):
            summary = mode is None
            if summary:
                rect(
                    left - 15,
                    top - 8,
                    end - left + 30,
                    band + step * 3 - 4,
                    "#eef5f6",
                    8,
                )
            else:
                rect(left, top - 4, end - left, 1, "#c6d7dd")
            text(
                left,
                top + 22,
                "All functions" if summary else MODES[mode],
                23,
                INK,
                True,
            )
            text(end, top + 22, "Wins", 17, MUTED, True, "end")
            for i, n in enumerate(chunk):
                label = label_size(n)
                text(
                    x0 + stride * (i + 0.5),
                    top + 22,
                    label,
                    min(17, int(stride / (0.72 * len(label)))),
                    MUTED,
                    True,
                    "middle",
                )
            y = top + 35
            labels = (
                [(m, None) for m in MODES]
                if summary
                else [(mode, f) for f in functions]
            )
            for m, f in labels:
                label = MODES[m] if summary else short(f, int((x0 - left - 9) / 10.9))
                text(left, y + 23, label, 18, INK, summary, "start", not summary)
                wins = total = 0
                for i, n in enumerate(chunk):
                    selected = groups[m, f, n]
                    x = x0 + stride * i
                    if not selected:
                        text(x + stride / 2, y + 23, "—", 18, MUTED, False, "middle")
                        continue
                    count = sum(row["outcome"] == "win" for row in selected)
                    total += len(selected)
                    wins += count
                    ratio = median(float(row["speedup"]) for row in selected)
                    color, fg = colors(ratio)
                    detail = f"{label} · {n:,} elements · {ratio:.4f}× · {count}/{len(selected)} wins"
                    selector = (
                        'data-matched="yes"' if summary else f'data-fn="{escape(f)}"'
                    )
                    out.append(
                        f'<g data-mode="{m}" data-size="{n}" {selector}><title>{escape(detail)}</title>'
                    )
                    rect(x + 2, y, stride - 4, step - 4, color, 4)
                    value = speed_label(ratio)
                    text(
                        x + stride / 2,
                        y + 24,
                        value,
                        min(19, int((stride - 6) / (0.69 * len(value)))),
                        fg,
                        True,
                        "middle",
                    )
                    out.append("</g>")
                text(
                    end,
                    y + 23,
                    f"{wins} / {total}" if total else "—",
                    17,
                    INK,
                    True,
                    "end",
                )
                y += step
            top += band + len(labels) * step
    rect(left, top - 5, end - left, 1, "#c6d7dd")
    text(
        left,
        top + 22,
        "Cells show median speedup across alignments. The top panel pools only cases measured in all three modes.",
        17,
        MUTED,
    )
    pairs = {r["pairs"] for r in rows}
    gate = "5/6 of pairs"
    if len(pairs) == 1:
        n = pairs.pop()
        gate = f"{(5 * n + 5) // 6} of {n} pairs"
    text(
        left,
        top + 48,
        f"Wins count individual nonempty cases at ≥1.10× with faster batches in at least {gate}. A dash indicates missing data.",
        17,
        MUTED,
    )
    note = (
        "A case combines one function, array length and source/destination alignment."
    )
    if any("i" in label_size(n) for n in sizes):
        note += "    Ki = 1,024.    Mi = 1,048,576."
    text(left, top + 74, note, 16, MUTED)
    out.append("</svg>")
    return "\n".join(out)


PAGE = Template("""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SIMD Bridge | $title</title>
<style>
*{box-sizing:border-box} body{margin:0;background:#f4f8fa;color:#122e3a;font:16px/1.48 system-ui,sans-serif}
main{background:white;margin:auto;max-width:1512px} figure{overflow:auto;margin:0}
svg{width:100%;height:auto;display:block;min-width:1080px}g[data-mode]{cursor:pointer}
g[data-mode]:hover rect,g.selected rect{stroke:#122e3a;stroke-width:3}
section{padding:1.5em 2.65% 3em;border-top:1px solid #c6d7dd}
h1{margin:0;font-size:1.65em}p{margin:.35em 0 1em;color:#425e6a}
form{display:flex;flex-wrap:wrap;align-items:end;gap:.75em;margin:1.5em 0}
label{font-weight:600;font-size:.92em;flex:1}select,button{font:inherit;cursor:pointer;color:inherit}
select,button[type=reset]{display:block;padding:.52em;margin-top:.4em;min-width:8em;
border-radius:5px;border:1px solid #849da7;background:white;width:100%;max-width:25em}
button[type=reset]{background:#075f5b;color:white;font-size:.92em;width:auto;font-weight:600}
output{display:block;font-weight:600;margin-bottom:1em}.table{overflow:auto;max-height:74vh}
table{border-collapse:collapse;font-size:.92em;font-variant-numeric:tabular-nums;width:100%}
th,td{text-align:left;white-space:nowrap;padding:.55em .75em}td{border-bottom:1px solid #e6eef0}
th{background:#122e3a;color:white;position:sticky;top:0}th button{padding:0;border:0;background:inherit}
th button::after{content:" ↕"}th[aria-sort=ascending] button::after{content:" ↑"}
th[aria-sort=descending] button::after{content:" ↓"}tr:hover{background:#eef5f6}
:is(th,td):is(:nth-child(2),:nth-child(5),:nth-child(6)){text-align:right}td:nth-child(5){font-weight:bold}
@media print{figure,.table{max-height:none;overflow:visible}form{display:none}svg{min-width:0}}
</style>
<main><figure>$chart</figure><section id="details"><h1>Individual measurements</h1>
<p>Select a chart cell or filter the table. Click a column heading to sort. Offsets give the source and destination addresses modulo 64 in bytes.
Speedup divides native Rust time by kernel time. Paired wins count faster batches.</p>
<form>$filters<button type="reset">Clear filters</button></form>
<output aria-live="polite"></output><div class="table">
<table><thead><tr>$headings</tr></thead><tbody>$table</tbody></table></div></section></main>
<script>
const form=document.querySelector("form"), filters=[...form.querySelectorAll("select")];
const rows=[...document.querySelectorAll("tbody tr")], cells=[...document.querySelectorAll("g[data-mode]")];
function refresh(){
  const active=filters.filter(s=>s.value);
  let count=0,wins=0;
  for (const row of rows) {
    row.hidden=active.some(s=>row.dataset[s.name]!==s.value);
    if(!row.hidden) {count++; if(row.dataset.outcome==="win") wins++;}
  }
  for(const g of cells) g.classList.toggle("selected",active.length===Object.keys(g.dataset).length&&active.every(s=>g.dataset[s.name]===s.value));
  document.querySelector("output").textContent=count+" of "+rows.length+" measurements shown · "+wins+" wins";
  document.querySelector(".table").scrollTop=0;
}
for(const cell of cells) cell.addEventListener("click",()=>{
  for(const s of filters) s.value=cell.dataset[s.name]||"";
  refresh(); document.querySelector("#details").scrollIntoView();
});
form.addEventListener("change",refresh);
form.addEventListener("reset",()=>requestAnimationFrame(refresh));
const collator=new Intl.Collator("en",{numeric:true});
const headings=document.querySelectorAll("th");
headings.forEach((column,i)=>column.querySelector("button").addEventListener("click",()=>{
  const order=column.getAttribute("aria-sort")==="ascending"?-1:1;
  for(const other of headings) other.removeAttribute("aria-sort");
  column.setAttribute("aria-sort",order===1?"ascending":"descending");
  rows.sort((a,b)=>order*([1,4,5].includes(i)? Number(a.cells[i].dataset.num)-Number(b.cells[i].dataset.num):
    collator.compare(a.cells[i].textContent,b.cells[i].textContent)));
  const tbody=document.querySelector("tbody");
  for(const row of rows) tbody.appendChild(row);
  refresh();
}));
refresh();
</script></html>""")


def webpage(rows, svg, modes=MODES, title="Compact kernel comparison"):
    fields = {
        "fn": "Function",
        "size": "Elements",
        "layout": "Offsets",
        "mode": "Mode",
        "outcome": "Outcome",
        "matched": "All modes measured",
    }
    headings = [
        "Function",
        "Elements",
        "Offsets",
        "Mode",
        "Speedup",
        "Paired wins",
        "Outcome",
        "Evidence",
    ]
    options = defaultdict(set)
    table = []
    for row in rows:
        label = row["function"]
        elements = row["elements"]
        speed = row["speedup"]
        mode = row["mode"]
        layout = f"{row['src_mod64']}:{row['dst_mod64']}"
        data = dict(
            fn=label,
            size=str(elements),
            layout=layout,
            mode=mode,
            outcome=row["outcome"],
            matched="yes" if row["matched"] else "no",
        )
        for k, v in data.items():
            options[k].add(v)
        attrs = " ".join(f'data-{key}="{escape(value)}"' for key, value in data.items())
        color, fg = colors(float(speed))
        table.append(
            f'<tr {attrs}><td><code>{escape(label)}</code></td><td data-num="{elements}">{elements:,}</td>'
            f"<td>{escape(layout)}</td><td>{escape(modes[mode])}</td>"
            f'<td data-num="{escape(speed)}" style="background:{color};color:{fg}">{escape(speed)}×</td>'
            f'<td data-num="{row["wins"] / row["pairs"]}">{row["wins"]} / {row["pairs"]}</td>'
            f"<td>{escape(row['outcome'])}</td><td>{escape(row['evidence'])}</td></tr>"
        )
    filters = []
    for key, field in fields.items():
        filters.append(
            f'<label>{field}<select name="{key}"><option value="">All</option>'
        )
        for value in sorted(options[key], key=int if key == "size" else str):
            name = modes[value] if key == "mode" else value
            filters.append(f'<option value="{escape(value)}">{escape(name)}</option>')
        filters.append("</select></label>")
    return PAGE.substitute(
        title=escape(title),
        chart=svg,
        filters="".join(filters),
        table="\n".join(table),
        headings="".join(f"<th><button>{h}</button></th>" for h in headings),
    )


def render(directory):
    rows, meta = load(directory)
    svg = draw(rows, meta)
    (directory / "comparison.svg").write_text(svg + "\n", encoding="utf-8")
    (directory / "comparison.html").write_text(
        webpage(rows, svg) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    try:
        render(parser.parse_args().directory)
    except (OSError, ValueError) as error:
        parser.error(str(error))
