"""The offline page: the same data as the pictures, to filter, open and click through. One file, nothing is loaded from anywhere."""
import json
from html import escape
from pathlib import Path
from urllib.parse import quote

from . import hero_arch, layout_grain, metrics as M, patterns, proof_wire, soundness_matrix
from .bench_bars import OVER
from .canvas import Canvas
from .theme import MONO, THEMES

HERE = Path(__file__).resolve().parent
FILES = [("pare_hero", "Eviscerate: from a scalar loop to a proved kernel"), ("pare_speedups", "Time of Eviscerate against the plain compiler"),
         ("pare_proof_wire", "A loop, wired to its instructions and its proof"), ("pare_soundness", "What is proved, and how the proofs were attacked"),
         ("pare_layout_ci", "Times over random link orders")]


def tile(theme, name):
    """A pattern as a picture for `background-image`"""
    c = Canvas(1, 1, theme, "", "", "t")
    c.fill(name)
    d = c.defs[name]
    size = [d.split(f'{k}="')[1].split('"')[0] for k in ("width", "height")]
    inner = d.split(">", 1)[1].rsplit("</pattern>", 1)[0]
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{size[0]}" height="{size[1]}">{inner}</svg>'
    return f'url("data:image/svg+xml,{quote(svg, safe=" =:/,.-+()")}")'


def colors():
    out = [f":root{{--mono:{MONO}}}"]
    for name, t in THEMES.items():
        own = "".join(f"--{k}:{v};" for k, v in t.items() if k not in ("name", "hatch"))
        inks = "".join(f"--{k}:{tile(name, k)};" for k in (*patterns.INKS, *patterns.HATCHES))
        out.append(f"html[data-theme={name}]{{color-scheme:{name};{own}{inks}}}")
    return "\n".join(out)


def art(m, theme):
    """The row of engravings alone"""
    c = Canvas(1100, 184, theme, "From a scalar loop to a proved kernel", "Five steps: " + ", ".join(s[1] for s in hero_arch.stages(m)), f"art-{theme}")
    hero_arch.schematic(c, m, 2)
    return c.svg()


def mark(m):
    c = Canvas(200, 52, "dark", m["meta"]["product"], "The name with a cut through it", "mark")
    c.t = {**c.t, "accent": "var(--accent)", "ground": "var(--ground)"}
    right = hero_arch.wordmark(c, 0, 3, 46, m["meta"]["product"])
    body = "".join(c.body)
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {right:.0f} 52" height="52" role="img" aria-label="{escape(m["meta"]["product"])}">{body}</svg>'


def change(r):
    """before -> after (multiplier), the way the reports write it"""
    return f"{r[0]} -> {r[1]} ({r[2]:.3f}x)"


def speed_rows(m):
    s, (rows, micro) = m["speedups"], M.rows(m)
    out = []
    for r in rows:
        word, tone = M.verdict(r)
        a, b = r["instructions"]
        more = [("what", r["what"]), ("time", change((M.ms(r["base_ms"]), M.ms(r["pare_ms"]), r["ratio"]))), ("instructions", change((M.count(a), M.count(b), b / a)))]
        if "interval" in r:
            more.append((f"95% interval, {s['interval_kind']}:", "{:.3f} to {:.3f}".format(*r["interval"])))
        if r.get("link_order"):
            o = r["link_order"]
            more.append((f"95% interval, {M.orders([r])}{s['link_order_kind']}:", "{:.3f} to {:.3f}, mean {:.3f}".format(*o["interval"], o["ratio"])))
        out.append({"name": M.label(m, r), "group": r["split"], "what": r["what"], "ratio": r["ratio"], "speed": M.times(r["ratio"]), "word": word, "tone": tone, "pare": M.ms(r["pare_ms"]),
                    "base": M.ms(r["base_ms"]), "isa": r["isa"], "interval": r.get("interval"), "links": (r.get("link_order") or {}).get("interval"), "more": more})
    for r in micro:
        word, tone = M.verdict(r)
        out.append({"name": f"{r['name'].split(',')[0]} {r['size']}", "group": "test loops", "what": r["name"], "ratio": r["ratio"], "speed": M.times(r["ratio"]), "word": word, "tone": tone,
                    "pare": M.short_ns(r["pare_ns"]), "base": M.short_ns(r["base_ns"]), "isa": r["isa"], "interval": None, "links": None,
                    "more": [("what", f"{r['name']}, {r['size']}, {s['micro_kind']}"), ("time", change((M.short_ns(r["base_ns"]), M.short_ns(r["pare_ns"]), r["ratio"]))),
                             ("speed", f"{M.rate(r['bytes'], r['base_ns'])} -> {M.rate(r['bytes'], r['pare_ns'])}")]})
    return out


def kernels(m):
    out = []
    for k in m["kernels"]:
        v, r = proof_wire.speed(m, k), k["register"]
        out.append({"title": k["title"], "note": k["code_note"], "code": k["code"], "wires": k["wires"], "input": r["input"][:32], "input_label": r["input_label"], "register": r["name"],
                    "lane_bits": r["lane_bits"], "decode": r.get("decode"), "asm": [{**a, "text": " ".join(a["text"].split()), "note": a.get("note", "")} for a in k["asm"]],
                    "speed": f"{M.times(v[0])} {'faster' if v[0] < 1 else 'slower'}" if v else "not timed", "where": v[1] + "." if v else "", "work": proof_wire.work(k),
                    "verdict": f"{k['proof']['verdict']} · {' + '.join(s['name'] for s in k['proof']['solvers'])}", "facts": proof_wire.facts(k), "obligations": k["obligations"],
                    "lane_links": k["lane_links"], "bad_link": k.get("bad_link"), "lane_obligations": k["lane_obligations"]})
    return out


def table(m):
    """The speed rows for a README, in Markdown"""
    out = [f"| Workload | Split | Time, {M.baseline(m)} → {m['meta']['product']} (multiplier) | Speedup | 95% interval |", "|---|---|---|---:|---|"]
    for r in M.rows(m)[0]:
        lo, hi = r.get("interval", (r["ratio"], r["ratio"]))
        out.append(f"| `{M.label(m, r)}` | {r['split']} | `{M.ms(r['base_ms'])} → {M.ms(r['pare_ms'])} ({r['ratio']:.3f}×)` | {M.times(r['ratio'])} {M.verdict(r)[0]} | {lo:.3f} to {hi:.3f} |")
    n, total = M.changed(m)
    out += ["", f"{n} of {total} programs change. {m['speedups']['arm'].capitalize()}. Means: " + "; ".join(
        f"{s['name']} ({s['workloads']}{', blind' if s.get('blind') else ''}) " + ", ".join(f"{a['name']} {M.times(a['ratio'])}" for a in s["arms"]) for s in m["speedups"]["splits"]) + "."]
    if any(M.verdict(r)[0] == "one build" for r in M.rows(m)[0]):
        out[-1] += " \"one build\": random link orders do not confirm the gain."
    return "\n".join(out)


def pictures(folder="docs/assets/preview"):
    return "\n\n".join(f'<picture>\n  <source media="(prefers-color-scheme: dark)" srcset="{folder}/{f}_dark.svg">\n  <source media="(prefers-color-scheme: light)" srcset="{folder}/{f}_light.svg">\n'
                       f'  <img alt="{alt}" src="{folder}/{f}_dark.svg" width="100%">\n</picture>' for f, alt in FILES)


def view(m):
    lanes = sorted(m["layout"]["lanes"], key=lambda v: v["ratio"])
    low, high = layout_grain.scale(lanes)
    ticks = [round(low + .05 * i, 2) for i in range(round((high - low) / .05) + 1)]
    order = [s["name"] for s in m["speedups"]["splits"]]
    groups = lambda items: sorted(dict.fromkeys(x["group"] for x in items), key=lambda g: order.index(g) if g in order else 99)  # noqa: E731
    rows = speed_rows(m)
    plot = []
    for v in lanes:
        base, (a, b) = layout_grain.mean(v["base_ms"]), v["interval"]
        plot.append({"name": v["name"], "group": v["split"], "ratio": v["ratio"], "interval": v["interval"], "speed": M.times(v["ratio"]), "word": "faster" if b < 1 else "slower" if a > 1 else "the same",
                     "tone": "accent" if b < 1 else "bad" if a > 1 else "ink", "dots": [[[round(t / base, 4), M.ms(t)] for t in sorted(v[k])] for k in ("base_ms", "pare_ms")]})
    fills = ("ink-accent", "ink-pale", "hatch-second")
    return {"product": m["meta"]["product"], "baseline": M.baseline_head(m),
            "speed": {"tabs": ["all", *groups(rows)], "over": OVER, "note": "click a row for the details", "rows": rows}, "kernels": kernels(m),
            "coverage": [{"name": s["name"], "workloads": s["workloads"], "blind": bool(s.get("blind")), "firm": M.percent(s["firm"]), "explained": M.percent(s["explained"]),
                          "parts": [{"name": n, "share": round(v, 2), "text": M.percent(v), "fill": f} for (n, v), f in zip(soundness_matrix.parts(s), fills)]} for s in m["coverage"]["splits"]],
            "layout": {"tabs": ["all", *groups(plot)], "low": low, "high": high, "ticks": ticks, "lanes": plot},
            "embed": [{"name": "picture tags", "text": pictures()}, {"name": "markdown table", "text": table(m)}]}


def page(m):
    e, meta, s = escape, m["meta"], m["speedups"]
    best = M.rows(m)[0][0]
    h, model = m["hero"], m["hero"]["model"]
    stamp = lambda t, more="": f'<span class="stamp {more}">{e(t)}</span>'  # noqa: E731
    cov, sound, lay = m["coverage"], m["soundness"], m["layout"]
    blind = [x for x in cov["splits"] if x.get("blind")] or cov["splits"]
    swing = [M.spread(v, "base_ms") for v in lay["lanes"]]
    orders = [len(v["pare_ms"]) for v in lay["lanes"]]
    arms = list(dict.fromkeys(a["name"] for x in s["splits"] for a in x["arms"]))
    cell = lambda x, a: next((f'<td class="{"accent" if y["ratio"] < .98 else "bad" if y["ratio"] > 1.01 else "ink"}">{M.times(y["ratio"])}</td>' for y in x["arms"] if y["name"] == a), '<td class="faint">not run</td>')  # noqa: E731
    means = "".join(f'<tr><td>{e(x["name"])}</td><td class="dim">{x["workloads"]}{" <span class=second>blind</span>" if x.get("blind") else ""}</td>{"".join(cell(x, a) for a in arms)}</tr>' for x in s["splits"])
    checks = "".join(f'<div><span class="faint small">{e(x["name"].upper())}</span><br><span class="stamp big {"" if x["value"] == 0 else "bad"}">{M.count(x["value"])}</span>'
                     f'{" / " + M.total(x) if M.total(x) else ""}<br><span class="{"ink" if x["value"] == 0 else "bad"}">{e(x["what"])}</span><small>{e(x["note"])}</small></div>' for x in sound["checks"])
    r = sound["refuted"]
    data = json.dumps(view(m), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    script = (HERE / "dashboard.js").read_text(encoding="utf-8")
    style = colors() + "\n" + (HERE / "dashboard.css").read_text(encoding="utf-8")
    sources = "".join(f"<dt>{e(k)}</dt><dd>{e(v)}</dd>" for k, v in m["sources"].items())
    return f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(meta["product"])}: what is proved, and what it is worth</title>
<style>
{style}
</style>
</head>
<body>
<header>
<div class="top"><h1>{mark(m)}</h1><div class="tabs" id="theme"><button type="button" data-t="dark">dark</button><button type="button" data-t="light">light</button></div></div>
<p class="claims">an LLVM optimizer powered by {stamp(h["claim"])} for unmodified {e(M.languages(m))}.<br>{stamp(M.solver_names(m))} <span class="dim">+</span> {stamp(f"{model['lines'] // 1000}K-line {model['name']}")} <span class="dim">-&gt;</span> {stamp(M.correct(m))}.</p>
<p class="dim"><span class="accent">{e(meta["status"])}.</span> {e(M.status(m))}</p>
<div class="art"><div class="on-dark">{art(m, "dark")}</div><div class="on-light">{art(m, "light")}</div></div>
</header>

<section>
<div class="rail"><h2>Shaved down</h2>
<p>{stamp(M.times(best["ratio"]), "big")} {M.verdict(best)[0]} than {e(M.baseline_of(m, best))} on unmodified {e(best["name"])}.</p>
<p>the empty part of a track is the time that is gone.</p>
<p>{e(s["arm"])}. {e(meta["cpu"])}.</p></div>
<div><div class="tabs" id="speed-tabs"></div><div id="speeds"></div>
<div class="legend"><span><i></i>95% interval, {e(s["interval_kind"])}</span><span><i class="links"></i>95% interval, {M.orders(s["rows"])}{e(s["link_order_kind"])}</span><span>"one build": other link orders do not confirm the gain</span></div>
<table><thead><tr><th>mean of the split</th><th>programs</th>{"".join(f"<th>{e(a)}</th>" for a in arms)}</tr></thead><tbody>{means}</tbody></table></div>
</section>

<section>
<div class="rail"><h2>Proved before emitted</h2>
<p>{stamp("", "").replace('class="stamp "', 'class="stamp" id="kernel-speed"')} <span id="kernel-where"></span></p>
<p id="kernel-work"></p>
<p>click a lane, a line or an instruction. <span id="kernel-hint"></span></p>
<p class="small faint" id="kernel-note"></p></div>
<div><div class="tabs" id="kernel-tabs"></div>
<div class="wired"><div class="code" id="code"></div><div><svg class="lanes" id="lanes" viewBox="0 0 384 120" role="group" aria-label="byte lanes of the register"></svg><div class="asm" id="asm"></div></div><svg class="wires" id="wires" aria-hidden="true"></svg></div>
<div class="trace"><div><label class="faint" for="typed" id="typed-label"></label><br><input id="typed" maxlength="32" spellcheck="false" autocomplete="off"><pre id="trace" style="margin-top:12px;white-space:pre-wrap"></pre></div>
<div>{stamp("", "").replace('class="stamp "', 'class="stamp" id="verdict"')}<div class="facts" id="facts"></div><p class="faint" style="margin:16px 0 0">what the solvers were asked</p><ul id="obligations"></ul></div></div></div>
</section>

<section>
<div class="rail"><h2>Caught before codegen</h2>
<p>{stamp(M.percent(blind[-1]["firm"]), "big")} on {e(blind[-1]["name"])}</p>
<p>of the instructions in {blind[-1]["workloads"]} programs are explained by a firm proof. explained does not mean faster.</p>
<p class="small faint">{e(cov["unit"])}.</p></div>
<div><div class="cov small"><span></span><div class="legend" style="margin:0"><span><i class="swatch" style="background-image:var(--ink-accent)"></i>proved, firm</span><span><i class="swatch" style="background-image:var(--ink-pale)"></i>rests on one case</span><span><i class="swatch" style="background-image:var(--hatch-second)"></i>fast paths and pieces</span><span><i class="swatch" style="background-image:var(--hatch)"></i>not explained</span></div><span class="accent">firm</span><span class="faint">+ one</span></div>
<div id="coverage"></div><div class="checks">{checks}</div>
<div class="no"><div>{stamp("refuted", "bad")} <span class="bad">×</span> <span class="dim">{e(r["status"])}</span><br>{e(r["code"])}<br><i class="dim">claim: {e(r["claim"])}.</i><br><span class="bad">{e(r["counterexample"])}</span></div></div></div>
</section>

<section>
<div class="rail"><h2>No layout luck</h2>
<p>{stamp(f"{min(swing) * 100:.0f}% to {max(swing) * 100:.0f}%", "big")}</p>
<p>is what the order of the functions in the file does to the time of one and the same program.</p>
<p>so every program is linked in {min(orders)} to {max(orders)} random orders, and only the mean over them counts.</p>
<p class="small faint">{e(lay["arm"])}. {e(lay["method"])}</p></div>
<div><div class="tabs" id="layout-tabs"></div><svg class="plot" id="plot" viewBox="0 0 862 400" role="img" aria-label="times over random link orders"></svg>
<div class="legend"><span><span class="dim">○</span> {e(M.baseline(m))}, one link order</span><span><span class="accent">●</span> {e(meta["product"])}, one link order</span><span><i></i>mean, 95% interval</span></div></div>
</section>

<section>
<div class="rail"><h2>Put it in a README</h2><p>the pictures follow the theme of the reader.</p></div>
<div><div class="tabs" id="embed-tabs"></div><div class="box"><button type="button" class="copy" id="copy">copy</button><pre id="snippet"></pre></div></div>
</section>

<footer><p>{e(meta["about"])}</p><dl>{sources}</dl></footer>
<script type="application/json" id="view">{data}</script>
<script>
{script}
</script>
</body>
</html>
"""
