#!/usr/bin/env python3
"""The tables of docs/wave_d09_thinlto_layout_report.md, from the results in target/pare-thinlto. `prev -> newest (multiplier)` everywhere.

    python3 -B tools/pare_thinlto/report.py [compile] [coverage] [blocked] [instructions] [clock] [tests] [layout]
"""
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
from pare_thinlto import adaptive_layout as al, layout_study as study, thinlto_harness as h  # noqa: E402

MODES = ("off", "thin100", "thin300")
NAMES = {"off": "no LTO", "thin100": "ThinLTO, limit 100", "thin300": "ThinLTO, limit 300"}
TOP = 10


def step(a, b, digits=1, unit=""):
    return f"{a:,.{digits}f}{unit} -> {b:,.{digits}f}{unit} ({b / a:.3f}x)" if a else f"{a:.{digits}f}{unit} -> {b:.{digits}f}{unit}"


def table(head, rows):
    print("\n| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(map(str, r)) + " |")


def data():
    return {m: h.results(m) for m in MODES}


def blocked_most(d):
    """The Train workloads with the largest share that needs a call into another crate, without LTO."""
    if "cover" not in d["off"]:
        raise SystemExit("no results yet: thinlto_harness.py cover off")
    w = d["off"]["cover"]["workloads"]
    return sorted(w, key=lambda n: -w[n]["stopped"]["touched"].get("other crate", 0))[:TOP]


def compile_(d):
    rows = []
    for m in MODES:
        r = d[m]
        if missing := [x for x in ("build native", "build survey", "survey is native") if x not in r or "build native" not in d["off"]]:
            print(f"{NAMES[m]}: no {', '.join(missing)} yet")
            continue
        n = r["build native"]
        rows.append([NAMES[m], step(d["off"]["build native"]["cpu"], n["cpu"]), step(n["cpu"], r["build survey"]["cpu"]), step(n["cpu"], r["build pare"]["cpu"]) if "build pare" in r else "",
                     step(d["off"]["build native"]["text"] / 1e3, n["text"] / 1e3, 0), step(n["text"] / 1e3, r["build pare"]["text"] / 1e3, 0) if "build pare" in r else "", r["survey is native"]])
    table(["Mode", "native, CPU s, against no LTO", "with contracts written", "with the plan applied", "native .text, kB, against no LTO", ".text with Pare", "contract build has native's code"], rows)


def compile_rounds(_):
    """The rounds of `thinlto_harness.py compile`: the best of each build and, in brackets, the median and the worst. The same build takes up to 1.8 times as long if
    the processor is in its slow state, also on a quiet machine, so neither the best nor the median alone says enough."""
    rows = json.loads((h.BASE / "compile.json").read_text())
    rounds = sorted({k.split()[0] for k in rows})
    for k, r in sorted(rows.items(), key=lambda x: (x[0].split()[1:], x[0])):
        print(k, r["cpu"], "CPU s, pace", r["pace"])
    get = lambda m, a, what="cpu": [rows[f"{n} {m} {a}"][what] for n in rounds]  # noqa: E731
    against = lambda x, y: step(min(x), min(y)) + f" [{statistics.median(x):.1f} -> {statistics.median(y):.1f}, {max(y):.1f}]"  # noqa: E731
    table([f"CPU seconds, best of {len(rounds)} [median, worst]", "native, against no LTO", "native -> with contracts written", "native -> with the plan applied", "native, wall seconds"],
          [[NAMES[m], against(get("off", "native"), get(m, "native")), against(get(m, "native"), get(m, "survey")), against(get(m, "native"), get(m, "pare")), f"{min(get(m, 'native', 'wall')):.1f}"] for m in MODES])


def coverage(d):
    keys, have = ("whole", "explained", "firm"), [m for m in MODES if "cover" in d[m]]
    of = lambda m, ws, k: statistics.fmean(d[m]["cover"]["workloads"][w][k] for w in ws)  # noqa: E731
    top, everything = blocked_most(d), list(d["off"]["cover"]["workloads"])
    for k in keys:
        rows = [[w, *(step(of("off", [w], k), of(m, [w], k)) for m in have[1:])] for w in top]
        rows += [[f"**mean of these {TOP}**", *(step(of("off", top, k), of(m, top, k), 2) for m in have[1:])], ["**mean of all 25**", *(step(of("off", everything, k), of(m, everything, k), 2) for m in have[1:])]]
        table([f"{k}, % of instructions", *(f"no LTO -> {NAMES[m]}" for m in have[1:])], rows)


def blocked(d):
    have = [m for m in MODES if "cover" in d[m]]
    for how in ("touched", "alone", "callee"):
        sums = {m: {} for m in have}
        for m in have:
            for r in d[m]["cover"]["workloads"].values():
                for k, v in r["stopped"][how].items():
                    sums[m][k] = sums[m].get(k, 0) + v / len(d[m]["cover"]["workloads"])
        kinds = sorted({k for s in sums.values() for k in s}, key=lambda k: -sums["off"].get(k, 0))
        table([f"{how}, mean % of 25", *(NAMES[m] for m in have)], [[k, *(f"{sums[m].get(k, 0):.2f}" for m in have)] for k in kinds])
    table(["other crate, touched / alone", *(NAMES[m] for m in have)],
          [[w, *(" / ".join(f"{d[m]['cover']['workloads'][w]['stopped'][x].get('other crate', 0):.1f}" for x in ("touched", "alone")) for m in have)] for w in blocked_most(d)])


def instructions(d):
    have, geo = [m for m in MODES if "count" in d[m]], statistics.geometric_mean
    of = lambda m, w, a: d[m]["count"]["workloads"][w][a]  # noqa: E731
    everything, top = list(d["off"]["count"]["workloads"]), blocked_most(d)
    for a in ("pare", "placebo"):
        table([f"{a} against native of the same mode, instructions", *(NAMES[m] for m in have)],
              [[w, *(f"{of(m, w, a) / of(m, w, 'native'):.3f}x" for m in have)] for w in top] + [[f"**geometric mean, {n}**", *(f"{geo(of(m, w, a) / of(m, w, 'native') for w in ws):.4f}x" for m in have)] for n, ws in (("these 10", top), ("all 25", everything))])
    table(["native against native without LTO, instructions", *(NAMES[m] for m in have[1:])],
          [[w, *(step(of("off", w, "native") / 1e6, of(m, w, "native") / 1e6, 2, " M") for m in have[1:])] for w in top] + [[f"**geometric mean, {n}**", *(f"{geo(of(m, w, 'native') / of('off', w, 'native') for w in ws):.4f}x" for m in have[1:])] for n, ws in (("these 10", top), ("all 25", everything))])
    for m in have:
        print(m, "wrong results:", [w for w in everything if d[m]["count"]["workloads"][w]["wrong"]], json.dumps(d[m]["count"]["kernels"]), json.dumps(d[m]["count"]["hints"]), json.dumps(d[m].get("plan")))


def clock(d):
    rows = json.loads((h.BASE / "clock.json").read_text())
    show = lambda r, a: f"{r['ratio'][a]['mean']:.3f}x ±{r['ratio'][a]['half_width']:.3f}"  # noqa: E731
    top = blocked_most(d)
    for title, names in (("the most blocked", [w for w in top if w in rows]), ("where Pare changes something", [w for w in rows if w not in top])):
        if names:
            table([f"time, {title}", *(f"Pare / native, {NAMES[m]}" for m in MODES), *(f"native, no LTO -> {NAMES[m]}" for m in MODES[1:]), "orders", "pace"],
                  [[w, *(show(rows[w], f"{m} pare") for m in MODES), *(step(rows[w]["ns"]["off native"] / 1e6, rows[w]["ns"][f"{m} native"] / 1e6, 3, " ms") + f" ±{rows[w]['ratio'][f'{m} native']['half_width']:.3f}" for m in MODES[1:]),
                    f"{rows[w]['orders']}{'' if rows[w]['converged'] else ', not converged'}", rows[w]["clock"]["pace"]] for w in names]
                  + [["**geometric mean**", *(f"{statistics.geometric_mean(rows[w]['ratio'][f'{m} pare']['mean'] for w in names):.4f}x" for m in MODES),
                      *(f"{statistics.geometric_mean(rows[w]['ratio'][f'{m} native']['mean'] for w in names):.4f}x" for m in MODES[1:]), "", ""]])


def tests(d):
    d = {m: {k[6:]: r for k, r in d[m].items() if k.startswith("tests ")} for m in MODES}
    crates = sorted({c for m in MODES for c in d[m]})
    say = lambda r: "" if r is None else (r["error"].strip() or "failed without a message").splitlines()[0][:60] if "error" in r else f"{r['passed']} pass, {'same' if r['same'] else 'DIFFERENT'}, {r['hints']} hints, {sum(r['lowered'].values())} kernels"  # noqa: E731
    table(["own tests, native against Pare", *(NAMES[m] for m in MODES)], [[c, *(say(d[m].get(c)) for m in MODES)] for c in crates])


def layout(_):
    names, rng = [n for n in (*study.NOISY, *study.CONTROL) if (study.OUT / f"{n}.json").exists()], random.Random(1)
    got = {n: json.loads((study.OUT / f"{n}.json").read_text()) for n in names}
    rows, moved = [], []
    for n in names:
        t = got[n]["times"]
        for a in t:
            s = study.spread(t[a])
            rows.append([n if a == "A" else "", a, f"{s['mean_ms']:.3f}", *(f"{s[k]:.2f}" for k in ("sd", "iqr", "range", "repeatable")), s["orders_1pct"]])
        moved.append([n, *(x for a in ("B", "C") for r in [study.against(t["A"], t[a], rng)] for x in
                           (step(study.spread(t["A"])["mean_ms"], study.spread(t[a])["mean_ms"], 3, " ms") + f" [{r['time_95'][0]:.3f}, {r['time_95'][1]:.3f}]", f"{r['spread']:.2f}x [{r['spread_95'][0]:.2f}, {r['spread_95'][1]:.2f}]"))])
    table(["Workload", "Arm", "mean ms", "sd %", "iqr %", "min to max %", "repeatable sd %", "orders for ±1%"], rows)
    table(["Workload", "time A -> B", "spread B / A", "time A -> C", "spread C / A"], moved)
    table(["Workload", "hottest function", "% of instructions", "place mod 64 explains, % of variance", "chance"], [[n, x["function"][:60], x["share"], x["explains"], x["p"]] for n in names for x in got[n].get("where", ())])
    table(["Workload", "sd % over 16 sizes, addresses random", "repeatable", "sd %, addresses fixed", "repeatable"], [[n, *(f"{got[n]['stack'][k][x]:.2f}" for k in ("random", "fixed") for x in ("sd", "repeatable"))] for n in names if "stack" in got[n]])
    sizes = []
    for split in ("train", "val"):
        text = {a: h.text_size(h.builds.program(study.target(split, a), "workloads")) for a in "ABC"}
        sizes.append([split, *(step(text["A"] / 1e3, text[a] / 1e3, 0, " kB") for a in "BC")])
    table([".text of the whole program", "A -> B", "A -> C"], sizes)


STEPS = {"compile": compile_, "rounds": compile_rounds, "coverage": coverage, "blocked": blocked, "instructions": instructions, "clock": clock, "tests": tests, "layout": layout}

if __name__ == "__main__":
    if set(sys.argv[1:]) - set(STEPS):
        raise SystemExit(f"no such tables: {' '.join(sorted(set(sys.argv[1:]) - set(STEPS)))}. There are {' '.join(STEPS)}")
    for name in sys.argv[1:] or STEPS:
        print(f"\n## {name}")
        STEPS[name](data())
