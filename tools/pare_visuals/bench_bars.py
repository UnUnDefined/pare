"""Visual 2: the time of Pare inside the time of the baseline."""
from . import metrics as M
from . import patterns
from .canvas import Canvas, fit
from .theme import COLUMN, RAIL, RIGHT

TRACK, SPAN, OVER = 428, 250, 1.2  # left edge, width of the baseline's time, and how far the scale goes on
BAR = 12


def place(ratio):
    return TRACK + SPAN * min(ratio, OVER)


def whisker(c, y, interval, tone, r=3.5):
    a, b = place(interval[0]), place(interval[1])
    d = f"M{a:.2f} {y:g}H{b:.2f}M{a:.2f} {y - r:g}V{y + r:g}M{b:.2f} {y - r:g}V{y + r:g}"
    c.path(d, stroke="ground", width=4)
    c.path(d, stroke=tone, width=1.5)


def row(c, y, name, r, pare, base, isa, interval=None):
    """One comparison. `y` is the middle of the bar."""
    words, tone = M.verdict(r)
    c.text(COLUMN, y + 4, fit(name, TRACK - COLUMN - 8, 12), 12, "ink")
    patterns.track(c, TRACK, y - BAR / 2, SPAN, BAR)
    ink = {"accent": "ink-accent", "ink": "ink-pale"}.get(tone, "ink-bad" if tone == "bad" else "ink-dim")
    patterns.bar(c, TRACK, y - BAR / 2, SPAN * min(r["ratio"], OVER), BAR, ink, {"ink": "accent"}.get(tone, tone))
    if interval:
        whisker(c, y - 2 if r.get("link_order") else y, interval, "head")
    if r.get("link_order"):
        whisker(c, y + 3.5, r["link_order"]["interval"], "second", 2.5)
    c.text(744, y + 4, f"{M.times(r['ratio'])} {words}", 12, tone, weight=600 if tone == "accent" else None)
    c.text(924, y + 4, pare, 12, "head", "end")
    c.text(994, y + 4, base, 12, "dim", "end")
    c.text(RIGHT, y + 4, fit(isa, 60, 9.5), 9.5, "faint", "end")


def rail(c, m, rows, micro):
    s = m["speedups"]
    best = rows[0]
    c.head(RAIL, 50, "Shaved down")
    right = c.stamp(RAIL, 80, M.times(best["ratio"]), 15)
    c.text(right + 9, 80, M.verdict(best)[0], 12, "dim")
    y = c.prose(RAIL, 100, f"than {M.baseline_of(m, best)} on unmodified {best['name']}. {best.get('what', '')}.", 206)
    n, all_ = M.changed(m)
    y = c.prose(RAIL, y + 14, f"the empty part of a track is the time that is gone. {n} of {all_} programs change, {all_ - n} do not.", 206)
    if micro:
        top = min(micro, key=lambda x: x["ratio"])
        right = c.stamp(RAIL, y + 22, M.times(top["ratio"]), 15, "second")
        c.text(right + 9, y + 22, "in a test loop", 12, "dim")
        y = c.prose(RAIL, y + 42, f"{top['name']}, {top['size']}. {s.get('micro_note', '')}", 206)
    y = max(y + 14, 372)
    c.line(RAIL, y - 4, RAIL + 22, y - 4, "head", 1.5)
    y = c.prose(RAIL + 30, y, f"95% interval, {s['interval_kind']}", 176, 10.5, "faint")
    if any(r.get("link_order") for r in rows):
        c.line(RAIL, y, RAIL + 22, y, "second", 1.5)
        c.prose(RAIL + 30, y + 4, f"95% interval, {M.orders(rows)}{s['link_order_kind']}. past 1.00: the gain was seen in one build only", 176, 10.5, "faint", lines=5)


def splits(c, m, y):
    """The means of every split, the ones at 1.00 as well"""
    s = m["speedups"]["splits"]
    M.need(len(s) <= 8, f"{len(s)} splits, but only 8 fit under the speed chart")
    step = (RIGHT - COLUMN) / len(s)
    small = 10.5 if step > 150 else 10
    for i, x in enumerate(s):
        left = COLUMN + i * step
        right = c.head(left, y, fit(x["name"], step * .5, 14), 13)
        c.text(right + 8, y, f"{x['workloads']}" + (" blind" if x.get("blind") else ""), 10.5, "second" if x.get("blind") else "faint")
        M.need(len(x["arms"]) <= 3, f"{x['name']}: {len(x['arms'])} arms, but only 3 fit under the speed chart")
        for k, a in enumerate(x["arms"]):
            r = a["ratio"]
            tone = "accent" if r < .98 else "bad" if r > 1.01 else "ink"
            right = c.text(left, y + 19 + 15 * k, M.times(r), 12, tone, weight=600)
            c.text(right + 8, y + 19 + 15 * k, fit(a["name"], step - 46, small), small, "dim")


def draw(m, theme, uid="speed"):
    rows, micro = M.rows(m)
    s = m["speedups"]
    c = Canvas(1100, 540, theme, f"Shaved down: time of {m['meta']['product']} against " + M.baseline(m),
               f"{s['arm']}. " + ". ".join(f"{r['name']} {M.times(r['ratio'])} {M.verdict(r)[0]}" for r in rows) + ".", uid)
    M.need(len(micro) <= 3, f"{len(micro)} test loops, but only 3 fit into the speed chart")
    room = 9 if micro else 12
    shown, rest = M.pick(rows, room)
    rail(c, m, shown, micro)
    right = c.tab(COLUMN, 46, "programs")
    c.text(right + 14, 46, fit(f"{s['arm']}, {m['meta']['cpu']}", 846 - right, 10.5), 10.5, "faint")
    c.text(924, 46, m["meta"]["product"], 12, "accent", "end")
    c.text(994, 46, M.baseline_head(m), 12, "dim", "end")
    y = 80
    for r in shown:
        row(c, y, M.label(m, r), r, M.ms(r["pare_ms"]), M.ms(r["base_ms"]), r["isa"], r.get("interval"))
        y += 26
    even = f"M{TRACK + SPAN + .5} 66V{y - 14}"  # the time of the baseline, not through the words between the charts
    bottom = y - 14
    if rest:
        words = ", ".join(f"{r['name']} {M.times(r['ratio'])}" for r in rest)
        c.text(COLUMN, y + 1, fit(f"also changed: {words}", RIGHT - COLUMN, 10.5), 10.5, "faint")
        y += 14
    if micro:
        y += 22
        right = c.tab(COLUMN, y, "test loops")
        c.text(right + 14, y, fit(s["micro_kind"], 460, 10.5), 10.5, "faint")
        c.text(1060, y, "speed", 10.5, "faint", "end")
        y += 28
        even += f"M{TRACK + SPAN + .5} {y - 11}V{y + 23 * len(micro) - 11}"
        for r in micro:
            row(c, y, f"{r['name'].split(',')[0]} {r['size']}", r, M.short_ns(r["pare_ns"]), M.short_ns(r["base_ns"]), M.rate(r["bytes"], r["pare_ns"]))
            y += 23
        bottom = y - 11
    c.path(even, stroke="rule2", stroke_dasharray="1 3")
    c.text(TRACK + SPAN + 6, bottom, "1.00", 10, "faint")
    c.rule(454, COLUMN)
    splits(c, m, 476)
    return c.svg()
