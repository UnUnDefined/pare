"""Visual 5: the same two programs, linked again and again in random order. Every dot is one measured link order."""
import statistics

from . import metrics as M
from .canvas import Canvas, fit
from .theme import COLUMN, RAIL, RIGHT

LEFT, WIDE = 424, 510  # where the lanes start and how wide they are


def mean(v):
    return statistics.geometric_mean(v)


def scale(lanes):
    """The range of all dots, against the mean of the baseline, in steps of 5%"""
    low = min(min(v[k]) / mean(v["base_ms"]) for v in lanes for k in ("base_ms", "pare_ms"))
    high = max(max(v[k]) / mean(v["base_ms"]) for v in lanes for k in ("base_ms", "pare_ms"))
    return int(low * 20) / 20, -int(-high * 20) / 20 + (.05 if high * 20 % 1 else 0)


def lane(c, v, y, at):
    base = mean(v["base_ms"])
    lo, hi = v["interval"]
    tone = "accent" if hi < 1 else "bad" if lo > 1 else "ink"
    c.text(COLUMN, y + 4, fit(v["name"], LEFT - COLUMN - 12, 12), 12, "ink")
    c.line(LEFT, y, LEFT + WIDE, y, "rule")
    for key, side in (("base_ms", -1), ("pare_ms", 1)):
        # a dot moves away from the line only if it would cover the one before it
        row, last = 0, -9.
        for x in sorted(at(t / base) for t in v[key]):
            row = (row + 1) % 3 if x - last < 4 else 0
            last = x
            yy = y + side * (4.2 + row * 3.1)
            if side < 0:
                c.circle(x, yy, 1.7, stroke="dim", width=.9)
            else:
                c.circle(x, yy, 3.1, "accent", opacity=.16)
                c.circle(x, yy, 1.7, "accent")
    a, b, m = at(lo), at(hi), at(v["ratio"])
    d = f"M{a:.2f} {y + 5:g}V{y - 5:g}M{b:.2f} {y + 5:g}V{y - 5:g}M{a:.2f} {y:g}H{b:.2f}"
    c.path(d, stroke="ground", width=4.5)
    c.path(d, stroke="head", width=1.5)
    flare = f"M{m:.2f} {y - 16:g}L{m + 1.9:.2f} {y:g}L{m:.2f} {y + 17:g}L{m - 1.9:.2f} {y:g}Z"
    c.path(flare, "ground", "ground", 4)
    c.path(flare, tone)
    word = "faster" if hi < 1 else "slower" if lo > 1 else "the same"
    c.text(LEFT + WIDE + 14, y + 4, M.times(v["ratio"]), 12, tone, weight=600)
    c.text(RIGHT, y + 4, word, 11, tone if tone != "ink" else "dim", "end")


def draw(m, theme, uid="order"):
    d = m["layout"]
    lanes = d["lanes"]
    shown, rest = M.pick(lanes, 7)
    c = Canvas(1100, 380, theme, "No layout luck: times over random link orders",
               ". ".join(f"{v['name']}: {v['ratio']:.3f} of the baseline, 95% interval {v['interval'][0]:.3f} to {v['interval'][1]:.3f}, {len(v['pare_ms'])} orders" for v in lanes) + ".", uid)
    swing = [M.spread(v, "base_ms") for v in lanes]
    orders = [len(v["pare_ms"]) for v in lanes]
    c.head(RAIL, 50, "No layout luck")
    right = c.stamp(RAIL, 80, f"{min(swing) * 100:.0f}% to {max(swing) * 100:.0f}%", 15)
    c.text(right + 9, 80, "swing", 12, "dim")
    y = c.prose(RAIL, 101, f"is what the order of the functions in the file does to the time of one and the same program on this {m['meta']['cpu'].split()[-1]}.", 206)
    y = c.prose(RAIL, y + 12, f"so every program is linked in {min(orders)} to {max(orders)} random orders, and only the mean over them counts.", 206)
    c.prose(RAIL, y + 12, d["method"], 206, 10.5, "faint")
    c.circle(RAIL + 4, 318, 1.9, stroke="dim", width=.9)
    c.text(RAIL + 16, 322, f"{M.baseline(m)}, one link order", 10.5, "dim")
    c.circle(RAIL + 4, 334, 3.3, "accent", opacity=.16)
    c.circle(RAIL + 4, 334, 1.9, "accent")
    c.text(RAIL + 16, 338, f"{m['meta']['product']}, one link order", 10.5, "dim")
    c.path(f"M{RAIL} 350H{RAIL + 9}M{RAIL} 347V353M{RAIL + 9} 347V353", stroke="head", width=1.5)
    c.text(RAIL + 16, 354, "mean, 95% interval", 10.5, "dim")

    c.tab(COLUMN, 46, "link orders")
    c.text(LEFT, 46, fit(d["arm"], 400, 10.5), 10.5, "faint")
    c.text(RIGHT, 46, "mean", 10.5, "faint", "end")
    low, high = scale(shown)
    at = lambda r: LEFT + WIDE * (r - low) / (high - low)  # noqa: E731
    top, step = 88, 252 / max(1, len(shown))
    bottom = top + step * (len(shown) - 1) + 18
    ticks = round((high - low) / .05)
    for i in range(ticks + 1):
        r = low + .05 * i
        one = abs(r - 1) < 1e-6
        if ticks > 10 and i % 2 and not one:
            continue
        c.path(f"M{at(r):.2f} {top - 20}V{bottom:.2f}", stroke="dim" if one else "rule", stroke_dasharray=None if one else "1 3")
        c.text(at(r), bottom + 13, f"{r:.2f}", 10, "ink" if one else "faint", "middle")
    for i, v in enumerate(shown):
        lane(c, v, top + i * step, at)
    if rest:
        c.text(COLUMN, 371, fit("not drawn: " + ", ".join(f"{v['name']} {M.times(v['ratio'])}" for v in rest), RIGHT - COLUMN, 10), 10, "faint")
    return c.svg()
