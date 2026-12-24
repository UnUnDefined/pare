"""Visual 4: how much of the running code is explained by proofs, and what happened when the proofs were attacked."""
from . import metrics as M
from . import patterns
from .canvas import Canvas, fit
from .theme import COLUMN, RAIL, RIGHT

BARS, SPAN = 372, 480


def parts(s):
    """The pieces of a bar. What rests on one weak claim is kept apart."""
    weak = max(0., s["explained"] - s["firm"])
    some = s["fast"] + s["pieces"]
    return [("firm", s["firm"]), ("one case", weak), ("fast paths and pieces", some), ("not explained", max(0., 100 - s["explained"] - some))]


def coverage(c, m):
    cov = m["coverage"]
    c.tab(COLUMN, 46, "explained")
    x = COLUMN + 84
    for name, kind in (("proved, firm", "ink-accent"), ("rests on one case", "ink-pale"), ("fast paths and pieces", "hatch-second"), ("not explained", "hatch")):
        c.rect(x, 37, 18, 10, c.fill(kind))
        x = c.text(x + 24, 46, name, 10.5, "dim") + 18
    c.text(932, 66, "firm", 10.5, "accent", "end")
    c.text(RIGHT, 66, "with one case", 10.5, "faint", "end")
    shown = cov["splits"]
    M.need(len(shown) <= 8, f"{len(shown)} splits, but only 8 fit into the soundness picture")
    step = min(27., 116 / len(shown))
    h = min(14., step - 5)
    for i, s in enumerate(shown):
        y = 84 + i * step
        right = c.text(COLUMN, y + 4, fit(s["name"], 58, 12), 12, "ink")
        if s.get("blind"):
            c.text(right + 6, y + 4, "blind"[:int((BARS - right - 10) / 5.7)], 9.5, "second")
        patterns.track(c, BARS, y - h / 2, SPAN, h)
        x = float(BARS)
        for (_, v), kind in zip(parts(s)[:3], ("ink-accent", "ink-pale", "hatch-second")):
            w = SPAN * v / 100
            if w > .3:
                c.add(f'<g transform="translate({x:.2f} {y - h / 2:.2f})"><rect width="{max(.3, w - 1.5):.2f}" height="{h:.2f}" fill="{c.fill(kind)}"/></g>')
            x += w
        edge = BARS + SPAN * s["firm"] / 100
        c.rect(edge - 3.5, y - h / 2, 2.5, h, "accent")
        c.text(932, y + 4, M.percent(s["firm"]), 12.5, "accent", "end", 600)
        c.text(RIGHT, y + 4, M.percent(s["explained"]), 12, "dim", "end")
    return 84 + len(shown) * step


def checks(c, m, y):
    items = m["soundness"]["checks"]
    M.need(len(items) <= 6, f"{len(items)} checks, but only 6 fit into the soundness picture")
    step = (RIGHT - COLUMN + 22) / len(items)
    for i, x in enumerate(items):
        left = COLUMN + i * step
        fine = x["value"] == 0
        c.text(left, y, fit(x["name"].upper(), step - 20, 10), 10, "faint")
        size = 17
        right = c.stamp(left, y + 27, M.count(x["value"]), size, "accent" if fine else "bad")
        if x.get("of") is not None:
            c.text(right + 7, y + 27, f"/ {M.total(x)}", 13, "ink")
        below = c.prose(left, y + 48, x["what"], step - 16, 11, "ink" if fine else "bad", 1.3, lines=2)
        c.prose(left, below + 1.7, x.get("note", ""), step - 20, 9.8, "faint", 1.4, lines=3)


def refuted(c, m, y):
    """A false claim, on red hatching"""
    r = m["soundness"]["refuted"]
    h = 74
    patterns.track(c, COLUMN, y, RIGHT - COLUMN, h, "hatch-bad")
    c.rect(COLUMN, y, 2.5, h, "bad")
    c.rect(COLUMN + 14, y + 9, 520, h - 18, "ground")
    c.text(COLUMN + 24, y + 26, fit(r["code"], 500, 12), 12, "head")
    c.text(COLUMN + 24, y + 42, fit(f"claim: {r['claim']}.", 500, 10.5), 10.5, "dim", italic=True)
    c.text(COLUMN + 24, y + 57, fit(r["counterexample"], 500, 10.5), 10.5, "bad")
    c.rect(COLUMN + 548, y + 9, RIGHT - COLUMN - 562, h - 18, "ground")
    right = c.stamp(COLUMN + 558, y + 27, "refuted", 13, "bad")
    c.text(right + 9, y + 28, "×", 17, "bad", weight=700)
    c.prose(COLUMN + 558, y + 43, r["status"], RIGHT - COLUMN - 576, 9.8, "dim", 1.35, lines=2)


def draw(m, theme, uid="sound"):
    cov, s = m["coverage"], m["soundness"]
    c = Canvas(1100, 440, theme, "Caught before codegen: what is proved, and how the proofs were attacked",
               ". ".join(f"{x['name']}: {M.percent(x['firm'])} firm, {M.percent(x['explained'])} explained" for x in cov["splits"]) + ". "
               + ". ".join(f"{x['name']}: {M.count(x['value'])}{' of ' + M.total(x) if M.total(x) else ''} {x['what']}" for x in s["checks"]) + ".", uid)
    c.head(RAIL, 50, "Caught before")
    c.head(RAIL, 71, "codegen")
    blind = [x for x in cov["splits"] if x.get("blind")]
    y = 104
    if blind:
        x = blind[-1]
        right = c.stamp(RAIL, y, M.percent(x["firm"]), 15)
        c.text(right + 9, y, f"on {x['name']}", 12, "dim")
        y = c.prose(RAIL, y + 21, f"of the instructions in {x['workloads']} programs that nobody had looked at are explained by a firm proof.", 206)
    y = c.prose(RAIL, y + 12, "explained does not mean faster. it means that a law for the code is proved.", 206)
    bad = [x for x in s["checks"] if x["value"]]
    if bad:
        y = c.prose(RAIL, y + 12, " ".join(f"{x['name']}: {M.count(x['value'])} {x['what']}." for x in bad), 206, fill="bad")
    c.prose(RAIL, max(y + 12, 372), cov["unit"] + ".", 206, 10.5, "faint", 1.45)
    end = coverage(c, m)
    c.rule(end, COLUMN)
    checks(c, m, max(end + 24, 206))
    c.tab(COLUMN, 332, "a false claim, stopped")
    refuted(c, m, 350)
    return c.svg()
