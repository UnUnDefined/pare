"""Visual 1: the name, the claims, and the way from a scalar loop to a proved kernel."""
from . import metrics as M
from . import patterns
from .canvas import Canvas, TIGHT, width

# The letters of the name on a grid 10 high. They are drawn, so the name looks the same without any font.
LETTERS = {
    "P": ("M0 0H5.2L6.6 1.4V5.2L5.2 6.6H2.3V10H0ZM2.3 1.9V4.7H4.3V1.9Z", 6.6),
    "A": ("M0 10V1.4L1.4 0H5.2L6.6 1.4V10H4.3V7H2.3V10ZM2.3 1.9V5.1H4.3V1.9Z", 6.6),
    "R": ("M0 0H5.2L6.6 1.4V4.9L5.6 5.9L6.6 6.9V10H4.3V7.2L3.7 6.6H2.3V10H0ZM2.3 1.9V4.7H4.3V1.9Z", 6.6),
    "E": ("M0 0H6V2H2.3V3.9H5.3V5.9H2.3V8H6V10H0Z", 6.0),
    "V": ("M0 0H2.3L3.4 7.1L4.5 0H6.8L4.7 10H2.1Z", 6.8),
    "I": ("M0 0H2.5V10H0Z", 2.5),
    "S": ("M1.4 0H6.4V2H2.3V3.9H5.0L6.4 5.3V8.6L5.0 10H0V8H4.1V5.9H1.4L0 4.5V1.4Z", 6.4),
    "C": ("M1.4 0H6.2V2H2.3V8H6.2V10H1.4L0 8.6V1.4Z", 6.2),
    "T": ("M0 0H6.4V2H4.35V10H2.05V2H0Z", 6.4),
}


def wordmark(c, x, y, h, name="EVISCERATE"):
    """A block with a slice taken off its corner, then the product name with a cut through it. Returns the right edge."""
    s, a = h / 10, c.color("accent")
    c.add(f'<g transform="translate({x:g} {y:g}) scale({s:g})" fill="{a}"><path d="M0 0H4.6L0 6.4Z"/><path d="M6.2 0H8.4V10H0V8.6Z"/></g>')
    left, w, gap = x + 11 * s, 0.0, 1.15 * s
    text = name.upper()
    if all(ch in LETTERS for ch in text):
        for ch in text:
            path_d, gw = LETTERS[ch]
            c.add(f'<path d="{path_d}" transform="translate({left + w:g} {y:g}) scale({s:g})" fill="{a}" fill-rule="evenodd"/>')
            w += gw * s + gap
        w -= gap
    else:
        right = c.head(left, y + h * .84, text, h * 1.05, tone="accent")
        w = right - left
    c.path(f"M{left - 3:g} {y + h * .78:g}L{left + w + 3:g} {y + h * .45:g}", stroke="ground", width=h * .045)
    return left + w


def claims(c, m, x, y, size=14.5):
    """The sentence with the stamps. Two lines."""
    h = m["hero"]
    c.spans(x, y, [("an LLVM optimizer powered by ", "ink"), (h["claim"], "stamp"), (f" for unmodified {M.languages(m)}.", "ink")], size)
    model = h["model"]
    c.spans(x, y + size * 1.9, [(M.solver_names(m), "stamp"), (" + ", "dim"), (f"{model['lines'] // 1000}K-line {model['name']}", "stamp"),
                                (" -> ", "dim"), (M.correct(m), "stamp"), (".", "ink")], size)


def stages(m):
    h, meta = m["hero"], m["meta"]
    cost = h["compile_ratio"]
    return [("loop", f"scalar {M.languages(m)} loop", "one byte per turn", "ordinary crates, no edits"),
            ("pages", f"LLVM {meta['llvm']} contract", "what the loop computes", f"{cost:.2f}× compile time"),
            ("prisms", "two SMT solvers", M.solver_names(m), "both must say unsat"),
            ("chip", f"{h['model']['name']} formal ISA", f"{h['model']['lines'] // 1000}K lines", f"{h['model']['agree']} of {h['model']['of']} forms agree"),
            ("wafer", "proved kernel", " / ".join(h["kernels"]), "in front of the old loop")]


def schematic(c, m, y):
    step, left = 204, 40
    mid = y + 58
    spots = []
    for i, (kind, title, one, two) in enumerate(stages(m)):
        x = left + i * step + step / 2
        levels = patterns.ENGRAVINGS[kind]()
        cell = patterns.DOT
        w, h = len(levels[0]) * cell, len(levels) * cell
        patterns.engrave(c, levels, round(x - w / 2), round(mid - h / 2), cell)
        spots.append((x, w))
        c.head(x, y + 140, title, 13.5, anchor="middle")
        c.text(x, y + 157, one, 11, "dim", "middle")
        c.text(x, y + 172, two, 11, "faint", "middle")
    # wires from a place on one engraving to a place on the next
    ends = [((38, 20), (-60, -6)), ((58, 10), (-70, 14)), ((58, 6), (-52, -4)), ((22, -6), (-36, 10))]
    for i, ((ax, ay), (bx, by)) in enumerate(ends):
        c.wire(spots[i][0] + ax, mid + ay, spots[i + 1][0] + bx, mid + by, "second" if i == 2 else "accent")
    c.reticle(spots[0][0] + 38, mid + 20, 10)
    c.reticle(spots[3][0] + 22, mid - 6, 10, "second")
    c.reticle(spots[4][0] - 36, mid + 10, 10)


def stamps(c, m, y):
    """The counts along the bottom, spread over the width"""
    items = []
    for s in m["hero"]["stamps"]:
        value = f"{M.count(s['value'])} / {M.total(s)}"
        fine = s["value"] == s["of"] if s["good"] == "high" else s["value"] == 0
        items.append((value, s["label"], "accent" if fine else "bad"))
    size, small = 12.5, 11
    need = [width(v, size, TIGHT) + 1.1 * size + 9 + width(t, small) for v, t, _ in items]
    gap = (1020 - sum(need)) / max(1, len(items) - 1)
    x = 40.
    for (value, label, tone), w in zip(items, need):
        right = c.stamp(x, y, value, size, tone)
        c.text(right + 9, y, label, small, "dim")
        x += w + gap


def draw(m, theme, uid="hero"):
    n = m["meta"]
    c = Canvas(1100, 420, theme, f"{n['product']}: an LLVM optimizer powered by {m['hero']['claim']}",
               f"{n['product']} takes unmodified {M.languages(m)}, reads each loop as a contract, asks {M.solver_names(m)}, checks the instructions "
               f"against {m['hero']['model']['name']}, and puts a proved kernel in front of the loop. {M.correct(m)}. {M.status(m)}", uid)
    wordmark(c, 40, 34, 46, n["product"])
    c.text(1060, 46, f"{n['target']} / LLVM {n['llvm']}", 11, "faint", "end")
    c.text(1060, 62, n["date"], 11, "faint", "end")
    claims(c, m, 40, 110)
    right = c.text(40, 164, n["status"] + ".", 12, "accent")
    c.text(right + 8, 164, M.status(m), 12, "dim")
    c.rule(180)
    schematic(c, m, 188)
    c.rule(374)
    stamps(c, m, 401)
    return c.svg()
