"""Visual 3: lines of the source, wired to the instructions and the proof that stand for them. Works for any kernel in the metrics."""
from . import metrics as M
from . import patterns
from .canvas import Canvas, fit, width
from .theme import RAIL, RIGHT

CODE, SIZE, STEP, TOP = 262, 11.5, 17, 76  # the source: left edge, letters, line height, first line
SIDE = 690  # left edge of register, machine code and certificate
TURN = 612  # where the wires leave the source
LANE = 11.5  # pixels per byte of the register


def find(m, kernel=None):
    ks = m["kernels"]
    if kernel is None:
        return ks[0]
    k = next((k for k in ks if k["id"] == kernel), None)
    if k is None:
        raise SystemExit(f"no kernel {kernel!r} in the metrics, only {', '.join(k['id'] for k in ks)}")
    return k


def speed(m, k):
    """(ratio, where it was measured) or None"""
    s = m["speedups"]
    if "row" in k:
        r = next((r for r in s["rows"] if r["name"] == k["row"]), None)
        return r and (r["ratio"], f"on the program {r['name']}")
    if "micro" in k:
        r = s["micro"][k["micro"]]
        return r["pare_ns"] / r["base_ns"], f"on {r['size']}, in a test loop"
    return None


def data(k):
    """The 32 bytes that the picture of the register shows"""
    return k["register"]["input"].encode()[:32].ljust(32)


def work(k):
    """How many instructions a turn takes, in words"""
    a, b = k["per_turn"]["scalar"], k["per_turn"]["kernel"]
    unit = lambda n: "per byte" if n == 1 else f"for {n} bytes"  # noqa: E731
    return f"{a['instructions']} instructions {unit(a['bytes'])} before, {b['instructions']} {unit(b['bytes'])} now."


def facts(k):
    """The rows of the certificate"""
    p = k["proof"]
    said = lambda s: s["result"] + (f" ({s['ms']:g} ms)" if "ms" in s else "")  # noqa: E731
    out = [(s["name"], said(s), s["result"] == "unsat") for s in p["solvers"]]
    out.append(("queries", f"{p['queries']} in {p['seconds']:g} s", True))
    out.append((p["model"]["name"], f"{p['model']['agree']} / {p['model']['of']} agree", p["model"]["agree"] == p["model"]["of"]))
    g = p["guard"]
    out.append(("guard pages", f"{M.count(g['faults'])} / {M.count(g['calls'])}{'+' if g.get('at_least') else ''}", g["faults"] == 0))
    return out


def source(c, k):
    c.tab(CODE, 46, k["title"].split(",")[0])
    c.text(CODE + width(k["title"].split(",")[0], 12, .54) + 14, 46, fit(k["title"].partition(",")[2].strip(), 190, 10.5), 10.5, "faint")
    linked = {w["from"] for w in k["wires"]}
    M.need(len(k["code"]) <= 15, f"{k['id']}: {len(k['code'])} lines of source, but only 15 fit")
    for i, line in enumerate(k["code"]):
        body = line.lstrip()
        x = CODE + width(line[:len(line) - len(body)], SIZE)
        c.text(x, TOP + i * STEP, fit(body, TURN - 12 - x, SIZE), SIZE, "head" if i in linked else "dim")
    return TOP + len(k["code"]) * STEP


def register(c, k, y):
    r, bits = k["register"], data(k)
    c.text(SIDE, 46, f"{r['name']}, {r['bits']} bits", 12, "head", weight=600)
    c.text(RIGHT - 2, 46, fit(r["input_label"], 262, 10.5), 10.5, "dim", "end")
    for i, b in enumerate(bits):
        ch = chr(b)
        if ch.strip():
            c.text(SIDE + i * LANE + LANE * .44, y - 6, ch, 10, "ink", "middle")
    patterns.engrave(c, patterns.register(bits), SIDE, y, LANE / 8, signs=True)
    h = 52 * LANE / 8
    out = r.get("output", "")
    for i, ch in enumerate(out):
        step = LANE * len(bits) / len(out)
        c.path(f"M{SIDE + i * step + 2:g} {y + h + 5:g}h{step - 5:g}", stroke="rule2")
        if ch.strip():
            c.text(SIDE + (i + .5) * step - LANE * .06, y + h + 17, ch, 11, "accent", "middle", 600)
    if not out:
        n = r["lane_bits"] // 8
        for i in range(0, len(bits), n):
            c.path(f"M{SIDE + i * LANE + 1:g} {y + h + 5:g}h{n * LANE - 4:g}", stroke="second")
    c.text(RIGHT - 2, y + h + 32, fit(r["output_label"], 366, 10.5), 10.5, "dim", "end")
    return y + h


def machine(c, k, y):
    """Returns the middle of each line"""
    c.text(SIDE, y, fit(k["asm_note"], 366, 10.5), 10.5, "faint")
    rows = []
    M.need(len(k["asm"]) <= 8, f"{k['id']}: {len(k['asm'])} instructions, but only 8 fit")
    for i, a in enumerate(k["asm"]):
        top = y + 9 + i * 17
        plus = a["op"] == "+"
        c.rect(SIDE, top, RIGHT - SIDE, 16, "plus" if plus else "minus")
        c.text(SIDE + 7, top + 12, a["op"], 11, "accent" if plus else "bad", weight=600)
        note = fit(a.get("note", ""), 132, 10)
        c.text(SIDE + 21, top + 12, fit(" ".join(a["text"].split()), RIGHT - SIDE - 34 - width(note, 10), 11), 11, "ink" if plus else "dim")
        c.text(RIGHT - 5, top + 12, note, 10, "dim", "end", italic=True)
        rows.append(top + 8)
    return rows


def certificate(c, k, y):
    p = k["proof"]
    good = p["verdict"] == "proved"
    right = c.stamp(SIDE, y, f"{p['verdict']} · {' + '.join(s['name'] for s in p['solvers'])}", 12.5, "accent" if good else "bad")
    c.text(right + 10, y, fit(p["law"], RIGHT - right - 10, 10.5), 10.5, "ink")
    for i, (name, value, fine) in enumerate(facts(k)[:6]):
        x, line = SIDE + 124 * (i % 3), y + 24 + 34 * (i // 3)
        c.text(x, line, fit(name.upper(), 118, 9.5), 9.5, "faint")
        c.text(x, line + 14, fit(value, 118, 11), 11, "second" if fine else "bad", weight=600)


def rail(c, m, k):
    for i, row in enumerate(("Proved before", "emitted")):
        c.head(RAIL, 50 + 21 * i, row)
    y = 104
    v = speed(m, k)
    if v:
        c.stamp(RAIL, y, f"{M.times(v[0])} {'faster' if v[0] < 1 else 'slower'}", 14, "accent" if v[0] < 1 else "bad")
        y = c.prose(RAIL, y + 21, v[1] + ".", 190)
    y = c.prose(RAIL, y + 12, work(k), 190)
    y = c.prose(RAIL, y + 12, "the old loop stays behind the kernel. it does the rest, the errors and the exits.", 190)
    return y


def draw(m, theme, uid="wire", kernel=None):
    k = find(m, kernel)
    c = Canvas(1100, 480, theme, f"Proved before emitted: {k['title']}",
               f"The source of {k['title']}, wired to the instructions that replace it. {k['proof']['law']}: {k['proof']['verdict']}. "
               + ". ".join(f"{a} {b}" for a, b, _ in facts(k)) + f". {work(k)}", uid)
    rail(c, m, k)
    end = source(c, k)
    lanes = register(c, k, 74)
    rows = machine(c, k, 208)
    y = max(end + 14, 366)
    c.text(CODE, y, "what the solvers were asked", 10.5, "faint")
    y += 18
    for o in k["obligations"][:3]:
        c.rect(CODE, y - 7, 5, 5, "second")
        y = c.prose(CODE + 14, y, o, 380, 10.5, "ink", 1.45, lines=2) + 4
    certificate(c, k, 390)
    for w in k["wires"]:
        i = w["from"]
        y1 = TOP + i * STEP - 4
        x1 = CODE + width(fit(k["code"][i], TURN - 12 - CODE, SIZE), SIZE) + 9
        kind, _, n = w["to"].partition(":")
        tone = "second" if w.get("tone") == "second" else "accent"
        if kind == "lane":
            x2, y2 = SIDE + (int(n) + .44) * LANE, (74 + lanes) / 2
        else:
            x2, y2 = SIDE - 5, rows[int(n)]
        inner = kind == "lane" and int(n) > 1  # past other lanes, so the wire runs below the register
        if inner:
            low = lanes + 2
            d = f"M{x1:g} {y1:g}H{TURN}C{TURN + 44} {y1:g} {SIDE - 46} {low:g} {SIDE} {low:g}H{x2:g}V{y2 + 10:g}"
        else:
            d = f"M{x1:g} {y1:g}H{TURN}C{TURN + 44} {y1:g} {x2 - 46:g} {y2:g} {x2:g} {y2:g}"
        c.path(d, stroke="ground", width=3.5 if inner else 5.5)
        c.path(d, stroke=tone, width=1.5)
        c.circle(x1, y1, 3.8, "ground")
        c.circle(x1, y1, 2.4, tone)
        if kind == "lane":
            c.reticle(x2, y2, 10, tone)
        else:
            c.circle(x2, y2, 3.8, "ground")
            c.circle(x2, y2, 2.4, tone)
    return c.svg()
