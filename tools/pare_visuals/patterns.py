"""Ink: hatched tracks, stippled bars and engravings. Everything is made of short horizontal strokes on a grid, without filters."""
import functools
import math


def _bayer(n):
    if n == 1:
        return [[0]]
    b = _bayer(n // 2)
    k = n // 2
    return [[4 * b[y % k][x % k] + ((0, 2), (3, 1))[y // k][x // k] for x in range(n)] for y in range(n)]


BAYER = [[(v + .5) / 64 for v in row] for row in _bayer(8)]


def runs(cells):
    """Rows of true and false as strokes of width 1"""
    out = []
    for y, row in enumerate(cells):
        x = 0
        while x < len(row):
            n = x
            while n < len(row) and row[n]:
                n += 1
            if n > x:
                out.append(f"M{x} {y}.5h{n - x}")
            x = max(n, x + 1)
    return "".join(out)


def strokes(cells, color, cell, x=0, y=0):
    place = f"translate({x:g} {y:g}) " if x or y else ""
    return f'<path d="{runs(cells)}" transform="{place}scale({cell:g})" stroke="{color}" fill="none"/>'


@functools.lru_cache(None)
def _grain(w, h, base, amount):
    """An ink tile that repeats without a seam: slow waves of light and dark, dithered"""
    def level(x, y):
        a, b = 2 * math.pi * x / w, 2 * math.pi * y / h
        wave = math.sin(2 * a + .8 * math.sin(a) + b) + .8 * math.sin(3 * a - b + 1.7) + .6 * math.sin(5 * a + 2.1) + .5 * math.sin(7 * a + 2 * b)
        return base + amount * wave / 2.9 + .16 * (.5 - y / h)
    return tuple(tuple(level(x + .5, y + .5) > BAYER[y % 8][x % 8] for x in range(w)) for y in range(h))


# name -> (colour, cells across, cells down, mean density, swing)
INKS = {"ink-accent": ("accent", 96, 8, .74, .34), "ink-second": ("second", 96, 8, .5, .2), "ink-bad": ("bad", 96, 8, .6, .3),
        "ink-pale": ("accent", 96, 8, .3, .1), "ink-dim": ("dim", 96, 8, .5, .3)}
HATCHES = {"hatch": ("hatch", "track", 6), "hatch-second": ("second", "track", 5), "hatch-bad": ("bad", "minus", 6)}
CELL = 1.5  # pixels per dot


def pattern(canvas, name):
    ident = f'id="{canvas.uid}-{name}" patternUnits="userSpaceOnUse"'
    if name in HATCHES:
        stroke, ground, n = HATCHES[name]
        d = f"M-1 1L1 -1M0 {n}L{n} 0M{n - 1} {n + 1}L{n + 1} {n - 1}"
        return (f'<pattern {ident} width="{n}" height="{n}"><rect width="{n}" height="{n}" fill="{canvas.color(ground)}"/>'
                f'<path d="{d}" stroke="{canvas.color(stroke)}" stroke-width="1" fill="none"/></pattern>')
    color, w, h, base, amount = INKS[name]
    return (f'<pattern {ident} width="{w * CELL:g}" height="{h * CELL:g}">'
            f'{strokes(_grain(w, h, base, amount), canvas.color(color), CELL)}</pattern>')


def bar(canvas, x, y, w, h, ink, cap=None):
    """A stippled bar with a solid leading edge. The pattern starts at the bar, so all bars have the same grain."""
    if w <= 0:
        return
    canvas.add(f'<g transform="translate({x:g} {y:g})"><rect width="{w:.2f}" height="{h:g}" fill="{canvas.fill(ink)}"/></g>')
    if cap:
        canvas.rect(x + max(0., w - 2.5), y, min(w, 2.5), h, cap)


def track(canvas, x, y, w, h, kind="hatch"):
    canvas.rect(x, y, w, h, canvas.fill(kind))


# -- engravings: small solids, lit from the upper left, dithered to one ink ------------------------------------------------

def _norm(v):
    n = math.sqrt(sum(a * a for a in v)) or 1.
    return tuple(a / n for a in v)


LIGHT = _norm((-.55, .75, .65))


def solid_box(cx, cy, cz, hx, hy, hz):
    def f(x, y, z):
        a, b, c = abs(x - cx) - hx, abs(y - cy) - hy, abs(z - cz) - hz
        return math.sqrt(max(a, 0) ** 2 + max(b, 0) ** 2 + max(c, 0) ** 2) + min(max(a, b, c), 0)
    return f


def solid_disc(cy, r, h):
    def f(x, y, z):
        a, b = math.hypot(x, z) - r, abs(y - cy) - h
        return math.hypot(max(a, 0), max(b, 0)) + min(max(a, b), 0)
    return f


def solid_ring(r, thick):
    return lambda x, y, z: math.hypot(math.hypot(x, z) - r, y) - thick


def solid_prism(cx, size, depth):
    """A prism that stands on a side, its triangle facing the viewer"""
    k = math.sqrt(3) / 2

    def f(x, y, z):
        x -= cx
        return max(abs(z) - depth, max(abs(x) * k + y * .5, -y) - size * .5)
    return f


def view(turn, tilt):
    """(direction of sight, right, up) for a camera that is turned and tilted, in degrees"""
    a, b = math.radians(turn), math.radians(tilt)
    right = (math.cos(a), 0., -math.sin(a))
    ahead = (-math.sin(a) * math.cos(b), -math.sin(b), -math.cos(a) * math.cos(b))
    up = (-math.sin(a) * math.sin(b), math.cos(b), -math.cos(a) * math.sin(b))
    return ahead, right, up


def shade(solid, turn, tilt, scale, w, h, paint=None):
    """Brightness of each cell of w times h, or None where nothing is. `paint(x, y, z, normal, light)` can change it."""
    ahead, right, up = view(turn, tilt)
    out = []
    for j in range(h):
        row = []
        for i in range(w):
            u, v = (i + .5 - w / 2) / scale, (h / 2 - j - .5) / scale
            p = [right[k] * u + up[k] * v - ahead[k] * 6 for k in range(3)]
            far = 0.
            for _ in range(60):
                d = solid(*p)
                if d < .004 or far > 12:
                    break
                p = [p[k] + ahead[k] * d for k in range(3)]
                far += d
            if d >= .004:
                row.append(None)
                continue
            e = .01
            n = _norm([solid(*[p[k] + e * (k == a) for k in range(3)]) - solid(*[p[k] - e * (k == a) for k in range(3)]) for a in range(3)])
            lit = max(0., sum(a * b for a, b in zip(n, LIGHT)))
            rim = (1 + sum(a * b for a, b in zip(n, ahead))) ** 3
            level = .1 + .78 * lit + .35 * rim
            row.append(paint(*p, n, level) if paint else level)
        out.append(row)
    return out


def engrave(canvas, levels, x, y, cell=1.25, ink="head", signs=False):
    """The picture as ink. On a dark ground the light parts are drawn, on paper the dark ones, unless the picture is made of signs."""
    paper = canvas.t["name"] == "light" and not signs
    cells = [[v is not None and ((1.04 - v) if paper else v) > BAYER[j % 8][i % 8] for i, v in enumerate(row)] for j, row in enumerate(levels)]
    canvas.add(strokes(cells, canvas.color(ink), cell, x, y))


DOT = 1.25  # pixels per dot of an engraving


@functools.lru_cache(None)
def loop():
    """A closed ring with notches: a loop that does one byte per turn"""
    def paint(x, y, z, n, level):
        return level * (.22 if math.atan2(z, x) / math.tau * 32 % 1 < .13 else 1.)
    return shade(solid_ring(1., .33), 20, 38, 39.6, 120, 86, paint)


@functools.lru_cache(None)
def pages():
    """Three plates with lines on them: the contract"""
    plates = [solid_box(0, k * .42 - .42, 0, 1.05, .05, .78) for k in range(3)]

    def paint(x, y, z, n, level):
        if n[1] > .8 and y > .3:
            line = (z + .78) / 1.56 * 9
            return .1 if 1 < line < 8 and line % 1 < .42 and -.84 < x < .84 - .5 * (int(line) % 3 == 2) else level * .95
        return level * .8
    return shade(lambda x, y, z: min(p(x, y, z) for p in plates), 32, 34, 39.6, 120, 94, paint)


@functools.lru_cache(None)
def prisms():
    """Two prisms side by side: two solvers, the same question"""
    left, right = solid_prism(-.82, .92, .5), solid_prism(.82, .92, .5)

    def paint(x, y, z, n, level):
        inner = .5 + .5 * math.sin(9 * (y + .35 * (x - math.copysign(.82, x))))
        return .18 + .5 * level + .22 * inner if n[2] > .5 else level * 1.1
    return shade(lambda x, y, z: min(left(x, y, z), right(x, y, z)), 16, 12, 39.6, 138, 86, paint)


@functools.lru_cache(None)
def chip():
    """A package with its die in the middle"""
    body, die = solid_box(0, 0, 0, 1.05, .1, 1.05), solid_box(0, .15, 0, .66, .06, .66)
    pins = [solid_box(sx * 1.18 if sx else k, -.06, sz * 1.18 if sz else k, .13 if sx else .05, .035, .13 if sz else .05)
            for k in [(i - 2.5) * .34 for i in range(6)] for sx, sz in ((1, 0), (-1, 0), (0, 1), (0, -1))]

    def paint(x, y, z, n, level):
        if y > .19 and n[1] > .8:
            a, b = (x + .66) / 1.32 * 4, (z + .66) / 1.32 * 4
            if a % 1 < .13 or b % 1 < .13:
                return .06
            kind = (int(a) * 3 + int(b)) % 4
            return (.98, .62, .3 + .6 * (b * 4 % 1 > .5), .3 + .6 * (a * 4 % 1 > .5))[kind]
        if y > .05 and n[1] > .8:
            return .2
        return min(1., level * 1.25)
    return shade(lambda x, y, z: min(body(x, y, z), die(x, y, z), *[p(x, y, z) for p in pins]), 42, 50, 36, 130, 98, paint)


@functools.lru_cache(None)
def wafer():
    """A wafer, cut into dies, with the light running over it"""
    step = .27

    def paint(x, y, z, n, level):
        r = math.hypot(x, z)
        if n[1] < .8 or r > 1.16:
            return .95
        a, b = x / step + .5, z / step + .5
        if a % 1 < .13 or b % 1 < .13:
            return .05
        ray = .5 + .5 * math.cos(2 * math.atan2(z, x) + 1.0)
        return .3 + .62 * ray ** 2 + .1 * ((math.floor(a) * 3 + math.floor(b) * 5) % 3 - 1)
    return shade(solid_disc(0, 1.22, .04), 12, 46, 40, 104, 80, paint)


@functools.lru_cache(None)
def register(data):
    """The bits of a register, one column per byte, the lowest bit at the bottom: 8 by 6 dots for each bit"""
    def bit(i, k, u, v):
        if data[i] >> k & 1:
            return 1.05 if v < 4 else .62 if v < 5 else 0.
        return 1.05 if u == 3 and v == 2 else 0.
    out = [[bit(x // 8, 7 - y // 6, x % 8, y % 6) if x % 8 < 7 else None for x in range(8 * len(data))] for y in range(48)]
    edge = [.75 if x % 8 < 7 else None for x in range(8 * len(data))]
    return [edge, [None] * len(edge), *out, [None] * len(edge), edge]


ENGRAVINGS = {"loop": loop, "pages": pages, "prisms": prisms, "chip": chip, "wafer": wafer}
