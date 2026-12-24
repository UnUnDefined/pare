"""One SVG picture. Every piece of text gets its width from us (`textLength`), so that a label is as wide in Consolas as it is in Menlo,
and a picture can check itself: `problems` lists labels that leave the canvas or touch each other."""
from xml.sax.saxutils import escape, quoteattr

from .theme import MONO, THEMES

ADVANCE = 0.6  # width of a character in ems, that of most monospaced fonts
TIGHT = 0.54  # the same for headings and stamps, whose letters are narrowed and set a little apart
UP, DOWN = 0.76, 0.22  # how far letters reach above and below the line, in ems


def num(x):
    return f"{x:.2f}".rstrip("0").rstrip(".") if isinstance(x, float) else str(x)


def width(s, size, advance=ADVANCE):
    return len(s) * size * advance


def fit(s, room, size, advance=ADVANCE):
    """`s`, cut to `room` pixels"""
    n = max(1, int(room / (size * advance) + 1e-6))
    return s if len(s) <= n else s[:n - 1].rstrip() + "…"


def wrap(s, room, size, lines=None):
    """`s` in lines of at most `room` pixels, cut after `lines` lines"""
    n, out = max(4, int(room / (size * ADVANCE) + 1e-6)), [""]
    for word in s.split():
        if out[-1] and len(out[-1]) + 1 + len(word) > n:
            out.append("")
        out[-1] = fit(f"{out[-1]} {word}".strip(), room, size)
    if lines and len(out) > lines:
        out = out[:lines]
        out[-1] = out[-1][:n - 1].rstrip() + "…"
    return out


class Canvas:
    def __init__(self, w, h, theme, title, desc, uid="p"):
        self.w, self.h, self.t, self.uid = w, h, THEMES[theme], uid
        self.title, self.desc = title, desc
        self.body, self.defs, self.labels = [], {}, []

    def color(self, c):
        return self.t.get(c, c)

    def add(self, s):
        self.body.append(s)

    def fill(self, name):
        """A pattern as the value of `fill`. patterns.py draws it on first use."""
        if name not in self.defs:
            from . import patterns
            self.defs[name] = patterns.pattern(self, name)
        return f"url(#{self.uid}-{name})"

    def rect(self, x, y, w, h, fill, **more):
        self.add(f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}" fill="{self.color(fill)}"{self.more(more)}/>')

    def line(self, x1, y1, x2, y2, stroke="rule", width=1, **more):
        self.add(f'<path d="M{num(x1)} {num(y1)}L{num(x2)} {num(y2)}" fill="none" stroke="{self.color(stroke)}" stroke-width="{num(width)}"{self.more(more)}/>')

    def path(self, d, fill="none", stroke=None, width=1, **more):
        s = f' stroke="{self.color(stroke)}" stroke-width="{num(width)}"' if stroke else ""
        self.add(f'<path d="{d}" fill="{self.color(fill)}"{s}{self.more(more)}/>')

    def circle(self, x, y, r, fill="none", stroke=None, width=1, **more):
        s = f' stroke="{self.color(stroke)}" stroke-width="{num(width)}"' if stroke else ""
        self.add(f'<circle cx="{num(x)}" cy="{num(y)}" r="{num(r)}" fill="{self.color(fill)}"{s}{self.more(more)}/>')

    @staticmethod
    def more(more):
        return "".join(f' {k.replace("_", "-")}={quoteattr(num(v) if isinstance(v, float) else str(v))}' for k, v in more.items() if v is not None)

    def rule(self, y, x1=40, x2=1060, stroke="rule"):
        self.line(x1, y + .5, x2, y + .5, stroke)

    def text(self, x, y, s, size=12, fill="ink", anchor="start", weight=None, italic=False, tight=False, owner=None):
        """Draws `s` with its line at `y`. Returns the right edge."""
        s = str(s)
        if not s.strip():
            return x
        w = width(s, size, TIGHT if tight else ADVANCE)
        left = x - {"start": 0, "middle": w / 2, "end": w}[anchor]
        self.labels.append((left, y - UP * size, left + w, y + DOWN * size, s, owner))
        a = f' text-anchor="{anchor}"' if anchor != "start" else ""
        a += f' font-weight="{weight}"' if weight else ""
        a += ' font-style="italic"' if italic else ""
        a += ' letter-spacing=".06em" lengthAdjust="spacingAndGlyphs"' if tight else ""
        self.add(f'<text x="{num(float(x))}" y="{num(float(y))}" font-size="{num(size)}" fill="{self.color(fill)}" textLength="{num(w)}"{a}>{escape(s.replace(" ", chr(160)))}</text>')
        return left + w

    def head(self, x, y, s, size=18, fill="head", anchor="start"):
        return self.text(x, y, s.upper(), size, fill, anchor, 600, tight=True)

    def tab(self, x, y, s, size=12):
        """The name of a part, underlined like an open tab. Returns the right edge."""
        right = self.text(x, y, s.upper(), size, "head", weight=600, tight=True)
        self.rect(x, y + 7, right - x, 2, "accent")
        return right

    def stamp(self, x, y, s, size=12, fill="accent", anchor="start"):
        """Text cut out of a block of ink. Returns the right edge of the block."""
        s, pad = s.upper(), round(size * .55, 1)
        w = width(s, size, TIGHT) + 2 * pad
        left = x - {"start": 0, "middle": w / 2, "end": w}[anchor]
        self.rect(float(left), y - size * 1.03, w, size * 1.42, fill, rx=1.5)
        self.text(left + pad, y, s, size, "cut", weight=700, tight=True)
        return left + w

    def spans(self, x, y, parts, size=12):
        """[(text, colour) or (text, "stamp")], one after the other. Spaces are part of the text."""
        for s, c in parts:
            if c == "stamp":
                x = self.stamp(x, y, s, size)
            else:
                self.text(x + size * ADVANCE * (len(s) - len(s.lstrip())), y, s.strip(), size, c)
                x += width(s, size)
        return x

    def prose(self, x, y, s, room, size=12, fill="dim", step=1.55, lines=None):
        for i, row in enumerate(wrap(s, room, size, lines)):
            self.text(x, y + i * size * step, row, size, fill)
        return y + (i + 1) * size * step

    def wire(self, x1, y1, x2, y2, stroke="accent", bend=.5, width=1.5):
        """A curved leader line with a dark halo and a node at each end"""
        c = (x2 - x1) * bend
        d = f"M{num(float(x1))} {num(float(y1))}C{num(x1 + c)} {num(float(y1))} {num(x2 - c)} {num(float(y2))} {num(float(x2))} {num(float(y2))}"
        self.path(d, stroke="ground", width=width + 4, stroke_linecap="round")
        self.path(d, stroke=stroke, width=width)
        for x, y in ((x1, y1), (x2, y2)):
            self.circle(x, y, 3.6, "ground")
            self.circle(x, y, 2.2, stroke)

    def reticle(self, x, y, r=11, stroke="accent"):
        """A target: two circles and four short lines"""
        for w, c in ((5, "ground"), (1.5, stroke)):
            self.circle(x, y, r, stroke=c, width=w)
            d = "".join(f"M{num(x + a * (r - 3.5))} {num(y + b * (r - 3.5))}L{num(x + a * (r + 4.5))} {num(y + b * (r + 4.5))}" for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)))
            self.path(d, stroke=c, width=w)
        self.circle(x, y, 3.4, "ground")
        self.circle(x, y, 2.4, stroke)

    def problems(self):
        out = [f"leaves the canvas: {s!r}" for a, b, c, d, s, _ in self.labels if a < 0 or b < 0 or c > self.w or d > self.h]
        for i, p in enumerate(self.labels):
            for q in self.labels[i + 1:]:
                if min(p[2], q[2]) - max(p[0], q[0]) > -4 and min(p[3], q[3]) - max(p[1], q[1]) > .5:
                    out.append(f"overlap: {p[4]!r} and {q[4]!r}")
        return out

    def svg(self):
        bad = self.problems()
        if bad:
            raise ValueError(f"{self.title}: " + "; ".join(bad[:6]))
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}" role="img" '
                f'aria-labelledby="{self.uid}-title {self.uid}-desc" font-family="{MONO}">\n<title id="{self.uid}-title">{escape(self.title)}</title>\n'
                f'<desc id="{self.uid}-desc">{escape(self.desc)}</desc>\n<defs>{"".join(self.defs.values())}</defs>\n'
                f'<rect width="{self.w}" height="{self.h}" fill="{self.t["ground"]}"/>\n' + "\n".join(self.body) + "\n</svg>\n")
