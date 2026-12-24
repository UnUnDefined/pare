#!/usr/bin/env python3
"""Tests of the README visuals. The checks of the pictures read the finished SVG and share no code with the drawing.

    python3 -B tools/test_pare_visuals.py
"""
import contextlib
import copy
import io
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))
from pare_visuals import metrics, render, theme  # noqa: E402

SAMPLE = TOOLS / "pare_visuals/sample_metrics.json"
PREVIEW = ROOT / "docs/assets/preview"
SIZES = {"pare_hero": (1100, 420), "pare_speedups": (1100, 540), "pare_proof_wire": (1100, 480), "pare_soundness": (1100, 440), "pare_layout_ci": (1100, 380)}
SVGS = [f"{n}_{t}.svg" for n in SIZES for t in ("dark", "light")]
SVG = "{http://www.w3.org/2000/svg}"
NUMBER = re.compile(r"-?(?:\d+\.?\d*|\.\d+)(?:e-?\d+)?")

SOURCE = metrics.load([SAMPLE])
FRESH = render.render(SOURCE)

# Numbers of no measurement, only to see that a merged file is drawn: they are far from the real ones on purpose.
EXTRA = {
    "meta": {"languages": ["Rust", "C"], "baseline": {"Rust": "rustc -O", "C": "clang -O3"}},
    "hero": {"correct": {"passed": 711, "total": 713}, "model": {"lines": 333000}, "compile_ratio": 1.37},
    "speedups": {
        "total": 777, "arm": "an arm for the test",
        "rows": [{"name": "zlib_crc", "language": "C", "split": "C/Clang", "isa": "VPCLMULQDQ", "what": "CRC-32", "base_ms": 123.4, "pare_ms": 5.1, "ratio": .0413, "interval": [.04, .043], "instructions": [1000000, 41000]},
                 {"name": "a_very_long_name_of_a_program_that_cannot_fit", "split": "Val-3", "isa": "AVX2", "what": "byte scans", "base_ms": 1.5, "pare_ms": 2.25, "ratio": 1.5, "interval": [1.4, 1.6], "instructions": [5, 6]}],
        "splits": [{"name": n, "workloads": w, "blind": b, "arms": [{"name": "safe default", "ratio": r}, {"name": "all proved", "ratio": r * 1.1}]}
                   for n, w, b, r in (("Val-3", 36, True, .943), ("Val-4", 47, True, 1.087), ("C/Clang", 19, False, .617))]},
    "coverage": {"splits": [{"name": n, "workloads": 9, "blind": b, "firm": f, "explained": f + 7.7, "fast": 10.1, "pieces": 4.2} for n, b, f in (("Val-3", True, 23.4), ("Val-4", True, 45.6), ("C/Clang", False, 67.8))]},
    "soundness": {"checks": [{"name": "poison and undef", "value": 0}, {"name": "alive2", "value": 0, "of": 512, "what": "rewrites refuted", "note": "a check for the test"}]},
}


def reals(s):
    return [float(x) for x in NUMBER.findall(s)]


def walk(e, x=0., y=0., k=1., depth=0):
    """(element, shift, scale) of everything that is drawn, without <defs>"""
    if e.tag in (SVG + "defs", SVG + "title", SVG + "desc"):
        return
    for name, args in re.findall(r"(\w+)\(([^)]*)\)", e.get("transform", "")):
        v = reals(args)
        if name == "translate":
            x, y = x + k * v[0], y + k * (v[1] if len(v) > 1 else 0)
        elif name == "scale":
            k *= v[0]
        else:
            raise AssertionError(f"transform {name}")
    yield e, x, y, k, depth
    for c in e:
        yield from walk(c, x, y, k, depth + 1)


def corners(d):
    """(the points of a path, control points too; points all along the line)"""
    at, first, out, along = [0., 0.], [0., 0.], [], []
    for op, args in re.findall(r"([MmLlHhVvCcZz])([^MmLlHhVvCcZz]*)", d):
        v, low = reals(args), op.islower()
        if op in "Zz":
            at = list(first)
            continue
        n = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6}[op.upper()]
        assert v and len(v) % n == 0, d
        for i in range(0, len(v), n):
            p, base = v[i:i + n], list(at)
            if op.upper() == "H":
                at[0] = p[0] + base[0] * low
            elif op.upper() == "V":
                at[1] = p[0] + base[1] * low
            else:
                for j in range(0, n, 2):
                    at = [p[j] + base[0] * low, p[j + 1] + base[1] * low]
                    out.append(tuple(at))
            out.append(tuple(at))
            if op.upper() == "C":
                q = [tuple(base), *out[-4:-1]]
                along += [tuple(sum(b * s[axis] for b, s in zip(((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3), q)) for axis in (0, 1)) for t in (j / 60 for j in range(61))]
            elif op not in "Mm":
                many = int(max(abs(at[0] - base[0]), abs(at[1] - base[1])) / 2) + 1
                along += [(base[0] + (at[0] - base[0]) * j / many, base[1] + (at[1] - base[1]) * j / many) for j in range(many + 1)]
        if op in "Mm":
            first = list(at)
    return out, along


def labels(root):
    """[(left, top, right, bottom, text, fill)], from what is written in the file"""
    out = []
    for e, x, y, k, _ in walk(root):
        if e.tag != SVG + "text":
            continue
        assert (x, y, k) == (0, 0, 1), "a moved label"
        assert not list(e), "a label with parts"
        size, w, at = float(e.get("font-size")), float(e.get("textLength")), float(e.get("x"))
        left = at - {None: 0, "start": 0, "middle": w / 2, "end": w}[e.get("text-anchor")]
        base = float(e.get("y"))
        out.append((left, base - .76 * size, left + w, base + .22 * size, e.text, e.get("fill")))
    return out


def faults(text):
    """What is wrong with a picture"""
    root, out = ET.fromstring(text), []
    box = reals(root.get("viewBox"))
    w, h = box[2:]
    if box[:2] != [0, 0] or [root.get("width"), root.get("height")] != [f"{w:g}", f"{h:g}"]:
        out.append("viewBox")
    ids = [e.get("id") for e in root.iter() if e.get("id")]
    if len(ids) != len(set(ids)):
        out.append("an id twice")
    out += [f"nothing has the id {i}" for i in re.findall(r"url\(#([^)]+)\)", text) if i not in ids]
    for e in root.iter():
        name = e.tag.replace(SVG, "")
        if name not in {"svg", "title", "desc", "defs", "pattern", "g", "rect", "path", "circle", "text"}:
            out.append(f"element {name}")
        out += [f"attribute {a}" for a in e.attrib if a.startswith("on") or "href" in a or a == "style"]
    for bad in ("<script", "foreignobject", "feturbulence", "<filter", "@import", "javascript:", "data:", "<image", "nan", "inf\""):
        if bad in text.lower():
            out.append(bad)
    if re.findall(r"https?://[^\s\"']+", text) != ["http://www.w3.org/2000/svg"]:
        out.append("an address")
    said = labels(root)
    for e, x, y, k, _ in walk(root):
        pts, pad = [], float(e.get("stroke-width", 0)) / 2 if e.get("stroke") and e.get("stroke-width") else 0
        if e.tag == SVG + "rect":
            a, b, c, d = (float(e.get(n, 0)) for n in ("x", "y", "width", "height"))
            if c <= 0 or d <= 0:
                out.append("an empty rectangle")
            pts = [(a, b), (a + c, b + d)]
        elif e.tag == SVG + "circle":
            a, b, r = (float(e.get(n)) for n in ("cx", "cy", "r"))
            pts = [(a - r, b - r), (a + r, b + r)]
        elif e.tag == SVG + "path":
            pts, along = corners(e.get("d"))
            if pad and not e.get("transform"):
                out += [f"a line through: {q[4]}" for q in said if any(q[0] < a < q[2] and q[1] + 1.5 < b < q[3] - 1.5 for a, b in along)]
        for a, b in pts:
            a, b = x + k * a, y + k * b
            if min(a, b) - pad < 0 or a + pad > w or b + pad > h:
                out.append(f"{e.tag.replace(SVG, '')} at {a:.1f}, {b:.1f}")
    if not said:
        out.append("no labels")
    for i, p in enumerate(said):
        if p[0] < 0 or p[1] < 0 or p[2] > w or p[3] > h:
            out.append(f"clipped: {p[4]}")
        for q in said[i + 1:]:
            if min(p[2], q[2]) - max(p[0], q[0]) > -2 and min(p[3], q[3]) - max(p[1], q[1]) > .3:
                out.append(f"touching: {p[4]} | {q[4]}")
    # a stamp: text in the colour of the ground must lie on ink
    t = theme.THEMES["dark" if theme.THEMES["dark"]["ground"] in text[:4000] or f'fill="{theme.THEMES["dark"]["ground"]}"' in text else "light"]
    ink = [[float(e.get(n)) for n in ("x", "y", "width", "height")] for e in root.iter(SVG + "rect") if e.get("x") and e.get("fill") in (t["accent"], t["second"], t["bad"])]
    for p in said:
        if p[5] == t["cut"] and not any(a <= p[0] and b <= p[1] and p[2] <= a + c and p[3] <= b + d for a, b, c, d in ink):
            out.append(f"a stamp without ink: {p[4]}")
    return out


def words(text):
    """All that a reader sees in a picture"""
    return " ".join(x[4].replace("\xa0", " ") for x in labels(ET.fromstring(text)))


class Page(HTMLParser):
    VOID = {"meta", "input", "br", "link", "img", "hr", "circle", "path", "rect"}

    def __init__(self, text):
        super().__init__(convert_charrefs=True)
        self.open, self.bad, self.ids, self.tags, self.texts = [], [], [], [], {"script": [], "style": []}
        self.feed(text)
        self.close()
        self.bad += [f"never closed: {t}" for t in self.open]

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.tags.append((tag, a))
        if "id" in a:
            self.ids.append(a["id"])
        if tag not in self.VOID:
            self.open.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def handle_endtag(self, tag):
        if not self.open or self.open[-1] != tag:
            self.bad.append(f"</{tag}> closes {self.open[-1:]}")
        else:
            self.open.pop()

    def handle_data(self, data):
        if self.open and self.open[-1] in self.texts:
            self.texts[self.open[-1]].append(data)


def balanced(js):
    """Brackets of a script without regular expressions, outside of strings, templates and comments. Returns an error or None."""
    pair, stack, i, n = {")": "(", "]": "[", "}": "{"}, [], 0, len(js)
    while i < n:
        c = js[i]
        if stack and stack[-1] == "`" and c != "`":
            if c == "\\":
                i += 1
            elif js.startswith("${", i):
                stack.append("${")
                i += 1
        elif js.startswith("//", i):
            i = js.find("\n", i)
        elif js.startswith("/*", i):
            i = js.index("*/", i) + 1
        elif c in "\"'":
            i += 1
            while js[i] != c:
                if js[i] == "\n":
                    return f"a string runs over the line at {i}"
                i += 2 if js[i] == "\\" else 1
        elif c == "`":
            stack.pop() if stack and stack[-1] == "`" else stack.append("`")
        elif c in "([{":
            stack.append(c)
        elif c in ")]}":
            if not stack or stack[-1] != pair[c] and not (c == "}" and stack[-1] == "${"):
                return f"{c} at {i} closes {stack[-1:]}"
            stack.pop()
        i += 1
    return f"open: {stack}" if stack else None


class Pictures(unittest.TestCase):
    def test_sizes_and_safety(self):
        self.assertEqual(sorted(FRESH), sorted([*SVGS, "showcase_dashboard.html"]))
        for name in SVGS:
            with self.subTest(name):
                self.assertEqual(faults(FRESH[name]), [])
                root = ET.fromstring(FRESH[name])
                self.assertEqual(tuple(map(int, root.get("viewBox").split()[2:])), SIZES[name.rsplit("_", 1)[0]])
                self.assertTrue(root.find(SVG + "title").text and root.find(SVG + "desc").text)
                self.assertLess(len(FRESH[name].encode()), 200_000)

    def test_the_audit_sees_faults(self):
        good = FRESH["pare_soundness_dark.svg"]
        first = re.search(r'<text x="([\d.]+)" y="([\d.]+)"', good)
        broken = {
            "touching": good.replace("</svg>", first[0] + ' font-size="12" fill="#fff" textLength="90">twice</text></svg>'),
            "clipped": good.replace("</svg>", '<text x="1090" y="430" font-size="12" fill="#fff" textLength="60">too far</text></svg>'),
            "path at": good.replace("</svg>", '<path d="M10 10h-20" fill="none" stroke="#fff" stroke-width="1"/></svg>'),
            "a line through": good.replace("</svg>", '<path d="M10 30C40 60 60 48 200 46" fill="none" stroke="#fff" stroke-width="1"/></svg>'),
            "circle at": good.replace("</svg>", '<circle cx="3" cy="3" r="9" fill="none"/></svg>'),
            "element script": good.replace("</svg>", "<script/></svg>"),
            "element foreignObject": good.replace("</svg>", "<foreignObject/></svg>"),
            "feturbulence": good.replace("</svg>", "<feTurbulence/></svg>"),
            "an address": good.replace("</svg>", "<title>https://example.org/a.css</title></svg>"),
            "nothing has the id": good.replace("url(#sound-hatch)", "url(#gone)"),
            "a stamp without ink": re.sub(r'(<rect x="40"[^>]*fill=")#10e89b', r"\1#121417", good, count=1),
        }
        for want, text in broken.items():
            with self.subTest(want):
                self.assertTrue(any(want in f for f in faults(text)), faults(text))
        with self.assertRaises(ET.ParseError):
            faults(good.replace("</svg>", "<g></svg>"))

    def test_only_the_colours_of_the_theme(self):
        for name in SVGS:
            t = theme.THEMES[name.rsplit("_", 1)[1][:-4]]
            self.assertLessEqual(set(re.findall(r'"(#[0-9a-f]{6,8})"', FRESH[name])), set(t.values()), name)

    def test_both_themes_say_the_same(self):
        for n in SIZES:
            self.assertEqual(words(FRESH[f"{n}_dark.svg"]), words(FRESH[f"{n}_light.svg"]))

    def test_ink_and_hatching(self):
        speed = FRESH["pare_speedups_dark.svg"]
        self.assertIn('<pattern id="speed-hatch"', speed)
        self.assertIn('<pattern id="speed-ink-accent"', speed)
        rows, micro = metrics.rows(SOURCE)
        shown, _ = metrics.pick(rows, 9)
        widths = [float(x) for x in re.findall(r'<rect width="([\d.]+)" height="12" fill="url\(#speed-ink', speed)]
        self.assertEqual(widths, [round(250 * min(r["ratio"], 1.2), 2) for r in [*shown, *micro]])

    def test_too_much_is_an_error(self):
        m = copy.deepcopy(SOURCE)
        m["kernels"][0]["code"] *= 2
        with self.assertRaisesRegex(ValueError, "only 15 fit"):
            render.render(m)
        m = copy.deepcopy(SOURCE)
        m["hero"]["claim"] = "a claim that is far too long for the first line of the picture " * 3
        with self.assertRaisesRegex(ValueError, "leaves the canvas"):
            render.render(m)

    def test_no_forbidden_word(self):
        word = "shoot" + "out"
        for text in (*FRESH.values(), *(p.read_text(encoding="utf-8") for p in (TOOLS / "pare_visuals").glob("*.*"))):
            self.assertNotIn(word, text.lower())


class Numbers(unittest.TestCase):
    """The preview shows what was measured, also where that is not nice"""

    def test_speed_rows_are_wave_b(self):
        b = json.loads((ROOT / "tools/pare_bench/wave_b_wallclock.json").read_text())["layer2b"]
        split = {"Train": "train", "Val-1": "val"}
        seen = set()
        for r in SOURCE["speedups"]["rows"]:
            s = split[r["split"]]
            t = b["time"][1][s]["time"][r["name"]]
            self.assertAlmostEqual(r["base_ms"], t["plain_median_ns"] / 1e6, 4)
            self.assertAlmostEqual(r["pare_ms"], t["pare_median_ns"] / 1e6, 4)
            self.assertAlmostEqual(r["ratio"], 1 / t["median_ratio"], 4)
            self.assertAlmostEqual(r["interval"][0], 1 / t["interval"][1], 4)
            self.assertAlmostEqual(r["interval"][1], 1 / t["interval"][0], 4)
            c = b["profile"][s]["workloads"][r["name"]]
            self.assertEqual(r["instructions"], [c["plain"], c["pare"]])
            seen.add((s, r["name"]))
        change = {(s, n) for s in split.values() for n, c in b["profile"][s]["workloads"].items() if abs(c["plain"] - c["pare"]) > 100}
        self.assertEqual(seen, change)  # none is left out
        self.assertEqual(SOURCE["speedups"]["total"], sum(len(b["profile"][s]["workloads"]) for s in split.values()))

    def test_means_are_wave_b(self):
        b = json.loads((ROOT / "tools/pare_bench/wave_b_wallclock.json").read_text())["layer2b"]["time"][1]
        for s, key in zip(SOURCE["speedups"]["splits"], ("train", "val", "val2")):
            for a in s["arms"]:
                rows = b[key]["time"].values() if a["name"] == "profile" else [x[{"safe default": "safe", "all proved": "all"}[a["name"]]] for x in b[key]["blind_time"].values()]
                self.assertAlmostEqual(a["ratio"], statistics.geometric_mean(1 / x["median_ratio"] for x in rows), 4)
                self.assertEqual(s["workloads"], len(rows))

    def test_coverage_is_wave_b(self):
        bench = ROOT / "tools/pare_bench"
        means = [json.loads((bench / "wave_b_results.json").read_text())["splits"][s]["mean"] for s in ("train", "val")]
        means.append(next(iter(json.loads((bench / "val2_wave_b.json").read_text())["splits"].values()))["mean"])
        for s, m in zip(SOURCE["coverage"]["splits"], means):
            self.assertEqual([s[k] for k in ("firm", "explained", "fast", "pieces")], [round(m[k], 2) for k in ("firm", "explained", "fast+", "pieces+")])

    def test_counts_are_in_the_reports(self):
        for f, wanted in {"layer2_x86_lower_report.md": ["**4,624**", "More than 150,000 calls next to `PROT_NONE` pages"],
                          "layer1_unified_discovery_report.md": ["0 of 93,906 damaged claims accepted wrongly. 32,618 proved claims, 0 contradicted"],
                          "layer1_arch_speed_soundness_report.md": ["`if freeze(x +nsw 1) != x + 1 { panic }`", "0x7f"],
                          "wave_b_unified_scorecard.md": ["refuted 0 of 2,448 claims", "All 84 workloads", "1.021x"]}.items():
            text = " ".join((ROOT / "docs" / f).read_text(encoding="utf-8").split())
            for w in wanted:
                self.assertIn(w, text, f)

    def report(self, branch, name):
        """A Wave C report, from this tree after the merge, from its branch before"""
        if (ROOT / "docs" / name).exists():
            return (ROOT / "docs" / name).read_text(encoding="utf-8")
        r = subprocess.run(["git", "-C", ROOT, "show", f"{branch}:docs/{name}"], capture_output=True, text=True, encoding="utf-8")
        if r.returncode:
            self.skipTest(f"{name} is not here")
        return r.stdout

    def test_link_orders_are_wave_c_track_1(self):
        text = self.report("feat/wc-peeled-scans-vpclmul", "wave_c_scans_crc_report.md")
        rows = re.findall(r"\| `(\w+)` \| ([\d.]+)x \| \*\*([\d.]+)x\*\* \| ([\d.]+) to ([\d.]+) \| (\d+) \|", text)
        lanes = {v["name"]: v for v in SOURCE["layout"]["lanes"]}
        self.assertEqual(set(lanes), {r[0] for r in rows})
        for n, _, ratio, lo, hi, orders in rows:
            v = lanes[n]
            self.assertAlmostEqual(v["ratio"], float(ratio), delta=6e-4)
            self.assertEqual(v["interval"], [float(lo), float(hi)])
            self.assertEqual((len(v["base_ms"]), len(v["pare_ms"])), (int(orders),) * 2)
            self.assertAlmostEqual(statistics.geometric_mean(v["pare_ms"]) / statistics.geometric_mean(v["base_ms"]), v["ratio"], 3)
        self.assertIn("4% to 21%", text)
        self.assertIn("4% TO 21%", words(FRESH["pare_layout_ci_dark.svg"]))
        for cell in ("97.5 -> 1.27 us", "6,042 -> 169 ns", "89.7 -> 89.6 ns", "62 of 62"):
            self.assertIn(cell, text)

    def test_link_orders_are_wave_c_track_4(self):
        text = self.report("feat/wc-hints-h3-cost-and-combine", "wave_c_hints_v2_report.md")
        part = text[text.index("## Hints and x86 kernels together"):]
        for r in SOURCE["speedups"]["rows"]:
            row = re.search(rf"^\| {r['name']} \|.*$", part, re.M)
            if row:  # two workloads are not in the table of the report
                mean, lo, hi = map(float, re.match(r"([\d.]+)x \(([\d.]+) to ([\d.]+)\)", row[0].split("|")[8].strip()).groups())
                self.assertAlmostEqual(r["link_order"]["ratio"], mean, delta=6e-4)
                self.assertIn(r["link_order"]["orders"], (8, 24))
                self.assertTrue(all(math.isclose(a, b, abs_tol=6e-4) for a, b in zip(r["link_order"]["interval"], (lo, hi))), r["name"])

    def test_bad_news_is_shown(self):
        speed, sound = words(FRESH["pare_speedups_dark.svg"]), words(FRESH["pare_soundness_dark.svg"])
        worst = max(SOURCE["speedups"]["rows"], key=lambda r: r["ratio"])
        self.assertIn(worst["name"], speed)
        self.assertIn("1.00× safe default", speed)
        self.assertIn("0.99× all proved", speed)
        self.assertIn("24 random link orders", speed)
        self.assertIn("1.19× one build", speed)  # serde_json_write: other link orders do not confirm it
        for r in SOURCE["speedups"]["rows"]:
            self.assertIn(r["name"], speed)
        self.assertIn("kinds of holes still open", sound)
        self.assertIn("REFUTED", sound)
        self.assertRegex(FRESH["pare_soundness_dark.svg"], r'fill="#ff5f56" rx="1.5"/>\n<text[^>]*>3<')
        for v in SOURCE["layout"]["lanes"]:
            self.assertIn(v["name"], words(FRESH["pare_layout_ci_dark.svg"]))

    def test_every_source_is_named(self):
        def sources(x):
            if isinstance(x, dict):
                for k, v in x.items():
                    if k == "source" or k.endswith("_source"):
                        yield v
                    yield from sources(v)
            elif isinstance(x, list):
                for v in x:
                    yield from sources(v)
        used = set(sources(SOURCE))
        self.assertLessEqual(used, set(SOURCE["sources"]))
        for part in ("speedups", "coverage", "layout"):
            self.assertIn("source", SOURCE[part])
        for k in SOURCE["kernels"]:
            self.assertIn("source", k["proof"])

    def test_verdicts(self):
        v = metrics.verdict
        self.assertEqual(v({"ratio": .5, "interval": [.4, .6]})[0], "faster")
        self.assertEqual(v({"ratio": .98, "interval": [.95, 1.01]})[0], "the same")
        self.assertEqual(v({"ratio": 1.1, "interval": [1.05, 1.2]}), ("slower", "bad"))
        self.assertEqual(v({"ratio": .8, "interval": [.7, .9], "link_order": {"interval": [.9, 1.1]}})[0], "one build")
        shown, rest = metrics.pick([{"ratio": x} for x in (3, 1, 2, 5, 4)], 3)
        self.assertEqual(([x["ratio"] for x in shown], [x["ratio"] for x in rest]), ([1, 2, 5], [3, 4]))


class Merged(unittest.TestCase):
    def test_merge(self):
        a = {"x": {"l": [{"name": "a", "v": 1, "w": 2}, {"name": "b", "v": 1}], "n": [1, 2]}}
        b = {"x": {"l": [{"name": "c", "v": 3}, {"name": "a", "v": 9}], "n": [3]}}
        self.assertEqual(metrics.merge(a, b), {"x": {"l": [{"name": "a", "v": 9, "w": 2}, {"name": "b", "v": 1}, {"name": "c", "v": 3}], "n": [3]}})
        self.assertEqual(a["x"]["l"][0]["v"], 1)

    def test_later_waves(self):
        """Val-3, Val-4 and C, from a second file, through the command line"""
        with tempfile.TemporaryDirectory() as d:
            more = Path(d, "more.json")
            more.write_text(json.dumps(EXTRA))
            with contextlib.redirect_stdout(io.StringIO()):
                render.main(["--input", str(SAMPLE), str(more), "--out-dir", d + "/out", "--kernel", "crc32"])
            got = {p.name: p.read_text(encoding="utf-8") for p in Path(d, "out").iterdir()}
        self.assertEqual(sorted(got), sorted(FRESH))
        for name in SVGS:
            with self.subTest(name):
                self.assertEqual(faults(got[name]), [])
        speed, sound, hero, wire = (words(got[f"pare_{n}_dark.svg"]) for n in ("speedups", "soundness", "hero", "proof_wire"))
        for w in ("24×", "clang -O3", "zlib_crc (C)", "VAL-3", "VAL-4", "C/CLANG", "36 blind", "47 blind", "1.06×", "0.92×", "1.62×", "14 of 777", "0.67× slower", "a_very_long_name_…"):
            self.assertIn(w, speed)
        for w in ("23.4%", "31.1%", "45.6%", "67.8%", "75.5%", "ALIVE2", "/ 512", "45.6% on Val-4"):
            self.assertIn(w, sound)
        red = 'fill="#ff5f56" rx="1.5"'  # the open holes and the example, then the example alone
        self.assertEqual((FRESH["pare_soundness_dark.svg"].count(red), got["pare_soundness_dark.svg"].count(red)), (2, 1))
        for w in ("Rust & C", "333K-LINE", "2 MISCOMPILATIONS IN 713 WORKLOADS", "1.37× compile"):
            self.assertIn(w, hero)
        self.assertIn("TAB_LSB32", wire)
        self.assertIn("77× FASTER", wire)
        self.assertNotIn("4.90×", speed.split("SHAVED")[1][:40])

    def test_no_number_is_in_the_code(self):
        """With every number of the metrics changed, no picture may still show an old one"""
        m = copy.deepcopy(SOURCE)
        m["hero"]["correct"].update(passed=61, total=61)
        for s in m["hero"]["stamps"]:
            s.update(value=17 if s["good"] == "high" else 0, of=17)
        m["hero"]["model"].update(lines=111000, agree=5, of=5)
        m["hero"]["compile_ratio"] = 1.55
        for r in m["speedups"]["rows"]:
            r.update(base_ms=7.77, pare_ms=5.55, ratio=.7143, interval=[.7, .72], link_order=None)
        for r in m["speedups"]["micro"]:
            r.update(base_ns=300, pare_ns=150)
        for s in m["speedups"]["splits"]:
            s["workloads"] = 3
            for a in s["arms"]:
                a["ratio"] = .8
        m["speedups"].update(total=99, interval_kind="some runs", link_order_kind="some orders", micro_note="")
        for s in m["coverage"]["splits"]:
            s.update(workloads=3, firm=11.1, explained=22.2, fast=3.3, pieces=4.4)
        for c in m["soundness"]["checks"]:
            c.update(value=0, of=19, note="")
        for v in m["layout"]["lanes"]:
            v.update(ratio=.8, interval=[.79, .81], base_ms=[1.0, 1.02], pare_ms=[.8, .81])
        for k in m["kernels"]:
            k["proof"].update(queries=7, seconds=1.5, model={"name": "x86-model", "agree": 5, "of": 5}, guard={"faults": 0, "calls": 19})
            k["per_turn"] = {"scalar": {"instructions": 6, "bytes": 1}, "kernel": {"instructions": 7, "bytes": 13}}
        old = ("4.90", "0.050", "0.242", "4,624", "93,906", "2,448", "150,000", "300,000", "227K", " 84 ", "31.3", "36.1", "54.8", "57.0", "1.12×", "0.99×", "1.02×", "77×", "62", "21%", "12 of 53", " 41 ", "14.7", "50 in")
        for name, text in render.render(m).items():
            if name.endswith(".svg"):
                said = words(text)
                self.assertEqual([x for x in old if x in said], [], name)
            else:
                view = json.loads(re.search(r'id="view">(.*?)</script>', text, re.S)[1].replace("<\\/", "</"))
                self.assertEqual([x for x in old if x in json.dumps(view["speed"], ensure_ascii=False) and x not in ("62", " 84 ", " 41 ")], [])

    def test_unknown_kernel(self):
        with self.assertRaisesRegex(SystemExit, "no kernel 'gone'"):
            render.render(SOURCE, "gone")


class Dashboard(unittest.TestCase):
    def setUp(self):
        self.text = FRESH["showcase_dashboard.html"]
        self.page = Page(self.text)

    def test_markup(self):
        self.assertTrue(self.text.startswith("<!DOCTYPE html>"))
        self.assertEqual(self.page.bad, [])
        self.assertEqual(len(self.page.ids), len(set(self.page.ids)))

    def test_nothing_is_loaded(self):
        self.assertEqual(set(re.findall(r"https?://[^\s\"'<>)&]+", self.text.replace("%22", '"'))), {"http://www.w3.org/2000/svg"})
        for tag, a in self.page.tags:
            self.assertNotIn(tag, ("link", "iframe", "img", "object", "embed", "base"))
            self.assertFalse({"src", "href", "action"} & set(a), (tag, a))
        self.assertNotIn("@import", self.text)
        self.assertEqual({u[:14] for u in re.findall(r'url\("?([^#)][^)]{0,40})', self.text)}, {"data:image/svg"})
        for word in ("fetch(", "XMLHttpRequest", "import(", "WebSocket", "eval("):
            self.assertNotIn(word, self.text)

    def test_script(self):
        view, js = self.page.texts["script"]
        self.assertIsNone(balanced(js))
        for bad in ("f(1", "a = [1, 2)", "x = `${a`", "s = 'open\n'"):
            self.assertIsNotNone(balanced(bad + "\n"), bad)
        ids = set(re.findall(r'\$\("([\w-]+)"\)', js)) | set(re.findall(r'tabs\("([\w-]+)"', js))
        self.assertGreater(len(ids), 15)
        self.assertLessEqual(ids, set(self.page.ids))
        node = shutil.which("node")
        if node:
            with tempfile.TemporaryDirectory() as d:
                Path(d, "page.js").write_text(js, encoding="utf-8")
                r = subprocess.run([node, "--check", str(Path(d, "page.js"))], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)

    def test_style(self):
        css = "".join(self.page.texts["style"])
        plain = re.sub(r'"[^"]*"', "", css)
        self.assertEqual(plain.count("{"), plain.count("}"))
        self.assertNotRegex(css, r"box-shadow|gradient\(")
        used, known = set(re.findall(r"var\(--([\w-]+)", self.text)), set(re.findall(r"--([\w-]+):", css))
        self.assertLessEqual(used, known)

    def test_data(self):
        v = json.loads(self.page.texts["script"][0])
        self.assertEqual(len(v["speed"]["rows"]), len(SOURCE["speedups"]["rows"]) + len(SOURCE["speedups"]["micro"]))
        self.assertIn("8 random link orders", json.dumps(next(r for r in v["speed"]["rows"] if r["name"] == "ruzstd")))
        self.assertEqual(sum(len(d) for x in v["layout"]["lanes"] for d in x["dots"]), sum(len(x["base_ms"]) + len(x["pare_ms"]) for x in SOURCE["layout"]["lanes"]))
        for k, s in zip(v["kernels"], SOURCE["kernels"]):
            for w in k["wires"]:
                self.assertLess(w["from"], len(k["code"]))
                kind, n = w["to"].split(":")
                self.assertLess(int(n), {"asm": len(k["asm"]), "lane": 32}[kind])
            for link in [*k["lane_links"], *([k["bad_link"]] if k["bad_link"] else [])]:
                self.assertLess(link["code"], len(k["code"]))
                self.assertLess(link["asm"], len(k["asm"]))
            self.assertEqual(len(k["input"]), 32)
        r = SOURCE["kernels"][0]["register"]
        self.assertEqual(bytes.fromhex(r["input"]).decode(), r["output"])

    def test_snippets(self):
        v = json.loads(self.page.texts["script"][0])
        pictures, table = (e["text"] for e in v["embed"])
        for name in SVGS:
            self.assertIn(f"docs/assets/preview/{name}", pictures)
        self.assertEqual(Page(pictures.replace("<source", "<input")).bad, [])
        rows = [x for x in table.splitlines() if x.startswith("|")]
        self.assertEqual({x.count("|") for x in rows}, {6})
        self.assertEqual(len(rows), 2 + len(SOURCE["speedups"]["rows"]))


class Preview(unittest.TestCase):
    def test_is_up_to_date(self):
        """The files in docs/ are what the code draws now. Engravings are left out: their dots depend on the last bit of sin()."""
        plain = lambda s: re.sub(r'<path d="[^"]*" transform="[^"]*scale[^>]*>', "", re.sub(r"--(?:ink|hatch)[\w-]*:url\([^)]*\);", "", s))  # noqa: E731
        self.assertEqual(sorted(p.name for p in PREVIEW.iterdir()), sorted(FRESH))
        for name, text in FRESH.items():
            self.assertEqual(plain((PREVIEW / name).read_text(encoding="utf-8")), plain(text), name)


if __name__ == "__main__":
    unittest.main()
