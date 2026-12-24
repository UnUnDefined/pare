#!/usr/bin/env python3
"""Does tools/evis_accel say exactly what the Python of tools/pare_contract says?

    python3 -B tools/test_evis_accel.py [-v] [name ...]

The last class runs discovery on a few regions that are written down here, so nothing has to be built first except the library itself.
The whole Train slice is checked by `tools/evis_accel/bench.py parity`.
"""
import ctypes
import itertools
import os
import random
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evis_accel  # noqa: E402
from pare_contract import laws, terms, verify  # noqa: E402

WIDTHS = (1, 2, 3, 7, 8, 9, 16, 31, 32, 33, 48, 63, 64, 65, 96, 127, 128)
BINARY = ("and", "or", "mul", "ult", "slt", "shl", "lshr", "ashr", "udiv", "urem", "sdiv", "srem")


def edge(rng, w):
    """0, 1, -1, INT_MIN, INT_MAX, the width and its neighbours, single bits, anything."""
    m = terms.mask(w)
    return rng.choice((0, 1, 2, m, m - 1, 1 << w - 1, (1 << w - 1) - 1, (1 << w - 1) + 1, w, w - 1, w + 1, 64, 1 << rng.randrange(w), rng.getrandbits(w), rng.getrandbits(w), rng.getrandbits(max(1, w // 2)))) & m


def raw_term(b, rng, op, w=None):
    """An operator on fresh symbols, as it is, without the rewriter: every operator is reached in every width."""
    w = w or rng.choice(WIDTHS)
    sym = lambda w: b.sym(f"x{rng.randrange(4)}.{w}", w)  # noqa: E731
    if op == "lin":
        n = rng.randrange(1, 5)
        return b._raw("lin", w, [sym(w) for _ in range(n)], (edge(rng, w), tuple(edge(rng, w) for _ in range(n))))
    if op == "xor":
        return b._raw("xor", w, [sym(w) for _ in range(rng.randrange(1, 5))], edge(rng, w))
    if op == "ite":
        return b._raw("ite", w, [sym(1), sym(w), sym(w)])
    if op == "eq0":
        return b._raw("eq0", 1, [sym(w)])
    if op in ("zext", "sext"):
        return b._raw(op, rng.choice([x for x in (*WIDTHS, 192, 256) if x >= w]), [sym(w)])
    if op == "ext":
        n = rng.randrange(1, w + 1)
        return b._raw("ext", n, [sym(w)], rng.randrange(w - n + 1))
    if op == "concat":
        parts = [sym(rng.choice((1, 3, 8, 16, 31, 32, 64))) for _ in range(rng.randrange(2, 5))]
        return b._raw("concat", sum(p.w for p in parts), parts)
    if op == "lut":
        n, data = rng.choice((1, 2, 4, 8, 16)), rng.randbytes(rng.choice((1, 16, 40, 256)))
        return b._raw("lut", 8 * n, [sym(rng.choice((8, 64)))], (data.hex()[:16], data))
    if op == "select":
        return b._raw("select", 8, [sym(64)], f"mem{rng.randrange(2)}")
    return b._raw(op, 1 if op in ("ult", "slt") else w, [sym(w), sym(w)])


ALL = ("lin", "xor", "ite", "eq0", "zext", "sext", "ext", "concat", "lut", "select", *BINARY)


def rows_for(b, rng, n, first=0):
    """Rows that say what most symbols are, with edge values. The others are left to `Inputs.symbol`."""
    syms = [t for t in b.table.values() if t.op == "sym"]
    return [{"*": first + j, **{t.val: edge(rng, t.w) for t in syms if rng.random() < 0.9}} for j in range(n)]


class OldInputs(terms.Inputs):
    """The Python of terms.py, whatever is installed."""
    where, truth, column = evis_accel._where, evis_accel._truth, evis_accel._column


def give(b, rows):
    """These rows become the samples of the Builder, in the library."""
    b.samples = terms.Inputs(rows)
    evis_accel._of(b)
    return b.samples


class Case(unittest.TestCase):
    def setUp(self):
        evis_accel.install()
        self.addCleanup(evis_accel.uninstall)


class Operators(Case):
    def test_every_operator_in_every_width(self):
        """More than 100,000 single results: each operator, widths 1 to 128 and results of up to 256 bits, on edge values."""
        rng, values = random.Random(13), 0
        for seed in range(6):
            b = terms.Builder()
            ts = [raw_term(b, rng, op, w) for op in ALL for w in WIDTHS for _ in range(2)]
            rows = rows_for(b, rng, 40)
            give(b, rows)
            old = OldInputs(rows)
            for t in ts:
                self.assertEqual(b.samples.column(t), old.column(t), (t, [a.w for a in t.args]))
                self.assertEqual(b.samples.truth(t), old.truth(t), t)
                values += len(rows)
        self.assertGreater(values, 100000)

    def test_edges_by_name(self):
        """The cases that go wrong most easily, each against `terms.evaluate` and against what it has to be."""
        for w in (8, 32, 64, 128):
            m, low, high = terms.mask(w), 1 << w - 1, (1 << w - 1) - 1
            for op, x, y, want in (("sdiv", low, m, low), ("srem", low, m, 0), ("sdiv", low, 0, 1), ("sdiv", high, 0, m), ("srem", low, 0, low), ("udiv", 5, 0, m), ("urem", 5, 0, 5),
                                   ("shl", 1, w, 0), ("shl", 1, m, 0), ("shl", 1, w - 1, low), ("lshr", m, w, 0), ("ashr", low, w, m), ("ashr", low, m, m), ("ashr", high, m, 0), ("mul", m, m, 1)):
                b = terms.Builder()
                a = [b.sym("x", w), b.sym("y", w)]
                t = b._raw(op, w, a)
                give(b, [{"*": 0, "x": x, "y": y}])
                self.assertEqual(terms.evaluate(op, w, None, a, [x, y]), want, (op, w))
                self.assertEqual(b.samples.column(t), [want], (op, w))
                self.assertEqual(verify.falsified(b, [], b.eq(a[0], a[0])), False)


class Wide(Case):
    def test_more_than_128_bits(self):
        """Python keeps these values, and the library waits for them: constants, sums, choices, and what is cut out of them."""
        b = terms.Builder()
        x, c = b.sym("x", 64), b._raw("const", 200, (), (1 << 199) + 5)
        wide = b._raw("zext", 200, [x])
        ts = [c, wide, b._raw("lin", 200, [wide, c], (7, (3, 1))), b._raw("ite", 200, [b._raw("eq0", 1, [x]), c, wide])]
        ts += [b._raw("ext", 64, [t], 100) for t in ts] + [b._raw("eq0", 1, [t]) for t in ts] + [b._raw("ult", 1, [t, c]) for t in ts]
        for order in (ts, ts[::-1]):
            rows = [{"*": j, "x": v} for j, v in enumerate((0, 1, 5, terms.mask(64), 1 << 63))]
            new, old = give(b, list(rows)), OldInputs(list(rows))
            for again in range(2):
                for t in order:
                    self.assertEqual((new.column(t), new.truth(t)), (old.column(t), old.truth(t)), t)
                new.rows += rows
                old.rows += rows


def grow(b, rng, n):
    """A DAG through the rewriter: every operator of the schema that it is made for, on terms that share a lot."""
    pool = [b.sym(f"a{i}", w) for i, w in enumerate((1, 8, 8, 16, 32, 32, 64, 64, 64, 128))] + [b.sym("global:t", 64), b.sym("global:u", 64), b.sym("K", 64)]
    ops = ("add", "sub", "mul", "and", "or", "xor", "udiv", "urem", "sdiv", "srem", "shl", "lshr", "ashr", "umin", "smax", "uadd_sat", "ssub_sat", "umul_ov", "smul_ov", "fshl", "ctpop", "cttz", "bswap",
           "eq", "ult", "slt", "ite", "zext", "sext", "trunc", "select", "lut", "crc32c")
    while len(pool) < n:
        x, op = rng.choice(pool), rng.choice(ops)
        y = rng.choice([t for t in pool if t.w == x.w] + [b.const(x.w, edge(rng, x.w))] * 2)
        if op in ("eq", "ult", "slt"):
            t = b.apply(op, 1, [x, y])
        elif op == "ite":
            t = b.ite(rng.choice([t for t in pool if t.w == 1]), x, y)
        elif op in ("zext", "sext"):
            t = b.apply(op, rng.choice([w for w in (8, 16, 32, 64, 128, 200) if w >= x.w]), [x]) if x.w <= 128 else x
        elif op == "trunc":
            t = b.ext(x, 0, rng.randrange(1, x.w + 1))
        elif op == "select":
            t = b.select("m", b.ext(b.zext(x, 200), 0, 64)) if x.w <= 64 else x
        elif op == "lut":
            t = b.lut(bytes(range(7, 107)), 4, b.zext(b.ext(x, 0, min(x.w, 7)), 64))
        elif op == "crc32c":
            t = b.apply(op, 32, [y, b.ext(x, 0, 8)]) if x.w == 32 else x
        elif op == "fshl":
            t = b.apply(op, x.w, [x, y, y]) if x.w > 1 else x
        elif op in ("umul_ov", "smul_ov"):
            t = b.apply(op, 1, [x, y]) if 1 < x.w <= 128 else x
        elif op == "ctpop":
            t = b.apply(op, x.w, [x]) if x.w == 8 else x
        elif op in ("cttz", "bswap"):
            t = b.apply(op, x.w, [x]) if x.w in (16, 32) else x
        else:
            t = b.apply(op, x.w, [x, y]) if x.w > 1 or op in ("and", "or", "xor") else x
        pool.append(t)
    return pool


class Graphs(Case):
    def both(self, rows):
        return terms.Inputs(rows), OldInputs(rows)

    def test_random_graphs_as_rows_are_added(self):
        """The same answers whatever is asked first, while rows are added in between, and in the same order of globals."""
        for seed in range(30):
            rng = random.Random(seed)
            b = terms.Builder()
            pool = grow(b, rng, 220)
            new = give(b, rows_for(b, rng, rng.choice((1, 12, 63, 64, 65))))
            old = OldInputs(list(new.rows))
            bits = [t for t in pool if t.w == 1]
            for step in range(40):
                what = rng.randrange(5)
                if what == 0:
                    more = rows_for(b, rng, rng.choice((1, 2, 70)), len(new.rows))
                    new.rows += more
                    old.rows += more
                elif what == 1:
                    t = rng.choice(pool)
                    self.assertEqual(new.column(t), old.column(t), (seed, t))
                elif what == 2:
                    t = rng.choice(pool)
                    self.assertEqual(new.truth(t), old.truth(t), (seed, t))
                elif what == 3:
                    ts = rng.choices(bits, k=rng.randrange(5))
                    self.assertEqual(new.where(ts), old.where(ts), seed)
                else:
                    hyps, goal = rng.choices(bits, k=rng.randrange(6)), rng.choice(bits)
                    left = ~old.truth(goal) & (1 << len(old.rows)) - 1  # verify.falsified as it was
                    for h in hyps:
                        if not left:
                            break
                        left &= old.truth(h)
                    self.assertEqual(verify.falsified(b, hyps, goal), bool(left), seed)
                self.assertEqual(new.globals, old.globals, seed)
            pool += grow(b, rng, 40)  # terms that came later
            for t in pool[-40:]:
                self.assertEqual(new.column(t), old.column(t), (seed, t))

    def test_other_inputs_find_their_builder(self):
        """`Inputs(rows).where(ts)` does not say which Builder the terms are from, and two Builders give the same numbers."""
        rng = random.Random(5)
        one, two = terms.Builder(), terms.Builder()
        x, y = one.sym("x", 8), two.sym("y", 16)
        self.assertEqual(x.id, y.id)
        for b in (one, two):
            evis_accel._of(b)
        rows = [{"*": j, "x": rng.getrandbits(8), "y": rng.getrandbits(16)} for j in range(50)]
        for t in (x, y, x, y):
            new, old = self.both(rows)
            self.assertEqual(new.column(t), old.column(t))
            self.assertIn("native", vars(new))
        stray = terms.Builder().sym("z", 8)  # no arena: the old way
        new, old = self.both(rows)
        self.assertEqual((new.column(stray), new.truth(stray), new.where([stray, stray])), (old.column(stray), old.truth(stray), old.where([stray, stray])))
        self.assertNotIn("native", vars(new))

    def test_interrupted(self):
        """The alarm of census.limited can go off anywhere. Afterwards the same Builder is asked again."""
        rng = random.Random(8)
        for stop in range(1, 40, 3):
            b = terms.Builder()
            pool = grow(b, rng, 120)
            count, symbol = itertools.count(1), terms.Inputs.symbol

            def late(me, row, t):
                if next(count) == stop:
                    raise TimeoutError
                return symbol(me, row, t)
            old = OldInputs(b.samples.rows)
            evis_accel._of(b)
            terms.Inputs.symbol = late
            try:
                for t in pool:
                    b.samples.column(t)
            except TimeoutError:
                pass
            finally:
                terms.Inputs.symbol = symbol
            for t in reversed(pool):
                b.samples.column(t)
            old.globals = dict(b.samples.globals)  # an interruption may change the order in which they come up, in the old code too
            for t in pool:
                self.assertEqual(b.samples.column(t), old.column(t), stop)

    def test_memory_is_given_back(self):
        def used():
            return int(Path("/proc/self/statm").read_text().split()[1]) * 4 // 1024
        rng = random.Random(1)
        for i in range(60):
            b = terms.Builder()
            t = b.sym("x", 64)
            for j in range(400):
                t = b._raw("mul", 64, [t, b.sym(f"y{j % 7}", 64)])
            give(b, rows_for(b, rng, 1000))
            b.samples.truth(t)
            b = None
            if i == 20:
                before = used()
        self.assertLess(used() - before, 25, "MB")


class Size(Case):
    def test_remembering_is_not_seen(self):
        """`size` with a memory and without, on a region whose `whole` and `said` change in between."""
        evis_accel.uninstall()
        b = terms.Builder()
        rng = random.Random(3)

        def reader():
            r = laws.Reader.__new__(laws.Reader)
            r.b, r.results, r.said, r.names = b, {}, {}, {}
            r.kinds = {t.id: "fresh" for t in b.table.values() if t.op == "sym" and t.val.startswith("a")}
            r.whole = {}
            return r
        pool = [t for t in grow(b, rng, 300) if t.args]
        changes = []
        for _ in range(300):
            t = rng.choice(pool)
            changes.append(rng.choice((("size", rng.choices(pool, k=2)), ("said", t.id), ("whole", t), ("again", t.id), ("drop", t.id), ("size", [t]))))

        def go():
            b.kinds.clear()
            r, out = reader(), []
            for what, x in changes:
                if what == "size":
                    out.append(sorted(r.size(x)))
                elif what == "said":
                    r.said = {x: "v0"} if len(r.said) % 2 == 0 else {}
                elif what == "whole":
                    r.whole.setdefault(x.id, ("word", x.args[:1]))
                elif what == "again":
                    old, r.whole[x] = r.whole.get(x), ("other", ())
                    r.whole.pop(x)
                    r.whole |= {x: old} if old else {}
                else:
                    r.whole.pop(x, None)
            return out, dict(b.kinds)
        plain = go()
        evis_accel.install()
        self.assertEqual(go(), plain)
        self.assertGreater(len({str(x) for x in plain[0]}), 20)


class Switch(unittest.TestCase):
    def test_on_and_off(self):
        from pare_contract import cases, mixers, varlen
        before = [vars(m)["falsified"] for m in (verify, laws, cases, mixers, varlen)], dict(vars(terms.Inputs)), laws.Reader.size
        evis_accel.install()
        evis_accel.install()
        self.assertTrue(all(vars(m)["falsified"] is evis_accel.falsified for m in (verify, laws, cases, mixers, varlen)))
        evis_accel.uninstall()
        after = [vars(m)["falsified"] for m in (verify, laws, cases, mixers, varlen)], dict(vars(terms.Inputs)), laws.Reader.size
        self.assertEqual(before, after)

    def test_build(self):
        """From nothing in under two seconds, and for the machine it runs on. The result with every instruction of this CPU says the same."""
        with tempfile.TemporaryDirectory() as d:
            for flags in ("", "-C target-cpu=native"):
                start = time.monotonic()
                subprocess.run(["bash", evis_accel.HERE / "build.sh"], check=True, capture_output=True, env={**os.environ, "EVIS_ACCEL_OUT": f"{d}/x.so", "EVIS_ACCEL_FLAGS": flags})
                self.assertLess(time.monotonic() - start, 2 if not flags else 10)
            many = [subprocess.Popen(["bash", evis_accel.HERE / "build.sh"], stdout=subprocess.DEVNULL, env={**os.environ, "EVIS_ACCEL_OUT": f"{d}/y.so"}) for _ in range(3)]  # workers that start at once
            self.assertEqual([p.wait() for p in many], [0, 0, 0])
            self.assertEqual(sorted(os.listdir(d)), ["x.so", "y.so"])
            r = subprocess.run([sys.executable, "-B", __file__, "Operators", "Graphs.test_random_graphs_as_rows_are_added"], env={**os.environ, "EVIS_ACCEL_OUT": f"{d}/x.so"}, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])


class Discovery(unittest.TestCase):
    def test_slice(self):
        """A few regions of the Train slice, step by step (`bench.py parity`), if the slice was picked."""
        from evis_accel import bench
        if not bench.SLICE.exists() or not (bench.WORK / "costs.json").exists():
            self.skipTest("no slice: tools/evis_accel/bench.py pick PROFILE.json")
        r = subprocess.run([sys.executable, "-B", bench.__file__, "parity", "--most", "0.35"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
        self.assertIn('"differ": 0', r.stdout)


if __name__ == "__main__":
    unittest.main()
