#!/usr/bin/env python3
"""Does the native code of tools/pare_x86_core/smt_emit.py say what the Python says that it stands for?

    python3 -B tools/test_evis_wc_rust_symex.py [-v] [class ...]

    Build        without a warning, only from the sources that smt_emit.py knows, and what happens if that is not possible
    References   what the native code stands for has not been changed since, and what happens if it was
    Memory       thousands of sessions and terms come and go: nothing stays, and valgrind sees no bad access
    Terms        every function of z3-py that is replaced, on random operands and on those that it leaves to Python: the same node, the same class, the same error
    Walkers      Printer, Symbols, affine_zero: the same text byte for byte. Evaluator, FastEvaluator: the same numbers, and those of Z3's own rewriter
    Processor    check_instructions: the same trials with the same random numbers, and rules that are wrong are found
    Mutants      kernels with a mistake in them: both solvers have to say `sat`, for the same query as without the native code
    Contracts    Layer 1: the cases of the undef and poison audit get the same verdicts in every mode
    Modes        EVIS_RUST_SYMEX, and that nobody can take a difference for a refusal
"""
import ctypes
import gc
import json
import os
import random
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
os.environ["EVIS_RUST_SYMEX"] = "1"
os.environ["EVIS_NO_PROOF_CACHE"] = "1"  # every question is asked
import iced_x86 as iced  # noqa: E402
import z3 as z  # noqa: E402

from pare_x86_core import elf, fast_reject, model_check as mc, smt_emit as N, solver as S  # noqa: E402
from pare_opt_x86.proofs import I, X  # noqa: E402  copies of inductive.py and x86sem.py with more instructions

WIDTHS = (1, 2, 7, 8, 9, 16, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 256, 300, 512)
OLD = N.ORIGINAL
N.adopt(vars(I))


def edge(rng, w):
    m = (1 << w) - 1
    return rng.choice((0, 1, 2, m, m - 1, 1 << w - 1, (1 << w - 1) - 1, w, w - 1, w + 1, 1 << rng.randrange(w), rng.getrandbits(w), rng.getrandbits(w), rng.getrandbits(max(1, w // 2)))) & m


def grow(rng, n, widths=(8, 32, 64), arrays=False, constants=False):
    """n random terms on top of each other, bit vectors and truth values, with every operator that the native code knows"""
    leaf = (lambda i, w: S.bv(edge(rng, w), w)) if constants else (lambda i, w: z.BitVec(f"x{i}.{w}", w))
    bvs = {w: [leaf(i, w) for i in range(3)] + [S.bv(edge(rng, w), w)] for w in widths}
    truths = [z.BoolVal(rng.random() < 0.5) if constants else z.Bool("p"), z.BoolVal(True), z.BoolVal(False)]
    memory = [z.Array("m", z.BitVecSort(widths[0]), z.BitVecSort(8))]
    out = []
    for _ in range(n):
        w = rng.choice(list(bvs))
        some = bvs[w][-6:] + rng.choices(bvs[w], k=2)
        x, y, c, d = rng.choice(some), rng.choice(some), rng.choice(truths), rng.choice(truths)
        kind = rng.randrange(33 if arrays else 31)
        t = (lambda: x + y, lambda: x - y, lambda: x * y, lambda: x & y, lambda: x | y, lambda: x ^ y, lambda: ~x, lambda: -x, lambda: x << y, lambda: z.LShR(x, y), lambda: x >> y,
             lambda: z.If(c, x, y), lambda: z.Concat(x, y), lambda: z.Extract(h := rng.randrange(w), rng.randrange(h + 1), x), lambda: z.ZeroExt(rng.randrange(1, 40), x),
             lambda: z.SignExt(rng.randrange(1, 40), x), lambda: x == y, lambda: x != y, lambda: x < y, lambda: x <= y, lambda: x > y, lambda: x >= y, lambda: z.ULT(x, y), lambda: z.ULE(x, y),
             lambda: z.UGT(x, y), lambda: z.UGE(x, y), lambda: z.And(c, d, x == y), lambda: z.Or(c, d), lambda: z.Not(c), lambda: z.Implies(c, d), lambda: z.Xor(c, d),
             lambda: z.Select(memory[-1], bvs[widths[0]][0]), lambda: memory.append(z.Store(memory[-1], rng.choice(bvs[widths[0]]), z.BitVec("byte", 8))) or z.Select(memory[-1], bvs[widths[0]][1]))[kind]()
        (truths if z.is_bool(t) else bvs.setdefault(t.size(), [leaf(0, t.size())])).append(t)
        out.append(t)
    return out


def child(code, mode="1", **more):
    """A process of its own with this mode"""
    return subprocess.run([sys.executable, "-B", "-c", "import sys; sys.path.insert(0, 'tools')\n" + code], cwd=TOOLS.parent, capture_output=True, text=True, env={**os.environ, "EVIS_RUST_SYMEX": mode, **more})


class Case(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(N.native, "the library is not there")

    def alike(self, name, ours, reference, *args, **more):
        """Both do the same: a value, or an error. Returns the value, None for an error"""
        a, b = N._outcome(ours, args, more), N._outcome(reference, args, more)
        self.assertEqual(a[0], b[0], (name, N.shown(args), N.shown(a[1:3]), N.shown(b[1:3])))
        if a[0] == "raises":
            self.assertEqual(a[1:3], b[1:3], name)
            return None
        self.assertTrue(N.same(a[1], b[1]), (name, N.shown(args), N.shown(a[1]), N.shown(b[1])))
        return a[1]


class Build(unittest.TestCase):
    def test_no_warnings_and_known_sources(self):
        self.assertEqual(N.sources(), N.SOURCES, "tools/evis_accel/src was changed: SOURCES in smt_emit.py has to be this digest")
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "libevis_accel.so"
            r = subprocess.run(["bash", TOOLS / "evis_accel/build.sh"], capture_output=True, text=True, env={**os.environ, "EVIS_ACCEL_OUT": str(out), "EVIS_ACCEL_FLAGS": "-D warnings"})
            self.assertEqual((r.returncode, r.stderr), (0, ""))
            self.assertIn(N.SOURCES.encode(), out.read_bytes())

    def test_unit_tests_of_the_sources(self):
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(["rustc", "--edition", "2024", "--test", "-O", "-D", "warnings", "--crate-name", "evis_accel", "-o", f"{td}/unit", TOOLS / "evis_accel/src/lib.rs"], check=True)
            r = subprocess.run([f"{td}/unit"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout)
            self.assertIn("2 passed; 0 failed", r.stdout)

    def test_a_library_from_other_sources_is_not_used(self):
        show = "from pare_x86_core import smt_emit as N, x86sem as X, solver as S; print(N.native, X.extract is S.extract, S.bv(300, 8))"
        with tempfile.TemporaryDirectory() as td:
            other = Path(td) / "libevis_accel.so"
            other.write_bytes(N.LIBRARY.read_bytes().replace(N.SOURCES.encode(), b"0" * 64))
            nothing = dict(EVIS_ACCEL_OUT=str(other), PATH=td)  # and no rustc
            r = child(show, "1", **nothing)
            self.assertEqual(r.stdout, "None True 44\n", r.stderr)
            self.assertIn("no rustc", r.stderr)
            self.assertEqual((child(show, "", **nothing).stdout, child(show, "", **nothing).stderr), ("None True 44\n", ""))
            self.assertIn("RuntimeError", child(show, "verify", **nothing).stderr)
            r = child(show, "1", EVIS_ACCEL_OUT=str(other))  # built again
            self.assertIn("evis_z3", r.stdout, r.stderr)
            self.assertIn(N.SOURCES.encode(), other.read_bytes())


class References(unittest.TestCase):
    """The Python that the native code stands for: if somebody changes that, the native code steps aside"""
    def test_the_digests(self):
        self.assertEqual({n: N.reference(n) for n in N.REFERENCES}, N.REFERENCES)

    def test_what_counts(self):
        edits = {"solver.py": (("def lines(self, term", "def lines(self,  term", True), ("def as_text(", "def  as_text(", False), ("def from_bytes(", "def  from_bytes(", True), ("\n_OPS", "\n_OPS ", True)),
                 "inductive.py": (("def require_affine(", "def  require_affine(", True), ("class Bounded", "class  Bounded", False)), "model_check.py": (("rng.randbytes(PAGE)", "rng.randbytes( PAGE)", True),)}
        where, seen = N.__file__, 0
        try:
            for name, rows in edits.items():
                text = Path(where).with_name(name).read_text()
                for old, new, counts in rows:
                    with tempfile.TemporaryDirectory() as d, self.subTest(name, old=old):
                        self.assertIn(old, text)
                        N.__file__ = f"{d}/smt_emit.py"
                        Path(d, name).write_text(text.replace(old, new))
                        N.reference.cache_clear()
                        seen += 1
                        self.assertEqual(N.reference(name) != N.REFERENCES[name], counts)
        finally:
            N.__file__ = where
            N.reference.cache_clear()
        self.assertEqual(seen, 7)

    def test_who_steps_aside(self):
        show = """
from pare_x86_core import inductive as I, model_check as mc, x86sem
from pare_x86_audit import binary_check
I.Obligations(I.Program(b"\\xc3"), "p")
print(N.native is not None, "smt_emit" in I.affine_zero.__module__, "smt_emit" in binary_check.private("pare_x86_core.model_check").check_instructions.__module__)"""
        for name, want in (("z3.py", "False False False"), ("solver.py", "False False False"), ("fast_reject.py", "False False False"), ("inductive.py", "True False True"), ("model_check.py", "True True False")):
            for mode in ("", "1", "verify"):
                r = child(f"from pare_x86_core import smt_emit as N\nN.REFERENCES[{name!r}] = 'other'" + show, mode)
                self.assertEqual(r.stdout.strip(), "True True True" if mode == "verify" else want, (name, mode, r.stderr[-800:]))
                self.assertEqual(f"{name}: changed" in r.stderr, mode != "verify")


class Memory(Case):
    @staticmethod
    def z3_bytes():
        return z.Z3_get_estimated_alloc_size()

    def steady(self, work, times):
        """`work` many times: neither Z3 nor the process has more in the end than after the first tenth"""
        ctx = z.main_ctx()
        for i in range(times):
            if i == times // 10:
                gc.collect()
                before = self.z3_bytes(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, sys.getrefcount(ctx), sys.getrefcount(N.native)
            work(i)
        gc.collect()
        after = self.z3_bytes(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, sys.getrefcount(ctx), sys.getrefcount(N.native)
        self.assertLess(after[0] - before[0], 200_000, "Z3 holds terms that nobody has")
        self.assertLess(after[1] - before[1], 6_000, "KiB")
        self.assertEqual(after[2:], before[2:])

    def test_sessions_come_and_go(self):
        rng = random.Random(1)
        terms = grow(rng, 60)
        truth = next(t for t in reversed(terms) if z.is_bool(t))

        def work(i):
            t = terms[i % len(terms)]
            printer, symbols, run, fast = S.Printer(), S.Symbols(), S.Evaluator([t, truth]), fast_reject.FastEvaluator()
            printer.lines(t), printer.query(truth)
            run.run({n: 1 for n in symbols(t) | symbols(truth)})
            fast.refuted(truth)
            del printer, symbols, run, fast
        self.steady(work, 12_000)

    def test_terms_come_and_go(self):
        def work(i):
            x, y = z.BitVecs(f"a{i % 40} b{i % 40}", 64)  # Z3 never forgets a name
            t = z.If(x == y, S.extract(40, 3, z.Concat(x, y)), S.bv(-i, 38)) ^ z.BitVecVal(i, 38)
            t.children(), t.decl().kind(), t.arg(0).size(), S.from_bytes([S.byte_of(x, k) for k in range(8)])
            for wrong in (lambda: x + z.BitVec("c", 32), lambda: S.extract(3, 9, x), lambda: z.Extract(64, 0, x), lambda: x.arg(5)):
                try:
                    wrong()
                except z.Z3Exception:
                    pass
        self.steady(work, 10_000)

    def test_a_term_lives_as_long_as_somebody_has_it(self):
        x = z.BitVec("only here", 64) + 12345
        printer, inner = S.Printer(), x.arg(0)
        text = printer.lines(x)
        del x
        gc.collect()
        for i in range(2000):  # whatever was free is something else now
            z.BitVec(f"filler {i}", 64) * i
        self.assertEqual((inner.sexpr(), inner.decl().name()), ("|only here|", "only here"))
        self.assertEqual(printer.lines(inner + 12345), text)

    def test_other_contexts(self):
        ctx = z.Context()
        x, y = z.BitVec("x", 64, ctx), z.BitVec("x", 64)
        printer, symbols = S.Printer(), S.Symbols()
        self.assertEqual(printer.query(x == 3), printer.query(y == 3))
        self.assertEqual(symbols(x), symbols(y))
        self.assertTrue(S.extract(7, 0, x).ctx is ctx)
        del x, printer, symbols, ctx
        gc.collect()

    def test_valgrind(self):
        """A run through everything that is native, with every access to memory watched"""
        if not shutil.which("valgrind"):
            self.skipTest("no valgrind")
        code = """
import random, sys
sys.path.insert(0, "tools")
import test_evis_wc_rust_symex as T
from pare_x86_core import solver as S, fast_reject, inductive as I, smt_emit as N
assert N.native
rng = random.Random(5)
terms = T.grow(rng, 40, (8, 65))
p, s, f = S.Printer(), S.Symbols(), fast_reject.FastEvaluator()
for t in terms:
    p.lines(t); s(t); S.Evaluator([t]).run({n: 1 for n in s(t)}); t.children()
    if T.z.is_bool(t): f.refuted(t)
try: S.extract(9, 99, terms[0])
except Exception: pass
N.native.affine(T.z.BitVec("a", 64) ^ T.z.BitVec("a", 64), 256)
print("done")
"""
        with tempfile.TemporaryDirectory() as td:
            r = subprocess.run(["valgrind", "--quiet", "--undef-value-errors=no", f"--log-file={td}/log", sys.executable, "-B", "-c", code], cwd=TOOLS.parent, capture_output=True, text=True,
                               env={**os.environ, "PYTHONMALLOC": "malloc", "EVIS_RUST_SYMEX": "1"})
            log = Path(td, "log").read_text()
            self.assertEqual((r.returncode, r.stdout), (0, "done\n"), r.stderr[-2000:] + log[-3000:])
            self.assertNotRegex(log, r"(?s)Invalid (read|write|free).{0,1500}libevis_accel")


class Terms(Case):
    def operands(self, rng, w):
        """Plain ones, and all sorts of others"""
        x, y = z.BitVecs(f"u{w} v{w}", w)
        return rng.choice((x, y, x, y, x + y, S.bv(edge(rng, w), w), S.bv(edge(rng, w), w), edge(rng, w), -1, 1 << w, True, None, "7", 1.5, z.BitVec("other", w + 1), z.Bool("p"), z.Int("i"), z.FP("f", z.Float32())))

    def test_operators(self):
        rng = random.Random(2)
        names = [n for n in N.native.replacements() if n.startswith("BitVecRef.__") and n != "BitVecRef.__invert__"] + ["ExprRef.__eq__", "LShR", "eq"]
        done = 0
        for _ in range(4000):
            w, name = rng.choice(WIDTHS), rng.choice(names)
            x, y = rng.choice((z.BitVec(f"u{w}", w), S.bv(edge(rng, w), w))), self.operands(rng, w)
            ours = getattr(z, name) if "." not in name else vars(getattr(z, name.split(".")[0]))[name.split(".")[1]]
            done += self.alike(name, ours, OLD[name], x, y) is not None
        self.assertGreater(done, 2000)

    def test_makers(self):
        rng, p, q = random.Random(3), z.Bool("p"), z.Bool("q")
        for _ in range(2500):
            w = rng.choice(WIDTHS)
            x, y, c = self.operands(rng, w), self.operands(rng, w), rng.choice((p, q, p == q, z.BoolVal(True), True, x if (x := self.operands(rng, w)) is not None else p))
            hi, lo, n = rng.randrange(-1, w + 2), rng.randrange(-1, w + 1), rng.choice((0, 1, 8, 77, -1))
            self.alike("If", z.If, OLD["If"], c, x, y)
            self.alike("Concat", z.Concat, OLD["Concat"], x, y, x)
            self.alike("Concat", z.Concat, OLD["Concat"], [x, y])
            self.alike("Extract", z.Extract, OLD["Extract"], hi, lo, x)
            self.alike("ZeroExt", z.ZeroExt, OLD["ZeroExt"], n, x)
            self.alike("SignExt", z.SignExt, OLD["SignExt"], n, x)
            self.alike("And", z.And, OLD["And"], *rng.choices((p, q, c, p == q), k=rng.randrange(4)))
            self.alike("And", z.And, OLD["And"], rng.choices((p, q, p == q), k=rng.randrange(4)))
            self.alike("BitVecVal", z.BitVecVal, OLD["BitVecVal"], rng.choice((edge(rng, w), -edge(rng, w), 1 << w, "12", True, 2.0)), rng.choice((w, w, w, 0, z.BitVecSort(w))))
            for name in ("is_bv_value", "is_true", "is_false"):
                self.alike(name, getattr(z, name), OLD[name], x)
                self.alike(name, getattr(z, name), OLD[name], c)
        self.alike("If", z.If, OLD["If"], a=p, b=p, c=q)  # by name

    def test_parts(self):
        rng = random.Random(4)
        terms = [t for w in ((8, 32, 64), (65, 128), (1, 256)) for t in grow(rng, 250, w, arrays=True)]
        f, g = z.Function("f", z.BitVecSort(8), z.BitVecSort(8)), z.FP("f", z.Float32())
        terms += [f(z.BitVec("a", 8)), g + g, z.ForAll([z.BitVec("k", 8)], z.BitVec("k", 8) == 3), z.Int("i") + 1, z.K(z.BitVecSort(8), S.bv(1, 8)), z.StringVal("s")]
        for t in terms:
            for name in ("children", "num_args", "decl", "kind", "get_id"):
                got = self.alike(name, vars(z.ExprRef)[name], OLD["ExprRef." + name], t)
                if name == "decl" and got is not None:
                    self.alike("kind", got.kind, lambda: OLD["FuncDeclRef.kind"](got))  # noqa: B023
            for i in (0, 1, 9, -1, True, None):
                self.alike("arg", t.arg, lambda i: OLD["ExprRef.arg"](t, i), i)  # noqa: B023
            if z.is_bv(t):
                self.alike("size", t.size, lambda: OLD["BitVecRef.size"](t))  # noqa: B023
            if z.is_bv_value(t):
                self.alike("as_long", t.as_long, lambda: OLD["BitVecNumRef.as_long"](t))  # noqa: B023
            self.alike("_to_expr_ref", z.z3._to_expr_ref, OLD["_to_expr_ref"], t.ast, t.ctx)

    def test_of_solver(self):
        """extract, byte_of, from_bytes, bv: through concatenations, extensions and extractions"""
        rng = random.Random(5)
        pool = [z.BitVec(f"s{i}", w) for i, w in enumerate((8, 16, 64, 256))] + [S.bv(rng.getrandbits(256), 256), S.bv(7, 32)]
        for _ in range(1500):
            x, y = rng.choice(pool), rng.choice(pool)
            w = x.size()
            pool.append(rng.choice((lambda: z.Concat(x, y), lambda: z.ZeroExt(rng.randrange(0, 70), x), lambda: x, lambda: S.extract(hi := rng.randrange(w), rng.randrange(hi + 1), x)))())
            if pool[-1].size() > 2000:
                pool.pop()
            x = pool[-1]
            hi, lo = sorted((rng.randrange(x.size()), rng.randrange(x.size())), reverse=True)
            for args in ((hi, lo, x), (x.size() - 1, 0, x), (lo, hi, x), (x.size(), 0, x), (hi, lo, 5)):
                self.alike("extract", S.extract, OLD["extract"], *args)
            self.alike("byte_of", S.byte_of, OLD["byte_of"], x, rng.randrange(x.size() // 8 + 2))
            self.alike("from_bytes", S.from_bytes, OLD["from_bytes"], rng.choices(pool, k=rng.randrange(5)))
            self.alike("from_bytes", S.from_bytes, OLD["from_bytes"], tuple(rng.choices(pool, k=3)))
            w = rng.choice(WIDTHS)
            for v in (edge(rng, w), -edge(rng, w), rng.getrandbits(w + 9), rng.getrandbits(5000), -rng.getrandbits(5000), True):
                self.alike("bv", S.bv, OLD["bv"], v, w)
        self.alike("bv", S.bv, OLD["bv"], -3)

    def test_new_objects_are_like_the_old_ones(self):
        x = z.BitVec("x", 64)
        for t in (x + 1, S.bv(3), z.And(x == 1, x == 2), S.extract(7, 0, x), (x + 1).arg(1), (x + 1).decl()):
            self.assertEqual(set(vars(t)), {"ast", "ctx"})
            self.assertIs(type(t.ast), z.FuncDecl if isinstance(t, z.FuncDeclRef) else z.Ast)
            self.assertEqual(sys.getrefcount(t), 3)  # `t`, the tuple, the argument
        t = x + 1
        t.__del__()  # gives its reference back, and only once
        self.assertIsNone(t.ast)
        t.__del__()


class Walkers(Case):
    def same_everywhere(self, terms):
        ours, reference, symbols, names = S.Printer(), N._Printer(), S.Symbols(), N._Symbols()
        for t in terms:
            self.alike("lines", ours.lines, reference.lines, t)
            self.alike("lines", ours.lines, reference.lines, t, False)
            self.alike("symbols", symbols, names, t)
            if z.is_bool(t):
                self.alike("query", ours.query, reference.query, t)

    def test_texts(self):
        rng, before = random.Random(6), N.STATS["left to Python"]
        for widths in ((8, 32, 64), (1, 7), (65, 128, 300)):
            for arrays in (False, True):
                self.same_everywhere(grow(rng, 300, widths, arrays))
        self.assertEqual(N.STATS["left to Python"], before)

    def test_what_is_left_to_python(self):
        x, f = z.BitVec("x", 8), z.Function("f", z.BitVecSort(8), z.BitVecSort(8))
        a, b = z.Array("a", z.BitVecSort(8), z.BitVecSort(8)), z.Array("a2", z.IntSort(), z.BitVecSort(8))
        names = [z.BitVec(n, 8) + 1 for n in ("t0", "t12", "t_3", "ü", "two\nlines", "a|b", "", "t")]
        odd = [f(x) == x, a == a, z.If(x == 1, a, z.Store(a, x, x))[x] == 2, z.K(z.BitVecSort(8), x)[x] == 1, z.Select(b, z.IntVal(1)) == 1, z.fpIsNaN(z.FP("f", z.Float32())), z.Int("i") > 1,
               z.ForAll([x], x == 3), z.Distinct(x, x + 1, x + 2), z.UDiv(x, x + 1) == z.URem(x, z.BitVec("y", 8)), x / (x + 1) == 2, z.RotateLeft(x, 3) == 1, z.BVRedOr(x) == 1, z.Bool("p") == z.Bool("q")]
        self.same_everywhere([*names, *(n == 3 for n in names), *odd])

    def test_numbers(self):
        """Against the reference, and terms on constants against Z3's rewriter"""
        rng = random.Random(7)
        for widths in ((8, 32, 64), (1, 7, 65), (128, 300)):
            terms = grow(rng, 300, widths)
            ours, reference, names = S.Evaluator(terms), N._Evaluator(terms), {}
            self.assertIsNotNone(ours._native)
            for t in terms:
                names.update({n: int(n.split(".")[1]) if "." in n else 1 for n in N._Symbols()(t)})
            for _ in range(20):
                values = {n: edge(rng, w) for n, w in names.items()}
                self.assertEqual(ours.run(values), reference.run(values))
            terms = grow(rng, 300, widths, constants=True)
            for t, got in zip(terms, S.Evaluator(terms).run({})):
                want = z.simplify(t)
                self.assertEqual(got, want.as_long() if z.is_bv(t) else int(z.is_true(want)), t.sexpr())
        self.assertEqual(S.Evaluator([]).run({}), [])

    def test_numbers_that_are_refused(self):
        x, p = z.BitVec("x", 8), z.Bool("p")
        ours, reference = S.Evaluator([x + 1, p]), N._Evaluator([x + 1, p])
        for values in ({"x": 3, "p": True}, {"x": 3}, {}, {"x": 256, "p": 0}, {"x": -1, "p": 1}, {"x": 3, "p": 2}, {"x": 2.5, "p": 0}, {"x": True, "p": False}):
            self.alike("run", ours.run, reference.run, values)
        self.assertEqual((len(ours.code), ours.outputs), (len(reference.code), reference.outputs))  # whoever wants the program
        self.alike("Evaluator", lambda t: S.Evaluator(t).run({"x": 1}), lambda t: N._Evaluator(t).run({"x": 1}), [z.UDiv(x, x)])

        class Other(S.Evaluator):  # with a meaning of its own, as in meaning.py
            @staticmethod
            def _compile(node, children, slots):
                return (None, 77) if children else S.Evaluator._compile(node, children, slots)
        self.assertEqual(Other([x + 1]).run({"x": 1}), [77])

    def test_fast_reject(self):
        rng, found = random.Random(8), 0
        for widths in ((8, 32, 64), (1, 65, 300)):
            for arrays in (False, True):
                ours, reference = fast_reject.FastEvaluator(), N._FastEvaluator()
                for t in grow(rng, 500, widths, arrays):
                    for bad in (t,) if z.is_bool(t) else (t == S.bv(edge(rng, t.size()), t.size()), z.And(z.ULT(z.UDiv(t, t + 1), 3), z.URem(t, t ^ 5) == 1)):
                        got = ours.refuted(bad)
                        self.assertEqual(got, reference.refuted(bad), bad.sexpr())
                        found += got is not None
        self.assertGreater(found, 100)

    def test_affine(self):
        rng, a, b = random.Random(9), z.BitVec("a", 256), z.BitVec("b", 64)
        one, k = z.BitVec("w", 8), z.BitVec("k", 12)
        rows = [a ^ a, S.extract(63, 0, a) ^ b, ~b, z.Concat(b, S.extract(9, 2, a)), S.bv(5), S.bv(0), b & 0xFF00, b << 3, z.LShR(b, 60), b >> 1, b + b, -(b & 1), z.If(S.extract(0, 0, b) == 1, S.bv(3), S.bv(9)),
                z.SignExt(8, b), I.crc_update(S.bv(0, 32), [S.byte_of(a, i) for i in range(32)] + [one], 0x82F63B78, True), I.crc_update(z.BitVec("c", 32), [one], 0x04C11DB7, False),
                # and what is not affine, or not in whole bytes
                b & S.extract(63, 0, a), b + 1, b * 3, b << b, -b, -(b & 2), z.If(b == 1, S.bv(3), S.bv(9)), z.If(S.extract(0, 0, b) == 1, b, S.bv(9)), k ^ k, z.ZeroExt(4, k), b | 1, z.ZeroExt(63, S.extract(0, 0, b)) - b]
        for _ in range(60):
            rows.append(rng.choice(rows[:14]) if rng.random() < 0.2 else S.extract(63, 0, z.ZeroExt(64, rng.choice(rows[:10]))) ^ S.extract(63, 0, z.ZeroExt(64, rng.choice(rows[:14]))))
        refused = 0
        for i, t in enumerate(rows):
            ours, reference = N._Owes(), N._Owes()
            x = N._outcome(I.affine_zero, (ours, f"q{i}", t), {})
            y = N._outcome(I.affine_zero.reference, (reference, f"q{i}", t), {})
            self.assertEqual((x[0], x[1:3] if x[0] == "raises" else ours.queries), (y[0], y[1:3] if y[0] == "raises" else reference.queries), t.sexpr())
            self.assertEqual(ours.affine.keys(), reference.affine.keys())
            I.affine_zero(ours, "again", t)  # another path owes the same identity
            self.assertEqual(ours.queries, reference.queries)
            refused += x[0] == "raises"
        self.assertEqual(refused, 12)


class Processor(Case):
    @staticmethod
    def checker():
        """A copy of model_check.py, as the packages of the plugins make one"""
        from pare_x86_audit import binary_check
        copy = binary_check.private("pare_x86_core.model_check")
        copy.X = X
        return copy

    def both(self, encodings, trials, seed, rules=None):
        """[what the native loop says, what the reference says], for a copy of model_check.py with these rules"""
        before = {m: X._EXEC[m] for m in rules or {}}
        X._EXEC.update(rules or {})
        try:
            out = []
            for native in (True, False):
                copy = self.checker()
                self.assertIn("smt_emit", copy.check_instructions.__module__)
                if not native:
                    copy._own = None  # then every trial is one for Python
                out.append(copy.check_instructions(encodings, trials, seed=seed))
            return out
        finally:
            X._EXEC.update(before)

    def test_all_forms(self):
        code, _ = elf.assemble("forms", "\n".join(mc.forms()))
        encodings = mc.encodings_of(code)
        ours, reference = self.both(encodings, 12, 3)
        self.assertEqual(ours, reference)
        self.assertEqual(ours["mismatches"], [])
        self.assertGreater(ours["instructions"], 500)

    def test_the_loop_is_really_native(self):
        code, _ = elf.assemble("k", "add rax, rbx\nvpaddb ymm1, ymm2, ymmword ptr [rsi + 2*rdi + 5]\nmov dword ptr [rsp + 8], ecx\nshl rax, 3\nadc eax, ebx")
        seen, trial = [], N._trial
        N._trial = lambda *a: seen.append(a[-1]) or trial(*a)
        try:
            out = self.checker().check_instructions(mc.encodings_of(code), 100)
        finally:
            N._trial = trial
        self.assertEqual((out["instructions"], out["runs"], out["mismatches"], seen), (5, 530, [], [True] * 30))

    def test_the_same_random_numbers(self):
        """Verify mode runs the trials again in Python and wants the generator in the same state"""
        code, _ = elf.assemble("k", "vpermq ymm1, ymm2, 0x4e\nadd rax, qword ptr [rdi]\nvmovdqu ymmword ptr [rdi], ymm3\nsar ecx, 7\nshrx rax, rbx, rcx")
        N.CHECK = True
        try:
            before = N.STATS["compared"]
            self.assertEqual(self.checker().check_instructions(mc.encodings_of(code), 60)["mismatches"], [])
            self.assertGreaterEqual(N.STATS["compared"] - before, 300)
        finally:
            N.CHECK = False

    def test_signals_wait(self):
        """The kernel puts the frame of a signal on the stack, and that is the page with the data. A slow stub gives it time to: in Python this happens, in Rust it must not"""
        copy = self.checker()
        machine, rng, raw = copy.Machine(), random.Random(1), bytes.fromhex("488d00")  # lea rax, [rax]
        machine.install(b"\xf3\x90" * 200)
        ins = iced.Decoder(64, raw, ip=machine.ip).decode()
        model, came, handler = copy.Model(ins), [], signal.signal(signal.SIGPROF, lambda *_: came.append(1))
        signal.setitimer(signal.ITIMER_PROF, 0.001, 0.001)
        try:
            for _ in range(200):
                self.assertEqual(N._agree(copy, ins, model, machine, rng, 200), 200)
            ours, before = len(came), signal.pthread_sigmask(signal.SIG_BLOCK, [])
            wrong = sum(bool(N._trial(copy, ins, model, machine, rng)) for _ in range(20000))
        finally:
            signal.setitimer(signal.ITIMER_PROF, 0)
            signal.signal(signal.SIGPROF, handler)
            machine.close()
        self.assertGreater(ours, 20)
        self.assertEqual(before, set())
        self.assertGreater(wrong, 0)

    def test_wrong_rules_are_found(self):
        M, rule = iced.Mnemonic, dict(X._EXEC)
        flip = lambda f: lambda st, ins: (out := f(st, ins), st.set_reg(ins.op0_register, st.reg(ins.op0_register) ^ 1))[0]  # noqa: E731
        rows = {"a flipped bit": ("add rax, rbx", {M.ADD: flip(rule[M.ADD])}), "sar for shr": ("shr rax, 3", {M.SHR: rule[M.SAR]}), "sub for add": ("add ecx, edx", {M.ADD: rule[M.SUB]}),
                "a bit in a hundred": ("imul rax, rbx", {M.IMUL: lambda st, ins: (a := st.reg(ins.op0_register), b := st.reg(ins.op1_register), out := rule[M.IMUL](st, ins),
                                                                                 st.set_reg(ins.op0_register, st.reg(ins.op0_register) ^ z.If(z.And(a == 0, b != 0), S.bv(1), S.bv(0))))[2]}),
                "signed for unsigned": ("vpminub ymm1, ymm2, ymm3", {M.VPMINUB: rule[M.VPMINSB]} if M.VPMINSB in rule else {M.VPMINUB: rule[M.VPMAXUB]}),
                "other lanes": ("vpunpcklbw ymm1, ymm2, ymm3", {M.VPUNPCKLBW: rule[M.VPUNPCKHBW]})}
        for name, (asm, rules) in rows.items():
            with self.subTest(name):
                ours, reference = self.both(mc.encodings_of(elf.assemble("k", asm)[0]), 3000, 5, rules)
                self.assertEqual(ours, reference)
                self.assertEqual(len(ours["mismatches"]), 1)


# -- kernels with a mistake -----------------------------------------------------------------------------------------------

def bytes_of(name, n):
    return lambda env: [env.initial(name, i, 1) for i in range(n)]


def lanes(x, w):
    return [S.extract(w * i + w - 1, w * i, x) for i in range(x.size() // w)]


def joined(parts):
    return S.from_bytes(list(parts))


def each(w, f):
    """Of 32 bytes and 32 more: f on each pair of lanes"""
    return lambda a, b: joined(f(x, y) for x, y in zip(lanes(a, w), lanes(b, w)))


TWO = "vmovdqu ymm0, [rdi]\nvmovdqu ymm1, [rdi + 32]\n"
OUT = "\nvmovdqu [rsi], ymm0\nvzeroupper\nret"
G = "mov rax, [rdi]\nmov rcx, [rdi + 32]\n"
STORE = "\nmov [rsi], rax\nret"
first = lambda f: lambda a, b: f(S.extract(63, 0, a), S.extract(63, 0, b))  # noqa: E731
ones = lambda c, w: z.If(c, S.bv(-1, w), S.bv(0, w))  # noqa: E731
clmul = lambda x, y: S.extract(127, 0, z.simplify(X.clmul64(x, y)))  # noqa: E731

# name -> (what is right, {the mistake: the code with it}, what has to come out for the 64 bytes at rdi)
KERNELS = {
    "vpaddd": (TWO + "vpaddd ymm0, ymm0, ymm1" + OUT, {"lanes of another width": "vpaddw ymm0, ymm0, ymm1", "subtraction": "vpsubd ymm0, ymm0, ymm1"}, each(32, lambda x, y: x + y)),
    "vpsrld": (TWO + "vpsrld ymm0, ymm0, 7" + OUT, {"wrong shift width": "vpsrld ymm0, ymm0, 8", "signed": "vpsrad ymm0, ymm0, 7", "a wider element": "vpsrlq ymm0, ymm0, 7"}, each(32, lambda x, y: z.LShR(x, 7))),
    "vpermq": (TWO + "vpermq ymm0, ymm0, 0x4e" + OUT, {"wrong lane": "vpermq ymm0, ymm0, 0x4f", "no crossing": "vpshufd ymm0, ymm0, 0x4e"}, lambda a, b: z.Concat(S.extract(127, 0, a), S.extract(255, 128, a))),
    "vpunpcklbw": (TWO + "vpunpcklbw ymm0, ymm0, ymm1" + OUT, {"operands the other way round": "vpunpcklbw ymm0, ymm1, ymm0", "the upper half": "vpunpckhbw ymm0, ymm0, ymm1"},
                   lambda a, b: joined(x for at in (0, 16) for i in range(8) for x in (S.byte_of(a, at + i), S.byte_of(b, at + i)))),
    "vpblendd": (TWO + "vpblendd ymm0, ymm0, ymm1, 0xa5" + OUT, {"a flipped bit": "vpblendd ymm0, ymm0, ymm1, 0xa4"}, lambda a, b: joined(y if 0xA5 >> i & 1 else x for i, (x, y) in enumerate(zip(lanes(a, 32), lanes(b, 32))))),
    "vpminub": (TWO + "vpminub ymm0, ymm0, ymm1" + OUT, {"maximum": "vpmaxub ymm0, ymm0, ymm1"}, each(8, lambda x, y: z.If(z.ULE(x, y), x, y))),
    "vpcmpgtd": (TWO + "vpcmpgtd ymm0, ymm0, ymm1" + OUT, {"less for greater": "vpcmpgtd ymm0, ymm1, ymm0", "equal for greater": "vpcmpeqd ymm0, ymm0, ymm1"}, each(32, lambda x, y: ones(x > y, 32))),
    "vpcmpgtd, unsigned": (TWO + "vpminub ymm2, ymm0, ymm1\nvpcmpeqb ymm0, ymm2, ymm0" + OUT, {"signed": "vpcmpgtb ymm0, ymm1, ymm0"}, each(8, lambda x, y: ones(z.ULE(x, y), 8))),
    "vpclmulqdq": (TWO + "vpclmulqdq xmm0, xmm0, xmm1, 0x00\nvmovdqu [rsi], xmm0\nvzeroupper\nret", {"the other half": "vpclmulqdq xmm0, xmm0, xmm1, 0x10"}, first(clmul)),
    "add": (G + "add rax, rcx" + STORE, {"a carry too many": "cmp rax, rcx\nadc rax, rcx", "only 32 bits": "add eax, ecx"}, first(lambda x, y: x + y)),
    "carry": (G + "add rax, rcx\nsetb al\nmovzx eax, al" + STORE, {"signed overflow": "add rax, rcx\nseto al\nmovzx eax, al", "of 32 bits": "add eax, ecx\nsetb al\nmovzx eax, al"}, first(lambda x, y: z.If(z.ULT(x + y, x), S.bv(1), S.bv(0)))),
    "below": (G + "cmp rax, rcx\nsetb al\nmovzx eax, al" + STORE, {"signed for unsigned": "cmp rax, rcx\nsetl al\nmovzx eax, al", "or equal": "cmp rax, rcx\nsetbe al\nmovzx eax, al"}, first(lambda x, y: z.If(z.ULT(x, y), S.bv(1), S.bv(0)))),
    "shrx": (G + "shrx rax, rax, rcx" + STORE, {"the other direction": "shlx rax, rax, rcx", "with the sign": "sarx rax, rax, rcx", "a count of 5 bits": "shrx eax, eax, ecx"}, first(lambda x, y: z.LShR(x, y & 63))),
    "blsr": (G + "blsr rax, rax" + STORE, {"blsi": "blsi rax, rax"}, first(lambda x, y: x & (x - 1))),
    "an undefined flag": (G + "shl rax, 1\nseto al\nmovzx eax, al" + STORE, {"by two places nobody knows it": "shl rax, 2\nseto al\nmovzx eax, al"},
                          first(lambda x, y: z.ZeroExt(63, S.extract(63, 63, x) ^ S.extract(62, 62, x)))),
}
# The place of the mistake: between the loads and the store
MEMMOVE = "vmovdqu xmm0, [rdi]\nvmovdqu xmm1, [rdi + 16]\nvmovdqu [rdi + 4], xmm0\nvmovdqu [rdi + 20], xmm1\nvzeroupper\nret"
OVERLAP = {"aliasing: the second load after the first store": "vmovdqu xmm0, [rdi]\nvmovdqu [rdi + 4], xmm0\nvmovdqu xmm1, [rdi + 16]\nvmovdqu [rdi + 20], xmm1\nvzeroupper\nret",
           "aliasing: a store one byte too early": MEMMOVE.replace("rdi + 20", "rdi + 19"), "aliasing: a gap": MEMMOVE.replace("[rdi + 4]", "[rdi + 3]")}


def queries(name, asm, want, overlap=False):
    """The questions about one kernel: rdi has 64 bytes, rsi has 32 that are written"""
    a, b = z.BitVecs("in out", 64)
    regions = [I.Region("in", a, 64, writable=overlap)] + [I.Region("out", b, 32, writable=True)] * (not overlap)
    proof = I.Bounded(I.Program(elf.assemble("k", asm)[0]), name, {X.RDI: a, X.RSI: b}, regions)
    for st in proof.paths():
        given = [st.env.initial("in", 32 * i, 32) for i in (0, 1)]
        if overlap:
            have, want_ = st.env.read("in", 4, 32), st.env.initial("in", 0, 32)
        else:
            want_ = want(*given)
            have = st.env.read("out", 0, want_.size() // 8)
        proof.claim("result", st, have == want_)
    return proof.queries()


def with_mistake(right, wrong):
    """The last instructions before the store, replaced"""
    for load in (TWO, G):
        if right.startswith(load):
            rest = right[len(load):]
            at = min(i for i in (rest.find("\nvmovdqu [rsi]"), rest.find("\nmov [rsi]")) if i >= 0)
            return load + wrong + rest[at:]
    raise AssertionError(right)


class Mutants(Case):
    ROWS = [(n, m, with_mistake(right, wrong), want, False) for n, (right, more, want) in KERNELS.items() for m, wrong in more.items()] + [("memmove", m, asm, None, True) for m, asm in OVERLAP.items()]

    def text(self, asked):
        ours, reference = S.as_text(asked), (lambda p: [(n, p.query(bad)) for n, bad in asked])(N._Printer())
        self.assertEqual(ours, reference)
        return ours

    def test_right_kernels_are_proved(self):
        rows = [*((n, right, want, False) for n, (right, _, want) in KERNELS.items()), ("memmove", MEMMOVE, None, True)]
        asked = [(f"{name}: {n}", text) for name, asm, want, overlap in rows for n, text in self.text(queries(name, asm, want, overlap))]
        for (name, _), got in zip(asked, S.answers([t for _, t in asked], fixed=True)):
            self.assertEqual((got["bitwuzla"], got["z3"]), ("unsat", "unsat"), name)

    def test_every_mistake_is_sat_in_both_solvers(self):
        """Asked as texts, so that `fast_reject` does not answer in their place"""
        self.assertGreaterEqual(len(self.ROWS), 25)
        asked = []
        for name, mistake, asm, want, overlap in self.ROWS:
            made = queries(name, asm, want, overlap)
            for (n, text), (_, bad) in zip(self.text(made), made):
                if "/result" in n:
                    asked.append((f"{name}, {mistake}", text))
                    self.assertEqual(fast_reject.FastEvaluator().refuted(bad), N._FastEvaluator().refuted(bad))
        self.assertEqual(len(asked), len(self.ROWS))
        for (name, _), got in zip(asked, S.answers([t for _, t in asked])):
            self.assertEqual((got["bitwuzla"], got["z3"]), ("sat", "sat"), name)

    def test_what_llvm_leaves_undefined(self):
        """A rewrite is right only where the old value is no poison. The mistake: that condition is forgotten, or it is the one of another flag"""
        x, y, u, v = z.BitVecs("x y undef.0 undef.1", 32)
        wide, signed = (lambda t: z.ZeroExt(32, t)), (lambda t: z.SignExt(32, t))
        nuw, nsw = wide(x + y) == wide(x) + wide(y), signed(x + y) == signed(x) + signed(y)
        rows = {"add nuw": (nuw, nuw), "add nsw": (nsw, nsw), "unsigned for signed": (nsw, nsw, nuw), "signed for unsigned": (nuw, nuw, nsw),
                "shl past the width": (z.ULT(y, 32), z.Extract(31, 0, wide(x) << wide(y & 31)) == x << y), "lshr exact": (x & 7 == 0, z.LShR(x, 3) << 3 == x),
                "shl nuw": (z.LShR(x << 5, 5) == x, z.UDiv(x << 5, S.bv(32, 32)) == x), "an undefined value that is read twice": (u == v, u ^ v == 0),
                "poison in one lane": (z.ULT(y, 32), z.Concat(x << y, x) == z.Concat(x << (y & 31), x)), "ctlz of zero": (x != 0, x & -x != 0)}
        asked = []
        for name, (needs, goal, *instead) in rows.items():
            asked += [(f"{name}, right", z.And(needs, z.Not(goal))), (f"{name}, wrong", z.And(*instead, z.Not(goal)) if instead else z.Not(goal))]
        for (name, _), got in zip(asked, S.answers([t for _, t in self.text(asked)])):
            self.assertEqual((got["bitwuzla"], got["z3"]), ("unsat",) * 2 if name.endswith("right") else ("sat",) * 2, name)

    def test_an_identity_that_is_false(self):
        """affine_zero with another polynomial, and with one bit more"""
        data = [z.BitVec("d", 8)]
        right = I.crc_update(z.BitVec("c", 32), data, 0x82F63B78, True)
        table = lambda poly: I.crc_update(z.ZeroExt(24, S.extract(7, 0, z.BitVec("c", 32)) ^ data[0]), [S.bv(0, 8)], poly, True) ^ z.LShR(z.BitVec("c", 32), 8)  # noqa: E731
        for name, term, want in (("right", right ^ table(0x82F63B78), "unsat"), ("polynomial", right ^ table(0xEDB88320), "sat"), ("a bit", right ^ table(0x82F63B78) ^ 1, "sat"),
                                 ("a missing byte", right ^ z.LShR(z.BitVec("c", 32), 8), "sat")):
            owes = N._Owes()
            I.affine_zero(owes, name, term)
            for _, text in owes.queries:
                got = S.dual(text)
                self.assertEqual((got["bitwuzla"], got["z3"]), (want, want), name)


class Modes(unittest.TestCase):
    SHOW = "from pare_x86_core import inductive as I, smt_emit as N, solver as S, x86sem as X, model_check as mc; import z3 as z; "

    def test_what_each_mode_is(self):
        show = self.SHOW + "I.Symbols(); N.native and N.adopt(vars(I)); print(N.native is not None, N.CHECK, type(X.extract).__name__, I.affine_zero.__module__, mc.check_instructions.__module__, S.Printer.__module__, type(z.If).__name__)"
        core, ours = "pare_x86_core.", "pare_x86_core.smt_emit"
        self.assertEqual(child(show, "0").stdout, f"False False function {core}inductive {core}model_check {core}solver function\n")
        self.assertEqual(child(show, "1").stdout, f"True False builtin_function_or_method {ours} {ours} {ours} builtin_function_or_method\n")
        self.assertEqual(child(show, "").stdout, child(show, "1").stdout)
        self.assertEqual(child(show, "verify").stdout, f"True True function {ours} {ours} {ours} function\n")
        self.assertIn("ValueError", child(show, "2").stderr)

    def test_the_order_of_imports_does_not_matter(self):
        for module in ("x86sem", "inductive", "model_check", "fast_reject", "solver"):
            r = child(f"from pare_x86_core import {module}\n" + self.SHOW + """
I.Obligations(I.Program(b"\\xc3"), "p")
from pare_x86_audit import binary_check
print(I.affine_zero.__module__, binary_check.private("pare_x86_core.model_check").check_instructions.__module__, I.Symbols.__module__, mc.Evaluator.__module__)""")
            self.assertEqual(r.stdout.split(), ["pare_x86_core.smt_emit"] * 4, (module, r.stderr[-500:]))

    def test_verify_sees_a_difference(self):
        """A native answer that is changed on its way: the error is none that a proof can catch"""
        for name, change, use in (("printer_query", "x.replace('bvadd', 'bvsub')", "S.Printer().query(z.BitVec('x', 8) + 1 == 2)"), ("symbols_of", "x | {'y'}", "S.Symbols()(z.BitVec('x', 8))"),
                                  ("evaluator_run", "[x[0] ^ 1]", "S.Evaluator([z.BitVec('x', 8)]).run({'x': 1})"), ("fast_refuted", "-1", "S.decide([('q', z.BitVec('x', 8) == 1)])"),
                                  ("affine", "[(0, 'other')]", "N.adopt(vars(I)); I.affine_zero(N._Owes(), 'q', z.BitVec('x', 8))")):
            code = self.SHOW + f"""
class Changed:
    def __getattr__(self, name):
        f = getattr(real, name)
        return (lambda *a: (lambda x: {change})(f(*a))) if name == {name!r} else f
real, N.native = N.native, Changed()
try:
    try:
        {use}
    except Exception: print("swallowed")
except N.Differs: print("differs")
"""
            r = child(code, "verify")
            self.assertEqual(r.stdout, "differs\n", (name, r.stderr[-1500:]))

    def test_whole_proofs_in_verify_mode(self):
        """Real kernels of the plugins, every native answer compared: scalar, SSE, AVX2, BMI, PCLMUL, and the instructions against the processor"""
        code = """
from pare_opt_x86 import proofs as P
from pare_x86_core import smt_emit as N, solver as S
n = 0
for name in {names}:
    n += len(S.as_text(P.SPECS[name]()))
fold = (32, "lsb", 0xEDB88320)
for part in {parts}:
    n += len(S.as_text(P.fold_part(fold, 256, part)))
if {cpu}:
    out = P.against_cpu(12)
    assert not out["mismatches"] and out["instructions"] > 200, out
print(n > 0 or {cpu} == 1, N.CHECK, N.STATS["compared"] > 1000, N.STATS["left to Python"])
"""
        jobs = [code.format(names=n, parts=p, cpu=c) for n, p, c in (("('pare_hex_decode', 'pare_hex_encode')", "()", 0), ("('pare_adler4', 'pare_crc32c_byte')", "()", 0), ("()", "('end', 'start')", 0), ("()", "()", 1))]
        running = [subprocess.Popen([sys.executable, "-B", "-c", "import sys; sys.path.insert(0, 'tools')\n" + c], cwd=TOOLS.parent, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                    env={**os.environ, "EVIS_RUST_SYMEX": "verify"}) for c in jobs]
        for p in running:
            out, err = p.communicate()
            self.assertRegex(out, r"^True True True \d+\n$", err[:1500] + err[-3000:])


class Contracts(unittest.TestCase):
    """Layer 1. Nothing in pare_contract/verify.py goes through z3-py while a contract is judged, so what has to be shown is that the native code changes nothing"""
    CODE = """
import json
from pare_x86_core import smt_emit as N, x86sem
import test_evis_tcb_layer1_soundness as T
T.pipeline.quiet()
print(json.dumps([[c.name, c.right, *T.verdicts(c.name)] for c in T.CASES[{}::4]], sort_keys=True, default=str))
"""

    def test_undef_and_poison(self):
        """The cases of the Layer 1 audit, as LLVM IR through `opt` and libevis.so to everybody who judges: the same words in every mode, and yes to nothing that is wrong"""
        built = TOOLS.parent / "target/evis/libevis.so"
        env = {**os.environ, **({"EVIS_TCB_PLUGIN": str(built)} if built.exists() and "EVIS_TCB_PLUGIN" not in os.environ else {})}
        run = {(m, i): subprocess.Popen([sys.executable, "-B", "-c", "import sys; sys.path.insert(0, 'tools')\n" + self.CODE.format(i)], cwd=TOOLS.parent, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        text=True, env={**env, "EVIS_RUST_SYMEX": m}) for m in ("0", "1", "verify") for i in range(4)}
        said = {k: p.communicate() for k, p in run.items()}
        self.assertEqual([err[-1500:] for (k, (_, err)) in said.items() if run[k].returncode], [])
        cases = [c for i in range(4) for c in json.loads(said["0", i][0])]
        for m in ("1", "verify"):
            self.assertEqual([c for i in range(4) for c in json.loads(said[m, i][0])], cases)
        wrong = [c for c in cases if not c[1]]
        self.assertGreater(len(wrong), 60)
        self.assertEqual([c for c in wrong if any(c[2].values())], [])
        self.assertGreater(sum(all(c[2].values()) for c in cases if c[1]), 30)


if __name__ == "__main__":
    unittest.main()
