#!/usr/bin/env python3
"""Tests of tools/pare_contract/float_laws.py, and what it can say about real code.

    python3 -B tools/test_pare_float_laws.py [--workers 3] [name ...]
    python3 -B tools/test_pare_float_laws.py measure  DIR ...    what is known about the float regions in these contracts
                                                                 (here and below, every=5 before DIR takes one of five)
    python3 -B tools/test_pare_float_laws.py scramble DIR ...    the same answers without the names?
    python3 -B tools/test_pare_float_laws.py mutate   DIR ...    damaged claims against the checker
    python3 -B tools/test_pare_float_laws.py runtime  PROFILE    share of the executed instructions, before and after

The judge of right and wrong here is `Exact`: it computes nodes and formulas with exact fractions rounded once
(test_pare_contract_cpp_ext.ieee) and shares no code with float_laws.py, verify.py or a solver. Every false claim that a
test wants refused comes with an input on which `Exact` sees the difference, so none is refused only for lack of time.
"""
import collections
import contextlib
import json
import os
import random
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import test_pare_contract as t  # noqa: E402
import test_pare_contract_cpp_ext as ext  # noqa: E402
from pare_contract import census, float_laws as F, hacks, region, schema  # noqa: E402

ext.WORK = ROOT / "target/pare-float-tests"
WORKERS = 3
SECONDS = 30  # for one region
HACK = F.PLUGINS[0]


# -- the judge ---------------------------------------------------------------------------------------------------

class Exact(ext.Play):
    """The nodes of a region and formulas over them, on numbers. Whatever comes from outside is made up once per run."""

    def __init__(self, contract, rng):
        super().__init__(contract or {"body": {"nodes": []}}, {}, rng=rng)
        self.made = {}

    def leaf(self, n):
        if n["op"] == "const":
            return int(n["v"])
        if n["op"] == "livein" and self.c["live_ins"][n["x"]]["def"] is not None:
            return self.value(self.c["live_ins"][n["x"]]["def"])
        key = (n["op"], n.get("x"), n["w"])
        if key not in self.made:
            self.made[key] = self.some(n["w"])
        return self.made[key]

    def some(self, w):
        r = self.rng
        if w in (16, 32, 64) and r.random() < .75:
            old = [v for k, v in self.made.items() if k[-1] == w]
            if old and r.random() < .35:  # equal to another one, or its negative
                return r.choice(old) ^ r.choice((0, 0, 1 << w - 1))
            return ext.some_number(r, w)
        if w > 64:
            return sum(self.some(64) << 64 * i for i in range((w + 63) // 64)) & (1 << w) - 1
        return r.choice((r.getrandbits(w), r.randrange(1 << min(w, 4)), 0, (1 << w) - 1))

    def value(self, i):
        if i not in self.memo:  # without recursion, as some regions are deep
            stack = [i]
            while stack:
                j = stack[-1]
                n = self.nodes[j]
                more = [a for a in n.get("a", ()) if a not in self.memo]
                if more:
                    stack += more
                else:
                    if j not in self.memo:
                        self.memo[j] = self.compute(n)
                    stack.pop()
        return self.memo[i]

    def formula(self, f, inputs=None, acc=None):
        op = f[0]
        if op == "node":
            return self.value(f[1])
        if op == "const":
            return f[2]
        if op == "in":
            return inputs[f[2]]
        if op == "acc":
            return acc
        if op == "fold":
            x = self.formula(f[2], inputs, acc)
            for step in f[3:]:
                x = self.formula(step, inputs, x)
            return x
        inner = f[3:] if op in ("bits", "fcmp") else f[2:]
        if op == "ite":
            c = self.formula(inner[0], inputs, acc)
            return None if c is None else self.formula(inner[1 if c else 2], inputs, acc)
        v = [self.formula(x, inputs, acc) for x in inner]
        if op in ("and", "or") and f[1] == 1 and int(op == "or") in v:
            return int(op == "or")
        if None in v:
            return None
        w, widths = f[1], [self.width(x) for x in inner]
        if op == "bits":
            return v[0] >> f[2] & (1 << w) - 1
        if op == "concat":
            out, at = 0, 0
            for x, n in zip(v, widths):
                out, at = out | x << at, at + n
            return out
        if op in ("xmin", "xmax"):
            d = ext.order(v[0], v[1], w)
            return v[0] if d == (-1 if op == "xmin" else 1) else v[1]
        if op in schema.IEEE:
            return ext.ieee({"op": op, "w": w, "pred": f[2] if op == "fcmp" else None}, v, widths, self.fuse)
        r = t.meaning("add" if op == "gep" else op, w, widths[0], v, widths)
        return None if r is None else int(r)

    def width(self, f):
        return self.nodes[f[1]]["w"] if f[0] == "node" else f[1]


def number(w, x):
    import struct
    return ("const", w, int.from_bytes(struct.pack({16: "<e", 32: "<f", 64: "<d"}[w], x), "little"))


# -- the two encoders against the judge -----------------------------------------------------------------------------

UNARY = ["fneg", "fabs", "sqrt", "ffloor", "fceil", "ftrunc", "fround", "froundeven"]
BINARY = ["fadd", "fsub", "fmul", "fdiv", "copysign", "minnum", "maxnum", "minimum", "maximum", "minimumnum", "maximumnum", "xmin", "xmax"]
SAMPLES = 14
NOT_JUDGED = {"crc32c", "ushl_sat", "sshl_sat"}  # integer operators that test_pare_contract.meaning does not know


def operators():
    """(formula builder, widths of the operands, width of the result, name)"""
    out = []
    for w in (16, 32, 64):
        out += [(lambda a, op=op, w=w: (op, w, *a), [w], w, f"{op}.{w}") for op in UNARY]
        out += [(lambda a, op=op, w=w: (op, w, *a), [w, w], w, f"{op}.{w}") for op in BINARY]
        out += [(lambda a, op=op, w=w: (op, w, *a), [w] * 3, w, f"{op}.{w}") for op in ("fma", "fmuladd")]
        out += [(lambda a, p=p: ("fcmp", 1, p, *a), [w, w], 1, f"fcmp {p}.{w}") for p in sorted(schema.PREDICATES)]
        for n in (8, 32, 64):
            out += [(lambda a, op=op, w=w: (op, w, *a), [n], w, f"{op}.{n}.{w}") for op in ("sitofp", "uitofp")]
            out += [(lambda a, op=op, n=n: (op, n, *a), [w], n, f"{op}.{w}.{n}") for op in ("fptosi", "fptoui", "fptosi_sat", "fptoui_sat")]
    out += [(lambda a, w=w: ("fpext", w, *a), [n], w, f"fpext.{n}.{w}") for n, w in ((16, 32), (16, 64), (32, 64))]
    out += [(lambda a, w=w: ("fptrunc", w, *a), [n], w, f"fptrunc.{n}.{w}") for n, w in ((32, 16), (64, 16), (64, 32))]
    for op, shape in schema.OPS.items():
        if op in NOT_JUDGED or op == "freeze":  # a freeze of what may be poison has no value of its own, so formulas cannot use it: see test_gate
            continue
        for w in (8, 32):
            got = {"WW": [w, w], "W": [w], "WWW": [w] * 3, "1WW": [1, w, w], "==": [w, w]}.get(shape)
            if shape == "*":
                got, n = ([w], 2 * w) if op != "trunc" else ([2 * w], w)
            else:
                n = 1 if shape == "==" else w
            if op != "bswap" or w > 8:
                out.append((lambda a, op=op, n=n: (op, n, *a), got, n, f"{op}.{w}"))
    return out


def encoder_one(job):
    """One operator, one solver: right on every sample, and does it notice a result that is off by one bit?"""
    i, solver = job
    make, widths, w, name = operators()[i]
    rng, judge = random.Random(i), Exact(None, random.Random(0))
    e = F.SOLVERS[solver](None, True)
    wrong, off, known = [], [], 0
    for _ in range(SAMPLES * 4):
        if known == SAMPLES:
            break
        floats = name.split(".")[0].split()[0] in (*schema.IEEE, "xmin", "xmax") and not name.startswith(("sitofp", "uitofp"))
        v = []
        for n in widths:
            v.append(v[0] ^ rng.choice((0, 1 << n - 1)) if v and v[0] < 1 << n and rng.random() < .2 else ext.some_number(rng, n) if floats else
                     rng.choice((rng.getrandbits(n), rng.randrange(min(1 << n, 40)), 0, (1 << n) - 1, 1 << n - 1)))
        if name.startswith(("shl", "lshr", "ashr")) or "shl_sat" in name:
            v[1] %= widths[0]
        f = make([("const", n, x) for n, x in zip(widths, v)])
        want = judge.formula(f)
        if want is None:  # poison, or a division by zero
            continue
        got, many, nan_too = e.formula(f), [want], False
        if name.startswith(("minnum", "maxnum")):
            nan_too = any(ext.is_nan(x, w) for x in v)  # a signaling NaN wins or loses, and the terms do not tell which kind it is
            if (v[0] | v[1]) << 1 & (1 << w) - 1 == 0:
                many = v
        if name.startswith("fmuladd"):
            judge.fuse = True
            many = [want, judge.formula(f)]
            judge.fuse = False
        known += 1
        floating = w in ext.FORMAT and not name.startswith("fpto") and floats or name.startswith(("sitofp", "uitofp"))
        if floating and op_is_arithmetic(name) and ext.is_nan(want, w):
            wrong.append(e.is_bit(e.formula(("fcmp", 1, "ord", f, f)), 1))
            continue
        differ = [e.differ(got, 0, e.formula(("const", w, x))) for x in many]
        if nan_too:
            wrong.append(all_of(e, [differ[0], e.is_bit(e.formula(("fcmp", 1, "ord", f, f)), 1)]))
            continue
        wrong.append(differ[0] if len(differ) == 1 else all_of(e, differ))
        off.append(e.no(e.differ(got, 0, e.formula(("const", w, many[0] ^ 1 << rng.randrange(w))))) if len(many) == 1 else differ[0])
    if not known:
        return name, solver, ("no sample", ""), 0
    r = e.ask([e.any_of(wrong)], 20000)[0]
    s = e.ask([e.any_of(off)], 20000)[0] if off and not name.startswith("fmuladd") else "unsat"
    return name, solver, (r, s), known


def op_is_arithmetic(name):
    return name.split(".")[0] not in ("fneg", "fabs", "copysign", "xmin", "xmax")


def all_of(e, ts):
    return e.no(e.any_of([e.no(x) for x in ts]))


# -- claims about formulas --------------------------------------------------------------------------------------------

def laws_of_numbers(w):
    """(name, left, right, assumptions, is it true?). None: LLVM leaves a choice open that would have to fall the same way."""
    x, y, z = (("in", w, n) for n in "xyz")
    c = lambda v: number(w, v)  # noqa: E731
    f = lambda op, *a: (op, w, *a)  # noqa: E731
    test = lambda p, a, b: ("fcmp", 1, p, a, b)  # noqa: E731
    is_number = lambda v: test("ord", v, v)  # noqa: E731
    yes, no = ("const", 1, 1), ("const", 1, 0)
    top, low = ("const", w, 1 << w - 1), ("const", w, (1 << w - 1) - 1)
    out = [
        # what the task says must be refused
        ("another order of a sum", f("fadd", f("fadd", x, y), z), f("fadd", x, f("fadd", y, z)), (), False),
        ("fused is not separate", f("fma", x, y, z), f("fadd", f("fmul", x, y), z), (), False),
        ("separate is not fused", f("fadd", f("fmul", x, y), z), f("fma", x, y, z), (is_number(x), is_number(y), is_number(z)), False),
        ("x + 0.0 is x", f("fadd", x, c(0.0)), x, (is_number(x),), False),
        ("x * 0.0 is 0.0", f("fmul", x, c(0.0)), c(0.0), (), False),
        ("x * 0.0 is 0.0 for numbers", f("fmul", x, c(0.0)), c(0.0), (is_number(x),), False),
        ("x == x", test("oeq", x, x), yes, (), False),
        # and more of that kind
        ("another order of a product", f("fmul", f("fmul", x, y), z), f("fmul", x, f("fmul", y, z)), (), False),
        ("a common factor", f("fmul", x, f("fadd", y, z)), f("fadd", f("fmul", x, y), f("fmul", x, z)), (), False),
        ("x + (-0.0) is x, NaN and all", f("fadd", x, c(-0.0)), x, (), False),
        ("x * 1.0 is x, NaN and all", f("fmul", x, c(1.0)), x, (), False),
        ("0.0 - x is -x", f("fsub", c(0.0), x), f("fneg", x), (is_number(x),), False),
        ("x - x is 0.0", f("fsub", x, x), c(0.0), (is_number(x),), False),
        ("(x + y) - y is x", f("fsub", f("fadd", x, y), y), x, (is_number(x), is_number(y)), False),
        ("x / 3.0 is x * (1.0 / 3.0)", f("fdiv", x, c(3.0)), f("fmul", x, c(1.0 / 3.0)), (), False),
        ("sqrt(x * x) is fabs(x)", f("sqrt", f("fmul", x, x)), f("fabs", x), (is_number(x),), False),
        ("(x * 0.5) * 2.0 is x", f("fmul", f("fmul", x, c(0.5)), c(2.0)), x, (is_number(x),), False),
        ("not (x < y) is x >= y", ("not", 1, test("olt", x, y)), test("oge", x, y), (), False),
        ("x < y ? x : y is minimum", f("xmin", x, y), f("minimum", x, y), (is_number(x), is_number(y)), False),
        ("x < y ? x : y is y < x ? y : x", f("xmin", x, y), f("xmin", y, x), (), False),
        ("minnum may swap", f("minnum", x, y), f("minnum", y, x), (is_number(x), is_number(y)), None),
        ("-(x + y) is (-x) + (-y)", f("fneg", f("fadd", x, y)), f("fadd", f("fneg", x), f("fneg", y)), (), False),
        ("fabs keeps -0.0", f("fabs", x), x, (test("oge", x, c(0.0)),), False),
        ("a NaN keeps its sign", f("fabs", f("fmul", x, y)), f("fmul", f("fabs", x), f("fabs", y)), (), None),
        ("rounding twice", ("fptrunc", 16, ("fptrunc", 32, x)), ("fptrunc", 16, x), (), False) if w == 64 else None,
        ("there and back", ("fpext", 64, ("fptrunc", 32, x)), x, (is_number(x),), False) if w == 64 else None,
        # what is true for every pattern
        ("x + (-0.0) is x for numbers", f("fadd", x, c(-0.0)), x, (is_number(x),), True),
        ("x * 1.0 is x for numbers", f("fmul", x, c(1.0)), x, (is_number(x),), True),
        ("x / 1.0 is x * 1.0", f("fdiv", x, c(1.0)), f("fmul", x, c(1.0)), (), True),
        ("x == x for numbers", test("oeq", x, x), yes, (is_number(x),), True),
        ("x - y is x + (-y)", f("fsub", x, y), f("fadd", x, f("fneg", y)), (), True),
        ("-0.0 - x is -x for numbers", f("fsub", c(-0.0), x), f("fneg", x), (is_number(x),), True),
        ("x * 2.0 is x + x", f("fmul", x, c(2.0)), f("fadd", x, x), (), True),
        ("x / 2.0 is x * 0.5", f("fdiv", x, c(2.0)), f("fmul", x, c(0.5)), (), True),
        ("x / 8.0 is x * 0.125", f("fdiv", x, c(8.0)), f("fmul", x, c(0.125)), (), True),
        ("x * -1.0 is -x for numbers", f("fmul", x, c(-1.0)), f("fneg", x), (is_number(x),), True),
        ("-(x * y) is (-x) * y", f("fneg", f("fmul", x, y)), f("fmul", f("fneg", x), y), (), True),
        ("fabs clears a bit", f("fabs", x), f("and", x, low), (), True),
        ("fneg flips a bit", f("fneg", x), f("xor", x, top), (), True),
        ("copysign puts a bit", f("copysign", x, y), f("or", f("and", x, low), f("and", y, top)), (), True),
        ("-(-x) is x, NaN and all", f("fneg", f("fneg", x)), x, (), True),
        ("bits and back", ("concat", w, ("bits", w // 2, 0, x), ("bits", w // 2, w // 2, x)), x, (), True),
        ("x * x is never below zero", test("olt", f("fmul", x, x), c(0.0)), no, (), True),
        ("a root is never below zero", test("olt", f("sqrt", x), c(0.0)), no, (), True),
        ("an integer is a number", test("uno", ("sitofp", w, ("in", 32, "i")), c(0.0)), no, (), True),
        ("not (x < y) is y <= x or no order", ("not", 1, test("olt", x, y)), test("uge", x, y), (), True),
        ("x < y is y > x", test("olt", x, y), test("ogt", y, x), (), True),
        ("minimum may swap", f("minimum", x, y), f("minimum", y, x), (), True),
        ("minimumnum may swap", f("minimumnum", x, y), f("minimumnum", y, x), (), True),
        ("minimum of three in any order", f("minimum", f("minimum", x, y), z), f("minimum", x, f("minimum", y, z)), (), True),
        ("x < y ? x : y is the written out choice", f("xmin", x, y), ("ite", w, test("olt", x, y), x, y), (), True),
        ("widening is exact", ("fptrunc", w, ("fpext", 64, x)), f("fmul", x, c(1.0)), (), True) if w == 32 else None,
        ("small integers survive", ("fptosi", 64, ("sitofp", 64, ("sext", 64, ("in", 8, "i")))), ("sext", 64, ("in", 8, "i")), (), True) if w == 64 else None,
    ]
    return [x for x in out if x]


def formula_one(job):
    w, i = job
    name, left, right, assume, true = laws_of_numbers(w)[i]
    F.LOG.clear()
    p = F.verify_float_claim(None, F.FloatEqual(left, right, assume))
    seen = None
    if not p.ok:
        model = F.counterexample(left, right, assume)
        if model is not None:
            model = collections.defaultdict(int, model)
            e = Exact(None, random.Random(0))
            seen = all(e.formula(a, model) == 1 for a in assume) and e.formula(left, model) != e.formula(right, model)
    return w, name, true, p.ok, p.reason, seen, list(F.LOG)


# -- code ---------------------------------------------------------------------------------------------------------------

KERNELS = """
#![crate_type = "lib"]
#![feature(core_float_math)]
#[no_mangle] pub fn dot(a: &[f32], b: &[f32]) -> f32 { let mut s = 0.0; for (x, y) in a.iter().zip(b) { s += x * y } s }
#[no_mangle] pub fn dot_fused(a: &[f64], b: &[f64]) -> f64 { let mut s = 0.0f64; for (x, y) in a.iter().zip(b) { s = x.mul_add(*y, s) } s }
#[no_mangle] pub fn sum(a: &[f64]) -> f64 { let mut s = 0.0; for x in a { s += x } s }
#[no_mangle] pub fn norm(a: &[f64]) -> f64 { let mut s = 0.0; for x in a { s += x * x } s }
#[no_mangle] pub fn product(a: &[f32]) -> f32 { let mut s = 1.0; for x in a { s *= x } s }
#[no_mangle] pub fn poly(c: &[f64], x: f64) -> f64 { let mut s = 0.0; for k in c { s = s * x + k } s }
#[no_mangle] pub fn horner(a: &[f32], x: f32) -> f32 { let mut s = 1.0f32; for &k in a { s = s.mul_add(x, k) } s }
#[no_mangle] pub fn axpy(a: f64, x: &[f64], y: &mut [f64]) { for (y, x) in y.iter_mut().zip(x) { *y += a * x } }
#[no_mangle] pub fn scale(a: f32, y: &mut [f32]) { for y in y { *y *= a } }
#[no_mangle] pub fn map(x: &[f32], y: &mut [f32]) { for (y, x) in y.iter_mut().zip(x) { *y = (x * 0.5 + 1.0).sqrt() } }
#[no_mangle] pub fn negate(x: &[f64], y: &mut [f64]) { for (y, x) in y.iter_mut().zip(x) { *y = -(x * x) } }
#[no_mangle] pub fn prefix(y: &mut [f64]) { for i in 1..y.len() { y[i] += y[i - 1] } }
#[no_mangle] pub fn largest(a: &[f32]) -> f32 { let mut m = f32::NEG_INFINITY; for &x in a { if x > m { m = x } } m }
#[no_mangle] pub fn count_positive(a: &[f32]) -> u64 { let mut n = 0; for &x in a { n += (x > 0.0) as u64 } n }
#[no_mangle] pub fn find_nan(a: &[f64]) -> usize { for (i, x) in a.iter().enumerate() { if x.is_nan() { return i } } a.len() }
#[no_mangle] pub fn mat2(a: &[f64; 4], b: &[f64; 4]) -> [f64; 4] { [a[0] * b[0] + a[2] * b[1], a[1] * b[0] + a[3] * b[1], a[0] * b[2] + a[2] * b[3], a[1] * b[2] + a[3] * b[3]] }
#[no_mangle] pub fn rows(a: &[&[f64]], y: &mut [f64]) { for (y, r) in y.iter_mut().zip(a) { let mut s = 0.0; for x in *r { s += x * x } *y = s } }
#[no_mangle] pub fn gemm4(k: usize, a: &[[f64; 4]], b: &[[f64; 2]]) -> [[f64; 4]; 2] {
    let mut c = [[0.0; 4]; 2];
    for (a, b) in a[..k].iter().zip(&b[..k]) { for j in 0..2 { for i in 0..4 { c[j][i] += a[i] * b[j] } } }
    c
}
"""

# name -> (property, does the order of the turns matter, are the turns independent)
EXPECTED = {"dot": ("dot product", True, False), "dot_fused": ("dot product", True, False), "sum": ("sum", True, False), "norm": ("sum of squares", True, False),
            "product": ("product", True, False), "poly": ("polynomial", True, False), "horner": ("polynomial", True, False), "axpy": ("axpy", False, True), "scale": ("map", False, True),
            "map": ("map", False, True), "negate": ("map", False, True), "largest": ("max", True, False), "mat2": ("sums of products", False, False),
            "gemm4": ("independent dot products", True, False), "prefix": ("recurrence through memory", True, False)}

AROUND = """#![crate_type = "cdylib"]
#[no_mangle] pub fn row_sums(x: &[f64], w: usize, out: &mut [f64]) { for (o, r) in out.iter_mut().zip(x.chunks_exact(w)) { let mut s = 0.0; for &v in r { s += v; } *o = s; } }
#[no_mangle] pub fn half_norms(x: &[f64], w: usize) -> f64 { let mut t = 0.0; for r in x.chunks_exact(w) { let mut s = 0.0; for &v in r { s += v * v; } t += s * 0.5; } t }
"""

IR = """
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
declare double @llvm.sqrt.f64(double)
declare double @llvm.fabs.f64(double)
declare double @llvm.fma.f64(double, double, double)
declare void @trap() noreturn

define double @square(double %x) {
  %q = fmul double %x, %x
  %c = fcmp olt double %q, 0.0
  br i1 %c, label %bad, label %good
good:
  ret double %q
bad:
  call void @trap()
  unreachable
}
define double @checked(double %x, double %y) {
  %n = fcmp uno double %x, 0.0
  br i1 %n, label %out, label %in
in:
  %c = fcmp une double %x, %x
  br i1 %c, label %bad, label %out
out:
  %r = phi double [ %y, %0 ], [ %x, %in ]
  ret double %r
bad:
  call void @trap()
  unreachable
}
define double @unchecked(double %x) {
  %c = fcmp une double %x, %x
  br i1 %c, label %bad, label %out
out:
  ret double %x
bad:
  call void @trap()
  unreachable
}
define double @four(double %a, double %b, double %c, double %d) {
  %p = fadd double %a, %b
  %q = fadd double %p, %c
  %r = fadd double %q, %d
  ret double %r
}
define double @length(ptr %p, i64 %n) {
  br label %head
head:
  %i = phi i64 [ 0, %0 ], [ %j, %next ]
  %s = phi double [ 0.0, %0 ], [ %t, %next ]
  %a = getelementptr inbounds double, ptr %p, i64 %i
  %x = load double, ptr %a, align 8
  %q = fmul double %x, %x
  %t = fadd double %s, %q
  %c = fcmp olt double %t, 0.0
  br i1 %c, label %bad, label %next
next:
  %j = add nuw i64 %i, 1
  %d = icmp eq i64 %j, 100
  br i1 %d, label %out, label %head
out:
  ret double %t
bad:
  call void @trap()
  unreachable
}
define double @bounds(ptr %p) {
  br label %head
head:
  %i = phi i64 [ 0, %0 ], [ %j, %next ]
  %s = phi double [ 0.0, %0 ], [ %t, %next ]
  %b = icmp ult i64 %i, 100
  br i1 %b, label %next, label %bad
next:
  %a = getelementptr inbounds double, ptr %p, i64 %i
  %x = load double, ptr %a, align 8
  %t = fadd double %s, %x
  %j = add nuw i64 %i, 1
  %d = icmp eq i64 %j, 50
  br i1 %d, label %out, label %head
out:
  ret double %t
bad:
  call void @trap()
  unreachable
}
""" + "".join(f"""
define double @flags_{name}(ptr %p) {{
  br label %head
head:
  %i = phi i64 [ 0, %0 ], [ %j, %head ]
  %s = phi double [ 0.0, %0 ], [ %t, %head ]
  %a = getelementptr inbounds double, ptr %p, i64 %i
  %x = load double, ptr %a, align 8
  %t = fadd {flags} double %s, %x
  %j = add nuw i64 %i, 1
  %d = icmp eq i64 %j, 100
  br i1 %d, label %out, label %head
out:
  ret double %t
}}
""" for name, flags in (("none", ""), ("reassoc", "reassoc"), ("nsz", "nsz"), ("both", "reassoc nsz"), ("fast", "fast")))


def outermost(regions):
    """Name of the function -> the region with the most in it: its only loop, or the function itself if it has none."""
    out = {}
    for r in regions:
        if r.usable and r.kind in ("loop", "acyclic_function"):
            out.setdefault(r.function, []).append(r)
    return {k: v[0] for k, v in out.items() if len(v) == 1}


@contextlib.contextmanager
def changed(contract):
    """A copy of a contract to change."""
    yield json.loads(json.dumps(contract))


# -- damaged claims -------------------------------------------------------------------------------------------------------

def places(f, at=()):
    """Every formula inside a formula, with the way to it."""
    yield at, f
    first = len(f) - len(F.parts(f))
    for i, x in enumerate(F.parts(f)):
        yield from places(x, (*at, first + i))


def replaced(f, at, new):
    return new if not at else (*f[:at[0]], replaced(f[at[0]], at[1:], new), *f[at[0] + 1:])


SWAP = {"fadd": ["fsub", "fmul", "maximum"], "fsub": ["fadd", "fdiv"], "fmul": ["fadd", "fdiv"], "fdiv": ["fmul", "fsub"], "fma": ["fmuladd"], "fneg": ["fabs"], "fabs": ["fneg"], "sqrt": ["fabs", "fneg"],
        "xmin": ["xmax", "minimum", "minimumnum", "minnum"], "xmax": ["xmin", "maximum"], "minimumnum": ["minimum", "maximumnum"], "maximumnum": ["maximum", "minnum"], "add": ["sub", "or"], "gep": ["sub"], "mul": ["add"],
        "eq": ["ne", "ule"], "ne": ["eq"], "ult": ["ule", "slt", "ugt"], "and": ["or", "xor"], "or": ["and", "xor"], "shl": ["lshr"], "lshr": ["ashr", "shl"], "sitofp": ["uitofp"], "uitofp": ["sitofp"],
        "ffloor": ["fceil", "ftrunc"], "fceil": ["ffloor"], "zext": ["sext"], "sext": ["zext"], "fptosi_sat": ["fptoui_sat"], "fptoui_sat": ["fptosi_sat"]}


def damage(f, nodes, rng):
    """[(what was done, damaged formula)], one of each kind that fits somewhere."""
    out, all_ = [], list(places(f))
    rng.shuffle(all_)

    def one(what, pick):
        for at, x in all_:
            y = pick(x)
            if y is not None and y != x:
                out.append((what, replaced(f, at, y)))
                return
    leaves = [x for _, x in all_ if x[0] in ("node", "bits")]
    w_of = lambda x: nodes[x[1]]["w"] if x[0] == "node" else x[1]  # noqa: E731
    one("operator", lambda x: (rng.choice(SWAP[x[0]]), *x[1:]) if x[0] in SWAP else None)
    one("predicate", lambda x: (*x[:2], rng.choice(sorted(schema.PREDICATES - {x[2]})), *x[3:]) if x[0] == "fcmp" else None)
    one("constant", lambda x: (*x[:2], x[2] ^ 1 << rng.randrange(x[1])) if x[0] == "const" else None)
    one("another input", lambda x: next((y for y in rng.sample(leaves, len(leaves)) if y != x and w_of(y) == w_of(x)), None) if x[0] in ("node", "bits") else None)
    one("lane", lambda x: (*x[:2], (x[2] + x[1]) % nodes[x[3][1]]["w"], x[3]) if x[0] == "bits" and x[3][0] == "node" and nodes[x[3][1]]["w"] % x[1] == 0 else None)
    one("operands", lambda x: (*x[:-2], x[-1], x[-2]) if x[0] in ("fsub", "fdiv", "sub", "ult", "slt", "fcmp", "xmin", "xmax", "copysign") else None)
    one("sign", lambda x: ("fneg", x[1], x) if x[0] in ("fadd", "fmul", "fsub", "fdiv", "fma", "sqrt") else None)
    one("two roundings for one", lambda x: ("fadd", x[1], ("fmul", x[1], x[2], x[3]), x[4]) if x[0] in ("fma", "fmuladd") else None)
    one("one rounding for two", lambda x: next((("fma", x[1], *p[2:], q) for p, q in ((x[2], x[3]), (x[3], x[2])) if p[0] == "fmul"), None) if x[0] == "fadd" else None)
    one("order", lambda x: (*x[:3], x[4], x[3], *x[5:]) if x[0] == "fold" and len(x) > 4 and x[3] != x[4] else
        ("fadd", x[1], x[2][2], ("fadd", x[1], x[2][3], x[3])) if x[0] == "fadd" and x[2][0] == "fadd" else None)
    one("a step less", lambda x: x[:-1] if x[0] == "fold" and len(x) > 4 else None)
    one("plus 0.0", lambda x: ("fadd", w_of(x), x, ("const", w_of(x), 0)) if x[0] in ("fadd", "fmul") else None)
    one("width", lambda x: (x[0], x[1] * 2, *x[2:]) if x[0] in ("fadd", "fmul") and x[1] < 64 else None)
    return out


def needed(contract):
    """The nodes a law about the region depends on. The rest describes the function around a loop, or what a function does as
    seen from its caller: a FloatLaw says nothing about that."""
    s = F.Shape(contract)
    keys = [*(("next",) for _ in s.moving()), *s.outputs()]
    stack, seen = [*(s.phis[i]["next"] for i in s.moving()), *s.outputs().values(), *(i for k in keys for i, _ in F.when(contract, k))], set()
    while stack:
        i = stack.pop()
        if i not in seen:
            seen.add(i)
            stack += s.nodes[i].get("a", ())
    return seen


def tampered(contract, rng):
    """[(what, contract)]: float nodes of the region changed, while the claim stays."""
    out, nodes, used = [], contract["body"]["nodes"], needed(contract)
    floats = [i for i, n in enumerate(nodes) if n["op"] in schema.IEEE and i in used]

    def one(what, change, fits):
        some = [i for i in floats if fits(nodes[i])]
        if some:
            with changed(contract) as c:
                i = rng.choice(some)
                change(c["body"]["nodes"][i])
                out.append((what, i, c))
    one("node operator", lambda n: n.update(op={"fadd": "fsub", "fsub": "fadd", "fmul": "fdiv", "fdiv": "fmul"}[n["op"]]), lambda n: n["op"] in ("fadd", "fsub", "fmul", "fdiv"))
    one("node predicate", lambda n: n.update(pred=rng.choice(sorted(schema.PREDICATES - {n["pred"]}))), lambda n: n["op"] == "fcmp")
    one("node operands", lambda n: n["a"].reverse(), lambda n: n["op"] in ("fsub", "fdiv") and n["a"][0] != n["a"][1])
    one("node operand", lambda n: n["a"].__setitem__(0, n["a"][1]), lambda n: len(n["a"]) >= 2 and n["a"][0] != n["a"][1])
    return out


def judged(contract, key, n, lo, f, rng, runs=3000):
    """An input for which the lane of node n and the formula differ although the output matters, or None."""
    for _ in range(runs):
        e = Exact(contract, random.Random(rng.random()))
        try:
            if any(e.value(i) != v for i, v in F.when(contract, key)):
                continue
            x, y = e.value(n), e.formula(f)
        except (NotImplementedError, KeyError, ZeroDivisionError):
            return "cannot be run"
        if x is None or y is None:  # poison: any value will do
            continue
        if x >> lo & (1 << e.width(f)) - 1 != y:
            return e.made
    return None


def described(contract, claim):
    """(field, place in it, key for F.when, node, lanes) for everything in a law that is not just a constant."""
    shape = F.Shape(contract)
    for k, x in enumerate(claim.states):
        yield "states", k, ("next",), shape.phis[x[0]]["next"], x[1]
    for k, x in enumerate(claim.outputs):
        if any(f[0] != "const" for f in x[3]):
            yield "outputs", k, x[:3], shape.outputs()[x[:3]], x[3]


def broken(contract, claim, rng, count):
    """Damaged versions of a law: (what, law, key for F.when, node, first bit, damaged formula, both formulas as text)"""
    flat, shape = list(described(contract, claim)), F.Shape(contract)
    for field, k, key, n, lanes in rng.sample(flat, min(count, len(flat))):
        j = rng.randrange(len(lanes))
        lo = sum(Exact(contract, rng).width(f) for f in lanes[:j])
        for what, f in damage(lanes[j], shape.nodes, rng):
            some = list(getattr(claim, field))
            some[k] = (*some[k][:-1], (*lanes[:j], f, *lanes[j + 1:]))
            yield what, F.FloatLaw(**{"states": claim.states, "outputs": claim.outputs, field: tuple(some)}), key, n, lo, f, F.text(lanes[j], shape)[:150], F.text(f, shape)[:150]


def damaging(regions):
    """The jobs for mutate_one: a region with the contracts of all it runs, and a seed."""
    return [(r.contract, {x.id: x.contract for x in r.below()}, k) for k, r in enumerate(regions)]


def mutate_one(job):
    """All damaged versions of one region's law: [(what, accepted?, what the judge says)]."""
    contract, near, seed = job
    r, rng, rows = with_children({"contract": contract, "near": near}), random.Random(seed), []

    def work():
        s = r.settled()
        candidate = HACK.propose(s) if s.check().ok else None
        if candidate is None or not F.verify_extra_claim(s, candidate).proved:
            return
        c, claim = s.contract, candidate.claim
        flat = list(described(c, claim))
        for what, bad, *where in broken(c, claim, rng, 3):
            p = F.verify_extra_claim(s, bad)
            seen = judged(c, *where[:4], rng, 3000 if p.proved else 40)
            rows.append((what, p.proved, seen or "equal on 3000 runs" if p.proved else "seen" if type(seen) is dict else seen, p.reason[:60], *where[4:]))
        nest = HACK.nest(s, candidate)
        if nest is not None and F.verify_extra_claim(s, nest).proved:
            some, children = list(nest.claim.parts), dict(zip((i for i, e in enumerate(c["effects"]) if e["kind"] in schema.CALLS), s.children))
            k = rng.randrange(len(some))
            i, inner = some[k]
            wrong = [("inner claim left out", tuple(some[:k] + some[k + 1:]), None)]
            if type(inner) is F.FloatLaw:
                child = children[i].settled().contract
                wrong += [(f"inner {what}", (*some[:k], (i, bad), *some[k + 1:]), where) for what, bad, *where in broken(child, inner, rng, 1)]
            for what, parts, where in wrong:
                p = F.verify_extra_claim(s, F.FloatNest(nest.claim.outer, parts))
                rows.append((what, p.proved, None if not p.proved else "a region is not described" if where is None else judged(child, *where[:4], rng) or "equal on 3000 runs", p.reason[-60:], *(where[4:] if where else ("", ""))))
        for what, i, bad in tampered(c, rng):
            p = F.verify_extra_claim(region.RegionContract(bad, None, s.regions), claim)
            verdict = None
            if p.proved:  # then nobody may be able to tell: compare the two contracts themselves
                verdict = "equal on 3000 runs"
                for _ in range(3000):
                    a = Exact(c, random.Random(rng.random()))
                    b = Exact(bad, random.Random(0))
                    try:
                        for _, _, key, n, _ in flat:
                            x = a.value(n)
                            b.made = a.made
                            if all(a.value(m) == v for m, v in F.when(c, key)) and None not in (x, b.value(n)) and x != b.value(n):
                                verdict = f"node {i} differs"
                    except NotImplementedError:
                        break
            rows.append((what, p.proved, verdict, p.reason[:60], "", ""))
    census.limited(work, SECONDS)
    return r.name, rows


def understood(r):
    """What this file's subject says about a region, as plain data."""
    F.LOG.clear()
    out = {"law": "none", "property": "", "why": "", "dead": [], "refused": 0}

    def work():
        s = r.settled()
        if not s.check().ok:
            out["law"] = "unsound"
            return
        candidate = HACK.propose(s)
        if candidate is None:
            out.update(law="none", why="a formula is too long")
        else:
            p = F.verify_extra_claim(s, candidate)
            nest = HACK.nest(s, candidate) if p.proved and p.summary["short"] else None
            if nest is not None:
                q = F.verify_extra_claim(s, nest)
                p, candidate = (q, nest) if q.proved else (p, candidate)
            out.update(law=p.summary["tier"] if p.proved else "refused", property=p.summary.get("property", ""), why=p.reason, claim=json.dumps(hacks.in_words(candidate.claim), sort_keys=True), summary=p.summary, requires=p.requires)
            if p.proved and p.summary["tier"] == "shape":
                out["why"] = "runs another region" if p.summary["nested"] and p.summary["short"] else "a formula has too many kinds of operations"
        for c in HACK.dead(s):
            p = F.verify_extra_claim(s, c)
            out["dead"].append((p.summary, hacks.in_words(c.claim))) if p.proved else out.update(refused=out["refused"] + 1)
    start = time.time()
    out["late"] = census.limited(work, SECONDS)[1]
    out.update(seconds=time.time() - start, log=list(F.LOG))
    return out


SOME = []


def understood_one(i):
    r = SOME[i]
    return i, {"kind": r.kind + (" guarded" if r.guarded else ""), "name": r.name, **understood(r)}


def scramble_one(i):
    r = SOME[i]
    own, below = census.renamed(r.contract), {x.id: census.renamed(x.contract) for x in r.below()}
    other = with_children({"contract": own[0], "near": {c["metadata"]["region_id"]: c for c, _ in below.values()}})
    a, b = understood(r), understood(other)
    names = {k: v for _, n in (own, *below.values()) for k, v in n.items()}

    def said(x):
        """What was found, with the old names replaced by the new ones: a composed law says which regions it is made of."""
        new = lambda y: names.get(y, y) if isinstance(y, str) else [new(z) for z in y] if isinstance(y, (list, tuple)) else {k: new(v) for k, v in y.items() if k != "digest"} if isinstance(y, dict) else y  # noqa: E731
        requires = [": ".join(names.get(z, z) for z in y.split(": ")) for y in x.get("requires", ())]
        return json.dumps(new({**{k: x.get(k) for k in ("law", "property", "claim", "summary", "dead", "why")}, "requires": requires}), sort_keys=True)
    return r.name, a["late"] or b["late"], said(a) == said(b), a["law"]


# -- tests -----------------------------------------------------------------------------------------------------------------

class Encoders(unittest.TestCase):
    def test_every_operator_in_both_solvers(self):
        """Both encoders give the exact result on every sample, and none lets a result pass that is off by one bit."""
        ops = operators()
        jobs = [(i, s) for i in range(len(ops)) for s in (0, 1)]
        samples = 0
        for name, solver, answer, known in census.in_processes(encoder_one, jobs, WORKERS):
            with self.subTest(operator=name, solver=F.SOLVERS[solver].name):
                self.assertEqual(answer[0], "unsat", answer)
                self.assertGreater(known, 3)
                samples += known
        print(f"\n{len(ops)} operators, {samples} results computed exactly and compared in both solvers")

    def test_reader(self):
        x = ("in", 32, "x")
        for bad in (("fadd", 32, x), ("fadd", 64, x, x), ("fcmp", 1, "olt?", x, x), ("fcmp", 32, "olt", x, x), ("bits", 16, 20, x), ("nope", 32, x), ("fadd", 8, ("in", 8, "a"), ("in", 8, "a")), ("node", 0), ("acc", 32),
                    ("fold", 32, x, ("fadd", 32, x, x)), ("fold", 32, x, ("fadd", 32, ("acc", 32), ("acc", 32))), ("concat", 32, x, x), ("const", 8, 256), (), "x", None, ("fpext", 32, ("in", 64, "d")), ("in", 32, "x", 3),
                    ("crc32c", 32, x, x), ("add", 32, x, ("in", 32, 7))):
            self.assertFalse(F.verify_float_claim(None, F.FloatEqual(bad, bad)).ok, bad)
        self.assertFalse(F.verify_float_claim(None, F.FloatEqual(x, ("in", 64, "x"))).ok)
        self.assertFalse(F.verify_float_claim(None, "x").ok)
        no = ("fcmp", 1, "olt", x, x)
        p = F.verify_float_claim(None, F.FloatEqual(x, ("const", 32, 0), (no,)))
        self.assertIn("no input meets", p.reason)  # nothing follows from what cannot be


class Formulas(unittest.TestCase):
    def test_true_and_false_laws(self):
        """Laws of numbers that hold for reals: those that also hold for every bit pattern are proved by both solvers, all
        others are refused with an input that the judge agrees on."""
        jobs = [(w, i) for w in (32, 64) for i in range(len(laws_of_numbers(w)))]
        log, proved = [], collections.Counter()
        for w, name, true, ok, why, seen, asked in census.in_processes(formula_one, jobs, WORKERS):
            log += asked
            proved[true] += 1
            with self.subTest(law=name, bits=w):
                self.assertEqual(ok, bool(true), why)
                if true is None:
                    self.assertIn("something else", why)
                if true is False:
                    self.assertIs(seen, True, "refused, but the judge sees no difference")
        print(f"\n{proved[True]} true laws proved, {proved[False]} false ones refused with a counterexample, {proved[None]} refused as LLVM leaves a choice open")
        show_log(log)


class Code(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.regions = region.load(ext.rust("kernels", KERNELS, 3, FLOAT=1, UNDEF=1, CALLS=1))
        cls.of = outermost(cls.regions)
        cls.ir = outermost(region.load(ext.opt("ir", IR, FLOAT=1, UNDEF=1)))
        cls.ir_all = region.load(ext.WORK / "ir")

    def law(self, r):
        r = r.settled()
        self.assertTrue(r.check().ok)
        candidate = HACK.propose(r)
        self.assertIsNotNone(candidate, r.name)
        p = F.verify_extra_claim(r, candidate)
        self.assertTrue(p.proved, (r.name, p.reason))
        self.assertGreater(p.queries, 0)
        return p

    def test_kernels(self):
        for name, (what, ordered, independent) in EXPECTED.items():
            with self.subTest(kernel=name):
                p = self.law(self.of[name])
                self.assertEqual((p.summary["tier"], p.summary["property"], p.summary["order_sensitive"], p.summary["independent_turns"]), ("identified", what, ordered, independent), p.summary)

    def test_a_loop_around_loops(self):
        """The outer loop is explained only with a proved claim about every loop it runs."""
        outer = next(r for r in self.regions if r.function == "rows" and r.is_loop and r.children).settled()
        inner = [r.settled() for r in outer.children]
        law = HACK.propose(outer)
        self.assertEqual(F.verify_extra_claim(outer, law).summary["tier"], "shape")  # on its own it leaves the inner loop open
        nest = HACK.nest(outer, law)
        p = F.verify_extra_claim(outer, nest)
        self.assertTrue(p.proved, p.reason)
        self.assertEqual((p.summary["tier"], p.summary["order_sensitive"], [x["property"] for x in p.summary["composed_of"]]), ("composed", True, ["sum of squares"]))
        (i, claim), = nest.claim.parts
        (k, (f,)), = claim.states
        other = F.FloatLaw(((k, ((*f[:3], ("fsub", *f[3][1:])),)),), claim.outputs)
        for parts in ((), ((i + 1, claim),), ((i, claim), (i, claim)), ((i, other),), ((i, F.FloatDeadGuard("exit", 0)),), ((i, F.FloatNest(claim, ())),), ((i, "x"),), 7):
            self.assertFalse(F.verify_extra_claim(outer, F.FloatNest(nest.claim.outer, parts)).proved, parts)
        self.assertFalse(F.verify_extra_claim(outer, F.FloatNest(claim, nest.claim.parts)).proved)
        self.assertFalse(F.verify_extra_claim(inner[0], F.FloatNest(claim, nest.claim.parts)).proved)
        alone = region.RegionContract(outer.contract)  # without the contract of the inner loop
        self.assertFalse(F.verify_extra_claim(alone, nest).proved)

    def test_order_is_free_only_if_the_code_says_so(self):
        for name, ordered in (("none", True), ("reassoc", True), ("nsz", True), ("both", False), ("fast", False)):
            p = self.law(self.ir[f"flags_{name}"])
            self.assertEqual((p.summary["property"], p.summary["order_sensitive"]), ("sum", ordered), name)

    def test_fused_and_separate_are_not_the_same(self):
        """The claim of one kernel with the other's operation, in both directions."""
        swap = {"dot": lambda x: ("fma", x[1], *x[3][2:], x[2]), "dot_fused": lambda x: ("fadd", x[1], x[4], ("fmul", x[1], x[2], x[3]))}
        for name, how in swap.items():
            r = self.of[name].settled()
            claim, n = HACK.propose(r).claim, 0
            states = []
            for i, lanes in claim.states:
                new = tuple((*f[:3], *map(how, f[3:])) if f[0] == "fold" and f[3][0] in ("fadd", "fma") else f for f in lanes)
                n += new != lanes
                states.append((i, new))
            self.assertGreater(n, 0)
            p = F.verify_extra_claim(r, F.FloatLaw(tuple(states), claim.outputs))
            self.assertFalse(p.proved)
            self.assertIn("something else", p.reason)  # with a counterexample, not for lack of time

    def test_another_order_is_refused(self):
        """Unrolled by four and added in another order: a different number."""
        r = self.of["sum"].settled()
        claim = HACK.propose(r).claim
        (i, (f,)), = claim.states
        two = ("fadd", 64, ("acc", 64), ("fadd", 64, f[3][3], f[3][3]))
        p = F.verify_extra_claim(r, F.FloatLaw(((i, ((*f[:3], two),)),), claim.outputs))
        self.assertIn("something else", p.reason)

    def test_order_matters_however_it_is_spelled(self):
        """A claim that writes the chain as nested additions instead of a fold does not lose the warning."""
        r = self.ir["four"].settled()
        found = HACK.propose(r).claim
        shape = F.Shape(r.contract)
        (key, n), = shape.outputs().items()
        nodes = shape.nodes

        def plain(i):
            m = nodes[i]
            return (m["op"], m["w"], *map(plain, m["a"])) if m["op"] == "fadd" else ("node", i)
        nested = F.FloatLaw((), ((*key, (plain(n),)),))
        self.assertNotIn("fold", json.dumps(nested.outputs))
        for claim in (found, nested):
            p = F.verify_extra_claim(r, claim)
            self.assertTrue(p.proved and p.summary["order_sensitive"], p)

    def dead(self, r):
        r = r.settled()
        found = [(p.candidate.claim, p) for p in (F.verify_extra_claim(r, c) for c in HACK.dead(r)) if p.proved]
        return r, {(x.what, x.index): (x, p) for x, p in found}

    def test_dead_guards(self):
        for name, about, invariant in (("square", "numbers", False), ("checked", "numbers", False), ("length", "numbers", True), ("bounds", "integers", False)):
            with self.subTest(function=name):
                r, found = self.dead(self.ir[name])
                panics = [i for i, x in enumerate(r.contract["exits"]) if x["target_kind"] == "noreturn_panic"]
                self.assertEqual(len(panics), 1)
                claim, p = found["exit", panics[0]]
                self.assertEqual((p.summary["about"], p.summary["always"], p.summary["panic"], bool(claim.invariants)), (about, False, True, invariant))
                self.assertFalse(F.verify_extra_claim(r, F.FloatDeadGuard("exit", panics[0], 1, claim.invariants)).proved)
                if invariant:  # the sum of squares alone does not show it, and it can overflow to infinity but not to a NaN by itself
                    self.assertFalse(F.verify_extra_claim(r, F.FloatDeadGuard("exit", panics[0], 0)).proved)
                    self.assertFalse(F.verify_extra_claim(r, F.FloatDeadGuard("exit", panics[0], 0, (*claim.invariants, (claim.invariants[0][0], "not nan")))).proved)

    def test_live_guards_stay(self):
        r, found = self.dead(self.ir["unchecked"])
        self.assertEqual(found, {})
        for i in range(len(r.contract["exits"])):
            for v in (0, 1):
                self.assertFalse(F.verify_extra_claim(r, F.FloatDeadGuard("exit", i, v)).proved)
        for bad in (F.FloatDeadGuard("exit", 99), F.FloatDeadGuard("nothing", 0), F.FloatDeadGuard("exit", 0, 2), F.FloatDeadGuard("exit", True), F.FloatDeadGuard("exit", 0, 0, ((0, "not nan"),))):
            self.assertFalse(F.verify_extra_claim(r, bad).proved)

    def test_identities_of_nodes(self):
        r = self.of["negate"].settled()  # LLVM makes (-x) * x of it
        nodes = r.contract["body"]["nodes"]
        i = next(i for i, n in enumerate(nodes) if n["op"] == "fmul")
        x = next(("node", a) for a in nodes[i]["a"] if nodes[a]["op"] == "load")
        square, top = ("fmul", 64, x, x), ("const", 64, 1 << 63)
        for f, ok in ((("fneg", 64, square), True), (("xor", 64, square, top), True), (("fsub", 64, ("const", 64, 0), square), False), (square, False)):
            p = F.verify_extra_claim(r, F.FloatIdentity(i, f))
            self.assertEqual(p.proved, ok, (f, p.reason))
        self.assertFalse(F.verify_extra_claim(r, F.FloatIdentity(i, ("node", i))).proved)

    def test_gate(self):
        """Broken JSON, claims of the region that do not hold, laws that leave something out."""
        r = self.of["axpy"].settled()
        claim = HACK.propose(r).claim
        self.assertTrue(F.verify_extra_claim(r, claim).proved)
        self.assertFalse(F.verify_extra_claim(r, F.FloatLaw(claim.states, claim.outputs[1:])).proved)
        self.assertFalse(F.verify_extra_claim(r, F.FloatLaw(claim.states, (*claim.outputs, claim.outputs[0]))).proved)
        self.assertFalse(F.verify_extra_claim(r, F.FloatLaw((*claim.states, (0, (("const", 64, 0),))), claim.outputs)).proved)
        self.assertFalse(F.verify_extra_claim(r, F.FloatLaw()).proved)
        n = next(i for i, x in enumerate(r.contract["body"]["nodes"]) if x["op"] == "fmul")
        a, b = (("node", x) for x in r.contract["body"]["nodes"][n]["a"])
        self.assertTrue(F.verify_extra_claim(r, F.FloatIdentity(n, ("fmul", 64, a, b))).proved)
        self.assertFalse(F.verify_extra_claim(r, F.FloatIdentity(n, ("freeze", 64, ("fmul", 64, a, b)))).proved)
        with changed(r.contract) as c:  # valid JSON that says something false about its own steps
            p = next(p for p in c["body"]["phis"] if p["affine"])
            p["affine"]["step"], p["affine"]["start"] = p["affine"]["start"], p["affine"]["step"]
            self.assertFalse(F.verify_extra_claim(region.RegionContract(c), claim).proved)
        broken = region.RegionContract(json.loads(json.dumps(r.contract)))
        next(n for n in broken.contract["body"]["nodes"] if n["op"] == "fmul")["a"].pop()
        self.assertIn("not valid", F.verify_extra_claim(broken, claim).reason)

    def test_plug_in(self):
        self.assertIsInstance(HACK, hacks.RegionHack)
        self.assertTrue(HACK.floats)
        self.assertFalse(HACK.accepts(self.regions[0]) and not self.regions[0].has_float)
        with self.assertRaises(TypeError):
            type("Mine", (F.FloatLawHack,), {"verify": lambda *a: True})
        found = F.discover(self.of["dot"])
        self.assertTrue(found and all(p.proved for p in found))

    def test_wired(self):
        """The one gate gives the same proof, discovery asks for it, and census.verdict calls it by its own name."""
        r = self.of["dot"].settled()
        claim = HACK.propose(r).claim
        with tempfile.TemporaryDirectory() as d:
            for cache in ({}, {"PARE_CONTRACT_CACHE": d}, {"PARE_CONTRACT_CACHE": d}):
                with mock.patch.dict(os.environ, cache):
                    for x in (claim, F.FloatLaw(claim.states, claim.outputs[1:]), F.FloatLaw()):
                        p, q = hacks.gate(r, hacks.Candidate("test", hacks.from_words(json.loads(json.dumps(hacks.in_words(x)))))), F.verify_extra_claim(r, x)
                        self.assertEqual((p.proved, p.reason, p.requires, json.dumps(p.summary, sort_keys=True)), (q.proved, q.reason, q.requires, json.dumps(q.summary, sort_keys=True)))
        around = region.load(ext.rust("around", AROUND, 3, FLOAT=1, UNDEF=1, CALLS=1))
        for outer, says in ((self.of["dot"], "FloatLaw"), (next(x for x in around if x.function == "half_norms" and x.is_loop and x.children), "FloatNest")):
            row = census.discover_region(outer.contract, {x.id: x.contract for x in outer.below()})
            self.assertEqual((census.verdict(row)[0], census.leans_on_newer(row)), ("float law", True))
            self.assertIn(says, {p["says"] for p in row["proofs"]})

    def test_an_integer_loop_around_floats(self):
        """The outer loop computes nothing with floating point itself. It is composed, of a loop that has a FloatLaw."""
        found = region.load(ext.rust("around", AROUND, 3, FLOAT=1, UNDEF=1, CALLS=1))
        outer = next(r for r in found if r.function == "row_sums" and r.is_loop and r.children)
        self.assertFalse(outer.has_float)
        self.assertTrue(outer.children[0].has_float)
        row = census.discover_region(outer.contract, {x.id: x.contract for x in outer.below()})
        self.assertEqual((census.verdict(row)[0], census.leans_on_newer(row)), ("composed", True))
        words = next(p["claim"] for p in row["proofs"] if p["says"] == "CompositionalLaw")
        r, judge = outer.settled(), lambda w: hacks.gate(outer.settled(), hacks.Candidate("test", hacks.from_words({"claim": "CompositionalLaw", **w}))).proved
        self.assertTrue(judge(words))
        (i, inner), = words["parts"]
        self.assertEqual(inner["claim"], "FloatLaw")
        text = json.dumps(inner)
        self.assertIn('"fadd"', text)
        for bad in (json.loads(text.replace('"fadd"', '"fsub"')), {**inner, "states": []}, {**inner, "claim": "FloatNest"}, {"claim": "FloatDeadGuard", "what": "exit", "index": 0}):
            with contextlib.suppress(TypeError):  # words that are no claim at all
                self.assertFalse(judge({**words, "parts": [[i, bad]]}), bad)

    def test_names_do_not_matter(self):
        global SOME
        SOME = [r for r in (*self.regions, *self.ir_all) if r.usable and r.has_float]
        for name, late, same, _ in census.in_processes(scramble_one, list(range(len(SOME))), WORKERS):
            self.assertTrue(same and not late, name)

    def test_damaged_claims(self):
        jobs = damaging(r for r in (*self.regions, *self.ir_all) if r.usable and r.has_float)
        self.assertGreater(mutation_report(census.in_processes(mutate_one, jobs, WORKERS), self.assertFalse), 250)


# -- reports ------------------------------------------------------------------------------------------------------------------

def show_log(log):
    for key in sorted({tuple(x[:3]) for x in log}):
        times = sorted(x[3] for x in log if tuple(x[:3]) == key)
        print(f"  {key[0]:9}{key[1]:6}{key[2]:8} {len(times):7} questions, median {1000 * times[len(times) // 2]:7.1f} ms, 99% {1000 * times[len(times) * 99 // 100]:7.0f} ms, longest {times[-1]:5.2f} s")


def mutation_report(found, refuse):
    """Counts, and calls `refuse` with True for every damaged claim that was accepted and is wrong. Returns how many were tried."""
    tried, accepted, regions, control = collections.Counter(), [], 0, collections.Counter()
    for name, rows in found:
        regions += bool(rows)
        for what, proved, verdict, why, old, new in rows:
            tried[what, "accepted" if proved else "refused" if "something else" in why else "no answer in time" if "in time" in why else "malformed or unsound"] += 1
            if proved:
                accepted.append((name, what, verdict, old, new))
            elif old and "something else" in why and not what.startswith("inner"):
                control[verdict == "seen"] += 1
    print(f"\n{sum(tried.values())} damaged claims about {regions} regions")
    for what in sorted({w for w, _ in tried}):
        print(f"  {what:24}", ", ".join(f"{how} {n}" for (w, how), n in tried.items() if w == what))
    save = ROOT / "target/pare-float-tests/accepted.json"
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(accepted, indent=1, default=str))
    wrong = [x for x in accepted if x[2] != "equal on 3000 runs"]
    print(f"  control: of {control.total()} damaged laws that the solvers refute, the judge sees the difference in {control[True]} within 40 runs")
    print(f"  accepted {len(accepted)}, of which the judge finds {len(wrong)} wrong")
    for x in (*wrong, *[x for x in accepted if x not in wrong][:12]):
        print("   ", *x)
    refuse(bool(wrong), wrong[:3])
    return sum(tried.values())


def float_regions(paths):
    every, seen, out = 1, set(), []
    if paths[0].startswith("every="):
        every, paths = int(paths[0][6:]), paths[1:]
    for path in paths:
        for r in region.load(path):
            if r.usable and r.has_float and r.digest not in seen:
                seen.add(r.digest)
                out.append(r)
    return out[::every]


def measure(paths):
    global SOME
    SOME = float_regions(paths)
    rows, start = [], time.time()
    for _, x in census.in_processes(understood_one, list(range(len(SOME))), WORKERS):
        rows.append(x)
    save = ROOT / "target/pare-float-tests" / f"measure-{'-'.join(Path(p).parent.name for p in paths if '=' not in p)[:80]}.json"
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(rows))
    print(f"{len(rows)} different regions with floating point in {time.time() - start:.0f} s")
    count = collections.Counter((x["kind"], "late" if x["late"] and x["law"] == "none" else x["law"]) for x in rows)
    for kind in sorted({k for k, _ in count}):
        total = sum(n for (k, _), n in count.items() if k == kind)
        print(f"  {kind:26}{total:6}  " + ", ".join(f"{law} {count[kind, law]}" for law in ("identified", "composed", "shape", "none", "refused", "unsound", "late") if count[kind, law]))
    print("  identified as:", ", ".join(f"{k} {n}" for k, n in collections.Counter(x["property"] for x in rows if x["law"] == "identified").most_common()))
    print("  not identified because:", ", ".join(f"{k} {n}" for k, n in collections.Counter(x["why"][:70] for x in rows if x["law"] != "identified").most_common(8)))
    dead = collections.Counter((d["about"], d["condition"], bool(d.get("panic"))) for x in rows for d, _ in x["dead"])
    print("  conditions that never change:", ", ".join(f"{a} {b}{' (panic)' if c else ''} {n}" for (a, b, c), n in dead.most_common()))
    print(f"  laws refused by the checker: {sum(x['law'] == 'refused' for x in rows)}, claims about conditions refused: {sum(x['refused'] for x in rows)}")
    show_log([q for x in rows for q in x["log"]])
    return rows


def with_children(entry):
    """A region of a profile, together with the contracts of those it runs, as census.discover_region puts them together."""
    regions = {k: region.RegionContract(c) for k, c in entry["near"].items()}
    for r in regions.values():
        r.regions = regions
    return region.RegionContract(entry["contract"], None, regions)


def runtime(profile_path):
    """The share of the executed instructions of each workload that is explained, by the plug-ins there were before and with
    this one. `runtime_bench` counts, as for the published numbers: a FloatLaw is taken as it takes a Law."""
    global SOME
    sys.path.insert(0, str(ROOT / "tools/pare_bench"))
    import runtime_bench as rb
    profile = json.loads(Path(profile_path).read_text())
    before, stats = rb.prove({"val": profile}, WORKERS, 20, 0.0, False, False)
    keys = [k for k in before if region.RegionContract(profile["regions"][k]["contract"]).has_float]
    SOME, after = [with_children(profile["regions"][k]) for k in keys], dict(before)
    found = {keys[i]: x for i, x in census.in_processes(understood_one, list(range(len(SOME))), WORKERS)}
    for k, x in found.items():
        if x["law"] in ("identified", "composed", "shape"):  # in the words of census.verdict
            says = {"says": "FloatNest" if x["law"] == "composed" else "FloatLaw", "by": HACK.name, "what": {"tier": x["law"], "property": x["property"]}}
            after[k] = {**before[k], "proofs": [*before[k]["proofs"], says]}
    before = {k: {**r, "proofs": [p for p in r["proofs"] if not p["says"].startswith("Float")]} for k, r in before.items()}
    (old, _), (new, left) = rb.score(profile, before), rb.score(profile, after)
    print(f"{len(before)} regions, {len(keys)} of them with floating point; the other plug-ins took {stats['cpu_all']} CPU s")
    print(f"{'':10}{'whole':>8}  explained before and after      by float laws before and after")
    for w in new:
        print(f"{w:10}{new[w]['whole']:8.1f}{old[w]['explained']:14.1f} -> {new[w]['explained']:5.1f}{old[w]['float law']:20.1f} -> {new[w]['float law']:5.1f}    shape only {new[w]['shape']:.1f}")
        for share, name, key, why in left[w][:8]:
            print(f"    left {share:5.1f}  {why}: {region.RegionContract(profile['regions'][key]['contract']).name if key else name}")
    weight = {w: collections.Counter() for w in profile["workloads"]}
    for w, x in profile["workloads"].items():
        total = sum(c[-1] for c in x["cells"])
        for c in x["cells"]:
            for k in c[3]:
                weight[w][k] += 100 * c[-1] / total
    for k in sorted(keys, key=lambda k: -max(weight[w][k] for w in weight)):
        x = found[k]
        print(f"  {max(weight[w][k] for w in weight):5.1f}  {x['law']:11}{x['property'] or x['why']:32} {x['seconds']:5.1f} s  {len(x['dead'])} dead  {x['name']}{'  LATE' if x['late'] else ''}")
        for y in x.get("summary", {}).get("states", ())[:4]:
            print(f"           {y['kind']}{', order matters' if y['order_sensitive'] else ''}: {y['text'][:150]}")
    show_log([q for x in found.values() for q in x["log"]])


def main(argv):
    global WORKERS
    if "--workers" in argv:
        i = argv.index("--workers")
        WORKERS = min(3, int(argv[i + 1]))
        del argv[i:i + 2]
    ext.WORKERS = WORKERS
    if argv and argv[0] == "measure":
        measure(argv[1:])
    elif argv and argv[0] == "scramble":
        global SOME
        SOME, n = float_regions([x for x in argv[1:] if x != "nested"]), collections.Counter()
        SOME = [r for r in SOME if r.children or "nested" not in argv]
        for name, late, same, law in census.in_processes(scramble_one, list(range(len(SOME))), WORKERS):
            n["late" if late else "same" if same else "different", law] += 1
            if not same and not late:
                print("different without names:", name)
        print(dict(n))
    elif argv and argv[0] == "mutate":
        jobs = damaging(float_regions(argv[1:]))

        def refuse(bad, what):
            if bad:
                raise SystemExit(f"a damaged claim was accepted: {what}")
        mutation_report(census.in_processes(mutate_one, jobs, WORKERS), refuse)
    elif argv and argv[0] == "runtime":
        runtime(argv[1])
    else:
        unittest.main(argv=[sys.argv[0], *argv])


if __name__ == "__main__":
    main(sys.argv[1:])
