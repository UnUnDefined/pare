#!/usr/bin/env python3
"""Tests of the extraction extensions in llvm-plugin/evis/evis_contract.cpp.

    python3 -B tools/test_pare_contract_cpp_ext.py [name ...]
    python3 -B tools/test_pare_contract_cpp_ext.py --schema-diff     prints the change to schema.py for `git apply`

Vector operations in the default mode, and the modes PARE_CONTRACT_UNDEF, PARE_CONTRACT_FLOAT and PARE_CONTRACT_BLOCKS.
Everything the plugin says is compared with the machine code LLVM makes from the same input, on random data. The contracts
are run by `Play` below, an interpreter that knows only the JSON and docs/layer1_cpp_extract_report.md: it shares no code
with verify.py. Floating point is computed with exact fractions and rounded once.

The three modes write terms that the stock reader does not know. SCHEMA_CHANGES is the whole change it needs. It is applied
here to a private copy, so these tests also show that the change suffices. The default mode has to pass the stock reader.
"""
import ctypes as ct
import difflib
import functools
import itertools
import json
import math
import multiprocessing
import os
import random
import re
import shutil
import subprocess
import sys
import types
import unittest
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import test_pare_contract as t  # noqa: E402
from pare_contract import census, hacks, schema, verify  # noqa: E402

WORK = ROOT / "target/pare-contract-ext-tests"
WORKERS = 4
CAPPED = "import os, runpy, sys; os.cpu_count = lambda: 2 * %d; sys.argv = sys.argv[1:]; sys.path.insert(0, os.path.dirname(sys.argv[0])); runpy.run_path(sys.argv[0], run_name='__main__')" % WORKERS
CPP = ROOT / "llvm-plugin/evis/evis_contract.cpp"
ALL = {"UNDEF": 1, "FLOAT": 1, "BLOCKS": 1}

# -- the reader --------------------------------------------------------------------------------

SCHEMA_CHANGES = [  # (before, after) in tools/pare_contract/schema.py
    ('''KINDS = {"loop", "acyclic_function", "function"}''',
     '''KINDS = {"loop", "acyclic_function", "function", "straight_block"}'''),
    ('''LEAVES = {"const",''',
     '''# IEEE-754 numbers as their bits. Each such node lists its fast-math flags in `fmf`, [] if there are none. Not in OPS:
# those are the operators on integers, which formulas and the checker know.
IEEE = {}
for _op in "fadd fsub fmul fdiv frem minnum maxnum minimum maximum minimumnum maximumnum copysign".split():
    IEEE[_op] = "WW"
for _op in "fneg fabs sqrt ffloor fceil ftrunc fround froundeven".split():
    IEEE[_op] = "W"
for _op in "sitofp uitofp fptosi fptoui fptosi_sat fptoui_sat fpext fptrunc".split():
    IEEE[_op] = "*"
IEEE.update(fma="WWW", fmuladd="WWW", fcmp="==")
FAST = {"reassoc", "nnan", "ninf", "nsz", "arcp", "contract", "afn"}
PREDICATES = {"oeq", "ogt", "oge", "olt", "ole", "one", "ord", "ueq", "ugt", "uge", "ult", "ule", "une", "uno"}
LEAVES = {"const",'''),
    ('''        need(op in OPS and len(args) == len(OPS[op]), f"node {i}: operator {op}")
''',
     '''        check_ieee(c, i, n, [nodes[a]["w"] for a in args])
        if op in IEEE:
            continue
        need(op in OPS and len(args) == len(OPS[op]), f"node {i}: operator {op}")
'''),
    ('''def check_nodes(c):
''',
     '''def check_ieee(c, i, n, got):
    """A floating-point term says so, has a format, and lists its fast-math flags."""
    op, w = n["op"], n["w"]
    fmf = n.get("fmf")
    need(fmf is None or (len(set(fmf)) == len(fmf) and set(fmf) <= FAST), f"node {i}: fast-math flags")
    if op not in IEEE:
        need("pred" not in n and (fmf is None or op == "ite"), f"node {i}: {op} with floating-point attributes")
        return
    need(len(got) == len(IEEE[op]) and all(g == w for shape, g in zip(IEEE[op], got) if shape == "W"), f"node {i}: {op} operands")
    need(op != "fcmp" or w == 1 and got[0] == got[1], f"node {i}: fcmp widths")
    need(c["metadata"].get("has_float") is True and fmf is not None, f"node {i}: undeclared floating point")
    need((n.get("pred") in PREDICATES) == (op == "fcmp"), f"node {i}: predicate")
    for bits in [got[0]] * (op not in ("sitofp", "uitofp")) + [w] * (op != "fcmp" and not op.startswith("fpto")):
        need(bits in (16, 32, 64), f"node {i}: no format of {bits} bits")
    need(op != "fpext" or got[0] < w, f"node {i}: fpext must widen")
    need(op != "fptrunc" or got[0] > w, f"node {i}: fptrunc must narrow")


def check_undef(c, poisoned, used):
    """Undefined values are declared, and no two terms are the same one."""
    ids, starts = [n.get("x") for n in c["body"]["nodes"] if n["op"] == "undef"], [p["init"] for p in c["body"].get("phis", ())]
    need(None not in ids and len(set(ids)) == len(ids), "two undefined values in one")
    need(c["metadata"]["undef_decides"] or not poisoned.intersection(used), "an undefined value decides something, and nobody says so")
    need(c["metadata"]["has_undef"] or not poisoned.intersection([*used, *starts]), "undeclared undefined values")


def check_nodes(c):
'''),
    ('''    need(not poisoned.intersection(used), "an undefined value decides something")
''',
     '''    if "undef_decides" in c["metadata"]:  # written with PARE_CONTRACT_UNDEF=1
        check_undef(c, poisoned, used)
    else:
        need(not poisoned.intersection(used), "an undefined value decides something")
'''),
]


SCHEMA = ROOT / "tools/pare_contract/schema.py"
MERGED = '"straight_block"' in SCHEMA.read_text()  # schema.py has the change: from then on there is only one reader


def reader(changed):
    """schema.py as a private module, with or without the change. A tree that has it already is used as it is."""
    text = SCHEMA.read_text()
    if changed and not MERGED:
        for old, new in SCHEMA_CHANGES:
            if text.count(old) != 1:
                raise RuntimeError(f"schema.py has changed: {old[:70]!r}")
            text = text.replace(old, new)
    m = types.ModuleType("schema_with_extensions" if changed else "schema_stock")
    exec(compile(text, m.__name__, "exec"), m.__dict__)
    return m


STOCK, NEW = reader(False), reader(True)


def schema_diff():
    """The change as a patch for `git apply`."""
    text = new = SCHEMA.read_text()
    for old, to in () if MERGED else SCHEMA_CHANGES:
        new = new.replace(old, to)
    name = "tools/pare_contract/schema.py"
    return "".join(difflib.unified_diff(text.splitlines(True), new.splitlines(True), f"a/{name}", f"b/{name}"))


# -- numbers -----------------------------------------------------------------------------------

FORMAT = {16: (11, 15), 32: (24, 127), 64: (53, 1023)}  # precision, largest exponent
NAN = object()


def bits_of(w, sign, exponent, fraction):
    p, _ = FORMAT[w]
    return sign << w - 1 | exponent << p - 1 | fraction


def nan(w):
    return bits_of(w, 0, 2 * FORMAT[w][1] + 1, 1 << FORMAT[w][0] - 2)


def is_nan(x, w):
    p, top = FORMAT[w]
    return (x >> p - 1) & 2 * top + 1 == 2 * top + 1 and x & (1 << p - 1) - 1 != 0


def number(x, w):
    """(sign, value): the value is a Fraction, math.inf without its sign, or NAN."""
    p, top = FORMAT[w]
    sign, e, f = x >> w - 1, (x >> p - 1) & 2 * top + 1, x & (1 << p - 1) - 1
    if e == 2 * top + 1:
        return sign, NAN if f else math.inf
    m, e = (f, 1) if e == 0 else (f | 1 << p - 1, e)
    v = Fraction(m) * Fraction(2) ** (e - top - (p - 1))
    return sign, -v if sign else v


def rounded(v, w, zero=0):
    """The number nearest to v, the even one of two. `zero` is the sign if v is exactly zero."""
    p, top = FORMAT[w]
    if v == 0:
        return zero << w - 1
    sign, v = int(v < 0), abs(v)
    e = v.numerator.bit_length() - v.denominator.bit_length()
    e -= Fraction(2) ** e > v
    e = max(e, 1 - top)
    m = round(v / Fraction(2) ** (e - p + 1))  # Python rounds a half to the even neighbour
    if m == 1 << p:
        m, e = m >> 1, e + 1
    if e > top:
        return bits_of(w, sign, 2 * top + 1, 0)
    return sign << w - 1 | ((e + top - 1) << p - 1) + m  # the carry of the hidden bit makes the exponent right


def infinity(w, sign):
    return bits_of(w, sign, 2 * FORMAT[w][1] + 1, 0)


def add(x, y, w):
    (s, a), (r, b) = number(x, w), number(y, w)
    if NAN in (a, b) or (math.inf == a == b and s != r):
        return nan(w)
    if a is math.inf or b is math.inf:
        return x if a is math.inf else y
    return rounded(a + b, w, s & r)


def multiply(x, y, w):
    (s, a), (r, b) = number(x, w), number(y, w)
    if NAN in (a, b) or (math.inf in (a, b) and 0 in (a, b)):
        return nan(w)
    return infinity(w, s ^ r) if math.inf in (a, b) else rounded(a * b, w, s ^ r)


def divide(x, y, w):
    (s, a), (r, b) = number(x, w), number(y, w)
    if NAN in (a, b) or a is b is math.inf or (a == 0 and b == 0):
        return nan(w)
    if b is math.inf or a == 0:
        return (s ^ r) << w - 1
    return infinity(w, s ^ r) if a is math.inf or b == 0 else rounded(a / b, w)


def remainder(x, y, w):
    (s, a), (_, b) = number(x, w), number(y, w)
    if NAN in (a, b) or a is math.inf or b == 0:
        return nan(w)
    return x if b is math.inf else rounded(a - b * math.trunc(a / b), w, s)


def fused(x, y, z, w):
    (s, a), (r, b), (q, c) = number(x, w), number(y, w), number(z, w)
    if NAN in (a, b, c) or (math.inf in (a, b) and 0 in (a, b)):
        return nan(w)
    if math.inf in (a, b):
        return nan(w) if c is math.inf and q != s ^ r else infinity(w, s ^ r)
    return z if c is math.inf else rounded(a * b + c, w, s ^ r if (s ^ r) == q else 0)


def root(x, w):
    s, a = number(x, w)
    if a is NAN or (s and a != 0):
        return nan(w)
    if a == 0 or a is math.inf:
        return x
    k = 2 * (FORMAT[w][1] + 80)  # enough bits, and one more if there is a rest
    scaled = a * 4 ** k
    r = math.isqrt(math.floor(scaled))
    return rounded(Fraction(2 * r + (r * r != scaled), 2) / Fraction(2) ** k, w)


def order(x, y, w):
    """None if one is no number, else -1, 0, 1."""
    (s, a), (r, b) = number(x, w), number(y, w)
    if NAN in (a, b):
        return None
    a, b = (-a if s and a is math.inf else a), (-b if r and b is math.inf else b)
    return (a > b) - (a < b)


def extreme(op, x, y, w):
    """minnum and maxnum: a number wins over a NaN, either zero may come out. minimum, maximum: a NaN wins. The last
    three words of the others: like minnum, but -0 < +0 as in minimum."""
    a, b = is_nan(x, w), is_nan(y, w)
    if a or b:
        return nan(w) if (a and b) or op in ("minimum", "maximum") else y if a else x
    d = order(x, y, w) or (y >> w - 1) - (x >> w - 1)
    return x if (d <= 0) == op.startswith("min") else y


def to_integer(x, w, got, signed):
    s, a = number(x, got)
    lo, hi = (-(1 << w - 1), (1 << w - 1) - 1) if signed else (0, (1 << w) - 1)
    if a is NAN:
        return None, 0
    v = (lo if s else hi) if a is math.inf else math.trunc(a)
    return v & (1 << w) - 1 if a is not math.inf and lo <= v <= hi else None, max(lo, min(hi, v)) & (1 << w) - 1


def nearby(x, w, how):
    s, a = number(x, w)
    if a is NAN or a is math.inf:
        return nan(w) if a is NAN else x
    half = Fraction(1, 2)
    v = {"ffloor": math.floor, "fceil": math.ceil, "ftrunc": math.trunc, "froundeven": round,
         "fround": lambda v: math.floor(v + half) if v >= 0 else math.ceil(v - half)}[how](a)
    return rounded(Fraction(v), w, s)


def ieee(n, v, widths, fuse):
    """The value of a floating-point node, None if it is poison."""
    op, w, got = n["op"], n["w"], widths[0]
    if op == "fcmp":
        d, p = order(v[0], v[1], got), n["pred"]
        if p in ("ord", "uno"):
            return int((d is None) == (p == "uno"))
        return int(p[0] == "u" if d is None else {"eq": d == 0, "gt": d > 0, "ge": d >= 0, "lt": d < 0, "le": d <= 0, "ne": d != 0}[p[1:]])
    if op in ("fneg", "fabs", "copysign"):
        top = 1 << w - 1
        return v[0] ^ top if op == "fneg" else v[0] & top - 1 | (v[1] & top if op == "copysign" else 0)
    if op in ("sitofp", "uitofp"):
        return rounded(Fraction(v[0] - (1 << got) if op == "sitofp" and v[0] >> got - 1 else v[0]), w)
    if op.startswith("fpto"):
        exact, near = to_integer(v[0], w, got, op.startswith("fptosi"))
        return near if op.endswith("_sat") else exact
    if op in ("fpext", "fptrunc"):
        s, a = number(v[0], got)
        return nan(w) if a is NAN else infinity(w, s) if a is math.inf else rounded(a, w, s)
    if op == "fsub":
        return nan(w) if is_nan(v[1], w) else add(v[0], v[1] ^ 1 << w - 1, w)
    if op in ("fma", "fmuladd"):
        return fused(*v, w) if op == "fma" or fuse else add(multiply(v[0], v[1], w), v[2], w)
    two = {"fadd": add, "fmul": multiply, "fdiv": divide, "frem": remainder}
    if op in two:
        return two[op](*v, w)
    if op == "sqrt":
        return root(v[0], w)
    if op in NEAREST:
        return nearby(v[0], w, op)
    return extreme(op, *v, w)


NEAREST = ("ffloor", "fceil", "ftrunc", "fround", "froundeven")


# -- an interpreter ----------------------------------------------------------------------------

def crc32c(state, data, w):
    for i in range(0, w, 8):
        state ^= data >> i & 255
        for _ in range(8):
            state = state >> 1 ^ (0x82F63B78 if state & 1 else 0)
    return state


def breaks_promise(n, v, r):
    """Is a flag of this integer operation violated? Then the result is poison."""
    op, w = n["op"], n["w"]
    s = [x - (1 << w) if x >> w - 1 else x for x in v]
    m = 1 << w
    exact = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b, "shl": lambda a, b: a << (v[1] if v[1] < 512 else 0)}
    for f in n.get("f", ()):
        if op in exact and (f == "nuw" and not 0 <= exact[op](*v) < m or f == "nsw" and not -m // 2 <= exact[op](*s) < m // 2):
            return True
        if op == "trunc" and f == "nuw" and v[0] != r or f == "disjoint" and v[0] & v[1]:
            return True
        if f == "exact" and (v[0] % v[1] if "div" in op else v[0] & (1 << v[1]) - 1):
            return True
    return False


class Undecided(Exception):
    """The run depends on a value that is poison: the source allows anything from here on."""


class Play:
    """One region on integers. `mem` maps address -> byte, None for a byte that nobody has written. A missing byte is
    an access the source does not make. `rng` chooses undefined values, `seen` counts them."""

    def __init__(self, c, mem, args=(), live=None, places=None, rng=None, fuse=False):
        self.c, self.mem, self.args, self.rng, self.fuse = c, mem, args, rng or random.Random(0), fuse
        self.nodes, self.places, self.live = c["body"]["nodes"], places or {}, live
        self.seen, self.memo, self.phis, self.k, self.taken = 0, {}, (), None, None
        self.last = None

    def leaf(self, n):
        op, x = n["op"], n.get("x")
        if op == "const":
            return int(n["v"])
        if op == "arg":
            return self.args[x]
        if op == "phi":
            return self.phis[x]
        if op == "iter":
            return self.k & (1 << n["w"]) - 1
        if op in ("load", "mem_result"):
            return self.loads[x]
        if op == "undef":
            self.seen += 1
            return self.rng.choice((0, (1 << n["w"]) - 1, self.rng.getrandbits(n["w"]), self.rng.getrandbits(n["w"])))
        if op == "global":
            return self.places[self.c["globals"][x]["name"]]
        if op == "opaque":
            return self.places[x]
        if op == "livein":
            return self.value(self.c["live_ins"][x]["def"]) if self.live is None else self.live[x]
        if op == "exit":
            return int(self.taken == x)
        if op == "loopout":
            return self.last.get(x)
        raise NotImplementedError(op)

    def value(self, i):
        if i in self.memo:
            return self.memo[i]
        self.memo[i] = r = self.compute(self.nodes[i])
        return r

    def compute(self, n):
        op, w, a = n["op"], n["w"], n.get("a")
        if a is None:
            return self.leaf(n)
        if op == "ite":
            c = self.value(a[0])
            return None if c is None else self.value(a[1] if c else a[2])
        first = self.value(a[0])
        if w == 1 and op in ("and", "or") and first == (op == "or"):
            return first
        v = [first, *map(self.value, a[1:])]
        if None in v:
            return None
        widths = [self.nodes[j]["w"] for j in a]
        if "fmf" in n and op != "ite":
            return ieee(n, v, widths, self.fuse)
        if op == "crc32c":
            return crc32c(*v, widths[1])
        r = t.meaning("add" if op == "gep" else op, w, widths[0], v, widths)
        return None if r is None or breaks_promise(n, v, r) else int(r)

    def sure(self, i):
        v = self.value(i)
        if v is None:
            raise Undecided
        return v

    def read(self, at, n):
        got = [self.mem[at + i] for i in range(n)]
        return None if None in got else int.from_bytes(bytes(got), "little")

    def step(self):
        """One turn. Returns the exit that was taken, or None for another turn."""
        c = self.c
        events = [(e["ord"], i, e) for i, e in enumerate(c["effects"])]
        self.loads = {}
        for _, i, e in sorted(events, key=lambda x: x[0]):
            on = self.sure(e["guard"])
            kind = e["kind"]
            if kind in ("load", "mem_compare", "mem_find"):
                self.loads[i] = None
            if not on:
                continue
            if kind == "load":
                self.loads[i] = self.read(self.sure(e["addr"]), e["bytes"])
            elif kind == "store":
                v, at = self.value(e["value"]), self.sure(e["addr"])
                for j in range(e["bytes"]):
                    self.mem[at + j]  # it must be there
                    self.mem[at + j] = None if v is None else v >> 8 * j & 255
            elif kind in ("bulk_copy_disjoint", "bulk_copy_overlap"):
                to, at, n = self.sure(e["dst"]), self.sure(e["src"]), self.sure(e["len"])
                data = [self.mem[at + j] for j in range(n)]
                for j in range(n):
                    self.mem[to + j]
                    self.mem[to + j] = data[j]
            elif kind == "bulk_fill":
                to, v = self.sure(e["dst"]), self.value(e["val"])
                for j in range(self.sure(e["len"])):
                    self.mem[to + j]
                    self.mem[to + j] = v
            elif kind == "mem_compare":
                p, q = self.sure(e["lhs"]), self.sure(e["rhs"])
                x, y = ([self.mem[at + j] for j in range(self.sure(e["len"]))] for at in (p, q))
                self.loads[i] = 0 if x == y else (1 << self.nodes[e["value"]]["w"]) - 1 if e["ordered"] and x < y else 1
            elif kind == "mem_find":
                p = self.sure(e["ptr"])
                self.loads[i] = next((p + j for j in range(self.sure(e["len"])) if self.mem[p + j] == self.value(e["val"])), 0)
            else:
                raise NotImplementedError(kind)
        for n, guard in c["body"]["assumes"]:
            if self.value(guard) and self.value(n) == 0:
                raise AssertionError(f"{c['metadata']['region_id']}: node {n} is assumed and does not hold")
        ways = [i for i, x in enumerate(c["exits"]) if self.sure(x["cond"])]
        again = c["kind"] == "loop" and self.sure(c["body"]["backedge"])
        if len(ways) + bool(again) != 1:
            raise AssertionError(f"{c['metadata']['region_id']} leaves by {ways}, another turn: {again}")
        return None if again else ways[0]

    def run(self, first=None, limit=1 << 16):
        """Until the region is left. Returns the number of the exit. `first`: the values the phis have on entry."""
        phis = self.c["body"].get("phis", ())
        if self.c["kind"] == "loop":
            self.phis = [self.value(p["init"]) for p in phis] if first is None else first
        for self.k in range(limit):
            self.memo = {}
            way = self.step()
            if way is not None:
                return way
            self.phis = [self.value(p["next"]) for p in phis]
        raise AssertionError("no end")

    def call(self):
        """A whole function: without loops, or one loop and what is around it. Returns the values, None for a panic."""
        if self.c["kind"] != "loop":
            x = self.c["exits"][self.run()]
            return [self.value(v) for v in x["values"]] if x["target_kind"] == "return" else None
        fn = self.c["function"]
        if self.sure(fn["enter"]):
            self.taken = self.run()
            self.last, self.k = {i: self.value(i) for i in self.outer()}, None
        else:
            self.taken = -1
            self.last = {}
        self.memo = {}
        for e in fn["ends"]:
            if self.sure(e["guard"]):
                return [self.value(v) for v in e["values"]] if e["kind"] == "return" else None
        raise AssertionError("the function does not end")

    def outer(self):
        return [n["x"] for n in self.nodes if n["op"] == "loopout"]


# -- running the compiler ----------------------------------------------------------------------

def environment(out, more):
    return {"PARE_CONTRACT_OUT": out, **{f"PARE_CONTRACT_{k}": v for k, v in more.items()}}


@functools.lru_cache(None)
def tool(name):
    return t.headers() / "bin" / name


def fresh(name):
    out = WORK / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    return out


def opt(name, text, passes="pare-contract", **more):
    """Contracts of hand-written IR, which goes in as it is."""
    out = fresh(name)
    (out / "in.ll").write_text(text)
    t.run([tool("opt"), f"-load-pass-plugin={t.plugin()}", f"-passes={passes}", "-disable-output", out / "in.ll"],
          {**environment(out, {"FUNCTION": 1, **more}), "LD_LIBRARY_PATH": t.headers() / "lib"})
    return out


def machine(out):
    """A library with the machine code LLVM makes from the same file."""
    env = {"LD_LIBRARY_PATH": t.headers() / "lib"}
    t.run([tool("llc"), "-O2", "-filetype=obj", "-relocation-model=pic", out / "in.ll", "-o", out / "in.o"], env)
    t.run(["gcc", "-shared", out / "in.o", "-lm", "-o", out / "lib.so"])
    return ct.CDLL(str(out / "lib.so"))


def rust(name, source, level, flags=(), **more):
    out = fresh(f"{name}-{level}")
    (out / "in.rs").write_text(source.replace('crate_type = "lib"', 'crate_type = "cdylib"'))
    t.run(t.RUST + [f"-Copt-level={level}", f"-Zllvm-plugins={t.plugin()}", *flags, out / "in.rs", "-o", out / "lib.so"],
          environment(out, {"FUNCTION": 1, **more}))
    return out


def by_name(contracts, whole=True):
    """Function -> its contract: the function without loops, or its only loop with what is around it."""
    out = {}
    for c in contracts:
        if c["kind"] in ("acyclic_function", "loop"):
            out.setdefault(c["metadata"]["function"], []).append(c)
    return {k: v[0] for k, v in out.items() if len(v) == 1}


def declined(c):
    return sorted({u["reason"] for u in c["unaccounted"]})


def operators(c):
    return {n["op"] for n in c["body"]["nodes"]}


TRIPLE = 'target triple = "x86_64-unknown-linux-gnu"\n'
CPU = 'attributes #0 = { nounwind "target-cpu"="x86-64-v3" "target-features"="+pclmul,+vpclmulqdq" }\n'


def ir_type(x):
    """v16i8 -> <16 x i8>, v4f32 -> <4 x float>, i32 and double stay."""
    m = re.fullmatch(r"v(\d+)([if])(\d+)", x)
    if not m:
        return x
    return f"<{m[1]} x {({'16': 'half', '32': 'float', '64': 'double'}[m[3]] if m[2] == 'f' else 'i' + m[3])}>"


def size_of(x):
    m = re.fullmatch(r"(?:v(\d+))?[if](\d+)", x)
    return int(m[1] or 1) * int(m[2]) // 8


def on_memory(name, result, params, body):
    """@name(ptr %o, ptr %p0, ...): loads %0, %1, ... , runs `body`, which computes %r, and stores that."""
    loads = "".join(f"  %{i} = load {ir_type(p)}, ptr %p{i}, align 1\n" for i, p in enumerate(params))
    pointers = "".join(f", ptr %p{i}" for i in range(len(params)))
    return f"define void @{name}(ptr noalias %o{pointers}) #0 {{\nentry:\n{loads}{body}  store {ir_type(result)} %r, ptr %o, align 1\n  ret void\n}}\n"


def vector_bytes(rng, size, lane):
    """Random, but with the values where things go wrong: 0, all ones, only the sign, and small numbers for shifts."""
    out = b""
    how = rng.randrange(6)
    while len(out) < size:
        top = 1 << 8 * lane - 1
        out += (rng.choice((0, 2 * top - 1, top, top - 1, 1, rng.randrange(8 * lane + 3))) if how == 0 else rng.randrange(8 * lane + 3) if how == 1
                else 0 if how == 2 and rng.random() < .8 else rng.getrandbits(8 * lane)).to_bytes(lane, "little")
    return out[:size] if how != 3 else bytes(size)


class Compared:
    """One function that reads and writes memory: the machine code and the contract, from the same bytes."""

    def __init__(self, library, name, contract, result, params):
        self.f, self.c, self.result, self.params = getattr(library, name), contract, size_of(result), [size_of(p) for p in params]
        self.f.restype = None

    def __call__(self, data, **how):
        buffers = [ct.create_string_buffer(b"\xa5" * self.result, self.result)] + [ct.create_string_buffer(d, len(d)) for d in data]
        args = [ct.addressof(b) for b in buffers]
        before = {a + i: x for a, b in zip(args, buffers) for i, x in enumerate(b.raw)}
        self.f(*map(ct.c_void_p, args))
        mem = dict(before)
        play = Play(self.c, mem, args, **how)
        assert play.call() == []
        for a, b in zip(args[1:], buffers[1:]):
            assert [mem[a + i] for i in range(len(b))] == list(b.raw), "an operand was changed"
        self.before, self.args = before, args
        return buffers[0].raw, [mem[args[0] + i] for i in range(self.result)]


# -- vector operations -------------------------------------------------------------------------

V128, V256 = {"b": "v16i8", "w": "v8i16", "d": "v4i32", "q": "v2i64"}, {"b": "v32i8", "w": "v16i16", "d": "v8i32", "q": "v4i64"}


def x86_table():
    """Name of the enumerator in LLVM without `x86_` -> (result, parameters). imm8 stands for a constant."""
    out = {"sse2_pmovmskb_128": ("i32", ["v16i8"]), "avx2_pmovmskb": ("i32", ["v32i8"]), "sse_movmsk_ps": ("i32", ["v4f32"]), "sse2_movmsk_pd": ("i32", ["v2f64"]),
           "avx_movmsk_ps_256": ("i32", ["v8f32"]), "avx_movmsk_pd_256": ("i32", ["v4f64"]), "ssse3_pshuf_b_128": ("v16i8", ["v16i8"] * 2), "avx2_pshuf_b": ("v32i8", ["v32i8"] * 2),
           "avx2_permd": ("v8i32", ["v8i32"] * 2), "avx2_permps": ("v8f32", ["v8f32", "v8i32"]), "avx_vpermilvar_ps": ("v4f32", ["v4f32", "v4i32"]),
           "avx_vpermilvar_ps_256": ("v8f32", ["v8f32", "v8i32"]), "avx_vpermilvar_pd": ("v2f64", ["v2f64", "v2i64"]), "avx_vpermilvar_pd_256": ("v4f64", ["v4f64", "v4i64"]),
           "sse41_pblendvb": ("v16i8", ["v16i8"] * 3), "avx2_pblendvb": ("v32i8", ["v32i8"] * 3), "sse41_blendvps": ("v4f32", ["v4f32"] * 3), "sse41_blendvpd": ("v2f64", ["v2f64"] * 3),
           "avx_blendv_ps_256": ("v8f32", ["v8f32"] * 3), "avx_blendv_pd_256": ("v4f64", ["v4f64"] * 3), "pclmulqdq": ("v2i64", ["v2i64", "v2i64", "imm8"]),
           "pclmulqdq_256": ("v4i64", ["v4i64", "v4i64", "imm8"]), "sse2_psad_bw": ("v2i64", ["v16i8"] * 2), "avx2_psad_bw": ("v4i64", ["v32i8"] * 2),
           "ssse3_pmadd_ub_sw_128": ("v8i16", ["v16i8"] * 2), "avx2_pmadd_ub_sw": ("v16i16", ["v32i8"] * 2), "sse2_pmadd_wd": ("v4i32", ["v8i16"] * 2), "avx2_pmadd_wd": ("v8i32", ["v16i16"] * 2),
           "ssse3_pmul_hr_sw_128": ("v8i16", ["v8i16"] * 2), "avx2_pmul_hr_sw": ("v16i16", ["v16i16"] * 2),
           "sse2_packsswb_128": ("v16i8", ["v8i16"] * 2), "sse2_packssdw_128": ("v8i16", ["v4i32"] * 2), "sse2_packuswb_128": ("v16i8", ["v8i16"] * 2), "sse41_packusdw": ("v8i16", ["v4i32"] * 2),
           "avx2_packsswb": ("v32i8", ["v16i16"] * 2), "avx2_packssdw": ("v16i16", ["v8i32"] * 2), "avx2_packuswb": ("v32i8", ["v16i16"] * 2), "avx2_packusdw": ("v16i16", ["v8i32"] * 2)}
    for level, v in (("sse2", V128), ("avx2", V256)):
        out.update({f"{level}_{op}": (v["w"], [v["w"]] * 2) for op in ("pmulh_w", "pmulhu_w", "pavg_w")})
        out[f"{level}_pavg_b"] = v["b"], [v["b"]] * 2
        out.update({f"{'ssse3' if v is V128 else level}_psign_{x}{'_128' if v is V128 else ''}": (v[x], [v[x]] * 2) for x in "bwd"})
        for op, lanes in (("psll", "wdq"), ("psrl", "wdq"), ("psra", "wd")):
            out.update({f"{level}_{op}i_{x}": (v[x], [v[x], "i32"]) for x in lanes})
            out.update({f"{level}_{op}_{x}": (v[x], [v[x], V128[x]]) for x in lanes})
    for x in "dq":
        for wide, v in (("", V128), ("_256", V256)):
            out.update({f"avx2_{op}_{x}{wide}": (v[x], [v[x]] * 2) for op in ("psllv", "psrlv")[: 2]})
            if x == "d":
                out[f"avx2_psrav_d{wide}"] = v[x], [v[x]] * 2
    for op in ("ptestz", "ptestc", "ptestnzc"):
        out[f"sse41_{op}"], out[f"avx_{op}_256"] = ("i32", ["v2i64"] * 2), ("i32", ["v4i64"] * 2)
    return out


X86 = x86_table()
REDUCE = ("add", "mul", "and", "or", "xor", "smax", "smin", "umax", "umin")


def listed(function):
    """The enumerators in a C++ function of the plugin."""
    body = re.search(rf"^\w[^\n]*\b{function}\(Intrinsic::ID ID\) \{{\n(.*?)^\}}", CPP.read_text(), re.S | re.M)[1]
    return set(re.findall(r"case Intrinsic::(\w+)", body))


def generic_vectors():
    """Vector code without target intrinsics: (name, result, parameters, body, declarations)."""
    out = []
    for v in ("v16i8", "v8i16", "v4i32", "v2i64", "v32i8", "v16i16", "v8i32", "v4i64"):
        T = ir_type(v)
        for op in ("bitreverse", "ctpop") + ("bswap",) * (not v.endswith("i8")):
            out.append((f"{op}_{v}", v, [v], f"  %r = call {T} @llvm.{op}.{v}({T} %0)\n", f"declare {T} @llvm.{op}.{v}({T})\n"))
        for op in ("ctlz", "cttz", "abs"):
            out.append((f"{op}_{v}", v, [v], f"  %r = call {T} @llvm.{op}.{v}({T} %0, i1 false)\n", f"declare {T} @llvm.{op}.{v}({T}, i1)\n"))
        for op in ("fshl", "fshr"):
            out.append((f"{op}_{v}", v, [v] * 3, f"  %r = call {T} @llvm.{op}.{v}({T} %0, {T} %1, {T} %2)\n", f"declare {T} @llvm.{op}.{v}({T}, {T}, {T})\n"))
        for op in ("umin", "smax", "uadd.sat", "ssub.sat"):
            out.append((f"{op.replace('.', '_')}_{v}", v, [v] * 2, f"  %r = call {T} @llvm.{op}.{v}({T} %0, {T} %1)\n", f"declare {T} @llvm.{op}.{v}({T}, {T})\n"))
        lanes, lane = int(re.match(r"v(\d+)", v)[1]), v.split("i")[1]
        for op in REDUCE:
            out.append((f"reduce_{op}_{v}", f"i{lane}", [v], f"  %r = call i{lane} @llvm.vector.reduce.{op}.{v}({T} %0)\n", f"declare i{lane} @llvm.vector.reduce.{op}.{v}({T})\n"))
        # a variable lane number in range, as `v[i & (N - 1)]` makes it, narrower and wider than the vector's lanes
        for iw in (32, 64):
            index = f"  %w = zext i8 %{{}} to i{iw}\n  %i = and i{iw} %w, {lanes - 1}\n"
            out.append((f"extract_{iw}_{v}", f"i{lane}", [v, "i8"], index.format(1) + f"  %r = extractelement {T} %0, i{iw} %i\n", ""))
            out.append((f"insert_{iw}_{v}", v, [v, f"i{lane}", "i8"], index.format(2) + f"  %r = insertelement {T} %0, i{lane} %1, i{iw} %i\n", ""))
    wide = "  %x = zext <32 x i8> %0 to <32 x i16>\n  %y = zext <32 x i8> %1 to <32 x i16>\n  %m = mul <32 x i16> %x, %y\n  %h = lshr <32 x i16> %m, splat (i16 8)\n  %r = trunc <32 x i16> %h to <32 x i8>\n"
    out.append(("through_512_bits", "v32i8", ["v32i8"] * 2, wide, ""))
    cast = "  %x = zext <16 x i16> %0 to <16 x i32>\n  %y = bitcast <16 x i32> %x to <8 x i64>\n  %z = bitcast <8 x i64> %y to <64 x i8>\n  %r = shufflevector <64 x i8> %z, <64 x i8> poison, <32 x i32> <" + ", ".join(f"i32 {(i * 7 + 1) % 64}" for i in range(32)) + ">\n"
    out.append(("bitcast_of_512_bits", "v32i8", ["v16i16"], cast, ""))
    out.append(("mask_to_bits", "i32", ["v32i8", "v32i8"], "  %x = icmp slt <32 x i8> %0, %1\n  %r = bitcast <32 x i1> %x to i32\n", ""))
    out.append(("reduce_or_of_i1", "i8", ["v16i8", "v16i8"], "  %x = icmp eq <16 x i8> %0, %1\n  %b = call i1 @llvm.vector.reduce.or.v16i1(<16 x i1> %x)\n  %r = zext i1 %b to i8\n", "declare i1 @llvm.vector.reduce.or.v16i1(<16 x i1>)\n"))
    return out


def lane_bytes(x):
    m = re.search(r"[if](\d+)$", x)
    return int(m[1]) // 8


def x86_functions():
    """Each intrinsic with operands from memory, and with a constant second operand, which is written out differently."""
    functions = []
    for name, (result, types_) in sorted(X86.items()):
        call = "llvm.x86." + name.replace("_", ".")
        real = [p for p in types_ if p != "imm8"]
        sig = ", ".join("i8 immarg" if p == "imm8" else ir_type(p) for p in types_)
        declare = f"declare {ir_type(result)} @{call}({sig})\n"
        for imm in ((0, 1, 16, 17) if "imm8" in types_ else (None,)):
            args = ", ".join(f"i8 {imm}" if p == "imm8" else f"{ir_type(p)} %{i}" for i, p in enumerate(types_))
            functions.append((f"{name}{'' if imm is None else f'_{imm:x}'}", result, real, f"  %r = call {ir_type(result)} @{call}({args})\n", declare))
        if len(types_) == 2 and "f" not in types_[1]:
            rng = random.Random(name)
            for k in range(2):
                m = re.fullmatch(r"v(\d+)i(\d+)", types_[1])
                lanes = [rng.choice((rng.getrandbits(int(m[2])), rng.randrange(int(m[2]) + 2))) for _ in range(int(m[1]))] if m else []
                if m and re.search(r"ps[rl][al]_", name):  # one count in the low 64 bits
                    lanes = [rng.randrange(int(m[2]) + 2)] + [0] * (len(lanes) - 1)
                value = "<" + ", ".join(f"i{m[2]} {x}" for x in lanes) + ">" if m else str((3, 40)[k])
                functions.append((f"{name}_const{k}", result, [types_[0]], f"  %r = call {ir_type(result)} @{call}({ir_type(types_[0])} %0, {ir_type(types_[1])} {value})\n", declare))
    return functions


def module_of(functions, write=None):
    """IR with these functions and what they call."""
    return TRIPLE + "".join((write or on_memory)(*f[:4]) for f in functions) + "".join(sorted({f[4] for f in functions})) + CPU


class Vectors(unittest.TestCase):
    """Vector operations are written out in operators the stock reader knows, in the default mode."""

    def build(self, name, functions):
        """functions: (name, result, parameters, body, declarations)."""
        out = opt(name, module_of(functions))
        contracts = by_name(STOCK.load(out).contracts)
        library = machine(out)
        return {f[0]: Compared(library, f[0], contracts[f[0]], f[1], f[2]) for f in functions}

    def check(self, functions, params, trials):
        rng = random.Random(17)
        for name, f in functions.items():
            with self.subTest(function=name):
                self.assertTrue(f.c["contract_complete"], f.c["unaccounted"])
                for _ in range(trials):
                    data = [vector_bytes(rng, size_of(p), lane_bytes(p)) for p in params[name]]
                    want, got = f(data)
                    self.assertEqual(want.hex(), bytes(got).hex(), [d.hex() for d in data])
                    mem = dict(f.before)  # and once more with the stock interpreter
                    self.assertEqual(verify.run_concrete(f.c, f.args, mem), [])
                    self.assertEqual(want, bytes(mem[f.args[0] + i] for i in range(len(want))))

    def test_table_is_the_plugins(self):
        known = {f"x86_{x}" for x in X86} | {f"vector_reduce_{x}" for x in REDUCE}
        self.assertEqual(listed("vectorIntrinsic"), known)

    def intrinsics(self, part, trials):
        functions = [f for i, f in enumerate(x86_functions()) if i % 3 == part]
        params = {f[0]: f[2] for f in functions}
        self.check(self.build(f"x86-{part}", functions), params, trials)

    def test_x86_0(self):
        self.intrinsics(0, 25)

    def test_x86_1(self):
        self.intrinsics(1, 25)

    def test_x86_2(self):
        self.intrinsics(2, 25)

    def test_generic(self):
        functions = generic_vectors()
        self.check(self.build("generic", functions), {f[0]: f[2] for f in functions}, 12)

    def test_unaligned_load(self):
        functions = [(f"ldu_{bits}", v, [v], f"  %r = call {ir_type(v)} @llvm.x86.{name}(ptr %p0)\n", f"declare {ir_type(v)} @llvm.x86.{name}(ptr)\n")
                     for bits, v, name in ((128, "v16i8", "sse3.ldu.dq"), (256, "v32i8", "avx.ldu.dq.256"))]
        built = self.build("ldu", functions)
        self.check(built, {f[0]: f[2] for f in functions}, 10)
        for f in built.values():
            loads = [e for e in f.c["effects"] if e["kind"] == "load"]
            self.assertEqual(len(loads), 2)  # the one of the wrapper, and this one
            self.assertEqual({e["bytes"] for e in loads}, {size_of(f_[1]) for f_ in functions if f_[0] == f.c["metadata"]["function"]})
        out = opt("ldu-loop", TRIPLE + """define i32 @f(ptr %p, i64 %n) #0 {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %a = phi i32 [ 0, %entry ], [ %b, %loop ]
  %q = getelementptr inbounds i8, ptr %p, i64 %i
  %v = call <16 x i8> @llvm.x86.sse3.ldu.dq(ptr %q)
  %m = call i32 @llvm.x86.sse2.pmovmskb.128(<16 x i8> %v)
  %b = add i32 %a, %m
  %next = add nuw i64 %i, 16
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %done
done:
  ret i32 %b
}
declare <16 x i8> @llvm.x86.sse3.ldu.dq(ptr)
declare i32 @llvm.x86.sse2.pmovmskb.128(<16 x i8>)
""" + CPU)
        c = by_name(STOCK.load(out).contracts)["f"]
        self.assertTrue(c["contract_complete"], c["unaccounted"])
        self.assertEqual([(r["kind"], r["stride_bytes"]) for r in c["footprint"]["ranges"]], [("affine", 16)])

    def test_lane_past_the_end_is_poison(self):
        """No value is made up for `extractelement %v, 9` of 4 lanes, whether the index is constant or not."""
        text = TRIPLE + on_memory("var", "i32", ["v4i32", "i32"], "  %r = extractelement <4 x i32> %0, i32 %1\n") + \
            on_memory("var64", "i32", ["v4i32", "i64"], "  %r = extractelement <4 x i32> %0, i64 %1\n") + CPU
        for c in STOCK.load(opt("past-the-end", text)).contracts:
            self.assertTrue(c["contract_complete"])
            for index, poison in ((3, False), (4, True), (9, True), (1 << 31, True), (1 << 26, True)):
                mem = {i: 0 for i in range(4)} | {100 + i: i for i in range(16)} | {200 + i: x for i, x in enumerate(index.to_bytes(8, "little"))}
                Play(c, mem, [0, 100, 200]).call()
                self.assertEqual(mem[0] is None, poison, index)

    def test_what_stays_declined(self):
        text = TRIPLE + on_memory("wide_load", "v16i32", ["v16i32"], "  %r = add <16 x i32> %0, %0\n") + \
            on_memory("other", "v16i8", ["v16i8", "v16i8"], "  %r = call <16 x i8> @llvm.x86.aesni.aesenc.x(<16 x i8> %0, <16 x i8> %1)\n").replace("aesni.aesenc.x", "vgf2p8mulb.128") + \
            on_memory("half", "v16i8", ["v16i8", "v16i8"], "  %x = bitcast <16 x i8> %0 to <2 x i64>\n  %y = bitcast <16 x i8> %1 to <2 x i64>\n  %z = call <2 x i64> @llvm.x86.aesni.aesenc(<2 x i64> %x, <2 x i64> %y)\n  %r = bitcast <2 x i64> %z to <16 x i8>\n") + \
            "declare <16 x i8> @llvm.x86.vgf2p8mulb.128(<16 x i8>, <16 x i8>)\ndeclare <2 x i64> @llvm.x86.aesni.aesenc(<2 x i64>, <2 x i64>)\n" + \
            'attributes #0 = { nounwind "target-features"="+avx512f,+aes,+gfni" }\n'
        got = {c["metadata"]["function"]: declined(c) for c in STOCK.load(opt("declined-vectors", text)).contracts}
        self.assertEqual(got, {"wide_load": ["vector_op"], "other": ["vector_op"], "half": ["vector_op"]})

    def test_rust_intrinsics_in_loops(self):
        """The kernels of real crates: Adler sums, carry-less folding, a byte class lookup. Proved footprints included."""
        out = rust("simd", STD + SIMD_RS, "3", ["-Ctarget-cpu=x86-64-v3", "-Ctarget-feature=+pclmulqdq"])
        contracts, rng = by_name(STOCK.load(out).contracts), random.Random(5)
        library = ct.CDLL(str(out / "lib.so"))
        for name in ("adler", "fold", "classes"):
            c = contracts[name]
            self.assertTrue(c["contract_complete"], (name, c["unaccounted"]))
            self.assertTrue(verify.check_self(c).ok, name)
            f = getattr(library, name)
            f.restype = ct.c_uint64
            for _ in range(25):
                n = rng.randrange(1, 9) * 16
                data = ct.create_string_buffer(rng.randbytes(n), n)
                mem = {ct.addressof(data) + i: x for i, x in enumerate(data.raw)}
                table = {g["name"]: 1 << 40 | i << 20 for i, g in enumerate(c["globals"])}
                for g in c["globals"]:
                    mem.update({table[g["name"]] + i: x for i, x in enumerate(bytes.fromhex(g["bytes"] or ""))})
                self.assertEqual(Play(c, mem, [ct.addressof(data), n], places=table).call(), [f(data, ct.c_uint64(n))], name)


STD = """#![crate_type = "lib"]
#![allow(unused_unsafe, unsafe_op_in_unsafe_fn, unused_assignments)]
"""
SIMD_RS = """
use std::arch::x86_64::*;
#[no_mangle] #[target_feature(enable = "avx2")] pub unsafe fn adler(p: *const u8, n: usize) -> u64 {
    let (mut a, mut b, mut i) = (_mm_setzero_si128(), _mm_setzero_si128(), 0);
    let weights = _mm_setr_epi8(16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1);
    while i < n {
        let v = _mm_loadu_si128(p.add(i) as *const __m128i);
        b = _mm_add_epi32(b, _mm_madd_epi16(_mm_maddubs_epi16(v, weights), _mm_set1_epi16(1)));
        a = _mm_add_epi32(a, _mm_sad_epu8(v, _mm_setzero_si128()));
        i += 16;
    }
    (_mm_cvtsi128_si64(a) as u64).wrapping_mul(31).wrapping_add(_mm_cvtsi128_si64(b) as u64) ^ _mm_extract_epi64::<1>(b) as u64
}
#[no_mangle] #[target_feature(enable = "pclmulqdq,sse4.1")] pub unsafe fn fold(p: *const u8, n: usize) -> u64 {
    let keys = _mm_set_epi64x(0x1751997d0, 0x0ccaa009e);
    let (mut x, mut i) = (_mm_setzero_si128(), 0);
    while i < n {
        let y = _mm_xor_si128(_mm_clmulepi64_si128::<0x00>(x, keys), _mm_clmulepi64_si128::<0x11>(x, keys));
        x = _mm_xor_si128(y, _mm_lddqu_si128(p.add(i) as *const __m128i));
        i += 16;
    }
    _mm_cvtsi128_si64(x) as u64 ^ _mm_extract_epi64::<1>(x) as u64
}
#[no_mangle] #[target_feature(enable = "avx2")] pub unsafe fn classes(p: *const u8, n: usize) -> u64 {
    let low = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 3, 5, 9, 17, 33, 65, 6, 10);
    let high = _mm_setr_epi8(1, 0, 3, 0, 7, 0, 15, 0, 31, 0, 63, 0, 127, 0, -1, 0);
    let (mut sum, mut i) = (0u64, 0);
    while i < n {
        let v = _mm_loadu_si128(p.add(i) as *const __m128i);
        let hit = _mm_and_si128(_mm_shuffle_epi8(low, v), _mm_shuffle_epi8(high, _mm_and_si128(_mm_srli_epi16::<4>(v), _mm_set1_epi8(15))));
        sum = sum.rotate_left(7) ^ _mm_movemask_epi8(_mm_cmpeq_epi8(hit, _mm_setzero_si128())) as u32 as u64;
        i += 16;
    }
    sum
}
"""


# -- floating point ----------------------------------------------------------------------------

FP = {"half": 16, "float": 32, "double": 64}
PREDICATES = ("oeq", "ogt", "oge", "olt", "ole", "one", "ord", "ueq", "ugt", "uge", "ult", "ule", "une", "uno")
BINARY, UNARY = ("fadd", "fsub", "fmul", "fdiv", "frem"), ("fneg",)
CALLS1 = {"fabs": "fabs", "sqrt": "sqrt", "floor": "ffloor", "ceil": "fceil", "trunc": "ftrunc", "round": "fround", "roundeven": "froundeven", "rint": "froundeven", "nearbyint": "froundeven"}
CALLS2 = {x: x for x in ("copysign", "minnum", "maxnum", "minimum", "maximum", "minimumnum", "maximumnum")}
BITWISE = ("fneg", "fabs", "copysign")


def float_functions():
    """(name, result, parameters, body, declarations, operator, how results are compared)."""
    out = []
    for name, w in FP.items():
        for lanes in sorted({1, 128 // w, 256 // w})[: 1 if w == 16 else 3]:
            v = f"v{lanes}f{w}" if lanes > 1 else f"f{w}"
            T, tag = ir_type(v) if lanes > 1 else name, f"{name}_{lanes}"
            for op in BINARY:
                if op != "frem" or lanes == 1:
                    out.append((f"{op}_{tag}", v, [v] * 2, f"  %r = {op} {T} %0, %1\n", "", op, "number"))
            out.append((f"fneg_{tag}", v, [v], f"  %r = fneg {T} %0\n", "", "fneg", "bits"))
            if lanes > 1:  # LLVM has a form of its own for constants of which all lanes are equal
                mixed = ", ".join(f"{name} {i}.25" for i in range(lanes))
                for what, c in {"same": f"splat ({name} 1.5)", "minus0": f"splat ({name} -0.0)", "zero": "zeroinitializer", "mixed": f"<{mixed}>"}.items():
                    out.append((f"fadd_{what}_{tag}", v, [v], f"  %r = fadd {T} %0, {c}\n", "", "fadd", "number"))
            for calls, n in ((CALLS1, 1), (CALLS2, 2)) if w > 16 else ():
                for call, op in calls.items():
                    args = ", ".join(f"{T} %{i}" for i in range(n))
                    out.append((f"{call}_{tag}", v, [v] * n, f"  %r = call {T} @llvm.{call}.{v}({args})\n", f"declare {T} @llvm.{call}.{v}({', '.join([T] * n)})\n", op,
                                "bits" if op in BITWISE else "zero" if op in ("minnum", "maxnum") else "number"))
            for call in ("fma", "fmuladd") if w > 16 else ():
                out.append((f"{call}_{tag}", v, [v] * 3, f"  %r = call {T} @llvm.{call}.{v}({T} %0, {T} %1, {T} %2)\n", f"declare {T} @llvm.{call}.{v}({T}, {T}, {T})\n", call, "number"))
            for p in PREDICATES:
                i = f"v{lanes}i8" if lanes > 1 else "i8"
                b = f"<{lanes} x i1>" if lanes > 1 else "i1"
                out.append((f"fcmp_{p}_{tag}", i, [v] * 2, f"  %c = fcmp {p} {T} %0, %1\n  %r = zext {b} %c to {ir_type(i)}\n", "", "fcmp", "bits"))
        for iw in (8, 16, 32, 64):
            for op in ("sitofp", "uitofp"):
                out.append((f"{op}_{iw}_{name}", f"f{w}", [f"i{iw}"], f"  %r = {op} i{iw} %0 to {name}\n", "", op, "bits"))
            for op in ("fptosi", "fptoui"):
                out.append((f"{op}_{iw}_{name}", f"i{iw}", [f"f{w}"], f"  %r = {op} {name} %0 to i{iw}\n", "", op, "bits"))
                out.append((f"{op}_sat_{iw}_{name}", f"i{iw}", [f"f{w}"], f"  %r = call i{iw} @llvm.{op}.sat.i{iw}.f{w}({name} %0)\n", f"declare i{iw} @llvm.{op}.sat.i{iw}.f{w}({name})\n", op + "_sat", "bits"))
        for wide, k in FP.items():
            if k > w:
                out.append((f"fpext_{name}_{wide}", f"f{k}", [f"f{w}"], f"  %r = fpext {name} %0 to {wide}\n", "", "fpext", "number"))
                out.append((f"fptrunc_{wide}_{name}", f"f{w}", [f"f{k}"], f"  %r = fptrunc {wide} %0 to {name}\n", "", "fptrunc", "number"))
    return out


def ir_scalar(x):
    return {"f16": "half", "f32": "float", "f64": "double"}.get(x, ir_type(x))


def float_memory(name, result, params, body):
    text = on_memory(name, result, params, body)
    return re.sub(r"\bf(16|32|64)\b(?=[ ,])", lambda m: ir_scalar(m[0]), text)


def some_number(rng, w, quiet=False):
    p, top = FORMAT[w]
    sign = rng.getrandbits(1) << w - 1
    kind = rng.randrange(8)
    if kind == 0:
        return sign | rng.choice((0, 1, (1 << p - 1) - 1, 1 << p - 1, infinity(w, 0) - 1, infinity(w, 0), nan(w)))
    if kind == 1:
        return sign | nan(w) | rng.getrandbits(p - 2)
    if kind == 2:  # a small integer or half of one
        return rounded(Fraction(rng.randrange(-300, 300), rng.choice((1, 2))), w)
    if kind == 3:  # around the limits of integer types
        return rounded(Fraction((1 << rng.choice((7, 8, 15, 16, 31, 32, 63, 64))) + rng.randrange(-2, 3)) * rng.choice((1, -1)), w)
    if kind == 4:
        return sign | rng.randrange(1 << p - 1)  # subnormal
    if kind == 5:
        return sign | top - rng.randrange(3) << p - 1 | rng.getrandbits(p - 1)
    x = rng.getrandbits(w)
    return x | 1 << p - 2 if quiet and is_nan(x, w) else x


def some_bytes(rng, kind, near=None):
    m = re.fullmatch(r"(?:v(\d+))?([if])(\d+)", kind)
    w = int(m[3])
    lanes = [some_number(rng, w, True) if m[2] == "f" else rng.choice((rng.getrandbits(w), (1 << w) - 1, 1 << w - 1, rng.randrange(1 << w // 2))) for _ in range(int(m[1] or 1))]
    if near and rng.random() < .3 and m[2] == "f" and len(near) == len(lanes) * w // 8:  # equal, or nearly
        lanes = [max(0, int.from_bytes(near[i * w // 8:(i + 1) * w // 8], "little") ^ rng.choice((0, 0, 1, 1 << w - 1))) for i in range(len(lanes))]
    return b"".join(x.to_bytes(w // 8, "little") for x in lanes)


def same(want, got, kind, how):
    """Do the lanes agree? Which NaN comes out is open, and for minnum of two zeros which zero."""
    if None in list(got):
        return True  # poison: the source allows any result
    w = int(re.search(r"(\d+)$", kind)[1])
    for i in range(0, len(want), w // 8):
        x, y = (int.from_bytes(bytes(v[i:i + w // 8]), "little") for v in (want, got))
        if x != y and not (how != "bits" and is_nan(x, w) and is_nan(y, w)) and not (how == "zero" and (x | y) << 1 & (1 << w) - 1 == 0):
            return False
    return True


FLOAT_RS = """
#[no_mangle] pub fn dot(a: &[f32], b: &[f32]) -> f32 { let mut s = 0.0; for (x, y) in a.iter().zip(b) { s += x * y } s }
#[no_mangle] pub fn poly(c: &[f64], x: f64) -> f64 { let mut s = 0.0; for k in c { s = s * x + k } s }
#[no_mangle] pub fn largest(a: &[f32]) -> f32 { let mut m = f32::NEG_INFINITY; for &x in a { if x > m { m = x } } m }
#[no_mangle] pub fn min_max(a: &[f64]) -> f64 { let mut m = 0.0f64; for &x in a { m = m.max(x).min(1e300) } m }
#[no_mangle] pub fn norm(a: &[f64]) -> f64 { let mut s = 0.0; for &x in a { s += x * x } s.sqrt() }
#[no_mangle] pub fn count_positive(a: &[f32]) -> u64 { let mut n = 0; for &x in a { n += (x > 0.0) as u64 } n }
#[no_mangle] pub fn to_bytes(a: &[f32]) -> u64 { let mut n = 0u64; for &x in a { n = n.wrapping_mul(31).wrapping_add((x * 255.0) as u8 as u64) } n }
#[no_mangle] pub fn blend(a: &[f32]) -> f64 { let mut s = 0.0f64; for (i, &x) in a.iter().enumerate() { s += x as f64 / (i as f64 + 0.5) } s }
#[no_mangle] pub fn horner(a: &[f32], x: f32) -> f32 { let mut s = 1.0f32; for &k in a { s = s.mul_add(x, k) } s }
"""


class Floats(unittest.TestCase):
    """PARE_CONTRACT_FLOAT=1: IEEE-754 as it is, with LLVM's fast-math flags as they are."""

    @classmethod
    def setUpClass(cls):
        cls.functions = float_functions()
        cls.out = opt("floats", module_of(cls.functions, float_memory), FLOAT=1)
        cls.contracts = by_name(NEW.load(cls.out).contracts)
        cls.library = machine(cls.out)

    def operation(self, part):
        rng = random.Random(part)
        for name, result, params, _, _, op, how in self.functions[part::3]:
            with self.subTest(function=name):
                c = self.contracts[name]
                self.assertTrue(c["contract_complete"], c["unaccounted"])
                self.assertIs(c["metadata"]["has_float"], True)
                mine = [n for n in c["body"]["nodes"] if "fmf" in n]
                self.assertTrue(mine and {n["op"] for n in mine} == {op}, mine)
                self.assertEqual([n["fmf"] for n in mine], [[]] * len(mine))  # nothing is allowed that was not asked for
                f = Compared(self.library, name, c, result, params)
                undefined, trials = 0, 60 if "v" not in result else 15
                for _ in range(trials):
                    data = []
                    for p in params:
                        data.append(some_bytes(rng, p, data[0] if data else None))
                    want, got = f(data)
                    undefined += None in got
                    w = lane_bytes(result)
                    if op in ("minimumnum", "maximumnum"):
                        # LLVM 23.1 for x86 takes the sign from the first operand even if that is a NaN: the number that
                        # maximumnum(NaN, -1) returns is 1. The contract says what LangRef says, -1.
                        for i in range(0, len(want), w):
                            x, y = (d[i:i + w] for d in data)
                            if is_nan(int.from_bytes(x, "little"), 8 * w) and not is_nan(int.from_bytes(y, "little"), 8 * w):
                                self.assertEqual(bytes(got[i:i + w]), y)
                                want = want[:i] + y + want[i + w:]
                    ok = same(want, got, result, how)
                    if not ok and op == "fmuladd":  # rounded once or twice, in each lane as it likes
                        both = [f(data, fuse=x)[1] for x in (False, True)]
                        ok = all(any(same(want[i:i + w], b[i:i + w], f"f{8 * w}", how) for b in both) for i in range(0, len(want), w))
                    self.assertTrue(ok, (name, [d.hex() for d in data], want.hex(), got))
                self.assertLess(undefined, trials)
                self.assertTrue(not undefined or op in ("fptosi", "fptoui"))

    def test_operations_0(self):
        self.operation(0)

    def test_operations_1(self):
        self.operation(1)

    def test_operations_2(self):
        self.operation(2)

    def test_reductions_and_x86_max(self):
        functions = []
        for w, name in ((32, "float"), (64, "double")):
            for v in (f"v{128 // w}f{w}", f"v{256 // w}f{w}"):
                T = ir_type(v)
                for op in ("fadd", "fmul"):
                    functions.append((f"{op}_{v}", f"f{w}", [f"f{w}", v], f"  %r = call {name} @llvm.vector.reduce.{op}.{v}({name} %0, {T} %1)\n", f"declare {name} @llvm.vector.reduce.{op}.{v}({name}, {T})\n"))
                for op in ("fmin", "fmax", "fminimum", "fmaximum"):
                    functions.append((f"{op}_{v}", f"f{w}", [v], f"  %r = call {name} @llvm.vector.reduce.{op}.{v}({T} %0)\n", f"declare {name} @llvm.vector.reduce.{op}.{v}({T})\n"))
                for op in ("max", "min"):
                    full = f"{'sse' if w == 32 else 'sse2'}.{op}.p{name[0]}" if v[1] != str(256 // w)[0] else f"avx.{op}.p{name[0]}.256"
                    functions.append((f"x86_{op}_{v}", v, [v, v], f"  %r = call {T} @llvm.x86.{full.replace('.pf', '.ps')}({T} %0, {T} %1)\n", f"declare {T} @llvm.x86.{full.replace('.pf', '.ps')}({T}, {T})\n"))
        out = opt("reduce", module_of(functions, float_memory), FLOAT=1)
        contracts, library, rng = by_name(NEW.load(out).contracts), machine(out), random.Random(3)
        for name, result, params, *_ in functions:
            with self.subTest(function=name):
                self.assertTrue(contracts[name]["contract_complete"], contracts[name]["unaccounted"])
                f = Compared(library, name, contracts[name], result, params)
                for _ in range(40):
                    data = [some_bytes(rng, p) for p in params]
                    want, got = f(data)
                    # maxps gives its second operand if one is a NaN: even the bits are certain
                    self.assertTrue(same(want, got, result, "bits" if name.startswith("x86") else "zero" if name.startswith(("fmin_", "fmax_")) else "number"), (name, data, want, got))

    def test_every_flag_is_kept(self):
        flags = {"nnan", "ninf", "nsz", "arcp", "contract", "afn", "reassoc"}
        cases = {**{f: {f} for f in flags}, "fast": flags, "reassoc nsz": {"reassoc", "nsz"}, "": set()}
        text, want = TRIPLE, {}
        for i, (words, exact) in enumerate(cases.items()):
            text += f"""define float @f{i}(float %x, float %y, i1 %c) #0 {{
  %a = fadd {words} float %x, %y
  %b = fmul float %a, %y
  %d = call {words} float @llvm.sqrt.f32(float %b)
  %e = fcmp {words} olt float %d, %x
  %s = select {words} i1 %c, float %d, float %x
  %z = zext i1 %e to i32
  %w = bitcast i32 %z to float
  %r = fsub {words} float %s, %w
  ret float %r
}}
"""
            want[f"f{i}"] = exact
        for c in NEW.load(opt("flags", text + "declare float @llvm.sqrt.f32(float)\n" + CPU, FLOAT=1)).contracts:
            exact = want[c["metadata"]["function"]]
            for n in c["body"]["nodes"]:
                if n["op"] in ("fadd", "sqrt", "fcmp", "fsub"):
                    self.assertEqual(set(n["fmf"]), exact, n)
                elif n["op"] == "fmul":
                    self.assertEqual(n["fmf"], [])  # the strict one next to it stays strict
                elif n["op"] == "ite" and n["w"] == 32:
                    self.assertEqual(set(n.get("fmf", ())), exact)

    def test_nothing_is_simplified(self):
        """x + 0, x - x, x * 0, x / x, x < x and constant sums are not what they are for integers."""
        text = TRIPLE + """define double @f(double %x) #0 {
  %a = fadd double %x, 0.0
  %b = fsub double %a, %a
  %c = fmul double %b, 0.0
  %d = fdiv double %c, %c
  %e = fcmp oeq double %d, %d
  %g = select i1 %e, double 1.5, double %d
  %h = fadd double 0.1, 0.2
  %i = fmul double %g, %h
  %j = fmul double %i, 1.0
  %k = fneg double %j
  %l = fneg double %k
  ret double %l
}
"""
        c, = NEW.load(opt("simplify", text + CPU, FLOAT=1)).contracts
        ops = [n["op"] for n in c["body"]["nodes"] if "fmf" in n]
        self.assertEqual(sorted(ops), sorted(["fadd", "fsub", "fmul", "fdiv", "fcmp", "fadd", "fmul", "fmul", "fneg", "fneg"]))
        self.assertFalse(operators(c) & {"add", "sub", "mul", "eq", "ult", "slt", "xor"})

    def test_other_rules_are_declined(self):
        """Another rounding mode, other subnormal numbers, other formats, and functions without an exact result."""
        body = "{\n  %r = fadd TYPE %x, %y\n  ret TYPE %r\n}\n"
        text = TRIPLE
        for i, (ty, attrs) in enumerate((("float", 'strictfp'), ("float", 'denormal_fpenv(preservesign)'), ("float", 'denormal_fpenv(float: positivezero)'),
                                         ("fp128", ""), ("x86_fp80", ""), ("bfloat", ""), ("<8 x bfloat>", ""))):
            text += f"define {ty} @no{i}({ty} %x, {ty} %y) {attrs} " + body.replace("TYPE", ty)
        for name in ("log", "exp", "sin", "pow.f64(double %x, double %x"):
            call = name if "(" in name else f"{name}.f64(double %x"
            text += f"define double @no_{name[:3]}(double %x) {{\n  %r = call double @llvm.{call})\n  ret double %r\n}}\ndeclare double @llvm.{call.replace(' %x', '')})\n"
        text += "define float @no_strict(float %x) strictfp {\n  %r = call float @llvm.experimental.constrained.fadd.f32(float %x, float %x, metadata !\"round.dynamic\", metadata !\"fpexcept.strict\") strictfp\n  ret float %r\n}\ndeclare float @llvm.experimental.constrained.fadd.f32(float, float, metadata, metadata)\n"
        text += "define float @yes(float %x, float %y) denormal_fpenv(preservesign, float: ieee) " + body.replace("TYPE", "float")
        got = {c["metadata"]["function"]: declined(c) for c in NEW.load(opt("other-rules", text, FLOAT=1)).contracts}
        self.assertEqual(got.pop("yes"), [])
        self.assertEqual({k: v for k, v in got.items() if not set(v) <= {"float_op", "vector_op"} or not v}, {})
        self.assertEqual(len(got), 12)

    def test_default_mode_declines(self):
        out = opt("no-floats", (self.out / "in.ll").read_text())
        for c in STOCK.load(out).contracts:
            self.assertIn(declined(c), (["float_op"], ["vector_op"], ["unsupported_call"]), c["metadata"]["function"])
            self.assertNotIn("has_float", c["metadata"])

    def test_rust_loops(self):
        """Whole functions with a loop: contract and compiled code agree to the last bit."""
        rng = random.Random(9)
        for level in "23":
            out = rust("float-loops", STD + FLOAT_RS, level, ["-Ctarget-cpu=x86-64-v3"], FLOAT=1)
            contracts, library = by_name(NEW.load(out).contracts), ct.CDLL(str(out / "lib.so"))
            plain = by_name(STOCK.load(rust("float-loops-off", STD + FLOAT_RS, level, ["-Ctarget-cpu=x86-64-v3"])).contracts)
            for m in re.finditer(r"fn (\w+)\((.*?)\) -> (\w+)", FLOAT_RS):
                name, sig, result = m[1], [x.split(": ")[1] for x in m[2].split(", ")], m[3]
                with self.subTest(function=name, level=level):
                    c = contracts[name]
                    self.assertTrue(c["contract_complete"] and c["function"]["complete"], (c["unaccounted"], c["function"].get("reason")))
                    self.assertTrue(c["metadata"]["has_float"])
                    self.assertIn("float_op", declined(plain[name]))
                    f = getattr(library, name)
                    f.restype = {"f32": ct.c_float, "f64": ct.c_double, "u64": ct.c_uint64}[result]
                    for _ in range(12):
                        n, args, real, mem = rng.choice((0, 1, 7, 8, 33)), [], [], {}
                        for s in sig:
                            w = 32 if "32" in s else 64
                            if s.startswith("&"):
                                data = b"".join(some_number(rng, w, True).to_bytes(w // 8, "little") if rng.random() < .3 else
                                                rounded(Fraction(rng.randrange(-2000, 2000), 64), w).to_bytes(w // 8, "little") for _ in range(n))
                                b = t.buffer(data)
                                mem.update({ct.addressof(b) + i: x for i, x in enumerate(data)})
                                args += [ct.addressof(b), n]
                                real += [b, ct.c_uint64(n)]
                            else:
                                x = rounded(Fraction(rng.randrange(-300, 300), 128), w)
                                args.append(x)
                                real.append({32: ct.c_float, 64: ct.c_double}[w].from_buffer_copy(x.to_bytes(w // 8, "little")))
                        value = f.restype(f(*real))
                        got, = Play(c, mem, args).call()
                        w = 8 * ct.sizeof(value)
                        self.assertTrue(same(bytes(value), got.to_bytes(w // 8, "little"), f"f{w}", "bits" if result == "u64" else "number"), (name, args, bytes(value).hex(), hex(got)))


# -- undefined values --------------------------------------------------------------------------

UNDEF_IR = TRIPLE + """
; What weezl::decode's advance does: on some paths a value is not there, and a flag says whether it is.
define i32 @flagged(ptr %p, i64 %n) #0 {
entry:
  %any = icmp ne i64 %n, 0
  br i1 %any, label %loop, label %none
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %latch ]
  %sum = phi i32 [ 0, %entry ], [ %sum2, %latch ]
  %q = getelementptr inbounds i8, ptr %p, i64 %i
  %b = load i8, ptr %q, align 1
  %has = icmp ugt i8 %b, 99
  br i1 %has, label %some, label %latch
some:
  %x = zext i8 %b to i32
  %y = mul i32 %x, 3
  br label %latch
latch:
  %v = phi i32 [ %y, %some ], [ undef, %loop ]
  %f = phi i1 [ true, %some ], [ false, %loop ]
  %w = select i1 %f, i32 %v, i32 7
  %sum2 = add i32 %sum, %w
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %done
done:
  ret i32 %sum2
none:
  ret i32 0
}
; Here the value goes into the sum on both paths. Nobody can say what comes out, only that it is some number.
define i32 @leaks(ptr %p, i64 %n) #0 {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %latch ]
  %sum = phi i32 [ 0, %entry ], [ %sum2, %latch ]
  %q = getelementptr inbounds i8, ptr %p, i64 %i
  %b = load i8, ptr %q, align 1
  %has = icmp ugt i8 %b, 99
  br i1 %has, label %some, label %latch
some:
  %x = zext i8 %b to i32
  br label %latch
latch:
  %v = phi i32 [ %x, %some ], [ undef, %loop ]
  %u = or i32 %v, 256
  %sum2 = add i32 %sum, %u
  store i32 %u, ptr %p, align 1
  %next = add nuw i64 %i, 4
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %done
done:
  ret i32 %sum2
}
; The value comes over an edge that is never taken.
define i32 @untaken(ptr %p, i64 %n) #0 {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %latch ]
  %sum = phi i32 [ 0, %entry ], [ %sum2, %latch ]
  %q = getelementptr inbounds i8, ptr %p, i64 %i
  %b = load i8, ptr %q, align 1
  %x = zext i8 %b to i32
  br i1 false, label %never, label %latch
never:
  br label %latch
latch:
  %v = phi i32 [ undef, %never ], [ %x, %loop ]
  %sum2 = add i32 %sum, %v
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %done
done:
  ret i32 %sum2
}
; Two mentions of undef are two values: their difference is not 0.
define i32 @two(i1 %c, i1 %d, i32 %x) #0 {
entry:
  br i1 %c, label %a, label %b
a:
  br label %b
b:
  %v = phi i32 [ undef, %entry ], [ %x, %a ]
  br i1 %d, label %e, label %f
e:
  br label %f
f:
  %w = phi i32 [ undef, %b ], [ %x, %e ]
  %r = sub i32 %v, %w
  %z = icmp eq i32 %r, 0
  %s = select i1 %z, i32 1, i32 %r
  ret i32 %s
}
; Whether the loop runs depends on a value that is only there if %c holds, and only then is it looked at. The loop has two ends.
define i64 @before_loop(ptr %p, i64 %n, i1 %c) #0 {
entry:
  br i1 %c, label %read, label %join
read:
  %v = load i64, ptr %p, align 1
  br label %join
join:
  %x = phi i64 [ %v, %read ], [ undef, %entry ]
  br i1 %c, label %test, label %none
test:
  %fz = freeze i64 %x
  %e = icmp ult i64 %fz, 1000
  br i1 %e, label %loop, label %none
loop:
  %i = phi i64 [ 0, %test ], [ %next, %latch ]
  %q = getelementptr inbounds i8, ptr %p, i64 %i
  %b = load i8, ptr %q, align 1
  %z = icmp eq i8 %b, 7
  br i1 %z, label %found, label %latch
latch:
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %none
found:
  ret i64 %i
none:
  ret i64 -1
}
; A state that starts undefined and is read in the second turn.
define i32 @start(ptr %p, i64 %n) #0 {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %s = phi i8 [ undef, %entry ], [ %b, %loop ]
  %a = phi i32 [ 0, %entry ], [ %a2, %loop ]
  %q = getelementptr inbounds i8, ptr %p, i64 %i
  %b = load i8, ptr %q, align 1
  %e = icmp eq i8 %b, %s
  %z = zext i1 %e to i32
  %a2 = add i32 %a, %z
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %done
done:
  ret i32 %a2
}
""" + CPU

UNDEF_RS = """
use std::mem::MaybeUninit;
// A window of values of which only the first `have` are there, as decoders keep one.
#[no_mangle] pub unsafe fn window(p: *const u8, n: usize) -> u32 {
    let mut last: Option<u32> = None;
    let mut sum = 0u32;
    for i in 0..n {
        let b = *p.add(i);
        if b & 1 == 1 { last = Some(b as u32 * 5) } else if b & 2 == 2 { last = None }
        sum = sum.wrapping_mul(3).wrapping_add(match last { Some(v) => v ^ 9, None => 1 });
    }
    sum
}
#[no_mangle] pub unsafe fn pending(p: *const u8, n: usize) -> u32 {
    let mut slot = MaybeUninit::<u32>::uninit();
    let mut full = false;
    let mut sum = 0u32;
    for i in 0..n {
        let b = *p.add(i) as u32;
        if full { sum = sum.wrapping_add(slot.assume_init() * b); full = false } else { slot = MaybeUninit::new(b); full = true }
    }
    if full { sum = sum.wrapping_add(slot.assume_init()) }
    sum
}
"""


class Undefined(unittest.TestCase):
    """PARE_CONTRACT_UNDEF=1: an undefined value is any value, never a chosen one."""

    @classmethod
    def setUpClass(cls):
        cls.out = opt("undef", UNDEF_IR, UNDEF=1)
        cls.new = by_name(NEW.load(cls.out).contracts)
        cls.old = by_name(STOCK.load(opt("undef-off", UNDEF_IR)).contracts)
        cls.library = machine(cls.out)

    def undefs(self, c):
        nodes = [n for n in c["body"]["nodes"] if n["op"] == "undef"]
        self.assertEqual(len({n["x"] for n in nodes}), len(nodes))  # no two are the same
        return nodes

    def outcomes(self, c, data, runs=12):
        got = set()
        for k in range(runs):
            mem = dict(enumerate(data, 1000))
            got.add(tuple(Play(c, mem, [1000, len(data)], rng=random.Random(k)).call()))
        return got

    def native(self, name, data):
        f = getattr(self.library, name)
        f.restype = ct.c_uint32
        b = t.buffer(data)
        return f(b, ct.c_uint64(len(data)))

    def test_not_read_is_not_there(self):
        """If the flag says that the value is absent, no reader sees it: the contract is complete, in both modes, and gives
        what the machine code gives whatever the value is."""
        rng = random.Random(1)
        for mode in (self.new, self.old):
            for name in ("flagged", "untaken"):
                c = mode[name]
                self.assertTrue(c["contract_complete"], (name, c["unaccounted"]))
                for _ in range(20):
                    data = rng.randbytes(rng.randrange(1, 40))
                    self.assertEqual(self.outcomes(c, data, 4), {(self.native(name, data),)})
        self.assertIs(self.new["untaken"]["metadata"]["has_undef"], False)

    def test_nested_loop_behind_a_flag(self):
        """What is known where the loop starts is known for each way it can end too. Both readers look at those."""
        for name, load, more in (("old", STOCK, {}), ("new", NEW, {"UNDEF": 1})):
            got = load.load(opt(f"undef-calls-{name}", UNDEF_IR, CALLS=1, ACYCLIC=400, **more)).contracts
            c, = [c for c in got if c["kind"] == "function" and c["metadata"]["function"] == "before_loop"]
            self.assertTrue(c["contract_complete"], c["unaccounted"])
            call, = [e for e in c["effects"] if e["kind"] == "loop_call"]
            self.assertEqual(len(call["exits"]), 2)
            nodes, unknown = c["body"]["nodes"], set()
            for i, n in enumerate(nodes):
                if n["op"] == "undef" or unknown.intersection(n.get("a", ())):
                    unknown.add(i)
            self.assertFalse(unknown.intersection([call["guard"], *call["exits"]]))

    def test_read_is_said(self):
        c = self.new["leaks"]
        self.assertTrue(c["contract_complete"], c["unaccounted"])
        self.assertTrue(c["metadata"]["has_undef"] and c["metadata"]["undef_decides"] and self.undefs(c))
        self.assertEqual(declined(self.old["leaks"]), ["undef_value"])  # not without the switch
        if not MERGED:
            self.assertRaises(STOCK.SchemaError, STOCK.validate, c)
        # a start value has always been allowed to be undefined: whoever reads `init` sees it
        for c in (self.new["start"], self.old["start"]):
            self.assertTrue(c["contract_complete"], c["unaccounted"])
            self.assertIn("undef", [c["body"]["nodes"][p["init"]]["op"] for p in c["body"]["phis"]])
        self.assertTrue(self.new["start"]["metadata"]["has_undef"])
        self.assertGreater(len(self.outcomes(self.new["start"], bytes(1), 60)), 1)

    def test_never_a_number(self):
        """Different choices give different results, so nothing was put in place of the value. And each turn has its own:
        the 4 values of 4 turns are not 4 times the same."""
        c = self.new["leaks"]
        data = bytes(16)
        self.assertGreater(len(self.outcomes(c, data)), 3)
        w = self.undefs(c)[0]["w"]
        self.assertEqual(w, 32)
        play = Play(c, dict(enumerate(data, 1000)), [1000, 16], rng=random.Random(4))
        play.call()
        self.assertEqual(play.seen, 4)
        # the bit that is set for certain is set
        for k in range(8):
            mem = dict(enumerate(data, 1000))
            Play(c, mem, [1000, 4], rng=random.Random(k)).call()
            self.assertTrue(mem[1001] & 1)
        # LLVM took one of the results the contract allows
        self.assertEqual(self.native("leaks", bytes([200] * 4)), self.outcomes(c, bytes([200] * 4)).pop()[0])

    def test_two_are_not_equal(self):
        c = self.new["two"]
        self.assertTrue(c["contract_complete"], c["unaccounted"])
        self.undefs(c)
        nodes, below = c["body"]["nodes"], set()
        work = [v for i in c["returns"] for v in c["exits"][i]["values"]]
        while work:
            i = work.pop()
            below.add(i)
            work += nodes[i].get("a", ())
        self.assertEqual(sum(nodes[i]["op"] == "undef" for i in below), 2)
        seen = {tuple(Play(c, {}, [0, 0, 5], rng=random.Random(k)).call()) for k in range(40)}
        self.assertGreater(len(seen), 5)
        self.assertEqual({tuple(Play(c, {}, [1, 1, 5], rng=random.Random(k)).call()) for k in range(9)}, {(1,)})

    def test_a_guess_is_refused(self):
        """The reader does not accept a contract that hides the value or uses one twice."""
        c = json.loads(json.dumps(self.new["leaks"]))
        c["metadata"]["has_undef"] = False
        self.assertRaises(NEW.SchemaError, NEW.validate, c)
        c = json.loads(json.dumps(self.new["leaks"]))
        c["metadata"]["undef_decides"] = False
        self.assertRaises(NEW.SchemaError, NEW.validate, c)
        c = json.loads(json.dumps(self.new["two"]))
        for n in c["body"]["nodes"]:
            if n["op"] == "undef":
                n["x"] = 0
        c["metadata"]["undef_decides"] = True
        self.assertRaises(NEW.SchemaError, NEW.validate, c)

    def test_rust(self):
        rng = random.Random(2)
        for level in "123s":
            out = rust("undef", STD + UNDEF_RS, level, UNDEF=1)
            contracts, library = by_name(NEW.load(out).contracts), ct.CDLL(str(out / "lib.so"))
            for name in ("window", "pending"):
                if name not in contracts:
                    self.assertEqual(level, "3")  # split into two loops there
                    continue
                c = contracts[name]
                self.assertTrue(c["contract_complete"], (level, name, c["unaccounted"]))
                f = getattr(library, name)
                f.restype = ct.c_uint32
                for _ in range(15):
                    data = rng.randbytes(rng.randrange(0, 40))
                    b = t.buffer(data)
                    self.assertEqual(self.outcomes(c, data, 4), {(f(b, ct.c_uint64(len(data))),)}, (level, name))


# -- the code between loops --------------------------------------------------------------------

BLOCKS_RS = """
#[no_mangle] pub unsafe fn around(p: *const u8, n: usize, q: *mut u32) -> u64 {
    let k = if n > 7 { (*p as u32).wrapping_mul(0x9E37_79B1).rotate_left(n as u32 & 15) } else { *q ^ 5 };
    *q.add(1) = k.wrapping_add(n as u32);
    let mut s = k as u64;
    let mut i = 0;
    while i < n { s = s.wrapping_mul(31).wrapping_add(*p.add(i) as u64); i += 1 }
    let m = if s & 1 == 1 { *q.add(1) = s as u32; s >> 3 } else { s ^ (*q.add(2) as u64) };
    let mut j = n;
    let mut x = m;
    while j > 1 { j /= 2; x ^= x << 13; x ^= x >> 7; }
    *q.add(3) = x as u32;
    x.wrapping_mul(m | 1).swap_bytes() ^ k as u64
}
#[no_mangle] pub unsafe fn nested(p: *const u8, n: usize, q: *mut u32) -> u64 {
    let mut total = 0u64;
    for r in 0..n {
        let seed = (*p.add(r) as u64).wrapping_mul(0x100_0193) ^ total.rotate_left(9);
        *q.add(r & 3) = seed as u32;
        let mut x = seed | 1;
        while x & 0x80 == 0 { x = x.wrapping_mul(5).wrapping_add(3); if x & 0xF0 == 0x30 { break } }
        total = total.wrapping_add(x ^ *q.add((r + 1) & 3) as u64);
        std::hint::black_box(());
    }
    total ^ 0x55
}
#[no_mangle] pub unsafe fn stack(p: *const u8, n: usize, _q: *mut u32) -> u64 {
    let mut a = [0u8; 40];
    let m = n.min(40);
    for i in 0..m { a[i] = (*p.add(i)).wrapping_add(i as u8) }
    let mid = (a[m / 2] as u64) << 8 | a[(m ^ 3) % 40] as u64;
    let mut s = mid;
    for i in 0..m { s = s.wrapping_mul(257) ^ a[39 - i] as u64 }
    s.wrapping_add(mid)
}
#[no_mangle] pub fn checked(a: &[u8], k: usize) -> u64 {
    let first = a[k] as u64 + a[k + 1] as u64 * 3 + a[k + 2] as u64 * 5;
    let mut s = first;
    for &b in a { s = s.rotate_left(5) ^ b as u64 }
    s + a[(s % 7) as usize] as u64
}
extern "C" { fn getpid() -> i32; }
#[no_mangle] pub unsafe fn stopped(p: *mut u32, n: usize) -> u64 {
    let a = (*p).wrapping_mul(77) ^ (*p.add(1)).rotate_left(3) ^ n as u32;
    *p.add(2) = a;
    *p.add(3) = a.wrapping_add(*p.add(1));
    let id = getpid() as u32;
    let b = (*p.add(3) ^ id).wrapping_mul(a | 1).swap_bytes();
    *p.add(1) = b >> 3;
    let mut s = b as u64;
    for i in 0..n { s = s.wrapping_add((i as u64).wrapping_mul(s | 3)) }
    s
}
"""


LOOK_IR = TRIPLE + """@table = private unnamed_addr constant [10 x i64] [i64 1, i64 8, i64 15, i64 22, i64 29, i64 36, i64 43, i64 50, i64 57, i64 64]
define i64 @look(ptr %p, i64 %n, i64 %i) {
entry:
  %ok = icmp ult i64 %i, 10
  br i1 %ok, label %head, label %out
head:
  %k = phi i64 [ 0, %entry ], [ %k1, %head ]
  %s = phi i64 [ 0, %entry ], [ %s1, %head ]
  %q = getelementptr inbounds i8, ptr %p, i64 %k
  %b = load i8, ptr %q
  %z = zext i8 %b to i64
  %s1 = add i64 %s, %z
  %k1 = add nuw i64 %k, 1
  %more = icmp ult i64 %k1, %n
  br i1 %more, label %head, label %after
after:
  %at = getelementptr inbounds i64, ptr @table, i64 %i
  %v = load i64, ptr %at, align 8
  %low = and i64 %s1, 7
  %at2 = getelementptr inbounds i64, ptr @table, i64 %low
  %v2 = load i64, ptr %at2, align 8
  %r = add i64 %v, %v2
  ret i64 %r
out:
  ret i64 0
}
"""


class Whole:
    """Runs a function from its parts alone: loops and segments, each by its own contract, connected by what the
    contracts say about where values are made and where control goes on."""

    def __init__(self, contracts, name):
        mine = [c for c in contracts if c["metadata"]["function"] == name]
        self.incomplete = [c["metadata"]["region_id"] for c in mine if not c["contract_complete"]]
        mine = [c for c in mine if c["contract_complete"]]
        self.loops = {c["metadata"]["header_block"]: c for c in mine if c["kind"] == "loop"}
        self.parts = {tuple(c["metadata"]["starts_at"]): c for c in mine if c["kind"] == "straight_block"}
        inner = {e["child"] for c in self.loops.values() for e in c["effects"] if e["kind"] == "loop_call"}
        self.loops = {k: c for k, c in self.loops.items() if c["metadata"]["region_id"] not in inner and not any(e["kind"] == "loop_call" for e in c["effects"])}
        self.used = set()

    def start(self, block):
        """The region that begins with this block: a loop, or a segment that starts behind the phis."""
        if block in self.loops:
            return self.loops[block]
        first = min((i for b, i in self.parts if b == block), default=None)
        return self.parts.get((block, first))

    def run(self, args, mem, seed=0, skip=False):
        """`skip`: calls and assembly without a contract do nothing. Else the run ends there."""
        env, rng, stack = {}, random.Random(seed), 1 << 44
        block, steps, places, c = 0, 0, {}, self.start(0)

        def value(v):
            nonlocal stack
            if "arg" in v:
                return args[v["arg"]] if not isinstance(args[v["arg"]], list) else args[v["arg"]][v.get("component", 0)]
            at = tuple(v["made_at"])
            if at not in env and v["kind"] == "alloca":
                env[at] = [stack]
                mem.update({stack + i: None for i in range(4096)})
                stack += 8192
            return env[at][v.get("component", 0)] if at in env else None  # it goes into a phi and nowhere else

        while True:
            steps += 1
            assert steps < 5000
            assert c is not None, f"nothing begins with block {block}"
            self.used.add(c["metadata"]["region_id"])
            for g in c["globals"]:
                if g["name"] not in places:
                    places[g["name"]] = 1 << 45 | len(places) << 24
                    mem.update({places[g["name"]] + i: x for i, x in enumerate(bytes.fromhex(g["bytes"] or ""))})
            if c["kind"] == "loop":
                live, seen = [], {}
                for v in c["live_ins"]:
                    key = str(v.get("made_at", v.get("arg")))
                    seen[key] = seen.get(key, -1) + 1
                    live.append(value({**v, "component": seen[key]}))
                play = Play(c, mem, live=live, places=places, rng=rng)
                # the first values of the phis were set on the way in
                counts = {}
                first = []
                for p in c["body"]["phis"]:
                    at = tuple(p["made_at"])
                    counts[at] = counts.get(at, -1) + 1
                    first.append(env[at][counts[at]])
                for p, v in zip(c["body"]["phis"], first):  # both contracts say the same about them
                    own = play.value(p["init"])
                    assert own is None or v is None or own == v or self.vague(c, p["init"]), (c["metadata"]["region_id"], own, v)
                x = c["exits"][play.run(first)]
                if x["target_kind"] == "noreturn_panic":
                    return None
                for at, nodes in zip(c["live_outs_made_at"], c["direct_live_outs"]):
                    env[tuple(at)] = [play.value(n) for n in nodes]
                block = x["to_block"]
                for i, nodes in enumerate(x["live_outs"]):
                    env[block, i] = [play.value(n) for n in nodes]
                c = self.start(block)
                continue
            play = Play(c, mem, [value(v) for v in c["args"]], places=places, rng=rng)
            x = c["exits"][play.run()]
            if x["target_kind"] == "noreturn_panic":
                return None
            got = [play.value(v) for v in x["values"]]
            way = c["continuations"][x["continuation"]]
            assert got[0] == x["continuation"]
            fresh_ = {}
            for i, o in enumerate(c["outputs"], 1):
                if i in x["absent"] or o["kind"] == "return":
                    continue
                if o["kind"] == "phi" and o["made_at"][0] != way.get("to_block"):
                    raise AssertionError("a phi of another block")
                fresh_.setdefault(tuple(o["made_at"]), []).append(got[i])
            env.update(fresh_)
            if way["kind"] == "return":
                return [v for o, v in zip(c["outputs"], got[1:]) if o["kind"] == "return"]
            if way["kind"] == "stop":
                if not skip:
                    return way
                c = self.parts[way["before"][0], way["before"][1] + 1]
                continue
            block = way["to_block"]
            c = self.start(block)

    def vague(self, c, n):
        """An undefined value goes into the term."""
        nodes, work = c["body"]["nodes"], [n]
        while work:
            x = nodes[work.pop()]
            if x["op"] in ("undef", "livein"):
                return True
            work += x.get("a", ())
        return False


def job_check(c):
    r = verify.check_self(c)
    return r.ok, r.problems


class Blocks(unittest.TestCase):
    """PARE_CONTRACT_BLOCKS=1: the code before, between and after loops."""

    @classmethod
    def setUpClass(cls):
        cls.built = {}
        with ThreadPoolExecutor(WORKERS) as pool:
            jobs = {level: pool.submit(rust, "blocks", STD + BLOCKS_RS, level, BLOCKS=1, BLOCKS_MIN=1, UNDEF=1) for level in t.LEVELS}
            cls.built = {k: (v.result(), NEW.load(v.result())) for k, v in jobs.items()}

    def test_functions_run_from_their_parts(self):
        """The strongest check there is: nothing but the contracts of the parts, and the result and memory of the whole."""
        rng, ran, parts = random.Random(6), 0, 0
        for level, (out, got) in self.built.items():
            library = ct.CDLL(str(out / "lib.so"))
            for name in ("around", "nested", "stack", "checked"):
                whole = Whole(got.contracts, name)
                with self.subTest(function=name, level=level):
                    self.assertEqual(whole.incomplete, [x for x in whole.incomplete if name == "nested" and "#L" in x])  # an outer loop may lack a child
                    f = getattr(library, name)
                    f.restype = ct.c_uint64
                    for _ in range(25):
                        n = rng.randrange(0, 30) + 8 * (name == "checked")
                        data, words = rng.randbytes(n + 4), rng.randbytes(16)
                        p, q = t.buffer(data), t.buffer(words)
                        mem = {ct.addressof(p) + i: x for i, x in enumerate(data)} | {ct.addressof(q) + i: x for i, x in enumerate(words)}
                        args = [ct.addressof(p), n, ct.addressof(q)]
                        if name == "checked":
                            args[2] = rng.randrange(n - 2)
                        result = whole.run(args, mem, skip=name == "nested")  # only an empty piece of assembly
                        self.assertEqual(result, [f(p, ct.c_uint64(n), q if name != "checked" else ct.c_uint64(args[2]))])
                        self.assertEqual([mem[ct.addressof(q) + i] for i in range(16)], list(q.raw))
                        ran += 1
                    parts += len([x for x in whole.used if "#S" in x])
        self.assertEqual(ran, 4 * 4 * 25)
        self.assertGreater(parts, 30)

    def test_panics_are_exits(self):
        for level, (_, got) in self.built.items():
            whole = Whole(got.contracts, "checked")
            mem = dict(enumerate(range(8), 1 << 20))
            self.assertIsNone(whole.run([1 << 20, 8, 6], mem), level)
            self.assertIsNotNone(whole.run([1 << 20, 8, 5], mem), level)

    def test_stops_before_a_call(self):
        """A call that cannot be described ends one segment, and the next one begins behind it."""
        for level, (_, got) in self.built.items():
            parts = [c for c in got.contracts if c["kind"] == "straight_block" and c["metadata"]["function"] == "stopped"]
            self.assertTrue(all(c["contract_complete"] for c in parts))
            ways = [w for c in parts for w in c["continuations"]]
            stop, = [w for w in ways if w["kind"] == "stop"]
            self.assertEqual(stop["opcode"], "call")
            behind, = [c for c in parts if c["metadata"]["starts_at"] == [stop["before"][0], stop["before"][1] + 1]]
            self.assertTrue(behind["metadata"]["leads_to_loop"])
            self.assertIn("call", [a["kind"] for a in behind["args"]])  # what it gave is an input
            result = Whole(got.contracts, "stopped").run([1 << 20, 3], dict(enumerate(bytes(range(16)), 1 << 20)))
            self.assertEqual(result, stop)

    def test_every_claim_is_proved(self):
        """verify.check_self proves the footprints of each segment and that exactly one way out is taken."""
        contracts = {json.dumps({k: v for k, v in c.items() if k != "metadata"}): c for _, got in self.built.values() for c in got.contracts if c["kind"] == "straight_block"}
        with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("fork")) as pool:
            for c, (ok, problems) in zip(contracts.values(), pool.map(job_check, contracts.values())):
                self.assertTrue(ok, (c["metadata"]["region_id"], problems))
        self.assertGreater(len(contracts), 20)

    def test_absent_values(self):
        """What does not exist on a way out is listed, undefined, and not counted as an undefined value of the source."""
        some = 0
        for _, got in self.built.values():
            for c in got.contracts:
                if c["kind"] != "straight_block" or not c["contract_complete"]:
                    continue
                nodes = c["body"]["nodes"]
                shapes = {tuple(nodes[v]["w"] for v in c["exits"][i]["values"]) for i in c["returns"]}
                self.assertEqual(shapes, {(32, *(o["w"] for o in c["outputs"]))})
                for i in c["returns"]:
                    for k in c["exits"][i]["absent"]:
                        self.assertEqual(nodes[c["exits"][i]["values"][k]]["op"], "undef")
                        some += 1
                self.assertFalse(c["metadata"]["undef_decides"])
                self.assertFalse(c["metadata"]["has_undef"])
        self.assertGreater(some, 0)

    def test_stack_slots_are_inputs(self):
        """What is written to the stack is read later, so no segment may treat it as its own."""
        for _, got in self.built.values():
            for c in got.contracts:
                if c["kind"] == "straight_block" and c["contract_complete"]:
                    self.assertNotIn("alloca", c["body"]["opaque"])
                    self.assertNotIn("alloca", [r[0] for r in c["accounting"]["roles"]])

    def test_table_index_checked_before(self):
        """The bound of a table index may be decided before the segment. Reading outside the table is undefined in the
        source, so the segment may assume the bound, and it says that it does. A bound of its own needs no such help."""
        c, = [c for c in NEW.load(opt("table", LOOK_IR, BLOCKS=1, BLOCKS_MIN=3)).contracts if c["kind"] == "straight_block" and c["effects"]]
        self.assertEqual([r["kind"] for r in c["footprint"]["ranges"]], ["lut", "lut"])
        (bound, guard), = c["body"]["assumes"]  # one of the two loads
        self.assertEqual(c["body"]["nodes"][guard], {"op": "const", "w": 1, "v": "1"})
        self.assertEqual(job_check(c), (True, []))
        bare = json.loads(json.dumps(c))
        bare["body"]["assumes"] = []
        self.assertFalse(job_check(bare)[0])
        base, table = 1 << 20, [7 * i + 1 for i in range(10)]
        mem = dict(enumerate(b"".join(x.to_bytes(8, "little") for x in table), base))
        index, = [k for k, a in enumerate(c["args"]) if a["kind"] == "argument"]
        for i, total in itertools.product(range(12), (0, 5, 255)):
            args = [total] * len(c["args"])
            args[index] = i
            play = Play(c, mem, args, places={g["name"]: base for g in c["globals"]})
            if i < 10:
                self.assertEqual(play.value(c["exits"][play.run()]["values"][1]), table[i] + table[total & 7])
            else:
                self.assertRaises((AssertionError, KeyError), play.run)

    def test_small_ones_are_left_out(self):
        out = rust("blocks-default", STD + BLOCKS_RS, "2", BLOCKS=1)
        got = NEW.load(out)
        parts = [c for c in got.contracts if c["kind"] == "straight_block"]
        self.assertTrue(parts and all(c["metadata"]["instructions"] >= 8 for c in parts))
        self.assertEqual(got.summaries[0]["straight_blocks"], len(parts))
        self.assertEqual(got.summaries[0]["straight_blocks_complete"], sum(c["contract_complete"] for c in parts))
        if not MERGED:
            self.assertRaises(STOCK.SchemaError, STOCK.validate, parts[0])

    def test_corpus(self):
        """The idioms of the other test file, with everything switched on, from their parts."""
        out = rust("blocks-corpus", t.corpus(), "2", BLOCKS=1, BLOCKS_MIN=1, UNDEF=1, FLOAT=1)
        contracts = NEW.load(out).contracts
        names = sorted({c["metadata"]["function"] for c in contracts})
        library, rng, ran = ct.CDLL(str(out / "lib.so")), random.Random(8), 0
        kinds = {name: sig for name, (_, sig, _) in t.GROUPS.items()}
        for name in names:
            if kinds.get(name.split("__")[0]) != t.CRC or not any(c["metadata"]["function"] == name and c["kind"] == "loop" for c in contracts):
                continue
            whole = Whole(contracts, name)
            with self.subTest(function=name):
                f = getattr(library, name)
                f.restype = ct.c_uint32
                for _ in range(6):
                    data = rng.randbytes(rng.randrange(0, 40))
                    b, crc = t.buffer(data), rng.getrandbits(32)
                    mem = {ct.addressof(b) + i: x for i, x in enumerate(data)}
                    self.assertEqual(whole.run([crc, ct.addressof(b), len(data)], mem), [f(ct.c_uint32(crc), b, ct.c_uint64(len(data)))])
                ran += 1
        self.assertGreater(ran, 5)


# -- what must not change ----------------------------------------------------------------------

# -- the extensions and the rest of the system ---------------------------------------------------

SYSTEM_IR = TRIPLE + """
declare void @abort() noreturn cold
declare i1 @llvm.is.constant.i32(i32)
declare i1 @llvm.is.constant.i1(i1)
define i32 @difference() {
  %r = sub i32 undef, undef
  ret i32 %r
}
define i32 @same(i32 %x) {
  %r = sub i32 %x, %x
  ret i32 %r
}
define i32 @once(i1 %c, i32 %x) {
entry:
  br i1 %c, label %a, label %b
a:
  br label %b
b:
  %v = phi i32 [ undef, %entry ], [ %x, %a ]
  ret i32 %v
}
define i32 @each_turn(ptr %p, i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %latch ]
  %last = phi i32 [ 0, %entry ], [ %u, %latch ]
  %sum = phi i32 [ 0, %entry ], [ %sum2, %latch ]
  %q = getelementptr inbounds i8, ptr %p, i64 %i
  %b = load i8, ptr %q, align 1
  %has = icmp ugt i8 %b, 99
  br i1 %has, label %some, label %latch
some:
  %x = zext i8 %b to i32
  br label %latch
latch:
  %u = phi i32 [ %x, %some ], [ undef, %loop ]
  %d = sub i32 %u, %last
  %sum2 = add i32 %sum, %d
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %done
done:
  ret i32 %sum2
}
define i32 @number(i32 %x) {
  %c = call i1 @llvm.is.constant.i32(i32 7)
  %r = select i1 %c, i32 3, i32 %x
  ret i32 %r
}
define i32 @argument(i32 %x) {
  %c = call i1 @llvm.is.constant.i32(i32 %x)
  %r = select i1 %c, i32 3, i32 4
  ret i32 %r
}
define i32 @twice(i32 %x) {
  %a = call i1 @llvm.is.constant.i32(i32 %x)
  %c = call i1 @llvm.is.constant.i1(i1 %a)
  %r = select i1 %c, i32 3, i32 4
  ret i32 %r
}
define i32 @loaded(ptr %p) {
  %b = load i8, ptr %p, align 1, !range !0, !noundef !1
  CHECK
}
define i32 @loaded_poison(ptr %p) {
  %b = load i8, ptr %p, align 1, !range !0
  CHECK
}
define i32 @passed(i8 noundef range(i8 0, 2) %b) {
  CHECK
}
define i32 @passed_any(i8 noundef %b) {
  CHECK
}
define i32 @wrapped(ptr %p) {
  %x = load i8, ptr %p, align 1, !range !2, !noundef !1
  %b = add i8 %x, 3
  CHECK6
}
define float @rounding(float %x, float %y, i32 %k) {
  %s = fadd float %x, %y
  %d = fsub float %s, %x
  %low = and i32 %k, 7
  %never = icmp ugt i32 %low, 7
  br i1 %never, label %bad, label %good
good:
  ret float %d
bad:
  call void @abort()
  unreachable
}
!0 = !{i8 0, i8 2}
!1 = !{}
!2 = !{i8 -3, i8 3}
"""
for _name, _most in (("CHECK6", 5), ("CHECK", 1)):
    SYSTEM_IR = SYSTEM_IR.replace(f"  {_name}\n", f"""  %high = icmp ugt i8 %b, {_most}
  br i1 %high, label %bad, label %good
good:
  %z = zext i8 %b to i32
  ret i32 %z
bad:
  call void @abort()
  unreachable
""")

DROPS_RS = """
pub struct Block { first: u64, size: u32, channels: u32, buffer: Vec<i32> }
#[no_mangle] pub fn block_new(t: u64, n: u32, b: Vec<i32>) -> Block { Block { first: t, size: n, channels: b.len() as u32 / n, buffer: b } }
#[no_mangle] pub fn take(p: Vec<u8>, n: usize) -> u8 { let x = p[n]; std::mem::forget(p); x }
"""


def gate(c, *claims):
    return [(ok, why) for ok, why, _ in t.apart(t.job_gate, c, list(claims))[0]]


def dead(c):
    """The exits that DeadGuardElim shows are never taken, as (kind of exit, what the proof says)."""
    return [c["exits"][claim.index]["target_kind"] for by, _, _, claim, _ in t.apart(t.job_discover, c)[0] if by == "dead_guard" and claim.what == "exit"]


def job_undefined_everywhere(c):
    """In one builder: is the result equal to 0, and do the undefined values of two turns, or of two regions, agree?"""
    b = verify.Builder()
    r, s = verify.Region(c, b), verify.Region(c, b, "other")
    mem = verify.Memory(b, "M")
    here = [i for i, n in enumerate(c["body"]["nodes"]) if n["op"] == "undef"]
    if c["kind"] != "loop":
        x, y = (a.step([], None, mem) for a in (r, s))
        value = c["exits"][0]["values"][0]
        return [verify.prove(b, [], b.eq(r.value(value, x.memo, r.frame), z), verify.Stats()) for z in (b.const(32, 0), s.value(value, y.memo, s.frame))]
    phis = [b.sym(f"p{i}", c["body"]["nodes"][p["node"]]["w"]) for i, p in enumerate(c["body"]["phis"])]
    k = b.sym("k", 64)
    turns = [r.step(phis, j, mem).memo for j in (k, b.add(k, b.const(64, 1)))]
    return [verify.prove(b, [], b.eq(turns[0][i], turns[1][i]), verify.Stats()) for i in here]


class System(unittest.TestCase):
    """What the extractor writes in the new modes, in the hands of the checker, the plug-ins and the reader."""

    @classmethod
    def setUpClass(cls):
        with ThreadPoolExecutor(WORKERS) as pool:
            new, old = pool.submit(opt, "system", SYSTEM_IR, **ALL), pool.submit(opt, "system-off", SYSTEM_IR)
            cls.new, cls.old = (by_name(NEW.load(x.result()).contracts) for x in (new, old))
        cls.library = machine(WORK / "system")
        t.Shared.pool = t.new_pool()

    @classmethod
    def tearDownClass(cls):
        t.Shared.pool.shutdown()

    def constant(self, c, value):
        """The contract that returns this number and does nothing else."""
        c = json.loads(json.dumps(c))
        c["body"]["nodes"] = [n if n["op"] != "undef" else {"op": "const", "w": n["w"], "v": str(value)} for n in c["body"]["nodes"]]
        c["body"]["nodes"].append({"op": "const", "w": 32, "v": str(value)})
        c["exits"][0]["values"] = [len(c["body"]["nodes"]) - 1]
        return c

    def test_undef_minus_undef_is_not_zero(self):
        """Every undefined value is a symbol of its own. If two of them shared one, the difference would be proved to be 0,
        and code that relies on it would be accepted."""
        for mode in (self.new, self.old):
            c = mode["difference"]
            self.assertTrue(c["contract_complete"], c["unaccounted"])
            numbers = [n["x"] for n in c["body"]["nodes"] if n["op"] == "undef"]
            self.assertEqual(sorted(set(numbers)), sorted(numbers))
            self.assertEqual([c["body"]["nodes"][i]["op"] for i in c["body"]["nodes"][c["exits"][0]["values"][0]]["a"]], ["undef"] * 2)
            self.assertEqual(t.apart(job_undefined_everywhere, c), [False, False])
        c = self.new["difference"]
        self.assertEqual(t.apart(job_undefined_everywhere, self.new["same"]), [True, True])  # x - x of a value that is there
        law = hacks.laws.DeadGuard("node", c["exits"][0]["values"][0], 0)
        self.assertFalse(gate(c, law)[0][0])
        # A reader that is told that both are the same value does not take the contract, whatever mode it comes from.
        for damage in ("same number", "no number"):
            bad = json.loads(json.dumps(c))
            for n in bad["body"]["nodes"]:
                if n["op"] == "undef":
                    n.pop("x")
                    n.update({"x": 0} if damage == "same number" else {})
            self.assertRaises(schema.SchemaError, schema.validate, bad)

    def test_who_replaces_code_may_choose_once(self):
        """`once` returns x or an undefined value. x is one of the values it can be, so is 5 if c does not hold."""
        c = self.new["once"]
        nodes = c["body"]["nodes"]
        x = next(i for i, n in enumerate(nodes) if n["op"] == "arg" and n["w"] == 32)
        always = json.loads(json.dumps(c))
        always["exits"][0]["values"] = [x]
        self.assertFalse(gate(c, hacks.SameAs(always))[0][0])  # it still has the undefined node in it
        always["body"]["nodes"] = [n if n["op"] != "undef" else {"op": "const", "w": n["w"], "v": "5"} for n in always["body"]["nodes"]]
        five = json.loads(json.dumps(always))
        five["exits"][0]["values"] = c["exits"][0]["values"]
        nine = json.loads(json.dumps(always))
        nine["body"]["nodes"].append({"op": "const", "w": 32, "v": "9"})
        nine["exits"][0]["values"] = [len(nine["body"]["nodes"]) - 1]
        self.assertEqual([ok for ok, _ in gate(c, *map(hacks.SameAs, (always, five, nine)))], [True, True, False])

    def test_undef_is_new_in_every_turn(self):
        c = self.new["each_turn"]
        self.assertTrue(c["contract_complete"], c["unaccounted"])
        got = t.apart(job_undefined_everywhere, c)
        self.assertGreater(len(got), 0)
        self.assertFalse(any(got))

    def test_is_constant_is_not_guessed(self):
        """Whether LLVM will know a value is not known yet when the contract is taken. `twice` is 3 in the machine code, though
        its argument is not constant: the inner question is answered first, and its answer is a constant."""
        native = {}
        for name in ("number", "argument", "twice"):
            f = getattr(self.library, name)
            f.restype = ct.c_uint32
            native[name] = f(12)
        self.assertEqual(native, {"number": 3, "argument": 4, "twice": 3})
        for mode in (self.new, self.old):
            self.assertTrue(mode["number"]["contract_complete"])
            self.assertEqual(verify.run_concrete(mode["number"], [12], {}), [3])
        for name in ("argument", "twice"):
            self.assertEqual(declined(self.old[name]), ["unsupported_call"])
            c = self.new[name]
            self.assertTrue(c["contract_complete"], c["unaccounted"])
            self.assertEqual({Play(c, {}, [12], rng=random.Random(k)).call()[0] for k in range(30)}, {3, 4})
            # neither answer may be put in its place
            self.assertEqual([ok for ok, _ in gate(c, *(hacks.SameAs(self.constant(c, v)) for v in (3, 4)))], [False, False])

    def test_ranges_are_promises(self):
        """A bool that is loaded or passed is 0 or 1. LLVM says so where the value is made, and undefined behaviour backs it
        up only together with `noundef`."""
        for mode in (self.new, self.old):
            for name, promised in (("loaded", True), ("passed", True), ("wrapped", True), ("loaded_poison", False), ("passed_any", False)):
                with self.subTest(function=name):
                    c = mode[name]
                    self.assertTrue(c["contract_complete"], c["unaccounted"])
                    self.assertEqual(bool(c["body"]["assumes"]) or any("range" in a for a in c["args"]), promised)
                    self.assertEqual(dead(c), ["noreturn_panic"] * promised)
        # the promise is what does it
        for name in ("loaded", "passed", "wrapped"):
            c = json.loads(json.dumps(self.new[name]))
            c["body"]["assumes"] = []
            for a in c["args"]:
                a.pop("range", None)
            self.assertEqual(dead(c), [])

    def test_roles_name_terms_that_exist(self):
        """The function around a region is described on trial, and taken back if that fails. The region keeps its own terms."""
        for more in ({}, ALL):
            out = rust("drops", STD + DROPS_RS, "3", flags=("-Cpanic=unwind",), CALLS=1, ACYCLIC=400, **more)
            seen = 0
            for line in "".join(f.read_text() for f in out.glob("*.jsonl")).splitlines():
                c = json.loads(line)
                if c.get("schema") == schema.REGION and c["contract_complete"]:
                    schema.validate(c)
                    self.assertLess(max((n for r in c["accounting"]["roles"] for n in r[2:]), default=0), len(c["body"]["nodes"]))
                    seen += c["metadata"]["function"] in ("block_new", "take")
            self.assertEqual(seen, 2)

    def test_only_float_laws_explain_floats(self):
        """The general checker takes a rounded number for any value. So a claim of the other kinds about the whole region is refused, even
        a true one, and a claim about its integers is not. Laws over floating point have a checker of their own."""
        c = self.new["rounding"]
        self.assertTrue(c["contract_complete"] and schema.has_float(c))
        self.assertEqual(declined(self.old["rounding"]), ["float_op"])
        self.assertEqual(dead(c), ["noreturn_panic"])
        ok, why = gate(c, hacks.SameAs(c))[0]
        self.assertFalse(ok)
        self.assertIn("floating point", why)
        found = {(by, kind) for by, kind, *_ in t.apart(t.job_discover, c)[0]}
        self.assertIn(("float_laws", "FloatLaw"), found)
        self.assertEqual({(by, kind) for by, kind in found if by != "float_laws"} - {("dead_guard", "DeadGuard"), ("isa_cover", "Cover")}, set())

    def test_pieces_between_loops_go_through_the_gate(self):
        """A straight_block is code without loops to every plug-in. A shorter version may take its place, a wrong one may not."""
        contracts = [c for c in NEW.load(rust("system-blocks", STD + BLOCKS_RS, "2", BLOCKS=1, BLOCKS_MIN=1, UNDEF=1)).contracts
                     if c["kind"] == "straight_block" and c["contract_complete"] and "undef" not in operators(c)]
        self.assertGreater(len(contracts), 3)
        tried = 0
        for c in contracts:
            self.assertTrue(gate(c, hacks.SameAs(c))[0][0], c["metadata"]["region_id"])
            t.apart(t.job_discover, c)
            for i in c["returns"]:
                for k, v in enumerate(c["exits"][i]["values"][1:], 1):
                    bad = json.loads(json.dumps(c))
                    n = c["body"]["nodes"][v]
                    bad["body"]["nodes"] += [{"op": "const", "w": n["w"], "v": "1"}, {"op": "xor", "w": n["w"], "a": [v, len(c["body"]["nodes"])]}]
                    bad["exits"][i]["values"][k] = len(bad["body"]["nodes"]) - 1
                    self.assertFalse(gate(c, hacks.SameAs(bad))[0][0])
                    tried += 1
        self.assertGreater(tried, 3)


class Unchanged(unittest.TestCase):
    """Without the switches everything is as before, and the plugin never touches the code."""

    def test_object_code(self):
        """The same bytes without the plugin, with an idle one, with the default mode, and with everything switched on."""
        out = fresh("objects")
        (out / "in.rs").write_text(re.sub(r"#!\[no_std\]|#\[panic_handler\].*|#\[no_mangle\] extern .C. fn rust_eh.*", "", t.corpus()) + t.RED_RS + t.STRAIGHT_RS + t.BEYOND_RS + t.CALLS_RS +
                                   FLOAT_RS + UNDEF_RS + BLOCKS_RS + SIMD_RS)
        modes = {"native": None, "idle": None, "default": {"FUNCTION": 1}, "all": {**ALL, "FUNCTION": 1, "LOCS": 1}, "all-calls": {**ALL, "CALLS": 1, "ACYCLIC": 400, "BLOCKS_MIN": 1}}

        def build(job):
            level, mode = job
            path = out / f"{level}-{mode}.o"
            env = environment(out / mode, modes[mode]) if modes[mode] else {}
            t.run(t.RUST + [f"-Copt-level={level}", "-Ctarget-cpu=x86-64-v3", "--emit=obj", *([] if mode == "native" else [f"-Zllvm-plugins={t.plugin()}"]), out / "in.rs", "-o", path], env)
            return path.read_bytes()
        for m in modes:
            (out / m).mkdir()
        jobs = [(o, m) for o in t.LEVELS for m in modes]
        with ThreadPoolExecutor(WORKERS) as pool:
            code = dict(zip(jobs, pool.map(build, jobs)))
        for o in t.LEVELS:
            for m in modes:
                self.assertEqual(code[o, "native"], code[o, m], (o, m))
        self.assertGreater(len(STOCK.load(out / "default").contracts), 100)
        got = NEW.load(out / "all-calls").contracts
        self.assertTrue({"straight_block", "loop", "function", "acyclic_function"} <= {c["kind"] for c in got})

    def test_default_output_is_plain(self):
        """No operator, kind or field of the new modes appears unless it was asked for."""
        source = STD + FLOAT_RS + UNDEF_RS + BLOCKS_RS + SIMD_RS
        out = rust("plain", source, "3", ["-Ctarget-cpu=x86-64-v3", "-Ctarget-feature=+pclmulqdq"], CALLS=1, ACYCLIC=400)
        got = STOCK.load(out)
        self.assertLessEqual({c["kind"] for c in got.contracts}, {"loop", "function", "acyclic_function"})
        text = "".join(p.read_text() for p in out.glob("*.jsonl"))
        for word in ('"fmf"', '"pred"', "has_float", "has_undef", "undef_decides", "straight_block", "made_at", '"continuations"'):
            self.assertNotIn(word, text)
        for c in got.contracts:
            if c["contract_complete"]:
                self.assertFalse(operators(c) & set(NEW.IEEE))

    def test_one_switch_does_not_turn_on_another(self):
        source = STD + FLOAT_RS + UNDEF_RS + BLOCKS_RS
        marks = {"FLOAT": '"fmf"', "UNDEF": "undef_decides", "BLOCKS": "straight_block"}
        for on in marks:
            text = "".join(p.read_text() for p in rust(f"only-{on}", source, "2", **{on: 1}).glob("*.jsonl"))
            self.assertEqual({k for k, m in marks.items() if m in text}, {on})

    def test_same_output_twice(self):
        def lines(k):
            out = rust(f"twice-{k}", STD + FLOAT_RS + UNDEF_RS + BLOCKS_RS, "3", **ALL, CALLS=1)
            return [x.replace(f"twice-{k}", "") for p in out.glob("*.jsonl") for x in p.read_text().splitlines()]
        self.assertEqual(lines(1), lines(2))

    def test_the_other_suite_still_passes(self):
        r = subprocess.run([sys.executable, "-B", "-c", CAPPED, ROOT / "tools/test_pare_contract.py", "Plugin", "Schema"], capture_output=True, text=True, timeout=900)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])

    def test_forbidden_changes(self):
        """The change to the reader refuses what it should."""
        c = by_name(NEW.load(opt("mutate", TRIPLE + "define float @f(float %x, float %y) {\n  %r = fadd float %x, %y\n  ret float %r\n}\n", FLOAT=1)).contracts)["f"]
        i, = [i for i, n in enumerate(c["body"]["nodes"]) if n["op"] == "fadd"]

        def broken(**change):
            d = json.loads(json.dumps(c))
            d["body"]["nodes"][i].update(change)
            return d
        NEW.validate(broken())
        for change in ({"fmf": None}, {"fmf": ["quick"]}, {"fmf": ["nnan", "nnan"]}, {"op": "fcmp"}, {"pred": "olt"}, {"op": "fpext"}, {"op": "fneg"}, {"op": "fma"}, {"w": 64}):
            self.assertRaises(NEW.SchemaError, NEW.validate, broken(**change))
        self.assertRaises(NEW.SchemaError, NEW.validate, broken(op="add"))  # floating point posing as integers
        self.assertFalse(set(NEW.IEEE) & set(NEW.OPS))  # formulas are made of OPS
        d = broken()
        d["metadata"]["has_float"] = False
        self.assertRaises(NEW.SchemaError, NEW.validate, d)
        if not MERGED:
            self.assertRaises(STOCK.SchemaError, STOCK.validate, c)


# -- real crates -------------------------------------------------------------------------------

@unittest.skipUnless(census.checkout("matrixmultiply"), "the Train checkouts are not on this machine")
class RealCrates(unittest.TestCase):
    """What the modes are for."""

    NAMES = ("matrixmultiply", "image-gif", "crc32fast", "BLAKE3", "image-png")

    @classmethod
    def setUpClass(cls):
        cls.before = {n: census.dirty(census.checkout(n)) for n in cls.NAMES}
        census.plugin = t.plugin

        def build(job):
            name, mode = job
            out = fresh(f"cargo/{name}-{mode}")
            src = census.export(name, out / "src")
            r, *_ = census.cargo(src, out / "target", "extract", out / "contracts", jobs=1, options={"CALLS": 1, "ACYCLIC": 400, **(ALL if mode == "all" else {})})
            if r.returncode:
                raise RuntimeError(r.stderr[-2000:])
            return (STOCK if mode == "plain" else NEW).load(out / "contracts").contracts
        jobs = [(n, m) for n in cls.NAMES for m in ("plain", "all")]
        with ThreadPoolExecutor(WORKERS) as pool:
            cls.built = dict(zip(jobs, pool.map(build, jobs)))

    def complete(self, crate, mode, module=None):
        return {c["metadata"]["region_id"] for c in self.built[crate, mode] if c["kind"] == "loop" and NEW.full(c) and (module or crate) in c["metadata"]["module"]}

    def test_checkouts_stay_clean(self):
        for name, before in self.before.items():
            self.assertEqual((before, census.dirty(census.checkout(name))), ("", ""))

    def test_lzw_decoder(self):
        """The loop of weezl::decode that takes most of the time of image-gif: declined for undefined values before."""
        def loops(mode):
            return {c["metadata"]["region_id"]: c for c in self.built["image-gif", mode] if c["kind"] == "loop" and "advance" in c["metadata"]["demangled"] and "weezl" in c["metadata"]["demangled"]}
        old, new = loops("plain"), loops("all")
        was = [k for k, c in old.items() if declined(c) == ["undef_value"]]
        self.assertGreaterEqual(len(was), 4)
        for k in was:
            self.assertTrue(new[k]["contract_complete"], new[k]["unaccounted"])
        self.assertFalse([k for k, c in new.items() if "undef_value" in declined(c)])

    def test_nothing_is_lost(self):
        for crate in self.NAMES:
            strip = functools.partial(re.sub, r"\.llvm\.\d+", "")  # LLVM's own suffix depends on the path of the build
            with self.subTest(crate=crate):
                self.assertLessEqual(set(map(strip, self.complete(crate, "plain", ""))), set(map(strip, self.complete(crate, "all", ""))))

    def test_float_and_vector_kernels(self):
        self.assertGreaterEqual(len(self.complete("crc32fast", "plain")), 17)  # 9 before the vector operations
        self.assertGreaterEqual(len(self.complete("matrixmultiply", "all")), len(self.complete("matrixmultiply", "plain")) + 15)
        fma = [c for c in self.built["matrixmultiply", "all"] if NEW.full(c) and "fma" in operators(c)]
        self.assertTrue(fma)
        for c in fma:
            self.assertTrue(c["metadata"]["has_float"])
        # BLAKE3's loops call hand-written assembly. That is no vector operation, and they stay as they are.
        left = [declined(c) for c in self.built["BLAKE3", "all"] if c["kind"] == "loop" and not c["contract_complete"] and "blake3" in c["metadata"]["module"]]
        self.assertFalse([x for x in left if "vector_op" in x or "float_op" in x])

    def test_segments(self):
        for crate in self.NAMES:
            parts = [c for c in self.built[crate, "all"] if c["kind"] == "straight_block"]
            self.assertGreater(len(parts), 3)
            self.assertGreater(sum(c["contract_complete"] for c in parts), .9 * len(parts))


def setUpModule():
    t.plugin()
    t.headers()
    (WORK).mkdir(parents=True, exist_ok=True)


if __name__ == "__main__" and sys.argv[1:] == ["--schema-diff"]:
    print(schema_diff(), end="")
elif __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("-")]
    if names:  # parts of the suite can run side by side, each in its own directory
        WORK = ROOT / "target/pare-contract-ext-parts" / "-".join("".join(ch if ch.isalnum() else "_" for ch in w) for w in names)
    argv = [sys.argv[0]] + [a for a in sys.argv[1:] if a.startswith("-")]
    for w in names:
        argv += ["-k", w]
    sys.setrecursionlimit(100000)
    unittest.main(argv=argv)
