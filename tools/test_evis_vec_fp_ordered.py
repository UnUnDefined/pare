#!/usr/bin/env python3
"""Tests of sums that keep the order of the loop: `fadd_ordered`, `fsub_ordered` and `fmul_ordered` of the walker in Engine A. What goes into the sum is calculated W turns at a time,
and then one number after the other goes into it, so that all bits are those of the loop.

    python3 tools/evis_slot.py --slots 2 -- python3 -B tools/test_evis_vec_fp_ordered.py [Class ...]

    Survey      what the plugin says about each loop, and what it refuses and why
    Proved      the real planner: which loops pay, every question answered by Bitwuzla and Z3 now, its plan, and the compiled loops
    Bits        each loop next to what LLVM makes of it and next to `meant`, which does the instructions of the source one by one: -0.0, denormal numbers, infinities, NaNs of all
                kinds, cancellation, for 0 to 100 turns, with a page behind each area that nobody may touch
    Mutants     blocks that are almost right: both solvers find numbers for which they are wrong
    Price       a bare sum and other cheap bodies do not pay
    Programs    Rust, C and C++ through `evis rustc`, `evis-cc` and `evis-c++`, with the arbiter
    Sanitized   the plugin with ASan and UBSan, and the loops with ASan
    Times       only with EVIS_TIMES=1: cycles for each turn, on one CPU after the other
"""
import collections
import contextlib
import ctypes
import functools
import json
import math
import mmap
import os
import random
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import iced_x86 as iced  # noqa: E402
import test_evis_vec_plugin as T  # noqa: E402  how `opt` runs, and entries of plans
import test_evis_vec_walker as W  # noqa: E402  surveys, plans, libraries, memory with a page behind it
from evis_cache import smt_cache  # noqa: E402
from evis_test_plugin import evis  # noqa: E402
from pare_contract import schema  # noqa: E402
from pare_opt_x86_ext import machine, planner, reduce_proofs, walker_planner, walker_proofs, walker_turn  # noqa: E402
from pare_x86_core import elf, solver  # noqa: E402

BASE = ROOT / "target/w2a-test"
W.WORK = WORK = BASE / f"work-{os.getpid()}"  # what the helpers of the walker's tests write goes there too
once = functools.lru_cache(None)
SAT, UNSAT = ("sat", "sat"), ("unsat", "unsat")
BARE = "a sum of floating-point numbers, whose order decides how it is rounded"


def setUpModule():
    T.setUpModule()


def tearDownModule():
    T.tearDownModule()
    shutil.rmtree(WORK, ignore_errors=True)


# -- loops ------------------------------------------------------------------------------------------------------------------------
# All of them are i64 name(ptr a, ptr b, ptr s, ptr out, ptr from, i64 n). They read a, b and s, begin their sums with the two numbers at `from`, and leave what they know at every way
# out in @seen. So no number goes through a register of the calling convention or a conversion of ctypes, which would change a signaling NaN.

REAL = {32: "float", 64: "double"}


def left(label, code, values):
    return f"{label}:\n" + "".join(f"  %{label}.{i} = getelementptr inbounds i8, ptr @seen, i64 {8 * i}\n  store {t} {v}, ptr %{label}.{i}, align 8\n" for i, (t, v) in enumerate(values)) + f"  ret i64 {code}\n"


def loop(name, w, body, sums, back="loop", stop=False, more=()):
    """`sums`: (name, "x0" or "y0", its next value). `more`: other phis, as (name, type, begin, next). `stop`: there is a block `bad` that leaves with what is known before the turn"""
    t = REAL[w]
    phis = [(p, t, f"%{b}", nxt) for p, b, nxt in sums] + list(more)
    lines = "".join(f"  %{p} = phi {k} [ {x}, %entry ], [ {y}, %{back} ]\n" for p, k, x, y in phis)
    out = left("bad", -1, [("i64", "%i"), *((k, f"%{p}") for p, k, *_ in phis)]) if stop else ""
    return f"""define i64 @{name}(ptr noalias noundef %a, ptr noalias noundef %b, ptr noalias noundef %s, ptr noalias noundef %out, ptr noalias noundef %from, i64 noundef %n) #0 {{
entry:
  %from1 = getelementptr inbounds {t}, ptr %from, i64 1
  %x0 = load {t}, ptr %from, align {w // 8}, !noundef !1
  %y0 = load {t}, ptr %from1, align {w // 8}, !noundef !1
  %some = icmp ne i64 %n, 0
  br i1 %some, label %loop, label %none
none:
  ret i64 0
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %{back} ]
{lines}{body}  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %end
{out}{left("end", 1, [("i64", "%i"), *((k, y) for _, k, _, y in phis)])}}}
"""


def get(w, *names):
    t = REAL[w]
    return "".join(f"  %p{x} = getelementptr inbounds {t}, ptr %{x}, i64 %i\n  %v{x} = load {t}, ptr %p{x}, align {w // 8}, !noundef !1\n" for x in names)


def ops(w, *lines):
    """`q = fdiv d vs` for `%q = fdiv double %d, %vs`"""
    out = ""
    for x in lines:
        to, _, op, *args = x.split()
        out += f"  %{to} = " + (f"call {REAL[w]} @llvm.sqrt.f{w}({REAL[w]} %{args[0]})" if op == "sqrt" else f"{op} {REAL[w]} " + ", ".join(f"%{a}" if re.match(r"[a-z]", a) else a for a in args)) + "\n"
    return out


def kept(w, body, after, name="x"):
    """A sum of some: `body` calculates %keep, and `after` ends with %x1"""
    return body + "  br i1 %keep, label %yes, label %back\nyes:\n" + after + f"  br label %back\nback:\n  %{name}n = phi {REAL[w]} [ %{name}, %loop ], [ %{name}1, %yes ]\n"


def paying():
    """Loops of which the planner has to think that a block pays"""
    apart = ("d = fsub va vb", "q = fdiv d vs")
    return {
        "mahalanobis64": loop("mahalanobis64", 64, get(64, "a", "b", "s") + ops(64, *apart, "e = fmul q q", "xn = fadd x e"), [("x", "x0", "%xn")]),
        "rooted64": loop("rooted64", 64, get(64, "a", "b") + ops(64, "c = fmul va va", "d = fmul vb vb", "e = fadd c d", "r = sqrt e", "xn = fadd x r"), [("x", "x0", "%xn")]),
        "less64": loop("less64", 64, get(64, "a", "b", "s") + ops(64, *apart, "r = fdiv q va", "xn = fsub x r"), [("x", "x0", "%xn")]),
        "product64": loop("product64", 64, get(64, "a", "b", "s") + ops(64, *apart, "r = fdiv va q", "e = fsub r q", "xn = fmul x e"), [("x", "x0", "%xn")]),
        "two_sums64": loop("two_sums64", 64, get(64, "a", "b", "s") + ops(64, *apart, "e = fmul q q", "xn = fadd x e", "yn = fadd y q"), [("x", "x0", "%xn"), ("y", "y0", "%yn")]),
        "stored64": loop("stored64", 64, get(64, "a", "b", "s") + ops(64, *apart, "e = fmul q q", "xn = fadd x e") + "  %pout = getelementptr inbounds double, ptr %out, i64 %i\n  store double %q, ptr %pout, align 8\n", [("x", "x0", "%xn")]),
        "mixed64": loop("mixed64", 64, get(64, "a", "b", "s") + ops(64, *apart, "xn = fadd x q") + "  %bits = bitcast double %va to i64\n  %hn = xor i64 %h, %bits\n", [("x", "x0", "%xn")], more=[("h", "i64", "7", "%hn")]),
        "guarded64": loop("guarded64", 64, get(64, "a", "b", "s") + "  %bits = bitcast double %va to i64\n  %is.bad = icmp eq i64 %bits, 4919131752989213764\n  br i1 %is.bad, label %bad, label %back\nback:\n" + ops(64, *apart, "e = fmul q q", "xn = fadd x e"), [("x", "x0", "%xn")], "back", True),
        "divisions32": loop("divisions32", 32, get(32, "a", "b", "s") + ops(32, *apart, "r = fdiv va vb", "e = fmul r q", "xn = fadd x e"), [("x", "x0", "%xn")]),
        "weighted32": loop("weighted32", 32, get(32, "a", "b", "s") + ops(32, "q = fdiv va vb", "r = fdiv q vs", "e = fmul r r", "xn = fadd x e"), [("x", "x0", "%xn")]),
        "masked64": loop("masked64", 64, get(64, "a", "b", "s") + kept(64, ops(64, *apart, "c = fmul q q", "r = sqrt c", "e = fdiv r va") + "  %keep = fcmp olt double %e, %vb\n", ops(64, "x1 = fadd x e")), [("x", "x0", "%xn")], "back"),
        "polynomial64": loop("polynomial64", 64, get(64, "a") + ops(64, "p0 = fmul va 0.125", *(x for k in range(1, 12) for x in (f"m{k} = fmul p{k - 1} va", f"p{k} = fadd m{k} {k}.5")), "xn = fadd x p11"), [("x", "x0", "%xn")]),
    }


def others():
    """Loops with a block that is right and does not pay, or not for certain"""
    apart = ("d = fsub va vb", "q = fdiv d vs")
    return {
        "squares64": loop("squares64", 64, get(64, "a") + ops(64, "e = fmul va va", "xn = fadd x e"), [("x", "x0", "%xn")]),
        "distance64": loop("distance64", 64, get(64, "a", "b") + ops(64, "d = fsub va vb", "e = fmul d d", "xn = fadd x e"), [("x", "x0", "%xn")]),
        "distance32": loop("distance32", 32, get(32, "a", "b") + ops(32, "d = fsub va vb", "e = fmul d d", "xn = fadd x e"), [("x", "x0", "%xn")]),
        "masked_product32": loop("masked_product32", 32, get(32, "a", "b", "s") + kept(32, "  %keep = fcmp ogt float %va, %vb\n", ops(32, *apart, "x1 = fmul x q")), [("x", "x0", "%xn")], "back"),
        "masked_less64": loop("masked_less64", 64, get(64, "a", "b", "s") + kept(64, "  %keep = fcmp ogt double %va, %vb\n", ops(64, *apart, "x1 = fsub x q")), [("x", "x0", "%xn")], "back"),
        "four_sums32": loop("four_sums32", 32, get(32, "a", "b", "s") + ops(32, *apart, "xn = fadd x q", "yn = fsub y d", "zn = fmul z q", "un = fadd u d"), [("x", "x0", "%xn"), ("y", "y0", "%yn"), ("z", "y0", "%zn"), ("u", "x0", "%un")]),
        "four_sums64": loop("four_sums64", 64, get(64, "a", "b", "s") + ops(64, *apart, "xn = fadd x q", "yn = fsub y d", "zn = fmul z q", "un = fadd u d"), [("x", "x0", "%xn"), ("y", "y0", "%yn"), ("z", "y0", "%zn"), ("u", "x0", "%un")]),
        # all of its work stands behind a jump, and data may never get there
        "behind_mask32": loop("behind_mask32", 32, get(32, "a", "b", "s") + kept(32, "  %keep = fcmp ogt float %va, %vb\n", ops(32, *apart, "r1 = fdiv q va", "r2 = fdiv r1 vb", "r3 = sqrt r2", "r4 = fdiv r3 d", "r5 = fdiv r4 q", "x1 = fadd x r5")), [("x", "x0", "%xn")], "back"),
        "masked_cheap64": loop("masked_cheap64", 64, get(64, "a", "b", "s") + kept(64, "  %keep = fcmp ogt double %va, %vb\n", ops(64, *apart, "x1 = fadd x q")), [("x", "x0", "%xn")], "back"),
        "product32": loop("product32", 32, get(32, "a", "b", "s") + ops(32, *apart, "r = fdiv q vb", "xn = fmul x r"), [("x", "x0", "%xn")]),
        "cheap_sums64": loop("cheap_sums64", 64, get(64, "a", "b") + ops(64, "d = fsub va vb", "e = fmul d d", "xn = fadd x d", "yn = fsub y d", "zn = fadd z e", "un = fsub u e"), [("x", "x0", "%xn"), ("y", "y0", "%yn"), ("z", "y0", "%zn"), ("u", "x0", "%un")]),
    }


def swapped():
    """Loops of which LLVM changes the places of two numbers in the block: the factors of a product that it loads just for that, and a sum and its lane where nine registers are in use"""
    return {
        "dot64": loop("dot64", 64, get(64, "a", "b") + ops(64, "e = fmul va vb", "xn = fadd x e"), [("x", "x0", "%xn")]),
        "crowded32": loop("crowded32", 32, get(32, "a", "b", "s") + ops(32, "d = fsub va vb", "q = fdiv d vs", "e = fmul q q", "xn = fadd x q", "yn = fsub y d", "zn = fadd z e", "un = fmul u q"), [("x", "x0", "%xn"), ("y", "y0", "%yn"), ("z", "y0", "%zn"), ("u", "x0", "%un")]),
    }


def bare():
    return {f"bare{w}": loop(f"bare{w}", w, get(w, "a") + ops(w, "xn = fadd x va"), [("x", "x0", "%xn")]) for w in (32, 64)}


def refusals():
    """Loops that nobody may do in lanes, or that the plugin does not know -> why"""
    moves, unknown = "a carried value that says where the loop writes or ends, and does not go up by the same step each time", "a carried value that is neither a counter nor a cursor nor a sum"
    q = get(64, "a", "b", "s") + ops(64, "d = fsub va vb", "q = fdiv d vs")
    one = [("x", "x0", "%xn")]
    store = "  %pout = getelementptr inbounds double, ptr %out, i64 %i\n  store double %xn, ptr %pout, align 8\n"
    return {
        "every_sum": (loop("every_sum", 64, q + ops(64, "xn = fadd x q") + store, one), "a turn that computes with how far it has come: a cursor or a sum"),  # each sum on the way is stored
        "until_sum": (loop("until_sum", 64, q + "  %is.bad = fcmp ogt double %x, 1.0e9\n  br i1 %is.bad, label %bad, label %back\nback:\n" + ops(64, "xn = fadd x q"), one, "back", True), moves),
        "by_sum": (loop("by_sum", 64, q + kept(64, "  %keep = fcmp olt double %x, 5.0\n", ops(64, "x1 = fadd x q")), one, "back"), moves),
        "sum_behind": (loop("sum_behind", 64, q + ops(64, "xn = fadd q x"), one), BARE),  # the NaN of the lane comes out, not that of the sum
        "turned": (loop("turned", 64, q + ops(64, "xn = fsub q x"), one), unknown),
        "divided": (loop("divided", 64, q + ops(64, "xn = fdiv x q"), one), unknown),
        "two_steps": (loop("two_steps", 64, q + ops(64, "xm = fadd x q", "xn = fadd xm d"), one), BARE),
        "scaled": (loop("scaled", 64, q + ops(64, "xm = fmul x 0.5", "xn = fadd xm q"), one), BARE),
        "fused": (loop("fused", 64, q + "  %xn = call double @llvm.fmuladd.f64(double %q, double %q, double %x)\n", one), unknown),
    }


TAIL = W.TAIL + """!1 = !{}
declare double @llvm.sqrt.f64(double)
declare float @llvm.sqrt.f32(float)
declare double @llvm.fmuladd.f64(double, double, double)
"""


def module(*functions):
    return W.dynout.HEAD + "\n".join(functions) + TAIL


# -- the real planner -----------------------------------------------------------------------------------------------------------------

PLANNER = """import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
contracts, survey, out = map(Path, sys.argv[2:5])
from evis_opt import _context
from pare_opt_x86_ext import kernels, machine, planner, walker_planner
machine.OUT = out / "kept"  # an empty folder, here and in each of the processes that prove: what this worktree has proved before is not looked at
stages, each = iter(("turn", "proofs")), planner.each


def one_stage(*all_):
    with _context.environment(EVIS_PROOF_CACHE=str(out / next(stages))):
        return each(*all_)


if __name__ == "__main__":
    planner.each = one_stage
    with _context.environment(EVIS_FRESH_PROOFS="1"):
        ctx = _context.load(contracts)
        candidates, evidence, rows = walker_planner.make(contracts, survey / "vec", force=json.loads(sys.argv[5]), summaries=ctx.summaries, blackboards=ctx.blackboards)
    walker_planner.write_plan(out / "plan.json", candidates, kernels.evis_digest())
    (out / "said.json").write_text(json.dumps([[{"function": c.function, "params": c.params, "cost": [c.cost.scalar, c.cost.kernel_uops_per_turn], "proof": evidence[c.proof_id]} for c in candidates], rows]))
"""


def planned(folder, contracts, survey, force=None):
    """({function: what the real planner says about it}, a row for each loop, {"turn", "proofs"}: [(what Bitwuzla said, what Z3 said)] for every question, its plan)"""
    d = W.fresh(folder)
    (d / "plan.py").write_text(PLANNER)
    T.run([sys.executable, "-B", d / "plan.py", TOOLS, contracts, survey, d, json.dumps(force)])
    candidates, rows = json.loads((d / "said.json").read_text())
    said = {}
    for stage in ("turn", "proofs"):
        said[stage] = []
        for file in (d / stage).rglob(smt_cache.FILE):
            with contextlib.closing(sqlite3.connect(file)) as db:
                said[stage] += db.execute("SELECT bz_res, z3_res FROM smt").fetchall()
    return {c["function"]: c for c in candidates}, rows, said, d / "plan.json"


# -- what the source says ---------------------------------------------------------------------------------------------------------------

class Numbers:
    """Numbers as bits, the way an x86-64 processor treats them: a NaN in an operand comes out as a quiet one, of two NaNs the first. Written from the manual, not from `machine.py`."""

    def __init__(self, w):
        self.w, self.sign, self.inf, self.quiet = w, 1 << w - 1, (0xFF << 23, 0x7FF << 52)[w == 64], 1 << (22, 51)[w == 64]
        self.none = self.sign | self.inf | self.quiet  # what comes out of 0 / 0

    def nan(self, x):
        return x & self.sign - 1 > self.inf

    def value(self, x):
        return struct.unpack("<d" if self.w == 64 else "<f", x.to_bytes(self.w // 8, "little"))[0]

    def bits(self, v):
        """Two roundings, to 53 bits and then to 24, are as good as one for these operations"""
        return self.none if v != v else int.from_bytes(bytes(ctypes.c_double(v) if self.w == 64 else ctypes.c_float(v)), "little")

    def two(self, op, x, y):
        for a in (x, y):
            if self.nan(a):
                return a | self.quiet
        p, q = self.value(x), self.value(y)
        if op == "fdiv" and q == 0:
            return self.none if p == 0 else (x ^ y) & self.sign | self.inf
        return self.bits(p + q if op == "fadd" else p - q if op == "fsub" else p * q if op == "fmul" else p / q)

    def sqrt(self, x):
        return x | self.quiet if self.nan(x) else x if not x & self.sign - 1 else self.none if x & self.sign else self.bits(math.sqrt(self.value(x)))


LINES = [(kind, re.compile(r)) for kind, r in (
    ("phi", r"(%\S+) = phi \S+ (.*)"), ("at", r"(%\S+) = getelementptr inbounds (\S+), ptr (\S+), i64 (\S+)"), ("load", r"(%\S+) = load \S+, ptr (%\S+?),"), ("store", r"store \S+ (\S+), ptr (%\S+?),"),
    ("two", r"(%\S+) = (fadd|fsub|fmul|fdiv) \S+ (\S+), (\S+)$"), ("sqrt", r"(%\S+) = call \S+ @llvm\.sqrt\.f\d+\(\S+ (\S+)\)$"), ("less", r"(%\S+) = fcmp olt \S+ (\S+), (\S+)$"), ("more", r"(%\S+) = fcmp ogt \S+ (\S+), (\S+)$"),
    ("same", r"(%\S+) = bitcast \S+ (\S+) to \S+$"), ("whole", r"(%\S+) = (icmp ne|icmp eq|icmp ult|add nuw|xor) i64 (\S+), (\S+)$"), ("if", r"br i1 (%\S+), label %(\S+), label %(\S+)$"), ("go", r"br label %(\S+)$"), ("ret", r"ret i64 (\S+)$"))]


@once
def read(text):
    out = {}
    for name, lines in W.Code(text).blocks.items():
        out[name] = [next((kind, m.groups()) for kind, r in LINES if (m := r.match(x))) for x in lines]
        out[name] = [(k, (a[0], dict((b, v) for v, b in re.findall(r"\[ (\S+), %(\S+) \]", a[1]))) if k == "phi" else a) for k, a in out[name]]
    return out


def meant(text, w, areas, n):
    """(what the function returns, @seen, `out`) if the instructions of the source are done one after the other, each as the processor does it"""
    P, code, env, seen, areas, block, came = Numbers(w), read(text), {"%n": n}, [0] * 16, {k: list(v) for k, v in areas.items()}, "entry", None
    get = lambda x: env[x] if x[0] == "%" else P.bits(float(x)) if "." in x else int(x) & (1 << 64) - 1  # noqa: E731
    while True:
        env.update([(a[0], get(a[1][came])) for k, a in code[block] if k == "phi"])
        for kind, a in code[block]:
            if kind == "at":
                env[a[0]] = (a[2], get(a[3]) // 8 if a[2] == "@seen" else get(a[3]))
            elif kind == "load":
                area, i = env[a[1]] if isinstance(env.get(a[1]), tuple) else (a[1], 0)
                env[a[0]] = areas[area[1:]][i]
            elif kind == "store":
                area, i = env[a[1]]
                (seen if area == "@seen" else areas[area[1:]])[i] = get(a[0])
            elif kind == "two":
                env[a[0]] = P.two(a[1], get(a[2]), get(a[3]))
            elif kind == "sqrt":
                env[a[0]] = P.sqrt(get(a[1]))
            elif kind in ("less", "more"):
                x, y = (P.value(get(x)) for x in a[1:])
                env[a[0]] = int(x < y if kind == "less" else x > y)
            elif kind == "same":
                env[a[0]] = get(a[1])
            elif kind == "whole":
                x, y = get(a[2]), get(a[3])
                env[a[0]] = {"icmp ne": x != y, "icmp eq": x == y, "icmp ult": x < y, "add nuw": x + y, "xor": x ^ y}[a[1]] + 0
            elif kind == "if":
                block, came = a[1] if env[a[0]] else a[2], block
            elif kind == "go":
                block, came = a[0], block
            elif kind == "ret":
                return ctypes.c_int64(get(a[0])).value, tuple(seen), areas["out"]


# -- numbers that are hard to add up -------------------------------------------------------------------------------------------------------

def special(w):
    P, small = Numbers(w), [0, 1, 2, (1 << (23, 52)[w == 64]) - 1, 1 << (23, 52)[w == 64]]  # zero, the least two and the greatest denormal number, the least normal one
    big, one = P.inf - 1, P.bits(1.0)
    some = [*small, one, one + 1, big, P.inf, P.inf | P.quiet | 0x123, P.inf | 0x77, P.inf | P.quiet, P.bits(1e16), P.bits(3.0)]
    return [x | sign for x in some for sign in (0, P.sign)]


def quiet_ones(w):
    P = Numbers(w)
    return [P.inf | P.quiet | 0x1000 + k for k in range(4)] + [P.inf | 0x2000 + k for k in range(4)] + [P.sign | P.inf | P.quiet | 0x3000]


KINDS = ("plain", "cancel", "special", "nans", "bits")


def data(kind, w, n, rng):
    """{area: its elements as bits}. The lanes of most loops are (a - b) / s, so with b = 0 and s = 1 they are what stands in `a`."""
    P, u = Numbers(w), lambda: rng.uniform(-4, 4)
    near = lambda k: [P.bits(u()) for _ in range(k)]  # noqa: E731
    areas = {"a": near(n), "b": near(n), "s": near(n), "from": near(2), "out": [0] * n}
    if kind in ("cancel", "nans"):
        areas |= {"b": [0] * n, "s": [P.bits(1.0)] * n}
    if kind == "cancel":
        big = 1e16 if w == 64 else 1e8
        areas["a"] = [P.bits(rng.choice((big, -big, 1.0, 1.0, -1.0, big * 3, -big * 3, 1 / big))) for _ in range(n)]
    if kind == "nans":  # few of them, each with bits of its own: whichever comes first has to come out in the end
        for i in rng.sample(range(n), min(n, rng.choice((1, 2, 2, 5)))):
            areas[rng.choice("aaab")][i] = rng.choice(quiet_ones(w))
        areas["from"] = [rng.choice(quiet_ones(w)) if rng.randrange(3) == 0 else x for x in areas["from"]]
    if kind == "special":
        for x in ("a", "b", "s", "from"):
            areas[x] = [rng.choice(special(w)) if rng.randrange(8) == 0 else v for v in areas[x]]
    if kind == "bits":
        for x in ("a", "b", "s", "from"):
            areas[x] = [rng.getrandbits(w) for _ in areas[x]]
    if n and rng.randrange(4) == 0:  # `guarded64` stops at this one
        areas["a"][rng.randrange(n)] = STOP if w == 64 else areas["a"][0]
    return areas


STOP = 4919131752989213764
ORDER = ("a", "b", "s", "out", "from")


class Both:
    """Two libraries, and memory for both that ends where nobody may read on"""

    def __init__(self, plain, fast):
        self.libs, self.areas = (plain, fast), {x: W.Arena() for x in ORDER}
        self.ran = (ctypes.c_uint64 * 8).in_dll(fast, "ran")

    def __call__(self, name, w, areas, n):
        """[(what the function returns, @seen, `out`, is all other memory as before?)]"""
        got = []
        for lib in self.libs:
            at = {x: self.areas[x].put(W.packed(areas[x], w)) for x in ORDER}
            before = {x: self.areas[x].all() for x in ORDER}
            (seen := (ctypes.c_uint64 * 16).in_dll(lib, "seen"))[:] = [0] * 16
            f = getattr(lib, name)
            f.restype, f.argtypes = ctypes.c_int64, [ctypes.c_void_p] * 5 + [ctypes.c_int64]
            r = f(*(at[x] for x in ORDER), n)
            out = self.areas["out"].all()
            size = n * w // 8
            rest = out[:len(out) - size] == before["out"][:len(out) - size] and all(self.areas[x].all() == before[x] for x in ORDER if x != "out")
            got.append((r, tuple(seen), [int.from_bytes(out[i:i + w // 8], "little") for i in range(len(out) - size, len(out), w // 8)], rest))
        return got


def width(name):
    return 64 if "64" in name else 32


def entries(survey, wide=1):
    """Lines of a plan for registers of 256 bits, or two of them for each number"""
    out = W.entries(survey, 0, fp_ordered=True)
    for e in out:
        e["params"]["lanes"] = e["params"]["min"] = 256 * wide // width(e["function"])
    return out


@once
def everything():
    """(name -> IR, folder, survey, the files with the blocks) of all loops with a block"""
    loops = {**paying(), **others(), **swapped()}
    d, survey, files, _ = W.look("every", module(*loops.values()))
    return loops, d, survey, files


@once
def built(wide):
    """(the module after Engine A, what the log says, both libraries)"""
    loops, d, survey, _ = everything()
    now, log, _ = W.applied(d, entries(survey, wide))
    return now, log, W.library(d, f"plain{wide}", module(*loops.values())), W.library(d, f"fast{wide}", W.counted(now))


def blurred(run, w):
    """What a run left, with one NaN in the place of all"""
    P, (r, seen, out, _) = Numbers(w), run
    return r, *("NaN" if P.nan(x) else x for x in (*seen, *out))


def compared(test, names, both, rng, lengths, exact=lambda name: True):
    """{name: how often a block ran}. The lanes leave the bits that the source says, and so does LLVM's own loop, except that LLVM may take another one of several NaNs: to it x + y is y + x.
    `exact`: not in the lanes of this loop"""
    loops, out = everything()[0], {}
    for name in names:
        w, others_ = width(name), 0
        both.ran[:] = [0] * 8
        with test.subTest(name):
            for n in lengths:
                for kind in KINDS:
                    areas = data(kind, w, n, rng)
                    slow, fast = both(name, w, areas, n)
                    want = (*meant(loops[name], w, areas, n), True)
                    test.assertTrue(slow[3] and fast[3], (name, n, kind, "memory"))
                    if exact(name):
                        test.assertEqual(fast, want, (name, n, kind))
                    test.assertEqual(blurred(fast, w), blurred(want, w), (name, n, kind))
                    test.assertEqual(blurred(slow, w), blurred(want, w), (name, n, kind, "LLVM"))
                    others_ += slow != want
        if others_:
            print(f"  {name}: LLVM's own loop leaves another NaN than the source {others_} times", file=sys.stderr)
        out[name] = both.ran[0]
    return out


# -- the tests ---------------------------------------------------------------------------------------------------------------------------------

class Survey(unittest.TestCase):
    def test_folds(self):
        """The operation, that it keeps its order, and for how many lanes there is a block"""
        _, _, survey, _ = everything()
        turns, loops = survey[0]["turns"], W.loops_of(survey)
        self.assertEqual(W.refused(survey), {})
        folds = {k: json.loads(turns[x["turn"]]["text"])["folds"] for k, x in loops.items()}
        ops_ = {k: [f["op"] for f in v] for k, v in folds.items()}
        real = {"fadd_ordered", "fsub_ordered", "fmul_ordered"}
        self.assertEqual({k: v for k, v in ops_.items() if v != ["fadd_ordered"]}, {
            "less64": ["fsub_ordered"], "masked_less64": ["fsub_ordered"], "product64": ["fmul_ordered"], "product32": ["fmul_ordered"], "masked_product32": ["fmul_ordered"], "two_sums64": ["fadd_ordered"] * 2, "mixed64": ["fadd_ordered", "xor"],
            "four_sums64": (four := ["fadd_ordered", "fsub_ordered", "fmul_ordered", "fadd_ordered"]), "four_sums32": four, "crowded32": ["fadd_ordered", "fsub_ordered", "fadd_ordered", "fmul_ordered"],
            "cheap_sums64": ["fadd_ordered", "fsub_ordered", "fadd_ordered", "fsub_ordered"]})
        for k, v in folds.items():
            for f in v:
                self.assertEqual((f.get("strict_order"), f["width"]), (True, width(k)) if f["op"] in real else (None, 64), k)
                self.assertEqual(f["mask"] is not None, "mask" in k, k)
            lanes = [b["lanes"] for b in turns[loops[k]["turn"]]["blocks"] if isinstance(b, dict)]
            self.assertEqual(lanes, [4, 8] if width(k) == 64 else [8, 16], k)

    def test_machine_code(self):
        """Too few turns: a compare and a jump, with no vector register before it and no `vzeroupper` on the way out. In a block one addition for each lane, and each adds to what the last one left"""
        d = W.fresh("code")
        (d / "now.ll").write_text(built(1)[0])
        T.llvm("opt", "-passes=default<O3>", d / "now.ll", "-o", d / "now.bc")
        T.llvm("llc", "-O3", "-mcpu=x86-64-v3", d / "now.bc", "-o", d / "now.s")
        for name in sorted(PAID):
            with self.subTest(name):
                code = (d / "now.s").read_text().split(f"\n{name}:")[1].split(".Lfunc_end")[0]
                m = re.search(r"\tcmpq\t\$\d+, %r9\n\tjb\t(\.LBB\w+)\n", code)
                self.assertNotRegex(code[:m.start()], "ymm|vzeroupper")
                lines, seen, todo = code.splitlines(), set(), [f"{m[1]}:"]
                while todo:  # wherever the program can get to from there
                    k = next(k for k, x in enumerate(lines) if x.startswith(todo[-1]))
                    todo.pop()
                    while k not in seen:
                        seen.add(k)
                        if to := re.match(r"\tj\w+\t(\.LBB\w+)", lines[k]):
                            todo.append(f"{to[1]}:")
                        if re.match(r"\t(jmp|retq)", lines[k]):
                            break
                        k += 1
                self.assertTrue(any("retq" in lines[k] for k in seen))
                self.assertNotRegex("\n".join(lines[k] for k in seen), "ymm|vzeroupper")
                fast = code[re.search(r"# %evis\.fast\n", code).end():]
                self.assertIn("vzeroupper", fast)
                if name in ("mahalanobis64", "divisions32", "weighted32", "rooted64"):
                    sums = re.findall(r"\tvadds[sd]\s+(%xmm\d+), (%xmm\d+), (%xmm\d+)", fast[:re.search(r"\tj", fast).start()])
                    self.assertEqual(len(sums), 256 // width(name))
                    self.assertEqual([x[1] for x in sums[1:]], [x[2] for x in sums[:-1]], sums)

    def test_refused(self):
        loops = {**refusals(), **{k: (x, BARE) for k, x in bare().items()}}
        d, survey, _, _ = W.look("refused", module(*(x for x, _ in loops.values())))
        why = W.refused(survey)
        print("\n  " + "\n  ".join(f"{k}: {v}" for k, v in sorted(why.items())), file=sys.stderr)
        self.assertEqual(W.loops_of(survey), {})
        self.assertEqual(why, {k: x for k, (_, x) in loops.items()})
        (m,) = survey
        lines = [T.entry(x["function"], m["functions"][x["function"]], x["header"], "vec_lanes", m["hook"], lanes=4, min=4, walker=2, fp_ordered=True, turn_sha256="0" * 64) for x in m["loops"]]
        now, log, _ = W.applied(d, lines)  # and no plan changes that
        self.assertEqual({k: v[0] for k, v in log.items()}, dict.fromkeys(loops, "skipped"))
        self.assertNotIn("evis.fast", now)

    def test_plans(self):
        """Another number of lanes, and the turn of another loop"""
        loops, d, survey, _ = everything()
        few, many, other = entries(survey), entries(survey, 4), entries(survey)
        for e in few:
            e["params"]["lanes"] = 128 // width(e["function"])
        for e, x in zip(other, other[1:] + other[:1]):
            e["params"]["turn_sha256"] = x["params"]["turn_sha256"]
        for lines in (few, many, other):
            now, log, _ = W.applied(d, lines)
            self.assertEqual({v[0] for v in log.values()}, {"skipped"})
            self.assertNotIn("evis.fast", now)

    def test_code(self):
        """The four rules of the walker hold, the sum begins with the number of the program, its steps are not regrouped, and who has few turns leaves before any wide register is touched"""
        now, log, _, _ = built(1)
        self.assertEqual(set(log.values()), {("lowered", "")})
        _, d, _, _ = everything()
        for name in log:
            with self.subTest(name):
                text = W.function(now, name)
                self.assertEqual(W.broken(text), [])
                self.assertNotRegex(text, r"= f\w+ (fast|reassoc)|call (fast|reassoc)")
                code = W.Code(text)

                def source(v):  # through casts, and through the phi of a loop that the program may come back from
                    while m := re.search(r" = (?:bitcast|freeze) \S+ (%[\w.]+)| = phi .*\[ (%\S+), %evis\.short \]", code.defined.get(v, ("", ""))[1]):
                        v = m[1] or m[2]
                    return v
                begins = [source(came["evis.enter"]) for p, came in code.phis("evis.fast") if "acc" in p]
                self.assertTrue({"%x0"} <= set(begins) <= {"%x0", "%y0", "zeroinitializer"}, begins)
        T.llvm("llc", "-O3", "-relocation-model=pic", d / "fast1.bc", "-o", d / "fast1.s")
        asm = (d / "fast1.s").read_text()
        for name in log:
            body = re.search(rf"^{name}:[^\n]*\n(.*?)^\.Lfunc_end", asm, re.M | re.S)[1]
            self.assertIn("ymm", body)
            front = re.split(r"\n\tj(?!mp)\w+\t", body)[:2]  # up to the second question: are there turns, and are there enough
            self.assertNotRegex("".join(front), "vzeroupper|ymm", name)


class Bits(unittest.TestCase):
    """The bits that the source says, whatever goes in. A block that is proved gets all of them right, also which one of several NaNs. Where both solvers have found a pair of NaNs that a
    block takes in another order, all else is right"""

    def every(self, part, wide):
        _, log, slow, fast = built(wide)
        self.assertEqual(set(log.values()), {("lowered", "")})
        names = sorted(log)[part::2]
        moved = {k for k in names if refuted(k, wide)}
        ran = compared(self, names, Both(slow, fast), random.Random(100 * wide + part), range(101), lambda name: name not in moved)
        print(f"  another NaN is possible in the lanes of {sorted(moved)}", file=sys.stderr)
        self.assertFalse(moved & ({*paying()} if wide == 1 else set()))
        self.assertTrue(all(ran[k] > 500 for k in names), ran)

    def test_registers_of_256_bits_0(self): self.every(0, 1)
    def test_registers_of_256_bits_1(self): self.every(1, 1)
    def test_two_registers_0(self): self.every(0, 2)
    def test_two_registers_1(self): self.every(1, 2)

    def test_cancellation(self):
        """1.0 + 1e16 - 1e16 + 1.0 is 1.0 from left to right, and 0.0 in pairs"""
        _, _, slow, fast = built(1)
        both, P = Both(slow, fast), Numbers(64)
        lanes = [1.0, 1e16, -1e16, 1.0]
        self.assertEqual((((0.0 + lanes[0]) + lanes[1]) + lanes[2]) + lanes[3], 1.0)
        self.assertEqual(0.0 + ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])), 0.0)
        for n in (4, 5, 8, 40):
            a = (lanes + [0.0] * 4 + [-1.0, -1e16, 1e16, -1.0] + [0.0] * 4) * 3
            areas = {"a": [P.bits(x) for x in a[:n]], "b": [0] * n, "s": [P.bits(1.0)] * n, "from": [0, 0], "out": [0] * n}
            one, two = both("mixed64", 64, areas, n)
            self.assertEqual(one, two)
            self.assertEqual(P.value(two[1][1]), functools.reduce(lambda x, y: x + y, a[:n], 0.0))
        self.assertEqual(P.value(both("mixed64", 64, {**areas, "a": areas["a"][:4], "b": [0] * 4, "s": areas["s"][:4], "out": [0] * 4}, 4)[1][1][1]), 1.0)

    def test_zeros_and_nans(self):
        """-0.0 stays -0.0, and a signaling NaN that no turn touches stays signaling. Both would change if turns that do not count added a zero"""
        _, _, slow, fast = built(1)
        both, P, n = Both(slow, fast), Numbers(64), 16
        signaling, one = P.inf | 0x77, P.bits(1.0)
        areas = {"a": [P.sign] * n, "b": [0] * n, "s": [one] * n, "from": [P.sign, 0], "out": [0] * n}
        self.assertEqual({x[1][1] for x in both("mixed64", 64, areas, n)}, {P.sign})
        for begin in (signaling, P.sign, 1):
            areas = {"a": [one] * n, "b": [P.bits(2.0)] * n, "s": [one] * n, "from": [begin, 0], "out": [0] * n}
            self.assertEqual({x[1][1] for x in both("masked_cheap64", 64, areas, n)}, {begin})
            self.assertEqual({x[1][1] for x in both("masked64", 64, {**areas, "b": [0] * n}, n)}, {begin})  # 1 / 1 < 0 never holds
        first, second = P.inf | P.quiet | 1, P.inf | P.quiet | 2
        for i, j in ((1, 2), (2, 1), (5, 11), (14, 3)):
            a = [one] * n
            a[i], a[j] = first, second
            areas = {"a": a, "b": [0] * n, "s": [one] * n, "from": [0, 0], "out": [0] * n}
            self.assertEqual({x[1][1] for x in both("mixed64", 64, areas, n)}, {first if i < j else second})

    def test_the_comparison_sees_something(self):
        """Sums in pairs, in the other direction, or with the sum behind its lane give other bits for this data"""
        rng, P, found = random.Random(5), Numbers(64), collections.Counter()
        add = functools.partial(P.two, "fadd")
        for kind in ("cancel", "special", "nans", "bits"):
            for _ in range(200):
                x, v = data(kind, 64, 4, rng)["from"][0], data(kind, 64, 4, rng)["a"]
                right = functools.reduce(add, v, x)
                found[kind, "pairs"] += right != add(x, add(add(v[0], v[1]), add(v[2], v[3])))
                found[kind, "backwards"] += right != functools.reduce(add, v[::-1], x)
                found[kind, "behind"] += right != functools.reduce(lambda p, q: add(q, p), v, x)
        self.assertTrue(all(found[x] > 20 for x in (("cancel", "pairs"), ("cancel", "backwards"), ("nans", "backwards"), ("nans", "behind"))), found)


PAID = {"mahalanobis64", "rooted64", "less64", "product64", "two_sums64", "stored64", "mixed64", "guarded64", "divisions32", "weighted32", "masked64", "polynomial64"}


class Proved(unittest.TestCase):
    """Nothing here is made up: the plugin says what a loop is, Layer 1 what it does, the planner proves the blocks with both solvers, and the plugin lowers its plan"""

    @staticmethod
    @once
    def contracts():
        _, d, _, _ = everything()
        (d / "c").mkdir()
        T.llvm("opt", f"-load-pass-plugin={evis()}", "-passes=evis-contract", "-disable-output", d / "in.ll", env={"EVIS_CONTRACT_OUT": d / "c", **W.CONTRACTS})
        return d

    def every_proof(self, taken):
        for name, c in taken.items():
            with self.subTest(name):
                kinds = {p["name"].split()[0] for p in c["proof"]["proofs"]}
                self.assertLessEqual({"block", "fold", "entrance", "done", "frozen"}, kinds)
                self.assertTrue(all(p["proved"] is True and p["why"] == "" for p in c["proof"]["proofs"]))
                self.assertIs(c["params"]["fp_ordered"], True)
                self.assertNotIn("reductions", c["params"])
                (block,) = [p for p in c["proof"]["proofs"] if p["name"].startswith("block ")]
                self.assertEqual(block["fp"], {"nan": "bit for bit", "lemmas": []})  # no lemma that x + y is y + x, and no NaN for another

    def test_what_pays(self):
        """The planner as a build runs it: the twelve that pay, with every question answered by both solvers, and the program that comes out"""
        d = self.contracts()
        taken, rows, said, plan = planned("pays", d / "c", d / "survey")
        self.assertEqual(set(paying()), PAID)
        self.assertEqual(set(taken), PAID)
        self.assertEqual({r["function"]: r["why"] for r in rows if r["why"]}, dict.fromkeys({**others(), **swapped()}, "not cheaper"))
        self.assertEqual(set(said["proofs"]), {UNSAT})
        self.assertLessEqual(set(said["turn"]), {UNSAT, SAT})  # `sat`: that data decides which way a branch goes
        self.every_proof(taken)
        self.assertEqual({k: c["params"]["lanes"] for k, c in taken.items()}, {k: 256 // width(k) for k in taken})
        T.llvm("opt", f"-load-pass-plugin={evis()}", "-passes=evis-lower,verify", "-S", d / "in.ll", "-o", d / "proved.ll", env={"EVIS_PLAN": plan, "EVIS_LOG": d / "proved.log"})
        self.assertEqual({k: v[0][1:] for k, v in T.log(d / "proved.log").items()}, dict.fromkeys(taken, ("lowered", "")))
        fast = W.library(d, "proved", W.counted((d / "proved.ll").read_text()))
        ran = compared(self, sorted(taken), Both(built(1)[2], fast), random.Random(3), (*range(0, 100, 7), 15, 16, 17, 100, 333, 1000))
        self.assertTrue(all(n > 100 for n in ran.values()), ran)

    def test_what_does_not_pay(self):
        """All others are right too, except where LLVM changes the places of two numbers in the block: then both solvers say which NaN is the wrong one"""
        d = self.contracts()
        taken, rows, said, _ = planned("any", d / "c", d / "survey", "any")
        self.assertEqual(set(taken), {*paying(), *others()})
        self.every_proof(taken)
        why = {r["function"]: r["why"] for r in rows if r["why"]}
        self.assertEqual(set(why), set(swapped()))
        for x in why.values():
            self.assertRegex(x, r"^not proved: block .*in order")
        self.assertEqual({x for x in said["proofs"] if x != UNSAT}, {SAT})


class Undefined(unittest.TestCase):
    """WD-01: undef and poison"""

    def test_the_gate(self):
        """What the program loads need not be initialized: the block freezes it, once for all uses. A promise that may be broken, undef in the turn, and a block that does not freeze are refused"""
        def other(name, *changes):
            x = paying()["mahalanobis64"].replace("@mahalanobis64", f"@{name}")
            for a, b in changes:
                self.assertRegex(x, a)
                x = re.sub(a, b, x)
            return x
        good = {"any_loads": other("any_loads", (r"(%v[abs] = load double, ptr %p[abs], align 8), !noundef !1", r"\1")), "any_first": other("any_first", (r"(%x0 = load double, ptr %from, align 8), !noundef !1", r"\1")),
                **{f"{flag}_{op}": other(f"{flag}_{op}", (f" {op} double", f" {op} {flag} double")) for flag in ("nnan", "ninf", "nsz") for op in ("fdiv", "fadd")}}
        undef = {f"{x}_lane": other(f"{x}_lane", ("fmul double %q, %q", f"fmul double %q, {x}")) for x in ("undef", "poison")}
        d, survey, _, _ = W.look("undefined", module(*good.values(), *undef.values()))
        self.assertEqual(W.refused(survey), dict.fromkeys(undef, "an undefined value"))
        (d / "c").mkdir()
        T.llvm("opt", f"-load-pass-plugin={evis()}", "-passes=evis-contract", "-disable-output", d / "in.ll", env={"EVIS_CONTRACT_OUT": d / "c", **W.CONTRACTS})
        taken, rows, _, plan = planned("defined", d / "c", d / "survey")
        self.assertEqual(set(taken), set(good))
        (((c,), x, turn),) = [g[:3] for g in walker_planner.gather(d / "c", d / "survey/vec") if g[1]["function"] == "any_loads"]
        self.assertEqual(walker_proofs.check(c, x["about"], turn["text"])[1:], (None, None))
        (n,) = [v for v in c["live_ins"] if v["kind"] == "argument" and v["arg"] == 5]
        n.update(noundef=False, range=["0", "100"])  # Layer 1 leaves out such a range by itself
        facts, why, _ = walker_proofs.check(c, x["about"], turn["text"])
        self.assertIsNone(facts)
        self.assertRegex(why, "^undef or poison: .* has range without noundef")

        T.llvm("opt", f"-load-pass-plugin={evis()}", "-passes=evis-lower,verify", "-S", d / "in.ll", "-o", d / "now.ll", env={"EVIS_PLAN": plan, "EVIS_LOG": d / "now.log"})
        now = [x.strip() for x in (d / "now.ll").read_text().splitlines()]
        lanes = [x for x in now if re.search(r"= .*<4 x double>", x) and "load" not in x]
        self.assertGreater(len(lanes), 4 * len(good))
        self.assertEqual([x for x in lanes if re.search(r"\b(nnan|ninf|nsz|arcp|contract|afn|reassoc|fast)\b", x)], [])  # and so none of them can be poison
        for name in good:
            code = re.search(rf"(?ms)^define [^\n]*@{name}\(.*?^\}}", (d / "now.ll").read_text())[0]
            loads = re.findall(r"(%\S+) = load <\d+ x \w+>", code)
            self.assertEqual(len(loads), 3)
            for x in loads:  # its freeze is the only one that sees it
                self.assertEqual([len(re.findall(rf"{before}{re.escape(x)}(?![\w.])", code)) for before in ("", r"= freeze <\d+ x \w+> ")], [2, 1], (name, x))

        for file in (d / "survey/vec/walker").glob("*.ll"):
            text, n = re.subn(r"= freeze (<\d+ x \w+>) (%[\w.]+)", r"= bitcast \1 \2 to \1", file.read_text())
            self.assertGreater(n, 0)
            file.write_text(text)
        taken, rows, _, _ = planned("thawed", d / "c", d / "survey")
        self.assertEqual(taken, {})
        for r in rows:
            self.assertRegex(r["why"], "^not proved: frozen .* a load that is not frozen: ")


# -- blocks that are almost right -------------------------------------------------------------------------------------------------------------

@once
def block(name, wide=1):
    """(turn, its text, the block, its machine code, the file with its IR)"""
    _, _, survey, files = everything()
    (m,), (file,) = survey, files
    turn = m["turns"][W.loops_of(survey)[name]["turn"]]
    spec = next(b for b in turn["blocks"] if isinstance(b, dict) and b["lanes"] == 256 * wide // width(name))
    return walker_turn.Turn(turn["text"]), turn["text"], spec, walker_proofs.compiled(file, [spec["name"]])[spec["name"]], file


def answers(turn, spec, code):
    """{question: (Bitwuzla, Z3)} for each that is not proved. As text, so that no shortcut answers in the place of a solver"""
    asked = solver.as_text(walker_proofs.block_queries(turn, spec, code))
    r = solver.decide(asked, stop_early=False, budget_ms=30000)
    if r["missing"]:
        raise AssertionError(r["missing"])
    return {re.sub(r"\.\d+$", "", k.split("/")[-1]): v for k, v in r["failed"].items()}


def rewritten(name, pattern, new, count=1):
    """The machine code of a block whose IR was changed"""
    _, _, spec, _, file = block(name)
    text = file.read_text()
    begin = text.rindex("define ", 0, text.index(f"@{spec['name']}("))
    end = text.index("\n}\n", begin)
    now, n = re.subn(pattern, new, text[begin:end], count=count)
    if not n:
        raise AssertionError(f"nothing to change in {name}")
    path = W.fresh(f"mutant{len(list(WORK.glob('mutant*')))}") / "k.ll"
    path.write_text(text[:begin] + now + text[end:])
    return walker_proofs.compiled(path, [spec["name"]])[spec["name"]]


SUM4 = r"  (%\d+) = call double @llvm\.vector\.reduce\.fadd\.v4f64\(double (%\d+), <4 x double> (%\d+)\)\n"
SUM8 = r"  (%\d+) = call float @llvm\.vector\.reduce\.fadd\.v8f32\(float (%\d+), <8 x float> (%\d+)\)\n"
TAKE4 = "".join(rf"  %v{k} = extractelement <4 x double> \3, i64 {k}" + "\n" for k in range(4))


def shuffled(order):
    n, t = len(order), "double" if len(order) == 4 else "float"
    return rf"  %m = shufflevector <{n} x {t}> \3, <{n} x {t}> poison, <{n} x i32> <{', '.join(f'i32 {k}' for k in order)}>" + "\n" + rf"  \1 = call {t} @llvm.vector.reduce.fadd.v{n}f{256 // n}({t} \2, <{n} x {t}> %m)" + "\n"


@once
def refuted(name, wide=1):
    """Do both solvers say that this block is wrong? LLVM has changed the places of two numbers in it, and then of two NaNs the other one comes out"""
    t, _, spec, code, _ = block(name, wide)
    said = answers(t, spec, code)
    if not set(said.values()) <= {SAT}:
        raise AssertionError((name, wide, said))
    return bool(said)


def places_of(code):
    """[(where its opcode is, the mnemonic, where the instruction begins and ends)] of the instructions with a VEX prefix"""
    return [(i.ip + {0xC5: 2, 0xC4: 3}[code[i.ip]], i.mnemonic, i.ip, i.ip + i.len) for i in machine.decode(code) if code[i.ip] in (0xC5, 0xC4)]


class Mutants(unittest.TestCase):
    def fold(self, name, code, what="fold 0 in order"):
        t, _, spec, right, _ = block(name)
        self.assertNotEqual(code, right)
        said = answers(t, spec, code)
        self.assertEqual(said.get(what), SAT, said)

    def test_the_right_ones(self):
        for name in ("mahalanobis64", "weighted32", "masked64", "less64", "product64", "two_sums64", "masked_cheap64", "behind_mask32"):
            t, _, spec, code, _ = block(name)
            self.assertEqual(answers(t, spec, code), {}, name)

    def test_1_pairs(self):
        """(v0 + v1) + (v2 + v3), however the sum so far gets in"""
        tree = TAKE4 + "  %p = fadd double %v0, %v1\n  %q = fadd double %v2, %v3\n"
        for more in ("  %r = fadd double %p, %q\n" r"  \1 = fadd double \2, %r" "\n", r"  %r = fadd double \2, %p" "\n" r"  \1 = fadd double %r, %q" "\n"):
            self.fold("mahalanobis64", rewritten("mahalanobis64", SUM4, tree + more))
        self.fold("mahalanobis64", rewritten("mahalanobis64", SUM4, r"  \1 = call reassoc double @llvm.vector.reduce.fadd.v4f64(double \2, <4 x double> \3)" "\n"))
        self.fold("weighted32", rewritten("weighted32", SUM8, r"  \1 = call reassoc float @llvm.vector.reduce.fadd.v8f32(float \2, <8 x float> \3)" "\n"))

    def test_2_another_order(self):
        for order in ((3, 2, 1, 0), (1, 0, 2, 3), (0, 1, 3, 2), (0, 2, 1, 3)):
            with self.subTest(order):
                self.fold("mahalanobis64", rewritten("mahalanobis64", SUM4, shuffled(order)))
        for order in (range(7, -1, -1), (4, 5, 6, 7, 0, 1, 2, 3)):
            with self.subTest(order):
                self.fold("weighted32", rewritten("weighted32", SUM8, shuffled(tuple(order))))

    def test_2_other_lanes(self):
        """One twice, one left out, one from nowhere, and the sum last"""
        self.fold("mahalanobis64", rewritten("mahalanobis64", SUM4, shuffled((0, 1, 2, 2))))
        self.fold("mahalanobis64", rewritten("mahalanobis64", SUM4, "  %m = insertelement <4 x double> " r"\3, double -0.0, i64 2" "\n" r"  \1 = call double @llvm.vector.reduce.fadd.v4f64(double \2, <4 x double> %m)" "\n"))
        self.fold("mahalanobis64", rewritten("mahalanobis64", SUM4, r"  %r = call double @llvm.vector.reduce.fadd.v4f64(double -0.0, <4 x double> \3)" "\n" r"  \1 = fadd double \2, %r" "\n"))

    def test_2_the_sum_behind_its_lane(self):
        """acc + v and v + acc are the same number, but not the same NaN"""
        _, _, _, code, _ = block("mahalanobis64")
        old, new = (elf.assemble("x", x)[0] for x in ("vaddsd xmm0, xmm0, xmm1", "vaddsd xmm0, xmm1, xmm0"))
        self.assertGreaterEqual(code.count(old), 2)
        self.fold("mahalanobis64", code.replace(old, new, 1))

    def test_4_one_byte(self):
        """Another operation, another lane, another register: one byte of the machine code each"""
        M, tried = machine.M, 0
        # opcodes: 58 add, 59 mul, 5C sub, 5E div, 51 sqrt
        changes = {M.VADDSD: (0x5C, 0x59, 0x5E), M.VADDSS: (0x5C, 0x59), M.VSUBSD: (0x58,), M.VMULSD: (0x58, 0x5E), M.VDIVPD: (0x59,), M.VDIVPS: (0x5C,), M.VSUBPD: (0x58,), M.VMULPD: (0x5E,), M.VMULPS: (0x58,), M.VSQRTPD: (0x59,)}
        for name in ("mahalanobis64", "weighted32", "less64", "product64", "masked64"):
            _, _, _, code, _ = block(name)
            for at, m, begin, end in places_of(code):
                bad = [code[:at] + bytes([x]) + code[at + 1:] for x in changes.get(m, ())]
                if m in (M.VSHUFPD, M.VSHUFPS, M.VEXTRACTF128, M.VPERMILPD):  # the byte that says which lane
                    bad.append(code[:end - 1] + bytes([code[end - 1] ^ 1]) + code[end:])
                for x in bad:
                    with self.subTest(name, at=begin, now=str(next(i for i in machine.decode(x) if i.ip == begin))):
                        self.fold(name, x)
                        tried += 1
        self.assertGreater(tried, 40)

    def test_4_any_byte(self):
        """Each byte of a block with another bit changed: there is no such code, or no rule for it, or both solvers find numbers, or it does the same as before when it runs"""
        t, _, spec, code, _ = block("mahalanobis64")
        size = max(i.ip + i.len for i in machine.decode(code))
        rng, said = random.Random(9), collections.Counter()
        for at in range(size):
            now = code[:at] + bytes([code[at] ^ 1 << rng.randrange(8)]) + code[at + 1:]
            try:
                found = answers(t, spec, now)
            except (solver.Reject, ValueError, KeyError, IndexError):
                said["refused"] += 1
                continue
            if found:
                self.assertEqual(set(found.values()), {SAT}, at)
                said["sat, sat"] += 1
            else:
                self.assertEqual(self.done(now, rng), self.done(code, rng), at)
                said["the same"] += 1
        print(f"\n  {size} bytes: {dict(said)}", file=sys.stderr)
        self.assertGreater(said["sat, sat"], 15)
        self.assertLess(said["the same"], 12)

    @staticmethod
    def done(code, rng):
        """What a block of `mahalanobis64` leaves for some data, always the same"""
        rng, area, out = random.Random(1), mmap.mmap(-1, 4096, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC), []
        area.write(code)
        f = ctypes.CFUNCTYPE(ctypes.c_int32, *[ctypes.c_void_p] * 6)(ctypes.addressof(ctypes.c_char.from_buffer(area)))
        for k in range(300):
            areas = data(KINDS[k % len(KINDS)], 64, 4, rng)
            given = [(ctypes.c_uint64 * 4)(*x) for x in ([0] * 4, [areas["from"][0]] * 4, [0] * 4, areas["a"], areas["b"], areas["s"])]
            out.append((f(*given), *(tuple(x) for x in given)))
        return out

    def test_masks(self):
        """A turn that does not count is added, the two sides of the choice are changed, or a turn takes the mask of its neighbour"""
        choice = r"(call <2 x double> @llvm\.x86\.sse41\.blendvpd)\((<2 x double> %\d+), (<2 x double> %\d+), (<2 x double> %\d+)\)"
        self.fold("masked64", rewritten("masked64", choice, r"\1(\2, \3, <2 x double> splat (double -1.0))"))
        self.fold("masked64", rewritten("masked64", choice, r"\1(\3, \2, \4)"))
        self.fold("masked64", rewritten("masked64", r"(shufflevector <4 x double> %\d+, <4 x double> poison, <2 x i32> <i32 )0(, i32 poison>)", r"\g<1>1\2"))

    def test_no_zero_for_a_turn_that_does_not_count(self):
        """acc + (counts ? x : -0.0) is cheaper than a choice and wrong: a signaling NaN in acc becomes a quiet one"""
        z = walker_proofs.z
        acc, x, m = z.BitVec("acc", 64), z.BitVec("x", 64), z.Bool("m")
        right = reduce_proofs.in_order("fadd_ordered", 64, acc, [x], [m])
        added = reduce_proofs.in_order("fadd_ordered", 64, acc, [z.If(m, x, z.BitVecVal(1 << 63, 64))])
        r = solver.decide(solver.as_text([("zero", right != added), ("itself", right != reduce_proofs.in_order("fadd_ordered", 64, acc, [z.If(m, x, acc)], [m]))]), stop_early=False)
        self.assertEqual(r["failed"], {"zero": SAT})
        P = Numbers(64)
        self.assertNotEqual(P.two("fadd", P.inf | 0x77, P.sign), P.inf | 0x77)

    def test_every_mask(self):
        """The question about the lanes leaves all 2^W masks open: each of them can happen while its conditions hold. So one `unsat` is about all of them"""
        z = walker_proofs.z
        for name in ("masked64", "masked_cheap64"):
            t, _, spec, code, _ = block(name)
            proof, start = walker_proofs.ran(code, spec, t)
            (st,), value = proof.paths(), walker_proofs.coldexit_proofs.Values(t, spec, start)
            node, w = t.folds[0]["mask"], spec["lanes"]
            self.assertEqual(z.simplify(walker_proofs.extract(31, 0, st.gpr[walker_proofs.X.RAX])).as_long(), 0)  # it always goes on
            clean = z.And(z.BoolVal(True), *(s for lane in range(w) for s in value.sane(lane, node)))
            asked = [(f"mask {k:0{w}b}", z.And(clean, *(value(lane, node) == z.BitVecVal(k >> lane & 1, 1) for lane in range(w)))) for k in range(1 << w)]
            r = solver.decide(solver.as_text(asked), stop_early=False)
            self.assertEqual((len(r["failed"]), set(r["failed"].values())), (1 << w, {SAT}), name)

    def test_another_turn(self):
        """The contract of the loop is not that of a turn with another operation, and a text that does not say what it does is no turn at all"""
        d = Proved.contracts()
        (m,) = everything()[2]
        known = {planner.key(c)[0]: c for c in schema.load(d / "c", check=False).contracts if c["kind"] == "loop"}
        x = W.loops_of([m])["mahalanobis64"]
        text = m["turns"][x["turn"]]["text"]
        about, right = x["about"], json.loads(text)
        self.assertIsNone(walker_proofs.turn(known["mahalanobis64"], about, text)[1])
        changed = lambda x, **more: {**x, "folds": [{**x["folds"][0], **more}]}  # noqa: E731
        change = lambda **more: json.dumps(changed(right, **more))  # noqa: E731
        for op in ("fsub_ordered", "fmul_ordered"):
            self.assertIn("a reduction does something else", walker_proofs.turn(known["mahalanobis64"], changed(about, op=op), json.dumps(changed(right, op=op), sort_keys=True, separators=(",", ":")))[1])
        for more, why in (({"op": "fadd"}, BARE), ({"strict_order": False}, "a sum that does not say whether it keeps its order"), ({"strict_order": 1}, "a sum that does not say whether it keeps its order"),
                          ({"op": "fadd_reassoc"}, "a sum that does not say whether it keeps its order"), ({"op": "fdiv_ordered"}, "a reduction with an operation that is not known")):
            self.assertEqual(walker_turn.refused(walker_turn.Turn(change(**more))), why)
        whole = {k: v for k, v in right["folds"][0].items() if k != "strict_order"}
        self.assertIsNotNone(walker_turn.refused(walker_turn.Turn(json.dumps({**right, "folds": [whole]}))))

    def test_only_bit_for_bit(self):
        """With the lemma that x + y is y + x nobody may ask about these"""
        z = walker_proofs.z
        acc, x = z.BitVecs("acc x", 64)
        with machine.Z3.being(True), self.assertRaises(solver.Reject):
            reduce_proofs.in_order("fadd_ordered", 64, acc, [x])
        for op, w in (("fadd_reassoc", 64), ("fadd_ordered", 16), ("add", 32)):
            with self.assertRaises(solver.Reject):
                reduce_proofs.in_order(op, w, z.BitVec("p", w), [z.BitVec("q", w)])


class Price(unittest.TestCase):
    def test_a_bare_sum(self):
        """`sum += a[i]` never gets a block. And if it had one, with the code of the cheapest body that there is, it would not pay for any number of steps that such a loop can have"""
        d, survey, _, _ = W.look("bare", module(*bare().values()))
        self.assertEqual(W.refused(survey), dict.fromkeys(bare(), BARE))
        for name in ("squares64", "distance32"):
            for wide in (1, 2):
                _, text, spec, code, _ = block(name, wide)
                x = json.loads(text)
                x["folds"][0]["node"] = next(i for i, n in enumerate(x["nodes"]) if n["op"] == "load")
                t = walker_turn.Turn(json.dumps(x))
                self.assertIsNone(walker_turn.refused(t))
                for steps in range(3, 12):
                    c = walker_planner.price(t, steps, spec, {spec["name"]: code})
                    self.assertGreaterEqual(c.kernel_uops_per_turn, c.scalar_uops_per_turn)
                    self.assertFalse(walker_planner.pays(c))

    def test_what_a_mask_hides(self):
        """The loop may jump over all of its divisions, so they do not count as work that a block saves"""
        for name, pays in (("behind_mask32", False), ("masked64", True)):
            t, _, spec, code, _ = block(name)
            self.assertEqual(walker_planner.pays(walker_planner.price(t, 16, spec, {spec["name"]: code})), pays, name)


# -- programs ------------------------------------------------------------------------------------------------------------------------------------------

PROGRAM = r"""
#[no_mangle] #[inline(never)]
pub fn mahalanobis(a: &[f64], b: &[f64], s: &[f64], from: f64) -> f64 {
    let n = a.len().min(b.len()).min(s.len());
    let (a, b, s) = (&a[..n], &b[..n], &s[..n]);
    let mut sum = from;
    for i in 0..n { let q = (a[i] - b[i]) / s[i]; sum += q * q; }
    sum
}
#[no_mangle] #[inline(never)]
pub fn ratio32(a: &[f32], b: &[f32], s: &[f32]) -> f32 { a.iter().zip(b).zip(s).map(|((a, b), s)| a / b / s).sum() }
#[no_mangle] #[inline(never)]
pub fn clipped(a: &[f64], b: &[f64], s: &[f64], most: f64, from: f64) -> f64 {
    let mut sum = from;
    for ((a, b), s) in a.iter().zip(b).zip(s) { let q = (a - b) / s; let r = (q * q).sqrt() / a; if r < most { sum += r; } }
    sum
}
#[no_mangle] #[inline(never)]
pub fn mean_and_spread(a: &[f64], b: &[f64], s: &[f64], from: f64) -> (f64, f64) {
    let (mut x, mut y) = (from, 0.0);
    for ((a, b), s) in a.iter().zip(b).zip(s) { let q = (a - b) / s; x += q; y += q * q; }
    (x, y)
}
#[no_mangle] #[inline(never)]
pub fn normalized(a: &[f64], b: &[f64], s: &[f64], out: &mut [f64], from: f64) -> f64 {
    let mut sum = from;
    for (((a, b), s), o) in a.iter().zip(b).zip(s).zip(out) { let q = (a - b) / s; *o = q; sum -= q; }
    sum
}
#[no_mangle] #[inline(never)]
pub fn plain_sum(a: &[f64]) -> f64 { a.iter().sum() }
#[no_mangle] #[inline(never)]
pub fn dot(a: &[f64], b: &[f64]) -> f64 { a.iter().zip(b).map(|(a, b)| a * b).sum() }

struct Dice(u64);
impl Dice {
    fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
    fn number(&mut self, hard: bool) -> f64 {
        let special = [0u64, 1 << 63, 1, 0x000f_ffff_ffff_ffff, 0x7ff0_0000_0000_0000, 0xfff0_0000_0000_0000, 0x7ff8_0000_0000_0123, 0x7ff0_0000_0000_0077, 0xfff8_0000_0000_0009, 0x4341_c379_37e0_8000, 0xc341_c379_37e0_8000, 0x3ff0_0000_0000_0000];
        if hard && self.next() % 9 == 0 { f64::from_bits(special[(self.next() % 12) as usize]) } else { (self.next() % 20001) as f64 / 1000.0 - 10.0 }
    }
}
fn main() {
    let mut d = Dice(0x9E3779B97F4A7C15);
    for n in (0..=100).chain([255, 1000]) {
        for hard in [false, true, true, true] {
            let mut v = || (0..n).map(|_| d.number(hard)).collect::<Vec<f64>>();
            let (a, b, s) = (v(), v(), v());
            let from = d.number(hard);
            let f = |v: &[f64]| v.iter().map(|x| f32::from_bits((x.to_bits() >> 32) as u32 ^ x.to_bits() as u32 & 0xff)).collect::<Vec<f32>>();
            let mut out = vec![0.0; n];
            let (x, y) = mean_and_spread(&a, &b, &s, from);
            let r = [mahalanobis(&a, &b, &s, from).to_bits(), ratio32(&f(&a), &f(&b), &f(&s)).to_bits() as u64, clipped(&a, &b, &s, 1.5, from).to_bits(), x.to_bits(), y.to_bits(),
                     normalized(&a, &b, &s, &mut out, from).to_bits(), plain_sum(&a).to_bits(), dot(&a, &b).to_bits()];
            println!("{n} {hard} {r:x?} {:x}", out.iter().fold(0u64, |h, x| h.rotate_left(5) ^ x.to_bits()));
        }
    }
}
"""
LANGUAGE = r"""#include <stddef.h>
#include <math.h>
#pragma STDC FP_CONTRACT OFF
double mahalanobis(const double *restrict a, const double *restrict b, const double *restrict s, double *restrict out, const double *restrict from, size_t n) {
  double sum = from[0];
  for (size_t i = 0; i < n; ++i) { double q = (a[i] - b[i]) / s[i]; sum += q * q; }
  return sum; }
double clipped(const double *restrict a, const double *restrict b, const double *restrict s, double *restrict out, const double *restrict from, size_t n) {
  double sum = from[0], most = from[1];
  for (size_t i = 0; i < n; ++i) { double q = (a[i] - b[i]) / s[i], r = sqrt(q * q) / a[i]; if (r < most) sum += r; }
  return sum; }
double normalized(const double *restrict a, const double *restrict b, const double *restrict s, double *restrict out, const double *restrict from, size_t n) {
  double sum = from[0];
  for (size_t i = 0; i < n; ++i) { double q = (a[i] - b[i]) / s[i]; out[i] = q; sum -= q; }
  return sum; }
double plain_sum(const double *restrict a, const double *restrict b, const double *restrict s, double *restrict out, const double *restrict from, size_t n) {
  double sum = from[0];
  for (size_t i = 0; i < n; ++i) sum += a[i];
  return sum; }
float ratio32(const float *restrict a, const float *restrict b, const float *restrict s, float *restrict out, const float *restrict from, size_t n) {
  float sum = from[0];
  for (size_t i = 0; i < n; ++i) sum += a[i] / b[i] / s[i];
  return sum; }
"""
OTHER_LANGUAGE = r"""#include <cmath>
#include <cstddef>
#pragma STDC FP_CONTRACT OFF
namespace { template <class T> struct View { const T *__restrict at; std::size_t n; const T &operator[](std::size_t i) const { return at[i]; } };
template <class T> T spread(View<T> a, View<T> b, View<T> s, T from) { T sum = from; for (std::size_t i = 0; i < a.n; ++i) { T q = (a[i] - b[i]) / s[i]; T r = q / b[i]; sum += r; } return sum; } }
extern "C" double spread64(const double *__restrict a, const double *__restrict b, const double *__restrict s, double *__restrict, const double *__restrict from, std::size_t n) { return spread<double>({a, n}, {b, n}, {s, n}, from[0]); }
extern "C" float spread32(const float *__restrict a, const float *__restrict b, const float *__restrict s, float *__restrict, const float *__restrict from, std::size_t n) { return spread<float>({a, n}, {b, n}, {s, n}, from[0]); }
"""


def tool(d, *command, **env):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("EVIS_", "PARE_")) or k in ("EVIS_SLOT_TICKET", "EVIS_SLOT_DIR", "EVIS_CACHE")}
    env = {**clean, "EVIS_BACKEND": "libevis", "EVIS_STRICT": "1", "EVIS_ENGINES": "vec", "EVIS_PYTHON": sys.executable, "EVIS_KEEP": str(d / "keep"), **{k: str(v) for k, v in env.items()}}
    r = subprocess.run([str(x) for x in command], env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=600)
    if r.returncode:
        raise AssertionError(f"{command[0]}\n{r.stderr[-3000:]}")
    return r


def plans_of(d):
    """({function: parameters}, {function: what the plugin did}) of what one call of a compiler kept"""
    (work,) = (d / "keep").iterdir()
    plan, log = json.loads((work / "evis_plan.json").read_text()), [json.loads(x) for x in (work / "apply.jsonl").read_text().splitlines()]
    return {e["function"]: e["params"] for e in plan["stage2_lowering"]}, {x["function"]: x["action"] for x in log}


class Programs(unittest.TestCase):
    """The commands that a user has, with every engine for vectors and the arbiter: which functions get a block, and that nothing else changes"""

    def chosen(self, d, names):
        plan, did = plans_of(d)
        self.assertEqual((set(plan), did), (set(names), dict.fromkeys(names, "lowered")))
        self.assertTrue(all(p["fp_ordered"] is True and p["walker"] == 2 for p in plan.values()), plan)

    def test_rust(self):
        evis()
        d = W.fresh("rust")
        (d / "in.rs").write_text(PROGRAM), (d / "out").mkdir()
        command = ["--crate-name", "ordered", "--edition=2021", "--crate-type", "bin", "--emit=dep-info,link", "-Copt-level=3", "-Ctarget-cpu=x86-64-v3", "-Ccodegen-units=1", d / "in.rs"]
        T.run(["rustc", *command, "-o", d / "plain"])
        tool(d, ROOT / "bin/evis", "rustc", *command, "--out-dir", d / "out")
        self.chosen(d, ("mahalanobis", "ratio32", "clipped", "mean_and_spread", "normalized"))  # not `plain_sum`, not `dot`
        want, got = (T.run([x]).stdout.splitlines() for x in (d / "plain", d / "out/ordered"))
        self.assertEqual(len(want), 4 * 103)
        self.assertEqual([(x, y) for x, y in zip(want, got) if x != y][:3], [])
        self.assertEqual(len(got), len(want))

    def c(self, name, source, suffix, names, left=()):
        evis()
        d = W.fresh(name)
        (file := d / f"in{suffix}").write_text(source)
        flags, compiler = ("-O3", "-march=x86-64-v3", "-fPIC", "-fno-math-errno"), ROOT / "bin" / ("evis-cc" if suffix == ".c" else "evis-c++")
        tool(d, compiler, *flags, "-c", file, "-o", d / "fast.o")
        tool(d, compiler, *flags, "-c", file, "-o", d / "plain.o", EVIS_BACKEND="off")
        self.chosen(d, names)
        libs = []
        for x in ("plain", "fast"):
            T.run(["cc", "-shared", d / f"{x}.o", "-lm", "-o", d / f"{x}.so"])
            libs.append(ctypes.CDLL(str(d / f"{x}.so")))
        areas, rng = {x: W.Arena() for x in ORDER}, random.Random(name)
        for f in (*names, *left):
            w = 32 if "32" in f else 64
            for n in (*range(101), 1000):
                for kind in KINDS:
                    some, got = data(kind, w, n, rng), []
                    for lib in libs:
                        at = {x: areas[x].put(W.packed(some[x], w)) for x in ORDER}
                        g = getattr(lib, f)
                        g.restype, g.argtypes = (ctypes.c_double if w == 64 else ctypes.c_float), [ctypes.c_void_p] * 5 + [ctypes.c_size_t]
                        g.restype = Raw64 if w == 64 else Raw32
                        got.append((bytes(g(*(at[x] for x in ORDER), n)), *(areas[x].all() for x in ORDER)))
                    self.assertTrue(got[0] == got[1], (f, n, kind, got[0][0].hex(), got[1][0].hex()))

    def test_c(self):
        self.c("c", LANGUAGE, ".c", ("mahalanobis", "clipped", "normalized", "ratio32"), ("plain_sum",))

    def test_cxx(self):
        self.c("cxx", OTHER_LANGUAGE, ".cc", ("spread64", "spread32"))


class Raw64(ctypes.Structure):
    """A number that comes back in xmm0 with all of its bits, also if it is a signaling NaN"""
    _fields_ = [("x", ctypes.c_double)]


class Raw32(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float)]


# -- with sanitizers ----------------------------------------------------------------------------------------------------------------------------------------

DRIVER = r"""#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
uint64_t seen[16];
typedef int64_t loop(void *, void *, void *, void *, void *, int64_t);
%(declared)s
static struct { const char *name; loop *fast, *slow; int bytes, any_nan; } all[] = {%(calls)s};
static uint64_t dice(void) { static uint64_t x = 88172645463325252ull; x ^= x << 13; x ^= x >> 7; return x ^= x << 17; }
static void *area(int64_t n, int bytes, int hard) {  /* exactly as long as the loop needs */
  static const uint64_t some[] = {0, 1ull << 63, 1, 0x7ff0000000000000, 0xfff0000000000000, 0x7ff8000000000123, 0x7ff0000000000077, 0x4341c37937e08000, 0xc341c37937e08000, 0x3ff0000000000000};
  static const uint32_t half[] = {0, 1u << 31, 1, 0x7f800000, 0xff800000, 0x7fc00123, 0x7f800077, 0x4cbebc20, 0xccbebc20, 0x3f800000};
  char *p = malloc(n * bytes);
  for (int64_t i = 0; i < n; ++i) {
    double d = (double)(dice() %% 20001) / 1000 - 10; float f = (float)d;
    if (hard && dice() %% 9 == 0) { int k = dice() %% 10; memcpy(&d, &some[k], 8); memcpy(&f, &half[k], 4); }
    if (n) memcpy(p + i * bytes, bytes == 8 ? (void *)&d : (void *)&f, bytes);
  }
  return p; }
static int same(const void *x, const void *y, int64_t n, int bytes, int any_nan) {
  for (int64_t i = 0; i < n; ++i) {
    uint64_t p = 0, q = 0, inf = bytes == 8 ? 0x7ff0000000000000 : 0x7f800000, rest = bytes == 8 ? ~0ull >> 1 : ~0u >> 1;
    memcpy(&p, (const char *)x + i * bytes, bytes), memcpy(&q, (const char *)y + i * bytes, bytes);
    if (p != q && !(any_nan && (p & rest) > inf && (q & rest) > inf)) return 0; }
  return 1; }
int main(void) {
  for (size_t k = 0; k < sizeof all / sizeof *all; ++k)
    for (int64_t n = 0; n <= 100; ++n)
      for (int hard = 0; hard < 3; ++hard) {
        int w = all[k].bytes;
        void *a = area(n, w, hard), *b = area(n, w, hard), *s = area(n, w, hard), *from = area(2, w, hard), *out = calloc(n, w), *old = calloc(n, w);
        uint64_t first[16]; int64_t r, q;
        memset(seen, 0, sizeof seen); r = all[k].fast(a, b, s, out, from, n); memcpy(first, seen, sizeof seen);
        memset(seen, 0, sizeof seen); q = all[k].slow(a, b, s, old, from, n);
        int any = all[k].any_nan;
        if (r != q || !same(first, seen, w == 8 ? 16 : 32, w, any) || !same(out, old, n, w, any)) { printf("%%s differs for %%d turns\n", all[k].name, (int)n); return 1; }
        free(a), free(b), free(s), free(from), free(out), free(old);
      }
  puts("all good"); return 0; }
"""


class Sanitized(unittest.TestCase):
    """AddressSanitizer and UndefinedBehaviorSanitizer, in the plugin and in the loops"""

    def test_the_plugin(self):
        """It has nothing to complain about, and does the same as without"""
        so, env = W.watched()
        text = module(*everything()[0].values(), *(x for x, _ in refusals().values()), *bare().values())
        d, plain, files, _ = W.look("no_asan", text)
        _, survey, theirs, said = W.look("asan", text, so, env)
        self.assertNotRegex(said, "runtime error|AddressSanitizer")
        for m in (*plain, *survey):
            m.pop("module")
        self.assertEqual(survey, plain)
        clean = lambda f: re.sub(r"(?m)^(; ModuleID|source_filename).*$", "", f.read_text())  # noqa: E731
        self.assertEqual([clean(f) for f in theirs], [clean(f) for f in files])
        for wide in (1, 2, 4):
            now, log, _ = W.applied(d, entries(plain, wide))
            same, log_, said = W.applied(d, entries(plain, wide), so, env)
            self.assertNotRegex(said, "runtime error|AddressSanitizer")
            self.assertEqual((same, log_), (now, log))
            self.assertEqual({x[0] for x in log.values()}, {"lowered" if wide < 4 else "skipped"})

    def loops(self, wide):
        """Bit for bit. Another NaN for a NaN may only come from a block that both solvers refuse, and from LLVM's own loop of `polynomial64`"""
        loops, _, survey, _ = everything()
        loose = {x for x in loops if refuted(x, wide)} | {"polynomial64"}
        self.assertLessEqual(loose, {"polynomial64", "dot64", "crowded32", "four_sums32", "four_sums64", "cheap_sums64"})
        names, d = sorted(loops), W.fresh(f"driver{wide}")
        now = re.sub(r"^(attributes #\d+ = \{ (?:mustprogress )?nounwind )", r"\1sanitize_address ", built(wide)[0], flags=re.M)
        self.assertIn("sanitize_address", now)
        outside = lambda x: x.replace("@seen = global [16 x i64] zeroinitializer", "@seen = external global [16 x i64]")  # noqa: E731
        (d / "fast.ll").write_text(outside(now))
        (d / "old.ll").write_text(outside(re.sub(rf"@({'|'.join(names)})\(", r"@old_\1(", module(*loops.values()))))
        T.llvm("opt", "-passes=default<O3>,asan", d / "fast.ll", "-o", d / "fast.bc")
        for x in ("fast.bc", "old.ll"):
            T.llvm("llc", "-O2", "-relocation-model=pic", "-filetype=obj", d / x, "-o", d / f"{x}.o")
        self.assertIn("__asan_report_load", T.run(["nm", d / "fast.bc.o"]).stdout)
        (d / "driver.c").write_text(DRIVER % {"declared": "\n".join(f"loop {x}, old_{x};" for x in names), "calls": ", ".join(f'{{"{x}", {x}, old_{x}, {width(x) // 8}, {int(x in loose)}}}' for x in names)})
        T.run(["gcc", "-O1", "-g", "-w", "-fsanitize=address,undefined", "-fno-sanitize-recover=undefined", d / "driver.c", d / "fast.bc.o", d / "old.ll.o", W.runtime(), "-o", d / "driver"])
        r = T.run([d / "driver"], {"ASAN_OPTIONS": "detect_leaks=0"}, ok=False)
        self.assertEqual((r.returncode, r.stdout), (0, "all good\n"), r.stderr[-3000:])

    def test_the_loops(self):
        self.loops(1)

    def test_the_loops_with_two_registers(self):
        self.loops(2)


# -- with a clock ---------------------------------------------------------------------------------------------------------------------------------------------

CLOCK = r"""#include <stdint.h>
#include <x86intrin.h>
typedef int64_t loop(void *, void *, void *, void *, void *, int64_t);
void bench(loop *f, loop *g, void *a, void *b, void *s, void *o, void *from, int64_t n, int rounds, uint64_t *best) {
  unsigned x; best[0] = best[1] = ~0ull;
  for (int r = 0; r < 2 * rounds; ++r) { uint64_t t = __rdtscp(&x); (r & 1 ? g : f)(a, b, s, o, from, n); t = __rdtscp(&x) - t; if (t < best[r & 1]) best[r & 1] = t; } }
double ticks(void) {  /* of the clock for each cycle */
  unsigned x; uint64_t best = ~0ull;
  for (int r = 0; r < 2000; ++r) { uint64_t t = __rdtscp(&x), i = 10000; __asm__ volatile("1: dec %0\n jnz 1b" : "+r"(i)); t = __rdtscp(&x) - t; if (t < best) best = t; }
  return best / 1e4; }
"""


@unittest.skipUnless(os.environ.get("EVIS_TIMES") == "1", "EVIS_TIMES=1 asks for the clock")
class Times(unittest.TestCase):
    def test_cycles(self):
        """Cycles for each of 1000 turns, the best of 3000 runs, both loops in turns, on three CPUs"""
        d, (_, _, slow, _), n, rng = W.fresh("clock"), built(1), 1000, random.Random(1)
        fast = W.library(d, "fast", built(1)[0])
        (d / "clock.c").write_text(CLOCK)
        T.run(["cc", "-O2", "-shared", "-fPIC", d / "clock.c", "-o", d / "clock.so"])
        clock = ctypes.CDLL(str(d / "clock.so"))
        clock.ticks.restype = ctypes.c_double
        near, before, table = lambda: 1 + (rng.random() - .5) / 1000, os.sched_getaffinity(0), collections.defaultdict(list)
        self.addCleanup(os.sched_setaffinity, 0, before)
        for cpu in (4, 8, 12):
            os.sched_setaffinity(0, {cpu})
            ticks = clock.ticks()
            for name in everything()[0]:
                many = (ctypes.c_double if width(name) == 64 else ctypes.c_float) * n
                for share in ((0, 50, 100) if "mask" in name else (100,)):  # how many turns of 100 count
                    a = [1 + rng.random() for _ in range(n)]
                    b = [x - .5 if rng.randrange(100) < share else x + .5 for x in a]
                    s = [1 + rng.random() / 100 for _ in a]
                    if name == "masked64":
                        s = [abs(x - y) * (10 if rng.randrange(100) < share else .1) for x, y in zip(a, b)]
                    elif name == "product64":  # factors near 1, or the product leaves the numbers that are fast
                        s = [(x - y) / ((math.sqrt(1 + 4 * x) - 1) / 2) * near() for x, y in zip(a, b)]
                    elif "product" in name or "sums" in name or "crowded" in name:
                        s = [(x - y) / (y if name == "product32" else 1) * near() for x, y in zip(a, b)]
                    best = (ctypes.c_uint64 * 2)()
                    clock.bench(*(ctypes.cast(getattr(x, name), ctypes.c_void_p) for x in (slow, fast)), many(*a), many(*b), many(*s), many(), many(1.0, 1.0), ctypes.c_int64(n), 3000, best)
                    table[name, share].append([x / n / ticks for x in best])
        print(f"\n  {'loop':18}{'count':>6}   loop  lanes  (each CPU)", file=sys.stderr)
        for (name, share), xs in table.items():
            print(f"  {name:18}{share:5}%  " + "   ".join(f"{x:5.2f} {y:5.2f} {x / y:4.2f}x" for x, y in xs), file=sys.stderr)
        for name in PAID:
            self.assertTrue(all(x > 1.4 * y for x, y in table[name, 100]), (name, table[name, 100]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
