#!/usr/bin/env python3
"""Tests of `llvm.fmuladd` in Engine A: `evis_vec_symbolic.cpp` and `evis_vec_walker.cpp`.

    python3 tools/evis_slot.py --slots 2 -- python3 -B tools/test_evis_vec_fmuladd.py [Class ...]

    Meaning   one rounding and two are different numbers, by both solvers with real rounding, and one rounding is a result that LLVM allows
    Survey    with FMA a loop with fmuladd is the same turn as the loop with fma. Without FMA it is refused, in both files, and so is a callee without it
    Planned   the planner as it is in this checkout: whatever it plans is proved by Bitwuzla and by Z3, and whatever it does not plan stays as it was
    Proved    the same loops if the contract says which of the two results it means, see `chosen`: every proof by both solvers on the machine code, then the plan is
              carried out, the code is read, and it runs next to what LLVM makes of the same loop
    Refused   a contract with two roundings is not what the lanes do

LLVM leaves open whether fmuladd rounds once or twice. The code generator decides: once if the processor has FMA. The contract says "fmuladd", which is either of them,
and the lanes say "fma". `planner.Loop.real` takes the two for different functions, so `Planned` plans nothing here as long as that is so. `chosen` is what is missing there.
"""
import contextlib
import ctypes
import functools
import itertools
import json
import math
import os
import random
import re
import shutil
import sqlite3
import struct
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import test_evis_vec_plugin as T  # noqa: E402  how `opt` runs, and entries of plans
import test_evis_vec_walker as W  # noqa: E402  loops for the walker
from evis_cache import smt_cache  # noqa: E402
from evis_opt import plan_schema  # noqa: E402
from evis_test_plugin import evis  # noqa: E402
from pare_opt_x86_ext import kernels, turns  # noqa: E402

WORK = TOOLS.parent / f"target/fmuladd-test/work-{os.getpid()}"
once = functools.lru_cache(None)


def setUpModule():
    T.setUpModule()


def tearDownModule():
    T.tearDownModule()
    shutil.rmtree(W.WORK, ignore_errors=True)
    shutil.rmtree(WORK, ignore_errors=True)


def fresh(name):
    d = WORK / name
    d.mkdir(parents=True)
    return d


# -- the loops ----------------------------------------------------------------------------------------------------------------

V3, NO_FMA = '"target-cpu"="x86-64-v3"', '"target-cpu"="x86-64-v3" "target-features"="-fma"'
TAIL = "declare float @llvm.fmuladd.f32(float, float, float)\ndeclare double @llvm.fmuladd.f64(double, double, double)\n"


def call(to, ty, x, y, z):
    return f"  %{to} = call {ty} @llvm.fmuladd.f{32 if ty == 'float' else 64}({ty} {x}, {ty} {y}, {ty} {z})\n"


def rotated(name, ty, body, stop=""):
    """dst[i] = something of x = src[i] and y = dst[i], with two numbers from outside. `stop`: what ends the loop before it stores %v"""
    return f"""define i64 @{name}(ptr noalias noundef %src, ptr noalias noundef %dst, i64 noundef %n, {ty} noundef %a, {ty} noundef %b) #0 {{
entry:
  %some = icmp ne i64 %n, 0
  br i1 %some, label %loop, label %end
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %go ]
  %next = add nuw i64 %i, 1
  %p = getelementptr inbounds {ty}, ptr %src, i64 %i
  %x = load {ty}, ptr %p, align 1
  %q = getelementptr inbounds {ty}, ptr %dst, i64 %i
{body}{stop or "  br label %go"}
go:
  store {ty} %v, ptr %q, align 1
  %more = icmp ne i64 %next, %n
  br i1 %more, label %loop, label %end
end:
  %r = phi i64 [ 0, %entry ], [ %n, %go ]{", [ %i, %loop ]" if stop else ""}
  ret i64 %r
}}
"""


STOP = "  %bad = fcmp olt {0} %v, {1}\n  br i1 %bad, label %end, label %go"
OLD = "  %y = load {0}, ptr %q, align 1\n"
LOOPS = {  # name -> (type, IR, the same calculation on numbers with a function for x * y + z)
    "axpy32": ("float", rotated("axpy32", "float", OLD.format("float") + call("v", "float", "%a", "%x", "%y")), lambda f, x, y, a, b: f(a, x, y)),
    "axpy64": ("double", rotated("axpy64", "double", OLD.format("double") + call("v", "double", "%a", "%x", "%y")), lambda f, x, y, a, b: f(a, x, y)),
    "stops32": ("float", rotated("stops32", "float", call("v", "float", "%x", "%a", "%b"), STOP.format("float", "0.0")), lambda f, x, y, a, b: f(x, a, b)),
    "stops64": ("double", rotated("stops64", "double", call("v", "double", "%x", "%a", "%b"), STOP.format("double", "0.0")), lambda f, x, y, a, b: f(x, a, b)),
    "horner32": ("float", rotated("horner32", "float", call("u", "float", "%x", "%a", "%b") + call("v", "float", "%u", "%x", "%a"), STOP.format("float", "0.0")), lambda f, x, y, a, b: f(f(x, a, b), x, a)),
    "minus32": ("float", rotated("minus32", "float", OLD.format("float") + "  %m = fneg float %x\n" + call("v", "float", "%m", "%a", "%y")), lambda f, x, y, a, b: f(-x, a, y)),
}
# A filter: what is kept goes to a cursor, which only the walker can do
KEEP = W.loop("kept_fused", "a n f0 len out", [W.CURSOR], "  %pf = getelementptr inbounds float, ptr %a, i64 %i\n  %x = load float, ptr %pf, align 1\n" + call("y", "float", "%x", "%f0", "%f0") +
              "  %keep = fcmp olt float %y, 0.0\n  br i1 %keep, label %yes, label %back\nyes:\n  %o = getelementptr inbounds float, ptr %out, i64 %c\n  store float %x, ptr %o, align 1\n" + W.MOVE + W.merged("loop"), end=[("i64", "%cn")])
CALLEE = """define internal float @inside(float noundef %x, float noundef %y) #1 {{
  %r = call float @llvm.fmuladd.f32(float %x, float %y, float 1.0)
  ret float %r
}}
"""


def module(mine=V3, callee=V3, op="fmuladd", called=False):
    """All loops, or those that run a function, in a module"""
    text = "".join(ir for _, ir, _ in LOOPS.values())
    if called:
        text = CALLEE.format() + rotated("calls32", "float", "  %v = call float @inside(float noundef %x, float noundef %a)\n")
    text = W.dynout.HEAD + text + TAIL + f"attributes #0 = {{ nounwind {mine} }}\nattributes #1 = {{ nounwind noinline {callee} }}\n"
    return text.replace("@llvm.fmuladd.", f"@llvm.{op}.") if op != "fmuladd" else text


def for_walker(features=V3, op="fmuladd"):
    return W.module(KEEP).replace('"target-cpu"="x86-64-v3"', features).replace("@llvm.fmuladd.", f"@llvm.{op}.") + TAIL.replace("fmuladd", op)


@once
def look(name, text):
    """(folder, {function: (its loop, its turn)} and {function: why not} by `evis_vec_symbolic.cpp`, the same two by the walker)"""
    d = fresh(name)
    (d / "in.ll").write_text(text)
    (d / "s").mkdir(), (d / "c").mkdir()
    T.llvm("opt", f"-load-pass-plugin={evis()}", "-passes=evis-survey", "-disable-output", d / "in.ll", env={"EVIS_SURVEY": d / "s", "EVIS_SURVEY_ENGINES": "vec"})
    T.llvm("opt", f"-load-pass-plugin={evis()}", "-passes=evis-contract", "-disable-output", d / "in.ll", env={"EVIS_CONTRACT_OUT": d / "c", **W.CONTRACTS})
    out = [d]
    for where in ("vec", "vec/walker"):
        found = [json.loads(f.read_text()) for f in sorted((d / "s" / where).glob("*.json"))]
        out.append({x["function"]: (x, m["turns"][x["turn"]]) for m in found for x in m["loops"] if "turn" in x})
        out.append({x["function"]: x["why"] for m in found for x in m["loops"] + m.get("refused", []) if "turn" not in x})
    return out


# -- what it means ------------------------------------------------------------------------------------------------------------

def bits(x, ty="float"):
    return int.from_bytes(struct.pack("<f" if ty == "float" else "<d", x), "little")


def single(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def once_rounded(ty):
    return lambda x, y, z: turns.fused(x, y, z, 32 if ty == "float" else 64)


def twice_rounded(ty):
    cut = single if ty == "float" else float  # the product of two floats is exact in a double, and a sum of two floats that is rounded to a double first is rounded right
    return lambda x, y, z: cut(cut(x * y) + z)


class Meaning(unittest.TestCase):
    """Real IEEE 754 numbers in both solvers, in half, single and double precision"""

    def ask(self, make):
        """What Bitwuzla and Z3 say to the same text"""
        import bitwuzla
        import z3
        said = []
        options = bitwuzla.Options()
        options.set(bitwuzla.Option.TIME_LIMIT_PER, 60000)
        tm = bitwuzla.TermManager()
        parser = bitwuzla.Parser(tm, options)
        parser.parse(make, True, False)
        said.append(str(parser.bitwuzla().check_sat()).rpartition(".")[2].lower())
        s = z3.Solver()
        s.set("timeout", 60000)
        s.from_string(make)
        said.append(str(s.check()))
        return said

    HEAD = "(set-logic QF_BVFP)\n(define-sort F () (_ FloatingPoint {0} {1}))\n(declare-const x F)\n(declare-const y F)\n(declare-const z F)\n(declare-const once Bool)\n" \
           "(define-fun one () F (fp.fma RNE x y z))\n(define-fun two () F (fp.add RNE (fp.mul RNE x y) z))\n(define-fun either () F (ite once one two))\n"

    def test_two_roundings_are_another_number(self):
        """So a product and a sum must never stand for a fused one"""
        for e, m in ((5, 11), (8, 24), (11, 53)):
            k = (m + 1) // 2  # (1 + 2^-k)^2 - 1 = 2^(1 - k) + 2^(-2 k), and the last part is lost if the product is rounded by itself
            given = "(assert (= x ((_ to_fp {0} {1}) RNE {2})))\n(assert (= y x))\n(assert (= z (fp.neg ((_ to_fp {0} {1}) RNE 1.0))))\n".format(e, m, f"(/ {2 ** k + 1}.0 {2 ** k}.0)")
            for claim, want in (("(not (= one two))", "sat"), ("(= one two)", "unsat")):
                self.assertEqual(self.ask(self.HEAD.format(e, m) + given + f"(assert {claim})\n"), [want, want], (e, m, claim))

    def test_one_rounding_is_allowed(self):
        """`either` is how `float_laws.py` reads the contract: some way to choose gives the fused number, for all inputs"""
        for e, m in ((5, 11), (8, 24), (11, 53)):
            self.assertEqual(self.ask(self.HEAD.format(e, m) + "(assert once)\n(assert (not (= either one)))\n"), ["unsat", "unsat"], (e, m))

    def test_numbers(self):
        """The two functions that the compiled loops are compared with, on the same numbers"""
        for ty, k in (("float", 12), ("double", 27)):
            x = 1 + 2.0 ** -k
            self.assertEqual((once_rounded(ty)(x, x, -1.0), twice_rounded(ty)(x, x, -1.0)), (2.0 ** (1 - k) + 2.0 ** (-2 * k), 2.0 ** (1 - k)))


class Survey(unittest.TestCase):
    def test_the_same_turn_as_fma(self):
        _, mine, no, _, _ = look("fmuladd", module())
        _, theirs, other, _, _ = look("fma", module(op="fma"))
        self.assertEqual((set(mine), no), (set(LOOPS), {}))
        self.assertEqual((set(theirs), other), (set(LOOPS), {}))
        for name in LOOPS:
            self.assertEqual(mine[name][0]["turn"], theirs[name][0]["turn"], name)
            self.assertIn('"op":"fma"', mine[name][1]["text"].replace(" ", ""))
            self.assertNotIn("fmuladd", mine[name][1]["text"])
            self.assertTrue(T.lanes_in(mine[name][1]), mine[name][1]["blocks"])

    def test_a_sum_and_a_product_are_not_fused(self):
        """Without fmuladd or fma in the program there is none in the turn"""
        text = module()
        for w, ty in ((32, "float"), (64, "double")):
            text = re.sub(rf"%(\w+) = call {ty} @llvm\.fmuladd\.f{w}\({ty} (\S+), {ty} (\S+), {ty} (\S+)\)", rf"%\1.p = fmul {ty} \2, \3\n  %\1 = fadd {ty} %\1.p, \4", text)
        _, mine, no, _, _ = look("apart", text)
        self.assertEqual((set(mine), no), (set(LOOPS), {}))
        for name, (_, turn) in mine.items():
            ops = {n["op"] for n in turns.Turn(turn["text"]).nodes}
            self.assertTrue({"fadd", "fmul"} <= ops and "fma" not in ops, (name, ops))

    def test_without_fma(self):
        """The code generator rounds twice there. With one rounding in the lanes, the first turns of a loop would calculate something else than the last ones."""
        _, mine, no, _, _ = look("no_fma", module(NO_FMA))
        self.assertEqual((mine, set(no)), ({}, set(LOOPS)))
        self.assertEqual({x for x in no.values()}, {"a call of llvm.fmuladd, and a processor without FMA"})

    def test_a_function_that_is_called(self):
        """It is a function of its own, and may be compiled for another processor"""
        for name, mine, callee, fine in (("calls", V3, V3, True), ("callee_without", V3, NO_FMA, False), ("caller_without", NO_FMA, V3, False)):
            _, some, no, _, _ = look(name, module(mine, callee, called=True))
            self.assertEqual("calls32" in some, fine, (name, no))
            if not fine:
                self.assertRegex(no["calls32"], "without FMA|another processor|call")

    def test_the_walker(self):
        _, _, _, mine, no = look("walker", for_walker())
        self.assertEqual((set(mine), no), ({"kept_fused"}, {}))
        _, _, _, theirs, _ = look("walker_fma", for_walker(op="fma"))
        self.assertEqual(mine["kept_fused"][0]["turn"], theirs["kept_fused"][0]["turn"])
        self.assertIn("fma", {n["op"] for n in json.loads(mine["kept_fused"][1]["text"])["nodes"]})
        for op in ("fmuladd", "fma"):  # each lane of a fma would be a call of a library
            _, _, _, mine, no = look(f"walker_no_fma_{op}", for_walker(NO_FMA, op))
            self.assertEqual((mine, no), ({}, {"kept_fused": f"a call of llvm.{op}, and a processor without FMA"}))


# -- proofs -------------------------------------------------------------------------------------------------------------------

def chosen(x, op="fma"):
    """A contract that says which of the results of fmuladd it means. "fma": one rounding, which is what the code generator makes of it with FMA. LLVM allows it, so whoever does
    what this contract says does what the program says. This is all that `planner.Loop.real` would have to add: {"sqrt": "fsqrt", "fmuladd": "fma"}."""
    if isinstance(x, list):
        return [chosen(y, op) for y in x]
    if isinstance(x, dict):
        return {k: op if k == "op" and v == "fmuladd" else chosen(v, op) for k, v in x.items()}
    return x


PLANNER = """import json, sys
from pathlib import Path
sys.path.insert(0, {tools!r})
from evis_opt import _context
from pare_opt_x86_ext import machine, planner, proofs, walker_planner
d, how = Path(sys.argv[1]), sys.argv[2]
machine.OUT = d / how / "kept"  # an empty folder, here and in each process that proves: what this worktree has proved before is not looked at


def turn_of(job):
    from test_evis_vec_fmuladd import chosen
    return planner.one_turn((job[0] if how == "shipped" else chosen(job[0], how), *job[1:]))


def walker_turn_of(job, before=walker_planner.one_turn):
    from test_evis_vec_fmuladd import chosen
    return before((job[0] if how == "shipped" else chosen(job[0], how), *job[1:]))


if __name__ == "__main__":
    with _context.environment(EVIS_FRESH_PROOFS="1", EVIS_PROOF_CACHE=str(d / how / "cache")):
        if sys.argv[3] == "walker":
            walker_planner.one_turn = walker_turn_of
            some, evidence, rows = walker_planner.make(d / "c", d / "s/vec", force="any")
            lines = walker_planner.entries(some)
        else:
            lines, evidence, rows = planner.make(d / "c", d / "s/vec", force="any", turn_of=turn_of)
    (d / how / "said.json").write_text(json.dumps([lines, evidence, rows]))
"""


@once
def planned(name, text, how, engine="lanes"):
    """(entries, their proofs, a row for each loop, what the solvers have said: [(Bitwuzla, Z3)]). `how`: "shipped" for the planner as it is, else what fmuladd stands for"""
    d = look(name, text)[0]
    (d / how).mkdir()
    (d / how / "plan.py").write_text(PLANNER.format(tools=str(TOOLS)))
    T.run([sys.executable, "-B", d / how / "plan.py", d, how, engine], {k: os.environ[k] for k in ("EVIS_WORKERS", "EVIS_SLOT_TICKET", "EVIS_SLOT_DIR") if k in os.environ})
    lines, evidence, rows = json.loads((d / how / "said.json").read_text())
    said = []
    for file in (d / how / "cache").rglob(smt_cache.FILE):
        with contextlib.closing(sqlite3.connect(file)) as db:
            said += db.execute("SELECT bz_res, z3_res FROM smt").fetchall()
    return lines, evidence, {r["function"]: r for r in rows}, said


class Solved(unittest.TestCase):
    def by_both(self, rows, evidence, said, least):
        """Nothing is planned that not both solvers have proved, now"""
        for proof in evidence.values():
            self.assertTrue(proof["proofs"] and all(p["proved"] is True and not p["why"] for p in proof["proofs"]), proof["proofs"])
            self.assertGreater(proof["turn_proof"]["goals"], 0)
        self.assertLessEqual(set(said), {("unsat", "unsat"), ("sat", "sat")})  # `sat` only where a proof asks which way a branch goes
        self.assertGreaterEqual(said.count(("unsat", "unsat")), least)


class Planned(Solved):
    """As it is shipped"""

    def test_nothing_without_a_proof(self):
        for name, text, engine, loops in (("fmuladd", module(), "lanes", set(LOOPS)), ("walker", for_walker(), "walker", {"kept_fused"})):
            lines, evidence, rows, said = planned(name, text, "shipped", engine)
            taken = {e["function"] for e in lines}
            self.assertEqual(set(rows), loops)
            self.assertEqual(taken, {f for f, r in rows.items() if not r["why"]})
            self.by_both(rows, evidence, said, 0)
            print(f"\n  {engine}: the shipped planner takes {len(taken)} of {len(loops)} loops with fmuladd; " + "; ".join(sorted({r["why"] for r in rows.values() if r["why"]})), file=sys.stderr)

    def test_fma_is_proved(self):
        """The same loops written with fma, so that it is known what the planner says no to"""
        lines, evidence, rows, said = planned("fma", module(op="fma"), "shipped")
        self.assertEqual({f: r["why"] for f, r in rows.items()}, dict.fromkeys(LOOPS, ""))
        self.by_both(rows, evidence, said, 1)


SPECIAL = [0.0, -0.0, 1.0, -1.0, math.inf, -math.inf, math.nan]


class Proved(Solved):
    """With `chosen`"""

    def test_machine_code(self):
        lines, evidence, rows, said = planned("fmuladd", module(), "fma")
        self.assertEqual({f: r["why"] for f, r in rows.items()}, dict.fromkeys(LOOPS, ""))
        self.by_both(rows, evidence, said, 1)
        print(f"\n  {len(lines)} loops, {sum(len(e['proofs']) for e in evidence.values())} proofs, {said.count(('unsat', 'unsat'))} questions with `unsat` from both solvers", file=sys.stderr)

    def test_compiled_loops(self):
        """The proved plan is carried out. The lanes have a fused product and no other, and the results are those of LLVM's code and of exact numbers that are rounded once"""
        lines = planned("fmuladd", module(), "fma")[0]
        d, plan = look("fmuladd", module())[0], fresh("run") / "plan.json"
        some = [T.entry(e["function"], e["ir"], e["header"], "vec_lanes", e["hook"], lanes=e["lanes"], turn_sha256=e["turn"]) for e in lines]
        plan_schema.write_plan(plan, plan_schema.build_plan({"stage2_lowering": some}, kernels.evis_digest(), "0" * 64))
        T.llvm("opt", f"-load-pass-plugin={evis()}", "-passes=evis-lower,verify", d / "in.ll", "-o", plan.with_name("fast.bc"), env={"EVIS_PLAN": plan, "EVIS_LOG": plan.with_name("log")})
        self.assertEqual({k: [x[1:] for x in v] for k, v in T.log(plan.with_name("log")).items()}, dict.fromkeys(LOOPS, [("lowered", "")]))
        T.llvm("opt", "-passes=verify", d / "in.ll", "-o", plan.with_name("plain.bc"))
        slow, fast = T.library(plan.with_name("plain.bc")), T.library(plan.with_name("fast.bc"))
        for so, wide in ((slow, False), (fast, True)):
            code = T.run(["objdump", "-d", "--no-show-raw-insn", "-Mintel", so]).stdout
            for name in LOOPS:
                mine = re.search(rf"^\w+ <{name}>:.*?(?=^\w+ <|\Z)", code, re.M | re.S)[0]
                self.assertRegex(mine, r"vfn?m(add|sub)\d+s[sd]", name)  # the loop itself: LLVM rounds once too
                self.assertEqual(bool(re.search(r"vfn?m(add|sub)\d+p[sd]\s+[xy]mm", mine)), wide, name)
                self.assertNotRegex(mine, r"vmul[ps][sd]|vaddp[sd]", name)
        self.same(ctypes.CDLL(str(slow)), ctypes.CDLL(str(fast)))

    def same(self, slow, fast):
        rng, differ, calls = random.Random(11), 0, 0
        for name, (ty, _, formula) in LOOPS.items():
            c, cut = (ctypes.c_float, single) if ty == "float" else (ctypes.c_double, float)
            for n, kind in itertools.product((1, 7, 15, 16, 17, 31, 33, 64, 65, 100, 257), ("near", "any", "special")):
                near = lambda: cut(rng.choice((1, -1)) * (1 + rng.randrange(1 << 12) * 2.0 ** (-23 if ty == "float" else -52)))  # noqa: B023, E731  products of these need all bits
                some = {"near": near, "any": lambda: cut(rng.uniform(-1, 1) * 2.0 ** rng.randrange(-30, 30)), "special": lambda: rng.choice([*SPECIAL, near(), near()])}[kind]  # noqa: B023
                src, dst, a, b = [some() for _ in range(n)], [some() for _ in range(n)], near(), near()
                if name.startswith(("stops", "horner")) and kind != "special":  # so that the loop gets somewhere: all is positive but the last ones
                    src, a, b = [abs(x) for x in src], abs(a), abs(b)
                    src[-1] = -src[-1] * 4
                got = []
                for lib in (slow, fast):
                    f = getattr(lib, name)
                    f.restype, f.argtypes = ctypes.c_uint64, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, c, c]
                    s, t = (c * n)(*src), (c * n)(*dst)
                    end = f(ctypes.byref(s), ctypes.byref(t), n, a, b)
                    got.append((end, [None if x != x else bits(x, ty) for x in t]))
                self.assertEqual(got[0], got[1], (name, n, kind))
                calls += 1
                if kind == "near":
                    for x, y, z in list(zip(src, dst, got[1][1]))[:got[1][0]]:
                        self.assertEqual(z, bits(cut(formula(once_rounded(ty), x, y, a, b)), ty), (name, x, y, a, b))
                        differ += z != bits(cut(formula(twice_rounded(ty), x, y, a, b)), ty)
        self.assertGreater(differ, 500)  # two roundings would have been noticed
        print(f"\n  {calls} calls with the same bits, {differ} elements where two roundings give another number", file=sys.stderr)

    def test_the_walker(self):
        lines, evidence, rows, said = planned("walker", for_walker(), "fma", "walker")
        self.assertEqual({f: r["why"] for f, r in rows.items()}, {"kept_fused": ""})
        self.by_both(rows, evidence, said, 1)
        d, out = look("walker", for_walker())[0], fresh("run_walker")
        plan_schema.write_plan(out / "plan.json", plan_schema.build_plan({"stage2_lowering": lines}, kernels.evis_digest(), "0" * 64))
        T.llvm("opt", f"-load-pass-plugin={evis()}", "-passes=evis-lower,verify", d / "in.ll", "-S", "-o", out / "fast.ll", env={"EVIS_PLAN": out / "plan.json", "EVIS_LOG": out / "log"})
        self.assertEqual({k: v[0][1:] for k, v in T.log(out / "log").items()}, {"kept_fused": ("lowered", "")})
        self.assertRegex((out / "fast.ll").read_text(), r"@llvm\.fma\.v\d+f32")
        slow, fast = W.library(out, "plain", (d / "in.ll").read_text()), W.library(out, "fast", (out / "fast.ll").read_text())
        rng = random.Random(3)
        for n in (*range(1, 70, 4), 100, 257, 1000, 4096):
            data = (ctypes.c_float * n)(*(single(rng.uniform(-3, 1)) if rng.random() < .9 else -1.0 for _ in range(n)))
            got = []
            for lib in (slow, fast):
                to = (ctypes.c_float * (n + 8))(*([7.0] * (n + 8)))
                lib.kept_fused.restype, lib.kept_fused.argtypes = ctypes.c_uint64, [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_float, ctypes.c_uint64, ctypes.c_void_p]
                r = lib.kept_fused(ctypes.byref(data), n, 1 + 2 ** -23, 0, ctypes.byref(to))
                got.append((r, bytes(to), bytes((ctypes.c_uint64 * 2).in_dll(lib, "seen"))))
            self.assertEqual(got[0], got[1], n)


class Refused(Solved):
    def test_two_roundings(self):
        """If the contract meant a product and then a sum, the fused lanes would be wrong, and the planner has to notice"""
        d, loops = look("fmuladd", module())[:2]
        apart = look("apart_contract", re.sub(r"%v = call float @llvm\.fmuladd\.f32\(float %a, float %x, float %y\)", "%pr = fmul float %a, %x\n  %v = fadd float %pr, %y", module()))[0]
        from pare_contract import schema
        from pare_opt_x86_ext import planner
        contract = lambda where: next(c for c in schema.load(where / "c", check=False).contracts if c["kind"] == "loop" and c["metadata"]["function"] == "axpy32")  # noqa: E731
        x, turn = loops["axpy32"]
        self.assertEqual({n["op"] for n in contract(d)["body"]["nodes"]} & {"fma", "fmuladd", "fadd", "fmul"}, {"fmuladd"})
        self.assertEqual({n["op"] for n in contract(apart)["body"]["nodes"]} & {"fma", "fmuladd", "fadd", "fmul"}, {"fadd", "fmul"})
        self.assertTrue(planner.check(chosen(contract(d)), x["about"], turn["text"])[0])
        got, why = planner.check(contract(apart), x["about"], turn["text"])
        self.assertIsNone(got)
        self.assertEqual(why, "a turn writes something else")


if __name__ == "__main__":
    unittest.main(verbosity=2)
