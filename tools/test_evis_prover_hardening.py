#!/usr/bin/env python3
"""What the four provers of Engine A (coldexit, dynout, reduce, walker) and the parsers of Engine B do with input that nobody had in mind when they were written: blocks that call
something, contracts without a field, formulas that are too deep, sets without a byte. Each has to end in a refusal that has a reason. An exception ends the plan for all other loops.

    python3 tools/evis_slot.py --slots 2 -- python3 -B tools/test_evis_prover_hardening.py [Class ...]

Halves that can run side by side: "Signatures Keys Sets Prices Parsers" and "Calls Refused Distances".
"""
import ast
import builtins
import copy
import functools
import importlib
import inspect
import itertools
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import types
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import test_evis_subset_scan as S  # noqa: E402  how `opt` runs with the library
import test_evis_vec_coldexit as C  # noqa: E402  loops for each prover, and what both solvers say to a question
import test_evis_vec_dynout as D  # noqa: E402
import test_evis_vec_reduce as R  # noqa: E402
import test_evis_walker_proofs as W  # noqa: E402
from pare_contract import region as regions, schema, verify  # noqa: E402
from pare_opt_parsers import kernels, state_skip, subset_scan  # noqa: E402
from pare_opt_x86 import byte_class  # noqa: E402
from pare_opt_x86.planner import No  # noqa: E402
from pare_opt_x86_ext import coldexit_planner, coldexit_proofs, dynout_isa, dynout_planner, dynout_proofs, machine, planner, proofs, reduce_planner, reduce_proofs, walker_proofs  # noqa: E402
from pare_x86_core import solver  # noqa: E402

I, z, bv, once = machine.I, solver.z, solver.bv, functools.lru_cache(None)
PROVERS = (coldexit_proofs, dynout_proofs, reduce_proofs, walker_proofs)
OWNED = (*PROVERS, state_skip, subset_scan, kernels)
PROVED, SPOILED = C.PROVED, C.SPOILED
EVERY = frozenset(range(256))
WORK = ROOT / f"target/hardening-test/{os.getpid()}"
count = itertools.count()


def setUpModule():
    WORK.mkdir(parents=True, exist_ok=True)
    C.WORK, D.WORK, R.WORK, S.WORK = (WORK / x for x in ("coldexit", "dynout", "reduce", "subset"))


def tearDownModule():
    shutil.rmtree(WORK, ignore_errors=True)


def tree(module):
    return ast.parse(Path(module.__file__).read_text(encoding="utf-8"))


# -- calls from one file into another ------------------------------------------------------------------------------------------------

class Audit:
    """Every call in a file whose function is known without running anything, against the signature that this function has now"""

    def __init__(self, module, source=None):
        self.module, self.seen, self.wrong = module, 0, []
        self.walk(tree(module) if source is None else ast.parse(source), frozenset(), None)

    def resolve(self, node, hidden):
        """(what a dotted name stands for: "yes", "no idea" or "missing", the object)"""
        if isinstance(node, ast.Name):
            if node.id in hidden:
                return "no idea", None
            for place in (vars(self.module), vars(builtins)):
                if node.id in place:
                    return "yes", place[node.id]
            return "missing", node.id
        if isinstance(node, ast.Attribute):
            known, base = self.resolve(node.value, hidden)
            if known != "yes" or not isinstance(base, (types.ModuleType, type)):
                return ("missing", base) if known == "missing" else ("no idea", None)
            return ("yes", getattr(base, node.attr)) if hasattr(base, node.attr) else ("missing", ast.unparse(node))
        return "no idea", None

    def method(self, f, cls):
        """(the method, whether `self` comes in front) for self.f(..) and super().f(..)"""
        if cls is None or not isinstance(f, ast.Attribute):
            return None
        if isinstance(f.value, ast.Name) and f.value.id == "self" and hasattr(cls, f.attr):
            return getattr(cls, f.attr), not isinstance(inspect.getattr_static(cls, f.attr), staticmethod)
        if isinstance(f.value, ast.Call) and isinstance(f.value.func, ast.Name) and f.value.func.id == "super" and hasattr(super(cls, cls), f.attr):
            return getattr(super(cls, cls), f.attr), True
        return None

    def walk(self, node, hidden, cls):
        if isinstance(node, (ast.FunctionDef, ast.Lambda)):  # what it binds hides the names of the module
            a = node.args
            bound = {x.arg for x in (*a.posonlyargs, *a.args, *a.kwonlyargs, *filter(None, (a.vararg, a.kwarg)))}
            bound |= {x.id for x in ast.walk(node) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)} | {x.name for x in ast.walk(node) if isinstance(x, (ast.FunctionDef, ast.ClassDef, ast.ExceptHandler)) and x is not node}
            bound |= {(x.asname or x.name).split(".")[0] for y in ast.walk(node) if isinstance(y, (ast.Import, ast.ImportFrom)) for x in y.names}
            hidden = hidden | bound
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            hidden = hidden | {x.id for x in ast.walk(node) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)}
        elif isinstance(node, ast.ClassDef):
            cls = getattr(self.module if cls is None else cls, node.name, None)
        elif isinstance(node, ast.Attribute):
            known, what = self.resolve(node, hidden)
            if known == "missing":
                self.wrong.append((node.lineno, f"nothing is called {what}"))
        elif isinstance(node, ast.Call):
            self.call(node, hidden, cls)
        for child in ast.iter_child_nodes(node):
            self.walk(child, hidden, cls)

    def call(self, node, hidden, cls):
        known, target = self.resolve(node.func, hidden)
        me = 0
        if known != "yes" and (found := self.method(node.func, cls)):
            known, (target, me) = "yes", found
        if known != "yes" or not callable(target):
            return
        try:
            signature = inspect.signature(target)
        except (ValueError, TypeError):  # written in C, and does not say
            return
        self.seen += 1
        some = [None] * (int(me) + sum(not isinstance(x, ast.Starred) for x in node.args))
        stars = any(isinstance(x, ast.Starred) for x in node.args) or any(k.arg is None for k in node.keywords)
        try:
            (signature.bind_partial if stars else signature.bind)(*some, **{k.arg: None for k in node.keywords if k.arg})
        except TypeError as e:
            self.wrong.append((node.lineno, f"{ast.unparse(node)[:100]}: {e}"))


class Signatures(unittest.TestCase):
    def test_every_call_fits(self):
        for m in OWNED:
            with self.subTest(module=m.__name__):
                a = Audit(m)
                self.assertEqual(a.wrong, [])
                self.assertGreaterEqual(a.seen, 15 if m is kernels else 20)

    def test_the_audit_finds_what_it_is_for(self):
        for source, what in (("def f():\n    return machine.compiled()\n", "missing a required argument"), ("def f(x):\n    return proofs.remembered(x, x, x, x, x, x, x)\n", "too many positional"),
                             ("def f():\n    return proofs.solve_it(1)\n", "nothing is called proofs.solve_it"), ("def f(proofs):\n    return proofs.solve_it(1)\n", None),
                             ("def f(x):\n    return proofs.known(x, x, file=x)\n", "file"), ("def f(x):\n    return proofs.known(*x)\n", None)):
            with self.subTest(source=source):
                wrong = Audit(coldexit_proofs, source).wrong
                self.assertEqual(len(wrong), what is not None, wrong)
                self.assertIn(what or "", wrong[0][1] if wrong else "")

    def test_no_default_that_can_change(self):
        """Neither one that a call could change for the next one, nor one that `machine.functions_of` cannot describe: it takes a new random text for that at each look"""
        plain = (ast.Constant, ast.Tuple, ast.Name, ast.Attribute, ast.UnaryOp, ast.BinOp, ast.Lambda)
        for m in OWNED:
            for f in ast.walk(tree(m)):
                if isinstance(f, (ast.FunctionDef, ast.Lambda)):
                    for d in (*f.args.defaults, *filter(None, f.args.kw_defaults)):
                        frozen = isinstance(d, ast.Call) and ast.unparse(d.func) in ("tuple", "frozenset")
                        self.assertTrue(frozen or isinstance(d, plain), f"{m.__name__}:{d.lineno}: {ast.unparse(d)}")
                        if isinstance(d, ast.Name):
                            self.assertNotIsInstance(getattr(m, d.id, None), (dict, list, set, range), f"{m.__name__}:{d.lineno}")

    def test_every_linker_lets_unknown_names_pass(self):
        """`ld` gives up at a call of `memset` otherwise, and that ends the plan for all loops of the module"""
        for m in PROVERS:
            for call in (x for x in ast.walk(tree(m)) if isinstance(x, ast.Call) and any(isinstance(a, ast.Constant) and a.value in ("ld", "lld", "ld.lld") for a in x.args[:1])):
                self.assertIn("--unresolved-symbols=ignore-all", [a.value for a in call.args if isinstance(a, ast.Constant)], f"{m.__name__}:{call.lineno}")


# -- blocks that call something ------------------------------------------------------------------------------------------------------

BLOCK = C.HEAD + """declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare i32 @elsewhere(ptr)
define i32 @%s(ptr %%0, ptr %%1, ptr %%2) nounwind "target-cpu"="x86-64-v3" {
  %s
}
"""
CALLS = {"memset": "call void @llvm.memset.p0.i64(ptr %1, i8 0, i64 4096, i1 false)\n  ret i32 0", "memcpy": "call void @llvm.memcpy.p0.p0.i64(ptr %1, ptr %2, i64 4096, i1 false)\n  ret i32 0",
         "a function": "%r = call i32 @elsewhere(ptr %1)\n  %s = add i32 %r, 1\n  ret i32 %s", "a function, at the end": "%r = tail call i32 @elsewhere(ptr %1)\n  ret i32 %r"}
NAMES = {coldexit_proofs: "pare_coldexit_0a_8", dynout_proofs: "pare_dynout_x_8", reduce_proofs: "pare_ext_x_8", walker_proofs: "pare_walker_0a_8"}


@once
def calling():
    """{(prover, what is called): machine code}"""
    out = {}
    for (m, name), (what, body) in itertools.product(NAMES.items(), CALLS.items()):
        path = WORK / f"call{next(count)}.ll"
        path.write_text(BLOCK % (name, body) + f"; {os.getpid()}\n")  # a text that no earlier run has left compiled
        out[m, what] = m.compiled(path)[name]
    return out


def states(code, name):
    """All ways through a block with three pointers, or an exception"""
    a, b, c = z.BitVecs("a b c", 64)
    p = I.Bounded(I.Program(code), name, dict(zip(proofs.ARGS, (a, b, c))), [I.Region("a", a, 64), I.Region("b", b, 4096, writable=True), I.Region("c", c, 64)])
    p.start.env.regions["stack"] = I.Region("stack", p.entry[machine.X.RSP] - bv(1016), 1016, writable=True, align=16, unset=lambda d: True)
    return list(p.paths())


class Calls(unittest.TestCase):
    """LLVM makes a call of `memset` or `memcpy` of a block that writes enough bytes of one value, or moves them. Nobody knows what it does, so it is refused, by the prover and not by `ld`."""

    def test_the_linker_takes_them_and_the_model_does_not(self):
        for (m, what), code in calling().items():
            with self.subTest(prover=m.__name__, calls=what):
                self.assertGreater(len(code), 4)
                with self.assertRaisesRegex(solver.Reject, "CALL|does not reach a cut-point"):
                    states(code, NAMES[m])

    def test_one_function_at_a_time(self):
        """`assembled` for a module where only one block of two calls something: the other one has its code as before"""
        both = BLOCK % ("pare_dynout_x_8", CALLS["memset"]) + f'define i32 @pare_dynout_y_8(ptr %0, ptr %1, ptr %2) nounwind {{\n  store i32 7, ptr %1\n  ret i32 0\n}}\n; {os.getpid()}\n'
        got = dynout_proofs.assembled(both.encode(), ["pare_dynout_x_8", "pare_dynout_y_8"])
        (state,) = states(got["pare_dynout_y_8"], "pare_dynout_y_8")
        self.assertEqual(z.simplify(state.env.read("b", 0, 4)).as_long(), 7)
        self.assertRaises(solver.Reject, states, got["pare_dynout_x_8"], "pare_dynout_x_8")

    def test_the_price_of_a_call(self):
        """`coldexit_planner` asks for the price before it asks for the proof, and has no handler around it"""
        for (_, what), code in calling().items():
            (path,) = coldexit_proofs.paths(code)
            self.assertGreaterEqual(len(path), coldexit_proofs.CALLED, what)

    def test_no_price_is_too_high_to_say(self):
        """Many calls in one block, each behind a branch of its own. That would be 4096 paths, and a path ends at its first call."""
        steps = "".join(f"  %m{k} = and i64 %x, {1 << k}\n  %c{k} = icmp eq i64 %m{k}, 0\n  br i1 %c{k}, label %y{k}, label %b{k + 1}\ny{k}:\n  %p{k} = getelementptr i8, ptr %1, i64 {k}\n  %r{k} = call i32 @elsewhere(ptr %p{k})\n  br label %b{k + 1}\nb{k + 1}:\n" for k in range(12))
        path = WORK / "many.ll"
        path.write_text(BLOCK % (NAMES[coldexit_proofs], "%x = load i64, ptr %0\n" + steps + "  ret i32 0"))
        some = coldexit_proofs.paths(coldexit_proofs.compiled(path)[NAMES[coldexit_proofs]])
        self.assertEqual(len(some), 13)
        self.assertGreaterEqual(max(map(len, some)), coldexit_proofs.CALLED)

    def test_a_loop_that_becomes_a_call(self):
        """64 zero bytes and 64 moved ones for each turn, with a check that panics: with 32 lanes that is `memset` and `memcpy`. It ended the plan for the whole module."""
        def body(name, n, value, load):
            text = "  %c = icmp uge i64 %i, %sn\n" + C.leave("%c", "bad", 3)
            for j in range(n):
                text += f"  %s{j}.at = getelementptr inbounds [{n} x i64], ptr %s, i64 %i, i64 {j}\n  %x{j} = load i64, ptr %s{j}.at, align 8, !noundef !0\n" * load
            for j in range(n):
                text += f"  %d{j}.at = getelementptr inbounds [{n} x i64], ptr %d, i64 %i, i64 {j}\n  store i64 {value.format(j)}, ptr %d{j}.at, align 8\n"
            return C.filled(name, C.TWO + ", i64 noundef %sn", text)
        found, rows, _ = C.planned("calls", C.module(body("zero8", 8, "0", False), body("move8", 8, "%x{}", True), C.ADD8), None)
        self.assertEqual({r["function"] for r in rows}, {"zero8", "move8", "add8"})
        self.assertIn("add8", {c.function for c in found})
        for r in rows:
            self.assertNotIn("CalledProcessError", str(r["why"]))


# -- names of answers ----------------------------------------------------------------------------------------------------------------

DIGESTS = """import hashlib, sys
sys.path.insert(0, {tools!r})
from pare_contract import region as regions, verify
from pare_opt_x86_ext import coldexit_proofs, dynout_proofs, machine, planner, proofs, reduce_proofs, walker_proofs
from pare_x86_core import solver
for m in (coldexit_proofs, dynout_proofs, reduce_proofs, walker_proofs, planner, proofs, solver, verify, regions):
    print(m.__name__, hashlib.sha256(repr(machine.functions_of(m)).encode()).hexdigest())
print("rules", machine.rules_digest())
"""


@once
def turned(what):
    """(contract, about, text of the turn, a block with its entrance, IR of the functions that are read, machine code) of one loop for each prover"""
    T, gather, text = {"coldexit": (C, coldexit_planner.gather, lambda: C.module(C.ADD8)), "dynout": (D, dynout_planner.gather, lambda: D.module(D.compactions()["ask8"])),
                       "reduce": (R, reduce_planner.gather, lambda: R.module(R.plain("add", 32)))}[what]
    contracts, survey = T.look(f"hardening-{what}", text())
    found, x, turn, *rest = gather(contracts, survey if what == "coldexit" else survey.parent)[0]
    return found[0], x, turn, rest


class Keys(unittest.TestCase):
    """What an answer is remembered under names everything that it depends on, and is the same each time"""

    def test_the_same_at_every_look(self):
        """`functions_of` takes a random text for what it cannot describe. A key with one in it is never found again."""
        for m in PROVERS:
            a, b = machine.functions_of(m), machine.functions_of(m)
            self.assertEqual([n for (n, x), (_, y) in zip(a, b) if x != y], [], m.__name__)
            self.assertGreater(len(a), 10)

    def test_the_same_in_another_process(self):
        run = lambda seed: subprocess.run([sys.executable, "-B", "-c", DIGESTS.format(tools=str(TOOLS))], capture_output=True, text=True, check=True, env={**os.environ, "PYTHONHASHSEED": seed}).stdout  # noqa: E731
        first = run("1")
        self.assertEqual(len(first.splitlines()), 10)
        self.assertEqual(run("2"), first)

    def names(self):
        """{which question: the name of its answer} for each prover. Nothing is proved."""
        out = {}

        def seen(what, ask):
            keep = []
            with mock.patch.object(proofs, "reread", lambda path: keep.append(str(path)) or {"goals": 0, "proved": True, "name": ""}):
                ask()
            self.assertTrue(keep, what)
            out[what] = keep[0]
        for what, m in (("coldexit", coldexit_proofs), ("dynout", dynout_proofs), ("reduce", reduce_proofs)):
            c, x, turn, _ = turned(what)
            seen(f"{what} turn", lambda m=m, c=c, x=x, turn=turn: m.turn(c, x["about"], turn["text"]))
            spec = next(b for b in turn["blocks"] if isinstance(b, dict))
            if what == "coldexit":
                seen("coldexit entrance", lambda turn=turn, spec=spec: coldexit_proofs.entrance(turn["text"], spec["enter"], "body", spec["lanes"]))
                seen("coldexit order", lambda turn=turn: coldexit_proofs.order(turn["text"]))
                seen("coldexit block", lambda turn=turn, spec=spec: coldexit_proofs.block(turn["text"], spec, b"\xc3"))
            if what == "dynout":
                seen("dynout entrance", lambda turn=turn, spec=spec: dynout_proofs.entrance(turn["text"], spec["entrance"], "body"))
                seen("dynout wide copy", dynout_proofs.wide)
            if what == "reduce":
                seen("reduce block", lambda turn=turn, spec=spec: reduce_proofs.block(turn["text"], spec, b"\xc3"))
                seen("reduce laws", lambda: reduce_proofs.laws("add", 32))
                seen("reduce induction", lambda: reduce_proofs.induction("add", 32))
        memory = next(x for x in W.FIXTURE.values() if x["refused"] is None and any("cursor" not in o for o in x["turn"]["outs"]))
        seen("walker turn", lambda: walker_proofs.turn({"no": "contract"}, {}, "{}"))
        seen("walker order", lambda: walker_proofs.order(W.described(memory["turn"])[1]))
        return out

    def test_a_rule_that_changes_makes_every_answer_new(self):
        before, rules, which = self.names(), machine.X._EXEC, machine.M.VPADDD
        old = rules[which]
        with mock.patch.dict(rules, {which: lambda st, ins: old(st, ins)}):
            after = self.names()
        self.assertEqual({k for k in before if before[k] == after[k]}, set())
        self.assertEqual(self.names(), before)
        self.assertGreaterEqual(len(before), 13)

    def test_every_file_that_proves_is_in_the_key(self):
        """All files of this repository that the provers load: a change in one is another key, or it stands here with the reason why it is not"""
        code = f"""import sys
sys.path.insert(0, {str(TOOLS)!r})
from pare_opt_x86_ext import coldexit_proofs, dynout_proofs, planner, proofs, reduce_proofs, walker_proofs
from pathlib import Path
print(*sorted(str(Path(m.__file__).resolve()) for m in list(sys.modules.values()) if (getattr(m, "__file__", None) or "").startswith({str(TOOLS)!r})), sep="\\n")"""
        loaded = {Path(x) for x in subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True).stdout.split()}
        self.assertLessEqual({Path(m.__file__).resolve() for m in PROVERS}, loaded)
        named = {Path(f).resolve() for f in (*proofs.HERE, *planner.files(), *(TOOLS / "pare_x86_core").glob("*.py"))}
        rest = {str(f.relative_to(TOOLS)) for f in loaded - named if f.name != "__init__.py"}
        self.assertEqual({f for f in rest if not f.startswith("evis_cache/")} - self.APART, set())  # that folder keeps answers and gives none

    # `proofs` and `kernels` of the parsers and of the first package prove the wide copy, and `dynout_proofs.wide` names them. The others say how a refusal is written, which sets of bytes
    # there are, and how a plan for the parsers is made (`pare_opt_x86/planner.py` also pulls in `limbs_unrolled.py` and `limbs.py`).
    APART = {"pare_opt_parsers/kernels.py", "pare_opt_parsers/prefix_xor.py", "pare_opt_parsers/proofs.py", "pare_opt_parsers/state_skip.py", "pare_opt_x86/byte_class.py", "pare_opt_x86/kernels.py",
             "pare_opt_x86/limbs.py", "pare_opt_x86/limbs_unrolled.py", "pare_opt_x86/planner.py", "pare_opt_x86/proofs.py"}

    def test_the_wide_copy_names_the_parsers(self):
        """The one proof here that the parsers make: their files are in its key"""
        with mock.patch.object(proofs, "remembered", lambda name, subject, prove, files=proofs.HERE: files):
            files = {Path(f).name + "/" + Path(f).parent.name for f in dynout_proofs.wide()}
        self.assertLessEqual({"proofs.py/pare_opt_parsers", "proofs.py/pare_opt_x86", "dynout_proofs.py/pare_opt_x86_ext"}, files)

    def test_the_machine_code_is_kept_by_who_compiled_it(self):
        """The store of compiled blocks names the file that says how they are linked. Without it a block linked in the old way stays."""
        real = Path.read_bytes
        for m in PROVERS:
            path, places = WORK / f"kept-{next(count)}.ll", []
            path.write_text(BLOCK % (NAMES[m], "store i32 1, ptr %1\n  ret i32 0"))
            linked = dynout_proofs if m is walker_proofs else m  # the walker takes `assembled` from there
            for more in (b"", b"", b"# another line\n"):
                with mock.patch.object(machine, "OUT", WORK / "kept"), mock.patch.object(Path, "read_bytes", lambda self, linked=linked, more=more: real(self) + (more if str(self) == linked.__file__ else b"")):
                    m.compiled(path)
                places.append({f.name for f in (WORK / "kept/blocks").iterdir()})
            self.assertEqual([len(b - a) for a, b in zip(places, places[1:])], [0, 1], m.__name__)


# -- contracts and claims that are refused -------------------------------------------------------------------------------------------

def deeper(c, by):
    """The same contract, where the next value of the first carried value goes through `by` additions of zero"""
    c = copy.deepcopy(c)
    nodes, p = c["body"]["nodes"], c["body"]["phis"][0]
    w, at = nodes[p["next"]]["w"], p["next"]
    nodes.append({"op": "const", "w": w, "v": "0"})
    zero = len(nodes) - 1
    for _ in range(by):
        nodes.append({"op": "add", "w": w, "a": [at, zero]})
        at = len(nodes) - 1
    p["next"] = at
    p.pop("noundef", None)
    return c


class Refused(unittest.TestCase):
    CHECKS = {"coldexit": coldexit_proofs.check, "dynout": dynout_proofs.check, "reduce": reduce_proofs.check}

    def test_a_formula_that_is_too_deep(self):
        """It is refused, or proved, but it does not end the process with a RecursionError"""
        for what, check in self.CHECKS.items():
            c, x, turn, _ = turned(what)
            self.assertIsNone(check(c, x["about"], turn["text"])[1], what)
            facts, why, *_ = check(deeper(c, 1500), x["about"], turn["text"])
            self.assertEqual(facts is None, bool(why), what)
        facts, why, *_ = walker_proofs.check(deeper(turned("reduce")[0], 1500), {}, "{}")
        self.assertIsNone(facts)
        self.assertTrue(why)

    def test_a_reduction_over_poison(self):
        """A live-in with a range and without `noundef` is poison outside of the range. The other provers asked `planner.defined`, this one did not, and called it proved."""
        c, x, turn, _ = turned("reduce")
        bad = copy.deepcopy(c)
        e = next(e for e in bad["live_ins"] if e["kind"] == "argument" and e.get("noundef"))
        e.update(noundef=False, range=["0", "100"])
        with self.assertRaises(planner.No) as no:
            planner.defined(bad)
        facts, why, *_ = reduce_proofs.check(bad, x["about"], turn["text"])
        self.assertEqual((facts, why), (None, str(no.exception)))

    def test_contracts_without_something(self):
        """Any field of the contract, of its body or of the claim may be gone or be nothing. Then there is a reason and no proof, or the field had no part in it."""
        rng = random.Random(8)
        for what, check in self.CHECKS.items():
            c, x, turn, _ = turned(what)
            places = [(k,) for k in c] + [("body", k) for k in c["body"]] + [("metadata", k) for k in c["metadata"]]
            for path in rng.sample(places, 14):
                for value in ("gone", None, []):
                    bad = copy.deepcopy(c)
                    at = functools.reduce(lambda d, k: d[k], path[:-1], bad)
                    if value == "gone":
                        del at[path[-1]]
                    else:
                        at[path[-1]] = value
                    with self.subTest(prover=what, field=path, value=value), mock.patch.object(planner, "SECONDS", 10):
                        try:
                            facts, why, *_ = check(bad, x["about"], turn["text"])
                        except (TypeError, AttributeError) as e:  # the wrong type is a fault of who wrote it. The schema refuses it before anybody comes here
                            self.assertNotEqual(value, "gone", repr(e))
                            continue
                        self.assertTrue(facts is not None or why)


# -- distances -----------------------------------------------------------------------------------------------------------------------

class Distances(unittest.TestCase):
    """Whether two areas are apart is asked for the two distances between them. Byte by byte, with elements of three bytes, it took both solvers up to 38 s."""
    LIMIT = 5.0  # seconds for one question to both solvers, on a machine with others. It is 0.1 s alone

    def asked(self, queries, *kinds):
        """[(name, what both solvers say, seconds)] of the queries of these kinds"""
        out = []
        for name, q in queries:
            if name.split()[0].rstrip(",") in kinds:
                began = time.monotonic()
                out.append((name, C.answers([(name, q)]), time.monotonic() - began))
        return out

    def test_the_law(self):
        """[a, a + m) and [b, b + n) have no byte in common if b - a >= m and a - b >= n in 64 bits that wrap. And with one of the two alone they may have one."""
        a, b, m, n, o, p = z.BitVecs("a b m n o p", 64)
        meet = [z.ULT(o, m), z.ULT(p, n), a + o == b + p]
        self.assertEqual(C.answers([("law", z.And(z.UGE(b - a, m), z.UGE(a - b, n), *meet))]), PROVED)
        for one in (z.UGE(b - a, m), z.UGE(a - b, n)):
            self.assertEqual(C.answers([("half", z.And(one, *meet))]), SPOILED)

    def entrances(self, loops):
        contracts, survey = D.look("hardening-apart", D.module(*loops.values()))
        for found, x, turn, codes, enter, m in dynout_planner.gather(contracts, survey.parent):
            b = next((b for b in turn["blocks"] if isinstance(b, dict) and "entrance" in b), None)
            if b:
                yield x["function"], dynout_proofs.turn_of(turn["text"]), b["entrance"], enter[b["entrance"]["name"]], x["fresh"]

    def test_dynout_with_three_bytes_for_each_turn(self):
        small = "  %tt = trunc i64 %t to i8\n  %k = icmp ult i8 %x, %tt\n"
        kept = "  br i1 %k, label %yes, label %back\nyes:\n{put}  %c1 = add nuw i64 %c, 1\n  br label %back\nback:\n  %cn = phi i64 [ %c, %loop ], [ %c1, %yes ]".format(put=D.put(8, "%x"))
        three = "  %i3 = mul nuw i64 %i, 3\n" + D.element(8, at="%i3")
        loops = {"pick3": D.shape("pick3", D.CURSOR, three + small + kept, alias=""), "ask8": D.compactions()["ask8"], "ask32": D.compactions()["ask32"], "escape.ask": D.expansions()["escape.ask"]}
        seen = {}
        for name, t, spec, body, fresh in self.entrances(loops):
            got = self.asked(dynout_proofs.entrance_queries(t, spec, body, fresh), "intervals", "apart")
            self.assertEqual({x[1] for x in got}, {PROVED}, (name, got))
            self.assertLess(max(x[2] for x in got), self.LIMIT, (name, got))
            seen[name] = {x[0].split()[0] for x in got}, [s["stride"] for s in t.streams if s["ask"]]
            # without the question in front of the loop the areas may meet, and both solvers find how
            open_ = re.sub(r"icmp uge i64 %\d+, %\d+", "icmp uge i64 0, 0", body)
            self.assertNotEqual(open_, body)
            wrong = self.asked(dynout_proofs.entrance_queries(t, spec, open_, fresh), "apart")
            self.assertIn(SPOILED, [x[1] for x in wrong], name)
        self.assertEqual({k: v[0] for k, v in seen.items()}, {k: {"intervals", "apart"} for k in loops})
        self.assertIn(3, seen["pick3"][1])

    def test_a_table_beside_what_is_written(self):
        """Elements of three bytes are written, and entries of one to four bytes are read"""
        args = "ptr noundef %d, ptr noundef %s, ptr noundef %t, i64 noundef %tn"
        look = C.load("x", 32, "%s") + "  %j = zext i32 %x to i64\n  %c = icmp uge i64 %j, %tn\n" + C.leave("%c", "bad", 5, "%j")
        out3 = "  %i3 = mul nuw i64 %i, 3\n" + "".join(f"  %d{j} = add nuw i64 %i3, {j}\n  %v{j} = add i8 %y, {j * 9}\n" + C.store(f"%v{j}", 8, "%d", f"%d{j}") for j in range(3))
        one = C.filled("one3", args, look + C.load("y", 8, "%t", "%j") + out3)
        contracts, survey = C.look("hardening-beside", C.module(one, C.MAYALIAS))
        seen = set()
        for found, x, turn, codes, read, m in coldexit_planner.gather(contracts, survey):
            b = next(b for b in turn["blocks"] if isinstance(b, dict))
            t, spec = coldexit_proofs.Turn(turn["text"]), b["enter"]
            body = read[spec["name"]]
            got = self.asked(coldexit_proofs.entrance_queries(t, spec, body, b["lanes"]), "table", "place", "beside")
            self.assertEqual({x[1] for x in got}, {PROVED}, (x["function"], got))
            self.assertEqual({x[0].split()[0] for x in got}, {"table", "place", "beside"})
            self.assertLess(max(x[2] for x in got), self.LIMIT, (x["function"], got))
            open_ = re.sub(r"icmp uge i64 %\d+, %\d+", "icmp uge i64 0, 0", body)
            self.assertIn(SPOILED, [x[1] for x in self.asked(coldexit_proofs.entrance_queries(t, spec, open_, b["lanes"]), "beside")], x["function"])
            seen.add(x["function"])
        self.assertEqual(seen, {"one3", "mayalias"})

    def test_each_part_of_the_question_about_a_table(self):
        """`besides` with one number wrong: a table that is longer than was said, an area that is, and one distance that nobody looked at"""
        table, start, end, size = z.BitVecs("table start end size", 64)
        look = {"scale": 4, "bytes": 4}
        length = end * bv(4) + bv(4)
        small = [z.ULE(end, bv(1 << 20)), z.ULE(size, bv(1 << 40))]
        both = [z.UGE(table - start, size), z.UGE(start - table, length)]
        say = lambda near, look=look, size=size: {n.split()[0]: C.answers([(n, q)]) for n, q in coldexit_proofs.besides("x", look, table, end, start, size, near)}  # noqa: E731
        self.assertEqual(say(small + both), {"table": PROVED, "place": PROVED, "beside": PROVED})
        for near in (small + both[:1], small + both[1:], small):
            self.assertEqual(say(near), {"table": PROVED, "place": PROVED, "beside": SPOILED})
        self.assertEqual(say(small + both, {"scale": 4, "bytes": 8})["beside"], SPOILED)  # the last entry reaches further than what is asked for
        self.assertEqual(say(small + both, size=size + bv(1))["beside"], SPOILED)
        self.assertEqual(say(both)["table"], SPOILED)  # without a bound the length of the table wraps


# -- sets of bytes -------------------------------------------------------------------------------------------------------------------

def packed(idle):
    out = bytearray(32)
    for x in idle:
        out[x // 8] |= 1 << (x % 8)
    return bytes(out).hex()


def some_sets():
    """Each size that is special, and others"""
    rng = random.Random(5)
    yield from (frozenset([x]) for x in (0, 10, 127, 128, 255))
    yield from (EVERY - {x} for x in (0, 34, 127, 128, 255))
    yield from (frozenset(range(a, b)) for a, b in ((0, 128), (128, 256), (32, 127), (0, 2), (254, 256)))
    yield from (frozenset(rng.sample(range(256), n)) for n in (2, 3, 31, 32, 33, 128, 200, 252, 253, 254) for _ in range(12))


class Sets(unittest.TestCase):
    def test_every_size(self):
        for idle in some_sets():
            for choose in (kernels.tables, subset_scan.choose):
                name, rows = choose(idle)
                self.assertEqual(kernels.skipped(name, rows), idle)
                self.assertTrue(all(len(r) == 16 for r in rows))
                self.assertIn("vpmovmskb", kernels.run_text(name) + "vpmovmskb" * (name not in kernels.CLASSES))
            self.assertEqual(state_skip.members(packed(idle)), idle)

    def test_no_byte_and_every_byte(self):
        """There is nothing to look for. `ValueError` is what all callers take for a refusal."""
        for idle in ((), EVERY, set(), list(range(256))):
            for choose in (kernels.tables, subset_scan.choose, functools.partial(byte_class.choose, "x86")):
                self.assertRaises(ValueError, choose, idle)
            self.assertEqual([byte_class.rows(n, idle) for n in kernels.CLASSES if n in byte_class.ORDERS["parsers"]], [None] * sum(n in byte_class.ORDERS["parsers"] for n in kernels.CLASSES))

    def test_a_set_that_is_none(self):
        """Too short was a set without the last bytes, and too long an IndexError somewhere else"""
        for text in ("", "00", "ff" * 31, "ff" * 33, "zz" * 32, "f" * 63):
            self.assertRaises(ValueError, state_skip.members, text)

    def test_a_class_that_does_not_exist(self):
        self.assertRaises(ValueError, byte_class.rows, "eq9", {1, 2})
        self.assertRaises(KeyError, kernels.run_text, "eq9")


class Prices(unittest.TestCase):
    def test_the_order_of_candidates(self):
        """`cost` is asked for all candidates of a loop before any of them is looked at. A set that is wrong comes last, and `plan_loop` says what is wrong with it."""
        def candidate(idle, **more):
            return {"set": packed(idle), "bytes": len(idle), "tables": [], "fold": True, "asks": [], "ways": "1", "loads": "b:0", **more}
        good, none, every = candidate(range(32, 127)), candidate(()), candidate(EVERY)
        lies = [candidate((), bytes=95), candidate(EVERY, bytes=200), {**good, "set": "ff"}, {**good, "set": "no"}, {**good, "bytes": 0}]
        for x in (good, none, every, *lies):
            place, _ = state_skip.cost(x)
            self.assertGreaterEqual(place, 0)
        for x in (none, every, *lies[:4]):
            self.assertGreater(state_skip.cost(x), state_skip.cost(good))
        for x in lies[:4]:
            self.assertEqual(state_skip.best([x, good])[0]["set"], max((x, good), key=lambda y: (y["bytes"], y is good))["set"])
        self.assertEqual(state_skip.best([]), [])
        self.assertEqual(state_skip.best([none, every]), [])
        run_time = candidate(EVERY, tables=["b:1"], fold=False)
        self.assertEqual(state_skip.best([run_time]), [run_time])

    def test_many_states(self):
        """A machine with thousands of states has as many candidates. Three at most are planned, and the choice takes no time to speak of."""
        rng = random.Random(3)
        some = [{"set": packed(s), "bytes": len(s), "tables": [], "fold": True, "asks": [[0, "eq", str(k)]], "ways": str(k), "loads": "b:0"} for k in range(4000) for s in (set(rng.sample(range(256), rng.randrange(1, 255))),)]
        began = time.monotonic()
        got = state_skip.best(some)
        self.assertLess(time.monotonic() - began, 20)
        self.assertEqual(len(got), 3)
        self.assertEqual([x["bytes"] for x in got], [254] * 3)

    def test_the_price_of_a_search(self):
        """`bounds`: counters that can end the loop. None is as cheap as one, and not cheaper than nothing."""
        name, rows = subset_scan.choose(EVERY - {10})
        none, one, two = (subset_scan.price(name, rows, "none", 1.0, 16, 0, bounds, 4).short_exit_uops for bounds in (0, 1, 2))
        self.assertEqual((none, one, two), (subset_scan.SHORT, subset_scan.SHORT, subset_scan.SHORT + subset_scan.SHORT_MORE))


# -- loops of the parsers -----------------------------------------------------------------------------------------------------------

RUST = """
#[no_mangle] pub fn five(s: &[u8], out: &mut [u32; 5]) { let mut st = 0u8; for &b in s { st = match (st, b) { (0, b'<') => 1, (1, b'"') => 2, (1, b'\\'') => 3, (1, b'>') => 0, (2, b'"') => 1, (3, b'\\'') => 1, (x, _) => x }; out[(st % 5) as usize] += 1; } }
#[no_mangle] pub fn quoted(s: &[u8]) -> usize { let (mut inside, mut n) = (false, 0usize); for &b in s { if b == b'"' { inside = !inside; } else if b == b',' && !inside { n += 1; } } n }
#[no_mangle] pub fn plain(s: &[u8]) -> usize { let mut n = 0; for &b in s { if b == b'\\n' || b == b';' { n += 1; } } n }
#[no_mangle] pub fn until(s: &[u8]) -> usize { let mut i = 0; while i < s.len() && s[i] != b'"' && s[i] != b'\\\\' { i += 1; } i }
"""


@once
def parsed():
    """(contracts, survey) of a few loops, as the library writes them in a compilation"""
    S.evis()
    with mock.patch.object(S, "RUST", RUST):
        d = S.look("hardening", S.rust.__wrapped__())
    return d / "contracts", d / "survey"


@once
def jobs():
    """What `state_skip.make` gives to `plan_loop`, and `subset_scan.make` to `one_turn`"""
    contracts, survey = parsed()
    runs, turns = [], []
    with mock.patch.object(state_skip.census, "in_processes", lambda f, some, *a: [runs.extend(x[1] for x in some)] and []):
        state_skip.make(contracts, survey / "parsers")
    turns = [(c, row) for c, row, _ in subset_scan.gather(contracts, survey)[0]]
    return runs, turns


class Parsers(unittest.TestCase):
    def test_the_loops_here(self):
        """There is something to spoil: at least one run and one turn that are proved"""
        runs, turns = jobs()
        self.assertTrue([x for x in map(state_skip.plan_loop, runs) if x[0]])
        self.assertTrue([x for x in map(subset_scan.one_turn, turns) if x[0]])

    def spoiled(self, job, ask, fields, rng, times):
        for _ in range(times):
            c, row, *rest = copy.deepcopy(job)
            which = rng.choice(("contract", "body", "row", "row"))
            d = {"contract": c, "body": c["body"], "row": row}[which]
            key = rng.choice(sorted(k for k in d if which != "row" or k in fields))
            what = rng.choice(("gone", None, "", [], {}, -1, 1 << 70, "ff" * 32, "00" * 32))
            if what == "gone":
                del d[key]
            else:
                d[key] = what
            with self.subTest(where=which, field=key, value=what):
                facts, why = ask((c, row, *rest))
                self.assertTrue(facts is not None or isinstance(why, str) and why, (which, key, what))

    def test_runs_with_a_field_that_is_gone_or_wrong(self):
        rng, (runs, _) = random.Random(1), jobs()
        good = [j for j in runs if state_skip.plan_loop(j)[0]]
        with mock.patch.object(state_skip, "SECONDS", 10):
            for job in good[:2]:
                self.spoiled(job, state_skip.plan_loop, ("set", "tables", "loads", "ways", "fold", "copies", "cells", "asks", "moves"), rng, 60)

    def test_turns_with_a_field_that_is_gone_or_wrong(self):
        rng, (_, turns) = random.Random(2), jobs()
        good = [j for j in turns if subset_scan.one_turn(j)[0]]
        with mock.patch.object(subset_scan, "SECONDS", 10):
            for job in good[:2]:
                self.spoiled(job, subset_scan.one_turn, ("set", "loads", "copy_mode", "copies", "moves"), rng, 60)

    def test_a_run_of_nothing_and_of_everything(self):
        runs, turns = jobs()
        for idle, sets in (((), "no byte"), (EVERY, "every byte")):
            for c, cand, *rest in runs:
                if not cand["tables"]:
                    facts, why = state_skip.plan_loop((c, {**cand, "set": packed(idle)}, *rest))
                    self.assertIsNone(facts, sets)
                    self.assertIn("nothing to look for", why)
            for c, row in turns:
                facts, why = subset_scan.one_turn((c, {**row, "set": packed(idle)}))
                self.assertIsNone(facts, sets)
                self.assertIn("no such set of bytes", why)

    def test_another_byte_in_the_set(self):
        """One byte that ends the run is said to be idle: never proved"""
        runs, turns = jobs()
        good = [(state_skip.plan_loop, j) for j in runs if not j[1]["tables"] and state_skip.plan_loop(j)[0]] + [(subset_scan.one_turn, j) for j in turns if subset_scan.one_turn(j)[0]]
        self.assertGreaterEqual(len(good), 3)
        for ask, (c, row, *rest) in good:
            idle = state_skip.members(row["set"])
            for x in sorted(EVERY - idle)[:3]:
                if len(idle) < 255:
                    self.assertIsNone(ask((c, {**row, "set": packed(idle | {x})}, *rest))[0], (c["metadata"]["function"], x))

    def test_one_bad_line_does_not_end_the_plan(self):
        """The survey says something impossible about one loop: all others are planned as before"""
        contracts, survey = parsed()
        usual = state_skip.make(contracts, survey / "parsers")[0]
        self.assertGreaterEqual(len(usual), 2)
        victim = usual[0]["function"]
        real = state_skip.places

        def places(folder):
            out = copy.deepcopy(real(folder))
            for _, loops, _ in out[victim]:
                for x in loops:
                    x["set"] = packed(())  # and `bytes` still says that there are many
            return out
        with mock.patch.object(state_skip, "places", places):
            entries, _, refused = state_skip.make(contracts, survey / "parsers")
        self.assertEqual(entries, [e for e in usual if e["function"] != victim])
        self.assertTrue([w for w in refused if "nothing to look for" in w], refused)


if __name__ == "__main__":
    unittest.main(verbosity=2)
