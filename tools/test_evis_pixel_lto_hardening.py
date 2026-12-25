#!/usr/bin/env python3
"""What was wrong in tools/pare_opt_pixel, tools/pare_thinlto, tools/pare_clang and evis_opt/{_context,hints,seq,plan_schema,types}.py, and the rules that all of these files keep.

    python3 -B tools/test_evis_pixel_lto_hardening.py [Class.test ...]

    Rules       no default that is shared between calls, no error of a programmer that is swallowed, no link that a symbol of libc stops, no half files under a name that others read,
                every name and every number of arguments fits
    Formulas    texts of formulas that are damaged, matrices whose proofs were refused though the kernels were right
    Lemmas      nothing that has to be proved is left out, and a kernel without lemmas is not proved
    Keys        what a proof and a measurement depend on
    Links       tools/pare_thinlto: files in one step, programs of an older build, arguments that made no sense
    Clang       tools/pare_clang: names of files, results that are missing, a damaged download
    Schema      plans that evis_plan.cpp refuses are refused here, with a reason. Half of the tests ask libevis.so
    Types       CostVector, LoopFacts and OptCandidate
    Surveys     damaged surveys, links to the files of somebody else, functions that are in two modules
    Planners    a TypeError in a planner reaches the user
"""
import ast
import builtins
import collections
import concurrent.futures
import copy
import dis
import functools
import importlib
import inspect
import io
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import z3 as z  # noqa: E402

import test_evis_e2_adapters as e2  # noqa: E402
import test_evis_plugin_core as core  # noqa: E402
from evis_opt import _context, hints, plan_schema as ps, seq  # noqa: E402
from evis_opt.types import CostVector, LoopFacts, OptCandidate  # noqa: E402
from pare_clang import apart_guard, bench_c, driver as clang  # noqa: E402
from pare_opt_pixel import planner, profit, proofs, refit  # noqa: E402
from pare_thinlto import adaptive_layout as al, builds, hooks, layout_study, thinlto_harness as harness  # noqa: E402
from pare_x86_core import solver  # noqa: E402

EARLY, LATE, LINKED = _context.EARLY, "VectorizerStart", _context.LINKED
MODULES = [f"{package}.{m}" for package, names in {
    "pare_opt_pixel": "bench census codegen planner profit proofs refit", "pare_thinlto": "adaptive_layout builds hooks layout_study report thinlto_harness", "pare_clang": "apart_guard bench_c driver",
    "evis_opt": "_context hints plan_schema seq types"}.items() for m in names.split()]


class Case(unittest.TestCase):
    def folder(self):
        return Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def says(self, error, text, what, *args, **kw):
        """`what` ends with this error, and it says `text`"""
        with self.assertRaises(error) as e, redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()):
            what(*args, **kw)
        self.assertIn(text, f"{e.exception} {err.getvalue()}")


# -- rules ------------------------------------------------------------------------------------------------------------------------

@functools.lru_cache(None)
def tree(module):
    return ast.parse((TOOLS / f"{module.replace('.', '/')}.py").read_text(encoding="utf-8"))


def everywhere(kind):
    """(module, node, name of the function around it) for all nodes of a kind"""
    def walk(m, node, name):
        for x in ast.iter_child_nodes(node):
            if isinstance(x, kind):
                yield m, x, name
            yield from walk(m, x, x.name if isinstance(x, (ast.FunctionDef, ast.ClassDef)) else name)
    for m in MODULES:
        yield from walk(m, tree(m), "")


class Rules(Case):
    def test_all_files_are_looked_at(self):
        there = {f"{d}.{f.stem}" for d in ("pare_opt_pixel", "pare_thinlto", "pare_clang") for f in (TOOLS / d).glob("*.py") if f.stem != "__init__"}
        self.assertEqual(there, {m for m in MODULES if not m.startswith("evis_opt.")})

    def test_no_default_is_shared_between_calls(self):
        """`def f(x, seen={})` keeps what a call wrote for the next one, and a key that is made of the defaults changes with use."""
        bad = []
        for m, f, _ in everywhere((ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            for d in (*f.args.defaults, *f.args.kw_defaults):
                if isinstance(d, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)) or isinstance(d, ast.Call) and ast.unparse(d.func).split(".")[-1] in (
                        "list", "dict", "set", "bytearray", "defaultdict", "Counter", "deque", "OrderedDict"):
                    bad.append(f"{m}:{d.lineno} {ast.unparse(d)}")
        self.assertEqual(bad, [])

    def test_no_error_of_a_programmer_is_swallowed(self):
        """Whoever catches everything raises it again. TypeError and the like are caught in two places, which have a reason."""
        allowed = {("evis_opt._context", "knowing", "TypeError"),  # `inspect.signature` says so about functions that are written in C
                   ("evis_opt._context", "ask", "AttributeError")}  # becomes a part of the key, and the planner itself says it aloud
        got = set()
        for m, h, name in everywhere(ast.ExceptHandler):
            kinds = [ast.unparse(x).split(".")[-1] for x in (h.type.elts if isinstance(h.type, ast.Tuple) else [h.type] if h.type else [])]
            if not kinds or {"Exception", "BaseException"} & set(kinds):
                self.assertTrue(isinstance(h.body[-1], ast.Raise) and h.body[-1].exc is None, f"{m}:{h.lineno} keeps an error for itself")
            got |= {(m, name, k) for k in kinds if k in ("TypeError", "AttributeError", "NameError", "UnboundLocalError", "AssertionError", "ImportError")}
        self.assertEqual(got, allowed)
        self.assertEqual([m for m, *_ in everywhere(ast.Try) if m in ("evis_opt.hints", "evis_opt.seq")], [])

    def test_a_linker_that_makes_bytes_of_one_kernel_does_not_ask_for_libc(self):
        """`ld -T` on the object of a kernel stops at `memset` if nobody says --unresolved-symbols=ignore-all. Whole programs are linked by cc and clang++, which have libc."""
        for m, x, _ in everywhere((ast.List, ast.Tuple, ast.Call)):
            words = [y.value for y in (x.args if isinstance(x, ast.Call) else x.elts) if isinstance(y, ast.Constant) and isinstance(y.value, str)]
            if words and words[0].split("/")[-1] in ("ld", "lld", "ld.lld", "ld.bfd", "rust-lld"):
                self.assertIn("--unresolved-symbols=ignore-all", words, f"{m}:{x.lineno}")

    def test_what_others_read_is_written_in_one_step(self):
        """A new place that writes a file itself is a question: who else may read it, or write it at the same time? If nobody, it goes into this list."""
        private = {"pare_opt_pixel.profit": {"measured"}, "pare_opt_pixel.bench": {"link", "crate_tests", "main"}, "pare_thinlto.builds": {"write", "cargo"}, "pare_thinlto.thinlto_harness": {"source", "narrow", "plan", "tests"},
                   "pare_clang.bench_c": {"time_all", "laws", "hints"}, "pare_clang.driver": {"compile_file"}, "evis_opt._context": {"publish"}, "evis_opt.hints": {"stage1"}, "evis_opt.seq": {"kernels", "parsers"},
                   "evis_opt.plan_schema": {"write_text", "write_plan"}}
        for m, x, name in everywhere(ast.Call):
            what = x.func.attr if isinstance(x.func, ast.Attribute) else x.func.id if isinstance(x.func, ast.Name) else ""
            modes = [y.value for y in (*x.args[1:], *(k.value for k in x.keywords)) if isinstance(y, ast.Constant) and isinstance(y.value, str)]
            if what in ("write_text", "write_bytes") and not ast.unparse(x.func).startswith("plan_schema") or what in ("open", "fdopen") and any("w" in y or "a" in y for y in modes if len(y) < 4):
                if not (len(x.args) and ".lock" in ast.unparse(x.args[0])):  # nobody reads what is in a lock
                    self.assertIn(name, private.get(m, ()), f"{m}:{x.lineno} {ast.unparse(x)[:100]}")

    def test_every_name_and_every_call_fits(self):
        """A call of something that was deleted or has other parameters by now is found here, and not in the one run a month that gets there."""
        bad, checked = [], 0
        for name in MODULES:
            m, t, local = importlib.import_module(name), tree(name), {}
            codes = [compile(t, m.__file__, "exec")]
            for c in codes:
                codes += [x for x in c.co_consts if isinstance(x, types.CodeType)]
                bad += [f"{name} {c.co_name}: no such name: {i.argval}" for i in dis.get_instructions(c) if i.opname == "LOAD_GLOBAL" and not hasattr(m, i.argval) and not hasattr(builtins, i.argval)]
            for n in ast.walk(t):  # also what a function imports for itself
                if isinstance(n, ast.ImportFrom) and n.module != "__future__":
                    base = importlib.import_module("." * n.level + (n.module or ""), m.__package__ or name.split(".")[0])
                    for a in n.names:
                        local[a.asname or a.name] = getattr(base, a.name) if hasattr(base, a.name) else importlib.import_module(f"{base.__name__}.{a.name}")
                elif isinstance(n, ast.Import):
                    for a in n.names:
                        x = importlib.import_module(a.name)
                        local[a.asname or a.name.split(".")[0]] = x if a.asname else sys.modules[a.name.split(".")[0]]

            def value(n):
                if isinstance(n, ast.Name):
                    return getattr(m, n.id) if hasattr(m, n.id) else local.get(n.id)
                b = value(n.value) if isinstance(n, ast.Attribute) else None
                return getattr(b, n.attr, None) if isinstance(b, (types.ModuleType, type)) else None
            inner = {a.arg for f in ast.walk(t) if isinstance(f, (ast.FunctionDef, ast.Lambda)) for a in (*f.args.args, *f.args.kwonlyargs)}
            for n in ast.walk(t):
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id not in inner and isinstance(b := value(n.value), types.ModuleType):
                    checked += 1
                    bad += [f"{name}:{n.lineno} {n.value.id}.{n.attr} is not there"] * (not hasattr(b, n.attr))
                if isinstance(n, ast.Call) and not any(isinstance(a, ast.Starred) for a in n.args) and all(k.arg for k in n.keywords):
                    f, root = value(n.func), n.func
                    while isinstance(root, ast.Attribute):
                        root = root.value
                    if isinstance(root, ast.Name) and root.id not in inner and isinstance(f, (types.FunctionType, type)) and f.__module__ != "builtins":
                        try:
                            signature = inspect.signature(f)
                        except ValueError:
                            continue
                        try:
                            signature.bind(*[0] * len(n.args), **{k.arg: 0 for k in n.keywords})
                            checked += 1
                        except TypeError as why:
                            bad.append(f"{name}:{n.lineno} {ast.unparse(n)[:100]}: {why}")
        self.assertEqual(bad, [])
        self.assertGreater(checked, 1500)


# -- pixels -----------------------------------------------------------------------------------------------------------------------

ONE = "u8*1[0] -> u8*1[0] ; 0.0 = 0 + 1*<%s|0|255>"
# Correct kernels. Before, the first three got a lemma that is false on some input, the others "no meaning for in", so none was ever used
REFUSED = [ONE % "57 + -1*[128 + 17*u8:0.0]/256 + 1*[986 + -331*u8:0.0]/1024 + 3*u8:0.0",
           "u8*1[0] -> u8*1[0] ; 0.0 = 119 + -1*[2225 + -2125*u8:0.0]/4096",
           "u8*1[0] u8*1[0] -> u8*1[0] ; 0.0 = 0 + 1*<-107 + -1*[16384 + -65957*u8:0.0]/65536 + 1*[2168 + 2*[16384 + -24095*u8:1.0]/32768 + -3953*u8:0.0]/4096 + 1*[32768 + -68568*u8:0.0 + 50541*u8:1.0]/65536 + 1*u8:1.0|0|255>",
           ONE % "5 + 1*[5 + 2*[11 + -9*u8:0.0]/16 + 1*[232 + 3*[16384 + 21267*u8:0.0]/32768 + -191*u8:0.0]/256]/16",
           "u8*1[0] u8*1[0] -> u8*1[0] ; 0.0 = 0 + 1*<-18 + 1*[3 + -1*[0 + -25861*u8:0.0]/32768 + 2*[10278 + 15023*u8:0.0 + -1*u8:1.0]/16384 + 1*[902 + 2*u8:0.0 + -1663*u8:1.0]/1024 + 1*u8:0.0]/4|0|255>"]
GOOD = ONE % "1 + 3*u8:0.0"


class Formulas(Case):
    def test_right_kernels_are_proved(self):
        for text in REFUSED:
            code, why = planner.kernel(text)
            self.assertIsNone(why)
            r = proofs.prove(code.plan, code)
            self.assertEqual((r["proved"], r["why"]), (True, []), text)

    def test_a_floor_that_a_lane_uses_keeps_its_fit(self):
        for text in REFUSED:
            plan = refit.refit(refit.parse_kernel(text))
            again = proofs.Lemmas(plan)
            again.queries()
            self.assertEqual(again.fits, dict(plan.fits))  # the lemmas are about the fits that the code was made from

    def test_the_text_of_a_kernel_comes_back(self):
        for text in (GOOD, *REFUSED):
            self.assertEqual(str(refit.parse_kernel(text)), text)

    def test_damaged_texts_are_no_kernels(self):
        """Each of these came from a survey file that anybody may edit. They ended with a ValueError, an IndexError or a RecursionError, or became a kernel that reads what is not there."""
        inner = "1 + 3*u8:0.0"
        for why, text in {
            "too many digits": ONE % ("9" * 5000 + " + 3*u8:0.0"),
            "not a number": ONE % "x + 3*u8:0.0", "cut off": GOOD[:-12], "empty": "", "no outputs": "u8*1[0] -> u8*1[0]", "nothing before =": "u8*1[0] -> u8*1[0] ;  = 0 + 1*u8:0.0",
            "no such element": ONE % "1 + 3*u8:0.7", "no such source": ONE % "1 + 3*u8:4.0", "another type": ONE % "1 + 3*i16:0.0", "divided by zero": ONE % "1 + 1*[0 + 3*u8:0.0]/0", "divided by one": ONE % "1 + 1*[0 + 3*u8:0.0]/1",
            "bounds the wrong way round": GOOD.replace("|0|255>", "|255|0>"), "an output less": GOOD.replace("-> u8*1[0]", "-> u8*2[0,1]"), "an output twice": GOOD + GOOD[GOOD.index(" ; "):],
            "elements not in order": GOOD.replace("-> u8*1[0]", "-> u8*2[1,0]"), "an element twice": GOOD.replace("u8*1[0] ->", "u8*1[0,0] ->"), "no element": GOOD.replace("u8*1[0] ->", "u8*1[,] ->"),
            "too deep": ONE % ("1 + 1*[" * 3000 + inner + "]/2" * 3000), "a bracket that stays open": ONE % "1 + 1*[0 + 3*u8:0.0", "not an input": ONE % "1 + 3*>",
        }.items():
            with self.subTest(why):
                self.assertRaises(refit.No, refit.parse_kernel, text)
                code, reason = planner.kernel(text)
                self.assertIsNone(code)
                self.assertTrue(reason)

    def test_one_damaged_line_does_not_stop_the_others(self):
        d = self.folder()
        with mock.patch.object(planner, "CACHE", d / "proofs"):
            entries, left = planner.make([GOOD, ONE % "x", GOOD], d / "plan.json")
        self.assertEqual(([e["formula"] for e in entries], list(left)), ([GOOD], [ONE % "x"]))
        self.assertEqual([f.name for f in d.glob("*plan*")], ["plan.json"])  # nothing half-done beside it


class Lemmas(Case):
    def test_another_claim_under_the_same_name_is_not_dropped(self):
        x, l = z.BitVec("x", 8), proofs.Lemmas(refit.refit(refit.parse_kernel(GOOD)))
        l.rows.clear()
        for goal in (x == x, x == x, x == 3, x == 3, x == 4):  # the first name stays, as it did when only the first claim was kept
            l.claim("sum", "F", [], goal)
        self.assertEqual(sorted(name for _, name in l.rows), ["F", "F (2)", "F (3)"])
        self.assertEqual([r[0] for r in proofs.ask([(name, q) for (_, name), q in l.rows.items()]) if (r[1], r[2]) != ("unsat", "unsat")], ["F (2)", "F (3)"])

    def test_steps_alike_is_exact(self):
        rng = random.Random(1)
        for _ in range(3000):
            c, e, d, lo = rng.randint(-40, 40), rng.randint(-40, 40), rng.choice([1, 2, 4, 7, 16, 64]), rng.randint(-60, 60)
            hi = lo + rng.randint(0, 50)
            self.assertEqual(proofs.Lemmas.steps_alike(c, e, d, (lo, hi)), all((a + c) // d == (a + e) // d for a in range(lo, hi + 1)), (c, e, d, lo, hi))

    def test_a_kernel_without_lemmas_is_not_proved(self):
        code, _ = planner.kernel(GOOD)
        with mock.patch.object(proofs.Lemmas, "queries", lambda self, i=None: []), mock.patch.object(proofs, "ask", lambda rows, *a: [(n, "unsat", "unsat", 0, 0) for n, _ in rows]):
            self.says(solver.Reject, "has no lemmas", proofs.prove, code.plan, code)
        with mock.patch.object(proofs.Walk, "queries", lambda self: []):
            self.says(solver.Reject, "nothing to prove", proofs.prove, code.plan, code)

    def test_the_code_belongs_to_the_plan(self):
        """Else the lemmas are about one kernel and the machine code is another one."""
        a, b = planner.kernel(GOOD)[0], planner.kernel(ONE % "2 + 3*u8:0.0")[0]
        self.says(solver.Reject, "another plan", proofs.prove, a.plan, b)

    def test_answers_that_are_not_those_to_the_questions(self):
        x = z.BitVec("x", 8)
        for said in ([], [[]], [None], [["a", "unsat"]], [["b", "unsat", "unsat", 0, 0]], [["a", "unsat", "unsat", 0, 0]] * 2):
            with mock.patch.object(solver, "in_child", lambda *a, said=said, **k: (json.dumps(said).encode(), False)):
                self.says(solver.Reject, "not those to the questions", proofs.ask, [("a", x != x)])

    def test_solvers_that_never_answer(self):
        """The time limit of the process was a TimeoutExpired in the face of the user, and all other kernels were lost with it."""
        def late(*a, **k):
            raise subprocess.TimeoutExpired("solver", 60)
        with mock.patch.object(solver, "in_child", late):
            self.says(solver.Reject, "no answers to 1 queries", proofs.ask, [("a", z.BoolVal(False))])
            r = planner.prove(GOOD)
        self.assertEqual((r["proved"], "no answers" in r["why"][0]), (False, True))


KEYS = """
import sys
sys.path.insert(0, "tools")
from pare_opt_pixel import planner, proofs
before = proofs.rules_digest(), proofs.key("x")
code, _ = planner.kernel(sys.argv[1])
proofs.prove(code.plan, code)
print(*before, proofs.rules_digest(), proofs.key("x"))
"""


class Keys(Case):
    def test_the_same_in_every_process_and_after_a_proof(self):
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            got = list(pool.map(lambda seed: subprocess.run([sys.executable, "-B", "-c", KEYS, GOOD], cwd=ROOT, env={**os.environ, "PYTHONHASHSEED": seed}, capture_output=True, text=True, check=True).stdout.split(), ("1", "2")))
        self.assertEqual(got[0], got[1])
        self.assertEqual(got[0][:2], got[0][2:])
        self.assertEqual(got[0][:2], [proofs.rules_digest(), proofs.key("x")])

    def test_another_rule_is_another_key(self):
        """The digest was one of files, read when the module was loaded. Rules that are put into the table while the program runs did not show."""
        X, before = proofs.X, proofs.rules_digest()
        m, rule = next((m, f) for m, f in X._EXEC.items() if isinstance(f, types.FunctionType) and f.__closure__)
        with mock.patch.dict(X._EXEC, {m: lambda *a: None}):
            self.assertNotEqual(proofs.rules_digest(), before)
        cell = rule.__closure__[0]
        old = cell.cell_contents
        try:
            cell.cell_contents = ("something else",)
            self.assertNotEqual(proofs.rules_digest(), before)
        finally:
            cell.cell_contents = old
        with mock.patch.dict(X._EXEC):
            X._EXEC.pop(m)
            self.assertNotEqual(proofs.rules_digest(), before)
        with mock.patch.object(proofs.importlib.metadata, "version", lambda name: "0"):
            self.assertNotEqual(proofs.rules_digest(), before)
        self.assertEqual(proofs.rules_digest(), before)

    def test_the_assembler_and_the_files_count(self):
        before = proofs.key("x")
        for patch in (mock.patch.object(proofs, "_assembler", lambda: "GNU assembler 1.0"), mock.patch.object(proofs, "_FILES", b"")):
            with patch:
                self.assertNotEqual(proofs.key("x"), before)
        self.assertNotIn(" object at 0x", proofs._made_of(proofs.X._EXEC))

    def test_a_measurement_belongs_to_the_plugin_it_was_made_with(self):
        """The checks in front of a kernel are part of its time. They are in the plugin, which was not in the key."""
        d, e, asked = self.folder(), {"formula": GOOD, "asm": "ret"}, []

        def measure(new, cpu):
            asked.append(len(new))
            return [{"formula": x["formula"], "least": 16, "turns": {16: (1.0, 2.0)}} for x in new]
        with mock.patch.object(profit, "CACHE", d), mock.patch.object(profit, "measure", measure):
            first = profit.least([e], "native")
            self.assertEqual((profit.least([e], "native"), asked), (first, [1]))
            self.assertEqual(list(first[GOOD]["turns"]), ["16"])  # the same from the file and without it
            with mock.patch.object(profit, "files", lambda: "another plugin"):
                profit.least([e], "native")
            self.assertEqual(asked, [1, 1])
            for f in d.glob("*.json"):
                f.write_text(f.read_text()[:20])  # who was stopped in the middle left this, and every later run ended with it
            self.assertEqual((profit.least([e], "native"), asked), (first, [1, 1, 1]))
        self.assertIn("pare_x86_pixel.cpp", inspect.getsource(profit.files))

    def test_the_lemmas_of_the_guard_belong_to_their_solvers(self):
        d, calls = self.folder(), []
        with mock.patch.object(apart_guard, "ROOT", d), mock.patch.object(apart_guard, "lemmas", lambda: calls.append(1) or [("a", True, True)]), mock.patch.object(inspect, "getsource", lambda f: f"{f!r:.12}"):
            apart_guard.ensure(), apart_guard.ensure()
            self.assertEqual(len(calls), 1)
            with mock.patch.object(solver, "solver_versions", lambda: "Z3 1.0"):
                apart_guard.ensure()
        self.assertEqual(len(calls), 2)


# -- pare_thinlto -----------------------------------------------------------------------------------------------------------------

class Links(Case):
    def build(self, folder, text="1"):
        kept = folder / "relink/workloads-0"
        kept.mkdir(parents=True, exist_ok=True)
        (kept / "args").write_text(text)
        return folder

    def test_programs_of_an_older_build_are_not_timed(self):
        """`clock` linked an order only if its file was not there. After an edit of the plugin it timed the programs from before the edit."""
        d, linked = self.folder(), []

        def relink(target, name, out, *flags):
            linked.append((target.name, flags[-1]))
            out.write_text((target / "relink/workloads-0/args").read_text())
        with mock.patch.object(builds, "relink", relink):
            a, b = self.build(d / "a"), self.build(d / "b", "b")
            one = al.Orders(a, "tA", d / "orders")
            one(1), one(2), al.Orders(a, "tB", d / "orders")(1)
            self.assertEqual(al.Orders(a, "tA", d / "orders")(1).read_text(), "1")
            self.assertEqual(len(linked), 3)  # the same build, so nothing is linked again
            note = d / "orders/tA0002.notes"
            note.write_text("keep")
            self.build(a, "22")
            again = al.Orders(a, "tA", d / "orders")
            self.assertEqual((again(1).read_text(), again.path(2).exists()), ("22", False))
            self.assertEqual(note.read_text(), "keep")
            self.assertTrue((d / "orders/tB0001").exists())  # another tag asks for itself
            self.assertEqual(al.Orders(b, "tA", d / "orders")(1).read_text(), "b")
            self.assertFalse(al.Orders(b, "tA", d / "orders", flags=("-Wl,-z,now",)).path(1).exists())
        self.assertEqual([f.name for f in (d / "orders").iterdir() if ".part" in f.name or re.search(r"\.\d+$", f.name)], [])

    def test_a_file_is_there_as_a_whole_or_not_at_all(self):
        d = self.folder()
        f = builds.write(d / "x/a.json", '{"a": 1}')
        self.assertEqual((builds.reread(f), f.stat().st_mode & 0o777), ({"a": 1}, 0o644))
        with mock.patch.object(os, "replace", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            builds.write(f, "half")
        self.assertEqual(([x.name for x in f.parent.iterdir()], builds.reread(f)), (["a.json"], {"a": 1}))
        f.write_text('{"a": ')
        self.assertEqual((builds.reread(f), builds.reread(d / "none", 7)), (None, 7))
        self.assertFalse(harness.current(d, "x"))
        (d / "build.json").write_text('{"main": "x"')
        self.assertFalse(harness.current(d, "x"))  # a build that was stopped is made again
        (d / "build.json").write_text('["stale"]')
        self.assertFalse(harness.current(d, "x"))

    def test_the_pace_survives_a_half_file(self):
        d = self.folder()
        with mock.patch.object(builds, "OUT", d):
            for text in ("", "0.0", "null", "-1"):
                (d / "pace.json").write_text(text)
                self.assertGreaterEqual(builds.pace(), 1)
                self.assertGreater(builds.reread(d / "pace.json"), 0)

    def test_a_build_belongs_to_its_compiler(self):
        with mock.patch.object(harness, "main_rs", lambda split: "fn main() {}"):
            a = harness.digest("train", "-O"), harness.stamp()
            with mock.patch.object(builds, "compiler", lambda: "rustc 9.9.9"):
                b = harness.digest("train", "-O"), harness.stamp()
            self.assertEqual(len({*a, *b, harness.digest("train", "-O3")}), 5)
            self.assertNotEqual(layout_study.made_from("train", "A"), layout_study.made_from("train", "B"))

    def test_other_crates_are_another_source(self):
        """`source` looked at main.rs only. With another Cargo.toml the crates of the first one were built for ever."""
        d, exported = self.folder(), []
        (d / "here").mkdir()
        (d / "here/train.lock").write_text("lock 1")
        toml = ["toml 1"]

        def export(crate, to):
            exported.append(crate)
            to.mkdir(parents=True)
        with mock.patch.multiple(harness.rb, HERE=d / "here", workloads=lambda split: ["x"], export=export, cargo_toml=lambda split: toml[0]), mock.patch.object(harness, "BASE", d / "base"), \
                mock.patch.object(harness, "main_rs", lambda split: "main"), mock.patch.dict(harness.corpus.WORKLOADS, {"x": {"crate": "c"}}):
            stamps = []
            for change in (lambda: None, lambda: None, lambda: toml.__setitem__(0, "toml 2"), lambda: (d / "here/train.lock").write_text("lock 2")):
                change()
                w = harness.source("train")
                stamps.append((len(exported), (w / "bin/Cargo.toml").read_text(), (w / "bin/Cargo.lock").read_text(), harness.digest("train")))
            (w / "bin/Cargo.toml").unlink()
            self.assertEqual((harness.source("train") / "bin/Cargo.toml").read_text(), "toml 2")
        self.assertEqual([x[:3] for x in stamps], [(1, "toml 1", "lock 1")] * 2 + [(2, "toml 2", "lock 1"), (3, "toml 2", "lock 2")])
        self.assertEqual(len({x[3] for x in stamps}), 3)

    def test_numbers_that_have_no_meaning(self):
        arms, run = {a: lambda seed: seed for a in "AB"}, lambda program, key: 1.0
        self.says(ValueError, "no values", al.interval, [])
        for text, kw in {"at least two rounds": dict(rounds=1), "two orders": dict(least=1), "no orders": dict(most=0), "no arms with these names: ['C']": dict(against={"B": "C"}), "a step": dict(step=0)}.items():
            self.says(ValueError, text, al.compare, arms, run, **kw)
        self.assertEqual(al.best_rounds(1, 1, 1, 1, 3), 3)  # `most` was exceeded if it was less than 5
        self.assertEqual(al.best_rounds(1, 100, 1, 1, 64), 5)

    def test_a_program_that_prints_something_else(self):
        d = self.folder()
        (d / "p").write_text("#!/bin/sh\necho hello\n")
        (d / "p").chmod(0o755)
        self.says(SystemExit, "not a result and the time", al.Clock("x", d, None).once, d / "p", 0)

    def test_names_of_hooks(self):
        self.assertEqual([hooks.label(f) for f in ("-Cllvm-args=-import-instr-limit=100", "-Copt-level=3", "-g", "-Clink-arg=-Wl,-z,now")], ["import-instr-limit100", "Copt-level3", "-g", "Clink-arg-Wl,-z,now"])
        self.says(SystemExit, "no such modes: thinn", hooks.main, ["off", "thinn"])
        folder = self.folder()
        (folder / "notes").write_text("keep")
        with self.assertRaises(OSError):
            hooks.fixture(folder)
        self.assertEqual((folder / "notes").read_text(), "keep")

    def test_names_before_any_work(self):
        nothing = lambda: mock.patch.multiple(harness, **{x: mock.Mock(side_effect=AssertionError("work was started")) for x in ("source", "clock", "compile_times")})
        with nothing():
            self.says(SystemExit, "no such arm: nativ", harness.build, "off", "nativ")  # was built as the placebo
        for text, argv in {"no such modes": ["clock", "off,thinn"], "no such name: x": ["build", "off", "x"], "nothing to do": ["build", "off"], "number of the round": ["compile", "off", "one"]}.items():
            with nothing(), mock.patch.object(harness, "build", side_effect=AssertionError):
                self.says(SystemExit, text, harness.main, argv)
        self.says(SystemExit, "is not in Train or Val-1", layout_study.split_of, "no such workload")
        with mock.patch.object(layout_study, "OUT", self.folder()):
            self.says(SystemExit, "was not measured yet", layout_study.measured, "json")

    def test_contracts_of_a_compiler_that_was_stopped(self):
        """Without its last line a file was written as `None` at the end, or the functions of it were left out without a word."""
        d = self.folder()
        (d / "in").mkdir()
        region = {"metadata": {"module": "m", "region_id": "f#fn", "function": "f"}, "schema": "x", "contract_complete": False}
        (d / "in/a.jsonl").write_text(json.dumps(region) + "\n")
        self.says(SystemExit, "no summary at its end", harness.narrow, d / "in", d / "out", {"f"})
        self.assertEqual(harness.narrow(d / "in", d / "out", {"g"}), 0)
        (d / "in/a.jsonl").write_text(json.dumps(region) + "\n" + json.dumps({"schema": core_summary()}) + "\n")
        self.assertEqual(harness.narrow(d / "in", d / "out", {"f"}), 1)

    def test_a_script_that_fails_says_why(self):
        self.says(SystemExit, "exit code 3", builds.output, "sh", "-c", "exit 3")
        self.says(SystemExit, "printed nothing", builds.output, "true")


def core_summary():
    from pare_contract import schema
    return schema.SUMMARY


# -- pare_clang -------------------------------------------------------------------------------------------------------------------

class Clang(Case):
    def test_two_files_have_two_folders(self):
        d = self.folder()
        names = [d / "a-b.c", d / "a_b.c", d / ("x" * 90) / "same.c", d / ("y" + "x" * 89) / "same.c"]
        self.assertEqual(len({clang.place(f) for f in names}), 4)
        self.assertTrue(all(re.fullmatch(r"\w{1,80}", clang.place(f)) for f in names))
        self.says(SystemExit, "no such file", clang.main, [str(d / "none.c")])

    def test_names_that_nobody_knows(self):
        self.assertEqual(bench_c.chosen(()), [*bench_c.OWN, *bench_c.LIBRARIES])
        one = list(bench_c.OWN)[0]
        self.assertEqual(bench_c.chosen([one]), [one])
        self.says(SystemExit, "no such files: tpyo.c", bench_c.chosen, [one, "tpyo.c"])  # built nothing and said nothing

    def test_a_script_without_an_answer(self):
        d = self.folder()
        (d / "a.sh").write_text("exit 0\n")
        self.says(clang.Failed, "did not say where its result is", clang.script, d / "a.sh")

    def test_a_damaged_download_is_not_kept(self):
        """The archive got its name before its sum was looked at. From then on every run found it there and failed."""
        d = self.folder()
        (d / "bin").mkdir()
        for name, text in {"curl": 'while [ $# -gt 0 ]; do [ "$1" = -o ] && echo damaged > "$2"; shift; done\n'}.items():
            (d / "bin" / name).write_text("#!/bin/bash\n" + text)
            (d / "bin" / name).chmod(0o755)
        text = (TOOLS / "pare_clang/fetch_clang.sh").read_text()
        self.assertLess(text.index("sha256sum -c --quiet"), text.index('mv "$TAR.part"'))
        env = {**{k: v for k, v in os.environ.items() if not k.startswith("PARE_")}, "PATH": f"{d / 'bin'}:{os.environ['PATH']}", "HOME": str(d), "XDG_CACHE_HOME": str(d / "cache")}
        variables = re.findall(r"\$\{(PARE_CLANG\w+):-", text)
        env |= {v: str(d / "clang") for v in variables if "TARBALL" not in v}
        r = subprocess.run(["bash", TOOLS / "pare_clang/fetch_clang.sh"], env=env, capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("damaged", r.stderr)
        self.assertEqual([f for f in d.rglob("*.tar.xz*")], [])


# -- plans ------------------------------------------------------------------------------------------------------------------------

def damaged_hints(rng, n):
    """Plans with one hint that is not quite right, or that is right in another way, with new digests"""
    base = core.every_section()
    out = []
    values = [-1, 0, 1, 2, 8, 9, 10, 63, 64, 65, 200, 1 << 31, (1 << 31) - 1, 1 << 62, True, False, None, "", "0", "7", "x", "18446744073709551615", "99999999999999999999", [], {}, ["guard"], [0], "ult", "udiv", "shl", "edge", "bit", "version"]
    while len(out) < n:
        p = copy.deepcopy(base)
        hs = p["stage1_hints"][0]["hints"]
        for _ in range(rng.choice([1, 1, 1, 2])):
            h = rng.choice(hs)
            x, places = h, []
            for at, _ in core.leaves(h):
                places.append(at)
            places += [at[:-1] for at in places if len(at) > 1]
            at = rng.choice(places)
            for k in at[:-1]:
                x = x[k]
            what = rng.random()
            if what < .15 and isinstance(x, dict):
                x.pop(at[-1])
            elif what < .25 and isinstance(x, list):
                x.append(copy.deepcopy(x[at[-1]]))
            elif what < .4 and "guard" in h:
                w = rng.choice([1, 8, 32, 64])
                op = rng.choice(["add", "sub", "shl", "lshr", "udiv", "urem", "eq", "sle", "zext", "sext", "trunc", "not", "ite", "umin"])
                h["guard"].insert(-1, {"op": op, "w": w, "a": [rng.randrange(3) for _ in range(rng.choice([1, 2, 2, 2, 3]))]})
            else:
                x[at[-1]] = copy.deepcopy(rng.choice(values))
            if not isinstance(p["stage1_hints"][0].get("hints"), list):
                break
        try:
            out.append(core.resealed(p))
        except ps.PlanError:
            pass  # cannot be written at all
    return out


class Schema(Case):
    @staticmethod
    def by_plugin(plan, d, n):
        """None if libevis.so takes the plan, else what it says"""
        f = d / f"{n}.json"
        f.write_text(json.dumps(plan))
        r = core.llvm("opt", f"-load-pass-plugin={core.evis()}", "-passes=evis-lower", "-disable-output", d / "in.ll", env={"EVIS_PLAN": f})
        return next((line for line in r.stderr.splitlines() if "plan refused" in line), None)

    def test_the_plugin_and_python_agree_about_hints(self):
        """`read_plan` looked at id, kind and block. All else passed there, and then the plugin took nothing of the whole plan."""
        d, plans = self.folder(), damaged_hints(random.Random(int(os.environ.get("EVIS_TEST_SEED", 5))), 160)
        (d / "in.ll").write_text(core.LINUX)
        core.evis()
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            said = list(pool.map(lambda x: self.by_plugin(x[1], d, x[0]), enumerate(plans)))
        differ, seen = [], collections.Counter()
        for p, there in zip(plans, said):
            problems = ps.verify_plan(p)[1] or ps.refused(p)
            seen[ok := not problems] += 1
            if ok != (there is None):
                differ.append((there, problems, p["stage1_hints"][0]["hints"]))
        self.assertEqual(differ[:3], [])
        self.assertGreater(min(seen[True], seen[False]), 10)

    def test_the_names_are_those_of_the_plugin(self):
        text = (ROOT / "llvm-plugin/evis/evis_plan.cpp").read_text()
        known = dict(re.findall(r'\{"(\w+)", \{HintOp::\w+, (\d)\}\}', text))
        self.assertEqual({k: int(v) for k, v in known.items()}, ps._OPERANDS)
        self.assertGreater(len(known), 20)
        self.assertEqual(int(re.search(r"kPixelMin\s*=\s*(\d+)", "".join(f.read_text() for f in (ROOT / "llvm-plugin/evis").glob("*.*")))[1]), ps.PIXEL_MIN)

    def refused(self, why, edit):
        p = copy.deepcopy(core.every_section())
        edit(p)
        f = self.folder() / "plan.json"
        f.write_text(json.dumps(core.resealed(p)))
        self.says(ps.PlanError, why, ps.read_plan, f)

    def test_every_refusal_says_what_and_where(self):
        self.assertEqual((ps.verify_plan(core.every_section()), ps.refused(core.every_section())), ((True, []), []))
        first = lambda p: p["stage1_hints"][0]["hints"]  # noqa: E731
        for why, edit in {
            "hint edge: to 9 of 9": lambda p: first(p)[0].update(to=9),
            "hint edge: block 9 of 9": lambda p: first(p)[0].update(block=9),
            "hint again: a way that is closed twice": lambda p: first(p).append({**first(p)[0], "id": "again"}),
            "hint bit: no place and value": lambda p: first(p)[1].update(value=1),
            "hint table: it needs 4 values of 8 bits": lambda p: first(p)[2]["values"].pop(),
            "hint table: it needs 4 values": lambda p: first(p)[2]["values"].__setitem__(0, "256"),
            "hint v: guard: a constant that is no number of 64 bits": lambda p: first(p)[3]["guard"][1].update(v=str(1 << 64)),
            "hint v: guard: ult needs 2 operands": lambda p: first(p)[3]["guard"][2].update(a=[0]),
            "hint v: guard: udiv by something for which it has no meaning": lambda p: first(p)[3]["guard"].insert(2, {"op": "udiv", "w": 64, "a": [1, 0]}),
            "hint v: guard: shl by something": lambda p: first(p)[3].update(guard=[{"op": "arg", "w": 8, "at": 0}, {"op": "const", "w": 8, "v": "8"}, {"op": "shl", "w": 8, "a": [0, 1]}]),
            "hint v: the guard does not end with a test": lambda p: first(p)[3].update(guard=[{"op": "const", "w": 8, "v": "1"}], first=None) or first(p)[3].pop("first"),
            "hint v: loop without header": lambda p: first(p)[3].pop("loop"),
            "hint v: ways without block": lambda p: first(p)[3].update(ways=[], guard=[]),
            "hint v: guard: an operation": lambda p: first(p)[3].update(guard=[["arg", 64, 0]]),
            "hint v: requires []": lambda p: first(p)[3].update(requires=[]),
            "no hints": lambda p: p["stage1_hints"][0].update(hints=[]),
            "blocks is not the number": lambda p: p["stage1_hints"][0].update(blocks=0),
            "min is less than 16": lambda p: p["pixel_kernels"][0].update(min=8),
            "a second kernel for the same formula": lambda p: p["pixel_kernels"].append({**p["pixel_kernels"][0], "asm": "nop"}),
            "mode does not go with widths, that would be suppress_32": lambda p: p["stage3_anti_slp"][0].update(widths=[32]),
            "widths is not made of": lambda p: p["stage3_anti_slp"][0].update(widths=[64, 64]),
            "hint edge: to [2] of 9": lambda p: first(p)[0].update(to=[2]),
            "noalias is not a list of parameters": lambda p: p["stage0_clang_guards"][0].update(noalias=[0, 0]),
            "asm belongs to pixel_kernels": lambda p: p["stage2_lowering"][0].update(asm="ret"),
        }.items():
            with self.subTest(why):
                self.refused(why, edit)

    def test_nothing_raises_but_a_plan_error(self):
        deep = functools.reduce(lambda x, _: [x], range(5000), 1)
        broken = core.every_section()
        broken["stage1_hints"][0]["sha256"] = "\ud800"
        for bad in (None, [], 7, broken, {**core.every_section(), "stage1_hints": deep}, {**core.every_section(), "stage1_hints": [{"hints": 3}, None, [1]]}):
            ok, problems = ps.verify_plan(bad)
            self.assertEqual((ok, bool(problems)), (False, True))
        self.says(ps.PlanError, "nested too deeply", ps.canonical_json, deep)
        for bad in (None, [], "x"):
            self.says(ps.PlanError, "no object", ps.seal, bad)
        for text in ("[" * 100_000, "9" * 5000, '{"a": 1, "a": 2}', "", "NaN", b"\xff\xfe{\x00}\x00", "{}".encode("utf-16"), b"\xef\xbb\xbf{}", '{"a": ' + "1" * 4301 + "}"):
            self.assertRaises(ps.PlanError, ps.parse_plan, text)

    def test_the_name_of_the_file_is_said(self):
        f = self.folder() / "plan.json"
        for text in ("{", json.dumps({**core.every_section(), "version": 2})):
            f.write_text(text)
            self.says(ps.PlanError, str(f), ps.read_plan, f)

    def test_random_damage_never_raises(self):
        rng, plan = random.Random(3), core.every_section()
        places = [at for at, _ in core.leaves(plan)]
        for _ in range(1500):
            at = rng.choice(places)[:rng.randint(1, 9)]
            p = core.changed(plan, at, copy.deepcopy(rng.choice([None, [], {}, "", 1 << 70, -1, 1.5, float("nan"), [[]], {"a": {}}, {1: 2}, b"x", True])))
            if p != plan:
                self.assertFalse(ps.verify_plan(p)[0], at)


class Types(Case):
    COST = dict(scalar_uops_per_turn=8.0, kernel_uops_per_turn=1.0, entry_overhead_uops=8, peel_turns=8, min_turns=16, code_size_bytes=120, outlined=False)
    LOOP = dict(data_dependent_exit=False, depth=1, function_loops=1, llvm_vectorized=False)

    def test_costs(self):
        CostVector(**self.COST), CostVector(**{**self.COST, "code_size_bytes": 120.5})
        for k, bad in {"peel_turns": 8.5, "min_turns": 16.0, "outlined": 1, "beats_llvm_vec_measured": "no", "has_runtime_backoff": 0, "kernel_uops_per_turn": float("nan"), "entry_overhead_uops": -1}.items():
            self.says(ValueError, k, CostVector, **{**self.COST, k: bad})

    def test_facts(self):
        LoopFacts(**self.LOOP), LoopFacts(**self.LOOP, max_turns=None, parents=(1, 2))
        for k, bad in {"data_dependent_exit": 0, "depth": 0, "function_loops": "1", "llvm_vectorized": None, "parents": [1], "max_turns": -1, "tables": 1.5, "is_leaf": "yes"}.items():
            self.says(ValueError, k, LoopFacts, **{**self.LOOP, k: bad})

    def test_candidates(self):
        def make(**kw):
            a = dict(engine="evis_seq", kind="crc_fold", module="m", function="f", hook="OptimizerEarly", ir_fingerprint=e2.IR, header_block=7, region_id="r", contract_sha256="", params={}, cost=CostVector(**self.COST), proof_id="p",
                     evidence={}, loop=LoopFacts(**self.LOOP))
            return OptCandidate(*{**a, **kw}.values())
        make()
        for text, kw in {"no such hook": dict(hook="Late"), "params = [1]": dict(params=[1]), "a header that is no number": dict(header_block="7"), "cost or loop": dict(cost={}), "evis_seq:crc_fold f#7: params.a": dict(params={"a": 1.5})}.items():
            self.says(ValueError, text, make, **kw)


# -- surveys and planners -----------------------------------------------------------------------------------------------------------

class Surveys(e2.Case):
    folder, says = Case.folder, Case.says

    def test_the_file_and_the_line_are_said(self):
        f = self.d / "x.jsonl"
        f.write_text('{"a": 1}\n\n{"a": "\u2028\x85"}\n{"a": ')
        self.says(ValueError, f"{f}, line 4 is damaged", _context.rows, f)
        f.write_text('{"a": 1}\n\n{"a": "\u2028\x85"}\n', encoding="utf-8")  # these two end a line for Python, and not for JSON
        self.assertEqual(_context.rows(f), [{"a": 1}, {"a": "\u2028\x85"}])
        self.assertEqual(_context.rows(self.d / "none"), [])
        self.put("seq", functions={"f": e2.IR})
        (self.survey / "seq/a.json").write_text('{"functions": {')
        self.says(ValueError, "seq/a.json is damaged", _context.fp_index, self.survey)

    def twice(self):
        """f before the link and after it, g only before"""
        self.write(e2.reads("f", 1), e2.reads("g", 1))
        self.write(e2.reads("f", 2, hook=LINKED), name="b")
        self.put("seq", hook=EARLY, functions={"f": e2.IR, "g": e2.IR}, tables={})
        self.put("seq", "b", hook=LINKED, functions={"f": e2.IR2}, tables={})
        return {f: f.read_bytes() for d in (self.contracts, self.survey) for f in d.rglob("*") if f.is_file()}

    def test_files_of_the_user_stay_as_they_are(self):
        """The new folders have links to the old files. With the same `out` a second time, the shorter files were written through the links into the files of the user."""
        before, out = self.twice(), self.d / "out"
        contracts, survey = _context.after_link(self.contracts, self.survey, out)
        self.assertEqual(sorted(_context.fp_index(survey)), [("f", LINKED), ("g", EARLY)])
        self.assertTrue(any(f.is_symlink() for f in out.rglob("*")))
        self.says(FileExistsError, "from another build", _context.after_link, self.contracts, self.survey, out)
        self.assertEqual({f: f.read_bytes() for f in before}, before)

    def test_a_row_that_names_no_function_is_about_all_of_them(self):
        """It was in the key of nobody. Whatever it said, an old answer was found."""
        def keys(*rows, loops=()):
            e2.write_lines(self.survey / "hints/record-1.jsonl", [dict(module="m", function="f", fingerprint=e2.IR), *rows])
            self.put("seq", hook=EARLY, functions={"f": e2.IR}, tables={}, loops=list(loops))
            ctx = _context.load(self.contracts)
            return [_context.depends(ctx, self.survey / part).of(name)[0] for part, name in (("hints", ("m", "f")), ("seq", ("f", EARLY, 1)))]
        self.write(e2.reads("f", 1))
        before = keys()
        self.assertEqual(keys(), before)
        for more in (dict(module="m", note=1), dict(module="m", function=None, note=1)):
            self.assertTrue(all(a != b for a, b in zip(keys(more, loops=[more]), before)))
        self.assertEqual(keys(dict(module="m", function="g", fingerprint=e2.IR2)), before)  # another function has no say

    def test_publish_replaces_a_link_and_not_what_is_behind_it(self):
        (self.d / "file").write_text("mine")
        (self.d / "link").symlink_to(self.d / "file")
        _context.publish(self.d / "link", b"new")
        self.assertEqual([(self.d / x).read_text() for x in ("file", "link")], ["mine", "new"])
        with mock.patch.object(os, "replace", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            _context.publish(self.d / "file", b"half")
        self.assertEqual(((self.d / "file").read_text(), [f.name for f in self.d.glob(".file*")]), ("mine", []))


class Planners(e2.Case):
    folder, says = Case.folder, Case.says
    ERRORS = (TypeError("a wrong argument"), AttributeError("no such field"), NameError("no such name"), IndexError("too far"))

    def record(self, name, module, ir):
        from pare_opt_hints import planner as p
        e2.write_lines(self.survey / f"hints/record-{name}.jsonl", [dict(schema=p.RECORD, module=module, function="mix", fingerprint=ir, hook=EARLY, blocks=e2.Hints.BLOCKS, loops=[])])

    def test_hints_say_what_went_wrong(self):
        from pare_opt_hints import planner as p
        self.record("1", "m", e2.IR)
        for error in self.ERRORS:
            with mock.patch.object(p, "plan", side_effect=error), mock.patch.object(_context.PlanContext, "functions", lambda self, family: {"mix"}):
                self.says(type(error), str(error), hints.candidates, self.write(e2.reads("mix", 1)), self.survey)

    def test_kernels_say_what_went_wrong(self):
        from pare_opt_parsers import plan as parsers
        from pare_opt_x86 import planner as kernels
        self.write(e2.reads("f", 1))
        ask = lambda *a, **k: None  # noqa: E731
        for part, module in (("seq", kernels), ("parsers", parsers)):
            self.put(part, hook=EARLY, functions={"f": e2.IR}, tables={})
            for error in self.ERRORS:
                with mock.patch.object(module, "make", side_effect=error), mock.patch.object(_context.PlanContext, "permits", lambda *a: True), mock.patch.object(_context, "depends", ask):
                    self.says(type(error), str(error), seq.candidates, self.contracts, self.survey)
            (self.survey / part / "a.json").unlink()

    def test_a_function_in_two_modules(self):
        """Its fingerprint was the one in the last file. With other names of the files the plan was another one."""
        self.write(e2.hashes())
        got = []
        for order in ((e2.IR, e2.IR2), (e2.IR2, e2.IR)):
            for i, ir in enumerate(order):
                self.record(str(i), f"m{ir[:2]}", ir)
            got.append([(c.function, c.ir_fingerprint) for c in hints.candidates(self.contracts, self.survey)])
        self.assertEqual(got, [[("mix", min(e2.IR, e2.IR2))]] * 2)

    def test_a_hint_that_the_plugin_would_refuse_is_left_out(self):
        """One such hint cost the build all its kernels: the plugin takes a plan as a whole or not at all."""
        guard = [{"op": "arg", "w": 64, "at": 0}, {"op": "const", "w": 64, "v": "7"}, {"op": "ult", "w": 1, "a": [0, 1]}]
        good = [dict(id="e", kind="edge", block=1, to=2), dict(id="t", kind="table", block=1, at=0, w=8, of={"op": "arg", "w": 1, "at": 0}, values=["1", "2"]), {**e2.Hints.VERSION, "guard": guard}]
        bad = [None, "x", {**good[1], "values": ["1"]}, {**good[1], "values": ["1", "256"]}, {**good[1], "of": {"op": "add"}}, {**good[2], "guard": guard[:2]}, {**good[2], "guard": [{**guard[0], "w": 32}, *guard[1:]]}, {**good[2], "first": 0},
               {**good[2], "ways": [dict(block=1, to=2)]}, {**good[0], "to": 7}, dict(kind="edge", block=99, to=1, id="far")]
        bad.append(e2.Hints.VERSION)  # positional guard operations are not valid in the plugin
        with self.quiet() as err:
            got = hints.complete(dict(function="f", blocks=6, hints=[*bad, *good]), dict(blocks=e2.Hints.BLOCKS), for_plugin=True)
        self.assertEqual([h["id"] for h in got], ["e", "t", "v"])
        self.assertEqual(err.getvalue().count("is left out"), len(bad))
        plan = core.plan_of(stage1_hints=[{"id": "d", "module": "m", "function": "f", "hook": "optimizer_early", "ir_sha256": core.H, "blocks": 6, "proof": "p", "hints": got}])
        self.assertEqual((ps.verify_plan(plan), ps.refused(plan)), ((True, []), []))
        d = self.folder()
        (d / "in.ll").write_text(core.LINUX)
        with mock.patch.dict(os.environ):
            os.environ.pop("EVIS_PLUGIN")
            self.assertIsNone(Schema.by_plugin(plan, d, 0))


if __name__ == "__main__":
    unittest.main()
