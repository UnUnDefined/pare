#!/usr/bin/env python3
"""Regression tests for Engine B, safe prefixes, the LLVM IR reader and the evis CLI.

    python3 tools/evis_slot.py --slots 2 -- python3 -B tools/test_evis_engine_b_planners_hardening.py [Class ...]

    Static     what can be read off the source: defaults that are shared, handlers that hide mistakes, names that are gone, remembered answers
    Keys       a proof is kept under everything that it depends on
    Planner    time limits, mistakes, damaged contracts, odd sets of bytes, odd polynomials, arguments
    Prefix     tools/pare_opt_vec: which tests count as proved, which plugin is loaded, and that libevis.so does all of it
    Reader     tools/pare_alive2: IR that is cut off or strange is refused, and soon
    Command    bin/evis: exit codes, and a sentence in place of a traceback

docs/fix_engine_b_hardening_report.md says which bug each test is about.
"""
import ast
import contextlib
import copy
import ctypes
import functools
import importlib
import io
import itertools
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from pare_alive2 import cases, ll_text, noundef_gate, pipeline, train_audit  # noqa: E402
from pare_contract import schema  # noqa: E402
from pare_opt_x86 import kernels, planner, proofs  # noqa: E402
from pare_x86_core import solver  # noqa: E402

# The legacy build helper adds a benchmark directory to sys.path. Keep it closed and restore the search path.
with mock.patch.object(sys, "path", sys.path.copy()), mock.patch.dict(sys.path_importer_cache, {str(ROOT / "tools/pare_bench"): None}):
    from pare_opt_vec import build, proofs as prefix

WORK = ROOT / "target/test-engine-b-hardening"
LIBEVIS = ROOT / "target/evis/libevis.so"
OWNED = [ROOT / "tools/pare_opt_x86" / f"{n}.py" for n in ("kernels", "planner", "limbs", "proofs")]
OWNED += sorted((ROOT / "tools/pare_opt_vec").glob("*.py")) + sorted((ROOT / "tools/pare_alive2").glob("*.py")) + [ROOT / "tools/evis_cli/__init__.py"]


def setUpModule():
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE: no core files
    WORK.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["bash", ROOT / "llvm-plugin/build_evis.sh"], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr[-3000:])


@contextlib.contextmanager
def at_most(seconds):
    """What takes longer is a failure and not a test that never ends. The alarm repeats: one may be lost."""
    def stop(*_):
        raise AssertionError(f"still running after {seconds} s")
    before = signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, seconds, 1)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)


def ends(main, *args):
    """(exit code, what it said) of a `main` that takes arguments"""
    said = io.StringIO()
    with contextlib.redirect_stderr(said), contextlib.redirect_stdout(said):
        try:
            code = main(list(args))
        except SystemExit as e:
            code = e.code
    return code, said.getvalue()


# -- the source ---------------------------------------------------------------------------------------------------------

SHARED = (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)
FROZEN = {"frozenset", "tuple", "Path"}


def shared_defaults(tree):
    """Defaults that all calls share and that one of them could change."""
    for f in ast.walk(tree):
        if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            for d in (*f.args.defaults, *(x for x in f.args.kw_defaults if x)):
                if isinstance(d, SHARED) or isinstance(d, ast.Call) and getattr(d.func, "id", getattr(d.func, "attr", "")) not in FROZEN:
                    yield d.lineno


def hides(tree, allowed=()):
    """Handlers that take a mistake in the program for an answer."""
    wide = {"Exception", "BaseException", "TypeError", "AttributeError", "NameError"}
    known = {id(h) for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name in allowed for h in ast.walk(f)}
    for h in ast.walk(tree):
        if isinstance(h, ast.ExceptHandler) and id(h) not in known and not any(isinstance(x, ast.Raise) for x in ast.walk(h)):
            names = {n.id for n in ast.walk(h.type) if isinstance(n, ast.Name)} if h.type else wide
            if names & wide:
                yield h.lineno, sorted(names & wide)


def remembered(tree):
    """Functions with a cache that nothing empties"""
    for f in ast.walk(tree):
        if isinstance(f, ast.FunctionDef) and any(re.search(r"\b(lru_cache|cache)\b", ast.unparse(d)) for d in f.decorator_list):
            yield f


class Static(unittest.TestCase):
    def trees(self):
        for f in OWNED:
            yield f, ast.parse(f.read_text())

    def test_the_files_are_there(self):
        self.assertGreater(len(OWNED), 14)
        self.assertEqual([f for f in OWNED if not f.is_file()], [])

    def test_no_default_is_shared_between_calls(self):
        self.assertEqual([(f.name, n) for f, t in self.trees() for n in shared_defaults(t)], [])
        for bad in ("def f(x=[]): pass", "def f(*, x={}): pass", "lambda x=set(): x", "def f(x=collections.Counter()): pass", "def f(x=[y for y in z]): pass"):
            self.assertEqual(list(shared_defaults(ast.parse(bad))), [1], bad)
        self.assertEqual(list(shared_defaults(ast.parse("def f(x=(), y=None, z=frozenset(), *, w=1): pass"))), [])

    def test_no_handler_hides_a_mistake(self):
        self.assertEqual([(f.name, n) for f, t in self.trees() for n in hides(t, {"noundef_gate.py": ("judge",)}.get(f.name, ()))], [])  # `judge` refuses, and says what it was
        self.assertIn("this is not a contract", noundef_gate.judge({"body": 5}).refused[0])
        for bad in ("try: f()\nexcept: pass", "try: f()\nexcept Exception as e: print(e)", "try: f()\nexcept (ValueError, TypeError): pass"):
            self.assertEqual(len(list(hides(ast.parse(bad)))), 1, bad)

    def test_no_name_is_taken_twice(self):
        for f, t in self.trees():
            names = [n.name for n in t.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
            self.assertEqual(sorted({n for n in names if names.count(n) > 1}), [], f.name)

    def test_names_of_other_modules_exist(self):
        """`module.name` where the module is ours. What nobody runs in a test would only fail in the hands of a user."""
        ours = {p.name for p in (ROOT / "tools").glob("pare_*") if p.name != "pare_bench" and p.is_dir()}
        ours.update(p.name for p in (ROOT / "tools").glob("evis_*") if p.is_dir())
        self.enterContext(mock.patch.dict(sys.modules, corpus=mock.MagicMock(), runtime_bench=mock.MagicMock()))
        self.enterContext(mock.patch.dict(sys.path_importer_cache, {str(ROOT / "tools/pare_bench"): None}))
        self.enterContext(mock.patch.object(sys, "path", sys.path.copy()))
        gone, seen = [], 0
        for f, t in self.trees():
            alias = {}
            for n in ast.walk(t):
                if isinstance(n, ast.ImportFrom) and n.module and n.module.split(".")[0] in ours:
                    m = importlib.import_module(n.module)
                    for a in n.names:
                        x = getattr(m, a.name, None) or (importlib.import_module(f"{n.module}.{a.name}") if hasattr(m, "__path__") else None)
                        if x is None and not hasattr(m, a.name):
                            gone.append((f.name, n.lineno, f"{n.module}.{a.name}"))
                        if isinstance(x, type(os)):
                            alias[a.asname or a.name] = x
            taken = {a.arg for n in ast.walk(t) if isinstance(n, ast.arguments) for a in (*n.args, *n.kwonlyargs)} | {n.id for n in ast.walk(t) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
            for n in ast.walk(t):
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in alias and n.value.id not in taken:
                    seen += 1
                    if not hasattr(alias[n.value.id], n.attr):
                        gone.append((f.name, n.lineno, f"{n.value.id}.{n.attr}"))
        self.assertEqual(gone, [])
        self.assertGreater(seen, 100)

    def test_remembered_answers_do_not_depend_on_the_environment(self):
        """`proofs.compiled` did: it kept the code of one plugin and gave it to whoever had asked for the other one."""
        bad = []
        for f, t in self.trees():
            for g in remembered(t):
                text = ast.unparse(g)
                if re.search(r"os\.environ|getenv|\blibevis\(|\bplugin\(", text):
                    bad.append((f.name, g.name))
        self.assertEqual(bad, [])

    def test_a_symbol_that_is_missing_is_an_error_for_the_linker(self):
        for f in OWNED:
            self.assertNotIn("unresolved-symbols", f.read_text(), f.name)

    def test_the_prefix_proofs_need_nothing_else_of_this_repository(self):
        """evis_opt/seq.py keeps their answers under this one file and the versions of the solvers."""
        t = ast.parse(Path(prefix.__file__).read_text())
        names = {(n.module if isinstance(n, ast.ImportFrom) else a.name).split(".")[0] for n in ast.walk(t) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        self.assertEqual(names - set(sys.stdlib_module_names), {"bitwuzla", "z3"})


# -- keys ---------------------------------------------------------------------------------------------------------------

# One proof of each kind, the quickest. Which files a proof runs through is seen in a process of its own.
QUICK = [("in_place", None), ("scan", "range"), ("block", "pare_crc32c_byte"), ("mul_acc", "disjoint"), ("fold", ((8, "msb", 7), (128,))), ("cpu", None)]
TRACE = r"""
import ast, json, sys
tools, tasks = sys.argv[1] + "/", ast.literal_eval(sys.argv[2])
sys.path.insert(0, tools)
from evis_cache import config
from pare_opt_x86 import proofs
config._solvers()  # it loads a file for one number in there
proofs.against_cpu.__defaults__ = (2,)  # as many files, and not as long
mon, seen = sys.monitoring, set()
def start(code, _):
    if code.co_filename.startswith(tools) and code.co_name != "<module>":
        seen.add(code.co_filename)
    return mon.DISABLE
mon.use_tool_id(3, "files")
mon.register_callback(3, mon.events.PY_START, start)
for task in tasks:
    seen.clear()
    mon.set_events(3, mon.events.PY_START)
    mon.restart_events()
    for f in (proofs.compiled, proofs.scan_code, proofs.kernels.texts):
        f.cache_clear()
    proofs.subject(task)
    row = proofs.one(task)
    mon.set_events(3, 0)
    print(json.dumps([task[0], row["proved"], sorted(seen), [str(f) for f in proofs.prover_files(task[0])]]), flush=True)
"""


class Keys(unittest.TestCase):
    def test_every_file_that_proves_is_in_the_key(self):
        def look(tasks):
            r = subprocess.run([sys.executable, "-B", "-c", TRACE, ROOT / "tools", repr(tasks)], capture_output=True, text=True, timeout=300)
            self.assertEqual(r.returncode, 0, r.stderr[-3000:])
            return [json.loads(x) for x in r.stdout.splitlines()]
        with ThreadPoolExecutor(2) as pool:
            rows = [x for part in pool.map(look, (QUICK[:4], QUICK[4:])) for x in part]
        self.assertEqual({r[0] for r in rows}, {t[0] for t in proofs.TASKS})  # a new kind of proof needs a line in QUICK
        for kind, proved, ran, have in rows:
            self.assertTrue(proved, kind)
            self.assertIn(str(Path(proofs.__file__)), ran)
            # evis_cache keeps answers of solvers, under the text of the question and a fingerprint of its own
            self.assertEqual([f for f in ran if f not in have and Path(f).parent.name != "evis_cache"], [], kind)

    def test_a_change_in_any_of_these_files_asks_for_a_new_proof(self):
        real = Path.read_bytes
        for kind in {t[0] for t in proofs.TASKS}:
            proofs.prover.cache_clear()
            before, files = proofs.prover(kind), proofs.prover_files(kind)
            self.assertEqual(len(files), len(set(files)))
            for f in files:
                proofs.prover.cache_clear()
                with mock.patch.object(Path, "read_bytes", lambda p, f=f: real(p) + (b"#" if p == f else b"")):
                    self.assertNotEqual(proofs.prover(kind), before, f"{kind}: {f.name}")
        proofs.prover.cache_clear()
        self.assertIn("limbs.py", [f.name for f in proofs.prover_files("mul_acc")])
        for name in ("antt_runner.py", "elf.py", "x86sem.py", "inductive.py", "solver.py", "byte_class.py", "binary_check.py"):
            self.assertIn(name, [f.name for f in proofs.prover_files("scan")])

    def test_versions_and_code_are_in_the_key(self):
        task = ("scan", "range")
        before = proofs.proof_key(task)
        self.assertEqual(proofs.proof_key(task), before)
        for what in (mock.patch.object(proofs, "decoder", lambda: "iced-x86 0"), mock.patch.object(solver, "solver_versions", lambda: "z3 0"),
                     mock.patch.object(proofs, "subject", lambda t: [b"\x90"])):
            with what:
                self.assertNotEqual(proofs.proof_key(task), before)
        self.assertRegex(proofs.decoder(), r"^iced-x86 \d+\.\d+")

    def test_two_pieces_of_code_are_not_one(self):
        """Where one ends and the next begins is a part of the key."""
        with mock.patch.object(proofs, "subject", lambda t: [b"ab", b"c"]):
            one = proofs.proof_key(("scan", "range"))
        with mock.patch.object(proofs, "subject", lambda t: [b"a", b"bc"]):
            self.assertNotEqual(proofs.proof_key(("scan", "range")), one)

    def test_each_plugin_answers_for_its_own_code(self):
        new = proofs.compiled()
        self.assertIs(proofs.compiled(), new)
        if kernels.LEGACY_BUILD.is_file():
            task = ("block", "pare_adler4")
            key = proofs.proof_key(task)
            with kernels.old_plugin():
                old, old_key = proofs.compiled(), proofs.proof_key(task)
            self.assertEqual(old.keys(), new.keys())
            self.assertNotEqual(old["pare_adler4"], new["pare_adler4"], "if both plugins make the same code by now, this test says nothing")
            self.assertNotEqual(old_key, key)
            self.assertEqual(proofs.proof_key(task), key)
        with tempfile.TemporaryDirectory(dir=WORK) as d:
            so = Path(d, "libevis.so")
            shutil.copy(LIBEVIS, so)
            with mock.patch.dict(os.environ, EVIS_PLUGIN=str(so)):
                misses = proofs._compiled.cache_info().misses
                self.assertEqual(proofs.compiled(), new)
                with open(so, "ab") as f:
                    f.write(b"\0")  # the loader does not mind
                self.assertEqual(proofs.compiled(), new)
                self.assertEqual(proofs._compiled.cache_info().misses, misses + 2)

    def test_replacing_the_legacy_library_recompiles_its_kernels(self):
        if not kernels.LEGACY_BUILD.is_file():
            self.skipTest("no standalone x86 plugin")
        with tempfile.TemporaryDirectory(dir=WORK) as d, kernels.old_plugin():
            so, script = Path(d, "legacy.so"), Path(d, "build.sh")
            shutil.copy(kernels.plugin(), so)
            script.write_text(f'echo "{so}"\n')
            with mock.patch.object(kernels, "LEGACY_BUILD", script):
                first = proofs.compiled()
                self.assertIs(proofs.compiled(), first)
                copy = Path(d, "replacement.so")
                shutil.copy(so, copy)
                copy.replace(so)
                second = proofs.compiled()
                self.assertIsNot(second, first)
                self.assertEqual(second, first)

    def test_the_older_plugin_is_missed_with_a_sentence(self):
        with mock.patch.object(kernels, "LEGACY_BUILD", ROOT / "llvm-plugin/gone.sh"), kernels.old_plugin():
            with self.assertRaisesRegex(SystemExit, "no gone.sh any more"):
                kernels.plugin()
        with mock.patch.dict(os.environ, EVIS_PLUGIN="/nonexistent.so"), self.assertRaisesRegex(SystemExit, "is not there"):
            kernels.plugin()

    def test_bytes_that_are_no_instruction_are_not_passed_over(self):
        """What came behind them was never compared with the processor."""
        real, kept = proofs.scan_code, proofs.compiled()
        with mock.patch.object(proofs, "compiled", lambda f=None: kept), mock.patch.object(proofs, "FOLDS", ()):
            self.assertGreater(len(proofs.instructions()), 50)
            with mock.patch.object(proofs, "scan_code", lambda n: (real(n)[0] + (b"\x06\xc3" if n == "low" else b""), [])):  # 06 means nothing in 64 bits
                with self.assertRaisesRegex(solver.Reject, "that are no instruction"):
                    proofs.instructions()

    def test_jobs(self):
        for value, ok in (("", True), ("1", True), ("x", False)):
            r = subprocess.run([sys.executable, "-B", "-c", "import sys; sys.path.insert(0, 'tools')\nfrom pare_opt_x86 import proofs; assert proofs.JOBS >= 1"], cwd=ROOT, env={**os.environ, "PARE_BUILD_JOBS": value}, capture_output=True, text=True)
            self.assertEqual(r.returncode == 0, ok, (value, r.stderr[-300:]))


# -- the planner --------------------------------------------------------------------------------------------------------

LOOPS = '''
#![crate_type = "lib"]
const POLY: u128 = 0x220808a00a2022200c430u128;
#[inline(never)] #[no_mangle]
pub fn crc_wide(mut c: u128, d: &[u8]) -> u128 { for &x in d { c ^= x as u128; for _ in 0..8 { c = if c & 1 != 0 { (c >> 1) ^ POLY } else { c >> 1 }; } } c }
#[inline(never)] #[no_mangle]
pub fn crc_usual(mut c: u32, d: &[u8]) -> u32 { for &x in d { c ^= x as u32; for _ in 0..8 { c = if c & 1 != 0 { (c >> 1) ^ 0xEDB88320 } else { c >> 1 }; } } c }
#[inline(never)] #[no_mangle]
pub fn find(d: &[u8]) -> Option<usize> { d.iter().position(|&b| b == b'<' || b == b'&') }
'''


@functools.lru_cache(None)
def surveyed():
    """(folder of contracts, folder of the survey) of LOOPS"""
    d = Path(tempfile.mkdtemp(dir=WORK, prefix="loops-"))
    (d / "loops.rs").write_text(LOOPS)
    (d / "c").mkdir(), (d / "s").mkdir()
    env = {**{k: v for k, v in os.environ.items() if not k.startswith(("PARE_", "EVIS_"))}, "EVIS_SURVEY": str(d / "s"), "EVIS_SURVEY_ENGINES": "seq", "EVIS_CONTRACT_OUT": str(d / "c"),
           "EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_FLAGS": "calls,undef,float,blocks,function,locs,acyclic=400", "EVIS_LEGACY_ENV": "0", "EVIS_ENGINES": "all"}
    r = subprocess.run(["rustc", "--edition=2021", "-Copt-level=3", "-Ctarget-cpu=native", "-Ccodegen-units=1", f"-Zllvm-plugins={LIBEVIS}", d / "loops.rs", "-o", d / "l.rlib"], env=env, capture_output=True, text=True)
    if r.returncode:
        raise AssertionError(r.stderr[-3000:])
    return d / "c", d / "s/seq"


def job(function, kinds=None, **changes):
    c = next(c for c in schema.load(surveyed()[0], check=False).contracts if c["kind"] == "loop" and c["metadata"]["function"] == function)
    return {**copy.deepcopy(c), **changes}, planner.surveys(surveyed()[1])[1], "0" * 64, planner.shapes(c) if kinds is None else kinds, {}


class Planner(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(surveyed()[0].parent)

    def plan(self, *a, **k):
        said = io.StringIO()
        with contextlib.redirect_stderr(said):
            r = planner.plan_region(*a, **k)
        return *r, said.getvalue()

    def test_these_loops(self):
        with mock.patch.object(proofs, "ensure", lambda: None):  # test_pare_opt_x86.py asks for all kernels
            entries, evidence, refused = planner.make(*surveyed())
        self.assertEqual({(e["function"], e["kind"]) for e in entries}, {("crc_usual", "crc_fold"), ("find", "scan")})
        self.assertEqual({e["proof"] for e in entries}, set(evidence))
        self.assertIn("crc_fold: no CRC", refused)  # of 128 bits

    def test_a_limit_holds_though_one_alarm_is_lost(self):
        """`solver.recall` takes a TimeoutError for a file that cannot be read. The alarm rang only once, and then the loop had all the time in the world."""
        def lost(*_):
            end = time.monotonic() + 8
            while time.monotonic() < end:
                try:
                    while time.monotonic() < end:
                        pass
                except (OSError, ValueError):
                    while time.monotonic() < end:
                        pass
            raise planner.No("nobody stopped this")
        with mock.patch.dict(planner.KINDS, scan=lost), mock.patch.dict(planner.SECONDS, scan=1):
            began = time.monotonic()
            self.assertEqual(self.plan(job("find", ["scan"])), (None, {"scan": "not decided in 1 s"}, ""))
            self.assertLess(time.monotonic() - began, 6)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL), (0.0, 0.0))

    def test_a_mistake_is_heard_and_the_loop_stays(self):
        def odd(error):
            def f(*_):
                raise error
            return f
        for error in (KeyError("x"), ValueError("x"), IndexError("x")):
            with mock.patch.dict(planner.KINDS, scan=odd(error)):
                entry, why, said = self.plan(job("find", ["scan"]))
            self.assertEqual((entry, why), (None, {"scan": f"error {error!r}"}))
            self.assertIn(f"scan failed on find with {error!r} at {Path(__file__).name}:", said)
        for error in (planner.verify.Unsupported("x"), solver.Reject("x"), planner.No("x")):  # answers, and not mistakes
            with mock.patch.dict(planner.KINDS, scan=odd(error)):
                entry, why, said = self.plan(job("find", ["scan"]))
            self.assertEqual((entry, said), (None, ""), error)
        for error in (TypeError("x"), AttributeError("x"), NameError("x")):
            with mock.patch.dict(planner.KINDS, scan=odd(error)), self.assertRaises(type(error)):
                self.plan(job("find", ["scan"]))
        with mock.patch.dict(planner.KINDS, scan=odd(KeyError("x"))):  # the other kinds still have their turn
            self.assertEqual(self.plan(job("crc_usual", ["scan", "crc_fold"]))[0]["kind"], "crc_fold")

    def test_a_damaged_contract_never_gives_another_plan(self):
        """It is refused, or whoever wrote it hears of it."""
        with mock.patch.object(proofs, "ensure_fold", lambda spec: {"fold": "", "queries": 0, "code": ""}):
            whole = job("crc_usual", ["crc_fold"])
            good, seen = planner.plan_region(whole)[0], {"same": 0, "refused": 0, "raised": 0}
            self.assertEqual(good["kind"], "crc_fold")
            missing = object()
            for where, value in itertools.product([(k,) for k in whole[0]] + [("metadata", k) for k in whole[0]["metadata"]], (missing, None, [], {}, 0, "")):
                bad = copy.deepcopy(whole)
                at = bad[0] if len(where) == 1 else bad[0]["metadata"]
                if value is missing:
                    del at[where[-1]]
                else:
                    at[where[-1]] = value
                try:
                    with contextlib.redirect_stderr(io.StringIO()):
                        entry, _ = planner.plan_region(bad)
                except (schema.SchemaError, KeyError, TypeError, AttributeError):
                    seen["raised"] += 1
                    continue
                seen["same" if entry else "refused"] += 1
                if entry:  # names go into the plan as they are, and the plugin looks for them. What is computed may not change
                    self.assertEqual([entry[k] for k in ("kind", "loads", "width", "order", "poly", "min")], [good[k] for k in ("kind", "loads", "width", "order", "poly", "min")], where)
        self.assertGreater(seen["raised"], 50)
        self.assertGreater(seen["refused"], 0)

    def test_nothing_to_plan(self):
        with tempfile.TemporaryDirectory(dir=WORK) as d, mock.patch.object(proofs, "ensure", lambda: None):
            self.assertEqual(planner.make(d, d), ([], {}, {}))
            Path(d, "x.jsonl").write_text("")
            with self.assertRaisesRegex(schema.SchemaError, "did not finish writing"):  # else half a program would look like all of it
                planner.make(d, d)
        self.assertEqual(planner.plan_region(job("find", [])), (None, {}))

    def test_sets_of_bytes(self):
        """Tables that skip exactly the set, or none. There is no kernel for the empty set and for all bytes."""
        every, rng = frozenset(range(256)), random.Random(14)
        for bad in (frozenset(), every):
            with self.assertRaises(ValueError):
                kernels.tables(bad)
        sets = [frozenset([i]) for i in range(256)] + [every - {i} for i in range(256)] + [frozenset(range(a, b)) for a, b in ((0, 128), (128, 256), (0, 255), (1, 256), (127, 129), (48, 58))]
        sets += [frozenset(rng.sample(range(256), n)) for n in (2, 3, 4, 8, 64, 128, 250, 253, 254) for _ in range(12)] + [every - {a, b} for a, b in ((0, 255), (0, 128), (127, 128), (34, 92))]
        made = 0
        for s in sets:
            try:
                name, rows = kernels.tables(s)
            except ValueError:
                continue
            made += 1
            self.assertIn(name, kernels.CLASSES)
            self.assertTrue(all(len(r) == 16 for r in rows))
            self.assertEqual(kernels.skipped(name, rows), s)
        self.assertGreater(made, 256)

    def test_polynomials_without_a_kernel(self):
        """The planner says no. It died before, and with it the plans of all other loops."""
        for spec in ((24, "lsb", 0xABCDEF), (12, "msb", 0x80F), (128, "lsb", 5), (32, "lsb", 0), (8, "msb", 0x107), (32, "up", 7), (0, "lsb", 1)):
            with self.assertRaisesRegex(solver.Reject, "no kernel for a CRC"):
                proofs.compiled(spec)
            with self.assertRaises(solver.Reject):
                proofs.ensure_fold(spec)

    def test_a_tool_that_fails_says_why(self):
        with tempfile.TemporaryDirectory(dir=WORK) as d:
            so = Path(d, "libevis.so")
            so.write_bytes(b"no library")
            with mock.patch.dict(os.environ, EVIS_PLUGIN=str(so)), self.assertRaisesRegex(RuntimeError, r"opt does not make the kernels \(exit code \d+\): .*libevis\.so"):
                proofs.compiled()

    def test_arguments(self):
        with tempfile.TemporaryDirectory(dir=WORK) as d, mock.patch.dict(os.environ), mock.patch.object(proofs, "ensure", lambda: None):
            plan = f"{d}/plan.json"
            for bad, why in ((("/nonexistent", d, plan), "contracts: /nonexistent is not a folder"), ((d, "/nonexistent", plan), "survey: /nonexistent is not a folder"),
                             ((d, d, d), "outputs must be files"), ((d, d, "/nonexistent/plan.json"), "there is no folder /nonexistent"), ((d, d, plan, "--workers", "0"), "at least 1"), ((d, d), "required: plan")):
                code, said = ends(planner.main, *bad)
                self.assertEqual(code, 2, bad)
                self.assertIn(why, said)
                self.assertFalse(Path(plan).exists())
            code, said = ends(planner.main, d, d, plan)
            self.assertEqual((code, said.strip()), (None, "0 loops planned: {}"))
            self.assertEqual(json.loads(Path(plan).read_text())["entries"], [])

    def test_a_survey_of_other_kernels_is_refused(self):
        with tempfile.TemporaryDirectory(dir=WORK) as d:
            Path(d, "m.json").write_text(json.dumps({"kernels": "0" * 64, "functions": {}, "tables": {}, "hook": "optimizer_early"}))
            with self.assertRaisesRegex(SystemExit, "another plugin"):
                planner.surveys(d)
        for h in (None, "", "0" * 64):
            self.assertFalse(kernels.accepts_digest(h))


# -- safe prefixes ------------------------------------------------------------------------------------------------------

GOOD = {"form": "up", "test": "uge", "cut": True, "width": 64, "m": 1, "exact": True, "span": 0}


class Prefix(unittest.TestCase):
    def test_what_counts_as_proved(self):
        for good in (GOOD, {**GOOD, "form": "down", "test": "ule"}, {"form": "same", "cut": False, "width": 8}, {**GOOD, "exact": False, "span": 1024}, {**GOOD, "m": 1024}, {**GOOD, "width": 8, "m": 255}):
            self.assertTrue(prefix.covers(good), good)
        for bad in ({}, {"form": "same"}, {"form": "same", "width": 24}, *({**GOOD, "form": x} for x in ("sideways", "", None, 1, [])), *({k: v for k, v in GOOD.items() if k != gone} for gone in ("form", "width", "m", "exact", "span")),
                    *({**GOOD, "m": x} for x in (0, -1, 1025, "1", 1.0, None, True)), *({**GOOD, "width": x} for x in (0, 1, 24, 128, "64", None)),
                    *({**GOOD, "exact": False, "span": x} for x in (-1, 1025, None, "0")), {**GOOD, "span": 1}, {**GOOD, "exact": None}, {**GOOD, "width": 8, "m": 256}):
            self.assertFalse(prefix.covers(bad), bad)
        ok = {"way": "up", "stride": 1, "span": 1}
        self.assertTrue(prefix.ranges_covered(ok) and prefix.ranges_covered({**ok, "way": "down", "stride": 4096, "span": 1 << 22}))
        for bad in ({}, *({k: v for k, v in ok.items() if k != gone} for gone in ok), {**ok, "way": "both"}, {**ok, "stride": -1}, {**ok, "stride": 4097}, {**ok, "span": 0}, {**ok, "span": (1 << 22) + 1}, {**ok, "span": "1"}):
            self.assertFalse(prefix.ranges_covered(bad), bad)

    def test_predicates_match_the_direction(self):
        for way, accepted in (("up", {"eq", "uge", "ugt", "sge", "sgt"}), ("down", {"eq", "ule", "ult", "sle", "slt"})):
            for test in ("eq", "ne", "uge", "ugt", "sge", "sgt", "ule", "ult", "sle", "slt", "other", None):
                self.assertEqual(prefix.covers({**GOOD, "form": way, "test": test}), test in accepted, (way, test))
        for bad in (None, [], "up", 1):
            self.assertFalse(prefix.covers(bad))
            self.assertFalse(prefix.ranges_covered(bad))

    def test_a_log(self):
        row = {"function": "f", "applied": True, "vector": True, "forms": [GOOD], "ranges": [{"way": "up", "stride": 1, "span": 1}]}
        with tempfile.TemporaryDirectory(dir=WORK) as d:
            log = Path(d, "log.jsonl")
            for rows, bad, n in (([], 0, 0), ([row], 0, 2), ([row, {**row, "forms": [{**GOOD, "form": "sideways"}], "ranges": [{}]}], 2, 4), ([{**row, "applied": False, "vector": False, "forms": [{}]}], 0, 0)):
                log.write_text("".join(json.dumps(r) + "\n" for r in rows))
                self.assertEqual((len(prefix.from_log(log)[0]), prefix.from_log(log)[1]), (bad, n))
                self.assertEqual(ends(prefix.main, "--log", str(log))[0], bool(bad))

    def test_malformed_logs_are_errors(self):
        with tempfile.TemporaryDirectory(dir=WORK) as d:
            log = Path(d, "log.jsonl")
            for text in ("{", "null", "{}", '{"applied": true, "vector": true}', '{"applied": 0, "vector": false}'):
                log.write_text(text)
                code, said = ends(prefix.main, "--log", str(log))
                self.assertEqual(code, 2, text)
                self.assertIn(str(log), said)

    def test_no_question_is_no_proof(self):
        for args, why in ((("--only", "nosuchclaim"), "no claim has this"), (("--only", "room", "--part", "999/1000"), "no claims in this part"), (("--part", "9/4"), "0 <= I < N"), (("--part", "0/0"), "0 <= I < N"), (("--part", "x"), "0 <= I < N"), (("--part", "-1/2"), None), (("--log", "/nonexistent"), "no file")):
            with at_most(20):
                code, said = ends(prefix.main, *args)
            self.assertEqual(code, 2, args)
            self.assertIn(why or "error", said)

    def test_the_parts_are_all_of_it(self):
        names = [q.name for q in prefix.claims() + prefix.spoiled()]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(sorted(x for i in range(5) for x in names[i::5]), sorted(names))
        with at_most(60):
            code, said = ends(prefix.main, "--only", "room", "--part", "0/9")
        self.assertEqual((code, json.loads(said)["failed"]), (False, 0))

    def test_the_numbers_are_those_of_the_plugin(self):
        text = (ROOT / "llvm-plugin/evis/evis_seq_vec_prefix.cpp").read_text()
        for name, value in (("MaxStep", prefix.MAX_STEP), ("MaxSpan", prefix.MAX_SPAN), ("MaxStride", prefix.MAX_STRIDE), ("MaxTurns", prefix.MAX_TURNS)):
            written = re.search(rf"\b{name} = ([^;]+);", text)[1].replace("ull", "").replace("'", "")
            self.assertRegex(written, r"^[\d <]+$")
            self.assertEqual(eval(written), value, name)
        self.assertEqual(set(re.findall(r'"form", (?:"(\w+)"|Up \? "(\w+)" : "(\w+)")', text)), {("same", "", ""), ("", "up", "down")})  # the ones that `covers` knows

    def test_which_plugin(self):
        there, gone = Path(__file__), ROOT / "llvm-plugin/gone.sh"
        for asked, legacy, want in ((None, there, False), ("", there, False), ("0", there, False), ("1", there, True), (None, gone, True), ("", gone, True), ("1", gone, True), ("0", gone, None)):
            env = {k: v for k, v in os.environ.items() if k not in ("EVIS_USE_LIBEVIS", "EVIS_PLUGIN")} | ({} if asked is None else {"EVIS_USE_LIBEVIS": asked})
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(build, "LEGACY", legacy), mock.patch.object(build, "_built", lambda script: script.name):
                if want is None:
                    with self.assertRaisesRegex(SystemExit, "no gone.sh any more"):
                        build.plugin()
                else:
                    self.assertEqual(build.plugin(), build.EVIS.name if want else legacy.name, (asked, legacy.name))
        with mock.patch.dict(os.environ, EVIS_USE_LIBEVIS="1", EVIS_PLUGIN=str(LIBEVIS)):
            self.assertEqual(build.plugin(), str(LIBEVIS.resolve()))
        with mock.patch.dict(os.environ, EVIS_USE_LIBEVIS="1", EVIS_PLUGIN="/nonexistent.so"), self.assertRaisesRegex(SystemExit, "is not there"):
            build.plugin()

    def test_a_script_that_fails(self):
        with tempfile.TemporaryDirectory(dir=WORK) as d:
            script = Path(d, "build.sh")
            script.write_text("echo no compiler >&2; exit 1\n")
            with self.assertRaisesRegex(SystemExit, "build.sh: the plugin does not build\nno compiler"):
                build._built(script)

    def test_stamp(self):
        with tempfile.TemporaryDirectory(dir=WORK) as d:
            so = Path(d, "x.so")
            so.write_bytes(b"1")
            one = build.stamp(str(so))
            so.write_bytes(b"2")
            self.assertNotEqual(build.stamp(str(so)), one)
            Path(d, "x.so.key").write_text("key\n")
            self.assertEqual(build.stamp(str(so)), "key\n")

    def test_nothing_from_outside_steers_the_plugins(self):
        steers = {"PARE_VEC": "1", "PARE_VEC_MIN": "9", "PARE_X86_PLAN": "p", "PARE_CONTRACT_OUT": "c", "EVIS_PLAN": "p", "EVIS_ENGINES": "vec", "EVIS_LEGACY_ENV": "0", "EVIS_SURVEY": "s", "RUSTFLAGS": "-Cx"}
        stays = {"EVIS_SLOT_TICKET": "t", "EVIS_WORKERS": "2", "PARE_BUILD_JOBS": "2", "PATH": os.environ["PATH"]}
        with mock.patch.dict(os.environ, {**steers, **stays}):
            env = build.environment("native")
            self.assertEqual({k: env[k] for k in steers if k in env}, {})
            self.assertEqual({k: env.get(k) for k in stays}, stays)
            self.assertEqual({k: v for k, v in build.environment("all", PARE_VEC_MIN="3").items() if k.startswith("PARE_VEC")}, {"PARE_VEC": "1", "PARE_VEC_SCALAR": "1", "PARE_VEC_MIN": "3"})

    def test_libevis_does_all_of_it(self):
        """The programs of micro.rs through libevis.so alone: the same results, functions of their own, and no test in them that is not proved."""
        source, arms = Path(build.__file__).parent / "micro.rs", ("native", "vec", "all", "c")
        with tempfile.TemporaryDirectory(dir=WORK) as d, mock.patch.dict(os.environ, EVIS_USE_LIBEVIS="1", EVIS_PLUGIN=str(LIBEVIS)), mock.patch.object(build, "LEGACY", ROOT / "llvm-plugin/gone.sh"):
            d = Path(d)

            def run(arm):
                said = build.rustc(source, d / arm, arm, d / f"{arm}.jsonl")
                return said, subprocess.run([d / arm, "check", "1"], capture_output=True, text=True, check=True, timeout=120).stdout
            with ThreadPoolExecutor(2) as pool:
                got = dict(zip(arms, pool.map(run, arms)))
            self.assertGreater(len(got["native"][1].splitlines()), 30)
            self.assertFalse((d / "native.jsonl").exists())
            for arm in arms:
                self.assertEqual(got[arm][1], got["native"][1], arm)
                self.assertFalse([x for x in got[arm][0].splitlines() if any(s in x for s in build.SAYS)], arm)
                names = subprocess.run(["nm", d / arm], capture_output=True, text=True, check=True).stdout.splitlines()
                fast = [n for n in names if build.is_fast(n)]
                if arm == "native":
                    self.assertEqual(fast, [])
                    continue
                rows = [json.loads(x) for x in (d / f"{arm}.jsonl").read_text().splitlines()]
                self.assertGreater(sum(r["applied"] for r in rows), 20, arm)
                self.assertGreater(len(fast), 20, arm)
                bad, n = prefix.from_log(d / f"{arm}.jsonl")
                self.assertEqual(bad, [])
                self.assertGreater(n, 50)

    def test_a_copy_that_llvm_does_not_accept_is_dropped(self):
        """And what the plugin says about it is found, by the name that it has in libevis.so."""
        with tempfile.TemporaryDirectory(dir=WORK) as d, mock.patch.dict(os.environ, EVIS_USE_LIBEVIS="1", EVIS_PLUGIN=str(LIBEVIS)):
            said = build.rustc(Path(build.__file__).parent / "micro.rs", Path(d, "x"), "vec", Path(d, "log.jsonl"), PARE_VEC_FAULT="1")
            self.assertTrue([x for x in said.splitlines() if any(s in x for s in build.SAYS)], said[-500:])
            self.assertEqual(sum(json.loads(x)["applied"] for x in Path(d, "log.jsonl").read_text().splitlines()), 0)


# -- the reader of IR ---------------------------------------------------------------------------------------------------

WHOLE = """@t = constant [4 x i8] c"abc\\00"
%pair = type { i32, ptr }
declare i32 @g(i32 noundef, metadata, ...) #0
declare noundef { i32, i1 } @h(ptr captures(none) dereferenceable(8))
define internal noundef i32 @f(ptr noundef %p, i32 %n, <4 x i32> %v) unnamed_addr #0 personality ptr @g {
start:
  %a = load i32, ptr %p, align 4, !noundef !0
  %b = add nuw nsw i32 %a, 1
  %c = icmp samesign ult i32 %b, %n
  %q = getelementptr inbounds nuw i8, ptr %p, i64 4
  %x = atomicrmw volatile add ptr %p, i32 1 seq_cst, align 4
  %y = cmpxchg weak ptr %p, i32 0, i32 1 acquire monotonic, align 4
  %e = extractelement <4 x i32> %v, i64 1
  %s = shufflevector <4 x i32> %v, <4 x i32> poison, <2 x i32> <i32 0, i32 2>
  %z = select i1 %c, i32 %b, i32 -1
  %r = tail call noundef i32 (i32, metadata, ...) @g(i32 noundef %a, metadata !DIExpression(DW_OP_deref, 1)) #1 [ "deopt"(i32 1) ]
  %h = call { i32, i1 } @h(ptr noundef nonnull %p)
  %i = extractvalue { i32, i1 } %h, 0
  %j = freeze i32 %i
  %k = zext nneg i32 %j to i64
  store i32 %j, ptr %q, align 4
  br i1 %c, label %one, label %two, !prof !1
one:
  %m = phi i32 [ %a, %start ], [ %m, %one ]
  switch i32 %m, label %two [ i32 1, label %one
    i32 2, label %two ]
two:
  ret i32 %z
}
attributes #0 = { nounwind memory(argmem: read) }
!0 = !{}
!1 = !{!"branch_weights", i32 1, i32 2}
"""


class Reader(unittest.TestCase):
    def read(self, text):
        """The module, or None if it is refused. Nothing else may happen."""
        with at_most(3):
            try:
                return ll_text.Module(text)
            except ll_text.Unsupported:
                return None

    def test_the_whole(self):
        m = self.read(WHOLE)
        self.assertEqual((set(m.functions), set(m.declared)), ({"@f"}, {"@f", "@g", "@h"}))
        self.assertEqual(sum(map(len, m.functions["@f"].blocks.values())), 19)
        for c in cases.CASES:
            self.assertTrue(self.read(c.ir).functions, c.name)

    def test_what_went_round_for_ever(self):
        for text in ("declare ptr addrspace(1) @f()", 'define target("a.b") @f() {\n  ret void\n}', "declare strange", "define void @f() {\n  ret void", "define void @f() {", "@x", "@x: 1"):
            self.assertIsNone(self.read(text), text)
        for text in ("%x = atomicrmw add i32 1", "%x = atomicrmw", "call void @g(metadata !1", "call void @g(metadata !DIExpression(1, 2)", "call void @g(metadata"):  # one that nobody can read does not take the others with it
            (bad, end), = self.read(f"define void @f(ptr %p) {{\n  {text}\n  ret void\n}}").functions["@f"].blocks.values()
            self.assertEqual((bad.op, end.op), ("?", "ret"), text)

    def test_only_lookahead_can_return_eof(self):
        reader = ll_text.Reader(None, "i8")
        self.assertEqual(reader.next(), "i8")
        self.assertEqual(reader.peek(), "")
        with self.assertRaises(ll_text.Unsupported):
            reader.next()
        self.assertIsNone(self.read("attributes #0 = { memory( ) }"))
        self.assertIsNone(self.read("declare i32 @f(ptr dereferenceable(8"))
        broken = self.read("define void @f() {\n  br label\n}")
        self.assertEqual(next(iter(broken.functions["@f"].blocks.values()))[0].op, "?")

    def test_cut_off_anywhere(self):
        lines, refused = WHOLE.splitlines(), 0
        for i, line in enumerate(lines):
            for n in range(1, len(ll_text.tokens(line))):
                for part in (" ".join(ll_text.tokens(line)[:n]), " ".join(ll_text.tokens(line)[n:])):
                    m = self.read("\n".join([*lines[:i], part, *lines[i + 1:]]) + "\n")
                    refused += m is None or any(x.op == "?" for f in m.functions.values() for b in f.blocks.values() for x in b)
        self.assertGreater(refused, 150)
        for n in range(len(lines)):
            self.read("\n".join(lines[:n]) + "\n")

    def test_words_in_other_places(self):
        rng, lines = random.Random(14), WHOLE.splitlines()
        words = sorted({t for x in lines for t in ll_text.tokens(x)})
        for _ in range(1500):
            i = rng.randrange(len(lines))
            t = ll_text.tokens(lines[i])
            if t:
                t[rng.randrange(len(t))] = rng.choice(words)
                self.read("\n".join([*lines[:i], " ".join(t), *lines[i + 1:]]) + "\n")

    def test_libevis_writes_the_same_contracts(self):
        """What is left when the plugin of its own is gone"""
        def strip(contracts):
            return [{k: v for k, v in c.items() if k != "metadata"} for c in contracts]
        some = [c for c in cases.CASES if c.dead][:4] + [c for c in cases.CASES if not c.dead][:4]
        for c in some:
            new = pipeline.extract(c.ir, LIBEVIS)
            self.assertTrue(pipeline.judged(new), c.name)
            if (ROOT / "llvm-plugin/build.sh").is_file():
                self.assertEqual(strip(new), strip(pipeline.extract(c.ir, old_contract_plugin())), c.name)
        baseline = strip(pipeline.extract(some[0].ir, LIBEVIS))
        with mock.patch.dict(os.environ, EVIS_ENGINES="none", PARE_CONTRACT_MAX="0", EVIS_CONTRACT_MODE="off", EVIS_LEGACY_ENV="0"):
            self.assertEqual(strip(pipeline.extract(some[0].ir, LIBEVIS)), baseline)

    def test_which_plugin_writes_contracts(self):
        with tempfile.TemporaryDirectory(dir=WORK) as d, mock.patch.object(pipeline, "ROOT", Path(d)):
            (Path(d) / "llvm-plugin").mkdir()
            with self.assertRaisesRegex(SystemExit, "neither build.sh nor build_evis.sh"):
                pipeline.plugin()
            (Path(d) / "llvm-plugin/build_evis.sh").write_text("echo /new.so\n")
            self.assertEqual(pipeline.plugin(), Path("/new.so"))
            (Path(d) / "llvm-plugin/build.sh").write_text("echo /old.so\n")
            self.assertEqual(pipeline.plugin(), Path("/old.so"))
            (Path(d) / "llvm-plugin/build.sh").write_text("echo no compiler >&2; exit 3\n")
            with self.assertRaisesRegex(SystemExit, "build.sh: the plugin does not build\nno compiler"):
                pipeline.plugin()

    def test_the_audit_asks_before_it_deletes(self):
        with tempfile.TemporaryDirectory(dir=WORK) as d, mock.patch.object(train_audit, "OUT", Path(d, "audit")):
            (Path(d) / "audit").mkdir()
            (Path(d) / "audit/results.json").write_text("{}")
            for args, why in ((("build",), "build needs --old FILE"), (("build", "--old", "/nonexistent.so"), "/nonexistent.so is no file"), (("build", "--old", d), "is no file"), (("refine",), "needs the name of a crate"),
                              (("prove", "--part", "0/2"), "1 <= I <= N"), (("prove", "--part", "3/2"), "1 <= I <= N"), (("prove", "--part", "x"), "1 <= I <= N"), (("nothing",), "invalid choice")):
                with mock.patch.dict(os.environ):
                    code, said = ends(train_audit.main, *args)
                self.assertEqual(code, 2, args)
                self.assertIn(why, said)
            inside = Path(d, "audit/old.so")
            inside.write_bytes(b"old")
            code, said = ends(train_audit.main, "build", "--old", str(inside))
            self.assertEqual(code, 2)
            self.assertIn("outside", said)
            self.assertEqual(inside.read_bytes(), b"old")
            Path(d, "old.so").write_text("")
            with mock.patch.object(pipeline, "plugin", side_effect=SystemExit("does not build")), mock.patch.dict(os.environ), mock.patch.dict(sys.modules, runtime_bench=mock.MagicMock()):
                self.assertEqual(ends(train_audit.main, "build", "--old", f"{d}/old.so")[0], "does not build")
            with mock.patch.object(pipeline, "plugin", return_value=Path(d, "missing.so")), mock.patch.dict(os.environ):
                self.assertIn("did not produce", ends(train_audit.main, "build", "--old", f"{d}/old.so")[0])
            self.assertEqual(Path(d, "audit/results.json").read_text(), "{}")


@functools.lru_cache(None)
def old_contract_plugin():
    return subprocess.run(["bash", ROOT / "llvm-plugin/build.sh"], capture_output=True, text=True, check=True).stdout.strip()


# -- the command ----------------------------------------------------------------------------------------------------------

class Command(unittest.TestCase):
    """What `evis` says when something is wrong. evis_cli/cli.py does not exist, the command is evis_cli/main.py."""

    @classmethod
    def setUpClass(cls):
        cls.d = Path(tempfile.mkdtemp(dir=WORK, prefix="command-"))
        cls.addClassCleanup(shutil.rmtree, cls.d)

    def evis(self, *args, **env):
        clean = {k: v for k, v in os.environ.items() if not k.startswith("EVIS_") or k.startswith("EVIS_SLOT")}
        clean.update(EVIS_PYTHON=sys.executable, EVIS_PROOF_CACHE=str(self.d / "cache"), EVIS_CACHE_KEY=str(self.d / "key"))
        r = subprocess.run([ROOT / "bin/evis", *map(str, args)], cwd=self.d, capture_output=True, text=True,
                           stdin=subprocess.DEVNULL, timeout=120, env={**clean, **env})
        return r.returncode, r.stdout + r.stderr

    def each(self, rows):
        """rows of (arguments, environment, exit code, something that it says)"""
        with ThreadPoolExecutor(2) as pool:
            got = list(pool.map(lambda r: self.evis(*r[0], **r[1]), rows))
        for (args, _, code, why), (is_, said) in zip(rows, got):
            with self.subTest(args):
                self.assertEqual(is_, code, said[-400:])
                self.assertIn(why, said)
                self.assertNotIn("Traceback", said)

    def test_a_plan_that_is_none(self):
        plans = {"empty": b"", "list": b"[]", "null": b"null", "number": b"1", "latin": b"\xff\xfe{}", "deep": b"[" * 100000, "half": b'{"schema": "evis.plan.v1"', "odd": b'{"schema": "evis.plan.v1", "stage2_lowering": 3}',
                 "nan": b'{"schema": NaN}', "none": b"{}", "other": b'{"schema": "evis.plan.v9"}'}
        for name, data in plans.items():
            (self.d / name).write_bytes(data)
        said = {"empty": "not JSON", "list": "not an object", "null": "not an object", "number": "not an object", "latin": "not JSON", "deep": "not JSON", "half": "not JSON", "nan": "not a JSON number"}
        self.each([(("plan-verify", name), {}, 1, said.get(name, "")) for name in plans] + [(("plan-verify", "nothere"), {}, 1, "No such file"), (("plan-verify", "."), {}, 1, "Is a directory"), (("plan-verify",), {}, 2, "required")])

    def test_words_that_it_does_not_know(self):
        self.each([((), {}, 2, "evis"), (("frobnicate",), {}, 2, "no command frobnicate"), (("version", "--nope"), {}, 2, "unrecognized arguments"), (("cache",), {}, 2, "required"), (("cache", "clear"), {}, 2, "say what to clear"),
                   (("cache", "prune", "--max-gb", "nan"), {}, 2, "--max-gb"), (("cache", "prune", "--max-gb=-1"), {}, 2, "--max-gb"), (("help",), {}, 0, "plan-verify"), (("version", "--json"), {}, 0, "evis.plan.v1")])

    def test_blind_splits_are_refused_before_anything_is_read(self):
        from evis_cli import main
        with mock.patch.object(main, "_tool", side_effect=AssertionError("unexpected benchmark dispatch")):
            for args in (("--split", "val3"), ("--split=val4",)):
                code, said = ends(main.bench, *args)
                self.assertEqual(code, 2)
                self.assertIn("The other splits are blind", said)

    def test_a_program_that_cannot_be_audited(self):
        (self.d / "prog").write_bytes(b"\x7fELF")
        self.each([(("audit", "prog"), {}, 1, "neither ELF nor an archive"), (("audit", "nothere"), {}, 1, "No such file"), (("audit", "."), {}, 1, "Is a directory"), (("audit",), {}, 2, "required")])

    def test_locks_that_are_damaged(self):
        shutil.copy("/bin/true", self.d / "true")
        self.assertNotEqual(self.evis("audit", "true")[0], 0)
        for text in (b"", b"{", b"[]", b"{}", b"null", b'{"schema": 1, "applied": 5}', b"\xff\xfe"):
            (self.d / "true.evis-lock.json").write_bytes(text)
            code, said = self.evis("audit", "true")
            self.assertNotEqual(code, 0, (text, said))
            self.assertNotIn("Traceback", said, text)

    def test_a_plugin_that_is_missing(self):
        gone = str(self.d / "no.so")
        self.each([(("build",), {"EVIS_PLUGIN": gone, "EVIS_BACKEND": "libevis"}, 1, "build it with: bash"), (("version",), {"EVIS_PLUGIN": gone}, 0, "backend")])

    def test_the_exit_code_of_cargo_is_passed_on(self):
        cargo = self.d / "cargo.sh"
        for code in (0, 1, 101):
            cargo.write_text(f"#!/bin/sh\nexit {code}\n")
            cargo.chmod(0o755)
            self.assertEqual(self.evis("build", EVIS_PLUGIN=str(LIBEVIS), CARGO=str(cargo))[0], code)


if __name__ == "__main__":
    unittest.main()
