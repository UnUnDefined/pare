#!/usr/bin/env python3
"""What a kept plan depends on, one plan out of another, and what dev84.py says before and after it compiles.

    python3 -B tools/test_evis_infra5.py [Class.test ...]

`Keys` edits a copy of this checkout. `Flavours` compiles seven loops for two processors, plans both and lets libevis.so carry the plans out.
"""
import contextlib
import functools
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import test_evis_e2_adapters as e2  # noqa: E402
import test_evis_wg0b_dev84_speed as speed  # noqa: E402
from evis_bench import dev84, dev84_cache as dc  # noqa: E402
from evis_cli import driver  # noqa: E402
from evis_opt import _context, arbiter, plan, plan_schema as ps, seq  # noqa: E402

FAST = os.environ.get("EVIS_TEST_TIER") == "fast"
EARLY = _context.EARLY

# -- the keys -----------------------------------------------------------------------------------------------------------------

PROBE = r"""
import json, pathlib, sys
sys.path.insert(0, "tools")
from evis_bench import dev84_cache as dc
from evis_opt import _context
root = pathlib.Path.cwd()

def keys():
    for m in [m for m in list(sys.modules.values()) if str(getattr(m, "__file__", None) or "").startswith(str(root / "tools"))]:
        for name, f in list(vars(m).items()):
            if name != "_names" and callable(getattr(f, "cache_clear", None)):  # that one looks at the time of the file by itself
                f.cache_clear()
    return [dc.planner_code(), _context.code(), _context.native()]
out = [keys()]
for edits in json.load(sys.stdin):
    before = {f: (root / f).read_bytes() if (root / f).exists() else None for f, _, _ in edits}
    for f, old, new in edits:
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        text = (before[f] or b"").decode()
        assert old in text, (f, old)
        (root / f).write_text(text.replace(old, new, 1) if old else text + new)
    out.append(keys())
    for f, x in before.items():
        (root / f).unlink() if x is None else (root / f).write_bytes(x)
out.append(keys())
print(json.dumps(out))
"""


class Keys(unittest.TestCase):
    """Edits in a copy of the checkout, and which of the two keys change: that of a whole plan, and that of an answer about a loop."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = speed.folder()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        shutil.copytree(TOOLS, cls.root / "tools", ignore=shutil.ignore_patterns("pare_bench", "__pycache__", "target", "*.so"))
        shutil.copytree(ROOT / "llvm-plugin", cls.root / "llvm-plugin", ignore=shutil.ignore_patterns("__pycache__", "*.so"))
        (cls.root / "tools/pare_bench").symlink_to(TOOLS / "pare_bench")  # only imported, never copied

    def ask(self, *edits):
        """[(did planner_code change, did code() change, names in native() that changed)], one for each of `edits`: lists of (file, old text or "" for the end, new text)"""
        r = subprocess.run([sys.executable, "-B", "-c", PROBE], cwd=self.root, input=json.dumps(edits), capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        first, *rest, last = json.loads(r.stdout)
        self.assertEqual(first, last, "an edit was not taken back")
        return [(x[0] != first[0], x[1] != first[1], sorted(k for k in x[2] if x[2][k] != first[2][k])) for x in rest]

    def test_a_what_no_planner_loads_does_not_count(self):
        files = ["llvm-plugin/pare_x86_lower.cpp", "llvm-plugin/pare_x86_pixel.cpp", "llvm-plugin/build_evis.sh", "llvm-plugin/build_x86_lower.sh", "llvm-plugin/evis/evis_plan.cpp", "llvm-plugin/evis/evis_vec.cpp",
                 "llvm-plugin/evis/evis_hints.cpp", "llvm-plugin/evis/evis_common.h", "tools/pare_x86_egraph/search.py", "tools/pare_x86_cegis_vec/new.py", "tools/pare_x86opt_certs.py", "tools/test_evis_dev84.py",
                 "tools/pare_opt_x86/test_new.py", "tools/evis_bench/dev84.py", "tools/evis_test.py", "tools/evis_bench/corpus_tiers.json"]
        self.assertFalse((TOOLS / "pare_x86_egraph").exists(), "somebody has written it, so it needs another name here")
        for f, got in zip(files, self.ask(*[[(f, "", "\n# an edit\n" if f.endswith((".py", ".sh")) else "\n// an edit\n")] for f in files])):
            self.assertEqual(got, (False, False, []), f)

    def test_b_what_a_planner_loads_does(self):
        files = ["tools/evis_opt/vec.py", "tools/evis_opt/seq.py", "tools/evis_opt/hints.py", "tools/evis_opt/_context.py", "tools/evis_opt/plan_schema.py", "tools/evis_contract/router.py", "tools/evis_cache/smt_cache.py",
                 "tools/pare_opt_x86_ext/planner.py", "tools/pare_opt_x86/proofs.py", "tools/pare_opt_parsers/kernels.py", "tools/pare_opt_hints/planner.py", "tools/pare_opt_pixel/planner.py", "tools/pare_contract/schema.py",
                 "tools/pare_x86_core/__init__.py", "tools/kernel.py", "tools/evis_accel/src/lib.rs"]
        for f, got in zip(files, self.ask(*[[(f, "", "\n# an edit\n" if f.endswith(".py") else "\n// an edit\n")] for f in files])):
            self.assertEqual(got, (True, True, []), f)

    def test_c_what_only_puts_the_plan_together(self):
        files = ["tools/evis_opt/arbiter.py", "tools/evis_opt/adapters.py", "tools/evis_opt/types.py", "tools/evis_opt/plan.py", "tools/evis_cli/driver.py"]
        self.assertEqual(sorted(f[6:] for f in files), sorted(_context.AFTERWARDS))
        for f, got in zip(files, self.ask(*[[(f, "", "\n# an edit\n")] for f in files])):
            self.assertEqual(got, (True, False, []), f)

    def test_d_what_is_read_from_the_plugins(self):
        native, marker = "llvm-plugin/", re.search(r"^SEQ_IR=\S+", (ROOT / "llvm-plugin/build_evis.sh").read_text(), re.M)[0]
        got = self.ask([(native + "evis/evis_seq_kernels.inc", "", "\n// an edit\n")], [(native + "build_evis.sh", marker, marker + "0")], [(native + "pare_x86_ext.cpp", "", "\n// an edit\n")],
                       [(native + "evis/evis_vec_symbolic.cpp", "", "\n// an edit\n")])
        self.assertEqual(got, [(True, False, ["seq"]), (True, False, ["seq"]), (True, False, ["x86_ext"]), (False, False, [])])

    def test_e_a_planner_that_is_new(self):
        """It counts from the moment somebody loads it, also inside a function, by its name, or only from a file in AFTERWARDS."""
        new, edit = "tools/pare_x86_egraph/search.py", "X = 1\n"
        ways = [("tools/evis_opt/vec.py", "\nfrom pare_x86_egraph import search\n"), ("tools/pare_opt_x86/planner.py", "\ndef later():\n    import pare_x86_egraph.search\n"),
                ("tools/evis_opt/seq.py", "\nLATER = 'pare_x86_egraph.search'\n"), ("tools/evis_opt/adapters.py", "\nfrom pare_x86_egraph import search\n")]
        for f, text in ways:
            r = subprocess.run([sys.executable, "-B", "-c", PROBE.replace("out = [keys()]", "EDITS = json.load(sys.stdin)\nfor f, _, t in EDITS.pop(0):\n    (root / f).parent.mkdir(exist_ok=True)\n    open(root / f, 'a').write(t)\nout = [keys()]")
                                .replace("in json.load(sys.stdin)", "in EDITS")], cwd=self.root, input=json.dumps([[(f, "", text), (new, "", edit)], [(new, "", "Y = 2\n")]]), capture_output=True, text=True)
            shutil.copy2(ROOT / f, self.root / f), shutil.rmtree(self.root / "tools/pare_x86_egraph")
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            a, b, c = json.loads(r.stdout)
            self.assertEqual((a == c, a[0] != b[0], a[1] != b[1]), (True, True, True), f)

    def test_f_the_lists_say_what_the_planners_do(self):
        self.assertEqual(_context.NEUTRAL.pattern, dc.NEUTRAL.pattern, "the two lists have to stay the same")
        calls = set(re.findall(r'_context\.depends\(ctx, survey / "(\w+)"', "".join(f.read_text() for f in (TOOLS / "evis_opt").glob("*.py"))))
        self.assertLessEqual(calls, set(_context.READS))
        loads = {f.parent.name for f in _context.sources() if "-load-pass-plugin" in f.read_text(errors="replace") and f != Path(_context.__file__)}
        self.assertEqual(loads, {"pare_opt_x86", "pare_opt_parsers", "pare_opt_x86_ext"}, "another planner runs libevis.so: it belongs into LOADS_PLUGIN")
        self.assertTrue(_context.blind_to_target())
        names = {f.relative_to(ROOT).as_posix() for f in _context.sources()}
        self.assertFalse([n for n in names if "/pare_bench/" in n or "/test_" in n or n.startswith("llvm-plugin")])


class Depends(e2.Case):
    def setUp(self):
        super().setUp()
        for part in _context.READS:
            self.put(part, hook=EARLY, functions={"f": e2.IR}, tables={})
        self.so = self.plugin()
        os.environ["EVIS_PLUGIN"] = str(self.so)
        self.ctx = _context.load(self.write(e2.reads("f", 1)))

    def changed(self):
        now = {f: _context.depends(self.ctx, self.survey / f) for f in _context.READS}
        before, self.before = getattr(self, "before", now), now
        for f in now:  # what is known about a loop goes with what is known about all
            self.assertEqual(now[f] != before[f], now[f].of(("f", EARLY, 1)) != before[f].of(("f", EARLY, 1)) if f != "hints" else now[f] != before[f], f)
        return {f for f in now if now[f] != before[f]}

    def test_the_bytes_of_the_plugin(self):
        self.assertEqual(self.changed(), set())
        self.so.write_bytes(b"\x7fELF, built again with another word in a log")
        self.assertEqual(self.changed(), {"seq", "parsers", "subset_scan.jsonl", "vec"})
        (self.so.parent / "obj/gen/evis_digests.cpp").write_text(f'const char *evisVecSourceKey() {{ return "{"e" * 64}"; }}\nconst char *evisSeqKernelDigest() {{ return "{e2.SEQ}"; }}\n')
        self.assertEqual(self.changed(), _context.CHECKS_DIGEST)

    def test_everything_else(self):
        self.changed()
        for name, value, who in (("EVIS_DISCOVERY_MODE", "compile", set(_context.READS)), ("PARE_SOMETHING_NEW", "1", set(_context.READS)), ("EVIS_WORKERS", "7", set()), ("EVIS_KEEP", "/x", set())):
            os.environ[name] = value
            self.assertEqual(self.changed(), who, name)
        said = _context.native()
        for name in said:
            with mock.patch.object(_context, "native", lambda: {**said, name: "another"}):  # noqa: B023
                self.assertEqual(self.changed(), {f for f, x in _context.READS.items() if name in x}, name)
            self.changed()
        real = _context._hashed
        with mock.patch.object(_context, "_hashed", lambda paths, root=None: "another" if len(paths) == len(_context.AFTERWARDS) else real(paths, root)):
            self.assertEqual(self.changed(), _context.MAKES_COSTS)
        self.changed()
        with mock.patch.object(_context, "code", lambda: "another"):
            self.assertEqual(self.changed(), set(_context.READS))


# -- one plan out of another ----------------------------------------------------------------------------------------------------

def call(callee):
    return {"kind": "fn_call", "callee": callee, "guard": 0, "selectors": [], "returns": [], "outs": [], "args": [], "exits": [], "reads": [], "writes": [], "can_panic": False, "callee_bounded": True}


class PerLoop(e2.Case):
    """Two builds with other processor features: every fingerprint is another one, and of six functions one has another loop."""
    NAMES = [(f"f{i}", EARLY, 1) for i in range(6)]

    def setUp(self):
        super().setUp()
        del os.environ["EVIS_NO_PROOF_CACHE"]

    def build(self, name, features, *regions):
        """(context, folder of the survey, {function: fingerprint}) of one build"""
        contracts, survey = self.d / name / "contracts", self.d / name / "survey/seq"
        for r in regions:
            r["metadata"]["target"] = {"cpu": "native", "features_attribute": features, "enabled": features.split(",")}
        e2.write_lines(contracts / "a.jsonl", [*regions, {"schema": e2.schema.SUMMARY}])
        prints = {f: dc.digest(f, features, name) for f in sorted({r["metadata"]["function"] for r in regions})}
        survey.mkdir(parents=True)
        (survey / "a.json").write_text(json.dumps({"kernels": "x", "module": "m", "hook": EARLY, "functions": prints, "tables": {}}))
        return _context.load(contracts), survey, prints

    def six(self, name, features, last=1, **more):
        return self.build(name, features, *[e2.reads(f"f{i}", 1, **(more if i == 5 else {})) for i in range(5)], e2.reads("f5", last, **more))

    def ask(self, build, names=None, find=("f0", "f1", "f5"), also=None, **more):
        """(answers, the names that the planner was asked about). `also`: a function whose fingerprint is in every answer too"""
        ctx, survey, prints = build
        asked = []

        def work(missing):
            asked.extend(n[0] for n in missing)
            return {n: [[{"function": n[0], "ir": prints[n[0]], "header": 1}, {"why": f"in {prints[n[0]]}", "also": prints.get(also)}]] for n in missing if n[0] in find}
        got = _context.remembered("test", lambda: _context.depends(ctx, survey), names or [(f, EARLY, 1) for f in sorted(prints)], work, cache_missing=True, **more)
        return got, asked

    def test_only_what_differs_is_asked_again(self):
        wall, count = self.six("wall64", "+gfni,+avx2"), self.six("count", "-gfni,+avx2", last=2)
        self.assertFalse(set(wall[2].values()) & set(count[2].values()))
        first, asked = self.ask(wall)
        self.assertEqual(asked, [f"f{i}" for i in range(6)])
        second, asked = self.ask(count)
        self.assertEqual(asked, ["f5"], "five loops are the same, found or not")
        with mock.patch.dict(os.environ, {"EVIS_NO_PROOF_CACHE": "1"}):
            scratch, asked = self.ask(count)
        self.assertEqual(len(asked), 6)
        self.assertEqual(second, scratch, "what a planner says who knows nothing")
        self.assertEqual({x[0][0]["ir"] for x in second.values()}, {count[2][f] for f in ("f0", "f1", "f5")}, "with the fingerprints of this build")
        self.assertEqual({x[0][0]["ir"] for x in first.values()}, {wall[2][f] for f in ("f0", "f1", "f5")})
        self.assertEqual((self.ask(wall), self.ask(count)), ((first, []), (second, [])))

    def test_a_callee_that_differs(self):
        def build(name, features, step):
            low = e2.region("low", 1, [e2.const(1, 1), e2.const(64, step)])
            return self.build(name, features, low, e2.region("mid", 1, [e2.const(1, 1)], effects=[call("low#L1")]), e2.region("top", 1, [e2.const(1, 1)], effects=[call("mid#L1")]), e2.region("alone", 1, [e2.const(1, 1)]))
        self.ask(build("a", "+gfni", 1), find=("top",))
        self.assertEqual(self.ask(build("b", "-gfni", 1), find=("top",))[1], [])
        self.assertEqual(self.ask(build("c", "-gfni", 2), find=("top",))[1], ["low", "mid", "top"], "a loop also depends on what it calls, however deep")

    def test_a_table_and_the_blocks_of_a_loop(self):
        a, b, c = (self.six(n, f) for n, f in (("a", "+gfni"), ("b", "-gfni"), ("c", "-gfni,x")))
        for (_, survey, _), table, block in ((a, "00", "features +gfni"), (b, "01", "features +gfni"), (c, "00", "features -gfni")):
            m = json.loads((survey / "a.json").read_text())
            m.update(tables={"T": table}, loops=[{"function": "f3", "turn": "t"}], turns={"t": {"blocks": [{"name": "b0"}]}})
            (survey / "a.json").write_text(json.dumps(m)), (survey / "a.ll").write_text(block)
        self.ask(a)
        self.assertEqual(len(self.ask(b)[1]), 6, "nobody knows who reads a table")
        self.assertEqual(self.ask(c)[1], ["f3"], "LLVM compiles these blocks for the processor")

    def test_an_answer_without_an_end_is_not_kept(self):
        wall, count = self.six("wall64", "+gfni"), self.six("count", "-gfni")
        self.ask(wall, whole=lambda: False)
        self.assertEqual(len(self.ask(count)[1]), 6)

    def test_but_the_other_build_of_the_same_run_gets_it(self):
        """And its plan says that somebody ran out of time. The next run asks again."""
        wall, count = self.six("wall64", "+gfni"), self.six("count", "-gfni", last=2)
        self.addCleanup(_context.LATE.clear)
        chain = self.d / "chain"
        chain.mkdir()
        with mock.patch.dict(os.environ, {"EVIS_DEV84_CHAIN": str(chain)}):
            self.ask(wall, whole=lambda: False)
            self.assertFalse(_context.LATE, "the planner says it by itself, with `whole`")
            got, asked = self.ask(count)
            self.assertEqual((asked, _context.LATE), (["f5"], {"test"}))
            self.assertEqual({x[0][0]["ir"] for x in got.values()}, {count[2][f] for f in ("f0", "f1", "f5")})
            for f in chain.rglob("*.json"):  # signed like everything else
                f.write_text(f.read_text().replace("why", "how"))
            with self.quiet():
                self.assertEqual(self.ask(count)[1], [f"f{i}" for i in range(6) if i in (0, 1)], "one that was changed is not used")
        shutil.rmtree(self.d / "cache")
        self.ask(wall, whole=lambda: False)
        with mock.patch.dict(os.environ, {"EVIS_DEV84_CHAIN": str(self.d / "gone")}):
            self.assertEqual(len(self.ask(count)[1]), 6, "nothing is left of it")

    def test_an_answer_about_two_functions_is_not_kept(self):
        """Its key says nothing about the second one, and in another build that has another fingerprint."""
        wall, count = self.six("wall64", "+gfni"), self.six("count", "-gfni")
        self.ask(wall, also="f3")
        got, asked = self.ask(count, also="f3")
        self.assertEqual(asked, ["f0", "f1", "f5"], "that f3 has nothing is known")
        self.assertEqual({x[0][1]["also"] for x in got.values()}, {count[2]["f3"]})

    def test_a_planner_that_looks_at_the_features(self):
        wall, count = self.six("wall64", "+gfni"), self.six("count", "-gfni")
        with mock.patch.object(_context, "blind_to_target", lambda: False):
            self.ask(wall)
            self.assertEqual(len(self.ask(count)[1]), 6)

    def test_marks(self):
        self.assertEqual(_context._filled(_context._numbered(["a" * 64, {"b" * 64: 1}], ("a" * 64, "b" * 64)), ("c" * 64, "d" * 64)), ["c" * 64, {"d" * 64: 1}])
        self.assertIsNone(_context._numbered(["<ir 0>"], ()), "a text that looks like a mark is not kept")
        self.assertIsNone(_context._filled(["<ir 1>"], ("a" * 64,)))


LOOPS = r'''#![crate_type = "lib"]
const HEX: &[u8; 16] = b"0123456789abcdef";
const fn table(p: u32) -> [u32; 256] { let mut t = [0u32; 256]; let mut i = 0; while i < 256 { let mut c = i as u32; let mut k = 0; while k < 8 { c = if c & 1 != 0 { p ^ (c >> 1) } else { c >> 1 }; k += 1; } t[i] = c; i += 1; } t }
static T32: [u32; 256] = table(0xEDB88320);
#[no_mangle] pub fn hex_encode(d: &mut [u8], s: &[u8]) { for (o, &b) in d.chunks_exact_mut(2).zip(s) { o[0] = HEX[(b >> 4) as usize]; o[1] = HEX[(b & 15) as usize]; } }
#[no_mangle] pub fn sum(s: &[u8]) -> u32 { s.iter().fold(7u32, |a, &b| a.wrapping_mul(31) ^ b as u32) }
#[no_mangle] pub fn crc32_table(mut c: u32, s: &[u8]) -> u32 { for &b in s { c = T32[((c ^ b as u32) & 255) as usize] ^ (c >> 8); } c }
#[no_mangle] pub fn adler_lanes(a: &mut [u32; 4], b: &mut [u32; 4], s: &[u8]) { let (mut x, mut y) = (*a, *b); for q in s.chunks_exact(4) { for j in 0..4 { x[j] = x[j].wrapping_add(q[j] as u32); y[j] = y[j].wrapping_add(x[j]); } } *a = x; *b = y; }
#[no_mangle] pub fn csv_field(s: &[u8]) -> usize { for (i, &b) in s.iter().enumerate() { if b == b',' || b == b'\n' || b == b'\r' || b == b'"' { return i; } } s.len() }
#[no_mangle] pub fn line(s: &[u8]) -> usize { for (i, &b) in s.iter().enumerate() { if b == b'\n' || b == b'\r' || b == 0 { return i; } } s.len() }
const STOP: [u8; 4] = if cfg!(target_feature = "gfni") { *b"<>&;" } else { *b"{}[]" };
#[no_mangle] pub fn differs(s: &[u8]) -> usize { for (i, &b) in s.iter().enumerate() { if b == STOP[0] || b == STOP[1] || b == STOP[2] || b == STOP[3] { return i; } } s.len() }
'''
FUNCTIONS = set(re.findall(r"pub fn (\w+)", LOOPS))


@unittest.skipIf(FAST, "proves kernels, that is for the full tier")
@unittest.skipUnless(driver.plugin_path().is_file(), "libevis.so is not built")
class Flavours(e2.Case):
    """The real way: rustc, the survey of libevis.so, all planners, the arbiter, and the plugin again with the plan."""

    def setUp(self):
        so = driver.plugin_path().resolve()
        super().setUp()
        del os.environ["EVIS_NO_PROOF_CACHE"]
        os.environ["EVIS_PLUGIN"] = str(so)
        self.back = driver.Libevis()
        (self.d / "loops.rs").write_text(LOOPS)
        for flavour in ("wall64", "count"):
            env = self.back.survey_env(self.d / flavour)
            for p in env.values():
                if isinstance(p, Path):
                    p.mkdir(parents=True)
            self.rustc(flavour, env)

    def rustc(self, flavour, env):
        clean = {k: v for k, v in os.environ.items() if not k.startswith(("EVIS_", "PARE_"))}
        r = subprocess.run(["rustc", "--edition=2021", "-Copt-level=3", "-Ccodegen-units=1", "--emit=obj", *dc.FLAVOURS[flavour], *self.back.flags, "-o", self.d / "loops.o", self.d / "loops.rs"],
                           env={**clean, **{k: str(v) for k, v in env.items()}}, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        return r.stderr

    def plan(self, flavour, cache):
        """(plan.json, functions that a planner was asked about, seconds)"""
        asked, real, out, start = set(), _context.remembered, self.d / f"{flavour}-{cache}.json", time.monotonic()

        def watched(kind, about, names, work, **more):
            at = 1 if kind == "evis-opt-hints" else 0
            return real(kind, about, names, lambda missing: (asked.update(n[at] for n in missing), work(missing))[1], **more)
        with mock.patch.dict(os.environ, {"EVIS_PROOF_CACHE": str(self.d / cache)}), mock.patch.object(_context, "remembered", watched), self.quiet():
            plan.make(self.d / flavour / "contracts", self.d / flavour / "survey", out, int(os.environ.get("EVIS_WORKERS") or 2))
        return out, asked & FUNCTIONS, time.monotonic() - start

    def carried_out(self, flavour, made):
        """({function: kind} that the plugin has lowered, what it said on stderr)"""
        log = self.d / "log.jsonl"
        log.unlink(missing_ok=True)
        said = self.rustc(flavour, {"EVIS_PLAN": made, "EVIS_LOG": log, "EVIS_LEGACY_ENV": "0", "EVIS_ENGINES": "all", "EVIS_ANTI_SLP": "auto"})
        return {x["function"]: x["kind"] for x in driver.rows(log) if x.get("action") == "lowered"}, said

    def test_count_after_wall64_is_count_from_nothing(self):
        wall, asked, cold = self.plan("wall64", "shared")
        self.assertEqual(asked, FUNCTIONS)
        count, asked, warm = self.plan("count", "shared")
        self.assertEqual(asked, {"differs", "hex_encode"}, "five are the same loops. LLVM compiles the blocks of hex_encode, and does so for the processor")
        scratch, asked, _ = self.plan("count", "empty")
        self.assertEqual(asked, FUNCTIONS)
        self.assertEqual(count.read_bytes(), scratch.read_bytes())
        self.assertEqual(count.with_suffix(".proofs.json").read_bytes(), scratch.with_suffix(".proofs.json").read_bytes())
        made, other = ps.read_plan(count), ps.read_plan(wall)
        self.assertEqual(ps.verify_plan(made), (True, []))
        self.assertTrue(ps.check_hmac(made, ps.read_key(), json.loads(count.with_suffix(".proofs.json").read_text())["plan_hmac"]))
        rows = lambda p: {e["function"]: e for _, _, e in ps.entries_of(p)}  # noqa: E731
        a, b = rows(other), rows(made)
        self.assertEqual(set(a), set(b))
        self.assertGreaterEqual(len(b), 5)
        self.assertFalse({e["ir_sha256"] for e in a.values()} & {e["ir_sha256"] for e in b.values()}, "no function has the same fingerprint in both")
        for p, flavour in ((count, "count"), (wall, "wall64")):
            done, said = self.carried_out(flavour, p)
            self.assertEqual(set(done), set(b), said)
            self.assertNotIn("refused", said)
        self.assertEqual(self.carried_out("count", wall)[0], {}, "the plan of the other build is good for nothing here")
        print(f"\n  wall64 {cold:.1f} s, count after it {warm:.1f} s", file=sys.stderr)


# -- before and after compiling -------------------------------------------------------------------------------------------------

class Bench(e2.Case):
    def setUp(self):
        super().setUp()
        os.environ["EVIS_DEV_CACHE"] = str(self.d / "dev")
        self.so = self.library()

    def library(self, name="evis", vec=e2.VEC, seq_=e2.SEQ, said=None):
        """A libevis.so with these digests in it, and the file next to it that says `said`"""
        so = self.d / name / "libevis.so"
        (so.parent / "obj/gen").mkdir(parents=True)
        so.write_bytes(b"\x7fELF\0" + vec.encode() + b"\0text\0" + seq_.encode() + b"\0" * 9)
        v, s = said or (vec, seq_)
        (so.parent / "obj/gen/evis_digests.cpp").write_text(f'const char *evis::evisVecSourceKey() {{ return "{v}"; }}\nconst char *evis::evisSeqKernelDigest() {{ return "{s}"; }}\n')
        return so

    def made(self, n, vec=e2.VEC, seq_=e2.SEQ, name="plan.json"):
        """A real plan with `n` entries"""
        from pare_opt_x86 import planner
        self.write(*[e2.reads(f"f{i}", 1) for i in range(n)], e2.reads("small", 1, most=3))
        self.put("seq", hook=EARLY, functions={f"f{i}": dc.digest(i) for i in range(n)}, tables={})
        with mock.patch.object(planner, "make", e2.Planner(*[e2.crc_entry(f"f{i}", ir=dc.digest(i)) for i in range(n)])):
            result = arbiter.arbitrate(seq.candidates(self.contracts, self.survey))
        arbiter.write(self.d / name, result, vec, seq_, ps.read_key())
        self.assertEqual(len(ps.entries_of(ps.read_plan(self.d / name))), n)
        return self.d / name


class Preflight(Bench):
    def test_a_build_and_its_plans(self):
        check, other = driver.verify_plugin_digests, "e" * 64
        self.assertEqual(check(self.so), (e2.VEC, e2.SEQ))
        good = self.made(2)
        self.assertEqual(check(self.so, good), (e2.VEC, e2.SEQ))
        copy = self.d / "kept/libevis.so"
        copy.parent.mkdir()
        shutil.copy2(self.so, copy)
        self.assertIsNone(check(copy, good), "no file near it, but its bytes say enough about a plan")
        self.assertEqual(check(copy, good, origin=self.so), (e2.VEC, e2.SEQ))
        for name, more in (("vec", {"vec": other}), ("seq_", {"seq_": other})):
            plan_ = self.made(2, **more, name=f"{name}.json")
            with self.assertRaisesRegex(driver.Failed, "made for another plugin.*" + {"vec": "vec_source", "seq_": "seq_kernels"}[name]):
                check(self.so, plan_)
            with self.assertRaisesRegex(driver.Failed, "made for another plugin"):
                check(copy, plan_)
        self.assertEqual(check(self.so, self.made(0, vec=other, name="empty.json")), (e2.VEC, e2.SEQ), "an empty plan asks for nothing")
        for i, said in enumerate(((other, e2.SEQ), (e2.VEC, other))):
            with self.assertRaisesRegex(driver.Failed, "not from the same build"):
                check(self.library(f"stale{i}", said=said))
        (self.d / "bad.json").write_text("{}")
        with self.assertRaisesRegex(driver.Failed, "is no plan"):
            check(self.so, self.d / "bad.json")
        (self.so.parent / "obj/gen/evis_digests.cpp").write_text("nothing")
        with self.assertRaisesRegex(driver.Failed, "both kernel digests"):
            check(self.so)

    @unittest.skipUnless(driver.plugin_path().is_file(), "libevis.so is not built")
    def test_the_real_one_is_quick(self):
        so = driver.ROOT / "target/evis/libevis.so"
        driver.verify_plugin_digests(so)
        start = time.process_time()
        self.assertEqual(driver.verify_plugin_digests(so), (lambda: (os.environ.__setitem__("EVIS_PLUGIN", str(so)), driver.Libevis().digests())[1])())
        self.assertLess(time.process_time() - start, 0.1)

    def run_of(self, *argv):
        a = dev84.arguments(["--plugin", str(self.so), "--only", "hex", "--out", str(self.d / "out.json"), *argv])
        cache = mock.Mock(log=[], root=self.d, keep=lambda p: Path(p).resolve(), dependencies=lambda split: {})
        return dev84.Run(cache, a, dev84.choose(a.splits.split(","), ["hex"])), cache

    def test_nothing_is_compiled(self):
        self.made(12, seq_="e" * 64)
        run, cache = self.run_of("--plan", str(self.d / "plan.json"), "--steps", "build,count")
        run.preflight()  # the plugin itself is good
        with self.assertRaisesRegex(SystemExit, "nothing was compiled: .*made for another plugin"):
            run.build()
        self.assertFalse(cache.plain.called or cache.arm.called)
        (self.so.parent / "obj/gen/evis_digests.cpp").write_text((self.so.parent / "obj/gen/evis_digests.cpp").read_text().replace(e2.VEC, "e" * 64))
        with self.assertRaisesRegex(SystemExit, "nothing was compiled: .*not from the same build"):
            dev84.main(["--plugin", str(self.so), "--only", "hex", "--steps", "survey,plan,build", "--out", str(self.d / "out.json")])


class ZeroLowered(Bench):
    SLP = {"engine": "anti_slp", "function": "f1", "what": "without SLP"}
    ROW = {"engine": "seq", "function": "f1", "kind": "seq_crc32c", "action": "lowered"}

    def arm(self, n, *rows, only=None, **about):
        """What `carried_out` says about an arm with a plan of `n` entries and this log"""
        entry = Path(tempfile.mkdtemp(dir=self.d))
        shutil.copy(self.made(n), entry / "plan0.json")
        e2.write_lines(entry / "log0.jsonl", rows)
        (entry / ".ready").write_text(json.dumps({"sha256": "x", **about}))
        with dc.Cache(self.d / "dev") as c, mock.patch.multiple(c, functions=lambda *a: {f"f{i}": ["m.hex" if i < 3 else "m.main"] for i in range(n)}, modules=lambda *a: {"m.hex": "hex", "m.main": "workloads"}):
            return c.carried_out("train", "count", dc.Arm((str(self.so),), ("plan.json",), (), (), only), entry)

    def test_when_it_is_an_error(self):
        skipped = {**self.ROW, "action": "skipped", "why": "ir"}
        bad, = self.arm(12, self.SLP, skipped)
        self.assertIn("train count: libevis.so carried out 0 of 12 entries", bad)
        self.assertEqual(len(self.arm(10)), 1, "without any log")
        self.assertEqual(self.arm(9, self.SLP), [], "so few may all have a reason")
        for row in (self.ROW, {**self.ROW, "action": "guarded"}, {"engine": "hints", "module": "m", "hints": [["f1", "applied"]]}):
            self.assertEqual(self.arm(12, self.SLP, skipped, row), [])
        self.assertEqual(len(self.arm(12, {"engine": "hints", "module": "m", "hints": [["f1", "ir"]]})), 1)

    def test_a_plan_that_was_refused(self):
        line = "evis: /x/plan0.json: plan refused, nothing is changed: digests"
        self.assertEqual(self.arm(2, self.ROW, refused=[line]), [f"train count: {line}"], "always, however few entries it has")
        target = self.d / "target"
        (target / dc.TRIPLE / "release").mkdir(parents=True), (self.d / "part").mkdir()
        (target / dc.TRIPLE / "release/workloads").write_text("program")
        with dc.Cache(self.d / "dev") as c:
            self.assertEqual(c._finish(self.d / "part", target, f"   Compiling a v1\n{line}\nwarning: x\n{line}\n", 1.0)["refused"], [line], "each once")
            (self.d / "part/workloads").unlink()
            self.assertNotIn("refused", c._finish(self.d / "part", target, "   Compiling a v1\n", 1.0))

    def test_only_packages_that_get_the_plugin(self):
        self.assertEqual(self.arm(12, only=frozenset({"hex"})), [], "three entries are about it")
        self.assertEqual(len(self.arm(12, only=frozenset({"hex", "workloads"}))), 1)

    def test_the_report_and_the_exit_code(self):
        bad = "train count: libevis.so carried out 0 of 12 entries of its plan"

        def go(*argv, errors=(bad,), wrong=()):
            def build(run):
                run.errors += errors
                run.wrong += wrong
            out = self.d / "out.json"
            with mock.patch.object(dev84.Run, "build", build), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                code = dev84.main(["--plugin", str(self.so), "--only", "hex", "--steps", "build", "--out", str(out), *argv])
            return code, json.loads(out.read_text())["errors"], out.with_suffix(".md").read_text(), err.getvalue()
        code, errors, text, said = go()
        self.assertEqual((code, errors), (3, [bad]))
        self.assertIn("**ERROR: THIS IS NO SCORECARD OF THE PLUGIN.**", "\n".join(text.splitlines()[:4]))
        self.assertIn(bad, text)
        self.assertIn(bad, said)
        code, errors, text, _ = go("--allow-zero-lowered")
        self.assertEqual((code, errors, "**ERROR" in text), (0, [bad], True), "allowed is not the same as fine")
        self.assertEqual(go(wrong=["hex: computes 1 and not 2"])[0], 1, "a wrong result is worse")
        code, errors, text, said = go(errors=())
        self.assertEqual((code, errors, "ERROR" in text + said), (0, [], False))

    def test_build_asks_about_every_arm(self):
        """Also about one that an earlier run has made."""
        a = dev84.arguments(["--plugin", str(self.so), "--plan", str(self.made(12)), "--only", "hex", "--steps", "build", "--out", str(self.d / "out.json")])
        cache = mock.Mock(log=[], root=self.d, keep=lambda p: Path(p).resolve(), dependencies=lambda split: {}, plain=lambda *a: "plain", arm=lambda *a: "arm", said_by_plugins=lambda arm: {}, carried_out=mock.Mock(return_value=["bad"]))
        run = dev84.Run(cache, a, dev84.choose(["train"], ["hex"]))
        with mock.patch.object(dc, "closure", lambda split, names, needs: frozenset(["workloads", *names])), contextlib.redirect_stderr(io.StringIO()) as err:
            run.build()
        self.assertEqual([c.args[:2] for c in cache.carried_out.call_args_list], [("train", f) for f in run.flavours])
        self.assertEqual((run.errors, "ERROR: bad" in run.notes, "ERROR: bad" in err.getvalue()), (["bad"] * len(run.flavours), True, True))


class Order(unittest.TestCase):
    """The fixture of the tests about planning, with a planner that writes down when it worked"""
    PLANNER, FUNCTIONS, MODULES, MINE = (getattr(speed.Planning, n) for n in ("PLANNER", "FUNCTIONS", "MODULES", "MINE"))
    setUp, write, go = speed.Planning.setUp, speed.Planning.write, speed.Planning.go

    def test_the_timed_build_first(self):
        _, rows = self.go("--workers", "6")
        at = {(s, f): (a, b, n) for a, b, s, f, n, *_ in rows}
        self.assertEqual(len(at), 6)
        for s in dc.SPLITS:
            self.assertLessEqual(at[s, "wall64"][1], at[s, "count"][0], s)
        order = sorted(dc.SPLITS, key=dev84.PLANNING.get, reverse=True)
        self.assertEqual([at[s, "wall64"][2] for s in order], [3, 2, 1], "the longest split gets the most workers")
        for start, _, _ in at.values():
            self.assertLessEqual(sum(n for a, b, n in at.values() if a <= start < b), 6)
        self.assertLess(max(at[s, "wall64"][0] for s in dc.SPLITS), min(at[s, "wall64"][1] for s in dc.SPLITS))

    def test_a_folder_for_the_two_builds(self):
        """The same for both, there while they work, and gone afterwards. A planner that is alone has none."""
        planner, seen = self.root / "planner.py", self.root / "seen"
        planner.write_text(planner.read_text() + f"at = os.environ.get('EVIS_DEV84_CHAIN')\nopen({str(seen)!r}, 'a').write(json.dumps([split, at, bool(at) and os.path.isdir(at)]) + '\\n')\n")
        os.environ["EVIS_DEV84_CHAIN"] = "/somebody/elses"
        self.go("--splits", "train,val", "--workers", "4")
        self.go("--splits", "val2", "--steps", "plan,count")
        rows = [json.loads(x) for x in seen.read_text().splitlines()]
        both = {s: {(at, there) for x, at, there in rows if x == s} for s in dc.SPLITS}
        self.assertEqual([len(both[s]) for s in dc.SPLITS], [1, 1, 1])
        self.assertEqual(len(rows), 5)
        self.assertEqual(both["val2"], {(None, False)})
        self.assertTrue(all(there for s in ("train", "val") for _, there in both[s]))
        self.assertNotEqual(both["train"], both["val"])
        self.assertFalse(list((self.root / "out/plans").glob("chain-*")))

    def test_without_a_cache_nobody_waits(self):
        with mock.patch.dict(os.environ, {"EVIS_FRESH": "1"}):
            _, rows = self.go("--splits", "train", "--workers", "4")
        (_, first, *_), (second, *_) = rows
        self.assertLess(second, first)


class Parts(unittest.TestCase):
    def test_constants_stay(self):
        with speed.folder() as d:
            contracts, survey = Path(d) / "contracts", Path(d) / "survey"
            contracts.mkdir(), (survey / "seq").mkdir(parents=True)
            (contracts / "m.jsonl").write_text("".join(json.dumps({"kind": "loop", "metadata": {"module": m, "function": f}}, separators=(",", ":")) + "\n" for f, m in (("mine", "m.a"), ("other", "m.b"))))
            (survey / "seq/m.json").write_text(json.dumps({"module": "m.a", "functions": {"mine": "1", "other": "2"}, "holes": {"STATIC_DATA": [[0, 4]], "mine": 1, "other": 1}}))
            _, out = dc.part_of_survey(contracts, survey, {"m.a": "a", "m.b": "b"}, {"a"}, Path(d) / "part")
            got = json.loads((out / "seq/m.json").read_text())
            self.assertEqual((got["functions"], got["holes"]), ({"mine": "1"}, {"STATIC_DATA": [[0, 4]], "mine": 1}))


# -- tiers ----------------------------------------------------------------------------------------------------------------------

class Tiers(unittest.TestCase):
    ALL = tuple(dc.SPLITS)

    def names(self, *tier, splits=ALL, only=(), profile=None):
        return {w.name for w in dev84.choose(splits, only, profile, tier)}

    def test_every_workload_once(self):
        about = json.loads((TOOLS / "evis_bench/corpus_tiers.json").read_text())
        self.assertEqual((about["schema"], set(about["tiers"])), ("evis.corpus_tiers.v1", set(dev84.TIERS)))
        rows, known = about["workloads"], dc.catalog()
        self.assertEqual((len(rows), set(rows)), (84, set(known)))
        for n, r in rows.items():
            self.assertEqual(set(r), {"split", "tier", "domain", "graduated_at", "note"}, n)
            self.assertEqual(r["split"], known[n].split, n)
            self.assertEqual(r["graduated_at"] is not None, r["tier"] in ("mastered", "floor_locked"), n)
            self.assertTrue(r["domain"], n)
            self.assertEqual(r["tier"] == "holdout_val" or r["split"] == "train" or r["tier"] in ("mastered", "floor_locked"), True, n)
        for n in ("active_train", "holdout_val"):
            self.assertEqual({known[w].split == "train" for w in self.names(n)}, {n == "active_train"})
        for damage in (lambda r: r.pop("hex"), lambda r: r.update(new=r["hex"]), lambda r: r["hex"].update(split="val"), lambda r: r["hex"].update(tier="best")):
            with tempfile.TemporaryDirectory() as d:
                changed = json.loads(json.dumps(about))
                damage(changed["workloads"])
                (Path(d) / "corpus_tiers.json").write_text(json.dumps(changed))
                with mock.patch.object(dev84, "__file__", f"{d}/dev84.py"), self.assertRaisesRegex(SystemExit, "wrong or missing: (hex|new)"):
                    dev84.tiers.__wrapped__()

    def test_aliases(self):
        every = set(dc.catalog())
        self.assertEqual((self.names(), self.names("all")), (every, every))
        for short, long in (("active", ["active_train"]), ("val", ["holdout_val"]), ("floor", ["floor_locked"]), ("regression", ["mastered", "floor_locked"])):
            self.assertEqual(self.names(short), self.names(*long), short)
        self.assertEqual(sum(len(self.names(t)) for t in dev84.TIERS), 84)
        self.assertEqual(self.names("active", "mastered"), self.names("active") | self.names("mastered"))
        with self.assertRaisesRegex(SystemExit, "best.*active"):
            self.names("best")

    def test_together_with_the_others(self):
        self.assertEqual({w.split for w in dev84.choose(self.ALL, tier=["active"])}, {"train"}, "--tier alone takes the splits that it needs")
        run = dev84.Run(mock.Mock(log=[]), dev84.arguments(["--tier", "active"]), dev84.choose(self.ALL, tier=["active"]))
        self.assertEqual(run.splits, ["train"])
        for split in self.ALL:
            self.assertEqual(self.names("regression", splits=[split]), {n for n in self.names("regression") if dc.catalog()[n].split == split})
        one = sorted(self.names("active"))[0]
        self.assertEqual(self.names("active", only=[one]), {one})
        self.assertLess(self.names("active", profile="smoke15"), self.names("active"))
        for nothing in ({"tier": ["val"], "only": [one]}, {"tier": ["active"], "splits": ["val"]}):
            with self.assertRaises(SystemExit):
                dev84.choose(**{"splits": self.ALL, **nothing})

    def results(self, *names):
        chosen = [w for w in dev84.choose(self.ALL) if w.name in names]
        run = dev84.Run(mock.Mock(log=[]), dev84.arguments(["--steps", "count"]), chosen)
        for i, w in enumerate(chosen):
            run.rows[w.name].update(prev_ir=1000 * 2 ** (i + 1), new_ir=1000, same_result=True, recorded_result=True)
        return run.results()

    def test_the_means(self):
        val2 = [w.name for w in dev84.choose(["val2"])]
        self.assertLessEqual(dev84.TRIMMED, set(val2))
        others = [n for n in val2 if n not in dev84.TRIMMED][:2]
        active = sorted(self.names("active"))[:1]
        r = self.results(*active, *others, *dev84.TRIMMED)
        by, rows = r["means"]["by_tier"], r["workloads"]
        self.assertEqual(rows[active[0]]["tier"], "active_train")
        self.assertEqual(by["trimmed_val2"]["workloads"], 2)
        gain = lambda names: functools.reduce(lambda a, n: a * rows[n]["prev_ir"] / rows[n]["new_ir"], names, 1.0) ** (1 / len(names))  # noqa: E731
        self.assertAlmostEqual(by["trimmed_val2"]["instructions"], gain(others))
        self.assertAlmostEqual(by["active_train"]["instructions"], gain(active))
        self.assertGreater(r["means"]["val2"]["instructions"], by["trimmed_val2"]["instructions"])
        self.assertEqual(sum(m["workloads"] for t, m in by.items() if t != "trimmed_val2"), 5)
        lines = dev84.markdown(r).splitlines()
        split, tier, table = (next(i for i, x in enumerate(lines) if x.startswith(f"| {n} |")) for n in ("split", "tier", "workload"))
        self.assertTrue(split < tier < table)
        self.assertEqual([x for x in lines[split + 2:tier] if not x.startswith("|")], [""], "right below the other one")
        self.assertIn(f"| trimmed_val2 | 2 | x{by['trimmed_val2']['instructions']:.4f} |", "\n".join(lines[tier:table]))
        self.assertNotIn("by_tier", "\n".join(lines))
        self.assertNotIn("trimmed_val2", self.results(*active)["means"]["by_tier"])

    def test_an_old_result_without_tiers(self):
        r = self.results("hex")
        del r["means"]["by_tier"], r["errors"], r["about"]["tier"], r["workloads"]["hex"]["tier"]
        self.assertNotIn("| tier |", dev84.markdown(r))


if __name__ == "__main__":
    unittest.main()
