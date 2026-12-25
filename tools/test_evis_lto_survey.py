#!/usr/bin/env python3
"""Tests of H2c: loops that only a link with fat LTO can see through, from the survey to the finished program.

    python3 /home/micah/work/pare-ood/pare_slot.py --slots 2 -- python3 -B tools/test_evis_lto_survey.py [Class ...]

    Keys        without --lto every key of the dev84 cache is what it was before there was a choice, byte by byte. With it there are others
    Builds      what Cargo is told, and that no build starts from one with another kind of LTO (Cargo is a stand-in here)
    Refusals    `dev84.py --lto fat --only ...` ends before anything is compiled if a planner would have to see a part of a program that has none
    Filter      `_context.after_link` on folders made by hand
    TwoSteps    the same on what the plugin writes in both steps of LLVM's own pipeline for fat LTO, and what is planned with and without it
    CrossCrate  a program of two crates, built by Cargo and `evis build`: without LTO nobody can look into the function of the other crate. With fat LTO its loop
                is described at vectorizer_start, proved by both solvers and lowered, and the program prints what it prints without us

Classes do not depend on each other and may run side by side. EVIS_NO_PROOF_CACHE=1 proves everything anew.
"""
import contextlib
import functools
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

from evis_bench import dev84, dev84_cache as dc  # noqa: E402
from evis_cli import driver  # noqa: E402
from evis_opt import _context  # noqa: E402
from evis_test_plugin import evis  # noqa: E402
from pare_contract import schema  # noqa: E402
from pare_opt_x86_ext import kernels  # noqa: E402

BEFORE = "b0e7b47"  # the last commit without --lto
WORK = ROOT / f"target/lto-survey-test/work-{os.getpid()}"
once = functools.lru_cache(None)


def tearDownModule():
    shutil.rmtree(WORK, ignore_errors=True)


def folder(name):
    WORK.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"{name}-", dir=WORK))


def run(cmd, env=None, ok=True, **kw):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("PARE_", "EVIS_", "CARGO_PROFILE_")) and k not in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS")}
    r = subprocess.run([str(x) for x in cmd], env={**clean, **{k: str(v) for k, v in (env or {}).items()}}, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=900, **kw)
    if ok and r.returncode:
        raise AssertionError(f"{' '.join(map(str, cmd))[:400]}\n{r.stderr[-3000:]}")
    return r


def rows(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


# -- dev84 ----------------------------------------------------------------------------------------------------------------------------------

class Keys(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.so = evis()

    def keys(self, of, flavours):
        arm = of.Arm((str(self.so),), (None,), (("X", "1"),), ("-Copt-level=2",))
        return {(s, f): (of.plain_key(s, f), of.extract_key(s, f, self.so), of.lower_key(s, f, self.so), of.arm_key(s, f, arm), of.arm_base(s, f, arm)) for s in of.SPLITS for f in flavours}

    def test_without_lto_they_are_what_they_were(self):
        """The formulas of the commit before this one, written out, and the code of that commit if this checkout still has it"""
        for s in dc.SPLITS:
            for f, flags in dc.FLAVOURS.items():
                common = dc.sources_key(s), dc.rustc_version()
                self.assertEqual(dc.plain_key(s, f), dc.digest(dc.SCHEMA, "plain", *common, dc.linker_version(), dc.TRIPLE, dc.processor(), flags, dc.WRAP, dc.LINK))
                extract, lower = (dc.beside(self.so, k) for k in ("extract_key", "lower_key"))
                self.assertTrue(extract and lower)
                self.assertEqual(dc.extract_key(s, f, self.so), dc.digest(dc.SCHEMA, "contracts", *common, dc.processor(), flags, dc.MODES, extract))
                self.assertEqual(dc.lower_key(s, f, self.so), dc.digest(dc.SCHEMA, "lowered", *common, dc.processor(), flags, "libevis", [extract, lower]))

    def test_against_the_code_before(self):
        r = run(["git", "show", f"{BEFORE}:tools/evis_bench/dev84_cache.py"], cwd=ROOT, ok=False)
        if r.returncode:
            self.skipTest(f"{BEFORE} is not in this checkout")
        old = types.ModuleType("evis_bench.dev84_cache_before")
        old.__file__ = dc.__file__
        with mock.patch.dict(sys.modules, {old.__name__: old}):
            exec(compile(r.stdout, "dev84_cache.py before", "exec"), old.__dict__)
            self.assertFalse(hasattr(old, "PROFILES"))
            self.assertEqual(old.FLAVOURS, dc.FLAVOURS)
            before = self.keys(old, old.FLAVOURS)
        self.assertEqual(len(before), 9)
        self.assertEqual(self.keys(dc, dc.FLAVOURS), before)

    def test_each_kind_of_lto_has_its_own(self):
        self.assertLessEqual({"count_fat", "wall64_fat", "count_thin", "wall64_thin"}, set(dc.PROFILES))
        self.assertEqual({k: v["CARGO_PROFILE_RELEASE_LTO"] for k, v in dc.PROFILES.items()}, {f"{f}_{x}": x for f in dc.FLAVOURS for x in ("fat", "thin")})
        all_ = self.keys(dc, (*dc.FLAVOURS, *dc.PROFILES))
        self.assertEqual(len(all_), 27)
        for i in range(5):
            self.assertEqual(len({k[i] for k in all_.values()}), 27)
        for f in dc.FLAVOURS:
            self.assertEqual((dc._profile(f), dc.options(f)), ({}, dc.FLAVOURS[f]))
            self.assertEqual({dc.options(f"{f}_{x}") for x in ("fat", "thin")}, {dc.FLAVOURS[f]})  # rustc gets the same words
        for f in ("count_fast", "fat", "count_"):
            self.assertRaises(KeyError, dc.options, f)

    def test_the_default(self):
        with mock.patch.object(dc.Cache, "keep", lambda self, p: p):
            for argv, count, clock in (([], "count", "wall64"), (["--lto", "off"], "count", "wall64"), (["--lto", "fat"], "count_fat", "wall64_fat"), (["--lto", "thin", "--mode", "final"], "count_thin", "wall_thin")):
                r = dev84.Run(mock.Mock(log=[]), dev84.arguments(argv), dev84.choose(dc.SPLITS))
                self.assertEqual(r.flavours, [count, clock])
        self.assertEqual({m: c["flavour"] for m, c in dev84.CLOCK.items()}, {"dev": "wall64", "final": "wall"})  # nobody has changed what all runs share


class Builds(unittest.TestCase):
    """`cargo` is a stand-in that writes a program and says what it was asked for"""

    def setUp(self):
        self.asked, self.seeds = [], []
        self.d = folder("builds")
        self.cache = dc.Cache(self.d / "cache")
        self.addCleanup(self.cache.close)

        def cargo(cwd, target, tools, base, more=(), only=None, keep=None, workers=1, env=None, pool=None):
            self.asked.append({"base": base, "more": more, "only": only, "env": env or {}})
            (target / dc.TRIPLE / "release").mkdir(parents=True), keep.mkdir()
            (target / dc.TRIPLE / "release/workloads").write_text(json.dumps([len(self.asked), base, env], default=str))
            return "", 0.0

        def seed(src, dst, rebuild=None):
            self.seeds.append(src.parent.name.split("-")[0])
            return 0.0
        for name, what in (("cargo", cargo), ("seed_cargo_target", seed)):
            p = mock.patch.object(dc, name, what)
            p.start(), self.addCleanup(p.stop)
        p = mock.patch.object(dc.Cache, "sources", lambda c, split: self.d)
        p.start(), self.addCleanup(p.stop)

    def test_plain(self):
        """Every plain build may start with the build scripts of another one, but only of one with the same kind of LTO"""
        order = ("count", "count_fat", "count_thin", "wall64_thin", "wall64_fat", "wall64", "wall_fat")
        got = {}
        for f in order:
            self.seeds.clear()
            self.cache.plain("val", f)
            got[f] = (self.asked[-1]["env"].get("CARGO_PROFILE_RELEASE_LTO"), list(self.seeds))
            self.assertEqual(self.asked[-1]["base"], dc.options(f))
        self.assertEqual(got, {"count": (None, []), "count_fat": ("fat", []), "count_thin": ("thin", []), "wall64_thin": ("thin", ["count_thin"]), "wall64_fat": ("fat", ["count_fat"]),
                               "wall64": (None, ["count"]), "wall_fat": ("fat", ["count_fat"])})

    def test_arms_and_surveys(self):
        for f, lto in (("count", None), ("count_fat", "fat"), ("count_thin", "thin")):
            self.cache.plain("val", f)
            for i in range(2):  # the second one could begin with the first
                self.seeds.clear()
                with mock.patch.object(dc.Cache, "seed", side_effect=lambda *a, **k: contextlib.nullcontext((None, None))) as seed:
                    self.cache.arm("val", f, dc.Arm(env=(("X", str(i)),)))
                self.assertEqual(seed.called, lto is None)
                self.assertEqual(self.seeds, [f])  # the plain program of the very same flavour
                self.assertEqual({k: v for k, v in self.asked[-1]["env"].items()}, {"X": str(i), **({"CARGO_PROFILE_RELEASE_LTO": lto} if lto else {})})
            self.cache._record(f"surveys/val/{f}", "val", f, ["p.so"], {"EVIS_SURVEY": None}, 1)
            self.assertEqual(self.asked[-1]["env"].get("CARGO_PROFILE_RELEASE_LTO"), lto)
            self.assertIn("EVIS_SURVEY", self.asked[-1]["env"])

    def test_the_users_own_choice_does_not_get_in(self):
        with mock.patch.dict(os.environ, {"CARGO_PROFILE_RELEASE_LTO": "fat", "EVIS_CONTRACT_HOOK": "full_lto_early"}):
            self.assertFalse({"CARGO_PROFILE_RELEASE_LTO", "EVIS_CONTRACT_HOOK"} & set(dc.clean()))


class Refusals(unittest.TestCase):
    def run_of(self, *argv):
        a = dev84.arguments(list(argv))
        return dev84.Run(mock.Mock(log=[], dependencies=lambda split: {}), a, dev84.choose(a.splits.split(","), [x for x in a.only.split(",") if x], a.profile, [x for x in a.tier.split(",") if x]))

    def test_as_a_program(self):
        """Ends with an error that names the way out, and the cache is as empty as before"""
        cache = folder("refused")
        r = run([sys.executable, "-B", TOOLS / "evis_bench/dev84.py", "--lto", "fat", "--only", "glam", "--steps", "survey,plan,build,count", "--plugin", evis(), "--out", cache / "out.json"], {"EVIS_DEV_CACHE": cache / "cache"}, ok=False)
        self.assertEqual(r.returncode, 1, r.stderr[-2000:])
        self.assertRegex(r.stderr, r"^--lto fat: nothing was compiled\. .*few workloads of val .*one module of the whole split.*--all-crates.*--plan")
        self.assertNotIn("Traceback", r.stderr)
        self.assertEqual([f for f in cache.rglob("*") if f.is_file() and f.suffix != ".lock"], [])

    def test_which_ones(self):
        plan = "--steps", "survey,plan,build"
        for lto in ("fat", "thin"):
            for part in (("--only", "glam"), ("--profile", "smoke15"), ("--tier", "active"), ("--splits", "val,train", "--only", "glam,base32")):
                with self.subTest(lto=lto, part=part):
                    self.assertRaisesRegex(SystemExit, f"^--lto {lto}: nothing was compiled", self.run_of, "--lto", lto, *plan, *part)
                    self.run_of("--lto", lto, *plan, *part, "--all-crates")
                    self.run_of("--lto", lto, *part)  # a plan that is there is about the whole split
                    self.run_of(*plan, *part)
            for whole in ((), ("--splits", "val"), ("--splits", "train,val2")):
                self.run_of("--lto", lto, *plan, *whole)

    def test_a_program_that_is_linked_as_a_whole_is_compiled_as_a_whole(self):
        with mock.patch.object(dc, "closure", lambda split, names, needs: frozenset({"glam"})):
            self.assertEqual(self.run_of("--only", "glam").arm("val").only, frozenset({"glam"}))
            self.assertIsNone(self.run_of("--only", "glam", "--all-crates").arm("val").only)
            for lto in ("fat", "thin"):
                self.assertIsNone(self.run_of("--lto", lto, "--only", "glam").arm("val").only)

    def test_all_of_it_is_new_code_after_a_link(self):
        other = next(n for n, w in dc.catalog().items() if w.split == "val" and n != "glam")
        with mock.patch.object(dc, "closure", lambda split, names, needs: frozenset(names)):
            for lto, want in (("off", {"glam"}), ("fat", {"glam", other}), ("thin", {"glam", other})):
                r = self.run_of("--lto", lto, "--only", f"glam,{other}")
                r.packages = {("val", r.flavours[0]): ["workloads", "glam"]}
                self.assertEqual(r.rebuilt(), want)

    def test_no_such_kind(self):
        with contextlib.redirect_stderr(io.StringIO()) as said:
            self.assertRaises(SystemExit, dev84.arguments, ["--lto", "full"])
        self.assertIn("--lto", said.getvalue())


# -- rows from before the link --------------------------------------------------------------------------------------------------------------------

EARLY, LINKED = "optimizer_early", "vectorizer_start"


def fill(d, files):
    for name, x in files.items():
        (d / name).parent.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(x if isinstance(x, str) else "".join(json.dumps(r) + "\n" for r in x) if isinstance(x, list) else json.dumps(x))
    return d / "contracts", d / "survey"


def contract(function, hook, header, module="app"):
    return {"schema": "pare.region_contract.v2", "metadata": {"module": module, "function": function, "hook": hook, "header_block": header}}


END, SUM = {"schema": schema.POST_OPT, "module": "app", "function": "both"}, {"schema": schema.SUMMARY, "module": "app"}


class Filter(unittest.TestCase):
    def after(self, files):
        d = folder("filter")
        before = fill(d / "in", files)
        after = _context.after_link(*before, d / "out")
        return before, after, d / "out"

    def test_nothing_to_do(self):
        """Without fat LTO, with fat LTO as rustc does it, and where no function has rows at both places: the very same two objects, and nothing is written"""
        vec = lambda hook, *names: {"hook": hook, "module": "app", "functions": dict.fromkeys(names, "1"), "loops": []}  # noqa: E731
        for files in ({}, {"contracts/a.jsonl": [contract("f", EARLY, 1), SUM], "survey/vec/a.json": vec(EARLY, "f"), "survey/vec_prefix.jsonl": [{"function": "f", "module": "app"}]},
                      {"contracts/a.jsonl": [contract("f", LINKED, 1), SUM], "survey/vec/a.json": vec(LINKED, "f")},
                      {"contracts/a.jsonl": [contract("f", LINKED, 1), contract("g", EARLY, 1), SUM], "survey/vec/a.json": vec(EARLY, "g")},
                      {"contracts/a.jsonl": [contract("f", EARLY, 1), {**END, "note": LINKED}, SUM]}):
            before, after, out = self.after(files)
            self.assertTrue(before[0] is after[0] and before[1] is after[1], files)
            self.assertFalse(out.exists())

    def test_what_goes_and_what_stays(self):
        line = json.dumps(contract("both", LINKED, 9), separators=(" , ", ":  ")) + "\n"  # not as this file would write it
        text = "".join(json.dumps(x) + "\n" for x in (contract("both", EARLY, 2), contract("early", EARLY, 3))) + line + json.dumps(END) + "\n" + json.dumps(SUM) + "\n"
        early = {"module": "app", "hook": EARLY, "kernels": "k", "functions": {"both": "e1", "early": "e2"}, "loops": [{"function": "both", "header": 2, "turn": "t"}, {"function": "early", "header": 3}],
                 "refused": [{"function": "both"}, {"function": "early"}], "turns": {"t": {"text": "{}"}}}
        late = {**early, "hook": LINKED, "functions": {"both": "l1"}, "loops": [{"function": "both", "header": 9, "turn": "t"}], "refused": []}
        seq = {"module": "app", "hook": EARLY, "functions": {"both": "e1"}, "tables": {"T": "00"}, "holes": {"T": 1}, "varint": {"both": [1], "early": [2]}}
        before, after, out = self.after({
            "contracts/a.jsonl": text, "contracts/b.jsonl": [contract("late", LINKED, 1), SUM],
            "survey/vec/e.json": early, "survey/vec/e.ll": "; blocks", "survey/vec/l.json": late, "survey/vec/dynout/e.json": early, "survey/seq/e.json": seq,
            "survey/parsers/e.json": {"module": "app", "hook": EARLY, "functions": {"both": {"ir": "e1", "loops": []}, "early": {"ir": "e2"}}},
            "survey/hints/record-1.jsonl": [{"module": "app", "function": f, "hook": h, "fingerprint": x} for f, h, x in (("both", EARLY, "e1"), ("both", LINKED, "l1"), ("early", EARLY, "e2"))],
            "survey/pixel.jsonl": [{"module": "app", "function": "both", "hook": EARLY}, {"module": "app", "function": "early", "hook": EARLY}],
            "survey/subset_scan.jsonl": [{"function": f, "module": "app", "ir": x, "header": h} for f, x, h in (("both", "e1", 2), ("both", "l1", 9), ("both", "??", 5), ("early", "e2", 3))],
            "survey/clang_guard/g.jsonl": [{"function": "both"}]})
        self.assertEqual(after, (out / "contracts", out / "survey"))
        c, s = after
        self.assertEqual((c / "a.jsonl").read_text(), text.split("\n", 1)[1])  # but for the first line the same bytes
        got = json.loads((s / "vec/e.json").read_text())
        self.assertEqual(got, {**early, "functions": {"early": "e2"}, "loops": early["loops"][1:], "refused": early["refused"][1:]})
        self.assertEqual(json.loads((s / "vec/dynout/e.json").read_text()), got)
        self.assertEqual(json.loads((s / "seq/e.json").read_text()), {**seq, "functions": {}, "varint": {"early": [2]}})
        self.assertEqual(set(json.loads((s / "parsers/e.json").read_text())["functions"]), {"early"})
        self.assertEqual([(r["function"], r["hook"]) for r in rows(s / "hints/record-1.jsonl")], [("both", LINKED), ("early", EARLY)])
        self.assertEqual([r["function"] for r in rows(s / "pixel.jsonl")], ["early"])
        self.assertEqual([(r["function"], r["header"]) for r in rows(s / "subset_scan.jsonl")], [("both", 9), ("early", 3)])
        for name in ("vec/l.json", "vec/e.ll", "clang_guard/g.jsonl"):
            self.assertEqual((s / name).resolve(), (before[1] / name).resolve())  # the file itself
        self.assertEqual((c / "b.jsonl").resolve(), (before[0] / "b.jsonl").resolve())
        self.assertEqual({p.relative_to(out / "survey") for p in s.rglob("*")}, {p.relative_to(before[1]) for p in before[1].rglob("*")})
        schema.load(c, check=False)
        again = _context.after_link(c, s, out / "again")
        self.assertTrue(again[0] is c and again[1] is s)

    def test_rows_that_name_neither_hook_nor_fingerprint(self):
        row = lambda f, module, header: {"function": f, "module": module, "header": header}  # noqa: E731
        base = lambda merged: [contract("both", EARLY, 2, "app"), contract("early", EARLY, 3, "app"), contract("both", LINKED, 9, merged), SUM]  # noqa: E731
        some = [row("both", "app", 2), row("both", "merged", 9), row("early", "app", 3)]
        _, (_, s), _ = self.after({"contracts/a.jsonl": base("merged"), "survey/vec_prefix.jsonl": some})
        self.assertEqual([r["header"] for r in rows(s / "vec_prefix.jsonl")], [9, 3])  # the module says it
        _, (_, s), _ = self.after({"contracts/a.jsonl": base("app"), "survey/vec_prefix.jsonl": [row("both", "app", 2), row("both", "app", 9), row("early", "app", 3)]})
        self.assertEqual([r["header"] for r in rows(s / "vec_prefix.jsonl")], [3])  # one name for both modules: nobody can tell

    def test_every_planner_goes_through_it(self):
        """`evis build`, tools/evis_opt/plan.py and with that dev84.py. The folder is there while the engines work, and gone afterwards"""
        seen = []

        def candidates(contracts, survey, workers):
            seen.append((contracts, sorted(r["metadata"]["hook"] for r in rows(contracts / "a.jsonl") if "metadata" in r)))
            return []
        d = folder("funnel")
        c, s = fill(d, {"contracts/a.jsonl": [contract("both", EARLY, 2), contract("both", LINKED, 9), SUM], "survey/x": ""})
        engine = types.SimpleNamespace(candidates=candidates)
        with mock.patch.object(driver.importlib, "import_module", lambda name: engine), _context.environment(EVIS_ENGINES=None):
            driver.Libevis().candidates(d)
            fill(d, {"contracts/a.jsonl": [contract("both", LINKED, 9), SUM]})
            driver.candidates(c, s)
        self.assertEqual(len(seen), 2 * len(driver.ENGINES))
        self.assertEqual({tuple(h) for _, h in seen}, {(LINKED,)})
        first, last = seen[0][0], seen[-1][0]
        self.assertTrue(first != c and not first.exists() and last is c)

    def test_nobody_asks_for_the_hook_before_the_link(self):
        """EVIS_CONTRACT_HOOK=full_lto_early would turn off the contracts at vectorizer_start"""
        with mock.patch.dict(os.environ, {"EVIS_CONTRACT_HOOK": "full_lto_early", "EVIS_PLUGIN": str(evis())}):
            back = driver.Libevis()
            for env in (back.survey_env(Path("w")), back.apply_env(Path("w"), types.SimpleNamespace(accepted=[])), driver.clean(), dc.contract_env("libevis.so"), dc.survey_env("libevis.so"), dc.LIBEVIS, dc.LIBEVIS_PLAN):
                self.assertNotIn("EVIS_CONTRACT_HOOK", env)


# -- two crates ---------------------------------------------------------------------------------------------------------------------------------

HELPER = "#[inline(never)] pub fn curve(x: f64, y: f64) -> f64 { x.mul_add(y, 0.25).mul_add(x, -1.5).mul_add(x - y, y) }\n"
APP = r"""
use std::panic::{catch_unwind, AssertUnwindSafe};
// The turn calls a function of the other crate
#[inline(never)] pub fn far_curve(d: &mut [f64], s: &[f64], t: &[f64]) { let n = d.len().min(s.len()).min(t.len()); for i in 0..n { d[i] = helper_crate::curve(s[i], t[i]) } }
// One loop for each of the other modes: a reduction with a condition, a turn that can panic, a store at a place that the data moves
#[inline(never)] pub fn far_most(s: &[i32], least: i32) -> i32 { let mut m = i32::MIN; for &x in s { if x > least && x > m { m = x } } m }
#[inline(never)] pub fn far_cold(dst: &mut [u32], a: &[u32], b: &[u32]) { let n = dst.len().min(a.len()).min(b.len()); for i in 0..n { dst[i] = a[i].checked_add(b[i]).expect("too much"); } }
#[inline(never)] pub unsafe fn far_keep(p: *const u32, n: usize, q: *mut u32, t: u32, cap: usize) -> usize {
    let (out, mut k) = (std::slice::from_raw_parts_mut(q, cap), 0);
    for &x in std::slice::from_raw_parts(p, n) { if x < t { out[k] = x; k += 1; } }
    k
}
struct Rng(u64);
impl Rng { fn next(&mut self) -> u64 { self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); self.0 >> 29 } }
fn mix(h: &mut u64, x: u64) { for b in x.to_le_bytes() { *h = (*h ^ b as u64).wrapping_mul(0x100000001b3) } }
fn main() {
    std::panic::set_hook(Box::new(|x| println!("{x}")));
    let (mut r, mut h) = (Rng(7), [0xcbf29ce484222325u64; 4]);
    for n in (0..70).chain([100, 127, 128, 129, 255, 1000, 4097]) { for k in 0..4 {
        let (mut a, b): (Vec<f64>, Vec<f64>) = (0..n).map(|_| (r.next() as f64 / 1e9 - 9.0, r.next() as f64 / 1e9 - 9.0)).unzip();
        if n > 2 && k == 1 { a[n / 2] = f64::INFINITY; a[n - 1] = -0.0; a[0] = 5e-324 }
        let mut d = vec![7f64; n]; far_curve(&mut d, &a, &b); for x in &d { mix(&mut h[0], x.to_bits()) }
        let s: Vec<i32> = (0..n).map(|_| r.next() as i32).collect(); mix(&mut h[1], far_most(&s, r.next() as i32) as u64);
        let a: Vec<u32> = (0..n).map(|_| r.next() as u32 >> 1).collect(); let mut b: Vec<u32> = (0..n).map(|_| r.next() as u32 >> 1).collect();
        if n > 0 && k == 3 { let i = r.next() as usize % n; b[i] = u32::MAX; }
        let mut d = vec![7u32; n]; let ok = catch_unwind(AssertUnwindSafe(|| far_cold(&mut d, &a, &b))).is_ok(); mix(&mut h[2], ok as u64); for &x in &d { mix(&mut h[2], x as u64) }
        let mut d = vec![7u32; n + 1]; let m = unsafe { far_keep(a.as_ptr(), n, d.as_mut_ptr(), 1 << (28 + k), n + 1) }; mix(&mut h[3], m as u64); for &x in &d { mix(&mut h[3], x as u64) }
    } }
    for (name, x) in ["far_curve", "far_most", "far_cold", "far_keep"].iter().zip(h) { println!("{name} {x:016x}") }
}
"""
LOOPS = ("far_curve", "far_most", "far_cold", "far_keep")
CPU = "-Ctarget-cpu=x86-64-v3"


def loop_of(function):
    return next((n for n in LOOPS if function.endswith(f"{len(n)}{n}")), None)


class TwoSteps(unittest.TestCase):
    """The rustc of this checkout leaves out the plugins before a fat link. LLVM's own two steps do not, and neither does whoever drives them, such as Clang.
    Both steps get their module from one file, so the merged one has the name of that of the app: the hardest case for whoever has to tell them apart."""

    @classmethod
    def setUpClass(cls):
        so, d = evis(), folder("two")
        (d / "helper.rs").write_text(HELPER), (d / "app.rs").write_text(APP)
        rustc = "rustc", "--edition=2021", "-Copt-level=3", CPU, "-Ccodegen-units=1"
        lib = *rustc, "--crate-type=rlib", "--crate-name=helper_crate", d / "helper.rs"
        run([*lib, "-o", d / "libhelper_crate.rlib"])
        run([*lib, "-Cno-prepopulate-passes", "--emit=llvm-bc", "-o", d / "helper.bc"])
        run([*rustc, "--crate-name=app_crate", "--extern", f"helper_crate={d / 'libhelper_crate.rlib'}", "-Cno-prepopulate-passes", "--emit=llvm-bc", d / "app.rs", "-o", d / "app.bc"])
        lld = {"LD_LIBRARY_PATH": f"{run(['rustc', '--print', 'sysroot']).stdout.strip()}/lib"}

        def opt(passes, module, out, to):
            for x in ("contracts", "survey"):
                (to / x).mkdir(parents=True, exist_ok=True)
            run([kernels.LLVM / "opt", f"-load-pass-plugin={so}", f"-passes={passes}", module, "-o", out], {**lld, **driver.Libevis().survey_env(to)})
        cls.both, cls.late = d / "both", d / "late"  # what both steps write, and what the second one writes alone
        opt("lto-pre-link<O3>", d / "app.bc", d / "app.pre.bc", cls.both)
        opt("lto-pre-link<O3>", d / "helper.bc", d / "helper.pre.bc", cls.both)
        run([kernels.LLVM / "llvm-link", d / "app.pre.bc", d / "helper.pre.bc", "-o", d / "app.bc"], lld)
        opt("lto<O3>", d / "app.bc", d / "out.bc", cls.both)
        opt("lto<O3>", d / "app.bc", d / "out.bc", cls.late)

    @staticmethod
    def described(where):
        """{hook: functions} over all contracts and surveys that say so"""
        out = {EARLY: set(), LINKED: set()}
        for f in where.rglob("*.json"):
            m = json.loads(f.read_text())
            out[m["hook"]] |= m["functions"].keys() | {x["function"] for x in m.get("loops", ())}
        for f in where.rglob("*.jsonl"):
            for r in rows(f):
                m = r.get("metadata", r)
                if m.get("hook"):
                    out[m["hook"]].add(m["function"])
        return out

    def planned(self, where):
        with _context.environment(EVIS_ENGINES="vec", EVIS_DYNOUT_COMPACT=1):
            made = driver.candidates(where / "contracts", where / "survey", int(os.environ.get("EVIS_WORKERS", "1")))
        return {(loop_of(c.function), c.hook, c.header_block, c.plan_kind, json.dumps(c.params, sort_keys=True), c.ir_fingerprint, c.proof_id) for c in made if loop_of(c.function)}

    def test_the_planners_see_the_merged_module_only(self):
        before = self.described(self.both)
        twice = before[EARLY] & before[LINKED]
        self.assertLessEqual(set(LOOPS), {loop_of(f) for f in twice})
        c, s = _context.after_link(self.both / "contracts", self.both / "survey", out := folder("seen"))
        after = self.described(out)
        self.assertEqual(after, {EARLY: before[EARLY] - before[LINKED], LINKED: before[LINKED]})
        self.assertFalse([k for k in _context.load(c).routes if k[0] in twice and k[1] == EARLY])
        self.assertEqual({k for k in _context.load(c).routes if k[1] == LINKED}, {k for k in _context.load(self.late / "contracts").routes if k[1] == LINKED})
        self.assertEqual({k: x for k, x in _context.fp_index(s).items() if k[1] == LINKED}, _context.fp_index(self.late / "survey"))

    def test_the_plan_is_that_of_the_link_alone(self):
        want = self.planned(self.late)
        self.assertLessEqual({"far_curve", "far_cold", "far_keep"}, {x[0] for x in want})
        self.assertEqual({x[1] for x in want}, {"VectorizerStart"})
        self.assertEqual(self.planned(self.both), want)

    def test_and_was_not_before(self):
        with mock.patch.object(_context, "after_link", lambda contracts, survey, out: (contracts, survey)):
            got = self.planned(self.both)
        self.assertNotEqual(got, self.planned(self.late))


class CrossCrate(unittest.TestCase):
    """Four builds of one workspace by Cargo: rustc alone and `evis build`, without LTO and with fat LTO"""

    @classmethod
    def setUpClass(cls):
        cls.so, cls.d = evis(), folder("crates")
        for name, (file, text, more) in {"helper_crate": ("lib.rs", HELPER, ""), "app_crate": ("main.rs", APP, '[dependencies]\nhelper_crate = { path = "../helper_crate" }\n')}.items():
            fill(cls.d, {f"{name}/Cargo.toml": f'[package]\nname = "{name}"\nversion = "0.1.0"\nedition = "2021"\n{more}', f"{name}/src/{file}": text})
        (cls.d / "Cargo.toml").write_text('[workspace]\nmembers = ["helper_crate", "app_crate"]\nresolver = "2"\n[profile.release]\ncodegen-units = 1\n')
        run(["cargo", "generate-lockfile", "--offline"], cwd=cls.d)
        workers = max(1, int(os.environ.get("EVIS_WORKERS", "1")))
        kept = {k: os.environ[k] for k in ("EVIS_NO_PROOF_CACHE", "EVIS_SLOT_TICKET") if k in os.environ}

        def build(job):
            who, lto = job
            env = {"RUSTFLAGS": CPU, "CARGO_NET_OFFLINE": "true", "CARGO_INCREMENTAL": "0", "CARGO_BUILD_JOBS": "1", "CARGO_PROFILE_RELEASE_LTO": lto, "CARGO_TARGET_DIR": cls.d / f"{who}-{lto}"}
            if who == "evis":
                env |= {**kept, "EVIS_BACKEND": "libevis", "EVIS_KEEP": cls.d / f"kept-{lto}", "EVIS_PYTHON": sys.executable, "EVIS_WORKERS": workers, "EVIS_DYNOUT_COMPACT": "1"}
            r = run([*(["cargo", "build"] if who == "plain" else [ROOT / "bin/evis", "build", "--strict", "--engines", "vec"]), "--release", "--locked"], env, cwd=cls.d)
            return job, (cls.d / f"{who}-{lto}/release/app_crate", r.stderr)
        with ThreadPoolExecutor(2) as pool:
            cls.built = dict(pool.map(build, [("evis", "fat"), ("evis", "off"), ("plain", "fat"), ("plain", "off")]))
        cls.kept = {}
        for lto in ("off", "fat"):
            for x in (cls.d / f"kept-{lto}").iterdir():
                cls.kept[lto, x.name.split("-")[1]] = x

    def loops(self, lto, where):
        """{name: [(hook, row, its turn or None)]} from one folder of the survey of the app"""
        out = {}
        for f in sorted((self.kept[lto, "app_crate"] / "survey" / where).glob("*.json")):
            m = json.loads(f.read_text())
            for x in [*m["loops"], *m.get("refused", ())]:
                if name := loop_of(x["function"]):
                    turn = m["turns"].get(x.get("turn"))
                    out.setdefault(name, []).append((m["hook"], x, turn and json.loads(turn["text"])))
        return out

    def plan(self, lto):
        d = self.kept[lto, "app_crate"]
        entries = {}
        if (d / "evis_plan.json").exists():
            for e in json.loads((d / "evis_plan.json").read_text())["stage2_lowering"]:
                entries.setdefault(loop_of(e["function"]), []).append(e)
        return entries, {(x["function"], x["header"]): (x["action"], x["why"]) for x in rows(d / "apply.jsonl") if "header" in x and "action" in x}

    def test_without_lto_nobody_sees_the_other_crate(self):
        ((hook, row, turn),) = self.loops("off", "vec")["far_curve"]
        self.assertEqual((hook, turn, row["why"]), (EARLY, None, "a call of a function that is defined elsewhere"))
        self.assertNotIn("far_curve", self.plan("off")[0])
        names = {r["metadata"]["function"] for f in (self.kept["off", "app_crate"] / "contracts").glob("*.jsonl") for r in rows(f) if "metadata" in r}
        self.assertFalse([n for n in names if n.endswith("5curve")])

    def test_with_fat_lto_the_loop_is_described_proved_and_lowered(self):
        self.assertNotIn(("fat", "helper_crate"), self.kept)  # it waits for the link
        ((hook, row, turn),) = self.loops("fat", "vec")["far_curve"]
        self.assertEqual((hook, row.get("why", "")), (LINKED, ""))
        self.assertEqual([len(x) for x in turn["callees"]], [64])
        entries, log = self.plan("fat")
        (e,) = entries["far_curve"]
        self.assertEqual((e["kind"], e["hook"], e["header"], e["params"]["turn_sha256"]), ("vec_lanes", LINKED, row["header"], row["turn"]))
        self.assertRegex(e["proof"], r"^bitwuzla\+z3:[0-9a-f]{64}$")
        self.assertEqual(log[e["function"], e["header"]], ("lowered", ""))
        said = json.loads((self.kept["fat", "app_crate"] / "evis_plan.proofs.json").read_text())["evidence"][e["proof"].split(":")[1]]
        self.assertEqual([x["function"].endswith("12helper_crate5curve") for x in said["callees"]], [True])
        self.assertTrue(said["proofs"] and all(p["proved"] for p in said["proofs"]))
        self.assertTrue(any(p["queries"] for p in said["proofs"]))

    def test_the_other_surveys_come_from_the_link_too(self):
        """surveyReduceFunction, surveyColdExitFunction and surveyDynOutFunction: each describes the turn of its loop at vectorizer_start"""
        for where, name in (("reduce", "far_most"), ("vec/coldexit", "far_cold"), ("vec/dynout", "far_keep")):
            with self.subTest(where):
                files = sorted((self.kept["fat", "app_crate"] / "survey" / where).glob("*.json"))
                self.assertTrue(files)
                for f in files:
                    m = json.loads(f.read_text())
                    self.assertEqual((m["hook"], len(m["functions"])), (LINKED, 1))  # one file for each function
                    self.assertTrue(m["loops"] or m.get("refused"))  # and none that says nothing
                ((hook, row, turn),) = self.loops("fat", where)[name]
                self.assertEqual((hook, row.get("why", "")), (LINKED, ""))
                self.assertTrue(turn)
                ((_, before, _),) = self.loops("off", where)[name]
                self.assertEqual(row["turn"], before["turn"])  # what a turn computes is the same without LTO

    def test_lowered_in_the_link(self):
        entries, log = self.plan("fat")
        for name, key in (("far_cold", "cold"), ("far_keep", "walker")):
            (e,) = entries[name]
            self.assertEqual((e["hook"], key in e["params"]), (LINKED, True))
            self.assertEqual(log[e["function"], e["header"]], ("lowered", ""))
        self.assertEqual({e["hook"] for es in entries.values() for e in es}, {LINKED})
        self.assertEqual({k: x for k, x in log.items() if x[0] == "skipped"}, {})

    def test_it_does_the_same(self):
        said = {job: run([program]).stdout for job, (program, _) in self.built.items()}
        self.assertEqual(len(set(said.values())), 1)
        text = next(iter(said.values()))
        self.assertEqual([x.split()[0] for x in text.splitlines()[-4:]], list(LOOPS))
        self.assertGreater(text.count("too much"), 50)  # and it did panic
        lock, bad = driver.audit(self.built["evis", "fat"][0])
        self.assertEqual(bad, [])
        self.assertIn("far_curve", {loop_of(x["function"]) for x in lock["applied"] if "function" in x})


if __name__ == "__main__":
    unittest.main(verbosity=2)
