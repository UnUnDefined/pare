#!/usr/bin/env python3
"""Layer 2A tests: a proved fact changes the compiled code, everything else does not.

    python3 -B tools/test_pare_opt_hints.py [-v] [name filter]

Real rustc, both real plugins, the real gate. The functions of `SOURCE` contain panics and branches that LLVM 23 cannot
rule out and the solvers can, next to look-alikes that can really happen. Work files go to target/pare-opt-hints/test/.
"""
import copy
import ctypes as ct
import functools
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from pare_contract import census, fingerprint, hacks, laws, schema, verify  # noqa: E402
from pare_opt_hints import bench_hints, build, layouts, planner, versions  # noqa: E402

ONLY = ""
WORK = ROOT / "target/pare-opt-hints/test"
WORKERS = int(os.environ.get("PARE_WORKERS", 2))  # never more: this machine makes mistakes under load

# Every function takes a slice of u32 and a number, and gives a u64. `run_<name>` is what C calls: a panic comes back as PANIC.
PANIC = 0xDEAD_BEEF_DEAD_BEEF
HEAD = """#![crate_type = "cdylib"]
#![allow(unused)]
use std::panic::{catch_unwind, AssertUnwindSafe};
#[no_mangle] pub extern "C" fn quiet() { std::panic::set_hook(Box::new(|_| {})); }
#[no_mangle] #[inline(never)] pub extern "C" fn opaque(x: u32) -> u32 { std::hint::black_box(x) }
extern "C" { fn getppid() -> i32; }
type Run = unsafe extern "C" fn(*const u32, usize, u32) -> u64;
#[no_mangle] pub extern "C" fn sweep(f: Run, all: u32) -> u64 { let mut t = 0u64;
    let v: Vec<u32> = (0..1 << 16).collect();
    if all == 1 { let mut w = v.clone(); for hi in 0..1u32 << 16 { for (x, y) in w.iter_mut().zip(&v) { *x = y | hi << 16; } t = t.wrapping_mul(0x100000001b3) ^ unsafe { f(w.as_ptr(), w.len(), hi) }; } }
    for x in 0..1u32 << 24 { t = t.wrapping_mul(0x100000001b3) ^ unsafe { f(&x, 1, x) }; } t }
"""
WRAP = """#[no_mangle] pub unsafe extern "C" fn run_{name}(p: *const u32, n: usize, k: u32) -> u64 {{
    let s = std::slice::from_raw_parts(p, n); catch_unwind(AssertUnwindSafe(|| {name}(s, k))).unwrap_or(0xDEADBEEFDEADBEEF) }}
#[no_mangle] #[inline(never)] pub fn {name}(s: &[u32], k: u32) -> u64 {{ {body} }}
"""
# The square of a number is 0, 1 or 4 modulo 8, and LLVM only knows that it is not 2, 3, 6 or 7.
DEAD = {
    "sum_squares": "let mut t = 0u32; for &x in s { let r = x.wrapping_mul(x) & 7; if r == 5 { panic!() } t = t.wrapping_add(x ^ r); } t as u64",
    "square_table": "const T: [u32; 5] = [7, 11, 13, 17, 19]; let mut t = k; for &x in s { t = t.wrapping_mul(31).wrapping_add(T[(x.wrapping_mul(x) & 7) as usize]); } t as u64",
    "straight": "let r = k.wrapping_mul(k) & 7; if r == 5 { panic!() } (r + k / 3) as u64 + s.len() as u64",
    "by_switch": "let mut t = 1u64; for &x in s { t = t.wrapping_mul(7).wrapping_add(match x.wrapping_mul(x) & 7 { 0 => 11, 1 => 5, 4 => 3 + t / 9, 5 => panic!(), _ => 2 }); } t",
    "select_bit": "let mut t = k; for &x in s { let r = x.wrapping_mul(x) & 7; t = t.rotate_left(3) ^ if r == 5 { t / 7 } else { x }; } t as u64",
}
# The panics can happen, but whether they do is known before the loop starts.
TWICE = {
    "fill_at": "let mut out = [0u32; 64]; let (at, n) = ((k & 127) as usize, s.len()); let o = &mut out[..std::hint::black_box(64)]; let mut i = 0; "
               "while i < n { o[at + i] = s[i]; i += 1; } o.iter().fold(7u64, |t, &x| t.rotate_left(5) ^ x as u64)",
    "sum_down": "let mut t = 0u64; let mut i = k as usize; while i > 3 { i -= 1; t = t.wrapping_mul(3) ^ s[i] as u64; } t",
    "far_window": "let w = [k ^ 5; 300]; let w = &w[..std::hint::black_box(300)]; let d = (k >> 8) as usize; let mut t = 0u64; for &x in s { let x = x as usize; "
                  "t = t.rotate_left(7) ^ w[(x & 255) + d] as u64 ^ w[(x >> 9 & 127) + d] as u64; } t",
    # The only number of turns that is known is the one after which it panics. This once stopped the planner.
    "until_zero": "let w = [k ^ 5; 300]; let w = &w[..std::hint::black_box(300)]; let d = (k >> 8) as usize; let mut t = 0u64; let mut i = 0; loop { let x = s[i]; if x == 0 { break } "
                  "t = t.rotate_left(7) ^ w[(x & 255) as usize + d] as u64; i += 1; } t",
}
TABLES = {  # a chain of branches that is a small table
    "class_of": "let mut t = 0u8; for &x in s { let c = x as u8; let v = match c { 3 | 9 => 1, 7 => 9, 10..=99 => if c % 3 == 1 { 4 } else { c ^ 3 }, 0 | 1 => 77, _ => if c % 5 == 2 { 200 } else { 30 } }; "
                "t = t.rotate_left(1).wrapping_mul(5) ^ v; } t as u64",
}
LIVE = {  # as above, but what looks dead is not
    "live_square": "let mut t = 0u32; for &x in s { let r = x.wrapping_mul(x) & 7; if r == 4 { panic!() } t = t.wrapping_add(x ^ r); } t as u64",
    "live_table": "const T: [u32; 4] = [7, 11, 13, 17]; let mut t = k; for &x in s { t = t.wrapping_mul(31).wrapping_add(T[(x.wrapping_mul(x) & 7) as usize]); } t as u64",
    # The table is read at T[i - 1], and behind it a panic that happens for one entry only. The checker once took such a table for zeros.
    "before_table": "const T: [u8; 8] = [3, 1, 4, 1, 5, 9, 2, 6]; let mut t = 0u32; for &x in s { let i = (x & 7) as usize + 1; let v = T[i - 1]; if v == 9 { panic!() } t = t.wrapping_mul(3).wrapping_add(v as u32); } t as u64",
}
SLOW = {  # the panic is dead as long as the call without a contract does not happen, and alive after it
    "after_call": "let mut i = 0usize; let mut t = 0u32; for &x in s { if i > s.len() { panic!() } t = t.wrapping_mul(5).wrapping_add(i as u32 ^ x); i = i.wrapping_add(1); if x == 77 { if unsafe { getppid() } != -1 { i = usize::MAX } } } t as u64",
}
FUNCTIONS = {**DEAD, **TWICE, **TABLES, **LIVE, **SLOW}
SOURCE = HEAD + "".join(WRAP.format(name=n, body=b) for n, b in FUNCTIONS.items())
ARMS = ("placebo", "facts", "hints", "assume", "bare")
OPTIONS = ("-Cpanic=unwind",)


def compile_(where, source, arm, manifest=None, more=None, name="t"):
    """The shared library, and what rustc said."""
    where.mkdir(parents=True, exist_ok=True)
    src = where / f"{name}.rs"
    if not src.exists() or src.read_text() != source:
        src.write_text(source)
    so = where / f"{name}-{arm}.so"
    # Panics name the file they are in, so another directory would be another program.
    return so, build.rustc(src, so, arm, where / arm, manifest, (*OPTIONS, f"--remap-path-prefix={where}=/src"), more)


def planned(where, source, name="t"):
    """Compiled with both plugins looking on, and the manifest that follows from it."""
    so, _ = compile_(where, source, "record", name=name)
    m = planner.plan(where / "record/contracts", where / "record/record", workers=WORKERS, with_tables=True, everywhere=True)
    path = where / "hints.json"
    path.write_text(planner.seal(m))
    return so, m, path


@functools.lru_cache(None)
def everything():
    """All arms of SOURCE: {arm: library}, the manifest, its path."""
    shutil.rmtree(WORK / "main", ignore_errors=True)
    so, m, path = planned(WORK / "main", SOURCE)
    with ThreadPoolExecutor(WORKERS) as pool:
        libs = dict(zip(("native", "idle", *ARMS), pool.map(lambda a: compile_(WORK / "main", SOURCE, a, path)[0], ("native", "idle", *ARMS))))
    return {"record": so, **libs}, m, path


def of(manifest, name):
    """The hints of one function of SOURCE. Its symbol is its name."""
    return [h for f in manifest["functions"] if f["function"] == name for h in f["hints"]]


def fate(arm, where="main"):
    lines = [json.loads(x) for x in (WORK / where / arm / "stats.jsonl").read_text().splitlines()]
    return {k: v for r in lines for k, v in r["hints"]}, lines


def disassembly(so, name):
    text = subprocess.run(["objdump", "-d", "--no-show-raw-insn", f"--disassemble={name}", so], capture_output=True, text=True, check=True).stdout
    return "\n".join(x.split(":\t", 1)[1] for x in text.splitlines() if ":\t" in x)


def sealed(manifest, path):
    path.write_text(planner.seal(manifest))
    return path


@functools.lru_cache(None)
def loaded(so):
    lib = ct.CDLL(str(so))
    lib.quiet()
    return lib


def call(so, name, values, k):
    f = getattr(loaded(so), f"run_{name}")
    f.restype, f.argtypes = ct.c_uint64, (ct.POINTER(ct.c_uint32), ct.c_size_t, ct.c_uint32)
    return f((ct.c_uint32 * max(1, len(values)))(*values), len(values), k)


def inputs(rng):
    """Every small value alone, every value of 11 bits in long slices, and random ones of all lengths."""
    for v in range(300):
        yield [v], v
    for start in range(0, 2048, 97):
        yield list(range(start, start + 97)), start
    for _ in range(400):
        n, wide = rng.randrange(0, 80), rng.choice((3, 8, 32))
        yield [rng.getrandbits(wide) for _ in range(n)], rng.getrandbits(32)


class Hints(unittest.TestCase):
    """What the pass does with proved hints."""

    def test_every_dead_panic_is_hinted(self):
        _, m, _ = everything()
        for name in DEAD:
            self.assertTrue(of(m, name), name)
        for name, kind in (*((n, "version") for n in TWICE), *((n, "table") for n in TABLES)):
            self.assertEqual({h["kind"] for h in of(m, name)}, {kind}, name)
        for h in (h for f in m["functions"] for h in f["hints"]):
            self.assertEqual(h["requires"], ["guard"] if h["kind"] == "version" else [])  # nothing is changed for all inputs that was proved for some
            self.assertGreater(h["solver_goals"] + h["rewritten"], 0)
        self.assertEqual({h["kind"] for h in of(m, "sum_squares")}, {"edge"})
        self.assertTrue(of(m, "square_table")[0]["panic"])
        self.assertTrue(of(m, "by_switch")[0]["tests"].startswith("switch"))
        self.assertIn("bit", {h["kind"] for h in of(m, "select_bit")})

    def test_nothing_alive_is_hinted(self):
        _, m, _ = everything()
        for name in (*LIVE, *SLOW):
            self.assertEqual(of(m, name), [], name)

    def test_all_are_applied(self):
        _, m, _ = everything()
        ids = {h["id"] for f in m["functions"] for h in f["hints"]}
        for arm in ("hints", "assume", "bare"):
            did, lines = fate(arm)
            self.assertEqual(did, dict.fromkeys(ids, "applied"), arm)
            self.assertEqual(sum(r["rejected_functions"] for r in lines), 0)
        did, _ = fate("facts")
        kinds = {h["id"]: h["kind"] for f in m["functions"] for h in f["hints"]}
        self.assertEqual(did, {i: "not asked for" if k == "version" else "applied" for i, k in kinds.items()})
        did, lines = fate("placebo")
        self.assertEqual((did, sum(r["applied"] for r in lines)), ({}, 0))

    def test_the_panic_is_gone(self):
        libs, _, _ = everything()
        calls = lambda arm, name: len(re.findall(r"\bcall\b", disassembly(libs[arm], name)))  # noqa: E731
        for name in ("sum_squares", "square_table", "straight", "by_switch"):
            self.assertGreater(calls("native", name), 0, name)
            self.assertGreater(calls("placebo", name), 0, name)
            for arm in ("hints", "assume", "bare"):
                self.assertEqual(calls(arm, name), 0, (arm, name))
        for name in ("live_square", "live_table", "before_table"):
            self.assertGreater(calls("hints", name), 0, name)

    def test_the_loop_is_vectorized(self):
        """The panic was all that kept LLVM from it, and simplifying once more without the hint does not help."""
        libs, _, _ = everything()
        wide = lambda arm: "ymm" in disassembly(libs[arm], "sum_squares")  # noqa: E731
        self.assertEqual({a: wide(a) for a in ("native", "placebo", "hints")}, {"native": False, "placebo": False, "hints": True})

    def test_second_copy_of_a_loop(self):
        """The copy for numbers that pass the test has no panic, so LLVM sees that it is a memcpy. The old loop is still there for all others."""
        libs, _, _ = everything()
        fast = lambda arm: "memcpy" in disassembly(libs[arm], "fill_at")  # noqa: E731
        self.assertEqual({a: fast(a) for a in ("native", "placebo", "facts", "hints")}, {"native": False, "placebo": False, "facts": False, "hints": True})
        calls = {a: len(re.findall(r"\bcall\b", disassembly(libs[a], "fill_at"))) for a in ("native", "hints")}
        self.assertEqual(calls["hints"], calls["native"] + 1)  # the memcpy, and every panic there was

    def test_on_both_sides_of_the_test(self):
        """Every start and length around the place where the first index is out of range, and numbers whose sums would wrap."""
        libs, _, _ = everything()
        rng, top = random.Random(7), 1 << 32
        words = [rng.getrandbits(32) for _ in range(90)]
        jobs = [("fill_at", words[:n], at) for at in range(128) for n in range(0, 80)]
        jobs += [("sum_down", words[:n], k) for n in range(0, 40) for k in (*range(0, 44), top - 1, top - 4, top >> 1)]
        jobs += [("far_window", list(range(first, first + n)), d << 8 | 9) for d in (*range(0, 310), (1 << 24) - 1) for n, first in ((0, 0), (1, 0), (1, 255), (1, 127 << 9), (3, 254), (90, 200))]
        jobs += [("until_zero", [*range(first, first + n), *end], d << 8 | 9) for d in (*range(0, 310), (1 << 24) - 1) for n, first in ((0, 0), (1, 1), (1, 255), (60, 200)) for end in ((), (0,), (0, 5))]
        panics = {}
        for name, values, k in jobs:
            want = call(libs["native"], name, values, k)
            panics.setdefault(name, set()).add(want == PANIC)
            for arm in ("facts", "hints", "assume", "bare"):
                self.assertEqual(call(libs[arm], name, values, k), want, (arm, name, len(values), k))
        self.assertEqual(panics, dict.fromkeys(TWICE, {True, False}))

    def test_few_turns_take_the_old_loop(self):
        """The number of turns is tested before the rest of the test is computed, and it is part of what was proved."""
        _, m, _ = everything()
        for name in ("fill_at", "sum_down"):
            h, = of(m, name)
            first = h["guard"][h["first"]]
            self.assertEqual((first["op"], first["w"]), ("ule", 1), name)
            least = int(h["guard"][first["a"][0]]["v"])
            self.assertGreaterEqual(least, versions.FEWEST)
            seen, stack = set(), [len(h["guard"]) - 1]  # what has to be true if the whole test is
            while stack:
                i = stack.pop()
                seen.add(i)
                stack += h["guard"][i].get("a", []) if h["guard"][i]["op"] == "and" and h["guard"][i]["w"] == 1 else []
            self.assertIn(h["first"], seen, name)
        for cost, ways in ((1, 1), (6, 1), (12, 3), (24, 1), (24, 0)):
            self.assertGreaterEqual(versions.pays(cost, ways), versions.FEWEST)
            self.assertGreaterEqual(versions.pays(cost + 1, ways), versions.pays(cost, ways))
        n, k, limit = {"op": "arg", "w": 64, "at": 0}, {"op": "const", "w": 64, "v": "4"}, {"op": "const", "w": 64, "v": "99"}
        rest = [{"op": "add", "w": 64, "a": [0, 0]}, {"op": "ule", "w": 1, "a": [2, 1]}]
        both = [n, limit, *rest, k, {"op": "ule", "w": 1, "a": [4, 0]}, {"op": "and", "w": 1, "a": [5, 3]}]
        self.assertEqual((versions.operations([n, limit, *rest]), versions.operations(both), versions.operations(both, 5)), (2, 4, 2))  # what comes first is not part of the price

    def test_nothing_without_a_loop(self):
        """Only functions in which a loop changes are touched, and a panic that is tested for once is no reason."""
        _, m, _ = everything()
        plain = planner.plan(WORK / "main/record/contracts", WORK / "main/record/record", workers=WORKERS, only={"straight", "sum_squares", "fill_at"})
        self.assertEqual({f["function"] for f in plain["functions"]}, {"sum_squares", "fill_at"})
        self.assertEqual(plain["summary"]["not_used"]["hint dropped: no loop of the function changes"], len(of(m, "straight")))

    def test_only_where_a_run_says_so(self):
        """What a profile keeps: not what the same simplification does without a hint, and nothing that never ran."""
        _, m, _ = everything()
        names = sorted(f["function"] for f in m["functions"])[:5]
        better, placebo, worse, same, _ = names  # the fifth never ran
        cost = {better: (100, 90, 80), placebo: (100, 70, 70), worse: (100, 100, 101), same: (100, 100, 100)}
        kept, rows = planner.pick(m, *({f: n[i] for f, n in cost.items()} for i in range(3)))
        self.assertEqual([f["function"] for f in kept["functions"]], [better])
        self.assertEqual({r["function"]: r["kept"] for r in rows}, {better: True, placebo: False, worse: False, same: False})
        self.assertEqual(kept["summary"]["hints"], len(of(m, better)))
        self.assertEqual(planner.opened(planner.seal(kept)), json.loads(planner.seal(kept)))
        self.assertEqual(planner.plain("_RNvNtCs1t5Jn5jHOy_4yazi6decode"), "_RNvNtCs_4yazi6decode")

    def test_no_tables_unless_asked_for(self):
        """Without the option there are the same hints, and no table."""
        _, m, _ = everything()
        plain = planner.plan(WORK / "main/record/contracts", WORK / "main/record/record", workers=WORKERS, everywhere=True)
        rest = lambda m: {(f["function"], h["id"], h["kind"]) for f in m["functions"] for h in f["hints"] if h["kind"] != "table"}  # noqa: E731
        self.assertGreater(m["summary"]["table"], 0)
        self.assertNotIn("table", plain["summary"])
        self.assertEqual(rest(plain), rest(m))
        self.assertEqual(sum(len(f["hints"]) for f in plain["functions"]), len(rest(m)))

    def test_table(self):
        """Branches became one load, and the table is right for each of its 256 entries, alone and after another one."""
        libs, m, _ = everything()
        h, = of(m, "class_of")
        self.assertEqual(len(h["values"]), 256)
        jumps = lambda arm: len(re.findall(r"^(?:j(?!mp)\w+|cmov\w+|set\w+)", disassembly(libs[arm], "class_of"), re.M))  # noqa: E731
        self.assertLess(jumps("bare"), jumps("native"))
        self.assertNotRegex(disassembly(libs["hints"], "class_of"), "imul|mul |cmov")
        self.assertRegex(disassembly(libs["native"], "class_of"), "mul")
        for x in range(256):
            self.assertEqual(call(libs["native"], "class_of", [x], 0), int(h["values"][x]))
            for more in ([], [x ^ 255], [x + 256, 7]):
                self.assertEqual(call(libs["hints"], "class_of", [x, *more], 0), call(libs["native"], "class_of", [x, *more], 0))

    def test_same_results(self):
        libs, _, _ = everything()
        rng, panics = random.Random(5), 0
        for values, k in inputs(rng):
            for name in FUNCTIONS:
                want = call(libs["native"], name, values, k)
                panics += want == PANIC
                self.assertFalse(want == PANIC and name in DEAD)
                for arm in ARMS:
                    self.assertEqual(call(libs[arm], name, values, k), want, (arm, name, k, values[:8]))
        self.assertGreater(panics, 500)

    def test_every_word_of_32_bits(self):
        """No solver: every u32 there is through both builds, in long slices, and the first 2^24 one by one."""
        libs, _, _ = everything()

        def sweep(job):
            arm, name = job
            f = loaded(libs[arm]).sweep
            f.restype, f.argtypes = ct.c_uint64, (ct.c_void_p, ct.c_uint32)
            return f(ct.cast(getattr(loaded(libs[arm]), f"run_{name}"), ct.c_void_p), int(name == "sum_squares"))
        jobs = [(a, n) for n in (*DEAD, *TABLES) for a in ("native", "hints")]
        with ThreadPoolExecutor(WORKERS) as pool:
            got = dict(zip(jobs, pool.map(sweep, jobs)))
        for name in (*DEAD, *TABLES):
            self.assertEqual(got["native", name], got["hints", name], name)
        self.assertEqual(len(set(got.values())), len(DEAD) + len(TABLES))


class NothingAsked(unittest.TestCase):
    def test_same_bytes(self):
        """Without a manifest the pass is not there, and recording changes nothing."""
        libs, _, _ = everything()
        native = libs["native"].read_bytes()
        self.assertEqual(native, libs["idle"].read_bytes())
        self.assertEqual(native, libs["record"].read_bytes())

    def test_live_functions_are_untouched(self):
        libs, _, _ = everything()
        for name in (*LIVE, *SLOW):
            for arm in ARMS:
                strip = lambda t: re.sub(r"\s[0-9a-f]+ <|#.*|\b0x[0-9a-f]+\(%rip\)|[0-9a-f]+(?= <)", "", t)  # noqa: E731  (addresses move)
                self.assertEqual(strip(disassembly(libs[arm], name)), strip(disassembly(libs["native"], name)), (arm, name))


class Planner(unittest.TestCase):
    """Who has no proof gets no hint."""

    @classmethod
    def setUpClass(cls):
        everything()
        cls.contracts, cls.records = WORK / "main/record/contracts", WORK / "main/record/record"
        cls.regions = {c["metadata"]["region_id"]: (c, near) for c, near in planner.read_contracts(cls.contracts)}
        cls.record = {f: r for (_, f), r in planner.read_records(cls.records).items()}

    def region(self, name):
        return census.family(*self.regions[name]).settled()

    def exits(self, r, kind="noreturn_panic"):
        return [i for i, x in enumerate(r.contract["exits"]) if x["target_kind"] == kind]

    def test_live_exit_is_refused(self):
        for name in LIVE:
            r = self.region(f"{name}#L0")
            for i in self.exits(r):
                with self.assertRaisesRegex(planner.Refused, "not proved"):
                    planner.hints(r, self.record[name], laws.DeadGuard("exit", i, 0))

    def test_fast_path_is_refused(self):
        """There is a proof, it is right, and it is no reason to touch the code: after the call the panic can happen."""
        r = self.region("after_call#L0")
        self.assertTrue(schema.guarded(r.contract))
        i, = self.exits(r)
        p = hacks.gate(r, hacks.Candidate("test", laws.DeadGuard("exit", i, 0)))
        self.assertTrue(p.proved)
        self.assertEqual(p.requires, (hacks.FAST_PATH,))
        with self.assertRaisesRegex(planner.Refused, "fast path"):
            planner.hints(r, self.record["after_call"], laws.DeadGuard("exit", i, 0))
        self.assertGreater(everything()[1]["summary"]["not_used"]["region skipped: only its fast path is described"], 0)
        libs, *_ = everything()
        for arm in ("native", "hints", "assume"):  # and it does happen
            self.assertEqual(call(libs[arm], "after_call", [1, 77, 1], 0), PANIC)
            self.assertNotEqual(call(libs[arm], "after_call", [1, 76, 1], 0), PANIC)

    def test_other_claims_are_refused(self):
        r = self.region("sum_squares#L0")
        i, = self.exits(r)
        for claim in (laws.DeadGuard("exit", i, 1), laws.DeadGuard("exit", 99, 0), laws.DeadGuard("effect", 0, 0), laws.Cover(1, (0,), "add"), None):
            with self.assertRaises(planner.Refused):
                planner.hints(r, self.record["sum_squares"], claim)

    def test_record_of_another_function(self):
        r = self.region("sum_squares#L0")
        with self.assertRaisesRegex(planner.Refused, "other code"):
            planner.hints(r, self.record["live_square"], laws.DeadGuard("exit", self.exits(r)[0], 0))
        wrong = copy.deepcopy(self.record["square_table"])
        wrong["blocks"][of(everything()[1], "square_table")[0]["block"]]["ops"][0] = "fence"
        with self.assertRaisesRegex(planner.Refused, "other code"):
            r = self.region("square_table#L0")
            planner.hints(r, wrong, laws.DeadGuard("exit", self.exits(r)[0], 0))

    def test_every_exit_of_a_branch_needs_a_proof(self):
        """In an unrolled loop one branch is several exits. One that is alive keeps all of them."""
        r = self.region("sum_squares#L0")
        i, = self.exits(r)
        c = copy.deepcopy(r.contract)
        j = next(j for j in range(len(c["exits"])) if j != i)
        c["exits"][j].update(from_block=c["exits"][i]["from_block"], to_block=c["exits"][i]["to_block"])  # now the live way out uses the same branch
        both = census.family(c, {})
        with self.assertRaisesRegex(planner.Refused, "not proved|other code"):
            planner.hints(both, self.record["sum_squares"], laws.DeadGuard("exit", i, 0))

    def test_recheck(self):
        _, m, path = everything()
        self.assertEqual(planner.recheck(planner.opened(path.read_text()), self.contracts, self.records), [])

    def test_forged_copy_and_table(self):
        """A test that lets too much through, or a table with one wrong entry, does not survive the proof. The pass could not see it."""
        _, m, _ = everything()

        def bad(name, change):
            f = copy.deepcopy(next(f for f in m["functions"] if f["function"] == name))
            h, = f["hints"]
            change(h)
            return planner.recheck({"functions": [f]}, self.contracts, self.records)

        def always(h):
            h["guard"] = [{"op": "const", "w": 1, "v": "1"}]

        def further(h):  # the largest constant of the test, one more
            c = max((o for o in h["guard"] if o["op"] == "const"), key=lambda o: int(o["v"]))
            c["v"] = str(int(c["v"]) + 1)

        def swapped(h):
            o = next(o for o in h["guard"] if o["op"] in ("ult", "ule"))
            o["a"].reverse()

        def for_all(h):
            h["requires"] = []

        def later(h):  # the pass would test something else first
            h["first"] = len(h["guard"]) - 1
        self.assertEqual(len(bad("fill_at", later)), 1)
        for name in TWICE:
            self.assertEqual(bad(name, lambda h: None), [])
            for change in (always, further, swapped, for_all):
                self.assertEqual(len(bad(name, change)), 1, (name, change.__name__))
        self.assertEqual(bad("class_of", lambda h: None), [])
        for i in (0, 11, 255):
            (_, why), = bad("class_of", lambda h: h["values"].__setitem__(i, str(int(h["values"][i]) ^ 1)))
            self.assertTrue(why.startswith("not proved ("), why)  # and what the gate said

    def test_a_copy_is_not_a_fact(self):
        """What the second copy of a loop relies on is not proved for the loop itself, and nobody gets an unconditional hint out of it."""
        for name in TWICE:
            r = next(r for r in (self.region(k) for k in self.regions if k.startswith(f"{name}#L")) if self.exits(r))
            for i in self.exits(r):
                with self.assertRaisesRegex(planner.Refused, "not proved"):
                    planner.hints(r, self.record[name], laws.DeadGuard("exit", i, 0))

    def test_tampered_manifest(self):
        _, m, path = everything()
        text = path.read_text()
        with self.assertRaises(planner.Refused):
            planner.opened(text.replace('"to": ', '"to": 1', 1))
        live = self.region("live_square#L0")
        x = live.contract["exits"][self.exits(live)[0]]
        forged = {**of(m, "sum_squares")[0], "region": live.id, "contract": live.digest, "block": x["from_block"], "to": x["to_block"],
                  "tests": self.record["live_square"]["blocks"][x["from_block"]]["tests"], "claims": [{"claim": "DeadGuard", "what": "exit", "index": self.exits(live)[0], "value": 0}]}
        cases = {"not proved": ("live_square", forged)}
        good = of(m, "sum_squares")[0]
        for key, value in (("block", good["to"]), ("to", good["block"]), ("tests", "icmp ne i32"), ("contract", "0" * 64), ("loop", {"header": 0, "depth": 1}), ("panic", False)):
            cases[f"more than its proof {key}"] = "sum_squares", {**good, key: value}
        cases["no contract of this region"] = "sum_squares", {**good, "region": "sum_squares#L7"}
        for why, (function, h) in cases.items():
            f = {"module": self.record[function]["module"], "function": function, "fingerprint": self.record[function]["fingerprint"], "blocks": len(self.record[function]["blocks"]), "hints": [h]}
            bad = planner.recheck({"functions": [f]}, self.contracts, self.records)
            self.assertEqual(len(bad), 1, why)
            self.assertIn(re.sub(r" \w+$", "", why) if "more than" in why else why, bad[0][1])


class Pass(unittest.TestCase):
    """The pass has no opinion on what is true. It checks that the manifest is whole and about this very code."""

    def compiled(self, where, manifest, source=SOURCE, more=None, arm="hints"):
        """(library, fate of the hints, stderr)."""
        said = compile_(WORK / where, source, arm, manifest, more)
        path = WORK / where / arm / "stats.jsonl"
        return said[0], fate(arm, where)[0] if path.exists() else None, said[1]

    def same_as_native(self, so):
        self.assertEqual(so.read_bytes(), everything()[0]["native"].read_bytes())

    def test_broken_manifests(self):
        _, m, path = everything()
        text = path.read_text()
        fast = copy.deepcopy(m)
        fast["functions"][0]["hints"][0]["requires"] = [hacks.FAST_PATH]
        def with_(name, **change):
            other = copy.deepcopy(m)
            h, = next(f for f in other["functions"] if f["function"] == name)["hints"]
            h.update(change)
            return planner.seal(other)
        first = {f"first part {x}": with_("fill_at", first=x) for x in (-1, 10 ** 6, 1 << 32, "0", None)}
        first["first part of another width"] = with_("fill_at", first=next(i for i, o in enumerate(of(m, "fill_at")[0]["guard"]) if o["w"] != 1))
        guard, values, ways = of(m, "fill_at")[0]["guard"], of(m, "class_of")[0]["values"], of(m, "fill_at")[0]["ways"]
        forged = {"loop for all inputs": with_("fill_at", requires=[]), "fact with a test": with_("sum_squares", requires=["guard"]), "no test": with_("fill_at", guard=[]),
                  "test of the wrong width": with_("fill_at", guard=guard[:1]), "forward": with_("fill_at", guard=[{"op": "not", "w": 1, "a": [1]}, *guard]), "no way": with_("fill_at", ways=[]),
                  "short table": with_("class_of", values=values[:-1]), "large entry": with_("class_of", values=["256", *values[1:]]), "way out of the function": with_("fill_at", ways=[{**ways[0], "to": 10 ** 6}])}
        forged.update(first)
        twice = copy.deepcopy(m)
        hs = next(f for f in twice["functions"] if f["function"] == "sum_squares")["hints"]
        hs.append({**hs[0], "id": "again"})  # this one crashed the compiler once
        forged.update({"the same edge twice": planner.seal(twice), "the same way twice": with_("fill_at", ways=ways * 2)})
        bit, = of(m, "select_bit")  # numbers that would be small ones again after a conversion to 32 bits
        forged.update({f"far bit {n}": with_("select_bit", at=bit["at"] + (1 << n)) for n in (31, 32)})
        forged["deep loop"] = with_("select_bit", loop={**bit["loop"], "depth": bit["loop"]["depth"] + (1 << 32)})
        far = copy.deepcopy(m)
        far["functions"][0]["hints"][0]["block"] = 10 ** 6
        cases = {"changed": (text.replace('"to": ', '"to": 1', 1), "checksum"), "cut": (text[:-40], "not JSON"), "schema": (text.replace(planner.SCHEMA, "pare.opt_hints.v9"), "schema"),
                 "fast": (planner.seal(fast), "malformed"), "far": (planner.seal(far), "malformed"), "none": (None, "cannot read"), **{k: (v, "malformed") for k, v in forged.items()}}
        (WORK / "broken").mkdir(parents=True, exist_ok=True)
        for name, (body, why) in cases.items():
            name = name.replace(" ", "-")
            p = WORK / "broken" / f"{name}.json"
            p.write_text(body) if body is not None else p.unlink(missing_ok=True)
            so, did, said = self.compiled(f"broken-{name}", p)
            self.assertIn("is refused, no hint is applied", said, name)
            self.assertIn(why, said, name)
            self.assertIsNone(did, name)
            self.same_as_native(so)

    def test_changed_source(self):
        """A manifest for yesterday's code. Functions that changed, or that call one that did, are left alone, the others are not."""
        _, m, path = everything()
        for name, old, new in (("constant", "[7, 11, 13, 17, 19]", "[7, 11, 13, 17, 23]"), ("body", "t.wrapping_mul(31)", "t.wrapping_mul(33)")):
            source = SOURCE.replace(old, new, 1)
            self.assertNotEqual(source, SOURCE)
            so, did, _ = self.compiled(f"changed-{name}", path, source)
            hinted = {h["id"] for h in of(m, "square_table")}
            self.assertTrue(hinted)
            self.assertEqual({did[i] for i in hinted}, {"the function is not the one of the proof"})
            self.assertEqual({v for i, v in did.items() if i in {h["id"] for h in of(m, "straight")}}, {"applied"})

    def test_hint_in_the_wrong_place(self):
        """Even with the right fingerprint and a right checksum."""
        _, m, _ = everything()
        f = next(f for f in m["functions"] if f["function"] == "sum_squares")
        good, = f["hints"]
        other = next(b for b in range(f["blocks"]) if b not in (good["block"], good["to"]))
        for name, change, why in (("tests", {"tests": "icmp ne i32"}, "the branch tests something else"), ("to", {"to": other}, "the branch does not go there"), ("loop", {"loop": {"header": 0, "depth": 1}}, "not the loop of the proof"),
                                  ("depth", {"loop": {**good["loop"], "depth": 2}}, "not the loop of the proof"), ("block", {"block": good["to"], "to": other}, None)):
            wrong = {**m, "functions": [{**f, "hints": [{**good, **change}]}]}
            so, did, _ = self.compiled(f"wrong-{name}", sealed(wrong, WORK / f"wrong-{name}.json"))
            self.assertNotEqual(did[good["id"]], "applied", name)
            if why:
                self.assertEqual(did[good["id"]], why)
            self.same_as_native(so)

    def test_copy_or_table_in_the_wrong_place(self):
        _, m, _ = everything()

        def one(function, why, **change):
            f = next(f for f in m["functions"] if f["function"] == function)
            good, = f["hints"]
            wrong = {**m, "functions": [{**f, "hints": [{**good, **change}]}]}
            where = f"place-{function}-{'-'.join(change)}"
            so, did, _ = self.compiled(where, sealed(wrong, WORK / f"{where}.json"))
            self.assertEqual(did[good["id"]], why, (function, change))
            self.same_as_native(so)
        loop, table = of(m, "fill_at")[0], of(m, "class_of")[0]
        way, = loop["ways"]
        one("fill_at", "not the loop of the proof", loop={**loop["loop"], "depth": 2})
        one("fill_at", "the branch tests something else", ways=[{**way, "tests": "icmp ne i64"}])
        one("fill_at", "the branch does not go there", ways=[{**way, "to": 0}])
        inside = {"op": "value", "w": 64, "block": loop["block"], "at": 0}  # known only once the loop runs
        one("fill_at", "no such value in front of the loop", guard=[inside, {"op": "const", "w": 64, "v": "9"}, {"op": "ult", "w": 1, "a": [0, 1]}], first=2)
        one("class_of", "no such value", tests="phi i16")
        one("class_of", "the number is not there yet", of={**table["of"], "at": 10 ** 4})

    def test_branch_and_its_condition(self):
        """Closing the branch leaves a condition that nobody uses, and that has a hint too. The pass once deleted it too early."""
        _, m, _ = everything()
        contracts, records = WORK / "main/record/contracts", planner.read_records(WORK / "main/record/record")
        for name, region in (("sum_squares", "sum_squares#L0"), ("straight", "straight#fn")):
            r = census.family(*next((c, near) for c, near in planner.read_contracts(contracts) if c["metadata"]["region_id"] == region)).settled()
            f = next(f for f in m["functions"] if f["function"] == name)
            good, = [h for h in f["hints"] if h["kind"] == "edge"]
            exit_ = next(x for x in r.contract["exits"] if (x["from_block"], x["to_block"]) == (good["block"], good["to"]))
            bits = planner.hints(r, records[f["module"], name], laws.DeadGuard("node", exit_["cond"], 0))
            self.assertIn((good["block"], good["tests"]), {(h["block"], h["tests"]) for h in bits})
            both = {**m, "functions": [{**f, "hints": [good, *({"id": f"bit{i}", **h} for i, h in enumerate(bits))]}]}
            for arm in ("hints", "assume", "bare"):
                so, did, _ = self.compiled(f"both-{name}", sealed(both, WORK / f"both-{name}.json"), arm=arm)
                self.assertEqual(set(did.values()), {"applied"})
                self.assertEqual(len(did), 1 + len(bits))
                for values, k in (([1, 2, 3, 4, 5, 6, 7, 8, 9] * 5, 7), ([], 3)):
                    self.assertEqual(call(so, name, values, k), call(everything()[0]["native"], name, values, k))

    def test_both_ways_closed(self):
        _, m, _ = everything()
        f = next(f for f in m["functions"] if f["function"] == "straight")
        good, = f["hints"]
        record = next(r for (_, n), r in planner.read_records(WORK / "main/record/record").items() if n == "straight")
        rest = next(b for b in record["blocks"][good["block"]]["to"] if b != good["to"])
        wrong = {**m, "functions": [{**f, "hints": [good, {**good, "id": "other", "to": rest}]}]}
        so, did, _ = self.compiled("both", sealed(wrong, WORK / "both.json"))
        self.assertEqual(set(did.values()), {"every way out would be closed"})
        self.same_as_native(so)

    def test_any_first_part_is_harmless(self):
        """Whatever is tested first, failing it leads to the old loop, so every choice gives the same results."""
        _, m, _ = everything()
        f = next(f for f in m["functions"] if f["function"] == "fill_at")
        h, = f["hints"]
        for i in (i for i, o in enumerate(h["guard"]) if o["w"] == 1):
            so, did, _ = self.compiled(f"first-{i}", sealed({**m, "functions": [{**f, "hints": [{**h, "first": i}]}]}, WORK / f"first-{i}.json"))
            self.assertEqual(did[h["id"]], "applied")
            for n in (0, 1, 3, 7, 8, 9, 40, 64, 65):
                for at in (0, 1, 24, 56, 63, 64, 127):
                    self.assertEqual(call(so, "fill_at", list(range(n)), at), call(everything()[0]["native"], "fill_at", list(range(n)), at), (i, n, at))

    def test_what_became_of_the_loops(self):
        """The vectorizer runs after the pass anyway. Asking it to take a loop, or running it at once, gives the same results."""
        _, m, path = everything()
        for arm in ("trace", "force", "early"):
            so, did, _ = self.compiled("vector", path, arm=arm)
            self.assertEqual(set(did.values()), {"applied"})
            for values, k in ((list(range(60)), 3), (list(range(5)), 9), (list(range(80)), 60), ([], 0)):
                for name in FUNCTIONS:
                    self.assertEqual(call(so, name, values, k), call(everything()[0]["native"], name, values, k), (arm, name))
        seen = [json.loads(x) for x in (WORK / "vector/trace/trace.jsonl").read_text().splitlines()]
        ids = {h["id"]: n for n in TWICE for h in of(m, n)}
        self.assertLessEqual({r["id"] for r in seen}, set(ids))
        self.assertNotIn("fill_at", {r["function"] for r in seen})  # it is a memcpy now
        self.assertIn("sum_down", {r["function"] for r in seen})

    def test_verifier_has_the_last_word(self):
        """With the trial copy broken on purpose nothing is changed, and the pass says so."""
        _, m, path = everything()
        so, did, said = self.compiled("fault", path, more={"PARE_HINTS_FAULT": "1"})
        self.assertEqual(set(did.values()), {"refused by the verifier"})
        self.assertIn("LLVM does not accept the changed copy", said)
        self.same_as_native(so)

    def test_other_options(self):
        """Compiled for another processor the functions carry other attributes, and nothing fits."""
        _, m, path = everything()
        src, so = WORK / "main/t.rs", WORK / "main/t-other.so"
        build.rustc(src, so, "hints", WORK / "other/hints", path, (*OPTIONS, f"--remap-path-prefix={WORK / 'main'}=/src", "-Ctarget-cpu=x86-64-v2"))
        self.assertEqual(set(fate("hints", "other")[0].values()), {"the function is not the one of the proof"})


class RealCode(unittest.TestCase):
    def test_png_splat(self):
        """`png::adam7::expand_pass_splat` reads a table at T[i - 1]. A wrong model of that table once "proved" that one of its exits, which can be
        taken, is dead. Whatever is hinted about this function has to survive runs of the contract, and the exit must not be hinted."""
        base = WORK / "png"
        shutil.rmtree(base, ignore_errors=True)
        src = census.export("image-png", base / "src")
        r = bench_hints.cargo(src, "record", base / "record", base / "target", jobs=WORKERS)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        only = {f for _, f in planner.read_records(base / "record/record") if "expand_pass_splat" in f}
        self.assertTrue(only)
        m = planner.plan(base / "record/contracts", base / "record/record", workers=WORKERS, only=only)
        self.assertGreater(m["summary"]["asked"], 0)
        contracts = {(c["metadata"]["module"], c["metadata"]["region_id"]): (c, near) for c, near in planner.read_contracts(base / "record/contracts") if c["metadata"]["function"] in only}
        runs, taken = 0, set()
        hinted = {(h["region"], x["index"]) for f in m["functions"] for h in f["hints"] for x in h["claims"] if x["what"] == "exit"}
        for c, near in contracts.values():
            turn = fingerprint.Turn(c, [x["cond"] for x in c["exits"]], 4000)
            for row in turn.outputs(turn.rows):
                runs += 1
                taken |= {(census.family(c, near).id, i) for i, v in enumerate(row) if v}
        self.assertGreater(runs, 100)
        self.assertEqual(hinted & taken, set())
        self.assertTrue(taken)


class BothLayers(unittest.TestCase):
    """Hints and x86 kernels in one build. The kernels are planned for the code that the hints have left."""

    SOURCE = HEAD + "".join(WRAP.format(name=n, body=b) for n, b in {
        # In one function a loop that gets a second copy without its panic, and a search that has a kernel.
        "copy_and_search": "let b = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }; let mut j = 0; while j < b.len() && b[j] != 200 { j += 1; } "
                           + TWICE["fill_at"].replace("fold(7u64", "fold(j as u64")}.items())

    def test_one_build(self):
        from pare_opt_x86 import kernels, planner as x86_planner
        os.environ.setdefault("EVIS_USE_LIBEVIS", "0")  # libevis.so has hints and contracts of its own, and would do everything twice
        where = WORK / "layers"
        shutil.rmtree(where, ignore_errors=True)
        for d in ("contracts", "record", "survey", "contracts2", "survey2"):
            (where / d).mkdir(parents=True)
        src = where / "t.rs"
        src.write_text(self.SOURCE)
        contract, hints = build.plugins()
        flags = [f"-Zllvm-plugins={p}" for p in (hints, contract, kernels.plugin())]

        def rustc(name, plugins=flags, **asked):  # native, because layer 2B wants to see AVX2 and BMI2 by name
            cmd = ["rustc", "--edition=2021", "-Copt-level=3", "-Ctarget-cpu=native", "-Ccodegen-units=1", *plugins, *OPTIONS, str(src), "-o", str(where / f"{name}.so")]
            r = subprocess.run(cmd, env={**build.clean(), **asked}, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-3000:])
            return where / f"{name}.so"

        def watch(n):
            return {"PARE_CONTRACT_OUT": str(where / f"contracts{n}"), "PARE_X86_SURVEY": str(where / f"survey{n}"), **{f"PARE_CONTRACT_{k}": str(v) for k, v in build.CONTRACT.items()}}
        native = rustc("native", [])
        rustc("look", PARE_HINTS_RECORD=str(where / "record"), **watch(""))
        m = planner.plan(where / "contracts", where / "record", workers=WORKERS, only={"copy_and_search"})
        self.assertIn("version", m["summary"])
        given = {"PARE_HINTS_FILE": str(sealed(m, where / "hints.json"))}
        rustc("hints", **given, **watch("2"))
        mine = lambda c: c["metadata"]["function"] == "copy_and_search"  # noqa: E731
        old, new = (x86_planner.make(where / f"contracts{n}", where / f"survey{n}", WORKERS, mine)[0] for n in ("", "2"))
        self.assertTrue(old and new)
        fate = {}
        for name, entries in (("stale", old), ("combined", new)):
            kernels.write_plan(where / f"{name}.json", entries)
            so = rustc(name, **given, PARE_X86_PLAN=str(where / f"{name}.json"), PARE_X86_LOG=str(where / f"{name}.jsonl"))
            fate[name] = {json.loads(x)["action"] for x in (where / f"{name}.jsonl").read_text().splitlines()}
            for n in (0, 1, 3, 9, 20, 63, 64):
                for at in (0, 1, 40, 64, 100):
                    for stop in (0, n // 2, n):
                        values = [0x01010101 * (7 if i != stop else 200) for i in range(n)]
                        self.assertEqual(call(so, "copy_and_search", values, at), call(native, "copy_and_search", values, at), (name, n, at, stop))
        self.assertEqual(fate, {"stale": {"skipped"}, "combined": {"lowered"}})  # a proof about the code before the hints is worth nothing after them


class Layouts(unittest.TestCase):
    def test_another_order(self):
        """The same program with its functions elsewhere."""
        deps = WORK / "layouts/deps"
        shutil.rmtree(deps.parent, ignore_errors=True)
        deps.mkdir(parents=True)
        src = deps.parent / "workloads.rs"
        src.write_text("".join(f"#[inline(never)] #[no_mangle] fn part{i}(x: u64) -> u64 {{ std::hint::black_box(x) * {i + 3} + {i} }}\n" for i in range(9))
                       + "fn main() { println!(\"{}\", " + "".join(f"part{i}(" for i in range(9)) + "std::env::args().count() as u64" + ")" * 9 + "); }\n")
        r = subprocess.run(["rustc", "-O", src, "-o", deps / "workloads-0", f"-Clinker={layouts.LINKER}"], capture_output=True, text=True, env=build.clean())
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        said, orders = set(), set()
        for seed in (1, 2, 2, 3):
            so = layouts.link(deps.parent / "workloads", seed, deps.parent / f"order-{seed}")
            said.add(subprocess.run([so], capture_output=True, text=True, check=True).stdout)
            at = [x.split() for x in subprocess.run(["nm", so], capture_output=True, text=True, check=True).stdout.splitlines() if " part" in x]
            orders.add(tuple(name for *_, name in sorted(at)))
        self.assertEqual((len(said), len(orders)), (1, 3))


def load_tests(loader, tests, pattern):
    out = unittest.TestSuite()
    for case in (Hints, NothingAsked, Planner, Pass, BothLayers, Layouts, RealCode):
        for t in loader.loadTestsFromTestCase(case):
            if ONLY in t.id():
                out.addTest(t)
    return out


if __name__ == "__main__":
    verify.TIMEOUT_MS = 4000
    assert hashlib.sha256(b"").hexdigest().startswith("e3b0")
    args = [a for a in sys.argv[1:] if a.startswith("-")]
    build.isolate()
    ONLY = next((a for a in sys.argv[1:] if not a.startswith("-")), "")
    WORK /= ONLY.strip(".") or "all"  # so that several of these can run side by side
    unittest.main(argv=[sys.argv[0], *args])
