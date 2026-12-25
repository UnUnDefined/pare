#!/usr/bin/env python3
"""Tests of WG-G.1: every engine of Wave G at work in the one library, by the way that a compilation takes.

    python3 /home/micah/work/pare-ood/pare_slot.py --slots 1 -- python3 -B tools/test_evis_wg_g1_integration.py [Class ...]

    Shipped    `evis rustc` compiles one program with a loop for each engine: survey, contracts, proofs, arbiter, plan, second pass. Each of these loops is lowered, and the
               program prints what it prints without us
    Choices    EVIS_DYNOUT_COMPACT, EVIS_DYNOUT_COPIES, EVIS_DYNOUT_BLOCKS, EVIS_PARSER_BITS
    Sanitized  survey and lowering of the same program by the plugin with ASan and UBSan
    Keys       what a proof is remembered under: any change of any file that proves is noticed, and what an instruction means does not depend on who was imported first
    Library    what libevis.so exports, and that both readers of a plan refuse the same entries

Classes do not depend on each other and may run side by side. EVIS_NO_PROOF_CACHE=1 proves everything anew.
"""
import ast
import functools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

from evis_cli import driver  # noqa: E402
from evis_opt import _context, arbiter, plan, plan_schema, seq, vec  # noqa: E402
from evis_opt.types import ACCEPTED, REJECTED  # noqa: E402
from evis_test_plugin import evis  # noqa: E402
from pare_opt_x86_ext import bitops_proofs, coldexit_proofs, dynout_proofs, kernels, machine, planner, proofs, reduce_proofs, strided_proofs  # noqa: E402

BASE = ROOT / "target/wg-g1-test"
WORK = BASE / f"work-{os.getpid()}"
once = functools.lru_cache(None)


def run(cmd, env=None, ok=True, **kw):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("PARE_", "EVIS_")) and k != "RUSTFLAGS"}
    r = subprocess.run([str(x) for x in cmd], env={**clean, **{k: str(v) for k, v in (env or {}).items()}}, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=900, **kw)
    if ok and r.returncode:
        raise AssertionError(f"{' '.join(map(str, cmd))[:400]}\n{r.stderr[-3000:]}")
    return r


def tearDownModule():
    shutil.rmtree(WORK, ignore_errors=True)


# -- the program ----------------------------------------------------------------------------------------------------------------------------

# A loop's name says who is expected to take it. `main` runs each on many inputs and prints a digest of all that came out.
PROGRAM = r"""
use std::hint::black_box;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice::{from_raw_parts as of, from_raw_parts_mut as to};

// seq_subset_scan: to the end of a word, and the characters of a string
#[inline(never)] pub unsafe fn subset_token(p: *const u8, n: usize) -> [u64; 3] {
    let (mut i, mut col, mut q) = (0usize, 0u64, 0u64);
    while i < n { match *p.add(i) { b' ' => break, b'%' => { i += 3; q = q.wrapping_mul(31).wrapping_add(col) } _ => { i += 1; col += 1 } } }
    [col, q, i as u64]
}
#[inline(never)] pub unsafe fn subset_chars(s: &str, out: *mut u32) -> [u64; 2] {
    let (mut k, mut line) = (0usize, 0u64);
    for c in s.chars() { out.add(k).write_unaligned(c as u32); k += 1; if c == '\n' { line = line.wrapping_mul(5).wrapping_add(k as u64) } }
    [k as u64, line]
}
// Turns that leave through a panic, and through a call that makes room
#[inline(never)] pub fn cold_sum(dst: &mut [u32], a: &[u32], b: &[u32]) { let n = dst.len().min(a.len()).min(b.len()); for i in 0..n { dst[i] = a[i].checked_add(b[i]).expect("too much"); } }
#[inline(never)] pub fn cold_push(v: &mut Vec<u8>, src: &[u8], k: u8) { for &x in src { v.push(x.rotate_left(3) ^ k); } }
// What is stored at a place that the data moves
#[inline(never)] pub unsafe fn moved_keep(p: *const u32, n: usize, q: *mut u32, t: u32, cap: usize) -> usize { let (out, mut k) = (to(q, cap), 0); for &x in of(p, n) { if x < t { out[k] = x; k += 1; } } k }
#[inline(never)] pub unsafe fn moved_again(q: *mut u8, n: usize, d: usize) { let out = to(q, 4096 + n); for i in 4096..4096 + n { out[i] = out[i - d]; } }
#[inline(never)] pub unsafe fn moved_escape(p: *const u8, n: usize, q: *mut u8, t: u8, cap: usize) -> usize {
    let (out, mut k) = (to(q, cap), 0);
    for &x in of(p, n) { if x == t { out[k] = 92; out[k + 1] = x; k += 2; } else { out[k] = x; k += 1; } }
    k
}
// Single operations that Wave G added, in functions: LLVM makes vector code of a loop that has them in it
#[inline(never)] fn mixed(x: u32, y: u32) -> u32 { (x.leading_zeros() + y.trailing_zeros()) ^ (x ^ y).reverse_bits() }
#[inline(never)] fn digit(x: u32) -> u8 { ((x / 10000) % 10) as u8 + b'0' }
#[inline(never)] pub unsafe fn bits_mixed(d: *mut u32, s: *const u32, t: *const u32, n: usize) { for i in 0..n { *d.add(i) = mixed(*s.add(i), *t.add(i)) } }
#[inline(never)] pub unsafe fn bits_digit(d: *mut u8, s: *const u32, n: usize) { for i in 0..n { *d.add(i) = digit(*s.add(i)) } }
// Numbers of seven bits per byte
#[inline(never)] pub fn varint_store(x: &[u8], out: &mut [u64], at: &mut usize) -> usize {
    let (mut i, mut n) = (0usize, 0usize);
    'all: while n < out.len() {
        let (mut v, mut s, mut j) = (0u64, 0u32, i);
        loop { if j >= x.len() { break 'all; } let b = x[j]; j += 1; v |= ((b & 0x7f) as u64).wrapping_shl(s); if b & 0x80 == 0 { break; } s += 7; }
        out[n] = v; n += 1; i = j;
    }
    *at = i;
    n
}
#[inline(never)] pub fn varint_sum(x: &[u8], at: &mut usize) -> u32 {
    let (mut i, mut t) = (0usize, 0u32);
    'all: while i < x.len() {
        let (mut v, mut s, mut j) = (0u32, 0u32, i);
        loop { if j >= x.len() { break 'all; } let b = x[j]; j += 1; v |= ((b & 0x7f) as u32).wrapping_shl(s); if b & 0x80 == 0 { break; } s += 7; }
        t = t.wrapping_add(v); i = j;
    }
    *at = i;
    t
}
// A function that a turn calls
#[inline(never)] fn curve(x: f64, y: f64) -> f64 { x.mul_add(y, 0.25).mul_add(x, -1.5).mul_add(x - y, y) }
#[inline(never)] pub unsafe fn callee_curve(d: *mut f64, s: *const f64, t: *const f64, n: usize) { for i in 0..n { *d.add(i) = curve(*s.add(i), *t.add(i)) } }
// A few bits of state: outside of strings some bytes count
#[inline(never)] pub unsafe fn parser_strings(p: *const u8, n: usize, s: *mut u32, marks: *mut u64) -> usize {
    let (mut i, mut q, mut e, mut c) = (0, *s & 1 != 0, *s & 2 != 0, 0u64);
    while i < n { let b = *p.add(i); let (slash, quote) = (b == b'\\', b == b'"'); if slash && !q { break }
        if !q && matches!(b, b'{' | b'}' | b'[' | b']' | b':' | b',') { c += 1; } q ^= quote && !e; e = slash && !e; i += 1; }
    *s = q as u32 | (e as u32) << 1; *marks = c; i
}

struct Some_(u64);
impl Some_ { fn next(&mut self) -> u64 { self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); self.0 >> 29 } fn below(&mut self, n: usize) -> usize { self.next() as usize % n } }
struct Digest(u64);
impl Digest { fn add(&mut self, x: impl std::fmt::Debug) { for b in format!("{x:?}").bytes() { self.0 = (self.0 ^ b as u64).wrapping_mul(0x100000001b3); } } fn say(self, name: &str) { println!("{name} {:016x}", self.0) } }

fn main() { unsafe {
    std::panic::set_hook(Box::new(|x| println!("{x}"))); // the message and the line
    let lengths: Vec<usize> = (0..70).chain([100, 127, 128, 129, 255, 1000, 4097]).collect();
    let mut r = Some_(7);
    macro_rules! each { ($name:ident, |$n:ident, $h:ident| $body:block) => { { let mut $h = Digest(0xcbf29ce484222325); for &$n in &lengths { for _ in 0..4 { $body } } $h.say(stringify!($name)); } } }
    each!(subset_token, |n, h| { let rare = 1 + r.below(60); let mut x: Vec<u8> = (0..n + 3).map(|_| if r.below(rare) == 0 { b"%%% \n"[r.below(5)] } else { b"abcdefg\xff"[r.below(8)] }).collect(); if n > 3 && r.below(2) == 0 { x[n - 1] = b' ' } h.add(subset_token(x.as_ptr(), n)); });
    each!(subset_chars, |n, h| { let rare = 1 + r.below(60); let x: String = (0..n).map(|_| if r.below(rare) == 0 { ['\n', 'é', '日', '😀'][r.below(4)] } else { (97 + r.below(26)) as u8 as char }).collect(); let mut out = vec![7u32; n + 9]; h.add(subset_chars(&x, out.as_mut_ptr())); h.add(out); });
    each!(cold_sum, |n, h| { let a: Vec<u32> = (0..n).map(|_| r.next() as u32 >> 1).collect(); let mut b: Vec<u32> = (0..n).map(|_| r.next() as u32 >> 1).collect(); if n > 0 && r.below(2) == 0 { let k = r.below(n); b[k] = u32::MAX }
        let mut d = vec![7u32; n]; let ok = catch_unwind(AssertUnwindSafe(|| cold_sum(&mut d, &a, &b))).is_ok(); h.add((ok, d)); });
    each!(cold_push, |n, h| { let x: Vec<u8> = (0..n).map(|_| r.next() as u8).collect(); let mut v = Vec::with_capacity(r.below(100)); v.push(1); for k in 0..3 { cold_push(&mut v, &x, k) } h.add((v.len(), v.capacity(), &v)); });
    each!(moved_keep, |n, h| { let x: Vec<u32> = (0..n).map(|_| r.next() as u32).collect(); let t = [0u32, 1 << 27, 1 << 31, !(1 << 27), !0][r.below(5)]; let mut out = vec![7u32; n + 1]; h.add(moved_keep(x.as_ptr(), n, out.as_mut_ptr(), t, n + 1)); h.add(out); });
    each!(moved_again, |n, h| { let mut x: Vec<u8> = (0..4096 + n).map(|_| r.next() as u8).collect(); let d = [1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64, 1000, 4096][r.below(14)]; moved_again(x.as_mut_ptr(), n, d); h.add(x); });
    each!(moved_escape, |n, h| { let rare = 1 + r.below(100); let x: Vec<u8> = (0..n).map(|_| if r.below(rare) == 0 { b'"' } else { r.next() as u8 }).collect(); let mut out = vec![7u8; 2 * n + 2]; h.add(moved_escape(x.as_ptr(), n, out.as_mut_ptr(), black_box(b'"'), 2 * n + 2)); h.add(out); });
    each!(bits_mixed, |n, h| { let (a, b): (Vec<u32>, Vec<u32>) = (0..n).map(|_| ((r.next() as u32) >> r.below(32), (r.next() as u32) >> r.below(32))).unzip(); let mut d = vec![7u32; n + 1]; bits_mixed(d.as_mut_ptr(), a.as_ptr(), b.as_ptr(), n); h.add(d); });
    each!(bits_digit, |n, h| { let a: Vec<u32> = (0..n).map(|_| (r.next() as u32) >> r.below(32)).collect(); let mut d = vec![7u8; n + 1]; bits_digit(d.as_mut_ptr(), a.as_ptr(), n); h.add(d); });
    each!(varint_store, |n, h| { let x = numbers(&mut r, n, 10); let (mut out, mut at) = (vec![7u64; [n / 2, n, n + 5][r.below(3)]], 0); h.add(varint_store(&x, &mut out, &mut at)); h.add((out, at)); });
    each!(varint_sum, |n, h| { let x = numbers(&mut r, n, 5); let mut at = 0; h.add(varint_sum(&x, &mut at)); h.add(at); });
    each!(callee_curve, |n, h| { let (a, b): (Vec<f64>, Vec<f64>) = (0..n).map(|_| (r.next() as f64 / 1e9 - 9.0, r.next() as f64 / 1e9 - 9.0)).unzip(); let mut d = vec![7f64; n + 1]; callee_curve(d.as_mut_ptr(), a.as_ptr(), b.as_ptr(), n); h.add(d.iter().map(|x| x.to_bits()).collect::<Vec<_>>()); });
    each!(parser_strings, |n, h| { let rare = 1 + r.below(200); let x: Vec<u8> = (0..n).map(|_| if r.below(rare) == 0 { b"\"\"\"\\{},:"[r.below(8)] } else { b"abc def[]"[r.below(9)] }).collect(); let (mut s, mut c) = (r.below(4) as u32, 0u64); h.add(parser_strings(x.as_ptr(), n, &mut s, &mut c)); h.add((s, c)); });
} }
fn numbers(r: &mut Some_, n: usize, most: usize) -> Vec<u8> {
    let (mut x, long) = (Vec::new(), 1 + r.below(most));
    while x.len() < n { for _ in 0..r.below(long) { x.push(r.next() as u8 | 0x80); } x.push(r.next() as u8 & 0x7f); }
    if r.below(3) == 0 { x.push(0x80) }
    x
}
"""
RUSTC = ["--edition=2021", "--crate-type=bin", "--crate-name=waveg", "-Copt-level=3", "-Ctarget-cpu=x86-64-v3", "-Ctarget-feature=+pclmulqdq", "-Ccodegen-units=1", "--cap-lints=allow"]
ON = {"EVIS_DYNOUT_COMPACT": "1", "EVIS_DYNOUT_COPIES": "1", "EVIS_PARSER_BITS": "1"}
# loop -> (kind of its entry, what has to stand in there)
WANT = {
    "subset_token": ("seq_subset_scan", lambda p: p["copy"] == "none" and p["peel"] >= 4),
    "subset_chars": ("seq_subset_scan", lambda p: p["copy"] == "widen1to4"),
    "cold_sum": ("vec_lanes", lambda p: p["cold"] == 1 and not p["again"]),
    "cold_push": ("vec_lanes", lambda p: p["cold"] == 1 and p["again"] == 1),
    "moved_keep": ("vec_lanes", lambda p: "walker" in p and "dynout" not in p),  # the one that keeps count, see `test_a_filter_keeps_count`
    "moved_again": ("vec_lanes", lambda p: p["dynout"]["mode"] == "copy"),
    "moved_escape": ("vec_lanes", lambda p: p["dynout"]["mode"] == "expand"),
    "bits_mixed": ("vec_lanes", lambda p: "cold" not in p and "dynout" not in p),
    "bits_digit": ("vec_lanes", lambda p: "cold" not in p and "dynout" not in p),
    "varint_store": ("seq_varint_decode", lambda p: p["sink"] == "decode_u64"),
    "varint_sum": ("seq_varint_decode", lambda p: p["sink"].startswith("sum_")),
    "callee_curve": ("vec_lanes", lambda p: "cold" not in p and "dynout" not in p),
    "parser_strings": ("seq_parser_bits", lambda p: p["again"] >= 8 and p["long"] >= 16),
}


def loop_of(function):
    """The name in PROGRAM of a function that rustc has given a longer one"""
    return next((n for n in WANT if function.endswith(f"{len(n)}{n}")), None)


@once
def shipped():
    """The program as rustc makes it, and as `evis rustc` makes it. (folder, what the second one kept: contracts, survey, plan, log)"""
    evis(), WORK.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix="shipped-", dir=WORK))
    (d / "in.rs").write_text(PROGRAM)
    run(["rustc", *RUSTC, d / "in.rs", "-o", d / "plain"])
    more = {k: os.environ[k] for k in ("EVIS_NO_PROOF_CACHE", "EVIS_SLOT_TICKET") if k in os.environ}
    r = run([ROOT / "bin/evis", "rustc", *RUSTC, d / "in.rs", "-o", d / "fast"],
            {**more, **ON, "EVIS_BACKEND": "libevis", "EVIS_STRICT": 1, "EVIS_KEEP": d / "keep", "EVIS_WORKERS": os.environ.get("EVIS_WORKERS", "1"), "EVIS_PYTHON": sys.executable})
    (kept,) = (d / "keep").iterdir()
    if not (kept / "evis_plan.json").exists():
        raise AssertionError(f"no plan: {r.stderr[-3000:]}")
    return d, kept


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


class Shipped(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir, cls.kept = shipped()
        cls.plan = json.loads((cls.kept / "evis_plan.json").read_text())
        cls.said = json.loads((cls.kept / "evis_plan.proofs.json").read_text())
        cls.entries = {}
        for e in cls.plan["stage2_lowering"]:
            if name := loop_of(e["function"]):
                cls.entries.setdefault(name, []).append(e)

    def test_every_engine_lowers_its_loop(self):
        log = {(x["function"], x["header"], x["kind"]): x for x in rows(self.kept / "apply.jsonl") if "action" in x and "header" in x}
        decisions = [(x.get("label") or x.get("function"), x["verdict"], x["reason"]) for x in self.said["arbiter_decisions"]]
        for name, (kind, fits) in WANT.items():
            with self.subTest(name):
                mine = [e for e in self.entries.get(name, ()) if e["kind"] == kind]
                self.assertTrue(mine, [x for x in decisions if name in str(x[0])])
                self.assertTrue(all(fits(e["params"]) for e in mine), [e["params"] for e in mine])
                for e in mine:
                    x = log[e["function"], e["header"], e["kind"]]
                    self.assertEqual((x["action"], x["why"]), ("lowered", ""))
        self.assertEqual([x for x in log.values() if x["action"] == "skipped"], [])  # nor is any other entry of this plan refused

    def test_it_does_the_same(self):
        plain, fast = (run([self.dir / x]).stdout.splitlines() for x in ("plain", "fast"))
        self.assertEqual({x.split()[0] for x in plain if x.split()[0] in WANT}, set(WANT))
        self.assertGreater(sum("too much" in x for x in plain), 50)  # and it did panic
        self.assertEqual(plain, fast)

    def test_the_lock(self):
        lock, bad = driver.audit(self.dir / "fast")
        self.assertEqual(bad, [])
        self.assertLessEqual({"vec_lanes", "seq_subset_scan", "seq_varint_decode", "seq_parser_bits"}, {e["kind"] for e in lock["plan"]["stage2_lowering"]})
        self.assertEqual(plan_schema.verify_plan(self.plan), (True, []))
        self.assertEqual(plan_schema.TIE_BREAK, tuple(self.plan["arbiter"]["tie_break"]))

    def test_what_is_in_the_turns(self):
        """The single operations of `bits_mixed` and `bits_digit` stand in the formula that was proved, and so does the fingerprint of the function that is called"""
        turns = {}
        for m in kernels.survey(self.kept / "survey/vec"):
            for x in m["loops"]:
                if "turn" in x and loop_of(x["function"]) in ("bits_mixed", "bits_digit", "callee_curve"):
                    turns[loop_of(x["function"])] = json.loads(m["turns"][x["turn"]]["text"])
        self.assertLessEqual({"ctlz", "cttz", "bitreverse"}, {n["op"] for n in turns["bits_mixed"]["nodes"]})
        self.assertLessEqual({"udiv", "urem"}, {n["op"] for n in turns["bits_digit"]["nodes"]})
        for name, t in turns.items():
            self.assertEqual([len(x) for x in t["callees"]], [64], name)

    def test_a_filter_keeps_count(self):
        """Two kernels are offered for `moved_keep`. The one of the cursors does not notice that data keeps few elements, so no loop gets it, and it does not keep the other one away"""
        said = [(x["verdict"], x["reason"]) for x in self.said["arbiter_decisions"] if "moved_keep" in str(x.get("label") or x.get("function")) and x["kind"] == "lanes"]
        self.assertEqual([v for v, why in said if "nothing in the kernel notices that" in why], [REJECTED], said)
        self.assertEqual(sorted(v for v, _ in said), sorted([ACCEPTED, REJECTED]), said)
        (e,) = self.entries["moved_keep"]
        x = self.said["evidence"][e["proof"].split(":")[1]]
        self.assertTrue(x["cursors"] and x["backoff"], sorted(x))
        self.assertTrue(x["proofs"] and all(p["proved"] for p in x["proofs"]))

    def test_folders_of_the_survey(self):
        """One layout for the plugin and for the planners"""
        there = {str(p.relative_to(self.kept / "survey").parent) for p in (self.kept / "survey").rglob("*.json*")}
        self.assertLessEqual({"vec", "vec/coldexit", "vec/dynout", "seq", "parsers", "."}, there)
        self.assertTrue((self.kept / "survey/subset_scan.jsonl").is_file())
        # What the passes of Wave G write is not a question to the older planner.
        ctx, where = _context.load(self.kept / "contracts"), self.kept / "survey/vec"
        inner, before = where / "coldexit/more.json", _context.depends(ctx, where)
        try:
            inner.write_text("{}")
            self.assertEqual(_context.depends(ctx, where), before)
            self.assertNotEqual(_context.depends(ctx, where / "coldexit"), before)
        finally:
            inner.unlink()


class Choices(unittest.TestCase):
    def modes(self, **env):
        with _context.environment(**{**dict.fromkeys((*ON, "EVIS_DYNOUT_BLOCKS")), **env}):
            made = vec.candidates(shipped()[1] / "contracts", shipped()[1] / "survey", int(os.environ.get("EVIS_WORKERS", "1")))
        return {c.params["dynout"]["mode"] for c in made if "dynout" in c.params}

    def test_cursors(self):
        self.assertEqual(self.modes(), set())  # each of them loses with some data, so nobody gets one without asking
        self.assertEqual(self.modes(EVIS_DYNOUT_COPIES=1), {"copy", "expand"})
        self.assertEqual(self.modes(EVIS_DYNOUT_COMPACT=1), {"compact"})
        self.assertEqual(self.modes(EVIS_DYNOUT_COMPACT=1, EVIS_DYNOUT_COPIES=1), {"copy", "expand", "compact"})
        self.assertNotIn("copy", self.modes(EVIS_DYNOUT_BLOCKS=1))  # a switch of its own
        for name in ("COMPACT", "COPIES", "BLOCKS"):
            for bad in ("yes", "2", " 1"):
                self.assertRaises(SystemExit, self.modes, **{f"EVIS_DYNOUT_{name}": bad})

    def test_parser_bits(self):
        kinds = {}
        for on in (None, 0, 1):
            with _context.environment(EVIS_PARSER_BITS=on):
                made = seq.candidates(shipped()[1] / "contracts", shipped()[1] / "survey", 1)
            kinds[on] = {c.plan_kind for c in made if loop_of(c.function) == "parser_strings"}
        self.assertNotIn("seq_parser_bits", kinds[None] | kinds[0])
        self.assertIn("seq_parser_bits", kinds[1])


class Sanitized(unittest.TestCase):
    """rustc itself does not run with ASan in front of it, so `opt` gets what rustc gives to LLVM"""

    def test_survey_and_lowering(self):
        so = evis(True)
        WORK.mkdir(parents=True, exist_ok=True)
        d = Path(tempfile.mkdtemp(prefix="asan-", dir=WORK))
        (d / "in.rs").write_text(PROGRAM)
        run(["rustc", *RUSTC, "-Cno-prepopulate-passes", "--emit=llvm-bc", d / "in.rs", "-o", d / "in.bc"])
        find = lambda n: run(["g++", f"-print-file-name={n}"]).stdout.strip()  # noqa: E731
        env = {"LD_LIBRARY_PATH": f"{run(['rustc', '--print', 'sysroot']).stdout.strip()}/lib", "LD_PRELOAD": f"{find('libasan.so')} {find('libubsan.so')}",
               "ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0:detect_container_overflow=0:halt_on_error=1", "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1"}

        def opt(*args, **more):
            r = run([kernels.LLVM / "opt", f"-load-pass-plugin={so}", *args], {**env, **more}, ok=False)
            self.assertEqual(r.returncode, 0, r.stderr[-3000:])
            self.assertNotRegex(r.stderr, "AddressSanitizer|runtime error")
        for x in ("contracts", "survey"):
            (d / x).mkdir()
        back = driver.Libevis()
        opt("-passes=default<O3>", "-disable-output", d / "in.bc", **back.survey_env(d))
        with _context.environment(**ON):
            made, _ = plan.make(d / "contracts", d / "survey", d / "evis_plan.json", int(os.environ.get("EVIS_WORKERS", "1")))
        mine = {loop_of(e["function"]) for e in made["stage2_lowering"]} - {None}
        self.assertGreaterEqual(mine, set(WANT) - {"cold_sum"}, set(WANT) - mine)
        opt("-passes=default<O3>,verify", d / "in.bc", "-o", d / "out.bc", EVIS_PLAN=d / "evis_plan.json", EVIS_LOG=d / "log", EVIS_LEGACY_ENV="0", EVIS_ENGINES="all")
        said = {loop_of(x["function"]): (x["action"], x["why"]) for x in rows(d / "log") if "header" in x and "action" in x and loop_of(x["function"])}
        self.assertEqual({n: x for n, x in said.items() if x[0] != "lowered"}, {})
        self.assertGreaterEqual(set(said), mine)


# -- what a proof is remembered under -------------------------------------------------------------------------------------------------------------

EXT = TOOLS / "pare_opt_x86_ext"
PROVERS = {"bitops_proofs": bitops_proofs, "coldexit_proofs": coldexit_proofs, "dynout_proofs": dynout_proofs, "reduce_proofs": reduce_proofs, "strided_proofs": strided_proofs, "proofs": proofs}


def imports(path):
    """The modules of tools/ that a file imports, wherever in it that happens"""
    out = set()
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            out |= {n.module, *(f"{n.module}.{a.name}" for a in n.names)}
    return {p for m in out if (p := TOOLS / f"{m.replace('.', '/')}.py").is_file()}


class Keys(unittest.TestCase):
    def test_every_file_that_proves_is_named(self):
        """Whatever can be reached from a prover, inside of this package, by any import"""
        there = {f for f in EXT.glob("*.py")}
        self.assertEqual({f.stem for f in there - set(proofs.HERE)}, set(proofs.APART))
        for name, m in PROVERS.items():
            self.assertEqual(m.HERE, proofs.HERE, name)
        todo, seen = [EXT / f"{n}.py" for n in (*PROVERS, "planner", "bitops_isa", "dynout_isa", "ifconv_isa", "reduce_isa", "machine", "meaning", "turns")], set()
        while todo:
            if (f := todo.pop()) not in seen:
                seen.add(f)
                todo += [g for g in imports(f) if g.parent == EXT]
        self.assertLessEqual(seen, set(proofs.HERE))
        self.assertGreater(len(seen), 12)
        self.assertLessEqual(set(proofs.HERE), set(planner.files()))
        for must in ("bitops_isa", "bitops_proofs", "coldexit_proofs", "dynout_isa", "dynout_proofs", "ifconv_isa", "kernels", "machine", "meaning", "planner", "proofs", "reduce_isa", "reduce_proofs", "strided_isa", "strided_proofs", "turns"):
            self.assertIn(EXT / f"{must}.py", proofs.HERE)

    def test_a_change_of_any_of_them_is_a_new_question(self):
        """One byte more in one of these files, and what was proved before is asked again. With copies of the files, in a cache of its own"""
        with tempfile.TemporaryDirectory() as d, mock.patch.object(machine, "OUT", Path(d) / "out"), _context.environment(EVIS_NO_PROOF_CACHE=1):
            files, asked = [], []
            for i, f in enumerate(proofs.HERE):
                (Path(d) / str(i)).mkdir()
                files.append(Path(shutil.copy(f, Path(d) / str(i) / f.name)))

            def prove():
                asked.append(1)
                return mock.Mock(verified=True, details={}, elapsed_ms=1)

            def ask():
                proofs.key.cache_clear()  # this process has read them already. Another one would not
                before = len(asked)
                self.assertTrue(proofs.remembered("a block", ["x"], prove, tuple(files))["proved"])
                return len(asked) > before
            try:
                self.assertEqual((ask(), ask()), (True, False))
                for f in files:
                    f.write_bytes(f.read_bytes() + b"#\n")
                    self.assertEqual((ask(), ask()), (True, False), f.name)
            finally:
                proofs.key.cache_clear()

    def test_a_turn_is_asked_again_as_well(self):
        """`planner.one_turn`: if a file, the time of the solvers, their version or the strict mode is another one"""
        from pare_contract import verify
        from pare_x86_core import solver
        asked = []

        def check(*job):
            asked.append(job)
            return {"proved": 1}, None

        def ask():
            before = len(asked)
            planner.one_turn(({"c": 1}, {}, "{}"))
            return len(asked) > before
        with tempfile.TemporaryDirectory() as d, mock.patch.object(machine, "OUT", Path(d) / "out"), mock.patch.object(planner, "check", check):
            copy = Path(shutil.copy(EXT / "bitops_isa.py", d))
            here = [copy if f.name == copy.name else f for f in planner.files()]
            with mock.patch.object(planner, "files", lambda: here):
                self.assertEqual((ask(), ask()), (True, False))
                copy.write_bytes(copy.read_bytes() + b"#\n")
                self.assertEqual((ask(), ask()), (True, False))
                for where, name, value in ((verify, "STRICT_SMT", not verify.STRICT_SMT), (verify, "TIMEOUT_MS", verify.TIMEOUT_MS + 1), (solver, "solver_versions", lambda: "others")):
                    with mock.patch.object(where, name, value):
                        self.assertEqual((ask(), ask()), (True, False), name)
                self.assertFalse(ask())

    def test_meaning_does_not_depend_on_the_order_of_imports(self):
        """Every rule comes from the same function, whoever was imported first. Each order in a process of its own"""
        some = [f"pare_opt_x86_ext.{m}" for m in ("machine", "meaning", "turns", "bitops_isa", "dynout_isa", "ifconv_isa", "reduce_isa", "strided_isa", "coldexit_proofs")] + ["pare_opt_x86.proofs", "pare_opt_pixel.proofs", "pare_opt_x86.varint_proofs"]
        text = """import importlib, json, sys
sys.path.insert(0, sys.argv[1])
for m in sys.argv[2:]: importlib.import_module(m)
from pare_opt_x86_ext import machine, meaning, turns
print(json.dumps({str(k): f"{f.__module__}.{f.__qualname__}" for k, f in machine.X._EXEC.items()} | {"formal": meaning.formal.__qualname__, "compute": turns.Turn.compute.__qualname__}, sort_keys=True))"""
        orders = [some, some[::-1], *([m] for m in some)]
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "order.py").write_text(text)
            running = []
            for order in orders:
                running.append(subprocess.Popen([sys.executable, "-B", str(Path(d) / "order.py"), str(TOOLS), *order], stdout=subprocess.PIPE, text=True))
                if len(running) % 2 == 0:
                    running[-1].wait()  # two at a time
            said = [p.communicate()[0] for p in running]
        self.assertEqual({p.returncode for p in running}, {0})
        self.assertEqual(len(set(said)), 1, [o[0] for o, s in zip(orders, said) if s != said[0]])
        self.assertGreater(len(json.loads(said[0])), 400)


# -- the library itself ------------------------------------------------------------------------------------------------------------------------

class Library(unittest.TestCase):
    def test_one_symbol_goes_out(self):
        self.assertEqual([x.split()[-1] for x in run(["nm", "-D", "--defined-only", evis()]).stdout.splitlines()], ["llvmGetPassPluginInfo"])

    def test_no_file_is_forgotten(self):
        """Every source file of Engine A is in the digest that surveys and plans carry"""
        text = (evis().parent / "obj/gen/evis_digests.cpp").read_text()
        self.assertEqual(re.search(r'evisVecSourceKey\(\) \{ return "([0-9a-f]{64})"', text)[1], kernels.computed_digest())
        here = {f.name for f in (ROOT / "llvm-plugin/evis").glob("evis_*.cpp")}
        self.assertLessEqual({"evis_vec_bitops.cpp", "evis_vec_callee_inline.cpp", "evis_vec_coldexit.cpp", "evis_vec_dynout.cpp", "evis_seq_subset_scan.cpp", "evis_seq_varint.cpp"}, here)

    def test_both_readers_refuse_the_same(self):
        """Parameters of the two kinds that came last. A plan with one bad entry does nothing at all, so Python must never write what C++ refuses."""
        scan = dict(loads=["1:0"], **{"class": "nib"}, tables=["00" * 16], set="f" * 64, copy="none", min=16)
        number = dict(loads=["1:0"], sink="sum_add", width=32, kernel="5" * 64, min=16)
        cases = [("seq_subset_scan", {**scan, **x}, fine) for x, fine in (({}, True), ({"copy": "widen1to4", "widen": "k"}, True), ({"copy": "widen1to4"}, False), ({"copy": "other"}, False), ({"copy": 1}, False), ({"loads": []}, False),
                                                                         ({"loads": ["1:0", "1:1"]}, False), ({"loads": [1]}, False), ({"loads": "1:0"}, False), ({"set": "f" * 63}, False), ({"set": "F" * 64}, False), ({"class": 3}, False),
                                                                         ({"tables": "00"}, False), ({"tables": []}, True), ({"min": 0}, False), ({"min": "16"}, False), ({"min": True}, False))]
        cases += [("seq_varint_decode", {**number, **x}, fine) for x, fine in (({}, True), ({"sink": None}, False), ({"width": "32"}, False), ({"kernel": "5" * 63}, False), ({"kernel": "g" * 64}, False), ({"loads": [""]}, True), ({"min": -1}, False))]
        WORK.mkdir(parents=True, exist_ok=True)
        d = Path(tempfile.mkdtemp(prefix="plans-", dir=WORK))
        (d / "in.ll").write_text('target triple = "x86_64-unknown-linux-gnu"\ndefine void @f() {\n  ret void\n}\n')
        lib = {"LD_LIBRARY_PATH": f"{run(['rustc', '--print', 'sysroot']).stdout.strip()}/lib"}
        for i, (kind, params, fine) in enumerate(cases):
            e = {"id": "x", "engine": "seq", "kind": kind, "function": "g", "region": "g#L1", "hook": "optimizer_early", "ir_sha256": "0" * 64, "header": 1, "priority": 1, "params": params, "proof": "none, this is a test"}
            with self.subTest(kind, **params):
                self.assertEqual(plan_schema._bad_params(kind, params) is None, fine)
                with mock.patch.object(plan_schema, "_bad_params", lambda *_: None):  # sealed, whatever stands in it
                    made = plan_schema.build_plan({"stage2_lowering": [e]}, kernels.evis_digest(), driver.Libevis().digests()[1])
                    plan_schema.write_plan(d / f"{i}.json", made)
                r = run([kernels.LLVM / "opt", f"-load-pass-plugin={evis()}", "-passes=evis-lower", "-disable-output", d / "in.ll"], {**lib, "EVIS_PLAN": d / f"{i}.json", "EVIS_LOG": d / f"{i}.log"}, ok=False)
                self.assertEqual("params:" in r.stderr + ((d / f"{i}.log").read_text() if (d / f"{i}.log").exists() else ""), not fine, r.stderr[-500:])

    def test_new_kinds_rank_behind_the_named_ones(self):
        for kind in ("seq_subset_scan", "seq_varint_decode"):
            self.assertNotIn(kind, plan_schema.TIE_BREAK)
            self.assertIn(kind, plan_schema.KINDS["seq"])
            self.assertIn(kind, arbiter.LENGTH_FIRST)


if __name__ == "__main__":
    unittest.main(verbosity=2)
