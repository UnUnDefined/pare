#!/usr/bin/env python3
"""Tests of layer 2C: `llvm-plugin/pare_x86_parsers.cpp` and `tools/pare_opt_parsers`.

    python3 -B tools/test_pare_opt_parsers.py [Class ...]

    Kernels    the proofs of all kernels, O1 to O5, x86-model, and the same with mistakes in them, which must fail
    Exact      a small Rust library, lowered: the same results as rustc's own code, with pages without access around input
               and output, input and output on top of each other, and tables that change at run time
    Refusals   loops that are nearly right, plans that were changed, old processors
    Binary     the proved bytes are in the library; without a plan nothing changes at all
    Sanitized  the plugin built with ASan and UBSan over the same library
"""
import ctypes
import functools
import itertools
import json
import os
import random
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

from pare_contract import schema  # noqa: E402
from pare_opt_parsers import bench, kernels, prefix_xor, proofs, state_skip  # noqa: E402
from pare_opt_x86 import bench_x86  # noqa: E402
from pare_x86_core import elf, model_check, solver  # noqa: E402

WORK = ROOT / os.environ.get("PARE_PARSERS_WORK", "target/pare-parsers-test")  # one folder for each process that runs at the same time
JOBS = 1
PAGE = 4096
LIB = {"LD_LIBRARY_PATH": str(proofs.P.LLVM.parent / "lib")}
U64, PTR = ctypes.c_uint64, ctypes.c_void_p

# -- the library --------------------------------------------------------------------------------------------------------

LIB_RS = r"""
type P = *const u8; type M = *mut u8;
// RUN. Copies until a byte that has a meaning.
#[no_mangle] pub unsafe extern "C" fn copy_until(p: P, n: usize, out: M) -> usize {
    let mut i = 0; while i < n { let b = *p.add(i); if b == b'"' || b == b'\\' || b < 0x20 { break } *out.add(i) = b; i += 1; } i }
// A machine whose classes, transitions and outputs are made at run time.
#[repr(C)] pub struct Dfa { trans: [u8; 128], output: [bool; 128], class: [u8; 256] }
#[no_mangle] pub unsafe extern "C" fn dfa_copy(p: P, n: usize, out: M, m: usize, d: &Dfa, s: *mut u8, got: *mut usize) -> usize {
    let (mut i, mut o, mut st) = (0, 0, *s);
    while i < n && o < m && st < 96 { let b = *p.add(i); let t = (st + d.class[b as usize]) as usize; if t >= 128 { break } st = d.trans[t]; if d.output[t] { *out.add(o) = b; o += 1; } i += 1; }
    *s = st; *got = o; i }
#[no_mangle] pub unsafe extern "C" fn dfa_skip(p: P, n: usize, d: &Dfa, s: *mut u8, lines: *mut u64) -> usize {
    let (mut i, mut st, mut l) = (0, *s & 63, 0u64);
    while i < n { let t = (st + (d.class[*p.add(i) as usize] & 7)) as usize; st = d.trans[t & 127] & 63; if st == 8 { l += 1; } i += 1; }
    *s = st; *lines = l; i }
// The length of the output lives in memory and is written in every turn.
#[repr(C)] pub struct Buf { at: M, len: usize }
#[no_mangle] pub unsafe extern "C" fn push_until(p: P, n: usize, v: &mut Buf) -> usize {
    let mut i = 0; while i < n { let b = *p.add(i); if b == b'<' || b == b'&' { break } let l = v.len; *v.at.add(l) = b; v.len = l + 1; i += 1; } i }
// Five states in code, no tables.
#[no_mangle] pub unsafe extern "C" fn five_states(p: P, n: usize, s: *mut u32, tags: *mut u64) -> usize {
    let (mut i, mut st, mut t) = (0, *s, 0u64);
    while i < n { let b = *p.add(i); st = match (st, b) { (0, b'<') => { t += 1; 1 } (0, _) => 0, (1, b'>') => 0, (1, b'"') => 2, (1, b'\'') => 3, (1, b'!') => 4, (1, _) => 1, (2, b'"') => 1, (2, _) => 2, (3, b'\'') => 1, (3, _) => 3,
        (4, b'>') => 0, (4, _) => 4, _ => return i }; i += 1; }
    *s = st; *tags = t; i }
// BITS.
#[no_mangle] pub unsafe extern "C" fn commas_outside(p: P, n: usize, s: *mut u8) -> u64 {
    let (mut q, mut c) = (*s & 1 != 0, 0u64); for i in 0..n { let b = *p.add(i); if b == b'"' { q = !q; } else if b == b',' && !q { c += 1; } } *s = q as u8; c }
#[no_mangle] pub unsafe extern "C" fn comment_bytes(p: P, n: usize, s: *mut u8) -> u64 {
    let (mut q, mut c) = (*s & 1 != 0, 0u64); for i in 0..n { let b = *p.add(i); if q { c += 1; if b == b'\n' { q = false; } } else if b == b'#' { q = true; } } *s = q as u8; c }
#[no_mangle] pub unsafe extern "C" fn strings(p: P, n: usize, s: *mut u32, marks: *mut u64) -> usize {
    let (mut i, mut q, mut e, mut c) = (0, *s & 1 != 0, *s & 2 != 0, 0u64);
    while i < n { let b = *p.add(i); let (slash, quote) = (b == b'\\', b == b'"'); if slash && !q { break }
        if !q && matches!(b, b'{' | b'}' | b'[' | b']' | b':' | b',') { c += 1; } q ^= quote && !e; e = slash && !e; i += 1; }
    *s = q as u32 | (e as u32) << 1; *marks = c; i }
#[no_mangle] pub unsafe extern "C" fn strings_comments(p: P, n: usize, s: *mut u32, marks: *mut u64) -> usize {
    let (mut i, mut q, mut e, mut h, mut c) = (0, *s & 1 != 0, *s & 2 != 0, *s & 4 != 0, 0u64);
    while i < n { let b = *p.add(i); let (slash, quote) = (b == b'\\', b == b'"'); if h && quote { break }
        if !q && !h && b == b'=' { c += 1; } h = if h { b != b'\n' } else { b == b'#' && !q }; q ^= quote && !e; e = slash && !e; i += 1; }
    *s = q as u32 | (e as u32) << 1 | (h as u32) << 2; *marks = c; i }
// What must stay as it is.
#[no_mangle] pub unsafe extern "C" fn bad_copy_xor(p: P, n: usize, out: M) -> usize { let mut i = 0; while i < n { let b = *p.add(i); if b == b'"' { break } *out.add(i) = b ^ 1; i += 1; } i }
#[no_mangle] pub unsafe extern "C" fn bad_copy_next(p: P, n: usize, out: M) -> usize { let mut i = 0; while i < n { let b = *p.add(i); if b == b'"' { break } *out.add(i) = *p.add(i + 1); i += 1; } i }
#[no_mangle] pub unsafe extern "C" fn bad_two_copies(p: P, n: usize, out: M, two: M) -> usize { let mut i = 0; while i < n { let b = *p.add(i); if b == b'"' { break } *out.add(i) = b; *two.add(2 * i) = b; i += 1; } i }
#[no_mangle] pub unsafe extern "C" fn bad_hash(p: P, n: usize, out: *mut u64) -> usize { let (mut i, mut s) = (0, 0u64); while i < n { let b = *p.add(i); if b == b'"' { break } s = s.rotate_left(5) ^ b as u64; i += 1; } *out = s; i }
#[no_mangle] pub unsafe extern "C" fn bad_back(p: P, n: usize) -> usize { let mut i = n; while i > 0 { if *p.add(i - 1) == b'"' { break } i -= 1; } i }
#[no_mangle] pub unsafe extern "C" fn bad_every_other(p: P, n: usize) -> usize { let mut i = 0; while i < n { if *p.add(2 * i) == b'"' { break } i += 1; } i }
#[no_mangle] pub unsafe extern "C" fn bad_wide(p: *const u16, n: usize, out: *mut u16) -> usize { let mut i = 0; while i < n { let b = *p.add(i); if b == 34 { break } *out.add(i) = b; i += 1; } i }
#[no_mangle] pub unsafe extern "C" fn bad_three_ring(p: P, n: usize, s: *mut u32) -> u64 {
    let (mut st, mut c) = (*s % 3, 0u64); for i in 0..n { let b = *p.add(i); if b == b'a' { st = if st == 2 { 0 } else { st + 1 }; } else if b == b',' && st == 0 { c += 1; } } *s = st; c }
#[no_mangle] pub unsafe extern "C" fn bad_nesting(p: P, n: usize, s: *mut u32) -> u64 {
    let (mut st, mut c) = (*s, 0u64); for i in 0..n { let b = *p.add(i); if b == b'(' { st = st.wrapping_add(1); } else if b == b')' { st = st.wrapping_sub(1); } else if st == 0 { c += b as u64; } } *s = st; c }
"""
RUNS = ("copy_until", "dfa_copy", "dfa_skip", "push_until", "five_states")
BITS = ("commas_outside", "comment_bytes", "strings", "strings_comments")
BAD = ("bad_copy_xor", "bad_copy_next", "bad_two_copies", "bad_hash", "bad_back", "bad_every_other", "bad_wide")
NO_BITS = ("bad_three_ring", "bad_nesting")  # no layers of bits. Their idle runs in one state are fine to skip


def run(cmd, env=None, ok=True, timeout=300):
    clear = {k: v for k, v in os.environ.items() if not k.startswith("PARE_")}
    r = subprocess.run([str(x) for x in cmd], env={**clear, **{k: str(v) for k, v in (env or {}).items()}}, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=timeout)
    if ok and r.returncode:
        raise RuntimeError(f"{cmd[0]} exited with {r.returncode}\n{r.stderr[-3000:]}")
    return r


def rustc(out, env=None, cpu="native", plugins=None):
    out.mkdir(parents=True, exist_ok=True)
    plugins = (bench.rb.plugin(), kernels.plugin()) if plugins is None else plugins
    run(["rustc", "--edition=2021", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3", f"-Ctarget-cpu={cpu}", "--cap-lints=allow", *(f"-Zllvm-plugins={p}" for p in plugins),
         "--crate-type=cdylib", "--crate-name=loops", WORK / "loops.rs", "-o", out / "libloops.so"], env)
    return out / "libloops.so"


def survey(name, cpu="native", plugins=None):
    d = WORK / name
    for x in ("contracts", "survey"):
        (d / x).mkdir(parents=True)
    rustc(d, cpu=cpu, plugins=plugins, env={"PARE_CONTRACT_OUT": d / "contracts", "PARE_PARSERS_SURVEY": d / "survey", **{f"PARE_CONTRACT_{k}": v for k, v in bench.rb.MODES.items()}, **LIB, "ASAN_OPTIONS": "detect_leaks=0"})
    return d / "contracts", d / "survey"


def lowered(name, entries, cpu="native", raw=None, plugins=None, env=None):
    """(library, function -> [(action, why)]) with these entries, or with the plan file `raw`"""
    d = WORK / name
    d.mkdir(parents=True)
    plan = raw or d / "plan.json"
    if raw is None:
        kernels.write_plan(plan, entries)
    so = rustc(d, cpu=cpu, plugins=plugins, env={"PARE_PARSERS_PLAN": plan, "PARE_PARSERS_LOG": d / "log", **(env or {})})
    said = {}
    for x in (d / "log").read_text().splitlines() if (d / "log").exists() else []:
        x = json.loads(x)
        said.setdefault(x["function"], []).append((x["action"], x["why"]))
    return so, said


def fingerprints(folder):
    return {n: p for n, v in state_skip.candidates(folder).items() for p in {p for p, _ in v}}


@functools.lru_cache(None)
def built():
    """The library without and with the plans of both planners."""
    proofs.ensure()
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    (WORK / "loops.rs").write_text(LIB_RS)
    out = {"plain": rustc(WORK / "plain"), "bare": rustc(WORK / "bare", plugins=()), "survey": survey("survey")}
    contracts, found = out["survey"]
    by_bits, why, no_bits = prefix_xor.make(contracts, fingerprints(found))
    runs, why_runs, no_runs = state_skip.make(contracts, found)
    out["bits"], out["runs"] = by_bits, [e for e in runs if e["function"] not in {x["function"] for x in by_bits}]
    out["evidence"], out["refused"] = {**why, **why_runs}, {"bits": no_bits, "runs": no_runs}
    out["lowered"], out["said"] = lowered("lowered", out["bits"] + out["runs"])
    return out


def setUpModule():
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0


# -- kernels --------------------------------------------------------------------------------------------------------------

SCAN_BREAKS = [  # (text, what, instead, class whose proof must fail)
    ("kRun", "cmp ecx, 4064", "cmp ecx, 4065", "nib"),  # one byte of the next page
    ("kRun", "cmova rax, rsi", "cmovb rax, rsi", "eq2"),  # passes n
    ("kRun", "jae 6f", "ja 6f", "eq3"),  # reads a block that starts where the loop has ended
    ("kRun", "    shrx eax, eax, edi\n", "", "sign"),  # bytes in front of the first one count
    ("kRun", "lea rcx, [rdi + 32]\n    and rcx, -32", "lea rcx, [rdi + 63]\n    and rcx, -32", "range"),  # leaves a gap
    ("kClass_nib", "vpcmpeqb ymm1, ymm1, ymm0", "vpcmpeqb ymm1, ymm1, ymm3", "nib"),
    ("kClass_nib", "vpshufb ymm1, ymm3, ymm0", "vpshufb ymm4, ymm3, ymm0", "nib"),  # changes a register that LLVM still needs
]
COPY_BREAKS = [
    ("cmp rdx, 32\n", "cmp rdx, 31\n"),  # stores in front of dst
    ("vmovdqu ymmword ptr [rdi + rdx - 32], ymm1\n", "vmovdqu ymmword ptr [rdi + rdx - 31], ymm1\n"),  # one byte too far
    ("cmp rax, rcx\n    jb 6b", "cmp rax, rdx\n    jb 6b"),  # a whole block over the end
    ("add rax, 32", "add rax, 33"),  # leaves a gap
    ("mov qword ptr [rdi + rdx - 8], rcx", "mov qword ptr [rdi + rdx - 8], rax"),
    ("cmp edx, 16\n", "cmp edx, 15\n"),
    ("mov ecx, dword ptr [rsi + rdx - 4]\n    mov dword ptr [rdi], eax", "mov dword ptr [rdi], eax\n    mov ecx, dword ptr [rsi + rdx - 3]"),
]


def with_text(text, what, instead, task):
    """`task` with one kernel changed. A change that is not there is an error, and so is one that leaves the code as it was."""
    real = kernels.texts()
    if real[text].count(what) != 1:
        raise AssertionError(f"{what!r} is not in {text} once")
    clear = lambda: (proofs.P.scan_code.cache_clear(), proofs.copy_code.cache_clear())  # noqa: E731
    kernels.texts = lambda: {**real, text: real[text].replace(what, instead)}
    clear()
    try:
        return task()
    finally:
        kernels.texts = lambda: real
        clear()


class Kernels(unittest.TestCase):
    def test_every_kernel_is_proved(self):
        rows = proofs.prove()
        self.assertEqual(len(rows), len(proofs.TASKS))
        self.assertEqual([r for r in rows if not r["proved"]], [])

    def test_the_obligations_take_less_than_a_second_and_spoiled_ones_are_refused(self):
        r = min((prefix_xor.check() for _ in range(2)), key=lambda r: max(r["seconds"].values()))
        self.assertEqual((r["failed"], r["accepted"]), ({}, {}))
        self.assertGreaterEqual(r["spoiled"], 10)
        self.assertLess(max(r["seconds"].values()), 1.0)
        for o in ("O1", "O2", "O3a", "O3b", "O3c", "O4", "O5"):
            self.assertTrue(any(k.startswith(o) for k in prefix_xor.obligations()), o)

    def test_broken_scans_are_not_proved(self):
        for text, what, instead, name in SCAN_BREAKS:
            with self.subTest(what=what, instead=instead):
                self.assertFalse(with_text(text, what, instead, lambda: proofs.P.scan(name)).verified)

    def test_broken_copies_are_not_proved(self):
        for what, instead in COPY_BREAKS:
            with self.subTest(what=what, instead=instead):
                self.assertFalse(with_text("kCopy", what, instead, proofs.copy).verified)

    def test_the_copy_needs_what_it_asks_for(self):
        self.assertFalse(solver.conclude("three bytes", lambda: proofs.Copy(lowest=3).run()).verified)
        self.assertFalse(solver.conclude("any overlap", lambda: proofs.Copy(apart=False).run()).verified)

    def test_other_laws_are_not_proved(self):
        layers, marks, counts = proofs.LAWS["pare_bits_two"]
        quote, slash = proofs.of('"'), proofs.of("\\")
        wrong = {"an escaped quote toggles": ([layers[0], (layers[1][0], [quote, quote])], marks, counts), "a backslash is no mark": (layers, [slash, proofs.NO, proofs.NO, proofs.NO], counts),
                 "another byte is counted": (layers, marks, [[proofs.of(";"), *counts[0][1:]]]), "a latch": ([layers[0], ([proofs.ANY, proofs.ANY - quote], layers[1][1])], marks, counts)}
        for name, law in wrong.items():
            with self.subTest(name):
                self.assertFalse(solver.conclude(name, lambda: proofs.bits("pare_bits_two", law)).verified)

    def test_every_instruction_agrees_with_x86_model(self):
        agreed, refused = proofs.P.against_model()
        self.assertGreater(len(agreed), 40)
        self.assertEqual({k: v for k, v in agreed.items() if v is not None}, {})
        self.assertEqual([k for k, v in refused.items() if not v], [], "a wrong claim was accepted")

    def test_tables_describe_their_set(self):
        rng, seen = random.Random(1), set()
        sets = [frozenset(x for x in range(256) if rng.random() < q) for q in (0.02, 0.3, 0.9, 0.98, 0.99) for _ in range(60)]
        sets += [frozenset(range(256)) - frozenset(t.encode()) for t in ("\"\\,\n", "<&>\r", '"', "\r\n")]
        for s in sets:
            if 0 < len(s) < 256:
                name, rows = kernels.tables(s)
                seen.add(name)
                self.assertEqual(kernels.skipped(name, rows), s)
        self.assertIn("nib", seen)

    def test_the_formula_on_integers(self):
        rng = random.Random(2)
        for _ in range(3000):
            k, c, s = rng.getrandbits(64), rng.getrandbits(64) & rng.getrandbits(64), rng.getrandbits(1)
            after, before = prefix_xor.block(k, c, s)
            now = s
            for i in range(64):
                self.assertEqual(before >> i & 1, now)
                now = (now & k >> i & 1) ^ (c >> i & 1)
                self.assertEqual(after >> i & 1, now)


# -- the same results --------------------------------------------------------------------------------------------------------

class Pair:
    """Both libraries, called with the same memory between pages without access."""

    def __init__(self, plain, other, pages=2):
        self.libs = ctypes.CDLL(str(plain)), ctypes.CDLL(str(other))
        self.src, self.dst, self.count = model_check.Arena(pages), model_check.Arena(pages), 0
        self.fresh = b"\xa5" * self.dst.size

    def call(self, name, args, before, cells=()):
        """Calls both. `before`: [(address, bytes)] put there in front of each call. All of the output pages are compared, the
        inputs, and the bytes of `cells`."""
        got = []
        for lib in self.libs:
            ctypes.memmove(self.dst.lo, self.fresh, self.dst.size)
            for at, data in before:
                ctypes.memmove(at, data, len(data))
            f = getattr(lib, name)
            f.restype, f.argtypes = U64, [PTR if not isinstance(a, int) or a > 1 << 32 else U64 for a in args]
            r = f(*args)
            got.append((r, ctypes.string_at(self.dst.lo, self.dst.size), [ctypes.string_at(at, len(data)) for at, data in before], [bytes(c) for c in cells]))
        self.count += 1
        if got[0] != got[1]:
            raise AssertionError(f"{name}: rustc {got[0][0]}, lowered {got[1][0]}, other {[x != y for x, y in zip(*got)]}, {len(before[0][1])} bytes at {before[0][0] % PAGE}: {before[0][1].hex()}")
        return got[0]


def texts(rng, n, usual, special):
    """Contents: long runs, short runs, one special byte, only special bytes, anything."""
    long_, short = 0.02, 0.25
    for q in (0, long_, short, 1):
        yield bytes(rng.choice(special) if rng.random() < q else rng.choice(usual) for _ in range(n))
    if n:
        at, x = rng.randrange(n), bytearray(rng.choice(usual) for _ in range(n))
        x[at] = rng.choice(special)
        yield bytes(x)
    yield rng.randbytes(n)


def spots(arena, n, k):
    """Addresses: up to the page behind, from the page in front, over the border between two pages."""
    return (arena.hi - n, arena.lo, arena.hi - n - k % 64, arena.lo + k % 64, arena.lo + PAGE - n // 2 - k % 32 if n < PAGE else arena.lo)[k % 5]


LENGTHS = [*range(0, 100), 127, 128, 129, 191, 192, 193, 200, 255, 256, 257, 400, 1000, 4000]
PLAIN = b"abcdefghijklmnopqrstuvwxyz 0123456789\xc3\xa4\xff\x80"


def dfa(rng, kind):
    """A machine as bytes of `Dfa`: a CSV reader, or anything. Four states of eight classes each, and the end at 96."""
    if kind == "csv":
        cls = bytearray(256)
        for x, c in ((",", 1), ("\n", 2), ('"', 3)):
            cls[ord(x)] = c
        trans, out = bytearray(128), bytearray(128)
        table = {0: [(8, 1), (0, 0), (96, 0), (16, 0)], 8: [(8, 1), (0, 0), (96, 0), (8, 1)], 16: [(16, 1), (16, 1), (16, 1), (24, 0)], 24: [(8, 1), (0, 0), (96, 0), (16, 1)]}
        for s, row in table.items():
            for c, (t, o) in enumerate(row):
                trans[s + c], out[s + c] = t, o
        return bytes(trans + out + cls)
    trans, out = bytes(rng.choice((0, 8, 16, 24)) if rng.random() < 0.3 else s & 120 & 31 for s in range(128)), bytes(rng.random() < 0.7 for _ in range(128))
    return trans + out + bytes(rng.randrange(8) if rng.random() < 0.05 else 0 for _ in range(256))


def exact(name, plain, other):
    """Every length up to 99 and some long ones, at the ends of pages, in all states."""
    rng, both = random.Random(name), Pair(plain, other)
    word = ctypes.create_string_buffer(8)
    more = ctypes.create_string_buffer(8)
    box = ctypes.create_string_buffer(512)
    at = lambda b: ctypes.addressof(b)  # noqa: E731
    k = 0
    for n in LENGTHS:
        special = {"copy_until": b'"\\\n\t', "push_until": b"<&", "five_states": b"<>\"'!", "comment_bytes": b"#\n", "commas_outside": b'",', "strings": b'"\\{},:', "strings_comments": b'"\\#=\n', "bad_nesting": b"()", "bad_three_ring": b"a,"}.get(name, b',\n"')
        for data in texts(rng, n, PLAIN.replace(b"a", b"") if name == "bad_three_ring" else PLAIN, special):
            for _ in range(3 if n < 200 else 2):
                k += 1
                src = spots(both.src, n, k)
                if name == "copy_until":
                    # just room for what is written: the first call finds out how much
                    room = both.call(name, (src, n, both.dst.lo + k % 40), [(src, data)])[0]
                    both.call(name, (src, n, both.dst.hi - room), [(src, data)])
                    both.call(name, (src, (n, 1 << 40, 2 ** 64 - 1)[k % 3] if room < n else n, both.dst.hi - room), [(src, data)])  # a length that is a lie
                elif name == "push_until":
                    room = next((i for i, b in enumerate(data) if b in special), n)
                    start = rng.randrange(20)
                    buf = (both.dst.hi - room - start).to_bytes(8, "little") + start.to_bytes(8, "little")
                    both.call(name, (src, n, at(box)), [(src, data), (at(box), buf)])
                elif name in ("dfa_copy", "dfa_skip"):
                    machine, state = dfa(rng, "csv" if k % 3 else "any"), bytes([rng.choice((0, 8, 16, 24))])
                    before = [(src, data), (at(box), machine), (at(word), state + bytes(7)), (at(more), bytes(8))]
                    if name == "dfa_copy":
                        m = rng.choice((n, n // 2, n + 5, 0, 7))
                        both.call(name, (src, n, both.dst.hi - min(m, both.dst.size), m, at(box), at(word), at(more)), before)
                    else:
                        both.call(name, (src, n, at(box), at(word), at(more)), before)
                else:
                    before = [(src, data), (at(word), bytes([rng.randrange(8 if name.startswith("strings") else 5)]) + bytes(7)), (at(more), bytes(8))]
                    both.call(name, (src, n, at(word)) + ((at(more),) if name in ("five_states", "strings", "strings_comments") else ()), before)
    return both.count


def exact_overlap(plain, other):
    """Input and output in one buffer at every distance up to 80 bytes, and over itself."""
    rng, both = random.Random(3), Pair(plain, other)
    for n in (20, 33, 40, 64, 100, 170):
        for apart in range(-80, 81):
            for special in (b"", b'"'):
                at = both.dst.lo + PAGE - n // 2
                data = bytes(rng.choice(PLAIN) for _ in range(n + 160))
                if special:
                    cut = 80 + rng.randrange(n)
                    data = data[:cut] + special + data[cut + 1:]
                both.call("copy_until", (at, n, at + apart), [(at - 80, data)])
    return both.count


class Exact(unittest.TestCase):
    def test_everything_is_lowered(self):
        b = built()
        self.assertEqual({e["function"] for e in b["bits"]}, set(BITS), b["refused"]["bits"])
        self.assertEqual({e["function"] for e in b["runs"]} - {*NO_BITS}, set(RUNS), b["refused"]["runs"])
        self.assertEqual({f: s for f, s in b["said"].items() if any(a != "lowered" for a, _ in s)}, {})
        self.assertEqual(set(b["said"]) - {*NO_BITS}, {*RUNS, *BITS})

    def test_results_next_to_pages_without_access(self):
        b, total = built(), 0
        for name in (*RUNS, *BITS, *NO_BITS):
            with self.subTest(name):
                n = in_process("exact", name, b["plain"], b["lowered"])
                self.assertGreater(n, 1000)
                total += n
        print(f"{total} calls", end=" ", flush=True)

    def test_input_and_output_that_overlap(self):
        b = built()
        self.assertGreater(in_process("exact_overlap", b["plain"], b["lowered"]), 1500)

    def test_the_fast_path_is_taken(self):
        """Counted by the processor: a long run must cost less than half of the instructions."""
        b = built()
        for name in (*RUNS, *BITS):
            with self.subTest(name):
                old, new = in_process("work_of", name, b["plain"], b["lowered"])
                self.assertLess(new, 0.5 * old)


def work_of(name, plain, other):
    """Instructions for 6000 usual bytes, by single steps of ptrace: exact, and possible inside a virtual machine."""
    return [steps(name, so) for so in (plain, other)]


def steps(name, so, data=b"abcdefgh" * 750):
    """Instructions of one call for these bytes. Only those inside the library: Python's own way to a call takes thousands,
    and not always the same number."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.ptrace.argtypes, libc.ptrace.restype = [ctypes.c_long, ctypes.c_long, PTR, PTR], ctypes.c_long
    lib, arena, out = ctypes.CDLL(str(so)), model_check.Arena(2), model_check.Arena(2)
    n = len(data)
    ctypes.memmove(arena.lo, data, n)
    cells = [ctypes.create_string_buffer(512) for _ in range(3)]
    a, s, m = (ctypes.addressof(c) for c in cells)
    if name.startswith("dfa"):
        ctypes.memmove(a, dfa(random.Random(1), "csv"), 512)
        cells[1][0] = 16
    if name == "push_until":
        ctypes.memmove(a, out.lo.to_bytes(8, "little") + bytes(8), 16)
    args = {"copy_until": (arena.lo, n, out.lo), "dfa_copy": (arena.lo, n, out.lo, n, a, s, m), "dfa_skip": (arena.lo, n, a, s, m), "push_until": (arena.lo, n, a)}.get(name) or \
        (arena.lo, n, s) + ((m,) if name in ("five_states", "strings", "strings_comments") else ())
    f = getattr(lib, name)
    f.restype, f.argtypes = U64, [PTR if x > 1 << 32 else U64 for x in args]
    ranges = [tuple(int(x, 16) for x in l.split()[0].split("-")) for l in Path("/proc/self/maps").read_text().splitlines() if l.endswith(str(so))]
    low, high, regs = min(r[0] for r in ranges), max(r[1] for r in ranges), (U64 * 27)()  # struct user_regs_struct
    pid = os.fork()
    if pid == 0:
        libc.ptrace(0, 0, None, None)  # PTRACE_TRACEME
        os.kill(os.getpid(), 19)  # SIGSTOP
        f(*args)
        os.kill(os.getpid(), 19)
        os._exit(0)
    os.waitpid(pid, 0)
    count = 0
    while True:
        libc.ptrace(9, pid, None, None)  # PTRACE_SINGLESTEP
        _, status = os.waitpid(pid, 0)
        if os.WIFEXITED(status) or os.WSTOPSIG(status) == 19:
            break
        libc.ptrace(12, pid, None, ctypes.addressof(regs))  # PTRACE_GETREGS
        count += low <= regs[16] < high  # rip
    libc.ptrace(8, pid, None, None)  # PTRACE_KILL
    os.waitpid(pid, 0)
    return count


def in_process(what, *args):
    """A call in a process of its own: an access to a page without access ends that process and not this one."""
    code = f"import sys, json; sys.path.insert(0, {str(TOOLS)!r}); import test_pare_opt_parsers as t; t.setUpModule(); print(json.dumps(t.{what}(*sys.argv[1:])))"
    r = subprocess.run([sys.executable, "-B", "-c", code, *map(str, args)], capture_output=True, text=True, timeout=600)
    if r.returncode:
        raise AssertionError(f"{what}{args[:1]} ended with {r.returncode}: {r.stderr[-1500:]}")
    return json.loads(r.stdout)


# -- what must not be lowered ----------------------------------------------------------------------------------------------

class Refusals(unittest.TestCase):
    def test_the_planners_refuse_loops_that_are_nearly_right(self):
        b = built()
        self.assertEqual({e["function"] for e in b["bits"] + b["runs"]} & set(BAD), set())
        self.assertEqual({e["function"] for e in b["bits"]} & set(NO_BITS), set())

    def test_the_plugin_refuses_them_too(self):
        """The plan of a good loop, put on a bad one: the plugin does not believe it."""
        b = built()
        prints = fingerprints(b["survey"][1])
        headers = {}
        for c in schema.load(b["survey"][0], check=False).contracts:
            if c["kind"] == "loop":
                load = next((s for i, s in state_skip.spots(c).items() if c["effects"][i]["kind"] == "load"), "")
                headers.setdefault(c["metadata"]["function"], (c["metadata"]["header_block"], load))
        run_ = next(e for e in b["runs"] if e["function"] == "copy_until")
        entries = []
        for name in BAD:
            if name in headers and name in prints:
                h, loads = headers[name]
                entries.append({**run_, "function": name, "ir": prints[name], "header": h, "region": f"L{h}", "loads": loads})
        self.assertEqual({e["function"] for e in entries}, set(BAD) - {"bad_wide"})  # which reads no bytes: the survey does not list it
        _, said = lowered("forged", entries)
        self.assertEqual({f: s for f, s in said.items() if any(a == "lowered" for a, _ in s)}, {})
        self.assertEqual(set(said), {e["function"] for e in entries})

    def test_a_law_that_does_not_fit_does_no_harm(self):
        """The two states of another loop, given to loops that have more. The plugin finds out what each state does by itself
        and leaves the turns that go anywhere else to the loop: the results stay the same, if it does anything at all."""
        b = built()
        prints = fingerprints(b["survey"][1])
        bits, mine = next(e for e in b["bits"] if e["function"] == "commas_outside"), {e["function"]: e for e in b["runs"]}
        entries = [{**bits, "function": n, "ir": prints[n], "header": mine[n]["header"], "region": mine[n]["region"], "loads": mine[n]["loads"], "phis": p} for n in NO_BITS for p in ("1", "2")]
        for i, e in enumerate(entries):
            with self.subTest(e["function"], phis=e["phis"]):
                so, said = lowered(f"misfit{i}", [e])
                self.assertEqual([len(s) for s in said.values()], [1])
                self.assertGreater(in_process("exact", e["function"], b["plain"], so), 1000)

    def test_changed_plans_are_refused(self):
        b = built()
        real = json.loads((WORK / "lowered/plan.json").read_text())

        def write(name, change, seal):
            d = json.loads(json.dumps(real))
            change(d)
            path = WORK / f"{name}.json"
            if seal:
                kernels.write_plan(path, [{k: v for k, v in e.items() if k != "digest"} for e in d["entries"]])
            else:
                path.write_text(json.dumps(d))
            return path
        first = lambda key, v: lambda d: d["entries"][0].update({key: v})  # noqa: E731
        whole = {"a byte of an entry": first("header", 77), "another proof": first("proof", "00" * 32), "one entry less": lambda d: d["entries"].pop(), "another version": lambda d: d.update(version=2),
                 "other kernels": lambda d: d.update(kernels="00" * 32)}
        for i, (name, change) in enumerate(whole.items()):
            with self.subTest(name):
                so, said = lowered(f"changed{i}", [], raw=write(f"changed{i}", change, False))
                self.assertFalse(any(a == "lowered" for s in said.values() for a, _ in s), said)
        # sealed again, so that only the plugin's own look at the loop is left
        i = next(i for i, e in enumerate(real["entries"]) if e["function"] == "copy_until")
        cells = {"one byte too many": lambda d: d["entries"][i].update(dict(zip(("class", "tables", "set"), wider(d["entries"][i])))), "another function's fingerprint": lambda d: d["entries"][i].update(ir="00" * 32),
                 "another load": lambda d: d["entries"][i].update(loads="0:0"), "states that are not": lambda d: next(e for e in d["entries"] if e["kind"] == "bits").update(states="0;300")}
        for n, (name, change) in enumerate(cells.items()):
            with self.subTest(name):
                so, said = lowered(f"cells{n}", [], raw=write(f"cells{n}", change, True))
                self.assertTrue(any(a != "lowered" for s in said.values() for a, _ in s), said)

    def test_an_old_processor_gets_no_kernel(self):
        found = survey("old", cpu="x86-64")
        prints = fingerprints(found[1])
        b = built()
        entries = [{**e, "ir": prints[e["function"]]} for e in b["bits"] + b["runs"] if e["function"] in prints]
        _, said = lowered("old-lowered", entries, cpu="x86-64")
        self.assertEqual([s for s in said.values() if any(a == "lowered" for a, _ in s)], [])

    def test_every_entry_says_who_answers_for_its_preconditions(self):
        for e in built()["evidence"].values():
            self.assertGreater(len(e["preconditions"]), 3)
            for p in e["preconditions"]:
                self.assertTrue(p["need"] and p["status"] and p["by"])

    def test_no_format_is_named_in_the_planners(self):
        for name in ("state_skip.py", "prefix_xor.py", "plan.py", "kernels.py"):
            text = re.sub(r"import json|json\.(dumps|loads)|\.jsonl?\b", "", (ROOT / "tools/pare_opt_parsers" / name).read_text())
            self.assertIsNone(re.search(r"csv|json|xml|toml|markdown", text, re.I), name)


def wider(e):
    """(class, tables, set) of an entry that calls a byte idle that is not"""
    idle = set(state_skip.members(e["set"]))
    more = min(set(range(256)) - idle)
    idle.add(more)
    if len(idle) == 256:  # all bytes are no set to look for
        idle.remove(126 if more != 126 else 125)
    name, rows = kernels.tables(idle)
    return name, ",".join(r.hex() for r in rows), sum(1 << x for x in idle).to_bytes(32, "little").hex()


# -- the bytes that run -------------------------------------------------------------------------------------------------------

class Binary(unittest.TestCase):
    def test_the_library_has_the_proved_bytes(self):
        """Each kernel ends up in the program as it was proved, but for the padding in front of its loop."""
        b = built()
        data = Path(b["lowered"]).read_bytes()
        used = {e["class"] for e in b["runs"] if e["class"] != "rows"} | {"full"}
        for name in used:
            self.assertGreater(found(proofs.P.scan_code(name)[0], data), 0, name)
        self.assertGreater(found(proofs.copy_code(), data), 0)
        self.assertEqual(found(proofs.copy_code(), Path(b["plain"]).read_bytes()), 0)
        broken = proofs.copy_code().replace(b"\x20", b"\x21", 1)  # another number in one instruction is another kernel
        self.assertEqual(found(broken, data), 0)

    def test_loops_are_aligned(self):
        """The loops of the scan and of the copy start at a multiple of 64."""
        b = built()
        code = Path(b["lowered"]).read_bytes()
        heads = 0
        for start in (split(proofs.copy_code())[1][:16], split(proofs.P.scan_code("nib")[0])[-1][:12]):
            for m in re.finditer(re.escape(start), code):
                self.assertEqual(m.start() % 64, 0)
                heads += 1
        self.assertGreater(heads, 1)

    def test_nothing_changes_without_a_plan(self):
        b = built()
        text = lambda so: run(["objdump", "-d", "--no-show-raw-insn", so]).stdout.split("Disassembly", 1)[1]  # noqa: E731
        self.assertEqual(text(b["plain"]), text(b["bare"]))


def shape(code, most=None):
    """The instructions without the padding. A jump is its condition and the number of the instruction that it goes to: how far
    that is depends on the padding in between."""
    import iced_x86 as iced
    real, number, padding = [], {}, []
    for i in iced.Decoder(64, code, ip=0):
        if i.is_invalid or len(real) == most:
            break
        if i.mnemonic == iced.Mnemonic.NOP or code[i.ip:i.ip + i.len] == b"\x66\x90":
            padding.append(i.ip)
            continue
        for at in (*padding, i.ip):
            number[at] = len(real)
        padding = []
        real.append((i.mnemonic, i.near_branch_target if i.is_jcc_short_or_near or i.is_jmp_short_or_near else None, code[i.ip:i.ip + i.len], i.ip + i.len))
    end = real[-1][3] if real else 0
    return [(m, number.get(to, "end" if to == end else "outside")) if to is not None else data for m, to, data, _ in real]


def found(proved, data):
    """How many times the proved kernel is in `data`, instruction by instruction."""
    want = shape(proved)
    first = b"".join(itertools.takewhile(lambda x: isinstance(x, bytes), want))
    return sum(shape(data[m.start():m.start() + 2 * len(proved) + 256], len(want)) == want for m in re.finditer(re.escape(first), data))


def split(code):
    """The code in front of its padding and behind it. The padding depends on where the code lies, and with it no jump."""
    import iced_x86 as iced
    parts, start, padding = [], 0, False
    for i in iced.Decoder(64, code, ip=0):
        if (i.mnemonic == iced.Mnemonic.NOP) != padding:
            if not padding:
                parts.append(code[start:i.ip])
            padding = not padding
            start = i.ip
    return parts + [code[start:]]


class Sanitized(unittest.TestCase):
    def test_the_plugin_is_clean(self):
        """`opt` with the instrumented plugin does the same as with the real one: survey, lowering, refusals."""
        built()
        d = WORK / "asan"
        for x in ("contracts", "survey", "asan_survey"):
            (d / x).mkdir(parents=True)
        so = kernels.plugin(ROOT / "target/pare-x86-parsers-asan", "-O1", "-g", "-fno-omit-frame-pointer", "-fsanitize=address,undefined", "-fno-sanitize=vptr", "-fno-sanitize-recover=undefined")
        runtime = run(["g++", "-print-file-name=libasan.so"]).stdout.strip()
        run(["rustc", "--edition=2021", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3", "-Ctarget-cpu=native", "-Cno-prepopulate-passes", "--emit=llvm-bc", "--crate-type=lib", "--crate-name=loops", WORK / "loops.rs", "-o", d / "in.bc"])
        clean = {**LIB, "LD_PRELOAD": runtime, "ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0:detect_container_overflow=0:halt_on_error=1", "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1"}
        opt, modes = [proofs.P.LLVM / "opt", "-passes=default<O3>", d / "in.bc"], {f"PARE_CONTRACT_{k}": v for k, v in bench.rb.MODES.items()}
        run([*opt, f"-load-pass-plugin={bench.rb.plugin()}", f"-load-pass-plugin={kernels.plugin()}", "-o", d / "s.bc"], {**LIB, "PARE_CONTRACT_OUT": d / "contracts", "PARE_PARSERS_SURVEY": d / "survey", **modes})
        run([*opt, f"-load-pass-plugin={so}", "-o", d / "s2.bc"], {**clean, "PARE_PARSERS_SURVEY": d / "asan_survey"})
        self.assertEqual(*[json.loads(next((d / x).glob("*.json")).read_text())["functions"] for x in ("survey", "asan_survey")])
        runs, _, _ = state_skip.make(d / "contracts", d / "survey")
        bits, _, _ = prefix_xor.make(d / "contracts", fingerprints(d / "survey"))
        good = bits + [e for e in runs if e["function"] not in {x["function"] for x in bits}]
        self.assertGreater(len(good), 6)
        wrong = [{**e, "states": e["states"].replace("0", "300", 1)} if e["kind"] == "bits" else {**e, **dict(zip(("class", "tables", "set"), wider(e)))} for e in good if e["kind"] == "bits" or e["class"] != "rows"]
        for name, entries, action in (("good", good, "lowered"), ("wrong", wrong, "skipped")):
            kernels.write_plan(d / f"{name}.json", entries)
            for arm, plugin, env in (("real", kernels.plugin(), LIB), ("asan", so, clean)):
                r = run([*opt, f"-load-pass-plugin={plugin}", "-o", d / f"{name}_{arm}.bc"], {**env, "PARE_PARSERS_PLAN": d / f"{name}.json", "PARE_PARSERS_LOG": d / f"{name}_{arm}.log"})
                self.assertNotRegex(r.stderr, "Sanitizer|runtime error")
            self.assertEqual((d / f"{name}_real.bc").read_bytes(), (d / f"{name}_asan.bc").read_bytes())
            self.assertEqual({json.loads(x)["action"] for x in (d / f"{name}_asan.log").read_text().splitlines()}, {action})


if __name__ == "__main__":
    unittest.main(verbosity=2)
