#!/usr/bin/env python3
"""Tests of layer 2B: `llvm-plugin/evis/evis_seq_lower.cpp` and `tools/pare_opt_x86`.

    python3 -B tools/test_pare_opt_x86.py [--fast | --full] [Class ...]

    Kernels    the proofs of all kernels, x86-model, and kernels broken on purpose, which must fail
    Exact      a small Rust library, lowered: the same results as rustc's own code, next to pages without access
    Refusals   what must not be lowered: loops that are nearly right, plans that were changed, other functions, old processors
    FatLto     loops of the last crate and of a crate below it, in programs that are optimized when they are linked
    Binary     the proved bytes are in the library and in the benchmark programs; without a plan nothing changes at all
    Sanitized  the plugin built with ASan and UBSan over the same library

--full is what runs if nothing is said, and what a merge needs. --fast, or EVIS_TEST_TIER=fast, is for the time between two edits: loops for the
four polynomials that everybody uses in place of all 21, and without the tests marked `full_only`. The proofs of the kernels are looked up in both
(`proofs.ensure`): one that is not there, because a byte of its kernel, the prover or a solver is new, is done. EVIS_FRESH_PROOFS=1 or
EVIS_NO_PROOF_CACHE=1: all of them are done again.

At most two processes at a time, or as many as pare_slot.py says. Classes may run side by side when each has a folder of its own:
PARE_X86_TEST_WORK=<name of a folder in target>.
"""
import collections
import concurrent.futures
import ctypes
import functools
import json
import mmap
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import iced_x86 as iced  # noqa: E402
from pare_contract import schema  # noqa: E402
from pare_opt_x86 import bench_x86, kernels, planner, proofs  # noqa: E402
from pare_x86_core import model_check, solver  # noqa: E402

WORK = ROOT / "target" / os.environ.get("PARE_X86_TEST_WORK", "pare-opt-x86-test")
JOBS = solver.workers(int(os.environ.get("PARE_BUILD_JOBS", 2)))
if __name__ == "__main__":
    for tier in ("fast", "full"):
        if f"--{tier}" in sys.argv:
            sys.argv.remove(f"--{tier}")
            os.environ["EVIS_TEST_TIER"] = tier
TIER = os.environ.get("EVIS_TEST_TIER") or "full"
if TIER not in ("fast", "full"):  # a typing error must not decide how much is tested
    raise SystemExit(f"EVIS_TEST_TIER is fast or full, not {TIER!r}")
FAST = TIER == "fast"
full_only = unittest.skipIf(FAST, "only with --full")
PAGE = 4096
LIB = {"LD_LIBRARY_PATH": str(proofs.LLVM.parent / "lib")}


def quiet():
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0


def pool():
    return concurrent.futures.ProcessPoolExecutor(JOBS, initializer=quiet)


# -- the library --------------------------------------------------------------------------------------------------------

TABLES_RS = """#![crate_type = "rlib"]
const fn esc() -> [u8; 256] { let mut t = [0u8; 256]; let mut i = 0; while i < 32 { t[i] = b'u'; i += 1; } t[b'"' as usize] = b'"'; t[b'\\\\' as usize] = b'\\\\'; t }
const fn dec() -> [u8; 256] { let mut t = [255u8; 256]; let mut i = 0; while i < 10 { t[48 + i] = i as u8; i += 1; }
    i = 0; while i < 6 { t[65 + i] = 10 + i as u8; t[97 + i] = 10 + i as u8; i += 1; } t }
pub static ESCAPE: [u8; 256] = esc();
pub static DECODE: [u8; 256] = dec();
"""
LIB_RS = """
use tables::{DECODE, ESCAPE};
type P = *const u8; type M = *mut u8;
macro_rules! find { ($($name:ident $b:ident $stop:expr;)*) => { $(#[no_mangle] pub unsafe extern "C" fn $name(p: P, n: usize) -> usize {
    let mut i = 0; while i < n { let $b = *p.add(i); if $stop { break } i += 1; } i })* } }
find! {
    find_eq1 b b == b'"';
    find_eq2 b b == b'"' || b == b'\\\\';
    find_eq3 b b == b'&' || b == b'<' || b == b'>';
    find_range b !(0x20..=0x7e).contains(&b);
    find_sign b b >= 0x80;
    find_low b matches!(b, 0..=0x1f | b'"' | b'\\\\' | 0x7f);
    find_high b !(b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    find_full b !(b.is_ascii_alphanumeric() || matches!(b, 0xc0..=0xd6 | 0xd8..=0xf6 | 0xf8..=0xff));
}
#[no_mangle] pub unsafe extern "C" fn find_newline(p: P) -> usize { let mut i = 0; while *p.add(i) != b'\\n' { i += 1; } i }
#[no_mangle] pub unsafe extern "C" fn escape(p: P, n: usize, out: M) -> usize {
    let mut o = 0; for i in 0..n { let b = *p.add(i); if b == b'"' || b == b'\\\\' || b < 32 { *out.add(o) = b; *out.add(o + 1) = i as u8; o += 2; } } o }
#[no_mangle] pub unsafe extern "C" fn escape_foreign(p: P, n: usize, out: M) -> usize {
    let mut o = 0; for i in 0..n { let e = ESCAPE[*p.add(i) as usize]; if e == 0 { continue } *out.add(o) = e; *out.add(o + 1) = i as u8; o += 2; } o }
// These read everything and only fold it into a value. LLVM has vectors for them. In the last one nearly every byte matters.
macro_rules! folds { ($($name:ident $a:ident $b:ident $e:expr;)*) => { $(#[no_mangle] pub unsafe extern "C" fn $name(p: P, n: usize) -> usize { let mut $a = 0usize; for i in 0..n { let $b = *p.add(i); $a = $e; } $a })* } }
folds! { flag_bad a b a | ((b < 32 && b != 9) || b == 127) as usize; count_lines a b a + (b == b'\\n') as usize; or_all a b a | b as usize; }
#[no_mangle] pub extern "C" fn escape_table() -> P { ESCAPE.as_ptr() }
#[no_mangle] pub extern "C" fn decode_table() -> P { DECODE.as_ptr() }
macro_rules! decode { ($($name:ident $t:ident $h:ident $l:ident $v:expr;)*) => { $(#[no_mangle] pub unsafe extern "C" fn $name(p: P, n: usize, out: M) -> usize {
    let mut i = 0; while i < n { let $h = $t[*p.add(2 * i) as usize]; if $h == 255 { break } let $l = $t[*p.add(2 * i + 1) as usize]; if $l == 255 { break }
        *out.add(i) = $v; i += 1; } i })* } }
const LOCAL: [u8; 256] = { let mut t = [255u8; 256]; let mut i = 0; while i < 10 { t[48 + i] = i as u8; i += 1; }
    i = 0; while i < 6 { t[65 + i] = 10 + i as u8; t[97 + i] = 10 + i as u8; i += 1; } t };
decode! { hex_decode LOCAL h l h << 4 | l; hex_decode_foreign DECODE h l h << 4 | l; bad_hex_decode LOCAL h l l << 4 | h; }
#[no_mangle] pub static DIGITS: [u8; 16] = *b"0123456789abcdef";
#[no_mangle] pub unsafe extern "C" fn hex_encode(p: P, n: usize, out: M, t: &[u8; 16]) { for i in 0..n { let b = *p.add(i); *out.add(2 * i) = t[(b >> 4) as usize]; *out.add(2 * i + 1) = t[(b & 15) as usize]; } }
#[no_mangle] pub unsafe extern "C" fn bad_hex_encode(p: P, n: usize, out: M, t: &[u8; 16]) { for i in 0..n { let b = *p.add(i); *out.add(2 * i) = t[(b & 15) as usize]; *out.add(2 * i + 1) = t[(b >> 4) as usize]; } }
macro_rules! limbs { ($($name:ident $t:ident $carry:expr;)*) => { $(#[no_mangle] pub unsafe extern "C" fn $name(y: *mut u64, x: *const u64, n: usize, m: u64) -> u64 {
    let mut c = 0u64; for i in 0..n { let $t = *y.add(i) as u128 + *x.add(i) as u128 * m as u128 + c as u128; *y.add(i) = $t as u64; c = $carry; } c })* } }
limbs! { mul_acc t (t >> 64) as u64; bad_mul_acc t (t >> 64) as u64 & !1; }
macro_rules! sums { ($($name:ident $s:ident $first:stmt; $second:stmt;)*) => { $(#[no_mangle] pub unsafe extern "C" fn $name(p: P, n: usize, out: *mut u32) {
    let (mut a, mut b) = ([1u32, 0, 0, 0], [0u32; 4]); let mut i = 0;
    while i < n { let $s = [*p.add(4 * i) as u32, *p.add(4 * i + 1) as u32, *p.add(4 * i + 2) as u32, *p.add(4 * i + 3) as u32]; let mut j = 0;
        while j < 4 { SUMS!($name, a, b, $s, j); j += 1; } i += 1; }
    for j in 0..4 { *out.add(j) = a[j]; *out.add(4 + j) = b[j]; } })* } }
macro_rules! SUMS { (adler4, $a:ident, $b:ident, $x:ident, $j:ident) => { $a[$j] = $a[$j].wrapping_add($x[$j]); $b[$j] = $b[$j].wrapping_add($a[$j]); };
    (bad_adler4, $a:ident, $b:ident, $x:ident, $j:ident) => { $b[$j] = $b[$j].wrapping_add($a[$j]); $a[$j] = $a[$j].wrapping_add($x[$j]); } }
sums! { adler4 s (); (); bad_adler4 s (); (); }
macro_rules! crc { ($($name:ident $poly:expr;)*) => { $(#[no_mangle] pub unsafe extern "C" fn $name(p: P, n: usize, mut c: u32) -> u32 {
    for i in 0..n { c ^= *p.add(i) as u32; let mut k = 0; while k < 8 { c = if c & 1 != 0 { (c >> 1) ^ $poly } else { c >> 1 }; k += 1; } } c })* } }
crc! { crc32c 0x82f63b78; crc32_bits 0xedb88320; }
// Loops that look for a byte and do more than that.
#[no_mangle] pub unsafe extern "C" fn bad_find_sum(p: P, n: usize, out: *mut u64) -> usize { let (mut i, mut s) = (0, 0u64); while i < n { let b = *p.add(i); if b == b'"' { break } s = s.rotate_left(5) ^ b as u64; i += 1; } *out = s; i }
#[no_mangle] pub unsafe extern "C" fn bad_find_copy(p: P, n: usize, out: M) -> usize { let mut i = 0; while i < n { let b = *p.add(i); if b == b'"' { break } *out.add(i) = b ^ 1; i += 1; } i }
#[no_mangle] pub unsafe extern "C" fn bad_find_back(p: P, n: usize) -> usize { let mut i = n; while i > 0 { if *p.add(i - 1) == b'"' { break } i -= 1; } i }
#[no_mangle] pub unsafe extern "C" fn bad_find_two(p: P, n: usize) -> usize { let mut i = 0; while i < n { if *p.add(2 * i) == b'"' { break } i += 1; } i }
"""
# CRCs of every width, both bit orders and polynomials that nobody uses: by a table, by four or eight tables, bit by bit.
CRC_RS = """
macro_rules! by_table { ($($name:ident $tab:ident $t:ident $lsb:literal $poly:literal;)*) => { $(
    static $tab: [$t; 256] = { let mut t = [0 as $t; 256]; let mut i = 0; while i < 256 { let mut c = if $lsb { i as $t } else { (i as $t) << (<$t>::BITS - 8) }; let mut k = 0;
        while k < 8 { c = if $lsb { if c & 1 != 0 { (c >> 1) ^ $poly } else { c >> 1 } } else if c >> (<$t>::BITS - 1) != 0 { (c << 1) ^ $poly } else { c << 1 }; k += 1; } t[i] = c; i += 1; } t };
    #[no_mangle] pub unsafe extern "C" fn $name(p: P, n: usize, c: u64) -> u64 { let mut c = c as $t;
        for i in 0..n { let b = *p.add(i); c = if $lsb { (c >> 8) ^ $tab[(c as u8 ^ b) as usize] } else { (c << 8) ^ $tab[((c >> (<$t>::BITS - 8)) as u8 ^ b) as usize] }; } c as u64 })* } }
macro_rules! by_bits { ($($name:ident $t:ident $lsb:literal $poly:literal;)*) => { $(#[no_mangle] pub unsafe extern "C" fn $name(p: P, n: usize, c: u64) -> u64 { let mut c = c as $t;
    for i in 0..n { let b = *p.add(i) as $t; c ^= if $lsb { b } else { b << (<$t>::BITS - 8) }; let mut k = 0;
        while k < 8 { c = if $lsb { if c & 1 != 0 { (c >> 1) ^ $poly } else { c >> 1 } } else if c >> (<$t>::BITS - 1) != 0 { (c << 1) ^ $poly } else { c << 1 }; k += 1; } } c as u64 })* } }
macro_rules! by_slices { ($($name:ident $tab:ident $n:literal $poly:literal;)*) => { $(
    static $tab: [[u32; 256]; $n] = { let mut t = [[0u32; 256]; $n]; let mut i = 0; while i < 256 { let mut c = i as u32; let mut k = 0; while k < 8 { c = if c & 1 != 0 { (c >> 1) ^ $poly } else { c >> 1 }; k += 1; } t[0][i] = c; i += 1; }
        i = 0; while i < 256 { let mut j = 1; while j < $n { t[j][i] = (t[j - 1][i] >> 8) ^ t[0][(t[j - 1][i] & 255) as usize]; j += 1; } i += 1; } t };
    #[no_mangle] pub unsafe extern "C" fn $name(p: P, n: usize, c: u64) -> u64 { let mut c = c as u32; let mut i = 0;
        while i < n { let q = p.add(i * $n); let x = c ^ (q as *const u32).read_unaligned(); let mut r = 0; let mut j = 0; while j < 4 { r ^= $tab[$n - 1 - j][(x >> (8 * j)) as u8 as usize]; j += 1; }
            while j < $n { r ^= $tab[$n - 1 - j][*q.add(j) as usize]; j += 1; } c = r; i += 1; } c as u64 })* } }
// Nearly a CRC: one more than the table says for one kind of byte, and a register that also counts.
#[no_mangle] pub unsafe extern "C" fn bad_crc_add(p: P, n: usize, c: u64) -> u64 { let mut c = c as u32; for i in 0..n { c = (c >> 8).wrapping_add(TAB_LSB32[(c as u8 ^ *p.add(i)) as usize]); } c as u64 }
#[no_mangle] pub unsafe extern "C" fn bad_crc_stop(p: P, n: usize, c: u64) -> u64 { let mut c = c as u32; for i in 0..n { c = (c >> 8) ^ TAB_LSB32[(c as u8 ^ *p.add(i)) as usize]; if c == 0 { break } } c as u64 }
"""


def odd_polynomials():
    """(name, width, lsb first?, polynomial): numbers nobody chose, always the same ones"""
    rng = random.Random(20261223)
    for width in (16, 32, 64):
        for lsb in (True, False):
            for i in range(2):
                yield f"random{i}_{'lsb' if lsb else 'msb'}{width}", width, lsb, rng.getrandbits(width) | (1 << width - 1 if lsb else 1)


def crc_source(fast=FAST):
    """(Rust, what a plan says about each function). `fast`: one polynomial for each width of 32 and 64 bits and each order of bits."""
    known = [("lsb32", 32, True, 0xEDB88320), ("msb32", 32, False, 0x04C11DB7), ("lsb64", 64, True, 0xC96C5795D7870F42), ("msb64", 64, False, 0x42F0E1EBA9EA3693), ("lsb16", 16, True, 0xA001), ("msb16", 16, False, 0x1021)]
    some = known[:4] if fast else [*known, *odd_polynomials()]
    row = lambda n, w, l, p: f"u{w} {str(l).lower()} {p:#x};"  # noqa: E731,E741
    tables = "".join(f"table_{n} TAB_{n.upper()} {row(n, w, l, p)} " for n, w, l, p in some)
    bits = "".join(f"bits_{n} {row(n, w, l, p)} " for n, w, l, p in some[:6]) + ("" if fast else "bits_msb8 u8 false 0x07; bits_lsb8 u8 true 0x8c; ")
    slices = "slices4 TAB_4 4 0xedb88320; slices8 TAB_8 8 0xedb88320; " + ("" if fast else "slices8_random TAB_8R 8 0x9b1ab5c7; ")
    spec = lambda w, l, p, unit=1: {"width": w, "order": "lsb" if l else "msb", "poly": f"{p:x}", "min": 64 // unit}  # noqa: E731,E741
    names = {**{f"table_{n}": spec(w, l, p) for n, w, l, p in some}, **{f"bits_{n}": spec(w, l, p) for n, w, l, p in some[:6]},
             "slices4": spec(32, True, 0xEDB88320, 4), "slices8": spec(32, True, 0xEDB88320, 8)}
    if not fast:
        names |= {"bits_msb8": spec(8, False, 0x07), "bits_lsb8": spec(8, True, 0x8C), "slices8_random": spec(32, True, 0x9B1AB5C7, 8)}
    return CRC_RS + f"by_table! {{ {tables}}}\nby_bits! {{ {bits}}}\nby_slices! {{ {slices}}}\n", names


CRC_TEXT, CRCS = crc_source()  # name -> what a plan says about it
LIB_RS += CRC_TEXT
UNDECIDED = []  # WD-06 solved MSB-first CRC-64: every CRC in CRCS is now proved and lowered
FINDS = {"find_eq1": "eq1", "find_eq2": "eq2", "find_eq3": "eq3", "find_range": "range", "find_sign": "sign", "find_low": "low", "find_high": "high", "find_full": "full"}
FOLDS = {"flag_bad", "count_lines"}
GOOD = {**{f: "scan" for f in (*FINDS, *FOLDS, "find_newline", "escape", "escape_foreign")}, "hex_decode": "hex_decode", "hex_decode_foreign": "hex_decode", "hex_encode": "hex_encode",
        "mul_acc": "limbs", "adler4": "adler4", "crc32c": "crc32c", "crc32_bits": "crc_fold", **{n: "crc_fold" for n in CRCS if n not in UNDECIDED}}
BAD = {"bad_hex_decode": "hex_decode", "bad_hex_encode": "hex_encode", "bad_mul_acc": "limbs", "bad_adler4": "adler4", "bad_crc_add": "crc_fold", "bad_crc_stop": "crc_fold",
       "bad_find_sum": "scan", "bad_find_copy": "scan", "bad_find_back": "scan", "bad_find_two": "scan"}


def run(cmd, env=None, ok=True, timeout=300):
    clear = {k: v for k, v in os.environ.items() if not k.startswith("PARE_")}
    r = subprocess.run([str(x) for x in cmd], env={**clear, **{k: str(v) for k, v in (env or {}).items()}}, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=timeout)
    if ok and r.returncode:
        raise RuntimeError(f"{cmd[0]} exited with {r.returncode}\n{r.stderr[-3000:]}")
    return r


def flags_of(cpu, plugins):
    return ["rustc", "--edition=2021", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3", f"-Ctarget-cpu={cpu}", "--cap-lints=allow", *(bench_x86.plugins().split() if plugins else [])]


@functools.cache
def built_tables(cpu, plugins):
    out = WORK / "tables" / f"{cpu}-{'with' if plugins else 'without'}-plugins"
    out.mkdir(parents=True)
    run([*flags_of(cpu, plugins), WORK / "tables.rs", "-o", out / "libtables.rlib"])
    return out / "libtables.rlib"


ONE_AT_A_TIME = threading.Lock()


def tables(cpu="native", plugins=True):
    """The crate of tables, compiled once for each processor. There is no loop in it, so no plan has a say in it."""
    with ONE_AT_A_TIME:
        return built_tables(cpu, plugins)


def rustc(out, *flags, env=None, cpu="native", plugins=True):
    """The library. A survey has to see the crate of tables as well, and compiles it for itself."""
    out.mkdir(parents=True, exist_ok=True)
    base = flags_of(cpu, plugins)
    if "PARE_X86_SURVEY" in (env or {}):
        below = out / "libtables.rlib"
        run([*base, WORK / "tables.rs", "-o", below], env)
    else:
        below = tables(cpu, plugins)
    run([*base, "--extern", f"tables={below}", "--crate-type=cdylib", "--crate-name=loops", WORK / "loops.rs", "-o", out / "libloops.so", *flags], env)
    return out / "libloops.so"


def survey(name, *flags, cpu="native"):
    """(contracts, fingerprints) of a build"""
    d = WORK / name
    for x in ("contracts", "survey"):
        (d / x).mkdir(parents=True)
    rustc(d, *flags, cpu=cpu, env={"PARE_CONTRACT_OUT": d / "contracts", "PARE_X86_SURVEY": d / "survey", **{f"PARE_CONTRACT_{k}": v for k, v in bench_x86.rb.MODES.items()}})
    return d / "contracts", d / "survey"


def lowered(name, entries, *flags, cpu="native", raw=None):
    """(library, function -> [(action, why)]) with these entries, or with the plan file `raw`"""
    d = WORK / name
    d.mkdir(parents=True)
    plan = raw or d / "plan.json"
    if raw is None:
        kernels.write_plan(plan, entries)
    so = rustc(d, *flags, cpu=cpu, env={"PARE_X86_PLAN": plan, "PARE_X86_LOG": d / "log"})
    said = {}
    for x in (d / "log").read_text().splitlines() if (d / "log").exists() else []:
        x = json.loads(x)
        said.setdefault(x["function"], []).append((x["action"], x["why"]))
    return so, said


FIX = {}


def setUpModule():
    quiet()
    proofs.ensure()
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    (WORK / "tables.rs").write_text(TABLES_RS)
    (WORK / "loops.rs").write_text(LIB_RS)
    bench_x86.plugins()
    with concurrent.futures.ThreadPoolExecutor(JOBS) as threads:
        plain, bare, s = threads.submit(rustc, WORK / "plain"), threads.submit(rustc, WORK / "bare", plugins=False), threads.submit(survey, "survey")
        FIX.update(plain=plain.result(), bare=bare.result(), survey=s.result())
    FIX["entries"], FIX["evidence"], FIX["refused"] = planner.make(*FIX["survey"], JOBS)
    FIX["lowered"], FIX["said"] = lowered("lowered", FIX["entries"])


# -- kernels ------------------------------------------------------------------------------------------------------------

BREAKS = [  # (kernel text, what, instead, class or kernel whose proof must fail)
    ("kScan", "cmp ecx, 4064", "cmp ecx, 4065", "eq1"),  # one byte of the next page
    ("kScan", "cmova rax, rsi", "cmovae rax, rsi", None),  # the same thing: the proof must still go through
    ("kScan", "cmova rax, rsi", "cmovb rax, rsi", "eq2"),  # passes n
    ("kScan", "jae 6f", "ja 6f", "eq3"),  # reads a block that starts where the loop has ended
    ("kScan", "    shrx eax, eax, edi\n", "", "sign"),  # bytes in front of the first one count
    ("kScan", "lea rcx, [rdi + 32]\n    and rcx, -32", "lea rcx, [rdi + 63]\n    and rcx, -32", "range"),  # leaves a gap
    ("kClass_low", "vpand ymm1, ymm1, ymm2", "vpor ymm1, ymm1, ymm2", "low"),
    ("kClass_range", "vpminub ymm2, ymm1, ymm4", "vpminub ymm2, ymm0, ymm4", "range"),
    ("kClass_sign", "test eax, eax", "test eax, 1", "sign"),
    ("kClass_eq2", "vpcmpeqb ymm2, ymm0, ymm4", "vpcmpeqb ymm3, ymm0, ymm4", "eq2"),  # changes a register that LLVM still needs
    ("kMulAcc", "adox r12, [rdi + 8]", "adcx r12, [rdi + 8]", "mul_acc"),
    ("kMulAcc", "mov [rdi + 56], r10", "mov [rdi + 48], r10", "mul_acc"),
]


def broken(k):
    """Is the kernel still proved after this change?"""
    text, what, instead, target = BREAKS[k]
    real = kernels.texts()
    if real[text].count(what) != 1:
        return f"{what!r} is not in {text} once"
    proofs.scan_code.cache_clear()
    before = None if target == "mul_acc" else proofs.scan_code(target or "eq1")[0]
    kernels.texts = lambda: {**real, text: real[text].replace(what, instead)}
    proofs.scan_code.cache_clear()  # else the proof would be about the kernel as it was
    try:
        if target == "mul_acc":  # not the bytes that were proved
            return proofs.mul_acc("disjoint").verified
        if proofs.scan_code(target or "eq1")[0] == before:
            return "the change did not reach the code"
        return proofs.scan(target or "eq1").verified
    except solver.Reject:
        return False
    finally:
        kernels.texts = lambda: real
        proofs.scan_code.cache_clear()


def constants(part, bits, fold):
    """Where the constants of this part lie in its code."""
    code = proofs.compiled(fold)[f"pare_crc_{part}_{bits}_{proofs.spelled(fold, '_')}"]
    return [i.ip_rel_memory_address for i in iced.Decoder(64, code, ip=0) if i.is_ip_rel_memory_operand and i.mnemonic != iced.Mnemonic.INVALID]


def spoiled(job):
    """Is a part of a fold still proved when one of its constants is another?

    One bit in each half, because some multiplications read only one half. The lowest bit, because `pshufb` ignores bits 4 to 6."""
    part, bits, fold, where = job
    name, real = f"pare_crc_{part}_{bits}_{proofs.spelled(fold, '_')}", proofs.compiled(fold)
    code = bytearray(real[name])
    code[where + 2] ^= 1
    code[where + 10] ^= 1
    keep = proofs.compiled
    proofs.compiled = lambda f=None: {**real, name: bytes(code)}
    try:
        return solver.conclude(name, lambda: proofs.fold_part(fold, bits, part), {}).verified
    except solver.Reject:
        return False
    finally:
        proofs.compiled = keep


class Kernels(unittest.TestCase):
    def test_every_kernel_is_proved(self):
        """Now, or by an earlier run about the same machine code with the same programs."""
        rows = proofs.ensure()["proofs"]
        self.assertEqual(len(rows), 17 + 2 * len(proofs.FOLDS))
        self.assertEqual([r for r in rows if not r["proved"]], [])

    @full_only
    def test_a_fold_with_a_wrong_constant_is_not_proved(self):
        jobs = [(part, bits, fold, where) for fold in (proofs.FOLDS[0], proofs.FOLDS[3]) for part in ("block", "end") for bits in (128, 256)
                for where in constants(part, bits, fold)]
        self.assertGreater(len(jobs), 16)
        with pool() as p:
            self.assertEqual(dict(zip(jobs, p.map(spoiled, jobs))), dict.fromkeys(jobs, False))

    def test_every_polynomial_of_the_library_has_its_own_proof(self):
        """The planner had these proved on the way: numbers nobody chose among them. Both register widths, both solvers."""
        seen = set()
        for e in FIX["entries"]:
            if e["kind"] == "crc_fold":
                kernel = FIX["evidence"][e["proof"]]["kernel"]
                self.assertEqual(kernel["fold"], f"{e['width']}:{e['order']}:{e['poly']}")
                self.assertGreaterEqual(kernel["queries"], 30)
                seen.add(kernel["fold"])
        self.assertEqual(seen, {f"{x['width']}:{x['order']}:{x['poly']}" for x in CRCS.values()})
        self.assertEqual(len(seen), 4 if FAST else 21)

    @full_only
    def test_every_instruction_agrees_with_x86_model(self):
        agreed, refused = proofs.model()
        self.assertGreater(len(agreed), 40)
        self.assertEqual({k: v for k, v in agreed.items() if v is not None}, {})
        self.assertEqual([k for k, v in refused.items() if not v], [], "a wrong claim was accepted")

    def test_broken_kernels_are_not_proved(self):
        with pool() as p:
            for (text, what, instead, target), still in zip(BREAKS, p.map(broken, range(len(BREAKS)))):
                self.assertIs(still, target is None, f"{text}: {what} -> {instead}")

    def test_tables_describe_their_set(self):
        rng = random.Random(1)
        sets = [frozenset(x for x in range(256) if rng.random() < q) for q in (0.02, 0.3, 0.5, 0.9, 0.99) for _ in range(60)]
        sets += [frozenset(range(a, b)) for a, b in ((0, 1), (0, 128), (128, 256), (1, 256), (32, 127), (0, 255))] + [frozenset({*range(250, 256), *range(3)})]
        sets += [f(s) for s in sets[:120] for f in (frozenset(range(128, 256)).union, frozenset(range(128)).intersection)]  # `low` and `high`
        seen = set()
        for s in sets:
            if 0 < len(s) < 256:
                name, rows = kernels.tables(s)
                seen.add(name)
                self.assertEqual(kernels.skipped(name, rows), s)
        self.assertEqual(seen, set(kernels.CLASSES))


# -- the same results ------------------------------------------------------------------------------------------------------

U64, PTR = ctypes.c_uint64, ctypes.c_void_p


class Pair:
    """Both libraries, called with the same memory between two pages without access."""

    def __init__(self, plain, other, pages=3):
        self.libs = ctypes.CDLL(str(plain)), ctypes.CDLL(str(other))
        self.src, self.dst = model_check.Arena(pages), model_check.Arena(pages)
        self.count, self.moved = 0, 0

    def call(self, name, args, result=U64, out=(0, 0), src=None):
        """Calls both. `out` = (address, size) that they write, `src` = (address, bytes) put there before each call."""
        got = []
        for lib in self.libs:
            if src:
                ctypes.memmove(src[0], src[1], len(src[1]))
            if out[1] and not (src and src[0] <= out[0] < src[0] + len(src[1])):
                ctypes.memset(out[0], 0xA5, out[1])
            f = getattr(lib, name)
            f.restype, f.argtypes = result, [PTR if i in (0, 1) and a > 1 << 32 else U64 for i, a in enumerate(args)]
            r = f(*args)
            got.append((r, ctypes.string_at(out[0], out[1]) if out[1] else b"", ctypes.string_at(src[0], len(src[1])) if src else b""))
        self.count += 1
        if got[0] != got[1]:
            raise AssertionError(f"{name}{args}: rustc {got[0]}, lowered {got[1]}, input {src and src[1].hex()}")
        return got[0][0]


def places(arena, size, step=1):
    """Addresses for `size` bytes: 0 to 31 bytes in front of the page without access behind, 0 to 31 bytes after the one in
    front, and across the border between two pages."""
    for gap in range(0, 32, step):
        yield arena.hi - gap - size
        yield arena.lo + gap
        if size <= PAGE:
            yield arena.lo + PAGE - gap - size // 2


def fillings(rng, stops, idle, n):
    """Contents: nothing to find, one byte to find anywhere, all kinds of bytes."""
    quiet_ = bytes(rng.choice(idle) for _ in range(n))
    yield quiet_
    if n:
        at = rng.randrange(n)
        yield quiet_[:at] + bytes([rng.choice(stops)]) + quiet_[at + 1:]
        yield rng.randbytes(n)


def surround(rng, arena):
    ctypes.memmove(arena.lo, rng.randbytes(arena.size), arena.size)


def exact_find(job):
    """Every alignment, every length from 0 to 128, for one function."""
    plain, other, name, stops = job
    rng, both, idle = random.Random(name), Pair(plain, other), [x for x in range(256) if x not in stops]
    short = name.startswith("find") or name in FOLDS  # no output
    for n in range(129):
        surround(rng, both.src)
        pool_ = list(fillings(rng, stops, idle, n))
        for k, at in enumerate(places(both.src, n)):
            data = pool_[k % len(pool_)]
            if short:
                both.call(name, (at, n), src=(at, data))
            else:
                out = both.dst.hi - 2 * n
                both.call(name, (at, n, out), src=(at, data), out=(out, 2 * n))
    for n in (129, 1000, 4096, 5000, 12288):  # and long ones
        for data in fillings(rng, stops, idle, n):
            at = both.src.hi - n
            both.call(name, (at, n) if short else (at, n, both.dst.lo), src=(at, data), out=(0, 0) if short else (both.dst.lo, both.dst.size))
    if name.startswith("find"):  # a length that is a lie: the byte is found before the memory ends
        for size in range(1, 130):
            at = both.src.hi - size
            data = bytes(rng.choice(idle) for _ in range(size - 1)) + bytes([rng.choice(stops)])
            for n in (size, size + 1, 1 << 20, 1 << 40, (1 << 63) - 1, (1 << 64) - 1):
                assert both.call(name, (at, n), src=(at, data)) == size - 1
    return both.count


def exact_newline(job):
    plain, other = job
    rng, both = random.Random(5), Pair(plain, other)
    for size in [*range(1, 200), 4096, 4097, 9000]:
        for at in (both.src.hi - size, both.src.lo + size % 32):
            data = bytes(rng.randrange(11, 256) for _ in range(size - 1)) + b"\n"
            surround(rng, both.src)
            assert both.call("find_newline", (at,), src=(at, data)) == size - 1
    return both.count


def exact_hex(job):
    plain, other, name = job
    rng, both, digits = random.Random(name), Pair(plain, other), b"0123456789abcdefABCDEF"
    encode = name == "hex_encode"
    row = ctypes.create_string_buffer(bytes(range(65, 81)), 16)
    table = [ctypes.addressof(row)] if encode else []
    for n in [*range(129), 1000, 4000]:
        surround(rng, both.src)
        size, room = (n, 2 * n) if encode else (2 * n, n)
        good = rng.randbytes(n) if encode else bytes(rng.choice(digits) for _ in range(size))
        for k, at in enumerate(places(both.src, size)):
            data = good
            if not encode and n and k % 3:
                spot = rng.randrange(size)
                data = good[:spot] + bytes([rng.choice([0, 47, 58, 64, 71, 96, 103, 128 + 48, 255, rng.randrange(256)])]) + good[spot + 1:]
            out = both.dst.hi - room if k % 2 else both.dst.lo + k % 32
            both.call(name, (at, n, out, *table), src=(at, data), out=(out, room), result=None if encode else U64)
    # Input and output in one buffer, at every distance: over itself, in front, behind.
    for n in (16, 17, 31, 32, 64, 100):
        for apart in [*range(-2 * n - 3, 2 * n + 4), -200, 300]:
            at = both.src.lo + PAGE - 40
            size = 2 * n
            lo, hi = min(at, at + apart), max(at + size, at + apart + size)
            whole = bytes(rng.choice(digits) for _ in range(hi - lo))
            both.call(name, (at, n, at + apart, *table), src=(lo, whole), result=None if encode else U64)
    return both.count


def exact_limbs(job):
    plain, other = job
    rng, both = random.Random(9), Pair(plain, other)
    edge = (0, 1, 2**63, 2**64 - 1, 2**64 - 2)
    limb = lambda: rng.choice(edge) if rng.random() < 0.4 else rng.getrandbits(64)  # noqa: E731
    pack = lambda xs: b"".join(x.to_bytes(8, "little") for x in xs)  # noqa: E731
    for n in [*range(70), 128, 500]:
        for _ in range(12):
            x, y = (both.src.hi if rng.random() < 0.5 else both.src.lo + PAGE + 8 * n) - 8 * n, both.dst.hi - 8 * n
            ctypes.memmove(x, pack(limb() for _ in range(n)), 8 * n)
            both.call("mul_acc", (y, x, n, limb()), src=(y, pack(limb() for _ in range(n))))
    for n in range(1, 40):  # one number over the other, at every distance in bytes
        for apart in [*range(-8 * n - 9, 8 * n + 10, 1 if n < 12 else 5), 0]:
            at = both.src.lo + PAGE
            lo = min(at, at + apart)
            both.call("mul_acc", (at, at + apart, n, limb()), src=(lo, pack(limb() for _ in range(2 * n + 3))))
    return both.count


def exact_sums(job):
    plain, other, name = job
    rng, both = random.Random(name), Pair(plain, other)
    unit = 4 if name == "adler4" else 1
    for n in [*range(129), 1000, 3000]:
        for k, at in enumerate(places(both.src, unit * n, 1 if n < 129 else 7)):
            data = b"\xff" * (unit * n) if k % 7 == 0 else rng.randbytes(unit * n)
            if name == "adler4":
                both.call(name, (at, n, both.dst.lo), src=(at, data), out=(both.dst.lo, 32), result=None)
            else:
                both.call(name, (at, n, rng.getrandbits(32)), src=(at, data), result=ctypes.c_uint32)
    return both.count


def exact_crc(job):
    """Lengths around every multiple of a block up to three, and long ones, at places all over a page."""
    plain, other, name, unit = job
    rng, both = random.Random(name), Pair(plain, other)
    for n in [*range(200 // unit), 256 // unit, 320 // unit, 1000 // unit, 8192 // unit]:
        for k, at in enumerate(places(both.src, unit * n, 5)):
            both.call(name, (at, n, rng.getrandbits(64)), src=(at, b"\xff" * (unit * n) if k % 9 == 0 else rng.randbytes(unit * n)))
    return both.count


def exact_wrong_table(job):
    """The table that another crate defines, changed in memory: the program has to notice and go on turn by turn."""
    plain, other, name, getter = job
    rng, both, tables = random.Random(name), Pair(plain, other), []
    libc = ctypes.CDLL(None)
    for lib in both.libs:
        f = getattr(lib, getter)
        f.restype = PTR
        tables.append(f())
        assert libc.mprotect(PTR(tables[-1] & -PAGE), ctypes.c_size_t(2 * PAGE), mmap.PROT_READ | mmap.PROT_WRITE) == 0
    real = ctypes.string_at(tables[0], 256)
    assert real == ctypes.string_at(tables[1], 256)
    changed = 0
    for x in range(256):
        for t in tables:
            ctypes.memmove(t, real, 256)
            ctypes.memset(t + x, 7, 1)
        for n in (33, 64):
            at, size = both.src.hi - 2 * n, 2 * n if "hex" in name else n
            data = bytearray(rng.choice(b"0123456789abcdef" if "hex" in name else b"abcdefgh \xc3\xa9") for _ in range(size))
            data[rng.randrange(size)] = x
            before = both.call(name, (at, n, both.dst.lo), src=(at, bytes(data)), out=(both.dst.lo, 2 * n))
            changed += before != n
    return both.count


class Exact(unittest.TestCase):
    def test_everything_is_lowered(self):
        said = FIX["said"]
        self.assertEqual({f: k for f in said for k in [e["kind"] for e in FIX["entries"] if e["function"] == f][:1]}, GOOD)
        self.assertEqual({f: s for f, s in said.items() if {a for a, _ in s} != {"lowered"}}, {})
        self.assertEqual({e["function"]: e["class"] for e in FIX["entries"] if e["function"] in FINDS}, FINDS)
        self.assertEqual([e["every_turn"] for e in FIX["entries"] if e["function"] == "escape"], [1])  # the loop goes on after a byte that matters

    def test_results_next_to_pages_without_access(self):
        libs, stops = (FIX["plain"], FIX["lowered"]), {}
        for e in FIX["entries"]:
            if e["kind"] == "scan" and e["function"] != "find_newline":
                rows = [bytes.fromhex(x) for x in e["tables"].split(",") if x]
                stops[e["function"]] = sorted(set(range(256)) - kernels.skipped(e["class"], rows))
        with pool() as p:  # a fault kills a process, and that raises here
            work = [p.submit(exact_find, (*libs, f, s)) for f, s in stops.items()] + [p.submit(exact_newline, libs), p.submit(exact_limbs, libs)]
            work += [p.submit(exact_hex, (*libs, f)) for f in ("hex_decode", "hex_decode_foreign", "hex_encode")] + [p.submit(exact_sums, (*libs, f)) for f in ("adler4", "crc32c")]
            work += [p.submit(exact_wrong_table, (*libs, *x)) for x in (("escape_foreign", "escape_table"), ("hex_decode_foreign", "decode_table"))]
            counts = [w.result(timeout=300) for w in work]
        self.assertGreater(min(counts), 400)
        self.assertGreater(sum(counts), 150000)

    def test_every_checksum_in_registers_of_both_widths(self):
        """All polynomials, 64 bits with the highest first included: those entries are written by hand."""
        narrow = "-Ctarget-feature=-vpclmulqdq"
        folders, like, plain, jobs = survey("narrow_survey", narrow), FIX["entries"], FIX["plain"], []
        by_hand, said = lowered("by_hand", [forged(f, "crc_fold", FIX["survey"], like) for f in UNDECIDED])
        self.assertEqual({f: {a for a, _ in s} for f, s in said.items()}, dict.fromkeys(UNDECIDED, {"lowered"}), said)
        small, said = lowered("narrow", [forged(f, "crc_fold", folders, like) for f in CRCS], narrow)
        self.assertEqual({f: {a for a, _ in s} for f, s in said.items()}, dict.fromkeys(CRCS, {"lowered"}), said)
        for name, x in CRCS.items():
            wide = by_hand if name in UNDECIDED else FIX["lowered"]
            folds = [" ".join(map(str, listing(symbol(so, name)))) for so in (wide, small, plain)]
            self.assertEqual([bool(re.search(r"pclmul\w+ ymm", t)) for t in folds], [True, False, False], name)
            self.assertEqual([bool(re.search(r"pclmul\w+ xmm", t)) for t in folds], [True, True, False], name)
            jobs += [(plain, so, name, 64 // x["min"]) for so in (wide, small)]
        with pool() as p:
            counts = list(p.map(exact_crc, jobs))
        self.assertGreater(min(counts), 500)
        self.assertGreater(sum(counts), 50000 if FAST else 150000)

    def test_one_wrong_bit_would_be_noticed(self):
        """The comparison above, with one bit of one folding constant changed in the finished library: x^(512 + 64) for the CRC-32
        of zip, computed here once more, without the plugin."""
        k = 1 << 63  # 1 as a polynomial whose highest power is bit 0, then 575 times x, modulo the polynomial
        for _ in range(575):
            k = k >> 1 ^ (0xEDB88320 if k & 1 else 0)
        k = k.to_bytes(8, "little")
        code, d = FIX["lowered"].read_bytes(), WORK / "wrong_bit"
        self.assertGreaterEqual(code.count(k), 1)
        self.assertNotIn(k, FIX["plain"].read_bytes())
        d.mkdir()
        (d / "libloops.so").write_bytes(code.replace(k, bytes([*k[:5], k[5] ^ 4, *k[6:]])))
        with self.assertRaisesRegex(AssertionError, "table_lsb32"):
            exact_crc((FIX["plain"], d / "libloops.so", "table_lsb32", 1))

    def test_any_number_of_peeled_turns(self):
        """None, one, and as many as the plugin allows. The plan has the number that was chosen on Train."""
        self.assertEqual({(e["peel"], e["min"]) for e in FIX["entries"] if e["kind"] == "scan" and e["function"] not in FOLDS}, {(planner.PEEL, planner.LEFT)})
        self.assertEqual({(e["function"], e["peel"], e["min"], e["every_turn"]) for e in FIX["entries"] if e["function"] in FOLDS}, {(f, 0, planner.LEFT, 0) for f in FOLDS})
        self.assertNotIn("or_all", {e["function"] for e in FIX["entries"]})  # nothing wrong with it, but nothing to win
        some, jobs = {"find_eq1", "find_range", "find_newline", "escape", "escape_foreign"}, []
        entries = [e for e in FIX["entries"] if e["function"] in some]
        stops = {"find_eq1": [34], "find_range": [x for x in range(256) if not 32 <= x <= 126], "escape": [*range(32), 34, 92], "escape_foreign": [*range(32), 34, 92]}
        for k in {0, 1, 4, 8, 16, 64} - {planner.PEEL}:
            so, said = lowered(f"peel{k}", bench_x86.peeled(entries, k))
            self.assertEqual({f: {a for a, _ in s} for f, s in said.items()}, dict.fromkeys(some, {"lowered"}), said)
            jobs += [(exact_find, (FIX["plain"], so, f, s)) for f, s in stops.items()] + [(exact_newline, (FIX["plain"], so))]
        with pool() as p:
            counts = [w.result(timeout=300) for w in [p.submit(*j) for j in jobs]]
        self.assertGreater(min(counts), 400)

    def test_the_checksum_step_alone(self):
        """One instruction in place of the table, and nothing in front of the loop."""
        (e,) = [{k: v for k, v in e.items() if k != "digest"} for e in FIX["entries"] if e["kind"] == "crc32c"]
        so, said = lowered("step", [{**e, "kind": "crc32c_step"}])
        self.assertEqual({a for a, _ in said["crc32c"]}, {"lowered"}, said)
        code = " ".join(map(str, listing(symbol(so, "crc32c"))))
        self.assertRegex(code, r"crc32 \w+,\s?(byte ptr|\w+l)")
        self.assertNotRegex(code, r"crc32 r|ymm")
        self.assertGreater(exact_sums((FIX["plain"], so, "crc32c")), 400)
        so, said = lowered("bad_step", [{**forged("crc32_bits", "crc32c", FIX["survey"], FIX["entries"]), "kind": "crc32c_step"}])
        self.assertEqual({a for a, _ in said["crc32_bits"]}, {"skipped"}, said)
        self.assertEqual(text_of(so), text_of(FIX["plain"]))


# -- refusals ------------------------------------------------------------------------------------------------------------

def contracts(folder, hook="optimizer_early"):
    return {c["metadata"]["function"]: c for c in schema.load(folder, check=False).contracts if c["kind"] == "loop" and c["metadata"]["hook"] == hook}


def forged(function, kind, folders, like, hook="optimizer_early"):
    """An entry for a loop that nobody proved, with everything in it that can be looked up."""
    c, (prints, _) = contracts(folders[0], hook)[function], planner.surveys(folders[1])
    loads = [i for i, e in enumerate(c["effects"]) if e["kind"] == "load" and c["footprint"]["ranges"][i]["kind"] == "affine"]
    e = {**next(x for x in like if x["kind"] == kind), "function": function, "hook": hook, "ir": next(iter(prints[hook, function])), "header": c["metadata"]["header_block"], "region": c["metadata"]["region_id"]}
    e.pop("digest", None)
    if kind == "crc_fold":  # for a loop that is no CRC: the one it looks like
        e.update(CRCS.get(function, CRCS["table_lsb32"]))
    if "loads" in e:
        e["loads"] = ",".join(planner.spot(c, i) for i in loads)
    return e


def text_of(so):
    """The instructions of a library, without the parts that name the build."""
    return run([proofs.LLVM / "llvm-objdump", "-d", "--no-show-raw-insn", so], LIB).stdout.split("Disassembly", 1)[1]


class Refusals(unittest.TestCase):
    def test_the_planner_refuses_loops_that_are_nearly_right(self):
        self.assertEqual([e["function"] for e in FIX["entries"] if e["function"] in BAD], [])

    def test_the_plugin_refuses_them_too(self):
        """As if the planner had been wrong or somebody had written the plan by hand."""
        found = [forged(f, k, FIX["survey"], FIX["entries"]) for f, k in BAD.items()]
        so, said = lowered("forged", found)
        self.assertEqual({f: s[0][0] for f, s in said.items()}, dict.fromkeys(BAD, "skipped"), said)
        self.assertTrue(all(why for s in said.values() for _, why in s))
        self.assertEqual(text_of(so), text_of(FIX["plain"]))

    def test_a_set_with_one_byte_too_many_is_refused(self):
        """For every class: the kernel would skip a byte that ends the loop."""
        out = []
        for e in FIX["entries"]:
            if e["function"] in FINDS:
                idle = kernels.skipped(e["class"], [bytes.fromhex(x) for x in e["tables"].split(",") if x])
                more = idle | {min(set(range(256)) - idle)}
                name, rows = kernels.tables(more) if len(more) < 256 else ("eq1", [b"\x07" * 16])
                out.append({**e, "class": name, "tables": ",".join(r.hex() for r in rows)})
        so, said = lowered("too_many", out)
        self.assertEqual({f: s[0][0] for f, s in said.items()}, dict.fromkeys(FINDS, "skipped"), said)
        self.assertEqual(text_of(so), text_of(FIX["plain"]))

    @full_only
    def test_changed_plans_are_refused(self):
        """Every digest, and everything that the plugin looks up. Nothing at all may be lowered then."""
        good, d = FIX["entries"], WORK / "plans"
        d.mkdir()
        kernels.write_plan(d / "good.json", good)
        plan = json.loads((d / "good.json").read_text())
        first = next(i for i, e in enumerate(plan["entries"]) if e["function"] == "find_eq1")

        def edit(fn):
            p = json.loads(json.dumps(plan))
            fn(p)
            return p
        cases = {"tables": edit(lambda p: p["entries"][first].update(tables="07" * 16)), "dropped": edit(lambda p: p["entries"].pop()), "kernels": edit(lambda p: p.update(kernels="0" * 64)),
                 "version": edit(lambda p: p.update(version=2)), "top": edit(lambda p: p.update(digest="0" * 64)), "unproved": edit(lambda p: p["entries"][first].pop("proof")),
                 "not_json": None}
        with concurrent.futures.ThreadPoolExecutor(JOBS) as threads:
            jobs = {}
            for name, p in cases.items():
                (d / f"{name}.json").write_text(json.dumps(p) if p else "{")
                jobs[name] = threads.submit(lowered, f"plan_{name}", None, raw=d / f"{name}.json")
            for name, j in jobs.items():
                so, said = j.result()
                self.assertEqual({a for s in said.values() for a, _ in s} - {"skipped"}, set(), name)
                self.assertEqual(text_of(so), text_of(FIX["plain"]), name)

    @full_only
    def test_entries_that_do_not_fit_the_function_are_skipped(self):
        """These plans are sealed correctly. What they say is wrong."""
        by = {e["function"]: {k: v for k, v in e.items() if k != "digest"} for e in FIX["entries"]}
        eq1, limbs, crc, eight = by["find_eq1"], by["mul_acc"], by["table_lsb32"], by["slices8"]
        a, *rest = eight["loads"].split(",")
        cases = {"hash": {**eq1, "ir": "0" * 64}, "header": {**eq1, "header": 99}, "header_not_a_loop": {**eq1, "header": 0}, "load": {**eq1, "loads": "77:0"}, "no_load": {**eq1, "loads": ""},
                 "kind": {**eq1, "kind": "limbs"}, "unknown_kind": {**eq1, "kind": "magic"}, "class": {**eq1, "class": "eq9"}, "short_table": {**eq1, "tables": "22" * 15},
                 "uneven_table": {**eq1, "tables": "22" * 15 + "23"}, "missing_table": {**eq1, "tables": ""}, "limbs_as_crc": {**limbs, "kind": "crc32c", "loads": "0:0"},
                 "limbs_as_scan": {**eq1, "function": "mul_acc", "ir": limbs["ir"], "header": limbs["header"]}, "one_of_two": {**eq1, "loads": eq1["loads"] + "," + eq1["loads"]},
                 "peel_65": {**eq1, "peel": 65}, "peel_below_0": {**eq1, "peel": -1}, "crc_poly": {**crc, "poly": f"{0xEDB88320 ^ 4:x}"}, "crc_order": {**crc, "order": "msb"}, "crc_no_order": {**crc, "order": ""},
                 "crc_width": {**crc, "width": 16, "poly": "a001"}, "crc_long_poly": {**crc, "poly": "1edb88320"}, "crc_no_poly": {**crc, "poly": "0"}, "crc_mirrored": {**crc, "poly": "4c11db7"},
                 "crc_as_crc32c": {**crc, "kind": "crc32c"}, "crc_load_missing": {**eight, "loads": ",".join(rest)}, "crc_wrong_order": {**eight, "loads": ",".join([*rest, a])},
                 "crc_load_twice": {**crc, "loads": crc["loads"] + "," + crc["loads"]}, "scan_as_crc": {**crc, "function": "find_eq1", "ir": eq1["ir"], "header": eq1["header"], "loads": eq1["loads"]},
                 "other_hook": {**eq1, "hook": "vectorizer_start"}, "no_hook": {**eq1, "hook": ""}}
        with concurrent.futures.ThreadPoolExecutor(JOBS) as threads:
            jobs = {name: threads.submit(lowered, f"entry_{name}", [e]) for name, e in cases.items()}
            for name, j in jobs.items():
                so, said = j.result()
                self.assertEqual({a for s in said.values() for a, _ in s} - {"skipped"}, set(), (name, said))
                self.assertEqual(text_of(so), text_of(FIX["plain"]), name)

    @full_only
    def test_an_old_processor_gets_no_kernel(self):
        """The same loops compiled for x86-64 without extensions: planned and proved, but the function may not use AVX2."""
        folders = survey("old_survey", cpu="x86-64")
        entries, _, _ = planner.make(*folders, JOBS)
        self.assertGreater(len(entries), 8)
        so, said = lowered("old", entries, cpu="x86-64")
        self.assertEqual({a for s in said.values() for a, _ in s}, {"skipped"})
        self.assertTrue(all("not compiled for" in why for s in said.values() for _, why in s), said)
        self.assertNotIn("%ymm", text_of(so))

    def test_a_feature_that_is_switched_off_again_does_not_count(self):
        """This processor without AVX: the attribute has +avx2 in front and -avx behind. A CRC needs neither."""
        off, crcs = "-Ctarget-feature=-avx", ["table_lsb32", "table_msb32", "bits_lsb64", "slices8"]
        folders, some = survey("off_survey", off), [f for f, k in GOOD.items() if k in ("scan", "hex_decode", "hex_encode", "adler4")]
        so, said = lowered("off", [forged(f, GOOD[f], folders, FIX["entries"]) for f in [*some, *crcs]], off)
        self.assertEqual({f: {a for a, _ in s} for f, s in said.items()}, {**dict.fromkeys(some, {"skipped"}), **dict.fromkeys(crcs, {"lowered"})}, said)
        self.assertTrue(all("not compiled for" in why for f in some for _, why in said[f]), said)
        code = {f: " ".join(map(str, listing(symbol(so, f)))) for f in [*some, *crcs]}
        self.assertEqual([f for f, t in code.items() if re.search(r"ymm|\bv\w+ xmm", t)], [])
        self.assertEqual([f for f in crcs if "pclmul" not in code[f]], [])
        for f in crcs:
            self.assertGreater(exact_crc((FIX["plain"], so, f, 64 // CRCS[f]["min"])), 500)

    def test_nothing_is_planned_without_the_proofs_of_the_kernels(self):
        real, out, recall, asked = proofs.prove, proofs.OUT, solver.recall, []

        def nothing_is_proved(say=None, tasks=None):
            asked.extend(tasks)
            return [{"name": str(t), "proved": False, "why": "made up"} for t in tasks]
        self.assertTrue((out / "kernel_proofs.json").exists())
        try:
            proofs.OUT = WORK / "no_proofs"  # a folder without any, so that nobody else misses theirs
            solver.recall = lambda *_: None  # and nobody remembers one
            proofs.prove = nothing_is_proved
            with self.assertRaisesRegex(SystemExit, "kernels without proof.*made up"):
                planner.make(*FIX["survey"], JOBS)
            self.assertEqual(asked, proofs.TASKS)
            self.assertFalse(proofs.OUT.exists())
        finally:
            proofs.prove, proofs.OUT, solver.recall = real, out, recall

    def test_every_entry_says_who_answers_for_its_preconditions(self):
        for e in FIX["entries"]:
            needs = FIX["evidence"][e["proof"]]["preconditions"]
            self.assertGreaterEqual(len(needs), 4)
            self.assertLessEqual({n["status"] for n in needs}, {"proved", "form", "guard"}, e["function"])


# -- optimized at link time ------------------------------------------------------------------------------------------------

BELOW_RS = """static T: [u32; 256] = { let mut t = [0u32; 256]; let mut i = 0; while i < 256 { let mut c = i as u32; let mut k = 0; while k < 8 { c = if c & 1 != 0 { (c >> 1) ^ 0xedb88320 } else { c >> 1 }; k += 1; } t[i] = c; i += 1; } t };
#[inline(never)] pub fn below_find(x: &[u8]) -> usize { let mut i = 0; while i < x.len() { if x[i] == b'"' || x[i] == b'\\\\' { break } i += 1; } i }
#[inline(never)] pub fn below_crc(x: &[u8], mut c: u32) -> u32 { for &b in x { c = (c >> 8) ^ T[(c as u8 ^ b) as usize]; } c }
"""
ABOVE_RS = """use std::slice::from_raw_parts;
#[no_mangle] pub unsafe extern "C" fn find_eq2(p: *const u8, n: usize) -> usize { below::below_find(from_raw_parts(p, n)) }
#[no_mangle] pub unsafe extern "C" fn table_lsb32(p: *const u8, n: usize, c: u64) -> u64 { below::below_crc(from_raw_parts(p, n), c as u32) as u64 }
#[no_mangle] pub unsafe extern "C" fn find_eq1(p: *const u8, n: usize) -> usize { let mut i = 0; while i < n { if *p.add(i) == b'"' { break } i += 1; } i }
#[no_mangle] pub unsafe extern "C" fn bits_msb16(p: *const u8, n: usize, c: u64) -> u64 { let mut c = c as u16; for i in 0..n { c ^= (*p.add(i) as u16) << 8; let mut k = 0; while k < 8 { c = if c >> 15 != 0 { (c << 1) ^ 0x1021 } else { c << 1 }; k += 1; } } c as u64 }
"""
LOOPS = {"below_find": "scan", "below_crc": "crc_fold", "find_eq1": "scan", "bits_msb16": "crc_fold"}


@full_only
class FatLto(unittest.TestCase):
    """With fat LTO the plugin has to act in the last step, or nothing of the crates below is ever lowered."""

    def check(self, plain, so, said, entries):
        """Every loop has its kernel, in the machine code too, and computes the same."""
        self.assertEqual({k: e["kind"] for k in LOOPS for e in entries if k in e["function"]}, LOOPS)
        self.assertEqual({k: {a for f, s in said.items() for a, _ in s if k in f} for k in LOOPS}, dict.fromkeys(LOOPS, {"lowered"}), said)
        (_, code), (_, before) = text_section(so), text_section(plain)
        for kind in ("eq1", "eq2"):
            self.assertIn(proofs.scan_code(kind)[0], code)
            self.assertNotIn(proofs.scan_code(kind)[0], before)
        self.assertEqual([len(re.findall(r"pclmul", run([proofs.LLVM / "llvm-objdump", "-d", "--no-show-raw-insn", x], LIB).stdout)) > 10 for x in (so, plain)], [True, False])
        with pool() as p:
            work = [p.submit(exact_find, (plain, so, "find_eq1", [34])), p.submit(exact_find, (plain, so, "find_eq2", [34, 92]))] + [p.submit(exact_crc, (plain, so, f, 1)) for f in ("table_lsb32", "bits_msb16")]
            self.assertGreater(min(w.result(timeout=300) for w in work), 4000)

    def test_cargo_with_lto_true(self):
        """Two crates and `lto = true`, built by cargo as anybody would."""
        d = WORK / "lto"
        for crate, text, more in (("below", BELOW_RS, ""), ("above", ABOVE_RS, '[lib]\ncrate-type = ["cdylib"]\n[dependencies]\nbelow = { path = "../below" }\n[profile.release]\nlto = true\npanic = "abort"\n')):
            (d / crate / "src").mkdir(parents=True)
            (d / crate / "src/lib.rs").write_text(text)
            (d / crate / "Cargo.toml").write_text(f'[package]\nname = "{crate}"\nversion = "0.1.0"\nedition = "2021"\n{more}')

        def cargo(arm, **env):
            flags = ("" if arm == "plain" else bench_x86.plugins()) + "-C target-cpu=native --cap-lints allow"
            run(["cargo", "build", "--release", "--offline", f"-j{JOBS}", "--manifest-path", d / "above/Cargo.toml", "--target", bench_x86.rb.TRIPLE], {"CARGO_TARGET_DIR": d / arm, "RUSTFLAGS": flags, "CARGO_INCREMENTAL": 0, **env})
            return d / arm / bench_x86.rb.TRIPLE / "release/libabove.so"
        for x in ("contracts", "survey"):
            (d / x).mkdir()
        plain = cargo("plain")
        cargo("surveyed", PARE_CONTRACT_OUT=d / "contracts", PARE_X86_SURVEY=d / "survey", **{f"PARE_CONTRACT_{k}": v for k, v in bench_x86.rb.MODES.items()})
        entries, _, _ = planner.make(d / "contracts", d / "survey", JOBS, only=lambda c: any(k in c["metadata"]["function"] for k in LOOPS))
        kernels.write_plan(d / "plan.json", entries)
        so, said = cargo("lowered", PARE_X86_PLAN=d / "plan.json", PARE_X86_LOG=d / "log"), {}
        for x in map(json.loads, (d / "log").read_text().splitlines()):
            said.setdefault(x["function"], []).append((x["action"], x["why"]))
        self.assertEqual({e["hook"] for e in entries if "below" in e["function"]}, {"vectorizer_start"})
        self.check(plain, so, said, entries)

    def test_rustc_with_lto_fat(self):
        """The same two crates with nothing but `rustc -C lto=fat`."""
        d = WORK / "lto_rustc"
        d.mkdir()
        (d / "below.rs").write_text(BELOW_RS), (d / "above.rs").write_text(ABOVE_RS)

        def build(arm, **env):
            (d / arm).mkdir()
            base = ["rustc", "--edition=2021", "-Cpanic=abort", "-Copt-level=3", "-Ctarget-cpu=native", "--cap-lints=allow", *(bench_x86.plugins().split() if arm != "plain" else [])]
            run([*base, "--crate-type=rlib", d / "below.rs", "-o", d / arm / "libbelow.rlib"], env)
            run([*base, "-Clto=fat", "--crate-type=cdylib", "--extern", f"below={d / arm / 'libbelow.rlib'}", d / "above.rs", "-o", d / arm / "libabove.so"], env)
            return d / arm / "libabove.so"
        for x in ("contracts", "survey"):
            (d / x).mkdir()
        plain = build("plain")
        build("surveyed", PARE_CONTRACT_OUT=d / "contracts", PARE_X86_SURVEY=d / "survey", **{f"PARE_CONTRACT_{k}": v for k, v in bench_x86.rb.MODES.items()})
        entries, _, _ = planner.make(d / "contracts", d / "survey", JOBS, only=lambda c: any(k in c["metadata"]["function"] for k in LOOPS))
        kernels.write_plan(d / "plan.json", entries)
        so, said = build("lowered", PARE_X86_PLAN=d / "plan.json", PARE_X86_LOG=d / "log"), {}
        for x in map(json.loads, (d / "log").read_text().splitlines()):
            said.setdefault(x["function"], []).append((x["action"], x["why"]))
        self.assertIn("vectorizer_start", {e["hook"] for e in entries})
        self.check(plain, so, said, entries)


# -- the bytes ------------------------------------------------------------------------------------------------------------

@functools.lru_cache(None)
def shapes():
    """class -> the instructions of its scan kernel, as text"""
    return {n: listing(proofs.scan_code(n)[0]) for n in kernels.CLASSES}


def listing(code, at=0):
    show, out = iced.Formatter(iced.FormatterSyntax.INTEL), []
    for i in iced.Decoder(64, code, ip=at):
        out.append((show.format_mnemonic(i), i.near_branch_target - i.ip) if i.is_jcc_short_or_near or i.is_jmp_short_or_near else show.format(i))
    return out


def text_section(path):
    r = run(["objdump", "-h", path]).stdout
    m = re.search(r"^\s*\d+ \.text\s+(\w+)\s+(\w+)\s+\w+\s+(\w+)", r, re.M)
    size, at, offset = (int(x, 16) for x in m.groups())
    return at, Path(path).read_bytes()[offset:offset + size]


def symbol(path, name):
    m = re.search(rf"^(\w+) (\w+) \w {name}$", run(["nm", "-S", path]).stdout, re.M)
    at, code = text_section(path)
    return code[int(m[1], 16) - at:][:int(m[2], 16)]


class Binary(unittest.TestCase):
    def test_the_library_has_the_proved_bytes(self):
        for name, kind in FINDS.items():
            self.assertIn(proofs.scan_code(kind)[0], symbol(FIX["lowered"], name), name)
            self.assertNotIn(proofs.scan_code(kind)[0], symbol(FIX["plain"], name), name)
        kernel = proofs.elf.assemble("k", kernels.texts()["kMulAcc"])[0]
        self.assertEqual(symbol(FIX["lowered"], kernels.mul_acc_symbol())[:len(kernel)], kernel)
        for name, wanted in {"hex_decode": "vpmaddubsw", "hex_encode": "vpshufb", "adler4": "vpmaddubsw", "crc32c": "crc32"}.items():
            has = lambda lib: re.search(wanted, " ".join(map(str, listing(symbol(FIX[lib], name)))))  # noqa: E731
            self.assertTrue(has("lowered"), name)
            self.assertFalse(has("plain") and name != "adler4", name)

    def test_the_benchmark_programs_have_the_proved_bytes(self):
        """In every program built by bench_x86.py: as many scan kernels of each class as were lowered, byte for byte."""
        checked = 0
        for split in ("train", "val"):
            for flavour in ("count", "wall"):
                for arm, name in (("pare", "x86_plan.json"), ("safe", "x86_plan_safe.json")):
                    w = bench_x86.folder(split, flavour)
                    path, log, plan = bench_x86.binary(split, arm, flavour), w / f"{arm}.log.jsonl", w / name
                    if not (path.exists() and log.exists() and plan.exists()):
                        continue
                    said, scans = [json.loads(x) for x in log.read_text().splitlines()], collections.defaultdict(set)
                    for e in json.loads(plan.read_text())["entries"]:
                        if e["kind"] == "scan":
                            scans[e["class"]].add(e["function"])
                    fine = {x["function"] for x in said if x["action"] == "lowered"}
                    _, code = text_section(path)
                    for c, functions in scans.items():
                        if functions & fine:
                            self.assertGreaterEqual(code.count(proofs.scan_code(c)[0]), 1, (split, flavour, arm, c))
                    if arm == "pare":  # chosen by what they gain, so none of them was refused
                        self.assertEqual({x["action"] for x in said}, {"lowered"})
                    self.assertTrue(all(x["why"] for x in said if x["action"] != "lowered"))
                    checked += 1
        if not checked:
            self.skipTest("bench_x86.py has not been run")

    def test_nothing_changes_without_a_plan(self):
        """The plugin is loaded and has nothing to do: the same file, bit for bit, as without it."""
        d = WORK / "nothing"
        d.mkdir()
        run(["rustc", "--edition=2021", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3", "-Cno-prepopulate-passes", "--emit=llvm-bc", "--crate-type=lib", "--crate-name=tables", WORK / "tables.rs", "-o", d / "t.bc"])
        run(["rustc", "--edition=2021", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3", "-Ctarget-cpu=native", "-Cno-prepopulate-passes", "--emit=llvm-bc", "--crate-type=lib", "--extern",
             f"tables={tables(plugins=False)}", WORK / "loops.rs", "-o", d / "in.bc"])
        for name, more in (("without", []), ("with", [f"-load-pass-plugin={kernels.plugin()}"])):
            run([proofs.LLVM / "opt", *more, "-passes=default<O3>", d / "in.bc", "-o", d / f"{name}.bc"], LIB)
        self.assertEqual((d / "without.bc").read_bytes(), (d / "with.bc").read_bytes())
        self.assertEqual(text_of(FIX["bare"]), text_of(FIX["plain"]))


# -- sanitizers ------------------------------------------------------------------------------------------------------------

class Sanitized(unittest.TestCase):
    """`opt` with the instrumented plugin does the same as with the real one: survey, lowering, refusals."""

    @classmethod
    def setUpClass(cls):
        cls.d = d = WORK / "asan"
        d.mkdir()
        cls.so = kernels.build_plugin(sanitize=True)
        cls.clean = {**LIB, "LD_PRELOAD": run(["g++", "-print-file-name=libasan.so"]).stdout.strip(), "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1",
                     "ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0:detect_container_overflow=0:halt_on_error=1"}
        run(["rustc", "--edition=2021", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3", "-Ctarget-cpu=native", "-Cno-prepopulate-passes", "--emit=llvm-bc", "--crate-type=lib", "--crate-name=loops", "--extern",
             f"tables={tables(plugins=False)}", WORK / "loops.rs", "-o", d / "in.bc"])

    def check(self, name, *steps):
        """The pipelines `steps` one after the other, over the library."""
        w = self.d / name
        for x in ("contracts", "survey", "asan_survey"):
            (w / x).mkdir(parents=True)
        modes = {f"PARE_CONTRACT_{k}": v for k, v in bench_x86.rb.MODES.items()}

        def opt(out, plugins, env):
            last, said = self.d / "in.bc", ""
            for i, step in enumerate(steps):
                said += run([proofs.LLVM / "opt", f"-passes={step}", last, *[f"-load-pass-plugin={x}" for x in plugins], "-o", w / f"{out}{i}.bc"], env).stderr
                last = w / f"{out}{i}.bc"
            self.assertNotRegex(said, "Sanitizer|runtime error")
            return last.read_bytes()
        opt("s", [kernels.plugin()], {**LIB, "PARE_CONTRACT_OUT": w / "contracts", "PARE_X86_SURVEY": w / "survey", **modes})
        opt("a", [self.so], {**self.clean, "PARE_X86_SURVEY": w / "asan_survey"})
        seen = [sorted(((x["hook"], x["functions"], x["tables"]) for x in (json.loads(f.read_text()) for f in (w / folder).glob("*.json"))), key=str) for folder in ("survey", "asan_survey")]
        self.assertEqual(*seen)
        self.assertEqual({hook for hook, *_ in seen[0]}, {"optimizer_early", "vectorizer_start"} if len(steps) > 1 else {"optimizer_early"})
        for f in FIX["survey"][1].glob("*.json"):  # the tables of the other crate
            x = json.loads(f.read_text())
            if x["tables"]:
                (w / "survey" / f.name).write_text(json.dumps({**x, "functions": {}}))
        entries, _, _ = planner.make(w / "contracts", w / "survey", JOBS)
        self.assertGreater(len(entries), 12)
        hook = "optimizer_early" if len(steps) == 1 else "vectorizer_start"
        for name, plan in {"good": entries, "forged": [forged(f, k, (w / "contracts", w / "survey"), entries, hook) for f, k in BAD.items()]}.items():
            kernels.write_plan(w / f"{name}.json", plan)
            made = [opt(f"{name}_{arm}", [plugin], {**env, "PARE_X86_PLAN": w / f"{name}.json", "PARE_X86_LOG": w / f"{name}_{arm}.log"}) for arm, plugin, env in (("real", kernels.plugin(), LIB), ("asan", self.so, self.clean))]
            self.assertEqual(*made)
            def decisions(arm):
                return [(r["function"], r["header"], r["action"], r["why"]) for r in map(json.loads, (w / f"{name}_{arm}.log").read_text().splitlines())]
            actual = decisions("asan")
            self.assertEqual(actual, decisions("real"))
            self.assertCountEqual([(f, h) for f, h, _, _ in actual], [(e["function"], e["header"]) for e in plan if e["hook"] == hook])
            if name == "forged":
                self.assertEqual({action for _, _, action, _ in actual}, {"skipped"})
            else:
                # At link time LLVM can expose a trip bound below the minimum in the plan.
                self.assertGreater(sum(action == "lowered" for _, _, action, _ in actual), 12)
                for f, h, action, why in actual:
                    if action != "lowered":
                        self.assertEqual((hook, action, why), ("vectorizer_start", "skipped", "it never takes enough turns"), (f, h))

    def test_the_plugin_is_clean(self):
        self.check("usual", "default<O3>")

    def test_the_plugin_is_clean_at_link_time(self):
        self.check("linked", "lto-pre-link<O3>", "lto<O3>")


if __name__ == "__main__":
    unittest.main(verbosity=2)
