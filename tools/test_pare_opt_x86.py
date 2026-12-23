#!/usr/bin/env python3
"""Tests of layer 2B: `llvm-plugin/pare_x86_lower.cpp` and `tools/pare_opt_x86`.

    python3 -B tools/test_pare_opt_x86.py [Class ...]

    Kernels    the proofs of all kernels, x86-model, and kernels broken on purpose, which must fail
    Exact      a small Rust library, lowered: the same results as rustc's own code, next to pages without access
    Refusals   what must not be lowered: loops that are nearly right, plans that were changed, other functions, old processors
    Binary     the proved bytes are in the library and in the benchmark programs; without a plan nothing changes at all
    Sanitized  the plugin built with ASan and UBSan over the same library

At most three processes at a time. About two minutes.
"""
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
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import iced_x86 as iced  # noqa: E402
from pare_contract import schema  # noqa: E402
from pare_opt_x86 import bench_x86, kernels, planner, proofs  # noqa: E402
from pare_x86_core import model_check, solver  # noqa: E402

WORK = ROOT / "target/pare-opt-x86-test"
JOBS = 3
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
crc! { crc32c 0x82f63b78; bad_crc32 0xedb88320; }
// Loops that look for a byte and do more than that.
#[no_mangle] pub unsafe extern "C" fn bad_find_sum(p: P, n: usize, out: *mut u64) -> usize { let (mut i, mut s) = (0, 0u64); while i < n { let b = *p.add(i); if b == b'"' { break } s = s.rotate_left(5) ^ b as u64; i += 1; } *out = s; i }
#[no_mangle] pub unsafe extern "C" fn bad_find_copy(p: P, n: usize, out: M) -> usize { let mut i = 0; while i < n { let b = *p.add(i); if b == b'"' { break } *out.add(i) = b ^ 1; i += 1; } i }
#[no_mangle] pub unsafe extern "C" fn bad_find_back(p: P, n: usize) -> usize { let mut i = n; while i > 0 { if *p.add(i - 1) == b'"' { break } i -= 1; } i }
#[no_mangle] pub unsafe extern "C" fn bad_find_two(p: P, n: usize) -> usize { let mut i = 0; while i < n { if *p.add(2 * i) == b'"' { break } i += 1; } i }
"""
FINDS = {"find_eq1": "eq1", "find_eq2": "eq2", "find_eq3": "eq3", "find_range": "range", "find_sign": "sign", "find_low": "low", "find_high": "high", "find_full": "full"}
GOOD = {**{f: "scan" for f in (*FINDS, "find_newline", "escape", "escape_foreign")}, "hex_decode": "hex_decode", "hex_decode_foreign": "hex_decode", "hex_encode": "hex_encode",
        "mul_acc": "limbs", "adler4": "adler4", "crc32c": "crc32c"}
BAD = {"bad_hex_decode": "hex_decode", "bad_hex_encode": "hex_encode", "bad_mul_acc": "limbs", "bad_adler4": "adler4", "bad_crc32": "crc32c",
       "bad_find_sum": "scan", "bad_find_copy": "scan", "bad_find_back": "scan", "bad_find_two": "scan"}


def run(cmd, env=None, ok=True, timeout=300):
    clear = {k: v for k, v in os.environ.items() if not k.startswith("PARE_")}
    r = subprocess.run([str(x) for x in cmd], env={**clear, **{k: str(v) for k, v in (env or {}).items()}}, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=timeout)
    if ok and r.returncode:
        raise RuntimeError(f"{cmd[0]} exited with {r.returncode}\n{r.stderr[-3000:]}")
    return r


def rustc(out, *flags, env=None, cpu="native", plugins=True):
    """The library, and its crate of tables beside it."""
    out.mkdir(parents=True, exist_ok=True)
    base = ["rustc", "--edition=2021", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3", f"-Ctarget-cpu={cpu}", "--cap-lints=allow", *(bench_x86.plugins().split() if plugins else [])]
    run([*base, WORK / "tables.rs", "-o", out / "libtables.rlib"], env)
    run([*base, "--extern", f"tables={out / 'libtables.rlib'}", "--crate-type=cdylib", "--crate-name=loops", WORK / "loops.rs", "-o", out / "libloops.so", *flags], env)
    return out / "libloops.so"


def survey(name, cpu="native"):
    """(contracts, fingerprints) of a build"""
    d = WORK / name
    for x in ("contracts", "survey"):
        (d / x).mkdir(parents=True)
    rustc(d, cpu=cpu, env={"PARE_CONTRACT_OUT": d / "contracts", "PARE_X86_SURVEY": d / "survey", **{f"PARE_CONTRACT_{k}": v for k, v in bench_x86.rb.MODES.items()}})
    return d / "contracts", d / "survey"


def lowered(name, entries, cpu="native", raw=None):
    """(library, function -> [(action, why)]) with these entries, or with the plan file `raw`"""
    d = WORK / name
    d.mkdir(parents=True)
    plan = raw or d / "plan.json"
    if raw is None:
        kernels.write_plan(plan, entries)
    so = rustc(d, cpu=cpu, env={"PARE_X86_PLAN": plan, "PARE_X86_LOG": d / "log"})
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


class Kernels(unittest.TestCase):
    def test_every_kernel_is_proved(self):
        rows = proofs.prove()
        self.assertEqual(len(rows), 17)
        self.assertEqual([r for r in rows if not r["proved"]], [])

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
    for n in range(129):
        surround(rng, both.src)
        pool_ = list(fillings(rng, stops, idle, n))
        for k, at in enumerate(places(both.src, n)):
            data = pool_[k % len(pool_)]
            if name.startswith("find"):
                both.call(name, (at, n), src=(at, data))
            else:
                out = both.dst.hi - 2 * n
                both.call(name, (at, n, out), src=(at, data), out=(out, 2 * n))
    for n in (129, 1000, 4096, 5000, 12288):  # and long ones
        for data in fillings(rng, stops, idle, n):
            at = both.src.hi - n
            both.call(name, (at, n) if name.startswith("find") else (at, n, both.dst.lo), src=(at, data), out=(0, 0) if name.startswith("find") else (both.dst.lo, both.dst.size))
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

    def test_the_checksum_step_alone(self):
        """One instruction in place of the table, and nothing in front of the loop."""
        (e,) = [{k: v for k, v in e.items() if k != "digest"} for e in FIX["entries"] if e["kind"] == "crc32c"]
        so, said = lowered("step", [{**e, "kind": "crc32c_step"}])
        self.assertEqual({a for a, _ in said["crc32c"]}, {"lowered"}, said)
        code = " ".join(map(str, listing(symbol(so, "crc32c"))))
        self.assertRegex(code, r"crc32 \w+,\s?(byte ptr|\w+l)")
        self.assertNotRegex(code, r"crc32 r|ymm")
        self.assertGreater(exact_sums((FIX["plain"], so, "crc32c")), 400)
        so, said = lowered("bad_step", [{**forged("bad_crc32", "crc32c", FIX["survey"], FIX["entries"]), "kind": "crc32c_step"}])
        self.assertEqual({a for a, _ in said["bad_crc32"]}, {"skipped"}, said)
        self.assertEqual(text_of(so), text_of(FIX["plain"]))


# -- refusals ------------------------------------------------------------------------------------------------------------

def contracts(folder):
    return {c["metadata"]["function"]: c for c in schema.load(folder, check=False).contracts if c["kind"] == "loop"}


def forged(function, kind, folders, like):
    """An entry for a loop that nobody proved, with everything in it that can be looked up."""
    c, (prints, _) = contracts(folders[0])[function], planner.surveys(folders[1])
    loads = [i for i, e in enumerate(c["effects"]) if e["kind"] == "load" and c["footprint"]["ranges"][i]["kind"] == "affine"]
    e = {**next(x for x in like if x["kind"] == kind), "function": function, "ir": next(iter(prints[function])), "header": c["metadata"]["header_block"], "region": c["metadata"]["region_id"]}
    e.pop("digest", None)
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

    def test_entries_that_do_not_fit_the_function_are_skipped(self):
        """These plans are sealed correctly. What they say is wrong."""
        by = {e["function"]: {k: v for k, v in e.items() if k != "digest"} for e in FIX["entries"]}
        eq1, limbs = by["find_eq1"], by["mul_acc"]
        cases = {"hash": {**eq1, "ir": "0" * 64}, "header": {**eq1, "header": 99}, "header_not_a_loop": {**eq1, "header": 0}, "load": {**eq1, "loads": "77:0"}, "no_load": {**eq1, "loads": ""},
                 "kind": {**eq1, "kind": "limbs"}, "unknown_kind": {**eq1, "kind": "magic"}, "class": {**eq1, "class": "eq9"}, "short_table": {**eq1, "tables": "22" * 15},
                 "uneven_table": {**eq1, "tables": "22" * 15 + "23"}, "missing_table": {**eq1, "tables": ""}, "limbs_as_crc": {**limbs, "kind": "crc32c", "loads": "0:0"},
                 "limbs_as_scan": {**eq1, "function": "mul_acc", "ir": limbs["ir"], "header": limbs["header"]}, "one_of_two": {**eq1, "loads": eq1["loads"] + "," + eq1["loads"]}}
        with concurrent.futures.ThreadPoolExecutor(JOBS) as threads:
            jobs = {name: threads.submit(lowered, f"entry_{name}", [e]) for name, e in cases.items()}
            for name, j in jobs.items():
                so, said = j.result()
                self.assertEqual({a for s in said.values() for a, _ in s} - {"skipped"}, set(), (name, said))
                self.assertEqual(text_of(so), text_of(FIX["plain"]), name)

    def test_an_old_processor_gets_no_kernel(self):
        """The same loops compiled for x86-64 without extensions: planned and proved, but the function may not use AVX2."""
        folders = survey("old_survey", cpu="x86-64")
        entries, _, _ = planner.make(*folders, JOBS)
        self.assertGreater(len(entries), 8)
        so, said = lowered("old", entries, cpu="x86-64")
        self.assertEqual({a for s in said.values() for a, _ in s}, {"skipped"})
        self.assertTrue(all("not compiled for" in why for s in said.values() for _, why in s), said)
        self.assertNotIn("%ymm", text_of(so))

    def test_nothing_is_planned_without_the_proofs_of_the_kernels(self):
        real, path = proofs.prove, proofs.OUT / "kernel_proofs.json"
        keep = path.read_text()
        try:
            path.unlink()
            proofs.prove = lambda: [{"name": "scan eq1", "proved": False, "why": "made up"}]
            with self.assertRaises(SystemExit):
                planner.make(*FIX["survey"], JOBS)
            self.assertFalse(path.exists())
        finally:
            proofs.prove = real
            path.write_text(keep)

    def test_every_entry_says_who_answers_for_its_preconditions(self):
        for e in FIX["entries"]:
            needs = FIX["evidence"][e["proof"]]["preconditions"]
            self.assertGreaterEqual(len(needs), 4)
            self.assertLessEqual({n["status"] for n in needs}, {"proved", "form", "guard"}, e["function"])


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
        self.assertEqual(symbol(FIX["lowered"], "pare_x86_mul_acc")[:len(kernel)], kernel)
        for name, wanted in {"hex_decode": "vpmaddubsw", "hex_encode": "vpshufb", "adler4": "vpmaddubsw", "crc32c": "crc32"}.items():
            has = lambda lib: re.search(wanted, " ".join(map(str, listing(symbol(FIX[lib], name)))))  # noqa: E731
            self.assertTrue(has("lowered"), name)
            self.assertFalse(has("plain") and name != "adler4", name)

    def test_the_benchmark_programs_have_the_proved_bytes(self):
        """In every program built by bench_x86.py: as many scan kernels of each class as were lowered, byte for byte."""
        checked = 0
        for split in ("train", "val"):
            for flavour in ("count", "wall"):
                path, log = bench_x86.binary(split, "pare", flavour), bench_x86.folder(split, flavour) / "pare.log.jsonl"
                plan = bench_x86.folder(split, flavour) / "x86_plan.json"
                if not (path.exists() and log.exists()):
                    continue
                _, code = text_section(path)
                classes = [e["class"] for e in json.loads(plan.read_text())["entries"] if e["kind"] == "scan"]
                for c in set(classes):
                    self.assertGreaterEqual(code.count(proofs.scan_code(c)[0]), 1, (split, flavour, c))
                self.assertGreaterEqual(sum(code.count(proofs.scan_code(c)[0]) for c in set(classes)), len(set(classes)))
                self.assertEqual({json.loads(x)["action"] for x in log.read_text().splitlines()}, {"lowered"})
                checked += 1
        if not checked:
            self.skipTest("bench_x86.py has not been run")

    def test_nothing_changes_without_a_plan(self):
        """The plugin is loaded and has nothing to do: the same file, bit for bit, as without it."""
        d = WORK / "nothing"
        d.mkdir()
        run(["rustc", "--edition=2021", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3", "-Cno-prepopulate-passes", "--emit=llvm-bc", "--crate-type=lib", "--crate-name=tables", WORK / "tables.rs", "-o", d / "t.bc"])
        run(["rustc", "--edition=2021", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3", "-Ctarget-cpu=native", "-Cno-prepopulate-passes", "--emit=llvm-bc", "--crate-type=lib", "--extern",
             f"tables={WORK / 'bare/libtables.rlib'}", WORK / "loops.rs", "-o", d / "in.bc"])
        for name, more in (("without", []), ("with", [f"-load-pass-plugin={kernels.plugin()}"])):
            run([proofs.LLVM / "opt", *more, "-passes=default<O3>", d / "in.bc", "-o", d / f"{name}.bc"], LIB)
        self.assertEqual((d / "without.bc").read_bytes(), (d / "with.bc").read_bytes())
        self.assertEqual(text_of(FIX["bare"]), text_of(FIX["plain"]))


# -- sanitizers ------------------------------------------------------------------------------------------------------------

class Sanitized(unittest.TestCase):
    def test_the_plugin_is_clean(self):
        """`opt` with the instrumented plugin does the same as rustc with the real one: survey, lowering, refusals."""
        d = WORK / "asan"
        d.mkdir()
        (d / "cxx").write_text('#!/bin/sh\nexec g++ "$@" -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize=vptr -fno-sanitize-recover=undefined\n')
        (d / "cxx").chmod(0o755)
        so = run(["bash", ROOT / "llvm-plugin/build_x86_lower.sh", ROOT / "target/pare-x86-lower-asan"], {"CXX": d / "cxx"}).stdout.strip()
        runtime = run(["g++", "-print-file-name=libasan.so"]).stdout.strip()
        run(["rustc", "--edition=2021", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3", "-Ctarget-cpu=native", "-Cno-prepopulate-passes", "--emit=llvm-bc", "--crate-type=lib", "--crate-name=loops", "--extern",
             f"tables={WORK / 'bare/libtables.rlib'}", WORK / "loops.rs", "-o", d / "in.bc"])
        for x in ("contracts", "survey", "asan_survey"):
            (d / x).mkdir()
        shutil.copytree(FIX["survey"][1], d / "tables")
        clean = {**LIB, "LD_PRELOAD": runtime, "ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0:detect_container_overflow=0:halt_on_error=1", "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1"}
        opt, both = [proofs.LLVM / "opt", "-passes=default<O3>", d / "in.bc"], []
        modes = {f"PARE_CONTRACT_{k}": v for k, v in bench_x86.rb.MODES.items()}
        run([*opt, f"-load-pass-plugin={bench_x86.rb.plugin()}", f"-load-pass-plugin={kernels.plugin()}", "-o", d / "s.bc"], {**LIB, "PARE_CONTRACT_OUT": d / "contracts", "PARE_X86_SURVEY": d / "survey", **modes})
        run([*opt, f"-load-pass-plugin={so}", "-o", d / "s2.bc"], {**clean, "PARE_X86_SURVEY": d / "asan_survey"})
        functions = [json.loads(next((d / x).glob("*.json")).read_text())["functions"] for x in ("survey", "asan_survey")]
        self.assertEqual(*functions)
        for f in FIX["survey"][1].glob("*.json"):  # the tables of the other crate
            x = json.loads(f.read_text())
            if x["tables"]:
                (d / "survey" / f.name).write_text(json.dumps({**x, "functions": {}}))
        entries, _, _ = planner.make(d / "contracts", d / "survey", JOBS)
        self.assertGreater(len(entries), 12)
        plans = {"good": entries, "forged": [forged(f, k, (d / "contracts", d / "survey"), entries) for f, k in BAD.items()]}
        for name, e in plans.items():
            kernels.write_plan(d / f"{name}.json", e)
            for arm, plugin, env in (("real", kernels.plugin(), LIB), ("asan", so, clean)):
                r = run([*opt, f"-load-pass-plugin={plugin}", "-o", d / f"{name}_{arm}.bc"], {**env, "PARE_X86_PLAN": d / f"{name}.json", "PARE_X86_LOG": d / f"{name}_{arm}.log"})
                self.assertNotRegex(r.stderr, "Sanitizer|runtime error")
            self.assertEqual((d / f"{name}_real.bc").read_bytes(), (d / f"{name}_asan.bc").read_bytes())
            both.append({json.loads(x)["action"] for x in (d / f"{name}_asan.log").read_text().splitlines()})
        self.assertEqual(both, [{"lowered"}, {"skipped"}])


if __name__ == "__main__":
    unittest.main(verbosity=2)
