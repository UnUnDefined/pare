#!/usr/bin/env python3
"""Tests of seq_subset_scan: `evis_seq_subset_scan.cpp`, `subset_scan.py`, `subset_scan_proofs.py`.

    /home/micah/work/pare-ood/pare_slot.py --slots 1 -- python3 -B tools/test_evis_subset_scan.py [Class ...]

Parts that can run side by side, once `Build` is through: "Selector Kernels Turns Rest", "Loops Refused Audit", "Times", "Sanitized".
EVIS_NO_PROOF_CACHE=1 proves everything anew.
"""
import collections
import ctypes
import dataclasses
import functools
import json
import mmap
import os
import random
import re
import signal
import statistics
import subprocess
import sys
import types
import unittest
import unittest.mock
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

BASE = ROOT / "target/wg-t1-test"
PLUGIN = ROOT / "llvm-plugin"

from evis_opt import arbiter, plan_schema  # noqa: E402
from evis_test_plugin import evis  # noqa: E402
from pare_contract import region as regions  # noqa: E402
from pare_opt_parsers import kernels, subset_scan, subset_scan_proofs as proofs  # noqa: E402
from pare_opt_parsers.state_skip import lean, members  # noqa: E402
from pare_opt_x86.planner import No  # noqa: E402
from pare_x86_core import solver  # noqa: E402

once = functools.lru_cache(None)
CPU, PROVED, REFUTED = "raptorlake", proofs.PROVED, proofs.REFUTED


def run(cmd, env=None, ok=True):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("PARE_", "EVIS_")) and k != "RUSTFLAGS"}
    r = subprocess.run([str(x) for x in cmd], env={**clean, **{k: str(v) for k, v in (env or {}).items()}}, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=600)
    if ok and r.returncode:
        raise AssertionError(f"{' '.join(map(str, cmd))[:400]}\n{r.stderr[-3000:]}")
    return r


@once
def sysroot():
    return run(["rustc", "--print", "sysroot"]).stdout.strip()


def llvm(name, *args, env=None, ok=True):
    return run([proofs.P.LLVM / name, *args], {"LD_LIBRARY_PATH": f"{sysroot()}/lib", **(env or {})}, ok)


def opt(source, out, passes, env=None, ok=True, sanitize=False):
    if sanitize:  # rustc's libLLVM has an `operator new` of its own, so what one side allocates and the other frees looks wrong
        env = {**(env or {}), "LD_PRELOAD": " ".join(run(["gcc", f"-print-file-name={x}"]).stdout.strip() for x in ("libasan.so", "libubsan.so")),
               "ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0", "UBSAN_OPTIONS": "print_stacktrace=1"}
    r = llvm("opt", f"-load-pass-plugin={evis(sanitize)}", f"-passes={passes}", f"-mcpu={CPU}", source, "-S", "-o", out, env=env, ok=ok)
    if "runtime error:" in r.stderr or "AddressSanitizer" in r.stderr:
        raise AssertionError(r.stderr[:3000])
    return r


# -- loops ----------------------------------------------------------------------------------------------------------------------------

RUST = r"""
macro_rules! text { ($name:ident, $s:ident, $out:ident, $r:ident, $body:block) => {
    #[no_mangle] pub unsafe extern "C" fn $name(p: *const u8, n: usize, $out: *mut u8, $r: *mut u64) { let $s = std::str::from_utf8_unchecked(std::slice::from_raw_parts(p, n)); $body } } }
macro_rules! bytes { ($name:ident, $p:ident, $n:ident, $out:ident, $r:ident, $body:block) => {
    #[no_mangle] pub unsafe extern "C" fn $name($p: *const u8, $n: usize, $out: *mut u8, $r: *mut u64) $body } }

// over the characters of a string
text!(c_width, s, _out, r, { let mut col = 0u64; for c in s.chars() { col += if c < '\u{1100}' { 1 } else { 2 }; } *r = col; });
text!(c_digits, s, _out, r, { let (mut col, mut q) = (0u64, 7u64); for c in s.chars() { if c.is_ascii_digit() { col += 1 } else { q = q.wrapping_mul(31) ^ c as u64 } } *r = col; *r.add(1) = q; });
text!(c_quotes, s, _out, r, { let (mut col, mut q) = (0u64, 0u64); for c in s.chars() { match c { '"' | '\\' => q = q.wrapping_mul(31).wrapping_add(col), _ => col += 1 } } *r = col; *r.add(1) = q; });
text!(c_lines, s, _out, r, { let (mut line, mut col) = (1u32, 0u32); for c in s.chars() { if c == '\n' { line += 1; col = 0 } else { col += 1 } } *r = line as u64; *r.add(1) = col as u64; });
text!(c_find, s, _out, r, { *r = s.len() as u64; for (i, c) in s.char_indices() { if (c as u32) < 32 { *r = i as u64; break } } });
text!(c_decode, s, out, r, { let (out, mut k) = (out as *mut u32, 0usize); for c in s.chars() { out.add(k).write_unaligned(c as u32); k += 1 } *r = k as u64; });
text!(c_decode_lines, s, out, r, { let (out, mut k, mut line) = (out as *mut u32, 0usize, 0u64); for c in s.chars() { out.add(k).write_unaligned(c as u32); k += 1; if c == '\n' { line = line.wrapping_mul(5) + k as u64 } } *r = k as u64; *r.add(1) = line; });

// over bytes, with some that take the next one along
bytes!(b_eq1, p, n, _out, r, { let (mut i, mut col, mut q) = (0usize, 0u64, 0u64); while i < n { if *p.add(i) == b'\\' { i += 2; q = q * 3 + 1 } else { i += 1; col += 1 } } *r = col; *r.add(1) = q; *r.add(2) = i as u64; });
bytes!(b_eq2, p, n, _out, r, { let (mut i, mut col, mut q) = (0usize, 0u64, 0u64); while i < n { match *p.add(i) { b'\\' => i += 2, b'"' => { i += 1; q = q * 31 + col } _ => { i += 1; col += 1 } } } *r = col; *r.add(1) = q; });
bytes!(b_eq3, p, n, _out, r, { let (mut i, mut col, mut q) = (0usize, 0u64, 0u64); while i < n { match *p.add(i) { 1 => i += 3, 17 => { i += 1; q = q * 31 + col } 200 => { i += 2; q ^= i as u64 } _ => { i += 1; col += 1 } } } *r = col; *r.add(1) = q; });
bytes!(b_nib, p, n, _out, r, { let (mut i, mut col, mut q) = (0usize, 0u64, 0u64); while i < n { match *p.add(i) { b'\\' => i += 2, c @ (b'\t' | b'\n' | b'\r' | b'"') => { i += 1; q = q * 31 + col + c as u64 } _ => { i += 1; col += 1 } } } *r = col; *r.add(1) = q; });
bytes!(b_low, p, n, _out, r, { let (mut i, mut col, mut q) = (0usize, 0u64, 0u64); while i < n { match *p.add(i) { b'"' => i += 2, c @ (b'2' | b'B' | b'R') => { i += 1; q = q * 31 + col + c as u64 } _ => { i += 1; col += 1 } } } *r = col; *r.add(1) = q; });
bytes!(b_full, p, n, _out, r, { let (mut i, mut col, mut q) = (0usize, 0u64, 0u64); while i < n { match *p.add(i) { b'0'..=b'9' | 200 | 201 | 220 => { i += 1; col += 1 } c => { i += 2; q = q * 31 + col + c as u64 } } } *r = col; *r.add(1) = q; });
bytes!(b_space, p, n, _out, r, { let (mut i, mut words, mut q) = (0usize, 0u64, 0u64); while i < n { if *p.add(i) == b' ' { i += 1; words += 1; q = q * 7 + i as u64 } else { i += 1 } } *r = words; *r.add(1) = q; });
bytes!(b_rem, p, n, _out, r, { let (mut p, mut rem, mut col, mut q) = (p, n, 0u32, 1u64); while rem != 0 { if *p >= 0x80 && rem >= 2 { q = q * 3 + *p.add(1) as u64; p = p.add(2); rem -= 2 } else { p = p.add(1); rem -= 1; col = col.wrapping_add(3) } } *r = col as u64; *r.add(1) = q; });
static LONG: [u8; 256] = { let mut t = [1u8; 256]; let mut i = 0xc0; while i < 256 { t[i] = if i < 0xe0 { 2 } else if i < 0xf0 { 3 } else { 4 }; i += 1 } t };
bytes!(b_table, p, n, _out, r, { let (mut i, mut chars) = (0usize, 0u64); while i < n { i += LONG[*p.add(i) as usize] as usize; chars += 1 } *r = chars; *r.add(1) = i as u64; });
bytes!(b_copy, p, n, out, r, { let (mut i, mut k) = (0usize, 0usize); while i < n { let c = *p.add(i); if c == b'%' { i += 3; *out.add(k) = 0x5f } else { *out.add(k) = c; i += 1 } k += 1 } *r = k as u64; *r.add(1) = i as u64; });
bytes!(b_widen, p, n, out, r, { let (out, mut i, mut k) = (out as *mut u32, 0usize, 0usize); while i < n { let c = *p.add(i); if c == b'\\' { i += 2 } else { out.add(k).write_unaligned(c as u32); i += 1; k += 1 } } *r = k as u64; });

bytes!(b_flag, p, n, _out, r, { let (mut i, mut flag, mut q) = (0usize, 0u64, 0u64); while i < n { let c = *p.add(i); if c == b'\n' { flag = 1 } if c == b'\\' { i += 2; q = q * 5 + i as u64 } else { i += 1 } } *r = flag; *r.add(1) = q; });

// Loops that data can end, as in a parser that looks for the end of a token. Some bytes end it, some take the next ones along
bytes!(d_token, p, n, _out, r, { let (mut i, mut col, mut q) = (0usize, 0u64, 0u64); while i < n { match *p.add(i) { b' ' => break, b'%' => { i += 3; q = q * 31 + col } _ => { i += 1; col += 1 } } } *r = col; *r.add(1) = q; *r.add(2) = i as u64; });
bytes!(d_url, p, n, _out, r, { let (mut i, mut col, mut q) = (0usize, 0u64, 0u64); while i < n { match *p.add(i) { b'/' | b'?' => break, b'%' => { i += 3; q = q * 5 + i as u64 } _ => { i += 1; col += 1 } } } *r = col; *r.add(1) = q; *r.add(2) = i as u64; });
bytes!(d_ident, p, n, _out, r, { let (mut i, mut col) = (0usize, 0u64); while i < n { match *p.add(i) { b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'_' => { i += 1; col += 1 } b'\\' => { i += 2; col += 7 } _ => break } } *r = col; *r.add(1) = i as u64; });
bytes!(d_digits, p, n, _out, r, { let (mut i, mut gaps) = (0usize, 0u64); while i < n { match *p.add(i) { b'0'..=b'9' => i += 1, b'_' => { i += 2; gaps = gaps * 3 + i as u64 } _ => break } } *r = gaps; *r.add(1) = i as u64; });
bytes!(d_string, p, n, _out, r, { let (mut i, mut col, mut lines) = (0usize, 0u64, 0u64); while i < n { match *p.add(i) { b'"' => break, b'\\' => i += 4, b'\n' | b'\r' | b'\t' => { i += 1; lines = lines * 3 + col } _ => { i += 1; col += 1 } } } *r = col; *r.add(1) = lines; *r.add(2) = i as u64; });
bytes!(d_copy, p, n, out, r, { let (mut i, mut k) = (0usize, 0usize); while i < n { let c = *p.add(i); if c == b'"' { break } if c == b'%' { i += 3; *out.add(k) = 0x5f } else { *out.add(k) = c; i += 1 } k += 1 } *r = k as u64; *r.add(1) = i as u64; });
bytes!(d_widen, p, n, out, r, { let (out, mut i, mut k) = (out as *mut u32, 0usize, 0usize); while i < n { let c = *p.add(i); if c == b'"' { break } if c == b'\\' { i += 2 } else { out.add(k).write_unaligned(c as u32); i += 1; k += 1 } } *r = k as u64; *r.add(1) = i as u64; });

// Nothing to skip here, or nothing that may be skipped
bytes!(n_sum, p, n, _out, r, { let (mut i, mut sum) = (0usize, 0u64); while i < n { let c = *p.add(i); if c == b'\\' { i += 2 } else { i += 1 } sum = sum * 3 + c as u64 } *r = sum; });
bytes!(n_acc, p, n, _out, r, { let (mut i, mut sum) = (0usize, 0u64); while i < n { let c = *p.add(i); sum = sum.wrapping_add(c as u64); i += if c == b'\\' { 2 } else { 1 } } *r = sum; *r.add(1) = i as u64; });
bytes!(n_half, p, n, _out, r, { let (mut i, mut odd, mut even) = (0usize, 0u64, 0u64); while i < n { match *p.add(i) { b'[' | b'\\' => i += 2, c if c & 1 == 1 => { i += 1; odd += 1 } _ => { i += 1; even += 1 } } } *r = odd; *r.add(1) = even; });
bytes!(n_volatile, p, n, _out, r, { let (mut i, mut col) = (0usize, 0u64); while i < n { let c = core::ptr::read_volatile(p.add(i)); if c == b'\\' { i += 2 } else { i += 1; col += 1 } } *r = col; });
bytes!(n_zero, p, _n, _out, r, { let mut i = 0usize; while *p.add(i) != 0 { i += 1 } *r = i as u64; });
"""
# name -> (class, copy mode, the bytes that stop the search as Rust has them above, or None for those that UTF-8 takes along)
ASCII, ALL = frozenset(range(128)), frozenset(range(256))
WANTED = {
    "c_width": ("sign", "none", ASCII), "c_digits": ("range", "none", frozenset(b"0123456789")), "c_quotes": ("high", "none", ASCII - set(b'"\\')), "c_lines": ("high", "none", ASCII - set(b"\n")),
    "c_find": ("range", "none", frozenset(range(32, 128))), "c_decode": ("sign", "widen1to4", ASCII), "c_decode_lines": ("high", "widen1to4", ASCII - set(b"\n")),
    "b_eq1": ("eq1", "none", ALL - set(b"\\")), "b_eq2": ("eq2", "none", ALL - set(b'"\\')), "b_eq3": ("eq3", "none", ALL - {1, 17, 200}), "b_nib": ("nib", "none", ALL - set(b'\t\n\r"\\')),
    "b_low": ("low", "none", ALL - set(b'"2BR')), "b_full": ("full", "none", frozenset(b"0123456789") | {200, 201, 220}), "b_space": ("eq1", "none", ALL - {32}), "b_rem": ("sign", "none", ASCII),
    "b_table": ("range", "none", frozenset(range(0xc0))), "b_copy": ("eq1", "copy1", ALL - set(b"%")), "b_widen": ("eq1", "widen1to4", ALL - set(b"\\")), "b_flag": ("eq2", "none", ALL - set(b"\n\\")),
    "d_token": ("eq2", "none", ALL - set(b" %")), "d_url": ("eq3", "none", ALL - set(b"/?%")), "d_ident": ("high", "none", frozenset(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")),
    "d_digits": ("range", "none", frozenset(b"0123456789")), "d_string": ("nib", "none", ALL - set(b'"\\\n\r\t')), "d_copy": ("eq2", "copy1", ALL - set(b'"%')), "d_widen": ("eq2", "widen1to4", ALL - set(b'"\\')), "n_sum": None,
    "n_acc": None, "n_half": None, "n_volatile": None, "n_zero": None,
}
LOOPS = [k for k, v in WANTED.items() if v]
# The loops that data can end -> (a byte that does, a character that moves on by more than one byte and does not)
DATA = {"c_find": (b"\n", "\U0001f600".encode()), "d_token": (b" ", b"%%%"), "d_url": (b"?", b"%%%"), "d_ident": (b" ", b"\\\\"), "d_digits": (b" ", b"__"), "d_string": (b'"', b"\\xxx"), "d_copy": (b'"', b"%%%"), "d_widen": (b'"', b"\\\\")}
WORK = BASE / f"work-{os.getpid()}"


def fresh(name):
    d = WORK / name
    d.mkdir(parents=True)
    return d


def look(name, text, passes="default<O3>"):
    """A folder with contracts and survey of a module, both from the pass that a compilation runs"""
    d = fresh(name)
    (d / "in.ll").write_text(text)
    for x in ("contracts", "survey"):
        (d / x).mkdir()
    steps = [(passes, {"EVIS_CONTRACT_OUT": d / "contracts", "EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_FLAGS": "calls,undef,float,blocks", "EVIS_SURVEY": d / "survey"})]
    if passes == "alone":
        steps = [("evis-contract", {k: v for k, v in steps[0][1].items() if k != "EVIS_SURVEY"}), ("evis-survey", {"EVIS_SURVEY": d / "survey"})]
    for p, env in steps:
        opt(d / "in.ll", d / "seen.ll", p, env)
    return d


@once
def rust():
    """The Rust above as rustc hands it to LLVM. The processor is taken out of it, so that -mcpu decides."""
    d = fresh("rust")
    (d / "loops.rs").write_text(RUST)
    run(["rustc", "--edition=2021", "--crate-type=lib", "-Cpanic=abort", "-Ccodegen-units=1", "-Copt-level=3", "-Cno-prepopulate-passes", "--cap-lints=allow", "--emit=llvm-ir", d / "loops.rs", "-o", d / "raw.ll"])
    return re.sub(r' "target-cpu"="[^"]*"', "", (d / "raw.ll").read_text())


@once
def planned():
    """(folder, candidates, evidence, refusals) for the Rust above"""
    evis()
    d = look("loops", rust())
    return (d, *subset_scan.make(d / "contracts", d / "survey"))


def lowered(d, lines, passes="default<O3>", name="new", ok=True, sanitize=False):
    """(IR behind the passes, {function: (action, why)})"""
    subset_scan.write_plan(d / f"{name}.json", lines)
    log = d / f"{name}.log"
    opt(d / "in.ll", d / f"{name}.ll", passes, {"EVIS_PLAN": d / f"{name}.json", "EVIS_LOG": log}, ok, sanitize)
    said = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    return (d / f"{name}.ll").read_text(), {x["function"]: (x["action"], x["why"]) for x in said if x.get("kind") == subset_scan.KIND}


def library(d, name, text=None, more=()):
    if text is not None:
        (d / f"{name}.ll").write_text(text)
    out = name + "-aligned" * bool(more)
    llvm("llc", "-O3", f"-mcpu={CPU}", "-relocation-model=pic", "-filetype=obj", *more, d / f"{name}.ll", "-o", d / f"{out}.o")
    run(["cc", "-shared", d / f"{out}.o", "-o", d / f"{out}.so"])
    return ctypes.CDLL(str(d / f"{out}.so"))


@once
def built():
    """(folder, the loops as they are, the loops with a search in front, IR, what the plugin said)"""
    d, found, *_ = planned()
    llvm("opt", "-passes=default<O3>", f"-mcpu={CPU}", d / "in.ll", "-S", "-o", d / "old.ll")
    text, said = lowered(d, subset_scan.entries(found))
    return d, library(d, "old"), library(d, "new"), text, said


@once
def peeled(count):
    """(library, IR) with the loops that data can end, and `count` turns in front of the search whatever the planner wants"""
    d, found, *_ = planned()
    built()
    lines = [{**e, "params": {**e["params"], "peel": count}} for e in subset_scan.entries(found) if e["function"] in DATA]
    text, said = lowered(d, lines, name=f"peel{count}")
    if said != {k: ("lowered", "") for k in DATA}:
        raise AssertionError(said)
    return library(d, f"peel{count}"), text


# -- running them -----------------------------------------------------------------------------------------------------------------------

LENGTHS = (0, 1, 7, 15, 16, 31, 32, 33, 63, 64, 129, 4097)
PAGE = mmap.PAGESIZE


class Arena:
    """Memory with a page behind it that nobody may touch: an access past the end stops the test"""

    def __init__(self, pages):
        self.map = mmap.mmap(-1, (pages + 1) * PAGE)
        self.at, self.size = ctypes.addressof(ctypes.c_char.from_buffer(self.map)), pages * PAGE
        self.end = self.at + self.size
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        if libc.mprotect(self.end, PAGE, 0):
            raise OSError(ctypes.get_errno(), "mprotect")

    def clear(self, last):
        ctypes.memset(self.end - last, 0xA5, last)


def pieces(name):
    """(what the search skips, one character each; what it stops at)"""
    _, _, idle = WANTED[name]
    if name[0] == "c":
        return [bytes([x]) for x in sorted(idle)], [bytes([x]) for x in sorted(ASCII - idle)] + [c.encode() for c in "\u00e9\u07ff\u20ac\uffff\U0001f600\u0e01"]
    return [bytes([x]) for x in sorted(idle)], [bytes([x]) for x in sorted(ALL - idle)]


def some(name, n, rate, rng):
    """n bytes, about `rate` of the characters are such that the search stops"""
    go, stop = pieces(name)
    out = b""
    while len(out) < n:
        x = rng.choice(stop if rng.random() < rate else go)
        out += x if len(out) + len(x) <= n else rng.choice(go)
    return out


def wide(name, n, first, rng):
    """n bytes: `first` characters of more than one byte, and then nothing but idle bytes. Whoever takes a turn for one byte thinks that there are more left than there are."""
    go, big = pieces(name)[0], DATA[name][1]
    head = big * min(first, n // len(big))
    return head + b"".join(rng.choice(go) for _ in range(n - len(head)))


def token(name, k, n, rng):
    """n bytes of which the loop looks at the first k and at the one behind them"""
    go = pieces(name)[0]
    return b"".join(rng.choice(go) for _ in range(k)) + DATA[name][0] + b"".join(rng.choice(go) for _ in range(n - k - 1))


def stopped(name, n, k, rng):
    """n bytes, and the first that is not idle at k"""
    go, stop = pieces(name)
    x = rng.choice([s for s in stop if k + len(s) <= n] or go)
    return b"".join(rng.choice(go) for _ in range(k)) + x + b"".join(rng.choice(go) for _ in range(n - k - len(x)))


class Same:
    """Calls a loop in both libraries, with the text in front of the forbidden page and the output in front of another, and compares all that they leave behind"""

    def __init__(self, old, new):
        self.libs, self.src, self.dst, self.count = (old, new), Arena(6), Arena(6), 0
        self.result = (ctypes.c_uint64 * 4)()

    def call(self, name, text, to=None):
        n, width = len(text), 4 if WANTED[name] and WANTED[name][1] == "widen1to4" else 1
        at, last = self.src.end - n, min(self.src.size, width * n + 96)
        out, seen = self.dst.end - width * n if to is None else self.src.end - to, []
        for lib in self.libs:
            self.src.clear(max(last, to or 0)), self.dst.clear(last)
            ctypes.memmove(at, text, n)
            ctypes.memset(self.result, 0x5A, 32)
            f = getattr(lib, name)
            f.argtypes, f.restype = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p], None
            f(at, n, out, ctypes.addressof(self.result))
            seen.append((bytes(self.result), ctypes.string_at(self.src.end - max(last, to or 0), max(last, to or 0)), ctypes.string_at(self.dst.end - last, last)))
        self.count += 1
        if seen[0] != seen[1]:
            raise AssertionError(f"{name}: {n} bytes, output {to}: {text[:80]!r}: {[list(memoryview(s[0]).cast('Q')) for s in seen]}")


# -- the tests ------------------------------------------------------------------------------------------------------------------------------

class Build(unittest.TestCase):
    def test_no_warnings(self):
        """-Wall -Wextra -Werror for the file alone and for all of them"""
        flags = (PLUGIN / "build_evis.sh").read_text()
        for x in ("-Wall", "-Wextra", "-Werror"):
            self.assertIn(x, flags)
        r = run(["bash", PLUGIN / "build_evis.sh", "--compile-only", PLUGIN / "evis/evis_seq_subset_scan.cpp"], {"RUSTUP_TOOLCHAIN": os.environ.get("RUSTUP_TOOLCHAIN", "")})
        self.assertNotIn("warning", r.stderr)
        self.assertTrue(evis().is_file())

    def test_no_byte_is_special(self):
        """Neither the plugin nor the planner knows a character"""
        for f in (PLUGIN / "evis/evis_seq_subset_scan.cpp", TOOLS / "pare_opt_parsers/subset_scan.py"):
            code = "\n".join(re.sub(r"(//|# ).*", "", x) for x in f.read_text().splitlines())
            self.assertNotRegex(code, r"0x20\b|' '|0xc3|TEXT\b|words\(")


class Selector(unittest.TestCase):
    def test_every_kind_of_set(self):
        rng, seen = random.Random(1), collections.Counter()
        for i in range(6000):
            a, n = rng.randrange(256), rng.randrange(1, 256)
            s = [lambda: {x for x in range(256) if rng.random() < .5}, lambda: {(a + j) % 256 for j in range(n)}, lambda: ALL - set(rng.sample(range(256), rng.randrange(1, 9))),
                 lambda: ALL - set(rng.sample(range(128), rng.randrange(1, 9))), lambda: set(rng.sample(range(128), rng.randrange(1, 128))), lambda: ASCII][i % 6]()
            name, rows = subset_scan.choose(s)
            self.assertEqual(kernels.skipped(name, rows), frozenset(s))
            better = subset_scan.ORDER[:subset_scan.ORDER.index(name)]
            self.assertFalse([x for x in better if subset_scan.rows_for(x, s) is not None])
            seen[name] += 1
        self.assertEqual(set(seen), set(subset_scan.ORDER))

    def test_any_byte_may_be_the_one(self):
        """The class depends on how many bytes there are and where they lie, not on which ones: a space is no more than any other"""
        for x in range(256):
            self.assertEqual(subset_scan.choose(ALL - {x}), ("eq1", [bytes([x]) * 16]))
            self.assertEqual(subset_scan.choose({x})[0], "range")

    def test_nothing_and_everything(self):
        for s in (set(), ALL):
            with self.assertRaises(ValueError):
                subset_scan.choose(s)

    def test_both_solvers_agree_with_the_tables(self):
        rng = random.Random(2)
        for name, idle in {k: v[2] for k, v in WANTED.items() if v}.items():
            cls, rows = subset_scan.choose(idle)
            with self.subTest(loop=name):
                self.assertEqual(proofs.answers(proofs.tables(cls, rows, idle)), PROVED)
                x = rng.randrange(256)  # one byte more or fewer in the set
                self.assertEqual(proofs.answers([("t", next(iter(proofs.tables(cls, rows, idle ^ {x})))[1])]), REFUTED)


class Kernels(unittest.TestCase):
    """SD-3: machine code"""

    def test_searches(self):
        for name in LOOPS:
            cls, _, idle = WANTED[name]
            got, rows = subset_scan.choose(idle)
            self.assertEqual(got, cls)
            with self.subTest(loop=name):
                done = proofs.ensure([("scan", cls), ("search", (cls, tuple(r.hex() for r in rows)))])
                self.assertTrue(all(r["proved"] and r["queries"] >= 28 for r in done.values()))

    def test_the_kernel_that_widens(self):
        name, codes = proofs.compiled(evis())
        self.assertRegex(name, r"^evis_seq_widen1to4_[0-9a-f]{16}$")
        for how, code in codes.items():
            with self.subTest(how=how):
                self.assertEqual(proofs.answers(proofs.Widen(code).run()), PROVED)
                self.assertEqual(proofs.answers(proofs.widen_each(code)), PROVED)

    def test_the_processor_and_the_model(self):
        r = proofs.against_cpu(100)
        self.assertEqual(r["mismatches"], [])
        agreed, refused = proofs.against_model()
        self.assertEqual({k: v for k, v in agreed.items() if v}, {})
        self.assertTrue(agreed and all(refused.values()))

    def test_mutant_3_one_bit_of_a_nibble_table(self):
        """SD-5 (3): any one bit of any row, and both solvers have a byte for which it matters"""
        rng = random.Random(3)
        for loop, which in (("c_quotes", 0), ("b_low", 0), ("b_full", 0), ("b_full", 4), ("b_nib", 0)):
            cls, _, idle = WANTED[loop]
            rows = subset_scan.choose(idle)[1]
            for _ in range(3):
                x, bit = rng.randrange(16), rng.randrange(8)
                if cls in ("low", "high") and rows[1][bit] == 0:
                    continue
                bad = [bytearray(r) for r in rows]
                bad[which][x] ^= 1 << bit
                bad = [bytes(r) for r in bad]
                if kernels.skipped(cls, bad) == idle:  # a place that no byte looks at
                    continue
                with self.subTest(loop=loop, place=x, bit=bit):
                    self.assertEqual(proofs.answers([("t", next(iter(proofs.tables(cls, bad, idle)))[1])]), REFUTED)

    WRONG = [("reads one byte behind the source", "c4e27d314416f8", "c4e27d314416f9", "load inside"), ("writes one number behind the target", "c5fe7f4497e0", "c5fe7f4497e4", "store inside"),
             ("goes on for one block too long", "488d42f8", "488d4200", "invariant")]

    def test_mutant_4_a_kernel_that_goes_too_far(self):
        """SD-5 (4): both solvers refuse it, and with a forbidden page behind the data it dies, where the right one does not"""
        code = proofs.compiled(evis())[1]["O3"]
        self.assertEqual(self.kernel_dies(code), 0)
        for what, old, new, claim in self.WRONG:
            old, new = bytes.fromhex(old), bytes.fromhex(new)
            self.assertEqual(code.count(old), 1, what)
            bad = code.replace(old, new)
            with self.subTest(what=what):
                hit = [q for q in proofs.Widen(bad).run() if claim in q[0] and proofs.answers([q]) == REFUTED]
                self.assertTrue(hit)
                self.assertEqual(self.kernel_dies(bad), -signal.SIGSEGV)
                self.assertFalse(proofs.solver.conclude("wrong", lambda: list(proofs.widen_each(bad)), {}).verified)

    def kernel_dies(self, code):
        """How a process ends that runs this kernel on data in front of forbidden pages, for k = 4 .. 129"""
        pid = os.fork()
        if not pid:
            try:
                signal.signal(signal.SIGSEGV, signal.SIG_DFL)
                text = mmap.mmap(-1, PAGE, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
                text.write(code)
                f = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64)(ctypes.addressof(ctypes.c_char.from_buffer(text)))
                src, dst = Arena(1), Arena(1)
                for k in range(4, 130):
                    data = bytes((7 * i + k) % 256 for i in range(k))
                    ctypes.memmove(src.end - k, data, k)
                    f(dst.end - 4 * k, src.end - k, k)
                    if ctypes.string_at(dst.end - 4 * k, 4 * k) != b"".join(bytes([x, 0, 0, 0]) for x in data):
                        os._exit(3)
                os._exit(0)
            except BaseException:
                os._exit(4)
        return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])

    def test_wrong_searches(self):
        """The function around a search: a register that is not given back, and a row that is not where the code looks"""
        rows = tuple(subset_scan.choose(WANTED["b_nib"][2])[1])
        code, _ = proofs.search_code("nib", rows)
        self.assertEqual(proofs.answers(proofs.Search("nib", rows, code).run()), PROVED)
        swapped = code.replace(bytes.fromhex("5a59"), bytes.fromhex("595a"))  # pop rcx, pop rdx
        self.assertNotEqual(swapped, code)
        bad = [q for q in proofs.Search("nib", rows, swapped).run() if "gives back" in q[0]]
        self.assertIn(REFUTED, [proofs.answers([q]) for q in bad])
        other = code.replace(rows[0], bytes(16))
        with self.assertRaises(solver.Reject):
            proofs.Search("nib", rows, other).run()


class Turns(unittest.TestCase):
    """SD-1: what the contract of layer 1 says about one turn"""

    def turn(self, name, **change):
        d, found, *_ = planned()
        jobs, _ = subset_scan.gather(d / "contracts", d / "survey", lambda c: c["metadata"]["function"] == name)
        (c, row, _), = jobs
        return proofs.Turn(regions.RegionContract(lean(c)).settled().contract, {**row, **change})

    def test_all_are_proved(self):
        _, found, evidence, refused = planned()
        self.assertEqual({c.function: (c.params["class"], c.params["copy"], members(c.params["set"])) for c in found}, {k: v for k, v in WANTED.items() if v}, refused)
        for c in found:
            x = evidence[c.proof_id]
            self.assertGreaterEqual(x["turn"]["goals"], 8)
            self.assertTrue(all(p["proved"] for p in x["proofs"]))

    def test_addresses_that_move_by_more_than_one(self):
        """Those are the loops that seq_scan leaves alone. Layer 1 calls the way of their address `monotonic_cursor`."""
        for name in ("c_width", "c_decode", "b_eq1", "b_table"):
            kinds = {r["kind"] for r in self.turn(name).c["footprint"]["ranges"]}
            self.assertIn("monotonic_cursor", kinds, name)

    def test_the_premises_can_be_met(self):
        """Not vacuous: for each loop there is a turn on a byte of the set, and with a contradiction in the premises that would show"""
        for name in LOOPS:
            t = self.turn(name)
            self.assertTrue(t.possible(), name)
        t.v.hyps = [*t.v.hyps, t.b.const(1, 0)]
        self.assertFalse(t.possible())

    def grown(self, name, *more):
        return proofs.packed(WANTED[name][2] | set(more))

    def test_mutant_1_a_stop_byte_in_the_set(self):
        """SD-5 (1): both solvers have a turn that does something else"""
        for name, x in (("c_width", 0x80), ("c_width", 0xf0), ("c_decode", 0x80), ("c_find", 0x1f), ("b_eq2", 0x5c), ("b_table", 0xc0), ("c_decode_lines", 0xc3), ("b_full", 0x41)):
            with self.subTest(loop=name, byte=x):
                t = self.turn(name, set=self.grown(name, x))
                self.assertTrue(t.refuted())
                with self.assertRaises(No):
                    t.prove()

    def test_mutant_2_a_counter_that_somebody_forgot(self):
        """SD-5 (2): a turn on 0x0a changes one more value, and the set has it all the same"""
        self.assertTrue(any("moves by a constant" in x for x in self.turn("c_lines", set=self.grown("c_lines", 10)).refuted()))
        self.assertTrue(any("moves by a constant" in x for x in self.turn("c_decode_lines", set=self.grown("c_decode_lines", 10)).refuted()))
        d, *_ = planned()
        rows = [json.loads(x) for x in (d / "survey/subset_scan.jsonl").read_text().splitlines()]
        row, = [x for x in rows if x["function"] == "b_flag"]
        self.assertNotIn(10, members(row["set"]))
        with_flag = self.turn("b_flag", set=proofs.packed(members(row["set"]) | {10}))
        self.assertTrue(any("moves by a constant" in x for x in with_flag.refuted()))

    def test_other_wrong_claims(self):
        moves = self.turn("c_width").row["moves"]
        self.assertTrue(self.turn("c_width", moves=[str(int(x) + 1) for x in moves]).refuted())
        self.assertTrue(self.turn("b_rem", moves=["1"] * len(self.turn("b_rem").row["moves"])).refuted())
        with self.assertRaises(No):
            self.turn("c_decode", copy_mode="copy1").prove()
        with self.assertRaises(No):
            self.turn("c_decode", copy_mode="none", copies="").prove()


class Rest(unittest.TestCase):
    """SD-2 and SD-4: areas, turns, poison, and what the arbiter thinks of it"""

    def test_areas(self):
        for mode in ("widen1to4", "copy1"):
            self.assertEqual(proofs.answers(proofs.apart(mode)), PROVED)
            self.assertIn("sat", proofs.answers([list(proofs.apart(mode, test=False))[-1]]))
            self.assertEqual(proofs.answers([list(proofs.apart(mode, test=False))[-1]]), REFUTED)
        self.assertEqual(proofs.answers([q for q in proofs.apart("widen1to4", fits=False) if "wrap" in q[0]]), REFUTED)

    def test_lengths(self):
        self.assertEqual(proofs.answers(proofs.length(widths=(8, 16))), PROVED)
        self.assertEqual({proofs.answers([q]) for q in proofs.length(widths=(8,), off=1)}, {REFUTED})

    def test_moves_without_flags(self):
        self.assertEqual(proofs.answers(proofs.moves()), PROVED)
        self.assertEqual({proofs.answers([q]) for q in proofs.moves(flags=True)}, {REFUTED})

    HAND = """define i64 @hand(ptr ATTR %p, i64 ATTR %n, i32 ATTR %start) #0 {
entry:
  %some = icmp ne i64 %n, 0
  br i1 %some, label %loop, label %end
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %latch ]
  %col = phi i32 [ %start, %entry ], [ %newcol, %latch ]
  %at = getelementptr inbounds i8, ptr %p, i64 %i
  %b = load i8, ptr %at, align 1
  %esc = icmp eq i8 %b, 92
  br i1 %esc, label %skip, label %one
skip:
  %two = add nuw i64 %i, 2
  %twice = mul i32 %col, 3
  br label %latch
one:
  %plus = add nuw i64 %i, 1
  %inc = add nsw i32 %col, 1
  br label %latch
latch:
  %next = phi i64 [ %two, %skip ], [ %plus, %one ]
  %newcol = phi i32 [ %twice, %skip ], [ %inc, %one ]
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %end
end:
  %r = phi i32 [ %start, %entry ], [ %newcol, %latch ]
  %x = zext i32 %r to i64
  ret i64 %x
}
attributes #0 = { nounwind "target-cpu"="x86-64-v3" }
"""
    HEAD = 'target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"\ntarget triple = "x86_64-unknown-linux-gnu"\n'

    def test_poison(self):
        """What may be undef is asked for by the gate and frozen in front of the loop, and nothing that is added can make poison"""
        for attr in ("noundef", ""):
            d = look(f"hand-{attr}", self.HEAD + self.HAND.replace("ATTR ", attr + " " * bool(attr)), "alone")
            found, evidence, refused = subset_scan.make(d / "contracts", d / "survey")
            self.assertEqual(len(found), 1, refused)
            needs = evidence[found[0].proof_id]["turn"]["noundef"]
            self.assertTrue(any("frozen" in by for _, by in needs), needs)  # `add nsw` may have made poison of %col, whatever came in
            text, said = lowered(d, subset_scan.entries(found), "evis-lower")
            self.assertEqual(said, {"hand": ("lowered", "")})
            before = set(re.sub(r"%[\w.]+", "%", x).strip() for x in (d / "in.ll").read_text().splitlines())
            added = [x for x in text.splitlines() if re.sub(r"%[\w.]+", "%", x).strip() not in before and re.match(r"\s+%", x)]
            self.assertGreater(len(added), 8)
            self.assertFalse([x for x in added if re.search(r"\b(nuw|nsw|inbounds|nusw|disjoint|exact)\b", x)])
            if not attr:
                self.assertRegex(text, r"freeze i64 %n")
                self.assertRegex(text, r"freeze ptr %p")

    def test_the_gate_says_no(self):
        """A contract with something in it that the gate refuses, or asks for in a way that this rewrite does not give, is not planned"""
        d = look("hand-gate", self.HEAD + self.HAND.replace("ATTR ", ""), "alone")
        (c, _, _), = subset_scan.gather(d / "contracts", d / "survey")[0]
        self.assertTrue(proofs.poison(c))
        judge = proofs.noundef_gate.judge
        Need, Ruling = collections.namedtuple("Need", "kind nodes text"), collections.namedtuple("Ruling", "refused requires ok")
        try:
            for r in (Ruling(["no"], [], False), Ruling([], [Need("disjoint", [0], "x")], False), Ruling([], [Need("index", [0], "x")], False)):
                proofs.noundef_gate.judge = lambda c, claim=None, r=r: r
                with self.assertRaises(No):
                    proofs.poison(c)
        finally:
            proofs.noundef_gate.judge = judge

    def test_the_arbiter(self):
        """Takes all but one: `b_full` skips 13 bytes, and with a test as long as that one 64 are wanted"""
        _, found, *_ = planned()
        said = {d.candidate.function: d for d in arbiter.arbitrate(found).decisions}
        self.assertEqual({k for k, d in said.items() if d.verdict != "accepted"}, {"b_full"}, {k: [g for g in d.gates if not g.passed] for k, d in said.items()})
        self.assertEqual([g.name for g in said["b_full"].gates if not g.passed], ["short_runs"])
        # and the plan that it writes, with its own idea of `min`, is one that the plugin takes
        plan, _ = arbiter.make_plan(arbiter.arbitrate(found), "0" * 64, kernels.evis_digest())
        self.assertEqual(plan_schema.verify_plan(plan), (True, []))
        d = planned()[0]
        _, log = lowered(d, [{k: v for k, v in e.items() if k != "sha256"} for e in plan["stage2_lowering"]], name="arbiter")
        self.assertEqual(log, {k: ("lowered", "") for k in LOOPS if k != "b_full"})

    def test_the_arbiter_wants_copies_where_data_ends_the_loop(self):
        """A loop that only a counter ends has none and needs none. One that data can end is refused without them, whatever else is good about it."""
        _, found, *_ = planned()
        self.assertEqual({c.function for c in found if c.loop.data_dependent_exit}, set(DATA))
        for c in found:
            data = c.function in DATA
            self.assertEqual((c.cost.peel_turns, c.params["peel"], c.cost.short_exit_uops), (9, 9, 0) if data else (0, 0, 2), c.function)
            if data:
                for peel, short, want in ((0, 2, ["short_runs"]), (0, 0, ["short_runs"]), (3, 0, ["short_runs"]), (4, 0, [])):
                    x = dataclasses.replace(c, params={**c.params, "peel": peel}, cost=dataclasses.replace(c.cost, peel_turns=peel, short_exit_uops=short))
                    self.assertEqual([g.name for g in arbiter.gates(x) if not g.passed], want, (c.function, peel, short))

    def test_how_many_copies(self):
        row = {"leaves": 1, "copyable": True, "size": 20, "goes_on": True}
        self.assertEqual([subset_scan.turns_in_front({**row, "size": n}) for n in (1, 96, 97, 4096)], [9, 9, 0, 0])
        self.assertEqual(subset_scan.turns_in_front({**row, "leaves": 0}), 0)
        self.assertEqual(subset_scan.turns_in_front({**row, "copyable": False}), 0)
        # A search that comes once has more of them, unless they are more code than the arbiter allows. Then it is as before
        self.assertEqual(subset_scan.INLINE, arbiter.COPIES_MAX)
        self.assertEqual([subset_scan.turns_in_front({**row, "goes_on": False, "size": n}) for n in (1, 20, 30, 40, 96, 97)], [16, 16, 16, 9, 9, 0])

    def test_how_many_turns_between_two_searches(self):
        """As many as the arbiter asks of a search with a credit, if the loop goes on behind a byte that stops the search, and if all copies together are not too much code"""
        row = {"leaves": 0, "copyable": True, "size": 20, "goes_on": True}
        self.assertEqual(subset_scan.AGAIN, arbiter.AGAIN_MIN_BACKOFF)
        for mode, n in (("none", 1), ("copy1", 1), ("widen1to4", 0)):
            self.assertEqual(subset_scan.turns_between(row, mode, 0), n)
        for other in ({"goes_on": False}, {"copyable": False}, {"size": 97}):
            self.assertEqual(subset_scan.turns_between({**row, **other}, "none", 0), 0)
        self.assertEqual([subset_scan.turns_between({**row, "size": n}, "none", peel) for n, peel in ((53, 9), (54, 9), (96, 0), (97, 0))], [1, 0, 1, 0])
        for size, peel in ((53, 9), (96, 0)):
            cost = subset_scan.price("eq1", [b""], "none", 4.0, 16, peel, 1, size, 1)
            self.assertLessEqual(cost.code_size_bytes, arbiter.COPIES_MAX)
            self.assertGreater(cost.code_size_bytes, subset_scan.price("eq1", [b""], "none", 4.0, 16, peel, 1, size).code_size_bytes)

    def test_who_comes_back(self):
        """Behind some byte outside the set each of these loops may go on, and the plan says so. Not where the copy widens."""
        d, found, *_ = planned()
        rows = {(x["function"], x["header"]): x for x in map(json.loads, (d / "survey/subset_scan.jsonl").read_text().splitlines())}
        for c in found:
            row = rows[c.function, c.header_block]
            self.assertTrue(row["goes_on"], c.function)
            again = subset_scan.turns_between(row, c.params["copy"], c.params["peel"])
            self.assertEqual({k: c.params.get(k) for k in ("again", *subset_scan.CREDIT)}, {"again": subset_scan.AGAIN, **subset_scan.CREDIT} if again else dict.fromkeys(("again", *subset_scan.CREDIT)), c.function)
        back = {c.function for c in found if "again" in c.params}
        self.assertGreaterEqual(back, {"b_eq1", "b_eq2", "b_copy", "b_space", "d_token"})
        self.assertFalse(back & {k for k, v in WANTED.items() if v and v[1] == "widen1to4"})
        print(f"{len(back)} of {len(found)} come back", end=" ", flush=True)


class Loops(unittest.TestCase):
    """Compiled loops against the same loops without a search"""

    def test_1_all_are_lowered(self):
        said = built()[4]
        self.assertEqual(said, {k: ("lowered", "") for k in LOOPS})

    def test_2_same_results(self):
        _, old, new, *_ = built()
        same, rng = Same(old, new), random.Random(4)
        for name in LOOPS:
            for n in LENGTHS:
                for rate in (0, 1, .5, .1, .02, .02):
                    same.call(name, some(name, n, rate, rng))
        print(f"{same.count} calls", end=" ", flush=True)

    def test_3_forbidden_pages(self):
        """src + n and dst + 4 n are where the forbidden pages begin, for n = 1 .. 129 and a first stop at each of these places"""
        _, old, new, *_ = built()
        same, rng = Same(old, new), random.Random(5)
        for name in LOOPS:
            for n in range(1, 130):
                for k in {x for x in (0, 1, 15, 31, 32, 33, n - 1) if x < n}:
                    same.call(name, stopped(name, n, k, rng))
                same.call(name, some(name, n, 0, rng))
        print(f"{same.count} calls", end=" ", flush=True)

    def test_3b_loops_that_data_ends(self):
        """With 0, 1, 4, 8, 9 and 16 turns in front, all of them with the end of the text at a forbidden page: the byte that ends the loop at every place around the copies and around the
        first block of the search, copies that move on by two to four bytes each, and texts that end within the copies"""
        old, count = built()[1], 0
        for peel in (0, 1, 4, 8, 9, 16):
            same, rng = Same(old, peeled(peel)[0]), random.Random(100 + peel)
            for name in DATA:
                for n in (*range(0, 80), 95, 96, 97, 128, 129, 1000):
                    for first in {0, 1, peel - 1, peel, peel + 1} - {-1}:
                        same.call(name, wide(name, n, first, rng))
                    for k in {0, 1, 2, 3, peel - 1, peel, peel + 1, peel + 15, peel + 16, peel + 31, peel + 32, peel + 33, n - 1}:
                        if 0 <= k < n:
                            same.call(name, token(name, k, n, rng))
                    for rate in (.5, .1, .02):
                        same.call(name, some(name, n, rate, rng))
            count += same.count
        print(f"{count} calls", end=" ", flush=True)

    def test_4_areas_that_overlap(self):
        """The output begins anywhere in, in front of or behind the text"""
        _, old, new, *_ = built()
        same, rng = Same(old, new), random.Random(6)
        for name in ("b_copy", "b_widen", "d_copy", "d_widen"):
            for n in (16, 33, 64, 129, 300):
                width = 4 if name.endswith("widen") else 1
                for gap in (0, 1, 3, 4, 7, 8, 31, 32, 33, 64, n - 1, n, n + 1, *(-x for x in (1, 4, 8, 31, 32, 33, 64, n, 4 * n - 1, 4 * n, 4 * n + 1))):
                    to = n - gap  # bytes from the output to the end of the memory
                    if to < width * n:  # it would end in the forbidden page: move both to the front
                        text = some(name, n, .01, rng)
                        self.inside(same, name, text, gap, width)
                        continue
                    for rate in (0, .01, .1):
                        same.call(name, some(name, n, rate, rng), to)
        print(f"{same.count} calls", end=" ", flush=True)

    def inside(self, same, name, text, gap, width):
        n, seen = len(text), []
        for lib in same.libs:
            same.src.clear(same.src.size)
            at = same.src.at + PAGE
            ctypes.memmove(at, text, n)
            f = getattr(lib, name)
            f.argtypes, f.restype = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p], None
            f(at, n, at + gap, ctypes.addressof(same.result))
            seen.append((bytes(same.result), ctypes.string_at(same.src.at, same.src.size)))
        same.count += 1
        self.assertEqual(seen[0], seen[1], (name, n, gap))

    def test_5_the_search_runs(self):
        """Exactly when enough turns are left: a counter in front of each call of a cold part"""
        d, _, _, text, _ = built()
        out, n = [], 0
        for line in text.splitlines():
            if re.search(r"call .*@\w+\.evis\.subset_scan\(", line):
                out += [f"  %runs{n} = load i64, ptr @runs", f"  %more.runs{n} = add i64 %runs{n}, 1", f"  store i64 %more.runs{n}, ptr @runs"]
                n += 1
            out.append(line)
        self.assertEqual(n, len(LOOPS))
        lib = library(d, "counted", "\n".join(out) + "\n@runs = global i64 0\n")
        runs, src, dst, r, rng = ctypes.c_uint64.in_dll(lib, "runs"), Arena(1), Arena(1), (ctypes.c_uint64 * 4)(), random.Random(7)
        for c in planned()[1]:
            least, f = c.params["min"] + c.params["peel"], getattr(lib, c.function)  # of an idle text, a copy takes one byte
            f.argtypes, f.restype = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p], None
            first = None
            for n in range(1, 80):
                t, runs.value = some(c.function, n, 0, rng), 0
                ctypes.memmove(src.end - n, t, n)
                f(src.end - n, n, dst.end - 4 * n, ctypes.addressof(r))
                self.assertLessEqual(runs.value, 1)
                if runs.value and first is None:
                    first = n
                self.assertEqual(bool(runs.value), first is not None)
            self.assertIn(first, (least, least + 1), c.function)


DATA_ENDS = "%stop = icmp eq i8 %b, 10"


class Refused(unittest.TestCase):
    def test_loops_that_are_left_alone(self):
        _, found, _, _ = planned()
        rows = {x["function"] for x in map(json.loads, (planned()[0] / "survey/subset_scan.jsonl").read_text().splitlines())}
        self.assertFalse(rows & {"n_sum", "n_volatile", "n_zero"})
        self.assertFalse({c.function for c in found} & {k for k, v in WANTED.items() if not v})
        ties = {x["function"]: (x["bytes"], x["second"]) for x in map(json.loads, (planned()[0] / "survey/subset_scan.jsonl").read_text().splitlines()) if x["function"] in ("n_acc", "n_half")}
        self.assertEqual(ties, {"n_acc": (1, 1), "n_half": (127, 127)})

    def test_plans_that_say_something_else(self):
        """The plugin looks at the loop itself, whatever the plan says and however well it is sealed"""
        d, found, *_ = planned()
        lines = {c.function: e for c, e in zip(found, subset_scan.entries(found))}

        def said(name, **params):
            e = json.loads(json.dumps(lines[name]))
            e["params"] = {k: v for k, v in {**e["params"], **params}.items() if v is not None}
            text, log = lowered(d, [e], name=f"wrong-{name}-{len(list(d.glob('wrong*.json')))}")
            self.assertNotIn(".evis.subset_scan", text)
            self.assertNotIn("@evis_seq_widen1to4", text)
            (action, why), = log.values()
            self.assertEqual(action, "skipped")
            return why
        more = lambda name, x: proofs.packed(WANTED[name][2] | {x})  # noqa: E731
        self.assertIn("another set of bytes", said("c_width", set=more("c_width", 0x80)))
        self.assertIn("another set of bytes", said("b_eq1", set=more("b_eq1", 0x5c)[:-2] + "7f"))
        cls, rows = subset_scan.choose(WANTED["c_lines"][2] | {10})
        self.assertIn("tables are for another set", said("c_lines", **{"class": cls, "tables": [r.hex() for r in rows]}))
        nib = [bytearray(r) for r in subset_scan.choose(WANTED["b_nib"][2])[1]]
        nib[0][9] ^= 1
        self.assertIn("tables are for another set", said("b_nib", tables=[bytes(r).hex() for r in nib]))
        self.assertIn("no such class", said("c_width", **{"class": "signs"}))
        self.assertIn("no such class", said("b_low", tables=lines["b_low"]["params"]["tables"][:3]))
        self.assertIn("not 16 bytes", said("b_low", tables=["00"]))
        self.assertIn("copies in another way", said("c_decode", copy="none"))
        self.assertIn("copies in another way", said("c_width", copy="copy1"))
        self.assertIn("another kernel that widens", said("c_decode", widen="evis_seq_widen1to4_0000000000000000"))
        self.assertRaises(plan_schema.PlanError, said, "c_decode", widen=None)
        for peel in (-1, 65, 1 << 40):
            self.assertIn("no such number of turns", said("d_token", peel=peel))
            self.assertIn("no such number of turns", said("d_widen", peel=peel))
        self.assertIn("too long to be copied", said("d_widen", peel=64))

    CALL = "  %b = load i8, ptr %at, align 1\n"

    def hand(self, name, text):
        """(folder, plan, rows of the survey, their fingerprint). The plan is the one for the loop without a call, with the fingerprint of this one: layer 1 has no contract for
        calls of strange functions, so the planner would leave the loop alone, and here the question is what the plugin does."""
        d = look(name, Rest.HEAD + text, "alone")
        rows = [json.loads(x) for x in (d / "survey/subset_scan.jsonl").read_text().splitlines()] if (d / "survey/subset_scan.jsonl").exists() else []
        (_, ir), = subset_scan.places(d / "survey")
        return d, [{**e, "ir_sha256": ir} for e in self.plain(DATA_ENDS in text)], rows

    @functools.lru_cache(None)
    def plain(self, data):
        d = look(f"no-call-{data}", Rest.HEAD + (self.stops(self.HAND) if data else self.HAND), "alone")
        found, _, refused = subset_scan.make(d / "contracts", d / "survey")
        self.assertEqual(len(found), 1, refused)
        self.assertEqual((found[0].params["peel"], found[0].loop.data_dependent_exit), (9, True) if data else (0, False))
        return subset_scan.entries(found)

    HAND = Rest.HAND.replace("ATTR", "noundef")

    def stops(self, text):
        """The same loop, and a line feed ends it"""
        text = text.replace("br i1 %esc, label %skip, label %one", DATA_ENDS + "\n  br i1 %stop, label %end, label %go\ngo:\n  br i1 %esc, label %skip, label %one")
        return text.replace("[ %newcol, %latch ]\n  %x", "[ %newcol, %latch ], [ %col, %loop ]\n  %x")

    def calls(self, text, how, used=False, who="llvm.bitreverse.i32"):
        text = text.replace(self.CALL, self.CALL + f"  %call = call i32 @{who}(i32 7) #1\n") + f"declare i32 @{who}(i32)\nattributes #1 = {{ {how} memory(none) nounwind willreturn }}\n"
        return text.replace("mul i32 %col, 3", "mul i32 %col, %call") if used else text

    def test_calls_that_may_not_be_made_less_often(self):
        """A call that reads and writes nothing, always comes back, and whose result no byte of the set needs. If it is an intrinsic it may be left out, unless it is convergent. A
        loop with a call of a function, or with an alloca, is left alone."""
        for who, how, ok in (("llvm.bitreverse.i32", "", True), ("llvm.bitreverse.i32", "convergent", False), ("other", "", False), ("other", "convergent", False)):
            for used in (False, True):
                with self.subTest(who=who, how=how, used=used):
                    d, plan, rows = self.hand(f"call-{who}-{how}-{used}", self.calls(self.HAND, how, used, who))
                    self.assertEqual(len(rows), ok)
                    text, said = lowered(d, plan, "evis-lower")
                    self.assertEqual(said["hand"][0], "lowered" if ok else "skipped", said)
                    self.assertEqual("evis_seq_run" in text, ok)
        d, plan, rows = self.hand("alloca", self.HAND.replace(self.CALL, self.CALL + "  %room = alloca i32, align 4\n"))
        self.assertEqual((rows, lowered(d, plan, "evis-lower")[1]["hand"][0]), ([], "skipped"))

    def test_turns_that_cannot_be_copied(self):
        """The survey says so, and the planner asks for no copies. If a plan does all the same, the plugin refuses before it changes anything."""
        d, plan, (row,) = self.hand("noduplicate", self.calls(self.stops(self.HAND), "noduplicate"))
        self.assertEqual((row["copyable"], row["leaves"], subset_scan.turns_in_front(row)), (False, 1, 0))
        (line,), = [plan]
        before, _ = lowered(d, [{**line, "ir_sha256": "0" * 64}], "evis-lower", name="none")
        after, said = lowered(d, [line], "evis-lower")
        self.assertEqual(said, {"hand": ("skipped", "an instruction that cannot be copied")})
        self.assertEqual(after.split("\n", 2)[2], before.split("\n", 2)[2])
        none = {k: v for k, v in line["params"].items() if k not in ("again", *subset_scan.CREDIT)} | {"peel": 0}  # the turns on the way back are copies too
        self.assertEqual(lowered(d, [{**line, "params": none | subset_scan.CREDIT}], "evis-lower")[1], {"hand": ("skipped", "an instruction that cannot be copied")})
        self.assertEqual(lowered(d, [{**line, "params": none}], "evis-lower")[1], {"hand": ("lowered", "")})

    def test_contracts_that_are_not_complete(self):
        """Also not if they say that they are about a fast path alone. That path has to be described whole."""
        d, found, *_ = planned()
        whole = subset_scan.schema.load(d / "contracts", check=False).contracts
        one = lambda c: c["metadata"].get("function") == "b_eq1"  # noqa: E731
        for change, n in (({}, 1), ({"contract_complete": False, "unaccounted": ["a call"]}, 0), ({"contract_complete": False, "unaccounted": ["a call"], "region_mode": "guarded_fast_path"}, 0)):
            some = types.SimpleNamespace(contracts=[{**c, **change} for c in whole])
            with unittest.mock.patch.object(subset_scan.schema, "load", lambda *a, some=some, **k: some):
                jobs, refused = subset_scan.gather(d / "contracts", d / "survey", one)
            self.assertEqual((len(jobs), refused["the contract is not complete"]), (n, 1 - n), change)


class Audit(unittest.TestCase):
    """What stands in the compiled program"""

    def test_the_proved_bytes_are_in_the_program(self):
        d, *_ = built()
        names = set(re.findall(r"\bevis_seq_(?:run_[a-z0-9]+|widen1to4)_[0-9a-f]{16}\b", run(["nm", "--defined-only", d / "new.o"]).stdout))
        want = {}
        for c in planned()[1]:
            rows = [bytes.fromhex(x) for x in c.params["tables"]]
            want[proofs.search_name(c.params["class"], rows)] = [proofs.search_code(c.params["class"], tuple(rows))[0]]
        widen, codes = proofs.compiled(evis())
        want[widen] = list(codes.values())
        self.assertEqual(names, set(want))
        for name, some in want.items():
            run(["objcopy", "-O", "binary", f"--only-section=.text.{name}", d / "new.o", d / "one.bin"])
            code = (d / "one.bin").read_bytes()
            self.assertIn(self.bare(code), [self.bare(x) for x in some], name)
            self.assertNotIn("R_X86_64", run(["objdump", "-r", "-j", f".text.{name}", d / "new.o"]).stdout)
        rows = tuple(bytes.fromhex(x) for x in next(c for c in planned()[1] if c.function == "b_nib").params["tables"])
        run(["objcopy", "-O", "binary", f"--only-section=.text.{proofs.search_name('nib', rows)}", d / "new.o", d / "one.bin"])
        self.assertEqual(proofs.answers(proofs.Search("nib", rows, (d / "one.bin").read_bytes()).run()), PROVED)  # one of them as it is, padding and all

    def bare(self, code):
        """Every byte that is executed or read. `as` and LLVM fill the space in front of a loop and of the rows with other forms of `nop`, and with as many bytes."""
        out, ins = bytearray(code), proofs.I.Program(code).ins.values()
        end = max(i.ip + i.len for i in ins)
        for at, size in [(i.ip, i.len) for i in ins if i.mnemonic == proofs.M.NOP] + [(end, min(-end % 16, len(code) - end))]:
            out[at:at + size] = b"\x90" * size
        return bytes(out)

    def functions(self, file):
        text, out = run(["objdump", "-d", "-M", "intel", "--no-show-raw-insn", file]).stdout, {}
        for part in re.split(r"\n\n(?=[0-9a-f]{16} <)", text):
            if m := re.match(r"[0-9a-f]{16} <([\w.]+)>:\n", part):
                out[m[1]] = [x.split("\t", 1)[1].strip() for x in part.splitlines()[1:] if "\t" in x]
        return out

    def fewest_saved(self, file, name):
        """How many callee-saved registers are written to the stack on the way that saves the fewest, from the start of a function through a load of a byte to its end"""
        text = run(["objdump", "-d", "-M", "intel", "--no-show-raw-insn", f"--disassemble={name}", file]).stdout
        code = [(int(m[1], 16), m[2]) for m in re.finditer(r"^\s+([0-9a-f]+):\t(.*?)\s*$", text, re.M)]
        at = {a: i for i, (a, _) in enumerate(code)}
        best, todo, ends = {(0, False): 0}, collections.deque([(0, False)]), []
        while todo:
            i, read = spot = todo.popleft()
            x, now = code[i][1], best[spot]
            if x.startswith("ret"):
                if read:
                    ends.append(now)
                continue
            jump, saves = re.match(r"j\w+\s+([0-9a-f]+)", x), re.match(r"push\s+(rbx|rbp|r1[2-5])", x) is not None
            to = ([] if x.startswith("jmp") else [i + 1]) + ([at[int(jump[1], 16)]] if jump and int(jump[1], 16) in at else [])
            for j in to:
                after = j, read or "BYTE PTR [" in x
                if now + saves < best.get(after, 99):
                    best[after] = now + saves
                    todo.append(after)
        return min(ends)

    def test_no_register_is_saved_for_short_inputs(self):
        """A short text saves no register that it did not save before, no vector register is used at all, and the cold part is a function of its own. With turns in front it may be
        one more. A loop that comes back to its search has a copy of its own for short texts, but both copies share the way out: where LLVM keeps a result of the big one in a register
        that has to be saved, the short one saves it too. That is up to four, a cycle or two for a text of 1 to 8 bytes, and only few loops may be like that. (The four are those of
        `b_space` with one turn between two searches: 8.6 cycles for such a text. With eight turns they were three, and it was 8.7.)"""
        d, *_ = built()
        old, new = self.functions(d / "old.o"), self.functions(d / "new.o")
        aligned, back, share = [], {c.function for c in planned()[1] if "again" in c.params}, []
        for name in LOOPS:
            with self.subTest(loop=name):
                more = self.fewest_saved(d / "new.o", name) - self.fewest_saved(d / "old.o", name)
                self.assertLessEqual(more, 4 if name in back else name in DATA)
                if more > 0 and name in back:
                    share.append(name)
                self.assertFalse([x for x in new[name] if re.search(r"\b[xyz]mm\d", x)] if not [x for x in old[name] if re.search(r"\b[xyz]mm\d", x)] else [])
                self.assertIn(f"{name}.evis.subset_scan", new)
                push = lambda code: sum(x.startswith("push") for x in code)  # noqa: E731
                if name not in back:
                    self.assertLessEqual(push(new[name]) - push(old[name]), 1 + (name in DATA))  # a leaf function has to align its stack for the call
                if push(new[name]) > push(old[name]):
                    aligned.append(name)
        self.assertLessEqual(3 * len(share), len(back), share)
        print(f"{len(aligned)} of {len(LOOPS)} align their stack; short texts save more in {len(share)} of {len(back)} that come back: {' '.join(share)}", end=" ", flush=True)


CLOCK = r"""
#include <stdint.h>
#include <x86intrin.h>
typedef void (*loop)(const uint8_t *, uint64_t, uint8_t *, uint64_t *);
static uint64_t now(void) { _mm_lfence(); uint64_t t = __rdtsc(); _mm_lfence(); return t; }
// spent[lib * reps + rep]: all texts once
void clock_them(loop *f, int libs, const uint8_t **text, const uint64_t *n, int texts, uint8_t *out, uint64_t *r, int reps, uint64_t *spent) {
  for (int rep = 0; rep < reps; ++rep)
    for (int k = 0; k < libs; ++k) {
      const int lib = (k + rep) % libs;
      const uint64_t t = now();
      for (int i = 0; i < texts; ++i) f[lib](text[i], n[i], out, r);
      spent[lib * reps + rep] = now() - t;
    }
}
"""


@once
def clock_library():
    d = fresh("clock")
    (d / "clock.c").write_text(CLOCK)
    run(["cc", "-O2", "-shared", "-fPIC", d / "clock.c", "-o", d / "clock.so"])
    return ctypes.CDLL(str(d / "clock.so"))


class Clock:
    """Cycles per call, the lower quartile of many rounds in which the libraries take turns"""

    def __init__(self, libs):
        self.f, self.libs = clock_library().clock_them, libs

    def __call__(self, name, texts, reps=400):
        k, out, r = len(texts), ctypes.create_string_buffer(4 * max(map(len, texts)) + 64), (ctypes.c_uint64 * 4)()
        keep = [ctypes.create_string_buffer(t, len(t)) for t in texts]
        spent = (ctypes.c_uint64 * (reps * len(self.libs)))()
        self.f((ctypes.c_void_p * len(self.libs))(*[ctypes.cast(getattr(x, name), ctypes.c_void_p).value for x in self.libs]), len(self.libs),
               (ctypes.c_void_p * k)(*map(ctypes.addressof, keep)), (ctypes.c_uint64 * k)(*map(len, texts)), k, out, r, reps, spent)
        return [sorted(spent[i * reps:(i + 1) * reps])[reps // 4] / k for i in range(len(self.libs))]


def timed(peels=(0, 4, 8, 9), reps=400):
    """{(loop, case): cycles per call for [the loop as it is, *peels]}. A case is the number of bytes in front of the one that ends the loop (`1-8`: any of them, mixed), in a text
    that goes on behind it, or `all N`: a text of N bytes that nothing but its length ends."""
    d, *_ = built()
    aligned = ("-align-loops=64",)
    for p in peels:
        peeled(p)
    clock, rng, out = Clock([library(d, "old", more=aligned), *(library(d, f"peel{p}", more=aligned) for p in peels)]), random.Random(11), {}
    for name in DATA:
        for case in (*range(0, 10), "1-8", 12, 16, 24, 32, 48, 100, 1000):
            out[name, case] = clock(name, [token(name, rng.randrange(1, 9) if case == "1-8" else case, 1200, rng) for _ in range(200 if case != 1000 else 10)], reps)
        for n in ("all 1-8", "all 1000"):
            out[name, n] = clock(name, [wide(name, rng.randrange(1, 9) if n == "all 1-8" else 1000, 0, rng) for _ in range(200 if n == "all 1-8" else 10)], reps)
    return out


def mean(xs):
    return statistics.geometric_mean(list(xs))


def show_times(peels=(0, 4, 8, 9)):
    t = timed(peels)
    cases = list(dict.fromkeys(c for _, c in t))
    print("times as fast as the loop as it is, with " + ", ".join(map(str, peels)) + " turns in front. Mean of all loops, then the worst one")
    for c in cases:
        print(f"{c!s:>9}", *(f"{mean(t[n, c][0] / t[n, c][i] for n in DATA):7.2f} {min(t[n, c][0] / t[n, c][i] for n in DATA):5.2f}" for i in range(1, len(peels) + 1)), sep="  ")
    print("cycles per call: as it is, and with these turns in front")
    for c in cases:
        for n in DATA:
            print(f"{c!s:>9} {n:9}", *(f"{x:7.1f}" for x in t[n, c]))


class Times(unittest.TestCase):
    def test_short_tokens_and_long_ones(self):
        """Tokens of 1 to 8 bytes in a long text are as fast as before if turns are peeled, and not without. Long ones are faster. The limits are wide: this may run on a busy machine."""
        for attempt in range(3):
            t = timed((0, 4, 9), reps=200)
            gain = lambda case, i: mean(v[0] / v[i] for (_, c), v in t.items() if c == case)  # noqa: B023, E731
            table = {c: [round(gain(c, i), 2) for i in (1, 2, 3)] for c in ("1-8", "all 1-8", 1000, "all 1000")}
            if table["1-8"][2] >= .9 and table["all 1-8"][2] >= .85 and min(table[1000][2], table["all 1000"][2]) >= 3 and table["1-8"][0] < table["1-8"][2]:
                break
        else:
            self.fail(table)
        print(f"{table} times as fast with 0, 4 and 9 turns in front", end=" ", flush=True)


class Sanitized(unittest.TestCase):
    def test_plugin(self):
        """Survey and rewrite in a libevis.so with ASan and UBSan, and the same IR comes out"""
        d, found, *_ = planned()
        s = fresh("asan")
        (s / "in.ll").write_text((d / "in.ll").read_text())
        (s / "survey").mkdir()
        opt(s / "in.ll", s / "seen.ll", "default<O3>", {"EVIS_SURVEY": s / "survey"}, sanitize=True)
        rows = lambda f: sorted(json.dumps({k: v for k, v in json.loads(x).items() if k != "module"}, sort_keys=True) for x in f.read_text().splitlines())  # noqa: E731
        self.assertEqual(rows(s / "survey/subset_scan.jsonl"), rows(d / "survey/subset_scan.jsonl"))
        text, said = lowered(s, subset_scan.entries(found), sanitize=True)
        self.assertEqual(said, {k: ("lowered", "") for k in LOOPS})
        self.assertEqual(text.split("\n", 2)[2], built()[3].split("\n", 2)[2])


if __name__ == "__main__":
    if sys.argv[1:2] == ["--times"]:
        sys.exit(show_times(tuple(map(int, sys.argv[2:])) or (0, 4, 8, 9)))
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0: the mutants die on purpose
    unittest.main(verbosity=2)
