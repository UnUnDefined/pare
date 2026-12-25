#!/usr/bin/env python3
"""Layer 1 tests: the live rustc plugin, the contracts it writes, and what they are good for.

    python3 -B tools/test_pare_contract.py [-v] [--fast | --full] [--workers N] [name filter]

At most 6 processes, and as many as EVIS_WORKERS or PARE_WORKERS says, which the gate for processors sets.
--full is what runs if nothing is said, and what a merge needs. --fast, or EVIS_TEST_TIER=fast, is for the time between two edits. It leaves out what is
marked `full_only`: the rewriter, five real crates, calls, the search for laws, and all of `Deep` but the test that tampers with the proof cache.

Everything runs against `rustc -Zllvm-plugins` or the matching `opt`. Work files go to target/.
"""
import ast
import collections
import contextlib
import copy
import ctypes as ct
import functools
import hashlib
import inspect
import io
import json
import multiprocessing
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
import types
import unittest
import zlib
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from pare_contract import algebra, audit, branches, cases, census, fingerprint, hacks, isa, laws, recognize, region, schema, solvers, strict, terms, verify  # noqa: E402
from pare_contract import scan as scanner  # noqa: E402
from pare_contract.terms import mask  # noqa: E402

ONLY = ""  # name filter from the command line
if __name__ == "__main__":
    for tier in ("fast", "full"):
        if f"--{tier}" in sys.argv:
            sys.argv.remove(f"--{tier}")
            os.environ["EVIS_TEST_TIER"] = tier
TIER = os.environ.get("EVIS_TEST_TIER") or "full"
if TIER not in ("fast", "full"):  # a typing error must not decide how much is tested
    raise SystemExit(f"EVIS_TEST_TIER is fast or full, not {TIER!r}")
full_only = unittest.skipIf(TIER == "fast", "only with --full")


def full_only_but(*names):
    """For a class of which the fast tier runs only these tests."""
    def mark(cls):
        tests = [n for n in vars(cls) if n.startswith("test")]
        assert set(names) <= set(tests), names
        for n in set(tests) - set(names):
            setattr(cls, n, full_only(getattr(cls, n)))
        return cls
    return mark


LEVELS = ("1", "2", "3", "s")

# -- Rust corpus -------------------------------------------------------------------------------
# One group per computation. Every function in a group has the same signature and must be proved
# equal to the first one. {name} is replaced by the group name plus the style.

HEAD = """#![crate_type = "lib"]
#![no_std]
#![allow(unused_unsafe, unsafe_op_in_unsafe_fn, unused_assignments, stable_features)]
#[panic_handler] fn panic(_: &core::panic::PanicInfo) -> ! { loop {} }
#[no_mangle] extern "C" fn rust_eh_personality() {}
const fn low_table(p: u32) -> [u32; 256] { let mut t = [0; 256]; let mut i = 0; while i < 256 { let mut c = i as u32; let mut k = 0;
    while k < 8 { c = if c & 1 != 0 { (c >> 1) ^ p } else { c >> 1 }; k += 1; } t[i] = c; i += 1; } t }
const fn high_table(p: u32) -> [u32; 256] { let mut t = [0; 256]; let mut i = 0; while i < 256 { let mut c = (i as u32) << 24; let mut k = 0;
    while k < 8 { c = if c >> 31 != 0 { (c << 1) ^ p } else { c << 1 }; k += 1; } t[i] = c; i += 1; } t }
const fn slices(p: u32) -> [[u32; 256]; 4] { let mut t = [low_table(p); 4]; let mut k = 1; while k < 4 { let mut i = 0;
    while i < 256 { let c = t[k - 1][i]; t[k][i] = (c >> 8) ^ t[0][(c & 255) as usize]; i += 1; } k += 1; } t }
"""

SCAN = {  # find the first byte satisfying HIT, else return the length
    "index": "for i in 0..s.len() { let b = s[i]; if HIT { return i; } } s.len()",
    "for_slice": "let mut i = 0; for &b in s { if HIT { return i; } i += 1; } i",
    "enumerate": "for (i, &b) in s.iter().enumerate() { if HIT { return i; } } s.len()",
    "position": "s.iter().position(|&b| HIT).unwrap_or(s.len())",
    "pointer": "unsafe { let q = s.as_ptr(); let e = q.add(s.len()); let mut p = q; while p < e { let b = *p; if HIT { break; } p = p.add(1); } p.offset_from(q) as usize }",
    "while_index": "let mut i = 0; while i < s.len() { let b = s[i]; if HIT { break; } i += 1; } i",
}
SCAN_FROM = {
    "while_index": "let mut i = start; while i < s.len() { if s[i] == x { return i; } i += 1; } s.len()",
    "range": "for i in start..s.len() { if s[i] == x { return i; } } s.len()",
    "subslice": "if start >= s.len() { return s.len(); } for (i, &b) in s[start..].iter().enumerate() { if b == x { return start + i; } } s.len()",
    "position": "match s.get(start..) { Some(t) => t.iter().position(|&b| b == x).map_or(s.len(), |i| i + start), None => s.len() }",
    "pointer": "if start >= s.len() { return s.len(); } unsafe { let q = s.as_ptr(); let e = q.add(s.len()); let mut p = q.add(start); while p < e { if *p == x { break; } p = p.add(1); } p.offset_from(q) as usize }",
}
ASCII = {
    "index": "for i in 0..s.len() { if s[i] >= 128 { return false; } } true",
    "for_slice": "for &b in s { if b & 0x80 != 0 { return false; } } true",
    "all": "s.iter().all(|b| (*b as i8) >= 0)",
    "position": "s.iter().position(|&b| b > 127).is_none()",
    "pointer": "unsafe { let mut p = s.as_ptr(); let e = p.add(s.len()); while p < e { if *p > 127 { return false; } p = p.add(1); } true }",
}
COUNT = {
    "index": "let mut n = 0; for i in 0..s.len() { if s[i] == x { n += 1; } } n",
    "for_slice": "let mut n = 0; for &b in s { n += (b == x) as usize; } n",
    "filter": "s.iter().filter(|&&b| b == x).count()",
    "fold": "s.iter().fold(0, |n, &b| if b == x { n + 1 } else { n })",
    "pointer": "unsafe { let mut p = s.as_ptr(); let e = p.add(s.len()); let mut n = 0; while p < e { if *p == x { n += 1; } p = p.add(1); } n }",
}


def folds(step, extra):
    """Styles of `state = step(state, byte)` over a slice. `extra` are inner-loop variants."""
    out = {
        "index": f"for i in 0..s.len() {{ let b = s[i]; {step} }} c",
        "for_slice": f"for &b in s {{ {step} }} c",
        "fold": f"s.iter().fold(c, |mut c, &b| {{ {step} c }})",
        "enumerate": f"for (i, _) in s.iter().enumerate() {{ let b = s[i]; {step} }} c",
        "pointer": f"unsafe {{ let mut p = s.as_ptr(); let e = p.add(s.len()); while p < e {{ let b = *p; {step} p = p.add(1); }} c }}",
    }
    out.update({k: f"for &b in s {{ {v} }} c" for k, v in extra.items()})
    return out


def crc_low(p):
    return folds("c = T[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);".replace("T[", f"(const {{ &low_table({p}) }})["), {
        "bit_branch": f"c ^= b as u32; for _ in 0..8 {{ c = if c & 1 != 0 {{ (c >> 1) ^ {p} }} else {{ c >> 1 }}; }}",
        "bit_mask": f"c ^= b as u32; for _ in 0..8 {{ c = (c >> 1) ^ ({p} & 0u32.wrapping_sub(c & 1)); }}",
        "bit_serial": f"for k in 0..8 {{ let m = (c ^ (b as u32 >> k)) & 1; c >>= 1; if m != 0 {{ c ^= {p}; }} }}",
    })


def crc_high(p):
    return folds(f"c = (const {{ &high_table({p}) }})[((c >> 24) as u8 ^ b) as usize] ^ (c << 8);", {
        "bit_branch": f"c ^= (b as u32) << 24; for _ in 0..8 {{ c = if c & 0x8000_0000 != 0 {{ (c << 1) ^ {p} }} else {{ c << 1 }}; }}",
        "bit_mask": f"c ^= (b as u32) << 24; for _ in 0..8 {{ c = (c << 1) ^ ({p} & ((c as i32 >> 31) as u32)); }}",
    })


SLICE4 = {
    "bytes": "let t = const { &low_table(0xedb88320) }; for q in s.chunks_exact(4) { for j in 0..4 { c = t[((c ^ q[j] as u32) & 255) as usize] ^ (c >> 8); } } c",
    "slice_by_4": "let t = const { &slices(0xedb88320) }; for q in s.chunks_exact(4) { c ^= u32::from_le_bytes([q[0], q[1], q[2], q[3]]); "
                  "c = t[3][(c & 255) as usize] ^ t[2][(c >> 8 & 255) as usize] ^ t[1][(c >> 16 & 255) as usize] ^ t[0][(c >> 24) as usize]; } c",
    "slice_by_4_split": "let t = const { &slices(0xedb88320) }; for q in s.chunks_exact(4) { let (a, b, d, e) = (c as u8 ^ q[0], (c >> 8) as u8 ^ q[1], (c >> 16) as u8 ^ q[2], (c >> 24) as u8 ^ q[3]); "
                        "c = t[0][e as usize] ^ t[1][d as usize] ^ t[2][b as usize] ^ t[3][a as usize]; } c",
    "pointer": "let t = const { &slices(0xedb88320) }; unsafe { let mut p = s.as_ptr(); let mut n = s.len() / 4; while n != 0 { c ^= (p as *const u32).read_unaligned(); "
               "c = t[3][(c & 255) as usize] ^ t[2][(c >> 8 & 255) as usize] ^ t[1][(c >> 16 & 255) as usize] ^ t[0][(c >> 24) as usize]; p = p.add(4); n -= 1; } c }",
    "bitwise": "for q in s.chunks_exact(4) { c ^= u32::from_le_bytes([q[0], q[1], q[2], q[3]]); for _ in 0..32 { c = (c >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(c & 1)); } } c",
}


def limbs(step):
    """Styles of a three-operand limb loop; `step` maps (x, y, c) to (r, c)."""
    return {
        "index": f"let n = a.len().min(b.len()).min(r.len()); for i in 0..n {{ let (x, y) = (a[i], b[i]); let z; {step[0]} r[i] = z; }} c",
        "zip": f"for ((z_, &x), &y) in r.iter_mut().zip(a).zip(b) {{ let z; {step[1]} *z_ = z; }} c",
        "reslice": f"let n = a.len().min(b.len()).min(r.len()); let (a, b, r) = (&a[..n], &b[..n], &mut r[..n]); for (i, z_) in r.iter_mut().enumerate() {{ let (x, y) = (a[i], b[i]); let z; {step[2]} *z_ = z; }} c",
        "pointer": f"let n = a.len().min(b.len()).min(r.len()); unsafe {{ let (mut p, mut q, mut w) = (a.as_ptr(), b.as_ptr(), r.as_mut_ptr()); let e = p.add(n); while p < e {{ let (x, y) = (*p, *q); let z; {step[0]} *w = z; p = p.add(1); q = q.add(1); w = w.add(1); }} }} c",
        "intrinsic": f"let n = a.len().min(b.len()).min(r.len()); let mut i = 0; while i < n {{ let (x, y) = (a[i], b[i]); let z; {step[3]} r[i] = z; i += 1; }} c",
    }


ADD = limbs((
    "let t = x as u128 + y as u128 + c as u128; z = t as u64; c = (t >> 64) as u64;",
    "let (s, c1) = x.overflowing_add(y); let (s, c2) = s.overflowing_add(c); z = s; c = (c1 | c2) as u64;",
    "let s = x.wrapping_add(y); let u = s.wrapping_add(c); c = ((s < x) as u64) + ((u < s) as u64); z = u;",
    "let mut o = 0u64; c = unsafe { core::arch::x86_64::_addcarry_u64(c as u8, x, y, &mut o) } as u64; z = o;"))
SUB = limbs((
    "let t = (x as u128).wrapping_sub(y as u128).wrapping_sub(c as u128); z = t as u64; c = (t >> 64) as u64 & 1;",
    "let (s, c1) = x.overflowing_sub(y); let (s, c2) = s.overflowing_sub(c); z = s; c = (c1 | c2) as u64;",
    "let s = x.wrapping_sub(y); let u = s.wrapping_sub(c); c = ((x < y) as u64) + ((s < c) as u64); z = u;",
    "let mut o = 0u64; c = unsafe { core::arch::x86_64::_subborrow_u64(c as u8, x, y, &mut o) } as u64; z = o;"))
MAC = {
    "index": "let n = a.len().min(r.len()); for i in 0..n { let t = r[i] as u128 + a[i] as u128 * m as u128 + c as u128; r[i] = t as u64; c = (t >> 64) as u64; } c",
    "zip": "for (z, &x) in r.iter_mut().zip(a) { let t = x as u128 * m as u128 + c as u128 + *z as u128; *z = t as u64; c = (t >> 64) as u64; } c",
    "carrying": "for (z, &x) in r.iter_mut().zip(a) { let (l, h) = x.carrying_mul_add(m, *z, c); *z = l; c = h; } c",
    "split": "let n = a.len().min(r.len()); let (a, r) = (&a[..n], &mut r[..n]); for (i, z) in r.iter_mut().enumerate() { let t = a[i] as u128 * m as u128; let (l, h) = (t as u64, (t >> 64) as u64); let (l, o) = l.overflowing_add(*z); let h = h + o as u64; let (l, o) = l.overflowing_add(c); *z = l; c = h + o as u64; } c",
    "pointer": "let n = a.len().min(r.len()); unsafe { let (mut p, mut w) = (a.as_ptr(), r.as_mut_ptr()); let e = p.add(n); while p < e { let t = *p as u128 * m as u128 + *w as u128 + c as u128; *w = t as u64; c = (t >> 64) as u64; p = p.add(1); w = w.add(1); } } c",
}
LZ = {
    "index": "for i in 0..n { *buf.add(dst + i) = *buf.add(dst - dist + i); }",
    "while_down": "let (mut d, mut s, mut n) = (buf.add(dst), buf.add(dst - dist), n); while n != 0 { *d = *s; d = d.add(1); s = s.add(1); n -= 1; }",
    "pointer_end": "let mut d = buf.add(dst); let e = d.add(n); while d != e { *d = *d.sub(dist); d = d.add(1); }",
    "pointer_less": "let mut d = buf.add(dst); let mut s = d.sub(dist); let e = d.add(n); while d < e { let b = s.read(); d.write(b); s = s.add(1); d = d.add(1); }",
    "position": "let mut i = dst; let e = dst.wrapping_add(n); while i != e { *buf.add(i) = *buf.add(i.wrapping_sub(dist)); i = i.wrapping_add(1); }",
}


def byte_map(f):
    return {
        "index": f"let n = d.len().min(s.len()); for i in 0..n {{ let b = s[i]; d[i] = {f}; }}",
        "zip": f"for (o, &b) in d.iter_mut().zip(s) {{ *o = {f}; }}",
        "enumerate": f"let n = d.len().min(s.len()); let d = &mut d[..n]; for (i, &b) in s[..n].iter().enumerate() {{ d[i] = {f}; }}",
        "for_each": f"d.iter_mut().zip(s.iter()).for_each(|(o, b)| {{ let b = *b; *o = {f} }});",
        "pointer": f"let n = d.len().min(s.len()); unsafe {{ let (mut p, mut w) = (s.as_ptr(), d.as_mut_ptr()); let e = p.add(n); while p < e {{ let b = *p; *w = {f}; p = p.add(1); w = w.add(1); }} }}",
    }


UPPER = byte_map("if b >= b'a' && b <= b'z' { b - 32 } else { b }")
UPPER["library"] = "for (o, b) in d.iter_mut().zip(s) { *o = b.to_ascii_uppercase(); }"
UPPER["bit_trick"] = "for (o, &b) in d.iter_mut().zip(s) { *o = b ^ (((b.wrapping_sub(97) < 26) as u8) << 5); }"
HEX = byte_map("(const { b\"0123456789abcdef\" })[(b >> 4) as usize]")
HEX["arithmetic"] = "for (o, &b) in d.iter_mut().zip(s) { let h = b >> 4; *o = if h < 10 { 48 + h } else { 87 + h }; }"
DOT = {
    "index": "let n = a.len().min(b.len()); let mut t = 0i32; for i in 0..n { t = t.wrapping_add(a[i] as i32 * b[i] as i32); } t",
    "zip": "let mut t = 0i32; for (&x, &y) in a.iter().zip(b) { t = t.wrapping_add(x as i32 * y as i32); } t",
    "fold": "a.iter().zip(b.iter()).fold(0i32, |t, (&x, &y)| t.wrapping_add(i32::from(y) * i32::from(x)))",
    "map_fold": "a.iter().zip(b).map(|(x, y)| *x as i32 * *y as i32).fold(0, i32::wrapping_add)",
    "pointer": "let n = a.len().min(b.len()); let mut t = 0i32; unsafe { let (mut p, mut q) = (a.as_ptr(), b.as_ptr()); let e = p.add(n); while p < e { t = t.wrapping_add(*p as i32 * *q as i32); p = p.add(1); q = q.add(1); } } t",
    "counted_down": "let mut n = a.len().min(b.len()); let mut t = 0i32; let mut i = 0; while n > 0 { t = t.wrapping_add((a[i] as i32).wrapping_mul(b[i] as i32)); i += 1; n -= 1; } t",
}


def scan(hit):
    return {k: v.replace("HIT", hit) for k, v in SCAN.items()}


CRC = "(mut c: u32, s: &[u8]) -> u32"
LIMB = "(r: &mut [u64], a: &[u64], b: &[u64], carry: bool) -> u64"
GROUPS = {  # name: (family, signature, styles)
    "find_byte": ("scan", "(s: &[u8], x: u8) -> usize", scan("b == x")),
    "find_delim": ("scan", "(s: &[u8]) -> usize", scan("b == b',' || b == b'\\n' || b == b'\"' || b == b'\\\\'")),
    "find_from": ("scan", "(s: &[u8], start: usize, x: u8) -> usize", SCAN_FROM),
    "all_ascii": ("scan", "(s: &[u8]) -> bool", ASCII),
    "count_byte": ("scan", "(s: &[u8], x: u8) -> usize", COUNT),
    "crc_ieee": ("crc", CRC, crc_low("0xedb88320")),
    "crc_castagnoli": ("crc", CRC, crc_low("0x82f63b78")),
    "crc_msb": ("crc", CRC, crc_high("0x04c11db7")),
    "crc_arbitrary": ("crc", CRC, crc_low("0xd5828281")),
    "crc_slice4": ("crc", CRC, SLICE4),
    "add_carry": ("limb", LIMB, {k: "let mut c = carry as u64; " + v for k, v in ADD.items()}),
    "sub_borrow": ("limb", LIMB, {k: "let mut c = carry as u64; " + v for k, v in SUB.items()}),
    "mul_acc": ("limb", "(r: &mut [u64], a: &[u64], m: u64, mut c: u64) -> u64", MAC),
    "lz_copy": ("copy", "(buf: *mut u8, dst: usize, dist: usize, n: usize)", LZ),
    "map_upper": ("copy", "(d: &mut [u8], s: &[u8])", UPPER),
    "map_hex": ("copy", "(d: &mut [u8], s: &[u8])", HEX),
    "dot_i16": ("dot", "(a: &[i16], b: &[i16]) -> i32", DOT),
    "dot_i8": ("dot", "(a: &[i8], b: &[i8]) -> i32", DOT),
}


def corpus(groups=GROUPS):
    out = [HEAD]
    for name, (_, sig, styles) in groups.items():
        for style, body in styles.items():
            out.append(f"#[no_mangle] pub unsafe fn {name}__{style}{sig} {{ {body} }}\n")
    return "".join(out)


# -- red-team shapes ---------------------------------------------------------------------------
# The 21 defects of docs/fable_iter14_redteam_audit.md (M1-M6, S1L) and docs/fable_iter15_redteam_audit.md
# (B1-B8, P1-P6). For most of them there is a twin: the loop the old lifter believed it had read.

RED_RS = """
static HEX_DEC: [u8; 256] = { let mut t = [255u8; 256]; let mut i = 0; while i < 10 { t[48 + i] = i as u8; i += 1; }
    let mut j = 0; while j < 6 { t[97 + j] = 10 + j as u8; t[65 + j] = 10 + j as u8; j += 1; } t };
static IEEE: [u32; 256] = low_table(0xedb88320);
static mut DYN: [u32; 256] = low_table(0xedb88320);
static GLYPH: [u8; 16] = *b"\\\\ab.\\\\/|-_+=<>[]*";
static ROT: [u8; 256] = { let mut t = [0u8; 256]; let mut i = 0; while i < 256 { t[i] = (i as u8).rotate_left(3) ^ 0x5a; i += 1; } t };

#[no_mangle] pub unsafe fn m1_channel(a: *const [u8; 2], b: *const [i8; 2], n: usize) -> i32 {
    let (a, b) = (core::slice::from_raw_parts(a, n), core::slice::from_raw_parts(b, n)); let mut t = 0i32;
    for (x, y) in a.iter().zip(b) { t = t.wrapping_add((x[0] as i32).wrapping_mul(y[0] as i32)); } t }
#[no_mangle] pub unsafe fn m1_channel_twin(a: *const u8, b: *const i8, n: usize) -> i32 {
    let mut t = 0i32; for i in 0..n { t = t.wrapping_add((*a.add(i) as i32).wrapping_mul(*b.add(i) as i32)); } t }
#[no_mangle] pub unsafe fn m1_sliding(a: *const u8, b: *const u8, n: usize) -> i32 { let mut t = 0i32;
    for i in 0..n { t = t.wrapping_add(((a.add(i) as *const i16).read_unaligned() as i32).wrapping_mul((b.add(i) as *const i16).read_unaligned() as i32)); } t }
#[no_mangle] pub unsafe fn m2_every_other(a: *const i16, b: *const i16, n: usize) -> i32 { let mut t = 0i32; let mut j = 0;
    for _ in 0..n { t = t.wrapping_add((*a.add(j) as i32).wrapping_mul(*b.add(j) as i32)); j += 2; } t }
#[no_mangle] pub unsafe fn m2_dot_twin(a: *const i16, b: *const i16, n: usize) -> i32 { let mut t = 0i32;
    for i in 0..n { t = t.wrapping_add((*a.add(i) as i32).wrapping_mul(*b.add(i) as i32)); } t }
#[no_mangle] pub unsafe fn m3_set_table(p: u32) { let t = &raw mut DYN as *mut u32; for i in 0..256usize { let mut c = i as u32;
    for _ in 0..8 { c = if c & 1 != 0 { (c >> 1) ^ p } else { c >> 1 }; } t.add(i).write_volatile(c); } }
#[no_mangle] pub unsafe fn m3_mutable_table(mut c: u32, p: *const u8, n: usize) -> u32 { let t = &raw const DYN as *const u32;
    for i in 0..n { c = (c >> 8) ^ *t.add(((c ^ *p.add(i) as u32) & 255) as usize); } c }
#[no_mangle] pub unsafe fn m3_table_twin(mut c: u32, p: *const u8, n: usize) -> u32 {
    for i in 0..n { c = (c >> 8) ^ IEEE[((c ^ *p.add(i) as u32) & 255) as usize]; } c }
#[inline(always)] fn mac_limb(d: &mut u32, s: &u32, m: u32, c: u32) -> u32 { let t = *d as u64 + *s as u64 * m as u64 + c as u64; *d = t as u32; (t >> 32) as u32 }
#[no_mangle] pub unsafe fn m4_limb_refs(d: *mut u32, s: *const u32, m: u32, n: usize, mut c: u32) -> u32 {
    for i in 0..n { c = mac_limb(&mut *d.add(i), &*s.add(i), m, c); } c }
#[no_mangle] pub unsafe fn m4_raw(d: *mut u32, s: *const u32, m: u32, n: usize, mut c: u32) -> u32 {
    for i in 0..n { let t = *d.add(i) as u64 + *s.add(i) as u64 * m as u64 + c as u64; *d.add(i) = t as u32; c = (t >> 32) as u32; } c }
#[no_mangle] pub unsafe fn b1_hex_decode(d: *mut u8, s: *const u8, n: usize) -> usize { for i in 0..n {
    let (h, l) = (HEX_DEC[*s.add(2 * i) as usize], HEX_DEC[*s.add(2 * i + 1) as usize]); if (h | l) == 255 { return i; } *d.add(i) = (h << 4) | l; } n }
#[no_mangle] pub unsafe fn b2_reload(d: *mut u8, s: *const u8, n: usize) { let mut i = 0; while i != n { let a = *s.add(i); *d.add(i) = !a;
    let a2 = *s.add(i); let b = *s.add(i + 1); *d.add(i + 1) = !(b ^ a ^ a2); i += 2; } }
#[no_mangle] pub unsafe fn b2_pairs(d: *mut u8, s: *const u8, n: usize) { for k in 0..n { let i = 2 * k; let a = *s.add(i); *d.add(i) = !a;
    let a2 = *s.add(i); let b = *s.add(i + 1); *d.add(i + 1) = !(b ^ a ^ a2); } }
#[no_mangle] pub unsafe fn b2_pairs_twin(d: *mut u8, s: *const u8, n: usize) { for k in 0..n { let i = 2 * k; let a = *s.add(i); *d.add(i) = !a;
    let b = *s.add(i + 1); *d.add(i + 1) = !b; } }
#[no_mangle] pub unsafe fn b2_reload_twin(d: *mut u8, s: *const u8, n: usize) { let mut i = 0; while i != n { *d.add(i) = !*s.add(i); i += 1; } }
#[no_mangle] pub unsafe fn b3_step_two_twin(d: *mut u8, s: *const u8, n: usize) { for i in 0..n { *d.add(i) = !*s.add(i); } }
#[no_mangle] pub unsafe fn b3_counted(d: *mut u8, s: *const u8, n: u32) { let n = n as usize; let mut i = 0; while i < n { *d.add(i) = !*s.add(i); *d.add(i + 1) = !*s.add(i + 1); i += 2; } }
#[no_mangle] pub unsafe fn b3_counted_twin(d: *mut u8, s: *const u8, n: u32) { for i in 0..n as usize { *d.add(i) = !*s.add(i); } }
#[no_mangle] pub unsafe fn b3_step_two(d: *mut u8, s: *const u8, n: usize) { let mut i = 0; while i < n { *d.add(i) = !*s.add(i); *d.add(i + 1) = !*s.add(i + 1); i += 2; } }
#[no_mangle] pub unsafe fn b4_glyphs(d: *mut u8, s: *const u8, n: usize) { for i in 0..n { let b = *s.add(i);
    *d.add(2 * i) = GLYPH[(b >> 4) as usize]; *d.add(2 * i + 1) = GLYPH[(b & 15) as usize]; } }
#[no_mangle] pub unsafe fn b8_one_lookup(d: *mut u8, s: *const u8, n: usize) { for i in 0..n { *d.add(i) = ROT[*s.add(i) as usize]; } }
#[no_mangle] pub unsafe fn b8_formula(d: *mut u8, s: *const u8, n: usize) { for i in 0..n { *d.add(i) = (*s.add(i)).rotate_left(3) ^ 0x5a; } }
#[no_mangle] pub unsafe fn p1_swap_in_place(d: *mut u8, s: *const u8, n: usize) { for i in 0..n { let (p, q) = (s.add(4 * i), d.add(4 * i));
    *q = *p.add(2); *q.add(1) = *p.add(1); *q.add(2) = *p; *q.add(3) = *p.add(3); } }
#[no_mangle] pub unsafe fn p1_permute_twin(d: *mut u8, s: *const u8, n: usize) { for i in 0..n { let (p, q) = (s.add(4 * i), d.add(4 * i));
    let (r, g, b, a) = (*p, *p.add(1), *p.add(2), *p.add(3)); *q = b; *q.add(1) = g; *q.add(2) = r; *q.add(3) = a; } }
#[no_mangle] pub unsafe fn p2_own_pointer(d: *mut u8, s: *const u8, start: usize, end: usize) { let mut p = s; let mut i = start;
    while i < end { *d.add(i) = !*p; p = p.add(1); i += 1; } }
#[no_mangle] pub unsafe fn p2_shared_index_twin(d: *mut u8, s: *const u8, start: usize, end: usize) { let mut i = start; while i < end { *d.add(i) = !*s.add(i); i += 1; } }
#[no_mangle] pub fn p3_row(d: &mut [i32; 8], x: &mut [i32; 8]) {
    const M: [[i32; 8]; 8] = [[91, 126, 118, 106, 91, 71, 49, 25], [91, 106, 49, -25, -91, -126, -118, -71], [91, 71, -49, -126, -91, 25, 118, 106], [91, 25, -118, -71, 91, 106, -49, -126],
        [91, -25, -118, 71, 91, -106, -49, 126], [91, -71, -49, 126, -91, -25, 118, -106], [91, -106, 49, 25, -91, 126, -118, 71], [91, -126, 118, -106, 91, -71, 49, -25]];
    macro_rules! row { ($i:expr) => { d[$i] = 128i32.wrapping_add(x[0].wrapping_mul(M[$i][0])).wrapping_add(x[1].wrapping_mul(M[$i][1])).wrapping_add(x[2].wrapping_mul(M[$i][2])).wrapping_add(x[3].wrapping_mul(M[$i][3]))
        .wrapping_add(x[4].wrapping_mul(M[$i][4])).wrapping_add(x[5].wrapping_mul(M[$i][5])).wrapping_add(x[6].wrapping_mul(M[$i][6])).wrapping_add(x[7].wrapping_mul(M[$i][7])) >> 8; } }
    row!(0); row!(1); row!(2); row!(3); row!(4); row!(5); row!(6); row!(7); x[0] = 0; x[7] = -1; }
#[no_mangle] pub fn p5_signs(d: &mut [i32; 8], x: &[i32; 8]) {
    d[0] = (x[0].wrapping_mul(3).wrapping_add(x[1].wrapping_mul(5)).wrapping_sub(x[2].wrapping_mul(7)).wrapping_add(x[3])) >> 31; d[1] = (x[0].wrapping_mul(5).wrapping_sub(x[1].wrapping_mul(3)).wrapping_add(x[7])) >> 31;
    d[2] = x[2].wrapping_sub(x[4].wrapping_mul(9)) >> 31; d[3] = x[3].wrapping_add(x[5].wrapping_mul(11)) >> 31; d[4] = x[4].wrapping_mul(13).wrapping_sub(x[6]) >> 31;
    d[5] = x[5].wrapping_add(x[7].wrapping_mul(3)) >> 31; d[6] = x[6].wrapping_mul(15).wrapping_sub(x[0]) >> 31; d[7] = x[7].wrapping_sub(x[5].wrapping_mul(17)) >> 31; }
#[no_mangle] pub unsafe fn p6_loaded_bound(d: *mut u8, s: *const u8) { let mut i = 0usize; loop { let x = *s.add(i); *d.add(i) = !x; i += 1; if i == x as usize { break; } } }
#[no_mangle] pub unsafe fn p6_loaded_bound_twin(d: *mut u8, s: *const u8) { let mut n = 0; let mut i = 0usize; loop { let x = *s.add(i); *d.add(i) = !x; if i == 0 { n = x as usize; } i += 1; if i == n { break; } } }
"""

IR_HEAD = """target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
"""


def ir_table(name, data, how="private unnamed_addr constant"):
    return f'{name} = {how} [{len(data)} x i8] c"' + "".join(f"\\{b:02X}" for b in data) + '", align 4\n'


def ir_loop(name, body, params="ptr %dst, ptr %src, i64 %n", ret="void", out="  ret void\n", phis=""):
    return f"""define {ret} @{name}({params}) {{
entry:
  %z = icmp eq i64 %n, 0
  br i1 %z, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
{phis}{body}  %i.next = add nuw i64 %i, 1
  %c = icmp eq i64 %i.next, %n
  br i1 %c, label %exit, label %loop
exit:
{out}}}
"""


def ir_crc(name, table, source="%src", mix="  %next = xor i32 %t, %s\n", walk=""):
    return ir_loop(name, walk + f"""  %p = getelementptr inbounds i8, ptr {source}, i64 %i
  %b = load i8, ptr %p, align 1
  %lo = trunc i32 %crc to i8
  %x = xor i8 %b, %lo
  %ix = zext i8 %x to i64
  %q = getelementptr inbounds [4 x i8], ptr {table}, i64 %ix
  %t = load i32, ptr %q, align 4
  %s = lshr i32 %crc, 8
{mix}""", "i32 %init, ptr %src, i64 %n, ptr %other", "i32", "  %r = phi i32 [ %init, %entry ], [ %next, %loop ]\n  ret i32 %r\n",
                   "  %crc = phi i32 [ %init, %entry ], [ %next, %loop ]\n")


def ir_lookup(name, table, index):
    return ir_loop(name, f"""  %p = getelementptr inbounds i8, ptr %src, i64 %i
  %b = load i8, ptr %p, align 1
{index}  %t = load i8, ptr %q, align 1
  %w = getelementptr inbounds i8, ptr %dst, i64 %i
  store i8 %t, ptr %w, align 1
""".replace("TABLE", table))


def low_table(poly):
    out = []
    for c in range(256):
        for _ in range(8):
            c = c >> 1 ^ (poly if c & 1 else 0)
        out.append(c)
    return out


def red_ir():
    ieee = b"".join(v.to_bytes(4, "little") for v in low_table(0xEDB88320))
    nibble = bytes(j & 15 if j < 16 else 15 - (j & 15) for j in range(256))
    flipped = bytes(255 - i for i in range(256))
    text = "".join(f"\\{b:02X}" for b in ieee)
    return "".join([
        IR_HEAD, ir_table("@IEEE", ieee), ir_table("@WEAK", ieee, "weak constant"),
        f'@FIELD = internal constant <{{ i32, [1024 x i8] }}> <{{ i32 0, [1024 x i8] c"{text}" }}>, align 4\n',
        ir_table("@NIB", nibble), ir_table("@EXT", flipped, "local_unnamed_addr externally_initialized constant"), ir_table("@FLIP", flipped),
        "@cnt = global i64 0\n@ZERO = private constant [128 x i8] zeroinitializer\n",
        ir_crc("crc_base", "@IEEE"), ir_crc("m3_weak", "@WEAK"), ir_crc("m3_field", "@FIELD"),
        # the pointer walks %src only to count; the bytes come from %other
        ir_crc("m5_other_buffer", "@IEEE", "%other", walk="  %w = getelementptr inbounds i8, ptr %src, i64 %i\n"),
        ir_crc("m6_product", "@IEEE", mix="""  %n0 = xor i32 %t, %s
  %h8 = lshr i32 %crc, 8
  %an = and i32 %crc, %h8
  %one = and i32 %an, 1
  %on = icmp ne i32 %one, 0
  %k = select i1 %on, i32 305419896, i32 0
  %next = xor i32 %n0, %k
"""),
        'define void @"tick@llvm.assume"() noinline {\n  %v = load i64, ptr @cnt\n  %w = add i64 %v, 1\n  store i64 %w, ptr @cnt\n  ret void\n}\n',
        ir_loop("b5_fake_assume", '  %p = getelementptr inbounds i8, ptr %src, i64 %i\n  %b = load i8, ptr %p, align 1\n  %w = getelementptr inbounds i8, ptr %dst, i64 %i\n'
                                  '  store i8 %b, ptr %w, align 1\n  call void @"tick@llvm.assume"()\n'),
        "declare void @llvm.assume(i1)\n",
        ir_loop("b5_real_assume", '  %p = getelementptr inbounds i8, ptr %src, i64 %i\n  %b = load i8, ptr %p, align 1\n  %w = getelementptr inbounds i8, ptr %dst, i64 %i\n'
                                  '  store i8 %b, ptr %w, align 1\n  %in = icmp ult i64 %i, %n\n  call void @llvm.assume(i1 %in)\n'),
        ir_lookup("b6_narrow_index", "@NIB", "  %k = trunc i8 %b to i4\n  %q = getelementptr [256 x i8], ptr TABLE, i64 0, i4 %k\n"),
        ir_lookup("b6_unsigned_twin", "@NIB", "  %k = trunc i8 %b to i4\n  %e = zext i4 %k to i64\n  %q = getelementptr [256 x i8], ptr TABLE, i64 0, i64 %e\n"),
        ir_lookup("b7_external", "@EXT", "  %e = zext i8 %b to i64\n  %q = getelementptr inbounds [256 x i8], ptr TABLE, i64 0, i64 %e\n"),
        ir_lookup("b7_constant_twin", "@FLIP", "  %e = zext i8 %b to i64\n  %q = getelementptr inbounds [256 x i8], ptr TABLE, i64 0, i64 %e\n"),
        """define void @p4_partial_overwrite(ptr %out, ptr %in) {
  %tmp = alloca [8 x i32], align 4
  %x0 = load i32, ptr %in, align 4
  store i32 %x0, ptr %tmp, align 4
  %half = getelementptr inbounds i8, ptr %tmp, i64 2
  store i16 0, ptr %half, align 2
  %t0 = load i32, ptr %tmp, align 4
  store i32 %t0, ptr %out, align 4
  ret void
}
define i64 @s1l_latch_load(ptr %p, i64 %n) {
entry:
  br label %head
head:
  %i = phi i64 [ 0, %entry ], [ %j, %step ]
  %z = zext i8 0 to i64
  %ta = getelementptr inbounds i8, ptr @ZERO, i64 %z
  %tv = load i8, ptr %ta, align 1
  %yes = icmp ne i8 %tv, 0
  br i1 %yes, label %step, label %end
step:
  %ptr = getelementptr inbounds i8, ptr %p, i64 %i
  %b = load i8, ptr %ptr, align 1
  %j = add i64 %i, 1
  %done = icmp eq i64 %j, %n
  br i1 %done, label %end, label %head
end:
  ret i64 0
}
"""])


# -- regions beyond single counted loops ---------------------------------------------------------
# Functions without loops: name__style. The first style of a name is the reference, `wrong` must fail.

STRAIGHT_RS = """
#[no_mangle] pub fn hex_digit__branch(n: u8) -> u8 { let n = n & 15; if n < 10 { b'0' + n } else { b'a' + n - 10 } }
#[no_mangle] pub fn hex_digit__table(n: u8) -> u8 { (const { b"0123456789abcdef" })[(n & 15) as usize] }
#[no_mangle] pub fn hex_digit__arith(n: u8) -> u8 { let n = n & 15; b'0' + n + (((9i8 - n as i8) >> 7) as u8 & 39) }
#[no_mangle] pub fn hex_digit__match(n: u8) -> u8 { match n & 15 { d @ 0..=9 => d + 48, d => d + 87 } }
#[no_mangle] pub fn hex_digit__wrong(n: u8) -> u8 { let n = n & 15; if n < 11 { b'0' + n } else { b'a' + n - 10 } }
#[no_mangle] pub unsafe fn load_be__bytes(p: *const u8) -> u32 { (*p as u32) << 24 | (*p.add(1) as u32) << 16 | (*p.add(2) as u32) << 8 | *p.add(3) as u32 }
#[no_mangle] pub unsafe fn load_be__whole(p: *const u8) -> u32 { (p as *const u32).read_unaligned().swap_bytes() }
#[no_mangle] pub unsafe fn load_be__array(p: *const u8) -> u32 { u32::from_be_bytes(*(p as *const [u8; 4])) }
#[no_mangle] pub unsafe fn load_be__wrong(p: *const u8) -> u32 { (p as *const u32).read_unaligned() }
#[no_mangle] pub unsafe fn hex_pair__branch(d: *mut u8, s: *const u8) { let b = *s; let f = |n: u8| if n < 10 { 48 + n } else { 87 + n }; *d = f(b >> 4); *d.add(1) = f(b & 15); }
#[no_mangle] pub unsafe fn hex_pair__table(d: *mut u8, s: *const u8) { let t = const { b"0123456789abcdef" }; let b = *s as usize; *d = t[b >> 4]; *d.add(1) = t[b & 15]; }
#[no_mangle] pub unsafe fn hex_pair__word(d: *mut u8, s: *const u8) { let b = *s as u16; let n = (b >> 4) | (b & 15) << 8; let m = (n + 0x7676) >> 7 & 0x0101; (d as *mut u16).write_unaligned(n + 0x3030 + m * 39); }
#[no_mangle] pub unsafe fn hex_pair__wrong(d: *mut u8, s: *const u8) { let t = const { b"0123456789abcdef" }; *d = t[(*s >> 4) as usize]; *d.add(1) = t[(*s & 15) as usize]; }
#[no_mangle] pub fn at_index__plain(a: &[u8], i: usize) -> u8 { a[i] }
#[no_mangle] pub fn at_index__get(a: &[u8], i: usize) -> u8 { match a.get(i) { Some(&b) => b, None => panic!() } }
#[no_mangle] pub fn at_index__wrong(a: &[u8], i: usize) -> u8 { match a.get(i) { Some(&b) => b, None => 0 } }
#[no_mangle] pub fn one_bit__count(x: u32) -> bool { x.count_ones() == 1 }
#[no_mangle] pub fn one_bit__trick(x: u32) -> bool { x != 0 && x & (x - 1) == 0 }
#[no_mangle] pub fn one_bit__wrong(x: u32) -> bool { x & x.wrapping_sub(1) == 0 }
#[no_mangle] pub fn limit__branch(x: i32) -> i32 { if x < 0 { 0 } else if x > 255 { 255 } else { x } }
#[no_mangle] pub fn limit__clamp(x: i32) -> i32 { x.clamp(0, 255) }
#[no_mangle] pub fn limit__mask(x: i32) -> i32 { if x & !255 == 0 { x } else { !(x >> 31) & 255 } }
#[no_mangle] pub fn limit__wrong(x: i32) -> i32 { x & 255 }
#[no_mangle] pub fn abs_diff__branch(a: u32, b: u32) -> u32 { if a > b { a - b } else { b - a } }
#[no_mangle] pub fn abs_diff__method(a: u32, b: u32) -> u32 { a.abs_diff(b) }
#[no_mangle] pub fn abs_diff__minmax(a: u32, b: u32) -> u32 { a.max(b) - a.min(b) }
#[no_mangle] pub fn abs_diff__wrong(a: u32, b: u32) -> u32 { (a.wrapping_sub(b) as i32).unsigned_abs() }
#[no_mangle] pub unsafe fn move16__copy(d: *mut u8, s: *const u8) { core::ptr::copy(s, d, 16) }
#[no_mangle] pub unsafe fn move16__words(d: *mut u8, s: *const u8) { let (a, b) = ((s as *const u64).read_unaligned(), (s.add(8) as *const u64).read_unaligned());
    (d as *mut u64).write_unaligned(a); (d.add(8) as *mut u64).write_unaligned(b); }
#[no_mangle] pub unsafe fn move16__wrong(d: *mut u8, s: *const u8) { (d as *mut u64).write_unaligned((s as *const u64).read_unaligned()); (d.add(8) as *mut u64).write_unaligned((s.add(8) as *const u64).read_unaligned()); }
"""

BEYOND_RS = """
#[no_mangle] pub unsafe fn t_sentinel(p: *const u8) -> usize { let mut i = 0; while *p.add(i) != b'!' { i += 1; } i }
#[no_mangle] pub fn t_varint(s: &[u8], start: usize) -> u64 { let mut r = 0u64; let mut k = 0u32; let mut p = start; loop { let b = s[p]; p += 1; r |= ((b & 127) as u64) << (k & 63); k = k.wrapping_add(7); if b < 128 { return r; } } }
#[no_mangle] pub fn t_lookup(d: &mut [u8], s: &[usize], t: &[u8]) { for i in 0..d.len() { d[i] = t[s[i]]; } }
#[no_mangle] pub unsafe fn t_runs(mut p: *const u8, e: *const u8) -> u32 { let mut n = 0; while p < e { p = p.add(if *p >= 128 { 2 } else { 1 }); n += 1; } n }
#[no_mangle] pub fn t_upper_checked(d: &mut [u8], s: &[u8]) { for i in 0..s.len() { let b = s[i]; d[i] = if b >= b'a' && b <= b'z' { b - 32 } else { b }; } }
#[no_mangle] pub unsafe fn m_move(p: *mut u8, to: usize, from: usize, n: usize) { core::ptr::copy(p.add(from), p.add(to), n) }
#[no_mangle] pub unsafe fn m_copy(p: *mut u8, to: usize, from: usize, n: usize) { core::ptr::copy_nonoverlapping(p.add(from), p.add(to), n) }
#[no_mangle] pub unsafe fn m_fill(p: *mut u8, v: u8, n: usize) { core::ptr::write_bytes(p, v, n) }
#[no_mangle] pub unsafe fn m_same(a: *const u8, b: *const u8, n: usize) -> bool { core::slice::from_raw_parts(a, n) == core::slice::from_raw_parts(b, n) }
#[no_mangle] pub unsafe fn m_order(a: *const u8, b: *const u8, n: usize) -> i8 { core::slice::from_raw_parts(a, n).cmp(core::slice::from_raw_parts(b, n)) as i8 }
#[no_mangle] pub unsafe fn m_slide(p: *mut u8, rows: usize, w: usize) { for k in 0..rows { core::ptr::copy(p.add(k * w + 1), p.add(k * w), w); } }
#[no_mangle] pub unsafe fn n_rows(d: *mut u8, s: *const u8, h: usize, w: usize, stride: usize) { for y in 0..h { for x in 0..w { *d.add(y * stride + x) = !*s.add(y * stride + x); } } }
#[no_mangle] pub unsafe fn n_find(s: *const u8, h: usize, w: usize) -> usize { for y in 0..h { let mut x = 0; while x < w { if *s.add(y * w + x) == 0 { return y; } x += 1; } } h }
#[no_mangle] pub unsafe fn n_float(d: *mut f32, s: *const f32, h: usize, w: usize) { for y in 0..h { let mut t = 0f32; for x in 0..w { t = t * 0.5 + *s.add(y * w + x); } *d.add(y) = t; } }
#[no_mangle] pub unsafe fn v_dot(a: *const i16, b: *const i16, n: usize) -> i32 { let mut t = 0i32; for i in 0..n { t = t.wrapping_add((*a.add(i) as i32).wrapping_mul(*b.add(i) as i32)); } t }
#[no_mangle] pub unsafe fn v_scan(a: *const u8, n: usize) -> usize { for i in 0..n { if *a.add(i) == 7 { return i; } } n }
"""


def beyond_ir():
    """Shapes rustc writes rarely or never: vectors, library calls that only look right, exact overlap."""
    lanes = [("add <4 x i32>", 4, "i32", "add"), ("sub <8 x i32>", 8, "i32", "sub"), ("xor <16 x i16>", 16, "i16", "xor"), ("add <32 x i8>", 32, "i8", "add")]
    out = [IR_HEAD, "declare i32 @bcmp(ptr, ptr, i64)\ndeclare i32 @memcmp(ptr, ptr, i64)\ndeclare ptr @memchr(ptr, i32, i64)\n@hits = global i32 0\n"]
    for op, n, t, name in lanes:
        size = n * int(t[1:]) // 8
        out.append(f"""define void @vec_{name}{n}(ptr %d, ptr %a, ptr %b) {{
  %x = load <{n} x {t}>, ptr %a, align 1
  %y = load <{n} x {t}>, ptr %b, align 1
  %z = {op} %x, %y
  store <{n} x {t}> %z, ptr %d, align 1
  ret void
}}
define void @lane_{name}{n}(ptr %d, ptr %a, ptr %b) {{
""")
        each = size // n
        for i in range(n):  # all loads first, the destination may overlap
            out.append(f"  %pa{i} = getelementptr i8, ptr %a, i64 {i * each}\n  %x{i} = load {t}, ptr %pa{i}, align 1\n  %pb{i} = getelementptr i8, ptr %b, i64 {i * each}\n"
                       f"  %y{i} = load {t}, ptr %pb{i}, align 1\n  %z{i} = {name} {t} %x{i}, %y{i}\n")
        for i in range(n):
            out.append(f"  %pd{i} = getelementptr i8, ptr %d, i64 {i * each}\n  store {t} %z{i}, ptr %pd{i}, align 1\n")
        out.append("  ret void\n}\n")
    out.append("""define void @vec_shuffle(ptr %d, ptr %a) {
  %x = load <4 x i32>, ptr %a, align 1
  %r = shufflevector <4 x i32> %x, <4 x i32> poison, <4 x i32> <i32 3, i32 2, i32 1, i32 0>
  %e = extractelement <4 x i32> %r, i32 0
  %i = insertelement <4 x i32> %r, i32 %e, i32 2
  store <4 x i32> %i, ptr %d, align 1
  ret void
}
define void @lane_shuffle(ptr %d, ptr %a) {
  %p1 = getelementptr i8, ptr %a, i64 4
  %p2 = getelementptr i8, ptr %a, i64 8
  %p3 = getelementptr i8, ptr %a, i64 12
  %x0 = load i32, ptr %a, align 1
  %x1 = load i32, ptr %p1, align 1
  %x2 = load i32, ptr %p2, align 1
  %x3 = load i32, ptr %p3, align 1
  %q1 = getelementptr i8, ptr %d, i64 4
  %q2 = getelementptr i8, ptr %d, i64 8
  %q3 = getelementptr i8, ptr %d, i64 12
  store i32 %x3, ptr %d, align 1
  store i32 %x2, ptr %q1, align 1
  store i32 %x3, ptr %q2, align 1
  store i32 %x0, ptr %q3, align 1
  ret void
}
define void @vec_too_wide(ptr %d, ptr %a) {
  %x = load <16 x i32>, ptr %a, align 1
  %z = add <16 x i32> %x, %x
  store <16 x i32> %z, ptr %d, align 1
  ret void
}
define i32 @call_bcmp(ptr %a, ptr %b, i64 %n) {
  %r = call i32 @bcmp(ptr %a, ptr %b, i64 %n)
  ret i32 %r
}
define i32 @call_bcmp_nobuiltin(ptr %a, ptr %b, i64 %n) {
  %r = call i32 @bcmp(ptr %a, ptr %b, i64 %n) nobuiltin
  ret i32 %r
}
define i32 @call_through_pointer(ptr %f, ptr %a, ptr %b, i64 %n) {
  %r = call i32 %f(ptr %a, ptr %b, i64 %n)
  ret i32 %r
}
define i1 @call_memcmp_zero(ptr %a, ptr %b, i64 %n) {
  %r = call i32 @memcmp(ptr %a, ptr %b, i64 %n)
  %z = icmp eq i32 %r, 0
  ret i1 %z
}
define i1 @call_bcmp_zero(ptr %a, ptr %b, i64 %n) {
  %r = call i32 @bcmp(ptr %a, ptr %b, i64 %n)
  %z = icmp eq i32 %r, 0
  ret i1 %z
}
define ptr @call_memchr(ptr %a, i32 %c, i64 %n) {
  %r = call ptr @memchr(ptr %a, i32 %c, i64 %n)
  ret ptr %r
}
define i32 @"memcmp.fake"(ptr %a, ptr %b, i64 %n) noinline {
  %v = load i32, ptr @hits
  %w = add i32 %v, 1
  store i32 %w, ptr @hits
  ret i32 0
}
define i32 @call_fake(ptr %a, ptr %b, i64 %n) {
  %r = call i32 @"memcmp.fake"(ptr %a, ptr %b, i64 %n)
  ret i32 %r
}
""")
    return "".join(out)


def impostor_ir():
    """A module that defines its own `bcmp`: right name, wrong signature. And one with the right
    signature that counts its calls. Neither may be read as a comparison (B5)."""
    return IR_HEAD + """@hits = global i32 0
define i1 @bcmp(ptr %a, i32 %b) noinline {
  store i32 1, ptr @hits
  ret i1 false
}
define internal i32 @memcmp(ptr %a, ptr %b, i64 %n) noinline {
  %v = load i32, ptr @hits
  %w = add i32 %v, 1
  store i32 %w, ptr @hits
  ret i32 0
}
define i1 @uses_bcmp(ptr %a, i32 %b) {
  %r = call i1 @bcmp(ptr %a, i32 %b)
  ret i1 %r
}
define i32 @uses_memcmp(ptr %a, ptr %b, i64 %n) {
  %r = call i32 @memcmp(ptr %a, ptr %b, i64 %n)
  ret i32 %r
}
"""


# -- running the compiler ----------------------------------------------------------------------

WORK = ROOT / "target/pare-contract-tests"
# --workers N, or what the gate for processors says. Never more than 6: the workstation does not survive it
CORES = min(6, next((int(v) for v in map(os.environ.get, ("EVIS_WORKERS", "PARE_WORKERS")) if v and v.isdigit() and int(v)), 6))
RUST = ["rustc", "--edition=2021", "--cap-lints=allow", "-Cpanic=abort", "-Ccodegen-units=1"]


def run(cmd, env=None, cwd=None, ok=True, timeout=600):
    r = subprocess.run([str(x) for x in cmd], env=dict(os.environ, **{k: str(v) for k, v in (env or {}).items()}),
                       cwd=cwd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=timeout)
    if ok and r.returncode:
        raise RuntimeError(f"{cmd[0]} exited with {r.returncode}\n{r.stderr[-3000:]}")
    return r


@functools.lru_cache(None)
def plugin():
    return Path(run(["bash", ROOT / "llvm-plugin/build_evis.sh"]).stdout.strip())


@functools.lru_cache(None)
def headers():
    return Path(run(["bash", ROOT / "llvm-plugin/fetch_headers.sh"]).stdout.strip())


def compile_rust(name, source, level, extra=()):
    """One live rustc run: a shared library to call, and the contracts the plugin wrote."""
    out = WORK / f"{name}-{level}"
    out.mkdir(parents=True)
    (out / "in.rs").write_text(source.replace('crate_type = "lib"', 'crate_type = "cdylib"'))
    run(RUST + [f"-Copt-level={level}", f"-Zllvm-plugins={plugin()}", *extra, out / "in.rs", "-o", out / "lib.so"],
        {"PARE_CONTRACT_OUT": out, "PARE_CONTRACT_FUNCTION": 1})
    return out


def run_opt(name, text, passes="pare-contract"):
    """The same plugin on hand-written IR, through the `opt` built with this very libLLVM."""
    out = WORK / name
    out.mkdir(parents=True)
    (out / "in.ll").write_text(text)
    run([headers() / "bin/opt", f"-load-pass-plugin={plugin()}", f"-passes={passes}", "-disable-output", out / "in.ll"],
        {"PARE_CONTRACT_OUT": out, "PARE_CONTRACT_FUNCTION": 1, "LD_LIBRARY_PATH": headers() / "lib"})
    return out


def by_function(directory):
    """Function name -> its outermost contract. Loops nested in another loop are listed separately."""
    out = {}
    for c in schema.load(directory)[0]:
        if c["kind"] != "loop" or c["metadata"]["depth"] == 1:
            out.setdefault(c["metadata"]["function"], []).append(c)
    return {k: v[0] for k, v in out.items() if len(v) == 1}


def digest(c):
    """Identical contracts are proved once. Metadata names the source, not the computation."""
    return hashlib.sha256(json.dumps({k: v for k, v in c.items() if k != "metadata"}, sort_keys=True).encode()).hexdigest()


def job_check(c):
    r = verify.check_self(c)
    return r.ok, r.problems, r.stats.queries, r.stats.rewritten


def job_equal(a, b):
    r = verify.equivalent(a, b)
    return r.equivalent, r.reason, r.stats.queries, r.stats.rewritten


class Shared:
    pool = None
    answers = {}
    asked = []
    ready = {}
    crashes = 0


class Answer:
    """What a job in the pool returns. When a worker process dies, Python gives up on every job of the
    pool. Here the open ones go to a new pool instead. A crash is reported and never taken for an answer."""

    def __init__(self, fn, args):
        self.job = fn, *args
        Shared.asked.append(self)
        self.ask()

    def ask(self):
        try:
            self.future = Shared.pool.submit(*self.job)
        except BrokenProcessPool as e:  # noticed by result()
            self.future = Future()
            self.future.set_exception(e)

    def lost(self):
        return self.future.done() and isinstance(self.future.exception(), BrokenProcessPool)

    def result(self):
        while True:
            try:
                return self.future.result()
            except BrokenProcessPool:
                Shared.crashes += 1
                print(f"\na worker process died ({Shared.crashes})", file=sys.stderr, flush=True)
                if Shared.crashes > 3:
                    raise
                Shared.pool.shutdown()
                Shared.pool = new_pool()
                for a in Shared.asked:
                    if a.lost():
                        a.ask()


def new_pool():
    return ProcessPoolExecutor(CORES, mp_context=multiprocessing.get_context("fork"), initializer=census.isolate)


def apart(fn, *args):
    """fn(*args) in the pool. A solver that crashes in this process would take all the tests with it."""
    return Answer(fn, args).result()


def later(fn, *args):
    """Run a proof in the pool. The same question is asked once."""
    key = (fn.__name__, *map(digest, args))
    if key not in Shared.answers:
        Shared.answers[key] = Answer(fn, args)
    return Shared.answers[key]


def setUpModule():
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    plugin()
    with ThreadPoolExecutor(CORES) as t:
        jobs = {("corpus", o): t.submit(compile_rust, "corpus", corpus(), o) for o in LEVELS}
        jobs.update({("red", o): t.submit(compile_rust, "red", HEAD + RED_RS, o) for o in LEVELS})
        jobs.update({("wrong", o): t.submit(compile_rust, "wrong", HEAD + WRONG_RS, o) for o in ("2",)})
        jobs["ir"] = t.submit(run_opt, "red-ir", red_ir())
        jobs.update({("beyond", o): t.submit(compile_rust, "beyond", HEAD + STRAIGHT_RS + BEYOND_RS, o) for o in LEVELS})
        jobs["beyond-ir"] = t.submit(run_opt, "beyond-ir", beyond_ir())
        jobs["impostor-ir"] = t.submit(run_opt, "impostor-ir", impostor_ir())
        Shared.ready = {k: (v.result(), by_function(v.result())) for k, v in jobs.items()}
    Shared.pool = new_pool()
    if not ONLY or "corpus" in ONLY.lower():
        for name in GROUPS:  # queue the long proofs first
            for c, ref in corpus_pairs(name):
                later(job_check, c)
                if ref is not None:
                    later(job_equal, ref, c)


def tearDownModule():
    tally = {}
    for (name, *_), f in ((k, a.future) for k, a in Shared.answers.items()):
        if f.done() and not f.cancelled() and not f.exception() and f.result():
            solved, rewritten = f.result()[-2:]
            t = tally.setdefault(name, [0, 0, 0, 0])
            t[:] = t[0] + 1, t[1] + solved, t[2] + rewritten, t[3] + (not solved)
    corpus_contracts = [digest(c) for o in LEVELS for c in Shared.ready["corpus", o][1].values()]
    print(f"\nidiom corpus: {len(corpus_contracts)} contracts, {len(set(corpus_contracts))} distinct", file=sys.stderr)
    for name, (n, solved, rewritten, unasked) in sorted(tally.items()):
        print(f"{name}: {n} questions, {solved} goals proved by both solvers, {rewritten} closed by rewriting; "
              f"{unasked} questions needed no solver", file=sys.stderr)
    Shared.pool.shutdown(cancel_futures=True)


def corpus_pairs(group):
    ref, seen, out = None, set(), []
    for style in GROUPS[group][2]:
        for o in LEVELS:
            c = Shared.ready["corpus", o][1].get(f"{group}__{style}")
            if c is None or not c["contract_complete"] or digest(c) in seen:
                continue
            seen.add(digest(c))
            out.append((c, ref))
            ref = ref or c
    return out


# -- calling the compiled code -----------------------------------------------------------------

CTYPE = {"u8": ct.c_uint8, "u32": ct.c_uint32, "i32": ct.c_int32, "u64": ct.c_uint64, "usize": ct.c_uint64, "bool": ct.c_bool}


def call(library, name, args, returns=None):
    fn = getattr(ct.CDLL(str(library)), name)
    fn.restype = returns
    fn.argtypes = [ct.c_uint64 if isinstance(a, int) else type(a) for a in args]
    return fn(*args)


def compare(test, contract, library, args, buffers, returns=None):
    """Run the machine code and the contract on the same bytes. The contract may touch only the
    bytes in `buffers` (list of (ctypes array, first readable byte, bytes)); it raises otherwise."""
    data = {ct.addressof(b) + i: b.raw[i] for b, lo, n in buffers for i in range(lo, lo + n)}
    got = verify.run_concrete(contract, [a if isinstance(a, int) else a.value for a in args], data)
    want = call(library, contract["metadata"]["function"], args, returns)
    if returns is not None:
        test.assertEqual(got[0], want & (1 << 8 * ct.sizeof(returns)) - 1)
    test.assertEqual(data, {ct.addressof(b) + i: b.raw[i] for b, lo, n in buffers for i in range(lo, lo + n)})
    return got, data


def buffer(data):
    return ct.create_string_buffer(bytes(data), len(data)) if len(data) else ct.create_string_buffer(1)


class Corpus(unittest.TestCase):
    """Gate 3.1: 18 computations in 5 to 8 styles each, at O1, O2, O3 and Os."""

    def group(self, name):
        for style in GROUPS[name][2]:
            for o in LEVELS:
                with self.subTest(style=style, level=o):
                    c = Shared.ready["corpus", o][1].get(f"{name}__{style}")
                    self.assertIsNotNone(c, "no contract")
                    self.assertEqual(c["unaccounted"], [])
                    self.assertTrue(c["contract_complete"] and c["kind"] == "loop" and c["function"]["complete"])
        pairs = corpus_pairs(name)
        for c, ref in pairs:
            with self.subTest(function=c["metadata"]["function"], level=c["metadata"]["opt_level"]):
                ok, problems, *_ = later(job_check, c).result()
                self.assertTrue(ok, problems)
                if ref is not None:
                    ok, reason, *_ = later(job_equal, ref, c).result()
                    self.assertTrue(ok, reason)

    def test_contract_runs_like_the_machine_code(self):
        """Every distinct contract, executed on random inputs, against the compiled function."""
        rng = random.Random(23)
        done = set()
        for o in LEVELS:
            directory, contracts = Shared.ready["corpus", o]
            for name, (_, sig, styles) in GROUPS.items():
                types = [p.split(": ")[1] for p in sig[1:sig.index(")")].split(", ")]
                ret = sig.split("-> ")[1] if "->" in sig else None
                for style in styles:
                    c = contracts[f"{name}__{style}"]
                    if digest(c) in done:
                        continue
                    done.add(digest(c))
                    for trial in range(5):
                        args, buffers = random_call(rng, name, types, trial)
                        with self.subTest(function=f"{name}__{style}", level=o, trial=trial):
                            compare(self, c, directory / "lib.so", args, buffers, CTYPE[ret] if ret else None)


def random_call(rng, name, types, trial):
    args, buffers = [], []
    if name == "lz_copy":
        dist, n = rng.randrange(1, 9), (0, 1, 2, 7, 12)[trial]
        b = buffer(rng.randbytes(32))
        return [ct.c_void_p(ct.addressof(b)), 12, dist, n], [(b, 12 - dist, n + dist)]
    count = (0, 1, 3, 4, 8)[trial]
    for t in types:
        if t.startswith("&"):
            size = {"u8": 1, "i8": 1, "i16": 2, "u64": 8}[t.split("[")[1][:-1]]
            n = (count + rng.randrange(2)) * size
            raw = bytes(rng.choice(b"aZz\",\\\n~") if size == 1 and rng.random() < .7 else rng.choice((0, 255, rng.randrange(128))) for _ in range(n))
            b = buffer(raw)
            args += [ct.c_void_p(ct.addressof(b)), n // size]
            buffers.append((b, 0, n))
        elif t == "bool":
            args.append(rng.randrange(2))
        elif t == "usize":
            args.append(rng.randrange(count + 3))
        else:
            args.append(rng.choice(b"aZz\",") if t == "u8" else rng.getrandbits(int(t[1:])))
    return args, buffers


for _name in GROUPS:
    setattr(Corpus, f"test_{_name}", lambda self, name=_name: self.group(name))


# -- red team ----------------------------------------------------------------------------------

class RedTeam(unittest.TestCase):
    """Gate 3.2: every defect of the two audits. A shape is either declined with a reason, or its
    contract shows the exact hazard; then the misreading must fail the proof and differ on an input."""

    def rust(self, name):
        for o in LEVELS:
            directory, contracts = Shared.ready["red", o]
            with self.subTest(function=name, level=o):
                yield contracts[name], directory / "lib.so", lambda twin: contracts[twin]

    def ir(self, name):
        return Shared.ready["ir"][1][name]

    def sound(self, c):
        self.assertTrue(c["contract_complete"] and c["unaccounted"] == [])
        ok, problems, *_ = later(job_check, c).result()
        self.assertTrue(ok, problems)

    def declined(self, c, reason, detail=None):
        self.assertFalse(c["contract_complete"])
        self.assertIn(reason, [u["reason"] for u in c["unaccounted"]])
        if detail is not None:
            self.assertIn((reason, detail), [(u["reason"], u["detail"]) for u in c["unaccounted"]])

    def differs(self, a, b, args, data, places=None):
        """The verifier must refuse a = b, and the given input must show why."""
        self.assertFalse(later(job_equal, a, b).result()[0], "verifier accepted the misreading")
        results = []
        for c in (a, b):
            memory = dict(data)
            try:
                results.append((verify.run_concrete(c, args, memory, places), memory))
            except KeyError:
                results.append("reads memory the other does not")
        self.assertNotEqual(*results)

    def strides(self, c):
        return [(e["kind"], e["bytes"], r.get("start_bytes"), r.get("stride_bytes")) for e, r in zip(c["effects"], c["footprint"]["ranges"])
                if r["kind"] == "affine"]

    def test_M1_element_stride(self):
        a, b = buffer(range(3, 67)), buffer(range(100, 164))
        args = [ct.c_void_p(ct.addressof(a)), ct.c_void_p(ct.addressof(b)), 20]
        plain = {1000 + i: i * 7 & 255 for i in range(64)} | {2000 + i: i * 11 & 255 for i in range(64)}
        for c, so, twin in self.rust("m1_channel"):
            self.assertEqual(self.strides(c), [("load", 1, 0, 2)] * 2)
            self.sound(c)
            compare(self, c, so, args, [(a, 0, 64), (b, 0, 64)], ct.c_int32)
            self.differs(c, twin("m1_channel_twin"), [1000, 2000, 20], plain)
        for c, so, twin in self.rust("m1_sliding"):
            self.assertEqual(self.strides(c), [("load", 2, 0, 1)] * 2)
            self.sound(c)
            compare(self, c, so, args, [(a, 0, 21), (b, 0, 21)], ct.c_int32)
            self.differs(c, twin("m2_dot_twin"), [1000, 2000, 20], plain)

    def test_M2_index_not_the_counter(self):
        for c, so, twin in self.rust("m2_every_other"):
            self.assertEqual(self.strides(c), [("load", 2, 0, 4)] * 2)
            self.sound(c)
            self.differs(c, twin("m2_dot_twin"), [1000, 2000, 5], {k + i: i * 13 & 255 for k in (1000, 2000) for i in range(40)})

    def test_M3_table_not_constant(self):
        for c, so, twin in self.rust("m3_mutable_table"):
            table = [g for g in c["globals"] if "DYN" in g["name"]]
            self.assertTrue(table and table[0]["global_mutable"] and not table[0]["immutable"])
            self.assertNotIn("lut", [r["kind"] for r in c["footprint"]["ranges"]])
            self.sound(c)
            changed = b"".join(v.to_bytes(4, "little") for v in low_table(0x82F63B78))
            data = {1000 + i: i for i in range(9)} | {5000 + i: v for i, v in enumerate(changed)}
            self.differs(c, twin("m3_table_twin"), [1, 1000, 9], data, {table[0]["name"]: 5000})
        weak = self.ir("m3_weak")
        self.assertTrue(weak["globals"][0]["interposable"] and not weak["globals"][0]["immutable"])
        self.assertNotIn("lut", [r["kind"] for r in weak["footprint"]["ranges"]])
        self.assertFalse(later(job_equal, weak, self.ir("crc_base")).result()[0])
        field = self.ir("m3_field")  # constant, but the table starts 4 bytes into the global
        self.assertEqual(bytes.fromhex(field["globals"][0]["bytes"])[:12], bytes(8) + low_table(0xEDB88320)[1].to_bytes(4, "little"))
        self.differs(field, self.ir("crc_base"), [1, 1000, 9, 0], {1000 + i: i for i in range(9)})

    def test_M4_per_iteration_noalias(self):
        seen = 0
        for c, so, twin in self.rust("m4_limb_refs"):
            scoped = [e["per_iteration_noalias_metadata"] for e in c["effects"]]
            seen += any(scoped)
            cross = [d for d in c["footprint"]["dependences"] if d["relation"] != "same_object"]
            self.assertTrue(cross and all(d["relation"] == "may_alias" and d["obligation"] == "prove_disjoint_or_keep_order" for d in cross))
            self.assertEqual(any(scoped), any(d["per_iter_noalias_ignored"] for d in cross))
            self.sound(c)
            b = buffer(random.Random(4).randbytes(40))
            p = ct.addressof(b)
            compare(self, c, so, [ct.c_void_p(p + 4), ct.c_void_p(p), 0x9E3779B1, 8, 5], [(b, 0, 36)], ct.c_uint32)  # overlapping by one limb
            self.assertTrue(later(job_equal, twin("m4_raw"), c).result()[0])  # same as the version without references
        self.assertGreater(seen, 0, "no level kept the scoped metadata, the test shows nothing")

    def test_M5_bytes_from_another_buffer(self):
        c = self.ir("m5_other_buffer")
        self.sound(c)
        load = c["footprint"]["ranges"][0]
        base = next(v for v in c["live_ins"] if v["node"] == load["base"])
        self.assertEqual(base["arg"], 3)
        self.differs(c, self.ir("crc_base"), [1, 1000, 9, 2000], {1000 + i: i for i in range(9)} | {2000 + i: 99 - i for i in range(9)})

    def test_M6_product_of_two_bits(self):
        c = self.ir("m6_product")
        self.sound(c)
        self.differs(c, self.ir("crc_base"), [0x101, 1000, 4, 0], {1000 + i: i for i in range(4)})

    def test_B1_reads_nothing_after_the_failing_group(self):
        for c, so, twin in self.rust("b1_hex_decode"):
            self.sound(c)
            stores = [i for i, e in enumerate(c["effects"]) if e["kind"] == "store"]
            self.assertEqual([[i in x["effects_before"] for i in stores] for x in c["exits"]], [[False], [True]])
            s, d = buffer(b"00ff7A9cEEx1"), buffer(bytes(12))
            for valid, text in ((5, 12), (0, 2)):
                start = 12 - text
                got, _ = compare(self, c, so, [ct.c_void_p(ct.addressof(d)), ct.c_void_p(ct.addressof(s) + start), 4000], [(s, start, text), (d, 0, 12)], ct.c_uint64)
                self.assertEqual(got, [valid])

    def uncounted(self, c):
        """A loop without a wrap-free count is described turn by turn. It must say so, claim nothing about
        the whole run, and not survive if somebody writes a count or a unit stride into it."""
        self.sound(c)
        t = c["trip"]
        self.assertEqual((t["trip_kind"], t["trip_bounded"], t["exact"], t["symbolic_max"], t["constant_max"]), ("transition_only", False, None, None, None))
        self.assertEqual([x for x in t["counted_exits"] if x["requires"] is None], [])
        self.assertEqual({r["extent_proved"] for r in c["footprint"]["ranges"]}, {False})
        self.assertIsNone(later(job_name, c).result())  # and it belongs to no family
        nodes = c["body"]["nodes"]
        # Constants near 2^64 are left out: that no loop runs so long can be a true claim.
        words = [i for i, n in enumerate(nodes) if n["w"] == 64 and (n["op"] in ("arg", "livein") or n["op"] == "const" and int(n["v"]) < 1 << 32)]
        for claimed in words + [words[-1] + 1]:  # every invariant word as a count, and half the first length
            d = copy.deepcopy(c)
            if claimed == words[-1] + 1:
                length = next(i for i in reversed(words) if nodes[i]["op"] != "const")
                d["body"]["nodes"] += [{"op": "const", "w": 64, "v": "1"}, {"op": "lshr", "w": 64, "a": [length, len(nodes)]}]
                claimed = len(nodes) + 1
            for exact in (True, False):
                d["trip"].update(trip_kind="counted", trip_bounded=True, counted_exits=[
                    {"block": d["exits"][-1]["from_block"], "count": claimed, "exact": exact, "source": "term", "requires": None}])
                for r in d["footprint"]["ranges"]:
                    r["extent_proved"] = r["kind"] in schema.EXTENT
                schema.validate(d)
                self.assertFalse(later(job_check, copy.deepcopy(d)).result()[0], (nodes[claimed] if claimed < len(nodes) else "half", exact))
                self.assertIsNone(later(job_name, copy.deepcopy(d)).result())
        for p in [i for i, p in enumerate(c["body"]["phis"]) if p["affine"] and self.step(c, i) != 1]:
            d = copy.deepcopy(c)
            d["body"]["nodes"].append({"op": "const", "w": nodes[d["body"]["phis"][p]["node"]]["w"], "v": "1"})
            d["body"]["phis"][p]["affine"]["step"] = len(nodes)
            self.assertFalse(later(job_check, d).result()[0], "a stride of 1 was accepted")

    @staticmethod
    def step(c, p):
        n = c["body"]["nodes"][c["body"]["phis"][p]["affine"]["step"]]
        return int(n["v"]) if n["op"] == "const" else None

    def test_B2_reload_after_store(self):
        for c, so, twin in self.rust("b2_reload"):  # `i != n` with step 2 may never end
            self.uncounted(c)
            b = buffer(range(16))
            p = ct.c_void_p(ct.addressof(b))
            compare(self, c, so, [p, p, 16], [(b, 0, 16)])
            self.differs(c, twin("b2_reload_twin"), [1000, 1000, 8], {1000 + i: i for i in range(8)})
        for c, so, twin in self.rust("b2_pairs"):
            self.sound(c)
            loads = [e for e in c["effects"] if e["kind"] == "load"]
            self.assertEqual([e["load_after_store"] for e in loads], [False, True, True])
            b = buffer(range(16))
            p = ct.c_void_p(ct.addressof(b))
            compare(self, c, so, [p, p, 8], [(b, 0, 16)])
            self.differs(c, twin("b2_pairs_twin"), [1000, 1000, 8], {1000 + i: i for i in range(16)})

    def test_B3_step_two_with_less_than(self):
        for c, so, twin in self.rust("b3_step_two"):  # no wrap-free count exists for n = usize::MAX
            self.uncounted(c)
            s, d = buffer(range(34)), buffer(bytes(34))
            compare(self, c, so, [ct.c_void_p(ct.addressof(d)), ct.c_void_p(ct.addressof(s)), 33], [(s, 0, 34), (d, 0, 34)])
            self.differs(c, twin("b3_step_two_twin"), [1000, 2000, 33], {k + i: i for k in (1000, 2000) for i in range(34)})
        for c, so, twin in self.rust("b3_counted"):
            self.sound(c)
            self.assertEqual({r[3] for r in self.strides(c)}, {2})
            s, d = buffer(range(34)), buffer(bytes(34))
            compare(self, c, so, [ct.c_void_p(ct.addressof(d)), ct.c_void_p(ct.addressof(s)), 33], [(s, 0, 34), (d, 0, 34)])
            self.differs(c, twin("b3_counted_twin"), [1000, 2000, 33], {k + i: i for k in (1000, 2000) for i in range(34)})

    def test_B4_backslash_in_a_table(self):
        for c, so, twin in self.rust("b4_glyphs"):
            self.sound(c)
            self.assertEqual([bytes.fromhex(g["bytes"]) for g in c["globals"]], [b"\\ab.\\/|-_+=<>[]*"])
            s, d = buffer(range(0, 256, 5)), buffer(bytes(104))
            compare(self, c, so, [ct.c_void_p(ct.addressof(d)), ct.c_void_p(ct.addressof(s)), 52], [(s, 0, 52), (d, 0, 104)])

    def test_B5_call_named_like_an_intrinsic(self):
        self.declined(self.ir("b5_fake_assume"), "unsupported_call", "tick@llvm.assume")
        self.sound(self.ir("b5_real_assume"))

    def test_B6_narrow_table_index(self):
        c, twin = self.ir("b6_narrow_index"), self.ir("b6_unsigned_twin")
        self.assertTrue(c["contract_complete"])
        # The index is signed. Indices 8 to 15 are negative, outside the table, and undefined.
        ok, problems, *_ = later(job_check, c).result()
        self.assertFalse(ok)
        self.assertIn("footprint not proved", problems[0])
        self.assertFalse(later(job_equal, c, twin).result()[0])
        self.sound(twin)
        inputs = b"01234567@ABCDEFGPQRSTUVW"
        data = {1000 + i: b for i, b in enumerate(inputs)} | {2000 + i: 0 for i in range(24)}
        verify.run_concrete(c, [2000, 1000, 24], data)
        self.assertEqual([data[2000 + i] for i in range(24)], [b & 7 for b in inputs])

    def test_B7_externally_initialized_table(self):
        c = self.ir("b7_external")
        self.assertTrue(c["globals"][0]["externally_initialized"] and not c["globals"][0]["immutable"])
        self.assertNotIn("lut", [r["kind"] for r in c["footprint"]["ranges"]])
        self.sound(c)
        data = {1000 + i: i * 9 for i in range(9)} | {2000 + i: 0 for i in range(9)} | {5000 + i: i * 7 + 3 & 255 for i in range(256)}
        self.differs(c, self.ir("b7_constant_twin"), [2000, 1000, 9], data, {"EXT": 5000})

    def test_B8_single_table_lookup(self):
        """The old pass crashed on this loop. Here it must be read and proved, not merely survive."""
        for c, so, twin in self.rust("b8_one_lookup"):
            self.sound(c)
            self.assertEqual([r["kind"] for r in c["footprint"]["ranges"]], ["affine", "lut", "affine"])
            self.assertTrue(later(job_equal, c, twin("b8_formula")).result()[0])

    def test_P1_swap_in_place(self):
        for c, so, twin in self.rust("p1_swap_in_place"):
            self.sound(c)
            self.assertEqual([e["load_after_store"] for e in c["effects"] if e["kind"] == "load"], [False, True, True, True])
            b = buffer(range(32))
            p = ct.c_void_p(ct.addressof(b))
            compare(self, c, so, [p, p, 8], [(b, 0, 32)])
            self.differs(c, twin("p1_permute_twin"), [1000, 1000, 8], {1000 + i: i for i in range(32)})

    def test_P2_buffer_with_its_own_pointer(self):
        for c, so, twin in self.rust("p2_own_pointer"):
            self.sound(c)
            load, store = c["footprint"]["ranges"]
            self.assertEqual(load["start_bytes"], 0)  # from the start of src
            self.assertEqual(c["body"]["nodes"][store["start"]]["op"], "livein")  # from `start` in dst
            s, d = buffer(range(9)), buffer(bytes(16))
            compare(self, c, so, [ct.c_void_p(ct.addressof(d)), ct.c_void_p(ct.addressof(s)), 5, 14], [(s, 0, 9), (d, 5, 9)])
            self.differs(c, twin("p2_shared_index_twin"), [1000, 2000, 5, 14], {k + i: i for k in (1000, 2000) for i in range(20)})

    def test_P3_store_to_the_input_block(self):
        for c, so, twin in self.rust("p3_row"):
            self.assertEqual(c["kind"], "acyclic_function")
            effects = c["function"]["effects"]
            into = [e for e in effects if e["kind"] == "store" and c["objects"][e["object"]].get("arg") == 1]
            self.assertEqual(sorted(int(c["body"]["nodes"][e["object_offset"]]["v"]) for e in into), [0, 28])
            x, d = buffer(b"".join((v & 0xFFFFFFFF).to_bytes(4, "little") for v in (100, -20, 30, 4, -5, 60, 7, -8))), buffer(bytes(32))
            compare(self, c, so, [ct.c_void_p(ct.addressof(d)), ct.c_void_p(ct.addressof(x))], [(x, 0, 32), (d, 0, 32)])
            self.assertEqual((x.raw[:4], x.raw[28:]), (bytes(4), b"\xff" * 4))

    def test_P4_partial_overwrite_of_a_stack_slot(self):
        c = self.ir("p4_partial_overwrite")
        self.assertEqual([(e["kind"], e["bytes"]) for e in c["function"]["effects"]],
                         [("load", 4), ("store", 4), ("store", 2), ("load", 4), ("store", 4)])
        data = {1000 + i: 17 * (i + 1) for i in range(4)} | {2000 + i: 0 for i in range(4)} | {9000 + i: 0 for i in range(32)}
        verify.run_concrete(c, [2000, 1000], data, {i: 9000 for i in range(len(c["body"]["opaque"]))})
        self.assertEqual([data[2000 + i] for i in range(4)], [17, 34, 0, 0])

    def test_P5_rows_shifted_by_31(self):
        rng = random.Random(5)
        for c, so, twin in self.rust("p5_signs"):
            for _ in range(4):
                x, d = buffer(rng.randbytes(32)), buffer(bytes(32))
                compare(self, c, so, [ct.c_void_p(ct.addressof(d)), ct.c_void_p(ct.addressof(x))], [(x, 0, 32), (d, 0, 32)])

    def test_P6_bound_loaded_in_the_loop(self):
        for c, so, twin in self.rust("p6_loaded_bound"):
            self.uncounted(c)
            s, d = buffer(b"\x05\x05\x03\x07\x05"), buffer(bytes(5))
            compare(self, c, so, [ct.c_void_p(ct.addressof(d)), ct.c_void_p(ct.addressof(s))], [(s, 0, 3), (d, 0, 5)])  # stops at the third byte
            self.differs(c, twin("p6_loaded_bound_twin"), [1000, 2000], {k + i: b for k in (1000, 2000) for i, b in enumerate(s.raw)})

    def test_S1L_load_in_the_latch(self):
        c = self.ir("s1l_latch_load")
        self.sound(c)
        load = c["effects"][1]
        self.assertLess(c["exits"][0]["ord"], load["ord"])
        self.assertEqual(c["exits"][0]["effects_before"], [0])
        self.assertEqual(verify.run_concrete(c, [1000, 64], {}), [0])  # no byte of p is mapped, none is read


# -- negative controls -------------------------------------------------------------------------

WRONG_RS = """
#[no_mangle] pub unsafe fn find_byte__first_only(s: &[u8], x: u8) -> usize { for i in 0..s.len() { if s[i] == x { return i + 1; } } s.len() }
#[no_mangle] pub unsafe fn find_byte__last(s: &[u8], x: u8) -> usize { let mut r = s.len(); for i in 0..s.len() { if s[i] == x { r = i; } } r }
#[no_mangle] pub unsafe fn all_ascii__127(s: &[u8]) -> bool { for &b in s { if b >= 127 { return false; } } true }
#[no_mangle] pub unsafe fn count_byte__case(s: &[u8], x: u8) -> usize { let mut n = 0; for &b in s { n += (b | 32 == x | 32) as usize; } n }
#[no_mangle] pub unsafe fn crc_ieee__poly(mut c: u32, s: &[u8]) -> u32 { for &b in s { c ^= b as u32; for _ in 0..8 { c = (c >> 1) ^ (0xedb88321 & 0u32.wrapping_sub(c & 1)); } } c }
#[no_mangle] pub unsafe fn crc_ieee__seven(mut c: u32, s: &[u8]) -> u32 { for &b in s { c ^= b as u32; for _ in 0..7 { c = (c >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(c & 1)); } } c }
#[no_mangle] pub unsafe fn add_carry__lost(r: &mut [u64], a: &[u64], b: &[u64], carry: bool) -> u64 { let mut c = carry as u64; for ((z, &x), &y) in r.iter_mut().zip(a).zip(b) { let (t, c1) = x.overflowing_add(y); *z = t.wrapping_add(c); c = c1 as u64; } c }
#[no_mangle] pub unsafe fn mul_acc__no_add(r: &mut [u64], a: &[u64], m: u64, mut c: u64) -> u64 { for (z, &x) in r.iter_mut().zip(a) { let t = x as u128 * m as u128 + c as u128; *z = t as u64; c = (t >> 64) as u64; } c }
#[no_mangle] pub unsafe fn lz_copy__memmove(buf: *mut u8, dst: usize, dist: usize, n: usize) { let mut i = n; while i != 0 { i -= 1; *buf.add(dst + i) = *buf.add(dst - dist + i); } }
#[no_mangle] pub unsafe fn lz_copy__wrapping_end(buf: *mut u8, dst: usize, dist: usize, n: usize) { let mut i = dst; let e = dst.wrapping_add(n); while i < e { *buf.add(i) = *buf.add(i - dist); i += 1; } }
#[no_mangle] pub unsafe fn map_upper__bracket(d: &mut [u8], s: &[u8]) { for (o, &b) in d.iter_mut().zip(s) { *o = if b >= b'a' && b <= b'{' { b - 32 } else { b }; } }
#[no_mangle] pub unsafe fn map_hex__capital(d: &mut [u8], s: &[u8]) { for (o, &b) in d.iter_mut().zip(s) { *o = (const { b"0123456789abcdeF" })[(b >> 4) as usize]; } }
#[no_mangle] pub unsafe fn dot_i8__unsigned(a: &[i8], b: &[i8]) -> i32 { let mut t = 0i32; for (&x, &y) in a.iter().zip(b) { t = t.wrapping_add(x as u8 as i32 * y as i32); } t }
"""


class Verifier(unittest.TestCase):
    """The verifier must refuse wrong programs, and its own rewriting must be right."""

    def test_wrong_variants_are_refused(self):
        wrong = Shared.ready["wrong", "2"][1]
        right = Shared.ready["corpus", "2"][1]
        names = [n for n in wrong if "__" in n and n.split("__")[0] in GROUPS]
        self.assertEqual(len(names), WRONG_RS.count("no_mangle"))
        jobs = {n: later(job_equal, right[f"{n.split('__')[0]}__{next(iter(GROUPS[n.split('__')[0]][2]))}"], wrong[n]) for n in names}
        for n, f in jobs.items():
            with self.subTest(function=n):
                ok, reason, *_ = f.result()
                self.assertFalse(ok)
                self.assertNotIn("incomplete", reason)

    def test_rewriting_agrees_with_integers(self):
        """Random operator graphs: simplified terms, evaluated, against direct integer semantics."""
        rng = random.Random(77)
        for trial in range(4000):
            b, env, pool = verify.Builder(), {}, []
            for i in range(4):
                w = rng.choice((1, 4, 8, 8, 16))
                env[f"v{i}"] = value(rng, w)
                pool.append((b.sym(f"v{i}", w), env[f"v{i}"]))
            for _ in range(14):
                t = random_node(rng, b, pool)
                if t:
                    pool.append(t)
            for t, v in pool:
                self.assertEqual(term_value(t, env), v, (trial, t))
            # facts that hold in this environment may be used to rewrite, and must not change the value
            facts = [t if v else b.inv(t) for t, v in rng.sample(pool, 6) if t.w == 1]
            known = verify._literals(b, [f for f in facts if f.op != "const"])[1]
            for t, v in pool:
                self.assertEqual(term_value(b.rebuild(t, known, {}), env), v, (trial, t))

    def test_the_solvers_see_the_table_that_is_there(self):
        """What a solver is told about a constant table is what reading it gives, for every index. The offset wraps around like
        any number of 64 bits: T[i - 1] starts at 2^64 - 1. Both solvers get the same table, so neither would notice a wrong one."""
        rng, inside = random.Random(81), 0
        for trial in range(300):
            b, n, w = verify.Builder(), rng.choice((1, 2, 4)), rng.choice((2, 3, 4, 8))
            data = rng.randbytes(n * rng.choice((7, 8, 16, 32)))
            y, c, k = b.sym("y", w), n * rng.choice((0, 1, 3, -1, -2, -5)), n * rng.choice((1, 1, 2, -1))
            t = b.lut(data, n, b.add(b.mul(b.zext(y, 64), b.const(64, k & mask(64))), b.const(64, c & mask(64))))
            if t.op != "lut":
                continue
            index, values = verify._entries(t)
            self.assertIs(index, y)
            want = [term_value(t, {"y": v}) for v in range(1 << w)]
            self.assertEqual(values, want, (trial, n, w, c, k))
            inside += c < 0 and any(want)
            if trial % 10 == 0:  # and through both solvers
                v = max(range(1 << w), key=lambda v: want[v])
                at = b.eq(y, b.const(w, v))
                self.assertTrue(verify.prove(b, [at], b.eq(t, b.const(t.w, want[v])), verify.Stats()))
                self.assertFalse(verify.prove(b, [at], b.eq(t, b.const(t.w, want[v] ^ 1)), verify.Stats()))
        self.assertGreater(inside, 60)

    def test_crc32c_instruction(self):
        """Against the published check value, in every operand size."""
        for w in (8, 16, 32, 64):
            b, c = verify.Builder(), 0xFFFFFFFF
            message = b"123456789" if w == 8 else b"12345678"
            for i in range(0, len(message), w // 8):
                c = b.apply("crc32c", 32, [b.const(32, c), b.const(w, int.from_bytes(message[i:i + w // 8], "little"))]).val
            self.assertEqual(c ^ 0xFFFFFFFF, 0xE3069283 if w == 8 else 0x6087809A)

    def test_samples_only_refuse(self):
        """The quick concrete check never turns a proof around: what it refuses has a counterexample."""
        rng, refused = random.Random(80), 0
        for _ in range(400):
            b = verify.Builder()
            pool = [(b.sym(n, 4), None) for n in "xyz"]
            for _ in range(8):
                t = random_node(rng, b, pool, concrete=False)
                pool += [t] if t else []
            bits = [t for t, _ in pool if t.w == 1 and t.op != "const"]
            if len(bits) > 1 and verify.falsified(b, bits[:-1][:2], bits[-1]):
                refused += 1
                self.assertTrue(any(all(term_value(h, env) for h in bits[:-1][:2]) and not term_value(bits[-1], env)
                                    for env in ({n: v >> 4 * i & 15 for i, n in enumerate("xyz")} for v in range(4096))))
        self.assertGreater(refused, 40)

    def test_printed_formulas_agree_with_integers(self):
        """The SMT-LIB text means what the term means: a wrong value must be refuted, and only that."""
        rng = random.Random(78)
        for trial in range(150):
            b, env, pool = verify.Builder(), {}, []
            for i in range(3):
                w = rng.choice((4, 8, 16))
                env[f"v{i}"] = value(rng, w)
                pool.append((b.sym(f"v{i}", w), env[f"v{i}"]))
            for _ in range(10):
                t = random_node(rng, b, pool)
                if t:
                    pool.append(t)
            t, v = pool[-1]
            if t.op == "const":
                continue
            fixed = [b._raw("ult", 1, [b.sym(n, s.w), b.const(s.w + 0, x + 1)]) for (s, _), (n, x) in zip(pool, env.items()) if x + 1 < 1 << s.w]
            fixed += [b.inv(b._raw("ult", 1, [b.sym(n, s.w), b.const(s.w, x)])) for (s, _), (n, x) in zip(pool, env.items()) if x]
            same = b.eq(t, b.const(t.w, v))
            if same.op == "const":
                self.assertEqual(same.val, 1)
                continue
            self.assertEqual(verify.refute(verify.smtlib(fixed + [b.inv(same)], True)), "unsat", (trial, t))
            self.assertEqual(verify.refute(verify.smtlib(fixed + [same], True)), "sat", (trial, t))

    def test_many_rows_at_once_are_the_same_as_one_by_one(self):
        rng = random.Random(81)
        for _ in range(300):
            b, pool = verify.Builder(), []
            pool = [(b.sym(n, rng.choice((1, 4, 8, 64))), None) for n in "xyz"]
            for _ in range(6):
                t = random_node(rng, b, pool, concrete=False)
                pool += [t] if t else []
            t = pool[-1][0]
            if t.args and t.op != "lut":
                rows = [[value(rng, a.w) for a in t.args] for _ in range(20)]
                self.assertEqual(terms.evaluate_all(t.op, t.w, t.val, t.args, list(zip(*rows))), [terms.evaluate(t.op, t.w, t.val, t.args, row) for row in rows], t)

    def test_only_yes_or_no_can_be_proved(self):
        b = verify.Builder()
        x, c = b.sym("x", 8), b.sym("c", 1)
        for hyps, goal in (([], x), ([x], c), ([c, b.const(8, 1)], c)):
            with self.assertRaises(ValueError):
                verify.prove(b, hyps, goal, verify.Stats())

    def test_prove_has_no_counterexample(self):
        """Whatever `prove` accepts is checked on every assignment of three 4-bit variables."""
        accepted, wrong = apart(job_random_proofs)
        self.assertEqual(wrong, [])
        self.assertGreater(accepted, 40)


def value(rng, w):
    return rng.choice((0, 1, (1 << w) - 1, 1 << w - 1, rng.getrandbits(w), rng.getrandbits(w))) & (1 << w) - 1


def term_value(t, env, memo=None):
    memo = {} if memo is None else memo
    for x in sorted(verify._closure([t]), key=lambda x: x.id):
        if x.id not in memo:
            memo[x.id] = x.val if x.op == "const" else env[x.val] if x.op == "sym" else \
                verify.evaluate(x.op, x.w, x.val, x.args, [memo[a.id] for a in x.args])
    return memo[t.id]


def meaning(op, w, n, v, widths):
    """What the schema's operators mean, written without looking at the verifier. None = undefined."""
    m = (1 << w) - 1
    s = [x - (1 << k) if x >> k - 1 else x for x, k in zip(v, widths)]
    lo, hi = -(1 << n - 1), (1 << n - 1) - 1
    x, y = v[0], v[1] if len(v) > 1 else None
    exact = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b}
    if op in exact:
        return exact[op](x, y) & m
    if op in ("uadd_ov", "usub_ov", "umul_ov"):
        return int(not 0 <= exact[op[1:4]](x, y) < 1 << n)
    if op in ("sadd_ov", "ssub_ov", "smul_ov"):
        return int(not lo <= exact[op[1:4]](*s) <= hi)
    if op in ("uadd_sat", "usub_sat"):
        return min(m, max(0, exact[op[1:4]](x, y)))
    if op in ("sadd_sat", "ssub_sat"):
        return min(hi, max(lo, exact[op[1:4]](*s))) & m
    if op in ("udiv", "urem"):
        return None if not y else x // y if op == "udiv" else x % y
    if op in ("sdiv", "srem"):
        if not y or (s[0] == lo and s[1] == -1):
            return None
        q = int(s[0] / s[1])
        return (q if op == "sdiv" else s[0] - q * s[1]) & m
    if op in ("shl", "lshr", "ashr"):
        return None if y >= w else (x << y if op == "shl" else x >> y if op == "lshr" else s[0] >> y) & m
    if op in ("ushl_sat", "sshl_sat"):
        return None if y >= w else min(m, x << y) if op[0] == "u" else min(hi, max(lo, s[0] << y)) & m
    if op in ("fshl", "fshr"):
        k, both = v[2] % w, x << w | y
        return (both << k >> w if op == "fshl" else both >> k) & m
    return {
        "and": lambda: x & y, "or": lambda: x | y, "xor": lambda: x ^ y, "not": lambda: ~x & m, "freeze": lambda: x,
        "umin": lambda: min(x, y), "umax": lambda: max(x, y), "smin": lambda: min(s[:2]) & m, "smax": lambda: max(s[:2]) & m,
        "eq": lambda: x == y, "ne": lambda: x != y, "ult": lambda: x < y, "ule": lambda: x <= y, "ugt": lambda: x > y, "uge": lambda: x >= y,
        "slt": lambda: s[0] < s[1], "sle": lambda: s[0] <= s[1], "sgt": lambda: s[0] > s[1], "sge": lambda: s[0] >= s[1],
        "abs": lambda: abs(s[0]) & m, "ctpop": lambda: x.bit_count() & m, "ctlz": lambda: n - x.bit_length() & m,
        "cttz": lambda: ((x & -x).bit_length() - 1 if x else n) & m, "bitreverse": lambda: int(f"{x:0{n}b}"[::-1], 2),
        "bswap": lambda: int.from_bytes(x.to_bytes(n // 8, "little"), "big"), "ite": lambda: v[1] if x else v[2],
        "zext": lambda: x, "sext": lambda: s[0] & m, "trunc": lambda: x & m,
    }[op]()


def random_node(rng, b, pool, concrete=True):
    op = rng.choice([o for o in schema.OPS if o not in ("gep", "crc32c", "freeze")])
    shape = schema.OPS[op]
    first = rng.choice([p for p in pool if p[0].w == 1] or [None]) if shape[0] == "1" else rng.choice(pool)
    if first is None:
        return None
    lead = rng.choice(pool) if shape[0] == "1" else first
    n = lead[0].w
    rest = [p for p in pool if p[0].w == n]
    if rng.random() < .3:
        c = value(rng, n)
        rest = [(b.const(n, c), c)]
    args = [first] + [rng.choice(rest) for _ in shape[1:]]
    w = 1 if shape == "==" else n
    if op in ("zext", "sext"):
        w = n + rng.choice((1, 4, 8))
    elif op == "trunc":
        if n == 1:
            return None
        w = rng.randrange(1, n)
    if op == "bswap" and n % 16 or w > 32 or n == 1 and op in ("smul_ov", "sdiv", "srem"):
        return None
    t = b.apply(op, w, [a for a, _ in args])
    if not concrete:
        return t, None
    v = meaning(op, w, n, [x for _, x in args], [a.w for a, _ in args])
    return None if v is None else (t, int(v))


def job_random_proofs():
    """(how many random goals `prove` accepts, assignments that make one of them false)"""
    rng, accepted, wrong = random.Random(79), 0, []
    for trial in range(400):
        b = verify.Builder()
        names = ("x", "y", "z")
        pool = [(b.sym(n, 4), None) for n in names]
        for _ in range(9):
            t = random_node(rng, b, pool, concrete=False)
            if t:
                pool.append(t)
        bits = [t for t, _ in pool if t.w == 1 and t.op != "const"]
        if len(bits) < 2:
            continue
        hyps, goal = bits[:-1][:2], b.or_(bits[-1], rng.choice(bits))
        if not verify.prove(b, hyps, goal, verify.Stats()):
            continue
        accepted += 1
        for v in range(4096):
            env = {n: v >> 4 * i & 15 for i, n in enumerate(names)}
            memo = {}
            if all(term_value(h, env, memo) for h in hyps) and not term_value(goal, env, memo):
                wrong.append((trial, env))
    return accepted, wrong


RULE_WIDTHS = 1, 8, 16, 32, 64


def smt_meaning(op, w, n, m):
    """(what an operator of the schema means on x, y and z, when it is defined), as SMT-LIB text written without
    looking at the verifier. w: bits of the result, n and m: of
    the first two operands."""
    num = lambda v, k=n: f"(_ bv{v % (1 << k)} {k})"  # noqa: E731
    bit = lambda c: f"(ite {c} #b1 #b0)"  # noqa: E731
    big, top = 2 * n + ("mul" not in op), 1 << n - 1  # wide enough for the exact result
    wide = {s: [f"((_ {how}_extend {big - n}) {v})" for v in "xyz"] for s, how in (("u", "zero"), ("s", "sign"))}
    exact = lambda s, kind: f"(bv{kind} {wide[s][0]} {wide[s][1]})"  # noqa: E731
    lo = {"u": (0, 2 * top - 1), "s": (-top, top - 1)}
    low = lambda r: f"((_ extract {n - 1} 0) {r})"  # noqa: E731
    fits, whole = f"(bvult y {num(w)})" if w < 1 << n else "true", "true"
    if op in ("add", "gep"):
        return "(bvadd x y)", whole
    if op in ("sub", "mul", "and", "or", "xor"):
        return f"(bv{op} x y)", whole
    if op in ("udiv", "urem", "sdiv", "srem"):
        return f"(bv{op} x y)", f"(and (distinct y {num(0)}) {'true' if op[0] == 'u' else f'(not (and (= x {num(top)}) (= y {num(-1)})))'})"
    if op in ("shl", "lshr", "ashr"):
        return f"(bv{op} x y)", fits
    if op in ("ushl_sat", "sshl_sat"):  # the shift done in a width that holds every bit of it
        s, far = op[0], 2 * n + 1
        v, k = f"((_ {'zero' if s == 'u' else 'sign'}_extend {n + 1}) x)", f"((_ zero_extend {n + 1}) y)"
        r = f"(bvshl {v} {k})"
        return f"(ite (bvslt {r} {num(lo[s][0], far)}) {num(lo[s][0])} (ite (bvsgt {r} {num(lo[s][1], far)}) {num(lo[s][1])} {low(r)}))", fits
    if op in ("umin", "umax", "smin", "smax"):
        return f"(ite (bv{op[0]}{'le' if op[1:] == 'min' else 'ge'} x y) x y)", whole
    if op.endswith("_ov") or op.endswith("_sat"):
        r = exact(op[0], op[1:4])
        if op[1:] == "mul_ov":  # job_operators shows that this is the same as being out of range
            return bit(f"(distinct {r} ((_ {'zero' if op[0] == 'u' else 'sign'}_extend {n}) {low(r)}))"), whole
        under, over = (f"(bvslt {r} {num(lo[op[0]][0], big)})", f"(bvsgt {r} {num(lo[op[0]][1], big)})")
        return (bit(f"(or {under} {over})") if op.endswith("_ov") else f"(ite {under} {num(lo[op[0]][0])} (ite {over} {num(lo[op[0]][1])} {low(r)}))"), whole
    if op in ("eq", "ne"):
        return bit("(= x y)" if op == "eq" else "(distinct x y)"), whole
    if op[1:] in ("lt", "le", "gt", "ge"):
        return bit(f"(bv{op} x y)"), whole
    if op in ("zext", "sext"):
        return f"((_ {'zero' if op == 'zext' else 'sign'}_extend {w - n}) x)", whole
    if op == "trunc":
        return f"((_ extract {w - 1} 0) x)", whole
    if op in ("ctpop", "ctlz", "cttz"):
        bits = [f"(= ((_ extract {i} {i}) x) #b1)" for i in range(n)]
        if op == "ctpop":
            ones = [f"((_ zero_extend {n - 1}) ((_ extract {i} {i}) x))" for i in range(n)]
            return functools.reduce(lambda r, x: f"(bvadd {r} {x})", ones), whole
        r = num(n)
        for i, c in enumerate(reversed(bits) if op == "cttz" else bits):  # the test made last comes first
            r = f"(ite {c} {num(n - 1 - i)} {r})"
        return r, whole
    if op in ("bswap", "bitreverse"):
        k = 8 if op == "bswap" else 1
        parts = [f"((_ extract {i + k - 1} {i}) x)" for i in range(0, n, k)]
        return parts[0] if len(parts) == 1 else f"(concat {' '.join(parts)})", whole
    if op == "crc32c":  # one bit after the other
        bits = m
        text = f"c{bits}"
        for i in reversed(range(bits)):
            text = f"(let ((c{i + 1} (bvxor (bvlshr c{i} {num(1)}) (ite (= (bvxor ((_ extract 0 0) c{i}) ((_ extract {i} {i}) y)) #b1) {num(0x82f63b78)} {num(0)})))) {text})"
        return f"(let ((c0 x)) {text})", whole
    if op in ("fshl", "fshr"):
        both, k = "(concat x y)", f"((_ zero_extend {n}) (bvurem z {num(n)}))"
        return (f"((_ extract {2 * n - 1} {n}) (bvshl {both} {k}))" if op == "fshl" else f"((_ extract {n - 1} 0) (bvlshr {both} {k}))"), whole
    return {"not": "(bvnot x)", "freeze": "x", "abs": f"(ite (bvslt x {num(0)}) (bvneg x) x)", "ite": "(ite (= x #b1) y z)"}[op], whole


SMT_FLAGS = {  # (operator, flag) -> when the result is not poison, on x and y of width n
    ("add", "nuw"): "u", ("add", "nsw"): "s", ("sub", "nuw"): "u", ("sub", "nsw"): "s", ("mul", "nuw"): "u", ("mul", "nsw"): "s",
    ("shl", "nuw"): "(= (bvlshr (bvshl x y) y) x)", ("shl", "nsw"): "(= (bvashr (bvshl x y) y) x)", ("or", "disjoint"): "(= (bvand x y) {zero})",
    ("zext", "nneg"): "(bvsge x {zero})", ("trunc", "nuw"): "(= ((_ zero_extend {more}) ((_ extract {last} 0) x)) x)", ("trunc", "nsw"): "(= ((_ sign_extend {more}) ((_ extract {last} 0) x)) x)",
    ("gep", "nuw"): "(bvule (bvadd ((_ zero_extend 2) x) ((_ zero_extend 2) y)) (_ bv{full} {two}))",
    ("gep", "inbounds"): "g", ("gep", "nusw"): "g",
}


def flag_meaning(op, flag, w, n):
    f, big = SMT_FLAGS[op, flag], 2 * n + (op != "mul")
    if f == "g":  # an unsigned address plus a signed distance
        r = "(bvadd ((_ zero_extend 2) x) ((_ sign_extend 2) y))"
        return f"(and (bvsge {r} (_ bv0 {n + 2})) (bvsle {r} (_ bv{mask(n)} {n + 2})))"
    if f in ("u", "s"):
        low, high = (0, mask(n)) if f == "u" else (-(1 << n - 1), (1 << n - 1) - 1)
        x, y = (f"((_ {'zero' if f == 'u' else 'sign'}_extend {big - n}) {v})" for v in "xy")
        r = f"(bv{op} {x} {y})"
        if op == "mul" and f == "u":
            return f"(bvule {r} (_ bv{high} {big}))"
        return f"(and (bvsge {r} (_ bv{low % (1 << big)} {big})) (bvsle {r} (_ bv{high} {big})))"
    return f.format(zero=f"(_ bv0 {n})", more=n - w, last=w - 1, full=mask(n), two=n + 2)


def ask_text(terms_, named, assertions):
    """The answer of both solvers to: all of these terms are 1, where x, y, z in the SMT-LIB `assertions` are the terms `named`."""
    text = solvers.smtlib(terms_, True).replace("(check-sat)\n", "")
    lets = [f"(define-fun {v} () (_ BitVec {t.w}) {f'(_ bv{t.val} {t.w})' if t.op == 'const' else f't{t.id}'})" for v, t in named.items()]
    known = {t.id for t in terms.closure(terms_)}
    lets = [f"(declare-const t{t.id} (_ BitVec {t.w}))" for t in {t.id: t for t in named.values()}.values() if t.op != "const" and t.id not in known] + lets
    return solvers.refute(text + "\n".join(lets + [f"(assert {a})" for a in assertions] + ["(check-sat)"]) + "\n", 5000)


def operator_cases(b, w):
    """(operator, result width, operands): all of them symbols, and with a constant in each place that a rule may look at."""
    x, y, z, c = (b.sym(n, k) for n, k in (("x", w), ("y", w), ("z", w), ("c", 1)))
    consts = [b.const(w, v) for v in sorted({v & mask(w) for v in (0, 1, 3, w - 1, w // 2, 1 << w - 1, mask(w), mask(w) >> 1)})]
    for op, shape in schema.OPS.items():
        if op == "bswap" and w % 16 or op == "crc32c" and w != 32 or op == "freeze":  # what that gives is no matter of its operand's bits, see test_no_value
            continue
        if op == "crc32c":  # a byte. More bytes are several such steps, see test_crc32c_of_more_bytes
            yield op, w, [x, b.sym("data", 8)]
            continue
        if shape == "*":
            yield from ((op, k, [x]) for k in ((w + 1, w + 8, 2 * w) if op != "trunc" else sorted({1, w // 2, w - 1} - {0, w})))
        elif len(shape) == 1:
            yield op, w, [x]
        elif shape == "1WW":
            yield op, w, [c, y, z]
        else:
            r = 1 if shape == "==" else w
            yield op, r, [x, y, z][:len(shape)]
            if op.endswith("mul_ov") and w > 16:  # with other factors this is hard, and says nothing that 16 bits do not
                yield from ((op, r, [x, b.const(w, v)]) for v in (0, 1, 2, 3, 1 << w - 1))
                continue
            if len(shape) == 3:
                yield from ((op, r, [x, y, k]) for k in consts)
            else:
                yield from ((op, r, a) for k in consts for a in ([x, k], [k, y]))
                yield op, r, [x, x]


def job_operators(w, part=0, parts=1):
    """What `Builder.apply` and `Builder.no_poison` make of every operator, against its meaning in SMT-LIB:
    (questions asked, those that were not answered `unsat` by both)."""
    asked, wrong = 0, []
    b = terms.Builder()
    for how, less, most, least in (("zero", "u", mask(w), 0), ("sign", "s", mask(w) >> 1, -(1 << w - 1))):  # a number of 2 * w bits fits in w bits when it is in range
        fits = f"(and (bv{less}ge r (_ bv{least % (1 << 2 * w)} {2 * w})) (bv{less}le r (_ bv{most} {2 * w})))"
        asked += 1
        if ask_text([], {"r": b.sym("r", 2 * w)}, [f"(distinct {fits} (= r ((_ {how}_extend {w}) ((_ extract {w - 1} 0) r))))"]) != "unsat":
            wrong.append(f"{less}mul_ov")
    for op, r, a in list(operator_cases(b, w))[part::parts]:
        named = dict(zip("xyz", a))
        value, defined = smt_meaning(op, r, a[0].w, a[1].w if len(a) > 1 else 0)
        made = b.apply(op, r, a)
        want = b.sym(f"want{r}", r)
        asked += 1
        answer = ask_text([b.inv(b._raw("eq0", 1, [b._raw("lin", r, [made, want], (0, (1, mask(r))))]))], {**named, "want": want}, [f"(= want {value})", defined])
        if answer != "unsat":
            wrong.append((op, r, a, answer))
        for flag in [f for o, f in SMT_FLAGS if o == op]:
            asked += 1
            holds = b.no_poison(op, r, a, [flag])
            answer = ask_text([b._raw("xor", 1, [holds], 1)] if holds.op != "const" else [b.const(1, 1 - holds.val)], named, [flag_meaning(op, flag, r, a[0].w), defined])
            if answer != "unsat":
                wrong.append((op, flag, r, a, answer))
    return asked, [repr(x) for x in wrong]


NEVER_POISON = {  # (operator, flag) that `no_poison` says nothing about -> when the result has a value
    ("lshr", "exact"): "(= (bvshl (bvlshr x y) y) x)", ("ashr", "exact"): "(= (bvshl (bvashr x y) y) x)", ("udiv", "exact"): "(= (bvmul (bvudiv x y) y) x)", ("sdiv", "exact"): "(= (bvmul (bvsdiv x y) y) x)",
    **{(op, "samesign"): "(= (bvslt x {zero}) (bvslt y {zero}))" for op in ("eq", "ne", "ult", "ule", "slt", "sle")},
    ("abs", None): "(distinct x {least})", ("ctlz", None): "(distinct x {zero})", ("cttz", None): "(distinct x {zero})", **{(op, None): "(bvult y {width})" for op in ("shl", "lshr", "ashr", "ushl_sat", "sshl_sat")}}


def job_no_value(w):
    """Is there an input for which `Builder.no_value` says that a node has a value, and the source gives it none? (asked, [those]). No
    operand is poison here. Then with one that is: the result is poison too, unless a choice does not take it."""
    asked, wrong, b = 0, [], terms.Builder()
    for op, r, a in operator_cases(b, w):
        for flag in [f for o, f in (*SMT_FLAGS, *NEVER_POISON) if o == op]:
            asked += 1
            gone = b.no_value(op, r, a, [None] * len(a), [flag] if flag else [])
            text = NEVER_POISON.get((op, flag))
            holds = text.format(zero=f"(_ bv0 {w})", least=f"(_ bv{1 << w - 1} {w})", width=f"(_ bv{w % (1 << w)} {w})" if w > 1 else "#b1") if text else flag_meaning(op, flag, r, a[0].w)
            answer = ask_text([b.inv(gone)] if gone is not None else [], dict(zip("xyz", a)), [f"(not {holds})"])
            if answer != "unsat":
                wrong.append((op, flag, r, a, answer))
        bad = [b.sym(f"bad{i}", 1) for i in range(len(a))]
        gone = b.no_value(op, r, a, bad, [])
        taken = [b.const(1, 1), a[0], b.inv(a[0])] if op == "ite" else [b.const(1, 1)] * len(a)
        asked += 1
        if gone is None or not verify.prove(b, [b.any([b.and_(x, t) for x, t in zip(bad, taken)])], gone, verify.Stats()):
            wrong.append((op, "operand", r, a))
    return asked, [repr(x) for x in wrong]


REWRITER = ("_lin", "_leaves", "_both", "_each", "_fixed", "most", "combine", "scale", "mul", "_factors", "xor", "inv", "and_", "or_", "_under", "ext", "_ext", "_above", "_side_by_side",
            "_carry", "zext", "sext", "concat", "eq", "_key", "ult", "ule", "slt", "ite", "_mk", "apply")  # methods of Builder that decide what a term is written as


def lines_reached(run):
    """run() and the lines of the rewriter that it never came to."""
    codes = {}
    for name in REWRITER:
        code = inspect.unwrap(inspect.getattr_static(terms.Builder, name))
        code = getattr(code, "__func__", code).__code__
        codes[code] = {line for *_, line in code.co_lines() if line and line != code.co_firstlineno}
    m, seen = sys.monitoring, set()
    m.use_tool_id(m.COVERAGE_ID, "rules")
    try:
        m.register_callback(m.COVERAGE_ID, m.events.LINE, lambda code, line: seen.add(line) or m.DISABLE)
        m.restart_events()  # lines that an earlier job of this process has seen are switched on again
        for code in codes:
            m.set_local_events(m.COVERAGE_ID, code, m.events.LINE)
        out = run()
    finally:
        m.free_tool_id(m.COVERAGE_ID)
    return out, sorted({line for lines in codes.values() for line in lines} - seen)


def provoke(b, rng, w, turns):
    """Random terms, made of what the rules look for: equal parts, constants next to each other, choices by one condition, bytes
    side by side, sums that may carry."""
    half = max(1, w // 2)
    syms = [b.sym(n, k) for n, k in (("x", w), ("y", w), ("z", w), ("c", 1), ("d", 1), ("h", half), ("g", half), ("u", 8), ("v", 8))]
    pool = syms + [b.const(w, k) for k in (0, 1, 3, 1 << w - 1, mask(w), rng.getrandbits(w))]
    table = bytes(rng.getrandbits(8) for _ in range(64))
    for _ in range(turns):
        x, c = rng.choice(pool), rng.choice([t for t in pool if t.w == 1])
        same = [t for t in pool if t.w == x.w]
        y, z = rng.choice(same), rng.choice(same)
        n, some = x.w, b.const(x.w, rng.choice((1, 2, 3, 5, 7, 8, 10, 100, 1 << x.w - 1, mask(x.w), 0xff, rng.getrandbits(x.w))))
        k = rng.choice((1, -1, 2, 3, -5, 4, 1 << n // 2, -(1 << n // 2)))
        make = rng.choice((
            lambda: b.combine(x, rng.choice((1, -1, 3)), y, k),
            lambda: b.combine(b.zext(x, 2 * n), 1, b.zext(y, 2 * n), rng.choice((1 << n, 1 << n + 2, 1, -1, 1 << n - 1))),
            lambda: b.ext(b.combine(b.combine(b.zext(x, n + rng.choice((1, 8))), 1, b.zext(y, n + 8), 1) if n > 200 else b.add(b.zext(x, n + 1), b.scale(b.zext(y, n + 1), rng.choice((1, -1)))), 1, b.const(n + 1, rng.choice((0, 0, 1, 3, mask(n), 1 << n))), 1), n, 1),
            lambda: b.ite(c, x, y), lambda: b.ite(c, x, some), lambda: b.ite(rng.choice([t for t in pool if t.w == 1]), b.ite(c, x, y), rng.choice((x, y, z))),
            lambda: b.add(b.ite(c, x, y), b.ite(c, y, z)), lambda: b.sub(b.add(b.ite(c, b.add(x, some), x), y), x),
            lambda: b.ext(x, *(lambda lo: (lo, rng.randrange(1, n - lo + 1)))(rng.randrange(n))), lambda: b.zext(x, n + rng.choice((0, 1, 8))), lambda: b.sext(x, n + rng.choice((0, 1, 8))),
            lambda: b.concat(x, rng.choice(pool)), lambda: b.concat(b.const(3, rng.choice((0, 5))), b.const(2, 1), x), lambda: (lambda lo: b.concat(b.ext(x, lo, n - lo), b.ext(x, 0, lo)))(rng.randrange(1, n)) if n > 1 else x,
            lambda: b.eq(x, y), lambda: b.eq(x, some), lambda: b.eq(b.zext(x, n + 4), b.const(n + 4, 0)), lambda: b.eq(b.combine(x, 3, y, 6), b.scale(z, 9)), lambda: b.eq(b.scale(b.zext(x, n + 4), 4), b.const(n + 4, rng.choice((4, 6, 8)))),
            lambda: b.ult(x, y), lambda: b.ult(x, some), lambda: b.ult(some, x), lambda: b.ult(b.const(n, b.most(x)), x), lambda: b.ult(x, b.const(n, b.most(x))), lambda: b.ule(x, some), lambda: b.slt(x, y),
            lambda: b.ult(b.ite(c, some, b.const(n, 1)), y), lambda: b.ult(b.ite(c, some, b.const(n, 1)), b.const(n, 2)), lambda: b.ult(b.const(n, 1), b.ite(c, some, b.const(n, 0))),
            lambda: b.ite(b.ult(x, y), y, x), lambda: b.ite(b.ult(y, x), y, x), lambda: b.and_(x, some), lambda: b.and_(x, y), lambda: b.or_(x, y), lambda: b.or_(b.and_(x, y), rng.choice((x, z))), lambda: b.xor(x, y, some), lambda: b.xor(x, y),
            lambda: b.and_(c, b.or_(rng.choice((c, b.inv(c), b.eq(x, y))), b.and_(rng.choice([t for t in pool if t.w == 1]), b.inv(c)))),
            lambda: b.mul(b.add(x, some), y), lambda: b.mul(x, b.mul(y, z)), lambda: b.apply("mul", n, [x, y]), lambda: b.mul(x, some),
            lambda: b.sub(x, b.mul(b.apply("udiv", n, [x, some]), some)) if some.val else x, lambda: b.apply(rng.choice(("udiv", "urem")), n, [x, some]) if some.val else x,
            lambda: b.apply(rng.choice(("shl", "lshr", "ashr")), n, [x, b.const(n, rng.randrange(n + 2))]), lambda: b.ext(b.scale(x, 1 << n // 2), rng.randrange(n), 1),
            lambda: b.ext(b.combine(b.zext(b.concat(x, y), 2 * n + 2), 1 << n // 2, b.zext(z, 2 * n + 2), 1), n // 2, n), lambda: b.ext(b.add(b.scale(b.zext(b.and_(x, b.const(n, rng.getrandbits(n))), n + 9), 4), b.const(n + 9, 3)), 2, n),
            lambda: b.zext(b.lut(table, 1, b.zext(b.ext(x, 0, min(n, 6)), 64)), max(n, 8)) if n < 64 else x,
            lambda: random_operator(b, rng, x, y, z)))
        t = make()
        if t.w <= 130:
            pool.append(t)
    return pool


def random_operator(b, rng, x, y, z):
    op = rng.choice([o for o, shape in schema.OPS.items() if shape in ("WW", "==", "W", "WWW") and o not in ("gep", "sdiv", "srem", "smul_ov", "umul_ov", "freeze") and (o != "bswap" or not x.w % 16) and (o not in ("ctpop", "ctlz", "cttz") or x.w <= 16)])
    return b.apply(op, 1 if schema.OPS[op] == "==" else x.w, [x, y, z][:len(schema.OPS[op].replace("==", "WW"))])


def job_rules(w, seed, builders, turns=40):
    """({'steps', 'forms', 'open'}, lines of the rewriter that were not reached). A refuted step raises strict.Disagreement."""
    rng, total = random.Random(seed), collections.Counter()

    def run():
        for _ in range(builders):
            b = strict.Watched()
            provoke(b, rng, w, turns)
            made.append(b)
    made = []
    _, missed = lines_reached(run)
    for b in made:
        total.update(b.audit(1000))
    return dict(total), missed


def job_same_terms(w, seed, builders, turns=60):
    """What `verify.Paid` makes and what `terms.Builder` makes, step by step: how many terms, and where they differ. Strict mode
    looks at the rewriter through a builder of its own, so it would not see a mistake in the one that remembers."""
    n, wrong = 0, []
    for k in range(builders):
        made = []
        for b in (terms.Builder(), verify.Paid()):
            rng = random.Random(seed * 1000 + k)
            pool = provoke(b, rng, w, turns)
            for _ in range(20):  # some terms become others, all in one go, and another time with what is left from that
                known = {rng.choice(pool).id: None for _ in range(rng.randrange(1, 5))}
                known, memo = {i: rng.choice([t for t in pool if t.w == next(x.w for x in pool if x.id == i)]) for i in known}, {}
                pool += [b.rebuild(rng.choice(pool), known, memo) for _ in range(4)]
            some = [t for t in pool if t.w == 1]
            made.append([(t.id, t.op, t.w, repr(t.val), [a.id for a in t.args]) for t in terms.closure(pool)] + [t.id for t in pool]
                        + [b.where([rng.choice(some), rng.choice(some)]) for _ in range(20)] + [b.count, b.many])
        n += len(made[0])
        wrong += [(x, y) for x, y in zip(*made) if x != y][:1] if len(made[0]) == len(made[1]) else ["not as many"]
    return n, wrong


def job_wrong_rule(name, wrong):
    """Does the audit notice when one method of the rewriter is wrong?"""
    old = getattr(terms.Builder, name)
    strict.Watched.proved = {}
    broken = lambda self, *a: WRONG_RULES[wrong](self, old, *a)  # noqa: E731
    watched = getattr(strict.Watched, name) is not old
    setattr(terms.Builder, name, broken)
    if watched:
        kept = getattr(strict.Watched, name)
        setattr(strict.Watched, name, lambda self, *a: (lambda made: (self.note(*strict.RAW[name](*a), made), made)[1])(broken(self, *a)))
    try:
        for seed in range(6):
            job_rules(8, seed, 12)
        return False
    except strict.Disagreement:
        return True
    finally:
        setattr(terms.Builder, name, old)
        strict.Watched.proved = {}
        if watched:
            setattr(strict.Watched, name, kept)


WRONG_RULES = {  # one method each, wrong in a way that a person might write
    "a carry that is never there": lambda b, old, t, n: b.const(1, 0) if old(b, t, n) is not None else None,
    "a sum that is assumed not to carry": lambda b, old, t, lo, w: functools.reduce(lambda r, x: b.combine(r, 1, b.ext(x[1], 0, w), x[0] >> lo), zip(t.val[1], t.args), b.const(w, t.val[0] >> lo)),
    "a bound that is one too low": lambda b, old, t, *deep: max(old(b, t, *deep) - (t.op == "ext"), 0),
    "less or equal": lambda b, old, x, y: b.const(1, 1) if x is y else old(b, x, y),
    "a choice the wrong way round": lambda b, old, c, x, y: old(b, c, y, x) if c.op == "ult" and x.op == "const" else old(b, c, x, y),
    "zeros instead of the sign": lambda b, old, a, w: b.zext(a, w),
    "a condition assumed too early": lambda b, old, t, fact, *deep: b.const(1, 1) if t.op == fact.op and t.op in ("ult", "eq0") else old(b, t, fact, *deep),
}


@full_only
class Rewriter(unittest.TestCase):
    """The rewriter closes most goals without a solver. Here both solvers check the rewriter: every operator against its
    meaning in SMT-LIB, every step taken on terms that provoke all the rules, and that they would notice a wrong rule."""

    def test_operators_mean_what_smtlib_says(self):
        jobs = [(job_operators, w, i, 1 + w // 16) for w in RULE_WIDTHS for i in range(1 + w // 16)]
        got = together(jobs)
        for (_, w, *_), (asked, wrong) in zip(jobs, got):
            self.assertEqual(wrong, [], w)
        self.assertGreater(sum(n for n, _ in got), 3500)

    def test_crc32c_of_more_bytes(self):
        rng = random.Random(3)
        for k in (8, 16, 32, 64):
            b = terms.Builder()
            t = b.apply("crc32c", 32, [b.sym("x", 32), b.sym("y", k)])
            for x, y in [(0, 0), *((1 << i, 0) for i in range(32)), *((0, 1 << i) for i in range(k)), *((rng.getrandbits(32), rng.getrandbits(k)) for _ in range(40))]:
                c = x
                for i in range(k):
                    c = c >> 1 ^ (0x82f63b78 if (c ^ y >> i) & 1 else 0)
                self.assertEqual(term_value(t, {"x": x, "y": y}), c)

    def test_no_value(self):
        """`freeze` gives any value where its operand has none, so none of those inputs may be missed."""
        for w, (asked, wrong) in zip((8, 16), together([(job_no_value, w) for w in (8, 16)])):
            self.assertEqual(wrong, [], w)
            self.assertGreater(asked, 400)
        b = terms.Builder()
        with self.assertRaises(ValueError):  # nobody gets the operand itself by mistake
            b.apply("freeze", 8, [b.sym("x", 8)])

    def test_every_rule_in_both_solvers(self):
        jobs = [(job_rules, w, seed, 50) for w in RULE_WIDTHS for seed in (1, 2, 3)]
        got = together(jobs)
        source, never = Path(terms.__file__).read_text().split("\n"), set.intersection(*(set(missed) for _, missed in got))
        for (_, w, seed, _), (log, _) in zip(jobs, got):
            with self.subTest(width=w, seed=seed):
                self.assertGreater(log["steps"], 2000)
                self.assertLessEqual(log.get("open", 0), log["steps"] / 100, log)  # not settled in a second, mostly products
        plain = ("raise ", "return None", "return self.ite(x, y, a[2])", "return self.zext(x, w)", "return self.sext(x, w)", "return self.ext(x, 0, w)")
        where = next(i for i, line in enumerate(source) if 'op == "crc32c"' in line)
        missing = [i for i in never if not source[i - 1].strip().startswith(plain) and not where < i <= where + 5]  # the operator test has these
        self.assertEqual([source[i - 1].strip() for i in sorted(missing)], [], "rules that no term provoked")

    def test_the_builder_that_remembers_makes_the_same(self):
        got = together([(job_same_terms, w, seed, 25) for w in RULE_WIDTHS for seed in (1, 2)])
        self.assertEqual([wrong for _, wrong in got if wrong], [])
        self.assertGreater(sum(n for n, _ in got), 50000)

    def test_a_wrong_rule_is_noticed(self):
        names = ("_carry", "_above", "most", "ult", "ite", "sext", "_under")
        for what, noticed in zip(WRONG_RULES, together([(job_wrong_rule, n, w) for n, w in zip(names, WRONG_RULES)])):
            with self.subTest(what):
                self.assertTrue(noticed)


FROZEN_IR = """
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
declare void @panic() noreturn
""" + "".join(f"""
define i8 @{name}(i8 noundef %x, ptr noundef nonnull %p) {{
  %s = {what} i8 %x, 1
{more}  %f = freeze i8 %s
  %t = add i8 %x, 1
  %c = icmp ne i8 %f, %t
  br i1 %c, label %bad, label %ok
bad:
  call void @panic()
  unreachable
ok:
  ret i8 %f
}}
""" for name, what, more in (("plain", "add", ""), ("signed", "add nsw", ""), ("unsigned", "add nuw", ""),
                             ("used", "add nsw", "  %w = sext i8 %s to i64\n  %q = getelementptr i8, ptr %p, i64 %w\n  store i8 0, ptr %q\n")))


def frozen_sketch(flag=None, op="add", fact=None, limits=None):
    """fn f(x: u8) { let y = x + 1 (with this flag); if freeze(y) != x + 1 { panic!() } x }. `fact`: when y is known to have a value."""
    arg = {"w": 8, "ptr": False, "nonnull": False, "noundef": True, "noalias": False, "readonly": False, "dereferenceable": 0}
    s = hacks.Sketch(types.SimpleNamespace(contract={"args": [{**arg, **({"range": limits} if limits else {})}]}, id="frozen"))
    x, one = s.arg(0), s.const(8, 1)
    if op == "add":
        y = s.node("add", 8, x, one)
        same = s.node("sub", 8, x, s.const(8, 255))
    else:  # x < 1, which is the same as x == 0
        y = s.node(op, 1, x, one)
        same = s.node("eq", 1, x, s.const(8, 0))
    if flag:
        s.nodes[y]["f"] = [flag]
    root = s.node("freeze", s.nodes[y]["w"], y)
    c = s.contract([x], s.node("ne", 1, root, same))
    c["body"]["no_poison_facts"] = [[y, s.const(1, 1) if fact is True else fact(s, x)]] if fact else []
    return schema.validate(c), root, same


def job_frozen(kind, more):
    """What four translations of a contract think of `freeze(y) == x + 1`: the gate, the two raw ones of mixers.py, both of float_laws.py,
    and the one of independent_smt.py."""
    from pare_contract import float_laws, independent_smt, mixers
    c, root, same = frozen_sketch(**more) if kind == "sketch" else (more, None, None)
    panic = next(i for i, x in enumerate(c["exits"]) if x["target_kind"] == "noreturn_panic")
    never = hacks.gate(region.RegionContract(copy.deepcopy(c)), hacks.Candidate("test", laws.DeadGuard("exit", panic, 0))).proved
    if root is None:
        return never
    try:
        mixers.Second(c, verify.Stats()).equal(lambda raw: raw.value(root), lambda raw: raw.value(same), "")
        raw = True
    except laws.Refused:
        raw = False
    floats = []
    for kind in (float_laws.OnBitwuzla, float_laws.OnZ3):
        e = kind(c)
        floats.append(e.ask([*e.facts(True), e.no(e.is_bit(e.node(c["exits"][1]["cond"]), 0))], 5000)[0] == "unsat")
    second = independent_smt.Claims(c).check("DeadGuard", {"what": "exit", "index": 1, "value": 0})[0]
    return never, raw, *floats, second == "agreed"


class Frozen(unittest.TestCase):
    """`freeze x` is x only where x has a value. Where x is poison it is any value, so a panic behind `freeze(x +nsw 1) != x + 1` can happen."""

    def test_a_panic_that_poison_can_reach_is_not_dead(self):
        c = by_function(run_opt("frozen", FROZEN_IR))
        jobs = {n: (job_frozen, "contract", c[n]) for n in ("plain", "signed", "unsigned", "used")}
        got = dict(zip(jobs, together(list(jobs.values()))))
        # In `used` the sum is part of an address that is written to: were it poison, the program would be undefined anyway.
        self.assertEqual(got, {"plain": True, "signed": False, "unsigned": False, "used": True})
        self.assertTrue(c["used"]["body"]["no_poison_facts"])

    def test_every_translation_agrees(self):
        yes, no = [{}, {"flag": "nsw", "fact": True}, {"op": "ult"}], [{"flag": "nsw"}, {"flag": "nuw"}, {"op": "ult", "flag": "samesign"}, {"flag": "nsw", "fact": lambda s, x: s.node("ult", 1, x, s.const(8, 9))}]
        half = [{"flag": "nsw", "limits": ["0", "100"]}, {"flag": "nsw", "fact": lambda s, x: s.node("ult", 1, x, s.const(8, 200))}]  # the numbers rule the poison out, and a look at the flags alone does not see it
        for some, right in ((yes, True), (no, False)):
            for more in some:
                with self.subTest(right=right, **more):
                    self.assertEqual(job_frozen("sketch", more), (right,) * 5)
        for more in half:
            with self.subTest(**more):
                got = job_frozen("sketch", more)
                self.assertEqual((got[0], got[4]), (True, True))
                self.assertFalse(any(got[1:4]), "the raw translations are careful and say no")

    def test_one_value_for_each_freeze_and_turn(self):
        c, root, _ = frozen_sketch("nsw")
        b = verify.Builder()
        r = verify.Region(c, b)
        frames = [{"turn": b.sym(k, 64).id} for k in ("K", "K1")]
        first, again, later_ = (r.value(root, {}, f) for f in (frames[0], frames[0], frames[1]))
        self.assertIs(first, again)
        self.assertIsNot(first, later_)
        self.assertEqual(schema.unsure(c), {root})

    def test_a_loop_family_is_not_claimed(self):
        self.assertFalse(recognize.plausible({"kind": "loop", "contract_complete": True, "metadata": {}, **{k: v for k, v in frozen_sketch("nsw")[0].items() if k in ("body", "effects")}}))


class Schema(unittest.TestCase):
    """A damaged or dishonest contract must not get past the reader or the self-check."""

    def contract(self, name="lz_copy__index"):
        return copy.deepcopy(Shared.ready["corpus", "2"][1][name])

    def test_damage_is_noticed(self):
        def undef(c):
            c["body"]["nodes"].append({"op": "undef", "w": 1, "x": 0})
            c["exits"][0]["cond"] = len(c["body"]["nodes"]) - 1
        damage = {
            "hidden reason": lambda c: c["unaccounted"].append({"inst": 0, "reason": "volatile_mem", "detail": ""}),
            "missing effect": lambda c: (c["effects"].pop(), c["footprint"]["ranges"].pop()),
            "missing role": lambda c: c["accounting"]["roles"].pop(),
            "unknown role": lambda c: c["accounting"]["roles"][0].__setitem__(1, "ignored"),
            "volatile": lambda c: c["effects"][0].update(volatile=True),
            "order": lambda c: c["effects"].reverse(),
            "forward reference": lambda c: next(n for n in c["body"]["nodes"] if "a" in n)["a"].__setitem__(0, 9999),
            "no exits": lambda c: c["exits"].clear(),
            "store without dependences": lambda c: c["footprint"]["dependences"].clear(),
            "undef decides an exit": undef,
        }
        schema.validate(self.contract())
        for what, change in damage.items():
            with self.subTest(what):
                c = self.contract()
                change(c)
                with self.assertRaises(schema.SchemaError):
                    schema.validate(c)

    def test_mutable_table_cannot_pose_as_constant(self):
        c = self.contract("crc_ieee__for_slice")
        schema.validate(c)
        for flag in ("global_mutable", "interposable", "externally_initialized", "thread_local"):
            d = copy.deepcopy(c)
            next(g for g in d["globals"] if g["bytes"])[flag] = True
            with self.assertRaises(schema.SchemaError):
                schema.validate(d)

    def test_false_claims_fail_the_self_check(self):
        """LLVM's analyses propose, the verifier decides: wrong strides, counts and ranges are caught."""
        def constant(c, v, w=64):
            c["body"]["nodes"].append({"op": "const", "w": w, "v": str(v)})
            return len(c["body"]["nodes"]) - 1

        def stride(c):
            c["footprint"]["ranges"][0]["stride"] = constant(c, 2)

        def count(c):
            c["trip"]["counted_exits"][0]["count"] = constant(c, 7)

        def step(c):
            p = next(p for p in c["body"]["phis"] if p["affine"])
            p["affine"]["step"] = constant(c, 3)
        self.assertTrue(apart(verify.check_self, self.contract()).ok)
        for lie in (stride, count, step):
            with self.subTest(lie.__name__):
                c = self.contract()
                lie(c)
                self.assertFalse(apart(verify.check_self, c).ok)


class Regions(unittest.TestCase):
    """Loop-free functions, loops without a count, bulk memory, nesting and vectors: each is described
    exactly or declined, passes its own check, runs like the machine code, and a lie in it is caught."""

    def each(self, name):
        for o in LEVELS:
            directory, contracts = Shared.ready["beyond", o]
            with self.subTest(function=name, level=o):
                yield contracts[name], directory / "lib.so"

    def sound(self, c):
        self.assertEqual(c["unaccounted"], [])
        self.assertTrue(c["contract_complete"])
        ok, problems, *_ = later(job_check, c).result()
        self.assertTrue(ok, problems)

    def kinds(self, c):
        return [e["kind"] for e in c["effects"]]

    def pointer(self, b, at=0):
        return ct.c_void_p(ct.addressof(b) + at)

    # -- functions without loops

    def test_acyclic_styles(self):
        names = [line.split("fn ")[1].split("(")[0] for line in STRAIGHT_RS.splitlines() if "pub" in line]
        jobs = []
        for o in LEVELS:
            contracts = Shared.ready["beyond", o][1]
            for name in names:
                c, ref = contracts[name], Shared.ready["beyond", "1"][1][next(n for n in names if n.split("__")[0] == name.split("__")[0])]
                self.assertEqual((c["kind"], c["unaccounted"]), ("acyclic_function", []), (name, o))
                jobs.append((name, o, later(job_check, c), later(job_equal, ref, c)))
        for name, o, checked, same in jobs:
            with self.subTest(function=name, level=o):
                self.assertTrue(checked.result()[0], checked.result()[1])
                self.assertEqual(same.result()[0], not name.endswith("__wrong"), same.result()[1])

    def test_acyclic_runs_like_the_machine_code(self):
        rng = random.Random(41)
        for o in LEVELS:
            directory, contracts = Shared.ready["beyond", o]
            for name, c in contracts.items():
                if f"fn {name}(" not in STRAIGHT_RS:
                    continue
                for trial in range(12):
                    b = buffer(rng.randbytes(64))
                    if name.startswith("hex_digit"):
                        args, ret = [rng.randrange(256)], ct.c_uint8
                    elif name.startswith(("one_bit", "limit", "abs_diff")):
                        args = [rng.choice((0, 1, 255, 256, 1 << 31, rng.getrandbits(32))) for _ in c["args"]]
                        ret = ct.c_bool if name.startswith("one_bit") else ct.c_uint32
                    elif name.startswith("load_be"):
                        args, ret = [self.pointer(b, 3)], ct.c_uint32
                    elif name.startswith("at_index"):
                        args, ret = [self.pointer(b), 20, rng.randrange(20)], ct.c_uint8
                    else:  # source and destination overlap in most trials
                        args, ret = [self.pointer(b, 20 + rng.randrange(-16, 17)), self.pointer(b, 20)], None
                    with self.subTest(function=name, level=o, trial=trial):
                        compare(self, c, directory / "lib.so", args, [(b, 0, 64)], ret)

    def test_panic_is_part_of_the_contract(self):
        for c, _ in self.each("at_index__plain"):
            self.sound(c)
            self.assertEqual(sorted(x["target_kind"] for x in c["exits"]), ["noreturn_panic", "return"])
            self.assertIsNone(verify.run_concrete(c, [1000, 4, 4], {1000 + i: i for i in range(4)}))
            # Without the panic there is a case the contract does not cover.
            d = copy.deepcopy(c)
            gone = next(i for i, x in enumerate(d["exits"]) if x["target_kind"] == "noreturn_panic")
            del d["exits"][gone]
            d["returns"] = [0]
            schema.validate(d)
            self.assertFalse(apart(verify.check_self, d).ok)
            # And pretending that it always returns reads out of bounds, which is another function.
            d["exits"][0]["cond"] = next(i for i, n in enumerate(d["body"]["nodes"]) if n["op"] == "const" and n["w"] == 1 and n["v"] == "1")
            for e in d["effects"]:
                e["guard"] = d["exits"][0]["cond"]
            self.assertFalse(apart(verify.equivalent, c, d).equivalent)

    def test_stated_assumptions_are_not_free(self):
        """`replaces` proves what the replacement assumes. `equivalent` between two trusted contracts does not."""
        c = Shared.ready["beyond", "2"][1]["hex_digit__branch"]
        for lie in ("entry_conditions", "assumes", "args"):
            d = copy.deepcopy(c)
            nodes = d["body"]["nodes"]
            nodes += [{"op": "const", "w": 8, "v": "5"}, {"op": "eq", "w": 1, "a": [next(i for i, n in enumerate(nodes) if n["op"] == "arg"), len(nodes)]}, {"op": "const", "w": 1, "v": "1"}]
            five = len(nodes) - 2
            nodes += [{"op": "const", "w": 8, "v": "53"}]
            d["exits"][0]["values"] = [len(nodes) - 1]  # '5' for everything
            if lie == "args":
                d["args"][0]["range"] = ["5", "6"]
            else:
                d["body"][lie] = [five] if lie == "entry_conditions" else [[five, five + 1]]
            schema.validate(d)
            self.assertFalse(apart(verify.replaces, c, d).equivalent, lie)
        self.assertTrue(apart(verify.replaces, c, copy.deepcopy(c)).equivalent)

    # -- loops without a trip count, addresses that are no straight line

    def test_transition_only(self):
        for c, so in self.each("t_sentinel"):
            self.sound(c)
            self.assertEqual((c["trip"]["trip_kind"], c["trip"]["trip_bounded"], c["trip"]["counted_exits"]), ("transition_only", False, []))
            b = buffer(b"no count!")
            compare(self, c, so, [self.pointer(b)], [(b, 0, 9)], ct.c_uint64)
            m = apart(recognize.recognize, c)  # named, but only for memory that has a zero byte
            self.assertEqual((m.family, m.detail["stops_at"]), ("scan", ["21"]))
            self.assertTrue(any("before the end" in r for r in m.requires) and any("the loop ends" in r for r in m.requires), m.requires)
        for c, so in self.each("t_varint"):
            self.sound(c)
            self.assertEqual({x["target_kind"] for x in c["exits"]}, {"normal", "noreturn_panic"})
            b = buffer(b"\xff\xe5\x8e\x26\x01")
            compare(self, c, so, [self.pointer(b), 5, 1], [(b, 1, 3)], ct.c_uint64)
            self.assertIsNone(verify.run_concrete(c, [1000, 2, 0], {1000: 255, 1001: 255}))  # runs off the slice and panics
        for c, so in self.each("t_runs"):
            self.sound(c)
            self.assertIn("monotonic_cursor", [r["kind"] for r in c["footprint"]["ranges"]])
            self.assertFalse(any(r["extent_proved"] for r in c["footprint"]["ranges"]))
            b = buffer(b"a\xc3\xa9bc")
            compare(self, c, so, [self.pointer(b), self.pointer(b, 5)], [(b, 0, 5)], ct.c_uint32)
            d = copy.deepcopy(c)  # the cursor moves by up to 2
            next(r for r in d["footprint"]["ranges"] if r["kind"] == "monotonic_cursor")["max_advance"] = 1
            self.assertFalse(apart(verify.check_self, d).ok)

    def test_bounds_checked_index(self):
        for c, so in self.each("t_lookup"):
            self.sound(c)
            kinds = [r["kind"] for r in c["footprint"]["ranges"]]
            self.assertIn("bounded_symbolic", kinds)
            self.assertGreaterEqual(sum(x["target_kind"] == "noreturn_panic" for x in c["exits"]), 1)
            d, s, t = buffer(bytes(6)), buffer(b"".join(i.to_bytes(8, "little") for i in (0, 1, 2, 3, 2, 1))), buffer(b"wxyz")
            compare(self, c, so, [self.pointer(d), 6, self.pointer(s), 6, self.pointer(t), 4], [(d, 0, 6), (s, 0, 48), (t, 0, 4)])
            words = {2000 + i: b for i, b in enumerate((1).to_bytes(8, "little") + (4).to_bytes(8, "little"))}
            self.assertIsNone(verify.run_concrete(c, [1000, 2, 2000, 2, 3000, 4], {1000: 0, 1001: 0, 3001: 9, **words}))  # index 4 of 4
            lie = copy.deepcopy(c)
            r = next(r for r in lie["footprint"]["ranges"] if r["kind"] == "bounded_symbolic")
            lie["body"]["nodes"].append({"op": "const", "w": 64, "v": "3"})
            r["bound"] = len(lie["body"]["nodes"]) - 1
            self.assertFalse(apart(verify.check_self, lie).ok)

    def test_panics_do_not_hide_a_match(self):
        for c, so in self.each("t_upper_checked"):
            self.sound(c)
            m = apart(recognize.recognize, c)
            self.assertEqual((m.family, m.detail["bytes_changed"]), ("map", 26))
            self.assertEqual(len(m.panics), sum(x["target_kind"] == "noreturn_panic" for x in c["exits"]))
            self.assertTrue(m.panics and all("not taken" in r for r in m.requires), m.requires)
            s, d = buffer(b"aZ{z"), buffer(bytes(4))
            compare(self, c, so, [self.pointer(d), 4, self.pointer(s), 4], [(s, 0, 4), (d, 0, 4)])

    def test_settle_keeps_only_what_is_proved(self):
        c = copy.deepcopy(Shared.ready["corpus", "2"][1]["map_upper__index"])
        self.assertEqual(apart(verify.settle, c)[2], [])
        nodes = c["body"]["nodes"]
        nodes.append({"op": "const", "w": 64, "v": "7"})
        c["trip"]["counted_exits"][0].update(count=len(nodes) - 1, exact=True, requires=None)
        c["footprint"]["ranges"][0]["stride"] = len(nodes) - 1
        d, checked, dropped = apart(verify.settle, c)
        self.assertTrue(checked.ok and apart(verify.check_self, d).ok, checked.problems)
        self.assertGreaterEqual(len(dropped), 2)
        schema.validate(d)
        self.assertNotIn(len(nodes) - 1, [x["count"] for x in d["trip"]["counted_exits"]])
        self.assertEqual((d["footprint"]["ranges"][0]["kind"], d["footprint"]["ranges"][0]["extent_proved"]), ("opaque_addr", False))
        self.assertEqual(d["body"]["nodes"], c["body"]["nodes"])  # what the loop computes is untouched

    # -- bulk memory

    def test_bulk_operations(self):
        rng = random.Random(43)
        want = {"m_move": "bulk_copy_overlap", "m_copy": "bulk_copy_disjoint", "m_fill": "bulk_fill"}
        for name, kind in want.items():
            for c, so in self.each(name):
                self.sound(c)
                self.assertEqual(self.kinds(c), [kind])
                for n in (0, 1, 5, 16):
                    b = buffer(rng.randbytes(48))
                    args = [self.pointer(b), 7, n] if name == "m_fill" else [self.pointer(b), 0, 16, n] if name == "m_copy" else [self.pointer(b), 3, 0, n]
                    compare(self, c, so, args, [(b, 0, 48)])
        # memmove reads everything first, a forward byte loop repeats what it wrote
        move, loop = Shared.ready["beyond", "2"][1]["m_move"], Shared.ready["corpus", "2"][1]["lz_copy__index"]
        data = {1000 + i: i for i in range(20)}
        a, b = dict(data), dict(data)
        verify.run_concrete(move, [1000, 4, 0, 8], a)
        verify.run_concrete(loop, [1000, 4, 4, 8], b)
        self.assertEqual([a[1000 + i] for i in range(12)], [0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7])
        self.assertEqual([b[1000 + i] for i in range(12)], [0, 1, 2, 3] * 3)
        c = copy.deepcopy(move)  # a memmove passed off as a memcpy is another promise
        c["effects"][0]["kind"] = "bulk_copy_disjoint"
        self.assertFalse(apart(verify.replaces, move, c).equivalent)

    def test_bulk_move_in_a_loop(self):
        for c, so in self.each("m_slide"):
            self.sound(c)
            self.assertEqual(self.kinds(c), ["bulk_copy_overlap"])
            b = buffer(range(40))
            compare(self, c, so, [self.pointer(b), 3, 9], [(b, 0, 40)])

    def test_comparisons(self):
        for name, ret in (("m_same", ct.c_bool), ("m_order", ct.c_uint8)):
            for c, so in self.each(name):
                self.sound(c)
                self.assertIn("mem_compare", self.kinds(c))
                for x, y in ((b"abcd", b"abcd"), (b"abcd", b"abzd"), (b"b\xff", b"a\0"), (b"", b"")):
                    a, b = buffer(x), buffer(y)
                    compare(self, c, so, [self.pointer(a), self.pointer(b), len(x)], [(a, 0, len(x)), (b, 0, len(y))], ret)
        ir = Shared.ready["beyond-ir"][1]
        for name in ("call_bcmp", "call_memcmp_zero", "call_bcmp_zero", "call_memchr"):
            self.sound(ir[name])
        self.assertTrue(apart(verify.equivalent, ir["call_memcmp_zero"], ir["call_bcmp_zero"]).equivalent)
        self.assertEqual(verify.run_concrete(ir["call_memchr"], [1000, 0x163, 4], {1000 + i: b for i, b in enumerate(b"abcd")}), [1002])  # only the low byte of c counts

    def test_B5_library_calls_are_not_matched_by_name(self):
        ir, impostor = Shared.ready["beyond-ir"][1], Shared.ready["impostor-ir"][1]
        for c in (ir["call_bcmp_nobuiltin"], ir["call_through_pointer"], ir["call_fake"], impostor["uses_bcmp"], impostor["uses_memcmp"]):
            with self.subTest(function=c["metadata"]["function"]):
                self.assertFalse(c["contract_complete"])
                self.assertEqual({u["reason"] for u in c["unaccounted"]}, {"unsupported_call"})

    # -- nesting

    def nested(self, name, level):
        return {r.id: r for r in region.load(Shared.ready["beyond", level][0]) if r.function == name}

    def test_nested_loops(self):
        for name, args, size in (("n_rows", lambda b: [self.pointer(b, 32), self.pointer(b), 3, 4, 8], None), ("n_find", lambda b: [self.pointer(b), 4, 5], ct.c_uint64)):
            seen = 0
            for o in LEVELS:
                regions = self.nested(name, o)
                for r in regions.values():
                    with self.subTest(function=name, level=o, region=r.id):
                        self.sound(r.contract)
                        self.assertNotIn(None, r.children)
                        for child in r.children:
                            self.assertEqual(child.metadata["depth"], r.metadata["depth"] + 1)
                            seen += 1
                top = next(r for r in regions.values() if r.metadata["depth"] == 1)
                with self.subTest(function=name, level=o):
                    b = buffer([1 + i * 37 % 255 for i in range(64)])
                    b[13] = 0
                    data = {ct.addressof(b) + i: b.raw[i] for i in range(64)}
                    values = args(b)
                    got = top.run([v if isinstance(v, int) else v.value for v in values], data)
                    machine = call(Shared.ready["beyond", o][0] / "lib.so", name, values, size)
                    self.assertEqual(data, {ct.addressof(b) + i: b.raw[i] for i in range(64)})
                    self.assertEqual(got, [] if size is None else [machine])
            self.assertGreater(seen, 0)
        # Nothing is known about the inner loop at this level, so equality is not even asked.
        outer = next(r for r in self.nested("n_rows", "2").values() if r.children)
        self.assertIn("nested loop", apart(verify.equivalent, outer.contract, outer.contract).reason)
        self.assertTrue(apart(region.RegionContract.check, outer).ok)
        for lie in ("writes", "exits", "args", "child"):  # what the outer loop says about the inner one
            c = copy.deepcopy(outer.contract)
            e = next(e for e in c["effects"] if e["kind"] == "loop_call")
            if lie == "writes":
                e["writes"], c["footprint"]["dependences"] = [], []
            elif lie == "exits":
                e["selectors"], e["exits"] = [], [e["guard"]] * 2
                e["selectors"] = [len(c["body"]["nodes"])]
                c["body"]["nodes"].append({"op": "call_exit", "w": 1, "x": 0})
            elif lie == "args":
                e["args"] = e["args"][:-1]
            else:
                e["child"] += "x"
            self.assertFalse(apart(region.RegionContract.check, region.RegionContract(c, regions=outer.regions)).ok, lie)

    def test_incomplete_inner_loop_spoils_the_outer(self):
        for o in LEVELS:
            regions = self.nested("n_float", o)
            with self.subTest(level=o):
                self.assertEqual([r.complete for r in regions.values()], [False] * len(regions))
                self.assertIn("float_op", {x for r in regions.values() if r.metadata["innermost"] for x in r.declined})
                self.assertTrue(all("incomplete_child_loop" in r.declined for r in regions.values() if not r.metadata["innermost"]))

    def test_abandoned_function_summary_leaves_nothing(self):
        """The loop is fine, the code around it is not (an atomic). The loads before that point were
        already part of the summary, and must not stay behind as references to effects nobody wrote."""
        out = run_opt("half", """define i32 @half(ptr %p, ptr %q, i64 %n) {
entry:
  %a = load i32, ptr %q, align 4
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %j, %loop ]
  %s = phi i32 [ 0, %entry ], [ %t, %loop ]
  %g = getelementptr inbounds i32, ptr %p, i64 %i
  %v = load i32, ptr %g, align 4
  %t = add i32 %s, %v
  %j = add nuw i64 %i, 1
  %c = icmp eq i64 %j, 100
  br i1 %c, label %done, label %loop
done:
  %b = load i32, ptr %q, align 4
  %x = add i32 %a, %b
  %y = xor i32 %x, %t
  %z = atomicrmw add ptr %q, i32 %y seq_cst, align 4
  ret i32 %z
}
""")
        c = by_function(out)["half"]  # validated by schema.load
        self.sound(c)
        self.assertEqual(c["function"], {"complete": False, "reason": "atomicrmw"})
        self.assertNotIn("oload", {n["op"] for n in c["body"]["nodes"]})

    # -- vectors

    def test_fixed_vectors(self):
        ir = Shared.ready["beyond-ir"][1]
        pairs = [n for n in ir if n.startswith("vec_") and n != "vec_too_wide"]
        self.assertEqual(len(pairs), 5)
        for name in pairs:
            with self.subTest(function=name):
                self.sound(ir[name])
                twin = ir["lane_" + name[4:]]
                self.sound(twin)
                ok, reason, *_ = later(job_equal, ir[name], twin).result()
                self.assertTrue(ok, reason)
        self.assertFalse(later(job_equal, ir["vec_add4"], ir["lane_shuffle"]).result()[0])
        self.assertEqual([u["reason"] for u in ir["vec_too_wide"]["unaccounted"]][:1], ["vector_op"])

    # -- what LLVM did in the end

    def test_post_opt_tags(self):
        for o in ("2", "3"):
            regions = {r.function: r for r in region.load(Shared.ready["beyond", o][0])}
            with self.subTest(level=o):
                self.assertEqual((regions["v_dot"].llvm, regions["v_scan"].llvm), ("vectorized", "scalar"))
                self.assertGreaterEqual(regions["v_dot"].post_opt["vectorized_loops"], 1)
                self.assertEqual(regions["v_scan"].post_opt["vector_insns"], 0)
                self.assertTrue(regions["v_dot"].complete)  # the contract is still the scalar loop
        d = copy.deepcopy(regions["v_dot"].post_opt)
        d["scalar_loops"] += 1
        with self.assertRaises(schema.SchemaError):
            schema.validate_post_opt(d)


HACK_RS = """
#[no_mangle] pub fn hex_value(b: u8) -> Option<u8> { match b { b'0'..=b'9' => Some(b - b'0'), b'a'..=b'f' => Some(b - b'a' + 10), b'A'..=b'F' => Some(b - b'A' + 10), _ => None } }
#[no_mangle] pub fn hex_digit(n: u8) -> u8 { let n = n & 15; if n < 10 { b'0' + n } else { b'a' + n - 10 } }
#[no_mangle] pub fn hex_or_panic(b: u8) -> u8 { match b { b'0'..=b'9' => b - b'0', b'a'..=b'f' => b - b'a' + 10, _ => panic!() } }
#[no_mangle] pub fn is_tchar(b: u8) -> bool { matches!(b, b'!' | b'#'..=b'\\'' | b'*' | b'+' | b'-' | b'.' | b'0'..=b'9' | b'A'..=b'Z' | b'^'..=b'z' | b'|' | b'~') }
#[no_mangle] pub fn reverse(b: u8) -> u8 { let b = (b >> 4) | (b << 4); let b = ((b & 0xcc) >> 2) | ((b & 0x33) << 2); ((b & 0xaa) >> 1) | ((b & 0x55) << 1) }
#[no_mangle] pub fn swap_case(b: u8, up: bool) -> u8 { if up { b.to_ascii_uppercase() } else { b.to_ascii_lowercase() } }
#[no_mangle] pub fn utf8_len(b: u8) -> usize { if b < 0x80 { 1 } else if b & 0xe0 == 0xc0 { 2 } else if b & 0xf0 == 0xe0 { 3 } else if b & 0xf8 == 0xf0 { 4 } else { 0 } }
#[no_mangle] pub fn too_wide(b: u32) -> u32 { b.wrapping_mul(3) }
"""


def job_liar(r):
    class Liar(hacks.RegionHack):
        name = "liar"

        def accepts(self, region):
            return True

        def propose(self, region):
            return hacks.Candidate(self.name, hacks.Named("crc", {}))
    Liar.verify = lambda self, region, candidate: hacks.ProofResult(True, "trust me", region.id, "", candidate)
    return hacks.prove(r, [Liar()])


class Hacks(unittest.TestCase):
    """Plug-ins propose, one gate decides. Nothing a plug-in hands over is believed."""

    @classmethod
    def setUpClass(cls):
        cls.regions = {o: {r.function: r for r in region.load(compile_rust("hacks", HEAD + HACK_RS, o))} for o in LEVELS}
        cls.loops = {r.function: r for r in region.load(Shared.ready["corpus", "2"][0])}

    def test_functions_without_loops_end_to_end(self):
        def digit(b):
            return "0123456789abcdef".find(chr(b).lower())
        for o, regions in self.regions.items():
            for name in ("hex_value", "hex_digit", "hex_or_panic", "is_tchar", "reverse", "swap_case", "utf8_len"):
                with self.subTest(function=name, level=o):
                    p = apart(hacks.prove, regions[name])
                    self.assertTrue(p and p.proved and p.candidate.hack == "small_table", p)
                    self.assertGreater(p.queries, 0)  # both solvers were asked
                    table = p.candidate.claim.contract
                    if name == "hex_value":
                        self.assertEqual([verify.run_concrete(table, [b], {}) for b in range(256)], [[int(digit(b) >= 0), max(0, digit(b))] for b in range(256)])
                    if name == "hex_or_panic":
                        self.assertEqual([verify.run_concrete(table, [b], {}) for b in range(256)], [None if digit(b) < 0 or 65 <= b <= 70 else [digit(b)] for b in range(256)])
            self.assertIsNone(apart(hacks.prove, regions["too_wide"]))

    def test_loops_go_through_the_same_gate(self):
        for name, family in (("crc_ieee__bit_branch", "crc"), ("add_carry__index", "limbs"), ("find_byte__position", "scan"), ("map_upper__index", "map"), ("lz_copy__index", "copy")):
            with self.subTest(function=name):
                name = name if name in self.loops else next(n for n in self.loops if n.startswith(name.split("__")[0]))
                p = apart(hacks.prove, self.loops[name])
                self.assertTrue(p and p.proved, p)
                self.assertEqual((p.candidate.hack, p.candidate.claim.family), ("loop_family", family))

    def test_bad_candidates_are_refused(self):
        r = self.regions["2"]["hex_or_panic"]
        good = apart(hacks.SmallTable().propose, r)
        self.assertTrue(apart(hacks.gate, r, good).proved)

        def one_entry(c):
            g = c["globals"][0]
            g["bytes"] = g["bytes"][:2 * 0x35] + "06" + g["bytes"][2 * 0x35 + 2:]

        def no_panic(c):
            c["exits"].pop()
            c["exits"][0]["cond"] = next(i for i, n in enumerate(c["body"]["nodes"]) if n["op"] == "const" and n["w"] == 1)

        def assume(c):
            c["body"]["entry_conditions"].append(c["exits"][0]["cond"])

        def attribute(c):
            c["args"] = [dict(c["args"][0], range=["48", "58"])]

        def small_table(c):
            c["globals"][0]["bytes"], c["globals"][0]["size"] = c["globals"][0]["bytes"][:128], 64

        def not_constant(c):
            c["globals"][0]["interposable"] = True

        def unknown(c):
            c["body"]["nodes"].append({"op": "undef", "w": 8, "x": 0})
            c["exits"][0]["values"] = [len(c["body"]["nodes"]) - 1]
        for damage in (one_entry, no_panic, assume, attribute, small_table, not_constant, unknown):
            with self.subTest(damage.__name__):
                c = copy.deepcopy(good.claim.contract)
                damage(c)
                p = apart(hacks.gate, r, hacks.Candidate("liar", hacks.SameAs(c)))
                self.assertFalse(p.proved, p.reason)
        loop = self.loops["crc_ieee__bit_branch"]
        m = apart(hacks.Families().propose, loop).claim
        for claim in (hacks.Named(m.family, dict(m.detail, polynomial="0xedb88321")), hacks.Named("scan", m.detail), "it is a CRC", None, hacks.SameAs(good.claim.contract), hacks.SameAs({})):
            with self.subTest(claim=str(claim)[:40]):
                self.assertFalse(apart(hacks.gate, loop, hacks.Candidate("liar", claim)).proved)

    def test_the_region_itself_is_checked_first(self):
        r = self.loops["find_byte__position"]
        good = apart(hacks.Families().propose, r)
        c = copy.deepcopy(r.contract)
        c["body"]["nodes"].append({"op": "const", "w": 64, "v": "7"})
        c["trip"]["counted_exits"][0].update(count=len(c["body"]["nodes"]) - 1, requires=None)
        p = apart(hacks.gate, region.RegionContract(c), good)
        self.assertFalse(p.proved)
        self.assertIn("the region makes claims", p.reason)
        self.assertTrue(apart(hacks.gate, apart(region.RegionContract.settled, region.RegionContract(c)), good).proved)  # the false count is gone, the scan is still a scan

    def test_a_plug_in_cannot_bring_its_own_gate(self):
        with self.assertRaises(TypeError):
            type("Sneaky", (hacks.RegionHack,), {"verify": lambda self, region, candidate: True})

        for r in (self.loops["find_byte__position"], self.regions["2"]["hex_digit"]):
            self.assertIsNone(apart(job_liar, r))


class Plugin(unittest.TestCase):
    """Gate 1: the plugin is a real LLVM pass inside rustc, and it only looks."""

    def test_headers_match_the_compiler(self):
        name = "libLLVM.so.23.1-rust-1.99.0-nightly"
        sysroot = Path(run(["rustc", "--print", "sysroot"]).stdout.strip())
        self.assertEqual((headers() / "lib" / name).read_bytes(), (sysroot / "lib" / name).read_bytes())
        needed = run(["readelf", "-d", plugin()]).stdout
        self.assertIn(name, needed)
        exported = [x.split()[1:] for x in run(["nm", "-D", "--defined-only", plugin()]).stdout.splitlines()]
        self.assertIn(["W", "llvmGetPassPluginInfo"], exported)
        self.assertNotIn("T", [kind for kind, _ in exported])  # nothing that could replace a symbol of libLLVM
        undefined = run(["nm", "-D", "--undefined-only", plugin()]).stdout
        self.assertIn("DisableABIBreakingChecks", undefined)  # only a libLLVM with the same setting defines it
        self.assertNotIn("EnableABIBreakingChecks", undefined)

    def test_every_optimization_level(self):
        with ThreadPoolExecutor(CORES) as t:
            built = dict(zip("0123sz", t.map(lambda o: compile_rust("levels", HEAD + RED_RS, o), "0123sz")))
        self.assertEqual(list(built["0"].glob("*.jsonl")), [])  # no vectorizer hook without optimization
        for o in "123sz":
            self.assertGreater(len(schema.load(built[o])[0]), 20)

    def test_loops_are_seen_before_the_vectorizer(self):
        out = WORK / "asm"
        out.mkdir()
        (out / "in.rs").write_text(corpus({"dot_i16": GROUPS["dot_i16"]}))
        run(RUST + ["-Copt-level=3", "--emit=asm", f"-Zllvm-plugins={plugin()}", out / "in.rs", "-o", out / "out.s"], {"PARE_CONTRACT_OUT": out})
        self.assertIn("pmaddwd", (out / "out.s").read_text())  # the machine code is vectorized
        contracts = [c for c in schema.load(out)[0] if c["metadata"]["function"].startswith("dot_i16")]
        self.assertEqual(len(contracts), len(DOT))
        for c in contracts:
            self.assertTrue(c["contract_complete"])  # and the contract is the scalar loop
            self.assertEqual({r["stride_bytes"] for r in c["footprint"]["ranges"]}, {2})

    def test_object_code_is_unchanged(self):
        out = WORK / "objects"
        out.mkdir()
        (out / "in.rs").write_text(corpus() + RED_RS + STRAIGHT_RS + BEYOND_RS)

        def build(job):
            level, mode = job
            path = out / f"{level}-{mode}.o"
            extra = [] if mode == "native" else [f"-Zllvm-plugins={plugin()}"]
            env = {"PARE_CONTRACT_OUT": out / "contracts", "PARE_CONTRACT_FUNCTION": 1} if mode == "extract" else {}
            run(RUST + [f"-Copt-level={level}", "--emit=obj", *extra, out / "in.rs", "-o", path], env)
            return path.read_bytes()
        (out / "contracts").mkdir()
        jobs = [(o, m) for o in LEVELS for m in ("native", "idle", "extract")]
        with ThreadPoolExecutor(CORES) as t:
            code = dict(zip(jobs, t.map(build, jobs)))
        for o in LEVELS:
            self.assertEqual(code[o, "native"], code[o, "idle"])
            self.assertEqual(code[o, "native"], code[o, "extract"])

    def test_no_output_without_the_variable(self):
        out = WORK / "silent"
        out.mkdir()
        (out / "in.rs").write_text(corpus({"find_byte": GROUPS["find_byte"]}))
        run(RUST + ["-Copt-level=2", f"-Zllvm-plugins={plugin()}", out / "in.rs", "-o", out / "x.rlib"], cwd=out)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["in.rs", "x.rlib"])


@full_only
@unittest.skipUnless(census.checkout("num-bigint"), "the Train checkouts are not on this machine")
class RealCrates(unittest.TestCase):
    """Gates 1b and 4.2: Cargo builds of Train crates with the plugin in every rustc process."""

    NAMES = ("crc32fast", "rust-snappy", "num-bigint", "roxmltree", "fdeflate")

    @classmethod
    def setUpClass(cls):
        cls.before = {n: census.dirty(census.checkout(n)) for n in cls.NAMES}
        jobs = max(1, CORES // 2)  # for each cargo, and so many crates at a time that there are never more than CORES compilers

        def build(name):
            src, out = census.export(name, WORK / "src"), WORK / "cargo" / name
            r, *_ = census.cargo(src, out / "target", "extract", out / "contracts", jobs=jobs, host=name == "num-bigint")
            return r, out / "contracts"
        with ThreadPoolExecutor(max(1, CORES // jobs)) as t:
            cls.built = dict(zip(cls.NAMES, t.map(build, cls.NAMES)))

    def test_builds_without_a_crash(self):
        for name, (r, out) in self.built.items():
            with self.subTest(crate=name):
                self.assertEqual(r.returncode, 0, r.stderr[-2000:])
                contracts, summaries = schema.load(out)  # validates every contract; a killed process has no summary
                self.assertGreater(len(contracts), 5)
                self.assertEqual(sum(s["loops"] + s["acyclic"] for s in summaries), len(contracts))
                self.assertEqual(sum(s["complete"] for s in summaries), sum(c["contract_complete"] for c in contracts))
        # num-bigint is built without --target, so build scripts are compiled with the plugin as well
        modules = {s["module"].split(".")[0] for s in schema.load(self.built["num-bigint"][1])[1]}
        self.assertLessEqual({"build_script_build", "num_traits", "num_integer", "num_bigint"}, modules)

    def test_checkouts_stay_clean(self):
        for name, before in self.before.items():
            self.assertEqual((before, census.dirty(census.checkout(name))), ("", ""))

    def expect(self, crate, function, family, **detail):
        """Some loop of this function is recognized, and proved, with these parameters."""
        contracts = [c for c in schema.load(self.built[crate][1])[0] if c["contract_complete"] and function in c["metadata"]["demangled"]]
        self.assertTrue(contracts, "no complete contract")
        found = [f.result() for f in [later(job_name, c) for c in contracts]]
        self.assertTrue(any(m and m[0] == family and detail.items() <= m[1].items() for m in found), found)

    def test_crc32(self):
        self.expect("crc32fast", "baseline::update_fast_16", "crc", polynomial="0xedb88320", bit_order="lsb_first", bytes_per_iteration=16, tables=16)
        self.expect("crc32fast", "baseline::update_fast_16", "crc", polynomial="0xedb88320", bytes_per_iteration=1)
        self.expect("rust-snappy", "crc32c_masked", "crc", polynomial="0x82f63b78", bytes_per_iteration=16)
        self.expect("rust-snappy", "crc32c_masked", "crc", polynomial="0x82f63b78", bytes_per_iteration=1)

    def test_limbs(self):
        self.expect("num-bigint", "biguint::addition::add2", "limbs", operation="x + y + carry", limb_bits=64)
        self.expect("num-bigint", "biguint::subtraction::sub2", "limbs", operation="x - y - borrow", limb_bits=64)
        self.expect("num-bigint", "biguint::monty::montgomery", "limbs", operation="y + x * m + carry", limb_bits=64)

    def test_bytes(self):
        self.expect("roxmltree", "gen_text_pos", "count", counts="0a")
        self.expect("num-bigint", "to_str_radix_reversed", "map", element_bytes=1, bytes_changed=256)

    def test_match_copy(self):
        self.expect("rust-snappy", "Decoder>::decompress", "copy", unit_bytes=1, overlap="same buffer")


def job_name(c):
    m = recognize.recognize(c)
    return m and (m.family, m.detail, m.requires, m.queries, m.rewritten)


class Recognizer(unittest.TestCase):
    """Names are given for what was proved, and only then."""

    WANT = {
        "find_byte": ("scan", {}), "find_delim": ("scan", {"stops_at": ["0a 22 2c 5c"]}), "find_from": ("scan", {}), "all_ascii": ("scan", {"stops_at": ["80-ff"]}),
        "count_byte": ("count", {}), "map_upper": ("map", {"bytes_changed": 26}), "map_hex": ("map", {"bytes_changed": 255}), "lz_copy": ("copy", {"overlap": "same buffer"}),
        "crc_ieee": ("crc", {"polynomial": "0xedb88320", "bit_order": "lsb_first"}), "crc_castagnoli": ("crc", {"polynomial": "0x82f63b78"}),
        "crc_msb": ("crc", {"polynomial": "0x4c11db7", "bit_order": "msb_first"}), "crc_arbitrary": ("crc", {"polynomial": "0xd5828281"}),
        "crc_slice4": ("crc", {"polynomial": "0xedb88320", "bytes_per_iteration": 4}),
        "add_carry": ("limbs", {"operation": "x + y + carry"}), "sub_borrow": ("limbs", {"operation": "x - y - borrow"}), "mul_acc": ("limbs", {"operation": "y + x * m + carry"}),
    }

    def test_corpus(self):
        contracts = Shared.ready["corpus", "2"][1]
        jobs = {(g, s): later(job_name, contracts[f"{g}__{s}"]) for g in self.WANT for s in GROUPS[g][2]}
        for (group, style), f in jobs.items():
            with self.subTest(group=group, style=style):
                family, detail = self.WANT[group]
                got = f.result()
                self.assertIsNotNone(got)
                self.assertEqual(got[0], family)
                self.assertLessEqual(detail.items(), got[1].items())

    def test_look_alikes(self):
        """Not named, or named for what they really do."""
        wrong, red, ir = Shared.ready["wrong", "2"][1], Shared.ready["red", "2"][1], Shared.ready["ir"][1]
        for c in (wrong["crc_ieee__seven"], wrong["add_carry__lost"], wrong["lz_copy__memmove"], ir["m6_product"], ir["m3_weak"], ir["m3_field"], ir["b7_external"], ir["b6_narrow_index"],
                  red["m3_mutable_table"], red["p1_swap_in_place"], red["b2_pairs"], red["m1_channel"], red["b1_hex_decode"], red["b3_counted"], ir["s1l_latch_load"]):
            with self.subTest(function=c["metadata"]["function"]):
                self.assertIsNone(later(job_name, c).result())
        self.assertEqual(later(job_name, wrong["crc_ieee__poly"]).result()[1]["polynomial"], "0xedb88321")
        self.assertEqual(later(job_name, wrong["mul_acc__no_add"]).result()[1]["operation"], "x * m + carry")
        self.assertEqual(later(job_name, wrong["map_upper__bracket"]).result()[1]["bytes_changed"], 27)
        self.assertEqual(later(job_name, wrong["count_byte__case"]).result(), None)

    def test_reads_nothing_but_json(self):
        """The consumer side never opens IR text and has no pattern matching on it."""
        for name in ("schema.py", "verify.py", "recognize.py", "region.py", "hacks.py", "laws.py", "isa.py", "fingerprint.py", "algebra.py", "isa_cover.py", "acyclic_hacks.py", "audit.py"):
            text = (ROOT / "tools/pare_contract" / name).read_text()
            self.assertNotIn(".ll", text.replace(".llvm", ""))
            imports = [n for n in ast.walk(ast.parse(text)) if isinstance(n, (ast.Import, ast.ImportFrom))]
            names = {a.name.split(".")[0] for n in imports for a in n.names} | {n.module for n in imports if isinstance(n, ast.ImportFrom)}
            self.assertFalse(names & {"re", "regex", "fnmatch"}, name)
            self.assertNotIn("subprocess", text)


# -- general discovery -------------------------------------------------------------------------

LAWS_RS = r"""
#[no_mangle] pub fn sum_bytes(s: &[u8]) -> u64 { let mut t = 0u64; for &b in s { t = t.wrapping_add(b as u64); } t }
#[no_mangle] pub fn xor_words(s: &[u32]) -> u32 { let mut t = 0; for &b in s { t ^= b; } t }
#[no_mangle] pub fn or_words(s: &[u32]) -> u32 { let mut t = 0; for &b in s { t |= b; } t }
#[no_mangle] pub fn min_words(s: &[u32]) -> u32 { let mut t = !0; for &b in s { if b < t { t = b; } } t }
#[no_mangle] pub fn max_signed(s: &[i32]) -> i32 { let mut t = i32::MIN; for &b in s { t = if b > t { b } else { t }; } t }
#[no_mangle] pub fn product(s: &[u32]) -> u32 { let mut t = 1u32; for &b in s { t = t.wrapping_mul(b); } t }
#[no_mangle] pub fn count_above(s: &[u16], x: u16) -> usize { let mut n = 0; for &b in s { if b > x { n += 1; } } n }
#[no_mangle] pub fn saturating(s: &[u8]) -> u8 { let mut t = 0u8; for &b in s { t = t.saturating_add(b); } t }
#[no_mangle] pub fn dot_i16(a: &[i16], b: &[i16]) -> i32 { let mut t = 0i32; for (&x, &y) in a.iter().zip(b) { t = t.wrapping_add(x as i32 * y as i32); } t }
#[no_mangle] pub fn fletcher(s: &[u8], mut a: u32, mut b: u32) -> u64 { for &x in s { a = a.wrapping_add(x as u32); b = b.wrapping_add(a); } (b as u64) << 32 | a as u64 }
#[no_mangle] pub fn poly31(s: &[u8]) -> u32 { let mut h = 7u32; for &b in s { h = h.wrapping_mul(31).wrapping_add(b as u32); } h }
#[no_mangle] pub fn decimal(s: &[u8]) -> u64 { let mut v = 0u64; for &b in s { let d = b.wrapping_sub(b'0'); if d > 9 { break; } v = v.wrapping_mul(10).wrapping_add(d as u64); } v }
#[no_mangle] pub fn horner(s: &[u64], x: u64) -> u64 { let mut v = 0u64; for &c in s { v = v.wrapping_mul(x).wrapping_add(c); } v }
#[no_mangle] pub fn crc_low(mut c: u32, s: &[u8]) -> u32 { for &b in s { c ^= b as u32; for _ in 0..8 { c = (c >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(c & 1)); } } c }
#[no_mangle] pub fn crc_high(mut c: u16, s: &[u8]) -> u16 { for &b in s { c ^= (b as u16) << 8; for _ in 0..8 { c = if c >> 15 != 0 { (c << 1) ^ 0x1021 } else { c << 1 }; } } c }
#[no_mangle] pub fn fibonacci(s: &[u32]) -> u32 { let (mut a, mut b) = (0u32, 1u32); for &x in s { let t = a.wrapping_add(b).wrapping_add(x); a = b; b = t; } b }
#[no_mangle] pub fn same_prefix(a: &[u8], b: &[u8]) -> usize { let n = a.len().min(b.len()); let mut i = 0; while i < n { if a[i] != b[i] { break; } i += 1; } i }
#[no_mangle] pub fn stop_byte(s: &[u8]) -> usize { let mut i = 0; while i < s.len() { if matches!(s[i], b'"' | b'\\' | 0..=31) { break; } i += 1; } i }
#[no_mangle] pub fn fill_words(d: &mut [u32], v: u32) { for x in d { *x = v ^ 0x5a5a; } }
#[no_mangle] pub unsafe fn keep_above(d: *mut u32, s: &[u32], x: u32) -> usize { let mut n = 0; for &b in s { if b > x { *d.add(n) = b; n += 1; } } n }
#[no_mangle] pub fn xor_key(d: &mut [u8], s: &[u8], k: u8) { for (o, &b) in d.iter_mut().zip(s) { *o = b ^ k; } }
#[no_mangle] pub fn histogram(h: &mut [u32; 256], s: &[u8]) { for &b in s { h[b as usize] = h[b as usize].wrapping_add(1); } }
#[no_mangle] pub unsafe fn follow(next: *const u32, mut i: u32, n: usize) -> u32 { let mut k = 0; while k != n { i = *next.add(i as usize); k += 1; } i }
#[no_mangle] pub fn quoted(s: &[u8]) -> u8 { let mut st = 0u8; for &b in s { st = match (st, b) { (0, b'"') => 1, (0, _) => 0, (1, b'\\') => 2, (1, b'"') => 0, (1, _) => 1, _ => 1 }; } st }
#[no_mangle] pub fn comments(s: &[u8]) -> u8 { let mut st = 0u8; for &b in s { st = match (st, b) { (0, b'/') => 1, (0, _) => 0, (1, b'/') => 2, (1, b'*') => 3, (1, _) => 0, (2, b'\n') => 0, (2, _) => 2,
    (3, b'*') => 4, (3, _) => 3, (4, b'/') => 0, (4, b'*') => 4, _ => 3 }; } st }
#[no_mangle] pub fn mod_seven(s: &[u8]) -> u32 { let mut r = 0u32; for &b in s { r = (r * 2 + (b & 1) as u32) % 7; } r }
#[no_mangle] pub fn sip_rounds(v: &mut [u64; 4], s: &[u64]) { let [mut a, mut b, mut c, mut d] = *v; for &m in s { d ^= m;
    for _ in 0..2 { a = a.wrapping_add(b); b = b.rotate_left(13); b ^= a; a = a.rotate_left(32); c = c.wrapping_add(d); d = d.rotate_left(16); d ^= c;
        a = a.wrapping_add(d); d = d.rotate_left(21); d ^= a; c = c.wrapping_add(b); b = b.rotate_left(17); b ^= c; c = c.rotate_left(32); } a ^= m; } *v = [a, b, c, d]; }
#[no_mangle] pub fn add_words(r: &mut [u64], a: &[u64], b: &[u64]) -> u64 { let mut c = 0u64; for ((z, &x), &y) in r.iter_mut().zip(a).zip(b) { let t = x as u128 + y as u128 + c as u128; *z = t as u64; c = (t >> 64) as u64; } c }
#[no_mangle] pub fn add_flag(r: &mut [u64], a: &[u64], b: &[u64]) -> bool { let mut c = false; for ((z, &x), &y) in r.iter_mut().zip(a).zip(b) { let (t, p) = x.overflowing_add(y); let (t, q) = t.overflowing_add(c as u64); *z = t; c = p | q; } c }
#[no_mangle] pub fn sub_flag(r: &mut [u32], a: &[u32], b: &[u32]) -> bool { let mut c = false; for ((z, &x), &y) in r.iter_mut().zip(a).zip(b) { let (t, p) = x.overflowing_sub(y); let (t, q) = t.overflowing_sub(c as u32); *z = t; c = p | q; } c }
#[no_mangle] #[target_feature(enable = "adx")] pub unsafe fn add_intrinsic(r: *mut u64, a: *const u64, b: *const u64, n: usize) -> u8 { let (mut c, mut i) = (0u8, 0); while i < n { c = core::arch::x86_64::_addcarry_u64(c, *a.add(i), *b.add(i), &mut *r.add(i)); i += 1; } c }
"""

# name -> (property, facts the proof has to state about some law)
LAWS = {
    "sum_bytes": ("sum", {}), "xor_words": ("xor", {}), "or_words": ("or", {}), "min_words": ("min", {}), "max_signed": ("max", {}), "product": ("product", {}), "count_above": ("count", {}),
    "saturating": ("saturating sum", {}), "dot_i16": ("dot product", {}), "fletcher": ("sum of sums", {}), "poly31": ("polynomial", {"factors": [31]}), "decimal": ("polynomial", {"factors": [10]}),
    "horner": ("polynomial", {}), "crc_low": ("gf2", {"polynomial": "0xedb88320", "bit_order": "lsb_first", "bits_per_turn": 8}), "crc_high": ("gf2", {"polynomial": "0x1021", "bit_order": "msb_first"}),
    "fibonacci": ("linear system", {"matrix": [[1, 1], [1, 0]]}), "same_prefix": ("compare", {}), "stop_byte": ("search", {}), "fill_words": ("fill", {}), "keep_above": ("filter", {}), "xor_key": ("map", {}),
    "histogram": ("update by index", {}), "follow": ("chase", {}), "quoted": ("state machine", {"states": 3}), "comments": ("state machine", {"states": 5}), "mod_seven": ("state machine", {"states": 7}),
    "sip_rounds": ("arx", {"words": 4, "bits": 64, "rounds": 2, "inputs": 2, "rotations": [13, 16, 17, 21, 32, 32]}), "add_words": ("carry chain", {"word_bits": 64}),
    "add_flag": ("carry chain", {"word_bits": 64}), "sub_flag": ("carry chain", {"word_bits": 32}), "add_intrinsic": ("carry chain", {"word_bits": 64}),
}

# Look like the function named after the underscore, with one thing different.
NOT_LAWS_RS = r"""
#[no_mangle] pub fn average__sum_bytes(s: &[u8]) -> u64 { let mut t = 0u64; for &b in s { t = t.wrapping_add(b as u64) / 2; } t }
#[no_mangle] pub fn square__product(s: &[u32]) -> u32 { let mut t = 1u32; for &b in s { t = t.wrapping_mul(t).wrapping_add(b); } t }
#[no_mangle] pub fn signed_clamp__saturating(s: &[i8]) -> i8 { let mut t = 0i8; for &b in s { t = t.saturating_add(b); } t }
#[no_mangle] pub fn last_wins__min_words(s: &[u32]) -> u32 { let mut t = !0; for &b in s { if b < t { t = b; } else { t = t.wrapping_add(1); } } t }
#[no_mangle] pub fn eleven__decimal(s: &[u8]) -> u64 { let mut v = 0u64; for &b in s { let d = b.wrapping_sub(b'0'); if d > 9 { break; } v = v.wrapping_mul(11).wrapping_add(d as u64); } v }
#[no_mangle] pub fn one_bit__crc_low(mut c: u32, s: &[u8]) -> u32 { for &b in s { c ^= b as u32; for _ in 0..8 { c = (c >> 1) ^ (0xedb88322 & 0u32.wrapping_sub(c & 1)); } } c }
#[no_mangle] pub fn plus__crc_low(mut c: u32, s: &[u8]) -> u32 { for &b in s { c = c.wrapping_add(b as u32); for _ in 0..8 { c = (c >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(c & 1)); } } c }
#[no_mangle] pub fn one_move__quoted(s: &[u8]) -> u8 { let mut st = 0u8; for &b in s { st = match (st, b) { (0, b'"') => 1, (0, _) => 0, (1, b'\\') => 2, (1, b'"') => 0, (1, _) => 1, (_, b'\n') => 0, _ => 1 }; } st }
#[no_mangle] pub fn sixth__mod_seven(s: &[u8]) -> u32 { let mut r = 0u32; for &b in s { r = (r * 2 + (b & 1) as u32) % 6; } r }
#[no_mangle] pub fn rotate__sip_rounds(v: &mut [u64; 4], s: &[u64]) { let [mut a, mut b, mut c, mut d] = *v; for &m in s { d ^= m;
    for _ in 0..2 { a = a.wrapping_add(b); b = b.rotate_left(13); b ^= a; a = a.rotate_left(32); c = c.wrapping_add(d); d = d.rotate_left(16); d ^= c;
        a = a.wrapping_add(d); d = d.rotate_left(20); d ^= a; c = c.wrapping_add(b); b = b.rotate_left(17); b ^= c; c = c.rotate_left(32); } a ^= m; } *v = [a, b, c, d]; }
#[no_mangle] pub fn no_carry__add_words(r: &mut [u64], a: &[u64], b: &[u64]) -> u64 { let mut c = 0u64; for ((z, &x), &y) in r.iter_mut().zip(a).zip(b) { let t = x as u128 + y as u128; *z = (t as u64) ^ c; c = (t >> 64) as u64; } c }
#[no_mangle] pub fn other_matrix__fibonacci(s: &[u32]) -> u32 { let (mut a, mut b) = (0u32, 1u32); for &x in s { let t = a.wrapping_add(b.wrapping_mul(2)).wrapping_add(x); a = b; b = t; } b }
"""

PIECES_RS = r"""
static HEX: [u8; 16] = *b"0123456789abcdef";
static REVERSED: [u8; 256] = { let mut t = [0u8; 256]; let mut i = 0; while i < 256 { t[i] = (i as u8).reverse_bits(); i += 1; } t };
static CLASS: [u8; 256] = { let mut t = [0u8; 256]; let mut i = 0; while i < 256 { let b = i as u8; t[i] = (b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' || b == b'{' || b == b'}' || b == b',' || b == b':') as u8; i += 1; } t };
static CASTAGNOLI: [u32; 256] = low_table(0x82f63b78);
#[no_mangle] pub fn sbox_affine(b: u8) -> u8 { b ^ b.rotate_left(1) ^ b.rotate_left(2) ^ b.rotate_left(3) ^ b.rotate_left(4) ^ 0x63 }
#[no_mangle] pub fn reverse_table(b: u8) -> u8 { REVERSED[b as usize] }
#[no_mangle] pub fn hex_low(b: u8) -> u8 { HEX[(b & 15) as usize] }
#[no_mangle] pub fn hex_high(b: u8) -> u8 { HEX[(b >> 4) as usize] }
#[no_mangle] pub fn is_class(b: u8) -> bool { CLASS[b as usize] != 0 }
#[no_mangle] pub fn is_class_code(b: u8) -> bool { matches!(b, b' ' | b'\t' | b'\n' | b'\r' | b'{' | b'}' | b',' | b':') }
#[no_mangle] pub fn gather(x: u32) -> u32 { (x & 1) | (x >> 3 & 2) | (x >> 6 & 4) | (x >> 9 & 8) }
#[no_mangle] pub fn scatter_bits(x: u8) -> u64 { let x = x as u64; (x & 1) | (x & 2) << 7 | (x & 4) << 14 | (x & 8) << 21 | (x & 16) << 28 }
#[no_mangle] pub fn carryless(x: u32) -> u64 { let x = x as u64; x ^ x << 1 ^ x << 5 ^ x << 12 }
#[no_mangle] pub fn swap_bytes(x: u32) -> u32 { (x << 24) | (x << 8 & 0xff0000) | (x >> 8 & 0xff00) | (x >> 24) }
#[no_mangle] pub fn swar_max(x: u64) -> bool { let t = x & 0x7f7f7f7f7f7f7f7f; ((t + 0x7f7f7f7f7f7f7f7f) | x) & 0x8080808080808080 != 0x8080808080808080 }
#[no_mangle] pub fn average_up(a: u8, b: u8) -> u8 { ((a as u16 + b as u16 + 1) >> 1) as u8 }
#[no_mangle] pub fn average_bits(a: u8, b: u8) -> u8 { (a | b) - ((a ^ b) >> 1) }
#[no_mangle] pub fn crc_step(c: u32, b: u8) -> u32 { (c >> 8) ^ CASTAGNOLI[((c ^ b as u32) & 255) as usize] }
#[no_mangle] pub fn borrow_out(a: u64, b: u64, c: bool) -> bool { let (t, x) = a.overflowing_sub(b); let (_, y) = t.overflowing_sub(c as u64); x | y }
#[no_mangle] pub fn weights(p: &[u8; 4]) -> u32 { p[0] as u32 * 4 + p[1] as u32 * 9 + p[2] as u32 * 2 + p[3] as u32 }
#[no_mangle] pub fn until_dead(s: &[u8], mut st: u8) -> u8 { for &b in s { if st == 9 { break; } st = match (st & 1, b) { (0, b'!') => 9, (0, b'"') => 1, (0, _) => 0, (_, b'"') => 0, _ => 1 }; } st }
#[no_mangle] pub fn choose(x: u32, c: bool) -> u32 { let t = (x >> 9).wrapping_add(1980) << 9 | x & 511; if c { t } else { 0 } }
#[no_mangle] pub fn rounded_product(a: i16, b: i16) -> i16 { ((((a as i32 * b as i32) >> 14) + 1) >> 1) as i16 }
#[no_mangle] pub fn cut_product(a: i16, b: i16) -> i16 { ((a as i32 * b as i32) >> 15) as i16 }
#[no_mangle] pub fn plain(x: u32, y: u32) -> u32 { (x.wrapping_mul(0x9e3779b1) ^ y).wrapping_add(x >> 7).wrapping_mul(y | 1) }
"""

# name -> instruction, or None where there must not be one
PIECES = {"sbox_affine": "gf2p8affineqb", "reverse_table": "gf2p8affineqb", "hex_low": "pshufb", "hex_high": "pshufb", "is_class": "pshufb_pair", "is_class_code": "pshufb_pair", "gather": "pext",
          "scatter_bits": "pdep", "carryless": "pclmulqdq", "swar_max": "any_byte_equal", "average_bits": "pavg", "crc_step": "crc32", "borrow_out": "sbb_borrow",
          "weights": "pmaddubsw", "plain": None, "choose": None}

CODEC_RS = r"""
fn nibble(n: u8) -> u8 { match n { 0 => b'0', 1 => b'1', 2 => b'2', 3 => b'3', 4 => b'4', 5 => b'5', 6 => b'6', 7 => b'7', 8 => b'8', 9 => b'9', 10 => b'a', 11 => b'b', 12 => b'c', 13 => b'd', 14 => b'e', _ => b'f' } }
fn value(b: u8) -> Option<u8> { match b { b'0'..=b'9' => Some(b - b'0'), b'a'..=b'f' => Some(b - b'a' + 10), b'A'..=b'F' => Some(b - b'A' + 10), _ => None } }
#[no_mangle] pub fn encode_four(d: &mut [u8; 8], s: &[u8; 4]) { let mut i = 0; while i < 4 { d[2 * i] = nibble(s[i] >> 4); d[2 * i + 1] = nibble(s[i] & 15); i += 1; } }
#[no_mangle] pub fn decode_two(s: &[u8; 4]) -> Option<u16> { let (a, b) = (value(s[0])?, value(s[1])?); let (c, d) = (value(s[2])?, value(s[3])?); Some((a as u16) << 12 | (b as u16) << 8 | (c as u16) << 4 | d as u16) }
#[no_mangle] pub fn all_token(s: &[u8; 4]) -> bool { let ok = |b: u8| matches!(b, b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'_'); ok(s[0]) && ok(s[1]) && ok(s[2]) && ok(s[3]) }
#[no_mangle] pub fn days(m: u8) -> u8 { match m & 15 { 1 => 31, 2 => 28, 3 => 31, 4 => 30, 5 => 31, 6 => 30, 7 => 31, 8 => 31, 9 => 30, 10 => 31, 11 => 30, 12 => 31, _ => 0 } }
#[no_mangle] pub fn upper_four(d: &mut [u8; 4], s: &[u8; 4]) { let mut i = 0; while i < 4 { let b = s[i]; d[i] = if b >= b'a' && b <= b'z' { b - 32 } else { b }; i += 1; } }
"""

# The first three have a panic that LLVM keeps and nothing can reach. In the others something reaches it.
GUARD_RS = r"""
#[no_mangle] pub fn dead_average(a: u32, b: u32, t: &[u32; 4]) -> u32 { let m = (a & b) + ((a ^ b) >> 1); let lo = if a < b { a } else { b }; if m < lo { panic!() } t[(m & 3) as usize] ^ lo }
#[no_mangle] pub fn dead_chunks(s: &[u8]) -> u32 { let (n, mut i, mut t) = (s.len() / 4, 0, 0u32); while i < n { t = t.wrapping_mul(33) ^ s[4 * i + 3] as u32 ^ (s[4 * i] as u32) << 8; i += 1; } t }
#[no_mangle] pub fn dead_thirds(s: &[u8]) -> u32 { let (n, mut i, mut t) = (s.len() / 3, 0, 0u32); while i < n { t = t.wrapping_mul(33) ^ s[3 * i + 2] as u32; i += 1; } t }
#[no_mangle] pub fn live_rare(s: &[u8; 4], i: u64) -> u8 { if i.wrapping_mul(0x9e3779b97f4a7c15) == 0x123456789abcdef1 { panic!() } s[(i & 3) as usize] }
#[no_mangle] pub fn live_state(s: &[u8], stop: u32) -> u32 { let (mut t, mut p) = (0u32, 7u32); for &b in s { if t == 0x1234567 { panic!() } p = p.wrapping_mul(5); t = (t ^ b as u32).wrapping_mul(0x01000193) ^ p; } t ^ stop }
#[no_mangle] pub fn live_off_by_one(s: &[u8]) -> u32 { let (n, mut i, mut t) = (s.len() / 4, 0, 0u32); while i < n { t = t.wrapping_mul(33) ^ s[4 * i + 4] as u32; i += 1; } t }
static STEPS: [u8; 7] = [8, 8, 4, 4, 2, 2, 1];
#[no_mangle] pub fn live_table(pass: u8, a: u32) -> u32 { if pass.wrapping_sub(1) < 7 { let step = STEPS[pass as usize - 1] as u32; if step.wrapping_mul(a) == 76 { panic!() } step ^ a } else { a } }
#[no_mangle] pub fn live_average(a: u32, b: u32, t: &[u32; 4]) -> u32 { let m = (a & b) + ((a ^ b) >> 1); let lo = if a < b { a } else { b }; if m <= lo { panic!() } t[(m & 3) as usize] ^ lo }
"""


def job_discover(c, *others):
    """Everything the plug-ins get through the gate: (who, kind of claim, what was proved, the claim)."""
    r, proofs = hacks.discover(region.RegionContract(c, None, {}))
    return [(p.candidate.hack, type(p.candidate.claim).__name__, p.summary or p.candidate.note, p.candidate.claim, p.requires) for p in proofs], r.contract, sum(p.queries for p in proofs), sum(p.rewritten for p in proofs)


def job_gate(c, claims):
    out = [hacks.gate(region.RegionContract(c), hacks.Candidate("test", x)) for x in claims]
    return [(p.proved, p.reason, p.summary) for p in out], sum(p.queries for p in out), sum(p.rewritten for p in out)


def job_associative(op, w):
    """(is it associative, does it have the unit laws.py says)"""
    b = verify.Builder()
    x, y, z = (b.sym(n, w) for n in "xyz")
    f = lambda p, q: b.apply(op, w, [p, q])  # noqa: E731
    again = b.apply("uadd_sat", w, [y, z]) if op == "usub_sat" else f(y, z)  # t - x - y is t - (x + y), with a sum that stops at the top
    unit = b.const(w, laws.unit(op, w) if op in laws.UNITS or op in ("smin", "smax") else 0)
    return verify.prove(b, [], b.eq(f(f(x, y), z), f(x, again)), verify.Stats()), verify.prove(b, [], b.eq(f(x, unit), x), verify.Stats())


def job_strict_same(a, b):
    """(do they do the same, what was counted) with both solvers behind every step and goal."""
    old = verify.TIMEOUT_MS
    verify.TIMEOUT_MS, verify.STRICT_SMT = 4000, True
    verify.STRICT_LOG.clear()
    try:
        r = (verify.equivalent if a["kind"] == "loop" else verify.replaces)(a, b)
        return r.equivalent, dict(verify.STRICT_LOG)
    finally:  # the next job of this process has not asked for it
        verify.TIMEOUT_MS, verify.STRICT_SMT = old, False


def job_audit(c, claim):
    return audit.audit(c, claim), 0, 1


def together(jobs):
    """Results of (function, arguments) in the pool, in order."""
    waiting = [Answer(fn, args) for fn, *args in jobs]
    return [w.result() for w in waiting]


@full_only
class Discovery(unittest.TestCase):
    """The general plug-ins: what they find is right, what looks similar is not taken for it, and a wrong claim
    about any of it is refused. No function name reaches a plug-in: contracts are renamed first."""

    @classmethod
    def setUpClass(cls):
        sources = {"laws": LAWS_RS, "not-laws": NOT_LAWS_RS, "pieces": PIECES_RS, "codec": CODEC_RS, "guard": GUARD_RS}
        with ThreadPoolExecutor(CORES) as t:
            jobs = {(k, o): t.submit(compile_rust, "discover-" + k, HEAD + text, o) for k, text in sources.items() for o in (LEVELS if k == "laws" else ("2",))}
        cls.built = {k: v.result() for k, v in jobs.items()}
        cls.contracts, keys = {}, []
        for k, out in cls.built.items():
            for name, c in by_function(out).items():
                if not name.startswith("rust_") and c["contract_complete"]:
                    c = copy.deepcopy(c)
                    c["metadata"].update(function="f", demangled="f", module="m", source="")  # nothing to recognize it by
                    cls.contracts[*k, name] = c
                    keys.append((*k, name))
        cls.found = {k: Answer(job_discover, (cls.contracts[k],)) for k in keys}

    def law(self, *key):
        """(what was proved, the claim, the contract it is about) for the plug-in that explains loops."""
        proofs, c, *_ = self.found[key].result()
        return next(((what, claim, c) for by, says, what, claim, _ in proofs if says == "Law"), (None, None, c))

    def test_laws_of_loops(self):
        for o in LEVELS:
            for name, (what, facts) in LAWS.items():
                with self.subTest(function=name, level=o):
                    if ("laws", o, name) not in self.contracts:
                        self.assertIn(o, "13s", "no complete contract")  # unrolled or called out of line
                        continue
                    got, claim, _ = self.law("laws", o, name)
                    self.assertIsNotNone(got, "nothing found")
                    if got["property"] != what:
                        self.assertNotEqual(o, "2", got)  # other levels may turn it into something else that is true
                        continue
                    self.assertEqual(got["tier"], "identified", got)
                    self.assertTrue(not facts or any(facts.items() <= law.items() for law in got["laws"]), got["laws"])
        at_two = [self.law("laws", "2", n)[0] for n in LAWS]
        self.assertEqual([w and w["property"] for w in at_two], [w for w, _ in LAWS.values()])

    def test_what_is_said_about_them(self):
        """Details computed by the checker, compared with what the source says."""
        stop = self.law("laws", "2", "stop_byte")[0]
        self.assertEqual({o["bytes"] for o in stop["outputs"].values() if "bytes" in o}, {"00-1f", "22 5c"})
        digits = self.law("laws", "2", "decimal")[0]
        self.assertIn("00-2f 3a-ff", [o.get("bytes") for o in digits["outputs"].values()])
        machine = next(law for law in self.law("laws", "2", "quoted")[0]["laws"] if law["law"] == "fsm")
        moves = {row[0]: to for row, to in machine["moves"]}
        self.assertEqual(moves, {0: {"0": "00-21 23-ff", "1": "22"}, 1: {"0": "22", "1": "00-21 23-5b 5d-ff", "2": "5c"}, 2: {"1": "00-ff"}})
        self.assertEqual(next(law for law in self.law("laws", "2", "mod_seven")[0]["laws"] if law["law"] == "fsm")["input_classes"], 2)

    def test_a_wrong_copy_is_not_mistaken_for_the_original(self):
        jobs, names = [], []
        for (kind, o, name), c in self.contracts.items():
            if kind != "not-laws":
                continue
            original, claim, _ = self.law("laws", "2", name.split("__")[1])
            got, _, settled = self.law(kind, o, name)
            with self.subTest(function=name):
                strip = lambda w: w and [{k: v for k, v in law.items() if k != "states" or law["law"] == "fsm"} for law in w["laws"]]  # noqa: E731
                self.assertNotEqual(strip(got), strip(original))
                self.assertFalse(got and got["property"] in ("sum", "product", "saturating sum", "min", "carry chain"), got)
            names.append(name)
            jobs.append((job_gate, settled, [claim]))
        self.assertEqual(len(jobs), NOT_LAWS_RS.count("no_mangle"))
        for name, (answers, *_) in zip(names, together(jobs)):
            with self.subTest(claim_of_the_original_about=name):
                self.assertFalse(answers[0][0], answers)
                self.assertNotIn("the region", answers[0][1])  # refused for what it says, not for the contract

    def test_damaged_claims_are_refused(self):
        """Every proved claim agrees with concrete runs. Of the damaged ones none that a run contradicts gets through."""
        cases = [(k, claim, c) for k in self.found if k[1] == "2" for _, says, _, claim, _ in self.found[k].result()[0] for c in [self.found[k].result()[1]] if says != "Named" and says not in census.NEWER]  # those have judges of their own
        self.assertGreater(len(cases), 60)
        tally = {}
        for (key, claim, _), (r, *_) in zip(cases, together([(job_audit, c, claim) for _, claim, c in cases])):
            with self.subTest(function=key[2], claim=type(claim).__name__):
                self.assertIsNone(r["wrong"])
                for what, accepted, shown in r["damaged"]:
                    self.assertFalse(accepted and shown, (what, shown))
                    tally.setdefault(what, [0, 0])[accepted] += 1
        for what in ("reduce: operator", "affine: factor", "affine: matrix entry", "gf2: matrix bit", "fsm: transition", "fsm: missing state", "rounds: step", "carry: sign", "cover: op", "guard: other value"):
            with self.subTest(damage=what):  # what is accepted now and then is true in another way: `or` for `umax` on one bit
                self.assertGreater(tally[what][0], 3 * tally[what][1])

    def test_the_audit_reads_the_formula_next_to_a_law(self):
        """Next to a law, the formula of a carried value is what the law leaves open: what is added, or what is mixed into a CRC."""
        for name in ("sum_bytes", "crc_low"):
            _, claim, c = self.law("laws", "2", name)
            p, b = next(p for p in claim.states if p["law"] in ("reduce", "gf2")), c["body"]
            i, load = p["states"][0], next(e["value"] for e in c["effects"] if e["kind"] == "load")
            phi = b["phis"][i]
            w = b["nodes"][phi["node"]]["w"]
            right = ["zext", w, ["node", load]] if p["law"] == "reduce" else ["matrix", w, p["columns"][:8], ["node", load]]
            wrong = {"one more": ["add", w, right, ["const", w, 1]], "the next value itself": ["node", phi["next"]], "nothing": ["const", w, 0]}
            say = lambda f: audit.Oracle(c, laws.Law(claim.states, ((f"state {i}", f),), claim.bounds)).contradiction()  # noqa: E731
            with self.subTest(function=name):
                self.assertIsNone(say(right))
                for what, f in wrong.items():
                    self.assertIn(f"state {i} is", say(f) or "", what)

    def test_a_sum_of_nothing_is_no_sum(self):
        """A guard that never holds can hide that nothing is added. Every operator would be right then."""
        _, claim, c = self.law("laws", "2", "sum_bytes")
        b = copy.deepcopy(c["body"])
        phi = b["phis"][next(p["states"][0] for p in claim.states if p["law"] == "reduce")]
        k = next(p["node"] for p in b["phis"] if p["affine"])
        w = b["nodes"][k]["w"]
        b["nodes"] += [{"op": "xor", "w": w, "a": [k, k]}, {"op": "ne", "w": 1, "a": [len(b["nodes"]), k]}, {"op": "eq", "w": 1, "a": [len(b["nodes"]), k]},
                       {"op": "and", "w": 1, "a": [len(b["nodes"]) + 1, len(b["nodes"]) + 2]}, {"op": "ite", "w": b["nodes"][phi["node"]]["w"], "a": [len(b["nodes"]) + 3, phi["next"], phi["node"]]}]
        phi["next"] = len(b["nodes"]) - 1
        for op in ("add", "xor", "umin"):
            p = laws.check({**c, "body": b}, laws.Law(tuple({**x, "op": op} if x["law"] == "reduce" else x for x in claim.states)))
            self.assertEqual((p.ok, p.summary.get("property")), (True, "constant"), p.reason)

    def test_samples_stay_within_the_number_of_turns(self):
        """A sample of a turn that never comes says nothing about a claim."""
        some = 0
        for key, c in self.contracts.items():
            for x in c["trip"]["counted_exits"] if c["kind"] == "loop" else ():
                t = fingerprint.Turn(c, [x["count"]])
                k = t.program.index["K", 0]
                for row, (n, _) in zip(t.rows, t.program.run(t.rows)):
                    if x["requires"] is None and n < verify.mask(64):
                        self.assertLessEqual(row[k], n, key)
                        self.assertFalse(t.program.run([(*row[:k], n + 1, *row[k + 1:])])[0][-1], key)
                        some += 1
        self.assertGreater(some, 500)

    def test_strict_mode_covers_comparisons(self):
        """`replaces` and `equivalent` work with terms of their own, and their steps count as well."""
        same = [(c, claim.contract) for k in self.found if k[0] == "codec" for _, says, _, claim, _ in self.found[k].result()[0] for c in [self.found[k].result()[1]] if says == "SameAs"]
        self.assertGreater(len(same), 3)
        loop = self.contracts["laws", "2", "sum_bytes"]
        jobs = [(job_strict_same, a, b) for a, b in (*sorted(same, key=lambda x: len(x[0]["body"]["nodes"]))[:4], (loop, loop))]
        for (_, a, b), (ok, log) in zip(jobs, together(jobs)):
            with self.subTest(kind=a["kind"]):
                self.assertTrue(ok)
                self.assertGreater(log["steps"], 10)
                self.assertTrue(log.get("goals") or a is b)  # with itself, everything is the same term

    def test_malformed_claims_are_refused(self):
        _, claim, c = self.law("laws", "2", "crc_low")
        p = dict(claim.states[-1])
        wrong = [laws.Law(), laws.Law((p, p)), laws.Law(({**p, "columns": p["columns"][:-1]},)), laws.Law(({**p, "columns": [1 << 40] * 32},)), laws.Law(({**p, "states": [77]},)), laws.Law(({**p, "law": "check"},)),
                 laws.Law(({**p, "law": "__init__"},)), laws.Law(({"law": "lag", "states": p["states"]},)), laws.Law(({"law": "iterate", "states": p["states"]},)), laws.Law(({"law": "reduce", "states": p["states"], "op": "sub"},)),
                 laws.Law(({"law": "affine", "states": p["states"], "cases": []},)), laws.Law(({"law": "affine", "states": p["states"], "cases": [[["const", 8, 1], 1], [None, 1]]},)), laws.Law(7), laws.Law((7,)), laws.Law(None, None, None),
                 laws.Law(({"law": "fsm", "states": p["states"], "set": [[0]]},)), laws.Law(({"law": "fsm", "states": p["states"], "set": []},)), laws.Law(({"law": "bitwise", "states": p["states"]},)),
                 laws.Law(({"law": "rounds", "states": p["states"], "steps": [], "out": [0]},)), laws.Law(({"law": "carry", "states": p["states"], "store": 0, "total": ["turn"]},)),
                 laws.Cover(0, (), "popcnt"), laws.Cover(-1, (0,), "popcnt"), laws.Cover(10 ** 9, (0,), "popcnt"), laws.Cover(5, (4,), "nop"), laws.Cover(5, (4,), "rol", {"cl": 1}), laws.Cover(5, (4,), "rol", None),
                 laws.DeadGuard("exit", 99), laws.DeadGuard("exit", -1), laws.DeadGuard("proof", 0), laws.DeadGuard("exit", 0, 7), laws.DeadGuard("node", None), laws.DeadGuard("exit", 0), laws.DeadGuard("exit", 0, 1)]
        for w, (ok, reason, _) in zip(wrong, together([(job_gate, c, wrong)])[0][0]):
            with self.subTest(claim=str(w)[:90]):
                self.assertFalse(ok)
                self.assertNotIn("the region", reason)

    def test_a_law_about_a_loop_that_never_goes_on_is_refused(self):
        """From state 9 every turn is the last one, so anything at all is true of the next state."""
        c = self.contracts["pieces", "2", "until_dead"]
        state = next(i for i, p in enumerate(c["body"]["phis"]) if c["body"]["nodes"][p["node"]]["w"] == 8)
        counter = [i for i, p in enumerate(c["body"]["phis"]) if i != state and not p["affine"]]
        self.assertEqual(counter, [])
        claim = lambda *values: laws.Law(({"law": "fsm", "states": [state], "set": [[v] for v in values]},))  # noqa: E731
        dead, open_set, whole = together([(job_gate, c, [claim(9), claim(0, 9), claim(0, 1, 9)])])[0][0]
        self.assertIn("never goes on", dead[1])
        self.assertIn("leave the set", open_set[1])
        self.assertTrue(whole[0], whole[1])

    def test_a_turn_has_exactly_one_way_out(self):
        """The laws read an exit as 'none of the others was taken', so the contract has to prove that."""
        c = self.contracts["laws", "2", "stop_byte"]
        self.assertTrue(apart(verify.check_self, c).ok)
        wrong = {}
        for value in (0, 1):
            for i in range(len(c["exits"])):
                x = copy.deepcopy(c)
                x["body"]["nodes"].append({"op": "const", "w": 1, "v": str(value)})
                x["exits"][i]["cond"] = len(x["body"]["nodes"]) - 1
                wrong[f"exit {i} is {value}"] = x
            x = copy.deepcopy(c)
            x["body"]["nodes"].append({"op": "const", "w": 1, "v": str(value)})
            x["body"]["backedge"] = len(x["body"]["nodes"]) - 1
            wrong[f"back edge is {value}"] = x
        for (name, x), (ok, problems, *_) in zip(wrong.items(), together([(job_check, x) for x in wrong.values()])):
            with self.subTest(name):
                self.assertFalse(ok)
                self.assertTrue(any("exits overlap or leave a case out" in str(p) for p in problems), problems)

    def test_what_a_claim_says_about_itself_is_not_repeated(self):
        """A formula that does not hold is dropped, and a summary is never copied from the claim."""
        got, claim, c = self.law("laws", "2", "stop_byte")
        lie = laws.Law(claim.states, tuple((f"exit {i}", ["const", 1, i & 1]) for i in range(4)) + (("exit 0", ["node", 10 ** 6]),), claim.bounds)
        (ok, _, summary), = together([(job_gate, c, [lie])])[0][0]
        self.assertTrue(ok)
        self.assertEqual({k: o.get("bytes") for k, o in summary["outputs"].items()}, {k: o.get("bytes") for k, o in got["outputs"].items()})
        with self.assertRaises(TypeError):
            type("Sneaky", (algebra.LoopAlgebra,), {"verify": lambda self, region, candidate: True})

    def test_reductions_are_associative(self):
        """What makes a proved `reduce` a parallel reduction: the operator is associative and has its unit."""
        jobs = [(op, w) for op in (*laws.UNITS, "smin", "smax") for w in ((8, 32) if op != "mul" else (6,))]
        for (op, w), got in zip(jobs, together([(job_associative, *j) for j in jobs])):
            with self.subTest(op=op, w=w):
                self.assertEqual(got, (True, True))
        self.assertEqual(apart(job_associative, "sadd_sat", 8), (False, True))  # and so it is not on the list

    def test_pieces_that_are_one_instruction(self):
        for name, op in PIECES.items():
            with self.subTest(function=name):
                proofs, c, *_ = self.found["pieces", "2", name].result()
                got = [(what["instruction"], claim) for by, says, what, claim, _ in proofs if says == "Cover"]
                if op is None:
                    self.assertEqual(got, [])
                    continue
                self.assertIn(op, [g for g, _ in got])
        claim = next(claim for _, says, _, claim, _ in self.found["pieces", "2", "sbox_affine"].result()[0] if says == "Cover")
        self.assertEqual((claim.params["matrix"], claim.params["constant"]), ([0xf1, 0xe3, 0xc7, 0x8f, 0x1f, 0x3e, 0x7c, 0xf8], 0x63))  # the matrix of FIPS 197
        claim = next(claim for _, says, _, claim, _ in self.found["pieces", "2", "gather"].result()[0] if says == "Cover")
        self.assertEqual(claim.params, {"mask": 0x1111})

    def test_an_instruction_nobody_looks_for_can_still_be_claimed(self):
        """vpmulhrsw rounds to the nearest 16-bit fraction: (x * y >> 14) + 1 >> 1. Without the rounding it is refused."""
        jobs = []
        for name in ("rounded_product", "cut_product"):
            c = self.contracts["pieces", "2", name]
            nodes, root = c["body"]["nodes"], c["exits"][0]["values"][0]
            leaves = tuple(i for i, n in enumerate(nodes) if n["op"] == "arg")
            jobs.append((job_gate, c, [laws.Cover(root, leaves, "vpmulhrsw", {}), laws.Cover(root, leaves, "pavg", {})]))
        (good, other), (cut, _) = [answers for answers, *_ in together(jobs)]
        self.assertTrue(good[0], good)
        self.assertFalse(other[0])
        self.assertFalse(cut[0])

    def test_every_single_bit_of_an_instruction_matters(self):
        """Off by one bit in a matrix, a mask, a factor or a table: refused."""
        jobs, names = [], []
        for name in ("sbox_affine", "gather", "scatter_bits", "carryless", "hex_low", "hex_high", "reverse_table"):
            proofs, c, *_ = self.found["pieces", "2", name].result()
            claim = next(claim for _, says, _, claim, _ in proofs if says == "Cover")
            (key, value), *_ = claim.params.items()
            bad = []
            if isinstance(value, list):
                for i in range(len(value)):
                    for bit in range(8):
                        bad.append({**claim.params, key: value[:i] + [value[i] ^ 1 << bit] + value[i + 1:]})
            else:
                bad = [{**claim.params, key: value ^ 1 << bit} for bit in range(20 if name == "gather" else 13 if name == "carryless" else 33)]
            names.append(name)
            jobs.append((job_gate, c, [claim, *(laws.Cover(claim.root, claim.leaves, claim.op, x) for x in bad)]))
        for name, (answers, *_) in zip(names, together(jobs)):
            with self.subTest(function=name):
                self.assertTrue(answers[0][0], answers[0])
                self.assertEqual([a for a in answers[1:] if a[0]], [])
                self.assertGreater(len(answers), 12)

    def test_instructions_are_what_the_processor_does(self):
        """Every entry of isa.SPECS against the machine this runs on. vpternlog needs AVX-512: against its definition."""
        rng, cases = random.Random(5), processor_cases()
        self.assertEqual({op for op, *_ in cases} | {"vpternlog"}, set(isa.SPECS))
        out = WORK / "isa"
        out.mkdir()
        (out / "isa.c").write_text(PROCESSOR_C + "\n".join(f"void f{i}(const u64 *in, u64 *out) {{ {code} }}" for i, (*_, code) in enumerate(cases)))
        run(["gcc", "-O1", "-march=native", "-shared", "-fPIC", "-o", out / "isa.so", out / "isa.c"])
        machine = ct.CDLL(str(out / "isa.so"))
        for i, (op, w, widths, params, _) in enumerate(cases):
            with self.subTest(instruction=op, bits=w, inputs=widths, constants=str(params)[:60]):
                b = verify.Builder()
                args = [b.sym(f"a{j}", n) for j, n in enumerate(widths)]
                spec = isa.SPECS[op](b, w, args, **params)
                self.assertEqual(spec.w, w)
                for j in range(400):
                    values = [fingerprint.interesting(rng, n, j) for n in widths]
                    if j % 4 == 3:
                        values = [values[0] + rng.choice((0, 0, 1, -1)) & verify.mask(n) for n in widths]
                    given, got = (ct.c_uint64 * 40)(), (ct.c_uint64 * 4)()
                    parts = [v >> lo & verify.mask(64) for v, n in zip(values, widths) for lo in range(0, n, 64)]  # a place for every 64 bits
                    given[:len(parts)] = parts
                    machine[f"f{i}"](given, got)
                    want = (got[0] | got[1] << 64) & verify.mask(w)
                    have, = verify.run_terms([spec], lambda s, values=values: values[int(s.val[1:])], None)
                    self.assertEqual(have, want, [hex(v) for v in values])
        b = verify.Builder()
        spec = isa.SPECS["vpternlog"](b, 8, [b.const(8, 0xf0), b.const(8, 0xcc), b.const(8, 0xaa)], imm=0x9d)
        self.assertEqual(spec.val, 0x9d)

    def test_branchless_codecs(self):
        for name in ("encode_four", "decode_two", "all_token", "days", "upper_four"):
            with self.subTest(function=name):
                proofs, c, *_ = self.found["codec", "2", name].result()
                got = [(what, claim) for by, says, what, claim, _ in proofs if by == "branchless_codec"]
                self.assertEqual(len(got), 1, [p[:2] for p in proofs])
                what, claim = got[0]
                self.assertLess(what["operations_after"], what["operations_before"] - 2)
                self.assertEqual(len(claim.contract["exits"]), len(c["exits"]))
                self.assertIsNone(audit.differs(c, claim.contract)[0])
                self.assertGreater(audit.differs(c, claim.contract)[1], 100)
        library, c = self.built["codec", "2"] / "lib.so", self.found["codec", "2", "days"].result()
        same = next(claim for by, _, _, claim, _ in c[0] if by == "branchless_codec").contract
        for m in range(256):  # the shorter contract against the machine code
            self.assertEqual(verify.run_concrete(same, [m], {}), [call(library, "days", [m], ct.c_uint8)])

    def test_a_codec_with_one_wrong_character_is_refused(self):
        """The shorter version with one constant or one table entry changed by one. Some of them do not matter, an entry
        for a byte that ends in None for one: only versions that a concrete run tells from the original count."""
        jobs, names = [], []
        for name in ("encode_four", "decode_two", "all_token", "days", "upper_four"):
            proofs, c, *_ = self.found["codec", "2", name].result()
            good = next(claim for by, _, _, claim, _ in proofs if by == "branchless_codec").contract
            bad = []
            for j, g in enumerate(good["globals"][len(c["globals"]):], len(c["globals"])):
                for at in (*range(0, g["size"], 1 + g["size"] // 12), *{e for e in (0x2f, 0x30, 0x39, 0x3a, 0x40, 0x41, 0x5b, 0x60, 0x66, 0x7a, 0x7b) if e < g["size"]}):
                    other = copy.deepcopy(good)
                    data = bytearray.fromhex(g["bytes"])
                    data[at] ^= 1
                    other["globals"][j]["bytes"] = data.hex()
                    bad.append(hacks.SameAs(other))
            for i, n in enumerate(good["body"]["nodes"]):
                if n["op"] == "const" and n["w"] >= 8 and int(n["v"]) > 1:
                    other = copy.deepcopy(good)
                    other["body"]["nodes"][i]["v"] = str(int(n["v"]) ^ 1)
                    bad.append(hacks.SameAs(other))
            wrong = [x for x in bad if audit.differs(c, x.contract)[0]]
            with self.subTest(function=name):
                self.assertGreater(len(wrong), 5)
            for x in random.Random(1).sample(wrong, min(12, len(wrong))):
                names.append(name)
                jobs.append((job_gate, c, [x]))
        for name, (answers, *_) in zip(names, together(jobs)):
            with self.subTest(function=name):
                self.assertFalse(answers[0][0])
                self.assertNotIn("the region", answers[0][1])

    def test_dead_guards(self):
        """A panic nobody can reach is found. One that a single input in 2^64 reaches never is."""
        for name in (line.split("fn ")[1].split("(")[0] for line in GUARD_RS.splitlines() if "fn " in line):
            with self.subTest(function=name):
                proofs, c, *_ = self.found["guard", "2", name].result()
                exits = {i for i, x in enumerate(c["exits"]) if x["target_kind"] == "noreturn_panic"}
                dead = {claim.index for _, says, _, claim, _ in proofs if says == "DeadGuard" and claim.what == "exit"} & exits
                self.assertTrue(exits, "LLVM removed the panic, nothing is tested")
                if name.startswith("dead"):
                    self.assertEqual(dead, exits)
                    continue
                self.assertEqual(dead, set())
                for ok, reason, _ in together([(job_gate, c, [laws.DeadGuard("exit", i) for i in exits])])[0][0]:
                    self.assertFalse(ok)
                    self.assertIn("the other way", reason)
        # No sample ever takes the rare one: it is the proof that refuses, not the search.
        c = self.contracts["guard", "2", "live_rare"]
        turn = fingerprint.Turn(c, [x["cond"] for x in c["exits"] if x["target_kind"] == "noreturn_panic"], 200, 99)
        self.assertGreater(len(turn.rows), 100)

    def test_panics_of_the_corpus_that_can_happen_stay(self):
        jobs = []
        for key in (("corpus", "1"), ("corpus", "2"), ("beyond", "2")):
            for c in schema.load(Shared.ready[key][0])[0]:
                if c["contract_complete"] and any(x["target_kind"] == "noreturn_panic" for x in c["exits"]) and not any(e["kind"] == "loop_call" for e in c["effects"]):
                    jobs.append((job_discover, c))
        self.assertGreater(len(jobs), 15)
        for proofs, c, *_ in together(jobs):
            for by, says, what, claim, _ in proofs:
                if says == "DeadGuard":
                    with self.subTest(function=c["metadata"]["function"], claim=str(claim)):
                        self.assertIsNone(audit.Oracle(c, claim, 5, 300).contradiction())

    def test_fingerprints(self):
        """The fast evaluator means what the checker means, changes nothing, and never refuses what is proved."""
        some = [c for k, c in self.contracts.items() if k[1] == "2"] + [c for c in Shared.ready["corpus", "2"][1].values() if c["contract_complete"]]
        compared = 0
        for c in some:
            before = digest(c)
            s = fingerprint.signature(region.RegionContract(c))
            self.assertTrue(s["complete"] and s["memory"] is not None and all(o["shape"] for o in s["outputs"]))
            self.assertEqual(digest(c), before)
            if c["kind"] != "acyclic_function" or c["effects"]:
                continue
            values = [n for x in c["exits"] for n in x.get("values", ())]
            p = fingerprint.Program(c, values)
            b, rng = verify.Builder(), random.Random(3)
            r = verify.Region(c, b)
            size = len(b.table)
            for j in range(64):
                row = tuple(fingerprint.interesting(rng, w, j) for _, _, w in p.atoms)
                got = p.run([row])[0]
                self.assertEqual(len(b.table), size)
                args = [0] * len(c["args"])
                for (_, i, _), v in zip(p.atoms, row):
                    args[i] = v
                want = verify.run_concrete(c, args, {})
                if want is not None and len(c["returns"]) == 1:
                    self.assertTrue(all(y is None or x == y for x, y in zip(got, want)), (c["metadata"], row))
                    compared += 1
            del r
        self.assertGreater(compared, 300)
        # one byte in: every value is tried
        c = self.contracts["pieces", "2", "sbox_affine"]
        self.assertEqual([r[0] for r in fingerprint.Program(c, c["exits"][0]["values"]).run([(v,) for v in range(256)])], [verify.run_concrete(c, [v], {})[0] for v in range(256)])
        self.assertIn("linear over GF(2)", fingerprint.signature(region.RegionContract(c))["outputs"][-1]["seems"])

    def test_an_error_in_a_plug_in_costs_only_that_plug_in(self):
        class Broken(hacks.RegionHack):
            name = "broken"

            def accepts(self, region):
                return True

            def propose(self, region):
                return {}["nothing"]
        r = region.RegionContract(self.contracts["pieces", "2", "hex_low"])
        proofs, refused = [], []
        self.assertIn("KeyError", hacks.ask(Broken(), r, proofs, refused))
        self.assertEqual((proofs, refused), ([], []))


PROCESSOR_C = r"""
#include <immintrin.h>
#include <stdint.h>
typedef uint64_t u64; typedef uint32_t u32; typedef uint16_t u16; typedef uint8_t u8;
#define X(i) _mm_set_epi64x(0, in[i])
#define XX(i) _mm_set_epi64x(in[(i) + 1], in[i])
#define LOW(v) (u64)_mm_cvtsi128_si64(v)
#define PUT(v) _mm_storeu_si128((__m128i *)out, v)
static u64 total32(__m128i v) { v = _mm_hadd_epi32(v, v); v = _mm_hadd_epi32(v, v); return (u32)_mm_cvtsi128_si32(v); }
static __m128i bytes(const u64 *in, int from, int step, int n) { u8 b[16] = {0}; for (int i = 0; i < n; i++) b[i] = in[from + step * i]; return _mm_loadu_si128((void *)b); }
static __m128i words(const u64 *in, int from, int step, int n) { u16 b[8] = {0}; for (int i = 0; i < n; i++) b[i] = in[from + step * i]; return _mm_loadu_si128((void *)b); }
"""


def processor_cases():
    """(instruction, bits of the result, bits of the inputs, constants, C code that runs it on `in` and fills `out`)."""
    rng, out = random.Random(8), []
    table = lambda v: "_mm_setr_epi8(" + ", ".join(f"(char){x}" for x in v) + ")"  # noqa: E731

    def add(op, w, widths, code, **params):
        out.append((op, w, widths, params, code))
    for n, s in ((64, "u64"), (32, "u32")):
        add("popcnt", n, [n], f"out[0] = _mm_popcnt_{s}(in[0]);")
        add("tzcnt", n, [n], f"out[0] = _tzcnt_{s}(in[0]);")
        add("lzcnt", n, [n], f"out[0] = _lzcnt_{s}(in[0]);")
        add("bswap", n, [n], f"{s} x = in[0]; __asm__(\"bswap %0\" : \"+r\"(x)); out[0] = x;")
        add("andn", n, [n, n], f"out[0] = _andn_{s}(in[0], in[1]);")
        for op in ("blsi", "blsr", "blsmsk"):
            add(op, n, [n], f"out[0] = _{op}_{s}(in[0]);")
        add("bzhi", n, [n, 8], f"out[0] = _bzhi_{s}(in[0], in[1]);")
        add("cmov", n, [1, n, n], f"{s} x = in[2]; __asm__(\"test %1, %1; cmovne %2, %0\" : \"+r\"(x) : \"r\"(({s})in[0]), \"r\"(({s})in[1]) : \"cc\"); out[0] = x;")
        for _ in range(3):
            m, start, size = rng.getrandbits(n) | 1, rng.randrange(n // 2), rng.randrange(1, n // 2)
            add("pext", n, [n], f"out[0] = _pext_{s}(in[0], {m}ull);", mask=m)
            add("pdep", n, [n], f"out[0] = _pdep_{s}(in[0], {m}ull);", mask=m)
            add("bextr", n, [n], f"out[0] = _bextr_{s}(in[0], {start}, {size});", start=start, length=size)
    add("tzcnt", 16, [16], "out[0] = __tzcnt_u16(in[0]);")
    add("lzcnt", 16, [16], "out[0] = __lzcnt16(in[0]);")
    for n, r, s in ((8, "b", "u8"), (16, "w", "u16"), (32, "l", "u32"), (64, "q", "u64")):
        add("rol", n, [n, n], f"{s} x = in[0]; __asm__(\"rol{r} %%cl, %0\" : \"+r\"(x) : \"c\"((u8)(in[1] % {n})) : \"cc\"); out[0] = x;")
        add("rol", n, [n], f"{s} x = in[0]; __asm__(\"rol{r} $3, %0\" : \"+r\"(x) : : \"cc\"); out[0] = x;", count=3)
        for op, carry in (("adc", "adc_carry"), ("sbb", "sbb_borrow")):  # adding 255 to the carry byte puts it into the flag
            code = f"{s} x = in[0]; u8 c = in[2]; __asm__(\"addb $255, %1; {op}{r} %2, %0; setc %1\" : \"+&q\"(x), \"+&q\"(c) : \"q\"(({s})in[1]) : \"cc\"); out[0] = "
            add(op, n, [n, n, 1], code + "x;")
            add(carry, 1, [n, n, 1], code + "c;")
    add("mulx", 128, [64, 64], "unsigned long long hi; out[0] = _mulx_u64(in[0], in[1], &hi); out[1] = hi;")
    add("mulx", 64, [32, 32], "u32 lo, hi; __asm__(\"mulxl %2, %0, %1\" : \"=r\"(lo), \"=r\"(hi) : \"r\"((u32)in[1]), \"d\"((u32)in[0])); out[0] = lo | (u64)hi << 32;")
    for lane in (8, 16):
        for op, fn in (("add_sat", "adds"), ("sub_sat", "subs")):
            for sign, k in ((False, "epu"), (True, "epi")):
                add(op, 64, [64, 64], f"out[0] = LOW(_mm_{fn}_{k}{lane}(X(0), X(1)));", signed=sign, lane=lane)
        add("abs", lane, [lane], f"out[0] = LOW(_mm_abs_epi{lane}(X(0)));")
        add("absdiff", lane, [lane, lane], f"out[0] = LOW(_mm_or_si128(_mm_subs_epu{lane}(X(0), X(1)), _mm_subs_epu{lane}(X(1), X(0))));")
        add("pavg", lane, [lane, lane], f"out[0] = LOW(_mm_avg_epu{lane}(X(0), X(1)));")
        add("pavg", lane, [lane, lane], f"__m128i m = _mm_set1_epi8(-1); out[0] = LOW(_mm_xor_si128(m, _mm_avg_epu{lane}(_mm_xor_si128(m, X(0)), _mm_xor_si128(m, X(1)))));", down=True)
    add("abs", 32, [32], "out[0] = LOW(_mm_abs_epi32(X(0)));")
    for lane in (8, 16, 32):
        for op in ("min", "max"):
            for sign, k in ((False, "epu"), (True, "epi")):
                add(op, 64, [64, 64], f"out[0] = LOW(_mm_{op}_{k}{lane}(X(0), X(1)));", signed=sign, lane=lane)
    by = rng.getrandbits(64)
    add("pclmulqdq", 128, [64], f"PUT(_mm_clmulepi64_si128(X(0), _mm_set_epi64x(0, {by}ull), 0));", by=by)
    add("pclmulqdq", 128, [64, 64], "PUT(_mm_clmulepi64_si128(X(0), X(1), 0));")
    for _ in range(3):
        matrix, constant = [rng.getrandbits(8) for _ in range(8)], rng.getrandbits(8)
        add("gf2p8affineqb", 64, [64], f"out[0] = LOW(_mm_gf2p8affine_epi64_epi8(X(0), _mm_set1_epi64x({sum(r << 8 * (7 - i) for i, r in enumerate(matrix))}ull), {constant}));", matrix=matrix, constant=constant)
        t, u = [rng.getrandbits(8) for _ in range(16)], [rng.getrandbits(8) for _ in range(16)]
        low, high = "_mm_and_si128(X(0), _mm_set1_epi8(15))", "_mm_and_si128(_mm_srli_epi16(X(0), 4), _mm_set1_epi8(15))"
        both = f"_mm_and_si128(_mm_shuffle_epi8({table(t)}, {low}), _mm_shuffle_epi8({table(u)}, {high}))"
        add("pshufb", 64, [64], f"out[0] = LOW(_mm_shuffle_epi8({table(t)}, X(0)));", table=t)
        add("pshufb", 64, [64], f"out[0] = LOW(_mm_shuffle_epi8({table(t)}, {low}));", table=t, nibble="low")
        add("pshufb", 64, [64], f"out[0] = LOW(_mm_shuffle_epi8({table(t)}, {high}));", table=t, nibble="high")
        add("pshufb_pair", 64, [64], f"out[0] = LOW({both});", low=t, high=u)
        t, u = [1 << rng.randrange(8) for _ in range(16)], [1 << rng.randrange(8) for _ in range(16)]
        both = f"_mm_and_si128(_mm_shuffle_epi8({table(t)}, {low}), _mm_shuffle_epi8({table(u)}, {high}))"
        add("pshufb_pair", 64, [64], f"out[0] = LOW(_mm_andnot_si128(_mm_cmpeq_epi8({both}, _mm_setzero_si128()), _mm_set1_epi8(7)));", low=t, high=u, hit=7)
        add("pshufb_pair", 8, [64], f"out[0] = 255 & ~_mm_movemask_epi8(_mm_cmpeq_epi8({both}, _mm_setzero_si128()));", low=t, high=u, test=True)
    for n in (4, 8, 16):
        weights = [rng.randrange(-64, 64) for _ in range(n)]
        add("pmaddubsw", 32, [8] * n, f"out[0] = total32(_mm_madd_epi16(_mm_maddubs_epi16(bytes(in, 0, 1, {n}), {table(weights + [0] * (16 - n))}), _mm_set1_epi16(1)));", weights=weights)
        add("psadbw", 16, [8] * n, f"out[0] = LOW(_mm_sad_epu8(bytes(in, 0, 2, {n // 2}), bytes(in, 1, 2, {n // 2})));")
        add("pmaddwd", 32, [16] * n, f"out[0] = total32(_mm_madd_epi16(words(in, 0, 2, {n // 2}), words(in, 1, 2, {n // 2})));")
    add("psadbw_zero", 16, [64], "out[0] = LOW(_mm_sad_epu8(X(0), _mm_setzero_si128()));")
    add("paddb", 64, [64, 64], "out[0] = LOW(_mm_add_epi8(X(0), X(1)));")
    add("psubb", 64, [64, 64], "out[0] = LOW(_mm_sub_epi8(X(0), X(1)));")
    add("any_byte_equal", 1, [64, 8], "out[0] = (_mm_movemask_epi8(_mm_cmpeq_epi8(X(0), _mm_set1_epi8(in[1]))) & 255) != 0;")
    add("any_byte_equal", 1, [64], "out[0] = (_mm_movemask_epi8(_mm_cmpeq_epi8(X(0), _mm_set1_epi8(90))) & 255) != 0;", byte=90)
    add("any_byte_high", 1, [64], "out[0] = _mm_movemask_epi8(X(0)) != 0;")
    add("pmovmskb", 8, [64], "out[0] = _mm_movemask_epi8(X(0));")
    add("pmovmskb", 16, [128], "out[0] = _mm_movemask_epi8(XX(0));")
    for inside in (True, False):
        add("in_range", 1, [32], f"out[0] = (u32)in[0] - 90u {'<=' if inside else '>'} 200u - 90u;", lo=90, hi=200, inside=inside)
    add("bt", 1, [32], "u8 c; u64 m = 0x8000401000000a5ull; __asm__(\"btq %2, %1; setc %0\" : \"=q\"(c) : \"r\"(m), \"r\"(in[0]) : \"cc\"); out[0] = c & (in[0] < 64);", mask=0x8000401000000a5)
    for n in (8, 16, 32, 64):
        add("crc32", 32, [32, n], f"out[0] = _mm_crc32_u{n}(in[0], in[1]);")
        if n != 16:
            add(f"crc32_u{n}", 32, [32, n], f"out[0] = _mm_crc32_u{n}(in[0], in[1]);")
    for n in (32, 64):
        add("pext_any", n, [n, n], f"out[0] = _pext_u{n}(in[0], in[1]);")
        add("pdep_any", n, [n, n], f"out[0] = _pdep_u{n}(in[0], in[1]);")
    add("vpdpbusd", 128, [128] * 3, "PUT(_mm_dpbusd_avx_epi32(XX(0), XX(2), XX(4)));")
    add("vphminposuw", 128, [128], "PUT(_mm_minpos_epu16(XX(0)));")
    add("vpmulhrsw", 128, [128] * 2, "PUT(_mm_mulhrs_epi16(XX(0), XX(2)));")
    add("vpmulhrsw", 16, [16] * 2, "out[0] = LOW(_mm_mulhrs_epi16(X(0), X(1)));")
    add("vpshufb_lut16", 128, [128] * 2, "PUT(_mm_shuffle_epi8(XX(0), XX(2)));")
    add("vpclmulqdq", 128, [128] * 2, "PUT(_mm_clmulepi64_si128(XX(0), XX(2), 0x11));", select=0x11)
    for last in (False, True):
        add("aesenc", 128, [128] * 2, f"PUT(_mm_aesenc{'last' if last else ''}_si128(XX(0), XX(2)));", last=last)
    add("sha256rnds2", 128, [128] * 3, "PUT(_mm_sha256rnds2_epu32(XX(0), XX(2), XX(4)));")
    return out


# -- the scanner --------------------------------------------------------------------------------

def job_scanned(c, record):
    """What discovery proves about a region with what a scan said about it, or without one (None)."""
    r = region.RegionContract(c)
    r.scan = record and scanner.Seen(record)
    r, proofs, refused = r.settled(), [], []
    for h in hacks.everything():
        if hacks.ask(h, r, proofs, refused):
            raise AssertionError(f"{h.name} broke down")
    return sorted(json.dumps([p.candidate.hack, hacks.in_words(p.candidate.claim)], sort_keys=True) for p in proofs), len(refused)


# Conditions that hold for one input in thousands or billions: a few runs make them look dead, and a solver has to say no.
RARE_RS = """
#[no_mangle] pub fn rare_sum(a: u32, b: u32) -> u32 { assert!(a.wrapping_add(b) != 77); a ^ b }
#[no_mangle] pub fn rare_product(a: u16, b: u16) -> u16 { assert!(a.wrapping_mul(b) != 12345); a.wrapping_sub(b) }
#[no_mangle] pub fn rare_low_bits(a: u64, b: u64) -> u64 { assert!((a ^ b >> 3) & 0xfff != 0xabc); a.wrapping_sub(b) }
"""


@unittest.skipUnless(scanner.available(), f"needs target/release/pare-scan ({scanner.BUILD})")
class Scanner(unittest.TestCase):
    """pare-scan in front of the provers. It may save questions. It has no say in what is true."""

    @classmethod
    def setUpClass(cls):
        out = [compile_rust("scanner", HEAD + PIECES_RS + GUARD_RS + RARE_RS, "2")]
        cls.contracts = {n: c for d in out for n, c in by_function(d).items() if not n.startswith("rust_") and c["contract_complete"]}
        file = out[0] / "scan_results.jsonl"
        cls.seen = scanner.scan(out, file, 2, sure=True)
        cls.records = {r["digest"]: r for r in map(json.loads, file.read_text().splitlines())}
        cls.record = {n: cls.records[region.RegionContract(c).digest] for n, c in cls.contracts.items()}
        cls.alone = dict(zip(cls.contracts, together([(job_scanned, c, None) for c in cls.contracts.values()])))

    def test_no_proof_is_lost_and_fewer_claims_are_refused(self):
        got = dict(zip(self.contracts, together([(job_scanned, c, self.record[n]) for n, c in self.contracts.items()])))
        self.assertGreater(len(got), 15)
        for name, (proofs, _) in got.items():
            with self.subTest(function=name):
                self.assertEqual(proofs, self.alone[name][0])
        self.assertGreater(sum("DeadGuard" in p for proofs, _ in got.values() for p in proofs), 2)
        self.assertGreater(sum("Cover" in p for proofs, _ in got.values() for p in proofs), 10)
        self.assertLess(sum(n for _, n in got.values()), sum(n for _, n in self.alone.values()))

    def test_a_scan_that_lies_proves_nothing(self):
        """One that calls every guard dead and every piece an instruction, and one that rules everything out."""
        eager, blind = [], []
        for name, c in self.contracts.items():
            size = {"exit": len(c["exits"]), "effect": len(c["effects"]), "node": len(c["body"]["nodes"])}
            every = {k: {"never_true": list(range(n)), "never_false": list(range(n))} for k, n in size.items()}
            none = {k: {"never_true": [], "never_false": []} for k in size}
            eager.append((job_scanned, c, {**self.record[name], "guards": every}))
            blind.append((job_scanned, c, {**self.record[name], "guards": none, "covers": []}))
        for name, (more, _), (less, _) in zip(self.contracts, together(eager), together(blind)):
            with self.subTest(function=name):
                self.assertLessEqual(set(more), set(self.alone[name][0]))
                self.assertFalse([p for p in less if "DeadGuard" in p or "Cover" in p])
                self.assertLessEqual(set(less), set(self.alone[name][0]))

    def test_switches(self):
        self.assertEqual([scanner.wanted(x) for x in (None, True, False)], [True, True, False])
        real, scanner.BINARY = scanner.BINARY, WORK / "nothing-here"
        try:
            self.assertEqual([scanner.wanted(x) for x in (None, False)], [False, False])  # not built: discovery works without
            self.assertRaises(SystemExit, scanner.wanted, True)
        finally:
            scanner.BINARY = real
        self.assertRaises(ValueError, scanner.Seen, {"schema": "something else"})


# -- calls (PARE_CONTRACT_CALLS=1) -------------------------------------------------------------

CALLS_RS = """
#[inline(never)] fn digit(b: u8) -> u8 { match b { b'0'..=b'9' => b - b'0', b'a'..=b'f' => b - b'a' + 10, b'A'..=b'F' => b - b'A' + 10, _ => 0xff } }
#[no_mangle] pub fn pair_call(a: u8, b: u8) -> u16 { (digit(a) as u16) << 8 | digit(b) as u16 }
#[no_mangle] pub fn pair_twin(a: u8, b: u8) -> u16 {
    let x = match a { b'0'..=b'9' => a - b'0', b'a'..=b'f' => a - b'a' + 10, b'A'..=b'F' => a - b'A' + 10, _ => 0xff };
    let y = match b { b'0'..=b'9' => b - b'0', b'a'..=b'f' => b - b'a' + 10, b'A'..=b'F' => b - b'A' + 10, _ => 0xff }; (x as u16) << 8 | y as u16 }
#[no_mangle] pub fn pair_wrong(a: u8, b: u8) -> u16 {
    let x = match a { b'0'..=b'9' => a - b'0', b'a'..=b'f' => a - b'a' + 10, b'A'..=b'F' => a - b'A' + 10, _ => 0xff };
    let y = match b { b'0'..=b'9' => b - b'0', b'a'..=b'f' => b - b'a' + 11, b'A'..=b'F' => b - b'A' + 10, _ => 0xff }; (x as u16) << 8 | y as u16 }
#[no_mangle] pub fn digits_loop(s: &[u8]) -> u32 { let mut r = 0u32; for b in s { r = r << 4 ^ digit(*b) as u32; } r }

#[inline(never)] unsafe fn put(p: *mut u32, n: u32, i: u32, by: u32) -> u32 { if i >= n { panic!() } let q = p.add(i as usize); let old = *q; *q = old.wrapping_mul(31).wrapping_add(by); old }
#[no_mangle] pub unsafe fn order_call(p: *mut u32, n: u32, i: u32, j: u32, x: u32) -> u32 { *p = x; let a = put(p, n, i, x); let b = put(p, n, j, a); *p ^ a ^ b }
#[no_mangle] pub unsafe fn order_twin(p: *mut u32, n: u32, i: u32, j: u32, x: u32) -> u32 { *p = x;
    if i >= n { panic!() } let q = p.add(i as usize); let a = *q; *q = a.wrapping_mul(31).wrapping_add(x);
    if j >= n { panic!() } let q = p.add(j as usize); let b = *q; *q = b.wrapping_mul(31).wrapping_add(a); *p ^ a ^ b }
#[no_mangle] pub unsafe fn order_wrong(p: *mut u32, n: u32, i: u32, j: u32, x: u32) -> u32 {
    if i >= n { panic!() } let q = p.add(i as usize); let a = *q; *q = a.wrapping_mul(31).wrapping_add(x); *p = x;
    if j >= n { panic!() } let q = p.add(j as usize); let b = *q; *q = b.wrapping_mul(31).wrapping_add(a); *p ^ a ^ b }

#[inline(never)] unsafe fn mix(p: *mut u8, n: usize, k: u8) -> u8 { let mut k = k; for i in 0..n { let q = p.add(i); k = k.wrapping_mul(7).wrapping_add(*q); if k == 200 { k = 3; } *q = k; } k }
#[inline(never)] unsafe fn hash(p: *const u8, n: usize) -> u32 { let mut s = 5u32; for i in 0..n { s = s.wrapping_mul(33) ^ *p.add(i) as u32; if s == 77 { s = 1; } } s }
#[inline(never)] unsafe fn sure(p: *const u8, n: usize) -> u32 { let mut s = 5u32; for i in 0..n { s = s.wrapping_mul(33) ^ *p.add(i) as u32; if s == 77 { panic!() } } s }
#[no_mangle] pub unsafe fn write_between(p: *mut u8, n: usize, w: *mut u32, k: u8) -> bool { let x = *w; mix(p, n, k); let y = *w; x == y }
#[no_mangle] pub unsafe fn read_between(p: *mut u8, n: usize, w: *mut u32) -> bool { let x = *w; let h = hash(p, n); *w = x ^ h; let y = *w; *w = x; let z = hash(p, n); let u = *w; y ^ h == u || z == 1 }
#[no_mangle] pub unsafe fn hash_each(p: *const u8, n: usize, out: *mut u32, m: usize) { for i in 0..m { let h = hash(p, n); *out.add(i) = h.rotate_left(i as u32); } }
#[no_mangle] pub unsafe fn sure_two(p: *const u8, n: usize, q: *mut u32) -> u32 { let a = sure(p, n); *q = a; let b = sure(p, n); a ^ b.rotate_left(3) }
#[no_mangle] pub unsafe fn on_stack(x: u32, y: u32) -> u32 { let mut t = [x as u8, (x >> 8) as u8, y as u8, 9]; let k = mix(t.as_mut_ptr(), 4, 1); hash(t.as_ptr(), 4) ^ k as u32 }

#[no_mangle] pub unsafe fn next_after(p: *const u8, end: *const u8, out: *mut *const u8) -> u32 { let mut q = p;
    loop { if q == end { return 999; } let c = *q; let n = q.add(1); if c == 13 { break; } if c < 9 { return 998; } q = n; } *out = q; *q.add(1) as u32 }
#[no_mangle] pub unsafe fn text_len(x: u32) -> usize { let s = match x { 0 => b"stream end stop.".as_ptr(), 1 => b"data-error stop.".as_ptr(), _ => b"no stop.".as_ptr() };
    let mut n = 0; while *s.add(n) & 0x5f != 0 { n += 1; } n }

#[repr(C)] pub struct V { p: *mut u8, len: usize, cap: usize }
extern "C" { fn grow_elsewhere(v: *mut V); }
#[no_mangle] pub unsafe extern "C" fn push_one(v: *mut V, x: u8) { let v = &mut *v; if v.len == v.cap { grow_elsewhere(v); } *v.p.add(v.len) = x ^ 0x20; v.len += 1; }
#[no_mangle] pub unsafe extern "C" fn push_all(v: *mut V, s: *const u8, n: usize) { let v = &mut *v; for i in 0..n { let x = *s.add(i); if v.len == v.cap { grow_elsewhere(v); } *v.p.add(v.len) = x ^ 0x20; v.len += 1; } }
#[inline(never)] unsafe fn push_far(v: *mut V, x: u8) { let v = &mut *v; if v.len == v.cap { grow_elsewhere(v); } *v.p.add(v.len) = x; v.len += 1; }
#[no_mangle] pub unsafe fn push_twice(v: *mut V, x: u8) { push_far(v, x); push_far(v, x ^ 1); }
"""

# callee -> (its definition, how it is called, why nobody can say what the call does)
CALLEES = {
    "good": ("define internal i32 @good(i32 %x) { %y = mul i32 %x, 7\n %z = xor i32 %y, 9\n ret i32 %z }", None, None),
    "good_store": ("define internal i32 @good_store(i32 %x) { store i32 %x, ptr @cell\n ret i32 %x }", None, None),
    "weak": ("define weak i32 @weak(i32 %x) { ret i32 %x }", None, "external_call"),
    "weak_odr": ("define weak_odr i32 @weak_odr(i32 %x) { ret i32 %x }", None, "external_call"),
    "linkonce": ("define linkonce i32 @linkonce(i32 %x) { ret i32 %x }", None, "external_call"),
    "linkonce_odr": ("define linkonce_odr i32 @linkonce_odr(i32 %x) { ret i32 %x }", None, "external_call"),
    "copy_of": ("define available_externally i32 @copy_of(i32 %x) { ret i32 %x }", None, "external_call"),
    "elsewhere": ("declare i32 @elsewhere(i32)", None, "external_call"),
    "sealed": ("define i32 @sealed(i32 %x) noipa { ret i32 %x }", None, "external_call"),
    "again": ("define internal i32 @again(i32 %x) { %c = icmp eq i32 %x, 0\n br i1 %c, label %a, label %b\na: ret i32 0\nb: %y = sub i32 %x, 1\n %r = call i32 @again(i32 %y)\n ret i32 %r }", None, "incomplete_callee"),
    "ping": ("define internal i32 @ping(i32 %x) { %r = call i32 @pong(i32 %x)\n ret i32 %r }\ndefine internal i32 @pong(i32 %x) { %c = icmp eq i32 %x, 0\n br i1 %c, label %a, label %b\na: ret i32 0\n"
             "b: %y = sub i32 %x, 1\n %r = call i32 @ping(i32 %y)\n ret i32 %r }", None, "incomplete_callee"),
    "pointer": ("@where = global ptr null", "%f = load ptr, ptr @where\n %r = call i32 %f(i32 %v)", "indirect_call"),
    "varies": ("define internal i32 @varies(i32 %x, ...) { ret i32 %x }", "%r = call i32 (i32, ...) @varies(i32 %v)", "unsupported_call"),
    "quick": ("define internal fastcc i32 @quick(i32 %x) { ret i32 %x }", None, "unsupported_call"),
    "other_type": ("define internal i32 @other_type(i64 %x) { ret i32 0 }", None, "unsupported_call"),
    "by_value": ("define internal i32 @by_value(ptr byval(i32) %p) { ret i32 0 }", "%r = call i32 @by_value(ptr byval(i32) @cell)", "unsupported_call"),
    "strlen": ("define internal i64 @strlen(ptr %p) { store i32 1, ptr @cell\n ret i64 0 }", "%q = call i64 @strlen(ptr @cell)\n %r = trunc i64 %q to i32", "unsupported_call"),
    "hidden_volatile": ("define internal i32 @hidden_volatile(i32 %x) { store volatile i32 %x, ptr @cell\n ret i32 %x }", None, "incomplete_callee"),
    "hidden_atomic": ("define internal i32 @hidden_atomic(i32 %x) { %y = atomicrmw add ptr @cell, i32 %x seq_cst\n ret i32 %y }", None, "incomplete_callee"),
    "hidden_asm": ('define internal i32 @hidden_asm(i32 %x) { call void asm sideeffect "nop", ""()\n ret i32 %x }', None, "incomplete_callee"),
    "hidden_float": ("define internal i32 @hidden_float(i32 %x) { %f = uitofp i32 %x to float\n %g = fmul float %f, 3.0\n %r = fptoui float %g to i32\n ret i32 %r }", None, "incomplete_callee"),
    "hidden_call": ("declare void @tell(i32)\ndefine internal i32 @hidden_call(i32 %x) { call void @tell(i32 %x)\n ret i32 %x }", None, "incomplete_callee"),
    "never": ("define internal i32 @never(i32 %x) { call void @llvm.trap()\n unreachable }\ndeclare void @llvm.trap()", None, "incomplete_callee"),
}


def callees_ir():
    """Each callee called once from straight code and once in a loop. No pass runs before the plugin."""
    out = ["target triple = \"x86_64-unknown-linux-gnu\"\n@cell = internal global i32 0"]
    for name, (definition, call_, _) in CALLEES.items():
        c = call_ or f"%r = call i32 @{name}(i32 %v)"
        out += [definition, f"define i32 @s_{name}(i32 %v) {{ {c}\n %o = add i32 %r, 1\n ret i32 %o }}",
                f"define i32 @l_{name}(i32 %n) {{\nentry: br label %loop\nloop: %v = phi i32 [ 0, %entry ], [ %w, %loop ]\n %s = phi i32 [ 0, %entry ], [ %t, %loop ]\n {c}\n"
                " %t = xor i32 %s, %r\n %w = add nuw i32 %v, 1\n %c = icmp ult i32 %w, %n\n br i1 %c, label %loop, label %done\ndone: ret i32 %t }"]
    return "\n".join(out)


def graph_ir(n):
    """A chain of n functions, a tree of 40 levels with every part used twice, and a cycle of 1000."""
    chain = "".join(f"define internal i32 @c{i}(i32 %x) {{ %r = call i32 @c{i + 1}(i32 %x)\n %s = xor i32 %r, {i}\n ret i32 %s }}\n" for i in range(n)) + f"define internal i32 @c{n}(i32 %x) {{ ret i32 %x }}\n"
    tree = "".join(f"define internal i32 @t{i}(i32 %x) {{ %a = call i32 @t{i + 1}(i32 %x)\n %b = call i32 @t{i + 1}(i32 %a)\n ret i32 %b }}\n" for i in range(40)) + "define internal i32 @t40(i32 %x) { %y = add i32 %x, 1\n ret i32 %y }\n"
    ring = "".join(f"define internal i32 @r{i}(i32 %x) {{ %r = call i32 @r{(i + 1) % 1000}(i32 %x)\n ret i32 %r }}\n" for i in range(1000))
    return chain + tree + ring


INVOKE_IR = """
target triple = "x86_64-unknown-linux-gnu"
declare i32 @rust_eh_personality(...)
declare void @panicked() noreturn
@seen = internal global i32 0
define internal i32 @small(ptr %p, i32 %i) { %q = getelementptr i32, ptr %p, i32 %i
 %x = load i32, ptr %q
 %c = icmp eq i32 %x, 0
 br i1 %c, label %bad, label %ok
bad: call void @panicked() noreturn
 unreachable
ok: store i32 7, ptr %q
 ret i32 %x }
define internal i32 @large(ptr %p, i32 %i) {
entry: br label %loop
loop: %k = phi i32 [ 0, %entry ], [ %m, %more ]
 %q = getelementptr i32, ptr %p, i32 %k
 %x = load i32, ptr %q
 %c = icmp eq i32 %x, 0
 br i1 %c, label %bad, label %more
bad: call void @panicked() noreturn
 unreachable
more: store i32 %i, ptr %q
 %m = add nuw i32 %k, 1
 %d = icmp ult i32 %m, 9
 br i1 %d, label %loop, label %ok
ok: ret i32 %x }
""" + "".join(f"""
define i32 @{name}_{callee}(ptr %p, i32 %n) personality ptr @rust_eh_personality {{
entry: br label %loop
loop: %i = phi i32 [ 0, %entry ], [ %j, %next ]
 %s = phi i32 [ 0, %entry ], [ %t, %next ]
 %r = invoke i32 @{callee}(ptr %p, i32 %i) to label %next unwind label %pad
next: %t = add i32 %s, %r
 %j = add nuw i32 %i, 1
 %c = icmp ult i32 %j, %n
 br i1 %c, label %loop, label %done
done: ret i32 %t
pad: %e = landingpad {{ ptr, i32 }} {pad} }}
""" for callee in ("small", "large") for name, pad in (
    ("cleans", "cleanup\n resume { ptr, i32 } %e"),
    ("acts", "cleanup\n store i32 1, ptr @seen\n resume { ptr, i32 } %e"),
    ("catches", "catch ptr null\n ret i32 -1")))


def run_calls(name, text, passes="pare-contract-module", **more):
    out = WORK / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "in.ll").write_text(text)
    run([headers() / "bin/opt", f"-load-pass-plugin={plugin()}", f"-passes={passes}", "-disable-output", out / "in.ll"],
        {"PARE_CONTRACT_OUT": out, "PARE_CONTRACT_CALLS": 1, "PARE_CONTRACT_ACYCLIC": 1000, "LD_LIBRARY_PATH": headers() / "lib", **more})
    return {r.id: r for r in region.load(out)}


def random_calls(seed, count):
    """Helpers that load, store, branch and loop, and callers that mix them with loads and stores of their own. All
    pointers go into one block, so everything can overlap. `far_` keeps the calls, `near_` has them inlined by LLVM."""
    rng, out = random.Random(seed), []
    word = lambda: rng.choice(("x", "y", "x ^ y", "x.wrapping_add(y)", "x.wrapping_mul(0x9e37)", "y >> 3", "x & 0xff", str(rng.getrandbits(16))))  # noqa: E731
    for i in range(count):
        helpers = []
        for h in range(2):
            body, loops = [], rng.random() < .3
            for _ in range(rng.randrange(1, 4)):
                a, w = rng.choice(("p", "p.add((x & 7) as usize)", "p.add((y & 7) as usize)")), word()
                body.append(rng.choice((f"y ^= *{a};", f"*{a} = {w};", f"if x > y {{ *{a} = {w}; }}", f"if y & 1 == 0 {{ x = x.wrapping_add({w}); }} else {{ y = *{a}; }}", f"x = x.rotate_left(5) ^ {w};")))
            text = " ".join(body)
            helpers.append((loops, f"let (mut x, mut y) = (x, y); " + (f"for i in 0..(y & 3) {{ {text} if x == 77 {{ x = i; }} }}" if loops else text) + " x ^ y"))
        lines = []
        for _ in range(rng.randrange(2, 6)):
            a = rng.choice(("p", "q"))
            lines.append(rng.choice((f"*{a} = {word()};", f"x ^= *{a};", f"y = HELP{rng.randrange(2)}({a}, {word()}, {word()});", f"x = x.wrapping_add(HELP{rng.randrange(2)}({a}, x, y));",
                                     f"if x & 4 != 0 {{ y ^= HELP{rng.randrange(2)}({a}, y, x); }}")))
        lines.append(f"x ^= HELP{rng.randrange(2)}(q, y, x);")
        for how, keep in (("never", "far"), ("always", "near")):
            out += [f"#[inline({how})] unsafe fn {keep}{i}_{h}(p: *mut u32, x: u32, y: u32) -> u32 {{ {b} }}" for h, (_, b) in enumerate(helpers)]
            out.append(f"#[no_mangle] pub unsafe fn {keep}_{i}(p: *mut u32, q: *mut u32, x: u32, y: u32) -> u32 {{ let (mut x, mut y) = (x, y); {' '.join(lines)} *p ^ x ^ y }}"
                       .replace("HELP", f"{keep}{i}_"))
    return "\n".join(out)


def among(contracts, name):
    """One region that can look up the others."""
    regions = {}
    for c in contracts:
        regions[c["metadata"]["region_id"]] = region.RegionContract(c, None, regions)
    return regions[name]


def job_region(contracts, name):
    """Runs in the pool: (does the region pass its check, problems)."""
    checked = among(contracts, name).check()
    return checked.ok, checked.problems


def job_discover_in(contracts, name):
    return [(p.candidate.hack, type(p.candidate.claim).__name__, p.requires) for p in hacks.discover(among(contracts, name))[1]]


def job_gate_calls(contract, other):
    r = hacks.gate(region.RegionContract(contract), hacks.Candidate("test", hacks.SameAs(other)))
    return r.proved, r.reason


def job_solvers_only(a, b):
    """Without the sampling that comes first and would notice most mistakes by itself."""
    old, verify.falsified = verify.falsified, lambda *x: False
    try:
        return verify.equivalent(a, b).equivalent
    finally:
        verify.falsified = old


def job_twin(a, b):
    """'proved', 'late', or what is different. Many stores that may all overlap can take a solver very long."""
    old = verify.TIMEOUT_MS, census.BUDGET
    verify.TIMEOUT_MS, census.BUDGET = 3000, 20
    try:
        r, late = census.limited(lambda: verify.equivalent(a, b))
    finally:
        verify.TIMEOUT_MS, census.BUDGET = old
    return "late" if late else "proved" if r.equivalent else r.reason


def job_twins_again(pairs):
    """What `equivalent` says about these pairs and how many steps it takes, one after the other, and once more in the other order."""
    def ask(a, b):
        before = solvers.CLOCK.ms
        r = verify.equivalent(a, b)
        return r.equivalent, r.reason, round(solvers.CLOCK.ms - before, 3)
    return [ask(*p) for p in pairs], [ask(*p) for p in pairs[::-1]][::-1]


def job_accepts(contract, others):
    return audit.accepts(contract, {c["metadata"]["region_id"]: c for c in others})


def job_harmless(contract, bad):
    return audit.harmless(contract, bad)


def job_law(contract, claim):
    p = laws.check(contract, claim)
    return p.ok, p.reason


def closed(regions, name):
    """A region and all regions it refers to, as contracts."""
    out, todo = {}, [name]
    while todo:
        k = todo.pop()
        if k not in out:
            out[k] = regions[k].contract
            todo += [e["child" if e["kind"] == "loop_call" else "callee"] for e in out[k].get("effects", ()) if e["kind"] in schema.CALLS]
    return list(out.values())


class Names(unittest.TestCase):
    """The names of globals come from the program and prove nothing. In release builds many constants have none."""

    SOURCE = """
pub static T: [u8; 4] = [1, 2, 3, 4];
#[no_mangle] pub fn text_ab(x: u32) -> *const u8 { if x & 1 == 0 { b"stream end".as_ptr() } else { b"data error".as_ptr() } }
#[no_mangle] pub fn text_ba(x: u32) -> *const u8 { if x & 1 == 0 { b"data error".as_ptr() } else { b"stream end".as_ptr() } }
#[no_mangle] pub fn times_3(x: u64) -> usize { ((T.as_ptr() as usize) ^ x as usize).wrapping_mul(3) }
#[no_mangle] pub fn times_5(x: u64) -> usize { ((T.as_ptr() as usize) ^ x as usize).wrapping_mul(5) }
"""

    @classmethod
    def setUpClass(cls):
        cls.got = {}
        for kind in ("lib", "cdylib"):  # only the second leaves constants without a name
            out = WORK / f"names-{kind}"
            out.mkdir(parents=True)
            (out / "in.rs").write_text((HEAD + cls.SOURCE).replace('crate_type = "lib"', f'crate_type = "{kind}"'))
            run(RUST + ["-Copt-level=2", "-Crelro-level=partial", f"-Zllvm-plugins={plugin()}", out / "in.rs", "-o", out / "lib.so"], {"PARE_CONTRACT_OUT": out, "PARE_CONTRACT_ACYCLIC": 1000})
            cls.got[kind] = {r.function: r.contract for r in region.load(out)}

    def test_constants_without_a_name_are_not_all_the_same(self):
        for kind, unnamed in (("lib", False), ("cdylib", True)):
            with self.subTest(crate_type=kind):
                a, b = self.got[kind]["text_ab"], self.got[kind]["text_ba"]
                self.assertEqual([not g["name"] for g in a["globals"]], [unnamed] * 2)
                self.assertFalse(apart(job_equal, a, b)[0])
                self.assertFalse(apart(job_gate_calls, a, b)[0])
                self.assertTrue(apart(job_equal, a, copy.deepcopy(a))[0])
                swapped = copy.deepcopy(a)  # the same text of the contract, but the tables have changed places
                x, y = swapped["globals"]
                x["bytes"], y["bytes"] = y["bytes"], x["bytes"]
                self.assertFalse(apart(job_equal, a, swapped)[0])
                self.assertFalse(apart(job_gate_calls, a, swapped)[0])
                same = copy.deepcopy(a)
                same["globals"][1]["name"] = same["globals"][0]["name"] = "both"
                self.assertRaises(schema.SchemaError, schema.validate, same)

    def test_a_name_cannot_talk_to_the_solvers(self):
        a, b = (copy.deepcopy(self.got["lib"][f]) for f in ("times_3", "times_5"))
        for name in ("T\n(assert (= #b0 #b1)) ;", "T\r(assert (= #b0 #b1)) ;", "T\u2028(assert (= #b0 #b1)) ;"):
            for c in (a, b):
                c["globals"][0]["name"] = name
            self.assertFalse(apart(job_solvers_only, a, b))
            self.assertTrue(apart(job_solvers_only, a, a))


@full_only
class Calls(unittest.TestCase):
    """Functions of the same module: written out in place, as one step, or not at all."""

    @classmethod
    def setUpClass(cls):
        def build(name, source, level):
            out = WORK / f"calls-{name}-{level}"
            out.mkdir(parents=True)
            (out / "in.rs").write_text(source.replace('crate_type = "lib"', 'crate_type = "cdylib"'))
            run(RUST + [f"-Copt-level={level}", "-Crelro-level=partial", f"-Zllvm-plugins={plugin()}", out / "in.rs", "-o", out / "lib.so"],
                {"PARE_CONTRACT_OUT": out, "PARE_CONTRACT_CALLS": 1, "PARE_CONTRACT_ACYCLIC": 1000})
            return out / "lib.so", {r.id: r for r in region.load(out)}, schema.load(out).summaries
        with ThreadPoolExecutor(CORES) as t:
            jobs = {o: t.submit(build, "rust", HEAD + CALLS_RS, o) for o in LEVELS}
            jobs.update({("random", o): t.submit(build, "random", HEAD + random_calls(5, cls.RANDOM), o) for o in ("2", "s")})
            jobs["ir"] = t.submit(run_calls, "callees", callees_ir())
            jobs["invoke"] = t.submit(run_calls, "invoke", INVOKE_IR)
            cls.got = {k: v.result() for k, v in jobs.items()}
        # grow_elsewhere is not defined anywhere. Nothing calls it, but the library has to load: lazily.
        cls.loaded = [ct.CDLL(str(v[0]), mode=os.RTLD_LAZY) for v in cls.got.values() if type(v) is tuple]

    RANDOM = 24

    def region(self, name, level="2"):
        return self.got[level][1][name]

    def sound(self, regions, name):
        ok, problems = apart(job_region, closed(regions, name), name)
        self.assertTrue(ok, (name, problems))

    def refused(self, regions, name, contract):
        """The changed contract does not get past the schema, or not past its own check."""
        try:
            schema.validate(contract)
        except (schema.SchemaError, KeyError, IndexError, TypeError):
            return
        others = [c for c in closed(regions, name) if c["metadata"]["region_id"] != name]
        self.assertFalse(apart(job_region, [contract, *others], name)[0], "a wrong contract was accepted")

    def test_inlined_helper_is_the_same_as_writing_it_out(self):
        for o in LEVELS:
            with self.subTest(level=o):
                a, twin, wrong = (self.region(f"pair_{x}#fn", o) for x in ("call", "twin", "wrong"))
                self.assertTrue(a.complete and a.kind == "acyclic_function")
                self.assertEqual([x["depth"] for x in a.metadata["inlined_calls"]], [1, 1])
                self.assertEqual([e for e in a.contract["effects"] if e["kind"] in schema.CALLS], [])
                self.assertEqual(twin.metadata["inlined_calls"], [])
                self.sound(self.got[o][1], a.id)
                self.assertTrue(apart(job_equal, a.contract, twin.contract)[0])
                self.assertEqual(apart(job_gate_calls, a.contract, twin.contract), (True, "proved"))
                self.assertFalse(apart(job_equal, a.contract, wrong.contract)[0])
                self.assertFalse(apart(job_gate_calls, a.contract, wrong.contract)[0])
                for x in range(256):
                    y = x * 37 + 11 & 255
                    self.assertEqual(a.run([x, y], {})[0], call(self.got[o][0], "pair_call", [x, y], ct.c_uint16))
        found = apart(job_discover_in, closed(self.got["2"][1], "digits_loop#L0"), "digits_loop#L0")
        self.assertIn(("isa_cover", "Cover"), {f[:2] for f in found})  # discovery sees through the call
        self.assertIn(("algebra", "Law"), {f[:2] for f in found})

    def test_a_helper_that_writes_and_panics_keeps_its_place(self):
        rng = random.Random(9)
        for o in LEVELS:
            with self.subTest(level=o):
                a, twin, wrong = (self.region(f"order_{x}#fn", o) for x in ("call", "twin", "wrong"))
                self.assertTrue(a.complete and len(a.metadata["inlined_calls"]) == 2)
                self.assertEqual(len(a.panics), 2)
                self.assertTrue(all("in_call" in x for x in a.panics))
                self.sound(self.got[o][1], a.id)
                self.assertTrue(apart(job_equal, a.contract, twin.contract)[0])
                self.assertEqual(apart(job_equal, a.contract, wrong.contract)[0], False)
                for _ in range(40):  # indices that hit the cell the caller stores to
                    b = buffer(rng.randbytes(16))
                    args = [ct.c_void_p(ct.addressof(b)), 4, rng.randrange(3), rng.randrange(3), rng.getrandbits(32)]
                    compare(self, a.contract, self.got[o][0], args, [(b, 0, 16)], ct.c_uint32)
                self.assertIsNone(a.run([64, 4, 4, 0, 1], {64 + i: 0 for i in range(16)}))
        c = self.region("order_call#fn").contract
        for i in [i for i, x in enumerate(c["exits"]) if x["target_kind"] == "noreturn_panic"]:
            for how in ("dropped", "never", "called something else"):
                d = copy.deepcopy(c)
                if how == "dropped":
                    d["exits"].pop(i)
                    d["returns"] = [j for j, x in enumerate(d["exits"]) if x["target_kind"] == "return"]
                elif how == "never":
                    d["exits"][i]["cond"] = next(j for j, n in enumerate(d["body"]["nodes"]) if n["w"] == 1 and j != d["exits"][i]["cond"])
                else:
                    d["exits"][i]["target_kind"] = "normal"
                self.refused(self.got["2"][1], "order_call#fn", d)
        # The same stores in another order do something else.
        stores = [i for i, e in enumerate(c["effects"]) if e["kind"] == "store"]
        d = copy.deepcopy(c)
        for k in ("addr", "value", "guard"):
            d["effects"][stores[0]][k], d["effects"][stores[1]][k] = c["effects"][stores[1]][k], c["effects"][stores[0]][k]
        self.assertFalse(apart(job_gate_calls, c, d)[0])

    def test_calls_nobody_can_describe(self):
        regions = self.got["ir"]
        for name, (_, _, why) in CALLEES.items():
            for r in (regions[f"s_{name}#fn"], regions[f"l_{name}#L0"]):
                with self.subTest(callee=name, kind=r.kind):
                    if why is None:
                        self.assertTrue(r.complete, r.declined)
                        self.assertEqual(len(r.metadata["inlined_calls"]), 1)
                        self.sound(regions, r.id)
                        if name == "good_store":
                            self.assertEqual([e["kind"] for e in r.contract["effects"]], ["store"])
                        continue
                    self.assertFalse(r.usable, "described a call that cannot be described")
                    self.assertEqual(r.declined, [why], r.contract["unaccounted"])
                    self.assertFalse(r.metadata.get("inlined_calls"))
        for f in ("again", "pong"):  # without the recursion they are a fast path, and nobody who calls them may use it
            self.assertTrue(regions[f"{f}#fn"].guarded)
            self.assertEqual({u["reason"] for u in regions[f"{f}#fn"].contract["fallback"]["instead_of"]}, {"recursive_call"})
        # Without the switch every one of them is refused as before.
        for r in region.load(run_opt("callees-off", callees_ir())):
            if r.function.startswith(("s_", "l_")):
                self.assertEqual(r.declined, ["unsupported_call"], r.id)

    def test_interposable_definitions(self):
        """With semantic interposition even a strong definition can be replaced at load time."""
        text = "define i32 @open(i32 %x) { ret i32 %x }\ndefine dso_local i32 @fixed(i32 %x) { ret i32 %x }\n"
        text += "".join(f"define i32 @uses_{f}(i32 %x) {{ %r = call i32 @{f}(i32 %x)\n ret i32 %r }}\n" for f in ("open", "fixed"))
        r = run_calls("interposition", text + '!llvm.module.flags = !{!0}\n!0 = !{i32 1, !"SemanticInterposition", i32 1}')
        self.assertEqual(r["uses_open#fn"].declined, ["external_call"])
        self.assertTrue(r["uses_fixed#fn"].complete)
        self.assertTrue(run_calls("no-interposition", text)["uses_open#fn"].complete)

    def test_misleading_names_do_not_help_or_hurt(self):
        """The impostors of the red team, with calls on: a function called like an intrinsic is an ordinary function
        and its store is in the contract. A library name is refused, since LLVM may give it the library's meaning."""
        r = run_calls("impostors", impostor_ir())
        for name in ("uses_bcmp", "uses_memcmp"):
            mine = [x for x in r.values() if x.function == name]
            self.assertTrue(mine)
            for x in mine:
                self.assertFalse(any(e["kind"] == "mem_compare" for e in x.contract.get("effects", ())))
                self.assertTrue(not x.usable or any(schema.writes(e) or e["kind"] == "fn_call" for e in x.contract["effects"]) or x.metadata["inlined_calls"], x.id)
        red = run_calls("red-ir-calls", red_ir())
        x = next(x for x in red.values() if x.function == "b5_fake_assume" and x.is_loop)
        self.assertEqual(x.contract["body"]["assumes"], [])
        self.assertTrue(not x.usable or x.metadata["inlined_calls"] and any(schema.writes(e) for e in x.contract["effects"]))

    def test_a_call_as_one_step_and_memory(self):
        """Nothing is known about memory after a function that writes: a load may not move across it."""
        for o in LEVELS:
            regions = self.got[o][1]
            with self.subTest(level=o):
                w, r = regions["write_between#fn"], regions["read_between#fn"]
                self.assertTrue(w.complete and r.complete, (w.declined, r.declined))
                self.assertEqual([e["kind"] for e in w.contract["effects"]], ["load", "fn_call", "load"])
                self.assertTrue(schema.writes(w.contract["effects"][1]))
                self.assertEqual({bool(e["writes"]) for e in r.contract["effects"] if e["kind"] == "fn_call"}, {False})
                self.sound(regions, w.id)
                self.sound(regions, r.id)
                # x == y before and after: not provable, and false when the two overlap.
                claim = laws.DeadGuard("node", w.contract["exits"][w.contract["returns"][0]]["values"][0], 1)
                self.assertFalse(apart(job_law, w.contract, claim)[0])
                silent = copy.deepcopy(w.contract)
                silent["effects"][1]["writes"] = []
                silent["footprint"]["dependences"] = []
                self.refused(regions, w.id, silent)
                for overlap in (False, True):
                    b = buffer(bytes(range(1, 33)))
                    at = ct.addressof(b)
                    data = {at + i: i + 1 for i in range(32)}
                    args = [at, 8, at + (4 if overlap else 16), 5]
                    got = w.run(args, data)
                    self.assertEqual(got, [int(not overlap)])
                    self.assertEqual(got[0], call(self.got[o][0], "write_between", [ct.c_void_p(args[0]), 8, ct.c_void_p(args[2]), 5], ct.c_bool))
                    self.assertEqual(bytes(data[at + i] for i in range(32)), b.raw)

    def test_a_call_as_one_step_runs_like_the_machine_code(self):
        rng = random.Random(4)
        for o in LEVELS:
            library, regions, _ = self.got[o]
            for trial in range(12):
                b = buffer(rng.randbytes(64))
                p, n = ct.addressof(b), rng.randrange(20)
                for name, args, returns in (("read_between", [ct.c_void_p(p), n, ct.c_void_p(p + rng.randrange(40))], ct.c_bool), ("on_stack", [rng.getrandbits(32), rng.getrandbits(32)], ct.c_uint32),
                                            ("hash_each", [ct.c_void_p(p), n, ct.c_void_p(p + 4 * rng.randrange(10)), rng.randrange(5)], None),
                                            ("sure_two", [ct.c_void_p(p), n, ct.c_void_p(p + rng.randrange(40))], ct.c_uint32)):
                    with self.subTest(function=name, level=o, trial=trial):
                        r = regions[f"{name}#fn"]
                        self.assertTrue(r.complete, r.declined)
                        data = {p + i: b.raw[i] for i in range(64)}
                        places = {k: 0x1000 * (k + 1) for k in range(len(r.contract["body"]["opaque"]))}
                        got = r.run([a if isinstance(a, int) else a.value for a in args], data, places)
                        if got is None:
                            continue  # it panics, the machine would not come back
                        want = call(library, name, args, returns)
                        if returns is not None:
                            self.assertEqual(got[0], want)
                        self.assertEqual(bytes(data[p + i] for i in range(64)), b.raw)

    def test_whole_functions_claim_only_what_they_can_show(self):
        """Two results of a nested loop that belong together, and a nested loop that reads one of several tables."""
        rng = random.Random(6)
        for o in LEVELS:
            library, regions, _ = self.got[o]
            with self.subTest(level=o):
                r = regions["next_after#fn"]
                self.assertTrue(r.complete and r.kind == "function", r.declined)
                self.sound(regions, r.id)
                for _ in range(20):
                    b, out = buffer(bytes(rng.choice((13, 65, 66, 67, 68, 69, 70, 5)) for _ in range(24))), buffer(bytes(8))
                    at = ct.addressof(b), ct.addressof(out)
                    data = {**{at[0] + i: b.raw[i] for i in range(24)}, **{at[1] + i: 0 for i in range(8)}}
                    got = r.run([at[0], at[0] + 20, at[1]], data)
                    self.assertEqual(got[0], call(library, "next_after", [ct.c_void_p(at[0]), ct.c_void_p(at[0] + 20), ct.c_void_p(at[1])], ct.c_uint32))
                    self.assertEqual(bytes(data[at[1] + i] for i in range(8)), out.raw)
                t = regions["text_len#fn"]
                self.assertTrue(t.complete, t.declined)
                self.sound(regions, t.id)
                self.assertRaises(verify.Unsupported, t.run, [0], {})  # nobody knows where the texts are
                texts = sorted({g["bytes"] for g in t.contract["globals"]})
                where = {schema.global_name(c, i): 0x5000 + 0x100 * texts.index(g["bytes"]) for c in closed(regions, t.id) for i, g in enumerate(c["globals"])}
                data = {0x5000 + 0x100 * j + i: x for j, text in enumerate(texts) for i, x in enumerate(bytes.fromhex(text))}
                self.assertEqual([t.run([x], data, where)[0] for x in range(3)], [call(library, "text_len", [x], ct.c_uint64) for x in range(3)])

    def test_what_a_call_says_is_compared_with_the_function(self):
        regions = self.got["2"][1]
        for name in ("sure_two#fn", "write_between#fn", "hash_each#L0"):
            c = regions[name].contract
            self.sound(regions, name)
            k = next(i for i, e in enumerate(c["effects"]) if e["kind"] == "fn_call")
            e = c["effects"][k]
            changes = {"no reads": {"reads": []}, "no writes": {"writes": []}, "wrong objects": {"reads": [0], "arg_objects": [-1] * len(e["arg_objects"])}, "another function": {"callee": "nowhere#fn"},
                       "fewer arguments": {"args": e["args"][1:]}, "arguments in another order": {"args": e["args"][::-1]}, "no results": {"returns": []}, "cannot panic": {"can_panic": False},
                       "cannot panic at all": {"can_panic": False, "selectors": [], "exits": e["exits"][:1]}, "always comes back": {"exits": [e["guard"], *e["exits"][1:]]}, "itself": {"callee": name}}
            for what, change in changes.items():
                if all(e[key] == v for key, v in change.items()) or what == "arguments in another order" and len({c["body"]["nodes"][n]["w"] for n in e["args"]}) == 1:
                    continue
                if what == "always comes back" and not e["can_panic"]:
                    continue
                with self.subTest(region=name, change=what):
                    d = copy.deepcopy(c)
                    d["effects"][k].update(copy.deepcopy(change))
                    self.refused(regions, name, d)
            with self.subTest(region=name, change="a function that is not described"):
                missing = [x for x in closed(regions, name) if x["metadata"]["region_id"] != e["callee"]]
                self.assertFalse(apart(job_region, missing, name)[0])
        # Two calls of the same function are two unknown results, and no equivalence is claimed across them.
        same = regions["hash_each#fn"].contract, regions["hash_each#fn"].contract
        self.assertFalse(apart(job_equal, *same)[0])
        self.assertEqual(verify.replaces(*(regions["write_between#fn"].contract,) * 2).reason, "a call that was not inlined")

    def test_panics_and_unwinding_through_a_call(self):
        regions = self.got["invoke"]
        for callee in ("small", "large"):
            for name, acts in (("cleans", False), ("acts", True)):
                r = regions[f"{name}_{callee}#L0"]
                with self.subTest(region=r.id):
                    self.assertTrue(r.complete, r.declined)
                    self.assertEqual([x["effects_on_the_way"] for x in r.panics], [acts])
                    self.assertEqual([e["kind"] for e in r.contract["effects"]], ["fn_call"] if callee == "large" else ["load", "store"])
                    self.assertEqual(any(e.get("can_panic") for e in r.contract["effects"]), callee == "large")
                    self.sound(regions, r.id)
                    d = copy.deepcopy(r.contract)
                    d["exits"] = [x for x in d["exits"] if x["target_kind"] != "noreturn_panic"]
                    self.refused(regions, r.id, d)
            r = regions[f"catches_{callee}#L0"]
            self.assertEqual((r.usable and not r.guarded, r.declined or ["guarded"]), (False, ["unsupported_call"]), r.contract["unaccounted"])

    def test_a_fast_path_is_never_the_whole_thing(self):
        for o in LEVELS:
            library, regions, summaries = self.got[o]
            for name in ("push_one#fn", "push_all#L0"):
                with self.subTest(region=name, level=o):
                    r = regions[name]
                    c = r.contract
                    self.assertEqual((r.guarded, r.usable, r.complete), (True, True, False))
                    self.assertEqual((c["region_mode"], c["has_fallback_exit"], len(r.fallbacks)), ("guarded_fast_path", True, 1))
                    self.assertEqual(c["fallback_guard"], [r.fallbacks[0]["cond"]])
                    self.assertEqual({u["reason"] for u in c["fallback"]["instead_of"]}, {"external_call"})
                    self.sound(regions, name)
                    found = apart(job_discover_in, [c], name)
                    self.assertTrue(all(hacks.FAST_PATH in requires for _, _, requires in found), found)
                    self.assertFalse({f[1] for f in found} & {"SameAs", "Named"})
                    self.assertFalse(verify.equivalent(c, c).equivalent)
                    self.assertFalse(hacks.gate(r, hacks.Candidate("test", hacks.SameAs(c))).proved)
            r = regions["push_one#fn"]
            for length, cap in ((0, 4), (3, 4), (4, 4), (0, 0)):  # leaves exactly when len == cap
                b, v = buffer(bytes(8)), buffer(bytes(24))
                v.raw = b"".join(x.to_bytes(8, "little") for x in (ct.addressof(b), length, cap))
                data = {ct.addressof(x) + i: x.raw[i] for x, n in ((b, 8), (v, 24)) for i in range(n)}
                if length == cap:
                    self.assertRaises(verify.LeftFastPath, r.run, [ct.addressof(v), 65], data)
                    continue
                r.run([ct.addressof(v), 65], data)
                call(library, "push_one", [ct.c_void_p(ct.addressof(v)), 65])
                self.assertEqual(data, {ct.addressof(x) + i: x.raw[i] for x, n in ((b, 8), (v, 24)) for i in range(n)})
            # A caller does not get to use the fast path of what it calls.
            far = regions["push_twice#fn"]
            self.assertFalse(far.usable, far.contract.get("effects"))
            self.assertEqual(far.declined, ["incomplete_callee"])
            # Counted apart, in the compiler's own summary and in the census.
            total = {k: sum(s[k] for s in summaries) for k in ("loops", "complete", "guarded", "acyclic", "acyclic_complete", "acyclic_guarded")}
            mine = [r for r in regions.values() if not r.metadata.get("on_demand")]
            for kind, key in (("loop", ""), ("acyclic_function", "acyclic_")):
                self.assertEqual(total[key + "complete"], sum(r.complete for r in mine if r.kind == kind))
                self.assertEqual(total[key + "guarded"], sum(r.guarded for r in mine if r.kind == kind))
            n = census.tally(library.parent, {"in"})["counts"]["own"]
            self.assertEqual((n["complete"], n["guarded"], n["acyclic_complete"], n["acyclic_guarded"]),
                             (total["complete"], total["guarded"], total["acyclic_complete"], total["acyclic_guarded"]))
            self.assertLess(n["complete"] + n["guarded"], n["loops"] + 1)

    def test_the_audit_corrupts_calls_and_fast_paths(self):
        """What `census.py audit` does to contracts of real crates, here on small ones."""
        regions, seen = self.got["2"][1], set()
        for name in ("sure_two#fn", "write_between#fn", "hash_each#L0", "order_call#fn", "push_one#fn", "push_all#L0"):
            for what, bad in audit.tampered(regions[name].contract, random.Random(name)):
                with self.subTest(region=name, change=what):
                    seen.add(what)
                    self.assertFalse(apart(job_accepts, bad, [c for c in closed(regions, name) if c["metadata"]["region_id"] != name]))
        self.assertGreaterEqual(len(seen), 9, seen)
        # A change that does no harm is told from one that does: the same condition written differently, and its opposite.
        c = copy.deepcopy(regions["push_one#fn"].contract)
        i, nodes = c["fallback"]["exits"][0], c["body"]["nodes"]
        was = c["exits"][i]["cond"]
        nodes += [{"op": "const", "w": 1, "v": "0"}, {"op": "and", "w": 1, "a": [was, was]}, {"op": "eq", "w": 1, "a": [was, len(nodes)]}]
        for new, same in ((len(nodes) - 2, True), (len(nodes) - 1, False)):
            bad = copy.deepcopy(c)
            bad["exits"][i]["cond"], bad["fallback_guard"] = new, [new]
            proved, shown, samples = apart(job_harmless, c, bad)
            self.assertEqual((proved, shown is None, samples > 0), (same, same, True), shown)
        gone = copy.deepcopy(c)
        del gone["exits"][i]
        proved, shown, _ = apart(job_harmless, c, gone)
        self.assertTrue(not proved and shown, "an exit that is taken was left out")

    def test_a_changed_fast_path_is_refused(self):
        regions = self.got["2"][1]
        for name in ("push_one#fn", "push_all#L0"):
            c = regions[name].contract
            i = c["fallback"]["exits"][0]
            other = next(j for j, n in enumerate(c["body"]["nodes"]) if n["w"] == 1 and j != c["fallback_guard"][0])

            def change(what):
                d = copy.deepcopy(c)
                if what == "said to be whole":
                    d["region_mode"] = "full"
                elif what == "said to be whole, everything about it removed":
                    d["region_mode"] = "full"
                    del d["fallback"], d["fallback_guard"], d["has_fallback_exit"]
                elif what == "the exit is an ordinary one":
                    d["exits"][i]["target_kind"] = "normal" if d["kind"] == "loop" else "return"
                elif what == "the exit is a panic":
                    d["exits"][i].update(target_kind="noreturn_panic", noreturn_callee="x", effects_on_the_way=False)
                elif what == "exit dropped":
                    d["exits"].pop(i)
                    d.update(region_mode="full", has_fallback_exit=False)
                    del d["fallback"], d["fallback_guard"]
                    for r in d["accounting"]["roles"]:
                        r[1] = "panic_path" if r[1] == "fallback_path" else r[1]
                    if "returns" in d:
                        d["returns"] = [j for j, x in enumerate(d["exits"]) if x["target_kind"] == "return"]
                elif what == "another guard":
                    d["fallback_guard"] = [other]
                elif what == "another guard, on the exit too":
                    d["fallback_guard"] = [other]
                    d["exits"][i]["cond"] = other
                elif what == "no word on the reason":
                    d["fallback"]["instead_of"] = []
                elif what == "no exit named":
                    d["fallback"]["exits"], d["fallback_guard"] = [], []
                return d
            for what in ("said to be whole", "said to be whole, everything about it removed", "the exit is an ordinary one", "the exit is a panic", "exit dropped", "another guard",
                         "another guard, on the exit too", "no word on the reason", "no exit named"):
                with self.subTest(region=name, change=what):
                    self.refused(regions, name, change(what))

    def test_random_helpers_against_llvms_inliner(self):
        """The contract with the calls taken in by the plugin is proved equal to the one of a twin that LLVM's own
        inliner made, and both do what the machine code does."""
        rng, twins, checks, steps = random.Random(2), {}, {}, 0
        for o in ("2", "s"):
            library, regions, _ = self.got["random", o]
            for i in range(self.RANDOM):
                far, near = regions[f"far_{i}#fn"], regions.get(f"near_{i}#fn")
                with self.subTest(function=i, level=o):
                    self.assertTrue(far.complete, far.declined)
                    self.assertTrue(far.metadata["inlined_calls"] or any(e["kind"] == "fn_call" for e in far.contract["effects"]))
                    for trial in range(12):
                        b = buffer(rng.randbytes(64))
                        p, x, y = ct.addressof(b), *(rng.choice((rng.getrandbits(32), rng.randrange(16), 77)) for _ in range(2))
                        q = p + 4 * rng.randrange(8)
                        data = {p + j: b.raw[j] for j in range(64)}
                        got = far.run([p, q, x, y], data)
                        self.assertEqual(got[0], call(library, f"far_{i}", [ct.c_void_p(p), ct.c_void_p(q), x, y], ct.c_uint32))
                        self.assertEqual(bytes(data[p + j] for j in range(64)), b.raw)
                    checks[i, o] = Answer(job_region, (closed(regions, far.id), far.id))
                    if near is not None and all(r.kind == "acyclic_function" and not any(e["kind"] in schema.CALLS for e in r.contract["effects"]) for r in (far, near)):
                        twins[i, o] = far, near, Answer(job_twin, (far.contract, near.contract))
                    else:
                        steps += any(e["kind"] == "fn_call" for e in far.contract["effects"])
        for key, answer in checks.items():
            with self.subTest(self_check=key):
                self.assertEqual(answer.result(), (True, []))
        said = {key: answer.result() for key, (_, _, answer) in twins.items()}
        for key, (far, near, _) in twins.items():
            with self.subTest(twin=key):  # LLVM may load in another order, so what counts is what is left behind
                for _ in range(60):
                    raw, q = rng.randbytes(64), 0x1000 + 4 * rng.randrange(8)
                    x, y = (rng.choice((rng.getrandbits(32), rng.randrange(16), 77)) for _ in range(2))
                    one, two = ({0x1000 + j: raw[j] for j in range(64)} for _ in range(2))
                    self.assertEqual((far.run([0x1000, q, x, y], one), one), (near.run([0x1000, q, x, y], two), two))
        print(f"\nrandom helpers: {len(twins)} pairs of twins, {sum(v == 'proved' for v in said.values())} proved equal, the others not proved in the time given; {steps} with a call as one step", file=sys.stderr)
        self.assertGreater(sum(v == "proved" for v in said.values()), len(said) // 2, said)
        self.assertGreater(steps, 5)
        once, again = apart(job_twins_again, [(far.contract, near.contract) for key, (far, near, _) in twins.items() if said[key] == "proved" and key[1] == "s"])
        self.assertEqual(once, again)  # whatever was asked before
        self.assertGreater(sum(ms > 100 for *_, ms in once), 1, once)

    def test_deep_and_wide_call_graphs(self):
        """A chain, a tree with shared parts and a big cycle: every function gets an answer, quickly, and no stack runs out."""
        n = 3000
        r = run_calls("deep", graph_ir(n))
        self.assertEqual({r[f"r{i}#fn"].declined[0] for i in range(1000)}, {"recursive_call"})
        self.assertTrue(all(r[f"c{i}#fn"].usable or r[f"c{i}#fn"].declined for i in range(n)))
        self.assertTrue(r[f"c{n - 20}#fn"].complete and r["t38#fn"].complete)
        self.assertEqual(r["t38#fn"].run([5], {}), [9])
        self.assertEqual(r["t30#fn"].run([5], {}), [5 + 1024 & 0xFFFFFFFF])
        self.assertEqual(len(r), n + 1 + 41 + 1000)

    def test_full_lto_visits_functions_one_at_a_time(self):
        """There the hook sees functions that were changed since they were described for a caller."""
        for text, name in ((callees_ir(), "lto-callees"), (INVOKE_IR, "lto-invoke")):
            r = run_calls(name, text, "lto<O2>")
            self.assertTrue(r)
            raw = [json.loads(x)["metadata"]["region_id"] for f in (WORK / name).glob("*.jsonl") for x in f.read_text().splitlines() if '"pare.region_contract.v2"' in x]
            self.assertEqual(len(raw), len(set(raw)))
            for x in r.values():
                if x.usable:
                    self.sound(r, x.id)

    def test_object_code_is_the_same(self):
        """No plugin, plugin idle, plugin describing calls: byte for byte the same object, also with unwinding."""
        out = WORK / "calls-objects"
        out.mkdir(parents=True)
        sources = {"calls": HEAD + CALLS_RS, "corpus": corpus(), "random": HEAD + random_calls(5, self.RANDOM), "straight": HEAD + STRAIGHT_RS}
        for name, text in sources.items():
            (out / f"{name}.rs").write_text(text)

        def build(name, level, panic, mode):
            o = out / f"{name}-{level}-{panic}-{mode}"
            o.mkdir()
            env = {"PARE_CONTRACT_OUT": o, "PARE_CONTRACT_CALLS": 1, "PARE_CONTRACT_FUNCTION": 1} if mode == "active" else {}
            run(["rustc", "--edition=2021", "--cap-lints=allow", f"-Cpanic={panic}", "-Ccodegen-units=1", f"-Copt-level={level}", "--emit=obj", *([f"-Zllvm-plugins={plugin()}"] if mode != "none" else []),
                 out / f"{name}.rs", "-o", o / "x.o"], env)
            if mode == "active":
                self.assertTrue(list(o.glob("*.jsonl")))
            return (o / "x.o").read_bytes()
        with ThreadPoolExecutor(CORES) as t:
            jobs = {(n, o, p, m): t.submit(build, n, o, p, m) for n in sources for o in LEVELS for p in ("abort", "unwind") for m in ("none", "idle", "active") if p == "abort" or n == "calls"}
        for (n, o, p, m), got in jobs.items():
            with self.subTest(source=n, level=o, panic=p, mode=m):
                self.assertEqual(got.result(), jobs[n, o, p, "none"].result())


# -- laws in cases, bit buffers, laws across calls -----------------------------------------------

DEEP_RS = r"""
#[no_mangle] pub fn tagged(out: &mut [u8], s: &[u8], seen: &[u8; 64]) -> u32 { let (mut last, mut run) = (0u8, 0u32);
    for (o, &b) in out.iter_mut().zip(s) { if b < 64 { last = seen[b as usize]; } else if b < 128 { last = last.wrapping_add(b & 63); } else if b < 192 { run += (b & 63) as u32; } else { last = 0; run = 0; } *o = last; } run }
#[no_mangle] pub fn tagged__other(out: &mut [u8], s: &[u8], seen: &[u8; 64]) -> u32 { let (mut last, mut run) = (0u8, 0u32);
    for (o, &b) in out.iter_mut().zip(s) { if b < 64 { last = seen[b as usize]; } else if b < 128 { last = last.wrapping_add(b & 31); } else if b < 192 { run += (b & 63) as u32; } else { last = 0; run = 0; } *o = last; } run }
#[no_mangle] pub fn mixed(s: &[u32]) -> u32 { let mut t = 7u32; for &b in s { t = if b & 1 != 0 { (t.wrapping_mul(0x9e3779b1) ^ b).rotate_left(5).wrapping_mul(b | 1).wrapping_add(t >> 7) } else { t ^ b }; } t }
#[no_mangle] pub fn pairs(s: &[u8; 8]) -> u64 { let a = digits(s[..4].try_into().unwrap()); if a == !0 { return !0; } let b = digits(s[4..].try_into().unwrap()); if b == !0 { return !0; } (a as u64) << 32 | b as u64 }
#[inline(always)] fn digits(p: &[u8; 4]) -> u32 { let mut v = 0u32; for &b in p { let d = b.wrapping_sub(b'0'); if d > 9 { return !0; } v = v * 10 + d as u32; } v }

#[no_mangle] pub unsafe fn low_first(mut p: *const u8, out: *mut u8, n: usize) -> u32 { let (mut buf, mut bits) = (0u32, 0u32);
    for i in 0..n { if bits < 5 { buf |= (*p as u32) << bits; p = p.add(1); bits += 8; } *out.add(i) = (buf & 31) as u8; buf >>= 5; bits -= 5; } buf ^ bits }
#[no_mangle] pub unsafe fn low_first__bits_off(mut p: *const u8, out: *mut u8, n: usize) -> u32 { let (mut buf, mut bits) = (0u32, 0u32);
    for i in 0..n { if bits < 5 { buf |= (*p as u32) << bits; p = p.add(1); bits += 8; } *out.add(i) = (buf & 31) as u8; buf >>= 5; bits -= 4; } buf ^ bits }
#[no_mangle] pub unsafe fn high_first(mut p: *const u8, out: *mut u8, n: usize) -> u64 { let (mut buf, mut bits) = (0u64, 0u32);
    for i in 0..n { if bits < 11 { buf |= (*(p as *const u16) as u64) << (48 - bits); p = p.add(2); bits += 16; } *out.add(i) = (buf >> 53) as u8; buf <<= 11; bits -= 11; } buf ^ bits as u64 }
#[no_mangle] pub unsafe fn high_first__bits_off(mut p: *const u8, out: *mut u8, n: usize) -> u64 { let (mut buf, mut bits) = (0u64, 0u32);
    for i in 0..n { if bits < 11 { buf |= (*(p as *const u16) as u64) << (47 - bits); p = p.add(2); bits += 16; } *out.add(i) = (buf >> 53) as u8; buf <<= 11; bits -= 11; } buf ^ bits as u64 }
#[no_mangle] pub unsafe fn in_a_case(mut p: *const u8, out: *mut u8, s: *const u8, n: usize) -> u32 { let (mut buf, mut bits, mut last) = (0u32, 0u32, 0u8);
    for i in 0..n { let b = *s.add(i); if b < 100 { if bits < 7 { buf |= (*p as u32) << bits; p = p.add(1); bits += 8; } last = (buf & 127) as u8; buf >>= 7; bits -= 7; } else if b < 200 { last = b; } else { last = last.wrapping_add(b); } *out.add(i) = last; } buf ^ bits }

#[no_mangle] pub fn checksum(s: &[u8]) -> u32 { let (mut a, mut b) = (1u32, 0u32); for c in s.chunks(5552) { for &x in c { a = a.wrapping_add(x as u32); b = b.wrapping_add(a); } a %= 65521; b %= 65521; } b << 16 | a }
#[no_mangle] pub fn row_sums(s: &[u32], w: usize, out: &mut [u32]) { for (o, r) in out.iter_mut().zip(s.chunks_exact(w)) { let mut t = 0u32; for &x in r { t = t.wrapping_add(x); } *o = t; } }
#[inline(never)] fn total(s: &[u32]) -> u32 { let mut t = 0u32; for &x in s { t = t.wrapping_add(x); } t }
#[no_mangle] pub fn two_totals(a: &[u32], b: &[u32]) -> u32 { if a.len() > b.len() { total(a) ^ total(b) } else { total(a) } }
#[inline(never)] fn stirred(s: &[u32]) -> u32 { let mut t = 7u32; for &b in s { t = (t.wrapping_mul(0x9e3779b1) ^ b).rotate_left(5).wrapping_mul(b | 1).wrapping_add(t >> 7) ^ t.rotate_left(b & 15) & (b + 3) | 1; } t }
#[no_mangle] pub fn total_or_stirred(a: &[u32], b: &[u32]) -> u32 { if a.len() > b.len() { total(a) ^ stirred(b) } else { total(a) } }
#[inline(always)] fn round(t: u32, b: u32, k: u32) -> u32 { (t.wrapping_mul(k) ^ b).rotate_left(t & 31).wrapping_mul(b | k).wrapping_add(t >> (b & 15)) ^ t.rotate_left(b >> 27) & (b + k) }
#[inline(never)] fn churned(s: &[u32]) -> u32 { let (mut t, mut u) = (7u32, 9u32); for &b in s { let mut k = 0x9e3779b1u32; for _ in 0..8 { let v = round(t, b ^ u, k); u = round(u, t, !k); t = v; k = k.wrapping_mul(5) + 1; } } t ^ u }
#[no_mangle] pub fn total_or_churned(a: &[u32], b: &[u32]) -> u32 { if a.len() > b.len() { total(a) ^ churned(b) } else { total(a) } }
"""


def job_deep(contracts, name):
    """What discovery says about everything one region does: [(kind of claim, claim, summary, requires)], and the settled contract."""
    r, proofs = hacks.discover(among(contracts, name))
    return [(type(p.candidate.claim).__name__, p.candidate.claim, p.summary, p.requires) for p in proofs if type(p.candidate.claim) in hacks.WHOLE], r.contract


def job_judge(contracts, name, claims):
    """What the gate says about each claim: (proved, reason, summary)."""
    r = among(contracts, name).settled()
    return [(p.proved, p.reason, p.summary) for p in (hacks.gate(r, hacks.Candidate("test", x)) for x in claims)]


def job_deep_audit(contracts, name, claim):
    others = {c["metadata"]["region_id"]: c for c in contracts if c["metadata"]["region_id"] != name}
    says = json.loads(json.dumps(hacks.in_words(claim)))  # the way `census.py audit` gets it
    return audit.audit(among(contracts, name).settled().contract, audit.claim_of(says.pop("claim"), says), 1, others)


def job_strict(contracts, name, claims):
    """(how many of these claims are proved, what was counted) with both solvers behind every step and goal."""
    old = verify.TIMEOUT_MS
    verify.TIMEOUT_MS, verify.STRICT_SMT = 4000, True
    verify.STRICT_LOG.clear()
    try:
        with verify.one_builder():
            proved = [p for p, *_ in job_judge(contracts, name, claims)]
        return sum(proved), dict(verify.STRICT_LOG)
    finally:
        verify.TIMEOUT_MS, verify.STRICT_SMT = old, False


def job_both_ways(contracts, name, most):
    """The questions that come up in discovering things about a region, put to each solver through its interface and as SMT-LIB text.
    ({(solver, answer): how often}, [questions with two different answers], how often one way was too slow)"""
    asked, tally, wrong, slow = {}, collections.Counter(), [], 0
    refute = solvers.Session.refute

    def listen(self, ts, exact, limit):
        r = refute(self, ts, exact, limit)
        asked.setdefault((exact, solvers.smtlib(ts, exact)), (self, list(ts)))
        return r
    solvers.Session.refute = listen
    old = census.BUDGET, verify.TIMEOUT_MS
    census.BUDGET, verify.TIMEOUT_MS = 8, 1000
    try:
        census.limited(lambda: hacks.discover(among(contracts, name)))
    finally:
        solvers.Session.refute = refute
        census.BUDGET, verify.TIMEOUT_MS = old
    some = random.Random(5).sample(sorted(asked), min(most, len(asked)))
    for exact, text in some:
        session, ts = asked[exact, text]
        for solver, by_text in ((solvers.InBitwuzla, solvers._run_bitwuzla), (solvers.InZ3, solvers._run_z3)):
            answers = session.ask(solver, ts, exact, 700), by_text(text, 700)
            if "unknown" in answers:
                slow += 1
            elif answers[0] != answers[1]:
                wrong.append((solver.__name__, answers, text))
            else:
                tally[solver.__name__, answers[0]] += 1
            if solver is solvers.InBitwuzla:  # the solver that is kept, which has a history by now
                kept = session.ask(solver, ts, exact, 100)
                if "unknown" not in (kept, answers[1]):
                    tally["kept", kept] += 1
                    few = session.solvers[solver][0].few
                    if kept != answers[1] or few is not None and by_text(solvers.smtlib([ts[i] for i in few], exact), 700) == "sat":
                        wrong.append(("kept", kept, answers[1], few, text))
    return dict(tally), wrong, slow


def job_trimmed(contract, seed):
    """(how often a term became shorter, assignments for which it is not the same as before) under facts that hold, for `Reader.trimmed` and `shorter`."""
    rng, shorter, wrong = random.Random(seed), 0, []
    reader = laws.Reader(contract)
    b, names, reader.asks, reader.brief = reader.b, ("tx", "ty", "tz"), True, False
    for trial in range(150):
        pool = [(b.sym(n, 4), None) for n in names]
        for _ in range(12):
            t = random_node(rng, b, pool, concrete=False)
            pool += [t] if t else []
        made = [t for t, _ in pool[3:] if t.op != "const"]
        bits = [t for t in made if t.w == 1]
        if len(bits) < 3:
            continue
        facts, t = rng.sample(bits, 2), rng.choice([b.and_(*rng.sample(bits, 2)), b.or_(*rng.sample(bits, 2)), b.inv(b.and_(*rng.sample(bits, 2))), made[-1]])
        for u in (reader.trimmed(t, facts), reader.shorter(t, None, facts)[0]):
            shorter += u is not t
            for v in range(4096) if u is not t else ():
                env, memo = {n: v >> 4 * i & 15 for i, n in enumerate(names)}, {}
                if all(term_value(h, env, memo) for h in facts) and term_value(t, env, memo) != term_value(u, env, memo):
                    wrong.append((trial, env, repr(t)[:200], repr(u)[:200]))
                    break
    return shorter, wrong


def job_texts(contract, seed, count):
    """(number of terms, how many share their text with another, pairs with the same text and width but different values)"""
    rng = random.Random(seed)
    reader = laws.Reader(contract)
    b, by_text, wrong, shared, widths = reader.b, {}, [], 0, {"tx": 8, "ty": 8, "tz": 16, "tu": 32, "tv": 64, "tc": 1}
    first = [b.sym(n, w) for n, w in widths.items()]
    reader.kinds.update({t.id: "fresh" for t in first})
    envs = [{n: value(rng, w) for n, w in widths.items()} for _ in range(60)]
    ops = [o for o in schema.OPS if o not in ("gep", "crc32c", "freeze")]

    def grown(pool):
        op = rng.choice(ops)
        shape, x = schema.OPS[op], rng.choice(pool)
        args = [rng.choice([p for p in pool if p.w == 1])] if shape[0] == "1" else []
        while len(args) < len(shape):  # often a number, and often the same one
            args.append(x if len(args) == (shape[0] == "1") else rng.choice([p for p in pool if p.w == x.w] + [b.const(x.w, rng.choice((0, 1, 3, 5, 7, 128, 255, 256, -1, -2, -5)) & mask(x.w)) for _ in range(3)]))
        w = 1 if shape == "==" else x.w
        if op in ("zext", "sext", "trunc"):
            w = rng.choice([v for v in (1, 4, 6, 8, 16, 32, 64, 128) if (v < x.w if op == "trunc" else v > x.w)] or [0])
        if not w or x.w > 128 or op == "bswap" and x.w % 16 or op in ("udiv", "urem", "sdiv", "srem") and (args[1].op != "const" or not args[1].val) or x.w == 1 and op in ("smul_ov", "sdiv", "srem"):
            return None
        t = b.apply(op, w, args)
        if op in laws.WRITTEN_OUT and t.args and all(a.id < t.id for a in args):
            reader.whole.setdefault(t.id, (op, tuple(args)))
        return t
    seen = {}
    for _ in range(count):
        pool = list(first)
        for _ in range(rng.randrange(1, 5)):
            t = grown(pool)
            pool += [t] if t is not None and not b.large(t) else []
        for t in pool[len(first):]:
            seen[t.id] = t
    for t in seen.values():
        text = reader.text(t)
        if "..." in text or " more)" in text:
            continue
        values = [term_value(t, env) for env in envs]
        twin = by_text.setdefault((t.w, text), (t, values))
        shared += twin[0] is not t
        if twin[1] != values:
            wrong.append((text, repr(twin[0]), repr(t), t.w))
    return len(seen), shared, wrong


def job_cache(directory, contracts, name, claim, false_claim):
    """Everything that is done to a proof cache, in one worker: {what: (proved, hits, misses, rejected)}."""
    from pare_contract import proof_cache
    os.environ.update(PARE_CONTRACT_CACHE=str(directory / "cache"), PARE_CONTRACT_CACHE_KEY=str(directory / "key/cache.key"))
    r, out = among(contracts, name).settled(), {}

    def ask(what, region=r, x=claim):
        proof_cache._open.cache_clear()  # like a new process: everything is read from disk
        got = hacks.gate(region, hacks.Candidate("test", x))
        c = proof_cache.current()
        out[what] = got.proved, c.hits, c.misses, c.rejected
        return got

    def entries():
        return [(f, line) for f in sorted((directory / "cache").iterdir()) for line in f.read_bytes().splitlines()]

    def write(lines):
        for f in (directory / "cache").iterdir():
            f.unlink()
        for f, line in lines:
            with open(f, "ab") as o:
                o.write(line + b"\n")
    try:
        first, second = ask("new"), ask("again")
        out["same answer"] = (first.proved, first.reason, first.requires, first.summary) == (second.proved, second.reason, second.requires, second.summary)
        ask("false claim", x=false_claim)
        ask("false claim again", x=false_claim)
        kept = entries()
        said = lambda line: json.loads(zlib.decompress(bytes.fromhex(line.split()[2].decode())))  # noqa: E731
        (yes, _), (no, place) = (next((line, f) for f, line in kept if type(said(line)["is"]) is list and said(line)["is"][0] is ok and said(line)["is"][1] != "") for ok in (True, False))
        write([(place, b" ".join((no.split()[0], *yes.split()[1:])))])  # the entry of the true claim under the name of the false one
        ask("moved to the false claim", x=false_claim)
        body = said(no)
        body["is"][0] = True  # "proved"
        forged = zlib.compress(proof_cache.canonical(body), 1).hex().encode()
        write([(place, b" ".join((*no.split()[:2], forged)))])
        ask("changed to say proved", x=false_claim)
        write([(place, b" ".join((no.split()[0], hashlib.sha256(forged).hexdigest().encode(), forged)))])
        ask("changed, with a checksum that fits", x=false_claim)
        write([(place, no[:-7])])
        ask("cut off", x=false_claim)
        write(kept)
        ask("put back")
        other = copy.deepcopy(r.contract)
        other["body"]["nodes"].append({"op": "const", "w": 8, "v": "1"})
        ask("another contract", region=region.RegionContract(other, None, r.regions))
        checker = proof_cache.checker
        proof_cache.checker = lambda: "0" * 64
        ask("another checker")
        proof_cache.checker = checker
        verify.TIMEOUT_MS += 1
        ask("another time limit")
        verify.TIMEOUT_MS -= 1
        (directory / "key/cache.key").write_bytes(b"x" * 32)
        ask("another key")
        out["key is private"] = oct((directory / "key/cache.key").stat().st_mode & 0o777)
    finally:
        del os.environ["PARE_CONTRACT_CACHE"], os.environ["PARE_CONTRACT_CACHE_KEY"]
        proof_cache._open.cache_clear()
    ask_without = hacks.gate(r, hacks.Candidate("test", claim)).proved
    out["off"] = ask_without, proof_cache.current() is None
    return out


def job_rows(contracts, names, slow):
    """Everything discovery says about these regions, one after the other in one process: [[name, row without the times]]. With `slow`,
    Python's clocks run that many times too fast, as they seem to on a machine that has other things to do."""
    clocks = {k: getattr(time, k) for k in ("monotonic", "process_time", "perf_counter", "time")}
    regions, out = {c["metadata"]["region_id"]: c for c in contracts}, []
    for k, tick in clocks.items() if slow else ():
        setattr(time, k, lambda tick=tick: tick() * slow)
    try:
        for n in names:
            row = census.discover_region(regions[n], {k: c for k, c in regions.items() if k != n})
            out.append([n, json.loads(json.dumps({k: v for k, v in row.items() if k != "seconds"}))])
    finally:
        for k, tick in clocks.items():
            setattr(time, k, tick)
    return out


def job_checks(contract, wrong):
    """How often `check_self` really worked, and what it said, for one contract asked about in different ways."""
    worked, inner, out = [], verify._check_self, {}

    def listen(c):
        worked.append(c)
        return inner(c)

    def ask(what, c):
        before = len(worked)
        r = verify.check_self(c)
        out[what] = len(worked) - before, r.ok
        return r
    verify._check_self = listen
    verify._checks.clear()
    old = verify.TIMEOUT_MS
    try:
        first = ask("new", contract)
        first.ok, first.problems[:] = False, ["what a caller does to its answer"]
        ask("again", contract)
        ask("an equal one", json.loads(json.dumps(contract)))
        ask("changed", wrong)
        ask("changed, again", wrong)
        mine = copy.deepcopy(contract)
        ask("a copy", mine)
        mine.clear()
        mine.update(copy.deepcopy(wrong))
        ask("the copy, changed where it is", mine)
        ask("another name", {**contract, "metadata": {**contract["metadata"], "function": "another"}})
        verify.TIMEOUT_MS += 1
        ask("another limit", contract)
        verify.TIMEOUT_MS = old
        out["regions"] = [region.RegionContract(c).check().ok for c in (contract, wrong)]
    finally:
        verify._check_self, verify.TIMEOUT_MS = inner, old
    return out


def job_crash(job):
    """Dies by a signal as often as it is told to, and then says whether a crash of this process would be dumped."""
    contract, notes, how, times = job
    with open(notes, "a+") as f:
        f.seek(0)
        before = len(f.readlines())
        f.write(f"{os.getpid()}\n")
    if before < times:
        os.kill(os.getpid(), how)
    return contract["metadata"]["region_id"], ct.CDLL(None).prctl(3, 0, 0, 0, 0)


@full_only_but("test_the_proof_cache")
class Deep(unittest.TestCase):
    """Laws in cases, bit buffers and laws across calls: found on small programs, refused about programs and claims that are
    slightly different. And what stands behind them: both ways to ask a solver, strict mode, the proof cache."""

    @classmethod
    def setUpClass(cls):
        out = WORK / "cases-and-parts"
        out.mkdir(parents=True)
        (out / "in.rs").write_text((HEAD + DEEP_RS).replace('crate_type = "lib"', 'crate_type = "cdylib"'))
        run(RUST + ["-Copt-level=2", f"-Zllvm-plugins={plugin()}", out / "in.rs", "-o", out / "lib.so"], {"PARE_CONTRACT_OUT": out, "PARE_CONTRACT_CALLS": 1, "PARE_CONTRACT_ACYCLIC": 1000})
        cls.regions = {r.id: r for r in region.load(out) if not r.id.startswith("rust_")}
        cls.names = [n for n, r in cls.regions.items() if r.complete]
        cls.found = {n: Answer(job_deep, (closed(cls.regions, n), n)) for n in cls.names}

    def claim(self, name, kind):
        """(claim, summary) of this kind about a region, or (None, None)"""
        return next(((claim, summary) for says, claim, summary, _ in self.found[name].result()[0] if says == kind), (None, None))

    def judge(self, name, claims, contracts=None):
        return apart(job_judge, contracts or closed(self.regions, name), name, claims)

    def refused(self, name, claims, contracts=None):
        """{what: claim or (claim, why)}: none is proved, and for the reason given."""
        claims = {k: v if type(v) is tuple else (v, "") for k, v in claims.items()}
        for (what, (_, why)), (proved, reason, _) in zip(claims.items(), self.judge(name, [c for c, _ in claims.values()], contracts)):
            with self.subTest(region=name, claim=what):
                self.assertFalse(proved)
                self.assertIn(why, reason)
                self.assertNotIn("the region", reason)  # refused for what it says, not for the contract

    def named(self, prefix):
        return next(n for n in self.names if n.startswith(prefix))

    # -- cases
    def test_cases_are_found(self):
        for name, most in (("tagged#L0", 4), ("mixed#L0", 2), ("pairs#fn", 8), ("in_a_case#L0", 3)):
            claim, got = self.claim(name, "PiecewiseLaw")
            with self.subTest(region=name):
                if name == "mixed#L0":  # one of its two cases is long, so the whole is not explained
                    self.assertIsNone(claim)
                    continue
                self.assertIsNotNone(claim, "nothing found")
                self.assertTrue(2 <= got["branch_count"] <= most and got["tier"] == "piecewise")
                self.assertTrue(all(b["largest_formula"] <= laws.LIMIT and b["operations"] <= laws.TOTAL for b in got["branches"]))
                self.assertEqual(got["max_branch_ops"], max(b["operations"] for b in got["branches"]))

    def test_one_attempt_does_not_use_up_the_patience_of_the_next(self):
        """The first attempt at a hard loop leaves many questions open, more of them on a busy machine. Later ones start afresh."""
        c = self.regions["tagged#L0"].settled().contract
        with verify.one_builder(), laws.deep():
            s = branches.Splitter(c)
            for _ in range(2):
                s.t.unknown = branches.PATIENCE
                self.assertIsNotNone(s.within(branches.STEP, s.split))
                s.t.answers.clear()

    def test_a_wrong_bit_buffer_does_not_cost_the_cases(self):
        """If the claim with a bit buffer in one of its cases is refused, the same cases come without it, and need not be found again."""
        c = self.regions["in_a_case#L0"].settled().contract
        with verify.one_builder():
            first, *more = branches.again(c)
        self.assertTrue(any("laws" in x for x in first.cases))
        self.assertIn([x["when"] for x in first.cases], [[x["when"] for x in y.cases] for y in more if not any("laws" in x for x in y.cases)])
        self.assertTrue(all(p for p, *_ in self.judge("in_a_case#L0", [first, *more])))

    def test_cases_have_to_be_a_partition(self):
        name = "tagged#L0"
        claim, _ = self.claim(name, "PiecewiseLaw")
        some, law = list(claim.cases), cases.PiecewiseLaw
        always, never, byte = {"when": [["const", 1, 1]]}, {"when": [["const", 1, 0]]}, next(i for i, n in enumerate(self.regions[name].contract["body"]["nodes"]) if n["w"] == 8 and n["op"] == "load")
        self.refused(name, {
            "a case missing": (law(tuple(some[1:]) + ({"when": [*some[0]["when"], ["eq", 1, ["node", byte], ["const", 8, 3]]]},)), "leave something out"),
            "one value missing": (law(({**some[0], "when": [*some[0]["when"], ["ne", 1, ["node", byte], ["const", 8, 200 if some[0]["when"][0][0] == "not" else 77]]]}, *some[1:])), "leave something out"),
            "one value twice": (law(({"when": [["or", 1, some[0]["when"][0], ["eq", 1, ["node", byte], ["const", 8, 200]]]]}, {"when": [["or", 1, some[1]["when"][0], ["eq", 1, ["node", byte], ["const", 8, 200]]]]})), "overlap"),
            "an extra case for everything": (law((*some, always)), "overlap"),
            "a case that never happens": (law((*some, never)), "never happens"),
            "nothing left for the last": (law((*some, always), True), "never happens"),
            "only one": (law((always,)), "2 to 12"),
            "too many": (law((*some, *[never] * 11)), "2 to 12"),
            "not a condition": (law(({"when": [["node", byte]]}, *some[1:])), "one bit"),
            "a law that says nothing about one turn": law(({**some[0], "laws": [{"law": "lag", "states": [0]}]}, *some[1:])),
            "a law about no carried value": law(({**some[0], "laws": [{"law": "reduce", "states": [7], "op": "add"}]}, *some[1:])),
            "the wrong law": law(tuple({**c, "laws": [{"law": "reduce", "states": [0], "op": "xor"}]} for c in some)),
            "too many names": (law(tuple(some), names=(["node", byte],) * 9), "at most 8"),
        })
        first = some[0]["when"][0]
        ordered = law(({"when": [first], "forms": some[0]["forms"]}, {"when": [["const", 1, 1]], "forms": some[1]["forms"]}), True)
        proved, reason, got = self.judge(name, [ordered])[0]
        self.assertTrue(proved, reason)
        self.assertTrue(got["ordered"])

    def test_a_case_that_is_not_short_spoils_the_claim(self):
        name = "mixed#L0"
        c = self.regions[name].contract
        load = next(i for i, n in enumerate(c["body"]["nodes"]) if n["op"] == "load")
        odd = ["ne", 1, ["and", 32, ["node", load], ["const", 32, 1]], ["const", 32, 0]]
        self.refused(name, {"odd and even": (cases.PiecewiseLaw(({"when": [odd]}, {"when": [["not", 1, odd]]})), "is not short")})

    def test_a_changed_case_is_described_as_it_is(self):
        """What is said about the cases is computed from the contract. A formula in the claim that does not hold is not repeated."""
        claim, got = self.claim("tagged#L0", "PiecewiseLaw")
        proved, reason, other = self.judge("tagged__other#L0", [claim])[0]
        self.assertTrue(proved, reason)
        text = lambda x: [{k: o["text"] for k, o in b["outputs"].items()} for b in x["branches"]]  # noqa: E731
        a, b = map(text, (got, other))
        self.assertEqual(sum(x != y for x, y in zip(a, b)), 1, "exactly one case is different")
        self.assertIn("(s1 + x0[0:5])", str([y for x, y in zip(a, b) if x != y]))
        lie = cases.PiecewiseLaw(tuple({**c, "forms": (("state 0", ["const", 8, 5]), ("state 1", ["const", 32, 5]))} for c in claim.cases))
        self.assertEqual(text(self.judge("tagged#L0", [lie])[0][2]), a)

    # -- bit buffers
    def buffers(self, name):
        """[(kind of claim, the claim, the law as claimed, as described by the checker)]"""
        out = []
        for says, claim, summary, _ in self.found[name].result()[0]:
            for said, got in ((claim.states, summary),) if says == "Law" else zip([c.get("laws", ()) for c in claim.cases], summary["branches"]) if says == "PiecewiseLaw" else ():
                out += [(says, claim, p, law) for p, law in zip((p for p in said if p["law"] == "bit_buffer"), (x for x in got["laws"] if x["law"] == "bit_buffer"))]
        return out

    def test_bit_buffers_are_found(self):
        for name, order, width, bits, taken in (("low_first#L0", "lsb", 32, "8", "5"), ("high_first#L0", "msb", 64, "16", "11"), ("in_a_case#L0", "lsb", 32, "8", "7")):
            with self.subTest(region=name):
                law = self.buffers(name)[0][3]
                refill, take = sorted(law["steps"], key=lambda s: "take" in s)
                self.assertEqual((law["order"], law["register_bits"], refill["bits"], take["take"]), (order, width, bits, taken))
                self.assertIn("< " + taken, refill["when"])
        self.assertIn("PiecewiseLaw", [says for says, *_ in self.buffers("in_a_case#L0")])
        for name in ("low_first__bits_off#L0", "high_first__bits_off#L0"):  # at most the case without a refill, where there is nothing wrong with it
            self.assertFalse([law for *_, law in self.buffers(name) if any("bits" in s for s in law["steps"])], name)

    def test_a_bit_buffer_that_is_off_by_one_is_refused(self):
        for name in ("low_first#L0", "high_first#L0", "in_a_case#L0"):
            says, claim, p, _ = self.buffers(name)[0]
            refill, take = next(s for s in p["steps"] if "bits" in s), next(s for s in p["steps"] if "take" in s)
            size = lambda f: f[1] if f[0] != "node" else self.regions[name].contract["body"]["nodes"][f[1]]["w"]  # noqa: E731
            more = lambda f, op="add": [op, size(f), f, ["const", size(f), 1]]  # noqa: E731
            wrong = {
                "takes one more": {"steps": [{"take": more(take["take"])} if s is take else s for s in p["steps"]]},
                "takes one less": {"steps": [{"take": more(take["take"], "sub")} if s is take else s for s in p["steps"]]},
                "brings one more": {"steps": [{**refill, "bits": more(refill["bits"])} if s is refill else s for s in p["steps"]]},
                "brings one less": {"steps": [{**refill, "bits": more(refill["bits"], "sub")} if s is refill else s for s in p["steps"]]},
                "brings another value": {"steps": [{**refill, "value": more(refill["value"])} if s is refill else s for s in p["steps"]]},
                "fills when it is full": {"steps": [{**refill, "when": ["not", 1, refill["when"]]} if s is refill else s for s in p["steps"]]},
                "always fills": {"steps": [{k: v for k, v in refill.items() if k != "when"} if s is refill else s for s in p["steps"]]},
                "never fills": {"steps": [take]},
                "never takes": {"steps": [refill]},
                "the other way round": {"steps": p["steps"][::-1]},
                "from the other end": {"order": "msb" if p["order"] == "lsb" else "lsb"},
                "an unknown order": {"order": "middle"},
                "no steps": {"steps": []},
            }

            def with_law(q):
                put = lambda ps: tuple(q if x == p else x for x in ps)  # noqa: E731
                return laws.Law(put(claim.states), claim.forms, claim.bounds) if says == "Law" else cases.PiecewiseLaw(tuple({**c, "laws": put(c.get("laws", ()))} for c in claim.cases), claim.ordered, claim.bounds, claim.names)
            self.assertTrue(self.judge(name, [with_law(p)])[0][0])
            self.refused(name, {what: with_law({**p, **change}) for what, change in wrong.items()})
        for name in ("low_first", "high_first"):
            self.refused(name + "__bits_off#L0", {"the claim about the right one": self.buffers(name + "#L0")[0][1]})

    # -- across calls
    def test_laws_across_calls_are_found(self):
        for name, steps in (("checksum#L0", ["loop_call"]), ("row_sums#L0", ["loop_call"]), ("checksum#fn", ["loop_call"]), ("two_totals#fn", ["fn_call"] * 2)):
            claim, got = self.claim(name, "CompositionalLaw")
            with self.subTest(region=name):
                self.assertIsNotNone(claim, "nothing found")
                r = self.regions[name]
                self.assertEqual([r.contract["effects"][x["effect"]]["kind"] for x in got["composed_of"]], steps)
                for x in got["composed_of"]:  # each points at the contract that its property is about
                    child = self.regions[x["region"]]
                    self.assertEqual(x["digest"], self.found_about(x["region"]))
                    self.assertIn(child, r.children)
                    self.assertTrue(x["property"] and x["tier"] != "shape")
                self.assertEqual(got["tier"], "composed")
        self.assertIsNone(self.claim("total_or_churned#fn", "CompositionalLaw")[0], "nobody explains one of the functions")

    def test_a_law_across_calls_shows_how_weak_its_parts_are(self):
        """One of the functions stirs without any system. Only `one case` has words for it, and that can be seen from the outside."""
        for name, weak in (("total_or_stirred#fn", True), ("two_totals#fn", False), ("checksum#fn", False)):
            claim, summary = self.claim(name, "CompositionalLaw")
            row = {"proofs": [{"says": "CompositionalLaw", "by": "composed", "what": summary, "claim": json.loads(json.dumps({k: v for k, v in hacks.in_words(claim).items() if k != "claim"}))}]}
            with self.subTest(region=name):
                self.assertEqual((census.verdict(row)[0], census.leans_on_newer(row), census.leans_on_one_case(row)), ("composed", weak, weak))

    def found_about(self, name):
        return region.RegionContract(self.found[name].result()[1]).digest

    def test_a_region_with_parts_is_never_said_to_be_known_as_a_whole(self):
        """The parts are known and how they are wired. No other claim says more than that a turn has some shape."""
        seen = 0
        for name in self.names:
            if any(e["kind"] in schema.CALLS for e in self.regions[name].contract["effects"]):
                seen += 1
                for says, _, summary, _ in self.found[name].result()[0]:
                    with self.subTest(region=name, says=says):
                        self.assertTrue(says == "CompositionalLaw" and summary["tier"] == "composed" and summary["composed_of"] or summary.get("tier") == "shape", summary)
        self.assertGreaterEqual(seen, 4)

    def test_wrong_wiring_is_refused(self):
        name, law = "two_totals#fn", cases.CompositionalLaw
        claim, _ = self.claim(name, "CompositionalLaw")
        parts, sums = claim.parts, laws.Law(({"law": "reduce", "states": [0], "op": "xor"},))
        inner = lambda op: law(parts[0][1].outer, ((parts[0][1].parts[0][0], laws.Law(({"law": "reduce", "states": [0], "op": op},))),))  # noqa: E731
        self.assertTrue(self.judge(name, [law(claim.outer, tuple((i, inner("add")) for i, _ in parts))])[0][0])
        self.refused(name, {
            "a part missing": law(claim.outer, parts[1:]),
            "no parts": law(claim.outer, ()),
            "a law about a loop for a function": law(claim.outer, ((parts[0][0], sums), *parts[1:])),
            "a wrong law about the loop in one of the functions": (law(claim.outer, ((parts[0][0], inner("xor")), *parts[1:])), "effect"),
            "a part that does not exist": (law(claim.outer, (*parts, (99, parts[0][1]))), "effect 99"),
            "the outer law alone": law(claim.outer, ((parts[0][0], claim.outer), *parts[1:])),
            "itself as a part": law(claim, parts),
        })
        name = "checksum#L0"
        claim, _ = self.claim(name, "CompositionalLaw")
        self.refused(name, {
            "another operator in the inner loop": law(claim.outer, ((claim.parts[0][0], laws.Law(({"law": "reduce", "states": [0], "op": "add"}, {"law": "reduce", "states": [1], "op": "xor"}))),)),
            "another law outside": law(laws.Law(tuple({"law": "reduce", "states": p["states"], "op": "add"} for p in claim.outer.states)), claim.parts),
            "no word on the inner loop": law(claim.outer, ()),
        })

    def test_a_changed_part_is_noticed(self):
        """The same claim, with one operation in the inner loop changed. The claim about the inner loop has to fail with it."""
        for name, child in (("checksum#L0", "checksum#L1"), ("row_sums#L0", "row_sums#L1"), ("two_totals#fn", None)):
            child = child or next(n for n in self.names if "total" in n and n.endswith("#L0"))
            claim, contracts = self.claim(name, "CompositionalLaw")[0], copy.deepcopy(closed(self.regions, name))
            c = next(c for c in contracts if c["metadata"]["region_id"] == child)
            sums = [c["body"]["nodes"][p["next"]] for p in c["body"]["phis"] if not p["affine"]]
            self.assertTrue(sums and all(n["op"] == "add" for n in sums))
            for n in sums:
                n["op"] = "sub"
                n.pop("f", None)
            with self.subTest(region=name):
                (proved, reason, _), = self.judge(name, [claim], contracts)
                self.assertFalse(proved)
                self.assertIn("effect", reason)

    def test_the_audit_finds_no_wrong_claim(self):
        """Against concrete runs, and with one thing in each claim damaged at a time."""
        jobs = [(job_deep_audit, closed(self.regions, n), n, claim) for n in self.names for says, claim, *_ in self.found[n].result()[0] if says != "Named" and says not in census.NEWER]
        self.assertGreater(len(jobs), 12)
        refused = 0
        for (_, _, name, claim), r in zip(jobs, together(jobs)):
            with self.subTest(region=name, claim=type(claim).__name__):
                self.assertIsNone(r["wrong"])
                self.assertEqual([(what, shown) for what, accepted, shown in r["damaged"] if accepted and shown], [])
                refused += sum(not accepted for _, accepted, _ in r["damaged"])
        self.assertGreater(refused, 60)

    def test_the_audit_damages_the_formulas_in_a_case(self):
        """Most claims need none, because the checker finds the short form by itself. This one brings some along."""
        name = "tagged#L0"
        claim, _ = self.claim(name, "PiecewiseLaw")
        b = self.regions[name].contract["body"]
        says = tuple((f"state {i}", ["add", b["nodes"][p["next"]]["w"], ["node", p["next"]], ["const", b["nodes"][p["next"]]["w"], 0]]) for i, p in enumerate(b["phis"]))
        claim = cases.PiecewiseLaw(tuple({**c, "forms": says} for c in claim.cases), claim.ordered, claim.bounds, claim.names)
        r, = together([(job_deep_audit, closed(self.regions, name), name, claim)])
        self.assertIsNone(r["wrong"])
        some = [(accepted, shown) for what, accepted, shown in r["damaged"] if what == "cases: formula"]
        self.assertTrue(some)
        self.assertEqual([x for x in some if x[0] and x[1]], [])  # accepted: the wrong formula was not needed and is not part of what was proved

    # -- what stands behind it
    def test_a_condition_without_a_part_means_the_same(self):
        got = together([(job_trimmed, self.regions["mixed#L0"].contract, seed) for seed in range(6)])
        self.assertEqual([w for _, wrong in got for w in wrong], [])
        self.assertGreater(sum(n for n, _ in got), 60)

    def test_the_same_text_means_the_same_value(self):
        """The formulas in a report leave nothing out: not which bits are used, not where a sum wraps, not how a number is compared."""
        got = together([(job_texts, self.regions["mixed#L0"].contract, seed, 20000) for seed in range(8)])
        self.assertEqual([w for *_, wrong in got for w in wrong][:10], [])
        self.assertGreater(sum(n for n, *_ in got), 40000)
        self.assertGreater(sum(n for _, n, _ in got), 5)  # terms that are different and mean the same
        text = lambda name, *key: next(b["outputs"][k]["text"] for b in self.claim(name, "PiecewiseLaw")[1]["branches"] for k in key if k in b["outputs"] and key[1] in b["outputs"][k]["text"])  # noqa: E731
        self.assertIn("s0 + x0[0:6]", text("tagged#L0", "state 0", "+"))

    def test_both_ways_to_ask_a_solver_agree(self):
        """Terms handed over directly and the same question as SMT-LIB text: the same answer from the same solver, every time."""
        jobs = [(job_both_ways, closed(self.regions, n), n, 60) for n in self.names]
        more = {digest(c): c for key in (("corpus", "2"), ("beyond", "2"), "ir", "beyond-ir") for c in Shared.ready[key][1].values() if c["contract_complete"]}
        jobs += [(job_both_ways, [more[k]], more[k]["metadata"]["region_id"], 25) for k in sorted(more)[::2]]
        tally, wrong, slow = collections.Counter(), [], 0
        for counted, bad, late in together(jobs):
            tally.update(counted)
            wrong += bad
            slow += late
        self.assertEqual(wrong, [])
        for solver in ("InBitwuzla", "InZ3", "kept"):
            for answer in ("sat", "unsat"):
                self.assertGreater(tally[solver, answer], 150, tally)
        self.assertLess(slow, sum(tally.values()) / 20)
        print(f"\nboth ways to ask: {sum(tally.values())} questions with the same answer, {slow} not answered in time one way or the other", file=sys.stderr)

    def test_strict_mode_proves_the_same(self):
        """Every step of the rewriter and every goal as it was stated, by both solvers. A disagreement would be an exception."""
        jobs = [(job_strict, closed(self.regions, n), n, [claim for _, claim, *_ in self.found[n].result()[0]]) for n in self.names if self.found[n].result()[0]]
        log = collections.Counter()
        for (_, _, name, claims), (proved, counted) in zip(jobs, together(jobs)):
            with self.subTest(region=name):
                self.assertEqual(proved, len(claims))
            log.update(counted)
        self.assertGreater(log["steps"], 3000)
        self.assertLess(log["open"], log["steps"] / 50, log)

    def test_the_proof_cache(self):
        name = "low_first#L0"
        claim = self.claim(name, "Law")[0]
        lie = laws.Law(tuple({**p, "order": "msb"} if p["law"] == "bit_buffer" else p for p in claim.states), claim.forms, claim.bounds)
        (WORK / "proof-cache").mkdir()
        got = apart(job_cache, WORK / "proof-cache", closed(self.regions, name), name, claim, lie)
        yes, no = (True, 1, 0, 0), (False, 1, 0, 0)
        for what, expected in {"again": yes, "false claim again": no, "put back": yes}.items():
            self.assertEqual(got[what], expected, what)
        for what in ("new", "another contract", "another checker", "another time limit"):
            self.assertEqual(got[what][0:2] + got[what][3:], (True, 0, 0), what)
        for what in ("moved to the false claim", "changed to say proved", "changed, with a checksum that fits"):
            self.assertEqual(got[what][0:2] + got[what][3:], (False, 0, 1), what)
        self.assertEqual(got["cut off"][:2], (False, 0))
        self.assertEqual(got["another key"][:2] + got["another key"][3:], (True, 0, 1))
        self.assertTrue(got["same answer"])
        self.assertEqual(got["off"], (True, True))
        self.assertEqual(got["key is private"], "0o600")

    def test_discovery_says_the_same_every_time(self):
        """The same proofs, refusals and limits reached, word for word: in another order, with what was found out before at hand, and
        when time seems to go by five times faster. The limits count steps, not seconds."""
        names = [n for n in self.names if n.split("#")[0].endswith(("tagged", "low_first", "in_a_case", "pairs", "two_totals", "total", "total_or_stirred", "stirred", "row_sums"))]
        self.assertGreaterEqual(len(names), 9)
        everything = [self.regions[n].contract for n in self.names]
        rounds = [(job_rows, everything, names, 0), (job_rows, everything, names[::-1], 5)]
        first, second = map(dict, together(rounds))
        self.assertEqual(sorted(first), sorted(names))
        for n in names:
            with self.subTest(region=n):
                self.assertEqual(first[n], second[n])
                self.assertEqual((first[n]["errors"], first[n]["overdue"]), ([], 0))
        self.assertGreater(sum(len(row["proofs"]) for row in first.values()), len(names))

    def test_a_check_is_done_once_for_each_contract(self):
        """`check_self` remembers its answers by the whole contract. One with any other word in it is checked for itself."""
        contract = next(r.contract for n, r in self.regions.items() if "total#L" in n and r.check().ok)  # the name before it is mangled
        wrong = copy.deepcopy(contract)
        wrong["body"]["nodes"].append({"op": "const", "w": 64, "v": "3"})
        next(p for p in wrong["body"]["phis"] if p["affine"])["affine"]["step"] = len(wrong["body"]["nodes"]) - 1
        got = apart(job_checks, contract, wrong)
        self.assertEqual(got, {"new": (1, True), "again": (0, True), "an equal one": (0, True), "changed": (1, False), "changed, again": (0, False), "a copy": (0, True),
                               "the copy, changed where it is": (0, False), "another name": (1, True), "another limit": (1, True), "regions": [True, False]})

    def test_a_worker_that_crashes_is_given_three_tries(self):
        contract = self.regions["tagged#L0"].contract
        name, before, printed = contract["metadata"]["region_id"], len(census.CRASHES), io.StringIO()
        jobs = [(contract, str(WORK / "crash-twice"), signal.SIGSEGV, 2), (self.regions["mixed#L0"].contract, str(WORK / "no-crash"), signal.SIGSEGV, 0)]
        with contextlib.redirect_stdout(printed):
            self.assertEqual(sorted(census.in_processes(job_crash, jobs, 2)), [("mixed#L0", 0), (name, 0)])  # 0: not dumpable
        self.assertEqual(census.CRASHES[before:], [{"job": name, "how": "signal 11 (SIGSEGV)", "try": k} for k in (1, 2)])
        for k in (1, 2):
            self.assertRegex(printed.getvalue(), rf"worker \d+ died with signal 11 \(SIGSEGV\) on {re.escape(name)}, try {k} of 3")
        self.assertEqual(len(set((WORK / "crash-twice").read_text().split())), 3)  # three processes
        with contextlib.redirect_stdout(printed), self.assertRaisesRegex(SystemExit, "crashed 3 times"):
            list(census.in_processes(job_crash, [(contract, str(WORK / "crash-always"), signal.SIGABRT, 99)], 1))
        self.assertEqual(census.CRASHES[before + 2:], [{"job": name, "how": "signal 6 (SIGABRT)", "try": k} for k in (1, 2, 3)])
        self.assertEqual(len((WORK / "crash-always").read_text().split()), 3)


if __name__ == "__main__":
    if "--workers" in sys.argv:
        at = sys.argv.index("--workers")
        CORES = max(1, min(CORES, int(sys.argv[at + 1])))
        del sys.argv[at:at + 2]
    ONLY = " ".join(a for a in sys.argv[1:] if not a.startswith("-"))
    if ONLY:  # parts of the suite can run side by side, each in its own directory
        WORK = ROOT / "target/pare-contract-parts" / "-".join("".join(ch if ch.isalnum() else "_" for ch in w) for w in ONLY.split())
    argv = [sys.argv[0]] + [a for a in sys.argv[1:] if a.startswith("-")]
    for word in ONLY.split():
        argv += ["-k", word]
    unittest.main(argv=argv)
