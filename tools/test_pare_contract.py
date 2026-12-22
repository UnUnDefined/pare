#!/usr/bin/env python3
"""Layer 1 tests: the live rustc plugin, the contracts it writes, and what they are good for.

    python3 -B tools/test_pare_contract.py [-v] [name filter]

Everything runs against `rustc -Zllvm-plugins` or the matching `opt`. Work files go to target/.
"""
import ast
import copy
import ctypes as ct
import functools
import hashlib
import json
import multiprocessing
import os
import random
import shutil
import subprocess
import sys
import unittest
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from pare_contract import census, hacks, recognize, region, schema, verify  # noqa: E402

ONLY = ""  # name filter from the command line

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
CORES = max(2, min(12, (os.cpu_count() or 4) // 2))
RUST = ["rustc", "--edition=2021", "--cap-lints=allow", "-Cpanic=abort", "-Ccodegen-units=1"]


def run(cmd, env=None, cwd=None, ok=True, timeout=600):
    r = subprocess.run([str(x) for x in cmd], env=dict(os.environ, **{k: str(v) for k, v in (env or {}).items()}),
                       cwd=cwd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=timeout)
    if ok and r.returncode:
        raise RuntimeError(f"{cmd[0]} exited with {r.returncode}\n{r.stderr[-3000:]}")
    return r


@functools.lru_cache(None)
def plugin():
    return Path(run(["bash", ROOT / "llvm-plugin/build.sh"]).stdout.strip())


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
    ready = {}
    crashes = 0


class Answer:
    """What a job in the pool returns. When a worker process dies, Python gives up on every job of the
    pool. Here the open ones go to a new pool instead. A crash is reported and never taken for an answer."""

    def __init__(self, fn, args):
        self.job = fn, *args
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
                for a in Shared.answers.values():
                    if a.lost():
                        a.ask()


def new_pool():
    return ProcessPoolExecutor(CORES, mp_context=multiprocessing.get_context("fork"))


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

    def test_prove_has_no_counterexample(self):
        """Whatever `prove` accepts is checked on every assignment of three 4-bit variables."""
        rng = random.Random(79)
        accepted = 0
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
                if all(term_value(h, env, memo) for h in hyps):
                    self.assertTrue(term_value(goal, env, memo), (trial, env))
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
    op = rng.choice([o for o in schema.OPS if o not in ("gep", "crc32c")])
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


class Schema(unittest.TestCase):
    """A damaged or dishonest contract must not get past the reader or the self-check."""

    def contract(self, name="lz_copy__index"):
        return copy.deepcopy(Shared.ready["corpus", "2"][1][name])

    def test_damage_is_noticed(self):
        def undef(c):
            c["body"]["nodes"].append({"op": "undef", "w": 1})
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
        self.assertTrue(verify.check_self(self.contract()).ok)
        for lie in (stride, count, step):
            with self.subTest(lie.__name__):
                c = self.contract()
                lie(c)
                self.assertFalse(verify.check_self(c).ok)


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
            self.assertFalse(verify.check_self(d).ok)
            # And pretending that it always returns reads out of bounds, which is another function.
            d["exits"][0]["cond"] = next(i for i, n in enumerate(d["body"]["nodes"]) if n["op"] == "const" and n["w"] == 1 and n["v"] == "1")
            for e in d["effects"]:
                e["guard"] = d["exits"][0]["cond"]
            self.assertFalse(verify.equivalent(c, d).equivalent)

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
            self.assertFalse(verify.replaces(c, d).equivalent, lie)
        self.assertTrue(verify.replaces(c, copy.deepcopy(c)).equivalent)

    # -- loops without a trip count, addresses that are no straight line

    def test_transition_only(self):
        for c, so in self.each("t_sentinel"):
            self.sound(c)
            self.assertEqual((c["trip"]["trip_kind"], c["trip"]["trip_bounded"], c["trip"]["counted_exits"]), ("transition_only", False, []))
            b = buffer(b"no count!")
            compare(self, c, so, [self.pointer(b)], [(b, 0, 9)], ct.c_uint64)
            m = recognize.recognize(c)  # named, but only for memory that has a zero byte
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
            self.assertFalse(verify.check_self(d).ok)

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
            self.assertFalse(verify.check_self(lie).ok)

    def test_panics_do_not_hide_a_match(self):
        for c, so in self.each("t_upper_checked"):
            self.sound(c)
            m = recognize.recognize(c)
            self.assertEqual((m.family, m.detail["bytes_changed"]), ("map", 26))
            self.assertEqual(len(m.panics), sum(x["target_kind"] == "noreturn_panic" for x in c["exits"]))
            self.assertTrue(m.panics and all("not taken" in r for r in m.requires), m.requires)
            s, d = buffer(b"aZ{z"), buffer(bytes(4))
            compare(self, c, so, [self.pointer(d), 4, self.pointer(s), 4], [(s, 0, 4), (d, 0, 4)])

    def test_settle_keeps_only_what_is_proved(self):
        c = copy.deepcopy(Shared.ready["corpus", "2"][1]["map_upper__index"])
        self.assertEqual(verify.settle(c)[2], [])
        nodes = c["body"]["nodes"]
        nodes.append({"op": "const", "w": 64, "v": "7"})
        c["trip"]["counted_exits"][0].update(count=len(nodes) - 1, exact=True, requires=None)
        c["footprint"]["ranges"][0]["stride"] = len(nodes) - 1
        d, checked, dropped = verify.settle(c)
        self.assertTrue(checked.ok and verify.check_self(d).ok, checked.problems)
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
        self.assertFalse(verify.replaces(move, c).equivalent)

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
        self.assertTrue(verify.equivalent(ir["call_memcmp_zero"], ir["call_bcmp_zero"]).equivalent)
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
        self.assertIn("nested loop", verify.equivalent(outer.contract, outer.contract).reason)
        self.assertTrue(outer.check().ok)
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
            self.assertFalse(region.RegionContract(c, regions=outer.regions).check().ok, lie)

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
                    p = hacks.prove(regions[name])
                    self.assertTrue(p and p.proved and p.candidate.hack == "small_table", p)
                    self.assertGreater(p.queries, 0)  # both solvers were asked
                    table = p.candidate.claim.contract
                    if name == "hex_value":
                        self.assertEqual([verify.run_concrete(table, [b], {}) for b in range(256)], [[int(digit(b) >= 0), max(0, digit(b))] for b in range(256)])
                    if name == "hex_or_panic":
                        self.assertEqual([verify.run_concrete(table, [b], {}) for b in range(256)], [None if digit(b) < 0 or 65 <= b <= 70 else [digit(b)] for b in range(256)])
            self.assertIsNone(hacks.prove(regions["too_wide"]))

    def test_loops_go_through_the_same_gate(self):
        for name, family in (("crc_ieee__bit_branch", "crc"), ("add_carry__index", "limbs"), ("find_byte__position", "scan"), ("map_upper__index", "map"), ("lz_copy__index", "copy")):
            with self.subTest(function=name):
                name = name if name in self.loops else next(n for n in self.loops if n.startswith(name.split("__")[0]))
                p = hacks.prove(self.loops[name])
                self.assertTrue(p and p.proved, p)
                self.assertEqual((p.candidate.hack, p.candidate.claim.family), ("loop_family", family))

    def test_bad_candidates_are_refused(self):
        r = self.regions["2"]["hex_or_panic"]
        good = hacks.SmallTable().propose(r)
        self.assertTrue(hacks.gate(r, good).proved)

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
            c["body"]["nodes"].append({"op": "undef", "w": 8})
            c["exits"][0]["values"] = [len(c["body"]["nodes"]) - 1]
        for damage in (one_entry, no_panic, assume, attribute, small_table, not_constant, unknown):
            with self.subTest(damage.__name__):
                c = copy.deepcopy(good.claim.contract)
                damage(c)
                p = hacks.gate(r, hacks.Candidate("liar", hacks.SameAs(c)))
                self.assertFalse(p.proved, p.reason)
        loop = self.loops["crc_ieee__bit_branch"]
        m = hacks.Families().propose(loop).claim
        for claim in (hacks.Named(m.family, dict(m.detail, polynomial="0xedb88321")), hacks.Named("scan", m.detail), "it is a CRC", None, hacks.SameAs(good.claim.contract), hacks.SameAs({})):
            with self.subTest(claim=str(claim)[:40]):
                self.assertFalse(hacks.gate(loop, hacks.Candidate("liar", claim)).proved)

    def test_the_region_itself_is_checked_first(self):
        r = self.loops["find_byte__position"]
        good = hacks.Families().propose(r)
        c = copy.deepcopy(r.contract)
        c["body"]["nodes"].append({"op": "const", "w": 64, "v": "7"})
        c["trip"]["counted_exits"][0].update(count=len(c["body"]["nodes"]) - 1, requires=None)
        p = hacks.gate(region.RegionContract(c), good)
        self.assertFalse(p.proved)
        self.assertIn("the region makes claims", p.reason)
        self.assertTrue(hacks.gate(region.RegionContract(c).settled(), good).proved)  # the false count is gone, the scan is still a scan

    def test_a_plug_in_cannot_bring_its_own_gate(self):
        with self.assertRaises(TypeError):
            type("Sneaky", (hacks.RegionHack,), {"verify": lambda self, region, candidate: True})

        class Liar(hacks.RegionHack):
            name = "liar"

            def accepts(self, region):
                return True

            def propose(self, region):
                return hacks.Candidate(self.name, hacks.Named("crc", {}))
        Liar.verify = lambda self, region, candidate: hacks.ProofResult(True, "trust me", region.id, "", candidate)
        for r in (self.loops["find_byte__position"], self.regions["2"]["hex_digit"]):
            self.assertIsNone(hacks.prove(r, [Liar()]))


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


@unittest.skipUnless(census.checkout("num-bigint"), "the Train checkouts are not on this machine")
class RealCrates(unittest.TestCase):
    """Gates 1b and 4.2: Cargo builds of Train crates with the plugin in every rustc process."""

    NAMES = ("crc32fast", "rust-snappy", "num-bigint", "roxmltree", "fdeflate")

    @classmethod
    def setUpClass(cls):
        cls.before = {n: census.dirty(census.checkout(n)) for n in cls.NAMES}

        def build(name):
            src, out = census.export(name, WORK / "src"), WORK / "cargo" / name
            r, *_ = census.cargo(src, out / "target", "extract", out / "contracts", jobs=3, host=name == "num-bigint")
            return r, out / "contracts"
        with ThreadPoolExecutor(5) as t:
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
        for name in ("schema.py", "verify.py", "recognize.py", "region.py", "hacks.py"):
            text = (ROOT / "tools/pare_contract" / name).read_text()
            self.assertNotIn(".ll", text.replace(".llvm", ""))
            imports = [n for n in ast.walk(ast.parse(text)) if isinstance(n, (ast.Import, ast.ImportFrom))]
            names = {a.name.split(".")[0] for n in imports for a in n.names} | {n.module for n in imports if isinstance(n, ast.ImportFrom)}
            self.assertFalse(names & {"re", "regex", "fnmatch"}, name)
            self.assertNotIn("subprocess", text)


if __name__ == "__main__":
    ONLY = " ".join(a for a in sys.argv[1:] if not a.startswith("-"))
    argv = [sys.argv[0]] + [a for a in sys.argv[1:] if a.startswith("-")]
    for word in ONLY.split():
        argv += ["-k", word]
    unittest.main(argv=argv)
