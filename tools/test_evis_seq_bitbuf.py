#!/usr/bin/env python3
"""Tests of bit buffers that are filled up byte by byte in Engine B: `evis_seq_bitbuf.cpp`, `bitbuf_proofs.py`, `bitbuf_planner.py`.

    python3 -B tools/evis_slot.py --slots 2 -- python3 -B tools/test_evis_seq_bitbuf.py [Class ...]
    python3 -B tools/evis_slot.py --slots 1 -- python3 -B tools/test_evis_seq_bitbuf.py --bench

SANITIZE=1 runs all of it with a plugin that has ASan and UBSan. EVIS_NO_PROOF_CACHE=1 proves everything again.
"""
import ctypes
import functools
import json
import mmap
import os
import random
import re
import signal
import subprocess
import sys
import time
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import evis_test_plugin  # noqa: E402
from evis_opt import arbiter, plan_schema  # noqa: E402
from evis_opt import seq as engine_b  # noqa: E402
from pare_contract import region as regions  # noqa: E402
from pare_opt_x86 import bitbuf_planner, bitbuf_proofs, kernels  # noqa: E402
from pare_x86_core import solver  # noqa: E402

ASAN = os.environ.get("SANITIZE") == "1"
WORK = ROOT / f"target/w2b-test/work-{os.getpid()}"
SYSROOT = subprocess.run(["rustc", "--print", "sysroot"], capture_output=True, text=True).stdout.strip()
LLVM = bitbuf_proofs.proofs.LLVM
CLANG = Path.home() / ".cache/pare-clang/clang-23.1.0/bin/clang"
KIND, BOTH = "seq_bitbuf_refill", ("sat", "sat")
once = functools.lru_cache(None)


def run(cmd, env=None, ok=True, **kw):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("PARE_", "EVIS_")) and k not in ("RUSTFLAGS", "SANITIZE")}
    r = subprocess.run([str(x) for x in cmd], env={**clean, **{k: str(v) for k, v in (env or {}).items()}}, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=600, **kw)
    if ok and r.returncode:
        raise AssertionError(f"{' '.join(map(str, cmd))[:400]}\n{r.stderr[-3000:]}")
    return r


@once
def evis():
    return evis_test_plugin.evis(ASAN)


@once
def watched():
    """What a process needs that loads a plugin with ASan"""
    if not ASAN:
        return {}
    return {"LD_PRELOAD": " ".join(run(["gcc", f"-print-file-name={x}"]).stdout.strip() for x in ("libasan.so", "libubsan.so")),
            "ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0", "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1"}


# -- the loops ----------------------------------------------------------------------------------------------------------------------

# All of them: run_*(input, its bytes, buffer, bits in it, target, results). A loop over a reader is a function of its own, fill_*.
HEAD = """#![crate_type = "cdylib"]
#![allow(clippy::all, dead_code, unused_mut)]
use core::slice::from_raw_parts as sl;
pub struct Raw { ptr: *const u8, end: *const u8, buf: u64, n: u32 }
pub struct Slice<'a> { data: &'a [u8], pos: usize, buf: u64, n: u32 }
pub struct Skewed<'a> { data: &'a [u8], pos: usize, bit: u32 }
extern "C" { fn getpid() -> i32; }
"""
SSA = {
    "msb_ptr": "while n < t && p < end { b = b << 8 | *p as u64; p = p.add(1); n += 8; }",
    "msb_index": "let x = sl(p, len); let (mut i, mut m, w) = (0usize, n as usize, t as usize); while m < w && i < x.len() { b = b << 8 | x[i] as u64; i += 1; m += 8; } n = m as u32; p = p.add(i);",
    "msb_limit": "while n <= t { if p == end { break; } b = b << 8 | *p as u64; p = p.add(1); n += 8; }",
    "msb_need": "let mut need = t; while need >= 8 && p < end { b = b << 8 | *p as u64; p = p.add(1); need -= 8; } n = need;",
    "top_ptr": "while n < t && p < end { b |= (*p as u64).wrapping_shl(56u32.wrapping_sub(n)); p = p.add(1); n += 8; }",
    "top_fixed": "let x = sl(p, len); let mut i = 0usize; while n <= 56 && i < x.len() { b |= (x[i] as u64) << (56 - n); i += 1; n += 8; } p = p.add(i);",
    "lsb_ptr": "while n < t { if p == end { break; } b |= (*p as u64).wrapping_shl(n); p = p.add(1); n += 8; }",
    "lsb_left": "let mut left = len; while n < t && left != 0 { b |= (*p as u64).wrapping_shl(n); p = p.add(1); left -= 1; n += 8; }",
    "lsb_bytes": "let mut m = n as u8; let w = t as u8; while m < w && p < end { b |= (*p as u64).wrapping_shl(m as u32); p = p.add(1); m += 8; } n = m as u32;",
    "lsb_free": "let mut free = 64 - n as i32; while free >= 8 && p < end { b |= (*p as u64).wrapping_shl((64 - free) as u32); p = p.add(1); free -= 8; } n = (64 - free) as u32;",
}
READERS = {  # {name: (reader, its value, body, what is left in it)}
    "msb_struct": ("Slice", "while r.n < t { if r.pos >= r.data.len() { return false; } r.buf = r.buf << 8 | r.data[r.pos] as u64; r.pos += 1; r.n += 8; } true"),
    "top_struct": ("Slice", "while r.n < t { let Some(&x) = r.data.get(r.pos) else { return false }; r.buf |= (x as u64).wrapping_shl(56u32.wrapping_sub(r.n)); r.pos += 1; r.n += 8; } true"),
    "lsb_struct": ("Slice", "while r.n < t { let Some(&x) = r.data.get(r.pos) else { return false }; r.buf |= (x as u64).wrapping_shl(r.n); r.pos += 1; r.n += 8; } true"),
    "msb_raw": ("Raw", "unsafe { while r.n < t && r.ptr < r.end { r.buf = r.buf << 8 | *r.ptr as u64; r.ptr = r.ptr.add(1); r.n += 8; } } true"),
    "lsb_raw": ("Raw", "unsafe { while r.n < t && r.ptr < r.end { r.buf |= (*r.ptr as u64).wrapping_shl(r.n); r.ptr = r.ptr.add(1); r.n += 8; } } true"),
}
SKEW = """
impl Skewed<'_> {
    #[inline(always)] fn get(&self) -> Result<u8, u8> { self.data.get(self.pos).cloned().ok_or(1) }
    #[inline(always)] fn byte(&mut self) -> Result<u8, u8> {
        if self.bit == 0 { self.bit += 8; return self.get(); }
        if self.bit == 8 { self.pos += 1; return self.get(); }
        let mut out = self.get()?.wrapping_shl(self.bit);
        self.pos += 1;
        out |= self.get()?.wrapping_shr(8 - self.bit);
        Ok(out)
    }
}
#[no_mangle] #[inline(never)] pub fn fill_skew(r: &mut Skewed, need: &mut u32) -> Result<u64, u8> {
    let mut bits = 0u64;
    while *need >= 8 { let x = r.byte().map(u64::from)?; bits = bits.wrapping_shl(8) | x; *need -= 8; }
    Ok(bits)
}
#[no_mangle] pub unsafe extern "C" fn run_skew(p: *const u8, len: usize, _: u64, n: u32, t: u32, out: *mut u64) {
    let (mut r, mut need) = (Skewed { data: sl(p, len), pos: 0, bit: n % 9 }, t);
    let got = fill_skew(&mut r, &mut need);
    *out = match got { Ok(x) => x, Err(_) => 7 }; *out.add(1) = need as u64; *out.add(2) = r.pos as u64; *out.add(3) = got.is_ok() as u64 | (r.bit as u64) << 8;
}
"""
FORM = {"msb": "msb", "top": "msb_top", "lsb": "lsb", "skew": "msb_skew"}
RUST = {**{n: f"run_{n}" for n in SSA}, **{n: f"fill_{n}" for n in READERS}, "skew": "fill_skew"}  # name -> the function with the loop
WHAT = {"msb_limit": ("value", 1), "msb_need": ("left", -7), "top_fixed": ("fixed", 57), "lsb_free": ("fixed", 57), "skew": ("left", -7)}  # else ("value", 0)


def ssa(name, body):
    return f"""#[no_mangle] pub unsafe extern "C" fn run_{name}(mut p: *const u8, len: usize, mut b: u64, mut n: u32, t: u32, out: *mut u64) {{
    let (end, first) = (p.add(len), p as usize);
    {body}
    *out = b; *out.add(1) = n as u64; *out.add(2) = p as u64 - first as u64;
    let _ = end;
}}
"""


def reader(name, kind, body):
    make, at = ("Raw { ptr: p, end: p.add(len), buf: b, n }", "r.ptr as usize - p as usize") if kind == "Raw" else ("Slice { data: sl(p, len), pos: 0, buf: b, n }", "r.pos")
    return f"""#[no_mangle] #[inline(never)] pub fn fill_{name}(r: &mut {kind}, t: u32) -> bool {{ {body} }}
#[no_mangle] pub unsafe extern "C" fn run_{name}(p: *const u8, len: usize, b: u64, n: u32, t: u32, out: *mut u64) {{
    let mut r = {make};
    let fine = fill_{name}(&mut r, t);
    *out = r.buf; *out.add(1) = r.n as u64; *out.add(2) = ({at}) as u64; *out.add(3) = fine as u64;
}}
"""


def program():
    return HEAD + "".join(ssa(n, b) for n, b in SSA.items()) + "".join(reader(n, *x) for n, x in READERS.items()) + SKEW


C_LOOPS = {
    "c_msb": "while (n < t && p < end) { b = b << 8 | *p++; n += 8; }",
    "c_top": "while (n < t && n <= 56 && p < end) { b |= (uint64_t)*p++ << (56 - n); n += 8; }",
    "c_top_56": "while (n <= 56 && p < end) { b |= (uint64_t)*p++ << (56 - n); n += 8; }",
    "c_lsb": "while (n < t && p < end) { b |= (uint64_t)*p++ << n; n += 8; }",
    "c_lsb_left": "size_t left = len; while (n < t && left) { b |= (uint64_t)*p++ << n; n += 8; left--; }",
}
C_READERS = {
    "c_msb_struct": "while (r->n < t && r->ptr < r->end) { r->buf = r->buf << 8 | *r->ptr++; r->n += 8; }",
    "c_lsb_struct": "while (r->n < t && r->ptr < r->end) { r->buf |= (uint64_t)*r->ptr++ << r->n; r->n += 8; }",
}
CEES = {**{n: f"run_{n}" for n in C_LOOPS}, **{n: f"fill_{n}" for n in C_READERS}}


def c_program():
    return """#include <stddef.h>
#include <stdint.h>
typedef struct { const uint8_t *ptr, *end; uint64_t buf; unsigned n; } R;
""" + "".join(f"""void run_{n}(const uint8_t *p, size_t len, uint64_t b, unsigned n, unsigned t, uint64_t *out) {{
  const uint8_t *first = p, *end = p + len;
  {body}
  out[0] = b; out[1] = n; out[2] = p - first; (void)end;
}}
""" for n, body in C_LOOPS.items()) + "".join(f"""__attribute__((noinline)) void fill_{n}(R *r, unsigned t) {{ {body} }}
void run_{n}(const uint8_t *p, size_t len, uint64_t b, unsigned n, unsigned t, uint64_t *out) {{
  R r = {{p, p + len, b, n}};
  fill_{n}(&r, t);
  out[0] = r.buf; out[1] = r.n; out[2] = r.ptr - p;
}}
""" for n, body in C_READERS.items())


# Loops that look much the same and are none of ours: {name: (body, a part of what the plugin has to say, or None if it need not say anything)}
OTHERS = {
    # What a JPEG decoder does: 0xFF is the beginning of a marker, or has to be taken out of the stream
    "jpeg_marker": ("while n < t && p < end { let x = *p; if x == 0xff { break; } b = b << 8 | x as u64; p = p.add(1); n += 8; }", "something else than counters decides"),
    "jpeg_marker_top": ("while n < t && p < end { let x = *p; if x == 0xff { break; } b |= (x as u64).wrapping_shl(56u32.wrapping_sub(n)); p = p.add(1); n += 8; }", "something else than counters decides"),
    "jpeg_stuffed": ("while n < t && p < end { let x = *p; p = p.add(1); b = b << 8 | x as u64; n += 8; if x == 0xff { if p == end || *p != 0 { break; } p = p.add(1); } }", "two ways through a turn"),
    "ends_at_zero": ("while n < t && p < end { let x = *p; b |= (x as u64).wrapping_shl(n); p = p.add(1); n += 8; if x == 0 { break; } }", "something else than counters decides"),
    "until_large": ("while n < t && p < end && b < 1 << 40 { b = b << 8 | *p as u64; p = p.add(1); n += 8; }", "something else than counters decides"),
    "calls": ("while n < t && p < end { b = b << 8 | *p as u64; p = p.add(1); n += 8; getpid(); }", "side effects"),
    "writes_bytes": ("let mut q = out.add(4) as *mut u8; while n < t && p < end { let x = *p; b = b << 8 | x as u64; *q = x; q = q.add(1); p = p.add(1); n += 8; }", "a store to a place that moves"),
    "checksum": ("let mut s = 1u64; while n < t && p < end { let x = *p as u64; b = b << 8 | x; s = s.wrapping_mul(31) + x; p = p.add(1); n += 8; } *out.add(3) = s;", "neither a counter nor the buffer"),
    "last_byte": ("let mut last = 0u8; while n < t && p < end { last = *p; b = b << 8 | last as u64; p = p.add(1); n += 8; } *out.add(3) = last as u64;", "neither a counter nor the buffer"),
    "shorts": ("while n < t && p.add(1) < end { b = b << 16 | (p as *const u16).read_unaligned() as u64; p = p.add(2); n += 16; }", None),
    "seven_bits": ("while n < t && p < end { b = b << 7 | (*p & 127) as u64; p = p.add(1); n += 7; }", None),
    "every_other": ("while n < t && p.wrapping_add(1) < end { b = b << 8 | *p as u64; p = p.add(2); n += 8; }", "not read one after the other"),
    "backwards": ("let mut q = p.add(len); while n < t && q > p { q = q.sub(1); b = b << 8 | *q as u64; n += 8; } n += (p.add(len) as usize - q as usize) as u32 * 256;", "not read one after the other"),
    "no_end": ("while n < t { b = b << 8 | *p as u64; p = p.add(1); n += 8; }", "nothing says where the input ends"),
    "inverted": ("while n < t && p < end { b = b << 8 | (!*p) as u64; p = p.add(1); n += 8; }", None),
    "other_count": ("let mut m = n; while n < t && p < end { b |= (*p as u64).wrapping_shl(m); m += 9; p = p.add(1); n += 8; }", "not shifted by the number of bits"),
    "equal": ("while n != t && p < end { b = b << 8 | *p as u64; p = p.add(1); n = n.wrapping_add(8); }", "the number of turns is not understood"),
    "small_buffer": ("let mut c = b as u32; while n < t && p < end { c = c << 8 | *p as u32; p = p.add(1); n += 8; } b = c as u64;", None),
}


def others():
    return HEAD + "".join(ssa(n, b) for n, (b, _) in OTHERS.items())


# One loop in LLVM IR, exactly as it stands here, and changes of it. What the plugin says and what `check` says has to be the same.
IR = """define i64 @{name}(ptr noundef %p, i64 noundef %len, i64 noundef %b0, i32 noundef %n0, i32 noundef %t, ptr noalias noundef %out) {{
start:
  br label %loop
loop:
  %i = phi i64 [ 0, %start ], [ %i1, %next ]
  %b = phi i64 [ %b0, %start ], [ %b1, %next ]
  %n = phi i32 [ %n0, %start ], [ %n1, %next ]
  %c = phi i64 [ %b0, %start ], [ %c1, %next ]
  %more = icmp ult i64 %i, %len
  br i1 %more, label %take, label %short
take:
  %a = getelementptr i8, ptr %p, i64 %i
  %x = load i8, ptr %a, align 1, !noundef !0
  %w = zext i8 %x to i64
  %up = shl i64 %b, 8
  %b1 = or i64 %up, %w
  %i1 = add i64 %i, 1
  %n1 = add i32 %n, 8
  %c1 = add i64 %c, 3
  ;more
  %less = icmp ult i32 %n1, %t
  br i1 %less, label %next, label %done
next:
  br label %loop
done:
  %r = add i64 %b1, %c1
  ret i64 %r
short:
  %s = xor i64 %b, %c
  ret i64 %s
}}
"""
BEHIND = object()  # the contract does not say which way out leads to a use: the plugin does, and the planner compares
BY_HAND = {  # {name: ([(old, new)], offset, None if this is a kernel, or a part of what `check` says)}
    "plain": ([], 0, None),
    "signed": ([("icmp ult i32 %n1", "icmp slt i32 %n1")], 0, None),
    "up_to": ([("icmp ult i32 %n1", "icmp ule i32 %n1")], 1, None),
    "stored": ([(";more", "store i64 %b1, ptr %out\n  %q = getelementptr i8, ptr %out, i64 8\n  store i32 %n1, ptr %q")], 0, None),
    "up_to_as_below": ([("icmp ult i32 %n1", "icmp ule i32 %n1")], 0, "with enough bits"),
    "below_as_up_to": ([], 1, "too few bits"),
    "seven": ([("shl i64 %b, 8", "shl i64 %b, 7")], 0, "something else into the buffer"),
    "xor": ([("or i64 %up, %w", "xor i64 %b, %w")], 0, "something else into the buffer"),
    "nine": ([("add i32 %n, 8", "add i32 %n, 9")], 0, "not one test"),
    "not_equal": ([("icmp ult i32 %n1", "icmp ne i32 %n1")], 0, ""),
    "the_old_count": ([("icmp ult i32 %n1", "icmp ult i32 %n")], 8, None),  # one turn more, as if the target were 8 higher
    "the_old_count_as_new": ([("icmp ult i32 %n1", "icmp ult i32 %n")], 0, "enough bits"),
    "byte_ends_it": ([("%less = icmp ult i32 %n1, %t", "%l0 = icmp ult i32 %n1, %t\n  %l1 = icmp ne i8 %x, -1\n  %less = and i1 %l0, %l1")], 0, "something else than counters"),
    "buffer_ends_it": ([("%less = icmp ult i32 %n1, %t", "%l0 = icmp ult i32 %n1, %t\n  %l1 = icmp ult i64 %b1, 1099511627776\n  %less = and i1 %l0, %l1")], 0, "something else than counters"),
    "one_way_or_the_other": ([("%less = icmp ult i32 %n1, %t", "%l0 = icmp ult i32 %n1, %t\n  %l1 = icmp ult i64 %c1, 100\n  %less = or i1 %l0, %l1")], 0, ""),
    "byte_behind": ([("%r = add i64 %b1, %c1", "%r = add i64 %b1, %w")], 0, BEHIND),
    "old_buffer_behind": ([("%r = add i64 %b1, %c1", "%r = add i64 %b, 0")], 0, BEHIND),
    "two_buffers": ([("add i64 %c, 3", "or i64 %c, %w")], 0, "not one buffer"),
    "two_at_once": ([("add i64 %i, 1", "add i64 %i, 2")], 0, "one after the other"),
    "backwards": ([("add i64 %i, 1", "add i64 %i, -1")], 0, "one after the other"),
    "store_that_moves": ([(";more", "%q = getelementptr i64, ptr %out, i64 %i\n  store i64 %b1, ptr %q")], 0, "a place that moves"),
    "store_of_the_byte": ([(";more", "store i8 %x, ptr %out")], 0, "neither a counter nor the buffer"),
    "store_of_the_old": ([(";more", "store i64 %b, ptr %out")], 0, "neither a counter nor the buffer"),
    "stores_in_each_other": ([(";more", "store i64 %b1, ptr %out\n  %q = getelementptr i8, ptr %out, i64 4\n  store i32 %n1, ptr %q")], 0, "the same place"),
    "another_byte": ([("%c1 = add i64 %c, 3", "%y = load i8, ptr %out, align 1, !noundef !0\n  %yw = zext i8 %y to i64\n  %c1 = add i64 %c, %yw")], 0, ""),
    "volatile": ([("load i8, ptr %a", "load volatile i8, ptr %a")], 0, ""),
    "no_end": ([("icmp ult i64 %i, %len", "icmp ult i64 0, %len")], 0, "where the input ends"),
}


def by_hand():
    texts = []
    for name, (changes, *_) in BY_HAND.items():
        text = IR.format(name=name)
        for old, new in changes:
            assert text.count(old) == 1, (name, old)
            text = text.replace(old, new)
        texts.append(text)
    return 'target triple = "x86_64-unknown-linux-gnu"\n' + "\n".join(texts) + "\n!0 = !{}\n"


# -- from a program to loops that this processor runs ----------------------------------------------------------------------------------

FLAGS = ["--edition=2021", "-C", "opt-level=3", "-C", "codegen-units=1", "-C", "panic=abort"]
FULL = {"EVIS_CONTRACT_MODE": "full", "EVIS_CONTRACT_FLAGS": "calls,undef,float,blocks,text"}


class Built:
    """A program compiled three times: with LLVM alone, to look at it, and with a plan"""
    suffix = "rs"

    def __init__(self, name, text, cpu="x86-64-v3"):
        self.dir, self.cpu, self.n = WORK / name, cpu, 0
        self.dir.mkdir(parents=True)
        self.source = self.dir / f"loops.{self.suffix}"
        self.source.write_text(text)

    def compile(self, out, env=None):
        """`env`: with the plugin"""
        if env is not None and ASAN:
            return self.in_steps(out, env)
        plugin = [f"-Zllvm-plugins={evis()}"] if env is not None else []
        run(["rustc", *FLAGS, f"-Ctarget-cpu={self.cpu}", *plugin, self.source, "-o", self.dir / out], env)
        return self.dir / out

    def front(self, at):
        run(["rustc", *FLAGS, f"-Ctarget-cpu={self.cpu}", "-Cno-prepopulate-passes", "--emit=llvm-ir", self.source, "-o", at])

    def in_steps(self, out, env):
        """rustc has an allocator of its own and does not even start with ASan in front, so the plugin runs in `opt`"""
        lib, at = {"LD_LIBRARY_PATH": f"{SYSROOT}/lib"}, self.dir / out
        self.front(f"{at}.ll")
        plugin = [f"-load-pass-plugin={evis()}"] if env is not None else []
        r = run([LLVM / "opt", *plugin, "-passes=default<O3>", f"{at}.ll", "-o", f"{at}.bc"], {**lib, **(env or {}), **(watched() if env is not None else {})})
        if "runtime error:" in r.stderr or "AddressSanitizer" in r.stderr:
            raise AssertionError(r.stderr[-3000:])
        run([LLVM / "llc", "-O3", "-relocation-model=pic", "-filetype=obj", f"{at}.bc", "-o", f"{at}.o"], lib)
        # What a failed bounds check calls is in Rust's library, which only rustc can link. No test lets one fail
        missing = [x.split()[-1] for x in run(["nm", "-u", f"{at}.o"]).stdout.splitlines()]
        Path(f"{at}.stub.c").write_text("void abort(void);\n" + "".join(f"void {x}(void) {{ abort(); }}\n" for x in missing if x.startswith(("_R", "_ZN"))))
        run(["gcc", "-shared", "-fPIC", f"{at}.o", f"{at}.stub.c", "-o", at])
        return at

    @functools.cached_property
    def scalar(self):
        return self.compile("scalar.so")

    @functools.cached_property
    def looked(self):
        """(contracts, survey), two folders"""
        out = self.dir / "contracts", self.dir / "survey"
        for d in out:
            d.mkdir()
        self.compile("looked.so", {"EVIS_ENGINES": "contract,seq", "EVIS_CONTRACT_OUT": out[0], "EVIS_SURVEY": out[1], **FULL})
        return out

    @functools.cached_property
    def planned(self):
        """(candidates, evidence, rows)"""
        return bitbuf_planner.make(*self.looked)

    def lowered(self, entries):
        """(the file, what the plugin says about each entry)"""
        self.n += 1
        plan, log = self.dir / f"plan{self.n}.json", self.dir / f"log{self.n}"
        plan_schema.write_plan(plan, plan_schema.build_plan({"stage2_lowering": entries}, "0" * 64, kernels.evis_digest()))
        out = self.compile(f"fast{self.n}.so", {"EVIS_PLAN": plan, "EVIS_LOG": log})
        return out, [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []

    @functools.cached_property
    def fast(self):
        return self.lowered(bitbuf_planner.entries(self.planned[0]))


class BuiltC(Built):
    suffix = "c"

    def compile(self, out, env=None):
        return self.in_steps(out, env)

    def front(self, at):
        run([CLANG, "-O3", f"-march={self.cpu}", "-fPIC", "-Xclang", "-disable-llvm-passes", "-S", "-emit-llvm", self.source, "-o", at])


CPUS = "x86-64-v2", "x86-64-v3"


@once
def _built(kind, cpu):
    return {"rust": Built, "c": BuiltC}[kind](f"{kind}-{cpu}", program() if kind == "rust" else c_program(), cpu)


def built(cpu=CPUS[-1]):
    return _built("rust", cpu)


def built_c(cpu=CPUS[-1]):
    return _built("c", cpu)


# -- running them -------------------------------------------------------------------------------------------------------------------------

PAGE = mmap.PAGESIZE
# Every length 0..64 with the last byte in front of a closed page and with the first one behind one, every count 0..64, every target 0..64
DRIVER = r"""
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <dlfcn.h>
#include <time.h>
typedef void (*fill)(const uint8_t *, size_t, uint64_t, unsigned, unsigned, uint64_t *);
enum { PAGE = 4096, MOST = 64 };
static uint64_t seed = 88172645463325252ull;
static uint64_t next(void) { seed ^= seed << 13; seed ^= seed >> 7; return seed ^= seed << 17; }
static uint8_t *arena(void) { // two pages between closed ones
  uint8_t *a = mmap(0, 4 * PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (a == MAP_FAILED || mprotect(a, PAGE, PROT_NONE) || mprotect(a + 3 * PAGE, PAGE, PROT_NONE)) exit(3);
  return a + PAGE;
}
static void one(const char *name, fill slow, fill fast, const uint8_t *p, size_t len, uint64_t b, unsigned n, unsigned t) {
  uint64_t x[6], y[6];
  memset(x, 0xA5, sizeof x), memset(y, 0xA5, sizeof y);
  slow(p, len, b, n, t, x), fast(p, len, b, n, t, y);
  if (!memcmp(x, y, sizeof x)) return;
  printf("%s: len %zu, buffer %lx, n %u, target %u: %lx %lu %lu %lx, and with the kernel %lx %lu %lu %lx\n", name, len, b, n, t, x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3]);
  exit(1);
}
int main(int argc, char **argv) {
  uint8_t *a = arena();
  if (!strcmp(argv[1], "control")) { printf("reads\n"); fflush(stdout); volatile uint64_t v; memcpy((void *)&v, a + 2 * PAGE - 7, 8); return 0; }
  void *l = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL), *m = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
  if (!l || !m) return printf("%s\n", dlerror()), 4;
  int rounds = atoi(argv[3]), lies = atoi(argv[4]);
  unsigned long runs = 0;
  for (int i = 5; i < argc; i++) {
    fill slow = (fill)dlsym(l, argv[i]), fast = (fill)dlsym(m, argv[i]);
    if (!slow || !fast) return printf("%s is not there\n", argv[i]), 5;
    for (int r = 0; r < rounds; r++)
      for (unsigned len = 0; len <= MOST; len++) {
        const uint8_t *places[] = {a + 2 * PAGE - len, a, a + PAGE - 4 - r}; // in front of a closed page, behind one, and across two pages that are open
        for (int k = 0; k < 3; k++) {
          for (unsigned j = 0; j < len; j++) ((uint8_t *)places[k])[j] = next() >> 32;
          for (unsigned n = 0; n <= MOST; n++)
            for (unsigned t = 0; t <= MOST; t++) {
              uint64_t b = next(); // the form at the bottom and the one at the top want the free bits to be 0, and what they do if they are not is the same as well
              one(argv[i], slow, fast, places[k], len, b, n, t), runs++;
              if (lies && k == 0 && n < t && (t - n + 7) / 8 <= len) // `end` lies far behind the closed page, but the loop has enough bits before it gets there
                one(argv[i], slow, fast, places[k], len + 1000, b, n, t), runs++;
            }
        }
      }
  }
  printf("%lu\n", runs);
  return 0;
}
"""


@once
def driver():
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "driver.c").write_text(DRIVER)
    run(["gcc", "-O2", "-Wall", "-Werror", WORK / "driver.c", "-o", WORK / "driver", "-ldl"])
    return WORK / "driver"


def sweep(test, slow, fast, names, rounds=2, lies=0):
    r = run([driver(), slow, fast, rounds, lies, *(f"run_{n}" for n in names)], ok=False)
    test.assertEqual(r.returncode, 0, f"{names}: {r.stdout[-600:]}")
    test.assertGreaterEqual(int(r.stdout), rounds * 3 * 65 ** 3 * len(names))
    return int(r.stdout)


def says(queries):
    r = solver.conclude("wrong", lambda: queries, budget_ms=20000, stop_early=False)
    return r.bitwuzla_status, r.z3_status


class Kernels(unittest.TestCase):
    """The machine code: V1, V2, and that a wrong one is found out"""

    def test_everything_is_proved(self):
        rows = bitbuf_proofs.prove()
        self.assertEqual([(r["name"], r["why"]) for r in rows if not r["proved"]], [])
        self.assertEqual({r["name"] for r in rows if " plain " in r["name"] or " reader " in r["name"]},
                         {f"{f} {'reader' if c else 'plain'} {cpu}" for f in bitbuf_proofs.FORMS for c in bitbuf_proofs.variants(f) for cpu in bitbuf_proofs.CPUS})

    def test_every_number_of_bytes_is_claimed(self):
        """k from 0 to 8, or to 7 with a skew: buffer, count, place and number of turns, and what is read"""
        for form in bitbuf_proofs.FORMS:
            k = bitbuf_proofs.Kernel(form, True, bitbuf_proofs.code_of(form, True, "x86-64-v3"), "k")
            names = " ".join(n for n, _ in k.run())
            for want in ["k = 0: buffer", "k = 0: nothing is done", "eight bytes left", "one page", "the test in front", "reader apart from the window", "no other k"] + [
                    f"k = {i}: {x}" for i in range(1, bitbuf_proofs.most_turns(form) + 1) for x in ("turns", "buffer", "count", "place", "the loop stops there")]:
                self.assertIn(f"/{want}.", names, form)

    def test_1_without_bswap(self):
        """The first of the four that were asked for: the bytes of a big-endian stream in the order of memory"""
        for name in ("no bswap", "no bswap, at the top"):
            self.assertEqual(bitbuf_proofs.mutant(name), BOTH, name)
        for form in ("msb", "msb_top", "msb_skew"):
            for cpu in bitbuf_proofs.CPUS:
                k = bitbuf_proofs.Kernel(form, True, bitbuf_proofs.no_bswap(form, True, cpu), "wrong")
                self.assertEqual(says([q for q in k.run() if "/k = 3: buffer" in q[0]]), BOTH, (form, cpu))

    def test_2_a_shift_by_64(self):
        """x86 takes shifts modulo 64. Kernels that forget it at k = 0 or at k = 8 are wrong there, and only there"""
        for name in [n for n in bitbuf_proofs.MUTANTS if "shift by 64" in n]:
            with self.subTest(mutant=name):
                self.assertEqual(bitbuf_proofs.mutant(name), BOTH)
        for put in bitbuf_proofs.PUT:
            self.assertTrue(bitbuf_proofs.right_by_hand(put).verified, put)
        for put, form in (("msb", "msb"), ("lsb", "lsb")):  # right for all k below 8
            self.assertEqual(says(bitbuf_proofs.claims_of(form, bitbuf_proofs.by_hand(put, "jae", 64), r"k = [1-7]: buffer")), ("unsat", "unsat"))

    def test_3_seven_bytes_left(self):
        """The solvers see it, and so does a closed page, once the kernel's second test is gone as well: that one asks whether all eight bytes are in one page"""
        self.assertEqual(bitbuf_proofs.mutant("seven bytes left"), BOTH)
        both = bitbuf_proofs.changed(bitbuf_proofs.seven_left(), lambda i: i.op_count == 2 and i.op1_kind == bitbuf_proofs.iced.OpKind.IMMEDIATE32 and i.immediate32 in (4088, 4089),
                                     lambda raw: raw[:-4] + (4096).to_bytes(4, "little"))
        k = bitbuf_proofs.Kernel("lsb", False, both, "wrong")
        self.assertEqual(says([q for q in k.run() if "/one page" in q[0]]), BOTH)
        real = bitbuf_proofs.code_of("lsb", False, "raptorlake")
        for code, status, says_ in ((real, 0, "0"), (bitbuf_proofs.seven_left(), 0, "0"), (both, -signal.SIGSEGV, "")):
            r = subprocess.run([sys.executable, "-B", __file__, "--guard", code.hex()], capture_output=True, text=True, timeout=60)
            self.assertEqual((r.returncode, r.stdout.strip()), (status, says_), r.stderr[-1000:])

    def test_other_wrong_code(self):
        """Constants of the real kernels, each changed by one"""
        def queries(form, code, which):
            return [q for q in bitbuf_proofs.Kernel(form, True, code, "wrong").run() if re.search(which, q[0])]
        i32 = bitbuf_proofs.iced.OpKind
        for form in bitbuf_proofs.FORMS:
            code = bitbuf_proofs.code_of(form, True, "x86-64-v3")
            seen = 0
            for i in bitbuf_proofs.iced.Decoder(64, code, ip=0):
                last = i.op_count - 1
                if last < 1 or i.op_kind(last) not in (i32.IMMEDIATE8, i32.IMMEDIATE8TO32, i32.IMMEDIATE8TO64, i32.IMMEDIATE32, i32.IMMEDIATE32TO64):
                    continue
                size = 4 if i.op_kind(last) in (i32.IMMEDIATE32, i32.IMMEDIATE32TO64) else 1
                raw = code[i.ip:i.ip + i.len]
                value = int.from_bytes(raw[-size:], "little")
                wrong = code[:i.ip] + raw[:-size] + ((value + 1) % 256 ** size).to_bytes(size, "little") + code[i.ip + i.len:]
                seen += 1
                with self.subTest(form=form, at=i.ip, value=value):
                    try:
                        answer = says(queries(form, wrong, "."))
                    except solver.Reject:
                        answer = BOTH
                    self.assertIn(answer, (BOTH, ("error", "error")), f"{i}")
            self.assertGreater(seen, 5)


class Turns(unittest.TestCase):
    """V0: a turn of the loop, by the contracts of layer 1"""

    def rows(self, b):
        return {r["function"]: r for r in b.planned[2]}

    def regions(self, b):
        return {(r.function, r.metadata["header_block"], r.metadata["hook"]): r for r in regions.load(b.looked[0]) if r.is_loop}

    def test_all_loops(self):
        for b, names in ((built(), RUST), (built_c(), CEES)):
            known, rows = self.regions(b), self.rows(b)
            for name, function in names.items():
                with self.subTest(loop=name):
                    row = rows[function]
                    facts, why = bitbuf_proofs.check(known[function, row["header"], row["hook"]], row)
                    self.assertIsNotNone(facts, why)
                    self.assertEqual(bitbuf_planner.differs(row, facts), "")
                    self.assertEqual(facts["form"], FORM[name.removeprefix("c_").split("_")[0]])
                    if name in RUST:
                        self.assertEqual((facts["goal"], facts["offset"]), WHAT.get(name, ("value", 0)))

    def test_a_row_that_lies(self):
        """What the plugin says is only what is tried"""
        known, rows = self.regions(built()), self.rows(built())
        for name, function in RUST.items():
            row = rows[function]
            region = known[function, row["header"], row["hook"]]
            for change in ({"offset": row["offset"] + 1}, {"offset": row["offset"] - 1}, {"offset": row["offset"] + 64}, *({"form": f} for f in bitbuf_proofs.FORMS if f != row["form"]),
                           *({"goal": t} for t in ("fixed", "value", "left") if t != row["goal"]), {"form": "other"}):
                with self.subTest(loop=name, change=change):
                    self.assertIsNone(bitbuf_proofs.check(region, {**row, **change})[0])

    def test_a_contract_with_another_constant(self):
        known, rows, seen = self.regions(built()), self.rows(built()), 0
        for name in ("msb_ptr", "lsb_ptr", "top_fixed", "msb_struct", "lsb_raw", "skew"):
            row = rows[RUST[name]]
            region = known[RUST[name], row["header"], row["hook"]]
            for old, new in (("8", "7"), ("8", "16"), ("56", "55"), ("56", "48"), ("7", "6")):
                contract, hit = json.loads(json.dumps(region.contract)), 0
                for n in contract["body"]["nodes"]:
                    if n["op"] == "const" and n["v"] == old:
                        n["v"], hit = new, hit + 1
                if hit:
                    seen += 1
                    with self.subTest(loop=name, old=old, new=new):
                        self.assertIsNone(bitbuf_proofs.check(regions.RegionContract(contract, regions={}), row)[0])
        self.assertGreaterEqual(seen, 12)

    def test_by_hand(self):
        """Loops in LLVM IR that differ in one place. The plugin and the proof have to say yes to the same ones"""
        d = WORK / "by_hand"
        for x in ("contracts", "survey"):
            (d / x).mkdir(parents=True)
        (d / "in.ll").write_text(by_hand())
        env = {"LD_LIBRARY_PATH": f"{SYSROOT}/lib", **watched()}
        run([LLVM / "opt", f"-load-pass-plugin={evis()}", "-passes=evis-contract", "-disable-output", d / "in.ll"], {**env, "EVIS_CONTRACT_OUT": d / "contracts", **FULL})
        run([LLVM / "opt", f"-load-pass-plugin={evis()}", "-passes=evis-survey", "-disable-output", d / "in.ll"], {**env, "EVIS_SURVEY": d / "survey", "EVIS_ENGINES": "seq"})
        found = {r.function: r for r in regions.load(d / "contracts") if r.is_loop}
        rows = {r["function"]: r for r in map(json.loads, (d / "survey/bitbuf.jsonl").read_text().splitlines())}
        self.assertEqual(set(found), set(BY_HAND))
        for name, (_, offset, want) in BY_HAND.items():
            with self.subTest(loop=name):
                row, r = {"form": "msb", "goal": "value", "offset": offset}, rows.get(name)
                facts, why = bitbuf_proofs.check(found[name], row)
                if want is None:
                    self.assertIsNotNone(facts, why)
                    self.assertEqual((r["why"], r["form"], r["goal"], r["offset"], r["strict"]), ("", "msb", "value", offset, facts["strict"]))
                    self.assertEqual(bitbuf_planner.differs(r, facts), "")
                    self.assertEqual(facts["elsewhere"], [[1, 1]])  # the buffer before the turn, used where the input has ended
                    continue
                if want is BEHIND:
                    self.assertGreaterEqual(len(facts["elsewhere"]), 1)
                    self.assertIn("used after the loop", r["why"])
                    if name == "byte_behind":  # and if it did not see it: this value is not in the list of any other loop
                        self.assertIn("used after the loop", bitbuf_planner.differs(rows["plain"], facts))
                    continue
                self.assertIsNone(facts, "this was taken for a refill")
                self.assertIn(want, why)
                if name in ("up_to_as_below", "below_as_up_to", "the_old_count_as_new"):  # here the row was wrong, and not the loop
                    self.assertNotEqual(r["offset"], offset)
                else:
                    self.assertTrue(r is None or r["why"], "the plugin takes this loop")

    def test_undef_and_poison(self):
        rows, known = self.rows(built()), self.regions(built())
        row = rows["run_msb_ptr"]
        region = known["run_msb_ptr", row["header"], row["hook"]]

        def changed(change):
            c = json.loads(json.dumps(region.contract))
            change(c)
            return bitbuf_proofs.check(regions.RegionContract(c, regions={}), row)

        def load(c):
            for e in c["effects"]:
                e["noundef"] = False
        facts, why = changed(load)
        self.assertIsNotNone(facts, why)  # no turn decides anything by it, and the kernel reads it once

        def promise(c):
            for v in c["live_ins"]:
                v.update(noundef=False, range=["0", "9"])
        self.assertIn("undef or poison", changed(promise)[1])


class Plugin(unittest.TestCase):
    """What libevis.so finds, and what it does with a plan"""

    def test_every_loop_gets_its_kernel(self):
        for cpu in CPUS:
            for b, names in ((built(cpu), RUST), (built_c(cpu), CEES)):
                with self.subTest(program=b.dir.name):
                    candidates, evidence, rows = b.planned
                    self.assertEqual({r["function"]: r["why"] for r in rows if r["function"] in names.values()}, dict.fromkeys(names.values(), ""))
                    self.assertEqual({c.function for c in candidates}, set(names.values()))
                    self.assertEqual({c.proof_id for c in candidates}, set(evidence))
                    self.assertEqual({x["function"]: (x["action"], x["why"]) for x in b.fast[1]}, dict.fromkeys(names.values(), ("lowered", "")))

    def test_what_the_loops_are(self):
        """All four forms, all three targets, with the buffer in a register and in memory, in both languages"""
        seen = {(r["form"], r["goal"], r["cell"], bool(r["stores"])) for r in built().planned[2]}
        self.assertEqual({x[0] for x in seen}, set(bitbuf_proofs.FORMS))
        self.assertEqual({x[1] for x in seen}, {"fixed", "value", "left"})
        for form in ("msb", "msb_top", "lsb"):
            self.assertTrue({(form, False), (form, True)} <= {(f, s) for f, _, _, s in seen}, form)
        self.assertTrue(any(r["cell"] for b in (built(), built_c()) for r in b.planned[2] if not r["why"]))
        self.assertEqual({r["form"] for r in built_c().planned[2] if not r["why"]}, {"msb", "msb_top", "lsb"})

    def test_4_a_test_on_the_byte(self):
        """The last of the four: a stream in which 0xFF means something. The plugin says no, the proof says no, and a plan that says yes changes nothing"""
        b = the_others()
        why = {r["function"]: r["why"] for r in b.planned[2]}
        for name in ("jpeg_marker", "jpeg_marker_top", "jpeg_stuffed"):
            self.assertIn(OTHERS[name][1], why[f"run_{name}"])
        loops = [r for r in regions.load(b.looked[0]) if r.is_loop and r.function.startswith("run_jpeg")]
        self.assertEqual(len({r.function for r in loops}), 3)
        for r in loops:
            for form in bitbuf_proofs.FORMS:
                facts, said = bitbuf_proofs.check(r, {"form": form, "goal": "value", "offset": 0})
                self.assertIsNone(facts, r.function)
                self.assertTrue(said)

    def test_other_loops_stay_as_they_are(self):
        b = the_others()
        candidates, _, rows = b.planned
        self.assertEqual([r["function"] for r in rows if not r["why"]], [])
        self.assertEqual(candidates, [])
        why = {r["function"]: r["why"] for r in rows}
        for name, (_, want) in OTHERS.items():
            if want is not None:
                with self.subTest(loop=name):
                    self.assertIn(want, why.get(f"run_{name}", ""))
        lies = []
        prints = {name: (d["hook"], ir) for f in sorted((b.looked[1] / "seq").glob("*.json")) for d in [json.loads(f.read_text())] if d["hook"] == "optimizer_early" for name, ir in d["functions"].items()}
        for r in regions.load(b.looked[0]):
            if r.is_loop and r.metadata["hook"] == "optimizer_early" and r.function in prints:
                spots = [bitbuf_proofs.planner.spot(r.contract, i) for i, e in enumerate(r.contract.get("effects", ())) if e["kind"] == "load"]
                for form in ("msb", "lsb", "msb_top"):
                    lies.append(entry(f"lie-{form}-{r.id}", r.function, r.id, prints[r.function][1], r.metadata["header_block"], spots[:1] or ["1:0"], form))
        out, said = b.lowered(lies)
        self.assertEqual({x["function"] for x in said}, {f"run_{n}" for n in OTHERS})
        self.assertEqual([x for x in said if x["action"] == "lowered"], [])

    def test_a_plan_that_does_not_fit(self):
        b, (one, *_) = built(), [e for e in bitbuf_planner.entries(built().planned[0]) if e["function"] == "run_msb_ptr"]
        for change, why in (({"form": "lsb"}, "another way"), ({"offset": 1}, "another way"), ({"goal": "fixed"}, "another way"), ({"kernel": "0" * 64}, "not the one that was proved"),
                            ({"kernel": bitbuf_proofs.digest("lsb")}, "not the one that was proved"), ({"loads": ["0:0"]}, "")):
            with self.subTest(change=change):
                _, ((said),) = b.lowered([{**one, "params": {**one["params"], **change}}])
                self.assertEqual(said["action"], "skipped")
                self.assertIn(why, said["why"])
        for change in ({"loads": []}, {"loads": ["1:0", "2:0"]}, {"form": "msb_skew"}, {"form": "other"}, {"goal": "most"}, {"offset": "0"}, {"kernel": "0"}, {"min": 0}):
            with self.subTest(change=change):
                self.assertRaises(plan_schema.PlanError, b.lowered, [{**one, "params": {**one["params"], **change}}])

    def test_the_plugin_reads_params_as_python_does(self):
        """`badParams` in evis_plan.cpp, on plans that plan_schema.py would not have written: the whole plan is refused"""
        b, (one, *_) = built(), [e for e in bitbuf_planner.entries(built().planned[0]) if e["function"] == "run_msb_ptr"]
        good = plan_schema.build_plan({"stage2_lowering": [one]}, "0" * 64, kernels.evis_digest())
        for change, said in ((None, "lowered"), ({"form": "other"}, ""), ({"goal": "most"}, ""), ({"offset": "0"}, ""), ({"loads": ["1:0", "2:0"]}, ""), ({"form": "msb_skew"}, "")):
            plan = json.loads(json.dumps(good))
            if change:
                plan["stage2_lowering"][0]["params"].update(change)
                plan["digest"] = plan_schema.digest(plan) if hasattr(plan_schema, "digest") else plan.get("digest")
            at, log = b.dir / "by_hand.json", b.dir / "by_hand.log"
            log.unlink(missing_ok=True)
            at.write_text(json.dumps(plan, sort_keys=True, separators=(",", ":")))
            with self.subTest(change=change):
                try:
                    b.compile("by_hand.so", {"EVIS_PLAN": at, "EVIS_LOG": log})
                except AssertionError as e:
                    self.assertIsNotNone(change, str(e)[-600:])
                actions = [json.loads(x)["action"] for x in log.read_text().splitlines()] if log.exists() else []
                self.assertEqual("lowered" in actions, change is None, actions)

    def test_the_way_from_the_driver(self):
        """evis_opt/seq.py finds the same loops, and the arbiter gets what it wants to know"""
        contracts, survey = built().looked
        found = [c for c in engine_b.candidates(contracts, survey, 2) if c.kind == "bitbuf_refill"]
        self.assertEqual({(c.function, c.plan_kind, c.header_block) for c in found}, {(c.function, KIND, c.header_block) for c in built().planned[0]})
        for c in found:
            self.assertFalse(c.cost.outlined)
            self.assertIsNotNone(c.cost.inline_bytes)
            self.assertEqual(c.params["min"], 8)
        verdict = {c.function: [g.name for g in arbiter.gates(c) if not g.passed] for c in found}
        print(f"\narbiter: {verdict}", file=sys.stderr)


    def test_the_price(self):
        """The numbers in `price` are those of the machine code: with a reader, so with one check for it, three stores, and the number of turns as a result"""
        M = bitbuf_proofs.M
        for form in bitbuf_proofs.FORMS:
            uops = 0
            for i in bitbuf_proofs.iced.Decoder(64, bitbuf_proofs.code_of(form, True, "x86-64-v3"), ip=0):
                if i.mnemonic == M.RET:
                    break
                uops += i.flow_control != bitbuf_proofs.iced.FlowControl.CONDITIONAL_BRANCH
            self.assertEqual(uops, bitbuf_planner.price({"form": form, "checks": 1, "stores": 3, "size": 16}).entry_overhead_uops + 1, form)
        for r in built().planned[2]:
            self.assertEqual(bitbuf_planner.price(r).breakeven, 3, r["function"])
        checks = {r["function"]: r["checks"] for r in built().planned[2]}
        self.assertEqual((checks["fill_msb_struct"], checks["fill_lsb_raw"], checks["run_msb_ptr"]), (0, 0, 0))  # `&mut` says so
        self.assertEqual({r["checks"] for r in built_c().planned[2] if r["stores"]}, {1})  # and C says nothing


def entry(name, function, region, ir, header, loads, form):
    return {"id": name, "engine": "seq", "kind": KIND, "function": function, "region": region, "hook": "optimizer_early", "ir_sha256": ir, "header": header, "priority": 0, "proof": "none",
            "params": {"loads": loads, "form": form, "goal": "value", "offset": 0, "kernel": bitbuf_proofs.digest(form), "min": 8}}


@once
def the_others():
    return Built("others", others())


class Programs(unittest.TestCase):
    """The loops do what they did before: all counts from 0 to 64, all targets from 0 to 64 and all lengths from 0 to 64, next to pages that are closed"""

    def test_rust(self):
        for cpu in CPUS:
            b = built(cpu)
            print(f"\nRust, {cpu}: {sweep(self, b.scalar, b.fast[0], RUST)} pairs of runs", file=sys.stderr)

    def test_c(self):
        for cpu in CPUS:
            b = built_c(cpu)
            print(f"\nC, {cpu}: {sweep(self, b.scalar, b.fast[0], CEES)} pairs of runs", file=sys.stderr)

    def test_an_end_that_nobody_can_read(self):
        """A pointer behind the last byte says how far the loop may go. It does not say that there is memory: a loop that stops before is fine, and has to be with the kernel"""
        for b, names in ((built(), ("msb_ptr", "msb_limit", "msb_need", "top_ptr", "lsb_ptr", "lsb_left", "lsb_bytes", "msb_raw", "lsb_raw")), (built_c(), CEES)):
            names = [n for n in names if n not in ("c_top_56", "msb_need", "msb_limit")]  # these take more than the target says, or nothing says how much
            sweep(self, b.scalar, b.fast[0], names, 1, lies=1)

    def test_the_pages_are_closed(self):
        r = run([driver(), "control"], ok=False)
        self.assertEqual((r.returncode, r.stdout), (-signal.SIGSEGV, "reads\n"))

    def test_the_reader_in_the_input(self):
        """In C a byte may be a byte of anything, so of the reader as well. Then the loop reads what it has written, and the kernel has to stay away"""
        rng, b = random.Random(3), built_c()
        libs = [ctypes.CDLL(str(x)) for x in (b.scalar, b.fast[0])]
        runs = 0
        for name in C_READERS:
            for shift in range(-40, 72):
                for n in (0, 3, 8, 17):
                    for t in (9, 24, 57, 64):
                        data, got, value = rng.randbytes(320), [], rng.getrandbits(64)
                        for lib in libs:
                            area = (ctypes.c_uint64 * 40).from_buffer_copy(data)
                            base = ctypes.addressof(area) + 128
                            r = (base + shift, base + shift + 40, value, n)
                            ctypes.memmove(base, b"".join(x.to_bytes(8, "little") for x in r[:3]) + n.to_bytes(4, "little"), 28)
                            f = getattr(lib, f"fill_{name}")
                            f.restype, f.argtypes = None, [ctypes.c_void_p, ctypes.c_uint32]
                            f(base, t)
                            raw = bytearray(area)
                            raw[128:144] = b"".join((int.from_bytes(raw[i:i + 8], "little") - base & (1 << 64) - 1).to_bytes(8, "little") for i in (128, 136))  # places, which differ from run to run
                            got.append(bytes(raw) if not -8 < shift < 16 else None)  # there the loop reads its own pointers, which are other numbers in the other run
                            runs += 1
                        self.assertEqual(*got, (name, shift, n, t))
        self.assertGreater(runs, 5000)

    def test_the_kernel_is_taken(self):
        """What the loops cost in instructions. If nothing went through the kernels all of the above would say nothing"""
        rows = bench(1, 20_000)
        slower = [r for r in rows if r[1] == 8 and not r[3] < r[2]]
        self.assertLess(len(slower), len(rows) / 4, slower)


def guard(code):
    """Runs machine code of a kernel (in, left, buffer, n, target, out) on seven bytes in front of a closed page"""
    raw = bytes.fromhex(code)
    room = mmap.mmap(-1, PAGE, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
    room.write(raw)
    data = mmap.mmap(-1, 2 * PAGE)
    at = ctypes.addressof(ctypes.c_char.from_buffer(data))
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    assert at % PAGE == 0 and libc.mprotect(at + PAGE, PAGE, 0) == 0
    f = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, *[ctypes.c_uint64] * 4, ctypes.c_void_p)(ctypes.addressof(ctypes.c_char.from_buffer(room)))
    out = (ctypes.c_uint64 * 3)()
    took = f(at + PAGE - 7, 7, 0, 0, 56, ctypes.addressof(out))
    print(took, flush=True)
    os._exit(0)


# -- how fast --------------------------------------------------------------------------------------------------------------------------------------

BENCH = r"""
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
typedef void (*fill)(const uint8_t *, size_t, uint64_t, unsigned, unsigned, uint64_t *);
// ns for a call that takes `most` bytes, or, if that is 0, one to eight in no order. The next call waits for the result of the last one, as in a decoder
double bench(fill f, const uint8_t *p, size_t size, int most, int calls, int skew, unsigned target) {
  static uint8_t take[4096];
  uint64_t out[6] = {0}, x = 88172645463325252ull;
  for (int i = 0; i < 4096; i++) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; take[i] = most ? most : 1 + (x >> 33) % 8; }
  struct timespec a, b;
  size_t at = 0;
  clock_gettime(CLOCK_MONOTONIC, &a);
  for (int i = 0; i < calls; i++) {
    unsigned bits = 8 * take[i & 4095];
    f(p + at, size - at, 0, skew ? 3 : target - bits, skew ? bits : target, out);
    at = (at + out[2] + (out[0] & 1)) & 4095;
  }
  clock_gettime(CLOCK_MONOTONIC, &b);
  return ((b.tv_sec - a.tv_sec) * 1e9 + (b.tv_nsec - a.tv_nsec)) / calls;
}
"""
TAKE = 1, 2, 3, 4, 6, 7, 8, 0


@once
def timer():
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "bench.c").write_text(BENCH)
    run(["gcc", "-O2", "-shared", "-fPIC", WORK / "bench.c", "-o", WORK / "bench.so"])
    f = ctypes.CDLL(str(WORK / "bench.so")).bench
    f.restype, f.argtypes = ctypes.c_double, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
    return f


def bench(rounds=9, calls=200_000):
    """[(loop, bytes in a call, ns for a call before, ns after)], the best of so many rounds, taken in turns"""
    data, out = random.Random(5).randbytes(8192), []
    room = ctypes.create_string_buffer(data, len(data))
    for b, names in ((built(), RUST), (built_c(), CEES)):
        libs = [ctypes.CDLL(str(x)) for x in (b.scalar, b.fast[0])]
        for name in names:
            fs = [ctypes.cast(getattr(lib, f"run_{name}"), ctypes.c_void_p) for lib in libs]
            for most in TAKE:
                target = 57 if "top" in name or name == "lsb_free" else 63 if name == "msb_limit" else 64
                if name == "skew" and most == 8 or target < 64 and most in (0, 8):
                    continue  # eight bytes with a skew are two windows, and from no bits to 57 it is eight bytes as well, but with one bit more
                best = [float("inf")] * 2
                for _ in range(rounds):
                    for i, f in enumerate(fs):
                        best[i] = min(best[i], timer()(f, room, len(data), most, calls, name == "skew" or name == "msb_need", target))
                out.append((name, most, *best))
    return out


def table(rows):
    lines = [f"{'ns for a call, before and after':16}" + "".join(f"{f'{t} bytes' if t else '1 to 8':>17}" for t in TAKE)]
    for name in dict.fromkeys(r[0] for r in rows):
        mine = {t: (x, y) for n, t, x, y in rows if n == name}
        lines.append(f"{name:31}" + "".join(f"{mine[t][0]:6.2f}{mine[t][1]:5.2f}{mine[t][0] / mine[t][1]:5.2f}x" if t in mine else " " * 17 for t in TAKE))
    return "\n".join(lines)


def tearDownModule():
    import shutil
    shutil.rmtree(WORK, ignore_errors=True)  # made by this process


if __name__ == "__main__":
    if sys.argv[1:2] == ["--guard"]:
        guard(sys.argv[2])
    elif sys.argv[1:2] == ["--bench"]:
        try:
            print(table(bench()))
        finally:
            tearDownModule()
    else:
        unittest.main(verbosity=2)
