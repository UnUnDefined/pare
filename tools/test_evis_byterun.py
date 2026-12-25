#!/usr/bin/env python3
"""Tests of `evis_seq_byterun.cpp`: one emitter for the runs of seq_scan, seq_parser_run and seq_subset_scan, and the credit that decides whether a loop comes back to it.

    /home/micah/work/pare-ood/pare_slot.py --slots 2 -- python3 -B tools/test_evis_byterun.py [Class ...]

EVIS_ASAN=1 builds the plugin with ASan and UBSan and runs everything but the clock with it. The classes can run side by side if each has its own
EVIS_SEQ_TEST_WORK. `--times` shows the table behind `Times`.
"""
import ctypes
import functools
import hashlib
import itertools
import json
import os
import random
import re
import statistics
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
ASAN = os.environ.get("EVIS_ASAN") == "1"
if ASAN:
    os.environ["EVIS_SEQ_TEST_ASAN"] = "1"
os.environ.setdefault("EVIS_SEQ_TEST_WORK", f"target/h4-test{'-asan' * ASAN}")

import test_evis_seq_plugin as seq  # noqa: E402

once = functools.lru_cache(None)
ALL = frozenset(range(256))
WORDS = frozenset(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")

# -- loops, all of them (text, its length, output, numbers) -------------------------------------------------------------------------------

LOOPS_RS = r"""
macro_rules! bytes { ($name:ident, $p:ident, $n:ident, $out:ident, $r:ident, $body:block) => {
    #[no_mangle] pub unsafe extern "C" fn $name($p: *const u8, $n: usize, $out: *mut u8, $r: *mut u64) $body } }
// The loop goes on behind the bytes that matter
bytes!(lines, p, n, _out, r, { let (mut i, mut q) = (0usize, 1u64); while i < n { if *p.add(i) == b'\n' { q = q.wrapping_mul(31) ^ i as u64 } i += 1 } *r = q; });
bytes!(marks, p, n, _out, r, { let (mut i, mut q, mut w) = (0usize, 1u64, 0u64); while i < n { match *p.add(i) { b'"' => q = q.wrapping_mul(31) ^ i as u64, b'\\' => w ^= q >> 3, b';' => w = w.wrapping_add(q), _ => {} } i += 1 } *r = q; *r.add(1) = w; });
bytes!(escapes, p, n, _out, r, { let (mut i, mut col, mut q) = (0usize, 0u64, 0u64); while i < n { if *p.add(i) == b'\\' { i += 2; q = q.wrapping_mul(3) ^ col } else { i += 1; col += 1 } } *r = col; *r.add(1) = q; *r.add(2) = i as u64; });
bytes!(token, p, n, _out, r, { let (mut i, mut col, mut q) = (0usize, 0u64, 0u64); while i < n { match *p.add(i) { b' ' => break, b'%' => { i += 3; q = q.wrapping_mul(31) ^ col } _ => { i += 1; col += 1 } } } *r = col; *r.add(1) = q; *r.add(2) = i as u64; });
bytes!(copying, p, n, out, r, { let (mut i, mut k) = (0usize, 0usize); while i < n { let c = *p.add(i); if c == b'%' { i += 3; *out.add(k) = 0x5f } else { *out.add(k) = c; i += 1 } k += 1 } *r = k as u64; *r.add(1) = i as u64; });
bytes!(widening, p, n, out, r, { let (out, mut i, mut k) = (out as *mut u32, 0usize, 0usize); while i < n { let c = *p.add(i); if c == b'\\' { i += 2 } else { out.add(k).write_unaligned(c as u32); i += 1; k += 1 } } *r = k as u64; });
bytes!(quoted, p, n, _out, r, { let (mut i, mut st, mut t) = (0usize, *r as u32 & 1, 0u64); while i < n { let b = *p.add(i); if st == 0 { if b == b'"' { st = 1; t += 1; } else if b == b';' { break } } else if b == b'"' { st = 0; } else if b == b'\n' { t += 100; } i += 1; } *r = st as u64; *r.add(1) = t; *r.add(2) = i as u64; });
// Three states: st < 2 skips idle bytes (Bound::Invariant on header phi st, not Held/Dry), while st == 2 hashes every byte (no kernel) until ']'
bytes!(modes, p, n, _out, r, { let (mut i, mut st, mut q) = (0usize, *r as u32 % 3, 1u64); while i < n { let b = *p.add(i); if st < 2 { if b == b'[' { st = 2 } else if b == b'#' { st ^= 1; q = q.wrapping_mul(31) ^ i as u64 } } else if b == b']' { st = 0 } else { q = q.wrapping_mul(33).wrapping_add(b as u64) } i += 1 } *r = st as u64; *r.add(1) = q; });
// Its state is in memory, and what it writes might be that state: every turn waits for the one before
bytes!(stored, p, n, out, r, { *r = 0; *r.add(1) = 1; while (*r as usize) < n { let i = *r as usize; let c = *p.add(i); if c == b'%' { *r.add(1) = (*r.add(1)).wrapping_mul(31) ^ i as u64 } *out.add(i) = c; *r = i as u64 + 1; } });
// A table says what comes next, as in every generated lexer
static NEXT: [[u8; 256]; 3] = { let mut t = [[0u8; 256]; 3]; let mut i = 0; while i < 256 { t[1][i] = 1; t[2][i] = 1; i += 1 } t[0][34] = 1; t[1][34] = 0; t[1][92] = 2; t };
bytes!(automaton, p, n, _out, r, { let (mut i, mut st, mut q) = (0usize, *r as u8 & 1, 1u64); while i < n { let to = *NEXT.get_unchecked(st as usize).get_unchecked(*p.add(i) as usize); if to != st { q = q.wrapping_mul(31) ^ i as u64 } st = to; i += 1 } *r = st as u64; *r.add(1) = q; });
// It does not: these look for the end of something
bytes!(word, p, n, _out, r, { let mut i = 0usize; while i < n { let b = *p.add(i); if !(b.is_ascii_alphanumeric() || b == b'_' || b == b'-') { break } i += 1 } *r = i as u64; });
bytes!(until, p, n, out, r, { let mut i = 0usize; while i < n { let b = *p.add(i); if b == b'"' || b == b'\\' { break } *out.add(i) = b; i += 1 } *r = i as u64; });
"""
# name -> the bytes that a turn only counts. A copy of 1 is a byte for a byte, 4 makes 32 bits of it
IDLE = {"lines": ALL - set(b"\n"), "marks": ALL - set(b'"\\;'), "escapes": ALL - set(b"\\"), "token": ALL - set(b" %"), "copying": ALL - set(b"%"), "widening": ALL - set(b"\\"), "stored": ALL - set(b"%"), "word": WORDS, "until": ALL - set(b'"\\')}
COPY = {"copying": 1, "widening": 4, "stored": 1, "until": 1}
STOPS = {**{k: bytes(sorted(ALL - v)) for k, v in IDLE.items()}, "quoted": b'";\n', "modes": b"[#]", "automaton": b'"\\', "token": b"%%%%%%% "}  # more often one behind which the loop goes on
SEARCHES = ("word", "until")
KINDS = {"scan": ("lines", "marks", "escapes", "token", "word"), "run": ("lines", "marks", "escapes", "token", "copying", "stored", "quoted", "modes", "automaton", "word", "until"), "subset": ("lines", "marks", "escapes", "token", "copying", "widening", "word", "until")}
STATEFUL = frozenset({"quoted", "modes", "automaton"})
CREDIT = {"first": 8, "ask": 8, "cap": 64}
EAGER = {"first": 0, "ask": 1, "cap": 1 << 20, "again": 1, "min": 1}  # comes back whenever it can


@once
def work():
    d = seq.folder("byterun")
    return d, seq.raw(d, "loops", LOOPS_RS)


@once
def plain():
    d, source = work()
    return seq.built(d, source, "plain")[0]


def aligned(so):
    """The same with every loop at the start of a cache line, so that a time is about what is in a loop and not where it lies"""
    d, _ = work()
    name = Path(so).stem
    seq.tool("llc", "-O3", f"-mcpu={seq.FULL}", "-relocation-model=pic", "-filetype=obj", "-align-loops=64", d / f"{name}.ll2.ll", "-o", d / f"{name}.aligned.o")
    seq.run(["gcc", "-shared", d / f"{name}.aligned.o", "-o", d / f"{name}.aligned.so"])
    return d / f"{name}.aligned.so"


@once
def widener():
    d, _ = work()
    (d / "nothing.ll").write_text("")
    seq.opt(d / "nothing.ll", d / "kernels.ll", "evis-seq-kernels")
    return re.search(r"evis_seq_widen1to4_[0-9a-f]{16}", (d / "kernels.ll").read_text())[0]


@once
def states():
    d, source = work()
    return {k: v["loops"] for k, v in seq.surveyed(d, source, "states")["functions"].items()}


def entries(kind, name, **more):
    """What a planner writes down for this loop, with other numbers in it"""
    if name in ("quoted", "modes"):
        return seq.runs(name, states()[name], **more)
    if name == "automaton":  # which bytes are idle is read from the table on every visit
        c = next(c for c in states()[name] if c["fold"])
        return [{"function": name, "kind": "seq_parser_run", "header": c["header"], "loads": [c["loads"]], "ways": c["ways"], "fold": True, "class": "rows", "tables": [], "set": c["set"], "min": 16, **more}]
    cls, rows = seq.tables(IDLE[name], nib=kind != "scan")
    e = {"function": name, "loads": [0], "class": cls, "tables": rows, "min": 16}
    if kind == "scan":
        return [{**e, "kind": "seq_scan", "every_turn": name not in SEARCHES, **more}]
    if kind == "run":
        return [{**e, "kind": "seq_parser_run", "ways": "", "fold": True, **more}]
    s = sum(1 << b for b in IDLE[name]).to_bytes(32, "little").hex()
    mode = {0: "none", 1: "copy1", 4: "widen1to4"}[COPY.get(name, 0)]
    return [{**e, "kind": "seq_subset_scan", "set": s, "copy": mode, "outline": True, **({"widen": widener()} if mode == "widen1to4" else {}), **more}]


def lowered(name, plan, extra=""):
    """(library, IR). All of the plan has to be done. The name of the file says what is in it: a second library of one name would be the first one, for it is loaded already."""
    d, source = work()
    name += "-" + hashlib.sha256(json.dumps([plan, extra]).encode()).hexdigest()[:12]
    so, said, ir = seq.built(d, source, name, plan, extra=extra)
    if wrong := {k: v for k, v in said.items() if v != ("lowered", "")} or len(said) != len(plan):
        raise AssertionError(f"{name}: {wrong}")
    return so, ir


def rewritten(name, plan, source=None):
    """The IR right behind the rewrite, and what was said"""
    d, own = work()
    if source is None:
        source = d / "early.ll"
        if not source.exists():
            seq.built(d, own, "early", env={"E1_DUMP": source})
    (d / f"{name}.plan").write_text(json.dumps([{**e, "id": f"{i}"} for i, e in enumerate(plan)]))
    log = d / f"{name}.log"
    log.unlink(missing_ok=True)
    seq.opt(source, d / f"{name}.ir.ll", "e1-lower", env={"E1_PLAN": d / f"{name}.plan", "E1_LOG": log})
    return (d / f"{name}.ir.ll").read_text(), [json.loads(x)["why"] for x in log.read_text().splitlines()]


# -- running them, in C, for there are millions of calls -----------------------------------------------------------------------------------

DRIVER = r"""
#include <stdint.h>
#include <string.h>
#include <x86intrin.h>
typedef void (*loop)(const uint8_t *, uint64_t, uint8_t *, uint64_t *);
static uint64_t seed;
static uint32_t any(uint32_t n) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return (uint32_t)((seed >> 32) * n >> 32); }

struct where { uint8_t *src, *dst; uint64_t size; }; // each between two pages that nobody may touch
struct bytes { const uint8_t *go, *stop; int gos, stops, width; };

// Both loops on n bytes at p. What they write must be the same, and so must be what stands around it. 0 if so.
static int differ(loop a, loop b, struct where *w, uint8_t *p, const uint8_t *text, uint64_t n, uint8_t *out, uint64_t room) {
  static uint8_t kept[2][1 << 15];
  uint64_t r[2][4];
  uint8_t *base = out >= w->dst && out <= w->dst + w->size ? w->dst : w->src;
  uint8_t *lo = out - base > 64 ? out - 64 : base, *hi = out + room + 64 < base + w->size ? out + room + 64 : base + w->size;
  for (int k = 0; k < 2; ++k) {
    memset(lo, 0xA5, (size_t)(hi - lo));
    memcpy(p, text, n);
    for (int i = 0; i < 4; ++i) r[k][i] = 0x5A5A00 + n;
    (k ? b : a)(p, n, out, r[k]);
    memcpy(kept[k], lo, (size_t)(hi - lo));
    if (base == w->dst && memcmp(p, text, n)) return 1;
  }
  return memcmp(r[0], r[1], sizeof r[0]) || memcmp(kept[0], kept[1], (size_t)(hi - lo));
}

// A run of `first` bytes, a byte that matters, a run of `second`, another one, and a tail, for all pairs up to 64. At every distance up to 63 from the page in front and from the one
// behind: `step` picks some of them. Counts the calls; the first bad one is in `bad`.
int64_t sweep(loop a, loop b, struct where *w, const struct bytes *s, int step, uint64_t start, int64_t *bad) {
  uint8_t text[512];
  int64_t calls = 0;
  seed = start;
  for (int first = 0; first <= 64; ++first)
    for (int second = 0; second <= 64; ++second)
      for (int at = (first + second) % step; at < 128; at += step) {
        uint64_t n = 0;
        for (int i = 0; i < first; ++i) text[n++] = s->go[any((uint32_t)s->gos)];
        text[n++] = s->stop[any((uint32_t)s->stops)];
        for (int i = 0; i < second; ++i) text[n++] = s->go[any((uint32_t)s->gos)];
        text[n++] = s->stop[any((uint32_t)s->stops)];
        for (uint32_t i = any(96); i; --i) text[n++] = any(24) ? s->go[any((uint32_t)s->gos)] : s->stop[any((uint32_t)s->stops)];
        n -= any(4) ? 0 : any((uint32_t)n + 1);
        const uint64_t off = (uint64_t)at & 63, room = n * (uint64_t)s->width, away = any(64);
        uint8_t *p = at < 64 ? w->src + off : w->src + w->size - off - n, *out = any(2) ? w->dst + away : w->dst + w->size - away - room;
        ++calls;
        if (differ(a, b, w, p, text, n, out, room)) return bad[0] = first, bad[1] = second, bad[2] = at, bad[3] = (int64_t)n, -calls;
        if (s->width) { // the output near the text, in front of it or behind, also over it
          p = w->src + 1024 + off, out = p + (int64_t)any(256) - 128;
          ++calls;
          if (differ(a, b, w, p, text, n, out, room)) return bad[0] = first, bad[1] = second, bad[2] = out - p, bad[3] = (int64_t)n, -calls;
        }
      }
  return calls;
}

static uint64_t now(void) { _mm_lfence(); uint64_t t = __rdtsc(); _mm_lfence(); return t; }
// spent[lib * reps + rep]: all texts once. The libraries take turns.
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


class Where(ctypes.Structure):
    _fields_ = [("src", seq.PTR), ("dst", seq.PTR), ("size", seq.U64)]


class Bytes(ctypes.Structure):
    _fields_ = [("go", ctypes.c_char_p), ("stop", ctypes.c_char_p), ("gos", ctypes.c_int), ("stops", ctypes.c_int), ("width", ctypes.c_int)]


@once
def driver():
    d, _ = work()
    (d / "driver.c").write_text(DRIVER)
    seq.run(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", d / "driver.c", "-o", d / "driver.so"])
    lib = ctypes.CDLL(str(d / "driver.so"))
    lib.sweep.restype = ctypes.c_int64
    return lib


@once
def arenas():
    a, b = seq.Arena(2), seq.Arena(2)
    return a, b, Where(a.lo, b.lo, a.size)


def pointer(so, name):
    return ctypes.cast(getattr(ctypes.CDLL(str(so)), name), seq.PTR)


def sweep(so, name, step, seed=1):
    """How many calls gave the same as the loop as LLVM compiles it"""
    go, stop, bad = bytes(sorted(IDLE.get(name, ALL - set(STOPS[name])))), STOPS[name], (ctypes.c_int64 * 4)()
    n = driver().sweep(pointer(plain(), name), pointer(so, name), ctypes.byref(arenas()[2]), ctypes.byref(Bytes(go, stop, len(go), len(stop), COPY.get(name, 0))), step, seq.U64(seed), bad)
    if n < 0:
        raise AssertionError(f"{name}: call {-n}: run of {bad[0]}, then of {bad[1]}, at {bad[2]}, {bad[3]} bytes")
    return n


# -- without a credit nothing is new ---------------------------------------------------------------------------------------------------------

FIXED_LL = r"""
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define i64 @lines(ptr %p, i64 %n) {
entry:
  %none = icmp eq i64 %n, 0
  br i1 %none, label %out, label %turn
turn:
  %i = phi i64 [ 0, %entry ], [ %j, %next ]
  %q = phi i64 [ 1, %entry ], [ %v, %next ]
  %a = getelementptr inbounds i8, ptr %p, i64 %i
  %b = load i8, ptr %a, align 1
  %c = icmp eq i8 %b, 10
  br i1 %c, label %hit, label %next
hit:
  %m = mul i64 %q, 31
  %w = xor i64 %m, %i
  br label %next
next:
  %v = phi i64 [ %w, %hit ], [ %q, %turn ]
  %j = add nuw i64 %i, 1
  %d = icmp eq i64 %j, %n
  br i1 %d, label %out, label %turn
out:
  %r = phi i64 [ 1, %entry ], [ %v, %next ]
  ret i64 %r
}

define i64 @until(ptr %p, i64 %n, ptr %to) {
entry:
  br label %turn
turn:
  %i = phi i64 [ 0, %entry ], [ %j, %next ]
  %d = icmp eq i64 %i, %n
  br i1 %d, label %out, label %look
look:
  %a = getelementptr inbounds i8, ptr %p, i64 %i
  %b = load i8, ptr %a, align 1
  %c = icmp eq i8 %b, 34
  br i1 %c, label %out, label %next
next:
  %t = getelementptr inbounds i8, ptr %to, i64 %i
  store i8 %b, ptr %t, align 1
  %j = add i64 %i, 1
  br label %turn
out:
  ret i64 %i
}

define i64 @widening(ptr %p, i64 %n, ptr %to) {
entry:
  br label %turn
turn:
  %i = phi i64 [ 0, %entry ], [ %j, %next ]
  %k = phi i64 [ 0, %entry ], [ %l, %next ]
  %d = icmp ult i64 %i, %n
  br i1 %d, label %look, label %out
look:
  %a = getelementptr inbounds i8, ptr %p, i64 %i
  %b = load i8, ptr %a, align 1
  %c = icmp eq i8 %b, 92
  br i1 %c, label %skip, label %put
put:
  %e = zext i8 %b to i32
  %t = getelementptr inbounds i32, ptr %to, i64 %k
  store i32 %e, ptr %t, align 1
  %k1 = add i64 %k, 1
  br label %next
skip:
  br label %next
next:
  %s = phi i64 [ 1, %put ], [ 2, %skip ]
  %l = phi i64 [ %k1, %put ], [ %k, %skip ]
  %j = add i64 %i, %s
  br label %turn
out:
  ret i64 %k
}
"""


QUOTE = dict(zip(("class", "tables"), seq.tables(ALL - {34})))  # what `until` in there stops at


def without_a_credit():
    """name -> plan for FIXED_LL, for every way that the emitter goes"""
    out = {}
    for i, (peel, every) in enumerate(itertools.product((0, 8), (False, True))):
        out[f"scan-{i}"] = entries("scan", "lines", peel=peel, every_turn=every)
    for i, more in enumerate(({}, {"outline": True}, {"gate": "preheader"}, {"peel": 1, "again": 3, "min": 1, "long": 1}, {"peel": 32, "again": 0})):
        out[f"run-{i}"] = entries("run", "lines", **more) + entries("run", "until", **QUOTE, **more)
    for i, more in enumerate(({"peel": 0}, {"peel": 9}, {"peel": 9, "outline": False})):
        s = sum(1 << b for b in ALL - {34}).to_bytes(32, "little").hex()
        out[f"subset-{i}"] = entries("subset", "lines", **more) + entries("subset", "until", **QUOTE, **more, set=s) + entries("subset", "widening", **more)
    return out


# The IR behind the rewrite, as commit 9431d98 made it, before there was a credit. With `--digests` this file prints them anew: that is only right if the change was meant.
WITHOUT = {
    "scan-0": "1/1 33b0ba625342bb58", "scan-1": "1/1 786440c858802306", "scan-2": "1/1 95b82576e256a8ec", "scan-3": "1/1 95be0b1594f11b60",
    "run-0": "2/2 0c5ffbbfa32c2e39", "run-1": "2/2 f4b7f128122a1533", "run-2": "2/2 450b716e5e358602", "run-3": "2/2 dad69549e5b2ba46",
    "run-4": "2/2 a4a9b6695446c3dc", "subset-0": "3/3 6e3ff250494d08f5", "subset-1": "3/3 d2df0f8ef2067375", "subset-2": "3/3 d3e29bc8701b42c0",
}


def digests():
    d, _ = work()
    (d / "fixed.ll").write_text(FIXED_LL)
    out = {}
    for name, plan in without_a_credit().items():
        ir, why = rewritten(f"fixed-{name}", plan, d / "fixed.ll")
        ir = re.sub(r"^(; ModuleID|source_filename).*\n", "", ir, flags=re.M)
        out[name] = f"{sum(x == '' for x in why)}/{len(why)} {hashlib.sha256(ir.encode()).hexdigest()[:16]}"
    return out


class Absent(unittest.TestCase):
    def test_the_same_ir_as_before(self):
        self.assertEqual(digests(), WITHOUT)

    def test_a_credit_for_a_search_changes_nothing(self):
        """No byte that ends the run lets the loop go on, so there is nothing to come back for"""
        for kind, name in (("scan", "word"), ("subset", "word"), ("subset", "until")):
            with self.subTest(kind=kind, loop=name):
                was, now = (rewritten(f"search-{kind}-{name}{len(x)}", entries(kind, name, peel=9, **x)) for x in ({}, {**CREDIT, "again": 8}))
                self.assertEqual(now[1], [""])
                self.assertEqual(was, now)

    def test_numbers_that_make_no_sense(self):
        for bad in ({"first": -1}, {"ask": 0}, {"cap": -1}, {"first": 1 << 21}):
            for kind in KINDS:
                with self.subTest(kind=kind, **bad):
                    ir, why = rewritten("bad", entries(kind, "lines", peel=8, **bad))
                    self.assertEqual(why, ["a credit that makes no sense"])
                    self.assertNotIn("evis.", ir)
        for kind in ("scan", "subset"):  # with no turn in between the loop would ask at the same place again
            self.assertEqual(rewritten("bad", entries(kind, "lines", peel=8, **CREDIT, again=0))[1], ["no such number of turns to peel"])


# -- the credit in the code ------------------------------------------------------------------------------------------------------------------

def graph(function):
    """name of a block -> (its lines, its successors). A switch has more than one line."""
    return {k: (v, [x for y in v if not re.search("= phi |= call ", y) for x in re.findall(r"label %\"?([\w.$-]+)", y)]) for k, v in seq.blocks(function).items()}


class Shape(unittest.TestCase):
    CASES = [(k, n, {"peel": p}) for k in KINDS for n in KINDS[k] if n not in SEARCHES for p in ((8,) if k == "run" else (0, 8))] + [("run", n, {"peel": 8, "outline": True}) for n in ("lines", "quoted", "modes")]

    def test_the_arithmetic(self):
        for kind, name, more in self.CASES:
            with self.subTest(kind=kind, loop=name, **more):
                ir, why = rewritten("shape", entries(kind, name, first=5, ask=7, cap=99, again=3, **more))
                self.assertEqual(set(why), {""})
                f = seq.body(ir, name)
                g = graph(f)
                if kind == "run" and name in STATEFUL:
                    # Patience: never gives up to evis.rest; exponential backoff in evis.wait with strict wrapping arithmetic (no nsw/nuw).
                    self.assertNotIn("@llvm.smin.i64", f)
                    waits = [(b, t) for b, (t, _) in g.items() if b.startswith("evis.wait")]
                    self.assertEqual(len(waits), 1, list(g))
                    wtext = "\n".join(waits[0][1])
                    fewer = re.search(r"(%\S+) = sub i64 (%\S+), 1\b", wtext)
                    twice = re.search(r"(%\S+) = shl i64 (%\S+), 1\b", wtext)
                    self.assertIsNotNone(fewer, wtext)
                    self.assertIsNotNone(twice, wtext)
                    done = re.search(rf"(%\S+) = icmp eq i64 {re.escape(fewer[1])}, 0\b", wtext)
                    self.assertIsNotNone(done, wtext)
                    self.assertRegex(wtext, rf"br i1 {re.escape(done[1])}, label %evis\.gate\w*, label %")
                    now, left = twice[2], fewer[2]
                    self.assertRegex(f, rf"{re.escape(now)} = phi i64 .*\[ {re.escape(twice[1])}, %{re.escape(waits[0][0])} \]")
                    self.assertRegex(f, rf"{re.escape(left)} = phi i64 .*\[ {re.escape(fewer[1])}, %{re.escape(waits[0][0])} \]")
                    self.assertRegex(f, r"icmp uge i64 %\S+, 7\b")  # productive run threshold = Ask
                    for v in (now, left, fewer[1], twice[1]):
                        self.assertNotRegex(f, r"(nsw|nuw)[^\n]*" + re.escape(v) + r"\b")
                    continue
                # Purse: credit settled in evis.credit on the way back with strict wrapping arithmetic (no nsw/nuw).
                credit = re.search(r"(%\S+) = phi i64 (?=.*\[ 5, )", f)[1]
                checks = [(b, t) for b, (t, _) in g.items() if b.startswith("evis.credit")]
                self.assertEqual(len(checks), 1, list(g))
                ctext = "\n".join(checks[0][1])
                sub = re.search(r"(%\S+) = sub i64 (%\S+), 7\b", ctext)
                self.assertIsNotNone(sub, ctext)
                kept = re.search(rf"(%\S+) = call i64 @llvm\.smin\.i64\(i64 {re.escape(sub[1])}, i64 99\)", ctext)
                self.assertIsNotNone(kept, ctext)
                pays = re.search(rf"(%\S+) = icmp sge i64 {re.escape(kept[1])}, 0\b", ctext)
                self.assertIsNotNone(pays, ctext)
                self.assertRegex(ctext, rf"br i1 {re.escape(pays[1])}, label %evis\.gate\w*, label %evis\.rest\w*")
                sum_phi = sub[2]
                self.assertRegex(f, rf"{re.escape(sum_phi)} = phi i64 ")
                self.assertRegex(f, rf"add i64 {re.escape(credit)}, %\S+")
                for v in (credit, sum_phi, sub[1]):
                    self.assertNotRegex(f, r"(nsw|nuw)[^\n]*" + re.escape(v) + r"\b")

    def test_a_turn_of_the_loop_lies_between_two_visits(self):
        """Every way back to the gate leads through the expected copies of a turn, and evis.rest never sees a gate again"""
        for kind, name, more in self.CASES:
            with self.subTest(kind=kind, loop=name, **more):
                ir, _ = rewritten("way", entries(kind, name, **CREDIT, again=3, **more))
                f = graph(seq.body(ir, name))
                loads = lambda b: sum(" load i8, " in x for x in f[b][0])  # noqa: B023, E731

                def min_loads(start, target):
                    best, todo = {start: loads(start)}, [start]
                    while todo:
                        b = todo.pop()
                        for to in f[b][1] if b != target else ():
                            if to != target and ".peel" not in to:
                                continue  # out of the loop
                            cost = best[b] + (loads(to) if to != target else 0)
                            if cost < best.get(to, 99):
                                best[to] = cost
                                todo.append(to)
                    return best[target]

                def reaches(start, target):
                    seen, todo = {start}, [start]
                    while todo:
                        for to in f[todo.pop()][1]:
                            if to not in seen:
                                seen.add(to), todo.append(to)
                    return target in seen

                per_turn = 2 if name == "automaton" else 1  # automaton also loads from its table
                if kind == "run" and name in STATEFUL:
                    wait, = [b for b in f if b.startswith("evis.wait")]
                    gate, round_first = f[wait][1]
                    self.assertTrue(gate.startswith("evis.gate"), gate)
                    _, rest = f[gate][1]
                    self.assertTrue(rest.startswith("evis.rest"), rest)
                    self.assertFalse(reaches(rest, gate))
                    # Wait loop runs 1 turn/round for single-block loops (automaton), 4 turns/round for multi-block loops
                    self.assertEqual(min_loads(round_first, wait), (1 if name == "automaton" else 4) * per_turn)
                    # Productive leaves go through Again=3 copies back to the gate
                    leaves = [b for b, (t, s) in f.items() if len(s) == 2 and s[1] == round_first and any("icmp uge i64" in x for x in t)]
                    self.assertTrue(leaves)
                    for leaf in leaves:
                        self.assertEqual(min_loads(f[leaf][1][0], gate), 3 * per_turn)
                    continue
                check, = [b for b in f if b.startswith("evis.credit")]
                gate, rest = f[check][1]
                self.assertTrue(gate.startswith("evis.gate"), gate)
                self.assertTrue(rest.startswith("evis.rest"), rest)
                self.assertFalse(reaches(rest, gate))
                sum_block, = [b for b, (t, _) in f.items() if any("= phi i64 " in x and re.search(r"evis\.(?:scan|subset|end|leave|miss)", x) for x in t) and ".peel" in b]
                self.assertEqual(min_loads(sum_block, check), 3 * per_turn)

    def test_a_search_may_have_sixteen_turns_in_front(self):
        """`peel` of a plan that knows of the credit is meant for this very loop. Any other says 8 for all loops, and a search gets 4 of them"""
        count = lambda ir, name: len(re.findall(r"load i8, ", seq.body(ir, name))) - 1  # noqa: E731
        for name in SEARCHES:
            self.assertEqual(count(rewritten("few", entries("run", name, peel=16))[0], name), 4)
            self.assertEqual(count(rewritten("many", entries("run", name, peel=16, **CREDIT))[0], name), 16)
            self.assertEqual(count(rewritten("many", entries("subset", name, peel=16))[0], name), 16)
        # All copies together have at most 1024 instructions, else it is 4 again
        d, _ = work()
        for more, turns in ((40, 16), (70, 4)):
            (d / "heavy.ll").write_text(FIXED_LL.replace("  %c = icmp eq i8 %b, 34\n", "".join(f"  %x{i} = add i64 %i, {i}\n" for i in range(more)) + "  %c = icmp eq i8 %b, 34\n"))
            plan = entries("run", "until", **QUOTE, peel=16, **CREDIT)
            self.assertEqual(count(rewritten("heavy", plan, d / "heavy.ll")[0], "until"), turns)


# -- does it come back when it should? ----------------------------------------------------------------------------------------------------------

NOTE_C = r"""
uint64_t seen[4096], visits;
void note(uint64_t k) { if (visits < 4096) seen[visits] = k; ++visits; }
"""


def expected(text, idle, peel, min_, again, first, ask, cap, least=None):
    """What the kernel says on each visit, for a loop in which every turn takes one byte and asks behind it whether there is another. The turn on the last byte ends such
    a loop, and is never the kernel's."""
    n, i, credit, out = len(text) - 1, peel, first, []
    while n - i >= (least or min_):
        k = next((j for j in range(i, n) if text[j] not in idle), n) - i
        out.append(k)
        i, credit = i + k + again, min(credit + k - ask, cap)
        if credit < 0:
            break
    return out


class Visits(unittest.TestCase):
    def noted(self, name, plan):
        """The loop with a call behind each kernel that writes down what it said"""
        d, _ = work()
        ir, why = rewritten(name, plan)
        self.assertEqual(set(why), {""})
        ir, n = re.subn(r"^(\s*(%\S+) = (?:tail )?call [^\n]*?i64 (?:asm |@evis_seq_run_)[^\n]*)$", r"\1\n  call void @note(i64 \2)", ir, flags=re.M)
        self.assertEqual(n, len(plan))
        (d / f"{name}.noted.ll").write_text(ir + "\ndeclare void @note(i64)\n")
        seq.tool("opt", "-passes=default<O3>", f"-mcpu={seq.FULL}", d / f"{name}.noted.ll", "-S", "-o", d / f"{name}.done.ll")
        return ctypes.CDLL(str(seq.linked(d, name, [d / f"{name}.done.ll"], extra=NOTE_C)))

    def test_as_the_rule_says(self):
        rng, total = random.Random(5), 0
        numbers = [(8, 8, 8, 64), (1, 8, 8, 64), (1, 0, 1, 1 << 20), (3, 40, 10, 0), (2, 0, 30, 25)]
        for (kind, name), (again, first, ask, cap) in itertools.product((("scan", "lines"), ("run", "lines"), ("subset", "lines"), ("run", "marks"), ("subset", "marks")), numbers):
            peel = 0 if kind == "subset" else 8
            lib = self.noted("noted", entries(kind, name, peel=peel, again=again, first=first, ask=ask, cap=cap))
            seen, visits, r = (seq.U64 * 4096).in_dll(lib, "seen"), seq.U64.in_dll(lib, "visits"), (seq.U64 * 4)()
            go, stop = bytes(sorted(IDLE[name])), STOPS[name]
            for _ in range(300):
                rate, n = rng.choice((0, .01, .03, .1, .5, 1)), rng.randrange(700)
                text = bytes(rng.choice(stop if rng.random() < rate else go) for _ in range(n))
                visits.value = 0
                getattr(lib, name)(text, seq.U64(n), None, r)
                # seq_scan asks for the length in front of its copies, and behind them only for what is left of it
                want = [] if n <= peel or (kind == "scan" and n <= 16) else expected(text, IDLE[name], peel, 16, again, first, ask, cap, least=8 if kind == "scan" else None)
                self.assertEqual(list(seen[:visits.value]), want, (kind, name, again, first, ask, cap, n, rate))
                total += len(want)
            lib_handle = lib._handle
            del lib, seen, visits
            ctypes.CDLL(None).dlclose(ctypes.c_void_p(lib_handle))
        self.assertGreater(total, 20000)
        print(f"{total} visits", end=" ", flush=True)

    def test_non_kernel_run_then_kernel_run_fast_forwards(self):
        """A stateful parser that spends thousands of bytes in a non-kernel state (or dense stops) must never permanently give up,
        and MUST still fast-forward subsequent kernel runs with logarithmic backoff overhead."""
        ref = ctypes.CDLL(str(plain()))

        def check_case(tag, name, plan, text, init_st=0):
            lib = self.noted(tag, plan)
            try:
                seen, visits = (seq.U64 * 4096).in_dll(lib, "seen"), seq.U64.in_dll(lib, "visits")
                r_got, r_ref = (seq.U64 * 4)(init_st, 0, 0, 0), (seq.U64 * 4)(init_st, 0, 0, 0)
                visits.value = 0
                getattr(lib, name)(text, seq.U64(len(text)), None, r_got)
                getattr(ref, name)(text, seq.U64(len(text)), None, r_ref)
                self.assertEqual(list(r_got), list(r_ref), (tag, name))
                return list(seen[:visits.value])
            finally:
                handle = lib._handle
                del lib
                ctypes.CDLL(None).dlclose(ctypes.c_void_p(handle))

        # 1. `modes`: 3-state parser whose kernel guard is Bound::Invariant (st < 2) and st == 2 has NO kernel
        # With exponential backoff (4, 8, 16, ..., 2^k), overshoot after an N-byte non-kernel run is at most N bytes.
        modes_plan = entries("run", "modes", peel=8, **CREDIT, again=1)
        for st0 in (0, 1):
            got = check_case(f"modes_rec5k_{st0}", "modes", modes_plan, b"[" + b"a" * 5000 + b"]" + b"b" * 5000, init_st=st0)
            self.assertTrue(got and max(got) >= 1500, (st0, got))
            got = check_case(f"modes_rec2k_{st0}", "modes", modes_plan, b"[" + b"a" * 2000 + b"]" + b"b" * 6000, init_st=st0)
            self.assertTrue(got and max(got) >= 5000, (st0, got))
        # Repeated alternating non-kernel and kernel sections: every single kernel section must fast-forward (backoff resets)
        got = check_case("modes_alt", "modes", modes_plan, (b"[" + b"a" * 2000 + b"]" + b"b" * 2000) * 5)
        self.assertEqual(sum(k >= 1000 for k in got), 5, got)
        # Dense stops (50%) in kernel state followed by a long clean run: logarithmic wasted visits, then fast-forwards
        got = check_case("modes_dense_rec", "modes", modes_plan, b"a#" * 2000 + b"b" * 5000)
        self.assertLessEqual(len(got), 16, got)
        self.assertGreaterEqual(max(got), 1500, got)

        # 2. Single-state `quoted` (only st == 0 has a kernel, which stops on '"' and ';' (0x3b); st == 1 is non-kernel)
        q_one = [e for e in entries("run", "quoted", peel=8, **CREDIT, again=1) if "3b" in e["tables"][0]][:1]
        self.assertEqual(len(q_one), 1)
        got = check_case("quoted_one_rec5k", "quoted", q_one, b'"' + b"a" * 5000 + b'"' + b"b" * 5000, init_st=0)
        self.assertTrue(got and max(got) >= 1500, got)
        got = check_case("quoted_one_rec2k", "quoted", q_one, b'"' + b"a" * 2000 + b'"' + b"b" * 6000, init_st=0)
        self.assertTrue(got and max(got) >= 5000, got)
        got = check_case("quoted_one_alt", "quoted", q_one, (b'"' + b"a" * 2000 + b'"' + b"b" * 2000) * 4, init_st=0)
        self.assertEqual(sum(k >= 1000 for k in got), 4, got)


# -- and what comes out? ---------------------------------------------------------------------------------------------------------------------

class Results(unittest.TestCase):
    """Runs of every length up to 64, twice, between pages without access: see `sweep` in DRIVER"""

    def check(self, kind, step, *variants):
        calls = 0
        for i, more in enumerate(variants):
            plan = [e for name in KINDS[kind] for e in entries(kind, name, **more)]
            so, _ = lowered(f"{kind}{i}", plan)
            for name in KINDS[kind]:
                with self.subTest(kind=kind, loop=name, **more):
                    calls += sweep(so, name, step, seed=i + 1)
        print(f"{calls} calls", end=" ", flush=True)

    def test_scan(self):
        self.check("scan", 1, {**CREDIT, "again": 1, "peel": 0})
        self.check("scan", 5, {**CREDIT, "again": 8, "peel": 8}, {**EAGER, "peel": 1}, {**EAGER, "peel": 0})

    def test_run(self):
        self.check("run", 1, {**CREDIT, "again": 1, "peel": 1})
        self.check("run", 5, {**CREDIT, "again": 8, "peel": 8}, {**EAGER, "peel": 1}, {**EAGER, "peel": 1, "outline": True}, {**CREDIT, "again": 2, "peel": 16, "outline": True})

    def test_subset(self):
        self.check("subset", 1, {**CREDIT, "again": 1, "peel": 0})
        self.check("subset", 5, {**CREDIT, "again": 8, "peel": 9}, {**EAGER, "peel": 0}, {**EAGER, "peel": 1, "outline": False}, {**CREDIT, "again": 2, "peel": 16})

    def test_long_texts(self):
        """Many visits in one call, whole pages of text"""
        rng, (a, b, _) = random.Random(3), arenas()
        for kind in KINDS:
            plan = [e for name in KINDS[kind] for e in entries(kind, name, **EAGER, peel=1)]
            same = seq.Same(plain(), lowered(f"{kind}-long", plan)[0])
            same.src, same.dst = a, seq.Arena(10)
            for name, rate in itertools.product(KINDS[kind], (.005, .02, .1, .5)):
                go, stop = bytes(sorted(IDLE.get(name, ALL - set(STOPS[name])))), STOPS[name]
                for n in (1000, 4096, 8192):
                    text = bytes(rng.choice(stop if rng.random() < rate else go) for _ in range(n))
                    room = n * COPY.get(name, 0)
                    same.call(name, (a.hi - n, n, same.dst.hi - room - 64, same.dst.hi - 32), (a.hi - n, text), (same.dst.hi - 32, bytes(32)), result=None)


# -- the clock -------------------------------------------------------------------------------------------------------------------------------------

def dense(name, n, rate, rng, go=b"abcdefghijklmnopqrstuvwxyz"):
    """n bytes, about `rate` of them such that the loop does more than count, but goes on"""
    stop = {"token": b"%", "quoted": b'"', "modes": b"#", "automaton": b'"'}.get(name, STOPS[name])
    return bytes(rng.choice(stop if rng.random() < rate else go) for _ in range(n))


class Clock:
    """Cycles per call, the lower quartile of many rounds in which the libraries take turns"""

    def __init__(self, libs):
        self.libs = libs

    def __call__(self, name, texts, reps=300):
        k, r, longest = len(texts), (seq.U64 * 4)(), max(map(len, texts))
        out = ctypes.create_string_buffer(4 * longest + 8192)
        # The texts one behind the other, each at the start of a page or in the middle of one, and the output a quarter of a page further: a store that has the last 12 bits of
        # its address in common with a load behind it makes that load wait, and then that is what is measured
        size = -(-longest // 2048) * 2048
        room = ctypes.create_string_buffer(k * size + 4096)
        at = -ctypes.addressof(room) % 4096 + ctypes.addressof(room)
        for i, t in enumerate(texts):
            ctypes.memmove(at + i * size, t, len(t))
        to = ctypes.addressof(out) + (1024 + size // 2 - ctypes.addressof(out)) % 2048
        spent = (seq.U64 * (reps * len(self.libs)))()
        driver().clock_them((seq.PTR * len(self.libs))(*[pointer(x, name).value for x in self.libs]), len(self.libs), (seq.PTR * k)(*(at + i * size for i in range(k))), (seq.U64 * k)(*map(len, texts)), k, seq.PTR(to), r,
                            reps, spent)
        return [sorted(spent[i * reps:(i + 1) * reps])[reps // 4] / k for i in range(len(self.libs))]


@once
def timed_libraries():
    """[as LLVM makes it, a search that comes once, credit with 8 turns between two visits, and with 1]"""
    plan = lambda **more: [e for kind, names in TIMED.items() for name in names for e in entries(kind, name, peel=8 if kind == "run" else 0, **more)]  # noqa: E731
    return [*map(aligned, (plain(), lowered("once", plan())[0], lowered("credit8", plan(**CREDIT, again=8))[0], lowered("credit1", plan(**CREDIT, again=1))[0]))]


TEXTS = 400  # so many that the branch predictor cannot know them by heart: with 20 it can, and then the times say how well
TIMED = {"subset": ("escapes", "marks", "copying", "widening"), "run": ("quoted", "stored", "automaton")}


RATES = .5, .2, .1, .05, .02, .01, 0


def times(reps=60, rates=RATES):
    """{(loop, how many bytes matter): cycles of the loop as LLVM makes it, and how many times as fast the others are}"""
    clock, rng, out = Clock(timed_libraries()), random.Random(8), {}
    for name in itertools.chain(*TIMED.values()):
        for rate in rates:
            t = clock(name, [dense(name, 1000, rate, rng) for _ in range(TEXTS)], reps)
            out[name, rate] = [t[0], *(t[0] / x for x in t[1:])]
    return out


@once
def token_libraries():
    """[as LLVM makes them, with the few turns in front that a search had, with 16]"""
    plan = lambda peel, **more: entries("subset", "word", peel=peel) + entries("run", "until", peel=peel, **more)  # noqa: E731
    return [*map(aligned, (plain(), lowered("tokens-few", plan(9))[0], lowered("tokens-16", plan(16, **CREDIT))[0]))]


CASES = "1-8", "9-15", "16-40", "6", "12", "24", "1000"  # of any of these lengths, or all of one, which the branch predictor soon knows


def token_times(reps=60, cases=CASES):
    clock, rng, out = Clock(token_libraries()), random.Random(9), {}
    for name in SEARCHES:
        for case in cases:
            lo, _, hi = case.partition("-")
            texts = []
            for _ in range(TEXTS if lo == "1000" else 4 * TEXTS):
                k = rng.randrange(int(lo), int(hi or lo) + 1)
                texts.append(bytes(rng.choice(b"abcdefghijklmnopqrstuvwxyz") for _ in range(k)) + b'"' + bytes(rng.choice(b"abcdefgh") for _ in range(1200 - k)))
            t = clock(name, texts, reps)
            out[name, case] = [t[0], *(t[0] / x for x in t[1:])]
    return out


def show_times():
    print("cycles for 1000 bytes by LLVM. Times as fast: one visit, credit with 8 turns in between, with 1")
    for (name, rate), v in times().items():
        print(f"{name:9} {rate:5.0%}", *(f"{x:6.2f}" for x in v))
    print("tokens: cycles by LLVM. Times as fast with few turns in front, and with 16")
    for (name, case), v in token_times().items():
        print(f"{name:9} {case:>5}", *(f"{x:6.2f}" for x in v))


@unittest.skipIf(ASAN, "a plugin with ASan makes the same code")
class Times(unittest.TestCase):
    """What the credit is for. Every time is measured against the same loop as LLVM makes it, with the libraries in turns; a busy machine gets three attempts."""

    def until(self, tried, right):
        for _ in range(3):
            t = tried()
            wrong = [text for text, ok in right(t) if not ok]
            if not wrong:
                return t
        self.fail("; ".join(wrong))

    def test_dense_and_rare_stops(self):
        """Every second byte stops the search: nothing is lost. One in fifty does: with 8 turns between two visits a clear gain over the loop and over a search that comes once, and
        with 1 about four times as fast where a turn of the loop is dear. Where it is cheap that cannot be: 20 stops in 1000 bytes are 20 calls."""
        mean = lambda t, rate, i: statistics.geometric_mean(v[i] for (_, r), v in t.items() if r == rate)  # noqa: E731

        def right(t):
            yield f"half the bytes stop, mean {mean(t, .5, 2):.2f}", mean(t, .5, 2) >= .98
            for (name, rate), (_, once_, eight, one) in t.items():
                if rate == .5:
                    yield f"{name}, half the bytes stop: {eight:.2f}", eight >= .93
                if rate == .02 and name != "widening":  # its planner asks for no credit
                    yield f"{name}, 2% stop: {eight:.2f} with 8 turns, {once_:.2f} for one visit", eight >= max(1.2, once_ * 1.1)
            dear = [t[name, .02][3] for name in ("automaton", "copying")]
            yield f"automaton and copying, 2% stop, 1 turn: {dear}", max(dear) >= 4 and min(dear) >= 3.6

        t = self.until(lambda: times(40, (.5, .02)), right)
        print(f"50%: {mean(t, .5, 2):.2f} in the mean; 2%: " + ", ".join(f"{n} {v[2]:.2f} and {v[3]:.2f}" for (n, r), v in t.items() if r == .02), end=" ", flush=True)

    def test_short_tokens(self):
        """9 to 15 bytes up to the one that ends the loop, with 16 turns in front: never slower than the loop alone"""
        t = self.until(lambda: token_times(40, ("9-15",)), lambda t: [(f"{n} {c}: {v[2]:.2f}", v[2] >= .99) for (n, c), v in t.items()])
        print(", ".join(f"{n} {v[2]:.2f}" for (n, _), v in t.items()), end=" ", flush=True)

    def test_stateful_stop_density_and_recovery(self):
        """Multi-state parsers: (1) dense 5-50% stops must stay >= 0.99x in the geometric mean (and >= 0.99x at every single density for automaton),
        and (2) a long non-kernel run followed by a long kernel run must still fast-forward strongly (>= 2.5x)."""
        plan = [e for n in ("quoted", "modes", "automaton") for e in entries("run", n, peel=8, **CREDIT, again=1)]
        q_one = [e for e in entries("run", "quoted", peel=8, **CREDIT, again=1) if "3b" in e["tables"][0]][:1]
        libs = [*map(aligned, (plain(), lowered("stateful-dense", plan)[0]))]
        qlibs = [*map(aligned, (plain(), lowered("quoted-one-dense", q_one)[0]))]
        clock, qclock = Clock(libs), Clock(qlibs)
        rates = (.5, .2, .1, .05)

        def measure():
            rng, ratios = random.Random(11), {}
            for name in ("quoted", "modes", "automaton"):
                for r in rates:
                    t = clock(name, [dense(name, 1000, r, rng) for _ in range(TEXTS)], 40)
                    ratios[name, r] = t[0] / t[1]
            t_m = clock("modes", [b"[" + b"a" * 1500 + b"]" + b"b" * 12000] * 32, 40)
            ratios["modes_recovery"] = t_m[0] / t_m[1]
            t_q = qclock("quoted", [b'"' + b"a" * 1500 + b'"' + b"b" * 12000] * 32, 40)
            ratios["quoted_recovery"] = t_q[0] / t_q[1]
            return ratios

        def right(ratios):
            for r in rates:
                yield f"automaton dense {r:.0%}: {ratios['automaton', r]:.2f}", ratios["automaton", r] >= .99
            for name in ("quoted", "modes", "automaton"):
                g = statistics.geometric_mean(ratios[name, r] for r in rates)
                yield f"{name} 5-50% geomean {g:.2f} ({[round(ratios[name, r], 2) for r in rates]})", g >= .99
            all_g = statistics.geometric_mean(ratios[n, r] for n in ("quoted", "modes", "automaton") for r in rates)
            yield f"all stateful 5-50% geomean {all_g:.2f}", all_g >= 1.05
            yield f"modes non-kernel->kernel recovery {ratios['modes_recovery']:.2f}", ratios["modes_recovery"] >= 2.5
            yield f"quoted single-state non-kernel->kernel recovery {ratios['quoted_recovery']:.2f}", ratios["quoted_recovery"] >= 2.5

        ratios = self.until(measure, right)
        summary = ", ".join(f"{n}:{statistics.geometric_mean(ratios[n, r] for r in rates):.2f}x" for n in ("quoted", "modes", "automaton"))
        print(f"5-50% geomean [{summary}], recovery modes={ratios['modes_recovery']:.2f}x quoted={ratios['quoted_recovery']:.2f}x", end=" ", flush=True)


# -- buffers that grow (evis_seq_vec_prefix.cpp) ---------------------------------------------------------------------------------------------

GROWTH_RS = r"""
#[repr(C)] pub struct Buf { cap: usize, at: *mut u8, len: usize }
#[repr(C)] pub struct Ends { at: *mut u8, end: *mut u8, limit: *mut u8 }
pub struct Two { n: u64, a: Vec<u8>, b: Vec<u16> }
extern "C" { fn more(b: *mut Buf); fn wider(e: *mut Ends); fn grow_one(b: *mut Buf); fn look(b: &Buf); fn start(b: *mut Buf); }
macro_rules! fill { ($name:ident, $b:ident, $s:ident, $m:ident, $body:block) => { #[no_mangle] pub unsafe fn $name($b: *mut Buf, $s: &[u8], $m: usize) $body } }
// They grow
#[no_mangle] pub fn g_new(s: &[u8]) -> Vec<u32> { let mut v = Vec::new(); for &x in s { v.push(x as u32 + 1) } v }
#[no_mangle] pub fn g_borrowed(v: &mut Vec<u8>, s: &[u8]) { for &x in s { v.push(x ^ 1) } }
#[no_mangle] pub fn g_slices(v: &mut Vec<u8>, s: &[&[u8]]) { for x in s { v.extend_from_slice(x) } }
#[no_mangle] pub fn g_string(v: &mut String, s: &[u8]) { for &x in s { v.push((x & 127) as char) } }
#[no_mangle] pub fn g_two(t: &mut Two, s: &[u8]) { for &x in s { t.n += 1; if x < 128 { t.a.push(x) } else { t.b.push(x as u16) } } }
fill!(g_own, b, s, _m, { for &x in s { if (*b).len == (*b).cap { more(b) } *(*b).at.add((*b).len) = x; (*b).len += 1 } });
#[no_mangle] pub unsafe fn g_local(s: &[u8]) -> usize { let mut b = Buf { cap: 0, at: 1 as *mut u8, len: 0 }; start(&mut b); for &x in s { if b.cap - b.len < 2 { more(&mut b) } *b.at.add(b.len) = x; *b.at.add(b.len + 1) = !x; b.len += 2 } b.len }
#[no_mangle] pub unsafe fn g_ends(e: *mut Ends, s: &[u8]) { for &x in s { if (*e).end == (*e).limit { wider(e) } *(*e).end = x; (*e).end = (*e).end.add(1) } }
// They do not: one point is missing in each
fill!(n_every, b, s, _m, { for &x in s { grow_one(b); if (*b).len < (*b).cap { *(*b).at.add((*b).len) = x; (*b).len += 1 } } });
fill!(n_limit, b, s, m, { let mut i = 0; for &x in s { if i == m { grow_one(b) } *(*b).at.add(i) = x; i += 1 } });
fill!(n_still, b, s, _m, { for &x in s { if (*b).cap == 64 { grow_one(b) } *(*b).at.add((*b).len) = x; (*b).len += 1 } });
#[no_mangle] pub unsafe fn n_other(b: *mut Buf, c: *mut Buf, s: &[u8]) { for &x in s { if (*b).len == (*b).cap { grow_one(c) } *(*b).at.add((*b).len) = x; (*b).len += 1 } }
fill!(n_looks, b, s, _m, { for &x in s { if (*b).len == (*b).cap { look(&*b) } *(*b).at.add((*b).len) = x; (*b).len += 1 } });
fill!(n_kept, b, s, _m, { let at = (*b).at; for &x in s { if (*b).len == (*b).cap { grow_one(b) } *at.add((*b).len) = x; (*b).len += 1 } });
fill!(n_leaves, b, s, _m, { for &x in s { if (*b).len == (*b).cap { grow_one(b); break } *(*b).at.add((*b).len) = x; (*b).len += 1 } });
"""


@once
def growing(swapped=False):
    """{function: does a buffer grow in it}, and the calls that were seen. Swapped: what grows a buffer is called something else, and everything else has a name that says so"""
    d = seq.folder("growing" + "-swapped" * swapped)
    source = seq.raw(d, "growth", GROWTH_RS)
    if swapped:
        text = source.read_text()
        for a, b in (("grow_one", "tidy_up"), ("do_reserve_and_handle", "do_something_and_say_so"), ("finish_grow", "finish_what"), ("@more", "@note_it"), ("@wider", "@close_it"), ("@tidy_up(", "@grow_one("), ("@look(", "@finish_grow(")):
            # In a mangled name a number says how long the next part is, but nobody reads it
            text = text.replace(a, b)
        source.write_text(text)
    log = d / "vec.jsonl"
    log.unlink(missing_ok=True)
    seq.opt(source, d / "out.ll", "default<O3>", env={"E1_SURVEY_VEC": log})
    grows, calls = dict.fromkeys(re.findall(r"pub (?:unsafe )?fn (\w+)", GROWTH_RS) + re.findall(r"^fill!\((\w+)", GROWTH_RS, re.M), False), set()
    for row in map(json.loads, log.read_text().splitlines()):
        if row["function"] in grows:
            grows[row["function"]] |= row["growth"]
            calls |= {c for c in row["calls"] if row["growth"]}
    return grows, calls


class Grown(unittest.TestCase):
    def test_the_form_decides(self):
        grows, calls = growing()
        self.assertEqual(grows, {k: k.startswith("g_") for k in grows})
        self.assertEqual(len(grows), 15)
        self.assertLessEqual({"more", "wider"}, calls)
        self.assertNotIn("grow_one", calls)  # the function of this name that does not grow anything

    def test_no_name_decides(self):
        grows, calls = growing(True)
        self.assertEqual(grows, growing()[0])
        self.assertLessEqual({"note_it", "close_it"}, calls)
        self.assertFalse([c for c in calls if re.search("grow_one|finish_grow|do_reserve", c)], calls)


# -- main -------------------------------------------------------------------------------------------------------------------------------------------

if __name__ == "__main__":
    if "--times" in sys.argv:
        show_times()
    elif "--digests" in sys.argv:
        print(json.dumps(digests(), indent=4))
    else:
        unittest.main(verbosity=2)
