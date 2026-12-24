#!/usr/bin/env python3
"""The seven holes that audit 2 found in the lowering of Engine A, and three things that only could have gone wrong: H1b.

    /home/micah/work/pare-ood/pare_slot.py --slots 4 -- python3 -B tools/test_evis_h1_soundness.py [Class ...]

    Assembly    P0-1   the load that LLVM IR does not have stays behind the stores in front of it
    Ahead       P0-2   a turn looks at a byte that only a later turn reads for certain: the last turns stay with the loop
    Fences      P0-3   a part of what is read in front of the loop, and several such pieces together, are read only when the loop may read them
    Pages       P0-4   data ends the loop, and a block begins in a page that no turn has touched
    Frozen      P0-9   what the program freezes is frozen in the block. A shift that may have no value is no number that a freeze could keep
    Convention  P0-10b the copy kernels are functions of the System V convention in sections of ELF
    Chosen      P0-11  `select c, x, false` does not look at x if c is false
    Hardened    P1-4, P1-5   a sum of many parts has no small upper bound; a processor without FMA

Every witness goes through two libraries: the one of the commit that H1 began with, `test_evis_h1_ir_parity.before`, where the hole has to show, and the one of this checkout, where it must
not. Where a plan comes from the planner, that refuses some of these loops anyway. So the plans are written by hand: entries say "none, this is a test of the plugin".
"""
import collections
import functools
import json
import re
import shutil
import signal
import subprocess
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import test_evis_h1_ir_parity as parity  # noqa: E402  both libraries, and what they make of a module
import test_evis_vec_coldexit as coldexit  # noqa: E402  how blocks are counted
import test_evis_vec_dynout as dynout  # noqa: E402
import test_evis_vec_plugin as T  # noqa: E402
from pare_opt_x86_ext import kernels, planner, proofs, turns  # noqa: E402
from pare_x86_core import solver  # noqa: E402

once = functools.lru_cache(None)
HEAD = 'target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"\ntarget triple = "x86_64-unknown-linux-gnu"\n'
TAIL = 'declare i8 @llvm.usub.sat.i8(i8, i8)\ndeclare float @llvm.fma.f32(float, float, float)\nattributes #0 = { nounwind "target-cpu"="x86-64-v3" }\nattributes #1 = { nounwind "target-features"="+avx2,+bmi,+bmi2" }\n'


# -- the loops ----------------------------------------------------------------------------------------------------------------

def rotated(name, args, body, back="loop", more="", attributes="#0"):
    """for i in 0..n, asked before the first turn. `body` ends in the block `back`, where i goes up"""
    return f"""define void @{name}({args}, i64 noundef %n) {attributes} {{
entry:
  %some = icmp ne i64 %n, 0
  br i1 %some, label %loop, label %end
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %{back} ]
  %next = add nuw i64 %i, 1
{body}
  %more = icmp ne i64 %next, %n
  br i1 %more, label %loop, label %end
{more}end:
  ret void
}}
"""


SRC_DST = "ptr noalias noundef %src, ptr noalias noundef %dst"


def at(name, base, off, ty="i8", index="%i"):
    """An address `off` bytes behind element i"""
    return f"  %{name}.i = getelementptr inbounds {ty}, ptr {base}, i64 {index}\n  %{name} = getelementptr inbounds i8, ptr %{name}.i, i64 {off}\n"


def header(name, args, body, back="body"):
    """for i in 0..n, asked at the head of each turn: the way into the loop is open for n = 0 too"""
    return f"""define void @{name}({args}, i64 noundef %n) #0 {{
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %{back} ]
  %more = icmp ult i64 %i, %n
  br i1 %more, label %body, label %end
body:
{body}
  %next = add nuw i64 %i, 1
  br label %loop
end:
  ret void
}}
"""


def ahead(name, by, down=False):
    """x = src[i]; y = x ? src[i + by] : 0; dst[i] = x + y. `down`: the same from the end of the array to its beginning"""
    index = "%k" if down else "%i"
    return header(name, SRC_DST, ("  %k = sub i64 0, %i\n" if down else "") + at("p", "%src", 0, index=index) + f"""  %x = load i8, ptr %p, align 1
  %none = icmp eq i8 %x, 0
  br i1 %none, label %join, label %look
look:
{at("q", "%src", -by if down else by, index=index)}  %y = load i8, ptr %q, align 1
  br label %join
join:
  %z = phi i8 [ 0, %body ], [ %y, %look ]
  %v = add i8 %x, %z
{at("to", "%dst", 0)}  store i8 %v, ptr %to, align 1""", "join")


# dst[i] = *p >> 8 for a p that is only there if n > 0
PART = header("part", "ptr noundef %p, ptr noalias noundef %dst", "  %word = load i32, ptr %p, align 1\n  %high = lshr i32 %word, 8\n  %v = trunc i32 %high to i8\n" + at("to", "%dst", 0) + "  store i8 %v, ptr %to, align 1")
# lo = p[0]; if m == 0 break; hi = p[1]; dst[2 i] = lo; dst[2 i + 1] = hi. That is one number of 16 bits for the block
MERGED = header("merged", "ptr noundef %p, ptr noalias noundef %dst, i64 noundef %m", f"""  %lo = load i8, ptr %p, align 1
  %stay = icmp ne i64 %m, 0
  br i1 %stay, label %second, label %end
second:
  %q = getelementptr inbounds i8, ptr %p, i64 1
  %hi = load i8, ptr %q, align 1
{at("to", "%dst", 0, "i16")}  store i8 %lo, ptr %to, align 1
{at("top", "%dst", 1, "i16")}  store i8 %hi, ptr %top, align 1""", "second")


def stopped(name, first, then):
    """b = src[i + first]; if b == 0 break; dst[i] = src[i + then] + b"""
    return rotated(name, SRC_DST, at("p", "%src", first) + f"""  %b = load i8, ptr %p, align 1
  %stop = icmp eq i8 %b, 0
  br i1 %stop, label %end, label %go
go:
{at("q", "%src", then)}  %x = load i8, ptr %q, align 1
  %v = add i8 %x, %b
{at("to", "%dst", 0)}  store i8 %v, ptr %to, align 1""", "go")


def element(name, body, w=8, more=""):
    """dst[i] = %v, made of %x = src[i] of w bits"""
    return rotated(name, SRC_DST + more, at("p", "%src", 0, f"i{w}") + f"  %x = load i{w}, ptr %p, align 1\n{body}\n" + at("to", "%dst", 0, f"i{w}") + f"  store i{w} %v, ptr %to, align 1")


CLAMPED = "  %f = freeze i8 %x\n  %v = call i8 @llvm.usub.sat.i8(i8 %f, i8 9)"
FROZEN = {
    "clamped": element("clamped", CLAMPED),  # one load for all lanes
    "pairs": rotated("pairs", SRC_DST, at("p", "%src", 0, "[2 x i8]") + "  %x = load i8, ptr %p, align 1\n  %q = getelementptr inbounds i8, ptr %p, i64 1\n  %y = load i8, ptr %q, align 1\n  %f = freeze i8 %x\n"
                     "  %v = xor i8 %f, %y\n" + at("to", "%dst", 0) + "  store i8 %v, ptr %to, align 1"),  # frames
    "far": rotated("far", SRC_DST, at("p", "%src", 0, "[10 x i32]") + "  %x = load i32, ptr %p, align 1\n  %f = freeze i32 %x\n  %v = add i32 %f, 7\n" + at("to", "%dst", 0, "i32") + "  store i32 %v, ptr %to, align 1"),  # vpgatherdd
    "farther": rotated("farther", SRC_DST, at("p", "%src", 0, "[40 x i8]") + "  %x = load i8, ptr %p, align 1\n  %f = freeze i8 %x\n  %v = add i8 %f, 7\n" + at("to", "%dst", 0) + "  store i8 %v, ptr %to, align 1"),  # one by one
    "looked": element("looked", "  %f = freeze i8 %x\n  %j = and i8 %f, 31\n  %k = zext nneg i8 %j to i64\n  %e = getelementptr inbounds i8, ptr %table, i64 %k\n  %v = load i8, ptr %e, align 1", more=", ptr noalias noundef dereferenceable(32) %table"),
}
SUMMED = f"""define i32 @summed(ptr noalias noundef %src, i64 noundef %n) #0 {{
entry:
  %some = icmp ne i64 %n, 0
  br i1 %some, label %loop, label %end
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %acc = phi i32 [ 0, %entry ], [ %now, %loop ]
{at("p", "%src", 0, "i32")}  %x = load i32, ptr %p, align 1
  %f = freeze i32 %x
  %now = add i32 %acc, %f
  %next = add nuw i64 %i, 1
  %more = icmp ne i64 %next, %n
  br i1 %more, label %loop, label %end
end:
  %r = phi i32 [ 0, %entry ], [ %now, %loop ]
  ret i32 %r
}}
"""
SHIFT = "  %s = lshr i32 %x, {by}\n  %f = freeze i32 %s\n"
SHIFTED = {  # the amount is a value from outside: any number of bits
    "lanes": element("shifted", SHIFT.format(by="%by") + "  %v = add i32 %f, 1", 32, ", i32 noundef %by"),
    "reduce": SUMMED.replace("summed", "shifted_sum").replace("i64 noundef %n", "i64 noundef %n, i32 noundef %by").replace("  %f = freeze i32 %x\n", SHIFT.format(by="%by")),
    "coldexit": coldexit.filled("shifted_checked", coldexit.TWO + ", i8 noundef %k, i8 noundef %by", coldexit.load("x", 8, "%s") + "  %s8 = lshr i8 %x, %by\n  %f = freeze i8 %s8\n  %y = add i8 %f, %k\n  %c = icmp ult i8 %y, %f\n"
                                + coldexit.leave("%c", "bad", 3) + coldexit.store("%y", 8, "%d")),
}
SMALL = {"lanes": element("masked", "  %few = and i32 %by, 31\n" + SHIFT.format(by="%few") + "  %v = add i32 %f, 1", 32, ", i32 noundef %by")}
# y = t[i]; fine = y < 32; dst[i] = fine ? (src[i] >> y) & 1 : false
CHOSEN = rotated("chosen", SRC_DST + ", ptr noalias noundef %t", at("p", "%src", 0, "i32") + "  %x = load i32, ptr %p, align 1\n" + at("q", "%t", 0, "i32") + "  %y = load i32, ptr %q, align 1\n"
                 "  %fine = icmp ult i32 %y, 32\n  %s = lshr i32 %x, %y\n  %odd = trunc i32 %s to i1\n  %both = select i1 %fine, i1 %odd, i1 false\n  %v = zext i1 %both to i32\n" + at("to", "%dst", 0, "i32") + "  store i32 %v, ptr %to, align 1")
# x = src[i]; if fma(x, a, b) < 0 break; dst[i] = x
FUSED = rotated("fused", SRC_DST + ", float noundef %a, float noundef %b", at("p", "%src", 0, "float") + "  %x = load float, ptr %p, align 1\n  %y = call float @llvm.fma.f32(float %x, float %a, float %b)\n"
                "  %stop = fcmp olt float %y, 0.0\n  br i1 %stop, label %end, label %go\ngo:\n" + at("to", "%dst", 0, "float") + "  store float %x, ptr %to, align 1", "go", attributes="#1")


def many():
    """dst[i] = table[the sum of k * src[i + j]], in 8 bits. All the products together are 2^24 + 254 at most, and the table has 255 entries"""
    factors = [255] * 257 + [259 - 255, 255]
    factors[-2] = 65794 - 255 * 258
    lines, total = [], "0"
    for j, k in enumerate(factors):
        lines.append(f"  %p{j} = getelementptr inbounds i8, ptr %p, i64 {j}\n  %x{j} = load i8, ptr %p{j}, align 1\n  %m{j} = mul i8 %x{j}, {k - 256 if k > 127 else k}\n  %t{j} = add i8 {total}, %m{j}\n")
        total = f"%t{j}"
    body = at("p", "%src", 0) + "".join(lines) + f"  %k = zext i8 {total} to i64\n  %e = getelementptr inbounds i8, ptr @some, i64 %k\n  %v = load i8, ptr %e, align 1\n" + at("to", "%dst", 0) + "  store i8 %v, ptr %to, align 1"
    return "@some = internal constant [255 x i8] c\"" + "\\07" * 255 + "\"\n" + rotated("many", SRC_DST, body)


COPY = (T.IR % {"name": "copy_bytes", "attributes": "#0"}).replace('target triple = "x86_64-unknown-linux-gnu"\n', "")
WINDOWS = ("x86_64-pc-windows-msvc", "x86_64-pc-windows-elf")


AHEAD = {**{f"ahead{d}": ahead(f"ahead{d}", d) for d in (1, 2, 3)}, "behind": ahead("behind", 1, down=True)}


def witnesses():
    """name -> the text of a module. `test_evis_h1_ir_parity.py` compares what the two libraries make of all of them"""
    out = {
        "h1_ahead": HEAD + "".join(AHEAD.values()) + TAIL,
        "h1_fences": HEAD + PART + MERGED + TAIL,
        "h1_pages": HEAD + stopped("early", 1, 0) + stopped("eighth", 8, 0) + stopped("stops", 0, 1) + stopped("both_ends", 0, 0) + TAIL,
        "h1_frozen": HEAD + "".join(FROZEN.values()) + SUMMED + TAIL,
        "h1_shifts": coldexit.module(SHIFTED["coldexit"]).replace("attributes #0 =", SHIFTED["lanes"] + SHIFTED["reduce"] + SMALL["lanes"] + "attributes #0 ="),
        "h1_chosen": HEAD + CHOSEN + TAIL,
        "h1_hardened": HEAD + FUSED + many() + TAIL,
        "h1_linux": HEAD + COPY + TAIL,
    }
    for triple in WINDOWS:
        out[f"h1_windows_{triple.split('-')[-1]}"] = HEAD.replace("x86_64-unknown-linux-gnu", triple) + COPY + TAIL
        out[f"h1_records_{triple.split('-')[-1]}"] = dynout.module(*dynout.copies().values()).replace("x86_64-unknown-linux-gnu", triple)
    return out


# -- running them ---------------------------------------------------------------------------------------------------------------

DRIVER = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
typedef uint8_t u8;
typedef uint64_t u64;
#define ROOM 8192
static u8 *low, *high, dst[ROOM];                 /* what may be read is [low, high), and on both sides of it nothing is */
#define WITNESS(result, name, ...) extern __attribute__((weak)) result name(__VA_ARGS__)
WITNESS(void, ahead1, u8 *, u8 *, u64); WITNESS(void, ahead2, u8 *, u8 *, u64); WITNESS(void, ahead3, u8 *, u8 *, u64); WITNESS(void, behind, u8 *, u8 *, u64);
WITNESS(void, part, u8 *, u8 *, u64); WITNESS(void, merged, u8 *, u8 *, u64, u64);
WITNESS(void, early, u8 *, u8 *, u64); WITNESS(void, eighth, u8 *, u8 *, u64); WITNESS(void, stops, u8 *, u8 *, u64); WITNESS(void, both_ends, u8 *, u8 *, u64);
extern __attribute__((weak)) u64 blocks;
static u8 some(u64 i) { return (u8)(i * 37 + 11) | 1; }

/* one line for each case: its text, and all that was written */
static void run(const char *text) {
  char name[32];
  u64 n = 0, m = 0;
  sscanf(text, "%31[^:]:%lu:%lu", name, &n, &m);
  memset(dst, 0xA5, ROOM);
  for (u64 i = 0; low + i < high; ++i)
    low[i] = some(i);
  if (&blocks)
    blocks = 0;
  if (!strncmp(name, "ahead", 5)) {               /* the last turns do not look ahead, and there is nothing to be seen */
    u64 by = name[5] - '0';
    u8 *src = high - n;
    for (u64 i = n > by ? n - by : 0; i < n; ++i)
      src[i] = 0;
    (by == 1 ? ahead1 : by == 2 ? ahead2 : ahead3)(src, dst, n);
  } else if (!strcmp(name, "behind")) {
    low[0] = 0;
    behind(low + n - 1, dst, n);
  } else if (!strcmp(name, "part")) {
    part(n ? high - 4 : 0, dst, n);
  } else if (!strcmp(name, "merged")) {
    merged(high - (m ? 2 : 1), dst, m, n);
  } else {                                        /* m: where the byte is that ends the loop */
    int k = !strcmp(name, "early") ? 1 : !strcmp(name, "eighth") ? 8 : 0;
    void (*f)(u8 *, u8 *, u64) = k == 1 ? early : k == 8 ? eighth : !strcmp(name, "stops") ? stops : both_ends;
    u8 *src = k ? low - k : high - 1 - m;         /* the first byte that a turn asks about is the first one of a page; or the last one is the last one of a page */
    src[k + m] = 0;
    f(src, dst, n);
  }
  u64 hash = 14695981039346656037u;
  for (u64 i = 0; i < ROOM; ++i)
    hash = (hash ^ dst[i]) * 1099511628211u;
  printf("%s %016lx %lu\n", text, hash, &blocks ? blocks : 0);
  fflush(stdout);
}

int main(int count, char **args) {
  struct rlimit none = {0, 0};
  setrlimit(RLIMIT_CORE, &none);
  u8 *p = mmap(0, 4 * 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  low = p + 4096, high = low + 2 * 4096;
  if (mprotect(p, 4096, PROT_NONE) || mprotect(high, 4096, PROT_NONE))
    return 9;
  for (int i = 1; i < count; ++i)
    run(args[i]);
  return 0;
}
"""


@once
def program(which, name, mode, lanes):
    """The driver with the module as LLVM alone has it ("plain"), or as one of the two libraries leaves it"""
    d = parity.folder("run", which, name, mode, str(lanes))
    text = parity.module(name)[0].read_text() if which == "plain" else coldexit.counted(parity.lowered(which, name, mode, lanes)[0])
    (d / "x.ll").write_text(text)
    # -O0 does what the IR says, in that order. Else a load whose value is only used later may be moved there, and an unconditional one in front of the loop is not to be seen.
    T.llvm("llc", "-O0" if name == "h1_fences" else "-O3", "-relocation-model=pic", "-filetype=obj", d / "x.ll", "-o", d / "x.o")
    (d / "driver.c").write_text(DRIVER)
    T.run(["gcc", "-O1", d / "driver.c", d / "x.o", "-o", d / "x"])
    return d / "x"


def outcome(which, name, cases, lanes=0):
    """({case: what it wrote}, {case: blocks}, what the program ended with)"""
    r = subprocess.run([program(which, name, "lanes", lanes), *cases], capture_output=True, text=True, timeout=120)
    rows = [line.split() for line in r.stdout.splitlines()]
    return {a: b for a, b, _ in rows}, {a: int(c) for a, _, c in rows}, r.returncode


WIDTHS = (4, 8, 16, 32)


class Witness(unittest.TestCase):
    def said(self, which, name, mode="lanes", lanes=16):
        """{function: (action, why)}"""
        got = parity.lowered(which, name, mode, lanes)
        return {f: rows[0][1:] for f, rows in got[1].items()} if got else {}

    def body(self, which, name, function, mode="lanes", lanes=16):
        """What became of a function, with the functions that its blocks went to"""
        text = parity.lowered(which, name, mode, lanes)[0]
        return "\n".join(x[0] for x in re.finditer(rf"^define [^\n]*@{re.escape(function)}(?:\.[\w.]+)?\(.*?^}}", text, re.M | re.S))

    def same(self, name, cases, lanes, ends=None):
        """The new library gives what LLVM alone gives, for all of these. The old one is killed by each of `ends`. Gives the blocks of the new one"""
        plain, _, code = outcome("plain", name, cases)
        self.assertEqual((code, len(plain)), (0, len(cases)))
        now, blocks, code = outcome("now", name, cases, lanes)
        self.assertEqual(code, 0, f"the new library: {cases[len(now)] if len(now) < len(cases) else ''}")
        self.assertEqual(plain, now)
        for case in cases if ends is None else ends:
            self.assertEqual(outcome("before", name, [case], lanes)[2], -signal.SIGSEGV, f"{case} is no witness")
        return blocks


# -- P0-1 -------------------------------------------------------------------------------------------------------------------------

class Assembly(Witness):
    def call(self, which, lanes):
        """The instruction, as this library writes it, in a function behind a store"""
        text = parity.lowered(which, "h1_pages", "lanes", lanes)[0]
        line, group = re.search(r"= (call <\d+ x i8> asm [^\n]*?\)) #(\d+)", self.body(which, "h1_pages", "stops", lanes=lanes)).groups()
        line = re.sub(r"%[\w.]+\)$", "%p)", line)
        kind = re.search(r"<\d+ x i8>", line)[0]
        attributes = re.search(rf"^attributes #{group} = [^\n]*", text, re.M)[0].replace(f"#{group}", "#1")
        path = parity.folder("asm", which, str(lanes)) / "x.ll"
        path.write_text(HEAD + f"define {kind} @f(ptr %p, ptr %q, i8 %v) #0 {{\n  store i8 %v, ptr %q, align 1\n  %r = {line} #1\n  ret {kind} %r\n}}\nattributes #0 = {{ \"target-cpu\"=\"znver4\" }}\n{attributes}\n")
        return path

    def test_it_stays_behind_a_store(self):
        for lanes in (16, 32):
            for which in ("before", "now"):
                with self.subTest(which, lanes=lanes):
                    path = self.call(which, lanes)
                    machine = T.llvm("llc", "-O3", "-mcpu=znver4", "-stop-after=finalize-isel", path, "-o", "-").stdout
                    said = re.search(r"INLINEASM &\"[^\"]*\", ([^$\n]*?)(?:, \d+|\$)", machine)[1]
                    code = T.llvm("llc", "-O3", "-mcpu=znver4", path, "-o", "-").stdout
                    order = re.findall(r"^\s+(vmovdqu|movb)\b", code, re.M)
                    self.assertEqual(sorted(order), ["movb", "vmovdqu"])
                    marks = [x for x in ("sideeffect", "mayload", "maystore") if x in said]
                    if which == "now":
                        self.assertEqual((order, marks), (["movb", "vmovdqu"], ["sideeffect", "mayload", "maystore"]))
                    else:
                        self.assertEqual((order, marks), (["vmovdqu", "movb"], []), "the old library was right?")


# -- P0-2 -------------------------------------------------------------------------------------------------------------------------

class Ahead(Witness):
    def test_the_last_turns(self):
        """The array ends in front of a page that is not there, or begins behind one"""
        for lanes in WIDTHS:
            for name in AHEAD:
                with self.subTest(name, lanes=lanes):
                    by = int(name[5]) if name != "behind" else 1
                    cases = [f"{name}:{n}" for n in (*range(3 * lanes + 5), 200, 257)]
                    blocks = self.same("h1_ahead", cases, lanes, [f"{name}:{lanes}", f"{name}:{2 * lanes}"])
                    self.assertEqual({n: blocks[f"{name}:{n}"] for n in (lanes, lanes + by - 1, lanes + by, 2 * lanes + by)}, {lanes: 0, lanes + by - 1: 0, lanes + by: 1, 2 * lanes + by: 2})

    def test_what_the_turn_says(self):
        found = {}
        for which in ("before", "now"):
            for _, x, *_ in parity.turns(which, "h1_ahead"):
                found.setdefault(x["function"], []).append(x["about"].get("lookahead"))
        self.assertEqual(found, {"ahead1": [None, 1], "ahead2": [None, 2], "ahead3": [None, 3], "behind": [None, 1]})

    def test_the_planner(self):
        """It proves the new turns from end to end, and does not take one that says nothing"""
        source = parity.module("h1_ahead")[0].read_text()
        folders = {which: coldexit.look(f"ahead.{which}", source, plugin=T.evis()) for which in ("now",)}
        entries, _, rows = planner.make(*folders["now"], T.JOBS, force=16)
        self.assertEqual({r["function"]: r["why"] for r in rows}, dict.fromkeys(AHEAD, ""))
        self.assertEqual({e["function"] for e in entries}, set(AHEAD))
        contracts, survey = folders["now"]
        for found, x, turn, _, enter, _ in planner.gather(contracts, survey):
            with self.subTest(x["function"]):
                d = json.loads(turn["text"])
                by = d.pop("lookahead")
                facts, why = planner.check(found[0], {k: v for k, v in x["about"].items() if k != "lookahead"}, json.dumps(d))
                self.assertEqual((facts, why), (None, "the fast loop looks at a byte that the loop may not read"))
                # One turn less than it has to be, and one more than the plugin leaves alone.
                spec = turn["lanes"]
                for wrong in {by - 1, by + 1} - {0, 4}:
                    with self.assertRaises(solver.Reject):
                        list(proofs.entrance_queries(turns.Turn(json.dumps({**d, "lookahead": wrong})), spec, enter[spec["name"]], True))
                blind = re.sub(r"call i64 @llvm\.usub\.sat\.i64\(i64 (%\w+), i64 \d+\)", r"add i64 \1, 0", enter[spec["name"]])
                self.assertNotEqual(blind, enter[spec["name"]])
                with self.assertRaises(solver.Reject):
                    list(proofs.entrance_queries(turns.Turn(turn["text"]), spec, blind, True))


# -- P0-3 -------------------------------------------------------------------------------------------------------------------------

class Fences(Witness):
    def test_a_part_and_several_together(self):
        for lanes in WIDTHS:
            with self.subTest("part", lanes=lanes):
                blocks = self.same("h1_fences", [f"part:{n}" for n in (0, 1, lanes - 1, lanes, lanes + 1, 3 * lanes, 200)], lanes, ["part:0"])
                self.assertEqual((blocks["part:0"], blocks[f"part:{3 * lanes}"]), (0, 3))
            with self.subTest("merged", lanes=lanes):
                cases = [f"merged:{n}:{m}" for n in (0, 1, lanes, 2 * lanes + 1, 100) for m in (0, 1)]
                blocks = self.same("h1_fences", cases, lanes, ["merged:100:0", f"merged:{lanes}:0"])
                self.assertEqual((blocks["merged:100:0"], blocks["merged:100:1"]), (0, 100 // lanes))


# -- P0-4 -------------------------------------------------------------------------------------------------------------------------

LOW = "data can end the loop before it reads the lowest byte of a block"


class Pages(Witness):
    def test_a_byte_in_front_of_what_is_certain(self):
        """The first turn reads the first byte of a page and stops. The block begins with the page in front of it, which is not there"""
        for lanes in (16, 32):
            for name in ("early", "eighth"):
                with self.subTest(name, lanes=lanes):
                    self.assertEqual(self.said("before", "h1_pages", lanes=lanes)[name], ("lowered", ""))
                    self.assertEqual(self.said("now", "h1_pages", lanes=lanes)[name], ("skipped", LOW))
                    self.same("h1_pages", [f"{name}:{n}:0" for n in (1, lanes + 1, 100)], lanes, [f"{name}:{lanes + 1}:0", f"{name}:100:0"])

    def test_the_planner_has_never_taken_them(self):
        found = {x["function"]: planner.check(c[0], x["about"], turn["text"])[1] for c, x, turn, *_ in planner.gather(*coldexit.look("pages", parity.module("h1_pages")[0].read_text()))}
        no = "the fast loop looks at a byte that the loop may not read"
        self.assertEqual(found, {"early": no, "eighth": no, "stops": None, "both_ends": None})

    def test_the_others_go_on(self):
        """Every distance from the end of a page to the byte that ends the loop"""
        for lanes in (16, 32):
            for name in ("stops", "both_ends"):
                with self.subTest(name, lanes=lanes):
                    self.assertEqual(self.said("now", "h1_pages", lanes=lanes)[name], ("lowered", ""))
                    blocks = self.same("h1_pages", [f"{name}:{n}:{m}" for m in (*range(3 * lanes), 1000, 4090, 4097, 5000) for n in (m, m + 1, 6000)], lanes, [])
                    self.assertGreater(max(blocks.values()), 4096 // lanes - 3)  # a block that needs the first byte of the next page ends it

    def test_the_claim(self):
        """`page` says so for the bytes in front as well. With a block that begins farther away than the solvers are told it is a question that has an answer"""
        found = {x["function"]: turn for _, x, turn, *_ in planner.gather(*coldexit.look("claims", parity.module("h1_pages")[0].read_text()))}
        for name in ("stops", "both_ends"):
            turn, spec = turns.Turn(found[name]["text"]), next(b for b in found[name]["blocks"] if isinstance(b, dict) and b["lanes"] == 16)
            some = dict(proofs.page_queries(turn, spec))
            self.assertLessEqual({"same page", "in front", "one page back", "in front, one page back"}, set(some))
            self.assertTrue(solver.conclude("page", lambda: list(some.items()), {}, budget_ms=30000).verified)  # noqa: B023
        turn, spec = turns.Turn(found["early"]["text"]), next(b for b in found["early"]["blocks"] if isinstance(b, dict) and b["lanes"] == 16)
        self.assertEqual((spec["low"], turn.d["paged"][1]), (0, 1))  # the claim takes `low` for a byte that is read for certain, and `planner.readable` has just said no
        with self.assertRaises(solver.Reject):
            list(proofs.page_queries(turn, {**spec, "low": spec["low"] - 1}))


# -- P0-9 -------------------------------------------------------------------------------------------------------------------------

def unfrozen(new, old):
    """The loads of the new code, lanes that are gathered among them, that somebody uses who is not a `freeze`. Lanes may be put together first. What the program had itself has a name"""
    names = set(re.findall(r"^  (%[\w.]+) = load ", old, re.M))
    out = []
    for f in re.split(r"^(?=define )", new, flags=re.M):
        def users(v):
            return [line for line in f.splitlines() if re.search(re.escape(v) + r"(?![\w.])", line) and not line.startswith(f"  {v} = ")]

        def good(v):
            uses = users(v)
            while len(uses) == 1 and (m := re.match(r"  (%[\w.]+) = (?:insertelement |bitcast .* to <\d+ x float>$|(?:tail )?call .* @llvm\.arithmetic\.fence\.|shufflevector .* poison, )", uses[0])):
                uses = users(m[1])
            return len(uses) == 1 and " = freeze " in uses[0]
        out += [(v, users(v)[:2]) for v in re.findall(r"^  (%[\w.]+) = (?:load |(?:tail )?call [^\n]*@llvm\.(?:x86\.avx2\.gather|masked\.load))", f, re.M) if v not in names and not good(v)]
    return out


NO_VALUE = "a freeze of a shift that may have no value"


class Frozen(Witness):
    def test_every_load(self):
        for mode, names in (("lanes", FROZEN), ("reduce", ["summed"])):
            for name in names:
                old = re.search(rf"^define [^\n]*@{name}\(.*?^}}", parity.module("h1_frozen")[0].read_text(), re.M | re.S)[0]
                lanes = [w for w in WIDTHS if self.said("now", "h1_frozen", mode, w).get(name, ("",))[0] == "lowered"]
                with self.subTest(name):
                    found = {which: [unfrozen(self.body(which, "h1_frozen", name, mode, w), old) for w in lanes] for which in ("before", "now")}
                    self.assertTrue(any(found["before"]), "the old library was right?")
                    self.assertEqual(found["now"], [[] for _ in lanes])
                    self.assertGreater(len(lanes), 1)

    def test_lanes_that_are_loaded_one_by_one(self):
        """They are still put in their places straight from memory, after all that a real build does to the code: a `freeze` on the way there would cost twice the work"""
        asm = {}
        for which in ("before", "now"):
            ll, bc = T.WORK / f"lanes.{which}.ll", T.WORK / f"lanes.{which}.bc"
            ll.write_text(parity.lowered(which, "h1_frozen", "lanes", 16)[0])
            T.llvm("opt", "-passes=default<O3>", ll, "-o", bc)
            text = T.llvm("llc", "-O3", bc, "-o", "-").stdout
            asm[which] = re.search(r"^farther:.*?^\.Lfunc_end", text, re.M | re.S)[0]
        places = {which: (len(re.findall(r"\tvpinsr[bw]\t[^\n]*\(%r", x)), len(re.findall(r"\tvpinsr[bw]\t\$\d+, %[er]", x))) for which, x in asm.items()}
        self.assertEqual(places["now"], places["before"])
        self.assertGreater(places["now"][0], 10)

    def test_a_table_is_frozen_once(self):
        """Each row is combined with the one behind it. If both got a number of their own for an entry that was never written, the entries behind it would come out wrong"""
        rows = {}
        for which in ("before", "now"):
            text = self.body(which, "h1_frozen", "looked")
            rows[which] = max(collections.Counter(re.findall(r"= freeze <16 x i8> (%[\w.]+)", text)).values())
        self.assertEqual(rows, {"before": 2, "now": 1})

    def test_a_shift_that_may_have_no_value(self):
        for mode, name, lanes in (("lanes", "shifted", 16), ("reduce", "shifted_sum", 8), ("coldexit", "shifted_checked", 8)):
            with self.subTest(mode):
                folder = next(k for k, v in parity.MODES.items() if v == mode)
                why = {which: [x.get("why") for file, text in parity.surveyed(which, "h1_shifts").items() if file.endswith(".json") and str(Path(file).parent) == folder
                               for x in json.loads(text)["loops"] if x["function"] == name] for which in ("before", "now")}
                self.assertEqual(self.said("before", "h1_shifts", mode, lanes)[name], ("lowered", ""))
                self.assertEqual(why, {"before": [None], "now": [NO_VALUE]})
        self.assertEqual(self.said("now", "h1_shifts")["masked"], ("lowered", ""))


# -- P0-10b ------------------------------------------------------------------------------------------------------------------------

class Convention(Witness):
    def test_windows(self):
        self.assertEqual({which: self.said(which, "h1_linux", lanes=0) for which in ("before", "now")}, dict.fromkeys(("before", "now"), {"copy_bytes": ("lowered", "")}))
        for triple in WINDOWS:
            name = f"h1_windows_{triple.split('-')[-1]}"
            with self.subTest(triple):
                self.assertEqual(self.said("before", name, lanes=0), {"copy_bytes": ("lowered", "")})
                self.assertIn("comdat", parity.lowered("before", name, "lanes", 0)[0])
                self.assertEqual(self.said("now", name, lanes=0), {"copy_bytes": ("skipped", "not an ELF target of the System V convention")})
                self.assertEqual(parity.module_text(parity.lowered("now", name, "lanes", 0)[0]), parity.module_text(T.llvm("opt", "-passes=verify", "-S", parity.module(name)[0], "-o", "-").stdout))

    def test_records(self):
        for triple in WINDOWS:
            name = f"h1_records_{triple.split('-')[-1]}"
            with self.subTest(triple):
                now = self.said("now", name, "dynout", 0)
                self.assertGreater(len(now), 0)
                self.assertEqual(set(now.values()), {("skipped", "not an ELF target")})
                self.assertIn("lowered" if triple.endswith("elf") else "skipped", {a for a, _ in self.said("before", name, "dynout", 0).values()})


# -- P0-11 -------------------------------------------------------------------------------------------------------------------------

class Chosen(Witness):
    def test_a_choice_stays_one(self):
        """The program does not look at src[i] >> 200. `and` does, and has no value then"""
        seen = {}
        for which in ("before", "now"):
            (_, x, *_), = [y for y in parity.turns(which, "h1_chosen") if y[0] == "lanes"]
            ops = collections.Counter(n["op"] for n in x["about"]["nodes"] if n["w"] == 1)
            text = self.body(which, "h1_chosen", "chosen", lanes=8)
            self.assertEqual(self.said(which, "h1_chosen", lanes=8)["chosen"], ("lowered", ""))
            seen[which] = ops["and"], ops["select"], len(re.findall(r"= and <8 x i1>", text)), len(re.findall(r"= select <8 x i1> %\d+, <8 x i1>", text))
        self.assertEqual(seen, {"before": (1, 0, 1, 0), "now": (0, 1, 0, 1)})


# -- P1 ----------------------------------------------------------------------------------------------------------------------------

class Hardened(Witness):
    def test_a_test_that_is_fused(self):
        """P1-5: only the way out has an FMA, and the processor has AVX2 without it"""
        self.assertEqual({which: self.said(which, "h1_hardened")["fused"] for which in ("before", "now")}, {"before": ("lowered", ""), "now": ("skipped", "the processor lacks AVX2 or FMA")})

    def test_a_sum_of_many_parts(self):
        """P1-4: 259 products are 2^24 + 254 at most, and in 24 bits that is 254. So an index of 8 bits seemed to stay inside of a table of 255 bytes"""
        said = {}
        for which in ("before", "now"):
            for file, text in parity.surveyed(which, "h1_hardened").items():
                if file.endswith(".json") and str(Path(file).parent) == "vec":
                    said[which], = [x.get("why") or [t["size"] for t in x["about"]["tables"]] for x in json.loads(text)["loops"] if x["function"] == "many"]
        self.assertEqual(said, {"before": [255], "now": "a table that may be smaller than what is read of it"})


NAMES = tuple(witnesses())


def setUpModule():
    parity.begin("soundness")
    coldexit.WORK = T.WORK / "coldexit"
    coldexit.WORK.mkdir()
    parity.fill(parity.surveyed, [(which, name) for name in NAMES for which in parity.PLUGINS])
    wanted = [(name, "lanes", w) for name in ("h1_ahead", "h1_fences", "h1_pages", "h1_frozen", "h1_shifts") for w in WIDTHS] + [("h1_frozen", "reduce", w) for w in WIDTHS] + [("h1_shifts", "reduce", 8), ("h1_shifts", "coldexit", 8)]
    wanted += [("h1_chosen", "lanes", 8), ("h1_hardened", "lanes", 16)] + [(name, "lanes", 0) for name in ("h1_linux", "h1_windows_msvc", "h1_windows_elf")] + [("h1_records_msvc", "dynout", 0), ("h1_records_elf", "dynout", 0)]
    parity.fill(parity.lowered, [(which, *x) for x in wanted for which in parity.PLUGINS])
    parity.fill(program, [("plain", name, "lanes", 0) for name in ("h1_ahead", "h1_fences", "h1_pages")] + [(which, name, "lanes", w) for name in ("h1_ahead", "h1_fences", "h1_pages") for w in WIDTHS if name != "h1_pages" or w >= 16 for which in parity.PLUGINS])


def tearDownModule():
    parity.end()


if __name__ == "__main__":
    unittest.main(verbosity=2)
