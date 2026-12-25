#!/usr/bin/env python3
"""Short texts and small callers in Engine B, plans that are kept, tests for C buffers, and the clock of the test runner.

    python3 -B tools/test_evis_seq_fixes_and_cc.py [Class ...]

    Peel      a search with plain copies in front: a text that is too short for the kernel goes past the copies to the loop that LLVM has
    Fold      a CRC in a function with another loop: a short text saves no registers for the kernel
    Plans     dev84.py makes each plan once, for all who ask the same question, and side by side
    Keys      what a plan depends on, and what it does not
    Guards    bin/evis-cc with the real target/evis/libevis.so: buffers that C does not call apart
    Patience  how long evis_test.py waits for a suite

Peel and Fold use the harness of test_evis_seq_plugin.py. Instructions are counted by Callgrind in a build for haswell, all of which it can decode.

Run it behind the gate: pare_slot.py --slots 1 -- python3 -B tools/test_evis_seq_fixes_and_cc.py
"""
import argparse
import ctypes
import inspect
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import evis_test  # noqa: E402
import test_evis_seq_plugin as seq  # noqa: E402
from evis_bench import dev84, dev84_cache as dc  # noqa: E402

CPU = "haswell"
U64, PTR = ctypes.c_uint64, ctypes.c_void_p


# -- counting instructions -------------------------------------------------------------------------------------------------

COUNT_C = r"""
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <valgrind/callgrind.h>
struct sum { uint64_t bytes; uint32_t state; };
/* library function "text" or "sum", then n:stop ... A text of n letters, with a capital at `stop` if there is one that far. */
int main(int argc, char **argv) {
  void *lib = dlopen(argv[1], RTLD_NOW), *f = lib ? dlsym(lib, argv[2]) : 0;
  if (!f) return puts(dlerror()), 1;
  uint8_t *text = aligned_alloc(4096, 8192);
  struct sum s = {0, 7};
  for (int i = 4; i < argc; i++) {
    int n, stop;
    sscanf(argv[i], "%d:%d", &n, &stop);
    memset(text, 'a', 8192);
    if (stop < n) text[stop] = 'Q';
    CALLGRIND_ZERO_STATS;
    if (argv[3][0] == 't') ((uint64_t (*)(uint8_t *, uint64_t))f)(text, n);
    else ((void (*)(struct sum *, uint8_t *, uint64_t))f)(&s, text, n);
    CALLGRIND_DUMP_STATS_AT(argv[i]);
  }
  return 0;
}
"""


def counted(d, lib, function, kind, cases):
    """(n, stop) -> instructions of one call. A few of them are of the program around it, the same number for every library."""
    exe = d / "count"
    if not exe.exists():
        (d / "count.c").write_text(COUNT_C)
        seq.run(["gcc", "-O2", "-w", d / "count.c", "-o", exe, "-ldl"])
    at = Path(tempfile.mkdtemp(dir=d))
    seq.run(["valgrind", "--tool=callgrind", f"--callgrind-out-file={at}/out", exe, lib, function, kind, *(f"{n}:{s}" for n, s in cases)])
    out = {}
    for f in at.glob("out*"):
        text = f.read_text()
        if m := re.search(r"Client Request: (\d+):(\d+)", text):
            out[int(m.group(1)), int(m.group(2))] = int(re.search(r"^(?:totals|summary): (\d+)", text, re.M).group(1))
    return out


def machine(lib, function):
    """The instructions of a function, as text"""
    text = seq.run(["objdump", "-d", "--no-show-raw-insn", "-M", "intel", f"--disassemble={function}", lib]).stdout
    return [m.group(1).strip() for m in re.finditer(r"^\s+[0-9a-f]+:\t(.*)$", text, re.M)]


# -- Peel ------------------------------------------------------------------------------------------------------------------

PEEL_RS = r"""
type P = *const u8;
macro_rules! finds { ($($f:ident $b:ident $stop:expr;)*) => { $(#[no_mangle] pub unsafe extern "C" fn $f(p: P, n: usize) -> usize { let mut i = 0; while i < n { let $b = *p.add(i); if $stop { break; } i += 1; } i })* } }
finds! { word b { let upper = b.wrapping_sub(b'A') < 26; !(!upper && b < 128) }; small b b == b'"'; }
// Nobody says how long this text is
#[no_mangle] pub unsafe extern "C" fn open(p: P) -> usize { let mut i = 0; loop { let b = *p.add(i); if b == 0 || b == b'Q' { break; } i += 1; } i }
// Goes on behind a line feed, and may come back to the copies
#[no_mangle] pub unsafe extern "C" fn lines(p: P, n: usize) -> usize { let mut c = 0; let mut i = 0; while i < n { if *p.add(i) == b'\n' { c = (c * 3) ^ i; } i += 1; } c }
// The byte behind a backslash is not looked at, so such a turn moves by two, and may step over the end
#[no_mangle] pub unsafe extern "C" fn pairs(p: P, n: usize) -> usize { let mut c = 0; let mut i = 0; while i < n { if *p.add(i) == b'\\' { c = (c * 3) ^ i; i += 2; } else { i += 1; } } c ^ i << 32 }
// From somewhere inside a text, and field by field
#[no_mangle] pub unsafe extern "C" fn inside(p: P, n: usize, at: usize) -> usize { let mut i = at; while i < n { if *p.add(i) == b',' { break; } i += 1; } i }
#[no_mangle] pub unsafe extern "C" fn fields(mut p: P, mut n: usize) -> usize { let mut sum = 0; loop { let mut i = 0; while i < n { if *p.add(i) == b',' { break; } i += 1; } sum = sum * 7 + i; if i >= n { return sum; } p = p.add(i + 1); n -= i + 1; } }
// What is left behind blocks of 8 and of 32 bytes: LLVM knows that the first loop takes 7 turns at most, and the second one 31
#[no_mangle] pub unsafe extern "C" fn tail7(p: P, n: usize) -> usize { let mut i = 0; while i < n & 7 { if *p.add(i) >= 128 { return i; } i += 1; } 99 }
#[no_mangle] pub unsafe extern "C" fn tail31(p: P, n: usize) -> usize { let mut i = 0; while i < n & 31 { if *p.add(i) >= 128 { return i; } i += 1; } 99 }
"""
WORD = {b for b in range(128) if not 65 <= b < 91}
MIN, COPIES = 32, 8
PEELED = [seq.scans("word", WORD, min=MIN, peel=COPIES), seq.scans("small", seq.but(b'"'), min=4, peel=COPIES), seq.scans("open", seq.but(b"\0Q"), min=MIN, peel=COPIES),
          seq.scans("lines", seq.but(b"\n"), min=MIN, peel=COPIES, every_turn=True), seq.scans("pairs", seq.but(b"\\"), min=MIN, peel=COPIES, every_turn=True),
          seq.scans("inside", seq.but(b","), min=MIN, peel=COPIES), seq.scans("fields", seq.but(b","), min=MIN, peel=COPIES)]
STOPS = {"word": b"AMZ\x80\xff", "small": b'"', "open": b"\0Q", "lines": b"\n", "pairs": b"\\", "inside": b",", "fields": b","}


TAILS = [seq.scans(f, range(128), min=m, peel=8) for f, m in (("tail7", MIN), ("tail31", MIN), ("tail31", 16))]


class Peel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = d = seq.folder("fixes-peel")
        source = seq.raw(d, "peel", PEEL_RS)
        cls.plain, _, _ = seq.built(d, source, "plain", cpu=CPU, env={"E1_DUMP": d / "early.ll"})
        cls.new, cls.said, _ = seq.built(d, source, "new", PEELED, cpu=CPU)
        (d / "only.plan").write_text(json.dumps(PEELED))
        seq.opt(d / "early.ll", d / "only.out.ll", "e1-lower", cpu=CPU, env={"E1_PLAN": d / "only.plan"})
        cls.ir = (d / "only.out.ll").read_text()  # right behind the rewrite

    def shape(self, function):
        """(blocks, {block: where it goes}, the first copy, the gate, the block in front of the old loop)"""
        blocks = seq.blocks(seq.body(self.ir, function))
        goes = {b: re.findall(r"label %([\w.]+)", code[-1]) for b, code in blocks.items()}
        first = next(b for b in blocks if b.endswith(".peel"))
        return blocks, goes, first, "evis.gate", "evis.rest"

    def test_1_all_are_lowered(self):
        self.assertEqual(self.said, {f"{e['function']}#{i}": ("lowered", "") for i, e in enumerate(PEELED)})

    def test_2_the_length_comes_first(self):
        """In front of the first copy: enough turns, or else straight to the loop. Behind the last one: what is left of `min`."""
        for f, ask, left in (("word", MIN, MIN - COPIES), ("small", COPIES + 1, 1), ("lines", MIN, MIN - COPIES)):
            with self.subTest(f):
                blocks, goes, first, gate, rest = self.shape(f)
                before = [b for b, to in goes.items() if first in to and b != "evis.scan"]  # a search that goes on comes back from there
                self.assertEqual(len(before), 1)
                self.assertEqual(goes[before[0]], [first, rest])
                self.assertRegex(blocks[before[0]][-2], rf"icmp uge i64 %\d+, {ask}$")
                self.assertRegex(blocks[gate][-2], rf"icmp uge i64 %\d+, {left}$")
                self.assertEqual(goes[gate], ["evis.scan", rest])
                self.assertFalse([x for x in blocks[before[0]] if " load " in x], "a text is read before its length is known")
                # The way of a short text: the old loop, and from there never to a copy, the gate or the kernel
                seen, todo = set(), [rest]
                while todo:
                    b = todo.pop()
                    if b not in seen:
                        seen.add(b)
                        todo += goes.get(b, ())
                self.assertFalse([b for b in seen if ".peel" in b or b.startswith(("evis.gate", "evis.scan"))])

    def test_3_the_copies_come_first(self):
        """Where nobody knows the length, and where a search begins inside a text: much is left there, and it ends at the next delimiter."""
        for f in ("open", "pairs", "inside", "fields"):
            with self.subTest(f):
                blocks, goes, first, gate, rest = self.shape(f)
                before = [b for b, to in goes.items() if first in to and b != "evis.scan"]
                self.assertEqual([goes[b] for b in before], [[first]])
                self.assertEqual({b for b, to in goes.items() if rest in to}, {gate, "evis.scan"})
                if f != "open":
                    self.assertRegex(blocks[gate][-2], rf"icmp uge i64 %\d+, {MIN}$")

    def test_3b_a_loop_that_stays_short(self):
        """It is LLVM's, to the last instruction. One that may take `min` turns is lowered."""
        so, said, _ = seq.built(self.d, self.d / "peel.ll", "tails", TAILS, cpu=CPU)
        short = ("skipped", "it never takes enough turns")
        self.assertEqual(said, {"tail7#0": short, "tail31#1": short, "tail31#2": ("lowered", "")})
        code = [[re.sub(r"[0-9a-f]+ <", "<", x) for x in machine(lib, "tail7")] for lib in (self.plain, so)]
        self.assertEqual(code[0], code[1])
        libs, src, rng = [ctypes.CDLL(str(x)) for x in (self.plain, so)], seq.Arena(1), random.Random(3)
        for n in range(70):
            for stop in range(n % 32 + 1):
                text = bytearray(rng.randrange(128) for _ in range(n % 32))
                if stop < len(text):
                    text[stop] = 200
                at = src.hi - len(text)
                ctypes.memmove(at, bytes(text), len(text))
                got = [getattr(x, "tail31")(PTR(at), U64(n)) for x in libs]
                self.assertEqual(got, [stop if stop < len(text) else 99] * 2)

    def test_4_same_results(self):
        """All lengths up to 128 and every place of the first stop, against LLVM's own code, with a page behind the text that may not be read."""
        rng, src, calls = random.Random(2), seq.Arena(1), 0
        libs = [ctypes.CDLL(str(x)) for x in (self.plain, self.new)]
        for f, stops in STOPS.items():
            idle = bytes(sorted(set(b"abcxyz019 _-") - set(stops)))
            both = [getattr(x, f) for x in libs]
            for g in both:
                g.restype, g.argtypes = U64, [PTR, U64, U64][:{"open": 1, "inside": 3}.get(f, 2)]
            for n in range(f == "open", 129):
                for stop in range(n + 1):
                    text = bytearray(rng.choice(idle) for _ in range(n))
                    if stop < n:
                        text[stop] = rng.choice(stops)
                        if stop % 3 == 0:  # and more of them behind it
                            for _ in range(3):
                                text[rng.randrange(stop, n)] = rng.choice(stops)
                    if f == "open":
                        text[-1] = 0
                    at = src.hi - n if stop % 2 else src.lo + rng.randrange(65)
                    ctypes.memmove(at, bytes(text), n)
                    got = [g(*(at, n, stop // 3)[:len(g.argtypes)]) for g in both]
                    if got[0] != got[1]:
                        self.fail(f"{f}, {n} bytes, stop at {stop}: {got[0]} by LLVM, {got[1]} lowered, {bytes(text)}")
                    if f in ("word", "small"):
                        self.assertEqual(got[1], stop)
                    calls += 1
        print(f"{calls} calls", end=" ", flush=True)

    def test_5_what_it_costs(self):
        """A short text costs what the loop costs and a test, a long one with an early stop the copies, a long one without a stop much less."""
        short = [(n, n) for n in range(1, MIN + 1)] + [(n, n // 2) for n in range(1, MIN + 1)]
        early, long = [(200, s) for s in range(COPIES)], [(n, n) for n in (64, 100, 128, 1000)]
        old, new = (counted(self.d, lib, "word", "text", [*short, *early, *long]) for lib in (self.plain, self.new))
        more = {c: new[c] - old[c] for c in old}
        self.assertEqual(len(more), len({*short, *early, *long}))
        print(f"short {min(more[c] for c in short)} to {max(more[c] for c in short)}, early {min(more[c] for c in early)} to {max(more[c] for c in early)}, long", {c[0]: (old[c], new[c]) for c in long}, end=" ", flush=True)
        self.assertLessEqual(max(more[c] for c in short), 10)  # with the copies in front of the test it was 20
        self.assertLessEqual(max(more[c] for c in short) - min(more[c] for c in short), 2, "it grows with the text, so the loop is another one")
        self.assertLessEqual(max(more[c] for c in early), 24)
        for c in long:
            self.assertLess(new[c], old[c] * (0.65 if c[0] >= 100 else 1), c)


# -- Fold ------------------------------------------------------------------------------------------------------------------

FOLD_RS = seq.CRC_RS[:seq.CRC_RS.index("#[no_mangle]")] + r"""
#[repr(C)] pub struct Sum { bytes: u64, state: u32 }
#[no_mangle] pub unsafe extern "C" fn update(v: &mut Sum, p: P, n: usize) { let mut c = !v.state; let mut i = 0; v.bytes += n as u64;
    while n - i >= 16 { let q = p.add(i); let a = c ^ (q as *const u32).read_unaligned(); let mut r = 0; let mut j = 0;
        while j < 4 { r ^= L32[15 - j][(a >> (8 * j) & 255) as usize]; j += 1; }
        while j < 16 { r ^= L32[15 - j][*q.add(j) as usize]; j += 1; }
        c = r; i += 16; }
    while i < n { c = (c >> 8) ^ L32[0][(c as u8 ^ *p.add(i)) as usize]; i += 1; }
    v.state = !c; }
"""
FOLD = {"function": "update", "kind": "seq_crc_fold", "holds": 16, "loads": [0, *range(5, 28, 2)], "width": 32, "order": "lsb", "poly": "edb88320", "min": 4}


class Fold(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = d = seq.folder("fixes-fold")
        source = seq.raw(d, "fold", FOLD_RS)
        cls.plain, _, _ = seq.built(d, source, "plain", cpu=CPU)
        cls.new, cls.said, cls.ir = seq.built(d, source, "new", [FOLD], cpu=CPU)

    def test_1_the_kernel_saves_its_own_registers(self):
        self.assertEqual(self.said, {"update#0": ("lowered", "")})
        self.assertRegex(self.ir, r"(?m)^define internal preserve_mostcc [^\n]*@update\.evis\.crc\(")
        self.assertRegex(seq.body(self.ir, "update"), r"call preserve_mostcc [^\n]*@update\.evis\.crc\(")
        self.assertNotIn("pclmul", " ".join(machine(self.new, "update")))
        self.assertIn("pclmul", " ".join(machine(self.new, "update.evis.crc")))

    def test_2_no_register_is_saved_at_the_entry(self):
        """Up to the first jump, which a text of less than one block of the loop takes, nothing goes to the stack, as in LLVM's own code."""
        for lib in (self.plain, self.new):
            code = machine(lib, "update")
            head = code[:next(i for i, x in enumerate(code) if x.startswith("j"))]
            self.assertFalse([x for x in head if re.match(r"push|sub\s+rsp|mov\s+\w+ PTR \[rsp", x)], head)
        old, new = (sum(x.startswith("push") for x in machine(lib, "update")) for lib in (self.plain, self.new))
        print(f"{old} -> {new} registers saved for the loop", end=" ", flush=True)
        self.assertLessEqual(new, old + 1)  # the number of turns that the kernel took is one more value than the loop had

    def test_3_same_results(self):
        rng, src, libs = random.Random(5), seq.Arena(1), [ctypes.CDLL(str(x)) for x in (self.plain, self.new)]

        class Sum(ctypes.Structure):
            _fields_ = [("bytes", U64), ("state", ctypes.c_uint32)]
        for x in libs:
            x.update.restype, x.update.argtypes = None, [PTR, PTR, U64]
        for n in [*range(0, 301), 1000, 4000]:
            data, start = rng.randbytes(n), rng.getrandbits(32)
            ctypes.memmove(src.hi - n, data, n)
            got = []
            for x in libs:
                v = Sum(n, start)
                x.update(ctypes.addressof(v), src.hi - n, n)
                got.append((v.bytes, v.state))
            self.assertEqual(got[0], got[1], n)
            self.assertEqual(got[1], (2 * n, 0xFFFFFFFF ^ seq.crc(seq.L32, 0xFFFFFFFF ^ start, data)), n)

    def test_4_what_it_costs(self):
        old, new = (counted(self.d, lib, "update", "sum", [(n, n) for n in (*range(0, 64), 64, 80, 128, 256, 1000)]) for lib in (self.plain, self.new))
        more = {n: new[n, n] - old[n, n] for n, _ in old}
        tiny, middle = [more[n] for n in range(16)], [more[n] for n in range(16, 64)]
        print(f"below 16 bytes {min(tiny)} to {max(tiny)}, below 64 {min(middle)} to {max(middle)}, then", {n: (old[n, n], new[n, n]) for n in more if n >= 64}, end=" ", flush=True)
        self.assertLessEqual(max(tiny), 2)
        self.assertLessEqual(max(middle), 24)
        for n in (256, 1000):
            self.assertLess(new[n, n], old[n, n])


# -- Plans -----------------------------------------------------------------------------------------------------------------

# A planner that says what it was given and when it worked. It is slow, so that one can see who waits for whom.
STUB = """
import json, os, sys, time
from pathlib import Path
contracts, survey, plan, workers = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
start = time.time()
time.sleep(float(os.environ["STUB_SECONDS"]))
text = "".join(f.read_text() for d in (contracts, survey) for f in sorted(d.rglob("*")) if f.is_file())
if "bad" in text:
    sys.exit("no plan for this")
plan.write_text(json.dumps({"for": text}))
plan.with_suffix(".proofs.json").write_text(json.dumps({"proofs": text}))
if os.environ.get("STUB_LATE"):
    Path(f"{plan}.late").touch()
with open(os.environ["STUB_LOG"], "a") as f:
    f.write(json.dumps([text, workers, start, time.time()]) + "\\n")
print(f"{len(text)} loops")
"""


class Plans(unittest.TestCase):
    def setUp(self):
        base = ROOT / "target/evis-dev84/test"
        base.mkdir(parents=True, exist_ok=True)
        self.d = Path(self.enterContext(tempfile.TemporaryDirectory(dir=base)))
        (self.d / "stub.py").write_text(STUB)
        self.command = f"{{python}} -B {self.d}/stub.py {{contracts}} {{survey}} {{plan}} {{workers}}"
        clean = {k: v for k, v in os.environ.items() if k not in ("EVIS_NO_PROOF_CACHE", "EVIS_FRESH", "EVIS_FRESH_PROOFS", "EVIS_PROOF_CACHE")}
        self.enterContext(mock.patch.dict(os.environ, {**clean, "STUB_LOG": str(self.d / "log"), "STUB_SECONDS": "0.4"}, clear=True))
        self.enterContext(mock.patch.dict(dev84.PLANNERS, {"libevis": self.command}))
        self.enterContext(mock.patch.object(dev84, "OUT", self.d / "out"))
        self.so = self.d / "libevis.so"
        self.so.write_text("code")
        Path(f"{self.so}.lower_key").write_text("L1\n")

    def surveys(self, *texts):
        """{(split, flavour): folders}, one for each text"""
        out = {}
        for i, text in enumerate(texts):
            split, flavour = list(dc.SPLITS)[i % 3], ("count", "wall64")[i // 3]
            both = []
            for kind in ("contracts", "lowered"):
                f = self.d / kind / f"{split}-{flavour}" / f"{kind}-{os.getpid()}{i}.json"  # the number differs, as the one of a process does
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(f"{text}{kind[0]}")
                both.append(f.parent)
            out[split, flavour] = both
        return out

    def go(self, surveys, workers=1, planner=None):
        """(seconds, the planners that ran, {name: plan}, notes) of the step `plan` in a new process, as far as the cache can tell"""
        log = self.d / "log"
        log.write_text("")
        with dc.Cache(self.d / "cache") as cache:
            run = object.__new__(dev84.Run)
            run.cache, run.a, run.notes, run.plans = cache, argparse.Namespace(planner=planner, workers=workers, plugin=[self.so]), [], [None]
            run.plugins, run.splits, run.parts = [self.so], [], {}  # nothing but `surveys` says what there is to do, and all of it is planned
            run.surveys = {j: (c, {self.so: s}) for j, (c, s) in surveys.items()}
            start = time.monotonic()
            run.plan()
            seconds = time.monotonic() - start
            self.assertEqual(run.plans, [str(self.d / "out/plans/{split}-{flavour}-libevis.json")])
        return seconds, [json.loads(x) for x in log.read_text().splitlines()], {f.name: f.read_text() for f in (self.d / "out/plans").iterdir()}, run.notes

    def test_1_cold_and_warm(self):
        surveys = self.surveys(*"abcabc")
        cold, asked, plans, notes = self.go(surveys)
        self.assertEqual(sorted(x[0] for x in asked), ["acal", "bcbl", "cccl"], "two flavours with the same loops need one plan")
        self.assertEqual(set(plans), {f"{s}-{f}-libevis{end}" for s in dc.SPLITS for f in ("count", "wall64") for end in (".json", ".proofs.json")})
        for i, s in enumerate(dc.SPLITS):
            for f in ("count", "wall64"):
                self.assertEqual(json.loads(plans[f"{s}-{f}-libevis.json"]), {"for": "abc"[i] + "c" + "abc"[i] + "l"})
        self.assertEqual([n.endswith(" (known)") for n in notes], [False] * 3 + [True] * 3)
        shutil.rmtree(self.d / "out")
        warm, asked, again, notes = self.go(surveys)
        self.assertEqual((asked, again), ([], plans))
        self.assertTrue(all(n.endswith(": 4 loops (known)") for n in notes), notes)
        self.assertGreater(cold, 1.2)
        self.assertLess(warm, 1.0)
        print(f"{cold:.2f} s, then {warm:.2f} s", end=" ", flush=True)

    def test_2_side_by_side(self):
        overlap = lambda rows: sum(a[2] < b[3] and b[2] < a[3] for i, a in enumerate(rows) for b in rows[:i])  # noqa: E731
        _, asked, _, _ = self.go(self.surveys(*"abc"), workers=1)
        self.assertEqual((len(asked), overlap(asked), {x[1] for x in asked}), (3, 0, {1}), "one worker is one planner at a time")
        os.environ["STUB_SECONDS"] = "1.5"
        _, asked, _, _ = self.go(self.surveys(*"def"), workers=6)
        self.assertEqual((len(asked), overlap(asked)), (3, 3), "three planners run side by side")
        workers = {text[0]: n for text, n, *_ in asked}
        order = sorted(zip(dc.SPLITS, "def"), key=lambda pair: -dev84.PLANNING[pair[0]])
        self.assertEqual([workers[name] for _, name in order], [3, 2, 1], "the longest split gets the most workers")

    def test_3_only_what_changed_is_planned_again(self):
        self.go(self.surveys(*"abc"))
        _, asked, plans, _ = self.go(self.surveys(*"axc"))
        self.assertEqual([x[0] for x in asked], ["xcxl"])
        self.assertEqual(json.loads(plans["val-count-libevis.json"] if "val" in dc.SPLITS else plans[f"{list(dc.SPLITS)[1]}-count-libevis.json"]), {"for": "xcxl"})
        Path(f"{self.so}.lower_key").write_text("L2\n")
        self.assertEqual(len(self.go(self.surveys(*"axc"))[1]), 3, "another plugin")

    def test_4_late_or_damaged(self):
        one = self.surveys("a")
        os.environ["STUB_LATE"] = "1"
        for asks in (1, 0):  # kept, but everybody who gets it is told
            _, asked, _, notes = self.go(one)
            self.assertEqual(len(asked), asks)
            self.assertIn("A planner ran out of time", notes[0])
        del os.environ["STUB_LATE"]
        with mock.patch.dict(os.environ, {"EVIS_FRESH": "1"}):
            _, asked, _, notes = self.go(one)
            self.assertEqual((len(asked), "out of time" in notes[0]), (1, False))
        plan, = (self.d / "cache/plans").glob("*/plan.json")
        plan.write_text("{}")
        _, asked, plans, _ = self.go(one)
        self.assertEqual((len(asked), json.loads(next(v for k, v in plans.items() if "proofs" not in k))), (1, {"for": "acal"}))

    def test_5_not_kept(self):
        one = self.surveys("a")
        for _ in range(2):
            self.assertEqual(len(self.go(one, planner=self.command)[1]), 1, "--planner may read what it likes")
        for name, value in (("EVIS_NO_PROOF_CACHE", "1"), ("EVIS_FRESH", "1"), ("EVIS_FRESH_PROOFS", "1"), ("EVIS_PROOF_CACHE", "off")):
            with mock.patch.dict(os.environ, {name: value}):
                self.assertEqual([len(self.go(one)[1]) for _ in range(2)], [1, 1], name)
        self.assertFalse(list((self.d / "cache").glob("plans/*")))
        self.assertEqual([x.name for x in (self.d / "out/plans").iterdir() if x.is_dir()], [], "a folder was left behind")

    def test_6_a_planner_that_fails(self):
        with self.assertRaisesRegex(SystemExit, "no plan for this"):
            self.go(self.surveys("bad"))
        self.assertFalse([x for x in (self.d / "cache").glob("plans/*")])

    def test_7_old_plans_go(self):
        with dc.Cache(self.d / "cache") as c:
            for i in range(5):
                c.planned(f"p{i}", lambda part: (part / "plan.json").write_text("{}") and None)
                os.utime(self.d / f"cache/plans/p{i}/.ready", (i + 1, i + 1))
        with dc.Cache(self.d / "cache") as c:
            self.assertEqual(sorted(c.prune(plans=2)), ["plans/p0", "plans/p1", "plans/p2"])


class Keys(unittest.TestCase):
    def setUp(self):
        self.d = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.dict(os.environ))
        for f, text in {"contracts/m-1.json": "c", "survey/hints/m-1.json": "s", "libevis.so": "code", "libevis.so.lower_key": "L1", "obj/gen/evis_digests.cpp": self.digests("a", "b")}.items():
            (self.d / f).parent.mkdir(parents=True, exist_ok=True)
            (self.d / f).write_text(text)

    @staticmethod
    def digests(vec, seq_):
        return f'const char *evis::evisVecSourceKey() {{ return "{vec * 64}"; }}\nconst char *evis::evisSeqKernelDigest() {{ return "{seq_ * 64}"; }}\n'

    def key(self, command="plan"):
        return dc.plan_key(command, self.d / "contracts", self.d / "survey", self.d / "libevis.so")

    def test_1_what_counts(self):
        from evis_cache import config
        keys = [self.key()]
        for f, text in (("contracts/m-1.json", "C"), ("survey/hints/m-1.json", "S"), ("contracts/m-2.json", "more"), ("libevis.so.lower_key", "L2"), ("obj/gen/evis_digests.cpp", self.digests("c", "b")), ("obj/gen/evis_digests.cpp", self.digests("c", "d"))):
            (self.d / f).write_text(text)
            keys.append(self.key())
        for name in ("EVIS_CLANG_GUARD_ALL", "PARE_SOMETHING_NEW"):
            os.environ[name] = "1"
            keys.append(self.key())
        keys.append(self.key("another plan"))
        for where, name in ((config, "solver_fingerprint"), (dc, "planner_code")):
            with mock.patch.object(where, name, lambda *a: "another"):
                keys.append(self.key())
        self.assertEqual(len(set(keys)), len(keys))

    def test_2_what_does_not(self):
        before = self.key()
        (self.d / "contracts/m-1.json").rename(self.d / "contracts/m-77.json")  # the number of a process
        (self.d / "libevis.so").write_text("the same code, linked again")
        with mock.patch.dict(os.environ, {"EVIS_WORKERS": "7", "PARE_WORKERS": "7", "EVIS_DEV84_TEST": "x", "EVIS_PLUGIN": "/x.so", "HOME_OF_SOMEBODY": "1"}):
            self.assertEqual(self.key(), before)

    def test_3_every_source_of_a_planner(self):
        """In a small checkout, then in this one. A file counts if evis_opt loads it, however indirectly."""
        loads = {"tools/evis_opt/plan.py": "from evis_cli import driver\nimport evis_contract.a, evis_cache.a, evis_accel.a\nfrom pare_bench import a\n", "tools/evis_contract/a.py": "def f():\n    from pare_opt_new.deep import a\n", "tools/pare_opt_new/deep/a.py": "import pare_contract.a\n"}
        files = ["tools/evis_opt/plan.py", "tools/evis_contract/a.py", "tools/evis_cache/a.py", "tools/evis_accel/a.py", "tools/evis_cli/driver.py", "tools/pare_opt_new/deep/a.py", "tools/pare_contract/a.py"]
        other = ["tools/pare_bench/a.py", "tools/pare_bench/more/a.py", "tools/evis_bench/a.py", "tools/pare_opt_new/notes.md", "docs/a.md", "tools/pare_opt_new/unused.py", "llvm-plugin/evis/a.cpp", "llvm-plugin/evis/a.h", "llvm-plugin/build_evis.sh"]
        code = lambda: (dc.planner_code.cache_clear(), dc.planner_code())[1]  # noqa: E731
        self.addCleanup(dc.planner_code.cache_clear)
        for f in files + other:
            (self.d / f).parent.mkdir(parents=True, exist_ok=True)
            (self.d / f).write_text(loads.get(f, "") + "1")
        with mock.patch.object(dc, "ROOT", self.d):
            seen = code()
            for f in other:
                (self.d / f).write_text("2")
                self.assertEqual(code(), seen, f)
            for f in files:
                (self.d / f).write_text(loads.get(f, "") + "2")
                self.assertNotEqual(code(), seen, f)
                seen = code()
        read, real = [], dc.sha256
        with mock.patch.object(dc, "sha256", lambda f: (read.append(str(Path(f).relative_to(ROOT))), real(f))[1]):
            code()
        self.assertFalse([f for f in read if "/pare_bench/" in f])
        self.assertLessEqual({"tools/evis_opt/plan.py", "tools/evis_opt/arbiter.py", "tools/evis_opt/_context.py", "tools/evis_contract/__init__.py", "tools/pare_opt_x86_ext/planner.py"}, set(read))

    def test_4_an_eye_on_the_clock(self):
        """WATCHED in front of a planner that has the same two names as the real one"""
        from evis_opt import _context, plan
        self.assertIn("whole", inspect.signature(_context.remembered).parameters)
        self.assertIsInstance(plan.main, types.FunctionType)
        self.assertRegex(Path(plan.__file__).with_name("hints.py").read_text() + "".join(f.read_text() for f in Path(plan.__file__).parent.glob("*.py")), r"_context\.remembered\(")  # called through the module, or this would not see it
        for f, text in {"_context.py": "def remembered(whole=lambda: True): return 5\n", "__init__.py": "",
                        "plan.py": "import sys\nfrom evis_opt import _context\ndef main(argv):\n    assert _context.remembered() == 5\n    assert _context.remembered(whole=lambda: argv[3] != 'late') == 5\n    return int(argv[4])\n"}.items():
            (self.d / "tools/evis_opt").mkdir(parents=True, exist_ok=True)
            (self.d / "tools/evis_opt" / f).write_text(text)
        for word, code in (("late", 0), ("fine", 0), ("fine", 3)):
            (self.d / "p.late").unlink(missing_ok=True)
            r = subprocess.run([sys.executable, "-B", "-c", dc.WATCHED, "contracts", "survey", self.d / "p", word, str(code)], cwd=self.d, capture_output=True, text=True)
            self.assertEqual((r.returncode, (self.d / "p.late").exists()), (code, word == "late"), r.stderr)


# -- Guards ----------------------------------------------------------------------------------------------------------------

SCALE_C = """#include <stddef.h>
#include <stdint.h>
void scale_add(uint8_t *dst, const uint8_t *src, size_t n) {
  for (size_t i = 0; i < n; i++) dst[i] = (uint8_t)(dst[i] + 3 * src[i]);
}
struct view { uint8_t *at; size_t len; };
void scale_view(struct view *dst, const struct view *src) {
  for (size_t i = 0; i < dst->len; i++) dst->at[i] = (uint8_t)(dst->at[i] + 3 * src->at[i]);
}
"""
OTHER_C = "int next(int x) { return x + 1; }\n"


class View(ctypes.Structure):
    _fields_ = [("at", PTR), ("len", U64)]


class Guards(unittest.TestCase):
    """What a user has: one call of bin/evis-cc. Proofs come from the shared cache if they are there."""

    @classmethod
    def setUpClass(cls):
        from evis_cli import cc
        cls.so = ROOT / "target/evis/libevis.so"
        r = subprocess.run(["bash", ROOT / "llvm-plugin/build_evis.sh"], capture_output=True, text=True)  # does nothing if it is up to date
        if r.returncode or not cls.so.exists():
            raise RuntimeError(r.stderr[-3000:])
        cls.d = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.clang = cc.clang(False)
        (cls.d / "scale.c").write_text(SCALE_C)
        (cls.d / "other.c").write_text(OTHER_C)

    @staticmethod
    def shell(*command, **more):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("EVIS_", "PARE_"))}
        r = subprocess.run([str(c) for c in command], capture_output=True, text=True, stdin=subprocess.DEVNULL, env={**env, "EVIS_PYTHON": sys.executable, **{k: str(v) for k, v in more.items()}})
        if r.returncode:
            raise AssertionError(f"{command[0]}: {r.returncode}\n{r.stderr[-3000:]}")
        return r

    def compiled(self, source, name, evis=True, **more):
        """(library, {symbols}, lock or None)"""
        from evis_cli import driver
        env = {"EVIS_BACKEND": "libevis", "EVIS_STRICT": 1, **more} if evis else {}
        o, so = self.d / f"{name}.o", self.d / f"{name}.so"
        self.shell(ROOT / "bin/evis-cc" if evis else self.clang, "-O3", "-mavx2", "-mbmi", "-mbmi2", "-fPIC", "-c", self.d / source, "-o", o, **env)
        self.shell(self.clang, "-shared", o, "-o", so)
        lock, bad = driver.audit(o)
        self.assertEqual(bad, [])
        return so, set(re.findall(r" [tT] (\S+)", self.shell("nm", o).stdout)), lock

    def test_1_buffers_that_may_overlap(self):
        plain, names, lock = self.compiled("scale.c", "plain", evis=False)
        self.assertEqual((names, lock), ({"scale_add", "scale_view"}, None))
        new, names, lock = self.compiled("scale.c", "new")
        fast = {n.split(".")[0] for n in names if ".pare.fast" in n}
        self.assertEqual(fast, {"scale_view"}, names)
        self.assertEqual(len(lock["plan"]["stage0_clang_guards"]), 1)
        self.compared(plain, new)

    def compared(self, plain, new):
        """All lengths up to 128, apart and on top of each other in both directions, up to the last byte that may be touched"""
        rng, mem, calls = random.Random(7), seq.Arena(1), 0
        libs = [ctypes.CDLL(str(x)) for x in (plain, new)]
        for x in libs:
            x.scale_add.restype, x.scale_add.argtypes = None, [PTR, PTR, U64]
            x.scale_view.restype, x.scale_view.argtypes = None, [PTR, PTR]
        for n in [*range(0, 129), 255, 256, 1000]:
            for gap in (*range(-3, 4), -31, 31, -32, 32, -n, n, n + 1, -n - 1, 1500):
                low = mem.hi - n - max(gap, 0) - calls % 2 * 5
                src, dst = low + max(-gap, 0) - max(-gap, 0), low + gap
                if gap < 0:
                    src, dst = mem.hi - n, mem.hi - n + gap
                before = rng.randbytes(mem.size)
                got = []
                for x in libs:
                    for view in (False, True):
                        ctypes.memmove(mem.lo, before, mem.size)
                        x.scale_view(ctypes.byref(View(dst, n)), ctypes.byref(View(src, n))) if view else x.scale_add(dst, src, n)
                        got.append(ctypes.string_at(mem.lo, mem.size))
                calls += 1
                self.assertEqual([g == got[0] for g in got], [True] * 4, (n, gap))
                if gap in (n, n + 1, 1500) and n:  # apart, so easy to say what is right
                    a, b = dst - mem.lo, src - mem.lo
                    self.assertEqual(got[3][a:a + n], bytes((x + 3 * y) & 255 for x, y in zip(before[a:a + n], before[b:b + n])))
        print(f"{calls} pairs of buffers", end=" ", flush=True)

    def test_2_only_where_llvm_cannot(self):
        _, names, lock = self.compiled("scale.c", "few", EVIS_CLANG_GUARD_ALL=0)
        self.assertEqual({n.split(".")[0] for n in names if ".pare.fast" in n}, {"scale_view"})
        self.assertEqual(len(lock["plan"]["stage0_clang_guards"]), 1)

    def test_3_nothing_to_test(self):
        """A file without such a loop is what clang made of it."""
        for name, evis in (("plain", False), ("same", True)):
            _, names, lock = self.compiled("other.c", f"other-{name}", evis=evis)
            self.assertEqual((names, lock), ({"next"}, None))
        self.assertEqual((self.d / "other-plain.o").read_bytes(), (self.d / "other-same.o").read_bytes())

    def test_4_a_planner_that_starts_processes(self):
        """It loads the file that Python was started with once more, and bin/evis-cc would compile again."""
        from evis_cli import cc
        main = sys.modules["__main__"]
        with mock.patch.object(main, "__file__", "/some/evis-cc", create=True):
            with cc.nameless():
                self.assertFalse(hasattr(main, "__file__"))
            self.assertEqual(main.__file__, "/some/evis-cc")
            with self.assertRaises(ZeroDivisionError), cc.nameless():
                1 / 0
            self.assertEqual(main.__file__, "/some/evis-cc")


# -- Patience --------------------------------------------------------------------------------------------------------------

class Patience(unittest.TestCase):
    def test_1_numbers(self):
        p = evis_test.patience
        self.assertEqual((p("fast", "", 5.0), p("fast", "only A", 5.0), p("full", "", 5.0)), (90, 90, 7200))
        self.assertEqual((p("fast", ""), p("fast", "own tier"), p("fast", "own tier", 5.0), p("full", ""), p("full", "own tier")), (720, 720, 720, 7200, 7200))
        self.assertEqual((p("fast", "", 50.0), p("fast", "own tier", 100.0), p("full", "", 3000.0)), (500, 1000, 9000), "the last run counts if it was a long one")

    def test_2_suites(self):
        """The limit is one second here, or 30 for a suite that nobody knows, and each of them takes two."""
        body = "import time, unittest\nclass A(unittest.TestCase):\n    def test_a(self): time.sleep(2)\nunittest.main()\n"
        code = (f"import sys; from pathlib import Path; sys.path.insert(0, {str(TOOLS)!r}); import evis_test as e; d = Path(sys.argv[1]); e.TOOLS = e.ROOT = d; e.LIMIT = {{'fast': 1}}; e.FIRST = {{'fast': 30}}; "
                "e.suites.__defaults__ = ((), d); sys.exit(e.main(sys.argv[2:]))")
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "test_evis_plain.py").write_text(body)
            (Path(d) / "test_evis_known.py").write_text(body + "# known\n")
            (Path(d) / "test_evis_own.py").write_text("import os\nos.environ.get('EVIS_TEST_" + "TIER')\n" + body)  # in two parts, or this file would seem to choose its own tests
            (Path(d) / "test_evis_new.py").write_text(body + "# new\n")
            (Path(d) / "h.json").write_text(json.dumps({"fast": {"test_evis_plain": 0.05, "test_evis_known": 2.0, "test_evis_own own tier": 0.05}}))

            def go(*more):
                env = {**os.environ, "EVIS_TEST_HISTORY": f"{d}/h.json"}
                r = subprocess.run([sys.executable, "-B", "-c", code, d, "--fast", "--workers", "4", "--jobs", "4", *more], capture_output=True, text=True, env=env)
                rows = json.loads((Path(d) / "target/evis-test/fast/results.json").read_text())["suites"]
                return r.returncode, {x["suite"]: x["status"] for x in rows}
            self.assertEqual(go(), (1, {"test_evis_plain": "STOPPED after 1 s", "test_evis_known": "ok", "test_evis_own": "ok", "test_evis_new": "ok"}))
            self.assertEqual(go("--timeout", "1")[1], {f"test_evis_{x}": "STOPPED after 1 s" for x in ("plain", "known", "own", "new")}, "what is asked for is what happens")


if __name__ == "__main__":
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE, 0: no core dumps
    unittest.main(verbosity=2)
