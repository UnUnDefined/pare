#!/usr/bin/env python3
"""Tests of Track C5a: which guards evis-cc drafts, which of the proved ones it keeps, where in the pipeline it works, and loops in functions that may throw.

    python3 /home/micah/work/pare-ood/pare_slot.py --slots 2 -- python3 -B tools/test_evis_cc_guard_gate.py [Class ...]

    Text      `useful` and what it reads, on IR written by hand
    Drafts    EVIS_CLANG_GUARD_ALL: 0 unless somebody says 1
    Gate      one call of bin/evis-cc: a guard that brings nothing goes and leaves no trace, one with a kernel or with vectors of LLVM stays
    Hook      EVIS_PIPELINE_HOOK: the same loops, proofs and results at both places, everything is written, and without it the plugin does what it always did
    Throws    loops in functions with a personality
    Sanitized the plugin with ASan and UBSan

Everything that is compiled is also run, next to what clang makes of the same file, on memory that ends where a page ends. Classes may run side by side.
"""
import ctypes
import functools
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

from evis_cli import cc, driver  # noqa: E402
from evis_test_plugin import evis  # noqa: E402
from pare_clang import driver as old  # noqa: E402
from pare_x86_core import model_check  # noqa: E402

WORK = ROOT / f"target/cc-gate-test/work-{os.getpid()}"
FLAGS = ("-O3", "-mavx2", "-mbmi", "-mbmi2", "-fPIC")
once = functools.lru_cache(None)


def tearDownModule():
    shutil.rmtree(WORK, ignore_errors=True)


# -- sources ------------------------------------------------------------------------------------------------------------------

HEAD_C = """#include <stddef.h>
#include <stdint.h>
struct view { uint8_t *at; size_t len; };
"""
# Every turn needs the one before, so there are no vectors and no kernel, but the overlap can be tested and the proof succeeds. Inside of another loop, as in LibTomMath and miniz.
CHAIN_C = HEAD_C + """
uint32_t chain(struct view *s, uint32_t acc, int rounds) {
  for (int k = 0; k < rounds; k++)
    for (size_t i = 0; i < s->len; i++) { acc = (acc ^ s->at[i]) * 16777619u; s->at[i] = (uint8_t)(acc >> 7); }
  return acc;
}
"""
# As in cJSON (`depth` tabs) and in tre (`num_tags` integers). A store may change the length, so LLVM leaves the loops as they are.
IDIOMS_C = HEAD_C + """
struct printer { uint8_t *to; size_t depth; };
uint8_t *tabs(struct printer *p, uint8_t *to) {
  for (size_t i = 0; i < p->depth; i++) *to++ = '\\t';
  return to;
}
struct tnfa { int states; int num_tags; };
void copy_tags(const struct tnfa *t, int *to, const int *from) {
  for (int i = 0; i < t->num_tags; i++) to[i] = from[i];
}
"""
VIEWS_C = HEAD_C + """
void scale_view(struct view *dst, const struct view *src) {
  for (size_t i = 0; i < dst->len; i++) dst->at[i] = (uint8_t)(dst->at[i] + 3 * src->at[i]);
}
static const uint8_t digits[16] = {48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 97, 98, 99, 100, 101, 102};
void digit_view(struct view *dst, const struct view *src) {
  for (size_t i = 0; i < dst->len; i++) dst->at[i] = digits[src->at[i] & 15];
}
"""
PLAIN_C = HEAD_C + """
void add_to(uint8_t *dst, const uint8_t *src, size_t n) {
  for (size_t i = 0; i < n; i++) dst[i] = (uint8_t)(dst[i] + 3 * src[i]);
}
"""
# One guard that brings something and one that does not, in one function. When the second goes, the code around the first is another one.
BOTH_C = HEAD_C + """
static const uint8_t digits[16] = {48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 97, 98, 99, 100, 101, 102};
uint32_t both(struct view *dst, const struct view *src) {
  uint32_t acc = 7;
  for (size_t i = 0; i < dst->len; i++) { acc = (acc ^ dst->at[i]) * 16777619u; dst->at[i] = (uint8_t)(acc >> 7); }
  for (size_t i = 0; i < dst->len; i++) dst->at[i] = (uint8_t)(digits[src->at[i] & 15] ^ dst->at[i]);
  return acc;
}
"""
VECTORS_CPP = """#include <cstddef>
#include <cstdint>
#include <vector>
using bytes = std::vector<uint8_t>;
template <class V> struct Table {
  uint8_t of[16];
  uint8_t operator()(V x) const { return of[x & 15]; }
};
static const Table<uint8_t> digits = {{48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 97, 98, 99, 100, 101, 102}};
// size(), operator[] and the template are functions of their own until LLVM has inlined them
void to_digits(uint8_t *__restrict to, const bytes &from) {
  for (std::size_t i = 0; i < from.size(); ++i) to[i] = digits(from[i]);
}
"""
THROWS_CPP = """#include <cstddef>
#include <cstdint>
#include <vector>
using bytes = std::vector<uint8_t>;
extern void sink(int);
struct Closer { int x; ~Closer() { sink(x); } };
// It pushes, and has a landing pad, so it has a personality. The loop at its end does nothing of that kind
void grow_and_scale(bytes &to, const bytes &from, std::size_t more) {
  Closer c{1};
  for (std::size_t i = 0; i < more; ++i) to.push_back(uint8_t(i));
  for (std::size_t i = 0; i < to.size(); ++i) to[i] = uint8_t(to[i] + 3 * from[i]);
}
// Here the loop itself may throw, and somebody would have to clean up
void throws_inside(bytes &to, const bytes &from) {
  Closer c{2};
  for (std::size_t i = 0; i < to.size(); ++i) {
    to[i] = uint8_t(to[i] + 3 * from[i]);
    if (to[i] == 77) sink(int(i));
  }
}
"""
HARNESS_CPP = """#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
using bytes = std::vector<uint8_t>;
void grow_and_scale(bytes &to, const bytes &from, std::size_t more);
void throws_inside(bytes &to, const bytes &from);
static long said;
void sink(int x) { said = said * 31 + x; if (x > 100) throw x; }
// what: 0 grow_and_scale, 1 throws_inside. same: both arguments are one vector. Returns what sink heard, and what was thrown
extern "C" long run(int what, uint8_t *mem, std::size_t n, std::size_t more, int same) {
  bytes from(mem, mem + n + more), to(mem + n + more, mem + 2 * n + more);
  said = 7;
  if (same) from.reserve(from.size() + more);
  bytes &out = same ? from : to;
  try {
    what ? throws_inside(out, from) : grow_and_scale(out, from, more);
  } catch (int x) { said = said * 31 + 1000 + x; }
  std::memcpy(mem, out.data(), out.size() < 2 * n + more ? out.size() : 2 * n + more);
  return said;
}
"""


# -- compiling ----------------------------------------------------------------------------------------------------------------

def shell(*command, **more):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("EVIS_", "PARE_")) or k in ("EVIS_SLOT_TICKET", "EVIS_SLOT_DIR", "EVIS_CACHE")}
    r = subprocess.run([str(c) for c in command], capture_output=True, text=True, stdin=subprocess.DEVNULL, env={**env, "EVIS_PYTHON": sys.executable, **{k: str(v) for k, v in more.items()}})
    if r.returncode:
        raise AssertionError(f"{command[0]}: {r.returncode}\n{r.stderr[-3000:]}")
    return r


def place(name):
    out = WORK / name
    out.mkdir(parents=True, exist_ok=True)
    return out


@once
def plain(source, suffix=".c"):
    """What clang makes of it"""
    d = Path(tempfile.mkdtemp(prefix="plain-", dir=place("plain")))
    (d / f"x{suffix}").write_text(source)
    compiler = cc.clang(suffix != ".c")
    shell(compiler, *FLAGS, "-c", d / f"x{suffix}", "-o", d / "x.o")
    return SimpleNamespace(o=d / "x.o", source=d / f"x{suffix}")


@once
def made(source, suffix=".c", **env):
    """One call of bin/evis-cc or bin/evis-c++, as `make` would do it. What it was thinking stays in `work`."""
    evis()  # builds the plugin, or finds it up to date
    d, p = Path(tempfile.mkdtemp(prefix="evis-", dir=place("evis"))), plain(source, suffix)
    r = shell(ROOT / "bin" / ("evis-cc" if suffix == ".c" else "evis-c++"), *FLAGS, "-c", p.source, "-o", d / "x.o", EVIS_BACKEND="libevis", EVIS_STRICT=1, EVIS_KEEP=d / "keep", **env)
    (work,) = (d / "keep").iterdir()
    lock, bad = driver.audit(d / "x.o")
    if bad:
        raise AssertionError(bad)
    guards = [json.loads(f.read_text()) for f in sorted(work.glob("survey*.guards.json"), key=lambda f: (len(f.name), f.name))]
    ids = lambda name: {x["id"] for f in work.glob(f"{name}/survey/clang_guard/*.json") for x in json.loads(f.read_text())["loops"]}  # noqa: E731
    return SimpleNamespace(o=d / "x.o", work=work, lock=lock, said=r.stderr, drafted=ids("draft"), rounds=guards, plan=lock["plan"] if lock else None, applied=lock["applied"] if lock else [])


# -- the text of LLVM ---------------------------------------------------------------------------------------------------------

MARKS = """
!0 = distinct !{!0, !1, !2}
!1 = !{!"llvm.loop.isvectorized", i32 1}
!2 = !{!"llvm.loop.unroll.runtime.disable"}
!3 = distinct !{!3, !4}
!4 = !{!"llvm.loop.mustprogress"}
"""


def loop(name, then, width="<32 x i8>", mark=0):
    """A loop of one block"""
    return f"""{name}:
  %x{name} = load {width}, ptr %p, align 1
  store {width} %x{name}, ptr %q, align 1
  br i1 %c, label %{then}, label %{name}, !llvm.loop !{mark}
"""


def caller(beside, name="f", fast="f.pare.fast.0", outer=False, more=""):
    """A function as the guard leaves it. The blocks in `beside` begin with `slow` and end at `end`. `outer`: all of it in another loop."""
    return f"""define void @{name}(ptr %p, ptr %q, i1 %c) personality ptr @__gxx_personality_v0 {{
  br label %test
test:                                             ; preds = %end, %0
  br i1 %c, label %call, label %slow, !prof !9
call:                                             ; preds = %test
  tail call void @{fast}(ptr %p, ptr %q)
{more}  br label %end
{beside}end:
  br i1 %c, label %{'test' if outer else 'out'}, label %out
out:
  ret void
}}
"""


def copy(body, name="f.pare.fast.0"):
    return f"define internal void @{name}(ptr noalias %p, ptr noalias %q) #0 {{\nentry:\n  br label %l\n{body}done:\n  ret void\n}}\n"


SCALAR, FASTER = loop("slow", "end", "i8", 3), loop("l", "done")


class Text(unittest.TestCase):
    def say(self, text, *ids, kernels=()):
        accepted = [SimpleNamespace(candidate=SimpleNamespace(function=f, plan_kind="vec_lanes", section=s)) for f, s in kernels]
        guards = [SimpleNamespace(params={"id": x}) for x in ids or ["f#0"]]
        f = place("text") / f"{self.id()}.ll"
        f.write_text(text + MARKS)
        got = cc.useful(guards, SimpleNamespace(accepted=accepted), f)
        return next(iter(got.values())) if not ids else got

    def test_vectors_in_the_copy_only(self):
        for outer in (False, True):
            self.assertTrue(self.say(caller(SCALAR, outer=outer) + copy(FASTER)).startswith("kept: LLVM"), outer)

    def test_a_copy_that_is_as_slow_as_before(self):
        for body in (loop("l", "done", "i8", 3), loop("l", "done", "<2 x i32>"), loop("l", "done", "<8 x i1>"), loop("l", "done", "i64", 0)):
            self.assertIn("no vector loop in the copy", self.say(caller(SCALAR) + copy(body)), body)

    def test_vectors_that_are_not_from_the_vectorizer(self):
        """SLP has packed what one turn does. The loop has no mark then."""
        self.assertIn("no vector loop in the copy", self.say(caller(SCALAR) + copy(loop("l", "done", "<4 x i32>", 3))))

    def test_widths(self):
        for t in ("<16 x i8>", "<4 x i32>", "<2 x i64>", "<2 x ptr>", "<4 x float>", "<2 x double>", "<8 x half>", "<8 x i8>"):
            self.assertTrue(cc.wide([f"  %x = load {t}, ptr %p"]), t)
        for t in ("i128", "<2 x i32>", "<2 x float>", "<32 x i1>", "<3 x i16>", "[16 x i8]", "<1 x i64>"):
            self.assertFalse(cc.wide([f"  %x = load {t}, ptr %p"]), t)

    def test_llvm_does_it_without_us(self):
        """The loop beside the call has a test of LLVM's own and a vector loop"""
        own = "slow:\n  br i1 %c, label %v, label %s\n" + loop("v", "s") + loop("s", "end", "i8", 0)
        for outer in (False, True):
            self.assertIn("of the loop itself", self.say(caller(own, outer=outer) + copy(FASTER)))
        self.assertIn("of the loop itself", self.say(caller("slow:\n  store <16 x i8> zeroinitializer, ptr %q\n  br label %end\n") + copy(FASTER)))  # and unrolled it completely

    def test_other_loops_of_the_function_do_not_count(self):
        """Behind the guarded loop, or on the way to the call, or around both: vector code there says nothing about this loop."""
        behind = caller(SCALAR).replace("end:\n  br i1 %c, label %out, label %out\n", "end:\n  br label %w\n" + loop("w", "out"))
        self.assertIn("label %w", behind)
        self.assertTrue(self.say(behind + copy(FASTER)).startswith("kept"))
        inside = caller(SCALAR, more="  br label %w\n" + loop("w", "z") + "z:\n")
        self.assertTrue(self.say(inside + copy(FASTER)).startswith("kept"))

    def test_a_copy_without_a_loop(self):
        short = lambda t: copy(f"l:\n  %x = load {t}, ptr %p\n  store {t} %x, ptr %q\n  br label %done\n")  # noqa: E731
        self.assertTrue(self.say(caller(SCALAR) + short("<32 x i8>")).startswith("kept"))
        self.assertTrue(self.say(caller(SCALAR) + short("i64")).startswith("dropped"))

    def test_a_call_of_memcpy(self):
        """The vectorizer has not done that, and the call is there for a loop that may be three turns long. But the answer names it."""
        body = lambda f: "l:\n  call void @llvm.%s.p0.p0.i64(ptr %%q, ptr %%p, i64 %%n, i1 false)\n  br label %%done\n" % f  # noqa: E731
        self.assertEqual(self.say(caller(SCALAR) + copy(body("memcpy"))), "dropped: no kernel, and no vector loop in the copy, only memcpy")
        for f in ("memset", "memmove"):
            for outer in (False, True):
                self.assertEqual(self.say(caller(SCALAR, outer=outer) + copy(body(f))), f"dropped: no kernel, and no vector loop in the copy, only {f}")

    def test_a_call_of_memcpy_beside_something_better(self):
        """The call says nothing against the guard either: a kernel or a vector loop in the same copy is still a reason to keep it."""
        both = copy("l:\n  call void @llvm.memcpy.p0.p0.i64(ptr %q, ptr %p, i64 %n, i1 false)\n  br label %m\n" + loop("m", "done"))
        self.assertTrue(self.say(caller(SCALAR) + both).startswith("kept: LLVM"))
        only = copy("l:\n  call void @llvm.memcpy.p0.p0.i64(ptr %q, ptr %p, i64 %n, i1 false)\n  br label %done\n")
        self.assertEqual(self.say(caller(SCALAR) + only, kernels=[("f.pare.fast.0", "stage2_lowering")]), "kept: vec_lanes")

    def test_a_kernel(self):
        """Whatever LLVM does. But only a kernel, and only in the copy"""
        text = caller(SCALAR) + copy(loop("l", "done", "i8", 3))
        self.assertEqual(self.say(text, kernels=[("f.pare.fast.0", "stage2_lowering")]), "kept: vec_lanes")
        for other in (("f", "stage2_lowering"), ("f.pare.fast.1", "stage2_lowering"), ("f.pare.fast.0", "stage1_hints"), ("f.pare.fast.0", "stage3_anti_slp")):
            self.assertTrue(self.say(text, kernels=[other]).startswith("dropped"), other)

    def test_what_cannot_be_seen_goes(self):
        self.assertIn("nothing calls", self.say(copy(FASTER)))
        self.assertIn("nothing calls", self.say(caller(SCALAR)))
        alone = "define void @f(ptr %p, ptr %q) {\n  call void @f.pare.fast.0(ptr %p, ptr %q)\n  ret void\n}\n"
        self.assertIn("was not found", self.say(alone + copy(FASTER)))

    def test_two_calls(self):
        """The loop around it was unrolled. One place where LLVM has vectors for the loop itself is enough."""
        twice = lambda second: "define void @f(ptr %p, ptr %q, i1 %c) {\n  br i1 %c, label %a, label %slow\na:\n  call void @f.pare.fast.0(ptr %p, ptr %q)\n  br label %b\n" + loop("slow", "b", "i8", 3) + \
            "b:\n  br i1 %c, label %d, label %s2\nd:\n  call void @f.pare.fast.0(ptr %p, ptr %q)\n  br label %e\n" + second + "e:\n  ret void\n}\n"  # noqa: E731
        self.assertTrue(self.say(twice(loop("s2", "e", "i8", 3)) + copy(FASTER)).startswith("kept"))
        self.assertIn("of the loop itself", self.say(twice(loop("s2", "e")) + copy(FASTER)))

    def test_names(self):
        """Ten is not one, a name may need quotes, and one function may have several guards"""
        text = caller(SCALAR, fast="f.pare.fast.10") + copy(FASTER, "f.pare.fast.10")
        self.assertEqual({k: v.split(":")[0] for k, v in self.say(text, "f#1", "f#10").items()}, {"f#1": "dropped", "f#10": "kept"})
        text = caller(SCALAR, '"a b"', '"a b.pare.fast.0"') + copy(FASTER, '"a b.pare.fast.0"')
        self.assertTrue(self.say(text, "a b#0")["a b#0"].startswith("kept"))
        self.assertEqual(cc.fast_name(SimpleNamespace(params={"id": "_ZN1a#b#3"})), "_ZN1a#b.pare.fast.3")

    def test_loops(self):
        """Of a loop in a loop where the same block ends both"""
        text = "define void @f(i1 %a) {\nentry:\n  br label %o\no:\n  br label %i\ni:\n  switch i32 %n, label %i [\n    i32 0, label %o\n    i32 1, label %x\n  ], !llvm.loop !0\nx:\n  ret void\n}"
        b = cc.Body(text, {"0"})
        self.assertEqual(sorted((sorted(x), m) for x, m in b.loops(set(b.lines))), [(["i"], True), (["i", "o"], True)])
        self.assertEqual(list(b.loops({"o"})), [])

    def test_no_wrap_guard_retention(self):
        """Proved 32-bit no-wrap guards stay when they enable SLP vectors or eliminate 32-bit wrap ops, and drop otherwise."""
        def say_nw(text, no_wrap=1):
            guards = [SimpleNamespace(params={"id": "f#0"}, evidence={"no_wrap": no_wrap})]
            f = place("text") / f"{self.id()}_{no_wrap}_{abs(hash(text))}.ll"
            f.write_text(text + MARKS)
            return cc.useful(guards, SimpleNamespace(accepted=[]), f)["f#0"]

        wrap_slow = "slow:\n  %z = zext i32 %i to i64\n  %x = load float, ptr %p, align 4\n  br i1 %c, label %end, label %slow, !llvm.loop !3\n"
        clean_scalar = "l:\n  %x = load float, ptr %p, align 4\n  br i1 %c, label %done, label %l, !llvm.loop !3\n"
        slp_vec = loop("l", "done", "<4 x float>", 3)
        self.assertIn("eliminates index wrapping", say_nw(caller(wrap_slow) + copy(clean_scalar), no_wrap=1))
        self.assertIn("enables vector code", say_nw(caller(SCALAR) + copy(slp_vec), no_wrap=1))
        self.assertTrue(say_nw(caller(SCALAR) + copy(clean_scalar), no_wrap=1).startswith("dropped"))
        self.assertTrue(say_nw(caller(wrap_slow) + copy(clean_scalar), no_wrap=0).startswith("dropped"))


# -- running it ---------------------------------------------------------------------------------------------------------------

class View(ctypes.Structure):
    _fields_ = [("at", ctypes.c_void_p), ("len", ctypes.c_size_t)]


@once
def library(o, *more):
    so = o.with_suffix(".so")
    shell(cc.clang(True), "-shared", o, *more, "-o", so)
    return ctypes.CDLL(str(so))


def fast_calls(work, name="won.ll"):
    """Functions of the finished code that call a guarded copy, and the copies"""
    text = (work / name).read_text()
    return set(re.findall(r"^define [^\n]*@([\w.$]+)\.pare\.fast\.\d+\(", text, re.M))


class Native(unittest.TestCase):
    """The same calls to the code of clang and to that of evis, with the same memory before, and all of it compared after. The memory ends where a page ends."""

    def lengths(self):
        return [*range(0, 70), 95, 96, 97, 127, 128, 129, 255, 256, 1000]

    def views(self, new, old_, call, rounds=(0,)):
        """For functions of two views: apart, the same, on top of each other in both directions, and a buffer that has the view itself in it"""
        rng, mem, calls = random.Random(5), model_check.Arena(2), 0
        libs = library(old_.o), library(new.o)
        for n in self.lengths():
            for gap in (*range(-3, 4), -31, 31, -32, 32, -n, n, n + 1, 1500):
                src, dst = (mem.hi - n, mem.hi - n + gap) if gap < 0 else (mem.hi - n - gap, mem.hi - n)
                before, got = rng.randbytes(mem.size), []
                for lib in libs:
                    ctypes.memmove(mem.lo, before, mem.size)
                    r = call(lib, View(dst, n), View(src, n))
                    got.append((r, ctypes.string_at(mem.lo, mem.size)))
                calls += 1
                self.assertEqual(got[0], got[1], (n, gap))
        for n in (40, 100, 300):  # the length and the pointer are bytes that the loop writes
            for at in (0, 8, 33, n - 16):
                got = []
                for lib in libs:
                    ctypes.memmove(mem.lo, bytes(range(256)) * (mem.size // 256), mem.size)
                    v = View.from_address(mem.lo + 512 + at)
                    v.at, v.len = mem.lo + 512, min(n, at)  # so it stops before it gets there, or is done
                    r = call(lib, v, View(mem.lo + 2048, n))
                    got.append((r, ctypes.string_at(mem.lo, mem.size)))
                self.assertEqual(got[0], got[1], (n, at))
        self.assertGreater(calls, 500)


def two(name, result=None):
    def call(lib, dst, src):
        f = getattr(lib, name)
        f.restype, f.argtypes = result, [ctypes.POINTER(View), ctypes.POINTER(View)]
        return f(ctypes.byref(dst), ctypes.byref(src))
    return call


# -- the four changes ---------------------------------------------------------------------------------------------------------

class Drafts(Native):
    """Loops that read neither a length nor a pointer from memory have a test of LLVM's own."""

    def test_nobody_asks(self):
        for more in ({}, {"EVIS_CLANG_GUARD_ALL": 0}, {"EVIS_CLANG_GUARD_ALL": "yes"}):
            r = made(PLAIN_C, **more)
            self.assertEqual((r.drafted, r.rounds), (set(), []), more)
            self.assertFalse((r.work / "drafted").exists())

    def test_somebody_asks(self):
        """Then it is drafted and proved, but LLVM has vectors for the loop itself, so it does not stay unless there is a kernel for the copy."""
        r = made(PLAIN_C, EVIS_CLANG_GUARD_ALL=1)
        self.assertEqual((r.drafted, set(r.rounds[0])), ({"add_to#0"}, {"add_to#0"}))
        self.assertRegex(r.rounds[0]["add_to#0"], "of the loop itself|kept: (vec|seq)_")
        self.assertEqual(bool(r.plan and r.plan["stage0_clang_guards"]), r.rounds[-1].get("add_to#0", "").startswith("kept"))

        def call(lib, dst, src):
            lib.add_to.restype, lib.add_to.argtypes = None, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            lib.add_to(dst.at, src.at, dst.len)
        self.views(r, plain(PLAIN_C), call)

    def test_a_length_from_memory_is_always_drafted(self):
        for more in ({}, {"EVIS_CLANG_GUARD_ALL": 1}):
            self.assertEqual(made(VIEWS_C, **more).drafted, {"scale_view#0", "digit_view#0"})


class Gate(Native):
    def test_a_guard_that_brings_nothing(self):
        """It was proved, and then thrown away: the object is what clang made, byte for byte."""
        r = made(CHAIN_C)
        self.assertEqual((r.drafted, [list(x) for x in r.rounds]), ({"chain#0"}, [["chain#0"]]))
        self.assertIn("no vector loop in the copy", r.rounds[0]["chain#0"])
        self.assertEqual(r.lock, None)
        self.assertEqual(r.o.read_bytes(), plain(CHAIN_C).o.read_bytes())
        self.assertIn(".pare.fast.0", (r.work / "survey.ll").read_text())  # this is how it would have been
        self.assertNotIn(".pare.", (r.work / "survey2.ll").read_text())

    def test_copies_that_became_memset_or_memcpy(self):
        """The loops of cJSON's print_object and of tre's backtracking. LLVM can only see a memset and a memcpy in them behind a guard, and still the guard is a loss: with fewer than
        32 turns, which is what they have in practice, the comparisons are all that anybody gets. So the guard goes, and without other engines the object is what clang made."""
        r = made(IDIOMS_C, EVIS_ENGINES="clang_guard")
        self.assertEqual(r.drafted, {"tabs#0", "copy_tags#0"})
        self.assertEqual(r.rounds[0], {"tabs#0": "dropped: no kernel, and no vector loop in the copy, only memset", "copy_tags#0": "dropped: no kernel, and no vector loop in the copy, only memcpy"})
        text = (r.work / "survey.ll").read_text()
        for f, called, least in (("tabs", "memset", 32), ("copy_tags", "memcpy", 32)):
            bodies = {k: re.search(rf"^define [^\n]*@{re.escape(k)}\(.*?^}}", text, re.M | re.S)[0] for k in (f, f"{f}.pare.fast.0")}
            self.assertIn(f"@llvm.{called}.", bodies[f"{f}.pare.fast.0"])
            self.assertNotIn("@llvm.mem", bodies[f])  # the loop itself is no such call, so this is the case that a rule for them would be about
            self.assertRegex(bodies[f], rf"icmp ugt i(32|64) [^\n]*, {least - 1}\b|icmp ult i(32|64) [^\n]*, {1 << 40}\b")
        self.assertEqual(r.lock, None)
        self.assertEqual(r.o.read_bytes(), plain(IDIOMS_C).o.read_bytes())

    def test_the_same_loops_with_all_engines(self):
        """Engine A may still take the loops as the programmer wrote them, with a proof of its own and no guard of ours. Whatever it does, the results are those of clang, also if a
        store changes the length that the loop reads again in each turn."""
        r = made(IDIOMS_C)
        self.assertTrue(all(x.startswith("dropped") for x in r.rounds[0].values()), r.rounds)
        if r.plan:
            self.assertEqual((r.plan["stage0_clang_guards"], fast_calls(r.work)), ([], set()))
        mem, seen = ctypes.create_string_buffer(8192), 0
        base, libs = ctypes.addressof(mem), (library(plain(IDIOMS_C).o), library(r.o))

        def tabs(lib, to, n):  # the struct is at 4096, and its length at 4104
            ctypes.c_uint64.from_address(base + 4104).value = n
            lib.tabs.restype, lib.tabs.argtypes = ctypes.c_uint64, [ctypes.c_void_p] * 2
            return lib.tabs(base + 4096, base + to) - base

        def copy_tags(lib, to, n, back=2048):
            (ctypes.c_int32 * 512).from_address(base + 4096 - back)[:] = [(7 * i) % 5 for i in range(512)]
            ctypes.c_int32.from_address(base + 4100).value = n
            lib.copy_tags.restype, lib.copy_tags.argtypes = None, [ctypes.c_void_p] * 3
            return lib.copy_tags(base + 4096, base + to, base + 4096 - back)
        for n in (*range(0, 70), 100, 127, 128, 129, 255):
            for f, places in ((tabs, (0, 1, 4112, 4104 - 9, 4104 - 20, 4104 - 40, 4104 - 100)), (copy_tags, (0, 4104, 2048, 2052, 2044, 4100 - 12, 4100 - 80, 4100 - 160, 4100 - 400))):
                for to in places:
                    got = []
                    for lib in libs:
                        ctypes.memmove(mem, bytes(range(251)) * 32, 8032)
                        got.append((f(lib, to, n), mem.raw))
                    self.assertEqual(got[0], got[1], (f.__name__, to, n))
                    seen += 1
        self.assertGreater(seen, 1000)

    def test_guards_that_stay(self):
        r = made(VIEWS_C)
        self.assertEqual(set(r.rounds[-1]), {"scale_view#0", "digit_view#0"})
        self.assertTrue(all(x.startswith("kept") for x in r.rounds[-1].values()), r.rounds)
        self.assertEqual({g["id"] for g in r.plan["stage0_clang_guards"]}, {"scale_view#0", "digit_view#0"})
        self.assertTrue(all(g["proof"].startswith("bitwuzla+z3:") for g in r.plan["stage0_clang_guards"]))
        self.assertEqual(fast_calls(r.work), {"scale_view", "digit_view"})
        self.assertEqual({x["why"] for x in r.applied if x["action"] == "guarded"}, {""})
        for f in ("scale_view", "digit_view"):
            self.views(r, plain(VIEWS_C), two(f))

    def test_both_reasons(self):
        """With the kernels of our engines, and with nothing but LLVM's vectorizer. A copy that has neither goes."""
        r = made(VIEWS_C)
        self.assertRegex(r.rounds[-1]["digit_view#0"], r"kept: (vec|seq)_\w+$")
        self.assertIn("digit_view.pare.fast.0", {x["function"] for x in r.plan["stage2_lowering"]})
        r = made(VIEWS_C, EVIS_ENGINES="clang_guard")
        self.assertIn("vector code of the copy, and not of the loop itself", r.rounds[-1]["scale_view#0"])
        self.assertEqual(r.plan["stage2_lowering"], [])
        self.views(r, plain(VIEWS_C), two("scale_view"))

    def test_one_goes_and_one_stays(self):
        """The function around them is another one when the first is gone. So it is surveyed again, and everything in the plan is about the code that is compiled."""
        r = made(BOTH_C)
        self.assertEqual(r.drafted, {"both#0", "both#1"})
        self.assertEqual([{k: v.split(":")[0] for k, v in x.items()} for x in r.rounds], [{"both#0": "dropped", "both#1": "kept"}, {"both#1": "kept"}])
        self.assertEqual([g["id"] for g in r.plan["stage0_clang_guards"]], ["both#1"])
        self.assertEqual([x for x in r.lock["skipped"] if "not the one that was proved" in x.get("why", "") or "draft" in x.get("why", "")], [])
        self.assertEqual(fast_calls(r.work), {"both"})
        self.views(r, plain(BOTH_C), two("both", ctypes.c_uint32))

    def test_no_engine_no_guard(self):
        self.assertEqual(made(VIEWS_C, EVIS_ENGINES="seq").drafted, set())


def opt(name, ll, plugin=None, passes="default<O3>", debug=False, **env):
    """(IR, what it said)"""
    out = place("opt") / f"{name}.ll"
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("EVIS_", "PARE_"))}
    r = subprocess.run([str(old.llvm() / "opt"), *([f"-load-pass-plugin={plugin}"] if plugin else []), f"-passes={passes}", *(["-debug-pass-manager"] if debug else []), "-S", str(ll), "-o", str(out)],
                       env={**clean, **{k: str(v) for k, v in env.items()}}, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if r.returncode:
        raise AssertionError(r.stderr[-3000:])
    return out.read_text(), r.stderr


RUST = """#![crate_type = "lib"]
#[no_mangle] pub fn digits(to: &mut [u8], from: &[u8]) { for (a, b) in to.iter_mut().zip(from) { *a = b"0123456789abcdef"[(*b & 15) as usize]; } }
#[no_mangle] pub fn find(x: &[u8]) -> usize { x.iter().position(|&c| c == b'"' || c == b'\\\\' || c < 32).unwrap_or(x.len()) }
#[no_mangle] pub fn sum(x: &[u32]) -> u32 { x.iter().fold(0, |a, &b| a.wrapping_add(b)) }
"""


@once
def rust():
    f = place("rust") / "r.rs"
    f.write_text(RUST)
    shell("rustc", "-Copt-level=3", "-Ctarget-cpu=x86-64-v3", "-Cno-prepopulate-passes", "-Ccodegen-units=1", "--emit=llvm-ir", f, "-o", f.with_suffix(".ll"))
    return f.with_suffix(".ll")


@once
def cpp():
    return old.raw(plain(VECTORS_CPP, ".cpp").source, place("rust") / "v.ll", FLAGS)


def looked(name, ll, **more):
    """A survey with everything on: (IR, what was said, {file below the folder: its lines without the numbers of processes})"""
    where = place("looks") / name
    env = driver.Libevis.survey_env(None, where)
    for p in env.values():
        if isinstance(p, Path):
            p.mkdir(parents=True)
    text, said = opt(f"look-{name}", ll, evis(), **{**env, **more})
    files = {}
    for f in sorted(x for x in where.rglob("*") if x.is_file()):
        files.setdefault(re.sub(r"\d{3,}", "N", str(f.relative_to(where).parent / f.name.split("-")[0])), []).extend(sorted(f.read_text().splitlines()))
    return text, said, files


class Hook(Native):
    def test_as_it_always_was(self):
        """Without the variable, with its default, and with a word that nobody knows: the same code, contracts and surveys, for Rust and for C++."""
        for name, ll in (("rust", rust()), ("cpp", cpp())):
            text, said, files = looked(f"{name}-none", ll)
            self.assertNotIn("vectorizer_start", json.dumps({k: v for k, v in files.items()}))
            self.assertGreater(len(files), 4)
            for value in ("optimizer_early", "", "somewhere"):
                again = looked(f"{name}-{value or 'empty'}", ll, EVIS_PIPELINE_HOOK=value)
                self.assertEqual((again[0], again[2]), (text, files), value)
                self.assertEqual("EVIS_PIPELINE_HOOK=somewhere: optimizer_early or vectorizer_start, ignored" in again[1], value == "somewhere")
                self.assertNotIn("EVIS_PIPELINE_HOOK", said)

    def test_rustc_never_gets_it(self):
        with mock.patch.dict(os.environ, {"EVIS_PIPELINE_HOOK": "vectorizer_start"}):
            self.assertNotIn("EVIS_PIPELINE_HOOK", driver.clean())

    def test_in_front_of_a_link(self):
        """The link has a place of its own for all of this, so in front of it nothing moves."""
        for passes in ("lto-pre-link<O3>", "thinlto-pre-link<O3>"):
            a, b = (opt(f"pre-{passes[:4]}-{len(env)}", rust(), evis(), passes, debug=True, EVIS_SURVEY=place(f"pre-{passes[:4]}-{len(env)}"), **env) for env in ({}, {"EVIS_PIPELINE_HOOK": "vectorizer_start"}))
            ours = lambda said: re.findall(r"Running pass: (evis::\S+) on (\S+)", said)  # noqa: E731
            self.assertEqual((a[0], ours(a[1])), (b[0], ours(b[1])), passes)

    def test_order_of_passes(self):
        """The inliner is in front of both places. What stands between them are a few passes that turn floats into integers and look at globals."""
        orders = {}
        for hook in ("optimizer_early", "vectorizer_start"):
            where = place(f"order-{hook}")
            _, said = opt(f"order-{hook}", cpp(), evis(), debug=True, EVIS_SURVEY=where, EVIS_CONTRACT_OUT=where, EVIS_CONTRACT_MODE="full", EVIS_CLANG_GUARD="draft", EVIS_PIPELINE_HOOK=hook)
            orders[hook] = [(m[1].split("::")[-1], m[2]) for m in re.finditer(r"Running pass: (\S+) on (\S+)", said)]
        at = lambda hook, name: [i for i, (p, _) in enumerate(orders[hook]) if p == name]  # noqa: E731
        for hook, order in orders.items():
            self.assertLess(max(at(hook, "InlinerPass")), min(at(hook, "EvisClangGuardPass")), hook)
            self.assertLess(max(at(hook, "EvisClangGuardPass")), min(at(hook, "EvisContractPass")), hook)
            for f in {f for p, f in order if p == "LoopVectorizePass" and not re.search(r"\.\d+$", f)}:  # and all of it is in front of the vectorizer (x.3 is a copy on which the hints pass tries something)
                ours = [i for i in at(hook, "EvisContractPass") if order[i][1] in (f, "[module]")]
                self.assertTrue(ours and ours[0] < order.index(("LoopVectorizePass", f)), (hook, f))
        on =lambda hook, name: {where == "[module]" for p, where in orders[hook] if p == name}  # noqa: E731
        for name in ("EvisContractPass", "EvisHintsPass", "EvisSurveyPass"):
            self.assertEqual((on("optimizer_early", name), on("vectorizer_start", name)), ({True}, {False}), name)
        self.assertEqual(len(at("optimizer_early", "EvisLinkSurveyPass")), 0)
        begin, end = at("vectorizer_start", "EvisLinkSurveyPass")
        self.assertLess(begin, min(at("vectorizer_start", "EvisSurveyPass")))
        self.assertLess(max(at("vectorizer_start", "EvisSurveyPass")), end)

    def test_everything_is_written(self):
        """The surveys that are collected function by function too. Both places see the same loops: nothing that C++ hides from the one is open to the other."""
        for name, ll in (("rust", rust()), ("cpp", cpp())):
            early, late = (looked(f"{name}-all-{h}", ll, EVIS_PIPELINE_HOOK=h) for h in ("optimizer_early", "vectorizer_start"))
            self.assertEqual({k.split("/")[1] for k in late[2] if k.startswith("survey/")}, {k.split("/")[1] for k in early[2] if k.startswith("survey/")})

            def loops(files):
                rows = [json.loads(x) for k, xs in files.items() if k.startswith("contracts/") for x in xs if x.startswith("{")]
                return {(r["metadata"]["function"], r["metadata"]["header_block"], r["contract_complete"]) for r in rows if r.get("kind") == "loop"}, {r["metadata"]["hook"] for r in rows if r.get("kind") == "loop"}
            (a, x), (b, y) = loops(early[2]), loops(late[2])
            self.assertEqual((x, y), ({"optimizer_early"}, {"vectorizer_start"}))
            self.assertEqual(a, b)
            self.assertTrue(a)
            self.assertEqual(early[0], late[0], "a survey changes nothing")

    def test_a_loop_in_c_plus_plus(self):
        """std::vector and a template, from bin/evis-c++: a contract, a proof by both solvers, a kernel, and the same bytes. At both places."""
        self.assertEqual(made(VECTORS_CPP, ".cpp").plan, made(VECTORS_CPP, ".cpp", EVIS_PIPELINE_HOOK="vectorizer_start").plan)  # that is what C++ gets
        for hook in ("vectorizer_start", "optimizer_early"):
            r = made(VECTORS_CPP, ".cpp", EVIS_PIPELINE_HOOK=hook)
            rows = [x for x in r.plan["stage2_lowering"] if "to_digits" in x["function"]]
            self.assertEqual([(x["hook"], x["proof"].split(":")[0]) for x in rows], [(hook, "bitwuzla+z3")])
            self.assertEqual([x["action"] for x in r.applied if "to_digits" in x.get("function", "") and x.get("kind") == rows[0]["kind"]], ["lowered"])
            self.assertNotEqual(r.o.read_bytes(), plain(VECTORS_CPP, ".cpp").o.read_bytes())
            self.digits(r)

    def digits(self, r):
        rng, mem = random.Random(3), model_check.Arena(2)
        libs = [library(x.o) for x in (plain(VECTORS_CPP, ".cpp"), r)]
        name = "_Z9to_digitsPhRKSt6vectorIhSaIhEE"
        for n in self.lengths():
            for off in (0, 1, 31):
                before, got = rng.randbytes(mem.size), []
                src, dst = mem.hi - n, mem.lo + off
                for lib in libs:
                    ctypes.memmove(mem.lo, before, mem.size)
                    vector = (ctypes.c_void_p * 3)(src, src + n, src + n)  # begin, end, end of what it has room for
                    getattr(lib, name).argtypes = [ctypes.c_void_p, ctypes.c_void_p]
                    getattr(lib, name)(dst, vector)
                    got.append(ctypes.string_at(mem.lo, mem.size))
                self.assertEqual(got[0], got[1], (n, off))
                self.assertEqual(got[1][off:off + n], bytes(b"0123456789abcdef"[x & 15] for x in before[mem.size - n:]))

    def test_words(self):
        for f, want in (("a.c", "vectorizer_start" if "c" in cc.LATE_FOR else "optimizer_early"), ("a.cc", "vectorizer_start"), ("a.cpp", "vectorizer_start"), ("a.cxx", "vectorizer_start"), ("a.C", "vectorizer_start"), ("a.c++", "vectorizer_start")):
            with mock.patch.dict(os.environ):
                os.environ.pop("EVIS_PIPELINE_HOOK", None)
                self.assertEqual(cc.hook_for(Path(f)), want)
                for hook in ("optimizer_early", "vectorizer_start"):
                    os.environ["EVIS_PIPELINE_HOOK"] = hook
                    self.assertEqual(cc.hook_for(Path(f)), hook)
                os.environ["EVIS_PIPELINE_HOOK"] = "late"
                self.assertRaisesRegex(driver.Failed, "optimizer_early or vectorizer_start", cc.hook_for, Path(f))


class Throws(unittest.TestCase):
    """THROWS_CPP: both functions have __gxx_personality_v0. In one the loop with the guard throws nothing, in the other it does."""

    def test_which_loops(self):
        r = made(THROWS_CPP, ".cpp")
        raw = (r.work / "draft.ll").read_text()
        for f in ("grow_and_scale", "throws_inside"):
            self.assertRegex(raw, rf"(?m)^define [^\n]*{f}[^\n]*personality ptr @__gxx_personality_v0")
        self.assertEqual({re.sub(r"^_Z\d+|R.*(?=#)", "", x).split("#")[0] for x in r.drafted}, {"grow_and_scale"})
        self.assertTrue(any(v.startswith("kept") for v in r.rounds[-1].values()), r.rounds)
        text = (r.work / "won.ll").read_text()
        (head,) = re.findall(r"^define [^\n]*grow_and_scale[^\n]*\.pare\.fast\.\d+\([^\n]*", text, re.M)
        self.assertNotIn("personality", head)
        attributes = re.search(rf"^attributes {re.search(r'#[0-9]+', head)[0]} = {{([^\n]*)}}", text, re.M)[1]
        self.assertIn("nounwind", attributes)
        self.assertIn("noinline", attributes)

    def test_why_not(self):
        """Every reason that has to do with exceptions, from the log of the pass"""
        r, log = made(THROWS_CPP, ".cpp"), place("throws") / "log.jsonl"
        opt("throws", r.work / "raw.ll", evis(), EVIS_CLANG_GUARD="draft", EVIS_SURVEY=place("throws") / "s", EVIS_SURVEY_ENGINES="clang_guard", EVIS_LOG=log)
        said = {x["loop"]: (x["action"], x["why"]) for x in map(json.loads, log.read_text().splitlines()) if "loop" in x}
        inside = {k: v for k, v in said.items() if "throws_inside" in k}
        self.assertTrue(inside)
        for action, why in inside.values():
            self.assertEqual(action, "skipped")
            self.assertIn(why, ("a call", "a terminator that is no branch", "exception handling", "something in the loop may unwind"))

    def test_the_same_results(self):
        """Also what is thrown, when, and what the destructor has seen. With both vectors the same one, too."""
        r = made(THROWS_CPP, ".cpp")
        harness = plain(HARNESS_CPP, ".cpp").o
        runs = []
        for x in (plain(THROWS_CPP, ".cpp"), r):
            lib = library(x.o, harness)
            lib.run.restype, lib.run.argtypes = ctypes.c_long, [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int]
            runs.append(lib.run)
        rng, thrown = random.Random(9), 0
        for what in (0, 1):
            for n in (*range(0, 40), 64, 100, 255, 1000):
                for more, same in ((0, 0), (5, 0), (70, 0), (0, 1)):
                    before, got = rng.randbytes(2 * n + 2 * more + 64), []
                    for run in runs:
                        mem = ctypes.create_string_buffer(before, len(before))
                        got.append((run(what, mem, n, more, same), mem.raw))
                    self.assertEqual(got[0], got[1], (what, n, more, same))
                    thrown += what == 1 and n > 100
        self.assertGreater(thrown, 4)


class Sanitized(unittest.TestCase):
    """The plugin with ASan and UBSan: it drafts, surveys at both places and finishes a plan, and writes what the one without them writes."""
    SANE = {"ASAN_OPTIONS": "detect_leaks=0:alloc_dealloc_mismatch=0:detect_container_overflow=0:halt_on_error=1", "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1"}

    def both(self, name, ll, **env):
        find = lambda x: shell("g++", f"-print-file-name={x}").stdout.strip()  # noqa: E731
        want, _ = opt(f"{name}-release", ll, evis(), **env, EVIS_SURVEY=place(f"sane/{name}-release"))
        got, said = opt(f"{name}-asan", ll, evis(sanitize=True), **env, EVIS_SURVEY=place(f"sane/{name}-asan"), LD_PRELOAD=f"{find('libasan.so')} {find('libubsan.so')}", **self.SANE)
        self.assertNotRegex(said, "AddressSanitizer|runtime error")
        self.assertEqual(got, want)
        return got

    def test_all_steps(self):
        for source, suffix in ((VIEWS_C, ".c"), (BOTH_C, ".c"), (THROWS_CPP, ".cpp"), (VECTORS_CPP, ".cpp")):
            work = made(source, suffix).work
            for hook in ("optimizer_early", "vectorizer_start"):
                name = f"{work.parent.parent.name}-{hook}"
                where = {"EVIS_PIPELINE_HOOK": hook, "EVIS_CONTRACT_OUT": place(f"sane/{name}-contracts"), "EVIS_CONTRACT_MODE": "full", "EVIS_SURVEY_ENGINES": "all"}
                self.both(f"{name}-draft", work / "raw.ll", **where, EVIS_CLANG_GUARD="draft", EVIS_CLANG_GUARD_ALL=1)
                if (work / "evis_plan.json").exists() and hook == cc.hook_for(Path(f"x{suffix}")):
                    text = self.both(f"{name}-plan", work / "raw.ll", EVIS_PIPELINE_HOOK=hook, EVIS_PLAN=work / "evis_plan.json", EVIS_CLANG_GUARD="plan")
                    self.assertEqual(".pare.fast." in text, source is not VECTORS_CPP)


if __name__ == "__main__":
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE: a crash is not written to disk, which can stall WSL
    unittest.main()
