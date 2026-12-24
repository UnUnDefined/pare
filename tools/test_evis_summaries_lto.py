#!/usr/bin/env python3
"""Summaries of inner loops and called functions, from the extractor in a fat LTO link to a proof about the caller.

    python3 -B tools/test_evis_summaries_lto.py [names of tests]

Uses the real target/evis/libevis.so. For the pipeline of a link it builds a second library in which evis_plugin.cpp has the four lines that Wave F.1
will add (`wired_plugin`). Nothing here is a mock: contracts come from LLVM IR or rustc, proofs from both solvers.
"""
import copy
import dataclasses
import functools
import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from evis_contract import blackboard, summaries, summary_verify  # noqa: E402
from evis_contract.types import Interval  # noqa: E402
from pare_alive2 import noundef_gate  # noqa: E402
from pare_contract import branches, cases, census, hacks, laws, region, schema, verify  # noqa: E402

PLUGIN = ROOT / "llvm-plugin"
WORK = ROOT / "target/wf4-test"
RUN = WORK / f"run-{os.getpid()}"
FLAGS = "calls,undef,float,acyclic=400"
HEAD = """target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
"""


# -- tools ----------------------------------------------------------------------------------------------------------------

def run(cmd, env=None, ok=True, **kw):
    clean = {k: v for k, v in os.environ.items() if not re.match(r"EVIS_(?!SLOT|WORKERS|CPP|BUILD)|PARE_(?!LLVM|RUST|WORKERS|BUILD)", k)}
    r = subprocess.run([str(c) for c in cmd], env={**clean, **{k: str(v) for k, v in (env or {}).items()}}, capture_output=True, text=True, **kw)
    if ok and r.returncode:
        raise AssertionError(f"{' '.join(map(str, cmd))[:300]}\nexit {r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-5000:]}")
    return r


@functools.cache
def dev():
    return Path(run([PLUGIN / "fetch_headers.sh"]).stdout.split()[-1])


@functools.cache
def sysroot():
    return Path(run(["rustc", "--print", "sysroot"]).stdout.strip())


def llvm(name, *args, env=None, **kw):
    return run([dev() / "bin" / name, *args], env={"LD_LIBRARY_PATH": sysroot() / "lib", **(env or {})}, **kw)


@functools.cache
def evis():
    r = run([PLUGIN / "build_evis.sh"])
    assert "warning" not in r.stderr, r.stderr
    return Path(r.stdout.split()[-1])


# What Wave F.1 adds to evis_plugin.cpp, which is frozen now.
GLUE = (("using Contract = contract::EvisContractPass;\n", "using Contract = contract::EvisContractPass;\n} // namespace\nnamespace contract { EvisContractPass fullLinkContract(OptimizationLevel L); }\nnamespace {\n"),
        ("      if (!Quiet(L) && Me->surveys(Engine_Seq | Engine_Parsers))\n        MPM.addPass(EvisLinkSurveyPass(Me->Survey, /*End=*/false));\n",
         "      if (!Quiet(L) && Me->describes())\n        MPM.addPass(contract::fullLinkContract(L));\n      if (!Quiet(L) && Me->surveys(Engine_Seq | Engine_Parsers))\n        MPM.addPass(EvisLinkSurveyPass(Me->Survey, /*End=*/false));\n"))


@functools.cache
def wired_plugin():
    """The same library with the pass at FullLinkTimeOptimizationEarly."""
    to = WORK / "wired"
    for d in ("src", "include", "evis"):
        for f in (PLUGIN / d).iterdir():
            if f.is_file():
                data = f.read_text()
                for old, new in GLUE if f.name == "evis_plugin.cpp" else ():
                    assert data.count(old) == 1, old
                    data = data.replace(old, new)
                put(to / "llvm-plugin" / d / f.name, data)
    for n in ("build_evis.sh", "fetch_headers.sh"):
        put(to / "llvm-plugin" / n, (PLUGIN / n).read_text())
        (to / "llvm-plugin" / n).chmod(0o755)
    return Path(run([to / "llvm-plugin/build_evis.sh", to / "lib"]).stdout.split()[-1])


def put(path, text):
    if not path.exists() or path.read_text() != text:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def folder():
    RUN.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(dir=RUN))


def written(d):
    return [json.loads(x) for f in sorted(Path(d).glob("*.jsonl")) for x in f.read_text().splitlines()]


def only_contracts(xs):
    return [c for c in xs if c.get("schema") == schema.REGION]


def extract(source, passes="evis-contract-module", plugin=None, flags=FLAGS, **env):
    """The contracts of a module, in the order in which they are written. `source`: IR as text or a file."""
    d = folder()
    if isinstance(source, str):
        (d / "in.ll").write_text(source)
        source = d / "in.ll"
    (d / "out").mkdir()
    llvm("opt", f"-load-pass-plugin={plugin or evis()}", f"-passes={passes}", "-disable-output", source, env={"EVIS_CONTRACT_OUT": d / "out", "EVIS_CONTRACT_FLAGS": flags, **env})
    return only_contracts(written(d / "out"))


def by_id(contracts):
    return {c["metadata"]["region_id"]: c for c in contracts}


def family(contracts, top, proofs=(), without=()):
    """The region `top` with all below it, and summaries of these that were made bottom-up."""
    contracts = list(contracts)
    known = {s.region_id: s for _, _, s in summaries.bottom_up(contracts, None, proofs) if s is not None and s.region_id not in without}
    all_ = by_id(contracts)
    return census.family(all_[top], {k: c for k, c in all_.items() if k != top}, known)


def proved(r, claim):
    with verify.one_builder():
        return hacks.gate(r, hacks.Candidate("test", claim))


def with_summaries(r, claim):
    """The gate as it is, with the methods of verify.Region that Wave F.1 puts in."""
    with summary_verify.wired(), summary_verify.about(r):
        return proved(summary_verify.strengthened(r).region, claim)


def stepped(r, memory=None):
    """(the SummaryRegion, its step) for one turn about which nothing is known."""
    b = verify.builder()
    x = summary_verify.SummaryRegion(r.contract, b, region=r)
    c = r.contract
    return x, x.step(x.symbols(), b.sym("K", 64) if c["kind"] == "loop" else None, memory or verify.Memory(b, "M"))


def both(b, hyps, goal):
    """('unsat' or 'sat' or 'unknown') of each solver for a counterexample, asked one by one and without the rewriter's help."""
    s = verify.session(b)
    asked = [*hyps, b.inv(goal)]
    return tuple(s.ask(x, asked, False, 20000) for x in (verify.InBitwuzla, verify.InZ3))


# -- programs -------------------------------------------------------------------------------------------------------------

def rounds(n, x="%x", w=32, poly=0xEDB88320):
    """n steps of a reflected CRC, written out. More than 160 instructions are no longer copied into the caller."""
    out = []
    for i in range(n):
        y = x if not i else f"%r{i - 1}"
        out += [f"  %b{i} = and i{w} {y}, 1", f"  %m{i} = sub i{w} 0, %b{i}", f"  %p{i} = and i{w} %m{i}, {poly - (1 << w) if poly >> w - 1 else poly}",
                f"  %s{i} = lshr i{w} {y}, 1", f"  %r{i} = xor i{w} %s{i}, %p{i}"]
    return "\n".join(out), f"%r{n - 1}"


def padded(n=130):
    """8 steps of a CRC, and constants on top until it is too long to be copied into the caller. For a solver it is as easy as the 8 steps."""
    body, last = rounds(8)
    total, out = 0, [body]
    for i in range(n):
        k = (i + 1) * 0x9E3779B9 & 0xFFFFFFFF
        total ^= k
        out.append(f"  %z{i} = xor i32 {last}, {k - (1 << 32) if k >> 31 else k}")
        last = f"%z{i}"
    return "\n".join(out), last, total


BODY, LAST, TOTAL = padded()
PURE = HEAD + f"""
define internal noundef i32 @crc_word(i32 noundef %x) noinline nounwind memory(none) {{
{BODY}
  ret i32 {LAST}
}}

; carries a CRC through a call in each turn
define i32 @crc_all(ptr noundef nonnull %s, i64 noundef range(i64 1, 1000000) %n, i32 noundef %start) nounwind {{
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %c = phi i32 [ %start, %entry ], [ %next, %loop ]
  %p = getelementptr inbounds i32, ptr %s, i64 %i
  %v = load i32, ptr %p, !noundef !0
  %in = xor i32 %v, %c
  %next = call i32 @crc_word(i32 %in)
  %i1 = add nuw nsw i64 %i, 1
  %e = icmp eq i64 %i1, %n
  br i1 %e, label %out, label %loop
out:
  ret i32 %next
}}

; all bits of the result but the lowest three are gone, however long it takes to see that
define internal noundef i32 @small(i32 noundef range(i32 0, 1000) %x) noinline nounwind memory(none) {{
{BODY}
  %q = and i32 {LAST}, 7
  ret i32 %q
}}

define i32 @never(i32 noundef range(i32 0, 500) %x) nounwind {{
  %a = call i32 @small(i32 %x)
  %big = icmp ugt i32 %a, 7
  br i1 %big, label %dead, label %fine
dead:
  call void @panic()
  unreachable
fine:
  %y = shl i32 %a, 2
  ret i32 %y
}}

; nobody says that %x is less than 1000
define i32 @unsure(i32 noundef %x) nounwind {{
  %a = call i32 @small(i32 %x)
  %big = icmp ugt i32 %a, 7
  br i1 %big, label %dead, label %fine
dead:
  call void @panic()
  unreachable
fine:
  ret i32 %a
}}

; the test in front of the call says it
define i32 @guarded(i32 noundef %x) nounwind {{
  %ok = icmp ult i32 %x, 1000
  br i1 %ok, label %do, label %fine
do:
  %a = call i32 @small(i32 %x)
  %big = icmp ugt i32 %a, 7
  br i1 %big, label %dead, label %fine
dead:
  call void @panic()
  unreachable
fine:
  %r = phi i32 [ 0, %0 ], [ %a, %do ]
  ret i32 %r
}}

declare void @panic() noreturn cold
!0 = !{{}}
"""

PANICS = HEAD + f"""
define internal noundef i32 @checked(i32 noundef %x) noinline nounwind {{
{BODY}
  %q = and i32 {LAST}, 7
  %bad = icmp eq i32 %x, 77
  br i1 %bad, label %dead, label %fine
dead:
  call void @panic()
  unreachable
fine:
  ret i32 %q
}}

define i32 @caller(i32 noundef %x) nounwind {{
  %a = call i32 @checked(i32 %x)
  %big = icmp ugt i32 %a, 7
  br i1 %big, label %dead, label %fine
dead:
  call void @panic()
  unreachable
fine:
  ret i32 %a
}}
declare void @panic() noreturn cold
"""


def streams(a="noalias", b="noalias", through="ptr %b"):
    """Reads A[i], has B written by a function with a loop, and reads A[i] again: the same value, if it was B alone."""
    return HEAD + f"""
define internal void @fill(ptr noundef nonnull %d, ptr noundef %end, i8 noundef %v) noinline nounwind {{
entry:
  br label %loop
loop:
  %p = phi ptr [ %d, %entry ], [ %p1, %loop ]
  store i8 %v, ptr %p
  %p1 = getelementptr inbounds i8, ptr %p, i64 1
  %c = icmp eq ptr %p1, %end
  br i1 %c, label %out, label %loop
out:
  ret void
}}

define i64 @twice(ptr {a} noundef nonnull %a, ptr {b} noundef nonnull %b, ptr noundef nonnull %at, i64 noundef range(i64 1, 1000) %n) nounwind {{
entry:
  %far = load ptr, ptr %at
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %s = phi i64 [ 0, %entry ], [ %s1, %loop ]
  %pa = getelementptr inbounds i64, ptr %a, i64 %i
  %x = load i64, ptr %pa
  %old = load i8, ptr %b
  %pb = getelementptr inbounds i8, ptr %b, i64 64
  call void @fill({through}, ptr %pb, i8 1)
  %y = load i64, ptr %pa
  %new = load i8, ptr %b
  %d = sub i64 %y, %x
  %o = zext i8 %old to i64
  %w = zext i8 %new to i64
  %t0 = add i64 %d, %o
  %t1 = add i64 %t0, %w
  %s1 = add i64 %s, %t1
  %i1 = add nuw nsw i64 %i, 1
  %e = icmp eq i64 %i1, %n
  br i1 %e, label %out, label %loop
out:
  ret i64 %s1
}}
"""


NEST = HEAD + """
define i64 @nest(ptr noalias noundef nonnull %a, ptr noalias noundef nonnull %b, i64 noundef range(i64 1, 1000) %n, i64 noundef range(i64 1, 64) %m) nounwind {
entry:
  br label %outer
outer:
  %i = phi i64 [ 0, %entry ], [ %i1, %latch ]
  %row = phi ptr [ %b, %entry ], [ %row1, %latch ]
  %s = phi i64 [ 0, %entry ], [ %s1, %latch ]
  %pa = getelementptr inbounds i64, ptr %a, i64 %i
  %x = load i64, ptr %pa
  br label %inner
inner:
  %w = phi ptr [ %row, %outer ], [ %w1, %inner ]
  %j = phi i64 [ 0, %outer ], [ %j1, %inner ]
  store i64 %j, ptr %w
  %w1 = getelementptr inbounds i64, ptr %w, i64 1
  %j1 = add nuw nsw i64 %j, 1
  %ce = icmp eq i64 %j1, %m
  br i1 %ce, label %latch, label %inner
latch:
  %y = load i64, ptr %pa
  %d = sub i64 %y, %x
  %s0 = add i64 %s, %d
  %s1 = add i64 %s0, %x
  %row1 = getelementptr inbounds i8, ptr %row, i64 4096
  %i1 = add nuw nsw i64 %i, 1
  %e = icmp eq i64 %i1, %n
  br i1 %e, label %out, label %outer
out:
  ret i64 %s1
}
"""

BODY64, LAST64 = rounds(40, "%x", 64, 0xC96C5795D7870F42)
CYCLE = HEAD + f"""
define internal i64 @f(i64 noundef %x) noinline nounwind {{
  %z = icmp eq i64 %x, 0
  br i1 %z, label %end, label %more
more:
  %y = lshr i64 %x, 1
  %r = call i64 @g(i64 %y)
  ret i64 %r
end:
  ret i64 0
}}
define internal i64 @g(i64 noundef %x) noinline nounwind {{
{BODY64}
  %r = call i64 @f(i64 %x)
  ret i64 %r
}}
define i64 @start(i64 noundef %x) nounwind {{
  %r = call i64 @g(i64 %x)
  ret i64 %r
}}
"""


@functools.cache
def _module(text, passes):
    return json.dumps(extract(text, passes))


def module(text, passes="evis-contract-module"):
    return json.loads(_module(text, passes))


def panic_exit(c):
    return next(i for i, x in enumerate(c["exits"]) if x["target_kind"] == "noreturn_panic")


def loads_of(c, arg):
    return [i for i, e in enumerate(c["effects"]) if e["kind"] == "load" and c["objects"][e["object"]].get("arg") == arg]


def the_call(c):
    return next(i for i, e in enumerate(c["effects"]) if e["kind"] in schema.CALLS)


def law_of(contracts, name):
    """The proof that a function is what its terms say."""
    return proved(region.RegionContract(by_id(contracts)[name]), laws.Law())


# -- the extractor --------------------------------------------------------------------------------------------------------

class Objects(unittest.TestCase):
    """What calls and inner loops do to memory is said by argument and not `anywhere`."""

    def says(self, c, what):
        e = c["effects"][the_call(c)]
        return {-1 if o < 0 else c["objects"][o].get("arg", c["objects"][o]["kind"]) for o in e[what]}

    def test_a_pointer_that_walks(self):
        cs = by_id(module(streams()))
        self.assertEqual(self.says(cs["fill#fn"], "writes"), {0})
        self.assertEqual(self.says(cs["twice#L0"], "writes"), {1})
        self.assertEqual(self.says(cs["twice#L0"], "reads"), set())
        for c in cs.values():
            self.assertTrue(census.family(c, cs).check().ok, c["metadata"]["region_id"])

    def test_a_pointer_that_the_outer_loop_moves(self):
        c = by_id(module(NEST))["nest#L0"]
        self.assertEqual(self.says(c, "writes"), {1})
        a, b = (next(i for i, o in enumerate(c["objects"]) if o.get("arg") == n) for n in (0, 1))
        self.assertIn("no_alias", {d["relation"] for d in c["footprint"]["dependences"] if (d["store_object"], d["other_object"]) == (b, a)})

    def test_one_of_two(self):
        """Through a phi of two arguments: both, and nothing else. Python finds the same from the terms, for a direct access and for one in a loop."""
        for loop in (False, True):
            read = "  %x = load i64, ptr %p\n" if not loop else """  br label %loop
loop:
  %q = phi ptr [ %p, %m ], [ %q1, %loop ]
  %x = load i64, ptr %q
  %q1 = getelementptr inbounds i64, ptr %q, i64 1
  %e = icmp eq i64 %x, 0
  br i1 %e, label %out, label %loop
out:
"""
            text = HEAD + f"""
define internal i64 @either(ptr noundef %a, ptr noundef %b, i64 noundef %c, ptr noundef %z) noinline nounwind {{
{rounds(40, "%c", 64, 0xC96C5795D7870F42)[0]}
  %t = icmp ugt i64 {LAST64}, 5
  br i1 %t, label %l, label %r
l:
  %a8 = getelementptr inbounds i8, ptr %a, i64 8
  br label %m
r:
  %far = getelementptr inbounds i8, ptr %b, i64 16
  br label %m
m:
  %p = phi ptr [ %a8, %l ], [ %far, %r ]
{read}  ret i64 %x
}}
define i64 @top(ptr noundef %a, ptr noundef %b, ptr noundef %z) nounwind {{
  %x = call i64 @either(ptr %a, ptr %b, i64 3, ptr %z)
  ret i64 %x
}}"""
            with self.subTest(loop=loop):
                cs = by_id(module(text))
                self.assertEqual(self.says(cs["top#fn"], "reads"), {0, 1})
                r = census.family(cs["top#fn"], cs)
                self.assertEqual(r.check().problems, [])
                self.assertEqual(summaries.behaviour(cs["either#fn"])[3], {0, 1})
                lie = copy.deepcopy(cs["top#fn"])  # half of it left out
                lie["effects"][the_call(lie)]["reads"].pop()
                self.assertFalse(census.family(lie, cs).check().ok)

    def test_a_pointer_that_a_loop_hands_out(self):
        """Behind a loop the function goes on where the loop stopped. Where that is stands in the contract of the loop."""
        text = HEAD + """
define internal i64 @behind(ptr noundef %a, ptr noundef %b, ptr noundef %end) noinline nounwind {
entry:
  br label %loop
loop:
  %p = phi ptr [ %b, %entry ], [ %p1, %loop ]
  %v = load i8, ptr %p
  %p1 = getelementptr inbounds i8, ptr %p, i64 1
  %c = icmp eq i8 %v, 0
  br i1 %c, label %out, label %loop
out:
  %q = phi ptr [ %p1, %loop ]
  %x = load i64, ptr %q
  ret i64 %x
}
define i64 @top(ptr noundef %a, ptr noundef %b, ptr noundef %end) nounwind {
  %x = call i64 @behind(ptr %a, ptr %b, ptr %end)
  ret i64 %x
}"""
        cs = by_id(module(text))
        self.assertEqual(self.says(cs["top#fn"], "reads"), {1})
        self.assertEqual(census.family(cs["top#fn"], cs).check().problems, [])
        c = cs["behind#fn"]
        self.assertIn(("unknown", None), summaries.touches(c, False))  # alone it does not say
        self.assertEqual(summaries.touches(c, False, cs.get), {("argument", 1)})
        i = the_call(c)
        for change in ("other", "none", "itself"):  # what goes into the loop, the loop, and a loop that never ends to be looked into
            with self.subTest(change):
                twisted = copy.deepcopy(cs)
                if change == "other":
                    nodes, args = twisted["behind#fn"]["body"]["nodes"], twisted["behind#fn"]["effects"][i]["args"]
                    b = next(k for k, n in enumerate(c["body"]["nodes"]) if n["op"] == "arg" and n["x"] == 1)
                    twisted["behind#fn"]["effects"][i]["args"] = [len(nodes) if k == b else k for k in args]
                    nodes.append({**nodes[b], "x": 0})
                elif change == "none":
                    del twisted["behind#L0"]
                else:
                    inner = twisted["behind#L0"]
                    out = c["effects"][i]["outs"][0][1]
                    inner["body"]["nodes"][out] = {**inner["body"]["nodes"][out], "op": "call_out", "x": 0}
                    inner["effects"][0] = {"kind": "loop_call", "child": "behind#L0", "outs": [[out, out]], "args": [0] * len(inner["live_ins"]), "reads": [], "writes": []}
                    inner["live_ins"] = [{**v, "node": -1} for v in inner["live_ins"]]
                got = summaries.touches(twisted["behind#fn"], False, twisted.get)
                self.assertEqual(got - {("argument", 1)}, {("argument", 0)} if change == "other" else {("unknown", None)})

    def test_a_pointer_from_memory_is_anywhere(self):
        cs = by_id(module(streams(through="ptr %far")))
        c = cs["twice#L0"]
        self.assertEqual(c["objects"][c["effects"][the_call(c)]["writes"][0]]["kind"], "load")
        text = HEAD + f"""
define internal void @through(ptr noundef %a, i64 noundef %v) noinline nounwind {{
{rounds(40, "%v", 64, 0xC96C5795D7870F42)[0]}
  %p = load ptr, ptr %a
  store i64 {LAST64}, ptr %p
  ret void
}}
define void @top(ptr noundef %a) nounwind {{
  call void @through(ptr %a, i64 3)
  ret void
}}"""
        cs = by_id(module(text))
        self.assertEqual(self.says(cs["top#fn"], "writes"), {-1})
        self.assertEqual(summaries.behaviour(cs["through#fn"])[4], {-1})

    def test_what_else_a_caller_is_told(self):
        """Not null, noalias, panics, bounds and constant globals are where they were: in the contract of the callee and at the call."""
        text = PANICS.replace("i32 noundef %x) noinline", "i32 noundef %x, ptr noalias noundef nonnull %near, ptr noundef %other) noinline").replace("@checked(i32 %x)", "@checked(i32 %x, ptr nonnull %u, ptr %u)").replace(
            "@caller(i32 noundef %x)", "@caller(i32 noundef %x, ptr noundef nonnull %u)").replace("%bad = icmp eq i32 %x, 77", "%k = load i32, ptr @K\n  %bad = icmp eq i32 %x, %k") + "\n@K = internal constant i32 77\n"
        cs = by_id(module(text))
        args = cs["checked#fn"]["args"]
        self.assertEqual([(a.get("nonnull"), a.get("noalias")) for a in args[1:]], [(True, True), (False, False)])
        e = cs["caller#fn"]["effects"][0]
        self.assertEqual((e["can_panic"], e["callee_bounded"]), (True, True))
        self.assertTrue(cs["checked#fn"]["globals"][0]["immutable"])
        endless = by_id(module(streams().replace("icmp eq ptr %p1, %end", "icmp eq i8 %v, 200")))
        self.assertFalse(endless["twice#L0"]["effects"][the_call(endless["twice#L0"])]["callee_bounded"])


class FatLto(unittest.TestCase):
    CRATE = r"""
#![allow(static_mut_refs)]
pub mod low { #[inline(never)] pub fn mix(mut x: u64) -> u64 { let mut i = 0; while i < 40 { x = (x >> 1) ^ (0xC96C5795D7870F42 & (0u64.wrapping_sub(x & 1))); i += 1; } x } }
pub mod mid { #[inline(never)] pub fn crcrow(s: &[u64]) -> u64 { let mut c = 0; for &x in s { c = crate::low::mix(c ^ x); } c } }
pub mod top { #[no_mangle] #[inline(never)] pub extern "C" fn entry(s: *const u64, n: usize) -> u64 { let s = unsafe { std::slice::from_raw_parts(s, n) }; let mut t = 0u64; for w in s.chunks(8) { t = t.rotate_left(9) ^ crate::mid::crcrow(w); } t } }
fn main() { let v: Vec<u64> = (0..100).map(|i| i * 77 + std::env::args().count() as u64).collect(); println!("{}", top::entry(v.as_ptr(), v.len())); }
"""

    @staticmethod
    @functools.cache
    def units():
        """The crate as several units, as rustc hands them to a link, and all of them in one module."""
        d = folder()
        (d / "krate.rs").write_text(FatLto.CRATE)
        run(["rustc", "-Copt-level=3", "-Ccodegen-units=8", "-Csave-temps", "-Clto=fat", "-Cno-prepopulate-passes", "--out-dir", d / "raw", d / "krate.rs"])
        parts = [f for f in sorted((d / "raw").glob("krate.*cgu*.no-opt.bc"))]
        simple = []
        for i, f in enumerate(parts):
            simple.append(d / f"{i}.bc")
            llvm("opt", "-passes=lto-pre-link<O3>", f, "-o", simple[-1])
        llvm("llvm-link", *simple, "-o", d / "all.bc")
        return parts, d / "all.bc"

    def test_callees_first_and_all_at_once(self):
        parts, merged = self.units()
        self.assertGreater(len(parts), 2)
        got = extract(merged, EVIS_CONTRACT_HOOK="full_lto_early")
        self.assertEqual({c["metadata"]["hook"] for c in got}, {"full_lto_early"})
        # What says that all of it was described at once: neither in one step (AtOnce is what json_emit.cpp turns into the word it is replaced for) nor by a second version of a function.
        self.assertFalse([c for c in got if re.search(r"#fn\.\d+$", c["metadata"]["region_id"])])
        plain = extract(merged)
        self.assertEqual({c["metadata"]["hook"] for c in plain}, {"optimizer_early"})
        same = lambda cs: [{**c, "metadata": {k: v for k, v in c["metadata"].items() if k != "hook"}} for c in cs]  # noqa: E731
        self.assertEqual(same(got), same(plain))
        ids = by_id(got)
        name = lambda part: next(k for k in ids if part in k and k.endswith(("#fn", "#L0")) and ids[k]["contract_complete"])  # noqa: E731
        row = next(c for k, c in ids.items() if "6crcrow" in k and k.endswith("#L0"))
        self.assertTrue(row["contract_complete"], row["unaccounted"])
        e = row["effects"][the_call(row)]
        self.assertIn("3mix", e["callee"])
        self.assertTrue(ids[e["callee"]]["contract_complete"])
        self.assertTrue(name("3mix"))
        order = {c["metadata"]["function"]: i for i, c in reversed(list(enumerate(got)))}
        at = lambda part: next(i for f, i in order.items() if part in f)  # noqa: E731
        self.assertLess(at("3mix"), at("6crcrow"))
        self.assertLess(at("6crcrow"), at("entry"))
        # Tarjan's order again, from what was written: whoever runs something comes after it, or in a cycle with it.
        g = summaries.region_graph(got)
        self.assertEqual(len(g.order), len(got))
        self.assertFalse(g.missing)

    def test_the_passes_of_a_link(self):
        """At FullLinkTimeOptimizationEarly, with the lines of Wave F.1: once, before anything is vectorized, and the rest of the link gives the same code."""
        _, merged = self.units()
        d = folder()
        env = {"EVIS_CONTRACT_OUT": d / "c", "EVIS_CONTRACT_FLAGS": FLAGS}
        (d / "c").mkdir()
        without_name = lambda f: re.sub(r"(?m)^(; ModuleID|source_filename).*$", "", f.read_text())  # noqa: E731
        llvm("opt", "-passes=lto<O3>", merged, "-S", "-o", d / "plain.ll")
        llvm("opt", f"-load-pass-plugin={wired_plugin()}", "-passes=lto<O3>", merged, "-S", "-o", d / "seen.ll", env=env)
        self.assertTrue(without_name(d / "plain.ll") == without_name(d / "seen.ll"))
        got = only_contracts(written(d / "c"))
        self.assertEqual({c["metadata"]["hook"] for c in got}, {"full_lto_early"})
        ids = [c["metadata"]["region_id"] for c in got]
        self.assertEqual(len(ids), len(set(ids)))
        now = by_id(extract(merged, plugin=wired_plugin(), EVIS_CONTRACT_HOOK="full_lto_early"))
        self.assertEqual({k: summaries.runs(c) for k, c in by_id(got).items()}, {k: summaries.runs(c) for k, c in now.items()})
        # Without that pass the functions come one by one, right before the vectorizer.
        late = extract(merged, "lto<O3>")
        self.assertEqual({c["metadata"]["hook"] for c in late}, {"vectorizer_start"})

    def test_asked_twice(self):
        _, merged = self.units()
        once = extract(merged, EVIS_CONTRACT_HOOK="full_lto_early")
        self.assertEqual(extract(merged, "evis-contract-module,evis-contract-module", EVIS_CONTRACT_HOOK="full_lto_early"), once)
        self.assertEqual(extract(merged, "evis-contract-module,function(evis-contract)", EVIS_CONTRACT_HOOK="full_lto_early"), once)
        plain = extract(merged)
        self.assertGreater(len(extract(merged, "evis-contract-module,function(evis-contract)")), len(plain))  # not in a link: whoever asks twice is told twice
        self.assertEqual(extract(merged, EVIS_CONTRACT_HOOK="somewhere"), plain)

    def test_nothing_is_left_in_the_cache(self):
        """LLVM says which analyses run. After the pass each function gets its own again, exactly as if nobody had looked. What may stay is what
        LLVM keeps on any invalidation that does not name it: it holds nothing about the code, or, for assumptions, keeps itself up to date."""
        _, merged = self.units()
        after = "function(require<domtree>,require<loops>,require<scalar-evolution>,require<aa>,require<memoryssa>,require<assumptions>)"
        harmless = r"(AssumptionAnalysis|TargetIRAnalysis|TargetLibraryAnalysis|ScopedNoAliasAA|TypeBasedAA|OuterAnalysisManagerProxy<.*>)$"

        def ran(*first, env=None):
            r = llvm("opt", f"-load-pass-plugin={evis()}", f"-passes={','.join((*first, after))}", "-disable-output", "-debug-pass-manager", merged, env=env)
            lines = r.stderr.splitlines()
            seen = next((i for i, x in enumerate(lines) if "EvisContractPass" in x), -1)
            self.assertEqual(seen >= 0, bool(first))
            start = next(i for i, x in enumerate(lines) if i > seen and x.startswith("Running pass: "))  # what it asks for itself comes before this
            some = [x.removeprefix("Running analysis: ").split(" on ", 1) for x in lines[start:] if x.startswith("Running analysis: ")]
            return [x for x in some if not re.match(harmless, x[0])], sum("Running analysis: ScalarEvolution" in x for x in lines[:start])
        d = folder()
        want, _ = ran()
        self.assertGreaterEqual({k for k, _ in want}, {"DominatorTreeAnalysis", "LoopAnalysis", "ScalarEvolutionAnalysis", "AAManager", "BasicAA", "MemorySSAAnalysis"})
        got, used = ran("evis-contract-module", env={"EVIS_CONTRACT_OUT": d, "EVIS_CONTRACT_FLAGS": FLAGS, "EVIS_CONTRACT_HOOK": "full_lto_early"})
        self.assertGreater(used, 0)  # it did look
        self.assertEqual(sorted(got), sorted(want))
        self.assertTrue(only_contracts(written(d)))

    def test_rustc(self):
        """`-C lto=fat` itself, several units and the standard library: the contracts come from the start of the link, and the program is the same."""
        d = folder()
        (d / "krate.rs").write_text(self.CRATE)
        (d / "only").write_text("entry\n")
        build = lambda out, *more, env=None: run(["rustc", *more, "-Copt-level=3", "-Ccodegen-units=8", "-Clto=fat", "-o", d / out, d / "krate.rs"], env={"RUSTC_BOOTSTRAP": "1", **(env or {})})  # noqa: E731
        build("plain")
        build("seen", f"-Zllvm-plugins={wired_plugin()}", env={"EVIS_CONTRACT_OUT": d / "c", "EVIS_CONTRACT_FLAGS": FLAGS, "EVIS_CONTRACT_MODE": "on_demand", "EVIS_CONTRACT_FILTER": d / "only"})
        got = [c for c in only_contracts(written(d / "c")) if c["metadata"]["hook"] == "full_lto_early"]
        self.assertIn("entry", {c["metadata"]["function"] for c in got})
        self.assertNotIn("vectorizer_start", {c["metadata"]["hook"] for c in only_contracts(written(d / "c"))})
        self.assertEqual(run([d / "plain"]).stdout, run([d / "seen"]).stdout)
        text = lambda f: llvm("llvm-objdump", "-d", "--no-show-raw-insn", d / f).stdout.split("\n", 3)[-1]  # noqa: E731
        self.assertTrue(text("plain") == text("seen"))


# -- order ----------------------------------------------------------------------------------------------------------------

class Order(unittest.TestCase):
    def test_a_cycle_has_no_summary(self):
        """f runs g and g runs f. LLVM's side refuses to describe them, so their contracts are put together here as well."""
        cs = module(CYCLE)
        self.assertFalse(by_id(cs)["g#fn"]["contract_complete"])
        pure = by_id(module(PURE))
        f, g, top = (copy.deepcopy(pure["never#fn"]) for _ in range(3))
        for c, name, callee in ((f, "f#fn", "g#fn"), (g, "g#fn", "f#fn"), (top, "top#fn", "f#fn")):
            c["metadata"]["region_id"] = name
            c["effects"][0]["callee"] = callee
        got = {c["metadata"]["region_id"]: (bb, s) for c, bb, s in summaries.bottom_up([top, f, g])}
        self.assertIsNone(got["f#fn"][1])
        self.assertIsNone(got["g#fn"][1])
        self.assertIsNotNone(got["top#fn"][1])
        self.assertEqual((got["top#fn"][0].intervals[top["effects"][0]["returns"][0]].umax, got["top#fn"][1].bounded), (2**32 - 1, True))  # LLVM's word about the call, and nothing from f
        self.assertEqual(summaries.waves([top, f, g]), [[1, 2], [0]])
        alone = copy.deepcopy(f)
        alone["effects"][0]["callee"] = "f#fn"
        self.assertEqual([s for _, _, s in summaries.bottom_up([alone])], [None])
        # Somebody makes one all the same: it is not taken.
        r = census.family(top, {"f#fn": f, "g#fn": g}, {k: summaries.build_region_summary(c, blackboard.build_blackboard(c)) for k, c in (("f#fn", f), ("g#fn", g))})
        self.assertIsNone(summary_verify.vouch(r, "f#fn"))
        x, _ = stepped(r)
        self.assertEqual(x.used, [])

    def test_waves(self):
        cs = module(PURE)
        ids = [c["metadata"]["region_id"] for c in cs]
        w = summaries.waves(cs)
        level = {ids[i]: n for n, some in enumerate(w) for i in some}
        self.assertEqual((level["crc_word#fn"], level["crc_all#L0"], level["crc_all#fn"] if "crc_all#fn" in level else 2), (0, 1, 2))
        self.assertEqual(sorted(i for some in w for i in some), list(range(len(cs))))

    def test_the_pipeline(self):
        """census.Waves over a corpus of files, and discover_region with what it gives: what is explained about a callee is not looked for again."""
        from pare_contract import corpus
        d = folder()
        lines = [json.dumps(c) for c in (*module(PURE), *module(streams())) if c["metadata"]["function"] in ("crc_word", "crc_all", "fill", "twice")]
        (d / "a.jsonl").write_text("\n".join(lines) + "\n")
        all_ = corpus.Corpus([corpus.look(("a", str(d / "a.jsonl")))], census.KINDS)
        waves = census.Waves(all_, all_.jobs)
        rows, asked = {}, []
        for wave in waves:
            for i in wave:
                e = all_.jobs[i]
                real = branches.in_full
                branches.in_full = lambda r: asked.append((e.region, r.id)) or real(r)
                try:
                    rows[e.region] = census.discover_region(census.read_one(e), census.read_nested(e.file, all_.nested(e)), None, waves.below(e))
                finally:
                    branches.in_full = real
                waves.learn(i, rows[e.region])
                self.assertEqual(rows[e.region]["errors"], [])
        got = {s.region_id: s for s in waves.done.values()}
        s = got["crc_word#fn"]
        self.assertEqual((s.pure, s.can_panic, s.bounded, s.proved_claim_kind), (True, False, True, "Law"))
        self.assertIsNotNone(got["fill#L0"].proved_claim_kind)
        self.assertIsNotNone(got["fill#fn"].proved_claim_kind)
        self.assertEqual(got["fill#fn"].writes_args, {0})
        # All that is explained without a condition is not looked for again. The loop of `twice` can load what it stored in an earlier turn, and
        # the claim about it says so. A summary has no place for that, and so whoever runs this loop asks for himself.
        self.assertIsNone(got["twice#L0"].proved_claim_kind)
        self.assertTrue(all(p["requires"] for p in rows["twice#L0"]["proofs"] if p["says"] in summaries.CLAIMS))
        self.assertEqual(asked, [("twice#fn", "twice#L0")])
        self.assertEqual(census.verdict(rows["fill#fn"])[0], "composed")
        self.assertEqual(census.verdict(rows["twice#L0"])[0], "composed")
        self.assertEqual(census.verdict(rows["crc_all#L0"])[0], "composed")

    def test_a_shape_explains_nothing(self):
        """So many operations written out are no explanation, and so no part of one. They are still the function, for Mode 1."""
        cs = module(PURE)
        p = law_of(cs, "crc_word#fn")
        self.assertEqual((p.proved, p.summary["tier"]), (True, "shape"))
        r = family(cs, "crc_all#L0", [p])
        self.assertEqual(r.child_summaries["crc_word#fn"].proved_claim_kind, "Law")
        self.assertEqual(cases.known_parts(r), {})
        self.assertIsNotNone(summary_verify.vouch(r, "crc_word#fn").formula)
        r = family(module(streams()), "twice#L0", [law_of(module(streams()), "fill#L0")])
        self.assertEqual(cases.known_parts(r), {})  # that is about the loop inside, not about what is called

    def test_the_cache_knows(self):
        """Proofs are remembered by the code of pare_contract, and what it takes from summaries.py is named there by its hash."""
        text = "".join(inspect.getsource(f) for f in (summaries.origins, summaries.touches))
        self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), region.TAKEN)

    def test_no_summary_no_change(self):
        """Without summaries nothing is different, in force or not."""
        cs = by_id(module(PURE))
        r = census.family(cs["crc_all#L0"], cs)
        before = r.deep()
        with summary_verify.wired(), summary_verify.about(r):
            self.assertFalse(stepped(r)[0].used)
        self.assertEqual(r.deep(), before)
        rich = family(module(PURE), "crc_all#L0")
        self.assertEqual(rich.deep(), before)  # summaries that nobody uses change no question
        with summary_verify.wired(), summary_verify.about(rich):
            self.assertNotEqual(rich.deep(), before)
        self.assertIs(verify.Region._call, summary_verify._PLAIN_CALL)


# -- what goes into the caller --------------------------------------------------------------------------------------------

class Formula(unittest.TestCase):
    """Mode 1."""

    @classmethod
    def setUpClass(cls):
        cls.contracts = module(PURE)
        cls.proof = law_of(cls.contracts, "crc_word#fn")

    def matrix(self, turns=8):
        """What 8 steps do to a state of 32 bits. The constants on top are no part of a matrix, the law has a place of its own for them."""
        out = []
        for j in range(32):
            x = 1 << j
            for _ in range(turns):
                x = x >> 1 ^ (0xEDB88320 if x & 1 else 0)
            out.append(x)
        return tuple(out)

    def claim(self, columns):
        c = by_id(self.contracts)["crc_all#L0"]
        phi = next(i for i, p in enumerate(c["body"]["phis"]) if p["affine"] is None)
        return laws.Law(states=({"law": "gf2", "states": (phi,), "columns": columns},))

    def test_a_law_of_the_caller(self):
        """The loop is one linear map over GF(2) in each turn. That is in the callee, so without a summary nobody can say it."""
        self.assertTrue(self.proof.proved, self.proof.reason)
        self.assertEqual(self.proof.requires, ())
        r = family(self.contracts, "crc_all#L0", [self.proof])
        self.assertEqual(r.child_summaries["crc_word#fn"].proved_claim_kind, "Law")
        good = self.claim(self.matrix())
        self.assertFalse(proved(r, good).proved)
        p = with_summaries(r, good)
        self.assertTrue(p.proved, p.reason)
        self.assertGreater(p.queries + p.rewritten, 0)
        wrong = list(self.matrix())
        wrong[5] ^= 1
        self.assertFalse(with_summaries(r, self.claim(tuple(wrong))).proved)
        self.assertFalse(proved(r, good).proved)  # the answer from before is not mixed up with this

    def test_both_solvers_say_so(self):
        """The result at the call against the same function written here, as a question to each solver alone."""
        r = family(self.contracts, "crc_all#L0", [self.proof])
        with verify.one_builder() as b:
            x, s = stepped(r)
            self.assertEqual({u.mode for u in x.used} & {1}, {1})
            e = r.contract["effects"][the_call(r.contract)]
            got, t = x.value(e["returns"][0], s.memo, x.frame), x.value(e["args"][0], s.memo, x.frame)
            for _ in range(8):
                t = b.xor(b.apply("lshr", 32, [t, b.const(32, 1)]), b.ite(b.ext(t, 0, 1), b.const(32, 0xEDB88320), b.const(32, 0)))
            self.assertEqual(both(b, s.facts, b.eq(got, b.xor(t, b.const(32, TOTAL)))), ("unsat", "unsat"))
            self.assertEqual(both(b, s.facts, b.eq(got, t)), ("sat", "sat"))

    def test_a_table_in_place_of_a_function(self):
        """SameAs: what stands in for the call is the replacement that was proved."""
        c = by_id(self.contracts)["small#fn"]
        r = region.RegionContract(c)
        p = proved(r, hacks.SameAs(copy.deepcopy(c)))
        self.assertTrue(p.proved, p.reason)
        r = family(self.contracts, "never#fn", [p])
        self.assertEqual(r.child_summaries["small#fn"].proved_claim_kind, "SameAs")
        with verify.one_builder():
            self.assertIn(1, {u.mode for u in stepped(r)[0].used})

    def refuses(self, r, modes=(1, 3)):
        with verify.one_builder():
            x, _ = stepped(r)
            self.assertFalse({u.mode for u in x.used} & set(modes), x.used)
        self.assertEqual(summary_verify.strengthened(r).used, ())

    def test_the_callee_takes_something_for_granted(self):
        p = law_of(self.contracts, "small#fn")
        self.assertTrue(p.proved and not p.requires, p)
        dead = lambda r: laws.DeadGuard("exit", panic_exit(r.contract), 0)  # noqa: E731
        for name, sure in (("never#fn", True), ("guarded#fn", True), ("unsure#fn", False)):
            with self.subTest(name):
                r = family(self.contracts, name, [p])
                self.assertFalse(proved(r, dead(r)).proved)
                self.assertEqual(with_summaries(r, dead(r)).proved, sure)
                if not sure:
                    self.refuses(r)

    def test_a_pointer_that_may_be_null(self):
        text = PURE.replace("@small(i32 noundef range(i32 0, 1000) %x)", "@small(i32 noundef %x, ptr noundef nonnull %p)").replace("@small(i32 %x)", "@small(i32 %x, ptr %q)")
        text = re.sub(r"@(never|unsure|guarded)\(([^)]*\)? ?%x)\)", r"@\1(\2, ptr noundef PLACE %q)", text)
        for said, sure in (("nonnull", True), ("", False)):
            with self.subTest(said):
                cs = module(text.replace("PLACE", said))
                r = family(cs, "unsure#fn", [law_of(cs, "small#fn")])
                claim = laws.DeadGuard("exit", panic_exit(r.contract), 0)
                self.assertEqual(with_summaries(r, claim).proved, sure)
                if not sure:
                    self.refuses(r)

    def test_a_callee_that_can_panic(self):
        cs = module(PANICS)
        p = law_of(cs, "checked#fn")
        r = family(cs, "caller#fn", [p])
        s = r.child_summaries["checked#fn"]
        self.assertTrue(s.can_panic)
        self.refuses(r)
        for lie in ({"can_panic": False}, {"can_panic": False, "pure": True, "proved_claim_kind": "Law", "proved_claim_json": hacks.in_words(laws.Law())}):
            r.child_summaries["checked#fn"] = dataclasses.replace(s, **lie)
            self.assertIsNone(summary_verify.vouch(r, "checked#fn"))
            self.refuses(r)

    def test_no_word_is_believed(self):
        good = family(self.contracts, "never#fn", [law_of(self.contracts, "small#fn")])
        s = good.child_summaries["small#fn"]
        self.assertIsNotNone(summary_verify.vouch(good, "small#fn").formula)

        def told(**lie):
            r = family(self.contracts, "never#fn")
            r.child_summaries["small#fn"] = dataclasses.replace(s, **lie)
            return summary_verify.vouch(r, "small#fn")
        for lie in ({"digest": "0" * 64}, {"region_id": "other"}, {"bounded": False}, {"pure": False}, {"writes_args": frozenset({0})}, {"reads_args": frozenset({-1})}, {"noundef_outputs": ()}):
            with self.subTest(lie):
                self.assertIsNone(told(**lie))
        for lie in ({"proved_claim_kind": None}, {"proved_claim_kind": "Named"}, {"proved_claim_kind": "SameAs"}, {"proved_claim_json": {"claim": "Law", "states": [], "forms": [], "bounds": [[0, 1]]}},
                    {"proved_claim_kind": "SameAs", "proved_claim_json": {"claim": "SameAs", "contract": by_id(self.contracts)["crc_word#fn"]}}):
            with self.subTest(str(lie)[:60]):
                self.assertIsNone(told(**lie).formula)
        self.assertEqual(told(output_intervals=(Interval(32, 0, 6, 0, 6),)).intervals, (None,))  # it can be 7
        self.assertEqual(told(output_intervals=(Interval(32, 0, 7, 0, 7),)).intervals, (Interval(32, 0, 7, 0, 7),))

    def test_a_proof_that_requires_something(self):
        """The argument may be undef and is looked at twice: then the law holds only if it is not, and that is no law for a caller."""
        text = PURE.replace("@crc_word(i32 noundef %x)", "@crc_word(i32 %x)")
        cs = module(text)
        p = law_of(cs, "crc_word#fn")
        self.assertTrue(p.proved and p.requires, p)
        r = family(cs, "crc_all#L0", [p])
        self.assertIsNone(r.child_summaries["crc_word#fn"].proved_claim_kind)
        r.child_summaries["crc_word#fn"] = dataclasses.replace(r.child_summaries["crc_word#fn"], proved_claim_kind="Law", proved_claim_json=hacks.in_words(laws.Law()))
        self.assertIsNone(summary_verify.vouch(r, "crc_word#fn").formula)

    def test_std_helpers(self):
        """The same words for a function of the program and one of Rust's library."""
        from pare_contract import std_summaries
        some = std_summaries.exported()
        self.assertGreater(len(some), 3)
        known = std_summaries.exported_regions()
        for k, s in some.items():
            self.assertIs(type(s), type(family(self.contracts, "never#fn").child_summaries["small#fn"]))
            self.assertTrue(s.pure)
            self.assertEqual(s.digest, known[k].digest)
        self.assertTrue([k for k, s in some.items() if s.proved_claim_kind == "Law"])


class Memory(unittest.TestCase):
    """Mode 2."""

    def again(self, r, arg=0):
        """(are two loads of the same place through argument `arg`, one before and one after the call, equal?) for each solver"""
        with verify.one_builder() as b:
            x, s = stepped(r)
            first, last = (x.value(r.contract["effects"][i]["value"], s.memo, x.frame) for i in loads_of(r.contract, arg))
            return both(b, s.facts, b.eq(first, last)), {u.mode for u in x.used}

    def test_the_other_stream_stays(self):
        r = family(module(streams()), "twice#L0")
        self.assertTrue(r.check().ok)
        self.assertEqual(r.child_summaries["fill#fn"].writes_args, {0})
        self.assertEqual(self.again(r, 0), (("unsat", "unsat"), {2}))
        self.assertEqual(self.again(r, 1)[0], ("sat", "sat"))  # B is written, so nothing is known about it
        r.child_summaries.clear()
        self.assertEqual(self.again(r, 0), (("sat", "sat"), set()))

    def test_an_inner_loop(self):
        r = family(module(NEST), "nest#L0")
        self.assertTrue(r.check().ok)
        self.assertEqual(self.again(r, 0), (("unsat", "unsat"), {2}))

    def test_what_was_stored_before(self):
        """A store to A before the call is still there, through any chain of entries, and the memory at the end is not the old one."""
        r = family(module(streams()), "twice#L0")
        with verify.one_builder() as b:
            x, s = stepped(r)
            forget = [e for e in s.memory.log if len(e) == 2]
            self.assertEqual([type(e) for e in forget], [summary_verify.Except])
            at = x.value(r.contract["effects"][loads_of(r.contract, 0)[0]]["addr"], s.memo, x.frame)
            self.assertEqual(both(b, s.facts, b.eq(s.memory.byte(at), b.select("M", at))), ("sat", "sat"))  # an address alone proves nothing
            m = summary_verify.Scoped(b, "M", (), summary_verify.Turn(x))
            g, v = b.const(1, 1), b.sym("v", 64)
            m = verify.Memory.write(m, g, at, v).forget_except(g, "call", {("r", 0)})
            self.assertIs(m.seen_through(("r", 0)).read(g, at, 8), v)
            self.assertIsNot(m.seen_through(("r", 1)).read(g, at, 8), v)
            self.assertIsNot(m.seen_through(None).read(g, at, 8), v)

    def test_the_next_turn(self):
        """What was apart in one turn is said about that turn: a pointer can be somewhere else in the next."""
        r = family(module(streams()), "twice#L0")
        with verify.one_builder() as b:
            x = summary_verify.SummaryRegion(r.contract, b, region=r)
            phis, k = x.symbols(), b.sym("K", 64)
            one = x.step(phis, k, verify.Memory(b, "M"))
            two = x.step(phis, k, one.memory)
            i, j = loads_of(r.contract, 0)
            node = lambda s, i: x.value(r.contract["effects"][i]["value"], s.memo, x.frame)  # noqa: E731
            self.assertEqual(both(b, one.facts, b.eq(node(one, i), node(one, j))), ("unsat", "unsat"))
            self.assertEqual(both(b, one.facts + two.facts, b.eq(node(one, i), node(two, i))), ("sat", "sat"))

    def test_they_may_be_the_same(self):
        r = family(module(streams("", "")), "twice#L0")
        said = {d["relation"] for d in r.contract["footprint"]["dependences"]}
        self.assertIn("may_alias", said)
        self.assertEqual(self.again(r), (("sat", "sat"), set()))
        self.assertEqual(summary_verify.kept(r, the_call(r.contract), r.child_summaries["fill#fn"]), frozenset())

    def test_one_word_against_it(self):
        """A pair that is missing, or for which two records disagree."""
        r = family(module(streams()), "twice#L0")
        i, s = the_call(r.contract), r.child_summaries["fill#fn"]
        self.assertTrue(summary_verify.kept(r, i, s))
        for change in ("missing", "both"):
            c = copy.deepcopy(r.contract)
            deps = c["footprint"]["dependences"]
            apart = [d for d in deps if d["relation"] == "no_alias"]
            if change == "missing":
                c["footprint"]["dependences"] = [d for d in deps if d not in apart]
            else:
                deps += [{**d, "relation": "may_alias"} for d in apart]
            x = r.weaker(r.contract)
            x.contract = c
            self.assertEqual(summary_verify.kept(x, i, s), frozenset(), change)

    def test_a_callee_that_writes_anywhere(self):
        text = streams().replace("store i8 %v, ptr %p\n", "store i8 %v, ptr %p\n  %q = load ptr, ptr %end\n  store i8 %v, ptr %q\n")
        r = family(module(text), "twice#L0")
        self.assertIn(-1, r.child_summaries["fill#fn"].writes_args)
        self.assertEqual(self.again(r), (("sat", "sat"), set()))
        with verify.one_builder():
            _, s = stepped(r)
            self.assertEqual([type(e) for e in s.memory.log if len(e) == 2], [tuple])
        r.child_summaries["fill#fn"] = dataclasses.replace(r.child_summaries["fill#fn"], writes_args=frozenset({0}))  # it says less
        self.assertEqual(self.again(r), (("sat", "sat"), set()))

    def test_a_call_that_says_less_than_the_callee_does(self):
        cs = module(streams())
        c = copy.deepcopy(by_id(cs)["twice#L0"])
        a = next(i for i, o in enumerate(c["objects"]) if o.get("arg") == 0)
        e = c["effects"][the_call(c)]
        e["writes"], e["arg_objects"] = [a], [e["arg_objects"][0], *e["arg_objects"][1:]]
        r = census.family(c, by_id(cs), family(cs, "twice#L0").child_summaries)
        self.assertFalse(r.check().ok)
        self.assertEqual(summary_verify.kept(r, the_call(c), r.child_summaries["fill#fn"]), frozenset())
        nest = copy.deepcopy(by_id(module(NEST))["nest#L0"])  # the same for an inner loop
        e = nest["effects"][the_call(nest)]
        e["writes"] = [next(i for i, o in enumerate(nest["objects"]) if o.get("arg") == 0)]
        self.assertFalse(census.family(nest, by_id(module(NEST))).check().ok)


class Results(unittest.TestCase):
    """Mode 3."""

    def test_bounds(self):
        cs = module(PURE)
        r = family(cs, "never#fn")  # without a claim about the callee, so not by Mode 1
        s = r.child_summaries["small#fn"]
        self.assertEqual((s.proved_claim_kind, s.output_intervals[0].umax, s.noundef_outputs), (None, 7, (True,)))
        with verify.one_builder() as b:
            x, step = stepped(r)
            self.assertEqual({u.mode for u in x.used}, {3})
            self.assertEqual(x.used[0].proof_id, summary_verify.proof_id(r.regions["small#fn"], None))
            t = x.value(r.contract["effects"][0]["returns"][0], step.memo, x.frame)
            self.assertEqual(both(b, step.facts, b.ule(t, b.const(32, 7))), ("unsat", "unsat"))
            self.assertEqual(both(b, step.facts, b.ule(t, b.const(32, 6))), ("sat", "sat"))
        claim = laws.DeadGuard("exit", panic_exit(r.contract), 0)
        self.assertFalse(proved(r, claim).proved)
        self.assertTrue(with_summaries(r, claim).proved)

    def test_initialized(self):
        """noundef_gate reads the caller as it always does. That the result is initialized is written where LLVM would write it."""
        text = PURE.replace("%y = shl i32 %a, 2\n  ret i32 %y", "%f = freeze i32 %a\n  %y = sub i32 %f, %a\n  ret i32 %y")
        cs = module(text)
        r = family(cs, "never#fn")
        i = the_call(r.contract)
        said = r.contract["effects"][i].get("noundef")
        c = copy.deepcopy(r.contract)
        c["effects"][i]["noundef"] = False  # what a call to a function without `noundef` on its result looks like
        r = census.family(c, {k: x.contract for k, x in r.regions.items()}, r.child_summaries)
        node = c["effects"][i]["returns"][0]
        self.assertFalse(noundef_gate.promised(c, node))
        out = summary_verify.strengthened(r)
        self.assertEqual([(u.mode, u.effect, u.child) for u in out.used], [(3, i, "small#fn")])
        self.assertTrue(noundef_gate.promised(out.region.contract, node))
        self.assertLess(len(noundef_gate.judge(out.region.contract).requires), len(noundef_gate.judge(c).requires) or 1)
        self.assertIs(r.contract["effects"][i]["noundef"], False)
        self.assertIn(said, (None, True, False))
        r.child_summaries["small#fn"] = dataclasses.replace(r.child_summaries["small#fn"], noundef_outputs=(False,))
        self.assertEqual(summary_verify.strengthened(r).used, ())

    def test_a_result_that_may_be_undef(self):
        text = PURE.replace("@small(i32 noundef range(i32 0, 1000) %x)", "@small(i32 range(i32 0, 1000) %x)").replace("define internal noundef i32 @small", "define internal i32 @small")
        cs = module(text)
        r = family(cs, "never#fn")
        self.assertEqual(r.child_summaries["small#fn"].noundef_outputs, (False,))
        r.child_summaries["small#fn"] = dataclasses.replace(r.child_summaries["small#fn"], noundef_outputs=(True,))  # somebody says otherwise
        self.assertEqual(summary_verify.strengthened(r).used, ())

    def test_a_run_on_numbers_is_the_real_thing(self):
        r = family(module(PURE), "never#fn", [law_of(module(PURE), "small#fn")])
        plain = [r.run([x], {}) for x in (0, 1, 77, 499)]
        with summary_verify.wired(), summary_verify.about(r):
            self.assertEqual([r.run([x], {}) for x in (0, 1, 77, 499)], plain)


def main():
    os.environ["PATH"] = f"{Path.home() / '.cargo/bin'}:{os.environ['PATH']}"
    os.environ.setdefault("RUSTUP_TOOLCHAIN", "nightly-2026-08-15")
    start = time.time()
    shutil.rmtree(RUN, ignore_errors=True)
    RUN.mkdir(parents=True)
    print(f"built {evis().relative_to(ROOT)} in {time.time() - start:.0f} s", file=sys.stderr)
    verify.TIMEOUT_MS = 8000
    if unittest.main(verbosity=2, exit=False).result.wasSuccessful():
        shutil.rmtree(RUN)
    else:
        sys.exit(f"what was tried is in {RUN.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
